"""Build a versioned training dataset from reviewer-approved feedback.

Outputs inside ``<output>/``:

- ``crops/``              plate crops keyed by feedback id (OCR training)
- ``train.csv`` etc.      fast-plate-ocr annotations (image_path, plate_text, plate_region)
- ``metadata.jsonl``      one record per example (origin, feedback id, country, split...)
- ``detector/``           YOLO-format plate boxes for future detector fine-tuning
- ``manifest.json``       dataset version, counts and content hash
- ``summary.json``        small machine-readable summary

Base Tunisian samples can be mixed in with ``--base-splits`` so a feedback
fine-tune does not forget the original distribution.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

import cv2

BACKEND_DIR = Path(__file__).resolve().parents[2]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from feedback_store import (  # noqa: E402
    feedback_with_status,
    initialize_feedback_store,
    plate_family_key,
    split_for_key,
)
from image_processing import crop_plate, decode_image  # noqa: E402

CONTINUOUS_DIR = Path(__file__).resolve().parent
DATASETS_DIR = CONTINUOUS_DIR / "datasets"
DEFAULT_BASE_SPLITS = BACKEND_DIR / "training" / "tunisian" / "splits"


def compact_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def dataset_hash(records: list[dict]) -> str:
    digest = hashlib.sha256()
    for record in sorted(
        records, key=lambda item: (item["split"], item["image_path"], item["plate_text"])
    ):
        digest.update(
            f"{record['split']}|{record['image_path']}|{record['plate_text']}\n".encode(
                "utf-8"
            )
        )
    return digest.hexdigest()


def feedback_records(output: Path) -> tuple[list[dict], list[dict], list[dict]]:
    rows = feedback_with_status("approved")
    records: list[dict] = []
    detector_rows: list[dict] = []
    skipped: list[dict] = []

    crops_dir = output / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    for row in rows:
        label = (row["corrected_plate"] or "").strip()
        if not label:
            skipped.append({"feedback_id": row["id"], "reason": "empty label"})
            continue
        try:
            image = decode_image(row["image"])
        except ValueError as exc:
            skipped.append({"feedback_id": row["id"], "reason": f"decode failed: {exc}"})
            continue

        split = row["split"] or split_for_key(
            plate_family_key(row["country"], row["plate_type"], label)
        )
        height, width = image.shape[:2]
        bbox = None
        if row["bounding_box_json"]:
            try:
                parsed = json.loads(row["bounding_box_json"])
                bbox = {key: float(parsed[key]) for key in ("x1", "y1", "x2", "y2")}
                if not (
                    0 <= bbox["x1"] < bbox["x2"] <= width
                    and 0 <= bbox["y1"] < bbox["y2"] <= height
                ):
                    bbox = None
            except (TypeError, ValueError, KeyError, json.JSONDecodeError):
                bbox = None

        if bbox is None:
            skipped.append(
                {"feedback_id": row["id"], "reason": "no valid bounding box for a crop"}
            )
            continue

        crop = crop_plate(image, type("Box", (), bbox)())
        crop_name = f"crops/{row['id']}.jpg"
        if not cv2.imwrite(str(output / crop_name), crop, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            skipped.append({"feedback_id": row["id"], "reason": "could not write crop"})
            continue

        records.append(
            {
                "image_path": crop_name,
                "plate_text": label,
                "plate_region": row["country"],
                "origin": "feedback",
                "feedback_id": row["id"],
                "country": row["country"],
                "plate_type": row["plate_type"],
                "split": split,
                "source": row["source"],
                "ocr_confidence": row["ocr_confidence"],
                "predicted_plate": row["predicted_plate"],
                "created_at": row["created_at"],
            }
        )

        # Only images with a reviewer-validated box can train the detector.
        # A missed plate without a box is not a negative sample.
        if bbox is not None:
            detector_rows.append(
                {
                    "feedback_id": row["id"],
                    "image": row["image"],
                    "mime": row["image_mime"],
                    "split": split if split != "test" else "validation",
                    "bbox": bbox,
                    "width": width,
                    "height": height,
                }
            )

    return records, detector_rows, skipped


def base_records(output: Path, base_splits: Path) -> list[dict]:
    records: list[dict] = []
    if not base_splits.is_dir():
        return records
    for split in ("train", "validation", "test"):
        csv_path = base_splits / f"{split}.csv"
        if not csv_path.is_file():
            continue
        with csv_path.open(newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                image_path = (csv_path.parent / row["image_path"]).resolve()
                if not image_path.is_file():
                    continue
                relative = os.path.relpath(image_path, output).replace("\\", "/")
                records.append(
                    {
                        "image_path": relative,
                        "plate_text": row["plate_text"],
                        "plate_region": row.get("plate_region") or "Tunisia",
                        "origin": "base",
                        "feedback_id": None,
                        "country": row.get("plate_region") or "Tunisia",
                        "plate_type": "base dataset",
                        "split": split,
                        "source": "base",
                        "ocr_confidence": None,
                        "predicted_plate": None,
                        "created_at": None,
                    }
                )
    return records


def write_annotations(output: Path, records: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for split in ("train", "validation", "test"):
        rows = [record for record in records if record["split"] == split]
        counts[split] = len(rows)
        with (output / f"{split}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["image_path", "plate_text", "plate_region"])
            for record in rows:
                writer.writerow(
                    [record["image_path"], record["plate_text"], record["plate_region"]]
                )
    with (output / "metadata.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return counts


def write_detector_dataset(output: Path, detector_rows: list[dict]) -> dict[str, int]:
    detector_dir = output / "detector"
    counts = {"train": 0, "validation": 0}
    if not detector_rows:
        return counts
    for split in ("train", "validation"):
        (detector_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (detector_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    for row in detector_rows:
        split = row["split"] if row["split"] in {"train", "validation"} else "validation"
        extension = ".png" if "png" in (row["mime"] or "").lower() else ".jpg"
        image_path = detector_dir / "images" / split / f"{row['feedback_id']}{extension}"
        image_path.write_bytes(row["image"])
        label_path = detector_dir / "labels" / split / f"{row['feedback_id']}.txt"
        box = row["bbox"]
        width, height = row["width"], row["height"]
        center_x = ((box["x1"] + box["x2"]) / 2) / width
        center_y = ((box["y1"] + box["y2"]) / 2) / height
        box_width = (box["x2"] - box["x1"]) / width
        box_height = (box["y2"] - box["y1"]) / height
        label_path.write_text(
            f"0 {center_x:.6f} {center_y:.6f} {box_width:.6f} {box_height:.6f}\n",
            encoding="utf-8",
        )
        counts[split] += 1

    (detector_dir / "data.yaml").write_text(
        "\n".join(
            [
                f"path: {detector_dir.as_posix()}",
                "train: images/train",
                "val: images/validation",
                "names:",
                "  0: license_plate",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return counts


def build(
    output: Path | None,
    *,
    base_splits: Path | None,
    limit: int | None = None,
) -> dict:
    requested_output = output
    output = output or (DATASETS_DIR / f"_staging_{compact_timestamp()}")
    output.mkdir(parents=True, exist_ok=True)
    initialize_feedback_store()
    records, detector_rows, skipped = feedback_records(output)
    if limit is not None:
        records = records[:limit]

    if base_splits is not None:
        records.extend(base_records(output, base_splits))

    split_counts = write_annotations(output, records)
    detector_counts = write_detector_dataset(output, detector_rows)

    content_hash = dataset_hash(records)
    version = f"ds_{compact_timestamp()}_{content_hash[:8]}"
    final_output = requested_output or (DATASETS_DIR / version)
    if final_output != output and not final_output.exists():
        output.rename(final_output)
        output = final_output
    feedback_count = sum(1 for record in records if record["origin"] == "feedback")
    manifest = {
        "dataset_version": version,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "content_sha256": content_hash,
        "feedback": {
            "approved": feedback_count,
            "skipped": skipped,
            "feedback_ids": [
                record["feedback_id"]
                for record in records
                if record["origin"] == "feedback"
            ],
        },
        "base_splits": str(base_splits) if base_splits else None,
        "splits": split_counts,
        "origins": {
            "feedback": feedback_count,
            "base": len(records) - feedback_count,
        },
        "detector": detector_counts,
        "regions": sorted({record["plate_region"] for record in records}),
    }
    write_json(output / "manifest.json", manifest)
    summary = {
        "output": str(output),
        "dataset_version": version,
        "splits": split_counts,
        "feedback_examples": feedback_count,
        "base_examples": len(records) - feedback_count,
        "skipped_feedback": len(skipped),
        "detector": detector_counts,
    }
    write_json(output / "summary.json", summary)

    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    write_json(
        DATASETS_DIR / "latest.json",
        {"version": version, "path": str(output), "updated_at": manifest["created_at"]},
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Dataset directory. Defaults to training/continuous/datasets/<version>.",
    )
    parser.add_argument(
        "--base-splits",
        type=Path,
        default=DEFAULT_BASE_SPLITS,
        help="Original Tunisian split directory to mix in (default: training/tunisian/splits).",
    )
    parser.add_argument(
        "--no-base", action="store_true", help="Build only from approved feedback."
    )
    parser.add_argument("--limit", type=int, default=None, help="Debug: cap feedback rows.")
    args = parser.parse_args()

    base = None if args.no_base else args.base_splits
    output = args.output.resolve() if args.output else None
    summary = build(output, base_splits=base, limit=args.limit)
    print(json.dumps(summary, indent=2))
    print(
        f"\nNext: fine-tune with annotations {Path(summary['output']) / 'train.csv'} "
        f"and validation {Path(summary['output']) / 'validation.csv'}."
    )


if __name__ == "__main__":
    main()

"""Export pending human corrections to a reviewable image and CSV bundle.

This script never marks examples approved and never starts training. A reviewer
must inspect the exported labels before using annotations.csv for OCR training.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import cv2
import numpy as np

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from feedback_store import feedback_with_status


def safe_image_name(feedback_id: str, mime: str) -> str:
    extension = ".png" if "png" in mime.lower() else ".jpg"
    return f"{feedback_id}{extension}"


def export(output: Path, status: str) -> tuple[int, int]:
    rows = feedback_with_status(status)
    images_dir = output / "images"
    crops_dir = output / "crops"
    images_dir.mkdir(parents=True, exist_ok=True)
    crops_dir.mkdir(parents=True, exist_ok=True)
    feedback_csv = output / "feedback_review.csv"
    annotations_csv = output / "annotations.csv"

    review_fields = [
        "feedback_id", "created_at", "source_image", "crop_image", "detected",
        "predicted_plate", "predicted_region", "predicted_model", "corrected_plate",
        "country", "plate_type", "bounding_box_json", "status", "source",
        "ocr_confidence", "detector_confidence", "image_sha256", "split", "label_source",
        "used_in_training_run",
    ]
    # Match fast-plate-ocr's existing image_path/plate_text annotation format.
    annotation_fields = ["image_path", "plate_text"]
    annotation_count = 0

    with feedback_csv.open("w", newline="", encoding="utf-8-sig") as review_file, annotations_csv.open(
        "w", newline="", encoding="utf-8-sig"
    ) as annotations_file:
        review_writer = csv.DictWriter(review_file, fieldnames=review_fields)
        annotation_writer = csv.DictWriter(annotations_file, fieldnames=annotation_fields)
        review_writer.writeheader()
        annotation_writer.writeheader()

        for row in rows:
            feedback_id = row["id"]
            source_name = safe_image_name(feedback_id, row["image_mime"])
            source_path = images_dir / source_name
            source_path.write_bytes(row["image"])
            crop_relative = ""
            bbox = None

            if row["bounding_box_json"]:
                try:
                    bbox = json.loads(row["bounding_box_json"])
                except (TypeError, json.JSONDecodeError):
                    bbox = None
            if bbox:
                image = cv2.imdecode(np.frombuffer(row["image"], dtype=np.uint8), cv2.IMREAD_COLOR)
                if image is not None:
                    height, width = image.shape[:2]
                    x1 = max(0, min(width, int(float(bbox["x1"]))))
                    y1 = max(0, min(height, int(float(bbox["y1"]))))
                    x2 = max(0, min(width, int(float(bbox["x2"]))))
                    y2 = max(0, min(height, int(float(bbox["y2"]))))
                    if x2 > x1 and y2 > y1:
                        crop_path = crops_dir / f"{feedback_id}.jpg"
                        if cv2.imwrite(str(crop_path), image[y1:y2, x1:x2]):
                            crop_relative = crop_path.relative_to(output).as_posix()
                            annotation_writer.writerow({
                                "image_path": crop_relative,
                                "plate_text": row["corrected_plate"],
                            })
                            annotation_count += 1

            review_writer.writerow({
                "feedback_id": feedback_id,
                "created_at": row["created_at"],
                "source_image": source_path.relative_to(output).as_posix(),
                "crop_image": crop_relative,
                "detected": bool(row["detected"]),
                "predicted_plate": row["predicted_plate"] or "",
                "predicted_region": row["predicted_region"] or "",
                "predicted_model": row["predicted_model"] or "",
                "corrected_plate": row["corrected_plate"],
                "country": row["country"],
                "plate_type": row["plate_type"],
                "bounding_box_json": row["bounding_box_json"] or "",
                "status": row["status"],
                "source": row["source"] or "",
                "ocr_confidence": "" if row["ocr_confidence"] is None else f"{row['ocr_confidence']:.4f}",
                "detector_confidence": "" if row["detector_confidence"] is None else f"{row['detector_confidence']:.4f}",
                "image_sha256": row["image_sha256"] or "",
                "split": row["split"] or "",
                "label_source": row["label_source"] or "",
                "used_in_training_run": row["used_in_training_run"] or "",
            })

    return len(rows), annotation_count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=BACKEND_DIR / "training" / "feedback_exports" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        help="Directory for the source images, crops, and review CSV files.",
    )
    parser.add_argument("--status", choices=("pending_review", "approved", "rejected"), default="pending_review")
    args = parser.parse_args()
    output = args.output.resolve()
    total, annotated = export(output, args.status)
    print(f"Exported {total} {args.status} examples ({annotated} with detected plate crops) to {output}")
    if args.status == "pending_review":
        print("Review feedback_review.csv and crop images; edit labels and status, then import the reviewed CSV.")
    elif args.status == "approved":
        print("Only reviewer-approved examples are included. Inspect the images and annotations before training.")


if __name__ == "__main__":
    main()

"""Evaluate a candidate OCR model and the active baseline on the same frozen split.

Both models are scored on the dataset's ``test`` split. The JSON report is the
only input the promotion gate trusts, and it is stored with the model version so
every deployment can be traced back to the data and numbers that produced it.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
from time import perf_counter
from typing import Any

BACKEND_DIR = Path(__file__).resolve().parents[2]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

DEFAULT_DATASET = Path(__file__).resolve().parent / "datasets"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "reports" / "metrics.json"

def normalize(text: str | None) -> str:
    return re.sub(r"\s+", "", (text or "").upper())


def layout_shape(text: str | None) -> str:
    """Collapse a plate to its layout, e.g. 123T4567 -> 999A9999."""
    normalized = normalize(text)
    return re.sub(r"[A-Z]", "A", re.sub(r"\d", "9", normalized))


def edit_distance(left: str, right: str) -> int:
    previous = list(range(len(right) + 1))
    for row, left_char in enumerate(left, start=1):
        current = [row]
        for column, right_char in enumerate(right, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[column] + 1,
                    previous[column - 1] + (left_char != right_char),
                )
            )
        previous = current
    return previous[-1]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def latest_dataset() -> Path:
    pointer = DEFAULT_DATASET / "latest.json"
    if not pointer.is_file():
        raise SystemExit(
            "No dataset found. Run build_dataset.py first or pass --dataset."
        )
    return Path(json.loads(pointer.read_text(encoding="utf-8"))["path"])


def load_examples(dataset: Path, split: str) -> list[dict[str, Any]]:
    annotations = dataset / f"{split}.csv"
    if not annotations.is_file():
        raise SystemExit(f"Missing split file: {annotations}")
    metadata: dict[str, dict[str, Any]] = {}
    metadata_path = dataset / "metadata.jsonl"
    if metadata_path.is_file():
        for line in metadata_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            metadata[record["image_path"]] = record

    examples: list[dict[str, Any]] = []
    with annotations.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            image_path = (dataset / row["image_path"]).resolve()
            if not image_path.is_file():
                continue
            extra = metadata.get(row["image_path"], {})
            examples.append(
                {
                    "image_path": image_path,
                    "expected": row["plate_text"],
                    "region": row.get("plate_region") or extra.get("country") or "unknown",
                    "origin": extra.get("origin", "base"),
                    "feedback_id": extra.get("feedback_id"),
                }
            )
    return examples


def degrade_examples(
    examples: list[dict[str, Any]], height: int, workdir: Path
) -> list[dict[str, Any]]:
    """Rewrite every example at a realistic detector-crop height.

    A phone capture is much larger than the 410x547 photos in the sample set, but
    the crop the detector returns is still small. Scoring at 20-40 px tall shows
    whether a candidate actually helps in the field instead of only on clean
    training crops.
    """
    import cv2

    workdir.mkdir(parents=True, exist_ok=True)
    degraded: list[dict[str, Any]] = []
    for index, example in enumerate(examples):
        image = cv2.imread(str(example["image_path"]))
        if image is None:
            continue
        source_height, source_width = image.shape[:2]
        width = max(8, round(source_width * height / source_height))
        resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        target = workdir / f"{index:05d}_{example['image_path'].stem}.png"
        if not cv2.imwrite(str(target), resized):
            continue
        item = dict(example)
        item["image_path"] = target
        degraded.append(item)
    return degraded


def run_model(
    model: Path, config: Path, examples: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], float]:
    from fast_plate_ocr import LicensePlateRecognizer

    recognizer = LicensePlateRecognizer(
        onnx_model_path=model,
        plate_config_path=config,
        device="cpu",
    )
    started = perf_counter()
    predictions = recognizer.run(
        [example["image_path"] for example in examples], return_confidence=True
    )
    elapsed = perf_counter() - started
    results: list[dict[str, Any]] = []
    for example, prediction in zip(examples, predictions, strict=True):
        confidence = (
            None if prediction.char_probs is None else float(prediction.char_probs.mean())
        )
        results.append(
            {
                "expected": example["expected"],
                "predicted": prediction.plate,
                "region": example["region"],
                "origin": example["origin"],
                "feedback_id": example["feedback_id"],
                "confidence": confidence,
            }
        )
    return results, elapsed


def block(results: list[dict[str, Any]]) -> dict[str, Any]:
    if not results:
        return {
            "samples": 0,
            "exact": 0.0,
            "exact_count": 0,
            "cer": 0.0,
            "mean_confidence": None,
        }
    errors = 0
    exact = 0
    characters = 0
    confidences = []
    for result in results:
        expected = normalize(result["expected"])
        predicted = normalize(result["predicted"])
        distance = edit_distance(expected, predicted)
        errors += distance
        exact += int(distance == 0 and expected == predicted)
        characters += max(len(expected), 1)
        if result["confidence"] is not None:
            confidences.append(result["confidence"])
    return {
        "samples": len(results),
        "exact": round(exact / len(results), 4),
        "exact_count": exact,
        "cer": round(errors / max(characters, 1), 4),
        "mean_confidence": (
            round(sum(confidences) / len(confidences), 4) if confidences else None
        ),
    }


def summarize(results: list[dict[str, Any]], samples_per_second: float) -> dict[str, Any]:
    by_origin: dict[str, list[dict[str, Any]]] = {}
    by_region: dict[str, list[dict[str, Any]]] = {}
    by_layout: dict[str, list[dict[str, Any]]] = {}
    for result in results:
        by_origin.setdefault(result["origin"], []).append(result)
        by_region.setdefault(result["region"], []).append(result)
        by_layout.setdefault(layout_shape(result["expected"]), []).append(result)
    return {
        "overall": block(results),
        "by_origin": {name: block(items) for name, items in sorted(by_origin.items())},
        "by_region": {name: block(items) for name, items in sorted(by_region.items())},
        "by_layout": {name: block(items) for name, items in sorted(by_layout.items())},
        "inference_ms_per_image": round(1000 / samples_per_second, 1)
        if samples_per_second
        else None,
    }


def evaluate(
    model: Path,
    config: Path,
    examples: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    results, elapsed = run_model(model, config, examples)
    summary = summarize(results, len(examples) / elapsed if elapsed else 0.0)
    summary["model"] = str(model)
    summary["model_sha256"] = file_sha256(model)
    return summary, results


def write_predictions(path: Path, results: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["feedback_id", "origin", "region", "expected", "predicted", "confidence", "edit_distance"]
        )
        for result in results:
            writer.writerow(
                [
                    result["feedback_id"] or "",
                    result["origin"],
                    result["region"],
                    result["expected"],
                    result["predicted"],
                    "" if result["confidence"] is None else f"{result['confidence']:.4f}",
                    edit_distance(normalize(result["expected"]), normalize(result["predicted"])),
                ]
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Candidate ONNX model.")
    parser.add_argument("--config", type=Path, required=True, help="Candidate plate config YAML.")
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--split", default="test")
    parser.add_argument("--baseline-model", type=Path, default=None)
    parser.add_argument("--baseline-config", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--degraded-height",
        type=int,
        default=None,
        help="Also score both models on crops resized to this height in pixels.",
    )
    args = parser.parse_args()

    dataset = args.dataset or latest_dataset()
    if not dataset.is_dir():
        raise SystemExit(f"Dataset not found: {dataset}")
    examples = load_examples(dataset, args.split)
    if args.limit:
        examples = examples[: args.limit]
    if not examples:
        raise SystemExit(f"No examples in {dataset / (args.split + '.csv')}")

    manifest_path = dataset / "manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.is_file()
        else {}
    )

    candidate, candidate_results = evaluate(args.model, args.config, examples)
    report: dict[str, Any] = {
        "dataset": str(dataset),
        "dataset_version": manifest.get("dataset_version"),
        "dataset_hash": manifest.get("content_sha256"),
        "split": args.split,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "samples": len(examples),
        "feedback_samples": sum(1 for example in examples if example["origin"] == "feedback"),
        "candidate": candidate,
        "baseline": None,
    }

    if args.baseline_model:
        baseline_config = args.baseline_config or args.config
        baseline, _ = evaluate(args.baseline_model, baseline_config, examples)
        report["baseline"] = baseline

    if args.degraded_height:
        degraded_dir = args.output.parent / f"degraded_h{args.degraded_height}"
        degraded_examples = degrade_examples(examples, args.degraded_height, degraded_dir)
        if degraded_examples:
            degraded_candidate, _ = evaluate(args.model, args.config, degraded_examples)
            report["degraded"] = {
                "height": args.degraded_height,
                "samples": len(degraded_examples),
                "candidate": degraded_candidate,
                "baseline": None,
            }
            if args.baseline_model:
                degraded_baseline, _ = evaluate(
                    args.baseline_model, args.baseline_config or args.config, degraded_examples
                )
                report["degraded"]["baseline"] = degraded_baseline

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_predictions(args.output.parent / "predictions.csv", candidate_results)

    print(json.dumps({key: report[key] for key in ("dataset_version", "split", "samples")}, indent=2))
    print("candidate:", json.dumps(candidate["overall"]))
    print("candidate by layout:", json.dumps(candidate.get("by_layout")))
    if report["baseline"]:
        print("baseline: ", json.dumps(report["baseline"]["overall"]))
        print("baseline by layout: ", json.dumps(report["baseline"].get("by_layout")))
    degraded = report.get("degraded") or {}
    if degraded.get("candidate"):
        print(f"degraded h={degraded['height']} candidate:", json.dumps(degraded["candidate"]["overall"]))
        if degraded.get("baseline"):
            print(f"degraded h={degraded['height']} baseline: ", json.dumps(degraded["baseline"]["overall"]))
    print(f"report: {args.output}")


if __name__ == "__main__":
    main()

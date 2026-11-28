"""Evaluate a fast-plate-ocr model on a prepared Tunisian split."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from fast_plate_ocr import LicensePlateRecognizer


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SPLIT = ROOT / "backend" / "training" / "tunisian" / "splits" / "test.csv"
DEFAULT_MODEL = ROOT / "backend" / ".cache" / ".cache" / "fast-plate-ocr" / "cct-s-v2-global-model"


def edit_distance(left: str, right: str) -> int:
    previous = list(range(len(right) + 1))
    for row, left_char in enumerate(left, start=1):
        current = [row]
        for column, right_char in enumerate(right, start=1):
            current.append(min(current[-1] + 1, previous[column] + 1, previous[column - 1] + (left_char != right_char)))
        previous = current
    return previous[-1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL / "cct_s_v2_global.onnx")
    parser.add_argument("--config", type=Path, default=DEFAULT_MODEL / "cct_s_v2_global_plate_config.yaml")
    parser.add_argument("--output", type=Path, default=ROOT / "backend" / "training" / "tunisian" / "baseline_predictions.csv")
    args = parser.parse_args()

    with args.split.open(encoding="utf-8", newline="") as source:
        records = list(csv.DictReader(source))
    if not records:
        raise ValueError(f"No records found in {args.split}")

    image_paths = [(args.split.parent / record["image_path"]).resolve() for record in records]
    for path in image_paths:
        if not path.is_file():
            raise FileNotFoundError(path)

    recognizer = LicensePlateRecognizer(
        onnx_model_path=args.model,
        plate_config_path=args.config,
        device="cpu",
    )
    predictions = recognizer.run(image_paths, return_confidence=True)
    errors = [edit_distance(record["plate_text"], prediction.plate) for record, prediction in zip(records, predictions, strict=True)]
    exact = sum(error == 0 for error in errors)
    char_count = sum(len(record["plate_text"]) for record in records)
    error_count = sum(errors)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["image_path", "expected", "predicted", "edit_distance", "confidence", "region"])
        for record, path, prediction, error in zip(records, image_paths, predictions, errors, strict=True):
            confidence = "" if prediction.char_probs is None else float(prediction.char_probs.mean())
            writer.writerow([str(path), record["plate_text"], prediction.plate, error, confidence, prediction.region or ""])

    print(f"samples: {len(records)}")
    print(f"exact plate accuracy: {exact}/{len(records)} = {exact / len(records):.4f}")
    print(f"character error rate: {error_count}/{char_count} = {error_count / char_count:.4f}")
    print(f"predictions: {args.output}")


if __name__ == "__main__":
    main()

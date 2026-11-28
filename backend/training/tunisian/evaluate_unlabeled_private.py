"""Run a qualitative detector plus Tunisian-OCR smoke check on unlabeled full-car photos."""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from pathlib import Path

import cv2
from fast_plate_ocr import LicensePlateRecognizer


ROOT = Path(__file__).resolve().parents[3]
BACKEND_DIR = ROOT / "backend"
sys.path.insert(0, str(BACKEND_DIR))

from detector import detect  # noqa: E402
from image_processing import crop_plate  # noqa: E402


DEFAULT_PRIVATE_DIR = ROOT / "sample" / "tn_data" / "test_private"
DEFAULT_MODEL_DIR = ROOT / "backend" / ".cache" / ".cache" / "fast-plate-ocr" / "cct-s-v2-global-model"
DEFAULT_OUTPUT = ROOT / "backend" / "training" / "tunisian" / "private_smoke_predictions.csv"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=DEFAULT_PRIVATE_DIR)
    parser.add_argument("--model", type=Path, required=True, help="Fine-tuned OCR ONNX model")
    parser.add_argument("--config", type=Path, default=ROOT / "backend" / "training" / "tunisian" / "plate_config.yaml")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    paths = sorted(args.images.glob("*.jpg"), key=lambda path: int(path.stem))
    seen_hashes: set[str] = set()
    unique_paths = []
    duplicate_count = 0
    for path in paths:
        fingerprint = sha256(path)
        if fingerprint in seen_hashes:
            duplicate_count += 1
            continue
        seen_hashes.add(fingerprint)
        unique_paths.append(path)

    recognizer = LicensePlateRecognizer(
        onnx_model_path=args.model,
        plate_config_path=args.config,
        device="cpu",
    )
    detected = 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(
            [
                "image",
                "detected",
                "detector_global_text",
                "global_region",
                "tunisian_ocr_text",
                "tunisian_ocr_confidence",
                "x1",
                "y1",
                "x2",
                "y2",
            ]
        )
        for path in unique_paths:
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                writer.writerow([path.name, False, "unreadable"])
                continue

            results = detect(image)
            if not results:
                writer.writerow([path.name, False])
                continue

            result = results[0]
            box = result.detection.bounding_box
            plate_crop = crop_plate(image, box)
            plate_rgb = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2RGB)
            candidate = recognizer.run_one(plate_rgb, return_confidence=True)
            detected += 1
            global_ocr = result.ocr
            global_text = getattr(global_ocr, "text", None) or ""
            global_region = getattr(global_ocr, "region", None) or ""
            confidence = "" if candidate.char_probs is None else float(candidate.char_probs.mean())
            writer.writerow(
                [
                    path.name,
                    True,
                    global_text,
                    global_region,
                    candidate.plate,
                    confidence,
                    int(box.x1),
                    int(box.y1),
                    int(box.x2),
                    int(box.y2),
                ]
            )

    print(f"private images: {len(paths)}")
    print(f"exact duplicate files skipped: {duplicate_count}")
    print(f"unique images processed: {len(unique_paths)}")
    print(f"plates detected: {detected}/{len(unique_paths)}")
    print("No accuracy is calculated because this private set has no verified labels.")
    print(f"predictions: {args.output}")


if __name__ == "__main__":
    main()

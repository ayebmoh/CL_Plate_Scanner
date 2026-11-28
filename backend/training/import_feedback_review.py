"""Apply reviewer decisions from an edited feedback_review.csv file."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import cv2

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from feedback_store import review_feedback


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_file", type=Path, help="Edited feedback_review.csv with approved/rejected statuses.")
    args = parser.parse_args()
    approved = rejected = unchanged = 0
    with args.csv_file.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"feedback_id", "source_image", "corrected_plate", "country", "plate_type", "bounding_box_json", "status"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            parser.error(f"CSV must include columns: {', '.join(sorted(required))}")
        for row in reader:
            status = (row.get("status") or "").strip().lower()
            if status not in {"approved", "rejected"}:
                continue
            plate = (row.get("corrected_plate") or "").strip()
            country = (row.get("country") or "").strip()
            plate_type = (row.get("plate_type") or "").strip()
            bbox_text = (row.get("bounding_box_json") or "").strip()
            bbox_json = None
            if status == "approved" and not (plate and country and plate_type):
                parser.error(f"Approved feedback {row.get('feedback_id')} must have text, country, and type.")
            if bbox_text:
                try:
                    bbox = json.loads(bbox_text)
                    coordinates = [float(bbox[key]) for key in ("x1", "y1", "x2", "y2")]
                    image_path = (args.csv_file.parent / row["source_image"]).resolve()
                    image = cv2.imread(str(image_path))
                    x1, y1, x2, y2 = coordinates
                    if image is None or not (0 <= x1 < x2 <= image.shape[1] and 0 <= y1 < y2 <= image.shape[0]):
                        raise ValueError("bounding box is outside the source image")
                    bbox_json = json.dumps(dict(zip(("x1", "y1", "x2", "y2"), coordinates)), separators=(",", ":"))
                except (TypeError, ValueError, KeyError, json.JSONDecodeError) as exc:
                    parser.error(f"Invalid bounding box for feedback {row.get('feedback_id')}: {exc}")
            if not review_feedback(
                feedback_id=(row.get("feedback_id") or "").strip(),
                status=status,
                corrected_plate=plate,
                country=country,
                plate_type=plate_type,
                bounding_box_json=bbox_json,
            ):
                unchanged += 1
            elif status == "approved":
                approved += 1
            else:
                rejected += 1
    print(f"Applied review decisions: {approved} approved, {rejected} rejected, {unchanged} unchanged or already reviewed.")


if __name__ == "__main__":
    main()

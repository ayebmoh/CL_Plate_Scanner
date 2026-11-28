"""Validate the Tunisian OCR labels and create repeatable, plate-grouped CSV splits."""

from __future__ import annotations

import argparse
import csv
import random
import re
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "sample" / "tn_data"
IMAGE_DIR = DATA_DIR / "license_plates_recognition_train"
SOURCE_CSV = DATA_DIR / "license_plates_recognition_train.csv"
OUTPUT_DIR = ROOT / "backend" / "training" / "tunisian" / "splits"
LABEL_PATTERN = re.compile(r"[0-9TN]{1,10}\Z")


def read_records() -> list[dict[str, str]]:
    with SOURCE_CSV.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != ["img_id", "text"]:
            raise ValueError(f"Unexpected annotation columns: {reader.fieldnames}")
        records = list(reader)

    seen: set[str] = set()
    for record in records:
        image_id = record["img_id"]
        label = record["text"].strip().upper()
        if image_id in seen:
            raise ValueError(f"Duplicate annotation for {image_id}")
        seen.add(image_id)
        if not LABEL_PATTERN.fullmatch(label):
            raise ValueError(f"Unsupported label characters or length: {image_id}: {label!r}")
        if not (IMAGE_DIR / image_id).is_file():
            raise FileNotFoundError(IMAGE_DIR / image_id)
        record["text"] = label
    return records


def assign_groups(records: list[dict[str, str]], seed: int) -> dict[str, str]:
    by_label: dict[str, list[dict[str, str]]] = defaultdict(list)
    for record in records:
        by_label[record["text"]].append(record)

    # Keep every instance of a repeated plate string in one split to avoid leakage.
    rng = random.Random(seed)
    labels_by_family: dict[str, list[str]] = defaultdict(list)
    for label in by_label:
        labels_by_family["N" if "N" in label else "T"].append(label)

    assignment: dict[str, str] = {}
    targets = {"train": 0.8 * len(records), "validation": 0.1 * len(records), "test": 0.1 * len(records)}
    counts = {split: 0 for split in targets}

    # Reserve the two rare N labels across train and test when both are available.
    n_labels = labels_by_family.get("N", [])
    rng.shuffle(n_labels)
    n_labels.sort(key=lambda label: len(by_label[label]), reverse=True)
    if len(n_labels) > 1:
        assignment[n_labels[0]] = "train"
        assignment[n_labels[1]] = "test"
        counts["train"] += len(by_label[n_labels[0]])
        counts["test"] += len(by_label[n_labels[1]])

    for family, labels in labels_by_family.items():
        if family == "N" and len(n_labels) > 1:
            labels = [label for label in labels if label not in assignment]
        else:
            rng.shuffle(labels)
        labels.sort(key=lambda label: len(by_label[label]), reverse=True)
        for label in labels:
            split = min(targets, key=lambda candidate: counts[candidate] / targets[candidate])
            assignment[label] = split
            counts[split] += len(by_label[label])
    return assignment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    records = read_records()
    assignments = assign_groups(records, args.seed)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for split in ("train", "validation", "test"):
        split_records = [record for record in records if assignments[record["text"]] == split]
        output_path = OUTPUT_DIR / f"{split}.csv"
        with output_path.open("w", encoding="utf-8", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(["image_path", "plate_text"])
            for record in split_records:
                relative_image = Path("../../../../sample/tn_data/license_plates_recognition_train") / record["img_id"]
                writer.writerow([relative_image.as_posix(), record["text"]])
        print(f"{split}: {len(split_records)} images, {len({r['text'] for r in split_records})} unique labels -> {output_path}")

    split_by_label: dict[str, str] = {}
    for record in records:
        split = assignments[record["text"]]
        previous = split_by_label.setdefault(record["text"], split)
        if previous != split:
            raise RuntimeError(f"Plate label leaked across splits: {record['text']}")


if __name__ == "__main__":
    main()

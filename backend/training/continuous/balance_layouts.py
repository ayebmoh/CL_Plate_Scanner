"""Oversample rare plate layouts in a dataset's train split.

Overall accuracy hides rare layouts because the label set is dominated by
``XXXTXXXX``. Copying rare rows in ``train.csv`` gives the model more looks at
them, but ``validation.csv`` and ``test.csv`` must stay frozen so the candidate
is compared with the active model on the same held-out rows. Augmentation must
stay on, otherwise the duplicated rows teach the model one photo each.

The rewrite is idempotent: a layout already at or above its target is left
alone. Usage::

    python training/continuous/balance_layouts.py --dataset training/continuous/datasets/layout-balanced-v1
    python training/continuous/balance_layouts.py --dataset <dir> --target 99A99=60 --target 999A99=60
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

DEFAULT_TARGETS = {
    "99A99": 40,  # XXTXX
    "99A999": 60,  # XXTXXX
    "999A99": 60,  # XXXTXX
    "999A999": 96,  # XXXTXXX
    "999999A": 20,  # six-digit legacy / FCR with country mark
}
FIELDNAMES = ["image_path", "plate_text", "plate_region"]


def layout_shape(text: str) -> str:
    """Collapse a plate to its layout, e.g. 123T4567 -> 999A9999."""
    normalized = re.sub(r"\s+", "", (text or "").upper())
    return re.sub(r"[A-Z]", "A", re.sub(r"\d", "9", normalized))


def parse_target(value: str) -> tuple[str, int]:
    shape, _, count = value.partition("=")
    if not shape or not count.isdigit():
        raise argparse.ArgumentTypeError(f"expected SHAPE=COUNT, got {value!r}")
    return layout_shape(shape), int(count)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument(
        "--target",
        type=parse_target,
        action="append",
        default=[],
        metavar="SHAPE=COUNT",
        help="Override or add a target; may be repeated.",
    )
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    train_path = args.dataset / "train.csv"
    if not train_path.is_file():
        raise SystemExit(f"Missing {train_path}")

    targets = dict(DEFAULT_TARGETS)
    targets.update(dict(args.target))

    with train_path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or FIELDNAMES
        rows = list(reader)

    by_shape: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_shape[layout_shape(row["plate_text"])].append(row)

    before = Counter(layout_shape(row["plate_text"]) for row in rows)
    extra: list[dict[str, str]] = []
    for shape, target in sorted(targets.items()):
        candidates = by_shape.get(shape, [])
        if not candidates:
            print(f"skip {shape}: no training rows")
            continue
        for index in range(max(0, target - len(candidates))):
            extra.append(dict(candidates[index % len(candidates)]))

    random.Random(args.seed).shuffle(extra)
    combined = rows + extra
    after = Counter(layout_shape(row["plate_text"]) for row in combined)

    print("before:", dict(before.most_common()))
    print("after: ", dict(after.most_common()))
    print(f"train rows: {len(rows)} -> {len(combined)} (+{len(extra)})")
    if args.dry_run:
        print("dry run: train.csv not rewritten")
        return
    if not extra:
        print("nothing to do")
        return

    with train_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(combined)

    manifest_path = args.dataset / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest.setdefault("splits", {})["train"] = len(combined)
        previous = manifest.get("layout_oversampling") or {}
        manifest["layout_oversampling"] = {
            "targets": targets,
            "before": dict(before),
            "after": dict(after),
            "source_rows": previous.get("source_rows", len(rows)),
            "seed": args.seed,
        }
        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print("updated", manifest_path)


if __name__ == "__main__":
    main()

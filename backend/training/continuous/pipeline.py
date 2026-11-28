"""One-command continuous-learning pipeline: dataset → fine-tune → gate → register.

Examples
--------
Dry run (builds the dataset and prints every command, changes no model):

    backend\\.venv\\Scripts\\python.exe backend\\training\\continuous\\pipeline.py --dry-run

Full run that registers a candidate (still not deployed):

    backend\\.venv\\Scripts\\python.exe backend\\training\\continuous\\pipeline.py

Register and activate, then hot reload a running API:

    backend\\.venv\\Scripts\\python.exe backend\\training\\continuous\\pipeline.py `
        --promote --server http://127.0.0.1:8000 --key $env:FEEDBACK_API_KEY
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

BACKEND_DIR = Path(__file__).resolve().parents[2]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from feedback_store import mark_feedback_used  # noqa: E402
from model_registry import active_model, bootstrap_bundled_model, initialize_model_registry  # noqa: E402

CONTINUOUS_DIR = Path(__file__).resolve().parent
TUNISIAN_DIR = BACKEND_DIR / "training" / "tunisian"
RUNS_DIR = CONTINUOUS_DIR / "runs"
DATASETS_DIR = CONTINUOUS_DIR / "datasets"
DEFAULT_PLATE_CONFIG = TUNISIAN_DIR / "plate_config.yaml"
DEFAULT_MODEL_CONFIG = TUNISIAN_DIR / "pretrained" / "cct_s_v2_global_model_config.yaml"
DEFAULT_AUGMENTATION = TUNISIAN_DIR / "augmentation_detector_crop.yaml"
DEFAULT_BASE_SPLITS = TUNISIAN_DIR / "splits"


def run_command(command: list[str], *, env: dict[str, str] | None = None) -> None:
    print("\n$", " ".join(str(part) for part in command), flush=True)
    subprocess.run(command, check=True, cwd=BACKEND_DIR, env=env)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def latest_dataset() -> Path | None:
    pointer = DATASETS_DIR / "latest.json"
    if not pointer.is_file():
        return None
    path = Path(read_json(pointer)["path"])
    return path if path.is_dir() else None


def dataset_feedback_ids(dataset: Path) -> list[str]:
    manifest = dataset / "manifest.json"
    if not manifest.is_file():
        return []
    ids = read_json(manifest).get("feedback", {}).get("feedback_ids") or []
    return [value for value in ids if value]


def csv_row_count(path: Path) -> int:
    if not path.is_file():
        return 0
    with path.open(encoding="utf-8-sig") as handle:
        return max(0, sum(1 for _ in handle) - 1)


def newest_training_run(root: Path, after: float) -> Path | None:
    if not root.is_dir():
        return None
    candidates = [
        path
        for path in root.iterdir()
        if path.is_dir()
        and (path / "best.keras").is_file()
        and path.stat().st_mtime >= after
    ]
    return max(candidates, key=lambda path: path.stat().st_mtime) if candidates else None


def default_weights() -> Path:
    candidates: list[Path] = []
    for root in (TUNISIAN_DIR / "runs", RUNS_DIR):
        if root.is_dir():
            candidates.extend(root.glob("*/best.keras"))
    if candidates:
        return max(candidates, key=lambda path: path.stat().st_mtime)
    return TUNISIAN_DIR / "pretrained" / "cct_s_v2_global.keras"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=None, help="Reuse a built dataset.")
    parser.add_argument("--base-splits", type=Path, default=DEFAULT_BASE_SPLITS)
    parser.add_argument("--no-base", action="store_true", help="Train only on feedback.")
    parser.add_argument("--min-new", type=int, default=10, help="Minimum new feedback rows.")
    parser.add_argument("--min-train", type=int, default=20, help="Minimum train examples.")
    parser.add_argument("--weights", type=Path, default=None, help="Keras checkpoint to fine-tune.")
    parser.add_argument("--model-config", type=Path, default=DEFAULT_MODEL_CONFIG)
    parser.add_argument("--plate-config", type=Path, default=DEFAULT_PLATE_CONFIG)
    parser.add_argument(
        "--augmentation",
        type=lambda value: Path(value) if value.strip() else None,
        default=DEFAULT_AUGMENTATION,
        help="Albumentations YAML for training. Pass an empty string for the package default.",
    )
    parser.add_argument(
        "--degraded-eval-height",
        type=int,
        default=28,
        help="Also gate on crops resized to this height (0 disables).",
    )
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.00005)
    parser.add_argument("--promote", action="store_true", help="Activate after passing the gate.")
    parser.add_argument("--server", default=None, help="API origin to hot reload after promoting.")
    parser.add_argument("--key", default=None, help="FEEDBACK_API_KEY for the reload request.")
    parser.add_argument("--dry-run", action="store_true", help="Build data and print commands only.")
    parser.add_argument("--force", action="store_true", help="Continue with too little feedback.")
    args = parser.parse_args()

    dataset = args.dataset.resolve() if args.dataset else None
    if dataset is None:
        command = [
            sys.executable,
            str(CONTINUOUS_DIR / "build_dataset.py"),
        ]
        if args.no_base:
            command.append("--no-base")
        else:
            command.extend(["--base-splits", str(args.base_splits)])
        run_command(command)
        dataset = latest_dataset()
        if dataset is None:
            raise SystemExit("Dataset build did not produce datasets/latest.json.")

    feedback_ids = dataset_feedback_ids(dataset)
    train_rows = csv_row_count(dataset / "train.csv")
    validation_rows = csv_row_count(dataset / "validation.csv")
    test_rows = csv_row_count(dataset / "test.csv")
    print(
        f"\nDataset {dataset}: train={train_rows} validation={validation_rows} "
        f"test={test_rows} feedback={len(feedback_ids)}"
    )

    if len(feedback_ids) < args.min_new and not args.force:
        print(
            f"Only {len(feedback_ids)} approved feedback examples, need {args.min_new}. "
            "Review more feedback first (GET /feedback/queue) or pass --force."
        )
        return
    if train_rows < args.min_train and not args.force:
        print(f"Only {train_rows} training rows, need {args.min_train}. Pass --force to override.")
        return

    weights = (args.weights or default_weights()).resolve()
    if not weights.is_file():
        raise SystemExit(
            f"Keras checkpoint not found: {weights}\n"
            "Continuous fine-tuning needs the archived .keras checkpoint. "
            "Pass --weights path/to/best.keras."
        )

    initialize_model_registry()
    bootstrap_bundled_model()
    baseline = active_model("ocr_tunisian") or {}
    baseline_version = baseline.get("version")
    baseline_model = Path(baseline.get("artifact", "")) if baseline else None
    baseline_config = Path(baseline.get("config", "")) if baseline else None
    if baseline_model is None or not baseline_model.is_file():
        baseline_model = BACKEND_DIR / "models" / "tunisian_ocr.onnx"
        baseline_config = BACKEND_DIR / "models" / "tunisian_plate_config.yaml"
    if baseline_config is None or not baseline_config.is_file():
        baseline_config = args.plate_config

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_root = RUNS_DIR / timestamp
    metrics_path = run_root / "metrics.json"
    env = dict(os.environ)
    env["KERAS_BACKEND"] = "tensorflow"
    env["PYTHONUNBUFFERED"] = "1"

    train_command = [
        sys.executable,
        "-m",
        "fast_plate_ocr.cli.train",
        "--model-config-file",
        str(args.model_config),
        "--plate-config-file",
        str(args.plate_config),
        "--annotations",
        str(dataset / "train.csv"),
        "--val-annotations",
        str(dataset / "validation.csv"),
        "--validate-dataset",
        "error",
        "--weights-path",
        str(weights),
        "--epochs",
        str(args.epochs),
        "--batch-size",
        str(args.batch_size),
        "--lr",
        str(args.lr),
        "--early-stopping-patience",
        "5",
        "--early-stopping-metric",
        "val_plate_char_acc",
        "--seed",
        "42",
        "--output-dir",
        str(run_root),
    ]
    if args.augmentation:
        if not args.augmentation.is_file():
            raise SystemExit(f"Augmentation file not found: {args.augmentation}")
        train_command.extend(["--augmentation-path", str(args.augmentation)])
    export_command = [
        sys.executable,
        str(TUNISIAN_DIR / "export_tunisian_onnx.py"),
        "--model",
        "<run>/best.keras",
        "--plate-config-file",
        str(args.plate_config),
        "--save-dir",
        "<run>",
    ]
    evaluate_command = [
        sys.executable,
        str(CONTINUOUS_DIR / "evaluate_candidate.py"),
        "--model",
        "<run>/best.onnx",
        "--config",
        str(args.plate_config),
        "--dataset",
        str(dataset),
        "--baseline-model",
        str(baseline_model),
        "--baseline-config",
        str(baseline_config),
        "--output",
        str(metrics_path),
    ]
    if args.degraded_eval_height:
        evaluate_command.extend(["--degraded-height", str(args.degraded_eval_height)])
    promote_command = [
        sys.executable,
        str(CONTINUOUS_DIR / "promote_model.py"),
        "--metrics",
        str(metrics_path),
        "--model",
        "<run>/best.onnx",
        "--config",
        str(args.plate_config),
        "--trained-on",
        str(train_rows),
        "--base-version",
        str(baseline_version or ""),
    ]
    if args.promote:
        promote_command.append("--promote")
        if args.server:
            promote_command.extend(["--server", args.server])
        if args.key:
            promote_command.extend(["--key", args.key])

    print("\nPlan:")
    print("  weights:", weights)
    print("  baseline:", baseline_version, baseline_model)
    print("  augmentation:", args.augmentation or "package default")
    print("  evaluate real-crop height:", args.degraded_eval_height or "off")
    print("  run:", run_root)

    if args.dry_run:
        for command in (train_command, export_command, evaluate_command, promote_command):
            print("\n$", " ".join(command))
        print("\nDry run: nothing was trained or deployed.")
        return

    started = time.time()
    run_command(train_command, env=env)
    run_dir = newest_training_run(run_root, started) or run_root
    best_keras = run_dir / "best.keras"
    if not best_keras.is_file():
        raise SystemExit(f"Training finished without best.keras in {run_dir}")

    resolved_export = [
        str(run_dir / "best.keras") if part == "<run>/best.keras" else str(run_dir) if part == "<run>" else part
        for part in export_command
    ]
    run_command(resolved_export, env=env)
    best_onnx = run_dir / "best.onnx"
    if not best_onnx.is_file():
        raise SystemExit(f"Export did not produce {best_onnx}")

    resolved_evaluate = [
        str(best_onnx) if part == "<run>/best.onnx" else part for part in evaluate_command
    ]
    run_command(resolved_evaluate, env=env)

    resolved_promote = [
        str(best_onnx) if part == "<run>/best.onnx" else part for part in promote_command
    ]
    try:
        run_command(resolved_promote, env=env)
    except subprocess.CalledProcessError as exc:
        print(f"\nPromotion command exited with {exc.returncode}. No model was activated.")
        raise SystemExit(exc.returncode) from exc

    if args.promote:
        updated = mark_feedback_used(feedback_ids, run_root.name)
        print(f"\nMarked {updated} feedback rows as used by run {run_root.name}.")
    else:
        print(
            "\nCandidate registered but not active. Inspect "
            f"{metrics_path} and promote with --promote."
        )


if __name__ == "__main__":
    main()

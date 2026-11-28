"""Model version registry for the OCR specialists.

The serving process never reads a checkpoint that has not been evaluated. Every
candidate is recorded with its metrics and only becomes ``active`` after the
gate in ``training/continuous/promote_model.py`` accepts it. The registry lives
in the same SQLite file as the feedback queue, so a single mounted volume keeps
both the labels and the model history.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
import sqlite3
from typing import Any

from feedback_store import BACKEND_DIR, connect, utc_now


logger = logging.getLogger("license_plate_scanner.models")

MODELS_DIR = BACKEND_DIR / "models"
VERSIONS_DIR = MODELS_DIR / "versions"
BUNDLED_MODELS: dict[str, tuple[Path, Path | None]] = {
    "ocr_tunisian": (MODELS_DIR / "tunisian_ocr.onnx", MODELS_DIR / "tunisian_plate_config.yaml"),
}
BUNDLED_VERSION = "bundled-tunisian-v1"

VALID_STATUSES = {"candidate", "active", "retired", "rejected"}


def initialize_model_registry() -> None:
    with connect() as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS model_registry (
                version TEXT PRIMARY KEY,
                kind TEXT NOT NULL,
                created_at TEXT NOT NULL,
                status TEXT NOT NULL,
                artifact_path TEXT NOT NULL,
                config_path TEXT,
                sha256 TEXT NOT NULL,
                base_version TEXT,
                dataset_version TEXT,
                trained_on_count INTEGER NOT NULL DEFAULT 0,
                metrics_json TEXT NOT NULL DEFAULT '{}',
                notes TEXT
            )
            """
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_model_kind_status ON model_registry(kind, status)"
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_model_created ON model_registry(created_at)"
        )


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(BACKEND_DIR).as_posix()
    except ValueError:
        return str(path.resolve())


def resolve_path(relative: str | None) -> Path | None:
    if not relative:
        return None
    path = Path(relative)
    if not path.is_absolute():
        path = BACKEND_DIR / path
    return path


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    data = dict(row)
    data["metrics"] = json.loads(data.pop("metrics_json") or "{}")
    data["artifact"] = str(resolve_path(data["artifact_path"]) or "")
    data["config"] = str(resolve_path(data.get("config_path")) or "")
    return data


def register_model(
    *,
    version: str,
    kind: str,
    artifact_path: Path,
    config_path: Path | None,
    metrics: dict[str, Any],
    base_version: str | None = None,
    dataset_version: str | None = None,
    trained_on_count: int = 0,
    notes: str | None = None,
    status: str = "candidate",
) -> None:
    if status not in VALID_STATUSES:
        raise ValueError(f"Unsupported model status: {status}")
    if not artifact_path.is_file():
        raise FileNotFoundError(artifact_path)
    with connect() as connection:
        existing = connection.execute(
            "SELECT 1 FROM model_registry WHERE version = ?", (version,)
        ).fetchone()
        if existing:
            raise ValueError(f"Model version already registered: {version}")
        connection.execute(
            """
            INSERT INTO model_registry (
                version, kind, created_at, status, artifact_path, config_path,
                sha256, base_version, dataset_version, trained_on_count,
                metrics_json, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                version,
                kind,
                utc_now(),
                status,
                _relative(artifact_path),
                _relative(config_path) if config_path else None,
                file_sha256(artifact_path),
                base_version,
                dataset_version,
                trained_on_count,
                json.dumps(metrics, separators=(",", ":")),
                notes,
            ),
        )


def active_model(kind: str) -> dict[str, Any] | None:
    try:
        with connect() as connection:
            row = connection.execute(
                "SELECT * FROM model_registry WHERE kind = ? AND status = 'active' "
                "ORDER BY created_at DESC LIMIT 1",
                (kind,),
            ).fetchone()
    except sqlite3.OperationalError:
        return None
    return _row_to_dict(row) if row else None


def model_by_version(version: str) -> dict[str, Any] | None:
    try:
        with connect() as connection:
            row = connection.execute(
                "SELECT * FROM model_registry WHERE version = ?", (version,)
            ).fetchone()
    except sqlite3.OperationalError:
        return None
    return _row_to_dict(row) if row else None


def list_models(kind: str | None = None) -> list[dict[str, Any]]:
    try:
        with connect() as connection:
            if kind:
                rows = connection.execute(
                    "SELECT * FROM model_registry WHERE kind = ? ORDER BY created_at DESC",
                    (kind,),
                ).fetchall()
            else:
                rows = connection.execute(
                    "SELECT * FROM model_registry ORDER BY created_at DESC"
                ).fetchall()
    except sqlite3.OperationalError:
        return []
    return [_row_to_dict(row) for row in rows]


def activate_model(kind: str, version: str) -> bool:
    try:
        with connect() as connection:
            row = connection.execute(
                "SELECT * FROM model_registry WHERE kind = ? AND version = ?",
                (kind, version),
            ).fetchone()
            if row is None:
                return False
            connection.execute(
                "UPDATE model_registry SET status = 'retired' "
                "WHERE kind = ? AND status = 'active'",
                (kind,),
            )
            connection.execute(
                "UPDATE model_registry SET status = 'active' WHERE version = ?",
                (version,),
            )
    except sqlite3.OperationalError:
        return False
    logger.info("Activated %s model %s", kind, version)
    return True


def bootstrap_bundled_model() -> None:
    """Make the packaged ONNX model the baseline for the first evaluation."""
    for kind, (artifact, config) in BUNDLED_MODELS.items():
        if active_model(kind) is not None:
            continue
        if not artifact.is_file():
            continue
        metrics: dict[str, Any] = {}
        metrics_file = artifact.with_suffix(".metrics.json")
        if metrics_file.is_file():
            try:
                metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                metrics = {}
        try:
            register_model(
                version=BUNDLED_VERSION if kind == "ocr_tunisian" else f"bundled-{kind}",
                kind=kind,
                artifact_path=artifact,
                config_path=config,
                metrics=metrics,
                dataset_version="sample/tn_data@900",
                trained_on_count=720,
                notes="Packaged baseline model shipped with the app.",
                status="active",
            )
            logger.info("Registered bundled %s model as active baseline", kind)
        except ValueError:
            # Another process won the bootstrap race; nothing to do.
            pass


def resolve_active_model(
    kind: str, fallback_artifact: Path, fallback_config: Path | None
) -> tuple[str, Path, Path | None]:
    """Return the active artifact, falling back to the bundled file on disk."""
    active = active_model(kind)
    if active:
        artifact = resolve_path(active["artifact_path"])
        config = resolve_path(active.get("config_path"))
        if artifact and artifact.is_file() and (config is None or config.is_file()):
            return active["version"], artifact, config
        logger.warning(
            "Active %s model %s is missing on disk; using the bundled model",
            kind,
            active["version"],
        )
    return f"bundled:{kind}", fallback_artifact, fallback_config


def registry_status() -> dict[str, Any]:
    models = list_models()
    return {
        "enabled": os.getenv("MODEL_REGISTRY_ENABLED", "true").lower()
        not in {"0", "false", "no"},
        "models": models,
    }

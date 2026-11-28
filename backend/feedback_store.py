"""Feedback storage that powers the continuous-learning loop.

Lifecycle of one row::

    pending_review ──► approved ──► exported ──► used in a training run
                   └► rejected
                   └► superseded (duplicate of an earlier upload)

Rows never leave the database automatically. Training scripts read only
``approved`` rows, and a candidate model still has to pass the evaluation gate
in ``training/continuous`` before it can be activated.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import re
import sqlite3
from typing import Any
from uuid import uuid4

import cv2
import numpy as np


BACKEND_DIR = Path(__file__).resolve().parent
DEFAULT_DATABASE = BACKEND_DIR / "data" / "plate_feedback.sqlite3"

REVIEW_STATUSES = {"pending_review", "approved", "rejected", "superseded"}
AUTO_APPROVE_CONFIRMATIONS = os.getenv("FEEDBACK_AUTO_APPROVE_CONFIRMATIONS", "true").strip().lower() not in {
    "0",
    "false",
    "no",
}
CONFIRMATION_MIN_CONFIDENCE = float(os.getenv("FEEDBACK_CONFIRMATION_MIN_CONFIDENCE", "0.85"))
AGREEMENT_THRESHOLD = int(os.getenv("FEEDBACK_AUTO_APPROVE_AGREEMENTS", "3"))

_EXTRA_COLUMNS: tuple[tuple[str, str], ...] = (
    ("source", "TEXT NOT NULL DEFAULT 'scan'"),
    ("scan_id", "TEXT"),
    ("device_id", "TEXT"),
    ("platform", "TEXT"),
    ("client_version", "TEXT"),
    ("ocr_confidence", "REAL"),
    ("detector_confidence", "REAL"),
    ("scan_ms", "INTEGER"),
    ("image_sha256", "TEXT"),
    ("perceptual_hash", "TEXT"),
    ("duplicate_of", "TEXT"),
    ("split", "TEXT"),
    ("agreement_count", "INTEGER NOT NULL DEFAULT 1"),
    ("label_source", "TEXT NOT NULL DEFAULT 'human'"),
    ("reviewer", "TEXT"),
    ("review_note", "TEXT"),
    ("reviewed_at", "TEXT"),
    ("used_in_training_run", "TEXT"),
)


def database_path() -> Path:
    configured = os.getenv("PLATE_FEEDBACK_DB", "").strip()
    path = Path(configured) if configured else DEFAULT_DATABASE
    if not path.is_absolute():
        path = BACKEND_DIR / path
    return path


def connect() -> sqlite3.Connection:
    path = database_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=30)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_feedback_store() -> None:
    with connect() as connection:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS plate_feedback (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                image BLOB NOT NULL,
                image_mime TEXT NOT NULL,
                source_filename TEXT NOT NULL,
                detected INTEGER NOT NULL,
                predicted_plate TEXT,
                predicted_region TEXT,
                predicted_model TEXT,
                corrected_plate TEXT NOT NULL,
                country TEXT NOT NULL,
                plate_type TEXT NOT NULL,
                bounding_box_json TEXT,
                status TEXT NOT NULL DEFAULT 'pending_review'
            )
            """
        )
        existing = {
            row["name"] for row in connection.execute("PRAGMA table_info(plate_feedback)")
        }
        for column, definition in _EXTRA_COLUMNS:
            if column not in existing:
                connection.execute(
                    f"ALTER TABLE plate_feedback ADD COLUMN {column} {definition}"
                )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_feedback_status ON plate_feedback(status)"
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_feedback_sha ON plate_feedback(image_sha256)"
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_feedback_created ON plate_feedback(created_at)"
        )


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def image_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def perceptual_hash(data: bytes) -> str | None:
    """64-bit average-difference hash used for near-duplicate reporting."""
    try:
        image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if image is None or image.size == 0:
            return None
        small = cv2.resize(image, (9, 8), interpolation=cv2.INTER_AREA)
        bits = 0
        for value in (small[:, 1:] > small[:, :-1]).flatten():
            bits = (bits << 1) | int(value)
        return f"{bits:016x}"
    except Exception:  # pragma: no cover - defensive for exotic uploads
        return None


def normalize_plate_text(text: str) -> str:
    return re.sub(r"[^0-9A-Z]", "", text.upper())


def plate_family_key(country: str, plate_type: str, plate_text: str) -> str:
    return "|".join(
        (
            country.strip().lower(),
            plate_type.strip().lower(),
            normalize_plate_text(plate_text),
        )
    )


def split_for_key(key: str) -> str:
    """Deterministic 80/10/10 split so the same plate never leaks across sets."""
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    value = int.from_bytes(digest[:4], "big") / 2**32
    if value < 0.8:
        return "train"
    if value < 0.9:
        return "validation"
    return "test"


def assign_split(
    connection: sqlite3.Connection, country: str, plate_type: str, plate_text: str
) -> str:
    key = plate_family_key(country, plate_type, plate_text)
    rows = connection.execute(
        "SELECT country, plate_type, corrected_plate, split FROM plate_feedback "
        "WHERE split IS NOT NULL"
    ).fetchall()
    for row in rows:
        if plate_family_key(row["country"], row["plate_type"], row["corrected_plate"]) == key:
            return row["split"]
    return split_for_key(key)


def _candidate_duplicate(
    connection: sqlite3.Connection, sha: str, excluded_id: str, corrected_plate: str
) -> sqlite3.Row | None:
    """Return an earlier upload of the same image and label.

    The same photo with a *different* correction is not a duplicate: it is a
    disagreement that a reviewer has to settle, so it is stored as its own row.
    """
    rows = connection.execute(
        "SELECT * FROM plate_feedback WHERE image_sha256 = ? AND id != ? "
        "ORDER BY created_at",
        (sha, excluded_id),
    ).fetchall()
    wanted = normalize_plate_text(corrected_plate)
    for row in rows:
        if normalize_plate_text(row["corrected_plate"] or "") == wanted:
            return row
    return None


def _image_split(connection: sqlite3.Connection, sha: str, excluded_id: str) -> str | None:
    """Keep every label for one image in a single dataset split."""
    row = connection.execute(
        "SELECT split FROM plate_feedback WHERE image_sha256 = ? AND id != ? "
        "AND split IS NOT NULL ORDER BY created_at LIMIT 1",
        (sha, excluded_id),
    ).fetchone()
    return row["split"] if row else None


def _reopen_conflicting_auto_labels(
    connection: sqlite3.Connection, sha: str, excluded_id: str
) -> int:
    """Demote an auto-approved label when another label arrives for the image."""
    cursor = connection.execute(
        """
        UPDATE plate_feedback
        SET status = 'pending_review', label_source = 'human',
            reviewer = NULL, reviewed_at = NULL
        WHERE image_sha256 = ? AND id != ? AND status = 'approved'
          AND reviewer LIKE 'auto:%'
        """,
        (sha, excluded_id),
    )
    return cursor.rowcount


def _update_agreement(
    connection: sqlite3.Connection, primary: sqlite3.Row, device_id: str | None
) -> int:
    """Count independent devices that submitted the *same* text for this image."""
    rows = connection.execute(
        "SELECT corrected_plate, device_id FROM plate_feedback " "WHERE image_sha256 = ?",
        (primary["image_sha256"],),
    ).fetchall()
    wanted = normalize_plate_text(primary["corrected_plate"] or "")
    devices = {
        row["device_id"]
        for row in rows
        if row["device_id"]
        and normalize_plate_text(row["corrected_plate"] or "") == wanted
    }
    if device_id:
        devices.add(device_id)
    count = max(len(devices), int(primary["agreement_count"] or 1))
    if primary["agreement_count"] != count:
        connection.execute(
            "UPDATE plate_feedback SET agreement_count = ? WHERE id = ?",
            (count, primary["id"]),
        )
    return count


# --------------------------------------------------------------------------- #
# Writing feedback
# --------------------------------------------------------------------------- #


def save_feedback(
    *,
    image: bytes,
    image_mime: str,
    source_filename: str,
    detected: bool,
    predicted_plate: str | None,
    predicted_region: str | None,
    predicted_model: str | None,
    corrected_plate: str,
    country: str,
    plate_type: str,
    bounding_box_json: str | None,
    source: str = "scan",
    scan_id: str | None = None,
    device_id: str | None = None,
    platform: str | None = None,
    client_version: str | None = None,
    ocr_confidence: float | None = None,
    detector_confidence: float | None = None,
    scan_ms: int | None = None,
) -> dict[str, Any]:
    feedback_id = uuid4().hex
    created_at = utc_now()
    sha = image_sha256(image)
    phash = perceptual_hash(image)

    with connect() as connection:
        # One image must live in one split, even if reviewers disagree on its text.
        split = _image_split(connection, sha, feedback_id) or assign_split(
            connection, country, plate_type, corrected_plate
        )
        duplicate = _candidate_duplicate(connection, sha, feedback_id, corrected_plate)

        confirmed = (
            source == "confirmation"
            and predicted_plate is not None
            and normalize_plate_text(predicted_plate) == normalize_plate_text(corrected_plate)
            and ocr_confidence is not None
            and ocr_confidence >= CONFIRMATION_MIN_CONFIDENCE
        )
        status = "approved" if confirmed and AUTO_APPROVE_CONFIRMATIONS else "pending_review"
        label_source = "confirmation" if status == "approved" else "human"
        reviewed_at = created_at if status == "approved" else None
        reviewer = "auto:confirmation" if status == "approved" else None

        if duplicate is not None:
            status = "superseded"
            duplicate_of = duplicate["id"]
        else:
            duplicate_of = None

        connection.execute(
            """
            INSERT INTO plate_feedback (
                id, created_at, image, image_mime, source_filename, detected,
                predicted_plate, predicted_region, predicted_model, corrected_plate,
                country, plate_type, bounding_box_json, status, source, scan_id,
                device_id, platform, client_version, ocr_confidence,
                detector_confidence, scan_ms, image_sha256, perceptual_hash,
                duplicate_of, split, label_source, reviewer, reviewed_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                feedback_id,
                created_at,
                sqlite3.Binary(image),
                image_mime,
                source_filename,
                int(detected),
                predicted_plate,
                predicted_region,
                predicted_model,
                corrected_plate,
                country,
                plate_type,
                bounding_box_json,
                status,
                source,
                scan_id,
                device_id,
                platform,
                client_version,
                ocr_confidence,
                detector_confidence,
                scan_ms,
                sha,
                phash,
                duplicate_of,
                split,
                label_source,
                reviewer,
                reviewed_at,
            ),
        )

        agreement_count = 1
        reopened = 0
        if duplicate is not None:
            agreement_count = _update_agreement(connection, duplicate, device_id)
            if (
                AGREEMENT_THRESHOLD > 0
                and agreement_count >= AGREEMENT_THRESHOLD
                and duplicate["status"] == "pending_review"
            ):
                connection.execute(
                    """
                    UPDATE plate_feedback
                    SET status = 'approved', label_source = 'auto_agreement',
                        reviewer = 'auto:agreement', reviewed_at = ?
                    WHERE id = ?
                    """,
                    (utc_now(), duplicate["id"]),
                )
        else:
            # A new label for a known image contradicts any auto-approval, so put
            # the earlier row back in the human queue instead of silently keeping
            # both labels.
            reopened = _reopen_conflicting_auto_labels(connection, sha, feedback_id)

    return {
        "feedback_id": feedback_id,
        "status": status,
        "duplicate_of": duplicate_of,
        "split": split,
        "agreement_count": agreement_count,
        "reopened_auto_labels": reopened,
    }


# --------------------------------------------------------------------------- #
# Reading feedback
# --------------------------------------------------------------------------- #


def pending_feedback() -> list[dict[str, Any]]:
    return feedback_with_status("pending_review")


def feedback_with_status(
    status: str, *, include_duplicates: bool = False
) -> list[dict[str, Any]]:
    if status not in REVIEW_STATUSES:
        raise ValueError("Unsupported feedback status.")
    query = "SELECT * FROM plate_feedback WHERE status = ?"
    if not include_duplicates:
        query += " AND duplicate_of IS NULL"
    query += " ORDER BY created_at, id"
    with connect() as connection:
        rows = connection.execute(query, (status,)).fetchall()
    return [dict(row) for row in rows]


def feedback_image(feedback_id: str) -> tuple[bytes, str] | None:
    with connect() as connection:
        row = connection.execute(
            "SELECT image, image_mime FROM plate_feedback WHERE id = ?", (feedback_id,)
        ).fetchone()
    if row is None:
        return None
    return bytes(row["image"]), row["image_mime"]


def feedback_stats() -> dict[str, Any]:
    with connect() as connection:
        totals = {
            row["status"]: row["count"]
            for row in connection.execute(
                "SELECT status, COUNT(*) AS count FROM plate_feedback GROUP BY status"
            )
        }
        duplicates = connection.execute(
            "SELECT COUNT(*) FROM plate_feedback WHERE duplicate_of IS NOT NULL"
        ).fetchone()[0]
        by_source = {
            row["source"]: row["count"]
            for row in connection.execute(
                "SELECT source, COUNT(*) AS count FROM plate_feedback "
                "WHERE duplicate_of IS NULL GROUP BY source"
            )
        }
        by_country = {
            row["country"]: row["count"]
            for row in connection.execute(
                "SELECT country, COUNT(*) AS count FROM plate_feedback "
                "WHERE duplicate_of IS NULL AND status = 'approved' GROUP BY country"
            )
        }
        trainable = connection.execute(
            "SELECT COUNT(*) FROM plate_feedback "
            "WHERE status = 'approved' AND duplicate_of IS NULL AND bounding_box_json IS NOT NULL"
        ).fetchone()[0]
        newest = connection.execute(
            "SELECT MAX(created_at) FROM plate_feedback"
        ).fetchone()[0]
        oldest_pending = connection.execute(
            "SELECT MIN(created_at) FROM plate_feedback WHERE status = 'pending_review'"
        ).fetchone()[0]
    return {
        "total": sum(totals.values()),
        "by_status": totals,
        "duplicates": duplicates,
        "by_source": by_source,
        "approved_by_country": by_country,
        "approved_trainable": trainable,
        "newest_at": newest,
        "oldest_pending_at": oldest_pending,
    }


def uncertainty(row: dict[str, Any]) -> float:
    """Active-learning score: prefer misses, low OCR confidence and corrections."""
    score = 0.0
    if not row["detected"]:
        score += 0.55
    confidence = row["ocr_confidence"]
    score += 0.45 * (1.0 - (confidence if confidence is not None else 0.0))
    predicted = normalize_plate_text(row["predicted_plate"] or "")
    corrected = normalize_plate_text(row["corrected_plate"] or "")
    if predicted != corrected:
        score += 0.25
    return round(score, 4)


def active_learning_queue(limit: int = 25, status: str = "pending_review") -> list[dict[str, Any]]:
    rows = feedback_with_status(status)
    for row in rows:
        row.pop("image", None)
        row["uncertainty"] = uncertainty(row)
    rows.sort(key=lambda row: (row["uncertainty"], row["created_at"]), reverse=True)
    return rows[: max(1, min(limit, 200))]


# --------------------------------------------------------------------------- #
# Review + training bookkeeping
# --------------------------------------------------------------------------- #


def review_feedback(
    *,
    feedback_id: str,
    status: str,
    corrected_plate: str,
    country: str,
    plate_type: str,
    bounding_box_json: str | None,
    reviewer: str | None = None,
    note: str | None = None,
) -> bool:
    if status not in {"approved", "rejected"}:
        raise ValueError("Review status must be approved or rejected.")
    with connect() as connection:
        cursor = connection.execute(
            """
            UPDATE plate_feedback
            SET status = ?, corrected_plate = ?, country = ?, plate_type = ?,
                bounding_box_json = ?, reviewer = ?, review_note = ?, reviewed_at = ?
            WHERE id = ? AND status = 'pending_review'
            """,
            (
                status,
                corrected_plate,
                country,
                plate_type,
                bounding_box_json,
                reviewer,
                note,
                utc_now(),
                feedback_id,
            ),
        )
    return cursor.rowcount == 1


def mark_feedback_used(feedback_ids: list[str], training_run: str) -> int:
    if not feedback_ids:
        return 0
    placeholders = ",".join("?" for _ in feedback_ids)
    with connect() as connection:
        cursor = connection.execute(
            f"UPDATE plate_feedback SET used_in_training_run = ? "
            f"WHERE id IN ({placeholders})",
            (training_run, *feedback_ids),
        )
    return cursor.rowcount

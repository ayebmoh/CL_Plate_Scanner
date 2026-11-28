from __future__ import annotations

import base64
from contextlib import asynccontextmanager
import json
import logging
import os
import re
import secrets
from time import perf_counter
from typing import Annotated, Any, Literal
from uuid import uuid4

from fastapi import FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from detector import active_recognizer_version, detect, get_alpr, get_tunisian_ocr, reload_models
from feedback_store import (
    active_learning_queue,
    feedback_image,
    feedback_stats,
    initialize_feedback_store,
    review_feedback,
    save_feedback,
)
from image_processing import crop_plate, decode_image, jpeg_data_url
from model_registry import (
    activate_model,
    bootstrap_bundled_model,
    initialize_model_registry,
    list_models,
    model_by_version,
    registry_status,
)
from ocr import TUNISIAN_PLATE_PATTERN, read_numeric_serial, read_tunisian_plate, result_fields

MAX_UPLOAD_BYTES = 15 * 1024 * 1024
FEEDBACK_API_KEY = os.getenv("FEEDBACK_API_KEY", "").strip()
APP_ENV = os.getenv("APP_ENV", "development").strip().lower()
# Keep a correct specialist read whenever its plate grammar is valid. The
# global OCR model is far weaker on Tunisian plates (it misses repeated digits
# and reports the wrong country), so it is only used when the specialist has
# no plausible reading at all.
TUNISIAN_ACCEPT_CONFIDENCE = float(os.getenv("TUNISIAN_ACCEPT_CONFIDENCE", "0.60"))
PLATE_TYPES = {
    "tunisia_standard": ("Tunisia", "standard T"),
    "tunisia_fcr": ("Tunisia", "FCR / NT"),
    "qatar": ("Qatar", "standard"),
    "uae": ("United Arab Emirates", "standard"),
}
FEEDBACK_SOURCES = {"scan", "gallery", "confirmation", "correction"}
logger = logging.getLogger("license_plate_scanner")
logger.setLevel(logging.INFO)


@asynccontextmanager
async def lifespan(_: FastAPI):
    if APP_ENV == "production" and not FEEDBACK_API_KEY:
        raise RuntimeError("FEEDBACK_API_KEY must be set when APP_ENV=production.")
    initialize_feedback_store()
    initialize_model_registry()
    bootstrap_bundled_model()
    started = perf_counter()
    logger.info("Loading and warming license plate detector and OCR models")
    await run_in_threadpool(warm_models)
    logger.info("License plate models are ready (%.2fs)", perf_counter() - started)
    yield


app = FastAPI(title="License Plate Scanner API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.middleware("http")
async def log_scan_request_start(request, call_next):
    if request.url.path == "/detect":
        logger.info(
            "HTTP request started for /detect (content_length=%s, content_type=%s)",
            request.headers.get("content-length", "unknown"),
            request.headers.get("content-type", "unknown"),
        )
    return await call_next(request)


class ReviewRequest(BaseModel):
    status: Literal["approved", "rejected"]
    corrected_plate: str
    country: str | None = None
    plate_type: str | None = None
    bounding_box: dict[str, float] | None = None
    reviewer: str | None = None
    note: str | None = None


def require_feedback_key(provided: str | None) -> None:
    if FEEDBACK_API_KEY and not secrets.compare_digest(provided or "", FEEDBACK_API_KEY):
        raise HTTPException(status_code=401, detail="A valid feedback team key is required.")


def warm_models() -> None:
    """Load model sessions and run one inference before accepting scans."""
    alpr = get_alpr()
    sample = np.zeros((384, 384, 3), dtype=np.uint8)
    alpr.predict(sample)
    # A blank detector frame has no plate, so warm the OCR session directly too.
    alpr.ocr.predict(sample)
    get_tunisian_ocr().predict(sample)


def process_image(image) -> dict:
    image_height, image_width = image.shape[:2]
    logger.info("Processing uploaded image %dx%d", image_width, image_height)
    detect_started = perf_counter()
    results = detect(image)
    detect_seconds = perf_counter() - detect_started
    if not results:
        logger.info(
            "Scan stages: image=%dx%d detector=%.2fs; no plate found",
            image_width,
            image_height,
            detect_seconds,
        )
        return {
            "detected": False,
            "plate_number": None,
            "confidence": None,
            "region": None,
            "recognizer": None,
            "model_version": None,
            "bounding_box": None,
            "cropped_image": None,
        }

    result = results[0]
    box = result.detection.bounding_box
    encode_started = perf_counter()
    cropped = crop_plate(image, box)
    cropped_url = jpeg_data_url(cropped)
    encode_seconds = perf_counter() - encode_started
    plate_number, confidence = result_fields(result.ocr)
    global_region = getattr(result.ocr, "region", None)
    global_region_confidence = getattr(result.ocr, "region_confidence", None)
    # This specialist was trained to transcribe Tunisian plates with the dataset's
    # Latin "T" label. It has no country classifier, so only a strong plate-format
    # match is used to infer Tunisia.
    refinement_started = perf_counter()
    tunisian_number, tunisian_confidence = read_tunisian_plate(get_tunisian_ocr(), cropped)
    model_version: str | None = None
    grammar_match = bool(
        tunisian_number and TUNISIAN_PLATE_PATTERN.fullmatch(tunisian_number)
    )
    if (
        grammar_match
        and tunisian_confidence is not None
        and tunisian_confidence >= TUNISIAN_ACCEPT_CONFIDENCE
    ):
        plate_number, confidence = tunisian_number, tunisian_confidence
        region = "Tunisia"
        recognizer = "tunisian-finetuned"
        model_version = active_recognizer_version()
        logger.info(
            "Selected Tunisian OCR (confidence=%.3f, text=%s)",
            tunisian_confidence,
            tunisian_number,
        )
    else:
        # Preserve the global model's region prediction for all non-Tunisian
        # plates. Its region head is separate from the Tunisian character model.
        region = None if global_region == "Unknown" else global_region
        recognizer = "global"
        logger.info(
            "Selected global OCR (region=%s, region_confidence=%s, tunisian=%s/%s)",
            region,
            global_region_confidence,
            tunisian_number,
            None if tunisian_confidence is None else round(tunisian_confidence, 3),
        )
    has_alpha_text = any(character.isalpha() for character in (plate_number or ""))
    if region == "Tunisia" and plate_number:
        compact_tunisian = re.sub(r"\s+", "", plate_number).upper()
        if re.fullmatch(r"\d{1,6}", compact_tunisian):
            plate_number = f"{compact_tunisian}N"
    if region != "Tunisia" and not has_alpha_text and (
        not plate_number
        or sum(character.isdigit() for character in plate_number) < 4
        or confidence is None
        or confidence < 0.5
    ):
        serial, serial_confidence = read_numeric_serial(cropped, get_alpr().ocr)
        if serial and (confidence is None or serial_confidence is None or serial_confidence >= confidence):
            plate_number, confidence = serial, serial_confidence
    refinement_seconds = perf_counter() - refinement_started
    logger.info(
        "Scan stages: image=%dx%d detector=%.2fs crop_encode=%.2fs OCR_refinement=%.2fs",
        image_width,
        image_height,
        detect_seconds,
        encode_seconds,
        refinement_seconds,
    )

    return {
        "detected": True,
        "plate_number": plate_number,
        "confidence": confidence,
        "region": region,
        "recognizer": recognizer,
        "model_version": model_version,
        "bounding_box": {
            "x1": int(box.x1),
            "y1": int(box.y1),
            "x2": int(box.x2),
            "y2": int(box.y2),
        },
        "cropped_image": cropped_url,
    }


def validate_bounding_box(
    coordinates: dict[str, Any], image_width: int, image_height: int
) -> str:
    try:
        values = [float(coordinates[key]) for key in ("x1", "y1", "x2", "y2")]
    except (TypeError, ValueError, KeyError) as exc:
        raise HTTPException(status_code=422, detail="The plate bounding box is invalid.") from exc
    x1, y1, x2, y2 = values
    if not (0 <= x1 < x2 <= image_width and 0 <= y1 < y2 <= image_height):
        raise HTTPException(
            status_code=422, detail="The plate bounding box is outside the uploaded image."
        )
    return json.dumps({"x1": x1, "y1": y1, "x2": x2, "y2": y2}, separators=(",", ":"))


def parse_optional_float(value: str, field: str) -> float | None:
    if not value.strip():
        return None
    try:
        return float(value)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"{field} must be a number.") from exc


def parse_optional_int(value: str, field: str) -> int | None:
    if not value.strip():
        return None
    try:
        return int(float(value))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"{field} must be an integer.") from exc


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/detect")
async def detect_plate(file: Annotated[UploadFile, File(...)]) -> dict:
    started = perf_counter()
    logger.info("Received scan request (content_type=%s)", file.content_type)
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail="Upload an image file.")
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    logger.info("Read scan upload (%d bytes)", len(data))
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image must be 15 MB or smaller.")
    scan_id = uuid4().hex
    try:
        decode_started = perf_counter()
        image = decode_image(data)
        logger.info(
            "Decoded scan upload as %dx%d in %.2fs",
            image.shape[1],
            image.shape[0],
            perf_counter() - decode_started,
        )
        payload = await run_in_threadpool(process_image, image)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Plate scan failed after %.2fs", perf_counter() - started)
        raise HTTPException(status_code=500, detail=f"Plate scan failed: {exc}") from exc
    payload["scan_id"] = scan_id
    payload["processing_ms"] = round((perf_counter() - started) * 1000)
    logger.info(
        "Plate scan completed in %.2fs (detected=%s, scan_id=%s)",
        perf_counter() - started,
        payload["detected"],
        scan_id,
    )
    return payload


@app.post("/feedback", status_code=201)
async def submit_feedback(
    file: Annotated[UploadFile, File(...)],
    corrected_plate: Annotated[str, Form(...)],
    plate_kind: Annotated[str, Form(...)],
    detected: Annotated[bool, Form(...)],
    predicted_plate: Annotated[str, Form()] = "",
    predicted_region: Annotated[str, Form()] = "",
    predicted_model: Annotated[str, Form()] = "",
    bounding_box: Annotated[str, Form()] = "",
    custom_country: Annotated[str, Form()] = "",
    custom_plate_type: Annotated[str, Form()] = "",
    source: Annotated[str, Form()] = "scan",
    scan_id: Annotated[str, Form()] = "",
    scan_ms: Annotated[str, Form()] = "",
    detector_confidence: Annotated[str, Form()] = "",
    ocr_confidence: Annotated[str, Form()] = "",
    client_version: Annotated[str, Form()] = "",
    platform: Annotated[str, Form()] = "",
    device_id: Annotated[str, Form()] = "",
    x_feedback_key: Annotated[str | None, Header()] = None,
) -> dict[str, Any]:
    require_feedback_key(x_feedback_key)
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail="Upload an image file.")

    plate_text = corrected_plate.strip()
    if not plate_text or len(plate_text) > 32 or any(ord(character) < 32 for character in plate_text):
        raise HTTPException(status_code=422, detail="Corrected plate text must contain 1 to 32 printable characters.")
    if plate_kind in PLATE_TYPES:
        country, type_label = PLATE_TYPES[plate_kind]
    elif plate_kind == "custom":
        country = custom_country.strip()[:80]
        type_label = custom_plate_type.strip()[:80]
        if not country or not type_label:
            raise HTTPException(status_code=422, detail="Enter both a custom country and plate type.")
    else:
        raise HTTPException(status_code=422, detail="Choose a supported plate type.")

    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image must be 15 MB or smaller.")
    try:
        image = decode_image(data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    bbox_json: str | None = None
    if bounding_box.strip():
        try:
            bbox = json.loads(bounding_box)
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=422, detail="The plate bounding box is invalid.") from exc
        bbox_json = validate_bounding_box(bbox, image.shape[1], image.shape[0])

    receipt = save_feedback(
        image=data,
        image_mime=file.content_type,
        source_filename=os.path.basename(file.filename or "capture.jpg")[:128],
        detected=detected,
        predicted_plate=predicted_plate.strip()[:32] or None,
        predicted_region=predicted_region.strip()[:80] or None,
        predicted_model=predicted_model.strip()[:80] or None,
        corrected_plate=plate_text,
        country=country,
        plate_type=type_label,
        bounding_box_json=bbox_json,
        source=source if source in FEEDBACK_SOURCES else "scan",
        scan_id=scan_id.strip()[:64] or None,
        device_id=device_id.strip()[:64] or None,
        platform=platform.strip()[:16] or None,
        client_version=client_version.strip()[:32] or None,
        ocr_confidence=parse_optional_float(ocr_confidence, "ocr_confidence"),
        detector_confidence=parse_optional_float(detector_confidence, "detector_confidence"),
        scan_ms=parse_optional_int(scan_ms, "scan_ms"),
    )
    logger.info(
        "Saved plate feedback id=%s status=%s country=%s type=%s source=%s "
        "duplicate_of=%s reopened=%s",
        receipt["feedback_id"],
        receipt["status"],
        country,
        type_label,
        source,
        receipt["duplicate_of"],
        receipt.get("reopened_auto_labels", 0),
    )
    return receipt


@app.get("/feedback/stats")
def feedback_statistics(x_feedback_key: Annotated[str | None, Header()] = None) -> dict[str, Any]:
    require_feedback_key(x_feedback_key)
    return feedback_stats()


@app.get("/feedback/queue")
def feedback_queue(
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    status: Annotated[str, Query()] = "pending_review",
    include_image: bool = False,
    x_feedback_key: Annotated[str | None, Header()] = None,
) -> dict[str, Any]:
    require_feedback_key(x_feedback_key)
    if status not in {"pending_review", "approved", "rejected"}:
        raise HTTPException(status_code=422, detail="Unsupported feedback status.")
    items = active_learning_queue(limit, status)
    if include_image:
        for item in items:
            stored = feedback_image(item["id"])
            if stored is None:
                continue
            blob, mime = stored
            encoded = base64.b64encode(blob).decode("ascii")
            item["image_data_url"] = f"data:{mime};base64,{encoded}"
    return {"items": items, "stats": feedback_stats()}


@app.post("/feedback/{feedback_id}/review")
def review_feedback_endpoint(
    feedback_id: str,
    request: ReviewRequest,
    x_feedback_key: Annotated[str | None, Header()] = None,
) -> dict[str, Any]:
    require_feedback_key(x_feedback_key)
    stored = feedback_image(feedback_id)
    if stored is None:
        raise HTTPException(status_code=404, detail="Feedback not found.")
    plate_text = request.corrected_plate.strip()
    if not plate_text or len(plate_text) > 32:
        raise HTTPException(status_code=422, detail="Corrected plate text must contain 1 to 32 characters.")
    country = (request.country or "").strip()[:80]
    plate_type = (request.plate_type or "").strip()[:80]
    if request.status == "approved" and (not country or not plate_type):
        raise HTTPException(status_code=422, detail="Approved feedback needs a country and plate type.")
    bbox_json = None
    if request.bounding_box:
        image = decode_image(stored[0])
        bbox_json = validate_bounding_box(request.bounding_box, image.shape[1], image.shape[0])
    updated = review_feedback(
        feedback_id=feedback_id,
        status=request.status,
        corrected_plate=plate_text,
        country=country or "Unknown",
        plate_type=plate_type or "unknown",
        bounding_box_json=bbox_json,
        reviewer=(request.reviewer or "").strip()[:80] or None,
        note=(request.note or "").strip()[:400] or None,
    )
    if not updated:
        raise HTTPException(status_code=409, detail="Feedback is not pending review.")
    logger.info("Reviewed feedback %s as %s", feedback_id, request.status)
    return {"feedback_id": feedback_id, "status": request.status}


@app.get("/models")
def models(x_feedback_key: Annotated[str | None, Header()] = None) -> dict[str, Any]:
    require_feedback_key(x_feedback_key)
    return registry_status()


@app.get("/models/active")
def active_models() -> dict[str, str]:
    return {"ocr_tunisian": active_recognizer_version()}


@app.post("/models/{version}/promote")
def promote_model(
    version: str, x_feedback_key: Annotated[str | None, Header()] = None
) -> dict[str, Any]:
    require_feedback_key(x_feedback_key)
    model = model_by_version(version)
    if model is None:
        raise HTTPException(status_code=404, detail="Model version not found.")
    if model["status"] == "rejected":
        raise HTTPException(status_code=409, detail="A rejected model cannot be activated.")
    if not activate_model(model["kind"], version):
        raise HTTPException(status_code=409, detail="Could not activate this model.")
    reload_models()
    logger.info("Serving model %s (%s) after hot reload", version, model["kind"])
    return {"status": "active", "version": version, "kind": model["kind"]}


@app.post("/models/reload")
def reload_active_models(x_feedback_key: Annotated[str | None, Header()] = None) -> dict[str, str]:
    require_feedback_key(x_feedback_key)
    reload_models()
    return {"status": "reloaded", "ocr_tunisian": active_recognizer_version()}

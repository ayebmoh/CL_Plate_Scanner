from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import fast_plate_ocr.inference.hub as ocr_hub
from fast_alpr import ALPR
from fast_alpr.default_ocr import DefaultOCR

from model_registry import resolve_active_model


# Keep model files with the project so launches from different shells use the same cache.
MODEL_CACHE = Path(__file__).resolve().parent / ".cache" / ".cache"
ocr_hub.MODEL_CACHE_DIR = MODEL_CACHE / "fast-plate-ocr"
TUNISIAN_MODEL = Path(__file__).resolve().parent / "models" / "tunisian_ocr.onnx"
TUNISIAN_CONFIG = Path(__file__).resolve().parent / "models" / "tunisian_plate_config.yaml"
TUNISIAN_KIND = "ocr_tunisian"

_tunisian_cache: tuple[str, Path, DefaultOCR] | None = None


@lru_cache(maxsize=1)
def get_alpr() -> ALPR:
    # Explicit CPU execution keeps this POC usable on a typical development PC.
    return ALPR(
        detector_model="yolo-v9-t-384-license-plate-end2end",
        ocr_model="cct-s-v2-global-model",
        ocr_device="cpu",
    )


def tunisian_artifact() -> tuple[str, Path, Path | None]:
    return resolve_active_model(TUNISIAN_KIND, TUNISIAN_MODEL, TUNISIAN_CONFIG)


def get_tunisian_ocr() -> DefaultOCR:
    """Load the active Tunisian specialist, hot-swapping when the registry changes."""
    global _tunisian_cache
    version, model_path, config_path = tunisian_artifact()
    if not model_path.is_file() or config_path is None or not config_path.is_file():
        raise FileNotFoundError(
            "The Tunisian OCR model is missing. Expected backend/models/tunisian_ocr.onnx "
            "and backend/models/tunisian_plate_config.yaml."
        )
    if (
        _tunisian_cache is not None
        and _tunisian_cache[0] == version
        and _tunisian_cache[1] == model_path
    ):
        return _tunisian_cache[2]
    instance = DefaultOCR(
        device="cpu",
        model_path=model_path,
        config_path=config_path,
    )
    _tunisian_cache = (version, model_path, instance)
    return instance


def active_recognizer_version() -> str:
    version, _, _ = tunisian_artifact()
    return version


def reload_models() -> None:
    """Drop in-memory sessions so the next scan loads the newly activated model."""
    global _tunisian_cache
    _tunisian_cache = None
    get_alpr.cache_clear()


def detect(image: np.ndarray):
    results = get_alpr().predict(image)
    if results:
        return results

    height, width = image.shape[:2]
    candidates = []

    # Upscaling helps distant plates; it is only performed after a missed pass.
    if max(height, width) < 2400:
        scale = min(2.0, 2400.0 / max(height, width))
        resized = cv2.resize(
            image,
            (round(width * scale), round(height * scale)),
            interpolation=cv2.INTER_CUBIC,
        )
        candidates.append((resized, 0, 0, 1.0 / scale))

    # Also retry the central 72% region, since this is where a plate is most
    # likely to appear and detector input is filled better than on a full frame.
    crop_width = round(width * 0.72)
    crop_height = round(height * 0.72)
    origin_x = (width - crop_width) // 2
    origin_y = (height - crop_height) // 2
    center_crop = image[origin_y:origin_y + crop_height, origin_x:origin_x + crop_width]
    candidates.append((center_crop, origin_x, origin_y, 1.0))

    for candidate, origin_x, origin_y, inverse_scale in candidates:
        retry = get_alpr().predict(candidate)
        if retry:
            first = retry[0]
            box = first.detection.bounding_box
            remapped = replace(
                box,
                x1=box.x1 * inverse_scale + origin_x,
                x2=box.x2 * inverse_scale + origin_x,
                y1=box.y1 * inverse_scale + origin_y,
                y2=box.y2 * inverse_scale + origin_y,
            )
            detection = replace(first.detection, bounding_box=remapped)
            return [replace(first, detection=detection)]

    return []

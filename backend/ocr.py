from __future__ import annotations

import os
import re
from statistics import mean

import cv2
import numpy as np


TUNISIAN_LAYOUT_ENABLED = os.getenv("TUNISIAN_LAYOUT_ENABLED", "true").lower() not in {"0", "false", "no"}
TUNISIAN_TTA_ENABLED = os.getenv("TUNISIAN_TTA_ENABLED", "true").lower() not in {"0", "false", "no"}
# Detector boxes are axis-aligned, so an angled plate leaves extra background
# above and below the text line and the fixed 128x64 stretch distorts it. When
# the first read is weak or inconsistent, re-read a few tight windows of the
# crop and keep the reading that most windows agree on.
TUNISIAN_RECOVERY_ENABLED = os.getenv("TUNISIAN_RECOVERY_ENABLED", "true").lower() not in {
    "0",
    "false",
    "no",
}
RECOVERY_STRONG_CONFIDENCE = 0.90
RECOVERY_MIN_VOTES = 2
ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")

# Tunisian plate layout: 1-3 digits, the T separator, then 1-4 digits.
# The dataset happens to contain only 2-4 digit suffixes, so do not narrow the
# rule to what the labels show. The six-digit legacy layout (printed with the
# Arabic country mark instead of T, labelled with a trailing N in the dataset)
# is also valid.
TUNISIAN_PLATE_PATTERN = re.compile(r"^(?:\d{1,3}T\d{1,4}|\d{6}N?)$")
# Recovery only replaces a reading with a separated "T" layout. A six-digit
# reading is inherently ambiguous with a foreign serial, so it must not
# override a non-Tunisian fallback just because it is grammatically valid.
TUNISIAN_T_PATTERN = re.compile(r"^\d{1,3}T\d{1,4}$")
TTA_UPSCALE = 3.0
TTA_MAX_WIDTH = 1_600


def normalize_ocr_text(text: str) -> str:
    """Normalize Arabic and Persian numeral glyphs to the API's Latin digit format."""
    return text.translate(ARABIC_DIGITS).strip()

def result_fields(ocr_result: object) -> tuple[str | None, float | None]:
    if ocr_result is None:
        return None, None
    raw_text = getattr(ocr_result, "text", None)
    text = normalize_ocr_text(raw_text) if raw_text else None
    raw_confidence = getattr(ocr_result, "confidence", None)
    if isinstance(raw_confidence, (int, float)):
        confidence = float(raw_confidence)
    elif raw_confidence:
        values = [float(value) for value in raw_confidence]
        if text:
            values = values[: len(text)]
        confidence = mean(values) if values else None
    else:
        confidence = None
    return text, confidence


def _tunisian_variants(image: np.ndarray):
    """Yield the original crop plus two upscaled variants.

    Detector crops on phone photos are often only 20-60 px tall. Upscaling
    before the model's own 64x128 resize, once plain and once with local
    contrast equalisation, recovers roughly one point of exact accuracy.
    """
    yield image
    height, width = image.shape[:2]
    if height < 6 or width < 6:
        return
    factor = TTA_UPSCALE
    if width * factor > TTA_MAX_WIDTH:
        factor = TTA_MAX_WIDTH / width
    if factor <= 1.05:
        return
    size = (max(1, round(width * factor)), max(1, round(height * factor)))
    upscaled = cv2.resize(image, size, interpolation=cv2.INTER_CUBIC)
    blurred = cv2.GaussianBlur(upscaled, (0, 0), 1.2)
    yield cv2.addWeighted(upscaled, 1.6, blurred, -0.6, 0)
    lab = cv2.cvtColor(upscaled, cv2.COLOR_BGR2LAB)
    lightness, channel_a, channel_b = cv2.split(lab)
    lightness = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lightness)
    yield cv2.cvtColor(cv2.merge((lightness, channel_a, channel_b)), cv2.COLOR_LAB2BGR)


def _repair_separator(text: str) -> str:
    """Collapse a duplicated T ("155TT216" -> "155T216") when that is the only valid reading."""
    if TUNISIAN_PLATE_PATTERN.fullmatch(text):
        return text
    for index in range(len(text) - 1):
        if text[index] == text[index + 1] == "T":
            candidate = text[:index] + text[index + 1 :]
            if TUNISIAN_PLATE_PATTERN.fullmatch(candidate):
                return candidate
    return text


def _candidate_score(candidate: tuple[str, float | None]) -> float:
    text, confidence = candidate
    score = confidence or 0.0
    if TUNISIAN_PLATE_PATTERN.fullmatch(text):
        # Prefer a grammatically valid plate when two variants disagree.
        score += 0.05
    return score


def _recovery_windows(image: np.ndarray):
    """Yield plausible horizontal bands and side trims of a loose detector crop."""
    height, width = image.shape[:2]
    if height < 12 or width < 24:
        return
    for fraction in (0.45, 0.60, 0.75):
        band_height = max(8, int(height * fraction))
        if band_height >= height:
            continue
        for offset in (0.0, 0.15, 0.30, 0.45):
            top = int((height - band_height) * offset)
            yield image[top : top + band_height, :]
    for left in (0.0, 0.08, 0.16):
        for right in (0.0, 0.08, 0.16):
            if left == 0.0 and right == 0.0:
                continue
            x1 = int(width * left)
            x2 = int(width * (1 - right))
            if x2 - x1 >= 16:
                yield image[:, x1:x2]


def _window_tally(ocr_engine: object, image: np.ndarray) -> dict[str, list[float]]:
    """Collect grammar-valid readings from a few tight sub-windows."""
    tally: dict[str, list[float]] = {}
    for window in _recovery_windows(image):
        text, confidence = result_fields(ocr_engine.predict(window))
        text = _repair_separator(re.sub(r"\s+", "", text or ""))
        if text and TUNISIAN_PLATE_PATTERN.fullmatch(text):
            tally.setdefault(text, []).append(confidence or 0.0)
    return tally


def read_tunisian_plate(
    ocr_engine: object, image: np.ndarray, *, recover: bool | None = None
) -> tuple[str | None, float | None]:
    """Read a Tunisian crop, choosing the best result across cheap TTA variants."""
    variants = list(_tunisian_variants(image)) if TUNISIAN_TTA_ENABLED else [image]
    variant_texts: list[str] = []
    candidates: list[tuple[str, float | None]] = []
    for variant in variants:
        text, confidence = result_fields(ocr_engine.predict(variant))
        text = _repair_separator(re.sub(r"\s+", "", text or ""))
        variant_texts.append(text)
        if text:
            candidates.append((text, confidence))
    if not candidates:
        return None, None
    best = max(candidates, key=_candidate_score)
    if recover is None:
        recover = TUNISIAN_RECOVERY_ENABLED
    if not recover:
        return best

    text, confidence = best
    if TUNISIAN_PLATE_PATTERN.fullmatch(text):
        # A confident read, or one that every sharpened/upscaled copy repeats,
        # is already trustworthy and skips the sub-window pass.
        if confidence is not None and confidence >= RECOVERY_STRONG_CONFIDENCE:
            return best
        non_empty = [variant for variant in variant_texts if variant]
        if non_empty and all(variant == text for variant in non_empty):
            return best

    tally = _window_tally(ocr_engine, image)
    if not tally:
        return best
    if len(tally.get(text, [])) >= RECOVERY_MIN_VOTES:
        return best
    ranked = sorted(
        (item for item in tally.items() if TUNISIAN_T_PATTERN.fullmatch(item[0])),
        key=lambda item: (len(item[1]), sum(item[1])),
        reverse=True,
    )
    if not ranked:
        return best
    winner, values = ranked[0]
    if len(values) < RECOVERY_MIN_VOTES:
        return best
    return winner, max(values)


def read_numeric_serial(image: np.ndarray, ocr_engine: object) -> tuple[str | None, float | None]:
    """Try wide plate regions when non-Latin text prevents whole-plate OCR."""
    width = image.shape[1]
    if width < 8:
        return None, None

    # Regional text may be printed on either side of a serial number.
    candidates = (
        image,
        image[:, : int(width * 0.78)],
        image[:, int(width * 0.22) :],
    )
    matches: list[tuple[str, float | None]] = []
    for candidate in candidates:
        text, confidence = result_fields(ocr_engine.predict(candidate))
        digits = re.sub(r"\s+", "", text or "")
        if re.fullmatch(r"\d{4,10}", digits):
            matches.append((digits, confidence))

    if not matches:
        return None, None
    return max(matches, key=lambda item: (len(item[0]), item[1] or 0.0))


def read_tunisian_layout(image: np.ndarray, ocr_engine: object) -> tuple[str | None, float | None]:
    """Read the numeric fields around the Arabic label on a Tunisian plate crop."""
    if not TUNISIAN_LAYOUT_ENABLED:
        return None, None

    width = image.shape[1]
    left_end = int(width * 0.38)
    right_start = int(width * 0.54)
    if left_end <= 0 or right_start >= width:
        return None, None

    left_result = ocr_engine.predict(image[:, :left_end])
    right_result = ocr_engine.predict(image[:, right_start:])
    left_text, left_confidence = result_fields(left_result)
    right_text, right_confidence = result_fields(right_result)

    if (
        not left_text
        or not left_text.isdigit()
        or len(left_text) > 3
        or not right_text
        or not right_text.isdigit()
        or len(right_text) != 4
        or left_confidence is None
        or right_confidence is None
    ):
        return None, None

    confidence = (
        left_confidence * len(left_text) + right_confidence * len(right_text)
    ) / (len(left_text) + len(right_text))
    return f"{left_text} تونس {right_text}", confidence

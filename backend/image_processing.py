from __future__ import annotations

import base64

import cv2
import numpy as np


def decode_image(data: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("The uploaded file is not a supported image.")
    return image


def crop_plate(image: np.ndarray, box: object) -> np.ndarray:
    height, width = image.shape[:2]
    x1 = max(0, min(width, int(box.x1)))
    y1 = max(0, min(height, int(box.y1)))
    x2 = max(0, min(width, int(box.x2)))
    y2 = max(0, min(height, int(box.y2)))
    if x2 <= x1 or y2 <= y1:
        raise ValueError("The detector returned an invalid plate bounding box.")
    return image[y1:y2, x1:x2]


def jpeg_data_url(image: np.ndarray) -> str:
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError("Could not encode the cropped plate image.")
    payload = base64.b64encode(encoded.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{payload}"

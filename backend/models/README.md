# Backend OCR models

- `tunisian_ocr.onnx` is the exported best checkpoint from `training/tunisian/runs/2026-11-16_14-49-48/`.
- `tunisian_plate_config.yaml` is the matching OCR input and alphabet configuration.
- The Tunisian checkpoint was fine-tuned from CCT-S v2 on ASCII labels. Its `T` stands for the Tunisian plate mark; it does not emit Arabic script or a country-classification score.

The API chooses the Tunisian transcription only when it matches `digits + T + four digits` and average character confidence is at least 0.85. This threshold was checked on the held-out 90-image cropped-plate set. Country identification is inferred from plate format, not from a calibrated country classifier.

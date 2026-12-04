# License Plate Scanner

A mobile license plate scanner with an Expo client and FastAPI recognition backend. The app scans continuously from the camera, shows a QR-style lock on the plate, and turns every accepted or corrected result into reviewed training data.

## Architecture

The live camera checks low-resolution snapshots locally with a bundled YOLOv9-t-384 ONNX plate detector. Snapshots are taken one at a time with the shutter sound and shutter animation disabled and normal JPEG processing, so the preview never flashes and frames stay upright. The viewfinder works like a QR scanner: the preview is dimmed everywhere except a clear window, and only the four corners of that window are drawn. While it searches, the window stays fixed as a guide and no detection border is drawn at all. As soon as the local detector finds a plate, the clear window glides onto the detection box so the user sees the border exactly where the plate was detected — no waiting for the backend. A confident plate is captured automatically; anything else needs one more matching frame. The modal then grabs one full-resolution still, shows a "Reading plate" loader while the backend processes, and closes only when `POST /detect` returns real plate text. Nothing is reported as a finished scan until the backend returns real plate text. The camera supports pinch-style zoom controls (+/−) so the user can frame distant plates, and Android's navigation buttons stay clear of the shutter area.

The Python service runs FastALPR on the image, crops the plate, and reads it with `cct-s-v2-global-model` plus the packaged Tunisian OCR specialist, currently `layout-balanced-v1` in `backend/models/versions/`. The specialist is read three ways on every crop — as-is, sharpened 3x upscale, and contrast-equalised 3x upscale — and the best-scoring reading wins; on the 900 labelled crops (which include training rows) this lifts exact matches from 95.33% to 95.89%, and from 90.44% to 91.56% when crops are degraded to real phone sizes (28 px tall). A detection box is axis-aligned, so an angled plate leaves background above and below the text line and the fixed 128x64 model input stretches it. When the three readings are weak or disagree, the service also reads a small set of tighter horizontal bands and side trims of the crop and keeps a `T`-layout reading that at least two windows agree on; this is skipped for confident or unanimous reads, so it costs nothing on clean plates. On real feedback photos this recovered `205T5916`, `137T8487`, and `74T8202` without regressing the 900-crop score. A valid Tunisian transcription is reported as Tunisia. Valid means 1-3 digits, the `T`, then 1-4 digits (`128T8086`, `190T413`, `105T41`, `92T85`) or the six-digit legacy layout printed with the Arabic country mark. A single duplicated separator (`155TT216`) is collapsed when that is the only valid reading. The global model's text and region predictions are only kept when the specialist has no plausible reading. The global model does not include a UAE region class, so Dubai plates may still be assigned another region until UAE-specific training and evaluation are added. Preview snapshots stay on the phone. **Choose from Gallery** sends a selected image straight to the recognition API and skips the camera.

### Scan flow

1. The app opens to the home screen. **Scan with Camera** opens the full-screen scanner (and **Scan another car** reopens it). If the Render backend is cold, the app wakes it first — this can take up to two minutes on the first request — then opens the scanner. There is no shutter button at first.
2. As soon as the camera is ready, it starts scanning on its own. While it searches, the clear guide window and a single hint line are the only overlay — no status pill, no sweep, and no detection border. As soon as the local detector finds a plate, the clear window glides onto the detection box, so the border always sits exactly where the plate was detected. Zoom in/out with the on-screen controls to frame distant plates. If the full-frame pass is weak or empty, the detector re-runs on a crop of the full-resolution still (inside the last known plate area, or the middle of the frame), so angled, distant, and off-centre plates get a second chance instead of dropping out.
3. A high-confidence plate is captured immediately on the first frame; otherwise a second matching frame confirms it. Hits decay one step at a time instead of resetting, so a shaky or turned plate stays tracked. The captured photo is frozen on screen, a "Reading plate" loader appears, and the frame uploads to `POST /detect`.
4. If the backend returns plate text, the scanner closes and the result card appears. If the frame is unreadable, the scanner returns to live view and keeps scanning — it never dead-ends on a "no plate found" screen. After two unreadable attempts the retry toast offers **Enter plate**, which closes the scanner and opens the feedback sheet.
5. If no plate is confirmed within 5 seconds, a shutter button appears so the user can take the photo manually; Gallery is always available on the side and auto-sampling keeps running behind the shutter.
6. **Looks right** submits a confirmation. **Fix the text** opens the feedback sheet so the reviewer can correct the text and update the country/plate type. Tunisian plates use fixed T / N markers in the input; other countries accept free text plus a country and plate format choice. A scan with no readable text only offers **Enter the plate**, which opens the same sheet with the text blank.
7. The feedback sheet is a full-screen `Modal` with `KeyboardAvoidingView`, and the plate field sits at the top, so the keyboard cannot cover it.

FastALPR's `ALPR` supports configuring the detector and OCR model and returns plate bounding boxes and OCR results. See [FastALPR](https://github.com/ankandrew/fast-alpr) and [fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr). The backend installs these packages from `backend/requirements.txt`.

## Backend

Use Python 3.10 or newer:

```powershell
cd backend
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

The first scan downloads the model files. Check `http://127.0.0.1:8000/health` from the computer. To use a physical phone, allow the backend through the computer firewall and make sure both devices share a network.

## Mobile development build

Install Node.js, then configure `mobile/.env` using `mobile/.env.example`. Set `EXPO_PUBLIC_API_URL` to the computer's LAN address, for example `http://192.168.1.25:8000` (do not use `localhost` from a phone).

This app includes ONNX Runtime for React Native, which needs a native development build; Expo Go cannot load that native module. Install Android Studio/SDK for Android or Xcode for iOS, then:

```powershell
cd mobile
npm install
npx expo run:android
```

For subsequent JavaScript-only changes, run `npx expo start --dev-client` and open the installed development build (or `npx expo start --dev-client --android`). Android uses `softwareKeyboardLayoutMode: "resize"` so the feedback form shrinks instead of hiding behind the keyboard. The camera plugin disables audio recording; the app never asks for the microphone.

## API

Public endpoints:

`GET /health` returns `{"status":"ok"}`.

`GET /models/active` returns the serving OCR version, for example `{"ocr_tunisian":"layout-balanced-v1"}`. This is intentionally unauthenticated so the app can show which model produced a scan.

`POST /detect` expects one multipart image field named `file`. Example success response:

```json
{
  "detected": true,
  "plate_number": "123T4567",
  "confidence": 0.91,
  "region": "Tunisia",
  "recognizer": "tunisian-finetuned",
  "model_version": "layout-balanced-v1",
  "bounding_box": {"x1": 320, "y1": 410, "x2": 510, "y2": 465},
  "cropped_image": "data:image/jpeg;base64,...",
  "scan_id": "9d1c...",
  "processing_ms": 412
}
```

`plate_number`, `confidence`, `region`, `bounding_box`, and `cropped_image` are `null` when no plate is found. OCR confidence reflects the model output and is not a guarantee of correctness. `scan_id` ties a scan to its later feedback row.

Team endpoints (send `X-Feedback-Key` when `FEEDBACK_API_KEY` is configured):

| Endpoint | Purpose |
| --- | --- |
| `POST /feedback` | Store a confirmation or correction with the source image. |
| `GET /feedback/stats` | Counts by status, source, and country, plus split totals. |
| `GET /feedback/queue?limit=20&status=pending_review&include_image=true` | Next items to review, optionally with the image as a data URL. |
| `POST /feedback/{id}/review` | Approve or reject a pending row, optionally fixing text, label, or box. |
| `GET /models` | Model registry: versions, metrics, status, and the active version. |
| `POST /models/{version}/promote` | Activate a registered model and hot reload. |
| `POST /models/reload` | Re-read the active version from the registry. |

`/feedback` returns a receipt rather than just an id:

```json
{
  "feedback_id": "8f2e...",
  "status": "approved",
  "duplicate_of": null,
  "split": "train",
  "agreement_count": 1
}
```

`status` is `pending_review`, `approved`, or `superseded` (a repeat of the same image and text arrived while the earlier row was still being reviewed). `split` is the train/validation/test assignment for that plate family. `reopened_auto_labels` counts earlier auto-approved labels for the same photo that went back to the review queue because this submission disagrees with them.

## Continuous learning from feedback

Feedback is the training queue, but a single user correction is an unverified label. The full design and runbook live in [`backend/training/continuous/README.md`](backend/training/continuous/README.md); the short version:

```
scan ──► /feedback ──► SQLite queue ──► review / opt-in auto-approval
                                              │ approved only
                                              ▼
                                versioned dataset (plate-family splits)
                                              ▼
                                fine-tune OCR from the .keras checkpoint
                                              ▼
                        candidate vs active on the same frozen test split
                                              ▼
                              gate → registry → POST /models/reload
```

**Label policy.** Corrections stay `pending_review` until a reviewer approves them. Two opt-in rules can approve automatically: a confirmation of the exact text at OCR confidence ≥ `FEEDBACK_CONFIRMATION_MIN_CONFIDENCE` (default `0.85`, disable with `FEEDBACK_AUTO_APPROVE_CONFIRMATIONS=false`) and agreement from `FEEDBACK_AUTO_APPROVE_AGREEMENTS` independent devices (default `3`, `0` disables it).

**Deduplication and leakage.** Images are hashed with SHA-256, and a perceptual hash is stored for near-duplicate analysis. A repeat with the same plate text is marked `superseded` (or counted toward device agreement) and never counted twice. The same image with a *different* text is kept as its own row and any auto-approval on the first row is reopened for review, so a disagreement is never silently resolved. Each plate family (country + type + normalized text) is assigned once to train, validation, or test, and all rows for one image share that split, so neither the label nor the photo can appear on both sides of an evaluation.

**Versioning and the gate.** Every dataset records a content hash, and every candidate records its dataset, base version, metrics, and artifact SHA-256. A candidate can only be activated if it does not regress the frozen test split (overall exact match and CER, per-region slices, per-layout slices, and feedback-origin slices). Layout slices (for example `99A99`, `999A99`, `99A9999`) are what expose a short- or two-digit-prefix regression that the long-plate majority would hide. Thresholds are in `backend/training/continuous/gate.json`. A failed gate cannot be bypassed from the app; `--force` continues with too little data and registers a candidate without activating it.

**Serving.** Artifacts are immutable under `backend/models/versions/<version>/`; the active version is read from SQLite. Promoting activates a version and hot-reloads the API, so no redeploy is needed.

### Daily commands

Run from the repository root with the backend virtualenv.

```powershell
$env:FEEDBACK_API_KEY = "..."   # if configured

# What is waiting?
curl.exe "http://127.0.0.1:8000/feedback/stats" -H "X-Feedback-Key: $env:FEEDBACK_API_KEY"
curl.exe "http://127.0.0.1:8000/feedback/queue?limit=20&include_image=true" -H "X-Feedback-Key: $env:FEEDBACK_API_KEY"

# Approve or reject one row (optionally correcting text, label, or box)
curl.exe -X POST "http://127.0.0.1:8000/feedback/<id>/review" `
  -H "Content-Type: application/json" -H "X-Feedback-Key: $env:FEEDBACK_API_KEY" `
  -d '{\"status\":\"approved\",\"corrected_plate\":\"123 T 4567\",\"country\":\"Tunisia\",\"plate_type\":\"standard T\",\"reviewer\":\"anas\"}'

# Build a dataset and print every step, training nothing
backend\.venv\Scripts\python.exe backend\training\continuous\pipeline.py --dry-run

# Train, evaluate, and register a candidate (old model still serves)
backend\.venv\Scripts\python.exe backend\training\continuous\pipeline.py

# Also activate it and hot reload the API after the gate passes
backend\.venv\Scripts\python.exe backend\training\continuous\pipeline.py `
  --promote --server http://127.0.0.1:8000 --key $env:FEEDBACK_API_KEY
```

The pipeline uses the newest `backend/training/tunisian/runs/*/best.keras` checkpoint unless `--weights` selects one. The packaged ONNX file is only a serving artifact, so a run without a matching Keras checkpoint cannot fine-tune.

By default the pipeline trains with `backend/training/tunisian/augmentation_detector_crop.yaml`, which simulates the low-resolution crops a detector returns from a phone photo (downscale, blur, JPEG noise). The gate also re-scores the candidate and the active model on a 28 px-tall copy of the same test split, so a candidate that only wins on clean crops cannot be promoted. The bundled model scores 92.2% on the clean held-out split and 86.7% at 28 px, which is the gap the retraining profile targets. Disable either behaviour with `--augmentation ""` or `--degraded-eval-height 0`.

### Offline review workflow

The original export/import path still works for reviewing outside the app:

```powershell
cd backend
.\.venv\Scripts\python.exe training\export_feedback.py --output training\feedback_exports\review-2026-11
python training\import_feedback_review.py training\feedback_exports\review-2026-11\feedback_review.csv
python training\export_feedback.py --status approved --output training\feedback_exports\approved-2026-11
```

The export includes source images, plate crops where the detector returned a box, `feedback_review.csv`, and an OCR-compatible `annotations.csv` (now carrying `feedback_id`, `split`, `source`, and `label_source`). For a missed plate, add its pixel box to `bounding_box_json` using `{"x1":120,"y1":300,"x2":360,"y2":365}` relative to that row's image; the import command validates it.

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `PLATE_FEEDBACK_DB` | `backend/data/plate_feedback.sqlite3` | SQLite path for feedback and the model registry. |
| `FEEDBACK_API_KEY` | unset | Required when `APP_ENV=production`; enables team endpoints. |
| `APP_ENV` | `development` | `production` fails closed without a key. |
| `FEEDBACK_AUTO_APPROVE_CONFIRMATIONS` | `true` | Auto-approve high-confidence confirmations. |
| `FEEDBACK_CONFIRMATION_MIN_CONFIDENCE` | `0.85` | Minimum OCR confidence for that rule. |
| `FEEDBACK_AUTO_APPROVE_AGREEMENTS` | `3` | Independent devices needed for agreement approval; `0` disables. |
| `TUNISIAN_ACCEPT_CONFIDENCE` | `0.60` | Minimum specialist confidence when the plate grammar is valid. |
| `TUNISIAN_TTA_ENABLED` | `true` | Read each Tunisian crop at three scales and keep the best one. |
| `TUNISIAN_RECOVERY_ENABLED` | `true` | Re-read tight sub-windows when the three readings are weak or disagree; only `T` layouts can replace the original. |

## Hosting the API

The root `Dockerfile` builds a single API container. Deploy it behind HTTPS and attach persistent storage at `/data`; the feedback database lives at `/data/plate_feedback.sqlite3`. Configure `APP_ENV=production` and a long random `FEEDBACK_API_KEY` in the host's secret manager. Team members enter that key in the app's feedback sheet. Set the mobile build's `EXPO_PUBLIC_API_URL` to the public HTTPS origin. Do not put the feedback key in `EXPO_PUBLIC_*` variables.

Model versions are read from `backend/models/versions/` inside the image. Training and promotion run on the host against the same checkout, so bind-mount that directory into the container; the registry stores paths relative to `backend/`, so the same rows resolve on both sides. If the database lives in a named volume, either bind-mount `/data` to a host directory as well, or copy the promoted artifact into the mount and activate it with `POST /models/{version}/promote`.

Example local container run (PowerShell):

```powershell
docker build -t plate-scanner-api .
docker volume create plate-feedback
docker run --rm -p 8000:8000 `
  -e APP_ENV=production `
  -e FEEDBACK_API_KEY='replace-with-a-long-random-secret' `
  -v plate-feedback:/data `
  -v "${PWD}\backend\models\versions:/app/backend/models/versions" `
  plate-scanner-api
```

For a host/container setup with a shared `/data` directory, point the training shell at the same database and let the pipeline promote and hot-reload:

```powershell
$env:PLATE_FEEDBACK_DB = "<shared-data-dir>\plate_feedback.sqlite3"
backend\.venv\Scripts\python.exe backend\training\continuous\pipeline.py `
  --promote --server https://your-api.example --key $env:FEEDBACK_API_KEY
```

The first startup warms the model sessions and may need outbound access to download the upstream global model files. The current SQLite setup is for one API instance with a persistent volume; use a managed database and object storage before scaling to multiple replicas. Set a retention policy for collected images and restrict database/export access to the team.

## Evaluation

The OCR experiment and report charts for the 900-image Tunisian crop set are under `backend/training/tunisian/`. That crop test does not measure live-camera detector performance. The separate 210-image full-car set has no verified labels, so it is only useful for qualitative checks.

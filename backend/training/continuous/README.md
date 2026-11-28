# Continuous learning

This folder turns reviewed app feedback into a safer model, without ever
retraining the model that is currently serving scans in-place.

```
 mobile scan ──► /feedback ──► SQLite queue ──► review / auto-approval
                                                    │
                                            approved rows only
                                                    ▼
                                         build_dataset.py  (versioned)
                                                    │
                              ┌─────────────────────┴─────────────────────┐
                              ▼                                           ▼
                     OCR crops + annotations                  YOLO plate boxes
                     (train / validation / test)              (future detector work)
                              │
                              ▼
                    fast-plate-ocr fine-tune
                    from the archived .keras
                              │
                              ▼
                    evaluate_candidate.py
                    candidate vs active, same frozen test split
                              │
                              ▼
                       promote_model.py  (gate)
                    registry: candidate → active
                              │
                              ▼
                    POST /models/reload  (hot swap)
```

## Why this shape

* **Human label first.** A single correction is an unverified label. Rows stay
  `pending_review` until a reviewer approves them. The only automatic path is a
  high-confidence *confirmation* (the user accepted the exact text the model
  produced, OCR confidence ≥ `FEEDBACK_CONFIRMATION_MIN_CONFIDENCE`, default
  `0.85`), plus an optional agreement path when
  `FEEDBACK_AUTO_APPROVE_AGREEMENTS` independent devices submit the same
  correction for the same image.
* **Everything is versioned.** Every dataset gets a `dataset_version` and a
  content hash. Every candidate records the dataset it was trained on, the
  metrics, its base version and its artifact SHA-256.
* **The gate is absolute.** A candidate must not regress the frozen test split
  (overall exact match and CER, per-region slices, and feedback-origin slices)
  before it can be activated. See `gate.json`.
* **Serve from a registry.** `backend/models/versions/<version>/` holds the
  immutable ONNX + config. The API reads the active version from SQLite and can
  hot-reload without a redeploy.
* **No leakage.** A plate family (country + type + normalized text) is assigned
  to exactly one split at feedback time, so the same plate cannot appear in both
  training and test data. All rows for one image share the family's split, even
  when reviewers disagree on the text.
* **Disagreements stay visible.** Re-uploading the same image with the same text
  is a duplicate; re-uploading it with different text creates a new row and
  reopens any auto-approved label, so a reviewer resolves the conflict.

## Day-to-day commands

All commands run from the repository root with the backend virtualenv.

Check the queue and stats:

```powershell
curl.exe "http://127.0.0.1:8000/feedback/stats" -H "X-Feedback-Key: $env:FEEDBACK_API_KEY"
curl.exe "http://127.0.0.1:8000/feedback/queue?limit=20&include_image=true" -H "X-Feedback-Key: $env:FEEDBACK_API_KEY"
```

Approve an item (the reviewer can also correct the text and add a box for a
missed plate):

```powershell
curl.exe -X POST "http://127.0.0.1:8000/feedback/<id>/review" `
  -H "Content-Type: application/json" -H "X-Feedback-Key: $env:FEEDBACK_API_KEY" `
  -d '{\"status\":\"approved\",\"corrected_plate\":\"123 T 4567\",\"country\":\"Tunisia\",\"plate_type\":\"standard T\",\"reviewer\":\"anas\"}'
```

Dry-run the pipeline (builds a dataset, prints every command, trains nothing):

```powershell
backend\.venv\Scripts\python.exe backend\training\continuous\pipeline.py --dry-run
```

Train, evaluate, and register a candidate (still served by the old model):

```powershell
backend\.venv\Scripts\python.exe backend\training\continuous\pipeline.py
```

Register, activate, and hot-reload a running API:

```powershell
backend\.venv\Scripts\python.exe backend\training\continuous\pipeline.py `
  --promote --server http://127.0.0.1:8000 --key $env:FEEDBACK_API_KEY
```

Continuous fine-tuning needs the **Keras checkpoint** of the model you want to
improve. The pipeline picks the newest `runs/*/best.keras`; pass `--weights` to
choose explicitly. The packaged ONNX file is only a serving artifact.

### Training for real crops

The clean crop test set overstates field accuracy. On the frozen held-out split,
the bundled model scores 92.2% at native resolution but 86.7% when the same crops
are resized to 28 px tall, which is the size a detector returns from a phone
photo. Two pipeline defaults target that gap:

* `--augmentation training/tunisian/augmentation_detector_crop.yaml` simulates
  low-resolution crops (downscale to 25-55%, blur, JPEG noise) on top of the
  recorded default pipeline. Pass `--augmentation ""` for the package default.
* `--degraded-eval-height 28` scores the candidate and the active model again on
  downscaled copies of the same test split, and the gate adds
  `degraded_exact` / `degraded_cer` checks. A candidate that only improves clean
  crops cannot ship. Set it to `0` to disable.

The gate defaults for those checks live in `gate.json`
(`min_degraded_exact_improvement`, `max_degraded_cer_regression`,
`min_degraded_samples`). When a report has no degraded section the checks are
skipped, so older reports still promote exactly as before.

### Layout-balanced candidates

The label set is heavily skewed: `999A9999` has 545 rows, while `99A99` has one
and `999A99` has four. A model can score well overall and still miss short
layouts because it almost never sees them. For a layout-balanced candidate,
run `python training/continuous/balance_layouts.py --dataset <dir>`; it copies
rare rows in `train.csv` only, never changes `validation.csv` or `test.csv`, and
records the before/after counts under `layout_oversampling` in the manifest. It
is idempotent, so re-running it on an already balanced split is a no-op. Keep the
augmentation pipeline on: duplicated rows must see different rotations, crops and
degradations, otherwise the model memorizes the few source images.

`evaluate_candidate.py` reports `by_layout` for the candidate and baseline, and
the gate adds `layout:<shape>` and `degraded_layout:<shape>` checks for layouts
with at least `min_layout_samples` test rows (default 20). This is what catches
a regression on `99A9999` (two-digit prefix) even when the 3+4-digit majority
is unchanged.

The first candidate built this way, `layout-balanced-v1` (919 train rows, best
checkpoint from epoch 13), passed every gate check and is the active Tunisian
model: frozen-test clean stays 83/90 with the same CER, the 28 px regime improves
78/90 -> 80/90, `999A9999` goes 58/59 -> 59/59, and `99A9999` slips 17/22 ->
16/22 (inside the 5-point tolerance). It also fixed one real feedback crop
(`134T6333`). The single held-out swap is `107T7596` fixed for `90T3095` missed,
so the two models are not identical even where the aggregate is tied.

## Individual stages

Build a dataset from approved feedback (mixing in the original Tunisian splits
by default so the model does not forget the base distribution):

```powershell
python backend\training\continuous\build_dataset.py
```

Score a candidate against the active model on the same frozen test split (add
`--degraded-height 28` to also score real-crop sizes):

```powershell
python backend\training\continuous\evaluate_candidate.py `
  --model backend\training\continuous\runs\<run>\best.onnx `
  --config backend\training\tunisian\plate_config.yaml `
  --baseline-model backend\models\tunisian_ocr.onnx `
  --output backend\training\continuous\runs\<run>\metrics.json `
  --degraded-height 28
```

Apply the gate:

```powershell
python backend\training\continuous\promote_model.py `
  --metrics backend\training\continuous\runs\<run>\metrics.json `
  --model backend\training\continuous\runs\<run>\best.onnx `
  --config backend\training\tunisian\plate_config.yaml `
  --trained-on 800
```

## Layout

| Path | Meaning |
| --- | --- |
| `datasets/<version>/` | Immutable dataset: crops, splits, metadata, manifest. |
| `datasets/latest.json` | Pointer to the most recently built dataset. |
| `runs/<timestamp>/` | Training output, ONNX, `metrics.json`, predictions. |
| `reports/` | Default location for ad-hoc evaluations. |
| `gate.json` | Deployment thresholds. |

Ignored by git (`backend/training/continuous/{datasets,runs,reports}`).

## What is intentionally not automatic

* Corrections are never trained without review (except the two opt-in rules
  above).
* A failed gate cannot be bypassed from the app; `--force` only registers a
  candidate and never activates it by default.
* Detector training data is exported, but detector fine-tuning is not wired in
  yet. Only reviewer-validated boxes are exported; missed plates without a box
  are never used as negatives.
* Privacy: the SQLite database contains vehicle photos. Keep it on a private
  volume, set a retention policy and do not export it to shared storage.

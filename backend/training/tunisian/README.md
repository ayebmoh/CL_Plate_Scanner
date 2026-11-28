# Tunisian OCR fine-tuning

## Dataset audit

- `sample/tn_data/license_plates_recognition_train.csv` contains 900 labeled cropped plates.
- `sample/tn_data/test_private/` contains 210 images without labels. They are not used for training, validation, or reported accuracy.
- Labels use ASCII digits and `T`; five records use `N`. The images for those five records show Arabic lettering, but the annotations collapse that mark to one Latin `N`. This dataset therefore does not provide character-level Arabic transcriptions.
- Repeated plate strings are kept within one split. The seeded split contains 720 training, 90 validation, and 90 test images.

## Model

Fine-tune the existing `cct-s-v2-global-model` CCT-S v2 checkpoint. The plate alphabet and input dimensions match the released checkpoint, so its character recognizer weights can transfer. This Tunisian specialist has no country-region head; the original global model remains available for Qatar and other region predictions.

The pretrained Keras checkpoint is downloaded from the upstream `arg-plates` release and its SHA-256 is verified against the release metadata:

- `cct_s_v2_global.keras`: `dc6db494714d88e1fb0a21b4e4e96089842dd5440418262abfc382454453c2c8`
- `cct_s_v2_global_model_config.yaml`: `244c3c712205750e9747bca4707cd553a84005f41959745bff676b0fca8faba3`

## Reproduce

From the project root in PowerShell:

```powershell
python -m pip install -r backend/training/requirements-training.txt
python backend/training/prepare_tunisian_split.py --seed 42
$env:KERAS_BACKEND = 'tensorflow'
python -m fast_plate_ocr.cli.train `
  --model-config-file backend/training/tunisian/pretrained/cct_s_v2_global_model_config.yaml `
  --plate-config-file backend/training/tunisian/plate_config.yaml `
  --annotations backend/training/tunisian/splits/train.csv `
  --val-annotations backend/training/tunisian/splits/validation.csv `
  --validate-dataset error `
  --weights-path backend/training/tunisian/pretrained/cct_s_v2_global.keras `
  --epochs 35 --batch-size 32 --lr 0.0001 `
  --early-stopping-patience 7 --early-stopping-metric val_plate_char_acc `
  --seed 42 --output-dir backend/training/tunisian/runs
```

The training run used the released CCT-S v2 global checkpoint, learning rate `0.0001`, batch size 32, and early stopping on validation character accuracy. Its best checkpoint was epoch 28.

Export the best checkpoint and evaluate it on the held-out test split:

```powershell
$env:KERAS_BACKEND = 'tensorflow'
python backend/training/tunisian/export_tunisian_onnx.py `
  --model backend/training/tunisian/runs/<run>/best.keras `
  --plate-config-file backend/training/tunisian/plate_config.yaml `
  --save-dir backend/training/tunisian/runs/<run>
python backend/training/evaluate_tunisian.py `
  --split backend/training/tunisian/splits/test.csv `
  --model backend/training/tunisian/runs/<run>/best.onnx `
  --config backend/training/tunisian/plate_config.yaml `
  --output backend/training/tunisian/runs/<run>/test_predictions.csv
```

`export_tunisian_onnx.py` closes the temporary ONNX file before tf2onnx writes it, which avoids a Windows file-lock error in the upstream exporter.

## Results

| Evaluation | Result |
| --- | ---: |
| Global CCT-S v2 baseline, held-out crops | 0/90 exact; 32.12% character error rate |
| Base fine-tune, validation crops (best checkpoint) | 87.0% exact; 96.06% character accuracy |
| Base fine-tune, held-out crops | 83/90 exact (92.22%); 3.05% character error rate |
| Base fine-tune, same held-out crops, multi-scale read | 84/90 exact (93.33%) |
| Base fine-tune, same held-out crops resized to 28 px | 78/90 exact (86.67%); 5.81% character error rate |
| Active `layout-balanced-v1`, held-out crops, multi-scale read | 83/90 exact (92.22%); 3.05% character error rate |
| Active `layout-balanced-v1`, same held-out crops resized to 28 px | 80/90 exact (88.89%); 4.65% character error rate |
| Existing detector on unlabeled full-car photos | 203/204 unique images detected (six exact duplicate files skipped) |

The 28 px row is the detector-crop regime: the sample full-car photos are only 383-850 px wide, so a crop is 19-60 px tall. That is the gap `augmentation_detector_crop.yaml` and the `degraded_*` gate checks target.

The 90-image test split was grouped by full plate text before training and was not used to choose a checkpoint. The full-car detection count is only a pipeline smoke check: those images have no labels, so it does not establish OCR accuracy or end-to-end plate accuracy.

## Layout coverage

The label set is dominated by the 3-digit-prefix layout, so overall accuracy
hides the rare layouts:

| Layout | Train rows | Held-out test rows | Base model exact | Active `layout-balanced-v1` exact |
| --- | ---: | ---: | ---: | ---: |
| `999A9999` | 421 | 59 | 98.3% | 100% |
| `99A9999` | 206 | 22 | 77.3% | 72.7% |
| `999A999` | 64 | 7 | 100% | 100% |
| `99A999` | 20 | 1 | 100% | 100% |
| `999A99` | 4 | 0 | — | — |
| `99A99` | 1 | 0 | — | — |
| `999999A` | 4 | 1 | 0% (drops the `N` mark) | 0% (drops the `N` mark) |

`99A9999` is the real weak spot among common layouts: the model often misses the
`T` and returns a 6-7 digit serial. The short layouts have almost no
independent test evidence, so a clean-crop score cannot prove they generalize.
Oversample rare layouts in the training CSV only and keep `validation.csv` and
`test.csv` frozen; then read the `by_layout` report from
`training/continuous/evaluate_candidate.py` before promoting.

The active `layout-balanced-v1` fine-tune was trained on the layout-oversampled
CSV (919 train rows) starting from the base checkpoint. On the frozen test split
it ties the base model on clean crops (83/90, same CER), improves the 28 px
detector-crop regime from 78/90 to 80/90 (CER 5.81% -> 4.65%), and moves one
`99A9999` sample the other way; that -4.5 point slice is inside the gate's
5-point layout tolerance. Across all 900 labelled crops it reads 863 exact
clean (95.89% vs 860) and 824 exact at 28 px (91.56% vs 812). Those 900 rows
include train/validation data, so treat them as a regression guard, not as
held-out accuracy.

Do not use `test.csv` for training or checkpoint selection. The trained ONNX and Keras weights, logs, predictions, and split manifests are kept under the ignored `runs/` and `splits/` directories.

## Deployment boundary

The trained model recognizes the dataset's ASCII labels, using `T` as the Latin transcription for the Tunisian Arabic plate mark; it is not Arabic-script OCR. The API loads the exported ONNX specialist from `backend/models/tunisian_ocr.onnx` and reads every crop three ways (as-is, sharpened 3x upscale, contrast-equalised 3x upscale), keeping the best-scoring reading. When those readings are weak or disagree, it also reads tight horizontal bands and side trims of the detector crop and keeps a `T`-layout reading supported by at least two windows; a six-digit window reading is never allowed to replace the original, because it is ambiguous with a foreign serial. It identifies Tunisia when that reading matches either 1-3 digits + `T` + 1-4 digits or the six-digit layout printed with the Arabic country mark, at confidence >= `TUNISIAN_ACCEPT_CONFIDENCE` (default 0.60); a duplicated `TT` separator is collapsed when that is the only valid reading. On the 90 held-out cropped plates the rule now selects 90/90, 84 of them exact. The six-digit shape is inherently ambiguous: a six-digit foreign plate is reported as Tunisia, which is the accepted trade-off while Tunisia is the primary market. These are crop-set results, not a full-camera country-classification metric. The 210 unlabeled full-car images need verified transcriptions before they can contribute to end-to-end accuracy. When the Tunisian rule does not match, the API preserves the global OCR text and region output; the global region model has no UAE label, so it may guess another region for Dubai plates until UAE-specific training and evaluation are added. Verify commercial terms for both the dataset and pretrained model before release.

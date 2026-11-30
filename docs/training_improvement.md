# Improving crop-model accuracy

Project: Autonomous Precision Weed Extraction Rover  
Prepared: 16 November 2026

## 1. Objective and current evidence

Improve detection of the selected crop under the rover's actual camera conditions,
then verify that crop protection suppresses the correct extraction-zone points.
Do not treat training loss or a single overall “accuracy” number as acceptance.

The current dataset configuration defines one class, `0: crop`. This model is a
crop-protection model; it is not a trained weed classifier. A `not_crop` point is
outside detected crop protection, not proof of a weed.

Repository findings:

| Finding | Implication / action |
| --- | --- |
| `prepare_selected_crop_dataset.py` generates polygons from green pixels | Review these weak labels manually; weeds may be labeled crop and dry/shadowed crop tissue may be missed. |
| The preparation script randomly splits individual images into train and validation | Split by recording session/row before annotation to avoid near-duplicate leakage. It does not create a test split. |
| The preparation script writes into existing output folders | Old images and labels can remain. Use a new versioned dataset folder, not an already populated dataset. |
| `audit_yolo_dataset.py` checks coverage, minimum row length, and class IDs | Passing it does not establish coordinate validity, polygon quality, correct annotation type, or absence of leakage. |
| `run_detection.py` converts model boxes to `Detection` objects | Current targeting uses bounding boxes even for segmentation models; segmentation masks are not consumed by the targeting backend. |
| The website uses prepared scenario results | Website behavior is not evidence of model accuracy. |

No dataset or training metrics were available for this review. The findings above
are risks to investigate, not a confirmed diagnosis of the existing weights.

## 2. Preserve the baseline

Before changing anything:

- Keep existing weights unchanged. Record the exact checkpoint used, its task,
  training data version, and class names. Do not infer task solely from a filename.
- Save training `args.yaml`, `results.csv`, metric plots, and representative failure
  images if available. Record unavailable information explicitly.
- Create a failure log with: image ID, session, lighting, expected crop region,
  predicted region, confidence, failure type, and proposed correction.
- Categorize failures: missed crop, weed protected as crop, inaccurate boundary,
  crop missed in shadow, crop too small, or wrong zone decision.
- Reserve a fixed evaluation set before changing labels or parameters.

Deliverable: a baseline report with annotated examples and measurements.

## 3. Define one consistent annotation task

Start with one selected crop, such as onion. Keep groundnut separate until the
onion workflow is reliable. A single shared `crop` class cannot identify which
crop species was detected if several species are mixed into training.

Choose one annotation type per experiment:

| Type | Label requirement | Appropriate use |
| --- | --- | --- |
| Detection | Tight bounding boxes around visible selected-crop plants, with a consistent plant-instance rule | Simplest match for the existing box-based targeting code. |
| Instance segmentation | Consistent polygons outlining visible selected-crop tissue | Useful for irregular foliage boundaries, but mask-aware targeting requires further implementation. |

For dense overlapping plants where instances cannot be separated reliably,
resolve the annotation policy before labeling the whole dataset. Document how
partial plants, disconnected leaves, and occlusion are handled.

Rules:

- Label every visible selected crop, including small and partial plants.
- Do not label weeds as crop merely because they are green.
- Include visible dry or shadowed crop tissue; do not annotate hidden geometry.
- Use empty label files only for verified images without the selected crop.
- Do not run automatic preparation over corrected labels: it can overwrite them.
- Have a second reviewer inspect difficult images and a sample of all labels.

If the objective becomes explicit weed identification, define weed labels and
collect appropriate data as a separate task. Do not rename complement points
“weeds” without that evidence.

## 4. Collect representative field data

Use the intended camera, mounting height, viewing angle, resolution, and working
region. Include static views and frames captured at expected rover movement.

Cover sunlight, shadow, backlight, wet/dry soil, different crop sizes, sparse and
dense weeds, overlapping plants, partial crops, clutter, and motion blur. Include
hard negatives: weeds without crops, soil, residue, pipes, and stones. These
examples teach crop/background separation, not object-specific hazard recognition.

As a planning starting point, aim for 500–1,000 distinct, usable images for one
crop across multiple independent sessions. This is not an accuracy guarantee;
use error patterns and learning curves to decide whether more data is needed.
Avoid collecting hundreds of nearly identical adjacent video frames.

Record at least:

```text
image_id, session_id, date, field_row, crop, camera_height,
lighting, soil_condition, motion, annotation_version, split
```

## 5. Create independent dataset splits

Use approximately 70% train, 15% validation, and 15% test, allocating whole capture
sessions or field rows together. Independence is more important than exact ratios.
Never split neighboring frames from the same clip across these sets. Check exact
and near duplicates across splits.

- Train: fit model parameters.
- Validation: choose model, settings, and confidence threshold.
- Test: final evaluation after model selection; do not repeatedly tune against it.
- New field session: confirmation on conditions outside the development sessions.

Use a fresh folder such as:

```text
datasets/onion_v2/
  images/train/   images/val/   images/test/
  labels/train/   labels/val/   labels/test/
  manifest.csv
  annotation_policy.md
```

Create `configs/onion_v2.yaml` with an absolute dataset path for your machine to
avoid ambiguity in dataset-root resolution:

```yaml
path: /absolute/path/to/Weeding_robort/datasets/onion_v2
train: images/train
val: images/val
test: images/test
names:
  0: crop
```

Replace the placeholder path before running commands.

## 6. Check labels before training

Run the existing audit:

```bash
python -m scripts.audit_yolo_dataset --dataset datasets/onion_v2 --classes 1
```

Then perform checks the current audit does not cover:

- Every image opens and has positive dimensions.
- Detection rows contain class plus four numeric normalized box values.
- Segmentation rows contain class plus at least three coordinate pairs.
- Coordinates are finite and within [0, 1]; box width/height are positive.
- Polygons are usable and correspond to the visible plant.
- Image and label filenames match, and intended objects are not unlabeled.
- No duplicate or related capture sequences cross split boundaries.
- Test images exist: the current audit does not fail solely for an empty test set.

Generate or inspect image-and-label overlays for every validation/test image and
all weakly generated training labels. Fix label mistakes before adding epochs.

## 7. Run a controlled training baseline

Create a virtual environment and install project dependencies. The repository's
minimum package versions do not guarantee support for every checkpoint: confirm
the installed Ultralytics version can load the selected YOLO26 checkpoint.
Record the working package versions and hardware for reproducibility.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-ai.txt
python -m pip freeze > requirements-training-lock.txt
```

For manually reviewed bounding-box labels:

```bash
python -m scripts.train_yolo \
  --data configs/onion_v2.yaml \
  --task detect --model yolo26n.pt \
  --epochs 100 --imgsz 768 --batch 8 \
  --patience 30 --name onion_v2_detect_baseline
```

For manually reviewed polygon labels, use a separate run:

```bash
python -m scripts.train_yolo \
  --data configs/onion_v2.yaml \
  --task segment --model yolo26n-seg.pt \
  --epochs 100 --imgsz 768 --batch 8 \
  --patience 30 --name onion_v2_segment_baseline
```

These are starting settings, not an optimized recipe. Use a supported device;
reduce batch size if memory is insufficient. CPU training can be slow. Initial
pretrained checkpoints may require a download.

Do not launch both experiments unless comparing annotation tasks is useful.
The current training wrapper does not expose all Ultralytics settings, such as
seed or augmentation controls. Record its generated `args.yaml`; extend the
wrapper deliberately if those controls are needed.

Change one variable per experiment: labels first, then data coverage, then image
size/model capacity or training settings. Keep the same splits for comparisons.
Do not combine dataset changes, threshold changes, and a larger model in one run
and attribute the result to one cause.

## 8. Evaluate model quality and targeting separately

Validate the selected detector on validation data:

```bash
python - <<'PY'
from ultralytics import YOLO
model = YOLO('runs/ai_validation/onion_v2_detect_baseline/weights/best.pt')
model.val(data='configs/onion_v2.yaml', split='val', imgsz=768, plots=True)
PY
```

After selection, change `split='val'` to `split='test'` for final evaluation.
Use the matching segmentation checkpoint for a segmentation experiment. Preserve
reports in distinct run folders. Confirm the resolved dataset path and image
counts in the logs before accepting results.

Record precision, recall, mAP50, and mAP50–95, plus results broken down by lighting,
plant size, and capture session. For segmentation, inspect mask metrics as well
as box metrics. Use one stated matching criterion when counting detection errors.

Separately evaluate actual zone decisions against manually labeled crop regions:

- Unsafe crop-point rate: crop-occupied evaluation points emitted as `not_crop`,
  divided by all crop-occupied evaluation points.
- Unnecessary blocking rate: crop-free evaluation points suppressed, divided by
  all crop-free evaluation points.
- End-to-end frame latency on the intended computer, including preprocessing,
  inference, targeting, and output delivery.

Report counts and denominators, not only percentages. Human reference labels
must determine whether a point is crop occupied, not the model's own predictions.
A synthetic targeting test passing does not validate the trained model.

## 9. Tune confidence and protection using validation only

The current inference defaults are crop confidence 0.25 and guard margin 32 px.
Compare confidence values such as 0.15, 0.25, 0.35, and 0.50 against validation
labels. Lower thresholds can protect more crops while blocking more background.
Choose based on observed errors rather than visual neatness.

```bash
python -m scripts.run_detection \
  --model runs/ai_validation/onion_v2_detect_baseline/weights/best.pt \
  --source path/to/held_out_field.jpg \
  --conf 0.25 --guard-px 32 \
  --save-dir runs/onion_v2_overlay
```

The script opens a desktop window; press a key to close an image, or `q` for video.
Use separate save directories per run because frame filenames restart at zero.

The guard is in pixels. Its physical size changes with camera geometry and image
resolution. Do not treat 32 px as a calibrated tool clearance. Compare guard
settings with the intended camera mount and evaluate them before hardware use.

## 10. Diagnose the remaining failures

| Observed pattern | Next action |
| --- | --- |
| Good train scores, poor independent-session results | Check leakage, memorization, field mismatch, and missing conditions. |
| Misses in shadows or dry foliage | Correct those labels and add independently captured examples. |
| Weeds repeatedly labeled as crop | Review green-generated labels; add carefully labeled weed-only negatives. |
| Small crops missed | Check camera distance, resolution and annotations; compare image size under a latency budget. |
| Tight masks but many blocked zones | Current backend uses boxes; evaluate mask-aware targeting separately. |
| Training loss improves while validation degrades | Keep the better validation checkpoint; investigate overfitting and data coverage. |
| Recall rises but background blocking increases | Review precision/recall tradeoffs and point-level protection metrics. |

Collect failure examples into the next training version. Keep a new untouched
holdout if you use former test failures to guide model development.

## 11. Acceptance and deliverables

The existing project guide proposes at least 90% held-out crop-view protection as
an early AI validation gate. This is a development target, not hardware readiness.
Define precisely what counts as a protected view and also report point-level
crop errors. An aggregate score can hide failures in particular conditions.

Before integrating real inference into the website, require:

- Reviewed labels and documented, independent splits.
- A reproducible baseline and a comparison against the previous checkpoint.
- Validation and untouched-test reports, with important condition breakdowns.
- Reviewed saved overlays for representative successes and failures.
- Measured latency on the intended device and a documented operating threshold.
- Written limitations, especially crop/background ambiguity and box-based targeting.

Before enabling extraction, additionally require validated weed/action selection,
physical calibration, communication timeouts, stale-frame handling, and stop
behavior. No finite offline test establishes that extraction is universally safe.

Suggested work order:

1. Save baseline failures and agree on annotation rules.
2. Collect representative independent sessions and reserve the splits.
3. Correct labels and complete visual/data audits.
4. Train one baseline, analyze errors, and improve the dataset.
5. Select settings on validation, then evaluate once on the held-out test set.
6. Connect accepted real inference to image upload; add live camera afterward.

Run log template:

```text
Run ID:
Dataset version / split manifest:
Annotation task and class mapping:
Checkpoint / package versions / device:
Training arguments / random seed:
Validation precision / recall / mAP:
Test precision / recall / mAP:
Unsafe crop points / total crop-occupied points:
Unnecessarily blocked points / total crop-free points:
Latency and measured hardware:
Known failure conditions:
Decision / next experiment:
```

## Official references

- [Ultralytics training arguments](https://docs.ultralytics.com/modes/train/)
- [Ultralytics validation and metrics](https://docs.ultralytics.com/modes/val/)
- [Segmentation dataset format](https://docs.ultralytics.com/datasets/segment/)
- [Instance segmentation workflow](https://docs.ultralytics.com/tasks/segment/)

Commands above were checked against the repository interfaces and official
workflow documentation. Retraining and model evaluation were not run for this
document; no improvement in accuracy has yet been measured.

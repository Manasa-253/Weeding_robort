# Weeding Rover Field Console

The local console records field sessions, inspects onion foliage predictions,
and demonstrates rover behavior without physical hardware. It uses vanilla
HTML/CSS/JavaScript, the existing Python HTTP server, OpenCV, SQLite, and
Ultralytics for optional model inference.

## Video Analysis

Open <http://127.0.0.1:8090/review.html> after starting the console. Select
`rover/media/sample-onion-topdown.mp4`, set a source-pixel margin and choose
Analyze. Pause to inspect the last 60 frames or advance one frame. Review
supports images and OpenCV-decodable videos up to 256 MB. One local review
runs at a time. A new upload or settings change replaces it.

The separate review route uses the configured three-class ResNet-18 U-Net
(`weights/crop_weed/lincoln_fold4/best.pt`, local only, with sibling
`familiarity_v2.pt`), which is also the console default. It was trained on 12
Lincoln images with soil, onion and weed labels. `runs/onion/onion_safe/best.pt`
adds 188 partially labelled frames from other footage. Lincoln masks encode crops in red and
weeds in blue. Partial labels alone cannot teach weed versus soil. Use the
existing training scripts and respect Lincoln's non-commercial terms. Box-only
YOLO weights cannot supply these masks and are rejected in review.

OpenCV decodes sequentially. One forward pass at width 1216 supplies both
layers. Winning pixels must meet max(0.70, Settings confidence, default 0.35).
Region percentages show mean pixel scores for components of at least 100 px.
Counts include small fragments. Cyan outlines enclose all crop winners plus
the margin (16 px initially). Red shows raw weed predictions, including blocked
areas. Yellow crosses mark interior points of components of at least 60 px
entirely outside protection. Unfamiliar frames suppress both layers. Missing
scene checks or missing crop winners disable proposals. No actuator receives them.

Local training logs report test IoU 0.4074 onion and 0.6488 weed on four
Lincoln images (0.3301 and 0.5324 for `onion_safe`). These are training-run metrics, not field-video validation.
Six top-down frames took 526–1114 ms each for CPU inference including scene
checking, excluding rendering and transfer. Collect and independently label
target-field videos, retrain both classes and validate missed crops and false
targets before relying on predictions. No camera-to-tool calibration is included.

## Run the console

Run from the repository root with a Python environment that supports the selected
PyTorch build.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-ai.txt
python -m scripts.serve
```

On Windows PowerShell activate with `.venv\Scripts\Activate.ps1`.
Open <http://127.0.0.1:8090>. Frontend assets are served directly from
`rover/web`. The server binds to loopback. Use `--port` to change the port
or `--no-video-lab` to disable the legacy video backend. The
targeting demo and video lab pages are in `website/dist`.

| Variable | Default | Purpose |
| --- | --- | --- |
| `ROVER_DB` | `runs/operations/rover.sqlite3` | SQLite database path |
| `ROVER_MODEL` | Empty | Initial trusted local onion segmentation checkpoint |
| `ROVER_EVALUATION` | Empty | Initial Ultralytics run directory or `results.csv` |

All variables are optional. Saved SQLite settings take precedence over model and
evaluation defaults. Set a different database path before starting to use a new
store. Original and annotated frames are persisted only when you select
**Save result**. Start the matching session type before saving to associate
captures with that session.

## Simulation and live monitoring

1. In **Field sessions**, start a Simulation session and provide dimensions.
2. In **Live vision**, select **Start demo frames**, then save a frame.
3. In **Field sessions**, exercise manual direction controls. Select Autonomous
   and use **Route step** while demo frames are current. A step moves the
   simulator on a local grid. Try link loss, low battery, and the simulated
   E-stop, then restore the conditions and reset the latch in Manual.
4. End the session and download its JSON report. In **Detection history**, use
   source, session, date and model filters and export the matching rows to CSV.

For a physical camera, open **Live vision**, allow browser camera access and select
the desired camera. Set preferred width, height, and FPS in **Settings**. Reconnect
to apply camera changes. Use **Start inference** with loaded weights. The backend
returns onion labels, confidence scores, boxes, polygons, protected regions, and
original and annotated JPEGs. **Upload image or video** accepts JPEG/PNG and
browser-decodable videos. Video inference samples frames during playback. The
legacy video lab remains available for offline research workflows. **Saved
recordings** in **Live vision** plays three bundled excerpts from existing local
research runs. **Video outcome** reports the archived sampled-frame decisions
and predicted onion-region range for each excerpt. These are software dry-run
results from the legacy pipeline. Uploaded videos show outcomes from the
configured onion segmentation model as frames are processed. Playback works
without model weights.

## OnionFoliageSET dataset and training

The [onion training report](docs/onion_training_report.md) and
[archived run records](docs/prototype/results/onion/) cover the earlier onion
models. Download and open the [offline prototype dashboard](docs/prototype/dashboard.html)
for crop/weed evaluation charts and simulation playback.

[OnionFoliageSET](https://zenodo.org/records/10995125) contains aerial green onion
imagery. Extract its image archive and place `Train.json`, `Validation.json`,
and `Test.json` in one directory. Inspect `categories` in the COCO files and
pass the green onion category ID to the converter. The converter preserves
the source splits and writes empty label files for images with zero selected
instances. Review polygons and check for scene overlap before training.

```sh
python -m scripts.prepare_onion_foliage --images datasets/raw/foliage/images \
  --annotations datasets/raw/foliage --category-id "$ONION_CATEGORY_ID" \
  --output datasets/onion_foliage_yolo
python -m scripts.train_yolo --data datasets/onion_foliage_yolo/data.yaml \
  --task segment --epochs 100 --name onion_foliage
```

Set `ONION_CATEGORY_ID` to the numeric ID before running the converter. Put the trained
`weights/best.pt` path reported by the training script in **Settings** or
`ROVER_MODEL`. The console accepts a trusted Ultralytics segmentation
checkpoint with one class named `onion`. The checked-in `crop` segmentation
and onion box detection checkpoints belong to the legacy workflow.

Point **Settings → Training results.csv or run directory** at the run output
to show validation metrics and history. A sibling `confusion_matrix.png` and
a sibling `test_metrics.json` containing a flat object of numeric held-out
metrics are optional. Generate held-out metrics independently on the
`test` split. The console displays supplied artifacts as evaluation data.

## Architecture and API

Browser camera or media → frame upload → onion model → red onion frames →
optional SQLite capture → analytics and reports.
The simulator records independent movement events. The current decision is
Hold for observation only. The console and `scripts.onion_video` put a red
frame around onion regions only; hazard boxes in saved videos are magenta. The U-Net still compares onion, soil and weed scores internally.
The console requires at least 0.70 onion probability per pixel, then applies
the configured region confidence filter. The `protection` polygons in the API
response are wider: they enclose every pixel where onion is the most likely class,
at any confidence, plus the margin. The video command defaults to
`--conf 0.70`. A region can contain multiple plants or part of one plant.
When the familiarity check rejects a frame, its onion regions are drawn in red frames and
marked UNVERIFIED. They are not counted, protected or used as weed targets, and the decision
stays Hold.

At 0.70 on the four Lincoln fold 4 test images, the default Lincoln model covers at
least a quarter of 98% of labelled onion regions, and 98% of its detections touch
onion (`onion_safe`: 91% and 81%). This is one field. On 115 sampled frames of
Swedish phone footage it would find 5–12% of onion pixels, and its scene check hid
all 115. Select `onion_safe` in Settings to compare on other fields.

On Lincoln fold 4 with the local onion_safe checkpoint, 0.70 gave the highest
onion mask IoU on four validation images among 0.50, 0.60, 0.70, 0.80, 0.85,
0.90, 0.95 and 0.98. On four test images, moving from 0.50 to 0.70 changed
pixel precision from 38.07% to 47.12%, recall from 73.64% to 60.76%, and
IoU from 33.51% to 36.13% after small-component filtering. These results
do not establish performance on rover footage.

Operations endpoints use the `/api/ops/` prefix and return JSON unless indicated.

| Method | Endpoints | Input |
| --- | --- | --- |
| GET | `status`, `overview`, `settings`, `evaluation`, `matrix` | `matrix` returns PNG |
| POST | `infer` | JPEG/PNG with `?source=image\|video\|camera`, or `{}` with `?source=simulation` |
| POST | `capture` | `{"token": "..."}` using a token returned by inference |
| GET | `capture`, `report` | `?id=...` or `?session=...` |
| GET | `history`, `csv` | Optional `source`, `session`, UTC dates `from` and `to`, and model `search` |
| POST | `session`, `end` | Session accepts `name`, `width`, `length`, `source` (`observed` or `simulation`) |
| POST | `settings` | Complete settings object obtained from GET |
| POST | `command`, `camera` | Simulator `action` and optional `speed`, or browser camera `state` |

## Limits and hardware work

Counts are per-frame detections and can include the same onion in successive
frames. Measured area, real movement history, and GPS depend on validated
positioning and calibration. Aerial segmentation is a starting point for
training. Ground-level onion validation, independently validated weed
identification, trained weights and test metrics, and physical integration
remain project milestones. See the [hardware integration guide](docs/rover_hardware.md).

Run `python -m pytest -q` for the existing and new tests. The HTTP tests open
local loopback ports.

## Existing AI validation workflows

For inaccurate crop predictions, follow the [training improvement guide](docs/training_improvement.md)
before retraining. It covers annotation correction, independent dataset splits,
controlled experiments, and model/zone-level evaluation.

## Laptop demonstration

Run `python3 -m scripts.demo_project` for an interactive desktop presentation
using sample crop detections and the real targeting backend. No camera or AI
dependencies are needed; Python with Tkinter is required.
See [the presentation walkthrough](docs/demo.md).

AI validation workspace for the Autonomous Precision Weed Extraction Rover.
The current implementation focuses on the first AI phase: collect selected-crop
images, annotate a small YOLO dataset, train a lightweight YOLO26 model, and
validate `~crop` working points against extraction zones before connecting rover
actuators.

## AI Validation Quick Start

1. Create a Python environment and install AI dependencies:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install -r requirements-ai.txt
   ```

2. Capture onion or groundnut images:

   ```powershell
   python -m scripts.capture_dataset --crop onion --condition sunlight
   python -m scripts.capture_dataset --crop groundnut --condition shadow
   ```

3. Annotate the selected crop as YOLO `crop`, then place the export in
   `datasets/crop_non_crop`.

   - To extract the latest exported dataset zip into a working folder, run:

     ```powershell
     python -m scripts.use_latest_zip_dataset
     # or to overwrite an existing working folder
     python -m scripts.use_latest_zip_dataset --force
     ```

4. Audit labels and train the initial lightweight model:

   ```powershell
   python -m scripts.prepare_selected_crop_dataset
   python -m scripts.audit_yolo_dataset
   python -m scripts.train_yolo --task segment --epochs 100 --imgsz 768 --name selected_crop_recall
   ```

5. Validate detections and four extraction zones from a camera or field image:

   ```powershell
   python -m scripts.run_detection --model runs/ai_validation/selected_crop_recall/weights/best.pt
   python -m scripts.run_detection --model runs/ai_validation/selected_crop_recall/weights/best.pt --source sample.jpg --conf 0.25 --guard-px 32
   ```

See [docs/ai_validation.md](docs/ai_validation.md) for annotation rules,
sunlight/shadow checks, segmentation training, and the current actuator handoff
boundary.

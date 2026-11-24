# Day 1 baseline: onion-body checkpoint

24 November 2026. Covers Day 1 of the work plan (environment, first inference,
pilot images, overlay review, baseline summary).

## Result

The checkpoint did not protect the crop on this pilot set. Every zone point in
every image was emitted as `not_crop`.

| Measure | Count |
|---|---|
| Images | 15 (13 onion, 1 onion-free, 1 weed frame with possible onion leaves at the edge) |
| Zone points emitted as `not_crop` | 60 / 60 |
| Crop-occupied points emitted (unsafe crop-point rate) | 12 / 12 |
| Points within 32 px of crop left unprotected | 15 / 15 |
| Crop-free points suppressed (unnecessary blocking) | 0 / 27 |
| Points not scored because identity was ambiguous | 6 |
| Images with any detection at conf 0.25 | 4 / 15 |
| Boxes at conf 0.25 | 5: four on onion bulbs, one on a stone (p08, 0.62) |
| Weeds marked as crop at conf 0.25 | 0 |
| Pipeline time per frame | median 23.7 ms, range 22.5 to 33.1 ms |

The 0 / 27 blocking figure carries no information: nothing was blocked anywhere.
Timing is inference, targeting, and overlay drawing on an Apple M5 CPU. It is not
a rover latency measurement.

## Why

The boxes fall on exposed bulbs, and onion foliage gets nothing. In p03, p07, and
p10 the model boxed a bulb, or part of one, and ignored the leaves and the other
plants. The dataset is named "Onion Body", so the likely cause is that its labels
cover bulbs only. The dataset is not in this repository, so this is an inference
from the predictions.

A setup fault was checked and looks unlikely:

- Ultralytics 8.4.53 (the version recorded in the checkpoint) and 8.4.123 (installed)
  gave the same counts and the same top four confidences on all 15 images.
- On three extra photos of harvested bulbs it found 1, 3, and 2 bulbs at conf 0.25,
  missing most of the bulbs in each.
- At conf 0.01 the nine onion images without a detection still peak at 0.064 or lower, while the
  onion-free p14 reaches 0.20. Lowering the threshold alone is not a promising fix.

The checkpoint's stored training-time validation scores are precision 0.72, recall
0.62, mAP50 0.74. They describe its own dataset and do not transfer to these views.

## What this does and does not show

- The photos are public Wikimedia Commons images, not the rover camera. They check
  the workflow. **They are not field performance evidence.**
- Reference points were marked by Claude from the raw images before any inference.
  The project owner has not confirmed them. 15 images from mixed sources is a small
  sample.
- Photo scale, angle, and resolution vary (mostly 1280 px wide), so the fixed 32 px
  guard covers a different ground distance in each one.
- The automatic lighting tag marked hard-sun p05 and p09 as `usable`.

## Five representative overlays

| Image | Shows |
|---|---|
| [p01](overlays/p01_row_weeds.jpg) | Rows with furrow weeds: no detections, Z1 and Z4 land on onions |
| [p02](overlays/p02_row_closeup.jpg) | Clear close plants: no detections, Z1 to Z3 land on onions |
| [p08](overlays/p08_seedling_portrait.jpg) | Seedling missed, stone detected at 0.62 |
| [p10](overlays/p10_bulbs_surface.jpg) | One bulb found of several, Z1 and Z4 land on onions |
| [p11](overlays/p11_dense_shadow.jpg) | Low sun and shadow: no detections, Z3 lands on onion |

Overlay images adapt the photos credited in `image_sources.csv` (boxes and markers
added). p02 and p08 overlays are CC BY-SA 4.0, p10 is CC BY-SA 3.0, p01 is CC BY 2.5,
and p11 is CC0.

## Files

- `settings.json`, `requirements-lock.txt`: checkpoint hash, settings, versions
- `predictions.json`, `points.csv`: boxes and per-zone outcomes
- `reference_points.csv`: expected protection, marked before inference
- `failure_log.csv`: image ID, session, lighting, expected crop, failure, correction
- `image_sources.csv`: author, license, source page, hash

The five overlay images stay on the local machine and are not in git.
Images are in `datasets/pilot_day1/` and the full overlay set is in
`runs/baseline_day1_batch/`. Both are ignored by git.

## Repeat the run

```bash
source .venv/bin/activate
python -m scripts.run_baseline \
  --model weights/selected_crop/onion_body_yolo26_detect/best.pt \
  --images datasets/pilot_day1 \
  --reference docs/baseline_day1/reference_points.csv \
  --conf 0.25 --guard-px 32 --save-dir runs/baseline_day1_repeat
```

The single-image command in the work plan also ran. Its saved overlay is
byte-identical to the batch overlay for p01.

## Decision and next task

Do not use this checkpoint for crop protection. The next training set needs labels
on whole visible onion plants, foliage included. Next is Day 2: capture 30 to 50
frames with the intended rover camera and mount, across separate sessions or rows.
Include small plants, shade, hard sun, nearby weeds, stones, and crop-free soil.
Bare soil is absent from this pilot set.

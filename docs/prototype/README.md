# Crop/weed prototype: final five-fold report

24 November 2026. Replaces the [interim fold 4 report](interim_fold4/README.md).

## Verdict

The software prototype runs end to end in simulation. On 20 images from one field, each
scored by a model that never trained on it, it picks weeds well and rarely touches
onions. **It is not ready for real extraction.** It has seen one onion field, it fails in
other fields, and no hardware is connected. A check now stops it in every unfamiliar
place tried.

## Five-fold results

20 images, time-ordered blocks of four. Settings were fixed before scoring. The
frame-edge fix came later and is shown separately.

| Measure | Edge fix off (fixed in advance) | Edge fix on (now the default) | Old onion-body detector |
|---|---|---|---|
| Targets on a weed | 66 / 67 | 64 / 64 | 6 / 80 |
| Targets touching onion (8 px tool disc) | 1 / 67 | 0 / 64 | 9 / 80 |
| Targets within 32 px of onion | 6 / 67 | 5 / 64 | 40 / 80 |
| Reachable weed zones hit | 64 / 69 | 62 / 69 | 6 / 69 |
| Onion grid points left unprotected | 81 / 8,350 (1.0%) | 77 / 8,350 (0.9%) | 8,350 / 8,350 |
| Clear grid points blocked | 14,006 / 147,106 (9.5%) | 26,108 / 147,106 (17.7%) | 0 (protects nothing) |

Pixel IoU: soil 0.949, onion 0.408, weed 0.707. The old detector was trained to find
onions and emits a point wherever it sees none. The disc is measured in model pixels
(1,216 wide), not millimetres.

Zero contacts in 64 targets still allows a true rate up to about 5% (95% bound, treating
targets as independent, which frames from one pass are not).

### Frame-edge fix, clean test

The fix was designed after one error in a fold 4 image. Fold 3's images are also fold 4's
validation images, and their totals were seen while debugging. Folds 0 to 2 (12 images)
had no part in it.

| Folds 0 to 2 | Off | On |
|---|---|---|
| Targets on a weed | 36 / 37 | 36 / 36 |
| Targets touching onion | 1 | 0 |
| Targets within 32 px of onion | 4 | 3 |
| Reachable weed zones hit | 34 / 38 | 34 / 38 |
| Clear grid points blocked | 9,047 / 91,498 (9.9%) | 16,192 / 91,498 (17.7%) |

It is now the default (`--no-edge-guard` turns it off). One contact removed is thin
evidence; the reason for it is that onions outside the frame cannot be ruled out.

Most unprotected onion is in lo05 and lo07 (65 of 81 points), which hold large weeds.

## Simulated rover pass (fold 4's four test images)

| Run | Edge fix | Vision delay | Fired | Weed | Onion | Cancelled |
|---|---|---|---|---|---|---|
| Normal | off | fixed 0.1 s | 43 | 42 | 1 | 0 |
| Normal | on | fixed 0.1 s | 43 | 43 | 0 | 0 |
| Normal, GPU | off | measured (about 104 ms) | 44 | 44 | 0 | 0 |
| Normal, GPU | on | measured (about 91 ms) | 42 | 42 | 0 | 0 |
| Camera lost 0.5 s, GPU | off | measured | 35 | 35 | 0 | 14 |
| Camera lost 0.5 s | on | fixed 0.1 s | 33 | 33 | 0 | 10 |
| Normal, CPU | off | measured (about 617 ms) | 0 | 0 | 0 | 0 |

The onion hit appears or not depending on when frames land, so a run without it is not
proof. Frames do not overlap and are joined at seams.

## Speed (Apple M5, no other project jobs running, on battery)

| | Full frame, median / 95th percentile | Half height, median |
|---|---|---|
| GPU | 138 / 144 ms | 85 ms |
| GPU with the unfamiliar-field check | 150 / 156 ms | 93 ms |
| CPU | 663 / 666 ms | 404 ms |

The stale-frame limit is 250 ms. The GPU meets it and the CPU does not: in simulation a
CPU-only rover stopped on every frame and fired nothing. The rover computer is untested.

## Unfamiliar-field check, version 2

It compares each frame's encoder features with the training frames. Version 1 was too
strict. Version 2 adds mildly changed copies of training and validation frames. Each fold
uses its own training and validation images only. A score above 1 stops the rover.

| Images (all five folds) | Held | Score range |
|---|---|---|
| Same field, held out, clean views | 0 / 120 | 0.52 to 0.76 |
| Same field, mild changes (light, color, blur, noise, JPEG, rotation) | 0 / 140 | 0.63 to 0.998 |
| Same field, strong blur (4 px) | 20 / 20 | 1.26 to 1.75 |
| Same field, very dark (x0.35) | 1 / 20 | 0.84 to 1.02 |
| Pilot photos | 75 / 75 | 1.29 to 3.98 |
| Other public photos | 100 / 100 | 1.54 to 3.75 |
| Other crop and weed datasets | 180 / 180 | 1.10 to 2.22 |
| Leek fields (fold 4 model only) | 594 / 594 | |

- The 71 outside photos are the same in every fold, so 355 holds are not 355 different
  photos. They were also seen with version 1. The mild test changes are the same kinds
  used to calibrate it, so other changes may still stop the rover.
- The margins are thin: 0.998 at the top of the mild changes and 1.10 at the bottom of
  the outside photos.
- Strong blur needs stopping: with the edge fix off, 13 of its 73 targets touched onion
  (12 of 72 with it on). All were stopped. The interim report, from fold 4 alone, called
  those stops unneeded. That was wrong.
- Very dark frames mostly pass. With the edge fix on, 2 of 59 targets touched onion
  before the check and 2 of 56 after. Their brightness is 43 to 47, above the
  controller's floor of 25.
- In a compressed test video, 16 same-field frames passed and 8 unfamiliar frames
  stopped.
- It stays opt-in: pass `--familiarity weights/crop_weed/lincoln_fold4/familiarity_v2.pt`.
- Passing means "similar texture", not "safe". It cannot catch errors in a familiar scene.

## Other fields

- Pilot photos, check off: 13 of 15 still produce targets, on onion rows, bulbs, and soil.
- Leek, three other sites, edge fix on: 18 of 1,339 targets on leek, 171 on drafted weed,
  994 on soil label, 156 ignored; 0.8% of leek points open. See [datasets.md](datasets.md).
  Labels there are weak.

## Onion plus leek model (experiment, not the default)

Trained on fold 4's 12 onion training images plus 432 Liposthey leek images. Checkpoint
(step 2,250 of 2,500) chosen on 4 onion images plus 52 Bordeaux leek images. Tested once
on 110 Lanxade images, a site never trained on. Edge fix on, familiarity check off.

| Lanxade | Onion only | Onion plus leek |
|---|---|---|
| Targets | 361 | 102 |
| On soil label | 296 (82%) | 1 (1%) |
| On drafted weed | 16 | 47 |
| On ignored pixels | 40 | 44 |
| On leek label | 9 | 10 |
| Drafted weed zones hit | 13 / 79 | 42 / 79 |
| Leek points left open | 761 / 24,256 (3.1%) | 540 / 24,256 (2.2%) |

Claude viewed close-ups knowing where the targets were. Of the 10 "on leek", six are clear
weeds inside leek boxes, two are leek, and two are too small to tell. Of 20 of the 44 on
ignored pixels (every second one, in file order), 15 are clear weeds, one looks like leek,
one is soil, and three are unclear. The label counts therefore overstate leek contact, but
at least two real leek contacts in 102 targets remain. "Soil" can hide unlabelled weeds.

| Fold 4 onion test (4 images) | Onion only | Onion plus leek |
|---|---|---|
| Targets on weed / touching onion | 14 of 14 / 0 | 14 of 14 / 0 |
| Weed zones hit | 14 / 15 | 14 / 15 |
| Onion points left open | 1 / 1,628 | 2 / 1,628 |
| Simulated firings, fixed 0.1 s: weed / onion | 43 / 0 | 44 / 0 |

**It is not the default, because its unfamiliar-field check is too weak.** The check used
the same recipe plus leek frames, and the limit rose to cover Bordeaux:

| Held by the check (fold 4) | Onion only, v2 | Onion plus leek |
|---|---|---|
| Clean and mild same-field onion | 0 / 52 | 0 / 52 |
| Lanxade leek (now expected to pass) | 110 / 110 | 0 / 110 |
| Pilot photos | 15 / 15 | 14 / 15 |
| Other public photos | 20 / 20 | 20 / 20 |
| Other crop and weed datasets | 36 / 36 | **8 / 36** |
| Strong blur and very dark | 4 / 8 | **0 / 8** |

With the check off it still produces 33, 56 and 119 targets on the three outside sets.
Lanxade's totals and 13 of its overlays had been seen before training.

## Limits

- 20 images from one 44-second pass of one field, with one camera and growth stage.
- Nothing drives hardware. Scale, speed, and tool offset are placeholders. Targets can be
  anywhere across a zone; a fixed tool needs `--lateral-reach-px`.
- All 20 images have now been seen. Further tuning needs new test images.
- Camera mode has not been run. 61 unit tests pass.
- Day 1 reference labels are still not confirmed by the project owner.

## Data and license

Lincoln Onions 2017: the Hugging Face copy lists CC BY-NC-SA 4.0 and the original Lincoln
page lists **CC BY-NC-SA 3.0**. Both are non-commercial, and weights and demo pages derive
from it. Cite Bosilj, Aptoula, Duckett, and Cielniak, "Transfer learning between crop types
for semantic segmentation of crops versus weeds in precision agriculture", Journal of Field
Robotics 37(1), 2020.

## Try it locally

`python -m scripts.serve` opens a local app at http://127.0.0.1:8090 that runs the onion
model on one image at a time, with the familiarity check and edge fix on. It needs the
weights, which are not in git. Full frames mostly took 206 to 215 ms through the server
and once 279 ms, slower than the benchmark above; the cause is not known.

## Repeat

```bash
python -m scripts.fetch_lincoln                       # needs pyarrow
for f in 0 1 2 3 4; do python -m scripts.train_crop_weed --fold $f --out runs/crop_weed/fold$f; done
python -m scripts.evaluate_crop_weed --no-edge-guard --out runs/eval_off
python -m scripts.evaluate_crop_weed --out runs/eval_on
```

Training is not bit-for-bit repeatable on a Mac GPU, so expect small differences. Result
files are in `results/`. Weights, demo pages, and images are not in git.

## Next

1. Record field images with the rover camera: [field-day checklist](../field_day.md).
2. Strengthen the unfamiliar-field check for the onion plus leek model, on new photos.
3. Make a smaller model if the rover computer has no GPU.
4. Raise the darkness floor, and test it on new images.

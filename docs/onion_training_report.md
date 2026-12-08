# Onion model: training report

25 November 2026, status at 19:40. The five-run batch is finished; the final model is training.

The [archived run records](prototype/results/onion/) contain training arguments,
split counts, and logged history for the cross-validation run, five experiments,
final model, all-footage model, and onion-safe model described below.

## Where it is being trained

Everything runs locally on this MacBook. No cloud service is used and no images are
uploaded. Public datasets were downloaded to this machine.

| Item | Value |
|---|---|
| Computer | Apple M5, 16 GB memory, macOS 26.6 |
| Processor used | The Mac's GPU (PyTorch "mps") |
| Software | Python 3.9.6, PyTorch 2.8.0, torchvision 0.23.0 |
| Project folder | `/Users/manasakm/Desktop/Weeding_robort` |
| Training code | `scripts/train_onion.py` |
| Prepared data | `datasets/onion/` (691 MB) |
| Models and logs | `runs/onion/` (not in git) |
| Five-run batch | `runs/onion/exp/`, started by `runs/onion/exp/run.sh` |

## What is being trained

A U-Net with a ResNet-18 encoder, 13.4 million parameters, pretrained on ImageNet. It
labels each pixel soil, onion, or weed. Training uses 384-pixel crops, batches of 8, and
the AdamW optimizer. Loss is cross-entropy plus Dice, with a partial loss for pixels known
only to be "not onion".

## Data

| Source | Images | Labels | License |
|---|---|---|---|
| FieldCrop-SWE yellow onion | 224 frames, 188 without the repeat export | Onion only, some missed | CC BY 4.0 |
| Lincoln Onions 2017 | 20 photos, one field | Onion, weed, soil | CC BY-NC-SA 3.0, non-commercial |

FieldCrop frames come from three recordings: `landscape_a` (80), `landscape_b` (34), and
one portrait recording exported twice (`portrait_a` 36, `portrait_b` 74).
Rejected: AgriSeg-5K (stock photos, no masks) and Welsh onion (masks mark rows and paths).
Of Lincoln's 20, 12 train, 4 validate, 4 test. All 20 were seen in earlier work.

## Finished runs

| Run | Trained on, plus 12 Lincoln | Steps | Time | Saved step | Folder |
|---|---|---|---|---|---|
| Run 1 | landscape_a | 2,000 | 21 min | 1,750 | `runs/onion/cross` |
| Run 2 | landscape_a, portrait_b | 2,500 | 28 min | 2,250 | `runs/onion/final` |

| Test | Measure | Old model | Run 1 | Run 2 |
|---|---|---|---|---|
| Portrait, 110 frames (36 repeat the rest) | Onion IoU | 0.115 | **0.383** | not scored |
| Portrait, 110 frames | Labelled onion found | 12.4% | **52.1%** | not scored |
| Portrait, 110 frames | Marked onion that is labelled | 60.9% | 59.1% | not scored |
| portrait_a, 36 frames | Onion IoU | 0.115 | 0.380 | 0.687, **invalid** |
| Lincoln, 4 photos | Onion IoU | **0.407** | 0.371 | 0.380 |
| Lincoln, 4 photos | Weed IoU | **0.649** | 0.595 | 0.588 |

IoU is overlap between predicted and labelled pixels: 1 is perfect, 0 is none.

- **Run 2's 0.687 must not be quoted.** It trained on near-copies of its 36 test frames,
  found afterwards by image matching. The code now refuses that split.
- Run 1 beat the old model on portrait footage but misses about half the labelled onion.
- Both retrained models are slightly worse than the old one on Lincoln.
- A 30-step trial scored 0.45 on the 110 portrait frames, above run 1, but 0.10 on
  Lincoln. It was not chosen, because choosing by test score would spoil the test.

## Five fair runs: finished 19:37

Each is tested on a camera view it never trained on. All ran 1,500 steps (15 to 20 minutes
each) and saved averaged weights, so no checkpoint was picked. The rule, fixed beforehand:
best mean onion IoU over both views wins, and draft weeds stay only if onion accuracy does
not drop.

| # | Trained on | Tested on | Change | Onion IoU | Onion found | Marked onion that is labelled | Labelled onion painted weed | Lincoln onion / weed IoU |
|---|---|---|---|---|---|---|---|---|
| – | Old model | portrait_b | – | 0.115 | 12.4% | 61.9% | 58.0% | 0.407 / 0.649 |
| 1 | landscape | portrait_b | none | 0.431 | 58.2% | 62.4% | 2.7% | 0.381 / 0.585 |
| 2 | landscape | portrait_b | wider zoom | 0.523 | 78.9% | 60.8% | 1.7% | 0.355 / 0.527 |
| 5 | landscape | portrait_b | wider zoom, draft weeds | **0.555** | 77.6% | 66.1% | **13.4%** | 0.380 / 0.613 |
| – | Old model | landscape | – | 0.152 | 16.0% | 76.1% | 77.9% | 0.407 / 0.649 |
| 3 | portrait_b | landscape | none | 0.424 | 47.3% | 80.1% | 1.5% | 0.344 / 0.552 |
| 4 | portrait_b | landscape | wider zoom | **0.558** | 72.5% | 70.7% | 1.9% | 0.328 / 0.573 |

portrait_b is 74 frames and landscape 114. Not the same test set as the 110 above. Each
setup was run once with one seed, so small differences may be chance.

Result of the rule: wider zoom wins (mean IoU 0.541 against 0.427), and draft weeds stay
(0.523 to 0.555). Draft weeds could only be tested on portrait_b, because the colour rule is
not safe on portrait training frames.

**"Labelled onion painted weed" was not part of the rule and was measured afterwards.** Runs 1
to 4 keep it low partly because they paint little weed at all: on portrait_b run 2 marks 6.7%
of the picture as weed and run 5 marks 61.1%. Run 5 therefore shows weeds far better but
paints 13.4% of labelled onion as weed. For a weeding tool that would be crop damage.

## Final model on all footage

Started about 19:40 with run 5's recipe on landscape_a, landscape_b and portrait_b (188
frames, draft weeds on the 114 landscape frames only) plus 12 Lincoln photos, into
`runs/onion/all_footage`. No FieldCrop footage is left to test it, so quote the scores above
for the recipe. Only the 4 Lincoln photos can be scored.

The first attempt stopped silently at step 1,250 and saved nothing. It was rerun on
27 November 2026 and finished all 1,500 steps in 13.5 minutes, saving
`runs/onion/all_footage/best.pt`.

| Lincoln, 4 photos | Old model | Final model |
|---|---|---|
| Onion IoU | **0.407** | 0.333 |
| Weed IoU | **0.649** | 0.588 |
| Marked onion that is labelled | **44.8%** | 36.3% |
| Labelled onion found | **81.9%** | 80.2% |

Lincoln is only 4 photos from one field, and it is not the footage this model is for.
The final model still needs a test on the project's own onion video.

## Video test with all detectors, 30 November 2026

Final model plus every detector (`scripts/onion_video.py`), outputs in `runs/onion_video/detectors_*`.

| Video | Trained on it? | Frames | GO | HOLD | STOP | Speed |
|---|---|---|---|---|---|---|
| lincoln_test (4 Lincoln test photos) | No | 411 | 411 | 0 | 0 | 281 ms |
| heldout_portrait_a | Yes, same recording as portrait_b | 36 | 15 | 19 too dense | 2 foot | 995 ms |
| heldout_portrait_b | Yes | 74 | 37 | 30 too dense | 7 foot | 1077 ms |

- All 9 STOPs checked by eye: each is a real foot in view. The segmenter paints the foot as
  onion, so the safety detector is needed.
- Lincoln weed targets against hand labels (re-run at full precision, 937 targets): 68% on
  labelled weed, 32% on unlabelled ground, **0 on labelled onion**, 14 within 32 px of onion.
- No frame was unfamiliar (max 0.63 on Lincoln), and the light and blur checks never fired.
  Neither has been shown to fire on real bad footage yet.
- Every HOLD on portrait footage is "vegetation too dense": the model paints grass as weed.
- Still no test on the project's own field video.

## Web onion videos, 30 November 2026

Five downloaded clips (sources in `datasets/video/web/SOURCES.md`), every 3rd frame,
outputs in `runs/onion_video/web_*`. All are side or close-up views, unlike a rover camera.

| Clip | Frames | GO | HOLD | STOP | Main reason |
|---|---|---|---|---|---|
| vz_onion_bed_field (looks computer-generated) | 238 | 0 | 238 | 0 | unfamiliar scene |
| vz_onion_field_woman | 164 | 0 | 104 | 60 | hand in view, unfamiliar |
| vz_onion_garden (close-up, out of focus) | 167 | 0 | 167 | 0 | blurred |
| vz_onion_shoots_watering | 282 | **2** | 277 | 3 | unfamiliar scene |
| usda_onion_flowers | 328 | 0 | 328 | 0 | deep shadow, too dense |

- **Failure: both GO frames put 4 weed targets on onion leaves.** Unfamiliarity was 0.997
  and 0.999, just under the limit of 1. A rover would have cut onions.
- On all side views the model paints about half of the onion leaves as weed.
- The unfamiliar-scene check missed two clearly different clips (garden 0.97, flowers 0.99);
  the blur and shadow checks caught them instead.
- Safety: hands found correctly (some labelled "bird"); 2 "bird" frames in the watering clip
  are false alarms on leaves.

## Fix: onion painted as weed, 30 November 2026

**Cause.** The final model learned from "draft weed" labels: a colour rule called any green
that was not labelled onion a weed. FieldCrop's onion labels miss some leaves, so those
leaves were taught as weed (the leave-one-out runs already showed 13.4% of labelled onion
painted weed with draft weeds, 1.7% without).

**Change 1, new model `runs/onion/onion_safe`.** Same recipe and footage, but draft-weed
pixels are "not onion" (soil or weed, unknown) instead of weed. 1,500 steps, 20 min.

| Share of plant pixels painted weed (onion-only web clips, every 15th frame) | Old | New |
|---|---|---|
| vz_onion_shoots_watering | 43% | 10% |
| vz_onion_field_woman | 60% | 3% |
| vz_onion_garden | 22% | 4% |
| vz_onion_bed_field (computer-generated look) | 28% | 15% |
| Lincoln test photos: onion IoU / weed IoU | 0.333 / 0.588 | 0.330 / 0.532 |

**But the new model alone fired more wrong targets:** 70 GO frames, 212 targets on onion
clumps, in the watering clip (old model: 2 frames). Its unfamiliar scores there were
0.95–1.00, just under the limit.

**Change 2, "borderline scene" hold.** The limit is 1.15 × the worst validation score, so
scores between 1/1.15 (0.87) and 1 are stranger than every validation view, including the
light- and blur-changed copies. Those frames now HOLD. Known footage scores 0.61 (Lincoln)
and 0.76 (portrait). This threshold was chosen after seeing the watering clip.

Tried and rejected: firing only on weed patches with a thick core. Onion clumps painted
weed had cores as thick as real weeds (median 18 px against 16 px).

| Clip (website video lab) | Model | GO | HOLD | STOP |
|---|---|---|---|---|
| lincoln_test (real weeds, held out) | new | 137 | 0 | 0 |
| onion_shoots_watering | new | 0 | 279 (70 borderline) | 3 |
| onion_shoots_watering | old | 0 | 279 | 3 |
| pixabay_onion_field | new | 0 | 395 (38 borderline) | 0 |
| real_onion_field_harvest (people) | new | 0 | 0 | 262 |
| fieldcrop portrait_b (trained on) | new | 67 | 0 | 7 feet |

portrait_b: 272 targets, none on or within 32 px of labelled onion (footage was trained on).
Lincoln targets with the new model: 329 on weed, 199 on unlabelled ground, 1 on onion.
Still open: blurred background onions are painted weed in side views; no top-down footage of
the project's own field yet. Weed accuracy dropped slightly (fewer weed labels).

## Limits

- One farm and one early field. No footage from the project's own field.
- Weed accuracy can only be scored on 4 Lincoln photos. Draft weed labels come from a
  colour rule that covers about 1.2 to 1.5% of labelled onion pixels, and are for training only.
- Missed onion labels make "marked onion that is labelled" look worse than it is.
- The zoom idea came partly from seeing run 1's portrait score, so the landscape test is
  the more independent one.
- The unfamiliar-scene check has not been rebuilt for the new models.
- Nothing has run on the rover. These models must not control a tool.

## Follow or stop it

```bash
tail -f runs/onion/all_footage.log   # watch progress, Ctrl+C to stop watching
```

A run cut off part-way starts again from its beginning.

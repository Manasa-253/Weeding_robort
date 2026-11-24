# Interim report (superseded): fold 4 only

24 November 2026. **Interim: one of five folds (fold 4) is scored.** Folds 0 to 3
were still training when this was written.

## Verdict

The software prototype runs end to end in simulation and does well on unseen frames
from the field pass it was trained on. **It is not safe for real extraction.** On
photos from other places it targets onions with high confidence. An unfamiliar-field
check stops all of those photos, but it is too strict: it also stops same-field frames
after mild light, blur, or compression changes.

## Held-out frames from the same field pass (4 images, fold 4)

| Measure | New segmenter | Old onion-body detector |
|---|---|---|
| Targets emitted | 15 | 16 |
| Targets on a weed | 15 / 15 | 0 / 16 |
| Targets with the 8 px tool disc touching onion | 0 / 15 | 1 / 16 |
| Targets within 32 px of onion | 0 / 15 | 5 / 16 |
| Zones with a reachable weed that were hit | 15 / 15 | 0 / 15 |
| Onion grid points left unprotected | 1 / 1,628 | 1,628 / 1,628 |
| Clear grid points blocked | 2,739 / 29,330 (9.3%) | 0 / 29,330 (protects nothing) |

Pixel IoU: soil 0.949, onion 0.407, weed 0.649. Onion leaves are only a few pixels
wide, so small boundary differences cost a lot of IoU.

The old detector was not trained to choose weeds; it emits a point wherever it sees
no crop. Zero onion contacts in 15 targets still allows a true rate up to about 18%
(95% bound, treating targets as independent).

## Simulated rover pass (same 4 images)

| | Normal | Camera lost for 0.5 s at t = 5 s |
|---|---|---|
| Fired | 43 | 34 |
| Hit a weed | 42 | 33 |
| **Hit an onion** | **1** | **1** |
| Queued events cancelled | 0 | 9 |

Vision latency was **fixed at 0.1 s**, not measured. The frames do not overlap, so
they are joined at seams. Demo: `demo_simulated_pass.mp4`.

The onion hit (`overlays/simulated_onion_hit.png`) is in lo12, 10 px from the left
edge. A leaf cut off by the frame was classified as weed at 0.82. The guard treats
everything outside the frame as clear, which is wrong. The fix is to refuse targets
within the guard distance of the frame edges. It is implemented as
`--edge-guard` but **off by default** until the five-fold scoring, which uses
settings fixed in advance, has run. 

### Frame-edge fix on fold 4 (not a clean test)

| Measure | Off | On |
|---|---|---|
| Simulated firings: weed / onion | 42 / 1 | 43 / 0 |
| Camera-loss run: weed / onion / cancelled | 33 / 1 / 9 | 33 / 0 / 10 |
| Held-out targets on a weed | 15 / 15 | 14 / 14 |
| Held-out targets within 32 px of onion | 0 / 15 | 0 / 14 |
| Zones with a reachable weed that were hit | 15 / 15 | 14 / 15 |
| Onion grid points left unprotected | 1 / 1,628 | 1 / 1,628 |
| Clear grid points blocked | 2,739 / 29,330 (9.3%) | 5,403 / 29,330 (18.4%) |

The fix was designed after seeing the onion hit in these same four images, so
removing that hit was expected and proves little. The cost is clear: one weed zone
lost and about twice as much clear ground blocked. Folds 0 to 3 (16 images) are the
fair test of the fix and are not scored yet.

## Other places: the 15 pilot photos

No pixel labels exist, so this was judged by eye from the overlays.

- 13 of 15 photos produced targets, 48 in total. The other two (p02, p14) were held
  by the dense-vegetation check.
- p01: all four targets are in the onion rows, at 0.94.
- p03 and p10: targets land on onion bulbs, at 0.92 and 0.86.
- p13: two targets are on bare soil, at 0.91 and 0.92.

Confidence does not flag these failures, so raising the threshold will not fix them.
The model saw one field, one camera, and one growth stage. These photos differ in
angle, scale, plant age, and soil.

## Unfamiliar-field check (fold 4, opt-in with `--familiarity`)

It compares encoder features of each frame with the training frames and drops every
target when the frame looks different. The limit is 1.15 times the highest score on
fold 4's validation views. No unfamiliar photo was used to set it, and it was not
changed after the results below. A score above 1 holds.

| Images | Held | Targets before / after | Score range |
|---|---|---|---|
| Same field, held out (24 views of 4 images) | 0 / 24 | 77 / 77 | 0.81 to 0.99 |
| Pilot photos | 15 / 15 | 48 / 0 | 2.61 to 5.97 |
| 20 other public photos, not used before | 20 / 20 | 28 / 0 | 2.69 to 6.24 |
| 36 images from six other crop/weed datasets | 36 / 36 | 121 / 0 | 2.10 to 3.51 |

**It is too strict to use as it stands.** Each change below was applied to the four
held-out images:

| Change | Held | Score range | Targets on weed before hold | Within 32 px of onion |
|---|---|---|---|---|
| none | 0 / 4 | 0.87 to 0.93 | 15 / 15 | 0 |
| rotate 180 degrees | 4 / 4 | 1.07 to 1.13 | 15 / 15 | 0 |
| zoom 1.5x | 4 / 4 | 1.13 to 1.18 | 14 / 14 | 1 |
| warm color cast | 4 / 4 | 1.21 to 1.27 | 14 / 14 | 0 |
| darker x0.6 | 4 / 4 | 1.27 to 1.33 | 13 / 13 | 0 |
| darker x0.35 | 4 / 4 | 1.77 to 1.79 | 12 / 12 | 1 |
| brighter x1.4 | 4 / 4 | 1.27 to 1.40 | 14 / 14 | 0 |
| noise (sd 15) | 4 / 4 | 1.31 to 1.35 | 12 / 12 | 0 |
| blur 1.5 px | 4 / 4 | 1.40 to 1.45 | 15 / 15 | 0 |
| JPEG quality 40 | 4 / 4 | 1.61 to 1.68 | 14 / 14 | 1 |
| blur 4 px | 4 / 4 | 3.12 to 3.16 | 14 / 14 | 2 |

Across the ten changes, all 137 targets were on weeds before the hold and none
touched onion, so these holds were not needed. The check also held all 24 frames of
a short test video, 16 of them same-field frames that had been resized and
compressed. A real camera would probably be held all the time.

The limit came from four clean validation images, which is too narrow. The next
version should set it from validation frames with realistic light, blur, and
compression changes, then be tested on the 16 images of folds 0 to 3. The closest
unfamiliar image scored 2.10, so there is room for mild changes, but strong blur
(3.1) overlaps with unfamiliar fields and should stay held.

With the check on, the simulated pass fired 43 times: 42 weeds and the same 1 onion.
That onion is in a familiar scene, so this check cannot catch it.

Not tested: another onion field filmed from above with a similar camera. Passing the
check means "similar texture", not "safe".

## Speed: not yet known

Measured while another fold was training, so these are pessimistic: 483 ms median
for a full frame and about 215 ms for the half-height simulation window, on the
Apple M5 GPU. Either can break the 0.25 s stale-frame limit, in which case the
controller cancels firings. An idle-machine measurement is queued. The rover
computer is untested.

## Limits

- Training data is 20 images from one 44-second pass of one field. Fold 4 trains on
  12, selects its checkpoint on 4, and is tested on 4. Frames do not overlap, but
  they share field, light, and camera.
- A partly trained fold 4 checkpoint was run on fold 4's validation images (also
  fold 3's test images) to debug the code. No setting was changed as a result.
- Nothing drives hardware. `mm_per_px`, speed, and tool offset are placeholders.
- Targets can be anywhere across a zone. A fixed tool needs `--lateral-reach-px`.
- The 39 unit tests cover targeting, the controller, and the familiarity check, not
  the evaluator or runner. The runner's simulation, image, and video modes have been
  run by hand. Camera mode has not.
- Day 1 reference labels are still not confirmed by the project owner.

## Data and license

Lincoln "Onions 2017", via Project-AgML/onion_weed_segmentation on Hugging Face,
listed there as CC BY-NC-SA 4.0. The original Lincoln page says **CC BY-NC-SA 3.0**.
Both are non-commercial. See [datasets.md](datasets.md) for other sources. Cite Bosilj, Aptoula, Duckett,
and Cielniak, "Transfer learning between crop types for semantic segmentation of
crops versus weeds in precision agriculture", Journal of Field Robotics 37(1), 2020.
The demo video and weights derive from it. Get permission or replace the data before
any commercial use. The pilot overlays here adapt photos credited in
`../baseline_day1/image_sources.csv`: p01 CC BY 2.5, p03 CC BY-SA 4.0, p10 CC BY-SA 3.0.

## Next

1. Let folds 0 to 3 finish and replace the fold 4 numbers with all 20 images.
2. Measure speed on an idle machine; shrink the model if it misses 0.25 s.
3. Score the frame-edge rule separately, then make it the default.
4. Recalibrate the unfamiliar-field check, which is too strict, and test it on folds 0 to 3.
5. Capture and label frames from the real rover camera. This is the only step that
   can show field performance.

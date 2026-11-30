# Onion data and onion video

25 November 2026. Onion only. Research use is assumed: the Lincoln images, and any model
trained on them, are non-commercial.

## 1. Download from Roboflow (needs your free account)

Roboflow refuses automated access, so nobody has checked what these contain. Open each
page, look at the pictures, and take it only if it shows **onion plants growing in soil**.
Skip harvested bulbs, kitchens, and diseased-leaf close-ups.

| Page | Known from search results |
|---|---|
| https://universe.roboflow.com/vandana-tlkdg/onion-hzkgz | Instance segmentation, 803 source images |
| https://universe.roboflow.com/weedaiyolo/adventices-oignons | "Onion weeds" |
| https://universe.roboflow.com/lg519-ic-ac-uk/onion-potatoes-parnish-weeds | Onion, potato, weeds |

Prefer top-down views, and sets that label weeds as well as onions. Choose Download
Dataset, format **YOLOv8**, zip. Pick a version without augmentation if there is one. Note
the license. Put the zips in `datasets/raw`.

## 2. Check, import, train

```bash
source .venv/bin/activate
python -m scripts.onion_data inspect
python -m scripts.onion_data import --zip datasets/raw/NAME.zip
python -m scripts.train_onion --out runs/onion/v1
```

If a class name is unclear, the import stops and asks, for example `--map crop=onion`.
Use `--map potato=ignore` for other crops. Look at `datasets/onion/NAME/overlays` before
training: green is onion, red is weed, yellow is ignored.

## 3. Run a video

```bash
python -m scripts.onion_video --source datasets/video/field.mp4 --show
python -m scripts.onion_video --source 0 --show          # camera, q to quit
python -m scripts.onion_video --source datasets/video/field.mp4 --model runs/onion/v1/best.pt
```

Files are saved in `runs/onion_video/NAME` as `onion.mp4` and `frames.csv`. The counts are
regions, not plants: one onion can be several regions. Film straight down, as the Lincoln
camera did. A newly trained model has no unfamiliar-scene check until one is built for it.

## Measured, current 20-image model (Apple M5 GPU)

| | Full | `--fast` |
|---|---|---|
| Frame time on the test video, median | 99.5 ms with the unfamiliar check | 30.8 ms, no check |
| IoU onion / weed, four held-out images | 0.407 / 0.649 | 0.389 / 0.584 |

Half precision cut model time from 120 to 74 ms with the same IoU. Onion IoU is low mainly
because thin leaves are drawn too thick. The test video scrolls over those four photos, so
it shows that the pipeline runs on an onion field like the training one, nothing more.

On a clip made from two photos of other onion fields, the model marked much of the onion
as weed, and the check flagged 40 of 40 frames. That is why new data is needed.

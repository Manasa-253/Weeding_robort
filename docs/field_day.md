# Field day checklist

Goal: 30 to 50 sharp images from the rover camera, in at least three separate rows.
One row is for training, one for validation, and one is never seen until the final test.

## Bring

- The rover camera on its real mount, laptop, charger or power bank, spare storage
- Tape measure, and paper with the row name written on it
- A charged phone as backup

## Before the first image

1. Measure the camera height to the soil and the distance from camera to tool.
2. Point the camera straight down. Keep height and angle the same all day.
3. Lock focus and exposure if the camera allows it.
4. In the project folder:

```bash
source .venv/bin/activate
python -m scripts.field_kit new --row row1 --crop onion --camera-height-cm 60 --condition sun
python -m scripts.field_kit capture --session datasets/field/DATE_row1
```

Press SPACE to save. Red text means the picture is blurred or badly lit. Use
`--source 1` if the wrong camera opens, and `--interval 2` to save automatically.

For a phone or SD card, copy instead (HEIC photos must be exported first):

```bash
python -m scripts.field_kit import --session datasets/field/DATE_row1 --source /path/to/photos
```

For a video, use one session per recording. This saves the sharpest frame every 2 seconds.
Raise `--every` if neighbouring frames show the same plants:

```bash
python -m scripts.field_kit video --session datasets/field/DATE_row1 --source /path/to/run1.mp4
```

## In each row, include

- [ ] small onions and large onions
- [ ] weeds away from onions
- [ ] weeds touching or under onion leaves
- [ ] bare soil and stones, with no plants
- [ ] sun, and shade or your own shadow
- [ ] dry onion leaves or residue

Move at least one full image between shots so pictures do not overlap. Photograph the
row name once at the start with the phone, not into the session folder.

## Before leaving

```bash
python -m scripts.field_kit check
```

Fix everything marked FIX while you are still there. Then copy `datasets/field` to a
second device. The folder is ignored by git, so git is not a backup.

## Write down

| Item | Value |
|---|---|
| Rover computer model | |
| Camera model and resolution | |
| Camera height (cm) | |
| Camera to tool distance (mm) | |
| Driving speed (mm/s) | |
| Can each tool move sideways, and how far (mm) | |
| Plants you could not identify (image name) | |

Do not connect a real extraction tool on this day.

## Label, split and score afterwards

```bash
python -m scripts.field_label label --session datasets/field/DATE_row1
python -m scripts.field_label status
python -m scripts.field_label split --train DATE_row1 --val DATE_row2 --test DATE_row3
python -m scripts.field_label build
python -m scripts.field_label evaluate --model weights/crop_weed/lincoln_fold4/best.pt --split val
```

Areas the computer sees as green start blue, meaning undecided. **It misses most thin, dark onion
leaves**, and whatever you leave unpainted counts as soil. Zoom in (+) and paint every plant onion
(1) or weed (2), not only the blue parts. Use unsure (4) only when you really cannot tell. `python -m scripts.field_label --help` lists the keys.

- Label every plant in the test row. Unsure plants are not scored, which flatters the result.
  Plants left as soil count as model mistakes, which makes it look worse.
- A split is final, and one row cannot be in two splits. Never look at the test score while
  choosing a model or a setting.
- `build` stops if near-identical pictures are in two splits. It cannot recognise the same plants
  filmed twice from another angle, so give those recordings the same row name.
- Read `targets_touching_onion` first. A better weed IoU does not make up for a hit onion.

Score the current model on the validation row first. Then train and compare on the same row:

```bash
python -m scripts.train_onion --only all_footage_onionsafe field --out runs/onion/field_v1
python -m scripts.field_label evaluate --model runs/onion/field_v1/best.pt --split val
```

`train_onion` also prints test scores when it finishes. Ignore them until the model is final. A
new model has no unfamiliar-scene check until one is built for it. Lincoln images are used in
training by default, so the result is for non-commercial use; `--no-lincoln` leaves them out.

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

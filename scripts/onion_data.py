"""Turn Roboflow YOLO exports (zips) into onion / weed / soil masks for training.

Put the zips in datasets/raw (export as "YOLOv8", detection or segmentation), then:
  python -m scripts.onion_data inspect
  python -m scripts.onion_data import --zip datasets/raw/NAME.zip

Mask values: 0 soil, 1 onion, 2 weed, 255 ignore. Any green plant nobody annotated is
ignored, never called soil. Box labels are only used to say what the green inside is.
Look at the overlays before training: labels made from boxes are weak.

The export's own train/valid/test split is discarded. Roboflow puts augmented copies and
neighbouring video frames in different splits, which inflates scores. Copies, near
duplicates, and runs of frames are kept together here.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
import shutil
import stat
import zipfile
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
import yaml

from scripts.prepare_leek import IGNORE, vegetation

RAW, OUT = Path("datasets/raw"), Path("datasets/onion")
IMAGES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ONION, WEED = 1, 2
COLORS = {ONION: (0, 220, 0), WEED: (0, 0, 255), IGNORE: (0, 255, 255)}
MAX_BYTES, MAX_FILES, MAX_WIDTH = 8 << 30, 60_000, 1600
RUN_LENGTH = 20  # consecutive numbered frames kept in one split
NEAR_BITS = 4  # 64-bit difference-hash distance that counts as the same picture


def extract(path: Path, dest: Path) -> Path:
    """Unpack only images, label text, and YAML, refusing unsafe archive members."""

    if dest.exists():
        return dest
    partial = dest.with_name(dest.name + ".partial")
    shutil.rmtree(partial, ignore_errors=True)
    with zipfile.ZipFile(path) as archive:
        members = [m for m in archive.infolist() if not m.is_dir()]
        if len(members) > MAX_FILES or sum(m.file_size for m in members) > MAX_BYTES:
            raise SystemExit(f"{path.name}: archive is too large")
        for member in members:
            name = PurePosixPath(member.filename.replace("\\", "/"))
            if name.is_absolute() or ".." in name.parts or stat.S_ISLNK(member.external_attr >> 16):
                raise SystemExit(f"{path.name}: unsafe path {member.filename!r}")
            if name.suffix.lower() in IMAGES | {".txt", ".yaml", ".yml"}:
                target = partial.joinpath(*name.parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(archive.read(member))
    if not partial.exists():
        raise SystemExit(f"{path.name}: no images or labels inside")
    partial.rename(dest)
    return dest


def class_names(root: Path) -> list[str]:
    found = sorted(root.rglob("data.y*ml"))
    if not found:
        raise SystemExit(f"{root.name}: no data.yaml. Export from Roboflow as 'YOLOv8'.")
    names = yaml.safe_load(found[0].read_text()).get("names", [])
    return [str(names[k]) for k in sorted(names)] if isinstance(names, dict) else list(map(str, names))


def pairs(root: Path) -> list[tuple[Path, Path]]:
    """Images that have a label file; an empty file means 'verified, no plants'."""

    out = []
    for image in sorted(p for p in root.rglob("*") if p.suffix.lower() in IMAGES):
        if image.parent.name == "images":
            label = image.parent.parent / "labels" / f"{image.stem}.txt"
            if label.exists():
                out.append((image, label))
    return out


def read_labels(path: Path, class_count: int) -> list[tuple[int, np.ndarray]]:
    """Return (class, normalised points); boxes have 2 points, polygons 3 or more."""

    out = []
    for line in path.read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        cls, values = int(float(parts[0])), np.array(parts[1:], float)
        if not 0 <= cls < class_count or not np.isfinite(values).all():
            raise ValueError(f"bad label line in {path.name}: {line[:60]}")
        if len(values) == 4:
            x, y, w, h = values
            points = np.array([[x - w / 2, y - h / 2], [x + w / 2, y + h / 2]])
        elif len(values) >= 6 and len(values) % 2 == 0:
            points = values.reshape(-1, 2)
        else:
            raise ValueError(f"bad label line in {path.name}: {line[:60]}")
        out.append((cls, np.clip(points, 0, 1)))
    return out


def guess_role(name: str) -> str | None:
    """A class role from its name, or None when the owner has to say."""

    name = name.lower()
    if re.search(r"weed|adventice|mauvaise", name):
        return "weed"
    if re.search(r"onion|oignon|allium|cebolla|zwiebel", name):
        return "onion"
    return None


def roles_for(names: list[str], overrides: list[str]) -> dict[int, str]:
    given = dict(item.split("=", 1) for item in overrides)
    unknown = set(given) - set(names)
    if unknown or set(given.values()) - {"onion", "weed", "ignore"}:
        raise SystemExit(f"--map needs CLASS=onion|weed|ignore; classes are {names}")
    roles = {i: given.get(n) or guess_role(n) for i, n in enumerate(names)}
    missing = [names[i] for i, role in roles.items() if role is None]
    if missing:
        raise SystemExit(f"Say what these classes are with --map CLASS=onion|weed|ignore: {missing}")
    return roles


def make_mask(frame: np.ndarray, labels, roles: dict[int, str]) -> np.ndarray:
    height, width = frame.shape[:2]
    green, _ = vegetation(frame)
    green = green > 0
    covered = {r: np.zeros((height, width), np.uint8) for r in ("onion", "weed", "ignore")}
    unsure = np.zeros((height, width), bool)
    for cls, points in labels:
        role = roles[cls]
        pixels = np.round(points * [width, height]).astype(np.int32)
        area = np.zeros((height, width), np.uint8)
        if len(points) == 2:
            (x0, y0), (x1, y1) = pixels
            area[y0:y1, x0:x1] = 1
            inside = (area > 0) & green
            if inside.sum() < 0.03 * max(1, area.sum()):
                unsure |= area > 0  # nothing green: a bulb, dry leaf, or bad box
                continue
            area = inside.astype(np.uint8)
        else:
            cv2.fillPoly(area, [pixels], 1)
        covered[role] |= area
    onion, weed, skip = (covered[r] > 0 for r in ("onion", "weed", "ignore"))
    mask = np.zeros((height, width), np.uint8)
    mask[green] = IGNORE
    mask[onion], mask[weed] = ONION, WEED
    mask[(onion & weed) | skip | unsure] = IGNORE
    # Label edges are uncertain by a pixel; soil next to a plant is not scored.
    edge = cv2.dilate(((mask == ONION) | (mask == WEED)).astype(np.uint8), np.ones((3, 3), np.uint8))
    mask[(edge > 0) & (mask == 0)] = IGNORE
    return mask


def difference_hash(frame: np.ndarray) -> int:
    grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(grey, (9, 8), interpolation=cv2.INTER_AREA)
    return int("".join("1" if b else "0" for b in (small[:, 1:] > small[:, :-1]).ravel()), 2)


def source_name(path: Path) -> str:
    """The picture's name before Roboflow appended its own suffix."""

    return re.sub(r"(_(jpe?g|png|bmp|webp))?\.rf\..*$", "", path.stem, flags=re.I)


def group_frames(names: list[str], hashes: list[int]) -> list[int]:
    """Group ids that keep copies, near duplicates, and frame runs together."""

    parent = list(range(len(names)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    runs: dict[tuple, int] = {}
    for i, name in enumerate(names):
        match = re.match(r"(.*?)(\d{1,7})$", name)
        key = (match[1], int(match[2]) // RUN_LENGTH) if match else (name, -1)
        for k in {(name, "copy"), key}:
            parent[find(i)] = find(runs.setdefault(k, i))
    for i in range(len(names)):
        for j in range(i):
            if bin(hashes[i] ^ hashes[j]).count("1") <= NEAR_BITS:
                parent[find(i)] = find(j)
    return [find(i) for i in range(len(names))]


def assign_splits(groups: list[int], names: list[str]) -> list[str]:
    """Fill test, then val, with whole groups up to about 15 percent of images each."""

    members: dict[int, list[int]] = {}
    for i, g in enumerate(groups):
        members.setdefault(g, []).append(i)
    key = lambda g: hashlib.sha256(min(names[i] for i in members[g]).encode()).hexdigest()
    quota, out = 0.15 * len(groups), ["train"] * len(groups)
    used = {"test": 0, "val": 0}
    for g in sorted(members, key=key):
        for split in ("test", "val"):
            if used[split] < quota and len(members[g]) <= 2 * quota:
                used[split] += len(members[g])
                for i in members[g]:
                    out[i] = split
                break
    return out


def unpack(path: Path) -> Path:
    return extract(path, RAW / "extracted" / path.stem)


def inspect(args) -> int:
    zips = [args.zip] if args.zip else sorted(RAW.glob("*.zip"))
    if not zips:
        print(f"No zips in {RAW}. See docs/onion_dataset.md for what to download.")
        return 1
    for path in zips:
        root = unpack(path)
        names, items = class_names(root), pairs(root)
        boxes, polygons, sizes = [0] * len(names), [0] * len(names), {}
        sheet = []
        for k, (image, label) in enumerate(items):
            for cls, points in read_labels(label, len(names)):
                (boxes if len(points) == 2 else polygons)[cls] += 1
            if k % max(1, len(items) // 24) == 0 and len(sheet) < 24:
                frame = cv2.imread(str(image))
                if frame is not None:
                    sizes[frame.shape[:2]] = sizes.get(frame.shape[:2], 0) + 1
                    sheet.append(draw_labels(frame, read_labels(label, len(names)), names))
        unique = len({source_name(i) for i, _ in items})
        print(f"\n{path.name}: {len(items)} labelled images, {unique} distinct source names")
        print(f"  sample sizes (h, w): {sizes}")
        for i, name in enumerate(names):
            print(f"  class {name!r}: {boxes[i]} boxes, {polygons[i]} polygons, role {guess_role(name) or 'UNKNOWN, use --map'}")
        if sheet:
            target = RAW / f"{path.stem}_sample.jpg"
            cv2.imwrite(str(target), contact_sheet(sheet))
            print(f"  look at {target}")
    return 0


def draw_labels(frame, labels, names):
    out, (height, width) = frame.copy(), frame.shape[:2]
    for cls, points in labels:
        p = np.round(points * [width, height]).astype(int)
        color = {"onion": COLORS[ONION], "weed": COLORS[WEED]}.get(guess_role(names[cls]), (255, 0, 255))
        if len(p) == 2:
            cv2.rectangle(out, p[0].tolist(), p[1].tolist(), color, 2)
        else:
            cv2.polylines(out, [p.astype(np.int32)], True, color, 2)
    return out


def contact_sheet(frames, columns=6, cell=320):
    tiles = []
    for f in frames:
        s = cell / max(f.shape[:2])
        small = cv2.resize(f, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        tile = np.zeros((cell, cell, 3), np.uint8)
        tile[: min(cell, small.shape[0]), : min(cell, small.shape[1])] = small[:cell, :cell]
        tiles.append(tile)
    tiles += [np.zeros((cell, cell, 3), np.uint8)] * (-len(tiles) % columns)
    return np.vstack([np.hstack(tiles[i : i + columns]) for i in range(0, len(tiles), columns)])


def import_zip(args) -> int:
    root = unpack(args.zip)
    names = class_names(root)
    roles = roles_for(names, args.map)
    if "onion" not in roles.values():
        raise SystemExit(f"{args.zip.name}: no onion class in {names}")
    out = OUT / args.zip.stem
    if out.exists():
        raise SystemExit(f"Refusing to overwrite {out}; remove it first")
    kept, hashes, rejected = [], [], 0
    for image, label in pairs(root):
        frame = cv2.imread(str(image))
        try:
            labels = read_labels(label, len(names))
        except ValueError as error:
            print(f"skipped: {error}")
            frame = None
        if frame is None:
            rejected += 1
            continue
        kept.append((image, labels))
        hashes.append(difference_hash(frame))
    if not kept:
        raise SystemExit("no usable images")
    stems = [source_name(i) for i, _ in kept]
    splits = assign_splits(group_frames(stems, hashes), stems)
    (out / "images").mkdir(parents=True)
    (out / "masks").mkdir()
    (out / "overlays").mkdir()
    rows = []
    for k, ((image, labels), split) in enumerate(zip(kept, splits)):
        frame = cv2.imread(str(image))
        if frame.shape[1] > MAX_WIDTH:
            scale = MAX_WIDTH / frame.shape[1]
            frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        mask, name = make_mask(frame, labels, roles), f"{k:05d}"
        cv2.imwrite(str(out / "images" / f"{name}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(str(out / "masks" / f"{name}.png"), mask)
        if k % max(1, len(kept) // 60) == 0:
            view = frame.copy()
            for value, color in COLORS.items():
                view[mask == value] = (0.4 * view[mask == value] + 0.6 * np.array(color)).astype(np.uint8)
            cv2.imwrite(str(out / "overlays" / f"{name}.jpg"), np.hstack([frame, view]))
        rows.append({"id": name, "split": split, "source": stems[k], "onion_px": int((mask == ONION).sum()),
                     "weed_px": int((mask == WEED).sum()), "ignore": round(float((mask == IGNORE).mean()), 4)})
    with (out / "manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    counts = {s: splits.count(s) for s in ("train", "val", "test")}
    print(f"{out}: {counts}, {rejected} skipped, roles {({names[i]: r for i, r in roles.items()})}")
    print(f"Images with onion: {sum(r['onion_px'] > 0 for r in rows)}, with weed: {sum(r['weed_px'] > 0 for r in rows)}")
    if not counts["val"] or not counts["test"]:
        print("WARNING: too few independent groups for a test split; scores would mean little")
    print(f"Now look at {out / 'overlays'} (green onion, red weed, yellow ignored)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    look = commands.add_parser("inspect", help="Report classes, counts, and sample pictures.")
    look.add_argument("--zip", type=Path)
    load = commands.add_parser("import", help="Write masks and an independent split.")
    load.add_argument("--zip", type=Path, required=True)
    load.add_argument("--map", action="append", default=[], metavar="CLASS=ROLE")
    args = parser.parse_args()
    return inspect(args) if args.command == "inspect" else import_zip(args)


if __name__ == "__main__":
    raise SystemExit(main())

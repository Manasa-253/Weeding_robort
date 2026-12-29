"""Plan, capture, import, and check field images, one folder per crop row.

  python -m scripts.field_kit new --row row1 --crop onion --camera-height-cm 60
  python -m scripts.field_kit capture --session datasets/field/2026-11-25_row1
  python -m scripts.field_kit import --session datasets/field/2026-11-25_row1 --source /Volumes/SD
  python -m scripts.field_kit video --session datasets/field/2026-11-25_row1 --source run1.mp4
  python -m scripts.field_kit check

Rows stay in separate folders so a whole row can be held back for testing.
Originals are never modified or deleted.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import time
from datetime import date, datetime
from pathlib import Path

import cv2
import numpy as np

from ai_validation.vision_quality import measure_frame_quality

ROOT = Path("datasets/field")
READABLE = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
UNREADABLE = {".heic", ".heif", ".dng", ".raw"}
CONDITIONS = ("sun", "shade", "mixed", "overcast")
ROW_NAME = re.compile(r"^[a-z0-9][a-z0-9-]*$")
CHECK_WIDTH = 1216
MIN_SHARPNESS = 40.0
RELATIVE_SHARPNESS = 0.35
DUPLICATE_BITS = 4
TARGET_IMAGES, TARGET_ROWS = 30, 3


def new_session(args) -> int:
    if not ROW_NAME.match(args.row):
        raise SystemExit("--row must use lowercase letters, digits, and hyphens, such as row1")
    folder = args.root / f"{args.date}_{args.row}"
    if folder.exists():
        raise SystemExit(f"Session already exists: {folder}")
    (folder / "images").mkdir(parents=True)
    session = {
        "date": args.date, "row": args.row, "crop": args.crop, "camera": args.camera,
        "camera_height_cm": args.camera_height_cm, "condition": args.condition,
        "field": args.field, "notes": args.notes,
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    (folder / "session.json").write_text(json.dumps(session, indent=2) + "\n")
    print(f"Created {folder}")
    return 0


def require_session(folder: Path) -> Path:
    if not (folder / "session.json").exists():
        raise SystemExit(f"Not a session folder: {folder}. Run `new` first.")
    return folder / "images"


def next_number(images: Path) -> int:
    numbers = [int(p.stem.rsplit("_", 1)[1]) for p in images.iterdir()
               if p.stem.rsplit("_", 1)[-1].isdigit()]
    return max(numbers, default=0) + 1


def capture(args) -> int:
    images = require_session(args.session)
    source = int(args.source) if args.source.isdigit() else args.source
    camera = cv2.VideoCapture(source)
    if not camera.isOpened():
        raise SystemExit(f"Could not open camera or video: {args.source}")
    if args.width and args.height:
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    number, last = next_number(images), 0.0
    print("SPACE saves a PNG, q quits.")
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                print("Camera stopped sending frames.")
                break
            sharp, quality = sharpness(frame), measure_frame_quality(frame)
            view = frame.copy()
            warn = sharp < MIN_SHARPNESS or quality.lighting_tag != "usable"
            cv2.putText(view, f"saved {number - 1}  sharp {sharp:.0f}  {quality.lighting_tag}",
                        (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        (60, 60, 255) if warn else (60, 220, 60), 2, cv2.LINE_AA)
            cv2.imshow("Field capture", view)
            key, now = cv2.waitKey(1) & 0xFF, time.monotonic()
            if key == ord("q"):
                break
            if key == ord(" ") or (args.interval and now - last >= args.interval):
                path = images / f"{args.session.name}_{number:04d}.png"
                if not cv2.imwrite(str(path), frame):
                    raise SystemExit(f"Could not save {path}. Is the disk full?")
                number, last = number + 1, now
    finally:
        camera.release()
        cv2.destroyAllWindows()
    print(f"{number - 1} images in {images}")
    return 0


def import_images(args) -> int:
    images = require_session(args.session)
    if not args.source.is_dir():
        raise SystemExit(f"Not a folder: {args.source}")
    files = sorted(p for p in args.source.rglob("*") if p.is_file() and not p.name.startswith("."))
    number, copied, log = next_number(images), 0, []
    for path in files:
        suffix = path.suffix.lower()
        if suffix in UNREADABLE:
            log.append((path.name, "skipped: export as PNG or JPEG first"))
        elif suffix in READABLE:
            target = images / f"{args.session.name}_{number:04d}{suffix}"
            shutil.copy2(path, target)
            log.append((path.name, target.name))
            number, copied = number + 1, copied + 1
    with (args.session / "import_log.csv").open("a", newline="") as handle:
        csv.writer(handle).writerows(log)
    skipped = len(log) - copied
    print(f"Copied {copied} images, skipped {skipped} (see import_log.csv). Originals are unchanged.")
    return 0 if copied else 1


def import_video(args) -> int:
    """Save the sharpest frame of every interval, leaving out frames that barely moved."""

    images = require_session(args.session)
    if args.every <= 0:
        raise SystemExit("--every must be more than 0 seconds")
    video = cv2.VideoCapture(str(args.source))
    if not args.source.is_file() or not video.isOpened():
        raise SystemExit(f"Could not open video: {args.source}")
    fps = video.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 0:
        raise SystemExit("The video does not state its frame rate. Export it again as MP4.")
    window, first = max(1, round(args.every * fps)), next_number(images)
    number, index, best, last, log = first, 0, None, None, []

    def keep():
        nonlocal number, last
        _, at, frame = best
        print_ = fingerprint(frame)
        if last is not None and int((last != print_).sum()) <= DUPLICATE_BITS:
            return
        path = images / f"{args.session.name}_{number:04d}.png"
        if not cv2.imwrite(str(path), frame):
            raise SystemExit(f"Could not save {path}. Is the disk full?")
        log.append((f"{args.source.name} frame {at}", path.name))
        number, last = number + 1, print_

    while True:
        ok, frame = video.read()
        if best is not None and (not ok or index % window == 0):
            keep()
            best = None
        if not ok:
            break
        value = sharpness(frame)
        if best is None or value > best[0]:
            best = (value, index, frame)
        index += 1
    video.release()
    with (args.session / "import_log.csv").open("a", newline="") as handle:
        csv.writer(handle).writerows(log)
    print(f"Saved {number - first} of {index} frames in {images}. The video is unchanged.")
    return 0 if number > first else 1


def sharpness(frame: np.ndarray) -> float:
    scale = CHECK_WIDTH / frame.shape[1]
    small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


def fingerprint(frame: np.ndarray) -> np.ndarray:
    grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    tiny = cv2.resize(grey, (17, 16), interpolation=cv2.INTER_AREA).astype(np.int16)
    return (tiny[:, 1:] > tiny[:, :-1]).ravel()


def check_sessions(root: Path) -> tuple[list[dict], list[str]]:
    """Return one row per image and a list of problems to fix in the field."""

    rows, prints, problems = [], [], []
    sessions = sorted(p.parent for p in root.glob("*/session.json"))
    if not sessions:
        return [], [f"No sessions under {root}. Run `new` first."]
    heights = set()
    for folder in sessions:
        info = json.loads((folder / "session.json").read_text())
        heights.add(info.get("camera_height_cm"))
        if info.get("camera_height_cm") is None:
            problems.append(f"{folder.name}: camera height not recorded")
        own = []
        for path in sorted((folder / "images").iterdir()):
            if path.name.startswith("."):
                continue
            row = {"session": folder.name, "image": path.name, "issues": ""}
            frame = cv2.imread(str(path)) if path.suffix.lower() in READABLE else None
            if frame is None:
                row["issues"] = "unreadable"
                rows.append(row)
                continue
            quality, issues = measure_frame_quality(frame), []
            row.update(width=frame.shape[1], height=frame.shape[0],
                       sharpness=round(sharpness(frame), 1), brightness=round(quality.brightness, 1),
                       lighting=quality.lighting_tag)
            if frame.shape[1] < 1000:
                issues.append("small")
            if quality.lighting_tag != "usable":
                issues.append(quality.lighting_tag)
            if path.suffix.lower() != ".png":
                issues.append("compressed")
            print_ = fingerprint(frame)
            match = next((name for name, other in prints
                          if int((other != print_).sum()) <= DUPLICATE_BITS), None)
            if match:
                issues.append(f"near_duplicate_of:{match}")
            prints.append((path.name, print_))
            row["_issues"] = issues
            own.append(row)
            rows.append(row)
        middle = float(np.median([r["sharpness"] for r in own])) if own else 0.0
        for row in own:
            if row["sharpness"] < max(MIN_SHARPNESS, RELATIVE_SHARPNESS * middle):
                row["_issues"].append("blurred")
            row["issues"] = ";".join(row.pop("_issues"))
        if not own:
            problems.append(f"{folder.name}: no readable images")
        if len({(r["width"], r["height"]) for r in own}) > 1:
            problems.append(f"{folder.name}: mixed image sizes")
    serious = ("unreadable", "blurred", "near_duplicate", "dim", "deep_shadow", "harsh_sunlight", "small")
    good = [r for r in rows if not any(k in r["issues"] for k in serious)]
    if len(good) < TARGET_IMAGES:
        problems.append(f"{len(good)} good images, aim for {TARGET_IMAGES} or more")
    if len({r["session"] for r in good}) < TARGET_ROWS:
        problems.append(f"{len({r['session'] for r in good})} rows with good images, "
                        f"aim for {TARGET_ROWS} so train, validation, and test each get one")
    if len(heights - {None}) > 1:
        problems.append(f"different camera heights: {sorted(heights - {None})}")
    if any("compressed" in r["issues"] for r in rows):
        problems.append("some images are compressed, PNG is better")
    return rows, problems


def check(args) -> int:
    rows, problems = check_sessions(args.root)
    if rows:
        fields = ["session", "image", "width", "height", "sharpness", "brightness", "lighting", "issues"]
        with (args.root / "check.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        for name in sorted({r["session"] for r in rows}):
            own = [r for r in rows if r["session"] == name]
            print(f"{name}: {len(own)} images, {sum(not r['issues'] for r in own)} without issues")
        print(f"Details: {args.root / 'check.csv'}")
    for problem in problems:
        print(f"FIX  {problem}")
    if not problems:
        print("Ready: enough good images in enough rows.")
    return 1 if problems else 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--root", type=Path, default=ROOT)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("new", help="start a row")
    p.add_argument("--row", required=True)
    p.add_argument("--crop", default="onion")
    p.add_argument("--date", default=date.today().isoformat())
    p.add_argument("--camera", default="")
    p.add_argument("--camera-height-cm", type=float)
    p.add_argument("--condition", choices=CONDITIONS, default="mixed")
    p.add_argument("--field", default="")
    p.add_argument("--notes", default="")
    p.set_defaults(run=new_session)
    p = commands.add_parser("capture", help="save PNGs from a camera")
    p.add_argument("--session", type=Path, required=True)
    p.add_argument("--source", default="0")
    p.add_argument("--interval", type=float, default=0, help="seconds between automatic saves")
    p.add_argument("--width", type=int)
    p.add_argument("--height", type=int)
    p.set_defaults(run=capture)
    p = commands.add_parser("import", help="copy images from a phone or SD card folder")
    p.add_argument("--session", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.set_defaults(run=import_images)
    p = commands.add_parser("video", help="save sharp, spaced frames from one recorded run")
    p.add_argument("--session", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--every", type=float, default=2.0, help="seconds between saved frames")
    p.set_defaults(run=import_video)
    p = commands.add_parser("check", help="check all rows before leaving the field")
    p.set_defaults(run=check)
    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    raise SystemExit(main())

"""Label your own field images by hand, split them by whole run, and score weeds on them.

  python -m scripts.field_label label --session datasets/field/2026-12-30_row1
  python -m scripts.field_label status
  python -m scripts.field_label split --train 2026-12-30_row1 --val 2026-12-30_row2 --test 2026-12-30_row3
  python -m scripts.field_label build
  python -m scripts.field_label evaluate --model weights/crop_weed/lincoln_fold4/best.pt --split val

Sessions come from `scripts.field_kit`; one session is one run along one row. Green areas start
as "undecided", never as weed: only a person decides what a plant is. No model draws a draft, so
the test labels stay independent of the models they judge.

The green finder misses most thin, dark onion leaves (it found 11% of onion pixels on the Lincoln
photos). Anything left unpainted is soil, so paint every plant, not only the blue areas.

Keys in the label window:
  1 onion   2 weed   3 soil   4 unsure      left mouse paints
  g         paint everything under the brush (at first) or green pixels only
  f         fill the whole undecided green patch under the mouse
  [ ]       brush size      + -  zoom      w a s d  move      h  hide colours
  u         undo            x  call everything still undecided "unsure"
  Enter     press twice: image finished, go to the next     n p  next, previous     q  save and quit
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from scripts.field_kit import DUPLICATE_BITS, READABLE, ROOT, fingerprint
from scripts.prepare_leek import vegetation

SOIL, ONION, WEED, UNDECIDED, UNSURE = 0, 1, 2, 253, 255
COLORS = {ONION: (0, 220, 0), WEED: (0, 0, 255), UNDECIDED: (255, 160, 0), UNSURE: (0, 255, 255)}
NAMES = {SOIL: "soil", ONION: "onion", WEED: "weed", UNSURE: "unsure"}
SPLITS = ("train", "val", "test")
MAX_WIDTH = 1600
MAX_UNDECIDED = 0.02  # share of plant pixels that may be left undecided in a finished image
MAX_UNSURE = 0.10  # above this the scores leave out too much of the hard part
VIEW = (1280, 800)
OUT = Path("datasets/onion/field")


def load_frame(path: Path) -> np.ndarray:
    frame = cv2.imread(str(path))
    if frame is None:
        raise SystemExit(f"Cannot read {path}")
    if frame.shape[1] > MAX_WIDTH:
        scale = MAX_WIDTH / frame.shape[1]
        frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return frame


def session_images(session: Path) -> list[Path]:
    if not (session / "session.json").exists():
        raise SystemExit(f"Not a session folder: {session}. Create it with scripts.field_kit new.")
    return sorted(p for p in (session / "images").iterdir()
                  if p.suffix.lower() in READABLE and not p.name.startswith("."))


def label_path(session: Path, image: Path) -> Path:
    return session / "labels" / f"{image.stem}.png"


def read_done(session: Path) -> set[str]:
    path = session / "labels" / "done.json"
    return set(json.loads(path.read_text())) if path.exists() else set()


def write_done(session: Path, done: set[str]) -> None:
    (session / "labels" / "done.json").write_text(json.dumps(sorted(done), indent=1) + "\n")


def start_mask(frame: np.ndarray) -> np.ndarray:
    mask = np.zeros(frame.shape[:2], np.uint8)
    mask[vegetation(frame)[0] > 0] = UNDECIDED
    return mask


def faint_green(frame: np.ndarray) -> np.ndarray:
    """Anything slightly greener than the soil around it: about 80% of plants, a third of soil."""

    sigma = max(1.0, frame.shape[1] / 900)
    lab = cv2.cvtColor(cv2.GaussianBlur(frame, (0, 0), sigma), cv2.COLOR_BGR2LAB)
    green = 255 - lab[..., 1]
    small = cv2.resize(green, None, fx=1 / 8, fy=1 / 8, interpolation=cv2.INTER_AREA)
    local = cv2.resize(cv2.medianBlur(small, 61).astype(np.float32), green.shape[::-1])
    faint = (green.astype(np.float32) - local > 2.5).astype(np.uint8)
    faint = cv2.morphologyEx(faint, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cv2.dilate(faint, np.ones((5, 5), np.uint8)) > 0


def share(mask: np.ndarray, value: int) -> float:
    """Part of the plant pixels that has this value."""

    return float((mask == value).sum() / max(1, (mask != SOIL).sum()))


class Canvas:
    """One image and its labels. Has no window, so it can be tested."""

    def __init__(self, frame: np.ndarray, mask: np.ndarray | None = None):
        self.frame = frame
        self.mask = start_mask(frame) if mask is None else mask
        if self.mask.shape != frame.shape[:2]:
            raise SystemExit("Label and image sizes differ. Was the image replaced after labelling?")
        self.green = vegetation(frame)[0] > 0
        self.undo_steps: list[np.ndarray] = []
        self.value, self.brush, self.green_only, self.hidden = ONION, 6, False, False
        self.zoom, self.left, self.top = 1.0, 0.0, 0.0
        self.fit = min(VIEW[0] / frame.shape[1], VIEW[1] / frame.shape[0])

    def remember(self) -> None:
        self.undo_steps = [*self.undo_steps[-29:], self.mask.copy()]

    def undo(self) -> None:
        if self.undo_steps:
            self.mask = self.undo_steps.pop()

    def stroke(self, start, end) -> None:
        area = np.zeros(self.mask.shape, np.uint8)
        cv2.line(area, start, end, 1, 2 * self.brush + 1)
        area = area > 0
        # Soil and unsure are corrections, so they are never limited to green pixels.
        if self.green_only and self.value in (ONION, WEED):
            area &= self.green
        self.mask[area] = self.value

    def fill(self, point) -> None:
        x, y = point
        if self.mask[y, x] != UNDECIDED:
            return
        self.remember()
        _, parts = cv2.connectedComponents((self.mask == UNDECIDED).astype(np.uint8), connectivity=8)
        self.mask[parts == parts[y, x]] = self.value

    def give_up(self) -> None:
        self.remember()
        self.mask[self.mask == UNDECIDED] = UNSURE

    def scale(self) -> float:
        return self.fit * self.zoom

    def to_image(self, x: int, y: int) -> tuple[int, int]:
        height, width = self.mask.shape
        return (int(np.clip(self.left + x / self.scale(), 0, width - 1)),
                int(np.clip(self.top + y / self.scale(), 0, height - 1)))

    def move(self, dx: float, dy: float) -> None:
        height, width = self.mask.shape
        s = self.scale()
        self.left = float(np.clip(self.left + dx / s, 0, max(0, width - VIEW[0] / s)))
        self.top = float(np.clip(self.top + dy / s, 0, max(0, height - VIEW[1] / s)))

    def zoom_at(self, x: int, y: int, factor: float) -> None:
        px, py = self.left + x / self.scale(), self.top + y / self.scale()
        self.zoom = float(np.clip(self.zoom * factor, 1, 12))
        self.left, self.top = px - x / self.scale(), py - y / self.scale()
        self.move(0, 0)

    def draw(self) -> np.ndarray:
        s = self.scale()
        matrix = np.array([[s, 0, -self.left * s], [0, s, -self.top * s]], np.float64)
        view = cv2.warpAffine(self.frame, matrix, VIEW, flags=cv2.INTER_LINEAR)
        if not self.hidden:
            labels = cv2.warpAffine(self.mask, matrix, VIEW, flags=cv2.INTER_NEAREST)
            tint = view.copy()
            for value, color in COLORS.items():
                tint[labels == value] = color
            view = cv2.addWeighted(tint, 0.45, view, 0.55, 0)
        return view


def label(args) -> int:
    images = session_images(args.session)
    if not images:
        raise SystemExit(f"No images in {args.session / 'images'}")
    (args.session / "labels").mkdir(exist_ok=True)
    done, window = read_done(args.session), "Field labels"
    index = next((i for i, p in enumerate(images) if p.stem not in done), 0)
    canvas, mouse, note, last, asked = None, [0, 0], "", None, False

    def open_image():
        path = label_path(args.session, images[index])
        saved = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) if path.exists() else None
        if path.exists() and saved is None:
            raise SystemExit(f"Cannot read {path}")
        return Canvas(load_frame(images[index]), saved)

    def save():
        path = label_path(args.session, images[index])
        temporary = path.with_name(f".{path.name}")
        if not cv2.imwrite(str(temporary), canvas.mask):
            raise SystemExit(f"Could not save {path}. Is the disk full?")
        temporary.replace(path)
        # A finished image that was edited back to undecided is no longer finished.
        if images[index].stem in done and share(canvas.mask, UNDECIDED) > MAX_UNDECIDED:
            done.discard(images[index].stem)
            write_done(args.session, done)

    def on_mouse(event, x, y, flags, _):
        nonlocal last
        mouse[:] = [x, y]
        point = canvas.to_image(x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            canvas.remember()
            canvas.stroke(point, point)
            last = point
        elif event == cv2.EVENT_MOUSEMOVE and flags & cv2.EVENT_FLAG_LBUTTON and last:
            canvas.stroke(last, point)
            last = point
        elif event == cv2.EVENT_LBUTTONUP:
            last = None

    canvas = open_image()
    cv2.namedWindow(window)
    cv2.setMouseCallback(window, on_mouse)
    print(__doc__.split("Keys in the label window:")[1])
    try:
        while True:
            view = canvas.draw()
            cv2.circle(view, tuple(mouse), max(1, int(canvas.brush * canvas.scale())), (255, 255, 255), 1)
            state = "FINISHED" if images[index].stem in done else "open"
            text = (f"{index + 1}/{len(images)} {state}   {NAMES[canvas.value]}   brush {canvas.brush}   "
                    f"{'green only' if canvas.green_only else 'everything'}   "
                    f"undecided {share(canvas.mask, UNDECIDED):.0%}   {note}")
            cv2.rectangle(view, (0, 0), (VIEW[0], 28), (0, 0, 0), -1)
            cv2.putText(view, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow(window, view)
            key = cv2.waitKey(15) & 0xFF
            if key == 255:
                continue
            note, step, char = "", 0, chr(key)
            asked = asked and char in "\r\n"
            if char in "1234":
                canvas.value = (ONION, WEED, SOIL, UNSURE)[int(char) - 1]
            elif char == "g":
                canvas.green_only = not canvas.green_only
            elif char == "f":
                canvas.fill(canvas.to_image(*mouse))
            elif char in "[]":
                canvas.brush = int(np.clip(canvas.brush + (3 if char == "]" else -3), 1, 90))
            elif char in "+=-":
                canvas.zoom_at(*mouse, 1 / 1.4 if char == "-" else 1.4)
            elif char in "wasd":
                canvas.move({"a": -160, "d": 160}.get(char, 0), {"w": -160, "s": 160}.get(char, 0))
            elif char == "h":
                canvas.hidden = not canvas.hidden
            elif char == "u":
                canvas.undo()
            elif char == "x":
                canvas.give_up()
            elif char in "\r\n":
                if share(canvas.mask, UNDECIDED) > MAX_UNDECIDED:
                    note = "label the blue areas first"
                elif not asked:
                    note, asked = "thin leaves painted too? Enter again", True
                else:
                    asked = False
                    done.add(images[index].stem)
                    write_done(args.session, done)
                    step = 1
            elif char in "np":
                step = 1 if char == "n" else -1
            elif char == "q":
                break
            if step:
                save()
                index = int(np.clip(index + step, 0, len(images) - 1))
                canvas, last = open_image(), None
    finally:
        save()
        cv2.destroyAllWindows()
    print(f"{len(done)} of {len(images)} images finished in {args.session.name}")
    return 0


def sessions(root: Path) -> dict[str, Path]:
    return {p.parent.name: p.parent for p in sorted(root.glob("*/session.json"))}


def read_splits(root: Path) -> dict[str, str]:
    path = root / "splits.json"
    return json.loads(path.read_text()) if path.exists() else {}


def split(args) -> int:
    """Assign whole runs. An assignment is final, or a test run could leak into training."""

    known, chosen = sessions(args.root), read_splits(args.root)
    for name in SPLITS:
        for item in getattr(args, name):
            session = Path(item).name
            if session not in known:
                raise SystemExit(f"Unknown session {session}. Known: {', '.join(known) or 'none'}")
            if chosen.get(session, name) != name:
                raise SystemExit(f"{session} is already {chosen[session]}. Film a new run instead of moving it.")
            chosen[session] = name
    rows: dict[tuple, str] = {}
    for session, name in chosen.items():
        info = json.loads((known[session] / "session.json").read_text()) if session in known else {}
        place = (info.get("field", ""), info.get("row", session))
        if rows.setdefault(place, name) != name:
            raise SystemExit(f"Row {place[1]!r} is in both {rows[place]} and {name}. "
                             "The same plants must stay in one split. If they are different fields, "
                             "set a different \"field\" in session.json.")
    (args.root / "splits.json").write_text(json.dumps(chosen, indent=2) + "\n")
    for name in SPLITS:
        print(f"{name}: {', '.join(s for s, n in chosen.items() if n == name) or 'none yet'}")
    return 0


def status(args) -> int:
    known, chosen = sessions(args.root), read_splits(args.root)
    if not known:
        print(f"No sessions in {args.root}. Record a run first, see docs/field_day.md.")
        return 1
    for name, folder in known.items():
        print(f"{name}: {len(read_done(folder))} of {len(session_images(folder))} finished, "
              f"split {chosen.get(name, 'not assigned')}")
    return 0


def shared_footage(prints: list[tuple[str, str, np.ndarray]]) -> list[tuple[str, str]]:
    """Pairs of near-identical images that sit in different splits."""

    return [(a, b) for i, (a, split_a, x) in enumerate(prints) for b, split_b, y in prints[:i]
            if split_a != split_b and int((x != y).sum()) <= DUPLICATE_BITS]


def training_mask(mask: np.ndarray, frame: np.ndarray | None = None) -> np.ndarray:
    """Final labels. Give the frame for training images only: faint green nobody painted may be a
    missed leaf, so it is not taught as soil. In val and test it stays soil, so that a missed label
    lowers the score instead of hiding mistakes."""

    out = mask.copy()
    if frame is not None:
        out[(out == SOIL) & faint_green(frame)] = UNSURE
    out[out == UNDECIDED] = UNSURE
    plants = ((out == ONION) | (out == WEED)).astype(np.uint8)
    # Label edges are uncertain by a pixel, as in scripts/onion_data.py.
    out[(cv2.dilate(plants, np.ones((3, 3), np.uint8)) > 0) & (out == SOIL)] = UNSURE
    return out


def build(args) -> int:
    known, chosen = sessions(args.root), read_splits(args.root)
    if args.out.exists():
        raise SystemExit(f"Refusing to overwrite {args.out}. Use --out with a new name.")
    items = [(s, chosen[s], p) for s, folder in known.items() if s in chosen
             for p in session_images(folder) if p.stem in read_done(folder)]
    missing = [name for name in SPLITS if not any(n == name for _, n, _ in items)]
    if missing:
        raise SystemExit(f"No finished images for: {', '.join(missing)}. Label them and run `split`.")
    prints = [(p.name, name, fingerprint(load_frame(p))) for _, name, p in items]
    repeated = shared_footage(prints)
    if repeated:
        raise SystemExit("The same picture is in two splits, so the test would be invalid: "
                         + ", ".join(f"{a} = {b}" for a, b in repeated[:5]))
    for folder in ("images", "masks", "overlays"):
        (args.out / folder).mkdir(parents=True)
    rows = []
    for session, name, path in items:
        frame = load_frame(path)
        raw = cv2.imread(str(label_path(known[session], path)), cv2.IMREAD_GRAYSCALE)
        mask = training_mask(raw, frame if name == "train" else None)
        cv2.imwrite(str(args.out / "images" / f"{path.stem}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(str(args.out / "masks" / f"{path.stem}.png"), mask)
        view = frame.copy()
        for value, color in COLORS.items():
            view[mask == value] = (0.4 * view[mask == value] + 0.6 * np.array(color)).astype(np.uint8)
        cv2.imwrite(str(args.out / "overlays" / f"{path.stem}.jpg"), np.hstack([frame, view]))
        rows.append({"id": path.stem, "split": name, "source": session,
                     "onion_px": int((mask == ONION).sum()), "weed_px": int((mask == WEED).sum()),
                     "unsure": round(share(raw, UNSURE) + share(raw, UNDECIDED), 4)})
    with (args.out / "manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for name in SPLITS:
        own = [r for r in rows if r["split"] == name]
        unsure = float(np.mean([r["unsure"] for r in own]))
        print(f"{name}: {len(own)} images from {len({r['source'] for r in own})} runs, "
              f"{sum(r['weed_px'] > 0 for r in own)} with weeds, {unsure:.0%} of plant pixels unsure")
        if unsure > MAX_UNSURE:
            print(f"  WARNING: {name} skips many plants, so its scores will look too good")
        if not any(r["weed_px"] for r in own):
            print(f"  WARNING: {name} has no weeds, so it says nothing about weed accuracy")
    print(f"Look at {args.out / 'overlays'} before training.")
    return 0


def pixel_scores(counts: np.ndarray) -> dict:
    """counts holds true positives, false positives, and false negatives."""

    tp, fp, fn = (int(v) for v in counts)
    ratio = lambda a, b: round(a / b, 4) if b else None
    return {"iou": ratio(tp, tp + fp + fn), "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn)}


def score_image(predicted: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """[onion, weed] x [tp, fp, fn], leaving out unsure pixels."""

    valid, out = labels != UNSURE, np.zeros((2, 3), np.int64)
    for row, c in enumerate((ONION, WEED)):
        guess, truth = (predicted == c) & valid, labels == c
        out[row] = (guess & truth).sum(), (guess & ~truth).sum(), (~guess & truth).sum()
    return out


def evaluate(args) -> int:
    from ai_validation.familiarity import FamiliarityCheck
    from ai_validation.segmentation import Segmenter, resize_to_model
    from ai_validation.weed_targeting import WeedPolicy, find_weed_targets
    from scripts.evaluate_crop_weed import TOOL_RADIUS_PX, disc_hits, new_totals, score_targets

    manifest = args.data / "manifest.csv"
    if not manifest.exists():
        raise SystemExit(f"{manifest} not found. Run `build` first.")
    with manifest.open(newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if r["split"] == args.split]
    segmenter, policy = Segmenter(args.model, args.device), WeedPolicy()
    check_file = args.model.with_name("familiarity_v2.pt")
    check = FamiliarityCheck.load(segmenter, check_file) if check_file.exists() else None
    runs: dict[str, dict] = {}
    for row in rows:
        run = runs.setdefault(row["source"], {"pixels": np.zeros((2, 3), np.int64), "totals": new_totals(),
                                              "held": 0, "unsure": 0})
        frame = cv2.imread(str(args.data / "images" / f"{row['id']}.jpg"))
        labels = cv2.imread(str(args.data / "masks" / f"{row['id']}.png"), cv2.IMREAD_GRAYSCALE)
        labels = resize_to_model(labels, cv2.INTER_NEAREST)
        _, p = segmenter.predict(frame)
        run["pixels"] += score_image(p.argmax(0), labels)
        run["totals"]["images"] += 1
        targeting = find_weed_targets(p, policy)
        # Held frames propose nothing, but their weeds still count as missed.
        held = bool(targeting.hold_reason) or (check is not None and not check.score() <= 1 / check.margin)
        run["held"] += held
        points = [] if held else [(t.x, t.y) for t in targeting.targets]
        score_targets(run["totals"], points, labels, policy)
        run["unsure"] += sum(disc_hits(labels == UNSURE, x, y, TOOL_RADIUS_PX)
                             and not disc_hits((labels == ONION) | (labels == WEED), x, y, TOOL_RADIUS_PX)
                             for x, y in points)

    def summary(parts):
        pixels = sum(r["pixels"] for r in parts)
        t = {k: sum(r["totals"][k] for r in parts) for k in new_totals()}
        return {"images": t["images"], "held_images": sum(r["held"] for r in parts),
                "onion": pixel_scores(pixels[0]), "weed": pixel_scores(pixels[1]),
                "targets": t["targets"], "targets_on_weed": t["on_weed"],
                "targets_touching_onion": t["tool_on_crop"], "targets_within_onion_guard": t["within_guard"],
                "targets_on_unsure": sum(r["unsure"] for r in parts),
                "weed_zones": t["weed_zones"], "weed_zones_hit": t["weed_zones_hit"]}

    result = {"model": str(args.model), "split": args.split, "scene_check": check is not None,
              "all": summary(list(runs.values())), "runs": {k: summary([v]) for k, v in runs.items()}}
    print(json.dumps(result, indent=1))
    if check is None:
        print("NOTE: this model has no unfamiliar-scene check, so no frame was held for that reason.")
    if len(runs) < 3:
        print(f"NOTE: only {len(runs)} run(s). This describes those rows, not the field in general.")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--root", type=Path, default=ROOT)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("label", help="paint onion and weed on one session")
    p.add_argument("--session", type=Path, required=True)
    p.set_defaults(run=label)
    p = commands.add_parser("status", help="labelling progress for each session")
    p.set_defaults(run=status)
    p = commands.add_parser("split", help="assign whole sessions to train, val, or test")
    for name in SPLITS:
        p.add_argument(f"--{name}", nargs="*", default=[])
    p.set_defaults(run=split)
    p = commands.add_parser("build", help="write finished images as a train_onion dataset")
    p.add_argument("--out", type=Path, default=OUT)
    p.set_defaults(run=build)
    p = commands.add_parser("evaluate", help="score onion, weed, and targets on one split")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--data", type=Path, default=OUT)
    p.add_argument("--split", choices=SPLITS, default="val", help="Use test once, at the very end.")
    p.add_argument("--device", default="auto")
    p.add_argument("--out", type=Path, help="Also save the scores as JSON.")
    p.set_defaults(run=evaluate)
    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    raise SystemExit(main())

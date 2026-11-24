"""Draft crop/weed masks for the leek images of the Vegetable Crops Dataset.

Labels are weak. Green regions tied to an annotated leek are crop (1), green
regions clear of every leek box are possible weed (2), soil is 0, and anything
uncertain is 255 (ignore). Review the overlays before training on them.
"""

from __future__ import annotations

import argparse
import csv
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

NAME = re.compile(r"(?P<date>\d{4}-\d\d-\d\d)_(?P<site>[a-z]+)_leek_(?P<row>\d+)_(?P<frame>\d+)$")
IGNORE = 255
BOX_MARGIN_PX = 12
MAX_IGNORE_FRACTION = 0.12
MIN_BOXES_LABELLED = 0.6


def read_boxes(path: Path) -> list[tuple[str, int, int, int, int]]:
    boxes = []
    for item in ET.parse(path).getroot().findall("object"):
        b = item.find("bndbox")
        values = [int(float(b.find(k).text)) for k in ("xmin", "ymin", "xmax", "ymax")]
        boxes.append((item.find("name").text, *values))
    return boxes


def vegetation(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (likely, strong) green masks relative to this image's own soil.

    Soil dominates every frame, so the median and spread of the Lab a* channel
    describe it. Plants are greener than soil by several spreads, which also
    copes with colour casts that defeat a fixed threshold.
    """

    sigma = max(1.0, frame.shape[1] / 900)
    lab = cv2.cvtColor(cv2.GaussianBlur(frame, (0, 0), sigma), cv2.COLOR_BGR2LAB).astype(np.float32)
    greenness = -lab[..., 1]
    # A coarse local median removes gradual lighting and colour changes.
    small = cv2.resize(greenness, None, fx=1 / 8, fy=1 / 8, interpolation=cv2.INTER_AREA)
    local = cv2.medianBlur(np.clip(small + 255, 0, 255).astype(np.uint8), 61).astype(np.float32) - 255
    local = cv2.resize(local, greenness.shape[::-1], interpolation=cv2.INTER_LINEAR)
    relative = greenness - local
    spread = 1.4826 * float(np.median(np.abs(relative - np.median(relative)))) + 0.4
    likely = (relative > max(3.0, 3.5 * spread)).astype(np.uint8)
    strong = (relative > max(5.0, 6.0 * spread)).astype(np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    return cv2.morphologyEx(likely, cv2.MORPH_OPEN, kernel), strong


def draft_mask(frame: np.ndarray, boxes, enclosed_rig: bool = False) -> np.ndarray:
    likely, strong = vegetation(frame)
    height, width = likely.shape
    unit = (width / 1024) ** 2  # areas are written for 1024-pixel-wide frames
    inside, stems = np.zeros_like(likely), np.zeros_like(likely)
    for name, x0, y0, x1, y1 in boxes:
        m = BOX_MARGIN_PX
        area = np.s_[max(0, y0 - m) : y1 + m, max(0, x0 - m) : x1 + m]
        if name == "leek":
            inside[area] = 1
        elif name == "stem_leek":
            stems[area] = 1
    labels = np.zeros((height, width), np.uint8)
    count, comp, stats, _ = cv2.connectedComponentsWithStats(likely, connectivity=8)
    for i in range(1, count):
        x, y, w, h, area = stats[i]
        view = np.s_[y : y + h, x : x + w]
        region = comp[view] == i
        covered = inside[view][region].mean()
        on_stem = bool(stems[view][region].any())
        border = x == 0 or y == 0 or x + w == width or y + h == height
        is_strong = strong[view][region].mean() > 0.3
        if area < 25 * unit:
            value = 0 if covered == 0 else IGNORE
        elif covered > 0.95 and (on_stem or area > 400 * unit):
            value = 1
        elif (covered == 0 and not on_stem and not border and is_strong
              and 60 * unit <= area <= 0.02 * height * width):
            value = 2
        else:
            value = IGNORE
        labels[view][region] = value
    if enclosed_rig:  # robot shields fill the outer band of the 2021 recordings
        band = np.ones_like(likely)
        dy, dx = int(0.15 * height), int(0.15 * width)
        band[dy:-dy, dx:-dx] = 0
        labels[(band > 0) & (labels == 2)] = IGNORE
    kernel = np.ones((3, 3), np.uint8)
    edge = cv2.morphologyEx((labels > 0).astype(np.uint8), cv2.MORPH_GRADIENT, kernel)
    labels[(edge > 0) & (labels == 0)] = IGNORE
    return labels


def quality(labels: np.ndarray, boxes) -> tuple[float, float]:
    """Return (share of leek boxes holding crop, share of pixels ignored)."""

    leeks = [b for b in boxes if b[0] == "leek"]
    hits = 0
    for _, x0, y0, x1, y1 in leeks:
        area = max(1, (x1 - x0) * (y1 - y0))
        hits += (labels[max(0, y0) : y1, max(0, x0) : x1] == 1).sum() > 0.02 * area
    return hits / max(1, len(leeks)), float((labels == IGNORE).mean())


def overlay(frame, labels, boxes):
    out = frame.copy()
    for value, color in ((1, (0, 0, 255)), (2, (255, 0, 0)), (IGNORE, (0, 255, 255))):
        pick = labels == value
        out[pick] = (0.35 * out[pick] + 0.65 * np.array(color)).astype(np.uint8)
    for name, x0, y0, x1, y1 in boxes:
        cv2.rectangle(out, (x0, y0), (x1, y1), (255, 255, 255) if name == "leek" else (0, 160, 255), 2)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Folder of VCD jpg/xml files.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--overlays", action="store_true")
    args = parser.parse_args()
    for name in ("images", "masks", "overlays"):
        (args.out / name).mkdir(parents=True, exist_ok=True)
    rows = []
    for path in sorted(args.source.glob("*_leek_*.jpg")):
        match, xml = NAME.match(path.stem), path.with_suffix(".xml")
        if not match or not xml.exists():
            rows.append({"id": path.stem, "status": "skipped_no_boxes_or_name"})
            continue
        frame, boxes = cv2.imread(str(path)), read_boxes(xml)
        if frame is None or not any(b[0] == "leek" for b in boxes):
            rows.append({"id": path.stem, "status": "skipped_unreadable_or_empty"})
            continue
        labels = draft_mask(frame, boxes, enclosed_rig=match["date"].startswith("2021"))
        labelled, ignored = quality(labels, boxes)
        good = labelled >= MIN_BOXES_LABELLED and ignored <= MAX_IGNORE_FRACTION
        if not good and args.overlays:
            cv2.imwrite(str(args.out / "overlays" / f"REJECT_{path.stem}.jpg"),
                        overlay(frame, labels, boxes))
        if not good:
            rows.append({"id": path.stem, "status": "rejected_quality", "date": match["date"],
                         "site": match["site"], "row": match["row"],
                         "boxes_labelled": round(labelled, 2), "ignored": round(ignored, 3)})
            continue
        cv2.imwrite(str(args.out / "images" / f"{path.stem}.png"), frame)
        cv2.imwrite(str(args.out / "masks" / f"{path.stem}.png"), labels)
        if args.overlays:
            cv2.imwrite(str(args.out / "overlays" / f"{path.stem}.jpg"), overlay(frame, labels, boxes))
        rows.append({
            "id": path.stem, "status": "ok", "date": match["date"], "site": match["site"],
            "row": match["row"], "width": frame.shape[1], "height": frame.shape[0],
            "leeks": sum(b[0] == "leek" for b in boxes),
            "boxes_labelled": round(labelled, 2), "ignored": round(ignored, 3),
            **{f"px_{k}": int((labels == v).sum()) for k, v in
               (("crop", 1), ("weed", 2), ("ignore", IGNORE))},
        })
    if not rows:
        raise SystemExit("no leek images found")
    fields = ["id", "status", "date", "site", "row", "width", "height", "leeks",
              "boxes_labelled", "ignored", "px_crop", "px_weed", "px_ignore"]
    with (args.out / "manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{sum(r['status'] == 'ok' for r in rows)} ok of {len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

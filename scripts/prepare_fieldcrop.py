"""Prepare the yellow onion part of FieldCrop-SWE (CC BY 4.0) for `train_onion`.

Source: kaggle.com/datasets/durgabavirisetti/fieldcrop-swe. 224 frames from three phone
recordings (one was exported twice) of weedy onion rows in Sweden, with an onion polygon per plant part.

Only onions are annotated, and some are missed. So: polygon = 1 onion, clearly
brown/straw = 0 soil, everything else = 254 "not onion" (weed, other crop, or soil;
which one is unknown), and a band around each polygon = 255 ignore.

Splits are whole videos. The published split mixes frames of the same video.
"""

from __future__ import annotations

import argparse
import csv
import re
import zipfile
from pathlib import Path, PurePosixPath

import cv2
import numpy as np

from ai_validation.segmentation import MODEL_WIDTH
from scripts.onion_data import OUT

NOT_ONION, IGNORE = 254, 255
VIDEOS = {  # start of the original video name -> short name (how the phone was held)
    "IMG": "portrait_a", "L": "portrait_b", "Onion": "landscape_a", "VID": "landscape_b",
}


# Checked 25 November 2026: every portrait_a frame matches a portrait_b frame.
SAME_FOOTAGE = ("portrait_a", "portrait_b")


def video_of(name: str) -> tuple[str, int]:
    match = re.match(r"(.*?)-(\d+)_jpg\.rf", name)
    for prefix, short in VIDEOS.items():
        if match and match[1].startswith(prefix):
            return short, int(match[2])
    raise ValueError(f"unknown video: {name}")


def make_mask(frame: np.ndarray, polygons) -> np.ndarray:
    height, width = frame.shape[:2]
    onion = np.zeros((height, width), np.uint8)
    for points in polygons:
        cv2.fillPoly(onion, [np.round(points * [width, height]).astype(np.int32)], 1)
    onion = cv2.morphologyEx(onion, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))  # drop slivers
    smooth = cv2.GaussianBlur(frame, (0, 0), 1.5).astype(np.int16)
    mask = np.full((height, width), NOT_ONION, np.uint8)
    mask[smooth[..., 1] - smooth[..., 2] < -4] = 0
    band = cv2.dilate(onion, np.ones((5, 5), np.uint8))
    mask[(band > 0) & (onion == 0)] = IGNORE
    mask[onion > 0] = 1
    return mask


def draft_weeds(frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Mark strongly yellow-green plants clear of every onion polygon as draft weed (2).

    Onion leaves are blue-green. On the landscape recordings this colour rule covers
    about 1.2 to 1.5 percent of labelled onion pixels. On the portrait recording it
    covers 18 percent, so it must not be used there. Drafts are for training only.
    """

    smooth = cv2.GaussianBlur(frame, (0, 0), 2).astype(np.float32)
    b, g, r = smooth[..., 0], smooth[..., 1], smooth[..., 2]
    total = b + g + r + 1
    rule = ((g - b) / (g + b + 1) > 0.30) & ((2 * g - r - b) / total > 0.15)
    far = cv2.distanceTransform((mask != 1).astype(np.uint8), cv2.DIST_L2, 5) > 14
    weed = cv2.morphologyEx((rule & far & (mask == NOT_ONION)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, comp, stats, _ = cv2.connectedComponentsWithStats(weed, connectivity=8)
    keep = np.zeros(count, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= 80
    out = mask.copy()
    out[keep[comp]] = 2
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--zip", type=Path, default=Path("datasets/external/downloads/fieldcrop-swe.zip"))
    parser.add_argument("--name", required=True)
    parser.add_argument("--train", nargs="+", required=True, choices=sorted(VIDEOS.values()))
    parser.add_argument("--val", nargs="*", default=[], choices=sorted(VIDEOS.values()))
    parser.add_argument("--test", nargs="+", required=True, choices=sorted(VIDEOS.values()))
    parser.add_argument("--draft-weeds", action="store_true", help="Landscape training frames only.")
    args = parser.parse_args()
    split_of = {}
    for split in ("train", "val", "test"):
        for video in getattr(args, split):
            if video in split_of:
                raise SystemExit(f"{video} is in two splits")
            split_of[video] = split
    if len({split_of[v] for v in SAME_FOOTAGE if v in split_of}) > 1:
        raise SystemExit(f"{SAME_FOOTAGE} are one recording; keep them in one split")
    out = OUT / args.name
    if out.exists():
        raise SystemExit(f"Refusing to overwrite {out}")
    for folder in ("images", "masks", "overlays"):
        (out / folder).mkdir(parents=True)
    rows = []
    with zipfile.ZipFile(args.zip) as archive:
        for member in sorted(archive.namelist()):
            if "yellowOnion/" not in member or not member.lower().endswith(".jpg"):
                continue
            video, number = video_of(PurePosixPath(member).name)
            if video not in split_of:
                continue
            frame = cv2.imdecode(np.frombuffer(archive.read(member), np.uint8), cv2.IMREAD_COLOR)
            if frame.shape[1] > MODEL_WIDTH:
                frame = cv2.resize(frame, (MODEL_WIDTH, round(frame.shape[0] * MODEL_WIDTH / frame.shape[1])),
                                   interpolation=cv2.INTER_AREA)
            text = archive.read(member.replace("/images/", "/labels/")[:-4] + ".txt").decode()
            polygons = [np.array(l.split()[1:], float).reshape(-1, 2) for l in text.splitlines() if len(l.split()) >= 7]
            mask, name = make_mask(frame, polygons), f"{video}_{number:03d}"
            if args.draft_weeds and video.startswith("landscape") and split_of[video] == "train":
                mask = draft_weeds(frame, mask)
            cv2.imwrite(str(out / "images" / f"{name}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            cv2.imwrite(str(out / "masks" / f"{name}.png"), mask)
            if number % 6 == 0:
                view = frame.copy()
                for value, color in ((1, (0, 200, 0)), (2, (0, 0, 255)), (0, (200, 120, 60)), (IGNORE, (0, 255, 255))):
                    view[mask == value] = (0.5 * view[mask == value] + 0.5 * np.array(color)).astype(np.uint8)
                cv2.imwrite(str(out / "overlays" / f"{name}.jpg"), np.hstack([frame, view]))
            rows.append({"id": name, "split": split_of[video], "source": video,
                         "onion_px": int((mask == 1).sum()), "weed_px": int((mask == 2).sum()),
                         "ignore": round(float((mask == IGNORE).mean()), 4)})
    with (out / "manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for split in ("train", "val", "test"):
        print(split, sum(r["split"] == split for r in rows), getattr(args, split))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

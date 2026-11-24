"""Score fold checkpoints on their own held-out images against pixel labels.

Every image is scored by the one fold that neither trained on it nor used it to
pick a checkpoint. The old box detector is scored on the same images with its
own targeting rule, which emits a `not_crop` point per unprotected zone.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

from ai_validation.segmentation import Segmenter
from ai_validation.targeting import TargetingConfig, assign_crop_complement_targets
from ai_validation.weed_targeting import WeedPolicy, find_weed_targets
from scripts.run_detection import result_to_detections, set_workspace_ultralytics_config
from scripts.train_crop_weed import BLOCKS, fold_ids, load_pair

TOOL_RADIUS_PX = 8
GRID_PX = 8


def disc_hits(mask: np.ndarray, x: float, y: float, radius: int) -> bool:
    yy, xx = np.ogrid[: mask.shape[0], : mask.shape[1]]
    return bool(mask[(yy - y) ** 2 + (xx - x) ** 2 <= radius**2].any())


def distance_to(mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        return np.full(mask.shape, 1e6, np.float32)
    return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)


def zone_of(x: float, width: int, zones: int) -> int:
    return min(int(x * zones / width), zones - 1)


def new_totals() -> dict:
    return dict.fromkeys(
        ["images", "zones", "targets", "on_weed", "on_soil", "tool_on_crop", "within_guard",
         "weed_zones", "weed_zones_hit", "crop_points", "crop_points_open",
         "free_points", "free_points_blocked"], 0)


def score_targets(t: dict, points, labels, policy: WeedPolicy) -> None:
    height, width = labels.shape
    crop, weed = labels == 1, labels == 2
    crop_distance = distance_to(crop)
    roi = np.zeros_like(crop)
    roi[int(height * policy.working_roi_top):] = True
    reachable = weed & roi & (crop_distance > policy.guard_px)
    hit_zones = set()
    for x, y in points:
        t["targets"] += 1
        if disc_hits(crop, x, y, TOOL_RADIUS_PX):
            t["tool_on_crop"] += 1
        if crop_distance[int(y), int(x)] <= policy.guard_px:
            t["within_guard"] += 1
        if disc_hits(weed, x, y, TOOL_RADIUS_PX):
            t["on_weed"] += 1
            hit_zones.add(zone_of(x, width, policy.zone_count))
        elif not disc_hits(crop, x, y, TOOL_RADIUS_PX):
            t["on_soil"] += 1
    edges = np.linspace(0, width, policy.zone_count + 1).astype(int)
    for z in range(policy.zone_count):
        t["zones"] += 1
        part = reachable[:, edges[z]:edges[z + 1]].astype(np.uint8)
        _, _, stats, _ = cv2.connectedComponentsWithStats(part, connectivity=8)
        if len(stats) > 1 and stats[1:, cv2.CC_STAT_AREA].max() >= policy.min_weed_area:
            t["weed_zones"] += 1
            t["weed_zones_hit"] += z in hit_zones


def score_protection(t: dict, protected, labels, policy: WeedPolicy) -> None:
    """Grid-point protection: crop pixels left open, and clear ground blocked."""

    top = int(labels.shape[0] * policy.working_roi_top)
    g = np.s_[top + GRID_PX // 2 :: GRID_PX, GRID_PX // 2 :: GRID_PX]
    crop = labels == 1
    clear = distance_to(crop) > policy.guard_px
    t["crop_points"] += int(crop[g].sum())
    t["crop_points_open"] += int((crop & ~protected)[g].sum())
    t["free_points"] += int(clear[g].sum())
    t["free_points_blocked"] += int((clear & protected)[g].sum())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("datasets/external/lincoln_onion"))
    parser.add_argument("--runs", type=Path, default=Path("runs/crop_weed"))
    parser.add_argument("--folds", type=int, nargs="+", default=list(range(BLOCKS)))
    parser.add_argument(
        "--old", type=Path,
        default=Path("weights/selected_crop/onion_body_yolo26_detect/best.pt"),
    )
    parser.add_argument("--split", choices=["test", "val"], default="test")
    parser.add_argument("--edge-guard", action=argparse.BooleanOptionalAction,
                        default=WeedPolicy.protect_frame_edges)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    set_workspace_ultralytics_config()
    from ultralytics import YOLO

    policy, old = WeedPolicy(protect_frame_edges=args.edge_guard), YOLO(str(args.old))
    args.out.mkdir(parents=True, exist_ok=True)
    new_t, old_t = new_totals(), new_totals()
    inter, union = np.zeros(3), np.zeros(3)
    rows, times = [], []
    for fold in args.folds:
        segmenter = Segmenter(args.runs / f"fold{fold}" / "best.pt", args.device)
        ids = fold_ids(args.data, fold)[args.split]
        assert segmenter.meta["splits"] == fold_ids(args.data, fold)
        segmenter.predict(cv2.imread(str(args.data / "images" / f"{ids[0]}.png")))
        for image_id in ids:
            full = cv2.imread(str(args.data / "images" / f"{image_id}.png"))
            _, labels = load_pair(args.data, image_id)
            start = time.perf_counter()
            frame, p = segmenter.predict(full)
            result = find_weed_targets(p, policy)
            times.append((time.perf_counter() - start) * 1000)
            one = new_totals()
            score_targets(one, [(t.x, t.y) for t in result.targets], labels, policy)
            score_protection(one, result.protected, labels, policy)
            one["images"] = 1
            argmax = p.argmax(0)
            for c in range(3):
                inter[c] += ((argmax == c) & (labels == c)).sum()
                union[c] += ((argmax == c) | (labels == c)).sum()
            rows.append({"image_id": image_id, "fold": fold, **one})
            for k in new_t:
                new_t[k] += one[k]

            height, width = labels.shape
            config = TargetingConfig(crop_min_confidence=0.25, crop_guard_px=policy.guard_px)
            boxes = result_to_detections(old(frame, conf=0.25, verbose=False)[0])
            points = assign_crop_complement_targets(boxes, width, height, config)
            blocked = np.zeros(labels.shape, bool)
            for b in boxes:
                y0, x0 = max(0, int(b.y1 - 32)), max(0, int(b.x1 - 32))
                blocked[y0 : int(b.y2 + 33), x0 : int(b.x2 + 33)] = True
            score_targets(old_t, [(q.center_x, q.center_y) for q in points], labels, policy)
            score_protection(old_t, blocked, labels, policy)
            old_t["images"] += 1
    with (args.out / "per_image.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "split": args.split,
        "folds": args.folds,
        "policy": policy.__dict__,
        "tool_radius_px": TOOL_RADIUS_PX,
        "iou_soil_crop_weed": (inter / np.maximum(union, 1)).round(4).tolist(),
        "latency_ms": {"device": segmenter.device, "median": round(float(np.median(times)), 1),
                       "max": round(max(times), 1)},
        "new_segmenter": new_t,
        "old_onion_body_detector": old_t,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

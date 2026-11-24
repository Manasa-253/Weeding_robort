"""Test a crop/weed checkpoint on drafted leek masks, reported per site and date.

Leek is not onion, and the masks are weak: crop pixels are reliable inside
annotated boxes, weeds are only a partial list, and uncertain pixels are ignored.
The trusted numbers are therefore targets that land on leek and leek left open.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from ai_validation.familiarity import FamiliarityCheck
from ai_validation.segmentation import Segmenter, resize_to_model
from ai_validation.weed_targeting import WeedPolicy, find_weed_targets
from scripts.evaluate_crop_weed import TOOL_RADIUS_PX, distance_to, disc_hits

KEYS = ["images", "held_dense", "unfamiliar", "targets", "on_crop", "within_guard", "on_weed",
        "on_unlabelled_soil", "on_ignore", "crop_points", "crop_points_open"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--familiarity", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--sites", nargs="+")
    parser.add_argument("--edge-guard", action=argparse.BooleanOptionalAction,
                        default=WeedPolicy.protect_frame_edges)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    segmenter = Segmenter(args.model, args.device)
    check = FamiliarityCheck.load(segmenter, args.familiarity) if args.familiarity else None
    policy = WeedPolicy(protect_frame_edges=args.edge_guard)
    groups: dict[str, dict] = {}
    with (args.data / "manifest.csv").open(newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if r["status"] == "ok"]
    for row in rows:
        if args.sites and row["site"] not in args.sites:
            continue
        g = groups.setdefault(f"{row['date']}_{row['site']}", dict.fromkeys(KEYS, 0))
        frame = cv2.imread(str(args.data / "images" / f"{row['id']}.png"))
        labels = resize_to_model(
            cv2.imread(str(args.data / "masks" / f"{row['id']}.png"), 0), cv2.INTER_NEAREST)
        _, p = segmenter.predict(frame)
        result = find_weed_targets(p, policy)
        g["images"] += 1
        g["held_dense"] += result.hold_reason is not None
        if check is not None:
            g["unfamiliar"] += check.score() > 1
        crop, weed = labels == 1, labels == 2
        away = distance_to(crop)
        for t in result.targets:
            g["targets"] += 1
            g["within_guard"] += bool(away[int(t.y), int(t.x)] <= policy.guard_px)
            hit = [k for k, mask in (("on_crop", crop), ("on_weed", weed), ("on_ignore", labels == 255))
                   if disc_hits(mask, t.x, t.y, TOOL_RADIUS_PX)]
            g[hit[0] if hit else "on_unlabelled_soil"] += 1
        top = int(labels.shape[0] * policy.working_roi_top)
        grid = np.s_[top + 4 :: 8, 4::8]
        g["crop_points"] += int(crop[grid].sum())
        g["crop_points_open"] += int((crop & ~result.protected)[grid].sum())
    if not groups:
        raise SystemExit("no matching leek images")
    total = {k: sum(g[k] for g in groups.values()) for k in KEYS}
    summary = {"model": str(args.model), "policy": policy.__dict__, "groups": groups, "total": total}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"groups": groups, "total": total}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

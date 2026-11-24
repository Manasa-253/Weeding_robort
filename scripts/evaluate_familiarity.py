"""Report familiar/unfamiliar scores for held-out frames and unfamiliar folders."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from ai_validation.familiarity import FamiliarityCheck
from ai_validation.segmentation import Segmenter
from ai_validation.weed_targeting import find_weed_targets
from scripts.build_familiarity import windows
from scripts.run_detection import is_image_source


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--familiarity", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("datasets/external/lincoln_onion"))
    parser.add_argument("--unfamiliar", type=Path, nargs="+", default=[])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    segmenter = Segmenter(args.model, args.device)
    check = FamiliarityCheck.load(segmenter, args.familiarity)
    groups = {"held_out_same_field": [
        (f"{i}_view{k}", view)
        for i in segmenter.meta["splits"]["test"]
        for k, view in enumerate(windows(cv2.imread(str(args.data / "images" / f"{i}.png"))))
    ]}
    for folder in args.unfamiliar:
        groups[folder.name] = [
            (p.name, cv2.imread(str(p)))
            for p in sorted(folder.iterdir()) if is_image_source(p.name)
        ]
    rows, summary = [], {"limit": check.limit}
    for group, items in groups.items():
        for name, frame in items:
            _, p = segmenter.predict(frame)
            before = find_weed_targets(p)
            after, score = check.apply(before)
            rows.append({"group": group, "image": name, "score": round(score, 4),
                         "unfamiliar": score > 1, "targets_before": len(before.targets),
                         "targets_after": len(after.targets)})
        own = [r for r in rows if r["group"] == group]
        scores = [r["score"] for r in own]
        summary[group] = {
            "images": len(own), "held_unfamiliar": sum(r["unfamiliar"] for r in own),
            "targets_before": sum(r["targets_before"] for r in own),
            "targets_after": sum(r["targets_after"] for r in own),
            "score_min_median_max": [min(scores), float(np.median(scores)), max(scores)],
        }
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "scores.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

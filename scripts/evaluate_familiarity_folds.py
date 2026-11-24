"""Test the unfamiliar-field check on every fold's own held-out images.

For each fold: clean test views and changed test frames should keep working;
photos from other places should stop. Targets on changed frames are scored
against labels before any hold, to show whether stopping was needed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from ai_validation.familiarity import FamiliarityCheck
from ai_validation.segmentation import Segmenter
from ai_validation.weed_targeting import WeedPolicy, find_weed_targets
from scripts.build_familiarity import load_views
from scripts.evaluate_crop_weed import new_totals, score_targets
from scripts.field_changes import MILD, STRONG
from scripts.run_detection import is_image_source
from scripts.train_crop_weed import load_pair


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("datasets/external/lincoln_onion"))
    parser.add_argument("--runs", type=Path, default=Path("runs/crop_weed"))
    parser.add_argument("--file", default="familiarity_v2.pt")
    parser.add_argument("--unfamiliar", type=Path, nargs="+", required=True)
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    policy, report = WeedPolicy(), {}
    for fold in args.folds:
        folder = args.runs / f"fold{fold}"
        segmenter = Segmenter(folder / "best.pt")
        check = FamiliarityCheck.load(segmenter, folder / args.file)
        ids = segmenter.meta["splits"]["test"]
        result = {"limit": check.limit, "bank_tiles": len(check.bank)}

        def tally(name, frames):
            scores, targets = [], 0
            for frame in frames:
                _, p = segmenter.predict(frame)
                targets += len(find_weed_targets(p, policy).targets)
                scores.append(check.score())
            result[name] = {"images": len(scores), "held": sum(s > 1 for s in scores),
                            "targets_before": targets, "min": round(min(scores), 3),
                            "max": round(max(scores), 3)}

        tally("clean", load_views(args.data, ids))
        for group, changes in (("mild", MILD), ("strong", STRONG)):
            totals, held, scores = new_totals(), 0, {}
            for name, change in changes.items():
                for image_id in ids:
                    frame, labels = load_pair(args.data, image_id)
                    if name == "rotate 180":
                        labels = labels[::-1, ::-1].copy()
                    _, p = segmenter.predict(change(frame))
                    found = find_weed_targets(p, policy).targets
                    score = check.score()
                    held += score > 1
                    scores.setdefault(name, []).append(round(score, 3))
                    score_targets(totals, [(t.x, t.y) for t in found], labels, policy)
            result[group] = {"images": sum(map(len, scores.values())), "held": held, "scores": scores,
                             "targets_before_hold": {k: totals[k] for k in (
                                 "targets", "on_weed", "tool_on_crop", "within_guard")}}
        for path in args.unfamiliar:
            tally(path.name, [cv2.imread(str(p)) for p in sorted(path.iterdir())
                              if is_image_source(p.name)])
        check.tap.close()
        report[f"fold{fold}"] = result
        print(json.dumps({f"fold{fold}": {k: (v if not isinstance(v, dict) else
              {a: b for a, b in v.items() if a != "scores"}) for k, v in result.items()}}), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Time the full vision step (resize, inference, targeting) on this machine."""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import cv2
import numpy as np

from ai_validation.familiarity import FamiliarityCheck
from ai_validation.segmentation import Segmenter
from ai_validation.weed_targeting import WeedPolicy, find_weed_targets


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--familiarity", type=Path)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--devices", nargs="+", default=["auto", "cpu"])
    parser.add_argument("--repeats", type=int, default=25)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    full = cv2.imread(str(args.image))
    views = {"full_frame": full, "half_height": full[: full.shape[1] // 2]}
    rows = []
    for device in args.devices:
        for with_check in ([False, True] if args.familiarity else [False]):
            segmenter = Segmenter(args.model, device)
            check = FamiliarityCheck.load(segmenter, args.familiarity) if with_check else None
            for name, frame in views.items():
                repeats = args.repeats if segmenter.device != "cpu" else max(5, args.repeats // 5)
                total, infer = [], []
                for k in range(repeats + 3):
                    start = time.perf_counter()
                    _, p = segmenter.predict(frame)
                    middle = time.perf_counter()
                    result = find_weed_targets(p, WeedPolicy())
                    if check is not None:
                        check.apply(result)
                    if k >= 3:
                        total.append(1000 * (time.perf_counter() - start))
                        infer.append(1000 * (middle - start))
                rows.append({"device": segmenter.device, "check": with_check, "view": name,
                             "repeats": repeats, "median_ms": round(float(np.median(total)), 1),
                             "p95_ms": round(float(np.percentile(total, 95)), 1),
                             "median_inference_ms": round(float(np.median(infer)), 1)})
                print(json.dumps(rows[-1]), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"platform": platform.platform(), "rows": rows}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

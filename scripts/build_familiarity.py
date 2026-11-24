"""Build the unfamiliar-field check for one trained fold.

Training frames fill the reference bank. Validation frames, whole and in the
half-height windows the simulator uses, set the limit. With `--changes`, mildly
changed copies join both, so light, blur, or compression alone does not stop the
rover. With `--leek`, frames from the model's leek training site join the bank and its
validation site joins the limit. Nothing else is used.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import torch

from ai_validation.familiarity import build_state
from ai_validation.segmentation import Segmenter
from scripts.field_changes import random_change
from scripts.train_onion_leek import leek_ids

WINDOWS = 5


def windows(frame):
    """The whole frame plus evenly spaced half-width-height windows."""

    height, width = frame.shape[:2]
    size = min(height, width // 2)
    tops = sorted({round(k * (height - size) / (WINDOWS - 1)) for k in range(WINDOWS)})
    return [frame] + [frame[top : top + size] for top in tops]


def load_views(root: Path, ids) -> list:
    return [
        view
        for image_id in ids
        for view in windows(cv2.imread(str(root / "images" / f"{image_id}.png")))
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("datasets/external/lincoln_onion"))
    parser.add_argument("--changes", type=int, default=0, help="Changed copies per view.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--leek", type=Path, help="Leek drafts folder, for an onion and leek model.")
    parser.add_argument("--leek-frames", type=int, default=60, help="Frames per leek site.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    segmenter = Segmenter(args.model, args.device)
    splits = segmenter.meta["splits"]
    rng = random.Random(args.seed)

    def views(ids):
        clean = load_views(args.data, ids)
        return clean + [random_change(v, rng) for v in clean for _ in range(args.changes)]

    def leek(part):
        if not args.leek:
            return []
        ids = leek_ids(args.leek, segmenter.meta["leek_sites"][part])
        ids = rng.sample(ids, min(args.leek_frames, len(ids)))
        clean = [cv2.imread(str(args.leek / "images" / f"{i}.png")) for i in ids]
        return clean + [random_change(f, rng) for f in clean for _ in range(args.changes // 2)]

    state = build_state(segmenter, views(splits["train"]) + leek("train"),
                        views(splits["val"]) + leek("val"))
    state["changes"] = args.changes
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, args.out)
    scores = state["validation_scores"]
    print(json.dumps({"limit": state["limit"], "validation_max": max(scores),
                      "validation_min": min(scores), "bank_tiles": len(state["bank"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

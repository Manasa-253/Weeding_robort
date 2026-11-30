"""Build the unfamiliar-scene check for an onion model trained by train_onion.py.

  python -m scripts.build_onion_familiarity --model runs/onion/all_footage/best.pt

The bank holds tiles from landscape_a, portrait_b and Lincoln's training photos. The limit
comes from landscape_b and Lincoln's validation photos, which are not in the bank. The model
trained on all of these, so the limit says "looks like the footage it learned from", nothing
about accuracy. portrait_a is left out because it repeats portrait_b.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import cv2
import torch

from ai_validation.familiarity import build_state
from ai_validation.segmentation import Segmenter
from scripts.build_familiarity import windows
from scripts.field_changes import random_change

BANK_SOURCES = ("landscape_a", "portrait_b")
LIMIT_SOURCES = ("landscape_b",)


def footage(root: Path, sources) -> list:
    with (root / "manifest.csv").open() as handle:
        ids = [row["id"] for row in csv.DictReader(handle) if row["source"] in sources]
    frames = []
    for image_id in ids:
        path = next((root / "images").glob(f"{image_id}.*"))
        frames.append(cv2.imread(str(path)))
    return frames


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--footage", type=Path, default=Path("datasets/onion/all_footage"))
    parser.add_argument("--lincoln", type=Path, default=Path("datasets/external/lincoln_onion"))
    parser.add_argument("--changes", type=int, default=1, help="Changed copies per frame (light, blur).")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", type=Path, help="Default: familiarity_v2.pt next to the model.")
    args = parser.parse_args()
    out = args.out or args.model.with_name("familiarity_v2.pt")
    segmenter = Segmenter(args.model, args.device)
    splits = segmenter.meta["splits"]
    rng = random.Random(args.seed)

    def views(frames):
        clean = [v for f in frames for v in windows(f)]
        return clean + [random_change(v, rng) for v in clean for _ in range(args.changes)]

    def lincoln(ids):
        return [cv2.imread(str(args.lincoln / "images" / f"{i}.png")) for i in ids]

    bank = views(footage(args.footage, BANK_SOURCES) + lincoln(splits["train"]))
    limit = views(footage(args.footage, LIMIT_SOURCES) + lincoln(splits["val"]))
    state = build_state(segmenter, bank, limit)
    state.update(changes=args.changes, bank_sources=list(BANK_SOURCES), limit_sources=list(LIMIT_SOURCES))
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, out)
    scores = state["validation_scores"]
    print(json.dumps({"out": str(out), "limit": state["limit"], "validation_max": max(scores),
                      "validation_min": min(scores), "bank_tiles": len(state["bank"]),
                      "bank_views": len(bank), "limit_views": len(limit)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

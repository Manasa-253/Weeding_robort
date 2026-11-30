"""Train the onion / weed / soil segmenter on imported onion sets, plus Lincoln.

  python -m scripts.train_onion --out runs/onion/v1
  python -m scripts.train_onion --out runs/onion/v1 --no-lincoln   # no non-commercial data

Imported sets come from `scripts.onion_data`. The checkpoint is chosen on validation
images only. Every test split is scored once, at the end, next to the old model.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from functools import lru_cache
from pathlib import Path

import cv2
import torch
import torch.nn.functional as F

from ai_validation.segmentation import CropWeedNet, pick_device, resize_to_model, to_tensor
from scripts.onion_data import OUT
from scripts.train_crop_weed import augment, fold_ids, load_pair
from scripts.prepare_fieldcrop import NOT_ONION
from scripts.train_onion_leek import IGNORE


@lru_cache(maxsize=400)
def load_imported(root: Path, image_id: str):
    frame = resize_to_model(cv2.imread(str(root / "images" / f"{image_id}.jpg")))
    labels = cv2.imread(str(root / "masks" / f"{image_id}.png"), cv2.IMREAD_GRAYSCALE)
    return frame, resize_to_model(labels, cv2.INTER_NEAREST)


@lru_cache(maxsize=32)
def load_lincoln(root: Path, image_id: str):
    return load_pair(root, image_id)


def partial_loss(logits, target, weights):
    """Cross-entropy plus Dice that also learns from "not onion" pixels.

    Those may be soil or weed, so only the onion probability is pushed down there.
    """

    not_onion = target == NOT_ONION
    known = (target != IGNORE) & ~not_onion
    ce = F.cross_entropy(logits, target.masked_fill(~known, IGNORE), weight=weights, ignore_index=IGNORE,
                         reduction="sum") / weights[target.clamp(max=2)][known].sum().clamp_min(1)
    logp = logits.log_softmax(1)
    if not_onion.any():
        ce = ce - torch.logsumexp(logp[:, [0, 2]], 1)[not_onion].mean()
    p = logp.exp()
    onehot = F.one_hot(target.clamp(max=2), 3).permute(0, 3, 1, 2).float()
    dice = 0.0
    for c, scored in ((1, known | not_onion), (2, known)):
        valid = scored.float()
        truth, guess = onehot[:, c] * (target == c).float(), p[:, c] * valid
        dice = dice + 1 - (2 * (guess * truth).sum() + 1) / (guess.sum() + truth.sum() + 1)
    return ce + dice / 2


def evaluate(model, pairs, device) -> dict:
    """Onion and weed IoU plus onion precision and recall; weed is None if unlabelled."""

    model.eval()
    tp, fp, fn = [0, 0, 0], [0, 0, 0], [0, 0, 0]
    with torch.inference_mode():
        for frame, labels in pairs:
            out = model(to_tensor(frame)[None].to(device)).argmax(1)[0].cpu().numpy()
            for c, valid in ((1, labels != IGNORE), (2, labels < NOT_ONION)):
                tp[c] += int(((out == c) & (labels == c)).sum())
                fp[c] += int(((out == c) & (labels != c) & valid).sum())
                fn[c] += int(((out != c) & (labels == c)).sum())
    iou = lambda c: round(tp[c] / max(1, tp[c] + fp[c] + fn[c]), 4)
    return {"onion_iou": iou(1), "weed_iou": iou(2) if tp[2] + fn[2] else None,
            "onion_precision": round(tp[1] / max(1, tp[1] + fp[1]), 4),
            "onion_recall": round(tp[1] / max(1, tp[1] + fn[1]), 4)}


class Pairs:
    """A lazily loaded list of (frame, labels), so big sets fit in memory."""

    def __init__(self, loader, root, ids):
        self.loader, self.root, self.ids = loader, root, ids

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return self.loader(self.root, self.ids[i])

    def __iter__(self):
        return (self[i] for i in range(len(self)))


def sources(args) -> dict[str, dict[str, Pairs]]:
    out = {}
    for manifest in sorted(args.data.glob("*/manifest.csv")):
        root = manifest.parent
        if args.only and root.name not in args.only:
            continue
        with manifest.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        out[root.name] = {s: Pairs(load_imported, root, [r["id"] for r in rows if r["split"] == s])
                          for s in ("train", "val", "test")}
    if args.lincoln:
        root = args.lincoln_data
        out["lincoln"] = {s: Pairs(load_lincoln, root, i) for s, i in fold_ids(root, args.fold).items()}
    return {k: v for k, v in out.items() if len(v["train"])}


def score(per_source: dict) -> float:
    """Mean over sources of mean class IoU, so no large set dominates."""

    means = []
    for r in per_source.values():
        values = [v for v in (r["onion_iou"], r["weed_iou"]) if v is not None]
        means.append(sum(values) / len(values))
    return sum(means) / len(means)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--data", type=Path, default=OUT)
    parser.add_argument("--only", nargs="*", help="Use only these imported sets.")
    parser.add_argument("--lincoln", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--lincoln-data", type=Path, default=Path("datasets/external/lincoln_onion"))
    parser.add_argument("--fold", type=int, default=4)
    parser.add_argument("--init", type=Path, help="Start from this checkpoint instead of ImageNet.")
    parser.add_argument("--baseline", type=Path, default=Path("weights/crop_weed/lincoln_fold4/best.pt"))
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--size", type=int, default=384)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--max-val", type=int, default=60, help="Validation images per source.")
    parser.add_argument("--log-scale", type=float, nargs=2, default=(-0.5, 0.6),
                        help="Random zoom range, as natural logs.")
    parser.add_argument("--fixed", action="store_true",
                        help="No checkpoint choice: save averaged weights after the last step.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"Refusing to overwrite non-empty folder: {args.out}")
    data = sources(args)
    if not data:
        raise SystemExit("no training data; run scripts.onion_data first")
    sizes = {k: {s: len(p) for s, p in v.items()} for k, v in data.items()}
    val = {k: Pairs(v["val"].loader, v["val"].root, v["val"].ids[: args.max_val])
           for k, v in data.items() if len(v["val"])}
    if not val and not args.fixed:
        raise SystemExit("no validation images in any source")
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    print(json.dumps({"device": device, "images": sizes}), flush=True)
    model = CropWeedNet(pretrained=args.init is None).to(device)
    if args.init:
        model.load_state_dict(torch.load(str(args.init), map_location="cpu", weights_only=True)["model"])
    weights = torch.tensor([0.4, 2.0, 1.5], device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, args.lr, total_steps=args.steps)
    # Square root keeps 20 Lincoln images from being drowned out by thousands of others.
    kinds = list(data)
    share = [len(data[k]["train"]) ** 0.5 for k in kinds]
    best, history, start = -1.0, [], time.time()
    args.out.mkdir(parents=True, exist_ok=True)

    averaged = {k: v.detach().clone() for k, v in model.state_dict().items()} if args.fixed else None

    def draw():
        while True:
            pool = data[rng.choices(kinds, share)[0]]["train"]
            frame, labels = augment(*pool[rng.randrange(len(pool))], args.size, rng, tuple(args.log_scale))
            if (labels != IGNORE).mean() > 0.2:
                return frame, labels

    for step in range(1, args.steps + 1):
        model.train()
        samples = [draw() for _ in range(args.batch)]
        x = torch.stack([to_tensor(s[0]) for s in samples]).to(device)
        y = torch.stack([torch.from_numpy(s[1]).long() for s in samples]).to(device)
        loss = partial_loss(model(x), y, weights)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        if args.fixed:
            decay = min(0.998, (1 + step) / (10 + step))
            for k, v in model.state_dict().items():
                if v.dtype.is_floating_point:
                    averaged[k].mul_(decay).add_(v.detach(), alpha=1 - decay)
                else:
                    averaged[k].copy_(v)
            if step % args.eval_every == 0 or step == args.steps:
                history.append({"step": step, "loss": round(loss.item(), 4), "seconds": round(time.time() - start)})
                print(json.dumps(history[-1]), flush=True)
            if step == args.steps:
                torch.save({"model": {k: v.cpu() for k, v in averaged.items()}, "step": step,
                            "seed": args.seed, "fold": args.fold, "sources": sizes,
                            "splits": fold_ids(args.lincoln_data, args.fold) if args.lincoln else {}},
                           args.out / "best.pt")
        elif step % args.eval_every == 0 or step == args.steps:
            scores = {k: evaluate(model, p, device) for k, p in val.items()}
            history.append({"step": step, "loss": round(loss.item(), 4), "val_iou": scores,
                            "seconds": round(time.time() - start)})
            print(json.dumps(history[-1]), flush=True)
            if score(scores) > best:
                best = score(scores)
                torch.save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                            "step": step, "val_iou": scores, "seed": args.seed, "fold": args.fold,
                            "splits": fold_ids(args.lincoln_data, args.fold) if args.lincoln else {},
                            "sources": sizes}, args.out / "best.pt")

    def test_scores(path):
        net = CropWeedNet().to(device)
        net.load_state_dict(torch.load(str(path), map_location="cpu", weights_only=True)["model"])
        return {k: evaluate(net, v["test"], device) for k, v in data.items() if len(v["test"])}

    tests = {"new": test_scores(args.out / "best.pt")}
    if args.baseline and args.baseline.exists():
        tests["old"] = test_scores(args.baseline)
    print(json.dumps({"test": tests}, indent=1), flush=True)
    (args.out / "train.json").write_text(json.dumps(
        {"args": {k: str(v) for k, v in vars(args).items()}, "images": sizes,
         "history": history, "test": tests}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

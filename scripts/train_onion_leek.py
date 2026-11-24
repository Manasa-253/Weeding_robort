"""Train one crop/weed segmenter on Lincoln onions plus drafted leek masks.

Onion uses one fold of `train_crop_weed`. Leek is split by site, so the test site is
never trained on or used to choose a checkpoint. Leek masks are weak: label 255 is
ignored, and small unlabelled weeds count as soil.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import cv2
import torch
import torch.nn.functional as F

from ai_validation.segmentation import CropWeedNet, pick_device, resize_to_model, to_tensor
from scripts.train_crop_weed import BLOCKS, augment, fold_ids, load_pair

IGNORE = 255


def leek_ids(root: Path, site: str) -> list[str]:
    with (root / "manifest.csv").open(newline="") as handle:
        return [r["id"] for r in csv.DictReader(handle) if r["status"] == "ok" and r["site"] == site]


def load_leek(root: Path, image_id: str):
    frame = resize_to_model(cv2.imread(str(root / "images" / f"{image_id}.png")))
    labels = cv2.imread(str(root / "masks" / f"{image_id}.png"), cv2.IMREAD_GRAYSCALE)
    return frame, resize_to_model(labels, cv2.INTER_NEAREST)


def masked_loss(logits, target, weights):
    """Cross-entropy plus soft Dice on crop and weed, skipping ignored pixels."""

    ce = F.cross_entropy(logits, target, weight=weights, ignore_index=IGNORE)
    known = (target != IGNORE).unsqueeze(1).float()
    onehot = F.one_hot(target.clamp(max=2), 3).permute(0, 3, 1, 2).float() * known
    probabilities = logits.softmax(1) * known
    inter = (probabilities * onehot).sum((0, 2, 3))
    dice = 1 - (2 * inter + 1) / (probabilities.sum((0, 2, 3)) + onehot.sum((0, 2, 3)) + 1)
    return ce + dice[1:].mean()


def masked_iou(model, pairs, device) -> list[float]:
    model.eval()
    inter, union = [0, 0, 0], [0, 0, 0]
    with torch.inference_mode():
        for frame, labels in pairs:
            out = model(to_tensor(frame)[None].to(device)).argmax(1)[0].cpu().numpy()
            known = labels != IGNORE
            for c in range(3):
                inter[c] += int(((out == c) & (labels == c) & known).sum())
                union[c] += int((((out == c) | (labels == c)) & known).sum())
    return [round(i / max(u, 1), 4) for i, u in zip(inter, union)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onion", type=Path, default=Path("datasets/external/lincoln_onion"))
    parser.add_argument("--leek", type=Path, default=Path("datasets/external/vcd_leek/drafts"))
    parser.add_argument("--fold", type=int, default=4, choices=range(BLOCKS))
    parser.add_argument("--train-site", default="liposthey")
    parser.add_argument("--val-site", default="bordeaux")
    parser.add_argument("--leek-share", type=float, default=0.5)
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--size", type=int, default=384)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    splits = fold_ids(args.onion, args.fold)
    sites = {"train": leek_ids(args.leek, args.train_site), "val": leek_ids(args.leek, args.val_site)}
    onion = [load_pair(args.onion, i) for i in splits["train"]]
    onion_val = [load_pair(args.onion, i) for i in splits["val"]]
    leek = [load_leek(args.leek, i) for i in sites["train"]]
    leek_val = [load_leek(args.leek, i) for i in sites["val"]]
    print(json.dumps({"onion": len(onion), "leek": len(leek), "onion_val": len(onion_val),
                      "leek_val": len(leek_val), "device": device}), flush=True)
    model = CropWeedNet(pretrained=True).to(device)
    weights = torch.tensor([0.4, 2.0, 1.5], device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, args.lr, total_steps=args.steps)
    best, history, start = -1.0, [], time.time()
    args.out.mkdir(parents=True, exist_ok=True)
    for step in range(1, args.steps + 1):
        model.train()
        samples = [augment(*rng.choice(leek if rng.random() < args.leek_share else onion),
                           args.size, rng) for _ in range(args.batch)]
        x = torch.stack([to_tensor(s[0]) for s in samples]).to(device)
        y = torch.stack([torch.from_numpy(s[1]).long() for s in samples]).to(device)
        loss = masked_loss(model(x), y, weights)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % args.eval_every == 0 or step == args.steps:
            scores = {"onion": masked_iou(model, onion_val, device),
                      "leek": masked_iou(model, leek_val, device)}
            total = sum(scores["onion"][1:]) + sum(scores["leek"][1:])
            history.append({"step": step, "loss": round(loss.item(), 4), "val_iou": scores,
                            "seconds": round(time.time() - start)})
            print(json.dumps(history[-1]), flush=True)
            if total > best:
                best = total
                torch.save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                            "fold": args.fold, "step": step, "val_iou": scores, "splits": splits,
                            "leek_sites": {"train": args.train_site, "val": args.val_site},
                            "seed": args.seed}, args.out / "best.pt")
    record = {"args": {k: str(v) for k, v in vars(args).items()}, "device": device,
              "splits": splits, "leek_counts": {k: len(v) for k, v in sites.items()},
              "history": history}
    (args.out / "train.json").write_text(json.dumps(record, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

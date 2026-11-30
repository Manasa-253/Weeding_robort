"""Train the crop/weed segmenter on the Lincoln onion set with blocked folds.

Frames are ordered by capture time and cut into contiguous blocks of four. Fold
k tests on block k, validates on the block before it, and trains on the other
three. The checkpoint is chosen on validation only.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from ai_validation.segmentation import (
    CropWeedNet,
    pick_device,
    resize_to_model,
    to_tensor,
)

BLOCKS = 5


def fold_ids(root: Path, fold: int) -> dict[str, list[str]]:
    ids = [row["id"] for row in json.loads((root / "order.json").read_text())]
    blocks = [b.tolist() for b in np.array_split(ids, BLOCKS)]
    val = (fold - 1) % BLOCKS
    return {
        "test": blocks[fold],
        "val": blocks[val],
        "train": [i for k, b in enumerate(blocks) if k not in (fold, val) for i in b],
    }


def load_pair(root: Path, image_id: str) -> tuple[np.ndarray, np.ndarray]:
    """Return a model-scale BGR frame and its 0 soil / 1 crop / 2 weed labels."""

    frame = resize_to_model(cv2.imread(str(root / "images" / f"{image_id}.png")))
    raw = cv2.imread(str(root / "masks" / f"{image_id}.png"))
    labels = np.zeros(raw.shape[:2], np.uint8)
    labels[(raw == (255, 0, 0)).all(2)] = 2
    labels[(raw == (0, 0, 255)).all(2)] = 1
    return frame, resize_to_model(labels, cv2.INTER_NEAREST)


def augment(frame, labels, size, rng, log_scale=(-0.5, 0.6)):
    height, width = labels.shape
    angle, scale = rng.uniform(-180, 180), float(np.exp(rng.uniform(*log_scale)))
    if rng.random() < 0.6:  # bias crops toward vegetation, half of them weeds
        ys, xs = np.nonzero(labels == 2 if rng.random() < 0.5 else (labels > 0) & (labels < 255))
    else:
        ys, xs = np.empty(0), np.empty(0)
    if len(ys):
        k = rng.randrange(len(ys))
        cx, cy = xs[k], ys[k]
    else:
        cx, cy = rng.uniform(0, width), rng.uniform(0, height)
    matrix = cv2.getRotationMatrix2D((float(cx), float(cy)), angle, scale)
    matrix[:, 2] += size / 2 - np.array([cx, cy])
    matrix[:, 2] += [rng.uniform(-size / 4, size / 4) for _ in range(2)]
    frame = cv2.warpAffine(frame, matrix, (size, size), borderMode=cv2.BORDER_REFLECT)
    labels = cv2.warpAffine(
        labels, matrix, (size, size), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT
    )
    if rng.random() < 0.5:
        frame, labels = frame[:, ::-1], labels[:, ::-1]
    image = frame.astype(np.float32)
    image *= np.array([rng.uniform(0.75, 1.3) for _ in range(3)], np.float32)
    image = 255 * (np.clip(image, 0, 255) / 255) ** rng.uniform(0.6, 1.6)
    image = (image - image.mean()) * rng.uniform(0.7, 1.4) + image.mean() + rng.uniform(-30, 30)
    if rng.random() < 0.3:
        grey = image.mean(2, keepdims=True)
        image = grey + (image - grey) * rng.uniform(0.3, 1.6)
    if rng.random() < 0.3:
        shade = np.ones((size, size), np.float32)
        points = np.array(
            [[rng.randrange(size), rng.randrange(size)] for _ in range(4)], np.int32
        )
        cv2.fillPoly(shade, [points], rng.uniform(0.3, 0.7))
        image *= cv2.GaussianBlur(shade, (0, 0), 6)[..., None]
    if rng.random() < 0.25:
        image = cv2.GaussianBlur(image, (0, 0), rng.uniform(0.5, 1.8))
    if rng.random() < 0.3:
        noise = np.random.default_rng(rng.randrange(1 << 30)).normal(0, 8, image.shape)
        image = image + noise
    return np.clip(image, 0, 255).astype(np.uint8), np.ascontiguousarray(labels)


def loss_fn(logits, target, weights):
    ce = F.cross_entropy(logits, target, weight=weights)
    probabilities = logits.softmax(1)
    onehot = F.one_hot(target, 3).permute(0, 3, 1, 2).float()
    inter = (probabilities * onehot).sum((0, 2, 3))
    dice = 1 - (2 * inter + 1) / (probabilities.sum((0, 2, 3)) + onehot.sum((0, 2, 3)) + 1)
    return ce + dice[1:].mean()


def iou_scores(model, pairs, device) -> list[float]:
    model.eval()
    inter, union = np.zeros(3), np.zeros(3)
    with torch.inference_mode():
        for frame, labels in pairs:
            out = model(to_tensor(frame)[None].to(device)).argmax(1)[0].cpu().numpy()
            for c in range(3):
                inter[c] += ((out == c) & (labels == c)).sum()
                union[c] += ((out == c) | (labels == c)).sum()
    return (inter / np.maximum(union, 1)).round(4).tolist()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("datasets/external/lincoln_onion"))
    parser.add_argument("--fold", type=int, required=True, choices=range(BLOCKS))
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--size", type=int, default=384)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-every", type=int, default=150)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    splits = fold_ids(args.data, args.fold)
    train = [load_pair(args.data, i) for i in splits["train"]]
    val = [load_pair(args.data, i) for i in splits["val"]]
    model = CropWeedNet(pretrained=True).to(device)
    weights = torch.tensor([0.4, 2.0, 1.5], device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, args.lr, total_steps=args.steps)
    best, history, start = -1.0, [], time.time()
    args.out.mkdir(parents=True, exist_ok=True)
    for step in range(1, args.steps + 1):
        model.train()
        samples = [augment(*rng.choice(train), args.size, rng) for _ in range(args.batch)]
        x = torch.stack([to_tensor(s[0]) for s in samples]).to(device)
        y = torch.stack([torch.from_numpy(s[1]).long() for s in samples]).to(device)
        loss = loss_fn(model(x), y, weights)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % args.eval_every == 0 or step == args.steps:
            scores = iou_scores(model, val, device)
            history.append(
                {"step": step, "loss": round(loss.item(), 4), "val_iou": scores,
                 "seconds": round(time.time() - start)}
            )
            print(json.dumps({"fold": args.fold, **history[-1]}), flush=True)
            if sum(scores[1:]) > best:
                best = sum(scores[1:])
                state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                torch.save(
                    {"model": state, "fold": args.fold, "step": step, "val_iou": scores,
                     "splits": splits, "seed": args.seed},
                    args.out / "best.pt",
                )
    record = {"args": {k: str(v) for k, v in vars(args).items()}, "splits": splits,
              "device": device, "history": history}
    (args.out / "train.json").write_text(json.dumps(record, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Hold the rover when a frame looks unlike the field the model was trained on.

Tiles of encoder features are compared with tiles from the training frames. The
limit comes only from in-domain validation frames, never from unfamiliar photos.
A pass means "similar texture", not "safe": it cannot prove the labels are right.
"""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .segmentation import Segmenter
from .weed_targeting import TargetingResult

TILE_PX = 256
STRIDE_PX = 128
LAYERS = (0, 1, 2)  # ResNet stages at 1/4, 1/8, and 1/16 resolution
NEIGHBOURS = 3
MARGIN = 1.15


def weights_hash(segmenter: Segmenter) -> str:
    """Identify the model by its weights, not by file bytes."""

    digest = hashlib.sha256()
    for name, value in sorted(segmenter.model.state_dict().items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


class FeatureTap:
    """Record encoder feature maps during `Segmenter.predict`."""

    def __init__(self, segmenter: Segmenter):
        self.maps: dict[int, torch.Tensor] = {}
        self.handles = [
            segmenter.model.layers[i].register_forward_hook(self._hook(i)) for i in LAYERS
        ]

    def _hook(self, index):
        def save(_module, _inputs, output):
            self.maps[index] = output.detach()

        return save

    def tiles(self) -> np.ndarray:
        """Return [tiles, features] for the last frame; empty if it is too small."""

        parts = []
        for i in LAYERS:
            scale = 4 * 2**i
            kernel, stride = TILE_PX // scale, STRIDE_PX // scale
            fmap = self.maps[i].float()
            if min(fmap.shape[-2:]) < kernel:
                return np.empty((0, 0), np.float32)
            mean = F.avg_pool2d(fmap, kernel, stride)
            var = F.avg_pool2d(fmap**2, kernel, stride) - mean**2
            parts += [mean, var.clamp_min(0).sqrt()]
        stacked = torch.cat(parts, 1)[0].flatten(1).T
        return stacked.cpu().numpy().astype(np.float32)

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()


def tile_distances(tiles: np.ndarray, bank: np.ndarray) -> np.ndarray:
    """Root-mean-square distance to the k-th nearest bank tile."""

    distances = torch.cdist(
        torch.from_numpy(tiles), torch.from_numpy(bank),
        compute_mode="donot_use_mm_for_euclid_dist",
    )
    k = min(NEIGHBOURS, bank.shape[0])
    nearest = distances.kthvalue(k, dim=1).values.numpy()
    return nearest / np.sqrt(tiles.shape[1])


class FamiliarityCheck:
    """Score the segmenter's last frame against its training field."""

    def __init__(self, segmenter: Segmenter, state: dict):
        if state["weights_hash"] != weights_hash(segmenter):
            raise ValueError("familiarity file does not match this model's weights")
        self.mean, self.std = state["mean"].numpy(), state["std"].numpy()
        self.bank = state["bank"].numpy()
        self.limit = float(state["limit"])
        # The limit is MARGIN x the worst validation score, so scores above 1 / margin are
        # less familiar than anything validation covered, though still under the limit.
        self.margin = float(state.get("margin", 1.0))
        if not np.isfinite(self.limit) or self.limit <= 0:
            raise ValueError("familiarity limit must be positive")
        self.tap = FeatureTap(segmenter)

    @classmethod
    def load(cls, segmenter: Segmenter, path: Path | str) -> "FamiliarityCheck":
        return cls(segmenter, torch.load(str(path), map_location="cpu", weights_only=True))

    def score(self) -> float:
        """Return distance divided by the limit; above 1 is unfamiliar."""

        tiles = self.tap.tiles()
        if not len(tiles) or not np.isfinite(tiles).all():
            return float("inf")
        scaled = (tiles - self.mean) / self.std
        return float(tile_distances(scaled, self.bank).mean() / self.limit)

    def apply(self, result: TargetingResult) -> tuple[TargetingResult, float]:
        """Drop every target and set a hold reason if the frame is unfamiliar."""

        score = self.score()
        if score > 1:
            reason = result.hold_reason or "unfamiliar_scene"
            return replace(result, targets=[], hold_reason=reason), score
        return result, score


def build_state(segmenter: Segmenter, train_frames, validation_frames) -> dict:
    """Fit the tile bank on training frames and the limit on validation frames."""

    tap = FeatureTap(segmenter)
    try:
        def collect(frames):
            out = []
            for frame in frames:
                segmenter.predict(frame)
                out.append(tap.tiles())
            return out

        train = np.concatenate(collect(train_frames))
        validation = collect(validation_frames)
    finally:
        tap.close()
    if not len(train) or any(not len(v) for v in validation) or not validation:
        raise ValueError("need training and validation frames of at least one tile")
    mean, std = train.mean(0), np.maximum(train.std(0), 1e-3)
    bank = (train - mean) / std
    scores = [float(tile_distances((v - mean) / std, bank).mean()) for v in validation]
    return {
        "weights_hash": weights_hash(segmenter),
        "mean": torch.from_numpy(mean),
        "std": torch.from_numpy(std),
        "bank": torch.from_numpy(bank),
        "limit": MARGIN * max(scores),
        "margin": MARGIN,
        "validation_scores": scores,
    }

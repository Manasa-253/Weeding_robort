"""Turn crop/weed probabilities into confirmed weed targets and zone stops.

A zone fires only on positive weed evidence. Soil, crop, and uncertain regions
never produce a target, so an empty or failed prediction means "do nothing".
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class WeedPolicy:
    """All pixel values are measured at the model's 1216-pixel frame width."""

    zone_count: int = 4
    working_roi_top: float = 0.35
    crop_threshold: float = 0.25
    weed_threshold: float = 0.60
    guard_px: int = 32
    min_weed_area: int = 120
    min_mean_weed_probability: float = 0.75
    max_vegetation_fraction: float = 0.60
    protect_frame_edges: bool = True  # treat everything outside the frame as crop
    lateral_reach_px: int | None = None  # None: the tool can reach anywhere in its zone


@dataclass(frozen=True)
class WeedTarget:
    zone_index: int
    x: float
    y: float
    weed_probability: float
    weed_area_px: int
    crop_clearance_px: float


@dataclass(frozen=True)
class TargetingResult:
    targets: list[WeedTarget]
    protected: np.ndarray
    weed: np.ndarray
    hold_reason: str | None = None


def find_weed_targets(
    probabilities: np.ndarray, policy: WeedPolicy | None = None
) -> TargetingResult:
    """Return at most one weed target per zone, outside the crop guard."""

    policy = policy or WeedPolicy()
    if probabilities.ndim != 3 or probabilities.shape[0] != 3:
        raise ValueError("probabilities must be [soil, crop, weed] x H x W")
    _, crop_p, weed_p = probabilities
    height, width = crop_p.shape
    empty = np.zeros((height, width), bool)
    if not np.isfinite(probabilities).all():
        return TargetingResult([], ~empty, empty, "invalid_prediction")

    crop = crop_p >= policy.crop_threshold
    if policy.protect_frame_edges:
        # Onions outside the view cannot be ruled out, so the border counts as crop.
        bordered = np.pad(crop, 1, constant_values=True)
        clearance = cv2.distanceTransform(
            (~bordered).astype(np.uint8), cv2.DIST_L2, 5
        )[1:-1, 1:-1]
    elif crop.any():
        clearance = cv2.distanceTransform((~crop).astype(np.uint8), cv2.DIST_L2, 5)
    else:
        clearance = np.full((height, width), float(max(height, width)), np.float32)
    protected = clearance <= policy.guard_px
    weed = (weed_p >= policy.weed_threshold) & ~crop
    if (crop | weed).mean() > policy.max_vegetation_fraction:
        return TargetingResult([], protected, weed, "vegetation_too_dense")

    roi_top = int(height * policy.working_roi_top)
    allowed = weed & ~protected
    allowed[:roi_top] = False
    targets = []
    edges = np.linspace(0, width, policy.zone_count + 1).astype(int)
    for zone in range(policy.zone_count):
        left, right = int(edges[zone]), int(edges[zone + 1])
        if policy.lateral_reach_px is not None:
            center = (left + right) // 2
            left = max(left, center - policy.lateral_reach_px)
            right = min(right, center + policy.lateral_reach_px + 1)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            allowed[:, left:right].astype(np.uint8), connectivity=8
        )
        for index in sorted(
            range(1, count), key=lambda i: -stats[i, cv2.CC_STAT_AREA]
        ):
            area = int(stats[index, cv2.CC_STAT_AREA])
            if area < policy.min_weed_area:
                break
            region = labels == index
            mean_p = float(weed_p[:, left:right][region].mean())
            if mean_p < policy.min_mean_weed_probability:
                continue
            depth = cv2.distanceTransform(
                np.pad(region, 1).astype(np.uint8), cv2.DIST_L2, 5
            )[1:-1, 1:-1]
            y, x = np.unravel_index(int(depth.argmax()), depth.shape)
            targets.append(
                WeedTarget(
                    zone,
                    float(left + x),
                    float(y),
                    mean_p,
                    area,
                    float(clearance[y, left + x]),
                )
            )
            break
    return TargetingResult(targets, protected, weed)

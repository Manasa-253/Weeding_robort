"""Combine every per-frame detector into one GO / HOLD / STOP decision.

Order of precedence: STOP (hazard in view) > HOLD (any doubt) > GO. Display and logging
only; nothing here drives hardware.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .safety import Hazard
from .vision_quality import FrameQuality
from .weed_targeting import TargetingResult


@dataclass(frozen=True)
class CheckLimits:
    min_sharpness: float = 80.0  # Laplacian variance at model width; training footage is 174+
    max_uncertain_share: float = 0.25  # of vegetation-coloured pixels the model is unsure of
    # Unfamiliarity above this (but at most 1) holds as "borderline scene": the frame is
    # stranger than every validation view. Set it to 1 / the check's margin.
    max_go_unfamiliarity: float = 1.0


@dataclass(frozen=True)
class FrameDecision:
    state: str  # "GO", "HOLD" or "STOP"
    reasons: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return self.state + (": " + ", ".join(self.reasons) if self.reasons else "")


def vegetation_mask(frame_bgr: np.ndarray) -> np.ndarray:
    """Excess-green index: true where the pixel is plant-coloured."""

    b, g, r = (frame_bgr[..., i].astype(np.float32) for i in range(3))
    return (2 * g - r - b) > 20


def uncertain_share(frame_bgr: np.ndarray, probabilities: np.ndarray, threshold: float) -> float:
    """Share of plant-coloured pixels where no class reaches `threshold`."""

    plants = vegetation_mask(frame_bgr)
    if plants.sum() < 200:
        return 0.0
    return float((probabilities.max(0)[plants] < threshold).mean())


def decide(quality: FrameQuality, uncertain: float, targeting: TargetingResult | None,
           unfamiliarity: float | None, hazards: list[Hazard],
           limits: CheckLimits = CheckLimits()) -> FrameDecision:
    if hazards:
        names = sorted({h.name for h in hazards})
        return FrameDecision("STOP", [f"{', '.join(names)} in view"])
    reasons = []
    if quality.lighting_tag != "usable":
        reasons.append(quality.lighting_tag.replace("_", " "))
    if quality.blur_score < limits.min_sharpness:
        reasons.append("blurred")
    if unfamiliarity is not None and unfamiliarity > 1:
        reasons.append("unfamiliar scene")
    elif unfamiliarity is not None and unfamiliarity > limits.max_go_unfamiliarity:
        reasons.append("borderline scene")
    if uncertain > limits.max_uncertain_share:
        reasons.append(f"model unsure on {uncertain:.0%} of plants")
    if targeting is None:
        reasons.append("onion monitoring only")
    elif targeting.hold_reason:
        reasons.append(targeting.hold_reason.replace("_", " "))
    return FrameDecision("HOLD" if reasons else "GO", reasons)

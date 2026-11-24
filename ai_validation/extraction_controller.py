"""Dry-run extractor scheduling with stop conditions. It never drives hardware.

The controller converts a weed target into a delayed extraction event. Camera
calibration, vehicle speed, and tool offset must be measured on the real rover;
the defaults are placeholders used for simulation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from .weed_targeting import TargetingResult


@dataclass(frozen=True)
class ControllerConfig:
    mm_per_px: float = 0.5
    speed_mm_s: float = 200.0
    tool_offset_mm: float = 300.0
    max_frame_age_s: float = 0.25
    min_brightness: float = 25.0
    max_brightness: float = 235.0
    merge_distance_mm: float = 40.0


class DryRunController:
    """Queue events from fresh, usable frames and cancel everything on a fault."""

    def __init__(self, config: ControllerConfig | None = None):
        self.config = config or ControllerConfig()
        if self.config.speed_mm_s <= 0 or self.config.mm_per_px <= 0:
            raise ValueError("speed_mm_s and mm_per_px must be positive")
        self.queue: list[dict] = []
        self.stop_reason: str | None = None
        self.last_capture: float | None = None

    def poll(self, now: float) -> dict:
        """Fire due events between frames; cancel everything if frames go stale."""

        age_limit = self.config.max_frame_age_s
        if self.last_capture is None or now - self.last_capture > age_limit:
            self.stop_reason = "stale_frame"
            cancelled = len(self.queue)
            self.queue.clear()
            return {"stop": self.stop_reason, "fired": [], "cancelled": cancelled}
        fired = [e for e in self.queue if e["fire_at"] <= now]
        self.queue = [e for e in self.queue if e["fire_at"] > now]
        return {"stop": None, "fired": fired, "cancelled": 0}

    def step(
        self,
        now: float,
        captured_at: float | None,
        brightness: float | None,
        result: TargetingResult | None,
        frame_height: int = 0,
    ) -> dict:
        """Process one control tick. `captured_at=None` means camera loss."""

        self.stop_reason = self._fault(now, captured_at, brightness, result)
        if self.stop_reason:
            cancelled = len(self.queue)
            self.queue.clear()
            self.last_capture = None
            return {"stop": self.stop_reason, "queued": [], "fired": [], "cancelled": cancelled}

        self.last_capture = captured_at
        fired = self.poll(now)["fired"]
        queued = []
        cfg = self.config
        for target in result.targets:
            distance = cfg.tool_offset_mm + (frame_height - target.y) * cfg.mm_per_px
            fire_at = captured_at + distance / cfg.speed_mm_s
            if fire_at <= now:
                continue
            tolerance = cfg.merge_distance_mm / cfg.speed_mm_s
            if any(
                e["zone"] == target.zone_index + 1 and abs(e["fire_at"] - fire_at) < tolerance
                for e in self.queue
            ):
                continue
            event = {"zone": target.zone_index + 1, "fire_at": fire_at, **asdict(target)}
            self.queue.append(event)
            queued.append(event)
        return {"stop": None, "queued": queued, "fired": fired, "cancelled": 0}

    def _fault(self, now, captured_at, brightness, result) -> str | None:
        cfg = self.config
        if captured_at is None or result is None:
            return "camera_lost"
        if now - captured_at > cfg.max_frame_age_s:
            return "stale_frame"
        if brightness is None or not cfg.min_brightness <= brightness <= cfg.max_brightness:
            return "unusable_exposure"
        return result.hold_reason

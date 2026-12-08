"""Simulation and future controller contracts. No hardware adapter is installed."""
from dataclasses import dataclass, field
from time import monotonic
from typing import Protocol


class RoverController(Protocol):
    """A physical implementation must enforce its own dead-man watchdog."""

    def move(self, direction: str, speed: float) -> None: ...
    def stop(self) -> None: ...
    def set_mode(self, mode: str) -> None: ...
    def emergency_stop(self) -> None: ...
    def telemetry(self) -> dict: ...


@dataclass
class Simulator:
    mode: str = "manual"
    latched: bool = False
    position: list = field(default_factory=lambda: [0, 0])
    direction: str = "stop"
    camera_at: float = float("-inf")
    command_until: float = float("-inf")
    linked: bool = True
    battery: float = 100
    cutoff: float = 15
    speed: float = 0

    def status(self):
        if (monotonic() >= self.command_until or not self.linked
                or self.battery <= self.cutoff or self.latched
                or (self.mode == "autonomous" and monotonic() - self.camera_at > 3)):
            self.direction = "stop"
            self.speed = 0
        return dict(source="simulation", mode=self.mode, emergency=self.latched,
                    position=self.position.copy(), direction=self.direction, speed=self.speed,
                    battery=self.battery, connected=self.linked, cutoff=self.cutoff,
                    camera_ready=monotonic() - self.camera_at <= 3, physical_actuation=False)

    def command(self, action, speed=0.25):
        if action in ("stop", "emergency", "reset", "manual", "autonomous", "camera_loss",
                      "link_loss", "link_restore", "low_battery", "battery_restore"):
            self.command_until = float("-inf")
            if action == "emergency":
                self.latched = True
            elif action == "reset":
                if not self.linked or self.battery <= self.cutoff:
                    raise ValueError("Restore link and battery before resetting")
                self.latched = False
                self.mode = "manual"
            elif action in ("manual", "autonomous"):
                self.mode = action
            elif action == "camera_loss":
                self.camera_at = float("-inf")
            elif action in ("link_loss", "link_restore"):
                self.linked = action == "link_restore"
            elif action in ("low_battery", "battery_restore"):
                self.battery = 5 if action == "low_battery" else 100
            return self.status()

        offsets = {"forward": (0, 1), "reverse": (0, -1),
                   "left": (-1, 0), "right": (1, 0)}
        if action not in offsets or not 0 < speed <= 1:
            raise ValueError("Select a valid direction and speed in (0, 1]")
        if self.latched or not self.linked or self.battery <= self.cutoff:
            raise ValueError("Movement inhibited by safety interlock")
        if self.mode == "autonomous" and monotonic() - self.camera_at > 3:
            raise ValueError("Autonomous simulation requires a recent demo frame")
        dx, dy = offsets[action]
        self.position = [round(self.position[0] + dx * speed, 2),
                         round(self.position[1] + dy * speed, 2)]
        self.command_until = monotonic() + 1
        self.direction = action
        self.speed = speed
        return self.status()

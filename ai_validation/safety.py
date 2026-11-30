"""Stop when a person, animal, or vehicle is in view.

Uses a general COCO-pretrained YOLO model (yolo11n.pt). It was not trained on this
field, so it can miss a crouching person or a partly hidden animal: it is an extra
layer, never a replacement for the hardware emergency stop.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

DEFAULT_SAFETY_MODEL = Path("weights/safety/yolo11n.pt")
# COCO names that must stop the tool. Hands and feet show up as "person".
STOP_CLASSES = {
    "person", "bicycle", "car", "motorcycle", "truck", "bird", "cat", "dog",
    "horse", "sheep", "cow",
}


@dataclass(frozen=True)
class Hazard:
    name: str
    confidence: float
    box: tuple[int, int, int, int]  # x1, y1, x2, y2 in the frame given to `check`


class SafetyDetector:
    def __init__(self, path: Path | str = DEFAULT_SAFETY_MODEL, device: str = "cpu",
                 confidence: float = 0.35, image_size: int = 640):
        from ultralytics import YOLO  # imported here so the rest works without it

        self.model = YOLO(str(path))
        names = self.model.names
        self.classes = [i for i, n in names.items() if n in STOP_CLASSES]
        if not self.classes:
            raise ValueError(f"{path} has none of the stop classes; use a COCO model")
        self.device, self.confidence, self.image_size = device, confidence, image_size

    def check(self, frame_bgr: np.ndarray) -> list[Hazard]:
        result = self.model.predict(
            frame_bgr, conf=self.confidence, imgsz=self.image_size, classes=self.classes,
            device=self.device, verbose=False,
        )[0]
        hazards = []
        for box, cls, conf in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(),
                                  result.boxes.conf.tolist()):
            hazards.append(Hazard(self.model.names[int(cls)], float(conf),
                                  tuple(int(round(v)) for v in box)))
        return hazards

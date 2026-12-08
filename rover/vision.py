"""Onion instance segmentation and crop protection in image coordinates."""
import base64
from pathlib import Path
from time import perf_counter
from typing import Protocol

import cv2
import numpy as np


class WeedDetector(Protocol):
    def predict(self, frame: np.ndarray) -> list[dict]: ...


def jpeg(frame):
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise ValueError("Could not encode frame")
    return "data:image/jpeg;base64," + base64.b64encode(encoded).decode()


def result(frame, instances, elapsed, model, source):
    annotated = frame.copy()
    mask = np.zeros(frame.shape[:2], np.uint8)
    for item in instances:
        points = np.asarray(item["polygon"], np.int32)
        if len(points) >= 3:
            cv2.fillPoly(mask, [points], 255)
        left, top, right, bottom = map(int, item["box"])
        cv2.rectangle(annotated, (left, top), (right, bottom), (70, 235, 140), 1)
        cv2.putText(annotated, f'onion {item["confidence"]:.0%}', (left, max(16, top - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, .55, (120, 255, 170), 1, cv2.LINE_AA)
    guard = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33)))
    contours, _ = cv2.findContours(guard, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    tint = annotated.copy()
    tint[mask > 0] = (68, 220, 113)
    cv2.addWeighted(tint, .35, annotated, .65, 0, annotated)
    cv2.drawContours(annotated, contours, -1, (72, 216, 245), 2)
    h, w = frame.shape[:2]
    return dict(source=source, model=model, width=w, height=h, count=len(instances),
                latency_ms=elapsed, instances=instances,
                protection=[c.reshape(-1, 2).tolist() for c in contours],
                decision="hold", reason="Validated weed targeting unavailable",
                original=jpeg(frame), annotated=jpeg(annotated))


class OnionModel:
    def __init__(self):
        self.model = None
        self.version = None
        self.size = None
        self.status = "Model not loaded"

    def load(self, path):
        self.model = self.version = self.size = None
        self.status = "Model not loaded"
        file = Path(path).expanduser()
        if file.suffix.lower() != ".pt" or not file.is_file():
            raise ValueError("Choose an existing, trusted local .pt checkpoint")
        from ultralytics import YOLO

        model = YOLO(str(file))
        if model.task != "segment" or list(model.names.values()) != ["onion"]:
            raise ValueError("Checkpoint must be an Ultralytics segmentation model with one class named onion")
        stat = file.stat()
        self.model = model
        self.size = stat.st_size
        self.version = f"{file.name} · {stat.st_size} bytes · {stat.st_mtime_ns}"
        self.status = "Model loaded"

    def predict(self, frame, settings, source):
        if self.model is None:
            raise ValueError(self.status)
        start = perf_counter()
        prediction = self.model.predict(frame, conf=settings["confidence"],
                                        imgsz=settings["image_size"],
                                        device=settings["device"] or None,
                                        verbose=False)[0]
        elapsed = round((perf_counter() - start) * 1000, 2)
        instances = []
        if prediction.masks is not None:
            for polygon, box, confidence in zip(prediction.masks.xy,
                                               prediction.boxes.xyxy.tolist(),
                                               prediction.boxes.conf.tolist()):
                instances.append(dict(label="onion", polygon=polygon.round(1).tolist(),
                                      box=box, confidence=round(confidence, 4)))
        return result(frame, instances, elapsed, self.version, source)


def sample(sequence):
    """Generate deterministic schematic frames and explicitly synthetic instances."""
    rng = np.random.default_rng(31)
    frame = rng.integers(32, 64, (540, 960, 1), dtype=np.uint8)
    frame = np.concatenate((frame // 2, frame * 3 // 4, frame), axis=2)
    instances = []
    for row in range(4):
        for column in range(6):
            x = 90 + column * 155 + int(rng.integers(-15, 16))
            y = 110 + row * 116 + int(rng.integers(-10, 11))
            outline = np.array([(x-36,y-32),(x-9,y-15),(x-22,y-72),(x+3,y-26),
                                (x+17,y-61),(x+15,y-15),(x+38,y-38),(x+12,y+7),(x-5,y+9)])
            cv2.fillPoly(frame, [outline], (45, 117 + row * 10, 68))
            if (row * 6 + column + sequence) % 5:
                low, high = outline.min(0), outline.max(0)
                instances.append(dict(label="onion", polygon=outline.tolist(),
                                      box=[*low.tolist(), *high.tolist()],
                                      confidence=round(.58 + rng.random() * .4, 2)))
    return frame, instances

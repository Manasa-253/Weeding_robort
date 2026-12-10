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


def result(frame, instances, elapsed, model, source,
           reason="Validated weed targeting unavailable", familiarity=None, weeds=None):
    annotated = frame.copy()
    if weeds:
        weed_mask = np.zeros(frame.shape[:2], np.uint8)
        for item in weeds:
            points = np.asarray(item["polygon"], np.int32)
            if len(points) >= 3:
                cv2.fillPoly(weed_mask, [points], 255)
        weed_tint = annotated.copy()
        weed_tint[weed_mask > 0] = (60, 60, 235)
        cv2.addWeighted(weed_tint, .35, annotated, .65, 0, annotated)
        outline, _ = cv2.findContours(weed_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(annotated, outline, -1, (60, 60, 235), 1, cv2.LINE_AA)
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
                weed_count=None if weeds is None else len(weeds), weeds=weeds or [],
                protection=[c.reshape(-1, 2).tolist() for c in contours],
                decision="hold", reason=reason, familiarity=familiarity,
                original=jpeg(frame), annotated=jpeg(annotated))


def _device(name):
    """Map the dashboard device setting to a PyTorch device name."""
    if not name:
        return "auto"
    return f"cuda:{name}" if name.isdigit() else name


class OnionModel:
    """Load either the project's soil/onion/weed U-Net or a one-class Ultralytics model."""

    ULTRALYTICS_NAMES = (["onion"], ["crop"])
    MIN_AREA = 60  # pixels at the U-Net's 1216-pixel model width, as in scripts/onion_video.py
    PIXEL_THRESHOLD = .5

    def __init__(self):
        self.model = None
        self.check = None
        self.kind = None
        self.device = None
        self.version = None
        self.size = None
        self.path = None
        self.status = "Model not loaded"

    def load(self, path, device=""):
        self.model = self.kind = self.device = self.version = self.size = self.path = None
        self.status = "Model not loaded"
        file = Path(path).expanduser()
        if file.suffix.lower() != ".pt" or not file.is_file():
            raise ValueError(f"Choose an existing, trusted local .pt checkpoint (not found: {file})")
        import torch

        try:
            state = torch.load(str(file), map_location="cpu", weights_only=True)
        except Exception:
            state = None
        if isinstance(state, dict) and isinstance(state.get("model"), dict):
            from ai_validation.segmentation import Segmenter

            try:
                segmenter = Segmenter(file, _device(device))
            except RuntimeError as exc:
                raise ValueError(f"Checkpoint is not a soil/onion/weed U-Net: {exc}") from exc
            self.model, self.kind, self.device = segmenter, "unet", segmenter.device
            check = file.with_name("familiarity_v2.pt")
            if check.is_file():
                from ai_validation.familiarity import FamiliarityCheck

                self.check = FamiliarityCheck.load(segmenter, check)
                self._bank = [torch.from_numpy(value).to(segmenter.device)
                              for value in (self.check.bank, self.check.mean, self.check.std)]
            # Warm up once so the first camera frame is not several times slower.
            segmenter.predict(np.zeros((360, 640, 3), np.uint8))
            if self.check is not None:
                self._familiarity()
        else:
            from ultralytics import YOLO

            model = YOLO(str(file))
            names = list(model.names.values())
            if model.task not in ("segment", "detect") or names not in self.ULTRALYTICS_NAMES:
                raise ValueError("Checkpoint must be the project's onion U-Net, or an Ultralytics "
                                 "segment/detect model with one class named onion or crop "
                                 f"(found task {model.task}, classes {names})")
            self.model, self.kind = model, model.task
        stat = file.stat()
        self.path = str(file)
        self.size = stat.st_size
        kind = {"unet": "U-Net", "segment": "YOLO segment", "detect": "YOLO detect"}[self.kind]
        self.version = f"{file.name} · {kind} · {stat.st_size} bytes · {stat.st_mtime_ns}"
        guard = " + unfamiliar-scene check" if self.check else ""
        self.status = f"Model loaded · {file.parent.name}/{file.name} ({kind}{guard})"

    def predict(self, frame, settings, source):
        if self.model is None:
            raise ValueError(self.status)
        start = perf_counter()
        extra = {}
        if self.kind == "unet":
            instances, weeds = self._unet(frame, settings["confidence"])
            extra["weeds"] = weeds
            if self.check is not None:
                score = self._familiarity()
                # Above 1 / margin the frame is less familiar than anything validation covered:
                # the same line scripts/onion_video.py uses to hold.
                extra["familiarity"] = round(score, 3) if np.isfinite(score) else None
                if not score <= 1 / self.check.margin:
                    extra["reason"] = (f"Unfamiliar scene (score {score:.2f}, limit "
                                       f"{1 / self.check.margin:.2f}): this does not look like the "
                                       "onion fields the model was trained on, so no onions are "
                                       f"reported ({len(instances)} raw regions hidden)")
                    instances = []
                    extra["weeds"] = []
        else:
            instances = self._ultralytics(frame, settings)
        elapsed = round((perf_counter() - start) * 1000, 2)
        return result(frame, instances, elapsed, self.version, source, **extra)

    def _familiarity(self):
        """FamiliarityCheck.score on the model's device with matrix-multiply distances:
        the same scores to four decimals, about 30 ms on Apple GPU instead of about 230 ms."""
        import torch
        from ai_validation.familiarity import NEIGHBOURS

        tiles = self.check.tap.tiles()
        if not len(tiles) or not np.isfinite(tiles).all():
            return float("inf")
        bank, mean, std = self._bank
        scaled = (torch.from_numpy(tiles).to(bank.device) - mean) / std
        nearest = torch.cdist(scaled, bank).topk(min(NEIGHBOURS, len(bank)), dim=1,
                                                  largest=False).values[:, -1]
        return float((nearest / np.sqrt(scaled.shape[1])).mean().cpu()) / self.check.limit

    def _unet(self, frame, minimum_confidence):
        """Return (onion instances, weed regions) in frame coordinates."""
        from ai_validation.segmentation import MODEL_WIDTH

        scaled, probabilities = self.model.predict(frame)
        label = probabilities.argmax(0)
        scale = (frame.shape[1] / scaled.shape[1], frame.shape[0] / scaled.shape[0])
        minimum = max(4, int(self.MIN_AREA * (scaled.shape[1] / MODEL_WIDTH) ** 2))
        onions, weeds = (self._regions(label, probabilities[index], index, name, scale, minimum,
                                       minimum_confidence)
                         for index, name in ((1, "onion"), (2, "weed")))
        return onions, weeds

    def _regions(self, label, probability, index, name, scale, minimum, minimum_confidence):
        mask = ((label == index) & (probability >= self.PIXEL_THRESHOLD)).astype(np.uint8)
        sx, sy = scale
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        regions = []
        for component_index in range(1, count):
            if stats[component_index, cv2.CC_STAT_AREA] < minimum:
                continue
            component = labels == component_index
            confidence = float(probability[component].mean())
            if confidence < minimum_confidence:
                continue
            contours, _ = cv2.findContours(component.astype(np.uint8), cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_SIMPLE)
            outline = cv2.approxPolyDP(max(contours, key=cv2.contourArea), 1.5, True).reshape(-1, 2)
            polygon = (outline * (sx, sy)).round(1)
            x, y, w, h = stats[component_index, :4]
            regions.append(dict(label=name, polygon=polygon.tolist(),
                                box=[round(x * sx, 1), round(y * sy, 1),
                                     round((x + w) * sx, 1), round((y + h) * sy, 1)],
                                confidence=round(confidence, 4)))
        regions.sort(key=lambda item: -item["confidence"])
        return regions

    def _ultralytics(self, frame, settings):
        device = settings["device"]
        prediction = self.model.predict(frame, conf=settings["confidence"],
                                        imgsz=settings["image_size"],
                                        device=(_device(device) if device else None),
                                        verbose=False)[0]
        boxes = prediction.boxes.xyxy.tolist()
        confidences = prediction.boxes.conf.tolist()
        if prediction.masks is not None:
            polygons = [polygon.round(1).tolist() for polygon in prediction.masks.xy]
        else:
            polygons = [[[l, t], [r, t], [r, b], [l, b]] for l, t, r, b in boxes]
        return [dict(label="onion", polygon=polygon, box=box, confidence=round(confidence, 4))
                for polygon, box, confidence in zip(polygons, boxes, confidences)]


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

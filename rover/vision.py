"""Onion instance segmentation and crop protection in image coordinates."""
import base64
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np


ONION_THRESHOLD = 0.70
ONION_FRAME = (0, 0, 255)  # BGR red, used on every page and in saved videos


def frame_onions(image, boxes):
    """Draw a red frame around each onion region, with a line width that suits the image."""
    width = max(2, round(2 * image.shape[1] / 1216))
    for box in boxes:
        left, top, right, bottom = map(int, box)
        cv2.rectangle(image, (left, top), (right, bottom), ONION_FRAME, width)


def mark_unverified(image, regions):
    """Label a frame whose onion regions come from an unfamiliar scene and may be wrong."""
    scale = image.shape[1] / 1216
    bar = max(16, int(36 * scale))
    cv2.rectangle(image, (0, 0), (image.shape[1], bar), (25, 25, 25), -1)
    cv2.putText(image, f"UNVERIFIED: unfamiliar scene, {regions} regions may not be onion",
                (int(10 * scale), int(bar * .7)), cv2.FONT_HERSHEY_SIMPLEX, .65 * scale,
                (0, 140, 255), max(1, round(2 * scale)), cv2.LINE_AA)


def region_boxes(mask, minimum=1):
    """Boxes (left, top, right, bottom) of connected regions of at least `minimum` pixels."""
    stats = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)[2]
    return [(x, y, x + w, y + h) for x, y, w, h, area in stats[1:] if area >= minimum]


def jpeg(frame):
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise ValueError("Could not encode frame")
    return "data:image/jpeg;base64," + base64.b64encode(encoded).decode()


def result(frame, instances, elapsed, model, source,
           reason="Onion monitoring only", familiarity=None, onion_mask=None, protect_mask=None,
           withheld=False, unverified=()):
    """`instances` are accepted onions. `unverified` ones are drawn and labelled only: they are
    never counted, listed as detections or given a protection zone."""
    drawn = [*instances, *unverified]
    annotated = frame.copy()
    mask = np.zeros(frame.shape[:2], np.uint8)
    for item in drawn:
        points = np.asarray(item["polygon"], np.int32)
        if len(points) >= 3:
            cv2.fillPoly(mask, [points], 255)
    if onion_mask is not None:
        # Preserve non-onion holes inside the outer contour.
        mask = cv2.resize(onion_mask, frame.shape[1::-1], interpolation=cv2.INTER_NEAREST)
    protect = np.zeros_like(mask) if withheld else mask
    if protect_mask is not None:
        # Wider than the display: includes onion pixels too uncertain to highlight.
        protect = mask | cv2.resize(protect_mask, frame.shape[1::-1], interpolation=cv2.INTER_NEAREST)
    guard = cv2.dilate(protect, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33)))
    contours, _ = cv2.findContours(guard, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    tint = annotated.copy()
    tint[mask > 0] = (68, 220, 113)
    cv2.addWeighted(tint, .35, annotated, .65, 0, annotated)
    # Frames and labels go on after the tint, so they keep their full colour.
    frame_onions(annotated, [item["box"] for item in drawn])
    for item in drawn:
        left, top = map(int, item["box"][:2])
        cv2.putText(annotated, f'onion {item["confidence"]:.0%}', (left, max(16, top - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, .55, (120, 255, 170), 1, cv2.LINE_AA)
    if withheld:
        mark_unverified(annotated, len(unverified))
    h, w = frame.shape[:2]
    return dict(source=source, model=model, width=w, height=h, count=len(instances),
                latency_ms=elapsed, instances=instances,
                weed_count=0, weeds=[],
                protection=[c.reshape(-1, 2).tolist() for c in contours],
                decision="hold", withheld=withheld, unverified=len(unverified), reason=reason, familiarity=familiarity,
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
    PIXEL_THRESHOLD = ONION_THRESHOLD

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
            instances, mask, possible = self._unet(frame, settings["confidence"])
            extra["onion_mask"], extra["protect_mask"] = mask, possible
            if self.check is not None:
                score = self._familiarity()
                # Above 1 / margin the frame is less familiar than anything validation covered:
                # the same line scripts/onion_video.py uses to hold.
                extra["familiarity"] = round(score, 3) if np.isfinite(score) else None
                if not score <= 1 / self.check.margin:
                    extra["withheld"] = True
                    extra["reason"] = (f"Unfamiliar scene (score {score:.2f}, limit "
                                       f"{1 / self.check.margin:.2f}): this does not look like the "
                                       "onion fields the model was trained on. "
                                       f"{len(instances)} unverified regions are framed in red "
                                       "but not counted; they may not be onion")
                    extra["unverified"], instances = instances, []
                    extra["protect_mask"] = None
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
        """Return frame-space onion regions, their model-space mask, and a protection mask.

        The protection mask keeps every pixel where onion is the most likely class, with no
        confidence or size filter, the same rule rover/review.py uses for its guard.
        """
        from ai_validation.segmentation import MODEL_WIDTH

        scaled, probabilities = self.model.predict(frame)
        label = probabilities.argmax(0)
        scale = (frame.shape[1] / scaled.shape[1], frame.shape[0] / scaled.shape[0])
        minimum = max(4, int(self.MIN_AREA * (scaled.shape[1] / MODEL_WIDTH) ** 2))
        probability = probabilities[1]
        mask = ((label == 1) & (probability >= self.PIXEL_THRESHOLD)).astype(np.uint8)
        regions, kept = self._regions(mask, probability, scale, minimum, minimum_confidence)
        return regions, kept, (label == 1).astype(np.uint8) * 255

    def _regions(self, mask, probability, scale, minimum, minimum_confidence):
        sx, sy = scale
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        keep = np.zeros(count, np.uint8)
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
            keep[component_index] = 255
            regions.append(dict(label="onion", polygon=polygon.tolist(),
                                box=[round(x * sx, 1), round(y * sy, 1),
                                     round((x + w) * sx, 1), round((y + h) * sy, 1)],
                                confidence=round(confidence, 4)))
        regions.sort(key=lambda item: -item["confidence"])
        return regions, keep[labels]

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

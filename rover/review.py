"""Sequential field review. Only the three-class project network supplies masks."""
import base64
import tempfile
from time import perf_counter
from uuid import uuid4

import cv2
import numpy as np

from rover.vision import frame_onions, jpeg, mark_unverified, region_boxes


def png(mask):
    return "data:image/png;base64," + base64.b64encode(cv2.imencode(".png", mask)[1]).decode()


def analyze(model, frame, confidence, margin):
    from rover.decisions import assess

    if model.kind != "unet":
        raise ValueError("Select a soil/onion/weed U-Net in Settings. Weed identification pending.")
    start = perf_counter()
    _, scores = model.model.predict(frame)
    familiar = model.check is None or model._familiarity() <= 1 / model.check.margin
    elapsed = round(1000 * (perf_counter() - start), 2)
    labels = scores.argmax(0)
    size = frame.shape[1::-1]

    def layer(index, allowed=familiar):
        selected = (labels == index) & (scores[index] >= max(.70, confidence)) & allowed
        return cv2.resize(selected.astype(np.uint8) * 255, size, interpolation=cv2.INTER_NEAREST)

    crop = layer(1)
    weed = layer(2)
    # Protect even low-confidence crop winners omitted from the visible layer.
    possible = cv2.resize(((labels == 1) & familiar).astype(np.uint8)*255, size,
                          interpolation=cv2.INTER_NEAREST)
    guard, targets, rejected = assess(possible, weed, margin, model.check is not None)
    image = frame.copy()
    counts = []
    for index, mask, color in [(1, crop, (85, 225, 80)), (2, weed, (0, 140, 255))]:
        image[mask > 0] = color
        n, components, stats, _ = cv2.connectedComponentsWithStats(mask)
        counts.append(n - 1)
        values = cv2.resize(scores[index], size, interpolation=cv2.INTER_NEAREST)
        sums = np.bincount(components.ravel(), weights=values.ravel())
        for i in np.argsort(-stats[:, 4]):
            if i and stats[i, 4] >= 100:
                x, y, _, _, area = stats[i]
                cv2.putText(image, f"{sums[i]/area:.0%}", (x, max(14, y)),
                            cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.addWeighted(image, .62, frame, .38, 0, image)
    contours = cv2.findContours(guard, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
    cv2.drawContours(image, contours, -1, (255, 225, 30), 1)
    boxes = region_boxes(crop, 100)
    if not familiar:
        # Shown for inspection only: the crop mask, guard, counts and targets stay empty.
        unverified = layer(1, True)
        boxes = region_boxes(unverified, 100)
        image[unverified > 0] = (.38 * image[unverified > 0] + .62 * np.array((85, 225, 80))).astype(np.uint8)
    frame_onions(image, boxes)
    if not familiar:
        mark_unverified(image, len(boxes))
    for point in targets:
        cv2.drawMarker(image, point, (0, 240, 255), cv2.MARKER_CROSS, 13, 2)
    return dict(original=jpeg(frame), overlay=jpeg(image), crop=png(crop), weed=png(weed),
                guard=png(guard), counts=counts, targets=targets, rejected=rejected,
                latency=elapsed, withheld=not familiar, checked=model.check is not None,
                model=model.version)


class Review:
    """One local decoder per console, serialized by Operations.lock."""
    def __init__(self, raw, video, margin):
        if not 0 <= margin <= 200:
            raise ValueError("Margin must be 0–200 pixels")
        self.margin = margin
        self.token = uuid4().hex
        self.index = 0
        self.total = 1
        self.fps = 0
        self.file = self.capture = None
        if video:
            self.file = tempfile.NamedTemporaryFile(suffix=".mp4")
            self.file.write(raw)
            self.file.flush()
            self.capture = cv2.VideoCapture(self.file.name)
            if not self.capture.isOpened():
                self.close()
                raise ValueError("Cannot open video")
            self.total = int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT))
            self.fps = self.capture.get(cv2.CAP_PROP_FPS)
        else:
            self.image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)

    def close(self):
        if self.capture is not None:
            self.capture.release()
            self.file.close()

    def next_frame(self, model, confidence):
        frame = self.capture.read()[1] if self.capture is not None else self.image
        if frame is None:
            if not self.index or self.index < self.total:
                raise ValueError("Could not decode frame")
            return dict(done=True)
        data = analyze(model, frame, confidence, self.margin)
        self.index += 1
        return dict(data, token=self.token, index=self.index, total=self.total,
                    fps=self.fps, done=self.capture is None)

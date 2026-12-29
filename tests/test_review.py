import base64
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from rover.decisions import assess
from rover.review import Review, analyze


def test_whole_region_rejected_and_point_inside_irregular_mask():
    crop = np.zeros((80, 80), np.uint8)
    crop[10:30, 10:30] = 255
    weed = np.zeros_like(crop)
    weed[10:25, 33:70] = 255
    weed[40:70, 40:70] = 255
    weed[45:65, 45:65] = 0
    guard, targets, rejected = assess(crop, weed, 4, True)
    assert rejected == 1 and len(targets) == 1
    x, y = targets[0]
    assert weed[y, x] and y >= 40 and not guard[y, x]
    assert len(assess(crop, weed, 0, True)[1]) == 2
    assert not assess(crop, weed, 0, False)[1]
    assert not assess(crop*0, weed, 0, True)[1]


def test_review_masks_and_withholding():
    image = np.zeros((80, 80, 3), np.uint8)
    scores = np.zeros((3, 80, 80), np.float32)
    scores[1, :, :20] = .95
    scores[2, :, 50:] = .92
    model = SimpleNamespace(kind="unet", version="fixture", check=SimpleNamespace(margin=1),
                            _familiarity=lambda: .5, model=SimpleNamespace(predict=lambda f: (f, scores)))
    result = analyze(model, image, .35, 8)
    assert result["counts"] == [1, 1] and len(result["targets"]) == 1
    for index, key in enumerate(("crop", "weed"), 1):
        data = base64.b64decode(result[key].split(",")[1])
        mask = cv2.imdecode(np.frombuffer(data, np.uint8), 0)
        assert np.array_equal(mask > 0, scores[index] > 0)
    model._familiarity = lambda: 2
    hidden = analyze(model, image, .35, 8)
    assert hidden["withheld"] and hidden["counts"] == [0, 0] and not hidden["targets"]
    for key in ("crop", "weed", "guard"):
        data = base64.b64decode(hidden[key].split(",")[1])
        assert not cv2.imdecode(np.frombuffer(data, np.uint8), 0).any()
    drawn = cv2.imdecode(np.frombuffer(base64.b64decode(hidden["overlay"].split(",")[1]), np.uint8), 1)
    assert drawn[60, 10].max() > 60 and drawn[60, 65].max() < 20  # onion drawn, weed not
    model.kind = "detect"
    with pytest.raises(ValueError):
        analyze(model, image, .35, 8)


def test_video_order_and_end(tmp_path, monkeypatch):
    path = str(tmp_path / "test.mp4")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 10, (80, 80))
    for value in (10, 100, 200):
        writer.write(np.full((80, 80, 3), value, np.uint8))
    writer.release()
    monkeypatch.setattr("rover.review.analyze", lambda m, f, c, d: dict(mean=f.mean()))
    with open(path, "rb") as stream:
        review = Review(stream.read(), True, 12)
    try:
        frames = [review.next_frame(None, .35) for _ in range(3)]
        assert [f["index"] for f in frames] == [1, 2, 3]
        assert frames[0]["mean"] < frames[1]["mean"] < frames[2]["mean"]
        assert review.next_frame(None, .35)["done"]
    finally:
        review.close()

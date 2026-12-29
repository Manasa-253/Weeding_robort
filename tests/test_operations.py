import io
import json
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
import pytest

from rover.api import Operations


class Request:
    def __init__(self, data=None, kind="application/json"):
        raw = data if isinstance(data, bytes) else json.dumps(data or {}).encode()
        self.headers = {"Content-Type": kind, "Content-Length": str(len(raw))}
        self.rfile = io.BytesIO(raw)
        self.status = self.body = None

    def send(self, status, body, kind):
        self.status, self.body = status, body

    def send_json(self, status, body):
        self.send(status, body, "application/json")


@pytest.fixture
def ops(tmp_path, monkeypatch):
    monkeypatch.setenv("ROVER_DB", str(tmp_path / "rover.db"))
    monkeypatch.delenv("ROVER_MODEL", raising=False)
    monkeypatch.delenv("ROVER_EVALUATION", raising=False)
    monkeypatch.setattr("rover.api.DEFAULT_MODELS", ())
    return Operations()


def call(ops, path, data=None, kind="application/json", post=None):
    request = Request(data, kind)
    url = urlparse("/api/ops/" + path)
    ops.dispatch(request, url, parse_qs(url.query), data is not None if post is None else post)
    return request.status, request.body


def test_capture_session_report_and_persistence(ops):
    status, session = call(ops, "session", {"name": "Demo field", "length": 10,
                                             "width": 12, "source": "simulation"})
    assert status == 200
    assert call(ops, "session", {"name": "Second field", "length": 10,
                                "width": 12, "source": "observed"})[0] == 400
    status, frame = call(ops, "infer?source=simulation", {})
    assert status == 200 and frame["count"] > 0
    assert frame["original"].startswith("data:image/jpeg;base64,")
    assert frame["protection"] and frame["decision"] == "hold"
    assert frame["latency_ms"] is None
    assert call(ops, "capture", {"token": -1})[0] == 400
    status, saved = call(ops, "capture", {"token": frame["token"]})
    assert status == 200
    assert call(ops, "end", {})[0] == 200
    reopened = Operations()
    assert call(reopened, f"capture?id={saved['id']}")[1] == frame
    assert call(reopened, "history?source=camera")[1] == []
    assert b"Synthetic polygons" in call(reopened, "csv?source=simulation")[1]
    report = call(reopened, f"report?session={session['id']}")[1]
    assert report["sessions"][0]["ended"]
    assert report["detections"][0]["id"] == saved["id"]


def test_model_missing_and_artifacts(ops, tmp_path):
    assert call(ops, "status")[1]["model"] == "Model not loaded"
    assert call(ops, "infer?source=image", b"invalid", "image/jpeg")[0] == 400
    frame = cv2.imencode(".png", np.zeros((32, 32, 3), np.uint8))[1].tobytes()
    assert call(ops, "infer", frame, "image/png") == (400, {"error": "Model not loaded"})
    assert call(ops, "settings", {**ops.settings, "weights": "missing.pt"})[0] == 400
    assert not call(ops, "settings")[1]["settings"]["weights"]
    assert call(ops, "evaluation")[1] == {}
    (tmp_path / "results.csv").write_text("epoch,metrics/mAP50(M)\n1,0.43\n")
    (tmp_path / "test_metrics.json").write_text('{"mask_mAP50": 0.41}')
    assert call(ops, "settings", {**ops.settings, "evaluation": str(tmp_path)})[0] == 200
    evaluation = call(ops, "evaluation")[1]
    assert evaluation["validation"]["metrics/mAP50(M)"] == .43
    assert evaluation["test"]["mask_mAP50"] == .41


def test_unet_checkpoint_detects_onion_regions(ops, tmp_path):
    import torch

    from ai_validation.segmentation import CropWeedNet

    net = CropWeedNet()
    torch.nn.init.zeros_(net.head.weight)
    with torch.no_grad():
        net.head.bias.copy_(torch.tensor([0., 5., 0.]))  # every pixel is onion
    torch.save({"model": net.state_dict()}, tmp_path / "best.pt")
    weights = str(tmp_path / "best.pt")
    assert call(ops, "settings", {**ops.settings, "weights": weights, "device": "cpu"})[0] == 200
    assert "U-Net" in call(ops, "status")[1]["model"]
    frame = cv2.imencode(".png", np.full((96, 128, 3), 90, np.uint8))[1].tobytes()
    status, output = call(ops, "infer?source=camera", frame, "image/png")
    assert status == 200 and output["count"] == 1
    assert output["instances"][0]["confidence"] > .9
    assert output["instances"][0]["box"][2] <= 128 and output["protection"]
    assert output["weed_count"] == 0 and output["weeds"] == []
    assert call(ops, "evaluation")[1] == {}
    (tmp_path / "train.json").write_text(json.dumps({
        "images": {"lincoln": {"train": 12, "test": 4}},
        "history": [{"step": 250, "loss": 1.4}, {"step": 500, "loss": 1.2}],
        "test": {"new": {"lincoln": {"onion_iou": .33, "weed_iou": .53}}}}))
    evaluation = call(ops, "evaluation")[1]
    assert evaluation["kind"] == "unet" and evaluation["validation"]["onion_iou"] == .33
    assert evaluation["test"]["lincoln weed_iou (this model)"] == .53
    assert [row["step"] for row in evaluation["history"]] == [250, 500]


def test_simulation_interlocks(ops, monkeypatch):
    clock = [100]
    monkeypatch.setattr("rover.control.monotonic", lambda: clock[0])
    monkeypatch.setattr("rover.api.monotonic", lambda: clock[0])

    def command(name):
        return call(ops, "command", {"action": name})

    assert call(ops, "status")[1]["rover"]["direction"] == "stop"
    assert command("autonomous")[0] == 200
    assert command("step")[0] == 400
    assert call(ops, "infer?source=simulation", {})[0] == 200
    assert command("step")[1]["direction"] == "forward"
    assert command("forward")[0] == 400
    assert command("camera_loss")[1]["direction"] == "stop"
    assert command("step")[0] == 400
    command("manual")
    assert command("forward")[1]["direction"] == "forward"
    clock[0] += 2
    assert call(ops, "status")[1]["rover"]["direction"] == "stop"
    assert command("emergency")[1]["emergency"]
    assert command("forward")[0] == 400
    command("link_loss")
    assert command("reset")[0] == 400
    command("link_restore")
    command("low_battery")
    assert command("reset")[0] == 400
    command("battery_restore")
    assert command("reset")[1]["mode"] == "manual"
    assert command("forward")[1]["direction"] == "forward"


def test_coco_converter_retains_negative_images(tmp_path):
    from scripts.prepare_onion_foliage import SPLITS, prepare

    images = tmp_path / "images"
    images.mkdir()
    for number, (split, annotation) in enumerate(SPLITS.items()):
        name = f"{split}.jpg"
        (images / name).write_bytes(b"fixture")
        coco = {"categories": [{"id": 7, "name": "green onion"}],
                "images": [{"id": number, "file_name": name, "width": 100, "height": 100}],
                "annotations": [{"category_id": 7, "image_id": number,
                                 "segmentation": [[1, 2, 20, 30, 50, 10]]}] if number == 0 else []}
        (tmp_path / annotation).write_text(json.dumps(coco))
    output = tmp_path / "yolo"
    assert prepare(images, tmp_path, output, 7) == 3
    assert (output / "labels/train/0_train.txt").read_text().startswith("0 0.01000000")
    assert (output / "labels/test/2_test.txt").read_text() == ""


def test_onion_filter_rejects_weeds_and_preserves_holes():
    from types import SimpleNamespace
    from rover.vision import OnionModel

    frame = np.zeros((96, 128, 3), np.uint8)
    scores = np.zeros((3, 96, 128), np.float32)
    scores[2] = 1
    model = OnionModel()
    model.kind = "unet"
    model.model = SimpleNamespace(predict=lambda image: (image, scores))
    settings = {"confidence": .32}
    empty = model.predict(frame, settings, "camera")
    assert empty["count"] == 0 and empty["original"] == empty["annotated"]
    scores[:, 10:80, 10:80] = np.array([.05, .9, .05])[:, None, None]
    scores[:, 30:60, 30:60] = np.array([0, 0, 1])[:, None, None]
    scores[:, 10:80, 90:120] = np.array([.2, .65, .15])[:, None, None]
    regions, mask, possible = model._unet(frame, .32)
    assert len(regions) == 1 and regions[0]["label"] == "onion"
    assert mask[20, 20] and not mask[45, 45] and not mask[20, 100]
    # The .65 plant is too uncertain to show, but it must still be protected.
    assert possible[20, 100] and not possible[45, 45]
    shown = model.predict(frame, settings, "camera")
    guard = np.zeros(frame.shape[:2], np.uint8)
    cv2.fillPoly(guard, [np.array(c, np.int32) for c in shown["protection"]], 1)
    assert shown["count"] == 1 and guard[20, 20] and guard[20, 100]
    model.check = SimpleNamespace(margin=1.15)
    model._familiarity = lambda: 1.5
    hidden = model.predict(frame, settings, "camera")
    assert hidden["withheld"] and hidden["count"] == 0 and not hidden["instances"]
    assert not hidden["protection"] and hidden["unverified"] == 1
    # The unverified region is still drawn, with its label.
    assert hidden["original"] != hidden["annotated"] and "unverified" in hidden["reason"]


def test_onions_get_a_red_frame_on_every_page():
    from ai_validation.frame_checks import FrameDecision
    from rover.vision import ONION_FRAME, frame_onions, region_boxes
    from scripts.onion_video import overlay

    mask = np.zeros((300, 400), bool)
    mask[150:200, 100:180] = True
    assert region_boxes(mask) == [(100, 150, 180, 200)]
    assert region_boxes(mask, 5000) == []
    frame = np.full((300, 400, 3), 90, np.uint8)
    video = overlay(frame, mask, "t", FrameDecision("HOLD"))
    page = frame.copy()
    frame_onions(page, region_boxes(mask))
    for image in (video, page):
        assert tuple(image[150, 140]) == ONION_FRAME and tuple(image[175, 100]) == ONION_FRAME
    plain = overlay(frame, np.zeros_like(mask), "t", FrameDecision("HOLD"))
    assert not (plain == ONION_FRAME).all(2).any()

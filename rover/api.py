"""Operations API mounted on the existing loopback server."""
import csv
from collections import OrderedDict
import json
import math
import os
import re
from pathlib import Path
from threading import RLock
from time import monotonic
from uuid import uuid4

import cv2
import numpy as np

from rover.control import Simulator
from rover.storage import Store, now
from rover.vision import OnionModel, result, sample

# Used when no checkpoint is configured. The Lincoln model is the more accurate one on top-down
# views like the Lincoln photos. Elsewhere it finds few onions, and its scene check hides them.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODELS = ("weights/crop_weed/lincoln_fold4/best.pt", "runs/onion/onion_safe/best.pt",
                  "runs/onion/all_footage/best.pt")

DEFAULTS = dict(weights="", evaluation="", confidence=.35, image_size=640, device="",
                camera="", width=1280, height=720, fps=15, battery_cutoff=15,
                log_errors=True, controller_notes="")


class Operations:
    def __init__(self):
        self.lock = RLock()
        self.sim_lock = RLock()
        self.store = Store(os.environ.get("ROVER_DB", "runs/operations/rover.sqlite3"))
        self.settings = {**DEFAULTS, "weights": os.environ.get("ROVER_MODEL", ""),
                         "evaluation": os.environ.get("ROVER_EVALUATION", ""), **self.store.settings()}
        self.model = OnionModel()
        self.sim = Simulator(cutoff=self.settings["battery_cutoff"])
        self.frames = OrderedDict()
        self.last_inference = None
        self.sequence = 0
        self.review = None
        weights = self.settings["weights"] or self.default_weights()
        if weights:
            try:
                self.model.load(weights, self.settings["device"])
            except Exception as exc:
                self.model.status = f"Model failed to load: {exc}"[:300]
                self.error(exc)

    @staticmethod
    def default_weights():
        return next((str(PROJECT_ROOT / path) for path in DEFAULT_MODELS
                     if (PROJECT_ROOT / path).is_file()), "")

    def error(self, exc):
        if self.settings["log_errors"]:
            self.store.event("error", str(exc)[:500])

    def configure(self, data):
        if set(data) != set(DEFAULTS):
            raise ValueError("Submit all supported settings")
        for key, lo, hi in (("confidence", .01, 1), ("image_size", 128, 1536),
                            ("width", 160, 3840), ("height", 120, 2160),
                            ("fps", 1, 60), ("battery_cutoff", 1, 99)):
            value = data[key]
            kind = (int, float) if key == "confidence" else (int,)
            if type(value) not in kind or not lo <= value <= hi:
                raise ValueError(f"{key} must be between {lo} and {hi}")
        if data["image_size"] % 32:
            raise ValueError("Image size must be a multiple of 32")
        for key in ("weights", "evaluation", "camera", "device", "controller_notes"):
            if not isinstance(data[key], str) or len(data[key]) > 1024 or "\0" in data[key]:
                raise ValueError(f"Invalid {key}")
        if not re.fullmatch(r"(cpu|mps|cuda(?::[0-9]+)?|[0-9]+)?", data["device"]):
            raise ValueError("Device must be auto (blank), cpu, mps, cuda or a GPU index")
        if type(data["log_errors"]) is not bool:
            raise ValueError("Invalid logging setting")
        candidate = self.model
        if (data["weights"] != self.settings["weights"] or data["device"] != self.settings["device"]
                or self.model.model is None):
            candidate = OnionModel()
            weights = data["weights"] or self.default_weights()
            if weights:
                candidate.load(weights, data["device"])
        if self.review:
            self.review.close()
            self.review = None
        self.store.configure(data)
        self.settings = data
        self.model = candidate
        with self.sim_lock:
            self.sim.cutoff = data["battery_cutoff"]
            self.sim.status()
        self.store.event("settings", "Settings saved")

    def evaluate(self):
        path = self.settings["evaluation"]
        if not path:
            return self.evaluate_unet()
        file = Path(path).expanduser()
        if file.is_dir():
            file = file / "results.csv"
        if file.name != "results.csv" or not file.is_file() or file.stat().st_size > 5_000_000:
            raise ValueError("Select an Ultralytics results.csv or its run directory")
        history = []
        with file.open(newline="") as handle:
            for row in csv.DictReader(handle):
                epoch = {}
                for key, value in row.items():
                    if key and value:
                        try:
                            number = float(value)
                        except ValueError:
                            continue
                        if math.isfinite(number):
                            epoch[key.strip()] = number
                if epoch:
                    history.append(epoch)
        test = None
        artifact = file.with_name("test_metrics.json")
        if artifact.is_file() and artifact.stat().st_size <= 100_000:
            candidate = json.loads(artifact.read_text())
            if not isinstance(candidate, dict):
                raise ValueError("test_metrics.json must contain an object of numeric test metrics")
            test = {key: value for key, value in candidate.items()
                    if type(value) in (float, int) and math.isfinite(value)}
        matrix = file.with_name("confusion_matrix.png")
        return dict(validation=history[-1] if history else {}, history=history[-300:],
                    matrix=matrix.is_file() and matrix.stat().st_size <= 5_000_000,
                    artifact=str(file), test=test)

    def infer(self, source, raw):
        if source == "simulation":
            frame, instances = sample(self.sequence)
            self.sequence += 1
            instances = [i for i in instances if i["confidence"] >= self.settings["confidence"]]
            output = result(frame, instances, None, "Synthetic polygons", source)
            with self.sim_lock:
                self.sim.camera_at = monotonic()
        elif source in ("image", "video", "camera"):
            if not raw:
                raise ValueError("Supply a JPEG or PNG frame")
            try:
                frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            except cv2.error:
                frame = None
            if frame is None or min(frame.shape[:2]) < 32:
                raise ValueError("Could not decode image of at least 32 × 32 pixels")
            output = self.model.predict(frame, self.settings, source)
            self.last_inference = now()
        else:
            raise ValueError("Unknown frame source")
        output["timestamp"] = now()
        output["token"] = uuid4().hex
        self.frames[output["token"]] = output
        if len(self.frames) > 3:
            self.frames.popitem(last=False)
        return output

    def evaluate_unet(self):
        """Report the loaded U-Net's own train.json: held-out test scores and training loss."""
        if self.model.kind != "unet" or not self.model.path:
            return {}
        file = Path(self.model.path).with_name("train.json")
        if not file.is_file() or file.stat().st_size > 5_000_000:
            return {}
        record = json.loads(file.read_text())
        if not isinstance(record, dict):
            return {}

        def numbers(value):
            return {key: item for key, item in (value or {}).items()
                    if type(item) in (float, int) and math.isfinite(item)}

        test = {}
        for model, sources in (record.get("test") or {}).items():
            for source, scores in (sources or {}).items():
                label = "this model" if model == "new" else "starting model" if model == "old" else model
                test.update({f"{source} {key} ({label})": value for key, value in numbers(scores).items()})
        mine = numbers(((record.get("test") or {}).get("new") or {}).get("lincoln"))
        images = {source: numbers(split) for source, split in (record.get("images") or {}).items()}
        return dict(kind="unet", artifact=str(file), validation=mine,
                    history=[numbers(row) for row in (record.get("history") or [])][-300:],
                    test=test or None, images=images, matrix=False)

    def get(self, handler, route, query):
        if route == "overview":
            return self.store.overview()
        if route == "status":
            return dict(model=self.model.status, version=self.model.version, model_bytes=self.model.size,
                        model_ready=self.model.model is not None, active_weights=self.model.path,
                        rover=self.sim.status(),
                        last_inference=self.last_inference)
        if route == "settings":
            return dict(settings=self.settings, storage=str(self.store.path))
        if route == "history":
            return self.store.report(query)
        if route == "capture":
            return self.store.capture_detail(int(query.get("id", ["0"])[0]))
        if route == "evaluation":
            return self.evaluate()
        if route == "matrix" and self.evaluate().get("matrix"):
            path = Path(self.evaluate()["artifact"]).with_name("confusion_matrix.png")
            return handler.send(200, path.read_bytes(), "image/png")
        if route == "report":
            report = self.store.overview()
            session = int(query.get("session", ["0"])[0])
            report["sessions"] = [item for item in report["sessions"] if item["id"] == session]
            with self.store.connect() as db:
                report["events"] = [dict(row) for row in db.execute(
                    "SELECT * FROM events WHERE session_id=? ORDER BY id", (session,))]
            report["movement"] = [item for item in report["events"] if item["kind"] == "movement"]
            report["detections"] = self.store.report({"session": [str(session)]}, -1)
            report.pop("totals")
            return report
        if route == "csv":
            return handler.send(200, self.store.csv(query).encode(), "text/csv; charset=utf-8")
        return self.missing(handler)

    def post(self, handler, route, query, raw):
        if route == "review":
            from rover.review import Review

            token = query.get("token", [""])[0]
            if raw:
                if self.review:
                    self.review.close()
                self.review = None
                self.review = Review(raw, query.get("video") == ["1"],
                                     int(query.get("margin", ["16"])[0]))
            elif not self.review or self.review.token != token:
                raise ValueError("Review expired. Restart analysis.")
            try:
                output = self.review.next_frame(self.model, self.settings["confidence"])
            except Exception:
                self.review.close()
                self.review = None
                raise
            if output["done"]:
                self.review.close()
                self.review = None
            return output
        if route == "infer":
            return self.infer(query.get("source", ["image"])[0], raw)
        data = json.loads(raw or b"{}")
        if not isinstance(data, dict):
            raise ValueError("Expected a JSON object")
        if route == "settings":
            self.configure(data)
        elif route == "capture":
            token = data.get("token")
            if not isinstance(token, str) or token not in self.frames:
                raise ValueError("Frame expired. Capture the latest frame")
            return {"id": self.store.capture(self.frames[token])}
        elif route == "session":
            name, width, length, source = (data.get(key) for key in ("name", "width", "length", "source"))
            if not isinstance(name, str) or not 0 < len(name.strip()) <= 120:
                raise ValueError("Enter a field name of 1–120 characters")
            if any(type(v) not in (float, int) or not 0 < v <= 100000 for v in (width, length)):
                raise ValueError("Dimensions must be positive and at most 100,000 m")
            if source not in ("observed", "simulation"):
                raise ValueError("Choose observed or simulation")
            with self.sim_lock:
                id_ = self.store.session(name.strip(), width, length, source)
                if source == "simulation":
                    self.sim.command("stop")
                    self.sim.position = [0, 0]
            return {"id": id_}
        elif route == "end":
            self.store.end()
        elif route == "command":
            action, speed = data.get("action"), data.get("speed", .25)
            if not isinstance(action, str) or type(speed) not in (int, float):
                raise ValueError("Invalid simulator command")
            if action == "step":
                if self.sim.mode != "autonomous":
                    raise ValueError("Select Autonomous to run a simulated route step")
                action = "forward"
            elif action in ("forward", "reverse", "left", "right") and self.sim.mode != "manual":
                raise ValueError("Switch to Manual to override the autonomous simulation")
            state = self.sim.command(action, speed)
            self.store.event("movement" if action in ("forward", "reverse", "left", "right")
                             else "rover", action.replace("_", " "), "simulation", state)
            return state
        elif route == "camera":
            state = data.get("state")
            if state not in ("connected", "disconnected", "error"):
                raise ValueError("Unknown camera state")
            self.store.event("camera", state, "observed")
        else:
            return self.missing(handler)
        return {"ok": True}

    @staticmethod
    def missing(handler):
        handler.send_json(404, {"error": "Unknown operations endpoint"})

    def dispatch(self, handler, url, query, post=False):
        route = url.path.removeprefix("/api/ops/")
        if post:
            kind = handler.headers.get("Content-Type", "").split(";")[0]
            if route == "review":
                if kind != "application/octet-stream":
                    return handler.send_json(415, {"error": "Expected binary media"})
            elif kind not in (("image/jpeg", "image/png", "application/json") if route == "infer" else ("application/json",)):
                return handler.send_json(415, {"error": "Unsupported content type"})
            origin = handler.headers.get("Origin")
            if origin and origin != "http://" + handler.headers.get("Host", ""):
                return handler.send_json(403, {"error": "Use the local dashboard"})
            length = handler.headers.get("Content-Length", "")
            maximum = 25_000_000 if route == "infer" else 16_384
            if route == "review":
                maximum = 256_000_000
            if not length.isdigit() or int(length) > maximum:
                return handler.send_json(413, {"error": "Request exceeds size limit"})
            raw = handler.rfile.read(int(length))
        try:
            lock = self.sim_lock if route in ("status", "command") else self.lock
            with lock:
                response = self.post(handler, route, query, raw) if post else self.get(handler, route, query)
            if response is not None:
                handler.send_json(200, response)
        except (ValueError, OSError, ImportError, RuntimeError) as exc:
            if route in ("infer", "settings", "evaluation"):
                self.error(exc)
            handler.send_json(400, {"error": str(exc)})
        except Exception as exc:
            self.error(exc)
            handler.send_json(500, {"error": "Operation failed. See system activity or the server log"})
            handler.log_error("operations failed: %r", exc)

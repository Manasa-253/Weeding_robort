"""Video lab: queue uploaded clips through scripts.onion_video and serve the results.

Used by scripts.serve. Each clip is one job folder under runs/video_lab/ID with the
upload, job.json, onion.mp4 (annotated) and frames.csv. One clip runs at a time, in a
separate process, so a bad video cannot take the web server down.
"""

from __future__ import annotations

import csv
import json
import re
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

import cv2

LAB = Path("runs/video_lab")
VIDEO_TYPES = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}
MAX_VIDEO_BYTES = 1_000_000_000
MODELS = {  # name shown in the page -> model folder; the page selects the first one
    "Lincoln (default)": Path("weights/crop_weed/lincoln_fold4"),
    "onion-safe": Path("runs/onion/onion_safe"),
    "final (draft weeds)": Path("runs/onion/all_footage"),
}


def available_models() -> dict[str, Path]:
    return {name: path for name, path in MODELS.items() if (path / "best.pt").exists()}


def safe_name(name: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).name).strip("._") or "clip"
    return stem[:80]


class VideoLab:
    def __init__(self, root: Path = LAB, python: str = sys.executable):
        self.root, self.python = root, python
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.queue: list[str] = []
        self.wake = threading.Event()
        for job in self.jobs():  # a restart loses running work: mark it, don't hide it
            if job["status"] in ("queued", "running"):
                self._update(job["id"], status="failed", error="server restarted before it finished")
        threading.Thread(target=self._worker, daemon=True).start()

    # ---- jobs on disk -------------------------------------------------------
    def _job_path(self, job_id: str) -> Path:
        if not re.fullmatch(r"[0-9a-f]{12}", job_id):
            raise KeyError(job_id)
        return self.root / job_id / "job.json"

    def get(self, job_id: str) -> dict:
        path = self._job_path(job_id)
        if not path.exists():
            raise KeyError(job_id)
        job = json.loads(path.read_text())
        if job["status"] == "running":
            job["done_frames"] = self._count_rows(path.parent / "result" / "frames.csv")
        return job

    def _update(self, job_id: str, **changes) -> dict:
        with self.lock:
            path = self._job_path(job_id)
            job = json.loads(path.read_text())
            job.update(changes)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(job, indent=1))
            tmp.replace(path)
            return job

    def jobs(self) -> list[dict]:
        out = []
        for path in self.root.glob("*/job.json"):
            try:
                out.append(self.get(path.parent.name))
            except (KeyError, ValueError):
                continue
        return sorted(out, key=lambda j: j["created"], reverse=True)

    @staticmethod
    def _count_rows(path: Path) -> int:
        if not path.exists():
            return 0
        with path.open() as handle:
            return max(0, sum(1 for _ in handle) - 1)

    # ---- adding and running -------------------------------------------------
    def add(self, filename: str, stream, length: int, model: str, every: int) -> dict:
        models = available_models()
        if model not in models:
            raise ValueError(f"unknown model; choose one of {list(models)}")
        if Path(filename).suffix.lower() not in VIDEO_TYPES:
            raise ValueError("send a video file: " + ", ".join(sorted(VIDEO_TYPES)))
        if not 1 <= every <= 30:
            raise ValueError("every must be 1 to 30")
        job_id = uuid.uuid4().hex[:12]
        folder = self.root / job_id
        folder.mkdir()
        source = folder / ("upload" + Path(filename).suffix.lower())
        remaining = length
        with source.open("wb") as handle:
            while remaining:
                chunk = stream.read(min(1 << 20, remaining))
                if not chunk:
                    break
                handle.write(chunk)
                remaining -= len(chunk)
        capture = cv2.VideoCapture(str(source))
        frames, fps = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), capture.get(cv2.CAP_PROP_FPS)
        size = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        readable = capture.isOpened() and capture.read()[0]
        capture.release()
        job = {"id": job_id, "name": safe_name(filename), "model": model, "every": every,
               "created": time.time(), "status": "queued", "bytes": length - remaining,
               "source_frames": frames, "fps": round(fps, 2) if fps else None,
               "width": size[0], "height": size[1],
               "expected_frames": (frames + every - 1) // every if frames > 0 else None}
        (folder / "job.json").write_text(json.dumps(job, indent=1))
        if remaining or not readable:
            return self._update(job_id, status="failed",
                                error="upload incomplete" if remaining else "could not read this video")
        with self.lock:
            self.queue.append(job_id)
        self.wake.set()
        return job

    def _worker(self) -> None:
        while True:
            self.wake.wait()
            with self.lock:
                job_id = self.queue.pop(0) if self.queue else None
                if not self.queue:
                    self.wake.clear()
            if job_id:
                self._run(job_id)

    def _run(self, job_id: str) -> None:
        job = self._update(job_id, status="running", started=time.time())
        folder = self.root / job_id
        source = next(folder.glob("upload.*"))
        model = available_models().get(job["model"])
        out = folder / "result"
        command = [self.python, "-m", "scripts.onion_video", "--source", str(source),
                   "--model", str(model / "best.pt"), "--every", str(job["every"]),
                   "--save-dir", str(out)]
        log = (folder / "log.txt").open("w")
        try:
            done = subprocess.run(command, stdout=subprocess.PIPE, stderr=log, text=True, timeout=6 * 3600)
        except subprocess.TimeoutExpired:
            self._update(job_id, status="failed", error="took more than 6 hours")
            return
        finally:
            log.close()
        summary = None
        for line in reversed(done.stdout.strip().splitlines()):
            if line.startswith("{"):
                summary = json.loads(line)
                break
        if done.returncode or summary is None:
            tail = (folder / "log.txt").read_text()[-600:]
            self._update(job_id, status="failed", error=tail or f"exit code {done.returncode}")
            return
        self._update(job_id, status="done", finished=time.time(), summary=summary)

    # ---- results ------------------------------------------------------------
    def frames(self, job_id: str) -> list[dict]:
        self.get(job_id)
        path = self.root / job_id / "result" / "frames.csv"
        if not path.exists():
            return []
        numeric = {"frame", "seconds", "weed_targets", "onion_regions", "weed_regions", "onion_share",
                   "weed_share", "unfamiliarity", "uncertain_share", "sharpness", "process_ms", "unverified_regions"}
        rows = []
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                rows.append({k: (float(v) if k in numeric and v != "" else (None if v == "" else v))
                             for k, v in row.items()})
        return rows

    def video_path(self, job_id: str) -> Path:
        self.get(job_id)
        return self.root / job_id / "result" / "onion.mp4"

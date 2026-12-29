import http.client
import json
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

try:
    import cv2
    import numpy as np

    from scripts import serve, video_lab
except ImportError:
    np = None


def make_clip(path: Path, frames: int = 6) -> bytes:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (160, 120))
    for i in range(frames):
        writer.write(np.full((120, 160, 3), 40 + 20 * i, np.uint8))
    writer.release()
    return path.read_bytes()


@unittest.skipIf(np is None, "AI dependencies are not installed")
class VideoLabTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)
        model = self.dir / "model"
        model.mkdir()
        (model / "best.pt").write_bytes(b"x")
        patcher = mock.patch.dict(video_lab.MODELS, {"m": model}, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.lab = video_lab.VideoLab(self.dir / "lab")
        self.lab._run = lambda job_id: None  # never start the real model in tests
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), serve.BaseHTTPRequestHandler)
        self.port = self.server.server_address[1]
        base = serve.make_handler(object(), {}, self.port, self.lab)
        self.server.RequestHandlerClass = type("Quiet", (base,), {"log_message": lambda *a: None})
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def call(self, method, path, body=None, **headers):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        connection.request(method, path, body, {k.replace("_", "-"): v for k, v in headers.items()})
        response = connection.getresponse()
        return response.status, response.read(), dict(response.getheaders())

    def test_upload_lists_the_clip(self):
        data = make_clip(self.dir / "c.mp4")
        status, body, _ = self.call("POST", "/api/videos?name=../evil%20name.mp4&model=m&every=2", data)
        job = json.loads(body)
        self.assertEqual(status, 200, body)
        self.assertEqual(job["name"], "evil_name.mp4")
        self.assertEqual(job["expected_frames"], 3)
        listed = json.loads(self.call("GET", "/api/videos")[1])
        self.assertEqual([j["id"] for j in listed], [job["id"]])

    def test_bad_uploads_are_refused(self):
        data = make_clip(self.dir / "c.mp4")
        self.assertEqual(self.call("POST", "/api/videos?name=a.mp4&model=nope", data)[0], 400)
        self.assertEqual(self.call("POST", "/api/videos?name=a.exe&model=m", data)[0], 400)
        self.assertEqual(self.call("POST", "/api/videos?name=a.mp4&model=m&every=99", data)[0], 400)
        self.assertEqual(self.call("POST", "/api/videos?name=a.mp4&model=m", b"not a video")[0], 400)

    def test_unknown_and_malformed_ids(self):
        self.assertEqual(self.call("GET", "/api/videos/0123456789ab")[0], 404)
        self.assertEqual(self.call("GET", "/api/videos/..%2F..%2Fetc")[0], 404)

    def test_video_supports_ranges(self):
        job = json.loads(self.call("POST", "/api/videos?name=a.mp4&model=m",
                                   make_clip(self.dir / "c.mp4"))[1])
        out = self.dir / "lab" / job["id"] / "result"
        out.mkdir()
        (out / "onion.mp4").write_bytes(bytes(range(100)))
        status, body, headers = self.call("GET", f"/api/videos/{job['id']}/video", Range="bytes=10-19")
        self.assertEqual((status, body), (206, bytes(range(10, 20))))
        self.assertEqual(headers["Content-Range"], "bytes 10-19/100")

    def test_running_clip_reports_progress(self):
        job = json.loads(self.call("POST", "/api/videos?name=a.mp4&model=m",
                                   make_clip(self.dir / "c.mp4"))[1])
        out = self.dir / "lab" / job["id"] / "result"
        out.mkdir()
        (out / "frames.csv").write_text("frame\n0\n1\n2\n")
        self.lab._update(job["id"], status="running")
        self.assertEqual(self.lab.get(job["id"])["done_frames"], 3)

    def test_site_files_stay_inside_the_site(self):
        if (serve.SITE / "video.html").exists():
            self.assertEqual(self.call("GET", "/video.html")[0], 200)
        self.assertEqual(self.call("GET", "/../scripts/serve.py")[0], 404)
        self.assertEqual(self.call("GET", "/live")[0], 200)

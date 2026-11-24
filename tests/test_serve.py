import http.client
import json
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path

try:
    import cv2
    import numpy as np

    from scripts import serve
except ImportError:
    np = None


class Stub:
    def __init__(self):
        self.calls = []

    def info(self):
        return {"model": "stub"}

    def __call__(self, frame, edge, check):
        if frame.mean() < 5:
            raise RuntimeError("boom")
        self.calls.append((frame.shape, edge, check))
        return {"targets": []}


@unittest.skipIf(np is None, "AI dependencies are not installed")
class ServeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        sample = Path(temp.name) / "a.png"
        cv2.imwrite(str(sample), np.full((100, 100, 3), 90, np.uint8))
        self.stub = Stub()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), serve.BaseHTTPRequestHandler)
        self.port = self.server.server_address[1]
        base = serve.make_handler(self.stub, {"one": sample}, self.port)
        self.server.RequestHandlerClass = type("Quiet", (base,), {"log_message": lambda *a: None})
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def call(self, method, path, body=None, **headers):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        connection.request(method, path, body, {k.replace("_", "-"): v for k, v in headers.items()})
        response = connection.getresponse()
        return response.status, response.read()

    def png(self, value=120):
        return cv2.imencode(".png", np.full((120, 160, 3), value, np.uint8))[1].tobytes()

    def test_page_health_and_samples(self):
        self.assertEqual(self.call("GET", "/")[0], 200)
        self.assertTrue(json.loads(self.call("GET", "/api/health")[1])["ok"])
        self.assertEqual(json.loads(self.call("GET", "/api/samples")[1]), ["one"])
        self.assertEqual(self.call("GET", "/api/sample?name=one")[0], 200)

    def test_unknown_paths_and_samples_are_refused(self):
        for path in ("/api/sample?name=../../etc/passwd", "/../README.md", "/weights/crop_weed", "/api/x"):
            self.assertEqual(self.call("GET", path)[0], 404, path)

    def test_other_hosts_are_refused(self):
        self.assertEqual(self.call("GET", "/", Host="evil.example")[0], 403)
        self.assertEqual(self.call("POST", "/api/analyze", self.png(), Host="evil.example",
                                   Content_Type="image/png")[0], 403)

    def test_safety_options_default_on(self):
        self.assertEqual(self.call("POST", "/api/analyze", self.png(), Content_Type="image/png")[0], 200)
        self.call("POST", "/api/analyze?check=0&edge=0", self.png(), Content_Type="image/png")
        self.assertEqual([c[1:] for c in self.stub.calls], [(True, True), (False, False)])

    def test_bad_uploads_are_refused(self):
        send = lambda body, kind: self.call("POST", "/api/analyze", body, Content_Type=kind)[0]
        self.assertEqual(send(b"not an image", "image/png"), 400)
        self.assertEqual(send(self.png(), "text/plain"), 415)
        self.assertEqual(send(b"", "image/png"), 413)
        status, _ = self.call("POST", "/api/analyze", b"", Content_Type="image/png",
                              Content_Length=str(serve.MAX_BYTES + 1))
        self.assertEqual(status, 413)

    def test_analysis_errors_do_not_leak_details(self):
        status, body = self.call("POST", "/api/analyze", self.png(0), Content_Type="image/png")
        self.assertEqual(status, 500)
        self.assertNotIn(b"boom", body)


if __name__ == "__main__":
    unittest.main()

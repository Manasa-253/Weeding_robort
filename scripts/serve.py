"""Local backend and web app for the crop/weed prototype (dry run, this computer only).

  python -m scripts.serve            # then open http://127.0.0.1:8090

  /                 the operations console
  /index.html       the original project website (website/dist)
  /video.html       video lab: upload onion clips, see every detector in a dashboard
  /live             one image at a time

Operations captures are saved only on request. Nothing here drives hardware.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", str(60_000_000))

import cv2
import numpy as np

MAX_BYTES = 25_000_000
PAGES = {"/dashboard.html": Path("docs/prototype/dashboard.html"),
         "/demo.html": Path("docs/prototype/demo.html")}
SITE = Path("website/dist")
OPERATIONS_SITE = Path(__file__).resolve().parent.parent / "rover" / "web"
VIDEO_DIRECTORY = OPERATIONS_SITE.parent.parent
MEDIA_DIRECTORY = OPERATIONS_SITE.parent / "media"
RECORDINGS = json.loads((MEDIA_DIRECTORY / "recordings.json").read_text())
SAMPLE_VIDEOS = {recording["filename"] for recording in RECORDINGS}
TESTED_VIDEOS = {
    "tested_onion_field.mp4": ("Onion field · tested MP4", "video/mp4"),
    "tested_onion_field_playback.webm": ("Onion field · tested WebM", "video/webm"),
    "tested_real_onion_harvest.webm": ("Onion harvest · tested WebM", "video/webm"),
}

STATIC_TYPES = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
                ".js": "text/javascript; charset=utf-8", ".json": "application/json",
                ".svg": "image/svg+xml", ".png": "image/png", ".jpg": "image/jpeg"}


def site_file(path: str) -> Path | None:
    """A file inside website/dist, or None. Never leaves that folder."""

    root = SITE.resolve()
    target = (root / path.lstrip("/")).resolve()
    if root not in target.parents or not target.is_file() or target.suffix not in STATIC_TYPES:
        return None
    return target


class Analyzer:
    """Run one image at a time through segmentation, the check, and targeting."""

    def __init__(self, weights: Path, device: str = "auto"):
        from ai_validation.familiarity import FamiliarityCheck
        from ai_validation.segmentation import Segmenter

        self.segmenter = Segmenter(weights / "best.pt", device)
        self.check = FamiliarityCheck.load(self.segmenter, weights / "familiarity_v2.pt")
        self.name, self.lock = weights.name, threading.Lock()

    def info(self) -> dict:
        return {"model": self.name, "device": self.segmenter.device, "hardware": "none (dry run)"}

    def __call__(self, frame: np.ndarray, edge: bool, check: bool) -> dict:
        from ai_validation.weed_targeting import WeedPolicy, find_weed_targets
        from scripts.run_prototype import draw

        policy = WeedPolicy(protect_frame_edges=edge)
        with self.lock:
            start = time.perf_counter()
            scaled, p = self.segmenter.predict(frame)
            result = find_weed_targets(p, policy)
            if check:
                result, score = self.check.apply(result)
            else:
                score = self.check.score()
            elapsed = 1000 * (time.perf_counter() - start)
        status = f"{len(result.targets)} targets  hold={result.hold_reason or 'no'}"
        picture = cv2.imencode(".jpg", draw(scaled, result, policy, status), [1, 85])[1]
        return {
            "targets": [{"zone": t.zone_index + 1, "x": t.x, "y": t.y,
                         "weed_probability": round(t.weed_probability, 3),
                         "crop_clearance_px": round(t.crop_clearance_px, 1)} for t in result.targets],
            "hold": result.hold_reason,
            "unfamiliarity": round(score, 3) if np.isfinite(score) else None,
            "check_on": check, "edge_fix_on": edge, "vision_ms": round(elapsed, 1),
            "overlay": "data:image/jpeg;base64," + base64.b64encode(picture.tobytes()).decode(),
        }


def find_samples(root: Path) -> dict[str, Path]:
    """Offer held-out onion frames and unfamiliar photos, by fixed names only."""

    found = {f"Held-out onion {n}": root / f"external/lincoln_onion/images/{n}.png"
             for n in ("lo08", "lo12", "lo01", "lo14")}
    found.update({f"Unfamiliar {p.stem}": p for p in sorted((root / "pilot_day1").glob("p*.jpg"))[:6]})
    return {k: p for k, p in found.items() if p.exists()}


def make_handler(analyze, samples: dict[str, Path], port: int, lab=None, operations=None):
    allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class Handler(BaseHTTPRequestHandler):
        server_version, sys_version = "WeedingRover", ""

        def send(self, status: int, body: bytes, kind: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def send_json(self, status: int, value) -> None:
            self.send(status, json.dumps(value).encode(), "application/json")

        def send_file(self, path: Path, kind: str) -> None:
            """Send a file, honouring a single byte Range so videos can seek."""

            size = path.stat().st_size
            start, end = 0, size - 1
            wanted = self.headers.get("Range", "")
            if wanted.startswith("bytes=") and "," not in wanted:
                first, _, last = wanted[6:].partition("-")
                try:
                    if first:
                        start, end = int(first), min(int(last) if last else size - 1, size - 1)
                    elif last:
                        start = max(0, size - int(last))
                except ValueError:
                    start, end = 0, size - 1
                if start > end or start >= size:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            else:
                self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if self.command == "HEAD":
                return
            with path.open("rb") as handle:
                handle.seek(start)
                left = end - start + 1
                while left:
                    chunk = handle.read(min(1 << 20, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)

        def video_api(self, parts: list[str]) -> None:
            if lab is None:
                return self.send_json(503, {"error": "video lab is off"})
            try:
                if not parts:
                    return self.send_json(200, lab.jobs())
                job_id = parts[0]
                if len(parts) == 1:
                    return self.send_json(200, lab.get(job_id))
                if parts[1:] == ["frames"]:
                    return self.send_json(200, lab.frames(job_id))
                if parts[1:] == ["video"]:
                    path = lab.video_path(job_id)
                    if not path.exists():
                        return self.send_json(404, {"error": "no video yet"})
                    return self.send_file(path, "video/mp4")
            except KeyError:
                return self.send_json(404, {"error": "unknown clip"})
            self.send_json(404, {"error": "not found"})

        def local(self) -> bool:
            """Refuse other hosts, so a web page elsewhere cannot reach this server."""

            if self.headers.get("Host") in allowed_hosts:
                return True
            self.send_json(403, {"error": "local access only"})
            return False

        def do_GET(self):
            if not self.local():
                return
            url = urlparse(self.path)
            if operations and url.path == "/api/tested-videos":
                return self.send_json(200, [
                    {**recording, "url": f"/tested-videos/{recording['filename']}"}
                    for recording in RECORDINGS
                    if (MEDIA_DIRECTORY / recording["filename"]).is_file()
                ])
            if operations and url.path.startswith("/tested-videos/"):
                name = url.path.removeprefix("/tested-videos/")
                if name in SAMPLE_VIDEOS:
                    clip = MEDIA_DIRECTORY / name
                    if clip.is_file():
                        return self.send_file(clip, "video/mp4" if clip.suffix == ".mp4" else "video/webm")
                clip = VIDEO_DIRECTORY / name
                if name in TESTED_VIDEOS and clip.is_file():
                    return self.send_file(clip, TESTED_VIDEOS[name][1])
                return self.send_json(404, {"error": "Tested video unavailable"})
            if operations and url.path.startswith("/api/ops/"):
                return operations.dispatch(self, url, parse_qs(url.query))
            if operations and url.path in ("/", "/operations.html", "/operations.css", "/operations.js", "/review.html"):
                asset = OPERATIONS_SITE / ("operations.html" if url.path == "/" else url.path[1:])
                return self.send(200, asset.read_bytes(), STATIC_TYPES[asset.suffix])
            if url.path == "/live":
                self.send(200, PAGE.encode(), "text/html; charset=utf-8")
            elif url.path == "/" and site_file("index.html") is None:
                self.send(200, PAGE.encode(), "text/html; charset=utf-8")
            elif url.path.startswith("/api/videos"):
                self.video_api([p for p in url.path[len("/api/videos"):].split("/") if p])
            elif url.path == "/api/models":
                from scripts.video_lab import available_models

                self.send_json(200, list(available_models()))
            elif site_file("index.html" if url.path == "/" else url.path) is not None:
                path = site_file("index.html" if url.path == "/" else url.path)
                self.send(200, path.read_bytes(), STATIC_TYPES[path.suffix])
            elif url.path in PAGES and PAGES[url.path].exists():
                self.send(200, PAGES[url.path].read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/api/health":
                self.send_json(200, {"ok": True, **analyze.info()})
            elif url.path == "/api/samples":
                self.send_json(200, list(samples))
            elif url.path == "/api/sample":
                path = samples.get(parse_qs(url.query).get("name", [""])[0])
                if path is None:
                    return self.send_json(404, {"error": "unknown sample"})
                kind = "image/png" if path.suffix == ".png" else "image/jpeg"
                self.send(200, path.read_bytes(), kind)
            else:
                self.send_json(404, {"error": "not found"})

        do_HEAD = do_GET

        def do_POST(self):
            if not self.local():
                return
            url = urlparse(self.path)
            if operations and url.path.startswith("/api/ops/"):
                return operations.dispatch(self, url, parse_qs(url.query), post=True)
            if url.path == "/api/videos":
                return self.upload_video(parse_qs(url.query))
            if url.path != "/api/analyze":
                return self.send_json(404, {"error": "not found"})
            if not self.headers.get("Content-Type", "").startswith("image/"):
                return self.send_json(415, {"error": "send an image (PNG or JPEG)"})
            length = self.headers.get("Content-Length", "")
            if not length.isdigit() or not 0 < int(length) <= MAX_BYTES:
                return self.send_json(413, {"error": "image must be under 25 MB"})
            data = self.rfile.read(int(length))
            try:
                frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            except cv2.error:
                frame = None
            if frame is None or min(frame.shape[:2]) < 64:
                return self.send_json(400, {"error": "could not read that image"})
            query = parse_qs(url.query)
            flag = lambda name: query.get(name, ["1"])[0] != "0"
            try:
                self.send_json(200, analyze(frame, flag("edge"), flag("check")))
            except Exception as exc:
                self.log_error("analysis failed: %r", exc)
                self.send_json(500, {"error": "analysis failed, see the server log"})

        def upload_video(self, query) -> None:
            from scripts.video_lab import MAX_VIDEO_BYTES

            if lab is None:
                return self.send_json(503, {"error": "video lab is off"})
            length = self.headers.get("Content-Length", "")
            if not length.isdigit() or not 0 < int(length) <= MAX_VIDEO_BYTES:
                return self.send_json(413, {"error": "video must be under 1 GB"})
            get = lambda name, default: query.get(name, [default])[0]
            try:
                every = int(get("every", "1"))
                job = lab.add(get("name", "clip.mp4"), self.rfile, int(length), get("model", ""), every)
            except ValueError as exc:
                return self.send_json(400, {"error": str(exc)})
            self.send_json(200 if job["status"] != "failed" else 400, job)

        def log_message(self, text, *values):
            print(f"{self.log_date_time_string()} {text % values}", flush=True)

    return Handler


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Weeding Rover Live</title><style>
:root{--bg:#eef0ec;--card:#fcfcfb;--ink:#101410;--mute:#5a625a;--line:#d9ddd5;--go:#1f7a3f;--stop:#b3322a}
@media(prefers-color-scheme:dark){:root{--bg:#0f120f;--card:#1a1a19;--ink:#f0efec;--mute:#a7ada4;--line:#31342f;--go:#5fc98a;--stop:#f08a7e;color-scheme:dark}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,-apple-system,sans-serif}main{max-width:1180px;margin:0 auto;padding:24px 16px 60px}
h1{margin:0;font-size:32px;letter-spacing:-.02em}p{margin:6px 0}.mute{color:var(--mute)}.bar{display:flex;flex-wrap:wrap;gap:8px;margin:14px 0;align-items:center}
button,.file{font:inherit;font-size:14px;padding:7px 13px;border:1px solid var(--line);border-radius:8px;background:var(--card);color:var(--ink);cursor:pointer}.file:focus-within,button:focus-visible{outline:2px solid var(--go)}.file input{position:absolute;opacity:0;width:1px}
#drop{border:2px dashed var(--line);border-radius:12px;padding:14px;background:var(--card)}#drop.over{border-color:var(--go)}img{width:100%;border-radius:8px;display:block;background:#000;min-height:120px}
.res{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin:14px 0}.res div{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 14px}.res b{display:block;font-size:24px}.go{color:var(--go)}.stop{color:var(--stop)}table{border-collapse:collapse;width:100%}td,th{text-align:left;padding:6px 10px 6px 0;border-top:1px solid var(--line)}a{color:inherit}
</style></head><body><main><h1>Weeding Rover Live</h1><p class="mute">Real model, dry run. No hardware is connected. Images are not saved. <a href="/video.html">Video lab</a> · <a href="/">Website</a> · <a href="/dashboard.html">Dashboard</a> · <a href="/demo.html">Demo</a></p><p class="mute" id="health">Connecting…</p>
<div class="bar" id="samples"></div><div class="bar"><label class="file">Choose an image<input id="file" type="file" accept="image/png,image/jpeg"></label><label><input id="check" type="checkbox" checked> Unfamiliar-field check</label><label><input id="edge" type="checkbox" checked> Edge fix</label></div>
<div id="drop"><img id="pic" alt="Model output"><p class="mute" id="msg">Pick a sample, or drop an image here.</p></div><div class="res" id="res"></div><div id="tab"></div>
<p class="mute">Green is protected onion, red is weed. Trained on one field. On other fields it is unsafe without the check, and passing the check does not mean it is safe.</p></main><script>
const $=i=>document.getElementById(i);let last=null,turn=0;
const J=async(u,o)=>{const r=await fetch(u,o),j=await r.json();if(!r.ok)throw Error(j.error);return j};
async function run(blob){last=blob;const me=++turn;$("msg").textContent="Analyzing…";try{const d=await J(`/api/analyze?check=${+$("check").checked}&edge=${+$("edge").checked}`,{method:"POST",headers:{"Content-Type":blob.type||"image/jpeg"},body:blob});if(me!=turn)return;
$("pic").src=d.overlay;$("msg").textContent=d.hold?"Rover stops: "+d.hold.replaceAll("_"," ")+".":"Rover would keep working.";
$("res").innerHTML=`<div><b class="${d.hold?"stop":"go"}">${d.hold?"Stop":"Go"}</b>decision</div><div><b>${d.targets.length}</b>weed targets</div><div><b class="${d.unfamiliarity===null||d.unfamiliarity>1?"stop":"go"}">${d.unfamiliarity===null?"too small":d.unfamiliarity.toFixed(2)}</b>unfamiliarity (stop above 1)${d.check_on?"":", check off"}</div><div><b>${Math.round(d.vision_ms)} ms</b>vision time</div>`;
$("tab").innerHTML=d.targets.length?"<table><tr><th>Zone</th><th>Weed probability</th><th>Distance to predicted onion (px)</th></tr>"+d.targets.map(t=>`<tr><td>${t.zone}</td><td>${t.weed_probability}</td><td>${t.crop_clearance_px}</td></tr>`).join("")+"</table>":""}catch(e){if(me==turn){$("msg").textContent=e.message;$("res").innerHTML=$("tab").innerHTML=""}}}
$("file").onchange=e=>e.target.files[0]&&run(e.target.files[0]);for(const i of["check","edge"])$(i).onchange=()=>last&&run(last);
const dr=$("drop");dr.ondragover=e=>{e.preventDefault();dr.className="over"};dr.ondragleave=()=>dr.className="";dr.ondrop=e=>{e.preventDefault();dr.className="";e.dataTransfer.files[0]&&run(e.dataTransfer.files[0])};
J("/api/health").then(h=>$("health").textContent=`Backend ready. Model ${h.model} on ${h.device}.`).catch(()=>$("health").textContent="Backend not reachable.");
J("/api/samples").then(s=>{for(const n of s){const b=document.createElement("button");b.textContent=n;b.onclick=async()=>run(await(await fetch("/api/sample?name="+encodeURIComponent(n))).blob());$("samples").appendChild(b)}const f=$("samples").firstChild;f&&f.click()});
</script></body></html>"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--weights", type=Path, default=Path("weights/crop_weed/lincoln_fold4"))
    parser.add_argument("--samples", type=Path, default=Path("datasets"))
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-video-lab", action="store_true")
    args = parser.parse_args()
    from rover.api import Operations

    class LegacyAnalyzer:
        def __init__(self):
            self.lock = threading.Lock()
            self.instance = None

        def info(self):
            if self.instance is not None:
                return self.instance.info()
            return {"model": args.weights.name if (args.weights / "best.pt").exists() else "unavailable",
                    "device": args.device, "hardware": "none (dry run)"}

        def __call__(self, *values):
            with self.lock:
                if self.instance is None:
                    self.instance = Analyzer(args.weights, args.device)
            return self.instance(*values)

    analyze = LegacyAnalyzer()
    # Take the port first: a second copy must fail here, before it touches any clip jobs.
    server = ThreadingHTTPServer(("127.0.0.1", args.port), BaseHTTPRequestHandler)
    lab = None
    if not args.no_video_lab:
        from scripts.video_lab import VideoLab

        lab = VideoLab()
    server.RequestHandlerClass = make_handler(analyze, find_samples(args.samples), args.port, lab, Operations())
    print(f"Ready: http://127.0.0.1:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

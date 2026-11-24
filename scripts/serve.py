"""Local backend and web app for the crop/weed prototype (dry run, this computer only).

  python -m scripts.serve            # then open http://127.0.0.1:8090

Images stay in memory and are never saved. Nothing here drives hardware.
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


def make_handler(analyze, samples: dict[str, Path], port: int):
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
            if url.path == "/":
                self.send(200, PAGE.encode(), "text/html; charset=utf-8")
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
</style></head><body><main><h1>Weeding Rover Live</h1><p class="mute">Real model, dry run. No hardware is connected. Images are not saved. <a href="/dashboard.html">Dashboard</a> · <a href="/demo.html">Demo</a></p><p class="mute" id="health">Connecting…</p>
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
    args = parser.parse_args()
    analyze = Analyzer(args.weights, args.device)
    analyze(np.full((800, 1216, 3), 110, np.uint8), True, True)  # warm-up
    handler = make_handler(analyze, find_samples(args.samples), args.port)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler)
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

"""Build one offline HTML page for presentations from saved prototype results."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import cv2

from ai_validation.familiarity import FamiliarityCheck
from ai_validation.segmentation import Segmenter
from ai_validation.targeting import TargetingConfig, assign_crop_complement_targets
from ai_validation.weed_targeting import WeedPolicy, find_weed_targets
from scripts.evaluate_crop_weed import new_totals, score_targets
from scripts.run_detection import result_to_detections, set_workspace_ultralytics_config
from scripts.frame_player import PLAYER_JS, frames as clip
from scripts.run_prototype import draw
from scripts.train_crop_weed import load_pair

ROOT = Path("runs")


def b64(data: bytes, kind: str) -> str:
    return f"data:{kind};base64,{base64.b64encode(data).decode()}"


def jpeg(image, width=1216) -> str:
    if image.shape[1] > width:
        image = cv2.resize(image, (width, round(image.shape[0] * width / image.shape[1])))
    return b64(cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tobytes(), "image/jpeg")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("weights/crop_weed/lincoln_fold4"))
    parser.add_argument("--data", type=Path, default=Path("datasets/external/lincoln_onion"))
    parser.add_argument("--out", type=Path, default=Path("docs/prototype/demo.html"))
    args = parser.parse_args()
    set_workspace_ultralytics_config()
    from ultralytics import YOLO

    segmenter = Segmenter(args.weights / "best.pt")
    check = FamiliarityCheck.load(segmenter, args.weights / "familiarity_v2.pt")
    old = YOLO("weights/selected_crop/onion_body_yolo26_detect/best.pt")
    policy = WeedPolicy(protect_frame_edges=True)
    frames = []
    for image_id in segmenter.meta["splits"]["test"]:
        raw, labels = load_pair(args.data, image_id)
        full = cv2.imread(str(args.data / "images" / f"{image_id}.png"))
        scaled, p = segmenter.predict(full)
        result = find_weed_targets(p, policy)
        new_t, old_t = new_totals(), new_totals()
        score_targets(new_t, [(t.x, t.y) for t in result.targets], labels, policy)
        height, width = labels.shape
        found = old(scaled, conf=0.25, verbose=False)[0]
        points = assign_crop_complement_targets(
            result_to_detections(found), width, height,
            TargetingConfig(crop_min_confidence=0.25, crop_guard_px=policy.guard_px))
        score_targets(old_t, [(q.center_x, q.center_y) for q in points], labels, policy)
        picture = found.plot()
        for q in points:
            at = (round(q.center_x), round(q.center_y))
            cv2.circle(picture, at, 16, (255, 255, 255), 5)
            cv2.drawMarker(picture, at, (0, 0, 255), cv2.MARKER_CROSS, 30, 4)
        status = f"{len(result.targets)} confirmed weed targets"
        frames.append({
            "id": image_id, "raw": jpeg(raw), "old": jpeg(picture),
            "new": jpeg(draw(scaled, result, policy, status)),
            "oldScore": {k: old_t[k] for k in ("targets", "on_weed", "tool_on_crop", "within_guard")},
            "newScore": {k: new_t[k] for k in ("targets", "on_weed", "tool_on_crop", "within_guard")},
        })
    stops = []
    for name in ("p01_row_weeds", "p10_bulbs_surface"):
        frame = cv2.imread(f"datasets/pilot_day1/{name}.jpg")
        scaled, p = segmenter.predict(frame)
        before = find_weed_targets(p, policy)
        after, score = check.apply(before)
        stops.append({"before": jpeg(draw(scaled, before, policy, "check off"), 800),
                      "score": round(score, 1), "n": len(before.targets), "after": len(after.targets)})
    sims = {k: json.loads((ROOT / d / "summary.json").read_text())
            for k, d in (("off", "edge_sim_fixed_no-edge-guard"), ("on", "edge_sim_fixed_edge-guard"),
                         ("drop", "edge_sim_drop"))}
    data = {"frames": frames, "stops": stops,
            "sims": {k: {"fired": s["fired"], "cancelled": s["cancelled"],
                         **s["fired_outcomes_vs_ground_truth"]} for k, s in sims.items()}}
    clips = {k: clip(ROOT / d / "overlay.mp4") for k, d in (("on", "edge_sim_fixed_edge-guard"), ("drop", "edge_sim_drop"))}
    page = TEMPLATE.replace("/*DATA*/", json.dumps(data)).replace("/*CLIPS*/", json.dumps(clips)) \
        .replace("/*PLAYER*/", PLAYER_JS)
    for key, sim in data["sims"].items():
        for field in ("fired", "cancelled", "weed", "crop"):
            page = page.replace("{{%s_%s}}" % (key, field), str(sim.get(field, 0)))
    args.out.write_text(page)
    print(json.dumps({"out": str(args.out), "mb": round(len(page) / 1e6, 1), "sims": data["sims"],
                      "frames": [(f["id"], f["oldScore"], f["newScore"]) for f in frames],
                      "stops": [(s["score"], s["n"], s["after"]) for s in stops]}, indent=1))
    return 0


TEMPLATE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Weeding Rover Demo</title><style>
:root{--bg:#f5f4ee;--ink:#1d2a22;--mute:#5d6a61;--line:#d5d8cc;--card:#fff;--go:#2c7a4b;--stop:#b3372b;--warn:#8a5a00}
@media(prefers-color-scheme:dark){:root{--bg:#141a16;--ink:#e9ede6;--mute:#a3afa6;--line:#2f3a33;--card:#1c241f;--go:#6cc48f;--stop:#f08a7e;--warn:#e3b562}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:17px/1.55 -apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:1120px;margin:0 auto;padding:28px 16px 80px}h1{font-size:clamp(30px,5vw,48px);line-height:1.08;margin:0 0 10px;letter-spacing:-.02em}
h2{font-size:26px;margin:56px 0 6px}p{max-width:68ch;margin:8px 0}.mute{color:var(--mute)}
.note{border-left:4px solid var(--warn);padding:8px 14px;background:var(--card);margin:16px 0;max-width:none}
img{width:100%;display:block;border-radius:8px;background:#000}
.nums{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:16px 0}
.num{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px 14px}.num b{display:block;font-size:30px;line-height:1.1}
.go{color:var(--go)}.stop{color:var(--stop)}.bar,.seg{display:flex;align-items:center;flex-wrap:wrap;gap:8px;margin:12px 0}
button{font:inherit;padding:8px 16px;border:1px solid var(--line);border-radius:8px;background:var(--card);color:var(--ink);cursor:pointer}
button[aria-pressed=true]{background:var(--ink);color:var(--bg)}button:focus-visible{outline:3px solid var(--go);outline-offset:2px}
.two{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:16px}
.wrap{overflow-x:auto}table{border-collapse:collapse;width:100%;margin:12px 0}td,th{text-align:left;padding:8px 10px;border-bottom:1px solid var(--line);vertical-align:top}
</style></head><body><main>
<h1>A rover that fires only on confirmed weeds</h1>
<p class="mute">Software prototype, simulation and dry run. No hardware is connected. Four example images from a 20-image test.</p>
<h2>1. Simulated rover pass</h2>
<p>The camera moves over four field images the model never trained on. Green is protected onion. Red is a confirmed weed. An orange bar means a tool fired.</p>
<div id="v1"></div>
<div class="nums"><div class="num"><b>{{on_fired}}</b>firings</div><div class="num"><b class="go">{{on_weed}}</b>hit a weed</div><div class="num"><b class="stop">{{on_crop}}</b>hit an onion</div></div>
<p class="note">The first run hit a weed {{off_weed}} times and <b>an onion {{off_crop}} time</b>. The frame-edge fix shown here was designed after seeing that mistake in these same images, so {{on_crop}} is not proof. Over all 20 test images with the fix on, 64 of 64 targets were on weeds and none touched onion. Vision delay here is fixed at 0.1 s. Measured GPU speed gave 42 firings, all on weeds. The pictures show what the model sees, not human labels.</p>
<h2>2. Old detector and new model on the same images</h2>
<p>Both are scored against human pixel labels. The old detector was trained to find onions and picks a point wherever it sees none.</p>
<div class="bar" id="ids"></div><div class="bar" id="modes"></div><img id="pic" alt="Field image with model output"><div class="nums" id="score"></div>
<h2>3. Safety: camera loss</h2>
<p>The camera is cut for half a second. The controller stops and drops every queued action.</p>
<div id="v2"></div>
<div class="nums"><div class="num"><b>{{drop_cancelled}}</b>queued actions cancelled</div><div class="num"><b>{{drop_fired}}</b>fired in total</div><div class="num"><b class="stop">{{drop_crop}}</b>hit an onion</div></div>
<h2>4. Safety: unfamiliar field</h2>
<p>On photos from other places the model is confidently wrong. These are its targets with the check off. With the check on, all of them are dropped. A score above 1 stops the rover.</p>
<div class="two" id="stops"></div>
<p class="note">Across five folds, this check stopped all 71 outside photos every time, and stopped none of 140 mildly changed same-field images. Margins are thin, and very dark frames mostly pass. It is opt-in.</p>
<h2>5. What is and is not proven</h2>
<div class="wrap"><table><tr><th>Working in simulation</th><th>Not proven</th></tr>
<tr><td>Finds weeds and protects onions on unseen images from one field</td><td>Any other onion field. Results there are unsafe without the check.</td></tr>
<tr><td>Stops on camera loss, stale frames, bad exposure, dense plants</td><td>The rover computer. On this laptop a full frame takes 138 ms on GPU and 663 ms on CPU. The limit is 250 ms.</td></tr>
<tr><td>Camera-to-tool timing logic in simulation</td><td>Real tools. Speed, scale and offset are placeholders.</td></tr></table></div>
<p class="note"><b>Not safe for real extraction yet.</b> Next: 30 to 50 frames from the real rover camera.</p>
<p class="mute">Onion images: Lincoln Onions 2017, Bosilj, Aptoula, Duckett and Cielniak, Journal of Field Robotics 2020, CC BY-NC-SA 3.0 (non-commercial), adapted with overlays. Unfamiliar photos adapted: p01 by ליזי שאנן (CC BY 2.5), p10 by Alupus (CC BY-SA 3.0), Wikimedia Commons.</p>
</main><script>
const D=/*DATA*/;const $=i=>document.getElementById(i);/*PLAYER*/const K=/*CLIPS*/;makePlayer($("v1")).load(K.on,20);makePlayer($("v2")).load(K.drop,40);let f=0,m="new";
const modes={raw:"Camera image",old:"Old detector",new:"New model"};
function show(){const x=D.frames[f];$("pic").src=x[m];
 $("ids").innerHTML=D.frames.map((q,i)=>`<button aria-pressed="${i==f}" onclick="f=${i};show()">Image ${i+1}</button>`).join("");
 $("modes").innerHTML=Object.entries(modes).map(([k,t])=>`<button aria-pressed="${k==m}" onclick="m='${k}';show()">${t}</button>`).join("");
 const s=m=="old"?x.oldScore:m=="new"?x.newScore:null;
 $("score").innerHTML=s?`<div class="num"><b>${s.targets}</b>targets</div><div class="num"><b class="go">${s.on_weed}</b>on a weed</div><div class="num"><b class="stop">${s.tool_on_crop}</b>touching onion</div><div class="num"><b class="stop">${s.within_guard}</b>within 32 px of onion</div>`:""}
show();
$("stops").innerHTML=D.stops.map(s=>`<div><img src="${s.before}" alt="Wrong targets on an unfamiliar photo"><p><b class="stop">${s.n} targets</b> with the check off, <b class="go">${s.after}</b> with it on. Score ${s.score}.</p></div>`).join("");
</script></body></html>
"""

if __name__ == "__main__":
    raise SystemExit(main())

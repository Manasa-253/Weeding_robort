"""Build an offline project dashboard from the saved result files."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

from scripts.frame_player import PLAYER_JS, frames

DOCS = Path("docs/prototype")
RESULTS = DOCS / "results"
CLIPS = {"measured": "edge_sim_measured", "first": "edge_sim_fixed_no-edge-guard",
         "drop": "edge_sim_drop"}
KEYS = ("targets", "on_weed", "tool_on_crop", "within_guard", "weed_zones", "weed_zones_hit",
        "crop_points", "crop_points_open", "free_points", "free_points_blocked")


def events(path: Path) -> dict:
    fired, stops = [], []
    for line in path.read_text().splitlines():
        e = json.loads(line)
        if e["kind"] == "fired":
            fired.append([round(e["t"], 2), e["zone"], e["outcome"]])
        elif e["kind"] == "stop":
            stops.append([round(e["t"], 2), e["reason"], e["cancelled"]])
    return {"fired": fired, "stops": stops}


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DOCS / "dashboard.html")
    parser.add_argument("--tests", type=int, required=True, help="Passing tests, from pytest.")
    args = parser.parse_args()
    load = lambda name: json.loads((RESULTS / name).read_text())
    off, on, fam = load("all_edge_off.json"), load("all_edge_on.json"), load("familiarity.json")
    folds = [{"fold": k, "history": [[h["step"], h["val_iou"][1], h["val_iou"][2]]
              for h in load(f"train_fold{k}.json")["history"]]} for k in range(5)]
    clean = {}
    for key in ("off", "on"):
        rows = [r for r in read_csv(RESULTS / f"per_image_edge_{key}.csv") if int(r["fold"]) <= 2]
        clean[key] = {k: sum(int(r[k]) for r in rows) for k in KEYS}
    bars = {g: [[f, d[g]["min"], d[g]["max"], d[g]["held"], d[g]["images"]] for f, d in fam.items()]
            for g in ("clean", "pilot_day1", "far", "near")}
    for g, names in (("mild", None), ("dark", ["dark x0.35"]), ("blur", ["blur 4px"])):
        bars[g] = []
        for f, d in fam.items():
            part = d["mild" if g == "mild" else "strong"]["scores"]
            v = [x for n in (names or part) for x in part[n]]
            bars[g].append([f, min(v), max(v), sum(x > 1 for x in v), len(v)])
    data = {
        "built": datetime.now().strftime("%d %b %Y, %H:%M"), "tests": args.tests,
        "off": off["new_segmenter"], "new": on["new_segmenter"],
        "old": on["old_onion_body_detector"], "clean": clean, "bars": bars, "folds": folds,
        "speed": [r for r in load("benchmark.json")["rows"] if r["view"] == "full_frame"],
        "runs": {k: events(Path("runs") / v / "events.jsonl") for k, v in CLIPS.items()},
        "leek": load("leek_edge_on.json")["total"],
    }
    clips = {k: frames(Path("runs") / v / "overlay.mp4") for k, v in CLIPS.items()}
    page = TEMPLATE.replace("/*DATA*/null", json.dumps(data))
    page = page.replace("/*CLIPS*/null", json.dumps(clips)).replace("/*PLAYER*/", PLAYER_JS)
    args.out.write_text(page)
    print(json.dumps({"out": str(args.out), "mb": round(len(page) / 1e6, 1),
                      "bars": {k: len(v) for k, v in bars.items()},
                      "fired": {k: len(v["fired"]) for k, v in data["runs"].items()}}))
    return 0


TEMPLATE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Weeding Rover Dashboard</title><style>
/* Layout: status header, then video with its zone timeline, then evidence charts, then what is left */
:root{--page:#eef0ec;--card:#fcfcfb;--ink:#101410;--ink2:#4c534c;--mute:#747c74;--grid:#e0e3dd;--s1:#2a78d6;--s2:#eb6834;--s3:#1baf7a;--old:#a9afa8;--good:#0ca30c;--warn:#fab219;--bad:#d03b3b;--wash:#e6efe6;--f:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
@media(prefers-color-scheme:dark){:root{--page:#0f120f;--card:#1a1a19;--ink:#f0efec;--ink2:#c3c2b7;--mute:#8f958d;--grid:#31342f;--s1:#3987e5;--s2:#d95926;--s3:#199e70;--old:#6c716a;--wash:#1e2a20;color-scheme:dark}}
*{box-sizing:border-box}body{margin:0;background:var(--page);color:var(--ink);font:15px/1.5 var(--f)}
main{max-width:1280px;margin:0 auto;padding:24px 20px 60px;display:grid;gap:16px}
header{display:flex;flex-wrap:wrap;gap:8px 24px;align-items:end;justify-content:space-between}
h1{font-size:clamp(26px,3.4vw,38px);line-height:1.1;margin:0;letter-spacing:-.02em}h2{font-size:17px;margin:0 0 2px}
.sub{color:var(--ink2);margin:0}.small{font-size:13px;color:var(--mute);margin:6px 0 0}
.chips{display:flex;flex-wrap:wrap;gap:8px}.chip{display:inline-flex;gap:7px;align-items:center;border:1px solid var(--grid);background:var(--card);border-radius:99px;padding:4px 12px;font-size:13px}
.chip i,.st i{width:10px;height:10px;border-radius:50%;flex:none}.good{background:var(--good)}.warn{background:var(--warn)}.bad{background:var(--bad)}.idle{background:var(--old)}
.card{background:var(--card);border-radius:10px;padding:18px 20px;min-width:0}.row{display:grid;gap:16px;grid-template-columns:repeat(12,minmax(0,1fr))}
.c3{grid-column:span 3}.c4{grid-column:span 4}.c5{grid-column:span 5}.c6{grid-column:span 6}.c7{grid-column:span 7}.c8{grid-column:span 8}.c12{grid-column:span 12}
@media(max-width:900px){.c3{grid-column:span 6}.c4,.c5,.c6,.c7,.c8{grid-column:span 12}}
.tile b{display:block;font-size:34px;line-height:1.1;letter-spacing:-.02em}.tile b small{font-size:17px;color:var(--mute);font-weight:500}.tile span{color:var(--ink2)}
.fp{width:100%;display:block;border-radius:8px;background:#000;aspect-ratio:2/1}@media(max-width:700px){#lanes svg,#compare svg,#strip svg{min-width:620px}}
.seg{display:flex;flex-wrap:wrap;gap:6px;margin:10px 0}button{font:inherit;font-size:14px;padding:6px 14px;border-radius:8px;border:1px solid var(--grid);background:transparent;color:var(--ink);cursor:pointer}
button[aria-pressed=true]{background:var(--ink);color:var(--card)}button:focus-visible{outline:2px solid var(--s1);outline-offset:2px}
svg{display:block;width:100%;height:auto;overflow:visible}svg text{font:12px var(--f);fill:var(--ink2)}svg .v{fill:var(--ink);font-weight:600}svg .m{fill:var(--mute)}
.legend{display:flex;flex-wrap:wrap;gap:4px 16px;font-size:13px;color:var(--ink2);margin:6px 0}.legend i{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:6px}
.st{display:grid;grid-template-columns:14px 1fr;gap:4px 10px;padding:9px 0;border-top:1px solid var(--grid)}.st:first-of-type{border:0}.st i{margin-top:6px}.st p{margin:0;color:var(--ink2);font-size:14px}
.folds{display:grid;grid-template-columns:repeat(5,1fr);gap:2px;margin:10px 0}.folds div{height:28px;border-radius:4px;background:var(--grid);font-size:12px;display:grid;place-items:center}.folds .done{background:var(--s1);color:#fff}.folds .training{background:color-mix(in srgb,var(--s1) 35%,var(--card))}
table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}td,th{text-align:left;padding:6px 10px 6px 0;border-top:1px solid var(--grid);vertical-align:top}th{color:var(--mute);font-weight:500;border:0}
details{margin-top:8px;font-size:14px}summary{cursor:pointer;color:var(--ink2)}.scroll{overflow-x:auto}
#tip{position:fixed;pointer-events:none;background:var(--ink);color:var(--card);font-size:13px;padding:6px 10px;border-radius:6px;opacity:0;z-index:9;max-width:260px}
a{color:var(--s1)}
</style></head><body><main>
<header><div><h1>Weeding Rover</h1><p class="sub">Protect onions, confirm weeds, fire per zone. Simulation and dry run only.</p></div><div class="chips" id="chips"></div></header>
<div class="row" id="tiles"></div>
<p class="small" style="margin:-6px 0 0">Tiles: all 20 images from one 44-second pass of one field, each scored by a model that never trained on it, edge fix on. Zero of 64 still allows a true contact rate up to about 5%.</p>
<div class="row"><section class="card c8"><h2>Simulated rover pass</h2><p class="sub">Four onion images this model never trained on. Green is protected onion, red is confirmed weed.</p>
<div class="seg" id="runs"></div><div id="vid"></div><div id="lanes" class="scroll"></div><p class="small" id="runnote"></p></section>
<section class="card c4"><h2>Readiness</h2><div id="ready"></div></section></div>
<div class="row"><section class="card c7"><h2>Old detector and new model, same 20 images</h2><p class="sub">Scored against human pixel labels, edge fix on (the default).</p><div class="legend"><span><i style="background:var(--s1)"></i>New model</span><span><i style="background:var(--old)"></i>Old onion detector</span></div><div id="compare" class="scroll"></div><p class="small">The old detector was trained to find onions and emits a point wherever it sees none.</p><details><summary>Table</summary><div class="scroll" id="ctable"></div></details></section>
<section class="card c5"><h2>Frame-edge fix</h2><p class="sub">Removes the onion contact and costs working area.</p><div class="scroll" id="edge"></div><p class="small">Folds 0 to 2 played no part in designing the fix. One contact removed is thin evidence.</p></section></div>
<section class="card"><h2>Unfamiliar-field check</h2><p class="sub">Each bar is one fold, from its lowest to highest score. Right of the line, the rover stops.</p><div id="strip" class="scroll"></div><p class="small">Margins are thin: mild changes reach 0.998, and the closest outside photo scored 1.10. Very dark frames mostly pass. It is opt-in, and cannot catch mistakes in a familiar scene.</p><details><summary>Table</summary><div class="scroll" id="stable"></div></details></section>
<div class="row"><section class="card c7"><h2>Training, overlap with human labels</h2><p class="sub">Validation images. Each fold sees different images.</p><div class="legend" id="fleg"></div><div class="row"><div class="c6"><div id="t1"></div></div><div class="c6"><div id="t2"></div></div></div><p class="small">Onion leaves are only a few pixels wide, so small boundary differences lower their score.</p></section>
<section class="card c5"><h2>Vision speed</h2><p class="sub">Full frame on an Apple M5, median, no other project jobs.</p><div id="speedm"></div><p class="small">A CPU-only rover computer would stop on every frame and fire nothing. The rover computer is untested.</p><h2 style="margin-top:22px">Other fields</h2><p class="sub" id="leek"></p></section></div>
<section class="card"><h2>What comes next</h2><div class="scroll" id="next"></div><p class="small">Training images: Lincoln Onions 2017, Bosilj et al., Journal of Field Robotics 2020, CC BY-NC-SA 3.0, adapted. Non-commercial. <a href="demo.html">Open the walkthrough demo</a> (needs demo.html in the same folder).</p></section>
</main><div id="tip" role="status"></div>
<script>
const D=/*DATA*/null,V=/*CLIPS*/null;/*PLAYER*/
const $=i=>document.getElementById(i),pct=(a,b)=>b?100*a/b:0,fm=p=>(p>0&&p<1?p.toFixed(2):p<10&&p%1?p.toFixed(1):Math.round(p))+"%";
const n=D.new,o=D.old;
const chip=(c,t)=>`<span class="chip"><i class="${c}"></i>${t}</span>`;
$("chips").innerHTML=chip("bad","Not field ready")+chip("good","All 5 folds scored")+chip("good",`${D.tests} tests pass`)+chip("idle","Snapshot "+D.built);
const tile=(v,u,l)=>`<section class="card tile c3"><b>${v} <small>${u}</small></b><span>${l}</span></section>`;
$("tiles").innerHTML=tile(n.on_weed,"of "+n.targets,"targets on a weed")+tile(n.tool_on_crop,"of "+n.targets,"targets touching an onion")+tile(n.weed_zones_hit,"of "+n.weed_zones,"reachable weed zones hit")+tile(n.crop_points_open,"of "+n.crop_points.toLocaleString("en"),"onion points left unprotected");
const R={measured:"Measured speed",first:"First run",drop:"Camera loss"};let run="measured";const pl=makePlayer($("vid"),{onframe:t=>{const p=$("ph");if(p){p.setAttribute("x1",X(t));p.setAttribute("x2",X(t))}}});
const notes={measured:"Edge fix on, measured GPU vision delay of about 0.09 s. ",first:"Edge fix off, vision delay fixed at 0.1 s. A leaf cut off by the image edge was mistaken for a weed. ",drop:"Edge fix on, camera cut at 5.0 s, vision delay fixed at 0.1 s. "};
function tipOn(el){el.querySelectorAll("[data-t]").forEach(x=>{x.onmousemove=q=>{const t=$("tip");t.textContent=x.dataset.t;t.style.opacity=1;t.style.left=Math.min(q.clientX+14,innerWidth-270)+"px";t.style.top=q.clientY+14+"px"};x.onmouseleave=()=>$("tip").style.opacity=0})}
const T=12,X=t=>70+t/T*820;
function lanes(){const r=D.runs[run];let s="";for(let z=1;z<=4;z++){const y=20+(z-1)*34;s+=`<text x="0" y="${y+4}">Zone ${z}</text><line x1="70" x2="890" y1="${y}" y2="${y}" stroke="var(--grid)"/>`}
if(r.stops.length){const a=X(r.stops[0][0]),b=X(r.stops[r.stops.length-1][0]+.1),c=r.stops.reduce((p,q)=>p+q[2],0);s+=`<rect x="${a}" y="4" width="${b-a}" height="134" fill="var(--bad)" opacity=".16" data-t="Camera lost. ${c} queued actions cancelled."/><text x="${b+6}" y="12" class="v">${c} cancelled</text>`}
r.fired.forEach(([t,z,k])=>{const y=20+(z-1)*34,x=X(t),tt=`data-t="${t.toFixed(2)} s, zone ${z}, ${k=="crop"?"hit an onion":"hit a "+k}"`;s+=k=="crop"?`<path d="M${x-7} ${y-7}L${x+7} ${y+7}M${x+7} ${y-7}L${x-7} ${y+7}" stroke="var(--bad)" stroke-width="4" ${tt}/><text x="${x+11}" y="${y-7}" class="v">onion</text>`:`<circle cx="${x}" cy="${y}" r="6" fill="var(--s1)" stroke="var(--card)" stroke-width="2" ${tt}/>`});
for(let t=0;t<=T;t+=2)s+=`<text class="m" x="${X(t)}" y="160" text-anchor="middle">${t} s</text>`;
$("lanes").innerHTML=`<div class="legend"><span><i style="background:var(--s1);border-radius:50%"></i>Fired on a weed</span><span><b style="color:var(--bad)">✕</b> Fired on an onion</span></div><svg viewBox="0 0 900 166" role="img" aria-label="Firings per zone over time">${s}<line id="ph" y1="2" y2="140" x1="70" x2="70" stroke="var(--ink)" stroke-width="2"/></svg>`;tipOn($("lanes"));
const w=r.fired.filter(q=>q[2]=="weed").length,c=r.fired.filter(q=>q[2]=="crop").length;$("runnote").textContent=`${notes[run]}${r.fired.length} firings: ${w} on weeds, ${c} on an onion. Tools trail the camera, so firings lag the picture and continue after the pictures end.`}
function setRun(k){run=k;$("runs").innerHTML=Object.entries(R).map(([a,b])=>`<button aria-pressed="${a==k}" onclick="setRun('${a}')">${b}</button>`).join("");lanes();pl.load(V[k],k=="drop"?30:20)}
setRun("measured");
const st=(c,w,t,d)=>`<div class="st"><i class="${c}"></i><div><b>${t}</b> <span class="small">${w}</span><p>${d}</p></div></div>`;
$("ready").innerHTML=st("good","Works","Same-field vision",`${n.on_weed} of ${n.targets} targets on weeds, none touching onion, ${n.within_guard} inside the 32 px guard.`)+st("good","Works","Stop logic","Camera loss, stale frames, bad exposure and dense plants stop the simulated rover.")+st("good","Works on tests","Unfamiliar-field check","Stopped every outside photo and no mildly changed same-field image. Opt-in.")+st("warn","GPU only","Speed",`${Math.round(D.speed[0].median_ms)} ms on GPU, ${Math.round(D.speed[2].median_ms)} ms on CPU, against 250 ms.`)+st("bad","Unsafe without the check","Other fields","Targets onions and soil on photos from other places.")+st("bad","Not started","Hardware","No tool is connected. Speed, scale and offset are placeholders.");
const C=[["Targets on a weed","higher is better",n.on_weed,n.targets,o.on_weed,o.targets],["Reachable weed zones hit","higher is better",n.weed_zones_hit,n.weed_zones,o.weed_zones_hit,o.weed_zones],["Targets within 32 px of onion","lower is better",n.within_guard,n.targets,o.within_guard,o.targets],["Onion points left unprotected","lower is better",n.crop_points_open,n.crop_points,o.crop_points_open,o.crop_points],["Clear ground blocked","lower is better",n.free_points_blocked,n.free_points,o.free_points_blocked,o.free_points]];
let s="";C.forEach((c,i)=>{const y=8+i*58;s+=`<text x="0" y="${y+14}" class="v">${c[0]}</text><text x="0" y="${y+30}" class="m">${c[1]}</text><line x1="230" x2="230" y1="${y}" y2="${y+40}" stroke="var(--mute)"/>`;[[c[2],c[3],"--s1","New model"],[c[4],c[5],"--old","Old detector"]].forEach(([a,b,col,w],k)=>{const p=pct(a,b),W=p*3.5,yy=y+k*20;s+=`<path d="M230 ${yy}h${Math.max(0,W-4)}${W>4?"q4 0 4 4v10q0 4 -4 4":"v18"}h${-Math.max(0,W-4)}z" fill="var(${col})"/><rect x="230" y="${yy}" width="420" height="18" fill="transparent" data-t="${w}: ${a.toLocaleString("en")} of ${b.toLocaleString("en")}"/><text x="${238+W}" y="${yy+13}" class="${k?"":"v"}">${fm(p)}</text>`})});
$("compare").innerHTML=`<svg viewBox="0 0 650 300" role="img" aria-label="Old detector and new model rates">${s}</svg>`;tipOn($("compare"));
const tb=(h,r)=>`<table><tr>${h.map(x=>`<th>${x}</th>`).join("")}</tr>${r.map(q=>`<tr>${q.map(x=>`<td>${x}</td>`).join("")}</tr>`).join("")}</table>`,cnt=r=>k=>r.fired.filter(q=>q[2]==k).length;
$("ctable").innerHTML=tb(["Measure","New","Old"],C.map(c=>[c[0],`${c[2].toLocaleString("en")} of ${c[3].toLocaleString("en")}`,`${c[4].toLocaleString("en")} of ${c[5].toLocaleString("en")}`]));
const c0=D.clean.off,c1=D.clean.on,f0=D.off;$("edge").innerHTML=tb(["","Folds 0–2 off","Folds 0–2 on","All off","All on"],[["Targets on a weed",...[c0,c1,f0,n].map(q=>`${q.on_weed} of ${q.targets}`)],["Touching onion",...[c0,c1,f0,n].map(q=>q.tool_on_crop)],["Within 32 px of onion",...[c0,c1,f0,n].map(q=>q.within_guard)],["Weed zones hit",...[c0,c1,f0,n].map(q=>`${q.weed_zones_hit} of ${q.weed_zones}`)],["Clear ground blocked",...[c0,c1,f0,n].map(q=>pct(q.free_points_blocked,q.free_points).toFixed(1)+"%")]]);
const G=[["clean","Same field, unseen"],["mild","Mild changes"],["dark","Very dark"],["blur","Strong blur"],["near","Other crop datasets"],["pilot_day1","Pilot photos"],["far","Other public photos"]],SX=v=>190+v/4*680;let s2="";G.forEach(([g,l],i)=>{const y=26+i*40;s2+=`<text x="0" y="${y+4}" class="v">${l}</text><line x1="190" x2="870" y1="${y}" y2="${y}" stroke="var(--grid)"/>`;D.bars[g].forEach((q,j)=>{const yy=y-12+j*6;[[q[1],Math.min(q[2],1),"--s1"],[Math.max(q[1],1),q[2],"--s2"]].forEach(([u,w,c])=>{if(w>u)s2+=`<line x1="${SX(u)}" x2="${SX(w)}" y1="${yy}" y2="${yy}" stroke="var(${c})" stroke-width="4"/>`});s2+=`<rect x="${SX(q[1])-4}" y="${yy-3}" width="${SX(q[2])-SX(q[1])+8}" height="6" fill="transparent" data-t="${q[0]}: ${q[1]} to ${q[2]}, ${q[3]} of ${q[4]} held"/>`})});
s2+=`<line x1="${SX(1)}" x2="${SX(1)}" y1="2" y2="290" stroke="var(--ink)" stroke-width="2"/><text x="${SX(1)+8}" y="10" class="v">Stop above 1</text>`;for(let v=0;v<=4;v++)s2+=`<text class="m" x="${SX(v)}" y="308" text-anchor="middle">${v}</text>`;
$("strip").innerHTML=`<div class="legend"><span><i style="background:var(--s1)"></i>Rover keeps working</span><span><i style="background:var(--s2)"></i>Rover stops</span></div><svg viewBox="0 0 890 314" role="img" aria-label="Unfamiliarity score ranges by image group">${s2}</svg>`;tipOn($("strip"));
$("stable").innerHTML=tb(["Group","Images","Held","Lowest","Highest"],G.map(([g,l])=>{const v=D.bars[g],t=k=>v.reduce((p,q)=>p+q[k],0);return[l,t(4),t(3),Math.min(...v.map(q=>q[1])).toFixed(3),Math.max(...v.map(q=>q[2])).toFixed(3)]}))+'<p class="small">The outside photos are the same in every fold, so their counts repeat five times.</p>';
const cols=["--s1","--old","--old","--old","--old"],shown=D.folds.slice().reverse();$("fleg").innerHTML=`<span><i style="background:var(--s1)"></i>Fold 4 (used in the demo)</span><span><i style="background:var(--old)"></i>Folds 0 to 3</span>`;
function line(id,k,title){const px=v=>36+v/1500*250,py=v=>150-v*130;let s=`<text x="0" y="12" class="v">${title}</text>`;[0,.5,1].forEach(v=>s+=`<line x1="36" x2="286" y1="${py(v)}" y2="${py(v)}" stroke="var(--grid)"/><text class="m" x="28" y="${py(v)+4}" text-anchor="end">${v}</text>`);shown.slice().reverse().forEach((f,q0)=>{const i=4-q0,p=f.history,l=p[p.length-1];s+=`<polyline fill="none" stroke="var(${cols[i]})" stroke-width="2" stroke-linejoin="round" points="${p.map(q=>px(q[0])+","+py(q[k])).join(" ")}"/>`;p.forEach(q=>s+=`<circle cx="${px(q[0])}" cy="${py(q[k])}" r="${q==l?4.5:7}" fill="${q==l?`var(${cols[i]})`:"transparent"}" data-t="Fold ${f.fold}, step ${q[0]}: ${q[k].toFixed(3)}"/>`)});[0,750,1500].forEach(v=>s+=`<text class="m" x="${px(v)}" y="168" text-anchor="middle">${v}</text>`);$(id).innerHTML=`<svg viewBox="0 0 300 186" role="img" aria-label="${title}">${s}<text class="m" x="161" y="184" text-anchor="middle">training step</text></svg>`;tipOn($(id))}
line("t1",1,"Onion");line("t2",2,"Weed");
const mw=v=>v/750*400,sp=[["GPU",D.speed[0],"--good"],["GPU with check",D.speed[1],"--good"],["CPU",D.speed[2],"--bad"]];$("speedm").innerHTML=`<svg viewBox="0 0 420 176" role="img" aria-label="Vision time against limit">${sp.map(([l,q,c],i)=>{const y=14+i*46;return`<text x="0" y="${y}">${l}</text><rect x="0" y="${y+6}" width="${mw(q.median_ms)}" height="16" rx="4" fill="var(${c})" data-t="${l}: median ${q.median_ms} ms, 95th percentile ${q.p95_ms} ms"/><text class="v" x="${mw(q.median_ms)+6}" y="${y+19}">${Math.round(q.median_ms)} ms</text>`}).join("")}<line x1="${mw(250)}" x2="${mw(250)}" y1="6" y2="146" stroke="var(--ink)" stroke-width="2"/><text x="${mw(250)}" y="164" text-anchor="middle">250 ms limit</text></svg>`;tipOn($("speedm"));
const L=D.leek;$("leek").textContent=`On 594 leek images from three other sites, ${L.on_crop} of ${L.targets.toLocaleString("en")} targets landed on leek, but ${Math.round(pct(L.on_unlabelled_soil,L.targets))}% landed on soil. The unfamiliar-field check stops all 594. Leek labels are weak.`;
$("next").innerHTML=tb(["Step","State","Who"],[["Record 30 to 50 frames from the rover camera","Needed, kit ready","Project team"],["Measure rover speed, camera height and tool offset","Needed","Project team"],["Train on onion and leek, test on an unseen site","Data ready","Claude"],["Smaller model if the rover has no GPU","Waiting for rover computer model","Claude"],["Choose data that allows commercial use","Decision needed","Project team"]]);
</script></body></html>
"""

if __name__ == "__main__":
    raise SystemExit(main())

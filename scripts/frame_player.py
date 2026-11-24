"""Embed saved overlay videos as image frames, so pages play in any browser offline."""

from __future__ import annotations

import base64
from pathlib import Path

import cv2

WIDTH, QUALITY = 800, 62

PLAYER_JS = r"""
function makePlayer(box,opts){opts=opts||{};let F=[],k=0,on=true,rate=opts.rate||.5,last=0,acc=0;
box.innerHTML='<img class="fp" alt="Simulated rover camera with model output"><div class="seg"><button class="pp" type="button">Pause</button><input class="sc" type="range" min="0" value="0" aria-label="Scrub the pass" style="flex:1;min-width:140px"><span class="rt seg" style="margin:0"></span></div>';
const im=box.querySelector("img"),pp=box.querySelector(".pp"),sc=box.querySelector(".sc"),rt=box.querySelector(".rt");
const show=i=>{k=i;im.src=F[k];sc.value=k;if(opts.onframe)opts.onframe((k+1)/10)};
const rates=()=>{rt.innerHTML="";[.25,.5,1].forEach(r=>{const b=document.createElement("button");b.type="button";b.textContent=r+"x";b.setAttribute("aria-pressed",r==rate);b.onclick=()=>{rate=r;rates()};rt.appendChild(b)})};rates();
const play=v=>{on=v;pp.textContent=v?"Pause":"Play"};pp.onclick=()=>play(!on);sc.oninput=()=>{play(false);show(+sc.value)};
requestAnimationFrame(function tick(t){if(on&&F.length){acc+=Math.min(200,t-last)*rate;if(acc>=100){acc%=100;show((k+1)%F.length)}}last=t;requestAnimationFrame(tick)});
if(matchMedia("(prefers-reduced-motion: reduce)").matches)play(false);
return{load(f,start){F=f;F.forEach(u=>{const i=new Image();i.src=u});sc.max=F.length-1;show(start||0)}}}
"""


def frames(video: Path) -> list[str]:
    capture, out = cv2.VideoCapture(str(video)), []
    while True:
        ok, image = capture.read()
        if not ok:
            break
        image = cv2.resize(image, (WIDTH, round(image.shape[0] * WIDTH / image.shape[1])),
                           interpolation=cv2.INTER_AREA)
        data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, QUALITY])[1].tobytes()
        out.append("data:image/jpeg;base64," + base64.b64encode(data).decode())
    if not out:
        raise SystemExit(f"no frames in {video}")
    return out

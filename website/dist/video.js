'use strict';
// Video lab: upload clips to the local backend (scripts/serve.py) and chart the results.
const $ = id => document.getElementById(id);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
const STATES = {GO: 'go', HOLD: 'hold', STOP: 'stop'};
const COLOR = {GO: '#0aac23', HOLD: '#fbb315', STOP: '#dc3c3d'};
const pct = (n, d) => d ? Math.round(100 * n / d) + '%' : '–';
let clips = [], selected = null, rows = [], poll = null, shownId = null;

async function api(path, options) {
  const r = await fetch(path, options);
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw Error(body.error || r.statusText);
  return body;
}

// ---------- tooltip ----------
const tip = $('tip');
function showTip(html, x, y) {
  tip.innerHTML = html; tip.hidden = false;
  const w = tip.offsetWidth, h = tip.offsetHeight;
  tip.style.left = Math.min(window.innerWidth - w - 8, x + 14) + 'px';
  tip.style.top = Math.max(8, y - h - 12) + 'px';
}
const hideTip = () => { tip.hidden = true; };

// ---------- start ----------
async function start() {
  try {
    const health = await api('/api/health');
    const models = await api('/api/models');
    $('server').textContent = '● BACKEND READY · ' + String(health.device).toUpperCase();
    $('server').classList.add('ok');
    $('model').innerHTML = models.map(m => `<option>${esc(m)}</option>`).join('') || '<option disabled>No onion model found</option>';
    $('upload').hidden = $('board').hidden = false;
    await refresh();
  } catch (e) {
    $('server').textContent = '● BACKEND OFFLINE';
    $('server').classList.add('bad');
    $('offline').hidden = false;
    document.querySelectorAll('.local-only').forEach(a => a.hidden = true);
  }
}

// ---------- uploads ----------
function upload(file) {
  const row = document.createElement('div');
  row.innerHTML = `<span>${esc(file.name)}</span><span class="bar"><i style="width:0"></i></span><span class="status">0%</span>`;
  $('uploads').prepend(row);
  const bar = row.querySelector('i'), status = row.querySelector('.status');
  const q = new URLSearchParams({name: file.name, model: $('model').value, every: $('every').value});
  const xhr = new XMLHttpRequest();
  xhr.open('POST', '/api/videos?' + q);
  xhr.setRequestHeader('Content-Type', file.type || 'application/octet-stream');
  xhr.upload.onprogress = e => { if (e.lengthComputable) { const p = Math.round(100 * e.loaded / e.total); bar.style.width = p + '%'; status.textContent = p + '%'; } };
  xhr.onload = async () => {
    let body = {};
    try { body = JSON.parse(xhr.responseText); } catch (_) {}
    if (xhr.status === 200) { status.textContent = 'queued'; selected = body.id; }
    else status.textContent = 'failed: ' + (body.error || xhr.status);
    await refresh();
  };
  xhr.onerror = () => { status.textContent = 'failed: connection lost'; };
  xhr.send(file);
}
$('files').addEventListener('change', e => { [...e.target.files].forEach(upload); e.target.value = ''; });
const drop = $('drop');
drop.addEventListener('dragover', e => { e.preventDefault(); drop.classList.add('over'); });
drop.addEventListener('dragleave', () => drop.classList.remove('over'));
drop.addEventListener('drop', e => { e.preventDefault(); drop.classList.remove('over'); [...e.dataTransfer.files].forEach(upload); });

// ---------- clip list ----------
function progressOf(c) {
  if (c.status === 'done') return 100;
  if (c.status === 'running' && c.expected_frames) return Math.min(99, Math.round(100 * (c.done_frames || 0) / c.expected_frames));
  return 0;
}
async function refresh() {
  clips = await api('/api/videos');
  if (!selected && clips.length) selected = clips[0].id;
  $('clips').innerHTML = clips.length ? clips.map(c => {
    const label = c.status === 'running' ? `running ${progressOf(c)}%` : c.status;
    return `<button class="clip ${c.id === selected ? 'active' : ''}" data-id="${c.id}" aria-pressed="${c.id === selected}">
      <span>${esc(c.name)}</span><small>${esc(label.toUpperCase())} · ${esc(c.model)}</small>
      ${c.status === 'running' || c.status === 'queued' ? `<span class="bar"><i style="width:${progressOf(c)}%"></i></span>` : ''}</button>`;
  }).join('') : '<p class="empty">No clips yet.</p>';
  $('clips').querySelectorAll('.clip').forEach(b => b.addEventListener('click', () => { selected = b.dataset.id; shownId = null; refresh(); }));
  await showDetail();
  const busy = clips.some(c => c.status === 'running' || c.status === 'queued');
  clearTimeout(poll);
  if (busy) poll = setTimeout(refresh, 2000);
}

// ---------- detail ----------
async function showDetail() {
  const c = clips.find(x => x.id === selected);
  const box = $('detail');
  if (!c) { box.innerHTML = '<p class="empty">Add a clip to see its results.</p>'; return; }
  const head = `<div class="eyebrow">CLIP</div><h3>${esc(c.name)}</h3>
    <p class="meta">${esc(c.model)} · ${c.width}×${c.height} · ${c.fps ?? '?'} fps · ${c.every === 1 ? 'every frame' : 'every ' + c.every + ' frames'}</p>`;
  if (c.status !== 'done') {
    shownId = null;
    const msg = c.status === 'failed' ? `<div class="warnbox"><b>Failed.</b> ${esc(c.error || '')}</div>`
      : `<p>${c.status === 'queued' ? 'Waiting for the clip before it.' : `Analysing… ${c.done_frames || 0} of ${c.expected_frames ?? '?'} frames.`}</p><span class="bar" style="display:block;max-width:420px"><i style="width:${progressOf(c)}%"></i></span>`;
    box.innerHTML = head + msg;
    return;
  }
  if (shownId === c.id) return; // already drawn; keep the video playing
  shownId = c.id;
  rows = await api(`/api/videos/${c.id}/frames`);
  const s = c.summary, d = s.decisions, n = s.frames;
  const weeds = rows.some(r => r.weed_share != null); // newer runs report onions only
  const targets = rows.reduce((a, r) => a + (r.weed_targets || 0), 0);
  const goTargets = rows.filter(r => r.decision === 'GO' && r.weed_targets > 0).length;
  const reasons = Object.entries(s.hold_reasons || {}).sort((a, b) => b[1] - a[1]);
  const notes = [];
  if (goTargets) notes.push(`<div class="notebox"><b>${goTargets} frame${goTargets > 1 ? 's' : ''} would have fired the tool.</b> Check each one in the table below: every white cross must sit on a weed, never on an onion.</div>`);
  if (s.unfamiliar_frames === null) notes.push('<div class="notebox">The unfamiliar-scene check was off for this model (no familiarity file).</div>');
  const unsure = rows.filter(r => r.unverified_regions > 0).length;
  if (unsure) notes.push(`<div class="notebox"><b>${unsure} of ${n} frames show UNVERIFIED red frames.</b> The scene does not look like the training photos, so they may not be onion. They are not counted.</div>`);
  box.innerHTML = head + notes.join('') + `
   <div class="tiles">
    <div class="tile"><b>${n}</b><span>frames checked</span></div>
    <div class="tile"><b class="state go"><i></i>${pct(d.GO, n)}</b><span>GO · ${d.GO} frames</span></div>
    <div class="tile"><b class="state hold"><i></i>${pct(d.HOLD, n)}</b><span>HOLD · ${d.HOLD} frames</span></div>
    <div class="tile"><b class="state stop"><i></i>${pct(d.STOP, n)}</b><span>STOP · ${d.STOP} frames</span></div>
    ${weeds ? `<div class="tile"><b>${targets}</b><span>weed targets in GO frames</span></div>` : ''}
    <div class="tile"><b>${Math.round(s.median_ms)} ms</b><span>per frame (${esc(s.device)})</span></div>
   </div>
   <div class="player">
    <div><video id="vid" controls muted playsinline preload="metadata" src="/api/videos/${c.id}/video"></video>
     <div class="chart"><h4>Decision per frame</h4><p>Click to jump the video there.</p><svg id="timeline" viewBox="0 0 1000 46" preserveAspectRatio="none" height="46" role="img" aria-label="Decision timeline"></svg>
      <div class="legend"><span class="state go"><i></i>GO</span><span class="state hold"><i></i>HOLD</span><span class="state stop"><i></i>STOP</span></div></div></div>
    <div class="panel"><h4>Why the rover held or stopped</h4><p>Frames with each reason; one frame can have several.</p>
     <div class="reasons">${reasons.length ? reasons.map(([k, v]) => `<div class="reason"><span class="label"><span>${esc(k)}</span></span><b>${v}</b><span class="track"><i style="width:${100 * v / n}%;background:${/in view/.test(k) ? COLOR.STOP : COLOR.HOLD}"></i></span></div>`).join('') : '<p>No holds or stops.</p>'}</div></div>
   </div>
   <div class="chart"><h4>Share of the picture painted ${weeds ? 'onion and weed' : 'onion'}</h4><p>Over clip time.${weeds ? ' Onion leaves painted weed show up as a weed line that rises with the onion line.' : ' Unverified regions in unfamiliar frames are not included.'}</p>
    <div class="legend"><span><i style="background:var(--s1)"></i>Onion</span>${weeds ? '<span><i style="background:var(--s2)"></i>Weed</span>' : ''}</div><svg id="shares" viewBox="0 0 1000 200" height="200" role="img" aria-label="${weeds ? 'Onion and weed' : 'Onion'} share over time"></svg></div>
   <div class="chart"><h4>Unfamiliar-scene score</h4><p>Above 1 the frame does not look like the training footage, and the rover holds.</p><svg id="unfam" viewBox="0 0 1000 150" height="150" role="img" aria-label="Unfamiliarity over time"></svg></div>
   <details class="table"><summary>Table view: every frame (${rows.length})</summary><div class="scroll"><table><thead><tr><th>Time</th><th>Decision</th><th>Reasons</th>${weeds ? '<th>Targets</th>' : ''}<th>Onion</th>${weeds ? '<th>Weed</th>' : ''}<th>Unfamiliar</th><th>Sharpness</th><th>Hazards</th></tr></thead><tbody>
    ${rows.map((r, i) => `<tr class="seek" data-i="${i}"><td>${r.seconds.toFixed(1)} s</td><td><span class="state ${STATES[r.decision]}"><i></i>${r.decision}</span></td><td>${esc(r.reasons || '')}</td>${weeds ? `<td>${r.weed_targets}</td>` : ''}<td>${(100 * r.onion_share).toFixed(1)}%</td>${weeds ? `<td>${(100 * r.weed_share).toFixed(1)}%</td>` : ''}<td>${r.unfamiliarity ?? '–'}</td><td>${Math.round(r.sharpness)}</td><td>${esc(r.hazards || '')}</td></tr>`).join('')}
   </tbody></table></div></details>`;
  drawTimeline(); drawLines('shares', [{key: 'onion_share', color: 'var(--s1)', name: 'Onion'}, ...(weeds ? [{key: 'weed_share', color: 'var(--s2)', name: 'Weed'}] : [])], 1, v => Math.round(100 * v) + '%');
  drawLines('unfam', [{key: 'unfamiliarity', color: 'var(--s1)', name: 'Unfamiliarity'}], null, v => v.toFixed(2), 1);
  box.querySelectorAll('tr.seek').forEach(tr => tr.addEventListener('click', () => seek(+tr.dataset.i)));
  $('vid').addEventListener('timeupdate', movePlayhead);
}

function seek(i) {
  const v = $('vid');
  if (!v || !rows.length) return;
  const go = () => { v.currentTime = (i + 0.5) / rows.length * v.duration; v.pause(); };
  if (isFinite(v.duration)) go(); else v.addEventListener('loadedmetadata', go, {once: true});
  v.scrollIntoView({block: 'nearest', behavior: 'smooth'});
}
const rowText = r => `<b>${r.seconds.toFixed(1)} s · ${r.decision}</b><br>${esc(r.reasons || 'no problems found')}${r.weed_targets ? `<br>${r.weed_targets} weed targets` : ''}`;

function drawTimeline() {
  const svg = $('timeline'), n = rows.length, w = 1000 / n;
  svg.innerHTML = rows.map((r, i) => `<rect x="${i * w}" y="8" width="${Math.max(w, 0.6) + 0.2}" height="30" fill="${COLOR[r.decision]}"/>`).join('') +
    '<rect id="playhead" x="0" y="0" width="3" height="46" fill="#16251d"/>';
  const pick = e => { const b = svg.getBoundingClientRect(); return Math.max(0, Math.min(n - 1, Math.floor((e.clientX - b.left) / b.width * n))); };
  svg.onmousemove = e => showTip(rowText(rows[pick(e)]), e.clientX, e.clientY);
  svg.onmouseleave = hideTip;
  svg.onclick = e => seek(pick(e));
}
function movePlayhead() {
  const v = $('vid'), p = $('playhead');
  if (v && p && v.duration) p.setAttribute('x', Math.min(997, 1000 * v.currentTime / v.duration));
}

// Line chart on one axis, crosshair + tooltip, click to seek.
function drawLines(id, series, fixedMax, fmt, refLine) {
  const svg = $(id), H = +svg.getAttribute('height'), L = 40, R = 990, T = 8, B = H - 22;
  const pts = rows.map(r => r.seconds), t0 = pts[0] || 0, t1 = pts[pts.length - 1] || 1;
  const vals = series.flatMap(s => rows.map(r => r[s.key]).filter(v => v !== null && isFinite(v)));
  if (!vals.length) { svg.innerHTML = `<text class="axis" x="${L}" y="${H / 2}">No values for this clip.</text>`; return; }
  const max = fixedMax ?? Math.max(1.2, ...vals) * 1.05;
  const x = t => L + (R - L) * (t1 > t0 ? (t - t0) / (t1 - t0) : 0), y = v => B - (B - T) * Math.min(v, max) / max;
  const ticks = [0, max / 2, max];
  let html = ticks.map(v => `<line class="gridline" x1="${L}" x2="${R}" y1="${y(v)}" y2="${y(v)}"/><text class="axis" x="${L - 6}" y="${y(v) + 3}" text-anchor="end">${fmt(v)}</text>`).join('');
  html += `<text class="axis" x="${L}" y="${H - 4}">${t0.toFixed(0)} s</text><text class="axis" x="${R}" y="${H - 4}" text-anchor="end">${t1.toFixed(1)} s</text>`;
  if (refLine !== undefined) html += `<line x1="${L}" x2="${R}" y1="${y(refLine)}" y2="${y(refLine)}" stroke="${COLOR.STOP}" stroke-dasharray="5 4" stroke-width="1.5"/><text class="axis" x="${R}" y="${y(refLine) - 5}" text-anchor="end">limit 1</text>`;
  for (const s of series) {
    let path = '', pen = false;
    rows.forEach(r => { const v = r[s.key]; if (v === null || !isFinite(v)) { pen = false; return; } path += (pen ? 'L' : 'M') + x(r.seconds).toFixed(1) + ' ' + y(v).toFixed(1); pen = true; });
    html += `<path d="${path}" fill="none" stroke="${s.color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>`;
  }
  html += `<line id="${id}-x" y1="${T}" y2="${B}" stroke="#16251d" stroke-width="1" visibility="hidden"/>` +
    series.map((s, k) => `<circle id="${id}-d${k}" r="4.5" fill="${s.color}" stroke="#fff" stroke-width="2" visibility="hidden"/>`).join('') +
    `<rect x="${L}" y="0" width="${R - L}" height="${H}" fill="transparent" id="${id}-hit"/>`;
  svg.innerHTML = html;
  const hit = $(id + '-hit'), cross = $(id + '-x');
  const nearest = e => { const b = svg.getBoundingClientRect(); const t = t0 + ((e.clientX - b.left) / b.width * 1000 - L) / (R - L) * (t1 - t0);
    let best = 0; rows.forEach((r, i) => { if (Math.abs(r.seconds - t) < Math.abs(rows[best].seconds - t)) best = i; }); return best; };
  hit.onmousemove = e => {
    const i = nearest(e), r = rows[i], X = x(r.seconds);
    cross.setAttribute('x1', X); cross.setAttribute('x2', X); cross.setAttribute('visibility', 'visible');
    series.forEach((s, k) => { const dot = $(`${id}-d${k}`), v = r[s.key]; if (v === null) { dot.setAttribute('visibility', 'hidden'); return; } dot.setAttribute('cx', X); dot.setAttribute('cy', y(v)); dot.setAttribute('visibility', 'visible'); });
    showTip(`<b>${r.seconds.toFixed(1)} s · ${r.decision}</b><br>` + series.map(s => `${s.name}: ${r[s.key] === null ? '–' : fmt(r[s.key])}`).join('<br>'), e.clientX, e.clientY);
  };
  hit.onmouseleave = () => { hideTip(); cross.setAttribute('visibility', 'hidden'); series.forEach((s, k) => $(`${id}-d${k}`).setAttribute('visibility', 'hidden')); };
  hit.onclick = e => seek(nearest(e));
}

start();

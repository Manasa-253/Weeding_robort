"use strict";

const $ = id => document.getElementById(id);
const show = (id, value) => { $(id).textContent = value; };
const endpoint = "/api/ops/";
const date = value => value ? new Date(value).toLocaleString() : "—";
let config, capture, mediaURL, stream, source = "", timer, generation = 0;
let pending = false;
let recordings = [];
let uploadOutcome;
const video = $("video");
const canvas = document.createElement("canvas");

async function request(path, data, type = "application/json") {
    const options = data === undefined ? undefined : {
        method: "POST", headers: {"Content-Type": type},
        body: type === "application/json" ? JSON.stringify(data) : data
    };
    const response = await fetch(endpoint + path, options);
    const result = await response.json();
    if (!response.ok) throw new Error(result.error);
    return result;
}

function notify(message, error = false) {
    show("notice", message);
    $("notice").hidden = false;
    $("notice").classList.toggle("error", error);
}

const action = handler => async event => {
    event?.preventDefault();
    try { await handler(event); } catch (error) { notify(error.message, true); }
};
const click = (id, handler) => { $(id).onclick = action(handler); };

function node(tag, text) {
    const element = document.createElement(tag);
    if (text !== undefined) element.textContent = text;
    return element;
}

function table(id, headings, rows, empty) {
    const target = $(id);
    target.replaceChildren();
    if (!rows.length) return target.append(node("p", empty));
    const body = node("table");
    const header = body.createTHead().insertRow();
    headings.forEach(heading => header.append(node("th", heading)));
    const tbody = body.createTBody();
    rows.forEach(row => {
        const tr = tbody.insertRow();
        row.forEach(value => {
            const td = tr.insertCell();
            td.append(value instanceof Node ? value : String(value ?? "—"));
        });
    });
    target.append(body);
}

function chart(id, points, bars = false, tick = String) {
    const canvas = $(id), context = canvas.getContext("2d"), {width, height} = canvas;
    const colors = getComputedStyle(document.documentElement);
    context.clearRect(0, 0, width, height);
    if (!points.length) return;
    const padding = 42, plotW = width - padding - 14, plotH = height - padding - 10;
    const xs = points.map(p => p[0]), ys = points.map(p => p[1]);
    const minX = Math.min(...xs), maxX = Math.max(...xs);
    const minY = Math.min(0, ...ys), maxY = Math.max(bars ? 1 : .01, ...ys);
    const x = value => padding + (maxX === minX ? .5 : (value - minX) / (maxX - minX)) * plotW;
    const y = value => 12 + (maxY - value) / (maxY - minY) * plotH;
    context.strokeStyle = colors.getPropertyValue("--line");
    context.fillStyle = colors.getPropertyValue("--soft");
    context.font = "12px system-ui";
    for (let i = 0; i <= 4; i++) {
        const value = minY + (maxY - minY) * i / 4;
        context.beginPath();
        context.moveTo(padding, y(value));
        context.lineTo(width - 14, y(value));
        context.stroke();
        context.fillText(Number(value.toFixed(2)), 3, y(value) + 4);
    }
    context.fillText(tick(minX), padding, height - 8);
    if (maxX !== minX) {
        const last = tick(maxX);
        context.fillText(last, width - 14 - context.measureText(last).width, height - 8);
    }
    context.strokeStyle = context.fillStyle = colors.getPropertyValue("--plot");
    context.lineWidth = 2;
    if (!bars) {
        context.beginPath();
        points.forEach(([px, py], i) => i ? context.lineTo(x(px), y(py)) : context.moveTo(x(px), y(py)));
        context.stroke();
    }
    points.forEach(([px, py]) => {
        if (bars) context.fillRect(Math.min(width - 14 - 17, Math.max(padding, x(px) - 8)), y(py), 17, y(0) - y(py));
        else {
            context.beginPath();
            context.arc(x(px), y(py), 3, 0, 2 * Math.PI);
            context.fill();
        }
    });
}

async function status() {
    const {rover, model, active_weights: weights, last_inference: timestamp} = await request("status");
    show("model-status", model);
    show("vision-model", weights ? model + " · " + weights : model);
    show("last-inference", date(timestamp));
    show("overview-mode", rover.mode);
    show("overview-battery", rover.battery + "%");
    show("sim-state", [rover.mode, rover.direction, rover.emergency ? "E-stop latched" : "E-stop clear",
        rover.connected ? "Link available" : "Link lost", rover.camera_ready ? "Demo frame recent" : "Demo frame unavailable",
        rover.battery + "% battery", "Position (" + rover.position.join(", ") + ")"].join(" · "));
}

async function dashboard() {
    const [data, history] = await Promise.all([request("overview"), request("history")]);
    const observed = data.totals.filter(row => row.source !== "simulation");
    const total = observed.reduce((sum, row) => sum + row.frames, 0);
    show("onions", total ? observed.reduce((sum, row) => sum + row.onions, 0) : "—");
    show("latency", total ? (observed.reduce((sum, row) => sum + row.mean_ms * row.frames, 0) / total).toFixed(1) + " ms" : "—");
    const sessions = data.sessions.filter(row => row.source === "observed");
    const duration = sessions.reduce((sum, row) => sum + ((row.ended ? Date.parse(row.ended) : Date.now()) - Date.parse(row.started)), 0);
    show("duration", sessions.length ? (duration / 60000).toFixed(1) + " min" : "—");
    const simulated = $("chart-source").value === "simulation";
    const rows = history.filter(row => (row.source === "simulation") === simulated).reverse();
    chart("trend", rows.map(row => [Date.parse(row.timestamp), row.count]), false,
        ms => new Date(ms).toLocaleTimeString([], {hour: "2-digit", minute: "2-digit"}));
    chart("performance", history.filter(row => row.latency !== null).reverse().map(row =>
        [Date.parse(row.timestamp), row.latency]), false,
        ms => new Date(ms).toLocaleTimeString([], {hour: "2-digit", minute: "2-digit"}));
    show("trend-detail", rows.length ? rows.length + " saved frames · detections may repeat across frames" : "Save frames to populate this chart.");
    $("activity").replaceChildren(...(data.events.length ? data.events.slice(0, 8).map(event =>
        node("li", date(event.timestamp) + " · " + event.source + " · " + event.message)) : [node("li", "No events recorded.")]));
    table("sessions", ["Field / source", "Started", "Ended", "Frames", "Onions", "Report"], data.sessions.map(row => {
        const link = node("a", "JSON ↓");
        link.href = endpoint + "report?session=" + row.id;
        link.download = "session-" + row.id + ".json";
        return [row.name + " · " + row.source, date(row.started), date(row.ended), row.frames, row.onions, link];
    }), "Start a field session to begin recording.");
    const activeMap = data.sessions.find(row => row.source === "simulation");
    const movement = data.movement.filter(row => row.session_id === (activeMap?.id ?? null)).reverse();
    chart("route", movement.map(row => JSON.parse(row.details).position));
    const grid = activeMap ? activeMap.grid_visited + " / " + activeMap.grid_total +
        " local simulation grid cells visited · " + activeMap.name : "Start a simulation session to track grid visits.";
    show("route-detail", grid);
    show("coverage-status", "Measured coverage requires positioning and a calibrated footprint. " + grid);
    const filter = $("history-session");
    const selected = filter.value;
    filter.replaceChildren(new Option("All sessions", ""), ...data.sessions.map(row =>
        new Option(row.name + " · " + row.source, row.id)));
    filter.value = selected;
}

function paint() {
    $("frame").hidden = !capture;
    video.hidden = !!capture || !video.srcObject && !video.getAttribute("src");
    $("empty-frame").hidden = !($("frame").hidden && video.hidden);
    if (capture) $("frame").src = $("overlay").checked ? capture.annotated : capture.original;
}

function stop() {
    generation++;
    clearTimeout(timer);
    show("vision-message", "Inference stopped");
}

function cameraState(state) {
    show("overview-camera", state === "error" ? "Error" : state[0].toUpperCase() + state.slice(1));
    return request("camera", {state});
}

function disconnect() {
    stop();
    stream?.getTracks().forEach(track => track.stop());
    const cameraWasConnected = !!stream;
    stream = null;
    video.srcObject = null;
    video.controls = false;
    video.removeAttribute("src");
    video.load();
    if (mediaURL) URL.revokeObjectURL(mediaURL);
    mediaURL = null;
    source = "";
    uploadOutcome = null;
    show("video-outcome", "Choose a saved recording or upload a video.");
    capture = null;
    show("source", "No source");
    for (const id of ["count", "vision-ms", "vision-fps", "resolution"]) show(id, "—");
    $("confidences").replaceChildren();
    paint();
    if (cameraWasConnected) cameraState("disconnected").catch(error => notify(error.message, true));
}

async function devices() {
    if (!navigator.mediaDevices) throw new Error("Camera requires browser support and localhost");
    const cameras = (await navigator.mediaDevices.enumerateDevices()).filter(item => item.kind === "videoinput");
    const chosen = $("cameras").value || config.camera;
    $("cameras").replaceChildren(new Option("Default camera", ""), ...cameras.map((item, i) =>
        new Option(item.label || "Camera " + (i + 1), item.deviceId)));
    if (Array.from($("cameras").options).some(option => option.value === chosen)) $("cameras").value = chosen;
}

async function connect() {
    const camera = $("cameras").value;
    disconnect();
    const turn = generation;
    try {
        const opened = await navigator.mediaDevices.getUserMedia({audio: false, video: {
            width: {ideal: config.width}, height: {ideal: config.height},
            frameRate: {ideal: config.fps}, ...(camera ? {deviceId: {exact: camera}} : {})
        }});
        if (turn !== generation) {
            opened.getTracks().forEach(track => track.stop());
            return;
        }
        stream = opened;
        video.srcObject = stream;
        source = "camera";
        stream.getVideoTracks()[0].addEventListener("ended", () => {
            disconnect();
            show("vision-message", "Camera disconnected. Reconnect or choose a different source.");
        }, {once: true});
        await video.play();
        if (turn !== generation) return;
        await cameraState("connected");
        if (turn !== generation) return;
        show("source", "Live browser camera");
        paint();
        show("vision-message", "Camera connected. Select Start inference.");
        devices().catch(error => notify(error.message, true));
    } catch (error) {
        disconnect();
        await cameraState("error");
        throw new Error("Camera connection failed. " + error.message);
    }
}

async function testedVideos() {
    const response = await fetch("/api/tested-videos");
    if (!response.ok) throw new Error("Could not list tested recordings");
    recordings = await response.json();
    $("tested-video").replaceChildren(...recordings.map(clip => new Option(clip.label, clip.url)));
    $("tested-clips").hidden = !recordings.length;
}

async function playRecording() {
    const recording = recordings.find(clip => clip.url === $("tested-video").value);
    if (!recording) return;
    disconnect();
    source = "video";
    video.controls = true;
    video.src = recording.url;
    const outcome = recording.outcome;
    const decisions = Object.entries(outcome.decisions).map(([name, count]) => name + " " + count);
    const reason = outcome.frequent_reason?.replaceAll("_", " ");
    show("video-outcome", [
        "Clean footage measured with " + (recording.model || "the dashboard model"), outcome.frames + " sampled frames", ...decisions,
        outcome.onion_min + "–" + outcome.onion_max + " predicted onion regions per frame",
        outcome.unfamiliarity_median != null && "Median unfamiliarity " + outcome.unfamiliarity_median + " (limit 0.87)",
        reason && "Most frequent recorded reason: " + reason, recording.credit, "Physical actuation disabled"
    ].filter(Boolean).join(" · "));
    show("source", "Prerecorded · saved footage");
    paint();
    await video.play();
    show("vision-message", "Playing a saved recording. Start inference to analyze it with the configured model.");
}

async function frameBlob() {
    if (!video.videoWidth || !video.videoHeight) throw new Error("Waiting for a usable video frame");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext("2d").drawImage(video, 0, 0);
    return new Promise((resolve, reject) => canvas.toBlob(blob => {
        if (blob) resolve(blob);
        else reject(new Error("Could not encode the video frame"));
    }, "image/jpeg", .88));
}

async function infer(turn, blob) {
    while (pending && turn === generation) await new Promise(resolve => setTimeout(resolve, 50));
    if (turn !== generation) return;
    pending = true;
    try {
        const output = await request("infer?source=" + source, blob || {}, blob?.type || "application/json");
        if (turn !== generation) return;
        capture = output;
        if (uploadOutcome && output.withheld) {
            show("video-outcome", output.reason);
        } else if (uploadOutcome) {
            uploadOutcome.frames++;
            uploadOutcome.min = Math.min(uploadOutcome.min, output.count);
            uploadOutcome.max = Math.max(uploadOutcome.max, output.count);
            show("video-outcome", uploadOutcome.frames + " processed frames · " + uploadOutcome.min +
                "–" + uploadOutcome.max + " predicted onion regions per frame · HOLD · " + output.reason);
        }
        paint();
        show("count", output.withheld ? "—" : output.count);
        show("familiarity", output.familiarity == null ? "—" :
            output.familiarity + (output.familiarity > .87 ? " · unfamiliar" : " · familiar"));
        show("vision-ms", output.latency_ms === null ? "Synthetic frame" : output.latency_ms + " ms");
        show("vision-fps", output.latency_ms > 0 ? (1000 / output.latency_ms).toFixed(1) : "—");
        show("resolution", output.width + " × " + output.height);
        const detection = output.count === 0 ? "No onions detected in this frame." :
            output.count + (output.count === 1 ? " onion region detected." : " onion regions detected.");
        show("vision-message", output.withheld ? output.reason : detection + " " + output.reason);
        if (source !== "simulation") show("last-inference", date(output.timestamp));
        $("confidences").replaceChildren(...output.instances.map(instance =>
            node("li", instance.label + " · " + (100 * instance.confidence).toFixed(1) + "%")));
    } finally {
        pending = false;
    }
}

async function loop() {
    stop();
    const turn = generation;
    if (source === "video" && video.ended) { video.currentTime = 0; video.play().catch(error => notify(error.message, true)); }
    if (!["camera", "video", "simulation"].includes(source)) throw new Error("Choose a camera, video or demo frame source");
    if (source !== "simulation") {
        const {model_ready: ready, model} = await request("status");
        if (turn !== generation) return;
        if (!ready) {
            show("vision-message", model + ". Check the checkpoint in Settings, then restart inference.");
            if (uploadOutcome && !uploadOutcome.frames) show("video-outcome", "No inference results · " + model);
            return;
        }
    }
    show("vision-message", "Waiting for the first inference result.");
    const tick = async () => {
        if (turn !== generation) return;
        try {
            if (!pending && (source === "simulation" ||
                video.readyState >= 2 && !video.ended && (!video.paused || !capture))) {
                await infer(turn, source === "simulation" ? null : await frameBlob());
            }
            if (turn === generation && (source === "simulation" || !video.ended)) {
                timer = setTimeout(tick, source === "simulation" ? 850 : 1000 / config.fps);
            }
        } catch (error) {
            if (turn === generation) {
                show("vision-message", error.message);
                if (uploadOutcome && !uploadOutcome.frames) show("video-outcome", "No inference results · " + error.message);
            }
        }
    };
    tick();
}

function simulate() {
    disconnect();
    source = "simulation";
    show("source", "Simulation · synthetic frames");
    return loop();
}

async function loadCapture(id) {
    const data = await request("capture?id=" + id);
    $("saved-frame").src = data.annotated;
    $("saved-frame").hidden = false;
    show("saved-detail", [data.source, date(data.timestamp), data.model, data.reason].join(" · "));
    const bins = Array.from({length: 5}, (_, i) => [i, 0]);
    data.instances.forEach(item => bins[Math.min(4, Math.floor(item.confidence * 5))][1]++);
    chart("histogram", data.count ? bins : [], true, i => (i * 20) + "%");
    show("histogram-detail", data.count ? "20 percentage-point bins · final bin includes 100%" : "No instances in this capture.");
}

async function history() {
    const query = new URLSearchParams(new FormData($("filters")));
    $("csv").href = endpoint + "csv?" + query;
    const rows = await request("history?" + query);
    table("history-table", ["Captured", "Source", "Model", "Onions", "Latency", "Preview"], rows.map(row => {
        const button = node("button", "View");
        button.onclick = action(() => loadCapture(row.id));
        return [date(row.timestamp), row.source, row.model, row.count, row.latency === null ? "—" : row.latency + " ms", button];
    }), "No captures match the selected filters.");
}

function unetEvaluation(result) {
    const score = key => result.validation?.[key]?.toFixed(3);
    const images = Object.entries(result.images || {}).map(([source, split]) =>
        source + " " + Object.entries(split).map(([name, count]) => name + " " + count).join("/")).join(" · ");
    show("eval-subtitle", "Onion U-Net · " + result.artifact + (images ? " · images: " + images : ""));
    const tiles = [["Onion IoU (held-out)", score("onion_iou")], ["Onion precision (held-out)", score("onion_precision")],
        ["Onion recall (held-out)", score("onion_recall")]];
    $("eval-metrics").replaceChildren(...tiles.map(([label, value]) => {
        const tile = node("article");
        tile.append(node("small", label), node("strong", value || "Not available"));
        return tile;
    }));
    const points = (result.history || []).map(row => [row.step, row.loss]).filter(row => row.every(Number.isFinite));
    chart("training", points);
    show("training-detail", points.length ? "Training loss by step (lower is better)" : "Not available");
    const test = Object.entries(result.test || {}).filter(([key]) => key.includes("onion_"));
    $("test-metrics").replaceChildren(...(test.length ? test.map(([key, value]) =>
        node("li", key.replaceAll("_", " ") + " · " + value)) : [node("li", "Not available")]));
    $("matrix-empty").hidden = false;
    $("matrix").hidden = true;
}

async function evaluation() {
    const result = await request("evaluation");
    if (result.kind === "unet") return unetEvaluation(result);
    show("eval-subtitle", "Metrics from the configured Ultralytics training run.");
    const metrics = [["Mask precision", "metrics/precision(M)"], ["Mask recall", "metrics/recall(M)"],
        ["Mask mAP50", "metrics/mAP50(M)"], ["Mask mAP50–95", "metrics/mAP50-95(M)"],
        ["Box precision", "metrics/precision(B)"], ["Box recall", "metrics/recall(B)"],
        ["Box mAP50", "metrics/mAP50(B)"], ["Box mAP50–95", "metrics/mAP50-95(B)"]];
    const tiles = metrics.map(([label, key]) => [label, result.validation?.[key]?.toFixed(3)]);
    const {model_bytes: bytes} = await request("status");
    tiles.push(["Checkpoint size", bytes ? (bytes / 1048576).toFixed(2) + " MiB" : null],
        ["Held-out inference latency", result.test?.inference_ms == null ? null : result.test.inference_ms + " ms"]);
    $("eval-metrics").replaceChildren(...tiles.map(([label, value]) => {
        const tile = node("article");
        tile.append(node("small", label), node("strong", value || "Not available"));
        return tile;
    }));
    const points = (result.history || []).map((row, i) => [row.epoch ?? i + 1, row["metrics/mAP50-95(M)"]])
        .filter(row => Number.isFinite(row[1]));
    chart("training", points);
    show("training-detail", points.length ? "Validation mask mAP50–95 by epoch" : "Not available");
    const test = Object.entries(result.test || {});
    $("test-metrics").replaceChildren(...(test.length ? test.map(([key, value]) =>
        node("li", key + " · " + value)) : [node("li", "Not available")]));
    $("matrix-empty").hidden = !!result.matrix;
    $("matrix").hidden = !result.matrix;
    if (result.matrix) $("matrix").src = endpoint + "matrix";
}

async function settings() {
    const latest = await request("settings");
    config = latest.settings;
    show("storage", latest.storage);
    Object.entries(config).forEach(([key, value]) => {
        const field = $("settings-form").elements.namedItem(key);
        if (field?.type === "checkbox") field.checked = value;
        else if (field) field.value = value;
    });
    $("threshold").value = config.confidence;
    $("inference-size").value = config.image_size;
}

async function saveSettings(values) {
    await request("settings", values);
    await settings();
    await status();
}

async function navigate() {
    const sections = [...document.querySelectorAll(".view")];
    const key = location.hash.slice(1);
    const current = sections.some(section => section.id === key) ? key : "overview";
    sections.forEach(section => { section.hidden = section.id !== current; });
    document.querySelectorAll("nav a[href^='#']").forEach(item => {
        if (item.hash === "#" + current) item.setAttribute("aria-current", "page");
        else item.removeAttribute("aria-current");
    });
    if (current === "overview" || current === "field" || current === "history") await dashboard();
    if (current === "history") await history();
    if (current === "evaluation") await evaluation();
}

click("theme", async () => {
    const theme = document.documentElement.dataset.theme === "light" ? "dark" : "light";
    document.documentElement.dataset.theme = theme;
    localStorage.setItem("rover-theme", theme);
    await navigate();
});
document.documentElement.dataset.theme = localStorage.getItem("rover-theme") ||
    (matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark");
click("demo", () => { location.hash = "vision"; return simulate(); });
click("simulate", simulate);
click("play-tested", playRecording);
click("devices", devices);
click("connect", connect);
click("disconnect", disconnect);
click("start", loop);
click("stop", stop);
$("overlay").onchange = paint;
$("threshold").onchange = action(() => saveSettings({...config, confidence: $("threshold").valueAsNumber}));
$("inference-size").onchange = action(() => saveSettings({...config, image_size: $("inference-size").valueAsNumber}));
$("cameras").onchange = action(() => saveSettings({...config, camera: $("cameras").value}));
$("upload-media").onchange = action(async event => {
    const file = event.target.files[0];
    event.target.value = "";
    if (!file) return;
    disconnect();
    if (file.type.startsWith("video/")) {
        source = "video";
        mediaURL = URL.createObjectURL(file);
        video.src = mediaURL;
        video.controls = true;
        uploadOutcome = {frames: 0, min: Infinity, max: 0};
        show("source", "Uploaded video");
        show("video-outcome", "Waiting for the first inference result.");
        paint();
        await video.play();
        await loop();
    } else if (["image/jpeg", "image/png"].includes(file.type)) {
        source = "image";
        show("source", "Uploaded image");
        mediaURL = URL.createObjectURL(file);
        $("frame").src = mediaURL;
        $("frame").hidden = false;
        $("empty-frame").hidden = true;
        await infer(generation, file);
    } else throw new Error("Choose a JPEG, PNG or browser-supported video");
});

click("screenshot", async () => {
    const picture = !$("frame").hidden && $("frame").src;
    const url = picture || URL.createObjectURL(await frameBlob());
    const download = node("a");
    download.href = url;
    download.download = "rover-frame.jpg";
    download.click();
    if (!picture) setTimeout(() => URL.revokeObjectURL(url), 1000);
});
click("save-capture", async () => {
    if (!capture) throw new Error("Run inference or start demo frames first");
    const {id} = await request("capture", {token: capture.token});
    notify("Saved capture #" + id);
});

async function command(action, speed = .25) {
    await request("command", {action, speed});
    await status();
    if (location.hash === "#field") await dashboard();
}
click("estop", async () => { await command("emergency"); notify("Simulation E-stop latched"); });
$("controls").onclick = action(event => {
    const commandName = event.target.dataset.action;
    if (commandName) return command(commandName, $("speed").valueAsNumber);
});
$("session-form").onsubmit = action(async event => {
    const data = Object.fromEntries(new FormData(event.target));
    await request("session", {...data, width: Number(data.width), length: Number(data.length)});
    await dashboard();
    notify("Field session started");
});
click("end-session", async () => { await request("end", {}); await dashboard(); notify("Field session ended"); });
$("filters").onsubmit = action(history);
$("chart-source").onchange = action(dashboard);
$("settings-form").onsubmit = action(async event => {
    const values = {...config};
    Array.from(event.target.elements).filter(input => input.name).forEach(input => {
        values[input.name] = input.type === "number" ? input.valueAsNumber :
            input.type === "checkbox" ? input.checked : input.value.trim();
    });
    await saveSettings(values);
    notify("Settings saved");
});

window.addEventListener("hashchange", action(navigate));
window.addEventListener("pagehide", () => stream?.getTracks().forEach(track => track.stop()));
action(async () => {
    await settings();
    await Promise.all([navigate(), status(), testedVideos()]);
    if (navigator.mediaDevices) await devices();
})();
setInterval(action(async () => {
    if (document.hidden) return;
    await status();
    if (!$("overview").hidden) await dashboard();
}), 5000);

"""Run the weeding prototype on a camera, video, or image folder (dry run).

Pipeline: frame -> crop/weed segmentation -> confirmed weed targets -> simulated
extraction events. Nothing here drives hardware.

Examples:
  python -m scripts.run_prototype --source 0 --show
  python -m scripts.run_prototype --source field.mp4 --save-dir runs/field
  python -m scripts.run_prototype --simulate --save-dir runs/demo
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from ai_validation.extraction_controller import ControllerConfig, DryRunController
from ai_validation.familiarity import FamiliarityCheck
from ai_validation.segmentation import MODEL_WIDTH, Segmenter
from ai_validation.vision_quality import measure_frame_quality
from ai_validation.weed_targeting import WeedPolicy, find_weed_targets

DEFAULT_MODEL = Path("weights/crop_weed/lincoln_fold4/best.pt")
IMAGES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--source", help="Camera index, video file, image, or image folder.")
    parser.add_argument("--simulate", action="store_true",
                        help="Simulated pass over the held-out test frames.")
    parser.add_argument("--data", type=Path, default=Path("datasets/external/lincoln_onion"))
    parser.add_argument("--split", choices=["test", "val"], default="test",
                        help="Simulation: which of the model's splits to drive over.")
    parser.add_argument("--drop-at", type=float,
                        help="Simulation: lose the camera for 0.5 s at this time.")
    parser.add_argument("--latency-s", type=float,
                        help="Simulation: fixed vision latency. Default: measured per frame.")
    parser.add_argument("--save-dir", type=Path)
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--guard-px", type=int, default=WeedPolicy.guard_px)
    parser.add_argument("--lateral-reach-px", type=int)
    parser.add_argument("--edge-guard", action=argparse.BooleanOptionalAction,
                        default=WeedPolicy.protect_frame_edges,
                        help="Treat everything outside the frame as crop.")
    parser.add_argument("--familiarity", type=Path,
                        help="Unfamiliar-field check built for this model (familiarity.pt).")
    parser.add_argument("--mm-per-px", type=float, default=ControllerConfig.mm_per_px)
    parser.add_argument("--speed-mm-s", type=float, default=ControllerConfig.speed_mm_s)
    parser.add_argument("--tool-offset-mm", type=float, default=ControllerConfig.tool_offset_mm)
    args = parser.parse_args()
    if bool(args.source) == args.simulate:
        parser.error("give exactly one of --source or --simulate")
    if not args.model.exists():
        parser.error(f"model not found: {args.model}")
    return args


def draw(frame, result, policy: WeedPolicy, status: str, flash=()) -> np.ndarray:
    out = frame.copy()
    height, width = out.shape[:2]
    tint = out.copy()
    tint[result.protected] = (90, 200, 60)
    tint[result.weed & ~result.protected] = (40, 40, 235)
    out = cv2.addWeighted(tint, 0.4, out, 0.6, 0)
    top = int(height * policy.working_roi_top)
    cv2.line(out, (0, top), (width, top), (255, 220, 40), 2)
    for z in range(policy.zone_count):
        x0, x1 = (int(width * k / policy.zone_count) for k in (z, z + 1))
        if z:
            cv2.line(out, (x0, top), (x0, height), (255, 220, 40), 1)
        if z + 1 in flash:
            cv2.rectangle(out, (x0 + 3, height - 14), (x1 - 3, height - 3), (0, 140, 255), -1)
    for t in result.targets:
        point = (round(t.x), round(t.y))
        cv2.circle(out, point, 14, (255, 255, 255), 4)
        cv2.circle(out, point, 14, (0, 0, 255), 2)
        cv2.drawMarker(out, point, (0, 0, 255), cv2.MARKER_CROSS, 22, 2)
        cv2.putText(out, f"weed Z{t.zone_index + 1} {t.weed_probability:.2f}",
                    (min(point[0] + 18, width - 170), max(point[1] - 8, 50)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.rectangle(out, (0, 0), (width, 34), (25, 25, 25), -1)
    cv2.putText(out, status, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
    return out


class Recorder:
    """Write overlays to video, events to JSON lines, and an optional window."""

    def __init__(self, save_dir: Path | None, show: bool, fps: float):
        self.save_dir, self.show, self.fps = save_dir, show, fps
        self.video = self.events = None
        if save_dir:
            if save_dir.exists() and any(save_dir.iterdir()):
                raise SystemExit(f"Refusing to overwrite non-empty folder: {save_dir}")
            save_dir.mkdir(parents=True, exist_ok=True)
            self.events = (save_dir / "events.jsonl").open("w")

    def frame(self, image) -> bool:
        if self.save_dir:
            if self.video is None:
                self.size = (image.shape[1], image.shape[0])
                path = str(self.save_dir / "overlay.mp4")
                for codec in ("avc1", "mp4v"):
                    self.video = cv2.VideoWriter(
                        path, cv2.VideoWriter_fourcc(*codec), self.fps, self.size)
                    if self.video.isOpened():
                        break
                else:
                    raise SystemExit("Could not open a video writer")
            self.video.write(cv2.resize(image, self.size))
        if self.show:
            cv2.imshow("Weeding prototype (dry run)", image)
            return (cv2.waitKey(1) & 0xFF) != ord("q")
        return True

    def event(self, **record) -> None:
        if self.events:
            self.events.write(json.dumps(record, default=float) + "\n")

    def close(self) -> None:
        if self.video is not None:
            self.video.release()
        if self.events:
            self.events.close()
        if self.show:
            cv2.destroyAllWindows()


def detect(segmenter, check, policy, frame):
    """Segment, pick targets, and drop them all if the scene is unfamiliar."""

    scaled, p = segmenter.predict(frame)
    result = find_weed_targets(p, policy)
    score = None
    if check is not None:
        result, score = check.apply(result)
    return scaled, result, score


def familiarity_text(score) -> str:
    return "" if score is None else f"  unfamiliarity={score:.2f}"


def run_live(args, segmenter, check, policy, controller) -> None:
    """Camera or video: wall-clock timing for cameras, frame timing for files."""

    live = args.source.isdigit()
    capture = cv2.VideoCapture(int(args.source) if live else args.source)
    if not capture.isOpened():
        raise SystemExit(f"Could not open source: {args.source}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 10
    fps = fps if 1 <= fps <= 120 else 10
    recorder, index = Recorder(args.save_dir, args.show, 10 if live else fps), 0
    recent: dict[int, float] = {}
    try:
        while True:
            ok, frame = capture.read()
            captured = time.monotonic() if live else index / fps
            if not ok:
                if live:
                    out = controller.step(captured, None, None, None)
                    recorder.event(t=captured, stop=out["stop"], cancelled=out["cancelled"])
                    print(json.dumps({"stop": out["stop"], "cancelled": out["cancelled"]}))
                break
            scaled, result, score = detect(segmenter, check, policy, frame)
            now = time.monotonic() if live else captured
            out = controller.step(now, captured, measure_frame_quality(scaled).brightness,
                                  result, scaled.shape[0])
            report(recorder, recent, now, out)
            flash = [z for z, t in recent.items() if now - t < 0.3]
            status = f"DRY RUN t={now:.1f}s  targets={len(result.targets)}  stop={out['stop'] or 'no'}"
            status += familiarity_text(score)
            if not recorder.frame(draw(scaled, result, policy, status, flash)):
                break
            index += 1
    except KeyboardInterrupt:
        pass
    finally:
        capture.release()
        recorder.close()
    print(json.dumps({"frames": index}))


def report(recorder, recent, now, out) -> None:
    for kind in ("queued", "fired"):
        for e in out[kind]:
            recorder.event(t=now, kind=kind, **e)
            if kind == "fired":
                recent[e["zone"]] = now
                print(json.dumps({"fired_zone": e["zone"], "t": round(now, 3)}))
    if out["stop"]:
        recorder.event(t=now, kind="stop", reason=out["stop"], cancelled=out["cancelled"])


def run_images(args, segmenter, check, policy) -> None:
    source = Path(args.source)
    paths = sorted(p for p in (source.iterdir() if source.is_dir() else [source])
                   if p.suffix.lower() in IMAGES)
    if args.save_dir:
        args.save_dir.mkdir(parents=True, exist_ok=True)
    for path in paths:
        frame = cv2.imread(str(path))
        if frame is None:
            raise SystemExit(f"Could not read image: {path}")
        scaled, result, score = detect(segmenter, check, policy, frame)
        print(json.dumps({"image": path.name, "hold": result.hold_reason,
                          "unfamiliarity": score,
                          "targets": [t.__dict__ for t in result.targets]}, default=float))
        if args.save_dir:
            status = f"{path.name}  targets={len(result.targets)}  hold={result.hold_reason or 'no'}"
            status += familiarity_text(score)
            cv2.imwrite(str(args.save_dir / f"{path.stem}.jpg"), draw(scaled, result, policy, status))


def run_simulation(args, segmenter, check, policy, controller) -> None:
    """Move a camera window over the stacked held-out frames and score firings.

    Ground truth decides each outcome at the simulated tool position, so timing
    errors count. The frames are joined at seams because they do not overlap.
    """

    from scripts.train_crop_weed import load_pair

    pairs = [load_pair(args.data, i) for i in segmenter.meta["splits"][args.split]]
    strip = np.vstack([f for f, _ in reversed(pairs)])
    truth = np.vstack([m for _, m in reversed(pairs)])
    cfg, fps, window = controller.config, 10.0, 608
    px_s = cfg.speed_mm_s / cfg.mm_per_px
    offset = cfg.tool_offset_mm / cfg.mm_per_px
    if window > strip.shape[0]:
        raise SystemExit("strip too short")
    recorder, recent, fired_log, stops = Recorder(args.save_dir, args.show, fps), {}, [], {}
    latencies, queued, cancelled, frames = [], 0, 0, 0
    # Coast past the end so every queued event reaches the tool.
    travel = strip.shape[0] - window
    duration = travel / px_s
    tick, steps = 0.001, 0

    def top_at(t):
        return strip.shape[0] - window - px_s * t

    def score(events, t):
        for e in events:
            y = round(top_at(t) + window + offset)
            x = round(e["x"])
            outcome = "off_strip"
            if 0 <= y < truth.shape[0]:
                disc = np.zeros(truth.shape, np.uint8)
                cv2.circle(disc, (x, y), 8, 1, -1)
                under = truth[disc.astype(bool)]
                outcome = ("crop" if (under == 1).any() else
                           "weed" if (under == 2).any() else "soil")
            fired_log.append({"t": round(t, 3), "zone": e["zone"], "x": x, "strip_y": y,
                              "outcome": outcome})
            recent[e["zone"]] = t
            recorder.event(kind="fired", **fired_log[-1])

    end = duration + (window + offset) / px_s
    next_frame = 0.0
    dropped = lambda t: args.drop_at is not None and args.drop_at <= t < args.drop_at + 0.5
    pending = None  # (ready_at, captured_at, frame, result, brightness)
    while steps * tick <= end:
        t = steps * tick
        steps += 1
        if dropped(t):
            # The camera is gone: discard work in flight and stop every tick.
            pending = None
            if t + 1e-9 >= next_frame:
                next_frame = t + 1 / fps
                out = controller.step(t, None, None, None)
                stops[out["stop"]] = stops.get(out["stop"], 0) + 1
                cancelled += out["cancelled"]
                recorder.event(t=t, kind="stop", reason=out["stop"], cancelled=out["cancelled"])
                black = np.zeros((window, MODEL_WIDTH, 3), np.uint8)
                cv2.putText(black, f"CAMERA LOST - STOPPED, {out['cancelled']} events cancelled",
                            (200, 300), cv2.FONT_HERSHEY_SIMPLEX, 1, (80, 80, 255), 2)
                recorder.frame(black)
            continue
        if pending and t >= pending[0]:
            _, captured, scaled, result, brightness = pending
            pending = None
            out = controller.step(t, captured, brightness, result, window)
            score(out["fired"], t)
            queued += len(out["queued"])
            for e in out["queued"]:
                recorder.event(t=t, kind="queued", **e)
            if out["stop"]:
                stops[out["stop"]] = stops.get(out["stop"], 0) + 1
                cancelled += out["cancelled"]
                recorder.event(t=t, kind="stop", reason=out["stop"], cancelled=out["cancelled"])
            frames += 1
            flash = [z for z, ft in recent.items() if t - ft < 0.3]
            status = (f"SIMULATED PASS, DRY RUN  t={t:.1f}s  targets={len(result.targets)}  "
                      f"fired={len(fired_log)}  stop={out['stop'] or 'no'}")
            if not recorder.frame(draw(scaled, result, policy, status, flash)):
                break
        top = int(round(top_at(t)))
        if top >= 0 and pending is None and t + 1e-9 >= next_frame:
            next_frame = t + 1 / fps
            started = time.perf_counter()
            scaled, result, _ = detect(segmenter, check, policy, strip[top : top + window])
            measured = time.perf_counter() - started
            latencies.append(measured)
            delay = measured if args.latency_s is None else args.latency_s
            pending = (t + delay, t, scaled, result, measure_frame_quality(scaled).brightness)
        elif top < 0 and pending is None and controller.last_capture is not None:
            # Past the last frame: an idle camera keeps the watchdog satisfied.
            controller.last_capture = t
        out = controller.poll(t)
        if out["cancelled"]:
            cancelled += out["cancelled"]
            stops["watchdog_stale"] = stops.get("watchdog_stale", 0) + 1
            recorder.event(t=t, kind="stop", reason="watchdog_stale", cancelled=out["cancelled"])
        score(out["fired"], t)
    recorder.close()
    outcomes: dict[str, int] = {}
    for f in fired_log:
        outcomes[f["outcome"]] = outcomes.get(f["outcome"], 0) + 1
    summary = {"frames": frames, "queued": queued, "fired": len(fired_log),
               "cancelled": cancelled, "fired_outcomes_vs_ground_truth": outcomes,
               "stops": stops, "device": segmenter.device,        "latency_used_s": "measured" if args.latency_s is None else args.latency_s,
               "median_vision_ms": round(1000 * float(np.median(latencies)), 1),
               "split": args.split, "images": segmenter.meta["splits"][args.split], "controller": cfg.__dict__,
               "policy": policy.__dict__}
    if args.save_dir:
        (args.save_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main() -> int:
    args = parse_args()
    segmenter = Segmenter(args.model, args.device)
    policy = WeedPolicy(guard_px=args.guard_px, lateral_reach_px=args.lateral_reach_px,
                        protect_frame_edges=args.edge_guard)
    check = FamiliarityCheck.load(segmenter, args.familiarity) if args.familiarity else None
    controller = DryRunController(ControllerConfig(
        mm_per_px=args.mm_per_px, speed_mm_s=args.speed_mm_s, tool_offset_mm=args.tool_offset_mm))
    if args.simulate:
        run_simulation(args, segmenter, check, policy, controller)
    elif Path(args.source).is_dir() or Path(args.source).suffix.lower() in IMAGES:
        run_images(args, segmenter, check, policy)
    else:
        run_live(args, segmenter, check, policy, controller)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Show onions (green) and weeds (red) on a running video or a live camera.

  python -m scripts.onion_video --source datasets/video/field.mp4 --show
  python -m scripts.onion_video --source 0 --show
  python -m scripts.onion_video --make-test-video datasets/video/lincoln_test.mp4

Every frame of a file is processed and saved as onion.mp4 plus frames.csv. A camera
always uses its newest frame, so the picture stays live. Display only: no hardware.
Use --fast for about three times the speed at lower accuracy, without the
unfamiliar-scene warning.

Each frame gets one decision from every detector together:
  STOP  person, animal or vehicle in view (COCO YOLO safety model)
  HOLD  harsh light, deep shadow, dim, blurred, unfamiliar or borderline scene, model unsure,
        or vegetation too dense to pick a weed safely
  GO    weed targets (white crosses) would be allowed
"""

from __future__ import annotations

import argparse
import csv
import json
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from dataclasses import replace

from ai_validation.familiarity import FamiliarityCheck
from ai_validation.frame_checks import CheckLimits, decide, uncertain_share
from ai_validation.safety import DEFAULT_SAFETY_MODEL
from ai_validation.segmentation import MODEL_WIDTH, Segmenter
from ai_validation.vision_quality import measure_frame_quality
from ai_validation.weed_targeting import WeedPolicy, find_weed_targets

# onion_safe: trained without colour-rule "draft weed" labels, which taught the older
# all_footage model to paint onion leaves as weed.
CANDIDATES = [Path("runs/onion/onion_safe/best.pt"), Path("runs/onion/all_footage/best.pt")]
DEFAULT_MODEL = next((m for m in CANDIDATES if m.exists()), Path("weights/crop_weed/lincoln_fold4/best.pt"))
STATE_COLOURS = {"GO": (60, 160, 40), "HOLD": (0, 140, 255), "STOP": (30, 30, 220)}
FAST_WIDTH = 832
ONION, WEED = (70, 210, 40), (40, 40, 235)


def make_masks(probabilities: np.ndarray, width_scale: float, threshold: float):
    """Clean onion and weed masks. A pixel is a plant only if the model is confident."""

    label = probabilities.argmax(0)
    confident = probabilities.max(0) >= threshold
    out = []
    minimum = max(4, int(60 * width_scale**2))
    for value in (1, 2):
        mask = ((label == value) & confident).astype(np.uint8)
        count, comp, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        keep = np.zeros(count, bool)
        keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= minimum
        out.append((keep[comp], int(keep.sum())))
    return out


def scaled_policy(width_scale: float) -> WeedPolicy:
    """WeedPolicy pixel values are for the 1216-pixel model width."""

    base = WeedPolicy()
    return replace(base, guard_px=max(1, round(base.guard_px * width_scale)),
                   min_weed_area=max(4, round(base.min_weed_area * width_scale**2)))


def overlay(frame, onion, weed, text: str, decision, targets=(), hazards=(), zones: int = 4):
    tint = frame.copy()
    tint[onion], tint[weed] = ONION, WEED
    out = cv2.addWeighted(tint, 0.5, frame, 0.5, 0)
    for mask, color in ((onion, ONION), (weed, WEED)):
        outline, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, outline, -1, color, 1, cv2.LINE_AA)
    s = out.shape[1] / MODEL_WIDTH
    for x in np.linspace(0, out.shape[1], zones + 1)[1:-1]:
        cv2.line(out, (int(x), 0), (int(x), out.shape[0]), (200, 200, 200), 1, cv2.LINE_AA)
    for t in targets:
        cv2.drawMarker(out, (int(t.x), int(t.y)), (255, 255, 255), cv2.MARKER_CROSS,
                       int(28 * s), max(2, int(3 * s)), cv2.LINE_AA)
    for h in hazards:
        cv2.rectangle(out, h.box[:2], h.box[2:], STATE_COLOURS["STOP"], max(2, int(3 * s)))
        cv2.putText(out, f"{h.name} {h.confidence:.2f}", (h.box[0], max(12, h.box[1] - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s, STATE_COLOURS["STOP"], 2, cv2.LINE_AA)
    bar = int(36 * s)
    cv2.rectangle(out, (0, 0), (out.shape[1], bar), (25, 25, 25), -1)
    cv2.putText(out, text, (10, int(25 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.65 * s, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.rectangle(out, (0, bar), (out.shape[1], 2 * bar), STATE_COLOURS[decision.state], -1)
    cv2.putText(out, decision.text, (10, bar + int(25 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.65 * s,
                (255, 255, 255), 2, cv2.LINE_AA)
    return out


class LatestFrame:
    """Read a camera in the background and hand out only its newest frame."""

    def __init__(self, capture):
        self.capture, self.frame, self.number, self.alive = capture, None, 0, True
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while self.alive:
            ok, frame = self.capture.read()
            if not ok:
                self.alive = False
                break
            with self.lock:
                self.frame, self.number = frame, self.number + 1

    def read(self, seen: int, timeout: float = 3.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self.lock:
                if self.frame is not None and self.number != seen:
                    return True, self.frame, self.number
            if not self.alive:
                break
            time.sleep(0.002)
        return False, None, seen

    def close(self):
        self.alive = False
        self.thread.join(timeout=2)


def open_writer(path: Path, fps: float, size):
    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, size)
        if writer.isOpened():
            return writer
    raise SystemExit("Could not open a video writer")


def make_test_video(path: Path, model: Path, data: Path, fps: int = 30) -> None:
    """Scroll over the four onion frames this model never trained on."""

    from ai_validation.segmentation import resize_to_model

    ids = Segmenter(model, "cpu").meta["splits"]["test"]
    strip = np.vstack([resize_to_model(cv2.imread(str(data / "images" / f"{i}.png"))) for i in reversed(ids)])
    window, speed = 688, 8  # pixels per frame
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = open_writer(path, fps, (MODEL_WIDTH, window))
    tops = range(strip.shape[0] - window, -1, -speed)
    for top in tops:
        writer.write(strip[top : top + window])
    writer.release()
    print(f"{path}: {len(tops)} frames at {fps} fps from {ids} (seams between the four photos)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--source", help="Video file or camera index.")
    parser.add_argument("--make-test-video", type=Path)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--familiarity", type=Path, help="Default: familiarity_v2.pt next to the model.")
    parser.add_argument("--data", type=Path, default=Path("datasets/external/lincoln_onion"))
    parser.add_argument("--conf", type=float, default=0.5)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--every", type=int, default=1, help="Process every Nth frame of a file.")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--save-dir", type=Path, help="Default for files: runs/onion_video/NAME.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--safety-model", type=Path, default=DEFAULT_SAFETY_MODEL)
    parser.add_argument("--no-safety", action="store_true", help="Skip the person/animal check.")
    args = parser.parse_args()
    if bool(args.source) == bool(args.make_test_video):
        parser.error("give exactly one of --source or --make-test-video")
    if args.every < 1:
        parser.error("--every must be 1 or more")
    if not args.model.exists():
        parser.error(f"model not found: {args.model}")
    if args.make_test_video:
        make_test_video(args.make_test_video, args.model, args.data)
        return 0

    live = args.source.isdigit()
    if not live and not Path(args.source).exists():
        parser.error(f"video not found: {args.source}")
    save_dir = args.save_dir or (None if live else Path("runs/onion_video") / Path(args.source).stem)
    if save_dir and save_dir.exists() and any(save_dir.iterdir()):
        raise SystemExit(f"Refusing to overwrite {save_dir}; pass another --save-dir")

    # The unfamiliar-field check was built at full width, so it is off with --fast.
    # Its stored weight hash is for 32-bit weights, so it is attached before halving.
    segmenter = Segmenter(args.model, args.device, width=FAST_WIDTH if args.fast else MODEL_WIDTH)
    check_path = args.familiarity or args.model.with_name("familiarity_v2.pt")
    check = None
    if not args.fast and check_path.exists():
        check = FamiliarityCheck.load(segmenter, check_path)
    limits = CheckLimits(max_go_unfamiliarity=1 / check.margin) if check else CheckLimits()
    if check is None and not args.fast:
        print(f"warning: no unfamiliar-scene file at {check_path}; build it with "
              "python -m scripts.build_onion_familiarity --model " + str(args.model))
    if segmenter.device != "cpu":
        segmenter.model.half()
        segmenter.half = True
    safety = None
    if not args.no_safety:
        if not args.safety_model.exists():
            parser.error(f"safety model not found: {args.safety_model} (or pass --no-safety)")
        from ai_validation.safety import SafetyDetector

        safety = SafetyDetector(args.safety_model, segmenter.device)

    capture = cv2.VideoCapture(int(args.source) if live else args.source)
    if not capture.isOpened():
        raise SystemExit(f"Could not open source: {args.source}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    fps = fps if 1 <= fps <= 240 else 30
    reader = LatestFrame(capture) if live else None
    writer = table = handle = None
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)
        handle = (save_dir / "frames.csv").open("w", newline="")
        table = csv.writer(handle)
        table.writerow(["frame", "seconds", "decision", "reasons", "weed_targets", "onion_regions",
                        "weed_regions", "onion_share", "weed_share", "unfamiliarity", "uncertain_share",
                        "sharpness", "lighting", "hazards", "process_ms"])
    number, index, times, unfamiliar, started = 0, -1, [], 0, time.monotonic()
    states, reason_counts = {"GO": 0, "HOLD": 0, "STOP": 0}, {}
    try:
        while args.max_frames is None or len(times) < args.max_frames:
            if live:
                ok, frame, number = reader.read(number)
                stamp = time.monotonic() - started
                index += 1
            else:
                ok, frame = capture.read()
                index += 1
                stamp = index / fps
                if ok and index % args.every:
                    continue
            if not ok:
                break
            t0 = time.perf_counter()
            scaled, p = segmenter.predict(frame)
            score = check.score() if check else None
            width_scale = scaled.shape[1] / MODEL_WIDTH
            (onion, onions), (weed, weeds) = make_masks(p, width_scale, args.conf)
            quality = measure_frame_quality(cv2.resize(scaled, None, fx=1 / width_scale, fy=1 / width_scale)
                                            if width_scale != 1 else scaled)
            unsure = uncertain_share(scaled, p, args.conf)
            targeting = find_weed_targets(p, scaled_policy(width_scale))
            hazards = safety.check(scaled) if safety else []
            decision = decide(quality, unsure, targeting, score, hazards, limits)
            targets = targeting.targets if decision.state == "GO" else []
            ms = 1000 * (time.perf_counter() - t0)
            times.append(ms)
            unfamiliar += score is not None and score > 1
            states[decision.state] += 1
            for reason in decision.reasons:
                key = "model unsure" if reason.startswith("model unsure") else reason
                reason_counts[key] = reason_counts.get(key, 0) + 1
            text = (f"t={stamp:5.1f}s  onion regions {onions}  weed regions {weeds}  "
                    f"targets {len(targets)}  {1000 / float(np.median(times[-15:])):.0f} fps")
            image = overlay(scaled, onion, weed, text, decision, targets, hazards)
            if save_dir:
                if writer is None:
                    size = (image.shape[1], image.shape[0])
                    writer = open_writer(save_dir / "onion.mp4", 10 if live else fps / args.every, size)
                writer.write(cv2.resize(image, size))
                table.writerow([index, round(stamp, 3), decision.state, "; ".join(decision.reasons),
                                len(targets), onions, weeds, round(float(onion.mean()), 5),
                                round(float(weed.mean()), 5), "" if score is None else round(score, 3),
                                round(unsure, 3), round(quality.blur_score, 1), quality.lighting_tag,
                                "; ".join(f"{h.name} {h.confidence:.2f}" for h in hazards), round(ms, 1)])
            if args.show:
                cv2.imshow("Onion video (q to quit)", image)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        if reader:
            reader.close()
        capture.release()
        if writer is not None:
            writer.release()
        if handle:
            handle.close()
        if args.show:
            cv2.destroyAllWindows()
    if not times:
        raise SystemExit("no frames were read")
    print(json.dumps({"frames": len(times), "median_ms": round(float(np.median(times)), 1),
                      "p95_ms": round(float(np.percentile(times, 95)), 1), "device": segmenter.device,
                      "unfamiliar_frames": None if check is None else unfamiliar,
                      "model": str(args.model), "decisions": states, "hold_reasons": reason_counts,
                      "saved": str(save_dir) if save_dir else None}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

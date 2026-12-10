"""Rebuild the dashboard's saved recordings from clean source videos.

The clips in rover/media are re-encoded from the original footage, with no overlay
burned in, so the dashboard model sees what a camera would. Each clip's outcome in
recordings.json is measured on the encoded clip with the dashboard's own model and
unfamiliar-scene check. Encoding uses macOS avconvert (H.264 MP4, small enough for git).

    python -m scripts.build_recordings
"""
import argparse
import json
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from rover.api import DEFAULTS, Operations
from rover.vision import OnionModel

MEDIA = Path("rover/media")
CLIPS = [
    ("sample-onion-topdown.mp4", "datasets/video/lincoln_test.mp4",
     "Top-down onion field · held-out photos",
     "Lincoln Onions 2017 test photos, CC BY-NC-SA 3.0 (non-commercial)"),
    ("sample-onion-field.mp4", "datasets/video/web/pixabay_onion_field.mp4",
     "Onion field · side view", "Pixabay Content License (Kmeel_com)"),
    ("sample-onion-bed.mp4", "datasets/video/web/vz_onion_bed_field.mp4",
     "Onion bed", "Videos by Vecteezy (watermarked preview)"),
    ("sample-onion-garden.mp4", "datasets/video/web/vz_onion_garden.mp4",
     "Onion garden", "Videos by Vecteezy (watermarked preview)"),
    ("sample-onion-watering.mp4", "datasets/video/web/vz_onion_shoots_watering.mp4",
     "Watering onion shoots", "Videos by Vecteezy (watermarked preview)"),
    ("sample-onion-flowers.mp4", "datasets/video/web/usda_onion_flowers.webm",
     "Onion flowers", "Public domain, USDA (Kirsten Strough)"),
    ("sample-onion-harvest.mp4", "real_onion_field_harvest.mp4",
     "Onion harvest · person in view", "Source not recorded"),
]


def avconvert(source, target, preset, seconds):
    subprocess.run(["avconvert", "--source", str(source), "--output", str(target), "--preset", preset,
                    "--duration", str(seconds), "--replace"], check=True, capture_output=True)


def encode(source, target, preset, seconds):
    target.unlink(missing_ok=True)
    try:
        return avconvert(source, target, preset, seconds)
    except subprocess.CalledProcessError:
        pass  # avconvert cannot read WebM: decode with OpenCV into a temporary MP4 first
    capture = cv2.VideoCapture(str(source))
    fps = capture.get(cv2.CAP_PROP_FPS)
    fps = fps if 1 <= fps <= 60 else 30
    with tempfile.TemporaryDirectory() as folder:
        middle = Path(folder) / "middle.mp4"
        writer = None
        for _ in range(int(seconds * fps)):
            ok, frame = capture.read()
            if not ok:
                break
            if writer is None:
                writer = cv2.VideoWriter(str(middle), cv2.VideoWriter_fourcc(*"avc1"), fps,
                                         (frame.shape[1] // 2 * 2, frame.shape[0] // 2 * 2))
            writer.write(frame[:frame.shape[0] // 2 * 2, :frame.shape[1] // 2 * 2])
        capture.release()
        if writer is None:
            raise SystemExit(f"No frames in {source}")
        writer.release()
        avconvert(middle, target, preset, seconds)


def measure(clip, model, settings, every):
    capture = cv2.VideoCapture(str(clip))
    if not capture.isOpened():
        raise SystemExit(f"Could not open {clip}")
    counts, scores, reasons = [], [], Counter()
    index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if index % every == 0:
            output = model.predict(frame, settings, "video")
            counts.append(output["count"])
            if output.get("familiarity") is not None:
                scores.append(output["familiarity"])
            reasons["unfamiliar scene, onions hidden" if output["reason"].startswith("Unfamiliar")
                    else "familiar scene, onions reported"] += 1
        index += 1
    capture.release()
    if not counts:
        raise SystemExit(f"No frames in {clip}")
    return dict(frames=len(counts), decisions={"HOLD": len(counts)},
                onion_min=min(counts), onion_max=max(counts),
                unfamiliarity_median=round(float(np.median(scores)), 3) if scores else None,
                frequent_reason=reasons.most_common(1)[0][0])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--preset", default="Preset640x480", help="avconvert preset (fits within).")
    parser.add_argument("--seconds", type=float, default=10)
    parser.add_argument("--every", type=int, default=10, help="Score every Nth frame.")
    args = parser.parse_args()
    weights = Operations.default_weights()
    if not weights:
        raise SystemExit("No default onion model found (runs/onion/onion_safe/best.pt)")
    model = OnionModel()
    model.load(weights)
    settings = {**DEFAULTS, "confidence": .32}
    records = []
    for name, source, label, credit in CLIPS:
        if not Path(source).is_file():
            print(f"skip {name}: {source} not found")
            continue
        encode(source, MEDIA / name, args.preset, args.seconds)
        outcome = measure(MEDIA / name, model, settings, args.every)
        records.append(dict(filename=name, label=label, source=source, credit=credit,
                            model=Path(weights).parent.name, outcome=outcome))
        print(name, outcome)
    (MEDIA / "recordings.json").write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    main()

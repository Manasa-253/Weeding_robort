"""Run one checkpoint over a folder of stills and log everything needed to repeat it.

Uses the same inference, targeting, and overlay code as `scripts.run_detection`,
but opens no window and writes one overlay per image ID. If a reference-point CSV
(image_id, zone, reference) is given, emitted and suppressed points are scored
against it. `reference` is on_crop, near_crop, clear, or ambiguous; ambiguous
points are never scored.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import time
from pathlib import Path

import cv2

from scripts.run_detection import (
    analyze_frame,
    is_image_source,
    set_workspace_ultralytics_config,
)

OUTCOMES = {
    ("on_crop", True): "unsafe_point_on_crop",
    ("on_crop", False): "correctly_protected",
    ("near_crop", True): "unprotected_within_guard",
    ("near_crop", False): "correctly_protected",
    ("clear", True): "correctly_open",
    ("clear", False): "unnecessarily_blocked",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True, help="Folder of stills.")
    parser.add_argument("--save-dir", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="Reference-point CSV.")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--zones", type=int, default=4)
    parser.add_argument("--roi-top", type=float, default=0.35)
    parser.add_argument("--guard-px", type=float, default=32.0)
    return parser.parse_args()


def classify_point(reference: str, emitted: bool) -> str:
    """Name the outcome of one zone point against its reference."""

    if reference == "ambiguous":
        return "not_scored"
    return OUTCOMES[(reference, emitted)]


def load_reference(path: Path) -> dict[tuple[str, int], str]:
    with path.open(newline="") as handle:
        return {
            (row["image_id"], int(row["zone"])): row["reference"]
            for row in csv.DictReader(handle)
        }


def main() -> int:
    args = parse_args()
    if args.save_dir.exists() and any(args.save_dir.iterdir()):
        raise SystemExit(f"Refusing to overwrite non-empty folder: {args.save_dir}")
    images = sorted(p for p in args.images.iterdir() if is_image_source(p.name))
    if not images:
        raise SystemExit(f"No images in {args.images}")

    set_workspace_ultralytics_config()
    import torch
    import ultralytics
    from ultralytics import YOLO

    model = YOLO(str(args.model))
    model(cv2.imread(str(images[0])), conf=args.conf, verbose=False)  # warm-up
    reference = load_reference(args.reference) if args.reference else {}
    overlay_dir = args.save_dir / "overlays"
    overlay_dir.mkdir(parents=True, exist_ok=True)

    records, points = [], []
    for path in images:
        frame = cv2.imread(str(path))
        if frame is None:
            raise SystemExit(f"Could not read image: {path}")
        image_id = path.stem.split("_")[0]
        start = time.perf_counter()
        annotated, detections, targets, quality = analyze_frame(model, frame, args)
        elapsed_ms = (time.perf_counter() - start) * 1000
        cv2.imwrite(str(overlay_dir / path.name), annotated)
        emitted = {target.zone_index + 1 for target in targets}
        records.append(
            {
                "image_id": image_id,
                "file": path.name,
                "sha256": sha256(path),
                "width": frame.shape[1],
                "height": frame.shape[0],
                "lighting": quality.lighting_tag,
                "brightness": round(quality.brightness, 1),
                "shadow_ratio": round(quality.shadow_ratio, 3),
                "highlight_ratio": round(quality.highlight_ratio, 3),
                "blur_score": round(quality.blur_score, 1),
                "pipeline_ms": round(elapsed_ms, 1),
                "detections": [
                    {
                        "label": d.label,
                        "confidence": round(d.confidence, 4),
                        "xyxy": [round(v, 1) for v in (d.x1, d.y1, d.x2, d.y2)],
                    }
                    for d in detections
                ],
                "emitted_zones": sorted(emitted),
            }
        )
        for zone in range(1, args.zones + 1):
            label = reference.get((image_id, zone))
            points.append(
                {
                    "image_id": image_id,
                    "zone": zone,
                    "emitted": zone in emitted,
                    "reference": label or "",
                    "outcome": classify_point(label, zone in emitted) if label else "",
                }
            )

    counts: dict[str, int] = {}
    for point in points:
        if point["outcome"]:
            counts[point["outcome"]] = counts.get(point["outcome"], 0) + 1
    settings = {
        "model": str(args.model),
        "model_sha256": sha256(args.model),
        "model_task": model.task,
        "class_names": model.names,
        "conf": args.conf,
        "zones": args.zones,
        "roi_top": args.roi_top,
        "guard_px": args.guard_px,
        "images": str(args.images),
        "image_count": len(images),
        "reference": str(args.reference) if args.reference else None,
        "device": str(next(model.model.parameters()).device),
        "imgsz": model.predictor.args.imgsz,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "ultralytics": ultralytics.__version__,
        "opencv": cv2.__version__,
    }
    write_json(args.save_dir / "settings.json", settings)
    write_json(args.save_dir / "predictions.json", records)
    with (args.save_dir / "points.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(points[0]))
        writer.writeheader()
        writer.writerows(points)
    print(json.dumps({"images": len(images), "point_outcomes": counts}, indent=2))
    return 0


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())

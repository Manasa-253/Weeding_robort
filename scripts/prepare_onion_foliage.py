"""Convert OnionFoliageSET COCO polygons to a one-class YOLO segmentation dataset."""
import argparse
import json
import math
import shutil
from pathlib import Path

import yaml

SPLITS = {"train": "Train.json", "val": "Validation.json", "test": "Test.json"}


def prepare(images, annotations, output, category_id):
    images = images.resolve()
    output = output.resolve()
    if output.exists():
        raise ValueError("Choose a new output folder")
    indexed = {}
    for path in images.rglob("*"):
        if path.is_file():
            indexed.setdefault(path.name, []).append(path)

    plans, seen = [], set()
    for split, filename in SPLITS.items():
        coco = json.loads((annotations / filename).read_text())
        if category_id not in {item["id"] for item in coco["categories"]}:
            raise ValueError(f"Unknown category ID in {filename}")
        labels = {}
        for item in coco["annotations"]:
            if item["category_id"] == category_id:
                if item.get("iscrowd") or not isinstance(item["segmentation"], list):
                    raise ValueError("Selected annotation requires polygon segmentation")
                if len(item["segmentation"]) != 1:
                    raise ValueError("A YOLO instance needs one polygon. Review multipart annotations first")
                labels.setdefault(item["image_id"], []).extend(item["segmentation"])
        for image in coco["images"]:
            name = Path(image["file_name"]).name
            candidates = indexed.get(name, [])
            if len(candidates) != 1:
                raise ValueError(f"Expected one extracted image named {name}")
            source = candidates[0]
            if source in seen:
                raise ValueError(f"Repeated image across COCO entries: {name}")
            seen.add(source)
            w, h = image["width"], image["height"]
            if w <= 0 or h <= 0:
                raise ValueError(f"Invalid dimensions for {name}")
            lines = []
            for polygon in labels.get(image["id"], []):
                if len(polygon) < 6 or len(polygon) % 2 or not all(map(math.isfinite, polygon)):
                    raise ValueError(f"Invalid polygon for {name}")
                points = [value / (h if index % 2 else w) for index, value in enumerate(polygon)]
                if any(not 0 <= value <= 1 for value in points):
                    raise ValueError(f"Polygon outside image: {name}")
                lines.append("0 " + " ".join(f"{value:.8f}" for value in points))
            target = f"{image['id']}_{name}"
            plans.append((split, source, target, "\n".join(lines)))
    output.mkdir(parents=True)
    for split in SPLITS:
        (output / "images" / split).mkdir(parents=True)
        (output / "labels" / split).mkdir(parents=True)
    for split, source, name, lines in plans:
        shutil.copyfile(source, output / "images" / split / name)
        (output / "labels" / split / Path(name).with_suffix(".txt")).write_text(lines)
    (output / "data.yaml").write_text(yaml.safe_dump({
        "path": str(output), **{split: f"images/{split}" for split in SPLITS}, "names": {0: "onion"}
    }))
    return len(plans)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--category-id", type=int, required=True)
    args = parser.parse_args()
    try:
        print(f"Prepared {prepare(args.images, args.annotations, args.output, args.category_id)} images")
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

"""Download and unpack the Lincoln Onions 2017 images and masks.

Source: Project-AgML/onion_weed_segmentation on Hugging Face. The original page
lists CC BY-NC-SA 3.0 (non-commercial). Cite Bosilj et al., Journal of Field
Robotics 37(1), 2020. Needs `pip install pyarrow` and about 300 MB of disk.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

URL = ("https://huggingface.co/datasets/Project-AgML/onion_weed_segmentation/"
       "resolve/main/data/train-00000-of-00001.parquet")
SHA256 = "8d5a0f6eea5f2e17069c15c6b4e3f0d6f75b74eb9d8b04b300e611c6fea2d271"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("datasets/external/lincoln_onion"))
    args = parser.parse_args()
    import cv2
    import numpy as np
    import pyarrow.parquet as pq

    (args.out / "images").mkdir(parents=True, exist_ok=True)
    (args.out / "masks").mkdir(exist_ok=True)
    parquet = args.out / "onion.parquet"
    if not parquet.exists():
        request = urllib.request.Request(URL, headers={"User-Agent": "dataset-fetch/1.0"})
        parquet.write_bytes(urllib.request.urlopen(request).read())
    if hashlib.sha256(parquet.read_bytes()).hexdigest() != SHA256:
        raise SystemExit(f"Checksum mismatch: {parquet}")
    order = []
    for index, row in enumerate(pq.read_table(parquet).to_pylist()):
        name = f"lo{index:02d}"
        for key, folder in (("image", "images"), ("mask", "masks")):
            data = np.frombuffer(row[key]["bytes"], np.uint8)
            flag = cv2.IMREAD_COLOR if key == "image" else cv2.IMREAD_UNCHANGED
            cv2.imwrite(str(args.out / folder / f"{name}.png"), cv2.imdecode(data, flag))
        order.append({"source": row["image"]["path"], "id": name})
    order.sort(key=lambda r: (r["source"], r["id"]))
    (args.out / "order.json").write_text(json.dumps(order, indent=1))
    print(f"{len(order)} images in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

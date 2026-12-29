"""Compare onion pixel filters on Lincoln fold 4. Never tune on the test split."""
from pathlib import Path

import numpy as np

from rover.vision import OnionModel
from scripts.train_onion import fold_ids, load_lincoln

ROOT = Path("datasets/external/lincoln_onion")
MODELS = ("runs/onion/onion_safe/best.pt", "weights/crop_weed/lincoln_fold4/best.pt")
THRESHOLDS = (.5, .6, .7, .75, .8, .85, .9, .925, .95, .975, .99)


def evaluate(path, ids, thresholds):
    model = OnionModel()
    model.load(path, "cpu")
    counts = {t: np.zeros(3, dtype=np.int64) for t in thresholds}
    withheld = 0
    for image_id in ids:
        frame, labels = load_lincoln(ROOT, image_id)
        _, scores = model.model.predict(frame)
        accepted = model.check is None or model._familiarity() <= 1 / model.check.margin
        withheld += int(not accepted)
        truth = labels == 1
        onion = (scores.argmax(0) == 1) & accepted
        for threshold, totals in counts.items():
            mask = (scores[1] >= threshold) & onion
            _, kept = model._regions(mask.astype(np.uint8), scores[1], (1, 1),
                                     model.MIN_AREA, 0)
            predicted = kept > 0
            totals += [(truth & predicted).sum(), predicted.sum(), truth.sum()]
    print(path, 'withheld', withheld, 'of', len(ids), flush=True)
    for threshold, (tp, positives, actual) in counts.items():
        precision = tp / max(1, positives)
        recall = tp / max(1, actual)
        iou = tp / max(1, positives + actual - tp)
        print(f'{threshold:.3f}  precision {precision:.2%}  recall {recall:.2%}  IoU {iou:.2%}', flush=True)
        yield precision, recall, iou, path, threshold


def main():
    splits = fold_ids(ROOT, 4)
    print("Validation")
    rows = [row for path in MODELS for row in evaluate(path, splits["val"], THRESHOLDS)]
    eligible = [row for row in rows if row[1] >= .5]
    if not eligible:
        print("No candidate retained half the onion pixels.")
        return
    candidates = {}
    for name, row in (("Best overlap", max(rows, key=lambda r: r[2])),
                      ("Best precision with recall >= 50%", max(eligible)),
                      ("Highest precision", max(rows))):
        path, threshold = row[-2:]
        print(name, path, threshold)
        candidates.setdefault(path, set()).add(threshold)
    print("Test")
    for path, thresholds in candidates.items():
        list(evaluate(path, splits["test"], sorted(thresholds)))


if __name__ == "__main__":
    main()

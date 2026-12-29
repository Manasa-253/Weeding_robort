"""Image-space review only. No actuator commands."""
import cv2
import numpy as np


def assess(crop, weed, margin, checked):
    diameter = 2 * margin + 1
    guard = cv2.dilate(crop, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(weed)
    blocked = set(np.unique(labels[guard > 0]))
    targets = []
    if checked and crop.any():
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if i in blocked or area < 60:
                continue
            region = (labels[y:y+h, x:x+w] == i).astype(np.uint8)
            depth = cv2.distanceTransform(np.pad(region, 1), cv2.DIST_L2, 5)
            row, col = np.unravel_index(depth.argmax(), depth.shape)
            targets.append((int(x + col - 1), int(y + row - 1)))
    return guard, targets, n - 1 - len(targets)

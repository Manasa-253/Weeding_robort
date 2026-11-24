"""Realistic image changes for calibrating and testing the unfamiliar-field check."""

from __future__ import annotations

import random

import cv2
import numpy as np


def _clip(image):
    return np.clip(image, 0, 255).astype(np.uint8)


def random_change(frame: np.ndarray, rng: random.Random) -> np.ndarray:
    """Apply a mild random mix of light, colour, focus, noise, and compression."""

    height, width = frame.shape[:2]
    zoom = rng.uniform(1.0, 1.5)
    h, w = int(height / zoom), int(width / zoom)
    y, x = rng.randint(0, height - h), rng.randint(0, width - w)
    out = cv2.resize(frame[y : y + h, x : x + w], (width, height))
    if rng.random() < 0.5:
        out = out[::-1, ::-1]
    if rng.random() < 0.5:
        out = out[:, ::-1]
    cast = np.array([rng.uniform(0.75, 1.25) for _ in range(3)])
    out = _clip(out * cast * rng.uniform(0.6, 1.4))
    if rng.random() < 0.5:
        out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.5, 1.5) * width / 1216)
    if rng.random() < 0.5:
        noise = np.random.default_rng(rng.randrange(1 << 30)).normal(0, rng.uniform(3, 15), out.shape)
        out = _clip(out + noise)
    if rng.random() < 0.5:
        quality = [cv2.IMWRITE_JPEG_QUALITY, rng.randint(40, 90)]
        out = cv2.imdecode(cv2.imencode(".jpg", out, quality)[1], cv2.IMREAD_COLOR)
    return np.ascontiguousarray(out)


# Fixed test changes. The last two are strong enough that stopping is reasonable.
MILD = {
    "dark x0.6": lambda i: _clip(i * 0.6),
    "bright x1.4": lambda i: _clip(i * 1.4),
    "warm cast": lambda i: _clip(i * np.array([0.75, 1, 1.25])),
    "blur 1.5px": lambda i: cv2.GaussianBlur(i, (0, 0), 1.5),
    "noise sd15": lambda i: _clip(i + np.random.default_rng(0).normal(0, 15, i.shape)),
    "jpeg q40": lambda i: cv2.imdecode(cv2.imencode(".jpg", i, [1, 40])[1], 1),
    "rotate 180": lambda i: np.ascontiguousarray(i[::-1, ::-1]),
}
STRONG = {
    "dark x0.35": lambda i: _clip(i * 0.35),
    "blur 4px": lambda i: cv2.GaussianBlur(i, (0, 0), 4),
}

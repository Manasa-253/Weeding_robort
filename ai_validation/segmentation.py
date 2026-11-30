"""Crop/weed semantic segmentation: a U-Net with a ResNet-18 encoder."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18

CLASSES = ("soil", "crop", "weed")
MODEL_WIDTH = 1216
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def _block(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class CropWeedNet(nn.Module):
    """Predict soil, crop, and weed logits at input resolution."""

    def __init__(self, pretrained: bool = False):
        super().__init__()
        encoder = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.stem = nn.Sequential(encoder.conv1, encoder.bn1, encoder.relu)
        self.pool = encoder.maxpool
        self.layers = nn.ModuleList(
            [encoder.layer1, encoder.layer2, encoder.layer3, encoder.layer4]
        )
        self.full = _block(3, 16)
        self.up = nn.ModuleList(
            [
                _block(512 + 256, 192),
                _block(192 + 128, 96),
                _block(96 + 64, 64),
                _block(64 + 64, 48),
                _block(48 + 16, 32),
            ]
        )
        self.head = nn.Conv2d(32, len(CLASSES), 1)

    def forward(self, x):
        skips = [self.full(x), self.stem(x)]
        y = self.pool(skips[-1])
        for layer in self.layers:
            y = layer(y)
            skips.append(y)
        y = skips.pop()
        for block in self.up:
            skip = skips.pop()
            y = F.interpolate(y, size=skip.shape[-2:], mode="nearest")
            y = block(torch.cat([y, skip], 1))
        return self.head(y)


def pick_device(name: str = "auto") -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def to_tensor(frame_bgr: np.ndarray) -> torch.Tensor:
    rgb = frame_bgr[..., ::-1].astype(np.float32) / 255
    return torch.from_numpy(((rgb - MEAN) / STD).transpose(2, 0, 1).copy())


def resize_to_model(
    frame: np.ndarray, interpolation=cv2.INTER_AREA, width: int = MODEL_WIDTH
) -> np.ndarray:
    """Scale to the model width; height is rounded to a multiple of 32."""

    height = max(32, round(frame.shape[0] * width / frame.shape[1] / 32) * 32)
    return cv2.resize(frame, (width, height), interpolation=interpolation)


class Segmenter:
    """Load a checkpoint and return class probabilities for BGR frames."""

    width, half = MODEL_WIDTH, False

    def __init__(self, checkpoint: Path | str, device: str = "auto", half: bool = False,
                 width: int = MODEL_WIDTH):
        if width < 32 or width % 32:
            raise ValueError("width must be a multiple of 32")
        self.device, self.width = pick_device(device), width
        self.half = half and self.device != "cpu"  # half precision is slow on a CPU
        state = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
        self.model = CropWeedNet()
        self.model.load_state_dict(state["model"])
        self.model.eval().to(self.device)
        if self.half:
            self.model.half()
        self.meta = {k: v for k, v in state.items() if k != "model"}

    def predict(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (model-scale frame, probabilities[3, H, W])."""

        if frame_bgr is None or frame_bgr.size == 0:
            raise ValueError("frame must not be empty")
        scaled = resize_to_model(frame_bgr, width=self.width)
        tensor = to_tensor(scaled)[None].to(self.device)
        with torch.inference_mode():
            logits = self.model(tensor.half() if self.half else tensor)
            probabilities = logits.float().softmax(1)[0].cpu().numpy()
        return scaled, probabilities

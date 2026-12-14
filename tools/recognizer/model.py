"""Cell recognizer shared by training, export and tests.

The preprocessing and decoding here are the contract the Rust runtime
re-implements (`exam_infrastructure::recognition`); change them together.

- Input: an RGB crop of one field (score cell, `Not:` total or student number).
- Preprocess: bilinear resize (pixel-centre aligned, edge-clamped) to
  INPUT_HEIGHT, width scaled by the same factor (rounded half up) and clamped to
  [MIN_WIDTH, MAX_WIDTH]; for models trained with it, `normalize_light`
  (paper brightness divided out, then the ink stretched to full contrast);
  pad on the right with white to a multiple of
  WIDTH_MULTIPLE; scale to [-1, 1]; NCHW float32.
- Output: per-frame class probabilities, shape (batch, time, classes);
  class 0 is the CTC blank, then ALPHABET.
- Decode: greedy CTC (argmax, collapse repeats, drop blanks) over the blank
  and the characters allowed for the field (FIELD_ALPHABETS); other classes
  are ignored, not renormalised. Confidence is that of the least certain
  character read (its best frame), at most the smallest share of a frame left
  to the allowed characters; for a blank cell the minimum over frames of the
  winning probability.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
import torch
from torch import nn

ALPHABET = "0123456789.~"  # "." = any decimal separator, "~" = a crossed-out correction is present
# Characters each field may contain; decoding ignores the others (a student
# number never has a decimal point or a correction marker).
FIELD_ALPHABETS = {"score": ALPHABET, "total": ALPHABET, "number": "0123456789"}
BLANK = 0
INPUT_HEIGHT = 32
MIN_WIDTH = 16
MAX_WIDTH = 512
WIDTH_MULTIPLE = 4
# Side of the square window the paper's brightness is estimated over, in
# pixels of the INPUT_HEIGHT-high image: wider than a pen stroke, narrower
# than a shadow's extent.
LIGHT_WINDOW = 9
# Ink darker than this share of the darkest-to-paper range is stretched to it.
LIGHT_LOW, LIGHT_HIGH = 0.01, 0.99
# The stretch never multiplies contrast by more than this (noise on blank paper
# would otherwise become strokes).
LIGHT_MAX_GAIN = 8.0


def label_text(written: str, corrected: bool) -> str:
    """Training target for a crop: decimal commas become '.', corrections get a '~' prefix."""
    text = written.replace(",", ".")
    return f"~{text}" if corrected else text


def encode(text: str) -> list[int]:
    return [ALPHABET.index(char) + 1 for char in text]


def resize_bilinear(image: np.ndarray, height: int, width: int) -> np.ndarray:
    """Pixel-centre aligned bilinear resize with edge clamping (no antialiasing)."""
    src_h, src_w = image.shape[:2]
    ys = np.clip((np.arange(height) + 0.5) * src_h / height - 0.5, 0, src_h - 1)
    xs = np.clip((np.arange(width) + 0.5) * src_w / width - 0.5, 0, src_w - 1)
    y0, x0 = np.floor(ys).astype(int), np.floor(xs).astype(int)
    y1, x1 = np.minimum(y0 + 1, src_h - 1), np.minimum(x0 + 1, src_w - 1)
    wy, wx = (ys - y0)[:, None, None], (xs - x0)[None, :, None]
    image = image.astype(np.float32)
    top = image[y0][:, x0] * (1 - wx) + image[y0][:, x1] * wx
    bottom = image[y1][:, x0] * (1 - wx) + image[y1][:, x1] * wx
    return top * (1 - wy) + bottom * wy


def target_width(src_h: int, src_w: int) -> int:
    # Round half up explicitly: Python's round() rounds half to even, which the
    # Rust runtime would not reproduce.
    scaled = math.floor(src_w * INPUT_HEIGHT / src_h + 0.5)
    return int(min(MAX_WIDTH, max(MIN_WIDTH, scaled)))


def normalize_light(image: np.ndarray) -> np.ndarray:
    """float32 HxWx3 in [0, 255], lit evenly: dark exposure, a shadow over part
    of the cell and a pale pen all come out as dark ink on white paper.

    The paper's brightness at each pixel is the greyscale closing (maximum,
    then minimum, over a LIGHT_WINDOW square clipped to the image) of each
    channel: it fills in the ink and keeps a shadow's edge where it is. The
    image is divided by it, then stretched about the paper: the LIGHT_HIGH-th
    grey (channel mean) stays white and the LIGHT_LOW-th darkest becomes
    black, at most LIGHT_MAX_GAIN times (a blank cell stays blank). Percentiles are the sorted value at
    floor(share * (count - 1))."""
    kernel = np.ones((LIGHT_WINDOW, LIGHT_WINDOW), np.uint8)
    paper = cv2.erode(cv2.dilate(image, kernel), kernel)  # outside the image is ignored
    even = np.minimum(image / np.maximum(paper, 1.0) * 255.0, 255.0)
    grey = np.sort(even.mean(axis=2), axis=None)
    low = grey[int(math.floor(LIGHT_LOW * (grey.size - 1)))]
    high = grey[int(math.floor(LIGHT_HIGH * (grey.size - 1)))]
    gain = 255.0 / max(high - low, 255.0 / LIGHT_MAX_GAIN)
    return np.clip(255.0 - (high - even) * gain, 0.0, 255.0).astype(np.float32)


LIGHT_METADATA = "light_normalized"


def onnx_light(session) -> bool:
    """Whether an exported model (an onnxruntime session) reads light-normalized
    input: `export_onnx` writes it into the ONNX metadata, which the Rust
    runtime also reads."""
    return session.get_modelmeta().custom_metadata_map.get(LIGHT_METADATA) == "true"


def preprocess(rgb: np.ndarray, light: bool = False) -> np.ndarray:
    """uint8 HxWx3 RGB crop -> float32 3 x INPUT_HEIGHT x W tensor in [-1, 1].
    `light`: even out the lighting (`normalize_light`), for models trained so."""
    width = target_width(*rgb.shape[:2])
    resized = resize_bilinear(rgb, INPUT_HEIGHT, width)
    if light:
        resized = normalize_light(resized)
    padded_width = -(-width // WIDTH_MULTIPLE) * WIDTH_MULTIPLE
    if padded_width > width:
        resized = np.pad(resized, ((0, 0), (0, padded_width - width), (0, 0)), constant_values=255.0)
    return (resized.transpose(2, 0, 1) / 127.5 - 1.0).astype(np.float32)


def decode(probabilities: np.ndarray, allowed: str = ALPHABET) -> tuple[str, float]:
    """Greedy CTC decode of one (time, classes) probability matrix."""
    if allowed != ALPHABET:
        keep = [BLANK] + [ALPHABET.index(char) + 1 for char in allowed]
        masked = np.zeros_like(probabilities)
        masked[:, keep] = probabilities[:, keep]
        probabilities = masked
    allowed_share = float(probabilities.sum(axis=1).min()) if len(probabilities) else 0.0
    best = probabilities.argmax(axis=1)
    winning = probabilities.max(axis=1)
    # The least certain character (each at its best frame); a blank cell
    # keeps the minimum over all frames.
    chars, previous, runs = [], BLANK, []
    for index, probability in zip(best, winning):
        if index != BLANK and index != previous:
            chars.append(ALPHABET[index - 1])
            runs.append(float(probability))
        elif index != BLANK:
            runs[-1] = max(runs[-1], float(probability))
        previous = index
    if runs:
        confidence = min(min(runs), allowed_share)
    else:
        confidence = float(winning.min()) if len(best) else 0.0
    return "".join(chars), confidence


def _block(inputs: int, outputs: int) -> list[nn.Module]:
    return [nn.Conv2d(inputs, outputs, 3, padding=1, bias=False), nn.BatchNorm2d(outputs), nn.ReLU(inplace=True)]


class DigitCRNN(nn.Module):
    """Fully convolutional CTC recognizer: height 32 -> 1, width / 4 time steps.

    `width` scales every channel count; 1.0 is the original model (v1-v3).
    """

    def __init__(self, classes: int = len(ALPHABET) + 1, width: float = 1.0) -> None:
        super().__init__()
        c = lambda n: int(round(n * width))  # noqa: E731
        self.width = width
        self.features = nn.Sequential(
            *_block(3, c(32)), nn.MaxPool2d(2),
            *_block(c(32), c(64)), nn.MaxPool2d(2),
            *_block(c(64), c(128)), *_block(c(128), c(128)), nn.MaxPool2d((2, 1)),
            *_block(c(128), c(160)), nn.MaxPool2d((2, 1)),
            nn.Conv2d(c(160), c(160), (2, 1), bias=False), nn.BatchNorm2d(c(160)), nn.ReLU(inplace=True),
        )
        self.sequence = nn.Sequential(
            nn.Conv1d(c(160), c(160), 3, padding=1), nn.ReLU(inplace=True), nn.Dropout(0.1),
            nn.Conv1d(c(160), c(160), 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv1d(c(160), classes, 1),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Returns logits of shape (batch, time, classes)."""
        features = self.features(images).squeeze(2)
        return self.sequence(features).permute(0, 2, 1)


class ExportedRecognizer(nn.Module):
    """What ships: probabilities instead of logits, so runtimes only need argmax/min."""

    def __init__(self, model: DigitCRNN) -> None:
        super().__init__()
        self.model = model

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.model(images).softmax(dim=2)

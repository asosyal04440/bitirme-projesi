#!/usr/bin/env python3
"""Stress tests no recognizer here was tuned on: real bank checks, and the
standard image corruption suite.

    .venv/Scripts/python tools/recognizer/stress_test.py \
        --orand data/raw/orand/ORAND-CAR-2014 \
        --cvl data/raw/cvl/strings-eval/cvl-strings-eval \
        --exclude-writers-from data/raw/cvl/strings-train data/raw/cvl/cvl-single \
        --out models/stress-test.json

1. ORAND-CAR-2014 (ICFHR 2014 digit string competition): amounts handwritten
   on real Uruguayan (CAR-A) and Chilean (CAR-B) bank checks, scanned at
   200 dpi, over security patterns, lines, separators and dashes. Writers,
   pens, paper and scanner are all new to every model. Only the test parts are
   read. CC BY-NC-ND 4.0: used for evaluation only, never trained on or
   redistributed.
2. The ImageNet-C corruptions (Hendrycks & Dietterich 2019, `imagecorruptions`
   package), 19 kinds at 5 severities, on CVL strings by unseen writers. The
   subset is disjoint from the 500 strings the two-model rule was chosen on.

Models: digit-crnn-v4 alone, the light-normalized digit-crnn-v5b alone, the
two together as the app reads score cells (`two-model`, the rule of
`CellRecognizer::with_light_model`), and PaddleOCR PP-OCRv4 (`--no-paddle`
leaves it out: it is the slowest).
All decode digits only.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from compare_models import Paddle, read_rgb, samples, writer  # noqa: E402
from model import INPUT_HEIGHT, decode, onnx_light, preprocess, resize_bilinear, target_width  # noqa: E402
from train import character_errors  # noqa: E402

DIGITS = "0123456789"
CONFIDENT = 0.9
SEVERITIES = (1, 2, 3, 4, 5)
# The rule of `CellRecognizer::with_light_model` (recognition.rs) for score
# and total cells: v5b reads first; v4 is asked when v5b is below this and the
# crop is neither dark nor faint, and the more confident reading is kept.
LIGHT_TRUSTED_FROM = 0.9
HARD_PAPER = 150.0
HARD_CONTRAST = 40.0
# The strings `robustness.py --limit 500` reads: the two-model rule was chosen on them.
TUNING_LIMIT = 500


class Onnx:
    def __init__(self, path: Path) -> None:
        import onnxruntime as ort

        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.light = onnx_light(self.session)

    def read(self, rgb: np.ndarray) -> tuple[str, float]:
        tensor = preprocess(rgb, self.light)[None]
        return decode(self.session.run(None, {"image": tensor})[0][0], DIGITS)


def hard_light(rgb: np.ndarray) -> bool:
    resized = resize_bilinear(rgb, INPUT_HEIGHT, target_width(*rgb.shape[:2]))
    kernel = np.ones((9, 9), np.uint8)
    paper = cv2.erode(cv2.dilate(resized, kernel), kernel).mean(axis=2)
    grey = resized.mean(axis=2)
    return bool(
        np.median(paper) < HARD_PAPER or np.percentile(grey, 99) - np.percentile(grey, 1) < HARD_CONTRAST
    )


def read_all(models: dict, rgb: np.ndarray) -> dict[str, tuple[str, float]]:
    readings = {name: model.read(rgb) for name, model in models.items()}
    plain, light = readings["digit-crnn-v4"], readings["digit-crnn-v5b"]
    if light[1] >= LIGHT_TRUSTED_FROM or hard_light(rgb):
        readings["two-model (v5b + v4)"] = light
    else:
        readings["two-model (v5b + v4)"] = plain if plain[1] > light[1] else light
    return readings


def score(readings: list[tuple[str, float]], truths: list[str]) -> dict:
    exact = sum(text == truth for (text, _), truth in zip(readings, truths))
    errors = sum(character_errors(text, truth) for (text, _), truth in zip(readings, truths))
    confident = [(text, truth) for (text, conf), truth in zip(readings, truths) if conf >= CONFIDENT]
    return {
        "exact_match": round(exact / len(truths), 4),
        "cer": round(errors / max(1, sum(len(t) for t in truths)), 4),
        "confident_share": round(len(confident) / len(truths), 4),
        "silent_errors": round(sum(t != g for t, g in confident) / max(1, len(confident)), 4),
    }


def evaluate(models: dict, images: list[np.ndarray], truths: list[str]) -> dict[str, dict]:
    per_model: dict[str, list] = {}
    for image in images:
        for name, reading in read_all(models, image).items():
            per_model.setdefault(name, []).append(reading)
    return {name: score(readings, truths) for name, readings in per_model.items()}


def orand(root: Path, part: str) -> tuple[list[np.ndarray], list[str]]:
    letter = part[-1].lower()
    folder = root / part
    images, truths = [], []
    for line in (folder / f"{letter}_test_gt.txt").read_text(encoding="utf-8").splitlines():
        name, truth = line.split("\t")
        images.append(read_rgb(folder / f"{letter}_test_images" / name))
        truths.append(truth.strip())
    return images, truths


def corrupted_cvl(cvl: Path, excluded: set[str], limit: int):
    every = samples(cvl, excluded, None)
    tuning = {path for path, _ in samples(cvl, excluded, TUNING_LIMIT)}
    rest = [item for item in every if item[0] not in tuning]
    step = len(rest) / limit
    chosen = [rest[int(i * step)] for i in range(min(limit, len(rest)))]
    return [read_rgb(path) for path, _ in chosen], [truth for _, truth in chosen]


def _patch_imagecorruptions() -> None:
    """imagecorruptions 1.1.2 calls `gaussian(..., multichannel=True)`, which
    scikit-image 0.19+ spells `channel_axis=-1`, and `np.float_`."""
    import imagecorruptions.corruptions as corruptions
    from skimage.filters import gaussian

    def compatible(image, *args, multichannel=None, **kwargs):
        if multichannel:
            kwargs.setdefault("channel_axis", -1)
        return gaussian(image, *args, **kwargs)

    corruptions.gaussian = compatible
    if not hasattr(np, "float_"):  # removed in NumPy 2.0, used by `fog`
        np.float_ = np.float64


def corrupt_image(image: np.ndarray, name: str, severity: int) -> np.ndarray:
    from imagecorruptions import corrupt

    _patch_imagecorruptions()

    # The package's filters assume photos of at least 32 px; small crops are
    # scaled up for the corruption and back down after.
    h, w = image.shape[:2]
    scale = max(1.0, 64 / h)
    big = cv2.resize(image, (round(w * scale), round(h * scale))) if scale > 1 else image
    out = corrupt(big, corruption_name=name, severity=severity)
    out = np.asarray(out, dtype=np.uint8)
    return cv2.resize(out, (w, h), interpolation=cv2.INTER_AREA) if scale > 1 else out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--orand", type=Path, required=True)
    parser.add_argument("--cvl", type=Path, required=True)
    parser.add_argument("--exclude-writers-from", type=Path, nargs="*", default=[])
    parser.add_argument("--corruption-limit", type=int, default=300)
    parser.add_argument("--skip-corruptions", action="store_true")
    parser.add_argument("--skip-orand", action="store_true")
    parser.add_argument("--no-paddle", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)

    root = Path(__file__).resolve().parents[2]
    models = {
        "digit-crnn-v4": Onnx(root / "models" / "digit-crnn-v4.onnx"),
        "digit-crnn-v5b": Onnx(root / "models" / "digit-crnn-v5b.onnx"),
    }
    if not args.no_paddle:
        models["PaddleOCR PP-OCRv4 mobile"] = Paddle(root)
    report: dict = {"orand_car_2014": {}, "corruptions": {}}
    for part in () if args.skip_orand else ("CAR-A", "CAR-B"):
        started = time.perf_counter()
        images, truths = orand(args.orand, part)
        report["orand_car_2014"][part] = {"strings": len(truths), **evaluate(models, images, truths)}
        print(part, f"{time.perf_counter() - started:.0f} s", json.dumps(report["orand_car_2014"][part]), flush=True)

    if not args.skip_corruptions:
        from imagecorruptions import get_corruption_names

        excluded = {writer(p) for folder in args.exclude_writers_from for p in folder.rglob("*.png")}
        originals, truths = corrupted_cvl(args.cvl, excluded, args.corruption_limit)
        report["corruptions"]["strings"] = len(truths)
        report["corruptions"]["clean"] = evaluate(models, originals, truths)
        print("clean", json.dumps(report["corruptions"]["clean"]), flush=True)
        for name in get_corruption_names("all"):
            for severity in SEVERITIES:
                rng_state = np.random.get_state()
                np.random.seed(severity * 1000 + len(name))
                images = [corrupt_image(image, name, severity) for image in originals]
                np.random.set_state(rng_state)
                key = f"{name}-{severity}"
                report["corruptions"][key] = evaluate(models, images, truths)
                print(key, json.dumps({m: r["exact_match"] for m, r in report["corruptions"][key].items()}), flush=True)

    if args.out:
        report["note"] = (
            "ORAND-CAR-2014 test parts (CC BY-NC-ND 4.0, evaluation only); ImageNet-C corruptions via the "
            "imagecorruptions package on CVL strings by writers absent from CVL training parts, disjoint from "
            "the strings the two-model rule was tuned on; digits-only decoding"
        )
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())

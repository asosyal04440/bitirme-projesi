#!/usr/bin/env python3
"""Compare the recognizers on degraded handwriting: what a phone camera does.

    .venv/Scripts/python tools/recognizer/robustness.py \
        --cvl data/raw/cvl/strings-eval/cvl-strings-eval \
        --exclude-writers-from data/raw/cvl/strings-train data/raw/cvl/cvl-single \
        --models ours paddle trocr --limit 1000 \
        --out models/robustness.json --chart models/robustness.png

`compare_models.py` measures clean scans. Here the same strings (writers no
model was trained on) are first degraded the way a hand-held phone degrades a
sheet: out of focus, shaken, noisy, dark, washed out, half in a shadow, heavily
compressed, far away (low resolution), turned, and all of them at once, each
at three strengths. Every model reads exactly the same degraded images
(seeded per image), decoded digits only as in `compare_models.py`.

Our model saw mild versions of some of these in training (blur up to sigma 1,
turns up to 3 degrees, contrast 0.75-1.25, slight noise); the medium and
strong levels are new to it too.

Besides exact match, `silent_errors` is the share of readings a model is
confident about (>= 0.9) that are wrong: what would pass without the
instructor seeing it. A model that is unsure on a bad image is safe; one that
is confidently wrong is not.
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

from compare_models import MODELS, Ours, read_rgb, samples, writer  # noqa: E402
from train import character_errors  # noqa: E402

CONFIDENT = 0.9

# Strength of each degradation at levels 1-3 (mild, medium, strong).
LEVELS = {
    "blur": (0.025, 0.05, 0.08),  # Gaussian sigma, as a share of the image height
    "motion": (0.12, 0.22, 0.35),  # shake length, as a share of the height
    "noise": (15, 30, 50),  # Gaussian noise sigma, in grey levels
    "dark": (0.5, 0.3, 0.15),  # brightness kept
    "faint": (0.5, 0.3, 0.15),  # ink contrast kept (washed out, pale pen)
    "shadow": (0.6, 0.4, 0.25),  # brightness kept in the shadowed part
    "jpeg": (20, 10, 5),  # JPEG quality
    "lowres": (20, 14, 10),  # height in pixels the image is taken at
    "rotate": (3, 6, 10),  # degrees (the page's own turn is undone by registration)
    "combined": (1, 2, 3),  # several of the above at once
}

NAMES_TR = {
    "clean": "temiz",
    "blur": "odak bulanıklığı",
    "motion": "el titremesi",
    "noise": "gürültü",
    "dark": "karanlık",
    "faint": "soluk mürekkep",
    "shadow": "gölge",
    "jpeg": "JPEG sıkıştırma",
    "lowres": "düşük çözünürlük",
    "rotate": "eğik çekim",
    "combined": "hepsi birden",
}


def blur(image: np.ndarray, share: float) -> np.ndarray:
    return cv2.GaussianBlur(image, (0, 0), max(0.3, share * image.shape[0]))


def motion(image: np.ndarray, share: float, rng: np.random.Generator) -> np.ndarray:
    length = max(3, int(round(share * image.shape[0])))
    kernel = np.zeros((length, length), np.float32)
    kernel[length // 2, :] = 1.0
    rotation = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), rng.uniform(0, 180), 1.0)
    kernel = cv2.warpAffine(kernel, rotation, (length, length))
    return cv2.filter2D(image, -1, kernel / max(kernel.sum(), 1e-6), borderType=cv2.BORDER_REPLICATE)


def noise(image: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    return np.clip(image.astype(np.float32) + rng.normal(0, sigma, image.shape), 0, 255).astype(np.uint8)


def dark(image: np.ndarray, kept: float) -> np.ndarray:
    return (image.astype(np.float32) * kept).astype(np.uint8)


def faint(image: np.ndarray, kept: float) -> np.ndarray:
    return (255 - (255 - image.astype(np.float32)) * kept).astype(np.uint8)


def shadow(image: np.ndarray, kept: float, rng: np.random.Generator) -> np.ndarray:
    """A hard-edged cast shadow (a hand, the phone) over part of the image."""
    h, w = image.shape[:2]
    angle = rng.uniform(0, 2 * np.pi)
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    side = (xs - w / 2) * np.cos(angle) + (ys - h / 2) * np.sin(angle)
    offset = rng.uniform(-0.25, 0.25) * max(h, w)
    mask = cv2.GaussianBlur((side > offset).astype(np.float32), (0, 0), max(1.0, h * 0.03))
    factor = 1.0 - (1.0 - kept) * mask
    return (image.astype(np.float32) * factor[..., None]).astype(np.uint8)


def jpeg(image: np.ndarray, quality: int) -> np.ndarray:
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert ok
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def lowres(image: np.ndarray, height: int) -> np.ndarray:
    h, w = image.shape[:2]
    if h <= height:
        return image
    small = cv2.resize(image, (max(1, round(w * height / h)), height), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def rotate(image: np.ndarray, degrees: float, rng: np.random.Generator) -> np.ndarray:
    h, w = image.shape[:2]
    angle = degrees if rng.random() < 0.5 else -degrees
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    # The whole string stays in view, as a crop around a turned cell would.
    cos, sin = abs(matrix[0, 0]), abs(matrix[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    matrix[0, 2] += nw / 2 - w / 2
    matrix[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(image, matrix, (nw, nh), borderMode=cv2.BORDER_REPLICATE)


def degrade(image: np.ndarray, kind: str, level: int, seed: int) -> np.ndarray:
    """`image` (RGB, uint8) degraded by `kind` at `level` (1-3); the same seed
    gives the same image."""
    rng = np.random.default_rng(seed)
    if kind == "clean":
        return image
    strength = LEVELS[kind][level - 1]
    if kind == "blur":
        return blur(image, strength)
    if kind == "motion":
        return motion(image, strength, rng)
    if kind == "noise":
        return noise(image, strength, rng)
    if kind == "dark":
        return dark(image, strength)
    if kind == "faint":
        return faint(image, strength)
    if kind == "shadow":
        return shadow(image, strength, rng)
    if kind == "jpeg":
        return jpeg(image, strength)
    if kind == "lowres":
        return lowres(image, strength)
    if kind == "rotate":
        return rotate(image, strength, rng)
    if kind == "combined":
        # A poor hand-held photo: turned, a little shaken and out of focus,
        # in a shadow, noisy and compressed; each part at a milder strength.
        index = level - 1
        image = rotate(image, (2, 4, 6)[index], rng)
        image = blur(image, (0.015, 0.03, 0.045)[index])
        image = shadow(image, (0.7, 0.55, 0.4)[index], rng)
        image = noise(image, (8, 15, 25)[index], rng)
        return jpeg(image, (40, 25, 15)[index])
    raise ValueError(kind)


def conditions() -> list[tuple[str, int]]:
    return [("clean", 0)] + [(kind, level) for kind in LEVELS for level in (1, 2, 3)]


def score(model, images: list[np.ndarray], truths: list[str]) -> dict:
    exact = errors = chars = 0
    confident = confident_wrong = 0
    for rgb, truth in zip(images, truths):
        text, confidence = model.read(rgb)
        exact += text == truth
        errors += character_errors(truth, text)
        chars += len(truth)
        if confidence >= CONFIDENT:
            confident += 1
            confident_wrong += text != truth
    return {
        "exact_match": round(exact / len(images), 4),
        "character_error_rate": round(errors / chars, 4),
        "confident_share": round(confident / len(images), 4),
        "silent_errors": round(confident_wrong / len(images), 4),
    }


def chart(results: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    kinds = ["clean", *LEVELS]
    models = list(results)
    colors = ["#2a6f97", "#e07a1f", "#8a8a8a", "#6a994e"]
    fig, axes = plt.subplots(2, 6, figsize=(18, 6.5), sharey=True)
    for ax, kind in zip(axes.flat, kinds):
        levels = [0] if kind == "clean" else [1, 2, 3]
        for color, model in zip(colors, models):
            values = [results[model][f"{kind}-{lvl}"]["exact_match"] * 100 for lvl in levels]
            ax.plot(levels, values, marker="o", color=color, label=model, linewidth=2)
        ax.set_title(NAMES_TR[kind], fontsize=11)
        ax.set_xticks(levels, ["—"] if kind == "clean" else ["hafif", "orta", "ağır"])
        ax.set_ylim(0, 100)
        ax.grid(alpha=0.3)
    axes.flat[-1].axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].legend(handles, labels, loc="center", fontsize=10, frameon=False)
    fig.supylabel("sayının tamamı doğru (%)")
    fig.suptitle("Bozulmuş el yazısında okuma doğruluğu (CVL, eğitimde görülmemiş yazarlar)", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cvl", type=Path, required=True)
    parser.add_argument("--exclude-writers-from", type=Path, nargs="*", default=[])
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    parser.add_argument("--limit", type=int, default=1000, help="evaluate an evenly spread subset")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--chart", type=Path)
    parser.add_argument("--ours-model", default=Ours.model_name, help="our model's name in models/")
    parser.add_argument("--samples-dir", type=Path, help="save a few degraded examples here")
    args = parser.parse_args(argv)

    root = Path(__file__).resolve().parents[2]
    Ours.model_name = args.ours_model
    excluded = {writer(p) for folder in args.exclude_writers_from for p in folder.rglob("*.png")}
    items = samples(args.cvl, excluded, args.limit)
    originals = [read_rgb(path) for path, _ in items]
    truths = [truth for _, truth in items]
    print(f"{len(items)} strings by {len({writer(p) for p, _ in items})} unseen writers", flush=True)

    degraded = {
        f"{kind}-{level}": [degrade(image, kind, level, seed) for seed, image in enumerate(originals)]
        for kind, level in conditions()
    }
    if args.samples_dir:
        args.samples_dir.mkdir(parents=True, exist_ok=True)
        for name, images in degraded.items():
            cv2.imwrite(str(args.samples_dir / f"{name}.png"), cv2.cvtColor(images[7], cv2.COLOR_RGB2BGR))

    results: dict[str, dict] = {}
    for key in args.models:
        model = MODELS[key](root)
        for image in originals[:5]:
            model.read(image)  # warm-up
        started = time.perf_counter()
        results[model.name] = {}
        for name, images in degraded.items():
            results[model.name][name] = score(model, images, truths)
            print(model.name, name, json.dumps(results[model.name][name]), flush=True)
        print(f"{model.name}: {time.perf_counter() - started:.0f} s", flush=True)

    if args.out:
        report = {
            "corpus": f"CVL Digit Strings eval, {len(items)} strings (evenly spread) by writers absent from "
            "CVL training parts; each degraded with a fixed seed per image; digits-only decoding",
            "levels": LEVELS,
            "confident_from": CONFIDENT,
            "results": results,
        }
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.chart:
        chart(results, args.chart)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

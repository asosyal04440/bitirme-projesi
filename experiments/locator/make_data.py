"""Training data for the handwriting locator (experiment 2).

The locator sees the band of the page around the Soru-PÇ table, cut out with
the app's registration (which may be off by half a row or more), and labels
every pixel: 0 paper, 1 print (lines and printed text), 2 ink of a score,
3 ink of the total. Reading then only has to read the ink it was given, where
it was written: across a line, larger than the cell, below the table.

Each sample is the template's table redrawn with another number of columns,
other row heights (labels wrapped over two lines), sometimes joined to the
rules box above (as on the midterm form); scores and total written the way
instructors write them; then cut out with a perturbed registration and given
a phone's light, blur and compression. Digits come from the TRAIN splits of
MNIST/EMNIST/USPS (the test set uses the test splits).

usage: make_data.py <out dir> <count> [--seed N] [--workers N]
writes <out>/<i>.jpg (band, 768x160) and <out>/<i>.png (labels).
"""
from __future__ import annotations

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/synthetic"))
from handwriting import INKS, DigitSources, FontLibrary, default_font_dirs, render_text, sample_style  # noqa: E402
from photo import composite_ink  # noqa: E402

TEMPLATE = ROOT / "tools/synthetic/templates/inonu-final-a.png"
FONT_DIR = ROOT / "tools/synthetic"
# Template geometry at 1700 x 2200 (twice the app's template units).
LABEL_LEFT, LABEL_RIGHT, TABLE_LIMIT, TABLE_TOP = 98, 284, 1594, 541
# The band the app cuts out, in the same pixels (app units x2): x 40..810,
# y 235..395 of the 850 x 1100 template.
BAND = (80, 470, 1620, 790)
BAND_SIZE = (768, 160)
PAPER, PRINT, SCORE, TOTAL = 0, 1, 2, 3
INK_CHOICE = (["red", "blue", "black", "pencil"], [0.55, 0.25, 0.12, 0.08])
CELL_MODES = (["inside", "low", "high", "big", "side"], [0.35, 0.25, 0.1, 0.2, 0.1])
TOTAL_MODES = (["inside", "low", "big"], [0.4, 0.35, 0.25])
INK = dict(INKS, pencil=(0.5, 0.5, 0.53))

_state: dict = {}


def init() -> None:
    _state["template"] = Image.open(TEMPLATE).convert("RGB")
    _state["fonts"] = FontLibrary(default_font_dirs()).covering("0123456789")
    _state["digits"] = DigitSources([ROOT / "data/raw/mnist", ROOT / "data/raw/emnist-digits", ROOT / "data/raw/usps"], "train")
    _state["bold"] = ImageFont.truetype(str(FONT_DIR / "timesbd.ttf"), 22)
    _state["regular"] = ImageFont.truetype(str(FONT_DIR / "times.ttf"), 22)


def pick(choices, rng):
    names, p = choices
    return names[rng.choice(len(names), p=np.array(p) / sum(p))]


def draw_table(rng):
    """The page with a redrawn table; returns it and the cells (x, y, w, h)."""
    page = _state["template"].copy()
    draw = ImageDraw.Draw(page)
    bold, regular = _state["bold"], _state["regular"]
    count = int(rng.choice([2, 3, 4, 5, 5, 6, 6, 7, 8]))
    width = int(min(rng.uniform(140, 210), (TABLE_LIMIT - LABEL_RIGHT) / count))
    right = LABEL_RIGHT + width * count
    top = TABLE_TOP + int(rng.uniform(-30, 30))
    wrapped = rng.random() < 0.45
    heights = [int(rng.uniform(62, 80)) if wrapped else int(rng.uniform(40, 50)),
               int(rng.uniform(38, 54)), int(rng.uniform(38, 54))]
    rows = [top, top + heights[0], top + heights[0] + heights[1], top + sum(heights)]
    # Clear the old table and what is around it, keep the label column's text out.
    draw.rectangle([LABEL_LEFT - 8, 470, 1660, 800], fill="white")
    joined = rng.random() < 0.5
    if joined:  # the rules box ends on the table's top line (midterm form)
        draw.rectangle([LABEL_LEFT, top - 1, TABLE_LIMIT, top], fill="black")
        for x in (LABEL_LEFT, TABLE_LIMIT, int(rng.uniform(820, 1000))):
            draw.rectangle([x - 1, 470, x, top], fill="black")
        draw.text((LABEL_LEFT + 10, top - 34), "4.Sınav esnasında öğrencilerin konuşması, kalem, silgi vb.", font=regular, fill="black")
    for y in rows:
        draw.rectangle([LABEL_LEFT, y - 1, right, y], fill="black")
    for x in [LABEL_LEFT, LABEL_RIGHT] + [LABEL_RIGHT + k * width for k in range(1, count + 1)]:
        bottom = rows[3] if x in (LABEL_LEFT, LABEL_RIGHT, right) else rows[2]
        draw.rectangle([x - 1, rows[0], x, bottom], fill="black")
    draw.text((LABEL_LEFT + 12, rows[0] + heights[0] / 2 - 12), "Soru-PÇ İlişkisi", font=bold, fill="black")
    draw.text((LABEL_LEFT + 12, rows[1] + heights[1] / 2 - 12), "Puan:", font=bold, fill="black")
    draw.text((LABEL_LEFT + 12, rows[2] + heights[2] / 2 - 12), "Not:", font=bold, fill="black")
    for k in range(count):
        outcomes = "-".join(f"PÇ{int(o)}" for o in rng.choice(np.arange(1, 12), int(rng.integers(1, 4)), replace=False))
        text = f"(S{k + 1}) {outcomes}"
        x0 = LABEL_RIGHT + k * width
        if wrapped and draw.textlength(text, font=regular) > width - 8:
            cut = text.rfind("-", 0, len(text) // 2 + 6) + 1 or len(text) // 2
            lines = [text[:cut], text[cut:]]
        else:
            lines = [text]
        for j, line in enumerate(lines):
            size = draw.textlength(line, font=regular)
            y = rows[0] + heights[0] / 2 - 12 * len(lines) + 24 * j
            draw.text((x0 + max(2, (width - size) / 2), y), line, font=regular, fill="black")
    if rng.random() < 0.8:
        y = rows[3] + int(rng.uniform(6, 40))
        title = "-SINAV SORULARI-" if rng.random() < 0.6 else "-SINAV SORULARI -- GRUP A-"
        size = draw.textlength(title, font=bold)
        draw.text(((LABEL_LEFT + TABLE_LIMIT) / 2 - size / 2 + rng.uniform(-80, 80), y), title, font=bold, fill="black")
    cells = [(LABEL_RIGHT + k * width, rows[1], width, heights[1]) for k in range(count)]
    total = (LABEL_RIGHT, rows[2], right - LABEL_RIGHT, heights[2])
    return page, cells, total


def write(page, alpha, text, cell, mode, style, rng, total=False):
    x, y, w, h = cell
    scale = 1.0
    if total:
        used = int(w * rng.uniform(0.15, 0.3))
        x += int(rng.uniform(0.02, 0.75) * (w - used))
        w = used
        if mode == "big":
            mode, scale = "inside", rng.uniform(1.1, 1.3)
    size = {"inside": rng.uniform(0.55, 0.8), "low": rng.uniform(0.7, 1.1), "high": rng.uniform(0.7, 1.0),
            "big": rng.uniform(1.15, 1.5), "side": rng.uniform(0.6, 0.85)}[mode] * scale
    mask = render_text(text, style, max(10, int(h * size)), rng, _state["digits"])
    mask = cv2.GaussianBlur(mask, (0, 0), 0.8)
    limit = w * (1.25 if mode in ("big", "side") else 0.92)
    if mask.shape[1] > limit:
        f = limit / mask.shape[1]
        mask = cv2.resize(mask, (max(1, int(mask.shape[1] * f)), max(1, int(mask.shape[0] * f))), interpolation=cv2.INTER_AREA)
    mh, mw = mask.shape
    left = x + int((w - mw) * rng.uniform(0.2, 0.8))
    top = y + (h - mh) // 2 + int(rng.normal(0, h * 0.06))
    if mode == "low":
        top = y + int(h * rng.uniform(0.3, 0.6)) - mh // 3
    elif mode == "high":
        top = y - int(mh * rng.uniform(0.25, 0.45))
    elif mode == "side":
        left = x + w - int(mw * rng.uniform(0.7, 0.95)) if rng.random() < 0.5 else x - int(mw * rng.uniform(0.05, 0.3))
    composite_ink(page, mask, style.ink, left, top)
    y0, x0 = max(0, top), max(0, left)
    y1, x1 = min(alpha.shape[0], top + mh), min(alpha.shape[1], left + mw)
    if y1 > y0 and x1 > x0:
        region = alpha[y0:y1, x0:x1]
        np.maximum(region, mask[y0 - top:y1 - top, x0 - left:x1 - left], out=region)


def light(band, rng):
    h, w = band.shape[:2]
    if rng.random() < 0.6:  # a photo from afar: few pixels per row
        f = rng.uniform(0.3, 0.8)
        small = cv2.resize(band, (max(8, int(w * f)), max(8, int(h * f))), interpolation=cv2.INTER_AREA)
        band = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = rng.normal(size=2)
    ramp = (gx * d[0] + gy * d[1]) / (np.hypot(*d) * w)
    shade = 1 + (ramp - ramp.mean()) * rng.uniform(0, 0.6)
    if rng.random() < 0.3:
        cx, cy, r = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(60, 300)
        shade *= 1 - rng.uniform(0.2, 0.5) * np.exp(-((gx - cx) ** 2 + (gy - cy) ** 2) / (2 * r * r))
    tint = np.array([1, rng.uniform(0.92, 1.03), rng.uniform(0.85, 1.05)], np.float32)
    band = band * shade[..., None] * tint * rng.uniform(0.6, 1.05)
    sigma = rng.uniform(0, 1.4)
    if sigma > 0.3:
        band = cv2.GaussianBlur(band, (0, 0), sigma)
    band = band + rng.normal(0, rng.uniform(0.004, 0.03), band.shape)
    u8 = (np.clip(band, 0, 1) * 255).astype(np.uint8)
    ok, jpg = cv2.imencode(".jpg", u8, [cv2.IMWRITE_JPEG_QUALITY, int(rng.uniform(55, 95))])
    return cv2.imdecode(jpg, cv2.IMREAD_COLOR)


def sample(seed: int):
    rng = np.random.default_rng(seed)
    page_img, cells, total_cell = draw_table(rng)
    page = np.asarray(page_img, np.float32) / 255
    printed = page.mean(axis=2) < 0.55
    score_alpha = np.zeros(page.shape[:2], np.float32)
    total_alpha = np.zeros(page.shape[:2], np.float32)
    fonts = _state["fonts"]
    style = sample_style(fonts, ["blue"], rng)
    ink = INK[pick(INK_CHOICE, rng)]
    ink = tuple(float(c) for c in np.clip(np.array(ink) + rng.normal(0, 0.04, 3), 0, 1))
    style = type(style)(style.font_path, ink, style.slant, style.stroke, style.rotation_jitter, style.spacing, style.scale_jitter)
    scores = []
    for cell in cells:
        if rng.random() < 0.08:  # a question left blank
            continue
        value = int(rng.integers(0, 26))
        if rng.random() < 0.05:
            value_text = f"{value}.5"
        else:
            value_text = str(value)
        scores.append(value)
        write(page, score_alpha, value_text, cell, pick(CELL_MODES, rng), style, rng)
    if rng.random() < 0.92:
        write(page, total_alpha, str(sum(scores) or int(rng.integers(0, 100))), total_cell, pick(TOTAL_MODES, rng), style, rng, total=True)
    labels = np.full(page.shape[:2], PAPER, np.uint8)
    labels[printed] = PRINT
    labels[score_alpha > 0.3] = SCORE
    labels[total_alpha > 0.3] = TOTAL
    # The band as the app's registration would cut it: off by up to half a
    # row, slightly turned, scaled and skewed.
    x0, y0, x1, y1 = BAND
    rect = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    centre = rect.mean(axis=0)
    angle = np.deg2rad(rng.uniform(-1.5, 1.5))
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]], np.float32)
    quad = (rect - centre) @ rot.T * rng.uniform(0.95, 1.05) + centre
    quad += np.float32([rng.normal(0, 8), rng.normal(0, 9)])
    quad += rng.normal(0, 4, quad.shape).astype(np.float32)
    dst = np.float32([[0, 0], [BAND_SIZE[0], 0], [BAND_SIZE[0], BAND_SIZE[1]], [0, BAND_SIZE[1]]])
    m = cv2.getPerspectiveTransform(quad.astype(np.float32), dst)
    band = cv2.warpPerspective(page, m, BAND_SIZE, flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
    label = cv2.warpPerspective(labels, m, BAND_SIZE, flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=PAPER)
    return light(band, rng), label


def job(args):
    out, index, seed = args
    band, label = sample(seed)
    cv2.imwrite(str(out / f"{index:06d}.jpg"), cv2.cvtColor(band, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(str(out / f"{index:06d}.png"), label)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("count", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = [(args.out, i, args.seed * 1_000_003 + i) for i in range(args.count)]
    with Pool(args.workers, initializer=init) as pool:
        for k, _ in enumerate(pool.imap_unordered(job, jobs, chunksize=16)):
            if k % 1000 == 0:
                print(k, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Builds the shared test set for the reading experiments from real photos.

Two kinds of sheets, both with known answers:

* blank_derived: the real blank midterm photo with handwritten scores, total
  and (mostly) a student number written into it the way instructors really
  write: inside the cell, but also crossing the row's lines, larger than the
  cell, against a column line, and the total below the table. Digits come
  from the test splits of MNIST/EMNIST/USPS (never used for training the
  reader), rendered by tools/synthetic/handwriting.py.
* user_derived: the real filled photos (one sheet, known values) photographed
  again: turned, tilted, from afar, in another light.

Every sheet is then "photographed": placed on a desk, turned, tilted, scaled,
lit unevenly, blurred and JPEG-compressed. truth.jsonl has the values and,
for blank_derived, each field's ink box in the output image (for locators).

usage: make_testset.py --blank <blank.jpg> --fields <blank.jsonl>
         --user <dir of filled photos> --out <dir> [--count 240] [--seed 7]
Real photos and the set stay under data/work (git-ignored).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/synthetic"))
from handwriting import INKS, DigitSources, FontLibrary, default_font_dirs, render_text, sample_style  # noqa: E402
from photo import composite_ink  # noqa: E402

MAXIMA = [15, 20, 20, 20, 25]
SCORE_KEYS = [f"question:{i}.earned_score" for i in range(1, 6)]
# The user's own sheet: what is written on it (no student number).
USER_TRUTH = {"truth_student": None, "truth_scores": ["10", "15", "10", "5", "7"], "truth_total": "47"}
# Where instructors put a score, and how often (crossing a line is common on
# the real sheets: the cells are shorter than handwriting).
CELL_MODES = {"inside": 0.35, "low": 0.25, "high": 0.1, "big": 0.2, "side": 0.1}
TOTAL_MODES = {"inside": 0.4, "low": 0.35, "big": 0.25}
INK_CHOICE = {"red": 0.65, "blue": 0.25, "black": 0.1}


def choose(table: dict[str, float], rng: np.random.Generator) -> str:
    keys = list(table)
    return keys[rng.choice(len(keys), p=np.array(list(table.values())) / sum(table.values()))]


def quads(fields_path: Path) -> dict[str, np.ndarray]:
    first = fields_path.read_text(encoding="utf-8").splitlines()[0]
    return {f["key"]: np.array(f["quad"], np.float32) for f in json.loads(first)["fields"]}


def box(quad: np.ndarray) -> tuple[int, int, int, int]:
    """The cell as (x, y, w, h): the mean of its slightly skewed edges, so a
    long cell (the Not: row) is not taken for a taller one."""
    (tl, tr, br, bl) = quad
    x0, x1 = (tl[0] + bl[0]) / 2, (tr[0] + br[0]) / 2
    y0, y1 = (tl[1] + tr[1]) / 2, (bl[1] + br[1]) / 2
    return int(x0), int(y0), int(x1 - x0), int(y1 - y0)


def write(page, text, cell, mode, style, digits, rng, total=False):
    """Writes `text` about `cell` (x, y, w, h) in `mode`; returns the ink box."""
    x, y, w, h = cell
    if total:
        # The Not: row is one wide cell: a total is written somewhere in it.
        w_used = int(w * rng.uniform(0.18, 0.3))
        x = x + int(rng.uniform(0.02, 0.7) * (w - w_used))
        w = w_used
        if mode == "big":
            mode = "inside"
            size_scale = rng.uniform(1.1, 1.3)
        else:
            size_scale = 1.0
    else:
        size_scale = 1.0
    size = {"inside": rng.uniform(0.55, 0.8), "low": rng.uniform(0.7, 1.1), "high": rng.uniform(0.7, 1.0),
            "big": rng.uniform(1.15, 1.5), "side": rng.uniform(0.6, 0.85)}[mode] * size_scale
    mask = render_text(text, style, max(8, int(h * size)), rng, digits)
    mask = cv2.GaussianBlur(mask, (0, 0), 0.6)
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
    ys, xs = np.nonzero(mask > 0.25)
    return [int(left + xs.min()), int(top + ys.min()), int(left + xs.max()), int(top + ys.max())]


def photograph(page: np.ndarray, rng: np.random.Generator, far: bool) -> tuple[np.ndarray, np.ndarray]:
    """Takes the photo again: the real photo is turned, tilted and zoomed in
    its own frame (its own desk and edges fill in), and lit, blurred and
    compressed. A photo from afar keeps the sheet smaller in the frame and
    has fewer pixels per row. Returns the photo (uint8 RGB) and the
    page→photo homography."""
    h, w = page.shape[:2]
    scale = rng.uniform(0.72, 0.85) if far else rng.uniform(0.88, 1.05)
    angle = np.deg2rad(rng.uniform(-6, 6))
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32) - [w / 2, h / 2]
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    placed = corners @ rot.T * scale
    # Keystone: the phone not held parallel to the sheet.
    tilt = rng.uniform(-0.06, 0.06)
    placed[:2, 0] *= 1 - tilt
    placed[2:, 0] *= 1 + tilt
    placed += rng.normal(0, 0.008, placed.shape) * w
    placed = (placed + [w / 2, h / 2] + rng.normal(0, [w * 0.02, h * 0.02])).astype(np.float32)
    homography = cv2.getPerspectiveTransform((corners + [w / 2, h / 2]).astype(np.float32), placed)
    canvas = cv2.warpPerspective(page, homography, (w, h), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
    if far:
        f = rng.uniform(0.55, 0.8)
        canvas = cv2.resize(canvas, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA)
        homography = np.diag([f, f, 1.0]) @ homography
    out_h, out_w = canvas.shape[:2]
    # Uneven light: a gradient, sometimes a soft shadow (a hand, the phone).
    gy, gx = np.mgrid[0:out_h, 0:out_w].astype(np.float32)
    direction = rng.normal(size=2)
    ramp = (gx * direction[0] + gy * direction[1]) / (np.hypot(*direction) * max(out_w, out_h))
    light = 1 + (ramp - ramp.mean()) * rng.uniform(0.1, 0.45)
    if rng.random() < 0.35:
        cx, cy, r = rng.uniform(0, out_w), rng.uniform(0, out_h), rng.uniform(0.12, 0.35) * out_h
        light *= 1 - rng.uniform(0.15, 0.4) * np.exp(-((gx - cx) ** 2 + (gy - cy) ** 2) / (2 * r * r))
    canvas = canvas * light[..., None] * rng.uniform(0.85, 1.05)
    sigma = rng.uniform(0, 1.2)
    if sigma > 0.3:
        canvas = cv2.GaussianBlur(canvas, (0, 0), sigma)
    canvas = canvas + rng.normal(0, rng.uniform(0.004, 0.015), canvas.shape)
    photo = (np.clip(canvas, 0, 1) * 255).astype(np.uint8)
    ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(photo, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, int(rng.uniform(65, 95))])
    assert ok
    return cv2.cvtColor(cv2.imdecode(jpg, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB), homography


def to_photo(homography: np.ndarray, ink_box: list[int]) -> list[int]:
    x0, y0, x1, y1 = ink_box
    pts = cv2.perspectiveTransform(np.array([[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]], np.float32), homography)[0]
    return [int(pts[:, 0].min()), int(pts[:, 1].min()), int(pts[:, 0].max()), int(pts[:, 1].max())]


def save(path: Path, rgb: np.ndarray) -> None:
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--blank", type=Path, required=True)
    ap.add_argument("--fields", type=Path, required=True)
    ap.add_argument("--user", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--count", type=int, default=240)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args(argv)
    rng = np.random.default_rng(args.seed)
    fields = quads(args.fields)
    blank = cv2.cvtColor(cv2.imread(str(args.blank)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    fonts = FontLibrary(default_font_dirs()).covering("0123456789")
    digits = DigitSources([ROOT / "data/raw/mnist", ROOT / "data/raw/emnist-digits", ROOT / "data/raw/usps"], "test")
    rows = []
    for subset in ("blank_derived", "user_derived", "user_real"):
        (args.out / subset).mkdir(parents=True, exist_ok=True)

    for i in range(args.count):
        page = blank.copy()
        scores = [int(rng.integers(0, m + 1)) for m in MAXIMA]
        total = sum(scores)
        number = None if rng.random() < 0.3 else "0999" + "".join(str(d) for d in rng.integers(0, 10, 7))
        style = sample_style(fonts, ["blue"], rng)
        ink = choose(INK_CHOICE, rng)
        style = type(style)(style.font_path, INKS[ink], style.slant, style.stroke, style.rotation_jitter, style.spacing, style.scale_jitter)
        ink_boxes, modes = {}, {}
        for key, value in zip(SCORE_KEYS, scores):
            modes[key] = choose(CELL_MODES, rng)
            ink_boxes[key] = write(page, str(value), box(fields[key]), modes[key], style, digits, rng)
        modes["declared_total"] = choose(TOTAL_MODES, rng)
        ink_boxes["declared_total"] = write(page, str(total), box(fields["declared_total"]), modes["declared_total"], style, digits, rng, total=True)
        if number:
            number_style = sample_style(fonts, ["blue"], rng)
            ink_boxes["student.number"] = write(page, number, box(fields["student.number"]), "inside", number_style, digits, rng)
        far = rng.random() < 0.4
        photo, homography = photograph(page, rng, far)
        name = f"blank_derived/b{i:03d}.jpg"
        save(args.out / name, photo)
        rows.append({
            "image": name, "subset": "blank_derived", "far": bool(far), "ink": ink, "modes": modes,
            "truth_student": number, "truth_scores": [str(s) for s in scores], "truth_total": str(total),
            "ink_boxes": {k: to_photo(homography, b) for k, b in ink_boxes.items()},
        })

    users = sorted(args.user.glob("*.jpg"))
    for j, path in enumerate(users):
        name = f"user_real/u{j}.jpg"
        save(args.out / name, cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB))
        rows.append({"image": name, "subset": "user_real", **USER_TRUTH})
    for i in range(max(1, args.count // 4)):
        source = cv2.cvtColor(cv2.imread(str(users[i % len(users)])), cv2.COLOR_BGR2RGB)
        f = 2000 / max(source.shape[:2])  # the phone's 12 MP photo, as the app gets it at 2000 px
        source = cv2.resize(source, None, fx=f, fy=f, interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        far = rng.random() < 0.4
        photo, _ = photograph(source, rng, far)
        name = f"user_derived/d{i:03d}.jpg"
        save(args.out / name, photo)
        rows.append({"image": name, "subset": "user_derived", "far": bool(far), **USER_TRUTH})

    with open(args.out / "truth.jsonl", "w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{len(rows)} sheets -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

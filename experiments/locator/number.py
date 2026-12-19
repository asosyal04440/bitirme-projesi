"""Reads the handwritten student number with the handwriting locator: the
number area of each photo (exported by the app harness `export_number_bands`,
template x 408..792, y 120..200 at 4 px per unit) is labelled by the locator,
the ink inside the number box is cut out on plain paper and read by the digit
recognizer. Compared with the app's reading of the whole cell.

    python experiments/locator/number.py TRUTH NUMBERS_DIR APP_RESULTS.jsonl [--dump DIR]
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parent))
from read import ROOT, Recognizer, to_cell_height  # noqa: E402

# The number box in the band (4 px per unit): template x 491..688, y 149..168,
# with room for digits written over its lines.
BOX_X = (4 * (491 - 408) - 8, 4 * (688 - 408) + 16)
BOX_Y = (4 * (149 - 120) - 24, 4 * (168.5 - 120) + 24)


MODE = "ink"


def ink_mask(band: np.ndarray, session) -> np.ndarray:
    small = cv2.resize(band, (768, 160), interpolation=cv2.INTER_AREA)
    x = small[..., ::-1].astype(np.float32).transpose(2, 0, 1)[None] / 255
    classes = session.run(None, {"band": x})[0][0].argmax(0).astype(np.uint8)
    classes = cv2.resize(classes, (band.shape[1], band.shape[0]), interpolation=cv2.INTER_NEAREST)
    ink = classes >= 2
    box = np.zeros_like(ink)
    box[int(BOX_Y[0]) : int(BOX_Y[1]), BOX_X[0] : BOX_X[1]] = True
    return ink & box, classes


def number_cut(band: np.ndarray, ink: np.ndarray, classes: np.ndarray) -> np.ndarray | None:
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    pieces = [c for c in range(1, count) if stats[c, cv2.CC_STAT_AREA] >= 12]
    if not pieces:
        return None
    # The row the number is written on: the area-weighted centre of the ink.
    weights = np.array([stats[c, cv2.CC_STAT_AREA] for c in pieces], float)
    centre = float(np.average([centroids[c][1] for c in pieces], weights=weights))
    heights = sorted(stats[c, cv2.CC_STAT_HEIGHT] for c in pieces)
    height = heights[len(heights) * 3 // 4]
    keep = np.zeros(ink.shape, bool)
    for c in pieces:
        if abs(centroids[c][1] - centre) <= 0.8 * height:
            keep |= labels == c
    if keep.sum() < 60:
        return None
    ys, xs = np.nonzero(keep)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    m = int((y1 - y0) * 0.25) + 4
    y0, y1 = max(0, y0 - m), min(band.shape[0], y1 + m)
    x0, x1 = max(0, x0 - m), min(band.shape[1], x1 + m)
    paper = np.median(band[classes == 0], axis=0) if (classes == 0).any() else np.array([235, 235, 235])
    clean = band.copy()
    if MODE == "ink":
        clean[~cv2.dilate(keep.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)] = paper
    elif MODE == "print":
        # Only what the locator calls print is taken out: a faint stroke it
        # missed stays.
        clean[(classes == 1) & ~cv2.dilate(keep.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)] = paper
    return to_cell_height(clean[y0:y1, x0:x1][..., ::-1])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("truth")
    parser.add_argument("numbers")
    parser.add_argument("app")
    parser.add_argument("--dump")
    parser.add_argument("--mode", default="ink", choices=["ink", "print", "box"])
    args = parser.parse_args()
    global MODE
    MODE = args.mode
    session = ort.InferenceSession(str(ROOT / "models/handwriting-locator.onnx"), providers=["CPUExecutionProvider"])
    recognizer = Recognizer()
    app = {}
    for line in open(args.app, encoding="utf-8"):
        row = json.loads(line)
        cells = {c["field"]: c for c in (row.get("photo") or {}).get("cells", [])}
        app[Path(row["image"]).name] = cells.get("Numara", {}).get("value") or ""
    totals = {}
    for line in open(args.truth, encoding="utf-8"):
        row = json.loads(line)
        name, want = row["image"], row.get("truth_student") or ""
        path = Path(args.numbers) / Path(name).with_suffix(".png")
        if not path.exists():
            continue
        band = cv2.imread(str(path))
        ink, classes = ink_mask(band, session)
        cut = number_cut(band, ink, classes)
        if cut is None:
            text, conf = "", 1.0
        else:
            # As the app reads a number: the plain model, the light one on a
            # dark or faint cell.
            model = recognizer.light if recognizer._hard(cut) else recognizer.plain
            text, conf = recognizer._run(model, cut, "0123456789")
        text = text.replace(".", "").replace("~", "")
        sub = row["subset"]
        t = totals.setdefault(sub, [0, 0, 0, 0])
        t[0] += 1
        t[1] += text == want
        t[2] += app.get(Path(name).name, "") == want
        t[3] += len(text) == 11 or not want
        if args.dump and cut is not None and text != want:
            Path(args.dump).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(Path(args.dump) / f"{Path(name).stem}_{text}_{want}.png"), cut[..., ::-1])
    print(f"{'subset':14} {'sheets':>6} {'locator':>8} {'app now':>8} {'11 digits':>9}")
    for sub, (n, ok, old, eleven) in totals.items():
        print(f"{sub:14} {n:6} {100 * ok / n:7.1f}% {100 * old / n:7.1f}% {100 * eleven / n:8.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

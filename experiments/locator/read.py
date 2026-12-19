"""Experiment 2: find where each score is written, then read it with the
app's own digit recognizer (the v5b/v4 pair and its 0.98 acceptance).

Two ways of finding:
  unet      the handwriting locator (experiments/locator/train.py) labels the
            band's pixels as score ink or total ink; each column's score ink
            and the total ink are cut out, the print around them painted
            over with paper.
  florence  Florence-2 finds the table's printed labels (S1..S5 headers,
            Puan:, Not:; experiments/vlm/florence_anchors.py); the cells are
            made from them (columns under the headers, rows at the labels,
            a margin for writing over the lines) and cut out as they are.

Accepted like the app: confidence >= 0.98, a score within its maximum, and
the total equal to the sum of the scores when all are accepted (otherwise
none is). The student number is not in the band: it is the app's reading.

usage: read.py <unet|florence> <testset dir> <truth.jsonl> <app predictions (harness jsonl)> <out.jsonl>
         [--model locator.onnx] [--anchors florence-anchors.jsonl] [--raw]
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/recognizer"))
from model import INPUT_HEIGHT, decode, onnx_light, preprocess, resize_bilinear, target_width  # noqa: E402

SCORES = ["S1", "S2", "S3", "S4", "S5"]
MAXIMA = [15, 20, 20, 20, 25]
ACCEPT = 0.98
# The midterm form in the band (1536 x 320): column edges and the rows.
COLUMNS = [236, 374, 513, 673, 835, 996]
SCORE_ROW, TOTAL_ROW = (117, 171), (165, 209)
BAND = (1536, 320)


class Recognizer:
    """Python copy of the app's CellRecognizer::read: the light-normalized
    model reads first, the other where it is unsure."""

    def __init__(self):
        self.plain = self._load(ROOT / "models/digit-crnn-v4.onnx")
        self.light = self._load(ROOT / "models/digit-crnn-v5b.onnx")

    @staticmethod
    def _load(path):
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        return session, onnx_light(session)

    @staticmethod
    def _run(model, rgb, allowed):
        session, light = model
        out = session.run(None, {"image": preprocess(rgb, light)[None]})[0][0]
        return decode(out, allowed)

    @staticmethod
    def _hard(rgb):
        resized = resize_bilinear(rgb, INPUT_HEIGHT, target_width(*rgb.shape[:2]))
        kernel = np.ones((9, 9), np.uint8)
        paper = cv2.erode(cv2.dilate(resized, kernel), kernel).mean(axis=2)
        grey = resized.mean(axis=2)
        return bool(np.median(paper) < 150 or np.percentile(grey, 99) - np.percentile(grey, 1) < 40)

    def read(self, rgb):
        allowed = "0123456789.~"
        light = self._run(self.light, rgb, allowed)
        if light[1] >= 0.9 or self._hard(rgb):
            return light
        plain = self._run(self.plain, rgb, allowed)
        return plain if plain[1] > light[1] else light


def to_cell_height(crop: np.ndarray) -> np.ndarray:
    """The recognizer was trained on cells 64 px tall."""
    h, w = crop.shape[:2]
    if h < 2 or w < 2:
        return np.full((64, 64, 3), 235, np.uint8)
    f = 64 / max(h, 1)
    return cv2.resize(crop, (max(8, int(w * f)), 64), interpolation=cv2.INTER_CUBIC)


def unet_cells(band: np.ndarray, session) -> dict:
    small = cv2.resize(band, (768, 160), interpolation=cv2.INTER_AREA)
    x = small[..., ::-1].astype(np.float32).transpose(2, 0, 1)[None] / 255  # BGR -> RGB
    classes = session.run(None, {"band": x})[0][0].argmax(0).astype(np.uint8)
    classes = cv2.resize(classes, BAND, interpolation=cv2.INTER_NEAREST)
    paper = np.median(band[classes == 0], axis=0) if (classes == 0).any() else np.array([235, 235, 235])
    crops = {}

    def cut(mask: np.ndarray) -> np.ndarray | None:
        if mask.sum() < 30:
            return None
        ys, xs = np.nonzero(mask)
        y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
        m = int((y1 - y0) * 0.25) + 4
        y0, y1, x0, x1 = max(0, y0 - m), min(BAND[1], y1 + m), max(0, x0 - m), min(BAND[0], x1 + m)
        keep = cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        clean = band.copy()
        clean[~keep] = paper
        return to_cell_height(clean[y0:y1, x0:x1][..., ::-1])

    def number(labels, stats, centroids, members: list[int]) -> np.ndarray:
        """The written number among the pieces: the biggest and those about as
        big and beside it; specks and stray strokes (a header's letters taken
        for ink) would shrink the number in its crop."""
        if not members:
            return np.zeros(labels.shape, bool)
        biggest = max(members, key=lambda c: stats[c, cv2.CC_STAT_AREA])
        height = stats[biggest, cv2.CC_STAT_HEIGHT]
        keep = np.zeros(labels.shape, bool)
        for c in members:
            # A "1" is a thin stroke of little ink but as tall as the other
            # digits; specks and a header's letters are small both ways.
            tall = stats[c, cv2.CC_STAT_HEIGHT] >= 0.45 * height
            inky = stats[c, cv2.CC_STAT_AREA] >= 0.15 * stats[biggest, cv2.CC_STAT_AREA]
            top = stats[biggest, cv2.CC_STAT_TOP]
            low_mark = top + 0.5 * height <= centroids[c][1] <= top + 1.2 * height  # "14.5"
            if (tall or inky or low_mark) and abs(centroids[c][1] - centroids[biggest][1]) <= 0.7 * height:
                keep |= labels == c
        return keep

    def groups(stats, count) -> list[list[int]]:
        """Pieces side by side and level with each other are one number: a
        "1" against a column line has its middle in the next column, but it
        belongs with the digit beside it."""
        parent = list(range(count))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        boxes = {c: (stats[c, 0], stats[c, 1], stats[c, 0] + stats[c, 2], stats[c, 1] + stats[c, 3])
                 for c in range(1, count) if stats[c, cv2.CC_STAT_AREA] >= 12}
        for a in boxes:
            for b in boxes:
                if a >= b:
                    continue
                ax0, ay0, ax1, ay1 = boxes[a]
                bx0, by0, bx1, by1 = boxes[b]
                height = max(ay1 - ay0, by1 - by0)
                gap = max(bx0 - ax1, ax0 - bx1)
                overlap = min(ay1, by1) - max(ay0, by0)
                if gap <= 0.45 * height and overlap >= 0.4 * min(ay1 - ay0, by1 - by0):
                    parent[find(a)] = find(b)
        clusters: dict[int, list[int]] = {}
        for c in boxes:
            clusters.setdefault(find(c), []).append(c)
        return list(clusters.values())

    score = classes == 2
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(score.astype(np.uint8))
    numbers = groups(stats, count)
    for k in range(5):
        # The column's number: the group of pieces whose ink is mostly in it.
        best, most = [], 0
        for group in numbers:
            area = sum(stats[c, cv2.CC_STAT_AREA] for c in group)
            x = sum(centroids[c][0] * stats[c, cv2.CC_STAT_AREA] for c in group) / area
            if COLUMNS[k] <= x < COLUMNS[k + 1] and area > most:
                best, most = group, area
        crops[SCORES[k]] = cut(number(labels, stats, centroids, best))
    total = classes == 3
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(total.astype(np.uint8))
    if count > 1:
        # The total is one number: its biggest piece and those beside it.
        biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        bx = centroids[biggest][0]
        members = [c for c in range(1, count) if abs(centroids[c][0] - bx) < 90]
        crops["Not"] = cut(number(labels, stats, centroids, members))
    else:
        crops["Not"] = None
    return crops


def florence_cells(band: np.ndarray, words: list[dict]) -> dict:
    """Columns under the S1..S5 headers, rows at Puan:/Not:, from the boxes
    Florence found; the form's own layout where a label was not found."""
    heads, puan, not_ = {}, None, None
    for word in words:
        q = np.array(word["quad"]).reshape(4, 2)
        cx, cy = q[:, 0].mean(), q[:, 1].mean()
        text = word["text"]
        for k in re.findall(r"S\s*([1-5])\b", text.replace("(", " ").replace(")", " ")):
            heads.setdefault(int(k) - 1, cx)
        if re.search(r"pua", text, re.I):
            puan = cy
        if re.search(r"^\s*not", text, re.I):
            not_ = cy
    centres = [(COLUMNS[k] + COLUMNS[k + 1]) / 2 for k in range(5)]
    if len(heads) >= 2:
        # Move the form's columns by how far the found headers are from them.
        shift = np.median([heads[k] - centres[k] for k in heads])
        centres = [c + shift for c in centres]
        for k, x in heads.items():
            centres[k] = x
    edges = [centres[0] - (centres[1] - centres[0]) / 2]
    edges += [(centres[k] + centres[k + 1]) / 2 for k in range(4)]
    edges += [centres[4] + (centres[4] - centres[3]) / 2]
    score_y = puan if puan is not None else sum(SCORE_ROW) / 2
    total_y = not_ if not_ is not None else (score_y + (sum(TOTAL_ROW) - sum(SCORE_ROW)) / 2)
    row = max(30, total_y - score_y)
    crops = {}
    for k in range(5):
        y0, y1 = int(score_y - row * 0.75), int(score_y + row * 0.6)
        crops[SCORES[k]] = to_cell_height(band[max(0, y0):y1, int(edges[k]):int(edges[k + 1])][..., ::-1])
    y0, y1 = int(total_y - row * 0.5), int(total_y + row * 0.9)
    crops["Not"] = to_cell_height(band[max(0, y0):y1, int(edges[0]):int(edges[5])][..., ::-1])
    return crops


def accept(fields: dict) -> None:
    for k, key in enumerate(SCORES):
        f = fields[key]
        f["accepted"] = f["value"] is not None and f["confidence"] >= ACCEPT and float(f["value"]) <= MAXIMA[k]
    t = fields["Not"]
    t["accepted"] = t["value"] is not None and t["confidence"] >= ACCEPT
    values = [fields[k]["value"] for k in SCORES]
    if all(fields[k]["accepted"] for k in SCORES) and t["accepted"]:
        if abs(sum(float(v) for v in values) - float(t["value"])) > 1e-6:
            for key in SCORES + ["Not"]:
                fields[key]["accepted"] = False


def main(argv: list[str]) -> int:
    kind, root, truth, app, out = argv[0], Path(argv[1]), Path(argv[2]), Path(argv[3]), Path(argv[4])
    model = Path(argv[argv.index("--model") + 1]) if "--model" in argv else None
    anchors = {}
    if "--anchors" in argv:
        for line in open(argv[argv.index("--anchors") + 1], encoding="utf-8"):
            row = json.loads(line)
            anchors[row["image"]] = row["words"]
    numbers = {}
    for line in open(app, encoding="utf-8"):
        row = json.loads(line)
        for cell in (row.get("photo") or {}).get("cells", []):
            if cell["field"] == "Numara":
                numbers[row["image"]] = {"value": cell.get("value"), "accepted": bool(cell.get("accepted"))}
    session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"]) if model else None
    recognizer = Recognizer()
    with open(out, "w", encoding="utf-8") as f:
        for line in open(truth, encoding="utf-8"):
            row = json.loads(line)
            band = cv2.imread(str(root / "bands" / Path(row["image"]).with_suffix(".png")))
            crops = unet_cells(band, session) if kind == "unet" else florence_cells(band, anchors.get(row["image"], []))
            fields = {}
            for key, crop in crops.items():
                if crop is None:
                    fields[key] = {"value": None, "confidence": 1.0}
                    continue
                text, confidence = recognizer.read(np.ascontiguousarray(crop))
                value = text if re.fullmatch(r"\d{1,3}(\.\d)?", text) else None
                fields[key] = {"value": value, "confidence": float(confidence), "text": text}
            accept(fields)
            fields["Numara"] = numbers.get(row["image"].split("/")[-1], {"value": None, "accepted": False})
            f.write(json.dumps({"image": row["image"], "fields": fields}, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

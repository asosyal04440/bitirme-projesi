"""Experiment 1: ready-made small vision-language models read the table.

Every model gets the same input: the Soru-PÇ table cut out of the photo where
the app's registration puts it (experiments/vlm/make_bands.py), so they are
judged on reading, not on finding the sheet. A VLM gives no calibrated
confidence, so `accepted` is True for every value it returns: what it says is
what would be saved unless the instructor checks every cell.

usage: run_hf.py <florence|smolvlm> <testset dir> <truth.jsonl> <out.jsonl>
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import torch
from PIL import Image

SCORES = ["S1", "S2", "S3", "S4", "S5"]
# The table in the band image (1536 x 320), with room for writing that runs
# over its lines; and the midterm form's columns and rows in it.
TABLE = (0, 50, 1060, 270)
COLUMNS = [236, 374, 513, 673, 835, 996]
SCORE_ROW, TOTAL_ROW = (117, 171), (165, 209)
PROMPT = ("Read the handwritten numbers in this exam score table. The 'Puan' row has one score under each "
          "of S1..S5; the 'Not' row has the total. Answer only as JSON like "
          '{"S1": "12", "S2": "8", "S3": "15", "S4": "10", "S5": "20", "Not": "65"}.')


def band(root: Path, image: str) -> Image.Image:
    return Image.open(root / "bands" / Path(image).with_suffix(".png")).convert("RGB").crop(TABLE)


def parse_json(text: str) -> dict:
    fields = {}
    match = re.search(r"\{.*?\}", text, re.S)
    if match:
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            data = {}
        for key in SCORES + ["Not"]:
            value = str(data.get(key, "")).strip()
            if re.fullmatch(r"\d{1,3}([.,]\d+)?", value):
                fields[key] = {"value": value, "accepted": True}
    return fields


def by_place(found: list[tuple[float, float, str]]) -> dict:
    """Numbers found at (x, y) in band pixels go to the column and row they
    sit in most: a score is the number whose middle is in the score row of
    its column, the total one whose middle is below the score row."""
    fields = {}
    for x, y, text in sorted(found, key=lambda f: f[1]):
        if y >= (SCORE_ROW[1] + TOTAL_ROW[0]) / 2 + 8:
            if COLUMNS[0] - 20 <= x <= COLUMNS[-1] + 20:
                fields.setdefault("Not", {"value": text, "accepted": True})
            continue
        for k in range(5):
            if COLUMNS[k] <= x < COLUMNS[k + 1]:
                fields.setdefault(SCORES[k], {"value": text, "accepted": True})
    return fields


class Florence:
    """Florence-2-base, OCR with regions: each number with where it is."""

    def __init__(self):
        from transformers import AutoProcessor, Florence2ForConditionalGeneration
        rid = "florence-community/Florence-2-base"
        self.processor = AutoProcessor.from_pretrained(rid)
        self.model = Florence2ForConditionalGeneration.from_pretrained(rid, torch_dtype=torch.float16).to("cuda").eval()

    def read(self, image: Image.Image) -> tuple[dict, str]:
        task = "<OCR_WITH_REGION>"
        inputs = self.processor(text=task, images=image, return_tensors="pt").to("cuda", torch.float16)
        with torch.no_grad():
            ids = self.model.generate(**inputs, max_new_tokens=400, num_beams=3, do_sample=False)
        raw = self.processor.batch_decode(ids, skip_special_tokens=False)[0]
        parsed = self.processor.post_process_generation(raw, task=task, image_size=image.size)[task]
        found = []
        for label, quad in zip(parsed.get("labels", []), parsed.get("quad_boxes", [])):
            xs, ys = quad[0::2], quad[1::2]
            cx, cy = sum(xs) / 4 + TABLE[0], sum(ys) / 4 + TABLE[1]
            words = re.findall(r"\d{1,3}(?:[.,]\d)?", re.sub(r"</?s>", "", label))
            # Several numbers in one box: spread them over its width.
            for k, word in enumerate(words):
                x = min(xs) + (k + 0.5) * (max(xs) - min(xs)) / len(words) + TABLE[0]
                found.append((x, cy, word))
        return by_place(found), raw


class Smol:
    def __init__(self):
        from transformers import AutoModelForVision2Seq, AutoProcessor
        rid = "HuggingFaceTB/SmolVLM-256M-Instruct"
        self.processor = AutoProcessor.from_pretrained(rid)
        self.model = AutoModelForVision2Seq.from_pretrained(rid, torch_dtype=torch.bfloat16).to("cuda").eval()

    def read(self, image: Image.Image) -> tuple[dict, str]:
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
        prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = self.processor(text=prompt, images=[image], return_tensors="pt").to("cuda")
        with torch.no_grad():
            ids = self.model.generate(**inputs, max_new_tokens=80, do_sample=False)
        text = self.processor.batch_decode(ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        return parse_json(text), text


def main(argv: list[str]) -> int:
    kind, root, truth, out = argv[0], Path(argv[1]), Path(argv[2]), Path(argv[3])
    reader = Florence() if kind == "florence" else Smol()
    rows = [json.loads(line) for line in open(truth, encoding="utf-8")]
    start = time.time()
    with open(out, "w", encoding="utf-8") as f:
        for row in rows:
            fields, raw = reader.read(band(root, row["image"]))
            f.write(json.dumps({"image": row["image"], "fields": fields, "raw": raw[:500]}, ensure_ascii=False) + "\n")
    print(f"{kind}: {len(rows)} sheets, {(time.time() - start) / len(rows):.2f} s/sheet on the GPU")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

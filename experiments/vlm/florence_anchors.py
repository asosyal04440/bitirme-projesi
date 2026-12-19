"""Experiment 2b: Florence-2 finds the printed labels of the table (S1..S5
headers, Puan:, Not:) with their boxes; experiments/locator/read.py makes
the cells from them and reads the handwriting with the app's recognizer.

usage: florence_anchors.py <testset dir> <truth.jsonl> <out.jsonl>
writes per sheet the OCR words and their boxes in band pixels (1536 x 320).
"""
import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, Florence2ForConditionalGeneration


def main(argv):
    root, truth, out = Path(argv[0]), Path(argv[1]), Path(argv[2])
    rid = "florence-community/Florence-2-base"
    processor = AutoProcessor.from_pretrained(rid)
    model = Florence2ForConditionalGeneration.from_pretrained(rid, torch_dtype=torch.float16).to("cuda").eval()
    rows = [json.loads(line) for line in open(truth, encoding="utf-8")]
    task = "<OCR_WITH_REGION>"
    start = time.time()
    with open(out, "w", encoding="utf-8") as f:
        for row in rows:
            image = Image.open(root / "bands" / Path(row["image"]).with_suffix(".png")).convert("RGB")
            inputs = processor(text=task, images=image, return_tensors="pt").to("cuda", torch.float16)
            with torch.no_grad():
                ids = model.generate(**inputs, max_new_tokens=600, num_beams=3, do_sample=False)
            raw = processor.batch_decode(ids, skip_special_tokens=False)[0]
            parsed = processor.post_process_generation(raw, task=task, image_size=image.size)[task]
            words = [{"text": t.replace("</s>", "").replace("<s>", ""), "quad": [float(v) for v in q]}
                     for t, q in zip(parsed.get("labels", []), parsed.get("quad_boxes", []))]
            f.write(json.dumps({"image": row["image"], "words": words}, ensure_ascii=False) + "\n")
    print(f"{len(rows)} sheets, {(time.time() - start) / len(rows):.2f} s/sheet")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

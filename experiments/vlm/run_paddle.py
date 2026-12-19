"""Experiment 1b: PaddleOCR-VL-1.6 in its on-device form (LiteRT-LM, the
same file an Android app would load) reads the table band.

Runs in its own environment (pip install litert-lm). usage:
  run_paddle.py <model.litertlm> <testset dir> <truth.jsonl> <out.jsonl> <prompt> [--cpu]
prompt: "table" (Table Recognition:) or "ocr" (OCR:). Writes the raw answer;
experiments/vlm/parse_answers.py turns it into predictions.
"""
import json
import sys
import time
from pathlib import Path

import litert_lm

PROMPTS = {"table": "Table Recognition:", "ocr": "OCR:"}


def main(argv):
    model, root, truth, out, prompt = Path(argv[0]), Path(argv[1]), Path(argv[2]), Path(argv[3]), PROMPTS[argv[4]]
    backend = litert_lm.Backend.CPU if "--cpu" in argv else litert_lm.Backend.GPU
    rows = [json.loads(line) for line in open(truth, encoding="utf-8")]
    engine = litert_lm.Engine(str(model), backend=backend, vision_backend=backend, max_num_tokens=4096)
    start = time.time()
    with open(out, "w", encoding="utf-8") as f:
        for row in rows:
            # The table alone (as experiments/vlm/run_hf.py gives the other models).
            band = (root / "bands_table" / Path(row["image"]).with_suffix(".png")).resolve()
            conversation = engine.create_conversation(max_output_tokens=600)
            message = {"role": "user", "content": [{"type": "image", "path": str(band)}, {"type": "text", "text": prompt}]}
            answer = conversation.send_message(message)
            text = "".join(c.get("text", "") for c in answer["content"]) if isinstance(answer, dict) else str(answer)
            conversation.close()
            f.write(json.dumps({"image": row["image"], "raw": text}, ensure_ascii=False) + "\n")
            f.flush()
    print(f"{len(rows)} sheets, {(time.time() - start) / len(rows):.2f} s/sheet")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

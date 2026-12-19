"""Cuts the table band out of every test photo where the app's registration
puts it (bands.jsonl from the export_bands harness), at twice the template's
resolution: what every model of the experiments is given to read.

usage: make_bands.py <testset dir>   -> <testset>/bands/<image path>.png
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

SIZE = (1536, 320)


def main(root: Path) -> int:
    for line in open(root / "bands.jsonl", encoding="utf-8"):
        row = json.loads(line)
        photo = cv2.imread(str(root / row["image"]))
        quad = np.float32(row["quad"])
        dst = np.float32([[0, 0], [SIZE[0], 0], [SIZE[0], SIZE[1]], [0, SIZE[1]]])
        band = cv2.warpPerspective(photo, cv2.getPerspectiveTransform(quad, dst), SIZE, flags=cv2.INTER_CUBIC,
                                   borderMode=cv2.BORDER_REPLICATE)
        out = root / "bands" / Path(row["image"]).with_suffix(".png")
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), band)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1])))

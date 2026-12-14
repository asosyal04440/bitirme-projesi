# Digit cell recognizer

A small on-device model that reads one handwritten field crop: a score cell, the `Not:` total or the
student number. Names are not read; the student is identified by number.

| | |
|---|---|
| Architecture | fully convolutional CRNN + CTC (no recurrent layers), ~630k parameters, ~2.5 MB ONNX |
| Input | RGB crop → bilinear resize to height 32, width scaled (16–512, multiple of 4), values in [-1, 1] |
| Output | per-frame probabilities over blank + `0123456789.~` |
| Classes | `.` is any decimal separator (written `,` or `.`); `~` means a crossed-out correction is present |
| Confidence | the least certain character (each at its best frame); blank cells: minimum over frames |
| Runtime | `exam_infrastructure::recognition::CellRecognizer` (Rust, `tract-onnx`, no native libraries) |

The preprocessing and decoding in `model.py` are the contract re-implemented in Rust;
`crates/exam_infrastructure/tests/recognizer_parity.rs` checks the Rust reader against fixtures the
Python reference produced.

## Train

Training data: synthetic İnönü sheets whose digits come from EMNIST (about 3,600 writers) and the
CVL single digits (real pen strokes), plus the 1,262 real CVL training strings. Train on the GPU from
the project `.venv` (Python 3.12 with the CUDA build of PyTorch); `--device auto` picks CUDA.

```powershell
.venv/Scripts/python tools/synthetic/generate.py --count 400 --seed 701 --out data/synthetic/train-v3/shard-1 `
  --mnist-dir data/raw/emnist-digits data/raw/cvl/cvl-single --mnist-split train --no-images
# ... shards 1-12 (seeds 701-712); evaluation shards from MNIST/EMNIST/USPS test writers
.venv/Scripts/python tools/recognizer/train.py --train "data/synthetic/train-v3/shard-*" `
  --real-strings data/raw/cvl/strings-train/train --real-repeat 4 `
  --validation data/synthetic/eval-v2/shard-1 --test data/synthetic/eval-v2/shard-2 `
  --out models --name digit-crnn-v4 --epochs 35 --lr 1e-3 --workers 12 --width 1.5
.venv/Scripts/python tools/recognizer/evaluate_real.py --model models/digit-crnn-v4.pt `
  --cvl data/raw/cvl/strings-eval/cvl-strings-eval `
  --exclude-writers-from data/raw/cvl/strings-train data/raw/cvl/cvl-single --out models/digit-crnn-v4.real.json
.venv/Scripts/python tools/recognizer/export_fixtures.py --model models/digit-crnn-v4.onnx `
  --data data/synthetic/eval-v2/shard-2 --out crates/exam_infrastructure/tests/fixtures/recognizer
```

The validation split chooses the best epoch and the confidence threshold for automatic acceptance
(the lowest threshold whose accepted fields reach `--target-accuracy`, 99% by default, with at least
`--min-accepted` fields). The test split is scored once at the end with that threshold. Results,
data provenance and the ONNX hash are written to `models/<name>.metrics.json`.

## Real handwriting: CVL Digit Strings

`evaluate_real.py` scores a model on the CVL Digit Strings evaluation set (ICDAR 2013, TU Wien,
CC BY-NC 4.0): scanned 5–7 digit strings written with pens by real people. Writers that appear in
any CVL training part are excluded, which leaves **4,687 strings by 181 writers the model never
saw**. Strings are decoded like the student-number field (digits only), one image at a time as in
the app (batches pad narrow images with white, which flatters the score by about two points).

| Model | Training digits | Exact match | Character error rate |
|---|---|---|---|
| `digit-crnn-v1` | MNIST + handwriting fonts | 24.9% | 21.9% |
| `digit-crnn-v2` | + EMNIST + USPS | 19.1%\* | 26.7%\* |
| `digit-crnn-v3` | EMNIST + CVL pen digits + 1,262 real strings | 80.7% | 3.7% |
| `digit-crnn-v4` | as v3, 1.5× wider, pen-width augmentation | **83.0%** | **3.2%** |

\* measured with the earlier batched evaluation; the v2 weights were not kept.

v2 shows that more MNIST-style digits do not help: they are thick, centred bitmaps, while pen
writing is thin, slanted and touching. Real pen strokes are what closed the gap.

Caveat: v3 and v4 were trained on other parts of CVL (different writers, but the same forms, pens
and scanning), so CVL measures generalisation to new people more than to new paper and cameras.
Real İnönü sheets remain the decisive test.

### Ready-made models on the same test

`compare_models.py` runs ready-made recognizers on exactly the same strings, digits-only
(`models/comparison.json`):

| Model | Exact match | CER | Time per image | Size |
|---|---|---|---|---|
| **`digit-crnn-v4` (ours)** | **83.0%** | **3.2%** | 1.9 ms (CPU) | 5.4 MB |
| `digit-crnn-v3` (ours) | 80.7% | 3.7% | 1.2 ms (CPU) | 2.4 MB |
| PaddleOCR PP-OCRv4 mobile recognition | 39.1% | 18.7% | 15.1 ms (CPU) | 10.4 MB |
| TrOCR small handwritten (Microsoft) | 1.0% | 106% | 40.7 ms (RTX 4050 GPU) | 235 MB |

PaddleOCR is a general printed-text recogniser (6,600+ characters); handwritten digits are not
what it was trained for. TrOCR was trained on English handwritten text lines and writes words for
digit strings ("References and structures" for 136075); restricted to digit tokens it only repeats
digits. A narrow model trained for the task is both more accurate and far smaller and faster here.

## Current model: `digit-crnn-v4` (2026-10-22)

Width 1.5 (1.42 M parameters, 5.4 MB ONNX), trained 35 epochs on the RTX 4050 (about 66 s per
epoch) on the v3 data: 28,800 synthetic crops (EMNIST and CVL pen digits) and the CVL training
strings four times, with pen-width augmentation. Synthetic test split (MNIST/EMNIST/USPS test
writers): score cells 94.0%, `Not:` total 86.0%, student number 65.0%. On real CVL strings it is
right on 96.5% of the strings it reads with confidence ≥ 0.99 (21% of them) and on 92.7% at ≥ 0.9
(45%). Reading the six cells of a sheet takes about 80 ms on a laptop CPU in Rust (v3: 46 ms);
the extra accuracy is worth it, and confident readings let live scanning save a sheet in fewer
frames. Full numbers: `models/digit-crnn-v4.metrics.json` and `models/digit-crnn-v4.real.json`.

- Student-number errors are mostly one misread digit; matching the number against the course roster
  (unique candidate at edit distance ≤ 1) handles them.
- A first run with max LR 2e-3 stalled on the CTC "all blank" plateau; max LR 1e-3 is used since.

## Hard photos and real paper: `digit-crnn-v5b` next to v4 (2026-12-14)

v4 reads clean scans well but breaks on what a phone does to a sheet and on paper it has not seen:
in `robustness.py` (the same CVL strings blurred, shaken, darkened, washed out, shadowed, turned...)
a dark photo drops it from 82% to 7%, and on real bank checks it reads 43% while being sure of a
third of its wrong readings.

**Light normalization** (`model.normalize_light`, re-implemented in Rust): the paper's brightness
under each pixel is the greyscale closing of each channel over a 9×9 window, the crop is divided by
it and stretched about the paper (99th percentile stays white, 1st goes black, gain at most 8×).
Darkness, a shadow over part of the cell and a pale pen all come out as dark ink on white. A model
trained with it says so in its ONNX metadata (`light_normalized`), and `CellRecognizer` applies it
on its own. In front of v4 without retraining it fixes darkness but ruins blur and noise, so the
model has to learn it.

**`digit-crnn-v5b`**: v4 fine-tuned 8 epochs (`--init models/digit-crnn-v4.pt --robust 0.5
--light --lr 3e-4`): half the crops get `robust_augment` (turns up to 11°, blur, low resolution,
faint ink, hard or soft shadows, darkness, noise). Tried and not kept: the same without light
normalization (v5a: CVL 80.4%, less robust) and v5b trained 10 epochs more with motion blur (v5c:
no gain).

**The two together** (`CellRecognizer::with_light_model`, what the app and `exam-cli
--light-model` run): v5b reads every score and total cell; when it is below 0.9 confident and the
crop is neither dark nor faint, v4 reads it too and the more confident reading is kept. Student
numbers stay with v4 (v5b on dark or faint ones): eleven digits are seldom all confident, and v4
reads the synthetic sheets' numbers better. The rule was chosen on 500 CVL strings under the
degradations, the synthetic crops and the checks, and then measured on data it was not chosen on:

| `stress_test.py` (`models/stress-test.json`) | v4 | **v5b + v4** | v5b alone | PaddleOCR |
|---|---|---|---|---|
| ORAND-CAR-2014 CAR-A, 3,784 real Uruguayan checks | 43.4% | **62.4%** | 70.1% | 66.6% |
| ORAND-CAR-2014 CAR-B, 2,926 real Chilean checks | 43.4% | **53.9%** | 59.6% | 68.6% |
| ImageNet-C, 19 corruptions × 5 severities, 300 unseen CVL strings | 54.5% | **61.7%** | 63.2% | – |
| clean CVL strings (the same 300) | 83.3% | **84.7%** | 84.3% | – |
| confident (≥ 0.9) but wrong, ImageNet-C mean | 32.9% | **27.2%** | 19.3% | – |

ORAND-CAR-2014 (ICFHR 2014 digit string competition; amounts handwritten on bank checks over
security patterns, lines and separators, scanned at 200 dpi) is CC BY-NC-ND 4.0: it is only read
for evaluation, never trained on or redistributed. ImageNet-C is the standard corruption suite
(Hendrycks & Dietterich 2019, `imagecorruptions`); the biggest gains are impulse noise (22.6% →
60.7%), contrast (44.6% → 69.3%), speckle noise and fog; zoom blur (11.5%), spatter and snow stay
hard for every model. PaddleOCR is left out of the corruptions only because it is the slowest.

v5b alone is better still on real paper, but on the 200 synthetic sheets it reads fewer student
numbers (85.8% vs 87.3%). With the rule nothing there gets worse: scores 90.6% (v4 90.5%), student
numbers 87.3%, identity 85.8%, every wrong field still flagged for review, 0.28 s per sheet (v4
0.26 s; cells are now read on all cores at once, which took v4 alone from 0.31 s). Among readings
accepted at 0.98 the share that is wrong falls on synthetic cells (2.0% → 1.8%), degraded strings
(16.7% → 10.8%) and the checks (28.1% → 20.2%), so the acceptance thresholds stay.

```powershell
.venv/Scripts/python tools/recognizer/stress_test.py --orand data/raw/orand/ORAND-CAR-2014 `
  --cvl data/raw/cvl/strings-eval/cvl-strings-eval `
  --exclude-writers-from data/raw/cvl/strings-train data/raw/cvl/cvl-single --out models/stress-test.json
```

## Confidence and acceptance (`calibrate.py`)

Which readings the app accepts without the instructor is decided on measured error, after the
reject-option work on handwriting verification. `calibrate.py` scores each field kind: accuracy and
coverage of the accepted cells at each threshold and the calibration error. Student numbers are
measured on real handwriting (the half of the unseen CVL writers `self_train.py` holds out), score
and total cells on synthetic sheets with real digit strokes.

The confidence used to be the minimum over all frames of the winning probability, which also counts
the hesitation in the blank frames between digits. Taking the least certain *character* (each at
its best frame) separates right from wrong readings much better:

| How well wrong readings are told apart (AUROC) | number | score | total |
|---|---|---|---|
| minimum over frames (before) | 0.711 | 0.792 | 0.815 |
| least certain character (now) | **0.839** | **0.897** | **0.875** |

With it the app accepts from 0.98 (scores, totals) and 0.95 (numbers), set in
`exam_infrastructure::recognition`:

| Field | Before (0.8, minimum over frames) | Now |
|---|---|---|
| Score | 84% accepted, 96.6% of them right | 88% accepted, 98.1% right |
| Student number | 60% accepted, 90.5% right | 76% accepted, 92.7% right |
| Total | 75% accepted, 94.6% right | 73% accepted, 97.2% right |

No threshold reaches 99% on every field with useful coverage; the other checks (total = sum of the
scores, the roster) catch much of the rest.

## Adapting to new handwriting (`self_train.py`)

Self-training on the model's own confident readings (Wolf and Fink, ICPR 2022) was tried on the
unseen CVL writers and makes `digit-crnn-v4` worse (85.6% → 80.4% after 4 cycles; it collapses with
the strong distortion), because this model is already strong and its wrong pseudo-labels reinforce
themselves. The same loop on true labels raises it (85.6% → 87.0% in 2 cycles), so adaptation to
real sheets should use the cells the instructor confirmed or corrected. Details in the script.

## Tests

```powershell
python -m unittest discover -s tools/recognizer -p "test_*.py" -v
cargo test -p exam-infrastructure
```

## Limits

CVL strings and bank checks are real handwriting but not İnönü sheets: they are scans of whole
numbers, not phone photos of table cells. Out of its own domain the model is still too often sure of
a wrong reading (a fifth of the confident readings on the checks). They measure how well the model reads human pen digits; accuracy on
real sheets still has to be confirmed with instructor corrections from the review screen (stored on
the device as crop + corrected value), which can also fine-tune the model.

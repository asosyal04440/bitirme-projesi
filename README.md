# Sınav Okuyucu

İnönü Üniversitesi Bilgisayar Mühendisliği bitirme projesi. Sınav kâğıdını telefon kamerasıyla okuyan ve sonuçları program çıktılarına (PÇ) göre hesaplayan mobil uygulama.

Uygulama kâğıttaki Soru-PÇ tablosunu bulur, el yazısı puanları, toplam notu ve öğrenci numarasını okur. Puanların toplamını kâğıttaki notla karşılaştırır, emin olmadığı değerleri kırmızı gösterir ve Excel raporu hazırlar. Bütün işlemler telefonda yapılır, internet gerekmez ve öğrenci bilgisi hiçbir yere gönderilmez.

![Uygulama ekranları](mobile/screenshots/ekranlar.png)

*Ekranlardaki isimler, numaralar ve notlar uydurmadır.*

## Kurulum (Android)

1. [Son sürüm](https://github.com/asosyal04440/bitirme-projesi/releases/latest) sayfasından adı `arm64-v8a.apk` ile biten dosyayı telefona indirin.
2. Dosyayı açın. Telefon sorarsa bu kaynaktan yüklemeye izin verin.
3. Uygulama ilk kâğıt okutulurken kamera izni ister.

Android 7.0 veya üstü gerekir.

## Kullanım

1. Ana ekranda **Kâğıt okut** düğmesine basın ve kâğıdı kameraya gösterin. Ders, sınav ve soruların PÇ'leri kâğıttan okunur.
2. Soruların tam puanlarını girin. Kâğıtta basılı olmadıkları için uygulama bunları okuyamaz.
3. Kâğıtları art arda gösterin. Her kâğıt okununca kendiliğinden kaydedilir.
4. Kırmızı değerleri yanındaki resimle karşılaştırın, gerekiyorsa düzeltip onaylayın.
5. **Excel** düğmesiyle raporu alın.

Öğrenciler sekmesinden sınıf listesi yüklenirse numaralar isimlerle eşleştirilir.

## Kaynak kod

| Klasör | İçerik |
|---|---|
| `crates/` | Rust çekirdeği: sınav kuralları, görüntü işleme, el yazısı okuma |
| `mobile/` | Flutter uygulaması ve Rust köprüsü |
| `models/` | Eğitilmiş modeller ve ölçüm sonuçları |
| `tools/` | Yapay kâğıt üreteci, model eğitimi ve ölçüm araçları |
| `experiments/` | El yazısı bulucu modelin eğitimi ve denemeler |

Uygulamayı kaynak koddan derlemek için Flutter, Rust ve Android NDK gerekir:

```text
cd mobile
flutter build apk --release --split-per-abi
```

Teknik ayrıntılar aşağıda İngilizce olarak anlatılmıştır.

---

# Technical documentation

An offline-first Rust core that turns a phone photo of an İnönü exam sheet into per-student
learning-outcome (PÇ) results, with every uncertain field routed to instructor review. The same
core runs on Android and iOS inside the Flutter app in `mobile/`.

## Workspace layout

- `crates/exam_core`: pure domain — value objects, validation, session aggregation, PÇ results.
- `crates/exam_application`: use cases (`ProcessExamPage`, `FinalizeExamSession`), analyzer and
  repository ports, recognition confidence policy, course roster matching, instrumentation.
- `crates/exam_infrastructure`:
  - `recognition`: on-device digit cell recognizer (ONNX via `tract`, no native libraries);
  - `vision`: page registration against the blank template, cell alignment and cropping (pure Rust);
  - `sheet`: `TemplateSheetAnalyzer`, the `ExamDocumentAnalyzer` for the İnönü sheet;
  - `persistence`: in-memory repository for tests and local development.
- `crates/exam_import`: reads the exam definition from the instructor's Word file — course, term,
  exam type, the `Soru-PÇ` table, maximum scores from the question texts (`(20puan)`,
  `(3*10=30 puan)`) and the table column widths. Missing values are reported, never guessed.
- `crates/exam_cli`: `exam-cli import <docx>` shows what was imported; `exam-cli evaluate` runs the
  full pipeline over synthetic sheets and writes benchmark predictions.

Supporting tools (Python):

- `tools/benchmark`: model-independent evaluator for extraction results against golden data.
- `tools/synthetic`: generator of synthetic filled İnönü sheets (photos, field crops, golden data),
  because no real filled sheets are available.
- `tools/recognizer`: training (GPU), ONNX export and real-handwriting evaluation of the digit
  recognizers (`models/digit-crnn-v4.onnx` and the light-normalized `models/digit-crnn-v5b.onnx`),
  their comparison with ready-made OCR models and the stress tests.

## How a sheet is read

1. The exam structure (questions, their PÇ, maximum scores, score-cell columns) is imported from the
   exam's Word file; the rest of the header layout is the same on every sheet of the form.
2. The photo is registered against the top of the form (correlation of the printed structure: the
   header, the rules and the Soru-PÇ table's label column; the question columns and question texts
   differ per exam and are not used), then each cell edge snaps to its printed line. The search covers
   the sheet in any of four orientations, partly outside the frame (a close-up of the table) and on
   dark, coloured or textured desks (wide areas that are not white paper are ignored; when nothing is
   found, wide grey areas are taken for the sheet in a shadow and it is searched again); it runs on all
   CPU cores, about 0.2 s per camera frame on a laptop, and a moving sheet is then tracked.
3. Score cells, the `Not:` total and the student number are read by two small recognizers (5.4 MB
   each): a light-normalized one that copes with dark, shadowed and faint photos reads first, the
   other where it is unsure; names are never read — the student number is matched against the
   course roster.
4. The application validates everything (score ≤ maximum, total = sum of scores, roster
   near-matches) and sends anything uncertain to review. The form prints no PÇ weights: a question
   related to several PÇ (`(S3)-PÇ1,PÇ2`, also written `PÇ1,2`) counts in full towards each of them,
   never split.

On real handwriting — the CVL Digit Strings evaluation set, 4,687 numbers written by 181 people
whose writing was never used for training — the recognizer reads 83.0% of the 5–7 digit numbers
exactly, with a character error rate of 3.2% (the first, MNIST-trained model: 24.9%). On the same
test, ready-made models do much worse: PaddleOCR's mobile recogniser 39.1%, Microsoft's TrOCR
(handwritten) 1.0%. Under the standard image corruptions (ImageNet-C, 19 kinds × 5 strengths) the
two recognizers together read 61.7% (one alone 54.5%), and on real bank checks they have never seen
(ORAND-CAR-2014) 54–62% (one alone 43%). See `tools/recognizer/README.md`.

End-to-end on 200 synthetic photos with the reader built from the Word file (MNIST digits from
writers never used in training, roster of 193): the sheet found on 99.0% of the photos, scores 94.4% exact, student identity 88.3%, all 97
fields that need review are flagged, cell location IoU 0.92, about 0.3 s per sheet on a laptop
CPU. Matching the whole page instead of the header scores 94.5% here, but only because synthetic
sheets reuse the template's question text; that would not carry over to other exams. These are
synthetic-data results, not an accuracy claim for real sheets.

```text
cargo build --release -p exam-cli
target/release/exam-cli import tools/synthetic/templates/inonu-final-a.docx
target/release/exam-cli evaluate --template tools/synthetic/templates/inonu-final-a.json \
    --model models/digit-crnn-v4.onnx --exam tools/synthetic/templates/inonu-final-a.docx --max-scores S3=25,S4=25 \
    --roster-from-labels --out data/synthetic/e2e/report data/synthetic/e2e/shard-*
python tools/benchmark/evaluate.py --golden data/synthetic/e2e/report/golden.json \
    --predictions data/synthetic/e2e/report/predictions.json
```

## Mobile app (`mobile/`)

Flutter app ("Sınav Okuyucu", Android and iOS) using `shadcn_ui`
components. The Rust core is linked through `flutter_rust_bridge` 2.13 (`mobile/rust`): the
instructor adds an exam from its Word file (missing maximum scores are asked for, a roster CSV is
optional), scans sheets with the camera or gallery, checks or corrects every recognised cell next to
its photo crop and confirms the sheet (the Rust core re-validates the confirmed values: score ≤
maximum, total = sum), and sees PÇ results per sheet and for the class. Exams, sheets and crops are
kept in SQLite; corrected cells are also stored with their crops as training data for the
recognizer. "Excel" exports grades, PÇ and question analysis (`rust_xlsxwriter`) and shares the
file. Everything runs on the device. "Örnek sınavla dene" uses a bundled synthetic sample, so the
app can be shown without paper.

**No set-up: the exam is recognised from the sheet.** "Kâğıt okut" on the home screen opens the
camera; the first sheet shown is enough to set up the exam, without its Word file. The form is a
university standard: the sheet is located by its header, and the Soru-PÇ table is then found from its
own printed lines. Its rows are where the template has them on most forms; a form that prints the
table lower or with taller rows is recognised by the table's label column (`Soru-PÇ İlişkisi`,
`Puan:`, `Not:`), which no other block of lines on the page carries. The question columns are the
table's vertical lines (any number of questions, up to 20: the table ends where its horizontal lines
do, the columns are the vertical lines when they come out about equally wide, otherwise an equally
spaced layout snapped to the lines; robust to shadows, blur and a slightly turned photo; tested on 2,
4, 6 and 10 questions, `tools/synthetic/column_variants.py`), and the printed texts — `(S1)-PÇ2` per
column, `(S3)-PÇ1,PÇ2` for a question with several PÇ, or `(S3,S4)-PÇ3` over two columns, the course code and
name, the exam kind and term in the title, the group — are read with PaddleOCR's PP-OCRv4 mobile
recognition model (`models/ppocr-v4-rec.onnx`, Apache-2.0, run with `tract` in Rust; 7 crops read in
parallel, about 0.2 s per frame on a laptop). Fields are voted over consecutive frames and the exam is
taken once each field agrees in two frames. The course and exam are then saved as read and scanning
goes on with the same sheet: its scores are read and summed per PÇ at once. The maximum scores are not
printed on the sheet; until the instructor enters them (whenever convenient, from the scan screen or
the exam page, together with any correction to what was read) the PÇ are shown in points, and entering
them turns every saved sheet's PÇ into percentages. A question whose PÇ label could not be read is
named on the exam page and filled in the same way; until then its score reaches no PÇ. A sheet of an
exam that is already saved goes
straight to scanning. The Word import and the roster remain optional.

**Live scanning.** "Kâğıt tara" keeps the camera open: the instructor shows one sheet after
another, the Soru-PÇ table is outlined on the preview, and each sheet is saved with a green tick
(amber when a value needs checking) as soon as it is read, without taking photos. The sheet found
in one frame is tracked in the next (about 20 ms instead of a 180 ms full search), the readings of
consecutive frames are combined (agreeing frames outvote others but do not raise the confidence:
frames of one sheet are no independent witnesses, the same ink misread once is misread again; much
blurred frames are left out), and reading stops when one more frame would hardly change the combined reading (the stopping
rule of Bulatov, Fedotova and Arlazarov, ICPR 2020). A saved sheet is recognised when shown again
by its handwriting together with its values, so it is not saved twice; the student number is not
used for that, since it is the field most often misread. A sheet is taken as checked without the
instructor (green tick) only when every value is certain and consistent and its number is a student
of the class list; without a class list nothing can check the number, so every sheet is saved for a
look. Each sheet's course code and exam kind are read from its header: a sheet of another course or
exam is not saved, and one whose header does not read is saved for review. The Excel report is
rewritten after every saved sheet. On the Android emulator a tracked frame takes about 140 ms and a sheet is saved
0.2–0.9 s after it comes into view. Holding the phone sideways over the top of the sheet (header and
table only) also works.

**Adversarial testing.** Four "red team" agents tried to break the photo reading, the handwriting
values, the exam import and Excel export, and live scanning; each finding was reproduced, fixed and
kept as a test where it describes the expected behaviour (`crates/exam_import/tests/redteam_import.rs`,
`crates/exam_infrastructure/tests/redteam_parsers.rs`, `mobile/rust/src/redteam_export.rs`,
`mobile/test/redteam_roster_test.dart`). Among what was fixed:
- Word import:
  - a note naming a question, or a deduction note, taken for its points;
  - `PÇ1`/`Pç1`/`PC1`/`PÇ01` counted as different PÇ, and weights next to a PÇ taken for PÇ;
  - a question printed without a PÇ dropped from the exam;
  - a small file that unpacks to gigabytes.
- Excel export:
  - a score above a maximum entered later exported as confirmed;
  - a sheet scanned twice counted twice;
  - questions without a maximum left out;
  - one very long name breaking the report.
- Class list, course and exam matching:
  - quoted or re-ordered CSV columns dropped or misread;
  - course codes one letter apart (`BİLM`/`BLM`) taken for the same course;
  - a sheet of another group or midterm filed under an existing exam.
- Live scanning:
  - a blank total counted as accepted, which skipped the sum check;
  - confidence inflated by agreeing frames;
  - sheets taken as checked although the reader flagged the student.

Still open, measured on the real midterm photo with written-in digits:
- A sheet turned sideways, taken close up or partly out of frame is still found, but its cells can
  land a third of a cell off, so a "13" may read as a certain "3". Accepted wrong values rise from
  2.8% to 8–25%; the sum check catches most of them.
- Circled scores are read as 0.
- A decimal point is often lost (20.5 → 205; only the maximum catches it).
- The same digit misread in a score and in the total passes the sum check.

**Test recordings.** The record button on the scanning screen keeps every camera frame. Once the
sheets are checked, the exam page shares the recording with the confirmed values as a zip; on a
computer `RECORDING=<folder> cargo test --release live_replay -- --ignored --nocapture` replays it
through the scanner and scores what is saved: a test set of real sheets (the way video document
recognition is measured on MIDV-500). `live_eval` does the same with synthetic sheets shown as
hand-held clips (20 sheets, 14 frames each, a third of them blurred): with the stopping rule, the
blurred frames left out and the handwriting-and-values check, 18 sheets are saved (before: 17; one
was taken for another student's and dropped), none twice, 61.1% of them read entirely right (before:
52.9%), after 5.1 frames on average (before: 5.3). The 2 not saved are never found on their near-white,
shadowed desk.

**Papers tried and what they gave** (measured, not assumed): calibrated confidence after the
reject-option work on handwriting verification — fewer wrong readings accepted silently (scores:
3.4% → 1.9% at more coverage; `tools/recognizer/README.md`); the video stopping rule (above);
fitting the outline to the form's line junctions after Mahajan et al. (CBDAR 2019) — no gain on the
synthetic sheets and fewer students identified (85.8% → 83.3%), so not kept; self-training on the
model's own readings after Wolf and Fink (ICPR 2022) — worse for this model, while the same training
on checked values helps, so the instructor's corrections are the way to adapt it.

```text
cd mobile
flutter_rust_bridge_codegen generate    # after changing mobile/rust/src/api
flutter test                            # Dart unit tests
flutter test integration_test -d <device>   # full pipeline on a phone or emulator
flutter build apk --release
```

iOS is built without a Mac by the GitHub Actions workflow `.github/workflows/ios.yml` on a macOS
runner: it builds an unsigned `.ipa` (attached to the release for version tags) and runs the
integration tests on an iPhone simulator. The unsigned `.ipa` can be installed from Windows with a
sideloading tool that signs it with a free Apple ID (Sideloadly, AltStore); TestFlight or the App
Store needs a paid Apple Developer account and signing secrets in the workflow.

The sample exam (`tools/synthetic/templates/inonu-final-a.docx`) and the template image are the real
İnönü sheet with the instructor's name and the question texts removed.

The template, model and sample files in `mobile/assets/` are copies of
`tools/synthetic/templates/`, `models/` and the sample sheet; keep them in sync.

## Verification

```text
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
python -m unittest discover -s tools/benchmark -p "test_*.py"
python -m unittest discover -s tools/synthetic -p "test_*.py"
python -m unittest discover -s tools/recognizer -p "test_*.py"
```

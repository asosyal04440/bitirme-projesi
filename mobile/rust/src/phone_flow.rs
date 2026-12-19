//! What the instructor does on the phone, replayed on the computer: the exam
//! is set up from a photo of a sheet, then sheets are scanned with the live
//! camera, and each saved sheet is shown as the review screen shows it.
//!
//! The camera is played by the photos: each becomes a stream of frames as the
//! phone sends them (1920 x 1080 YUV 420, the sensor turned a quarter, a hand
//! that is never quite still, now and then a blurred frame). The same models
//! and the same code paths as the app are used, so a run here is a run on the
//! phone, but for the speed (the phone is a few times slower).
//!
//! ```text
//! PHONE_SETUP=<sheet photo the exam is set up from>
//! PHONE_SHEETS=<photo or folder of photos to scan>
//! [PHONE_MAX=15,20,20,20,25]   maximum scores entered (none: not entered yet)
//! [PHONE_TRUTH=truth.jsonl]    {"image", "truth_scores", "truth_total", "truth_student"}
//! [PHONE_ROSTER=roster.txt]    "number;name" lines
//! cargo test --release -p rust_lib_sinav_okuyucu phone_flow -- --ignored --nocapture
//! ```
//! It prints the report and writes it next to the photos as `phone-flow.txt`.

use crate::api::camera::{CameraFrame, FrameFormat, FramePlane, ScanState};
use crate::api::reader::{ExamReader, MaximumScore, RosterStudent, SheetResult};
use crate::api::scanner::SheetScanner;
use exam_infrastructure::vision::{warp_quad, Point};
use image::RgbImage;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// The frame the phone's camera sends (`ResolutionPreset.veryHigh`), sensor
/// orientation: the long side across.
const FRAME: (u32, u32) = (1920, 1080);
/// Frames a sheet is held in view at most before giving up.
const MOST_FRAMES: usize = 40;
/// As the review screen (`sheet_review_page.dart`): a value shows in red
/// unless it was accepted and read at least this surely.
const CONFIDENT: f32 = 0.8;

fn repo(path: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(path)
}

fn asset(path: &str) -> Vec<u8> {
    std::fs::read(repo(path)).unwrap_or_else(|e| panic!("{path}: {e}"))
}

/// A small pseudo-random sequence, the same on every run.
struct Hand(u64);

impl Hand {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) as f64) / f64::from(1u32 << 31)
    }

    /// Uniform in `-1..1`.
    fn signed(&mut self) -> f64 {
        self.next() * 2.0 - 1.0
    }
}

/// The `index`th frame of the camera held over `photo` (upright): the phone
/// in portrait shows the scene 9:16; the hand moves it a little, turns it a
/// degree, and some frames are blurred by the motion.
/// A photo as the camera sees the sheet: upright, as the phone is held over
/// it in portrait (a photo taken in landscape is turned).
fn held_upright(photo: RgbImage) -> RgbImage {
    if photo.width() > photo.height() {
        image::imageops::rotate90(&photo)
    } else {
        photo
    }
}

fn camera_frame(photo: &RgbImage, hand: &mut Hand, index: usize) -> CameraFrame {
    let (pw, ph) = (f64::from(photo.width()), f64::from(photo.height()));
    // The upright view is FRAME turned: 1080 wide, 1920 high.
    let (vw, vh) = (f64::from(FRAME.1), f64::from(FRAME.0));
    // The instructor holds the phone so that the whole sheet is in view: the
    // photo fits across the view, with the desk above and below it.
    let scale = (pw / vw).max(ph / vh) * (1.0 + 0.04 * hand.next());
    let (cw, ch) = (vw * scale, vh * scale);
    let (cx, cy) = (
        pw / 2.0 + hand.signed() * 0.01 * pw,
        ph / 2.0 + hand.signed() * 0.01 * ph,
    );
    let angle = hand.signed() * 1.0_f64.to_radians();
    let (sin, cos) = angle.sin_cos();
    let corner = |dx: f64, dy: f64| Point::new(cx + dx * cos - dy * sin, cy + dx * sin + dy * cos);
    let quad = [
        corner(-cw / 2.0, -ch / 2.0),
        corner(cw / 2.0, -ch / 2.0),
        corner(cw / 2.0, ch / 2.0),
        corner(-cw / 2.0, ch / 2.0),
    ];
    let mut upright = warp_quad(photo, &quad, FRAME.1, FRAME.0);
    if let Ok(dir) = std::env::var("PHONE_DUMP") {
        let _ = upright.save(format!("{dir}/frame{index:02}.png"));
    }
    // Every fifth frame is taken while the hand moves.
    if index % 5 == 4 {
        upright = image::imageops::blur(&upright, 2.5);
    }
    // The sensor's picture: the upright view turned a quarter back; the
    // frame says it is to be turned 90 degrees clockwise.
    let sensor = image::imageops::rotate270(&upright);
    yuv420(&sensor, 90)
}

/// Android's YUV 420 layout: a Y plane, and U and V sharing one buffer with
/// a pixel stride of 2.
fn yuv420(image: &RgbImage, rotation: u32) -> CameraFrame {
    let (w, h) = (image.width() as usize, image.height() as usize);
    let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
    let mut y = vec![0_u8; w * h];
    let mut vu = vec![0_u8; cw * ch * 2];
    for (x, row, p) in image.enumerate_pixels() {
        let (r, g, b) = (f32::from(p[0]), f32::from(p[1]), f32::from(p[2]));
        let luma = 0.299 * r + 0.587 * g + 0.114 * b;
        y[row as usize * w + x as usize] = luma.round() as u8;
        if x % 2 == 0 && row % 2 == 0 {
            let i = (row as usize / 2) * cw + x as usize / 2;
            vu[2 * i] = ((r - luma) / 1.402 + 128.0).round().clamp(0.0, 255.0) as u8;
            vu[2 * i + 1] = ((b - luma) / 1.772 + 128.0).round().clamp(0.0, 255.0) as u8;
        }
    }
    let u = vu[1..].to_vec();
    let plane = |bytes: Vec<u8>, row_stride: usize, pixel_stride: u32| FramePlane {
        bytes,
        row_stride: row_stride as u32,
        pixel_stride,
    };
    CameraFrame {
        width: w as u32,
        height: h as u32,
        format: FrameFormat::Yuv420,
        planes: vec![plane(y, w, 1), plane(u, cw * 2, 2), plane(vu, cw * 2, 2)],
        rotation,
    }
}

/// As `review_labels.dart` says it.
fn review_text(reason: &str, field: &str, detail: Option<&str>) -> String {
    let field = if let Some(id) = field
        .strip_prefix("question ")
        .and_then(|f| f.strip_suffix(" score"))
    {
        if id.chars().all(|c| c.is_ascii_digit()) {
            format!("S{id} puanı")
        } else {
            format!("{id} puanı")
        }
    } else if field.contains("declared total") {
        "Toplam not".to_owned()
    } else if field.contains("student number") {
        "Öğrenci numarası".to_owned()
    } else {
        field.to_owned()
    };
    match reason {
        "low_confidence" => format!("{field} emin olunamadan okundu."),
        "blank_field" => format!("{field} boş görünüyor."),
        "total_mismatch" => {
            "Kâğıttaki toplam not, soru puanlarının toplamıyla tutmuyor.".to_owned()
        }
        "score_exceeds_maximum" => format!("{field} tam puandan büyük okundu."),
        "unresolved_student_identity" => "Öğrenci belirlenemedi; numarayı kontrol edin.".to_owned(),
        "header_unverified" => "Kâğıdın ders kodu ya da sınav türü okunamadı.".to_owned(),
        "column_count" => {
            "Bir sorunun hücresinde iki sütunun puanı var: sınavı kâğıttan yeniden kurun."
                .to_owned()
        }
        "student_number_length" => {
            format!("Öğrenci numarası 11 hane değil ({}).", detail.unwrap_or(""))
        }
        other => format!("{field}: {other}"),
    }
}

#[derive(Default)]
struct Truth {
    scores: Vec<String>,
    total: Option<String>,
    student: Option<String>,
}

fn truths() -> std::collections::HashMap<String, Truth> {
    let Ok(path) = std::env::var("PHONE_TRUTH") else {
        return Default::default();
    };
    std::fs::read_to_string(path)
        .unwrap()
        .lines()
        .filter_map(|line| {
            let row: serde_json::Value = serde_json::from_str(line).ok()?;
            let name = Path::new(row["image"].as_str()?)
                .file_name()?
                .to_string_lossy()
                .to_string();
            let text = |v: &serde_json::Value| v.as_str().map(str::to_owned);
            Some((
                name,
                Truth {
                    scores: row["truth_scores"]
                        .as_array()
                        .map(|a| a.iter().map(|v| text(v).unwrap_or_default()).collect())
                        .unwrap_or_default(),
                    total: text(&row["truth_total"]),
                    student: text(&row["truth_student"]),
                },
            ))
        })
        .collect()
}

fn photos(path: &Path) -> Vec<PathBuf> {
    if path.is_file() {
        return vec![path.to_owned()];
    }
    let mut found: Vec<PathBuf> = std::fs::read_dir(path)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| {
            p.extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("jpg") || e.eq_ignore_ascii_case("png"))
        })
        .collect();
    found.sort();
    found
}

/// One sheet's review screen as text, and whether it matches the truth.
fn review(
    name: &str,
    sheet: &SheetResult,
    truth: Option<&Truth>,
    out: &mut String,
) -> (usize, usize, usize) {
    let (mut right, mut wrong_shown_sure, mut fields) = (0, 0, 0);
    for cell in &sheet.cells {
        let red = !(cell.accepted && cell.confidence >= CONFIDENT);
        let want = truth.map(|t| match cell.field.as_str() {
            "Numara" => t.student.clone().unwrap_or_default(),
            "Not" => t.total.clone().unwrap_or_default(),
            field => field
                .strip_prefix('S')
                .and_then(|n| n.parse::<usize>().ok())
                .and_then(|n| t.scores.get(n - 1).cloned())
                .unwrap_or_default(),
        });
        let shown = cell.value.clone().unwrap_or_default();
        let mark = match &want {
            Some(w) if *w == shown => {
                right += 1;
                "✓".to_owned()
            }
            Some(w) => {
                if !red {
                    wrong_shown_sure += 1;
                }
                format!("✗ (doğrusu {:?})", w)
            }
            None => String::new(),
        };
        fields += 1;
        out.push_str(&format!(
            "  {:7} {:>12}  güven %{:<3} {:8} {}\n",
            cell.field,
            format!("{shown:?}"),
            (cell.confidence * 100.0).round(),
            if red { "kırmızı" } else { "siyah" },
            mark
        ));
    }
    let mut issues: Vec<String> = sheet
        .issues
        .iter()
        .map(|i| review_text(&i.reason, &i.field, i.detail.as_deref()))
        .collect();
    issues.dedup();
    for issue in issues {
        out.push_str(&format!("  ! {issue}\n"));
    }
    let _ = name;
    (right, wrong_shown_sure, fields)
}

#[test]
#[ignore = "replays the phone on photos; run on demand"]
fn phone_flow() {
    let var = |n: &str| std::env::var(n).unwrap_or_else(|_| panic!("{n}=… (see phone_flow.rs)"));
    let setup = PathBuf::from(var("PHONE_SETUP"));
    let sheets = PathBuf::from(var("PHONE_SHEETS"));
    let maxima: Vec<String> = std::env::var("PHONE_MAX")
        .map(|m| m.split(',').map(str::to_owned).collect())
        .unwrap_or_default();
    let roster = || -> Vec<RosterStudent> {
        std::env::var("PHONE_ROSTER")
            .map(|path| {
                std::fs::read_to_string(path)
                    .unwrap()
                    .lines()
                    .filter_map(|l| l.split_once(';'))
                    .map(|(n, name)| RosterStudent {
                        number: n.trim().to_owned(),
                        name: name.trim().to_owned(),
                    })
                    .collect()
            })
            .unwrap_or_default()
    };
    let truths = truths();
    let mut out = String::new();

    // 1. "Kâğıttan sınav kur": the camera over the setup sheet.
    let template_json =
        String::from_utf8(asset("tools/synthetic/templates/inonu-final-a.json")).unwrap();
    let template_png = asset("tools/synthetic/templates/inonu-final-a.png");
    let ocr = asset("models/ppocr-v4-rec.onnx");
    let keys = String::from_utf8(asset("models/ppocr-v4-rec.keys.txt")).unwrap();
    let scanner = SheetScanner::new(
        template_json.clone(),
        template_png.clone(),
        ocr.clone(),
        keys.clone(),
    )
    .unwrap();
    let photo =
        held_upright(crate::api::reader::decode_photo(&std::fs::read(&setup).unwrap()).unwrap());
    let mut hand = Hand(7);
    let mut definition = None;
    let mut setup_frames = 0;
    for index in 0..MOST_FRAMES {
        setup_frames += 1;
        let update = scanner
            .detect_frame(camera_frame(&photo, &mut hand, index))
            .unwrap();
        if update.definition.is_some() {
            definition = update.definition;
            break;
        }
    }
    out.push_str(&format!(
        "== Sınav kurulumu: {}\n",
        setup.file_name().unwrap().to_string_lossy()
    ));
    let Some(definition) = definition else {
        out.push_str(&format!("  sınav {setup_frames} karede tanınmadı\n"));
        eprint!("{out}");
        panic!("exam not set up");
    };
    out.push_str(&format!(
        "  {} kare; {} {} {}\n",
        setup_frames,
        definition.course_code.as_deref().unwrap_or("?"),
        definition.exam_kind.as_deref().unwrap_or("?"),
        definition
            .questions
            .iter()
            .map(|q| format!("{}:{}", q.printed_id, q.outcomes.join("-")))
            .collect::<Vec<_>>()
            .join(" ")
    ));
    let maximum_scores = || -> Vec<MaximumScore> {
        definition
            .questions
            .iter()
            .zip(&maxima)
            .map(|(q, m)| MaximumScore {
                question: q.printed_id.clone(),
                value: m.clone(),
            })
            .collect()
    };
    let model = asset("models/digit-crnn-v4.onnx");
    let light = asset("models/digit-crnn-v5b.onnx");

    // 2. Each sheet scanned as on the phone, in a scanning session of its own.
    let (mut right, mut sure_wrong, mut fields, mut times) = (0, 0, 0, Vec::new());
    for path in photos(&sheets) {
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        let reader = ExamReader::from_definition(
            template_json.clone(),
            template_png.clone(),
            model.clone(),
            light.clone(),
            ocr.clone(),
            keys.clone(),
            definition.clone(),
            maximum_scores(),
            roster(),
        )
        .unwrap();
        let photo =
            held_upright(crate::api::reader::decode_photo(&std::fs::read(&path).unwrap()).unwrap());
        let mut hand = Hand(name.bytes().map(u64::from).sum());
        let mut saved = None;
        let mut frame_times = Vec::new();
        for index in 0..MOST_FRAMES {
            let frame = camera_frame(&photo, &mut hand, index);
            let start = Instant::now();
            let update = reader.scan_frame(frame).unwrap();
            frame_times.push(start.elapsed().as_secs_f64() * 1000.0);
            if update.state == ScanState::Saved {
                saved = Some((update.sheet.unwrap(), update.verified, index + 1));
                break;
            }
        }
        let mean = frame_times.iter().sum::<f64>() / frame_times.len() as f64;
        let most = frame_times.iter().copied().fold(0.0, f64::max);
        times.extend(frame_times.iter().copied());
        match saved {
            None => out.push_str(&format!(
                "== {name}: {MOST_FRAMES} karede kaydedilmedi (kare başına {mean:.0} ms)\n"
            )),
            Some((sheet, verified, frames)) => {
                out.push_str(&format!(
                    "== {name}: {frames}. karede kaydedildi, {}; kare başına ort. {mean:.0} ms, en çok {most:.0} ms\n",
                    if verified { "kendiliğinden onaylı" } else { "kontrol bekliyor" }
                ));
                let (r, w, f) = review(&name, &sheet, truths.get(&name), &mut out);
                right += r;
                sure_wrong += w;
                fields += f;
            }
        }
    }
    if !truths.is_empty() {
        out.push_str(&format!(
            "== Toplam: {fields} alanın {right}'i doğru; yanlış olup siyah (güvenilir) gösterilen: {sure_wrong}\n"
        ));
    }
    if !times.is_empty() {
        times.sort_by(f64::total_cmp);
        out.push_str(&format!(
            "== Kare süresi (bilgisayar): ortanca {:.0} ms, en kötü %10 {:.0} ms\n",
            times[times.len() / 2],
            times[times.len() * 9 / 10]
        ));
    }
    eprint!("{out}");
    let report = if sheets.is_dir() {
        sheets.join("phone-flow.txt")
    } else {
        sheets.with_file_name("phone-flow.txt")
    };
    std::fs::write(report, out).unwrap();
}

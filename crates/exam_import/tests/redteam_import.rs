//! RED TEAM: attacks on the Word import. Each test asserts the behaviour the
//! instructor would expect; a failing test is a reproduced finding. Run with
//! `cargo test --release -p exam-import --test redteam_import -- --nocapture`.

use exam_core::domain::{LearningOutcomeId, QuestionId, ScoreValue};
use exam_import::{ImportError, ImportWarning, ImportedExam};
use std::io::{Cursor, Read, Write};

const SAMPLE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../tools/synthetic/templates/inonu-final-a.docx"
);
const OUT: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../data/work/redteam/import"
);

fn entries(bytes: &[u8]) -> Vec<(String, Vec<u8>)> {
    let mut archive = zip::ZipArchive::new(Cursor::new(bytes)).unwrap();
    (0..archive.len())
        .map(|i| {
            let mut file = archive.by_index(i).unwrap();
            let name = file.name().unwrap().to_string();
            let mut data = Vec::new();
            file.read_to_end(&mut data).unwrap();
            (name, data)
        })
        .collect()
}

fn pack(files: &[(String, Vec<u8>)]) -> Vec<u8> {
    let mut writer = zip::ZipWriter::new(Cursor::new(Vec::new()));
    let options = zip::write::SimpleFileOptions::default()
        .compression_method(zip::CompressionMethod::Deflated)
        .large_file(true);
    for (name, data) in files {
        writer.start_file(name.as_str(), options).unwrap();
        writer.write_all(data).unwrap();
    }
    writer.finish().unwrap().into_inner()
}

fn esc(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn paragraph(text: &str) -> String {
    format!(
        r#"<w:p><w:r><w:t xml:space="preserve">{}</w:t></w:r></w:p>"#,
        esc(text)
    )
}

/// The sample with its `Soru-PÇ` mapping row replaced by `labels` (one cell
/// each, after the `Soru-PÇ İlişkisi` cell) and its body replaced by
/// `body_xml` (raw WordprocessingML, kept before the section properties).
fn build(first_cell: &str, labels: &[&str], body_xml: &str) -> Vec<u8> {
    let mut files = entries(&std::fs::read(SAMPLE).unwrap());
    for (name, data) in files.iter_mut() {
        if name == "word/header2.xml" {
            let xml = String::from_utf8(data.clone()).unwrap();
            let at = xml.find("Soru-P").unwrap();
            let start = xml[..at].rfind("<w:tr ").unwrap();
            let end = xml[at..].find("</w:tr>").unwrap() + at + "</w:tr>".len();
            let mut row = String::from("<w:tr>");
            let mut cell = |text: &str, width: u32| {
                row.push_str(&format!(
                    r#"<w:tc><w:tcPr><w:tcW w:w="{width}" w:type="dxa"/></w:tcPr>{}</w:tc>"#,
                    text.split('\n').map(paragraph).collect::<String>()
                ));
            };
            cell(first_cell, 1336);
            for label in labels {
                cell(label, 1121);
            }
            row.push_str("</w:tr>");
            *data = format!("{}{}{}", &xml[..start], row, &xml[end..]).into_bytes();
        }
        if name == "word/document.xml" {
            let xml = String::from_utf8(data.clone()).unwrap();
            let start = xml.find("<w:body>").unwrap() + "<w:body>".len();
            let end = xml.find("<w:sectPr").unwrap();
            *data = format!("{}{}{}", &xml[..start], body_xml, &xml[end..]).into_bytes();
        }
    }
    pack(&files)
}

fn body(paragraphs: &[&str]) -> String {
    paragraphs.iter().map(|p| paragraph(p)).collect()
}

fn import(labels: &[&str], paragraphs: &[&str]) -> ImportedExam {
    ImportedExam::from_docx(&build("Soru-PÇ İlişkisi", labels, &body(paragraphs))).unwrap()
}

fn save(name: &str, bytes: &[u8]) {
    std::fs::create_dir_all(OUT).unwrap();
    std::fs::write(format!("{OUT}/{name}"), bytes).unwrap();
}

fn show(exam: &ImportedExam) -> Vec<(String, Vec<String>, Option<String>)> {
    exam.questions
        .iter()
        .map(|q| {
            (
                q.printed_id.clone(),
                q.outcomes.iter().map(|o| o.as_str().to_owned()).collect(),
                q.maximum_score.map(|v| v.to_string()),
            )
        })
        .collect()
}

fn qid(text: &str) -> QuestionId {
    QuestionId::new(text).unwrap()
}

fn maximum(exam: &ImportedExam, id: &str) -> Option<String> {
    exam.questions
        .iter()
        .find(|q| q.id == qid(id))
        .and_then(|q| q.maximum_score)
        .map(|v| v.to_string())
}

const FOUR: [&str; 4] = ["(S1)-PÇ2", "(S2)-PÇ1", "(S3)-PÇ3", "(S4)-PÇ2"];

// ---------------------------------------------------------------- baseline

#[test]
fn rt_baseline_rebuilt_sample_still_imports() {
    let exam = import(
        &FOUR,
        &[
            "S.1. Birinci (20 puan)",
            "S.2. İkinci (30 puan)",
            "S.3. Üçüncü (25 puan)",
            "S.4. Dördüncü (25 puan)",
        ],
    );
    println!("{:?}\n{:?}", show(&exam), exam.warnings);
    assert_eq!(exam.questions.len(), 4);
    assert_eq!(maximum(&exam, "4").as_deref(), Some("25"));
    assert!(exam.warnings.is_empty());
}

// ------------------------------------------------------- archive / XML

#[test]
fn rt_zero_byte_and_garbage_are_errors_not_panics() {
    for bytes in [Vec::new(), b"PK\x03\x04garbage".to_vec(), vec![0u8; 4096]] {
        let result = ImportedExam::from_docx(&bytes);
        println!("{} bytes -> {:?}", bytes.len(), result.as_ref().err());
        assert!(matches!(result, Err(ImportError::Archive(_))));
    }
    // A zip without word/document.xml, and one whose document is not XML.
    let r = ImportedExam::from_docx(&pack(&[("a.txt".into(), b"x".to_vec())]));
    assert!(matches!(r, Err(ImportError::MissingPart(_))), "{r:?}");
    let r = ImportedExam::from_docx(&pack(&[("word/document.xml".into(), b"<w:p><<<".to_vec())]));
    println!("bad xml -> {r:?}");
    assert!(r.is_err());
    // UTF-16 document part (legal XML, not UTF-8).
    let utf16: Vec<u8> = "<?xml version=\"1.0\" encoding=\"UTF-16\"?><w:document/>"
        .encode_utf16()
        .flat_map(u16::to_le_bytes)
        .collect();
    let r = ImportedExam::from_docx(&pack(&[("word/document.xml".into(), utf16)]));
    println!("utf16 -> {r:?}");
    assert!(r.is_err());
}

#[test]
fn rt_truncated_sample_is_an_error() {
    let bytes = std::fs::read(SAMPLE).unwrap();
    for cut in [10, bytes.len() / 2, bytes.len() - 10] {
        let r = ImportedExam::from_docx(&bytes[..cut]);
        println!("cut at {cut} -> {:?}", r.as_ref().err());
        assert!(r.is_err());
    }
}

/// A small .docx whose document.xml inflates to `megabytes` MB: the reader
/// has no size limit and holds it all in memory.
#[test]
fn rt_docx_bomb_has_no_size_limit() {
    let megabytes: usize = std::env::var("RT_BOMB_MB")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(256);
    let mut files = entries(&std::fs::read(SAMPLE).unwrap());
    for (name, data) in files.iter_mut() {
        if name == "word/document.xml" {
            let xml = String::from_utf8(data.clone()).unwrap();
            let at = xml.find("<w:body>").unwrap() + "<w:body>".len();
            let mut bomb = String::with_capacity(xml.len() + (megabytes << 20));
            bomb.push_str(&xml[..at]);
            bomb.push_str(&" ".repeat(megabytes << 20));
            bomb.push_str(&xml[at..]);
            *data = bomb.into_bytes();
        }
    }
    let bytes = pack(&files);
    save("bomb.docx", &bytes);
    let started = std::time::Instant::now();
    let result = ImportedExam::from_docx(&bytes);
    println!(
        "docx of {} KB inflating to {megabytes} MB: {:?} after {:.1}s",
        bytes.len() / 1024,
        result
            .as_ref()
            .map(|e| e.questions.len())
            .map_err(|e| e.to_string()),
        started.elapsed().as_secs_f64()
    );
    // Expected: refused as too large before decompressing everything.
    assert!(
        result.is_err(),
        "a {} KB file was fully inflated to {megabytes} MB and accepted",
        bytes.len() / 1024
    );
}

#[test]
fn rt_no_question_table_and_two_tables() {
    // No mapping row at all.
    let bytes = build("Başka tablo", &FOUR, &body(&["S.1. (20 puan)"]));
    let r = ImportedExam::from_docx(&bytes);
    println!("no table -> {:?}", r.as_ref().err());
    assert!(matches!(r, Err(ImportError::NoQuestionTable)));
}

#[test]
fn rt_label_cell_variants_are_recognised() {
    // Word's AutoFormat turns " - " into an en dash; "Soru PÇ" without a
    // hyphen; "Soru/PÇ".
    let mut failures = Vec::new();
    for first in [
        "Soru - PÇ İlişkisi",
        "Soru – PÇ İlişkisi",
        "Soru PÇ İlişkisi",
        "Soru/PÇ İlişkisi",
        "SORU-PÇ İLİŞKİSİ",
        "Soru-Program Çıktısı İlişkisi",
    ] {
        let r = ImportedExam::from_docx(&build(first, &FOUR, &body(&["S.1. (20 puan)"])));
        println!(
            "{first:?} -> {:?}",
            r.as_ref()
                .map(|e| e.questions.len())
                .map_err(|e| e.to_string())
        );
        if r.is_err() {
            failures.push(first);
        }
    }
    assert!(failures.is_empty(), "table not found for {failures:?}");
}

#[test]
fn rt_foreign_namespace_prefix_is_read() {
    // Same document with the WordprocessingML namespace bound to another
    // prefix (legal XML; produced by some generators).
    let mut files = entries(&build(
        "Soru-PÇ İlişkisi",
        &FOUR,
        &body(&["S.1. (20 puan)"]),
    ));
    for (name, data) in files.iter_mut() {
        if name.starts_with("word/") && name.ends_with(".xml") {
            let xml = String::from_utf8(data.clone()).unwrap();
            *data = xml
                .replace("<w:", "<ns9:")
                .replace("</w:", "</ns9:")
                .replace(" w:", " ns9:")
                .replace("xmlns:w=", "xmlns:ns9=")
                .into_bytes();
        }
    }
    let r = ImportedExam::from_docx(&pack(&files));
    println!(
        "prefix ns9 -> {:?}",
        r.as_ref()
            .map(|e| e.questions.len())
            .map_err(|e| e.to_string())
    );
    assert!(r.is_ok());
}

// ------------------------------------------------------- mapping labels

#[test]
fn rt_outcome_spelling_variants_are_one_outcome() {
    // The same PÇ1 typed four ways in one table.
    let exam = import(
        &["(S1)-PÇ1", "(S2)-Pç1", "(S3)-PC1", "(S4)-pç1"],
        &[
            "S.1. (25 puan)",
            "S.2. (25 puan)",
            "S.3. (25 puan)",
            "S.4. (25 puan)",
        ],
    );
    let outcomes: std::collections::BTreeSet<String> = exam
        .questions
        .iter()
        .flat_map(|q| q.outcomes.iter().map(|o| o.as_str().to_owned()))
        .collect();
    let domain = exam.to_exam("x", "x").unwrap();
    println!(
        "{:?}\nlearning outcomes in the exam: {:?}\nwarnings: {:?}",
        show(&exam),
        domain.learning_outcomes.keys().collect::<Vec<_>>(),
        exam.warnings
    );
    assert_eq!(
        outcomes.len(),
        1,
        "one PÇ split into {outcomes:?} without a warning"
    );
}

#[test]
fn rt_leading_zero_outcome_is_the_same_outcome() {
    let exam = import(
        &["(S1)-PÇ01", "(S2)-PÇ1", "(S3)-PÇ3", "(S4)-PÇ2"],
        &[
            "S.1. (25 puan)",
            "S.2. (25 puan)",
            "S.3. (25 puan)",
            "S.4. (25 puan)",
        ],
    );
    println!("{:?}", show(&exam));
    assert_eq!(exam.questions[0].outcomes, exam.questions[1].outcomes);
}

#[test]
fn rt_points_or_weights_in_the_label_do_not_become_outcomes() {
    let cases: [(&str, &[&str]); 4] = [
        ("(S1)-PÇ2 (20 puan)", &["PÇ2"]),
        ("(S1)-PÇ2 20p", &["PÇ2"]),
        ("(S1)-PÇ1(%60), PÇ2(%40)", &["PÇ1", "PÇ2"]),
        ("(S1)-PÇ2 [2. hafta]", &["PÇ2"]),
    ];
    let mut wrong = Vec::new();
    for (label, want) in cases {
        let exam = import(
            &[label, "(S2)-PÇ1", "(S3)-PÇ3", "(S4)-PÇ2"],
            &["S.1. (20 puan)"],
        );
        let got: Vec<String> = exam.questions[0]
            .outcomes
            .iter()
            .map(|o| o.as_str().to_owned())
            .collect();
        println!("{label:?} -> {got:?}  warnings {:?}", exam.warnings);
        if got != want {
            wrong.push((label, got));
        }
    }
    assert!(wrong.is_empty(), "{wrong:?}");
}

#[test]
fn rt_question_label_variants() {
    // Every one of these names question 1 → one PÇ.
    let mut wrong = Vec::new();
    for label in [
        "(S1)-PÇ2",
        "(Soru1)-PÇ2",
        "(Soru 1)-PÇ2",
        "(Q1)-PÇ2",
        "S1: PÇ2",
        "(S01)-PÇ2",
        "(S1a)-PÇ2",
    ] {
        let r = ImportedExam::from_docx(&build(
            "Soru-PÇ İlişkisi",
            &[label, "(S2)-PÇ1"],
            &body(&["S.1. (20 puan)", "S.2. (30 puan)"]),
        ));
        let got = r.as_ref().map(show).map_err(|e| e.to_string());
        println!("{label:?} -> {got:?}");
        let ok = matches!(&r, Ok(e) if e.questions.first().is_some_and(|q| q.id == qid("1")
            && q.outcomes == [LearningOutcomeId::new("PÇ2").unwrap()]
            && q.maximum_score.is_some()));
        if !ok {
            wrong.push((label, got));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[test]
fn rt_range_looking_outcome() {
    // `PÇ1-3`: by the agreed rule a hyphen lists (PÇ1 and PÇ3). Recorded for
    // comparison with the photo parser (see redteam_parsers).
    let exam = import(
        &["(S1)-PÇ1-3", "(S2)-PÇ1", "(S3)-PÇ3", "(S4)-PÇ2"],
        &["S.1. (20 puan)"],
    );
    println!("(S1)-PÇ1-3 -> {:?}", show(&exam)[0]);
    assert_eq!(show(&exam)[0].1, ["PÇ1", "PÇ3"]);
}

#[test]
fn rt_question_without_outcome_is_kept_and_flagged() {
    // `(S4)` printed without its PÇ: the question must stay in the exam (its
    // score is part of the total) and be reported as missing a PÇ.
    let exam = import(
        &["(S1)-PÇ2", "(S2)-PÇ1", "(S3)-PÇ3", "(S4)"],
        &[
            "S.1. (20 puan)",
            "S.2. (30 puan)",
            "S.3. (25 puan)",
            "S.4. (25 puan)",
        ],
    );
    println!("{:?}\nwarnings: {:?}", show(&exam), exam.warnings);
    let total: u64 = exam
        .questions
        .iter()
        .filter_map(|q| q.maximum_score)
        .map(|v| v.micro_points() / 1_000_000)
        .sum();
    println!("exam total = {total}");
    assert!(
        exam.questions.iter().any(|q| q.id == qid("4")),
        "S4 dropped from the exam (total {total} instead of 100); warnings say {:?}",
        exam.warnings
    );
}

#[test]
fn rt_duplicate_question_in_table() {
    let exam = import(
        &["(S1)-PÇ1", "(S1)-PÇ2", "(S3)-PÇ3", "(S4)-PÇ2"],
        &["S.1. (20 puan)", "S.3. (25 puan)", "S.4. (25 puan)"],
    );
    println!("{:?}\nwarnings {:?}", show(&exam), exam.warnings);
    let r = exam.to_exam("x", "x");
    println!("to_exam -> {:?}", r.as_ref().err());
    // Expected: reported at import time (a warning), not only as a domain
    // error when the reader is built.
    assert!(
        exam.questions.iter().filter(|q| q.id == qid("1")).count() <= 1
            || !exam.warnings.is_empty()
    );
}

#[test]
fn rt_twenty_five_questions_in_one_cell() {
    let labels: String = (1..=25)
        .map(|i| format!("(S{i})-PÇ{} ", i % 7 + 1))
        .collect();
    let paragraphs: Vec<String> = (1..=25).map(|i| format!("S.{i}. Soru (4 puan)")).collect();
    let refs: Vec<&str> = paragraphs.iter().map(String::as_str).collect();
    let exam = import(&[&labels], &refs);
    println!(
        "{} questions; columns {:?}",
        exam.questions.len(),
        exam.questions
            .iter()
            .map(|q| (q.score_column.left_twips, q.score_column.width_twips))
            .take(3)
            .collect::<Vec<_>>()
    );
    assert_eq!(exam.questions.len(), 25);
    assert!(exam.questions.iter().all(|q| q.maximum_score.is_some()));
    assert!(exam.to_exam("x", "x").is_ok());
}

// ------------------------------------------------------- question texts

#[test]
fn rt_instruction_paragraph_naming_a_question_steals_its_points() {
    let exam = import(
        &FOUR,
        &[
            "Sınav süresi 75 dakikadır.",
            "S1 ve S2 zorunludur; S3 ve S4'ten birini seçiniz (toplam 100 puan).",
            "S.1. Birinci soru (20 puan)",
            "S.2. İkinci soru (30 puan)",
            "S.3. Üçüncü soru (25 puan)",
            "S.4. Dördüncü soru (25 puan)",
        ],
    );
    println!("{:?}\nwarnings {:?}", show(&exam), exam.warnings);
    assert_eq!(maximum(&exam, "1").as_deref(), Some("20"));
}

#[test]
fn rt_closing_note_becomes_last_questions_maximum() {
    // The last question states no points; a closing line does.
    let exam = import(
        &FOUR,
        &[
            "S.1. Birinci soru (20 puan)",
            "S.2. İkinci soru (30 puan)",
            "S.3. Üçüncü soru (25 puan)",
            "S.4. Dördüncü soru: açıklayınız.",
            "Başarılar dilerim. Sınav 100 puan üzerinden değerlendirilecektir.",
        ],
    );
    println!("{:?}\nwarnings {:?}", show(&exam), exam.warnings);
    assert!(
        maximum(&exam, "4").is_none()
            || exam.warnings.iter().any(|w| matches!(
                w,
                ImportWarning::MissingMaximumScore(_) | ImportWarning::SummedSubQuestionPoints(_)
            )),
        "S4 maximum = {:?} with no warning",
        maximum(&exam, "4")
    );
}

#[test]
fn rt_penalty_note_overrides_question_points() {
    // The question's own points, then a note about partial credit.
    let exam = import(
        &FOUR,
        &[
            "S.1. Boşlukları doldurunuz. (20 puan) (Her yanlış cevap 2 puan götürür.)",
            "S.2. Hesaplayınız (30 puan)",
        ],
    );
    println!(
        "{:?}\nsource {:?}",
        show(&exam),
        exam.questions[0].maximum_source
    );
    assert_eq!(maximum(&exam, "1").as_deref(), Some("20"));
}

#[test]
fn rt_points_formats() {
    let cases = [
        ("(10 p)", None),
        ("(10,5 puan)", Some("10.5")),
        ("(3*10=30 puan)", Some("30")),
        ("(3 x 10 puan)", Some("30")),
        ("(max. 2 sayfa, 10 puan)", Some("10")),
        ("(10 puan, 2 şık)", Some("10")),
        ("(0 puan)", None),
        ("(1.000 puan)", None),
        ("(%20 puan)", Some("20")),
        ("(12,345 puan)", None),
        ("(5+5 puan)", Some("10")),
        ("(2×12,5 puan)", Some("25")),
        ("(99999999999999 puan)", None),
    ];
    let mut wrong = Vec::new();
    for (text, want) in cases {
        let got = exam_import::points(&format!("S.1. Soru {text}")).map(|(v, _)| v.to_string());
        println!("{text:>28} -> {got:?}");
        if got.as_deref() != want {
            wrong.push((text, got, want));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[test]
fn rt_zero_points_question_is_not_ready() {
    let exam = import(
        &FOUR,
        &[
            "S.1. (0 puan)",
            "S.2. (30 puan)",
            "S.3. (25 puan)",
            "S.4. (25 puan)",
        ],
    );
    println!("{:?}\nwarnings {:?}", show(&exam), exam.warnings);
    let to = exam.to_exam("x", "x");
    println!("to_exam -> {:?}", to.as_ref().err());
    // Expected: a zero maximum is reported at import (it is not "ready").
    assert!(
        exam.questions[0].maximum_score != Some(ScoreValue::ZERO) || !exam.warnings.is_empty(),
        "S1 maximum 0 accepted silently; to_exam then fails with {:?}",
        to.err()
    );
}

#[test]
fn rt_state_table_inside_a_question_breaks_numbering() {
    // An AI exam: question 2 has a table of states S1..S4 (cells are body
    // paragraphs too). Questions 3 and 4 state their points.
    let cell = |t: &str| format!("<w:tc>{}</w:tc>", paragraph(t));
    let state_table = format!(
        "<w:tbl><w:tblGrid><w:gridCol w:w=\"2000\"/><w:gridCol w:w=\"2000\"/></w:tblGrid>{}</w:tbl>",
        ["S3", "S4"].iter().map(|s| format!("<w:tr>{}{}</w:tr>", cell(s), cell("h=4"))).collect::<String>()
    );
    let body_xml = format!(
        "{}{}{}{}{}",
        paragraph("S.1. Birinci soru (20 puan)"),
        paragraph("S.2. Aşağıdaki durum uzayında A* ile arama yapınız. (30 puan)"),
        state_table,
        paragraph("S.3. Üçüncü soru (25 puan)"),
        paragraph("S.4. Dördüncü soru (25 puan)"),
    );
    let exam = ImportedExam::from_docx(&build("Soru-PÇ İlişkisi", &FOUR, &body_xml)).unwrap();
    println!("{:?}\nwarnings {:?}", show(&exam), exam.warnings);
    assert_eq!(maximum(&exam, "3").as_deref(), Some("25"));
    assert_eq!(maximum(&exam, "4").as_deref(), Some("25"));
}

#[test]
fn rt_text_box_in_question_paragraph_loses_the_question() {
    // A Word shape with a text label inside the question's paragraph
    // (drawing + VML fallback, as Word writes it).
    let textbox = |t: &str| format!("<w:txbxContent>{}</w:txbxContent>", paragraph(t));
    let q1 = format!(
        "<w:p><w:r><w:t xml:space=\"preserve\">S.1. Aşağıdaki ağaçta arama yapınız </w:t></w:r>\
         <w:r><mc:AlternateContent xmlns:mc=\"http://schemas.openxmlformats.org/markup-compatibility/2006\">\
         <mc:Choice Requires=\"wps\"><w:drawing><wps:txbx xmlns:wps=\"x\">{}</wps:txbx></w:drawing></mc:Choice>\
         <mc:Fallback><w:pict><v:textbox xmlns:v=\"y\">{}</v:textbox></w:pict></mc:Fallback></mc:AlternateContent></w:r>\
         <w:r><w:t xml:space=\"preserve\">(20 puan)</w:t></w:r></w:p>",
        textbox("A"),
        textbox("A")
    );
    let body_xml = format!("{q1}{}", paragraph("S.2. İkinci (30 puan)"));
    let exam = ImportedExam::from_docx(&build("Soru-PÇ İlişkisi", &FOUR, &body_xml)).unwrap();
    println!("{:?}\nwarnings {:?}", show(&exam), exam.warnings);
    assert_eq!(maximum(&exam, "1").as_deref(), Some("20"));
}

#[test]
fn rt_text_only_in_tracked_deletion_is_ignored() {
    // Word keeps deleted text of tracked changes in w:delText; an old score
    // kept as a deleted run must not count.
    let q1 = "<w:p><w:r><w:t xml:space=\"preserve\">S.1. Soru </w:t></w:r>\
              <w:del><w:r><w:delText>(30 puan)</w:delText></w:r></w:del>\
              <w:ins><w:r><w:t>(20 puan)</w:t></w:r></w:ins></w:p>";
    let exam = ImportedExam::from_docx(&build("Soru-PÇ İlişkisi", &FOUR, q1)).unwrap();
    println!("{:?}", show(&exam));
    assert_eq!(maximum(&exam, "1").as_deref(), Some("20"));
}

#[test]
fn rt_question_numbered_without_s_prefix() {
    let exam = import(
        &FOUR,
        &[
            "1. Birinci (20 puan)",
            "2) İkinci (30 puan)",
            "3- Üçüncü (25 puan)",
            "4. Dördüncü (25 puan)",
        ],
    );
    println!("{:?}\nwarnings {:?}", show(&exam), exam.warnings);
    assert!(exam.questions.iter().all(|q| q.maximum_score.is_some()));
}

// ------------------------------------------------------- metadata

#[test]
fn rt_course_code_without_hyphen() {
    let mut wrong = Vec::new();
    for (course, want) in [
        ("BİLM374-2022-YAPAY ZEKA", "BİLM374"),
        ("BİLM374 YAPAY ZEKA", "BİLM374"),
        ("BİLM374 - Yapay Zeka", "BİLM374"),
        ("BİLM-374-YAPAY ZEKA", "BİLM374"),
        ("Yapay Zeka (BİLM374)", "BİLM374"),
        ("BİLM374–2022–YAPAY ZEKA", "BİLM374"),
    ] {
        let mut files = entries(&std::fs::read(SAMPLE).unwrap());
        for (name, data) in files.iter_mut() {
            if name == "word/header2.xml" {
                let xml = String::from_utf8(data.clone()).unwrap();
                let at = xml.find("YAPAY ZEKA").unwrap();
                let p_start = xml[..at].rfind("<w:p ").unwrap();
                let end = xml[at..].find("</w:p>").unwrap() + at + 6;
                *data =
                    format!("{}{}{}", &xml[..p_start], paragraph(course), &xml[end..]).into_bytes();
            }
        }
        let exam = ImportedExam::from_docx(&pack(&files)).unwrap();
        println!(
            "{course:?} -> code {:?} name {:?}",
            exam.metadata.course_code, exam.metadata.course_name
        );
        if exam.metadata.course_code.as_deref() != Some(want) {
            wrong.push((course, exam.metadata.course_code));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[test]
fn rt_title_variants_give_kind_year_term() {
    let mut wrong = Vec::new();
    for title in [
        "2025 - 2026 EĞİTİM-ÖĞRETİM YILI BAHAR DÖNEMİ FİNAL SINAV KÂĞIDI",
        "2025 - 2026 EĞİTİM – ÖĞRETİM YILI BAHAR DÖNEMİ FİNAL SINAV KÂĞIDI",
        "2025 - 2026 EĞİTİM ÖĞRETİM YILI BAHAR DÖNEMİ FİNAL SINAV KÂĞIDI",
        "2025-2026 EĞİTİM-ÖĞRETİM YILI, BAHAR DÖNEMİ FİNAL SINAV KÂĞIDI",
    ] {
        let mut files = entries(&std::fs::read(SAMPLE).unwrap());
        for (name, data) in files.iter_mut() {
            if name == "word/header2.xml" {
                let xml = String::from_utf8(data.clone()).unwrap();
                let at = xml.find("2025 - 2026").unwrap();
                let end = xml[at..].find("</w:p>").unwrap() + at;
                // Replace the title paragraph's runs by one run.
                let p_start = xml[..at].rfind("<w:p ").unwrap();
                let new = format!("{}{}{}", &xml[..p_start], paragraph(title), &xml[end + 6..]);
                *data = new.into_bytes();
            }
        }
        let exam = ImportedExam::from_docx(&pack(&files)).unwrap();
        let m = &exam.metadata;
        println!(
            "{title:?} -> {:?} {:?} {:?}",
            m.exam_kind, m.academic_year, m.term
        );
        if m.exam_kind.as_deref() != Some("Final") || m.term.as_deref() != Some("Bahar") {
            wrong.push(title);
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[test]
fn rt_question_without_outcome_and_without_text_vanishes_silently() {
    // `(S4)` printed without its PÇ and S4's text has no `S.4.` heading
    // (e.g. numbered `4.`): S4 disappears with no warning at all.
    let exam = import(
        &["(S1)-PÇ2", "(S2)-PÇ1", "(S3)-PÇ3", "(S4)"],
        &[
            "S.1. (20 puan)",
            "S.2. (30 puan)",
            "S.3. (25 puan)",
            "4. Dördüncü soru (25 puan)",
        ],
    );
    println!("{:?}\nwarnings: {:?}", show(&exam), exam.warnings);
    assert!(exam.questions.iter().any(|q| q.id == qid("4")) || !exam.warnings.is_empty());
}

#[test]
fn rt_soru_label_warnings() {
    let exam = import(
        &["(Soru1)-PÇ2", "(S2)-PÇ1"],
        &["S.1. (20 puan)", "S.2. (30 puan)"],
    );
    println!("{:?}\nwarnings: {:?}", show(&exam), exam.warnings);
}

//! RED TEAM: the app API's grading results and Excel export. Each test
//! asserts the expected behaviour; a failing test is a reproduced finding.
//! `cargo test --release -p rust_lib_sinav_okuyucu redteam_export -- --nocapture --test-threads=1`

use crate::api::definition::ExamDefinition;
use crate::api::reader::{
    ExamReader, FieldValue, MaximumScore, OutcomeResult, ReportSheet, RosterStudent,
};
use exam_import::ImportedExam;
use std::io::{Cursor, Read};

fn repo(path: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(path)
}
fn read(path: &str) -> Vec<u8> {
    std::fs::read(repo(path)).unwrap()
}

fn definition() -> ExamDefinition {
    let imported =
        ImportedExam::from_docx(&read("tools/synthetic/templates/inonu-final-a.docx")).unwrap();
    ExamDefinition::from_imported(&imported)
}

fn reader(definition: ExamDefinition, maxima: &[(&str, &str)]) -> ExamReader {
    ExamReader::from_definition(
        String::from_utf8(read("tools/synthetic/templates/inonu-final-a.json")).unwrap(),
        read("tools/synthetic/templates/inonu-final-a.png"),
        read("models/digit-crnn-v4.onnx"),
        read("models/digit-crnn-v5b.onnx"),
        Vec::new(),
        String::new(),
        definition,
        maxima
            .iter()
            .map(|(q, v)| MaximumScore {
                question: (*q).into(),
                value: (*v).into(),
            })
            .collect(),
        vec![RosterStudent {
            number: "10000000001".into(),
            name: "Deneme Öğrenci".into(),
        }],
    )
    .unwrap()
}

fn full_reader() -> ExamReader {
    reader(definition(), &[("S3", "25"), ("S4", "25")])
}

fn values(pairs: &[(&str, &str)]) -> Vec<FieldValue> {
    pairs
        .iter()
        .map(|(f, v)| FieldValue {
            field: (*f).into(),
            value: Some((*v).into()),
            region: vec![0.1, 0.1, 0.1, 0.1],
        })
        .collect()
}

fn outcome(id: &str, earned: &str, possible: &str) -> OutcomeResult {
    let (e, p): (f64, f64) = (earned.parse().unwrap(), possible.parse().unwrap());
    OutcomeResult {
        id: id.into(),
        earned: earned.into(),
        possible: possible.into(),
        percent: 100.0 * e / p,
        complete: true,
        maximum_known: true,
    }
}

fn sheet(number: &str, name: &str) -> ReportSheet {
    ReportSheet {
        student_number: Some(number.into()),
        student_name: Some(name.into()),
        values: values(&[
            ("Numara", number),
            ("S1", "13"),
            ("S2", "23"),
            ("S3", "23"),
            ("S4", "11"),
            ("Not", "70"),
        ]),
        outcomes: vec![
            outcome("PÇ1", "23", "30"),
            outcome("PÇ2", "24", "45"),
            outcome("PÇ3", "23", "25"),
        ],
        confirmed: true,
    }
}

/// Every XML part of the workbook, by name.
fn parts(xlsx: &[u8]) -> Vec<(String, String)> {
    let mut archive = zip::ZipArchive::new(Cursor::new(xlsx)).unwrap();
    (0..archive.len())
        .map(|i| {
            let mut f = archive.by_index(i).unwrap();
            let name = f.name().unwrap().to_string();
            let mut text = String::new();
            f.read_to_string(&mut text).unwrap();
            (name, text)
        })
        .collect()
}

fn part<'a>(parts: &'a [(String, String)], name: &str) -> &'a str {
    &parts.iter().find(|(n, _)| n == name).unwrap().1
}

fn save(name: &str, bytes: &[u8]) {
    let dir = repo("data/work/redteam/import");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join(name), bytes).unwrap();
}

#[test]
fn rt_formula_injection_is_stored_as_text() {
    let r = full_reader();
    let names = [
        "=HYPERLINK(\"http://example.invalid\",\"tıkla\")",
        "+1+1",
        "-1+1",
        "@SUM(1)",
        "=cmd|' /C calc'!A0",
    ];
    let sheets: Vec<ReportSheet> = names
        .iter()
        .enumerate()
        .map(|(i, n)| sheet(&format!("=1+{i}"), n))
        .collect();
    let xlsx = r.export_excel(sheets).unwrap();
    save("formula.xlsx", &xlsx);
    let p = parts(&xlsx);
    let formulas: Vec<&str> = p
        .iter()
        .filter(|(n, x)| n.starts_with("xl/worksheets/") && x.contains("<f>"))
        .map(|(n, _)| n.as_str())
        .collect();
    let shared = part(&p, "xl/sharedStrings.xml");
    println!(
        "sheets with <f>: {formulas:?}; HYPERLINK as shared string: {}",
        shared.contains("=HYPERLINK")
    );
    assert!(formulas.is_empty());
}

#[test]
fn rt_excel_escape_sequences_and_control_chars_in_names() {
    let r = full_reader();
    let xlsx = r
        .export_excel(vec![
            sheet("10000000001", "Ayşe _x0041_ Yılmaz"),
            sheet("10000000002", "Bell\u{7}Char"),
            sheet("10000000003", "İĞÜŞÖÇ ığüşöç"),
        ])
        .unwrap();
    save("escapes.xlsx", &xlsx);
    let p = parts(&xlsx);
    let shared = part(&p, "xl/sharedStrings.xml");
    let raw_control = shared
        .chars()
        .any(|c| (c as u32) < 0x20 && !matches!(c, '\t' | '\n' | '\r'));
    println!(
        "literal _x0041_ escaped as _x005F_x0041_: {}; raw control chars in XML: {raw_control}",
        shared.contains("_x005F_x0041_")
    );
    let i = shared.find("Ayşe").unwrap();
    println!("shared strings around the name: {:?}", &shared[i..i + 40]);
    assert!(!raw_control);
    assert!(
        shared.contains("_x005F_x0041_"),
        "Excel shows 'Ayşe A Yılmaz'"
    );
}

#[test]
fn rt_very_long_name_does_not_break_the_whole_export() {
    let r = full_reader();
    let long = "Ğ".repeat(40_000);
    let result = r.export_excel(vec![
        sheet("10000000001", "Normal Öğrenci"),
        sheet("10000000002", &long),
    ]);
    println!(
        "40 000-char name -> {:?}",
        result.as_ref().map(Vec::len).map_err(|e| e.to_string())
    );
    assert!(result.is_ok(), "one long name loses the whole class report");
}

#[test]
fn rt_duplicate_student_is_not_counted_twice_in_the_class_result() {
    let r = full_reader();
    // The same paper scanned twice (live scanning saves a doubtful repeat).
    let xlsx = r
        .export_excel(vec![
            sheet("10000000001", "Deneme Öğrenci"),
            sheet("10000000001", "Deneme Öğrenci"),
            {
                let mut s = sheet("10000000002", "Başka Öğrenci");
                s.values = values(&[
                    ("S1", "20"),
                    ("S2", "30"),
                    ("S3", "25"),
                    ("S4", "25"),
                    ("Not", "100"),
                ]);
                s.outcomes = vec![
                    outcome("PÇ1", "30", "30"),
                    outcome("PÇ2", "45", "45"),
                    outcome("PÇ3", "25", "25"),
                ];
                s
            },
        ])
        .unwrap();
    save("duplicate.xlsx", &xlsx);
    let p = parts(&xlsx);
    let pc = part(&p, "xl/worksheets/sheet2.xml");
    // Row 2 = PÇ1: earned, possible, success, count.
    let row2 = &pc[pc.find("<row r=\"2\"").unwrap()..pc.find("<row r=\"3\"").unwrap()];
    println!("PÇ Analizi row PÇ1: {row2}");
    // Two distinct students: PÇ1 = (23+30)/(30+30) = 88.3%; with the repeat
    // counted: (23+23+30)/90 = 84.4% over 3 'sheets'.
    assert!(
        row2.contains("<v>2</v>"),
        "the repeated sheet is counted as a third student"
    );
}

#[test]
fn rt_questions_without_maximum_vanish_from_the_grades() {
    // Exam recognised from the sheet: S3, S4 maximums not entered yet.
    let r = reader(definition(), &[]);
    let confirmed = r
        .confirm_sheet(
            "s".into(),
            values(&[
                ("Numara", "10000000001"),
                ("S1", "13"),
                ("S2", "23"),
                ("S3", "23"),
                ("S4", "11"),
                ("Not", "70"),
            ]),
        )
        .unwrap();
    let xlsx = r
        .export_excel(vec![ReportSheet {
            student_number: confirmed.student_number.clone(),
            student_name: confirmed.student_name.clone(),
            values: values(&[
                ("S1", "13"),
                ("S2", "23"),
                ("S3", "23"),
                ("S4", "11"),
                ("Not", "70"),
            ]),
            outcomes: confirmed.outcomes,
            confirmed: true,
        }])
        .unwrap();
    save("missing_maximum.xlsx", &xlsx);
    let p = parts(&xlsx);
    let shared = part(&p, "xl/sharedStrings.xml");
    let grades = part(&p, "xl/worksheets/sheet1.xml");
    let row2 = &grades[grades.find("<row r=\"2\"").unwrap()..];
    println!(
        "has 'S3 (' header: {}; has 'Toplam (50)': {}",
        shared.contains("S3 ("),
        shared.contains("Toplam (50)")
    );
    println!("Notlar row 2: {}", &row2[..row2.len().min(600)]);
    assert!(
        shared.contains("S3"),
        "S3/S4 scores missing from the grade sheet; Toplam = S1+S2 only"
    );
}

#[test]
fn rt_score_above_a_later_entered_maximum_is_exported_as_confirmed() {
    // 1) Exam from the sheet, maximums unknown (stand-in 100): S3 = 30 is accepted.
    let before = reader(definition(), &[]);
    let read = values(&[
        ("Numara", "10000000001"),
        ("S1", "13"),
        ("S2", "23"),
        ("S3", "30"),
        ("S4", "11"),
        ("Not", "77"),
    ]);
    let first = before.confirm_sheet("s".into(), read).unwrap();
    println!(
        "before: issues {:?}",
        first.issues.iter().map(|i| &i.reason).collect::<Vec<_>>()
    );
    // 2) The instructor enters S3 = S4 = 25 (updateDetectedExam re-runs
    //    confirm_sheet but keeps only `outcomes`, not issues/requiresReview).
    let after = reader(definition(), &[("S3", "25"), ("S4", "25")]);
    let redone = after
        .confirm_sheet(
            "s".into(),
            first
                .cells
                .iter()
                .map(|c| FieldValue {
                    field: c.field.clone(),
                    value: c.value.clone(),
                    region: c.region.clone(),
                })
                .collect(),
        )
        .unwrap();
    println!(
        "after:  issues {:?}",
        redone
            .issues
            .iter()
            .map(|i| (&i.reason, &i.field))
            .collect::<Vec<_>>()
    );
    // 3) Export the stored record as Dart builds it: old values, new outcomes.
    let xlsx = after
        .export_excel(vec![ReportSheet {
            student_number: first.student_number.clone(),
            student_name: first.student_name.clone(),
            values: first
                .cells
                .iter()
                .map(|c| FieldValue {
                    field: c.field.clone(),
                    value: c.value.clone(),
                    region: c.region.clone(),
                })
                .collect(),
            outcomes: redone.outcomes,
            confirmed: true,
        }])
        .unwrap();
    save("over_maximum.xlsx", &xlsx);
    let p = parts(&xlsx);
    let grades = part(&p, "xl/worksheets/sheet1.xml");
    let row2 = &grades[grades.find("<row r=\"2\"").unwrap()..];
    println!("Notlar row 2: {}", &row2[..row2.len().min(700)]);
    // S3 column (E) holds 30 under the header 'S3 (25)' and Toplam (G) 77.
    assert!(
        !row2.contains("<c r=\"E2\" s=\"2\"><v>30</v>"),
        "30 / 25 exported as a confirmed grade"
    );
}

#[test]
fn rt_unparseable_confirmed_value() {
    // The instructor types 12.345 (three decimals) and confirms over the warning.
    let r = full_reader();
    let res = r
        .confirm_sheet(
            "s".into(),
            values(&[
                ("Numara", "10000000001"),
                ("S1", "12.345"),
                ("S2", "23"),
                ("S3", "23"),
                ("S4", "11"),
                ("Not", "69.345"),
            ]),
        )
        .unwrap();
    println!(
        "issues: {:?}",
        res.issues
            .iter()
            .map(|i| (&i.reason, &i.field, &i.detail))
            .collect::<Vec<_>>()
    );
    println!(
        "S1 cell value: {:?}",
        res.cells.iter().find(|c| c.field == "S1").map(|c| &c.value)
    );
    assert!(!res.issues.is_empty());
}

#[test]
fn rt_float_sum_in_total_column() {
    let r = full_reader();
    let mut s = sheet("10000000001", "Deneme Öğrenci");
    s.values = values(&[
        ("S1", "10.1"),
        ("S2", "20.2"),
        ("S3", "0.3"),
        ("S4", "0.1"),
        ("Not", "30.7"),
    ]);
    let xlsx = r.export_excel(vec![s]).unwrap();
    let p = parts(&xlsx);
    let grades = part(&p, "xl/worksheets/sheet1.xml");
    let i = grades.find("<c r=\"G2\"").unwrap();
    println!("Toplam cell: {}", &grades[i..i + 60]);
    assert!(grades[i..i + 60].contains("<v>30.7</v>"));
}

#[test]
fn rt_repeated_outcome_from_the_photo_blocks_the_exam() {
    // detect::parse_mapping("(S4)PC2-PC2") gives [2, 2]; the definition then
    // carries PÇ2 twice.
    let mut d = definition();
    d.questions[3].outcomes = vec!["PÇ2".into(), "PÇ2".into()];
    let r = ExamReader::from_definition(
        String::from_utf8(read("tools/synthetic/templates/inonu-final-a.json")).unwrap(),
        read("tools/synthetic/templates/inonu-final-a.png"),
        read("models/digit-crnn-v4.onnx"),
        read("models/digit-crnn-v5b.onnx"),
        Vec::new(),
        String::new(),
        d,
        Vec::new(),
        Vec::new(),
    );
    println!("PÇ2 twice -> {:?}", r.as_ref().err().map(|e| e.to_string()));
    assert!(r.is_ok());
}

#[test]
fn rt_decimal_maximums_in_headers_and_outcome_order() {
    let mut d = definition();
    d.questions[3].outcomes = vec!["PÇ10".into()];
    let r = reader(d, &[("S3", "12.1"), ("S4", "0.2")]);
    let mut s = sheet("10000000001", "Deneme Öğrenci");
    s.values = values(&[
        ("S1", "10"),
        ("S2", "10"),
        ("S3", "10"),
        ("S4", "0.1"),
        ("Not", "30.1"),
    ]);
    let xlsx = r.export_excel(vec![s]).unwrap();
    let p = parts(&xlsx);
    let shared = part(&p, "xl/sharedStrings.xml");
    let toplam = &shared[shared.find("Toplam (").unwrap()..];
    let toplam = &toplam[..toplam.find(')').unwrap() + 1];
    let pcs: Vec<&str> = shared
        .match_indices(" başarı")
        .map(|(i, _)| &shared[shared[..i].rfind('>').unwrap() + 1..i])
        .collect();
    println!("total header: {toplam:?}; PÇ column order: {pcs:?}");
    assert_eq!(toplam, "Toplam (62.3)");
}

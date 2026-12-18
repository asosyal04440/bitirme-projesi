//! RED TEAM: the photo-side text parsers. Each test asserts the expected
//! behaviour; a failing test is a reproduced finding.
//! `cargo test --release -p exam-infrastructure --test redteam_parsers -- --nocapture`

use exam_infrastructure::detect::{
    parse_course, parse_group, parse_mapping, parse_title, same_course,
};

fn labels(text: &str) -> Vec<(Vec<u32>, Vec<u32>)> {
    parse_mapping(text)
        .into_iter()
        .map(|l| (l.questions, l.outcomes))
        .collect()
}

#[test]
fn rt_hyphen_list_agrees_with_the_word_import() {
    // The Word import reads `(S1)-PÇ1-3` as PÇ1 and PÇ3 (hyphen = list); the
    // photo parser must read the same printed label the same way.
    let got = labels("(S1)-PÇ1-3");
    println!("photo: (S1)-PÇ1-3 -> {got:?}   (Word import: [PÇ1, PÇ3])");
    assert_eq!(got, [(vec![1], vec![1, 3])]);
}

#[test]
fn rt_lost_bracket_between_two_labels() {
    // Two labels in one cell, OCR drops the bracket before the second `S`
    // (the brackets are known to get lost: see `(S4-PC4`).
    for text in ["(S1)-PC2 S2)-PC1", "(S1)-PÇ2S2-PÇ1"] {
        let got = labels(text);
        println!("{text:?} -> {got:?}");
        assert_eq!(got, [(vec![1], vec![2]), (vec![2], vec![1])], "{text}");
    }
}

#[test]
fn rt_repeated_outcome_is_kept_once() {
    // A wrapped label read twice, or `PÇ2-PÇ2`: the same PÇ twice gives a
    // duplicate allocation and the exam cannot be built.
    let got = labels("(S4)PC2-PC2");
    println!("(S4)PC2-PC2 -> {got:?}");
    assert_eq!(got, [(vec![4], vec![2])]);
}

#[test]
fn rt_misc_labels() {
    for (text, want) in [
        ("(S1)-PÇ2 (20 puan)", vec![(vec![1], vec![2])]),
        ("(S1)-PÇ1(%60),PÇ2(%40)", vec![(vec![1], vec![1, 2])]),
        ("(S1)-PÇ", vec![(vec![1], vec![])]),
        ("(S1)-PÇ99999999999", vec![(vec![1], vec![])]),
        ("(S1)-PÇ0", vec![(vec![1], vec![0])]),
        ("(S1)-P Ç 2", vec![(vec![1], vec![2])]),
        ("S1-S2 PÇ3", vec![(vec![1, 2], vec![3])]),
    ] {
        let got = labels(text);
        println!("{text:?} -> {got:?}");
        assert_eq!(got, want, "{text}");
    }
}

#[test]
fn rt_different_courses_are_not_the_same_course() {
    // Plausible codes of different departments, same number, letters one apart.
    let mut wrong = Vec::new();
    for (a, b) in [
        ("MAT101", "MAK101"),
        ("BİLM311", "BİL311"),
        ("FİZ101", "FİZ102"),
        ("EEM201", "ELM201"),
        ("KİM101", "KİM101"),
    ] {
        let got = same_course(a, b);
        println!("same_course({a}, {b}) = {got:?}");
        if a != b && got == Some(true) {
            wrong.push((a, b, got));
        }
    }
    assert!(wrong.is_empty(), "accepted as the same course: {wrong:?}");
}

#[test]
fn rt_course_code_letters_survive_lowercase_reading() {
    // The reader gives mixed case (`BfLM311-2019-Mobil Cialarin`); a lower-
    // case `l` or `f` that is really L or F becomes İ.
    let mut wrong = Vec::new();
    for (text, want) in [
        ("BiLM374-2022-YAPAY ZEKA", "BİLM374"),
        ("BİlM374-2022-YAPAY ZEKA", "BİLM374"),
        ("Fiz101-FİZİK I", "FİZ101"),
        ("ELM201-Devreler", "ELM201"),
        ("Elm201-Devreler", "ELM201"),
        ("MAT 101 - ANALİZ", "MAT101"),
    ] {
        let (code, name) = parse_course(text);
        println!("{text:?} -> {code:?} {name:?}");
        if code.as_deref() != Some(want) {
            wrong.push((text, code));
        }
    }
    assert!(wrong.is_empty(), "{wrong:?}");
}

#[test]
fn rt_titles() {
    let mut wrong = Vec::new();
    for (text, kind, term) in [
        (
            "2025-2026 EĞİTİM-ÖĞRETİM YILI GÜZ DÖNEMİ VİZE SINAV KÂĞIDI",
            Some("Vize"),
            Some("Güz"),
        ),
        (
            "2025-2026 EĞİTİM-ÖĞRETİM YILI GÜZ DÖNEMİ ARA SINAV KÂĞIDI",
            Some("Vize"),
            Some("Güz"),
        ),
        (
            "2025-2026 EĞİTİM-ÖĞRETİM YILI BAHAR DÖNEMİ FİNAL SINAV KÂĞIDI",
            Some("Final"),
            Some("Bahar"),
        ),
        (
            "2025-2026 EĞİTİM-ÖĞRETİM YILI BAHAR DÖNEMİ YARIYIL SONU SINAV KÂĞIDI",
            Some("Final"),
            Some("Bahar"),
        ),
        (
            "2025-2026 EĞİTİM-ÖĞRETİM YILI BAHAR DÖNEMİ BÜTÜNLEME SINAV KÂĞIDI",
            Some("Bütünleme"),
            Some("Bahar"),
        ),
        (
            "2025-2026 EĞİTİM-ÖĞRETİM YILI YAZ OKULU FİNAL SINAV KÂĞIDI",
            Some("Final"),
            Some("Yaz"),
        ),
        (
            "2025-2026 EĞİTİM-ÖĞRETİM YILI VİZE YAZILI SINAV KÂĞIDI",
            Some("Vize"),
            None,
        ),
        (
            "2025-2026 EĞİTİM-ÖĞRETİM YILI GÜZ DÖNEMİ FİNAL MAZERET SINAV KÂĞIDI",
            Some("Mazeret"),
            Some("Güz"),
        ),
        (
            "2025-2026 EĞİTİM-ÖĞRETİM YILI GÜZ DÖNEMİ 2. VİZE SINAV KÂĞIDI",
            Some("Vize"),
            Some("Güz"),
        ),
    ] {
        let t = parse_title(text);
        println!(
            "{text:?} -> kind {:?} term {:?} year {:?}",
            t.kind, t.term, t.year
        );
        if t.kind.as_deref() != kind || t.term.as_deref() != term {
            wrong.push((text, t.kind, t.term));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[test]
fn rt_groups() {
    let mut wrong = Vec::new();
    for (text, want) in [
        ("-SINAV SORULARI -- GRUP A-", Some("A")),
        ("-SINAV SORULARI -- GRUP 2-", Some("2")),
        ("-SINAV SORULARI -- GRUP 1 SORULARI-", Some("1")),
        ("-SINAV SORULARI -- GRUP: B-", Some("B")),
        ("-SINAV SORULARI-", None),
        ("GRUPLAR KARIŞIK", None),
    ] {
        let got = parse_group(text);
        println!("{text:?} -> {got:?}");
        if got.as_deref() != want {
            wrong.push((text, got));
        }
    }
    assert!(wrong.is_empty(), "{wrong:?}");
}

#[test]
fn rt_parsers_do_not_panic_on_junk() {
    let junk = [
        "",
        " ",
        "(",
        ")",
        "S",
        "PÇ",
        "PC",
        "(S",
        "S(",
        "Ç",
        "İ",
        "ı",
        "\u{0}",
        "\u{FEFF}",
        "S99999999999999999999",
        "PÇ99999999999999999999",
        "(9999999999999)",
        "ﬁnal",
        "ǅ",
        "S\u{0301}1",
        "𝐒𝟏-𝐏𝐂𝟐",
        "２０２５-２０２６",
        "20252026-",
        "2025-",
        &"(S1)-PÇ2 ".repeat(10_000),
    ];
    for text in junk {
        let _ = parse_mapping(text);
        let _ = parse_course(text);
        let _ = parse_title(text);
        let _ = parse_group(text);
        let _ = same_course(text, text);
        let _ = same_course("BİLM374", text);
    }
}

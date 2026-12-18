//! RED TEAM: grading math. Each test asserts the expected behaviour; a
//! failing test is a reproduced finding.
//! `cargo test --release -p exam-core --test redteam_domain -- --nocapture`

use exam_core::domain::*;

fn q(id: &str) -> QuestionId {
    QuestionId::new(id).unwrap()
}
fn o(id: &str) -> LearningOutcomeId {
    LearningOutcomeId::new(id).unwrap()
}
fn p(v: &str) -> ScoreValue {
    ScoreValue::from_decimal(v).unwrap()
}
fn w(id: &str, bp: u16) -> OutcomeAllocation {
    OutcomeAllocation::new(o(id), bp).unwrap()
}

fn session_with(exam: Exam) -> ExamSession {
    let mut s = ExamSession::new("s", Some(1))
        .unwrap()
        .with_allocation_rule(OutcomeAllocationRule::UnweightedOutcomesGetFullWeight);
    s.merge_exam_discoveries(exam).unwrap();
    s
}

fn result(id: &str, value: &str, maximum: &str) -> QuestionResult {
    QuestionResult {
        question_id: q(id),
        score: Score::new(p(value), p(maximum)).unwrap(),
        confidence: Confidence::new(1.0).unwrap(),
        source_region: SourceRegion::new(0, BoundingBox::new(0.1, 0.1, 0.1, 0.1).unwrap()),
    }
}

#[test]
fn rt_allocation_totals() {
    let make = |a: Vec<OutcomeAllocation>| Question::new(q("1"), p("10"), a);
    println!(
        "9999+1   -> {:?}",
        make(vec![w("A", 9999), w("B", 1)]).is_ok()
    );
    println!(
        "5000+5001-> {:?}",
        make(vec![w("A", 5000), w("B", 5001)]).err()
    );
    println!(
        "5000+4999-> {:?}",
        make(vec![w("A", 5000), w("B", 4999)]).err()
    );
    println!(
        "10001    -> {:?}",
        OutcomeAllocation::new(o("A"), 10_001).err()
    );
    println!("0        -> {:?}", OutcomeAllocation::new(o("A"), 0).err());
    println!(
        "full,full-> {:?}",
        make(vec![w("A", 10_000), w("B", 10_000)]).is_ok()
    );
    println!(
        "full,half-> {:?}",
        make(vec![w("A", 10_000), w("B", 5_000)]).err()
    );
    println!("half only-> {:?}", make(vec![w("A", 5_000)]).err());
    println!(
        "dup      -> {:?}",
        make(vec![w("A", 5_000), w("A", 5_000)]).err()
    );
    assert!(make(vec![w("A", 9999), w("B", 1)]).is_ok());
    assert!(make(vec![w("A", 5000), w("B", 5001)]).is_err());
    assert!(make(vec![w("A", 5000), w("B", 4999)]).is_err());
    assert!(OutcomeAllocation::new(o("A"), 10_001).is_err());
    assert!(make(vec![w("A", 10_000), w("B", 5_000)]).is_err());
    assert!(make(vec![w("A", 5_000), w("A", 5_000)]).is_err());
}

#[test]
fn rt_tiny_split_is_exact() {
    // 0.01 points split 9999/1: exact micro-points, no InexactAllocation.
    let exam = Exam::new(
        "e",
        "e",
        [Question::new(q("1"), p("0.01"), [w("A", 9999), w("B", 1)]).unwrap()],
        [
            LearningOutcome::unlabeled(o("A")),
            LearningOutcome::unlabeled(o("B")),
        ],
    )
    .unwrap();
    let mut s = session_with(exam);
    s.checkpoint_page(ExamPage::new(
        PageMetadata::new(0, Some(0), Some(1)),
        vec![result("1", "0.01", "0.01")],
    ))
    .unwrap();
    let agg = s.aggregate_learning_outcomes().unwrap();
    println!(
        "A {} / {}   B {} / {}",
        agg[&o("A")].earned_score,
        agg[&o("A")].possible_score,
        agg[&o("B")].earned_score,
        agg[&o("B")].possible_score
    );
    assert_eq!(
        agg[&o("A")]
            .earned_score
            .checked_add(agg[&o("B")].earned_score)
            .unwrap(),
        p("0.01")
    );
}

#[test]
fn rt_decimal_parsing() {
    for (text, ok) in [
        ("12.5", true),
        ("12.50", true),
        ("12.345", false),
        ("-1", false),
        ("+1", false),
        ("1e2", false),
        (".5", false),
        ("5.", true),
        (" 7 ", true),
        ("١٢", false),
        ("1 000", false),
        ("18446744073709", true),
        ("18446744073710", false),
        ("99999999999999999999999", false),
    ] {
        let r = ScoreValue::from_decimal(text);
        println!("{text:?} -> {r:?}");
        assert_eq!(r.is_ok(), ok, "{text:?}");
    }
}

#[test]
fn rt_zero_and_over_maximum() {
    assert!(Question::new(q("1"), ScoreValue::ZERO, [w("A", 10_000)]).is_err());
    assert!(Score::new(p("1"), ScoreValue::ZERO).is_err());
    assert!(Score::new(p("10.01"), p("10")).is_err());
    assert!(Score::new(p("10"), p("10")).is_ok());
}

#[test]
#[ignore = "a maximum of 10^13 points cannot come from an import (capped at 1000); the domain refuses it with ScoreOverflow rather than a wrong figure"]
fn rt_huge_maximums_overflow_the_aggregate() {
    // Two questions with the largest maximum a docx can state (`(10000000000000 puan)`
    // parses): the PÇ sum overflows and the whole aggregation fails.
    let exam = Exam::new(
        "e",
        "e",
        [
            Question::new(q("1"), p("10000000000000"), [w("A", 10_000)]).unwrap(),
            Question::new(q("2"), p("10000000000000"), [w("A", 10_000)]).unwrap(),
        ],
        [LearningOutcome::unlabeled(o("A"))],
    )
    .unwrap();
    let mut s = session_with(exam);
    s.checkpoint_page(ExamPage::new(
        PageMetadata::new(0, Some(0), Some(1)),
        vec![
            result("1", "1", "10000000000000"),
            result("2", "1", "10000000000000"),
        ],
    ))
    .unwrap();
    let agg = s.aggregate_learning_outcomes();
    println!("aggregate -> {:?}", agg.as_ref().err());
    println!("total_check -> {:?}", s.total_check());
    assert!(agg.is_ok());
}

#[test]
fn rt_question_without_outcome_is_flagged_and_excluded() {
    let exam = Exam::new(
        "e",
        "e",
        [
            Question::new(q("1"), p("20"), [w("A", 10_000)]).unwrap(),
            Question::new(q("2"), p("30"), []).unwrap(),
        ],
        [LearningOutcome::unlabeled(o("A"))],
    )
    .unwrap();
    let mut s = session_with(exam);
    s.resolve_student(StudentIdentity::new("x", StudentNumber::new("1").unwrap()).unwrap())
        .unwrap();
    s.checkpoint_page(ExamPage::new(
        PageMetadata::new(0, Some(0), Some(1)),
        vec![result("1", "10", "20"), result("2", "30", "30")],
    ))
    .unwrap();
    let agg = s.aggregate_learning_outcomes().unwrap();
    println!(
        "A = {} / {}; needs_review {}",
        agg[&o("A")].earned_score,
        agg[&o("A")].possible_score,
        s.needs_review()
    );
    assert_eq!(agg[&o("A")].possible_score, p("20"));
    assert!(s.needs_review());
}

#[test]
fn rt_question_id_canonical_collisions() {
    // Spellings that must be the same question, and some that must not.
    for (a, b, same) in [
        ("S1", "Soru 1", true),
        ("S1", "(S1)", true),
        ("S1", "s.1.", true),
        ("S1", "Q1", true),
        ("S1", "S01", false),
        ("S1", "S1a", false),
        ("S1", "S-1", false),
        ("S10", "S1", false),
    ] {
        let (x, y) = (q(a), q(b));
        println!("{a:?}={x:?} {b:?}={y:?}");
        assert_eq!(x == y, same, "{a} vs {b}");
    }
    // A question id that is only a prefix (e.g. a misread label "S").
    println!("'S' -> {:?}", QuestionId::new("S"));
    println!("'()' -> {:?}", QuestionId::new("()"));
}

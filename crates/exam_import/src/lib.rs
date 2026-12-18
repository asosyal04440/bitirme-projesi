//! Importing an exam definition from the instructor's Word file, following
//! the İnönü Mühendislik exam sheet conventions:
//!
//! - the header holds the term, exam type, course and the
//!   `Soru-PÇ İlişkisi` table: `(S1)-PÇ2 (S2)-PÇ1 ...` above the `Puan:` and
//!   `Not:` rows;
//! - each question text starts with `S.1.` / `S1` / `Soru 1` and states its
//!   points, e.g. `(20puan)` or `(3*10=30 puan)`.
//!
//! Nothing is guessed: a question whose points cannot be found is reported in
//! `warnings` and must be completed with `with_maximum_score` before
//! `to_exam`. Column widths of the score table are kept so the sheet reader
//! can place the handwritten score cells of any number of questions.

pub mod docx;

pub use docx::{read_docx, Document, ImportError};

use docx::{Part, Table};
use exam_core::domain::{
    Exam, LearningOutcome, LearningOutcomeId, OutcomeAllocation, Question, QuestionId, ScoreValue,
};

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ExamMetadata {
    /// e.g. `2025-2026`.
    pub academic_year: Option<String>,
    /// `Güz`, `Bahar` or `Yaz`.
    pub term: Option<String>,
    /// `Vize`, `Final`, `Bütünleme` or `Mazeret`.
    pub exam_kind: Option<String>,
    /// The `Dersin Kodu ve Adı` value as printed, e.g. `BİLM374-2022-YAPAY ZEKA`.
    pub course: Option<String>,
    pub course_code: Option<String>,
    pub course_name: Option<String>,
    pub department: Option<String>,
    pub instructor: Option<String>,
    pub date: Option<String>,
    /// Exam group letter, e.g. `A`.
    pub group: Option<String>,
}

/// Horizontal extent of a table column, in twips from the page's left edge.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ColumnSpan {
    pub left_twips: u32,
    pub width_twips: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ImportedQuestion {
    /// As printed in the table, e.g. `S1`.
    pub printed_id: String,
    pub id: QuestionId,
    pub outcomes: Vec<LearningOutcomeId>,
    pub maximum_score: Option<ScoreValue>,
    /// The text the maximum was read from, e.g. `(3*10=30 puan)`.
    pub maximum_source: Option<String>,
    /// The question's `Puan:` cell.
    pub score_column: ColumnSpan,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ImportWarning {
    /// The table lists the question but no points were found in its text.
    MissingMaximumScore(QuestionId),
    /// Points were found only on sub-items and were added up.
    SummedSubQuestionPoints(QuestionId),
    /// No learning outcome was read for the question (the printed mapping
    /// could not be read); its score cannot reach any PÇ until the
    /// instructor fills it in.
    MissingOutcome(QuestionId),
    /// Several PÇ without weights: the question counts in full towards each
    /// (told to the instructor, nothing to fill in).
    UnweightedOutcomes(QuestionId),
    /// A numbered question in the text that the table does not list.
    QuestionNotInTable(QuestionId),
    /// The table lists the question in more than one column.
    DuplicateQuestion(QuestionId),
}

#[derive(Debug, Clone, PartialEq)]
pub struct ImportedExam {
    pub metadata: ExamMetadata,
    pub questions: Vec<ImportedQuestion>,
    pub page_width_twips: u32,
    /// The handwritten `Not:` cell.
    pub total_column: ColumnSpan,
    pub warnings: Vec<ImportWarning>,
}

impl ImportedExam {
    pub fn from_docx(bytes: &[u8]) -> Result<Self, ImportError> {
        Self::from_document(&read_docx(bytes)?)
    }

    pub fn from_document(document: &Document) -> Result<Self, ImportError> {
        let parts: Vec<&Part> = document.headers.iter().chain([&document.body]).collect();
        // `Soru-PÇ İlişkisi`, also with Word's en dash, a slash or a space.
        let (table, label_row) = parts
            .iter()
            .flat_map(|part| &part.tables)
            .find_map(|table| {
                table
                    .rows
                    .iter()
                    .position(|row| {
                        row.first()
                            .is_some_and(|c| alphanumeric(&c.text()).starts_with("sorup"))
                    })
                    .map(|index| (table, index))
            })
            .ok_or(ImportError::NoQuestionTable)?;
        let left =
            (document.left_margin_twips as i64 + i64::from(table.indent_twips)).max(0) as u32;

        let mut warnings = Vec::new();
        let texts = question_texts(&document.body);
        let mut questions = Vec::new();
        let mut x = left;
        let header = &table.rows[label_row];
        let widths = cell_widths(table, header);
        // A label may number several questions (`(S3,S4)-PÇ3`) or a cell hold
        // two labels; the form's question columns are equally wide, so such a
        // cell is shared out evenly.
        let mut labelled = Vec::new();
        for (cell, width) in header.iter().zip(&widths) {
            let labels = parse_mapping(&cell.text());
            let share = *width / labels.len().max(1) as u32;
            for (index, label) in labels.into_iter().enumerate() {
                let column = ColumnSpan {
                    left_twips: x + share * index as u32,
                    width_twips: share,
                };
                labelled.push((label, column));
            }
            x += width;
        }
        for ((printed_id, outcomes), column) in labelled {
            let id = QuestionId::new(&printed_id)
                .map_err(|e| ImportError::Incomplete(format!("{printed_id}: {e}")))?;
            if questions.iter().any(|q: &ImportedQuestion| q.id == id) {
                warnings.push(ImportWarning::DuplicateQuestion(id.clone()));
            }
            let (maximum_score, maximum_source) = match texts.iter().find(|q| q.id == id) {
                Some(text) => {
                    if text.summed {
                        warnings.push(ImportWarning::SummedSubQuestionPoints(id.clone()));
                    }
                    (text.maximum, text.source.clone())
                }
                None => (None, None),
            };
            if maximum_score.is_none() {
                warnings.push(ImportWarning::MissingMaximumScore(id.clone()));
            }
            if outcomes.is_empty() {
                warnings.push(ImportWarning::MissingOutcome(id.clone()));
            }
            if outcomes.len() > 1 {
                warnings.push(ImportWarning::UnweightedOutcomes(id.clone()));
            }
            questions.push(ImportedQuestion {
                printed_id,
                id,
                outcomes,
                maximum_score,
                maximum_source,
                score_column: column,
            });
        }
        if questions.is_empty() {
            return Err(ImportError::NoQuestionTable);
        }
        for text in &texts {
            if !questions.iter().any(|q| q.id == text.id) {
                warnings.push(ImportWarning::QuestionNotInTable(text.id.clone()));
            }
        }

        // The `Not:` row: the cell after its label spans the question columns.
        let total_column = table
            .rows
            .iter()
            .find(|row| {
                row.first()
                    .is_some_and(|c| fold(&c.text()).starts_with("not"))
            })
            .and_then(|row| {
                let widths = cell_widths(table, row);
                let label = *widths.first()?;
                Some(ColumnSpan {
                    left_twips: left + label,
                    width_twips: widths.iter().skip(1).sum(),
                })
            })
            .unwrap_or(ColumnSpan {
                left_twips: questions[0].score_column.left_twips,
                width_twips: questions.iter().map(|q| q.score_column.width_twips).sum(),
            });

        Ok(Self {
            metadata: metadata(&parts),
            questions,
            page_width_twips: document.page_width_twips,
            total_column,
            warnings,
        })
    }

    /// Supplies a maximum the document does not state (and clears its warning).
    pub fn with_maximum_score(mut self, id: &QuestionId, maximum: ScoreValue) -> Self {
        if let Some(question) = self.questions.iter_mut().find(|q| &q.id == id) {
            question.maximum_score = Some(maximum);
            question.maximum_source = Some("entered by the instructor".to_owned());
            self.warnings
                .retain(|w| w != &ImportWarning::MissingMaximumScore(id.clone()));
        }
        self
    }

    /// The domain exam. The form prints no weights, so a question counts in
    /// full towards each of its PÇ, one or several.
    pub fn to_exam(&self, exam_id: &str, title: &str) -> Result<Exam, ImportError> {
        let mut outcomes: Vec<LearningOutcomeId> = Vec::new();
        let mut questions = Vec::new();
        for q in &self.questions {
            let maximum = q.maximum_score.ok_or_else(|| {
                ImportError::Incomplete(format!("no maximum score for {}", q.printed_id))
            })?;
            for outcome in &q.outcomes {
                if !outcomes.contains(outcome) {
                    outcomes.push(outcome.clone());
                }
            }
            // The form prints no weights: the question counts in full towards
            // each of its PÇ (`OutcomeAllocationRule::UnweightedOutcomesGetFullWeight`).
            let allocations = q
                .outcomes
                .iter()
                .map(|outcome| OutcomeAllocation::new(outcome.clone(), 10_000))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| ImportError::Incomplete(e.to_string()))?;
            questions.push(
                Question::new(q.id.clone(), maximum, allocations)
                    .map_err(|e| ImportError::Incomplete(e.to_string()))?,
            );
        }
        Exam::new(
            exam_id,
            title,
            questions,
            outcomes.into_iter().map(LearningOutcome::unlabeled),
        )
        .map_err(|e| ImportError::Incomplete(e.to_string()))
    }
}

/// One character, case- and Turkish-diacritic-insensitive.
fn fold_char(c: char) -> char {
    match c {
        'İ' | 'I' | 'ı' | 'i' => 'i',
        'Ş' | 'ş' => 's',
        'Ğ' | 'ğ' => 'g',
        'Ü' | 'ü' => 'u',
        'Ö' | 'ö' => 'o',
        'Ç' | 'ç' => 'c',
        'Â' | 'â' => 'a',
        c => c.to_ascii_lowercase(),
    }
}

/// Label form for matching: folded and without whitespace.
fn fold(text: &str) -> String {
    text.chars()
        .filter(|c| !c.is_whitespace())
        .map(fold_char)
        .collect()
}

fn cell_widths(table: &Table, row: &[docx::Cell]) -> Vec<u32> {
    let mut grid = table.grid_twips.iter();
    row.iter()
        .map(|cell| {
            let spanned: u32 = grid.by_ref().take(cell.grid_span as usize).sum();
            if spanned > 0 {
                spanned
            } else {
                cell.width_twips.unwrap_or(0)
            }
        })
        .collect()
}

/// Folded and with only letters and digits: `Soru – PÇ` → `sorupc`.
fn alphanumeric(text: &str) -> String {
    text.chars()
        .filter(|c| c.is_alphanumeric())
        .map(fold_char)
        .collect()
}

/// The labels of one header cell, each a question and its PÇ:
/// `(S1)- PÇ2` → `S1`: `PÇ2`; `(S3)-PÇ1,PÇ4` and `(S3)-PÇ1,4` → `S3`: `PÇ1`,
/// `PÇ4`; `(S3,S4)-PÇ3` → `S3`: `PÇ3` and `S4`: `PÇ3`; `(S1)-PÇ2 (S2)-PÇ1` →
/// two labels; `(S4) PÇ2-PÇ5` → `S4`: `PÇ2`, `PÇ5` (a hyphen lists, it is no
/// range). A question printed without a PÇ is kept with none.
///
/// A bare number belongs to the PÇ list only right after a list separator
/// (`PÇ1,4`): points or weights written next to it (`PÇ2 (20 puan)`,
/// `PÇ1(%60)`) are not outcomes.
fn parse_mapping(text: &str) -> Vec<(String, Vec<LearningOutcomeId>)> {
    let chars: Vec<char> = text.chars().collect();
    let mut labels = Vec::new();
    let mut questions: Vec<String> = Vec::new();
    let mut outcomes: Vec<LearningOutcomeId> = Vec::new();
    let flush = |labels: &mut Vec<(String, Vec<LearningOutcomeId>)>,
                 questions: &mut Vec<String>,
                 outcomes: &mut Vec<LearningOutcomeId>| {
        for question in questions.drain(..) {
            labels.push((question, outcomes.clone()));
        }
        outcomes.clear();
    };
    // After a PÇ, until anything but a list separator.
    let mut listing = false;
    let mut gap = String::new();
    let mut i = 0;
    while i < chars.len() {
        if !chars[i].is_alphanumeric() {
            gap.push(chars[i]);
            i += 1;
            continue;
        }
        // A token: letters, then digits (`S3`, `Soru 3`, `PÇ12`, a bare `4`).
        let start = i;
        while i < chars.len() && chars[i].is_alphabetic() {
            i += 1;
        }
        let letters: String = chars[start..i].iter().map(|&c| fold_char(c)).collect();
        let mut end = i;
        if !letters.is_empty() {
            while end < chars.len() && chars[end] == ' ' {
                end += 1;
            }
        }
        let digits_start = end;
        while end < chars.len() && chars[end].is_ascii_digit() {
            end += 1;
        }
        let number = chars[digits_start..end]
            .iter()
            .collect::<String>()
            .parse::<u32>()
            .ok();
        let separated = !gap.trim().is_empty()
            && gap
                .chars()
                .all(|c| c.is_whitespace() || matches!(c, ',' | '/' | ';' | '+' | '-' | '–' | '&'));
        gap.clear();
        let Some(number) = number else {
            // A word ends a PÇ list.
            listing = false;
            continue;
        };
        i = end;
        match letters.as_str() {
            "s" | "soru" | "q" => {
                // A question after a PÇ list starts the next label.
                if !questions.is_empty() && !outcomes.is_empty() {
                    flush(&mut labels, &mut questions, &mut outcomes);
                }
                let question = format!("S{number}");
                if !questions.contains(&question) {
                    questions.push(question);
                }
                listing = false;
            }
            "pc" => {
                listing = true;
                push_outcome(&mut outcomes, number);
            }
            "" if listing && separated => push_outcome(&mut outcomes, number),
            _ => listing = false,
        }
    }
    flush(&mut labels, &mut questions, &mut outcomes);
    labels
}

fn push_outcome(outcomes: &mut Vec<LearningOutcomeId>, number: u32) {
    if number == 0 {
        return;
    }
    if let Ok(outcome) = LearningOutcomeId::new(format!("PÇ{number}")) {
        if !outcomes.contains(&outcome) {
            outcomes.push(outcome);
        }
    }
}

struct QuestionText {
    id: QuestionId,
    maximum: Option<ScoreValue>,
    source: Option<String>,
    summed: bool,
}

/// How a paragraph starts a question.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Heading {
    /// `S.1.`, `S1)`, `S1:`, `Soru 3`, `SORU-4)`.
    Marked,
    /// `S1 Aşağıdaki…`: also how a note names a question (`S1 ve S2
    /// zorunludur`), so only when no marked heading has the number.
    Plain,
    /// `1.`, `2)`, `3-`: only in a text with no `S` headings at all.
    Bare,
}

/// The question a paragraph starts, if it starts one.
fn question_number(paragraph: &str) -> Option<(QuestionId, Heading)> {
    // Fold characters but keep spaces: `S.2 Aşağıdaki` must not read as `S.2a...`.
    let folded: String = paragraph
        .trim_start()
        .chars()
        .take(12)
        .map(fold_char)
        .collect();
    let (rest, heading) = match folded
        .strip_prefix("soru")
        .map(|rest| (rest, true))
        .or_else(|| {
            folded
                .strip_prefix('s')
                .map(|rest| (rest, rest.starts_with('.')))
        }) {
        Some((rest, marked)) => (
            rest.trim_start_matches(['.', '-', ':', ' ']),
            if marked {
                Heading::Marked
            } else {
                Heading::Plain
            },
        ),
        None => (folded.as_str(), Heading::Bare),
    };
    let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
    if digits.is_empty() || (heading == Heading::Bare && digits.len() > 2) {
        return None;
    }
    let after = rest[digits.len()..].chars().next();
    if after.is_some_and(|c| c.is_alphanumeric()) {
        return None;
    }
    let punctuated = after.is_some_and(|c| matches!(c, '.' | ')' | ':' | '-'));
    let heading = match heading {
        Heading::Plain if punctuated => Heading::Marked,
        // `S3` alone: a table cell, a state's name.
        Heading::Plain if after.is_none() => return None,
        Heading::Bare if !punctuated => return None,
        heading => heading,
    };
    Some((QuestionId::new(digits).ok()?, heading))
}

fn question_texts(body: &Part) -> Vec<QuestionText> {
    let headings: Vec<Option<(QuestionId, Heading)>> =
        body.paragraphs.iter().map(|p| question_number(p)).collect();
    let marked: Vec<&QuestionId> = headings
        .iter()
        .flatten()
        .filter(|(_, h)| *h == Heading::Marked)
        .map(|(id, _)| id)
        .collect();
    let lettered = headings.iter().flatten().any(|(_, h)| *h != Heading::Bare);
    let starts = |heading: &Option<(QuestionId, Heading)>| -> Option<QuestionId> {
        let (id, kind) = heading.as_ref()?;
        let starts = match kind {
            Heading::Marked => true,
            Heading::Plain => !marked.contains(&id),
            Heading::Bare => !lettered,
        };
        starts.then(|| id.clone())
    };
    let mut texts: Vec<QuestionText> = Vec::new();
    let mut block: Vec<&str> = Vec::new();
    let mut current: Option<QuestionId> = None;
    let flush = |texts: &mut Vec<QuestionText>, id: Option<QuestionId>, block: &[&str]| {
        let Some(id) = id else {
            return;
        };
        if texts.iter().any(|t| t.id == id) {
            return;
        }
        // Points stated with the question itself win; otherwise sub-items add up.
        let (maximum, source, summed) = match points(block[0]) {
            Some((value, source)) => (Some(value), Some(source), false),
            None => {
                let found: Vec<(ScoreValue, String)> =
                    block[1..].iter().filter_map(|p| points(p)).collect();
                match found.as_slice() {
                    [] => (None, None, false),
                    [(value, source)] => (Some(*value), Some(source.clone()), false),
                    many => (
                        many.iter()
                            .try_fold(ScoreValue::ZERO, |sum, (v, _)| sum.checked_add(*v).ok()),
                        Some(
                            many.iter()
                                .map(|(_, s)| s.as_str())
                                .collect::<Vec<_>>()
                                .join(" + "),
                        ),
                        true,
                    ),
                }
            }
        };
        texts.push(QuestionText {
            id,
            maximum,
            source,
            summed,
        });
    };
    for (paragraph, heading) in body.paragraphs.iter().zip(&headings) {
        if let Some(id) = starts(heading) {
            flush(&mut texts, current.take(), &block);
            block.clear();
            current = Some(id);
        }
        if current.is_some() {
            block.push(paragraph);
        }
    }
    flush(&mut texts, current, &block);
    texts
}

/// A stated score: at most two decimals (`1.000` may be a thousand), more
/// than zero and not absurd.
fn parse_number(text: &str) -> Option<ScoreValue> {
    if text
        .rsplit_once(['.', ','])
        .is_some_and(|(_, decimals)| decimals.len() > 2)
    {
        return None;
    }
    ScoreValue::from_decimal(&text.replace(',', ".")).ok()
}

/// A question's maximum: more than nothing, at most a thousand points.
fn plausible(value: ScoreValue) -> Option<ScoreValue> {
    (value > ScoreValue::ZERO && value.micro_points() <= 1_000_000_000).then_some(value)
}

fn numbers(text: &str) -> Vec<String> {
    let mut found = Vec::new();
    let mut current = String::new();
    for c in text.chars() {
        if c.is_ascii_digit() || ((c == ',' || c == '.') && !current.is_empty()) {
            current.push(c);
        } else if !current.is_empty() {
            found.push(current.trim_end_matches([',', '.']).to_owned());
            current.clear();
        }
    }
    if !current.is_empty() {
        found.push(current.trim_end_matches([',', '.']).to_owned());
    }
    found
}

/// Whether a text about points is a note rather than a question's maximum:
/// the whole exam's (`toplam 100 puan`, `100 puan üzerinden`) or a
/// deduction (`her yanlış 2 puan götürür`).
fn is_note(text: &str) -> bool {
    let folded: String = text.chars().map(fold_char).collect();
    folded.split(|c: char| !c.is_alphanumeric()).any(|word| {
        word == "her"
            || word == "eksi"
            || [
                "toplam",
                "uzerinden",
                "yanlis",
                "gotur",
                "kesil",
                "bonus",
                "ekstra",
            ]
            .iter()
            .any(|stem| word.starts_with(stem))
    })
}

/// The number right before `puan` in a text: `10 puan, 2 şık` → 10.
fn number_before_points(text: &str) -> Option<(ScoreValue, String)> {
    let chars: Vec<char> = text.chars().collect();
    let folded: String = chars.iter().map(|&c| fold_char(c)).collect();
    let at = folded.find("puan")?;
    let before: String = chars[..folded[..at].chars().count()].iter().collect();
    let number = numbers(&before).pop()?;
    parse_number(&number).map(|v| (v, format!("{number} puan")))
}

/// Points stated in a text: the last `(... puan)` group that states only
/// points, else the number before `puan` in another group or, without one,
/// in the text; notes about the whole exam or deductions are no maximum.
/// `(3*10=30 puan)` → 30, `(3x10 puan)` → 30, `(5+5 puan)` → 10,
/// `(12,5 Puan)` → 12.5, `(20 puan) (Her yanlış 2 puan götürür)` → 20.
pub fn points(text: &str) -> Option<(ScoreValue, String)> {
    let mut groups = Vec::new();
    let mut start = None;
    for (i, c) in text.char_indices() {
        match c {
            '(' => start = Some(i),
            ')' => {
                if let Some(s) = start.take() {
                    groups.push(&text[s..=i]);
                }
            }
            _ => {}
        }
    }
    let groups: Vec<&str> = groups
        .into_iter()
        .filter(|g| fold(g).contains("puan"))
        .collect();
    let only_points = |group: &str| {
        fold(group)
            .replace("puan", "")
            .chars()
            .all(|c| c.is_ascii_digit() || "(),.*x×=+%".contains(c))
    };
    let found = if let Some(group) = groups.iter().rev().find(|g| only_points(g)) {
        let inner = group.trim_matches(|c| c == '(' || c == ')');
        let value = if let Some((_, after)) = inner.rsplit_once('=') {
            numbers(after).first().and_then(|n| parse_number(n))
        } else {
            let values: Vec<ScoreValue> = numbers(inner)
                .iter()
                .filter_map(|n| parse_number(n))
                .collect();
            match values.as_slice() {
                [only] => Some(*only),
                [a, b] if inner.contains(['*', 'x', 'X', '×']) => product(*a, *b),
                many if many.len() > 1 && inner.contains('+') => many
                    .iter()
                    .try_fold(ScoreValue::ZERO, |sum, v| sum.checked_add(*v).ok()),
                _ => None,
            }
        };
        value.map(|v| (v, (*group).to_owned()))
    } else if let Some(group) = groups.iter().rev().find(|g| !is_note(g)) {
        number_before_points(group).map(|(v, _)| (v, (*group).to_owned()))
    } else {
        // `... 15 puan` without parentheses: the number right before the
        // word, in the text without its notes.
        let mut rest = text.to_owned();
        for group in &groups {
            rest = rest.replace(group, " ");
        }
        if is_note(&rest) {
            return None;
        }
        number_before_points(&rest)
    };
    let (value, source) = found?;
    Some((plausible(value)?, source))
}

/// The course code (`BİLM374`) and name in the `Dersin Kodu ve Adı` value,
/// however they are joined: `BİLM374-2022-YAPAY ZEKA`, `BİLM374 YAPAY ZEKA`,
/// `BİLM-374-…`, `Yapay Zeka (BİLM374)`. Without a code-shaped part (letters
/// then a three or four digit number) the first hyphen-separated part.
fn course_code_and_name(course: &str) -> (Option<String>, Option<String>) {
    let chars: Vec<char> = course.chars().collect();
    let found = (0..chars.len()).find_map(|start| {
        if !chars[start].is_alphabetic() || start > 0 && chars[start - 1].is_alphanumeric() {
            return None;
        }
        let mut i = start;
        while i < chars.len() && chars[i].is_alphabetic() {
            i += 1;
        }
        let letters = i - start;
        while i < chars.len() && matches!(chars[i], ' ' | '-' | '–') && i - start - letters < 3 {
            i += 1;
        }
        let digits_start = i;
        while i < chars.len() && chars[i].is_ascii_digit() {
            i += 1;
        }
        let digits = i - digits_start;
        let ends = chars.get(i).is_none_or(|c| !c.is_alphanumeric());
        ((2..=6).contains(&letters) && (3..=4).contains(&digits) && ends).then(|| {
            let code: String = chars[start..start + letters]
                .iter()
                .chain(&chars[digits_start..i])
                .collect();
            (code.to_uppercase(), start, i)
        })
    });
    let Some((code, start, end)) = found else {
        let segments: Vec<&str> = course.split('-').map(str::trim).collect();
        let name = (segments.len() > 1).then(|| segments[segments.len() - 1].to_owned());
        return (segments.first().map(|s| (*s).to_owned()), name);
    };
    let segments: Vec<&str> = course
        .split(['-', '–'])
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    let name = if segments.len() > 1 && start == 0 {
        segments.last().map(|s| (*s).to_owned())
    } else {
        let rest: String = chars[..start].iter().chain(&chars[end..]).collect();
        let rest = rest
            .replace(['(', ')'], " ")
            .trim_matches(|c: char| c.is_whitespace() || c == '-' || c == '–')
            .to_owned();
        (!rest.is_empty()).then_some(rest)
    };
    (Some(code), name)
}

/// Exact product of two scores (e.g. `3*10`), if it has at most two decimals.
fn product(a: ScoreValue, b: ScoreValue) -> Option<ScoreValue> {
    let micro = u128::from(a.micro_points()) * u128::from(b.micro_points()) / 1_000_000;
    (micro % 10_000 == 0)
        .then(|| u64::try_from(micro / 10_000).ok())
        .flatten()
        .and_then(|hundredths| ScoreValue::from_hundredths(hundredths).ok())
}

fn metadata(parts: &[&Part]) -> ExamMetadata {
    let mut meta = ExamMetadata::default();
    // Key/value cells of the header tables.
    let value_after = |label: &str| -> Option<String> {
        parts
            .iter()
            .flat_map(|p| &p.tables)
            .flat_map(|t| &t.rows)
            .find_map(|row| {
                let index = row.iter().position(|c| fold(&c.text()) == fold(label))?;
                row[index + 1..]
                    .iter()
                    .map(docx::Cell::text)
                    .find(|t| !t.is_empty())
            })
    };
    meta.course = value_after("Dersin Kodu ve Adı");
    meta.department = value_after("Bölümü");
    meta.date = value_after("Tarih/Saat");
    meta.instructor = value_after("Dersin Sorumlusu");
    if let Some(course) = &meta.course {
        (meta.course_code, meta.course_name) = course_code_and_name(course);
    }
    let paragraphs: Vec<&String> = parts.iter().flat_map(|p| &p.paragraphs).collect();
    if let Some(title) = paragraphs
        .iter()
        .find(|p| alphanumeric(p).contains("egitimogretimyili"))
    {
        let years: Vec<String> = numbers(title)
            .into_iter()
            .filter(|n| n.len() == 4)
            .collect();
        if years.len() >= 2 {
            meta.academic_year = Some(format!("{}-{}", years[0], years[1]));
        }
        let folded = alphanumeric(title);
        meta.term = [("guz", "Güz"), ("bahar", "Bahar"), ("yaz", "Yaz")]
            .iter()
            .find(|(key, _)| folded.contains(&format!("yili{key}")))
            .map(|(_, term)| (*term).to_owned());
        meta.exam_kind = [
            ("butunleme", "Bütünleme"),
            ("mazeret", "Mazeret"),
            ("final", "Final"),
            ("yariyilsonu", "Final"),
            ("vize", "Vize"),
            ("arasinav", "Vize"),
        ]
        .iter()
        .find(|(key, _)| folded.contains(key))
        .map(|(_, kind)| (*kind).to_owned());
    }
    meta.group = paragraphs.iter().find_map(|p| {
        let folded = fold(p);
        let at = folded.find("grup")?;
        folded[at + 4..]
            .chars()
            .find(|c| c.is_ascii_alphabetic())
            .map(|c| c.to_ascii_uppercase().to_string())
    });
    meta
}

#[cfg(test)]
mod tests {
    use super::*;

    fn score(text: &str) -> Option<String> {
        points(text).map(|(v, _)| v.to_string())
    }

    #[test]
    fn points_follow_the_written_conventions() {
        assert_eq!(
            score("Bir yapay zeka modeli ... test edilmiştir. (20puan)").as_deref(),
            Some("20")
        );
        assert_eq!(
            score("Aşağıdaki test sorularını çözünüz. (3*10=30 puan)").as_deref(),
            Some("30")
        );
        assert_eq!(
            score("Kısa cevaplayınız (3x10 puan)").as_deref(),
            Some("30")
        );
        assert_eq!(score("Hesaplayınız (12,5 Puan)").as_deref(), Some("12.5"));
        assert_eq!(
            score("(Model A) ile karşılaştırınız. (15 PUAN)").as_deref(),
            Some("15")
        );
        assert_eq!(
            score("Bu soru 25 puan değerindedir.").as_deref(),
            Some("25")
        );
        assert_eq!(score("Confusion matrix tablosunu oluşturunuz."), None);
    }

    #[test]
    fn question_numbers_are_recognised_without_false_starts() {
        for (text, id) in [
            ("S.1. Bir kanser", "1"),
            ("S.2 Aşağıdaki", "2"),
            ("S3) Açıklayınız", "3"),
            ("Soru 4: ", "4"),
            ("SORU-5", "5"),
        ] {
            assert_eq!(
                question_number(text).map(|(id, _)| id),
                Some(QuestionId::new(id).unwrap()),
                "{text}"
            );
        }
        for text in ["Sınav süresi", "S.", "Sigmoid", "S1a şıkkı"] {
            assert_eq!(question_number(text), None, "{text}");
        }
    }

    #[test]
    fn mapping_cells_give_question_and_outcomes() {
        let labels = |text: &str| -> Vec<(String, Vec<String>)> {
            parse_mapping(text)
                .into_iter()
                .map(|(q, o)| (q, o.iter().map(|o| o.as_str().to_owned()).collect()))
                .collect()
        };
        let one = |q: &str, o: &[&str]| (q.to_owned(), o.iter().map(|o| o.to_string()).collect());
        assert_eq!(labels("(S1)- PÇ2"), [one("S1", &["PÇ2"])]);
        // A question with several PÇ, also written short or the other way round.
        for text in [
            "(S3)-PÇ1, PÇ4",
            "(S3)-PÇ1,4",
            "(S3) - PÇ1 / PÇ4",
            "PÇ1,PÇ4 (S3)",
        ] {
            assert_eq!(labels(text), [one("S3", &["PÇ1", "PÇ4"])], "{text}");
        }
        // The midterm form joins them with hyphens, wrapped over two lines.
        assert_eq!(labels("(S1) PÇ1-PÇ11"), [one("S1", &["PÇ1", "PÇ11"])]);
        assert_eq!(
            labels("(S4) PÇ2-PÇ5-\nPÇ11"),
            [one("S4", &["PÇ2", "PÇ5", "PÇ11"])]
        );
        // One PÇ for several questions, and two labels in one cell.
        assert_eq!(
            labels("(S3,S4)-PÇ3"),
            [one("S3", &["PÇ3"]), one("S4", &["PÇ3"])]
        );
        assert_eq!(
            labels("(S1)-PÇ2 (S2)-PÇ1,PÇ3"),
            [one("S1", &["PÇ2"]), one("S2", &["PÇ1", "PÇ3"])]
        );
        assert!(labels("Soru-PÇ İlişkisi").is_empty());
        // A question printed without its PÇ is kept, with none.
        assert_eq!(labels("(S5)"), [one("S5", &[])]);
        // Points or weights next to a PÇ are not outcomes; spellings agree.
        assert_eq!(labels("(S1)-PÇ2 (20 puan)"), [one("S1", &["PÇ2"])]);
        assert_eq!(
            labels("(S1)-PÇ1(%60), PÇ2(%40)"),
            [one("S1", &["PÇ1", "PÇ2"])]
        );
        assert_eq!(labels("(Soru 1)-pç01"), [one("S1", &["PÇ1"])]);
    }

    #[test]
    fn turkish_labels_fold_to_ascii() {
        assert_eq!(fold("Dersin Kodu ve Adı"), "dersinkoduveadi");
        assert_eq!(fold("EĞİTİM-ÖĞRETİM YILI"), "egitim-ogretimyili");
    }
}

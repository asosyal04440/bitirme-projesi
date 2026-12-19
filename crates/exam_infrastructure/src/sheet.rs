//! Reads a photographed exam sheet whose layout is known from its template
//! (`tools/synthetic/templates/*.json`, extracted from the exam's Word file).
//!
//! The printed structure (questions, their PÇ, the cells) comes from the
//! template; only handwriting is recognised: the student number, one score
//! per question and the `Not:` total. Names are never read; the application
//! takes them from the course roster.

use crate::recognition::{CellKind, CellReading, CellRecognizer, RgbImage as CellImage};
use crate::vision::{detect_page, warp_quad, Aligner, Homography, Point, Rect, Registrar};
use exam_application::ports::analyzer::{
    AnalyzerError, DocumentPage, ExamDocumentAnalyzer, ExtractedField, ExtractedLearningOutcome,
    ExtractedOutcomeMapping, ExtractedQuestion, ExtractedStudentIdentity, RawScoreCandidate,
    StructuredPageExtraction,
};
use exam_core::domain::{
    BoundingBox, Confidence, LearningOutcomeId, ModelVersion, QuestionId, ReviewIssue,
    ReviewReason, ScoreValue, SourceRegion,
};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;

/// Crop height handed to the recognizer (the height it was trained on).
const CROP_HEIGHT: u32 = 64;
/// Below this template correlation the sheet location is doubtful and the
/// page goes to review.
pub const MIN_REGISTRATION_SCORE: f64 = 0.5;

#[derive(Debug, Clone, Copy, Deserialize)]
struct NormalizedBox {
    x: f64,
    y: f64,
    width: f64,
    height: f64,
}

#[derive(Debug, Deserialize)]
struct TemplateQuestion {
    id: String,
    outcome_id: String,
    mapping_cell: NormalizedBox,
    score_cell: NormalizedBox,
}

#[derive(Debug, Deserialize)]
struct TemplateFile {
    template_id: String,
    image: String,
    fields: BTreeMap<String, NormalizedBox>,
    questions: Vec<TemplateQuestion>,
    #[serde(default)]
    header: Option<HeaderBoxes>,
}

#[derive(Debug, Deserialize)]
struct HeaderBoxes {
    title: NormalizedBox,
    course: NormalizedBox,
    #[serde(default)]
    group: Option<NormalizedBox>,
}

/// Printed header texts of the form (template pixels), read to recognise
/// the exam from the sheet itself.
#[derive(Debug, Clone, Copy)]
pub struct HeaderCells {
    /// e.g. `2025 - 2026 EĞİTİM-ÖĞRETİM YILI BAHAR DÖNEMİ FİNAL SINAV KÂĞIDI`.
    pub title: Rect,
    /// The `Dersin Kodu ve Adı` value, e.g. `BİLM374-2022-YAPAY ZEKA`.
    pub course: Rect,
    /// The `-SINAV SORULARI -- GRUP A-` line, when the form has one.
    pub group: Option<Rect>,
}

/// One question column of the `Soru-PÇ` table (template pixels).
#[derive(Debug, Clone)]
pub struct TableColumn {
    pub id: QuestionId,
    pub printed_id: String,
    pub outcomes: Vec<LearningOutcomeId>,
    pub left: f64,
    pub right: f64,
}

#[derive(Debug)]
pub enum SheetError {
    Template(String),
    Image(String),
}

impl fmt::Display for SheetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Template(reason) => write!(f, "invalid sheet template: {reason}"),
            Self::Image(reason) => write!(f, "unreadable image: {reason}"),
        }
    }
}

impl std::error::Error for SheetError {}

pub struct TemplateQuestionCell {
    pub id: QuestionId,
    pub printed_id: String,
    pub outcomes: Vec<LearningOutcomeId>,
    mapping_cell: Rect,
    score_cell: Rect,
}

/// The blank sheet and where each field sits on it (template pixels).
pub struct SheetTemplate {
    pub template_id: String,
    pub questions: Vec<TemplateQuestionCell>,
    header: Option<HeaderCells>,
    name_cell: Rect,
    number_cell: Rect,
    total_cell: Rect,
    size: (usize, usize),
    aligner: Aligner,
    registrar: Registrar,
    label_column: LabelColumn,
}

/// The blank `Soru-PÇ` table's label column (`Soru-PÇ İlişkisi`, `Puan:`,
/// `Not:`): printed the same on every form, and only beside the table, so it
/// tells the table apart from other blocks of lines.
#[derive(Debug, Clone)]
pub struct LabelColumn {
    /// Its left and right edge, in template pixels; its rows are the table's.
    pub left: f64,
    pub right: f64,
    /// Its blank print, one sample per template pixel, row by row.
    pub width: usize,
    pub height: usize,
    pub values: Vec<f32>,
}

impl SheetTemplate {
    /// Loads `<id>.json` and the blank sheet image next to it. Alignment runs
    /// at half the template resolution, which is close to a phone photo's.
    pub fn load(json_path: impl AsRef<Path>) -> Result<Self, SheetError> {
        let json_path = json_path.as_ref();
        let text = std::fs::read_to_string(json_path)
            .map_err(|e| SheetError::Template(format!("{}: {e}", json_path.display())))?;
        let file: TemplateFile =
            serde_json::from_str(&text).map_err(|e| SheetError::Template(e.to_string()))?;
        let image_path = json_path.with_file_name(&file.image);
        let blank = image::open(&image_path)
            .map_err(|e| SheetError::Template(format!("{}: {e}", image_path.display())))?
            .to_luma8();
        Self::from_blank(file, &blank)
    }

    /// Loads a template from memory, e.g. from app assets on a phone.
    pub fn from_bytes(json: &str, blank_png: &[u8]) -> Result<Self, SheetError> {
        let file: TemplateFile =
            serde_json::from_str(json).map_err(|e| SheetError::Template(e.to_string()))?;
        let blank = image::load_from_memory(blank_png)
            .map_err(|e| SheetError::Template(format!("blank sheet image: {e}")))?
            .to_luma8();
        Self::from_blank(file, &blank)
    }

    fn from_blank(file: TemplateFile, blank: &image::GrayImage) -> Result<Self, SheetError> {
        let half = image::imageops::resize(
            blank,
            blank.width() / 2,
            blank.height() / 2,
            image::imageops::FilterType::Triangle,
        );
        Self::from_parts(file, &half)
    }

    fn from_parts(file: TemplateFile, blank: &image::GrayImage) -> Result<Self, SheetError> {
        let (w, h) = (f64::from(blank.width()), f64::from(blank.height()));
        let rect = |b: &NormalizedBox| Rect {
            x: b.x * w,
            y: b.y * h,
            width: b.width * w,
            height: b.height * h,
        };
        let field = |key: &str| {
            file.fields
                .get(key)
                .map(rect)
                .ok_or_else(|| SheetError::Template(format!("missing field {key}")))
        };
        let questions = file
            .questions
            .iter()
            .map(|q| {
                Ok(TemplateQuestionCell {
                    id: QuestionId::new(&q.id).map_err(|e| SheetError::Template(e.to_string()))?,
                    printed_id: q.id.clone(),
                    outcomes: vec![LearningOutcomeId::new(&q.outcome_id)
                        .map_err(|e| SheetError::Template(e.to_string()))?],
                    mapping_cell: rect(&q.mapping_cell),
                    score_cell: rect(&q.score_cell),
                })
            })
            .collect::<Result<Vec<_>, SheetError>>()?;
        if questions.is_empty() {
            return Err(SheetError::Template("template has no questions".to_owned()));
        }
        let header = file.header.as_ref().map(|h| HeaderCells {
            title: rect(&h.title),
            course: rect(&h.course),
            group: h.group.as_ref().map(rect),
        });
        // The question columns of the table differ between exams (how many
        // questions, which PÇ); only the label column before them is fixed.
        let first = &questions[0];
        let table_bottom = field("declared_total")?.y + field("declared_total")?.height;
        let columns = Rect {
            x: first.mapping_cell.x + 3.0,
            y: first.mapping_cell.y - 3.0,
            width: w - first.mapping_cell.x - 3.0,
            height: table_bottom - first.mapping_cell.y + 6.0,
        };
        let label_column = LabelColumn::from_blank(
            blank,
            first.mapping_cell.x,
            first.mapping_cell.y,
            table_bottom,
        );
        let mut template = Self {
            template_id: file.template_id,
            header,
            name_cell: field("student.name")?,
            number_cell: field("student.number")?,
            total_cell: field("declared_total")?,
            questions,
            size: (blank.width() as usize, blank.height() as usize),
            aligner: Aligner::from_cells(1, 1, &[]),
            registrar: Registrar::new(blank, &[columns]),
            label_column,
        };
        template.rebuild_aligner();
        Ok(template)
    }

    fn rebuild_aligner(&mut self) {
        let mut cells = vec![self.name_cell, self.number_cell, self.total_cell];
        for q in &self.questions {
            cells.extend([q.mapping_cell, q.score_cell]);
        }
        self.aligner = Aligner::from_cells(self.size.0, self.size.1, &cells);
    }

    /// Re-lays the `Soru-PÇ` table for an exam imported from its Word file:
    /// its questions, PÇ and column widths. The rows and the rest of the
    /// header are the same on every sheet of this form.
    pub fn with_imported_exam(self, exam: &exam_import::ImportedExam) -> Result<Self, SheetError> {
        let scale = self.size.0 as f64 / f64::from(exam.page_width_twips);
        let span = |s: exam_import::ColumnSpan| {
            (
                f64::from(s.left_twips) * scale,
                f64::from(s.left_twips + s.width_twips) * scale,
            )
        };
        let columns = exam
            .questions
            .iter()
            .map(|q| {
                let (left, right) = span(q.score_column);
                TableColumn {
                    id: q.id.clone(),
                    printed_id: q.printed_id.clone(),
                    outcomes: q.outcomes.clone(),
                    left,
                    right,
                }
            })
            .collect();
        self.with_columns(columns, span(exam.total_column))
    }

    /// Re-lays the `Soru-PÇ` table with these question columns and the
    /// `Not:` cell spanning `total` (template pixels, left and right).
    pub fn with_columns(
        mut self,
        columns: Vec<TableColumn>,
        total: (f64, f64),
    ) -> Result<Self, SheetError> {
        if columns.is_empty() {
            return Err(SheetError::Template(
                "the table has no questions".to_owned(),
            ));
        }
        let rows = self.table_rows();
        let cell = |(left, right): (f64, f64), (y, height): (f64, f64)| Rect {
            x: left,
            y,
            width: right - left,
            height,
        };
        self.questions = columns
            .into_iter()
            .map(|c| TemplateQuestionCell {
                mapping_cell: cell((c.left, c.right), rows.mapping),
                score_cell: cell((c.left, c.right), rows.score),
                id: c.id,
                printed_id: c.printed_id,
                outcomes: c.outcomes,
            })
            .collect();
        self.total_cell = cell(total, rows.total);
        self.rebuild_aligner();
        Ok(self)
    }

    /// Template size in pixels (half the blank sheet image's resolution).
    pub fn size(&self) -> (usize, usize) {
        self.size
    }

    /// The blank print of the table's label column.
    pub fn label_column(&self) -> &LabelColumn {
        &self.label_column
    }

    pub fn header(&self) -> Option<&HeaderCells> {
        self.header.as_ref()
    }

    /// Rows of the `Soru-PÇ` table as the template has them: where the sheet's
    /// own rows are looked for (see [`crate::detect::table_rows_in`]); a form may
    /// print them elsewhere or taller.
    pub fn table_rows(&self) -> TableRows {
        let first = &self.questions[0];
        let row = |r: Rect| (r.y, r.height);
        TableRows {
            mapping: row(first.mapping_cell),
            score: row(first.score_cell),
            total: row(self.total_cell),
            first_column: first.mapping_cell.x,
        }
    }

    /// Finds the sheet in a photo or camera frame. With the outline found in
    /// the previous frame it only tracks it, which is much faster; it falls
    /// back to a full search when tracking loses the sheet.
    pub fn locate(&self, photo: &image::RgbImage, previous: Option<&[Point; 4]>) -> Located {
        // A sheet partly in shadow is only looked for as such when it is not
        // found otherwise (see `Registrar::register`).
        if let Some(previous) = previous {
            for shade in [false, true] {
                let (quad, score) = self.registrar.track(photo, previous, shade);
                if score >= MIN_REGISTRATION_SCORE {
                    return Located {
                        page_quad: quad,
                        registration_score: score,
                        tracked: true,
                    };
                }
            }
        }
        let (w, h) = (f64::from(photo.width()), f64::from(photo.height()));
        let frame = |inset: f64| {
            Rect {
                x: w * inset,
                y: h * inset,
                width: w * (1.0 - 2.0 * inset),
                height: h * (1.0 - 2.0 * inset),
            }
            .corners()
        };
        let mut candidates: Vec<[Point; 4]> = detect_page(photo).into_iter().collect();
        candidates.extend([frame(0.0), frame(0.06)]);
        candidates.extend(previous.copied());
        let (mut page_quad, mut registration_score) =
            self.registrar.register(photo, &candidates, false);
        if registration_score < MIN_REGISTRATION_SCORE {
            let (quad, score) = self.registrar.register(photo, &candidates, true);
            if score > registration_score {
                (page_quad, registration_score) = (quad, score);
            }
        }
        Located {
            page_quad,
            registration_score,
            tracked: false,
        }
    }

    /// Template pixels to photo pixels for a located sheet.
    pub fn to_photo(&self, located: &Located) -> Option<Homography> {
        let template_corners = Rect {
            x: 0.0,
            y: 0.0,
            width: self.size.0 as f64,
            height: self.size.1 as f64,
        }
        .corners();
        Homography::from_points(&template_corners, &located.page_quad)
    }

    /// The `Soru-PÇ` table (mapping row, scores and total) in template pixels.
    pub fn table_rect(&self) -> Rect {
        self.questions
            .iter()
            .flat_map(|q| [q.mapping_cell, q.score_cell])
            .fold(self.total_cell, |acc, c| acc.union(&c))
    }
}

impl LabelColumn {
    /// The column between the table's left edge (its strongest vertical line
    /// left of the first question column) and the first question column.
    fn from_blank(blank: &image::GrayImage, first_column: f64, top: f64, bottom: f64) -> Self {
        let (top, bottom) = (top.round() as u32 + 2, bottom.round() as u32 - 2);
        let right = first_column.round() as u32;
        let dark = |x: u32| {
            (top..bottom)
                .filter(|&y| blank.get_pixel(x, y)[0] < 150)
                .count()
        };
        let edge = (0..right.saturating_sub(10))
            .max_by_key(|&x| (dark(x), x))
            .unwrap_or(0);
        // Both closing lines are part of the print: a pixel or two outside them.
        let (left, right) = (edge.saturating_sub(3), (right + 3).min(blank.width() - 1));
        let (width, height) = ((right - left) as usize, (bottom - top) as usize);
        let values = (top..bottom)
            .flat_map(|y| (left..right).map(move |x| f32::from(blank.get_pixel(x, y)[0])))
            .collect();
        Self {
            left: f64::from(left),
            right: f64::from(right),
            width,
            height,
            values,
        }
    }
}

/// Vertical position `(y, height)` of each row of the `Soru-PÇ` table and the
/// left edge of its first question column, in template pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TableRows {
    pub mapping: (f64, f64),
    pub score: (f64, f64),
    pub total: (f64, f64),
    pub first_column: f64,
}

/// What a cell of the sheet holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SheetField {
    StudentName,
    StudentNumber,
    /// Score cell of the question at this index in the template.
    Score(usize),
    DeclaredTotal,
}

#[derive(Debug, Clone)]
pub struct FieldReading {
    pub field: SheetField,
    /// Benchmark field key, e.g. `question:1.earned_score`.
    pub field_key: String,
    /// Cell corners in photo pixels (TL, TR, BR, BL).
    pub quad: [Point; 4],
    /// `None` for fields that are located but not recognised (the name).
    pub reading: Option<CellReading>,
    /// Numbers of two printed columns were found in this question's: the
    /// sheet has more question columns than the exam (see [`crate::locator`]).
    pub straddles: bool,
    /// What else this field was read as (where it was written and in its
    /// cell, or in other frames): the scores that add up to the total may be
    /// among them.
    pub alternatives: Vec<String>,
}

/// Where a sheet was found in a photo or camera frame.
#[derive(Debug, Clone, Copy)]
pub struct Located {
    pub page_quad: [Point; 4],
    /// Correlation with the blank template; the sheet counts as found at
    /// [`MIN_REGISTRATION_SCORE`] or above.
    pub registration_score: f64,
    /// True when it was followed from the previous frame.
    pub tracked: bool,
}

impl Located {
    pub fn found(&self) -> bool {
        self.registration_score >= MIN_REGISTRATION_SCORE
    }
}

#[derive(Debug, Clone)]
pub struct SheetReading {
    pub width: u32,
    pub height: u32,
    /// False when the printed sheet could not be matched convincingly.
    pub page_found: bool,
    /// Correlation of the photo with the blank template at `page_quad`.
    pub registration_score: f64,
    pub page_quad: [Point; 4],
    pub fields: Vec<FieldReading>,
}

/// The confidence of a number read differently where it was written and in
/// its cell: low enough to be looked at.
const DISAGREEING_READINGS: f32 = 0.5;

/// The confidence of scores and a total that add up (above
/// [`crate::recognition::ACCEPTED_FROM`]): each was read on its
/// own, and a misread digit rarely keeps the sum (two that cancel out, or a
/// total misread to the same wrong sum, would have to coincide).
pub const ADDS_UP: f32 = 0.99;

/// The reading with its scores and total made sure when the scores add up
/// to the total written on the sheet. A blank score counts as 0 (a missing
/// stroke makes the sum fall short); the total must be written and above 0,
/// every score must be a number within its question's `maximum` (two
/// misreads that cancel out mostly push one past it: "16" read "26" and "19"
/// read "9"), and no score may straddle a printed line.
pub fn with_total_check(
    sheet: &SheetReading,
    maximum: impl Fn(usize) -> Option<f64>,
) -> SheetReading {
    if let Some(checked) = adding_up(sheet, &maximum) {
        return checked;
    }
    // The values shown do not add up: one field read otherwise elsewhere (in
    // its cell, or in another frame) may make them. Taken only when exactly
    // one such reading does (a total of "47" read "62" on a frame of a phone,
    // its other frames reading "47").
    // Only the total is read again, and only beside scores that all read: a
    // score read otherwise too, or a blank one taken for 0, let wrong scores
    // add up by chance (silent errors on the test sheets went from 0.5% to
    // 1.3%).
    let blank_score = sheet.fields.iter().any(|f| {
        matches!(f.field, SheetField::Score(_))
            && f.reading.as_ref().is_none_or(|r| r.text.is_empty())
    });
    if blank_score {
        return from_sure_total(sheet, &maximum);
    }
    let mut found: Option<SheetReading> = None;
    for (index, field) in sheet.fields.iter().enumerate() {
        if field.field != SheetField::DeclaredTotal {
            continue;
        }
        for alternative in &field.alternatives {
            let mut tried = sheet.clone();
            let Some(reading) = tried.fields[index].reading.as_mut() else {
                continue;
            };
            reading.text = alternative.clone();
            if let Some(checked) = adding_up(&tried, &maximum) {
                if found.is_some() {
                    return sheet.clone();
                }
                found = Some(checked);
            }
        }
    }
    found.unwrap_or_else(|| from_sure_total(sheet, &maximum))
}

/// Scores read surely enough to be kept fixed while the others are worked
/// out from the total.
const SURE: f32 = crate::recognition::ACCEPTED_FROM;
/// The most combinations of unsure scores' readings tried.
const MOST_TRIED: usize = 256;
/// The most unsure scores worked out from one total: one sum pins down one
/// unknown, two when their readings narrow them; with four, readings that
/// add up by chance were found on 3 of 240 test sheets (two swapped scores).
const MOST_UNSURE: usize = 2;
/// The confidence of a score worked out from the total but not read so
/// anywhere: shown, to be looked at.
const WORKED_OUT: f32 = 0.5;

/// A total read surely, with scores of which some are not: the unsure ones
/// are taken from what they were read as (in their cell, where written, in
/// other frames) so that every score adds up to the total, when exactly one
/// way does; the sure ones and the total are not changed. One unsure score
/// that none of its readings make add up is shown worked out from the total
/// (total less the sure scores), still to be looked at.
fn from_sure_total(sheet: &SheetReading, maximum: &impl Fn(usize) -> Option<f64>) -> SheetReading {
    let number = |text: &str| -> Option<f64> {
        if text.is_empty() {
            return Some(0.0);
        }
        let value: f64 = text.replace(',', ".").parse().ok()?;
        value.is_finite().then_some(value)
    };
    let Some(total) = sheet
        .fields
        .iter()
        .find(|f| f.field == SheetField::DeclaredTotal)
        .and_then(|f| f.reading.as_ref())
        .filter(|r| r.confidence >= SURE && !r.text.is_empty())
        .and_then(|r| number(&r.text))
        .filter(|&t| t > 0.0)
    else {
        return sheet.clone();
    };
    let mut sure_sum = 0.0;
    // (field index, its candidate texts)
    let mut unsure: Vec<(usize, Vec<String>)> = Vec::new();
    for (at, field) in sheet.fields.iter().enumerate() {
        let SheetField::Score(index) = field.field else {
            continue;
        };
        if field.straddles {
            return sheet.clone();
        }
        let fits = |text: &String| {
            number(text).is_some_and(|v| v >= 0.0 && maximum(index).is_none_or(|m| v <= m + 1e-6))
        };
        match field.reading.as_ref() {
            Some(r) if r.confidence >= SURE => sure_sum += number(&r.text).unwrap_or(f64::NAN),
            reading => {
                let mut candidates: Vec<String> = reading
                    .map(|r| r.text.clone())
                    .into_iter()
                    .chain(field.alternatives.iter().cloned())
                    .filter(fits)
                    .collect();
                candidates.dedup();
                unsure.push((at, candidates));
            }
        }
    }
    if unsure.is_empty() || unsure.len() > MOST_UNSURE || !sure_sum.is_finite() {
        return sheet.clone();
    }
    let tried: usize = unsure.iter().map(|(_, c)| c.len().max(1)).product();
    let mut found: Option<Vec<String>> = None;
    if tried <= MOST_TRIED && unsure.iter().all(|(_, c)| !c.is_empty()) {
        for pick in 0..tried {
            let mut rest = pick;
            let texts: Vec<String> = unsure
                .iter()
                .map(|(_, c)| {
                    let text = c[rest % c.len()].clone();
                    rest /= c.len();
                    text
                })
                .collect();
            let sum: f64 = sure_sum + texts.iter().filter_map(|t| number(t)).sum::<f64>();
            if (sum - total).abs() > 1e-6 {
                continue;
            }
            if found.as_ref().is_some_and(|f| *f != texts) {
                return sheet.clone();
            }
            found = Some(texts);
        }
    }
    let mut tried_sheet = sheet.clone();
    if let Some(texts) = found {
        for ((at, _), text) in unsure.iter().zip(texts) {
            set_text(&mut tried_sheet.fields[*at], text);
        }
        return adding_up(&tried_sheet, maximum).unwrap_or_else(|| sheet.clone());
    }
    let [(at, _)] = unsure.as_slice() else {
        return sheet.clone();
    };
    let SheetField::Score(index) = sheet.fields[*at].field else {
        return sheet.clone();
    };
    let left = total - sure_sum;
    if left < 0.0 || maximum(index).is_some_and(|m| left > m + 1e-6) {
        return sheet.clone();
    }
    let text = if left.fract().abs() < 1e-6 {
        format!("{left:.0}")
    } else {
        format!("{left}").replace('.', ",")
    };
    let field = &mut tried_sheet.fields[*at];
    set_text(field, text);
    if let Some(reading) = field.reading.as_mut() {
        reading.confidence = reading.confidence.min(WORKED_OUT);
    }
    tried_sheet
}

/// Shows `text` for a field, keeping what it was read as among its
/// alternatives.
fn set_text(field: &mut FieldReading, text: String) {
    let Some(reading) = field.reading.as_mut() else {
        return;
    };
    if reading.text == text {
        return;
    }
    let old = std::mem::replace(&mut reading.text, text.clone());
    field.alternatives.retain(|a| *a != text);
    if !field.alternatives.contains(&old) {
        field.alternatives.push(old);
    }
}

/// The reading with its scores and total made sure, if they add up.
fn adding_up(
    sheet: &SheetReading,
    maximum: &impl Fn(usize) -> Option<f64>,
) -> Option<SheetReading> {
    let mut sheet = sheet.clone();
    let number = |text: &str| -> Option<f64> {
        if text.is_empty() {
            return Some(0.0);
        }
        let value: f64 = text.replace(',', ".").parse().ok()?;
        value.is_finite().then_some(value)
    };
    let mut sum = 0.0;
    let mut total = None;
    for field in &sheet.fields {
        let text = field.reading.as_ref().map(|r| r.text.as_str());
        match field.field {
            SheetField::Score(index) => {
                let value = text.and_then(number)?;
                if field.straddles || maximum(index).is_some_and(|m| value > m + 1e-6) {
                    return None;
                }
                sum += value;
            }
            SheetField::DeclaredTotal => total = text.filter(|t| !t.is_empty()).and_then(number),
            _ => {}
        }
    }
    let scores = sheet
        .fields
        .iter()
        .filter(|f| matches!(f.field, SheetField::Score(_)))
        .count();
    let total = total.filter(|&t| t > 0.0)?;
    if scores < 2 || (sum - total).abs() > 1e-6 {
        return None;
    }
    for field in &mut sheet.fields {
        if let (SheetField::Score(_) | SheetField::DeclaredTotal, Some(reading)) =
            (field.field, field.reading.as_mut())
        {
            reading.confidence = reading.confidence.max(ADDS_UP);
        }
    }
    Some(sheet)
}

/// True when `text` has every character of `other`, in order, and more:
/// `other` lost a stroke `text` read (or was read as blank).
pub fn holds_more(text: &str, other: &str) -> bool {
    let mut rest = text.chars();
    text.chars().count() > other.chars().count() && other.chars().all(|c| rest.any(|t| t == c))
}

pub struct TemplateSheetAnalyzer {
    template: SheetTemplate,
    recognizer: CellRecognizer,
    /// Finds where the scores and the total are written; without it the
    /// table's cells are read where the template has them.
    locator: Option<crate::locator::HandwritingLocator>,
    maximum_scores: BTreeMap<QuestionId, ScoreValue>,
    model_version: ModelVersion,
}

impl TemplateSheetAnalyzer {
    /// `maximum_scores` comes from the exam definition (they are printed in
    /// the question texts, not in the table).
    pub fn new(
        template: SheetTemplate,
        recognizer: CellRecognizer,
        maximum_scores: BTreeMap<QuestionId, ScoreValue>,
        model_version: ModelVersion,
    ) -> Result<Self, SheetError> {
        if let Some(missing) = template
            .questions
            .iter()
            .find(|q| !maximum_scores.contains_key(&q.id))
        {
            return Err(SheetError::Template(format!(
                "no maximum score for question {}",
                missing.printed_id
            )));
        }
        Ok(Self {
            template,
            recognizer,
            locator: None,
            maximum_scores,
            model_version,
        })
    }

    /// Reads each score and the total where it was written (see
    /// [`crate::locator`]) instead of in the template's cell.
    pub fn with_locator(mut self, locator: crate::locator::HandwritingLocator) -> Self {
        self.locator = Some(locator);
        self
    }

    /// Reader for an exam imported from its Word file: the table layout,
    /// questions, PÇ and maximum scores all come from the import.
    pub fn for_imported_exam(
        template: SheetTemplate,
        recognizer: CellRecognizer,
        exam: &exam_import::ImportedExam,
        model_version: ModelVersion,
    ) -> Result<Self, SheetError> {
        let maximum_scores = exam
            .questions
            .iter()
            .map(|q| {
                q.maximum_score.map(|m| (q.id.clone(), m)).ok_or_else(|| {
                    SheetError::Template(format!("no maximum score for question {}", q.printed_id))
                })
            })
            .collect::<Result<_, _>>()?;
        Self::new(
            template.with_imported_exam(exam)?,
            recognizer,
            maximum_scores,
            model_version,
        )
    }

    pub fn template(&self) -> &SheetTemplate {
        &self.template
    }

    pub fn read_sheet(&self, photo: &image::RgbImage) -> Result<SheetReading, AnalyzerError> {
        let located = self.locate(photo, None);
        self.read_at(photo, &located)
    }

    /// Finds the sheet in a photo or camera frame; see [`SheetTemplate::locate`].
    pub fn locate(&self, photo: &image::RgbImage, previous: Option<&[Point; 4]>) -> Located {
        self.template.locate(photo, previous)
    }

    /// Where the `Soru-PÇ` table (mapping row, scores and total) lies in the
    /// photo for a located sheet, for drawing it over the camera preview.
    pub fn table_outline(&self, located: &Located) -> Option<[Point; 4]> {
        let to_photo = self.template.to_photo(located)?;
        Some(
            self.template
                .table_rect()
                .corners()
                .map(|p| to_photo.apply(p)),
        )
    }

    /// Aligns and reads the cells of a sheet found with [`Self::locate`].
    pub fn read_at(
        &self,
        photo: &image::RgbImage,
        located: &Located,
    ) -> Result<SheetReading, AnalyzerError> {
        self.read_at_with(photo, located, true)
    }

    /// [`Self::read_at`], with the handwriting locator or without it
    /// (`find_ink`): it takes about as long as the rest of the reading, too
    /// long for every camera frame.
    pub fn read_at_with(
        &self,
        photo: &image::RgbImage,
        located: &Located,
        find_ink: bool,
    ) -> Result<SheetReading, AnalyzerError> {
        let (width, height) = photo.dimensions();
        let Located {
            page_quad,
            registration_score,
            ..
        } = *located;
        let to_photo = self
            .template
            .to_photo(located)
            .ok_or_else(|| AnalyzerError::Failed("degenerate page outline".to_owned()))?;

        let t = &self.template;
        let student = t
            .aligner
            .align(photo, &to_photo, &[t.name_cell, t.number_cell]);
        // The table's rows are found again on this sheet: another form may print
        // its table lower on the page, or with rows of another height. The
        // aligner is built from the cells, so a moved table needs its own.
        // A row or two of difference is the registration's own noise: for a form
        // that prints its table where the template has it, the template's rows
        // are the more precise ones.
        let found = crate::detect::table_rows_in(t, photo, located);
        let moved = found.is_some_and(|rows| (rows.score.0 - t.table_rows().score.0).abs() > 6.0);
        let rows = if moved { found } else { None }.unwrap_or_else(|| t.table_rows());
        let moved_cell = |cell: Rect, row: (f64, f64)| Rect {
            y: row.0,
            height: row.1,
            ..cell
        };
        let total_cell = moved_cell(t.total_cell, rows.total);
        let mut table_cells: Vec<Rect> = t
            .questions
            .iter()
            .map(|q| moved_cell(q.score_cell, rows.score))
            .collect();
        table_cells.push(total_cell);
        table_cells.extend(
            t.questions
                .iter()
                .map(|q| moved_cell(q.mapping_cell, rows.mapping)),
        );
        let aligner = moved.then(|| Aligner::from_cells(t.size().0, t.size().1, &table_cells));
        let aligner = aligner.as_ref().unwrap_or(&t.aligner);
        let table = aligner.align(photo, &to_photo, &table_cells);
        // Where each score and the total were written, when they do not keep
        // to their cells; a number not found there is read in its cell.
        let inks = match self.locator.as_ref().filter(|_| find_ink) {
            Some(locator) => {
                let columns: Vec<(f64, f64)> = t
                    .questions
                    .iter()
                    .map(|q| (q.score_cell.x, q.score_cell.x + q.score_cell.width))
                    .collect();
                Some(
                    locator
                        .find(photo, &to_photo, &columns)
                        .map_err(|e| AnalyzerError::Failed(e.to_string()))?,
                )
            }
            None => None,
        };
        let ink = |index: Option<usize>| {
            inks.as_ref().and_then(|inks| match index {
                Some(i) => inks.scores.get(i).cloned().flatten(),
                None => inks.total.clone(),
            })
        };

        let mut cells = vec![
            (
                SheetField::StudentName,
                "student.name".to_owned(),
                student[0],
                None,
                None,
            ),
            (
                SheetField::StudentNumber,
                "student.number".to_owned(),
                student[1],
                Some(CellKind::StudentNumber),
                None,
            ),
        ];
        for (index, question) in t.questions.iter().enumerate() {
            let found = ink(Some(index));
            cells.push((
                SheetField::Score(index),
                format!("question:{}.earned_score", question.id),
                found.as_ref().map_or(table[index], |ink| ink.rect),
                Some(CellKind::Score),
                found.map(|ink| (ink.image, table[index], ink.straddles)),
            ));
        }
        let found = ink(None);
        cells.push((
            SheetField::DeclaredTotal,
            "declared_total".to_owned(),
            found
                .as_ref()
                .map_or(table[t.questions.len()], |ink| ink.rect),
            Some(CellKind::DeclaredTotal),
            found.map(|ink| (ink.image, table[t.questions.len()], ink.straddles)),
        ));

        // The cells are read at once, one per core: a camera frame is read
        // several times a second and the cells do not depend on each other.
        let fields = crate::vision::parallel_map(&cells, |(field, field_key, rect, kind, cut)| {
            let (field, field_key, rect, kind) = (*field, field_key.clone(), *rect, *kind);
            let quad = rect.corners().map(|p| to_photo.apply(p));
            let reading = kind
                .map(|kind| {
                    let read = |crop: &image::RgbImage| {
                        let image = CellImage::new(
                            crop.width() as usize,
                            crop.height() as usize,
                            crop.as_raw(),
                        )
                        .map_err(|e| AnalyzerError::Failed(e.to_string()))?;
                        self.recognizer
                            .read(&image, kind)
                            .map_err(|e| AnalyzerError::Failed(e.to_string()))
                    };
                    let Some((cut, cell, straddles)) = cut else {
                        return read(&crop(photo, &quad)).map(|r| (r, Vec::new()));
                    };
                    // The cell is read too: the point or comma of a half
                    // score touches the row's line and goes with the print,
                    // and a "4" cut from its cell's lines can read as a "9".
                    // The same digits with a point are the half score; two
                    // readings that disagree otherwise need a look (taking
                    // the surer one without it doubled the wrong values
                    // accepted on the real-photo test set).
                    let found = read(cut)?;
                    let whole = read(&crop(photo, &cell.corners().map(|p| to_photo.apply(p))))?;
                    let texts = [found.text.clone(), whole.text.clone()];
                    let digits = |text: &str| text.replace(['.', ','], "");
                    let pointed = |text: &str| text.contains(['.', ',']);
                    let reading = if pointed(&whole.text)
                        && !pointed(&found.text)
                        && digits(&whole.text) == found.text
                    {
                        whole
                    } else if whole.text == found.text
                        || (pointed(&found.text)
                            && !pointed(&whole.text)
                            && digits(&found.text) == whole.text)
                    {
                        found
                    } else {
                        // One that holds all of the other's digits and more
                        // is shown ("15" over "5", "7" over nothing: a stroke
                        // the other missed); otherwise the surer one.
                        let surer = if holds_more(&whole.text, &found.text) {
                            whole
                        } else if holds_more(&found.text, &whole.text) {
                            found
                        } else if whole.confidence > found.confidence {
                            whole
                        } else {
                            found
                        };
                        CellReading {
                            confidence: surer.confidence.min(DISAGREEING_READINGS),
                            ..surer
                        }
                    };
                    let alternatives = texts.into_iter().filter(|t| *t != reading.text).collect();
                    // Two printed columns' numbers are not one score.
                    Ok((
                        if *straddles {
                            CellReading {
                                confidence: reading.confidence.min(DISAGREEING_READINGS),
                                ..reading
                            }
                        } else {
                            reading
                        },
                        alternatives,
                    ))
                })
                .transpose()?;
            let (reading, alternatives) = match reading {
                Some((reading, alternatives)) => (Some(reading), alternatives),
                None => (None, Vec::new()),
            };
            Ok(FieldReading {
                field,
                field_key,
                quad,
                reading,
                straddles: cut.as_ref().is_some_and(|c| c.2),
                alternatives,
            })
        })
        .into_iter()
        .collect::<Result<Vec<_>, AnalyzerError>>()?;
        Ok(SheetReading {
            width,
            height,
            page_found: registration_score >= MIN_REGISTRATION_SCORE,
            registration_score,
            page_quad,
            fields,
        })
    }

    /// The port-level extraction for a sheet already read with `read_sheet`.
    pub fn extraction(&self, page_index: u32, sheet: &SheetReading) -> StructuredPageExtraction {
        let certain = Some(Confidence::new(1.0).expect("valid confidence"));
        let empty = || ExtractedField::new(None, None, None, None);
        let region = |quad: &[Point; 4]| source_region(page_index, quad, sheet.width, sheet.height);
        let mut review_issues = Vec::new();
        if !sheet.page_found {
            review_issues.push(ReviewIssue::new(
                ReviewReason::LowConfidence,
                "page outline",
                Some(format!(
                    "printed sheet matched weakly (correlation {:.2})",
                    sheet.registration_score
                )),
                None,
            ));
        }
        let mut number = empty();
        let mut questions: Vec<ExtractedQuestion> = self
            .template
            .questions
            .iter()
            .map(|q| ExtractedQuestion {
                id: ExtractedField::new(
                    Some(q.id.clone()),
                    Some(q.printed_id.clone()),
                    certain,
                    None,
                ),
                maximum_score: ExtractedField::new(
                    Some(self.maximum_scores[&q.id]),
                    Some(self.maximum_scores[&q.id].to_string()),
                    certain,
                    None,
                ),
                score: None,
            })
            .collect();
        let mut declared_total = None;

        for field in &sheet.fields {
            let Some(reading) = &field.reading else {
                continue;
            };
            let source = region(&field.quad);
            let confidence = Confidence::new(reading.confidence.clamp(0.0, 1.0)).ok();
            let name = match field.field {
                SheetField::StudentNumber => "student number".to_owned(),
                SheetField::Score(index) => format!(
                    "question {} score",
                    self.template.questions[index].printed_id
                ),
                SheetField::DeclaredTotal => "declared total".to_owned(),
                SheetField::StudentName => continue,
            };
            if reading.is_blank() {
                review_issues.push(ReviewIssue::new(
                    ReviewReason::BlankField,
                    name,
                    None,
                    source,
                ));
                continue;
            }
            if reading.has_correction() {
                review_issues.push(ReviewIssue::new(
                    ReviewReason::AmbiguousCorrectedScore,
                    name,
                    Some(reading.text.clone()),
                    source.clone(),
                ));
            }
            let value = reading.value_text();
            match field.field {
                SheetField::StudentNumber => {
                    number = ExtractedField::new(
                        Some(value),
                        Some(reading.text.clone()),
                        confidence,
                        source,
                    );
                }
                SheetField::Score(index) => {
                    questions[index].score = Some(RawScoreCandidate {
                        earned: ExtractedField::new(
                            ScoreValue::from_decimal(&value).ok(),
                            Some(reading.text.clone()),
                            confidence,
                            source,
                        ),
                        maximum: None,
                    });
                }
                SheetField::DeclaredTotal => {
                    declared_total = Some(ExtractedField::new(
                        ScoreValue::from_decimal(&value).ok(),
                        Some(reading.text.clone()),
                        confidence,
                        source,
                    ));
                }
                SheetField::StudentName => {}
            }
        }

        let mut outcomes: Vec<LearningOutcomeId> = Vec::new();
        for outcome in self.template.questions.iter().flat_map(|q| &q.outcomes) {
            if !outcomes.contains(outcome) {
                outcomes.push(outcome.clone());
            }
        }
        StructuredPageExtraction {
            page_index,
            expected_page_index: Some(page_index),
            source_page_number: Some(page_index + 1),
            model_version: Some(self.model_version.clone()),
            student: Some(ExtractedStudentIdentity {
                name: empty(),
                student_number: number,
            }),
            questions,
            learning_outcomes: outcomes
                .into_iter()
                .map(|id| ExtractedLearningOutcome {
                    id: ExtractedField::new(
                        Some(id.clone()),
                        Some(id.as_str().to_owned()),
                        certain,
                        None,
                    ),
                    label: empty(),
                })
                .collect(),
            // The form prints `S1-PÇ2` without weights; sessions use
            // `OutcomeAllocationRule::UnweightedOutcomesGetFullWeight`.
            outcome_mappings: self
                .template
                .questions
                .iter()
                .flat_map(|q| q.outcomes.iter().map(move |outcome| (q, outcome)))
                .map(|(q, outcome)| ExtractedOutcomeMapping {
                    question_id: ExtractedField::new(
                        Some(q.id.clone()),
                        Some(q.printed_id.clone()),
                        certain,
                        None,
                    ),
                    outcome_id: ExtractedField::new(
                        Some(outcome.clone()),
                        Some(outcome.as_str().to_owned()),
                        certain,
                        None,
                    ),
                    weight_basis_points: None,
                })
                .collect(),
            declared_total,
            review_issues,
        }
    }
}

impl ExamDocumentAnalyzer for TemplateSheetAnalyzer {
    fn analyze(&self, document: &DocumentPage) -> Result<StructuredPageExtraction, AnalyzerError> {
        if document.image_bytes.is_empty() {
            return Err(AnalyzerError::EmptyDocument);
        }
        let photo = image::load_from_memory(&document.image_bytes)
            .map_err(|e| AnalyzerError::Failed(format!("unreadable image: {e}")))?
            .to_rgb8();
        let sheet = self.read_sheet(&photo)?;
        Ok(self.extraction(document.page_index, &sheet))
    }
}

fn crop(photo: &image::RgbImage, quad: &[Point; 4]) -> image::RgbImage {
    let top = (quad[1].x - quad[0].x).hypot(quad[1].y - quad[0].y);
    let side = (quad[3].x - quad[0].x).hypot(quad[3].y - quad[0].y);
    let width = ((f64::from(CROP_HEIGHT) * top / side.max(1.0)).round() as u32).clamp(8, 1024);
    warp_quad(photo, quad, width, CROP_HEIGHT)
}

/// Combines readings of one sheet from consecutive camera frames.
///
/// Each field takes the text most frames agree on (ties go to the higher
/// summed confidence). Agreement is evidence: the fused confidence is the
/// chance that not every agreeing frame is wrong, `1 − Π(1 − cᵢ)`, scaled by
/// the share of frames that agree, so one blurry frame cannot outvote two
/// sharp ones and a value seen once among disagreeing frames stays doubtful.
/// Geometry comes from the newest reading. `None` for no readings.
pub fn fuse_readings(readings: &[SheetReading]) -> Option<SheetReading> {
    let newest = readings.last()?;
    let mut fused = newest.clone();
    let frames = readings.len() as f32;
    for (index, field) in fused.fields.iter_mut().enumerate() {
        if field.reading.is_none() {
            continue;
        }
        let mut groups: Vec<(String, Vec<&CellReading>)> = Vec::new();
        for reading in readings
            .iter()
            .filter_map(|r| r.fields.get(index))
            .filter(|f| f.field == field.field)
            .filter_map(|f| f.reading.as_ref())
        {
            match groups.iter_mut().find(|(text, _)| *text == reading.text) {
                Some((_, members)) => members.push(reading),
                None => groups.push((reading.text.clone(), vec![reading])),
            }
        }
        let summed = |members: &[&CellReading]| members.iter().map(|r| r.confidence).sum::<f32>();
        let Some((text, members)) = groups.into_iter().max_by(|a, b| {
            a.1.len()
                .cmp(&b.1.len())
                .then(summed(&a.1).total_cmp(&summed(&b.1)))
        }) else {
            continue;
        };
        // Frames of one sheet are no independent witnesses: the same ink
        // misread once is misread again. Agreeing frames do not make a
        // reading surer than its surest frame; disagreeing ones make it less.
        let surest = members
            .iter()
            .map(|r| r.confidence.clamp(0.0, 1.0))
            .fold(0.0_f32, f32::max);
        let mut alternatives: Vec<String> = Vec::new();
        for other in readings
            .iter()
            .filter_map(|r| r.fields.get(index))
            .filter(|f| f.field == field.field)
            .flat_map(|f| {
                f.reading
                    .iter()
                    .map(|r| r.text.clone())
                    .chain(f.alternatives.clone())
            })
        {
            if other != text && !alternatives.contains(&other) {
                alternatives.push(other);
            }
        }
        field.alternatives = alternatives;
        field.reading = Some(CellReading {
            text,
            confidence: surest * members.len() as f32 / frames,
        });
    }
    fused.registration_score = readings
        .iter()
        .map(|r| r.registration_score)
        .fold(f64::MIN, f64::max);
    fused.page_found = readings.iter().any(|r| r.page_found);
    Some(fused)
}

/// Axis-aligned box of a photo quad, normalized to the photo size.
pub fn source_region(
    page_index: u32,
    quad: &[Point; 4],
    width: u32,
    height: u32,
) -> Option<SourceRegion> {
    let (w, h) = (f64::from(width), f64::from(height));
    let x0 = quad
        .iter()
        .map(|p| p.x)
        .fold(f64::MAX, f64::min)
        .clamp(0.0, w)
        / w;
    let y0 = quad
        .iter()
        .map(|p| p.y)
        .fold(f64::MAX, f64::min)
        .clamp(0.0, h)
        / h;
    let x1 = quad
        .iter()
        .map(|p| p.x)
        .fold(f64::MIN, f64::max)
        .clamp(0.0, w)
        / w;
    let y1 = quad
        .iter()
        .map(|p| p.y)
        .fold(f64::MIN, f64::max)
        .clamp(0.0, h)
        / h;
    BoundingBox::new(x0 as f32, y0 as f32, (x1 - x0) as f32, (y1 - y0) as f32)
        .ok()
        .map(|bounds| SourceRegion::new(page_index, bounds))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reading(cells: &[(&str, f32)]) -> SheetReading {
        let quad = [Point::new(0.0, 0.0); 4];
        SheetReading {
            width: 100,
            height: 100,
            page_found: true,
            registration_score: 0.8,
            page_quad: quad,
            fields: cells
                .iter()
                .enumerate()
                .map(|(i, (text, confidence))| FieldReading {
                    field: SheetField::Score(i),
                    field_key: format!("question:{}.earned_score", i + 1),
                    quad,
                    reading: Some(CellReading {
                        text: (*text).to_owned(),
                        confidence: *confidence,
                    }),
                    straddles: false,
                    alternatives: Vec::new(),
                })
                .collect(),
        }
    }

    /// Scores, then the total.
    fn with_total(cells: &[(&str, f32)]) -> SheetReading {
        let mut sheet = reading(cells);
        let last = sheet.fields.len() - 1;
        sheet.fields[last].field = SheetField::DeclaredTotal;
        sheet
    }

    fn confidences(sheet: &SheetReading) -> Vec<f32> {
        sheet
            .fields
            .iter()
            .map(|f| f.reading.as_ref().unwrap().confidence)
            .collect()
    }

    #[test]
    fn scores_that_add_up_to_the_written_total_are_sure() {
        let sheet = with_total(&[
            ("10", 0.7),
            ("15", 0.3),
            ("", 0.9),
            ("7.5", 0.5),
            ("32,5", 0.5),
        ]);
        assert_eq!(
            confidences(&with_total_check(&sheet, |_| None)),
            [ADDS_UP, ADDS_UP, ADDS_UP, ADDS_UP, ADDS_UP]
        );
    }

    #[test]
    fn a_total_read_otherwise_in_another_frame_can_make_the_scores_add_up() {
        let mut sheet = with_total(&[("10", 0.3), ("15", 0.4), ("62", 0.2)]);
        sheet.fields[2].alternatives = vec!["47".into(), "25".into()];
        let checked = with_total_check(&sheet, |_| None);
        assert_eq!(checked.fields[2].reading.as_ref().unwrap().text, "25");
        assert_eq!(confidences(&checked), [ADDS_UP, ADDS_UP, ADDS_UP]);
        // A score is not read otherwise to make it add up.
        sheet.fields[2].alternatives.clear();
        sheet.fields[0].alternatives = vec!["47".into()];
        let checked = with_total_check(&sheet, |_| None);
        assert_eq!(confidences(&checked), confidences(&sheet));
    }

    #[test]
    fn a_sure_total_picks_the_reading_of_an_unsure_score_that_adds_up() {
        let text = |sheet: &SheetReading, at: usize| {
            sheet.fields[at].reading.as_ref().unwrap().text.clone()
        };
        // 10 sure, "5" unsure (its cell read "15"), total 25 sure.
        let mut sheet = with_total(&[("10", 0.99), ("5", 0.4), ("25", 0.99)]);
        sheet.fields[1].alternatives = vec!["15".into()];
        let checked = with_total_check(&sheet, |_| None);
        assert_eq!(text(&checked, 1), "15");
        assert_eq!(confidences(&checked), [ADDS_UP, ADDS_UP, ADDS_UP]);
        // Read nowhere as 15: shown worked out from the total, still unsure.
        sheet.fields[1].alternatives.clear();
        let checked = with_total_check(&sheet, |_| None);
        assert_eq!(text(&checked, 1), "15");
        assert!(checked.fields[1].reading.as_ref().unwrap().confidence < SURE);
        assert_eq!(checked.fields[1].alternatives, ["5"]);
        // Not past the question's maximum.
        assert_eq!(text(&with_total_check(&sheet, |_| Some(12.0)), 1), "5");
        // Nor from an unsure total.
        let unsure_total = with_total(&[("10", 0.99), ("5", 0.4), ("25", 0.9)]);
        assert_eq!(text(&with_total_check(&unsure_total, |_| None), 1), "5");
    }

    #[test]
    fn scores_that_do_not_add_up_or_cannot_be_summed_stay_unsure() {
        for cells in [
            // A lost stroke: 15 read as 5.
            &[("10", 0.7), ("5", 0.3), ("25", 0.5)][..],
            // No total written.
            &[("10", 0.7), ("0", 0.3), ("", 0.5)],
            // A crossed-out correction is never taken on the sum alone.
            &[("10", 0.7), ("~5", 0.3), ("15", 0.5)],
        ] {
            let sheet = with_total(cells);
            assert_eq!(
                confidences(&with_total_check(&sheet, |_| None)),
                confidences(&sheet)
            );
        }
        let over = with_total(&[("26", 0.7), ("9", 0.3), ("35", 0.5)]);
        assert_eq!(
            confidences(&with_total_check(&over, |_| Some(20.0))),
            confidences(&over)
        );
        let mut straddling = with_total(&[("10", 0.7), ("15", 0.3), ("25", 0.5)]);
        straddling.fields[1].straddles = true;
        assert_eq!(
            confidences(&with_total_check(&straddling, |_| None)),
            confidences(&straddling)
        );
    }

    fn fused(readings: &[SheetReading]) -> Vec<(String, f32)> {
        fuse_readings(readings)
            .unwrap()
            .fields
            .into_iter()
            .map(|f| f.reading.unwrap())
            .map(|r| (r.text, r.confidence))
            .collect()
    }

    #[test]
    fn agreeing_frames_do_not_raise_the_confidence() {
        // The same ink misread twice is no surer: two frames at 0.7 stay 0.7
        // (compounded they would pass for 0.91).
        let result = fused(&[reading(&[("17", 0.7)]), reading(&[("17", 0.6)])]);
        assert_eq!(result[0].0, "17");
        assert!((result[0].1 - 0.7).abs() < 1e-6);
    }

    #[test]
    fn two_frames_outvote_one_and_disagreement_lowers_confidence() {
        let result = fused(&[
            reading(&[("17", 0.9)]),
            reading(&[("11", 0.95)]),
            reading(&[("17", 0.9)]),
        ]);
        assert_eq!(result[0].0, "17");
        // The surest agreeing frame, 0.9, but only 2 of 3 frames agree.
        assert!((result[0].1 - 0.6).abs() < 1e-6);
    }

    #[test]
    fn a_tie_goes_to_the_more_confident_text() {
        let result = fused(&[reading(&[("23", 0.6)]), reading(&[("28", 0.8)])]);
        assert_eq!(result[0].0, "28");
        assert!((result[0].1 - 0.4).abs() < 1e-6);
        assert!(fuse_readings(&[]).is_none());
    }
}

#[cfg(test)]
mod holds_more_tests {
    use super::holds_more;

    #[test]
    fn a_reading_that_lost_a_stroke_is_held_by_the_fuller_one() {
        assert!(holds_more("15", "5"));
        assert!(holds_more("7", ""));
        assert!(holds_more("14.5", "145"));
        assert!(!holds_more("5", "15"));
        assert!(!holds_more("15", "15"));
        assert!(!holds_more("19", "15"));
    }
}

//! Reading photographed sheets on the phone: the whole pipeline from photo to
//! per-PÇ results, with the cell crops the review screen shows.

use crate::api::exam::{info, ExamInfo};
use anyhow::{anyhow, Context};
use exam_application::instrumentation::NoopInstrumentation;
use exam_application::ports::analyzer::{
    AnalyzerError, DocumentPage, ExamDocumentAnalyzer, ExtractedField, RawScoreCandidate,
    StructuredPageExtraction,
};
use exam_application::roster::{RosterEntry, StudentRoster};
use exam_application::use_cases::{FinalizeExamSession, ProcessExamPage};
use exam_core::domain::{
    BoundingBox, Confidence, Exam, ExamSession, ModelVersion, OutcomeAllocationRule, QuestionId,
    ReviewIssue, ReviewReason, ScoreValue, SourceRegion, StudentNumber,
};
use exam_import::ImportedExam;
use exam_infrastructure::locator::HandwritingLocator;
use exam_infrastructure::persistence::InMemorySessionRepository;
use exam_infrastructure::recognition::CellRecognizer;
use exam_infrastructure::sheet::{
    source_region, SheetField, SheetReading, SheetTemplate, TemplateSheetAnalyzer,
};
use exam_infrastructure::vision::{warp_quad, Point};
use std::io::Cursor;
use std::sync::Mutex;

/// The handwriting locator (`experiments/locator`), built into the library:
/// 2 MB, and the app's Dart side does not need to know about it.
const HANDWRITING_LOCATOR: &[u8] = include_bytes!("../../../../models/handwriting-locator.onnx");

pub struct RosterStudent {
    pub number: String,
    pub name: String,
}

/// A maximum score the instructor entered for a question, e.g. `S3` = `25`.
pub struct MaximumScore {
    pub question: String,
    pub value: String,
}

pub struct CellResult {
    /// `Numara`, `S1`… or `Not`.
    pub field: String,
    /// What the recognizer read; `~` marks a crossed-out correction.
    pub text: String,
    /// The accepted number, if the text parses as one.
    pub value: Option<String>,
    pub confidence: f32,
    /// True when the application accepted `value` (confident enough and
    /// valid); otherwise it waits for the instructor.
    pub accepted: bool,
    /// Normalised `[x, y, width, height]` of the cell in the photo.
    pub region: Vec<f32>,
    /// The cell cut out of the photo (PNG), for the review screen; empty
    /// for a confirmed sheet.
    pub crop_png: Vec<u8>,
}

pub struct IssueResult {
    /// Stable key, e.g. `low_confidence`, `total_mismatch`, `roster_near_match`.
    pub reason: String,
    pub field: String,
    pub detail: Option<String>,
}

pub struct OutcomeResult {
    pub id: String,
    /// Points from the accepted scores of the questions mapped to this PÇ.
    pub earned: String,
    pub possible: String,
    pub percent: f64,
    /// False while some question of this PÇ has no accepted score yet; the
    /// numbers then cover only the accepted questions.
    pub complete: bool,
    /// False while the instructor has not given the maximum score of every
    /// question of this PÇ (it is not printed on the sheet): `earned` counts,
    /// `possible` is empty and `percent` is 0.
    pub maximum_known: bool,
}

pub struct SheetResult {
    pub sheet_id: String,
    /// False when the printed form was not recognised convincingly.
    pub page_found: bool,
    pub student_number: Option<String>,
    pub student_name: Option<String>,
    pub cells: Vec<CellResult>,
    pub issues: Vec<IssueResult>,
    pub outcomes: Vec<OutcomeResult>,
    pub requires_review: bool,
}

struct Precomputed(StructuredPageExtraction);

impl ExamDocumentAnalyzer for Precomputed {
    fn analyze(&self, _: &DocumentPage) -> Result<StructuredPageExtraction, AnalyzerError> {
        Ok(self.0.clone())
    }
}

#[flutter_rust_bridge::frb(opaque)]
pub struct ExamReader {
    pub(crate) analyzer: TemplateSheetAnalyzer,
    imported: ImportedExam,
    exam: Exam,
    /// Questions read with a stand-in maximum because the instructor has not
    /// entered theirs yet.
    unknown_maximums: Vec<QuestionId>,
    roster: Option<StudentRoster>,
    sessions: Mutex<InMemorySessionRepository>,
    pub(crate) live: Mutex<crate::live::LiveState>,
    /// Reads the course code and the exam kind in each sheet's header, so
    /// that a sheet of another course or exam is not taken for this exam's.
    /// `None` without the printed-text model or a known course or kind.
    header: Option<HeaderCheck>,
    /// The last photo or camera frame and what was found in it.
    pub(crate) last_seen: Mutex<Option<crate::diagnostics::Seen>>,
    /// Where camera frames are kept while a test recording runs.
    pub(crate) recording: Mutex<Option<crate::recording::Recording>>,
}

/// What one field of a sheet's header (the course code, the exam kind) says
/// about whether it is this exam's sheet.
pub(crate) enum HeaderSeen {
    Same,
    /// Another course or exam: what was read.
    Other(String),
}

struct HeaderCheck {
    text: exam_infrastructure::printed::PrintedTextReader,
    /// This exam's course code.
    code: Option<String>,
    /// This exam's kind, as the title parser names it (`Vize`, `Final`, …).
    kind: Option<String>,
}

/// What the reader saw in the last photo or camera frame, to share when a
/// sheet is not read as expected.
pub struct Diagnostic {
    /// The picture with the page (blue), the Soru-PÇ table (green) and every
    /// read cell (green, amber or red by confidence) drawn on it.
    pub image_png: Vec<u8>,
    /// Registration score and every reading with its confidence.
    pub report: String,
}

fn reason_key(reason: &ReviewReason) -> &'static str {
    match reason {
        ReviewReason::LowConfidence => "low_confidence",
        ReviewReason::ScoreExceedsMaximum => "score_exceeds_maximum",
        ReviewReason::UnknownQuestion => "unknown_question",
        ReviewReason::UnresolvedStudentIdentity => "unresolved_student_identity",
        ReviewReason::AmbiguousOutcomeMapping => "ambiguous_outcome_mapping",
        ReviewReason::AmbiguousCorrectedScore => "ambiguous_corrected_score",
        ReviewReason::InconsistentPageIdentity => "inconsistent_page_identity",
        ReviewReason::SourceRegionMismatch => "source_region_mismatch",
        ReviewReason::ConflictingQuestionScore => "conflicting_question_score",
        ReviewReason::InvalidCandidate => "invalid_candidate",
        ReviewReason::TotalMismatch => "total_mismatch",
        ReviewReason::BlankField => "blank_field",
        ReviewReason::RosterNearMatch => "roster_near_match",
    }
}

fn png(image: &image::RgbImage) -> anyhow::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    image.write_to(&mut Cursor::new(&mut bytes), image::ImageFormat::Png)?;
    Ok(bytes)
}

fn percent(earned: ScoreValue, possible: ScoreValue) -> f64 {
    if possible.micro_points() == 0 {
        0.0
    } else {
        100.0 * earned.micro_points() as f64 / possible.micro_points() as f64
    }
}

impl ExamReader {
    /// Builds a reader for one exam. `template_*`, `model_onnx`,
    /// `light_model_onnx` (the light-normalized model that reads first; empty
    /// for none) and `ocr_model`/`ocr_keys` (the printed-text reader that
    /// checks each sheet's course code; empty for no check) come from the
    /// app's assets, `exam_docx` from the instructor.
    // The app's assets come over the bridge as separate buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        template_json: String,
        template_png: Vec<u8>,
        model_onnx: Vec<u8>,
        light_model_onnx: Vec<u8>,
        ocr_model: Vec<u8>,
        ocr_keys: String,
        exam_docx: Vec<u8>,
        maximum_scores: Vec<MaximumScore>,
        roster: Vec<RosterStudent>,
    ) -> anyhow::Result<ExamReader> {
        let imported = ImportedExam::from_docx(&exam_docx)?;
        Self::build(
            template_json,
            template_png,
            model_onnx,
            light_model_onnx,
            ocr_model,
            ocr_keys,
            imported,
            maximum_scores,
            roster,
        )
    }

    /// Builds a reader for an exam recognised on the sheet itself (or any
    /// stored definition), with the maximum scores the instructor entered.
    // The app's assets come over the bridge as separate buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn from_definition(
        template_json: String,
        template_png: Vec<u8>,
        model_onnx: Vec<u8>,
        light_model_onnx: Vec<u8>,
        ocr_model: Vec<u8>,
        ocr_keys: String,
        definition: crate::api::definition::ExamDefinition,
        maximum_scores: Vec<MaximumScore>,
        roster: Vec<RosterStudent>,
    ) -> anyhow::Result<ExamReader> {
        let imported = definition.to_imported()?;
        Self::build(
            template_json,
            template_png,
            model_onnx,
            light_model_onnx,
            ocr_model,
            ocr_keys,
            imported,
            maximum_scores,
            roster,
        )
    }

    // The app's assets come over the bridge as separate buffers.
    #[allow(clippy::too_many_arguments)]
    fn build(
        template_json: String,
        template_png: Vec<u8>,
        model_onnx: Vec<u8>,
        light_model_onnx: Vec<u8>,
        ocr_model: Vec<u8>,
        ocr_keys: String,
        mut imported: ImportedExam,
        maximum_scores: Vec<MaximumScore>,
        roster: Vec<RosterStudent>,
    ) -> anyhow::Result<ExamReader> {
        for entry in &maximum_scores {
            let id = QuestionId::new(&entry.question).map_err(|e| anyhow!("{e}"))?;
            let value = ScoreValue::from_decimal(&entry.value.replace(',', "."))
                .map_err(|e| anyhow!("{}: {e}", entry.question))?;
            imported = imported.with_maximum_score(&id, value);
        }
        // Scores are read and summed per PÇ before the maximum scores are
        // known; a stand-in lets the sheet be read (and checked against the
        // total) in the meantime.
        let unknown_maximums: Vec<QuestionId> = imported
            .questions
            .iter()
            .filter(|q| q.maximum_score.is_none())
            .map(|q| q.id.clone())
            .collect();
        let stand_in = ScoreValue::from_decimal(STAND_IN_MAXIMUM).map_err(|e| anyhow!("{e}"))?;
        let readable = unknown_maximums.iter().fold(imported.clone(), |exam, id| {
            exam.with_maximum_score(id, stand_in)
        });
        let exam_id = imported
            .metadata
            .course_code
            .clone()
            .unwrap_or_else(|| "exam".to_owned());
        let exam = readable
            .to_exam(
                &exam_id,
                imported.metadata.course.as_deref().unwrap_or("Sınav"),
            )
            .map_err(|e| anyhow!("{e}"))?;
        let template =
            SheetTemplate::from_bytes(&template_json, &template_png).map_err(|e| anyhow!("{e}"))?;
        let mut recognizer = CellRecognizer::from_bytes(&model_onnx).map_err(|e| anyhow!("{e}"))?;
        if !light_model_onnx.is_empty() {
            recognizer = recognizer.with_light_model(
                CellRecognizer::from_bytes(&light_model_onnx).map_err(|e| anyhow!("{e}"))?,
            );
        }
        let analyzer = TemplateSheetAnalyzer::for_imported_exam(
            template,
            recognizer,
            &readable,
            ModelVersion::new(MODEL_NAME, MODEL_REVISION).map_err(|e| anyhow!("{e}"))?,
        )
        .map_err(|e| anyhow!("{e}"))?
        .with_locator(
            HandwritingLocator::from_bytes(HANDWRITING_LOCATOR).map_err(|e| anyhow!("{e}"))?,
        );
        let roster = if roster.is_empty() {
            None
        } else {
            Some(
                StudentRoster::new(
                    roster
                        .into_iter()
                        .map(|s| {
                            Ok(RosterEntry {
                                number: StudentNumber::new(s.number).map_err(|e| anyhow!("{e}"))?,
                                name: s.name,
                            })
                        })
                        .collect::<anyhow::Result<Vec<_>>>()?,
                )
                .map_err(|e| anyhow!("{e}"))?,
            )
        };
        let code = imported.metadata.course_code.clone();
        let kind = imported
            .metadata
            .exam_kind
            .as_deref()
            .and_then(|k| exam_infrastructure::detect::parse_title(k).kind);
        let header = if ocr_model.is_empty() || (code.is_none() && kind.is_none()) {
            None
        } else {
            Some(HeaderCheck {
                text: exam_infrastructure::printed::PrintedTextReader::from_bytes(
                    ocr_model, &ocr_keys,
                )
                .map_err(|e| anyhow!("{e}"))?,
                code,
                kind,
            })
        };
        Ok(ExamReader {
            header,
            analyzer,
            imported,
            exam,
            unknown_maximums,
            roster,
            sessions: Mutex::new(InMemorySessionRepository::default()),
            live: Mutex::new(crate::live::LiveState::default()),
            last_seen: Mutex::new(None),
            recording: Mutex::new(None),
        })
    }

    #[flutter_rust_bridge::frb(sync)]
    pub fn exam_info(&self) -> ExamInfo {
        info(&self.imported)
    }

    /// Reads one photographed sheet. Scanning the same `sheet_id` again
    /// replaces the earlier reading.
    pub fn process_photo(&self, sheet_id: String, photo: Vec<u8>) -> anyhow::Result<SheetResult> {
        let rgb = decode_photo(&photo).context("fotoğraf okunamadı")?;
        let sheet = self.analyzer.read_sheet(&rgb).map_err(|e| anyhow!("{e}"))?;
        let located = exam_infrastructure::sheet::Located {
            page_quad: sheet.page_quad,
            registration_score: sheet.registration_score,
            tracked: false,
        };
        let result = match (self.course_on(&rgb, &located), self.kind_on(&rgb, &located)) {
            (Some(HeaderSeen::Other(code)), _) => Err(anyhow!(
                "Bu kâğıt başka bir derse ait ({code}); bu sınav {} dersinin.",
                self.header
                    .as_ref()
                    .and_then(|h| h.code.as_deref())
                    .unwrap_or("")
            )),
            (_, Some(HeaderSeen::Other(kind))) => Err(anyhow!(
                "Bu kâğıt başka bir sınava ait ({kind}); bu sınav {}.",
                self.header
                    .as_ref()
                    .and_then(|h| h.kind.as_deref())
                    .unwrap_or("")
            )),
            (course, kind) => self
                .sheet_result(sheet_id, &rgb, &sheet, true)
                .map(|mut result| {
                    // A header that does not read is no proof the sheet is
                    // this exam's.
                    let seen = |checks: bool, seen: &Option<HeaderSeen>| {
                        !checks || matches!(seen, Some(HeaderSeen::Same))
                    };
                    for (missing, field) in [
                        (!seen(self.checks_course(), &course), "course code"),
                        (!seen(self.checks_kind(), &kind), "exam kind"),
                    ] {
                        if missing {
                            result.issues.push(IssueResult {
                                reason: "header_unverified".to_owned(),
                                field: field.to_owned(),
                                detail: None,
                            });
                            result.requires_review = true;
                        }
                    }
                    result
                }),
        };
        self.remember(crate::diagnostics::Seen {
            source: "fotoğraf",
            page_quad: Some(sheet.page_quad),
            registration_score: sheet.registration_score,
            table: self.analyzer.table_outline(&located),
            reading: Some(sheet),
            image: rgb,
        });
        result
    }

    /// The course code printed on a located sheet, compared with this exam's.
    /// `None` when there is no check or no code reads.
    pub(crate) fn course_on(
        &self,
        rgb: &image::RgbImage,
        located: &exam_infrastructure::sheet::Located,
    ) -> Option<HeaderSeen> {
        let check = self.header.as_ref()?;
        let expected = check.code.as_deref()?;
        let read = exam_infrastructure::detect::read_course_code(
            self.analyzer.template(),
            &check.text,
            rgb,
            located,
        )?;
        match exam_infrastructure::detect::same_course(expected, &read)? {
            true => Some(HeaderSeen::Same),
            false => Some(HeaderSeen::Other(read)),
        }
    }

    /// The exam kind printed on a located sheet, compared with this exam's.
    /// `None` when there is no check or no kind reads.
    pub(crate) fn kind_on(
        &self,
        rgb: &image::RgbImage,
        located: &exam_infrastructure::sheet::Located,
    ) -> Option<HeaderSeen> {
        let check = self.header.as_ref()?;
        let expected = check.kind.as_deref()?;
        let read = exam_infrastructure::detect::read_exam_kind(
            self.analyzer.template(),
            &check.text,
            rgb,
            located,
        )?;
        Some(if read == expected {
            HeaderSeen::Same
        } else {
            HeaderSeen::Other(read)
        })
    }

    pub(crate) fn checks_course(&self) -> bool {
        self.header.as_ref().is_some_and(|h| h.code.is_some())
    }

    pub(crate) fn has_roster(&self) -> bool {
        self.roster.is_some()
    }

    pub(crate) fn checks_kind(&self) -> bool {
        self.header.as_ref().is_some_and(|h| h.kind.is_some())
    }

    pub(crate) fn remember(&self, seen: crate::diagnostics::Seen) {
        if let Ok(mut last) = self.last_seen.lock() {
            *last = Some(seen);
        }
    }

    /// What was seen in the last photo or camera frame: the picture with the
    /// located page, table and cells drawn on it, and a text report. `None`
    /// before anything was read.
    pub fn last_diagnostic(&self) -> anyhow::Result<Option<Diagnostic>> {
        let last = self
            .last_seen
            .lock()
            .map_err(|_| anyhow!("diagnostics are poisoned"))?;
        let Some(seen) = last.as_ref() else {
            return Ok(None);
        };
        Ok(Some(Diagnostic {
            image_png: png(&crate::diagnostics::annotated(seen))?,
            report: crate::diagnostics::report(seen, MODEL_NAME),
        }))
    }

    /// The result for a sheet read from `rgb` (a photo or a camera frame),
    /// validated by the application. Cell crops are cut out only when
    /// `with_crops` is set, since encoding them takes time.
    pub(crate) fn sheet_result(
        &self,
        sheet_id: String,
        rgb: &image::RgbImage,
        sheet: &SheetReading,
        with_crops: bool,
    ) -> anyhow::Result<SheetResult> {
        // Scores that add up to the total written beside them are sure.
        let template = self.analyzer.template();
        let maximum = |index: usize| -> Option<f64> {
            let id = QuestionId::new(&template.questions.get(index)?.printed_id).ok()?;
            self.exam
                .questions
                .get(&id)?
                .maximum_score
                .to_string()
                .parse()
                .ok()
        };
        let checked = exam_infrastructure::sheet::with_total_check(sheet, maximum);
        let sheet = &checked;
        let extraction = self.analyzer.extraction(0, sheet);

        let mut cells = Vec::new();
        for field in &sheet.fields {
            let Some(reading) = &field.reading else {
                continue;
            };
            let label = match field.field {
                SheetField::StudentNumber => NUMBER_FIELD.to_owned(),
                SheetField::Score(index) => extraction.questions[index]
                    .id
                    .raw_text
                    .clone()
                    .unwrap_or_default(),
                SheetField::DeclaredTotal => TOTAL_FIELD.to_owned(),
                SheetField::StudentName => continue,
            };
            let value = match field.field {
                SheetField::Score(index) => extraction.questions[index]
                    .score
                    .as_ref()
                    .and_then(|s| s.earned.candidate)
                    .map(|v| v.to_string()),
                SheetField::DeclaredTotal => extraction
                    .declared_total
                    .as_ref()
                    .and_then(|t| t.candidate)
                    .map(|v| v.to_string()),
                _ => (!reading.is_blank()).then(|| reading.value_text()),
            };
            let top = (field.quad[1].x - field.quad[0].x).hypot(field.quad[1].y - field.quad[0].y);
            let side = (field.quad[3].x - field.quad[0].x).hypot(field.quad[3].y - field.quad[0].y);
            let width = ((96.0 * top / side.max(1.0)).round() as u32).clamp(16, 1200);
            let region = source_region(0, &field.quad, sheet.width, sheet.height)
                .map(|r| vec![r.bounds.x, r.bounds.y, r.bounds.width, r.bounds.height])
                .unwrap_or_default();
            cells.push(CellResult {
                field: label,
                text: reading.text.clone(),
                value,
                confidence: reading.confidence,
                accepted: false,
                region,
                crop_png: if with_crops {
                    png(&warp_quad(rgb, &field.quad, width, 96))?
                } else {
                    Vec::new()
                },
            });
        }
        let mut result = self.evaluate(sheet_id, sheet.page_found, &extraction, cells)?;
        // Numbers of two printed columns in one question's: the sheet has more
        // question columns than the exam, which is another exam's or was set
        // up wrong ("10" and "15" read as "1015").
        if sheet.fields.iter().any(|f| f.straddles) {
            result.requires_review = true;
            result.issues.push(IssueResult {
                reason: "column_count".to_owned(),
                field: "table".to_owned(),
                detail: None,
            });
        }
        Ok(result)
    }

    /// Reads one frame of the live camera preview. Call it for frame after
    /// frame (skipping frames while a call is running): it follows the sheet,
    /// combines the readings of consecutive frames and reports `Saved` with the
    /// result once, as soon as the sheet is read reliably. The next sheet is
    /// read when it comes into view.
    pub fn scan_frame(
        &self,
        frame: crate::api::camera::CameraFrame,
    ) -> anyhow::Result<crate::api::camera::ScanUpdate> {
        crate::live::scan(self, frame)
    }

    /// Keeps every camera frame scanned from now on in `dir`, with what it led
    /// to, for a test recording on real sheets (see `recording.rs`).
    pub fn start_recording(&self, dir: String) -> anyhow::Result<()> {
        let recording = crate::recording::Recording::start(std::path::Path::new(&dir))?;
        *self
            .recording
            .lock()
            .map_err(|_| anyhow!("recording is poisoned"))? = Some(recording);
        Ok(())
    }

    #[flutter_rust_bridge::frb(sync)]
    pub fn stop_recording(&self) {
        if let Ok(mut recording) = self.recording.lock() {
            *recording = None;
        }
    }

    /// Forgets the sheet being scanned and the last saved one, e.g. when the
    /// scanning screen is opened again.
    #[flutter_rust_bridge::frb(sync)]
    pub fn reset_scan(&self) {
        if let Ok(mut state) = self.live.lock() {
            *state = crate::live::LiveState::default();
        }
    }

    /// Re-evaluates a sheet with the values the instructor checked or
    /// corrected. They count as verified (full confidence); validation still
    /// applies, so e.g. a total that does not add up is reported again.
    /// `values` carries every field of the sheet with the region it was read
    /// from; crops are not returned again.
    pub fn confirm_sheet(
        &self,
        sheet_id: String,
        values: Vec<FieldValue>,
    ) -> anyhow::Result<SheetResult> {
        let blank = SheetReading {
            width: 1,
            height: 1,
            page_found: true,
            registration_score: 1.0,
            page_quad: [Point::new(0.0, 0.0); 4],
            fields: Vec::new(),
        };
        let mut extraction = self.analyzer.extraction(0, &blank);
        let mut cells = Vec::new();
        for entry in &values {
            let value = entry
                .value
                .as_deref()
                .map(|v| v.trim().replace(',', "."))
                .filter(|v| !v.is_empty());
            let region = region_from(&entry.region);
            let field = |candidate| verified(candidate, value.clone(), region.clone());
            let score_field = |v: &String| {
                verified(
                    ScoreValue::from_decimal(v).ok(),
                    value.clone(),
                    region.clone(),
                )
            };
            if entry.field == NUMBER_FIELD {
                extraction
                    .student
                    .as_mut()
                    .expect("student field")
                    .student_number = field(value.clone());
            } else if entry.field == TOTAL_FIELD {
                extraction.declared_total = value.as_ref().map(score_field);
            } else {
                let id = QuestionId::new(&entry.field).map_err(|e| anyhow!("{e}"))?;
                let question = extraction
                    .questions
                    .iter_mut()
                    .find(|q| q.id.candidate.as_ref() == Some(&id))
                    .ok_or_else(|| anyhow!("{} bu sınavda yok", entry.field))?;
                question.score = value.as_ref().map(|v| RawScoreCandidate {
                    earned: score_field(v),
                    maximum: None,
                });
            }
            if value.is_none() {
                extraction.review_issues.push(ReviewIssue::new(
                    ReviewReason::BlankField,
                    if entry.field == NUMBER_FIELD {
                        "student number".to_owned()
                    } else if entry.field == TOTAL_FIELD {
                        "declared total".to_owned()
                    } else {
                        format!(
                            "question {} score",
                            QuestionId::new(&entry.field).map_err(|e| anyhow!("{e}"))?
                        )
                    },
                    None,
                    region.clone(),
                ));
            }
            cells.push(CellResult {
                field: entry.field.clone(),
                text: value.clone().unwrap_or_default(),
                value,
                confidence: 1.0,
                accepted: false,
                region: entry.region.clone(),
                crop_png: Vec::new(),
            });
        }
        self.evaluate(sheet_id, true, &extraction, cells)
    }

    /// Runs the application use cases on an extraction and reports the result.
    fn evaluate(
        &self,
        sheet_id: String,
        page_found: bool,
        extraction: &StructuredPageExtraction,
        mut cells: Vec<CellResult>,
    ) -> anyhow::Result<SheetResult> {
        let mut repository = self
            .sessions
            .lock()
            .map_err(|_| anyhow!("session store is poisoned"))?;
        let mut session = ExamSession::new(&sheet_id, Some(1))
            .map_err(|e| anyhow!("{e}"))?
            .with_allocation_rule(OutcomeAllocationRule::UnweightedOutcomesGetFullWeight);
        session
            .merge_exam_discoveries(self.exam.clone())
            .map_err(|e| anyhow!("{e}"))?;
        repository.insert(session);

        let precomputed = Precomputed(extraction.clone());
        let instrumentation = NoopInstrumentation;
        let mut use_case = ProcessExamPage::with_recognition_policy(
            &precomputed,
            &mut *repository,
            &instrumentation,
            exam_infrastructure::recognition::recognition_policy(),
        );
        if let Some(roster) = &self.roster {
            use_case = use_case.with_roster(roster);
        }
        let page = use_case.execute(&sheet_id, DocumentPage::new(0, vec![1]));
        let finalized = FinalizeExamSession::new(&*repository)
            .execute(&sheet_id)
            .map_err(|e| anyhow!("{e}"))?;
        let session = repository
            .remove(&sheet_id)
            .ok_or_else(|| anyhow!("session disappeared"))?;
        drop(repository);

        let parse =
            |v: &Option<String>| v.as_deref().and_then(|v| ScoreValue::from_decimal(v).ok());
        for cell in &mut cells {
            // A blank cell is never accepted: a missing total would skip the
            // sum check.
            cell.accepted = cell.value.is_some()
                && if cell.field == NUMBER_FIELD {
                    session.student().map(|s| s.number.as_str()) == cell.value.as_deref()
                } else if cell.field == TOTAL_FIELD {
                    page.as_ref()
                        .ok()
                        .and_then(|p| p.declared_total.as_ref())
                        .map(|t| t.value)
                        == parse(&cell.value)
                } else {
                    QuestionId::new(&cell.field).ok().is_some_and(|id| {
                        session
                            .canonical_question_results()
                            .get(&id)
                            .and_then(|r| r.score)
                            .map(|s| s.value())
                            == parse(&cell.value)
                    }) && cell.value.is_some()
                };
        }

        let mut issues: Vec<IssueResult> = match &page {
            Ok(page) => page
                .review_issues
                .iter()
                .map(|issue| IssueResult {
                    reason: reason_key(&issue.reason).to_owned(),
                    field: issue.field.clone(),
                    detail: issue.candidate.clone(),
                })
                .collect(),
            Err(error) => vec![IssueResult {
                reason: "page_failed".to_owned(),
                field: "page".to_owned(),
                detail: Some(error.to_string()),
            }],
        };
        if session.student().is_none()
            && !issues
                .iter()
                .any(|i| i.reason == "unresolved_student_identity")
        {
            issues.push(IssueResult {
                reason: "unresolved_student_identity".to_owned(),
                field: "student identity".to_owned(),
                detail: None,
            });
        }
        // İnönü student numbers have 11 digits: a shorter or longer one was
        // cut off or read with a digit too many, however certain each digit.
        let mut requires_review = finalized.requires_review;
        if let Some(number) = session.student().map(|s| s.number.as_str()) {
            if number.len() != STUDENT_NUMBER_DIGITS {
                requires_review = true;
                issues.push(IssueResult {
                    reason: "student_number_length".to_owned(),
                    field: "student number".to_owned(),
                    detail: Some(number.to_owned()),
                });
            }
        }

        Ok(SheetResult {
            sheet_id,
            page_found,
            student_number: session.student().map(|s| s.number.as_str().to_owned()),
            student_name: session.student().map(|s| s.name.clone()),
            cells,
            issues,
            // Every PÇ of the exam is listed, also those still waiting for a
            // score, so the instructor sees what is missing.
            outcomes: self
                .exam
                .learning_outcomes
                .keys()
                .map(|id| {
                    let accepted = finalized.learning_outcomes.get(id);
                    let (earned, possible) = accepted
                        .map(|o| (o.earned_score, o.possible_score))
                        .unwrap_or((ScoreValue::ZERO, ScoreValue::ZERO));
                    let questions = || {
                        self.exam
                            .questions
                            .values()
                            .filter(|q| q.outcome_allocations.iter().any(|a| &a.outcome_id == id))
                    };
                    let maximum_known = questions().all(|q| !self.unknown_maximums.contains(&q.id));
                    let complete = questions().all(|q| {
                        session
                            .canonical_question_results()
                            .get(&q.id)
                            .is_some_and(|r| r.score.is_some())
                    });
                    OutcomeResult {
                        id: id.as_str().to_owned(),
                        earned: earned.to_string(),
                        possible: if maximum_known {
                            possible.to_string()
                        } else {
                            String::new()
                        },
                        percent: if maximum_known {
                            percent(earned, possible)
                        } else {
                            0.0
                        },
                        complete,
                        maximum_known,
                    }
                })
                .collect(),
            requires_review,
        })
    }

    /// An Excel workbook for the exam: one row per sheet, the class result per
    /// PÇ and per question, and the exam details.
    pub fn export_excel(&self, sheets: Vec<ReportSheet>) -> anyhow::Result<Vec<u8>> {
        crate::report::workbook(&self.imported, &self.exam, &sheets)
    }
}

/// A checked value of one field, e.g. `S2` = `17.5`, with the normalised
/// region `[x, y, width, height]` it was read from.
pub struct FieldValue {
    pub field: String,
    pub value: Option<String>,
    pub region: Vec<f32>,
}

/// One saved sheet as it goes into the Excel report.
pub struct ReportSheet {
    pub student_number: Option<String>,
    pub student_name: Option<String>,
    /// Final value per field (`S1`…, `Not`); for an unconfirmed sheet pass
    /// only the values the application accepted.
    pub values: Vec<FieldValue>,
    pub outcomes: Vec<OutcomeResult>,
    /// True once the instructor confirmed the sheet.
    pub confirmed: bool,
}

/// A photo as the camera meant it: phones store a turned photo with the
/// turn written beside it (EXIF), not applied.
pub(crate) fn decode_photo(bytes: &[u8]) -> anyhow::Result<image::RgbImage> {
    use image::ImageDecoder;
    let mut decoder = image::ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()?
        .into_decoder()?;
    let orientation = decoder
        .orientation()
        .unwrap_or(image::metadata::Orientation::NoTransforms);
    let mut photo = image::DynamicImage::from_decoder(decoder)?;
    photo.apply_orientation(orientation);
    Ok(photo.to_rgb8())
}

/// Maximum used for a question until the instructor enters its own; high
/// enough not to refuse any score written on a sheet.
const STAND_IN_MAXIMUM: &str = "100";
/// The recognizer models the app ships: the light-normalized digit-crnn-v5b
/// reads every cell, digit-crnn-v4 the clean ones v5b is unsure of.
const MODEL_NAME: &str = "digit-crnn-v4+v5b";
const MODEL_REVISION: &str = "5";

pub(crate) const NUMBER_FIELD: &str = "Numara";
/// The digits of an İnönü student number.
const STUDENT_NUMBER_DIGITS: usize = 11;
pub(crate) const TOTAL_FIELD: &str = "Not";

/// A field value the instructor checked: full confidence.
fn verified<T>(
    candidate: Option<T>,
    raw: Option<String>,
    region: Option<SourceRegion>,
) -> ExtractedField<T> {
    ExtractedField::new(candidate, raw, Confidence::new(1.0).ok(), region)
}

fn region_from(values: &[f32]) -> Option<SourceRegion> {
    let [x, y, width, height] = values else {
        return None;
    };
    BoundingBox::new(*x, *y, *width, *height)
        .ok()
        .map(|bounds| SourceRegion::new(0, bounds))
}

/// A file packed with a test recording, e.g. the checked values.
pub struct RecordingFile {
    pub name: String,
    pub content: Vec<u8>,
}

/// The test recording in `dir` and `extra` files packed in one zip next to
/// it; returns the zip's path.
pub fn pack_recording(dir: String, extra: Vec<RecordingFile>) -> anyhow::Result<String> {
    let extra: Vec<(String, Vec<u8>)> = extra.into_iter().map(|f| (f.name, f.content)).collect();
    let zip = crate::recording::pack(std::path::Path::new(&dir), &extra)?;
    Ok(zip.to_string_lossy().into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn repo(path: &str) -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(path)
    }

    #[test]
    fn a_photo_goes_through_the_bridge_to_outcome_results() {
        let read = |p: &str| std::fs::read(repo(p)).unwrap();
        let labels = std::fs::read_to_string(repo(
            "crates/exam_infrastructure/tests/fixtures/sheets/labels.jsonl",
        ))
        .unwrap();
        let first = labels.lines().next().unwrap();
        let number = first
            .split("\"number\": \"")
            .nth(1)
            .unwrap()
            .split('"')
            .next()
            .unwrap();
        let reader = ExamReader::new(
            String::from_utf8(read("tools/synthetic/templates/inonu-final-a.json")).unwrap(),
            read("tools/synthetic/templates/inonu-final-a.png"),
            read("models/digit-crnn-v4.onnx"),
            read("models/digit-crnn-v5b.onnx"),
            Vec::new(),
            String::new(),
            read("tools/synthetic/templates/inonu-final-a.docx"),
            vec![
                MaximumScore {
                    question: "S3".into(),
                    value: "25".into(),
                },
                MaximumScore {
                    question: "S4".into(),
                    value: "25".into(),
                },
            ],
            vec![RosterStudent {
                number: number.to_owned(),
                name: "Test Öğrenci".into(),
            }],
        )
        .unwrap();
        assert!(reader.exam_info().ready);
        let result = reader
            .process_photo(
                "sheet-1".into(),
                read("crates/exam_infrastructure/tests/fixtures/sheets/images/syn-900-00000.jpg"),
            )
            .unwrap();
        assert!(result.page_found);
        assert_eq!(result.cells.len(), 6); // number, four scores, total
        assert!(result
            .cells
            .iter()
            .all(|c| c.crop_png.starts_with(b"\x89PNG")));
        let outcomes: Vec<&str> = result.outcomes.iter().map(|o| o.id.as_str()).collect();
        assert!(!outcomes.is_empty() && outcomes.iter().all(|o| ["PÇ1", "PÇ2", "PÇ3"].contains(o)));
        assert!(result
            .outcomes
            .iter()
            .all(|o| (0.0..=100.0).contains(&o.percent)));
    }

    fn sample_reader(number: &str) -> ExamReader {
        let read = |p: &str| std::fs::read(repo(p)).unwrap();
        ExamReader::new(
            String::from_utf8(read("tools/synthetic/templates/inonu-final-a.json")).unwrap(),
            read("tools/synthetic/templates/inonu-final-a.png"),
            read("models/digit-crnn-v4.onnx"),
            read("models/digit-crnn-v5b.onnx"),
            Vec::new(),
            String::new(),
            read("tools/synthetic/templates/inonu-final-a.docx"),
            vec![
                MaximumScore {
                    question: "S3".into(),
                    value: "25".into(),
                },
                MaximumScore {
                    question: "S4".into(),
                    value: "25".into(),
                },
            ],
            vec![RosterStudent {
                number: number.into(),
                name: "Zeynep Demir".into(),
            }],
        )
        .unwrap()
    }

    fn confirmed(result: &SheetResult, overrides: &[(&str, &str)]) -> Vec<FieldValue> {
        result
            .cells
            .iter()
            .map(|cell| FieldValue {
                field: cell.field.clone(),
                value: overrides
                    .iter()
                    .find(|(f, _)| *f == cell.field)
                    .map(|(_, v)| (*v).to_owned())
                    .or_else(|| cell.value.clone()),
                region: cell.region.clone(),
            })
            .collect()
    }

    #[test]
    fn corrected_values_become_final_results() {
        let read = |p: &str| std::fs::read(repo(p)).unwrap();
        let reader = sample_reader("04451095728");
        let photo =
            read("crates/exam_infrastructure/tests/fixtures/sheets/images/syn-900-00001.jpg");
        let first = reader.process_photo("s".into(), photo).unwrap();
        assert!(first.cells.iter().all(|c| c.region.len() == 4));
        // The true values of this synthetic sheet.
        let truth = [
            ("Numara", "04451095728"),
            ("S1", "13"),
            ("S2", "23"),
            ("S3", "23"),
            ("S4", "11"),
            ("Not", "70"),
        ];
        let result = reader
            .confirm_sheet("s".into(), confirmed(&first, &truth))
            .unwrap();
        assert!(
            result.issues.is_empty(),
            "{:?}",
            result.issues.iter().map(|i| &i.reason).collect::<Vec<_>>()
        );
        assert!(!result.requires_review);
        assert_eq!(result.student_name.as_deref(), Some("Zeynep Demir"));
        let pc1 = result.outcomes.iter().find(|o| o.id == "PÇ1").unwrap();
        assert!(pc1.complete);
        assert_eq!((pc1.earned.as_str(), pc1.possible.as_str()), ("23", "30"));
        assert!(result.outcomes.iter().all(|o| o.complete));
        assert!(result
            .cells
            .iter()
            .all(|c| c.confidence == 1.0 && c.crop_png.is_empty()));

        // The instructor's own arithmetic on paper is still checked.
        let wrong_total = reader
            .confirm_sheet(
                "s".into(),
                confirmed(&first, &[("S4", "11"), ("Not", "75")]),
            )
            .unwrap();
        assert!(wrong_total
            .issues
            .iter()
            .any(|i| i.reason == "total_mismatch"));
        assert!(wrong_total.requires_review);

        // A score above the question maximum is refused.
        let too_high = reader
            .confirm_sheet("s".into(), confirmed(&first, &[("S1", "21")]))
            .unwrap();
        assert!(too_high
            .issues
            .iter()
            .any(|i| i.reason == "score_exceeds_maximum"));

        let report = reader
            .export_excel(vec![ReportSheet {
                student_number: result.student_number.clone(),
                student_name: result.student_name.clone(),
                values: confirmed(&result, &[]),
                outcomes: result.outcomes,
                confirmed: true,
            }])
            .unwrap();
        assert!(report.starts_with(b"PK"), "xlsx files are zip archives");
        assert!(report.len() > 4_000);
    }

    /// Writes a sample report for manual inspection:
    /// `SAMPLE_REPORT=out.xlsx cargo test -p rust_lib_sinav_okuyucu -- --ignored`.
    #[test]
    #[ignore]
    fn write_sample_report() {
        let Ok(path) = std::env::var("SAMPLE_REPORT") else {
            return;
        };
        let read = |p: &str| std::fs::read(repo(p)).unwrap();
        let reader = sample_reader("04451095728");
        let mut sheets = Vec::new();
        for (i, name) in ["syn-900-00000", "syn-900-00001", "syn-900-00002"]
            .iter()
            .enumerate()
        {
            let photo = read(&format!(
                "crates/exam_infrastructure/tests/fixtures/sheets/images/{name}.jpg"
            ));
            let result = reader.process_photo(format!("s{i}"), photo).unwrap();
            sheets.push(ReportSheet {
                student_number: result.student_number.clone(),
                student_name: result.student_name.clone(),
                values: result
                    .cells
                    .iter()
                    .map(|c| FieldValue {
                        field: c.field.clone(),
                        value: c.accepted.then(|| c.value.clone()).flatten(),
                        region: c.region.clone(),
                    })
                    .collect(),
                outcomes: result.outcomes,
                confirmed: false,
            });
        }
        std::fs::write(path, reader.export_excel(sheets).unwrap()).unwrap();
    }

    #[test]
    fn a_question_with_several_outcomes_counts_in_full_towards_each() {
        let read = |p: &str| std::fs::read(repo(p)).unwrap();
        let imported =
            ImportedExam::from_docx(&read("tools/synthetic/templates/inonu-final-a.docx")).unwrap();
        let mut definition = crate::api::definition::ExamDefinition::from_imported(&imported);
        // The sample prints (S3)-PÇ3; this exam relates S3 to PÇ1 and PÇ3.
        let s3 = definition
            .questions
            .iter_mut()
            .find(|q| q.printed_id == "S3")
            .unwrap();
        s3.outcomes = vec!["PÇ1".into(), "PÇ3".into()];
        let reader = ExamReader::from_definition(
            String::from_utf8(read("tools/synthetic/templates/inonu-final-a.json")).unwrap(),
            read("tools/synthetic/templates/inonu-final-a.png"),
            read("models/digit-crnn-v4.onnx"),
            read("models/digit-crnn-v5b.onnx"),
            Vec::new(),
            String::new(),
            definition,
            ["S3", "S4"]
                .map(|q| MaximumScore {
                    question: q.into(),
                    value: "25".into(),
                })
                .into(),
            vec![RosterStudent {
                number: "04451095728".into(),
                name: "Zeynep Demir".into(),
            }],
        )
        .unwrap();
        let photo =
            read("crates/exam_infrastructure/tests/fixtures/sheets/images/syn-900-00001.jpg");
        let first = reader.process_photo("s".into(), photo).unwrap();
        let truth = [
            ("Numara", "04451095728"),
            ("S1", "13"),
            ("S2", "23"),
            ("S3", "23"),
            ("S4", "11"),
            ("Not", "70"),
        ];
        let result = reader
            .confirm_sheet("s".into(), confirmed(&first, &truth))
            .unwrap();
        assert!(
            result.issues.is_empty(),
            "{:?}",
            result.issues.iter().map(|i| &i.reason).collect::<Vec<_>>()
        );
        assert!(!result.requires_review);
        let outcome = |id: &str| {
            let o = result.outcomes.iter().find(|o| o.id == id).unwrap();
            assert!(o.complete, "{id}");
            (o.earned.clone(), o.possible.clone())
        };
        // PÇ1: S2 (23/30) and all of S3 (23/25); PÇ3: all of S3 as well.
        assert_eq!(outcome("PÇ1"), ("46".into(), "55".into()));
        assert_eq!(outcome("PÇ3"), ("23".into(), "25".into()));
        assert_eq!(outcome("PÇ2"), ("24".into(), "45".into()));
    }

    #[test]
    fn an_exam_with_missing_points_is_read_and_still_asks_for_them() {
        let read = |p: &str| std::fs::read(repo(p)).unwrap();
        let reader = ExamReader::new(
            String::from_utf8(read("tools/synthetic/templates/inonu-final-a.json")).unwrap(),
            read("tools/synthetic/templates/inonu-final-a.png"),
            read("models/digit-crnn-v4.onnx"),
            read("models/digit-crnn-v5b.onnx"),
            Vec::new(),
            String::new(),
            read("tools/synthetic/templates/inonu-final-a.docx"),
            Vec::new(),
            Vec::new(),
        )
        .unwrap();
        // The Word file gives S1 and S2; S3 and S4 are still to be entered.
        assert!(!reader.exam_info().ready);
    }
}

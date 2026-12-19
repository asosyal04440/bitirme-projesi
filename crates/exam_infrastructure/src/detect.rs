//! Recognising the exam from the sheet itself, without its Word file.
//!
//! The form is a university standard, but where it prints its `Soru-PÇ` table
//! and how many cells that table has differ between courses: the table's rows
//! and cells are found on the sheet itself, from its printed lines, and only
//! the header is taken from the template. The printed texts are then read with
//! [`PrintedTextReader`]: the PÇ of each question (`(S1)-PÇ2`, or `(S3,S4)-PÇ3`
//! when one PÇ covers two questions), the course (`BİLM374-2022-YAPAY ZEKA`),
//! the exam kind and term from the title, and the group. Maximum scores are not
//! on the table (they are in the question texts) and are left to the
//! instructor.

use crate::printed::PrintedTextReader;
use crate::recognition::RecognitionError;
use crate::sheet::{Located, SheetTemplate, TableRows};
use crate::vision::{warp_quad, Point, Rect};
use exam_core::domain::{LearningOutcomeId, QuestionId};
use exam_import::{ColumnSpan, ExamMetadata, ImportWarning, ImportedExam, ImportedQuestion};
use image::RgbImage;

/// Output pixels per template pixel when the table band is sampled.
const BAND_SCALE: f64 = 3.0;
/// A sample is ink when it is this much darker than the paper; printed table
/// lines in a phone photo are grey rather than black.
const DARK: f32 = 0.82;
/// Spread of a pixel's channels, against its brightest, above which it is
/// handwriting in colour rather than print.
const INK_COLOUR: f32 = 0.3;
/// A sample is (faint) ink when it is this much darker than the paper.
const FAINT: f32 = 0.92;
/// Samples around a coloured pixel that are taken for ink too.
const INK_REACH: usize = 2;
/// Share of the two table rows a column must be dark in to be a printed line
/// (handwritten digits cover far less of it).
const LINE_COVERAGE: f32 = 0.7;
/// Template pixels around a column that the local paper level is taken from.
const PAPER_REACH: f64 = 12.0;
/// Average strength of the inner lines below which the table is taken to have
/// a single question column.
const MIN_SUPPORT: f32 = 0.35;
/// Samples a printed line may drift sideways across the band (a tilted photo).
const TILT: usize = 1;
/// Narrowest question column, in template pixels (a label is 4-5 characters).
const MIN_COLUMN: f64 = 20.0;
/// Template pixels the first column's left line may lie from where the
/// registration puts it (a midterm sheet prints it 15 to the right of the
/// template's, and a camera frame registered coarsely put it 19 away).
const START_REACH: f64 = 26.0;
/// Samples a line may lie apart in the table's two rows.
const ROW_DRIFT: usize = 4;
/// Template pixels of the table band over which the rows' offset is found.
const OFFSET_STRETCH: f64 = 24.0;
/// Units per template pixel in the column spans of the detected exam.
const UNITS_PER_PIXEL: f64 = 20.0;

#[derive(Debug)]
pub enum DetectError {
    NotLocated,
    NoTable,
    Text(RecognitionError),
}

impl std::fmt::Display for DetectError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotLocated => write!(f, "kâğıt bulunamadı"),
            Self::NoTable => write!(f, "Soru-PÇ tablosunun sütunları bulunamadı"),
            Self::Text(e) => write!(f, "yazı okunamadı: {e}"),
        }
    }
}

impl std::error::Error for DetectError {}

impl From<RecognitionError> for DetectError {
    fn from(error: RecognitionError) -> Self {
        Self::Text(error)
    }
}

/// Reads the exam definition off a located sheet. The result has the shape of
/// an exam imported from Word, with the column spans in units of
/// 1/20 template pixel and no maximum scores (one warning per question).
pub fn detect_exam(
    template: &SheetTemplate,
    text: &PrintedTextReader,
    photo: &RgbImage,
    located: &Located,
) -> Result<ImportedExam, DetectError> {
    if !located.found() {
        return Err(DetectError::NotLocated);
    }
    let table = table_lines(template, photo, located).ok_or(DetectError::NoTable)?;
    let mut labels = read_labels(template, text, photo, located, &table)?;
    let mut table = table;
    // Handwriting in the score row may pass for a column line (a "1" written
    // upright in blue or black), and cells of uneven widths then hide the
    // real lines. The lines of the table cross into the mapping row above,
    // the handwriting does not; labels that name other questions than the
    // columns found under them tell. The table is then found again from the
    // lines both rows print, and the one whose labels agree better with its
    // columns is kept.
    if label_mismatch(&table, &labels) > 0 {
        if let Some(strict) = table_lines_with(template, photo, located, true) {
            if strict.score != table.score {
                let strict_labels = read_labels(template, text, photo, located, &strict)?;
                if label_mismatch(&strict, &strict_labels) < label_mismatch(&table, &labels) {
                    (table, labels) = (strict, strict_labels);
                }
            }
        }
    }
    // The header's printed texts.
    let mut rects: Vec<Rect> = Vec::new();
    let header = template.header().copied();
    if let Some(h) = header {
        // The title is too long to read in one piece without squeezing its
        // letters: its two halves are read separately, overlapping enough that
        // every word in the middle is whole in one of them.
        let half = h.title.width * 0.6;
        let left = Rect {
            width: half,
            ..h.title
        };
        let right = Rect {
            x: h.title.x + h.title.width - half,
            width: half,
            ..h.title
        };
        rects.extend([h.course, left, right]);
        rects.extend(h.group);
    }
    let crops: Vec<RgbImage> = rects
        .iter()
        .map(|&rect| tighten(&cut(template, photo, located, rect)))
        .collect();
    let mut texts = read_all(text, &crops)?.into_iter();

    let (numbers, outcomes, unplaced) = assign_labels(&table.mapping, &table.score, &labels);

    let mut questions = Vec::new();
    for (index, pair) in table.score.windows(2).enumerate() {
        let printed_id = format!("S{}", numbers[index]);
        let Ok(id) = QuestionId::new(&printed_id) else {
            continue;
        };
        questions.push(ImportedQuestion {
            printed_id,
            id,
            outcomes: outcomes[index]
                .iter()
                .filter_map(|n| LearningOutcomeId::new(format!("PÇ{n}")).ok())
                .collect(),
            maximum_score: None,
            maximum_source: None,
            score_column: span(pair[0], pair[1]),
        });
    }
    if questions.is_empty() {
        return Err(DetectError::NoTable);
    }

    let mut metadata = ExamMetadata::default();
    if let Some(h) = header {
        let course = texts.next().unwrap_or_default();
        let (code, name) = parse_course(&course);
        metadata.course_code = code;
        metadata.course_name = name;
        metadata.course = Some(course).filter(|c| !c.is_empty());
        let left = texts.next().unwrap_or_default();
        let right = texts.next().unwrap_or_default();
        let title = parse_title(&format!("{left} {right}"));
        metadata.exam_kind = title.kind;
        metadata.academic_year = title.year;
        metadata.term = title.term;
        if h.group.is_some() {
            metadata.group = parse_group(&texts.next().unwrap_or_default());
        }
    }
    // The maximum scores are not printed on the sheet; a column whose mapping
    // could not be read must be filled in, or its score reaches no PÇ.
    let warnings = questions
        .iter()
        .flat_map(|q| {
            std::iter::once(ImportWarning::MissingMaximumScore(q.id.clone())).chain(
                q.outcomes
                    .is_empty()
                    .then(|| ImportWarning::MissingOutcome(q.id.clone())),
            )
        })
        .chain(
            unplaced
                .iter()
                .filter_map(|n| QuestionId::new(format!("S{n}")).ok())
                .map(ImportWarning::QuestionNotInTable),
        )
        .collect();
    Ok(ImportedExam {
        metadata,
        questions,
        page_width_twips: (template.size().0 as f64 * UNITS_PER_PIXEL) as u32,
        total_column: span(
            table.score[0],
            *table.score.last().expect("two lines at least"),
        ),
        warnings,
    })
}

/// The Soru-PÇ labels, one per cell of the mapping row: one cell may cover
/// several questions (`(S3,S4)-PÇ3`), and then the score row has more cells
/// than it.
fn read_labels(
    template: &SheetTemplate,
    text: &PrintedTextReader,
    photo: &RgbImage,
    located: &Located,
    table: &TableLines,
) -> Result<Vec<String>, DetectError> {
    let rows = table.rows;
    let cuts: Vec<RgbImage> = table
        .mapping
        .windows(2)
        .zip(&table.mapping_shift)
        .map(|(pair, shift)| Rect {
            x: pair[0],
            y: rows.mapping.0 + shift,
            width: pair[1] - pair[0],
            height: rows.mapping.1,
        })
        .map(|rect| cut(template, photo, located, rect))
        .collect();
    let crops: Vec<RgbImage> = cuts.iter().map(tighten).collect();
    let mut labels = read_all(text, &crops)?;
    // A label too long for its cell is printed on two lines (`PÇ2-PÇ5-` over
    // `PÇ11`); the reader takes one line at a time.
    for (index, label) in labels.iter_mut().enumerate() {
        let lines = text_lines(&cuts[index]);
        if lines.len() > 1 {
            *label = read_all(text, &lines)?.concat();
        }
    }
    // A label that did not read is read again from the untrimmed cell: the
    // mapping row is one line of text that fills its height, and trimming it
    // to the ink can cut the brackets or the first letter.
    for (index, label) in labels.iter_mut().enumerate() {
        if !parse_mapping(label).is_empty() {
            continue;
        }
        if let Ok(reading) = text.read(&cuts[index]) {
            if !parse_mapping(&reading.text).is_empty() {
                *label = reading.text;
            }
        }
    }
    Ok(labels)
}

/// How many score columns the table has under its labels more or fewer than
/// the labels name (cells whose label did not read are not counted).
fn label_mismatch(table: &TableLines, labels: &[String]) -> usize {
    table
        .mapping
        .windows(2)
        .zip(labels)
        .map(|(cell, label)| {
            let named: usize = parse_mapping(label)
                .iter()
                .map(|group| group.questions.len())
                .sum();
            if named == 0 {
                return 0;
            }
            let covered = table
                .score
                .windows(2)
                .filter(|c| {
                    let middle = (c[0] + c[1]) / 2.0;
                    middle >= cell[0] && middle < cell[1]
                })
                .count();
            covered.abs_diff(named)
        })
        .sum()
}

/// Reads every crop, spread over the CPU's cores (a phone has several; one
/// read takes tens of milliseconds).
fn read_all(text: &PrintedTextReader, crops: &[RgbImage]) -> Result<Vec<String>, DetectError> {
    let threads = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .clamp(1, crops.len().max(1));
    let chunk = crops.len().div_ceil(threads).max(1);
    let results: Vec<Result<Vec<String>, RecognitionError>> = std::thread::scope(|scope| {
        let handles: Vec<_> = crops
            .chunks(chunk)
            .map(|part| {
                scope.spawn(move || {
                    part.iter()
                        .map(|crop| text.read(crop).map(|t| t.text))
                        .collect::<Result<Vec<_>, _>>()
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("text reading thread"))
            .collect()
    });
    let mut all = Vec::with_capacity(crops.len());
    for part in results {
        all.extend(part?);
    }
    Ok(all)
}

fn span(left: f64, right: f64) -> ColumnSpan {
    ColumnSpan {
        left_twips: (left * UNITS_PER_PIXEL).round() as u32,
        width_twips: ((right - left) * UNITS_PER_PIXEL).round() as u32,
    }
}

/// The photo inside `rect` (template pixels), upright, 64 px high, with a
/// small inset so cell borders are not read as text.
fn cut(template: &SheetTemplate, photo: &RgbImage, located: &Located, rect: Rect) -> RgbImage {
    let inset = Rect {
        x: rect.x + 2.0,
        y: rect.y + 1.5,
        width: (rect.width - 4.0).max(1.0),
        height: (rect.height - 3.0).max(1.0),
    };
    let to_photo = template.to_photo(located).expect("located sheet");
    let quad = inset.corners().map(|p| to_photo.apply(p));
    let height = 64;
    let width = ((inset.width / inset.height) * f64::from(height))
        .round()
        .max(8.0) as u32;
    warp_quad(photo, &quad, width, height)
}

/// The text inside a cell crop, cut to its ink with some margin: the reader
/// expects a line of text that fills the height, while a table cell is much
/// taller than its label. Rows and columns that are dark almost end to end
/// (cell borders) are not ink.
fn tighten(crop: &RgbImage) -> RgbImage {
    let (w, h) = (crop.width() as usize, crop.height() as usize);
    let values: Vec<f32> = crop
        .pixels()
        .map(|p| f32::from(p[0].max(p[1]).max(p[2])))
        .collect();
    let mut sorted = values.clone();
    sorted.sort_by(f32::total_cmp);
    let paper = sorted[(sorted.len() * 9) / 10].max(1.0);
    let ink = |x: usize, y: usize| values[y * w + x] < paper * 0.75;
    // Computed once: asking per pixel would make this cubic in the crop size.
    let border_row: Vec<bool> = (0..h)
        .map(|y| (0..w).filter(|&x| ink(x, y)).count() > w * 7 / 10)
        .collect();
    let border_col: Vec<bool> = (0..w)
        .map(|x| (0..h).filter(|&y| ink(x, y)).count() > h * 7 / 10)
        .collect();
    let text = |x: usize, y: usize| ink(x, y) && !border_row[y] && !border_col[x];
    let rows: Vec<usize> = (0..h).filter(|&y| (0..w).any(|x| text(x, y))).collect();
    let cols: Vec<usize> = (0..w).filter(|&x| (0..h).any(|y| text(x, y))).collect();
    let (Some(&top), Some(&bottom), Some(&left), Some(&right)) =
        (rows.first(), rows.last(), cols.first(), cols.last())
    else {
        return crop.clone();
    };
    let margin = ((bottom - top + 1) as f32 * 0.3).ceil() as usize + 1;
    let (x0, y0) = (left.saturating_sub(margin), top.saturating_sub(margin));
    let (x1, y1) = ((right + margin).min(w - 1), (bottom + margin).min(h - 1));
    image::imageops::crop_imm(
        crop,
        x0 as u32,
        y0 as u32,
        (x1 - x0 + 1) as u32,
        (y1 - y0 + 1) as u32,
    )
    .to_image()
}

/// The lines of text in a crop, each tightened to its ink, top to bottom; one
/// crop when it holds one line. A band much lower than the tallest (a
/// cedilla, a speck) is not a line of its own.
fn text_lines(crop: &RgbImage) -> Vec<RgbImage> {
    let (w, h) = (crop.width() as usize, crop.height() as usize);
    let values: Vec<f32> = crop
        .pixels()
        .map(|p| f32::from(p[0].max(p[1]).max(p[2])))
        .collect();
    let mut sorted = values.clone();
    sorted.sort_by(f32::total_cmp);
    let paper = sorted[(sorted.len() * 9) / 10].max(1.0);
    let ink = |x: usize, y: usize| values[y * w + x] < paper * 0.75;
    let border_col: Vec<bool> = (0..w)
        .map(|x| (0..h).filter(|&y| ink(x, y)).count() > h * 7 / 10)
        .collect();
    let text_row: Vec<bool> = (0..h)
        .map(|y| {
            let count = (0..w).filter(|&x| ink(x, y) && !border_col[x]).count();
            count > 0 && count <= w * 7 / 10
        })
        .collect();
    let mut bands: Vec<(usize, usize)> = Vec::new();
    for (y, &is_text) in text_row.iter().enumerate() {
        if !is_text {
            continue;
        }
        match bands.last_mut() {
            Some((_, end)) if y <= *end + 1 => *end = y,
            _ => bands.push((y, y)),
        }
    }
    let tallest = bands.iter().map(|(a, b)| b - a + 1).max().unwrap_or(0);
    bands.retain(|(a, b)| (b - a + 1) * 5 >= tallest * 2);
    if bands.len() < 2 {
        return vec![tighten(crop)];
    }
    bands
        .iter()
        .map(|&(a, b)| {
            let margin = (b - a + 1) * 3 / 10 + 1;
            let (y0, y1) = (a.saturating_sub(margin), (b + margin).min(h - 1));
            let line =
                image::imageops::crop_imm(crop, 0, y0 as u32, w as u32, (y1 - y0 + 1) as u32)
                    .to_image();
            tighten(&line)
        })
        .collect()
}

/// The `Soru-PÇ` table of a sheet: where its rows are and where its cells are,
/// left to right, in template pixels.
#[derive(Debug, Clone, PartialEq)]
pub struct TableLines {
    /// The table's three rows, found from the printed horizontal lines.
    pub rows: TableRows,
    /// The mapping row's cells, one `(S1)-PÇ2` label each. A label printed over
    /// several questions (`(S3,S4)-PÇ3`) has no line inside it, so this row may
    /// have fewer cells than the score row.
    pub mapping: Vec<f64>,
    /// The score row's cells: one per question.
    pub score: Vec<f64>,
    /// How much lower than `rows` says the mapping row lies over each of its
    /// cells, in template pixels: a slightly turned or curved sheet puts the
    /// right end of the table a few pixels off the left.
    pub mapping_shift: Vec<f64>,
}

/// How far above and below the template's table, as a share of one table
/// height, the printed rows are looked for.
const ROWS_REACH: f64 = 0.22;
/// Share of the table's width a row must be printed in to be one of the
/// table's lines.
const ROW_COVERAGE: f32 = 0.25;
/// Share of the mapping row's line samples that must be dark where a score
/// row line is for the mapping row to print it too (a label over two questions
/// leaves the paper there blank but for a stroke or two).
const MAPPING_LINE: f32 = 0.5;
/// Rows of the band a line may be split over.
const LINE_MERGE: usize = 2;
/// Samples on either side a row line must be the strongest within.
const ROW_PEAK_REACH: usize = 2;
/// Samples per template pixel when the rows are looked for: they are tens of
/// pixels tall, and a camera frame must not spend more than this on them.
const ROWS_SCALE: f64 = 0.5;
/// How far the found rows may be from the shape the form gives its table.
const MAX_ROW_SCORE: f64 = 1.15;
/// Template pixels the score row may be off the template's and still be the
/// table where the template prints it (registration noise, a row's height).
const ROWS_HOME: f64 = 10.0;
/// Correlation with the blank label column from which a block of lines away
/// from the template's table is taken for the table.
const LABEL_LIKENESS: f64 = 0.3;

/// The three rows of the `Soru-PÇ` table, found from the table's own printed
/// horizontal lines: another form may print the table lower on its page, or
/// with rows of another height. `None` when no block of lines has the shape of
/// the table (the caller keeps the template's rows).
pub fn table_rows_in(
    template: &SheetTemplate,
    photo: &RgbImage,
    located: &Located,
) -> Option<TableRows> {
    if !located.found() {
        return None;
    }
    let expected = template.table_rows();
    let (width, page_height) = template.size();
    let page_height = page_height as f64;
    let left = expected.first_column - 12.0;
    let right = width as f64 * 0.94;
    // A form may put its table anywhere near the middle of its page.
    let top = (expected.mapping.0 - ROWS_REACH * page_height).max(0.0);
    let bottom =
        (expected.total.0 + expected.total.1 + ROWS_REACH * page_height).min(page_height - 2.0);
    let to_photo = template.to_photo(located)?;
    let band = Rect {
        x: left,
        y: top,
        width: right - left,
        height: bottom - top,
    };
    let quad: [Point; 4] = band.corners().map(|p| to_photo.apply(p));
    let (bw, bh) = (
        (band.width * ROWS_SCALE).round().max(1.0) as usize,
        (band.height * ROWS_SCALE).round().max(4.0) as usize,
    );
    let image = warp_quad(photo, &quad, bw as u32, bh as u32);
    let values: Vec<f32> = image
        .pixels()
        .map(|p| f32::from(p[0].max(p[1]).max(p[2])))
        .collect();
    // Paper level of each row (shadows fall across the page): its bright end.
    let paper: Vec<f32> = (0..bh)
        .map(|y| {
            let mut row: Vec<f32> = (0..bw).map(|x| values[y * bw + x]).collect();
            row.sort_by(f32::total_cmp);
            row[(row.len() * 9) / 10]
        })
        .collect();
    // A printed line runs across its table: the longest dark run of a row, as a
    // share of the band. Text makes many short runs, a line one long run.
    let run_of = |y: usize, rows: std::ops::Range<usize>| -> f32 {
        let paper = paper[y];
        let (mut longest, mut current, mut gap) = (0usize, 0usize, 0usize);
        for x in 0..bw {
            let value = rows
                .clone()
                .map(|r| values[r * bw + x])
                .fold(f32::MAX, f32::min);
            if value < paper * FAINT {
                current += gap + 1;
                gap = 0;
            } else {
                gap += 1;
                if gap > 2 * (1.0 / ROWS_SCALE) as usize {
                    longest = longest.max(current);
                    current = 0;
                    gap = 0;
                }
            }
        }
        longest.max(current) as f32 / bw as f32
    };
    // The table's own lines are four in a row, as wide as each other and with
    // the heights the form gives its rows (the header table above has lines
    // too, of other heights).
    let expected_heights = [expected.mapping.1, expected.score.1, expected.total.1];
    let y = |sample: usize| top + (sample as f64 + 0.5) / ROWS_SCALE;
    let block_in = |lines: &[(usize, f32)]| -> Option<[usize; 4]> {
        let mut candidates: Vec<(f64, [usize; 4])> = Vec::new();
        for (a, &(first, run_first)) in lines.iter().enumerate() {
            for (b, &(second, run_second)) in lines.iter().enumerate().skip(a + 1) {
                for (c, &(third, run_third)) in lines.iter().enumerate().skip(b + 1) {
                    for (d, &(last, run_last)) in lines.iter().enumerate().skip(c + 1) {
                        // The table's top line may also be the bottom of the box above
                        // it (the rules box on the midterm form) and run across the
                        // page; the other three are the table's alone.
                        let widths = [run_second, run_third, run_last];
                        let widest = widths.iter().copied().fold(0.0_f32, f32::max);
                        let narrowest = widths.iter().copied().fold(1.0_f32, f32::min);
                        if widest > narrowest * 2.2 || run_first < narrowest * 0.5 {
                            continue;
                        }
                        let heights = [
                            y(second) - y(first),
                            y(third) - y(second),
                            y(last) - y(third),
                        ];
                        let ratios: Vec<f64> = heights
                            .iter()
                            .zip(&expected_heights)
                            .map(|(h, t)| h / t)
                            .collect();
                        if !ratios.iter().all(|r| (0.6..=1.7).contains(r)) {
                            continue;
                        }
                        // The lines of one table are about as wide as each other (one cut
                        // short by handwriting still is its line), and narrower than the
                        // page-wide rules of the header above.
                        let score: f64 = ratios.iter().map(|r| r.ln().abs()).sum::<f64>()
                            + f64::from(widest / narrowest.max(0.001)).ln()
                            + f64::from(widest);
                        candidates.push((score, [a, b, c, d]));
                    }
                }
            }
        }
        candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
        // A block whose lines do not have the table's shape is not the table: the
        // template's rows are better than a guess (the header's rules are also
        // three rows tall, but their lines are the page's, not the table's).
        candidates.retain(|(score, _)| *score <= MAX_ROW_SCORE);
        // Where the template prints the table is checked first: a block of lines
        // there is the table, even when another block elsewhere (the rules, a
        // box drawn by hand) happens to have a tidier shape. The table is taken
        // from elsewhere only when nothing table-like is where it should be.
        let at_home =
            |block: &[usize; 4]| (y(lines[block[1]].0) - expected.score.0).abs() <= ROWS_HOME;
        // A table elsewhere must also show the form's label column (`Soru-PÇ
        // İlişkisi`, `Puan:`, `Not:`) beside it: the header's rules and the question
        // box below have lines of the table's shape too, but not those labels.
        let labelled = |block: &[usize; 4]| {
            label_likeness(
                template,
                photo,
                &to_photo,
                y(lines[block[0]].0),
                y(lines[block[3]].0),
            ) >= LABEL_LIKENESS
        };
        // Of the blocks at home, the one nearest home: on a photo taken from
        // afar a row is a few template pixels, and the block one row lower
        // (handwriting crossing its lines) may be about as table-like.
        let home = |block: &[usize; 4]| (y(lines[block[1]].0) - expected.score.0).abs();
        let [a, b, c, d] = candidates
            .iter()
            .filter(|(_, block)| at_home(block))
            .min_by(|(sa, x), (sb, y)| home(x).total_cmp(&home(y)).then(sa.total_cmp(sb)))
            .or_else(|| candidates.iter().find(|(_, block)| labelled(block)))
            .map(|(_, block)| *block)?;
        Some([lines[a].0, lines[b].0, lines[c].0, lines[d].0])
    };
    let strict: Vec<f32> = (0..bh).map(|y| run_of(y, y..y + 1)).collect();
    let strict_lines: Vec<(usize, f32)> = peaks(&strict, ROW_COVERAGE, LINE_MERGE)
        .into_iter()
        .map(|sample| (sample, strict[sample]))
        .collect();
    let [first, second, third, last] = block_in(&strict_lines).or_else(|| {
        // A thin line on a slightly turned or curved sheet wanders between two
        // sample rows and shows in neither: each row also takes the darker of
        // its neighbours. Only when no table shows row by row, because it also
        // joins a line to one just above it (the table's top line under the
        // rules box).
        let runs: Vec<f32> = (0..bh)
            .map(|y| run_of(y, y.saturating_sub(1)..(y + 2).min(bh)))
            .collect();
        let lines: Vec<(usize, f32)> = local_peaks(&runs, ROW_COVERAGE, ROW_PEAK_REACH)
            .into_iter()
            .map(|sample| (sample, runs[sample]))
            .collect();
        block_in(&lines)
    })?;
    let heights = [
        y(second) - y(first),
        y(third) - y(second),
        y(last) - y(third),
    ];
    Some(TableRows {
        mapping: (y(first), heights[0]),
        score: (y(second), heights[1]),
        total: (y(third), heights[2]),
        first_column: expected.first_column,
    })
}

/// Correlation of the photo's label column, on a table from `top` to `bottom`
/// (template y), with the blank form's.
fn label_likeness(
    template: &SheetTemplate,
    photo: &RgbImage,
    to_photo: &crate::vision::Homography,
    top: f64,
    bottom: f64,
) -> f64 {
    let label = template.label_column();
    let rect = Rect {
        x: label.left,
        y: top + 2.0,
        width: label.right - label.left,
        height: bottom - top - 4.0,
    };
    if rect.height < 4.0 {
        return 0.0;
    }
    let quad: [Point; 4] = rect.corners().map(|p| to_photo.apply(p));
    let patch = warp_quad(photo, &quad, label.width as u32, label.height as u32);
    let seen: Vec<f32> = patch
        .pixels()
        .map(|p| 0.299 * f32::from(p[0]) + 0.587 * f32::from(p[1]) + 0.114 * f32::from(p[2]))
        .collect();
    let mean = |v: &[f32]| v.iter().map(|&x| f64::from(x)).sum::<f64>() / v.len() as f64;
    let (ms, mb) = (mean(&seen), mean(&label.values));
    let (mut cross, mut ss, mut bb) = (0.0, 0.0, 0.0);
    for (&s, &b) in seen.iter().zip(&label.values) {
        let (s, b) = (f64::from(s) - ms, f64::from(b) - mb);
        cross += s * b;
        ss += s * s;
        bb += b * b;
    }
    if ss <= 0.0 || bb <= 0.0 {
        return 0.0;
    }
    cross / (ss * bb).sqrt()
}

/// The table's vertical lines, starting at the left edge of the first question
/// column and ending at the table's right edge. `None` when fewer than two
/// lines are found.
pub fn table_lines(
    template: &SheetTemplate,
    photo: &RgbImage,
    located: &Located,
) -> Option<TableLines> {
    table_lines_with(template, photo, located, false)
}

/// [`table_lines`]; when `strict`, a line of the score row counts only where
/// the mapping row prints it too (handwriting stays in the score row).
fn table_lines_with(
    template: &SheetTemplate,
    photo: &RgbImage,
    located: &Located,
    strict: bool,
) -> Option<TableLines> {
    // Where the table sits on this sheet: another form may print it lower, or
    // with rows of another height. The template's rows are the starting point.
    // Rows found a few pixels off put the strips sampled for the column lines
    // on the rows' own lines, where every column is dark and none stands out
    // (a phone photo of a midterm sheet gave 2 columns of its 5): the
    // template's rows are tried too, and the more columns kept.
    let template_rows = template.table_rows();
    let found = table_rows_in(template, photo, located);
    let with_found = found.and_then(|rows| lines_with_rows(template, photo, located, rows, strict));
    let with_template = (found.is_some() && found != Some(template_rows))
        .then(|| lines_with_rows(template, photo, located, template_rows, strict))
        .flatten();
    match (with_found, with_template) {
        (Some(a), Some(b)) => Some(if b.score.len() > a.score.len() { b } else { a }),
        (a, b) => a.or(b).or_else(|| {
            found
                .is_none()
                .then(|| lines_with_rows(template, photo, located, template_rows, strict))
                .flatten()
        }),
    }
}

fn lines_with_rows(
    template: &SheetTemplate,
    photo: &RgbImage,
    located: &Located,
    rows: TableRows,
    strict: bool,
) -> Option<TableLines> {
    let (width, _) = template.size();
    let left = rows.first_column - 12.0;
    // Within the header table above, which the question table never passes.
    let right = width as f64 * 0.94;
    let to_photo = template.to_photo(located)?;
    // The table's rows with a row's height of margin above and below, sampled
    // in one band: the registration may be a few pixels off, more so towards
    // the right, so the rows are found again from their printed lines.
    let pad = rows.mapping.1;
    let (top, bottom) = (rows.mapping.0 - pad, rows.total.0 + rows.total.1 + pad);
    let band = Rect {
        x: left,
        y: top,
        width: right - left,
        height: bottom - top,
    };
    let quad: [Point; 4] = band.corners().map(|p| to_photo.apply(p));
    let (bw, bh) = (
        (band.width * BAND_SCALE).round().max(1.0) as usize,
        (band.height * BAND_SCALE).round().max(4.0) as usize,
    );
    let image = warp_quad(photo, &quad, bw as u32, bh as u32);
    let values: Vec<f32> = image
        .pixels()
        .map(|p| f32::from(p[0].max(p[1]).max(p[2])))
        .collect();
    // Coloured pixels are never a line: the print is grey or black, scores
    // are written in red or blue, and an upright "1" pressed hard would pass
    // for a column line (a phone photo of a filled midterm gave 2 columns of
    // its 5).
    let strongly: Vec<bool> = image
        .pixels()
        .map(|p| {
            let (high, low) = (p[0].max(p[1]).max(p[2]), p[0].min(p[1]).min(p[2]));
            f32::from(high - low) > INK_COLOUR * f32::from(high)
        })
        .collect();
    // A camera frame keeps colour at half its resolution (YUV 4:2:0): a thin
    // red stroke keeps its colour only in its middle, its edges come out grey.
    // The pixels around a coloured one are ink too (a phone's frames of a
    // filled midterm took a written "1" and "8" for column lines).
    let coloured: Vec<bool> = (0..bh)
        .flat_map(|y| (0..bw).map(move |x| (x, y)))
        .map(|(x, y)| {
            let (x0, x1) = (x.saturating_sub(INK_REACH), (x + INK_REACH).min(bw - 1));
            let (y0, y1) = (y.saturating_sub(INK_REACH), (y + INK_REACH).min(bh - 1));
            (y0..=y1).any(|yy| (x0..=x1).any(|xx| strongly[yy * bw + xx]))
        })
        .collect();
    // Paper level around each column (shadows fall across the table): the
    // column's bright end, then the brightest of its neighbours.
    let column_paper: Vec<f32> = (0..bw)
        .map(|x| {
            let mut column: Vec<f32> = (0..bh).map(|y| values[y * bw + x]).collect();
            column.sort_by(f32::total_cmp);
            column[(column.len() * 9) / 10]
        })
        .collect();
    let reach = (PAPER_REACH * BAND_SCALE) as usize;
    let paper: Vec<f32> = (0..bw)
        .map(|x| {
            column_paper[x.saturating_sub(reach)..(x + reach + 1).min(bw)]
                .iter()
                .copied()
                .fold(1.0_f32, f32::max)
        })
        .collect();
    let dark = |x: usize, y: usize| !coloured[y * bw + x] && values[y * bw + x] < paper[x] * DARK;
    // Lines blurred thin and grey (a close-up of a small print) are only
    // slightly darker than the paper.
    let faint = |x: usize, y: usize| !coloured[y * bw + x] && values[y * bw + x] < paper[x] * FAINT;
    let offsets = row_offsets(&rows, top, pad, bw, bh, &dark);
    // Each row is sampled only in its strips above and below the text (the
    // label is centred, the handwriting mostly too): a printed line crosses
    // them, text does not. A line must show in both rows.
    let strip_coverage = |(y, height): (f64, f64)| -> Vec<f32> {
        let strip: Vec<f64> = (0..20)
            .map(|k| (f64::from(k) + 0.5) / 20.0)
            .filter(|t| (0.1..0.3).contains(t) || (0.7..0.9).contains(t))
            .map(|t| (y - top + t * height) * BAND_SCALE)
            .collect();
        (0..bw)
            .map(|x| {
                let (from, to) = (x.saturating_sub(TILT), (x + TILT).min(bw - 1));
                strip
                    .iter()
                    .filter_map(|&r| {
                        let r = (r + offsets[x]).round();
                        (r >= 0.0 && (r as usize) < bh).then_some(r as usize)
                    })
                    .filter(|&r| (from..=to).any(|c| dark(c, r)))
                    .count() as f32
                    / strip.len().max(1) as f32
            })
            .collect()
    };
    let mapping = strip_coverage(rows.mapping);
    let score = strip_coverage(rows.score);
    // A line must show in both rows, but a slightly turned photo puts it a
    // few samples apart in the two.
    let widest = |row: &[f32], x: usize| {
        row[x.saturating_sub(ROW_DRIFT)..(x + ROW_DRIFT + 1).min(row.len())]
            .iter()
            .copied()
            .fold(0.0_f32, f32::max)
    };
    let coverage: Vec<f32> = (0..mapping.len())
        .map(|x| {
            mapping[x]
                .min(widest(&score, x))
                .max(score[x].min(widest(&mapping, x)))
        })
        .collect();
    let to_template = |sample: usize| left + (sample as f64 + 0.5) / BAND_SCALE;
    let to_sample = |x: f64| ((x - left) * BAND_SCALE).round().max(0.0) as usize;
    // Strongest line of `row` within `reach` template pixels of `x`.
    let near = |row: &[f32], x: f64, reach: f64| -> (f32, f64) {
        let (from, to) = (
            to_sample(x - reach),
            to_sample(x + reach).min(row.len() - 1),
        );
        (from..=to)
            .map(|s| (row[s], to_template(s)))
            .fold((0.0, x), |best, c| if c.0 > best.0 { c } else { best })
    };
    // The first column starts where the form's fixed label column ends; the
    // table ends at its rightmost printed line. Both edges are printed in both
    // rows.
    let strong: Vec<f64> = peaks(&coverage, LINE_COVERAGE, 4)
        .into_iter()
        .map(to_template)
        .collect();
    let start = strong
        .iter()
        .copied()
        .filter(|x| (x - rows.first_column).abs() <= START_REACH)
        .min_by(|a, b| {
            (a - rows.first_column)
                .abs()
                .total_cmp(&(b - rows.first_column).abs())
        })
        .unwrap_or_else(|| near(&coverage, rows.first_column, 6.0).1);
    // The table ends where its horizontal lines do (the sheet's edge or a
    // shadow beyond it is a vertical line too, but carries none).
    let lines_at = |x: usize| {
        [
            rows.mapping.0,
            rows.score.0,
            rows.total.0,
            rows.total.0 + rows.total.1,
        ]
        .iter()
        .filter(|&&y| {
            let r = (y - top) * BAND_SCALE + offsets[x];
            (r.round() as i64 - 4..=r.round() as i64 + 4)
                .any(|r| r >= 0 && (r as usize) < bh && faint(x, r as usize))
        })
        .count()
            >= 2
    };
    let first = to_sample(start).min(bw - 1);
    let (mut extent, mut gap) = (first, 0);
    for x in first..bw {
        if lines_at(x) {
            (extent, gap) = (x, 0);
        } else {
            gap += 1;
            if gap as f64 > MIN_COLUMN * BAND_SCALE {
                break;
            }
        }
    }
    let extent = to_template(extent);
    let end = strong
        .iter()
        .copied()
        .rfind(|&x| x > start + MIN_COLUMN && x <= extent + 4.0)
        .or_else(|| strong.iter().copied().rfind(|&x| x > start + MIN_COLUMN))?;
    let score = if strict {
        let both: Vec<f32> = (0..score.len())
            .map(|x| score[x].min(widest(&mapping, x)))
            .collect();
        row_lines(&both, start, end, left, true)
    } else {
        row_lines(&score, start, end, left, true)
    };
    // The mapping row's cells are the score row's, merged where a label covers
    // several questions: a line of the score row is the mapping row's too
    // where that row prints it. Found from the mapping row alone, letters of a
    // label that fills its cell (`PÇ2-PÇ5-` over `PÇ11`) would pass for lines.
    let mut mapping_lines = vec![start];
    mapping_lines.extend(
        score[1..score.len() - 1]
            .iter()
            .copied()
            .filter(|&x| widest(&mapping, to_sample(x).min(mapping.len() - 1)) >= MAPPING_LINE),
    );
    mapping_lines.push(end);
    let mapping_shift = mapping_lines
        .windows(2)
        .map(|cell| offsets[to_sample((cell[0] + cell[1]) / 2.0).min(bw - 1)] / BAND_SCALE)
        .collect();
    Some(TableLines {
        rows,
        mapping: mapping_lines,
        score,
        mapping_shift,
    })
}

/// The printed number and the PÇ of each score column, read from the labels of
/// the mapping row: a label may cover several columns (`(S3,S4)-PÇ3` gives both
/// questions the same PÇ), and a cell may hold several labels
/// (`(S1)-PÇ2 (S2)-PÇ1`). A label numbering other questions than the columns it
/// covers is a misreading and is not believed. The third value is the questions
/// a label names that have no score cell of their own.
fn assign_labels(
    mapping: &[f64],
    score: &[f64],
    labels: &[String],
) -> (Vec<u32>, Vec<Vec<u32>>, Vec<u32>) {
    let columns = score.len().saturating_sub(1);
    let mut numbers: Vec<u32> = (1..=columns as u32).collect();
    let mut outcomes: Vec<Vec<u32>> = vec![Vec::new(); columns];
    let mut unplaced: Vec<u32> = Vec::new();
    for (cell, label) in mapping.windows(2).zip(labels) {
        let covered: Vec<usize> = (0..columns)
            .filter(|&c| {
                let middle = (score[c] + score[c + 1]) / 2.0;
                middle >= cell[0] && middle < cell[1]
            })
            .collect();
        let Some(&first) = covered.first() else {
            continue;
        };
        let mut named: Vec<(u32, Vec<u32>)> = Vec::new();
        for group in parse_mapping(label) {
            for question in group.questions {
                named.push((question, group.outcomes.clone()));
            }
        }
        let agrees = named
            .iter()
            .take(covered.len())
            .enumerate()
            .all(|(k, (number, _))| *number == first as u32 + 1 + k as u32);
        if !agrees {
            continue;
        }
        for (k, &column) in covered.iter().enumerate() {
            if let Some((number, label_outcomes)) = named.get(k) {
                numbers[column] = *number;
                outcomes[column] = label_outcomes.clone();
            }
        }
        // More questions than score cells: the printed score is one number for
        // several questions.
        unplaced.extend(named.iter().skip(covered.len()).map(|(number, _)| *number));
    }
    (numbers, outcomes, unplaced)
}

/// The cells of one row of the table, from the lines that row prints. The score
/// row (one cell per question) is repaired where a faint print or handwriting
/// hid a line: the form's cells are equally wide, so the line is put back
/// between the lines around it. The mapping row is not repaired: a label
/// printed over several questions has no line there, and one invented inside it
/// would cut the label in two.
fn row_lines(row: &[f32], start: f64, end: f64, left: f64, repair: bool) -> Vec<f64> {
    let to_template = |sample: usize| left + (sample as f64 + 0.5) / BAND_SCALE;
    let to_sample = |x: f64| ((x - left) * BAND_SCALE).round().max(0.0) as usize;
    let near = |x: f64, reach: f64| -> (f32, f64) {
        let (from, to) = (
            to_sample(x - reach),
            to_sample(x + reach).min(row.len() - 1),
        );
        (from..=to)
            .map(|s| (row[s], to_template(s)))
            .fold((0.0, x), |best, c| if c.0 > best.0 { c } else { best })
    };
    let printed: Vec<f64> = peaks(row, LINE_COVERAGE, 4)
        .into_iter()
        .map(to_template)
        .filter(|&x| x > start + MIN_COLUMN / 2.0 && x < end - MIN_COLUMN / 2.0)
        .collect();
    let mut lines = vec![start];
    lines.extend(printed);
    lines.push(end);
    let widths: Vec<f64> = lines.windows(2).map(|w| w[1] - w[0]).collect();
    let mut sorted = widths.clone();
    sorted.sort_by(f64::total_cmp);
    let median = sorted[sorted.len() / 2];
    if median >= MIN_COLUMN && widths.iter().all(|w| (w / median - 1.0).abs() <= 0.3) {
        return lines;
    }
    if !repair {
        // Only cells a label fits in; a sliver is a line read off a letter.
        return if widths.iter().all(|&w| w >= MIN_COLUMN) {
            lines
        } else {
            vec![start, end]
        };
    }
    // Cells of very different widths: try every count, each inner line snapped
    // onto the nearest printed line. A line that does not show at all is not
    // invented (two questions may share one cell).
    let layouts: Vec<(f32, Vec<f64>)> = (2..=20_usize)
        .map_while(|count| {
            let width = (end - start) / count as f64;
            (width >= MIN_COLUMN).then(|| {
                let inner: Vec<(f32, f64)> = (1..count)
                    .map(|k| near(start + k as f64 * width, width * 0.08))
                    .collect();
                let support = if inner.iter().all(|(c, _)| *c >= MIN_SUPPORT) {
                    inner.iter().map(|(c, _)| *c).sum::<f32>() / inner.len() as f32
                } else {
                    0.0
                };
                let mut lines = vec![start];
                lines.extend(inner.iter().map(|(_, x)| *x));
                lines.push(end);
                (support, lines)
            })
        })
        .collect();
    let strongest = layouts.iter().map(|(s, _)| *s).fold(0.0_f32, f32::max);
    if strongest < MIN_SUPPORT {
        return vec![start, end];
    }
    layouts
        .into_iter()
        .filter(|(support, _)| *support >= strongest * 0.8)
        .map(|(_, lines)| lines)
        .next_back()
        .unwrap_or_else(|| vec![start, end])
}

/// For each sample column of the table band, how many samples the table's
/// rows lie lower than the registration put them: found per stretch of the
/// band from the horizontal lines between the rows, then smoothed. Where no
/// lines show (right of the table), the nearest stretch's offset is used.
fn row_offsets(
    rows: &TableRows,
    top: f64,
    pad: f64,
    width: usize,
    height: usize,
    dark: &impl Fn(usize, usize) -> bool,
) -> Vec<f64> {
    let lines: Vec<f64> = [
        rows.mapping.0,
        rows.score.0,
        rows.total.0,
        rows.total.0 + rows.total.1,
    ]
    .iter()
    .map(|y| (y - top) * BAND_SCALE)
    .collect();
    let chunk = (OFFSET_STRETCH * BAND_SCALE) as usize;
    let range = (pad * 0.8 * BAND_SCALE) as i64;
    let found: Vec<Option<f64>> = (0..width.div_ceil(chunk))
        .map(|c| {
            let columns = c * chunk..((c + 1) * chunk).min(width);
            let count = columns.len() as f32;
            let profile: Vec<f32> = (0..height)
                .map(|y| columns.clone().filter(|&x| dark(x, y)).count() as f32 / count)
                .collect();
            let at = |y: i64| {
                (y - 1..=y + 1)
                    .filter(|&r| r >= 0 && (r as usize) < height)
                    .map(|r| profile[r as usize])
                    .fold(0.0_f32, f32::max)
            };
            let (best, shift) = (-range..=range)
                .map(|dy| {
                    let support: f32 = lines.iter().map(|&l| at(l.round() as i64 + dy)).sum();
                    (support, dy)
                })
                .fold((0.0_f32, 0), |a, b| if b.0 > a.0 { b } else { a });
            // Most of the stretch dark on most of the lines.
            (best >= 0.5 * lines.len() as f32).then_some(shift as f64)
        })
        .collect();
    let known: Vec<(usize, f64)> = found
        .iter()
        .enumerate()
        .filter_map(|(i, f)| f.map(|v| (i, v)))
        .collect();
    if known.is_empty() {
        return vec![0.0; width];
    }
    let filled: Vec<f64> = (0..found.len())
        .map(|i| {
            known
                .iter()
                .min_by_key(|(k, _)| k.abs_diff(i))
                .map(|&(_, v)| v)
                .unwrap_or(0.0)
        })
        .collect();
    // Median of each stretch and its neighbours: one stretch misled by
    // handwriting or a crossed-out line does not count.
    let smoothed: Vec<f64> = (0..filled.len())
        .map(|i| {
            let mut near: Vec<f64> =
                filled[i.saturating_sub(2)..(i + 3).min(filled.len())].to_vec();
            near.sort_by(f64::total_cmp);
            near[near.len() / 2]
        })
        .collect();
    (0..width).map(|x| smoothed[x / chunk]).collect()
}

/// Centres of the runs where `values` reaches `threshold`; runs closer than
/// `merge` samples are joined.
/// The samples at least `threshold` that are the highest within `reach` on
/// either side (the first of a flat top): lines a row of text joins to its
/// table's lines stay apart.
fn local_peaks(values: &[f32], threshold: f32, reach: usize) -> Vec<usize> {
    (0..values.len())
        .filter(|&i| {
            let v = values[i];
            v >= threshold
                && values[i.saturating_sub(reach)..i].iter().all(|&u| u < v)
                && values[i + 1..(i + reach + 1).min(values.len())]
                    .iter()
                    .all(|&u| u <= v)
        })
        .collect()
}

fn peaks(values: &[f32], threshold: f32, merge: usize) -> Vec<usize> {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (i, &v) in values.iter().enumerate() {
        if v < threshold {
            continue;
        }
        match runs.last_mut() {
            Some((_, end)) if i <= *end + merge => *end = i,
            _ => runs.push((i, i)),
        }
    }
    runs.into_iter().map(|(a, b)| (a + b) / 2).collect()
}

/// Upper case without Turkish letters, so the reader's spelling does not
/// matter (its character set has no Ç, Ğ, İ, Ş).
fn fold(text: &str) -> String {
    text.chars()
        .map(|c| match c {
            'ç' | 'Ç' => 'C',
            'ğ' | 'Ğ' => 'G',
            'ı' | 'I' | 'i' | 'İ' => 'I',
            'ö' | 'Ö' => 'O',
            'ş' | 'Ş' => 'S',
            'ü' | 'Ü' => 'U',
            'â' | 'Â' => 'A',
            other => other.to_ascii_uppercase(),
        })
        .collect()
}

/// A number as printed, read with the usual confusions (`I`/`l`/`|` for 1,
/// `O` for 0, `S` for 5).
fn digits(token: &str) -> Option<u32> {
    let mapped: String = token
        .chars()
        .map(|c| match c {
            'I' | 'L' | '|' | 'l' | 'i' => '1',
            'O' | 'o' => '0',
            // `PÇ5` is often read as `PCS`.
            'S' | 's' => '5',
            other => other,
        })
        .collect();
    mapped.parse().ok()
}

/// A printed label: the questions it numbers, in order, and the PÇ they are
/// matched with. One label may cover several questions (`(S3,S4)-PÇ3`), and one
/// cell may hold two labels (`(S1)-PÇ2 (S2)-PÇ1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MappingLabel {
    pub questions: Vec<u32>,
    pub outcomes: Vec<u32>,
}

/// `(S1)-PÇ2` → question 1, PÇ 2; several PÇ (`(S3)-PÇ1,PÇ4`, `(S3)-PÇ1,4`) are kept;
/// `(S3,S4)-PÇ3` → questions 3 and 4, PÇ 3.
pub fn parse_mapping(text: &str) -> Vec<MappingLabel> {
    let folded: Vec<char> = fold(text).chars().filter(|c| !c.is_whitespace()).collect();
    let number_chars =
        |c: char| c.is_ascii_digit() || matches!(c, 'I' | 'L' | '|' | 'O' | 'S' | 's');
    let empty = || MappingLabel {
        questions: Vec::new(),
        outcomes: Vec::new(),
    };
    let mut labels: Vec<MappingLabel> = Vec::new();
    let mut current = empty();
    let mut i = 0;
    while i < folded.len() {
        if folded[i] == 'P' && folded.get(i + 1) == Some(&'C') {
            // `S` reads as 5 (`PCS`), but `S` and a digit is the next label's
            // question whose bracket was lost (`PC2S2)-PC1`).
            let number: String = folded[i + 2..]
                .iter()
                .enumerate()
                .take_while(|&(j, &c)| {
                    number_chars(c)
                        && !(c == 'S'
                            && folded
                                .get(i + 2 + j + 1)
                                .is_some_and(|n| n.is_ascii_digit()))
                })
                .map(|(_, &c)| c)
                .collect();
            if let Some(outcome) = digits(&number) {
                if !current.outcomes.contains(&outcome) {
                    current.outcomes.push(outcome);
                }
            }
            i += 2 + number.chars().count();
            // `PÇ1,2`, `PÇ1-3`: further PÇ written as bare numbers after a
            // separator (a hyphen lists too, as in the Word import).
            while matches!(folded.get(i), Some(',' | '/' | ';' | '+' | '-'))
                && folded.get(i + 1).is_some_and(char::is_ascii_digit)
            {
                let number: String = folded[i + 1..]
                    .iter()
                    .copied()
                    .take_while(char::is_ascii_digit)
                    .collect();
                if let Some(outcome) = digits(&number) {
                    if !current.outcomes.contains(&outcome) {
                        current.outcomes.push(outcome);
                    }
                }
                i += 1 + number.len();
            }
            continue;
        }
        // `(3)`: a bracketed number before any PÇ is a question whose `S` did
        // not read.
        if folded[i] == '(' && current.outcomes.is_empty() {
            let number: String = folded[i + 1..]
                .iter()
                .copied()
                .take_while(char::is_ascii_digit)
                .collect();
            if !number.is_empty() && folded.get(i + 1 + number.len()) == Some(&')') {
                if let Some(question) = digits(&number) {
                    current.questions.push(question);
                }
                i += 2 + number.len();
                continue;
            }
        }
        if folded[i] == 'S' {
            let number: String = folded[i + 1..]
                .iter()
                .copied()
                .take_while(|&c| number_chars(c))
                .collect();
            if let Some(question) = digits(&number) {
                // A label ends with its PÇ list; a question after that belongs
                // to the next one printed in the same cell.
                if !current.questions.is_empty() && !current.outcomes.is_empty() {
                    labels.push(std::mem::replace(&mut current, empty()));
                }
                current.questions.push(question);
                i += 1 + number.chars().count();
                continue;
            }
        }
        i += 1;
    }
    if !current.questions.is_empty() {
        labels.push(current);
    }
    labels
}

/// The course code printed in a sheet's header (`BİLM311`), read from a photo
/// of it; `None` when the form has no header or nothing like a code reads.
pub fn read_course_code(
    template: &SheetTemplate,
    text: &PrintedTextReader,
    photo: &RgbImage,
    located: &Located,
) -> Option<String> {
    if !located.found() {
        return None;
    }
    let header = template.header()?;
    let reading = text
        .read(&tighten(&cut(template, photo, located, header.course)))
        .ok()?;
    parse_course(&reading.text).0
}

/// The exam kind in a sheet's title (`Vize`, `Final`, …), read from a photo of
/// it: only the title's right part, where the kind is printed
/// (`… VİZE SINAV KÂĞIDI`). `None` when it does not read.
pub fn read_exam_kind(
    template: &SheetTemplate,
    text: &PrintedTextReader,
    photo: &RgbImage,
    located: &Located,
) -> Option<String> {
    if !located.found() {
        return None;
    }
    let title = template.header()?.title;
    let width = title.width * 0.6;
    let right = Rect {
        x: title.x + title.width - width,
        width,
        ..title
    };
    let reading = text
        .read(&tighten(&cut(template, photo, located, right)))
        .ok()?;
    parse_title(&reading.text).kind
}

/// Whether a course code read from a sheet is `expected`: the same number and
/// the same letters, but for the ones the reader confuses with `İ` (`I`, `L`,
/// `F`, `T`). `None` when `read` does not look like a course code (letters,
/// then a three or four digit number), or when it has the number and letters
/// a letter or two away (`BLM311`, `BTLM311` for `BİLM311`: the reader drops
/// and mistakes the dotted `İ`; but `BİL311` is another course's code): the
/// header then needs a look, but does not refuse the sheet. A different
/// number, or letters further apart, is another course.
pub fn same_course(expected: &str, read: &str) -> Option<bool> {
    let split = |code: &str| -> Option<(String, String)> {
        let folded = fold(code);
        let letters: String = folded
            .chars()
            .take_while(char::is_ascii_alphabetic)
            .collect();
        let number: String = folded[letters.len()..].to_owned();
        ((2..=5).contains(&letters.len())
            && (3..=4).contains(&number.len())
            && number.chars().all(|c| c.is_ascii_digit()))
        .then_some((letters, number))
    };
    let (want_letters, want_number) = split(expected)?;
    let (letters, number) = split(read)?;
    let shape = |letters: &str| -> String {
        letters
            .chars()
            .map(|c| {
                if matches!(c, 'I' | 'L' | 'F' | 'T') {
                    'I'
                } else {
                    c
                }
            })
            .collect()
    };
    if number != want_number {
        return Some(false);
    }
    let (want, got) = (shape(&want_letters), shape(&letters));
    match letter_distance(&want, &got) {
        0 => Some(true),
        1..=2 => None,
        _ => Some(false),
    }
}

/// Letters inserted, dropped or changed to turn `a` into `b`.
fn letter_distance(a: &str, b: &str) -> usize {
    let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.iter().enumerate() {
        let mut diagonal = row[0];
        row[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            let above = row[j + 1];
            row[j + 1] = (diagonal + usize::from(ca != cb))
                .min(row[j] + 1)
                .min(above + 1);
            diagonal = above;
        }
    }
    row[b.len()]
}

/// `BİLM374-2022-YAPAY ZEKA` → (`BİLM374`, `YAPAY ZEKA`).
pub fn parse_course(text: &str) -> (Option<String>, Option<String>) {
    let text = text.trim();
    // The code is the first part before a hyphen; without one (`BİLM311
    // YAPAY ZEKA`), the leading letters and number.
    let first = match text.split_once('-') {
        Some((first, _)) => first.to_owned(),
        None => {
            let chars: Vec<char> = text.chars().collect();
            let letters = chars.iter().take_while(|c| c.is_alphabetic()).count();
            let spaces = chars[letters..].iter().take_while(|c| **c == ' ').count();
            let digits = chars[letters + spaces..]
                .iter()
                .take_while(|c| c.is_ascii_digit())
                .count();
            chars[..letters + spaces + digits].iter().collect()
        }
    };
    let mut parts = std::iter::once(first.trim()).filter(|p| !p.is_empty());
    let code = parts.next().map(|c| {
        // Course codes are written with a dotted capital I (BİLM): the reader
        // gives "i", "I", or a small "f" of the same shape ("BfLM"); a small
        // "l" is an L ("BİlM", "Elm").
        c.replace(' ', "")
            .replace(['i', 'ı', 'f'], "İ")
            .replace('l', "L")
            .to_uppercase()
            .replace('I', "İ")
    });
    let name = text
        .rsplit('-')
        .next()
        .map(|n| match &code {
            // `BİLM311 YAPAY ZEKA`: the name after the code.
            Some(_) if !text.contains('-') => n
                .trim_start_matches(|c: char| c.is_alphanumeric())
                .trim_start_matches(|c: char| c == ' ' || c.is_ascii_digit()),
            _ => n,
        })
        .map(str::trim)
        .filter(|n| !n.is_empty() && Some(n.replace(' ', "").to_uppercase()) != code)
        .map(|n| n.to_uppercase());
    (
        code.filter(|c| c.chars().any(|ch| ch.is_ascii_digit())),
        name,
    )
}

pub struct Title {
    pub kind: Option<String>,
    pub year: Option<String>,
    pub term: Option<String>,
}

/// `2025 - 2026 EĞİTİM-ÖĞRETİM YILI BAHAR DÖNEMİ FİNAL SINAV KÂĞIDI`.
pub fn parse_title(text: &str) -> Title {
    let folded: String = fold(text).chars().filter(|c| !c.is_whitespace()).collect();
    // The title is long and small: a letter is often lost ("FIAL"), so the
    // longer words may be off by one letter; short ones must match exactly.
    let kind = [
        ("BUTUNLEME", "Bütünleme"),
        ("MAZERET", "Mazeret"),
        ("FINAL", "Final"),
        ("YARIYILSONU", "Final"),
        ("ARASINAV", "Vize"),
        ("VIZE", "Vize"),
    ]
    .iter()
    .find(|(key, _)| contains_roughly(&folded, key, usize::from(key.len() >= 5)))
    .map(|(_, kind)| (*kind).to_owned());
    let term = [
        ("BAHAR", "Bahar"),
        ("GUZ", "Güz"),
        ("GOZ", "Güz"),
        ("YAZ", "Yaz"),
    ]
    .iter()
    // `YAZ` but not `YAZILI` (a written exam).
    .find(|(key, _)| {
        folded
            .match_indices(key)
            .any(|(at, _)| !folded[at + key.len()..].starts_with("ILI"))
    })
    .map(|(_, term)| (*term).to_owned());
    let year = folded.char_indices().find_map(|(i, _)| {
        let window = folded.get(i..i + 9)?;
        let (a, b) = (window.get(0..4)?, window.get(5..9)?);
        (window.as_bytes()[4] == b'-'
            && a.starts_with("20")
            && a.chars().all(|c| c.is_ascii_digit())
            && b.chars().all(|c| c.is_ascii_digit()))
        .then(|| format!("{a}-{b}"))
    });
    Title { kind, year, term }
}

/// Whether `text` contains `word` with at most `errors` letters added,
/// dropped or changed.
fn contains_roughly(text: &str, word: &str, errors: usize) -> bool {
    let text: Vec<char> = text.chars().collect();
    // Edit distance of `word` against the best matching part of `text`.
    let mut previous = vec![0; text.len() + 1];
    for (i, w) in word.chars().enumerate() {
        let mut current = vec![i + 1; text.len() + 1];
        for (j, t) in text.iter().enumerate() {
            current[j + 1] = (previous[j] + usize::from(w != *t))
                .min(previous[j + 1] + 1)
                .min(current[j] + 1);
        }
        previous = current;
    }
    previous.into_iter().min().unwrap_or(usize::MAX) <= errors
}

/// `-SINAV SORULARI -- GRUP A-` → `A`, `GRUP 2` → `2`; `GRUPLAR` is no
/// group.
pub fn parse_group(text: &str) -> Option<String> {
    let folded = fold(text);
    let at = folded.find("GRUP")?;
    let after = folded[at + 4..].trim_start_matches([' ', ':', '-', '.']);
    let mut chars = after.chars();
    let first = chars.next()?;
    if !first.is_ascii_alphanumeric() {
        return None;
    }
    // A letter alone (`A`), or a number (`2`): not the start of a word.
    if first.is_ascii_digit() {
        let number: String = after.chars().take_while(char::is_ascii_digit).collect();
        return Some(number);
    }
    chars
        .next()
        .is_none_or(|c| !c.is_ascii_alphanumeric())
        .then(|| first.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mapping_labels_are_read_with_the_usual_confusions() {
        let labels = |text: &str| -> Vec<(Vec<u32>, Vec<u32>)> {
            parse_mapping(text)
                .into_iter()
                .map(|l| (l.questions, l.outcomes))
                .collect()
        };
        assert_eq!(labels("(S1)- PÇ2"), [(vec![1], vec![2])]);
        assert_eq!(labels(" (SI)-PC2"), [(vec![1], vec![2])]);
        assert_eq!(labels("(S2)-PC1"), [(vec![2], vec![1])]);
        assert_eq!(labels("(S10)-PÇ11"), [(vec![10], vec![11])]);
        assert_eq!(labels("(S3)-PÇ1,PÇ4"), [(vec![3], vec![1, 4])]);
        assert_eq!(labels("(S3)-PÇ1,4"), [(vec![3], vec![1, 4])]);
        assert_eq!(labels("(S3)-PC1, PC2,PC5"), [(vec![3], vec![1, 2, 5])]);
        assert_eq!(labels("PÇ1,PÇ2 (S3)"), [(vec![3], vec![1, 2])]);
        // `PÇ5` is often read as `PCS`; a bracket may be lost.
        assert_eq!(labels("(S5)-PCS"), [(vec![5], vec![5])]);
        assert_eq!(labels("(S4-PC4"), [(vec![4], vec![4])]);
        // One PÇ covering several questions, and two labels in one cell.
        assert_eq!(labels("(S3,S4)-PÇ3"), [(vec![3, 4], vec![3])]);
        assert_eq!(
            labels("(S1)-PÇ2 (S2)-PÇ1"),
            [(vec![1], vec![2]), (vec![2], vec![1])]
        );
        // The midterm form joins PÇ with hyphens and wraps long labels; read
        // from a phone photo of a real sheet.
        assert_eq!(labels("(S1)PCI-PC11"), [(vec![1], vec![1, 11])]);
        assert_eq!(labels("(S4)PC2-PCSPCII"), [(vec![4], vec![2, 5, 11])]);
        assert_eq!(labels("(S5)PC2-PCS.PCIL"), [(vec![5], vec![2, 5, 11])]);
        // The `S` lost, the bracketed number is still the question.
        assert_eq!(labels("(3)PCS-PCI1"), [(vec![3], vec![5, 11])]);
        assert!(labels("Puan").is_empty());
    }

    #[test]
    fn a_course_code_is_compared_by_its_number_and_letters() {
        assert_eq!(same_course("BİLM311", "BİLM311"), Some(true));
        assert_eq!(same_course("BİLM311", "BFLM311"), Some(true));
        assert_eq!(same_course("BİLM311", "BİLM374"), Some(false));
        assert_eq!(same_course("BİLM311", "MAT311"), Some(false));
        assert_eq!(same_course("BİLM311", "EEM311"), Some(false));
        // The reader drops or mistakes the dotted İ: a look, not a refusal.
        assert_eq!(same_course("BİLM311", "BLM311"), None);
        assert_eq!(same_course("BİLM311", "BTLM311"), Some(true));
        assert_eq!(same_course("BİLM311", "BL311"), None);
        assert_eq!(same_course("BİLM311", "BİLM"), None);
        // Misreadings that are no course code say nothing.
        assert_eq!(same_course("BİLM374", "1"), None);
        assert_eq!(same_course("BİLM374", "BRLMİ7N4ND3"), None);
        assert_eq!(same_course("BİLM374", "MMİND1APATLA"), None);
    }

    #[test]
    fn midterm_header_as_read_from_a_photo() {
        let (code, _) = parse_course("BfLM311-2019-Mobil CialarinUygulama Gelistime");
        assert_eq!(code.as_deref(), Some("BİLM311"));
        let title =
            parse_title("2026-2027EGITIM-0GRETM YILIGOZDO IM YILI GOZ DONEMI VIZE SINAV KAGIDI");
        assert_eq!(title.term.as_deref(), Some("Güz"));
        assert_eq!(title.kind.as_deref(), Some("Vize"));
    }

    #[test]
    fn one_label_over_two_cells_gives_both_the_same_outcome() {
        let (numbers, outcomes, unplaced) = assign_labels(
            &[0.0, 300.0],
            &[0.0, 100.0, 200.0, 300.0],
            &["(S1)-PÇ2 (S2,S3)-PÇ4".to_owned()],
        );
        assert_eq!(numbers, [1, 2, 3]);
        assert_eq!(outcomes, [vec![2], vec![4], vec![4]]);
        assert!(unplaced.is_empty());
    }

    #[test]
    fn a_label_numbering_other_questions_is_not_believed() {
        let (numbers, outcomes, _) =
            assign_labels(&[0.0, 100.0], &[0.0, 100.0], &["(S5)-PÇ1".to_owned()]);
        assert_eq!(numbers, [1]);
        assert!(outcomes[0].is_empty());
    }

    #[test]
    fn questions_without_a_cell_of_their_own_are_reported() {
        let (numbers, outcomes, unplaced) =
            assign_labels(&[0.0, 100.0], &[0.0, 100.0], &["(S1,S2)-PÇ3".to_owned()]);
        assert_eq!(numbers, [1]);
        assert_eq!(outcomes[0], [3]);
        assert_eq!(unplaced, [2]);
    }

    #[test]
    fn course_code_and_name_are_split() {
        assert_eq!(
            parse_course("BiLM374-2022-YAPAY ZEKA"),
            (Some("BİLM374".to_owned()), Some("YAPAY ZEKA".to_owned()))
        );
        assert_eq!(
            parse_course("MAT101-ANALİZ"),
            (Some("MAT101".to_owned()), Some("ANALİZ".to_owned()))
        );
        assert_eq!(parse_course(""), (None, None));
    }

    #[test]
    fn exam_kind_year_and_term_come_from_the_title() {
        let title = parse_title("2025-06 EGITI0GRETIYL AARDONEMi FINAL SNAVKAG");
        assert_eq!(title.kind.as_deref(), Some("Final"));
        let title = parse_title("2025 -2026 EGITM-OGRETIM YLBAHARDONEMi FINAL SNA KAGDI");
        assert_eq!(title.kind.as_deref(), Some("Final"));
        assert_eq!(title.year.as_deref(), Some("2025-2026"));
        assert_eq!(title.term.as_deref(), Some("Bahar"));
        assert_eq!(
            parse_title("2024-2025 GÜZ DÖNEMİ VİZE SINAV KÂĞIDI")
                .kind
                .as_deref(),
            Some("Vize")
        );
    }

    #[test]
    fn a_lost_letter_in_the_title_is_tolerated_for_long_words_only() {
        let title = parse_title("2025-2026 EGTM-ORETIMYL BAHARDONEMiFIAL SINAKAGD");
        assert_eq!(title.kind.as_deref(), Some("Final"));
        assert_eq!(title.year.as_deref(), Some("2025-2026"));
        assert_eq!(
            parse_title("BUTUNLEMESINAV").kind.as_deref(),
            Some("Bütünleme")
        );
        assert_eq!(parse_title("VIZF SINAV").kind, None);
    }

    #[test]
    fn group_letter_is_read() {
        assert_eq!(
            parse_group("-SINAV SORULARI -- GRUP A-").as_deref(),
            Some("A")
        );
        assert_eq!(parse_group("SINAV SORULARI GRUPB").as_deref(), Some("B"));
        assert_eq!(parse_group("SINAV SORULARI"), None);
    }

    #[test]
    fn line_runs_are_merged_into_peaks() {
        let values = [0.0, 0.9, 0.95, 0.0, 0.0, 0.0, 0.0, 0.0, 0.8, 0.1];
        assert_eq!(peaks(&values, 0.7, 2), vec![1, 8]);
    }
}

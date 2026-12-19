//! Finds where each score and the total are written in the `Soru-PÇ` table.
//!
//! Handwriting does not keep to the cells: a score crosses the row's lines,
//! is larger than its cell, leans against a column line, and the total is
//! written below the table. Reading a fixed cell box then cuts a number in
//! half or reads the neighbouring row. A small segmentation model (a U-Net
//! trained on synthetic sheets, `experiments/locator`) labels every pixel of
//! the band around the table as paper, print, score ink or total ink; each
//! column's number and the total are then cut out where they were written,
//! with the print around them painted over, for the digit recognizer.
//!
//! On 303 sheets derived from real photos (`experiments/realfill`) the
//! scores read exactly rose from 50% to 69% and the wrong values accepted
//! without a look fell from 4.9% to 3.5%.

use std::sync::Arc;

use image::RgbImage;
use tract_onnx::prelude::*;

use crate::recognition::RecognitionError;
use crate::vision::{warp_quad, Homography, Point, Rect};

/// The band the model sees, in template units (850 x 1100): from above the
/// table's mapping row to two rows below its total row, so that a total
/// written under the table is still in it.
pub const BAND: Rect = Rect {
    x: 40.0,
    y: 235.0,
    width: 770.0,
    height: 160.0,
};
/// The model's input, about one pixel per template unit.
const INPUT: (usize, usize) = (768, 160);
/// The band is cut at twice that for the crops the recognizer reads.
const SCALE: usize = 2;
const PRINT: u8 = 1;
const SCORE_INK: u8 = 2;
const TOTAL_INK: u8 = 3;
/// The crops' height, as the experiment's (twice the recognizer's input).
const CROP_HEIGHT: u32 = 64;
/// Pieces smaller than this (model pixels) are specks.
const MIN_PIECE: usize = 3;
/// How far apart (model pixels) the pieces of the total may be.
const TOTAL_REACH: f64 = 45.0;

/// A number found in the table: where it is and the crop to read.
#[derive(Debug, Clone)]
pub struct Ink {
    /// Around the ink, in template units.
    pub rect: Rect,
    /// The ink with its margin, the print around it painted over.
    pub image: RgbImage,
    /// Numbers on both sides of a printed column line were taken for this
    /// question's: the sheet has more question columns than the exam.
    pub straddles: bool,
}

/// What was found: one entry per question column, and the total.
#[derive(Debug, Clone)]
pub struct Inks {
    pub scores: Vec<Option<Ink>>,
    pub total: Option<Ink>,
}

pub struct HandwritingLocator {
    plan: Arc<TypedRunnableModel>,
    /// The model runs on up to four cores: on one it took 190 ms a frame on
    /// a laptop, twice the rest of the reading, and the camera view stuttered.
    executor: tract_linalg::multithread::Executor,
}

impl HandwritingLocator {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, RecognitionError> {
        let plan = tract_onnx::onnx()
            .model_for_read(&mut &*bytes)?
            .with_input_fact(0, f32::fact([1, 3, INPUT.1, INPUT.0]).into())?
            .into_optimized()?
            .into_runnable()?;
        let cores = std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .min(4);
        Ok(Self {
            plan,
            executor: tract_linalg::multithread::Executor::multithread_with_name(cores, "locator"),
        })
    }

    /// Finds the numbers written in the table of a sheet whose template maps
    /// to the photo by `to_photo`; `columns` are the question columns' left
    /// and right edges in template units.
    pub fn find(
        &self,
        photo: &RgbImage,
        to_photo: &Homography,
        columns: &[(f64, f64)],
    ) -> Result<Inks, RecognitionError> {
        let (w, h) = INPUT;
        let quad: [Point; 4] = BAND.corners().map(|p| to_photo.apply(p));
        let band = warp_quad(photo, &quad, (w * SCALE) as u32, (h * SCALE) as u32);
        // Each model pixel is the mean of a 2 x 2 block, as the model was
        // trained (OpenCV's area resize); a wider filter blurs printed
        // letters into the ink beside them.
        let small = RgbImage::from_fn(w as u32, h as u32, |x, y| {
            let mut sum = [0_u32; 3];
            for dy in 0..SCALE as u32 {
                for dx in 0..SCALE as u32 {
                    let p = band.get_pixel(x * SCALE as u32 + dx, y * SCALE as u32 + dy);
                    for c in 0..3 {
                        sum[c] += u32::from(p[c]);
                    }
                }
            }
            let n = (SCALE * SCALE) as u32;
            image::Rgb(sum.map(|v| ((v + n / 2) / n) as u8))
        });
        let mut data = vec![0.0_f32; 3 * h * w];
        for (x, y, pixel) in small.enumerate_pixels() {
            for channel in 0..3 {
                data[(channel * h + y as usize) * w + x as usize] =
                    f32::from(pixel[channel]) / 255.0;
            }
        }
        let input = Tensor::from_shape(&[1, 3, h, w], &data)?;
        let outputs =
            tract_linalg::multithread::multithread_tract_scope(self.executor.clone(), || {
                self.plan.run(tvec!(input.into()))
            })?;
        let logits = outputs[0].to_plain_array_view::<f32>()?;
        if logits.shape() != [1, 4, h, w] {
            return Err(RecognitionError::Model(format!(
                "unexpected locator output {:?}",
                logits.shape()
            )));
        }
        let mut classes = vec![0_u8; h * w];
        for y in 0..h {
            for x in 0..w {
                let mut best = 0;
                for c in 1..4 {
                    if logits[[0, c, y, x]] > logits[[0, best, y, x]] {
                        best = c;
                    }
                }
                classes[y * w + x] = best as u8;
            }
        }
        let paper = paper_colour(&small, &classes);
        let to_band = |x: f64| (x - BAND.x) * w as f64 / BAND.width;
        let score_pieces = pieces(&classes, w, h, SCORE_INK);
        let numbers = groups(&score_pieces);
        let scores = columns
            .iter()
            .map(|&(left, right)| {
                let (left, right) = (to_band(left), to_band(right));
                // The column's number: the groups whose ink is mostly in it
                // (the "5" of "14,5" whose comma was taken for print is a
                // group of its own), less what is not level with the biggest.
                let mut inside: Vec<&Vec<usize>> = numbers
                    .iter()
                    .filter(|group| (left..right).contains(&centre(&score_pieces, group)))
                    .collect();
                inside.sort_by_key(|group| group.iter().map(|&i| score_pieces[i].left).min());
                let members: Vec<usize> = inside.iter().copied().flatten().copied().collect();
                let straddles = straddle(&classes, w, &score_pieces, &inside);
                Some(number(&score_pieces, &members))
                    .filter(|kept| !kept.is_empty())
                    .map(|kept| Ink {
                        straddles,
                        ..cut(&band, &score_pieces, &kept, paper)
                    })
            })
            .collect();
        let total_pieces = pieces(&classes, w, h, TOTAL_INK);
        let total = total_pieces
            .iter()
            .enumerate()
            .max_by_key(|(_, p)| p.area)
            .map(|(biggest, b)| {
                let near: Vec<usize> = (0..total_pieces.len())
                    .filter(|&i| (total_pieces[i].centre().0 - b.centre().0).abs() < TOTAL_REACH)
                    .collect();
                let kept = number(&total_pieces, &near);
                debug_assert!(kept.contains(&biggest));
                cut(&band, &total_pieces, &kept, paper)
            });
        Ok(Inks { scores, total })
    }
}

/// Whether a question's column holds the numbers of two printed columns: two
/// groups of ink, each about the size of the column's biggest, a cell's width
/// apart (two digits of one number are about a digit's height apart), with
/// a printed line between them.
fn straddle(classes: &[u8], w: usize, pieces: &[Piece], groups: &[&Vec<usize>]) -> bool {
    let bounds = |group: &[usize]| Bounds {
        left: group.iter().map(|&i| pieces[i].left).min().unwrap_or(0),
        right: group.iter().map(|&i| pieces[i].right).max().unwrap_or(0),
        top: group.iter().map(|&i| pieces[i].top).min().unwrap_or(0),
        bottom: group.iter().map(|&i| pieces[i].bottom).max().unwrap_or(0),
        area: group.iter().map(|&i| pieces[i].area).sum(),
    };
    let all: Vec<Bounds> = groups.iter().map(|g| bounds(g)).collect();
    let Some(biggest) = all.iter().max_by_key(|b| b.area).copied() else {
        return false;
    };
    // Numbers: about as inky and as tall as the biggest, and level with it
    // (not a header's letters above it).
    let numbers: Vec<Bounds> = all
        .into_iter()
        .filter(|b| {
            b.area as f64 >= 0.3 * biggest.area as f64
                && b.height() as f64 >= 0.6 * biggest.height() as f64
                && b.top.max(biggest.top) <= b.bottom.min(biggest.bottom)
        })
        .collect();
    numbers.windows(2).any(|pair| {
        let (a, b) = (pair[0], pair[1]);
        let apart = (b.centre() - a.centre()).abs();
        apart >= 2.0 * a.height().max(b.height()) as f64 && line_between(classes, w, a, b)
    })
}

#[derive(Debug, Clone, Copy)]
struct Bounds {
    left: usize,
    right: usize,
    top: usize,
    bottom: usize,
    area: usize,
}

impl Bounds {
    fn height(&self) -> usize {
        self.bottom - self.top + 1
    }

    fn centre(&self) -> f64 {
        (self.left + self.right) as f64 / 2.0
    }
}

/// Whether a printed line runs down between two groups of ink, over most of
/// their height.
fn line_between(classes: &[u8], w: usize, a: Bounds, b: Bounds) -> bool {
    let (from, to) = if a.right < b.left {
        (a.right + 1, b.left)
    } else {
        (b.right + 1, a.left)
    };
    let (top, bottom) = (a.top.min(b.top), a.bottom.max(b.bottom));
    (from..to).any(|x| {
        let printed = (top..=bottom)
            .filter(|&y| {
                (x.saturating_sub(1)..=(x + 1).min(w - 1)).any(|c| classes[y * w + c] == PRINT)
            })
            .count();
        printed as f64 >= 0.8 * (bottom - top + 1) as f64
    })
}

/// One connected piece of ink, in model pixels.
#[derive(Debug, Clone)]
struct Piece {
    pixels: Vec<(usize, usize)>,
    area: usize,
    left: usize,
    top: usize,
    right: usize,
    bottom: usize,
}

impl Piece {
    fn height(&self) -> usize {
        self.bottom - self.top + 1
    }

    fn centre(&self) -> (f64, f64) {
        let n = self.pixels.len() as f64;
        let x = self.pixels.iter().map(|p| p.0 as f64).sum::<f64>() / n;
        let y = self.pixels.iter().map(|p| p.1 as f64).sum::<f64>() / n;
        (x, y)
    }
}

/// The 8-connected pieces of one class.
fn pieces(classes: &[u8], w: usize, h: usize, class: u8) -> Vec<Piece> {
    let mut seen = vec![false; w * h];
    let mut found = Vec::new();
    for start in 0..w * h {
        if seen[start] || classes[start] != class {
            continue;
        }
        seen[start] = true;
        let mut stack = vec![start];
        let mut pixels = Vec::new();
        while let Some(i) = stack.pop() {
            let (x, y) = (i % w, i / w);
            pixels.push((x, y));
            for dy in -1_i64..=1 {
                for dx in -1_i64..=1 {
                    let (nx, ny) = (x as i64 + dx, y as i64 + dy);
                    if nx < 0 || ny < 0 || nx >= w as i64 || ny >= h as i64 {
                        continue;
                    }
                    let j = ny as usize * w + nx as usize;
                    if !seen[j] && classes[j] == class {
                        seen[j] = true;
                        stack.push(j);
                    }
                }
            }
        }
        if pixels.len() < MIN_PIECE {
            continue;
        }
        let left = pixels.iter().map(|p| p.0).min().unwrap_or(0);
        let right = pixels.iter().map(|p| p.0).max().unwrap_or(0);
        let top = pixels.iter().map(|p| p.1).min().unwrap_or(0);
        let bottom = pixels.iter().map(|p| p.1).max().unwrap_or(0);
        found.push(Piece {
            area: pixels.len(),
            pixels,
            left,
            top,
            right,
            bottom,
        });
    }
    found
}

/// Pieces side by side and level with each other are one number: a "1"
/// against a column line has its middle in the next column, but belongs
/// with the digit beside it.
fn groups(pieces: &[Piece]) -> Vec<Vec<usize>> {
    let mut parent: Vec<usize> = (0..pieces.len()).collect();
    fn find(parent: &mut [usize], mut a: usize) -> usize {
        while parent[a] != a {
            parent[a] = parent[parent[a]];
            a = parent[a];
        }
        a
    }
    for a in 0..pieces.len() {
        for b in a + 1..pieces.len() {
            let (p, q) = (&pieces[a], &pieces[b]);
            let height = p.height().max(q.height()) as f64;
            // Paper between them: the right edges are inclusive.
            let gap = (q.left as f64 - p.right as f64).max(p.left as f64 - q.right as f64) - 1.0;
            let overlap = p.bottom.min(q.bottom) as f64 - p.top.max(q.top) as f64 + 1.0;
            if gap <= 0.45 * height && overlap >= 0.4 * p.height().min(q.height()) as f64 {
                let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
                parent[ra] = rb;
            }
        }
    }
    let mut by_root: std::collections::BTreeMap<usize, Vec<usize>> = Default::default();
    for i in 0..pieces.len() {
        let root = find(&mut parent, i);
        by_root.entry(root).or_default().push(i);
    }
    by_root.into_values().collect()
}

/// The ink-weighted middle of a group, across.
fn centre(pieces: &[Piece], group: &[usize]) -> f64 {
    let area: usize = group.iter().map(|&i| pieces[i].area).sum();
    group
        .iter()
        .map(|&i| pieces[i].centre().0 * pieces[i].area as f64)
        .sum::<f64>()
        / area.max(1) as f64
}

/// The written number among pieces: the biggest and those beside it that are
/// tall (a "1" is a thin stroke of little ink) or inky enough, and the small
/// marks low down among them (the point of "14.5"); specks and a header's
/// letters above the number would shrink it in its crop.
fn number(pieces: &[Piece], members: &[usize]) -> Vec<usize> {
    let Some(&biggest) = members.iter().max_by_key(|&&i| pieces[i].area) else {
        return Vec::new();
    };
    let b = &pieces[biggest];
    let height = b.height() as f64;
    let (top, bottom) = (b.top as f64, b.bottom as f64);
    members
        .iter()
        .copied()
        .filter(|&i| {
            let p = &pieces[i];
            let y = p.centre().1;
            let tall = p.height() as f64 >= 0.45 * height;
            let inky = p.area as f64 >= 0.15 * b.area as f64;
            let low_mark = y >= top + 0.5 * height && y <= bottom + 0.2 * height;
            (tall || inky || low_mark) && (y - b.centre().1).abs() <= 0.7 * height
        })
        .collect()
}

/// The paper's colour in the band: the middle of what the model calls paper.
fn paper_colour(small: &RgbImage, classes: &[u8]) -> [u8; 3] {
    let mut channels: [Vec<u8>; 3] = Default::default();
    for (i, pixel) in small.pixels().enumerate() {
        if classes[i] == 0 {
            for c in 0..3 {
                channels[c].push(pixel[c]);
            }
        }
    }
    let mut colour = [235_u8; 3];
    for c in 0..3 {
        if !channels[c].is_empty() {
            let middle = channels[c].len() / 2;
            colour[c] = *channels[c].select_nth_unstable(middle).1;
        }
    }
    colour
}

/// The number's crop from the (twice as large) band, with a quarter of its
/// height around it; whatever is not near its ink is painted with paper.
fn cut(band: &RgbImage, pieces: &[Piece], kept: &[usize], paper: [u8; 3]) -> Ink {
    let (w, h) = INPUT;
    let mut mask = vec![false; w * h];
    for &i in kept {
        for &(x, y) in &pieces[i].pixels {
            // A pixel around each, for the ink's soft edge.
            for dy in -1_i64..=1 {
                for dx in -1_i64..=1 {
                    let (nx, ny) = (x as i64 + dx, y as i64 + dy);
                    if nx >= 0 && ny >= 0 && (nx as usize) < w && (ny as usize) < h {
                        mask[ny as usize * w + nx as usize] = true;
                    }
                }
            }
        }
    }
    let left = kept.iter().map(|&i| pieces[i].left).min().unwrap_or(0);
    let right = kept.iter().map(|&i| pieces[i].right).max().unwrap_or(0);
    let top = kept.iter().map(|&i| pieces[i].top).min().unwrap_or(0);
    let bottom = kept.iter().map(|&i| pieces[i].bottom).max().unwrap_or(0);
    let margin = (bottom - top + 1) / 4 + 2;
    let x0 = left.saturating_sub(margin);
    let y0 = top.saturating_sub(margin);
    let x1 = (right + margin + 1).min(w);
    let y1 = (bottom + margin + 1).min(h);
    let image = RgbImage::from_fn(
        ((x1 - x0) * SCALE) as u32,
        ((y1 - y0) * SCALE) as u32,
        |x, y| {
            let (bx, by) = (x0 * SCALE + x as usize, y0 * SCALE + y as usize);
            if mask[(by / SCALE) * w + bx / SCALE] {
                *band.get_pixel(bx as u32, by as u32)
            } else {
                image::Rgb(paper)
            }
        },
    );
    // Brought down to the recognizer's crop height here, with a filter that
    // averages: its own resize samples two rows per output row, which drops
    // the thin strokes of a "1" or a "7" from a crop several times larger.
    let height = CROP_HEIGHT.min(image.height());
    let width = (f64::from(image.width()) * f64::from(height) / f64::from(image.height()))
        .round()
        .max(1.0) as u32;
    let image = image::imageops::resize(
        &image,
        width,
        height,
        image::imageops::FilterType::CatmullRom,
    );
    let to_template_x = |x: usize| BAND.x + x as f64 * BAND.width / w as f64;
    let to_template_y = |y: usize| BAND.y + y as f64 * BAND.height / h as f64;
    let rect = Rect {
        x: to_template_x(x0),
        y: to_template_y(y0),
        width: to_template_x(x1) - to_template_x(x0),
        height: to_template_y(y1) - to_template_y(y0),
    };
    Ink {
        rect,
        image,
        straddles: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn piece(left: usize, top: usize, right: usize, bottom: usize) -> Piece {
        let pixels: Vec<(usize, usize)> = (top..=bottom)
            .flat_map(|y| (left..=right).map(move |x| (x, y)))
            .collect();
        Piece {
            area: pixels.len(),
            pixels,
            left,
            top,
            right,
            bottom,
        }
    }

    #[test]
    fn a_one_against_a_column_line_stays_with_its_digit() {
        // "14": a thin "1" just left of a column edge at x = 50, the "4" right of it.
        let pieces = vec![
            piece(46, 10, 47, 30),
            piece(52, 10, 64, 30),
            piece(120, 10, 132, 30),
        ];
        let groups = groups(&pieces);
        assert_eq!(groups.len(), 2);
        let fourteen = groups.iter().find(|g| g.contains(&0)).unwrap();
        assert!(fourteen.contains(&1));
        assert!(centre(&pieces, fourteen) > 50.0);
    }

    #[test]
    fn numbers_on_both_sides_of_a_printed_line_straddle_it() {
        // "10 | 15": two numbers in two cells, a printed line at x = 50.
        let (w, h) = (120, 40);
        let mut classes = vec![0_u8; w * h];
        for y in 0..h {
            classes[y * w + 50] = PRINT;
        }
        let pieces = vec![piece(14, 10, 28, 30), piece(72, 10, 86, 30)];
        let (a, b) = (vec![0], vec![1]);
        assert!(straddle(&classes, w, &pieces, &[&a, &b]));
        // No line between them.
        assert!(!straddle(&vec![0_u8; w * h], w, &pieces, &[&a, &b]));
        // "18" whose digits fell into two groups: a digit's height apart.
        let close = vec![piece(36, 10, 44, 30), piece(56, 10, 66, 30)];
        assert!(!straddle(&classes, w, &close, &[&a, &b]));
        // A header's letters above the number are not a number.
        let letters = vec![piece(14, 10, 28, 30), piece(72, 0, 76, 4)];
        assert!(!straddle(&classes, w, &letters, &[&a, &b]));
    }

    #[test]
    fn the_point_of_a_half_score_stays_in_the_number() {
        // "4.5": two digits and a small point on their baseline between them.
        let pieces = vec![
            piece(40, 10, 52, 30),
            piece(55, 28, 56, 29),
            piece(60, 10, 72, 30),
        ];
        let groups = groups(&pieces);
        assert_eq!(groups.len(), 1);
        let mut kept = number(&pieces, &groups[0]);
        kept.sort();
        assert_eq!(kept, vec![0, 1, 2]);
    }

    #[test]
    fn specks_and_header_letters_are_left_out_of_a_number() {
        // A digit, a thin tall "1" beside it, a speck and a small letter above.
        let pieces = vec![
            piece(60, 20, 72, 40),
            piece(52, 20, 53, 40),
            piece(80, 22, 80, 23),
            piece(61, 2, 64, 5),
        ];
        let kept = number(&pieces, &[0, 1, 2, 3]);
        assert_eq!(kept, vec![0, 1]);
    }
}

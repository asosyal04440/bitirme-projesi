//! On-device reader for handwritten digit cells (scores, the `Not:` total and
//! the student number), running the ONNX model trained by `tools/recognizer`.
//!
//! Preprocessing and decoding mirror `tools/recognizer/model.py`; the parity
//! test (`tests/recognizer_parity.rs`) checks both against outputs of the
//! Python reference.

use std::fmt;
use std::path::Path;
use std::sync::Arc;

use tract_onnx::prelude::*;
use tract_onnx::tract_core::dims;

/// Classes after the CTC blank. `.` is any decimal separator; `~` means a
/// crossed-out correction is present in the cell.
pub const ALPHABET: &str = "0123456789.~";
pub const INPUT_HEIGHT: usize = 32;
pub const MIN_WIDTH: usize = 16;
pub const MAX_WIDTH: usize = 512;
const WIDTH_MULTIPLE: usize = 4;
/// Input columns per output frame (two 2x poolings along the width).
const FRAME_STRIDE: usize = 4;
/// Light normalization (`normalize_light` in model.py): the window the paper's
/// brightness is estimated over, the shares of the grey levels stretched to
/// black and kept white, and the largest contrast gain.
const LIGHT_WINDOW: usize = 9;
const LIGHT_LOW: f64 = 0.01;
const LIGHT_HIGH: f64 = 0.99;
const LIGHT_MAX_GAIN: f32 = 8.0;
/// ONNX metadata key that marks a model trained on light-normalized input.
const LIGHT_METADATA: &str = "onnx.metadata_props.light_normalized";
/// With a light-normalized model added (`with_light_model`), it reads every
/// score and total cell first (a student number: see `read`); the plain
/// model is asked too when the light model's least
/// certain character is below this and the crop is neither dark (median paper
/// brightness below `HARD_PAPER`) nor faint (1st to 99th percentile grey range
/// below `HARD_CONTRAST`), and the more confident of the two readings is kept.
/// Chosen on real bank checks (ORAND-CAR-2014), CVL strings under synthetic
/// degradations and the synthetic sheets' crops: the light model reads real
/// paper and bad photos far better, the plain one keeps the edge on the
/// synthetic sheets' clean cells.
const LIGHT_TRUSTED_FROM: f32 = 0.9;
const HARD_PAPER: f32 = 150.0;
const HARD_CONTRAST: f32 = 40.0;

#[derive(Debug, Clone, Copy)]
pub struct RgbImage<'a> {
    width: usize,
    height: usize,
    pixels: &'a [u8],
}

impl<'a> RgbImage<'a> {
    /// `pixels` are row-major RGB bytes, `width * height * 3` long.
    pub fn new(width: usize, height: usize, pixels: &'a [u8]) -> Result<Self, RecognitionError> {
        if width == 0 || height == 0 {
            return Err(RecognitionError::InvalidImage("image is empty"));
        }
        if pixels.len() != width * height * 3 {
            return Err(RecognitionError::InvalidImage(
                "pixel buffer does not match width * height * 3",
            ));
        }
        Ok(Self {
            width,
            height,
            pixels,
        })
    }

    fn channel(&self, x: usize, y: usize, c: usize) -> f32 {
        f32::from(self.pixels[(y * self.width + x) * 3 + c])
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct CellReading {
    /// Decoded text, e.g. `17`, `7.5`, `~14` (corrected to 14) or empty (blank cell).
    pub text: String,
    /// Probability of the least certain character read (see [`decode`]).
    pub confidence: f32,
}

impl CellReading {
    pub fn is_blank(&self) -> bool {
        self.text.is_empty()
    }

    pub fn has_correction(&self) -> bool {
        self.text.contains('~')
    }

    /// The text without correction markers, for parsing as a score or number.
    pub fn value_text(&self) -> String {
        self.text.replace('~', "")
    }
}

#[derive(Debug)]
pub enum RecognitionError {
    InvalidImage(&'static str),
    Model(String),
}

impl fmt::Display for RecognitionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidImage(reason) => write!(f, "invalid cell image: {reason}"),
            Self::Model(reason) => write!(f, "recognizer model error: {reason}"),
        }
    }
}

impl std::error::Error for RecognitionError {}

impl From<TractError> for RecognitionError {
    fn from(error: TractError) -> Self {
        Self::Model(format!("{error:#}"))
    }
}

/// A preprocessed crop: 3 x INPUT_HEIGHT x `width`, values in [-1, 1].
#[derive(Debug, Clone, PartialEq)]
pub struct CellTensor {
    pub width: usize,
    pub data: Vec<f32>,
}

fn target_width(height: usize, width: usize) -> usize {
    // Round half up, exactly like `math.floor(x + 0.5)` in model.py.
    let scaled = (width as f64 * INPUT_HEIGHT as f64 / height as f64 + 0.5).floor() as usize;
    scaled.clamp(MIN_WIDTH, MAX_WIDTH)
}

/// Pixel-centre aligned bilinear resize with edge clamping, then (`light`)
/// light normalization, white padding on the right to a multiple of 4 and
/// scaling to [-1, 1] (channel-major).
pub fn preprocess(image: &RgbImage<'_>, light: bool) -> CellTensor {
    let (resized, width) = resize(image);
    to_tensor(resized, width, light)
}

/// The bilinear resize to the input height: pixels in [0, 255],
/// channel-major, and their width.
fn resize(image: &RgbImage<'_>) -> (Vec<f32>, usize) {
    let width = target_width(image.height, image.width);
    let source = |position: usize, target: usize, size: usize| {
        let coordinate = ((position as f64 + 0.5) * size as f64 / target as f64 - 0.5)
            .clamp(0.0, (size - 1) as f64);
        let low = coordinate.floor() as usize;
        (
            low,
            (low + 1).min(size - 1),
            (coordinate - low as f64) as f32,
        )
    };
    let rows: Vec<_> = (0..INPUT_HEIGHT)
        .map(|y| source(y, INPUT_HEIGHT, image.height))
        .collect();
    let columns: Vec<_> = (0..width).map(|x| source(x, width, image.width)).collect();

    // Resized pixels in [0, 255], channel-major, `width` wide.
    let mut resized = vec![0.0_f32; 3 * INPUT_HEIGHT * width];
    for c in 0..3 {
        for (y, &(y0, y1, wy)) in rows.iter().enumerate() {
            for (x, &(x0, x1, wx)) in columns.iter().enumerate() {
                let top = image.channel(x0, y0, c) * (1.0 - wx) + image.channel(x1, y0, c) * wx;
                let bottom = image.channel(x0, y1, c) * (1.0 - wx) + image.channel(x1, y1, c) * wx;
                resized[(c * INPUT_HEIGHT + y) * width + x] = top * (1.0 - wy) + bottom * wy;
            }
        }
    }
    (resized, width)
}

/// (`light`) light normalization, white padding on the right to a multiple of
/// 4 and scaling to [-1, 1].
fn to_tensor(mut resized: Vec<f32>, width: usize, light: bool) -> CellTensor {
    if light {
        normalize_light(&mut resized, width);
    }
    let padded = width.div_ceil(WIDTH_MULTIPLE) * WIDTH_MULTIPLE;
    let mut data = vec![1.0_f32; 3 * INPUT_HEIGHT * padded];
    for c in 0..3 {
        for y in 0..INPUT_HEIGHT {
            for x in 0..width {
                data[(c * INPUT_HEIGHT + y) * padded + x] =
                    resized[(c * INPUT_HEIGHT + y) * width + x] / 127.5 - 1.0;
            }
        }
    }
    CellTensor {
        width: padded,
        data,
    }
}

/// Evens out the lighting of a resized crop (channel-major, `width` wide,
/// values in [0, 255]), exactly as `normalize_light` in model.py: dark
/// exposure, a shadow over part of the cell and a pale pen all come out as
/// dark ink on white paper. The paper's brightness is the greyscale closing of
/// each channel over a LIGHT_WINDOW square clipped to the image; the crop is
/// divided by it, then stretched about the paper.
fn normalize_light(pixels: &mut [f32], width: usize) {
    let plane = INPUT_HEIGHT * width;
    for c in 0..3 {
        let channel = &mut pixels[c * plane..(c + 1) * plane];
        let paper = paper_brightness(channel, width);
        for (value, paper) in channel.iter_mut().zip(&paper) {
            *value = (*value / paper.max(1.0) * 255.0).min(255.0);
        }
    }
    let mut grey = grey_levels(pixels, plane);
    grey.sort_by(f32::total_cmp);
    let at = |share: f64| grey[(share * (plane - 1) as f64).floor() as usize];
    let (low, high) = (at(LIGHT_LOW), at(LIGHT_HIGH));
    let gain = 255.0 / (high - low).max(255.0 / LIGHT_MAX_GAIN);
    for value in pixels.iter_mut() {
        *value = (255.0 - (high - *value) * gain).clamp(0.0, 255.0);
    }
}

/// Mean of the three channels at each pixel.
fn grey_levels(pixels: &[f32], plane: usize) -> Vec<f32> {
    (0..plane)
        .map(|i| (pixels[i] + pixels[plane + i] + pixels[2 * plane + i]) / 3.0)
        .collect()
}

/// Whether a resized crop is dark or faint enough for the light-normalized
/// model (see `HARD_PAPER`, `HARD_CONTRAST`).
fn hard_light(pixels: &[f32], width: usize) -> bool {
    let plane = INPUT_HEIGHT * width;
    let mut paper = vec![0.0_f32; plane];
    for c in 0..3 {
        let closed = paper_brightness(&pixels[c * plane..(c + 1) * plane], width);
        for (sum, value) in paper.iter_mut().zip(closed) {
            *sum += value / 3.0;
        }
    }
    paper.sort_by(f32::total_cmp);
    let mut grey = grey_levels(pixels, plane);
    grey.sort_by(f32::total_cmp);
    // Linear interpolation between ranks, as numpy's percentile and median.
    let at = |sorted: &[f32], share: f32| {
        let position = share * (sorted.len() - 1) as f32;
        let low = position.floor() as usize;
        let high = (low + 1).min(sorted.len() - 1);
        sorted[low] + (sorted[high] - sorted[low]) * (position - low as f32)
    };
    at(&paper, 0.5) < HARD_PAPER || at(&grey, 0.99) - at(&grey, 0.01) < HARD_CONTRAST
}

/// The paper's brightness under each pixel of one channel: the greyscale
/// closing (maximum, then minimum) over a LIGHT_WINDOW square clipped to the
/// image, which removes the pen strokes.
fn paper_brightness(channel: &[f32], width: usize) -> Vec<f32> {
    let height = INPUT_HEIGHT;
    let reach = LIGHT_WINDOW / 2;
    // Separable maximum or minimum over the window, clipped to the image.
    let filter = |plane: &[f32], pick: fn(f32, f32) -> f32| -> Vec<f32> {
        let mut across = vec![0.0_f32; plane.len()];
        for y in 0..height {
            for x in 0..width {
                let (from, to) = (x.saturating_sub(reach), (x + reach).min(width - 1));
                across[y * width + x] = (from + 1..=to).fold(plane[y * width + from], |m, i| {
                    pick(m, plane[y * width + i])
                });
            }
        }
        let mut out = vec![0.0_f32; plane.len()];
        for y in 0..height {
            let (from, to) = (y.saturating_sub(reach), (y + reach).min(height - 1));
            for x in 0..width {
                out[y * width + x] = (from + 1..=to).fold(across[from * width + x], |m, j| {
                    pick(m, across[j * width + x])
                });
            }
        }
        out
    };
    filter(&filter(channel, f32::max), f32::min)
}

/// Which field a crop comes from; it limits the characters decoding may emit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CellKind {
    Score,
    DeclaredTotal,
    /// Digits only: a student number never has a decimal point or a correction.
    StudentNumber,
}

impl CellKind {
    pub fn allowed(self) -> &'static str {
        match self {
            Self::Score | Self::DeclaredTotal => ALPHABET,
            Self::StudentNumber => "0123456789",
        }
    }
}

/// Greedy CTC decoding of a (frames x classes) probability matrix over the
/// blank and the `allowed` characters; other classes are ignored, not
/// renormalised, so probability spent on an impossible character lowers the
/// confidence.
///
/// The confidence is that of the least certain character read: each
/// character's best frame. Hesitation in the blank frames between characters
/// is ignored, which tells right readings from wrong ones much better (on
/// real handwriting, wrong readings are found 0.84 of the time instead of
/// 0.71 as the minimum over all frames; `tools/recognizer/calibrate.py`). A
/// cell read as blank keeps the minimum over all frames. Probability spent on
/// characters the field cannot hold still counts: the confidence is at most
/// the smallest share any frame leaves to the allowed ones.
pub fn decode(probabilities: &[f32], classes: usize, allowed: &str) -> CellReading {
    let alphabet: Vec<char> = ALPHABET.chars().collect();
    let usable: Vec<bool> = (0..classes)
        .map(|class| {
            class == 0
                || alphabet
                    .get(class - 1)
                    .is_some_and(|c| allowed.contains(*c))
        })
        .collect();
    let mut text = String::new();
    let mut any_frame = if probabilities.is_empty() {
        0.0
    } else {
        1.0_f32
    };
    let mut characters = 1.0_f32;
    let mut allowed_share = 1.0_f32;
    let mut run = 0.0_f32;
    let mut previous = 0;
    for frame in probabilities.chunks_exact(classes) {
        let (best, probability) = frame
            .iter()
            .copied()
            .enumerate()
            .filter(|&(class, _)| usable[class])
            .fold(
                (0, f32::MIN),
                |acc, item| if item.1 > acc.1 { item } else { acc },
            );
        any_frame = any_frame.min(probability);
        allowed_share = allowed_share.min(
            frame
                .iter()
                .enumerate()
                .filter(|&(class, _)| usable[class])
                .map(|(_, p)| p)
                .sum(),
        );
        if best != previous && previous != 0 {
            characters = characters.min(run);
        }
        if best != 0 && best != previous {
            text.push(alphabet[best - 1]);
            run = probability;
        } else if best != 0 {
            run = run.max(probability);
        }
        previous = best;
    }
    if previous != 0 {
        characters = characters.min(run);
    }
    let confidence = if text.is_empty() {
        any_frame
    } else {
        characters.min(allowed_share)
    };
    CellReading { text, confidence }
}

/// Confidence from which the recognizer's scores and totals are accepted
/// without the instructor, measured with `tools/recognizer/calibrate.py`
/// (synthetic sheets with real digit strokes): with the per-character
/// confidence of [`decode`], scores 88% accepted at 98.1% right, totals 73% at
/// 97.2% (the minimum over frames at 0.8 accepted 84% at 96.6% and 75% at
/// 94.6%). Totals are also checked against the sum of the scores.
pub const ACCEPTED_FROM: f32 = 0.98;
/// The same for student numbers (real handwritten numbers of writers the
/// model never saw): 76% accepted at 92.7% right (before: 60% at 90.5%);
/// numbers are also checked against the roster.
pub const NUMBER_ACCEPTED_FROM: f32 = 0.95;

/// The application's recognition policy with the recognizer's calibrated
/// thresholds for the fields it reads.
pub fn recognition_policy() -> exam_application::recognition_policy::RecognitionPolicy {
    use exam_application::recognition_policy::{RecognitionFieldKind, RecognitionPolicy};
    [
        (RecognitionFieldKind::Score, ACCEPTED_FROM),
        (RecognitionFieldKind::DeclaredTotal, ACCEPTED_FROM),
        (RecognitionFieldKind::StudentNumber, NUMBER_ACCEPTED_FROM),
    ]
    .into_iter()
    .fold(RecognitionPolicy::default(), |policy, (kind, threshold)| {
        policy
            .with_minimum_confidence(kind, threshold)
            .expect("a probability")
    })
}

pub struct CellRecognizer {
    plan: Arc<TypedRunnableModel>,
    light: bool,
    /// A light-normalized model that reads first (see `LIGHT_TRUSTED_FROM`).
    light_model: Option<Box<CellRecognizer>>,
}

impl CellRecognizer {
    pub fn load(path: impl AsRef<Path>) -> Result<Self, RecognitionError> {
        Self::from_model(tract_onnx::onnx().model_for_path(path)?)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, RecognitionError> {
        Self::from_model(tract_onnx::onnx().model_for_read(&mut &*bytes)?)
    }

    fn from_model(model: InferenceModel) -> Result<Self, RecognitionError> {
        // A model trained on light-normalized crops says so in its metadata.
        let light = model
            .properties
            .get(LIGHT_METADATA)
            .and_then(|value| {
                value
                    .try_as_plain_ram()
                    .ok()?
                    .to_scalar::<String>()
                    .ok()
                    .map(|v| v == "true")
            })
            .unwrap_or(false);
        // The width stays symbolic, so one optimized plan serves every crop size.
        let width = model.sym("W");
        let plan = model
            .with_input_fact(0, f32::fact(dims!(1, 3, INPUT_HEIGHT, width)).into())?
            .into_optimized()?
            .into_runnable()?;
        Ok(Self {
            plan,
            light,
            light_model: None,
        })
    }

    /// Reads with `light_model` (a light-normalized model) first and with
    /// this one where that is unsure (see `LIGHT_TRUSTED_FROM`).
    pub fn with_light_model(mut self, light_model: CellRecognizer) -> Self {
        self.light_model = Some(Box::new(light_model));
        self
    }

    /// Whether crops are light-normalized before this model reads them.
    pub fn light(&self) -> bool {
        self.light
    }

    pub fn read(
        &self,
        image: &RgbImage<'_>,
        kind: CellKind,
    ) -> Result<CellReading, RecognitionError> {
        let (resized, width) = resize(image);
        let Some(light_model) = &self.light_model else {
            return self.run(to_tensor(resized, width, self.light), kind);
        };
        let hard = hard_light(&resized, width);
        if kind == CellKind::StudentNumber {
            // Eleven digits are seldom all read with high confidence, so
            // confidence says little about which model read a number right;
            // on the synthetic sheets the plain model reads clean numbers
            // better. The light model reads the dark and faint ones.
            return if hard {
                light_model.run(to_tensor(resized, width, light_model.light), kind)
            } else {
                self.run(to_tensor(resized, width, self.light), kind)
            };
        }
        let light = light_model.run(to_tensor(resized.clone(), width, light_model.light), kind)?;
        if light.confidence >= LIGHT_TRUSTED_FROM || hard {
            return Ok(light);
        }
        let plain = self.run(to_tensor(resized, width, self.light), kind)?;
        Ok(if plain.confidence > light.confidence {
            plain
        } else {
            light
        })
    }

    fn run(&self, tensor: CellTensor, kind: CellKind) -> Result<CellReading, RecognitionError> {
        let input = Tensor::from_shape(&[1, 3, INPUT_HEIGHT, tensor.width], &tensor.data)?;
        let outputs = self.plan.run(tvec!(input.into()))?;
        let output = &outputs[0];
        let shape = output.shape();
        if shape.len() != 3 || shape[1] != tensor.width / FRAME_STRIDE {
            return Err(RecognitionError::Model(format!(
                "unexpected output shape {shape:?}"
            )));
        }
        let probabilities = output.try_as_plain_ram()?.as_slice::<f32>()?;
        Ok(decode(probabilities, shape[2], kind.allowed()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A resized crop: `paper` everywhere, `ink` in a stroke across the middle.
    fn crop(paper: f32, ink: f32) -> (Vec<f32>, usize) {
        let width = 64;
        let mut pixels = vec![paper; 3 * INPUT_HEIGHT * width];
        for c in 0..3 {
            for y in 12..20 {
                for x in 8..56 {
                    pixels[(c * INPUT_HEIGHT + y) * width + x] = ink;
                }
            }
        }
        (pixels, width)
    }

    #[test]
    fn dark_and_faint_crops_go_to_the_light_model() {
        let (clean, width) = crop(235.0, 30.0);
        assert!(!hard_light(&clean, width));
        let (dark, width) = crop(90.0, 10.0);
        assert!(hard_light(&dark, width));
        let (faint, width) = crop(235.0, 210.0);
        assert!(hard_light(&faint, width));
    }

    #[test]
    fn light_normalization_turns_a_dark_crop_into_ink_on_white() {
        let (mut dark, width) = crop(90.0, 10.0);
        normalize_light(&mut dark, width);
        let plane = INPUT_HEIGHT * width;
        assert!(dark[..plane].iter().all(|&v| (0.0..=255.0).contains(&v)));
        assert!(dark[2 * width] > 250.0, "paper becomes white");
        assert!(dark[16 * width + 30] < 40.0, "ink stays dark");
    }
}

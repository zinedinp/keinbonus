//! Conversions through light (another curve or other primaries), bit for
//! bit the [reference](crate::convert), with tables and bounds instead of
//! a power function per sample.
//!
//! RGB, per channel (GBR matrix, 4:4:4 or one plane, up to [`MAX_BITS`]):
//!
//! - Code to light: a [`DecodeTable`] of the reference's own values, one
//!   per code (the input is discrete, so this is exact).
//! - Gamut, tone mapping, clipping: [`Converter::light_of_nits`]'s
//!   operations, rebuilt as it builds them (so its values, checked on
//!   probes).
//! - Light to code: an [`EncodeTable`]. The code rises with the light, so
//!   each code begins at a boundary, found by bisection over the `f64`
//!   values: kept as a window a billionth of a code wide, inside which the
//!   reference itself decides (it may wobble there by an ulp). A cubic per
//!   octave guesses the code, the windows correct it: exact whatever the
//!   guess, which only sets the speed.
//!
//! Where a matrix mixes the signals, the path bounds what it doesn't
//! compute, and decides a code only where the bounds do:
//!
//! - YCbCr sources: `R'G'B'` from the reference's own signals (its
//!   dequantization, chroma upsampling and matrix, called as it calls
//!   them), then bounds of the light from a bracket table (the reference's
//!   values at points, and between them chords: a curve convex there lies
//!   below its chord and above its tangents, whose slopes short secants
//!   past the segment's ends bound), through
//!   the gamut matrix (midpoint and radius) and the clipping as intervals.
//!   Where a table has no bounds (a segment with a change of formula, near
//!   black), the curve's own value at a point, or its values at an
//!   interval's ends within one formula (each is monotone).
//! - YCbCr targets: bounds of `R'G'B'` from a bracket table (light to
//!   signal is concave), through the matrix as intervals, to bounds of the
//!   code before rounding. Where both ends round to one code, it is the
//!   reference's; else the reference computes the pixel.
//! - Subsampled targets: the colour differences' bounds at full resolution
//!   go through the reference's downsampling filter (positive weights:
//!   bounds stay bounds). Where a subsampled code is undecided, the
//!   reference's values of the pixels under the filter are computed and
//!   filtered in the reference's order: the reference's `f64`s.
//! - HLG: scene light per code or from a bracket table; the OOTF and its
//!   inverse on bounds, the gain's power of luminance from a bracket table
//!   (or one `pow` with a derivative bound); at a code still undecided, the
//!   exact inverse OOTF, then the reference.
//! - Tone mapping (BT.2390's EETF, per component after the gamut): into
//!   per-channel codes, the [`EncodeTable`] is of the whole composite
//!   (EETF, clipping, encoding: monotone), so the light it takes is the
//!   gamut's, exact or as bounds. Elsewhere the EETF goes on bounds:
//!   below the knee (a PQ round trip) the light itself within a certified
//!   relative bound per octave; above, through PQ by bracket tables, the
//!   spline at the ends (it is monotone where the paths take it, see
//!   `ToneBounds`).
//! - RGB to RGB without a gamut matrix or HLG: every channel's code
//!   depends on its code alone, so a table of the reference's codes per
//!   code is the conversion.
//!
//! A result is either decided by bounds holding the reference's value or
//! computed by the reference's own functions on the reference's own
//! inputs. Exact as long as the reference's own rounding stays below
//! [`MARGIN`] (codes) and its curves within 2^-40 (relative) of the
//! functions they compute (libm's are within an ulp, 2^-52); the tests
//! compare whole images, every 8-bit colour, every code and every window
//! edge with the reference, and every fallback alone.
//!
//! Tables per curve and depth: `8 * 2^n` bytes to decode, `16 * 2^n` to
//! encode (at 10 bits 8 and 16 KiB, with the cubics about 25 KiB, within
//! L1d; at 12 bits 96 KiB, in L2). Bracket tables, 24 bytes a point:
//! 24 KiB an octave to decode (about 16 octaves), 6 KiB to encode (up to
//! 57); only the octaves the light visits are read.
//!
//! Linear matrices only (GBR, NCL, YCgCo, YDzDx): constant luminance,
//! ICtCp and IPT-C2 mix through light themselves, YCgCo-R lifts codes.

mod bracket;
mod one;
mod table;
#[cfg(test)]
mod tests;
mod tone;

pub use table::{DecodeTable, EncodeTable, MARGIN};

use alloc::vec;
use alloc::vec::Vec;

use bracket::{Bracket, REL, Shape};
use one::Component;
use tone::ToneBounds;

use crate::chroma::{self, ChromaFormat, Downsample};
use crate::convert::{Converter, Format, Gamut, Options};
use crate::hdr::{self, Eetf, Luminance, ToneMap};
use crate::image::Image;
use crate::math::{self, Mat3};
use crate::matrix::Matrix;
use crate::quant::{self, Range, Signal};
use crate::transfer::Curve;
use crate::{Colour, Error};

use super::{DownPlan, MAX_BITS, quant_affine};

/// The quantization of each plane, as the reference chooses it (the one
/// place this module decides it).
fn signals(c: &Colour) -> [Signal; 3] {
    c.matrix.signals()
}

/// Whether a side is coded RGB per channel: GBR, every sample its own
/// (4:4:4 or one plane), within the tables' depth.
fn per_channel(c: &Colour, f: Format) -> bool {
    matches!(c.matrix, Matrix::Identity)
        && matches!(f.chroma, ChromaFormat::Yuv444 | ChromaFormat::Monochrome)
        && f.depth.bits() <= MAX_BITS
}

/// Where a curve changes formula (positive inputs): its signal-to-light
/// side (`to_nits`), and its light-to-signal side (`from_nits`, in cd/m²
/// for SDR white `w`).
fn joints(curve: Curve, w: f64, to_light: bool) -> Vec<f64> {
    let srgb = 0.003_130_8;
    let smpte240 = 0.0228;
    match (curve, to_light) {
        (Curve::Srgb, true) => vec![12.92 * srgb],
        (Curve::Srgb, false) => vec![srgb * w],
        (Curve::Smpte240, true) => vec![4.0 * smpte240],
        (Curve::Smpte240, false) => vec![smpte240 * w],
        (Curve::Log100, false) => vec![0.01 * w],
        (Curve::Log316, false) => vec![math::sqrt(10.0) / 1000.0 * w],
        (Curve::Hlg, true) => vec![0.5],
        (Curve::Hlg, false) => vec![1.0 / 12.0],
        _ => Vec::new(),
    }
}

/// Bounds of `x^p` over `[lo, hi]` (`0 < lo`, `|p| <= 1`) from one `pow`:
/// with `r = x / m` for the midpoint `m`, `|r^p - 1| <= |p| d / (1 - d)^2`
/// where `|r - 1| <= d` (mean value theorem), widened by the noise of two
/// `pow`s.
fn pow_bounds(lo: f64, hi: f64, p: f64) -> Option<(f64, f64)> {
    let m = f64::midpoint(lo, hi);
    let g = math::pow(m, p);
    let d = (hi - lo) / m * (0.5 + REL) + REL;
    if !(lo > 0.0 && d <= 0.25 && g.is_finite() && g > 0.0) {
        return None;
    }
    let k = p.abs() * d / ((1.0 - d) * (1.0 - d)) + 8.0 * REL;
    Some((g * (1.0 - k), g * (1.0 + k)))
}

/// The larger of two numbers, neither NaN (one instruction, where
/// `f64::max` takes several for NaN).
#[inline(always)]
fn max(x: f64, y: f64) -> f64 {
    if x > y { x } else { y }
}

/// The smaller of two numbers, neither NaN.
#[inline(always)]
fn min(x: f64, y: f64) -> f64 {
    if x < y { x } else { y }
}

/// [`math::apply`]: the same operations in the same order (so the same
/// values), inlined.
#[inline(always)]
fn apply(m: &Mat3, v: [f64; 3]) -> [f64; 3] {
    let row = |r: [f64; 3]| r[0] * v[0] + r[1] * v[1] + r[2] * v[2];
    [row(m[0]), row(m[1]), row(m[2])]
}

/// Bounds of `a . x` for `x` in `[lo, hi]`, widened by the noise.
fn dot_bounds(a: [f64; 3], lo: [f64; 3], hi: [f64; 3]) -> (f64, f64) {
    let (mut l, mut h, mut size) = (0.0, 0.0, 0.0);
    for j in 0..3 {
        let (x, y) = if a[j] >= 0.0 {
            (lo[j], hi[j])
        } else {
            (hi[j], lo[j])
        };
        l += a[j] * x;
        h += a[j] * y;
        size += a[j].abs() * lo[j].abs().max(hi[j].abs());
    }
    let slack = REL * size;
    (l - slack, h + slack)
}

/// Bounds of `m x` for `x` in `[lo, hi]` (`lo <= hi`), from the midpoint
/// `c` and radius `r`: `m c -+ |m| r`, without branches. Each row widened
/// by `REL |m| (|c| + r)`, `REL` of the largest products: far above both
/// this evaluation's rounding (the midpoint's and radius' included, a few
/// ulps) and the reference's (a few ulps of its products).
#[inline(always)]
fn mat_bounds(m: &Mat3, lo: [f64; 3], hi: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    // Bounds are finite, far from overflow and underflow: one rounding,
    // without `f64::midpoint`'s branches.
    let c = [
        0.5 * lo[0] + 0.5 * hi[0],
        0.5 * lo[1] + 0.5 * hi[1],
        0.5 * lo[2] + 0.5 * hi[2],
    ];
    let r = [
        (hi[0] - lo[0]) * 0.5,
        (hi[1] - lo[1]) * 0.5,
        (hi[2] - lo[2]) * 0.5,
    ];
    let size = [c[0].abs() + r[0], c[1].abs() + r[1], c[2].abs() + r[2]];
    let (mut l, mut h) = ([0.0; 3], [0.0; 3]);
    for k in 0..3 {
        let a = m[k];
        let mid = a[0] * c[0] + a[1] * c[1] + a[2] * c[2];
        let (a0, a1, a2) = (a[0].abs(), a[1].abs(), a[2].abs());
        let rad = a0 * r[0] + a1 * r[1] + a2 * r[2];
        let slack = REL * (a0 * size[0] + a1 * size[1] + a2 * size[2]);
        l[k] = mid - rad - slack;
        h[k] = mid + rad + slack;
    }
    (l, h)
}

/// The HLG OOTF's constants, for bounds.
#[derive(Debug, Clone, PartialEq)]
struct Hlg {
    peak: f64,
    /// `1 / peak`.
    inv_peak: f64,
    luma: [f64; 3],
    /// The gain's exponent: `gamma - 1` (the OOTF) or `(gamma - 1) /
    /// gamma` (its inverse).
    e: f64,
    /// The gain's power of luminance, `x^(gamma - 1)` (the OOTF) or
    /// `x^((gamma - 1) / gamma)` (its inverse), as a bracket table where
    /// the exponent lies in `(0, 1)` (concave); else `pow` bounds.
    power: Option<Bracket>,
}

impl Hlg {
    fn new(lum: &Luminance, luma: [f64; 3], inverse: bool) -> Self {
        let gamma = hdr::hlg_system_gamma(lum.hlg_peak);
        let e = if inverse {
            (gamma - 1.0) / gamma
        } else {
            gamma - 1.0
        };
        let power = (e > 0.0 && e < 1.0)
            .then(|| {
                Bracket::new(&bracket::Curve {
                    f: |x: f64| math::pow(x.max(0.0), e),
                    shape: Shape::Concave,
                    k: 8,
                    joints: &[],
                    last: 1,
                    lowest: -30,
                    tol: 1e-6,
                    unit: 1.0,
                })
            })
            .flatten();
        Self {
            peak: lum.hlg_peak,
            inv_peak: 1.0 / lum.hlg_peak,
            luma,
            e,
            power,
        }
    }

    /// Bounds of `x^e` over `[lo, hi]` (`e` the table's exponent), both
    /// positive (the gains divide and multiply).
    #[inline]
    fn power(&self, lo: f64, hi: f64) -> Option<(f64, f64)> {
        let (glo, ghi) = match &self.power {
            Some(b) => b.span(lo, hi)?,
            None => pow_bounds(lo, hi, self.e)?,
        };
        (glo > 0.0 && glo <= ghi && ghi.is_finite()).then_some((glo, ghi))
    }

    /// Scene to display light: [`hdr::hlg_ootf`] on bounds. Where the
    /// luminance is at most 0, so is the reference's, which gives black.
    #[inline]
    fn ootf(&self, lo: [f64; 3], hi: [f64; 3]) -> Option<([f64; 3], [f64; 3])> {
        let (ylo, yhi) = dot_bounds(self.luma, lo, hi);
        if yhi <= 0.0 {
            return Some(([0.0; 3], [0.0; 3]));
        }
        if !(self.e.abs() <= 1.0 && ylo > 0.0) {
            return None;
        }
        let (glo, ghi) = self.power(ylo, yhi)?;
        let (glo, ghi) = (self.peak * glo * (1.0 - REL), self.peak * ghi * (1.0 + REL));
        let mut out = (lo, hi);
        for c in 0..3 {
            let l = lo[c] * if lo[c] >= 0.0 { glo } else { ghi };
            let h = hi[c] * if hi[c] >= 0.0 { ghi } else { glo };
            out.0[c] = l - REL * l.abs();
            out.1[c] = h + REL * h.abs();
        }
        Some(out)
    }

    /// Display to scene light: [`hdr::hlg_inverse_ootf`] on bounds. Its
    /// gain is `peak (Yd / peak)^((gamma - 1) / gamma)`; black where the
    /// luminance is at most 0, as in [`ootf`](Self::ootf). Divisions as
    /// products with reciprocals (two roundings, within the widening).
    #[inline]
    fn inverse(&self, lo: [f64; 3], hi: [f64; 3]) -> Option<([f64; 3], [f64; 3])> {
        let (ylo, yhi) = dot_bounds(self.luma, lo, hi);
        if yhi <= 0.0 {
            return Some(([0.0; 3], [0.0; 3]));
        }
        if !(self.e.abs() <= 1.0 && ylo > 0.0) {
            return None;
        }
        let (glo, ghi) = self.power(
            ylo * self.inv_peak * (1.0 - REL),
            yhi * self.inv_peak * (1.0 + REL),
        )?;
        // Bounds of the gain's reciprocal.
        let (rlo, rhi) = (
            (1.0 - REL) / (self.peak * ghi * (1.0 + REL)),
            (1.0 + REL) / (self.peak * glo * (1.0 - REL)),
        );
        let mut out = (lo, hi);
        for c in 0..3 {
            let l = lo[c] * if lo[c] >= 0.0 { rlo } else { rhi };
            let h = hi[c] * if hi[c] >= 0.0 { rhi } else { rlo };
            out.0[c] = l - REL * l.abs();
            out.1[c] = h + REL * h.abs();
        }
        Some(out)
    }
}

/// [`Converter::light_of_nits`] rebuilt, and on bounds: the gamut matrix
/// as intervals, the EETF through [`ToneBounds`], then the clipping
/// (monotone).
#[derive(Debug, Clone, PartialEq)]
struct LightBounds {
    gamut: Option<Mat3>,
    eetf: Option<(Eetf, ToneBounds)>,
    peak: f64,
    floor: f64,
}

impl LightBounds {
    /// The converter's steps, rebuilt as it builds them; `None` where the
    /// EETF has no bounds, or the steps don't give the converter's results
    /// on probes.
    fn new(converter: &Converter, options: &Options) -> Option<Self> {
        let (from, to) = (converter.from(), converter.to());
        let same_primaries = from.cicp.primaries == to.cicp.primaries
            || from.primaries.chromaticities == to.primaries.chromaticities;
        let peak = hdr::peak(to.curve, &options.luminance);
        let eetf = match options.tone_map {
            ToneMap::Clip => None,
            ToneMap::Bt2390 {
                source_black,
                source_peak,
            } => Some((
                Eetf::new(source_black, source_peak, 0.0, peak),
                ToneBounds::new(source_black, source_peak, peak)?,
            )),
        };
        let model = Self {
            gamut: (!same_primaries)
                .then(|| from.primaries.conversion(&to.primaries, options.adaptation)),
            eetf,
            peak,
            floor: if options.gamut == Gamut::Clip && !to.curve.is_extended() {
                0.0
            } else {
                f64::NEG_INFINITY
            },
        };
        let probes = [
            [0.0, 0.0, 0.0],
            [1.0, 0.5, 0.25],
            [0.0, 1000.0, 0.0],
            [50.0, 0.0, 2.0],
            [-3.0, 7.0, 20_000.0],
            [1e-6, 300.0, 1e4],
        ];
        probes
            .iter()
            .all(|&p| {
                let (a, b) = (model.exact(p), converter.light_of_nits(p));
                (0..3).all(|k| a[k].to_bits() == b[k].to_bits())
            })
            .then_some(model)
    }

    /// The gamut matrix's light, the reference's values.
    #[inline]
    fn gamut(&self, nits: [f64; 3]) -> [f64; 3] {
        self.gamut.as_ref().map_or(nits, |m| apply(m, nits))
    }

    /// [`Converter::light_of_nits`]: the same operations, so the same
    /// values.
    #[inline]
    fn exact(&self, nits: [f64; 3]) -> [f64; 3] {
        let mut l = self.gamut(nits);
        if let Some((eetf, _)) = &self.eetf {
            l = eetf.apply_nits(l);
        }
        let clip = |x: f64| x.min(self.peak).max(self.floor);
        [clip(l[0]), clip(l[1]), clip(l[2])]
    }

    /// Bounds of the gamut matrix's light.
    #[inline(always)]
    fn gamut_bounds(&self, lo: [f64; 3], hi: [f64; 3]) -> ([f64; 3], [f64; 3]) {
        match &self.gamut {
            Some(m) => mat_bounds(m, lo, hi),
            None => (lo, hi),
        }
    }

    /// Bounds of [`exact`](Self::exact)'s light.
    #[inline(always)]
    fn bounds(&self, lo: [f64; 3], hi: [f64; 3]) -> Option<([f64; 3], [f64; 3])> {
        let (mut lo, mut hi) = self.gamut_bounds(lo, hi);
        if let Some((_, tone)) = &self.eetf {
            for k in 0..3 {
                (lo[k], hi[k]) = tone.bounds(lo[k], hi[k])?;
            }
        }
        // Finite bounds, so the clipping without NaN's care.
        for k in 0..3 {
            lo[k] = max(min(lo[k], self.peak), self.floor);
            hi[k] = max(min(hi[k], self.peak), self.floor);
        }
        Some((lo, hi))
    }
}

/// [`Matrix::to_rgb`] of the linear matrices: NCL with its constants
/// folded as the reference folds them (the same operations in the same
/// order, so the same values, checked on probes), the others called.
#[derive(Debug, Clone, Copy, PartialEq)]
enum ToRgb {
    Ncl {
        /// `2 (1 - kr)`, `2 (1 - kb)`, `1 - kr - kb`.
        cr: f64,
        cb: f64,
        g: f64,
        kr: f64,
        kb: f64,
    },
    Call(Matrix),
}

impl ToRgb {
    fn new(m: Matrix) -> Self {
        if let Matrix::Ncl { kr, kb } = m {
            let ncl = Self::Ncl {
                cr: 2.0 * (1.0 - kr),
                cb: 2.0 * (1.0 - kb),
                g: 1.0 - kr - kb,
                kr,
                kb,
            };
            let probes = [
                [0.5, 0.0, 0.0],
                [0.123, -0.31, 0.45],
                [1.0, 0.5, -0.5],
                [0.0625, 0.25, 0.1],
                [-0.07, -0.5, 0.5],
            ];
            if probes.iter().all(|&p| {
                let (a, b) = (ncl.apply(p), m.to_rgb(p));
                (0..3).all(|k| a[k].to_bits() == b[k].to_bits())
            }) {
                return ncl;
            }
        }
        Self::Call(m)
    }

    #[inline]
    fn apply(&self, [y, cb, cr]: [f64; 3]) -> [f64; 3] {
        match *self {
            Self::Ncl {
                cr: kcr,
                cb: kcb,
                g,
                kr,
                kb,
            } => {
                let r = y + kcr * cr;
                let b = y + kcb * cb;
                [r, (y - kr * r - kb * b) / g, b]
            }
            Self::Call(m) => m.to_rgb([y, cb, cr]),
        }
    }
}

/// What is known of a pixel's light (cd/m², target primaries, R G B):
/// after the gamut, tone mapping and clipping, or, into a table that maps
/// (see [`LightPipeline::mapped`]), after the gamut only.
#[derive(Clone, Copy)]
enum Light {
    /// The reference's values.
    Exact([f64; 3]),
    /// Bounds holding them.
    Bounds([f64; 3], [f64; 3]),
}

/// The source side.
#[derive(Debug, Clone, PartialEq)]
enum Source {
    /// Per channel codes: light (or HLG scene light) per code.
    Codes(DecodeTable),
    /// Signals through a matrix: a bracket of the light (or HLG scene
    /// light) of a signal.
    Signals(Option<Curved>),
}

/// The target side.
#[derive(Debug, Clone, PartialEq)]
enum Target {
    /// Per channel codes from light (or HLG scene light).
    Codes(EncodeTable),
    /// Signals through a linear matrix.
    Mixed(Mixed),
    /// Per channel codes from per channel source codes: the reference's
    /// code of each source code (where neither a gamut matrix nor HLG
    /// mixes the channels).
    Direct(Vec<u16>),
}

/// A target whose matrix mixes the signals.
#[derive(Debug, Clone, PartialEq)]
struct Mixed {
    /// Light (or HLG scene light) to signal.
    encode: Curved,
    /// `R'G'B'` to the three planes' signals.
    matrix: Mat3,
    /// Per plane: quantization `(scale, offset)` before rounding.
    quant: [(f64, f64); 3],
}

impl Mixed {
    /// Bounds of the three planes' signals from bounds of `R'G'B'`, each
    /// widened by its noise.
    #[inline(always)]
    fn signals(&self, lo: [f64; 3], hi: [f64; 3]) -> [(f64, f64); 3] {
        let size = max(
            max(max(lo[0].abs(), lo[1].abs()), lo[2].abs()),
            max(max(hi[0].abs(), hi[1].abs()), hi[2].abs()),
        );
        // The reference's own arithmetic (differences of products).
        let slack = REL * size;
        let (l, h) = mat_bounds(&self.matrix, lo, hi);
        [
            (l[0] - slack, h[0] + slack),
            (l[1] - slack, h[1] + slack),
            (l[2] - slack, h[2] + slack),
        ]
    }

    /// The code of plane `k` where every signal in `b` gets the same.
    #[inline]
    fn decide(&self, k: usize, b: (f64, f64), max: u16) -> Option<u16> {
        let (scale, offset) = self.quant[k];
        decide((scale * b.0 + offset, scale * b.1 + offset), max)
    }
}

/// Bounds of the three planes' signals, `(lo, hi)` each.
type Signals = [(f64, f64); 3];

/// The code a value before rounding gets (H.273 `Round`, clipped), if
/// every value in `[lo, hi]` (widened by [`MARGIN`]) gets the same.
#[inline]
fn decide((lo, hi): (f64, f64), max: u16) -> Option<u16> {
    let code = |q: f64| -> Option<u16> {
        if !q.is_finite() {
            None
        } else if q < 0.5 {
            Some(0)
        } else {
            // Positive: truncation is `floor`.
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "clipped to 1..=max"
            )]
            let c = min(q + 0.5, f64::from(max)) as u16;
            Some(c)
        }
    };
    if lo > hi {
        return None;
    }
    let (a, b) = (code(lo - MARGIN)?, code(hi + MARGIN)?);
    (a == b).then_some(a)
}

/// R, G, B codes of light (or HLG scene light) in `[lo, hi]`, where the
/// table decides them alike at both ends.
#[inline]
fn decided(table: &EncodeTable, lo: [f64; 3], hi: [f64; 3]) -> Option<[u16; 3]> {
    Some([
        table.decided_span(lo[0], hi[0])?,
        table.decided_span(lo[1], hi[1])?,
        table.decided_span(lo[2], hi[2])?,
    ])
}

/// The reference's signals of an image, per pixel.
enum Input<'a> {
    /// R, G, B codes.
    Codes([&'a [u16]; 3]),
    /// Y', Cb, Cr at full resolution.
    Planes([Vec<f64>; 3]),
}

/// Taps of one output row or column of the downsampling filter, without
/// the empty ones, weights as the reference's (quarters, exact).
#[derive(Clone, Copy)]
struct Taps {
    n: usize,
    t: [(usize, f64); 3],
}

impl Taps {
    fn new(taps: &[(usize, i32); 3]) -> Self {
        let mut out = Self {
            n: 0,
            t: [(0, 0.0); 3],
        };
        for &(k, w) in taps {
            if w != 0 {
                out.t[out.n] = (k, f64::from(w) / 4.0);
                out.n += 1;
            }
        }
        out
    }

    #[inline]
    fn get(&self) -> &[(usize, f64)] {
        &self.t[..self.n]
    }
}

/// [`convert`](crate::convert::convert) through light, with tables and
/// bounds: the same codes.
#[derive(Debug, Clone, PartialEq)]
pub struct LightPipeline {
    from: Format,
    to: Format,
    converter: Converter,
    options: Options,
    source: Source,
    target: Target,
    light: Option<LightBounds>,
    /// The target's table maps (EETF, clipping, encoding): the light it
    /// takes is the gamut matrix's.
    mapped: bool,
    to_rgb: ToRgb,
    /// A source's signals per code and plane, the reference's
    /// dequantization (up to [`MAX_BITS`]).
    signal_of: Option<[Vec<f64>; 3]>,
    hlg_from: Option<Hlg>,
    hlg_to: Option<Hlg>,
}

impl LightPipeline {
    /// Any bit depth, chroma format and range on either side.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] unless both sides use a linear matrix (GBR,
    /// NCL, YCgCo, YDzDx) and the conversion goes through light (other curve or
    /// primaries; else [`Pipeline`](super::Pipeline) is the fast path);
    /// what [`Converter::new`] refuses.
    pub fn new(from: &Format, to: &Format, options: &Options) -> Result<Self, Error> {
        let converter = Converter::new(&from.cicp, &to.cicp, options)?;
        if converter.same_light() {
            return Err(Error::Unsupported("no change of light: use fast::Pipeline"));
        }
        let (src, dst) = (*converter.from(), *converter.to());
        if src.matrix.linear().is_none() || dst.matrix.linear().is_none() {
            return Err(Error::Unsupported("non-linear matrices through light"));
        }
        if options.downsample != Downsample::Area {
            return Err(Error::Unsupported("downsampling filter"));
        }
        let lum = options.luminance;
        let light = LightBounds::new(&converter, options);
        let (src_codes, dst_codes) = (per_channel(&src, *from), per_channel(&dst, *to));
        let hlg = src.curve == Curve::Hlg || dst.curve == Curve::Hlg;
        let source = if src_codes {
            Source::Codes(if src.curve == Curve::Hlg {
                DecodeTable::hlg_scene(from.depth, src.range)
            } else {
                DecodeTable::new(&src, from.depth, &lum)?
            })
        } else {
            Source::Signals(light.as_ref().and_then(|_| decoder(&src, &lum)))
        };
        let mut pipeline = Self {
            from: *from,
            to: *to,
            hlg_from: (src.curve == Curve::Hlg)
                .then(|| Hlg::new(&lum, src.primaries.luminance(), false)),
            hlg_to: (dst.curve == Curve::Hlg)
                .then(|| Hlg::new(&lum, dst.primaries.luminance(), true)),
            converter,
            options: *options,
            source,
            target: Target::Direct(Vec::new()),
            mapped: false,
            to_rgb: ToRgb::new(src.matrix),
            signal_of: (!src_codes && from.depth.bits() <= MAX_BITS).then(|| {
                signals(&src).map(|s| {
                    (0..=from.depth.max())
                        .map(|c| quant::dequantize(c, from.depth, src.range, s))
                        .collect()
                })
            }),
            light,
        };
        pipeline.target = match &pipeline.light {
            // Channel by channel: the reference's code per code.
            Some(model) if src_codes && dst_codes && !hlg && model.gamut.is_none() => {
                Target::Direct(pipeline.direct())
            }
            Some(LightBounds {
                eetf: Some((eetf, _)),
                peak,
                floor,
                ..
            }) if dst_codes && dst.curve != Curve::Hlg => {
                let table = EncodeTable::mapped(&dst, to.depth, &lum, *eetf, (*floor, *peak))?;
                pipeline.mapped = true;
                Target::Codes(table)
            }
            _ if dst_codes => Target::Codes(if dst.curve == Curve::Hlg {
                EncodeTable::hlg_scene(to.depth, dst.range)
            } else {
                EncodeTable::new(&dst, to.depth, &lum)?
            }),
            _ => {
                let sig = signals(&dst);
                Target::Mixed(Mixed {
                    encode: encoder(&dst, &lum)
                        .ok_or(Error::Unsupported("curve without bounds"))?,
                    matrix: dst
                        .matrix
                        .linear()
                        .ok_or(Error::Unsupported("non-linear matrices through light"))?
                        .0,
                    quant: sig.map(|s| quant_affine(to.depth, dst.range, s)),
                })
            }
        };
        Ok(pipeline)
    }

    /// The reference's code of each code, of the first channel (each
    /// channel's alike: the same curves, nothing mixing them).
    fn direct(&self) -> Vec<u16> {
        let (from, sig) = (self.converter.from(), signals(self.converter.from()));
        (0..=self.from.depth.max())
            .map(|c| {
                let d = |s: Signal| quant::dequantize(c, self.from.depth, from.range, s);
                self.rgb_codes(self.converter.ycbcr([d(sig[0]), d(sig[1]), d(sig[2])]))[0]
            })
            .collect()
    }

    /// R, G, B codes of the reference's target signals of a GBR target.
    fn rgb_codes(&self, [g, b, r]: [f64; 3]) -> [u16; 3] {
        let (sig, range) = (signals(self.converter.to()), self.converter.to().range);
        let q = |e: f64, s: Signal| quant::quantize(e, self.to.depth, range, s);
        [q(r, sig[2]), q(g, sig[0]), q(b, sig[1])]
    }

    /// `image`, coded as the source, coded as the target.
    ///
    /// # Errors
    ///
    /// As [`convert`](crate::convert::convert).
    pub fn run(&self, image: &Image) -> Result<Image, Error> {
        self.run_counting(image, false).map(|(out, _)| out)
    }

    /// [`run`](Self::run), and how many pixels (or subsampled samples) the
    /// reference computed; with `force`, all of them (for tests).
    pub(crate) fn run_counting(&self, image: &Image, force: bool) -> Result<(Image, usize), Error> {
        image.check()?;
        if image.chroma != self.from.chroma || image.depth != self.from.depth {
            return Err(Error::Format);
        }
        let input = self.input(image)?;
        let mut out = Image::new(image.width, image.height, self.to.chroma, self.to.depth)?;
        let fallbacks = match &self.target {
            Target::Codes(table) => self.run_codes(&input, table, &mut out, force),
            Target::Mixed(mixed) => self.run_mixed(&input, mixed, &mut out, force)?,
            Target::Direct(lut) => self.run_direct(&input, lut, &mut out, force),
        };
        out.alpha = image.alpha.as_ref().map(|a| {
            a.iter()
                .map(|&c| {
                    quant::requantize(c, self.from.depth, self.to.depth, Range::Full, Signal::Luma)
                })
                .collect()
        });
        Ok((out, fallbacks))
    }

    /// The reference's steps 1 and 2: signals at full resolution (as
    /// codes where those are the signals of a channel).
    fn input<'a>(&self, image: &'a Image) -> Result<Input<'a>, Error> {
        let [p0, p1, p2] = &image.planes;
        if matches!(self.source, Source::Codes(_)) {
            return Ok(Input::Codes(if image.chroma == ChromaFormat::Monochrome {
                [p0, p0, p0]
            } else {
                [p2, p0, p1]
            }));
        }
        let (w, h) = (image.width, image.height);
        let from = self.converter.from();
        let sig = signals(from);
        let deq = |plane: &[u16], k: usize| -> Vec<f64> {
            match &self.signal_of {
                Some(t) => plane.iter().map(|&c| t[k][usize::from(c)]).collect(),
                None => plane
                    .iter()
                    .map(|&c| quant::dequantize(c, self.from.depth, from.range, sig[k]))
                    .collect(),
            }
        };
        let y = deq(p0, 0);
        // As the reference: no colour is neutral differences, or for GBR
        // grey.
        let (cb, cr) = if self.from.chroma == ChromaFormat::Monochrome {
            if sig[1] == Signal::Luma {
                (y.clone(), y.clone())
            } else {
                (vec![0.0; w * h], vec![0.0; w * h])
            }
        } else {
            let up = |p: Vec<f64>| {
                chroma::upsample(
                    &p,
                    w,
                    h,
                    self.from.chroma,
                    self.from.location,
                    self.options.upsample,
                )
            };
            (up(deq(p1, 1))?, up(deq(p2, 2))?)
        };
        Ok(Input::Planes([y, cb, cr]))
    }

    /// The reference's source signals of pixel `i`.
    fn ycc(&self, input: &Input, i: usize) -> [f64; 3] {
        match input {
            Input::Codes([r, g, b]) => {
                let (from, sig) = (self.converter.from(), signals(self.converter.from()));
                let d = |c: u16, s: Signal| quant::dequantize(c, self.from.depth, from.range, s);
                [d(g[i], sig[0]), d(b[i], sig[1]), d(r[i], sig[2])]
            }
            Input::Planes([y, cb, cr]) => [y[i], cb[i], cr[i]],
        }
    }

    /// The reference's target signals of pixel `i`.
    fn reference(&self, input: &Input, i: usize) -> [f64; 3] {
        self.converter.ycbcr(self.ycc(input, i))
    }

    /// What is known of pixel `i`'s light.
    #[inline]
    fn light(&self, input: &Input, i: usize) -> Light {
        match (input, &self.source) {
            (Input::Codes([r, g, b]), Source::Codes(table)) => {
                let v = [table.get(r[i]), table.get(g[i]), table.get(b[i])];
                self.of_nits(match &self.hlg_from {
                    Some(h) => hdr::hlg_ootf(v, h.peak, h.luma),
                    None => v,
                })
            }
            (Input::Planes([y, cb, cr]), Source::Signals(bracket)) => {
                let rgb = self.to_rgb.apply([y[i], cb[i], cr[i]]);
                if let (Some(bracket), Some(model)) = (bracket, &self.light)
                    && let Some((lo, hi)) = self.nits_bounds(bracket, rgb)
                {
                    let b = if self.mapped {
                        Some(model.gamut_bounds(lo, hi))
                    } else {
                        model.bounds(lo, hi)
                    };
                    if let Some((lo, hi)) = b {
                        return Light::Bounds(lo, hi);
                    }
                }
                let from = self.converter.from();
                self.of_nits(hdr::to_nits(
                    from.curve,
                    rgb,
                    &self.options.luminance,
                    from.primaries.luminance(),
                ))
            }
            _ => unreachable!("the input follows the source"),
        }
    }

    /// What is known of the light of the reference's source light `nits`
    /// (what [`Converter::light`] passes on).
    #[inline]
    fn of_nits(&self, nits: [f64; 3]) -> Light {
        match &self.light {
            Some(model) if self.mapped => Light::Exact(model.gamut(nits)),
            // Bounds through the EETF: a few table lookups, not its `pow`s.
            Some(model) if model.eetf.is_some() => model.bounds(nits, nits).map_or_else(
                || Light::Exact(model.exact(nits)),
                |(lo, hi)| Light::Bounds(lo, hi),
            ),
            Some(model) => Light::Exact(model.exact(nits)),
            None => Light::Exact(self.converter.light_of_nits(nits)),
        }
    }

    /// Bounds of the source light of signals `rgb`.
    #[inline]
    fn nits_bounds(&self, curve: &Curved, rgb: [f64; 3]) -> Option<([f64; 3], [f64; 3])> {
        let (r, g, b) = (
            curve.point(rgb[0])?,
            curve.point(rgb[1])?,
            curve.point(rgb[2])?,
        );
        let (lo, hi) = ([r.0, g.0, b.0], [r.1, g.1, b.1]);
        match &self.hlg_from {
            Some(h) => h.ootf(lo, hi),
            None => Some((lo, hi)),
        }
    }

    /// Per-channel codes to per-channel codes, by the table.
    fn run_direct(&self, input: &Input, lut: &[u16], out: &mut Image, force: bool) -> usize {
        let Input::Codes([r, g, b]) = input else {
            unreachable!("a direct table takes codes")
        };
        if force {
            return self.run_codes_by(input, out, |_| None);
        }
        let mono = out.chroma == ChromaFormat::Monochrome;
        let at = |c: u16| lut[usize::from(c)];
        let [p0, p1, p2] = &mut out.planes;
        for (i, o) in p0.iter_mut().enumerate() {
            *o = at(g[i]);
        }
        if !mono {
            for (i, (o1, o2)) in p1.iter_mut().zip(p2.iter_mut()).enumerate() {
                (*o1, *o2) = (at(b[i]), at(r[i]));
            }
        }
        0
    }

    /// Into per-channel codes.
    fn run_codes(&self, input: &Input, table: &EncodeTable, out: &mut Image, force: bool) -> usize {
        self.run_codes_by(input, out, |i| {
            if force {
                None
            } else {
                self.codes(table, self.light(input, i))
            }
        })
    }

    /// Into per-channel codes: `known`'s R, G, B codes of each pixel, else
    /// the reference's.
    #[inline]
    fn run_codes_by(
        &self,
        input: &Input,
        out: &mut Image,
        known: impl Fn(usize) -> Option<[u16; 3]>,
    ) -> usize {
        let n = out.width * out.height;
        let mono = out.chroma == ChromaFormat::Monochrome;
        let mut fallbacks = 0;
        for i in 0..n {
            let rgb = known(i).unwrap_or_else(|| {
                fallbacks += 1;
                self.rgb_codes(self.reference(input, i))
            });
            out.planes[0][i] = rgb[1];
            if !mono {
                out.planes[1][i] = rgb[2];
                out.planes[2][i] = rgb[0];
            }
        }
        fallbacks
    }

    /// R, G, B codes of `light` where the table decides them.
    #[inline]
    fn codes(&self, table: &EncodeTable, light: Light) -> Option<[u16; 3]> {
        let all = |l: [f64; 3]| [table.code(l[0]), table.code(l[1]), table.code(l[2])];
        match (light, &self.hlg_to) {
            (Light::Exact(l), None) => Some(all(l)),
            // One `pow` for bounds of the scene light, two for its value
            // where those don't decide.
            (Light::Exact(l), Some(h)) => h
                .inverse(l, l)
                .and_then(|(lo, hi)| decided(table, lo, hi))
                .or_else(|| Some(all(hdr::hlg_inverse_ootf(l, h.peak, h.luma)))),
            (Light::Bounds(lo, hi), None) => decided(table, lo, hi),
            (Light::Bounds(lo, hi), Some(h)) => {
                let (lo, hi) = h.inverse(lo, hi)?;
                decided(table, lo, hi)
            }
        }
    }

    /// Bounds of the three planes' signals.
    #[inline]
    fn mixed_bounds(&self, mixed: &Mixed, light: Light, scene: bool) -> Option<[(f64, f64); 3]> {
        let point = |l: [f64; 3]| -> Option<Signals> {
            let (r, g, b) = (
                mixed.encode.point(l[0])?,
                mixed.encode.point(l[1])?,
                mixed.encode.point(l[2])?,
            );
            Some(mixed.signals([r.0, g.0, b.0], [r.1, g.1, b.1]))
        };
        let (lo, hi) = match (light, &self.hlg_to) {
            (Light::Exact(l), None) => return point(l),
            (Light::Exact(l), Some(h)) if scene => {
                return point(hdr::hlg_inverse_ootf(l, h.peak, h.luma));
            }
            (Light::Exact(l), Some(h)) => h.inverse(l, l)?,
            (Light::Bounds(lo, hi), None) => (lo, hi),
            (Light::Bounds(lo, hi), Some(h)) => h.inverse(lo, hi)?,
        };
        let (r, g, b) = (
            mixed.encode.span(lo[0], hi[0])?,
            mixed.encode.span(lo[1], hi[1])?,
            mixed.encode.span(lo[2], hi[2])?,
        );
        Some(mixed.signals([r.0, g.0, b.0], [r.1, g.1, b.1]))
    }

    /// The first `needed` planes' codes of `light` and bounds of the
    /// signals, where decided; with `scene`, from the HLG scene light's
    /// value rather than bounds.
    #[inline]
    fn mixed_pixel(
        &self,
        mixed: &Mixed,
        light: Light,
        needed: usize,
        scene: bool,
    ) -> Option<([u16; 3], Signals)> {
        let b = self.mixed_bounds(mixed, light, scene)?;
        let mut codes = [0; 3];
        for k in 0..needed {
            codes[k] = mixed.decide(k, b[k], self.to.depth.max())?;
        }
        Some((codes, b))
    }

    /// Into planes a matrix mixes.
    fn run_mixed(
        &self,
        input: &Input,
        mixed: &Mixed,
        out: &mut Image,
        force: bool,
    ) -> Result<usize, Error> {
        let (w, h) = (out.width, out.height);
        let n = w * h;
        let sig = signals(self.converter.to());
        let range = self.converter.to().range;
        let q = |e: f64, k: usize| quant::quantize(e, self.to.depth, range, sig[k]);
        let planes = match out.chroma {
            ChromaFormat::Monochrome => 1,
            _ => 3,
        };
        let sub = !matches!(out.chroma, ChromaFormat::Yuv444 | ChromaFormat::Monochrome);
        // Into subsampled formats: bounds of the colour differences at full
        // resolution (lo, hi of each), and which are the reference's own.
        let mut diffs: Vec<[f64; 4]> = if sub { vec![[0.0; 4]; n] } else { Vec::new() };
        let mut exact: Vec<bool> = if sub { vec![false; n] } else { Vec::new() };
        let needed = if sub { 1 } else { planes };
        let mut fallbacks = 0;
        for i in 0..n {
            let known = if force {
                None
            } else {
                let light = self.light(input, i);
                self.mixed_pixel(mixed, light, needed, false).or_else(|| {
                    if self.hlg_to.is_some() && matches!(light, Light::Exact(_)) {
                        self.mixed_pixel(mixed, light, needed, true)
                    } else {
                        None
                    }
                })
            };
            if let Some((codes, b)) = known {
                for k in 0..needed {
                    out.planes[k][i] = codes[k];
                }
                if sub {
                    diffs[i] = [b[1].0, b[1].1, b[2].0, b[2].1];
                }
            } else {
                fallbacks += 1;
                let v = self.reference(input, i);
                for k in 0..needed {
                    out.planes[k][i] = q(v[k], k);
                }
                if sub {
                    diffs[i] = [v[1], v[1], v[2], v[2]];
                    exact[i] = true;
                }
            }
        }
        if sub {
            fallbacks += self.downsample(input, mixed, &mut diffs, &mut exact, out, force)?;
        }
        Ok(fallbacks)
    }

    /// The colour-difference planes of a subsampled target from their
    /// full-resolution bounds: the reference's filter on the bounds,
    /// decided where both ends round alike, else the reference's values
    /// filtered in its order.
    fn downsample(
        &self,
        input: &Input,
        mixed: &Mixed,
        diffs: &mut [[f64; 4]],
        exact: &mut [bool],
        out: &mut Image,
        force: bool,
    ) -> Result<usize, Error> {
        let (w, h) = (out.width, out.height);
        let plan = DownPlan::new(w * h, w, h, out.chroma, self.to.location)?;
        let max = self.to.depth.max();
        let sig = signals(self.converter.to());
        let range = self.converter.to().range;
        let xs: Vec<Taps> = plan.x.iter().map(Taps::new).collect();
        let ys: Vec<Taps> = plan.y.iter().map(Taps::new).collect();
        // The filter's rounding: at most a few ulps of the largest value.
        let size = diffs.iter().flatten().fold(0.0_f64, |m, v| m.max(v.abs()));
        let slack = REL * size;
        // All four bounds at once, in any order (the slack covers it).
        let bounds = |diffs: &[[f64; 4]], ty: &Taps, tx: &Taps| -> [f64; 4] {
            let mut acc = [0.0; 4];
            for &(y, wy) in ty.get() {
                let row = &diffs[y * w..];
                let mut across = [0.0; 4];
                for &(x, wx) in tx.get() {
                    let d = row[x];
                    for c in 0..4 {
                        across[c] += wx * d[c];
                    }
                }
                for c in 0..4 {
                    acc[c] += wy * across[c];
                }
            }
            acc
        };
        // The reference's order: across, then down.
        let filter = |diffs: &[[f64; 4]], ty: &Taps, tx: &Taps, c: usize| -> f64 {
            ty.get()
                .iter()
                .map(|&(y, wy)| {
                    let row = &diffs[y * w..];
                    wy * tx.get().iter().map(|&(x, wx)| wx * row[x][c]).sum::<f64>()
                })
                .sum()
        };
        let mut fallbacks = 0;
        for (j, ty) in ys.iter().enumerate() {
            for (i, tx) in xs.iter().enumerate() {
                let o = j * plan.cw + i;
                if !force {
                    let b = bounds(diffs, ty, tx);
                    let cb = (b[0] - slack, b[1] + slack);
                    let cr = (b[2] - slack, b[3] + slack);
                    if let (Some(cb), Some(cr)) =
                        (mixed.decide(1, cb, max), mixed.decide(2, cr, max))
                    {
                        out.planes[1][o] = cb;
                        out.planes[2][o] = cr;
                        continue;
                    }
                }
                fallbacks += 1;
                for &(y, _) in ty.get() {
                    for &(x, _) in tx.get() {
                        let p = y * w + x;
                        if !exact[p] {
                            let v = self.reference(input, p);
                            diffs[p] = [v[1], v[1], v[2], v[2]];
                            exact[p] = true;
                        }
                    }
                }
                for k in 0..2 {
                    let v = filter(diffs, ty, tx, 2 * k);
                    out.planes[k + 1][o] = quant::quantize(v, self.to.depth, range, sig[k + 1]);
                }
            }
        }
        debug_assert_eq!(plan.ch, h.div_ceil(out.chroma.factors().1));
        Ok(fallbacks)
    }
}

/// Bracket segments per octave, `2^k`, of signal to light (16 octaves)
/// and of light to signal (up to 56). One more halves the segments and
/// quarters the chords' gaps: at 9 and 7, 0.1 to 0.5 % of the pixels of a
/// 1080p frame came out undecided, at 10 and 8 a quarter of that, at the
/// same speed.
const DECODE_K: u32 = 10;
const ENCODE_K: u32 = 8;

/// A curve the reference evaluates per component: signal to light
/// (`hdr::to_nits`, or HLG's inverse OETF to scene light) or back.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Eval {
    ToLight(Curve, Component),
    ToSignal(Curve, Component),
}

impl Eval {
    /// The reference's value: the function it calls (or its operations on
    /// one component), so the same bits.
    fn at(&self, x: f64) -> f64 {
        match *self {
            Self::ToLight(Curve::Hlg, _) => Curve::Hlg.decode(x),
            Self::ToLight(_, c) => c.nits(x),
            Self::ToSignal(Curve::Hlg, _) => Curve::Hlg.encode(x),
            Self::ToSignal(_, c) => c.signal(x),
        }
    }
}

/// A curve's [`Bracket`], and the curve itself where the table gives no
/// bounds (segments with a joint, near black, past its ends): at a point
/// the reference's value, computed; over an interval within one formula
/// (no joint), the values at its ends (each formula is monotone, the
/// reference within `REL` of it), widened by twice the noise.
#[derive(Debug, Clone, PartialEq)]
struct Curved {
    bracket: Bracket,
    eval: Eval,
    /// Where the formula changes, either sign.
    joints: Vec<f64>,
    /// The bracket's absolute noise allowance.
    abs: f64,
}

impl Curved {
    fn new(bracket: Bracket, eval: Eval, joints: &[f64], unit: f64) -> Self {
        Self {
            bracket,
            eval,
            joints: joints.iter().flat_map(|&j| [j, -j]).collect(),
            abs: REL * eval.at(unit).abs(),
        }
    }

    /// Bounds of the reference's value at `x` (both the value where the
    /// table has none).
    #[inline(always)]
    fn point(&self, x: f64) -> Option<(f64, f64)> {
        self.bracket.get(x).or_else(|| {
            let v = self.eval.at(x);
            v.is_finite().then_some((v, v))
        })
    }

    /// Bounds of the reference's values over `[lo, hi]`.
    #[inline(always)]
    fn span(&self, lo: f64, hi: f64) -> Option<(f64, f64)> {
        self.bracket.span(lo, hi).or_else(|| self.ends(lo, hi))
    }

    #[inline(never)]
    fn ends(&self, lo: f64, hi: f64) -> Option<(f64, f64)> {
        let (a, b) = (lo - lo.abs() * 1e-9, hi + hi.abs() * 1e-9);
        // NaN too.
        #[allow(clippy::neg_cmp_op_on_partial_ord, reason = "NaN fails it too")]
        if !(lo <= hi) || self.joints.iter().any(|&j| a <= j && j <= b) {
            return None;
        }
        let (fa, fb) = (self.eval.at(lo), self.eval.at(hi));
        let nu = 2.0 * (REL * fa.abs().max(fb.abs()) + self.abs);
        let (l, h) = (fa - nu, fb + nu);
        (l <= h && (h - l).is_finite()).then_some((l, h))
    }
}

/// Signal to light (or HLG scene light) of `c`, as a bracket table:
/// convex on positive signals, 16 octaves below 4.
fn decoder(c: &Colour, lum: &Luminance) -> Option<Curved> {
    let joints = joints(c.curve, lum.sdr_white, true);
    let eval = Eval::ToLight(
        c.curve,
        Component::new(c.curve, lum, c.primaries.luminance()),
    );
    let f = move |v: f64| eval.at(v);
    let bracket = Bracket::new(&bracket::Curve {
        tol: f(1.0).abs() / 1_073_741_824.0,
        f,
        shape: Shape::Convex,
        k: DECODE_K,
        joints: &joints,
        last: 1,
        lowest: -24,
        unit: 1.0,
    })?;
    Some(Curved::new(bracket, eval, &joints, 1.0))
}

/// Light (or HLG scene light) to signal of `c`, as a bracket table:
/// concave on positive light, from the peak down to where the signal
/// stays within 2^-16 of black's (HLG scene light: below 16).
fn encoder(c: &Colour, lum: &Luminance) -> Option<Curved> {
    let joints = joints(c.curve, lum.sdr_white, false);
    let eval = Eval::ToSignal(
        c.curve,
        Component::new(c.curve, lum, c.primaries.luminance()),
    );
    let (last, unit) = if c.curve == Curve::Hlg {
        (3, 1.0)
    } else {
        let peak = hdr::peak(c.curve, lum);
        if !(peak.is_finite() && peak > 0.0) {
            return None;
        }
        (libm::ilogb(peak), peak)
    };
    let bracket = Bracket::new(&bracket::Curve {
        f: move |l: f64| eval.at(l),
        shape: Shape::Concave,
        k: ENCODE_K,
        joints: &joints,
        last,
        lowest: last - 56,
        tol: 1.0 / 65_536.0,
        unit,
    })?;
    Some(Curved::new(bracket, eval, &joints, unit))
}

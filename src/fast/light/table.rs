//! Per-code tables: code to light ([`DecodeTable`]) and light to code
//! ([`EncodeTable`]), the reference's own values and boundaries.

use alloc::vec::Vec;

use crate::hdr::{Eetf, Luminance};
use crate::math;
use crate::quant::{self, BitDepth, Range, Signal};
use crate::transfer::{Curve, PQ_C1, PQ_C2, PQ_C3, PQ_M1};
use crate::{Colour, Error};

use super::super::{MAX_BITS, quant_affine};
use super::one::{Component, Tone};

/// Code to display light (cd/m²) for one curve, range and depth: the
/// reference's [`hdr::to_nits`](crate::hdr::to_nits) of each
/// dequantized code.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodeTable {
    nits: Vec<f64>,
}

impl DecodeTable {
    /// # Errors
    ///
    /// [`Error::Unsupported`] for HLG (its OOTF mixes the channels) or a
    /// depth above [`MAX_BITS`].
    pub fn new(colour: &Colour, depth: BitDepth, lum: &Luminance) -> Result<Self, Error> {
        check(colour.curve, depth)?;
        let c = Component::new(colour.curve, lum, colour.primaries.luminance());
        Ok(Self::of(depth, colour.range, |e| c.nits(e)))
    }

    /// HLG codes to scene light, `Curve::Hlg.decode` of each code: what
    /// the OOTF takes.
    pub(crate) fn hlg_scene(depth: BitDepth, range: Range) -> Self {
        Self::of(depth, range, |e| Curve::Hlg.decode(e))
    }

    fn of(depth: BitDepth, range: Range, f: impl Fn(f64) -> f64) -> Self {
        let nits = (0..=depth.max())
            .map(|c| f(quant::dequantize(c, depth, range, Signal::Luma)))
            .collect();
        Self { nits }
    }

    #[must_use]
    #[inline]
    pub fn get(&self, code: u16) -> f64 {
        self.nits[usize::from(code)]
    }
}

fn check(curve: Curve, depth: BitDepth) -> Result<(), Error> {
    if curve == Curve::Hlg {
        return Err(Error::Unsupported("HLG mixes the channels"));
    }
    if depth.bits() > MAX_BITS {
        return Err(Error::Unsupported("tables above 12 bits"));
    }
    Ok(())
}

/// `f64` values in their order as `i64`s (an involution).
fn key(x: f64) -> i64 {
    #[allow(clippy::cast_possible_wrap, reason = "the bits, reinterpreted")]
    let b = x.to_bits() as i64;
    #[allow(
        clippy::cast_possible_wrap,
        clippy::cast_sign_loss,
        reason = "a mask of the low 63 bits"
    )]
    let mask = (((b >> 63) as u64) >> 1) as i64;
    b ^ mask
}

fn unkey(k: i64) -> f64 {
    #[allow(
        clippy::cast_possible_wrap,
        clippy::cast_sign_loss,
        reason = "a mask of the low 63 bits"
    )]
    let mask = (((k >> 63) as u64) >> 1) as i64;
    #[allow(clippy::cast_sign_loss, reason = "the bits, reinterpreted")]
    f64::from_bits((k ^ mask) as u64)
}

/// A cubic over one octave `[2^e, 2^(e+1))` in `u = L / 2^e - 1`.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Cubic([f64; 4]);

impl Cubic {
    /// Through `g` at four Chebyshev nodes of the octave.
    fn fit(e: i32, g: impl Fn(f64) -> f64) -> Self {
        let base = libm::exp2(f64::from(e));
        let nodes = [0, 1, 2, 3].map(|i| {
            let theta = core::f64::consts::PI * (2.0 * f64::from(i) + 1.0) / 8.0;
            0.5 - 0.5 * libm::cos(theta)
        });
        // Vandermonde system, Gaussian elimination with partial pivoting.
        let mut m = nodes.map(|u| [1.0, u, u * u, u * u * u, g(base * (1.0 + u))]);
        for col in 0..4 {
            let pivot = (col..4)
                .max_by(|&a, &b| m[a][col].abs().total_cmp(&m[b][col].abs()))
                .unwrap_or(col);
            m.swap(col, pivot);
            for row in 0..4 {
                if row != col && m[col][col] != 0.0 {
                    let f = m[row][col] / m[col][col];
                    for k in col..5 {
                        m[row][k] -= f * m[col][k];
                    }
                }
            }
        }
        Self([0, 1, 2, 3].map(|i| {
            if m[i][i] == 0.0 {
                0.0
            } else {
                m[i][4] / m[i][i]
            }
        }))
    }

    #[inline]
    fn eval(&self, u: f64) -> f64 {
        let [a, b, c, d] = self.0;
        ((d * u + c) * u + b) * u + a
    }
}

/// How far from a rounding boundary (in codes) the tables decide: closer,
/// the reference itself does. Far above the reference's own rounding noise
/// (libm's `pow` is within an ulp; through PQ's own steps, at most 2.1e-10
/// of a 12-bit code to first order), so outside these windows its result
/// can't differ from the side the table sees.
pub const MARGIN: f64 = 1e-9;

/// The signal an [`EncodeTable`] quantizes, from its input.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Encoder {
    /// Display light through `hdr::from_nits`.
    Nits(Component),
    /// HLG scene light through the OETF (after the inverse OOTF).
    HlgScene,
    /// Light before tone mapping through the EETF, the clipping and
    /// `hdr::from_nits`: [`Converter::light_of_nits`] after the gamut,
    /// and the encoding, of one component (each is per component).
    ///
    /// [`Converter::light_of_nits`]: crate::convert::Converter::light_of_nits
    Mapped {
        component: Component,
        tone: Tone,
        peak: f64,
        floor: f64,
    },
}

impl Encoder {
    /// What [`signal`](Self::signal) depends on alone, where it is a
    /// staircase: through the EETF, the PQ encoding's ratio `(c1 + c2 y) /
    /// (1 + c3 y)` before its power (`m2`, near 79, makes each of its ulps
    /// a stair hundreds of keys of light wide). Only a proposal (see
    /// [`least`]).
    fn stair(&self, x: f64) -> Option<f64> {
        match self {
            Self::Mapped { .. } => {
                let y = math::pow((x / 10_000.0).max(0.0), PQ_M1);
                Some((PQ_C1 + PQ_C2 * y) / (1.0 + PQ_C3 * y))
            }
            _ => None,
        }
    }

    fn signal(&self, x: f64) -> f64 {
        match *self {
            Self::Nits(c) => c.signal(x),
            Self::HlgScene => Curve::Hlg.encode(x),
            Self::Mapped {
                component,
                tone,
                peak,
                floor,
            } => component.signal(tone.apply(x).min(peak).max(floor)),
        }
    }
}

/// Display light (cd/m²) to code for one curve, range and depth: exactly
/// the reference's `quantize(from_nits(L))`.
///
/// Code `k` begins where the code before rounding, `q(L)`, passes
/// `k - 1/2`. Each boundary gets a window: `lo[k]`, the least light with
/// `q >= k - 1/2 - MARGIN`, and `hi[k]`, the least with
/// `q >= k - 1/2 + MARGIN`. Below `lo[k]` the code is under `k`, from
/// `hi[k]` on at least `k`; in between the reference decides (its ulp-level
/// wobble can make it non-monotone there, which a single threshold would
/// get wrong).
#[derive(Debug, Clone, PartialEq)]
pub struct EncodeTable {
    /// Per code `k`; index 0 is minus infinity, unreachable codes plus
    /// infinity.
    lo: Vec<f64>,
    hi: Vec<f64>,
    max: u16,
    /// Octave of the first cubic, and the cubics: one per octave from the
    /// first positive boundary to the last finite one.
    first: i32,
    cubics: Vec<Cubic>,
    encoder: Encoder,
    range: Range,
    depth: BitDepth,
}

/// A key and `q`'s value there.
type Probe = (i64, f64);

/// The least `f64` with `q(x) >= target` (`q` rising, NaN below), or an
/// infinity, searched from `from` (a key and its value) up, `qmax` being
/// `q(f64::MAX)`; and the probe below it. Where the reference wobbles near
/// `target`, any `f64` where the comparison turns (its key's predecessor
/// below, it above): what the windows allow for.
///
/// The keys rise with the `f64`s, so a search over them is a bisection's:
/// here first galloping from `from` by `hint` keys (the last search's
/// distance), then a quarter past where the last two probes' secant meets
/// the target; then the secant in keys (smooth curves are near linear
/// there), each step a bisection where the last didn't halve the bracket.
///
/// Where `q` is a staircase of roundings (it depends on the input only
/// through an intermediate value, `stair`, which holds still for hundreds
/// of keys), the secant finds the stair and bisection its edge, a dozen
/// evaluations of `q`. There the edge is found by bisection on `stair`
/// (cheaper), then `q` is evaluated on both sides of it: a turn is a turn,
/// whatever proposed it (else the search goes on from the bracket).
fn least(
    q: &impl Fn(f64) -> f64,
    stair: &impl Fn(f64) -> Option<f64>,
    target: f64,
    from: Probe,
    qmax: f64,
    hint: i64,
) -> (f64, Probe) {
    let above = |v: f64| v >= target;
    let max = key(f64::MAX);
    let (mut lo, mut ql) = from;
    if above(ql) {
        return (f64::NEG_INFINITY, (lo, ql));
    }
    if !above(qmax) {
        return (f64::INFINITY, (lo, ql));
    }
    // An upper end: gallop, by the hint, then past where the last two
    // probes' secant meets the target (a quarter more), or by fours.
    let (mut hi, mut qh) = (max, qmax);
    let mut step = i128::from(hint.max(1));
    let mut guesses = 3;
    loop {
        let k = i128::from(lo) + step;
        if k >= i128::from(hi) {
            break;
        }
        let k = i64::try_from(k).unwrap_or(max);
        let v = q(unkey(k));
        if above(v) {
            (hi, qh) = (k, v);
            break;
        }
        #[allow(clippy::cast_precision_loss, reason = "a distance, rounded")]
        let need = (target - v) / (v - ql) * step as f64;
        step = if guesses > 0 && need.is_finite() && need > 0.0 && need < 1e18 {
            guesses -= 1;
            #[allow(clippy::cast_possible_truncation, reason = "below 2^60")]
            let s = (1.25 * need) as i128 + 64;
            s
        } else {
            step * 4
        };
        (lo, ql) = (k, v);
    }
    // Then the secant, or halves; where the secant stalls, stairs.
    let (mut halve, mut stairs, mut near, mut n) = (false, 12, None, 1);
    while i128::from(hi) - i128::from(lo) > 1 {
        let width = i128::from(hi) - i128::from(lo);
        if let Some(near_hi) = near.filter(|_| halve && stairs > 0) {
            stairs -= 1;
            // The start of the stair `n - 1` below `hi`'s, or past the one
            // `n - 1` above `lo`'s, whichever end the secant put the
            // target next to; `n` grows by fours while short, shrinks
            // past it.
            if let Some(m) = edge(stair, lo, hi, near_hi, n) {
                if m < hi {
                    let v = q(unkey(m));
                    if above(v) == near_hi {
                        n *= 2;
                    } else {
                        n = (n / 2).max(1);
                    }
                    if !above(v) {
                        (lo, ql) = (m, v);
                        continue;
                    }
                    (hi, qh) = (m, v);
                }
                // The key below the edge.
                let below = hi - 1;
                if below > lo {
                    let u = q(unkey(below));
                    if above(u) {
                        (hi, qh) = (below, u);
                    } else {
                        (lo, ql) = (below, u);
                    }
                }
                continue;
            }
            stairs = 0;
        }
        let mut mid = i128::from(lo) + width / 2;
        if !halve && ql.is_finite() && qh.is_finite() && qh > ql {
            #[allow(clippy::cast_precision_loss, reason = "a position, rounded")]
            let at = (target - ql) / (qh - ql) * width as f64;
            if at.is_finite() {
                #[allow(clippy::cast_possible_truncation, reason = "clamped next")]
                let at = at as i128;
                // Within a few stairs of an end.
                near = (at.min(width - at) <= 4096).then_some(2 * at > width);
                mid = i128::from(lo) + at.clamp(1, width - 1);
            }
        }
        let mid = i64::try_from(mid).unwrap_or(lo);
        let v = q(unkey(mid));
        if above(v) {
            (hi, qh) = (mid, v);
        } else {
            (lo, ql) = (mid, v);
        }
        halve = !halve && 2 * (i128::from(hi) - i128::from(lo)) > width;
    }
    (unkey(hi), (lo, ql))
}

/// The least key in `(lo, hi]` on the stair `n - 1` below `hi`'s (`stair`
/// at least that) with `start`, else past the one `n - 1` above `lo`'s
/// (`stair` above that), by bisection; `None` without stairs, or where
/// the ends don't differ so.
fn edge(stair: &impl Fn(f64) -> Option<f64>, lo: i64, hi: i64, start: bool, n: i64) -> Option<i64> {
    let (a, b) = (stair(unkey(lo))?, stair(unkey(hi))?);
    // NaN too.
    #[allow(clippy::neg_cmp_op_on_partial_ord, reason = "NaN fails it too")]
    if !(a < b) {
        return None;
    }
    // `n - 1` ulps from the end, within the ends.
    let t = if start {
        unkey(key(b).saturating_sub(n - 1)).max(a)
    } else {
        unkey(key(a).saturating_add(n - 1)).min(b)
    };
    let past = |k: i64| stair(unkey(k)).is_some_and(|v| if start { v >= t } else { v > t });
    if !past(hi) {
        return None;
    }
    let (mut a, mut b) = (lo, hi);
    while b - a > 1 {
        let m = a + (b - a) / 2;
        if past(m) {
            b = m;
        } else {
            a = m;
        }
    }
    Some(b)
}

/// The later of two probes.
fn max_key(a: Probe, b: Probe) -> Probe {
    if b.0 > a.0 { b } else { a }
}

impl EncodeTable {
    /// Two searches per code, under a dozen evaluations of the reference
    /// each (milliseconds), so build it once per format.
    ///
    /// # Errors
    ///
    /// As [`DecodeTable::new`].
    pub fn new(colour: &Colour, depth: BitDepth, lum: &Luminance) -> Result<Self, Error> {
        check(colour.curve, depth)?;
        let encoder = Encoder::Nits(Component::new(
            colour.curve,
            lum,
            colour.primaries.luminance(),
        ));
        Ok(Self::of(encoder, depth, colour.range))
    }

    /// HLG scene light to code: `quantize(Curve::Hlg.encode(E))`, what
    /// follows the inverse OOTF.
    pub(crate) fn hlg_scene(depth: BitDepth, range: Range) -> Self {
        Self::of(Encoder::HlgScene, depth, range)
    }

    /// Light before tone mapping (after the gamut) to code: `eetf`, then
    /// clipped to `floor..=peak`, then encoded, as the reference does each
    /// component. Monotone (the EETF is where the light paths take it),
    /// so thresholds hold; four `pow`s dearer per evaluation to build, the
    /// searches' ends found on the PQ encoding's stairs (see [`least`]).
    ///
    /// # Errors
    ///
    /// As [`DecodeTable::new`].
    pub(crate) fn mapped(
        colour: &Colour,
        depth: BitDepth,
        lum: &Luminance,
        eetf: Eetf,
        (floor, peak): (f64, f64),
    ) -> Result<Self, Error> {
        check(colour.curve, depth)?;
        let encoder = Encoder::Mapped {
            component: Component::new(colour.curve, lum, colour.primaries.luminance()),
            tone: Tone::new(eetf),
            peak,
            floor,
        };
        Ok(Self::of(encoder, depth, colour.range))
    }

    fn of(encoder: Encoder, depth: BitDepth, range: Range) -> Self {
        let (scale, offset) = quant_affine(depth, range, Signal::Luma);
        // The code before rounding.
        let q = |l: f64| scale * encoder.signal(l) + offset;
        let stair = |l: f64| encoder.stair(l);
        let max = depth.max();
        let (mut lo, mut hi) = (
            Vec::with_capacity(usize::from(max) + 1),
            Vec::with_capacity(usize::from(max) + 1),
        );
        lo.push(f64::NEG_INFINITY);
        hi.push(f64::NEG_INFINITY);
        // Boundaries rise with k: each search starts below the last, and
        // gallops by about the last's distance.
        let start = (key(-f64::MAX), q(-f64::MAX));
        let qmax = q(f64::MAX);
        let (mut from_lo, mut from_hi) = (start, start);
        let (mut step, mut width) = (1_i64 << 40, 1_i64 << 12);
        for k in 1..=max {
            let edge = f64::from(k) - 0.5;
            let (l, f) = least(&q, &stair, edge - MARGIN, from_lo, qmax, step);
            let (h, g) = least(&q, &stair, edge + MARGIN, max_key(from_hi, f), qmax, width);
            if from_lo.0 > start.0 && l.is_finite() && h.is_finite() {
                step = f.0.saturating_sub(from_lo.0).max(1);
                width = g.0.saturating_sub(f.0).max(1);
            }
            (from_lo, from_hi) = (f, g);
            lo.push(l);
            hi.push(h);
        }
        let positive: Vec<f64> = hi
            .iter()
            .copied()
            .filter(|t| t.is_finite() && *t > 0.0)
            .collect();
        let (first, cubics) = match (positive.first(), positive.last()) {
            (Some(&a), Some(&b)) => {
                let (e0, e1) = (libm::ilogb(a), libm::ilogb(b));
                (e0, (e0..=e1).map(|e| Cubic::fit(e, q)).collect())
            }
            _ => (0, Vec::new()),
        };
        Self {
            lo,
            hi,
            max,
            first,
            cubics,
            encoder,
            range,
            depth,
        }
    }

    /// The reference's code, computed.
    fn reference(&self, l: f64) -> u16 {
        quant::quantize(self.encoder.signal(l), self.depth, self.range, Signal::Luma)
    }

    /// The code of display light `l`.
    #[must_use]
    #[inline]
    pub fn code(&self, l: f64) -> u16 {
        // NaN and infinities are the reference's to answer (PQ makes NaN
        // of infinity): never from the pipeline, which clips to the peak.
        if !l.is_finite() {
            return self.reference(l);
        }
        self.decided(l).unwrap_or_else(|| self.reference(l))
    }

    /// The code of `l` where the table decides it: `None` inside a window
    /// (and for NaN or infinities). Where two inputs get the same code,
    /// every input between them has it too.
    #[must_use]
    #[inline]
    pub fn decided(&self, l: f64) -> Option<u16> {
        if !l.is_finite() {
            return None;
        }
        let mut c = self.guess(l);
        loop {
            let i = usize::from(c);
            if c > 0 && l < self.hi[i] {
                if l >= self.lo[i] {
                    return None;
                }
                c -= 1;
            } else if c < self.max && l >= self.lo[i + 1] {
                if l < self.hi[i + 1] {
                    return None;
                }
                c += 1;
            } else {
                return Some(c);
            }
        }
    }

    /// The code of every input in `[lo, hi]`, where the table decides
    /// `lo`'s and `hi` lies before the next code's window: then it decides
    /// `hi`'s alike. One search.
    #[must_use]
    #[inline]
    pub fn decided_span(&self, lo: f64, hi: f64) -> Option<u16> {
        let c = self.decided(lo)?;
        (lo <= hi && hi.is_finite() && (c == self.max || hi < self.lo[usize::from(c) + 1]))
            .then_some(c)
    }

    /// A code near `l`'s: the octave's cubic, else a binary search.
    #[inline]
    fn guess(&self, l: f64) -> u16 {
        if l >= f64::MIN_POSITIVE {
            // Exponent and mantissa from the bits: `l = 2^e (1 + u)` for a
            // normal `l`, exactly.
            let bits = l.to_bits();
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_possible_wrap,
                reason = "11 bits"
            )]
            let e = ((bits >> 52) & 0x7ff) as i32 - 1023;
            if let Some(cubic) = usize::try_from(e - self.first)
                .ok()
                .and_then(|i| self.cubics.get(i))
            {
                let u = f64::from_bits((bits & ((1 << 52) - 1)) | (1023 << 52)) - 1.0;
                // Rounded by truncation (positive), without a call: a
                // guess only.
                #[allow(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "clipped to 0..=max"
                )]
                let c = (cubic.eval(u) + 0.5).max(0.0).min(f64::from(self.max)) as u16;
                return c;
            }
        }
        // Outside the octaves: black (or below) and clipped highlights
        // first, else count the boundaries below.
        if l < self.hi[1] {
            return 0;
        }
        if l >= self.hi[usize::from(self.max)] {
            return self.max;
        }
        let n = self.hi[1..].partition_point(|&t| t <= l);
        u16::try_from(n).unwrap_or(self.max)
    }

    /// Every window edge (finite), for tests.
    #[cfg(test)]
    pub(crate) fn edges(&self) -> impl Iterator<Item = f64> + '_ {
        self.lo
            .iter()
            .chain(&self.hi)
            .copied()
            .filter(|t| t.is_finite())
    }
}

//! Bounds of BT.2390's EETF ([`Eetf::apply_nits`]), what the reference's
//! tone mapping does to each component of the light, for intervals of
//! light.
//!
//! The reference computes, per component, `D(S(E(L)))`: `E` the PQ
//! inverse EOTF of `L / 10 000`, `S` the EETF on the PQ signal
//! ([`Eetf::apply_pq`]), `D` the PQ EOTF times 10 000. Each is monotone
//! (non-decreasing), so an interval of light goes through each as its
//! ends' bounds:
//!
//! - `E` and `D`: bracket tables, the same curves (and the same
//!   expressions) as a PQ target's encoding and a PQ source's decoding.
//! - `S`: evaluated at the ends, cheaply (no `pow`). With `x = E` scaled to
//!   `e1 = clip((x - black) / range)` it is `e1` below the knee `ks`, and
//!   above it the Hermite spline `P(t)`, `t = (e1 - ks) / (1 - ks)`, whose
//!   derivative in `e1` is `(1 - t)^2 >= 0` (with `ks = 1.5 m - 0.5`, `m`
//!   the target's peak). Then `e3 = e2 + min (1 - e2)^4`, non-decreasing
//!   where `min <= 0` (the target's black at or below the source's: the
//!   converter's target black is 0); otherwise no bounds. The values are
//!   within `[-1, 2]` and computed in a few operations, so both this
//!   evaluation and the reference's are within [`SLACK`] of the exact
//!   function.
//!
//! Light at most 0 has the value of 0 (the PQ encoding clamps it), the
//! reference's, exactly.
//!
//! Where the target's peak is the source's or above, the reference leaves
//! the signal alone (`S` is the identity), and the bounds are the round
//! trip's through the two tables.
//!
//! Below the knee (or everywhere `S` is the identity), `D(S(E(L)))` is a
//! PQ round trip: the light itself within a certified relative bound per
//! octave ([`Near`]), no table lookups and no spline (a few hundred times
//! tighter than the tables, too).

use alloc::vec::Vec;

use crate::hdr::Eetf;
use crate::math;
use crate::transfer::Curve;

use super::bracket::{self, Bracket, REL, Shape};
use super::{DECODE_K, ENCODE_K};

/// What this module's and the reference's evaluations of `S` may differ
/// from the exact function, absolute (values within `[-1, 2]`, so
/// thousands of ulps).
const SLACK: f64 = 4.0 * REL;

/// The EETF's constants, as [`Eetf::new`] computes them.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Spline {
    black: f64,
    range: f64,
    ks: f64,
    max: f64,
    min: f64,
    /// `1 / range`, `1 / (1 - ks)`: products for the divisions (an ulp
    /// more, within the slack).
    inv_range: f64,
    inv_tail: f64,
}

impl Spline {
    /// [`Eetf::new`]'s arithmetic, for a target black of 0.
    fn new(source_black: f64, source_peak: f64, target_peak: f64) -> Self {
        let pq = |l: f64| Curve::Pq.encode(l / 10_000.0);
        let (pb, pw) = (pq(source_black), pq(source_peak));
        let range = pw - pb;
        let max = (pq(target_peak) - pb) / range;
        let ks = 1.5 * max - 0.5;
        Self {
            black: pb,
            range,
            ks,
            max,
            min: (pq(0.0) - pb) / range,
            inv_range: 1.0 / range,
            inv_tail: 1.0 / (1.0 - ks),
        }
    }

    /// Whether the reference passes the signal unchanged.
    fn identity(&self) -> bool {
        self.max >= 1.0 || self.range <= 0.0
    }

    /// [`Eetf::apply_pq`] without its `pow` (the fourth power by
    /// multiplication, skipped where its factor is 0), divisions and
    /// branches: within [`SLACK`] / 2 of the exact function, as the
    /// reference. The spline as `e1` plus its departure, `P(t) - e1 = t^2
    /// ((2t - 3)(ks - max) + (t - 2)(1 - ks))` with `e1 = ks + t (1 - ks)`,
    /// which is 0 below the knee (`t` clamped to 0 there).
    #[inline]
    fn eval(&self, e: f64) -> f64 {
        let e1 = math::clip3(0.0, 1.0, (e - self.black) * self.inv_range);
        let t = super::max(e1 - self.ks, 0.0) * self.inv_tail;
        let e2 =
            e1 + t * t * ((2.0 * t - 3.0) * (self.ks - self.max) + (t - 2.0) * (1.0 - self.ks));
        let e3 = if self.min == 0.0 {
            e2
        } else {
            let u = 1.0 - e2;
            let u2 = u * u;
            e2 + self.min * (u2 * u2)
        };
        e3 * self.range + self.black
    }
}

/// The reference's PQ EOTF in cd/m², `10 000 D(v)`: the decoding table's
/// curve.
fn eotf(v: f64) -> f64 {
    10_000.0 * Curve::Pq.decode(v)
}

/// The largest relative bound [`Near`] keeps an octave for, about the
/// tables' width (wider, near black, the tables are tighter).
const NEAR_MAX: f64 = 1.0 / 1_048_576.0;

/// Where the reference's EETF is a PQ round trip, `L` itself within a
/// relative bound: from `start` (`2^first`) up to `knee` (excluded), per
/// octave of light.
///
/// The argument, for light `L` in octave `[2^o, 2^(o+1))`:
///
/// - The reference's signal `e` is within `REL (E(L) + 1)` of the exact
///   `E(L)` (the encoding's allowance, as the tables'), and below the
///   knee `S` gives `e` back after four roundings (`(e - black) / range`,
///   `min (1 - e2)^4` with `min` exactly 0, `* range + black`), far within
///   `SLACK / 2`; so `|s - E(L)| <= d`. `E` rises, so `E(L)` is at most
///   `E` at the octave's top, at most the encoding table's upper bound
///   there plus the allowance: `e_top`, and `d = REL (e_top + 4)`.
/// - The exact EOTF `D` is convex and rising, and `D(E(L)) = L` (the
///   closed forms invert exactly). So `D(s)` lies in `L -+ d D'(E(L) +
///   d)` (the tangent below, the mean value above), and `D'(E(L) + d) <=
///   D'(e_top + d)`, at most the slope of a secant just above it
///   (convexity), from the reference's values widened by their noise.
/// - The reference's `D` is within `REL D + A` of `D` (`A = REL D(1)`,
///   the decoding table's allowance).
///
/// So `|ref(L) - L| <= REL L + (1 + REL) d D' + A`, and relative to the
/// octave's bottom `2^o` that is the octave's bound (plus this module's
/// own rounding of `L (1 -+ k)`, an ulp or two).
///
/// The knee: the reference passes the signal where `(e - black) / range
/// < ks`, which holds (rounding included) where `e < black + ks range - m`
/// for a margin `m = 16 REL`. `knee` is light whose encoding's upper bound
/// plus twice the allowance stays below that (`E` rises and the reference
/// is within the allowance of it, so every light below has a signal
/// below). Where `S` is the identity everywhere, the knee is the table's
/// last light. Below the knee the signal must also stay above `black` (no
/// clipping at 0): checked per octave from the table's lower bound.
#[derive(Debug, Clone, PartialEq)]
struct Near {
    first: i32,
    start: f64,
    knee: f64,
    /// Per octave from `first`.
    rel: Vec<f64>,
}

impl Near {
    /// `None` where the reference's `S` doesn't pass the signal below a
    /// knee (a source black: `min` isn't 0), or no octave is tight enough.
    fn new(spline: &Spline, identity: bool, encode: &Bracket, end: f64) -> Option<Self> {
        let margin = 16.0 * REL;
        // The knee's signal.
        let knee_signal = if identity {
            f64::INFINITY
        } else if spline.min == 0.0 {
            spline.black + spline.ks * spline.range - margin
        } else {
            return None;
        };
        // The encoding's allowance at a signal of at most `e`.
        let allow = |e: f64| REL * (e.abs() + 2.0);
        let high = |l: f64| encode.get(l).map(|b| b.1 + 2.0 * allow(b.1));
        let below_knee = |l: f64| high(l).is_some_and(|e| e < knee_signal);
        let knee = if identity {
            // The table's last light.
            end.next_down()
        } else {
            // Bisection for light still below the knee (where it holds at
            // the low end, `lo`).
            let (mut lo, mut hi) = (f64::MIN_POSITIVE, end);
            if !below_knee(lo) {
                return None;
            }
            for _ in 0..80 {
                let mid = f64::midpoint(lo, hi);
                if below_knee(mid) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            lo
        };
        let a = REL * eotf(1.0).abs();
        // From the knee's octave down, while the bound is tight.
        let top_octave = libm::ilogb(knee);
        let mut rel = Vec::new();
        let mut first = top_octave + 1;
        for o in (-1000..=top_octave).rev() {
            let bottom = libm::exp2(f64::from(o));
            let top = libm::exp2(f64::from(o + 1)).next_down().min(knee);
            let Some(k) = Self::octave(spline, identity, encode, bottom, top, a, margin) else {
                break;
            };
            // NaN too.
            #[allow(clippy::neg_cmp_op_on_partial_ord, reason = "NaN fails it too")]
            if !(k <= NEAR_MAX) {
                break;
            }
            rel.push(k);
            first = o;
        }
        if rel.is_empty() {
            return None;
        }
        rel.reverse();
        Some(Self {
            first,
            start: libm::exp2(f64::from(first)),
            knee,
            rel,
        })
    }

    /// The relative bound for light in `[bottom, top]` (one octave).
    fn octave(
        spline: &Spline,
        identity: bool,
        encode: &Bracket,
        bottom: f64,
        top: f64,
        a: f64,
        margin: f64,
    ) -> Option<f64> {
        let allow = |e: f64| REL * (e.abs() + 2.0);
        let (lo, _) = encode.get(bottom)?;
        let (_, hi) = encode.get(top)?;
        let e_top = hi + allow(hi);
        // No clipping at the source's black (the allowance at most
        // `allow(e_top)` over the octave).
        #[allow(clippy::neg_cmp_op_on_partial_ord, reason = "NaN fails it too")]
        if !identity && !(lo - 2.0 * allow(e_top) > spline.black + margin) {
            return None;
        }
        let d = REL * (e_top + 4.0);
        // `D'` at `e_top + d` from a secant just above (rising slopes),
        // the reference's values widened by their noise; the step is exact
        // (`x` and `y` within a factor 2).
        let x = e_top + d;
        let y = x + 1.0 / 1_048_576.0;
        #[allow(clippy::neg_cmp_op_on_partial_ord, reason = "NaN fails it too")]
        if !(y < 1.5) {
            return None;
        }
        let slope = ((eotf(y) + a) / (1.0 - REL) - (eotf(x) - a) / (1.0 + REL)) / (y - x);
        // Rounding in this arithmetic: a few ulps, well within the factor.
        let k = (REL + (d * slope * (1.0 + REL) + a) / bottom + 1.0 / 1_125_899_906_842_624.0)
            * (1.0 + 1e-9);
        (k.is_finite() && k > 0.0).then_some(k)
    }

    /// The bound of `x` within `[start, knee)`.
    #[inline(always)]
    fn rel(&self, x: f64) -> f64 {
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "an exponent within the octaves"
        )]
        let i = (((x.to_bits() >> 52) as i32) - 1023 - self.first) as usize;
        self.rel[i]
    }

    /// Bounds of the reference's EETF over `[lo, hi]`, where both lie
    /// within the octaves.
    #[inline(always)]
    fn bounds(&self, lo: f64, hi: f64) -> Option<(f64, f64)> {
        (lo >= self.start && hi < self.knee)
            .then(|| (lo - lo * self.rel(lo), hi + hi * self.rel(hi)))
    }
}

/// Bounds of [`Eetf::apply_nits`] of one component, for any light in an
/// interval.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ToneBounds {
    spline: Spline,
    identity: bool,
    /// The round trip's bounds below the knee.
    near: Option<Near>,
    /// Light (cd/m²) to PQ signal, below `end`.
    encode: Bracket,
    end: f64,
    /// A lower bound of the signal of light from `end` on.
    above: f64,
    /// PQ signal to light.
    decode: Bracket,
    /// The reference's EETF of light at most 0 (the PQ encoding clamps
    /// it to 0, so all have this value).
    black: f64,
}

impl ToneBounds {
    /// For the converter's EETF from `source_black`..`source_peak` to
    /// `0`..`target_peak` (cd/m²); `None` where its shape isn't the one
    /// bounded (not monotone, or its constants not finite), or the tables
    /// fail.
    pub(crate) fn new(source_black: f64, source_peak: f64, target_peak: f64) -> Option<Self> {
        let spline = Spline::new(source_black, source_peak, target_peak);
        let identity = spline.identity();
        let Spline {
            black,
            range,
            ks,
            max,
            min,
            ..
        } = spline;
        let monotone = [black, range, ks, max, min].iter().all(|v| v.is_finite())
            && min <= 0.0
            && (0.0..=1.0).contains(&black);
        if !(identity || monotone) {
            return None;
        }
        // This evaluation is the reference's, within the slack (guards a
        // change of formula in `hdr`).
        let eetf = Eetf::new(source_black, source_peak, 0.0, target_peak);
        if !identity
            && !(0..=1024).all(|i| {
                let e = f64::from(i) / 1000.0;
                (spline.eval(e) - eetf.apply_pq(e)).abs() <= SLACK / 4.0
            })
        {
            return None;
        }
        // Light from black to past the source's peak: above, the signal
        // is past the knee's end and `S` constant.
        let last = libm::ilogb(source_peak.max(10_000.0)) + 1;
        let encode = Bracket::new(&bracket::Curve {
            f: |l: f64| Curve::Pq.encode(l / 10_000.0),
            shape: Shape::Concave,
            k: ENCODE_K,
            joints: &[],
            last,
            lowest: last - 56,
            tol: 1.0 / 1_073_741_824.0,
            unit: 10_000.0,
        })?;
        let end = libm::exp2(f64::from(last + 1));
        let above = encode.get(end.next_down())?.0;
        let decode = Bracket::new(&bracket::Curve {
            f: |v: f64| 10_000.0 * Curve::Pq.decode(v),
            shape: Shape::Convex,
            k: DECODE_K,
            joints: &[],
            last: 1,
            lowest: -24,
            tol: 10_000.0 / 1_073_741_824.0,
            unit: 1.0,
        })?;
        Some(Self {
            near: Near::new(&spline, identity, &encode, end),
            spline,
            identity,
            encode,
            end,
            above,
            decode,
            black: eetf.apply_nits([0.0; 3])[0],
        })
    }

    /// Bounds of the reference's EETF of any light in `[lo, hi]`.
    #[inline]
    pub(crate) fn bounds(&self, lo: f64, hi: f64) -> Option<(f64, f64)> {
        // NaN too.
        #[allow(clippy::neg_cmp_op_on_partial_ord, reason = "NaN fails it too")]
        if !(lo <= hi) {
            return None;
        }
        if hi <= 0.0 {
            return Some((self.black, self.black));
        }
        if let Some(b) = self.near.as_ref().and_then(|n| n.bounds(lo, hi)) {
            return Some(b);
        }
        if hi < self.end {
            let (elo, ehi) = self.encode.span(lo, hi)?;
            return self.through(elo, ehi);
        }
        let elo = if lo < self.end {
            self.encode.get(lo)?.0
        } else {
            self.above
        };
        self.through(elo, f64::INFINITY)
    }

    /// The round trip's bounds alone (`None` outside its octaves), and
    /// the relative bound there, for tests.
    #[cfg(test)]
    pub(crate) fn near(&self, x: f64) -> Option<((f64, f64), f64)> {
        let n = self.near.as_ref()?;
        Some((n.bounds(x, x)?, n.rel(x)))
    }

    /// From bounds of the PQ signal: `S`, then `D`.
    #[inline]
    fn through(&self, elo: f64, ehi: f64) -> Option<(f64, f64)> {
        let (slo, shi) = if self.identity {
            (elo, ehi)
        } else {
            (self.spline.eval(elo) - SLACK, self.spline.eval(ehi) + SLACK)
        };
        self.decode.span(slo, shi)
    }
}

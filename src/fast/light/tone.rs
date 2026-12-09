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
    /// multiplication, skipped where its factor is 0) and divisions: within
    /// [`SLACK`] / 2 of the exact function, as the reference.
    #[inline]
    fn eval(&self, e: f64) -> f64 {
        let e1 = math::clip3(0.0, 1.0, (e - self.black) * self.inv_range);
        let e2 = if e1 < self.ks {
            e1
        } else {
            let t = (e1 - self.ks) * self.inv_tail;
            let (t2, t3) = (t * t, t * t * t);
            (2.0 * t3 - 3.0 * t2 + 1.0) * self.ks
                + (t3 - 2.0 * t2 + t) * (1.0 - self.ks)
                + (-2.0 * t3 + 3.0 * t2) * self.max
        };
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

/// Bounds of [`Eetf::apply_nits`] of one component, for any light in an
/// interval.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ToneBounds {
    spline: Spline,
    identity: bool,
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

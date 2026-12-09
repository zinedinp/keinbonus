//! Bounds on a monotone curve between table points, certified by its
//! shape: what the light paths use where the input is continuous (the
//! signals of a YCbCr source) or the output is (the signals a YCbCr
//! target's matrix mixes).
//!
//! The table holds the reference's values `T_j = f(x_j)` at breakpoints
//! `x_j`, `2^k` per octave. For `f` concave on segment `[x_i, x_(i+1)]`
//! (and a little past its ends) and `x` in it:
//!
//! - the chord through `T_i` and `T_(i+1)` lies below `f`;
//! - the tangents at the segment's ends lie above it, and so do lines
//!   through the ends with slopes past the tangents' (steeper at `x_i`,
//!   shallower at `x_(i+1)`). A concave function's secant over `[x_i - d,
//!   x_i]` is at least `f'(x_i)` and its secant over `[x_(i+1), x_(i+1) +
//!   d]` at most `f'(x_(i+1))`: from the reference's values `d = w / 64`
//!   past the ends (`w` the segment's width), these are the slopes, near
//!   the tangents' (within `f'' d`), noisy by `2 * 64` values' noise per
//!   width, which the gap slopes take on.
//!
//! The gap between the chord and the lines is `a t` from the left and `b
//! (1 - t)` from the right (`t` the position in the segment), so `f(x)`
//! lies in `[chord, chord + min(a t, b (1 - t))]`; convex functions mirror
//! this. Near tangents halve what the neighbouring chords gave (the
//! extended chord's slope is half a segment off the tangent's, its gap
//! twice the tangent's). Widened by the reference's noise (see [`REL`]),
//! the bounds hold the reference's value. Segments where the curve has a
//! joint (a change of formula, where neither shape need hold) give no
//! bounds: the caller computes.

use alloc::vec::Vec;

/// The reference's evaluation noise allowed for, relative (2^-40; the
/// functions are within a few ulps, 2^-50, of the exact ones). Where a
/// cancellation makes the relative error larger (PQ near black, the log
/// curves near their foot), the value is small: an absolute
/// `REL * |f(unit)|` covers it.
pub(crate) const REL: f64 = 1.0 / 1_099_511_627_776.0;

/// The curve's shape on positive inputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Shape {
    /// Display light to signal (`from_nits`, the HLG OETF).
    Concave,
    /// Signal to light (`to_nits`, HLG's inverse OETF).
    Convex,
}

/// One segment: the value at its start, the gap slopes (`a`, `b`) and the
/// noise allowance `n`, the last three rounded up (infinite where they
/// don't hold).
#[derive(Debug, Clone, Copy, PartialEq)]
struct Seg {
    t: f64,
    a: f32,
    b: f32,
    n: f32,
}

/// `x` rounded up to `f32`.
fn up(x: f64) -> f32 {
    if x.is_nan() {
        return f32::INFINITY;
    }
    #[allow(clippy::cast_possible_truncation, reason = "rounded up next")]
    let y = x as f32;
    if f64::from(y) < x { y.next_up() } else { y }
}

/// `2^e` for a normal power.
fn pow2(e: i32) -> f64 {
    debug_assert!((-1022..=1023).contains(&e));
    #[allow(clippy::cast_sign_loss, reason = "positive in the normal range")]
    f64::from_bits(((e + 1023) as u64) << 52)
}

/// A curve, what [`Bracket::new`] tabulates.
pub(crate) struct Curve<'a, F> {
    pub f: F,
    pub shape: Shape,
    /// Where the formula changes (positive inputs).
    pub joints: &'a [f64],
    /// Segments per octave, `2^k` (`k` at most 16).
    pub k: u32,
    /// Octaves up to `[2^last, 2^(last + 1))`.
    pub last: i32,
    /// The first octave: the highest with `|f(2^e) - f(0)| <= tol`, at
    /// least `lowest`. Below, the bounds are `f(0)` and `f(2^first)`.
    pub lowest: i32,
    pub tol: f64,
    /// Where the absolute noise allowance is taken (`REL * |f(unit)|`);
    /// values past `2^20 |f(unit)|` (PQ's pole) give no bounds.
    pub unit: f64,
}

/// Bounds of the reference's `f(x)` for any `x`, from a table.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Bracket {
    /// `f(0)`.
    zero: f64,
    /// `f(-x) = -f(x)`; else `f(x) = f(0)` for `x <= 0`.
    odd: bool,
    convex: bool,
    k: u32,
    first: i32,
    start: f64,
    end: f64,
    /// Bounds for `0 < |x| < start`.
    near: Option<(f64, f64)>,
    segs: Vec<Seg>,
}

impl Bracket {
    /// `None` when `f` is neither odd nor constant below 0 (checked on
    /// probes), or its values aren't usable.
    pub(crate) fn new<F: Fn(f64) -> f64>(c: &Curve<'_, F>) -> Option<Self> {
        let f = &c.f;
        let zero = f(0.0);
        let abs = REL * f(c.unit).abs();
        let cap = 1_048_576.0 * f(c.unit).abs();
        if !zero.is_finite() || !abs.is_finite() {
            return None;
        }
        let probes = [1e-3, 0.1, 0.5, 1.0].map(|p| p * c.unit);
        let same = |a: f64, b: f64| a.to_bits() == b.to_bits() || a == 0.0 && b == 0.0;
        let odd = probes.iter().all(|&x| same(f(-x), -f(x)));
        if !odd && !probes.iter().all(|&x| same(f(-x), zero)) {
            return None;
        }
        let lowest = c.lowest.max(-1000);
        let first = (lowest..=c.last)
            .rev()
            .find(|&e| (f(pow2(e)) - zero).abs() <= c.tol)
            .unwrap_or(lowest)
            // Below the joints: `[0, 2^first]` takes one formula.
            .min(
                c.joints
                    .iter()
                    .map(|&j| libm::ilogb(j) - 1)
                    .min()
                    .unwrap_or(i32::MAX),
            )
            .max(lowest);
        let octaves = usize::try_from(c.last - first + 1).ok()?;
        let k = c.k.min(16);
        let n = octaves << k;
        let x = |j: usize| {
            let e = first + i32::try_from(j >> k).unwrap_or(i32::MAX);
            #[allow(clippy::cast_precision_loss, reason = "below 2^k")]
            let s = (j & ((1 << k) - 1)) as f64;
            pow2(e) * (1.0 + s / f64::from(1u32 << k))
        };
        let xs: Vec<f64> = (0..=n).map(x).collect();
        // Past the cap, as if not finite.
        let t: Vec<f64> = xs
            .iter()
            .map(|&v| f(v))
            .map(|v| if v.abs() <= cap { v } else { f64::NAN })
            .collect();
        // The reference's values `w / 64` before each segment's start and
        // past its end, for the slopes there.
        let outer = |v: f64| if v.abs() <= cap { v } else { f64::NAN };
        let before: Vec<f64> = (0..n)
            .map(|i| outer(f(xs[i] - (xs[i + 1] - xs[i]) / 64.0)))
            .collect();
        let after: Vec<f64> = (0..n)
            .map(|i| outer(f(xs[i + 1] + (xs[i + 1] - xs[i]) / 64.0)))
            .collect();
        let sign = match c.shape {
            Shape::Concave => 1.0,
            Shape::Convex => -1.0,
        };
        // A joint within `[lo, hi]`, with room for rounding.
        let joint = |lo: f64, hi: f64| {
            c.joints
                .iter()
                .any(|&j| j >= lo * (1.0 - 1e-9) && j <= hi * (1.0 + 1e-9))
        };
        let mut segs: Vec<Seg> = (0..n)
            .map(|i| segment(&xs, &t, (before[i], after[i]), i, sign, abs, &joint))
            .collect();
        segs.push(Seg {
            t: t[n],
            a: f32::INFINITY,
            b: f32::INFINITY,
            n: f32::INFINITY,
        });
        let start = xs[0];
        let near = (t[0].is_finite() && !joint(f64::MIN_POSITIVE, start)).then(|| {
            let nu = REL * zero.abs().max(t[0].abs()) + abs;
            (zero.min(t[0]) - 2.0 * nu, zero.max(t[0]) + 2.0 * nu)
        });
        Some(Self {
            zero,
            odd,
            convex: c.shape == Shape::Convex,
            k,
            first,
            start,
            end: xs[n],
            near,
            segs,
        })
    }

    /// The segment of a positive `x` within the table (its bits `bits`),
    /// and the position in it.
    #[inline(always)]
    fn locate(&self, bits: u64) -> (Seg, f64, f64) {
        let k = self.k;
        let frac = (1u64 << (52 - k)) - 1;
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            clippy::cast_sign_loss,
            reason = "an exponent within the table's octaves"
        )]
        let i = ((((bits >> 52) as i32 - 1023 - self.first) as usize) << k)
            | ((bits >> (52 - k)) as usize & ((1 << k) - 1));
        #[allow(clippy::cast_precision_loss, reason = "below 2^45, exact")]
        let t = (bits & frac) as f64 * (1.0 / (frac + 1) as f64);
        (self.segs[i], self.segs[i + 1].t, t)
    }

    /// A lower bound at position `t` of segment `s`, which ends at `next`.
    #[inline(always)]
    fn low(&self, s: Seg, next: f64, t: f64) -> f64 {
        let chord = s.t + t * (next - s.t);
        let n = f64::from(s.n);
        if self.convex {
            chord - (f64::from(s.a) * t).min(f64::from(s.b) * (1.0 - t)) - n
        } else {
            chord - n
        }
    }

    /// An upper bound at position `t` of segment `s`, which ends at
    /// `next`.
    #[inline(always)]
    fn high(&self, s: Seg, next: f64, t: f64) -> f64 {
        let chord = s.t + t * (next - s.t);
        let n = f64::from(s.n);
        if self.convex {
            chord + n
        } else {
            chord + (f64::from(s.a) * t).min(f64::from(s.b) * (1.0 - t)) + n
        }
    }

    /// Bounds of the reference's values at every point of `[lo, hi]` (the
    /// curve is monotone): a lower bound at `lo`, an upper at `hi`, from one
    /// segment where both lie in it. `None` where either end has none, or
    /// `lo > hi`.
    #[inline(always)]
    pub(crate) fn span(&self, lo: f64, hi: f64) -> Option<(f64, f64)> {
        let (bl, bh) = (lo.to_bits(), hi.to_bits());
        // Both positive, in the table, in one segment (the bits above the
        // position agree, sign included).
        if lo >= self.start
            && lo <= hi
            && hi < self.end
            && bl >> (52 - self.k) == bh >> (52 - self.k)
        {
            let (s, next, tl) = self.locate(bl);
            let th = {
                let frac = (1u64 << (52 - self.k)) - 1;
                #[allow(clippy::cast_precision_loss, reason = "below 2^45, exact")]
                let t = (bh & frac) as f64 * (1.0 / (frac + 1) as f64);
                t
            };
            let (l, h) = (self.low(s, next, tl), self.high(s, next, th));
            return (h - l).is_finite().then_some((l, h));
        }
        // NaN too.
        #[allow(clippy::neg_cmp_op_on_partial_ord, reason = "NaN fails it too")]
        if !(lo <= hi) {
            return None;
        }
        Some((self.get(lo)?.0, self.get(hi)?.1))
    }

    /// Bounds `(lo, hi)` of the reference's value at `x`, or `None`.
    #[inline(always)]
    pub(crate) fn get(&self, x: f64) -> Option<(f64, f64)> {
        // Positive, in the table: the common case first.
        if x >= self.start && x < self.end {
            let (s, next, t) = self.locate(x.to_bits());
            let (l, h) = (self.low(s, next, t), self.high(s, next, t));
            return (h - l).is_finite().then_some((l, h));
        }
        let ax = x.abs();
        // NaN too.
        #[allow(clippy::neg_cmp_op_on_partial_ord, reason = "NaN fails it too")]
        if !(ax < self.end) {
            return None;
        }
        if ax == 0.0 || (x < 0.0 && !self.odd) {
            return Some((self.zero, self.zero));
        }
        let (lo, hi) = if ax < self.start {
            self.near?
        } else {
            let (s, next, t) = self.locate(ax.to_bits());
            (self.low(s, next, t), self.high(s, next, t))
        };
        if !(hi - lo).is_finite() {
            return None;
        }
        Some(if x < 0.0 { (-hi, -lo) } else { (lo, hi) })
    }
}

/// Segment `i` from the breakpoints `xs`, the values `t`, and the values
/// `w / 64` before its start and past its end (`outer`): its gap slopes
/// (`sign` 1 for concave, -1 for convex) and noise allowance.
fn segment(
    xs: &[f64],
    t: &[f64],
    outer: (f64, f64),
    i: usize,
    sign: f64,
    abs: f64,
    joint: &impl Fn(f64, f64) -> bool,
) -> Seg {
    let finite = |v: f64| Some(v).filter(|v| v.is_finite());
    let at = |j: usize| t.get(j).copied().and_then(finite);
    let (before, here, next, after) = (finite(outer.0), at(i), at(i + 1), finite(outer.1));
    // The values' noise; the bounds' allowance is 8 of it: 1 for the
    // chord, 1 for the reference at `x`, and rounding.
    let nu = REL
        * [before, here, next, after]
            .iter()
            .flatten()
            .fold(0.0_f64, |m, v| m.max(v.abs()))
        + abs;
    let width = xs[i + 1] - xs[i];
    let d = width / 64.0;
    let (mut a, mut b, mut noise) = (f64::INFINITY, f64::INFINITY, f64::INFINITY);
    if let (Some(here), Some(next)) = (here, next)
        && !joint(xs[i], xs[i + 1])
    {
        noise = 8.0 * nu;
        let rise = next - here;
        // Slopes per segment width (times 64, exact); each two values'
        // noise over `w / 64`, and the rise's two: 130 of it.
        if let Some(before) = before.filter(|_| !joint(xs[i] - d, xs[i])) {
            let slope = (here - before) * 64.0;
            a = gap(sign * (slope - rise), nu);
        }
        if let Some(after) = after.filter(|_| !joint(xs[i + 1], xs[i + 1] + d)) {
            let slope = (after - next) * 64.0;
            b = gap(sign * (rise - slope), nu);
        }
    }
    Seg {
        t: t[i],
        a: up(a),
        b: up(b),
        n: up(noise),
    }
}

/// A gap slope from the table, plus the noise of the values it came from
/// (130 of it): at least 0 within that noise (and some), else the shape
/// doesn't hold there and the side gives no bound.
fn gap(g: f64, nu: f64) -> f64 {
    if g >= -146.0 * nu {
        g.max(0.0) + 130.0 * nu
    } else {
        f64::INFINITY
    }
}

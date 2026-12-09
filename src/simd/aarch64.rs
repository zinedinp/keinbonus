//! AArch64: Advanced SIMD (NEON), through miraculix's `Neon` token.
//!
//! NEON is mandatory on AArch64 and enabled for every AArch64 target, so
//! the token's methods inline without a `target_feature` wrapper.
//!
//! - The matrix 4 pixels at a time, the vertical chroma passes 4 columns
//!   at a time: explicit NEON (`mul`, `add`, `sshr`, `sshl` with a
//!   negative count for the variable arithmetic shift, `smin`, `smax`).
//! - Codes to values 16 at a time (`uxtl` + `uxtl2`, `sshl`), values to
//!   codes 8 at a time: `smin` to `max`, then `sqxtun` + `sqxtun2`, whose
//!   saturation is the clamp at 0; horizontal factor 1 (4:4:0, 4:4:4) the
//!   same way, without its taps.
//! - The other horizontal chroma passes and the largest code
//!   ([`Image::check`](crate::image::Image::check), `umax`): the scalar row
//!   loops of [`fast`](crate::fast), which the compiler vectorizes with
//!   NEON anyway.

#![allow(
    clippy::too_many_arguments,
    reason = "planes and their geometry, one kernel each"
)]

use miraculix::aarch64::ops::neon::neon::Neon;

use super::Level;
use crate::fast::{self, Affine, DownPlan, LOW, UpPlan};

/// The proof the kernels take.
pub(super) type Token = Neon;

pub(super) const LEVEL: Level = Level::Neon;

pub(super) fn warm_up() {
    miraculix::aarch64::warm_up();
}

pub(super) fn detect() -> Option<Token> {
    Neon::detect()
}

/// Four lanes from `s[i..]`.
#[inline]
fn load(s: &[i32], i: usize) -> [i32; 4] {
    let mut v = [0; 4];
    v.copy_from_slice(&s[i..i + 4]);
    v
}

/// Eight values, `a` then `b`, clamped to `0..=max` as codes: `smin`,
/// then `sqxtun` + `sqxtun2` (their saturation clamps at 0).
#[inline]
fn narrow8(t: Neon, a: [i32; 4], b: [i32; 4], max: [i32; 4]) -> [u16; 8] {
    t.packus_i32x4(t.min_i32x4(a, max), t.min_i32x4(b, max))
}

/// One output row of [`Affine`] for four pixels.
#[inline]
fn row(t: Neon, k: &Affine, r: usize, x: [[i32; 4]; 3]) -> [i32; 4] {
    let (h, l) = (k.high[r], k.low[r]);
    let mut high = [k.c[r]; 4];
    let mut low = [k.c_low[r]; 4];
    for j in 0..3 {
        high = t.add_i32x4(high, t.mul_i32x4([h[j]; 4], x[j]));
        low = t.add_i32x4(low, t.mul_i32x4([l[j]; 4], x[j]));
    }
    #[allow(clippy::cast_possible_wrap, reason = "LOW is 13")]
    let sum = t.add_i32x4(high, t.srai_i32x4::<{ LOW as i32 }>(low));
    // `sshl` by a negative count: arithmetic right shift (shifts are
    // below 32, where it is exact).
    #[allow(clippy::cast_possible_wrap, reason = "shifts are below 32")]
    let v = t.shl_i32x4(sum, [-(k.shift[r] as i32); 4]);
    t.max_i32x4(t.min_i32x4(v, [k.max[r]; 4]), [k.min[r]; 4])
}

pub(super) fn affine(
    t: Neon,
    k: &Affine,
    x0: &[i32],
    x1: &[i32],
    x2: &[i32],
    o0: &mut [i32],
    o1: &mut [i32],
    o2: &mut [i32],
) {
    let n = x0.len();
    let body = n / 4 * 4;
    let mut i = 0;
    while i < body {
        let x = [load(x0, i), load(x1, i), load(x2, i)];
        o0[i..i + 4].copy_from_slice(&row(t, k, 0, x));
        o1[i..i + 4].copy_from_slice(&row(t, k, 1, x));
        o2[i..i + 4].copy_from_slice(&row(t, k, 2, x));
        i += 4;
    }
    while i < n {
        let v = k.pixel([x0[i], x1[i], x2[i]]);
        (o0[i], o1[i], o2[i]) = (v[0], v[1], v[2]);
        i += 1;
    }
}

pub(super) fn up_v(t: Neon, a: &[i32], b: &[i32], wa: i32, wb: i32, out: &mut [i32]) {
    let n = out.len();
    let body = n / 4 * 4;
    let mut x = 0;
    while x < body {
        let v = t.add_i32x4(
            t.mul_i32x4([wa; 4], load(a, x)),
            t.mul_i32x4([wb; 4], load(b, x)),
        );
        out[x..x + 4].copy_from_slice(&v);
        x += 4;
    }
    while x < n {
        out[x] = wa * a[x] + wb * b[x];
        x += 1;
    }
}

pub(super) fn down_v(t: Neon, r: [&[i32]; 3], w: [i32; 3], out: &mut [i32]) {
    let n = out.len();
    let body = n / 4 * 4;
    let mut x = 0;
    while x < body {
        let mut v = t.mul_i32x4([w[0]; 4], load(r[0], x));
        v = t.add_i32x4(v, t.mul_i32x4([w[1]; 4], load(r[1], x)));
        v = t.add_i32x4(v, t.mul_i32x4([w[2]; 4], load(r[2], x)));
        out[x..x + 4].copy_from_slice(&v);
        x += 4;
    }
    while x < n {
        out[x] = w[0] * r[0][x] + w[1] * r[1][x] + w[2] * r[2][x];
        x += 1;
    }
}

pub(super) fn widen(t: Neon, src: &[u16], shift: u32, out: &mut [i32]) {
    let n = out.len().min(src.len());
    // 16 a step (two loads in flight), as the compiler's own loop.
    let (src, rest) = src[..n].as_chunks::<16>();
    let (out, out_rest) = out[..n].as_chunks_mut::<16>();
    // `sshl` by a count below 32: the scalar `<<`.
    #[allow(clippy::cast_possible_wrap, reason = "shifts are below 32")]
    let count = [shift as i32; 4];
    for (s, o) in src.iter().zip(out) {
        let (s, o) = (s.as_chunks::<8>().0, o.as_chunks_mut::<4>().0);
        for j in 0..2 {
            o[2 * j] = t.shl_i32x4(t.cvtepu16_i32x4(s[j]), count);
            o[2 * j + 1] = t.shl_i32x4(t.cvtepu16_high_i32x4(s[j]), count);
        }
    }
    fast::widen_row(rest, shift, out_rest);
}

pub(super) fn narrow(t: Neon, src: &[i32], max: u16, out: &mut [u16]) {
    let n = out.len().min(src.len());
    let (src, rest) = src[..n].as_chunks::<8>();
    let (out, out_rest) = out[..n].as_chunks_mut::<8>();
    let vmax = [i32::from(max); 4];
    for (s, o) in src.iter().zip(out) {
        *o = narrow8(t, load(s, 0), load(s, 4), vmax);
    }
    fast::narrow_row(rest, max, out_rest);
}

pub(super) fn up_h(t: Neon, src: &[u16], plan: &UpPlan, out: &mut [i32]) {
    if plan.unit {
        widen(t, src, 2, out);
    } else {
        fast::up_h_row(src, plan, out);
    }
}

/// [`fast::down_unit_row`] 8 outputs at a time.
fn unit_down(t: Neon, src: &[i32], frac: u32, max: u16, out: &mut [u16]) {
    let n = out.len().min(src.len());
    let (src, rest) = src[..n].as_chunks::<8>();
    let (out, out_rest) = out[..n].as_chunks_mut::<8>();
    let shift = frac + 4;
    let half = [1 << (shift - 1); 4];
    // `sshl` by a negative count: arithmetic right shift (shifts are
    // below 32, where it is exact).
    #[allow(clippy::cast_possible_wrap, reason = "shifts are below 32")]
    let count = [-(shift as i32); 4];
    let vmax = [i32::from(max); 4];
    // `4 v` as `v << 2`: the same bits, wrapping included.
    let down = |v| t.shl_i32x4(t.add_i32x4(half, t.slli_i32x4::<2>(v)), count);
    for (s, o) in src.iter().zip(out) {
        *o = narrow8(t, down(load(s, 0)), down(load(s, 4)), vmax);
    }
    fast::down_unit_row(rest, frac, max, out_rest);
}

pub(super) fn down_h(t: Neon, src: &[i32], plan: &DownPlan, frac: u32, max: u16, out: &mut [u16]) {
    if plan.unit {
        unit_down(t, src, frac, max, out);
    } else {
        fast::down_h_row(src, plan, frac, max, out);
    }
}

pub(super) fn peak(_: Neon, codes: &[u16]) -> u16 {
    crate::image::peak(codes)
}

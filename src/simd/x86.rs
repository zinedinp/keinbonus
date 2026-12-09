//! x86 and x86-64: AVX2 (`vpmulld`, `vpsrad`, ...), through miraculix's
//! tokens and `avx2_fn!`, which compiles each kernel as one
//! `target_feature` function.
//!
//! - The matrix 8 pixels at a time, the vertical chroma passes 8 columns
//!   at a time: explicit AVX2.
//! - Codes to `i32` 8 at a time (`vpmovzxwd`), and back 16 at a time:
//!   `vpminsd` to `max`, then `vpackusdw`, whose saturation is the clamp
//!   at 0, and `vpermq` for the order; horizontal factor 1 (4:4:0, 4:4:4)
//!   the same way, without its taps.
//! - The other horizontal chroma passes and the largest code
//!   ([`Image::check`](crate::image::Image::check)): the scalar row loops
//!   of [`fast`], compiled here with AVX2 enabled (the same
//!   code, so the same results; the largest code `vpmaxuw`).

#![allow(
    clippy::too_many_arguments,
    reason = "planes and their geometry, one target_feature function each"
)]
#![allow(clippy::inline_always, reason = "inside the target_feature kernels")]

use miraculix::x86::ops::avx::avx2::Avx2;

use super::Level;
use crate::fast::{self, Affine, DownPlan, LOW, UpPlan};

/// The proof the kernels take.
pub(super) type Token = Avx2;

pub(super) const LEVEL: Level = Level::Avx2;

pub(super) fn warm_up() {
    miraculix::x86::warm_up();
}

pub(super) fn detect() -> Option<Token> {
    Avx2::detect()
}

/// Eight lanes from `s[i..]`.
#[inline(always)]
fn load(s: &[i32], i: usize) -> [i32; 8] {
    let mut v = [0; 8];
    v.copy_from_slice(&s[i..i + 8]);
    v
}

/// Sixteen values clamped to `0..=max` as codes: `vpminsd`, then
/// `vpackusdw` (its saturation clamps at 0) and `vpermq`.
#[inline(always)]
fn narrow16(t: Avx2, v: [[i32; 8]; 2], max: [i32; 8]) -> [u16; 16] {
    t.packus_i32x8x2_to_u16x16(t.min_i32x8(v[0], max), t.min_i32x8(v[1], max))
}

/// The halves of `s`.
#[inline(always)]
fn halves(s: &[i32; 16]) -> [[i32; 8]; 2] {
    let (lo, hi) = s.split_at(8);
    [load(lo, 0), load(hi, 0)]
}

miraculix::avx2_fn! {
    /// One output row of [`Affine`] for eight pixels.
    fn row(t: Avx2, k: &Affine, r: usize, x: [[i32; 8]; 3]) -> [i32; 8] {
        let (h, l) = (k.high[r], k.low[r]);
        let mut high = [k.c[r]; 8];
        let mut low = [k.c_low[r]; 8];
        let mut j = 0;
        while j < 3 {
            high = t.add_i32x8(high, t.mul_i32x8([h[j]; 8], x[j]));
            low = t.add_i32x8(low, t.mul_i32x8([l[j]; 8], x[j]));
            j += 1;
        }
        let sum = t.add_i32x8(high, t.sra_i32x8::<LOW>(low));
        let v = t.sra_count_i32x8(sum, k.shift[r]);
        t.max_i32x8(t.min_i32x8(v, [k.max[r]; 8]), [k.min[r]; 8])
    }
}

miraculix::avx2_fn! {
    pub(super) fn affine(t: Avx2, k: &Affine, x0: &[i32], x1: &[i32], x2: &[i32], o0: &mut [i32], o1: &mut [i32], o2: &mut [i32]) {
        let n = x0.len();
        let body = n / 8 * 8;
        let mut i = 0;
        while i < body {
            let x = [load(x0, i), load(x1, i), load(x2, i)];
            o0[i..i + 8].copy_from_slice(&row(t, k, 0, x));
            o1[i..i + 8].copy_from_slice(&row(t, k, 1, x));
            o2[i..i + 8].copy_from_slice(&row(t, k, 2, x));
            i += 8;
        }
        while i < n {
            let v = k.pixel([x0[i], x1[i], x2[i]]);
            (o0[i], o1[i], o2[i]) = (v[0], v[1], v[2]);
            i += 1;
        }
    }
}

miraculix::avx2_fn! {
    pub(super) fn up_v(t: Avx2, a: &[i32], b: &[i32], wa: i32, wb: i32, out: &mut [i32]) {
        let n = out.len();
        let body = n / 8 * 8;
        let mut x = 0;
        while x < body {
            let v = t.add_i32x8(t.mul_i32x8([wa; 8], load(a, x)), t.mul_i32x8([wb; 8], load(b, x)));
            out[x..x + 8].copy_from_slice(&v);
            x += 8;
        }
        while x < n {
            out[x] = wa * a[x] + wb * b[x];
            x += 1;
        }
    }
}

miraculix::avx2_fn! {
    pub(super) fn down_v(t: Avx2, r: [&[i32]; 3], w: [i32; 3], out: &mut [i32]) {
        let n = out.len();
        let body = n / 8 * 8;
        let mut x = 0;
        while x < body {
            let mut v = t.mul_i32x8([w[0]; 8], load(r[0], x));
            v = t.add_i32x8(v, t.mul_i32x8([w[1]; 8], load(r[1], x)));
            v = t.add_i32x8(v, t.mul_i32x8([w[2]; 8], load(r[2], x)));
            out[x..x + 8].copy_from_slice(&v);
            x += 8;
        }
        while x < n {
            out[x] = w[0] * r[0][x] + w[1] * r[1][x] + w[2] * r[2][x];
            x += 1;
        }
    }
}

miraculix::avx2_fn! {
    pub(super) fn widen(t: Avx2, src: &[u16], shift: u32, out: &mut [i32]) {
        let n = out.len().min(src.len());
        let (src, rest) = src[..n].as_chunks::<8>();
        let (out, out_rest) = out[..n].as_chunks_mut::<8>();
        for (s, o) in src.iter().zip(out) {
            *o = t.sll_i32x8(t.cvtepu16_i32x8(*s), shift);
        }
        fast::widen_row(rest, shift, out_rest);
    }
}

miraculix::avx2_fn! {
    pub(super) fn narrow(t: Avx2, src: &[i32], max: u16, out: &mut [u16]) {
        let n = out.len().min(src.len());
        let (src, rest) = src[..n].as_chunks::<16>();
        let (out, out_rest) = out[..n].as_chunks_mut::<16>();
        let vmax = [i32::from(max); 8];
        for (s, o) in src.iter().zip(out) {
            *o = narrow16(t, halves(s), vmax);
        }
        fast::narrow_row(rest, max, out_rest);
    }
}

miraculix::avx2_fn! {
    pub(super) fn up_h(t: Avx2, src: &[u16], plan: &UpPlan, out: &mut [i32]) {
        if plan.unit {
            widen(t, src, 2, out);
        } else {
            fast::up_h_row(src, plan, out);
        }
    }
}

miraculix::avx2_fn! {
    /// [`fast::down_unit_row`] 16 outputs at a time.
    #[inline(always)]
    fn unit_down(t: Avx2, src: &[i32], frac: u32, max: u16, out: &mut [u16]) {
        let n = out.len().min(src.len());
        let (src, rest) = src[..n].as_chunks::<16>();
        let (out, out_rest) = out[..n].as_chunks_mut::<16>();
        let shift = frac + 4;
        let half = [1 << (shift - 1); 8];
        let vmax = [i32::from(max); 8];
        // `4 v` as `v << 2`: the same bits, wrapping included.
        let down = |v| t.sra_count_i32x8(t.add_i32x8(half, t.shl_i32x8::<2>(v)), shift);
        for (s, o) in src.iter().zip(out) {
            let [lo, hi] = halves(s);
            *o = narrow16(t, [down(lo), down(hi)], vmax);
        }
        fast::down_unit_row(rest, frac, max, out_rest);
    }
}

miraculix::avx2_fn! {
    pub(super) fn down_h(t: Avx2, src: &[i32], plan: &DownPlan, frac: u32, max: u16, out: &mut [u16]) {
        if plan.unit {
            unit_down(t, src, frac, max, out);
        } else {
            fast::down_h_row(src, plan, frac, max, out);
        }
    }
}

miraculix::avx2_fn! {
    /// The largest code: the fold `vpmaxuw` 16 codes at a time.
    pub(super) fn peak(t: Avx2, codes: &[u16]) -> u16 {
        let _ = t;
        codes.iter().fold(0, |m, &c| m.max(c))
    }
}

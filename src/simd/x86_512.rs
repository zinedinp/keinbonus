//! x86 and x86-64: AVX-512 on `zmm` registers (F, BW, DQ, VL: the
//! x86-64-v4 level), through miraculix's `V4` token and `avx512_v4_fn!`,
//! which compiles each kernel as one `target_feature` function. Chosen
//! over AVX2 where the CPU has it and miraculix allows 512-bit code.
//!
//! - The matrix 16 pixels at a time, the vertical chroma passes 16 columns
//!   at a time; the last partial step with masked loads and stores (`k`
//!   registers) instead of a scalar remainder.
//! - The horizontal chroma passes: the factor-2 interior 16 pairs at a
//!   time, also with a masked last step. Upsampling interleaves the even
//!   and odd outputs with one two-source dword permute (`vpermt2d`) per 16
//!   outputs; downsampling picks each tap's every other sample out of two
//!   loads with one. Factor 1 (4:4:0, 4:4:4) reads one sample per output,
//!   times 4: a widening by 2 bits up, 16 at a time down. The clamped
//!   edges (at most 3 outputs at either end of a row) run the scalar
//!   loops, compiled here with AVX-512 enabled: a gather per edge would
//!   cost more than it saves.
//! - The largest code, for [`Image::check`](crate::image::Image::check):
//!   `vpmaxuw` 128 codes a step.
//! - Codes to and from `i32`: `vpmovzxwd`, and `vpmovdw` after the clamp
//!   to `0..=max` (`vpmovusdw` would only fold in a `max` of 65535).
//!
//! Every operation is a method of miraculix's tokens (from 0.8.4: the
//! dword permutes, the 16-bit widening and narrowing, the masked 16-bit
//! accesses), on arrays that stay in registers once inlined: no `unsafe`
//! here.
//!
//! Downclocking: miraculix's 512-bit policy ([`wanted`]) decides. Its
//! default keeps Skylake-SP and Cascade Lake, whose clock drops under
//! heavy `zmm` use, on AVX2; `miraculix::x86::set_vector_width` before
//! [`warm_up`](super::warm_up) overrides it.

#![allow(
    clippy::too_many_arguments,
    reason = "planes and their geometry, one target_feature function each"
)]
#![allow(clippy::inline_always, reason = "inside the target_feature kernels")]

use core::ops::Range;

use miraculix::x86::bundles::V4;

use crate::fast::{self, Affine, DownPlan, Interior, LOW, UpPlan};

/// The proof the kernels take.
pub(super) type Token = V4;

/// Sixteen `i32` lanes: one `zmm` register once inlined.
type I32x16 = [i32; 16];

pub(super) fn detect() -> Option<Token> {
    V4::detect()
}

/// Whether [`warm_up`](super::warm_up) takes these kernels over AVX2:
/// miraculix's [`allows_512`](miraculix::x86::allows_512), no on CPUs whose
/// clock drops for 512-bit code (under its default width policy).
pub(super) fn wanted() -> bool {
    miraculix::x86::allows_512()
}

/// `s[..16]`, fewer if `s` is shorter, zeros in the other lanes (a masked
/// `vmovdqu32` on the last step, a plain load on the others).
#[inline(always)]
fn load(t: V4, s: &[i32]) -> I32x16 {
    t.avx512f.partial_load_i32x16(s)
}

/// Writes the first `min(out.len(), 16)` lanes of `v` to `out`.
#[inline(always)]
fn store(t: V4, v: I32x16, out: &mut [i32]) {
    t.avx512f.partial_store_i32x16(v, out);
}

/// `s[..16]` widened to `i32` (`vpmovzxwd`), as [`load`].
#[inline(always)]
fn load_u16(t: V4, s: &[u16]) -> I32x16 {
    t.avx512f
        .cvtepu16_i32x16(t.avx512bw_vl().partial_load_u16x16(s))
}

/// The low 16 bits of each lane (`vpmovdw`), as [`store`]: callers clamp
/// first.
#[inline(always)]
fn store_u16(t: V4, v: I32x16, out: &mut [u16]) {
    t.avx512bw_vl()
        .partial_store_u16x16(t.avx512f.cvtepi32_u16x16(v), out);
}

/// `v` clamped to `0..=max`.
#[inline(always)]
fn clamp(t: V4, v: I32x16, max: I32x16) -> I32x16 {
    t.avx512f.min_i32x16(t.avx512f.max_i32x16(v, [0; 16]), max)
}

/// `acc + w x`; `acc` itself for a weight 0.
#[inline(always)]
fn mul_add(t: V4, acc: I32x16, w: i32, x: I32x16) -> I32x16 {
    if w == 0 {
        acc
    } else {
        t.avx512f.add_i32x16(acc, t.avx512f.mul_i32x16([w; 16], x))
    }
}

/// Calls `f` on `r` in steps of 16, the last one shorter: the full steps
/// have slices of constant length, so their masks fold away.
#[inline(always)]
fn steps(r: Range<usize>, mut f: impl FnMut(Range<usize>)) {
    let body = r.start + r.len() / 16 * 16;
    let mut i = r.start;
    while i < body {
        f(i..i + 16);
        i += 16;
    }
    if i < r.end {
        f(i..r.end);
    }
}

/// One output row of [`Affine`] for sixteen pixels.
#[inline(always)]
fn row(t: V4, k: &Affine, r: usize, x: [I32x16; 3]) -> I32x16 {
    let f = t.avx512f;
    let (h, l) = (k.high[r], k.low[r]);
    let mut high = [k.c[r]; 16];
    let mut low = [k.c_low[r]; 16];
    for j in 0..3 {
        high = f.add_i32x16(high, f.mul_i32x16([h[j]; 16], x[j]));
        low = f.add_i32x16(low, f.mul_i32x16([l[j]; 16], x[j]));
    }
    let sum = f.add_i32x16(high, f.sra_i32x16::<LOW>(low));
    let v = f.sra_count_i32x16(sum, k.shift[r]);
    f.max_i32x16(f.min_i32x16(v, [k.max[r]; 16]), [k.min[r]; 16])
}

miraculix::avx512_v4_fn! {
    pub(super) fn affine(t: V4, k: &Affine, x0: &[i32], x1: &[i32], x2: &[i32], o0: &mut [i32], o1: &mut [i32], o2: &mut [i32]) {
        // One length for all, so the steps need no bounds checks.
        let n = x0.len();
        let (x1, x2) = (&x1[..n], &x2[..n]);
        let (o0, o1, o2) = (&mut o0[..n], &mut o1[..n], &mut o2[..n]);
        steps(0..n, #[inline(always)] |s| {
            let x = [load(t, &x0[s.clone()]), load(t, &x1[s.clone()]), load(t, &x2[s.clone()])];
            store(t, row(t, k, 0, x), &mut o0[s.clone()]);
            store(t, row(t, k, 1, x), &mut o1[s.clone()]);
            store(t, row(t, k, 2, x), &mut o2[s]);
        });
    }
}

miraculix::avx512_v4_fn! {
    pub(super) fn up_v(t: V4, a: &[i32], b: &[i32], wa: i32, wb: i32, out: &mut [i32]) {
        let f = t.avx512f;
        let n = out.len();
        let (a, b) = (&a[..n], &b[..n]);
        steps(0..n, #[inline(always)] |s| {
            let v = f.add_i32x16(
                f.mul_i32x16([wa; 16], load(t, &a[s.clone()])),
                f.mul_i32x16([wb; 16], load(t, &b[s.clone()])),
            );
            store(t, v, &mut out[s]);
        });
    }
}

miraculix::avx512_v4_fn! {
    pub(super) fn down_v(t: V4, r: [&[i32]; 3], w: [i32; 3], out: &mut [i32]) {
        let f = t.avx512f;
        let n = out.len();
        let r = [&r[0][..n], &r[1][..n], &r[2][..n]];
        steps(0..n, #[inline(always)] |s| {
            let mut v = f.mul_i32x16([w[0]; 16], load(t, &r[0][s.clone()]));
            v = f.add_i32x16(v, f.mul_i32x16([w[1]; 16], load(t, &r[1][s.clone()])));
            v = f.add_i32x16(v, f.mul_i32x16([w[2]; 16], load(t, &r[2][s.clone()])));
            store(t, v, &mut out[s]);
        });
    }
}

miraculix::avx512_v4_fn! {
    pub(super) fn widen(t: V4, src: &[u16], shift: u32, out: &mut [i32]) {
        steps(0..out.len().min(src.len()), #[inline(always)] |s| {
            let v = t.avx512f.sll_i32x16(load_u16(t, &src[s.clone()]), shift);
            store(t, v, &mut out[s]);
        });
    }
}

miraculix::avx512_v4_fn! {
    pub(super) fn narrow(t: V4, src: &[i32], max: u16, out: &mut [u16]) {
        let max = [i32::from(max); 16];
        steps(0..out.len().min(src.len()), #[inline(always)] |s| {
            store_u16(t, clamp(t, load(t, &src[s.clone()]), max), &mut out[s]);
        });
    }
}

/// Upsampled samples `xs` with their own (clamped) taps.
#[inline(always)]
fn up_edge(src: &[u16], plan: &UpPlan, out: &mut [i32], xs: Range<usize>) {
    for x in xs {
        let [(a, wa), (b, wb)] = plan.x[x];
        out[x] = wa * i32::from(src[a]) + wb * i32::from(src[b]);
    }
}

/// Lane `j` of the even and odd outputs to lanes `2j` and `2j + 1`: the
/// first 16 outputs (`vpermt2d` indices, 16 and up from the second source).
const INTERLEAVE_LO: [u32; 16] = [0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23];
/// As [`INTERLEAVE_LO`], the next 16 outputs.
const INTERLEAVE_HI: [u32; 16] = [8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31];
/// Every other lane of two registers, from the first.
const EVEN: [u32; 16] = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30];

miraculix::avx512_v4_fn! {
    pub(super) fn up_h(t: V4, src: &[u16], plan: &UpPlan, out: &mut [i32]) {
        if plan.unit {
            widen(t, src, 2, out);
            return;
        }
        let Some(Interior { rel, range }) = &plan.inner else {
            fast::up_h_row(src, plan, out);
            return;
        };
        let f = t.avx512f;
        up_edge(src, plan, out, 0..2 * range.start);
        let [[(a0, w0), (b0, v0)], [(a1, w1), (b1, v1)]] = *rel;
        // Pairs `p` of the interior: outputs `2i + q` from the taps `rel[q]`
        // relative to `i`.
        steps(range.clone(), #[inline(always)] |p| {
            let m = p.len();
            let at = |d: isize| load_u16(t, &src[p.start.wrapping_add_signed(d)..][..m]);
            let even = mul_add(t, mul_add(t, [0; 16], w0, at(a0)), v0, at(b0));
            let odd = mul_add(t, mul_add(t, [0; 16], w1, at(a1)), v1, at(b1));
            let o = &mut out[2 * p.start..2 * p.end];
            store(t, f.permutex2var_i32x16(even, INTERLEAVE_LO, odd), &mut o[..(2 * m).min(16)]);
            if 2 * m > 16 {
                store(t, f.permutex2var_i32x16(even, INTERLEAVE_HI, odd), &mut o[16..]);
            }
        });
        up_edge(src, plan, out, 2 * range.end..plan.x.len());
    }
}

/// Downsampled samples `is` with their own (clamped) taps.
#[inline(always)]
fn down_edge(
    src: &[i32],
    plan: &DownPlan,
    shift: u32,
    max: u16,
    out: &mut [u16],
    is: Range<usize>,
) {
    let half = 1i32 << (shift - 1);
    for i in is {
        let [(a, wa), (b, wb), (c, wc)] = plan.x[i];
        out[i] = fast::narrow(
            (half + wa * src[a] + wb * src[b] + wc * src[c]) >> shift,
            max,
        );
    }
}

miraculix::avx512_v4_fn! {
    /// [`fast::down_unit_row`] 16 outputs at a time.
    #[inline(always)]
    fn unit_down(t: V4, src: &[i32], frac: u32, max: u16, out: &mut [u16]) {
        let f = t.avx512f;
        let shift = frac + 4;
        let half = [1 << (shift - 1); 16];
        let max = [i32::from(max); 16];
        steps(0..out.len().min(src.len()), #[inline(always)] |s| {
            // `4 v` as `v << 2`: the same bits, wrapping included.
            let v = f.add_i32x16(half, f.shl_i32x16::<2>(load(t, &src[s.clone()])));
            store_u16(t, clamp(t, f.sra_count_i32x16(v, shift), max), &mut out[s]);
        });
    }
}

miraculix::avx512_v4_fn! {
    pub(super) fn down_h(t: V4, src: &[i32], plan: &DownPlan, frac: u32, max: u16, out: &mut [u16]) {
        if plan.unit {
            unit_down(t, src, frac, max, out);
            return;
        }
        let Some(Interior { rel: [rel], range }) = &plan.inner else {
            fast::down_h_row(src, plan, frac, max, out);
            return;
        };
        let f = t.avx512f;
        let shift = frac + 4;
        down_edge(src, plan, shift, max, out, 0..range.start);
        let half = [1 << (shift - 1); 16];
        let vmax = [i32::from(max); 16];
        // Outputs `p` of the interior from the taps `rel` relative to `2i`.
        steps(range.clone(), #[inline(always)] |p| {
            // Inputs `2i + d`: every other one of the `2m - 1` from
            // `2 p.start + d`, out of two loads.
            let n = 2 * p.len() - 1;
            let tap = |d: isize| {
                let s = &src[(2 * p.start).wrapping_add_signed(d)..][..n];
                let (a, b) = s.split_at(n.min(16));
                f.permutex2var_i32x16(load(t, a), EVEN, load(t, b))
            };
            let mut v = half;
            for &(d, w) in rel {
                if w != 0 {
                    v = mul_add(t, v, w, tap(d));
                }
            }
            store_u16(t, clamp(t, f.sra_count_i32x16(v, shift), vmax), &mut out[p]);
        });
        down_edge(src, plan, shift, max, out, range.end..plan.cw);
    }
}

miraculix::avx512_v4_fn! {
    /// The largest code: `vpmaxuw` into four accumulators of 32 codes (128
    /// a step, so four loads are in flight), the last step masked.
    pub(super) fn peak(t: V4, codes: &[u16]) -> u16 {
        let bw = t.avx512bw;
        let mut acc = [[0u16; 32]; 4];
        let (chunks, rest) = codes.as_chunks::<128>();
        for c in chunks {
            for (a, c) in acc.iter_mut().zip(c.as_chunks::<32>().0) {
                *a = bw.max_u16x32(*a, *c);
            }
        }
        for (a, c) in acc.iter_mut().zip(rest.chunks(32)) {
            // Zeros past the end leave the maximum alone.
            *a = bw.max_u16x32(*a, bw.partial_load_u16x32(c));
        }
        let v = bw.max_u16x32(bw.max_u16x32(acc[0], acc[1]), bw.max_u16x32(acc[2], acc[3]));
        bw.reduce_max_u16x32(v)
    }
}

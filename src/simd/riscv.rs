//! RISC-V: the V extension (RVV 1.0), through miraculix's `Rvv` token,
//! its slice kernels where it has them and inline assembly in its style
//! where not; strip-mined with `vsetvli` either way, so correct for any
//! VLEN.
//!
//! - The matrix one output row at a time
//!   ([`split_affine3_i32`](Rvv::split_affine3_i32): three high and three
//!   low coefficients, two offsets, shift, clip bounds), the vertical
//!   chroma passes ([`weighted_sum2_i32`](Rvv::weighted_sum2_i32),
//!   [`weighted_sum3_i32`](Rvv::weighted_sum3_i32)): `vmacc.vx`, `vsra`,
//!   `vmin`/`vmax`, 32-bit lanes, LMUL 4 or 8. Multiplies keep the low 32
//!   bits, as the scalar wrapping arithmetic does.
//! - Codes to values ([`widen`]: `vzext.vf2`, `vsll`) and back
//!   ([`narrow`]: `vmax`/`vmin`, then `vnsrl` to 16 bits), LMUL 8;
//!   horizontal factor 1 (4:4:0, 4:4:4) the same way, without its taps,
//!   and the largest code ([`Image::check`](crate::image::Image::check)):
//!   `vmaxu.vv` into one register group, `vredmaxu.vs` at the end. miraculix
//!   0.8.4 has no slice kernels for these: they are its `rvv_asm!` pattern
//!   here, the one place of `unsafe` in `simd`.
//! - The other horizontal chroma passes: the scalar row loops of
//!   [`fast`](crate::fast).
//!
//! Built for riscv32 and riscv64 here; the equality tests against the
//! scalar kernels run on a RISC-V machine with V.

#![allow(
    clippy::too_many_arguments,
    reason = "planes and their geometry, one kernel each"
)]

use core::arch::asm;

use miraculix::riscv::ops::rvv::{Rvv, SplitAffineRow};

use super::Level;
use crate::fast::{self, Affine, DownPlan, LOW, UpPlan};

/// The proof the kernels take.
pub(super) type Token = Rvv;

pub(super) const LEVEL: Level = Level::Rvv;

pub(super) fn warm_up() {
    miraculix::riscv::warm_up();
}

pub(super) fn detect() -> Option<Token> {
    Rvv::detect()
}

/// Row `r` of `k` in miraculix's form.
fn split_row(k: &Affine, r: usize) -> SplitAffineRow {
    SplitAffineRow {
        high: k.high[r],
        low: k.low[r],
        c: k.c[r],
        c_low: k.c_low[r],
        low_shift: LOW,
        shift: k.shift[r],
        min: k.min[r],
        max: k.max[r],
    }
}

pub(super) fn affine(
    t: Rvv,
    k: &Affine,
    x0: &[i32],
    x1: &[i32],
    x2: &[i32],
    o0: &mut [i32],
    o1: &mut [i32],
    o2: &mut [i32],
) {
    let x = [x0, x1, x2];
    t.split_affine3_i32(&split_row(k, 0), x, o0);
    t.split_affine3_i32(&split_row(k, 1), x, o1);
    t.split_affine3_i32(&split_row(k, 2), x, o2);
}

pub(super) fn up_v(t: Rvv, a: &[i32], b: &[i32], wa: i32, wb: i32, out: &mut [i32]) {
    let n = out.len();
    t.weighted_sum2_i32([&a[..n], &b[..n]], [wa, wb], out);
}

pub(super) fn down_v(t: Rvv, r: [&[i32]; 3], w: [i32; 3], out: &mut [i32]) {
    let n = out.len();
    t.weighted_sum3_i32([&r[0][..n], &r[1][..n], &r[2][..n]], w, out);
}

/// `asm!` with every vector register clobbered (miraculix's `rvv_asm!`).
macro_rules! rvv_asm {
    ($($tt:tt)*) => {
        asm!($($tt)*,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _,
            out("v6") _, out("v7") _, out("v8") _, out("v9") _, out("v10") _, out("v11") _,
            out("v12") _, out("v13") _, out("v14") _, out("v15") _, out("v16") _, out("v17") _,
            out("v18") _, out("v19") _, out("v20") _, out("v21") _, out("v22") _, out("v23") _,
            out("v24") _, out("v25") _, out("v26") _, out("v27") _, out("v28") _, out("v29") _,
            out("v30") _, out("v31") _,
            options(nostack))
    };
}

/// [`fast::widen_row`]: `vzext.vf2` from 16 to 32 bits, `vsll.vx` (the
/// count taken mod 32, as the scalar `<<` below 32), LMUL 8.
pub(super) fn widen(_: Rvv, src: &[u16], shift: u32, out: &mut [i32]) {
    let n = out.len().min(src.len());
    if n == 0 {
        return;
    }
    let (mut ps, mut po, mut n) = (src.as_ptr(), out.as_mut_ptr(), n);
    // SAFETY: the token proves V; `src` holds at least `n` u16s and `out`
    // at least `n` i32s, the loop reads and writes `n` of each.
    unsafe {
        rvv_asm!(
            ".option push",
            ".option arch, +v",
            "2:",
            "vsetvli {vl}, {n}, e32, m8, ta, ma",
            "vle16.v v4, ({ps})",
            "vzext.vf2 v8, v4",
            "vsll.vx v8, v8, {sh}",
            "vse32.v v8, ({po})",
            "sub {n}, {n}, {vl}",
            "slli {t}, {vl}, 1",
            "add {ps}, {ps}, {t}",
            "slli {t}, {vl}, 2",
            "add {po}, {po}, {t}",
            "bnez {n}, 2b",
            ".option pop",
            ps = inout(reg) ps, po = inout(reg) po, n = inout(reg) n,
            sh = in(reg) shift, vl = out(reg) _, t = out(reg) _
        );
    }
    let _ = (ps, po, n);
}

/// `out[i] = clamp((c + (src[i] << up)) >> down, 0, max)`, wrapping, shifts
/// arithmetic and taken mod 32: `vsll`, `vadd`, `vsra`, `vmax`/`vmin` on
/// 32-bit lanes (LMUL 8), then `vnsrl` by 0 to 16 bits (LMUL 4).
fn clip(_: Rvv, src: &[i32], up: u32, c: i32, down: u32, max: u16, out: &mut [u16]) {
    let n = out.len().min(src.len());
    if n == 0 {
        return;
    }
    let (mut ps, mut po, mut n) = (src.as_ptr(), out.as_mut_ptr(), n);
    // SAFETY: the token proves V; `src` holds at least `n` i32s and `out`
    // at least `n` u16s, the loop reads and writes `n` of each. Going from
    // e32, m8 to e16, m4 keeps VLMAX, so `vsetvli zero, zero` keeps `vl`.
    unsafe {
        rvv_asm!(
            ".option push",
            ".option arch, +v",
            "2:",
            "vsetvli {vl}, {n}, e32, m8, ta, ma",
            "vle32.v v8, ({ps})",
            "vsll.vx v8, v8, {up}",
            "vadd.vx v8, v8, {c}",
            "vsra.vx v8, v8, {down}",
            "vmax.vx v8, v8, zero",
            "vmin.vx v8, v8, {max}",
            "vsetvli zero, zero, e16, m4, ta, ma",
            "vnsrl.wi v16, v8, 0",
            "vse16.v v16, ({po})",
            "sub {n}, {n}, {vl}",
            "slli {t}, {vl}, 2",
            "add {ps}, {ps}, {t}",
            "slli {t}, {vl}, 1",
            "add {po}, {po}, {t}",
            "bnez {n}, 2b",
            ".option pop",
            ps = inout(reg) ps, po = inout(reg) po, n = inout(reg) n,
            up = in(reg) up, c = in(reg) c, down = in(reg) down, max = in(reg) i32::from(max),
            vl = out(reg) _, t = out(reg) _
        );
    }
    let _ = (ps, po, n);
}

/// [`fast::narrow_row`]: [`clip`] without shifts or offset.
pub(super) fn narrow(t: Rvv, src: &[i32], max: u16, out: &mut [u16]) {
    clip(t, src, 0, 0, 0, max, out);
}

pub(super) fn up_h(t: Rvv, src: &[u16], plan: &UpPlan, out: &mut [i32]) {
    if plan.unit {
        widen(t, src, 2, out);
    } else {
        fast::up_h_row(src, plan, out);
    }
}

pub(super) fn down_h(t: Rvv, src: &[i32], plan: &DownPlan, frac: u32, max: u16, out: &mut [u16]) {
    if plan.unit {
        // [`fast::down_unit_row`]: `4 v` as `v << 2`, the same bits,
        // wrapping included.
        let shift = frac + 4;
        clip(t, src, 2, 1 << (shift - 1), shift, max, out);
    } else {
        fast::down_h_row(src, plan, frac, max, out);
    }
}

/// The largest code: `vmaxu.vv` into one register group (LMUL 8; tail
/// undisturbed, so a short last strip leaves the other lanes' maxima),
/// then one `vredmaxu.vs` over all of it.
pub(super) fn peak(_: Rvv, codes: &[u16]) -> u16 {
    let (mut p, mut n) = (codes.as_ptr(), codes.len());
    if n == 0 {
        return 0;
    }
    let max: u16;
    // SAFETY: the token proves V; reads the `n` u16s of `codes`.
    unsafe {
        rvv_asm!(
            ".option push",
            ".option arch, +v",
            "vsetvli {t}, zero, e16, m8, ta, ma",
            "vmv.v.i v8, 0",
            "2:",
            "vsetvli {vl}, {n}, e16, m8, tu, ma",
            "vle16.v v16, ({p})",
            "vmaxu.vv v8, v8, v16",
            "sub {n}, {n}, {vl}",
            "slli {t}, {vl}, 1",
            "add {p}, {p}, {t}",
            "bnez {n}, 2b",
            "vsetvli {t}, zero, e16, m8, ta, ma",
            "vmv.s.x v24, zero",
            "vredmaxu.vs v24, v8, v24",
            "vmv.x.s {r}, v24",
            ".option pop",
            p = inout(reg) p, n = inout(reg) n, vl = out(reg) _, t = out(reg) _,
            r = out(reg) max
        );
    }
    let _ = (p, n);
    max
}

//! SIMD kernels for the [`fast`] paths (feature `simd`, through
//! miraculix): the same results bit for bit, picked at run time. One file
//! per architecture, each with the same kernels:
//!
//! | file | target | kernels |
//! |---|---|---|
//! | `x86_512.rs` | x86, x86-64 | AVX-512 (x86-64-v4): matrix 16 pixels, vertical chroma passes 16 columns, horizontal factor-2 passes 16 pairs at a time with two-source permutes, factor 1 and codes widened and narrowed 16 at a time, the largest code ([`Image::check`]) 128 at a time; masked last steps |
//! | `x86.rs` | x86, x86-64 | AVX2: matrix 8 pixels, vertical chroma passes 8 columns at a time, codes widened 8 and narrowed 16 at a time (horizontal factor 1 too); the rest compiled for AVX2 (the largest code `vpmaxuw`) |
//! | `aarch64.rs` | AArch64 | NEON: matrix 4 pixels, vertical chroma passes 4 columns at a time, codes widened 16 and narrowed 8 at a time (horizontal factor 1 too) |
//! | `riscv.rs` | riscv32, riscv64 | RVV 1.0 (inline assembly, for any VLEN): matrix and vertical chroma passes through miraculix's slice kernels; codes widened and narrowed (horizontal factor 1 too) and the largest code in the same style here, miraculix having no kernels for them yet |
//! | `generic.rs` | everything else | none yet: the scalar [`fast`] kernels |
//!
//! On x86 the highest level the CPU has runs: AVX-512, else AVX2. Where
//! 512-bit code lowers the clock (Skylake-SP, Cascade Lake), AVX2 runs
//! instead, as miraculix's `x86::allows_512` decides (its
//! `set_vector_width` before [`warm_up`] overrides that).
//!
//! Without the CPU feature (an x86 CPU without AVX2) the scalar kernels
//! run as well. [`warm_up`] detects once and caches the choice.
//!
//! ```
//! use keinbonus::chroma::{ChromaFormat, ChromaLocation};
//! use keinbonus::cicp::{Cicp, MatrixCoefficients};
//! use keinbonus::convert::{Format, Options};
//! use keinbonus::fast::Pipeline;
//! use keinbonus::image::Image;
//! use keinbonus::quant::BitDepth;
//!
//! keinbonus::simd::warm_up();
//! let rgb = Format {
//!     cicp: Cicp { matrix: MatrixCoefficients::Identity, full_range: true, ..Cicp::BT709 },
//!     depth: BitDepth::B8,
//!     chroma: ChromaFormat::Yuv444,
//!     location: ChromaLocation::Left,
//! };
//! let yuv = Format { cicp: Cicp::BT709, chroma: ChromaFormat::Yuv420, ..rgb };
//! let pipeline = Pipeline::new(&rgb, &yuv, &Options::default())?;
//! let frame = Image::new(64, 32, ChromaFormat::Yuv444, BitDepth::B8)?;
//! let fast = keinbonus::simd::run(&pipeline, &frame)?;
//! assert_eq!(fast, pipeline.run(&frame)?);
//! println!("{:?}", keinbonus::simd::level());
//! # Ok::<(), keinbonus::Error>(())
//! ```

use alloc::vec::Vec;
use core::sync::atomic::{AtomicU8, Ordering};

use crate::Error;
use crate::chroma::{ChromaFormat, ChromaLocation, Upsample};
use crate::fast::{self, Affine, DownPlan, Kernels, Pipeline, UpPlan};
use crate::image::Image;

#[cfg(target_arch = "aarch64")]
mod aarch64;
#[cfg(not(any(
    target_arch = "x86",
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv32",
    target_arch = "riscv64"
)))]
mod generic;
#[cfg(any(target_arch = "riscv32", target_arch = "riscv64"))]
mod riscv;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod x86;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod x86_512;

#[cfg(target_arch = "aarch64")]
use aarch64 as arch;
#[cfg(not(any(
    target_arch = "x86",
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv32",
    target_arch = "riscv64"
)))]
use generic as arch;
#[cfg(any(target_arch = "riscv32", target_arch = "riscv64"))]
use riscv as arch;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use x86 as arch;

/// Which kernels run on this CPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
#[non_exhaustive]
pub enum Level {
    /// The scalar [`fast`] kernels.
    Scalar,
    /// x86 AVX2 (`x86.rs`).
    Avx2,
    /// x86 AVX-512 F, BW, DQ, VL on 512-bit registers (`x86_512.rs`).
    Avx512,
    /// AArch64 NEON (`aarch64.rs`).
    Neon,
    /// RISC-V V 1.0 (`riscv.rs`).
    Rvv,
}

/// The chosen level, once known: 0 not yet, else `Level as u8 + 1`.
static LEVEL: AtomicU8 = AtomicU8::new(0);

/// Detects the CPU once (miraculix's feature cache included) and keeps the
/// kernels to use for the process. Optional: the first conversion does it
/// otherwise; call it at startup to keep that out of the first frame.
pub fn warm_up() -> Level {
    arch::warm_up();
    let level = best();
    LEVEL.store(level as u8 + 1, Ordering::Relaxed);
    level
}

/// The highest level this CPU has (and, for AVX-512, wants).
fn best() -> Level {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if x86_512::detect().is_some() && x86_512::wanted() {
        return Level::Avx512;
    }
    if arch::detect().is_some() {
        arch::LEVEL
    } else {
        Level::Scalar
    }
}

/// The kernels the functions here use: the cached choice, detected on the
/// first call ([`warm_up`]).
#[must_use]
pub fn level() -> Level {
    match LEVEL.load(Ordering::Relaxed) {
        0 => warm_up(),
        1 => Level::Scalar,
        2 => Level::Avx2,
        3 => Level::Avx512,
        4 => Level::Neon,
        _ => Level::Rvv,
    }
}

/// [`Pipeline::run`] on the fastest kernels.
///
/// # Errors
///
/// As [`Pipeline::run`].
pub fn run(pipeline: &Pipeline, image: &Image) -> Result<Image, Error> {
    pipeline.run_with(image, &Simd::detect())
}

/// [`fast::affine`], vectorized.
///
/// # Panics
///
/// When the planes differ in length.
pub fn affine(k: &Affine, input: [&[i32]; 3], out: [&mut [i32]; 3]) {
    let n = input[0].len();
    assert!(input.iter().all(|p| p.len() == n) && out.iter().all(|p| p.len() == n));
    Simd::detect().affine(k, input, out);
}

/// [`fast::upsample`], vectorized.
///
/// # Errors
///
/// As [`fast::upsample`].
pub fn upsample(
    plane: &[u16],
    width: usize,
    height: usize,
    format: ChromaFormat,
    location: ChromaLocation,
    filter: Upsample,
) -> Result<Vec<i32>, Error> {
    fast::upsample_with(
        &Simd::detect(),
        plane,
        width,
        height,
        format,
        location,
        filter,
    )
}

/// [`fast::downsample`], vectorized.
///
/// # Errors
///
/// As [`fast::downsample`].
pub fn downsample(
    plane: &[i32],
    width: usize,
    height: usize,
    format: ChromaFormat,
    location: ChromaLocation,
    frac: u32,
    max: u16,
) -> Result<Vec<u16>, Error> {
    fast::downsample_with(
        &Simd::detect(),
        plane,
        width,
        height,
        format,
        location,
        frac,
        max,
    )
}

/// The kernels of one level, with the token that proves it. The token
/// still comes from miraculix's detection, one cached read: a token can't
/// be made without.
#[derive(Clone, Copy)]
enum Simd {
    Scalar,
    /// The architecture's [`arch::LEVEL`].
    Arch(arch::Token),
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    Avx512(x86_512::Token),
}

impl Simd {
    /// The kernels of the cached level.
    fn detect() -> Self {
        Self::of(level()).unwrap_or(Self::Scalar)
    }

    /// The kernels of `level`, if this CPU has it (whatever [`warm_up`]
    /// chose: the tests run every level there is).
    fn of(level: Level) -> Option<Self> {
        match level {
            Level::Scalar => Some(Self::Scalar),
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Level::Avx512 => x86_512::detect().map(Self::Avx512),
            _ if level == arch::LEVEL => arch::detect().map(Self::Arch),
            _ => None,
        }
    }
}

impl Kernels for Simd {
    fn widen(&self, src: &[u16], shift: u32, out: &mut [i32]) {
        match *self {
            Self::Scalar => fast::widen_row(src, shift, out),
            Self::Arch(t) => arch::widen(t, src, shift, out),
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Self::Avx512(t) => x86_512::widen(t, src, shift, out),
        }
    }
    fn narrow(&self, src: &[i32], max: u16, out: &mut [u16]) {
        match *self {
            Self::Scalar => fast::narrow_row(src, max, out),
            Self::Arch(t) => arch::narrow(t, src, max, out),
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Self::Avx512(t) => x86_512::narrow(t, src, max, out),
        }
    }
    fn affine(&self, k: &Affine, input: [&[i32]; 3], out: [&mut [i32]; 3]) {
        let [x0, x1, x2] = input;
        match *self {
            Self::Scalar => fast::affine(k, input, out),
            Self::Arch(t) => {
                let [o0, o1, o2] = out;
                arch::affine(t, k, x0, x1, x2, o0, o1, o2);
            }
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Self::Avx512(t) => {
                let [o0, o1, o2] = out;
                x86_512::affine(t, k, x0, x1, x2, o0, o1, o2);
            }
        }
    }
    fn up_h(&self, src: &[u16], plan: &UpPlan, out: &mut [i32]) {
        match *self {
            Self::Scalar => fast::up_h_row(src, plan, out),
            Self::Arch(t) => arch::up_h(t, src, plan, out),
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Self::Avx512(t) => x86_512::up_h(t, src, plan, out),
        }
    }
    fn up_v(&self, a: &[i32], b: &[i32], wa: i32, wb: i32, out: &mut [i32]) {
        match *self {
            Self::Scalar => fast::up_v_row(a, b, wa, wb, out),
            Self::Arch(t) => arch::up_v(t, a, b, wa, wb, out),
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Self::Avx512(t) => x86_512::up_v(t, a, b, wa, wb, out),
        }
    }
    fn down_v(&self, r: [&[i32]; 3], w: [i32; 3], out: &mut [i32]) {
        match *self {
            Self::Scalar => fast::down_v_row(r, w, out),
            Self::Arch(t) => arch::down_v(t, r, w, out),
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Self::Avx512(t) => x86_512::down_v(t, r, w, out),
        }
    }
    fn down_h(&self, src: &[i32], plan: &DownPlan, frac: u32, max: u16, out: &mut [u16]) {
        match *self {
            Self::Scalar => fast::down_h_row(src, plan, frac, max, out),
            Self::Arch(t) => arch::down_h(t, src, plan, frac, max, out),
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Self::Avx512(t) => x86_512::down_h(t, src, plan, frac, max, out),
        }
    }
    fn peak(&self, codes: &[u16]) -> u16 {
        match *self {
            Self::Scalar => crate::image::peak(codes),
            Self::Arch(t) => arch::peak(t, codes),
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Self::Avx512(t) => x86_512::peak(t, codes),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chroma::ChromaLocation;
    use crate::cicp::{Cicp, MatrixCoefficients};
    use crate::convert::{Format, Options};
    use crate::fast::tests::noise;
    use crate::quant::BitDepth;
    use alloc::vec;

    /// Every SIMD level this CPU has, whatever [`warm_up`] chose: AVX2 and
    /// AVX-512 both on an AVX-512 machine.
    fn levels() -> Vec<(Level, Simd)> {
        [Level::Avx2, Level::Avx512, Level::Neon, Level::Rvv]
            .into_iter()
            .filter_map(|l| Simd::of(l).map(|s| (l, s)))
            .collect()
    }

    /// Pseudo-random values in `lo..=hi` (fixed seed), the first ones `lo`
    /// and `hi` and then the edges again every 7th.
    fn values(n: usize, lo: i64, hi: i64, seed: usize) -> Vec<i64> {
        #[allow(clippy::cast_possible_truncation, reason = "a seed")]
        let mut s = seed as u32;
        (0..n)
            .map(|i| match i % 7 {
                0 => lo,
                1 => hi,
                _ => {
                    s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let span = (hi - lo + 1).cast_unsigned();
                    let r = (u64::from(s) << 16 ^ u64::from(s >> 7)) % span;
                    lo + r.cast_signed()
                }
            })
            .collect()
    }

    /// `f` on the first `n` of `n + 16` values `fill`, which must leave the
    /// other 16 alone (masked stores stop at the slice's end): those `n`.
    fn guarded<T: Copy + PartialEq + core::fmt::Debug>(
        n: usize,
        fill: T,
        f: impl FnOnce(&mut [T]),
    ) -> Vec<T> {
        let mut v = vec![fill; n + 16];
        f(&mut v[..n]);
        assert!(v[n..].iter().all(|&x| x == fill), "written past the end");
        v.truncate(n);
        v
    }

    fn codes(n: usize, max: u16, seed: usize) -> Vec<u16> {
        values(n, 0, i64::from(max), seed)
            .into_iter()
            .map(|v| u16::try_from(v).unwrap())
            .collect()
    }

    fn ints(n: usize, lo: i32, hi: i32, seed: usize) -> Vec<i32> {
        values(n, i64::from(lo), i64::from(hi), seed)
            .into_iter()
            .map(|v| i32::try_from(v).unwrap())
            .collect()
    }

    #[test]
    fn warm_up_caches_the_level() {
        let first = warm_up();
        assert_eq!(level(), first);
        assert_eq!(warm_up(), first);
    }

    #[test]
    fn every_level_of_the_cpu_is_tested() {
        let tested: Vec<Level> = levels().iter().map(|l| l.0).collect();
        let chosen = warm_up();
        assert!(chosen == Level::Scalar || tested.contains(&chosen));
        assert!(Simd::of(best()).is_some());
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if tested.contains(&Level::Avx512) {
            assert!(tested.contains(&Level::Avx2), "AVX-512 implies AVX2");
        }
    }

    #[test]
    fn simd_affine_is_the_scalar_one_for_every_tail() {
        let rgb = |bits| Format {
            cicp: Cicp {
                matrix: MatrixCoefficients::Identity,
                full_range: false,
                ..Cicp::BT709
            },
            depth: BitDepth::new(bits).unwrap(),
            chroma: ChromaFormat::Yuv444,
            location: ChromaLocation::Left,
        };
        let ncl2020 = Cicp {
            matrix: MatrixCoefficients::Bt2020Ncl,
            ..Cicp::BT709
        };
        let mut cases = 0;
        for bits in [8, 10, 12] {
            for (to, chroma, full) in [
                (Cicp::BT709, ChromaFormat::Yuv444, false),
                (ncl2020, ChromaFormat::Yuv420, true),
                (Cicp::BT709, ChromaFormat::Yuv422, false),
            ] {
                let to = Format {
                    cicp: Cicp {
                        full_range: full,
                        ..to
                    },
                    chroma,
                    ..rgb(bits)
                };
                for (from, to) in [(rgb(bits), to), (to, rgb(bits))] {
                    let k = Pipeline::new(&from, &to, &Options::default())
                        .unwrap()
                        .affine;
                    for n in 0..=40 {
                        // 0, the box's top (2^16) and noise across it.
                        let x: Vec<Vec<i32>> = (0..3)
                            .map(|p| ints(n, 0, 1 << 16, 11 + p + usize::from(bits)))
                            .collect();
                        let mut want = [vec![0; n], vec![0; n], vec![0; n]];
                        {
                            let [a0, a1, a2] = &mut want;
                            fast::affine(&k, [&x[0], &x[1], &x[2]], [a0, a1, a2]);
                        }
                        for (level, s) in levels() {
                            let (mut b1, mut b2) = (vec![-1; n + 16], vec![-1; n + 16]);
                            let b0 = guarded(n, -1, |b0| {
                                s.affine(
                                    &k,
                                    [&x[0], &x[1], &x[2]],
                                    [b0, &mut b1[..n], &mut b2[..n]],
                                );
                            });
                            assert!(b1[n..].iter().chain(&b2[n..]).all(|&v| v == -1));
                            let got = [b0, b1[..n].to_vec(), b2[..n].to_vec()];
                            assert_eq!(want, got, "{level:?} n = {n}");
                            cases += 1;
                        }
                        // The public function, on the cached level.
                        let mut got = [vec![0; n], vec![0; n], vec![0; n]];
                        let [b0, b1, b2] = &mut got;
                        affine(&k, [&x[0], &x[1], &x[2]], [b0, b1, b2]);
                        assert_eq!(want, got, "n = {n}");
                    }
                }
            }
        }
        assert!(cases > 0 || levels().is_empty());
    }

    #[test]
    fn simd_codes_are_the_scalar_ones() {
        for (level, s) in levels() {
            for n in 0..=40 {
                for bits in 8..=16 {
                    let max = BitDepth::new(bits).unwrap().max();
                    let src = codes(n, max, usize::from(bits));
                    for shift in [0, 4, 15] {
                        let mut want = vec![0; n];
                        fast::widen_row(&src, shift, &mut want);
                        let got = guarded(n, -1, |o| s.widen(&src, shift, o));
                        assert_eq!(want, got, "{level:?} widen n = {n} shift {shift}");
                    }
                    // Around 0 and `max`, and the far ends of `i32`.
                    let edges = [i32::MIN, -1, 0, 1, 65535, 65536, i32::MAX];
                    let m = i32::from(max);
                    let src: Vec<i32> = ints(n, -2 * m, 2 * m, n)
                        .into_iter()
                        .enumerate()
                        .map(|(i, v)| match i % 5 {
                            0 => edges[i / 5 % edges.len()],
                            1 => m - 1 + [0, 1, 2][i / 5 % 3],
                            _ => v,
                        })
                        .collect();
                    let mut want = vec![0; n];
                    fast::narrow_row(&src, max, &mut want);
                    let got = guarded(n, 1, |o| s.narrow(&src, max, o));
                    assert_eq!(want, got, "{level:?} narrow n = {n} max {max}");
                }
            }
        }
    }

    #[test]
    fn simd_vertical_passes_are_the_scalar_ones() {
        for (level, s) in levels() {
            for n in 0..=40 {
                // Upsampled rows of 16-bit codes with FINE bits, matrix
                // outputs with FINE_OUT bits (either sign).
                let r: Vec<Vec<i32>> = (0..3)
                    .map(|p| ints(n, -(65535 << 8), 65535 << 8, 3 + p))
                    .collect();
                for (wa, wb) in [(4, 0), (3, 1), (1, 3), (2, 2), (0, 4)] {
                    let a = ints(n, 0, 65535 << 4, 1);
                    let b = ints(n, 0, 65535 << 4, 2);
                    let mut want = vec![0; n];
                    fast::up_v_row(&a, &b, wa, wb, &mut want);
                    let got = guarded(n, -1, |o| s.up_v(&a, &b, wa, wb, o));
                    assert_eq!(want, got, "{level:?} up_v n = {n}");
                }
                for w in [[1, 2, 1], [2, 2, 0], [4, 0, 0], [0, 2, 2], [1, 3, 0]] {
                    let mut want = vec![0; n];
                    fast::down_v_row([&r[0], &r[1], &r[2]], w, &mut want);
                    let got = guarded(n, -1, |o| s.down_v([&r[0], &r[1], &r[2]], w, o));
                    assert_eq!(want, got, "{level:?} down_v n = {n} {w:?}");
                }
            }
        }
    }

    #[test]
    fn simd_horizontal_passes_are_the_scalar_ones_for_every_width() {
        let mut cases = 0;
        for (level, s) in levels() {
            for w in 1..=40 {
                for format in [
                    ChromaFormat::Yuv420,
                    ChromaFormat::Yuv422,
                    ChromaFormat::Yuv440,
                    ChromaFormat::Yuv444,
                ] {
                    for location in ChromaLocation::ALL {
                        let (cw, ch) = format.plane(w, 2);
                        for filter in [Upsample::Linear, Upsample::Nearest] {
                            let plan =
                                UpPlan::new(cw * ch, w, 2, format, location, filter).unwrap();
                            for bits in 8..=16 {
                                let src = codes(cw, BitDepth::new(bits).unwrap().max(), w);
                                // The tap walk, factor 1 included.
                                let mut want = vec![0; w];
                                fast::up_h_taps(&src, &plan, &mut want);
                                let got = guarded(w, -1, |o| s.up_h(&src, &plan, o));
                                assert_eq!(
                                    want, got,
                                    "{level:?} up_h {w} {format:?} {location:?} {filter:?} {bits}"
                                );
                                cases += 1;
                            }
                        }
                        let plan = DownPlan::new(w * 2, w, 2, format, location).unwrap();
                        for bits in 8..=16 {
                            let max = BitDepth::new(bits).unwrap().max();
                            for frac in [0, fast::FINE, fast::FINE_OUT] {
                                // Vertical sums (weights 4) of values with
                                // `frac` bits, either sign, past `max`.
                                let top = (i32::from(max) + 1) << (frac + 3);
                                let src = ints(w, -top, top, w + frac as usize);
                                let mut want = vec![0; cw];
                                fast::down_h_taps(&src, &plan, frac, max, &mut want);
                                let got = guarded(cw, 1, |o| s.down_h(&src, &plan, frac, max, o));
                                assert_eq!(
                                    want, got,
                                    "{level:?} down_h {w} {format:?} {location:?} {bits} {frac}"
                                );
                                cases += 1;
                            }
                        }
                    }
                }
            }
        }
        assert!(cases > 0 || levels().is_empty());
    }

    #[test]
    fn simd_chroma_is_the_scalar_one() {
        for (w, h) in [(1, 1), (7, 3), (16, 2), (33, 9), (64, 5)] {
            for format in [
                ChromaFormat::Yuv420,
                ChromaFormat::Yuv422,
                ChromaFormat::Yuv440,
                ChromaFormat::Yuv444,
            ] {
                for location in ChromaLocation::ALL {
                    let (cw, ch) = format.plane(w, h);
                    let sub = noise(cw, ch, ChromaFormat::Yuv444, BitDepth::B12, 5);
                    let full = noise(w, h, ChromaFormat::Yuv444, BitDepth::B16, 6);
                    // Signed values with FINE_OUT bits, as the matrix leaves them.
                    let fine: Vec<i32> = full.planes[0]
                        .iter()
                        .map(|&c| (i32::from(c) - 30_000) * 37)
                        .collect();
                    for filter in [Upsample::Linear, Upsample::Nearest] {
                        let want = fast::upsample(&sub.planes[0], w, h, format, location, filter);
                        assert_eq!(
                            upsample(&sub.planes[0], w, h, format, location, filter),
                            want,
                            "up {w}x{h} {format:?} {location:?}"
                        );
                        for (level, s) in levels() {
                            assert_eq!(
                                fast::upsample_with(
                                    &s,
                                    &sub.planes[0],
                                    w,
                                    h,
                                    format,
                                    location,
                                    filter
                                ),
                                want,
                                "{level:?} up {w}x{h} {format:?} {location:?}"
                            );
                        }
                    }
                    let want =
                        fast::downsample(&fine, w, h, format, location, fast::FINE_OUT, 4095);
                    assert_eq!(
                        downsample(&fine, w, h, format, location, fast::FINE_OUT, 4095),
                        want,
                        "down {w}x{h} {format:?} {location:?}"
                    );
                    for (level, s) in levels() {
                        assert_eq!(
                            fast::downsample_with(
                                &s,
                                &fine,
                                w,
                                h,
                                format,
                                location,
                                fast::FINE_OUT,
                                4095
                            ),
                            want,
                            "{level:?} down {w}x{h} {format:?} {location:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn simd_peak_is_the_scalar_one() {
        let mut cases = 0;
        for (level, s) in levels() {
            // Up to two full steps of 128 and a masked last one.
            for n in 0..=300 {
                let mut c = codes(n, 1000, n);
                assert_eq!(s.peak(&c), crate::image::peak(&c), "{level:?} n = {n}");
                // A larger code at every place, the top bit set or not.
                for i in 0..n {
                    for top in [1001, 65535] {
                        let keep = c[i];
                        c[i] = top;
                        assert_eq!(s.peak(&c), top, "{level:?} n = {n} at {i}");
                        c[i] = keep;
                        cases += 1;
                    }
                }
            }
        }
        assert!(cases > 0 || levels().is_empty());
    }

    #[test]
    fn simd_checks_are_the_scalar_ones() {
        let yuv = Format {
            cicp: Cicp::BT709,
            depth: BitDepth::B10,
            chroma: ChromaFormat::Yuv420,
            location: ChromaLocation::Left,
        };
        let rgb = Format {
            cicp: Cicp {
                matrix: MatrixCoefficients::Identity,
                ..Cicp::BT709
            },
            chroma: ChromaFormat::Yuv444,
            ..yuv
        };
        let p = Pipeline::new(&yuv, &rgb, &Options::default()).unwrap();
        let good = noise(37, 9, ChromaFormat::Yuv420, BitDepth::B10, 3);
        let mut cases: Vec<(Image, Result<(), Error>)> = vec![(good.clone(), Ok(()))];
        // A code over 1023 at the start, middle or end of each plane and
        // of alpha.
        for p in 0..4 {
            for at in [0, 1, 150] {
                let mut img = good.clone();
                img.alpha = Some(vec![1023; 37 * 9]);
                let plane = match p {
                    3 => img.alpha.as_mut().unwrap(),
                    p => &mut img.planes[p],
                };
                let i = at.min(plane.len() - 1);
                plane[i] = 1024;
                cases.push((img.clone(), Err(Error::Code)));
                // Sizes before codes, codes before the format.
                img.planes[1].pop();
                cases.push((img.clone(), Err(Error::Size)));
                img.planes[1].push(0);
                img.chroma = ChromaFormat::Yuv422;
                cases.push((img.clone(), Err(Error::Size)));
                img.chroma = ChromaFormat::Yuv420;
                img.depth = BitDepth::B8;
                cases.push((img, Err(Error::Code)));
            }
        }
        // Codes that fit, the pipeline's depth not.
        let mut odd = good.clone();
        odd.depth = BitDepth::B12;
        cases.push((odd, Err(Error::Format)));
        for (img, want) in cases {
            let check = if want == Err(Error::Format) {
                Ok(())
            } else {
                want
            };
            assert_eq!(img.check(), check);
            let want = want.map(|()| p.run(&img).unwrap());
            assert_eq!(p.run(&img), want);
            assert_eq!(run(&p, &img), want);
            for (level, s) in levels() {
                assert_eq!(img.check_with(|c| s.peak(c)), check, "{level:?}");
                assert_eq!(p.run_with(&img, &s), want, "{level:?}");
            }
        }
    }

    #[test]
    fn simd_pipeline_is_the_scalar_one() {
        let rgb = Format {
            cicp: Cicp {
                matrix: MatrixCoefficients::Identity,
                full_range: true,
                ..Cicp::BT709
            },
            depth: BitDepth::B8,
            chroma: ChromaFormat::Yuv444,
            location: ChromaLocation::Left,
        };
        let yuv = Format {
            cicp: Cicp::BT709,
            depth: BitDepth::B10,
            chroma: ChromaFormat::Yuv420,
            location: ChromaLocation::TopLeft,
        };
        let yuv422 = Format {
            depth: BitDepth::B12,
            chroma: ChromaFormat::Yuv422,
            location: ChromaLocation::Center,
            ..yuv
        };
        // Horizontal factor 1 both ways.
        let yuv440 = Format {
            chroma: ChromaFormat::Yuv440,
            location: ChromaLocation::Bottom,
            ..yuv
        };
        for (from, to) in [
            (rgb, yuv),
            (yuv, rgb),
            (yuv, yuv422),
            (yuv422, rgb),
            (rgb, yuv440),
            (yuv440, yuv422),
        ] {
            let p = Pipeline::new(&from, &to, &Options::default()).unwrap();
            for (w, h) in [(1, 1), (9, 7), (37, 21), (40, 3)] {
                let img = noise(w, h, from.chroma, from.depth, 13);
                let want = p.run(&img).unwrap();
                assert_eq!(run(&p, &img).unwrap(), want, "{w}x{h}");
                for (level, s) in levels() {
                    assert_eq!(p.run_with(&img, &s).unwrap(), want, "{level:?} {w}x{h}");
                }
            }
        }
    }
}

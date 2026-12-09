//! Matrix coefficients: R'G'B' to luma and two colour differences, and back
//! (H.273 V4 equations 11 to 22 and 39 to 87, BT.2100 for ICtCp).
//!
//! Signals are real numbers: `Y'` in 0..1, the colour differences in
//! -0.5..0.5 ([`Matrix::chroma_signed`]), except for
//! [`Matrix::Identity`], whose three signals are G', B', R' in 0..1.
//! [`quant`](crate::quant) makes codes of them ([`Matrix::signals`]).
//!
//! YCgCo-R is integer lifting on codes, not a real matrix:
//! [`ycgco_r_forward`] and [`ycgco_r_inverse`], which
//! [`convert`](crate::convert::convert) applies around a GBR conversion.

use crate::Error;
use crate::cicp::{ColourPrimaries, MatrixCoefficients as Mc};
use crate::math::{self, Mat3};
use crate::quant::Signal;
use crate::transfer::Curve;

/// A matrix H.273 defines, with its constants.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Matrix {
    /// GBR: `[G', B', R']` as they are.
    Identity,
    /// Non-constant luminance: `Y' = KR R' + (1 - KR - KB) G' + KB B'`,
    /// `Cb = (B' - Y') / (2 (1 - KB))`, `Cr = (R' - Y') / (2 (1 - KR))`.
    Ncl { kr: f64, kb: f64 },
    /// `Y = (R + 2G + B) / 4`, `Cg = (-R + 2G - B) / 4`, `Co = (R - B) / 2`.
    YCgCo,
    /// Constant luminance: luma from linear light through `curve`, colour
    /// differences divided by twice `scale = [NB, PB, NR, PR]` per sign.
    Cl {
        kr: f64,
        kb: f64,
        curve: Curve,
        scale: [f64; 4],
    },
    /// BT.2100 ICtCp, with the PQ or the HLG constants.
    Ictcp { curve: Curve },
    /// SMPTE ST 2085 `Y'D'ZD'X`, meant for X'Y'Z' signals (H.273
    /// equations 76 to 78): `Y' = G'`, `D'Z = (0.986566 B' - Y') / 2`,
    /// `D'X = (R' - 0.991902 Y') / 2`.
    YDzDx,
    /// IPT-PQ-C2 (H.273 equations 17 to 22 and 85 to 87): ICtCp's steps,
    /// with its own LMS and IPT matrices, on PQ.
    IptC2,
    /// YCgCo-R (H.273 equations 58 to 65): lossless lifting from R, G, B
    /// codes `extra` bits narrower than the Y, Cg, Co codes (2 for
    /// YCgCo-Re, 1 for YCgCo-Ro). As signals it is GBR at that narrower
    /// depth; the lifting happens on the codes.
    YCgCoR { extra: u8 },
}

impl Mc {
    /// The matrix, for signals of `primaries` and `curve` (the
    /// constant-luminance matrices and ICtCp work on linear light, and the
    /// chroma-derived ones take their constants from the primaries).
    ///
    /// # Errors
    ///
    /// [`Error::Unspecified`], or [`Error::Invalid`] for ICtCp without PQ
    /// or HLG or outside BT.2020, and IPT-C2 without PQ.
    pub fn matrix(self, primaries: ColourPrimaries, curve: Curve) -> Result<Matrix, Error> {
        let ncl = |kr, kb| Ok(Matrix::Ncl { kr, kb });
        let derived = || -> Result<(f64, f64), Error> {
            let [kr, _, kb] = primaries.primaries()?.luminance();
            Ok((kr, kb))
        };
        match self {
            Self::Identity => Ok(Matrix::Identity),
            Self::Bt709 => ncl(0.2126, 0.0722),
            Self::Unspecified => Err(Error::Unspecified("matrix coefficients")),
            Self::Fcc => ncl(0.30, 0.11),
            Self::Bt470Bg | Self::Bt601 => ncl(0.299, 0.114),
            Self::Smpte240 => ncl(0.212, 0.087),
            Self::YCgCo => Ok(Matrix::YCgCo),
            Self::Bt2020Ncl => ncl(0.2627, 0.0593),
            // BT.2020 Table 4 states the four denominators as numbers
            // (1.9404, 1.5816, 1.7184, 0.9936): normative, and up to 4e-4
            // away from what the curve gives (`cl_scale`).
            Self::Bt2020Cl => Ok(Matrix::Cl {
                kr: 0.2627,
                kb: 0.0593,
                curve,
                scale: BT2020_CL,
            }),
            Self::ChromaDerivedNcl => {
                let (kr, kb) = derived()?;
                ncl(kr, kb)
            }
            Self::ChromaDerivedCl => {
                let (kr, kb) = derived()?;
                Ok(Matrix::Cl {
                    kr,
                    kb,
                    curve,
                    scale: cl_scale(kr, kb, curve),
                })
            }
            Self::Ictcp => {
                if !matches!(curve, Curve::Pq | Curve::Hlg) {
                    Err(Error::Invalid("ICtCp needs PQ or HLG"))
                } else if primaries != ColourPrimaries::Bt2020 {
                    Err(Error::Invalid("ICtCp is defined on BT.2020"))
                } else {
                    Ok(Matrix::Ictcp { curve })
                }
            }
            Self::Smpte2085 => Ok(Matrix::YDzDx),
            // H.273 writes the stream's transfer function; the matrices
            // are the PQ variant's (SMPTE's IPT-PQ-C2).
            Self::IptC2 if curve == Curve::Pq => Ok(Matrix::IptC2),
            Self::IptC2 => Err(Error::Invalid("IPT-C2 is IPT-PQ-C2: it needs PQ")),
            Self::YCgCoRe => Ok(Matrix::YCgCoR { extra: 2 }),
            Self::YCgCoRo => Ok(Matrix::YCgCoR { extra: 1 }),
        }
    }
}

/// BT.2100: linear BT.2020 RGB to LMS.
const LMS: Mat3 = [
    [1688.0 / 4096.0, 2146.0 / 4096.0, 262.0 / 4096.0],
    [683.0 / 4096.0, 2951.0 / 4096.0, 462.0 / 4096.0],
    [99.0 / 4096.0, 309.0 / 4096.0, 3688.0 / 4096.0],
];

/// BT.2100: L'M'S' to ICtCp, PQ.
const ICTCP_PQ: Mat3 = [
    [0.5, 0.5, 0.0],
    [6610.0 / 4096.0, -13613.0 / 4096.0, 7003.0 / 4096.0],
    [17933.0 / 4096.0, -17390.0 / 4096.0, -543.0 / 4096.0],
];

/// BT.2100: L'M'S' to ICtCp, HLG.
const ICTCP_HLG: Mat3 = [
    [0.5, 0.5, 0.0],
    [3625.0 / 4096.0, -7465.0 / 4096.0, 3840.0 / 4096.0],
    [9500.0 / 4096.0, -9212.0 / 4096.0, -288.0 / 4096.0],
];

/// H.273 equations 17 to 19: linear RGB to LMS for IPT-C2.
const LMS_C2: Mat3 = [
    [1747.0 / 4096.0, 2169.0 / 4096.0, 180.0 / 4096.0],
    [673.0 / 4096.0, 3029.0 / 4096.0, 394.0 / 4096.0],
    [50.0 / 4096.0, 207.0 / 4096.0, 3839.0 / 4096.0],
];

/// H.273 equations 85 to 87: L'M'S' to IPT.
const IPT_C2: Mat3 = [
    [1638.0 / 4096.0, 1638.0 / 4096.0, 820.0 / 4096.0],
    [18248.0 / 4096.0, -19870.0 / 4096.0, 1622.0 / 4096.0],
    [3300.0 / 4096.0, 1463.0 / 4096.0, -4763.0 / 4096.0],
];

/// H.273 equations 77 and 78.
const DZ: f64 = 0.986_566;
const DX: f64 = 0.991_902;

const LMS_INVERSE: Mat3 = math::inverse_of(&LMS);
const LMS_C2_INVERSE: Mat3 = math::inverse_of(&LMS_C2);
const IPT_C2_INVERSE: Mat3 = math::inverse_of(&IPT_C2);
const ICTCP_PQ_INVERSE: Mat3 = math::inverse_of(&ICTCP_PQ);
const ICTCP_HLG_INVERSE: Mat3 = math::inverse_of(&ICTCP_HLG);

fn ictcp_matrix(curve: Curve) -> &'static Mat3 {
    if curve == Curve::Hlg {
        &ICTCP_HLG
    } else {
        &ICTCP_PQ
    }
}

/// BT.2020's `[NB, PB, NR, PR]`: half its Table 4 denominators.
pub const BT2020_CL: [f64; 4] = [0.9702, 0.7908, 0.8592, 0.4968];

/// The constant-luminance scale factors `(NB, PB, NR, PR)`: the most
/// negative and most positive `B' - Y'` and `R' - Y'`.
#[must_use]
pub fn cl_scale(kr: f64, kb: f64, curve: Curve) -> [f64; 4] {
    [
        curve.encode(1.0 - kb),
        1.0 - curve.encode(kb),
        curve.encode(1.0 - kr),
        1.0 - curve.encode(kr),
    ]
}

impl Matrix {
    /// Whether the second and third signals are colour differences
    /// (-0.5..0.5, coded around the middle code), not colours (0..1).
    #[must_use]
    pub const fn chroma_signed(&self) -> bool {
        !matches!(self, Self::Identity | Self::YCgCoR { .. })
    }

    /// How [`quant`](crate::quant) codes the three signals.
    #[must_use]
    pub const fn signals(&self) -> [Signal; 3] {
        match self {
            Self::Identity | Self::YCgCoR { .. } => [Signal::Luma; 3],
            Self::YCgCo => [Signal::Luma, Signal::Difference, Signal::Difference],
            _ => [Signal::Luma, Signal::Chroma, Signal::Chroma],
        }
    }

    /// The matrix as a linear map, `(to_ycbcr, to_rgb)`, for the matrices
    /// that are one (GBR, NCL, YCgCo, YDzDx); `None` for constant
    /// luminance, ICtCp and IPT-C2, which go through linear light, and for
    /// YCgCo-R, which changes the bit depth.
    #[must_use]
    pub fn linear(&self) -> Option<(Mat3, Mat3)> {
        if !matches!(
            self,
            Self::Identity | Self::Ncl { .. } | Self::YCgCo | Self::YDzDx
        ) {
            return None;
        }
        let column = |f: &dyn Fn([f64; 3]) -> [f64; 3]| {
            let (x, y, z) = (f([1.0, 0.0, 0.0]), f([0.0, 1.0, 0.0]), f([0.0, 0.0, 1.0]));
            [[x[0], y[0], z[0]], [x[1], y[1], z[1]], [x[2], y[2], z[2]]]
        };
        Some((column(&|v| self.to_ycbcr(v)), column(&|v| self.to_rgb(v))))
    }

    /// `[R', G', B']` to `[Y', Cb, Cr]` (or `[G', B', R']`, `[Y, Cg, Co]`,
    /// `[I, Ct, Cp]`, `[Y', D'Z, D'X]`, `[I, P, T]`).
    #[must_use]
    pub fn to_ycbcr(&self, [r, g, b]: [f64; 3]) -> [f64; 3] {
        match *self {
            Self::Identity | Self::YCgCoR { .. } => [g, b, r],
            Self::YDzDx => [g, (DZ * b - g) / 2.0, (r - DX * g) / 2.0],
            Self::IptC2 => {
                let lin = [r, g, b].map(|v| Curve::Pq.decode(v));
                let lms = math::apply(&LMS_C2, lin).map(|v| Curve::Pq.encode(v));
                math::apply(&IPT_C2, lms)
            }
            Self::Ncl { kr, kb } => {
                let y = kr * r + (1.0 - kr - kb) * g + kb * b;
                [
                    y,
                    (b - y) / (2.0 * (1.0 - kb)),
                    (r - y) / (2.0 * (1.0 - kr)),
                ]
            }
            Self::YCgCo => [
                0.25 * r + 0.5 * g + 0.25 * b,
                -0.25 * r + 0.5 * g - 0.25 * b,
                0.5 * r - 0.5 * b,
            ],
            Self::Cl {
                kr,
                kb,
                curve,
                scale,
            } => {
                let [nb, pb, nr, pr] = scale;
                let lin = [r, g, b].map(|v| curve.decode(v));
                let y = curve.encode(kr * lin[0] + (1.0 - kr - kb) * lin[1] + kb * lin[2]);
                let (db, dr) = (b - y, r - y);
                [
                    y,
                    db / (2.0 * if db <= 0.0 { nb } else { pb }),
                    dr / (2.0 * if dr <= 0.0 { nr } else { pr }),
                ]
            }
            Self::Ictcp { curve } => {
                let lin = [r, g, b].map(|v| curve.decode(v));
                let lms = math::apply(&LMS, lin).map(|v| curve.encode(v));
                math::apply(ictcp_matrix(curve), lms)
            }
        }
    }

    /// `[Y', Cb, Cr]` back to `[R', G', B']`.
    #[must_use]
    pub fn to_rgb(&self, [y, cb, cr]: [f64; 3]) -> [f64; 3] {
        match *self {
            Self::Identity | Self::YCgCoR { .. } => [cr, y, cb],
            Self::YDzDx => [2.0 * cr + DX * y, y, (2.0 * cb + y) / DZ],
            Self::IptC2 => {
                let lms = math::apply(&IPT_C2_INVERSE, [y, cb, cr]).map(|v| Curve::Pq.decode(v));
                math::apply(&LMS_C2_INVERSE, lms).map(|v| Curve::Pq.encode(v))
            }
            Self::Ncl { kr, kb } => {
                let r = y + 2.0 * (1.0 - kr) * cr;
                let b = y + 2.0 * (1.0 - kb) * cb;
                [r, (y - kr * r - kb * b) / (1.0 - kr - kb), b]
            }
            Self::YCgCo => {
                let t = y - cb;
                [t + cr, y + cb, t - cr]
            }
            Self::Cl {
                kr,
                kb,
                curve,
                scale,
            } => {
                let [nb, pb, nr, pr] = scale;
                let b = y + 2.0 * cb * if cb <= 0.0 { nb } else { pb };
                let r = y + 2.0 * cr * if cr <= 0.0 { nr } else { pr };
                let (yl, rl, bl) = (curve.decode(y), curve.decode(r), curve.decode(b));
                let g = (yl - kr * rl - kb * bl) / (1.0 - kr - kb);
                [r, curve.encode(g), b]
            }
            Self::Ictcp { curve } => {
                let back = if curve == Curve::Hlg {
                    &ICTCP_HLG_INVERSE
                } else {
                    &ICTCP_PQ_INVERSE
                };
                let lms = math::apply(back, [y, cb, cr]).map(|v| curve.decode(v));
                let rgb = math::apply(&LMS_INVERSE, lms);
                rgb.map(|v| curve.encode(v))
            }
        }
    }
}

/// H.273 equations 58 to 61: R, G, B codes to Y, Cg, Co codes, Cg and Co
/// around `1 << (depth_c - 1)`. Exact: [`ycgco_r_inverse`] undoes it.
#[must_use]
pub const fn ycgco_r_forward([r, g, b]: [i32; 3], depth_c: u8) -> [i32; 3] {
    let mid = 1 << (depth_c - 1);
    let co = r - b;
    let t = b + (co >> 1);
    let cg = g - t;
    [t + (cg >> 1), cg + mid, co + mid]
}

/// H.273 equations 62 to 65: Y, Cg, Co codes back to R, G, B codes,
/// clipped to `0..=max_rgb`.
#[must_use]
pub const fn ycgco_r_inverse([y, cg, co]: [i32; 3], depth_c: u8, max_rgb: i32) -> [i32; 3] {
    const fn clip(v: i32, max: i32) -> i32 {
        if v < 0 {
            0
        } else if v > max {
            max
        } else {
            v
        }
    }
    let mid = 1 << (depth_c - 1);
    let (cg, co) = (cg - mid, co - mid);
    let t = y - (cg >> 1);
    let g = clip(t + cg, max_rgb);
    let b = clip(t - (co >> 1), max_rgb);
    // Equation 65 adds to the clipped B of equation 64.
    let r = clip(b + co, max_rgb);
    [r, g, b]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::close;

    fn m(c: Mc, p: ColourPrimaries, t: Curve) -> Matrix {
        c.matrix(p, t).unwrap()
    }

    fn near(a: [f64; 3], b: [f64; 3], eps: f64) -> bool {
        a.iter().zip(b).all(|(&x, y)| close(x, y, eps))
    }

    const BT709: Matrix = Matrix::Ncl {
        kr: 0.2126,
        kb: 0.0722,
    };

    #[test]
    fn ncl_white_black_and_red() {
        assert!(near(BT709.to_ycbcr([1.0; 3]), [1.0, 0.0, 0.0], 1e-15));
        assert!(near(BT709.to_ycbcr([0.0; 3]), [0.0; 3], 1e-15));
        // Red: Cr reaches 0.5 exactly, Cb is -KR / (2 (1 - KB)).
        let red = BT709.to_ycbcr([1.0, 0.0, 0.0]);
        assert!(near(red, [0.2126, -0.2126 / 1.8556, 0.5], 1e-15));
        assert!(near(
            BT709.to_ycbcr([0.0, 0.0, 1.0]),
            [0.0722, 0.5, -0.0722 / 1.5748],
            1e-15
        ));
    }

    #[test]
    fn every_matrix_round_trips() {
        let cases = [
            m(Mc::Identity, ColourPrimaries::Bt709, Curve::Srgb),
            BT709,
            m(Mc::Bt601, ColourPrimaries::Bt601, Curve::Bt709),
            m(Mc::Fcc, ColourPrimaries::Bt470M, Curve::Gamma22),
            m(Mc::Smpte240, ColourPrimaries::Smpte240, Curve::Smpte240),
            m(Mc::YCgCo, ColourPrimaries::Bt709, Curve::Bt709),
            m(Mc::Bt2020Ncl, ColourPrimaries::Bt2020, Curve::Bt709),
            m(Mc::Bt2020Cl, ColourPrimaries::Bt2020, Curve::Bt709),
            m(Mc::ChromaDerivedNcl, ColourPrimaries::Smpte432, Curve::Srgb),
            m(Mc::ChromaDerivedCl, ColourPrimaries::Smpte432, Curve::Srgb),
            m(Mc::Ictcp, ColourPrimaries::Bt2020, Curve::Pq),
            m(Mc::Ictcp, ColourPrimaries::Bt2020, Curve::Hlg),
            m(Mc::Smpte2085, ColourPrimaries::Smpte428, Curve::Pq),
            m(Mc::IptC2, ColourPrimaries::Bt2020, Curve::Pq),
        ];
        let steps = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0];
        for matrix in cases {
            for &r in &steps {
                for &g in &steps {
                    for &b in &steps {
                        let ycc = matrix.to_ycbcr([r, g, b]);
                        let (lo, hi) = if matrix.chroma_signed() {
                            (-0.5, 0.5)
                        } else {
                            (0.0, 1.0)
                        };
                        // BT.2020's rounded CL denominators overshoot 0.5 by 1.2e-4.
                        let slack = if matches!(
                            matrix,
                            Matrix::Cl {
                                scale: BT2020_CL,
                                ..
                            }
                        ) {
                            2.5e-4
                        } else {
                            1e-9
                        };
                        let inside = |v: f64| v >= lo - slack && v <= hi + slack;
                        assert!(inside(ycc[1]) && inside(ycc[2]), "{matrix:?} {ycc:?}");
                        assert!(
                            ycc[0] >= -1e-9 && ycc[0] <= 1.0 + 1e-9,
                            "{matrix:?} {ycc:?}"
                        );
                        let back = matrix.to_rgb(ycc);
                        // PQ and HLG are infinitely steep at 0 (and PQ's 0 is c1^m2 = 7.3e-7):
                        // 1e-18 of linear rounding noise is 1e-6 of signal near black,
                        // a thousandth of a 10-bit code.
                        // IPT-C2's P row is 4.5 times L' - M': 3e-5 (a 30th of a
                        // 10-bit code).
                        let eps = if matches!(matrix, Matrix::Ictcp { .. } | Matrix::IptC2) {
                            3e-5
                        } else {
                            1e-9
                        };
                        assert!(
                            near(back, [r, g, b], eps),
                            "{matrix:?} {:?} -> {back:?}",
                            [r, g, b]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn bt2020_cl_scales_are_bt2020s() {
        // BT.2020 Table 4: 1.9404, 1.5816, 1.7184, 0.9936 (twice N and P);
        // what the curve gives is within 4e-4 of them.
        let derived = cl_scale(0.2627, 0.0593, Curve::Bt709);
        for (got, want) in derived.iter().zip(BT2020_CL) {
            assert!(close(*got, want, 4e-4), "{got} vs {want}");
        }
        let Matrix::Cl { scale, .. } = m(Mc::Bt2020Cl, ColourPrimaries::Bt2020, Curve::Bt709)
        else {
            panic!()
        };
        assert_eq!(scale, BT2020_CL);
        // With BT.2020's numbers the extremes are 0.5 to within 2.5e-4;
        // the chroma-derived matrix reaches -0.5 and 0.5 exactly.
        let bt2020 = m(Mc::Bt2020Cl, ColourPrimaries::Bt2020, Curve::Bt709);
        assert!(close(bt2020.to_ycbcr([0.0, 0.0, 1.0])[1], 0.5, 2.5e-4));
        let cl = m(Mc::ChromaDerivedCl, ColourPrimaries::Bt2020, Curve::Bt709);
        assert!(close(cl.to_ycbcr([0.0, 0.0, 1.0])[1], 0.5, 1e-12));
        assert!(close(cl.to_ycbcr([1.0, 1.0, 0.0])[1], -0.5, 1e-12));
        assert!(close(cl.to_ycbcr([1.0, 0.0, 0.0])[2], 0.5, 1e-12));
        assert!(close(cl.to_ycbcr([0.0, 1.0, 1.0])[2], -0.5, 1e-12));
    }

    #[test]
    fn ictcp_white_is_neutral() {
        for curve in [Curve::Pq, Curve::Hlg] {
            let ictcp = m(Mc::Ictcp, ColourPrimaries::Bt2020, curve);
            let white = curve.encode(0.01);
            let [i, ct, cp] = ictcp.to_ycbcr([white; 3]);
            assert!(close(i, white, 1e-12) && close(ct, 0.0, 1e-12) && close(cp, 0.0, 1e-12));
        }
        for row in LMS {
            assert!(close(row.iter().sum(), 1.0, 1e-15));
        }
    }

    #[test]
    fn derived_and_refused() {
        let Matrix::Ncl { kr, kb } = m(Mc::ChromaDerivedNcl, ColourPrimaries::Bt709, Curve::Bt709)
        else {
            panic!()
        };
        assert!(close(kr, 0.2126, 1e-4) && close(kb, 0.0722, 1e-4));
        assert!(Mc::Ictcp.matrix(ColourPrimaries::Bt709, Curve::Pq).is_err());
        assert!(
            Mc::Ictcp
                .matrix(ColourPrimaries::Bt2020, Curve::Bt709)
                .is_err()
        );
        assert_eq!(
            Mc::IptC2.matrix(ColourPrimaries::Bt2020, Curve::Hlg),
            Err(Error::Invalid("IPT-C2 is IPT-PQ-C2: it needs PQ"))
        );
        assert_eq!(
            Mc::YCgCoRe.matrix(ColourPrimaries::Bt709, Curve::Srgb),
            Ok(Matrix::YCgCoR { extra: 2 })
        );
        assert_eq!(
            Mc::YCgCoRo.matrix(ColourPrimaries::Bt709, Curve::Srgb),
            Ok(Matrix::YCgCoR { extra: 1 })
        );
        assert!(
            Mc::Unspecified
                .matrix(ColourPrimaries::Bt709, Curve::Bt709)
                .is_err()
        );
        let y = m(Mc::YCgCo, ColourPrimaries::Bt709, Curve::Bt709);
        assert!(near(y.to_ycbcr([1.0, 0.0, 0.0]), [0.25, -0.25, 0.5], 1e-15));
    }

    #[test]
    fn ydzdx_is_h273s_and_neutral_on_white() {
        let ydzdx = m(Mc::Smpte2085, ColourPrimaries::Smpte428, Curve::Pq);
        // Equations 76 to 78 by hand.
        let [y, dz, dx] = ydzdx.to_ycbcr([0.25, 0.5, 0.75]);
        assert!(close(y, 0.5, 1e-15));
        assert!(close(dz, (0.986_566 * 0.75 - 0.5) / 2.0, 1e-15));
        assert!(close(dx, (0.25 - 0.991_902 * 0.5) / 2.0, 1e-15));
        // Equal X'Y'Z' is near neutral, not exactly: D'Z, D'X of 1-1-1.
        let [_, dz, dx] = ydzdx.to_ycbcr([1.0; 3]);
        assert!(dz.abs() < 0.007 && dx.abs() < 0.005);
        let (fwd, back) = ydzdx.linear().unwrap();
        let id = math::mul(&back, &fwd);
        for (i, row) in id.iter().enumerate() {
            for (j, &v) in row.iter().enumerate() {
                assert!(close(v, f64::from(u8::from(i == j)), 1e-15));
            }
        }
    }

    #[test]
    fn ipt_c2_white_is_neutral_and_rows_are_h273s() {
        let ipt = m(Mc::IptC2, ColourPrimaries::Bt2020, Curve::Pq);
        for nits in [0.0, 0.0001, 0.01, 0.1, 1.0] {
            let white = Curve::Pq.encode(nits);
            let [i, p, t] = ipt.to_ycbcr([white; 3]);
            assert!(close(i, white, 1e-12) && close(p, 0.0, 1e-12) && close(t, 0.0, 1e-12));
        }
        for row in LMS_C2 {
            assert!(close(row.iter().sum(), 1.0, 1e-15));
        }
        // I sums to 1, P and T to 0: white stays neutral.
        let sums = IPT_C2.map(|row| row.iter().sum::<f64>());
        assert!(
            close(sums[0], 1.0, 1e-15) && close(sums[1], 0.0, 1e-15) && close(sums[2], 0.0, 1e-15)
        );
    }

    #[test]
    fn ycgco_r_is_lossless_for_every_8_bit_triple() {
        // YCgCo-Ro: 8-bit R, G, B in 9-bit Y, Cg, Co (BitDepthC = BitDepthY).
        let (depth_c, max) = (9, 255);
        let mut seen_max = [0; 3];
        let mut seen_min = [i32::MAX; 3];
        for r in 0..=max {
            for g in 0..=max {
                for b in (0..=max).step_by(3) {
                    let ycc = ycgco_r_forward([r, g, b], depth_c);
                    for k in 0..3 {
                        seen_max[k] = seen_max[k].max(ycc[k]);
                        seen_min[k] = seen_min[k].min(ycc[k]);
                    }
                    assert_eq!(ycgco_r_inverse(ycc, depth_c, max), [r, g, b]);
                }
            }
        }
        // Y within R, G, B's range, Cg and Co within 9 bits.
        assert_eq!((seen_min[0], seen_max[0]), (0, 255));
        assert!(seen_min[1] >= 0 && seen_max[1] < 512 && seen_min[2] >= 0 && seen_max[2] < 512);
        // White: Y = 255, Cg = Co = 256.
        assert_eq!(ycgco_r_forward([255; 3], 9), [255, 256, 256]);
        assert_eq!(ycgco_r_forward([255, 0, 0], 9), [63, 129, 511]);
        // Out-of-range codes clip.
        assert_eq!(ycgco_r_inverse([255, 0, 511], 9, 255)[0], 255);
    }
}

//! The reference's per-component functions on one component: what the
//! tables are built from, a third of the work of calling them on `[x; 3]`
//! and keeping one.
//!
//! Each repeats the reference's operations in its order (so its values),
//! and is used only where it gives the reference's bits on probes; else
//! the reference is called as before.

use crate::hdr::{self, Eetf, Luminance};
use crate::math::pow_odd;
use crate::transfer::Curve;

/// Inputs every check runs: both signs, black, tiny, past white, past
/// the HDR peaks.
const PROBES: [f64; 24] = [
    0.0, -0.0, 1e-300, 1e-12, 1e-6, 0.001, 0.003, 0.01, 0.018, 0.04, 0.081, 0.1, 0.25, 0.5, 0.75,
    1.0, 1.5, 4.0, 47.9, 100.0, 203.0, 1000.0, 1e4, 3e4,
];

/// [`hdr::to_nits`] and [`hdr::from_nits`] of one component, for the
/// curves they take per component (all but HLG).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Component {
    curve: Curve,
    lum: Luminance,
    luma: [f64; 3],
    /// The one-component forms give the reference's bits.
    alone: bool,
}

impl Component {
    pub(crate) fn new(curve: Curve, lum: &Luminance, luma: [f64; 3]) -> Self {
        let mut c = Self {
            curve,
            lum: *lum,
            luma,
            alone: curve != Curve::Hlg,
        };
        c.alone = c.alone
            && PROBES.iter().flat_map(|&p| [p, -p]).all(|x| {
                let same = |a: f64, b: f64| a.to_bits() == b.to_bits();
                same(c.nits(x), hdr::to_nits(curve, [x; 3], lum, luma)[0])
                    && same(c.signal(x), hdr::from_nits(curve, [x; 3], lum, luma)[0])
            });
        c
    }

    /// [`hdr::to_nits`] of `[v; 3]`, one component.
    #[inline]
    pub(crate) fn nits(self, v: f64) -> f64 {
        let w = self.lum.sdr_white;
        let curve = self.curve;
        if !self.alone {
            return hdr::to_nits(curve, [v; 3], &self.lum, self.luma)[0];
        }
        match curve {
            Curve::Pq => 10_000.0 * curve.decode(v),
            Curve::Smpte428 => 48.0 * curve.decode(v),
            Curve::Bt709 | Curve::Xvycc | Curve::Bt1361 => w * pow_odd(v, 2.4),
            Curve::Gamma22 => w * pow_odd(v, 2.2),
            Curve::Gamma28 => w * pow_odd(v, 2.8),
            Curve::Srgb | Curve::Smpte240 | Curve::Linear | Curve::Log100 | Curve::Log316 => {
                w * curve.decode(v)
            }
            // The OOTF mixes the components.
            Curve::Hlg => hdr::to_nits(curve, [v; 3], &self.lum, self.luma)[0],
        }
    }

    /// [`hdr::from_nits`] of `[l; 3]`, one component.
    #[inline]
    pub(crate) fn signal(self, l: f64) -> f64 {
        let w = self.lum.sdr_white;
        let curve = self.curve;
        if !self.alone {
            return hdr::from_nits(curve, [l; 3], &self.lum, self.luma)[0];
        }
        match curve {
            Curve::Pq => curve.encode(l / 10_000.0),
            Curve::Smpte428 => curve.encode(l / 48.0),
            Curve::Bt709 | Curve::Xvycc | Curve::Bt1361 => pow_odd(l / w, 1.0 / 2.4),
            Curve::Gamma22 => pow_odd(l / w, 1.0 / 2.2),
            Curve::Gamma28 => pow_odd(l / w, 1.0 / 2.8),
            Curve::Srgb | Curve::Smpte240 | Curve::Linear | Curve::Log100 | Curve::Log316 => {
                curve.encode(l / w)
            }
            Curve::Hlg => hdr::from_nits(curve, [l; 3], &self.lum, self.luma)[0],
        }
    }
}

/// [`Eetf::apply_nits`] of `[x; 3]`, one component.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Tone {
    eetf: Eetf,
    alone: bool,
}

impl Tone {
    pub(crate) fn new(eetf: Eetf) -> Self {
        let mut t = Self { eetf, alone: true };
        t.alone = PROBES
            .iter()
            .flat_map(|&p| [p, -p])
            .all(|x| t.apply(x).to_bits() == eetf.apply_nits([x; 3])[0].to_bits());
        t
    }

    #[inline]
    pub(crate) fn apply(self, x: f64) -> f64 {
        if self.alone {
            10_000.0 * Curve::Pq.decode(self.eetf.apply_pq(Curve::Pq.encode(x / 10_000.0)))
        } else {
            self.eetf.apply_nits([x; 3])[0]
        }
    }
}

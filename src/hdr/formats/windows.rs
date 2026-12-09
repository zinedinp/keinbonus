//! HDR10+ processing windows 1 and 2 per pixel (SMPTE ST 2094-40 6, 9.2,
//! Annex B.6): the elliptical pixel selector's transition weight, and the
//! two overlap methods that combine the windows' renderings with window
//! 0's.
//!
//! The geometry follows the normative text: pixel coordinates as ST
//! 2094-1 4.15 has them (`x` to the right, `y` down, `(0, 0)` the top-left
//! pixel, a pixel at its centre), the major axes along `RotationAngle`,
//! clockwise from the positive `x` axis (6.1, 6.3, Figure 1). Equation
//! (B.13) as printed rotates the pixel clockwise by `θ` too, which would
//! put the major axis at `-θ` (the ellipse mirrored, for angles other than
//! 0, 90 and 180); here the pixel turns back by `θ`, the rotation that
//! makes the ellipse axis-aligned as B.6.3 says it does.
//!
//! Why 6.3 and not (B.13):
//!
//! - Annex B is informative, and ST 2094-40:2020 ranks normative prose
//!   first, then tables, then formal languages, then figures (its
//!   Conformance Notation); 6.1, 6.3 and Figure 1 agree, and so do
//!   CTA-861-H S.3 (`rotation_angle[ w ]`: "the clockwise rotation angle
//!   ... with respect to the positive direction of the x-axis") and ATSC
//!   A/341, which takes its semantics from CTA-861-H S.3.
//! - (B.13) is unchanged from ST 2094-40:2016 (its equation (21)), and
//!   there is no later edition or erratum: pub.smpte.org lists the 2016
//!   and 2020 publications only, the latter marked stabilized.
//! - No player's behaviour can settle it: windows 1 and 2 are absent from
//!   everything deployed. ST 2094-40 9.4 forbids them in application
//!   version 1 (9.3 advises against them in version 0), CTA-861-H S.4
//!   Table 171 sets `num_windows` to 1 with the ellipse "not used" for
//!   HDMI's type 4 metadata versions 1 and 2, and A/341 6.3.2.2.2 makes
//!   S.4 binding for broadcast.
//!
//! A stream made after (B.13) as printed is read the same way with
//! `RotationAngle` `180 - θ` (the mirror image about the `x` axis).

use super::{BezierCurve, Ellipse, Hdr10Plus, Overlap, Window};
use crate::math;

impl Ellipse {
    /// `D(x, y)` (ST 2094-40 (B.13), (B.14)): the pixel at `(x, y)` turned
    /// back by `RotationAngle` about the centre, then `sqrt(X² / a2² + Y² /
    /// b2²)` from it: 1 on the external ellipse, `a1 / a2` on the internal
    /// one (the two are similar, `b1 = b2 · a1 / a2`). Infinite with an
    /// external axis of 0 (ST 2094-40 6.5, 6.6 allow 1..=65 535).
    ///
    /// The turn is 6.3's, not (B.13)'s as printed (which is this at
    /// `180 - RotationAngle`): the normative text and CTA-861-H S.3 have
    /// the major axis clockwise from `x`, Annex B is informative, and no
    /// deployed profile codes windows 1 and 2 (ST 2094-40 9.4, CTA-861-H
    /// S.4, ATSC A/341 6.3.2.2.2) for a player's behaviour to say
    /// otherwise.
    #[must_use]
    pub fn distance(&self, x: f64, y: f64) -> f64 {
        let (a2, b2) = (
            f64::from(self.semimajor_axis_external),
            f64::from(self.semiminor_axis_external),
        );
        if a2 == 0.0 || b2 == 0.0 {
            return f64::INFINITY;
        }
        let theta = f64::from(self.rotation_angle).to_radians();
        let (sin, cos) = (libm::sin(theta), libm::cos(theta));
        let (dx, dy) = (x - f64::from(self.center.0), y - f64::from(self.center.1));
        let along = cos * dx + sin * dy;
        let across = cos * dy - sin * dx;
        math::sqrt((along / a2) * (along / a2) + (across / b2) * (across / b2))
    }

    /// The transition weight `w(x, y)` of ST 2094-40 (B.15): 1 inside the
    /// internal ellipse (`D < a1 / a2`), 0 on and outside the external one
    /// (`D >= 1`), `0.5 + 0.5 cos((a2 D - a1) π / (a2 - a1))` between.
    ///
    /// 6.1 sets only the ends and asks for a fall from 1 to 0 by the
    /// distance between the ellipses; B.6.3 allows any monotonically
    /// falling curve with continuous derivatives there, and (B.15) is its
    /// example. An internal axis longer than the external one (against
    /// 6.5) leaves no transition: 1 within the external ellipse.
    #[must_use]
    pub fn weight(&self, x: f64, y: f64) -> f64 {
        let d = self.distance(x, y);
        let (a1, a2) = (
            f64::from(self.semimajor_axis_internal),
            f64::from(self.semimajor_axis_external),
        );
        if d.is_nan() || d >= 1.0 {
            0.0
        } else if a2 * d < a1 {
            1.0
        } else {
            0.5 + 0.5 * libm::cos((a2 * d - a1) * core::f64::consts::PI / (a2 - a1))
        }
    }
}

impl Window {
    /// Whether `(x, y)` is in the window's rectangle, corners included
    /// (ST 2094-1 4.23, 9.2, 9.3).
    #[must_use]
    pub fn contains(&self, x: f64, y: f64) -> bool {
        let (x0, y0) = (
            f64::from(self.upper_left_corner.0),
            f64::from(self.upper_left_corner.1),
        );
        let (x1, y1) = (
            f64::from(self.lower_right_corner.0),
            f64::from(self.lower_right_corner.1),
        );
        (x0..=x1).contains(&x) && (y0..=y1).contains(&y)
    }

    /// How much of this window's rendering the pixel at `(x, y)` takes:
    /// the ellipse's [`weight`](Ellipse::weight) inside the rectangle, 0
    /// outside it (the selected pixels are those in both, ST 2094-40 6.1,
    /// B.6.1).
    #[must_use]
    pub fn weight(&self, x: f64, y: f64) -> f64 {
        if self.contains(x, y) {
            self.ellipse.weight(x, y)
        } else {
            0.0
        }
    }
}

impl Overlap {
    /// One pixel's output from window 0's rendering `base` (`ψ0`) and the
    /// `(weight, rendering)` of windows 1, 2, ... in window order
    /// (ST 2094-40 6.7, B.6.4, informative):
    ///
    /// - [`WeightedAverage`](Self::WeightedAverage), (B.16): `ψ0` if the
    ///   weights add up to 0, else `Σ [w_j ψ_j + (1 - w_j) ψ0] · w_j / Σ w`.
    /// - [`Layering`](Self::Layering), (B.17): `w_j ψ_j + (1 - w_j) ψ0`
    ///   for the first window with `w_j != 0`, `ψ0` if there is none.
    ///
    /// The two agree where at most one weight is above 0.
    #[must_use]
    pub fn combine(self, base: [f64; 3], windows: &[(f64, [f64; 3])]) -> [f64; 3] {
        let blend =
            |w: f64, psi: [f64; 3]| core::array::from_fn(|c| w * psi[c] + (1.0 - w) * base[c]);
        match self {
            Self::Layering => windows
                .iter()
                .find(|&&(w, _)| w != 0.0)
                .map_or(base, |&(w, psi)| blend(w, psi)),
            Self::WeightedAverage => {
                let total: f64 = windows.iter().map(|&(w, _)| w).sum();
                if total == 0.0 {
                    return base;
                }
                windows.iter().fold([0.0; 3], |sum, &(w, psi)| {
                    let mixed: [f64; 3] = blend(w, psi);
                    core::array::from_fn(|c| sum[c] + mixed[c] * w / total)
                })
            }
        }
    }
}

/// The most windows after window 0 a picture has (ST 2094-40 9.2).
const MAX_WINDOWS: usize = 2;

impl Hdr10Plus {
    /// The overlap method: window 1's `overlap_process_option` (6.7.1 has
    /// overlapping selectors share one value; the methods differ only
    /// where selectors overlap), the default without windows.
    #[must_use]
    pub fn overlap(&self) -> Overlap {
        self.windows
            .first()
            .map_or_else(Overlap::default, |w| w.ellipse.overlap)
    }

    /// The weights of windows 1 and 2 at `(x, y)` ([`Window::weight`]), 0
    /// for a window that isn't there. Windows past the second are not
    /// used (the payload codes two).
    #[must_use]
    pub fn weights(&self, x: f64, y: f64) -> [f64; 2] {
        core::array::from_fn(|j| self.windows.get(j).map_or(0.0, |w| w.weight(x, y)))
    }

    /// The pixel at `(x, y)` with every window applied (ST 2094-40 B.6.4):
    /// `render(None)` is window 0's rendering of the pixel, `render(Some
    /// (window))` window 1's or 2's, combined by [`overlap`](Self::overlap)
    /// ([`Overlap::combine`]). `render` runs for window 0 and for each
    /// window whose weight here isn't 0; with
    /// [`render`](Self::render) it is Annex B's
    /// ([`tone_map_at`](Self::tone_map_at)), any other rendering works
    /// the same (A/341's [`GuidedCurve`](super::GuidedCurve), for one).
    pub fn map_pixel(
        &self,
        x: f64,
        y: f64,
        mut render: impl FnMut(Option<&Window>) -> [f64; 3],
    ) -> [f64; 3] {
        let base = render(None);
        let mut windows = [(0.0, base); MAX_WINDOWS];
        for (slot, window) in windows.iter_mut().zip(&self.windows) {
            let w = window.weight(x, y);
            if w != 0.0 {
                *slot = (w, render(Some(window)));
            }
        }
        let n = self.windows.len().min(MAX_WINDOWS);
        self.overlap().combine(base, &windows[..n])
    }

    /// One window's rendering of linearized RGB `rgb` (ST 2094-40 4.6:
    /// 0..1, 1 = 10 000 cd/m², what the PQ EOTF gives over 10 000) by
    /// Annex B (informative), `ψ_scsm` of (B.16), with `window`'s
    /// statistics, curve and saturation weight (`None`: window 0's):
    ///
    /// - (B.3): `min(1, rgb / MRP)` with a mastering-display actual-peak
    ///   table (`MRP` at the window's `fraction_bright_pixels` and
    ///   `average_maxrgb`, as printed: a share of the mastering display's
    ///   peak dividing a share of 10 000 cd/m²), else `min(1, rgb /
    ///   S_norm)`, `S_norm` the largest `maxscl`, or the last percentile
    ///   where `maxscl` is all 0.
    /// - (B.4): `min(1, r(s) · rgb)`, `s` the largest component, `r(s) =
    ///   F_N(s) / s` ([`BezierCurve::tone_curve`]), `r(0) = 0`.
    /// - (B.5): [`map_saturation`](Self::map_saturation) by the window's
    ///   [`saturation_gain`](Window::saturation_gain) where there is one
    ///   (a weight, and `mastering_max_luminance`, ST 2086's peak in
    ///   cd/m², above 0); else the tone-mapped value as it is.
    ///
    /// The result is normalized as the curve's output: 1 is the targeted
    /// display's peak ([`Window::target_peak`]). `None` without a tone
    /// curve (B.4.2 needs one) or with a normalization of 0.
    /// (B.16) names the rendering "Equation (12)", which ST 2094-40:2020
    /// doesn't have; (B.10)'s output is what it describes.
    #[must_use]
    pub fn render(
        &self,
        window: Option<&Window>,
        rgb: [f64; 3],
        mastering_max_luminance: f64,
    ) -> Option<[f64; 3]> {
        let (curve, maxscl, average, percentiles, fbp) = match window {
            None => (
                self.tone_mapping.as_ref(),
                self.maxscl,
                self.average_maxrgb,
                &self.distribution_maxrgb,
                self.fraction_bright_pixels,
            ),
            Some(w) => (
                w.tone_mapping.as_ref(),
                w.maxscl,
                w.average_maxrgb,
                &w.distribution_maxrgb,
                w.fraction_bright_pixels,
            ),
        };
        let curve: &BezierCurve = curve?;
        let scale = if let Some(table) = &self.mastering_display_actual_peak_luminance {
            table.at(f64::from(fbp) / 1000.0, f64::from(average) / 100_000.0)
        } else {
            let peak = maxscl.iter().copied().max().unwrap_or(0);
            let peak = if peak == 0 {
                percentiles.last().map_or(0, |&(_, v)| v)
            } else {
                peak
            };
            f64::from(peak) / 100_000.0
        };
        if scale.is_nan() || scale <= 0.0 {
            return None;
        }
        let normalized = rgb.map(|v| (v / scale).min(1.0));
        let s = normalized[0].max(normalized[1]).max(normalized[2]);
        let r = if s > 0.0 {
            curve.tone_curve(s) / s
        } else {
            0.0
        };
        let tone_mapped = normalized.map(|v| (r * v).min(1.0));
        let gain = match window {
            None => self.saturation_gain(s, mastering_max_luminance),
            Some(w) => w.saturation_gain(self, s, mastering_max_luminance),
        };
        Some(gain.map_or(tone_mapped, |g| Self::map_saturation(tone_mapped, g)))
    }

    /// [`map_pixel`](Self::map_pixel) with [`render`](Self::render): the
    /// pixel at `(x, y)`, linearized RGB `rgb`, through Annex B with every
    /// window. `None` where a window it needs has no tone curve.
    #[must_use]
    pub fn tone_map_at(
        &self,
        x: f64,
        y: f64,
        rgb: [f64; 3],
        mastering_max_luminance: f64,
    ) -> Option<[f64; 3]> {
        let mut missing = false;
        let out = self.map_pixel(x, y, |window| {
            self.render(window, rgb, mastering_max_luminance)
                .unwrap_or_else(|| {
                    missing = true;
                    [0.0; 3]
                })
        });
        (!missing).then_some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::super::ActualPeak;
    use super::*;
    use crate::math::close;
    use alloc::vec;
    use alloc::vec::Vec;

    /// Centre (100, 50), `a1` 10, `a2` 20, `b2` 10 (so `b1` 5).
    fn ellipse(rotation_angle: u8) -> Ellipse {
        Ellipse {
            center: (100, 50),
            rotation_angle,
            semimajor_axis_internal: 10,
            semimajor_axis_external: 20,
            semiminor_axis_external: 10,
            overlap: Overlap::WeightedAverage,
        }
    }

    #[test]
    fn the_weight_is_one_inside_zero_outside_and_a_cosine_between() {
        let e = ellipse(0);
        // On the major axis: D = |dx| / 20.
        for (x, d, w) in [
            (100.0, 0.0, 1.0),
            (105.0, 0.25, 1.0),
            // The internal ellipse, D = a1 / a2: cos 0.
            (110.0, 0.5, 1.0),
            // D = 0.75: (20 · 0.75 - 10) π / 10 = π / 2, cos 0.
            (115.0, 0.75, 0.5),
            (85.0, 0.75, 0.5),
            // D = 0.6: 0.5 + 0.5 cos(π / 5).
            (
                112.0,
                0.6,
                0.5 + 0.5 * libm::cos(core::f64::consts::PI / 5.0),
            ),
            (120.0, 1.0, 0.0),
            (130.0, 1.5, 0.0),
        ] {
            assert!(close(e.distance(x, 50.0), d, 1e-12), "D at {x}");
            assert!(close(e.weight(x, 50.0), w, 1e-12), "w at {x}");
        }
        // On the minor axis: D = |dy| / 10.
        assert!(close(e.weight(100.0, 55.0), 1.0, 1e-12));
        assert!(close(e.weight(100.0, 42.5), 0.5, 1e-12));
        assert_eq!(e.weight(100.0, 60.0), 0.0);
        // Off the axes: (dx / 20)² + (dy / 10)² = 0.36 + 0.64.
        assert!(close(e.distance(112.0, 58.0), 1.0, 1e-12));
        assert_eq!(e.weight(f64::NAN, 50.0), 0.0);
    }

    #[test]
    fn a_rotated_ellipse_turns_clockwise_on_the_picture() {
        // 90°: the major axis runs down the picture.
        let e = ellipse(90);
        assert!(close(e.weight(100.0, 65.0), 0.5, 1e-12));
        assert!(close(e.weight(100.0, 35.0), 0.5, 1e-12));
        assert_eq!(e.weight(115.0, 50.0), 0.0, "D = 1.5 across");
        // 45°, clockwise with y down: the major axis towards (1, 1), down
        // and right. 15 pixels along it: D = 0.75; 15 pixels along the
        // mirror axis (1, -1): D = 15 / 10 = 1.5 (B.13 as printed would
        // swap the two).
        let e = ellipse(45);
        let k = 15.0 / core::f64::consts::SQRT_2;
        assert!(close(e.distance(100.0 + k, 50.0 + k), 0.75, 1e-12));
        assert!(close(e.weight(100.0 + k, 50.0 + k), 0.5, 1e-12));
        assert!(close(e.weight(100.0 - k, 50.0 - k), 0.5, 1e-12));
        assert!(close(e.distance(100.0 + k, 50.0 - k), 1.5, 1e-12));
        assert_eq!(e.weight(100.0 + k, 50.0 - k), 0.0);
        // 180° is 0°.
        assert!(close(ellipse(180).weight(115.0, 50.0), 0.5, 1e-12));
    }

    /// (B.13) as printed, `[X; Y] = R(θ) [x - x0; y - y0]` with `R(θ) =
    /// [cos -sin; sin cos]`, then (B.14) on `X` and `Y` (offset removed):
    /// at every angle it is 6.3's ellipse at `180 - θ`, its mirror image.
    #[test]
    fn b13_as_printed_is_the_mirror_angle() {
        let b13 = |e: &Ellipse, x: f64, y: f64| {
            let theta = f64::from(e.rotation_angle).to_radians();
            let (sin, cos) = (libm::sin(theta), libm::cos(theta));
            let (dx, dy) = (x - f64::from(e.center.0), y - f64::from(e.center.1));
            let (big_x, big_y) = (cos * dx - sin * dy, sin * dx + cos * dy);
            let (a2, b2) = (
                f64::from(e.semimajor_axis_external),
                f64::from(e.semiminor_axis_external),
            );
            libm::sqrt((big_x / a2).powi(2) + (big_y / b2).powi(2))
        };
        for angle in [0_u8, 1, 30, 45, 89, 90, 120, 179, 180] {
            let printed = ellipse(angle);
            let mirrored = ellipse(180 - angle);
            for (x, y) in [(110.0, 57.0), (93.0, 41.0), (100.0, 50.0), (126.0, 35.0)] {
                assert!(
                    close(b13(&printed, x, y), mirrored.distance(x, y), 1e-9),
                    "{angle}° at ({x}, {y})"
                );
            }
        }
        // And differs from 6.3's at 45°: 15 pixels along (1, 1).
        let k = 15.0 / core::f64::consts::SQRT_2;
        assert!(close(b13(&ellipse(45), 100.0 + k, 50.0 + k), 1.5, 1e-12));
    }

    #[test]
    fn degenerate_ellipses_select_nothing_or_have_no_transition() {
        let flat = Ellipse {
            semiminor_axis_external: 0,
            ..ellipse(0)
        };
        assert_eq!(flat.distance(100.0, 50.0), f64::INFINITY);
        assert_eq!(flat.weight(100.0, 50.0), 0.0);
        // a1 = a2: full weight up to the external ellipse.
        let sharp = Ellipse {
            semimajor_axis_internal: 20,
            ..ellipse(0)
        };
        assert_eq!(sharp.weight(119.0, 50.0), 1.0);
        assert_eq!(sharp.weight(120.0, 50.0), 0.0);
        // a1 > a2 (against 6.5): the same.
        let inverted = Ellipse {
            semimajor_axis_internal: 30,
            ..ellipse(0)
        };
        assert_eq!(inverted.weight(119.0, 50.0), 1.0);
        assert_eq!(inverted.weight(121.0, 50.0), 0.0);
    }

    fn window(ellipse: Ellipse, curve: Option<BezierCurve>) -> Window {
        Window {
            upper_left_corner: (90, 40),
            lower_right_corner: (130, 70),
            ellipse,
            maxscl: [10_000; 3],
            tone_mapping: curve,
            ..Window::default()
        }
    }

    #[test]
    fn the_rectangle_cuts_the_ellipse() {
        let w = window(ellipse(0), None);
        assert!(w.contains(90.0, 40.0) && w.contains(130.0, 70.0));
        assert!(!w.contains(89.5, 50.0) && !w.contains(100.0, 70.5));
        assert!(close(w.weight(115.0, 50.0), 0.5, 1e-12));
        // Inside the transition (D = 0.75) but left of the rectangle.
        assert!(close(w.ellipse.weight(85.0, 50.0), 0.5, 1e-12));
        assert_eq!(w.weight(85.0, 50.0), 0.0);
    }

    #[test]
    fn the_overlap_methods_combine_as_b16_and_b17() {
        let (p0, p1, p2) = ([0.2; 3], [1.0; 3], [0.9; 3]);
        let wa = Overlap::WeightedAverage;
        let layer = Overlap::Layering;
        // Both: (0.5 · 1 + 0.5 · 0.2) · (0.5 / 1.5) + 0.9 · (1 / 1.5).
        let both = [(0.5, p1), (1.0, p2)];
        assert!(close(wa.combine(p0, &both)[0], 0.8, 1e-12));
        // Layering: window 1 first, 0.5 · 1 + 0.5 · 0.2.
        assert!(close(layer.combine(p0, &both)[0], 0.6, 1e-12));
        // Window 2 alone, w = 0.25: 0.25 · 0.9 + 0.75 · 0.2 by both.
        let second = [(0.0, p1), (0.25, p2)];
        assert!(close(wa.combine(p0, &second)[1], 0.375, 1e-12));
        assert!(close(layer.combine(p0, &second)[1], 0.375, 1e-12));
        // No weight: window 0's.
        let none = [(0.0, p1), (0.0, p2)];
        assert_eq!(wa.combine(p0, &none), p0);
        assert_eq!(layer.combine(p0, &none), p0);
        assert_eq!(wa.combine(p0, &[]), p0);
        // Full weight on one: that window's.
        assert_eq!(wa.combine(p0, &[(1.0, p1)]), p1);
    }

    #[test]
    fn map_pixel_renders_only_the_windows_a_pixel_takes() {
        let second = Ellipse {
            center: (130, 50),
            ..ellipse(0)
        };
        let m = Hdr10Plus {
            windows: vec![
                window(ellipse(0), None),
                Window {
                    lower_right_corner: (200, 70),
                    ..window(second, None)
                },
            ],
            ..Hdr10Plus::default()
        };
        assert_eq!(m.overlap(), Overlap::WeightedAverage);
        let render = |calls: &mut Vec<usize>, w: Option<&Window>| {
            let k = w.map_or(0, |w| usize::from(w.ellipse.center.0 == 130) + 1);
            calls.push(k);
            [[0.2; 3], [1.0; 3], [0.9; 3]][k]
        };
        // Window 1's centre: w1 = 1, w2 = 0 (D = 1.5).
        let mut calls = Vec::new();
        let out = m.map_pixel(100.0, 50.0, |w| render(&mut calls, w));
        assert_eq!((out, calls), ([1.0; 3], vec![0, 1]));
        // Halfway, x = 115: w1 = w2 = 0.5, both averaged equally:
        // (0.5 · 1 + 0.1) / 2 + (0.5 · 0.9 + 0.1) / 2.
        let mut calls = Vec::new();
        let out = m.map_pixel(115.0, 50.0, |w| render(&mut calls, w));
        assert_eq!(m.weights(115.0, 50.0), [0.5, 0.5]);
        assert!(close(out[0], 0.575, 1e-12));
        assert_eq!(calls, vec![0, 1, 2]);
        // Layering takes window 1's half: 0.5 · 1 + 0.5 · 0.2.
        let mut layered = m.clone();
        for w in &mut layered.windows {
            w.ellipse.overlap = Overlap::Layering;
        }
        let out = layered.map_pixel(115.0, 50.0, |w| render(&mut Vec::new(), w));
        assert!(close(out[0], 0.6, 1e-12));
        // Far away: window 0 only.
        let mut calls = Vec::new();
        let out = m.map_pixel(10.0, 10.0, |w| render(&mut calls, w));
        assert_eq!((out, calls), ([0.2; 3], vec![0]));
    }

    #[test]
    fn annex_b_renders_each_window_with_its_own_curve() {
        // Window 0: the identity curve over a 1000 cd/m² scene (S_norm =
        // 0.1). Window 1: a line, Ks = 1, KF = 2048 / 4095.
        let line = BezierCurve {
            knee_point: (4095, 2048),
            bezier_curve_anchors: vec![],
        };
        let kf = 2048.0 / 4095.0;
        let m = Hdr10Plus {
            maxscl: [10_000, 5_000, 0],
            tone_mapping: Some(BezierCurve::default()),
            windows: vec![window(ellipse(0), Some(line))],
            ..Hdr10Plus::default()
        };
        let rgb = [0.05, 0.02, 0.0];
        let p0 = m.render(None, rgb, 1000.0).unwrap();
        assert!(close(p0[0], 0.5, 1e-12) && close(p0[1], 0.2, 1e-12) && p0[2] == 0.0);
        let window1 = &m.windows[0];
        let p1 = m.render(Some(window1), rgb, 1000.0).unwrap();
        assert!(close(p1[0], 0.5 * kf, 1e-12) && close(p1[1], 0.2 * kf, 1e-12));
        // Above the scene's peak: clipped to 1 before the curve.
        let hot = m.render(None, [0.3, 0.0, 0.0], 1000.0).unwrap();
        assert!(close(hot[0], 1.0, 1e-12));
        // Black stays black (r(0) = 0).
        assert_eq!(m.render(None, [0.0; 3], 1000.0), Some([0.0; 3]));
        // Inside the internal ellipse: window 1's; at D = 0.75 half each;
        // outside: window 0's.
        let inside = m.tone_map_at(100.0, 50.0, rgb, 1000.0).unwrap();
        assert!(close(inside[0], p1[0], 1e-12));
        let half = m.tone_map_at(115.0, 50.0, rgb, 1000.0).unwrap();
        assert!(close(half[0], f64::midpoint(p0[0], p1[0]), 1e-12));
        assert_eq!(m.tone_map_at(10.0, 10.0, rgb, 1000.0), Some(p0));
        // No curve in a window the pixel needs: None; elsewhere fine.
        let mut bare = m.clone();
        bare.windows[0].tone_mapping = None;
        assert_eq!(bare.tone_map_at(100.0, 50.0, rgb, 1000.0), None);
        assert_eq!(bare.tone_map_at(10.0, 10.0, rgb, 1000.0), Some(p0));
    }

    #[test]
    fn the_normalization_falls_back_to_the_percentiles_and_the_table() {
        // maxscl all 0: the last percentile, 2000 cd/m² (0.2).
        let m = Hdr10Plus {
            distribution_maxrgb: vec![(50, 1_000), (99, 20_000)],
            tone_mapping: Some(BezierCurve::default()),
            ..Hdr10Plus::default()
        };
        let out = m.render(None, [0.1, 0.05, 0.0], 0.0).unwrap();
        assert!(close(out[0], 0.5, 1e-12) && close(out[1], 0.25, 1e-12));
        // Nothing to normalize by.
        let empty = Hdr10Plus {
            tone_mapping: Some(BezierCurve::default()),
            ..Hdr10Plus::default()
        };
        assert_eq!(empty.render(None, [0.1; 3], 0.0), None);
        // A mastering table of 12/15 everywhere: (B.3) divides by 0.8.
        let table = Hdr10Plus {
            mastering_display_actual_peak_luminance: Some(
                ActualPeak::new(2, 2, vec![12; 4]).unwrap(),
            ),
            ..m
        };
        let out = table.render(None, [0.4, 0.0, 0.0], 0.0).unwrap();
        assert!(close(out[0], 0.5, 1e-12));
    }

    #[test]
    fn saturation_mapping_follows_the_window_weight() {
        // Weight 0 is gain 1 ((B.11)): the tone-mapped value unchanged;
        // with a weight and a source brighter than the target the colour
        // differences grow.
        let curve = BezierCurve {
            knee_point: (4095, 2048),
            bezier_curve_anchors: vec![],
        };
        let mut m = Hdr10Plus {
            maxscl: [10_000; 3],
            targeted_system_display_maximum_luminance: 500,
            tone_mapping: Some(curve),
            color_saturation_weight: Some(0),
            ..Hdr10Plus::default()
        };
        let rgb = [0.06, 0.03, 0.01];
        let unit_gain = m.render(None, rgb, 1000.0).unwrap();
        m.color_saturation_weight = None;
        let plain = m.render(None, rgb, 1000.0).unwrap();
        // The tone mapping alone: KF · rgb / 0.1.
        let kf = 2048.0 / 4095.0;
        for c in 0..3 {
            assert!(close(plain[c], kf * rgb[c] * 10.0, 1e-12));
            assert!(
                close(unit_gain[c], plain[c], 1e-12),
                "through Y'CbCr and back"
            );
        }
        m.color_saturation_weight = Some(8);
        let saturated = m.render(None, rgb, 1000.0).unwrap();
        assert!(saturated[0] - saturated[2] > plain[0] - plain[2] + 0.01);
        // Without ST 2086's peak there is no (B.11).
        assert_eq!(m.render(None, rgb, 0.0), Some(plain));
    }
}

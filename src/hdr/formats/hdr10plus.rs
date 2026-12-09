//! HDR10+'s ITU-T T.35 payload: SMPTE ST 2094-40's metadata in the syntax
//! of CTA-861-H Annex S, Table 167 (`user_data_registered_itu_t_t35`): the
//! header of [`t35`], `application_mode` (ST 2094-40's
//! `ApplicationVersion`), up to three processing windows, the two
//! actual-peak tables, the tone curves and the saturation weights.

use alloc::vec::Vec;

use super::{ActualPeak, BezierCurve, Ellipse, Hdr10Plus, Overlap, Window, t35};

/// The most percentiles and Bezier anchors the syntax codes (4 bits each).
const MAX_ENTRIES: usize = 15;

/// The most windows after window 0 (`num_windows` is 1..=3).
const MAX_WINDOWS: usize = 2;

impl Hdr10Plus {
    /// The T.35 payload (`user_data_registered_itu_t_t35`'s bytes from the
    /// country code on), as an HEVC SEI, an AV1 metadata OBU, HDMI and
    /// DXGI's `DXGI_HDR_METADATA_HDR10PLUS` take it. Values wider than
    /// their field are cut to it, lists to 15 entries, windows to two.
    /// One window without tables or weight takes at most 89 bytes (15
    /// percentiles, 15 anchors), 64 within application version 1's 9 and 9.
    #[must_use]
    pub fn to_t35(&self) -> Vec<u8> {
        let mut w = Bits::default();
        w.put(u32::from(t35::COUNTRY_CODE), 8);
        w.put(u32::from(t35::PROVIDER_CODE), 16);
        w.put(u32::from(t35::PROVIDER_ORIENTED_CODE), 16);
        w.put(u32::from(t35::APPLICATION_IDENTIFIER), 8);
        w.put(u32::from(self.application_version), 8);
        let windows = &self.windows[..self.windows.len().min(MAX_WINDOWS)];
        w.put(count(windows) + 1, 2);
        for window in windows {
            let e = &window.ellipse;
            for v in [
                window.upper_left_corner.0,
                window.upper_left_corner.1,
                window.lower_right_corner.0,
                window.lower_right_corner.1,
                e.center.0,
                e.center.1,
            ] {
                w.put(u32::from(v), 16);
            }
            w.put(u32::from(e.rotation_angle), 8);
            w.put(u32::from(e.semimajor_axis_internal), 16);
            w.put(u32::from(e.semimajor_axis_external), 16);
            w.put(u32::from(e.semiminor_axis_external), 16);
            w.put(u32::from(e.overlap == Overlap::Layering), 1);
        }
        w.put(self.targeted_system_display_maximum_luminance, 27);
        w.table(self.targeted_system_display_actual_peak_luminance.as_ref());
        w.statistics(
            self.maxscl,
            self.average_maxrgb,
            &self.distribution_maxrgb,
            self.fraction_bright_pixels,
        );
        for window in windows {
            w.statistics(
                window.maxscl,
                window.average_maxrgb,
                &window.distribution_maxrgb,
                window.fraction_bright_pixels,
            );
        }
        w.table(self.mastering_display_actual_peak_luminance.as_ref());
        w.curve(self.tone_mapping.as_ref(), self.color_saturation_weight);
        for window in windows {
            w.curve(window.tone_mapping.as_ref(), window.color_saturation_weight);
        }
        w.bytes
    }

    /// Parses a T.35 payload with the HDR10+ header. `None` for any other
    /// header, a payload cut short, `num_windows` 0 (window 0, the whole
    /// picture, is always there), or an actual-peak table with fewer than 2
    /// or more than 25 rows or columns (Annex S.3). The other ranges Annex
    /// S.3 and S.4 set (application mode, ellipse axes, distribution
    /// indices) are read as they are.
    #[must_use]
    pub fn from_t35(bytes: &[u8]) -> Option<Self> {
        let mut r = Read { bytes, at: 0 };
        let header = (r.get(8)?, r.get(16)?, r.get(16)?, r.get(8)?);
        let expected = (
            u32::from(t35::COUNTRY_CODE),
            u32::from(t35::PROVIDER_CODE),
            u32::from(t35::PROVIDER_ORIENTED_CODE),
            u32::from(t35::APPLICATION_IDENTIFIER),
        );
        if header != expected {
            return None;
        }
        let mut m = Self {
            application_version: r.u8(8)?,
            ..Self::default()
        };
        let num_windows = r.get(2)?;
        if num_windows == 0 {
            return None;
        }
        for _ in 1..num_windows {
            m.windows.push(Window {
                upper_left_corner: (r.u16(16)?, r.u16(16)?),
                lower_right_corner: (r.u16(16)?, r.u16(16)?),
                ellipse: Ellipse {
                    center: (r.u16(16)?, r.u16(16)?),
                    rotation_angle: r.u8(8)?,
                    semimajor_axis_internal: r.u16(16)?,
                    semimajor_axis_external: r.u16(16)?,
                    semiminor_axis_external: r.u16(16)?,
                    overlap: if r.get(1)? == 1 {
                        Overlap::Layering
                    } else {
                        Overlap::WeightedAverage
                    },
                },
                ..Window::default()
            });
        }
        m.targeted_system_display_maximum_luminance = r.get(27)?;
        m.targeted_system_display_actual_peak_luminance = r.table()?;
        (
            m.maxscl,
            m.average_maxrgb,
            m.distribution_maxrgb,
            m.fraction_bright_pixels,
        ) = r.statistics()?;
        for w in &mut m.windows {
            (
                w.maxscl,
                w.average_maxrgb,
                w.distribution_maxrgb,
                w.fraction_bright_pixels,
            ) = r.statistics()?;
        }
        m.mastering_display_actual_peak_luminance = r.table()?;
        (m.tone_mapping, m.color_saturation_weight) = r.curve()?;
        for w in &mut m.windows {
            (w.tone_mapping, w.color_saturation_weight) = r.curve()?;
        }
        Some(m)
    }
}

/// A list's length cut to 4 bits' worth.
fn count<T>(list: &[T]) -> u32 {
    u32::try_from(list.len().min(MAX_ENTRIES)).unwrap_or(0)
}

/// One window's statistics as the payload codes them.
type Statistics = ([u32; 3], u32, Vec<(u8, u32)>, u16);

/// Big-endian bits, the last byte padded with zeros (HDR Vivid's
/// payloads too).
#[derive(Default)]
pub(super) struct Bits {
    pub(super) bytes: Vec<u8>,
    /// Bits used in the last byte (8 when it is full).
    pub(super) used: u32,
}

impl Bits {
    /// The low `n` bits of `value` (at most 32).
    pub(super) fn put(&mut self, value: u32, n: u32) {
        for i in (0..n).rev() {
            if self.used.is_multiple_of(8) {
                self.bytes.push(0);
                self.used = 0;
            }
            let bit = (value >> i) & 1;
            if let Some(last) = self.bytes.last_mut() {
                *last |= u8::from(bit == 1) << (7 - self.used);
            }
            self.used += 1;
        }
    }

    /// An actual-peak flag, and the table after a 1.
    fn table(&mut self, table: Option<&ActualPeak>) {
        self.put(u32::from(table.is_some()), 1);
        if let Some(t) = table {
            self.put(u32::try_from(t.rows()).unwrap_or(0), 5);
            self.put(u32::try_from(t.cols()).unwrap_or(0), 5);
            for &v in t.values() {
                self.put(u32::from(v), 4);
            }
        }
    }

    /// `maxscl`, `average_maxrgb`, the percentiles, `fraction_bright_pixels`.
    fn statistics(&mut self, maxscl: [u32; 3], average: u32, percentiles: &[(u8, u32)], fbp: u16) {
        for v in maxscl {
            self.put(v, 17);
        }
        self.put(average, 17);
        let percentiles = &percentiles[..count(percentiles) as usize];
        self.put(count(percentiles), 4);
        for &(percentage, percentile) in percentiles {
            self.put(u32::from(percentage), 7);
            self.put(percentile, 17);
        }
        self.put(u32::from(fbp), 10);
    }

    /// `tone_mapping_flag` and the curve, `color_saturation_mapping_flag`
    /// and the weight.
    fn curve(&mut self, curve: Option<&BezierCurve>, saturation: Option<u8>) {
        self.put(u32::from(curve.is_some()), 1);
        if let Some(c) = curve {
            self.put(u32::from(c.knee_point.0), 12);
            self.put(u32::from(c.knee_point.1), 12);
            let anchors = &c.bezier_curve_anchors[..count(&c.bezier_curve_anchors) as usize];
            self.put(count(anchors), 4);
            for &a in anchors {
                self.put(u32::from(a), 10);
            }
        }
        self.put(u32::from(saturation.is_some()), 1);
        if let Some(weight) = saturation {
            self.put(u32::from(weight), 6);
        }
    }
}

pub(super) struct Read<'a> {
    pub(super) bytes: &'a [u8],
    /// The next bit.
    pub(super) at: usize,
}

impl Read<'_> {
    pub(super) fn get(&mut self, n: u32) -> Option<u32> {
        let mut v = 0;
        for _ in 0..n {
            let byte = self.bytes.get(self.at / 8)?;
            v = (v << 1) | u32::from((byte >> (7 - self.at % 8)) & 1);
            self.at += 1;
        }
        Some(v)
    }

    /// At most 8 bits.
    pub(super) fn u8(&mut self, n: u32) -> Option<u8> {
        u8::try_from(self.get(n)?).ok()
    }

    /// At most 16 bits.
    pub(super) fn u16(&mut self, n: u32) -> Option<u16> {
        u16::try_from(self.get(n)?).ok()
    }

    /// An actual-peak flag and its table: `Some(None)` for flag 0, `None`
    /// for a payload cut short or a table of a size out of range.
    #[allow(
        clippy::option_option,
        reason = "outer: the payload is valid; inner: the table is there"
    )]
    fn table(&mut self) -> Option<Option<ActualPeak>> {
        if self.get(1)? == 0 {
            return Some(None);
        }
        let (rows, cols) = (self.get(5)? as usize, self.get(5)? as usize);
        let size = 2..=25;
        if !size.contains(&rows) || !size.contains(&cols) {
            return None;
        }
        let values = (0..rows * cols)
            .map(|_| self.u8(4))
            .collect::<Option<Vec<u8>>>()?;
        ActualPeak::new(rows, cols, values).map(Some)
    }

    fn statistics(&mut self) -> Option<Statistics> {
        let maxscl = [self.get(17)?, self.get(17)?, self.get(17)?];
        let average = self.get(17)?;
        let percentiles = (0..self.get(4)?)
            .map(|_| Some((self.u8(7)?, self.get(17)?)))
            .collect::<Option<Vec<_>>>()?;
        Some((maxscl, average, percentiles, self.u16(10)?))
    }

    fn curve(&mut self) -> Option<(Option<BezierCurve>, Option<u8>)> {
        let curve = if self.get(1)? == 1 {
            let knee_point = (self.u16(12)?, self.u16(12)?);
            let bezier_curve_anchors = (0..self.get(4)?)
                .map(|_| self.u16(10))
                .collect::<Option<Vec<_>>>()?;
            Some(BezierCurve {
                knee_point,
                bezier_curve_anchors,
            })
        } else {
            None
        };
        let saturation = if self.get(1)? == 1 {
            Some(self.u8(6)?)
        } else {
            None
        };
        Some((curve, saturation))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    fn sample() -> Hdr10Plus {
        Hdr10Plus {
            application_version: 1,
            targeted_system_display_maximum_luminance: 1000,
            maxscl: [40_000, 38_000, 12_000],
            average_maxrgb: 3_000,
            distribution_maxrgb: vec![
                (1, 10),
                (5, 50),
                (10, 100),
                (25, 400),
                (50, 1_000),
                (75, 2_000),
                (90, 8_000),
                (95, 15_000),
                (99, 30_000),
            ],
            fraction_bright_pixels: 12,
            tone_mapping: Some(BezierCurve {
                knee_point: (1_024, 2_048),
                bezier_curve_anchors: (1..=15).map(|k| k * 60).collect(),
            }),
            ..Hdr10Plus::default()
        }
    }

    #[test]
    fn the_payload_starts_with_the_hdr10_plus_header_and_reads_back() {
        let m = sample();
        let bytes = m.to_t35();
        assert_eq!(bytes[..6], [0xB5, 0x00, 0x3C, 0x00, 0x01, 0x04]);
        assert_eq!(bytes[6], 1, "application_version");
        // 565 bits with 9 percentiles and 15 anchors: DXGI's 72 bytes hold it.
        assert_eq!(bytes.len(), 71);
        assert_eq!(Hdr10Plus::from_t35(&bytes), Some(m.clone()));
        let longest = |n: usize| Hdr10Plus {
            distribution_maxrgb: vec![(1, 1); n],
            tone_mapping: Some(BezierCurve {
                knee_point: (1, 1),
                bezier_curve_anchors: vec![1; n],
            }),
            ..m.clone()
        };
        assert_eq!(longest(15).to_t35().len(), 89);
        assert_eq!(longest(9).to_t35().len(), 64);
    }

    #[test]
    fn three_windows_both_tables_and_saturation_read_back() {
        let table = |rows: usize, cols: usize, seed: usize| {
            let values = (0..rows * cols)
                .map(|k| u8::try_from((k * 7 + seed) % 16).unwrap())
                .collect();
            ActualPeak::new(rows, cols, values).unwrap()
        };
        let window = |k: u16| Window {
            upper_left_corner: (10 * k, 20 * k),
            lower_right_corner: (1919 - k, 1079 - k),
            ellipse: Ellipse {
                center: (960 + k, 540 - k),
                rotation_angle: 45 * u8::try_from(k).unwrap(),
                semimajor_axis_internal: 100 * k,
                semimajor_axis_external: 300 * k,
                semiminor_axis_external: 200 * k,
                overlap: if k == 1 {
                    Overlap::Layering
                } else {
                    Overlap::WeightedAverage
                },
            },
            maxscl: [1_000 * u32::from(k), 2_000, 100_000],
            average_maxrgb: 500 + u32::from(k),
            distribution_maxrgb: vec![(50, 400), (99, 131_071)],
            fraction_bright_pixels: 1_023,
            tone_mapping: (k == 1).then(|| BezierCurve {
                knee_point: (4_095, 0),
                bezier_curve_anchors: vec![1_023, 0, 512],
            }),
            color_saturation_weight: Some(63 - u8::try_from(k).unwrap()),
        };
        let m = Hdr10Plus {
            application_version: 0,
            targeted_system_display_maximum_luminance: (1 << 27) - 1,
            targeted_system_display_actual_peak_luminance: Some(table(25, 25, 3)),
            mastering_display_actual_peak_luminance: Some(table(2, 25, 0)),
            color_saturation_weight: Some(0),
            windows: vec![window(1), window(2)],
            ..sample()
        };
        let bytes = m.to_t35();
        assert_eq!(bytes[7] >> 6, 3, "num_windows");
        assert_eq!(Hdr10Plus::from_t35(&bytes), Some(m.clone()));
        // A third extra window is cut.
        let mut more = m.clone();
        more.windows.push(window(3));
        assert_eq!(more.to_t35(), bytes);
    }

    /// One window, a 2 × 2 targeted-display table, no percentiles, a curve
    /// with one anchor and a saturation weight. The bits after the header
    /// (`B5 003C 0001 04`) and `application_version` 0, by position:
    ///
    /// | bits | field | value | code |
    /// |---|---|---|---|
    /// | 0..=1 | `num_windows` | 1 | `01` |
    /// | 2..=28 | `targeted_system_display_maximum_luminance` | 400 | 18 × `0`, `110010000` |
    /// | 29 | `targeted_system_display_actual_peak_luminance_flag` | 1 | `1` |
    /// | 30..=34 | `num_rows_...` | 2 | `00010` |
    /// | 35..=39 | `num_cols_...` | 2 | `00010` |
    /// | 40..=55 | the table, 4 bits each | 15, 12, 10, 8 | `1111 1100 1010 1000` |
    /// | 56..=72 | `maxscl[0][0]` | 1 | 16 × `0`, `1` |
    /// | 73..=89 | `maxscl[0][1]` | 2 | 15 × `0`, `10` |
    /// | 90..=106 | `maxscl[0][2]` | 3 | 15 × `0`, `11` |
    /// | 107..=123 | `average_maxrgb` | 4 | 14 × `0`, `100` |
    /// | 124..=127 | `num_distribution_maxrgb_percentiles` | 0 | `0000` |
    /// | 128..=137 | `fraction_bright_pixels` | 5 | `0000000101` |
    /// | 138 | `mastering_display_actual_peak_luminance_flag` | 0 | `0` |
    /// | 139 | `tone_mapping_flag` | 1 | `1` |
    /// | 140..=151 | `knee_point_x` | 2048 | `100000000000` |
    /// | 152..=163 | `knee_point_y` | 1024 | `010000000000` |
    /// | 164..=167 | `num_bezier_curve_anchors` | 1 | `0001` |
    /// | 168..=177 | `bezier_curve_anchors[0]` | 512 | `1000000000` |
    /// | 178 | `color_saturation_mapping_flag` | 1 | `1` |
    /// | 179..=184 | `color_saturation_weight` | 12 | `001100` |
    /// | 185..=191 | padding | | `0000000` |
    ///
    /// Eight at a time: `01000000 00000000 00001100 10000100 01000010
    /// 11111100 10101000 00000000 00000000 10000000 00000000 10000000
    /// 00000000 01100000 00000000 01000000 00000001 01011000 00000000
    /// 01000000 00000001 10000000 00100110 00000000`.
    const SMALL_PAYLOAD: [u8; 31] = [
        0xB5, 0x00, 0x3C, 0x00, 0x01, 0x04, 0x00, // header, version
        0x40, 0x00, 0x0C, 0x84, 0x42, 0xFC, 0xA8, 0x00, 0x00, 0x80, 0x00, 0x80, 0x00, 0x60, 0x00,
        0x40, 0x01, 0x58, 0x00, 0x40, 0x01, 0x80, 0x26, 0x00,
    ];

    #[test]
    fn a_small_payload_codes_bit_for_bit() {
        let m = Hdr10Plus {
            application_version: 0,
            targeted_system_display_maximum_luminance: 400,
            targeted_system_display_actual_peak_luminance: Some(
                ActualPeak::new(2, 2, vec![15, 12, 10, 8]).unwrap(),
            ),
            maxscl: [1, 2, 3],
            average_maxrgb: 4,
            fraction_bright_pixels: 5,
            tone_mapping: Some(BezierCurve {
                knee_point: (2048, 1024),
                bezier_curve_anchors: vec![512],
            }),
            color_saturation_weight: Some(12),
            ..Hdr10Plus::default()
        };
        assert_eq!(m.to_t35(), SMALL_PAYLOAD);
        assert_eq!(Hdr10Plus::from_t35(&SMALL_PAYLOAD), Some(m));
    }

    /// A second window's geometry, fields 0x0102, 0x0304, ... in syntax
    /// order: after `num_windows` (`10`) the bytes 01 02 .. 13 two bits
    /// late, then `overlap_process_option` 1 and the luminance's first
    /// zeros.
    #[test]
    fn window_geometry_codes_in_syntax_order() {
        let m = Hdr10Plus {
            windows: vec![Window {
                upper_left_corner: (0x0102, 0x0304),
                lower_right_corner: (0x0506, 0x0708),
                ellipse: Ellipse {
                    center: (0x090A, 0x0B0C),
                    rotation_angle: 0x0D,
                    semimajor_axis_internal: 0x0E0F,
                    semimajor_axis_external: 0x1011,
                    semiminor_axis_external: 0x1213,
                    overlap: Overlap::Layering,
                },
                ..Window::default()
            }],
            ..Hdr10Plus::default()
        };
        // `10` + 0x01 = 10000000|01..., then each byte is the last two bits
        // of one and the first six of the next: 01|000000 (01, 02),
        // 10|000000 (02, 03), 11|000001 (03, 04), ..., 11|1|000 (13,
        // overlap, luminance).
        let expected = [
            0x80, 0x40, 0x80, 0xC1, 0x01, 0x41, 0x81, 0xC2, 0x02, 0x42, 0x82, 0xC3, 0x03, 0x43,
            0x83, 0xC4, 0x04, 0x44, 0x84, 0xE0,
        ];
        let bytes = m.to_t35();
        assert_eq!(bytes[7..27], expected);
        assert_eq!(Hdr10Plus::from_t35(&bytes), Some(m));
    }

    #[test]
    fn bad_payloads_are_refused() {
        let good = SMALL_PAYLOAD;
        assert!(Hdr10Plus::from_t35(&good).is_some());
        // Cut anywhere: the last byte holds the weight's last bit.
        for len in 0..good.len() {
            assert_eq!(Hdr10Plus::from_t35(&good[..len]), None, "{len} bytes");
        }
        // num_windows 0 (the top two bits of byte 7).
        let mut zero = good;
        zero[7] &= 0x3F;
        assert_eq!(Hdr10Plus::from_t35(&zero), None);
        // num_rows 0, 1 and 26: bits 30..=34, the last two of byte 10 and
        // the first three of byte 11.
        for rows in [0_u8, 1, 26] {
            let mut bad = good;
            bad[10] = (bad[10] & 0xFC) | (rows >> 3);
            bad[11] = (bad[11] & 0x1F) | ((rows & 7) << 5);
            assert_eq!(Hdr10Plus::from_t35(&bad), None, "{rows} rows");
        }
        // Another provider.
        let mut other = good;
        other[2] = 0x3D;
        assert_eq!(Hdr10Plus::from_t35(&other), None);
        // Tables out of range can't be made.
        assert_eq!(ActualPeak::new(1, 2, vec![0, 0]), None);
        assert_eq!(ActualPeak::new(2, 26, vec![0; 52]), None);
        assert_eq!(ActualPeak::new(2, 2, vec![0, 0, 0, 16]), None);
        assert_eq!(ActualPeak::new(2, 2, vec![0; 3]), None);
    }

    #[test]
    fn no_curve_writes_no_tone_mapping_and_a_short_payload_is_refused() {
        let flat = Hdr10Plus {
            maxscl: [5_000; 3],
            ..Hdr10Plus::default()
        };
        let bytes = flat.to_t35();
        assert_eq!(Hdr10Plus::from_t35(&bytes), Some(flat));
        assert_eq!(Hdr10Plus::from_t35(&bytes[..bytes.len() - 2]), None);
        let mut other = bytes.clone();
        other[0] = 0xB4;
        assert_eq!(Hdr10Plus::from_t35(&other), None);
        // An identity curve is not the absence of one.
        let identity = Hdr10Plus {
            tone_mapping: Some(BezierCurve::default()),
            ..Hdr10Plus::default()
        };
        assert_ne!(identity.to_t35(), Hdr10Plus::default().to_t35());
        assert_eq!(Hdr10Plus::from_t35(&identity.to_t35()), Some(identity));
    }

    #[test]
    fn bits_pack_big_endian() {
        let mut w = Bits::default();
        w.put(0b101, 3);
        w.put(0x1FF, 9);
        assert_eq!(w.bytes, [0b1011_1111, 0b1111_0000]);
        let mut r = Read {
            bytes: &w.bytes,
            at: 0,
        };
        assert_eq!(
            (r.get(3), r.get(9), r.get(4), r.get(1)),
            (Some(0b101), Some(0x1FF), Some(0), None)
        );
    }
}

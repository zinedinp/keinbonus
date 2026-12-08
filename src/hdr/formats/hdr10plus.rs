//! HDR10+'s ITU-T T.35 payload: the header of [`t35`](super::t35), then
//! SMPTE ST 2094-40's syntax for one processing window (the whole
//! picture), without the optional actual-peak tables and colour
//! saturation mapping.

use alloc::vec::Vec;

use super::{Hdr10Plus, t35};

/// The most percentiles and Bezier anchors the syntax codes (4 bits each).
const MAX_ENTRIES: usize = 15;

impl Hdr10Plus {
    /// The T.35 payload (`user_data_registered_itu_t_t35`'s bytes from the
    /// country code on), as an HEVC SEI, an AV1 metadata OBU, HDMI and
    /// DXGI's `DXGI_HDR_METADATA_HDR10PLUS` take it. Values wider than
    /// their field are cut to it, lists to 15 entries. 71 bytes at most.
    #[must_use]
    pub fn to_t35(&self) -> Vec<u8> {
        let mut w = Bits::default();
        w.put(u32::from(t35::COUNTRY_CODE), 8);
        w.put(u32::from(t35::PROVIDER_CODE), 16);
        w.put(u32::from(t35::PROVIDER_ORIENTED_CODE), 16);
        w.put(u32::from(t35::APPLICATION_IDENTIFIER), 8);
        w.put(u32::from(self.application_version), 8);
        // num_windows: the whole picture only.
        w.put(1, 2);
        w.put(self.targeted_system_display_maximum_luminance, 27);
        // targeted_system_display_actual_peak_luminance_flag
        w.put(0, 1);
        for v in self.maxscl {
            w.put(v, 17);
        }
        w.put(self.average_maxrgb, 17);
        let percentiles =
            &self.distribution_maxrgb[..self.distribution_maxrgb.len().min(MAX_ENTRIES)];
        w.put(u32::try_from(percentiles.len()).unwrap_or(0), 4);
        for &(percentage, percentile) in percentiles {
            w.put(u32::from(percentage), 7);
            w.put(percentile, 17);
        }
        w.put(u32::from(self.fraction_bright_pixels), 10);
        // mastering_display_actual_peak_luminance_flag
        w.put(0, 1);
        let anchors =
            &self.bezier_curve_anchors[..self.bezier_curve_anchors.len().min(MAX_ENTRIES)];
        let tone_mapping = self.knee_point != (0, 0) || !anchors.is_empty();
        w.put(u32::from(tone_mapping), 1);
        if tone_mapping {
            w.put(u32::from(self.knee_point.0), 12);
            w.put(u32::from(self.knee_point.1), 12);
            w.put(u32::try_from(anchors.len()).unwrap_or(0), 4);
            for &a in anchors {
                w.put(u32::from(a), 10);
            }
        }
        // color_saturation_mapping_flag
        w.put(0, 1);
        w.bytes
    }

    /// Parses a T.35 payload as [`to_t35`](Self::to_t35) writes it: one
    /// window, the HDR10+ header. `None` for anything else (more windows,
    /// actual-peak tables, a payload cut short).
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
            application_version: u8::try_from(r.get(8)?).ok()?,
            ..Self::default()
        };
        if r.get(2)? != 1 {
            return None;
        }
        m.targeted_system_display_maximum_luminance = r.get(27)?;
        if r.get(1)? != 0 {
            return None;
        }
        for v in &mut m.maxscl {
            *v = r.get(17)?;
        }
        m.average_maxrgb = r.get(17)?;
        for _ in 0..r.get(4)? {
            let percentage = u8::try_from(r.get(7)?).ok()?;
            m.distribution_maxrgb.push((percentage, r.get(17)?));
        }
        m.fraction_bright_pixels = u16::try_from(r.get(10)?).ok()?;
        if r.get(1)? != 0 {
            return None;
        }
        if r.get(1)? == 1 {
            m.knee_point = (
                u16::try_from(r.get(12)?).ok()?,
                u16::try_from(r.get(12)?).ok()?,
            );
            for _ in 0..r.get(4)? {
                m.bezier_curve_anchors.push(u16::try_from(r.get(10)?).ok()?);
            }
        }
        (r.get(1)? == 0).then_some(m)
    }
}

/// Big-endian bits, the last byte padded with zeros.
#[derive(Default)]
struct Bits {
    bytes: Vec<u8>,
    /// Bits used in the last byte (8 when it is full).
    used: u32,
}

impl Bits {
    /// The low `n` bits of `value` (at most 32).
    fn put(&mut self, value: u32, n: u32) {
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
}

struct Read<'a> {
    bytes: &'a [u8],
    /// The next bit.
    at: usize,
}

impl Read<'_> {
    fn get(&mut self, n: u32) -> Option<u32> {
        let mut v = 0;
        for _ in 0..n {
            let byte = self.bytes.get(self.at / 8)?;
            v = (v << 1) | u32::from((byte >> (7 - self.at % 8)) & 1);
            self.at += 1;
        }
        Some(v)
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
            knee_point: (1_024, 2_048),
            bezier_curve_anchors: (1..=15).map(|k| k * 60).collect(),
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
        assert_eq!(Hdr10Plus::from_t35(&bytes), Some(m));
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

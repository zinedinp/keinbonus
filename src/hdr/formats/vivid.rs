//! HDR Vivid's dynamic metadata (T/UWA 005.1-2022 7.3, 7.4, Table 10) in
//! its two carriages: ITU-T T.35 user data in HEVC and VVC (005.1 8.2,
//! Table 17; T/UWA 005.2-1-2022 6.2, Tables 1 and 2), and the HDR picture
//! metadata extension of AVS2 and AVS3 (005.1 8.1, Table 14; 005.2-1 6.3,
//! Tables 3 and 4), which puts marker bits between the fields and a
//! stuffing bit after them: AVS has no emulation prevention, and a run of
//! 21 or more zeros could otherwise look like a start code.

use alloc::vec::Vec;

use super::hdr10plus::{Bits, Read};
use super::{HdrVivid, VividBaseCurve, VividSpline, VividToneMapping};
use crate::transfer::Curve;

/// `itu_t_t35_country_code` 0x26 (China), `terminal_provide_code` 0x0004
/// (HDR Vivid), `terminal_provide_oriented_code` 0x0005 (version 1).
const HEADER: [u8; 5] = [0x26, 0x00, 0x04, 0x00, 0x05];

/// `extension_id` `0101` (HDR picture metadata extension, 005.1 Table 13)
/// and `hdr_dynamic_metadata_type` `0101` (HDR Vivid, 005.2-1 6.3).
pub(super) const AVS_EXTENSION: u8 = 0x55;

/// The one `system_start_code` 005.1 Table 10 gives a syntax.
const SYSTEM_START_CODE: u32 = 0x01;

/// The most tone mapping parameter sets and spline intervals (1-bit
/// counts minus 1), and saturation gains (a 3-bit count).
const MAX_SETS: usize = 2;
const MAX_SPLINES: usize = 2;
const MAX_GAINS: usize = 7;

/// `targeted_system_display_maximum_luminance_pq` of a set made for SDR
/// (005.1 7.4.8).
const SDR_TARGET: u16 = 2080;

impl HdrVivid {
    /// The T.35 payload (`user_data_registered_itu_t_t35`'s bytes from
    /// the country code on): `26 0004 0005`, then `dynamic_metadata()`
    /// (005.1 Table 10), the last byte padded with zeros. Values wider than
    /// their field are cut to it, lists to their syntax's length.
    #[must_use]
    pub fn to_t35(&self) -> Vec<u8> {
        let mut w = Bits {
            bytes: HEADER.to_vec(),
            used: 8,
        };
        self.write(&mut w, false);
        w.bytes
    }

    /// Parses a T.35 payload with HDR Vivid version 1's header. `None` for
    /// any other header (versions 2 to 4 included: 005.1 gives only
    /// version 1's syntax), a `system_start_code` other than 0x01 or a
    /// payload cut short. Bytes after the metadata are not read.
    #[must_use]
    pub fn from_t35(bytes: &[u8]) -> Option<Self> {
        let rest = bytes.strip_prefix(&HEADER)?;
        Self::read(&mut Read { bytes: rest, at: 0 }, false)
    }

    /// The AVS2 or AVS3 `hdr_dynamic_metadata_extension()` after its
    /// `extension_start_code` (005.1 Table 14, 005.2-1 Tables 3 and 4):
    /// `extension_id` and `hdr_dynamic_metadata_type` (0x55), the T.35
    /// header `26 0004 0005`, the metadata with its marker bits, a
    /// stuffing 1 and zeros to the byte. No run of zeros in it is long
    /// enough to make a start code.
    #[must_use]
    pub fn to_avs(&self) -> Vec<u8> {
        let mut bytes = Vec::from([AVS_EXTENSION]);
        bytes.extend_from_slice(&HEADER);
        let mut w = Bits { bytes, used: 8 };
        self.write(&mut w, true);
        w.put(1, 1);
        w.bytes
    }

    /// Parses an AVS2 or AVS3 HDR picture metadata extension from
    /// `extension_id` on (the bytes after `extension_start_code`, up to the
    /// next start code). `None` for another extension or version (as
    /// [`from_t35`](Self::from_t35)), a payload cut short, or a marker or
    /// stuffing bit of 0.
    #[must_use]
    pub fn from_avs(extension: &[u8]) -> Option<Self> {
        let rest = extension
            .strip_prefix(&[AVS_EXTENSION])?
            .strip_prefix(&HEADER)?;
        let mut r = Read { bytes: rest, at: 0 };
        let m = Self::read(&mut r, true)?;
        // stuffing_bit '1', then '0' up to the byte.
        marker(&mut r, true)?;
        while !r.at.is_multiple_of(8) {
            if r.get(1)? != 0 {
                return None;
            }
        }
        Some(m)
    }

    /// `dynamic_metadata()`; `avs` adds 005.2-1 Table 4's marker bits.
    fn write(&self, w: &mut Bits, avs: bool) {
        w.put(SYSTEM_START_CODE, 8);
        for v in [
            self.minimum_maxrgb,
            self.average_maxrgb,
            self.variance_maxrgb,
            self.maximum_maxrgb,
        ] {
            w.put(u32::from(v), 12);
            w.marker(avs);
        }
        let sets = &self.tone_mapping[..self.tone_mapping.len().min(MAX_SETS)];
        w.put(u32::from(!sets.is_empty()), 1);
        if !sets.is_empty() {
            w.put(count(sets) - 1, 1);
        }
        for set in sets {
            w.put(u32::from(set.targeted_system_display_maximum_luminance), 12);
            w.put(u32::from(set.base_curve.is_some()), 1);
            w.marker(avs);
            if let Some(b) = &set.base_curve {
                w.put(u32::from(b.m_p), 14);
                w.put(u32::from(b.m_m), 6);
                w.marker(avs);
                w.put(u32::from(b.m_a), 10);
                w.put(u32::from(b.m_b), 10);
                w.marker(avs);
                w.put(u32::from(b.m_n), 6);
                w.put(u32::from(b.k1), 2);
                w.put(u32::from(b.k2), 2);
                w.put(u32::from(b.k3), 4);
                w.put(u32::from(b.delta_mode), 3);
                w.marker(avs);
                w.put(u32::from(b.delta), 7);
            }
            let splines = &set.splines[..set.splines.len().min(MAX_SPLINES)];
            w.put(u32::from(!splines.is_empty()), 1);
            if !splines.is_empty() {
                w.put(count(splines) - 1, 1);
            }
            for s in splines {
                w.put(u32::from(s.mode), 2);
                if s.has_mb() {
                    w.put(u32::from(s.mb), 8);
                }
                w.marker(avs);
                w.put(u32::from(s.th), 12);
                w.marker(avs);
                w.put(u32::from(s.delta1), 10);
                w.put(u32::from(s.delta2), 10);
                w.marker(avs);
                w.put(u32::from(s.strength), 8);
            }
        }
        w.put(u32::from(self.color_saturation_gains.is_some()), 1);
        if let Some(gains) = &self.color_saturation_gains {
            let gains = &gains[..gains.len().min(MAX_GAINS)];
            w.put(count(gains), 3);
            for &g in gains {
                w.put(u32::from(g), 8);
                w.marker(avs);
            }
        }
    }

    fn read(r: &mut Read, avs: bool) -> Option<Self> {
        if r.get(8)? != SYSTEM_START_CODE {
            return None;
        }
        let mut stat = || {
            let v = r.u16(12)?;
            marker(r, avs)?;
            Some(v)
        };
        let mut m = Self {
            minimum_maxrgb: stat()?,
            average_maxrgb: stat()?,
            variance_maxrgb: stat()?,
            maximum_maxrgb: stat()?,
            ..Self::default()
        };
        if r.get(1)? == 1 {
            for _ in 0..=r.get(1)? {
                let targeted_system_display_maximum_luminance = r.u16(12)?;
                let base = r.get(1)? == 1;
                marker(r, avs)?;
                let base_curve = if base {
                    let m_p = r.u16(14)?;
                    let m_m = r.u8(6)?;
                    marker(r, avs)?;
                    let (m_a, m_b) = (r.u16(10)?, r.u16(10)?);
                    marker(r, avs)?;
                    let (m_n, k1, k2, k3) = (r.u8(6)?, r.u8(2)?, r.u8(2)?, r.u8(4)?);
                    let delta_mode = r.u8(3)?;
                    marker(r, avs)?;
                    Some(VividBaseCurve {
                        m_p,
                        m_m,
                        m_a,
                        m_b,
                        m_n,
                        k1,
                        k2,
                        k3,
                        delta_mode,
                        delta: r.u8(7)?,
                    })
                } else {
                    None
                };
                let mut splines = Vec::new();
                if r.get(1)? == 1 {
                    for _ in 0..=r.get(1)? {
                        let mut s = VividSpline {
                            mode: r.u8(2)?,
                            ..VividSpline::default()
                        };
                        if s.has_mb() {
                            s.mb = r.u8(8)?;
                        }
                        marker(r, avs)?;
                        s.th = r.u16(12)?;
                        marker(r, avs)?;
                        (s.delta1, s.delta2) = (r.u16(10)?, r.u16(10)?);
                        marker(r, avs)?;
                        s.strength = r.u8(8)?;
                        splines.push(s);
                    }
                }
                m.tone_mapping.push(VividToneMapping {
                    targeted_system_display_maximum_luminance,
                    base_curve,
                    splines,
                });
            }
        }
        if r.get(1)? == 1 {
            let gains = (0..r.get(3)?)
                .map(|_| {
                    let g = r.u8(8)?;
                    marker(r, avs)?;
                    Some(g)
                })
                .collect::<Option<Vec<u8>>>()?;
            m.color_saturation_gains = Some(gains);
        }
        Some(m)
    }

    /// `[minimum, average, variance, maximum]` of maxRGB as the PQ signal
    /// over 0..=1 (codes / 4095, 005.1 7.4.2 to 7.4.5).
    #[must_use]
    pub fn maxrgb(&self) -> [f64; 4] {
        [
            self.minimum_maxrgb,
            self.average_maxrgb,
            self.variance_maxrgb,
            self.maximum_maxrgb,
        ]
        .map(|v| f64::from(v) / 4095.0)
    }
}

impl VividToneMapping {
    /// The targeted display's peak in cd/m²: the PQ code / 4095 through
    /// the PQ EOTF (005.1 7.4.8).
    #[must_use]
    pub fn targeted_luminance(&self) -> f64 {
        let signal = f64::from(self.targeted_system_display_maximum_luminance) / 4095.0;
        10_000.0 * Curve::Pq.decode(signal)
    }

    /// Whether the set is for SDR output (targeted PQ code 2080, about
    /// 100 cd/m²; 005.1 7.4.8): used only when the output is SDR.
    #[must_use]
    pub fn is_sdr(&self) -> bool {
        self.targeted_system_display_maximum_luminance == SDR_TARGET
    }
}

impl VividSpline {
    /// Whether `3Spline_TH_enable_MB` is coded: modes 0 and 2.
    fn has_mb(&self) -> bool {
        matches!(self.mode & 3, 0 | 2)
    }
}

/// A list's length, at most 7 (`count - 1` fits the 1-bit counts).
fn count<T>(list: &[T]) -> u32 {
    u32::try_from(list.len().min(MAX_GAINS)).unwrap_or(0)
}

/// A `marker_bit` (1) in the AVS form; nothing in the T.35 form.
fn marker(r: &mut Read, avs: bool) -> Option<()> {
    (!avs || r.get(1)? == 1).then_some(())
}

impl Bits {
    fn marker(&mut self, avs: bool) {
        if avs {
            self.put(1, 1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::close;
    use alloc::vec;

    /// Statistics 0, 512, 255, 4095; one set for SDR (2080) without base
    /// curve or splines; no saturation gains.
    fn small() -> HdrVivid {
        HdrVivid {
            minimum_maxrgb: 0,
            average_maxrgb: 0x200,
            variance_maxrgb: 0x0FF,
            maximum_maxrgb: 0xFFF,
            tone_mapping: vec![VividToneMapping {
                targeted_system_display_maximum_luminance: 2080,
                ..VividToneMapping::default()
            }],
            color_saturation_gains: None,
        }
    }

    /// [`small`] after the header and `system_start_code` 01:
    ///
    /// | bits | field | value | code |
    /// |---|---|---|---|
    /// | 0..=11 | `minimum_maxrgb_pq` | 0 | 12 × `0` |
    /// | 12..=23 | `average_maxrgb_pq` | 512 | `001000000000` |
    /// | 24..=35 | `variance_maxrgb_pq` | 255 | `000011111111` |
    /// | 36..=47 | `maximum_maxrgb_pq` | 4095 | 12 × `1` |
    /// | 48 | `tone_mapping_enable_mode_flag` | 1 | `1` |
    /// | 49 | `tone_mapping_param_enable_num` | 0 (one set) | `0` |
    /// | 50..=61 | `targeted_system_display_maximum_luminance_pq` | 2080 | `100000100000` |
    /// | 62 | `base_enable_flag` | 0 | `0` |
    /// | 63 | `3Spline_enable_flag` | 0 | `0` |
    /// | 64 | `color_saturation_mapping_enable_flag` | 0 | `0` |
    /// | 65..=71 | padding | | `0000000` |
    const SMALL_T35: [u8; 15] = [
        0x26, 0x00, 0x04, 0x00, 0x05, 0x01, // header, system_start_code
        0x00, 0x02, 0x00, 0x0F, 0xFF, 0xFF, 0xA0, 0x80, 0x00,
    ];

    /// The same in AVS: a marker bit (1) after each statistic and after
    /// `base_enable_flag`, the stuffing 1 after the saturation flag:
    /// `000000000000 1 001000000000 1 000011111111 1 111111111111 1 1 0
    /// 100000100000 0 1 0 0 1 0`.
    const SMALL_AVS: [u8; 16] = [
        0x55, 0x26, 0x00, 0x04, 0x00, 0x05, 0x01, // ids, header, start code
        0x00, 0x09, 0x00, 0x43, 0xFF, 0xFF, 0xFA, 0x08, 0x12,
    ];

    #[test]
    fn a_small_payload_codes_bit_for_bit_in_both_carriages() {
        let m = small();
        assert_eq!(m.to_t35(), SMALL_T35);
        assert_eq!(HdrVivid::from_t35(&SMALL_T35), Some(m.clone()));
        assert_eq!(m.to_avs(), SMALL_AVS);
        assert_eq!(HdrVivid::from_avs(&SMALL_AVS), Some(m.clone()));
        assert!(m.tone_mapping[0].is_sdr());
        // PQ 2080 / 4095 is about 100 cd/m².
        assert!(close(m.tone_mapping[0].targeted_luminance(), 100.0, 0.6));
        assert_eq!(m.maxrgb()[3], 1.0);
    }

    fn full() -> HdrVivid {
        let base = |k: u8| VividBaseCurve {
            m_p: 16_383 - u16::from(k),
            m_m: 24 + k,
            m_a: 1_023,
            m_b: 77 * u16::from(k),
            m_n: 10,
            k1: 1,
            k2: k % 2,
            k3: 2,
            delta_mode: 6,
            delta: 127,
        };
        let spline = |mode: u8| VividSpline {
            mode,
            mb: if matches!(mode, 0 | 2) { 0xA5 } else { 0 },
            th: 4_095 - u16::from(mode),
            delta1: 1_000,
            delta2: 3,
            strength: 128 + mode,
        };
        HdrVivid {
            minimum_maxrgb: 64,
            average_maxrgb: 1_200,
            variance_maxrgb: 300,
            maximum_maxrgb: 3_000,
            tone_mapping: vec![
                VividToneMapping {
                    targeted_system_display_maximum_luminance: 2_080,
                    base_curve: Some(base(1)),
                    splines: vec![spline(0), spline(1)],
                },
                VividToneMapping {
                    targeted_system_display_maximum_luminance: 3_079,
                    base_curve: Some(base(2)),
                    splines: vec![spline(2)],
                },
            ],
            color_saturation_gains: Some(vec![128, 0, 255, 1, 2, 3, 4]),
        }
    }

    #[test]
    fn every_field_reads_back_in_both_carriages() {
        let m = full();
        assert_eq!(HdrVivid::from_t35(&m.to_t35()), Some(m.clone()));
        assert_eq!(HdrVivid::from_avs(&m.to_avs()), Some(m.clone()));
        // Saturation coded with no gain is not the absence of it.
        let none = HdrVivid {
            color_saturation_gains: Some(vec![]),
            ..HdrVivid::default()
        };
        assert_ne!(none.to_t35(), HdrVivid::default().to_t35());
        assert_eq!(HdrVivid::from_t35(&none.to_t35()), Some(none.clone()));
        assert_eq!(HdrVivid::from_avs(&none.to_avs()), Some(none));
        // Lists past their syntax's length are cut.
        let mut more = m.clone();
        more.tone_mapping.push(VividToneMapping::default());
        more.tone_mapping[0].splines.push(VividSpline::default());
        more.color_saturation_gains.as_mut().unwrap().push(9);
        assert_eq!(more.to_t35(), m.to_t35());
        assert_eq!(more.to_avs(), m.to_avs());
    }

    /// The marker bits keep every run of zeros in the AVS form at most 21
    /// bits long, all fields 0: no `00 00 01` start code can appear.
    #[test]
    fn the_avs_form_has_no_start_code_in_it() {
        let mut zero = full();
        zero.minimum_maxrgb = 0;
        zero.average_maxrgb = 0;
        zero.variance_maxrgb = 0;
        zero.maximum_maxrgb = 0;
        for t in &mut zero.tone_mapping {
            t.targeted_system_display_maximum_luminance = 0;
            t.base_curve = Some(VividBaseCurve::default());
            t.splines = vec![VividSpline::default(); 2];
        }
        zero.color_saturation_gains = Some(vec![0; 7]);
        let bytes = zero.to_avs();
        assert_eq!(HdrVivid::from_avs(&bytes), Some(zero.clone()));
        let (mut run, mut longest) = (0, 0);
        for k in 0..bytes.len() * 8 {
            if (bytes[k / 8] >> (7 - k % 8)) & 1 == 0 {
                run += 1;
                longest = longest.max(run);
            } else {
                run = 0;
            }
        }
        assert!(longest <= 21, "{longest} zeros");
        assert!(!bytes.windows(3).any(|w| w == [0, 0, 1]));
        // The T.35 form has no markers: shorter, and long zero runs.
        assert!(zero.to_t35().len() < bytes.len());
    }

    #[test]
    fn bad_payloads_are_refused() {
        for len in 0..SMALL_T35.len() {
            assert_eq!(HdrVivid::from_t35(&SMALL_T35[..len]), None, "{len}");
        }
        for len in 0..SMALL_AVS.len() {
            assert_eq!(HdrVivid::from_avs(&SMALL_AVS[..len]), None, "{len}");
        }
        // Version 2 (0x0006), another provider, system_start_code 2.
        for (at, v) in [(4, 0x06), (2, 0x05), (5, 0x02)] {
            let mut bad = SMALL_T35;
            bad[at] = v;
            assert_eq!(HdrVivid::from_t35(&bad), None, "byte {at}");
            let mut bad = SMALL_AVS;
            bad[at + 1] = v;
            assert_eq!(HdrVivid::from_avs(&bad), None, "byte {}", at + 1);
        }
        // Another extension (sequence display, `0010`) or metadata type.
        for first in [0x25, 0x56] {
            let mut bad = SMALL_AVS;
            bad[0] = first;
            assert_eq!(HdrVivid::from_avs(&bad), None);
        }
        // A marker bit of 0: the first, bit 12 after the start code.
        let mut bad = SMALL_AVS;
        bad[8] &= !0x08;
        assert_eq!(HdrVivid::from_avs(&bad), None);
        // The stuffing bit 0 (bit 70), or a 1 in the zeros after it.
        let mut bad = SMALL_AVS;
        bad[15] = 0x10;
        assert_eq!(HdrVivid::from_avs(&bad), None);
        bad[15] = 0x13;
        assert_eq!(HdrVivid::from_avs(&bad), None);
        // The T.35 form isn't the AVS form.
        assert_eq!(HdrVivid::from_avs(&SMALL_T35), None);
        assert_eq!(HdrVivid::from_t35(&SMALL_AVS), None);
    }
}

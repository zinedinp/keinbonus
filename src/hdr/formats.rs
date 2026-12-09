//! The HDR formats and their metadata: what each one is, what a decoder
//! without its metadata shows, and how much of it keinbonus covers.
//!
//! | format | signal | metadata | here |
//! |---|---|---|---|
//! | HDR10 | PQ, BT.2020, 10 bit | static: ST 2086 mastering display, CTA-861.3 MaxCLL/MaxFALL | all: [`Hdr10`], the HEVC and AV1 codings, BT.2390 tone mapping from it |
//! | HLG | HLG, BT.2020 | none needed (the display's peak sets the OOTF) | all: [`hdr`](super)'s OOTF |
//! | HDR10+ | as HDR10 | dynamic, per scene or frame: SMPTE ST 2094-40 (ITU-T T.35 payload) | ST 2094-40's whole T.35 syntax (three windows, actual-peak tables, saturation weight), its tone curve, Annex B's rendering and saturation mapping, windows 1 and 2 per pixel (B.6), A/341's guided curve for the actual display: [`Hdr10Plus`] |
//! | Dolby Vision | per profile: an HDR10, SDR or HLG base layer, or the proprietary IPT-PQ-c2 | the RPU (per frame, proprietary), the configuration record | the profiles, their base layers and the configuration record: [`DolbyVision`]; RPU and reshaping are Dolby's (licensed), not here |
//! | HDR Vivid | PQ or HLG, BT.2020 | dynamic, per frame: T/UWA 005.1 (CUVA 005.1), ITU-T T.35 payload or AVS2/AVS3 extension data | what it is ([`HdrFormat::HdrVivid`]), its headers ([`t35::recognize`], [`t35::recognize_avs`]), version 1's metadata in both carriages ([`HdrVivid`]); its tone mapping (T/UWA 005.1 9, 10) is not here |
//! | SL-HDR | SL-HDR1 SDR, SL-HDR2 PQ, SL-HDR3 HLG | dynamic, per picture: ETSI TS 103 433, ITU-T T.35 payload | what it is and its T.35 header: [`SlHdr`], [`t35::recognize`]; the metadata and the reconstruction are not here |
//!
//! What a player does: HDR10 tone-maps with the static metadata, HDR10+
//! with each scene's curve (and falls back to HDR10, which is the same
//! signal), Dolby Vision applies the RPU where licensed and otherwise
//! shows the base layer ([`DolbyVision::base_layer`]). HDR Vivid and
//! SL-HDR2 and 3 fall back to their PQ or HLG signal, SL-HDR1 to its SDR
//! signal.

use crate::cicp::{Cicp, TransferCharacteristics};
#[cfg(feature = "display")]
pub mod edid;
mod hdr10plus;
mod vivid;
mod windows;
use crate::hdr::ToneMap;
use crate::math::{self, round};
use crate::matrix::Matrix;
use crate::primaries::Chromaticities;
use alloc::vec::Vec;

/// Which HDR format a stream is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HdrFormat {
    Hdr10,
    Hdr10Plus,
    Hlg,
    DolbyVision(DolbyVisionProfile),
    /// HDR Vivid (T/UWA 005.1-2022, CUVA 005.1, the UHD World
    /// Association): a PQ or, `hlg`, an HLG BT.2100 signal with dynamic
    /// metadata per frame (T/UWA 005.2-1-2022 6.1, 11.2.3, 11.2.4; HLG
    /// needn't carry it). The metadata: per window, the minimum, average,
    /// variance and maximum of `maxRGB` in PQ codes; per targeted display
    /// (`targeted_system_display_maximum_luminance_pq`) a base curve's
    /// parameters and up to two cubic spline segments; saturation gains
    /// (Table 4). Carried as ITU-T T.35 user data (HEVC, VVC SEI) with
    /// country code 0x26 (China), provider code 0x0004 (HDR Vivid) and
    /// a provider-oriented code per metadata version (6.2, 6.4):
    /// [`t35::recognize`]; in AVS2 and AVS3, the same bytes in an HDR
    /// picture metadata extension (6.3): [`t35::recognize_avs`]. Versions
    /// 1 to 4 may come together; a player takes the highest it knows.
    /// Version 1's metadata: [`HdrVivid`](struct@HdrVivid).
    HdrVivid {
        hlg: bool,
    },
    SlHdr(SlHdr),
}

impl HdrFormat {
    /// The colour description of the signal a decoder without the
    /// format's metadata shows; `None` for Dolby Vision profile 5, whose
    /// IPT-PQ-c2 signal only a Dolby Vision decoder can show.
    #[must_use]
    pub const fn signal(self) -> Option<Cicp> {
        match self {
            Self::Hdr10 | Self::Hdr10Plus | Self::HdrVivid { hlg: false } => Some(Cicp::HDR10),
            Self::Hlg | Self::HdrVivid { hlg: true } => Some(Cicp::HLG),
            Self::DolbyVision(p) => p.base_layer(),
            Self::SlHdr(s) => Some(s.signal()),
        }
    }

    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Hdr10 => "HDR10",
            Self::Hdr10Plus => "HDR10+",
            Self::Hlg => "HLG",
            Self::DolbyVision(_) => "Dolby Vision",
            Self::HdrVivid { .. } => "HDR Vivid",
            Self::SlHdr(s) => s.name(),
        }
    }
}

/// SL-HDR (ETSI TS 103 433, parts 1 to 3): one signal any decoder shows,
/// and dynamic metadata per picture from which a player rebuilds HDR or
/// SDR for its display. The metadata (TS 103 433-1 6, Table A.1): a
/// luminance mapping, by parameters (black and white level offsets,
/// shadow and highlight gains, mid-tone width, fine-tuning points) or by
/// table; a colour correction (saturation gain points, or a table); the
/// YCbCr-to-RGB matrix, chroma-to-luma injection and `k` coefficients;
/// optionally the original and target pictures' primaries and luminance
/// range, the source mastering display, and a gamut mapping (Annex D).
///
/// Carried as ITU-T T.35 user data (HEVC, AVC, VVC SEI; AV1 metadata OBU;
/// `WebM` `BlockAdditional` 4) with country code 0xB5, provider code 0x003A
/// and `terminal_provider_oriented_code_message_idc` 0x00 (0x01 in AVC);
/// `sl_hdr_mode_value_minus1` then gives the part (TS 103 433-1 A.2.2.4,
/// Annexes B, J, K, L; -2 and -3 Annex A): [`t35::recognize`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SlHdr {
    /// SL-HDR1 (TS 103 433-1): an SDR signal (BT.1886) with BT.709 or,
    /// `bt2020`, BT.2020 primaries (`sdrPicColourSpace`); the metadata
    /// rebuild HDR from it.
    Sdr { bt2020: bool },
    /// SL-HDR2 (TS 103 433-2): a PQ signal with BT.709 or, `bt2020`,
    /// BT.2020 primaries (`hdrPicColourSpace`); the metadata adapt it to
    /// a display of 100 cd/m² (SDR) up to above the grading monitor's peak.
    Pq { bt2020: bool },
    /// SL-HDR3 (TS 103 433-3): a BT.2100 HLG signal, adapted as SL-HDR2's.
    Hlg,
}

impl SlHdr {
    /// The part of TS 103 433 (`sl_hdr_mode_value_minus1 + 1`).
    #[must_use]
    pub const fn part(self) -> u8 {
        match self {
            Self::Sdr { .. } => 1,
            Self::Pq { .. } => 2,
            Self::Hlg => 3,
        }
    }

    /// The signal a decoder without the metadata shows.
    #[must_use]
    pub const fn signal(self) -> Cicp {
        match self {
            Self::Sdr { bt2020: false } => Cicp::BT709,
            Self::Sdr { bt2020: true } => Cicp::BT2020,
            Self::Pq { bt2020: false } => Cicp {
                transfer: TransferCharacteristics::Pq,
                ..Cicp::BT709
            },
            Self::Pq { bt2020: true } => Cicp::HDR10,
            Self::Hlg => Cicp::HLG,
        }
    }

    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Sdr { .. } => "SL-HDR1",
            Self::Pq { .. } => "SL-HDR2",
            Self::Hlg => "SL-HDR3",
        }
    }
}

/// HDR10's static metadata.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Hdr10 {
    pub mastering: MasteringDisplay,
    pub content: ContentLight,
}

impl Hdr10 {
    /// BT.2390 tone mapping from this content: black at the mastering
    /// display's, peak at MaxCLL when the stream gives it (the brightest
    /// pixel there is), else at the mastering display's peak.
    #[must_use]
    pub fn tone_map(&self) -> ToneMap {
        let peak = if self.content.max_cll > 0 {
            f64::from(self.content.max_cll)
        } else {
            self.mastering.max_luminance
        };
        ToneMap::Bt2390 {
            source_black: self.mastering.min_luminance,
            source_peak: if peak > 0.0 { peak } else { 1000.0 },
        }
    }
}

/// SMPTE ST 2086: the display the content was mastered on.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct MasteringDisplay {
    pub primaries: Chromaticities,
    /// cd/m².
    pub max_luminance: f64,
    /// cd/m².
    pub min_luminance: f64,
}

/// CTA-861.3 content light levels, cd/m² (0: unknown).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub struct ContentLight {
    /// MaxCLL: the brightest pixel.
    pub max_cll: u16,
    /// MaxFALL: the brightest frame average.
    pub max_fall: u16,
}

/// HEVC/VVC `mastering_display_colour_volume` SEI (and H.264's): primaries
/// in G, B, R order and white in 0.000 02 steps (0..=50 000), luminance in
/// 0.0001 cd/m² steps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub struct HevcMastering {
    pub display_primaries_x: [u16; 3],
    pub display_primaries_y: [u16; 3],
    pub white_point_x: u16,
    pub white_point_y: u16,
    pub max_display_mastering_luminance: u32,
    pub min_display_mastering_luminance: u32,
}

/// AV1 `metadata_hdr_mdcv`: primaries in R, G, B order and white as 0.16
/// fixed point, `luminance_max` 24.8, `luminance_min` 18.14.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub struct Av1Mastering {
    pub primary_chromaticity_x: [u16; 3],
    pub primary_chromaticity_y: [u16; 3],
    pub white_point_chromaticity_x: u16,
    pub white_point_chromaticity_y: u16,
    pub luminance_max: u32,
    pub luminance_min: u32,
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "clipped to the field"
)]
fn fixed16(v: f64, scale: f64, max: f64) -> u16 {
    math::clip3(0.0, max, round(v * scale)) as u16
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "clipped to the field"
)]
fn fixed32(v: f64, scale: f64) -> u32 {
    math::clip3(0.0, f64::from(u32::MAX), round(v * scale)) as u32
}

impl MasteringDisplay {
    #[must_use]
    pub fn hevc(&self) -> HevcMastering {
        let c = |v: f64| fixed16(v, 50_000.0, 50_000.0);
        let p = &self.primaries;
        let gbr = [p.green, p.blue, p.red];
        HevcMastering {
            display_primaries_x: gbr.map(|xy| c(xy.x)),
            display_primaries_y: gbr.map(|xy| c(xy.y)),
            white_point_x: c(p.white.x),
            white_point_y: c(p.white.y),
            max_display_mastering_luminance: fixed32(self.max_luminance, 10_000.0),
            min_display_mastering_luminance: fixed32(self.min_luminance, 10_000.0),
        }
    }

    #[must_use]
    pub fn from_hevc(h: &HevcMastering) -> Self {
        let c = |v: u16| f64::from(v) / 50_000.0;
        let xy = |i: usize| {
            crate::primaries::xy(c(h.display_primaries_x[i]), c(h.display_primaries_y[i]))
        };
        Self {
            primaries: Chromaticities {
                red: xy(2),
                green: xy(0),
                blue: xy(1),
                white: crate::primaries::xy(c(h.white_point_x), c(h.white_point_y)),
            },
            max_luminance: f64::from(h.max_display_mastering_luminance) / 10_000.0,
            min_luminance: f64::from(h.min_display_mastering_luminance) / 10_000.0,
        }
    }

    #[must_use]
    pub fn av1(&self) -> Av1Mastering {
        let c = |v: f64| fixed16(v, 65_536.0, 65_535.0);
        let p = &self.primaries;
        let rgb = [p.red, p.green, p.blue];
        Av1Mastering {
            primary_chromaticity_x: rgb.map(|xy| c(xy.x)),
            primary_chromaticity_y: rgb.map(|xy| c(xy.y)),
            white_point_chromaticity_x: c(p.white.x),
            white_point_chromaticity_y: c(p.white.y),
            luminance_max: fixed32(self.max_luminance, 256.0),
            luminance_min: fixed32(self.min_luminance, 16_384.0),
        }
    }

    #[must_use]
    pub fn from_av1(a: &Av1Mastering) -> Self {
        let c = |v: u16| f64::from(v) / 65_536.0;
        let xy = |i: usize| {
            crate::primaries::xy(
                c(a.primary_chromaticity_x[i]),
                c(a.primary_chromaticity_y[i]),
            )
        };
        Self {
            primaries: Chromaticities {
                red: xy(0),
                green: xy(1),
                blue: xy(2),
                white: crate::primaries::xy(
                    c(a.white_point_chromaticity_x),
                    c(a.white_point_chromaticity_y),
                ),
            },
            max_luminance: f64::from(a.luminance_max) / 256.0,
            min_luminance: f64::from(a.luminance_min) / 16_384.0,
        }
    }
}

/// ITU-T T.35 payloads (HEVC, AVC, VVC `user_data_registered_itu_t_t35`
/// SEI, AV1 metadata OBU of type ITU-T T.35): the HDR10+ header (the
/// constants), and which dynamic metadata a payload carries
/// ([`recognize`](t35::recognize)); and HDR Vivid's T.35 bytes in AVS2
/// and AVS3 extension data ([`recognize_avs`](t35::recognize_avs)).
pub mod t35 {
    /// HDR10+'s `itu_t_t35_country_code`: United States.
    pub const COUNTRY_CODE: u8 = 0xB5;
    /// HDR10+'s `itu_t_t35_terminal_provider_code`: Samsung.
    pub const PROVIDER_CODE: u16 = 0x003C;
    /// HDR10+'s `itu_t_t35_terminal_provider_oriented_code`.
    pub const PROVIDER_ORIENTED_CODE: u16 = 0x0001;
    /// `application_identifier` of ST 2094-40.
    pub const APPLICATION_IDENTIFIER: u8 = 4;

    /// The dynamic metadata a T.35 payload's header names.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub enum Payload {
        /// HDR10+ (CTA-861-H Annex S): `B5 003C 0001 04`, then
        /// `application_mode` (ST 2094-40's `ApplicationVersion`).
        Hdr10Plus { application_version: u8 },
        /// HDR Vivid (T/UWA 005.2-1-2022 6.2, 6.3, Table 5): `26 0004`,
        /// then the version's code, 0x0005 to 0x0008 for versions 1 to 4.
        HdrVivid { version: u8 },
        /// SL-HDR (ETSI TS 103 433-1 A.2.2, Annex B): `B5 003A`, then
        /// `terminal_provider_oriented_code_message_idc`, 0x00 or, `avc`,
        /// 0x01, then `sl_hdr_mode_value_minus1` (4 bits, 0..=2): the
        /// `part` of TS 103 433, 1 to 3.
        SlHdr { part: u8, avc: bool },
    }

    /// Which dynamic metadata `payload` (from `itu_t_t35_country_code`
    /// on) carries, by the codes its specification assigns; `None` for
    /// any other payload, one cut short of the header, an HDR Vivid
    /// version code past 0x0008 (T/UWA 005.2-1 6.4: a version a player
    /// doesn't know is skipped), or an SL-HDR message code or part out of
    /// range. Dolby Vision's and ST 2094-10's T.35 carriage isn't
    /// recognized: its codes are not in a public specification here.
    #[must_use]
    pub fn recognize(payload: &[u8]) -> Option<Payload> {
        match *payload {
            [
                0xB5,
                0x00,
                0x3C,
                0x00,
                0x01,
                APPLICATION_IDENTIFIER,
                application_version,
                ..,
            ] => Some(Payload::Hdr10Plus {
                application_version,
            }),
            [0x26, 0x00, 0x04, 0x00, code @ 0x05..=0x08, ..] => {
                Some(Payload::HdrVivid { version: code - 4 })
            }
            [0xB5, 0x00, 0x3A, idc @ (0x00 | 0x01), mode, ..] if mode >> 4 <= 2 => {
                Some(Payload::SlHdr {
                    part: (mode >> 4) + 1,
                    avc: idc == 0x01,
                })
            }
            _ => None,
        }
    }

    /// HDR Vivid in AVS2 or AVS3: which version an extension carries,
    /// `extension` the bytes after `extension_start_code` (T/UWA
    /// 005.1-2022 8.1, Tables 13 and 14; T/UWA 005.2-1-2022 6.3, Tables 3
    /// and 4): `extension_id` `0101` (HDR picture metadata extension) and
    /// `hdr_dynamic_metadata_type` `0101` (HDR Vivid), the byte 0x55,
    /// then the T.35 bytes `26 0004` and the version's code as in
    /// [`recognize`]. `None` for any other extension, one cut short of
    /// the header, or a version code outside 0x0005..=0x0008.
    #[must_use]
    pub fn recognize_avs(extension: &[u8]) -> Option<Payload> {
        match *extension {
            [super::vivid::AVS_EXTENSION, ref t35 @ ..] => match recognize(t35)? {
                vivid @ Payload::HdrVivid { .. } => Some(vivid),
                _ => None,
            },
            _ => None,
        }
    }
}

/// HDR Vivid dynamic metadata of one frame, version 1 (T/UWA 005.1-2022
/// 7.3, 7.4, Table 10; `system_start_code` 0x01, one window), in the
/// units the syntax codes them: maxRGB statistics in PQ codes over 4095,
/// up to two tone mapping parameter sets, one per targeted display, and
/// saturation gains. Carried as ITU-T T.35 user data
/// ([`to_t35`](Self::to_t35), [`from_t35`](Self::from_t35)) or, with
/// marker bits, as an AVS2 or AVS3 picture extension
/// ([`to_avs`](Self::to_avs), [`from_avs`](Self::from_avs)).
///
/// The tone mapping these parameters drive (T/UWA 005.1 9 and 10: the
/// base curve's parameters from the display's range, the cubic spline
/// intervals, the saturation gains) is not here.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct HdrVivid {
    /// `minimum_maxrgb_pq`: the lowest maxRGB (the largest of a pixel's
    /// non-linear R', G', B') of the frame or scene, in 1/4095 (12 bits).
    pub minimum_maxrgb: u16,
    /// `average_maxrgb_pq` (005.1 Appendix A.6), same units.
    pub average_maxrgb: u16,
    /// `variance_maxrgb_pq`, the spread of maxRGB (Appendix A.7), same
    /// units.
    pub variance_maxrgb: u16,
    /// `maximum_maxrgb_pq`, same units.
    pub maximum_maxrgb: u16,
    /// The tone mapping parameter sets: none
    /// (`tone_mapping_enable_mode_flag` 0), one or two.
    pub tone_mapping: Vec<VividToneMapping>,
    /// `color_saturation_enable_gain` in 1/128 (0..2), up to 7; `None`:
    /// `color_saturation_mapping_enable_flag` 0.
    pub color_saturation_gains: Option<Vec<u8>>,
}

/// One HDR Vivid tone mapping parameter set (T/UWA 005.1 7.4.8 to
/// 7.4.27), for one targeted display.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
pub struct VividToneMapping {
    /// `targeted_system_display_maximum_luminance_pq`: the display's peak
    /// as a PQ code over 4095 (12 bits), 2080 a set for SDR output.
    pub targeted_system_display_maximum_luminance: u16,
    /// The base curve's parameters; `None`: `base_enable_flag` 0.
    pub base_curve: Option<VividBaseCurve>,
    /// The cubic spline intervals: none (`3Spline_enable_flag` 0), one or
    /// two.
    pub splines: Vec<VividSpline>,
}

/// HDR Vivid's base curve parameters as coded (T/UWA 005.1 7.4.10 to
/// 7.4.19); the value each stands for in its comment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct VividBaseCurve {
    /// `m_p = 10 · code / 16383` (14 bits).
    pub m_p: u16,
    /// `m_m = code / 10` (6 bits).
    pub m_m: u8,
    /// `m_a = code / 1023` (10 bits).
    pub m_a: u16,
    /// `m_b = 0.25 · code / 1023` (10 bits).
    pub m_b: u16,
    /// `m_n = code / 10` (6 bits).
    pub m_n: u8,
    /// `k1`, 0 or 1 (2 bits, 2 and 3 reserved).
    pub k1: u8,
    /// `k2`, 0 or 1 (2 bits, 2 and 3 reserved).
    pub k2: u8,
    /// `k3` (4 bits): 1 is 1, 2 is `maximum_maxrgb`, others reserved.
    pub k3: u8,
    /// `base_param_Delta_mode` (3 bits).
    pub delta_mode: u8,
    /// `base_param_Delta = code / 127` (7 bits), negative for delta modes
    /// 2 and 6.
    pub delta: u8,
}

/// One HDR Vivid cubic spline interval (T/UWA 005.1 7.4.22 to 7.4.27).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct VividSpline {
    /// `3Spline_TH_mode`, 0..=3 (2 bits).
    pub mode: u8,
    /// `3Spline_TH_enable_MB` (8 bits), coded only in modes 0 and 2 (0
    /// when read in another): in mode 0 the slope in its top six bits
    /// (over 63) and a dark offset in its low two (· 0.1 / 3), else the
    /// slope · 1.1 / 255.
    pub mb: u8,
    /// `3Spline_TH = code / 4095` (12 bits), the interval's start.
    pub th: u16,
    /// `3Spline_TH_Delta1 = 0.25 · code / 1023` (10 bits): TH2 is TH
    /// plus it.
    pub delta1: u16,
    /// `3Spline_TH_Delta2`, as `delta1`: TH3 is TH2 plus it.
    pub delta2: u16,
    /// `3Spline_Strength = 2 · code / 255 - 1` (8 bits).
    pub strength: u8,
}

/// HDR10+ dynamic metadata (SMPTE ST 2094-40, application 4), in the units
/// the T.35 payload codes them: processing window 0 (the whole picture) in
/// the fields here, windows 1 and 2 in [`windows`](Self::windows).
///
/// The curves are made for the targeted system display. ST 2094-40 leaves
/// fitting them to a display of another peak to the player (B.4.1); ATSC
/// A/341 Annex F.1.3 gives a reference method:
/// [`guided_curve`](Self::guided_curve).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Hdr10Plus {
    /// `ApplicationVersion` (CTA-861-H's `application_mode`), 0 or 1.
    /// Version 1, HDR10+ as deployed, has no windows 1 and 2, no
    /// actual-peak tables and no saturation weight (ST 2094-40 9.4).
    pub application_version: u8,
    /// The display the curves are made for (27 bits): cd/m², 0..=10 000;
    /// with application version 0, codes above 10 000 are in 0.0001 cd/m²
    /// (CTA-861-H Table 170, an earlier edition's unit):
    /// [`targeted_luminance`](Hdr10Plus::targeted_luminance) reads both.
    pub targeted_system_display_maximum_luminance: u32,
    /// The targeted display's actual peak (ST 2094-40 7.2).
    pub targeted_system_display_actual_peak_luminance: Option<ActualPeak>,
    /// Per scene: the maximum of each of R, G, B, in 1/100 000 of
    /// 10 000 cd/m² (that is, 0.1 cd/m²; 17 bits).
    pub maxscl: [u32; 3],
    /// The average of `max(R, G, B)` over the picture, same units.
    pub average_maxrgb: u32,
    /// `(percentage, percentile)`: `percentage` % of the pixels have
    /// `max(R, G, B)` at or below `percentile` (same units; up to 15).
    pub distribution_maxrgb: Vec<(u8, u32)>,
    /// The share of pixels brighter than the percentiles, in 1/1000.
    pub fraction_bright_pixels: u16,
    /// The mastering display's actual peak (ST 2094-40 8.2).
    pub mastering_display_actual_peak_luminance: Option<ActualPeak>,
    /// The tone curve; `None`: the metadata defines none (8.7.1).
    pub tone_mapping: Option<BezierCurve>,
    /// `color_saturation_weight` in 1/8 (6 bits); `None`: not coded.
    pub color_saturation_weight: Option<u8>,
    /// Processing windows 1 and 2; the payload codes at most two.
    pub windows: Vec<Window>,
}

/// Processing window 1 or 2 (ST 2094-40 6, 9.2): a rectangle with an
/// elliptical pixel selector, and its own statistics, curve and saturation
/// weight, in [`Hdr10Plus`]'s units.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Window {
    /// The top-left pixel, `(x, y)`.
    pub upper_left_corner: (u16, u16),
    /// The bottom-right pixel, `(x, y)`.
    pub lower_right_corner: (u16, u16),
    pub ellipse: Ellipse,
    pub maxscl: [u32; 3],
    pub average_maxrgb: u32,
    pub distribution_maxrgb: Vec<(u8, u32)>,
    pub fraction_bright_pixels: u16,
    pub tone_mapping: Option<BezierCurve>,
    pub color_saturation_weight: Option<u8>,
}

/// A window's elliptical pixel selector (ST 2094-40 6.2 to 6.7): two
/// similar, concentric ellipses; full effect inside the internal one, none
/// outside the external one, a transition between.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Ellipse {
    /// Pixel coordinates `(x, y)`.
    pub center: (u16, u16),
    /// Degrees, the major axes clockwise from the positive x axis on the
    /// picture (`y` down), 0..=180 (ST 2094-40 6.3, Figure 1; CTA-861-H
    /// S.3). ST 2094-40's informative (B.13) as printed turns the other
    /// way: a stream made after it means `180 - rotation_angle` here
    /// ([`distance`](Self::distance)).
    pub rotation_angle: u8,
    /// Pixels (1..=65 535), as the two below.
    pub semimajor_axis_internal: u16,
    pub semimajor_axis_external: u16,
    pub semiminor_axis_external: u16,
    pub overlap: Overlap,
}

/// How overlapping windows combine (`overlap_process_option`, 1 bit).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Overlap {
    /// 0: every window's result averaged with window 0's.
    #[default]
    WeightedAverage,
    /// 1: the lowest-numbered window with a weight above 0, averaged with
    /// window 0's.
    Layering,
}

/// An actual-peak table (ST 2094-40 7.2 and 8.2): a two-input sampled
/// function (ST 2094-1 14) of `fraction_bright_pixels` (rows) and
/// `average_maxrgb` (columns), both over 0..1 at equal steps; each value
/// in 1/15 of the display's maximum luminance (4 bits).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ActualPeak {
    rows: usize,
    cols: usize,
    values: Vec<u8>,
}

impl ActualPeak {
    /// `rows` × `cols` values, row by row; `None` unless both are 2..=25
    /// (ST 2094-1: at least 2; ST 2094-40: at most 25), there are that many
    /// values and each fits 4 bits.
    #[must_use]
    pub fn new(rows: usize, cols: usize, values: Vec<u8>) -> Option<Self> {
        let size = 2..=25;
        (size.contains(&rows)
            && size.contains(&cols)
            && values.len() == rows * cols
            && values.iter().all(|&v| v <= 15))
        .then_some(Self { rows, cols, values })
    }

    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    #[must_use]
    pub const fn cols(&self) -> usize {
        self.cols
    }

    /// The values, row by row.
    #[must_use]
    pub fn values(&self) -> &[u8] {
        &self.values
    }

    /// The peak at `fraction_bright_pixels` and `average_maxrgb` (both
    /// 0..1), as a share of the display's maximum: ST 2094-1's bilinear
    /// interpolation.
    #[must_use]
    pub fn at(&self, fraction_bright_pixels: f64, average_maxrgb: f64) -> f64 {
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            clippy::cast_precision_loss,
            reason = "at most 25 samples"
        )]
        let cell = |v: f64, n: usize| {
            let p = math::clip3(0.0, 1.0, v) * (n - 1) as f64;
            let i = (math::floor(p) as usize).min(n - 2);
            (i, p - i as f64)
        };
        let (i, u) = cell(fraction_bright_pixels, self.rows);
        let (j, v) = cell(average_maxrgb, self.cols);
        let z = |i: usize, j: usize| f64::from(self.values[i * self.cols + j]) / 15.0;
        let lerp = |a: f64, b: f64, t: f64| a + (b - a) * t;
        lerp(
            lerp(z(i, j), z(i, j + 1), v),
            lerp(z(i + 1, j), z(i + 1, j + 1), v),
            u,
        )
    }
}

/// ST 2094-40's tone curve (8.7): `KneePoint` and `BezierCurveAnchors`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
pub struct BezierCurve {
    /// `(Ks, KF)`, in 1/4095 of the normalized input and output (12 bits).
    pub knee_point: (u16, u16),
    /// `P1 .. P(N-1)`, in 1/1023 (10 bits; up to 15).
    pub bezier_curve_anchors: Vec<u16>,
}

impl BezierCurve {
    /// `F_N(s)` (ST 2094-40 8.7.4), `s` and the result normalized to 0..1
    /// (input to the scene's peak, output to the targeted display's,
    /// [`Hdr10Plus::target_peak`]): `KF / Ks · s` below the knee, then
    /// `KF + (1 - KF) B_N((s - Ks) / (1 - Ks))`, `B_N` the Bezier curve of
    /// degree `N = anchors + 1` with control points `0, anchors..., 1`.
    #[must_use]
    pub fn tone_curve(&self, s: f64) -> f64 {
        let anchors: Vec<f64> = self
            .bezier_curve_anchors
            .iter()
            .map(|&a| f64::from(a) / 1023.0)
            .collect();
        tone_curve(
            (
                f64::from(self.knee_point.0.min(4095)) / 4095.0,
                f64::from(self.knee_point.1.min(4095)) / 4095.0,
            ),
            &anchors,
            s,
        )
    }
}

/// ST 2094-40 8.7.4 on real numbers: knee `(Ks, KF)`, anchors `P1 ..
/// P(N-1)`.
fn tone_curve((ks, kf): (f64, f64), anchors: &[f64], s: f64) -> f64 {
    let s = math::clip3(0.0, 1.0, s);
    // Case 3, Ks = 1: a line; case 2 below the knee.
    if ks >= 1.0 || s < ks {
        return kf * s / ks;
    }
    // Case 1 (Ks = 0) and case 2 above the knee.
    let t = (s - ks) / (1.0 - ks);
    // Control points 0, P1 .. P(N-1), 1; De Casteljau, stable for any
    // degree.
    let mut p: Vec<f64> = core::iter::once(0.0)
        .chain(anchors.iter().copied())
        .chain(core::iter::once(1.0))
        .collect();
    for r in 1..p.len() {
        for k in 0..p.len() - r {
            p[k] = (1.0 - t) * p[k] + t * p[k + 1];
        }
    }
    kf + (1.0 - kf) * p[0]
}

/// BT.2020's non-constant-luminance matrix, ST 2094-40 B.5's `Q2020`.
const BT2020: Matrix = Matrix::Ncl {
    kr: 0.2627,
    kb: 0.0593,
};

/// cd/m² a curve's output 1 stands for (ST 2094-40 8.7.4).
fn target_peak(m: &Hdr10Plus, fraction_bright_pixels: u16, average_maxrgb: u32) -> f64 {
    let max = m.targeted_luminance();
    m.targeted_system_display_actual_peak_luminance
        .as_ref()
        .map_or(max, |t| {
            max * t.at(
                f64::from(fraction_bright_pixels) / 1000.0,
                f64::from(average_maxrgb) / 100_000.0,
            )
        })
}

/// `ColorSaturationWeight` (ST 2094-40 8.8): the code / 8, 1 if absent.
fn saturation_weight(code: Option<u8>) -> f64 {
    code.map_or(1.0, |c| f64::from(c.min(63)) / 8.0)
}

/// Equation (B.11), for one window's metadata.
#[allow(
    clippy::too_many_arguments,
    reason = "one window's metadata, as the equation names it"
)]
fn saturation_gain(
    m: &Hdr10Plus,
    code: Option<u8>,
    curve: Option<&BezierCurve>,
    maxscl: [u32; 3],
    average_maxrgb: u32,
    fraction_bright_pixels: u16,
    s: f64,
    mastering_max_luminance: f64,
) -> Option<f64> {
    let (code, curve) = (code?, curve?);
    if mastering_max_luminance.is_nan() || mastering_max_luminance <= 0.0 {
        return None;
    }
    if code == 0 {
        return Some(1.0);
    }
    let s = math::clip3(0.0, 1.0, s);
    // (B.1), (B.2): MP · MML and TP · TML, or MML and TML without both.
    let (source, target) = match (
        &m.mastering_display_actual_peak_luminance,
        &m.targeted_system_display_actual_peak_luminance,
    ) {
        (Some(mastering), Some(targeted)) => {
            let (fbp, average) = (
                f64::from(fraction_bright_pixels) / 1000.0,
                f64::from(average_maxrgb) / 100_000.0,
            );
            let peak = f64::from(maxscl.iter().copied().max().unwrap_or(0)) / 100_000.0;
            (
                mastering.at(fbp, average) * peak * 10_000.0,
                targeted.at(fbp, average) * peak * 10_000.0,
            )
        }
        _ => (mastering_max_luminance, m.targeted_luminance()),
    };
    let ratio = math::ln(source * s) / math::ln(target * curve.tone_curve(s));
    // `max` drops a NaN (0 / 0, -inf / -inf): no gain there.
    Some(1.0 + saturation_weight(Some(code)) * (ratio - 1.0).max(0.0))
}

impl Hdr10Plus {
    /// The scene's peak in cd/m²: the largest of `maxscl`.
    #[must_use]
    pub fn scene_peak(&self) -> f64 {
        f64::from(self.maxscl.iter().copied().max().unwrap_or(0)) / 10.0
    }

    /// `targeted_system_display_maximum_luminance` in cd/m² (CTA-861-H
    /// Table 170: 0.0001 cd/m² for application version 0 codes above
    /// 10 000, else 1 cd/m²).
    #[must_use]
    pub fn targeted_luminance(&self) -> f64 {
        let code = self.targeted_system_display_maximum_luminance;
        if self.application_version == 0 && code > 10_000 {
            f64::from(code) / 10_000.0
        } else {
            f64::from(code)
        }
    }

    /// Window 0's tone curve at `s` ([`BezierCurve::tone_curve`]); `None`
    /// without one.
    #[must_use]
    pub fn tone_curve(&self, s: f64) -> Option<f64> {
        self.tone_mapping.as_ref().map(|c| c.tone_curve(s))
    }

    /// cd/m² the tone curve's 1 stands for (ST 2094-40 8.7.4): the
    /// targeted display's maximum, times its actual-peak table at window
    /// 0's `fraction_bright_pixels` and `average_maxrgb` if there is one.
    #[must_use]
    pub fn target_peak(&self) -> f64 {
        target_peak(self, self.fraction_bright_pixels, self.average_maxrgb)
    }

    /// Window 0's `ColorSaturationWeight` (ST 2094-40 8.8): 0..=63/8, 1 when
    /// not coded.
    #[must_use]
    pub fn saturation_weight(&self) -> f64 {
        saturation_weight(self.color_saturation_weight)
    }

    /// Window 0's colour saturation gain `f_SCSM(s)` (ST 2094-40 B.5.3,
    /// informative), for `s = max(R, G, B)` normalized as the tone curve's
    /// input: `1 + w · max(0, log(MP·MML·s) / log(TP·TML·F_N(s)) - 1)`.
    /// `MP` and `TP` come from the two actual-peak tables at window 0's
    /// statistics, and are left out unless both are there;
    /// `mastering_max_luminance` (`MML`) is ST 2086's, cd/m². Unbounded
    /// where the curve's output is 1 cd/m²:
    /// [`map_saturation`](Self::map_saturation) limits it. `None` without a weight, a tone
    /// curve or a mastering peak above 0 (the annex needs all three).
    #[must_use]
    pub fn saturation_gain(&self, s: f64, mastering_max_luminance: f64) -> Option<f64> {
        saturation_gain(
            self,
            self.color_saturation_weight,
            self.tone_mapping.as_ref(),
            self.maxscl,
            self.average_maxrgb,
            self.fraction_bright_pixels,
            s,
            mastering_max_luminance,
        )
    }

    /// ST 2094-40 B.5.2 (informative): scales the colour differences of
    /// tone-mapped, normalized linear RGB (BT.2020) by `gain`, limited so
    /// that no component leaves 0..1 (`η` of B.12, at most 4). The signal
    /// between is BT.1886's (black 0: `V = L^(1/2.4)`) through BT.2020's
    /// `Y'CbCr` matrix.
    #[must_use]
    pub fn map_saturation(rgb: [f64; 3], gain: f64) -> [f64; 3] {
        let [y, cb, cr] =
            BT2020.to_ycbcr(rgb.map(|v| math::pow(math::clip3(0.0, 1.0, v), 1.0 / 2.4)));
        // Each component is `Y' + η c`, linear in η.
        let c = BT2020.to_rgb([0.0, cb, cr]);
        let eta = c.iter().fold(4.0_f64, |eta, &c| {
            if c > 0.0 {
                eta.min((1.0 - y) / c)
            } else if c < 0.0 {
                eta.min(-y / c)
            } else {
                eta
            }
        });
        let k = gain.min(eta.max(0.0));
        BT2020
            .to_rgb([y, k * cb, k * cr])
            .map(|v| math::pow(math::clip3(0.0, 1.0, v), 2.4))
    }
}

impl Window {
    /// The window's tone curve at `s`; `None` without one.
    #[must_use]
    pub fn tone_curve(&self, s: f64) -> Option<f64> {
        self.tone_mapping.as_ref().map(|c| c.tone_curve(s))
    }

    /// [`Hdr10Plus::target_peak`] at this window's statistics; `m` is the
    /// metadata the window belongs to.
    #[must_use]
    pub fn target_peak(&self, m: &Hdr10Plus) -> f64 {
        target_peak(m, self.fraction_bright_pixels, self.average_maxrgb)
    }

    /// [`Hdr10Plus::saturation_weight`] of this window.
    #[must_use]
    pub fn saturation_weight(&self) -> f64 {
        saturation_weight(self.color_saturation_weight)
    }

    /// [`Hdr10Plus::saturation_gain`] with this window's weight, curve and
    /// statistics; `m` is the metadata the window belongs to.
    #[must_use]
    pub fn saturation_gain(
        &self,
        m: &Hdr10Plus,
        s: f64,
        mastering_max_luminance: f64,
    ) -> Option<f64> {
        saturation_gain(
            m,
            self.color_saturation_weight,
            self.tone_mapping.as_ref(),
            self.maxscl,
            self.average_maxrgb,
            self.fraction_bright_pixels,
            s,
            mastering_max_luminance,
        )
    }
}

/// ATSC A/341's guided OOTF (Annex F.1.3): an ST 2094-40 curve on real
/// numbers, for the presentation display, with its normalization.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct GuidedCurve {
    /// `(Kx, Ky)`.
    pub knee_point: (f64, f64),
    /// `P1 .. P(N-1)`.
    pub bezier_curve_anchors: Vec<f64>,
    /// `Norm = max(D, HM)` (F.1.3.1 (2)), cd/m²: the input's 1.
    pub normalization: f64,
    /// `D`, the presentation display's peak, cd/m²: the output's 1.
    pub display_peak: f64,
}

impl GuidedCurve {
    /// `y` for `x`, both 0..1: ST 2094-40 8.7.4's curve on these values.
    #[must_use]
    pub fn tone_curve(&self, x: f64) -> f64 {
        tone_curve(self.knee_point, &self.bezier_curve_anchors, x)
    }

    /// F.1.3.1's tone mapping of linear RGB in cd/m²: each component
    /// divided by `Norm` and limited to 1 ((1)), `x` their largest, each
    /// scaled by `y / x`, then times `D`. Black (`x <= 0`) stays 0, as
    /// ST 2094-40 B.4's `r(0) = 0`.
    #[must_use]
    pub fn apply(&self, rgb: [f64; 3]) -> [f64; 3] {
        let n = rgb.map(|v| (v / self.normalization).min(1.0));
        let x = n[0].max(n[1]).max(n[2]);
        if x.is_nan() || x <= 0.0 {
            return [0.0; 3];
        }
        let k = self.tone_curve(x) / x * self.display_peak;
        n.map(|v| v * k)
    }
}

impl Hdr10Plus {
    /// A/341's example mixing parameter at a display of `display_peak`
    /// cd/m² (`D`), for `w` and `u` alike (Figures F.1.3 and F.1.7 for
    /// `D <= T`, F.1.5 and F.1.8 for `T <= D`): 0 up to `low_luminance`
    /// (`D_L`, at most `T`, A/341 leaves it open), rising linearly to 1 at
    /// `T`, falling linearly to 0 at `D = HM` (where `Norm = D`), 0 above.
    /// `None` without a ninth percentile or `T` above 0.
    #[must_use]
    pub fn reference_mix(&self, display_peak: f64, low_luminance: f64) -> Option<f64> {
        let hm = f64::from(self.distribution_maxrgb.get(8)?.1) / 10.0;
        let (d, t, low) = (display_peak, self.targeted_luminance(), low_luminance);
        if d.is_nan() || t <= 0.0 {
            return None;
        }
        Some(if d > t {
            if hm > t {
                math::clip3(0.0, 1.0, (hm - d) / (hm - t))
            } else {
                0.0
            }
        } else if d < t {
            if low < t {
                math::clip3(0.0, 1.0, (d - low) / (t - low))
            } else {
                0.0
            }
        } else {
            1.0
        })
    }

    /// ATSC A/341 Annex F.1.3.2's reference guided OOTF for a presentation
    /// display of `display_peak` cd/m² (`D`), from window 0's curve (the
    /// basis OOTF, `k` its knee, `p` its anchors) made for `T`
    /// ([`targeted_luminance`](Self::targeted_luminance)):
    ///
    /// - `D = T`: the basis curve.
    /// - `D < T` (case I): knee `K = w k + (1 - w) K0` (3), `K0 = (0, 0)`;
    ///   anchors `P = u p + (1 - u) P0` (11), `P0 = (1, ..., 1)`.
    /// - `T < D` (case II): knee `K = w k + (1 - w) K1` (4), `K1 = (0.5,
    ///   0.5)`; anchors `P = u p + (1 - u) PL` (13), `PL = (1/N, ...,
    ///   (N-1)/N)` the identity's; `K1` and `PL` themselves when `HM <= D`,
    ///   that is `Norm <= D` ((5), (14)): the identity line.
    ///
    /// Then `P1 = (1/N) (Ky / Kx) (1 - Kx) / (1 - Ky)` (16), the slope of
    /// the linear part at the knee, where there is a `P1` (`N >= 2`) and
    /// `0 < Kx < 1`, `Ky < 1`. `N` stays the basis curve's.
    ///
    /// The mixes take the anchors `P1 .. P(N-1)` only: the end points stay
    /// 0 and 1, as ST 2094-40 has them (mixed into (1, ..., 1), `P0`'s own
    /// would move the curve's start off the knee). `w` (`knee_mix`) and `u`
    /// (`curve_mix`) are the mixing parameters at `D`, clipped to 0..1:
    /// A/341 leaves their design open; its example functions are
    /// [`reference_mix`](Self::reference_mix). `HM` is
    /// `distribution_values[0][8]`, the ninth percentile.
    /// `None` without a curve, a ninth percentile, or `T` and `D` above 0.
    #[must_use]
    pub fn guided_curve(
        &self,
        display_peak: f64,
        knee_mix: f64,
        curve_mix: f64,
    ) -> Option<GuidedCurve> {
        let basis = self.tone_mapping.as_ref()?;
        let hm = f64::from(self.distribution_maxrgb.get(8)?.1) / 10.0;
        let (d, t) = (display_peak, self.targeted_luminance());
        if d.is_nan() || d <= 0.0 || t <= 0.0 {
            return None;
        }
        let k = (
            f64::from(basis.knee_point.0.min(4095)) / 4095.0,
            f64::from(basis.knee_point.1.min(4095)) / 4095.0,
        );
        let p = basis
            .bezier_curve_anchors
            .iter()
            .map(|&a| f64::from(a.min(1023)) / 1023.0);
        #[allow(clippy::cast_precision_loss, reason = "at most 16")]
        let n = (basis.bezier_curve_anchors.len() + 1) as f64;
        #[allow(clippy::cast_precision_loss, reason = "at most 15")]
        let identity = |i: usize| (i + 1) as f64 / n;
        let (w, u) = (
            math::clip3(0.0, 1.0, knee_mix),
            math::clip3(0.0, 1.0, curve_mix),
        );
        let mix = |a: f64, b: f64, m: f64| m * a + (1.0 - m) * b;
        let normalization = d.max(hm);
        let (knee_point, mut anchors): ((f64, f64), Vec<f64>) = if d < t {
            (
                (mix(k.0, 0.0, w), mix(k.1, 0.0, w)),
                p.map(|a| mix(a, 1.0, u)).collect(),
            )
        } else if d > t && normalization <= d {
            (
                (0.5, 0.5),
                p.enumerate().map(|(i, _)| identity(i)).collect(),
            )
        } else if d > t {
            (
                (mix(k.0, 0.5, w), mix(k.1, 0.5, w)),
                p.enumerate().map(|(i, a)| mix(a, identity(i), u)).collect(),
            )
        } else {
            // Case 1, D = T: the basis curve as it is.
            return Some(GuidedCurve {
                knee_point: k,
                bezier_curve_anchors: p.collect(),
                normalization,
                display_peak: d,
            });
        };
        let (kx, ky) = knee_point;
        if let Some(p1) = anchors.first_mut()
            && kx > 0.0
            && kx < 1.0
            && ky < 1.0
        {
            *p1 = ky / kx * (1.0 - kx) / (1.0 - ky) / n;
        }
        Some(GuidedCurve {
            knee_point,
            bezier_curve_anchors: anchors,
            normalization,
            display_peak: d,
        })
    }
}

#[cfg(feature = "display")]
impl Hdr10Plus {
    /// One picture's statistics of `max(R, G, B)`, cd/m²: its peak
    /// (`maxscl` for all three components), its average and `(percentage,
    /// percentile)` pairs, in the payload's units.
    #[must_use]
    pub fn from_maxrgb(peak: f64, average: f64, percentiles: &[(u8, f64)]) -> Self {
        let code = |nits: f64| luminance_code(nits);
        Self {
            maxscl: [code(peak); 3],
            average_maxrgb: code(average),
            distribution_maxrgb: percentiles.iter().map(|&(p, n)| (p, code(n))).collect(),
            ..Self::default()
        }
    }

    /// A basic tone curve for a display of `target` cd/m², from the
    /// statistics' peak, with `anchors` Bezier anchors (at most 15): light
    /// up to the knee as it is, then a shoulder that starts at that slope
    /// and ends flat at the scene's peak. The knee sits at half the target,
    /// lower where the curve's degree can't start that steep otherwise
    /// (at the target's start when the scene is more than `anchors + 1`
    /// times the target, the slope then less). ST 2094-40 leaves the curve
    /// to whoever makes the metadata; this one is keinbonus's own. A scene
    /// within the target keeps its light: the knee at the scene's peak.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss,
        reason = "codes clipped to their ranges first"
    )]
    pub fn fit_basic_curve(&mut self, target: f64, anchors: usize) {
        self.targeted_system_display_maximum_luminance =
            round(math::clip3(0.0, 10_000.0, target)) as u32;
        let peak = self.scene_peak();
        let knee_code = |v: f64| round(math::clip3(0.0, 1.0, v) * 4095.0) as u16;
        if target <= 0.0 || peak <= target {
            let ratio = if target > 0.0 { peak / target } else { 1.0 };
            self.tone_mapping = Some(BezierCurve {
                knee_point: (4095, knee_code(ratio)),
                bezier_curve_anchors: Vec::new(),
            });
            return;
        }
        let anchors = anchors.min(15);
        let degree = anchors as f64 + 1.0;
        let ratio = peak / target;
        // The knee's share of the target that lets the identity's slope
        // (`(ratio - u) / (1 - u)`) be at most the curve's start, `degree`.
        let u = if anchors == 0 {
            0.5
        } else {
            math::clip3(0.0, 0.5, (degree - ratio) / (degree - 1.0))
        };
        let knee = (knee_code(u * target / peak), knee_code(u));
        let (kx, ky) = (f64::from(knee.0) / 4095.0, f64::from(knee.1) / 4095.0);
        // The identity's slope within the curve's part above the knee.
        let slope = (peak / target) * (1.0 - kx) / (1.0 - ky);
        let first = slope / degree;
        self.tone_mapping = Some(BezierCurve {
            knee_point: knee,
            bezier_curve_anchors: (1..=anchors)
                .map(|k| round(math::clip3(0.0, 1.0, first * k as f64) * 1023.0) as u16)
                .collect(),
        });
    }
}

/// cd/m² in the payload's luminance units (0.1 cd/m², 0..=100 000).
#[cfg(feature = "display")]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "clipped to the range first"
)]
fn luminance_code(nits: f64) -> u32 {
    round(math::clip3(0.0, 100_000.0, nits * 10.0)) as u32
}

/// Dolby Vision profiles (bitstream profiles of the Dolby Vision
/// specification).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DolbyVisionProfile {
    /// Single layer, IPT-PQ-c2, 10-bit HEVC: no base layer any other
    /// decoder can show (streaming).
    P5,
    /// Dual layer, HDR10 base layer plus enhancement layer (UHD Blu-ray).
    P7,
    /// Single layer with an RPU over a compatible base layer: 8.1 HDR10,
    /// 8.2 SDR, 8.4 HLG (by compatibility id).
    P8(BaseLayer),
    /// AVC, SDR base layer.
    P9,
    /// AV1, like profile 8 (10.0 without a compatible base layer).
    P10(Option<BaseLayer>),
    /// MV-HEVC (stereo).
    P20,
}

/// What a Dolby Vision base layer is to other decoders
/// (`dv_bl_signal_compatibility_id`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BaseLayer {
    /// 1: HDR10.
    Hdr10,
    /// 2: SDR, BT.709.
    Sdr,
    /// 4: HLG.
    Hlg,
    /// 6: HDR10 as UHD Blu-ray carries it.
    BluRayHdr10,
}

impl BaseLayer {
    #[must_use]
    pub const fn from_id(id: u8) -> Option<Self> {
        match id {
            1 => Some(Self::Hdr10),
            2 => Some(Self::Sdr),
            4 => Some(Self::Hlg),
            6 => Some(Self::BluRayHdr10),
            _ => None,
        }
    }

    #[must_use]
    pub const fn id(self) -> u8 {
        match self {
            Self::Hdr10 => 1,
            Self::Sdr => 2,
            Self::Hlg => 4,
            Self::BluRayHdr10 => 6,
        }
    }

    #[must_use]
    pub const fn cicp(self) -> Cicp {
        match self {
            Self::Hdr10 | Self::BluRayHdr10 => Cicp::HDR10,
            Self::Sdr => Cicp::BT709,
            Self::Hlg => Cicp::HLG,
        }
    }
}

impl DolbyVisionProfile {
    /// The profile and compatibility id of a configuration record; `None`
    /// for unknown or deprecated profiles (0 to 4, 6).
    #[must_use]
    pub const fn new(profile: u8, compatibility: u8) -> Option<Self> {
        Some(match profile {
            5 => Self::P5,
            7 => Self::P7,
            8 => match BaseLayer::from_id(compatibility) {
                Some(b) => Self::P8(b),
                None => return None,
            },
            9 => Self::P9,
            10 => Self::P10(BaseLayer::from_id(compatibility)),
            20 => Self::P20,
            _ => return None,
        })
    }

    #[must_use]
    pub const fn number(self) -> u8 {
        match self {
            Self::P5 => 5,
            Self::P7 => 7,
            Self::P8(_) => 8,
            Self::P9 => 9,
            Self::P10(_) => 10,
            Self::P20 => 20,
        }
    }

    /// The base layer's colour description; `None` where there is no
    /// compatible base layer (profile 5, 10.0).
    #[must_use]
    pub const fn base_layer(self) -> Option<Cicp> {
        match self {
            Self::P5 | Self::P10(None) => None,
            Self::P7 | Self::P20 => Some(Cicp::HDR10),
            Self::P8(b) | Self::P10(Some(b)) => Some(b.cicp()),
            Self::P9 => Some(Cicp::BT709),
        }
    }
}

/// A Dolby Vision decoder configuration record (`DOVIDecoderConfigurationRecord`,
/// the payload of the ISO BMFF boxes `dvcC`, `dvvC`, `dvwC`, and of the
/// Matroska `BlockAdditionMapping`): 24 bytes, big-endian.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DolbyVision {
    pub version: (u8, u8),
    pub profile: u8,
    pub level: u8,
    pub rpu: bool,
    pub enhancement_layer: bool,
    pub base_layer: bool,
    pub compatibility: u8,
}

impl DolbyVision {
    pub const RECORD_BYTES: usize = 24;

    /// From the record's bytes.
    #[must_use]
    pub fn parse(b: &[u8]) -> Option<Self> {
        if b.len() < Self::RECORD_BYTES {
            return None;
        }
        Some(Self {
            version: (b[0], b[1]),
            profile: b[2] >> 1,
            level: ((b[2] & 1) << 5) | (b[3] >> 3),
            rpu: b[3] & 0x4 != 0,
            enhancement_layer: b[3] & 0x2 != 0,
            base_layer: b[3] & 0x1 != 0,
            compatibility: b[4] >> 4,
        })
    }

    /// The record's bytes (reserved bits 0).
    #[must_use]
    pub fn write(&self) -> [u8; Self::RECORD_BYTES] {
        let mut b = [0u8; Self::RECORD_BYTES];
        b[0] = self.version.0;
        b[1] = self.version.1;
        b[2] = (self.profile << 1) | ((self.level >> 5) & 1);
        b[3] = ((self.level & 0x1f) << 3)
            | (u8::from(self.rpu) << 2)
            | (u8::from(self.enhancement_layer) << 1)
            | u8::from(self.base_layer);
        b[4] = self.compatibility << 4;
        b
    }

    /// The ISO BMFF box the record goes in: `dvcC` up to profile 7, `dvvC`
    /// for 8 to 10, `dvwC` above.
    #[must_use]
    pub const fn box_type(&self) -> [u8; 4] {
        match self.profile {
            0..=7 => *b"dvcC",
            8..=10 => *b"dvvC",
            _ => *b"dvwC",
        }
    }

    #[must_use]
    pub const fn profile(&self) -> Option<DolbyVisionProfile> {
        DolbyVisionProfile::new(self.profile, self.compatibility)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cicp::ColourPrimaries;
    use crate::math::close;
    use alloc::vec;

    #[cfg(feature = "display")]
    #[test]
    fn a_fitted_curve_keeps_light_within_the_target_and_rolls_off_above() {
        // Within the display: the light as it is.
        let mut calm = Hdr10Plus::from_maxrgb(600.0, 100.0, &[(50, 80.0), (99, 500.0)]);
        calm.fit_basic_curve(1000.0, 4);
        assert_eq!(calm.maxscl, [6000; 3]);
        let curve = calm.tone_mapping.as_ref().unwrap();
        assert_eq!(curve.bezier_curve_anchors, Vec::<u16>::new());
        for nits in [10.0, 300.0, 600.0] {
            let out = curve.tone_curve(nits / 600.0) * 1000.0;
            assert!(close(out, nits, 0.2), "{nits}: {out}");
        }
        // Above it: as it is up to the knee (a quarter of the target for a
        // degree 5 curve and four times the target), then down to the peak.
        let mut bright = Hdr10Plus::from_maxrgb(4000.0, 300.0, &[]);
        bright.fit_basic_curve(1000.0, 4);
        let curve = bright.tone_mapping.as_ref().unwrap();
        assert_eq!(curve.bezier_curve_anchors.len(), 4);
        let out = |nits: f64| curve.tone_curve(nits / 4000.0) * 1000.0;
        assert!(close(out(200.0), 200.0, 0.5), "{}", out(200.0));
        assert!(close(out(4000.0), 1000.0, 1e-9));
        let mut last = 0.0;
        for i in 0..=100 {
            let y = out(f64::from(i) * 40.0);
            assert!(y >= last - 1e-9, "monotone at {i}");
            last = y;
        }
        // Near the knee the slope is the identity's.
        let knee = 0.25 * 1000.0;
        let slope = (out(knee + 20.0) - out(knee)) / 20.0;
        assert!((slope - 1.0).abs() < 0.1, "{slope}");
    }

    #[test]
    fn mastering_metadata_codes() {
        let p3 = ColourPrimaries::Smpte432.chromaticities().unwrap();
        let md = MasteringDisplay {
            primaries: p3,
            max_luminance: 1000.0,
            min_luminance: 0.0001,
        };
        let h = md.hevc();
        // G, B, R order; 0.000 02 steps.
        assert_eq!(h.display_primaries_x, [13250, 7500, 34000]);
        assert_eq!(h.display_primaries_y, [34500, 3000, 16000]);
        assert_eq!((h.white_point_x, h.white_point_y), (15635, 16450));
        assert_eq!(h.max_display_mastering_luminance, 10_000_000);
        assert_eq!(h.min_display_mastering_luminance, 1);
        let back = MasteringDisplay::from_hevc(&h);
        assert!(
            close(back.primaries.red.x, 0.68, 1e-12) && close(back.max_luminance, 1000.0, 1e-12)
        );
        let a = md.av1();
        assert_eq!(a.primary_chromaticity_x[0], 44564, "0.68 * 65536 rounded");
        assert_eq!(a.luminance_max, 256_000);
        assert_eq!(a.luminance_min, 2, "0.0001 * 16384 = 1.6");
        let back = MasteringDisplay::from_av1(&a);
        assert!(close(back.primaries.green.y, 0.69, 1e-4));
        assert!(close(back.max_luminance, 1000.0, 1e-12));
    }

    #[test]
    fn formats_show_their_signal() {
        assert_eq!(HdrFormat::Hdr10Plus.signal(), Some(Cicp::HDR10));
        assert_eq!(
            HdrFormat::DolbyVision(DolbyVisionProfile::P5).signal(),
            None
        );
        assert_eq!(
            HdrFormat::DolbyVision(DolbyVisionProfile::P8(BaseLayer::Hlg)).signal(),
            Some(Cicp::HLG)
        );
        assert_eq!(DolbyVisionProfile::P10(None).base_layer(), None);
        assert_eq!(
            DolbyVisionProfile::new(8, 2),
            Some(DolbyVisionProfile::P8(BaseLayer::Sdr))
        );
        assert_eq!(
            DolbyVisionProfile::new(8, 0),
            None,
            "8 needs a compatible base layer"
        );
        assert_eq!(DolbyVisionProfile::new(4, 2), None, "deprecated");
    }

    #[test]
    fn hdr_vivid_and_sl_hdr_show_their_signal() {
        assert_eq!(
            HdrFormat::HdrVivid { hlg: false }.signal(),
            Some(Cicp::HDR10)
        );
        assert_eq!(HdrFormat::HdrVivid { hlg: true }.signal(), Some(Cicp::HLG));
        assert_eq!(HdrFormat::HdrVivid { hlg: true }.name(), "HDR Vivid");
        let sdr = HdrFormat::SlHdr(SlHdr::Sdr { bt2020: false });
        assert_eq!((sdr.signal(), sdr.name()), (Some(Cicp::BT709), "SL-HDR1"));
        assert_eq!(SlHdr::Sdr { bt2020: true }.signal(), Cicp::BT2020);
        assert_eq!(SlHdr::Pq { bt2020: true }.signal(), Cicp::HDR10);
        let pq709 = SlHdr::Pq { bt2020: false }.signal();
        assert_eq!(
            (pq709.primaries, pq709.transfer),
            (ColourPrimaries::Bt709, TransferCharacteristics::Pq)
        );
        assert_eq!(
            [
                SlHdr::Sdr { bt2020: true },
                SlHdr::Pq { bt2020: true },
                SlHdr::Hlg
            ]
            .map(SlHdr::part),
            [1, 2, 3]
        );
        assert_eq!(SlHdr::Hlg.signal(), Cicp::HLG);
        assert_eq!(SlHdr::Hlg.name(), "SL-HDR3");
    }

    #[test]
    fn t35_headers_are_recognized_by_their_codes() {
        use t35::{Payload, recognize};
        let hdr10plus = Hdr10Plus::default().to_t35();
        assert_eq!(
            recognize(&hdr10plus),
            Some(Payload::Hdr10Plus {
                application_version: 0
            })
        );
        assert_eq!(recognize(&hdr10plus[..6]), None, "no application_mode");
        // HDR Vivid version 1 (0x0005) to 4 (0x0008), then the metadata.
        for (code, version) in [(5, 1), (6, 2), (7, 3), (8, 4)] {
            assert_eq!(
                recognize(&[0x26, 0x00, 0x04, 0x00, code, 0x01]),
                Some(Payload::HdrVivid { version })
            );
        }
        assert_eq!(recognize(&[0x26, 0x00, 0x04, 0x00, 0x09]), None);
        assert_eq!(recognize(&[0x26, 0x00, 0x04, 0x00, 0x04]), None);
        assert_eq!(recognize(&[0x26, 0x00, 0x05, 0x00, 0x05]), None);
        assert_eq!(recognize(&[0x26, 0x00, 0x04, 0x00]), None);
        // The same in AVS2/AVS3: extension_id and metadata type 0101 0101
        // first; anything else, the bare T.35 bytes included, is not it.
        let avs = t35::recognize_avs;
        for (code, version) in [(5, 1), (6, 2), (7, 3), (8, 4)] {
            assert_eq!(
                avs(&[0x55, 0x26, 0x00, 0x04, 0x00, code, 0x01]),
                Some(Payload::HdrVivid { version })
            );
        }
        assert_eq!(avs(&[0x55, 0x26, 0x00, 0x04, 0x00, 0x09]), None);
        assert_eq!(avs(&[0x55, 0x26, 0x00, 0x04, 0x00]), None);
        assert_eq!(avs(&[0x26, 0x00, 0x04, 0x00, 0x05]), None);
        assert_eq!(avs(&[0x56, 0x26, 0x00, 0x04, 0x00, 0x05]), None);
        assert_eq!(avs(&[0x45, 0x26, 0x00, 0x04, 0x00, 0x05]), None);
        assert_eq!(avs(&[0x55]), None);
        assert_eq!(avs(&[]), None);
        // HDR10+ or SL-HDR bytes behind the HDR Vivid ids are not HDR Vivid.
        let mut wrapped = vec![0x55];
        wrapped.extend_from_slice(&hdr10plus);
        assert_eq!(avs(&wrapped), None);
        assert_eq!(avs(&[0x55, 0xB5, 0x00, 0x3A, 0x00, 0x01]), None);
        assert_eq!(
            avs(&HdrVivid::default().to_avs()),
            Some(Payload::HdrVivid { version: 1 })
        );
        // SL-HDR: message code 0 (HEVC, VVC, AV1) or 1 (AVC), then
        // sl_hdr_mode_value_minus1 and the major version (1).
        assert_eq!(
            recognize(&[0xB5, 0x00, 0x3A, 0x00, 0x01]),
            Some(Payload::SlHdr {
                part: 1,
                avc: false
            })
        );
        assert_eq!(
            recognize(&[0xB5, 0x00, 0x3A, 0x01, 0x21, 0x02]),
            Some(Payload::SlHdr { part: 3, avc: true })
        );
        assert_eq!(
            recognize(&[0xB5, 0x00, 0x3A, 0x00, 0x11]),
            Some(Payload::SlHdr {
                part: 2,
                avc: false
            })
        );
        assert_eq!(recognize(&[0xB5, 0x00, 0x3A, 0x00, 0x31]), None, "part 4");
        assert_eq!(recognize(&[0xB5, 0x00, 0x3A, 0x02, 0x01]), None);
        assert_eq!(recognize(&[0xB5, 0x00, 0x3A, 0x00]), None);
        assert_eq!(recognize(&[0xB5, 0x00, 0x3B, 0x00, 0x01]), None);
        assert_eq!(recognize(&[]), None);
    }

    #[test]
    fn hdr10_tone_maps_from_max_cll_or_the_mastering_peak() {
        let mut m = Hdr10 {
            mastering: MasteringDisplay {
                max_luminance: 4000.0,
                min_luminance: 0.005,
                ..MasteringDisplay::default()
            },
            content: ContentLight::default(),
        };
        assert_eq!(
            m.tone_map(),
            ToneMap::Bt2390 {
                source_black: 0.005,
                source_peak: 4000.0
            }
        );
        m.content.max_cll = 1200;
        assert_eq!(
            m.tone_map(),
            ToneMap::Bt2390 {
                source_black: 0.005,
                source_peak: 1200.0
            }
        );
    }

    #[test]
    fn dolby_vision_records_round_trip() {
        // Profile 8.1, level 6, RPU and base layer, no enhancement layer.
        let dv = DolbyVision {
            version: (1, 0),
            profile: 8,
            level: 6,
            rpu: true,
            enhancement_layer: false,
            base_layer: true,
            compatibility: 1,
        };
        let b = dv.write();
        assert_eq!(&b[..5], &[1, 0, 0x10, 0x35, 0x10]);
        assert!(b[5..].iter().all(|&x| x == 0));
        assert_eq!(DolbyVision::parse(&b), Some(dv));
        assert_eq!(dv.box_type(), *b"dvvC");
        assert_eq!(dv.profile(), Some(DolbyVisionProfile::P8(BaseLayer::Hdr10)));
        // Profile 7 dual layer, level 13 (crosses the byte boundary).
        let p7 = DolbyVision {
            profile: 7,
            level: 13,
            enhancement_layer: true,
            compatibility: 6,
            ..dv
        };
        assert_eq!(DolbyVision::parse(&p7.write()), Some(p7));
        assert_eq!(p7.box_type(), *b"dvcC");
        assert_eq!(DolbyVision::parse(&b[..23]), None);
    }

    #[test]
    fn hdr10_plus_curve_runs_from_0_through_the_knee_to_1() {
        let m = Hdr10Plus {
            tone_mapping: Some(BezierCurve {
                knee_point: (1024, 1536),
                bezier_curve_anchors: vec![500, 750, 900],
            }),
            maxscl: [8000, 12000, 6000],
            ..Hdr10Plus::default()
        };
        let f = |s: f64| m.tone_curve(s).unwrap();
        let (kx, ky) = (1024.0 / 4095.0, 1536.0 / 4095.0);
        assert!(close(f(0.0), 0.0, 1e-15));
        assert!(close(f(kx), ky, 1e-12));
        assert!(close(f(kx + 1e-12), ky, 1e-9));
        assert!(close(f(1.0), 1.0, 1e-12));
        assert!(close(f(2.0), 1.0, 1e-12));
        let mut last = 0.0;
        for i in 0..=1000 {
            let y = f(f64::from(i) / 1000.0);
            assert!(y >= last - 1e-12, "monotone for rising anchors");
            last = y;
        }
        assert!(close(m.scene_peak(), 1200.0, 1e-12));
        // No curve coded: none defined (8.7.1).
        assert_eq!(Hdr10Plus::default().tone_curve(0.5), None);
        // Ks = 0 (case 1): KF + (1 - KF) B_N(s), KF at 0; without anchors
        // B_1 is the line.
        let lifted = BezierCurve {
            knee_point: (0, 819),
            bezier_curve_anchors: vec![],
        };
        let kf = 819.0 / 4095.0;
        assert!(close(lifted.tone_curve(0.0), kf, 1e-15));
        assert!(close(lifted.tone_curve(0.3), kf + (1.0 - kf) * 0.3, 1e-15));
        assert!(close(BezierCurve::default().tone_curve(0.3), 0.3, 1e-15));
        // Ks = 1 (case 3): KF s.
        let line = BezierCurve {
            knee_point: (4095, 2048),
            bezier_curve_anchors: vec![1023],
        };
        assert!(close(line.tone_curve(0.5), 0.5 * 2048.0 / 4095.0, 1e-15));
        let _ = t35::APPLICATION_IDENTIFIER;
    }

    #[test]
    fn actual_peak_tables_interpolate_bilinearly() {
        // ST 2094-1 14.3's example, z = (2x + y) / 3 on x = {0, 0.5, 1},
        // y = {0, 1}: in 1/15, 10x + 5y.
        let t = ActualPeak::new(3, 2, vec![0, 5, 5, 10, 10, 15]).unwrap();
        for (x, y) in [(0.0, 0.0), (0.25, 0.5), (0.5, 1.0), (0.8, 0.1), (1.0, 1.0)] {
            assert!(close(t.at(x, y), (2.0 * x + y) / 3.0, 1e-15), "{x} {y}");
        }
        assert!(close(t.at(-1.0, 2.0), 1.0 / 3.0, 1e-15), "inputs clipped");
        assert_eq!((t.rows(), t.cols(), t.values().len()), (3, 2, 6));
        // The curve's 1 is the targeted maximum times the table there.
        let m = Hdr10Plus {
            targeted_system_display_maximum_luminance: 600,
            targeted_system_display_actual_peak_luminance: Some(t),
            fraction_bright_pixels: 500,
            average_maxrgb: 100_000,
            ..Hdr10Plus::default()
        };
        assert!(close(
            m.target_peak(),
            600.0 * (2.0 * 0.5 + 1.0) / 3.0,
            1e-12
        ));
        let w = Window::default();
        assert!(close(w.target_peak(&m), 0.0, 1e-15));
        assert!(close(Hdr10Plus::default().target_peak(), 0.0, 1e-15));
    }

    #[test]
    fn saturation_gain_follows_annex_b() {
        let mut m = Hdr10Plus {
            targeted_system_display_maximum_luminance: 500,
            maxscl: [10_000; 3],
            tone_mapping: Some(BezierCurve::default()),
            color_saturation_weight: Some(16),
            ..Hdr10Plus::default()
        };
        assert!(close(m.saturation_weight(), 2.0, 1e-15));
        assert!(close(Hdr10Plus::default().saturation_weight(), 1.0, 1e-15));
        // Identity curve, MML 1000, TML 500: 1 + 2 (ln 1000 / ln 500 - 1).
        let g = m.saturation_gain(1.0, 1000.0).unwrap();
        assert!(close(
            g,
            1.0 + 2.0 * (1000f64.ln() / 500f64.ln() - 1.0),
            1e-12
        ));
        // At 1 cd/m² of source the logarithm is 0: no gain; nor at 0.
        assert!(close(m.saturation_gain(0.001, 1000.0).unwrap(), 1.0, 1e-15));
        assert!(close(m.saturation_gain(0.0, 1000.0).unwrap(), 1.0, 1e-15));
        // Both tables: MP MML = MRP SMC 10 000, TP TML = TRP SMC 10 000.
        m.mastering_display_actual_peak_luminance = ActualPeak::new(2, 2, vec![15; 4]);
        m.targeted_system_display_actual_peak_luminance = ActualPeak::new(2, 2, vec![8; 4]);
        let g = m.saturation_gain(1.0, 4000.0).unwrap();
        let target: f64 = 8.0 / 15.0 * 1000.0;
        assert!(close(
            g,
            1.0 + 2.0 * (1000f64.ln() / target.ln() - 1.0),
            1e-12
        ));
        // Weight 0: none; nothing without a weight, a curve or the MML.
        m.color_saturation_weight = Some(0);
        assert_eq!(m.saturation_gain(1.0, 1000.0), Some(1.0));
        assert_eq!(m.saturation_gain(1.0, 0.0), None);
        m.color_saturation_weight = None;
        assert_eq!(m.saturation_gain(1.0, 1000.0), None);
        let w = Window {
            color_saturation_weight: Some(8),
            ..Window::default()
        };
        assert_eq!(w.saturation_gain(&m, 1.0, 1000.0), None, "no curve");
        assert!(close(w.saturation_weight(), 1.0, 1e-15));
    }

    #[test]
    fn saturation_mapping_scales_chroma_within_the_cube() {
        let m = Matrix::Ncl {
            kr: 0.2627,
            kb: 0.0593,
        };
        let encode = |rgb: [f64; 3]| m.to_ycbcr(rgb.map(|v| v.powf(1.0 / 2.4)));
        // Gain 1 and grey: unchanged.
        let c = [0.2, 0.3, 0.25];
        let same = Hdr10Plus::map_saturation(c, 1.0);
        assert!(c.iter().zip(same).all(|(a, b)| close(*a, b, 1e-12)));
        let grey = Hdr10Plus::map_saturation([0.4; 3], 3.0);
        assert!(grey.iter().all(|&v| close(v, 0.4, 1e-12)));
        // A mild colour: Y' kept, Cb' and Cr' times the gain.
        let (before, after) = (encode(c), encode(Hdr10Plus::map_saturation(c, 1.25)));
        assert!(close(after[0], before[0], 1e-12));
        assert!(close(after[1], 1.25 * before[1], 1e-12));
        assert!(close(after[2], 1.25 * before[2], 1e-12));
        // A strong one: limited so a component just reaches 0 or 1.
        let red = Hdr10Plus::map_saturation([0.8, 0.1, 0.05], 4.0);
        assert!(red.iter().all(|&v| (0.0..=1.0).contains(&v)));
        assert!(red.iter().any(|&v| v < 1e-12 || v > 1.0 - 1e-12), "{red:?}");
    }

    /// T = 1000 cd/m², HM = 4000 cd/m², a degree 5 basis curve.
    fn guided_basis() -> Hdr10Plus {
        Hdr10Plus {
            application_version: 1,
            targeted_system_display_maximum_luminance: 1000,
            maxscl: [40_000; 3],
            distribution_maxrgb: [1, 5, 10, 25, 50, 75, 90, 95, 99]
                .iter()
                .zip([10, 0, 255, 400, 1_000, 2_000, 8_000, 15_000, 40_000])
                .map(|(&j, v)| (j, v))
                .collect(),
            tone_mapping: Some(BezierCurve {
                knee_point: (256, 1024),
                bezier_curve_anchors: vec![400, 700, 900, 1000],
            }),
            ..Hdr10Plus::default()
        }
    }

    /// The slopes on both sides of the knee, and the curve's ends.
    fn assert_guided_shape(g: &GuidedCurve) {
        let (kx, ky) = g.knee_point;
        assert!(close(g.tone_curve(0.0), 0.0, 1e-15));
        assert!(close(g.tone_curve(1.0), 1.0, 1e-12));
        assert!(close(g.tone_curve(kx), ky, 1e-12));
        let h = 1e-7;
        let right = (g.tone_curve(kx + h) - g.tone_curve(kx)) / h;
        assert!(close(right, ky / kx, 1e-5 * ky / kx), "{right} {}", ky / kx);
        let mut last = 0.0;
        for i in 0..=1000 {
            let y = g.tone_curve(f64::from(i) / 1000.0);
            assert!(y >= last - 1e-12, "monotone at {i}");
            last = y;
        }
    }

    #[test]
    fn the_guided_curve_is_the_basis_at_the_target() {
        let m = guided_basis();
        let g = m.guided_curve(1000.0, 0.3, 0.7).unwrap();
        assert_eq!(g.knee_point, (256.0 / 4095.0, 1024.0 / 4095.0));
        assert_eq!(g.bezier_curve_anchors.len(), 4);
        assert!(close(g.normalization, 4000.0, 1e-12));
        assert!(close(g.display_peak, 1000.0, 1e-12));
        for i in 0..=100 {
            let x = f64::from(i) / 100.0;
            assert!(close(g.tone_curve(x), m.tone_curve(x).unwrap(), 1e-15));
        }
    }

    #[test]
    fn a_brighter_display_moves_toward_the_identity() {
        let m = guided_basis();
        // T < D < HM, w = u = 1/2: (4) and (13), then (16).
        let g = m.guided_curve(2000.0, 0.5, 0.5).unwrap();
        let (kx, ky) = (0.5 * 256.0 / 4095.0 + 0.25, 0.5 * 1024.0 / 4095.0 + 0.25);
        assert!(close(g.knee_point.0, kx, 1e-15) && close(g.knee_point.1, ky, 1e-15));
        let p = g.bezier_curve_anchors.clone();
        for (i, (a, identity)) in [(700.0, 0.4), (900.0, 0.6), (1000.0, 0.8)]
            .iter()
            .enumerate()
        {
            assert!(close(p[i + 1], 0.5 * a / 1023.0 + 0.5 * identity, 1e-15));
        }
        assert!(close(p[0], ky / kx * (1.0 - kx) / (1.0 - ky) / 5.0, 1e-15));
        assert!(close(g.normalization, 4000.0, 1e-12));
        assert_guided_shape(&g);
        // w = u = 1: the basis knee and anchors 2 to 4.
        let same = m.guided_curve(2000.0, 1.0, 1.0).unwrap();
        assert!(close(same.bezier_curve_anchors[3], 1000.0 / 1023.0, 1e-15));
        // HM <= D: the identity line (5), (14), whatever w and u.
        let wide = m.guided_curve(4000.0, 1.0, 1.0).unwrap();
        assert_eq!(wide.knee_point, (0.5, 0.5));
        for i in 0..=100 {
            let x = f64::from(i) / 100.0;
            assert!(close(wide.tone_curve(x), x, 1e-12), "{x}");
        }
        assert!(close(wide.normalization, 4000.0, 1e-12));
    }

    #[test]
    fn a_dimmer_display_moves_away_from_the_identity() {
        let m = guided_basis();
        // D < T, w = u = 1/2: (3) and (11), then (16).
        let g = m.guided_curve(500.0, 0.5, 0.5).unwrap();
        let (kx, ky) = (0.5 * 256.0 / 4095.0, 0.5 * 1024.0 / 4095.0);
        assert!(close(g.knee_point.0, kx, 1e-15) && close(g.knee_point.1, ky, 1e-15));
        let p = &g.bezier_curve_anchors;
        assert!(close(p[1], 0.5 * 700.0 / 1023.0 + 0.5, 1e-15));
        assert!(close(p[3], 0.5 * 1000.0 / 1023.0 + 0.5, 1e-15));
        assert!(close(p[0], ky / kx * (1.0 - kx) / (1.0 - ky) / 5.0, 1e-15));
        assert_guided_shape(&g);
        // w = 0: K0 = (0, 0), no linear part, P1 left as mixed.
        let steep = m.guided_curve(500.0, 0.0, 0.5).unwrap();
        assert_eq!(steep.knee_point, (0.0, 0.0));
        assert!(close(
            steep.bezier_curve_anchors[0],
            0.5 * 400.0 / 1023.0 + 0.5,
            1e-15
        ));
        assert!(close(steep.tone_curve(1.0), 1.0, 1e-12));
        // Nothing without a curve, a ninth percentile or a peak.
        assert_eq!(Hdr10Plus::default().guided_curve(500.0, 1.0, 1.0), None);
        let mut short = m.clone();
        short.distribution_maxrgb.truncate(8);
        assert_eq!(short.guided_curve(500.0, 1.0, 1.0), None);
        assert_eq!(m.guided_curve(0.0, 1.0, 1.0), None);
        assert_eq!(m.guided_curve(f64::NAN, 1.0, 1.0), None);
    }

    #[test]
    fn guided_tone_mapping_scales_rgb_by_the_curve() {
        let g = guided_basis().guided_curve(2000.0, 0.5, 0.5).unwrap();
        // Normalized by 4000 cd/m², x the largest, scaled by y / x, times D.
        let rgb = [1000.0, 400.0, 200.0];
        let x = 0.25;
        let k = g.tone_curve(x) / x * 2000.0;
        let out = g.apply(rgb);
        for (o, v) in out.iter().zip(rgb) {
            assert!(close(*o, v / 4000.0 * k, 1e-9));
        }
        // Above Norm each component is limited to 1 first; black is black.
        let clipped = g.apply([8000.0, 4000.0, 0.0]);
        assert!(close(clipped[0], 2000.0, 1e-9) && close(clipped[1], 2000.0, 1e-9));
        assert_eq!(g.apply([0.0; 3]), [0.0; 3]);
    }

    #[test]
    fn the_targeted_luminance_reads_table_170() {
        let mut m = Hdr10Plus {
            targeted_system_display_maximum_luminance: 10_000,
            ..Hdr10Plus::default()
        };
        assert!(close(m.targeted_luminance(), 10_000.0, 0.0));
        // Version 0 above 10 000: an earlier edition's 0.0001 cd/m².
        m.targeted_system_display_maximum_luminance = 5_000_000;
        assert!(close(m.targeted_luminance(), 500.0, 1e-12));
        assert!(close(m.target_peak(), 500.0, 1e-12));
        m.application_version = 1;
        assert!(close(m.targeted_luminance(), 5_000_000.0, 0.0));
    }

    #[test]
    fn the_reference_mix_follows_a341s_figures() {
        let m = guided_basis();
        let mix = |d: f64| m.reference_mix(d, 200.0).unwrap();
        // D <= T: 0 up to D_L = 200, 1 at T = 1000.
        for (d, w) in [(100.0, 0.0), (200.0, 0.0), (600.0, 0.5), (1000.0, 1.0)] {
            assert!(close(mix(d), w, 1e-15), "{d}");
        }
        // T <= D: down to 0 at HM = 4000.
        for (d, w) in [(2500.0, 0.5), (4000.0, 0.0), (8000.0, 0.0)] {
            assert!(close(mix(d), w, 1e-15), "{d}");
        }
        let g = m.guided_curve(2500.0, mix(2500.0), mix(2500.0)).unwrap();
        assert_eq!(Some(g), m.guided_curve(2500.0, 0.5, 0.5));
        assert_eq!(Hdr10Plus::default().reference_mix(500.0, 0.0), None);
    }
}

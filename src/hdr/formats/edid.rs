//! What a display says about its colour in its EDID: the VESA E-EDID 1.4
//! base block (primaries, white, bit depth, name) and the CTA-861 extension's
//! HDR Static Metadata, Colorimetry and vendor-specific video data blocks
//! (HDR10+, Dolby Vision), and DisplayID 2.x's Display Parameters.

use alloc::string::String;

use crate::primaries::{Chromaticities, xy};

/// The base block's header.
const HEADER: [u8; 8] = [0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x00];
/// An EDID block's size.
pub const BLOCK: usize = 128;
/// The CTA-861 extension's tag.
const CTA_TAG: u8 = 0x02;
/// The DisplayID extension's tag.
const DISPLAYID_TAG: u8 = 0x70;
/// DisplayID 2.x's Display Parameters data block tag.
const DISPLAY_PARAMETERS: u8 = 0x21;
/// The data block tag that carries an extended tag.
const EXTENDED: u8 = 7;
/// Extended tags.
const VENDOR_VIDEO: u8 = 1;
const COLORIMETRY: u8 = 5;
const HDR_STATIC: u8 = 6;
/// IEEE OUIs of vendor-specific video data blocks.
const HDR10_PLUS_OUI: u32 = 0x90_848B;
const DOLBY_OUI: u32 = 0x00_D046;

/// A display's EDID, the parts about colour.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Edid {
    /// The PNP manufacturer ID, three letters.
    pub manufacturer: [u8; 3],
    pub product: u16,
    /// The product name descriptor (`0xFC`).
    pub name: Option<String>,
    /// Bits per primary colour of a digital input (6 to 16), if given.
    pub bits_per_color: Option<u8>,
    /// The display's primaries and white, 10-bit precision.
    pub chromaticities: Chromaticities,
    /// CTA-861's HDR Static Metadata data block.
    pub hdr: Option<HdrStatic>,
    pub colorimetry: Colorimetry,
    /// An HDR10+ vendor-specific video data block.
    pub hdr10_plus: bool,
    /// A Dolby Vision vendor-specific video data block.
    pub dolby_vision: bool,
    /// DisplayID 2.x's Display Parameters data block: the panel's native
    /// figures, kept apart from the base block's and CTA-861's.
    pub display_parameters: Option<DisplayParameters>,
}

/// CTA-861.3's HDR Static Metadata data block.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct HdrStatic {
    pub eotfs: Eotfs,
    /// Desired content max luminance, cd/m², `50 * 2^(cv / 32)`; `None`
    /// when the byte is absent or 0 (not given: 50 cd/m² is no HDR claim).
    pub max_luminance: Option<f64>,
    /// Desired content max frame-average luminance, cd/m², as the max;
    /// `None` when absent or 0.
    pub max_frame_average: Option<f64>,
    /// Desired content min luminance, cd/m², `max * (cv / 255)^2 / 100`;
    /// `None` when the byte or the max is absent. Code 0 is `Some(0.0)`,
    /// the panel's claim of true black (OLEDs, and many LCDs say it too).
    pub min_luminance: Option<f64>,
}

/// DisplayID 2.x's Display Parameters data block, the colour parts.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct DisplayParameters {
    /// Native primaries and white, 12-bit precision; `None` for u'v'
    /// coordinates with no x, y.
    pub chromaticities: Option<Chromaticities>,
    /// Native max luminance over the full screen, cd/m².
    pub max_full: Option<f64>,
    /// Native max luminance on a 10% window, cd/m².
    pub max_window: Option<f64>,
    /// Native min luminance, cd/m².
    pub min_luminance: Option<f64>,
}

/// The EOTFs a display takes (the block's `ET_n` bits).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Eotfs(pub u8);

impl Eotfs {
    /// Traditional gamma, SDR luminance range.
    #[must_use]
    pub const fn sdr(self) -> bool {
        self.0 & 1 != 0
    }

    /// Traditional gamma, HDR luminance range.
    #[must_use]
    pub const fn hdr_gamma(self) -> bool {
        self.0 & 2 != 0
    }

    /// SMPTE ST 2084 (PQ).
    #[must_use]
    pub const fn pq(self) -> bool {
        self.0 & 4 != 0
    }

    /// BT.2100 HLG.
    #[must_use]
    pub const fn hlg(self) -> bool {
        self.0 & 8 != 0
    }
}

/// CTA-861's Colorimetry data block, the wide-gamut parts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Colorimetry {
    pub bt2020_rgb: bool,
    pub bt2020_ycc: bool,
    /// DCI-P3 (CTA-861-G).
    pub dci_p3: bool,
}

/// CTA-861.3: a luminance code value to cd/m², `50 * 2^(cv / 32)`.
#[must_use]
pub fn max_luminance(cv: u8) -> f64 {
    50.0 * crate::math::pow(2.0, f64::from(cv) / 32.0)
}

/// CTA-861.3: the min luminance code value against `max` cd/m²,
/// `max * (cv / 255)^2 / 100`.
#[must_use]
pub fn min_luminance(max: f64, cv: u8) -> f64 {
    let c = f64::from(cv) / 255.0;
    max * c * c / 100.0
}

impl Edid {
    /// Reads `bytes`: the base block and as many extension blocks as follow.
    /// `None` when the base block's header or checksum is wrong; an
    /// extension with a wrong checksum is passed over.
    #[must_use]
    pub fn parse(bytes: &[u8]) -> Option<Self> {
        let base = bytes.get(..BLOCK)?;
        if base[..8] != HEADER || !checksum_ok(base) {
            return None;
        }
        let id = u16::from_be_bytes([base[8], base[9]]);
        let letter = |shift: u16| {
            let code = ((id >> shift) & 0x1F) as u8;
            if (1..=26).contains(&code) {
                b'A' + code - 1
            } else {
                b'?'
            }
        };
        let mut edid = Self {
            manufacturer: [letter(10), letter(5), letter(0)],
            product: u16::from_le_bytes([base[10], base[11]]),
            bits_per_color: bits_per_color(base[20]),
            chromaticities: chromaticities(base),
            ..Self::default()
        };
        for d in base[54..126].as_chunks::<18>().0 {
            if d[..3] == [0, 0, 0] && d[3] == 0xFC {
                let text: String = d[5..18]
                    .iter()
                    .take_while(|&&b| b != 0x0A)
                    .map(|&b| char::from(b))
                    .collect();
                edid.name = Some(String::from(text.trim_end()));
            }
        }
        for block in bytes[BLOCK..].as_chunks::<BLOCK>().0 {
            if !checksum_ok(block) {
                continue;
            }
            match block[0] {
                CTA_TAG => edid.read_cta(block),
                DISPLAYID_TAG => edid.read_displayid(block),
                _ => {}
            }
        }
        Some(edid)
    }

    /// Peak luminance, cd/m²: CTA-861.3's desired content max, else
    /// DisplayID's native max on a 10% window.
    #[must_use]
    pub fn peak_luminance(&self) -> Option<f64> {
        self.hdr
            .and_then(|h| h.max_luminance)
            .or_else(|| self.display_parameters?.max_window)
    }

    /// Full-screen luminance, cd/m²: CTA-861.3's desired content max frame
    /// average, else DisplayID's native full-coverage max.
    #[must_use]
    pub fn frame_average_luminance(&self) -> Option<f64> {
        self.hdr
            .and_then(|h| h.max_frame_average)
            .or_else(|| self.display_parameters?.max_full)
    }

    /// Black, cd/m²: CTA-861.3's desired content min, else DisplayID's
    /// native min.
    #[must_use]
    pub fn black_luminance(&self) -> Option<f64> {
        self.hdr
            .and_then(|h| h.min_luminance)
            .or_else(|| self.display_parameters?.min_luminance)
    }

    /// A DisplayID section in an extension block, from byte 1: version,
    /// payload length, product type, extension count, the data blocks
    /// (tag, revision, length, payload), its own checksum.
    fn read_displayid(&mut self, block: &[u8]) {
        let len = usize::from(block[2]);
        let Some(section) = block[..BLOCK - 1].get(1..len + 6) else {
            return;
        };
        if section[0] >> 4 != 2 || !checksum_ok(section) {
            return;
        }
        let mut data = &section[4..4 + len];
        while let &[tag, _, n, ref rest @ ..] = data {
            let Some((payload, next)) = rest.split_at_checked(usize::from(n)) else {
                break;
            };
            if tag == DISPLAY_PARAMETERS {
                self.display_parameters = display_parameters(payload).or(self.display_parameters);
            }
            data = next;
        }
    }

    /// The data block collection of one CTA-861 extension block.
    fn read_cta(&mut self, block: &[u8]) {
        let end = usize::from(block[2]).min(BLOCK - 1);
        let mut at = 4;
        while at < end {
            let header = block[at];
            let len = usize::from(header & 0x1F);
            let Some(payload) = block.get(at + 1..at + 1 + len) else {
                break;
            };
            if header >> 5 == EXTENDED
                && let Some((&tag, data)) = payload.split_first()
            {
                self.read_extended(tag, data);
            }
            at += 1 + len;
        }
    }

    fn read_extended(&mut self, tag: u8, data: &[u8]) {
        match tag {
            VENDOR_VIDEO if data.len() >= 3 => {
                let oui = u32::from(data[0]) | u32::from(data[1]) << 8 | u32::from(data[2]) << 16;
                self.hdr10_plus |= oui == HDR10_PLUS_OUI;
                self.dolby_vision |= oui == DOLBY_OUI;
            }
            COLORIMETRY if !data.is_empty() => {
                self.colorimetry = Colorimetry {
                    bt2020_ycc: data[0] & 0x40 != 0,
                    bt2020_rgb: data[0] & 0x80 != 0,
                    dci_p3: data.get(1).is_some_and(|b| b & 0x80 != 0),
                };
            }
            HDR_STATIC if data.len() >= 2 => {
                let max = data
                    .get(2)
                    .filter(|&&cv| cv != 0)
                    .map(|&cv| max_luminance(cv));
                self.hdr = Some(HdrStatic {
                    eotfs: Eotfs(data[0] & 0x3F),
                    max_luminance: max,
                    max_frame_average: data
                        .get(3)
                        .filter(|&&cv| cv != 0)
                        .map(|&cv| max_luminance(cv)),
                    min_luminance: max.zip(data.get(4)).map(|(m, &cv)| min_luminance(m, cv)),
                });
            }
            _ => {}
        }
    }
}

fn checksum_ok(block: &[u8]) -> bool {
    block.iter().fold(0u8, |sum, &b| sum.wrapping_add(b)) == 0
}

/// DisplayID 2.0's Display Parameters payload (29 bytes): coordinates from
/// byte 9, 12-bit x then y in 3 bytes; luminances from byte 21, binary16
/// little endian. Feature byte 8, bit 6: the coordinates are CIE 1976 u'v'.
fn display_parameters(p: &[u8]) -> Option<DisplayParameters> {
    let p = p.get(..29)?;
    let ucs = p[8] & 0x40 != 0;
    let point = |at: usize| {
        let x = u16::from(p[at]) | u16::from(p[at + 1] & 0x0F) << 8;
        let y = u16::from(p[at + 1] >> 4) | u16::from(p[at + 2]) << 4;
        let (a, b) = (f64::from(x) / 4096.0, f64::from(y) / 4096.0);
        if !ucs {
            return Some(xy(a, b));
        }
        let d = 6.0 * a - 16.0 * b + 12.0;
        (d > 0.0).then(|| xy(9.0 * a / d, 4.0 * b / d))
    };
    let luminance = |at: usize| {
        let l = crate::half::to_f64(u16::from_le_bytes([p[at], p[at + 1]]));
        (l.is_finite() && l.is_sign_positive()).then_some(l)
    };
    let max = |at: usize| luminance(at).filter(|&l| l > 0.0);
    let chromaticities = match [9, 12, 15, 18].map(point) {
        [Some(red), Some(green), Some(blue), Some(white)] => Some(Chromaticities {
            red,
            green,
            blue,
            white,
        }),
        _ => None,
    };
    Some(DisplayParameters {
        chromaticities,
        max_full: max(21),
        max_window: max(23),
        min_luminance: luminance(25),
    })
}

/// Byte 20, the video input definition: bits per colour of a digital input.
fn bits_per_color(input: u8) -> Option<u8> {
    if input & 0x80 == 0 {
        return None;
    }
    match (input >> 4) & 7 {
        depth @ 1..=6 => Some(4 + 2 * depth),
        _ => None,
    }
}

/// Bytes 25 to 34: each coordinate's high 8 bits, its low 2 in byte 25 or 26.
fn chromaticities(b: &[u8]) -> Chromaticities {
    let coord = |high: usize, low: u8, shift: u8| {
        f64::from(u16::from(b[high]) << 2 | u16::from((low >> shift) & 3)) / 1024.0
    };
    let (rg, bw) = (b[25], b[26]);
    Chromaticities {
        red: xy(coord(27, rg, 6), coord(28, rg, 4)),
        green: xy(coord(29, rg, 2), coord(30, rg, 0)),
        blue: xy(coord(31, bw, 6), coord(32, bw, 4)),
        white: xy(coord(33, bw, 2), coord(34, bw, 0)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Sets a block's checksum byte.
    fn seal(block: &mut [u8]) {
        let sum = block[..BLOCK - 1]
            .iter()
            .fold(0u8, |s, &b| s.wrapping_add(b));
        block[BLOCK - 1] = 0u8.wrapping_sub(sum);
    }

    /// A 10-bit HDR monitor: "DEL", BT.2020-ish primaries, a CTA block with
    /// HDR static metadata, colorimetry and HDR10+.
    fn sample() -> alloc::vec::Vec<u8> {
        with_cta(&[
            // HDR static metadata: SDR + PQ + HLG, type 1, max 1000-ish,
            // frame average 400-ish, min.
            &[EXTENDED << 5 | 6, HDR_STATIC, 0x0D, 0x01, 138, 96, 10],
            // Colorimetry: BT.2020 RGB and YCC, DCI-P3.
            &[EXTENDED << 5 | 3, COLORIMETRY, 0xC0, 0x80],
            // HDR10+: OUI 90-84-8B, application version 1.
            &[EXTENDED << 5 | 5, VENDOR_VIDEO, 0x8B, 0x84, 0x90, 0x01],
        ])
    }

    /// The sample's base block and a CTA block of `blocks`.
    fn with_cta(blocks: &[&[u8]]) -> alloc::vec::Vec<u8> {
        let mut edid = alloc::vec![0u8; 2 * BLOCK];
        edid[..8].copy_from_slice(&HEADER);
        // D=4, E=5, L=12: 00100 00101 01100.
        edid[8..10].copy_from_slice(&(0b00100_u16 << 10 | 0b00101 << 5 | 0b01100).to_be_bytes());
        edid[10..12].copy_from_slice(&0xA0B1u16.to_le_bytes());
        edid[18] = 1;
        edid[19] = 4;
        // Digital, 10 bits per colour, DisplayPort.
        edid[20] = 0x80 | 3 << 4 | 5;
        // Red (0.680, 0.320), green (0.265, 0.690), blue (0.150, 0.060),
        // white D65 (0.3127, 0.3290), in 1/1024.
        let coords: [u16; 8] = [6800, 3200, 2650, 6900, 1500, 600, 3127, 3290]
            .map(|v: u32| u16::try_from((v * 1024 + 5000) / 10_000).unwrap());
        let low = |i: usize| u8::try_from(coords[i] & 3).unwrap();
        edid[25] = low(0) << 6 | low(1) << 4 | low(2) << 2 | low(3);
        edid[26] = low(4) << 6 | low(5) << 4 | low(6) << 2 | low(7);
        for (i, c) in coords.iter().enumerate() {
            edid[27 + i] = u8::try_from(c >> 2).unwrap();
        }
        let name = b"\0\0\0\xFC\0HDR Monitor\n ";
        edid[54..72].copy_from_slice(name);
        edid[126] = 1;
        let cta = &mut edid[BLOCK..];
        cta[0] = CTA_TAG;
        cta[1] = 3;
        let mut at = 4;
        for b in blocks {
            cta[at..at + b.len()].copy_from_slice(b);
            at += b.len();
        }
        cta[2] = u8::try_from(at).unwrap();
        seal(&mut edid[..BLOCK]);
        seal(&mut edid[BLOCK..]);
        edid
    }

    #[test]
    fn a_monitors_colour_is_read() {
        let edid = Edid::parse(&sample()).unwrap();
        assert_eq!(&edid.manufacturer, b"DEL");
        assert_eq!(edid.product, 0xA0B1);
        assert_eq!(edid.name.as_deref(), Some("HDR Monitor"));
        assert_eq!(edid.bits_per_color, Some(10));
        let c = edid.chromaticities;
        assert!(
            (c.red.x - 0.680).abs() < 1.0 / 1024.0 && (c.white.y - 0.3290).abs() < 1.0 / 1024.0
        );
        let hdr = edid.hdr.unwrap();
        assert!(hdr.eotfs.sdr() && hdr.eotfs.pq() && hdr.eotfs.hlg() && !hdr.eotfs.hdr_gamma());
        let max = hdr.max_luminance.unwrap();
        assert!(
            (max - max_luminance(138)).abs() < 1e-9 && (990.0..1010.0).contains(&max),
            "{max}"
        );
        assert!((hdr.max_frame_average.unwrap() - max_luminance(96)).abs() < 1e-9);
        assert!((hdr.min_luminance.unwrap() - min_luminance(max, 10)).abs() < 1e-12);
        assert_eq!(
            edid.colorimetry,
            Colorimetry {
                bt2020_rgb: true,
                bt2020_ycc: true,
                dci_p3: true
            }
        );
        assert!(edid.hdr10_plus && !edid.dolby_vision);
    }

    #[test]
    fn cta_861_3_luminance_codes() {
        assert_eq!(max_luminance(0), 50.0);
        assert!((max_luminance(32) - 100.0).abs() < 1e-12);
        assert!((min_luminance(1000.0, 255) - 10.0).abs() < 1e-12);
    }

    #[test]
    fn a_broken_block_is_refused_or_passed_over() {
        let mut edid = sample();
        edid[BLOCK + 10] ^= 0xFF;
        let read = Edid::parse(&edid).unwrap();
        assert!(read.hdr.is_none(), "the bad extension is skipped");
        edid[30] ^= 1;
        assert!(Edid::parse(&edid).is_none());
        assert!(Edid::parse(&edid[..64]).is_none());
    }

    #[test]
    fn hdr_static_bytes_absent_or_zero() {
        let hdr = |data: &[u8]| {
            let mut b = alloc::vec![
                EXTENDED << 5 | u8::try_from(data.len() + 1).unwrap(),
                HDR_STATIC
            ];
            b.extend_from_slice(data);
            Edid::parse(&with_cta(&[&b])).unwrap().hdr.unwrap()
        };
        // Only the EOTFs and descriptors: no luminance.
        let h = hdr(&[0x05, 0x01]);
        assert_eq!(
            (h.max_luminance, h.max_frame_average, h.min_luminance),
            (None, None, None)
        );
        // A max, no min byte: the min is absent, not 0.
        let h = hdr(&[0x05, 0x01, 97, 90]);
        assert_eq!(h.max_luminance, Some(max_luminance(97)));
        assert_eq!(h.max_frame_average, Some(max_luminance(90)));
        assert_eq!(h.min_luminance, None);
        // A min byte of 0 (the ASUS XG27UCG and Samsung S28AG70 say so):
        // true black.
        assert_eq!(hdr(&[0x05, 0x01, 97, 90, 0]).min_luminance, Some(0.0));
        // Max and frame-average codes of 0 are not given; the min goes with
        // the max.
        let h = hdr(&[0x05, 0x01, 0, 0, 10]);
        assert_eq!(
            (h.max_luminance, h.max_frame_average, h.min_luminance),
            (None, None, None)
        );
    }

    /// A DisplayID 2.0 extension block holding `blocks`.
    fn displayid(blocks: &[u8]) -> [u8; BLOCK] {
        let mut ext = [0u8; BLOCK];
        ext[0] = DISPLAYID_TAG;
        let len = blocks.len();
        ext[1..5].copy_from_slice(&[0x20, u8::try_from(len).unwrap(), 0, 0]);
        ext[5..5 + len].copy_from_slice(blocks);
        let sum = ext[1..5 + len].iter().fold(0u8, |s, &b| s.wrapping_add(b));
        ext[5 + len] = 0u8.wrapping_sub(sum);
        seal(&mut ext);
        ext
    }

    /// Seals a DisplayID section where its length byte says it ends, then
    /// the block.
    fn reseal(ext: &mut [u8; BLOCK]) {
        let end = 5 + usize::from(ext[2]);
        if end < BLOCK - 1 {
            ext[end] = 0;
            let sum = ext[1..=end].iter().fold(0u8, |s, &b| s.wrapping_add(b));
            ext[end] = 0u8.wrapping_sub(sum);
        }
        seal(ext);
    }

    /// Display Parameters: 60.0 x 33.8 mm, 3840x2160, the sample's
    /// primaries and D65 in 1/4096, max 600 cd/m² full screen, 1000 on a
    /// 10% window, min 0x2A66 (0.049988), gamma 2.2; checked against
    /// edid-decode.
    const PARAMETERS: [u8; 32] = [
        0x21, 0x00, 0x1D, 0x58, 0x02, 0x52, 0x01, 0x00, 0x0F, 0x70, 0x08, 0x00, 0xE1, 0xFA, 0x51,
        0x3D, 0xA4, 0xB0, 0x66, 0x62, 0x0F, 0x01, 0x45, 0x54, 0xB0, 0x60, 0xD0, 0x63, 0x66, 0x2A,
        0x00, 0x78,
    ];

    /// The sample's base block, its CTA block if `cta`, and `ext`.
    fn with_ext(cta: bool, ext: &[u8; BLOCK]) -> alloc::vec::Vec<u8> {
        let mut edid = if cta {
            sample()
        } else {
            sample()[..BLOCK].to_vec()
        };
        edid[126] += 1;
        seal(&mut edid[..BLOCK]);
        edid.extend_from_slice(ext);
        edid
    }

    #[test]
    fn displayid_display_parameters_are_read() {
        let edid = Edid::parse(&with_ext(false, &displayid(&PARAMETERS))).unwrap();
        let p = edid.display_parameters.unwrap();
        let c = p.chromaticities.unwrap();
        assert_eq!((c.red.x, c.red.y), (2785.0 / 4096.0, 1311.0 / 4096.0));
        assert_eq!((c.white.x, c.white.y), (1281.0 / 4096.0, 1348.0 / 4096.0));
        assert_eq!((p.max_full, p.max_window), (Some(600.0), Some(1000.0)));
        assert_eq!(p.min_luminance, Some(crate::half::to_f64(0x2A66)));
        // No CTA block: DisplayID's figures stand in; the base block's
        // primaries stay.
        assert_eq!(edid.peak_luminance(), Some(1000.0));
        assert_eq!(edid.frame_average_luminance(), Some(600.0));
        assert_eq!(edid.black_luminance(), p.min_luminance);
        assert!((edid.chromaticities.red.x - 0.680).abs() < 1.0 / 1024.0);
        // A CTA block's figures come first.
        let edid = Edid::parse(&with_ext(true, &displayid(&PARAMETERS))).unwrap();
        let hdr = edid.hdr.unwrap();
        assert_eq!(edid.peak_luminance(), hdr.max_luminance);
        assert_eq!(edid.frame_average_luminance(), hdr.max_frame_average);
        assert_eq!(edid.black_luminance(), hdr.min_luminance);
        assert!(edid.display_parameters.is_some());
    }

    #[test]
    fn displayid_u_v_and_unset_figures() {
        let mut block = PARAMETERS;
        // CIE 1976 u'v': D65 is (0.1978, 0.4683).
        block[11] = 0x40;
        let (u, v) = (810u16, 1918u16);
        block[21..24].copy_from_slice(&[
            u8::try_from(u & 0xFF).unwrap(),
            u8::try_from(u >> 8 | (v & 0xF) << 4).unwrap(),
            u8::try_from(v >> 4).unwrap(),
        ]);
        // Max 0 and a negative min: not given.
        block[24..26].copy_from_slice(&[0, 0]);
        block[28..30].copy_from_slice(&[0x66, 0xAA]);
        let p = Edid::parse(&with_ext(false, &displayid(&block)))
            .unwrap()
            .display_parameters
            .unwrap();
        let w = p.chromaticities.unwrap().white;
        assert!(
            (w.x - 0.3127).abs() < 1e-3 && (w.y - 0.3290).abs() < 1e-3,
            "{w:?}"
        );
        assert_eq!((p.max_full, p.max_window), (None, Some(1000.0)));
        assert_eq!(p.min_luminance, None);
    }

    #[test]
    fn displayid_1_x_and_broken_sections_are_passed_over() {
        // DisplayID 1.2 (the ASUS XG27UCG's: timings only); 0x21 is not
        // Display Parameters there.
        let mut ext = displayid(&PARAMETERS);
        ext[1] = 0x12;
        reseal(&mut ext);
        assert!(
            Edid::parse(&with_ext(false, &ext))
                .unwrap()
                .display_parameters
                .is_none()
        );
        // A bad section checksum.
        let mut ext = displayid(&PARAMETERS);
        ext[5 + PARAMETERS.len()] ^= 1;
        seal(&mut ext);
        assert!(
            Edid::parse(&with_ext(false, &ext))
                .unwrap()
                .display_parameters
                .is_none()
        );
        // Too short a payload.
        let mut ext = displayid(&PARAMETERS[..31]);
        ext[7] = 28;
        reseal(&mut ext);
        assert!(
            Edid::parse(&with_ext(false, &ext))
                .unwrap()
                .display_parameters
                .is_none()
        );
        // Every section and data block length, every truncation: no panic.
        for len in 0..=255u8 {
            for at in [2, 7] {
                let mut ext = displayid(&PARAMETERS);
                ext[at] = len;
                reseal(&mut ext);
                let edid = with_ext(true, &ext);
                for end in [0, BLOCK, 2 * BLOCK, 3 * BLOCK - 1, 3 * BLOCK] {
                    let _ = Edid::parse(&edid[..end]);
                }
                let read = Edid::parse(&edid).unwrap();
                assert!(read.hdr.is_some());
                if len == 29 && at == 7 {
                    assert!(read.display_parameters.is_some());
                }
            }
        }
    }
}

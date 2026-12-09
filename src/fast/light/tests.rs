use super::*;
use crate::chroma::{ChromaLocation, Upsample};
use crate::cicp::{Cicp, ColourPrimaries, MatrixCoefficients, TransferCharacteristics};
use crate::convert;
use crate::fast::tests::noise;
use crate::quant::BitDepth;

use ColourPrimaries as P;
use MatrixCoefficients as M;
use TransferCharacteristics as T;

fn format(
    primaries: ColourPrimaries,
    transfer: TransferCharacteristics,
    matrix: MatrixCoefficients,
    full: bool,
    bits: u8,
    chroma: ChromaFormat,
    location: ChromaLocation,
) -> Format {
    Format {
        cicp: Cicp {
            primaries,
            transfer,
            matrix,
            full_range: full,
        },
        depth: BitDepth::new(bits).unwrap(),
        chroma,
        location,
    }
}

fn rgb(
    primaries: ColourPrimaries,
    transfer: TransferCharacteristics,
    full: bool,
    bits: u8,
) -> Format {
    format(
        primaries,
        transfer,
        M::Identity,
        full,
        bits,
        ChromaFormat::Yuv444,
        ChromaLocation::Left,
    )
}

fn ycc(
    primaries: ColourPrimaries,
    transfer: TransferCharacteristics,
    matrix: MatrixCoefficients,
    bits: u8,
    chroma: ChromaFormat,
    location: ChromaLocation,
) -> Format {
    format(primaries, transfer, matrix, false, bits, chroma, location)
}

fn hdr10(chroma: ChromaFormat) -> Format {
    ycc(
        P::Bt2020,
        T::Pq,
        M::Bt2020Ncl,
        10,
        chroma,
        ChromaLocation::TopLeft,
    )
}

fn hlg(chroma: ChromaFormat) -> Format {
    ycc(
        P::Bt2020,
        T::Hlg,
        M::Bt2020Ncl,
        10,
        chroma,
        ChromaLocation::TopLeft,
    )
}

fn sdr(bits: u8, chroma: ChromaFormat) -> Format {
    ycc(
        P::Bt709,
        T::Bt709,
        M::Bt709,
        bits,
        chroma,
        ChromaLocation::Left,
    )
}

fn tone_mapped() -> Options {
    Options {
        tone_map: ToneMap::Bt2390 {
            source_black: 0.0,
            source_peak: 1000.0,
        },
        luminance: Luminance {
            sdr_white: 100.0,
            ..Luminance::default()
        },
        ..Options::default()
    }
}

fn dim_hlg() -> Options {
    Options {
        luminance: Luminance {
            hlg_peak: 200.0,
            ..Luminance::default()
        },
        ..Options::default()
    }
}

/// A smooth image with edges, like photographs: gradients, a few flat
/// patches, some noise (fixed seed), coded through the reference from
/// sRGB.
fn natural(w: usize, h: usize, to: Format, seed: u32) -> Image {
    let srgb = rgb(P::Bt709, T::Srgb, true, 8);
    let mut img = Image::new(w, h, ChromaFormat::Yuv444, srgb.depth).unwrap();
    let mut s = seed;
    for y in 0..h {
        for x in 0..w {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            #[allow(clippy::cast_precision_loss, reason = "small")]
            let (fx, fy) = (x as f64 / w as f64, y as f64 / h as f64);
            let jitter = f64::from((s >> 24) % 7) - 3.0;
            let patch = (x / 16 + y / 16) % 5 == 0;
            let v = |a: f64| {
                #[allow(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "clamped"
                )]
                let c = (a * 255.0 + jitter).clamp(0.0, 255.0) as u16;
                c
            };
            let (r, g, b) = if patch {
                (v(0.8), v(0.3), v(0.2))
            } else {
                (
                    v(fx),
                    v(0.5 + 0.5 * libm::sin(6.0 * fy + 3.0 * fx)),
                    v(fy * fy),
                )
            };
            let i = y * w + x;
            (img.planes[0][i], img.planes[1][i], img.planes[2][i]) = (g, b, r);
        }
    }
    if to == srgb {
        return img;
    }
    convert::convert(&img, &srgb, &to, &Options::default()).unwrap()
}

/// `p` gives the reference's image, also with every result from the
/// reference's fallback.
fn same(p: &LightPipeline, img: &Image, from: Format, to: Format, options: &Options) -> usize {
    let want = convert::convert(img, &from, &to, options).unwrap();
    let (got, fallbacks) = p.run_counting(img, false).unwrap();
    assert_eq!(got, want, "{from:?} -> {to:?} {options:?}");
    let (forced, _) = p.run_counting(img, true).unwrap();
    assert_eq!(forced, want, "forced: {from:?} -> {to:?}");
    fallbacks
}

#[test]
fn encode_tables_give_the_reference_codes() {
    let lum = Luminance::default();
    for t in [
        T::Pq,
        T::Srgb,
        T::Bt709,
        T::Gamma22,
        T::Linear,
        T::Log100,
        T::Iec61966_2_4,
        T::Smpte428,
        T::Hlg,
    ] {
        for (bits, full) in [(8, true), (10, false), (12, true)] {
            let f = rgb(P::Bt2020, t, full, bits);
            let colour = f.cicp.resolve().unwrap();
            let luma = colour.primaries.luminance();
            // HLG: scene light to code.
            let (table, reference): (EncodeTable, Box<dyn Fn(f64) -> u16>) = if t == T::Hlg {
                (
                    EncodeTable::hlg_scene(f.depth, colour.range),
                    Box::new(move |s: f64| {
                        quant::quantize(Curve::Hlg.encode(s), f.depth, colour.range, Signal::Luma)
                    }),
                )
            } else {
                (
                    EncodeTable::new(&colour, f.depth, &lum).unwrap(),
                    Box::new(move |l: f64| {
                        quant::quantize(
                            hdr::from_nits(colour.curve, [l; 3], &lum, luma)[0],
                            f.depth,
                            colour.range,
                            Signal::Luma,
                        )
                    }),
                )
            };
            // Every threshold and its neighbours: where a monotonicity
            // failure would show.
            for th in table.edges() {
                for l in [
                    th.next_down().next_down(),
                    th.next_down(),
                    th,
                    th.next_up(),
                    th.next_up().next_up(),
                ] {
                    assert_eq!(table.code(l), reference(l), "{t:?} {bits} {l:e}");
                    if let Some(c) = table.decided(l) {
                        assert_eq!(c, reference(l), "{t:?} {bits} {l:e}");
                    }
                }
            }
            // And light from black past HDR peaks, log-spaced, negative too.
            let mut s = 1u64;
            for _ in 0..20_000 {
                s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                #[allow(clippy::cast_precision_loss, reason = "a random fraction")]
                let u = (s >> 11) as f64 / (1u64 << 53) as f64;
                let l = libm::exp10(-7.0 + 12.0 * u) * if s & 1 == 0 { 1.0 } else { -0.01 };
                assert_eq!(table.code(l), reference(l), "{t:?} {bits} {l:e}");
            }
            for l in [
                0.0,
                -0.0,
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::NAN,
                f64::MAX,
                f64::MIN_POSITIVE,
            ] {
                assert_eq!(table.code(l), reference(l), "{t:?} {bits} {l:e}");
            }
        }
    }
    let hlg = rgb(P::Bt2020, T::Hlg, false, 10);
    assert!(EncodeTable::new(&hlg.cicp.resolve().unwrap(), hlg.depth, &lum).is_err());
}

/// Random inputs, log-spaced and negative, and the breakpoints'
/// neighbourhoods.
fn probes(end: f64) -> Vec<f64> {
    let mut v = Vec::new();
    let mut s = 7u64;
    for _ in 0..200_000 {
        s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        #[allow(clippy::cast_precision_loss, reason = "a random fraction")]
        let u = (s >> 11) as f64 / (1u64 << 53) as f64;
        let x = end * libm::exp2(-40.0 * u);
        v.push(if s.is_multiple_of(4) { -x } else { x });
    }
    for e in -40..=libm::ilogb(end) {
        for k in 0..128 {
            let x = libm::exp2(f64::from(e)) * (1.0 + f64::from(k) / 128.0);
            v.extend([x.next_down(), x, x.next_up(), x * (1.0 + 1e-7)]);
        }
    }
    v.extend([0.0, -0.0, 1e-300, end * 0.999_999, end, -end, f64::NAN]);
    v
}

#[test]
fn brackets_hold_the_reference() {
    let curves = [
        T::Pq,
        T::Srgb,
        T::Bt709,
        T::Gamma22,
        T::Gamma28,
        T::Linear,
        T::Log100,
        T::Log316,
        T::Iec61966_2_4,
        T::Bt1361,
        T::Smpte240,
        T::Smpte428,
        T::Hlg,
    ];
    for t in curves {
        for lum in [
            Luminance::default(),
            Luminance {
                sdr_white: 100.0,
                hlg_peak: 400.0,
                pq_peak: 1000.0,
            },
        ] {
            let colour = rgb(P::Bt2020, t, true, 10).cicp.resolve().unwrap();
            let luma = colour.primaries.luminance();
            let curve = colour.curve;
            let (dec, enc) = (
                decoder(&colour, &lum).unwrap(),
                encoder(&colour, &lum).unwrap(),
            );
            let to_light = |v: f64| {
                if curve == Curve::Hlg {
                    curve.decode(v)
                } else {
                    hdr::to_nits(curve, [v; 3], &lum, luma)[0]
                }
            };
            let to_signal = |l: f64| {
                if curve == Curve::Hlg {
                    curve.encode(l)
                } else {
                    hdr::from_nits(curve, [l; 3], &lum, luma)[0]
                }
            };
            for (table, f, end, nominal) in [
                (&dec, &to_light as &dyn Fn(f64) -> f64, 4.0, 1.0),
                if curve == Curve::Hlg {
                    (&enc, &to_signal, 16.0, 1.0)
                } else {
                    (
                        &enc,
                        &to_signal,
                        hdr::peak(curve, &lum),
                        hdr::peak(curve, &lum),
                    )
                },
            ] {
                let (mut width, mut count, mut missing) = (0.0, 0.0, 0);
                for x in probes(end) {
                    let want = f(x);
                    if !want.is_finite() || x.is_nan() || x.abs() >= end {
                        continue;
                    }
                    // Where the table has none, the curve's own values; over
                    // an interval, its ends' within one formula.
                    if let Some((lo, hi)) = table.point(x) {
                        assert!(lo <= want && want <= hi, "{t:?} {x:e}: point");
                    }
                    if matches!(table.eval, Eval::ToSignal(..)) {
                        let (a, b) = (x - 1e-6 * x.abs(), x + 1e-6 * x.abs());
                        if let Some((lo, hi)) = table.span(a, b) {
                            for y in [a, x, b] {
                                let v = f(y);
                                assert!(lo <= v && v <= hi, "{t:?} {y:e}: {v:e} not in span");
                            }
                        }
                    }
                    match table.bracket.get(x) {
                        Some((lo, hi)) => {
                            assert!(
                                lo <= want && want <= hi,
                                "{t:?} {x:e}: {want:e} not in {lo:e}..{hi:e}"
                            );
                            if x.abs() <= nominal && x.abs() >= nominal / 1024.0 {
                                width += (hi - lo) / (want.abs() + 1e-3 * f(nominal).abs());
                                count += 1.0;
                            }
                        }
                        None => missing += 1,
                    }
                }
                // Bounds almost everywhere, and tight.
                eprintln!(
                    "{t:?} {nominal}: width {:e}, {missing} without",
                    width / count
                );
                assert!(missing < 2000, "{t:?}: {missing} without bounds");
                assert!(width / count < 1e-4, "{t:?}: {}", width / count);
            }
        }
    }
}

#[test]
fn rgb_through_light_is_the_reference_bit_for_bit() {
    let pq_rgb = rgb(P::Bt2020, T::Pq, false, 10);
    let cases = [
        // SDR textures into an HDR10 swapchain (and its 8-bit form).
        (
            rgb(P::Bt709, T::Srgb, true, 8),
            rgb(P::Bt2020, T::Pq, true, 10),
            Options::default(),
        ),
        (rgb(P::Bt709, T::Srgb, true, 8), pq_rgb, Options::default()),
        // Wide gamut down to sRGB: clipped, white adapted.
        (
            rgb(P::Smpte432, T::Srgb, true, 10),
            rgb(P::Bt709, T::Srgb, true, 8),
            Options::default(),
        ),
        (
            rgb(P::Smpte431, T::Smpte428, true, 12),
            rgb(P::Bt709, T::Bt709, false, 10),
            Options::default(),
        ),
        // HDR10 to SDR, tone mapped.
        (pq_rgb, rgb(P::Bt709, T::Srgb, true, 8), tone_mapped()),
        // Only the curve changes.
        (
            rgb(P::Bt709, T::Bt709, false, 10),
            rgb(P::Bt709, T::Srgb, true, 10),
            Options::default(),
        ),
        // HLG on either side.
        (
            rgb(P::Bt2020, T::Hlg, false, 10),
            rgb(P::Bt709, T::Srgb, true, 8),
            Options::default(),
        ),
        (
            rgb(P::Bt709, T::Srgb, true, 8),
            rgb(P::Bt2020, T::Hlg, false, 10),
            Options::default(),
        ),
        (pq_rgb, rgb(P::Bt2020, T::Hlg, true, 12), Options::default()),
        // Out of gamut kept: negative light into an extended curve.
        (
            rgb(P::Bt2020, T::Srgb, true, 10),
            rgb(P::Bt709, T::Iec61966_2_4, false, 10),
            Options {
                gamut: Gamut::Keep,
                ..Options::default()
            },
        ),
    ];
    for (from, to, options) in cases {
        let p = LightPipeline::new(&from, &to, &options).unwrap();
        for (w, h, seed) in [(37, 23, 4), (64, 64, 9)] {
            let img = noise(w, h, from.chroma, from.depth, seed);
            same(&p, &img, from, to, &options);
        }
        // Every code on every channel.
        let max = from.depth.max();
        let mut ramp =
            Image::new(usize::from(max) + 1, 1, ChromaFormat::Yuv444, from.depth).unwrap();
        let all: Vec<u16> = (0..=max).collect();
        ramp.planes = [all.clone(), all.iter().rev().copied().collect(), all];
        same(&p, &ramp, from, to, &options);
    }
    let same_light = rgb(P::Bt709, T::Srgb, true, 8);
    assert!(LightPipeline::new(&same_light, &same_light, &Options::default()).is_err());
}

#[allow(clippy::too_many_lines, reason = "a table of cases")]
#[test]
fn ycbcr_targets_and_sources_are_the_reference_bit_for_bit() {
    use ChromaFormat::{Monochrome, Yuv420, Yuv422, Yuv440, Yuv444};
    let srgb8 = rgb(P::Bt709, T::Srgb, true, 8);
    let full_hdr10 = Format {
        cicp: Cicp {
            full_range: true,
            ..Cicp::HDR10
        },
        ..hdr10(Yuv420)
    };
    let ycgco = ycc(
        P::Bt709,
        T::Bt709,
        M::YCgCo,
        10,
        Yuv444,
        ChromaLocation::Left,
    );
    let cases = [
        // The encoder case: SDR to HDR10, every chroma format.
        (srgb8, hdr10(Yuv420), Options::default()),
        (srgb8, hdr10(Yuv422), Options::default()),
        (srgb8, hdr10(Yuv444), Options::default()),
        (srgb8, hdr10(Yuv440), Options::default()),
        (srgb8, hdr10(Monochrome), Options::default()),
        (srgb8, full_hdr10, Options::default()),
        (srgb8, hlg(Yuv420), Options::default()),
        (sdr(8, Yuv420), hdr10(Yuv420), Options::default()),
        (sdr(10, Yuv422), hlg(Yuv422), Options::default()),
        (
            sdr(8, Yuv420),
            rgb(P::Bt2020, T::Pq, false, 10),
            Options::default(),
        ),
        // HDR to SDR, clipped and tone mapped.
        (hdr10(Yuv420), sdr(8, Yuv420), Options::default()),
        (hdr10(Yuv420), sdr(10, Yuv444), tone_mapped()),
        (hdr10(Yuv420), srgb8, tone_mapped()),
        (hlg(Yuv420), sdr(8, Yuv420), Options::default()),
        (hlg(Yuv420), hdr10(Yuv420), Options::default()),
        (hdr10(Yuv444), hlg(Yuv420), Options::default()),
        (hlg(Yuv422), rgb(P::Bt709, T::Srgb, true, 8), tone_mapped()),
        // 12 and 16 bits (past the code tables: bounds on both sides).
        (
            ycc(
                P::Bt2020,
                T::Pq,
                M::Bt2020Ncl,
                12,
                Yuv420,
                ChromaLocation::TopLeft,
            ),
            sdr(10, Yuv422),
            Options::default(),
        ),
        (
            srgb8,
            format(
                P::Bt2020,
                T::Pq,
                M::Bt2020Ncl,
                true,
                12,
                Yuv422,
                ChromaLocation::Left,
            ),
            Options::default(),
        ),
        (srgb8, rgb(P::Bt2020, T::Pq, false, 16), Options::default()),
        (
            rgb(P::Bt2020, T::Hlg, true, 16),
            sdr(8, Yuv420),
            Options::default(),
        ),
        // Dim HLG displays: system gamma below 1 (the gain falls with
        // luminance), and HLG from light kept out of gamut.
        (hlg(Yuv420), sdr(8, Yuv420), dim_hlg()),
        (srgb8, hlg(Yuv420), dim_hlg()),
        (rgb(P::Bt2020, T::Hlg, false, 10), srgb8, dim_hlg()),
        (
            rgb(P::Smpte432, T::Srgb, true, 10),
            hlg(Yuv444),
            Options {
                gamut: Gamut::Keep,
                adaptation: crate::primaries::Adaptation::None,
                ..Options::default()
            },
        ),
        // Other matrices, monochrome and deep sources.
        (ycgco, hdr10(Yuv420), Options::default()),
        (srgb8, ycgco, Options::default()),
        (sdr(8, Monochrome), hdr10(Yuv420), Options::default()),
        (
            rgb(P::Bt709, T::Srgb, true, 16),
            hdr10(Yuv420),
            Options::default(),
        ),
        (
            rgb(P::Smpte432, T::Srgb, true, 10),
            sdr(10, Yuv420),
            Options {
                upsample: Upsample::Nearest,
                ..Options::default()
            },
        ),
        (
            sdr(10, Yuv420),
            rgb(P::Bt709, T::Srgb, true, 16),
            Options {
                upsample: Upsample::Nearest,
                ..Options::default()
            },
        ),
        (
            hdr10(Yuv420),
            ycc(
                P::Bt709,
                T::Iec61966_2_4,
                M::Bt709,
                10,
                Yuv420,
                ChromaLocation::Center,
            ),
            Options {
                gamut: Gamut::Keep,
                ..Options::default()
            },
        ),
    ];
    for (from, to, options) in cases {
        let p = LightPipeline::new(&from, &to, &options).unwrap();
        for (w, h, seed) in [(37, 23, 4), (16, 9, 11), (1, 1, 2), (2, 3, 5)] {
            let img = noise(w, h, from.chroma, from.depth, seed);
            same(&p, &img, from, to, &options);
            let img = natural(w, h, from, seed);
            same(&p, &img, from, to, &options);
        }
    }
}

#[test]
fn every_location_and_range() {
    use ChromaFormat::{Yuv420, Yuv422, Yuv440};
    let src = sdr(8, Yuv420);
    for chroma in [Yuv420, Yuv422, Yuv440] {
        for location in ChromaLocation::ALL {
            for full in [false, true] {
                for t in [T::Pq, T::Hlg] {
                    let to = format(P::Bt2020, t, M::Bt2020Ncl, full, 10, chroma, location);
                    let from = Format { location, ..src };
                    let p = LightPipeline::new(&from, &to, &Options::default()).unwrap();
                    let img = natural(33, 19, from, 3);
                    same(&p, &img, from, to, &Options::default());
                    let back = LightPipeline::new(&to, &from, &Options::default()).unwrap();
                    let img = noise(33, 19, to.chroma, to.depth, 8);
                    same(&back, &img, to, from, &Options::default());
                }
            }
        }
    }
}

#[test]
fn edge_codes() {
    // Foot- and headroom, the extremes of every plane, in all
    // combinations.
    let from = sdr(10, ChromaFormat::Yuv444);
    let edges = [
        0, 1, 4, 63, 64, 65, 511, 512, 513, 939, 940, 941, 959, 960, 961, 1022, 1023,
    ];
    let n = edges.len();
    let mut img = Image::new(n * n, n, ChromaFormat::Yuv444, from.depth).unwrap();
    for (a, &y) in edges.iter().enumerate() {
        for (b, &u) in edges.iter().enumerate() {
            for (c, &v) in edges.iter().enumerate() {
                let i = c * n * n + a * n + b;
                (img.planes[0][i], img.planes[1][i], img.planes[2][i]) = (y, u, v);
            }
        }
    }
    for (to, options) in [
        (hdr10(ChromaFormat::Yuv444), Options::default()),
        (hdr10(ChromaFormat::Yuv420), Options::default()),
        (hlg(ChromaFormat::Yuv444), Options::default()),
        (rgb(P::Bt709, T::Srgb, true, 8), Options::default()),
        (
            rgb(P::Bt709, T::Iec61966_2_4, false, 10),
            Options {
                gamut: Gamut::Keep,
                ..Options::default()
            },
        ),
    ] {
        let p = LightPipeline::new(&from, &to, &options).unwrap();
        same(&p, &img, from, to, &options);
        let back = LightPipeline::new(&to, &from, &options).unwrap();
        let img = noise(n * n, n, to.chroma, to.depth, 1);
        same(&back, &img, to, from, &options);
    }
}

#[test]
fn eight_bit_rgb_strided() {
    // Every 5th code per channel: 52^3 colours.
    let from = rgb(P::Bt709, T::Srgb, true, 8);
    let codes: Vec<u16> = (0..=255).step_by(5).collect();
    let n = codes.len();
    let mut img = Image::new(n * n, n, ChromaFormat::Yuv444, from.depth).unwrap();
    for (a, &r) in codes.iter().enumerate() {
        for (b, &g) in codes.iter().enumerate() {
            for (c, &bl) in codes.iter().enumerate() {
                let i = a * n * n + b * n + c;
                (img.planes[0][i], img.planes[1][i], img.planes[2][i]) = (g, bl, r);
            }
        }
    }
    for to in [
        hdr10(ChromaFormat::Yuv444),
        hdr10(ChromaFormat::Yuv420),
        hlg(ChromaFormat::Yuv420),
    ] {
        let p = LightPipeline::new(&from, &to, &Options::default()).unwrap();
        let fallbacks = same(&p, &img, from, to, &Options::default());
        assert!(fallbacks * 50 < img.planes[0].len(), "{fallbacks}");
    }
}

#[test]
fn refuses_what_isnt_linear() {
    let from = rgb(P::Bt709, T::Srgb, true, 8);
    let cl = ycc(
        P::Bt2020,
        T::Pq,
        M::Bt2020Cl,
        10,
        ChromaFormat::Yuv444,
        ChromaLocation::Left,
    );
    let ictcp = ycc(
        P::Bt2020,
        T::Pq,
        M::Ictcp,
        10,
        ChromaFormat::Yuv444,
        ChromaLocation::Left,
    );
    for f in [cl, ictcp] {
        assert!(LightPipeline::new(&from, &f, &Options::default()).is_err());
        assert!(LightPipeline::new(&f, &from, &Options::default()).is_err());
    }
}

#[test]
fn limited_ycgco_and_ydzdx_through_light() {
    // YCgCo's limited-range Cg, Co on luma's scale, and ST 2085 on X'Y'Z',
    // both ways, the reference bit for bit.
    let srgb = rgb(P::Bt709, T::Srgb, true, 8);
    let ycgco = ycc(
        P::Bt2020,
        T::Pq,
        M::YCgCo,
        10,
        ChromaFormat::Yuv420,
        ChromaLocation::Left,
    );
    let ydzdx = ycc(
        P::Smpte428,
        T::Pq,
        M::Smpte2085,
        12,
        ChromaFormat::Yuv444,
        ChromaLocation::Left,
    );
    let o = Options::default();
    for to in [ycgco, ydzdx] {
        let img = natural(64, 48, srgb, 7);
        let there = LightPipeline::new(&srgb, &to, &o).unwrap();
        same(&there, &img, srgb, to, &o);
        let coded = natural(64, 48, to, 7);
        let back = LightPipeline::new(&to, &srgb, &o).unwrap();
        same(&back, &coded, to, srgb, &o);
    }
    // IPT-C2 goes through light, YCgCo-R lifts codes: refused.
    for m in [M::IptC2, M::YCgCoRe] {
        let f = ycc(
            P::Bt2020,
            T::Pq,
            m,
            10,
            ChromaFormat::Yuv444,
            ChromaLocation::Left,
        );
        assert!(LightPipeline::new(&srgb, &f, &o).is_err());
    }
}

/// The cases of [`report`] and [`profile`]: name, source, target, options.
fn measured() -> Vec<(&'static str, Format, Format, Options)> {
    use ChromaFormat::{Yuv420, Yuv422, Yuv444};
    let srgb8 = rgb(P::Bt709, T::Srgb, true, 8);
    let pq10 = rgb(P::Bt2020, T::Pq, false, 10);
    let peak4000 = Options {
        tone_map: ToneMap::Bt2390 {
            source_black: 0.0,
            source_peak: 4000.0,
        },
        ..Options::default()
    };
    vec![
        (
            "sRGB 8 -> HDR10 4:2:0",
            srgb8,
            hdr10(Yuv420),
            Options::default(),
        ),
        (
            "sRGB 8 -> HDR10 4:4:4",
            srgb8,
            hdr10(Yuv444),
            Options::default(),
        ),
        ("sRGB 8 -> PQ RGB 10", srgb8, pq10, Options::default()),
        (
            "sRGB 8 -> HLG 4:2:0",
            srgb8,
            hlg(Yuv420),
            Options::default(),
        ),
        (
            "BT.709 8 4:2:0 -> HDR10 4:2:0",
            sdr(8, Yuv420),
            hdr10(Yuv420),
            Options::default(),
        ),
        (
            "BT.709 10 4:2:2 -> HLG 4:2:2",
            sdr(10, Yuv422),
            hlg(Yuv422),
            Options::default(),
        ),
        (
            "HDR10 4:2:0 -> BT.709 8 4:2:0",
            hdr10(Yuv420),
            sdr(8, Yuv420),
            Options::default(),
        ),
        (
            "HDR10 4:2:0 -> sRGB 8",
            hdr10(Yuv420),
            srgb8,
            Options::default(),
        ),
        (
            "HLG 4:2:0 -> HDR10 4:2:0",
            hlg(Yuv420),
            hdr10(Yuv420),
            Options::default(),
        ),
        (
            "HLG 4:2:0 -> BT.709 8 4:2:0",
            hlg(Yuv420),
            sdr(8, Yuv420),
            Options::default(),
        ),
        (
            "HDR10 4:2:0 -> BT.709 8 4:2:0 tm",
            hdr10(Yuv420),
            sdr(8, Yuv420),
            tone_mapped(),
        ),
        (
            "HDR10 4:2:0 -> sRGB 8 tm",
            hdr10(Yuv420),
            srgb8,
            tone_mapped(),
        ),
        ("PQ RGB 10 -> sRGB 8 tm", pq10, srgb8, tone_mapped()),
        (
            "PQ RGB 10 -> BT.709 8 4:2:0 tm",
            pq10,
            sdr(8, Yuv420),
            tone_mapped(),
        ),
        (
            "PQ RGB 10 -> BT.2020 RGB 10 tm",
            pq10,
            rgb(P::Bt2020, T::Bt2020_10, false, 10),
            tone_mapped(),
        ),
        (
            "HDR10 4:2:0 -> HLG 4:2:0 tm 4000",
            hdr10(Yuv420),
            hlg(Yuv420),
            peak4000,
        ),
    ]
}

/// Fallback rates and speed against the reference on 1080p frames:
/// `cargo test --release --lib fast::light::tests::report -- --ignored --nocapture`
/// (`KB_CASE` for one case).
#[test]
#[ignore = "a measurement"]
fn report() {
    use std::time::Instant;
    let only: Option<usize> = std::env::var("KB_CASE").ok().map(|v| v.parse().unwrap());
    let (w, h) = (1920, 1080);
    for (c, (name, from, to, options)) in measured().into_iter().enumerate() {
        if only.is_some_and(|o| o != c) {
            continue;
        }
        let p = LightPipeline::new(&from, &to, &options).unwrap();
        for (kind, img) in [
            ("natural", natural(w, h, from, 5)),
            ("noise", noise(w, h, from.chroma, from.depth, 5)),
        ] {
            let t0 = Instant::now();
            let want = convert::convert(&img, &from, &to, &options).unwrap();
            let t1 = Instant::now();
            // The best of three.
            let mut f = f64::INFINITY;
            let mut fallbacks = 0;
            for _ in 0..3 {
                let t1 = Instant::now();
                let (got, n) = p.run_counting(&img, false).unwrap();
                f = f.min(t1.elapsed().as_secs_f64());
                assert_eq!(got, want, "{name}");
                fallbacks = n;
            }
            let r = (t1 - t0).as_secs_f64();
            #[allow(clippy::cast_precision_loss, reason = "a rate")]
            let rate = fallbacks as f64 / (w * h) as f64;
            eprintln!(
                "{c:2} {name:34} {kind:7} fallback {:7.4} %  reference {:6.1} ms  light {:6.1} ms  x{:5.1}",
                100.0 * rate,
                1e3 * r,
                1e3 * f,
                r / f
            );
        }
    }
}

/// One case of [`measured`], the fast path only, for a profiler:
/// `KB_CASE`, `KB_ITER` runs.
#[test]
#[ignore = "a measurement"]
fn profile() {
    let case: usize = std::env::var("KB_CASE").map_or(0, |v| v.parse().unwrap());
    let iter: usize = std::env::var("KB_ITER").map_or(20, |v| v.parse().unwrap());
    let (_, from, to, options) = measured()[case];
    let p = LightPipeline::new(&from, &to, &options).unwrap();
    let img = noise(1920, 1080, from.chroma, from.depth, 5);
    for _ in 0..iter {
        std::hint::black_box(p.run(&img).unwrap());
    }
}

/// Every 8-bit sRGB colour into HDR10 (4:4:4 and 4:2:0, the 4:2:0 frame
/// pairing neighbouring colours) and HLG, and back from HDR10 4:4:4 with
/// every 8-bit-spaced code, clipped and tone mapped: `cargo test --release --lib
/// fast::light::tests::every_8_bit_colour -- --ignored`.
#[test]
#[ignore = "minutes in a debug build"]
fn every_8_bit_colour() {
    use ChromaFormat::{Yuv420, Yuv444};
    let from = rgb(P::Bt709, T::Srgb, true, 8);
    let mut img = Image::new(4096, 4096, Yuv444, from.depth).unwrap();
    for i in 0..1 << 24 {
        #[allow(clippy::cast_possible_truncation, reason = "8 bits each")]
        let (r, g, b) = (
            (i >> 16) as u16,
            ((i >> 8) & 0xff) as u16,
            (i & 0xff) as u16,
        );
        (img.planes[0][i], img.planes[1][i], img.planes[2][i]) = (g, b, r);
    }
    for to in [hdr10(Yuv444), hdr10(Yuv420), hlg(Yuv420)] {
        let p = LightPipeline::new(&from, &to, &Options::default()).unwrap();
        let want = convert::convert(&img, &from, &to, &Options::default()).unwrap();
        let (got, fallbacks) = p.run_counting(&img, false).unwrap();
        assert_eq!(got, want, "{to:?}");
        eprintln!("{to:?}: {fallbacks} fallbacks");
    }
    // YCbCr codes in steps of 4 (the 8-bit grid at 10 bits) back to sRGB.
    let src = hdr10(Yuv444);
    let mut img = Image::new(4096, 4096, Yuv444, src.depth).unwrap();
    for i in 0..1 << 24 {
        #[allow(clippy::cast_possible_truncation, reason = "8 bits each")]
        let c = |s: u32| (((i >> s) & 0xff) as u16) << 2;
        (img.planes[0][i], img.planes[1][i], img.planes[2][i]) = (c(16), c(8), c(0));
    }
    // And tone mapped (the EETF on bounds, and the composite table).
    for (to, options) in [
        (from, Options::default()),
        (sdr(8, Yuv420), Options::default()),
        (sdr(8, Yuv420), tone_mapped()),
        (from, tone_mapped()),
    ] {
        let p = LightPipeline::new(&src, &to, &options).unwrap();
        let want = convert::convert(&img, &src, &to, &options).unwrap();
        let (got, fallbacks) = p.run_counting(&img, false).unwrap();
        assert_eq!(got, want, "{to:?}");
        eprintln!(
            "HDR10 -> {to:?} {:?}: {fallbacks} fallbacks",
            options.tone_map
        );
    }
}

/// Random formats and options: `cargo test --release --lib
/// fast::light::tests::stress -- --ignored` (`KB_STRESS` cases, seed
/// `KB_SEED`).
#[allow(clippy::too_many_lines, reason = "the random choices")]
#[test]
#[ignore = "a long sweep"]
fn stress() {
    use ChromaFormat::{Monochrome, Yuv420, Yuv422, Yuv440, Yuv444};
    let cases: u64 = std::env::var("KB_STRESS").map_or(300, |v| v.parse().unwrap());
    let mut s: u64 = std::env::var("KB_SEED").map_or(12_345, |v| v.parse().unwrap());
    let mut pick = |n: usize| {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        #[allow(clippy::cast_possible_truncation, reason = "small")]
        let i = ((s >> 33) % n as u64) as usize;
        i
    };
    let (mut run, mut fallbacks, mut pixels) = (0, 0, 0);
    for _ in 0..cases {
        let mut side = || {
            let p = [P::Bt709, P::Bt2020, P::Smpte432, P::Smpte431, P::Bt601][pick(5)];
            let t = [
                T::Srgb,
                T::Bt709,
                T::Pq,
                T::Hlg,
                T::Gamma22,
                T::Gamma28,
                T::Smpte428,
                T::Log100,
                T::Log316,
                T::Linear,
                T::Iec61966_2_4,
                T::Bt1361,
                T::Smpte240,
            ][pick(13)];
            let m = [
                M::Identity,
                M::Bt709,
                M::Bt2020Ncl,
                M::YCgCo,
                M::Bt601,
                M::Identity,
                M::Smpte2085,
            ][pick(7)];
            let chroma = [Yuv444, Yuv420, Yuv422, Yuv440, Monochrome, Yuv444][pick(6)];
            let bits = [8, 10, 12, 16, 10][pick(5)];
            format(
                p,
                t,
                m,
                pick(2) == 0,
                bits,
                chroma,
                ChromaLocation::ALL[pick(6)],
            )
        };
        let (from, to) = (side(), side());
        let options = Options {
            luminance: [
                Luminance::default(),
                Luminance {
                    sdr_white: 100.0,
                    hlg_peak: 400.0,
                    pq_peak: 1000.0,
                },
                Luminance {
                    sdr_white: 300.0,
                    hlg_peak: 2000.0,
                    pq_peak: 4000.0,
                },
            ][pick(3)],
            tone_map: if pick(4) == 0 {
                ToneMap::Bt2390 {
                    source_black: 0.0,
                    source_peak: [1000.0, 4000.0, 300.0][pick(3)],
                }
            } else {
                ToneMap::Clip
            },
            gamut: if pick(3) == 0 {
                Gamut::Keep
            } else {
                Gamut::Clip
            },
            upsample: if pick(3) == 0 {
                Upsample::Nearest
            } else {
                Upsample::Linear
            },
            ..Options::default()
        };
        let Ok(p) = LightPipeline::new(&from, &to, &options) else {
            continue;
        };
        let (w, h) = (1 + pick(40), 1 + pick(24));
        for img in [
            noise(w, h, from.chroma, from.depth, 77),
            natural(w, h, from, 3),
        ] {
            let Ok(want) = convert::convert(&img, &from, &to, &options) else {
                continue;
            };
            let (got, f) = p.run_counting(&img, false).unwrap();
            assert_eq!(got, want, "{from:?} -> {to:?} {options:?}");
            (run, fallbacks, pixels) = (run + 1, fallbacks + f, pixels + w * h);
        }
    }
    eprintln!("{run} images, {fallbacks} fallbacks in {pixels} pixels");
}

#[test]
fn dark_light_into_hlg() {
    // Light far below the HLG gain table (2e-8 cd/m²): bounds of the gain
    // reach 0 there, and must not decide.
    let from = format(
        P::Smpte431,
        T::Gamma28,
        M::Identity,
        true,
        12,
        ChromaFormat::Monochrome,
        ChromaLocation::TopLeft,
    );
    let to = format(
        P::Bt709,
        T::Hlg,
        M::Identity,
        true,
        12,
        ChromaFormat::Yuv420,
        ChromaLocation::Left,
    );
    let options = Options {
        luminance: Luminance {
            sdr_white: 300.0,
            hlg_peak: 2000.0,
            pq_peak: 4000.0,
        },
        tone_map: ToneMap::Bt2390 {
            source_black: 0.0,
            source_peak: 4000.0,
        },
        ..Options::default()
    };
    let mut ramp = Image::new(4096, 1, ChromaFormat::Monochrome, from.depth).unwrap();
    ramp.planes[0] = (0..4096).collect();
    for to in [
        to,
        Format {
            chroma: ChromaFormat::Yuv444,
            ..to
        },
        hlg(ChromaFormat::Yuv420),
    ] {
        let p = LightPipeline::new(&from, &to, &options).unwrap();
        same(&p, &ramp, from, to, &options);
        same(
            &p,
            &noise(28, 13, from.chroma, from.depth, 77),
            from,
            to,
            &options,
        );
    }
}

/// EETFs from the converter's range of cases: into SDR, into HLG, with a
/// source black (the black term active), and into a target as bright as
/// the source (the reference passes the signal).
fn eetfs() -> [(f64, f64, f64); 7] {
    [
        (0.0, 1000.0, 100.0),
        (0.0, 4000.0, 1000.0),
        (0.0, 10_000.0, 203.0),
        (0.05, 1000.0, 100.0),
        (0.5, 4000.0, 48.0),
        (0.0, 300.0, 1000.0),
        (0.0, 1000.0, 1000.0),
    ]
}

#[test]
fn tone_bounds_hold_the_eetf() {
    for (sb, sp, tp) in eetfs() {
        let tone = ToneBounds::new(sb, sp, tp).unwrap();
        let eetf = Eetf::new(sb, sp, 0.0, tp);
        let f = |x: f64| eetf.apply_nits([x; 3])[0];
        let (mut width, mut count, mut missing) = (0.0, 0.0, 0);
        let mut xs = probes(4.0 * sp.max(10_000.0));
        xs.extend([
            sp,
            sp.next_up(),
            sp.next_down(),
            tp,
            0.0,
            -0.0,
            -1.0,
            1e-300,
        ]);
        for x in xs {
            if x.is_nan() {
                assert!(tone.bounds(x, x).is_none());
                continue;
            }
            for (lo, hi) in [(x, x), (x, x + 1e-5 * x.abs()), (x - 1.0, x)] {
                let Some((l, h)) = tone.bounds(lo, hi) else {
                    // Past the tables (32 768 cd/m²), only where the EETF
                    // is the identity.
                    if hi < 30_000.0 || tp < sp {
                        missing += 1;
                    }
                    continue;
                };
                for y in [lo, f64::midpoint(lo, hi), hi] {
                    let v = f(y);
                    assert!(
                        l <= v && v <= h,
                        "{sb} {sp} {tp}: {y:e} in {lo:e}..{hi:e}: {v:e} not in {l:e}..{h:e}"
                    );
                }
                if lo.to_bits() == hi.to_bits() && x > 1e-3 + 10.0 * sb && x < sp {
                    width += (h - l) / f(x);
                    count += 1.0;
                }
            }
        }
        // Bounds everywhere, and tight (the fallbacks' rate follows).
        eprintln!(
            "{sb} {sp} {tp}: width {:e}, {missing} without",
            width / count
        );
        assert!(missing == 0, "{sb} {sp} {tp}: {missing} without bounds");
        assert!(width / count < 1e-4, "{sb} {sp} {tp}: {}", width / count);
    }
    // Light at most 0: the reference's value of 0, exactly.
    let tone = ToneBounds::new(0.0, 1000.0, 100.0).unwrap();
    let zero = Eetf::new(0.0, 1000.0, 0.0, 100.0).apply_nits([-5.0; 3])[0];
    assert_eq!(tone.bounds(-5.0, -0.0), Some((zero, zero)));
}

#[test]
fn mapped_tables_give_the_reference_codes() {
    let lum = Luminance::default();
    for (t, bits, full) in [
        (T::Srgb, 8, true),
        (T::Bt709, 10, false),
        (T::Gamma22, 12, true),
        (T::Pq, 10, false),
    ] {
        for (sb, sp, _) in eetfs() {
            let colour = rgb(P::Bt709, t, full, bits).cicp.resolve().unwrap();
            let depth = BitDepth::new(bits).unwrap();
            let peak = hdr::peak(colour.curve, &lum);
            let eetf = Eetf::new(sb, sp, 0.0, peak);
            for floor in [0.0, f64::NEG_INFINITY] {
                let table = EncodeTable::mapped(&colour, depth, &lum, eetf, (floor, peak)).unwrap();
                let luma = colour.primaries.luminance();
                let reference = |x: f64| {
                    let l = eetf.apply_nits([x; 3])[0].min(peak).max(floor);
                    let e = hdr::from_nits(colour.curve, [l; 3], &lum, luma)[0];
                    quant::quantize(e, depth, colour.range, Signal::Luma)
                };
                for th in table.edges() {
                    for l in [th.next_down().next_down(), th.next_down(), th, th.next_up()] {
                        assert_eq!(table.code(l), reference(l), "{t:?} {sp} {l:e}");
                    }
                }
                let mut s = 3u64;
                for _ in 0..5000 {
                    s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    #[allow(clippy::cast_precision_loss, reason = "a random fraction")]
                    let u = (s >> 11) as f64 / (1u64 << 53) as f64;
                    let l = libm::exp10(-6.0 + 11.0 * u) * if s & 1 == 0 { 1.0 } else { -0.1 };
                    assert_eq!(table.code(l), reference(l), "{t:?} {sp} {l:e}");
                    let (lo, hi) = (l, l + 1e-4 * l.abs());
                    if let Some(c) = table.decided_span(lo, hi) {
                        assert_eq!((c, c), (reference(lo), reference(hi)), "{t:?} {l:e}");
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_lines, reason = "a table of cases")]
#[test]
fn tone_mapping_is_the_reference_bit_for_bit() {
    use ChromaFormat::{Yuv420, Yuv422, Yuv444};
    let pq = |bits: u8| rgb(P::Bt2020, T::Pq, false, bits);
    let tm = |sb: f64, sp: f64| Options {
        tone_map: ToneMap::Bt2390 {
            source_black: sb,
            source_peak: sp,
        },
        ..Options::default()
    };
    let cases = [
        // Per-channel codes: the composite table (gamut first), the table
        // of codes (no gamut), a source black.
        (pq(10), rgb(P::Bt709, T::Srgb, true, 8), tm(0.0, 1000.0)),
        (pq(12), rgb(P::Bt709, T::Bt709, false, 10), tm(0.05, 4000.0)),
        (
            pq(10),
            rgb(P::Bt2020, T::Bt2020_10, false, 10),
            tone_mapped(),
        ),
        (
            pq(8),
            rgb(P::Bt2020, T::Gamma22, true, 12),
            tm(0.5, 10_000.0),
        ),
        // Codes to signals a matrix mixes, and back.
        (pq(10), sdr(8, Yuv420), tone_mapped()),
        (pq(12), sdr(10, Yuv444), tm(0.05, 4000.0)),
        (hdr10(Yuv422), sdr(8, Yuv420), tm(0.0, 4000.0)),
        (
            hdr10(Yuv420),
            rgb(P::Bt709, T::Srgb, true, 8),
            tm(0.0, 1000.0),
        ),
        (
            hdr10(Yuv444),
            rgb(P::Bt2020, T::Gamma22, true, 10),
            tm(0.5, 4000.0),
        ),
        // Into HLG, and from it.
        (hdr10(Yuv420), hlg(Yuv420), tm(0.0, 4000.0)),
        (pq(10), rgb(P::Bt2020, T::Hlg, false, 10), tm(0.0, 4000.0)),
        (hlg(Yuv420), sdr(8, Yuv420), tm(0.0, 1000.0)),
        // A target as bright as the source: the EETF passes the signal.
        (sdr(8, Yuv420), hdr10(Yuv420), tm(0.0, 300.0)),
        (rgb(P::Bt709, T::Srgb, true, 8), pq(10), tm(0.0, 300.0)),
        // Light kept out of gamut, into an extended curve; and past the
        // tables' depth.
        (
            hdr10(Yuv420),
            ycc(
                P::Bt709,
                T::Iec61966_2_4,
                M::Bt709,
                10,
                Yuv420,
                ChromaLocation::Center,
            ),
            Options {
                gamut: Gamut::Keep,
                ..tm(0.0, 1000.0)
            },
        ),
        (pq(16), sdr(8, Yuv420), tm(0.0, 1000.0)),
        (pq(10), rgb(P::Bt709, T::Srgb, true, 16), tm(0.0, 1000.0)),
    ];
    for (from, to, options) in cases {
        let p = LightPipeline::new(&from, &to, &options).unwrap();
        for (w, h, seed) in [(37, 23, 4), (16, 9, 11), (2, 3, 5)] {
            let img = noise(w, h, from.chroma, from.depth, seed);
            same(&p, &img, from, to, &options);
            let img = natural(w, h, from, seed);
            same(&p, &img, from, to, &options);
        }
        if from.chroma == Yuv444 {
            // Every code on every channel.
            let max = from.depth.max().min(4095);
            let mut ramp = Image::new(usize::from(max) + 1, 1, Yuv444, from.depth).unwrap();
            let all: Vec<u16> = (0..=max).collect();
            ramp.planes = [all.clone(), all.iter().rev().copied().collect(), all];
            same(&p, &ramp, from, to, &options);
        }
    }
}

/// Below the knee the EETF is the light within [`ToneBounds`]'s round
/// trip bound: every light on a dense log sweep (and its neighbours) is
/// held, and the bound's use is reported (the worst observed error over
/// the bound).
#[test]
fn round_trip_bounds_hold_below_the_knee() {
    for (sb, sp, tp) in eetfs() {
        let tone = ToneBounds::new(sb, sp, tp).unwrap();
        let eetf = Eetf::new(sb, sp, 0.0, tp);
        let f = |x: f64| eetf.apply_nits([x; 3])[0];
        let (mut held, mut worst, mut use_of) = (0, 0.0_f64, 0.0_f64);
        let n = if cfg!(debug_assertions) {
            20_000
        } else {
            400_000
        };
        for i in 0..n {
            let x = libm::exp2(-20.0 + 36.0 * f64::from(i) / f64::from(n));
            for y in [x, x.next_up(), x * (1.0 + 1e-9)] {
                let Some(((lo, hi), k)) = tone.near(y) else {
                    continue;
                };
                let v = f(y);
                assert!(
                    lo <= v && v <= hi,
                    "{sb} {sp} {tp}: {y:e}: {v:e} not in {lo:e}..{hi:e}"
                );
                let err = (v - y).abs() / y;
                (held, worst, use_of) = (held + 1, worst.max(err), use_of.max(err / k));
            }
        }
        eprintln!("{sb} {sp} {tp}: {held} held, worst {worst:e}, {use_of:e} of the bound");
        // Into a dimmer target from a black source, the round trip covers
        // the light below the knee; with a source black, nothing.
        assert_eq!(held > 0, sb == 0.0 || tp >= sp, "{sb} {sp} {tp}");
    }
}

/// The one-component forms the tables are built from give the
/// reference's bits on every curve, away from their probes too.
#[test]
fn one_component_forms_are_the_references() {
    let curves = [
        T::Pq,
        T::Srgb,
        T::Bt709,
        T::Gamma22,
        T::Gamma28,
        T::Linear,
        T::Log100,
        T::Log316,
        T::Iec61966_2_4,
        T::Bt1361,
        T::Smpte240,
        T::Smpte428,
    ];
    let lum = Luminance {
        sdr_white: 100.0,
        hlg_peak: 400.0,
        pq_peak: 1000.0,
    };
    let mut s = 5u64;
    let xs: Vec<f64> = (0..20_000)
        .map(|_| {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            #[allow(clippy::cast_precision_loss, reason = "a random fraction")]
            let u = (s >> 11) as f64 / (1u64 << 53) as f64;
            libm::exp10(-8.0 + 13.0 * u) * if s & 1 == 0 { 1.0 } else { -1.0 }
        })
        .collect();
    let same = |a: f64, b: f64| a.to_bits() == b.to_bits();
    for t in curves {
        let colour = rgb(P::Bt2020, t, true, 10).cicp.resolve().unwrap();
        let luma = colour.primaries.luminance();
        let c = Component::new(colour.curve, &lum, luma);
        for &x in &xs {
            let v = x.abs().min(1.5).copysign(x);
            assert!(same(
                c.nits(v),
                hdr::to_nits(colour.curve, [v; 3], &lum, luma)[0]
            ));
            assert!(same(
                c.signal(x),
                hdr::from_nits(colour.curve, [x; 3], &lum, luma)[0]
            ));
        }
    }
    for (sb, sp, tp) in eetfs() {
        let eetf = Eetf::new(sb, sp, 0.0, tp);
        let tone = one::Tone::new(eetf);
        for &x in &xs {
            assert!(same(tone.apply(x), eetf.apply_nits([x; 3])[0]), "{x:e}");
        }
    }
}

/// The `REL` assumption for PQ, argued rather than tested: a first-order
/// bound of the reference's rounding, from libm's `pow` within an ulp
/// (fdlibm's "nearly rounded", `2u` relative with `u = 2^-53`) and every
/// other operation correctly rounded, through the condition numbers of
/// its own steps (`c1`, `c2`, `c3`, `m1`, `m2` are exact in binary, `1 /
/// m1` and `1 / m2` rounded). It holds the allowance the tables and the
/// round trip take (`REL |f| + REL |f(unit)|`) over the signals codes
/// reach (to 1.1) and the light the tables cover; the margin is reported,
/// and what it leaves of [`MARGIN`] for a 12-bit PQ table.
#[test]
fn pq_rounding_is_within_rel() {
    use crate::transfer::{PQ_C1, PQ_C2, PQ_C3, PQ_M1, PQ_M2};
    let u = libm::exp2(-53.0);
    let pow_err = 2.0 * u;
    // The decoding, `10 000 D(v)`.
    let mut worst_decode = 0.0_f64;
    for i in 0..=200_000 {
        let v = 1.1 * f64::from(i) / 200_000.0;
        let p = libm::pow(v, 1.0 / PQ_M2);
        let (n, q) = (p - PQ_C1, PQ_C2 - PQ_C3 * p);
        if n <= 0.0 {
            continue;
        }
        let y = n / q;
        let e_p = pow_err + libm::log(v).abs() / PQ_M2 * u;
        let e_y = (p / n + PQ_C3 * p / q) * e_p + PQ_C3 * p / q * u + 3.0 * u;
        let d = 10_000.0 * libm::pow(y, 1.0 / PQ_M1);
        // Past 1 % the light is below 1e-80 cd/m², within the absolute
        // allowance however wrong.
        if e_y > 0.01 {
            assert!(d < 1e-60, "{v}");
            continue;
        }
        let e_d = 1.05 * (e_y / PQ_M1 + pow_err + libm::log(y).abs() / PQ_M1 * u) + u;
        let ratio = e_d * d / (REL * d + REL * 10_000.0);
        worst_decode = worst_decode.max(ratio);
    }
    // The encoding of light `l` (cd/m²), `E(l / 10 000)`.
    let (mut worst_encode, mut worst_code) = (0.0_f64, 0.0_f64);
    for i in 0..=200_000 {
        let l = libm::exp10(-12.0 + 16.5 * f64::from(i) / 200_000.0);
        let x = l / 10_000.0;
        let y = libm::pow(x, PQ_M1);
        let (num, den) = (PQ_C1 + PQ_C2 * y, 1.0 + PQ_C3 * y);
        let e_y = PQ_M1 * u + pow_err;
        // `y`'s error moves numerator and denominator alike: their
        // difference of sensitivities.
        let kappa = (PQ_C2 * y / num - PQ_C3 * y / den).abs();
        let e_r = kappa * e_y + (PQ_C2 * y / num + PQ_C3 * y / den) * u + 3.0 * u;
        let e = libm::pow(num / den, PQ_M2);
        let e_e = 1.05 * (PQ_M2 * e_r + pow_err);
        worst_encode = worst_encode.max(e_e * e / (REL * e + REL));
        worst_code = worst_code.max(4095.0 * e_e * e);
    }
    eprintln!(
        "PQ: decoding within {worst_decode:.3} of its allowance, encoding {worst_encode:.3}; \
         a 12-bit table's codes within {worst_code:e} (MARGIN / 2 = {:e})",
        MARGIN / 2.0
    );
    assert!(worst_decode < 1.0 && worst_encode < 1.0);
    assert!(worst_code < MARGIN / 2.0);
}

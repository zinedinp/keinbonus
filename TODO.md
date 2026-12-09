# keinbonus TODO

Every fast path stays bit for bit the scalar `fast` path (SIMD) or the
reference (tables), or says by how much it isn't.

## SIMD

- Light-table gathers (AVX2 `vgatherdpd`, AVX-512).
- RVV `peak`, widen/narrow and factor-1 passes use local inline asm
  until miraculix has the methods (its `TODO.md`); then switch.
- Clamped row edges (at most 3 outputs per end) are scalar: only worth
  it for narrow images or tiles (edge padding, then the inner kernel).

## Light paths (`fast::light`)

- Tone mapping into YCbCr or HLG: 100 to 145 ns per pixel; below the
  knee the EETF is a PQ round trip, a certified bound would skip it.
- PQ decode bounds (1.3e-5 relative): tangent bounds would halve them.
- 12-bit composite tables take about 120 ms to build.
- `REL` (curves within 2^-40), `SLACK` (spline) and `MARGIN` are
  tested, not proven.

## HDR formats (`hdr::formats`)

- HDR Vivid tone mapping (T/UWA 005.1 clauses 9 and 10); versions 2 to
  4 once their syntax is public.
- Dolby Vision: public RPU parts (L1, L2) for tone mapping; reshaping
  stays out.
- T.35 recognition of Dolby Vision and ST 2094-10 once their codes are
  public (SCTE 128-1, Dolby's AV1 carriage).

## Hardware

- NEON on AArch64 hardware (runs under qemu here).
- RVV on a RISC-V board with V, or qemu `-cpu rv64,v=true`.

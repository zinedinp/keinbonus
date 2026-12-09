# keinbonus TODO

Every fast path stays bit for bit the scalar `fast` path (SIMD) or the
reference (tables), or says by how much it isn't.

## SIMD

- RVV `peak`, widen/narrow and factor-1 passes use local inline asm
  until miraculix has the methods (its `TODO.md`); then switch.
- Clamped row edges (at most 3 outputs per end) are scalar: only worth
  it for narrow images or tiles (edge padding, then the inner kernel).

## Light paths (`fast::light`)

- Tone mapping above the knee (into YCbCr or HLG): two lookups and two
  spline evaluations per channel, 83 to 125 ns per pixel; the next
  lever is batching across pixels (branchless), not gathers.
- Tone-mapped pipelines build in about 12 ms: share the PQ decode
  bracket with a PQ source's decoder; skip the EETF's `pow(1 - e2, 4)`
  when `min == 0` (needs a bit-exact rewrite of `apply_pq`).
- `REL` is argued for PQ only (libm `pow` within 1 ulp); other curves,
  `MARGIN` for EETF tables and `SLACK` are tested, not argued.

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

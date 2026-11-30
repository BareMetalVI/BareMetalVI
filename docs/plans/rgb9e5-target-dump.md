# Decode RGB9E5 in the target dumps (#540)

## Scope

The diagnostic dumps decode HDR targets for DXGI 2, 10, 24 and 26. Format 67
(RGB9E5) falls through both paths: in `BAREMETAL_DUMP_TARGETS` it is decoded as
R11G11B10, a different packing, so every channel is wrong; in the pass trace it
is written as raw bytes. Fix both, with a unit test. Nothing changes at runtime:
both switches are diagnostic and off by default.

## What changes

- `crates/baremetal-gpu/src/native/glue.rs:1175` `decode_hdr` gains a `67` arm.
  RGB9E5 packs R at bits 0 to 8, G at 9 to 17, B at 18 to 26, and a 5-bit shared
  exponent at 27 to 31. A channel is `mantissa * 2^(exp - 24)`. No infinities or
  NaNs exist in this format; the largest value is `511 * 2^7`.
- `:1097` the target dump's HDR gate takes `67`.
- `:2955` the pass trace's tone-mapped gate takes `67`.
- A test next to `hdr_dump_preserves_non_finite_channels` (`:1203`) checks
  channel order and both exponent ends: exp 0 (scale `2^-24`), exp 24 (scale 1),
  exp 31 (scale `2^7`).

## Decided seams

- One decoder: the new arm lives in `decode_hdr`. `flow_image` (`:4400`) keeps
  its own `42 | 67` branch because format 42 is an R32Uint texture the title reads
  as 67; sharing it would need a different signature. Out of scope.
- `decode_hdr` answers for 67 only. Formats 41, 42 and 54 are not HDR targets in
  the dump gate and are left alone.
- No new switch and no docs entry: `BAREMETAL_DUMP_TARGETS` and
  `BAREMETAL_TRACE_PASSES` are already documented.

## Verification

- `cargo test -p baremetal-gpu --lib -- hdr_dump` on the native arm64 host.
- `cargo xtask policy`.
- The Windows clippy gate, as CONTRIBUTING asks of every pull request.
- Optional, not needed by the issue: a dump from a run that has a format-67
  target, taken before and after, to see the picture change.

## Out of scope

- Any other dump format or refactor of the dump code.
- A game run.
- Docs edits; the host diaries are frozen (#553).

## Risks

- Wrong expected values in the test: they are written from the packing above,
  and the exponent boundaries pin the scale in both directions.
- Match order: 67 must join the HDR arm, not the raw 8-bit fallback.
- The change is read-only on the dump path, so a mistake shows in a dump and a
  test, never in the title.

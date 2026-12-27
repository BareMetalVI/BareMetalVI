# `BAREMETAL_NATIVE_F16`

Translate 16-bit float arithmetic with native half operations.

## Default

Off.

## Values

`1` turns it on. It is part of the shader cache key. Bit 65536 of [`BAREMETAL_SHADER_OPT`](BAREMETAL_SHADER_OPT.md) is the
same for compute programs only, and `BAREMETAL_SHADER_OPT_B` can compare that inside one run.

## What it changes

By default `v_fma_f16`, `v_fmac_f16`, `v_mad_f16` and `v_mac_f16` widen each half to f32 (`legacyF16ToF32`), multiply-add in f32 and narrow back (`narrow16`): two roundings, and several instructions where the console runs one. With the switch on, `Lower::fma16_native` takes the sources' 16 bits as `half` (`abs` clears and `neg` flips the sign bit), emits one `dx.op.tertiary.f16` FMad, `dx.op.unary.f16` Saturate for `clamp`, and writes the result's bits to the destination's half. `omod` is refused as before. A module that uses `half` or `i16` declares native 16-bit types: DXC's 16-bit data layout (`i16:16`, `f16:16`, `i8:8`), the `LowPrecisionPresent` and `UseNativeLowPrecision` flags and SFI0 bit 0x40000. Modules without 16-bit types are written exactly as before.

Metal runs the converter's half FMad fused, with half denormals kept in and out. `f16_fma_tests::native_half_multiply_adds_round_once_on_the_gpu` (baremetal-gpu) checks 20,480 results bit for bit against the exact sum rounded once, and `the_f32_path_double_rounds_where_native_halves_do_not` shows a tie (0x3C01) that the f32 path rounds to 0x3C00.

`v_pk_fma_f16` and `v_pk_fmac_f16` in compute programs do the same (#1104). `v_add_f16`, `v_sub_f16`, `v_subrev_f16`, `v_mul_f16`, `v_pk_add_f16` and `v_pk_mul_f16` without `clamp` are one half operation each, and every other f32 result narrowed to a half (`v_cvt_f16_f32`, `v_fma_mixlo_f16`, the 16-bit minimum, root and the rest) is narrowed by the GPU's own conversion instead of about 20 integer operations. These give the bits of the default path: on an M5 Pro every f32 was converted and every pair of halves was added, subtracted and multiplied. Only a NaN's sign and payload differ (always 0x7E00). Where the program's MODE rounds 16-bit results toward zero, nothing changes: Metal's halves round to nearest even only.

Guess (#708, marked in `Lower::fma16_native`): the console's MODE could flush f16 denormals. The translation keeps them, as RDNA2's default mode does and as the f32 path already did.

## Origin

#708 and #759. On an M1 Max (arm64, Series S) the three hottest f16 programs, about 31% of GPU time, are mostly these instructions. GPU time per frame fell about 10%.

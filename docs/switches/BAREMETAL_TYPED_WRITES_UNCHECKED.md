# `BAREMETAL_TYPED_WRITES_UNCHECKED`

Shaders that write memory only through typed buffer views and textures go without the converter's bounds checks.

## Default

`0`: every shader that writes a buffer has them. An experiment (#745), expires 14 days after merge.

## What it does

Metal Shader Converter's bounds checks compare each access to a raw, structured or constant buffer with the view's size: a read out of range gives 0, a write is dropped. A typed access goes to the texture unit, and its code is the same with the checks and without. A shader whose only buffer writes are typed therefore needs them for its reads alone, and shaders that write no buffer already read without them. In the sun shadow filter (`be6ce5d849d51127`) they cost 1.2 KB of stack per thread.

Shaders that write raw or structured buffers, use the title page table or lock words, and the two irradiance-cache programs keep the checks.

Only the compiled code changes, not what the host binds. The pipelines are made again on the first run. Use it with `BAREMETAL_COMPUTE_BARRIER_AFTER`: without that, the range analysis (`BAREMETAL_COMPUTE_EXACT_HAZARDS`) takes a pipeline without checks for one that can write anywhere, and puts more barriers around it.

## Check

`typed_unchecked` on the `frame time:` line counts the pipelines made without checks because of this switch.
`BAREMETAL_SHADER_OPT_B=2147483648` compares compute programs with and without it inside one run.

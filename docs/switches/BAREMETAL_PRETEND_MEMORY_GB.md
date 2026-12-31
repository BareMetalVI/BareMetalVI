# `BAREMETAL_PRETEND_MEMORY_GB`

The host decides as if the Mac had this much memory, so that a large Mac can show what a small one would do (#8).

## Default

Unset: off, the Mac's own memory counts.

## Values

A whole number of GB (1 to 1024): `16`, `24`. Anything else: off.

## What it changes

Everything that asks how large the Mac is:

- `run-native.sh` and the program: Series X becomes Series S below 24 GB unless `BAREMETAL_ALLOW_SERIES_X_LOW_MEMORY=1`; every start gets the settings that save memory below 24 GB; `--hardware-rays` refuses below 16 GB and takes the smaller texture limit below 32, where it also gives back what nothing uses (`LOST_WRAPS`, `TARGETS_LET_GO`, `MALLOC_FLUSH_S`, `FOLLOW_TRIM`, `METAL_RT_ROOMS_GO`, `FRESH_PAGES`, `MIRROR_INDEX_TRIM`).
- `BAREMETAL_METAL_RESIDENCY_SETS`: the title's pools in a set of their own only from 48 GB, above 16 with `1`, on any with `pool`.
- What Metal recommends to hold at once (`recommendedMaxWorkingSetSize`): 74 % of the pretended memory, as on Macs with 16 GB (12,124 MiB) and 24 GB (18,186 MiB), never more than this Mac's own. The sweep of the heaps' residency sets and the suggested texture budget follow it.
- `BAREMETAL_COMPUTE_AHEAD` stops as if this process alone filled the pretended Mac, which keeps 5 GB for macOS and other programs.

It does not make memory scarce: nothing is refused, compressed or swapped out earlier, and Metal still gives what is asked for. A real Mac fails command buffers there (`kIOGPUCommandBufferCallbackErrorOutOfMemory`) or swaps. So the host counts what a small Mac would not have held:

- `over_metal_mb` on the `frame time:` line: Metal's `currentAllocatedSize` above what it recommends. Metal counts the title's memory whole, touched or not.
- `over_need_mb`: Metal's count and malloc's memory together, above the pretended memory less 5 GB for macOS and other programs. malloc's part is the last walk of `BAREMETAL_TRACE_MEMORY`, or without it what malloc says it holds (3 % more in the title).
- A warning in words, `a Mac with 16 GB would have refused: ...` or `... holds this so far: ...`: at the start, once a minute and whenever it is 256 MB more, with how many pictures were over and by how much at most. The last one in the log is the verdict.

macOS's footprint is no measure of this: it leaves out title memory that only the GPU has touched, and counts a page twice that was written through two of its mappings.

Limits that are the same on every Mac do not change: 9 GiB of texture copies above which covered ones stay away (`textures/covered.rs`).

Code: `crates/baremetal-core/src/pretend.rs`, `used` and `over_limits` in `crates/baremetal-metal/src/memory_trace.rs`.

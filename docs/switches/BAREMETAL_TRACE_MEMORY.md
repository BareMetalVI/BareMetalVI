# `BAREMETAL_TRACE_MEMORY`

Logs what the host's memory holds, by kind, every few seconds.

## Default

Unset: off.

## Values

`<seconds>` between samples. `0` or a value that is not a number means 10.

## What it logs

Each sample writes a group of `memory by kind:` lines:

- `textures`: texture copies (count, host MiB as Metal counts them, title MiB) by what they are, by format and by size; how many cover the same title memory (the same range, the same start, any overlap) or hold identical bytes (the same hash of their last upload) (`Title::trace_memory`).
- `buffers`: Metal's whole count; buffers over the title's pools, span buffers and wraps of title pages (no memory of their own); the host's own buffers; released pools held for work in flight; depth textures and twins (`NativeHost::buffer_breakdown`).

On macOS it also writes:

- `pools`: the title's pools, how much of them the title shows the host now (each byte once) how much of them is in memory now, and how much the compressor or swap holds (`mincore`). A title range with a pool of its own (`BAREMETAL_OWN_RANGE`) shows pages of the others and is not counted again.
- `blank textures`: the texture copies whose last upload was blank.
- `views`: the descriptor view table: entries by kind and free ones; for views of memory, the distinct addresses and the distinct descriptions without the address, and which words of the descriptions take more than one value.
- `shader containers held`: vertex, mesh, pixel (graphics) and compute shader containers still in memory (count, MiB), and how many times a container was read again since the start of the run, from the kept-containers folder, from title memory, or not at all (failed); and the translated programs that lie in their mapped cache files, no memory of the program's own.
- `view table`: its entries and free ones, about how many bytes it holds (its list, index and free list), and the sweeps of `BAREMETAL_VIEWS_RECLAIM`: on or off, sweeps finished, entries freed, sweeps given up, the worker wall time of the last and the longest finished sweep (heap copy, table pass and the rests between slices, so not comparable with the stall of the old one-step sweep on a title thread), the last heap copy's time, the longest single hold of the view table's lock in the last pass and in the whole run (the longest a sweep can make a view creation wait), "worker stopped" if a sweep panicked, memory and constant views written outside every view heap, the stale reads by generation (never issued; of a freed generation, of the last one, and within 2 sweeps of its free), and the stale records a draw or clear used ("dead views used"); see `BAREMETAL_VIEWS_RECLAIM.md` (#53).
- `texture budget`: the budget (0: none) and the bytes of the texture copies it counts.
- `kept by texture`: how much the tables hold by a texture's key: notes of textures given up or never named, addresses with their sizes, levels shown, covered copies, lists of heap entries. Each has to level off as the textures do.
- `copies by frames since named`, `copies by side`, `copies of N MiB would hold, capped`, `copies hold levels no entry shows`: what the copies that only repeat title memory are kept for: when a bound table or a shader's constants last named them (what a shader looks up itself counts as never), their sizes, what coarser ones would hold from a given age on, and the levels finer than any view of them.
- `targets and what the GPU writes`, `target`: the rest of the copies, over how much title memory they lie (each 64 KiB page once), what they would hold if they shared places wherever the title has them share memory, and if only where all memory of one lies in the other's (`textures/target_share.rs`), and each of them with its 64 KiB pages (`pool:first+count`, hexadecimal). In the two frames after each of the first three samples and every tenth, the title's enhanced barriers go to the log as in `BAREMETAL_TRACE_PASSES` (`PASS ... kind=title-barrier`): a texture's life begins where its layout before is undefined (`l0xffffffff>`), and ends where the one after is.
- `dense pages`: the pages (and MiB) the dense descriptor heaps have made.
- `residency sets`: the live residency sets (each descriptor heap's and the pool's), the bytes of the largest and of all of them, as Metal counts them at each set's last commit (an allocation in several sets counts in each).
- `footprint`: the process's footprint again, for its change per minute.
- `shader activity`: title-shader library loads and compute, vertex render and mesh pipeline states obtained since the previous sample, prewarm included in the first. Archive hits count when they return a state. These are counts of activity, not live objects or bytes. `system_wired_mib` is wired memory across macOS at the sample, or `None` if unavailable.
- `process`: the process's footprint and what the compressor or swap holds of it (`TASK_VM_INFO`), malloc's own counters across its zones (`mstats`), the title's C runtime heap (live `malloc`, `_aligned_malloc` and kin blocks of `host_posix/ucrt`, counted only while the trace is on; `baremetal_core::trace_counters::TITLE_CRT_HEAP`), the untagged memory that is this process's alone (neither malloc's nor Metal's nor a pool's; `need_mb` below leaves it out) with its 8 largest regions, and the 8 VM tags with the most bytes in memory or swapped out (`mach_vm_region_recurse`; tags are `VM_MEMORY_*`: 1-11 malloc, 21 IOKit, which is Metal's, 0 untagged, which is the title's own memory and pools).

- `memory owners`: Metal's count (`metal_mb`), malloc's dirty pages and those in the compressor (`plain_mb`), both together (`need_mb`, what a Mac has to hold) and the footprint; then Metal's memory and malloc's, each by the function of ours that asked for it (the innermost two, with MiB and how many), the 40 largest, and after `@` where its largest call lies in the program (`atos -i -o <program> -arch arm64 -offset <each>` gives the lines, as long as the program's object files are there). Metal's objects are followed from the device's birth, malloc's blocks from the program's start: every block from 256 KiB, one in 256 of the small ones, scaled up (`crates/baremetal-metal/src/memory_owners.rs`).

The sums are made and the lines written on a thread of the trace's own; only the rows of the texture copies are taken down under the title's lock, and `report` says how long that took. The view table's census looks at about 8,000 entries, evenly spread, and scales the kinds up.

The `view table`, `texture budget`, `dense pages`, `residency sets` and `footprint` lines also give each value's change per minute since the previous sample (`?` on the first). Their growth rates over a long run say which pool to bound (#53).

The `pools`, `blank textures`, `views`, `view table`, `texture budget` and `shader containers held` lines are in `crates/baremetal-gpu/src/native/textures/memory_trace.rs`; the copies' and targets' in `copy_census.rs` beside it; `shader activity`, `dense pages`, `residency sets`, `footprint` and `process` in `crates/baremetal-metal/src/memory_trace.rs`.

The Metal initialization log gives the residency mode for the run. For a warm comparison use the same save, console profile, cache seed, residency mode and route.

## Measured

An M3 Pro, 18 GB (Series S, headless, 1 December, world from about 120 s): the title's pools were 7.7 GB, 97% of it shown, so they hold no slack to give back; the title's C runtime heap stayed near 0; the view table grew by about 10,000 entries a second (1.8 million after 4 minutes, 1.33 million of them views of memory with only 66,000 distinct descriptions once the address is left out), which is #668.

The trace itself adds the cost of its walks once per sample and, for the copies' ages, a scan of the bound tables in every submission; not measured. Take no frame times from such a run.

## Origin

#8 (texture, buffer and shader activity lines); #670 (pools, blank textures, views, process); #683 (shader containers held, dense pages); #53 (view table, texture budget, residency sets, footprint, changes per minute).

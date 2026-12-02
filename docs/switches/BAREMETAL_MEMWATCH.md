# `BAREMETAL_MEMWATCH`

One memory sample line every few seconds, from a thread of its own, for the #196 memory work:
the footprint-growth reproduction on 32 GB Macs (#835), the slow state from the first world
frame (#811) and the memory a stop can strand (#530).

## Default

Unset: off.

## Values

`<seconds>` between samples. `0` or a value that is not a number means 10.

## What it logs

One `memwatch:` line per sample, and one final line when the process stops its GPU work
(beside the exit drain's own `stopped the GPU's work` and `stop: residency sets emptied` lines):

- `footprint`, `metal`, `wired`: the process footprint (`task_info`'s `phys_footprint`), Metal's
  own count of the device's allocations (`currentAllocatedSize`), and the system's wired memory
  (`host_statistics64`; `?` where the kernel statistics cannot be read). These three are the same
  figures `tools/macos/gpu-memory.sh` samples from outside; the memwatch line needs no second
  process and keeps flowing through loading screens and stalls.
- `heap sets`: the bytes the process's residency sets keep resident (`MTLResidencySet`'s
  `allocatedSize`, summed over the tracked sets; nothing is committed).
- `in flight`: command buffers in flight, what the exit drain would have to wait for.
- `pools` (live) and `mapped` (live, with the cumulative `mapped in all` and `stopped being
  shown`): the pool table's own accounting (`crates/baremetal-gpu/src/native/memory.rs`). Bytes
  that stopped being shown leave by `unmapped`, by a later `mapped` at the same range, or by a
  pool's release.
- `held for GPU work` (live) with `pushed`, `released` and `kept mapped at teardown` (cumulative):
  host-memory allocations whose drop arrived while GPU work could still reach them
  (`crates/baremetal-gpu/src/native/host.rs`, `HeldMemories`). `kept mapped at teardown` is #863's
  rule: an unresolved hold's pages stay mapped on purpose.
- `released pools held` (live batches and ids, of all pushed): pools whose release the host is
  holding until their submitted work finishes, and their ids let go.
- `retired spans` (cumulative, with bytes): idle stitched span buffers handed to the retirement
  queue.
- `views` (appended, reused, freed, live) and `malloc in use` (bytes and blocks): the descriptor
  view table's own accounting and malloc's own counters. The first memory-protocol run's footprint
  growth sat here — the view table reached 23.2M entries and host malloc 11,756 MiB in 4.75M blocks
  over 25 minutes standing in the world, with every live GPU kind flat (#196; the table's growth is
  #668's) — so these two fields carry the attribution without `BAREMETAL_TRACE_MEMORY`'s walks.

## How to read it

Per kind, live bytes that only grow while the cumulative `stopped being shown` stays flat point at
a leak; live bytes that plateau while the cumulative counters grow together are high-water-mark
churn. A footprint that grows with no host kind growing says the memory is outside the host's
accounting (Metal internals, the driver), which is itself a result.

Every figure is a lock-free read (an atomic counter, a Mach call, a Metal object query); the
sampler takes no title lock and walks nothing, so it cannot change what it measures. The counter
updates sit under the locks their data already holds.

`BAREMETAL_TRACE_MEMORY` is the heavier alternative: its `memory by kind` group walks and
classifies the host's textures, buffers and views once per sample, on the title's present path.
Use it for a closer look at a window the memwatch series has located.

## Origin

- #196: arm64 stability and memory (the tracker of this switch).
- #835: the tester reproduction this series is designed for: 15.6 to 24.2 GB over about 20 minutes
  of driving, then a GPU page fault.
- #530: what a stop strands; the final sample lands after the drain, so what it still counts is
  what teardown kept.
- #533: the lock-free shape is deliberate; a diagnostic that scanned under the title lock once
  cost 39 % of the world frames.

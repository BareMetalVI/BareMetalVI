# `BAREMETAL_MALLOC_FLUSH_S`

Every so many seconds, macOS takes back the memory of the blocks the program has freed (#8).

## Default

Unset: off.

## Values

A whole number of seconds from 1. Anything else: off.

## What it does

macOS's malloc does not give a freed block of more than about 1 KB back: it keeps its memory for the next block of that size, in a list it shares with the kernel. The kernel may take what is on the list at any time, but takes only a part of it by itself: in a small program 181 of 331 MB were still held 90 s after everything had been freed.

With the switch on, a thread asks the kernel every so many seconds to empty the list (`mach_vm_reclaim_ring_flush`, which is in no header of macOS; without it the switch does nothing and says so once). Only that thread waits. The next blocks then get fresh pages, once: at worst about 0.1 s of processor time for each GB that is needed again (calculated).

The same memory comes back with `MallocLargeCache=0` in the environment, a setting that macOS's malloc reads when a program starts, but then every block gets fresh pages.

Measured in small programs (M5 Pro, macOS 27.2.1):

| | left of 300 MB in blocks of 1 to 30 KB, all freed | a free and a malloc of up to 200 KB, four threads |
|---|---|---|
| as macOS does it | 343 MB | 1.1 us |
| emptied | 13 MB | 1.5 us, 2.4 while it is emptied (4 ms for 300 MB) |
| `MallocLargeCache=0` | 12 MB | 11 us |

## Counters

On the `frame time:` line: `malloc_flushed_mb`, by how much macOS's count of the program's memory (its footprint) fell, and `malloc_flush_us`, how long the thread was at it. The footprint leaves out pages that were taken back once and then used again, so the first number is the least that came back.

How much malloc holds is the swapped and the dirty number of its tags (1 to 11) in the line `memory by kind: process` of `BAREMETAL_TRACE_MEMORY`. The resident number does not fall: a page that was taken back stays there until macOS needs it.

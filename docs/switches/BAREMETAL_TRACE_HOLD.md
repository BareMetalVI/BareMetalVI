# `BAREMETAL_TRACE_HOLD`

Logs what holds the title's queues back (#23).

## Default

Unset: off.

## Values

- `1`: a line when a queue's head is first found held and one when it goes on ([details](../native-host-gpu.md)).
- `2`: one record a submission, with the memory values its lists wrote and waited for and how each wait ended (value in memory, behind its writer on the GPU, or neither), and one for each head that had been held (`hold trace:` lines, format in `crates/baremetal-gpu/src/native/hold_trace.rs`). With `BAREMETAL_TRACE_FRAME_TIME=2` or `3` also each command buffer's times: `hold buffers:`, one line a frame, for each command buffer the time of its commit in seconds, then in microseconds from there to its start on the GPU, from its start to its end, and from its commit until the kernel took it.

Both use the clock of the command buffers' times, so a submission's record and its command buffer's times can be laid side by side. Leave `BAREMETAL_FAST_ORDER` off with `2`: a command buffer that waits on a plain event may be stamped as started before its wait is over.

# `BAREMETAL_VALUE_EVENTS`

How a list that waits for a memory value another queue's list writes goes to the GPU behind it.

## Default

`0`: one event stands for the values of all queues. An experiment (#23), expires 14 days after merge.

## Values

- `1`: each queue that writes values has an event of its own.
- `2`: also without the limit on how far ahead of its writer a wait goes to the GPU.

`BAREMETAL_AB_SCHEDULE='VALUE_EVENTS=1;15s'` changes between the value given at launch and `0` inside a run.

## What it does

A list's bottom-of-pipe value writes run at the end of its command buffer, which then raises an event to the next number. When another queue's list waits for such a value (`Wait32/64BitValueX`) and the write is already committed, its command buffer waits for that number on the GPU. Without that the queue is held on the CPU until a pump finds the value in memory.

With one event the numbers follow the order of the commits, but the queues finish in any order. A write committed later and finished first takes the event past the number of one that has not run yet. A list that waits for the earlier one then starts before it, a list that waits for both waits only for the higher number, and a list submitted afterwards finds no write to wait for and is held on the CPU. `value_event_early` counts the writes passed in this way that a pump saw: a lower bound, since a pump looks only now and then.

With an event a queue (`1`), one queue's command buffers raise it, one after the other, so a number is only reached once its write has run.

A wait goes to the GPU when its writer is at most 8 command buffers ahead on its queue; `2` lifts this. The limit on all queues together (48 in flight) stays, and so does the wait on the CPU at 42.

## Why the GPU cannot get stuck

A command buffer waits only for something committed before it: the command buffer before it on its queue, a number whose writer's command buffer is already committed, or a title fence value whose signal is. So no two can wait for each other. A value no committed list writes (one that never comes, a smaller one, one whose writer is held itself, two queues that wait for each other) is not waited for on the GPU: the queue stays held on the CPU, with every value of the switch. A command buffer that fails raises its events from the CPU, after its value writes.

Limits: the host must number the queue's command buffers itself (it does wherever Metal has residency sets); otherwise a wait goes to the GPU with at most 2 of the writer's command buffers in flight, as before. What the host reads from title memory when a list is let go (descriptor records, tables) is read before the awaited work has run, as for every wait that goes to the GPU.

## Counters

`BAREMETAL_TRACE_FRAME_TIME`, [GPU waits](BAREMETAL_TRACE_FRAME_TIME.md#gpu-waits-23): `value_event_early` must be 0 with the switch on, `value_events_own` above 0; `value_waits_ahead` and `value_ahead_saved` are above 0 only with `2`. `BAREMETAL_TRACE_HOLD=2` shows the order list by list, and is the check to rely on.

Its effect on the frame time has not been measured.

Code: `crates/baremetal-gpu/src/native/title.rs` (`GpuWaitLowering`, `pump`).

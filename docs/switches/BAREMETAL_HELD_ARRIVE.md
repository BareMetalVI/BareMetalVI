# `BAREMETAL_HELD_ARRIVE`

When a list that waits is looked at for the textures its constants name.

A list that waits for a value in memory, or behind such a list, is held on the CPU. A texture that its shaders take from
the descriptor heap at an index in a buffer must be made and filled before the list goes, and the title may write that
index while the list waits. So each submission looks at every waiting list again, on the submit thread alone.

With this switch no submission does. Once the waits of a list hold, the pump that lets it go looks at it first, a single
time, with the threads of `BAREMETAL_SYNC_NAMED_THREADS`. From then on the console's GPU could start the list, so what the
title writes for it is there. The order of the lists, and which of them go together, stay as they are. A list that nothing
holds back when it is submitted goes with the look of its submission, as before.

Its effect has not been measured yet.

It differed in the game on 25 December 2026: `verify` counted 4,685 view slots in 1,184 of 4,804 frames, with no GPU error
and 87 right pictures of 87. In 15 of the first 16 the title had written in between (`again=0`). Leave it off until that is
repaired.

## Values

- `0` (default): off.
- `1`: on. May be set for a phase of [`BAREMETAL_AB_SCHEDULE`](AB_SCHEDULE.md) without being set at launch.
- `verify`: as `1`, and each submission looks at the waiting lists as before. Right before lists go, this thread scans
  their commands once more: `held_arrive_differs` counts the view slots in which the look differs from that, and the log
  names the first ones, with `again=0` where a repeated look agrees, so that the title wrote in between.
  `held_arrive_missed` counts lists that two pumps in a row left although their waits held. Both should be 0. Times mean
  nothing then.

## Limits

- The look holds the title's lock, on the thread whose pump lets the list go: the submit thread, the timer's or one of the
  title's. `held_arrive_wait_us` is the longest it kept a list in a frame. Textures named for the first time are uploaded
  in it.
- A list whose wait is put on the GPU (`BAREMETAL_VALUE_EVENTS`) goes before its value is there, and is looked at then.
- A texture from title memory that only a waiting list names may be given up after 512 submissions, about 8 frames. The
  look makes it again.

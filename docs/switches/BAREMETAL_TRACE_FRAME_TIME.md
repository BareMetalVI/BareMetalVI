# `BAREMETAL_TRACE_FRAME_TIME`

Log a `frame time:` line at every present with where the host's wall time went.

## Default

Off.

## Values

- `1`: the frame line. Its fields are described in `docs/native-host-diagnostics.md` (search
  `BAREMETAL_TRACE_FRAME_TIME=1`).
- `2`: the frame line plus the GPU idle split below.
- `3`: the frame line without anything timed or counted per draw, dispatch or descriptor, for
  comparing frame times: those timers slow the submit thread (#23). It keeps the lock, submission,
  pacing, command buffer and present fields, `cpu_union`, `gpu_union`, `cmds`, `draws`, the counts
  of passes, the GPU
  wait counts and `pipe_offlock` (how long the title's threads, summed, spent on pipelines used for
  the first time: translating and linking their shaders and waiting for the compile, without the
  translation of compute shaders; `pipe_offlocks` counts the steps) (`Metric::light`), and the GPU
  idle split below. The steps of one command in 101 are timed all the same, see
  [the submit thread](#the-submit-thread). A field it does not measure is left
  out of the line, not written as 0. Barrier hazard tracking for compute dispatches still runs. Test:
  `frame_time::tests::the_light_level_keeps_the_frame_figures_and_drops_what_is_timed_per_draw`.

With any of them, every 64 presents a `dropped or zeroed work so far` line also gives run totals
of work the host drops or replaces with zeros (#17): `depth_rect_clears` (rectangle depth clears,
dropped), `zero_texture_reads` (texture reads that skipped an upload on the zeroed-texture guess),
`shaders_refused` (all shader refusals) and `unimplemented_zero` (unimplemented import calls that
returned 0). `tools/macos/run-summary.sh` reads it.

## GPU idle split (`=2`, `=3`)

Appended to each `frame time:` line: where the GPU's idle time goes. Over the command buffers
completed in the interval (not the presentation buffer), sorted by GPU start:

- `gpu_busy`: the union of their GPU intervals (unlike `gpu`, overlaps count once).
- `idle_starved`: the part of each gap in that union before the next buffer was committed. The GPU
  waited for the host CPU.
- `idle_sched`: the rest of the gap. The buffer was committed but started later: event waits such
  as the queue order event, scheduling.
- `idle_encode`: of `idle_sched`, the part before the kernel had the buffer. With
  `BAREMETAL_ENCODE_THREAD` "committed" is the hand-off to that thread, so this is what the GPU
  waited for the thread.
- `sched_lat`: commit to GPU start, summed. `in_flight_max`: the most buffers committed and not yet
  completed at once.
- `held_value`, `held_fence`, `held_action`: how long queue heads stayed held on the CPU before
  going on: on a memory value, on a fence Wait, and on a Signal or present not queued yet (a present
  waiting for its drawable).
- `event_wait`: for the title's fence events set in the interval, the time from
  `SetEventOnCompletion` to the set, whether or not the title blocked on them.
- `origin_wait`: the frame thread's sleeps to the next origin tick (`frame::wait`).

Commit times are `CACurrentMediaTime`, the clock of `GPUStartTime`. Off (`1` or unset): one
atomic load per command buffer and per pump. Test:
`frame_time::tests::idle_gaps_are_split_into_waiting_for_the_cpu_and_the_gpus_own`.

## The submit thread

- With `BAREMETAL_TRACE_PLACED=1`, within `drain_deferred`: `placed_queue` measures preparation under the lock. `placed_record`,
  `placed_tables`, `placed_search`, `placed_replaced`, `placed_made`, `placed_entry` and `placed_other`
  time the remaining steps. `placed_offlock` measures earlier preparation outside the drain.
  `covered_sweep` belongs to sync, when covered copies can be retired.
- These details overlap the steps above. `placed_find` times the overlap lookup, `placed_alloc`
  texture creation, `placed_view` new Metal views, and `placed_drop` release of tracked placed
  textures. `placed_set` includes reconciliation, any encode wait and `placed_commit` (publication).
- With `BAREMETAL_ENCODE_THREAD=1` and `BAREMETAL_ENCODE_LET_GO=1`, `BAREMETAL_PLACED_LET_GO=1`
  queues extra references to unshared roots and their cached views (`placed_kept`, including sync).
  `placed_freed` counts references dropped by encode handoffs. Local reclamation can also release them.
  `verify` compares the original references (`placed_checked`) to those collected for handoff,
  counts differing batches (`placed_wrong`) and releases locally.
- `submit_busy`: its jobs. Of it, `submit_held` is the title lock held by this thread (every
  `hold_*` of its own, `drain_deferred`, `drain_retired`) and `submit_lock_wait` its waiting for
  that lock; the rest runs without the lock (`sync_probe`, `sync_prepare` and what has no field).
  With `BAREMETAL_TRACE_STREAMING=1`, `sync_prepare_read` covers the caller's reads and batch overhead,
  `sync_prepare_wait` the join after its last job, and `sync_prepare_upload` the off-lock upload including
  its helpers. Each has `_textures` and `_bytes`. Read counts the caller's source jobs, wait counts all
  helper source jobs (including work overlapping the caller), and upload counts targets and staged texels.
- `submit_cpu`: the processor time of the thread that writes the line since the last one. Less than
  `submit_busy` is time it did not run in a job: waiting for a lock, or not scheduled.
  `submit_system`: the kernel's part of it, page faults for the most. `submit_slow_core`: its part
  on the slower type of core. `submit_instructions`, `submit_cycles`: what it ran in that time.
  `prep_cpu`, `prep_system`, `prep_slow_core`, `prep_instructions`, `prep_cycles`: the same during
  `prep`. All ten are 0 where macOS does not give a thread its counters.
- With `3` the preparation of a command (`prep_draw`, `prep_dispatch`, `prep_other`, with the counts
  `prep_draws`, `prep_dispatches`, `prep_others`) and its steps are timed for one command in 101 and
  counted 101 times, less what the timers cost: right as a mean over many frames, not for one.
  The steps: `prep_remirror` (table slots), `typed`, `args` with `prep_translated`, `prep_memory`,
  `prep_view_addr`, `prep_locks`, `prep_pairs` and `prep_root_args` in it, `prep_ranges`,
  `prep_resolve` (vertex, index and indirect buffers), and after the preparation `note_written`
  and `more_records`. Test: `frame_time::tests::a_step_counts_for_all_commands_without_what_the_timers_in_it_cost`.
- `prep_value_writes`: of `prep`, sorting the lists' value writes. `translate_guests`: handing the
  title's own descriptors to the GPU's translation, part of `execute` outside `prep`.

## GPU waits (#23)

What the frame's command buffers wait for on the GPU before they start:

- `gpu_waits_order`: the command buffer before on the same queue, on a shared event.
  `gpu_waits_order_fast`: the same on a plain event (`BAREMETAL_FAST_ORDER`). `kernel` falls with
  it: the kernel holds back a command buffer that waits for a shared event.
- `gpu_waits_fence`: a title fence value another queue's command buffer signals or the CPU does;
  `gpu_waits_fence_same_queue`: one this queue signals; `gpu_waits_fence_reached`: a value already
  reached, which costs no wait. `gpu_waits_fence_cbs`: the command buffers with at least one of the
  first two, so those `BAREMETAL_FAST_ORDER=1` leaves waiting on a shared event.
- `gpu_wait_rescues`: empty command buffers that raised plain events for the CPU, after a command
  buffer failed or at a stop.
- `order_fences`: fences made to order the encoders of a command buffer: one for each on an ordered
  queue, none once every queue has its own with `BAREMETAL_QUEUE_FENCE=1`.
- `lone_signals`, `lone_waits`: command buffers without any list, for a title Signal by itself and
  for the GPU waits before a present; they are part of `executes`. `execute_lone`: the submit
  thread's time in them.
- `refreshes_left`: due fence refreshes a sync or submit hold left to the next drop of the title
  lock (`BAREMETAL_LIST_TARGETS_LOCAL=1`). `fence_offlock_hits`: fence polls, waits and signals done
  without that lock (`BAREMETAL_FENCE_OFFLOCK=1`).
- `twin`: the look before each command for depth textures and their writable twins, as part of
  `execute`. `twin_bits`: commands it did the way of `BAREMETAL_TWIN_BITS=1`; `twin_fast_hits`: the
  other way. `twin_fast_mismatch`: submissions in which `verify` found another answer than the old scan.
- `value_event_early`: memory values whose event was past their number before the list that writes
  them had run, because another queue's later write was done first. A list waiting for one could
  start too early. Counted when a pump sees it, so there may be more. 0 with
  `BAREMETAL_VALUE_EVENTS`.
- `value_events_own`: command buffers that raised their own queue's event for the values they
  write (`BAREMETAL_VALUE_EVENTS=1`, `2`).
- `value_waits_ahead`: waits for a value put on the GPU more than 8 command buffers ahead of its
  writer (`BAREMETAL_VALUE_EVENTS=2`). `value_ahead_saved`: how much sooner that was than with the
  limit, summed over the lists, in milliseconds; time saved on the CPU's hold, not frame time.
- `value_late_pieces`, `value_late_slots`, `value_late_differs`, `value_late_named`, `value_late_missed`,
  `value_late_unjudged`: what [`BAREMETAL_VALUE_EVENTS=verify`](BAREMETAL_VALUE_EVENTS.md#verify) compared and found.
- `held_arrive_saved`: waiting lists that submissions no longer look at
  ([`BAREMETAL_HELD_ARRIVE`](BAREMETAL_HELD_ARRIVE.md)), each time one does not. `held_arrive_looks`: looks at lists whose
  waits hold, `held_arrive_lists`: the lists in them, `held_arrive`: their time, uploads included, on any thread.
  It is part of `sync_named_ensure` and, on several threads, of the `sync_named_split` fields as well.
  `held_arrive_wait_us`: the longest that the looks of one pump kept a list that could have gone, in microseconds.
  `held_arrive_differs`, `held_arrive_missed`: faults that its `verify` found.

## Draws and dispatches on the encode thread (#1023)

- `encode_draws`: that thread's time turning draws into Metal's calls (`BAREMETAL_ENCODE_DRAWS`), part of
  `encode_replay`. `encode_draws_moved`: how many draws.
- `encode_dispatches`: the same of dispatches and of the gates of indirect draws
  (`BAREMETAL_ENCODE_DISPATCHES`). `encode_dispatches_moved`: how many, a gated record counted as one.
- `encode_passes`: the same of whole render passes with their descriptors, gates and draws
  (`BAREMETAL_ENCODE_PASSES`), whose draws are then not in `encode_draws`. `encode_passes_moved`: how
  many. `encode_passes_checked`, `encode_passes_differs`: with `verify`, as below; the dispatches it
  moves too count as those of `BAREMETAL_ENCODE_DISPATCHES`.
- `encode_draws_back`: the submit thread's time taking both back afterwards, part of `execute`.
  `encode_draws_lists`: its time dropping their lists, which `execute`'s caller does without the switch.
- `build`: the submit thread's time making passes, draws and dispatches of the prepared commands, part of
  `execute`.
- `let_go`: the submit thread's time freeing the textures, views and buffers that finished command
  buffers held. `encode_let_go`: the encode thread's (`BAREMETAL_ENCODE_LET_GO`), part of
  `encode_replay`. `encode_let_go_moved`: how many objects it was given.
- `encode_draws_checked`: with `BAREMETAL_ENCODE_DRAWS=verify`, the draws whose calls both threads made
  and compared. `encode_draws_differs`: the render passes among them whose calls differed; a fault.
  `encode_dispatches_checked`, `encode_dispatches_differs`: the same of `BAREMETAL_ENCODE_DISPATCHES`.

## Baseline counters (#2)

Fields of the frame line (`1` and `2`):

- `copy_back`: copying GPU-written textures back into title memory (reading the title's copy,
  the GPU readback, both whole-texture hashes and the write), timed around the call.
  `copy_back_bytes`: bytes written back. The copy-back runs inside the `timer_fences` and
  `hold_fence` scopes: adding `copy_back` to them counts that time twice.

Lines logged once:

- `load time:` before the title starts: `read_ms` (reading the executable and its DLLs), `hash_ms`
  (hashing the executable), `sections_ms` (copying sections into the images), `imports_ms`
  (binding the imports) and `total_ms` (from the start of the load to this line).
- `dstorage totals:` at exit: `plain_bytes` copied by uncompressed requests, `packed_bytes` read
  and `decoded_bytes` written by compressed ones (zlib, BCPack or both), `read_cpu_ms` reading
  sources, `decode_cpu_ms` decompressing into destinations. Both are summed over the request
  workers, which run at once: CPU time, not wall time.
- `run totals:` at exit: `peak_footprint_mb`, the largest physical footprint the process had (the
  kernel's lifetime maximum, not a sample).

Off, these read no clock: the frame-line ones are `frame_time` timers, the others
`baremetal_core::trace_counters::Totals`.

## Ray structures that go (#1152)

- `rt_let_go`: structures let go with `BAREMETAL_METAL_RT_LET_GO`. `rt_again`: levels built again as a
  top level named them. `rt_copied_mb`: megabytes of the copies they are built from.
- `rt_given_up`: levels that went as the title has something else at their address by now, with the
  switch or without. `rt_laid_over`: those of them that the title laid another structure over, as only
  `BAREMETAL_BVH_SKIP=2` and `verify` see. `rt_misread`: instances that name one of these all the same; a fault.
  `rt_words_changed`: levels in use whose first words changed; no fault by itself.
- `rt_forced`: levels that went past the last limit though they cannot be built again.
- `rt_pauses`: pauses of refits begun after a slow command buffer. `rt_slow_other`: slow ones that began none
  with `BAREMETAL_METAL_RT_REFIT_PAUSE=grow`, as their own submission traces no ray.
- `rt_out_gone`, `rt_out_lost`, `rt_out_none`: instances that rays should meet and do not, as their
  level was let go, its command buffer failed, or nothing was built at its address; each a fault.

## Locked recording (#16)

While on, the log also names the switches that send list recording through the title lock
(`glue::FAST_RECORDING_OFF`) each time that set changes: `list-local recording: switches taking
the locked path switches=[...]`, so a breakdown says which path it measured. Test:
`list_local::tests::a_new_set_of_locked_switches_is_logged_once`.

## Origin

Frame time breakdown: #23. Idle split: roadmap item B1.2 (#745). Baseline counters: #2.

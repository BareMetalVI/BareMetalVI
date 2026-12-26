# `BAREMETAL_EXACT_FENCES`

A pass (compute, draws, copies, a clear) waits only for the passes whose memory it shares. Without
the switch every pass waits until the one before it has ended, needed or not.

## Default

`0`.

## Values

`1`: each pass of a submission waits, by a fence of each, for the passes before it that write what
it uses or use what it writes. What one of them waits for in turn needs no fence of its own.

- What a pass uses comes from its commands: render targets, vertices, indices, indirect records and
  counts, the memory of copies, and for programs the same as with `BAREMETAL_EXACT_ORDER`. A texture
  counts as a whole, with all its levels.
- What nothing can name counts as anything of its kind, textures or buffers.
- These passes wait for all before them, and all behind them wait for them: one that may use any
  texture and any buffer, one that uses more than 256 things, ray structure builds, the host's own
  passes (ambient light, upscaling), and every 128th pass.
- The boundary between two command lists stays a wait for everything.
- A fill of at most 8 bytes is a value the title or another queue may wait for. It waits for all
  before it.
- The wait of a draw pass is for its vertex stage, as without the switch.

`verify` keeps the order of `0`, makes the order of `1` for every submission and compares it with
what the title's own barriers name (`Barrier`, not the few `ResourceBarrier` calls):

- `exact_fences_missing`: barriers whose resource a later pass uses without waiting for those that
  used it before. Must be 0. Two uses of different parts of one buffer can be counted too.
- `exact_fences_unseen`: resources the title took to writing or reading and back while the host saw
  no such use of them, as with `BAREMETAL_EXACT_ORDER`.

Both are named in the log with those of `BAREMETAL_EXACT_ORDER` (`exact order:`, 64 lines in all).
Start `BAREMETAL_EXACT_ORDER` with `0` or `verify` beside it: its `1` moves the commands the
barriers stand between.

`BAREMETAL_AB_SCHEDULE` switches it inside a run, from the next submission on. It must also be set
at launch: with `1` or `verify` Metal does not track the buffers of the title's memory, which are so
few that by its own order nearly every pass would wait for the copies before it. A phase that has
the switch off then keeps today's order, but not Metal's second look at it.

It needs the pool's residency set (`BAREMETAL_METAL_RESIDENCY_SETS=1`).

## Measured effect

`exact_fences_left` on the `frame time:` line counts the passes that do not wait for the one before
them, `exact_fences` is the time the submit thread takes for it. A replay of a captured street
frame's passes took 0.77 ms less for it on top of `BAREMETAL_EXACT_ORDER`. Not measured in a run
yet.

# Make a stop final, and measure what it cannot refund (#530)

## What the evidence says

Issue #530: a stop after a GPU hang can leave 20 to 40 GB of GPU memory owned by no
process until a reboot. `docs/native-host.md` (#357, #20) already records the
mechanism: a hung command buffer is never reported on by the GPU, the kernel keeps
its resources, and the driver holds them after the process exits. The notes end with
the conclusion: "a stop cannot give the memory back while the GPU still runs work
that does not end; only not starting that work does."

So this issue cannot be closed by a shutdown routine. Two things are still ours to
fix, and both are prerequisites for closing it:

1. **The stop is not final.** `stop_gpu` drains the command buffers in flight, empties
   the residency sets, and then returns. Before `process::exit`, the app spends up to
   8 s saving pipeline archives while the title's threads keep running and submitting.
   Any command buffer committed in that window is in flight at exit, untracked by the
   drain, and recorded after the residency sets were stopped, so its residency is
   whatever was left. This is a real hole in every stop path (SIGINT, SIGTERM,
   SIGHUP, and the fatal-fault hook).
2. **The stop cannot say what it left running.** The log gives counts and ages
   (`in_flight=4 left=4`), not bytes. Nothing says whether emptying the sets moved
   the driver's number, so a tester's incident cannot be attributed.

## What changes

- `crates/baremetal-metal/src/gfx.rs`: a process-wide `STOPPING` flag. The app sets it
  before `stop_gpu` on both paths. `Metal::submit_passes` checks it at entry and again
  immediately before each command buffer commits, and `try_present` refuses likewise, so
  a submission that was already encoding when the stop began never commits.
- `crates/baremetal-metal/src/gfx.rs`: remember the `MTLDevice` weakly, as the events
  and sets already are. At stop, log `device_mb_before` and `device_mb_after` from
  `currentAllocatedSize`, next to the sets and bytes already logged. That is the
  device's own count: it says what the device still holds when the stop runs, not what
  the kernel keeps after the process exits (`ioreg`'s number, from outside).
- `apps/baremetal/src/main.rs`: set the flag before `stop_gpu` in the signal thread and
  in the fatal-fault hook.
- Tests: the flag refuses a submission and can be cleared between tests (the flag is
  process-wide, the tests run one at a time); the device tracker reports bytes for a
  live device and nothing once it is gone; a stop still empties every tracked set.

## Decided seams

- The flag is set by the app, not inside `stop_gpu`. Stopping is a process decision,
  and `stop_gpu` stays callable from tests without poisoning the rest of the suite.
- No new switch. The stop logs are one line each and only run while exiting.
- No docs edit: `docs/native-host.md` and `native-host-2.md` are frozen (#553). The
  findings go in this plan and in the issue.

## Verification

- `cargo test -p baremetal-metal` on the native arm64 host (the stop tests need Metal).
- `cargo test -p baremetal-gpu --lib` (the host builds against the backend trait).
- The Windows clippy gate and `cargo xtask policy`, as every pull request.
- Not a game run: the change only touches the exit path. A headless run can be done
  after merge to watch the new stop line, but it cannot reproduce the strand without a
  hang, and hanging this 24 GB Mac on purpose is not acceptable.

## Out of scope, deliberately

- Freeing the hung command buffers' memory. That needs the GPU to complete or the
  channel to reset; no user-space API does it. #529 (the hang) is the real fix.
- Chunking residency sets to bound what one hung command buffer pins. Worth a separate
  issue with a measurement plan; a blind change to the 17 GB world set on a P0 is not.
- A CPU cap on `ExecuteIndirect`'s `MaxCommandCount`. Found while reading: `max` is used
  directly in a loop, so a corrupt count hangs the host. Separate issue, not #530.
- `debug_read_depth`'s synchronous diagnostic blit, which commits and waits inside its
  own call and registers no flight. It is reachable only through the passtex and
  flow-texture trace switches.

## Risks

- The flag is global: any test that sets it must clear it. Use one helper and keep the
  tests serial (the crate already runs one thread).
- `currentAllocatedSize` counts the device's resources, not the kernel's; it is evidence,
  not the done bar. The issue's `ioreg` check stays the acceptance test.
- PR #399 touches `gfx.rs` and `host.rs` too. Rebase after it lands if the conflict is not
  mechanical.

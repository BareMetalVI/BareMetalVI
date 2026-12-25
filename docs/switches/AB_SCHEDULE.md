Set `BAREMETAL_AB_SCHEDULE='PLAIN_READS=0;60s'` to trace an A/B session.
Phase A uses the listed values. Phase B inverts them. Phases alternate at
successful presents until exit. Use whole seconds greater than 1. Separate
assignments with commas. The `BAREMETAL_` prefix is optional in each assignment.

For more than two phases, separate their sets with `/`. They take turns as listed,
and nothing is inverted: `SUBMIT_LOOKAHEAD=1/SUBMIT_LOOKAHEAD=0,PLAIN_READS=0/PLAIN_READS=1;15s`
has three. A switch that a set does not name keeps its launch value in it.

To start in a scene, set `BAREMETAL_AB_SCHEDULE='@/absolute/path/to/schedule'`.
Start with the file absent. When the scene is ready, atomically rename a file
containing `PLAIN_READS=0;60s` to that path. The next poll arms it within one
second of presenting. The schedule loads once. Keep the scene and camera fixed.

Live switches are `BAREMETAL_PROBE_ONCE_A_FRAME`, `BAREMETAL_PLAIN_READS`,
`BAREMETAL_TEXTURE_HELPERS`, `BAREMETAL_ENCODE_THREAD`, `BAREMETAL_ENCODE_DRAWS`, `BAREMETAL_ENCODE_DISPATCHES`,
`BAREMETAL_ENCODE_LET_GO`,
`BAREMETAL_HIT_SKIP`, `BAREMETAL_BVH_SKIP`, `BAREMETAL_RAY_QUERIES`, `BAREMETAL_SHADER_OPT_B`,
`BAREMETAL_SYNC_NAMED_THREADS`,
`BAREMETAL_ARG_PLAN`, `BAREMETAL_BAKE_HELD_FIRST`, `BAREMETAL_SUBMIT_LOOKAHEAD` (`1` is `frame`),
`BAREMETAL_SUBMIT_LEAD`, `BAREMETAL_HELD_ARRIVE`,
`BAREMETAL_SLOT_RUNS`, `BAREMETAL_SLOT_VIEWS`, `BAREMETAL_SLOT_COPIES`, `BAREMETAL_TYPED_ONCE`, `BAREMETAL_KEEP_TYPED_VIEWS`,
`BAREMETAL_COVERED_LEVELS`, `BAREMETAL_COVERED_NAMED`,
`BAREMETAL_CHECK_EARLY`, `BAREMETAL_COMPUTE_BARRIER_AFTER`, `BAREMETAL_FAST_ORDER`, `BAREMETAL_RENDER_FOLD_CLEARS`, `BAREMETAL_QUEUE_FENCE`, `BAREMETAL_LIGHT_LAYERS`,
`BAREMETAL_SYNC_NAMED_OFFLOCK`, `BAREMETAL_VALUE_EVENTS`, `BAREMETAL_DRAW_DISTANCE`,
`BAREMETAL_CROWD_DENSITY`, `BAREMETAL_TRAFFIC_DENSITY`, and `BAREMETAL_TITLE_ASYNC`. Started helpers wait idle while off.
`BAREMETAL_COMPUTE_BARRIER_AFTER=1` here turns on the list given at launch, or the
default one.
`BAREMETAL_SYNC_NAMED_OFFLOCK` must also be set at launch: the buffer registry its
scan reads is kept from the start, also while a phase has it off. So must
`BAREMETAL_FAST_ORDER`: its plain events are made with the queues, and signalled also
while a phase waits on the shared ones. `BAREMETAL_VALUE_EVENTS` must be set at launch to the
value to try: in a schedule `1` is that value and `0` the one below it. The last three must also be set at launch, to
their scale: in a schedule `1` is that scale and `0` the title's own. People and
vehicles come and go slowly, so give those two long phases.
`BAREMETAL_SMALL_CUTS` is live as well; its `verify` checks run only when set at launch.
`BAREMETAL_SHADER_OPT_B` must be set at launch, to the bits of the second form: `1` is that form.
`BAREMETAL_SHADER_OPT_B_PICK` gives each phase in turn the programs that run it.
`BAREMETAL_BVH_SKIP` must be `1` at launch.
`BAREMETAL_COVERED_LEVELS=1` in a phase brings back no texture given up in an earlier one.
`BAREMETAL_RAY_QUERIES` must be `1` at launch and named in the switch itself, not in a file it
points to: the ray programs bound in earlier runs are then made with the title's own walk too, and a
phase with `0` dispatches that (`second_form` counts them). Leave `BAREMETAL_BVH_SKIP` off with it.
With `BAREMETAL_RAY_COUNT` a program that writes to images only is dispatched with both walks each
time, the phase's walk last: both count the same rays (`own_walk` in the log); times mean nothing then.
`BAREMETAL_SYNC_NAMED_THREADS` and `BAREMETAL_SUBMIT_LEAD` must also be set at launch: `1` in the
schedule stands for their launch value.
`BAREMETAL_METAL_RT_REFIT` and `BAREMETAL_METAL_RT_TOP_REFIT` must be set at launch: `1` in the
schedule is their launch value, and in a phase with `0` every structure is built in full.
`BAREMETAL_METAL_RT_REFIT_BUNCH` too; let a phase without it come after one with full builds only,
since the levels keep the turns they had.
`BAREMETAL_METAL_RT_HOLD` too: a phase with it builds no structure, and its rays all miss.
`BAREMETAL_LIST_TARGETS_LOCAL` is live. `BAREMETAL_FENCE_OFFLOCK` and `BAREMETAL_TWIN_BITS` too, in a run
started with them on: the list of fences is made at the start, and a descriptor heap gets the form of its
maps when it is made. A phase with `TWIN_BITS=0` searches the index over those maps, a little dearer (up to
0.1 ms a frame in the benchmark) than in a run without the switch.
`BAREMETAL_TITLE_QOS` needs `fixed` at launch: `1` is `fixed` and `0` the default priority, which
is what `submit` gives in a run without a window, but not in the app in front.

`BAREMETAL_TITLE_ASYNC` must be `0` at launch: in a schedule `1` is the title's own async compute and `0`
none. The three or four frames on their way when a phase begins are still of the old kind; `title async compute`
in the log marks the change, which costs one frame the overlap of the title's two threads. It comes only in
play: a loading screen keeps the byte it began with.

`BAREMETAL_TEXTURE_WRITE_WATCH` is launch-only because texture baselines persist.
`DESCRIPTOR_BATCH_SYNC`, `AMBIENT_LIST_LOCAL`, and `TIMER_COALESCE_PUMP` are
launch-only on their candidate branches. They affect heap creation, command
recording, and timer handoffs, respectively.

Run `tools/macos/run-summary.sh <log>` for wall time, median frame time, p5 FPS,
and median CPU terms by phase. The report excludes the first five seconds of
each phase (`ab_settled=0`), so all of a phase of 5 s or less: for those, count the
time and the frames since the `ab phase` line. CPU terms can overlap. GPU completions
count when callbacks run.

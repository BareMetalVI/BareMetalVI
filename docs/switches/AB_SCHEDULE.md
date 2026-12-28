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
`BAREMETAL_FILMS_FAST_LOOK`,
`BAREMETAL_TEXTURE_HELPERS`, `BAREMETAL_ENCODE_THREAD`, `BAREMETAL_ENCODE_DRAWS`, `BAREMETAL_ENCODE_DISPATCHES`,
`BAREMETAL_ENCODE_LET_GO`, `BAREMETAL_ENCODE_PASSES`,
`BAREMETAL_HIT_SKIP`, `BAREMETAL_BVH_SKIP`, `BAREMETAL_RAY_QUERIES`, `BAREMETAL_SHADER_OPT_B`,
`BAREMETAL_SYNC_NAMED_THREADS`, `BAREMETAL_SYNC_NAMED_AHEAD`,
`BAREMETAL_ARG_PLAN`, `BAREMETAL_BAKE_HELD_FIRST`, `BAREMETAL_SUBMIT_LOOKAHEAD` (`1` is `frame`),
`BAREMETAL_SUBMIT_LEAD`, `BAREMETAL_HELD_ARRIVE`,
`BAREMETAL_SLOT_RUNS`, `BAREMETAL_SLOT_VIEWS`, `BAREMETAL_SLOT_COPIES`, `BAREMETAL_SLOT_NAMED`, `BAREMETAL_SLOT_THREADS`, `BAREMETAL_SPAN_INDEX`, `BAREMETAL_KEEP_COVER`, `BAREMETAL_KEEP_COVER_WIDE`, `BAREMETAL_MIRROR_CACHE_KEEP`, `BAREMETAL_LOADED_ENTRIES`, `BAREMETAL_GROWN_RESIDENT`, `BAREMETAL_ONE_ADDRESS`, `BAREMETAL_OWN_RANGE`, `BAREMETAL_PLACED_SIZES`, `BAREMETAL_TYPED_ONCE`, `BAREMETAL_KEEP_TYPED_VIEWS`, `BAREMETAL_TEXELS_STAY`, `BAREMETAL_TABLE_PAGES`, `BAREMETAL_TEXTURE_AT_USE_FAST` (`0` to `3`), `BAREMETAL_LOADED_RESIDENT`,
`BAREMETAL_COVERED_LEVELS`, `BAREMETAL_COVERED_NAMED`,
`BAREMETAL_VERTEX_STRIDE`, `BAREMETAL_PASS_TIMING_BY_PROGRAM`, `BAREMETAL_CHECK_EARLY`, `BAREMETAL_EXACT_ORDER`, `BAREMETAL_EXACT_FENCES`, `BAREMETAL_COMPUTE_BARRIER_AFTER`, `BAREMETAL_FAST_ORDER`, `BAREMETAL_RENDER_FOLD_CLEARS`, `BAREMETAL_QUEUE_FENCE`, `BAREMETAL_LIGHT_LAYERS`, `BAREMETAL_WHOLE_WIRES`,
`BAREMETAL_SYNC_NAMED_OFFLOCK`, `BAREMETAL_VALUE_EVENTS`, `BAREMETAL_DRAW_DISTANCE`,
`BAREMETAL_CROWD_DENSITY`, `BAREMETAL_TRAFFIC_DENSITY`, `BAREMETAL_TITLE_ASYNC`,
`BAREMETAL_SUN_SHADOW_CHECKER`,
`BAREMETAL_PLACED_LET_GO`, `BAREMETAL_LOADED_BATCH`, `BAREMETAL_KEEP_COVER_LOCAL`, `BAREMETAL_COVER_AGAIN`, `BAREMETAL_TEXTURE_HASH_REUSE`,
`BAREMETAL_TEXTURE_SPLIT`, `BAREMETAL_PLACED_INDEX`, `BAREMETAL_KEY_LISTS`,
`BAREMETAL_FRAME_PACE_TARGET`, `BAREMETAL_PRESENT_INTERPOLATION`, `BAREMETAL_WRITTEN_BEFORE_SYNC`, `BAREMETAL_DISPLAY_SYNC`,
`BAREMETAL_RESIDENCY_DEAD_LIST`, `BAREMETAL_PRESENT_BESIDE`, `BAREMETAL_PRESENT_LOWER_EDGE`, `BAREMETAL_PRESENT_INTERPOLATION_FACTOR` (`1` is the value of the launch, `0` is `2`), `BAREMETAL_PRESENT_MADE_SIZE` (`1` is the value of the launch, `0` is `100`), and `BAREMETAL_PRESENT_ROAD_EDGE`. Started helpers wait idle while off.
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
`BAREMETAL_BVH_SKIP` must be `1` at launch, or `2` for a schedule with `2`. Started with `2`, a phase with `0` is
one with `1`, and the title's copies stay left out in it: it shows a little less than `2` wins.
`BAREMETAL_COVERED_LEVELS=1` in a phase brings back no texture given up in an earlier one.
`BAREMETAL_RAY_QUERIES` must be `1` at launch and named in the switch itself, not in a file it
points to: the ray programs bound in earlier runs are then made with the title's own walk too, and a
phase with `0` dispatches that (`second_form` counts them). Leave `BAREMETAL_BVH_SKIP` off with it.
With `BAREMETAL_RAY_COUNT` a program that writes to images only is dispatched with both walks each
time, the phase's walk last: both count the same rays (`own_walk` in the log); times mean nothing then.
`BAREMETAL_SYNC_NAMED_THREADS`, `BAREMETAL_SLOT_THREADS` and `BAREMETAL_SUBMIT_LEAD` must also be set at launch: `1` in the
schedule stands for their launch value. `BAREMETAL_SYNC_NAMED_AHEAD` needs the first of them.
`BAREMETAL_FRAME_PACE_TARGET` too, to another number than its default: `0` is the default.
`BAREMETAL_METAL_RT_REFIT` and `BAREMETAL_METAL_RT_TOP_REFIT` must be set at launch: `1` in the
schedule is their launch value, and in a phase with `0` every structure is built in full.
`BAREMETAL_METAL_RT_REFIT_BUNCH` too; let a phase without it come after one with full builds only,
since the levels keep the turns they had.
`BAREMETAL_METAL_RT_HOLD` too: a phase with it builds no structure, and its rays all miss.
`BAREMETAL_METAL_RT_ZERO_TINY` must be `1` at launch as well.
`BAREMETAL_LIST_TARGETS_LOCAL` is live. `BAREMETAL_FENCE_OFFLOCK` and `BAREMETAL_TWIN_BITS` too, in a run
started with them on: the list of fences is made at the start, and a descriptor heap gets the form of its
maps when it is made. A phase with `TWIN_BITS=0` searches the index over those maps, a little dearer (up to
0.1 ms a frame in the benchmark) than in a run without the switch.
`BAREMETAL_VERTEX_STRIDE` must be `count` or `1` at launch, from where on the pipelines note the strides of
their layouts: `1` in a schedule draws with the strides bound, `0` with the layouts'.
`BAREMETAL_PASS_TIMING_BY_PROGRAM` with `BAREMETAL_PASS_TIMING=summary/8` at launch gives clean phases and phases by program in one
run: `PASS_TIMING_BY_PROGRAM=0/PASS_TIMING_BY_PROGRAM=0/PASS_TIMING_BY_PROGRAM=0/PASS_TIMING_BY_PROGRAM=1/PASS_TIMING_BY_PROGRAM=1;10s`.
Of the `pass timing` lines, one every 10 s, only those count whose 10 s lie inside a phase with `1`.
`BAREMETAL_TITLE_QOS` needs `fixed` at launch: `1` is `fixed` and `0` the default priority, which
is what `submit` gives in a run without a window, but not in the app in front.

`BAREMETAL_SUN_SHADOW_CHECKER` must be `1` at launch: in a schedule `0` is the title's own.
`BAREMETAL_PLACED_LET_GO` and `BAREMETAL_PLACED_INDEX` must be on at launch too: with `PLACED_INDEX=0` the index is kept up,
but not asked.

`BAREMETAL_TITLE_ASYNC` must be `0` at launch: in a schedule `1` is the title's own async compute and `0`
none. The three or four frames on their way when a phase begins are still of the old kind; `title async compute`
in the log marks the change, which costs one frame the overlap of the title's two threads. It comes only in
play: a loading screen keeps the byte it began with.

`BAREMETAL_PRESENT_INTERPOLATION` must be `on` or `scene` at launch: in a schedule `1` is that and `0` presents without
it. `present_lag` on the `frame time:` line, in both phases, is how long after the title's present call the
real picture was drawn on its drawable. The first two frames of a phase with `1` show no generated picture.

`BAREMETAL_DISPLAY_SYNC` must be `1` at launch. The `display sync:` lines say in both phases on which refreshes
the pictures came up; a line ends with the phase. `BAREMETAL_PRESENT_LOWER_EDGE` must be `1` at launch too:
`interp_edge_px` on the `frame time:` line counts the pixels it changed, and `interp_gpu` has its price.
The same goes for `BAREMETAL_PRESENT_ROAD_EDGE` with `interp_road_px`; where both are `1` it is the one drawn. Both work on
MetalFX's pictures alone (`BAREMETAL_PRESENT_MORE_METALFX=1`).
`BAREMETAL_PRESENT_INTERPOLATION_FACTOR` must be `3` or `4` at launch: in a schedule `1` is that and `0` is `2`. `interp_more`
counts the pictures made beside the one halfway (by the title's motion, or with `BAREMETAL_PRESENT_MORE_METALFX=1` by MetalFX), `interp_shown` all that were shown. `BAREMETAL_PRESENT_MADE_SIZE` must be
under `100` at launch; `interp_smaller` counts its frames, `interp_gpu` has its gain. The first four frames of its phases show no made picture.
`BAREMETAL_PRESENT_BESIDE` takes `0` to `2` in turns and works from `0` at launch too: `interp_beside` counts the pictures
made from a copy of the title's depth (`1`) or on a queue of their own (`2`), `interp_waits` those made the usual way all the
same, `interp_held` our command buffers on the title's queue that found the last made picture not done. `interp_shared` is
the part of `interp_gpu` in which command buffers of the title's ran too, also with `0`: the wait that is saved. There is no
`verify`: MetalFX keeps a history, so the other way would need a second interpolator fed with every picture, and its time
would hide what is measured. The tests of `present_interp.rs` and `present.rs` compare the pictures byte by byte instead.

`BAREMETAL_TEXTURE_WRITE_WATCH` is launch-only because texture baselines persist.
`DESCRIPTOR_BATCH_SYNC`, `AMBIENT_LIST_LOCAL`, and `TIMER_COALESCE_PUMP` are
launch-only on their candidate branches. They affect heap creation, command
recording, and timer handoffs, respectively.

Run `tools/macos/run-summary.sh <log>` for wall time, median frame time, p5 FPS,
and median CPU terms by phase. The report excludes the first five seconds of
each phase (`ab_settled=0`), so all of a phase of 5 s or less: for those, count the
time and the frames since the `ab phase` line. CPU terms can overlap. GPU completions
count when callbacks run.

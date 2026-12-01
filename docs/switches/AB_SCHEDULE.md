Set `BAREMETAL_AB_SCHEDULE='PLAIN_READS=0;60s'` to trace an A/B session.
Phase A uses the listed values. Phase B inverts them. Phases alternate at
successful presents until exit. Use whole seconds greater than 5. Separate
assignments with commas. The `BAREMETAL_` prefix is optional in each assignment.

To start in a scene, set `BAREMETAL_AB_SCHEDULE='@/absolute/path/to/schedule'`.
Start with the file absent. When the scene is ready, atomically rename a file
containing `PLAIN_READS=0;60s` to that path. The next poll arms it within one
second of presenting. The schedule loads once. Keep the scene and camera fixed.

Live switches are `BAREMETAL_PROBE_ONCE_A_FRAME`, `BAREMETAL_PLAIN_READS`,
`BAREMETAL_TEXTURE_HELPERS`, and `BAREMETAL_DESCRIPTOR_BATCH_SYNC`.
Started helpers wait idle while off. Descriptor check mode stays active for
the whole run when selected at launch.

`BAREMETAL_TEXTURE_WRITE_WATCH` is launch-only because texture baselines persist.
`AMBIENT_LIST_LOCAL` and `TIMER_COALESCE_PUMP` are launch-only on their
candidate branches. They affect command recording and timer handoffs.

Run `tools/macos/run-summary.sh <log>` for wall time, median frame time, p5 FPS,
and median CPU terms by phase. The report excludes the first five seconds of
each phase. CPU terms can overlap. GPU completions count when callbacks run.

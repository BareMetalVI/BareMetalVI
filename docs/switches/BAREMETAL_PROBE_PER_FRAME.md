# BAREMETAL_PROBE_PER_FRAME

On by default (a kill switch, #23); `BAREMETAL_PROBE_PER_FRAME=0` turns it off. The hot and blank texture probes (`PROBE_BUDGET`, 2 ms a round, off-lock and locked) share one budget per frame, two rounds' worth, instead of getting one per submission. A submission after the frame's budget is spent probes only `MIN_SYNC_HOT` (32) textures a round. With `=0`, every submission gets the whole budget again, as before #653.

Before the title's first present (loading) no frame ends, so a spent budget would never refill. There the budget stays per submission (`probe_frame_now`; test `offlock_probe_per_frame_spares_the_frames_before_the_first_present`).

Measured in #653 on an M5 Pro (Series S, Rosetta, street save, warm cache, one binary, runs alternated A C C A): a settled world frame went from 257.6 to 235.0 ms, `sync_probe` from 47.9 to 9.7 ms, and probe reads from about 20,400 to 2,400 a frame, with the same picture. A second round on the same Mac, with builds running beside the game, gave a smaller gain (288.0 to 281.8 ms).

Risk, from the test in #23: with 3,500 to 8,000 blank textures, a write can be noticed 3 to 5 frames late instead of 1, and two movie planes far apart in the list can land in different frames. The background scanner still reads everything. Movies were not checked.

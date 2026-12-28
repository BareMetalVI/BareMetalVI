# `BAREMETAL_SHADER_OPT_B`

A second form of the compute programs, to compare two sets of `BAREMETAL_SHADER_OPT` bits inside one run (#745).

## Default

Unset: one form, as always.

## Values

A decimal sum of `BAREMETAL_SHADER_OPT` bits. The second form has them besides the launch value's: it can add a bit, not
take one away. Only bits the translator also reads from `Options::shader_opt` do anything: 1, 8, 16, 2048, 65536, 131072, 524288, 2097152,
4194304, 8388608, 16777216, 33554432 and 8192.

8192 is made for this switch: the second form of a program that writes a buffer goes without the converter's bounds
checks and has its own. The first form stands in at each dispatch where a buffer is shorter than the second's reads at
fixed offsets. It too needs `BAREMETAL_COMPUTE_BARRIER_AFTER=1`.

2147483648 is the host's: the second form goes without the bounds checks that `BAREMETAL_TYPED_WRITES_UNCHECKED` leaves
out. Like that switch it needs `BAREMETAL_COMPUTE_BARRIER_AFTER=1`, or its phases get more barriers.

## What it does

Before the title starts, every compute program earlier runs bound is translated with these bits too. Where the code or the
bounds checks differ, a second pipeline is made. Every dispatch of the program then runs the second form. The form is
picked once a submission, at the pipeline alone: arguments, group counts, barriers and all other work of the CPU are the
first form's.

`BAREMETAL_AB_SCHEDULE='SHADER_OPT_B=1;3s'` changes between the second form (`1`) and the launch form (`0`) inside a run.
Two runs with the same settings differ by up to 0.7 ms of GPU time a frame, so a pair of runs cannot show less.

`BAREMETAL_SHADER_OPT_B_PICK` finds the one program whose second form does something wrong: see
[its page](BAREMETAL_SHADER_OPT_B_PICK.md).

- `second_form` on the `frame time:` line counts the dispatches that ran a second form. It is 0 in the phases without.
- `second_short` counts those that ran the launch form because of a short buffer (bit 8192). The first one of each program
  is in the log: `runs its first form where a view is short`, with the table entry, the bytes needed and what was found.
- The log line `compute programs in two forms` says how many programs have one before the title starts.
- `BAREMETAL_PASS_TIMING=1` with `BAREMETAL_PASS_TIMING_BY_PROGRAM=1` lists the second form under the program's name and
  ` second`. It ends a pass at every change of program, which costs GPU time itself: compare `gpu_union` in a run without it.

## Limits

These keep the launch form in every phase: pixel, mesh and vertex programs, a compute program first bound in this run, and
dispatches by thread counts. So does a program that takes other arguments or another group size with the bits, with a
warning. The first run with a new value compiles every program that differs before the title starts (826 took 167 s), later
runs take them from the pipeline archive. A second form takes about 0.4 MB of memory.

## Origin

Added for #745. Tests: `shader_tests::the_second_form_of_a_program_is_found_by_its_first`,
`mirror_tests::a_dispatch_runs_the_second_form_of_its_program`,
`mirror_tests::a_second_form_runs_where_its_views_are_long_enough`.

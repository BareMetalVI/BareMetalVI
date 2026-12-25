# `BAREMETAL_SHADER_OPT_B_PICK`

Which programs run the second form of [`BAREMETAL_SHADER_OPT_B`](BAREMETAL_SHADER_OPT_B.md), to find in one run the program
whose second form breaks the picture (#745).

## Default

Unset: all of them.

## Values

A list with commas, one entry for each phase of `BAREMETAL_AB_SCHEDULE` in turn, from the start again after the last. It counts
only in phases with `SHADER_OPT_B=1`. A program's place is its rank, from 0, among the hashes of all programs with a second form.

| Entry | Programs that run their second form |
|---|---|
| `0` | all |
| `1` to `10` | those whose place has bit 0 to bit 9 set |
| `11` to `20` | those whose place has bit 0 to bit 9 clear |
| `cbf9b65f` | the program whose hash starts so |
| `-cbf9b65f` | all others |

## What it does

The fault shows in the phases that take the culprit. Entries `1,11,2,12,3,13,...` spell its place: the fault in `3` and not
in `13` says bit 2 is set. The fault in both, or in neither, means more than one program.

- The log line `second forms by place` lists `place:program` before the title starts.
- Each `ab phase` line ends in the entry that runs, and `second_form` on the `frame time:` line counts the dispatches.

## Origin

Added for #745. Tests: `ab::tests::a_pick_takes_programs_by_place_or_by_name`,
`shader_tests::the_second_form_of_a_program_is_found_by_its_first`.

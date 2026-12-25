# `BAREMETAL_BAKE_HELD_FIRST`

Held lists keep what the scan of their own submission found, instead of being scanned again (#167).

## Do not use it yet

On 25 December 2026 `verify` reported missing textures in 2 of 2,906 frames of a run with hardware rays: in those two the
second scan found buffers and textures that the first had not. The check may be at fault, not the lists: its scan keeps
decoded views from earlier frames and knows them again by the first half of an entry, which the first scan does not do.
Before the switch is used, give the check a scan object of its own, without old views, and have a run with `verify` that
reports nothing.

## Values

- `0` (default): off.
- `1`: on.
- `verify`: also scans held lists again, and counts and reports what the first scan had missed.

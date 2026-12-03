`BAREMETAL_KEYS_FILE=<path>` feeds keys to the title through the same GameInput
path as the keyboard, so it works headless and windowed alike, with or without
focus. Each line of the file is one step; `#` starts a comment:

```
wait_frames:1100   # the lines after it wait until the title has presented 1100 frames in all
wait:3000          # then 3 s of wall-clock, from when this line is reached
W:5000             # hold W for 5000 ms
L:800              # held together with W: a key line does not wait for the one before
wait:5000          # to put keys in order, wait between them
Enter              # a bare key is held 0.2 s
```

Keys are a letter or a digit (either case), `Enter`, `Esc`, `Tab`, `Back`,
`Up`, `Down`, `Left` and `Right`. On the stand-in pad, `W` `A` `S` `D` are the
left stick and `I` `J` `K` `L` the right stick (the camera).

`wait_frames` counts the title's presents, the numbers of the log's frame lines.
Logos, menus and loading screens count; the shader warm-up presents nothing, so
a script that starts with `wait_frames` waits it out where a wall-clock wait
fires into it. Take the number from an earlier run's log of the same save and
console.

The file is read at most every 100 ms and the title reads input once a frame,
so hold keys for 200 ms or more. A hold of 0 ms is an error.

By default the lines already in the file when the run starts are skipped, so
one file can serve several runs: append lines while the game runs
(`echo Enter >> <file>`). A line that cannot be read is logged with its line
number and skipped. A file that gets shorter is read again from its start,
with nothing queued.

With `BAREMETAL_KEYS_FILE_FROM_START=1`, the lines already in the file run too,
so a script can be written before the run. They are checked as a whole first:
one bad line and none of them run. Lines appended later still run.

For pass-trace captures in a scripted run, use `BAREMETAL_TRACE_PASSES_WHEN`
(a trigger file) or `BAREMETAL_TRACE_PASSES_EVERY`.

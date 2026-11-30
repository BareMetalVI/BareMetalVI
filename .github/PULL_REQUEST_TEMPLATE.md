## What this changes

<!-- One change per pull request, against `main`. Name the issue it is for: Refs #123 (or Closes #123). -->

## How it was tested

- [ ] `cargo test --target x86_64-apple-darwin -p baremetal-hle -p baremetal-loader -p baremetal`
- [ ] `cargo clippy --workspace --all-targets --locked --target x86_64-pc-windows-gnullvm -- -D warnings`
- [ ] Ran the game (say how far it got), or not needed

## Switch

<!-- The `BAREMETAL_*` variable that turns this change on, and its default. New behaviour starts off by default.
     Write "none" if the change needs no switch (a plain fix, a test, docs). -->

- Variable: `BAREMETAL_...`
- Default: off

## Measurement

<!-- For a performance change. Otherwise write "not a performance change". -->

| | Before | After |
| --- | --- | --- |
| Scene or save | | |
| Duration of the run | | |
| FPS | | |
| GPU ms per frame | | |

## Evidence

<!-- A log excerpt, a run summary or a Metal capture summary that shows the result.
     No game content: no screenshots of the game, no game files, no dumps. -->

## Checklist

- [ ] No game files, game code, disassembly listings or SDK files are included
- [ ] Guesses about undocumented console behaviour are marked in the code and in docs/native-host.md
- [ ] New diagnostics are behind a `BAREMETAL_*` variable and documented

# Contributing to BareMetalVI

The goal: the title running natively on an Apple Silicon Mac, from a copy the player owns.

## The one rule

**Nothing from the game is ever committed or posted.** That covers executables, DLLs, shaders, textures, audio, keys, dumps, decrypted files, disassembly listings and screenshots of game content. The same goes for Microsoft's GDK and Apple's SDK files (the Metal Shader Converter is installed by each user, never vendored). `cargo xtask policy` checks this. Pull requests that break it are closed. (Reading the GDK locally as a reference is fine and approved for the team: see AGENTS.md, "The GDK reference".) Findings such as "the boot waits on the record at this address" are fine and welcome; copied code or bytes are not.

## Set up

Follow [Get it running](README.md#get-it-running) in the README. The native probe tests build a small Windows program, and the clippy gate checks a Windows target, so also install the cross tools and that target:

```bash
brew install llvm lld mingw-w64 && rustup target add --toolchain 1.98.1 x86_64-pc-windows-gnullvm
```

Then make sure the tests pass before you change anything:

```bash
rustup run 1.98.1 cargo test --target x86_64-apple-darwin -p baremetal-hle -p baremetal-loader -p baremetal
```

```bash
rustup run 1.98.1 cargo test -p baremetal-shader -p baremetal-hle
```

The native host tests translate shaders and need a GPU and Apple's Metal Shader Converter. They show as ignored unless you turn on the `gpu-tests` feature of `baremetal-gpu` or `baremetal-metal`; with it, a missing converter fails them. This wrapper fails fast with the install steps when the converter is missing:

```bash
tools/macos/test-native.sh -p baremetal-hle -p baremetal -p baremetal-gpu -p xtask --features baremetal-gpu/gpu-tests
```

The merge gate is two strict clippy runs: one for Windows and one for the Mac itself, which checks the native host's code that the Windows build leaves out. Run both on a Mac:

```bash
rustup run 1.98.1 cargo clippy --workspace --all-targets --locked --target x86_64-pc-windows-gnullvm -- -D warnings
rustup run 1.98.1 cargo clippy --workspace --all-targets --locked -- -D warnings
```

## Find something to work on

- The [issues](../../issues) are the task list, ranked `P0` to `P2` and labelled by area. [docs/ROADMAP.md](docs/ROADMAP.md) lists them in order.
- The [board](https://github.com/orgs/BareMetalVI/projects/1) shows every task by status, priority and owner.
- Issues labelled `good first issue` are small and self-contained.

## Claim it before you start

Tasks are the issues of this repository, and each has one assignee.

1. **Take one.** Work on the issue you are assigned, or assign an open, unassigned issue to yourself (or comment on it that you want it). No issue for it yet? Open one, with what is wrong and what you plan to do.
2. **Open a draft pull request early**, from a branch off `dev` and against `dev`, with `Refs #<issue>` in its description, at your first commit. CI runs on every push to it, drafts included (see [CI](#ci)). Run `tools/macos/verify.sh full` locally before you mark it ready for review: CI does not run the GPU and converter tests.
3. **Labels show the state:** `in progress` while you work on it, `needs owner` when it waits on the owner.

Then the loop is: develop, test, push, take the next issue.

One issue is one task. If an issue covers several pieces of work (a tracking issue), say which piece you are taking, or open a smaller issue for it.

## CI

`.github/workflows/ci-macos.yml` runs on GitHub-hosted Apple Silicon Macs (`macos-15`) for every pull request against `dev` (drafts too), every push to `dev`, and by hand from the Actions tab. A new push to a pull request cancels its older run. It has two jobs, because the organisation shares 5 macOS runners at a time across its repositories:

| Job | What it checks |
| --- | --- |
| Lint | rustfmt on the `.rs` files a pull request adds, `cargo xtask policy`, the switch registry check (`cargo xtask switches --check`: a switch read outside the registry fails), the Bash 3.2 self-tests of the scripts in `tools/`, and the merge gate: `cargo clippy --workspace --all-targets --locked --target x86_64-pc-windows-gnullvm -- -D warnings` and `cargo clippy --workspace --all-targets --locked -- -D warnings` (the runner's arm64 macOS target) |
| Tests | `cargo test` for the crates that need no Metal device and no Metal Shader Converter, the unit tests of `baremetal-recomp`, `cargo test` for `baremetal-gpu`, `baremetal-metal` and `baremetal-rt`, and `baremetal-hle --lib`. The tests that need a GPU or the converter show as ignored (the lists are in `ci-macos.yml`) |

CI does not cover:

- the tests that need a GPU or Apple's Metal Shader Converter. The hosted Macs have no usable GPU and no converter, so these tests are ignored without the `gpu-tests` feature (`#[cfg_attr(not(feature = "gpu-tests"), ignore = ...)]`). Run `tools/macos/verify.sh full` on your Mac before you mark a pull request ready: it turns the feature on. Give a new test that needs a GPU or the converter the same attribute;
- the x86-64 suite of `baremetal-hle`, `baremetal-loader` and the `baremetal` app (`--target x86_64-apple-darwin`, title code under Rosetta). `verify.sh` runs it;
- the Rosetta differential tests of `baremetal-recomp` (`tests/`): they take many minutes. Its unit tests run;
- rustfmt on files that already exist: most of the tree predates rustfmt, so only new files are checked, and the job summary gives the count for the whole tree;
- anything that needs the title. CI never has it.

Other workflows: `triage.yml` labels each new issue `needs-triage`, `labeler.yml` adds area labels to a pull request from the paths it changes (`.github/labeler.yml`), and `stale.yml` labels issues and pull requests with no activity for 21 days `stale` once a week. Nothing closes them, and `P0` and `blocked` are exempt.

## How the code is laid out

| Crate | What it does |
| --- | --- |
| `crates/baremetal-loader` | Maps the game's PE files, TLS, exceptions, the Windows↔macOS calling-convention bridge (`native/`) |
| `crates/baremetal-hle` | The Windows and Xbox system calls, reimplemented (`host_posix/` for macOS, `modules/` for Xbox APIs) |
| `crates/baremetal-gpu` | Console Direct3D 12.X; `native/` is the Metal path |
| `crates/baremetal-shader` | GFX10 (RDNA2) shader decoding and translation to DXIL |
| `crates/baremetal-metal` | Metal and Metal Shader Converter glue |
| `crates/baremetal-platform` | Memory, threads and sync on macOS and Windows |
| `apps/baremetal` | The command-line front end (`baremetal run`) |

## Debugging a run

Every diagnostic is an environment variable. [docs/switches.md](docs/switches.md) lists all of them, generated from the switch registry; [docs/native-host.md](docs/native-host.md) explains many under "Bring-up diagnostics". A few common ones:

| Variable | What it does |
| --- | --- |
| `BAREMETAL_GUESS_GRAPHICS=1` | Build graphics pipelines from the console descriptions (on by default in `run-native.sh`) |
| `BAREMETAL_DUMP_TARGETS=<dir>,<s>,<every>` | Save render targets as PNGs |
| `BAREMETAL_TRACE_FAILS=1` | Log every failing system call |
| `BAREMETAL_DUMP_THREADS=<s>` | Dump every thread's stack after `<s>` seconds |
| `BAREMETAL_DEBUG_PS=in<N>` / `BAREMETAL_DEBUG_VS_POS=1` | Graphics bisection switches |

## Pull requests

- Branch from `dev` (name the branch `<your login>/<short-slug>`) and open the pull request against `dev`. Collaborators push branches here; everyone else uses a fork.
- Never push to `dev` or `main` directly, and never push to someone else's branch.
- Keep each pull request to one change, with a test where it is testable without the game.
- Run the tests and the clippy gates above.
- Gate new diagnostics behind a `BAREMETAL_*` variable. Add it to the registry in `crates/baremetal-core/src/switches/list.rs` and run `cargo xtask switches`, which rewrites `docs/switches.md`. Put a longer note in `docs/switches/<NAME>.md`.
- When you guess at undocumented console behaviour, say so in a comment and in native-host.md's list of guesses.
- By contributing, you agree to license your work under the GPL-3.0.

## Be kind

Be patient with newcomers, assume good faith, and keep discussion about the code. Harassment of any kind isn't tolerated.

## Using an AI coding agent

`AGENTS.md` (read by Codex and most agents; `CLAUDE.md` imports it for Claude Code) has the build, check and run commands and the hard rules. `.claude/skills/` has step-by-step skills: `run-game`, `debug-graphics` and `add-hle-function`.

<h1 align="center">BareMetalVI</h1>

<p align="center">
A console title running <b>natively</b> on Apple Silicon.<br>
No Wine, no CrossOver, no Game Porting Toolkit. The title's own code runs in our process, and its graphics go straight to Metal.
</p>

<p align="center">
<img alt="Apple Silicon M1 or newer" src="https://img.shields.io/badge/Apple%20Silicon-M1%2B-555555">
<img alt="macOS 15 or newer" src="https://img.shields.io/badge/macOS-15%2B-blue">
<img alt="Overall progress about 80 percent" src="https://img.shields.io/badge/progress-~80%25-orange">
<a href="https://discord.gg/GfhqdQ37Gu"><img alt="Join the Discord" src="https://img.shields.io/badge/Discord-join-5865F2?logo=discord&logoColor=white"></a>
</p>

> [!IMPORTANT]
> No files from the title are stored here, ever. Everyone runs against their own legally obtained copy.

> [!NOTE]
> **Version 11 is out (27 December 2026).** It has hardware ray tracing, far better sound, and it is made to fit into 16 GB of memory. [Try it](#try-the-new-version), and tell us how it runs on your Mac.

## Where we are

The title boots, plays its films, goes through all menus and setup screens, loads the story and reaches the open world. You can walk and drive there, with sound, keyboard, mouse or controller. With [`--hardware-rays`](#try-the-new-version) the light is ray traced, indoors and outdoors.

On an M5 Pro it runs at 19 to 28 fps. The goal is a steady 30 fps with the console's picture. Until then expect stutters in the city, some picture faults and a rare crash.

### New in version 11

- **Sound:** most of the choppiness is gone. While driving there were about 107 short gaps a minute in our test. Now there are 1 to 3 with the Mac quiet, and 16 with something heavy running beside it. Echo effects that were silent are heard.
- **Macs with 16 and 18 GB:** walls and signs lose their detail less often. More [below](#macs-with-16-and-18-gb).
- **Speed:** less work for the processor in each picture, about 4 ms while driving.
- **The title's code is translated once more** at the next start. That took about 18 minutes on our M5 Pro and takes longer on slower Macs.

New on `main` since 25 December, from the versions between: the shaders are made before the first start, the films and the small menu letters are right, and shade that turned nearly black, missing far trees, broken cables and torn pictures are repaired.

### Speed

Measured on 27 December 2026 on an M5 Pro (20 GPU cores, 48 GB) with `--hardware-rays` and Series X, at 1280x720 scaled up to 1080p. It was one drive of 14,841 pictures, with a development version shortly before version 11.

| Where | Typical | 1% low |
| --- | --- | --- |
| Standing still | 28 fps | 18 fps |
| Calm driving | 26 fps | 14 fps |
| Fast roads | 21 fps | 11 fps |
| City | 19 fps | 10 fps |

The 1% low is the speed of the slowest 1 % of the pictures, which you feel as stutter. We work on that first, and on the average second.

These are real pictures only. Frame generation shows about twice as many (`BAREMETAL_PRESENT_INTERPOLATION=scene` in front of the command), but the title itself does not run faster, and the controls answer about 30 ms later. A smaller chip gets less than an M5 Pro. A start without `--hardware-rays` is slower and darker, and we have no new numbers for it.

### Macs with 16 and 18 GB

Until 26 December these Macs ran out of memory in the world. Now the start script sets all of this by itself on a Mac with less than 24 GB:

- **The world loads into half the space:** 2 GB instead of 4. It gets a little more only when the title is stuck.
- **Only used memory counts.** The title's own memory is handed out in pieces of 8 MB, and empty pieces cost nothing.
- **Textures keep only the levels you can see**, up to a limit.
- **What nothing uses any more goes back to macOS.** Memory that grew without end is repaired.
- **The processor does less in each picture.**
- **Detail goes bit by bit when space runs out**, the least important first. In our test, papers on a wall had lost their detail in 1 of 10 pictures, before that in 6 of 10. This is new in version 11.

| Long drive into the city, with `--hardware-rays` | 26 December | Now |
| --- | --- | --- |
| Most memory needed | about 13 GB | 10.4 to 10.9 GB |
| Memory growth | about 115 MB a minute | about 30 MB a minute |
| Typical speed | about 12 fps | about 20 fps |

These numbers come from our M5 Pro, told that it has 16 GB, with Series S settings, and from separate drives, so read them as rough. **We have no real Mac with 16 GB.** A base chip is slower: a tester's M4 had 10 to 16 fps with an earlier version, without ray tracing.

What is left there: in the city about 30 pictures a minute still take longer than 0.1 s, and a wall or sign can still turn blurry for a while. Close other programs before you start, and restart the title after a long session.

### Progress

Our own estimates, not measurements, for version 11 with `--hardware-rays`. Last update: 27 December 2026.

| Area | Progress | | What is left |
| --- | --- | --- | --- |
| Boot, films, menus, setup screens | `██████████` | 100% | Nothing known |
| System calls (Windows and console APIs) | `█████████░` | 90% | A few gaps: handle duplication, thread exit, module paths |
| Input (keyboard, mouse and controllers) | `████████░░` | 85% | Prompts show controller buttons; keyboard taps can get lost at very low frame rates |
| Sound | `█████████░` | 90% | A few short gaps while driving. Phone calls and TVs in the world are not checked |
| Shader translation | `██████████` | 99% | None of the 19,106 shaders in our corpus is refused. That does not prove that each one is correct |
| Loading into the world | `████████░░` | 80% | The first start is long, because code and shaders are made once |
| Picture in the world | `████████░░` | 85% | An object can be black or missing for one picture, rarely. In about 1 of 60 starts some near plants are missing |
| Light | `████████░░` | 80% | Works indoors and outdoors with ray tracing. Without it, indoors is still dark |
| Stability in the world | `███████░░░` | 70% | No GPU error in our latest drives. An M4 Max hangs with ray tracing, and rare crashes remain |
| Frame rate in the world | `████████░░` | 78% | 23.5 fps on average over the four places above; the goal is 30 |
| Macs with 16 and 18 GB | `██████░░░░` | 65% | It fits in our test. Stutters in the city are next |
| Native arm64 (translated title) | `█████████░` | 90% | Every start runs on it. The one-time translation is slow |
| **Overall, toward a playable first hour** | `████████░░` | **~80%** | |

### Known problems

- **M4 Max: play without `--hardware-rays` for now.** On a tester's M4 Max (40 GPU cores, 48 GB) the graphics chip hangs about a minute into the world with it, and does not without it. We are working on it.
- A few short gaps in the sound while driving, more when something heavy runs beside the title.
- "Couldn't autosave" can appear in a new game. Save by hand from the pause menu.
- An object can be black or missing for one picture, and the background of a help text can have a wrong colour. In about 1 of 60 starts some near plants are missing, and in some sessions plants are stretched.
- With Series S a man's shirt had wrong colours.
- About one start in 40 ended after about 20 seconds. A repair is in, but it has not met a real case yet. If it happens to you, start again and send the log.
- We test on one Mac, an M5 Pro with 48 GB. Reports from other Macs help the most.

Everything else is in the [issues](https://github.com/BareMetalVI/BareMetalVI/issues); the plan is in the roadmap, [#1023](https://github.com/BareMetalVI/BareMetalVI/issues/1023).

## How it is built

| Layer | What we do | Code |
| --- | --- | --- |
| Title code (x86-64) | Lifted ahead of time to arm64, then loaded and run in our own process | `crates/baremetal-recomp`, `crates/baremetal-rt`, `crates/baremetal-loader` |
| System calls | Reimplemented in Rust for macOS | `crates/baremetal-hle` |
| Graphics commands (D3D12-style) | Decoded and executed on Metal | `crates/baremetal-gpu`, `crates/baremetal-metal` |
| Shaders (GFX10 machine code) | Translated to DXIL, then converted to Metal | `crates/baremetal-shader` |
| App, window, input | The `baremetal` binary | `apps/baremetal` |

The project is BareMetalVI; in the code, the crates and binary are `baremetal*` and the switches `BAREMETAL_*`.

The [native host index](docs/native-host.md) links to the frozen notes by topic. Every switch is listed in [`docs/switches.md`](docs/switches.md). The design of the pieces is in [`docs/architecture.md`](docs/architecture.md) and [`docs/metal-backend.md`](docs/metal-backend.md).

## Get it running

You need:

- an Apple Silicon Mac (M1 or newer) with macOS 15 or newer and about 20 GB free;
- [rustup](https://rustup.rs) (not Homebrew's `rust` package);
- Apple's free [Metal Shader Converter](https://developer.apple.com/metal/shader-converter/) 3.0 or newer;
- your own copy of the title's console files.

The easiest way is the [launcher app](#the-launcher-app). By hand:

```bash
git clone https://github.com/BareMetalVI/BareMetalVI.git
cd BareMetalVI
tools/macos/native-setup.sh
```

The script checks the Xcode command line tools, rustup and the Metal Shader Converter, tells you what is missing, then builds the `baremetal` binary (native arm64).

### Try the new version

**With an M3 or newer and at least 16 GB of memory**, start with ray tracing and everything we tested together with it:

```bash
tools/macos/run-native.sh --hardware-rays "/path/to/your/title/folder"
```

**With an M1 or M2, and with an M4 Max for now**, start without the option:

```bash
tools/macos/run-native.sh "/path/to/your/title/folder"
```

Point it at the folder that holds the title's main executable. The script remembers the folder, so next time the command without it is enough. At the first screens press Enter (the pad's A). The log is saved under `runs/`.

To update later: `git pull`, then `tools/macos/native-setup.sh`, then start as before. New versions come to the `beta` branch first (`git switch beta`), for testers.

**The first start is long:**

1. The title's code is translated to arm64, once per build of the title: about 18 minutes on our M5 Pro, longer on slower Macs. The result holds code made from the title, so it stays outside the repository (under `~/Library/Application Support/BareMetalVI Launcher/lift/`) and is never shared.
2. With `--hardware-rays` the title's shaders are made before it starts: "Only this once, part 1 of 4". This can take 10 minutes or much more and needs 11 GB of free disk space. **Leave it running.** Esc skips it, but then the picture stands still for up to some seconds whenever something new appears. The slowest ones are made first, so each minute you wait helps, and the next start goes on where you stopped. A new macOS or a new version of this project may do it again.
3. Without the option the shaders are made while you play. A dark window and stand-stills of over a minute are normal then: do not quit.

**Which console profile:** Automatic takes Series X with at least 32 GB and 14 GPU cores (Pro, Max or Ultra), else Series S. Below 24 GB it is always Series S; `BAREMETAL_ALLOW_SERIES_X_LOW_MEMORY=1` lets testers force Series X there ([#8](https://github.com/BareMetalVI/BareMetalVI/issues/8)). On our M5 Pro the title took up to 25 GB with Series X, so close other programs first.

**To leave one part out**, set its switch in front. `BAREMETAL_METAL_RT=0 BAREMETAL_BVH_BUILDER=0 tools/macos/run-native.sh --hardware-rays` runs without the rays. It needs both switches: with the first one alone the rays are traced in software, which is much slower. `BAREMETAL_DISPLAY_SYNC=0` turns off the wait for the screen's refresh: the controls answer about 16 ms sooner, but pictures can be torn. Every switch is listed in [`docs/switches.md`](docs/switches.md).

**To read a run**, `tools/macos/run-summary.sh` sums up the newest log: frame rate over time, refused shaders, GPU errors and how it ended. `run-summary.sh --compare before.log after.log` prints a before and after table for a pull request.

**Tell us how it went.** After you quit, run:

```bash
tools/macos/tester-report.sh
```

It copies the newest log, takes your user and computer name out, packs the copy into `~/baremetal-reports` and prints the text for the [Tester report](https://github.com/BareMetalVI/BareMetalVI/issues/new?template=tester-report.yml) form. On top stands the run in short: your Mac, the settings, the minutes in the world, picture times, the highest memory, pauses, GPU errors and how it ended. It uploads nothing: you paste the text and attach the file. The log holds the option's settings and no files of the title. Please add the fps from the window's title bar, in the house and on the street, and what looked wrong.

### The launcher app

A Mac app that starts the title with the choices you make: Speed, Balanced or Quality, or your own mix of ray tracing, sharpness, frame generation, console profile and screen sync. It says what each one costs, and which preset fits your Mac. Choose **Main** or **Beta** above Play: the launcher fetches and builds the version you choose, and **Get the newest** updates it.

**Easiest: download it.** Get `BareMetalVI-Launcher.zip` from the newest `launcher-*` release on the [Releases page](https://github.com/BareMetalVI/BareMetalVI/releases), unzip it and move **BareMetalVI Launcher.app** to Applications. The app is not signed with a developer account, so macOS stops it the first time: try to open it, then choose **Open Anyway** in **System Settings → Privacy & Security** (on macOS 14 a right-click and **Open** also works). Apple Silicon and macOS 14 or newer.

**Or build it** from the repository root. This needs full Xcode, not only the Command Line Tools (SwiftUI's macros ship with Xcode; with the Command Line Tools alone the build stops with `plugin for module 'SwiftUIMacros' not found`). The script uses Xcode automatically when it is installed:

```bash
apps/macos-launcher/build-app.sh
open "apps/macos-launcher/build/BareMetalVI Launcher.app"
```

The launcher builds and runs the runtime from a checkout of this repository: the downloaded app makes its own the first time you choose a version. To use your own clone, choose it in **Settings → Builds**. It needs the same tools as a build by hand (see [Get it running](#get-it-running)) and names the one that is missing.

On first launch, open **Settings → General** and choose the folder that contains the main executable. If macOS asks for access to Downloads, Desktop, or Documents, allow the launcher to read the folder.

Choose **Main** or **Beta**, then a preset, and press **Play**. The first start takes long; the launcher says how long before it begins. See the [launcher guide](apps/macos-launcher/README.md) for every choice and for tester reports.

### Controls

| Keys | Pad |
| --- | --- |
| Enter, Space | A |
| Escape, Backspace | B |
| X, Y | X, Y |
| Arrow keys | D-pad |
| W A S D | Left stick |
| Tab | Menu |
| Q, E | Shoulders |
| Z, C | Triggers |

A connected Xbox, DualShock 4 or DualSense controller works while the window is in front.

Click inside the focused game window to capture the mouse. Press Escape or switch apps to release it.
Mouse motion drives the stand-in pad's right stick. Left and right click drive the left and right triggers. Scroll up or down for the left or right shoulder.
A physical controller takes priority when you use it. Set `BAREMETAL_MOUSE_LOOK=0` to turn off mouse look or change `BAREMETAL_MOUSE_LOOK_SENSITIVITY` to tune it.

For testing the separate mouse device, set `BAREMETAL_MOUSE=1`. In this mode, F12 toggles capture. Use `BAREMETAL_MOUSE=only` to disable the stand-in pad.

## How we work

Development is open to everyone. Start from the roadmap, [#1023](https://github.com/BareMetalVI/BareMetalVI/issues/1023): comment there with the item you want and a maintainer assigns it to you. Don't start on an item someone else holds.

**Two branches, `beta` first.** The repository holds only two branches, and nobody can create another one here.

- **`beta`**: every pull request targets `beta`, from a branch in your own fork. Experimental fixes land here first and are tested together.
- **`main`**: tested code only. It moves only when a maintainer promotes a tested `beta` through a pull request. A pull request against `main` is closed.

**What a pull request needs to merge into `beta`.** GitHub enforces the first four:

1. CI is green (`Format, policy and scripts` and `Unit tests (no GPU, no converter)`), and your branch is up to date with `beta`.
2. A code owner approved it after your last push. Pushing again dismisses the approval.
3. Every review thread is resolved.
4. It is squash-merged, so it lands as one commit.
5. It covers one issue and changes at most 400 non-test lines.
6. New behaviour sits behind a switch that is off by default until it is measured.
7. The evidence block is filled in. For a speed change, that means `tools/macos/bench.sh` on the house scene, 3 runs before and 3 after, interleaved, with the median, the p95 and the phase lines that moved, plus a counter or trace line that shows your path ran. The gain has to beat the run-to-run spread.
8. Picture changes are described in words. No screenshots, dumps or files from the title.
9. You read your own diff. If an agent wrote the code, you answer for every line, and the pull request lists the commands that were run with the tail of each output.

A maintainer closes without review a pull request that misses any of these. If a merge breaks `beta`, it is reverted first and fixed afterwards. Promoting `beta` to `main` needs two approvals, one of them from a code owner.

The full rules for merging, evidence, switches, docs and agents, and the commands to run before a pull request, are in [CONTRIBUTING.md](CONTRIBUTING.md). Agents read [AGENTS.md](AGENTS.md) first. Nothing from the title goes in this repository or to any outside service; `cargo xtask policy` enforces the file rules.

## Licence and credits

Licensed under the [GPL-3.0](LICENSE). If you give anyone a build, you must give them the source too.

This project grew out of [VIctory](https://github.com/Marvisak/VIctory) by Marvisak and contributors and [VIctory for macOS](https://github.com/pragyaangaur/VIctory-macOS) by Pragyaan Gaur and contributors; their history is kept in this repository, as the licence requires. The native macOS host, the GPU host, the Metal backend and the shader translator's split-wave work were built here, by the maintainer and by everyone who sent pull requests, sweeps, traces and test runs while the project was public.

The lead for the probe tracer and the structure builder came from bulbulogludemir's [VIctory-Metal](https://github.com/bulbulogludemir/VIctory-Metal) fork, with his permission: many thanks to him.

Much of the hardware ray tracing, part of the shader work and the smaller streaming pool come from [WinMac](https://github.com/sahib453/WinMac) (GPL-3.0-or-later) by sahib453 and contributors: some of it is ported code, some only the method, and the files say which. Making the Metal calls on a thread of their own follows [itar3's fork](https://github.com/itar3/BareMetalVI) of this project.

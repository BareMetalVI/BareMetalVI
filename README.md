<h1 align="center">BareMetalVI</h1>

<p align="center">
A console title running <b>natively</b> on Apple Silicon.<br>
No Wine, no CrossOver, no Game Porting Toolkit. The title's own code runs in our process, and its graphics go straight to Metal.
</p>

<p align="center">
<img alt="Apple Silicon M1 or newer" src="https://img.shields.io/badge/Apple%20Silicon-M1%2B-555555">
<img alt="macOS 15 or newer" src="https://img.shields.io/badge/macOS-15%2B-blue">
<img alt="Overall progress about 75 percent" src="https://img.shields.io/badge/progress-~75%25-orange">
<a href="https://discord.gg/GfhqdQ37Gu"><img alt="Join the Discord" src="https://img.shields.io/badge/Discord-join-5865F2?logo=discord&logoColor=white"></a>
</p>

> [!IMPORTANT]
> No files from the title are stored here, ever. Everyone runs against their own legally obtained copy.

> [!NOTE]
> **Development is open to everyone again (2026-12-10).** The code freeze is over: `main` now carries the core team's stable build, and pull requests are welcome. Every pull request goes to `beta` first. Read [How we work](#how-we-work) before you start. The one open issue is the roadmap, [#1023](https://github.com/BareMetalVI/BareMetalVI/issues/1023), and its top priority is the CPU bottleneck.
>
> **Work has restarted (2026-12-24)** after a pause that began on 2026-12-12. Hardware ray tracing is in `main` since 2026-12-25. It is off by default; with one option the world runs at about 23 to 25 fps on an M5 Pro. The goal is 30 fps with the console's picture. [Try it](#try-the-new-version), and see [What we are working on now](#what-we-are-working-on-now).
>
> **Newest version: the [`beta`](https://github.com/BareMetalVI/BareMetalVI/tree/beta#try-the-new-version) branch (2026-12-26).** It needs less memory, repairs many picture faults, and is the first version for Macs with 16 and 18 GB. We are looking for testers: see [New on `beta`](#new-on-beta).

## Where we are

The title boots, plays its opening movie, shows its start screen and every setup screen with sound and controller input, loads the story and reaches the open world: you can walk and drive, and long runs in the world work on Macs with plenty of memory. Outdoors looks close to right; indoors is still dark. It is not playable yet: the world runs far below playable speed, with picture faults, some crashes, no mouse, and 16 GB Macs run out of memory. That describes a plain start. With [`--hardware-rays`](#try-the-new-version) speed and light are further along; the next section shows how far.

Measured numbers (frame rate, crash rate, refused shaders, load time) are in [docs/status.md](docs/status.md), written by `tools/macos/bench.sh`. The progress table below is our own estimate, not a measurement. Work is planned by milestone in [docs/ROADMAP.md](docs/ROADMAP.md).

Credit: the lead for the probe tracer and the structure builder came from bulbulogludemir's [VIctory-Metal](https://github.com/bulbulogludemir/VIctory-Metal) fork, with his permission: many thanks to him.

### New on `beta`

`beta` is ahead of this branch since 26 December. What follows is not in `main` yet. All numbers are from our own test runs on one Mac, an M5 Pro with 48 GB, with `--hardware-rays`.

| Work | So far |
| --- | --- |
| Memory on 16 and 18 GB Macs | A drive of 20 minutes into the city needed 12.6 GB at most, before that 14.0 GB, with the M5 Pro told that it has 16 GB. It grew by 30 MB a minute in the second half instead of 95. Our goal is 11.3 GB. We have no real 16 GB Mac, so expect swapping, stutters and pauses |
| Memory that grew without end | The ray tracing kept memory for as long as the title ran ([#1152](https://github.com/BareMetalVI/BareMetalVI/issues/1152)). Repaired in our runs; a tester's report on a 24 GB Mac is still open |
| Picture | Repaired: shade that turned nearly black after driving into another district, missing far trees, a car's paint that was black for one picture, most thin cables that fell apart into dashes, and torn pictures. Single objects are still black or missing for one picture now and then |
| Starts that ended after about 20 seconds | About 1 in 40. The cause is found and a repair is in, but it has not met a real case yet |
| Frame rate in the city | Our newest test build, not on `beta` yet, runs at 21 to 25 fps there. The GPU is the limit. The goal is 30 fps |

What comes next: more memory repairs and a speed repair for 16 GB Macs, then more GPU time saved for the 30 fps.

**To try it**, follow [Try the new version on `beta`](https://github.com/BareMetalVI/BareMetalVI/tree/beta#try-the-new-version). The first start can take 10 minutes or more, with a dark window at times: do not quit. Then send a [Tester report](https://github.com/BareMetalVI/BareMetalVI/issues/new?template=tester-report.yml), also if all went well.

### What we are working on now

This is in `main` since 25 December. Ray tracing and nearly everything else here is off by default; a few repairs always act, two of them in the shader translation. `tools/macos/run-native.sh --hardware-rays` switches on what we tested together (see [Try the new version](#try-the-new-version)). The numbers are from our own test runs that day on an M5 Pro with 48 GB (native arm64, headless, Series X, hardware ray tracing on, 1280x720 scaled up to 1080p). They come from other scenes than the table in [Speed](#speed), so do not compare the two.

| Work | So far |
| --- | --- |
| Frame rate in the world | About 23 to 25 fps, more indoors than on a busy street. At noon on the same day it was 16 to 20 fps. The goal is 30 fps |
| Driving | The longest pause in a three-minute drive was 0.16 s, with all shaders made before; that morning there were pauses of up to 1.8 s |
| Hardware ray tracing through Metal | On in all of these runs. It gives rooms and shade their bounced light |
| Frame generation with the title's own depth and motion | Not in `main` yet. 22 to 24 real fps become 45 to 48 shown fps, with about 30 ms more delay. The title itself does not run faster. Not judged at driving speed yet |
| What limits the frame | The GPU. The submit thread, the limit until now, needs 25 to 30 ms indoors and 32 to 36 ms outdoors |

Known problems with the option on:

- After driving into another district the light in the shade often turns nearly black and stays so. We have not found the cause yet.
- Updating the ray tracing structure of a moving object in place can make the GPU hang. Most hangs pass in under half a second, some end the run. The option keeps these updates off, which costs 0.5 to 1.5 ms a frame. With them off we saw no hang in 26,700 frames in the world, about 20 minutes in 19 runs, but no run was longer than 4 minutes there.
- Far trees are missing, and in about 1 of 60 starts some near plants too.
- At the first start the picture can stand still for some minutes after the world appears, while the shaders are made.
- With Series S, which Automatic picks for base chips and below 32 GB, a man's shirt had wrong colours.
- A rare crash at start-up (2 of 45 launches in one night). We have not found the cause yet.
- All of it was tested on one Mac, an M5 Pro with 48 GB.

### Progress

The percentages are our own estimates, not measurements. Last update: 25 December 2026. They describe `main` with `--hardware-rays`, not `beta`. For a plain start our last figures are from 8 December: about 65% overall and about 12 fps.

| Area | Progress | | What is left |
| --- | --- | --- | --- |
| Boot, movies, menus, setup screens | `██████████` | 100% | Nothing known |
| System calls (Windows and console APIs) | `█████████░` | 90% | A few gaps: handle duplication, thread exit, module paths |
| Input (keyboard, mouse and controllers) | `████████░░` | 85% | Controller prompts remain; keyboard taps can get lost at very low frame rates |
| Audio | `████████░░` | 80% | Reverb and convolution effects are silent |
| Shader translation | `██████████` | 99% | A few hundred shaders still refused, most of them "a descriptor read only as data" (#102). Translating does not prove a shader is correct |
| Loading into the world | `███████░░░` | 70% | Minutes to the first world frame; pipeline builds can starve the frame |
| Picture correctness in the world | `████████░░` | 80% | Far trees are missing, and in about 1 of 60 starts some near plants. The older faults (exploded geometry, missing bodies) did not show in our latest runs, but those cover only one house, one street and one drive |
| Lighting | `████████░░` | 80% | Ray-traced light works indoors and outdoors. After driving into another district the shade often turns nearly black |
| Stability in the world | `██████░░░░` | 60% | No GPU hang in about 20 minutes in the world with the option's settings, but no run was longer than 4 minutes there. Rare crashes remain, and 16 GB Macs run out of GPU memory |
| Frame rate in the world | `███████░░░` | 75% | About 23 to 25 fps with hardware ray tracing on an M5 Pro; the goal is 30 fps. The GPU is the limit now. A plain start was at about 12 fps on 8 December (82.5 ms per frame in the house scene on an M5 Max with the reference command). See [Speed](#speed) below |
| Native arm64 (lifted title) | `██████░░░░` | 65% | The only way to run on a Mac: Rosetta support was removed. Runs the prologue and the world, and was clearly faster than the old Rosetta host in our A/B runs. Needs the title lifted with `tools/macos/lift-all.sh` first (`run-native.sh` does it on the first run); crashes and memory limits are still being hunted down |
| **Overall, toward a playable first hour** | `████████░░` | **~75%** | |

### Speed

Measured on an M5 Max, native arm64, headless, with the reference command from step 3 (Series X, 1080p output at render scale 0.6667, 480 s), in the house scene. The frame time is the median from 60 to 200 s after the first world frame, two runs each. These are our own runs on one Mac, not `bench.sh` numbers yet. We have no current figures for other Macs.

| | Frame time | fps |
| --- | --- | --- |
| `main` before #180 | about 121 ms | about 8 |
| #180 with `BAREMETAL_GUEST_DESCRIPTORS=0` | about 101 ms | about 10 |
| #180 with `BAREMETAL_GD_DIRECT=0` | about 94 ms | about 11 |
| **`main` on 8 December (defaults)** | **82.5 ms** (p95 about 106 to 113 ms) | **about 12** |

#180 landed the CPU roadmap work from #148 (see [docs/cpu-perf-roadmap.md](docs/cpu-perf-roadmap.md)) and a fixed lock-free direct path for guest descriptors. `BAREMETAL_GUEST_DESCRIPTORS=1` and `BAREMETAL_GD_DIRECT` are on by default; `=0` turns each off.

**Recently merged:**

- **Guest descriptors and the direct path (#180):** buffer views carry their console descriptor in the heap slot, and constant buffers and read-only buffer views skip the `VIEWS` lock. Earlier fixes for the same path: #151, #155 to #157, #168.
- **CPU fast paths on by default (#146):** 14 measured fast paths, about 15 ms off the house frame. Each can be turned off with `=0`.
- **One frame of submit lookahead instead of two (#169):** about 4.4 ms off the house frame.
- **Release build with fat LTO and one codegen unit (#150).**
- **Cold compute pipeline compiles off the lock (#98; `BAREMETAL_COMPUTE_COMPILE_OFFLOCK=0` turns it off):** a first-time compute pipeline compile no longer freezes the title for seconds.
- **Shader refusal fixes (#123 to #131, under #102).**
- **Frame generation (#153, landed in #158 to #165):** MetalFX frame interpolation at present. It is off by default; set `BAREMETAL_PRESENT_INTERPOLATION=on` to try it.
- **`BAREMETAL_PROBES_ASYNC` is off by default (#172):** with it on, the intro showed double images.
- **Tried and dropped:** a range cache for buffer views (#47, no gain outdoors), reusing clean table blocks (no hits), and a fast twin-copy path (slower by about 17 ms).

**Open drafts:** Metal 4 compute and render paths (#80, #84, #85, #87, #90, #93), private storage for GPU-only targets (#119), exact compute hazards (#120), Arc fence and queue handles (#152), more shader paths proven safe (#142), and a bench.sh launcher preset (#88). The list of who is on what is in #1.

### What works

- The title's x86-64 code is lifted ahead of time to arm64 and runs in our own process. There is no Windows layer and no Rosetta underneath.
- About 1,000 Windows and console system calls are reimplemented in Rust for macOS.
- The console's Direct3D 12 command stream is executed on Metal by our own GPU host.
- The console's shaders are translated to DXIL and then to Metal by Apple's Metal Shader Converter.
- Keyboard, Xbox, DualShock 4 and DualSense controllers. Sound through Core Audio.
- The open world outdoors: roads, buildings, foliage, shadows, vehicles, the HUD and the minimap.
- The lifted arm64 build is the only way to run on a Mac (Rosetta support was removed). It runs the prologue and the world and was clearly faster than the old Rosetta host in our A/B runs.

### What is broken

The work is planned in the roadmap issue, [#1023](https://github.com/BareMetalVI/BareMetalVI/issues/1023). The top of the list:

1. **Picture faults:** exploded geometry, huge flat polygons and stray triangles; character hair and missing bodies; objects textured in one run and black in the next. Far trees are missing, and in about 1 of 60 starts some near plants too.
2. **Frame rate** in the world (#86).
3. **Light:** direct light indoors is partly dropped because its shaders are still refused (#102), and bounced light comes only with `--hardware-rays`. With that option the shade often turns nearly black after driving into another district.
4. **Crashes, freezes and GPU time-outs** in the world. Updating the ray tracing structures of moving objects in place can make the GPU hang, so `--hardware-rays` keeps that off.
5. **Dropped work:** some world draws have no pipeline.
6. **Slow loading:** minutes to the first world frame.
7. **16 GB Macs** run out of GPU memory in the world and cannot use `--hardware-rays`. [`beta`](#new-on-beta) has a first version for them.
8. **Input prompts:** the on-screen controls still show controller buttons.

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

On Macs with less than 24 GB of unified memory, the launcher and runtime use Series S. Macs with 24 GB or more can use either profile.
Automatic selects Series X on Macs with at least 32 GB of unified memory and at least 14 Apple GPU cores (Pro, Max or Ultra class).
Automatic selects Series S on other Macs, including base chips and Macs whose GPU core count cannot be read.
Testers can set `BAREMETAL_ALLOW_SERIES_X_LOW_MEMORY=1` to allow an explicit Series X request below 24 GB. See [#8](https://github.com/BareMetalVI/BareMetalVI/issues/8).

**1. Build.**

```bash
tools/macos/native-setup.sh
```

The script checks the Xcode command line tools, rustup and the Metal Shader Converter, tells you what is missing, then builds the `baremetal` binary (native arm64).

**2. Run.** Point it at the folder that holds the title's main executable.

```bash
tools/macos/run-native.sh /path/to/your/title/folder
```

A window opens. The script presses Enter for you to get past the start screen. The log is saved under `runs/`.

The lifted arm64 build is the only way to run the title on a Mac. On the first run, `run-native.sh` lifts the title: `tools/macos/lift-all.sh` translates its x86-64 code to arm64 ahead of time. This takes about 40 minutes, once per game build. Later runs reuse the lift. The launcher's **Build** lifts into the same folder. The lift holds code made from the game, so it stays outside the repository (under `~/Library/Application Support/BareMetalVI Launcher/lift/`) and is never shared.

**3. Run into the lit world.** The speed and water fixes are on by default: a plain build gets them with no switches. Each one can be turned off with `=0` (for example `BAREMETAL_SUBMIT_THREAD=0`) to check whether it causes a problem; the list is the `approved_switches_are_on_by_default_and_zero_turns_them_off` test in `crates/baremetal-core/src/switches/mod.rs`. The reference command, which gives about 12 fps (82.5 ms per frame) headless in the house scene on an M5 Max (see [Speed](#speed)):

```bash
BAREMETAL_CONSOLE_PIPELINES=0 BAREMETAL_METAL_RESIDENCY_SETS=1 BAREMETAL_TEXTURE_DROP_TOP_MIP=0 BAREMETAL_OUTPUT=1920x1080 BAREMETAL_RENDER_SCALE=0.6667 BAREMETAL_UPSCALER=6 tools/macos/run-native.sh --console series-x --seconds 480 /path/to/your/title/folder
```

To get the same frame rate as the reference Mac:

- **Lift with the same display settings you run with.** The lift bakes in `BAREMETAL_OUTPUT`, `BAREMETAL_RENDER_SCALE` and `BAREMETAL_UPSCALER`; a lift made with other values runs slower or looks wrong. `run-native.sh` keeps one lift per game build and set of those values, shared by every checkout and worktree, so the command above lifts for its own values the first time. A folder given with `--lifted` or `BAREMETAL_LIFT_DIR` that was made with other values gets a warning; `--relift` lifts it again for the run's values.
- **Series X** needs 32 GB and a Pro, Max or Ultra GPU (see above). On Series S, or on a smaller GPU, expect a lower frame rate.
- **Build in release** (`native-setup.sh` does) and keep the toolchain pinned in `rust-toolchain.toml`.
- **Let the shader cache fill.** Expect a black or slow window for the first minutes of the first run while shaders compile; later runs reuse the cache and reach full speed sooner.
- Close other GPU-heavy apps; headless runs are a little faster than windowed ones.

**4. Read the run.**

```bash
tools/macos/run-summary.sh
```

It summarises the newest log: frame rate over time, refused shaders, dropped work, GPU errors and how the run ended. `run-summary.sh --compare before.log after.log` prints a before and after table for a pull request.

### Try the new version

`--hardware-rays` starts the title with ray tracing on the graphics chip and with everything we tested together with it. It is off by default.

**Who can:** a Mac with an M3 or newer and at least 32 GB of memory. With 24 to 31 GB it starts with a warning: untested, please tell us. M1, M2 and Macs with less memory cannot use it. There the option stops with a message; use the plain start from step 2. So far it has run on one Mac only, an M5 Pro with 48 GB and macOS 27.

First get what is on [the list above](#get-it-running). Then, from a fresh clone:

```bash
git clone https://github.com/BareMetalVI/BareMetalVI.git
cd BareMetalVI
tools/macos/native-setup.sh
tools/macos/run-native.sh --hardware-rays "/path/to/your/title/folder"
```

In a checkout you already have:

```bash
git switch main && git pull
tools/macos/native-setup.sh
tools/macos/run-native.sh --hardware-rays "/path/to/your/title/folder"
```

The script remembers the folder: next time `tools/macos/run-native.sh --hardware-rays` is enough.

**The first time is long:**

1. The build takes a few minutes.
2. The title's code is translated: about 40 minutes, once. If you have run the command from step 3 before, that work is there already and is used again.
3. The shaders are made. At the first start the picture can stand still for some minutes after the world appears. Close other programs and leave it running; the next starts do not have this. Shorter stops still come in places where you have not been: 23 in one of our drives, 12.9 s together. To make the shaders beforehand, play until you see the world, quit, and run `tools/macos/run-native.sh --hardware-rays --prepare`; that took 53 minutes and about 5 GB on a busy M5 Pro, and you can stop it and go on later.

**What to expect:** about 23 to 25 fps on an M5 Pro, measured without a window, at 1280x720 scaled up to 1080p. A smaller chip gives less. The problems we know are listed under [What we are working on now](#what-we-are-working-on-now).

To leave one part out, set its switch in front. `BAREMETAL_METAL_RT=0 BAREMETAL_BVH_BUILDER=0 tools/macos/run-native.sh --hardware-rays` runs without the rays. It needs both switches: with the first one alone the rays are traced in software, which is much slower.

**Tell us how it went.** After you quit, run:

```bash
tools/macos/tester-report.sh
```

It copies the newest log, takes your user and computer name out, packs the copy into `~/baremetal-reports` and prints the text for the [Tester report](https://github.com/BareMetalVI/BareMetalVI/issues/new?template=tester-report.yml) form. It uploads nothing: you paste the text and attach the file. The log holds the option's settings and no files of the title. Please add the fps from the window's title bar, in the house and on the street, and what looked wrong.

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

Much of the hardware ray tracing and part of the shader work comes from [WinMac](https://github.com/sahib453/WinMac) (GPL-3.0-or-later) by sahib453 and contributors: some of it is ported code, some only the method, and the files say which. Making the Metal calls on a thread of their own follows [itar3's fork](https://github.com/itar3/BareMetalVI) of this project.

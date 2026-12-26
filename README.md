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
> **Work has restarted (2026-12-24)** after a pause that began on 2026-12-12. Hardware ray tracing is in `main` since 2026-12-25. It is off by default; with one option the world runs at 23 to 26 fps on an M5 Pro, and at about 19 in the city. The goal is 30 fps with the console's picture. [Try it](#try-the-new-version), and see [What we are working on now](#what-we-are-working-on-now).

## Where we are

The title boots, plays its opening movie, shows its start screen and every setup screen with sound and controller input, loads the story and reaches the open world: you can walk and drive, and long runs in the world work on Macs with plenty of memory. Outdoors looks close to right; indoors is still dark. It is not playable yet: the world runs far below playable speed, with picture faults, some crashes, no mouse, and it needs more memory than a 16 GB Mac has. That describes a plain start. With [`--hardware-rays`](#try-the-new-version) speed and light are further along; the next section shows how far.

Measured numbers (frame rate, crash rate, refused shaders, load time) are in [docs/status.md](docs/status.md), written by `tools/macos/bench.sh`. The progress table below is our own estimate, not a measurement. Work is planned by milestone in [docs/ROADMAP.md](docs/ROADMAP.md).

Credit: the lead for the probe tracer and the structure builder came from bulbulogludemir's [VIctory-Metal](https://github.com/bulbulogludemir/VIctory-Metal) fork, with his permission: many thanks to him.

### What we are working on now

This is in `main` since 25 December; a second round, mostly repairs of the picture and of its memory, followed. Ray tracing and nearly everything else here is off by default; a few repairs always act, four of them in the shader translation. `tools/macos/run-native.sh --hardware-rays` switches on what we tested together (see [Try the new version](#try-the-new-version)). The speeds are from our own test runs on an M5 Pro with 48 GB: the city from 26 December, everything else from 25 December, before the second round (native arm64, headless, Series X, hardware ray tracing on, 1280x720 scaled up to 1080p). They come from other scenes than the table in [Speed](#speed), so do not compare the two.

| Work | So far |
| --- | --- |
| Frame rate in the world | 23 to 26 fps by the house, on the street and on a drive. The city is slower: about 19 fps on a drive of five minutes, 17 without the newest changes. The goal is 30 fps |
| Driving | The longest pause in a three-minute drive was 0.14 s, with the shaders made before; that morning there were pauses of up to 1.8 s |
| Hardware ray tracing through Metal | On in all of these runs. It gives rooms and shade their bounced light |
| Frame generation with the title's own depth and motion | Off, also with the option: put `BAREMETAL_PRESENT_INTERPOLATION=scene` in front. It works with Series X and Series S, and nobody has to translate the title again. In one run at the house with Series X, about 23 real fps became about 47 shown fps, with about 30 ms more delay. The title itself does not run faster. While driving, generated pictures had a seam at the lower edge and the own bumper twice; that is repaired. A small jump at the side edges can still show |
| What limits the frame | The GPU. The submit thread, the limit until now, needs 25 to 30 ms indoors and 32 to 36 ms outdoors. In the city both need nearly the same, the GPU 48 ms and the submit thread 47 ms |

Repaired in the second round, with the option on: shade that turned nearly black after driving into another district, missing far trees, a car's paint that was black or a sun that was gone for one picture, nearly all single objects that were black or missing for one picture, most thin cables that fell apart into dashes, the map's fade that darkened only half of the screen, memory of the ray tracing that grew for as long as the title ran ([#1152](https://github.com/BareMetalVI/BareMetalVI/issues/1152)), and torn pictures.

Known problems with the option on:

- The background of a help text can have a wrong colour for single pictures.
- A single object may still be black or missing for one picture, but rarely: on the last drive we looked through, by eye, there was none in 3,717 pictures. That still allows for 1 in about 1,250.
- Every picture waits for the screen's refresh, so that none is torn. The controls answer about 16 ms later for it; `BAREMETAL_DISPLAY_SYNC=0` in front turns the wait off.
- Updating the ray tracing structure of a moving object in place made the GPU hang in earlier versions. We found two causes and the option has a repair for each, so these updates are on now; that saves about 1 ms a picture. Our last drives with them, one of 19 minutes, had no GPU error. If the picture hangs or the GPU reports an error, put `BAREMETAL_METAL_RT_REFIT=0` in front and tell us.
- In about 1 of 60 starts some near plants are missing. In some sessions plants are stretched by metres; please send the log.
- **With `--hardware-rays` the first start prepares the title's programs, once, from your own copy.** The window says "Only this once, part 1 of 4" and about how long it takes. Leave it running: what is not prepared stops the picture the first time you see it, in our test for up to 10 seconds. Esc starts the title at once, with those freezes, and the next start goes on. The slowest programs are made first, so each minute you wait helps. It needs 11 GB of free disk space and is left out with less. A new macOS or a new version of this project may do it again. `BAREMETAL_FIRST_DRIVE=0` in front turns it off.
- **Without it the first start can take 10 minutes or more, after the build and the 40 minutes for the code. A dark window and stand-stills of over a minute are normal then: do not quit.** On our M5 Pro, set up like a 16 GB Mac, busy with other work and without `--hardware-rays`, it took 4 minutes to the first picture, then the start screen, and after more than 4 further minutes of loading the world did not run yet when we ended the test. With `--hardware-rays` the picture mostly stood still for about three minutes after the world appeared. The shaders are made in that time and kept, so later starts are much faster. A first drive stutters for the same reason: a tester's picture stood still for 13 of 53 seconds.
- With Series S, which Automatic picks for base chips and below 32 GB, a man's shirt had wrong colours.
- About one start in 40 ended after about 20 seconds. We found the cause: the title drew its loading picture before its own memory for it was set up. This version steps around that. So far we have shown it only in a test outside the title, not yet on a real start that would have ended. If yours still ends that way, start it again and send the log.
- **16 and 18 GB of memory: a first test.** With the option the title needed up to 10.8 GB in a drive of 19 minutes, less than before (12.8 GB), and this still grows slowly. So expect swapping, stutters and pauses. Our advice, not tested: after a long session, quit and start again. See [Try the new version](#try-the-new-version).
- All of it was tested on one Mac, an M5 Pro with 48 GB. On a tester's M4 Pro with 24 GB the first version ran out of GPU memory after 8 minutes ([#1152](https://github.com/BareMetalVI/BareMetalVI/issues/1152)). A tester has since run the repaired version on such a Mac: much better, but still tight.

### Progress

The percentages are our own estimates, not measurements. Last update: 26 December 2026. They describe `main` with `--hardware-rays`. For a plain start our last figures are from 8 December: about 65% overall and about 12 fps.

| Area | Progress | | What is left |
| --- | --- | --- | --- |
| Boot, movies, menus, setup screens | `██████████` | 100% | Nothing known |
| System calls (Windows and console APIs) | `█████████░` | 90% | A few gaps: handle duplication, thread exit, module paths |
| Input (keyboard, mouse and controllers) | `████████░░` | 85% | Controller prompts remain; keyboard taps can get lost at very low frame rates |
| Audio | `████████░░` | 80% | Reverb and convolution effects are silent |
| Shader translation | `██████████` | 99% | None of the 19,106 shaders in our corpus is refused. Translating does not prove a shader is correct |
| Loading into the world | `███████░░░` | 70% | Minutes to the first world frame; pipeline builds can starve the frame |
| Picture correctness in the world | `████████░░` | 80% | The map's fade darkens only half of the picture, a single object may rarely be black or missing for one picture, and in about 1 of 60 starts some near plants are missing. The older faults (exploded geometry, missing bodies) did not show in our latest runs, but those cover only one house, one street and the way into the city |
| Lighting | `████████░░` | 80% | Ray-traced light works indoors and outdoors, and the shade stays right after driving into another district (two drives looked at) |
| Stability in the world | `██████░░░░` | 60% | No GPU hang in our last 90 minutes or so in the world (24 runs, the longest 20 minutes). Rare crashes remain, and 16 GB Macs run out of GPU memory |
| Frame rate in the world | `███████░░░` | 75% | 23 to 26 fps with hardware ray tracing on an M5 Pro, about 19 in the city; the goal is 30 fps. The GPU is the limit now, in the city together with the submit thread. A plain start was at about 12 fps on 8 December (82.5 ms per frame in the house scene on an M5 Max with the reference command). See [Speed](#speed) below |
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
- **Frame generation (#153, landed in #158 to #165):** MetalFX frame interpolation at present. It is off by default; set `BAREMETAL_PRESENT_INTERPOLATION=scene` to try it (`on` guesses the motion from the pictures alone).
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

1. **Picture faults:** exploded geometry, huge flat polygons and stray triangles; character hair and missing bodies; objects textured in one run and black in the next. Far trees are missing in a plain start. With `--hardware-rays` they are there, but in about 1 of 60 starts some near plants are missing. In a plain start, and below 24 GB of memory, the map's fade darkens only half of the picture.
2. **Frame rate** in the world (#86).
3. **Light:** indoors is still dark in a plain start; bounced light comes only with `--hardware-rays`.
4. **Crashes, freezes and GPU time-outs** in the world. Updating the ray tracing structures of moving objects in place can make the GPU hang, so `--hardware-rays` keeps that off.
5. **Dropped work:** some world draws have no pipeline.
6. **Slow loading:** minutes to the first world frame, at the first start 10 minutes or more.
7. **16 GB Macs:** the title needs nearly all the memory they have free, up to 10.8 GB in a drive of 19 minutes with `--hardware-rays`, and it still grows slowly. The start script now sets what saves the most, and `--hardware-rays` starts there from an M3 on. Both are a first test.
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
- **Let the shader cache fill.** The first run can take 10 minutes or more until you can play, with a dark window and stand-stills of over a minute while shaders compile. That is normal: do not quit. Later runs reuse the cache and reach full speed sooner.
- Close other GPU-heavy apps; headless runs are a little faster than windowed ones.

**4. Read the run.**

```bash
tools/macos/run-summary.sh
```

It summarises the newest log: the run in short, frame rate over time, refused shaders, dropped work, GPU errors and how the run ended. `run-summary.sh --compare before.log after.log` prints a before and after table for a pull request.

### Try the new version

`--hardware-rays` starts the title with ray tracing on the graphics chip and with everything we tested together with it. It is off by default.

**Who can:** a Mac with an M3 or newer and at least 16 GB of memory; 32 GB or more is better. With 24 to 31 GB it starts with a warning: a tester's Mac ran out of memory there ([#1152](https://github.com/BareMetalVI/BareMetalVI/issues/1152)). A tester found the repaired version much better there, but memory is still tight; please tell us how yours does. On an M1 or M2 the option stops with a message; use the plain start from step 2. We test it on one Mac only, an M5 Pro with 48 GB and macOS 27.

**With 16 or 18 GB this is a first test, and we need your reports.** Below 24 GB the script starts Series S and sets by itself what saves the most memory, in a plain start too. We have no such Mac. We could only tell the title on our M5 Pro that it has 16 GB: the picture was right, but the title with `--hardware-rays` needed up to 10.8 GB in a drive of 19 minutes (12.8 GB before this version) and still grew by about 0.02 GB a minute, and macOS needs some of the 16 too. So your Mac may swap: expect stutters, pauses and a slow desktop. Close all other programs first, and quit the title if the Mac gets too slow. Our advice, which we have not tested: quit and start again after a long session, as the memory grows with the time. The part of memory that the title loads its world into is kept small there, with a small reserve. A menu or map left open for minutes may use that up; if the screen then stays half dark, quit, start again and send a report.

First get what is on [the list above](#get-it-running). Then, from a fresh clone:

```bash
git clone -b beta https://github.com/BareMetalVI/BareMetalVI.git
cd BareMetalVI
tools/macos/native-setup.sh
tools/macos/run-native.sh --hardware-rays "/path/to/your/title/folder"
```

`beta` is the newest version, for testers. `main` is older and tested longer. In a checkout you already have:

```bash
git fetch && git switch beta && git pull
tools/macos/native-setup.sh
tools/macos/run-native.sh --hardware-rays "/path/to/your/title/folder"
```

The script remembers the folder: next time `tools/macos/run-native.sh --hardware-rays` is enough.

**The first time is long:**

1. The build takes a few minutes.
2. The title's code is translated: about 40 minutes, once. If you have run the command from step 3 before, that work is there already and is used again.
3. The shaders are made, with `--hardware-rays` all of them before the title starts: "Only this once, part 1 of 4". Esc skips it. **This can take 10 minutes or much more. A dark window, with no more than a progress line, and stand-stills of over a minute are normal: do not quit.** Before version 10, on our M5 Pro, with a saved game, the first picture of the world came after about a minute. For about three minutes after that the picture mostly stood still, with a new one only every 10 to 16 seconds. It has not hung: close other programs and leave it running. Then it ran at about 24 fps. A smaller or a busy Mac takes longer. The next starts do not have this, but a place where you have not been can still stop the picture for some seconds (7 s once in that run).

   If you quit early, the next start goes on with the shaders that are missing. Close the window or press Cmd-Q; a forced quit loses the newest ones.

   To make the shaders beforehand, play until you see the world, quit, and run `tools/macos/run-native.sh --hardware-rays --prepare`; that took 53 minutes and about 5 GB on a busy M5 Pro, and you can stop it and go on later.

**What to expect:** 23 to 26 fps on an M5 Pro, measured without a window, at 1280x720 scaled up to 1080p, and about 19 fps in the city. A smaller chip gives less. It took up to 25 GB of memory on a drive into another district, so close other programs first. The problems we know are listed under [What we are working on now](#what-we-are-working-on-now).

To leave one part out, set its switch in front. `BAREMETAL_METAL_RT=0 BAREMETAL_BVH_BUILDER=0 tools/macos/run-native.sh --hardware-rays` runs without the rays. It needs both switches: with the first one alone the rays are traced in software, which is much slower. In the same way `BAREMETAL_PRESENT_INTERPOLATION=scene` adds generated pictures.

**Tell us how it went.** After you quit, run:

```bash
tools/macos/tester-report.sh
```

It copies the newest log, takes your user and computer name out, packs the copy into `~/baremetal-reports` and prints the text for the [Tester report](https://github.com/BareMetalVI/BareMetalVI/issues/new?template=tester-report.yml) form. On top stands the run in short: your Mac, the settings, the minutes in the world, picture times, the highest memory, pauses, GPU errors and how it ended. It uploads nothing: you paste the text and attach the file. The log holds the option's settings and no files of the title. Please add the fps from the window's title bar, in the house and on the street, and what looked wrong.

### The launcher app

The launcher gets a new `main` only when you press **Fetch and build** in **Settings → Builds**, and it cannot start `--hardware-rays` yet. For that use the command from [Try the new version](#try-the-new-version).

**Easiest: download it.** Get `BareMetalVI-Launcher.zip` from the newest `launcher-*` release on the [Releases page](https://github.com/BareMetalVI/BareMetalVI/releases), unzip it and move **BareMetalVI Launcher.app** to Applications. The app is not notarized, so the first time right-click it and choose **Open** (or run `xattr -dr com.apple.quarantine "/Applications/BareMetalVI Launcher.app"`). Apple Silicon and macOS 14 or newer.

**Or build it** from the repository root. This needs full Xcode, not only the Command Line Tools (SwiftUI's macros ship with Xcode; with the Command Line Tools alone the build stops with `plugin for module 'SwiftUIMacros' not found`). The script uses Xcode automatically when it is installed:

```bash
apps/macos-launcher/build-app.sh
open "apps/macos-launcher/build/BareMetalVI Launcher.app"
```

The launcher builds and runs the runtime from a checkout of this repository: in **Settings → Builds** point it at your clone (or let it make one).

On first launch, open **Settings → General** and choose the folder that contains the main executable. If macOS asks for access to Downloads, Desktop, or Documents, allow the launcher to read the folder.

Select an existing build or use **Settings → Builds** to build one. **Play** uses the selected build's defaults. **Best picture** applies the workarounds from step 3 at full render scale. **Max FPS** sets 720p at full render scale. See the [launcher guide](apps/macos-launcher/README.md) for the other presets and tester reports.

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

Much of the hardware ray tracing, part of the shader work and the smaller streaming pool come from [WinMac](https://github.com/sahib453/WinMac) (GPL-3.0-or-later) by sahib453 and contributors: some of it is ported code, some only the method, and the files say which. Making the Metal calls on a thread of their own follows [itar3's fork](https://github.com/itar3/BareMetalVI) of this project.

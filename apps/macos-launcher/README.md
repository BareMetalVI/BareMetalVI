# The tester launcher (macOS)

A SwiftUI app for testers: pick your game folder once, pick a build, a preset or a few simple settings, and press Play. It drives the repository's own scripts and the built `baremetal` binary (`tools/macos/run-native.sh`, `run-summary.sh`, `tester-report.sh`, `lift-all.sh`, `baremetal translate --cache`); it does not reimplement them. Building the launcher requires full Xcode.

It is a Swift package, not a Cargo crate: the workspace's `Cargo.toml` excludes this folder.

## Build and open

```bash
apps/macos-launcher/build-app.sh          # builds "BareMetalVI Launcher.app" in apps/macos-launcher/build/
open "apps/macos-launcher/build/BareMetalVI Launcher.app"
```

`swift build` in this folder builds the bare executable for development. The app needs macOS 14 or newer.

On first launch, the launcher finds the BareMetalVI checkout that contains it, if there is one. Otherwise, click **Choose your BareMetalVI clone…** or use **Clone it** to clone the repository into `~/BareMetalVI`. The launcher uses your saved selection on later launches. If the folder is missing, the launcher shows its path and asks you to choose a checkout.

Click **Select Game Folder…**. Choose the folder containing the game executable to unlock Settings and **Play**. The runtime checks compatibility when you start the game. To change the folder later, open **Settings → General**. If macOS asks for access to Downloads, Desktop, or Documents, allow the launcher to read the folder. The launcher keeps the game folder read-only during runs by default.

Choose a build in **General**. If the list is empty, use **Settings → Builds** to build a branch, pull request, or local worktree. Runtime builds need the prerequisites in the [repository setup guide](../../README.md#get-it-running).

## The main screen

- **Presets** use the selected build's switch registry. **Play** uses the build's defaults. **Best picture** applies the workarounds from step 3 at 720p and full render scale. **Max FPS** sets 720p output at full render scale. **Ray tracing** enables the experimental structure builder. **Performance (MetalFX)** is experimental: it sets `BAREMETAL_UPSCALER=9` (#745), needs a lift made with the same value, and did not run on an M1 Max in #828. **Debug / tester** mutes audio and enables statistics, frame timing logs, and screenshots every 15 seconds.
- Hover a preset to see its switches. The launcher hides presets that require switches missing from the selected build, and leaves out (with the reason shown) a shipped preset that names a switch its own checkout's registry lacks. Choose **Custom** to open the Switches page. Save your own preset in **Settings → Switches**. The built-in presets live in [`presets/`](presets/).
- **Play / Stop.** Stop sends one SIGTERM to `run-native.sh`, which passes it to the game: the game wakes and drains its GPU work, frees the GPU memory it holds, and exits. The launcher never sends a second signal or SIGKILL. Play holds the repository's game lock (`/tmp/baremetal-game.lock`, the same file the documented `lockf` wrapper holds around `run-native.sh`), so a launcher run and a terminal run never overlap on one machine; while another run holds the lock, Play refuses to start and says so. Launcher runs also hold App Nap off (`BAREMETAL_NATIVE_NO_APPNAP`, overridable on the Switches page).
- **Quick settings** (the sliders button) shows the controls supported by the selected build. Expand a row to see the flags or switches it sets. Changing a switch makes the run **Custom**.
  **Recommended for this Mac**, at the top of the panel, picks the console profile, graphics, memory, ray tracing and shader warm-up from the Mac's RAM and GPU cores. It lists a reason for each choice before applying them, and leaves audio, the statistics overlay and the window as they are.
  **Lift-time switches** (#952): `BAREMETAL_LIFT_*`, `OUTPUT`, `RENDER_SCALE`, `UPSCALER` and `NO_HANG_WATCHDOG` change the lifted code, not the run. Building lifts with the ones the run sets (the Graphics line's included) and records them in the lift folder. Play refuses a run that sets them differently from its recorded lift, naming them, until the checkout is built again. A lift made before this has no record and is not checked.
  **Upscaler** picks the title's upscaler (`BAREMETAL_UPSCALER`). The choice is patched into the lifted title, so it takes effect when the checkout is built again. MetalFX (9) lifts as FidelityFX (7) and is Series S only (#828). **Texture detail** drops the top level of large textures on the host (`BAREMETAL_TEXTURE_DROP_TOP_MIP`, experimental): lighter at 1024 wide or more, lightest also the next level at 4096.
  **HDR** sets `BAREMETAL_REPORT_HDR=1` (experimental, #951): the title is told HDR is on only when the game window's screen can show it, with that screen's brightness. The line says whether this Mac's main screen can. HDR must also be on in the game's own display settings: with it off the title stays SDR.
- **Details drawer** (bottom, while and after a run): live FPS from the log's 64-frame counters, the log tail, then `run-summary.sh`, the run's screenshots and **Copy tester report**, which runs `tools/macos/tester-report.sh`, copies the issue body and shows the scrubbed `.gz` in Finder.

The backdrop uses `xbs_splash.png` from your game folder by default (falling back to the active theme's vertical gradient when unavailable), or you can choose **Theme gradient** or a **Custom picture** in **Settings → General** (three themes: Dusk, Ocean Drive, Titanium). If your game folder's package config names a display name and logo, the launcher reads them from your folder at run time; nothing of the game is in this repository or copied anywhere.

## Settings (the gear)

- **General**: game folder, build, console, mute, keep the game folder read-only during the run (the run starts under `sandbox-exec` with writes to the game folder denied; on by default), a window screenshot every N seconds (`screencapture`; macOS asks for Screen Recording permission the first time), the runtime's own window settings panel (`run-native.sh --settings`), and the theme.
- **Builds**: the repository clone, then a branch, an open pull request (`gh pr list`) or a local worktree. **Fetch and build** fetches, creates or updates a detached worktree under the launcher's folder (it refuses a worktree with local changes), and builds it under `nice -n 15`: `tools/macos/lift-all.sh` with the shared lift store when supported (about 40 minutes the first time, then reused for matching inputs), then a native `cargo build --release --locked -p baremetal`. The table lists every checkout with a built binary, its commit, build date, and whether its arm64 host and lift are ready. A checkout from before the arm64 path ran only under Rosetta, which the launcher no longer runs (#196).
- **Switches**: every `BAREMETAL_*` switch of the selected build, read from its `docs/switches.md` (generated from the registry), searchable and filterable by status, with its kind, default, on-rule and purpose. Bool switches are Default / On / Off (Off only where `0` turns them off); others take a value. A value set here wins over the quick settings.
- **Saves and cache**: the saves folder (`BAREMETAL_DATA_DIR`) and shader cache folder (`BAREMETAL_CACHE_DIR`), their sizes, **Warm the shader cache** (`baremetal translate --cache <game folder>`), cleaning the shader cache, and the size and cleaning of macOS's own GPU archive.
- **Runs**: every run started from the launcher with its build, switches, exit code, `run-summary.sh`, screenshots and the tester report.

The Wine route is not offered: the game no longer runs under Wine (`tools/macos/test-wine.sh` only runs the Windows tests).

## Where it keeps things

`~/Library/Application Support/BareMetalVI Launcher/`: `settings.json`, `runs.json`, `worktrees/` (branch and pull request checkouts), `lift/` (the recompiled title for the arm64 runtime: game-derived, never share it; `lift/store/` holds the lifts keyed by their inputs, so builds with the same lifter, compiler and title inputs share one, and keeps the 3 most recently used, about 4.5 GB each; a checkout's own lift from before the store moves in as `legacy-<time>` and ages out like the others) and `shots/`. The window mode is written to the runtime's own settings folder (`~/Library/Application Support/BareMetalVI/WindowMode`), as `run-native.sh --settings` does.

## Test hooks

`--theme <neonSunset|oceanDrive|midnightChrome>`, `--page <general|builds|switches|storage|runs>` (opens Settings on that page) and `--appearance <dark|light|system>` set the look for screenshots. `--autoplay <seconds>` presses Play when the launcher is ready and Stop after that many seconds, through the same calls as the buttons.

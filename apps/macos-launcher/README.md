# The tester launcher (macOS)

A SwiftUI app: pick your game folder once, choose Speed, Balanced or Quality, and press Play. It drives the repository's own scripts and the built `baremetal` binary (`tools/macos/run-native.sh`, `run-summary.sh`, `tester-report.sh`, `baremetal translate --cache`); it does not reimplement them. It has no dependencies beyond the Xcode command line tools.

It is a Swift package, not a Cargo crate: the workspace's `Cargo.toml` excludes this folder.

## Build and open

```bash
apps/macos-launcher/build-app.sh          # builds "BareMetalVI Launcher.app" in apps/macos-launcher/build/
open "apps/macos-launcher/build/BareMetalVI Launcher.app"
```

`swift build` in this folder builds the bare executable for development. The app needs macOS 14 or newer.

On first launch, click **Select Game Folder…**. Choose the folder containing the game executable to unlock Settings and **Play**. The runtime checks compatibility when you start the game. To change the folder later, open **Settings → General**. If macOS asks for access to Downloads, Desktop, or Documents, allow the launcher to read the folder. The launcher keeps the game folder read-only during runs by default.

Choose **Main** or **Beta** above Play. The launcher fetches and builds the one you choose when it is not on your Mac yet, and **Get the newest** updates it. The downloaded app first clones the repository into its own folder, once. For another branch, a pull request or a local worktree use **Settings → Builds**. Runtime builds need the prerequisites in the [repository setup guide](../../README.md#get-it-running).

## The main screen

- **Main or Beta.** Beta has the newest fixes and settings and is less tested. Each has its own checkout under the launcher's folder, so you can switch back at any time. The choices below follow the version: what it cannot do yet is locked.
- **Speed, Balanced, Quality, Custom.** The launcher knows the chip, the GPU cores and the memory of the Mac, and says which one it recommends. Quality is `--hardware-rays` as we test it. Balanced is the same with a smaller inner size. Speed is the same option too, because it also holds the speed settings, but with the rays off and at 720p. The option needs an M3; on an M1 or M2 every preset is the plain start, and they differ in size and screen sync only. A card shows fps only on the kind of Mac they were measured on.
- **The single choices** stand below: hardware ray tracing, console profile, sharpness, frame generation, screen sync, and the window, the sound and the fps display. Each one says in a line what it brings and what it costs; the info button has the longer explanation and what we measured on which Mac. Changing one of the first five makes the preset Custom. What the Mac or the build cannot do is locked, with the reason.
- **Frame generation** is off in every preset. It about doubles the frames you see, but the game itself does not run faster. It needs Beta for now, and with Series X the newest Beta. Wherever the launcher shows fps, real and shown fps are two numbers.
- **Play / Stop.** The launcher starts `tools/macos/run-native.sh` and passes only what differs from the script's own values. It never sets a memory value: below 24 GB the script does that. Before a start that takes long (translating the title's code for a new size, making the shaders for a new version) it says so, and shows the steps while they run. Stop sends one SIGTERM: the game finishes its GPU work and exits. The launcher never sends SIGKILL.
- **After the run** you see how it went in short (from `run-summary.sh`), and **Make a tester report** runs `tools/macos/tester-report.sh`, copies the text for the form and shows the packed log in Finder. Nothing is sent.
- **Saves** opens the save picker. Choose **Add Save…**, select a BareMetalVI data folder with saves or an extracted VIctory `SARC` slot folder, and enter a name. The launcher imports a copy of a SARC slot into its save library. Play reads and updates the selected saves and uses the usual folder for other game data.

All choices, their texts, numbers and switches are one table: [`Choices.swift`](Sources/BareMetalLauncher/Choices.swift). A new setting or a new number is one entry there.

The backdrop uses `xbs_splash.png` from your game folder by default (falling back to the active theme's vertical gradient when unavailable), or you can choose **Theme gradient** or a **Custom picture** in **Settings → General** (three themes: Dusk, Ocean Drive, Titanium). If your game folder's package config names a display name and logo, the launcher reads them from your folder at run time; nothing of the game is in this repository or copied anywhere.

## Settings (the gear)

- **General**: game folder, build, keep the game folder read-only during the run (the run starts under `sandbox-exec` with writes to the game folder denied; on by default), a window screenshot every N seconds (`screencapture`; macOS asks for Screen Recording permission the first time), the runtime's own window settings panel (`run-native.sh --settings`), and the theme.
- **Builds**: the repository clone, then a branch, an open pull request (`gh pr list`) or a local worktree. **Fetch and build** fetches, creates or updates a detached worktree under the launcher's folder (it refuses a worktree with local changes), and builds it under `nice -n 15` with `cargo build --release --locked -p baremetal`. The title's code is translated by the first Play, not here. The table lists every checkout with a built binary, its commit, build date, and whether it has ray tracing. A checkout whose `run-native.sh` does not keep the translated title by itself is too old for this launcher.
- **Switches**: every `BAREMETAL_*` switch of the selected build, read from its `docs/switches.md` (generated from the registry), searchable and filterable by status, with its kind, default, on-rule and purpose. Bool switches are Default / On / Off (Off only where `0` turns them off); others take a value. A value set here wins over the choices on the main screen, which then says so. Save switches under a name with **Save as a set…**.
- **Saves and cache**: the saves folder (`BAREMETAL_DATA_DIR`) and shader cache folder (`BAREMETAL_CACHE_DIR`), their sizes, **Warm the shader cache** (`baremetal translate --cache <game folder>`), cleaning the shader cache, and the size and cleaning of macOS's own GPU archive.
- **Runs**: every run started from the launcher with its build, switches, exit code, `run-summary.sh`, screenshots and the tester report.

The Wine route is not offered: the game no longer runs under Wine (`tools/macos/test-wine.sh` only runs the Windows tests).

## Where it keeps things

`~/Library/Application Support/BareMetalVI Launcher/`: `settings.json`, `runs.json`, `repository/` (its own clone, when it was not built from one), `worktrees/` (branch and pull request checkouts), `lift/` (the translated title, one folder for each game build and size, made by `run-native.sh`: game-derived, never share it) and `shots/`. The window mode is written to the runtime's own settings folder (`~/Library/Application Support/BareMetalVI/WindowMode`), as `run-native.sh --settings` does.

## Test hooks

`--theme <neonSunset|oceanDrive|midnightChrome>` and `--appearance <dark|light|system>` set the look for screenshots. `--page <general|builds|switches|storage|runs>` opens Settings on that page and `--page saves` opens the save picker. `--autoplay <seconds>` presses Play when the launcher is ready and Stop after that many seconds, through the same calls as the buttons.

`BMVI_RENDER=<folder> swift test --filter RenderTests` draws the main views into PNG files, light and dark, without a window on the screen.

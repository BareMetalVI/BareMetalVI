# The tester launcher (macOS)

A SwiftUI app that takes somebody without any computer knowledge from their own copy of the game to playing it. It drives the repository's own scripts and the built `baremetal` binary (`tools/macos/run-native.sh`, `run-summary.sh`, `tester-report.sh`, `baremetal translate --cache`) and, for the first setup, the bundled program `baremetal-setup`; it does not reimplement them. It has no dependencies beyond the Xcode command line tools.

It is a Swift package, not a Cargo crate: the workspace's `Cargo.toml` excludes this folder.

## Build and open

```bash
apps/macos-launcher/build-app.sh          # builds "BareMetalVI Launcher.app" in apps/macos-launcher/build/
open "apps/macos-launcher/build/BareMetalVI Launcher.app"
```

`swift build` in this folder builds the bare executable for development. The app needs macOS 14 or newer.

## The first start

Six screens with one button each: welcome, the game folder (choose it, drop it, or let the launcher look in the usual folders after a click), a check of the Mac, the missing parts, preparing the game, ready. The screen follows from what `baremetal-setup check` still finds missing ([`SetupFlow.swift`](Sources/BareMetalLauncher/SetupFlow.swift)), so a setup that was left goes on where it stopped. **Game → Set Up Again** opens it later. Before the long preparation the launcher warns when the Mac runs on its battery or has less than 20 GB free, and it asks for notifications only when the player clicks **Tell Me When It Is Done**.

`build-app.sh` puts the program into the app. Without it (`swift run`) the check says that the app is not complete; **Finish Later** leads to the main window, where everything else works. A version whose `run-native.sh` has no `--lift-only` prepares the game at its first start; the Play page shows the same progress then.

## The main window

- **Play** has one big button that does the next right thing: set up, choose the folder again, update, prepare, play, return to the game. [`HomeState.swift`](Sources/BareMetalLauncher/HomeState.swift) decides which, and a test checks that every state has exactly one. An update is offered when the Main or Beta version of the launcher's own copy has newer work; **Play Without It** skips it.
- **Smooth, Balanced, Best Picture.** Each card says what it means on this Mac, and one is marked as best for it. Best Picture is `--hardware-rays` as we test it, Balanced the same with a smaller inner size, Smooth the same option with the rays off and at 720p. The option needs an M3; on an M1 or M2 every picture is the plain start. On an M4 Max it is locked too: a tester's graphics chip hung with it (`Mac.raysHang`).
- **Controls** shows keyboard and mouse, PlayStation and Xbox side by side. A build that knows `BAREMETAL_KEYMAP` gets the keys of `docs/controls.md`; older ones get the keys that pressed a pad's buttons.
- **Saves** makes backups, puts one back (what was there is backed up first), and chooses which save is played. **Change… → Add Save…** takes a BareMetalVI data folder with saves or an extracted VIctory `SARC` slot folder; a copy of a slot goes into the launcher's save library.
- **Help** has a button for "does not start", "is slow" and "has no sound", and makes one file for somebody who helps: it is shown first, names of the user and the Mac are taken out, and nothing is sent.

Stop and **Close the Game** send one SIGTERM: the game finishes its GPU work and exits. The launcher never sends SIGKILL. It never sets a memory value either: below 24 GB `run-native.sh` does that. Closing the window during work leaves the app running; Quit asks first.

All choices, their texts, numbers and switches are one table: [`Choices.swift`](Sources/BareMetalLauncher/Choices.swift). A new setting or a new number is one entry there.

The backdrop of the Play page is a plain gradient; you can choose a **Custom picture** in **Settings → General** (three themes: Dusk, Ocean Drive, Titanium). If your game folder's package config names a display name, the launcher reads it from your folder at run time. No picture of the game is shown, and nothing of it is in this repository or copied anywhere.

## Settings (More Options, or Command-comma)

- **Picture and Sound**: every single choice with the frame rate we measured beside it: ray tracing, console profile, sharpness up to 4K and the shape of a MacBook screen, frame generation 2x, 3x and 4x, FSR 4 (only for a build that knows `BAREMETAL_FSR4`: Automatic sets nothing, Off sets `0`, and [`Fsr4.swift`](Sources/BareMetalLauncher/Fsr4.swift) says in one line what the program will do; without FSR4Mac 5.3 a button opens its makers' release page, and the launcher itself downloads nothing of it), screen sync, window, sound, fps display. The info button has the longer explanation. What the Mac or the build cannot do is locked; options locked for the same reason share one line. Frame generation is off in every preset: 2x about doubles the frames you see, but the controls do not get quicker. 3x and 4x are an experiment, for a build that knows `BAREMETAL_PRESENT_INTERPOLATION_FACTOR`.
- **General**: game folder, build, keep the game folder read-only during the run (on by default: a version whose `run-native.sh` knows `BAREMETAL_PROTECT_GAME_DIR` gets the folder in that variable and guards it itself; an older one starts under `sandbox-exec` with writes to the folder denied), a window screenshot every N seconds (`screencapture`; macOS asks for Screen Recording permission the first time), the runtime's own window settings panel (`run-native.sh --settings`), and the theme.
- **Versions**: Main or Beta, the repository clone, then a branch, an open pull request (`gh pr list`) or a local worktree. **Fetch and build** fetches, creates or updates a detached worktree under the launcher's folder (it refuses a worktree with local changes), and builds it under `nice -n 15` with `cargo build --release --locked -p baremetal`. The title's code is translated by the first Play, not here. The table lists every checkout with a built binary, its commit, build date, and whether it has ray tracing. A checkout whose `run-native.sh` does not keep the translated title by itself is too old for this launcher.
- **Advanced**: every `BAREMETAL_*` switch of the selected build, read from its `docs/switches.md` (generated from the registry), searchable and filterable by status, with its kind, default, on-rule and purpose. Bool switches are Default / On / Off (Off only where `0` turns them off); others take a value. A value set here wins over the choices under Picture and Sound, which then say so. Save switches under a name with **Save as a set…**.
- **Storage**: the saves folder (`BAREMETAL_DATA_DIR`) and shader cache folder (`BAREMETAL_CACHE_DIR`), their sizes, **Warm the shader cache** (`baremetal translate --cache <game folder>`), cleaning the shader cache, and the size and cleaning of macOS's own GPU archive.
- **History**: the game that runs now with its fps and log, and every run started from the launcher with its build, switches, exit code, `run-summary.sh`, screenshots and the tester report.

The Wine route is not offered: the game no longer runs under Wine (`tools/macos/test-wine.sh` only runs the Windows tests).

## Where it keeps things

`~/Library/Application Support/BareMetalVI Launcher/`: `settings.json`, `runs.json`, `repository/` (its own clone, when the app does not lie in one), `worktrees/` (branch and pull request checkouts), `lift/` (the translated title, one folder for each game build and size, made by `run-native.sh`: game-derived, never share it), `shots/` and `Backups/` (of the saves). The window mode is written to the runtime's own settings folder (`~/Library/Application Support/BareMetalVI/WindowMode`), as `run-native.sh --settings` does.

## Test hooks

`--theme <neonSunset|oceanDrive|midnightChrome>` and `--appearance <dark|light|system>` set the look for screenshots. `--page <picture|general|builds|runs|storage|switches>` opens Settings on that page and `--page <play|controls|saves|help>` that area of the window. `--autoplay <seconds>` presses Play when the launcher is ready and Stop after that many seconds, through the same calls as the buttons.

`BMVI_RENDER=<folder> swift test --filter RenderTests` draws the main views into PNG files, light and dark, without a window on the screen.

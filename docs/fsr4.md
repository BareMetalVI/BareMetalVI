# FSR 4

Used by itself if the player has installed the runtime, on a run whose title upscales itself (`BAREMETAL_UPSCALER=6`, as `--hardware-rays` sets it) from less than the output's size, on a Mac with 16 GB of memory or more (it takes about 320 MB; with less, name the folder yourself). Without the runtime, on an older macOS or after any fault the title's own upscaler runs, and the log says why. `BAREMETAL_FSR4=0` turns it off. Nothing of AMD's is in this repository or in our releases, and nothing is fetched: the player installs the runtime.

1. Install a FSR 4 runtime for Mac that hooks MetalFX (FSR4Mac, which brings `libMFXSwitch.dylib`; Apple silicon, macOS 26 or later). It is not ours; its terms are its own.
2. Start the game: `FSR4Mac.app` is found in `/Applications` and `~/Applications`. `BAREMETAL_FSR4=<folder>` names another place, or the `MFXSwitch` folder alone.

`BAREMETAL_FSR4_MODEL` picks the model: `full`, `full-rg`, `lite` or `lite-rg`. Unset (`auto`), it is `full` on Apple M5 (`Apple10`) or newer with 24 GB of memory or more, and `lite` otherwise. The runtime's makers measured 720p to 1080p on a base M5: 2.5 ms a picture for `lite`, 3.9 ms for `full`. On an M4 Pro (24 GB, 720p to 1080p) we measured 3.7 ms a picture for `lite` and 7.2 ms for `full`.

macOS refuses the library ("library load disallowed by system policy") as long as it does not trust the downloaded app. Only the player can decide that; we do not work around it.

What happens at the start (`crates/baremetal-metal/src/fsr4.rs`):

- The library is loaded only from that folder, and only if the BLAKE3 of the whole folder is in `KNOWN`. An unknown version is not loaded; the log names its hash. Look at the version, then add the line. An update of the app is another version.
- A made-up picture is upscaled by MetalFX and by the runtime. If both are the same picture, the runtime did not answer, and it is not used. This also makes the scaler and has its programs compiled before the title's first picture.
- This takes about 13 seconds. An installed runtime does it beside the title's own start, and the title upscales itself until it is ready, so a runtime that hangs holds nothing up. With a named folder the title waits.
- Before the title is opened, and only if a runtime will be loaded, the whole program gives up starting other programs and the network, for good (`baremetal_platform::lock`). It then tries both; if either still works, the runtime is not loaded. The title's own network calls are refused too, and in the Settings window what needs another program (icon, name, web pages, opening the log) answers "Not available while FSR 4 is on". The log says `FSR 4: the lock is on`.
- macOS allows one lock for each program, so the same one also protects the game folder (`BAREMETAL_PROTECT_GAME_DIR`). Started inside a sandbox that allows programs or the network, the runtime is not loaded.
- If two starts in a row end during it, the runtime may have taken the program down: it is left alone from then on. The log names the note to delete.
- `FSR4_COMPILE=0` and `FSR4_PANEL=0` are set unless you set them: the runtime then starts no compiler and shows no panel in the game.
- If any step fails, a line `FSR 4 is off, the title keeps its own upscaler: <why>` says so.

In play (`gfx/title_upscale.rs` in baremetal-metal, `native/title_upscale.rs` in baremetal-gpu) the title keeps the temporal upscaler it runs itself on a Series X. Where it dispatches that, FSR 4 makes the picture from the same colour, depth, motion, jitter, exposure and cut, and writes the title's output. It also writes the title's history, as after a cut, so that the title can go on from any picture.

The title's own dispatch runs instead, for that picture, if anything does not fit: another size than the one at the start (`BAREMETAL_OUTPUT`, `BAREMETAL_RENDER_SCALE`), another format, numbers that cannot be read. A line `FSR 4: the title upscales itself: <why>` says why, and FSR 4 starts anew after it. A picture that the runtime itself declines goes to MetalFX without a word: its interface does not tell.

On the `frame time:` line: `fsr4` counts the pictures shown, `fsr4_fallback` those the title had to make, `fsr4_late` those whose jitter changed between the submission and the GPU (0 is expected), and `fsr4_cpu_us` and `fsr4_gpu_us` what it took, `fsr4_own_us` the part of our own passes around the model.

`FSR4=1/0` in `BAREMETAL_AB_SCHEDULE` takes turns within one run. The title's side then goes on from FSR 4's last picture and FSR 4's side starts anew. For a comparison of pictures `BAREMETAL_FSR4_BOTH=1` makes both all the time, each with its own history, and shows one; the times then mean nothing.

Kept frames through the same way, without the title: `BAREMETAL_FSR4=<folder> BAREMETAL_UPSCALE_FRAMES=<in>,<out> cargo test --release -p baremetal-metal --lib -- --ignored --nocapture title_upscale::tests::kept_frames`; `,1920x1080` behind it blows them up to that size and goes to twice that, for the times. Without `BAREMETAL_FSR4` MetalFX does them.

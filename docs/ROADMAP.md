# Roadmap

Updated 30 November 2026. The roadmap is the issue tracker: every open problem is one issue, ranked P0 to P2, with what is known, what to try next and how to check the fix. The [board](https://github.com/users/LakshanSivakumar/projects/1) shows who has what. The deep detail, with addresses and every diagnostic switch, is in [native-host.md](native-host.md) and [native-host-2.md](native-host-2.md).

**Where it stands:** the title boots, plays its boot movie, shows the start screen and every setup screen, loads story mode and runs into the first scene. On `dev` the first interior is lit and its walls are drawn. It runs at 1 to 3 fps, with speckles, dropped draws, freezes and GPU time-outs still open. A recompiled arm64 path (no Rosetta) is on `dev` too (#160): two windowed runs on its pre-merge branch went 10 minutes without a crash, at about the frame rate Rosetta gives; it has not been run on `dev` yet; its follow-ups are #166. The README has a progress table by area.

**Order of work:** a correct picture first, then stability, then loading, then frame rate.

Tracking issues: [#32](../../../issues/32) (start here) and [#250](../../../issues/250) (the graphics push). They hold no work of their own, so they are not listed below.

## P0: blocks a correct, stable first scene

- [#1](../../../issues/1) Prologue interior is black: the light-list compute shaders are refused
- [#2](../../../issues/2) Cross-lane compute: a wave vote used as a branch is refused (needs if-conversion)
- [#3](../../../issues/3) Interior walls missing: wall meshes are over Metal's 32 KiB mesh output limit
- [#4](../../../issues/4) Depth twin textures: the lit world still needs VICTORY_DEPTH_TWINS=0
- [#7](../../../issues/7) GPU hangs and time-outs in the world; a stop can strand about 20 GB and reset the Mac
- [#8](../../../issues/8) Metal runs out of GPU memory on 16 GB Macs after the menus
- [#9](../../../issues/9) World freezes about 2 minutes in: a job thread spins on a lookup for a freed object
- [#10](../../../issues/10) Deterministic crash at the intro mission prestream, and a refused submission loses its fence signals
- [#227](../../../issues/227) Runs crash during the world load: title pointers overwritten with floats

## P1: wrong or missing, but the scene still runs

- [#11](../../../issues/11) Shaders that read buffer and image descriptor fields as numbers are refused (hundreds of programs)
- [#12](../../../issues/12) Lane-mask joins and other wave64 lowering refusals (about 100 compute programs)
- [#13](../../../issues/13) About 1.4 percent of world draws have no pipeline and draw nothing
- [#14](../../../issues/14) Huge flat polygons and smears while walking through the prison
- [#15](../../../issues/15) Descriptor table entries are mirrored at submission, not at recording; the title also writes about 40k records a frame with plain stores
- [#18](../../../issues/18) Metal's compiler service crashes on some world pipelines, and the first run still pays each crash
- [#19](../../../issues/19) The world takes about 4.5 minutes to appear, and every translator change makes the next run cold
- [#21](../../../issues/21) Pass trace writes no pictures when the folder is missing, and cannot open its window at a shader
- [#22](../../../issues/22) Textures the GPU writes and the title reads on the CPU must go back to title memory (water simulation)
- [#54](../../../issues/54) Interiors get no indirect light: the ray-tracing structure builder is off and the irradiance cache stays empty
- [#202](../../../issues/202) Command recording stalls: indirect mesh translation and Metal pipeline creation still run under the lock
- [#323](../../../issues/323) Metal Shader Converter drops the LDS fence from combined UAV+LDS barriers (mode 1|2|8): do all of ours lose LDS ordering?

## P2: later

- [#23](../../../issues/23) World frame rate is about 0.5 to 1.7 fps: measure where a frame goes, then speed it up
- [#24](../../../issues/24) Run summary and target dump tools: report fatal signals and timing lines, decode HDR values correctly
- [#26](../../../issues/26) Audio: reverb and convolution effects are silent
- [#27](../../../issues/27) Win32 gaps on the native host: DuplicateHandle, OpenThread, ExitThread, init-once, FLS, module paths, stack faults
- [#28](../../../issues/28) The title's "Building" pool fills up at low frame rates and the title stops at its own breakpoint
- [#40](../../../issues/40) Check the marked guesses about console behaviour against the GDK reference
- [#128](../../../issues/128) Texture sync under the host lock: uploads, segments built twice and per-submission keep passes (~19-36 ms a world frame)
- [#208](../../../issues/208) shader: #195's GDS refusal and guarded-write lanes have no test that fails without them
- [#273](../../../issues/273) shader: 6 compute shaders refused for an uneven s_barrier in the lockstep retry after #256's split-wave LDS check
- [#288](../../../issues/288) Lockstep: title barriers in loops whose trip count can't be proved alike across the group (17 programs)
- [#314](../../../issues/314) macOS: give the running app a recognizable Dock icon

## Not yet ranked

Open, but with no P0-P2 label yet. The maintainer ranks them.

Picture and shaders:

- [#67](../../../issues/67) Fine grain in interiors: it settles into the TAA history (df11dcd012cd7382); is our jitter or noise seed stuck?
- [#133](../../../issues/133) Prison cell: facing the window, the picture goes near-black with orange blobs and never recovers
- [#176](../../../issues/176) Prison cell: a wall shows green outlined patches and a red blob (a layer drawn with the wrong channels?)
- [#308](../../../issues/308) Refused-shader dispatch drops grew about 8x, world frames are 30% slower and character hair no longer renders
- [#329](../../../issues/329) The house scene can still turn white with BVH enabled after #313
- [#331](../../../issues/331) shader: 3 route compute programs refused for an uneven s_barrier behind a mask-form branch on a shared value (since #256)
- [#346](../../../issues/346) Compute over Metal's 32 KiB: share the title's LDS with the exchange slots

Loading and frame rate:

- [#100](../../../issues/100) ExecuteIndirect translates a shader under the host lock; 170 KB compute shaders take 4 to 10 minutes and freeze the title
- [#108](../../../issues/108) Pipeline lookups wait behind archive adds that hold the write lock for up to 45 s
- [#334](../../../issues/334) Compute b0095eb50222e808 takes 10.9 ms a dispatch (14% of world GPU time): lockstep's paired form comes too late
- [#341](../../../issues/341) Texture probes cost 80-150 ms a world frame; the per-frame probe budget (off by default) cuts it to about 12 ms
- [#345](../../../issues/345) The bindless draw-source scan (BAKE_SOURCES) costs 30-38 ms a world frame under the title lock
- [#357](../../../issues/357) Pool-alias refresh costs about 11 ms a world frame under the title lock

Crashes, host and platform:

- [#196](../../../issues/196) arm64 (no Rosetta): open again, stability and memory
- [#266](../../../issues/266) M2 Series S native host hits the map allocator breakpoint during first cinematic
- [#305](../../../issues/305) Port GPU/Metal performance and 16 GB memory improvements from the Victory fork
- [#366](../../../issues/366) Runs crash in the world after 7 to 24 minutes: null reads at three different sites
- [#373](../../../issues/373) Metal aborts the gpu test binary: a compute encoder released without endEncoding in submit_passes

Follow-ups of merged pull requests:

- [#147](../../../issues/147) #52 follow-ups: helper lanes, guess markers, read_kept DPP match
- [#166](../../../issues/166) #160 follow-ups: AVX/AVX2 now reported on the Rosetta path, diagnostics naming, policy questions, arm64 risks

Ideas:

- [#280](../../../issues/280) Idea: descriptor heap entries as 8-byte gpuResourceIDs in a shader-indexed buffer, instead of per-pass remirroring
- [#283](../../../issues/283) MetalFX for the output: spatial and temporal upscaling and frame generation as BAREMETAL_UPSCALER options

Tests and tools:

- [#148](../../../issues/148) Flaky tests in local macOS runs
- [#282](../../../issues/282) BAREMETAL_SCRIPT_INPUT: synthetic key events from a script file, to reproduce movement-dependent bugs
- [#297](../../../issues/297) shader: differential equivalence fuzzer over multi-wave split-LDS programs (equivalence harness, milestone 1)
- [#371](../../../issues/371) Pass trace reads the wrong mip levels of textures made without their top level (Metal: "Specified mipmap level OOB")

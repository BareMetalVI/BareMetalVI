# Roadmap

Updated 28 November 2026. The roadmap is the issue tracker: every open problem is one issue, ranked P0 to P2, with what is known, what to try next and how to check the fix. The [board](https://github.com/users/LakshanSivakumar/projects/1) shows who has what. The deep detail, with addresses and every diagnostic switch, is in [native-host.md](native-host.md) and [native-host-2.md](native-host-2.md).

**Where it stands:** the title boots, plays its boot movie, shows the start screen and every setup screen, loads story mode and runs into the first scene. On `dev` the first interior is lit and its walls are drawn. It runs at 1 to 3 fps, with speckles, dropped draws, freezes and GPU time-outs still open. A recompiled arm64 path (no Rosetta) is on `dev` too (#160): two windowed runs on its pre-merge branch went 10 minutes without a crash, at about the frame rate Rosetta gives; it has not been run on `dev` yet; its follow-ups are #166. The README has a progress table by area.

**Order of work:** a correct picture first, then stability, then loading, then frame rate.

## P0: blocks a correct, stable first scene

- [#1](../../../issues/1) Prologue interior is black: the light-list compute shaders are refused
- [#2](../../../issues/2) Cross-lane compute: a wave vote used as a branch is refused (needs if-conversion)
- [#3](../../../issues/3) Interior walls missing: wall meshes are over Metal's 32 KiB mesh output limit
- [#4](../../../issues/4) Depth twin textures: the lit world still needs BAREMETAL_DEPTH_TWINS=0
- [#5](../../../issues/5) Translator accepts shapes it computes wrongly (split-wave first lane, guarded write, loop mask, 16-bit load)
- [#7](../../../issues/7) GPU hangs and time-outs in the world; a stop can strand about 20 GB and reset the Mac
- [#8](../../../issues/8) Metal runs out of GPU memory on 16 GB Macs after the menus
- [#9](../../../issues/9) World freezes about 2 minutes in: a job thread spins on a lookup for a freed object
- [#10](../../../issues/10) Deterministic crash at the intro mission prestream, and a refused submission loses its fence signals

## P1: wrong or missing, but the scene still runs

- [#11](../../../issues/11) Shaders that read buffer and image descriptor fields as numbers are refused (hundreds of programs)
- [#12](../../../issues/12) Lane-mask joins and other wave64 lowering refusals (about 100 compute programs)
- [#13](../../../issues/13) About 1.4 percent of world draws have no pipeline and draw nothing
- [#14](../../../issues/14) Speckles around hair and on dark walls, and a few stray triangles
- [#15](../../../issues/15) Descriptor table entries are mirrored at submission, not at recording; the title also writes about 40k records a frame with plain stores
- [#17](../../../issues/17) Access violation at image+0x4dac5bf before the world: a pool link holds a garbage offset
- [#18](../../../issues/18) Metal's compiler service crashes on some world pipelines, and the first run still pays each crash
- [#19](../../../issues/19) The world takes about 4.5 minutes to appear, and every translator change makes the next run cold
- [#20](../../../issues/20) Cap unbounded GPU work, so a garbage indirect record cannot hang the Mac's GPU
- [#21](../../../issues/21) Pass trace writes no pictures when the folder is missing, and cannot open its window at a shader
- [#22](../../../issues/22) Textures the GPU writes and the title reads on the CPU must go back to title memory (water simulation)
- [#54](../../../issues/54) Interiors get no indirect light: the ray-tracing structure builder is off and the irradiance cache stays empty
- [#57](../../../issues/57) Wave32 compute refused as "a lane mask holding lanes elsewhere read as data: a program input": run it in lockstep
- [#73](../../../issues/73) World compute b0d5ffa0801b7450 refused: a title barrier in a loop of two trips

## P2: later

- [#23](../../../issues/23) World frame rate is about 0.5 to 1.7 fps: measure where a frame goes, then speed it up
- [#24](../../../issues/24) Run summary and target dump tools: report fatal signals and timing lines, decode HDR values correctly
- [#25](../../../issues/25) Input: taps between two of the title's pad readings are lost at low frame rates
- [#26](../../../issues/26) Audio: reverb and convolution effects are silent
- [#27](../../../issues/27) Win32 gaps on the native host: DuplicateHandle, OpenThread, ExitThread, init-once, FLS, module paths, stack faults
- [#28](../../../issues/28) The title's "Building" pool fills up at low frame rates and the title stops at its own breakpoint
- [#31](../../../issues/31) arm64 recompile (no Rosetta): resume the paused work
- [#40](../../../issues/40) Check the marked guesses about console behaviour against the GDK reference
- [#128](../../../issues/128) Texture sync under the host lock: uploads, segments built twice and per-submission keep passes (~19-36 ms a world frame)
- [#183](../../../issues/183) World compute aa1673493f23f77b refused: 33,792 bytes of threadgroup memory is over Metal's 32 KiB (it now translates in the paired form; a world run should confirm)
- [#184](../../../issues/184) Diagnostics gaps: refused mesh draws aren't attributed per pipeline, translation timing has no hash, profile keys mix device/list/queue slots
- [#288](../../../issues/288) Lockstep: title barriers in loops with a shared trip count (four of the original 17 now unroll, and two sorting programs reach a descriptor refusal)

## Not yet ranked

Open, but with no P0-P2 label yet. The maintainer ranks them.

Picture and shaders:

- [#67](../../../issues/67) Fine grain in interiors: it settles into the TAA history (df11dcd012cd7382); is our jitter or noise seed stuck?
- [#102](../../../issues/102) Shaders refused as "an image dimension (cube or MSAA)": 97 programs that load cube or MSAA image descriptors as data
- [#117](../../../issues/117) M1: 9 mesh+pixel pairs fail at Metal pipeline creation with "Unsupported i64 atomic operation"
- [#133](../../../issues/133) Prison cell: facing the window, the picture goes near-black with orange blobs and never recovers
- [#164](../../../issues/164) #159 regression: one unsupported descriptor in a scalar load refuses its siblings' size fields
- [#346](../../../issues/346) Compute over Metal's 32 KiB: share the title's LDS with the exchange slots (follow-up to #183, for programs the paired form does not take)

Loading and frame rate:

- [#100](../../../issues/100) ExecuteIndirect translates a shader under the host lock; 170 KB compute shaders take 4 to 10 minutes and freeze the title
- [#108](../../../issues/108) Pipeline lookups wait behind archive adds that hold the write lock for up to 45 s (the wait ended with #206; what is left is lookups during an add missing the archive being added to)
- [#109](../../../issues/109) Texture scanner: render targets are 71% of the bytes it reads each round

Follow-ups of merged pull requests:

- [#145](../../../issues/145) Lockstep follow-ups from #132
- [#147](../../../issues/147) #52 follow-ups: helper lanes, guess markers, read_kept DPP match
- [#150](../../../issues/150) #141 follow-ups: test the cross-block guard list and back-edge clear, and sweep the world corpus
- [#166](../../../issues/166) #160 follow-ups: AVX/AVX2 now reported on the Rosetta path, diagnostics naming, policy questions, arm64 risks

Tests and tools:

- [#62](../../../issues/62) Shader corpus sweeps: 2-3x faster per check (cache, dedupe, longest first)
- [#143](../../../issues/143) Restore the two pieces_tests #120 deleted from pipeline.rs by accident
- [#144](../../../issues/144) BAREMETAL_TRACE_RECORDS (#126) can report false zero group counts: readback doesn't wait for the GPU
- [#148](../../../issues/148) Flaky tests in local macOS runs
- [#167](../../../issues/167) loader: resident() overruns its mincore buffer, and the memory-search test aborts

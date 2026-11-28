# Roadmap

Updated 28 November 2026. The roadmap is the issue tracker: every open problem is one issue, ranked P0 to P2, with what is known, what to try next and how to check the fix. The [board](https://github.com/users/LakshanSivakumar/projects/1) shows who has what. The deep detail, with addresses and every diagnostic switch, is in [native-host.md](native-host.md) and [native-host-2.md](native-host-2.md).

**Where it stands:** the title boots, plays its boot movie, shows the start screen and every setup screen, loads story mode and runs into the first scene. On `dev` the first interior is lit and its walls are drawn. It runs at 1 to 3 fps, with speckles, dropped draws, freezes and GPU time-outs still open. The README has a progress table by area.

**Order of work:** a correct picture first, then stability, then loading, then frame rate.

## P0: blocks a correct, stable first scene

- [#1](../../../issues/1) Prologue interior is black: the light-list compute shaders are refused
- [#2](../../../issues/2) Cross-lane compute: a wave vote used as a branch is refused (needs if-conversion)
- [#3](../../../issues/3) Interior walls missing: wall meshes are over Metal's 32 KiB mesh output limit
- [#4](../../../issues/4) Depth twin textures: the lit world still needs BAREMETAL_DEPTH_TWINS=0
- [#5](../../../issues/5) Translator accepts shapes it computes wrongly (split-wave first lane, guarded write, loop mask, 16-bit load)
- [#6](../../../issues/6) Stores and loads through structured or typed buffer views are lost (stride table never bound)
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
- [#16](../../../issues/16) Texture views bound with the wrong type (cube, 3D, array) and the brightness logo draws as half a rectangle
- [#17](../../../issues/17) Access violation at image+0x4dac5bf before the world: a pool link holds a garbage offset
- [#18](../../../issues/18) Metal's compiler service crashes on some world pipelines, and the first run still pays each crash
- [#19](../../../issues/19) The world takes about 4.5 minutes to appear, and every translator change makes the next run cold
- [#20](../../../issues/20) Cap unbounded GPU work, so a garbage indirect record cannot hang the Mac's GPU
- [#21](../../../issues/21) Pass trace writes no pictures when the folder is missing, and cannot open its window at a shader
- [#22](../../../issues/22) Textures the GPU writes and the title reads on the CPU must go back to title memory (water simulation)

## P2: later

- [#23](../../../issues/23) World frame rate is about 0.5 to 1.7 fps: measure where a frame goes, then speed it up
- [#24](../../../issues/24) Run summary and target dump tools: report fatal signals and timing lines, decode HDR values correctly
- [#25](../../../issues/25) Input: taps between two of the title's pad readings are lost at low frame rates
- [#26](../../../issues/26) Audio: reverb and convolution effects are silent
- [#27](../../../issues/27) Win32 gaps on the native host: DuplicateHandle, OpenThread, ExitThread, init-once, FLS, module paths, stack faults
- [#28](../../../issues/28) The title's "Building" pool fills up at low frame rates and the title stops at its own breakpoint
- [#29](../../../issues/29) Native macOS: run from a Game Mode app bundle, schedule title threads as user-interactive, keep the HUD commit current
- [#30](../../../issues/30) Pin untested helpers with unit tests and add GPU value tests for computed and indexed buffers
- [#31](../../../issues/31) arm64 recompile (no Rosetta): resume the paused work

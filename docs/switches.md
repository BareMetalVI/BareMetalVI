# Switches

Generated from `crates/baremetal-core/src/switch/table.rs` by `cargo xtask switches`: edit the table, not this page. `cargo xtask policy` fails when the page is stale.

The idea of listing switches in one place for testers comes from #517 by @bulbulogludemir.

An on/off switch is on for a non-zero number (`1`), off when unset, empty or `0`. Any other value (`true`, `yes`) logs one warning and keeps the default. A switch with a different value (a folder, a list, a size) says so in its description. Default-on switches turn off with `0`. Kill switches go 7 days after the change they guard is merged, experiments after 14; rows from before the rule have no date.

## Config

| Name | Default | Description | Owner | Expires |
|---|---|---|---|---|
| `BAREMETAL_BARRIER_FENCE` | unset | How group barriers fence memory: combined, lds or split. | - | - |
| `BAREMETAL_CACHE_DIR` | unset | Derived-data folder (shader and pipeline caches). Overrides the config file. | - | - |
| `BAREMETAL_CONFIG` | unset | Path of the configuration file (default ./baremetal.toml). | - | - |
| `BAREMETAL_CONSOLE_DXC` | unset | Path of the console SDK's dxc.exe, for the console-versus-PC shader comparisons. | - | - |
| `BAREMETAL_DATA_DIR` | unset | Folder for saves and other kept data. Overrides the config file. | - | - |
| `BAREMETAL_DXC_DYLIB` | unset | Path of the DXC library for --dxc under Rosetta. | - | - |
| `BAREMETAL_FIDELITYFX_DIR` | unset | Folder of the FidelityFX libraries. Overrides the config file. | - | - |
| `BAREMETAL_GAME_DIR` | unset | The title's folder. Overrides the config file. | - | - |
| `BAREMETAL_INPUT_LATCH` | unset | A tap between two game input readings is seen, for play at a few frames a second. | - | - |
| `BAREMETAL_KEYS` | unset | Scripted keys for a headless run: <time>:<key>,... | - | - |
| `BAREMETAL_KEYS_FILE` | unset | A file of scripted keys, one per line (adds to KEYS). | - | - |
| `BAREMETAL_LIFT_DIR` | unset | Folder of the recompiled title: rt/librt.dylib and the lifted images. | - | - |
| `BAREMETAL_LOG` | info | Log filter (falls back to RUST_LOG), for example info or baremetal_gpu=debug. | - | - |
| `BAREMETAL_MESH_PAIRS_OUT` | unset | Output folder of the translate command for mesh pairs. | - | - |
| `BAREMETAL_METAL_REQUEST_RESIDENCY` | off | Asks the residency set to stay resident. | - | - |
| `BAREMETAL_METAL_RESIDENCY_SETS` | unset | Keeps the title's pool buffers in one residency set on every queue. | - | - |
| `BAREMETAL_METAL_TEXTURE_BUDGET_MB` | unset | Texture memory budget in MiB; no budget when unset. | - | - |
| `BAREMETAL_MIRROR_CACHE_LIMIT` | unset | Size limit of the mirror cache (built-in when unset). | - | - |
| `BAREMETAL_MSC_DYLIB` | off | Path of Apple's universal libmetalirconverter.dylib. | - | - |
| `BAREMETAL_OUTPUT` | unset | Output size and render scale, for example 1280x720. | - | - |
| `BAREMETAL_PASSES_PER_BUFFER` | unset | Passes of a split submission per command buffer. | - | - |
| `BAREMETAL_PC_DXC` | unset | Path of dxc.exe for the PC comparisons (else the newest Windows SDK's). | - | - |
| `BAREMETAL_PRESENT_DELAY_MS` | 0 | Slows every present by this many milliseconds, to find what a trigger follows. | - | - |
| `BAREMETAL_PRESENT_PLANE` | unset | Which present plane the native host shows; all planes in the title's order when unset. | - | - |
| `BAREMETAL_PREWARM_FIRST` | on | Translates the containers the title will need before it starts. 0 turns it off. | - | - |
| `BAREMETAL_PREWARM_WORKERS` | unset | Size of the prewarm pool instead of all cores but two. | - | - |
| `BAREMETAL_READ_CACHE` | unset | <dir>:<prefix>: keeps the blocks DirectStorage reads from files under the prefix in the folder. | - | - |
| `BAREMETAL_RENDER_SCALE` | unset | Render scale used with the upscaler; off without it. | - | - |
| `BAREMETAL_REPORT_HDR` | off | 1 tags 10-bit output as PQ/BT.2020 (native HDR is opt-in). | - | - |
| `BAREMETAL_SHADER_LOOP_LIMIT` | built-in | Shader loop iteration limit in diagnostics builds (decimal or hex). | - | - |
| `BAREMETAL_STICK_DEADZONE` | unset | Controller sticks go through a dead zone first, for play at a few frames a second. | - | - |
| `BAREMETAL_TEXTURE_SCAN_MBPS` | unset | The scanner's rate in MiB a second (300 when unset). | - | - |
| `BAREMETAL_TITLE_QOS` | built-in | Quality-of-service class of the title threads (#29). | #29 | - |
| `BAREMETAL_TITLE_SHADERS` | unset | Folder of <stage>_<hash>.bin shader files, when the title's own are not available. | - | - |
| `BAREMETAL_UPSCALER` | unset | Upscaler mode of the native host (6 is the console's). | - | - |
| `BAREMETAL_WINDOW_MAX` | unset | WIDTHxHEIGHT: a smaller limit for the title's window than the screen, without changing its targets. | - | - |
| `BAREMETAL_XMA_REFERENCE` | unset | Folder of reference output for the XMA decoder checks. | - | - |
| `BAREMETAL_XMA_STREAMS` | unset | Folder of saved XMA input buffers to walk and decode. | - | - |

## Trace

| Name | Default | Description | Owner | Expires |
|---|---|---|---|---|
| `BAREMETAL_DSTORAGE_LOG` | off | Logs DirectStorage worker progress every second. | - | - |
| `BAREMETAL_FIND_POOL` | unset | <slot bytes>,<slots>: at the first pool breakpoint, looks for a pool of that shape. | - | - |
| `BAREMETAL_FIND_QWORD` | unset | Searches title memory for this qword at the first breakpoint. | - | - |
| `BAREMETAL_PASS_TIMING` | unset | Times each pass of a submission on the GPU (diagnostics). | - | - |
| `BAREMETAL_PASS_TIMING_BY_PROGRAM` | off | With PASS_TIMING: a compute pass ends where the program changes, so the timing ranks programs. | - | - |
| `BAREMETAL_PROBES_ASYNC` | off | Texture probe reads on a worker thread, one round at a time. | - | - |
| `BAREMETAL_PROFILE` | unset | Traced-call lines and per-interface call profile (names like list!0x230). | - | - |
| `BAREMETAL_STACKS` | unset | <seconds>[,<seconds>...]: prints where every thread is at those times. | - | - |
| `BAREMETAL_STACKS_FILE` | unset | File for the STACKS dumps. | - | - |
| `BAREMETAL_STATS_HUD` | off | Shows the statistics overlay in the window. | - | - |
| `BAREMETAL_SUBMIT_TIMING` | off | One line per ExecuteCommandLists with the submission's timing (#461). | #461 | - |
| `BAREMETAL_TRACE_ARCHIVE` | off | One line per pipeline archive writer round. | - | - |
| `BAREMETAL_TRACE_BIND` | off | Logs the first bind of each pipeline. | - | - |
| `BAREMETAL_TRACE_CALLBACKS` | off | Logs every title code address passed to a host import or method. | - | - |
| `BAREMETAL_TRACE_COMMITS` | off | One line per committed command buffer. | - | - |
| `BAREMETAL_TRACE_CONSOLE_FLOW` | off | Logs why a program does not take the console flow. | - | - |
| `BAREMETAL_TRACE_CONTENT` | unset | Logs the content of every texture and buffer for the first draws into a depth target. | - | - |
| `BAREMETAL_TRACE_DESCRIPTORS` | off | Counts the descriptor records the title rewrites with plain stores; sites also logs the store sites (#43). | #43 | - |
| `BAREMETAL_TRACE_DISPATCH_FLAGS` | off | Logs the flags of dispatches. | - | - |
| `BAREMETAL_TRACE_DSP` | off | Logs DSP descriptors. | - | - |
| `BAREMETAL_TRACE_DSTORAGE_FILES` | off | Logs DirectStorage reads per file (first and every power of two). | - | - |
| `BAREMETAL_TRACE_FAILS` | unset | Logs the arguments and result of failing host calls. | - | - |
| `BAREMETAL_TRACE_FILES` | off | Logs file reads per file (first and every power of two). | - | - |
| `BAREMETAL_TRACE_FLOW` | unset | Logs every compute dispatch and indirect mesh execution. | - | - |
| `BAREMETAL_TRACE_FLOW_DRAWS` | off | With TRACE_FLOW: also every draw the capture records. | - | - |
| `BAREMETAL_TRACE_FLOW_DUMP` | unset | With TRACE_FLOW: the words (at most 96) of every argument for these shaders. | - | - |
| `BAREMETAL_TRACE_FLOW_IMAGES` | unset | With TRACE_FLOW: writes slice 0 of each texture the late passes read to this folder. | - | - |
| `BAREMETAL_TRACE_FLOW_SNAP` | unset | With TRACE_FLOW: texel statistics of the textures a pass reads. | - | - |
| `BAREMETAL_TRACE_FLOW_SNAP_AT` | unset | With TRACE_FLOW_SNAP: at the draws of pipelines with these stage hashes. | - | - |
| `BAREMETAL_TRACE_FLOW_TEXTURES` | unset | With TRACE_FLOW: the depth twin planes and the copies. | - | - |
| `BAREMETAL_TRACE_FLOW_WHEN` | unset | When the flow capture may start: seconds, or a file that must exist. | - | - |
| `BAREMETAL_TRACE_FORMATS` | off | Logs each DXGI format the title uses that is not handled. | - | - |
| `BAREMETAL_TRACE_FRAME_TIME` | off | Per-frame timing counters. | - | - |
| `BAREMETAL_TRACE_FREED` | off | Logs the memory ranges the host gives back. | - | - |
| `BAREMETAL_TRACE_GATE` | off | Keeps the gate fills of compute passes so they can be logged (Metal). | - | - |
| `BAREMETAL_TRACE_GPU_FAILS` | off | Names a pipeline whose GPU failures are logged. | - | - |
| `BAREMETAL_TRACE_HANDLES` | off | Logs handle creation and release. | - | - |
| `BAREMETAL_TRACE_HEAP_DRAWS` | unset | Logs how a heap's mirror stands against each draw's key. | - | - |
| `BAREMETAL_TRACE_HEAP_SET` | unset | Logs the heap sets: all, idle or never. | - | - |
| `BAREMETAL_TRACE_HOLD` | off | Logs the held events: a head is reported once. | - | - |
| `BAREMETAL_TRACE_IC` | unset | Logs what the irradiance-cache shade check sees, optionally every Nth time. | - | - |
| `BAREMETAL_TRACE_IMPORTS` | off | Logs each import thunk the title calls (also read by the recompiled runtime). | - | - |
| `BAREMETAL_TRACE_INDIRECT_GPU` | unset | Logs indirect GPU records the title writes again. | - | - |
| `BAREMETAL_TRACE_KIT` | off | Logs what the title uses that the console kit defines and we do not handle. | - | - |
| `BAREMETAL_TRACE_MEMORY` | unset | Logs what the host keeps besides texture copies: buffers over pools. | - | - |
| `BAREMETAL_TRACE_MESH_COUNTS` | off | Logs what the mesh dispatches ask for, read from title memory. | - | - |
| `BAREMETAL_TRACE_MISSING` | off | Logs the first calls of each unwritten method slot. | - | - |
| `BAREMETAL_TRACE_MISSING_CALLS` | unset | How many calls of each unwritten method slot TRACE_MISSING logs (12 when unset). | - | - |
| `BAREMETAL_TRACE_OWNERS` | off | Who made each region of memory. | - | - |
| `BAREMETAL_TRACE_PASSES` | unset | Dumps the passes of a frame to this folder. | - | - |
| `BAREMETAL_TRACE_PASSES_DUMP_EACH` | off | With TRACE_PASSES: dumps at every present, not only the last. | - | - |
| `BAREMETAL_TRACE_PASSES_EVERY` | unset | With TRACE_PASSES: opens a window every this many seconds. | - | - |
| `BAREMETAL_TRACE_PASSES_KEY` | off | With TRACE_PASSES: opens a window when F9 was pressed. | - | - |
| `BAREMETAL_TRACE_PASSES_WHEN` | unset | With TRACE_PASSES: opens a window when this file exists. | - | - |
| `BAREMETAL_TRACE_PIPELINE_SKIPS` | unset | <first present>,<count>: logs the pipelines skipped in that window. | - | - |
| `BAREMETAL_TRACE_PIPES` | off | Logs the pipeline state of each pipeline made. | - | - |
| `BAREMETAL_TRACE_POOL` | unset | <rva>,<slots>[,<seconds>]: counts the live slots of a pool. | - | - |
| `BAREMETAL_TRACE_POOL_FIELDS` | unset | <d or p><hex rva>[,<seconds>]: logs a structure's first fields. | - | - |
| `BAREMETAL_TRACE_PRESENT` | unset | <every>: logs the title resources PresentX has shown. | - | - |
| `BAREMETAL_TRACE_RECORDS` | unset | <hash>,... or 1: group counts of indirect compute dispatches as the GPU has them. | - | - |
| `BAREMETAL_TRACE_RECORD_WRITERS` | off | Logs the writers of one compute program's records since the last present. | - | - |
| `BAREMETAL_TRACE_RECTS` | off | Logs the first 16 indexed rectangle-list draws the host drops. | - | - |
| `BAREMETAL_TRACE_RESIDENCY` | off | Logs residency requests that timed out (#79). | #79 | - |
| `BAREMETAL_TRACE_RESUME` | off | Logs the register state when a thread resumes. | - | - |
| `BAREMETAL_TRACE_ROOT_MEMORY` | unset | Logs the root memory of the first 400 draws. | - | - |
| `BAREMETAL_TRACE_ROOT_SIGNATURES` | off | Logs each distinct root signature once. | - | - |
| `BAREMETAL_TRACE_ROOT_SPAN` | unset | Logs how far from an address the title's range stays linear. | - | - |
| `BAREMETAL_TRACE_SHADER_CACHE` | off | Logs shader cache hits and misses. | - | - |
| `BAREMETAL_TRACE_SILENT` | off | Logs what the native host hands the GPU in place of what the title asked. | - | - |
| `BAREMETAL_TRACE_SPIN` | unset | Watches the code ranges of the title's per-build spin list. | - | - |
| `BAREMETAL_TRACE_STALE` | unset | Logs how many heap entries show a texture, and which are stale. | - | - |
| `BAREMETAL_TRACE_STREAM` | off | Logs each distinct sequence of pipeline subobject types. | - | - |
| `BAREMETAL_TRACE_TARGETS` | off | Logs per frame what drew into or cleared which title texture. | - | - |
| `BAREMETAL_TRACE_TEXTURE_SYNC` | off | Counts the textures that could not be read at once. | - | - |
| `BAREMETAL_TRACE_TITLE_LOCK` | off | Once a second, logs how long the title lock was waited for. | - | - |
| `BAREMETAL_TRACE_TWIN` | off | Logs each copy to a depth twin and the kind of command it is for. | - | - |
| `BAREMETAL_TRACE_UNMAPPED_LEVELS` | off | Every 64 submissions, logs the bytes of texture levels whose memory is not mapped. | - | - |
| `BAREMETAL_TRACE_WARM_FAILS` | off | Logs each compute pipeline that failed before the title started. | - | - |
| `BAREMETAL_TRACE_WATCH` | off | Logs texture watch events. | - | - |
| `BAREMETAL_TRACE_WRITES` | off | Logs title writes to GPU memory and each queue submission. | - | - |
| `BAREMETAL_TRACE_XMEM_PROTECT` | off | Keeps the released memory, with the whole protection the title gave (#23). | #23 | - |
| `BAREMETAL_TRAP_LOG` | unset | File where the trap log goes. | - | - |
| `BAREMETAL_WATCH_HANDLE` | unset | Logs every wait and release on this handle. | - | - |
| `BAREMETAL_WATCH_MEM` | unset | <hex address>: every second, the qwords of the 4 KiB around the address. | - | - |
| `BAREMETAL_WATCH_POOL` | unset | Logs the kept writes of a pool's generation word. | - | - |

## Dump

| Name | Default | Description | Owner | Expires |
|---|---|---|---|---|
| `BAREMETAL_AUDIO_CAPTURE` | off | Records what the title plays to this .wav file. | - | - |
| `BAREMETAL_CAPTURE_WORLD` | unset | Counts capture frames from the first frame of the world instead of the first present. | - | - |
| `BAREMETAL_DUMP_ALL_SHADERS` | off | Writes every translated shader to the DUMP_REFUSED folder, not only the refused ones. | - | - |
| `BAREMETAL_DUMP_BCPACK` | unset | Writes the first 400 BCPack chunks to this folder. | - | - |
| `BAREMETAL_DUMP_DESC` | off | Logs the first descriptions of each slot with the bytes behind them. | - | - |
| `BAREMETAL_DUMP_DESC_DIR` | unset | Folder for the description byte dumps. | - | - |
| `BAREMETAL_DUMP_DSP` | unset | Folder for each DSP stream's own dump. | - | - |
| `BAREMETAL_DUMP_DXIL` | unset | Folder where the DXIL containers are kept, to run Apple's converter on them. | - | - |
| `BAREMETAL_DUMP_MEM` | unset | <hex address>,<count>: dumps that title memory at the first breakpoint. | - | - |
| `BAREMETAL_DUMP_MESH_PAIRS` | unset | Folder for the mesh shader pairs, for a tool that hands them to Metal directly. | - | - |
| `BAREMETAL_DUMP_REFUSED` | unset | Folder for the shaders the translator refused. | - | - |
| `BAREMETAL_DUMP_REGISTRY` | unset | Folder for the registry dump (#24). | #24 | - |
| `BAREMETAL_DUMP_REGS` | off | Logs the title's callee-saved registers at the call. | - | - |
| `BAREMETAL_DUMP_STACK` | off | Logs the title's stack words above the call. | - | - |
| `BAREMETAL_DUMP_STATE` | off | Logs the block of host pointers at the end of each stage slot. | - | - |
| `BAREMETAL_DUMP_TARGETS` | off | Writes one image of each render target (with DUMP_TITLE). | - | - |
| `BAREMETAL_DUMP_THREADS` | unset | After this many seconds, logs what every title thread is doing (0: once, at the first breakpoint). | - | - |
| `BAREMETAL_DUMP_TITLE` | unset | Writes the title's output at the first present after each of these times. | - | - |
| `BAREMETAL_FRAME_DUMP` | unset | <seconds>,<file.ppm>: saves the last presented frame after that time. | - | - |
| `BAREMETAL_IMPORTS` | unset | A --list-imports dry-run output: lists every import in it that we serve. | - | - |
| `BAREMETAL_LIST_DXIL` | off | Logs each translation with a hash of its DXIL. | - | - |
| `BAREMETAL_PEEK` | unset | rva,rva,...: prints those qwords of the title image. | - | - |
| `BAREMETAL_UCRT_IMPORTS` | unset | A --list-imports dry-run output: lists every UCRT import in it that we serve. | - | - |
| `BAREMETAL_WASAPI_WAV` | unset | Writes what reaches the audio device to this .wav file. | - | - |
| `BAREMETAL_XMA_DUMP` | unset | Folder for the XMA context words (<n>-<index>.ctx). | - | - |

## Kill switches

| Name | Default | Description | Owner | Expires |
|---|---|---|---|---|
| `BAREMETAL_BAKE_SOURCES` | on | Before draws that take textures from the heap by index, make, show and read those textures (#230). 0 turns it off. | #230 | - |
| `BAREMETAL_BUFFER_FAST` | on | Fast path for buffer mirrors. 0 turns it off. | - | - |
| `BAREMETAL_COMPUTE_BATCH_GATES` | on | Batches the gates between compute passes. 0 turns it off. | - | - |
| `BAREMETAL_CONCURRENT_COMPUTE` | on | Lets compute dispatches without a barrier between them overlap. 0 turns it off. | - | - |
| `BAREMETAL_CONSOLE_PIPELINES` | on | Builds console compute pipelines. 0 turns it off. | - | - |
| `BAREMETAL_COPY_FULL` | on | A GPU copy to or from a level a texture was made without gives the texture all its levels. 0 turns it off. | - | - |
| `BAREMETAL_COVERED_CLEAR` | on | Gives up covered copies by clearing the entries that show them. 0 uses upstream's wait. | - | - |
| `BAREMETAL_DENSE_ENTRIES` | on | Dense descriptor entry tables instead of an ordered map. 0 turns it off. | - | - |
| `BAREMETAL_DEPTH_TWINS` | on | Depth-format reads go to a twin colour texture. 0 keeps them on the depth texture. | - | - |
| `BAREMETAL_FOLLOW_CHANGED` | on | Following walks only the views over the ranges the pool table changed. 0 walks every view. | - | - |
| `BAREMETAL_FOLLOW_POOL_VIEWS` | on | Heap buffer views of a pool run follow the title's page changes under them. 0 turns it off. | - | - |
| `BAREMETAL_GFX_PAGE_TABLE` | on | Shaders read memory through the page table. 0 asks for the old refusal. | - | - |
| `BAREMETAL_LIST_BINDS_LOCAL` | on | Binds of a command list stay local to it. 0 turns it off. | - | - |
| `BAREMETAL_LIST_LOCAL` | on | Command lists are translated locally. 0 turns it off. | - | - |
| `BAREMETAL_LOOKUP_EXIT` | on | Places the object lookup's exit (#9). 0 turns it off. | #9 | - |
| `BAREMETAL_MESH_FIT` | on | Fits mesh programs to the host's limits. 0 leaves them as linked, to be refused. | - | - |
| `BAREMETAL_MESH_OVER_LIMIT` | on | A mesh shader over the host's limit is refused. 1 lets it through. | - | - |
| `BAREMETAL_MIRROR_BATCH` | on | Mirrors descriptor copies in batches. 0 turns it off. | - | - |
| `BAREMETAL_MIRROR_CACHE` | on | Caches descriptor mirrors. 0 turns it off. | - | - |
| `BAREMETAL_MIRROR_DEFER` | on | Queues descriptor creations and copies off the title lock. 0 turns it off. | - | - |
| `BAREMETAL_MSC_UNALIGNED_TYPED` | on | Unaligned typed buffer access through the converter. 0 turns it off. | - | - |
| `BAREMETAL_NAMES_SKIP_PROTECTED` | on | Covered copies need no names where memory is protected (Title::covered_needs_names). 0 turns it off. | - | - |
| `BAREMETAL_NO_HANG_WATCHDOG` | on | Unset: the title's hang watchdog is patched out. 0 keeps it (a double negative, kept for the launcher). | - | - |
| `BAREMETAL_PAIRED_WAVES` | on | The paired retry of wave translation. 0 turns it off. | - | - |
| `BAREMETAL_PATCH_ROSETTA_LOOPS` | on | Load-time patching of spin loops under Rosetta. 0 turns it off. | - | - |
| `BAREMETAL_RECORD_LOADS` | on | Reads descriptor records with plain loads where the heap memory is known readable. 0 turns it off. | - | - |
| `BAREMETAL_RECT_STAGE_IN` | on | Draws rectangle lists with stage-in vertex attributes as strips. 0 refuses them as before. | - | - |
| `BAREMETAL_REMIRROR` | on | A texture made again is shown again by every entry that showed it (#230). 0 turns it off. | #230 | - |
| `BAREMETAL_SYNC_PROBES_OFFLOCK` | on | Synchronous probes read off the title lock. 0 gives the reference path. | - | - |
| `BAREMETAL_TABLE_CLEAN` | on | Tracks clean descriptor tables so they are not rewritten. 0 turns it off. | - | - |
| `BAREMETAL_TIMER_IDLE` | on | Idle check in the fence timer thread. 0 turns it off. | - | - |
| `BAREMETAL_TIMER_NONBLOCK` | on | A timer tick while another thread holds the title lock marks a refresh due instead of waiting. 0 turns it off. | - | - |

## Experiments and debugging overrides

| Name | Default | Description | Owner | Expires |
|---|---|---|---|---|
| `BAREMETAL_ATOMIC_LOCKS` | unset | Forces (1) or forbids (0) the atomic-lock translation of shader locks; unset follows the build default. | - | - |
| `BAREMETAL_BARRIER_OWNERSHIP` | off | Texture barriers from UNDEFINED or with DISCARD mark the texture GPU-owned, so stale title memory is not uploaded. | - | - |
| `BAREMETAL_BIAS_AS_GRADIENTS` | unset | Forces (1) or forbids (0) translating sample bias as explicit gradients; unset follows the build default. | - | - |
| `BAREMETAL_BVH_BUILDER` | off | Run the acceleration-structure builder compute pipelines instead of reporting no hit. | - | - |
| `BAREMETAL_COLD_HEAP_EVICT` | off | Lets the texture budget evict textures of heaps that are not in use. | - | - |
| `BAREMETAL_COMPUTE_BUFFER_BARRIERS` | off | Adds buffer barriers between concurrent compute dispatches. | - | - |
| `BAREMETAL_CONSOLE_COMPUTE` | off | Answers the device method that creates a compute pipeline from console state; implied by CONSOLE_PIPELINES. | - | - |
| `BAREMETAL_COUNT_GREEN` | off | Debugging: counts pixel probes of frames the GPU has not finished. | - | - |
| `BAREMETAL_CRASH_BREAKPOINTS` | off | Logs the breakpoints hit when the title crashes. | - | - |
| `BAREMETAL_DEBUG_DEPTH_ALWAYS` | unset | Debugging: pipelines with a stage of these hashes always pass the depth test. | - | - |
| `BAREMETAL_DEBUG_ELSEWHERE` | unset | Debugging override read by the shader emitter (set by the emit tests). | - | - |
| `BAREMETAL_DEBUG_FILL_INPUT` | off | Debugging: <shader hash>:<root slot>.<entry>:<byte> fills that input with the byte on each draw. | - | - |
| `BAREMETAL_DEBUG_MESH_DEPTH_ONLY` | off | Debugging: mesh pipelines with a pixel stage draw depth only. | - | - |
| `BAREMETAL_DEBUG_MISSING` | off | Debugging: logs the instruction whenever a value the translator needs is missing. | - | - |
| `BAREMETAL_DEBUG_NO_DEPTH` | off | Debugging: no depth test at all. | - | - |
| `BAREMETAL_DEBUG_NO_DEPTH_ATTACH` | off | Debugging: no depth attachment at all. | - | - |
| `BAREMETAL_DEBUG_ONLY_INDEXED` | off | Debugging: only indexed draws (the content), not the boot passes. | - | - |
| `BAREMETAL_DEBUG_PS` | unset | Debugging: white or alpha makes every pixel program write a constant colour. | - | - |
| `BAREMETAL_DEBUG_PS_RED` | off | Debugging: every pixel program writes constant red. | - | - |
| `BAREMETAL_DEBUG_VS_PARAM` | unset | Debugging: <n,...> writes 1.0 to every channel of those vertex parameters. | - | - |
| `BAREMETAL_DEBUG_VS_POS` | off | Debugging: the vertex position comes from the last raw vertex fetch, as floats. | - | - |
| `BAREMETAL_DEBUG_VS_TRI` | off | Debugging: a triangle covering the target, from the vertex id. | - | - |
| `BAREMETAL_EXPORT_INTERLEAVED` | off | Debugging: the old interleaved export layout, with a cache folder of its own. | - | - |
| `BAREMETAL_FAULT_STACK` | off | At each first-chance fault, one more line with the stack and the released memory around the address. | - | - |
| `BAREMETAL_FENCE_ON_BARRIER` | off | Fences only at title barriers, so passes with none between them can overlap. | - | - |
| `BAREMETAL_GUESS_BLEND_ONLY` | off | Debugging: guess only the blend state, the rest as the title gave it. | - | - |
| `BAREMETAL_GUESS_DSP` | off | Debugging: guess the DSP result the title heard. | - | - |
| `BAREMETAL_GUESS_GRAPHICS` | off | Builds a pipeline from guessed state when the title gives no description (the launcher sets it). | - | - |
| `BAREMETAL_HOLD_BYTE` | unset | <hex address>:<hex byte>: keeps that byte of title memory at the value. | - | - |
| `BAREMETAL_HOLD_LIMIT` | built-in | Held waits are broken after this many (built-in limit). | - | - |
| `BAREMETAL_MAGENTA` | off | Debugging: render targets start magenta, so unwritten pixels show. | - | - |
| `BAREMETAL_NARROW_WAVES` | unset | Forces (1) or forbids (0) narrow waves; unset follows the build default. | - | - |
| `BAREMETAL_NO_COMM_WAVES` | off | Turns off the communicating-waves schedule. | - | - |
| `BAREMETAL_NO_CONSOLE_FLOW` | off | Runs programs without the console flow in halves. | - | - |
| `BAREMETAL_NO_CPU_WARN` | off | Silences the warning about a CPU the title may not run on. | - | - |
| `BAREMETAL_NO_IF_CONVERT` | off | Turns off if-conversion in the shader translator. | - | - |
| `BAREMETAL_NO_LOCKSTEP` | off | Turns off the lockstep fast path, for comparisons. | - | - |
| `BAREMETAL_NO_ORDERED_ATOMICS` | off | Turns off the ordered-atomics render pass split. | - | - |
| `BAREMETAL_NO_PIPELINE_ARCHIVE` | off | Does not open or fill the binary pipeline archive. | - | - |
| `BAREMETAL_NO_SHADER_CACHE` | off | Does not read or write the shader cache. | - | - |
| `BAREMETAL_NO_SHADER_PREWARM` | off | Does not translate shaders ahead of the title. | - | - |
| `BAREMETAL_NO_SYNC_LOOPS` | off | Turns off the synchronised-loop translation. | - | - |
| `BAREMETAL_PLACED_AGAIN` | off | A placed resource made again is shown again; no run has shown a changed picture. | - | - |
| `BAREMETAL_PLACED_SHARE` | off | A placed view over the memory of a GPU-written texture shows that texture (#230). | #230 | - |
| `BAREMETAL_PROBE_PER_FRAME` | off | The texture probes share one budget per presented frame instead of per submission. | - | - |
| `BAREMETAL_SCAN_TARGETS` | off | The texture scanner reads render targets too (heavy; off by default). | - | - |
| `BAREMETAL_SKIP_DRAWS` | unset | Debugging: <stage hash>,...: draws with a pipeline using one of these shaders are dropped. | - | - |
| `BAREMETAL_SKIP_DRAWS_ALTERNATE` | off | With SKIP_DRAWS: drop only in alternate frames. | - | - |
| `BAREMETAL_SKIP_PIPELINES` | unset | Debugging: pipelines with a stage of these hashes are not made. | - | - |
| `BAREMETAL_SKIP_TITLE_INT3` | unset | Skips these title breakpoints (hex offsets), for example 1dac734 (#24). | #24 | - |
| `BAREMETAL_STALE_JOINS` | off | Translates the stale-join forms that are refused by default. | - | - |
| `BAREMETAL_STEP_OVER` | unset | Where the stepper steps over: pool looks for the pool by two numbers. | - | - |
| `BAREMETAL_TEXTURE_BACK` | off | Backs textures with CPU memory: 1, water or all (#22). | #22 | - |
| `BAREMETAL_TEXTURE_DROP_TOP_MIP` | unset | Makes textures without their top mip level. | - | - |
| `BAREMETAL_TRAP_TLS` | off | Also logs the thread's TLS array when the runtime traps. | - | - |
| `BAREMETAL_TRAP_WRITES` | unset | <hex page>,<hex address>,...: the page is kept read-only and writes to the address are logged. | - | - |

## Internal

| Name | Default | Description | Owner | Expires |
|---|---|---|---|---|
| `BAREMETAL_AUDIO_CAPTURE_OF` | unset | Names the process the audio recorder follows (set for the recorder's child process). | - | - |
| `BAREMETAL_BCPACK_CASES` | unset | Test input: the BCPack cases file used by the decoder checks. | - | - |
| `BAREMETAL_BCPACK_TABLES` | unset | Test input: the BCPack tables file used by the decoder checks. | - | - |
| `BAREMETAL_CASE_TEST` | unset | Test variable: the C runtime's getenv case handling. | - | - |
| `BAREMETAL_CLOCK_SLOW` | unset | Guest time runs at this fraction of real speed (0.25 is a quarter). | - | - |
| `BAREMETAL_CLOCK_SLOW_AFTER` | unset | Keeps real speed for this many seconds before CLOCK_SLOW applies. | - | - |
| `BAREMETAL_CODE` | unset | Tool input of the guess example: the shader code file. | - | - |
| `BAREMETAL_CONTAINER` | off | Tool input of the guess and disasm examples: takes the code from this container file. | - | - |
| `BAREMETAL_DIFF_ONLY` | unset | Test filter: runs only the shader diff cases whose name contains this text. | - | - |
| `BAREMETAL_DXIL` | unset | Validates the emitted DXIL with dxil.dll's validator (tests). | - | - |
| `BAREMETAL_EMIT_DUMP` | unset | Test output folder for the emitted shaders of the diff tests. | - | - |
| `BAREMETAL_EXIT_CHILD` | off | Test variable: marks the child process of the thread-exit test. | - | - |
| `BAREMETAL_FORMS` | unset | Test filter: forms of the recompiler diff test picked by mnemonic substring, comma separated. | - | - |
| `BAREMETAL_FORMS_BATCH` | unset | Test setting: snippets per build in the recompiler diff test (400 when unset). | - | - |
| `BAREMETAL_FORMS_LIST` | unset | Test filter: file of form names the recompiler diff test is restricted to. | - | - |
| `BAREMETAL_GIT_COMMIT` | unset | Set by the build: the commit shown in the version line. | - | - |
| `BAREMETAL_HLE_PROBE` | unset | Test input: path of the prebuilt probe DLL for the loader test. | - | - |
| `BAREMETAL_HOST_LOCK_CHILD` | unset | Test variable: marks the child process of the host-lock test. | - | - |
| `BAREMETAL_META` | unset | Tool input of the guess example: the metadata file. | - | - |
| `BAREMETAL_PIECE` | unset | Tool input of the disasm example: a dumped code piece. | - | - |
| `BAREMETAL_PS` | unset | Tool input of the pair example: the pixel container. | - | - |
| `BAREMETAL_REAL_VCRT` | unset | Test input: path of a real vcruntime140.dll for the C++ exception test. | - | - |
| `BAREMETAL_RECT` | off | Tool input of the guess example: translate as a rectangle list. | - | - |
| `BAREMETAL_REF_PS` | unset | Test input: reference pixel shader file for the semantics tests. | - | - |
| `BAREMETAL_REF_VS` | unset | Test input: reference vertex shader file for the semantics tests. | - | - |
| `BAREMETAL_RELAUNCHED_FROM` | unset | Set by the host: the process a relaunch replaces. | - | - |
| `BAREMETAL_REQUIRE_GPU` | off | A GPU test that cannot run on this machine fails instead of being skipped (nightly and verify.sh full). | #552 | - |
| `BAREMETAL_SAVE_CHILD` | unset | Test variable: the save folder of the save test's child process. | - | - |
| `BAREMETAL_SAVE_OP` | unset | Test variable: the operation the save test's child process runs. | - | - |
| `BAREMETAL_SAVE_STOP` | unset | Test variable: where the save test's child process stops. | - | - |
| `BAREMETAL_SEMANTICS_REPORT` | unset | Test output: file for the shader semantics report. | - | - |
| `BAREMETAL_SHADER` | unset | Tool input: a shader file (a sweep corpus file). | - | - |
| `BAREMETAL_SHADER_SOURCE_HASH` | unset | Set by the build: a hash of what the translator is built from. | - | - |
| `BAREMETAL_SKIP_CPU_CHECK` | unset | Test variable: skips the CPU feature check of the launcher. | - | - |
| `BAREMETAL_STAGE` | unset | Tool input of the guess example: vs or ps. | - | - |
| `BAREMETAL_TEST_CLOCK_RATE` | unset | Test variable: the clock rate of the clock test's child process. | - | - |
| `BAREMETAL_TEST_CRASH_LOG` | unset | Test variable: crash log path of the crash-log test. | - | - |
| `BAREMETAL_TEST_ENV_5E2B` | unset | Test variable: the environment API test's variable. | - | - |
| `BAREMETAL_TEST_ENV_ON_SWITCH` | unset | Test variable: the core switch test's variable. | - | - |
| `BAREMETAL_TEST_TITLES` | unset | Comma-separated titles for the tests that need one. | - | - |
| `BAREMETAL_TITLE_MESH_PAIRS` | unset | Test input: file of mesh and pixel hash pairs to check, one pair a line. | - | - |
| `BAREMETAL_UCRT_MISSING` | unset | Test variable: a name that must stay unset in the C runtime test. | - | - |
| `BAREMETAL_UCRT_T` | unset | Test variable: the C runtime environment test's variable. | - | - |
| `BAREMETAL_VS` | unset | Tool input of the pair example: the vertex container. | - | - |
| `BAREMETAL_WARP` | off | Selects the WARP software adapter in the shader tests. | - | - |
| `BAREMETAL_WAVE32` | off | Tool input of the disasm example: wave32 code. | - | - |
| `BAREMETAL_WRITE_DXIL` | unset | Test output: regenerates a DXIL fixture at this path. | - | - |

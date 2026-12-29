//! The table of every `BAREMETAL_*` switch (see the parent module for the columns).
//!
//! Keep it sorted by scope, then by name. After an edit, run `cargo xtask switches` to
//! regenerate `docs/switches.md`.

super::switches! {
    // Host
    CACHE_DIR: String = "config, else user cache", Host, Stable, Value,
        "Root folder for derived data (shader caches, images); must be outside the repository";
    CONFIG: String = "baremetal.toml", Host, Stable, Value,
        "Path of the config file to read instead of ./baremetal.toml; it must exist";
    DATA_DIR: String = "config, else user cache", Host, Stable, Value,
        "Folder for what titles save and must keep (persistent storage); must be outside the repository";
    FRESH_PAGES: Bool = "off", Host, Experimental, OnlyOne,
        "Guest stacks and the title's audio heap in pages of their own: only what is written costs memory (#8, until 2027-01-26)";
    GAME_DIR: String = "unset", Host, Stable, Value,
        "Folder of the user's dump of the title";
    LOG: String = "default level", Host, Stable, Value,
        "Tracing filter (EnvFilter syntax, e.g. baremetal_loader=trace,info); falls back to RUST_LOG";
    MALLOC_FLUSH_S: Int = "unset", Host, Experimental, Value,
        "Every so many seconds macOS takes back the memory of freed blocks, which malloc keeps (#8, until 2027-01-26)";
    PRETEND_MEMORY_GB: Int = "unset", Host, Diagnostic, Value,
        "Decides as if the Mac had this much memory: console, residency, budgets; counts what goes over its limits (#8)";
    TEST_TITLES: List = "config, else none", Host, Stable, Value,
        "Other title folders scanned beside the game folder when a command gets no paths (OS path-list separator)";
    TITLE_QOS: Enum = "off", Host, Experimental, Value,
        "Interactive QoS for frame, submit or all (= 1) threads; fixed: submit and encode at priority 45 (#50, until 2027-01-08)";
    TRACE_WAITS: String = "unset", Host, Diagnostic, Value,
        "File for every wait, wake-up and timed step of each thread, in 16 of every 64 frames (expires 2027-01-25)", requires TRACE_FRAME_TIME;

    // App
    ALLOW_SERIES_X_LOW_MEMORY: Bool = "off", App, Stable, OnlyOne,
        "Allows an explicit Series X request on Macs with less than 24 GB of physical memory when set to 1 (#8)";
    APP_ICON: String = "saved launcher icon", App, Stable, Value,
        "Scripts: ICNS file the staged app bundle uses; empty uses the default icon for that run";
    EMIT_DUMP: String = "unset", App, Deprecated, Value,
        "Directory for every emitted DXIL (with --list) and validator failure dumps from translate (Windows host only)";
    FRAME_DUMP: String = "unset", App, Diagnostic, Value,
        "<seconds>,<file.ppm>: after that many seconds, logs frame and shader counts and saves the last frame as PPM";
    LIFT_DIR: String = "unset", App, Experimental, Value,
        "Folder of the recompiled title units (<name>/lib<name>.dylib, rt/librt.dylib) for the arm64 host";
    LIFT_JOBS: Int = "all cores", App, Stable, Value,
        "Lift input: most worker threads baremetal-recomp uses; lift-all.sh sets it from its jobs argument";
    LIFT_NEON_HELPERS: Bool = "on", App, KillSwitch, UnlessZero,
        "Lift input: bit-exact NEON fast paths for hot vector helpers; 0 uses scalar (#894, #912, expires 7 days after merge)";
    LIST_DXIL: Bool = "off", App, Diagnostic, Set,
        "Tool input: translate --list also prints a hash of each translation's DXIL, to compare two builds";
    MESH_PAIRS_OUT: String = "unset", App, Diagnostic, Value,
        "Tool input: directory where translate --mesh-pairs also writes the DXIL of every pass and the pixel program";
    NATIVE_NO_APPNAP: Bool = "off", App, Experimental, Number,
        "Holds a latency-critical activity for the windowed process, including while macOS would apply App Nap (#627)";
    NO_HANG_WATCHDOG: Bool = "on", App, KillSwitch, UnlessZero,
        "Patches out the title's hang watchdog in the known build; 0 keeps the watchdog";
    PREWARM_FIRST: Bool = "on", App, KillSwitch, UnlessZero,
        "Translates last runs' shaders and builds their compute pipelines before the title starts; 0 skips it";
    PROTECT_GAME_DIR: String = "unset", App, Stable, Value,
        "Folder of the game that neither run-native.sh's steps nor the program may write to; no start if it cannot be locked";
    SETTINGS_BINARY: String = "unset", App, Stable, Value,
        "Set by run-native.sh: the binary the in-game Settings window applies a new name or icon to";
    SETTINGS_HUD_PATH: String = "unset", App, Stable, Value,
        "Set by run-native.sh: file holding the saved statistics overlay setting; unset uses StatsHUD beside the icon";
    SETTINGS_ICON_PATH: String = "unset", App, Stable, Value,
        "Set by run-native.sh: the saved app icon (ICNS) the game window and its Settings window use";
    SETTINGS_RESTART_PATH: String = "unset", App, Stable, Value,
        "Set by run-native.sh: file the Settings window writes to ask run-native.sh to start the game again";
    SETTINGS_SCRIPT: String = "unset", App, Stable, Value,
        "Set by run-native.sh: launcher-settings.sh, which the in-game Settings window runs to apply changes";
    SETTINGS_WINDOW_FRAME_PATH: String = "unset", App, Stable, Value,
        "Set by run-native.sh: file holding the saved remember-window-frame setting";
    SETTINGS_WINDOW_MODE: Enum = "windowed", App, Stable, Value,
        "Set by run-native.sh: fullscreen opens the game window in full screen; anything else is windowed";
    START_POOL_GUARD: Bool = "on", App, KillSwitch, UnlessZero,
        "The loading overlay drawn before the title's pools are set up asks nothing of them; 0: such a start ends in a trap";
    STATS_HUD: Bool = "off", App, Stable, Number,
        "Shows the statistics overlay (FPS, CPU, RAM) at the top left of the macOS game window";
    TRAP_TLS: Bool = "off", App, Diagnostic, Set,
        "Lifted runtime: on a trap (rt_trap), also logs the thread's TLS array, its first two slots and first epoch";
    UPSCALE_TO_OUTPUT: Bool = "off", App, Experimental, OnlyOne,
        "1: with Series X the title's own upscaler goes straight to OUTPUT, as on Series S; scene needs it (expires 2027-01-26)";

    // Loader
    CROWD_DENSITY: Float = "1", Loader, Stable, Value,
        "People in the title's world, 0 to 1.5 of its own number (0.5 or 50%); out of range warns, ignored";
    DRAW_DISTANCE: Float = "1", Loader, Stable, Value,
        "How far the title draws its world, 0.2 to 1.5 of its own distance (0.7 or 70%); out of range warns, ignored";
    FAULT_STACK: Bool = "off", Loader, Diagnostic, SetNotZero,
        "Logs a fault stack line of unwound return addresses after each first-chance exception's fault line";
    INTERFACE_PLANE: Bool = "off", Loader, Experimental, OnlyOne,
        "Lift input and run: the interface in a plane of its own for 2160 lines; run-native.sh sets it on Series X below 4K";
    MAX_FRAME_DELTA: Float = "unset", Loader, Experimental, Value,
        "Lift input: title's frame step clamp 0.1, 0.125, 0.1333, 0.2 or 0.25 s (1/15 unset) (#153; expires 2026-12-20)";
    OUTPUT: Enum = "unset", Loader, Stable, Value,
        "Title output size: 1280x720, 1664x936, 1920x1080, 2560x1440, 3840x2160 or 3456x2160; other values warn";
    PEEK: List = "unset", Loader, Diagnostic, Value,
        "Comma list of hex RVAs: at a first-chance exception, logs those qwords of the faulting image and a call chain";
    RENDER_SCALE: Float = "unset", Loader, Stable, Value,
        "Render scale 0.5 to 1.0 for the title's own upscaler (2/3 without it); out of range warns, ignored";
    STREAM_POOL_MB: Int = "unset", Loader, Experimental, Value,
        "MB for the title's streaming pool, below its own 3977 (Series S) or 6236 (X); 2000-3000: may grow (expires 2027-01-26)";
    SUN_SHADOW_CHECKER: Bool = "off", Loader, Experimental, OnlyOne,
        "1: the sun's shadow for one pixel of each pair, the other from it where flat, by the title's byte (expires 2027-01-26)";
    TITLE_ASYNC: Bool = "on", Loader, Experimental, UnlessZero,
        "0: the title's async compute goes to its graphics queue once it runs, by the byte it asks (expires 2027-01-25)";
    TRACE_IMPORTS: Bool = "off", Loader, Diagnostic, SetNotZero,
        "Logs every call of every import bound to a host function, with its DLL and name";
    TRAFFIC_DENSITY: Float = "1", Loader, Stable, Value,
        "Vehicles driving and parked, 0 to 1.5 of the title's own number (0.5 or 50%); out of range warns, ignored";
    UPSCALER: Enum = "unset", Loader, Stable, Value,
        "Upscaler the title picks: 6 its own, 7 FidelityFX, 9 7 upscaled by MetalFX, 9-check MetalFX compared (#745)";

    // Hle
    DSTORAGE_LOG: Bool = "off", Hle, Diagnostic, Set,
        "Logs DirectStorage staging bytes and per-lane queue counts every 3 s";
    DSTORAGE_REUSE_FILE_INPUT: Bool = "off", Hle, Experimental, OnlyOne,
        "Reuse up to 64 KiB of compressed file input per DirectStorage worker (#627; expires 2026-12-15)";
    DUMP_BCPACK: String = "unset", Hle, Diagnostic, Value,
        "Directory: writes the first 400 BC1/3/4/5 BCPack chunks, packed and as decoded";
    DUMP_DSP: String = "unset", Hle, Diagnostic, Value,
        "Directory: dumps each convolution DSP stream's impulse response and leading audio blocks as f32 files";
    GUESS_DSP: Bool = "off", Hle, Experimental, Set,
        "A synthetic reverb tail for convolution streams whose own impulse response cannot be read; off: silence";
    HANDLES_RWLOCK: Bool = "on", Hle, KillSwitch, UnlessZero,
        "Handle lookups take a shared lock so the title's threads read in parallel; 0 uses the exclusive lock (#824)";
    INPUT_LATCH: Bool = "off", Hle, Experimental, Value,
        "Holds pad presses and releases between two readings into the next; empty, 0 or off (trimmed) is off";
    BUTTON_HINTS: Enum = "xbox", Hle, Experimental, Value,
        "#1243: prompts as auto (device used), keyboard, playstation or nintendo; xbox: the title's own (expires 2027-03-01)";
    CONTROLS_FILE: String = "unset", Hle, Experimental, Value,
        "#1245: a controls file's path: keys and mouse buttons bound as it says (layout classic or pc); unset: the fixed keys";
    KEYS: List = "unset", Hle, Stable, Value,
        "Scripted input: <seconds>:<key>[:<held>],... holds each key that long (0.2 s) at that time after input starts";
    KEYS_FILE: String = "unset", Hle, Stable, Value,
        "File path: each <key>[:<held>[:<share>]] line appended in a run holds the key that long (0.2 s), share of the way";
    MOUSE: String = "unset", Hle, Experimental, Value,
        "#611, ends 14 days after merge: 1 gives the title a mouse; only also drops the stand-in pad; empty or 0 is off";
    MOUSE_LOOK: Bool = "on", Hle, Stable, Number,
        "#611: captured mouse drives the stand-in pad while the physical controller is idle";
    MOUSE_LOOK_SENSITIVITY: Float = "0.025", Hle, Stable, Value,
        "#611: positive stick deflection per mouse delta unit", requires MOUSE_LOOK;
    MUTE: Bool = "off", Hle, Stable, Number,
        "Plays no sound: the title's audio is mixed at the device clock and dropped, as with no audio device";
    READ_CACHE: String = "unset", Hle, Experimental, Value,
        "<dir>:<prefix>: keeps 64 KiB DirectStorage read blocks of files under <prefix> in <dir> across runs";
    REPORT_HDR: Bool = "off", Hle, Experimental, OnlyOne,
        "Reports HDR to the title and presents 10-bit output as PQ/BT.2020";
    SOUND_THREADS: Enum = "0", Hle, Experimental, Value,
        "Real-time sound clock, title's sound threads at priority 46 (1) or 44, below submit and encode (2) (expires 2027-01-10)";
    STICK_DEADZONE: Float = "unset", Hle, Experimental, Value,
        "Stick dead zone share from 0 to below 0.9; empty, 0 or off disables it; other values warn";
    STREAM_POOL_GO_ON: Bool = "off", Hle, Experimental, OnlyOne,
        "A title about to stop itself, as nothing makes room in a full STREAM_POOL_MB pool, waits on and gets more", requires STREAM_POOL_MB;
    STREAM_POOL_STARVED: Bool = "on", Hle, KillSwitch, UnlessZero,
        "A title stuck without a world in a full STREAM_POOL_MB pool gets up to 256 MB beyond its limit; 0: never", requires STREAM_POOL_MB;
    STREAM_SQUEEZE_FLOOR_MB: Int = "unset", Hle, Experimental, Value,
        "MB of texture levels the title keeps when a full pool makes it drop them; 0: only counted (expires 2027-01-26)", requires STREAM_POOL_MB;
    STREAM_SQUEEZE_STEP_MB: Int = "unset", Hle, Experimental, Value,
        "MB of texture levels a full pool takes in a second, down to that floor; else all at once (expires 2027-01-27)", requires STREAM_SQUEEZE_FLOOR_MB;
    TRACE_DSP: Bool = "off", Hle, Diagnostic, Set,
        "Logs the first 8 floats of each convolution DSP stream's own impulse response at activation";
    TRACE_DSTORAGE_FILES: Bool = "off", Hle, Diagnostic, Set,
        "Logs per source file the DirectStorage request count and bytes, at the first and each power of two";
    TRACE_FILES: Bool = "off", Hle, Diagnostic, Set,
        "Logs each CreateFile path and access mask, and each ReadFile, on the macOS file host";
    TRACE_HANDLES: Bool = "off", Hle, Diagnostic, Set,
        "Logs handle creation, semaphores and title thread exit, and turns on handle wait/release tracking";
    TRACE_OWNERS: Bool = "off", Hle, Diagnostic, Set,
        "Keeps the owners of physical-page views and logs when two owners come to share pages";
    TRACE_POOL_PAGES: Int = "unset", Hle, Diagnostic, Value,
        "Seconds between counts of what each title pool holds in memory, never wrote, and what its pieces are used for; else 60";
    TRACE_RESUME: Bool = "off", Hle, Diagnostic, Set,
        "Prints rip, return address and rsp each time an exception resumes at an unwound context";
    WASAPI_WAV: String = "unset", Hle, Diagnostic, Value,
        "Path of a float WAV file that records all audio the title sends to the audio device";
    WATCH_HANDLE: Int = "unset", Hle, Diagnostic, Value,
        "Hex handle (0x optional) whose waits and releases are logged with the caller chain; 0 or junk is none", requires TRACE_HANDLES;
    XMA_DUMP: String = "unset", Hle, Diagnostic, Value,
        "Directory where the context words and input buffer of the first 32 enabled XMA voices are saved";

    // Gpu
    AMBIENT: Enum = "1, 0 with BVH_BUILDER", Gpu, Stable, Value,
        "Stand-in indirect light while the ray-tracing builder is off: 1, estimate (radiance cache), 0 off (#54)";
    AMBIENT_AIR: Float = "1.5", Gpu, Stable, Value,
        "Estimate mode: cap on atmospheric scattering, as a multiple of ambient light; 0 skips the scattering pass (#54)", requires AMBIENT;
    AMBIENT_AIR_PASS: String = "unset", Gpu, Stable, Value,
        "Estimate mode: <hash>:<sgpr>.<entry> of the pass that writes the scattering volume; unset matches by name (#54)", requires AMBIENT;
    AMBIENT_FAST: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "Ambient passes ride the lock-free list-local recording; 0 records them under the title lock (#824)";
    AMBIENT_FLOOR: Float = "0.1", Gpu, Stable, Value,
        "Estimate mode: least light, as a fraction of ambient light, when few bright surfaces are visible (#54)", requires AMBIENT;
    AMBIENT_KEEP: Bool = "off", Gpu, Stable, OnlyOne,
        "1 keeps the existing indirect light and puts the stand-in under it as a floor (constant mode) (#54)", requires AMBIENT;
    AMBIENT_KEEP_CAP: Float = "0", Gpu, Stable, Value,
        "Keep mode: luminance cap on the kept indirect light, as a multiple of ambient light; 0 leaves it uncapped (#54)", requires AMBIENT_KEEP;
    AMBIENT_LEVEL: Float = "0.6", Gpu, Stable, Value,
        "Intensity of the stand-in light when the sky is not followed; scales the floor in estimate mode (#54)", requires AMBIENT;
    AMBIENT_PASS: String = "per pipeline profile", Gpu, Stable, Value,
        "<hash>:<sgpr>.<entry> or <hash>:r<slot>.<entry> of the pass that writes indirect diffuse light (#54)", requires AMBIENT;
    AMBIENT_RADIANCE_PASS: String = "unset", Gpu, Stable, Value,
        "Estimate mode: <hash>:<sgpr>.<entry> of the pass that updates the radiance cache; unset matches by name (#54)", requires AMBIENT;
    AMBIENT_REFLECT: Float = "0.5", Gpu, Stable, Value,
        "Bound on the reflection history, as a multiple of ambient light; 0 turns both reflection bounds off (#54)", requires AMBIENT;
    AMBIENT_REFLECT_FLOOR: Float = "0.15", Gpu, Stable, Value,
        "Least reflection, as a multiple of ambient light, capped at BAREMETAL_AMBIENT_REFLECT (#54)", requires AMBIENT;
    AMBIENT_REFLECT_PASS: String = "per pipeline profile", Gpu, Stable, Value,
        "<hash>:<sgpr>.<entry> of the pass that last writes the reflection history; unset in estimate mode (#54)", requires AMBIENT;
    AMBIENT_SHADE: List = "1,0.6,0.1,0.45", Gpu, Stable, Value,
        "strength,radius,near,tan_half_fov of the depth shading in creases; strength 0 turns it off (#54)", requires AMBIENT;
    AMBIENT_SKY: List = "0.36,0.05,0.4", Gpu, Stable, Value,
        "gain,minimum,power of the light sampled from the sky reflection image; off uses the fixed level (#54)", requires AMBIENT;
    AMBIENT_SKY_PASS: String = "per pipeline profile", Gpu, Stable, Value,
        "16-digit pixel shader hash of the draw that writes the sky reflection image; unset in estimate mode (#54)", requires AMBIENT;
    ARG_PLAN: Enum = "0", Gpu, Experimental, Value,
        "1 writes shader arguments from a plan made once per pipeline; verify compares with today's walk (exp. 2027-01-07)";
    ARGS_MEMO: Bool = "on", Gpu, Experimental, UnlessZero,
        "A root view's buffer, GPU address and pool view pair are kept until the pool table changes, not looked up per command";
    ALPHA_LIGHT: Float = "unset", Gpu, Experimental, Value,
        "Scales the alpha-light volume with the ray-tracing builder off: 0 clears it, 1 leaves it alone (#627)";
    ATOMIC_LOCKS: Enum = "auto", Gpu, Experimental, Value,
        "0 or 1 forces 64-bit image atomics under lock words; unset or other: on when the GPU lacks them";
    BAKE_SOURCES: Bool = "on", Gpu, KillSwitch, Number,
        "Before draws that index heap textures from constants, makes, shows and reads those textures; 0 turns off";
    BAKE_RESCAN_AGE: String = "off", Gpu, Experimental, Value,
        "N (1-63): the bake scan skips held segments scanned in the last N submissions; verify: scans all, counts misses";
    BAKE_HELD_ONCE: String = "1", Gpu, Experimental, Value,
        "1: the bake scan reads a held segment once and reuses what it found for 64 submissions; verify: scans all, counts misses";
    BAKE_HELD_FIRST: Enum = "off", Gpu, Experimental, Value,
        "1: held lists keep their own submission's scan; verify scans both. Not for use yet, see note (#167, expires 2027-01-08)", requires BAKE_HELD_ONCE;
    BAKE_HELD_WIDE_HASH: Enum = "off", Gpu, Experimental, Value,
        "1 widens held record and buffer hashes. verify compares legacy hashes (#681, expires 14 days after merge)", requires BAKE_HELD_ONCE;
    BAKE_SCAN_FAST: Enum = "1", Gpu, Experimental, Value,
        "1 speeds up bindless bake scans and per-frame name checks. verify compares legacy (#1, expires 2026-12-17)";
    ENCODE_DEDUP: Bool = "on", Gpu, Experimental, UnlessZero,
        "Metal encoders skip root-argument bytes, vertex buffers, index-type words and resource uses an encoder already holds";
    ENTRY_CACHE: String = "1", Gpu, Experimental, Value,
        "1: a buffer view's pool lookup and entry words are kept per ticket and pool generation; verify: counts misses";
    ENSURE_FAST: Enum = "1", Gpu, Experimental, Value,
        "1 uses a dense per-heap ensure memo with hoisted borrows. verify compares legacy (#1, expires 2026-12-17)";
    ENSURE_MEMO: String = "1", Gpu, Experimental, Value,
        "1: the bake skips a heap entry its last pass left shown and unchanged, for 16 submissions; verify: counts misses";
    BARRIER_FENCE: Enum = "unset", Gpu, Experimental, Value,
        "Form of LDS+UAV group barriers: combined, lds or split; unset or empty keeps the translator's own";
    BARRIER_LEGACY_READ_ONLY: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "Elides legacy barriers between read-only resource states on the native Metal path (#627)";
    BARRIER_OWNERSHIP: Bool = "off", Gpu, Experimental, Number,
        "Enhanced texture barriers from UNDEFINED or with DISCARD mark the texture GPU-owned, so no stale upload";
    BIAS_AS_GRADIENTS: Enum = "auto", Gpu, Deprecated, Value,
        "0 or 1 forces biased compute samples as gradient samples; unset or other: on under Wine (Windows host only)";
    BLANK_FILMS_FIRST: Bool = "off", Gpu, Experimental, Number,
        "Blank-texture probes begin with the newest blank movie planes: no movie starts plain green (exp. 2027-01-27)";
    BLANK_SHARE: Enum = "off", Gpu, Experimental, Value,
        "1: textures whose title memory is still all zero share one; verify: reads those that would (expires 2027-01-26)";
    BUFFER_FAST: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "Fast buffer path in the host-lock pass and the Metal heap; 0 restores the old path";
    BVH_BRANCH: Enum = "0", Gpu, Experimental, Value,
        "Ray node tests, builder on: 1 runs only the test a lane needs, 2 also shares equal page-table lookups; same results",
        requires BVH_BUILDER;
    BVH_BUILDER: Bool = "off", Gpu, Experimental, Number,
        "Runs the title's ray-tracing structure builder, its atomics fenced (#920); off, ray tests use the empty scene fallback";
    BVH_SKIP: Enum = "0", Gpu, Experimental, Value,
        "1 leaves out the title's ray structure builds of every frame, 2 all of them; verify counts readers (exp. 2027-01-25)", requires RAY_QUERIES;
    CLOCK_SLOW: Float = "1.0", Gpu, Diagnostic, Value,
        "Guest clock rate, 0.25 is quarter speed; a value <= 0 keeps 1.0. A line Clock:<rate> in KEYS_FILE changes it live";
    CLOCK_SLOW_AFTER: Float = "0", Gpu, Diagnostic, Value,
        "Seconds of real guest time before CLOCK_SLOW scaling starts", requires CLOCK_SLOW;
    COLD_HEAP_EVICT: Bool = "off", Gpu, Deprecated, OnlyOne,
        "Ignored, with a warning: evicting textures that heap entries still name panicked the graphics driver (#1070)";
    CONSOLE_COMPUTE: Bool = "off", Gpu, Experimental, Number,
        "Answers the console compute pipeline method 0x218 even when CONSOLE_PIPELINES=0";
    CONSOLE_PIPELINES: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "Answers the console pipeline methods; 0 returns E_NOTIMPL so the title uses stream pipelines";
    COVER_AGAIN: Enum = "off", Gpu, Experimental, Value,
        "1: slots out of date amid a submission are read again in one go for all commands to come; verify (expires 2027-01-27)", requires SLOT_RUNS;
    COVER_HOLD: Enum = "off", Gpu, Experimental, Value,
        "1: a submission keeps the slots as they were read, whatever pages the title maps meanwhile; verify (expires 2027-01-10)", requires SLOT_RUNS;
    COVERED_CLEAR: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "Clears heap entries of a copy a newer placed view covers; 0 keeps them";
    COVERED_LEVELS: Bool = "off", Gpu, Experimental, Number,
        "A placed texture view covers only the memory of the levels that it and the texture's view before it show";
    COVERED_NAMED: Bool = "off", Gpu, Experimental, Number,
        "Makes a covered texture copy again before a submission whose tables name it";
    COVERED_UNDER_WAY: Enum = "off", Gpu, Experimental, Value,
        "1: a covered texture copy stays while work the GPU has not finished names it; verify: logs those given up under it";
    CREATIONS_FIRST: Bool = "off", Gpu, Experimental, Number,
        "Textures made while a submission takes the queued views come before them, so none stays unmade (exp. 2027-01-27)";
    DEBUG_DEPTH_ALWAYS: List = "unset", Gpu, Diagnostic, Value,
        "Comma list of shader hash suffixes, `+w` also writes depth: their pipelines draw with depth test ALWAYS";
    DEBUG_FILL_INPUT: String = "unset", Gpu, Diagnostic, Value,
        "`<hash>:<slot>.<entry>:<byte>`: fills that compute shader's input texture with the byte before each dispatch";
    DEBUG_NO_DEPTH: Bool = "off", Gpu, Diagnostic, Set,
        "Disables the depth test of pipelines with guessed state";
    DEBUG_NO_DEPTH_ATTACH: Bool = "off", Gpu, Diagnostic, Set,
        "Binds render targets without their depth attachment";
    DEBUG_ONLY_INDEXED: Bool = "off", Gpu, Diagnostic, Set,
        "Drops every non-indexed draw, so targets hold only the indexed (content) draws";
    DENSE_ENTRIES: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "0 restores the old sparse per-entry heap state, quick buffer mirrors and Metal ownership slab";
    DESCRIPTOR_BATCH_SYNC: Enum = "1", Gpu, Experimental, Value,
        "1 batches raw descriptor writes per submission. check compares ordered sync (#537, expires 2026-12-15)";
    DEPTH_TWIN_VIEWS: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "0: limits writable depth twins to mip 0 and identity shader mappings (#528, expires 7 days after merge)";
    DEPTH_TWINS: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "0 disables colour twins of depth planes for unordered views and later colour reads";
    DRAIN_DEFERRED_FAST: Enum = "1", Gpu, Experimental, Value,
        "1 batches deferred view_records lookups and skips superseded slot mirrors (#1, expires 2026-12-17)";
    DSV_SUBRESOURCES: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "0: draws use base depth and clears reject non-base views (#528, expires 7 days after merge)";
    DUMP_ALL_SHADERS: Bool = "off", Gpu, Diagnostic, Set,
        "Writes every translated shader container to the DUMP_REFUSED folder, not only refused ones", requires DUMP_REFUSED;
    DUMP_DESC: Bool = "off", Gpu, Diagnostic, Set,
        "Dumps the first shaderless pipeline descriptions and the bytes behind their pointers to stderr";
    DUMP_DESC_DIR: String = "unset", Gpu, Diagnostic, Value,
        "Folder: writes guessed pipelines' register images and dumped description blobs as .bin files";
    DUMP_PRESENTS: List = "unset", Gpu, Diagnostic, Value,
        "`<dir>[,real],<frame>[,...]`: writes each present as present_<frame>.ppm, and without real those generated between (#59)";
    DUMP_REFUSED: String = "unset", Gpu, Diagnostic, Value,
        "Folder: writes each shader container the native host cannot translate as <stage>_<hash>.bin";
    DUMP_SHOWN: String = "unset", Gpu, Diagnostic, Value,
        "Folder: while it holds a file `on`, saves and logs each picture PRESENT_INTERPOLATION shows, with depth and motion", requires PRESENT_INTERPOLATION;
    DUMP_STATE: Bool = "off", Gpu, Diagnostic, Set,
        "Also dumps the bytes behind the host pointers at the end of each stage slot", requires DUMP_DESC;
    DUMP_TARGETS: List = "unset", Gpu, Diagnostic, Value,
        "`<dir>,<seconds>[,<every>]`: writes drawn colour targets as images once (or every N s) after that time", requires TRACE_TARGETS;
    DUMP_TITLE: List = "unset", Gpu, Diagnostic, Value,
        "`<dir>,<seconds>,...`: at each time, writes the title memory behind drawn 8-bit colour targets as images", requires TRACE_TARGETS;
    ENTRIES_PAGE_LIVE: Enum = "1", Gpu, Experimental, Value,
        "1 skips empty pages in descriptor entry walks. verify compares ordered visits (#537, expires 2026-12-16)";
    FAST_HASH: Enum = "1", Gpu, Experimental, Value,
        "1 uses multiply hashing for hot GPU cache and residency lookup keys (#537, expires 2026-12-16)";
    FENCE_OFFLOCK: Bool = "off", Gpu, Experimental, OnlyOne,
        "Poll, wait and signal idle fences without the title lock (#1023, expires 2026-12-31)";
    FILMS_EACH_SUBMISSION: Bool = "off", Gpu, Experimental, Number,
        "Each submission looks at all movie planes before its work: no movie shows green or old bytes (exp. 2027-01-27)";
    FILMS_FAST_LOOK: Enum = "off", Gpu, Experimental, Value,
        "1 batches movie plane samples under one pool lock, verify checks against the original probes (exp. 2027-01-10)", requires FILMS_EACH_SUBMISSION;
    FIRST_DRIVE: Int = "unset", Gpu, Experimental, Value,
        "First start: all programs of the player's copy are made before the title, by <n> threads (1: what fits; exp. 2027-01-26)", requires COMPUTE_AHEAD;
    FOLLOW_CHANGED: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "0 re-tests every heap view over title memory, not only views over ranges the pool table changed";
    FOLLOW_POOL_VIEWS: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "0 stops following heap buffer views of a pool run when the title maps other pool pages under them";
    FOLLOW_TRIM: Bool = "off", Gpu, Experimental, OnlyOne,
        "1: the index over buffer views gives back the room its lists no longer need (expires 2027-01-26)";
    FRAME_PACE_TARGET: Int = "8", Gpu, Experimental, Value,
        "In-flight command buffers a present waits down to before the next frame, 0..=42 (#1023, expires 2026-12-24)";
    GD_DIRECT: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "0: read-only buffer views go through record_with_guest instead of the lock-free direct guest path (#148)";
    GFX_PAGE_TABLE: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "0 refuses described graphics pipelines whose shaders read title memory at computed addresses";
    GUEST_DESCRIPTORS: Enum = "1", Gpu, Stable, Value,
        "1: buffer views carry their console descriptor in the heap slot; 0: CPU mirror only; verify: compare both (#46, #173)";
    GUESS_BLEND_ONLY: Bool = "off", Gpu, Diagnostic, Set,
        "Guessed pipeline state takes only the blend from the register image; the rest stays guessed", requires GUESS_GRAPHICS;
    EXACT_FENCES: Enum = "0", Gpu, Experimental, Value,
        "1: a pass waits only for the passes whose memory it shares; verify: today's order, checked (exp. 2027-01-25)";
    EXACT_ORDER: Enum = "0", Gpu, Experimental, Value,
        "1: a compute wave waits only for the waves whose memory it shares; verify: today's order, checked (exp. 2027-01-25)";
    EXPOSURE_REALTIME: Bool = "off", Gpu, Experimental, OnlyOne,
        "Steps the auto-exposure shader by the recent present interval (#627)";
    GRAPHICS_BUDGET_MS: Int = "unset", Gpu, Experimental, Value,
        "Limits non-screen Metal graphics pipeline waits per frame after frame 300 (milliseconds, #627)";
    GROWN_RESIDENT: Enum = "off", Gpu, Experimental, Value,
        "1: textures made again are resident before entries show them, the old ones for running work; verify (exp. 2027-01-26)";
    GUESS_GRAPHICS: Bool = "off", Gpu, Experimental, Set,
        "Builds slot 0x1c8 pipelines from their shader pieces with guessed state instead of no shaders";
    HELD_ARRIVE: Enum = "off", Gpu, Experimental, Value,
        "1: textures a waiting list names are looked up once, as it goes, not at each submission; verify: both (exp. 2027-01-25)", requires BAKE_SOURCES;
    HIT_SKIP: Enum = "0", Gpu, Experimental, Value,
        "1: no shading of ray hits while rays are off; all: nor with them (wrong picture); verify counts (exp. 2027-01-25)";
    HOLD_LIMIT: Int = "unset", Gpu, Experimental, Value,
        "Seconds a held queue head waits before its wait is broken; unset, 0 or not a number: never";
    IMAGE_FORMATS: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "0: disables the additional integer, SNORM and signed BC image formats (#528, expires 7 days after merge)";
    KEEP_COVER: Bool = "off", Gpu, Experimental, OnlyOne,
        "With SLOT_RUNS, a submission's slots stay read if the title maps pages that none of them shows (expires 2027-01-25)", requires SLOT_RUNS;
    KEEP_COVER_LOCAL: Enum = "off", Gpu, Experimental, Value,
        "1 skips late commands with clean tables and counts causes of lost cover; verify compares gaps (#15, expires 2027-01-10)", requires KEEP_COVER;
    KEEP_COVER_WIDE: Enum = "off", Gpu, Experimental, Value,
        "1: also over slots of memory not noted and maps during the read; verify compares each slot (exp. 2027-01-26)", requires KEEP_COVER;
    KEEP_TYPED_VIEWS: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "0: a table read again can make a typed view that an earlier command reads a plain buffer (expires 14 days after merge)";
    KEY_LISTS: Enum = "off", Gpu, Experimental, Value,
        "1: one walk takes all textures that went out of the lists of probes; verify compares the lists (expires 2027-01-27)";
    LAMP_SHADOWS: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "0: lamps' shadow maps lose still shadows in arrays, and lighting misses what is drawn on top (#1154, exp. 2027-01-27)";
    LIGHT_LAYERS: Bool = "off", Gpu, Experimental, Number,
        "Each light of a light volume pass is drawn into a layer of its own, so that the GPU overlaps them (expires 2027-01-25)";
    LIST_BINDS_LOCAL: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "0 records binds under the title lock again instead of in the list-local path";
    LIST_LOCAL: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "0 restores list recording under the title lock instead of the list-local path";
    LIST_TARGETS_LOCAL: Bool = "off", Gpu, Experimental, OnlyOne,
        "1: sync and submit holds skip the deferred timer refresh (#167); targets and clears are recorded off TITLE always (#148)";
    LOADED_BATCH: Enum = "off", Gpu, Experimental, Value,
        "1: late pool uploads share a Metal wait; verify compares pixels with individual uploads (#23, expires 2027-01-10)", requires LOADED_ENTRIES;
    LOADED_ENTRIES: Bool = "off", Gpu, Experimental, Number,
        "A table entry keeps what it shows until the placed texture it names next has its contents";
    LOADED_RESIDENT: Enum = "off", Gpu, Experimental, Value,
        "1: textures of held entries are resident before these show them, old ones for running work; verify (exp. 2027-01-26)";
    LOAD_BEFORE_WRITE: Bool = "on", Gpu, KillSwitch, Number,
        "A GPU-writable texture made after a submission's sync takes its first upload before that submission's work";
    LOST_WRAPS: Bool = "off", Gpu, Experimental, OnlyOne,
        "1: a view slot the title emptied lets go of the buffer made over scattered title pages for it (expires 2027-01-26)";
    MAGENTA: Bool = "off", Gpu, Diagnostic, Set,
        "Fills new render targets with magenta, so a target never drawn into stays magenta";
    MAX_FPS: Int = "unset", Gpu, Experimental, Value,
        "Overrides frame-pacing interval to at most 1/N seconds (0 = uncapped, unset = title interval)";
    MEMORY_TABLE_FAST: Enum = "1", Gpu, Experimental, Value,
        "1 builds page tables per mapping run without per-page lookups. verify compares legacy (#1, expires 2026-12-17)";
    MESH_FIT: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "0 leaves an over-limit linked mesh program as linked, so it is refused as before";
    MESH_OVER_LIMIT: Bool = "off", Gpu, Diagnostic, OnlyOne,
        "1 bypasses the guard that refuses mesh outputs above 32,768 bytes before conversion";
    METAL_TEXTURE_BUDGET_MB: Int = "unset", Gpu, Experimental, Value,
        "MiB of host texture copies to keep before evicting the least recently used; unset, 0 or not a number: no limit";
    MIRROR_BATCH: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "0 mirrors each descriptor of a range one at a time instead of as a batch";
    MIRROR_CACHE: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "0 disables the bounded descriptor-content cache, so each changed slot is decoded again";
    MIRROR_CACHE_KEEP: Bool = "off", Gpu, Experimental, OnlyOne,
        "1: the descriptor-content cache keeps the entries the last frames used when it is full, not none (expires 2027-01-25)";
    MIRROR_CACHE_LIMIT: Int = "8192", Gpu, Experimental, Value,
        "Entries in the descriptor-content cache; unset, 0 or not a number gives 8192";
    MIRROR_INDEX_TRIM: Enum = "off", Gpu, Experimental, Value,
        "1: the index of the descriptor-content cache is made anew before it outgrows the cache; verify (expires 2027-01-27)";
    MIRROR_DEFER: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "0 takes the title lock at each device descriptor creation and copy instead of deferring it";
    NAMES_ONCE_A_FRAME: Enum = "1", Gpu, Experimental, Value,
        "1: scan texture names once a frame, reuse them after; verify: also full scan (#912, expires 2026-12-17)";
    NAMES_SKIP_PROTECTED: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "0 restores the old names-path test that counts every covered copy, heap-read or not";
    NARROW_WAVES: Enum = "auto", Gpu, Deprecated, Value,
        "`0` or `1` turns 32-lane runs of wave64 programs off or on; else on only under Wine (Windows host only)";
    NATIVE_F16: Bool = "off", Gpu, Experimental, Number,
        "1: 16-bit float arithmetic with native half operations (#708, expires 14 days after merge); in the shader cache key";
    NO_COMM_WAVES: Bool = "off", Gpu, KillSwitch, Number,
        "Turns off the communicating multi-wave fallback of the translator; part of the shader cache key";
    NO_CPU_WARN: Bool = "off", Gpu, Stable, SetNotEmptyNotZero,
        "Turns off the background monitor that warns when other processes compete for the CPU";
    NO_IF_CONVERT: Bool = "off", Gpu, KillSwitch, Number,
        "Turns off the translator's acyclic if-conversion fallback; part of the shader cache key";
    NO_SHADER_CACHE: Bool = "off", Gpu, KillSwitch, SetNotEmptyNotZero,
        "Turns off the on-disk cache of native shader translations and Metal libraries";
    NO_SHADER_PREWARM: Bool = "off", Gpu, KillSwitch, SetNotEmptyNotZero,
        "Turns off translating registered shaders ahead of use on the prewarm threads";
    NO_SYNC_LOOPS: Bool = "off", Gpu, KillSwitch, Number,
        "Turns off the translator's synchronized-loop fallback; part of the shader cache key";
    NOTE_WRITTEN_FAST: Enum = "1", Gpu, Experimental, Value,
        "1 skips duplicate unordered key writes per submission. verify compares legacy (#1, expires 2026-12-17)";
    NOTE_WRITTEN_MEMO: Enum = "1", Gpu, Experimental, Value,
        "1 decodes unordered-access keys in place, cached for clean tables; verify compares ordered keys (#537, exp. 2026-12-16)";
    ONE_ADDRESS: Bool = "off", Gpu, Experimental, OnlyOne,
        "1: ray structure builds read title memory through the buffer it was written through (expires 2027-01-25)";
    OWN_RANGE: Bool = "off", Gpu, Experimental, OnlyOne,
        "1: a title range of 64 MB or more over scattered pages gets a pool, and one GPU address, of its own (expires 2027-01-25)";
    PAIRED_WAVES: Bool = "on", Gpu, KillSwitch, Value,
        "0 (spaces trimmed) turns off the paired lockstep retry for compute groups of several waves";
    PASS_TIMING_BY_PROGRAM: Bool = "off", Gpu, Diagnostic, Set,
        "Ends a compute pass where the program changes, so pass timing ranks programs, not passes";
    PLACED_AGAIN: Bool = "off", Gpu, Experimental, OnlyOne,
        "Reads a placed texture description again at the next submission when its memory differs from the host copy";
    PLACED_INDEX: Enum = "off", Gpu, Experimental, Value,
        "1: finds overlapping placed textures with an interval index; verify: compares with the full search (expires 2027-01-10)";
    PLACED_SHARE: Bool = "off", Gpu, Experimental, Number,
        "A placed view over GPU-written texture memory shows that texture when one host texture can show both";
    PLACED_SIZES: Enum = "off", Gpu, Experimental, Value,
        "1: a placement looks up only the placed textures long enough to reach it; verify: compares (expires 2027-01-25)";
    PLAIN_READS: Bool = "on", Gpu, KillSwitch, Number,
        "Read small ranges through the pool's own mapping when possible (#704, review by 2026-12-15)";
    POOL_CHUNKS: Enum = "0", Gpu, Experimental, Value,
        "Wrap title pools in lazy pieces instead of whole (0: off, 1: 4 MiB, 2: 16 MiB, 3: 8 MiB, 4: 2 MiB, 5: 1 MiB)";
    POOL_MAP_SIGNATURE: Enum = "1", Gpu, Experimental, Value,
        "1 hashes the resolved mapping without a second lookup. verify compares (#537, expires 2026-12-16)";
    PRESENT_DELAY_MS: Int = "unset", Gpu, Diagnostic, Value,
        "Milliseconds to sleep at every present, to tell frame-driven from time-driven triggers; non-number means 0";
    PRESENT_PLANE: Int = "unset", Gpu, Diagnostic, Value,
        "Index (from 0) of the only display plane to show, which disables plane compositing";
    PREWARM_WORKERS: Int = "auto", Gpu, Experimental, Value,
        "Number of shader prewarm threads; 0 or non-number uses performance cores minus 2, at least 2";
    PROBES_ASYNC: Bool = "off", Gpu, Experimental, SetNotZero,
        "Runs the off-lock texture probe reads on a worker thread; off by default: results can land a frame late (#171)", requires SYNC_PROBES_OFFLOCK;
    PROBE_ONCE_A_FRAME: Bool = "on", Gpu, KillSwitch, Number,
        "Texture probes run in the first submission of each frame only; later ones sync known-dirty textures (Halfwave fork)";
    PROBE_PER_FRAME: Bool = "off", Gpu, Experimental, Number,
        "Hot and blank texture probes share one time budget per presented frame instead of per submission";
    QUICK_BUFFER_CLEANUP: Enum = "1", Gpu, Experimental, Value,
        "1 skips empty metadata cleanup on quick buffer overwrites. verify compares (#537, expires 2026-12-16)";
    QUICK_RUN: Enum = "1", Gpu, Experimental, Value,
        "1 mirrors classified descriptor entries in runs. verify compares against ordered mirrors (#537, expires 2026-12-16)";
    RAY_COUNT: List = "unset", Gpu, Diagnostic, Value,
        "Logs rays, misses and hit distances of the named programs' ray walks, the title's own or ray queries";
    RAY_QUERIES: List = "0", Gpu, Experimental, Value,
        "Ray programs whose walks are recognised trace the Metal structures: 1 all, or a list of program hash prefixes",
        requires METAL_RT;
    RAY_QUERY_REACH: Float = "unset", Gpu, Experimental, Value,
        "Longest ray a ray query traces, in the title's units: what is further is missed; unset, the program's own",
        requires RAY_QUERIES;
    RECORD_LOADS: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "0: reads descriptor table records through kernel calls again instead of plain loads";
    RECT_STAGE_IN: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "0: refuses rectangle-list pipelines whose vertex shader takes stage-in attributes, as before";
    REMIRROR: Bool = "on", Gpu, KillSwitch, Number,
        "0: a texture made again is no longer shown again by every heap entry that showed it";
    REMIRROR_FAST: Enum = "off", Gpu, Experimental, Value,
        "1 reuses foreign descriptor clears and defers empty mirror setup; verify checks it against legacy (expires 2026-12-25)";
    COMPUTE_AHEAD: Int = "unset", Gpu, Experimental, Value,
        "Makes compute, solid and light pipelines ahead (translate --cache --pipelines); leaves so many GiB (exp. 2027-01-25)";
    COMPUTE_COMPILE_OFFLOCK: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "0: a cold compute pipeline's Metal compile wait (the BVH builder's too) runs under the title and list locks again (#1)";
    RENDER_COMPILE_OFFLOCK: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "0: a cold vertex/pixel pipeline's shader translation and Metal compile wait run under the title lock again";
    RENDER_FOLD_CLEARS: Enum = "0", Gpu, Experimental, Value,
        "1: a clear is done by the pass that draws next; verify writes a wrong value first (#526, expires 14 days after merge)";
    RESOURCE_REGISTRY: Enum = "1", Gpu, Experimental, Value,
        "1 checks live resources in a sharded registry instead of safe_read; verify compares (#1, expires 2026-12-17)";
    ROOT_STRETCH: Bool = "off", Gpu, Experimental, OnlyOne,
        "1: with POOL_CHUNKS, a root address in no known buffer shows the mapped memory around it (expires 2027-01-26)", requires POOL_CHUNKS;
    RTV_VIEWS: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "0: disables layered and same-family color attachment views (#528, expires 7 days after merge)";
    SAMPLER_REDUCTION: Bool = "off", Gpu, Experimental, OnlyOne,
        "1: Apple10+ min/max reduction for fully linear dynamic samplers (#528, expires 14 days after merge)";
    SAMPLE_MASK: Bool = "off", Gpu, Experimental, Number,
        "Applies the console's quad sample mask to Metal fragment shaders (audit tracker #528; review by 2026-12-15)";
    SHADER_OPT_B: Int = "unset", Gpu, Diagnostic, Value,
        "Compute programs in a second form, with these BAREMETAL_SHADER_OPT bits too; the A/B schedule switches it live (#745)";
    SHADER_OPT_B_PICK: List = "unset", Gpu, Diagnostic, Value,
        "Which programs run their second form, one entry per A/B phase: by place, program or all (#745)", requires SHADER_OPT_B;
    SHADER_PARTICLE_LOCAL_WAVES: Bool = "off", Gpu, Experimental, Number,
        "Uses each Metal SIMD group to reduce its own lights for the particle light atlas (#12; review by 2026-12-15)";
    SHADER_SHADOW_OCCLUSION: Bool = "off", Gpu, Experimental, Number,
        "Uses a synthetic occluder for shadow rays when the BVH builder is off (#54; review by 2026-12-15)";
    SCAN_TARGETS: Bool = "off", Gpu, Experimental, SetNotEmptyNotZero,
        "The texture scanner also reads render targets, as it did before";
    SHOWN_LEVELS: Bool = "off", Gpu, Experimental, Number,
        "Placed textures are made of the levels their views show; a finer one is made and loaded when a view names it";
    SKIP_DRAWS: List = "unset", Gpu, Diagnostic, Value,
        "Comma list of 16-digit shader hashes; drops every draw whose pipeline uses one; other entries are ignored";
    SKIP_DRAWS_ALTERNATE: Bool = "off", Gpu, Diagnostic, Set,
        "Drops the SKIP_DRAWS draws only in frames after an even number of presents", requires SKIP_DRAWS;
    SKIP_PIPELINES: List = "unset", Gpu, Diagnostic, Value,
        "Comma list of 16-digit shader hashes; drops every draw and dispatch of a pipeline that uses one";
    SLOT_COPIES: Bool = "off", Gpu, Experimental, OnlyOne,
        "With SLOT_RUNS, views the title copied are read as a submission's slots are, most without a stamp (expires 2027-01-25)", requires SLOT_RUNS;
    SLOT_NAMED: Bool = "off", Gpu, Experimental, OnlyOne,
        "With SLOT_VIEWS, buffers that a slot names by a view's number are written without a stamp each too (expires 2027-01-25)", requires SLOT_VIEWS;
    SLOT_PIECES: Bool = "off", Gpu, Experimental, OnlyOne,
        "SLOT_RUNS, and what needs it, also acts with POOL_CHUNKS; SLOT_RUNS=verify compares there too (expires 2027-01-26)", requires SLOT_RUNS;
    SLOT_RUNS: Enum = "off", Gpu, Experimental, Value,
        "1 reads a submission's descriptor slots once, in merged runs; verify compares with today's scan (expires 2027-01-15)";
    SLOT_THREADS: Enum = "0", Gpu, Experimental, Value,
        "With SLOT_RUNS, 2-6 threads read a submission's slots, 1: all there are; verify compares with one (exp. 2027-01-26)", requires SLOT_RUNS;
    SLOT_VIEWS: Bool = "off", Gpu, Experimental, OnlyOne,
        "With SLOT_RUNS, cached views, empty slots and small strides are written without a stamp each too (expires 2027-01-15)", requires SLOT_RUNS;
    SMALL_CUTS: Enum = "0", Gpu, Experimental, Value,
        "1 indexes views only where mappings change, keeps one stamp list; verify counts missed views (expires 2027-01-15)";
    SUBMIT_LEAD: Int = "0", Gpu, Experimental, Value,
        "Jobs with work the title may queue before waiting; list resets go on without waiting. 0: 48 of any (exp. 2027-01-25)";
    SUBMIT_LOOKAHEAD: Enum = "off", Gpu, Experimental, Value,
        "frame: a present waits for the one before it to run, and the queue has no 48-job bound (#167, expires 2027-01-07)";
    SUBMIT_THREAD: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "Runs submissions, queue signals and waits, and presents on a \"baremetal submit\" thread behind a bounded queue (macOS)";
    SPAN_INDEX: Enum = "off", Gpu, Experimental, Value,
        "1 finds buffers over scattered title ranges by address, not by a walk over all; verify compares (expires 2027-01-26)";
    SPAN_PRUNE: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "1: retires idle unreferenced span buffers beyond 64 (#8, expires 2026-12-16)";
    SUBMIT_TIMING: Bool = "off", Gpu, Diagnostic, Set,
        "Logs each submission's CPU time, split into prep and encode+commit";
    SPLIT_TAPS: Enum = "off", Gpu, Experimental, Value,
        "1: the title's upscaler works on each input texel once, in a pass before; verify: counts what differs (exp. 2027-01-27)";
    SYNC_NAMED_AHEAD: Bool = "off", Gpu, Experimental, OnlyOne,
        "With SYNC_NAMED_THREADS, all 6 threads scan a submission, and are woken when it begins (expires 2027-01-25)", requires SYNC_NAMED_THREADS;
    SYNC_NAMED_OFFLOCK: Enum = "off", Gpu, Experimental, Value,
        "1: a thread scans submissions for texture names early. verify also scans locked (#1023, expires 2027-01-07)";
    SYNC_NAMED_THREADS: Enum = "0", Gpu, Experimental, Value,
        "1-6: how many threads scan a submission for texture names. verify also scans the old way (#1023, expires 2027-01-07)";
    SYNC_PROBES_OFFLOCK: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "0: texture probe reads run under the title lock again instead of off the lock";
    TABLE_PAGES: Enum = "off", Gpu, Experimental, Value,
        "1: after the title mapped pages, only their entries of the shaders' page table are made; verify (expires 2027-01-25)", requires MEMORY_TABLE_FAST;
    TABLE_TEXTURE_INDICES: Bool = "on", Gpu, KillSwitch, Number,
        "Before draws, prepare texture indices proven to come from raw table SRVs at a draw-constant offset", requires BAKE_SOURCES;
    TABLE_TEXTURE_INDICES_FROM_VIEWS: Bool = "off", Gpu, Experimental, Number,
        "1 also prepares texture indices at raw table SRV offsets read from another raw table view (#230, expires 2026-12-16)", requires TABLE_TEXTURE_INDICES;
    TABLE_CLEAN: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "0: disables the check that skips re-reading descriptor tables found clean within one submission";
    TABLE_CLEAN_RANGES: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "0: a descriptor table that overlaps entries already found clean in a submission is read whole again";
    TARGETS_LET_GO: Enum = "off", Gpu, Experimental, Value,
        "Pictures after which a render target that nothing names and that holds only zeros is let go; verify (expires 2027-01-26)";
    TARGETS_PACK: Enum = "off", Gpu, Experimental, Value,
        "Pictures after which a drawn target that nothing names is kept packed; verify (expires 2027-01-26)", requires TARGETS_LET_GO;
    TEXELS_STAY: Enum = "off", Gpu, Experimental, Value,
        "1: a typed view read again stays a texel buffer for earlier work; verify: makes each anew too (expires 2027-01-26)";
    TEXTURE_AT_USE: Enum = "off", Gpu, Experimental, Value,
        "1: compares small linear textures the CPU rewrites at each submission; verify: logs old copies read; check: both";
    TEXTURE_AT_REST: Bool = "off", Gpu, Experimental, Number,
        "TEXTURE_AT_USE leaves out textures no heap entry shows until one does (expires 2027-01-27)", requires TEXTURE_AT_USE;
    TEXTURE_AT_USE_FAST: Enum = "off", Gpu, Experimental, Value,
        "Cheaper TEXTURE_AT_USE. 1: in pieces; 2: threads share them; 3: those without memory too; verify (expires 2027-01-26)", requires TEXTURE_AT_USE;
    TEXTURE_BACK: Enum = "water", Gpu, Experimental, Value,
        "Copies GPU-written UAV textures back to title memory: 1 or water: four water map shapes and the photo; all: every one";
    TEXTURE_BACK_WATER_ALIGNED: Bool = "off", Gpu, Experimental, Number,
        "Needs 64 KiB alignment for water height copy-back in render XOR layout (from foxhound, #22, expires 2026-12-16)";
    TEXTURE_DROP_TOP_MIP: Enum = "unset", Gpu, Experimental, Value,
        "Host drops top mips of large sampled textures: 1 drops level 0 (side >= 1024), 2 also level 1 (>= 4096)";
    TEXTURE_HASH_REUSE: Enum = "off", Gpu, Experimental, Value,
        "1 reuses hashes for blank textures and whole-span parts. verify checks against fresh hashes (#14, expires 2027-01-10)";
    TEXTURE_HELPERS: Bool = "on", Gpu, KillSwitch, Number,
        "Reuse texture read workers for upload batches and large probe rounds (#705, review by 2026-12-15)";
    TEXTURE_KEEP_PLACED_SRV: Bool = "off", Gpu, Experimental, OnlyOne,
        "Keeps a compatible placed texture SRV until its evicted replacement is ready (#627)";
    TEXTURE_SCAN_MBPS: Int = "300", Gpu, Experimental, Value,
        "MiB per second the texture scanner may read; empty means 300; 0 or a non-number means no limit";
    TEXTURE_SPLIT: Enum = "off", Gpu, Experimental, Value,
        "1 shares a large texture among spare helpers; verify compares; trace only measures batches (#14, expires 2027-01-10)";
    TEXTURE_SUBRESOURCE_SYNC: Bool = "on", Gpu, Experimental, UnlessZero,
        "1 hashes, uploads and copies back texture memory by mip and array slice, only the changed ones (#14, expires 2026-12-17)";
    TEXTURE_TRIMMED_LOD: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "0: keeps the original LOD clamp after trimming mips from a sampled texture (#528, expires 7 days after merge)";
    TEXTURE_WRITE_WATCH: String = "1", Gpu, Experimental, Value,
        "1 tracks completed writes and uploads dirty rows. check reports event and probe overlap (#128, expires 2026-12-15)";
    TIMER_COALESCE_PUMP: Bool = "on", Gpu, Experimental, UnlessZero,
        "Coalesces empty pumps and defers one periodic refresh to a submit (#23, expires 14 days after merge)";
    TIMER_COMPLETION_WAKE: Bool = "on", Gpu, Experimental, UnlessZero,
        "Wakes the host progress thread on Metal completion and polls less often for fences alone (#627)";
    TIMER_IDLE: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "0: the 1 ms host timer refreshes on every tick even when nothing is pending";
    TIMER_NONBLOCK: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "0: the 1 ms timer tick blocks on the title lock again instead of leaving the refresh to the lock holder";
    TOLD_SLOTS: Enum = "off", Gpu, Experimental, Value,
        "1 scans only descriptor slots the title's stores tell of (lift must tell them); verify compares (expires 2027-01-15)";
    TRACE_BIND: Bool = "off", Gpu, Diagnostic, Set,
        "Logs pipeline binds: each pipeline's first bind, bind counts, and console pipeline state at its draw";
    TRACE_BVH_COPIES: Bool = "off", Gpu, Diagnostic, Number,
        "Logs each ray-tracing structure copy and reported size of the BVH builder, and copies that overlap a structure", requires BVH_BUILDER;
    TRACE_CONTENT: String = "unset", Gpu, Diagnostic, Value,
        "<dir>[,<seconds>[,<format>]]: dumps content draws' tables and textures, from that second, one format only";
    TRACE_DESCRIPTORS: Enum = "unset", Gpu, Diagnostic, Value,
        "Logs the descriptor table entries the host mirrors again; sites also logs the title's store sites";
    TRACE_DISPATCH_FLAGS: Bool = "off", Gpu, Diagnostic, Set,
        "Logs the first dispatch with each flags value and its unknown bits, and the first type-105 indirect one";
    TRACE_DRAW_CORNERS: List = "unset", Gpu, Diagnostic, Value,
        "16-hex shader hashes: lists what the first 200 draws of those programs are made of and who asked for them";
    TRACE_DRAW_TABLES: List = "unset", Gpu, Diagnostic, Value,
        "16-hex pixel shader hashes: whether the table entries of their draws show what the title's records name";
    TRACE_EARLY_REUSE: Bool = "off", Gpu, Diagnostic, OnlyOne,
        "Counts slots, constants and values that change under a submission the GPU has not finished", requires SLOT_RUNS;
    TRACE_EMPTY_TEXTURES: Bool = "off", Gpu, Diagnostic, Number,
        "Logs each texture a draw names by a heap index while it is not read yet or all zero, and when it is filled";
    TRACE_EXPOSURE: Bool = "off", Gpu, Diagnostic, SetNotZero,
        "Logs each jump of the title's automatic exposure, with the values and what changed around it";
    TRACE_FLOW: List = "unset", Gpu, Diagnostic, Value,
        "<seconds>[,<frames>]: after that many seconds, captures the draw flow for that many presents (2)";
    TRACE_FLOW_DRAWS: Bool = "off", Gpu, Diagnostic, Set,
        "Adds a \"flow: draw\" line for every draw into HDR targets during the flow capture", requires TRACE_FLOW;
    TRACE_FLOW_DUMP: List = "unset", Gpu, Diagnostic, Value,
        "Comma list of shader hash suffixes; logs the words of the small buffers those shaders name", requires TRACE_FLOW;
    TRACE_FLOW_IMAGES: String = "unset", Gpu, Diagnostic, Value,
        "Existing folder: writes slice 0 of each texture the late flow statistics read, as a PPM image", requires TRACE_FLOW;
    TRACE_FLOW_SNAP: List = "unset", Gpu, Diagnostic, Value,
        "Comma list of shader hash suffixes; GPU-copies targets after chosen draws and UAVs around dispatches", requires TRACE_FLOW;
    TRACE_FLOW_SNAP_AT: List = "1,30,60,90,120", Gpu, Diagnostic, Value,
        "Comma list of draw numbers to snapshot (at most 16, above 0); empty or invalid uses 1,30,60,90,120", requires TRACE_FLOW_SNAP;
    TRACE_FLOW_TEXTURES: List = "unset", Gpu, Diagnostic, Value,
        "Comma list of compute shader hash suffixes; adds the textures they name to the late flow texture lines", requires TRACE_FLOW;
    TRACE_FLOW_WHEN: String = "unset", Gpu, Diagnostic, Value,
        "File path: the flow capture also waits until that file exists, then removes it", requires TRACE_FLOW;
    TRACE_FORMATS: Bool = "off", Gpu, Diagnostic, SetNotZero,
        "Logs each DXGI format the title uses that the native host does not map, once, with use counts";
    TRACE_FREED: Bool = "off", Gpu, Diagnostic, SetNotZero,
        "Logs host and GPU uses of title memory that the title's allocator has freed";
    TRACE_HEAP_DRAWS: List = "unset", Gpu, Diagnostic, Value,
        "Comma list of shader hashes, plus all, +all or 1 for a 15-frame scan summary; logs bindless heap state";
    TRACE_HEAP_SET: Int = "unset", Gpu, Diagnostic, Value,
        "Frames: every 64 frames reports heap residency, including entries no bound table named for that long";
    TRACE_HOLD: Bool = "off", Gpu, Diagnostic, Set,
        "Logs each queue head when it is first found held and when it goes on; 2: what each submission waited for and wrote";
    TRACE_IC: Int = "unset", Gpu, Diagnostic, Value,
        "Traces the irradiance cache verify pass one frame in N; empty or 0 is off; a non-number means 16";
    TRACE_KIT: Bool = "off", Gpu, Diagnostic, Set,
        "Logs each console kit feature the title uses that the host does not handle";
    TRACE_LATE_CAUSE: Bool = "off", Gpu, Diagnostic, Number,
        "One line a submission whose commands read their tables again: what moved, and which entries that changed";
    TRACE_MEMORY: Int = "unset", Gpu, Diagnostic, Value,
        "Seconds between memory-by-kind log lines; 0 or a non-number means 10";
    TRACE_MESH_COUNTS: Bool = "off", Gpu, Diagnostic, Set,
        "Logs mesh dispatch group counts and count-buffer values read from title memory, with a tally";
    TRACE_MISSING: Int = "unset", Gpu, Diagnostic, Value,
        "Logs the first calls of unimplemented object methods; value: bytes shown behind argument 3 (0x40)";
    TRACE_MISSING_CALLS: Int = "12", Gpu, Diagnostic, Value,
        "Calls logged per unimplemented method slot; a non-number means 12", requires TRACE_MISSING;
    TRACE_PASSES: List = "unset", Gpu, Diagnostic, Value,
        "<dir>,<skip>,<presents>: after skip world presents (100), traces N presents' passes (4) into dir (.)";
    TRACE_PASSES_DUMP_EACH: Bool = "off", Gpu, Diagnostic, Set,
        "Dumps the pass trace's named textures at every present of the window, not only at its last", requires TRACE_PASSES;
    TRACE_PASSES_EVERY: Int = "unset", Gpu, Diagnostic, Value,
        "Seconds between pass-trace windows, the first after <skip>; a non-number means no timer", requires TRACE_PASSES;
    TRACE_PASSES_KEY: Bool = "off", Gpu, Diagnostic, Number,
        "F9 in the game window opens the pass trace window; trace entries mark stale GPU mirrors", requires TRACE_PASSES;
    TRACE_PASSES_WHEN: String = "unset", Gpu, Diagnostic, Value,
        "Trigger file path: a pass-trace window opens when the file exists; each window deletes it", requires TRACE_PASSES;
    TRACE_PIPELINE_SKIPS: List = "unset", Gpu, Diagnostic, Value,
        "<first present>,<count>: logs pipeline skips per present in that window; bad values warn and stay off";
    TRACE_PIPES: Bool = "off", Gpu, Diagnostic, Set,
        "Logs each guessed render pipeline's depth, stencil and blend state, rect_strip and page_table";
    TRACE_PLACED: Bool = "off", Gpu, Diagnostic, Number,
        "Splits a texture placement's time into its steps (placed_*); once a second, the threads that waited for the title lock", requires TRACE_FRAME_TIME;
    TRACE_PRESENT: Int = "unset", Gpu, Diagnostic, Value,
        "Logs draws into presented textures: the first, then every <n>th (0 acts as 1), at most 12";
    TRACE_RECORDS: List = "unset", Gpu, Diagnostic, Value,
        "Logs indirect dispatch records as the GPU reads them: 1 for every compute program, or a list of hashes";
    TRACE_RECORD_WRITERS: List = "unset", Gpu, Diagnostic, Value,
        "Logs zero mesh records and their candidate writers; a value of 16+ chars names compute hashes instead";
    TRACE_RECTS: Bool = "off", Gpu, Diagnostic, Set,
        "Logs the first 3 rect-list draws per pipeline with vertices, and the first 16 dropped indexed rect lists";
    TRACE_ROOT_MEMORY: List = "unset", Gpu, Diagnostic, Value,
        "16-hex shader hashes: logs root memory and arguments of the first 400 matching draws and direct dispatches (#745)";
    TRACE_ROOT_SIGNATURES: Bool = "off", Gpu, Diagnostic, SetNotEmptyNotZero,
        "Logs each distinct root signature the title creates, once, with every parameter and table range";
    TRACE_ROOT_SPAN: Int = "unset", Gpu, Diagnostic, Value,
        "Bytes: logs root views whose title range stops being linear in its pool within that span (default 1 MiB)";
    TRACE_SHADER_CACHE: Bool = "off", Gpu, Diagnostic, SetNotEmptyNotZero,
        "Adds a shader and Metal library cache hit and miss line to each 64-frame log";
    TRACE_SILENT: Bool = "off", Gpu, Diagnostic, Number,
        "Counts the places the host gives the GPU zeros instead of what the title asked, logged every 2 s";
    TRACE_SLOT_ROUNDS: Bool = "off", Gpu, Diagnostic, Number,
        "One line a submission whose slots were read more than once: what moved, and which entries of unchanged slots changed", requires SLOT_RUNS;
    TRACE_STALE: Int = "unset", Gpu, Diagnostic, Value,
        "Every <seconds> (5 if not a positive number) checks that heap entries match title memory";
    TRACE_STREAM: Bool = "off", Gpu, Diagnostic, Set,
        "Logs each distinct pipeline state stream subobject sequence, with the first full stream";
    TRACE_TARGETS: Bool = "off", Gpu, Diagnostic, Set,
        "Logs per present the textures drawn, cleared and presented, dropped work, and first draws' root data";
    TRACE_TEXTURE_LIFE: List = "unset", Gpu, Diagnostic, Value,
        "Comma list of <w>x<h>[x<DXGI format>]: logs what fills the title's textures of these sizes, and when";
    TRACE_TEXTURE_SYNC: Bool = "off", Gpu, Diagnostic, Set,
        "Logs texture sync cost (probes, uploads, hot textures) once a second, and address takeovers";
    TRACE_TITLE_LOCK: Bool = "off", Gpu, Diagnostic, Set,
        "Logs once a second how long the title lock was held and waited for, by call site";
    TRACE_TWIN: Bool = "off", Gpu, Diagnostic, Set,
        "Logs each twin copy and the kind of command it precedes";
    TRACE_UNMAPPED_LEVELS: Bool = "off", Gpu, Diagnostic, Set,
        "Every 64 submissions logs the bytes of texture mip levels whose title pages are all unmapped";
    TRACE_VERTEX_WAIT: Bool = "off", Gpu, Diagnostic, OnlyOne,
        "Counts render passes needing a vertex wait, free draws and unresolved tables on the frame time line";
    TRACE_WARM_FAILS: Bool = "off", Gpu, Diagnostic, Number,
        "Logs the name and Metal error of each compute pipeline that fails in the warm-up before the title";
    TRACE_WATCH: Bool = "off", Gpu, Diagnostic, Set,
        "Logs watch-dirty uploads of 853x480 format-26 textures and a periodic upload count summary";
    TRACE_WRITES: Bool = "off", Gpu, Diagnostic, Set,
        "Warns on every list value write, memory-value wait and ExecuteCommandLists submission";
    TRACE_XMEM_PROTECT: Bool = "off", Gpu, Diagnostic, SetNotEmptyNotZero,
        "Logs XMemVirtualAlloc protections and, every 10 s, range counts by protection";
    TWIN_BITS: Enum = "0", Gpu, Experimental, Value,
        "1 asks the heap for a table's depth twins, not a sorted index; verify: as TWIN_FAST=verify (expires 2027-01-25)", requires TWIN_FAST;
    TWIN_FAST: Enum = "1", Gpu, Experimental, Value,
        "1 caches depth-twin texture lookups and sparse heap twin tables; verify compares (#1, expires 2026-12-17)";
    TYPED_ONCE: Enum = "off", Gpu, Experimental, Value,
        "With SLOT_RUNS, 1 writes a buffer that shaders read as typed once a submission; verify compares (expires 2027-01-25)", requires SLOT_RUNS;
    TYPED_WRITES_UNCHECKED: Bool = "off", Gpu, Experimental, Number,
        "No converter bounds checks where the only buffer writes are typed (#745, expires 14 days after merge)";
    UAV_CLEAR_REGIONS: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "0: restore whole-level slice-zero UAV clears for render targets only (#528, expires 7 days after merge)";
    UAV_DECLARED_ONLY: Bool = "off", Gpu, Experimental, Number,
        "A dispatch marks GPU-written only the table entries its shader declares, not at least 16";
    UNORDERED_NOW_KB: Int = "1024", Gpu, Experimental, Value,
        "KiB of UAV-only textures made from view-heap records at heap creation, 1024 = 1 MiB (from foxhound, #230, exp. 12-16)";
    UNSEEN_WAITS: Bool = "off", Gpu, Experimental, Number,
        "A placed view that no entry shows leaves its address to the texture there until an entry shows it";
    VALUE_EVENTS: Enum = "0", Gpu, Experimental, Value,
        "1: an event a queue for memory values; 2: also no limit on waits; verify: 2, checked (#23, expires 14 days after merge)";
    VERTEX_STRIDE: Enum = "0", Gpu, Experimental, Value,
        "count: counts draws bound with another vertex stride than the layout's; 1: draws them with theirs (expires 2027-01-26)";
    VIEWS_RECLAIM: Bool = "off", Gpu, Experimental, SetNotZero,
        "Frees view-table entries of memory views and constant buffers that no view heap names (#53, expires 14 days after merge)";
    VOLUME_UAV_RANGE: Bool = "off", Gpu, Experimental, OnlyOne,
        "1: bounds Texture3D UAV access to the descriptor W range (#528, expires 14 days after merge)";
    WHOLE_WIRES: Bool = "off", Gpu, Experimental, Number,
        "The border of thin cables comes in four times as fast: whole lines at 720 inside, as on the console (exp. 2027-01-25)";
    WRITTEN_BEFORE_SYNC: Bool = "off", Gpu, Experimental, Number,
        "Textures earlier dispatches wrote stop taking title memory before the next sync, not after it";

    // Metal
    AB_SCHEDULE: String = "unset", Metal, Diagnostic, Value,
        "Alternates live performance switches at presents and traces each phase: SWITCH=0;60s or @file";
    FSR4: String = "unset", Metal, Experimental, Value,
        "FSR 4 runtime in place of the title's upscaler: its folder, or 0 for none; unset takes an installed FSR4Mac";
    FSR4_BOTH: Bool = "off", Metal, Diagnostic, OnlyOne,
        "Makes the title's own upscale beside FSR 4's, so that both keep their history when AB_SCHEDULE turns FSR4", requires FSR4;
    FSR4_MODEL: String = "auto", Metal, Experimental, Value,
        "Model of the FSR 4 runtime: lite, lite-rg, full or full-rg; auto is lite below 24 GB, else full";
    CHECK_EARLY: Enum = "0", Metal, Experimental, Value,
        "1 checks a wave's indirect records beside the wave before, where they are final; verify compares (expires 2027-01-25)";
    COMPILE_AGAIN: Bool = "off", Metal, Experimental, OnlyOne,
        "1: a pipeline that compiles for over 60 s is used once it is made, not refused for the whole run (expires 2027-01-26)";
    COMPUTE_BARRIER_AFTER: List = "off", Metal, Experimental, Value,
        "Own compute barriers only after listed programs, no range analysis: 1 or hashes (#526, expires 14 days after merge)", requires COMPUTE_BUFFER_BARRIERS;
    COMPUTE_BATCH_GATES: Bool = "on", Metal, KillSwitch, UnlessZero,
        "0 gates indirect compute dispatches one by one instead of one batched gate dispatch per wave";
    COMPUTE_BUFFER_BARRIERS: Bool = "on", Metal, Stable, UnlessZero,
        "0 disables synthetic compute boundaries for overlapping buffer accesses (#526)", requires CONCURRENT_COMPUTE;
    COMPUTE_DEP_BARRIERS: Enum = "off", Metal, Experimental, Value,
        "1 elides independent compute barriers. verify counts candidates (#681, expires 14 days after merge)";
    COMPUTE_EXACT_HAZARDS: Enum = "1", Metal, Experimental, Value,
        "1 skips proven redundant synthetic barriers. verify counts skips (#681, expires 14 days after merge)", requires COMPUTE_BUFFER_BARRIERS;
    COMPUTE_NARROW_BARRIERS: Enum = "1", Metal, Experimental, Value,
        "1 narrows barriers in buffer-only compute passes. verify counts candidates (#681, expires 14 days after merge)";
    LIST_BOUNDARY_FREE: Bool = "off", Metal, Experimental, OnlyOne,
        "1: no implicit full barrier between command lists of one submit; the title's own barriers still order (#681)";
    COMPUTE_HAZARD_SAME_PIPE_FREE: Bool = "on", Metal, KillSwitch, UnlessZero,
        "1: no buffer-hazard barrier between back-to-back dispatches of one pipeline; picture bisection aid for #329 (#681)";
    CONCURRENT_COMPUTE: Bool = "on", Metal, KillSwitch, UnlessZero,
        "0 opens Metal compute encoders as serial instead of concurrent";
    COUNT_GREEN: Bool = "off", Metal, Diagnostic, Set,
        "Probes nine pixels per presented frame, counts blank-movie green frames, names black ones, logs pacing each second";
    DEBUG_MESH_DEPTH_ONLY: Bool = "off", Metal, Diagnostic, Set,
        "Refuses mesh pipelines that have a pixel stage, so only depth-only mesh passes draw";
    DISPLAY_SYNC: Bool = "off", Metal, Experimental, OnlyOne,
        "1: a picture waits for the screen's refresh and never changes in the middle of one; logs when (expires 2027-01-25)";
    DUMP_MESH_PAIRS: String = "unset", Metal, Diagnostic, Value,
        "Directory for converted libraries and descriptors of mesh pipelines with a pixel stage, by outcome";
    ENCODE_DISPATCHES: Enum = "off", Metal, Experimental, Value,
        "1: ENCODE_THREAD makes the calls of dispatches and gates too; verify: compares them (#1023, expires 2027-01-08)";
    ENCODE_DRAWS: Enum = "off", Metal, Experimental, Value,
        "1: with ENCODE_THREAD, that thread turns draws into Metal calls too; verify: compares them (#1023, expires 2027-01-08)";
    ENCODE_LET_GO: Bool = "off", Metal, Experimental, OnlyOne,
        "1: the encode thread frees the textures and buffers finished command buffers held (#1023, expires 2027-01-08)", requires ENCODE_THREAD;
    ENCODE_PASSES: Enum = "off", Metal, Experimental, Value,
        "1: with ENCODE_THREAD, it makes whole render passes, dispatches and frees; verify: compares (expires 2027-01-25)";
    ENCODE_SUBMISSION: Enum = "off", Metal, Experimental, Value,
        "1: that thread builds a submission's pass lists and encodes them whole; verify: compares (expires 2027-01-27)", requires ENCODE_THREAD;
    ENCODE_THREAD: Enum = "off", Metal, Experimental, Value,
        "1: a thread makes and commits the Metal calls a submission records; inline: at commit (#1023, expires 2027-01-07)";
    FAST_ORDER: Enum = "0", Metal, Experimental, Value,
        "1: a command buffer waits for the one before it on a plain event, not a shared one (#23, expires 14 days after merge)";
    FENCE_ON_BARRIER: Bool = "off", Metal, Experimental, OnlyOne,
        "Chains passes with two-wave fence lists so compute and render passes with no barrier between them overlap";
    FRAME_OVERLAP: Bool = "off", Metal, Experimental, OnlyOne,
        "Commit half of a 16+ pass submission before encoding the rest (#23, expires 2026-12-16)";
    LOSSLESS_TARGETS: Bool = "off", Metal, Experimental, OnlyOne,
        "1: colour targets no program may write are made so that the chip compresses them without loss (expires 2027-01-26)";
    MARK_UNREADY: Bool = "off", Metal, Diagnostic, OnlyOne,
        "Entries whose texture is not resident for running work yet name one of a colour that tells why (exp. 2027-01-26)";
    METAL_REQUEST_RESIDENCY: Bool = "off", Metal, Experimental, Number,
        "Each heap's residency set calls requestResidency after each commit instead of being made resident again";
    METAL_RESIDENCY_SETS: Enum = "auto", Metal, Experimental, Value,
        "0: per encoder; heap: heap sets; pool: +pool; other: +pool >16 GiB. Unset: heap, +pool from 48 GiB (#530)";
    METAL_RT: Bool = "off", Metal, Experimental, OnlyOne,
        "Builds Metal acceleration structures beside the title's own (WinMac port, expires 14 days after merge)";
    METAL_RT_CENSUS: Bool = "off", Metal, Diagnostic, OnlyOne,
        "Logs sizes, formats, distances and unchanged inputs of the structures built, and which top levels are used (CPU cost)", requires METAL_RT;
    METAL_RT_HOLD: Bool = "off", Metal, Diagnostic, OnlyOne,
        "For measuring what the structures cost: none is built again, and every ray misses", requires METAL_RT;
    METAL_RT_LET_GO: Enum = "off", Metal, Experimental, Value,
        "1: old ray structures go, built again when a ray needs them; verify: keeps few; count: what it wins (expires 2027-01-25)", requires METAL_RT;
    METAL_RT_ROOMS_GO: Bool = "off", Metal, Experimental, OnlyOne,
        "1: memory to build ray structures in goes when no build took it for 5 to 10 seconds (expires 2027-01-26)", requires METAL_RT;
    METAL_RT_REFIT: Bool = "off", Metal, Experimental, OnlyOne,
        "Refits a bottom level the title updates where it stands instead of building it again (expires 14 days after merge)", requires METAL_RT;
    METAL_RT_REFIT_BUNCH: Bool = "off", Metal, Experimental, OnlyOne,
        "Full builds of refitted bottom levels in every fourth frame only, each in every 16th (expires 14 days after merge)", requires METAL_RT_REFIT;
    METAL_RT_REFIT_PAUSE: Enum = "60", Metal, Experimental, Value,
        "Seconds without refits after a slow ray command buffer; 0: none (tests); grow: 5, doubling up to 60 (expires 2027-01-26)", requires METAL_RT_REFIT;
    METAL_RT_TOP_REFIT: Int = "0", Metal, Experimental, Value,
        "Refits of a top level in a row before a full build (12 is a good value; WinMac port, expires 14 days after merge)", requires METAL_RT;
    METAL_RT_ZERO_TINY: Bool = "off", Metal, Experimental, OnlyOne,
        "Corner numbers under 1e-30 become 0 ahead of a structure build (a refit over them is slow; expires 14 days after merge)", requires METAL_RT;
    MSC_DYLIB: String = "/usr/local/lib/libmetalirconverter.dylib", Metal, Stable, Value,
        "Path to the Metal Shader Converter library; unset or empty uses the installed default";
    MSC_TARGET: Enum = "off", Metal, Experimental, Value,
        "1: shader converter targets this macOS and GPU family. check compares each conversion (#745, expires 2026-12-15)";
    MSC_UNALIGNED_TYPED: Bool = "on", Metal, KillSwitch, UnlessZero,
        "0 converts typed-buffer modules without the unaligned-typed-buffer converter option (pre-27-November path)";
    NO_PIPELINE_ARCHIVE: Bool = "off", Metal, KillSwitch, Number,
        "Turns off the on-disk Metal binary pipeline archive; the plain library cache still works";
    PARALLEL_ENCODE_GUEST: Bool = "off", Metal, Experimental, OnlyOne,
        "Splits guest-descriptor submissions over command buffers at 4+ passes and 128+ draws (W3-02, expires 2026-12-25)";
    PARALLEL_RENDER_MIN_DRAWS: Int = "256", Metal, Experimental, Value,
        "Draws in one pass before parallel render encoding; under 16 uses 16, 0 or bad uses 256 (W3-02, expires 2026-12-25)";
    PASSES_PER_BUFFER: Int = "0", Metal, Experimental, Value,
        "Most passes of a submission per command buffer; 0 puts the whole submission in one; bad values give 0";
    PASS_TIMING: Enum = "off", Metal, Diagnostic, Value,
        "1 logs the slowest passes by GPU time every 10 s; summary files all of it by pass class (summary/8: one frame in 8)";
    PLACED_LET_GO: Enum = "off", Metal, Experimental, Value,
        "1: keep retired placed textures for release on the encode thread; verify: compare retained objects (expires 2027-01-26)", requires ENCODE_LET_GO;
    PRESENT_BESIDE: Enum = "off", Metal, Experimental, Value,
        "Lets the title work beside made pictures. 1: they read a copy of its depth; 2: on a queue of their own (exp. 2027-01-27)", requires PRESENT_INTERPOLATION;
    PRESENT_INTERPOLATION: Enum = "off", Metal, Experimental, Value,
        "Made pictures. check: count, on: show (MetalFX), scene: by the title's motion, no UI (#153, expires 14 days after merge)";
    PRESENT_INTERPOLATION_FACTOR: Int = "2", Metal, Experimental, Value,
        "Pictures shown for each real one, itself counted: 2, 3 or 4 (expires 2027-01-27)", requires PRESENT_INTERPOLATION;
    PRESENT_LOWER_EDGE: Bool = "off", Metal, Experimental, OnlyOne,
        "1: with MORE_METALFX, a still shadow has no second edge at the bottom of made pictures (expires 2027-01-26)", requires PRESENT_INTERPOLATION;
    PRESENT_MORE_METALFX: Bool = "off", Metal, Experimental, OnlyOne,
        "1: with scene MetalFX makes the pictures, as before: 2 to 4 times the cost at 2x, 5 to 8 at 3x, 4x (expires 2027-01-27)", requires PRESENT_INTERPOLATION;
    PRESENT_MADE_SIZE: Int = "100", Metal, Experimental, Value,
        "Width and height of made pictures in percent of the real ones, 50 to 100: cheaper and softer (expires 2027-01-27)", requires PRESENT_INTERPOLATION;
    PRESENT_ROAD_EDGE: Bool = "off", Metal, Experimental, OnlyOne,
        "1: with MORE_METALFX, mends the edges of made pictures at speed; replaces the lower edge (expires 2027-01-26)", requires PRESENT_INTERPOLATION;
    QUEUE_FENCE: Bool = "off", Metal, Experimental, OnlyOne,
        "1: the command buffers of a queue order their encoders with one fence, not a new one each (#1023, expires 2027-01-08)";
    REQUIRE_GPU: Bool = "off", Metal, Diagnostic, SetNotEmptyNotZero,
        "Tests only: a GPU or Metal test that would skip (no Metal device or converter) fails instead";
    RESIDENCY_DEAD_LIST: Enum = "off", Metal, Experimental, Value,
        "1 queues sticky deaths (AB_SCHEDULE); verify compares and uses the walk (#530, expires 14 days after merge)";
    TEXBUF_WINDOW: Bool = "on", Metal, KillSwitch, Number,
        "Read-only typed views of a 256-element window share a texture (#23; expires 14 days after merge, bench verdict in #23)";
    TRACE_ARCHIVE: Bool = "off", Metal, Diagnostic, Number,
        "Logs one line per pipeline archive writer round with what was added and what is left";
    TRACE_BARRIER_PAIRS: Bool = "off", Metal, Diagnostic, Number,
        "Every 300 frames, the program pairs our own compute barriers hold apart: how often, over what range (#526)";
    TRACE_COMMITS: Bool = "off", Metal, Diagnostic, Number,
        "Logs each command buffer when committed (encoders, pipelines, counts) and when it completes";
    TRACE_FRAME_TIME: Bool = "off", Metal, Diagnostic, Number,
        "Logs a per-frame host time breakdown, and run totals once; 2 also splits GPU idle; 3 times nothing per draw";
    TRACE_GATE: Bool = "off", Metal, Diagnostic, Number,
        "Records the largest dispatch record each gate let run or stopped and logs it once a second";
    TRACE_GPU_FAILS: Enum = "unset", Metal, Diagnostic, Value,
        "encoders or times (/2: every 2nd frame) names the encoder a failed, slow or stuck buffer is in; 1 or names labels them";
    TRACE_INDIRECT_GPU: List = "unset", Metal, Diagnostic, Value,
        "Logs indirect dispatch group counts as the GPU left them; comma/space list of 8-16 hex hashes, 1 means all";
    TRACE_PIPELINE: Bool = "off", Metal, Diagnostic, OnlyOne,
        "Frame time with three simulated submit splits, queue readiness and time holding the title lock after residency";
    TRACE_RESIDENCY: Bool = "off", Metal, Diagnostic, Number,
        "Times residency-set calls and commits; logs calls over 50 ms and a summary once a second";
    TRACE_STREAMING: Bool = "off", Metal, Diagnostic, Number,
        "Splits submit_held, sync_prepare, late loads, texture growth and the slot prepass on the submit thread", requires TRACE_FRAME_TIME;

    // Shader
    DEBUG_MISSING: Bool = "off", Shader, Diagnostic, Set,
        "Prints each instruction that reads a missing value while translating";
    DEBUG_PS: Enum = "unset", Shader, Diagnostic, Value,
        "Pixel float exports write a debug colour: white, id (program hash colour), alpha, or in<N> (raw input N)";
    DEBUG_PS_RED: Bool = "off", Shader, Diagnostic, Set,
        "Every translated pixel shader writes red";
    DEBUG_VS_PARAM: List = "unset", Shader, Diagnostic, Value,
        "Vertex shaders write 1.0 to every channel of the listed parameter rows; comma list of row numbers";
    DEBUG_VS_POS: Bool = "off", Shader, Diagnostic, Set,
        "Vertex positions come from the raw vertex xy scaled by 1/32768";
    DEBUG_VS_TRI: Bool = "off", Shader, Diagnostic, Set,
        "Every vertex shader draws a full-target triangle from the vertex id";
    DXIL: String = "unset", Shader, Deprecated, Value,
        "Path to dxil.dll for the DXIL validator; default is the newest Windows Kits copy (Windows host only)";
    EXPORT_INTERLEAVED: Bool = "off", Shader, Diagnostic, Set,
        "Emits each pixel export store right after its value (the old order) to compare pictures";
    GUESS_VERTEX_CONSTANT_TAIL: Bool = "on", Shader, KillSwitch, Number,
        "Extends a guessed vertex shader's trailing root constants through consecutive scalar inputs";
    LDS_BOUNDS: Bool = "off", Shader, Experimental, Number,
        "Bounds-checks shader LDS accesses (audit tracker #528; review by 2026-12-15)";
    LDS_FIRST_INIT: Bool = "on", Shader, KillSwitch, UnlessZero,
        "Lets thread zero initialize LDS even when EXEC masks it out (ported from foxhound, #22, expires 2026-12-16)";
    SHADER_WIDE_LOOP_EXITS: Bool = "on", Shader, KillSwitch, UnlessZero,
        "Retries split-wave compute loops with host-wave-uniform exits (ported from foxhound, #22, expires 2026-12-16)";
    SHADER_WATER_TILE_LIGHTING: Bool = "on", Shader, KillSwitch, UnlessZero,
        "Rewrites water tile allocation and lighting writers on wave32 hosts (ported from foxhound, #22, expires 2026-12-16)";
    NO_CONSOLE_FLOW: Bool = "off", Shader, KillSwitch, Number,
        "Uses the upstream lowering alone, never the console-flow lowering; part of the shader cache key";
    NO_ORDERED_ATOMICS: Bool = "off", Shader, KillSwitch, Number,
        "Pixel 64-bit image atomics at the own texel use the lock path instead of rasterizer-ordered views";
    PROVE_DESCRIPTOR_RELAYS: Bool = "on", Shader, KillSwitch, Number,
        "Carries a lockstep branch's mask proof through single-entry jumps when a descriptor dword has no host value";
    PROVE_MESH_SPILL_COPIES: Bool = "on", Shader, KillSwitch, Number,
        "Retries an unmade Wave64 mesh mask join after proving its spill arms copied one scalar dword (#11, remove 2026-12-08)";
    SHADER_LOOP_LIMIT: Int = "16384", Shader, Diagnostic, Value,
        "Iterations per entry before a translated loop stops and kills the lane; decimal or 0x hex; 0 or bad = 16384";
    SHADER_OPT: Int = "1024", Shader, Experimental, Value,
        "64 raw loads, 128 quad swaps, 512 LDS wave lockstep first, 1024 declared early depth (#23, #627, #745, review 12-15)";
    STALE_JOINS: Bool = "off", Shader, Experimental, Number,
        "Treats a join of an unknown descriptor dword with data or a mask as two variables sharing a register";
    TRACE_CONSOLE_FLOW: Bool = "off", Shader, Diagnostic, Set,
        "Prints one stderr line per program lowered with console flow and why, plus flow details";
    WARP: Bool = "off", Shader, Deprecated, Number,
        "Uses the D3D12 WARP software adapter instead of hardware (Windows host only)";

    // Diag
    UPSCALE_FRAMES: List = "unset", Diag, Diagnostic, Value,
        "Test input: `<in>,<out>`: kept frames for the ignored test that upscales them, and the folder for its pictures";
    BCPACK_CASES: String = "unset", Diag, Diagnostic, Value,
        "Test input: folder of packed BCn chunks with reference outputs for the ignored bcpack reference test";
    BCPACK_TABLES: String = "unset", Diag, Diagnostic, Value,
        "Test input: the format table file for the ignored bcpack reference test";
    CODE: String = "unset", Diag, Diagnostic, Value,
        "Tool input: path of a dumped code piece for the guess example";
    CONSOLE_DXC: String = "unset", Diag, Diagnostic, Value,
        "Test input: path to the console dxc; differential translation tests skip without it";
    CONTAINER: String = "unset", Diag, Diagnostic, Value,
        "Tool input: path of a shader container for the disasm and guess examples";
    DIFF_ONLY: String = "unset", Diag, Diagnostic, Value,
        "Test input: name of the one differential test case to run; unset runs all";
    DUMP_DXIL: String = "unset", Diag, Diagnostic, Value,
        "Test input: folder where wave32 tests write their DXIL containers for the Metal converter";
    DXC_DYLIB: String = "unset", Diag, Diagnostic, Value,
        "Tool input: path to libdxcompiler.dylib for the Metal demo and the --dxc tool; panics if unset";
    EXIT_CHILD: Bool = "off", Diag, Diagnostic, Set,
        "Test input: marks the child process of the thread-exit test, which then ends the other threads";
    IMPORTS: String = "unset", Diag, Diagnostic, Value,
        "Test input: path of a --list-imports dry run; checks that every served import has a signature";
    META: String = "unset", Diag, Diagnostic, Value,
        "Tool input: path of a dumped metadata piece for the guess example";
    PC_DXC: String = "unset", Diag, Diagnostic, Value,
        "Test input: path to the PC dxc.exe; default is dxc.exe next to dxil.dll";
    PIECE: String = "unset", Diag, Diagnostic, Value,
        "Tool input: path of a dumped code piece for the disasm example";
    PS: String = "unset", Diag, Diagnostic, Value,
        "Tool input: path of a pixel shader container for the pair example";
    REAL_VCRT: String = "unset", Diag, Diagnostic, Value,
        "Test input: path to the title's vcruntime140.dll for the real C++ exception test; skipped if unset";
    RECT: Bool = "off", Diag, Diagnostic, Set,
        "Tool input: the guess example translates with rectangle lists on";
    REF_PS: String = "unset", Diag, Diagnostic, Value,
        "Test input: path of a reference pixel shader DXIL that replaces the test's own";
    REF_VS: String = "unset", Diag, Diagnostic, Value,
        "Test input: path of a reference vertex shader DXIL; default is a stub vertex shader";
    SAVE_CHILD: String = "unset", Diag, Diagnostic, Value,
        "Test input: save root folder for the save crash-test child process";
    SAVE_OP: Enum = "unset", Diag, Diagnostic, Value,
        "Test input: crash-test child operation; update runs an update, any other value a delete";
    SAVE_STOP: Int = "unset", Diag, Diagnostic, Value,
        "Test input: step number at which the save crash-test child stops for good";
    SEMANTICS_REPORT: String = "unset", Diag, Diagnostic, Value,
        "Test input: file path where the semantics test writes its report";
    SHADER: String = "unset", Diag, Diagnostic, Value,
        "Tool input: path of a dumped shader whose first DXIL-part program the disasm example decodes";
    STAGE: Enum = "vs", Diag, Diagnostic, Value,
        "Tool input: stage for the guess example; ps = pixel, anything else = vertex";
    TEST_CLOCK_RATE: Float = "unset", Diag, Diagnostic, Value,
        "Test input: marks the clock test's child process and gives the clock rate it must see";
    TITLE_MESH_PAIRS: String = "unset", Diag, Diagnostic, Value,
        "Test input: file of mesh and pixel shader hash pairs to link-check; unset checks four built-in pairs", requires TITLE_SHADERS;
    TITLE_SHADERS: String = "unset", Diag, Diagnostic, Value,
        "Test input: folder of the title's shader containers (<stage>_<hash>.bin); unset skips the mesh link tests";
    UCRT_IMPORTS: String = "unset", Diag, Diagnostic, Value,
        "Test input: path to a dry-run import list; the test checks that every ucrt import in it is served";
    VS: String = "unset", Diag, Diagnostic, Value,
        "Tool input: path of a vertex shader container for the pair example";
    WAVE32: Bool = "off", Diag, Diagnostic, Set,
        "Tool input: the disasm example decodes the code piece as wave32";
    WRITE_DXIL: String = "unset", Diag, Diagnostic, Value,
        "Tool input: path where the baremetal-metal --demo binary writes the compiled DXIL test fixture";
    XMA_REFERENCE: String = "unset", Diag, Diagnostic, Value,
        "Test input: folder of mono/stereo XMA data with reference PCM decodes for the ignored decoder test";
    XMA_STREAMS: String = "unset", Diag, Diagnostic, Value,
        "Test input: folder of saved *.xma streams with *.ctx words for the ignored stream-walk test";
}

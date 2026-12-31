#!/bin/bash
# Runs the game natively (arm64, on the lifted title) and keeps a log you can attach to a tester report.
# Usage: tools/macos/run-native.sh [--hardware-rays] [--prepare] [--lift-only|--lift-state] [--headless] [--seconds N] [--console automatic|series-s|series-x] [--lifted DIR] [--relift] [game folder or .exe]
#        tools/macos/run-native.sh --settings
#   --hardware-rays       ray tracing on the graphics chip, with the settings tested together with it, at 1280x720
#                         scaled up to 1080p. For an M3 or newer with 16 GB or more (below 24 GB: a first test).
#                         A BAREMETAL_* variable you set yourself wins over the option's value.
#   --prepare             do not start the title: make the shaders ahead that earlier runs met, for the settings of
#                         this command line, so that later runs stop less. Can take an hour; Ctrl-C stops it, and
#                         the next call goes on from there.
#   --lift-only           do not start the title: make its lift if it is missing (see below), then end
#   --lift-state          say whether the lift is there (ready), needs only what a size changes (size) or all (whole)
#   --headless            no window; frames go to an offscreen layer
#   --seconds N, --seconds=N stop the run after N decimal seconds (default: run until you close it)
#   --console MODEL       override the saved console (Automatic lets the runtime choose)
#   --lifted DIR          use the lift in DIR (default: one per game build and baked settings, shared by checkouts)
#   --relift              run tools/macos/lift-all.sh before the run even when a lift exists (incremental)
# Without a lift, the run first lifts the title with tools/macos/lift-all.sh: about 40 minutes, once per game build.
# Another size starts from the lift that is there and takes about a minute. There is one folder for each set of
# BAREMETAL_OUTPUT/RENDER_SCALE/UPSCALER/NO_HANG_WATCHDOG/MAX_FRAME_DELTA/INTERFACE_PLANE values, which the lift bakes in.
# Below 24 GB of memory every start gets settings that save memory, and two traces for your report.
# From 24 to below 32 GB --hardware-rays gets some of them, and the traces.
# Extra BAREMETAL_* variables in your environment are passed through
# (see docs/native-host.md, "Bring-up diagnostics").
set -uo pipefail

if [[ "${1:-}" == --settings ]]; then
  [[ $# -eq 1 ]] || { echo "--settings takes no game path or launch options" >&2; exit 2; }
  exec /bin/bash "$(dirname "$0")/launcher-settings.sh"
fi

initial_directory="$PWD"
launch_args=("$@")
hardware_rays=""
prepare=""
lift_only=""
headless=()
seconds=0
console=""
lifted=""
relift=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --hardware-rays) hardware_rays=1; shift ;;
    --prepare) prepare=1; shift ;;
    --lift-only|--lift-state) lift_only="$1"; shift ;;
    --headless) headless=(--headless); shift ;;
    --seconds)
      [[ $# -ge 2 ]] || { echo "--seconds requires a non-negative decimal integer" >&2; exit 2; }
      seconds="$2"; shift 2 ;;
    --seconds=*) seconds="${1#--seconds=}"; shift ;;
    --console)
      [[ -n "${2:-}" && "$2" != -* ]] || { echo "--console requires a model" >&2; exit 2; }
      console="$2"; shift 2 ;;
    --console=) echo "--console requires a model" >&2; exit 2 ;;
    --console=*) console="${1#--console=}"; shift ;;
    --lifted)
      [[ -n "${2:-}" && "$2" != -* ]] || { echo "--lifted requires the folder of the lifted title" >&2; exit 2; }
      lifted="$2"
      [[ "$lifted" == /* ]] || lifted="$initial_directory/$lifted"
      shift 2 ;;
    --relift) relift=1; shift ;;
    -h|--help) sed -n 2,24p "$0"; exit 0 ;;
    *) break ;;
  esac
done
[[ "$seconds" =~ ^[0-9]+$ ]] || { echo "--seconds requires a non-negative decimal integer" >&2; exit 2; }
decimal_seconds=$((10#$seconds))
# Bash silently wraps overflowing integers, which could disable or shorten the timer.
[[ "$seconds" =~ ^0*$decimal_seconds$ ]] || { echo "--seconds exceeds the timer range" >&2; exit 2; }
[[ $# -le 1 ]] || { sed -n 2,24p "$0"; exit 2; }
script_dir=$(cd "$(dirname "$0")" && pwd) || exit 2
source "$script_dir/native-binary.sh"
# What the person (or the launcher) set, for the log. A restart from the settings panel inherits the first start's exports.
if [[ -z "${RUN_NATIVE_BY_HAND+x}" ]]; then
  RUN_NATIVE_BY_HAND=$(compgen -e | grep '^BAREMETAL_' | while read -r name; do printf ' %s=%s' "$name" "${!name}"; done | tr '\n' ' ')
  export RUN_NATIVE_BY_HAND
fi
# preset <what for> NAME=value ...: sets each value that the person has not set. The log's header shows what holds.
presets=()
preset() {
  local setting name line="$1:"
  shift
  for setting in "$@"; do
    name="${setting%%=*}"
    [[ -n "${!name+x}" ]] || export "$setting"
    line+=" $name=${!name}"
  done
  presets+=("$line")
}
settings_dir=$(launcher_settings_dir)

target="${1:-}"
if [[ $# -eq 0 ]]; then
  [[ ! -f "$settings_dir/GamePath" ]] || target=$(cat "$settings_dir/GamePath")
  [[ -n "$target" ]] || { echo "Choose a game folder with --settings or pass a game path." >&2; exit 2; }
fi
if [[ -d "$target" ]]; then
  exe=$(find "$target" -maxdepth 1 -iname 'game_*master.exe' | head -1)
  [[ -n "$exe" ]] || { echo "No compatible game executable found in $target"; exit 2; }
else
  exe="$target"
fi
[[ -f "$exe" ]] || { echo "Not a file: $exe"; exit 2; }
# Absolute before moving to the repo root, so a relative game path still works.
exe="$(cd "$(dirname "$exe")" && pwd)/$(basename "$exe")"
if [[ -d "$target" ]]; then
  target=$(cd "$target" && pwd) || exit 2
else
  target="$exe"
fi
# BAREMETAL_PROTECT_GAME_DIR: nothing here may write into that folder. The program locks itself, as it needs one lock for
# more than this; the steps before it run inside `fence`. The launcher looks for the variable's name in this file.
fence=()
if [[ -n "${BAREMETAL_PROTECT_GAME_DIR+x}" ]]; then
  if [[ ! -d "$BAREMETAL_PROTECT_GAME_DIR" ]] || ! protect=$(/bin/realpath "$BAREMETAL_PROTECT_GAME_DIR"); then
    echo "Not started: the game folder to protect is not there: $BAREMETAL_PROTECT_GAME_DIR" >&2
    exit 2
  fi
  export BAREMETAL_PROTECT_GAME_DIR="$protect"
  fence=(/usr/bin/sandbox-exec -D "GAME=$protect" -p '(version 1)(allow default)(deny file-write* (subpath (param "GAME")))')
fi
cd "$script_dir/../.." || exit 2

ram_bytes=$(sysctl -n hw.memsize 2>/dev/null) || ram_bytes=0
[[ "$ram_bytes" =~ ^[0-9]+$ ]] || ram_bytes=0
# The program pretends the same (docs/switches.md).
[[ ! "${BAREMETAL_PRETEND_MEMORY_GB:-}" =~ ^[1-9][0-9]{0,2}$ ]] || ram_bytes=$((BAREMETAL_PRETEND_MEMORY_GB * 1073741824))
ram_gb=$((ram_bytes / 1073741824))
if [[ -z "$console" && -f "$settings_dir/Console" ]]; then
  saved_console=$(cat "$settings_dir/Console")
  case "$saved_console" in series-s|series-x) console="$saved_console" ;; esac
fi
console="${console:-automatic}"
forced_console=""
# Match the runtime's explicit Series X policy (#770).
if [[ "$console" == series-x && "${BAREMETAL_ALLOW_SERIES_X_LOW_MEMORY:-0}" != 1 ]] &&
    (( ram_bytes < 24 * 1073741824 )); then
  console=series-s
  forced_console="console=series-s (forced: ${ram_gb} GB)"
  if (( ram_bytes == 0 )); then
    forced_console="console=series-s (forced: physical memory unavailable)"
  fi
fi
if (( ram_bytes < 24 * 1073741824 )); then
  # With STREAM_SQUEEZE_FLOOR_MB, which the option sets below, a lower limit keeps the picture sharp.
  small_texture_budget=3584
  [[ -z "$hardware_rays" ]] || small_texture_budget=2400
  settings=(
    # The title's own memory: a smaller streaming pool, and its pools in pieces of 8 MiB, of which only the used ones count.
    # The streaming pool grows by up to 256 MB more by itself when the title gets stuck in it, as in its fade to the map.
    # GO_ON: after a jump the title would end itself when nothing in the pool can make room; it waits instead.
    BAREMETAL_STREAM_POOL_MB=2000 BAREMETAL_STREAM_POOL_GO_ON=1
    BAREMETAL_POOL_CHUNKS=3 BAREMETAL_TABLE_PAGES=1 BAREMETAL_OWN_RANGE=1
    # By itself the program names title memory to the GPU as one set only from 48 GB on.
    BAREMETAL_METAL_RESIDENCY_SETS=pool
    # Textures: only the levels that are shown, under a limit. Below 3,500 MiB a plain start would throw away what is on the screen.
    BAREMETAL_COVERED_LEVELS=1 BAREMETAL_SHOWN_LEVELS=1 BAREMETAL_UNSEEN_WAITS=1 BAREMETAL_METAL_TEXTURE_BUDGET_MB=$small_texture_budget
    # These belong to the levels: a table entry keeps what the GPU still reads through it.
    BAREMETAL_TEXELS_STAY=1 BAREMETAL_LOADED_ENTRIES=1 BAREMETAL_GROWN_RESIDENT=1 BAREMETAL_LOADED_RESIDENT=1
    # What nothing uses any more goes back.
    BAREMETAL_VIEWS_RECLAIM=1 BAREMETAL_MALLOC_FLUSH_S=2 BAREMETAL_LOST_WRAPS=1 BAREMETAL_TARGETS_LET_GO=60
    # For the tester's report: the time of every picture. BAREMETAL_TRACE_MEMORY=30 adds memory by kind, but each line is a
    # stutter of 0.1 to 0.2 s, so only when a report asks for it.
    BAREMETAL_TRACE_FRAME_TIME=3
  )
  preset "below 24 GB" "${settings[@]}"
fi
if [[ -n "$hardware_rays" ]]; then
  chip=$(sysctl -n machdep.cpu.brand_string 2>/dev/null) || chip="unknown chip"
  # M1 and M2 trace Metal's structures in software, and the runtime does not check for it.
  if ! [[ "$chip" =~ ^Apple\ M([0-9]+) && "${BASH_REMATCH[1]}" -ge 3 ]] || (( ram_bytes < 16 * 1073741824 )); then
    echo "--hardware-rays needs an M3 or newer with at least 16 GB of memory. This Mac: $chip, ${ram_gb} GB. Run without the option." >&2
    exit 2
  fi
  texture_budget=8192
  # The program took 19 to 20.5 GB on Series X, on the only Mac tried (48 GB). Below 32 GB: half the limit, which is
  # still what the tested scenes held.
  if (( ram_bytes < 24 * 1073741824 )); then
    echo "Warning: with ${ram_gb} GB of memory this is a first test. The title needs more than such a Mac has free: expect swapping and stutters, and close other programs." >&2
  elif (( ram_bytes < 32 * 1073741824 )); then
    texture_budget=4096
    echo "Warning: with ${ram_gb} GB of memory the Mac may swap, and the picture may stutter. 32 GB or more is better for --hardware-rays." >&2
  fi
  # Tested together on an M5 Pro with 48 GB. docs/switches.md says what each one does.
  settings=(
    # The size, and the title's own upscaler. The lift bakes these in, so they are set before it is looked up.
    BAREMETAL_OUTPUT=1920x1080 BAREMETAL_RENDER_SCALE=0.6667 BAREMETAL_UPSCALER=6
    # Series X: that upscaler goes straight to 1080p as on Series S, not to 720p and then stretched. Not in the lift.
    BAREMETAL_UPSCALE_TO_OUTPUT=1
    # Rays. Metal's structures need title memory's residency set too, which is on by itself only from 48 GB.
    BAREMETAL_METAL_RT=1 BAREMETAL_RAY_QUERIES=1 BAREMETAL_METAL_RESIDENCY_SETS=1
    BAREMETAL_BVH_BUILDER=1 BAREMETAL_BVH_BRANCH=1 BAREMETAL_BVH_SKIP=2 BAREMETAL_HIT_SKIP=1
    BAREMETAL_METAL_RT_TOP_REFIT=12
    # The structures of moving objects are updated in place. That made the GPU hang once; its two causes have their cures
    # here (ONE_ADDRESS and METAL_RT_ZERO_TINY). REFIT_BUNCH: full builds in every fourth picture only.
    BAREMETAL_METAL_RT_REFIT=1 BAREMETAL_METAL_RT_REFIT_BUNCH=1 BAREMETAL_METAL_RT_ZERO_TINY=1
    # Old structures go, and are built again when a ray needs them: else they grow until the GPU's memory is full (#1152).
    # The same with views that nothing names any more: without it their table held 511 MiB after 15 minutes.
    BAREMETAL_METAL_RT_LET_GO=1 BAREMETAL_VIEWS_RECLAIM=1
    # Title memory the GPU sees at one address only: at two it read old data (dark shade, missing far trees).
    BAREMETAL_ONE_ADDRESS=1 BAREMETAL_OWN_RANGE=1
    # Textures. The first three belong together: they keep only the levels that are shown, under a limit.
    BAREMETAL_COVERED_LEVELS=1 BAREMETAL_SHOWN_LEVELS=1 BAREMETAL_METAL_TEXTURE_BUDGET_MB=$texture_budget
    BAREMETAL_UNSEEN_WAITS=1
    BAREMETAL_TEXTURE_AT_USE=1 BAREMETAL_TEXTURE_AT_USE_FAST=2
    # A table entry keeps what the GPU still reads through it: else things are black or missing for one picture.
    BAREMETAL_TEXELS_STAY=1 BAREMETAL_LOADED_ENTRIES=1 BAREMETAL_GROWN_RESIDENT=1 BAREMETAL_LOADED_RESIDENT=1 BAREMETAL_LOADED_BATCH=1
    # A texture made while the views are taken comes before its view: else it was never made (the small letters of the menus).
    BAREMETAL_CREATIONS_FIRST=1
    # A film's picture is read again before each submission: else it stood still or was plain green.
    BAREMETAL_FILMS_EACH_SUBMISSION=1
    # Thin cables as whole lines: at 720 lines they fall apart into dashes.
    BAREMETAL_WHOLE_WIRES=1
    # Shaders. SHADER_OPT_B needs COMPUTE_BARRIER_AFTER=1.
    BAREMETAL_CONSOLE_PIPELINES=0 BAREMETAL_SHADER_OPT=1201689600 BAREMETAL_SHADER_OPT_B=729096
    BAREMETAL_GRAPHICS_BUDGET_MS=10 BAREMETAL_COMPUTE_AHEAD=5
    # The first start makes the programs before the title, from the player's own copy, once: else the picture stands still for
    # seconds whenever something new comes into view. Esc skips it, and the next start goes on. 0 turns it off.
    BAREMETAL_FIRST_DRIVE=1
    # The GPU's order of work.
    BAREMETAL_COMPUTE_BARRIER_AFTER=1 BAREMETAL_FAST_ORDER=1 BAREMETAL_VALUE_EVENTS=1 BAREMETAL_TITLE_ASYNC=0
    BAREMETAL_LIGHT_LAYERS=1
    # The CPU's work for a frame.
    BAREMETAL_ENCODE_THREAD=1 BAREMETAL_ENCODE_DRAWS=1 BAREMETAL_FRAME_PACE_TARGET=24 BAREMETAL_TITLE_QOS=fixed
    BAREMETAL_SLOT_RUNS=1 BAREMETAL_SLOT_VIEWS=1 BAREMETAL_SLOT_COPIES=1 BAREMETAL_SPAN_INDEX=1 BAREMETAL_TYPED_ONCE=1 BAREMETAL_SMALL_CUTS=1 BAREMETAL_TWIN_BITS=1
    BAREMETAL_SYNC_NAMED_THREADS=4 BAREMETAL_TABLE_PAGES=1
    # Whole passes on the encode thread; lists in place of walks for memory that is gone and for placed textures.
    BAREMETAL_ENCODE_PASSES=1 BAREMETAL_RESIDENCY_DEAD_LIST=1 BAREMETAL_PLACED_INDEX=1
    # Textures that go leave the lists of probes in one walk, not one each: the lists grow for as long as one plays.
    BAREMETAL_KEY_LISTS=1
    # A film's texture is looked at with one read of its last page, not hashed.
    BAREMETAL_FILMS_FAST_LOOK=1
    # The sound clock keeps its beat, and the title's mixer goes ahead of its other jobs: else the sound is choppy.
    BAREMETAL_SOUND_THREADS=2
    # Made pictures on a queue of their own. Without frame generation it does nothing.
    BAREMETAL_PRESENT_BESIDE=2
    # The screen: a picture waits for the next refresh, so none is torn. The controls answer about 16 ms later.
    BAREMETAL_DISPLAY_SYNC=1
  )
  # The sun's shadow for one pixel of each pair, by the title's own means. Below 24 GB not driven yet.
  (( ram_bytes < 24 * 1073741824 )) || settings+=(BAREMETAL_SUN_SHADOW_CHECKER=1)
  # Slots stay as a submission read them while the title maps pages. Fewer slow pictures when driving: over 100 ms 5 a minute,
  # not 22, with 16 GB; over 66 ms a quarter fewer with 48 GB.
  settings+=(BAREMETAL_COVER_HOLD=1)
  if (( ram_bytes >= 24 * 1073741824 )); then
    # The map's fade over the whole screen, not half; slots stay read over a submission; a clear is done by the pass that
    # draws next; blank textures share one. Below 24 GB not yet: no drive had them together with the pools in pieces.
    settings+=(BAREMETAL_VERTEX_STRIDE=1 BAREMETAL_KEEP_COVER=1 BAREMETAL_RENDER_FOLD_CLEARS=1 BAREMETAL_BLANK_SHARE=1)
    # The title's own upscaler in two passes: the same picture, 1.4 ms less at 4K. With FSR 4 it does not run at all.
    settings+=(BAREMETAL_SPLIT_TAPS=1)
  else
    # Below 24 GB: SLOT_RUNS and what hangs on it act over the pools in pieces too. SLOT_PIECES=0 turns all of it off again.
    settings+=(BAREMETAL_SLOT_PIECES=1)
    settings+=(BAREMETAL_BLANK_SHARE=1) # as from 24 GB on
    # Texture levels keep 256 MB while the title takes them away in a full pool: else roads lose their detail for minutes.
    # They go there bit by bit, the least important first: else a wall in front of a player who stands still blurs again and again.
    settings+=(BAREMETAL_STREAM_SQUEEZE_FLOOR_MB=256 BAREMETAL_STREAM_SQUEEZE_STEP_MB=64)
    # More that goes back when nothing uses it, and guest stacks in pages of their own.
    settings+=(BAREMETAL_FOLLOW_TRIM=1 BAREMETAL_METAL_RT_ROOMS_GO=1 BAREMETAL_FRESH_PAGES=1)
    # After a slow picture the updates in place stop for 5 s at first, not for 60.
    settings+=(BAREMETAL_METAL_RT_REFIT_PAUSE=grow)
    settings+=(BAREMETAL_MIRROR_INDEX_TRIM=1) # that index stays as small as its cache
  fi
  # From 24 to below 32 GB: what nothing uses any more goes back and guest stacks get pages of their own, as on smaller
  # Macs, and the same trace for the tester's report. The pools stay whole and full size: a smaller one costs time.
  # shortcut: LOST_WRAPS leaves the entries that SLOT_RUNS wrote; more goes back once it knows them.
  if (( ram_bytes >= 24 * 1073741824 && ram_bytes < 32 * 1073741824 )); then
    settings+=(BAREMETAL_LOST_WRAPS=1 BAREMETAL_TARGETS_LET_GO=60 BAREMETAL_MALLOC_FLUSH_S=2
      BAREMETAL_FOLLOW_TRIM=1 BAREMETAL_METAL_RT_ROOMS_GO=1 BAREMETAL_FRESH_PAGES=1 BAREMETAL_MIRROR_INDEX_TRIM=1
      BAREMETAL_TRACE_FRAME_TIME=3)
  fi
  preset "--hardware-rays" "${settings[@]}"
fi
# Frame generation reads the depth and motion of that form of the title's upscaler, with Series X too. ROAD_EDGE
# counts only where MetalFX makes the pictures (PRESENT_MORE_METALFX=1): no seam at their edges at speed.
[[ "${BAREMETAL_PRESENT_INTERPOLATION:-}" != scene ]] || preset "frame generation" BAREMETAL_UPSCALE_TO_OUTPUT=1 BAREMETAL_PRESENT_ROAD_EDGE=1
# Most 2D parts of the title have fixed sizes, made for 3840x2160: below that the map, the menus and the hints come out twice too
# large. A plane of their own of that size mends it. The lift bakes it in, so it is set before the lift is looked up; at
# 3840x2160 nothing changes. Series S has the plane already (see below). Automatic from 32 GB on may be either console:
# on Series S the patch writes what is there anyway.
output=$(lift_settings | sed -n 's/^BAREMETAL_OUTPUT=//p')
if [[ -n "$output" && "$output" != 3840x2160 ]] &&
    { [[ "$console" == series-x ]] || { [[ "$console" == automatic ]] && (( ram_bytes >= 32 * 1073741824 )); }; }; then
  preset "Series X below 4K" BAREMETAL_INTERFACE_PLANE=1
fi
if [[ "$lift_only" == --lift-state ]]; then
  lift=$(default_lift_dir "$exe") || exit 2
  state=whole
  for other in "${lift%-*}"-????????; do [[ ! -f "$other/.inputs" ]] || state=size; done
  [[ ! -f "$lift/.inputs" ]] || state=ready
  echo "$state"
  exit 0
fi
bin=$(native_binary) || exit 2
[[ -x "$bin" ]] || { echo "baremetal is not executable at $bin: run tools/macos/native-setup.sh first"; exit 2; }
if [[ -n "$prepare" ]]; then
  echo "Making the shaders ahead that earlier runs met. This can take an hour. Ctrl-C stops it; the next call goes on."
  export BAREMETAL_GAME_DIR="${BAREMETAL_GAME_DIR:-$(dirname "$exe")}" # BAREMETAL_FIRST_DRIVE reads the shaders there
  exec ${fence[@]+"${fence[@]}"} nice -n 15 "$bin" translate --cache --pipelines
fi
lift="${lifted:-${BAREMETAL_LIFT_DIR:-}}"
if [[ -z "$lift" ]]; then
  lift=$(default_lift_dir "$exe") || { echo "Cannot hash $exe to find its lift" >&2; exit 2; }
  mkdir -p "$(lift_root)" || exit 1
  # A new key starts from a finished lift of the same game build with other settings (another size
  # changes 3 of its units), or from this checkout's lift of the old layout: the newest, cloned (APFS: no
  # copy, the original stays as it is). lift-all.sh then relifts the clone for these settings:
  # only what they change is compiled again.
  legacy=$(checkout_lift_dir "$PWD")
  from=""
  if [[ -f "$legacy/.inputs" ]]; then from=$legacy; fi
  for other in "${lift%-*}"-????????; do
    if [[ -f "$other/.inputs" && ( -z "$from" || "$other/.inputs" -nt "$from/.inputs" ) ]]; then from=$other; fi
  done
  # The clone drops the old stamp first: lift-all.sh removes it only after its builds, so an
  # interrupted migration would otherwise leave a folder that looks lifted for these settings.
  # perl's rename(2) fails if another run's migration got there first (mv would move into it).
  if [[ ! -e "$lift" && -n "$from" ]] && clone=$(mktemp -d "$lift.XXXXXX"); then
    if /bin/cp -c -pR "$from/." "$clone/" 2>/dev/null && rm -f "$clone/.inputs" "$clone/.settings" &&
        /usr/bin/perl -e 'rename($ARGV[0], $ARGV[1]) or exit 1' "$clone" "$lift"; then
      if [[ "$from" == "$legacy" ]]; then echo "Starting from this checkout's earlier lift in $legacy"
      else echo "Starting from the lift with other settings in $from"; fi
      relift=1
    else
      rm -rf "$clone"
    fi
  fi
fi
# lift-all.sh writes .inputs last, after every image linked.
if (( relift )) || [[ ! -f "$lift/.inputs" ]]; then
  # .compiler: objects from an earlier lift (or a migrated one) are there to reuse.
  if [[ -f "$lift/.inputs" || -f "$lift/.compiler" ]]; then
    echo "Updating the lifted title in $lift"
  else
    echo "Lifting the title for the arm64 host into $lift"
    echo "This takes about 40 minutes, once per game build. Later runs reuse the lift."
  fi
  warn_unknown_title "$exe" >&2
  # Warnings of our own code would bury an error; cargo builds the same without them.
  CARGO_BUILD_WARNINGS=${CARGO_BUILD_WARNINGS:-allow} ${fence[@]+"${fence[@]}"} nice -n 15 /bin/bash tools/macos/lift-all.sh "$(dirname "$exe")" "$lift" ||
    { echo "The lift failed: see the output above. Run again to continue (the lift is incremental)." >&2; exit 1; }
fi
if [[ -n "$lift_only" ]]; then
  echo "The lift is ready in $lift"
  exit 0
fi
export BAREMETAL_LIFT_DIR="$lift"
# The lift bakes these switches in; a run that asks for others runs slower or looks wrong (#7).
# Only a folder chosen with --lifted or BAREMETAL_LIFT_DIR can differ: the default is keyed by them.
# A warning, not a refusal: the launcher runs its quality presets on its own lift folder.
lift_warning=""
if [[ ! -f "$lift/.settings" ]]; then
  lift_warning="the lift in $lift does not record its baked settings (lifted before they were recorded). Run with --relift to check and record them."
elif [[ $(cat "$lift/.settings") != "$(lift_settings)" ]]; then
  lift_warning="the lift in $lift was made with $(paste -sd' ' "$lift/.settings"), but this run asks for $(lift_settings | paste -sd' ' -). It runs slower or looks wrong: run with --relift to lift it again for these settings, or use the same settings."
fi
[[ -z "$lift_warning" ]] || echo "Warning: $lift_warning" >&2
# Series S draws the map, the money and the texts on a plane of their own, in colours already multiplied. Only the program
# is told: with the switch in this shell the lift would be made again, for a patch that only Series X needs.
interface_plane=()
if [[ -z "${BAREMETAL_INTERFACE_PLANE+x}" ]] &&
    { [[ "$console" == series-s ]] || { [[ "$console" == automatic ]] && (( ram_bytes < 32 * 1073741824 )); }; }; then
  interface_plane=(env BAREMETAL_INTERFACE_PLANE=1)
  presets+=("Series S: BAREMETAL_INTERFACE_PLANE=1")
fi
app_bin=$(${fence[@]+"${fence[@]}"} /bin/bash -c 'source "$1" && stage_native_bundle "$2"' bash "$script_dir/native-binary.sh" "$bin") || { echo "Failed to stage Game Mode bundle for $bin" >&2; exit 1; }

mkdir -p runs || exit 1
run_dir=$(mktemp -d "runs/$(date +%Y%m%d-%H%M%S)-XXXXXX") || exit 1
log="$run_dir/baremetal.log"
# Persist an explicit valid launch path. Reading the saved path never rewrites it.
if [[ $# -eq 1 ]]; then
  remember_game_path "$target" || echo "Could not remember the game path." >&2
fi
{
  echo "# $(sw_vers -productName) $(sw_vers -productVersion), $(sysctl -n machdep.cpu.brand_string), ${ram_gb} GB, console=${console}"
  [[ -z "$forced_console" ]] || echo "# $forced_console"
  [[ -z "$RUN_NATIVE_BY_HAND" ]] || echo "# set by hand:$RUN_NATIVE_BY_HAND"
  for line in ${presets[@]+"${presets[@]}"}; do echo "# $line"; done
  echo "# commit $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
  echo "# arm64, lifted title in $lift"
  [[ -z "$lift_warning" ]] || echo "# warning: $lift_warning"
} > "$log"

# Native loads can outlast the console watchdog; an explicit 0 keeps it enabled.
export BAREMETAL_NO_HANG_WATCHDOG="${BAREMETAL_NO_HANG_WATCHDOG:-1}"
export BAREMETAL_GUESS_GRAPHICS="${BAREMETAL_GUESS_GRAPHICS:-1}"
# A run with nobody at the keys (--seconds or --headless) presses Enter (the pad's A) every 2 s from 4 s to 80 s
# unless BAREMETAL_KEYS is set. With a person there, such presses could skip the first film.
if [[ -z "${BAREMETAL_KEYS+x}" ]] && (( decimal_seconds > 0 || ${#headless[@]} )); then
  export BAREMETAL_KEYS="$(seq 4 2 80 | sed 's/$/:Enter/' | paste -sd, -)"
fi
export BAREMETAL_SETTINGS_SCRIPT="$PWD/tools/macos/launcher-settings.sh"
export BAREMETAL_SETTINGS_BINARY="$bin"
export BAREMETAL_SETTINGS_ICON_PATH="$settings_dir/AppIcon.icns"
export BAREMETAL_SETTINGS_HUD_PATH="$settings_dir/StatsHUD"
export BAREMETAL_SETTINGS_WINDOW_FRAME_PATH="$settings_dir/RememberWindowFrame"
export BAREMETAL_SETTINGS_RESTART_PATH="$PWD/$run_dir/restart-requested"
export BAREMETAL_SETTINGS_WINDOW_MODE=windowed
if [[ -z "${headless[0]:-}" && -f "$settings_dir/WindowMode" &&
      $(cat "$settings_dir/WindowMode") == fullscreen ]]; then
  export BAREMETAL_SETTINGS_WINDOW_MODE=fullscreen
fi
echo "Running $exe (console=$console)"
echo "Log: $log"

# A program of before the variable does not lock itself: it stays inside the fence.
if grep -aqF BAREMETAL_PROTECT_GAME_DIR "$app_bin"; then fence=(); fi
${fence[@]+"${fence[@]}"} ${interface_plane[@]+"${interface_plane[@]}"} "$app_bin" run --execute --console "$console" ${headless[@]+"${headless[@]}"} --unimplemented zero "$exe" >> "$log" 2>&1 &
pid=$!
timer=""
if (( decimal_seconds > 0 )); then
  # The marker tells run-summary.sh that the limit, not a crash, ended the run.
  ( sleep "$decimal_seconds" && { echo "# stopped by --seconds" >> "$log"; kill "$pid" 2>/dev/null; } ) &
  timer=$!
fi
# A background job ignores Ctrl-C in a script, so pass it on: stop the game, its
# children (a restarted game) and the timer, or they outlive the script.
stop_timer() {
  [[ -z "$timer" ]] || { pkill -P "$timer" 2>/dev/null; kill "$timer" 2>/dev/null; }
}
trap 'pkill -P "$pid" 2>/dev/null; kill "$pid" 2>/dev/null; stop_timer; wait "$pid"; echo; echo "Stopped. Log: $log"; exit 130' INT TERM
wait "$pid"
rc=$?
# For run-summary.sh: a host crash (139) writes no log line of its own.
echo "# exit code $rc" >> "$log"
stop_timer
if [[ "$rc" == 0 && -f "$BAREMETAL_SETTINGS_RESTART_PATH" ]]; then
  cd "$initial_directory" || exit 1
  exec /bin/bash "$script_dir/run-native.sh" ${launch_args[@]+"${launch_args[@]}"}
fi

echo
echo "Exit code $rc. Last lines of the log:"
sed 's/\x1b\[[0-9;]*m//g' "$log" | tail -15 | cut -c1-200
echo
echo "To report: open a Tester report issue and attach $log"
exit "$rc"

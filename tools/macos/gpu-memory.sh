#!/bin/bash
# Samples the GPU driver's own memory figures next to the system's wired memory, one TSV line per
# sample, to see what a run keeps resident (#8). The driver's "In use system memory" is what the
# command buffers in flight have made resident; on a 16 GB Mac, wired memory follows it within
# about 1 GB, and it falls to a few hundred MiB when the GPU is idle.
#
# Usage: tools/macos/gpu-memory.sh [--interval SECONDS] [--count N] [--while PID] [--detach] > gpu-memory.tsv
#   --interval  seconds between samples (default 2)
#   --count     stop after N samples (default: until interrupted)
#   --while     stop when that process has exited. One live process id: a value that is empty,
#               not a number, or not running is refused with one diagnostic, the sampler takes a
#               single sample and exits (a bad id silently produced nothing in both #196 protocol
#               runs). Start the sampler after the game process exists:
#                 pid=$(pgrep -n baremetal) && tools/macos/gpu-memory.sh --interval 5 --while "$pid" > gpu-memory.tsv
#   --detach    orphan the sampler from the launching shell, so its exit, its harness's child
#               cleanup or a hangup cannot stop the series (the --while TSV died with its parent
#               shell in both #196 protocol runs). Redirect to a file, not a pipe: the output
#               outlives the shell that launched this.
# Columns: time, alloc_mib (driver "Alloc system memory"), in_use_mib ("In use system memory"),
#   wired_mib (vm_stat "Pages wired down").
# Tests: GPU_MEMORY_IOREG and GPU_MEMORY_VM_STAT name files that stand in for ioreg and vm_stat
#   output; GPU_MEMORY_DETACHED marks the copy that --detach re-launched. Run tools/macos/tests/gpu-memory.sh.
#   Check the sampler with pgrep -f gpu-memory.sh: bare "gpu-memory" also matches Chrome's --enable-gpu-memory-buffer helpers.
set -u
interval=2 count=0 watch="" detach=0
args=("$@")
while [ $# -gt 0 ]; do
  case "$1" in
    --interval) interval=$2; shift 2 ;;
    --count) count=$2; shift 2 ;;
    --while) watch=$2; shift 2 ;;
    --detach) detach=1; shift ;;
    -h|--help) sed -n '2,23p' "$0"; exit 0 ;;
    *) echo "gpu-memory.sh: unknown argument $1" >&2; exit 2 ;;
  esac
done

# --detach re-launches one orphaned copy of this script and returns: the subshell exits at once,
# so the copy is adopted by launchd, out of the launching shell's process tree and its job table
# (nohup holds off hangups). Its stdout is the caller's redirect, which must be a file. The
# arguments are kept from before the parse loop shifted them away.
if [ "$detach" = 1 ] && [ -z "${GPU_MEMORY_DETACHED:-}" ]; then
  GPU_MEMORY_DETACHED=1 nohup /bin/bash "$0" "${args[@]}" < /dev/null &
  exit 0
fi

# A --while that cannot name one live process says so once, and the series becomes one sample:
# the alternative (silence) is how both #196 protocol runs lost their driver-side series.
if [ -n "$watch" ]; then
  case $watch in
    ''|*[!0-9]*) live=0 ;;
    *) kill -0 "$watch" 2>/dev/null && live=1 || live=0 ;;
  esac
  if [ "$live" = 0 ]; then
    echo "gpu-memory.sh: --while wants one live process id; '$watch' is empty, not a number or not running." >&2
    echo "  taking one sample and exiting; to watch the game, start after it is up:" >&2
    echo "  pid=\$(pgrep -n baremetal) && tools/macos/gpu-memory.sh --interval 5 --while \"\$pid\" > gpu-memory.tsv" >&2
    watch=""
    [ "$count" = 0 ] && count=1
  fi
fi

ioreg_text() {
  if [ -n "${GPU_MEMORY_IOREG:-}" ]; then cat "$GPU_MEMORY_IOREG"; else ioreg -r -d 1 -w 0 -c IOAccelerator; fi
}
vm_text() {
  if [ -n "${GPU_MEMORY_VM_STAT:-}" ]; then cat "$GPU_MEMORY_VM_STAT"; else vm_stat; fi
}
# The value of one PerformanceStatistics key, in MiB (empty when the driver doesn't report it).
stat_mib() {
  printf '%s\n' "$1" | grep -oE "\"$2\"=[0-9]+" | head -1 | cut -d= -f2 | awk '{ printf "%d", $1 / 1048576 }'
}

echo -e "time\talloc_mib\tin_use_mib\twired_mib"
n=0
while :; do
  [ -n "$watch" ] && ! kill -0 "$watch" 2>/dev/null && break
  stats=$(ioreg_text | grep -oE '"PerformanceStatistics" = \{[^}]*\}' | head -1)
  vm=$(vm_text)
  page=$(printf '%s\n' "$vm" | grep -oE 'page size of [0-9]+' | grep -oE '[0-9]+$')
  wired=$(printf '%s\n' "$vm" | awk -v p="${page:-16384}" '/Pages wired down/ { gsub("\\.", "", $4); printf "%d", $4 * p / 1048576 }')
  echo -e "$(date +%H:%M:%S)\t$(stat_mib "$stats" 'Alloc system memory')\t$(stat_mib "$stats" 'In use system memory')\t$wired"
  n=$((n + 1))
  [ "$count" -gt 0 ] && [ "$n" -ge "$count" ] && break
  sleep "$interval"
done

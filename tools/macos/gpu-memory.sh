#!/bin/bash
# Samples the GPU driver's own memory figures next to the system's wired memory, one TSV line per
# sample, to see what a run keeps resident (#8). The driver's "In use system memory" is what the
# command buffers in flight have made resident; on a 16 GB Mac, wired memory follows it within
# about 1 GB, and it falls to a few hundred MiB when the GPU is idle.
#
# Usage: tools/macos/gpu-memory.sh [--interval SECONDS] [--count N] [--while PID] > gpu-memory.tsv
#   --interval  seconds between samples (default 2)
#   --count     stop after N samples (default: until interrupted)
#   --while     stop when that process has exited
# Columns: time, alloc_mib (driver "Alloc system memory"), in_use_mib ("In use system memory"),
#   wired_mib (vm_stat "Pages wired down").
# Tests: GPU_MEMORY_IOREG and GPU_MEMORY_VM_STAT name files that stand in for ioreg and vm_stat output.
set -u
interval=2 count=0 watch=""
while [ $# -gt 0 ]; do
  case "$1" in
    --interval) interval=$2; shift 2 ;;
    --count) count=$2; shift 2 ;;
    --while) watch=$2; shift 2 ;;
    -h|--help) sed -n '2,13p' "$0"; exit 0 ;;
    *) echo "gpu-memory.sh: unknown argument $1" >&2; exit 2 ;;
  esac
done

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

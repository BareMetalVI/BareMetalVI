#!/bin/bash
# gpu-memory.sh reads the driver's memory figures and the wired pages from stand-in ioreg and
# vm_stat output, and checks the sampler's two hardening rules (#196): a --while that names no
# live process says so and still takes one sample, and --detach writes the caller's file from
# outside the launching shell's process tree. Run: /bin/bash tools/macos/tests/gpu-memory.sh
set -eu
scripts=$(cd "$(dirname "$0")/.." && pwd)
dir=$(mktemp -d "${TMPDIR:-/tmp}/gpu memory.XXXXXX")
trap 'rm -rf "$dir"' EXIT
cat > "$dir/ioreg" <<'TXT'
+-o AGXAcceleratorG13X  <class AGXAcceleratorG13X>
    "PerformanceStatistics" = {"In use system memory (driver)"=0,"Alloc system memory"=2147483648,"Allocated PB Size"=55836672,"In use system memory"=1073741824}
TXT
cat > "$dir/vm_stat" <<'TXT'
Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                                5000.
Pages wired down:                        131072.
TXT

# One sample, its columns parsed out of the stand-in driver output.
out=$(GPU_MEMORY_IOREG="$dir/ioreg" GPU_MEMORY_VM_STAT="$dir/vm_stat" /bin/bash "$scripts/gpu-memory.sh" --count 1 --interval 0)
row=$(printf '%s\n' "$out" | sed -n 2p | cut -f2-)
[ "$row" = "$(printf '2048\t1024\t2048')" ] || { echo "FAIL: got '$row'"; echo "$out"; exit 1; }
[ "$(printf '%s\n' "$out" | head -1)" = "$(printf 'time\talloc_mib\tin_use_mib\twired_mib')" ] || { echo "FAIL: header"; exit 1; }

# A --while that names no live process says so once and still takes a single sample, instead of
# silently producing nothing (#196: both protocol runs lost their driver-side series to a bad id).
err=$(mktemp "$dir/err.XXXX")
out=$(GPU_MEMORY_IOREG="$dir/ioreg" GPU_MEMORY_VM_STAT="$dir/vm_stat" /bin/bash "$scripts/gpu-memory.sh" --while 999999999 2> "$err")
[ "$(printf '%s\n' "$out" | grep -c .)" = 2 ] || { echo "FAIL: a bad --while should take one sample"; echo "$out"; exit 1; }
grep -q "wants one live process id" "$err" || { echo "FAIL: no diagnostic for a bad --while"; cat "$err"; exit 1; }
out=$(GPU_MEMORY_IOREG="$dir/ioreg" GPU_MEMORY_VM_STAT="$dir/vm_stat" /bin/bash "$scripts/gpu-memory.sh" --while not-a-pid 2> "$err")
[ "$(printf '%s\n' "$out" | grep -c .)" = 2 ] || { echo "FAIL: a non-number --while should take one sample"; echo "$out"; exit 1; }
grep -q "wants one live process id" "$err" || { echo "FAIL: no diagnostic for a non-number --while"; cat "$err"; exit 1; }

# A live --while samples on until --count stops it: this shell is the watched process.
out=$(GPU_MEMORY_IOREG="$dir/ioreg" GPU_MEMORY_VM_STAT="$dir/vm_stat" /bin/bash "$scripts/gpu-memory.sh" --while $$ --count 2 --interval 0)
[ "$(printf '%s\n' "$out" | grep -c .)" = 3 ] || { echo "FAIL: a live --while should sample on"; echo "$out"; exit 1; }

# --detach returns at once and the orphaned copy writes the caller's file on its own (#196: the
# TSV died with its launching shell in both protocol runs).
tsv=$(mktemp "$dir/tsv.XXXX")
GPU_MEMORY_IOREG="$dir/ioreg" GPU_MEMORY_VM_STAT="$dir/vm_stat" /bin/bash "$scripts/gpu-memory.sh" --detach --count 2 --interval 0 > "$tsv"
for _ in $(seq 100); do
  [ "$(grep -c . "$tsv")" = 3 ] && break
  sleep 0.05
done
[ "$(grep -c . "$tsv")" = 3 ] || { echo "FAIL: the detached copy did not write the series"; cat "$tsv"; exit 1; }

echo "gpu-memory ok"

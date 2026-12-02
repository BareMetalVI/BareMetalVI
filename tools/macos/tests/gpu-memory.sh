#!/bin/bash
# gpu-memory.sh reads the driver's memory figures and the wired pages from stand-in ioreg and
# vm_stat output. Run: /bin/bash tools/macos/tests/gpu-memory.sh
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
out=$(GPU_MEMORY_IOREG="$dir/ioreg" GPU_MEMORY_VM_STAT="$dir/vm_stat" /bin/bash "$scripts/gpu-memory.sh" --count 1 --interval 0)
row=$(printf '%s\n' "$out" | sed -n 2p | cut -f2-)
[ "$row" = "$(printf '2048\t1024\t2048')" ] || { echo "FAIL: got '$row'"; echo "$out"; exit 1; }
[ "$(printf '%s\n' "$out" | head -1)" = "$(printf 'time\talloc_mib\tin_use_mib\twired_mib')" ] || { echo "FAIL: header"; exit 1; }
echo "gpu-memory ok"

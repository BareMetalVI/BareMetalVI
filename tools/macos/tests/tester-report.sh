#!/bin/bash
# tester-report.sh on a synthetic log, with the Mac's tools stubbed so it runs the same on CI.
# Run: /bin/bash tools/macos/tests/tester-report.sh
set -euo pipefail
repo=$(cd "$(dirname "$0")/../../.." && pwd -P)
root=$(mktemp -d "${TMPDIR:-/tmp}/tester report.XXXXXX")
root=$(cd "$root" && pwd -P)
trap 'rm -rf "$root"' EXIT
fail() { echo "FAIL: $*" >&2; cat "$root/output" >&2; exit 1; }

# Made-up identity; every value must be gone from the report.
user=fakeuser
home="$root/Users/$user"
host=fakehost.local
computer="Fake's MacBook Pro"
local_host=Fakes-MacBook-Pro
old_host=fakes-old-name.lan # what the title was told in another network
mkdir -p "$home" "$root/bin"
stub() { printf '#!/bin/bash\n%s\n' "$2" > "$root/bin/$1"; chmod +x "$root/bin/$1"; }
stub hostname "echo $host"
stub id "echo $user"
stub scutil "case \$2 in ComputerName) echo \"$computer\" ;; LocalHostName) echo $local_host ;; *) exit 1 ;; esac"
stub sysctl 'case $2 in machdep.cpu.brand_string) echo "Apple M9 Test" ;; hw.memsize) echo 17179869184 ;; esac'
stub sw_vers 'case $1 in -productName) echo macOS ;; -productVersion) echo 99.1 ;; esac'

# Synthetic log in the shape run-native.sh writes, with the logger's colours (@ESC@), which stand round each field's name too.
log="$root/baremetal.log"
sed -e '/INFO/s/ \([a-z]*\)=/ @ESC@[3m\1@ESC@[0m@ESC@[2m=@ESC@[0m/g' -e "s/@ESC@/$(printf '\033')/g" -e "s|@HOME@|$home|g" -e "s/@HOST@/$host/g" \
  -e "s/@COMPUTER@/$computer/g" -e "s/@LOCAL@/$local_host/g" -e "s/@USER@/$user/g" -e "s/@OLD@/$old_host/g" > "$log" <<'LOG'
# macOS 99.1, Apple M9 Test, 16 GB, console=series-x
# set by hand: BAREMETAL_STATS_HUD=1 BAREMETAL_LIFT_DIR=/Volumes/Some Disk/Games/x BAREMETAL_KEYS=two words
# --hardware-rays: BAREMETAL_METAL_RT=1
# commit 0000000
console        Xbox Series S
@ESC@[2m2026-01-01T00:00:00.000000Z@ESC@[0m  @ESC@[32mINFO@ESC@[0m baremetal::run: image path=@HOME@/Games/title.exe user=@USER@
@ESC@[2m2026-01-01T00:00:00.100000Z@ESC@[0m  @ESC@[32mINFO@ESC@[0m baremetal_metal::msc: metal: shader converter 3.0.4 (from BAREMETAL_MSC_DYLIB)
@ESC@[2m2026-01-01T00:00:00.100100Z@ESC@[0m  @ESC@[33mWARN@ESC@[0m baremetal_metal::msc: metal: the shader converter is not /usr/local/lib/libmetalirconverter.dylib; a copy other than Apple's package may convert shaders differently
@ESC@[2m2026-01-01T00:00:01.000000Z@ESC@[0m  @ESC@[32mINFO@ESC@[0m baremetal_hle::host: host=@HOST@ name="@COMPUTER@" bonjour=@LOCAL@.local release build
@ESC@[2m2026-01-01T00:00:01.100000Z@ESC@[0m  @ESC@[32mINFO@ESC@[0m baremetal_hle::host_posix::winsock: network name lookup blocked name=@HOST@
@ESC@[2m2026-01-01T00:00:01.200000Z@ESC@[0m  @ESC@[32mINFO@ESC@[0m baremetal_hle::host_posix::winsock: network name lookup blocked name=@OLD@
@ESC@[2m2026-01-01T00:00:02.000000Z@ESC@[0m  @ESC@[32mINFO@ESC@[0m baremetal_gpu::native::glue: native draws so far frame=64 recorded=1
@ESC@[2m2026-01-01T00:00:04.000000Z@ESC@[0m  @ESC@[32mINFO@ESC@[0m baremetal_gpu::native::glue: native draws so far frame=128 recorded=1
hang watchdog  off at +0x1234
@ESC@[2m2026-01-01T00:01:00.000000Z@ESC@[0m  @ESC@[33mWARN@ESC@[0m baremetal_metal::frame_time: frame time: wall=9000.0 lock_held=1.0 pace_frame=0.0 draws=40 gpu_union=9.0
@ESC@[2m2026-01-01T00:02:00.000000Z@ESC@[0m  @ESC@[33mWARN@ESC@[0m baremetal_metal::frame_time: frame time: wall=5000.0 lock_held=1.0 pace_frame=0.0 draws=1000 gpu_union=9.0
@ESC@[2m2026-01-01T00:02:01.000000Z@ESC@[0m  @ESC@[33mWARN@ESC@[0m baremetal_metal::frame_time: frame time: wall=40.0 lock_held=1.0 pace_frame=0.0 draws=2000 gpu_union=9.0
@ESC@[2m2026-01-01T00:02:02.000000Z@ESC@[0m  @ESC@[33mWARN@ESC@[0m baremetal_metal::frame_time: frame time: wall=41.0 lock_held=1.0 pace_frame=0.0 draws=2000 gpu_union=9.0
@ESC@[2m2026-01-01T00:02:03.000000Z@ESC@[0m  @ESC@[33mWARN@ESC@[0m baremetal_metal::frame_time: frame time: wall=42.0 lock_held=1.0 pace_frame=0.0 draws=2000 gpu_union=9.0
@ESC@[2m2026-01-01T00:02:04.000000Z@ESC@[0m  @ESC@[33mWARN@ESC@[0m baremetal_metal::frame_time: frame time: wall=43.0 lock_held=1.0 pace_frame=0.0 draws=2000 gpu_union=9.0
@ESC@[2m2026-01-01T00:02:05.000000Z@ESC@[0m  @ESC@[33mWARN@ESC@[0m baremetal_metal::frame_time: frame time: wall=44.0 lock_held=1.0 pace_frame=0.0 draws=2000 gpu_union=9.0
@ESC@[2m2026-01-01T00:02:06.000000Z@ESC@[0m  @ESC@[33mWARN@ESC@[0m baremetal_metal::frame_time: frame time: wall=45.0 lock_held=1.0 pace_frame=0.0 draws=2000 gpu_union=9.0
@ESC@[2m2026-01-01T00:02:07.000000Z@ESC@[0m  @ESC@[33mWARN@ESC@[0m baremetal_metal::frame_time: frame time: wall=46.0 lock_held=1.0 pace_frame=0.0 draws=2000 gpu_union=9.0
@ESC@[2m2026-01-01T00:02:08.000000Z@ESC@[0m  @ESC@[33mWARN@ESC@[0m baremetal_metal::frame_time: frame time: wall=47.0 lock_held=1.0 pace_frame=0.0 draws=2000 gpu_union=9.0
@ESC@[2m2026-01-01T00:02:09.000000Z@ESC@[0m  @ESC@[33mWARN@ESC@[0m baremetal_metal::frame_time: frame time: wall=48.0 lock_held=1.0 pace_frame=0.0 draws=2000 gpu_union=9.0
@ESC@[2m2026-01-01T00:02:10.000000Z@ESC@[0m  @ESC@[33mWARN@ESC@[0m baremetal_metal::frame_time: frame time: wall=49.0 lock_held=1.0 pace_frame=0.0 draws=2000 gpu_union=9.0
@ESC@[2m2026-01-01T00:02:11.000000Z@ESC@[0m  @ESC@[33mWARN@ESC@[0m baremetal_metal::frame_time: frame time: wall=50.0 lock_held=1.0 pace_frame=0.0 draws=2000 gpu_union=9.0
@ESC@[2m2026-01-01T00:02:12.000000Z@ESC@[0m  @ESC@[33mWARN@ESC@[0m baremetal_metal::frame_time: frame time: wall=51.0 lock_held=1.0 pace_frame=0.0 draws=2000 gpu_union=9.0
@ESC@[2m2026-01-01T00:02:13.000000Z@ESC@[0m  @ESC@[33mWARN@ESC@[0m baremetal_metal::frame_time: frame time: wall=52.0 lock_held=1.0 pace_frame=0.0 draws=2000 gpu_union=9.0
@ESC@[2m2026-01-01T00:02:14.000000Z@ESC@[0m  @ESC@[33mWARN@ESC@[0m baremetal_metal::frame_time: frame time: wall=53.0 lock_held=1.0 pace_frame=0.0 draws=2000 gpu_union=9.0
@ESC@[2m2026-01-01T00:02:15.000000Z@ESC@[0m  @ESC@[33mWARN@ESC@[0m baremetal_metal::frame_time: frame time: wall=54.0 lock_held=1.0 pace_frame=0.0 draws=2000 gpu_union=9.0
@ESC@[2m2026-01-01T00:02:16.000000Z@ESC@[0m  @ESC@[33mWARN@ESC@[0m baremetal_metal::frame_time: frame time: wall=55.0 lock_held=1.0 pace_frame=0.0 draws=2000 gpu_union=9.0
@ESC@[2m2026-01-01T00:02:17.000000Z@ESC@[0m  @ESC@[33mWARN@ESC@[0m baremetal_metal::frame_time: frame time: wall=56.0 lock_held=1.0 pace_frame=0.0 draws=2000 gpu_union=9.0
@ESC@[2m2026-01-01T00:02:18.000000Z@ESC@[0m  @ESC@[33mWARN@ESC@[0m baremetal_metal::frame_time: frame time: wall=57.0 lock_held=1.0 pace_frame=0.0 draws=2000 gpu_union=9.0
@ESC@[2m2026-01-01T00:02:30.000000Z@ESC@[0m  @ESC@[32mINFO@ESC@[0m baremetal_metal::memory_trace: memory owners: the whole metal_mb=9000 plain_mb=2000 need_mb=11000 footprint_mb=12000
@ESC@[2m2026-01-01T00:03:00.000000Z@ESC@[0m  @ESC@[32mINFO@ESC@[0m baremetal_metal::memory_trace: memory owners: the whole metal_mb=8000 plain_mb=2000 need_mb=10000 footprint_mb=12500
metal: command buffer failed: NSError { code: 2, "Caused GPU Hang Error (00000003:kIOGPUCommandBufferCallbackErrorHang)" }
@ESC@[2m2026-01-01T00:03:02.000000Z@ESC@[0m  @ESC@[33mWARN@ESC@[0m baremetal_metal::frame_time: frame time: wall=2500.0 lock_held=1.0 pace_frame=0.0 draws=2000 gpu_union=9.0
@ESC@[2m2026-01-01T00:08:00.000000Z@ESC@[0m  @ESC@[33mWARN@ESC@[0m baremetal_metal::frame_time: frame time: wall=50.0 lock_held=1.0 pace_frame=0.0 draws=30 gpu_union=9.0
@ESC@[2m2026-01-01T00:08:04.000000Z@ESC@[0m  @ESC@[33mWARN@ESC@[0m baremetal: stopping: waking and draining the GPU's queued work first signal=15
@ESC@[2m2026-01-01T00:08:04.100000Z@ESC@[0m  @ESC@[33mWARN@ESC@[0m baremetal_metal::gfx: metal: a command buffer failed, was lost or was left at a stop; paid 2 fence signals and 4 value writes on the CPU
LOG
cp "$log" "$root/original"

export HOME="$home" USER="$user" LOGNAME="$user" PATH="$root/bin:/usr/bin:/bin"
export BAREMETAL_MSC_DYLIB="$home/lib/libmetalirconverter.dylib"
/bin/bash "$repo/tools/macos/tester-report.sh" "$log" > "$root/output" 2>&1 || fail "exited $?"

cmp -s "$log" "$root/original" || fail "the original log changed"
gz=$(sed -n 's/^Scrubbed log: //p' "$root/output")
sha=$(sed -n 's/^sha256: //p' "$root/output")
[ -f "$gz" ] || fail "no report file: $gz"
case "$gz" in "$home/baremetal-reports/"*) ;; *) fail "report not in ~/baremetal-reports: $gz" ;; esac
[ "$(shasum -a 256 "$gz" | awk '{print $1}')" = "$sha" ] || fail "printed sha256 does not match $gz"
gzip -dc "$gz" > "$root/scrubbed"
sed '1,/^----- issue body -----$/d' "$root/output" > "$root/body"

for secret in "$home" "$user" "$host" "$computer" "$local_host" "$old_host"; do
  for f in scrubbed body; do
    if grep -F -- "$secret" "$root/$f" >/dev/null; then fail "'$secret' survived in the $f"; fi
  done
done
grep -F 'path=<home>/Games/title.exe user=<user>' "$root/scrubbed" >/dev/null || fail "home or user placeholder missing"
grep -F 'host=<host> name="<host>" bonjour=<host>.local release build' "$root/scrubbed" >/dev/null || fail "host placeholders or word boundaries wrong"
[ "$(grep -c 'network name lookup blocked name=<host>$' "$root/scrubbed")" = 2 ] || fail "a looked-up name is not a placeholder"

# Every template section, and the facts the maintainer asks for.
labels=$(sed -n 's/^ *label: *//p' "$repo/.github/ISSUE_TEMPLATE/tester-report.yml")
[ -n "$labels" ] || fail "no labels in the template"
while IFS= read -r label; do
  grep -Fx "### $label" "$root/body" >/dev/null || fail "body lacks section: $label"
done <<< "$labels"
for want in 'Apple M9 Test, 16 GB, macOS 99.1' 'Console: Xbox Series S' 'Shader converter: 3.0.4 (from BAREMETAL_MSC_DYLIB) (warned' \
  'BAREMETAL_MSC_DYLIB=<home>/lib/libmetalirconverter.dylib' '<pick one: Setup or build failed / ' \
  'last frame reached: 128' "$(basename "$gz") (sha256 $sha)" '0000000 (from the log; the checkout is now at'; do
  grep -F -- "$want" "$root/body" >/dev/null || fail "body lacks: $want"
done

# The run in short stands on top, and only there.
cat > "$root/expected" <<'SHORT'
```
-- in short (times in minutes count from the start)
  Mac:             macOS 99.1, Apple M9 Test, 16 GB
  commit:          0000000
  console:         Xbox Series S
  option:          --hardware-rays
  set by hand:     BAREMETAL_STATS_HUD=1 BAREMETAL_LIFT_DIR=<path> BAREMETAL_KEYS=two words
  in the world:    6.0 min, from 2.0 min on, 21 real pictures
  picture time:    median 50.0 ms, the slowest tenth 57.0 ms or more
  highest memory:  program 12500 MB at 3.0 min, Metal 9000 MB at 2.5 min, needed by the title 11000 MB at 2.5 min
  stood still over 1 s: 1, together 2.5 s, the longest 2.5 s at 3.0 min; no new picture in the last 4.0 s of the log
  GPU errors:      Hang=1, the first at 3.0 min
  ended:           stopped by signal 15
```
SHORT
head -14 "$root/body" | diff "$root/expected" - > "$root/output" || fail "the run in short is wrong"
[ "$(grep -c '^-- in short' "$root/body")" = 1 ] || fail "the run in short stands there twice"

# A log without the time of every picture: means of 64 pictures, the world from 1000 draws a picture on.
{ echo '# macOS 99.1, Apple M9 Test, 48 GB, console=series-x'
  n=0; for at in 00 01 02 05 09; do
    n=$((n + 1)); [ $n -gt 2 ] && drawn=$((n * 128000)) || drawn=$n
    echo "2026-01-01T00:01:$at.000000Z  INFO baremetal_gpu::native::glue: native draws so far frame=$((n * 64)) recorded=$drawn metal_mb=$n footprint_mb=$((n * 2))"
  done
  echo 'rt_trap: int3/ud2 (in f_1, /Volumes/Some Disk/lib.dylib)'; echo '# exit code 134'; } > "$root/blocks.log"
/bin/bash "$repo/tools/macos/run-summary.sh" "$root/blocks.log" > "$root/output"
for want in 'in the world:    0.1 min, from 0.0 min on, 192 real pictures' 'median 46.9 ms, the slowest tenth 62.5 ms or more (means of 64' \
  'program 10 MB at 0.1 min, Metal 5 MB at 0.1 min' 'stood still over 1 s: not in this log' 'ended:           trap: int3/ud2 (in f_1)'; do
  grep -F -- "$want" "$root/output" >/dev/null || fail "summary lacks: $want"
done

# A report folder inside the repo is refused.
if /bin/bash "$repo/tools/macos/tester-report.sh" --out "$repo/tools" "$log" > "$root/output" 2>&1; then
  fail "wrote a report inside the repo"
fi
grep -F 'outside the repo' "$root/output" >/dev/null || fail "no reason given for refusing the folder"
echo "PASS: tester-report"

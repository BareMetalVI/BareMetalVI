#!/bin/sh
# Nightly GPU tests on one team Mac: its own clone, origin/dev only, results posted as one issue comment.
#
# SECURITY: this only ever tests `origin/dev`. It takes no ref argument and refuses to check out anything
# else. The repository is public, so pull-request code must never run on a team machine.
#
# usage: tools/macos/nightly-gpu.sh [--dry-run]     (--dry-run prints the commands instead of running them)
# env:   NIGHTLY_DIR    clone directory (default $HOME/.cache/baremetal-nightly)
#        NIGHTLY_ISSUE  issue number to comment on (unset: only print)
#
# Example crontab line (installing it is the machine owner's choice):
#   30 2 * * * /path/to/tools/macos/nightly-gpu.sh >>$HOME/.cache/baremetal-nightly.log 2>&1
set -u
[ $# -le 1 ] && { [ $# -eq 0 ] || [ "$1" = "--dry-run" ]; } || { echo "usage: $0 [--dry-run]" >&2; exit 2; }
DRY="${1:-}"
DIR="${NIGHTLY_DIR:-$HOME/.cache/baremetal-nightly}"
LOCK="$DIR.lock"
REMOTE="${NIGHTLY_REMOTE:-$(git -C "$(dirname "$0")" remote get-url origin)}"
run() { if [ -n "$DRY" ]; then echo "+ $*"; else "$@"; fi; }

[ -n "$DRY" ] || { [ "${NIGHTLY_LOCKED:-}" = 1 ] || NIGHTLY_LOCKED=1 exec /usr/bin/lockf -k -t 0 "$LOCK" "$0" "$@"; }
[ -d "$DIR/.git" ] || run git clone "$REMOTE" "$DIR"
run git -C "$DIR" fetch origin dev
run git -C "$DIR" checkout --detach origin/dev
commit=$([ -n "$DRY" ] && echo "<origin/dev>" || git -C "$DIR" rev-parse --short HEAD)
start=$(date +%s)
msg="Nightly GPU tests on origin/dev $commit:"
for pkg in baremetal-gpu baremetal-metal; do
    log="$DIR/nightly-$pkg.log"
    if [ -n "$DRY" ]; then
        echo "+ (cd $DIR && BAREMETAL_REQUIRE_GPU=1 nice rustup run 1.98.1 cargo test -p $pkg --locked -- --test-threads=1 >$log)"
        continue
    fi
    (cd "$DIR" && BAREMETAL_REQUIRE_GPU=1 nice rustup run 1.98.1 cargo test -p "$pkg" --locked -- --test-threads=1) >"$log" 2>&1
    counts=$(grep -h "^test result:" "$log" | awk '{p+=$4; f+=$6} END {printf "%d passed, %d failed", p, f}')
    first=$(grep -E "^test .* FAILED$" "$log" | head -3 | awk '{print $2}' | tr '\n' ' ')
    msg="$msg
- $pkg: $counts${first:+; first failing: $first}"
done
msg="$msg
- took $(( ($(date +%s) - start) / 60 )) min"
if [ -n "$DRY" ]; then echo "+ comment on issue ${NIGHTLY_ISSUE:-(unset: print only)}"; exit 0; fi
echo "$msg"
[ -z "${NIGHTLY_ISSUE:-}" ] || (cd "$DIR" && gh issue comment "$NIGHTLY_ISSUE" --body "$msg")

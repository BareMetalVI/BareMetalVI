#!/bin/bash
# Game-free check of the scene scripts in tools/scenes/: every step a script
# holds is one `parse_script` in apps/baremetal/src/window.rs reads (the
# BAREMETAL_SCRIPT_INPUT grammar, #282), so a typo in a preset cannot make a
# scripted run do half its steps.
# Run: /bin/bash tools/macos/tests/scene-scripts.sh
set -eu
cd "$(dirname "$0")/../../.."

# The keys the grammar names (`script_code`); a key holds for `<ms>` or taps.
keys="a s d f h z x c v b q w e r y t 1 2 3 4 5 6 7 8 9 0 escape enter return space left right down up shift f1 f2 f3 f4 f5 f6 f7 f8 f9 f10 f11 f12"

scenes=$(ls tools/scenes/*.txt)
fail() { echo "FAIL: $*" >&2; exit 1; }
[[ -n "$scenes" ]] || fail "no scene scripts found in tools/scenes"

for script in $scenes; do
  n=0
  while read -r line; do
    n=$((n + 1))
    step=$(printf '%s' "$line" | sed 's/#.*//' | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')
    [ -z "$step" ] && continue
    case "$step" in
      wait:[0-9]*|wait_frames:[0-9]*)
        number=${step#*:}
        [[ "$number" =~ ^[0-9]+$ ]] || fail "$script:$n: \"$step\" has no number"
        ;;
      *)
        name=${step%%:*}
        rest=${step#*:}
        case " $keys " in
          *" $name "*) ;;
          *) fail "$script:$n: \"$name\" is not a key this script knows" ;;
        esac
        [ "$rest" = "$step" ] || [[ "$rest" =~ ^[0-9]+$ ]] \
          || fail "$script:$n: \"$step\" is not a number of ms"
        ;;
    esac
  done < "$script"
  echo "ok: $script"
done
echo "scene scripts ok"

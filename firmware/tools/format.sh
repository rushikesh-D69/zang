#!/bin/bash
# clang-format (firmware/.clang-format: Allman, 4 spaces, 120 columns) over our sources.
# Never touches managed_components, build output or GENERATED files (they would fail `make gen-check`).
#   tools/format.sh            format in place
#   tools/format.sh --check    list files that would change, exit 1 if any
# FORMAT_SKIP="regex" skips matching paths (e.g. files another change is editing right now).
set -euo pipefail
cd "$(dirname "$0")/.."
CF="${CLANG_FORMAT:-$(command -v clang-format || true)}"
[ -n "$CF" ] || CF=$(ls "$HOME"/.espressif/tools/esp-clang/*/esp-clang/bin/clang-format 2>/dev/null | sort | tail -1)
[ -x "$CF" ] || { echo "clang-format not found (set CLANG_FORMAT)"; exit 2; }
GENERATED='board_pin_table\.c|board_pins\.h|robot_joints\.[ch]|faces_lib\.[ch]|demo_lib\.[ch]|demo_goldens\.h|font8x8_tr\.h|selftest_jpeg\.h|zlink_vectors\.h|faces_goldens\.h'
mapfile -t files < <(find zang_p4/components zang_p4/main zang_p4/test_host \
    \( -path '*/managed_components' -o -path '*/build' -o -path '*/build_*' \) -prune -o \
    -type f \( -name '*.c' -o -name '*.h' -o -name '*.cpp' -o -name '*.hpp' \) -print |
    grep -Ev "($GENERATED)$" | { if [ -n "${FORMAT_SKIP:-}" ]; then grep -Ev "$FORMAT_SKIP"; else cat; fi; } | sort)
if [ "${1:-}" = "--check" ]; then
    rc=0
    for f in "${files[@]}"; do
        "$CF" --style=file "$f" | diff -q - "$f" >/dev/null || { echo "needs format: $f"; rc=1; }
    done
    exit $rc
fi
"$CF" --style=file -i "${files[@]}"
echo "formatted ${#files[@]} files"

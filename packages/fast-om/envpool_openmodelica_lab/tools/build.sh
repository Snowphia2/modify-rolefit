#!/usr/bin/env bash
set -euo pipefail
LAB_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
"$LAB_ROOT/.venv/bin/cmake" -S "$LAB_ROOT" -B "$LAB_ROOT/build" \
  -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE="$LAB_ROOT/.venv/bin/python"
"$LAB_ROOT/.venv/bin/cmake" --build "$LAB_ROOT/build" -j 3
cp "$LAB_ROOT/native/envpool/openmodelica/"*.py "$LAB_ROOT/vendor/envpool/envpool/openmodelica/"

for extension in "$LAB_ROOT/build/extensions/"*.so; do
  filename="$(basename -- "$extension")"
  cp "$extension" "$LAB_ROOT/vendor/envpool/envpool/openmodelica/$filename.tmp"
  mv "$LAB_ROOT/vendor/envpool/envpool/openmodelica/$filename.tmp" "$LAB_ROOT/vendor/envpool/envpool/openmodelica/$filename"
done

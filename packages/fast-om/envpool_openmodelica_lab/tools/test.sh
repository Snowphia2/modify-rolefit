#!/usr/bin/env bash
set -euo pipefail
LAB_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$LAB_ROOT/.venv/bin/python" -m pytest "$LAB_ROOT/tests" -q
"$LAB_ROOT/.venv/bin/python" "$LAB_ROOT/tools/verify_isolation.py"

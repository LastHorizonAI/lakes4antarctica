#!/usr/bin/env bash
# Sequential Nivlisen mapping, one process per date (bounds memory; dates already done are reused).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=envs/venv312/bin/python
run() { s=$1; shift; for d in ${1//,/ }; do $PY scripts/map_nivlisen.py --season $s --dates $d; done; $PY scripts/map_nivlisen.py --season $s --dates $1; }
run 2023-24 2023-12-29,2024-01-12,2024-01-22,2024-02-27
run 2024-25 2024-12-27,2025-01-16,2025-02-05,2025-02-25
run 2025-26 2025-12-12,2025-12-28,2026-01-07,2026-01-17

#!/usr/bin/env bash
# Map one shelf, one date per process (memory-capped at 4 GB via runmon), then the season aggregate.
# Usage: bash scripts/run_shelf_maps.sh <shelf>   (dates from maps/selected_scenes_step3.json)
set -uo pipefail
cd "$(dirname "$0")/.."
PY=envs/venv312/bin/python; SH=$1; mkdir -p logs
for s in 2023-24 2024-25 2025-26; do
  ds=$($PY -c "import json;print(','.join(json.load(open('maps/selected_scenes_step3.json'))['$SH'].get('$s',[])))")
  [ -z "$ds" ] && continue
  for d in ${ds//,/ }; do
    nice -n 5 $PY scripts/runmon.py --limit-gb 4 --log logs/peak.log -- $PY scripts/map_nivlisen.py --shelf $SH --season $s --dates $d
  done
  nice -n 5 $PY scripts/runmon.py --limit-gb 4 --log logs/peak.log -- $PY scripts/map_nivlisen.py --shelf $SH --season $s --dates $ds
done

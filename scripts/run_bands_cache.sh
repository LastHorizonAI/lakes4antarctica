#!/bin/bash
# Round-2 band cache driver (one heavy job at a time, each under runmon 4 GB). Resumable: rerun the same command.
set -u; R=runs/2026-11-28_r2; PY=envs/venv312/bin/python; MON="$PY scripts/runmon.py --limit-gb 4 --log $R/peak.log --"
for st in test points; do $MON $PY scripts/bands_cache.py --ft-cache runs/2026-11-28_ft/cache --out $R/bands --stage $st > $R/bands_$st.log 2>&1; echo "$(date '+%F %T') bands $st rc=$?"; done

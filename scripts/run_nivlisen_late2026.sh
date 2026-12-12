#!/usr/bin/env bash
# Add late-season 2025/26 Nivlisen dates (2026-01-31, 2026-02-20: the only full-coverage late Jan/Feb 2026
# acquisitions not >90% SCL-cloud), then rebuild the 2025-26 season union. One process per date, 4 GB cap.
set -uo pipefail; cd "$(dirname "$0")/.."; PY=envs/venv312/bin/python
for d in 2026-01-31 2026-02-20; do
  nice -n 5 $PY scripts/runmon.py --limit-gb 4 --log logs/peak.log -- $PY scripts/map_nivlisen.py --season 2025-26 --dates $d
done
nice -n 5 $PY scripts/runmon.py --limit-gb 4 --log logs/peak.log -- $PY scripts/map_nivlisen.py --season 2025-26 \
  --dates 2025-12-12,2025-12-28,2026-01-07,2026-01-17,2026-01-31,2026-02-20

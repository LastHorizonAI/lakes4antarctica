#!/bin/bash
# restartable: finished crops are skipped (pilot_log.jsonl). Usage: nohup scripts/run_pilot_crops.sh > runs/2026-11-29_r4/pilot_driver.log 2>&1 &
cd "$(dirname "$0")/.."
for i in 1 2 3 4 5 6; do
  nice envs/venv312/bin/python scripts/runmon.py --limit-gb 3 --log runs/2026-11-29_r4/pilot_peak.log -- envs/venv312/bin/python scripts/pilot_crops_v5.py --out runs/2026-11-29_r4/pilot --n 340 && break
  echo "retry $i"; sleep 20
done
# second pass (the first 340 positions keep only ~50 %, so a second independent draw is needed to reach ~2x the 339 train points): different seed + pid prefix
for i in 1 2 3 4 5 6; do
  nice envs/venv312/bin/python scripts/runmon.py --limit-gb 3 --log runs/2026-11-29_r4/pilot_peak.log -- envs/venv312/bin/python scripts/pilot_crops_v5.py --out runs/2026-11-29_r4/pilot --n 340 --seed 8 --prefix P6 && break
  echo "retry2 $i"; sleep 20
done

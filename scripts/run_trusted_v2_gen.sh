#!/bin/bash
# restartable (cands.jsonl; finished pids skipped). Usage: nohup scripts/run_trusted_v2_gen.sh > runs/2026-11-29_r4/trusted_v2_driver.log 2>&1 &
cd "$(dirname "$0")/.."
for i in 1 2 3 4; do
  nice envs/venv312/bin/python scripts/runmon.py --limit-gb 2.5 --log runs/2026-11-29_r4/trusted_v2_peak.log -- envs/venv312/bin/python scripts/trusted_v2_gen.py --out runs/2026-11-29_r4/trusted_v2 --n 320 --threads 2 && break
  echo "retry $i"; sleep 20
done

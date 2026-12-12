#!/bin/bash
# Round-3 training driver: one heavy job at a time, each under runmon (<= 4 GB RSS). Resumable: rerun (finished seeds are skipped).
# Usage: nohup scripts/run_r3_train.sh > runs/2026-11-28_r3/train_driver.log 2>&1 &
set -u
R=runs/2026-11-28_r3; PY=envs/venv312/bin/python; MON="$PY scripts/runmon.py --limit-gb 4 --log $R/peak.log --"
export TF_CPP_MIN_LOG_LEVEL=2
for s in 0 1 2; do
  if [ -f $R/seed$s/train.json ] && grep -q total_sec $R/seed$s/train.json; then echo "$(date '+%F %T') seed$s already done"; continue; fi
  
  $MON $PY scripts/ft_train_r3.py --out $R/seed$s --seed $s > $R/train_seed$s.log 2>&1
  echo "$(date '+%F %T') trained seed$s rc=$?"
done
echo "$(date '+%F %T') training done"

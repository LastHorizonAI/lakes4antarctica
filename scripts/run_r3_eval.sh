#!/bin/bash
# After training: point probabilities per seed, test-site arms, comparison. One heavy job at a time (<= 4 GB). Resumable.
# Usage: nohup scripts/run_r3_eval.sh > runs/2026-11-28_r3/eval_driver.log 2>&1 &
set -u
R=runs/2026-11-28_r3; PY=envs/venv312/bin/python; MON="$PY scripts/runmon.py --limit-gb 4 --log $R/peak.log --"
export TF_CPP_MIN_LOG_LEVEL=2
while pgrep -f "run_r3_train.sh|ft_train_r3.py" > /dev/null; do sleep 60; done
for s in 0 1 2; do
  [ -f $R/points_seed$s.json ] || $MON $PY scripts/ft_eval_points.py --cache runs/2026-11-28_ft/cache --weights $R/seed$s/best.weights.h5 --out $R/points_seed$s.json > $R/points_seed$s.log 2>&1
  echo "$(date '+%F %T') points seed$s rc=$?"
done
ln -sf ../2026-11-28_ft/points_A.json $R/points_A.json
$MON $PY scripts/run_r3_eval.py --out $R > $R/eval_arms.log 2>&1; echo "$(date '+%F %T') arms rc=$?"
echo "$(date '+%F %T') eval done"

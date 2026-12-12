#!/bin/bash
# Step 3 driver: one heavy job at a time, each under runmon (<= 4 GB RSS, kills only its own child).
# Usage: nohup scripts/run_ft_all.sh runs/2026-11-28_ft "0 1 2" [extra ft_train args] > runs/.../driver.log 2>&1 &
set -u
R=$1; SEEDS=$2; shift 2; EXTRA="$*"
PY=envs/venv312/bin/python; MON="$PY scripts/runmon.py --limit-gb 4 --log $R/peak.log --"
SAFE=data/l2a_local/S2A_MSIL2A_20170104T054712_N9999_R019_T39DVF_20261128T063536.SAFE
LS="--local-safe Enderby-1-1=$SAFE Enderby-1-2=$SAFE Enderby-1-3=$SAFE"
for s in $SEEDS; do
  [ -f $R/seed$s/train.json ] && grep -q total_sec $R/seed$s/train.json || $MON $PY scripts/ft_train.py --cache $R/cache --out $R/seed$s --seed $s $EXTRA > $R/train_seed$s.log 2>&1
  echo "$(date '+%F %T') trained seed$s rc=$?"
done
[ -f $R/points_A.json ] || $MON $PY scripts/ft_eval_points.py --cache $R/cache --out $R/points_A.json > $R/points_A.log 2>&1
for s in $SEEDS; do
  [ -f $R/points_seed$s.json ] || $MON $PY scripts/ft_eval_points.py --cache $R/cache --weights $R/seed$s/best.weights.h5 --out $R/points_seed$s.json > $R/points_seed$s.log 2>&1
  if [ ! -f $R/testset_seed$s/per_site.jsonl ]; then mkdir -p $R/testset_seed$s
    $MON $PY scripts/run_testset.py --run $R/testset_seed$s --feat-cache $R/cache/test --weights $R/seed$s/best.weights.h5 $LS > $R/testset_seed$s/run.log 2>&1; fi
  echo "$(date '+%F %T') evaluated seed$s"
done
$PY scripts/ft_compare.py --run $R --seeds $(echo $SEEDS | sed 's/\([0-9]\)/seed\1/g; s/ /,/g') > $R/compare.log 2>&1
echo "$(date '+%F %T') done"

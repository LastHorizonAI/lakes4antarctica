#!/bin/bash
# Round-2 driver: one heavy job at a time, each under runmon (<= 4 GB RSS; kills only its own child). Resumable: rerun.
# Usage: nohup scripts/run_r2_all.sh > runs/2026-11-28_r2/driver.log 2>&1 &
set -u
R=runs/2026-11-28_r2; PY=envs/venv312/bin/python; MON="$PY scripts/runmon.py --limit-gb 4 --log $R/peak.log --"
export TF_CPP_MIN_LOG_LEVEL=2
while pgrep -f run_bands_cache.sh > /dev/null; do sleep 60; done
echo "$(date '+%F %T') bands done"
# retry any point crops that failed on a transient network error (resumable stage skips existing files)
$MON $PY scripts/bands_cache.py --ft-cache runs/2026-11-28_ft/cache --out $R/bands --stage points > $R/bands_points_retry.log 2>&1
echo "$(date '+%F %T') bands retry rc=$? n=$(ls $R/bands/points | wc -l)"
[ -f $R/baselines/chudley2026/per_site.jsonl ] && [ $(wc -l < $R/baselines/chudley2026/per_site.jsonl) -ge $(ls $R/bands/test/*.npz | wc -l) ] || \
  $MON $PY scripts/public_baselines.py --bands $R/bands --out $R/baselines --stage test > $R/baselines_test.log 2>&1
echo "$(date '+%F %T') baselines test rc=$?"
[ -f $R/baselines/points_chudley2026.json ] || $MON $PY scripts/public_baselines.py --bands $R/bands --out $R/baselines --stage points > $R/baselines_points.log 2>&1
echo "$(date '+%F %T') baselines points rc=$?"
$MON $PY scripts/labels_v3.py --stage cropprobs --out $R/labels_v3 > $R/labels_cropprobs.log 2>&1; echo "$(date '+%F %T') cropprobs rc=$?"
[ -f labels/labelset_v3.csv ] || $MON $PY scripts/labels_v3.py --stage build --out $R/labels_v3 > $R/labels_build.log 2>&1; echo "$(date '+%F %T') labels v3 rc=$?"
[ -f $R/active_learning/al_ranked.csv ] || $PY scripts/active_learning.py --out $R/active_learning > $R/active_learning.log 2>&1; echo "$(date '+%F %T') AL rc=$?"
for s in 0 1 2; do
  [ -f $R/seed$s/train.json ] && grep -q total_sec $R/seed$s/train.json || $MON $PY scripts/ft_train_r2.py --out $R/seed$s --seed $s > $R/train_seed$s.log 2>&1
  echo "$(date '+%F %T') trained seed$s rc=$?"
done
ln -sfn ../2026-11-28_ft/testset_A $R/testset_A; ln -sf ../2026-11-28_ft/points_A.json $R/points_A.json
for s in 0 1 2; do
  [ -f $R/points_seed$s.json ] || $MON $PY scripts/ft_eval_points.py --cache runs/2026-11-28_ft/cache --weights $R/seed$s/best.weights.h5 --out $R/points_seed$s.json > $R/points_seed$s.log 2>&1
  if [ ! -f $R/testset_seed$s/per_site.jsonl ]; then mkdir -p $R/testset_seed$s
    $MON $PY scripts/run_testset.py --run $R/testset_seed$s --feat-cache runs/2026-11-28_ft/cache/test --weights $R/seed$s/best.weights.h5 > $R/testset_seed$s/run.log 2>&1; fi
  echo "$(date '+%F %T') evaluated seed$s"
done
$PY scripts/ft_compare.py --run $R --seeds seed0,seed1,seed2 > $R/compare.log 2>&1
$PY scripts/compare_all.py --out $R/compare_all.json > $R/compare_all.log 2>&1
echo "$(date '+%F %T') done"

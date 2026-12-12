#!/bin/bash
# Round-4 master driver (restartable; every stage skips finished outputs). One heavy job at a time; each heavy job under runmon (<= 4 GB).
# Usage: nohup scripts/run_r4_all.sh > runs/2026-11-29_r4/driver.log 2>&1 &
# Order: wait for round-3 train+eval -> wait for crop/candidate generators -> REMA feats -> trusted v2 build + baselines -> T2 evals of A/r1/r2/r3 -> pilot_0 (train, eval) -> pilotad_0 -> pilot_1 -> pilot_2 -> ens arms -> pilotad_1,2.
# No new training is started after DEADLINE_HHMM (default 04:20 local) so that scoring/verification fits before the 07:15 report.
cd "$(dirname "$0")/.."; set -u
R=runs/2026-11-29_r4; PY=envs/venv312/bin/python; MON="$PY scripts/runmon.py --limit-gb 4 --log $R/peak.log --"; export TF_CPP_MIN_LOG_LEVEL=2
DEADLINE=$(date -d "${DEADLINE_HHMM:-04:20} $(date +%F)" +%s); [ $DEADLINE -lt $(date +%s) ] && [ "$(date +%H)" -ge 12 ] && DEADLINE=$(date -d "tomorrow ${DEADLINE_HHMM:-04:20}" +%s)
log() { echo "$(date '+%F %T') $*"; }
wait_free() { while pgrep -f "$1" > /dev/null; do sleep 60; done; }
wait_free "run_r3_train.sh|ft_train_r3.py"; wait_free "run_r3_eval.sh|run_r3_eval.py|ft_eval_points.py"; log "round 3 train+eval finished"
wait_free "run_pilot_crops.sh|pilot_crops_v5.py"; wait_free "run_trusted_v2_gen.sh|trusted_v2_gen.py"; log "generators finished"
$PY scripts/rema_feats.py > $R/rema_feats2.log 2>&1; log "rema feats rc=$?"
$PY scripts/trusted_v2_build.py > $R/trusted_v2_build.log 2>&1; log "trusted v2 build rc=$?"
[ -f $R/trusted_v2/baselines/points_moussavi2020.json ] || $MON $PY scripts/public_baselines.py --bands $R/trusted_v2/bands --out $R/trusted_v2/baselines --stage points > $R/trusted_v2/baselines.log 2>&1; log "t2 baselines rc=$?"
ev() { # name weights stages [adapter]
  $MON $PY scripts/r4_eval_arm.py --name "$1" ${2:+--weights "$2"} --out $R --stages "$3" ${4:+--adapter "$4"} >> $R/eval_$1.log 2>&1; log "eval $1 ($3) rc=$?"; }
ev A "" v2
for k in 0 1 2; do ev r1_s$k runs/2026-11-28_ft/seed$k/best.weights.h5 v2; ev r2_s$k runs/2026-11-28_r2/seed$k/best.weights.h5 v2; ev r3_s$k runs/2026-11-28_r3/seed$k/best.weights.h5 v2; done
train() { # name seed [adapter]
  [ -f $R/$1/best.weights.h5 ] && return 0
  if [ $(date +%s) -gt $DEADLINE ]; then log "past deadline: skip training $1"; return 1; fi
  $MON $PY scripts/ft_train_r4.py --out $R/$1 --seed $2 --extra $R/pilot ${3:+--adapter} > $R/train_$1.log 2>&1; log "trained $1 rc=$?"; }
for step in "pilot_0 0" "pilotad_0 0 ad" "pilot_1 1" "pilot_2 2" "pilotad_1 1 ad" "pilotad_2 2 ad"; do
  set -- $step; n=$1; s=$2; ad=${3:-}
  train $n $s $ad || continue
  [ -f $R/$n/best.weights.h5 ] || continue
  if [ -z "$ad" ]; then ev $n $R/$n/best.weights.h5 points,v2,sites; else ev $n $R/$n/best.weights.h5 points,v2 $R/$n/adapter.npy; fi
done
if [ -f $R/pilot_1/best.weights.h5 ]; then S=$(ls -d $R/pilot_[0-9] | sed 's#.*pilot_##' | paste -sd,); $MON $PY scripts/r4_eval_ens.py --out $R --seeds $S > $R/eval_ens.log 2>&1; log "ens arms rc=$? seeds=$S"; fi
log "r4 driver done"

#!/bin/bash
# Re-evaluates the round-3 arms A and dlrens (A was computed with seed-2 weights for sites 2..17: bug found by verify_r3.py, see notes). Then continues the round-4 driver.
cd "$(dirname "$0")/.."; R=runs/2026-11-28_r3; PY=envs/venv312/bin/python
while pgrep -f "r4_eval_arm.py" > /dev/null; do sleep 5; done
if [ ! -f $R/arms_buggy_A/done ]; then
  mkdir -p $R/arms_buggy_A; for a in A dlrens; do [ -d $R/arms/$a ] && mv $R/arms/$a $R/arms_buggy_A/$a; done
  $PY scripts/runmon.py --limit-gb 4 --log $R/peak.log -- $PY scripts/run_r3_eval.py --out $R --arms A,dlrens > $R/eval_arms_fix.log 2>&1; echo "$(date '+%F %T') r3 fix rc=$?"
  touch $R/arms_buggy_A/done
fi
exec scripts/run_r4_all.sh

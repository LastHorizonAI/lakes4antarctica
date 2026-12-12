#!/bin/bash
# usage: eval.sh NAME [extra harness args]
cd "$(dirname "$0")/../.."
export PYTHONPATH=src OMP_NUM_THREADS=4
N=$1; shift
python3 scripts/runmon.py --limit-gb 4 --log logs/2026-12-09/peak.log -- envs/venv312/bin/python -m l4a.harness eval --name $N --out runs/2026-12-09_$N/ "$@"

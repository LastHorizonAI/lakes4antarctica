#!/bin/bash
cd "$(dirname "$0")/../.."
export PYTHONPATH=src OMP_NUM_THREADS=2
python3 scripts/runmon.py --limit-gb 3 --log logs/2026-12-09/peak.log -- nice envs/venv312/bin/python -m l4a.harness cache --sets paper16,heldout,unseen,trusted

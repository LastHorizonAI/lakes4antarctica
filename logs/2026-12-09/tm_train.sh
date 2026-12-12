#!/bin/bash
cd "$(dirname "$0")/../.."
export PYTHONPATH=src OMP_NUM_THREADS=4
python3 scripts/runmon.py --limit-gb 4 --log logs/2026-12-09/peak.log -- envs/venv-tm/bin/python scripts/tm_train.py --out runs/2026-12-09_TerraMind_tiny_head --seeds 0,1,2 --epochs 20

# Lakes4Antarctica evaluation harness. Run from the repository root. CPU only; run heavy targets one at a time.
SHELL := /bin/bash
PY    ?= envs/venv312/bin/python
PYTM  ?= envs/venv-tm/bin/python
NICE  ?= nice -n 19
export PYTHONPATH := src
export OMP_NUM_THREADS ?= 4
DATE  := $(shell date +%Y-%m-%d)

.PHONY: help env env-tm data cache check-frozen eval-dlr eval-tta eval-terramind compare figures test

help:
	@grep -E '^[a-z-]+:' Makefile | grep -v PHONY | cut -d: -f1 | tr '\n' ' '; echo

env:            ## Python 3.12 + TensorFlow 2.19.1 CPU (exact pins)
	uv venv --python 3.12 envs/venv312
	uv pip install --python $(PY) -r envs/requirements-py312-lock.txt

env-tm:         ## optional: PyTorch CPU + TerraTorch for the TerraMind arm
	uv venv --python 3.12 envs/venv-tm
	uv pip install --python $(PYTM) --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cpu -r envs/requirements-tm-lock.txt

data:           ## DLR code, weights, labels (md5-checked). Enderby L2A needs the extra steps in the README.
	bash scripts/fetch_sources.sh

cache:          ## rebuild feature caches from public Sentinel-2 COGs (network bound, < 3 GB RAM)
	$(NICE) $(PY) -m l4a.harness cache --sets paper16,heldout,unseen,trusted

check-frozen:   ## frozen labels, test masks and weights must match labels/frozen_v1.sha256
	sha256sum -c labels/frozen_v1.sha256

eval-dlr:       ## reproduce DLR released, paper16 F1 0.8811 (about 5 min, 2.5 GB)
	$(NICE) $(PY) -m l4a.harness eval --name DLR_released --out runs/$(DATE)_DLR_released/

eval-tta:       ## DLR + 4-way flip TTA, 0.8833 (about 18 min, 2.7 GB); needs a reproduced DLR_released run folder
	$(NICE) $(PY) -m l4a.harness eval --name DLR_tta4 --tta --out runs/$(DATE)_DLR_tta4/

eval-terramind: ## TerraMind-tiny arm with the saved heads (about 9 min, 2.3 GB); needs make env-tm
	$(NICE) $(PYTM) -m l4a.harness eval --name TerraMind_tiny_head --backend l4a.terramind_arm:load \
	    --weights runs/2026-12-09_TerraMind_tiny_head/head_seed0.pt,runs/2026-12-09_TerraMind_tiny_head/head_seed1.pt,runs/2026-12-09_TerraMind_tiny_head/head_seed2.pt \
	    --out runs/$(DATE)_TerraMind_tiny_head/

compare:        ## paired differences of saved runs: make compare A=runs/<ref> B=runs/<cand>
	$(PY) -m l4a.harness compare $(A) $(B)

figures:        ## headline table and figure from the committed run files (seconds)
	$(PY) scripts/make_release_figures.py

test:
	$(PY) -m pytest tests -q -p no:cacheprovider

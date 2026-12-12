#!/bin/bash
set -e
cd "$(dirname "$0")/../.."
[ -x envs/venv-tm/bin/python ] || uv venv --python 3.12 envs/venv-tm
uv pip install --python envs/venv-tm/bin/python --index-url https://download.pytorch.org/whl/cpu torch torchvision
uv pip install --python envs/venv-tm/bin/python terratorch rasterio==1.4.4 openpyxl geopandas==1.1.4 scipy pytest
envs/venv-tm/bin/python -c "import torch, terratorch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'terratorch', terratorch.__version__)"
uv pip freeze --python envs/venv-tm/bin/python > envs/requirements-tm-lock.txt

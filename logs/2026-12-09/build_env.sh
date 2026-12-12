#!/bin/bash
set -e
cd "$(dirname "$0")/../.."
export UV_CONCURRENT_INSTALLS=2
[ -x envs/venv312/bin/python ] || uv venv --python 3.12 envs/venv312
uv pip install --python envs/venv312/bin/python -r envs/requirements-py312-lock.txt
envs/venv312/bin/python -c "import tensorflow as tf, tf_keras, rasterio, geopandas; print('TF', tf.__version__, tf.config.list_physical_devices())"

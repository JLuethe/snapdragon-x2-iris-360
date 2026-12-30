#!/bin/bash
set -eu
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/upstream"
.venv/bin/python -c 'import platform,torch; print(platform.machine(), torch.__version__)'
exec .venv/bin/python -m pytest -q test_generate.py upstream/tests/test_saving.py \
    upstream/tests/test_int8.py::test_the_files_decide_which_layers_load_in_8_bits

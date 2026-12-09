#!/bin/bash
# Builds the selection-loop venv on aes-cluster's login node: vLLM pinned to the version EXP-08 runs.
set -euo pipefail
cd /data/$USER/ood-forget-scaling-laws-selection
export UV_CACHE_DIR=/data/$USER/.cache/uv
uv venv .venv --python 3.12
export VIRTUAL_ENV="$PWD/.venv"
uv pip install vllm==0.34.0 pyarrow
uv pip install --no-deps -e .
uv pip install pydantic omegaconf pyyaml numpy
.venv/bin/python -c "import vllm, torch, transformers, pyarrow; print('OK', vllm.__version__, torch.__version__, transformers.__version__)"

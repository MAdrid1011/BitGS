#!/usr/bin/env bash
set -euo pipefail

ARTIFACT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${BITGS_PYTHON:-python3.12}"

export PYTHONDONTWRITEBYTECODE=1
export TORCH_CUDA_ARCH_LIST=8.7
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$ARTIFACT/.ae-build/torch_extensions}"
export PYTHONPATH="$ARTIFACT/src${PYTHONPATH:+:$PYTHONPATH}"

exec "$PYTHON_BIN" "$ARTIFACT/baselines/orin/runner.py" "$@"

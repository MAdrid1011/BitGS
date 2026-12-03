#!/usr/bin/env bash
set -euo pipefail

REPOSITORY_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${BITGS_PYTHON:-python3.12}"
VENV_DIR="$REPOSITORY_ROOT/.venv"

if ! "$PYTHON_BIN" -m venv "$VENV_DIR"; then
  "$PYTHON_BIN" -m venv --without-pip --clear "$VENV_DIR"
  "$PYTHON_BIN" -m pip --python "$VENV_DIR/bin/python" install pip setuptools wheel
fi
"$VENV_DIR/bin/python" -m pip install --upgrade pip setuptools wheel

if [[ -n "${BITGS_TORCH_INDEX_URL:-}" ]]; then
  "$VENV_DIR/bin/python" -m pip install --index-url "$BITGS_TORCH_INDEX_URL" "torch>=2.6"
fi

"$VENV_DIR/bin/python" -m pip install -e "$REPOSITORY_ROOT[quality]"
"$VENV_DIR/bin/python" "$REPOSITORY_ROOT/tools/verify_artifact.py"

echo "BitGS environment is ready. Activate it with: source .venv/bin/activate"

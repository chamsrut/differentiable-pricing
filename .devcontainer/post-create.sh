#!/usr/bin/env bash
# Runs once when a codespace (or any other dev container) is created.
# Installs what ./scripts/check.sh needs. PyTorch is the CPU build, as in CI.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

python3 -m pip install --upgrade pip
python3 -m pip install \
    --index-url https://download.pytorch.org/whl/cpu \
    'torch>=2.4,<3'
python3 -m pip install -e '.[dev,train]'

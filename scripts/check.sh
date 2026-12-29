#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
quick=false
if [[ "${1:-}" == "--quick" ]]; then
    quick=true
elif [[ $# -ne 0 ]]; then
    echo "usage: $0 [--quick]" >&2
    exit 2
fi

cd "${project_root}"

python3 -m compileall -q python/src python/tests scripts .claude/hooks
python3 - <<'PY'
import json
import tomllib
from pathlib import Path

for path in (Path("pyproject.toml"), *sorted(Path("configs").glob("*.toml"))):
    with path.open("rb") as stream:
        tomllib.load(stream)

with Path(".claude/settings.json").open(encoding="utf-8") as stream:
    json.load(stream)
PY

python3 scripts/check_test_partition.py
python3 scripts/check_european_replication_protocol.py
# Task 9G protocol validation is offline: it hashes tracked inputs only and
# never touches any dataset partition or launches the locked experiment.
python3 scripts/check_american_neural_pilot_protocol.py
python3 scripts/plot_european_validation_results.py --check
python3 scripts/plot_european_replication_results.py --check
# Both checks use only checked-in files, so they pass with artifacts/ absent.
python3 scripts/freeze_american_lsm_results.py --check
python3 scripts/plot_american_lsm_results.py --check
# The task 9C-C3 v2 snapshot's designated validator. It recomputes every verdict
# from the snapshot's own numbers against the checked-in configuration and never
# reads the ignored raw confirmation report, so it passes with artifacts/ absent.
python3 scripts/freeze_pde_label_policy_v2_results.py --check
# The task 9G snapshot's designated validator. Like the checks above it is
# offline: it reads only the tracked protocol and the tracked snapshot, reruns
# no pricing, training, latency measurement or IV inversion, and never opens a
# dataset partition, so it passes with artifacts/ absent.
python3 scripts/freeze_american_neural_pilot_results.py --check
# Task 10A: the error-against-time measurements, the dataset manifest, and the chart. It applies the
# acceptance gates again to the committed numbers and reads no dataset file.
python3 scripts/freeze_american_baselines_results.py --check
# Task 10B: the summary of the network and the chart. It makes both again from the committed records
# and compares them. It measures nothing and reads no dataset file.
python3 scripts/freeze_american_network_results.py --check

if command -v ruff >/dev/null 2>&1; then
    ruff check python scripts .claude/hooks
fi

if command -v clang-format >/dev/null 2>&1; then
    find cpp bindings -type f \
        \( -name '*.cpp' -o -name '*.hpp' \) \
        -print0 |
        xargs -0 clang-format --dry-run --Werror
fi

if [[ "${quick}" == "true" ]]; then
    for build in build/check build/fast; do
        if [[ -d "${build}" ]]; then
            cmake --build "${build}" --parallel
            ctest --test-dir "${build}" --output-on-failure --parallel 4
        fi
    done
    exit 0
fi

cmake -S . -B build/check \
    -DDP_BUILD_PYTHON_BINDINGS=OFF \
    -DDP_WARNINGS_AS_ERRORS=ON
cmake --build build/check --parallel
ctest --test-dir build/check --output-on-failure

# The fast pricers use x86-64 vector instructions, so they are built on Linux x86-64 only. CI does
# the same in its own job.
if [[ "$(uname -sm)" == "Linux x86_64" ]]; then
    cmake -S cpp/fast -B build/fast
    cmake --build build/fast --parallel
    ctest --test-dir build/fast --output-on-failure --parallel 4
    rm -rf build/fast/small build/fast/small_dividends
    python3 scripts/generate_american_dataset.py --small \
        --output build/fast/small --expect cpp/fast/data/small_dataset.json
    python3 scripts/generate_american_dividend_dataset.py --small \
        --output build/fast/small_dividends --expect cpp/fast/data/small_dividend_dataset.json
else
    echo "skipped: the fast pricers and the dataset generator need Linux on x86-64"
fi

# The Python suite covers the pybind11 boundary and the dataset generator, so
# the full gate must run it. It is deliberately not guarded by an availability
# check: a missing pytest or a missing editable install is a failed gate, not a
# silently skipped one.
if ! python3 -c "import numpy, pyarrow, pytest, torch" >/dev/null 2>&1; then
    echo "error: full Python test dependencies are not importable; install with" \
        "python -m pip install -e '.[dev,train]'" >&2
    exit 1
fi
python3 -m pytest -q

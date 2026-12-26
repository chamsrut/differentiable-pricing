#!/usr/bin/env python3
"""Check the training labels more closely next to the exercise boundary (task 10B).

    python3 scripts/check_american_labels.py

The independent review of task 10A found two of its checks thin (DEC-054). This repeats them on the
same contract lists: with a tree of twice as many steps, and with finer grids for the vega. It takes
about 20 minutes on four cores. Each step writes one file, and a step whose file exists is skipped,
so a stopped run can be continued.
"""

import json
import subprocess
import sys
import time
import tomllib

from generate_american_dataset import (
    ALO,
    CONFIG,
    ROOT,
    as_json,
    build,
    cpu_model,
    digest,
    git,
    own_copy,
    write,
)

ARTIFACTS = ROOT / "artifacts/american-label-checks-v1"
LISTS = ("random", "near_boundary", "chain", "stress")
TREE = 262_144
GRIDS = (12_800, 25_600)

# Largest errors allowed (RMSE), from the task's specification. The vega limit is a tenth of the
# network's own limit near the boundary.
TREE_LIMIT = 1e-7
VEGA_LIMIT = 5e-5
GRID_LIMIT = VEGA_LIMIT / 2


def judge(trees: dict[str, list[dict]], grids: list[dict]) -> dict[str, dict]:
    """The largest error of each check, its limit, and whether it passed."""
    coarse, fine = (f"grid {points}" for points in GRIDS)
    vega = {line["compared"]: line["vega_error"]["rmse"] for line in grids}
    checks = {
        f"tree {TREE} with reference, {name}": (lines[0]["price_error"]["rmse"], TREE_LIMIT)
        for name, lines in trees.items()
    }
    checks[f"vega: labels with {fine}"] = (
        vega[f"labels with {fine} at the boundary"],
        VEGA_LIMIT,
    )
    checks[f"vega: {fine} with {coarse}"] = (
        vega[f"{fine} with the one before at the boundary"],
        GRID_LIMIT,
    )
    return {
        name: {"rmse": rmse, "limit": limit, "passed": rmse <= limit}
        for name, (rmse, limit) in checks.items()
    }


def main() -> None:
    if git("status", "--porcelain"):
        sys.exit("commit your changes first, so that the results belong to a commit")
    config = CONFIG.read_bytes()
    label = [str(tomllib.loads(config.decode())["alo"][name]) for name in ALO]
    program, program_sha256 = own_copy(build("dp_compare_labels"), ARTIFACTS / "programs")
    made_by = {
        "commit": git("rev-parse", "HEAD"),
        "command": "python3 scripts/check_american_labels.py",
        "config_sha256": digest(config),
        "compare_labels_sha256": program_sha256,
        "cpu": cpu_model(),
    }
    output = ARTIFACTS / digest(as_json(made_by))[:12]

    def compare(contracts: str, method: str, *sizes: int) -> list[dict]:
        path = output / f"{method}-{contracts}.jsonl"
        if not path.exists():
            start = time.monotonic()
            command = [program, ROOT / "cpp/fast/data" / f"{contracts}.csv", *label, method]
            command += map(str, sizes)
            write(path, subprocess.run(command, stdout=subprocess.PIPE, check=True).stdout)
            print(f"{path.name} after {time.monotonic() - start:.0f} s", flush=True)
        return [json.loads(line) for line in path.read_text().splitlines()]

    trees = {name: compare(name, "tree", TREE) for name in LISTS}
    grids = compare("stress", "grid", *GRIDS)
    checks = judge(trees, grids)
    write(
        output / "report.json", as_json({**made_by, "checks": checks, "tree": trees, "grid": grids})
    )
    for name, check in checks.items():
        verdict = "passed" if check["passed"] else "FAILED"
        print(f"{verdict}: {name}: {check['rmse']:.2e}, limit {check['limit']:.1e}")
    print(f"wrote {output / 'report.json'}")
    if not all(check["passed"] for check in checks.values()):
        sys.exit("a label check failed, which stops task 10B")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Measure every American pricer and check the training labels on this machine (task 10A).

    python3 scripts/run_american_baselines.py

The C++ programs are built first, so they always match the source. The errors and the label
comparison use every core. The times use one core, and nothing else should run at the same time.
Each step writes one file, and a step whose file exists is skipped, so a stopped run can be
continued. The files of another commit, build, or machine are in another directory, so they never
mix. At the end, report.json holds everything.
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

ARTIFACTS = ROOT / "artifacts/american-baselines-v1"


def main() -> None:
    if git("status", "--porcelain"):
        sys.exit("commit your changes first, so that the results belong to a commit")
    config = CONFIG.read_bytes()
    label = [str(tomllib.loads(config.decode())["alo"][name]) for name in ALO]
    benchmark, benchmark_sha256 = own_copy(build("dp_benchmark"), ARTIFACTS / "programs")
    compare, compare_sha256 = own_copy(build("dp_compare_labels"), ARTIFACTS / "programs")
    made_by = {
        "commit": git("rev-parse", "HEAD"),
        "command": "python3 scripts/run_american_baselines.py",
        "config_sha256": digest(config),
        "benchmark_sha256": benchmark_sha256,
        "compare_labels_sha256": compare_sha256,
        "cpu": cpu_model(),
    }
    output = ARTIFACTS / digest(as_json(made_by))[:12]
    steps = [
        *(("times", contracts, benchmark, ["--times"]) for contracts in ("random", "chain")),
        *(
            (kind, contracts, program, options)
            for contracts in ("random", "near_boundary", "chain", "stress")
            for kind, program, options in (
                ("labels", compare, label),
                ("errors", benchmark, ["--errors"]),
            )
        ),
    ]
    report: dict = {**made_by, "errors": {}, "times": {}, "labels": {}}
    for kind, contracts, program, options in steps:
        path = output / f"{kind}-{contracts}.jsonl"
        if not path.exists():
            start = time.monotonic()
            command = [program, ROOT / "cpp/fast/data" / f"{contracts}.csv", *options]
            write(path, subprocess.run(command, stdout=subprocess.PIPE, check=True).stdout)
            print(f"{path.name} after {time.monotonic() - start:.0f} s", flush=True)
        report[kind][contracts] = [json.loads(line) for line in path.read_text().splitlines()]
    if git("status", "--porcelain") or git("rev-parse", "HEAD") != made_by["commit"]:
        sys.exit(f"the repository changed during the run; go back to {made_by['commit']}")
    write(output / "report.json", as_json(report))
    print(f"wrote {output / 'report.json'}")


if __name__ == "__main__":
    main()

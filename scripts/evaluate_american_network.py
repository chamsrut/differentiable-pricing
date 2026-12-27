#!/usr/bin/env python3
"""The final evaluation of task 10B. Only the project owner starts it, and only once.

    python3 scripts/evaluate_american_network.py --rehearse
    python3 scripts/evaluate_american_network.py --final

``--final`` is gate 7. It prices the 200,000 contracts of the final set, which nobody has opened
before, with the chosen network, the label method, the reference, and every other pricer. It takes
half an hour to an hour on four cores. Before it opens the final set, it records its start and
pushes that to GitHub, so nobody can start it twice. It pushes the verdict and the whole report too.

If the dataset is not on this machine, it is rebuilt first, which takes a few minutes.

``--rehearse`` does the same with a few contracts of the validation set. It records nothing, pushes
nothing, and does not touch the final set. ``--final`` begins with it, so that nothing can go wrong
later for a reason that has nothing to do with the network.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import shlex
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np
from benchmark_american_network import TABLES, Pricer, baselines
from differentiable_pricing.ml.american_network_data import LABELS, read_partition
from differentiable_pricing.ml.american_network_record import add_entry, find_entries
from generate_american_dataset import ROOT, as_json, cpu_model, digest
from generate_american_dataset import write as write_file
from measure_american_network import (
    CHOSEN,
    PROCESSES,
    REFERENCE,
    Programs,
    compare_with_limits,
    describe,
    errors,
    labels_of,
    last_result,
    load_config,
    measure_model_file,
    record_gate,
    report_checks,
    signs,
    tables,
    writable,
)

REPORT: Final = ROOT / "docs/american-network-final-evaluation.json"
REHEARSAL_CONTRACTS: Final = 400

# The rivals of gate 4 that are not from task 10A.
IMPROVED_ALO: Final = tuple(
    Pricer("Improved ALO", setting) for setting in ("5/2/8/15", "5/3/8/15", "7/4/8/15", "7/5/8/15")
)
# The finest setting of this one would take two hours.
LEFT_OUT: Final = Pricer("Existing PDE", "400x200")
# The project's two original engines return only prices. Their Greeks would take five times as long.
ONLY_PRICES: Final = ("Existing tree", "Existing PDE")


class GitError(RuntimeError):
    """A command of Git failed."""


class Repository:
    """This clone, and the branch on GitHub that it belongs to."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder

    def git(self, *arguments: str) -> str:
        done = subprocess.run(["git", *arguments], cwd=self.folder, capture_output=True, text=True)
        if done.returncode != 0:
            raise GitError(f"git {arguments[0]} failed: {done.stderr.strip()}")
        return done.stdout.strip()

    def _push(self, *options: str) -> None:
        branch = self.git("rev-parse", "--abbrev-ref", "HEAD")
        remote = self.git("config", f"branch.{branch}.remote")
        target = self.git("config", f"branch.{branch}.merge")
        self.git("push", *options, remote, f"HEAD:{target}")

    def is_on_github(self) -> bool:
        """Whether GitHub has exactly this commit."""
        self.git("fetch")
        return self.git("rev-parse", "HEAD") == self.git("rev-parse", "@{upstream}")

    def check(self) -> None:
        """Afterwards, the record here is the one on GitHub, and it can be pushed."""
        if self.git("status", "--porcelain"):
            raise ValueError("commit or undo your changes first")
        if not self.is_on_github():
            raise ValueError("this clone and GitHub differ: use git pull or git push first")
        self._push("--dry-run")

    def publish(self, files: Sequence[Path], message: str) -> None:
        """Commits these files and pushes the commit. If that fails, there is no new commit."""
        before = self.git("rev-parse", "HEAD")
        names = [str(path) for path in files]
        try:
            self.git("add", "--", *names)
            self.git("commit", "--message", message, "--", *names)
            self._push()
            if not self.is_on_github():
                raise GitError("the commit is not on GitHub")
        except GitError:
            self.git("reset", "--mixed", before)
            raise


# --- Before the final set is opened ---------------------------------------------------------------


def check_gates(config: Mapping[str, Any], model_sha256: str) -> dict[str, Any]:
    """Refuses to go on unless gates 1 to 6 passed for exactly this model. Returns the choice."""
    record = ROOT / config["record"]
    if find_entries(record, "final_started"):
        raise ValueError("the final evaluation was already started, and it works only once")
    choice = find_entries(record, "choice", model_sha256=model_sha256)
    if not choice:
        raise ValueError("the committed model is not the chosen one")
    for gate in range(1, 7):
        result = last_result(config, gate, None if gate == 1 else model_sha256)
        if result is None or not result["passed"]:
            raise ValueError(f"gate {gate} has not passed for this model")
    return choice[0]


def prepare_dataset(config: Mapping[str, Any]) -> None:
    """Builds the dataset if it is not here, and compares its manifest with the frozen one."""
    folder, frozen = ROOT / config["dataset_folder"], ROOT / config["dataset_manifest"]
    if not (folder / "manifest.json").exists():
        print("the dataset is not on this machine, so it is rebuilt now", flush=True)
        script = ROOT / "scripts/generate_american_dataset.py"
        command = [sys.executable, str(script), "--output", str(folder), "--expect", str(frozen)]
        if subprocess.run(command, cwd=ROOT).returncode != 0:
            raise ValueError("the dataset could not be rebuilt")
    here, expected = (json.loads(path.read_bytes()) for path in (folder / "manifest.json", frozen))
    if here["files"] != expected["files"]:
        raise ValueError(f"{folder} does not hold the frozen dataset")


def ask_the_owner() -> None:
    if not sys.stdin.isatty():
        raise ValueError("only a person at a terminal may start the final evaluation")
    print("\nEverything works. The next step opens the final set. It can never be repeated.")
    if input("Type FINAL and press Enter to go on: ").strip() != "FINAL":
        raise ValueError("stopped, and the final set stays closed")


def announce(repository: Repository, record: Path, facts: Mapping[str, Any]) -> None:
    """Records the start on GitHub. Only after this may the final set be opened."""
    before = record.read_bytes()
    add_entry(record, "final_started", facts, once={})
    try:
        repository.publish([record], "results: start the final evaluation of task 10B")
    except GitError:
        record.write_bytes(before)
        raise


def read_final(dataset: Path, manifest: Path) -> np.ndarray:
    """The final set. Each file is read once and compared with its frozen digest at that moment."""
    files = json.loads(manifest.read_bytes())["files"]
    parts = []
    for name in sorted(name for name in files if name.split("/")[0] == "final"):
        content = (dataset / name).read_bytes()
        if hashlib.sha256(content).hexdigest() != files[name]["sha256"]:
            raise ValueError(f"{name} is not the frozen file")
        parts.append(np.load(io.BytesIO(content), allow_pickle=False))
    return np.concatenate(parts)


# --- The evaluation -------------------------------------------------------------------------------


def evaluate_network(
    config: Mapping[str, Any], programs: Programs, model: Path, rows: np.ndarray
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Gate 7: the errors of the network against the reference.

    Returns the report, the results of the network, and those of the reference.
    """

    def compare(contracts: np.ndarray) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
        results = programs.price("Network", model, contracts)
        reference = programs.price(*REFERENCE, contracts)
        covered = results[:, 3] == 1.0
        labels = labels_of(contracts)
        pairs = {
            "network against reference": (results, reference),
            "network against labels": (results, labels),
            "labels against reference": (labels, reference),
        }
        contracts = contracts[covered]
        found = {}
        for name, (first, second) in pairs.items():
            first, second = first[covered], second[covered]
            found[name] = tables(contracts, errors(contracts, first, second))
            found[name]["signs"] = signs(contracts, first, second)
        return {"left_to_alo": int((~covered).sum()), **found}, results, reference

    report, results, reference = compare(rows)
    if report["left_to_alo"]:
        raise ValueError("the network does not cover all contracts of its own range")
    near, _, _ = compare(programs.move_near_boundary(rows, config))
    checks = compare_with_limits(
        report["network against reference"]["all"], config["limits"]["all"]
    )
    passed = report_checks("final set", checks)
    report = {"contracts": len(rows), "all": report, "near_boundary": near, "checks": checks}
    return {**report, "passed": passed}, results, reference


def other_pricers() -> dict[Pricer, float]:
    """Every rival with a rough time per contract in nanoseconds, the fastest first."""
    known = baselines()
    del known[LEFT_OUT]
    known.update(dict.fromkeys((*TABLES, *IMPROVED_ALO), 5e3))
    return dict(sorted(known.items(), key=lambda pair: pair[1]))


def evaluate_rival(
    programs: Programs,
    pricer: Pricer,
    ns: float,
    rows: np.ndarray,
    reference: np.ndarray,
    network: np.ndarray,
) -> dict[str, Any]:
    """The errors of another pricer on the contracts that it covers, and the network's there."""
    greeks = pricer.method not in ONLY_PRICES
    # A slow pricer reports about once a minute, which also keeps a cloud machine awake.
    pieces = math.ceil(len(rows) * ns * 1e-9 / PROCESSES / 60.0)
    results = []
    for number, piece in enumerate(np.array_split(rows, pieces), 1):
        results.append(programs.price(*pricer, piece, greeks=greeks))
        if pieces > 1:
            print(f"  {pricer.method} {pricer.setting}: {number} of {pieces}", flush=True)
    found = np.concatenate(results)
    covered = found[:, 3] == 1.0
    own = errors(rows[covered], found[covered], reference[covered])
    networks = errors(rows[covered], network[covered], reference[covered])
    names = LABELS if greeks else LABELS[:1]
    return {
        "method": pricer.method,
        "setting": pricer.setting,
        "contracts": int(covered.sum()),
        "errors": {name: describe(own[:, index]) for index, name in enumerate(names)},
        "network_price_rmse": describe(networks[:, 0])["rmse"],
    }


def evaluate_rivals(
    programs: Programs,
    rivals: Mapping[Pricer, float],
    rows: np.ndarray,
    reference: np.ndarray,
    network: np.ndarray,
) -> list[dict[str, Any]]:
    lines = []
    start = time.monotonic()
    for pricer, ns in rivals.items():
        lines.append(evaluate_rival(programs, pricer, ns, rows, reference, network))
        error = lines[-1]["errors"]["price"]["rmse"]
        seconds = time.monotonic() - start
        print(
            f"{len(lines)}/{len(rivals)} after {seconds:.0f} s: "
            f"{pricer.method} {pricer.setting}, price RMSE {error:.2e}",
            flush=True,
        )
    return lines


# --- Commands -------------------------------------------------------------------------------------


def rehearse(config: Mapping[str, Any], programs: Programs, model: Path, contracts: int) -> None:
    """Every step of the evaluation, with a few contracts of the validation set."""
    print(f"rehearsal with {contracts} contracts of the validation set", flush=True)
    if not measure_model_file(config, programs, model)["passed"]:
        raise ValueError("C++ and Python do not agree on this machine")
    rows = read_partition(
        ROOT / config["dataset_folder"], ROOT / config["dataset_manifest"], "validation"
    )[:contracts]
    report, network, reference = evaluate_network(config, programs, model, rows)
    lines = evaluate_rivals(programs, other_pricers(), rows, reference, network)
    as_json(writable({**report, "rivals": lines}))


def final(config: Mapping[str, Any], programs: Programs, model: Path) -> bool:
    record, repository = ROOT / config["record"], Repository(ROOT)
    model_sha256 = digest((model / "manifest.txt").read_bytes())
    repository.check()
    choice = check_gates(config, model_sha256)
    prepare_dataset(config)
    rehearse(config, programs, model, REHEARSAL_CONTRACTS)
    ask_the_owner()

    about = {"attempt": choice["attempt"], "model_sha256": model_sha256}
    commit = repository.git("rev-parse", "HEAD")
    facts = {
        **about,
        "commit": commit,
        "config_sha256": config["sha256"],
        "command": shlex.join(["python3", *sys.argv]),
        "programs": programs.digests,
        "cpu": cpu_model(),
    }
    announce(repository, record, facts)
    print("the start is on GitHub, so the final set is opened now", flush=True)

    rows = read_final(ROOT / config["dataset_folder"], ROOT / config["dataset_manifest"])
    report, network, reference = evaluate_network(config, programs, model, rows)
    folder = ROOT / config["output"] / "final"
    passed = record_gate(config, programs, commit, 7, folder / "network.json", about, report)
    write_file(REPORT, as_json(writable({**facts, **report, "rivals": []})))
    save(repository, [record, REPORT], "results: record gate 7 of task 10B")

    lines = evaluate_rivals(programs, other_pricers(), rows, reference, network)
    content = as_json(writable({**facts, **report, "rivals": lines}))
    write_file(REPORT, content)
    entry = {**about, "report": str(REPORT.relative_to(ROOT)), "report_sha256": digest(content)}
    add_entry(record, "final_finished", entry, once={})
    save(repository, [record, REPORT], "results: add the final evaluation of task 10B")
    return passed


def save(repository: Repository, files: Sequence[Path], message: str) -> None:
    """Pushes results. The final set is open, so a failure must not end the evaluation."""
    try:
        repository.publish(files, message)
        print("the results are on GitHub", flush=True)
    except GitError as error:
        names = shlex.join(str(path.relative_to(repository.folder)) for path in files)
        print(f"{error}\nThe results are only on this machine. Save them with these commands:")
        print(f"git add {names}\ngit commit -m {shlex.quote(message)}\ngit push", flush=True)


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--rehearse", action="store_true")
    what.add_argument("--final", action="store_true")
    options = parser.parse_args(arguments)

    config = load_config()
    programs = Programs(ROOT / config["output"] / "final/programs")
    try:
        if options.rehearse:
            prepare_dataset(config)
            rehearse(config, programs, CHOSEN, REHEARSAL_CONTRACTS)
            print("the rehearsal worked")
            return
        passed = final(config, programs, CHOSEN)
    except (ValueError, GitError) as error:
        sys.exit(str(error))
    print(f"gate 7 {'passed' if passed else 'FAILED'}: the final evaluation is done")


if __name__ == "__main__":
    main()

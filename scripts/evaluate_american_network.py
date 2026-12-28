#!/usr/bin/env python3
"""The final evaluation of task 10B. Only the project owner starts it, and only once.

    python3 scripts/evaluate_american_network.py --rehearse
    python3 scripts/evaluate_american_network.py --final

``--final`` is gate 7. It prices the 200,000 contracts of the final set, which nobody has opened
before, with the chosen network, the label method, the reference, and every other pricer. It takes
half an hour to an hour on four cores. Before it opens the final set, it records its start and
pushes that to GitHub, so nobody can start it twice. It pushes the verdict and the whole report too.
If it is stopped, the same command on the same machine goes on from there.

If the dataset is not on this machine, it is rebuilt first, which takes a few minutes.

``--rehearse`` does the same with a few contracts of the validation set. It records nothing, pushes
nothing, and does not touch the final set. ``--final`` begins with it, so that nothing can go wrong
later for a reason that has nothing to do with the network.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import math
import shlex
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np
from benchmark_american_network import TABLES, Pricer, baselines
from differentiable_pricing.ml.american_network_data import LABELS, read_partition
from differentiable_pricing.ml.american_network_record import add_entry, find_entries, locked
from freeze_american_network_results import SPEED
from generate_american_dataset import ROOT, as_json, cpu_model, digest
from generate_american_dataset import write as write_file
from measure_american_network import (
    CHOSEN,
    PROCESSES,
    REFERENCE,
    Programs,
    check_dataset,
    compare_with_limits,
    describe,
    errors,
    labels_of,
    load_config,
    measure_model_file,
    record_gate,
    report_checks,
    require_gates,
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


ALREADY_STARTED: Final = "the final evaluation was already started, and it works only once"
GO_ON: Final = (
    "Nothing is lost. Start the same command again, and it goes on from here.\n"
    "If GitHub has newer commits, use git pull --no-rebase first."
)
# What decides the prices and the limits, so it must not change while the evaluation is stopped.
FIXED: Final = ("CMakeLists.txt", "cmake", "configs", "cpp")
# A mistake here can still be repaired after a stop. The report then names the changed files.
REPAIRABLE: Final = ("python/src", "scripts")
# A pricer that one of these signals stops is not broken.
FROM_OUTSIDE: Final = (signal.SIGHUP, signal.SIGINT, signal.SIGKILL, signal.SIGTERM)
# After these many seconds, another try to reach GitHub.
WAITS: Final = (2.0, 10.0, 30.0)


class GitError(RuntimeError):
    """A command of Git failed."""


class CannotGoOnError(RuntimeError):
    """Starting the same command again does not help."""


class Repository:
    """This clone, and the branch on GitHub that it belongs to."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder

    def git(self, *arguments: str) -> str:
        done = subprocess.run(["git", *arguments], cwd=self.folder, capture_output=True, text=True)
        if done.returncode != 0:
            raise GitError(f"git {arguments[0]} failed: {done.stderr.strip()}")
        return done.stdout.strip()

    def _upstream(self) -> tuple[str, str]:
        """The name of the remote, and of the branch there."""
        branch = self.git("rev-parse", "--abbrev-ref", "HEAD")
        return (
            self.git("config", f"branch.{branch}.remote"),
            self.git("config", f"branch.{branch}.merge"),
        )

    def _push(self, *options: str) -> None:
        remote, branch = self._upstream()
        self.git("push", *options, remote, f"HEAD:{branch}")

    def _fetch(self) -> None:
        """Gets the state of every branch on GitHub."""
        remote, _ = self._upstream()
        for wait in (*WAITS, None):
            try:
                self.git("fetch", remote, f"+refs/heads/*:refs/remotes/{remote}/*")
                return
            except GitError:
                if wait is None:
                    raise
                time.sleep(wait)

    def starts(self, record: Path) -> list[dict[str, Any]]:
        """What the record says about a start of the evaluation, on every branch on GitHub."""
        remote, _ = self._upstream()
        name = record.relative_to(self.folder).as_posix()
        found = []
        for branch in self.git(
            "for-each-ref", "--format=%(refname)", f"refs/remotes/{remote}"
        ).split():
            if self.git("ls-tree", branch, name):
                entries = map(json.loads, self.git("show", f"{branch}:{name}").splitlines())
                found += [entry for entry in entries if entry["event"] == "final_started"]
        return found

    def changed_since(self, commit: str, names: Sequence[str]) -> list[str]:
        """The files under these names that differ from a commit, with both names of a moved one."""
        return self.git("diff", "--name-only", "--no-renames", commit, "--", *names).splitlines()

    def check(self, record: Path) -> None:
        """Refuses to go on unless this clone equals GitHub, can push, and nobody has started."""
        if self.git("status", "--porcelain"):
            raise ValueError("commit or undo your changes first")
        self._fetch()
        if self.git("rev-parse", "HEAD") != self.git("rev-parse", "@{upstream}"):
            raise ValueError("this clone and GitHub differ: use git pull or git push first")
        if self.starts(record):
            raise ValueError(ALREADY_STARTED)
        self._push("--dry-run")

    def publish(self, files: Sequence[Path], message: str) -> None:
        """Commits these files if they have changed, and pushes. It can be repeated after an error.

        Afterwards, GitHub certainly has them.
        """
        names = [str(path) for path in files]
        self.git("add", "--", *names)
        if self.git("diff", "--cached", "--name-only", "--", *names):
            self.git("commit", "--message", message, "--", *names)
        problem = "GitHub does not have the commit"
        try:
            self._push()
        except GitError as error:
            problem = str(error)  # and yet the commit may have arrived
        self._fetch()
        if self.git("merge-base", "HEAD", "@{upstream}") != self.git("rev-parse", "HEAD"):
            raise GitError(problem)


# --- Before the final set is opened ---------------------------------------------------------------


def check_choice(config: Mapping[str, Any], model_sha256: str) -> int:
    """Refuses to go on unless this model was chosen and passed gates 1 to 6. Returns its attempt"""
    choice = find_entries(ROOT / config["record"], "choice", model_sha256=model_sha256)
    if not choice:
        raise ValueError("the committed model is not the chosen one")
    require_gates(config, range(1, 7), model_sha256)
    return int(choice[0]["attempt"])


def prepare_dataset(config: Mapping[str, Any]) -> None:
    """Builds the dataset if it is not here."""
    folder, frozen = ROOT / config["dataset_folder"], ROOT / config["dataset_manifest"]
    if not (folder / "manifest.json").exists():
        print("the dataset is not on this machine, so it is rebuilt now", flush=True)
        script = ROOT / "scripts/generate_american_dataset.py"
        command = [sys.executable, str(script), "--output", str(folder), "--expect", str(frozen)]
        if subprocess.run(command, cwd=ROOT).returncode != 0:
            raise ValueError("the dataset could not be rebuilt")
    check_dataset(config)


def ask_the_owner() -> None:
    if not sys.stdin.isatty():
        raise ValueError("only a person at a terminal may start the final evaluation")
    print("\nEverything works. The next step opens the final set. It can never be repeated.")
    if input("Type FINAL and press Enter to go on: ").strip() != "FINAL":
        raise ValueError("stopped, and the final set stays closed")


@contextlib.contextmanager
def only_one(folder: Path) -> Iterator[None]:
    """Keeps out a second start on this machine while the first one is still at work."""
    folder.mkdir(parents=True, exist_ok=True)
    with contextlib.ExitStack() as stack:
        try:
            stack.enter_context(locked(folder, wait=False))
        except RuntimeError:
            raise CannotGoOnError(
                "the final evaluation is still running on this machine, maybe in another terminal. "
                "Let it finish."
            ) from None
        yield


def started_here(record: Path, state: Path) -> dict[str, Any] | None:
    """What this clone recorded when it started the evaluation, or nothing if nobody has started.

    ``state`` is a file that exists only in the clone that started it.
    """
    found = find_entries(record, "final_started")
    if not found:
        return None
    facts = json.loads(state.read_bytes()) if state.exists() else {}
    if not facts or any(found[0].get(name) != value for name, value in facts.items()):
        raise ValueError(ALREADY_STARTED)
    return facts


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


def once(path: Path, compute: Callable[[], np.ndarray]) -> np.ndarray:
    """What ``compute`` returns. If the evaluation goes on later, it comes from this file."""
    if not path.exists():
        buffer = io.BytesIO()
        np.save(buffer, compute(), allow_pickle=False)
        write_file(path, buffer.getvalue())
    return np.load(path, allow_pickle=False)


def evaluate_network(
    config: Mapping[str, Any], programs: Programs, model: Path, rows: np.ndarray, folder: Path
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Gate 7: the errors of the network against the reference.

    Returns the report, the results of the network, and those of the reference.
    """

    def compare(name: str, contracts: np.ndarray) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
        results = once(
            folder / f"{name}-network.npy", lambda: programs.price("Network", model, contracts)
        )
        reference = once(
            folder / f"{name}-reference.npy", lambda: programs.price(*REFERENCE, contracts)
        )
        covered = results[:, 3] == 1.0
        labels = labels_of(contracts)
        pairs = {
            "network against reference": (results, reference),
            "network against labels": (results, labels),
            "labels against reference": (labels, reference),
        }
        contracts = contracts[covered]
        found = {}
        for title, (first, second) in pairs.items():
            first, second = first[covered], second[covered]
            found[title] = tables(contracts, errors(contracts, first, second))
            found[title]["signs"] = signs(contracts, first, second)
        return {"left_to_alo": int((~covered).sum()), **found}, results, reference

    report, results, reference = compare("all", rows)
    if report["left_to_alo"]:
        raise ValueError("the network does not cover all contracts of its own range")
    moved = once(folder / "near-boundary.npy", lambda: programs.move_near_boundary(rows, config))
    near, _, _ = compare("near-boundary", moved)
    checks = compare_with_limits(
        report["network against reference"]["all"], config["limits"]["all"]
    )
    passed = all(check["passed"] for check in checks.values())
    report = {"contracts": len(rows), "all": report, "near_boundary": near, "checks": checks}
    return {**report, "passed": passed}, results, reference


def other_pricers() -> dict[Pricer, float]:
    """Every rival with a rough time per contract in nanoseconds, the fastest first."""
    known = baselines()
    del known[LEFT_OUT]
    known.update(dict.fromkeys((*TABLES, *IMPROVED_ALO, *rivals_in_gate_4()), 5e3))
    return dict(sorted(known.items(), key=lambda pair: pair[1]))


def rivals_in_gate_4() -> list[Pricer]:
    """The settings of ALO that were the closest rivals in the speed comparison."""
    path = ROOT / SPEED
    if not path.exists():  # before the choice, for a rehearsal
        return []
    rivals = [
        rivals["ALO"]
        for network in json.loads(path.read_bytes())["networks"]
        for rivals in network["rivals"].values()
    ]
    found = {Pricer(rival["method"], rival["setting"]) for rival in rivals if rival is not None}
    return sorted(pricer for pricer in found if pricer.method == "Improved ALO")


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
    names = LABELS if greeks else LABELS[:1]
    priced = np.isfinite(found[:, : len(names)]).all(axis=1)
    covered = (found[:, 3] == 1.0) & priced
    own = errors(rows[covered], found[covered], reference[covered])
    networks = errors(rows[covered], network[covered], reference[covered])
    return {
        "method": pricer.method,
        "setting": pricer.setting,
        "contracts": int(covered.sum()),
        "gave_no_number": int(((found[:, 3] == 1.0) & ~priced).sum()),
        "errors": {name: describe(own[:, index]) for index, name in enumerate(names)},
        "network_price_rmse": describe(networks[:, 0])["rmse"],
    }


def evaluate_rivals(
    programs: Programs,
    rivals: Mapping[Pricer, float],
    rows: np.ndarray,
    reference: np.ndarray,
    network: np.ndarray,
    folder: Path,
) -> list[dict[str, Any]]:
    """One line per pricer. A pricer that breaks is listed as such, and the others go on."""
    lines = []
    start = time.monotonic()
    for pricer, ns in rivals.items():
        path = folder / f"{pricer.method} {pricer.setting}.json".replace("/", "-")
        if path.exists():
            line = json.loads(path.read_bytes())
        else:
            try:
                line = evaluate_rival(programs, pricer, ns, rows, reference, network)
                write_file(path, as_json(writable(line)))
            except subprocess.CalledProcessError as error:
                if -error.returncode in FROM_OUTSIDE:
                    raise  # it gets another try when the evaluation goes on
                failed = f"its program ended with code {error.returncode}"
                line = {"method": pricer.method, "setting": pricer.setting, "failed": failed}
        lines.append(line)
        seconds = time.monotonic() - start
        result = line.get("failed") or f"price RMSE {line['errors']['price']['rmse']:.2e}"
        print(
            f"{len(lines)}/{len(rivals)} after {seconds:.0f} s: "
            f"{pricer.method} {pricer.setting}, {result}",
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
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        report, network, reference = evaluate_network(config, programs, model, rows, folder)
        lines = evaluate_rivals(programs, other_pricers(), rows, reference, network, folder)
    if any("failed" in line for line in lines):
        raise ValueError("not every pricer works on this machine")
    as_json(writable({**report, "rivals": lines}))


def final(config: Mapping[str, Any], programs: Programs, model: Path) -> bool:
    """Gate 7, and the comparison with all other pricers. Every step is done only once."""
    folder = ROOT / config["output"] / "final/run"
    with only_one(folder):
        return start_or_go_on(config, programs, model, folder)


def start_or_go_on(
    config: Mapping[str, Any], programs: Programs, model: Path, folder: Path
) -> bool:
    record, repository = ROOT / config["record"], Repository(ROOT)
    model_sha256 = digest((model / "manifest.txt").read_bytes())

    facts = started_here(record, folder / "start.json")
    if facts is None:
        repository.check(record)
        attempt = check_choice(config, model_sha256)
        prepare_dataset(config)
        rehearse(config, programs, model, REHEARSAL_CONTRACTS)
        ask_the_owner()
        facts = {
            "attempt": attempt,
            "model_sha256": model_sha256,
            "commit": repository.git("rev-parse", "HEAD"),
            "config_sha256": config["sha256"],
            "command": shlex.join(["python3", *sys.argv]),
            "programs": dict(programs.digests),
            "cpu": cpu_model(),
        }
        write_file(folder / "start.json", as_json(facts))
        add_entry(record, "final_started", facts, once={})
    elif changed := repository.changed_since(facts["commit"], FIXED):
        raise ValueError(
            f"{', '.join(changed)} changed since the final evaluation was started. This brings the "
            f"old files back: git restore --source={facts['commit']} --staged --worktree -- "
            f"{shlex.join(changed)}"
        )
    elif facts["model_sha256"] != model_sha256:
        raise ValueError("the model has changed since the final evaluation was started")
    else:
        print("this goes on with the evaluation that was started here", flush=True)
        prepare_dataset(config)
        for program in facts["programs"]:
            programs.path(program)
    repository.publish([record], "results: start the final evaluation of task 10B")
    contracts = folder / "contracts.npy"
    if not contracts.exists():
        own = find_entries(record, "final_started")
        if any(start not in own for start in repository.starts(record)):
            raise CannotGoOnError(ALREADY_STARTED)
    print("the start is on GitHub, so the final set is opened now", flush=True)

    rows = once(
        contracts,
        lambda: read_final(ROOT / config["dataset_folder"], ROOT / config["dataset_manifest"]),
    )
    report, network, reference = evaluate_network(config, programs, model, rows, folder)
    report["changed_since_the_start"] = repository.changed_since(facts["commit"], REPAIRABLE)
    report_checks("final set", report["checks"])
    about = {"attempt": facts["attempt"], "model_sha256": model_sha256}
    if not find_entries(record, "gate", gate=7):
        record_gate(config, programs, facts["commit"], 7, folder / "network.json", about, report)
    if not find_entries(record, "final_finished"):
        write_file(REPORT, as_json(writable({**facts, **report, "rivals": []})))
        try:
            repository.publish([record, REPORT], "results: record gate 7 of task 10B")
        except GitError as error:
            print(f"{error}\nThe verdict is only on this machine so far. The rest goes on.")
        lines = evaluate_rivals(programs, other_pricers(), rows, reference, network, folder)
        content = as_json(writable({**facts, **report, "rivals": lines}))
        write_file(REPORT, content)
        entry = {**about, "report": str(REPORT.relative_to(ROOT)), "report_sha256": digest(content)}
        add_entry(record, "final_finished", entry, once={})
    repository.publish([record, REPORT], "results: add the final evaluation of task 10B")
    print("all results are on GitHub", flush=True)
    return bool(report["passed"])


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--rehearse", action="store_true")
    what.add_argument("--final", action="store_true")
    options = parser.parse_args(arguments)

    config = load_config()
    folder = ROOT / config["output"] / "final"
    programs = Programs(folder / "programs")
    try:
        if options.rehearse:
            prepare_dataset(config)
            rehearse(config, programs, CHOSEN, REHEARSAL_CONTRACTS)
            print("the rehearsal worked")
            return
        passed = final(config, programs, CHOSEN)
    except (KeyboardInterrupt, OSError, RuntimeError, ValueError, subprocess.SubprocessError) as e:
        started = find_entries(ROOT / config["record"], "final_started")
        here = bool(started) and (folder / "run/start.json").exists()
        stopped = here and not isinstance(e, CannotGoOnError)
        sys.exit("\n".join([str(e) or "stopped", *([GO_ON] if stopped else [])]))
    print(f"gate 7 {'passed' if passed else 'FAILED'}: the final evaluation is done")


if __name__ == "__main__":
    main()

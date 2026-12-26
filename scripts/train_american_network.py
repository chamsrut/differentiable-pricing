#!/usr/bin/env python3
"""Train one small network for American options (task 10B).

    python3 scripts/train_american_network.py ATTEMPT
    python3 scripts/train_american_network.py ATTEMPT --form FORM --hidden 64 64 --reason "..."

The first form is for attempts that configs/american_network_v1.toml describes. The second is for
those whose design depends on earlier results. An attempt takes up to three hours on four cores.

It writes an entry to the record of task 10B when it starts and when it ends, saves its state after
every step, and continues from there when it is started again. Only the training and validation sets
are read.
"""

from __future__ import annotations

import argparse
import math
import os
import platform
import shlex
import sys
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any, Final

import numpy as np
import torch
from differentiable_pricing.ml.american_network import FORMS, Network, weight_count
from differentiable_pricing.ml.american_network_data import can_exercise_early, read_partition
from differentiable_pricing.ml.american_network_file import write_model
from differentiable_pricing.ml.american_network_record import add_entry, find_entries, locked
from differentiable_pricing.ml.american_network_training import (
    Examples,
    Goal,
    Settings,
    State,
    Trainer,
    make_examples,
    new_network,
)
from generate_american_dataset import ROOT, as_json, cpu_model, digest
from generate_american_dataset import write as write_file
from measure_american_network import CONFIG, Programs, load_config, require_clean_tree

LAST_TRAINING_ATTEMPT: Final = 8  # the others are weight edits
TEST_VECTORS: Final = 300
# The code that decides what a training run does.
TRAINING_CODE: Final = (
    "python/src/differentiable_pricing/ml/american_network.py",
    "python/src/differentiable_pricing/ml/american_network_data.py",
    "python/src/differentiable_pricing/ml/american_network_training.py",
    "scripts/train_american_network.py",
)


@dataclass(frozen=True)
class Attempt:
    number: int
    form: str
    hidden: tuple[int, ...]
    reason: str


def find_attempt(config: Mapping[str, Any], options: argparse.Namespace) -> Attempt:
    """The design of an attempt: from the configuration or the command line, never from both."""
    if not 1 <= options.attempt <= LAST_TRAINING_ATTEMPT:
        raise ValueError(f"training runs have the numbers 1 to {LAST_TRAINING_ATTEMPT}")
    given = (options.form, options.hidden, options.reason)
    for planned in config["attempts"]:
        if planned["number"] == options.attempt:
            if any(given):
                raise ValueError("the configuration already describes this attempt")
            return Attempt(
                options.attempt, planned["form"], tuple(planned["hidden"]), planned["reason"]
            )
    if not all(given):
        raise ValueError("this attempt needs --form, --hidden, and --reason")
    return Attempt(options.attempt, options.form, tuple(options.hidden), options.reason)


def error_limits(config: Mapping[str, Any]) -> dict[str, float]:
    """What each error is divided by in training."""
    everywhere, near = config["limits"]["all"], config["limits"]["near_boundary"]
    return {
        "price": everywhere["price_rmse"],
        "delta": everywhere["delta_rmse"],
        "vega": everywhere["vega_rmse"],
        "boundary_price": near["price_rmse"],
        "boundary_delta": near["delta_rmse"],
    }


def training_settings(training: Mapping[str, Any]) -> Settings:
    names = {field.name for field in fields(Settings)}
    values = {name: value for name, value in training.items() if name in names}
    return Settings(seconds=training["hours"] * 3600.0, **values)


# --- The state of a run ---------------------------------------------------------------------------


def save_state(path: Path, state: State) -> None:
    """Replaces the file in one step, so that a crash leaves either the old state or the new one."""
    partial = path.with_suffix(".partial")
    with partial.open("wb") as stream:
        torch.save(asdict(state), stream)
        stream.flush()
        os.fsync(stream.fileno())
    partial.replace(path)


def load_state(path: Path) -> State:
    return State(**torch.load(path, weights_only=True))


# --- One attempt ----------------------------------------------------------------------------------


def train(
    attempt: Attempt,
    config: Mapping[str, Any],
    rows: np.ndarray,
    validation_rows: np.ndarray,
    programs: Programs,
    folder: Path,
) -> tuple[Network, State]:
    """Trains until the time is over and returns the best network on the validation set."""
    start = time.monotonic()

    def prepare(contracts: np.ndarray) -> Examples:
        early = contracts[can_exercise_early(contracts)]
        boundaries = programs.boundaries(early, config) if attempt.form == "premium" else None
        return make_examples(attempt.form, early, boundaries)

    examples, validation = prepare(rows), prepare(validation_rows)
    trainer = Trainer(
        new_network(attempt.form, attempt.hidden, examples),
        Goal(attempt.form, error_limits(config)),
        training_settings(config["training"]),
        examples,
        validation,
        len(validation_rows),
        config["training"]["seed"] + attempt.number,
    )
    path = folder / "state.pt"
    if path.exists():
        trainer.resume(load_state(path))
        print(f"continues after {trainer.state.seconds:.0f} s of training", flush=True)
    print(f"{len(examples)} contracts ready after {time.monotonic() - start:.0f} s", flush=True)

    def report(line: dict[str, Any]) -> None:
        text = " ".join(
            f"{name} {value:.3g}" if isinstance(value, float) else f"{name} {value}"
            for name, value in line.items()
        )
        print(text, flush=True)

    trainer.run(report, lambda state: save_state(path, state))
    state = trainer.state
    if state.best_parameters is None:
        raise RuntimeError("the training ended before its first measurement")
    return replace(trainer.network, parameters=state.best_parameters), state


def check_order(record: Path, attempt: Attempt, config: Mapping[str, Any]) -> None:
    """Refuses an attempt whose turn has not come: gate 1 comes first, then attempts 1 and 2."""
    if not find_entries(record, "gate", gate=1, passed=True, config_sha256=config["sha256"]):
        raise ValueError("gate 1 has not passed yet: run measure_american_network.py formula")
    if attempt.number <= 2:
        return
    found = []
    for number in (1, 2):
        measured = find_entries(record, "gate", gate=3, attempt=number)
        if not measured:
            raise ValueError(f"first measure the accuracy of attempt {number}")
        found.append(measured[-1]["checks"]["all"]["price_rmse"]["value"])
    limit = config["early_stop"]["price_rmse"]
    if not any(isinstance(value, float) and value <= limit for value in found):
        raise ValueError("neither attempt 1 nor attempt 2 is accurate enough: the task stops here")


def start_or_continue(
    record: Path, attempt: Attempt, facts: Mapping[str, Any], *, has_state: bool
) -> None:
    """Records the start. A second start must be the same attempt with the same code."""
    if find_entries(record, "attempt_finished", attempt=attempt.number):
        raise ValueError(f"attempt {attempt.number} is already finished")
    starts = find_entries(record, "attempt_started", attempt=attempt.number)
    if not starts:
        if has_state:
            raise ValueError("a saved state exists, but the record has no start of this attempt")
        add_entry(record, "attempt_started", facts)
        return
    for name in ("form", "hidden", "seed", "config_sha256", "code_sha256", "training_rows"):
        if starts[0][name] != facts[name]:
            raise ValueError(f"attempt {attempt.number} started with another {name}")
    how = "from its saved state" if has_state else "from the beginning, because its state was lost"
    add_entry(record, "attempt_continued", {**facts, "how": how})


def begin(
    attempt: Attempt, config: Mapping[str, Any], folder: Path
) -> tuple[np.ndarray, np.ndarray, str]:
    """Checks that the attempt may run, reads the data, and records the start.

    Returns the training rows, the validation rows, and the commit.
    """
    record = ROOT / config["record"]
    check_order(record, attempt, config)
    commit = require_clean_tree(config)
    dataset, manifest = ROOT / config["dataset_folder"], ROOT / config["dataset_manifest"]
    rows = read_partition(dataset, manifest, "train")
    validation = read_partition(dataset, manifest, "validation")
    facts = {
        "attempt": attempt.number,
        "kind": "training",
        "form": attempt.form,
        "hidden": list(attempt.hidden),
        "reason": attempt.reason,
        "seed": config["training"]["seed"] + attempt.number,
        "training_rows": int(can_exercise_early(rows).sum()),
        "config_sha256": config["sha256"],
        "code_sha256": digest(b"".join((ROOT / name).read_bytes() for name in TRAINING_CODE)),
        "commit": commit,
        "command": shlex.join(["python3", *sys.argv]),
        "cpu": cpu_model(),
        "cores": os.cpu_count(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
    }
    start_or_continue(record, attempt, facts, has_state=(folder / "state.pt").exists())
    return rows, validation, commit


def run(
    attempt: Attempt,
    config: Mapping[str, Any],
    folder: Path,
    rows: np.ndarray,
    validation: np.ndarray,
    commit: str,
) -> None:
    """Trains, writes the model file, and records the end."""
    programs = Programs(folder / "programs")
    network, state = train(attempt, config, rows, validation, programs, folder)
    dataset_settings = config["dataset_settings"]
    write_model(
        folder / "model",
        network,
        strata=dataset_settings["strata"],
        largest_deviation=dataset_settings["sampling"]["largest_deviation"],
        test_contracts=rows[:TEST_VECTORS],
        notes={
            "name": f"{config['name']} attempt {attempt.number}",
            "dataset": config["dataset"],
            "attempt": str(attempt.number),
            "selected_step": state.best_step,
            "source": "scripts/train_american_network.py",
            "commit": commit,
            "limits": f"{CONFIG.relative_to(ROOT)} {config['sha256']}",
        },
    )
    write_file(folder / "history.json", as_json({"steps": state.history}))
    result = {
        "attempt": attempt.number,
        "weights": weight_count(network.widths),
        "validation_price_rmse": state.best_rmse,
        "selected_step": state.best_step,
        "last_step": state.history[-1]["step"],
        "seconds": round(state.seconds),
        "model_sha256": digest((folder / "model/manifest.txt").read_bytes()),
        "programs": programs.digests,
    }
    if not math.isfinite(state.best_rmse):
        raise RuntimeError("the training gave no usable network")
    add_entry(ROOT / config["record"], "attempt_finished", result)
    print(f"attempt {attempt.number}: price RMSE {state.best_rmse:.2e} at {state.best_step}")


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("attempt", type=int)
    parser.add_argument("--form", choices=FORMS)
    parser.add_argument("--hidden", type=int, nargs="+")
    parser.add_argument("--reason")
    options = parser.parse_args(arguments)

    config = load_config()
    try:
        attempt = find_attempt(config, options)
    except ValueError as error:
        parser.error(str(error))
    folder = ROOT / config["output"] / f"attempt-{attempt.number:02d}"
    folder.mkdir(parents=True, exist_ok=True)
    with locked(folder, wait=False):
        try:
            data = begin(attempt, config, folder)
        except ValueError as error:
            sys.exit(str(error))
        run(attempt, config, folder, *data)


if __name__ == "__main__":
    main()

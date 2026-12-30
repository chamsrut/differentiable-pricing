#!/usr/bin/env python3
"""Train one small network for American options on stocks with cash dividends (task 10C).

    python3 scripts/train_american_dividend_network.py ATTEMPT
    python3 scripts/train_american_dividend_network.py ATTEMPT --form F --widths W --reason "..."

The first form is for the attempts that configs/american_dividend_network_v1.toml describes. The
second is for those whose design depends on earlier results. An attempt takes up to two hours. It
uses every core that this process may use, so with taskset, several can share a machine.

It writes an entry to the record of task 10C when it starts and when it ends, saves its state after
every step, and continues from there when it is started again. Only the training and validation sets
are read.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import shlex
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, fields
from functools import partial
from pathlib import Path
from typing import Any, Final

import numpy as np
import torch
from american_dividend_config import NETWORKS, RANGE, flat, load_networks
from differentiable_pricing.ml import american_dividend_network as correction
from differentiable_pricing.ml import american_dividend_plain as plain
from differentiable_pricing.ml.american_dividend_file import as_stored, write_model
from differentiable_pricing.ml.american_dividend_pricer import Pricer
from differentiable_pricing.ml.american_dividend_training import (
    CorrectionShare,
    Examples,
    Goal,
    Settings,
    Share,
    State,
    Trainer,
    examples_of,
)
from differentiable_pricing.ml.american_network_data import read_partition
from differentiable_pricing.ml.american_network_record import add_entry, find_entries, locked
from generate_american_dataset import ROOT, as_json, build, cpu_model, digest, own_copy
from generate_american_dataset import write as write_file
from measure_american_network import require_clean_tree
from torch import Tensor

ATTEMPTS: Final = 10
TEST_VECTORS: Final = 200
LIBRARY: Final = "dp_dividend_training"
# The code that decides what a training run does.
TRAINING_CODE: Final = (
    *(
        f"python/src/differentiable_pricing/ml/american_{name}.py"
        for name in (
            *("dividend_file", "dividend_network", "dividend_plain", "dividend_pricer"),
            *("dividend_training", "network_data"),
        )
    ),
    "scripts/train_american_dividend_network.py",
    "cpp/fast/CMakeLists.txt",
    *(f"cpp/fast/apps/{name}" for name in ("dividend_training.cpp", "problem_rows.hpp")),
    *(
        f"cpp/fast/include/dp/fast/{name}.hpp"
        for name in ("dividend_put", "dividends", "math", "simd")
    ),
    *(
        f"cpp/fast/src/{name}.hpp"
        for name in (
            *("dividend_curves", "dividend_dates", "dividend_european", "dividend_first_period"),
            *("dividend_formula", "dividend_near_zero", "dividend_network", "dividend_quote"),
            *("dividend_shape", "dividend_single", "dividend_waiting", "jet", "late_boundary"),
            *("numbers", "quick_math", "single", "wide", "wide_math"),
        )
    ),
    "cpp/fast/src/math.cpp",
    *(f"cpp/include/dp/{name}.hpp" for name in ("finite_difference_pde", "option")),
)


# --- Attempts -------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Attempt:
    number: int
    form: str
    widths: tuple[int, ...]
    reason: str

    def __post_init__(self) -> None:
        if self.form == correction.FORM:
            good = len(self.widths) == 1 and self.widths[0] in correction.WIDTHS
        else:
            good = self.form == plain.FORM and len(self.widths) == 2 and min(self.widths) > 0
        if not good:
            raise ValueError(f"there is no {self.form} network with the widths {self.widths}")


def find_attempt(config: Mapping[str, Any], options: argparse.Namespace) -> Attempt:
    """The design of an attempt: from the configuration or the command line, never from both."""
    if not 1 <= options.attempt <= ATTEMPTS:
        raise ValueError(f"the attempts have the numbers 1 to {ATTEMPTS}")
    given = (options.form, options.widths, options.reason)
    for planned in config["attempts"]:
        if planned["number"] == options.attempt:
            if any(given):
                raise ValueError("the configuration already describes this attempt")
            return Attempt(
                options.attempt, planned["form"], tuple(planned["widths"]), planned["reason"]
            )
    if not all(given):
        raise ValueError("this attempt needs --form, --widths, and --reason")
    return Attempt(options.attempt, options.form, tuple(options.widths), options.reason)


@dataclass(frozen=True)
class Design:
    """What a training run needs to know about its network."""

    weights: int
    first_weights: Callable[[torch.Generator], Tensor]
    # What the square of each weight adds to the loss.
    penalty: Tensor
    make_share: Callable[..., Share]
    # From the weights in training to those of the model file, and what Python gets with these.
    to_file: Callable[[Tensor], Tensor]
    quotes: Callable[[Tensor, np.ndarray, np.ndarray], np.ndarray]


def design_of(attempt: Attempt, pricer: Pricer, examples: Examples, smoothness: float) -> Design:
    if attempt.form == correction.FORM:
        (width,) = attempt.widths
        scales = correction.scales_of(correction.as_seen(pricer.inputs(examples.problems)))
        return Design(
            correction.weight_count(width),
            partial(correction.first_weights, width),
            correction.smoothness_penalty(width, smoothness),
            partial(CorrectionShare, pricer, width, scales),
            partial(scales.to_file, width=width),
            partial(correction.quotes, pricer, width),
        )
    size = plain.Size(*attempt.widths)
    given = (examples.problems, np.log(examples.spots))
    plain_scales = plain.scales_of(plain.as_seen(*map(torch.from_numpy, given)))
    return Design(
        size.weights,
        partial(plain.first_weights, size),
        torch.zeros(size.weights, dtype=torch.float64),  # it has no boundary
        partial(plain.PlainShare, pricer, size, plain_scales),
        partial(plain_scales.to_file, size=size),
        partial(plain.quotes, pricer, size),
    )


# --- The state of a run ---------------------------------------------------------------------------


def save_state(path: Path, state: State) -> None:
    """Replaces the file in one step, so that a crash leaves either the old state or the new one."""
    partial_file = path.with_suffix(".partial")
    with partial_file.open("wb") as stream:
        torch.save(asdict(state), stream)
        stream.flush()
        os.fsync(stream.fileno())
    partial_file.replace(path)


def load_state(path: Path) -> State:
    return State(**torch.load(path, weights_only=True))


# --- What guards a run ----------------------------------------------------------------------------


def code_digest() -> str:
    """What identifies the code of a training run."""
    return digest(b"".join((ROOT / name).read_bytes() for name in TRAINING_CODE))


def dataset_manifest(config: Mapping[str, Any]) -> Path:
    """The committed manifest. Until there is one, the one beside the dataset."""
    committed = ROOT / config["dataset_manifest"]
    return committed if committed.exists() else ROOT / config["dataset_folder"] / "manifest.json"


def dataset_digest(config: Mapping[str, Any], manifest: Path) -> str:
    """What identifies the dataset. It must come from the configurations as they are now."""
    about = json.loads(manifest.read_bytes())
    made_by = {"config_sha256": "dataset_config_sha256", "problems_sha256": "problems_sha256"}
    for theirs, ours in made_by.items():
        if about["name"] != config["dataset"] or about["made_by"][theirs] != config[ours]:
            raise ValueError(f"{manifest} describes another dataset")
    return digest(as_json(about["files"]))


def check_order(record: Path, attempt: Attempt, config: Mapping[str, Any]) -> None:
    """Refuses an attempt whose turn has not come."""
    for gate in (1, 2):
        about = {"gate": gate, "passed": True, "config_sha256": config["problems_sha256"]}
        if not find_entries(record, "gate", **about):
            raise ValueError(f"gate {gate} has not passed yet")
    planned = [each["number"] for each in config["attempts"]]
    if attempt.number in planned:
        return
    results = {
        entry["attempt"]: entry["validation_price_rmse"]
        for entry in find_entries(record, "attempt_finished")
    }
    if missing := set(planned) - set(results):
        raise ValueError(f"first finish attempt {min(missing)}")
    if min(results[number] for number in planned) > config["early_stop"]["price_rmse"]:
        raise ValueError("no planned attempt is accurate enough: the task stops here")


def start_or_continue(
    record: Path,
    attempt: Attempt,
    facts: Mapping[str, Any],
    *,
    saved_step: int | None,
    corrected: str | None = None,
) -> None:
    """Records the start. After a stop or a failure, the same attempt goes on.

    Then only its code may have changed, and only if `corrected` says what was wrong with it.
    `saved_step` is the last step in its saved state, if there is one.
    """
    if find_entries(record, "attempt_finished", attempt=attempt.number):
        raise ValueError(f"attempt {attempt.number} is already finished")
    for other in find_entries(record, "attempt_started"):
        if other["dataset_sha256"] != facts["dataset_sha256"]:
            raise ValueError(f"attempt {other['attempt']} had another dataset")
    starts = find_entries(record, "attempt_started", attempt=attempt.number)
    if not starts:
        if saved_step is not None:
            raise ValueError("a saved state exists, but the record has no start of this attempt")
        add_entry(record, "attempt_started", facts)
        return
    for name in ("form", "widths", "seed", "config_sha256", "training_rows"):
        if starts[0][name] != facts[name]:
            raise ValueError(f"attempt {attempt.number} started with another {name}")
    more = {"how": f"from its saved state after step {saved_step}"}
    if saved_step is None:
        more["how"] = "from the beginning, because there was no saved state"
    last = [*starts, *find_entries(record, "attempt_continued", attempt=attempt.number)][-1]
    if last["code_sha256"] != facts["code_sha256"]:
        if not corrected:
            raise ValueError(
                f"attempt {attempt.number} had other code. --corrected must say what was wrong"
            )
        more["corrected"] = corrected
    add_entry(record, "attempt_continued", {**facts, **more})


def begin(
    attempt: Attempt, config: Mapping[str, Any], folder: Path, corrected: str | None = None
) -> tuple[Examples, Examples, str]:
    """Checks that the attempt may run, reads the data, and records the start.

    Returns the training set, the validation set, and the commit.
    """
    record = ROOT / config["record"]
    check_order(record, attempt, config)
    commit = require_clean_tree(config)
    dataset, manifest = ROOT / config["dataset_folder"], dataset_manifest(config)
    dataset_sha256 = dataset_digest(config, manifest)
    examples, validation = (
        examples_of(read_partition(dataset, manifest, name)) for name in ("train", "validation")
    )
    facts = {
        "attempt": attempt.number,
        "kind": "training",
        "form": attempt.form,
        "widths": list(attempt.widths),
        "reason": attempt.reason,
        "seed": config["training"]["seed"] + attempt.number,
        "training_rows": len(examples),
        "dataset_sha256": dataset_sha256,
        "config_sha256": config["sha256"],
        "code_sha256": code_digest(),
        "commit": commit,
        "command": shlex.join(["python3", *sys.argv]),
        "cpu": cpu_model(),
        "cores": len(os.sched_getaffinity(0)),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
    }
    path = folder / "state.pt"
    saved_step = load_state(path).step if path.exists() else None
    start_or_continue(record, attempt, facts, saved_step=saved_step, corrected=corrected)
    return examples, validation, commit


# --- One attempt ----------------------------------------------------------------------------------


def goal_and_settings(config: Mapping[str, Any]) -> tuple[Goal, Settings]:
    limits, training = config["limits"]["all"], config["training"]
    names = {field.name for field in fields(Settings)}
    values = {name: value for name, value in training.items() if name in names}
    goal = Goal(limits["price_rmse"], limits["delta_rmse"], training["outlier"])
    return goal, Settings(seconds=training["hours"] * 3600.0, **values)


def train(
    design: Design,
    config: Mapping[str, Any],
    seed: int,
    examples: Examples,
    validation: Examples,
    folder: Path,
) -> tuple[State, str]:
    """The last state, which has the best weights, and why the training ended."""
    trainer = Trainer(
        design.first_weights(torch.Generator().manual_seed(seed)),
        design.make_share,
        *goal_and_settings(config),
        examples,
        validation,
        penalty=design.penalty,
    )
    path = folder / "state.pt"

    def report(line: dict[str, Any]) -> None:
        text = " ".join(
            f"{name} {value:.3g}" if isinstance(value, float) else f"{name} {value}"
            for name, value in line.items()
        )
        print(text, flush=True)

    def save(state: State) -> None:
        save_state(path, state)
        write_file(folder / "history.json", as_json({"steps": state.history}))

    try:
        trainer.state.code = code_digest()
        if path.exists():
            trainer.continue_from(load_state(path), code_digest())
            print(f"continues after {trainer.state.seconds:.0f} s of training", flush=True)
        reason = trainer.run(report, save)
    finally:
        trainer.close()
    if trainer.state.best_weights is None or not math.isfinite(trainer.state.best_rmse):
        raise RuntimeError("the training gave no usable network")
    print(f"the training ended because {reason}", flush=True)
    return trainer.state, reason


def run(
    attempt: Attempt,
    config: Mapping[str, Any],
    folder: Path,
    examples: Examples,
    validation: Examples,
    commit: str,
) -> None:
    """Trains, writes the model file, and records the end."""
    start = time.monotonic()
    library, library_sha256 = own_copy(build(LIBRARY), folder / "programs")
    design = design_of(attempt, Pricer(library), examples, config["training"]["smoothness"])
    ready = time.monotonic() - start
    print(f"{len(examples)} problems are ready after {ready:.0f} s", flush=True)
    seed = config["training"]["seed"] + attempt.number
    state, reason = train(design, config, seed, examples, validation, folder)

    assert state.best_weights is not None
    weights = as_stored(design.to_file(state.best_weights))
    problems = examples.problems[:TEST_VECTORS]
    chosen = np.arange(len(problems))
    spots = examples.spots[chosen, chosen % examples.spots.shape[1]]
    limits = config["ranges"]
    write_model(
        folder / "model",
        form=attempt.form,
        widths=attempt.widths,
        weights=weights,
        problems=problems,
        spots=spots,
        results=design.quotes(weights, problems, spots),
        **{name: [float(value) for value in flat(limits[name], RANGE)] for name in limits},
        notes={
            "name": f"{config['name']} attempt {attempt.number}",
            "dataset": config["dataset"],
            "attempt": str(attempt.number),
            "selected_step": str(state.best_step),
            "source": f"scripts/{Path(__file__).name}",
            "commit": commit,
            "limits": f"{NETWORKS.relative_to(ROOT)} {config['sha256']}",
        },
    )
    result = {
        "attempt": attempt.number,
        "weights": design.weights,
        "validation_price_rmse": state.best_rmse,
        "selected_step": state.best_step,
        "last_step": state.step,
        "ended_because": reason,
        "seconds": round(state.seconds),
        "model_sha256": digest((folder / "model/manifest.txt").read_bytes()),
        "library_sha256": library_sha256,
    }
    add_entry(ROOT / config["record"], "attempt_finished", result)
    print(f"attempt {attempt.number}: price RMSE {state.best_rmse:.2e} at step {state.best_step}")


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("attempt", type=int)
    parser.add_argument("--form", choices=(correction.FORM, plain.FORM))
    parser.add_argument("--widths", type=int, nargs="+")
    parser.add_argument("--reason")
    parser.add_argument("--corrected", help="what was wrong with the code of this attempt so far")
    options = parser.parse_args(arguments)

    config = load_networks()
    try:
        attempt = find_attempt(config, options)
    except ValueError as error:
        parser.error(str(error))
    if os.environ.get("OPENBLAS_NUM_THREADS") != "1":
        # Each worker process has only one core. NumPy reads this when it starts, so start again.
        alone = {**os.environ, "OPENBLAS_NUM_THREADS": "1"}
        os.execve(sys.executable, [sys.executable, *sys.argv], alone)
    folder = ROOT / config["output"] / f"attempt-{attempt.number:02d}"
    folder.mkdir(parents=True, exist_ok=True)
    with locked(folder, wait=False):
        try:
            data = begin(attempt, config, folder, options.corrected)
        except ValueError as error:
            sys.exit(str(error))
        run(attempt, config, folder, *data)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Change the weights of a trained network directly, and compare that with training (task 10B).

    python3 scripts/edit_american_network.py ATTEMPT last-layer --parent P --reason "..."
    python3 scripts/edit_american_network.py ATTEMPT remove-neurons --parent P --keep 32 32 \\
        --rival R --reason "..."

These are attempts 9 to 12. ``last-layer`` keeps the hidden neurons of attempt P and solves for the
best last layer. ``remove-neurons`` takes out neurons in a few steps, each with some training after
it, and trains the smaller network for the rest of the time.

The rival gets ordinary training instead, with the same data and the same time. For the first edit
it is attempt P itself. For the second it is attempt R, a network that had the smaller size from the
start. New contracts decide which of the two is better. A whole attempt takes up to three hours on
four cores.

It writes an entry to the record of task 10B when it starts and when it ends, saves every step, and
continues from there when it is started again.
"""

from __future__ import annotations

import argparse
import io
import math
import os
import platform
import shlex
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final

import numpy as np
import torch
from differentiable_pricing.ml.american_network import Network, weight_count
from differentiable_pricing.ml.american_network_data import can_exercise_early, read_partition
from differentiable_pricing.ml.american_network_edits import remove_neurons, solve_last_layer
from differentiable_pricing.ml.american_network_file import read_network, write_model
from differentiable_pricing.ml.american_network_record import add_entry, find_entries, locked
from differentiable_pricing.ml.american_network_training import (
    Examples,
    Goal,
    State,
    Trainer,
    make_examples,
)
from generate_american_dataset import ROOT, as_json, cpu_model, digest
from generate_american_dataset import write as write_file
from measure_american_network import (
    CONFIG,
    Programs,
    about_network,
    attempt_folder,
    load_config,
    measure_accuracy,
    require_clean_tree,
    writable,
)
from train_american_network import (
    LAST_TRAINING_ATTEMPT,
    TEST_VECTORS,
    TRAINING_CODE,
    Attempt,
    check_order,
    error_limits,
    load_state,
    save_state,
    start_or_continue,
    training_settings,
)

LAST_ATTEMPT: Final = 12
KINDS: Final = ("last-layer", "remove-neurons")
EDIT_CODE: Final = (
    *TRAINING_CODE,
    "python/src/differentiable_pricing/ml/american_network_edits.py",
    "scripts/edit_american_network.py",
)
# Neurons go in this many steps, which together take this share of the time.
STEPS: Final = 8
SHARE_FOR_STEPS: Final = 1.0 / 3.0
# Each step gets its curvature from this many contracts.
CURVATURE_CONTRACTS: Final = 20_000


@dataclass(frozen=True)
class Edit:
    number: int
    kind: str
    parent: int
    rival: int
    keep: tuple[int, ...] | None
    reason: str


def find_edit(options: argparse.Namespace) -> Edit:
    if not LAST_TRAINING_ATTEMPT < options.attempt <= LAST_ATTEMPT:
        raise ValueError(
            f"weight edits have the numbers {LAST_TRAINING_ATTEMPT + 1} to {LAST_ATTEMPT}"
        )
    removes = options.kind == "remove-neurons"
    if removes != (options.keep is not None) or removes != (options.rival is not None):
        raise ValueError("remove-neurons needs --keep and --rival, and last-layer has neither")
    rival = options.parent if options.rival is None else options.rival
    if not all(1 <= attempt < options.attempt for attempt in (options.parent, rival)):
        raise ValueError("the parent and the rival must be earlier attempts")
    keep = None if options.keep is None else tuple(options.keep)
    return Edit(options.attempt, options.kind, options.parent, rival, keep, options.reason)


def finished_network(config: Mapping[str, Any], attempt: int) -> tuple[Network, dict[str, Any]]:
    """The network of an attempt and its entry in the record, which must belong together."""
    found = find_entries(ROOT / config["record"], "attempt_finished", attempt=attempt)
    if not found:
        raise ValueError(f"attempt {attempt} is not finished")
    if about_network(config, attempt)["model_sha256"] != found[-1]["model_sha256"]:
        raise ValueError(f"the model file of attempt {attempt} is not the one in the record")
    return read_network(attempt_folder(config, attempt) / "model"), found[-1]


def check_sizes(edit: Edit, parent: Network, rival: Network) -> None:
    if parent.form != rival.form:
        raise ValueError("the parent and the rival must have the same form")
    size = parent.widths if edit.keep is None else (4, *edit.keep, parent.widths[-1])
    if len(size) != len(parent.widths) or any(
        new > old for new, old in zip(size, parent.widths, strict=True)
    ):
        raise ValueError("a smaller network cannot have more neurons or layers than its parent")
    if edit.keep is not None and size == parent.widths:
        raise ValueError("this would not remove any neuron")
    if rival.widths != size:
        raise ValueError("the rival must have the size that the edited network will have")


# --- The two ways to improve a network ------------------------------------------------------------


def report(line: Mapping[str, Any]) -> None:
    text = " ".join(
        f"{name} {value:.3g}" if isinstance(value, float) else f"{name} {value}"
        for name, value in line.items()
    )
    print(text, flush=True)


class Workshop:
    """The data and the settings that both ways share. Results are saved in ``folder``."""

    def __init__(
        self,
        config: Mapping[str, Any],
        form: str,
        examples: Examples,
        validation: Examples,
        validation_contracts: int,
        seed: int,
        folder: Path,
    ) -> None:
        self.goal = Goal(form, error_limits(config))
        self.settings = training_settings(config["training"])
        self.examples = examples
        self.validation = validation
        self.validation_contracts = validation_contracts
        self.seed = seed
        self.folder = folder

    def trainer(self, network: Network, seconds: float) -> Trainer:
        """Continues with second-order steps, because the weights are close to a solution."""
        trainer = Trainer(
            network,
            self.goal,
            replace(self.settings, seconds=seconds),
            self.examples,
            self.validation,
            self.validation_contracts,
            self.seed,
        )
        trainer.state.parameters = network.parameters.clone()
        trainer.state.adam_step = self.settings.adam_steps
        return trainer

    def train(
        self, name: str, network: Network, seconds: float, generator: torch.Tensor | None = None
    ) -> State:
        """Ordinary training for this long. A stopped run continues from the file ``name``.

        The best weights may be the first ones, because more training does not always help.
        """
        trainer = self.trainer(network, seconds)
        path = self.folder / f"{name}.pt"
        if path.exists():
            trainer.resume(load_state(path))
        else:
            if generator is not None:
                trainer.generator.set_state(generator)
            before = {"step": "before", "validation_price_rmse": trainer.validate("before")}
            trainer.state.history.append(before)
            report(before)
        if trainer.state.seconds < seconds:
            trainer.run(report, lambda state: save_state(path, state))
            # The last step ended a little before the time was over. Without this, a run that
            # continues would add one more step.
            trainer.state.seconds = max(trainer.state.seconds, seconds)
            save_state(path, trainer.state)
        return trainer.state

    def once(self, name: str, make: Callable[[], dict[str, Any]]) -> dict[str, Any]:
        """The result of ``make``, which a run that continues reads from a file instead."""
        path = self.folder / f"{name}.pt"
        if path.exists():
            return torch.load(path, weights_only=True)
        result = make()
        buffer = io.BytesIO()
        torch.save(result, buffer)
        write_file(path, buffer.getvalue())
        return result

    def rmse(self, network: Network) -> float:
        """The price RMSE on the validation set."""
        return self.trainer(network, 0.0).price_rmse(network.parameters)


@dataclass(frozen=True)
class Result:
    network: Network
    step: str
    seconds: float
    history: list[dict[str, Any]]


def with_best(network: Network, state: State) -> Network:
    if state.best_parameters is None or not math.isfinite(state.best_rmse):
        raise RuntimeError("the training gave no usable network")
    return replace(network, parameters=state.best_parameters)


def edit_last_layer(workshop: Workshop, parent: Network) -> Result:
    def make() -> dict[str, Any]:
        start = time.monotonic()
        lines: list[dict[str, Any]] = []

        def note(line: dict[str, float]) -> None:
            lines.append({**line, "seconds": round(time.monotonic() - start, 1)})
            report(lines[-1])

        solved = solve_last_layer(workshop.goal, parent, workshop.examples, note)
        return {
            "parameters": solved.parameters,
            "seconds": time.monotonic() - start,
            "lines": lines,
        }

    found = workshop.once("solved", make)
    network = replace(parent, parameters=found["parameters"])
    return Result(network, "last layer solved", found["seconds"], found["lines"])


def shrink(workshop: Workshop, parent: Network, keep: tuple[int, ...]) -> Result:
    """Removes neurons in steps, and trains after each. The last size gets most of the time."""
    total = workshop.settings.seconds / 2.0
    network, spent, history = parent, 0.0, []
    generator = torch.Generator().manual_seed(workshop.seed)
    to_remove = sum(parent.widths[1:-1]) - sum(keep)
    steps = min(STEPS, to_remove)
    state = None
    for step in range(1, steps + 1):
        left = sum(network.widths[1:-1]) - sum(keep)
        count = math.ceil(left / (steps - step + 1))

        def remove(network: Network = network, count: int = count) -> dict[str, Any]:
            start = time.monotonic()
            rows = torch.randperm(len(workshop.examples), generator=generator)
            chosen = workshop.examples[rows[:CURVATURE_CONTRACTS]]
            smaller, line = remove_neurons(workshop.goal, network, chosen, keep, count)
            return {
                "widths": list(smaller.widths),
                "parameters": smaller.parameters,
                "line": line,
                "generator": generator.get_state(),
                "seconds": time.monotonic() - start,
            }

        found = workshop.once(f"removed-{step}", remove)
        network = replace(network, widths=tuple(found["widths"]), parameters=found["parameters"])
        generator.set_state(found["generator"])
        spent += found["seconds"]
        history.append({"step": f"removed {count}", "widths": found["widths"], **found["line"]})
        report(history[-1])
        until = total * SHARE_FOR_STEPS * step / steps if step < steps else total
        state = workshop.train(
            f"trained-{step}", network, max(until - spent, 1.0), generator.get_state()
        )
        generator.set_state(state.generator)
        spent += state.seconds
        history += state.history
        if step < steps:
            network = replace(network, parameters=state.parameters)
    assert state is not None
    return Result(with_best(network, state), f"smaller, {state.best_step}", spent, history)


# --- One attempt ----------------------------------------------------------------------------------


def begin(
    edit: Edit, config: Mapping[str, Any], folder: Path
) -> tuple[Network, Network, np.ndarray, np.ndarray, dict[str, Any]]:
    """Checks that the attempt may run, reads the data, and records the start.

    Returns the parent, the rival, the training rows, the validation rows, and the entry.
    """
    record = ROOT / config["record"]
    parent, parent_entry = finished_network(config, edit.parent)
    rival, rival_entry = finished_network(config, edit.rival)
    check_sizes(edit, parent, rival)
    hidden = parent.widths[1:-1] if edit.keep is None else edit.keep
    attempt = Attempt(edit.number, parent.form, hidden, edit.reason)
    check_order(record, attempt, config)
    commit = require_clean_tree(config)
    dataset, manifest = ROOT / config["dataset_folder"], ROOT / config["dataset_manifest"]
    rows = read_partition(dataset, manifest, "train")
    validation = read_partition(dataset, manifest, "validation")
    facts = {
        "attempt": edit.number,
        "kind": "weight edit",
        "edit": edit.kind,
        "parent": edit.parent,
        "parent_model_sha256": parent_entry["model_sha256"],
        "rival": edit.rival,
        "rival_model_sha256": rival_entry["model_sha256"],
        "form": parent.form,
        "hidden": list(hidden),
        "reason": edit.reason,
        "seed": config["training"]["seed"] + edit.number,
        "training_rows": int(can_exercise_early(rows).sum()),
        "config_sha256": config["sha256"],
        "code_sha256": digest(b"".join((ROOT / name).read_bytes() for name in EDIT_CODE)),
        "commit": commit,
        "command": shlex.join(["python3", *sys.argv]),
        "cpu": cpu_model(),
        "cores": os.cpu_count(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
    }
    for start in find_entries(record, "attempt_started", attempt=edit.number)[:1]:
        for name in ("edit", "parent_model_sha256", "rival_model_sha256"):
            if start.get(name) != facts[name]:
                raise ValueError(f"attempt {edit.number} started with another {name}")
    has_state = any(folder.glob("*.pt"))
    start_or_continue(record, attempt, facts, has_state=has_state)
    return parent, rival, rows, validation, facts


def run(
    edit: Edit,
    config: Mapping[str, Any],
    folder: Path,
    parent: Network,
    rival: Network,
    rows: np.ndarray,
    validation: np.ndarray,
    facts: Mapping[str, Any],
) -> None:
    """Edits the parent, trains the rival, scores both on new contracts, and records the end."""
    programs = Programs(folder / "programs")

    def prepare(contracts: np.ndarray) -> Examples:
        early = contracts[can_exercise_early(contracts)]
        boundaries = programs.boundaries(early, config) if parent.form == "premium" else None
        return make_examples(parent.form, early, boundaries)

    workshop = Workshop(
        config,
        parent.form,
        prepare(rows),
        prepare(validation),
        len(validation),
        facts["seed"],
        folder,
    )
    print(f"{len(workshop.examples)} contracts are ready", flush=True)
    if edit.keep is None:
        edited = edit_last_layer(workshop, parent)
    else:
        edited = shrink(workshop, parent, edit.keep)
    print(f"the edit took {edited.seconds:.0f} s, now ordinary training", flush=True)
    state = workshop.train("rival", rival, edited.seconds)
    trained = Result(with_best(rival, state), state.best_step, state.seconds, state.history)

    dataset_settings = config["dataset_settings"]
    folders = {"edited": folder / "model", "trained": folder / "rival/model"}
    for name, result in (("edited", edited), ("trained", trained)):
        write_model(
            folders[name],
            result.network,
            strata=dataset_settings["strata"],
            largest_deviation=dataset_settings["sampling"]["largest_deviation"],
            test_contracts=rows[:TEST_VECTORS],
            notes={
                "name": f"{config['name']} attempt {edit.number}"
                + (", ordinary training" if name == "trained" else ""),
                "dataset": config["dataset"],
                "attempt": str(edit.number),
                "selected_step": result.step,
                "source": "scripts/edit_american_network.py",
                "commit": facts["commit"],
                "limits": f"{CONFIG.relative_to(ROOT)} {config['sha256']}",
            },
        )
    folders["parent"] = attempt_folder(config, edit.parent) / "model"
    folders["rival before"] = attempt_folder(config, edit.rival) / "model"
    new = programs.draw(
        config["weight_edits"]["test_contracts"], config["weight_edits"]["seed"], config
    )
    scores = {name: measure_accuracy(config, programs, path, new) for name, path in folders.items()}
    write_file(folder / "scores.json", as_json(writable(scores)))
    write_file(
        folder / "history.json", as_json({"edited": edited.history, "trained": trained.history})
    )

    before = find_entries(ROOT / config["record"], "attempt_finished", attempt=edit.parent)[-1]
    result = {
        "attempt": edit.number,
        "weights": weight_count(edited.network.widths),
        "validation_price_rmse": workshop.rmse(edited.network),
        "selected_step": edited.step,
        # All training behind this network. The training of the rival does not belong to it.
        "seconds": before["seconds"] + round(edited.seconds),
        "seconds_of_the_edit": round(edited.seconds),
        "seconds_of_the_rival": round(trained.seconds),
        "model_sha256": digest((folders["edited"] / "manifest.txt").read_bytes()),
        "programs": programs.digests,
        "new_contracts": len(new),
        "scores": {
            name: {
                area: {check: value["value"] for check, value in checks.items()}
                for area, checks in score["checks"].items()
            }
            for name, score in scores.items()
        },
    }
    add_entry(ROOT / config["record"], "attempt_finished", writable(result))
    for name, score in scores.items():
        found = [f"{score['checks'][area]['price_rmse']['value']:.3g}" for area in score["checks"]]
        print(f"{name}: price RMSE {found[0]} on new contracts, {found[1]} near the boundary")


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("attempt", type=int)
    parser.add_argument("kind", choices=KINDS)
    parser.add_argument("--parent", type=int, required=True)
    parser.add_argument("--rival", type=int)
    parser.add_argument("--keep", type=int, nargs="+")
    parser.add_argument("--reason", required=True)
    options = parser.parse_args(arguments)
    try:
        edit = find_edit(options)
    except ValueError as error:
        parser.error(str(error))

    config = load_config()
    folder = attempt_folder(config, edit.number)
    folder.mkdir(parents=True, exist_ok=True)
    with locked(folder, wait=False):
        try:
            data = begin(edit, config, folder)
        except ValueError as error:
            sys.exit(str(error))
        run(edit, config, folder, *data)


if __name__ == "__main__":
    main()

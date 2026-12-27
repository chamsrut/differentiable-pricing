"""Tests of the direct edits of a trained network (task 10B)."""

from __future__ import annotations

import argparse
import functools
import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import american_network_models as models
import numpy as np
import pytest
import torch
from differentiable_pricing.ml import american_network_training as training_module
from differentiable_pricing.ml.american_network import FORMS, Network, network_greeks
from differentiable_pricing.ml.american_network_data import can_exercise_early
from differentiable_pricing.ml.american_network_edits import (
    Shrinking,
    last_layer_rows,
    neuron_places,
    remove_neurons,
    solve_last_layer,
)
from differentiable_pricing.ml.american_network_file import read_network, write_model
from differentiable_pricing.ml.american_network_record import add_entry, read_record
from differentiable_pricing.ml.american_network_training import (
    ERRORS,
    Derivatives,
    Examples,
    Goal,
    State,
    by_neuron,
)
from test_american_network import LIMITS, labelled, small_problem, small_trainer

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))

import edit_american_network as script
import measure_american_network as measure


def loss(goal: Goal, network: Network, examples: Examples, parameters=None) -> torch.Tensor:
    parameters = network.parameters if parameters is None else parameters
    errors = goal.errors(goal.outputs(network, examples, parameters), examples)
    return (errors * errors).sum() / len(examples)


@functools.cache
def trained(form: str) -> tuple[Network, Examples]:
    """A network after a short training, because the edits are made for trained networks."""
    trainer = small_trainer(form)
    for _ in range(20):
        trainer.adam_step()
    for _ in range(15):
        trainer.second_order_step()
    return replace(trainer.network, parameters=trainer.state.parameters), trainer.examples


# --- The last layer -------------------------------------------------------------------------------


@pytest.mark.parametrize("form", FORMS)
def test_derivatives_in_the_last_layer_are_those_of_the_whole_network(form: str) -> None:
    network, examples = small_problem(form, (4, 5, 6, 1), 3)
    derivatives = Derivatives(Goal(form, LIMITS), network, examples)
    for column in range(len(ERRORS)):
        places, rows = derivatives.rows(column)
        found = last_layer_rows(derivatives, column)
        expected = torch.zeros_like(found)
        expected[places] = rows[:, -found.shape[1] :]
        torch.testing.assert_close(found, expected, rtol=1e-12, atol=1e-9)


# A whole boundary is too hard for so few neurons, so its errors stay far from straight lines.
@pytest.mark.parametrize("form", ["corrects_first_guess", "premium"])
def test_the_last_layer_is_the_best_one_for_the_hidden_neurons(form: str) -> None:
    network, examples = trained(form)
    goal = Goal(form, LIMITS)
    last = by_neuron(network.widths)[-(network.widths[-2] + 1) * network.widths[-1] :]
    generator = torch.Generator().manual_seed(3)

    def nearby(parameters: torch.Tensor, size: float) -> torch.Tensor:
        moved = parameters.clone()
        change = torch.randn(len(last), generator=generator, dtype=torch.float64)
        moved[last] *= 1.0 + size * change
        return moved

    start = replace(network, parameters=nearby(network.parameters, 1e-2))
    lines: list[dict] = []
    solved = solve_last_layer(goal, start, examples, lines.append)
    hidden = torch.ones(len(network.parameters), dtype=torch.bool)
    hidden[last] = False
    assert torch.equal(solved.parameters[hidden], network.parameters[hidden])
    before, middle, after = (float(loss(goal, each, examples)) for each in (start, network, solved))
    assert after <= middle < before
    assert lines[0]["loss"] == pytest.approx(before, rel=1e-9)
    assert min(line["loss"] for line in lines) == pytest.approx(after, rel=1e-9)

    def slope(network: Network) -> float:
        parameters = network.parameters.clone().requires_grad_()
        value = loss(goal, network, examples, parameters)
        return float(torch.autograd.grad(value, parameters)[0][last].norm())

    assert slope(solved) < 0.01 * slope(start)
    # No small change of the last layer makes it better.
    for _ in range(10):
        assert float(loss(goal, solved, examples, nearby(solved.parameters, 1e-3))) > after


# --- Fewer neurons --------------------------------------------------------------------------------


def test_the_weights_of_a_neuron_are_found() -> None:
    network, examples = small_problem("corrects_first_guess", (4, 5, 6, 1), 1)
    order = by_neuron(network.widths)
    inputs = network.scale(examples.inputs[:, 0])
    before = network(inputs)
    for layer, neuron in ((0, 0), (0, 4), (1, 2), (1, 5)):
        into, out = neuron_places(network.widths, layer, neuron)
        assert len(into) == network.widths[layer] + 1
        assert len(out) == network.widths[layer + 2]
        silent = network.parameters.clone()
        silent[order[out]] = 0.0
        after = network(inputs, silent)
        assert float((after - before).abs().max()) > 1e-4
        silent[order[into]] = 7.0  # has no effect any more
        torch.testing.assert_close(network(inputs, silent), after)


def test_the_other_weights_take_over_in_the_best_way() -> None:
    """Compares the closed form with solving for all other weights directly."""
    network, _ = small_problem("corrects_first_guess", (4, 5, 6, 1), 1)
    count = len(network.parameters)
    generator = torch.Generator().manual_seed(4)
    roots = torch.randn(2 * count, count, generator=generator, dtype=torch.float64)
    matrix = roots.T @ roots
    shrinking = Shrinking(network, matrix)
    kept = torch.arange(count)
    for layer, neuron in ((1, 3), (0, 2), (1, 0)):
        values, small = shrinking.values.clone(), matrix[kept][:, kept]
        into, out = neuron_places(shrinking.widths, layer, neuron)
        change = torch.zeros(len(values), dtype=torch.float64)
        change[out] = -values[out]
        free = torch.ones(len(values), dtype=torch.bool)
        free[torch.cat((into, out))] = False
        change[free] = -torch.linalg.solve(small[free][:, free], small[free][:, out] @ change[out])
        cost = shrinking.remove(layer, neuron)
        assert cost == pytest.approx(0.5 * float(change @ small @ change), rel=1e-9)
        torch.testing.assert_close(shrinking.values, (values + change)[free])
        kept = kept[free]
        torch.testing.assert_close(
            shrinking.inverse, torch.linalg.inv(matrix[kept][:, kept]), rtol=1e-7, atol=1e-12
        )
    smaller = shrinking.result()
    assert smaller.widths == (4, 4, 4, 7)
    assert torch.equal(smaller.parameters[by_neuron(smaller.widths)], shrinking.values)


def test_a_neuron_that_does_what_another_does_goes_first_and_costs_nothing() -> None:
    network, examples = trained("corrects_first_guess")
    order = by_neuron(network.widths)
    parameters = network.parameters.clone()
    (into, out), (into_twin, out_twin) = (
        neuron_places(network.widths, 1, neuron) for neuron in (1, 3)
    )
    parameters[order[into_twin]] = parameters[order[into]]
    parameters[order[out_twin]] = 0.3 * parameters[order[out]]
    parameters[order[out]] *= 0.7
    network = replace(network, parameters=parameters)
    goal = Goal("corrects_first_guess", LIMITS)
    smaller, line = remove_neurons(goal, network, examples, (6, 4), 9, dampings=(1e-10,))
    assert smaller.widths == (4, 6, 4, 7)
    before = float(loss(goal, network, examples))
    assert line["before"] == pytest.approx(before, rel=1e-9)
    assert before <= line["expected"] < (1.0 + 1e-4) * before
    assert float(loss(goal, smaller, examples)) == pytest.approx(before, rel=0.02)


def test_taking_over_is_better_than_only_leaving_out() -> None:
    form = "corrects_first_guess"
    network, examples = trained(form)
    goal = Goal(form, LIMITS)
    smaller, line = remove_neurons(goal, network, examples, (6, 4), 1)
    assert line["expected"] > line["before"]
    found = float(loss(goal, smaller, examples))
    assert line["after"] == pytest.approx(found, rel=1e-9)
    # The damping is the best of those that were tried.
    for damping in (1e-6, 1e-4, 1e-2):
        _, other = remove_neurons(goal, network, examples, (6, 4), 1, dampings=(damping,))
        assert (other["after"] == line["after"]) == (damping == line["damping"])
        assert other["after"] >= line["after"]
    order = by_neuron(network.widths)
    for neuron in range(5):
        silent = network.parameters.clone()
        silent[order[neuron_places(network.widths, 1, neuron)[1]]] = 0.0
        assert found < float(loss(goal, network, examples, silent))


def test_the_targets_are_reached_and_checked() -> None:
    form = "corrects_first_guess"
    network, examples = small_problem(form, (4, 6, 6, 1), 40)
    goal = Goal(form, LIMITS)
    halfway, _ = remove_neurons(goal, network, examples, (4, 3), 2)
    assert sum(halfway.widths) == sum(network.widths) - 2
    done, _ = remove_neurons(goal, halfway, examples, (4, 3), 10)
    assert done.widths == (4, 4, 3, 7)
    for targets in ((4,), (7, 3), (0, 3)):
        with pytest.raises(ValueError, match="neurons"):
            remove_neurons(goal, network, examples, targets, 1)
    assert np.isfinite(done.parameters.numpy()).all()


# --- The script -----------------------------------------------------------------------------------


def options(attempt: int, kind: str, **given: object) -> argparse.Namespace:
    values = {"attempt": attempt, "kind": kind, "parent": 2, "rival": None, "keep": None}
    return argparse.Namespace(**{**values, "reason": "a test", **given})


def test_only_sensible_edits_can_start() -> None:
    edit = script.find_edit(options(9, "last-layer"))
    assert (edit.parent, edit.rival, edit.keep) == (2, 2, None)
    edit = script.find_edit(options(10, "remove-neurons", keep=[32, 32], rival=1))
    assert (edit.parent, edit.rival, edit.keep) == (2, 1, (32, 32))
    for number in (0, 8, 13):
        with pytest.raises(ValueError, match="numbers 9 to 12"):
            script.find_edit(options(number, "last-layer"))
    for bad in (
        options(9, "last-layer", keep=[8, 8]),
        options(9, "last-layer", rival=1),
        options(9, "remove-neurons"),
        options(9, "remove-neurons", rival=1),
        options(9, "remove-neurons", keep=[8, 8]),
    ):
        with pytest.raises(ValueError, match="needs --keep and --rival"):
            script.find_edit(bad)
    for bad in (
        options(9, "last-layer", parent=9),
        options(9, "last-layer", parent=0),
        options(9, "remove-neurons", keep=[8, 8], rival=10),
    ):
        with pytest.raises(ValueError, match="earlier attempts"):
            script.find_edit(bad)


def test_the_sizes_of_the_networks_must_fit() -> None:
    parent = models.random_network("corrects_first_guess", 1, (4, 8, 8, 7))
    small = models.random_network("corrects_first_guess", 1, (4, 4, 4, 7))
    other = models.random_network("whole_boundary", 1, (4, 8, 8, 7))

    def edit(keep: tuple[int, ...] | None) -> script.Edit:
        return script.Edit(10, "", 2, 1, keep, "")

    script.check_sizes(edit((4, 4)), parent, small)
    script.check_sizes(edit(None), parent, parent)
    with pytest.raises(ValueError, match="same form"):
        script.check_sizes(edit(None), parent, other)
    for keep in ((9, 4), (4,), (4, 4, 4)):
        with pytest.raises(ValueError, match="more neurons or layers"):
            script.check_sizes(edit(keep), parent, small)
    with pytest.raises(ValueError, match="not remove any"):
        script.check_sizes(edit((8, 8)), parent, small)
    for keep, rival in (((4, 4), parent), ((4, 3), small), (None, small)):
        with pytest.raises(ValueError, match="the rival must have the size"):
            script.check_sizes(edit(keep), parent, rival)


class PretendPrograms:
    """Stands in for the C++ programs, with the same network in Python."""

    def __init__(self, folder: Path) -> None:
        self.digests = {"dp_price": "abc"}

    def draw(self, count: int, seed: int, config: dict) -> np.ndarray:
        assert (count, seed) == (100_000, 20261250)
        rows = models.random_contracts(2, seed=seed)
        return labelled(rows, network_greeks(models.random_network(FORMS[0], seed=9), rows))

    def move_near_boundary(self, rows: np.ndarray, config: dict) -> np.ndarray:
        return rows[can_exercise_early(rows)]

    def price(self, method: str, setting: Path, rows: np.ndarray) -> np.ndarray:
        results = network_greeks(read_network(setting), rows)
        return np.concatenate((results, np.ones((len(rows), 1))), axis=1)


def small_training() -> dict:
    """The settings of the configuration, but for a few contracts and six seconds."""
    return {
        **measure.load_config()["training"],
        "hours": 6.0 / 3600.0,
        "contracts": 200,
        "trial_contracts": 100,
        "fewest_curvature_contracts": 100,
    }


@pytest.fixture
def small_study(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    """Two finished attempts, the second with a smaller network, and their data."""
    config = measure.load_config()
    config = {
        **config,
        "record": str(tmp_path / "record.jsonl"),
        "output": str(tmp_path / "output"),
        "training": small_training(),
    }
    record = tmp_path / "record.jsonl"
    rows = models.random_contracts(20, seed=8)
    teacher = models.random_network(FORMS[0], seed=9)
    teacher = replace(teacher, parameters=teacher.parameters * 0.1)
    rows = labelled(rows, network_greeks(teacher, rows))
    add_entry(record, "gate", {"gate": 1, "passed": True, "config_sha256": config["sha256"]})
    smaller, _ = small_problem(FORMS[0], (4, 5, 4, 1), 20)
    for number, network in ((1, trained(FORMS[0])[0]), (2, smaller)):
        folder = measure.attempt_folder(config, number) / "model"
        write_model(
            folder,
            network,
            strata=config["dataset_settings"]["strata"],
            largest_deviation=models.LARGEST_DEVIATION,
            test_contracts=rows[:5],
            notes=dict.fromkeys(models.NOTES, "a test"),
        )
        digest = measure.about_network(config, number)["model_sha256"]
        entry = {"attempt": number, "seconds": 1000, "model_sha256": digest}
        add_entry(record, "attempt_finished", entry)
        checks = {"all": {"price_rmse": {"value": 1e-6}}}
        add_entry(record, "gate", {"gate": 3, "attempt": number, "checks": checks})
    monkeypatch.setattr(script, "read_partition", lambda dataset, manifest, name: rows)
    monkeypatch.setattr(script, "require_clean_tree", lambda config: "a commit")
    monkeypatch.setattr(script, "Programs", PretendPrograms)
    return config


@pytest.mark.parametrize("kind", script.KINDS)
def test_an_edit_and_its_rival_get_the_same_time(
    kind: str, small_study: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    given = {}
    train = script.Workshop.train

    def watched(workshop: script.Workshop, name: str, network: Network, seconds: float, *more):
        given[name] = seconds
        return train(workshop, name, network, seconds, *more)

    monkeypatch.setattr(script.Workshop, "train", watched)
    keep = [5, 4] if kind == "remove-neurons" else None
    edit = script.find_edit(options(9, kind, parent=1, rival=2 if keep else None, keep=keep))
    folder = measure.attempt_folder(small_study, 9)
    folder.mkdir()
    data = script.begin(edit, small_study, folder)
    script.run(edit, small_study, folder, *data)

    end = read_record(Path(small_study["record"]))[-1]
    edited = read_network(folder / "model")
    assert end["event"] == "attempt_finished"
    assert edited.widths == ((4, 5, 4, 7) if keep else (4, 6, 5, 7))
    assert end["weights"] == len(edited.parameters)
    assert end["model_sha256"] == measure.about_network(small_study, 9)["model_sha256"]
    assert end["seconds"] == 1000 + end["seconds_of_the_edit"]
    assert given["rival"] == pytest.approx(end["seconds_of_the_edit"], abs=0.5)
    assert end["seconds_of_the_rival"] >= round(given["rival"])
    assert set(end["scores"]) == {"edited", "trained", "parent", "rival before"}
    for score in end["scores"].values():
        assert set(score) == {"all", "near_boundary"}
        assert score["all"]["price_rmse"] > 0.0
    if keep:
        assert end["seconds_of_the_edit"] >= 3  # half of the time of a training run
        assert end["scores"]["parent"] != end["scores"]["rival before"]
    else:
        assert end["scores"]["parent"] == end["scores"]["rival before"]
        hidden = len(edited.parameters) - 6 * 7
        before = read_network(measure.attempt_folder(small_study, 1) / "model")
        assert torch.equal(edited.parameters[:hidden], before.parameters[:hidden])
        assert not torch.equal(edited.parameters, before.parameters)
    with pytest.raises(ValueError, match="already finished"):
        script.begin(edit, small_study, folder)


def test_a_stopped_edit_continues_and_cannot_change(
    small_study: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    edit = script.find_edit(options(9, "remove-neurons", parent=1, rival=2, keep=[5, 4]))
    folder = measure.attempt_folder(small_study, 9)
    folder.mkdir()
    data = script.begin(edit, small_study, folder)
    with monkeypatch.context() as patch:
        patch.setattr(script, "write_model", lambda *arguments, **settings: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            script.run(edit, small_study, folder, *data)
    saved = {path.name: path.read_bytes() for path in folder.glob("*.pt")}
    assert set(saved) == {
        "removed-1.pt",
        "trained-1.pt",
        "removed-2.pt",
        "trained-2.pt",
        "rival.pt",
    }
    with pytest.raises(ValueError, match="another edit"):
        script.begin(script.find_edit(options(9, "last-layer", parent=1)), small_study, folder)
    # Everything is done but the end, so nothing is trained again.
    data = script.begin(edit, small_study, folder)
    script.run(edit, small_study, folder, *data)
    assert {path.name: path.read_bytes() for path in folder.glob("*.pt")} == saved
    events = [entry["event"] for entry in read_record(Path(small_study["record"]))[-3:]]
    assert events == ["attempt_started", "attempt_continued", "attempt_finished"]


def test_more_training_never_makes_a_network_worse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    network, examples = trained(FORMS[0])
    config = {"limits": measure.load_config()["limits"], "training": small_training()}
    workshop = script.Workshop(config, FORMS[0], examples, examples, len(examples), 1, tmp_path)

    def bad_step(trainer: script.Trainer) -> dict:
        trainer.state.step += 1
        trainer.state.parameters = trainer.state.parameters * 1.5
        return {}

    monkeypatch.setattr(script.Trainer, "second_order_step", bad_step)
    state = workshop.train("rival", network, 0.2)
    assert len(state.history) > 1 and state.best_step == state.history[0]["step"] == "before"
    assert torch.equal(script.with_best(network, state).parameters, network.parameters)
    assert state.history[1]["validation_price_rmse"] > state.best_rmse


def test_a_training_that_is_over_stays_over(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    network, examples = trained(FORMS[0])
    config = {"limits": measure.load_config()["limits"], "training": small_training()}
    workshop = script.Workshop(config, FORMS[0], examples, examples, len(examples), 1, tmp_path)
    now = [0.0]
    steps = []
    save, step = script.save_state, script.Trainer.second_order_step

    def slow_save(path: Path, state: State) -> None:
        save(path, state)
        now[0] += 0.5

    def slow_step(trainer: script.Trainer) -> dict:
        steps.append(trainer.state.step)
        now[0] += 1.0
        return step(trainer)

    monkeypatch.setattr(training_module, "time", SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(script, "save_state", slow_save)
    monkeypatch.setattr(script.Trainer, "second_order_step", slow_step)
    # The second step ends after 2.5 seconds, and the time is over while its state is saved.
    first = workshop.train("trained", network, 2.8)
    saved = (tmp_path / "trained.pt").read_bytes()
    again = workshop.train("trained", network, 2.8)
    assert len(steps) == 2 and len(first.history) == len(again.history) == 3
    assert (tmp_path / "trained.pt").read_bytes() == saved


def test_an_edit_can_stop_during_any_training(
    small_study: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    edit = script.find_edit(options(9, "remove-neurons", parent=1, rival=2, keep=[5, 4]))
    folder = measure.attempt_folder(small_study, 9)
    folder.mkdir()
    save = script.save_state
    stops = ["trained-1.pt", "trained-2.pt", "rival.pt"]

    def save_and_stop(path: Path, state: State) -> None:
        save(path, state)
        if path.name in stops:
            stops.remove(path.name)
            raise KeyboardInterrupt

    monkeypatch.setattr(script, "save_state", save_and_stop)
    first: dict[str, bytes] = {}
    for _ in range(3):
        with pytest.raises(KeyboardInterrupt):
            script.run(edit, small_study, folder, *script.begin(edit, small_study, folder))
        for path in folder.glob("removed-*.pt"):
            assert first.setdefault(path.name, path.read_bytes()) == path.read_bytes()
    assert not stops
    script.run(edit, small_study, folder, *script.begin(edit, small_study, folder))
    assert set(first) == {"removed-1.pt", "removed-2.pt"}
    end = read_record(Path(small_study["record"]))[-1]
    assert end["event"] == "attempt_finished"
    # Time that was spent before a stop counts, so the edit does not get more of it.
    assert 3 <= end["seconds_of_the_edit"] <= end["seconds_of_the_rival"] + 1
    history = json.loads((folder / "history.json").read_bytes())
    steps = [line["step"] for line in history["edited"] if line["step"].startswith("second")]
    assert len(steps) >= 2


def test_a_changed_parent_is_refused(small_study: dict) -> None:
    path = measure.attempt_folder(small_study, 1) / "model/manifest.txt"
    path.write_bytes(path.read_bytes() + b"\n")
    edit = script.find_edit(options(9, "last-layer", parent=1))
    with pytest.raises(ValueError, match="not the one in the record"):
        script.begin(edit, small_study, measure.attempt_folder(small_study, 9))
    with pytest.raises(ValueError, match="attempt 3 is not finished"):
        script.finished_network(small_study, 3)

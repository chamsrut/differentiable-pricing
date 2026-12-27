"""Tests of the small networks for American options: formulas, model file, and training (10B)."""

from __future__ import annotations

import csv
import itertools
import math
import subprocess
import sys
import time
from dataclasses import replace
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import american_network_models as models
import numpy as np
import pytest
import torch
from differentiable_pricing.ml import american_network as network_module
from differentiable_pricing.ml import american_network_training as training_module
from differentiable_pricing.ml.american_network import (
    CORRECTIONS,
    FORMS,
    Network,
    first_guess,
    network_greeks,
    unit_puts,
    weight_count,
)
from differentiable_pricing.ml.american_network_data import can_exercise_early
from differentiable_pricing.ml.american_network_file import (
    as_stored,
    read_manifest,
    read_network,
)
from differentiable_pricing.ml.american_network_training import (
    ERRORS,
    Derivatives,
    Goal,
    Settings,
    State,
    Trainer,
    by_neuron,
    curvature,
    initial_parameters,
    make_examples,
    new_network,
)

LIMITS = dict(zip(ERRORS, (3e-6, 1e-4, 2e-4, 1e-5, 3e-4), strict=True))


def quantlib_list(name: str) -> tuple[np.ndarray, np.ndarray]:
    """One of the committed lists of task 10A, and the prices that QuantLib gives for it."""
    rows, prices = [], []
    with (models.ROOT / f"cpp/fast/data/{name}.csv").open() as stream:
        for line in list(csv.reader(stream))[1:]:
            rows.append((float(line[0] == "call"), *(float(value) for value in line[1:7])))
            prices.append(float(line[7]))
    return np.array(rows, dtype=[(each, "<f8") for each in models.COLUMNS]), np.array(prices)


def labelled(rows: np.ndarray, results: np.ndarray) -> np.ndarray:
    """The rows as they are in the dataset, with these results as labels."""
    names = (*models.COLUMNS, "price", "delta", "vega")
    result = np.zeros(len(rows), dtype=[(name, "<f8") for name in names])
    for name in models.COLUMNS:
        result[name] = rows[name]
    for index, name in enumerate(("price", "delta", "vega")):
        result[name] = results[:, index]
    return result


# --- Formulas -------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("form", "name", "limit"),
    [
        ("corrects_first_guess", "random", 2e-4),
        ("corrects_first_guess", "near_boundary", 4e-4),
        ("corrects_shared_curve", "random", 4e-4),
        ("corrects_shared_curve", "near_boundary", 8e-4),
    ],
)
def test_the_start_alone_is_close_to_quantlib(form: str, name: str, limit: float) -> None:
    """A network that corrects nothing leaves its start, which ALO's formula makes good."""
    rows, expected = quantlib_list(name)
    network = models.random_network(form, seed=1)
    network = replace(network, parameters=torch.zeros_like(network.parameters))
    price = network_greeks(network, rows)[:, 0]
    unit = rows["spot"] * np.exp(-rows["dividend_yield"] * rows["maturity"])
    assert math.sqrt(np.mean(((price - expected) / unit) ** 2)) < limit


@pytest.mark.parametrize("form", FORMS)
def test_delta_is_the_slope_of_the_price(form: str) -> None:
    network = models.random_network(form, seed=3)
    rows = models.random_contracts(6, seed=4)
    step = 1e-5
    moved = [rows.copy(), rows.copy()]
    moved[0]["spot"] *= 1.0 + step
    moved[1]["spot"] *= 1.0 - step
    up, down = (network_greeks(network, each)[:, 0] for each in moved)
    results = network_greeks(network, rows)
    slope = (up - down) / (2.0 * step * rows["spot"])
    # Where the price goes over into the exercise value, a difference mixes both sides.
    smooth = np.abs(up - 2.0 * results[:, 0] + down) < 1e-7 * rows["spot"]
    assert smooth.mean() > 0.9
    np.testing.assert_allclose(results[smooth, 1], slope[smooth], atol=2e-6)


def test_a_call_is_a_put_with_everything_swapped() -> None:
    rows = models.random_contracts(3, seed=5)
    swapped = rows.copy()
    swapped["type"] = 1.0 - rows["type"]
    swapped["spot"], swapped["strike"] = rows["strike"], rows["spot"]
    swapped["rate"], swapped["dividend_yield"] = rows["dividend_yield"], rows["rate"]
    for form in FORMS:
        network = models.random_network(form, seed=6)
        first, second = (network_greeks(network, each) for each in (rows, swapped))
        np.testing.assert_allclose(first[:, 0], second[:, 0], rtol=1e-12, atol=1e-10)
        np.testing.assert_allclose(first[:, 2], second[:, 2], rtol=1e-9, atol=1e-7)


def test_early_exercise_is_judged_alike_everywhere() -> None:
    rows = models.random_contracts(20, seed=7)
    expected = network_module.may_exercise_early(unit_puts(rows)).numpy()
    np.testing.assert_array_equal(can_exercise_early(rows), expected)
    assert 0 < expected.sum() < len(rows)


# --- The model file -------------------------------------------------------------------------------


@pytest.mark.parametrize("form", FORMS)
def test_the_models_for_the_tests_in_cpp_are_current(form: str, tmp_path: Path) -> None:
    models.write_test_model(form, tmp_path)
    committed = models.FOLDER / form
    assert (tmp_path / "weights.bin").read_bytes() == (committed / "weights.bin").read_bytes()
    new, old = read_manifest(tmp_path), read_manifest(committed)
    for name in ("test_vectors_sha256",):  # the last digits may differ between machines
        new.pop(name), old.pop(name)
    assert new == old
    tables = [
        np.genfromtxt(folder / "test_vectors.csv", delimiter=",", skip_header=1)[:, 1:]
        for folder in (tmp_path, committed)
    ]
    np.testing.assert_allclose(tables[0], tables[1], rtol=1e-9, atol=1e-9)


def test_the_curve_for_the_tests_in_cpp_is_current(tmp_path: Path) -> None:
    models.write_curve(tmp_path / "new.csv")
    new, old = (
        np.genfromtxt(path, delimiter=",", skip_header=1)
        for path in (tmp_path / "new.csv", models.CURVE)
    )
    np.testing.assert_allclose(new, old, rtol=1e-8)


def test_a_model_can_be_read_back(tmp_path: Path) -> None:
    models.write_test_model("premium", tmp_path)
    expected = as_stored(models.random_network("premium", seed=1))
    actual = read_network(tmp_path)
    assert (actual.form, actual.widths) == (expected.form, expected.widths)
    for name in ("input_low", "input_high", "parameters"):
        assert torch.equal(getattr(actual, name), getattr(expected, name))


@pytest.mark.parametrize("name", ["manifest.txt", "weights.bin"])
def test_a_changed_model_is_refused(name: str, tmp_path: Path) -> None:
    models.write_test_model("whole_boundary", tmp_path)
    content = bytearray((tmp_path / name).read_bytes())
    content[len(content) // 2] ^= 1
    (tmp_path / name).write_bytes(content)
    with pytest.raises(ValueError, match="changed"):
        read_network(tmp_path)


# --- Training -------------------------------------------------------------------------------------


def small_problem(form: str, widths: tuple[int, ...], count: int):
    """A network with random weights, and examples labelled by another one."""
    rows = models.random_contracts(count, seed=8)
    rows = rows[can_exercise_early(rows)]
    # The first guess is a sensible teacher for all forms.
    teacher = models.random_network("corrects_first_guess", seed=9)
    teacher = replace(teacher, parameters=teacher.parameters * 0.1)
    puts = unit_puts(rows)
    gaps = first_guess(puts.scaled())
    boundary = torch.exp(-gaps[:, -1] * puts.scaled().deviation)
    boundary = torch.where(gaps[:, -1].abs() <= 5.0, boundary, math.nan).numpy()
    examples = make_examples(form, labelled(rows, network_greeks(teacher, rows)), boundary)
    network = new_network(form, widths[1:-1], examples)
    generator = torch.Generator().manual_seed(10)
    parameters = initial_parameters(form, network.widths, generator)
    return replace(network, parameters=parameters), examples


@pytest.mark.parametrize("form", FORMS)
def test_derivatives_match_automatic_differentiation(form: str) -> None:
    network, examples = small_problem(form, (4, 5, 6, 1), 2)
    goal = Goal(form, LIMITS)
    derivatives = Derivatives(goal, network, examples)
    rows = torch.zeros(len(ERRORS), len(examples), len(network.parameters), dtype=torch.float64)
    for column in range(len(ERRORS)):
        contracts, found = derivatives.rows(column)
        rows[column, contracts] = found

    parameters = network.parameters.clone().requires_grad_()
    errors = goal.errors(goal.outputs(network, examples, parameters), examples)
    order = by_neuron(network.widths)

    def gradient(error: torch.Tensor) -> torch.Tensor:
        return torch.autograd.grad(error, parameters, retain_graph=True)[0][order]

    expected = torch.stack([torch.stack([gradient(x) for x in column]) for column in errors.T])
    scale = expected.abs().amax(dim=2, keepdim=True) + 1e-9
    assert float(((rows - expected) / scale).abs().max()) < 1e-10

    flat = expected.flatten(0, 1)
    actual = curvature(goal, network, examples).tril()
    product = (flat.T @ flat / len(examples)).tril()
    assert float((actual - product).abs().max()) < 1e-10 * float(product.abs().max())


def test_a_boundary_far_from_all_contracts_teaches_nothing() -> None:
    """It would also stretch the range of the inputs, which leaves few digits for real contracts."""
    rows = models.random_contracts(3, seed=16)
    rows = rows[can_exercise_early(rows)]
    network = models.random_network("premium", seed=17)
    labels = labelled(rows, network_greeks(network, rows))
    boundary = np.full(len(rows), 0.9)
    boundary[::3] = np.nan
    examples = make_examples("premium", labels, boundary)
    goal = Goal("premium", LIMITS)
    errors = goal.errors(goal.outputs(network, examples, network.parameters), examples)
    assert bool((errors[::3, 3:] == 0.0).all())
    assert bool((errors[1::3, 3:] != 0.0).all())
    assert bool(torch.isfinite(errors).all())
    none = make_examples("premium", labels, np.full(len(rows), np.nan))
    highest = float(new_network("premium", (3,), none).input_high[0])
    assert highest == float(none.inputs[:, 0, 0].max()) or highest < 5.1


def test_the_errors_are_those_of_the_whole_pricer() -> None:
    """The first three errors are what the C++ pricer is judged by."""
    rows = models.random_contracts(6, seed=11)
    rows = rows[can_exercise_early(rows)]
    network = models.random_network("corrects_first_guess", seed=12)
    expected = network_greeks(models.random_network("corrects_first_guess", seed=13), rows)
    examples = make_examples("corrects_first_guess", labelled(rows, expected))
    goal = Goal("corrects_first_guess", LIMITS)
    errors = goal.errors(goal.outputs(network, examples, network.parameters), examples).numpy()

    carry = np.exp(-rows["dividend_yield"] * rows["maturity"])
    unit = rows["spot"] * carry
    # Negative vegas count as zero.
    expected[:, 2] = np.maximum(expected[:, 2], 0.0)
    difference = (network_greeks(network, rows) - expected) / np.stack((unit, carry, unit), axis=1)
    scaled = difference / np.array([LIMITS[name] for name in ERRORS[:3]])
    np.testing.assert_allclose(errors[:, :3], scaled, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(
        goal.price_errors(network, examples).numpy(), difference[:, 0], atol=1e-14
    )


SETTINGS = Settings(
    seconds=1e9,
    adam_steps=20,
    adam_contracts=64,
    adam_first_rate=3e-3,
    adam_last_rate=1e-4,
    contracts=200,
    trial_contracts=150,
    curvature_contracts_per_weight=1.0,
    fewest_curvature_contracts=100,
    curvature_memory=0.5,
    first_damping=1.0,
    damping_factor=math.sqrt(10.0),
    most_damping_trials=5,
    validate_every_adam_steps=10,
)


def small_trainer(form: str, seed: int = 14) -> Trainer:
    network, examples = small_problem(form, (4, 6, 5, 1), 20)
    return Trainer(network, Goal(form, LIMITS), SETTINGS, examples, examples, len(examples), seed)


@pytest.mark.parametrize(
    ("form", "share_left"),
    [
        ("corrects_first_guess", 0.2),
        ("whole_boundary", 0.2),
        ("corrects_shared_curve", 0.2),
        ("premium", 0.5),
    ],
)
def test_training_reduces_the_loss(form: str, share_left: float) -> None:
    trainer = small_trainer(form)
    every = torch.arange(len(trainer.examples))
    start = trainer.loss(every, trainer.state.parameters)
    for _ in range(20):
        trainer.adam_step()
    middle = trainer.loss(every, trainer.state.parameters)
    for _ in range(12):
        line = trainer.second_order_step()
        assert line["after"] <= line["loss"]
    end = trainer.loss(every, trainer.state.parameters)
    assert middle < start
    assert end < share_left * middle


def test_all_cores_together_get_the_sums_of_one(monkeypatch) -> None:
    trainer = small_trainer("corrects_first_guess")
    monkeypatch.setattr(training_module, "CHUNK", 7)
    parameters = trainer.state.parameters
    for count in (2, 95):  # some workers get no contract at first
        rows = trainer.draw(count)
        examples = trainer.examples[rows]
        weights = parameters.clone().requires_grad_()
        errors = trainer.goal.errors(
            trainer.goal.outputs(trainer.network, examples, weights), examples
        )
        squares = (errors * errors).mean(dim=0)
        (gradient,) = torch.autograd.grad(squares.sum() / 2.0, weights)
        found_squares, found_gradient = trainer.loss_and_gradient(rows)
        np.testing.assert_allclose(found_squares, squares.detach().numpy(), rtol=1e-12)
        torch.testing.assert_close(found_gradient, gradient, rtol=1e-9, atol=1e-12)
        assert trainer.loss(rows, parameters) == pytest.approx(
            float(squares.detach().sum()), rel=1e-12
        )


def test_workers_end_with_the_main_process_and_report_failures(tmp_path) -> None:
    code = """
import os, sys, torch
from differentiable_pricing.ml.american_network_training import Workers
class Owner:
    def number(self, parameters, rows):
        return os.getpid() if len(rows) else 1 / 0
workers = Workers(Owner())
print(*workers.run("number", torch.zeros(1), torch.arange(4)), flush=True)
if sys.argv[1] == "fail":
    workers.run("number", torch.zeros(1), torch.arange(3))
os.kill(os.getpid(), 9)
"""
    for how in ("fail", "be killed"):
        done = subprocess.run([sys.executable, "-c", code, how], capture_output=True, text=True)
        assert done.returncode != 0
        assert ("ZeroDivisionError" in done.stderr) == (how == "fail")
        assert ("a worker process failed" in done.stderr) == (how == "fail")
        workers = [Path("/proc") / process for process in done.stdout.split()]
        assert len(set(workers)) == 4
        deadline = time.monotonic() + 10.0
        while any(worker.exists() for worker in workers) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not any(worker.exists() for worker in workers)


def test_a_stopped_run_continues_with_the_same_steps() -> None:
    whole, first = small_trainer("corrects_first_guess"), small_trainer("corrects_first_guess")
    for _ in range(15):
        whole.adam_step()
    for _ in range(9):
        first.adam_step()
    first.state.generator = first.generator.get_state()
    second = small_trainer("corrects_first_guess", seed=99)
    second.resume(State(**vars(first.state)))
    for _ in range(6):
        second.adam_step()
    assert torch.equal(whole.state.parameters, second.state.parameters)


@pytest.fixture
def steady_clock(monkeypatch) -> None:
    """Whenever a run looks at the clock, a second has passed, however busy the computer is."""
    seconds = itertools.count()
    clock = SimpleNamespace(monotonic=lambda: float(next(seconds)))
    monkeypatch.setattr(training_module, "time", clock)


@pytest.mark.usefixtures("steady_clock")
def test_a_stopped_run_continues_in_the_second_phase() -> None:
    """The mean curvature is not saved, so the steps differ. They must still improve the network."""
    first = small_trainer("corrects_first_guess")
    first.settings = replace(SETTINGS, seconds=30.0)
    first.run(lambda line: None, lambda state: None)
    saved = first.state
    assert saved.step >= 2
    second = small_trainer("corrects_first_guess", seed=99)
    second.settings = replace(SETTINGS, seconds=saved.seconds + 10.0)
    second.resume(replace(saved, history=[]))
    lines: list[dict] = []
    second.run(lines.append, lambda state: None)
    assert lines[0]["step"] == f"second order {saved.step + 1}"
    assert lines[0]["seconds"] > saved.seconds
    assert second.state.best_rmse <= saved.best_rmse
    assert lines[-1]["loss"] < 2.0 * saved.history[-1]["loss"]


@pytest.mark.usefixtures("steady_clock")
def test_the_best_step_on_the_validation_set_is_kept() -> None:
    trainer = small_trainer("corrects_first_guess")
    lines = []
    trainer.settings = replace(SETTINGS, seconds=30.0)
    trainer.run(lines.append, lambda state: None)
    state = trainer.state
    found = [line["validation_price_rmse"] for line in lines]
    assert state.best_rmse == min(found)
    assert state.best_step == lines[found.index(min(found))]["step"]
    assert trainer.price_rmse(state.best_parameters) == state.best_rmse
    assert [line["step"] for line in lines[:3]] == ["adam 10", "adam 20", "second order 1"]
    assert all(a["seconds"] <= b["seconds"] for a, b in pairwise(lines))


def test_contracts_without_early_exercise_are_refused() -> None:
    rows = models.random_contracts(2, seed=15)
    rows["type"], rows["rate"] = 0.0, 0.0
    with pytest.raises(ValueError, match="never exercised early"):
        make_examples("corrects_first_guess", labelled(rows, np.zeros((len(rows), 3))))


def test_the_corrections_are_chebyshev_polynomials_that_vanish_at_expiry() -> None:
    left = network_module.LEFT.numpy()
    for degree, line in enumerate(CORRECTIONS.numpy()):
        polynomial = np.polynomial.chebyshev.Chebyshev.basis(degree)(2.0 * left - 1.0)
        np.testing.assert_allclose(line, left * polynomial, atol=1e-14)


def test_the_planned_networks_have_the_planned_number_of_weights() -> None:
    counts = {(4, 32, 32, 7): 1447, (4, 64, 64, 7): 4935, (4, 64, 64, 64, 1): 8705}
    for widths, count in counts.items():
        assert weight_count(widths) == count
        assert len(initial_parameters("premium", widths, torch.Generator())) == count
    assert isinstance(models.random_network("premium", seed=1), Network)

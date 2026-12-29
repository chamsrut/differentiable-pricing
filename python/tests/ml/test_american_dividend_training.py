"""Tests of the training of the network for cash dividends (task 10C)."""

from __future__ import annotations

import itertools
import math
import os
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import american_dividend_models as models
import numpy as np
import pytest
import torch
from differentiable_pricing.ml import american_dividend_plain as plain
from differentiable_pricing.ml.american_dividend_network import (
    Scales,
    as_seen,
    first_weights,
    scales_of,
)
from differentiable_pricing.ml.american_dividend_training import (
    CorrectionShare,
    Examples,
    Goal,
    Settings,
    Share,
    State,
    Trainer,
    Workers,
    shared_zeros,
)

GOAL = Goal(price=3e-6, delta=1e-4, outlier=10.0)
SETTINGS = Settings(
    seconds=0.0,
    reaction_step=0.01,
    first_damping=1e-3,
    damping_factor=4.0,
    most_damping_trials=8,
    bend_step=0.1,
    most_bend=1.5,
)
WIDTH = 32


@pytest.fixture(scope="module")
def examples() -> Examples:
    return models.labelled(120, seed=11)


@pytest.fixture(scope="module")
def scales(examples: Examples) -> Scales:
    return scales_of(as_seen(models.pricer().inputs(examples.problems)))


def make_share(scales: Scales) -> Callable[..., CorrectionShare]:
    return lambda *common: CorrectionShare(models.pricer(), WIDTH, scales, *common)


def some_weights(seed: int) -> torch.Tensor:
    random = torch.Generator().manual_seed(seed)
    weights = first_weights(WIDTH, random)
    return weights + 0.02 * torch.randn(len(weights), generator=random, dtype=torch.float64)


PLAIN = plain.Size(6, 8)


def plain_scales(examples: Examples) -> plain.Scales:
    given = (examples.problems, np.log(examples.spots))
    return plain.scales_of(plain.as_seen(*map(torch.from_numpy, given)))


def some_plain_weights(seed: int) -> torch.Tensor:
    random = torch.Generator().manual_seed(seed)
    weights = plain.first_weights(PLAIN, random)
    return weights + 0.05 * torch.rand(len(weights), generator=random, dtype=torch.float64)


# --- The goal -------------------------------------------------------------------------------------


def test_errors_are_in_units_of_their_limits(examples: Examples) -> None:
    values = np.stack((examples.price, examples.delta), 1)
    assert not GOAL.errors(values, examples).any()
    values[:, 0] += 3e-6 * examples.spots
    values[:, 1] -= 2e-4
    errors = GOAL.errors(values, examples)
    np.testing.assert_allclose(errors[:, 0], 1.0, atol=1e-8)
    np.testing.assert_allclose(errors[:, 1], -2.0, atol=1e-8)


def test_large_errors_count_less() -> None:
    errors = np.array([0.1, 1.0, 10.0, 1000.0])[:, None, None] * np.ones((4, 2, 8))
    losses, growth = GOAL.losses(errors)
    np.testing.assert_allclose(losses[:2], [0.01, 1.0], rtol=0.01)
    np.testing.assert_allclose(losses[2:], [100.0 * math.log(2.0), 100.0 * math.log(1e4 + 1.0)])
    np.testing.assert_allclose(growth, [1.0, 1.0, 0.5, 1e-4], rtol=0.02)
    higher, _ = GOAL.losses(1.0001 * errors)
    squares = np.mean(errors**2, (1, 2))
    np.testing.assert_allclose((higher - losses) / (1.0001**2 - 1.0), growth * squares, rtol=1e-3)


# --- One share ------------------------------------------------------------------------------------


@pytest.fixture(scope="module", params=["corrections", "plain"])
def kind(
    request: pytest.FixtureRequest, examples: Examples, scales: Scales
) -> tuple[Share, Callable[[int], torch.Tensor]]:
    """The share of a worker with all problems, and random weights for a seed."""
    corrects = request.param == "corrections"
    weights = some_weights if corrects else some_plain_weights
    count = len(weights(1))
    common = (GOAL, SETTINGS, examples, examples[:20], shared_zeros(2, count, count), 0)
    if corrects:
        return make_share(scales)(*common), weights
    return plain.PlainShare(models.pricer(), PLAIN, plain_scales(examples), *common), weights


@pytest.fixture
def share(kind: tuple[Share, Callable[[int], torch.Tensor]]) -> Share:
    return kind[0]


@pytest.fixture
def weights_of(kind: tuple[Share, Callable[[int], torch.Tensor]]) -> Callable[[int], np.ndarray]:
    return lambda seed: kind[1](seed).numpy()


Weights = Callable[[int], np.ndarray]


def test_the_share_only_sorts_its_problems(share: Share, examples: Examples) -> None:
    assert not np.array_equal(share.examples.problems, examples.problems)
    order = np.lexsort(share.examples.problems.T), np.lexsort(examples.problems.T)
    for name in ("problems", "spots", "price", "delta"):
        sorted_ones, given = getattr(share.examples, name), getattr(examples, name)
        np.testing.assert_array_equal(sorted_ones[order[0]], given[order[1]])


def test_derivatives_predict_a_small_step(share: Share, weights_of: Weights) -> None:
    weights = weights_of(1)
    loss, squares, gradient = share.begin(weights)
    errors = share.errors(weights)
    np.testing.assert_allclose(loss, GOAL.losses(errors)[0].sum())
    np.testing.assert_allclose(squares, (errors**2).sum((0, 2)))
    assert share.loss(weights) == loss

    step = 1e-4 * np.random.default_rng(3).standard_normal(len(weights))
    rows = np.arange(len(errors))
    predicted = (share.derivatives(rows) @ step).reshape(errors.shape)
    real = share.errors(weights + step) - share.errors(weights - step)
    assert np.quantile(np.abs(real / 2.0 - predicted), 0.95) < 0.02 * np.std(predicted)
    change = share.loss(weights + step) - share.loss(weights - step)
    # The gradient is that of half the loss.
    np.testing.assert_allclose(change / 4.0, gradient @ step, rtol=0.02)


def test_products_with_derivatives(share: Share, weights_of: Weights) -> None:
    weights = weights_of(2)
    share.begin(weights)
    count, spots = share.examples.spots.shape
    found = share.derivatives(np.arange(count)).reshape(count, 2, spots, -1)
    numbers = np.random.default_rng(4).standard_normal((count, 2, spots))
    np.testing.assert_allclose(
        share.pull(numbers), np.einsum("pes,pesw->w", numbers, found), rtol=1e-9, atol=1e-6
    )

    # The curvature of half the loss, if the errors were straight lines.
    _, growth = GOAL.losses(share.errors(weights))
    roots = np.sqrt(growth / (2 * spots))[:, None, None, None]
    some = (found * roots).reshape(-1, len(weights))
    share.curvature()
    share.add_curvatures()
    curvature = some.T @ some
    np.testing.assert_allclose(share._curvatures[1], curvature, atol=1e-5 * curvature.max())
    np.testing.assert_allclose(share._curvatures[1].diagonal(), curvature.diagonal(), rtol=1e-2)


def test_the_bend_of_the_errors(share: Share, weights_of: Weights) -> None:
    weights = weights_of(5)
    step = 0.05 * np.random.default_rng(6).standard_normal(len(weights))
    share.begin(weights)
    ends = [share.errors(weights + sign * 0.1 * step) for sign in (1.0, 0.0, -1.0)]
    second = (ends[0] - 2.0 * ends[1] + ends[2]) / 0.01
    _, growth = GOAL.losses(ends[1])
    expected = share.pull(growth[:, None, None] / 8.0 * second)
    np.testing.assert_allclose(share.bend(weights, step), expected, rtol=1e-9)


# --- Processes ------------------------------------------------------------------------------------


class Counter:
    def __init__(self, index: int) -> None:
        self.index = index
        self.calls = 0

    def add(self, number: int) -> tuple[int, int]:
        self.calls += 1
        return self.index, self.calls * number

    def fail(self) -> None:
        os._exit(1)


def test_workers_keep_their_own_objects() -> None:
    workers = Workers(3, Counter)
    assert workers.run("add", 2) == [(0, 2), (1, 2), (2, 2)]
    assert workers.run("add", 5) == [(0, 10), (1, 10), (2, 10)]
    with pytest.raises(RuntimeError, match="a worker process failed"):
        workers.run("fail")
    workers.close()


def test_workers_share_memory() -> None:
    numbers = shared_zeros(2, 3)

    class Writer:
        def __init__(self, index: int) -> None:
            self.index = index

        def write(self) -> None:
            numbers[self.index] = 1.0 + self.index

    workers = Workers(2, Writer)
    workers.run("write")
    np.testing.assert_array_equal(numbers, [[1.0] * 3, [2.0] * 3])
    workers.close()


# --- Training -------------------------------------------------------------------------------------


def new_trainer(examples: Examples, scales: Scales, cores: int, **settings: Any) -> Trainer:
    weights = first_weights(WIDTH, torch.Generator().manual_seed(1))
    return Trainer(
        *(weights, make_share(scales), GOAL, replace(SETTINGS, **settings)),
        *(examples, models.labelled(30, seed=12), cores),
    )


def test_the_number_of_processes_does_not_matter(examples: Examples, scales: Scales) -> None:
    weights = some_weights(7)
    lines = []
    for cores in (1, 3):
        trainer = new_trainer(examples, scales, cores)
        trainer.state.weights = weights
        validation = trainer.validate(weights)
        line = trainer.step()
        lines.append([*validation, trainer.loss(trainer.state.weights), *line.values()])
        np.testing.assert_allclose(trainer._curvatures[-1], trainer._curvatures[-1].T)
        trainer.close()
    np.testing.assert_allclose(lines[0], lines[1], rtol=1e-6)


def test_training_copies_a_network(examples: Examples, scales: Scales) -> None:
    trainer = new_trainer(examples, scales, 2, seconds=math.inf)
    start_curve, _ = trainer.validate(trainer.state.weights)
    saved: list[State] = []

    class Enough(Exception):
        pass

    def save(state: State) -> None:
        saved.append(replace(state, history=list(state.history)))
        if state.step == 6:
            raise Enough

    with pytest.raises(Enough):
        trainer.run(lambda line: None, save)
    trainer.close()

    history = saved[-1].history
    assert [line["step"] for line in history] == list(range(1, 7))
    for line, following in itertools.pairwise(history):
        assert line["after"] <= line["loss"]
        assert following["loss"] == pytest.approx(line["after"], rel=1e-9)
        assert following["seconds"] >= line["seconds"]
    errors = [line["validation_price_rmse"] for line in history]
    assert history[-1]["price_rmse"] < 0.05 * history[0]["price_rmse"]
    assert saved[-1].best_rmse == min(errors) < 0.2 * start_curve
    assert errors[saved[-1].best_step - 1] == min(errors)

    # A stopped run goes on in the same way.
    again = new_trainer(examples, scales, 2, seconds=math.inf)
    again.state = saved[3]
    with pytest.raises(Enough):
        again.run(lambda line: None, save)
    again.close()
    for line, expected in zip(saved[-1].history, history, strict=True):
        assert line["loss"] == pytest.approx(expected["loss"], rel=1e-6)
    assert again.state.seconds >= saved[3].seconds


def test_the_time_of_all_parts_counts(examples: Examples, scales: Scales) -> None:
    trainer = new_trainer(examples, scales, 2, seconds=100.0)
    trainer.state.seconds = 100.5
    trainer.run(lambda line: None, lambda state: None)
    assert trainer.state.step == 0
    trainer.state.seconds = 99.99
    trainer.run(lambda line: None, lambda state: None)
    assert trainer.state.step == 1
    trainer.close()

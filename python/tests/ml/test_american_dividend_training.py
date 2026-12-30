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
    layers,
    scales_of,
)
from differentiable_pricing.ml.american_dividend_training import (
    MOST_DAMPING,
    ROUNDING,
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
    most_corrections=5,
    patience=1000,
    least_progress=0.01,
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


def test_puts_next_to_the_boundary(examples: Examples, scales: Scales) -> None:
    """A boundary that is far too high still teaches the network something."""
    share = make_share(scales)(GOAL, SETTINGS, examples, examples[:20], shared_zeros(2, 1, 1), 0)
    weights = some_weights(5)
    layers(weights, WIDTH).direct_start[0] = 1.0
    share.prepare(weights.numpy())
    priced = share.pricer.prices(
        share.examples.problems, share.examples.spots, share._terms(weights.numpy())
    )
    reactions = np.abs(share._reactions).max(3)
    early = share.examples.held & (priced[:, 1] == -1.0)
    assert early.sum() > 15
    # If someone almost certainly exercises right after the first ex-date, the price does not depend
    # on the boundary.
    assert (reactions.max(1)[early] > 0.0).mean() > 0.5
    # The model that a file holds may exercise them.
    values = share.validation_values(weights.numpy())
    assert ((values[:, 1] == -1.0) & share.validation.held).any()


def share_with(
    kind: str, examples: Examples, scales: Scales
) -> tuple[Share, Callable[[int], torch.Tensor]]:
    """The share of a worker with all problems, and random weights for a seed."""
    weights = some_weights if kind == "corrections" else some_plain_weights
    count = len(weights(1))
    common = (GOAL, SETTINGS, examples, examples[:20], shared_zeros(2, count, count), 0)
    if kind == "corrections":
        return make_share(scales)(*common), weights
    return plain.PlainShare(models.pricer(), PLAIN, plain_scales(examples), *common), weights


@pytest.mark.parametrize("kind", ["corrections", "plain"])
def test_only_the_price_counts_if_the_label_exercises(
    kind: str, examples: Examples, scales: Scales
) -> None:
    spots = examples.spots
    exercised = Examples(examples.problems, spots, 1.0 - spots, np.full(spots.shape, -1.0))
    share, weights_of = share_with(kind, exercised, scales)
    errors = share.prepare(weights_of(5).numpy())
    assert not errors[:, 1].any()
    price, delta = np.split(share.derivatives(np.arange(len(errors))), 2, axis=1)
    held = errors[:, 0] > 0.0
    assert price.any(2)[held].mean() > 0.9
    assert not price.any(2)[~held].any()
    assert not delta.any()


@pytest.fixture(scope="module", params=["corrections", "plain"])
def kind(
    request: pytest.FixtureRequest, examples: Examples, scales: Scales
) -> tuple[Share, Callable[[int], torch.Tensor]]:
    return share_with(request.param, examples, scales)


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
    again, same = share.look(weights)
    assert again == loss
    np.testing.assert_array_equal(same, gradient)

    step = 1e-4 * np.random.default_rng(3).standard_normal(len(weights))
    rows = np.arange(len(errors))
    predicted = (share.derivatives(rows) @ step).reshape(errors.shape)
    real = share.errors(weights + step) - share.errors(weights - step)
    assert np.quantile(np.abs(real / 2.0 - predicted), 0.95) < 0.02 * np.std(predicted)
    change = share.look(weights + step)[0] - share.look(weights - step)[0]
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


def test_a_look_uses_the_derivatives_of_the_last_beginning(
    share: Share, weights_of: Weights
) -> None:
    share.begin(weights_of(7))
    there = weights_of(8)
    errors = share.errors(there)
    losses, growth = GOAL.losses(errors)
    loss, gradient = share.look(there)
    np.testing.assert_allclose(loss, losses.sum())
    expected = share.pull(growth[:, None, None] / errors[0].size * errors)
    np.testing.assert_allclose(gradient, expected, rtol=1e-9)
    assert not np.allclose(gradient, share.begin(there)[2], rtol=1e-2)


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
        lines.append([*validation, trainer.look(trainer.state.weights)[0], *line.values()])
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
        assert line["after"] <= line["loss"] * (1.0 + ROUNDING)
        assert following["loss"] == pytest.approx(line["after"], rel=1e-9)
        assert following["seconds"] >= line["seconds"]
    errors = [line["validation_price_rmse"] for line in history]
    assert history[-1]["price_rmse"] < 0.05 * history[0]["price_rmse"]
    assert saved[-1].best_rmse == min(errors) < 0.2 * start_curve
    assert errors[saved[-1].best_step - 1] == min(errors)

    # A stopped run goes on in the same way.
    again = new_trainer(examples, scales, 2, seconds=math.inf)
    again.continue_from(saved[3], saved[3].code)
    with pytest.raises(Enough):
        again.run(lambda line: None, save)
    again.close()
    for line, expected in zip(saved[-1].history, history, strict=True):
        assert line["loss"] == pytest.approx(expected["loss"], rel=1e-6)
    assert again.state.seconds >= saved[3].seconds


def one_problem(share: type[Share], penalty: float = 0.0, **settings: Any) -> Trainer:
    one = Examples(*(np.ones((1, 1)) for _ in range(4)))
    first = torch.ones(1, dtype=torch.float64)
    return Trainer(
        *(first, share, GOAL, replace(SETTINGS, **settings), one, one),
        cores=1,
        penalty=torch.full((1,), penalty, dtype=torch.float64),
    )


class Wall(Share):
    """One error that falls with the only weight, but jumps if a step is too long."""

    def errors(self, weights: np.ndarray) -> np.ndarray:
        error = weights[0] if weights[0] > 0.9 else 2.0 + max(weights[0], 0.0)
        return np.array([[[error], [0.0]]])

    prepare = validation_values = errors

    def derivatives(self, rows: np.ndarray) -> np.ndarray:
        return np.array([[[1.0], [0.0]]])

    def pull(self, numbers: np.ndarray) -> np.ndarray:
        return numbers[0, 0]


def test_a_step_that_is_too_long_becomes_shorter() -> None:
    """Behind the jump, less damping gives a smaller loss, too, but never one that helps."""
    trainer = one_problem(Wall, first_damping=0.01)
    weights = [1.0]
    for _ in range(5):
        line = trainer.step()
        assert line["after"] < line["loss"]
        weights.append(float(trainer.state.weights[0]))
    trainer.close()
    assert all(0.9 < new < old for old, new in itertools.pairwise(weights))


class Rough(Share):
    """The weight hardly matters for the loss, which seems to rise a little with every look."""

    looks = 0

    def errors(self, weights: np.ndarray) -> np.ndarray:
        self.looks += 1
        return np.array([[[1.0 + 1e-7 * self.looks], [1e-4 * weights[0]]]])

    prepare = validation_values = errors

    def derivatives(self, rows: np.ndarray) -> np.ndarray:
        return np.array([[[0.0], [1e-4]]])

    def pull(self, numbers: np.ndarray) -> np.ndarray:
        return 1e-4 * numbers[0, 1]


def test_rounding_does_not_stop_the_training() -> None:
    trainer = one_problem(Rough)
    for _ in range(3):
        line = trainer.step()
        assert line["loss"] < line["after"] < line["loss"] * (1.0 + ROUNDING)
    trainer.close()
    assert abs(float(trainer.state.weights[0])) < 1e-3
    assert trainer.state.damping < SETTINGS.first_damping


class Line(Share):
    """One error that is a straight line in the only weight. It would like the weight to be 1.1."""

    def errors(self, weights: np.ndarray) -> np.ndarray:
        return np.array([[[weights[0] - 1.1], [0.0]]])

    prepare = validation_values = errors

    def derivatives(self, rows: np.ndarray) -> np.ndarray:
        return np.array([[[1.0], [0.0]]])

    def pull(self, numbers: np.ndarray) -> np.ndarray:
        return numbers[0, 0]


def test_the_penalty_counts_in_every_part_of_a_step() -> None:
    trainer = one_problem(Line, penalty=0.25, first_damping=1e-9)
    before = trainer.look(trainer.state.weights)[0]
    assert before == pytest.approx(0.1**2 / 2.0 + 0.25, rel=1e-4)
    line = trainer.step()
    trainer.close()
    # (w - 1.1)^2 / 2 + w^2 / 4 is smallest at two thirds of 1.1. One step is enough.
    assert float(trainer.state.weights[0]) == pytest.approx(2.2 / 3.0, rel=1e-3)
    assert line["loss"] == before
    assert line["after"] == pytest.approx(1.1**2 / 6.0, rel=1e-3)


def test_training_ends_when_the_loss_hardly_falls_any_more() -> None:
    trainer = one_problem(Line, penalty=0.25, seconds=60.0, patience=3)
    reason = trainer.run(lambda line: None, lambda state: None)
    assert reason == "3 steps lowered the loss by less than the least progress"
    losses = [line["after"] for line in trainer.state.history]
    assert 3 < len(losses) < 10
    assert losses[-1] > 0.99 * losses[-4]
    assert all(after < 0.99 * before for before, after in zip(losses, losses[3:-1], strict=False))
    # It does not go on after a restart.
    trainer.run(lambda line: None, lambda state: None)
    assert trainer.state.step == len(losses)
    trainer.close()


class Hopeless(Line):
    """The loss is higher after every step, however short it is."""

    looks = 0

    def errors(self, weights: np.ndarray) -> np.ndarray:
        self.looks += 1
        return np.array([[[1.0 + 1e-3 * self.looks], [0.0]]])

    prepare = validation_values = errors


class Curve(Line):
    """One error that falls ever more slowly with the only weight, which should end at 2."""

    def errors(self, weights: np.ndarray) -> np.ndarray:
        return np.array([[[np.log(weights[0] / 2.0)], [0.0]]])

    prepare = validation_values = errors


@pytest.mark.parametrize("most_bend", [0.0, SETTINGS.most_bend])
def test_a_step_is_corrected_for_the_errors_at_its_end(most_bend: float) -> None:
    """The derivative is always that of the beginning, where the only weight is 1."""
    missing = []
    for most_corrections in range(5):
        settings = {"most_bend": most_bend, "most_corrections": most_corrections}
        trainer = one_problem(Curve, first_damping=1e-9, **settings)
        line = trainer.step()
        trainer.close()
        assert line["corrections"] == most_corrections
        missing.append(2.0 - float(trainer.state.weights[0]))
    step = np.log(2.0)
    bend = np.log1p(-((SETTINGS.bend_step * step) ** 2)) / SETTINGS.bend_step**2
    assert missing[0] == pytest.approx(1.0 - step + 0.5 * bend * (most_bend > 0.0))
    # Close to the end, the derivative is 0.5 instead of 1. So half of what is missing remains.
    for before, after in itertools.pairwise(missing):
        assert 0.0 < after < 0.65 * before


class Hidden(Line):
    """After a step, all errors look larger. So only a long step is visibly worth it."""

    def errors(self, weights: np.ndarray) -> np.ndarray:
        return 1.01 * Line.errors(self, weights)


def test_the_damping_starts_anew_where_no_step_helps() -> None:
    trainer = one_problem(Hidden)
    trainer.state.damping = MOST_DAMPING
    lines = [trainer.step() for _ in range(2)]
    trainer.close()
    assert [line["accepted"] for line in lines] == [False, True]
    assert lines[0]["damping"] == MOST_DAMPING
    assert lines[1]["after"] < 0.5 * lines[1]["loss"]


def test_training_ends_when_no_step_helps() -> None:
    """With the most damping, all further steps would be the same."""
    trainer = one_problem(Hopeless, seconds=60.0)
    reason = trainer.run(lambda line: None, lambda state: None)
    trainer.close()
    assert reason == "no step lowered the loss any more"
    history = trainer.state.history
    assert not any(line["accepted"] for line in history)
    assert [line["damping"] for line in history[-2:]] == [MOST_DAMPING] * 2
    assert all(line["damping"] < MOST_DAMPING for line in history[:-2])
    assert len(history) < SETTINGS.patience
    assert float(trainer.state.weights[0]) == 1.0


def test_what_other_code_has_measured_does_not_count() -> None:
    """The code that saved the state had an error: it found small losses and stopped too early."""
    line = {"after": 1e-9, "accepted": True, "damping": 1.0}
    lines = [{"step": step, **line} for step in range(1, 9)]
    weights = [torch.tensor([each], dtype=torch.float64) for each in (0.3, 0.5)]
    state = State(weights[0], 1.0, 8, 7.0, 1e-12, 2, weights[1], lines, "with an error", 0, 5)

    trainer = one_problem(Line, penalty=0.25, seconds=60.0, patience=3)
    trainer.continue_from(replace(state, history=list(lines)), "with an error")
    assert trainer.reason_to_stop() is not None  # what it would do without the correction
    assert trainer.state.best_rmse == 1e-12
    assert (trainer.state.damping, trainer.state.idle) == (1.0, 5)

    trainer.continue_from(replace(state, history=list(lines)), "corrected")
    assert trainer.reason_to_stop() is None
    assert (trainer.state.damping, trainer.state.idle) == (SETTINGS.first_damping, 0)
    # The error of the second weights is smaller, and more training makes it smaller still.
    errors = [trainer.validate(each)[0] for each in weights]
    assert trainer.state.best_rmse == errors[1] < errors[0]
    assert (trainer.state.best_step, trainer.state.seconds) == (2, 7.0)
    reason = trainer.run(lambda line: None, lambda state: None)
    trainer.close()
    assert reason != "the time was over"
    # A comparison needs four losses of the corrected code.
    assert trainer.state.step >= 8 + 4
    assert trainer.state.best_rmse < errors[1]
    assert trainer.state.best_step > 8
    assert trainer.state.seconds > 7.0


def test_the_time_of_all_parts_counts(examples: Examples, scales: Scales) -> None:
    trainer = new_trainer(examples, scales, 2, seconds=100.0)
    trainer.state.seconds = 100.5
    assert trainer.run(lambda line: None, lambda state: None) == "the time was over"
    assert trainer.state.step == 0
    trainer.state.seconds = 99.99
    trainer.run(lambda line: None, lambda state: None)
    assert trainer.state.step == 1
    trainer.close()

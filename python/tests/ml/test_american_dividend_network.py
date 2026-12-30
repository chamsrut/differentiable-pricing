"""Tests of the small network for cash dividends: formulas, C++ library, and model file (10C)."""

from __future__ import annotations

import csv
from functools import partial
from pathlib import Path

import american_dividend_models as models
import numpy as np
import pytest
import torch
from differentiable_pricing.ml import american_dividend_plain as plain
from differentiable_pricing.ml.american_dividend_file import NOTES, as_stored, write_model
from differentiable_pricing.ml.american_dividend_network import (
    FORM,
    POWERS,
    WIDTHS,
    as_seen,
    derivatives,
    first_weights,
    layers,
    network_terms,
    quotes,
    scales_of,
    smoothness_penalty,
    weight_count,
)
from differentiable_pricing.ml.american_dividend_pricer import (
    GREEKS,
    LATE_TERMS,
    PERIOD_TERMS,
    PERIODS,
    TERMS,
    problems_of,
)
from torch import Tensor

PROBLEMS, SPOTS = models.random_problems(90, seed=5)
SEEN = as_seen(models.pricer().inputs(PROBLEMS))


def terms_of(weights: Tensor, width: int) -> np.ndarray:
    """What the network of a model file finds for the problems."""
    late, periods = network_terms(weights, width, SEEN)
    return torch.cat((late, periods.flatten(1)), 1).numpy()


def later(problems: np.ndarray, years: np.ndarray) -> np.ndarray:
    """The same problems, if today is later by some years."""
    moved = problems.copy()
    moved[:, 3] -= years
    dates = moved[:, 5 : 5 + PERIODS]
    dates[...] = np.where(dates > 0.0, dates - years[:, None], 0.0)
    return moved


def first_date(problems: np.ndarray) -> np.ndarray:
    """The time to the first ex-date, or to expiry."""
    return np.where(problems[:, 4] > 0.0, problems[:, 5], problems[:, 3])


# --- The network ----------------------------------------------------------------------------------


@pytest.mark.parametrize(("width", "weights"), [(32, 1_481), (48, 2_169), (96, 4_233)])
def test_the_number_of_weights(width: int, weights: int) -> None:
    assert weight_count(width) == weights
    assert width in WIDTHS


@pytest.mark.parametrize("width", WIDTHS)
def test_derivatives_match_automatic_ones(width: int) -> None:
    random = torch.Generator().manual_seed(1)
    weights = models.random_weights(width, seed=3)
    some = SEEN[torch.arange(16)]
    periods = some.used.shape[1]
    by_late = torch.randn(16, 3, LATE_TERMS, generator=random, dtype=torch.float64)
    by_periods = torch.randn(16, 3, periods, PERIOD_TERMS, generator=random, dtype=torch.float64)
    by_periods *= some.used[:, None, :, None]

    def numbers(weights: Tensor) -> Tensor:
        late, found = network_terms(weights, width, some)
        return (by_late * late[:, None]).sum(-1) + (by_periods * found[:, None]).sum((-1, -2))

    expected = torch.autograd.functional.jacobian(numbers, weights)
    torch.testing.assert_close(
        derivatives(weights, width, some, by_late, by_periods), expected, atol=1e-11, rtol=1e-11
    )


@pytest.mark.parametrize("width", WIDTHS)
def test_a_model_file_holds_the_same_network_without_scales(width: int) -> None:
    scales = scales_of(SEEN)
    random = torch.Generator().manual_seed(2)
    weights = first_weights(width, random)
    weights += 0.1 * torch.randn(len(weights), generator=random, dtype=torch.float64)
    late, periods = network_terms(weights, width, scales.apply(SEEN))
    late_file, periods_file = network_terms(scales.to_file(weights, width), width, SEEN)
    torch.testing.assert_close(late_file, late, atol=1e-11, rtol=1e-11)
    torch.testing.assert_close(periods_file, periods @ POWERS.T, atol=1e-11, rtol=1e-11)


def test_the_terms_of_chebyshev_polynomials_become_those_of_powers() -> None:
    z = np.linspace(0.0, 1.0, 9)
    terms = np.array([0.3, -1.2, 0.7, 2.0, -0.4])
    powers = POWERS.numpy() @ terms
    expected = np.polynomial.chebyshev.chebval(2.0 * z - 1.0, terms)
    np.testing.assert_allclose(np.polynomial.polynomial.polyval(z, powers), expected, atol=1e-14)


def test_scaled_inputs_have_a_mean_of_zero_and_a_deviation_of_one() -> None:
    seen = scales_of(SEEN).apply(SEEN)
    for found in (seen.late, seen.periods[seen.used > 0.0]):
        torch.testing.assert_close(found.mean(0), torch.zeros(found.shape[1]).double())
        torch.testing.assert_close(found.std(0), torch.ones(found.shape[1]).double())


@pytest.mark.parametrize("width", WIDTHS)
def test_the_first_weights_leave_the_start_curve_alone(width: int) -> None:
    weights = first_weights(width, torch.Generator().manual_seed(3))
    assert not torch.equal(weights, first_weights(width, torch.Generator().manual_seed(4)))
    late, periods = network_terms(weights, width, scales_of(SEEN).apply(SEEN))
    assert not late.any()
    assert not periods.any()


@pytest.mark.parametrize("width", WIDTHS)
def test_only_terms_that_make_ripples_cost_something(width: int) -> None:
    penalty = layers(smoothness_penalty(width, 0.1), width)
    for free in (penalty.late_hidden, penalty.late_hidden_start, penalty.hidden):
        assert not free.any()
    assert not penalty.hidden_start.any()
    for matrix, constants in ((penalty.late_out, penalty.late_out_start), (penalty.out, None)):
        for degree, row in enumerate(matrix):
            np.testing.assert_allclose(row, 0.01 * degree**4)
        if constants is not None:
            np.testing.assert_array_equal(constants, matrix[:, 0])
    np.testing.assert_array_equal(penalty.direct_start, penalty.out[:, 0])
    np.testing.assert_array_equal(penalty.direct, penalty.out[:, :1].expand_as(penalty.direct))


def test_a_selection_has_no_empty_periods() -> None:
    dividends = PROBLEMS[:, 4]
    few = SEEN[torch.from_numpy(np.flatnonzero(dividends <= 3))]
    assert few.periods.shape[1:] == (3, 22)
    none = SEEN[torch.from_numpy(np.flatnonzero(dividends == 0))]
    assert none.periods.shape[1] == 0
    late, periods = network_terms(models.random_weights(32, seed=1), 32, none)
    assert late.shape == (len(none), LATE_TERMS)
    assert periods.shape == (len(none), 0, PERIOD_TERMS)


# --- The C++ library ------------------------------------------------------------------------------


def test_what_the_network_sees() -> None:
    inputs = models.pricer().inputs(PROBLEMS, slopes=True)
    assert inputs.option.shape == (90, 4, 4)
    assert inputs.periods.shape == (90, 4, PERIODS, 18)
    for used, periods, problem in zip(inputs.used, inputs.periods, PROBLEMS, strict=True):
        count = int(problem[4])
        assert not used[count:].any()
        assert not periods[:, ~used].any()
        if problem[1] == 0.0:
            # Without a borrow cost, exercise pays in a period if the interest is more than the
            # dividend at its end.
            interest = problem[0] * np.diff(problem[5 : 5 + count], prepend=0.0)
            np.testing.assert_array_equal(used[:count], problem[5 + PERIODS :][:count] < interest)

    # The slopes are derivatives of the numbers for the rate, the volatility, and today's date. The
    # numbers are in single precision, so a shift cannot be small.
    for slope, column in ((1, 0), (2, 2), (3, None)):
        size = first_date(PROBLEMS) if column is None else PROBLEMS[:, column]
        shift = 2e-3 * size
        if column is None:
            up, down = later(PROBLEMS, shift), later(PROBLEMS, -shift)
        else:
            up, down = PROBLEMS.copy(), PROBLEMS.copy()
            up[:, column] += shift
            down[:, column] -= shift
        ends = [models.pricer().inputs(each) for each in (up, down)]
        same = np.all([each.used == inputs.used for each in ends], axis=(0, 2))
        assert same.sum() > 80
        by_shift = (ends[0].option - ends[1].option) / (2.0 * shift[:, None])
        size = size[same, None]
        np.testing.assert_allclose(
            inputs.option[same, slope] * size, by_shift[same] * size, atol=5e-3
        )
        by_shift = (ends[0].periods - ends[1].periods) / (2.0 * shift[:, None, None])
        differences = np.abs(inputs.periods[same, slope] - by_shift[same]) * size[..., None]
        assert np.quantile(differences, 0.99) < 0.02


def test_reactions_match_prices_after_a_change() -> None:
    pricer = models.pricer()
    spots = SPOTS[:, None] * np.array([0.93, 1.0, 1.08])
    terms = terms_of(models.random_weights(48, seed=4), 48)
    values, reactions = pricer.reactions(PROBLEMS, spots, terms, 0.01)
    np.testing.assert_array_equal(values, pricer.prices(PROBLEMS, spots, terms))
    assert reactions.shape == (90, 2, 3, TERMS)

    exercised = values[:, 1] == -1.0
    assert 0 < exercised.sum() < exercised.size / 2
    np.testing.assert_allclose(values[:, 0][exercised], 1.0 - spots[exercised], atol=1e-7)
    assert not reactions.transpose(0, 2, 1, 3)[exercised].any()

    # A change of all terms at once, small enough for a straight line.
    change = 2e-3 * np.random.default_rng(1).standard_normal(terms.shape)
    after = pricer.prices(PROBLEMS, spots, terms + change)
    expected = values + np.einsum("pest,pt->pes", reactions, change)
    held = ~exercised & (after[:, 1] != -1.0)
    moved = np.abs(after - values).transpose(0, 2, 1)[held].max(0)
    differences = np.abs(after - expected).transpose(0, 2, 1)[held]
    # A few prices have a kink nearby, where the pricer changes from one rule to another.
    assert (np.quantile(differences, 0.95, axis=0) < 0.02 * moved).all()


def training_values(terms: np.ndarray, spots: np.ndarray, waits: bool) -> np.ndarray:
    """Price and delta in training, at one spot for each problem."""
    waiting = np.full((90, 1), waits)
    return models.pricer().prices(PROBLEMS, spots[:, None], terms, waiting)[..., 0]


def exercised_in_training(terms: np.ndarray, spots: np.ndarray) -> np.ndarray:
    return np.abs(training_values(terms, spots, False)[:, 0] - (1.0 - spots)) < 1e-12


def todays_boundary(terms: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two spots right below and above today's boundary, and whether exercise pays today at all."""
    low, high = np.full(90, 0.45), np.full(90, 1.1)
    pays = exercised_in_training(terms, low)
    assert 30 < pays.sum() < 90
    for _ in range(40):
        middle = 0.5 * (low + high)
        lower = exercised_in_training(terms, middle)
        low, high = np.where(lower, middle, low), np.where(lower, high, middle)
    return low, high, pays


def test_training_can_wait_where_the_network_exercises() -> None:
    pricer = models.pricer()
    terms = terms_of(models.random_weights(48, seed=4), 48)
    value, exercised = partial(training_values, terms), partial(exercised_in_training, terms)
    low, high, pays = todays_boundary(terms)
    below, above = low * (1.0 - 2e-6), high * (1.0 + 2e-6)

    # There, the delta jumps, but not if the put waits. The price never jumps.
    jump, waited = (value(above, each) - value(below, each) for each in (False, True))
    assert np.median(np.abs(jump[pays, 1])) > 1e-3
    assert np.quantile(np.abs(waited[pays, 1]), 0.9) < 1e-3
    for each in (jump, waited):
        assert np.quantile(np.abs(each[pays, 0]), 0.9) < 1e-5

    # A little further away, rounding errors no longer decide who exercises.
    below, above = low * (1.0 - 1e-4), high * (1.0 + 1e-4)
    assert exercised(below)[pays].all()
    held = ~exercised(above)
    assert held.sum() > 80
    np.testing.assert_array_equal(value(above, True)[held], value(above, False)[held])

    # The price of a put that waits still depends on the terms, unless someone almost certainly
    # exercises it right after the first ex-date.
    waiting = np.stack((np.zeros(90, bool), np.ones(90, bool)), 1)
    spots = np.repeat(below[:, None], 2, axis=1)
    values, reactions = pricer.reactions(PROBLEMS, spots, terms, 0.01, waiting)
    np.testing.assert_array_equal(values, pricer.prices(PROBLEMS, spots, terms, waiting))
    assert not reactions[pays, :, 0].any()
    assert reactions[pays, 0, 1].any(1).mean() > 0.9


def test_reactions_stay_on_one_side_of_todays_boundary() -> None:
    """The delta of a put that waits has a kink there, and may even change its direction."""
    pricer = models.pricer()
    terms = terms_of(models.random_weights(48, seed=4), 48)
    low, high, _ = todays_boundary(terms)
    spots = np.stack((low * (1.0 - 2e-5), high * (1.0 + 2e-5)), 1)
    waiting = np.ones(spots.shape, bool)
    # The terms of the first period move today's boundary.
    first = slice(LATE_TERMS, LATE_TERMS + PERIOD_TERMS)
    coarse, fine = (
        pricer.reactions(PROBLEMS, spots, terms, step, waiting)[1][:, 1, :, first]
        for step in (0.01, 0.001)
    )
    largest = np.abs(fine).max(2, keepdims=True)
    matters = (np.abs(fine) > 0.1 * largest) & (largest > 0.0)
    assert matters.any(2).all(1).sum() > 10
    assert (np.sign(coarse) == np.sign(fine))[matters].mean() > 0.95
    assert np.median(np.abs(coarse[matters] / fine[matters] - 1.0)) < 0.15


def test_training_sees_the_finished_prices() -> None:
    terms = terms_of(models.random_weights(48, seed=4), 48)
    spots = np.tile([0.8, 1.0, 1.5], (90, 1))
    values = models.pricer().prices(PROBLEMS, spots, terms)
    in_training = models.pricer().prices(PROBLEMS, spots, terms, np.zeros(spots.shape, bool))
    np.testing.assert_array_equal(in_training, values)


def test_quotes_and_prices_agree() -> None:
    pricer = models.pricer()
    weights = as_stored(models.random_weights(32, seed=6))
    found = quotes(pricer, 32, weights, PROBLEMS, SPOTS)
    assert found.shape == (90, len(GREEKS))
    prices = pricer.prices(PROBLEMS, SPOTS[:, None], terms_of(weights, 32))
    np.testing.assert_allclose(found[:, :2], prices[..., 0], atol=2e-7)

    # Vega, rho, and theta against shifted inputs: the network is evaluated again for each.
    def price(problems: np.ndarray) -> np.ndarray:
        late, periods = network_terms(weights, 32, as_seen(pricer.inputs(problems)))
        terms = torch.cat((late, periods.flatten(1)), 1).numpy()
        return pricer.prices(problems, SPOTS[:, None], terms)[:, 0, 0]

    def agree(
        greek: str, up: np.ndarray, down: np.ndarray, shift: np.ndarray, limit: float
    ) -> None:
        by_shift = (price(up) - price(down)) / (2.0 * shift)
        differences = np.abs(found[:, GREEKS.index(greek)] - by_shift)
        assert np.median(differences) < limit
        assert np.quantile(differences, 0.9) < 10.0 * limit

    for column, greek, limit in ((2, "vega", 2e-4), (0, "rho", 1e-3)):
        shift = 0.01 * PROBLEMS[:, column]
        up, down = PROBLEMS.copy(), PROBLEMS.copy()
        up[:, column] += shift
        down[:, column] -= shift
        agree(greek, up, down, shift, limit)
    shift = 0.01 * first_date(PROBLEMS)
    agree("theta", later(PROBLEMS, shift), later(PROBLEMS, -shift), shift, 2e-5)


def test_wrong_requests_are_refused() -> None:
    pricer = models.pricer()
    terms = np.zeros((90, TERMS))
    with pytest.raises(ValueError, match="shape"):
        pricer.inputs(PROBLEMS[:, :-1])
    with pytest.raises(ValueError, match="shape"):
        pricer.prices(PROBLEMS[:-1], SPOTS[:, None], terms)
    with pytest.raises(ValueError, match="shape"):
        pricer.prices(PROBLEMS, SPOTS[:, None], terms[:, :-1])
    with pytest.raises(ValueError, match="shape"):
        pricer.quotes(PROBLEMS, SPOTS, terms)
    for column, value, message in (
        (0, -0.01, "problem 7"),
        (4, 15.0, "dividends"),
        (4, 0.5, "dividends"),
    ):
        wrong = PROBLEMS.copy()
        wrong[7, column] = value
        with pytest.raises(ValueError, match=message):
            pricer.prices(wrong, SPOTS[:, None], terms)


def test_problems_come_from_the_columns_of_the_dataset() -> None:
    names = ("rate", "yield", "volatility", "maturity", "dividends")
    kinds = [(name, "<f8") for name in names]
    kinds += [("date", "<f8", (PERIODS,)), ("amount", "<f8", (PERIODS,)), ("stratum", "<f8")]
    rows = np.zeros(90, dtype=kinds)
    for column, name in enumerate(names):
        rows[name] = PROBLEMS[:, column]
    rows["date"], rows["amount"] = np.split(PROBLEMS[:, 5:], 2, axis=1)
    np.testing.assert_array_equal(problems_of(rows), PROBLEMS)


# --- The model file -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "form", "widths", "count"),
    [
        *((f"dividends_{width}", FORM, (width,), 60) for width in WIDTHS),
        ("dividends_plain", plain.FORM, (6, 8), 30),
    ],
)
def test_the_test_models_are_current(
    name: str, form: str, widths: tuple[int, ...], count: int, tmp_path: Path
) -> None:
    """The C++ tests use the committed models. The results depend a little on the processor."""
    models.write_test_model(tmp_path, form, widths, count)
    committed = models.FOLDER / name
    assert (tmp_path / "weights.bin").read_bytes() == (committed / "weights.bin").read_bytes()
    new, old = ((each / "manifest.txt").read_text().splitlines() for each in (tmp_path, committed))
    assert len(new) == len(old) == 17
    assert new[:-2] == old[:-2]  # without the digests of the test vectors and of the manifest
    new, old = (
        list(csv.reader((each / "test_vectors.csv").read_text().splitlines()))
        for each in (tmp_path, committed)
    )
    assert new[0] == old[0]
    for row, expected in zip(new[1:], old[1:], strict=True):
        assert row[:5] + row[11:] == expected[:5] + expected[11:]
        found, results = (np.array(each[5:11], dtype=float) for each in (row, expected))
        tolerances = np.array([5e-7, 1e-5, 3e-3, 1e-4, 4e-5, 1e-4])
        assert (np.abs(found - results) < 3.0 * tolerances).all()


def test_a_model_needs_all_notes_and_a_result_for_each_put(tmp_path: Path) -> None:
    notes = dict.fromkeys(NOTES, "a test")
    weights = models.random_weights(32, seed=1)

    def write(notes: dict[str, str], puts: int = 2) -> None:
        put = {"problems": PROBLEMS[:2], "spots": SPOTS[:2], "results": np.zeros((puts, 6))}
        limits = {"promised": [1.0] * 19, "trained": [1.0] * 19}
        design = {"form": FORM, "widths": (32,), "weights": weights}
        write_model(tmp_path, notes=notes, **design, **put, **limits)

    for wrong in ({"name": "a test"}, notes | {"name": ""}, notes | {"name": "two\nlines"}):
        with pytest.raises(ValueError, match="notes"):
            write(wrong)
    with pytest.raises(ValueError, match="argument"):
        write(notes, puts=3)
    assert not any(tmp_path.iterdir())
    write(notes)
    assert {each.name for each in tmp_path.iterdir()} == {
        *("manifest.txt", "test_vectors.csv", "weights.bin")
    }

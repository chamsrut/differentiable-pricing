"""Small models with random weights, for the tests of the pricer for cash dividends (task 10C).

    python3 python/tests/ml/american_dividend_models.py

writes them to cpp/fast/tests/models. That is needed only when the format of a model changes.
"""

from __future__ import annotations

import math
import random
import sys
from functools import cache
from pathlib import Path

import numpy as np
import torch
from differentiable_pricing.ml import american_dividend_network as network
from differentiable_pricing.ml import american_dividend_plain as plain
from differentiable_pricing.ml.american_dividend_file import NOTES, as_stored, write_model
from differentiable_pricing.ml.american_dividend_network import WIDTHS, layers, weight_count
from differentiable_pricing.ml.american_dividend_pricer import PERIODS, PROBLEM, Pricer
from differentiable_pricing.ml.american_dividend_training import Examples
from torch import Tensor

ROOT = Path(__file__).resolve().parents[3]
FOLDER = ROOT / "cpp/fast/tests/models"
sys.path.insert(0, str(ROOT / "scripts"))

import american_dividend_config  # noqa: E402
from generate_american_dataset import build  # noqa: E402


@cache
def pricer() -> Pricer:
    return Pricer(build("dp_dividend_training"))


def random_problems(count: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Puts with every possible number of dividends, and one spot for each.

    Most dividends are smaller than the interest since the one before, so exercise can pay before
    each of them, except perhaps the first. In every seventh problem they are larger, and then it
    only pays after the last one.
    """
    source = random.Random(seed)
    problems, spots = np.zeros((count, PROBLEM)), np.empty(count)
    for number, row in enumerate(problems):
        dividends = number % (PERIODS + 1)
        rate, volatility = source.uniform(0.01, 0.08), source.uniform(0.1, 0.6)
        borrow_cost = rate * source.uniform(0.0, 0.5) if number % 2 else 0.0
        apart = source.uniform(0.05, 0.25)
        first = source.uniform(0.01, apart)
        dates = [first + apart * k for k in range(dividends)]
        maturity = (dates[-1] if dates else 0.0) + source.uniform(0.02, 0.3)
        size = (1.1, 1.5) if number % 7 == 0 else (0.2, 0.7)
        amounts = [source.uniform(*size) * rate * apart for _ in dates]
        row[:5] = rate, borrow_cost, volatility, maturity, dividends
        row[5 : 5 + dividends] = dates
        row[5 + PERIODS : 5 + PERIODS + dividends] = amounts
        away = source.uniform(-1.5, 1.0) * volatility * math.sqrt(maturity)
        spots[number] = min(max(math.exp(away), 0.5), 2.0)
    return problems, spots


def random_weights(width: int, seed: int) -> Tensor:
    """Weights of a model file that move the boundary by a sensible amount."""
    source = random.Random(seed)
    weights = torch.tensor(
        [source.uniform(-1.7, 1.7) for _ in range(weight_count(width))], dtype=torch.float64
    )
    own = layers(weights, width)
    # The curve before expiry is smooth, so its higher terms are small.
    falling = 0.02 * 0.4 ** torch.arange(len(own.late_out), dtype=torch.float64)
    by_unit = 0.25  # because a hidden unit is at least 1
    own.late_hidden.mul_(0.5)
    own.late_hidden_start.mul_(0.5)
    own.late_out.mul_(by_unit * falling[:, None])
    own.late_out_start.mul_(falling)
    own.hidden.mul_(0.3)
    own.hidden_start.mul_(0.3)
    own.direct.mul_(0.02)
    own.direct_start.mul_(0.02)
    own.out.mul_(0.02 * by_unit)
    return weights


def labelled(count: int, seed: int) -> Examples:
    """Problems whose labels come from a network that a trained one could copy exactly.

    Its weights are made up, so the correction of dividend_waiting.hpp does not fit them. Training
    leaves it out, and these are problems that do not need it.
    """
    problems, spots = random_problems(2 * count, seed)
    places = spots[:, None] * np.array([0.9, 1.0, 1.1, 1.2])
    late, periods = network.network_terms(
        random_weights(32, seed=8), 32, network.as_seen(pricer().inputs(problems))
    )
    terms = torch.cat((late, periods.flatten(1)), 1).numpy()
    values = pricer().prices(problems, places, terms)
    in_training = pricer().prices(problems, places, terms, np.zeros(places.shape, bool))
    same = np.flatnonzero((np.abs(values - in_training) < 1e-9).all((1, 2)))[:count]
    assert len(same) == count
    return Examples(problems[same], places[same], *values[same].transpose(1, 0, 2))


def random_plain_weights(size: plain.Size, seed: int) -> Tensor:
    """The same for the plain network. Early exercise is worth up to 10% of the interest."""
    source = torch.Generator().manual_seed(seed)
    weights = plain.first_weights(size, source)
    *_, out, out_start = size.layers(weights)
    out.copy_(0.02 * torch.rand(*out.shape, generator=source, dtype=torch.float64) - 0.01)
    out_start.fill_(0.05)
    return weights


def write_test_model(folder: Path, form: str, widths: tuple[int, ...], count: int = 60) -> None:
    problems, spots = random_problems(count, seed=2)
    limits = american_dividend_config.load_networks()["ranges"]
    ranges = {
        name: [
            float(number)
            for number in american_dividend_config.flat(
                limits[name], american_dividend_config.RANGE
            )
        ]
        for name in ("promised", "trained")
    }
    if form == plain.FORM:
        size = plain.Size(*widths)
        weights = as_stored(random_plain_weights(size, seed=1))
        results = plain.quotes(pricer(), size, weights, problems, spots)
    else:
        weights = as_stored(random_weights(widths[0], seed=1))
        results = network.quotes(pricer(), widths[0], weights, problems, spots)
    write_model(
        folder,
        form=form,
        widths=widths,
        weights=weights,
        problems=problems,
        spots=spots,
        results=results,
        notes=dict.fromkeys(NOTES, "random weights for tests"),
        **ranges,
    )


if __name__ == "__main__":
    for each in WIDTHS:
        write_test_model(FOLDER / f"dividends_{each}", network.FORM, (each,))
    write_test_model(FOLDER / "dividends_plain", plain.FORM, (6, 8), count=30)

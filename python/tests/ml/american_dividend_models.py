"""Small models for the tests of the pricer for cash dividends (task 10C).

    python3 python/tests/ml/american_dividend_models.py

writes them to cpp/fast/tests/models. That is needed only when the format of a model or the prices
of the C++ pricer change. Most have random weights. One is trained for a few seconds, for tests that
need a boundary that is nearly right. It is not an attempt, and no choice rests on it.
"""

from __future__ import annotations

import math
import random
import subprocess
import sys
from functools import cache, partial
from pathlib import Path

import numpy as np
import torch
from differentiable_pricing.ml import american_dividend_network as network
from differentiable_pricing.ml import american_dividend_plain as plain
from differentiable_pricing.ml.american_dividend_file import NOTES, as_stored, write_model
from differentiable_pricing.ml.american_dividend_network import WIDTHS, layers, weight_count
from differentiable_pricing.ml.american_dividend_pricer import PERIODS, PROBLEM, Pricer
from differentiable_pricing.ml.american_dividend_training import (
    CorrectionShare,
    Examples,
    Trainer,
    examples_of,
)
from torch import Tensor

ROOT = Path(__file__).resolve().parents[3]
FOLDER = ROOT / "cpp/fast/tests/models"
CALL_GRID = 200  # a coarse one for the calls of the tests
sys.path.insert(0, str(ROOT / "scripts"))

import american_dividend_config  # noqa: E402
from generate_american_dataset import Part, build  # noqa: E402
from generate_american_dividend_dataset import columns, fields, part_request  # noqa: E402
from train_american_dividend_network import goal_and_settings  # noqa: E402


@cache
def pricer() -> Pricer:
    return Pricer(build("dp_dividend_training"))


def random_problems(count: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Puts with every possible number of dividends, and one spot for each.

    Most dividends are smaller than the interest since the one before, so exercise can pay before
    each of them, except perhaps the first. In every seventh problem they are larger, and then it
    only pays after the last one. In every tenth problem the spot is so low that exercise often pays
    today.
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
        spots[number] = 0.5 if number % 10 == 9 else min(max(math.exp(away), 0.5), 2.0)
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
    """Problems whose labels come from a network that a trained one could copy exactly."""
    problems, spots = random_problems(count, seed)
    places = spots[:, None] * np.array([0.9, 1.0, 1.1, 1.2])
    late, periods = network.network_terms(
        random_weights(32, seed=8), 32, network.as_seen(pricer().inputs(problems))
    )
    terms = torch.cat((late, periods.flatten(1)), 1).numpy()
    values = pricer().prices(problems, places, terms)
    return Examples(problems, places, *values.transpose(1, 0, 2))


def labelled_by_the_solver(count: int, seed: int) -> Examples:
    """Random problems from the range in which a network is trained, with exact labels."""
    config = american_dividend_config.load_networks()
    dataset, problems = config["dataset_config_settings"], config["problems_settings"]
    asked = part_request(dataset, problems, seed, Part("train", 0, 0, count))
    program = build("dp_generate_dividends")
    found = subprocess.run([program], input=asked, stdout=subprocess.PIPE, check=True).stdout
    return examples_of(np.frombuffer(found, fields(columns("train", dataset["spots"]))))


@cache
def measured_rows(count: int, seed: int) -> np.ndarray:
    """Random problems of the promised range, with all the labels that `validation` has."""
    config = american_dividend_config.load_networks()
    spots = 2
    asked = american_dividend_config.request(
        config["ranges"]["promised"],
        config["problems_settings"]["strata"],
        [
            *(("seed", seed), ("partition", 0), ("first_row", 0), ("rows", count), ("corners", 0)),
            *(("spots", spots), ("everything", 1), ("call_grid", CALL_GRID)),
        ],
    )
    program = build("dp_generate_dividends")
    found = subprocess.run([program], input=asked, stdout=subprocess.PIPE, check=True).stdout
    return np.frombuffer(found, fields(columns("validation", spots)))


def trained_weights(width: int = 32) -> Tensor:
    """Weights of a model file after ten steps of training on a few problems."""
    config = american_dividend_config.load_networks()
    examples = labelled_by_the_solver(1500, seed=7)
    scales = network.scales_of(network.as_seen(pricer().inputs(examples.problems)))
    trainer = Trainer(
        network.first_weights(width, torch.Generator().manual_seed(1)),
        partial(CorrectionShare, pricer(), width, scales),
        *goal_and_settings(config),
        *(examples, examples[:20]),
        penalty=network.smoothness_penalty(width, config["training"]["smoothness"]),
    )
    for _ in range(10):
        trainer.step()
    trainer.close()
    return scales.to_file(trainer.state.weights, width)


def random_plain_weights(size: plain.Size, seed: int) -> Tensor:
    """The same for the plain network. Early exercise is worth up to 10% of the interest."""
    source = torch.Generator().manual_seed(seed)
    weights = plain.first_weights(size, source)
    *_, out, out_start = size.layers(weights)
    out.copy_(0.02 * torch.rand(*out.shape, generator=source, dtype=torch.float64) - 0.01)
    out_start.fill_(0.05)
    return weights


def write_test_model(
    folder: Path,
    form: str,
    widths: tuple[int, ...],
    count: int = 60,
    weights: Tensor | None = None,
    note: str = "random weights for tests",
) -> None:
    """Without ``weights``, they are random."""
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
        weights = as_stored(random_plain_weights(size, seed=1) if weights is None else weights)
        results = plain.quotes(pricer(), size, weights, problems, spots)
    else:
        weights = as_stored(random_weights(widths[0], seed=1) if weights is None else weights)
        results = network.quotes(pricer(), widths[0], weights, problems, spots)
    write_model(
        folder,
        form=form,
        widths=widths,
        weights=weights,
        problems=problems,
        spots=spots,
        results=results,
        notes=dict.fromkeys(NOTES, note),
        **ranges,
    )


if __name__ == "__main__":
    for each in WIDTHS:
        write_test_model(FOLDER / f"dividends_{each}", network.FORM, (each,))
    write_test_model(FOLDER / "dividends_plain", plain.FORM, (6, 8), count=30)
    write_test_model(
        *(FOLDER / "dividends_trained", network.FORM, (32,)),
        weights=trained_weights(),
        note="a few seconds of training for tests",
    )

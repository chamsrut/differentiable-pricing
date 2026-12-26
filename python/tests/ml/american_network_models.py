"""Small models with random weights, for the tests of the network's pricer in Python and C++.

    python3 python/tests/ml/american_network_models.py

writes them to cpp/fast/tests/models. That is needed only when the format of a model changes.
"""

from __future__ import annotations

import itertools
import math
import random
import tomllib
from pathlib import Path

import numpy as np
import torch
from differentiable_pricing.ml.american_network import Network
from differentiable_pricing.ml.american_network_file import NOTES, write_model

ROOT = Path(__file__).resolve().parents[3]
FOLDER = ROOT / "cpp/fast/tests/models"
DATASET = tomllib.loads((ROOT / "configs/american_dataset_v2.toml").read_text())
LARGEST_DEVIATION = DATASET["sampling"]["largest_deviation"]
COLUMNS = ("type", "spot", "strike", "maturity", "rate", "dividend_yield", "volatility")
# Widths that do not fill whole vectors, and two that differ.
WIDTHS = {
    "corrects_first_guess": (4, 13, 20, 7),
    "whole_boundary": (4, 16, 9, 7),
    "premium": (4, 11, 18, 14, 1),
}
INPUT_RANGES = {
    "corrects_first_guess": ((-4.7, -6.1, -4.7, -4.0), (1.2, 4.2, 1.2, 0.5)),
    "whole_boundary": ((-4.7, -6.1, -4.7, -4.0), (1.2, 4.2, 1.2, 0.5)),
    "premium": ((-5.1, -4.7, -4.0, -4.0), (5.1, 1.2, 4.0, 0.5)),
}


def random_contracts(per_stratum: int, seed: int) -> np.ndarray:
    """Contracts from every stratum of the training data."""
    source = random.Random(seed)
    rows = []
    for number, stratum in enumerate(DATASET["strata"] * per_stratum):
        spot, maturity, rate, dividend_yield, volatility = (
            source.uniform(*stratum[name])
            for name in ("spot", "maturity", "rate", "dividend_yield", "volatility")
        )
        reach = LARGEST_DEVIATION * volatility * math.sqrt(maturity)
        low, high = stratum["log_moneyness"]
        log_moneyness = source.uniform(max(low, -reach), min(high, reach))
        call = {"put": False, "call": True, "both": number % 2 == 1}[stratum["type"]]
        strike = spot * math.exp(-log_moneyness)
        rows.append((float(call), spot, strike, maturity, rate, dividend_yield, volatility))
    return np.array(rows, dtype=[(name, "<f8") for name in COLUMNS])


def random_network(form: str, seed: int, widths: tuple[int, ...] | None = None) -> Network:
    """Weights that give boundaries of a sensible size, but no useful prices."""
    source = random.Random(seed)
    widths = WIDTHS[form] if widths is None else widths
    last = 0.02 if form == "corrects_first_guess" else 0.2
    parameters: list[float] = []
    for layer, (inputs, outputs) in enumerate(itertools.pairwise(widths)):
        size = last if layer == len(widths) - 2 else 1.0
        parameters += [source.gauss(0.0, size / math.sqrt(inputs)) for _ in range(inputs * outputs)]
        parameters += [source.gauss(0.0, size / 2.0) for _ in range(outputs)]
    low, high = (torch.tensor(ends, dtype=torch.float64) for ends in INPUT_RANGES[form])
    return Network(form, widths, low, high, torch.tensor(parameters, dtype=torch.float64))


def write_test_model(form: str, folder: Path) -> None:
    write_model(
        folder,
        random_network(form, seed=1),
        strata=DATASET["strata"],
        largest_deviation=LARGEST_DEVIATION,
        test_contracts=random_contracts(4, seed=2),
        notes=dict.fromkeys(NOTES, "random weights for tests"),
    )


if __name__ == "__main__":
    for each in WIDTHS:
        write_test_model(each, FOLDER / each)

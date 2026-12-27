"""Small models with random weights, for the tests of the network's pricer in Python and C++.

    python3 python/tests/ml/american_network_models.py

writes them to cpp/fast/tests/models, and some gaps of the shared curve to a file beside that
folder. That is needed only when the format of a model or the curve changes.
"""

from __future__ import annotations

import itertools
import math
import random
import tomllib
from pathlib import Path

import numpy as np
import torch
from differentiable_pricing.ml.american_network import Network, Scaled, shared_curve
from differentiable_pricing.ml.american_network_file import NOTES, write_model

ROOT = Path(__file__).resolve().parents[3]
FOLDER = ROOT / "cpp/fast/tests/models"
DATASET = tomllib.loads((ROOT / "configs/american_dataset_v2.toml").read_text())
LARGEST_DEVIATION = DATASET["sampling"]["largest_deviation"]
CURVE = FOLDER.parent / "shared_curve.csv"
COLUMNS = ("type", "spot", "strike", "maturity", "rate", "dividend_yield", "volatility")
# Widths that do not fill whole vectors, and two that differ.
WIDTHS = {
    "corrects_first_guess": (4, 13, 20, 7),
    "whole_boundary": (4, 16, 9, 7),
    "corrects_shared_curve": (4, 12, 17, 7),
    "premium": (4, 11, 18, 14, 1),
}
INPUT_RANGES = {
    "corrects_first_guess": ((-4.7, -6.1, -4.7, -4.0), (1.2, 4.2, 1.2, 0.5)),
    "whole_boundary": ((-4.7, -6.1, -4.7, -4.0), (1.2, 4.2, 1.2, 0.5)),
    "corrects_shared_curve": ((-4.7, -6.1, -4.7, -4.0), (1.2, 4.2, 1.2, 0.5)),
    "premium": ((-5.1, -4.7, -4.0, -4.0), (5.1, 1.2, 4.0, 0.5)),
}
# Puts with a maturity of one that together need every part of the shared curve: rate, yield, and
# volatility. The last two reach the limit of the step.
CURVE_PUTS = (
    *((0.05, 0.02, 0.2), (0.03, 0.05, 0.3), (0.2, 0.2, 0.4), (0.15, 0.03, 1.39), (0.1, 0.15, 1.39)),
    *((0.24, 0.0, 0.0866), (1e-5, 0.0, 0.3), (0.02, -0.01, 0.1), (0.0, -0.03, 0.4)),
    *((0.24, 0.23, 0.0866), (0.2, 0.21, 0.0866), (0.02, 0.0205, 0.05), (0.02, 0.022, 0.05)),
    *((0.02, 0.0235, 0.05), (0.1, 0.12, 0.2), (0.01, 0.2, 0.0866), (0.001, 0.15, 0.4)),
    *((1e-7, 1e-7, 0.1), (3e-9, 0.08, 1.0), (1e-4, 5e-5, 0.0026), (3e-5, 3.1e-5, 0.0026)),
    *((1e-13, 1.6e-12, 0.05), (2e-13, 1.5e-12, 0.05), (1e-13, 1e-11, 1.39)),
)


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
    last = 0.02 if form.startswith("corrects") else 0.2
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


def write_curve(path: Path) -> None:
    puts = torch.tensor(CURVE_PUTS, dtype=torch.float64)
    rows = torch.hstack([puts, shared_curve(Scaled(*puts.T))]).numpy()
    names = ["rate", "dividend_yield", "volatility", *(f"gap_{moment}" for moment in range(1, 17))]
    np.savetxt(path, rows, "%.10g", ",", header=",".join(names), comments="")


if __name__ == "__main__":
    for each in WIDTHS:
        write_test_model(each, FOLDER / each)
    write_curve(CURVE)

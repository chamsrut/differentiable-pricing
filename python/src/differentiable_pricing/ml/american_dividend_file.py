"""The folder that holds a trained network for the C++ pricer for cash dividends (task 10C).

``cpp/fast/src/dividend_model.hpp`` describes the three files and refuses any that was changed. The
test vectors hold what Python gets for some puts. Python evaluates the network by itself, in double
precision, and has its own derivatives. Only the formula is the one of C++.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final

import numpy as np
import torch
from torch import Tensor

from .american_dividend_pricer import GREEKS, PERIODS, PROBLEM

FORMAT: Final = "american-dividend-network/1"
# Settings that only people read.
NOTES: Final = ("name", "dataset", "attempt", "selected_step", "source", "commit", "limits")
FIRST_COLUMNS: Final = ("spot", "rate", "yield", "volatility", "maturity", *GREEKS)
# The hidden units of each form.
ACTIVATIONS: Final = {
    "corrects_start_curve": "sqrt(1+x^2)",
    "value_of_early_exercise": "x/sqrt(1+x^2)",
}


def as_stored(weights: Tensor) -> Tensor:
    """The weights in single precision, as the file holds them."""
    return weights.to(torch.float32).to(torch.float64)


def _digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _text(values: Sequence[float] | np.ndarray, separator: str = " ") -> str:
    return separator.join(repr(float(value)) for value in values)


def read_test_vectors(folder: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The puts of a model file, one spot for each, and what Python got for them."""
    lines = (folder / "test_vectors.csv").read_text().splitlines()[1:]
    rows = [np.array(line.split(","), dtype=float) for line in lines]
    problems = np.zeros((len(rows), PROBLEM))
    for problem, row in zip(problems, rows, strict=True):
        dividends = row[len(FIRST_COLUMNS) :].reshape(-1, 2)
        problem[:4], problem[4] = row[1:5], len(dividends)
        problem[5:].reshape(2, PERIODS)[:, : len(dividends)] = dividends.T
    first = np.stack([row[: len(FIRST_COLUMNS)] for row in rows])
    return problems, first[:, 0], first[:, 5:]


def read_form(folder: Path) -> str:
    """Whether the network corrects the start curve, or is the control. C++ checks the rest."""
    settings = dict(line.split(" ", 1) for line in (folder / "manifest.txt").open())
    return settings["form"].strip()


def write_model(
    folder: Path,
    *,
    form: str,
    widths: Sequence[int],
    weights: Tensor,
    problems: np.ndarray,
    spots: np.ndarray,
    results: np.ndarray,
    promised: Sequence[float],
    trained: Sequence[float],
    notes: Mapping[str, str],
) -> None:
    """Writes a network.

    ``results`` are the price and all Greeks that Python gets for some puts, with the weights in
    single precision. These puts become the test vectors. ``promised`` and ``trained`` are the
    ranges of the options for which the network is made, and in which it was trained.
    """
    if set(notes) != set(NOTES) or any("\n" in note or not note for note in notes.values()):
        raise ValueError("the notes must fit the manifest, and each must be one line of text")
    stored = as_stored(weights)

    lines = [",".join((*FIRST_COLUMNS, "date and amount of each dividend"))]
    for problem, spot, found in zip(problems, spots, results, strict=True):
        rate, borrow_cost, volatility, maturity, count = problem[:5]
        dates_and_amounts = problem[5:PROBLEM].reshape(2, PERIODS)[:, : int(count)].T.flatten()
        numbers = (spot, rate, borrow_cost, volatility, maturity, *found, *dates_and_amounts)
        lines.append(_text(numbers, ","))
    test_vectors = ("\n".join(lines) + "\n").encode()
    content = stored.numpy().astype("<f4").tobytes()

    settings = (
        ("format", FORMAT),
        *((name, notes[name]) for name in NOTES),
        ("form", form),
        ("widths", " ".join(map(str, widths))),
        ("activation", ACTIVATIONS[form]),
        ("promised", _text(promised)),
        ("trained", _text(trained)),
        ("number_format", "float32"),
        ("weights_sha256", _digest(content)),
        ("test_vectors_sha256", _digest(test_vectors)),
    )
    manifest = "".join(f"{name} {value}\n" for name, value in settings)
    manifest += f"sha256 {_digest(manifest.encode())}\n"

    folder.mkdir(parents=True, exist_ok=True)
    for name, data in (
        ("weights.bin", content),
        ("test_vectors.csv", test_vectors),
        ("manifest.txt", manifest.encode()),
    ):
        with (folder / name).open("wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())  # a record that follows must not outlive the model

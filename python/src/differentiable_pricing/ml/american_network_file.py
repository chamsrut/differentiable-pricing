"""The folder that holds a trained network for the C++ pricer (task 10B).

``cpp/fast/include/dp/fast/network.hpp`` describes the three files. The manifest is plain text, so
that C++ can read it without a library: one setting per line, and a digest of all lines above it at
the end.
"""

from __future__ import annotations

import csv
import hashlib
import io
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np
import torch

from .american_network import FORMS, Network, network_greeks, weight_count

FORMAT: Final = "american-network/1"
BOUNDARY_INPUTS: Final = "ln(0.01+a+m) asinh((b-a)/((a+m+0.001)*v)) ln(0.01+a) ln(0.02+v)"
INPUTS: Final = {
    "corrects_first_guess": BOUNDARY_INPUTS,
    "whole_boundary": BOUNDARY_INPUTS,
    "corrects_shared_curve": BOUNDARY_INPUTS,
    "premium": "ln(S/K)/v ln(0.01+a) asinh(10*(a-b)) ln(0.02+v)",
}
# Settings that only people read.
NOTES: Final = ("name", "dataset", "attempt", "selected_step", "source", "commit", "limits")
STRATUM_RANGES: Final = ("log_moneyness", "maturity", "rate", "dividend_yield", "volatility")
CONTRACT_COLUMNS: Final = ("spot", "strike", "maturity", "rate", "dividend_yield", "volatility")


def _digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def as_stored(network: Network) -> Network:
    """The network with its weights rounded to single precision, as the file holds them."""
    rounded = network.parameters.detach().to(torch.float32).to(torch.float64)
    return Network(network.form, network.widths, network.input_low, network.input_high, rounded)


def write_model(
    folder: Path,
    network: Network,
    *,
    strata: Sequence[Mapping[str, Any]],
    largest_deviation: float,
    test_contracts: np.ndarray,
    notes: Mapping[str, str],
) -> None:
    """Writes the network and what this Python code gets for the test contracts."""
    if network.form not in FORMS or set(notes) != set(NOTES):
        raise ValueError("unknown form, or notes that do not fit the manifest")
    if any("\n" in note or not note for note in notes.values()):
        raise ValueError("a note must be one line of text")
    if len(network.parameters) != weight_count(network.widths):
        raise ValueError("the number of weights does not fit the layers")
    stored = as_stored(network)
    weights = stored.parameters.numpy().astype("<f4").tobytes()

    table = io.StringIO()
    writer = csv.writer(table, lineterminator="\n")
    writer.writerow(("type", *CONTRACT_COLUMNS, "price", "delta", "vega"))
    results = network_greeks(stored, test_contracts)
    for contract, result in zip(test_contracts, results, strict=True):
        numbers = [*(contract[name] for name in CONTRACT_COLUMNS), *result]
        writer.writerow(
            ("call" if contract["type"] == 1.0 else "put", *(repr(float(x)) for x in numbers))
        )
    test_vectors = table.getvalue().encode()

    def text(values: torch.Tensor) -> str:
        return " ".join(repr(float(value)) for value in values)

    lines = [
        ("format", FORMAT),
        *((name, notes[name]) for name in NOTES),
        ("form", network.form),
        ("inputs", INPUTS[network.form]),
        ("input_low", text(network.input_low)),
        ("input_high", text(network.input_high)),
        ("widths", " ".join(str(width) for width in network.widths)),
        ("activation", "x/sqrt(1+x^2)"),
        ("number_format", "float32"),
        ("weights_sha256", _digest(weights)),
        ("test_vectors_sha256", _digest(test_vectors)),
        ("largest_deviation", repr(float(largest_deviation))),
    ]
    for stratum in strata:
        ends = (repr(float(end)) for name in STRATUM_RANGES for end in stratum[name])
        lines.append(("stratum", " ".join((stratum["type"], *ends))))
    manifest = "".join(f"{name} {value}\n" for name, value in lines)
    manifest += f"sha256 {_digest(manifest.encode())}\n"

    folder.mkdir(parents=True, exist_ok=True)
    for name, content in (
        ("weights.bin", weights),
        ("test_vectors.csv", test_vectors),
        ("manifest.txt", manifest.encode()),
    ):
        with (folder / name).open("wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())  # a record that follows must not outlive the model


def read_manifest(folder: Path) -> dict[str, str]:
    """The settings of a manifest, after its digest was checked. Leaves out the strata."""
    text = (folder / "manifest.txt").read_text()
    body, _, last = text.rstrip("\n").rpartition("\n")
    if last != f"sha256 {_digest((body + chr(10)).encode())}":
        raise ValueError(f"{folder / 'manifest.txt'} was changed")
    settings = dict(line.split(" ", 1) for line in body.split("\n"))
    settings.pop("stratum", None)
    if settings["format"] != FORMAT:
        raise ValueError(f"{folder} holds another format")
    return settings


def read_network(folder: Path) -> Network:
    settings = read_manifest(folder)
    content = (folder / "weights.bin").read_bytes()
    if _digest(content) != settings["weights_sha256"]:
        raise ValueError(f"{folder / 'weights.bin'} was changed")

    def numbers(name: str) -> torch.Tensor:
        return torch.tensor([float(x) for x in settings[name].split()], dtype=torch.float64)

    return Network(
        settings["form"],
        tuple(int(width) for width in settings["widths"].split()),
        numbers("input_low"),
        numbers("input_high"),
        torch.tensor(np.frombuffer(content, "<f4").astype(np.float64)),
    )

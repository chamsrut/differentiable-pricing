"""The configuration of task 10C, in the form that its C++ programs read."""

import tomllib
from collections.abc import Iterable
from pathlib import Path

from generate_american_dataset import ROOT

CONFIG = ROOT / "configs/american_dividend_v1.toml"

# In the order of the C++ structs in cpp/fast/apps/dividend_sampling.hpp.
RANGE = (
    *("volatility", "maturity", "deviation", "rate", "borrow_cost", "dividends", "dividend"),
    *("all_dividends", "zero_spot", "small", "large", "spot"),
)
STRATUM = (
    *("weight", "rate", "no_borrow_cost", "borrow_cost", "volatility", "maturity", "paid"),
    *("dates_vary", "amounts_vary", "size", "dividend", "intervals"),
)
SIZES = {"interest": 1, "yield": 0}


def load(path: Path = CONFIG) -> dict:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def values(name: str, value: object) -> list[object]:
    if name == "size":
        return [SIZES[str(value)]]
    if name == "intervals":
        return [len(value), *value]  # type: ignore[arg-type, misc]
    return list(value) if isinstance(value, list) else [value]


def flat(table: dict, names: tuple[str, ...]) -> list[object]:
    """The numbers of a table, in the order that C++ expects."""
    if unknown := set(table) - {*names, "name"}:
        raise ValueError(f"unknown settings: {', '.join(sorted(unknown))}")
    return [number for name in names for number in values(name, table[name])]


def request(config: dict, limits: str, settings: Iterable[tuple[object, ...]]) -> bytes:
    """The settings of a C++ program, followed by a range and the strata."""
    lines = [
        *settings,
        ("range", *flat(config["range"][limits], RANGE)),
        *(("stratum", *flat(stratum, STRATUM)) for stratum in config["strata"]),
    ]
    return "\n".join(" ".join(map(str, line)) for line in lines).encode()

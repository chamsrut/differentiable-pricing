"""The configurations of task 10C, in the form that its C++ programs read."""

import tomllib
from collections.abc import Iterable
from pathlib import Path

from generate_american_dataset import ROOT, digest

CONFIG = ROOT / "configs/american_dividend_v1.toml"
NETWORKS = ROOT / "configs/american_dividend_network_v1.toml"
EVALUATION = ROOT / "configs/american_dividend_evaluation_v1.toml"

# In the order of the C++ structs in cpp/fast/apps/dividend_sampling.hpp.
RANGE = (
    *("volatility", "maturity", "deviation", "rate", "borrow_cost", "dividends", "dividend"),
    *("all_dividends", "zero_spot", "small", "large", "spot", "less_borrow_cost"),
)
# Gates 1 and 2 passed before this setting existed.
DEFAULTS = {"less_borrow_cost": False}
STRATUM = (
    *("weight", "rate", "no_borrow_cost", "borrow_cost", "volatility", "maturity", "paid"),
    *("dates_vary", "amounts_vary", "size", "dividend", "intervals"),
)
SIZES = {"interest": 1, "yield": 0}


def load(path: Path = CONFIG) -> dict:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def ranges(problems: dict, dataset: dict) -> dict:
    """The promised and the trained range, with what the dataset changes in both."""
    return {name: {**limits, **dataset["range"]} for name, limits in problems["range"].items()}


def load_networks(path: Path = NETWORKS) -> dict:
    """The settings for the networks, with their digest, and with those of their dataset."""
    config = load(path)
    config["sha256"] = digest(path.read_bytes())
    for name in ("problems", "dataset_config"):
        config[f"{name}_settings"] = load(ROOT / config[name])
        config[f"{name}_sha256"] = digest((ROOT / config[name]).read_bytes())
    config["ranges"] = ranges(config["problems_settings"], config["dataset_config_settings"])
    return config


def load_evaluation(path: Path = EVALUATION) -> dict:
    """How the networks are judged, with the digest of these settings."""
    return {**load(path), "sha256": digest(path.read_bytes())}


def values(name: str, value: object) -> list[object]:
    if name == "size":
        return [SIZES[str(value)]]
    if name == "intervals":
        return [len(value), *value]  # type: ignore[arg-type, misc]
    if isinstance(value, bool):
        return [int(value)]
    return list(value) if isinstance(value, list) else [value]


def flat(table: dict, names: tuple[str, ...]) -> list[object]:
    """The numbers of a table, in the order that C++ expects."""
    if unknown := set(table) - {*names, "name"}:
        raise ValueError(f"unknown settings: {', '.join(sorted(unknown))}")
    settings = {**DEFAULTS, **table}
    return [number for name in names for number in values(name, settings[name])]


def request(limits: dict, strata: list[dict], settings: Iterable[tuple[object, ...]]) -> bytes:
    """The settings of a C++ program, followed by a range and the strata."""
    lines = [
        *settings,
        ("range", *flat(limits, RANGE)),
        *(("stratum", *flat(stratum, STRATUM)) for stratum in strata),
    ]
    return "\n".join(" ".join(map(str, line)) for line in lines).encode()

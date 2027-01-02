"""How fast the errors grow outside the range that a network was trained on (task 10C).

The network prices these puts alone. In the finished pricer, the classical method takes over there.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, Final

import numpy as np
from american_dividend_config import RANGE, flat, request
from differentiable_pricing.ml.american_dividend_greeks import is_held
from differentiable_pricing.ml.american_dividend_pricer import problems_of
from generate_american_dividend_dataset import columns, fields
from measure_american_network import describe

# The limit in the trained range, and whether it is an upper one. The spot has no edge, because the
# network does not see it. The number of dividends has none either, because a network has room for
# only 14 of them.
EDGES: Final = {
    "lowest volatility": ("volatility", False),
    "highest volatility": ("volatility", True),
    "highest volatility for the time to expiry": ("deviation", True),
    "shortest time to expiry": ("maturity", False),
    "longest time to expiry": ("maturity", True),
    "lowest rate": ("rate", False),
    "highest rate": ("rate", True),
    "highest borrow cost": ("borrow_cost", True),
    "smallest dividend": ("dividend", False),
    "largest dividend": ("dividend", True),
    "dividends relative to the interest": ("small", True),
    "all dividends relative to the spot": ("all_dividends", True),
}
# The generator draws these directly, so they can come from a strip.
DRAWN: Final = ("volatility", "maturity", "rate", "borrow_cost")


def strip(settings: Mapping[str, Any], distance: float) -> tuple[float, float]:
    """Where problems at this distance begin and end, as factors of the limit."""
    if distance == 0.0:
        return 1.0 / (1.0 + settings["width"]), 1.0
    return 1.0 + distance, (1.0 + distance) * (1.0 + settings["width"])


def moved(limits: Mapping[str, Any], name: str, upper: bool, factor: float) -> dict[str, Any]:
    """A range with one limit further out."""
    value = limits[name]
    if isinstance(value, list):
        value = [value[0], value[1] * factor] if upper else [value[0] / factor, value[1]]
    else:
        value = value * factor
    return {**limits, name: value}


def asked(
    limits: Mapping[str, Any], settings: Mapping[str, Any], edge: str, distance: float
) -> bytes:
    """The request for problems at a distance from one edge. Everything else stays in the range."""
    name, upper = EDGES[edge]
    near, far = strip(settings, distance)
    stratum = dict(settings["stratum"])
    place = list(EDGES).index(edge) * len(settings["distances"])
    lines: list[tuple[object, ...]] = [
        *(("seed", settings["seed"]), ("partition", 0), ("corners", 0), ("everything", 0)),
        *(("rows", settings["problems"]), ("spots", settings["spots"]), ("call_grid", 50)),
        # The same seed gives other problems for other row numbers.
        ("first_row", (place + settings["distances"].index(distance)) * settings["problems"]),
    ]
    if name in DRAWN:
        limit = limits[name][upper]
        stratum[name] = [limit * near, limit * far] if upper else [limit / far, limit / near]
        if name == "borrow_cost":
            stratum["no_borrow_cost"] = 0.0
    else:
        if name == "all_dividends":
            # The spots end so low that only problems with enough dividends lie in the strip.
            limits = {**limits, "spot": [limits["spot"][0], settings["highest_spot_for_dividends"]]}
            stratum["dividend"] = settings["size_for_dividends"]
        lines.append(("outside", *flat(moved(limits, name, upper, near), RANGE)))
    return request(moved(limits, name, upper, far), [stratum], lines)


def measure(
    limits: Mapping[str, Any],
    settings: Mapping[str, Any],
    generate: Callable[[bytes], bytes],
    price: Callable[[np.ndarray, np.ndarray], np.ndarray],
) -> dict[str, list[dict[str, Any]]]:
    """The errors of the price at each distance from each edge, relative to the spot.

    ``limits`` are those of the trained range. ``generate`` gives the problems for a request, or
    nothing if none is so far beyond one edge and inside all others. ``price`` prices puts with the
    network.
    """
    table = fields(columns("train", settings["spots"]))
    report: dict[str, list[dict[str, Any]]] = {}
    for edge in EDGES:
        report[edge] = []
        for distance in settings["distances"]:
            rows = np.frombuffer(generate(asked(limits, settings, edge, distance)), table)
            problems = np.repeat(problems_of(rows), settings["spots"], axis=0)
            spots, labels = rows["spot"].ravel(), rows["price"].ravel()
            found = np.full(len(spots), np.nan)
            covered = problems[:, 1] < problems[:, 0]  # no formula for a higher borrow cost
            if covered.any():
                found[covered] = price(problems[covered], spots[covered])
            errors = (found - labels) / spots
            good = np.isfinite(errors)
            result = {
                "distance": distance,
                "puts": len(errors),
                "without_a_price": int((~good).sum()),
            }
            if len(rows) > 0:
                # These say how hard the puts are, compared with those at other distances.
                result |= {
                    "exercised": 1.0 - float(is_held(labels, spots).mean()),
                    "dividends": float(rows["dividends"].mean()),
                    # How many problems had to be drawn again, because one was not far enough out.
                    "replaced": float(rows["replaced"].mean()),
                }
            report[edge].append(result | ({"price": describe(errors[good])} if good.any() else {}))
    return report

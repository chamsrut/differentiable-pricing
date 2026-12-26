"""The shape of option prices along lines of contracts (gate 5 of task 10B).

The contracts of a line differ only in their spot, or only in their volatility. Every point is
compared with its whole line, not only with its neighbours, so that a slow drift cannot hide. All
arrays have one row per line, with its points in increasing order.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

# --- Lines ----------------------------------------------------------------------------------------


def spot_lines(
    contracts: np.ndarray, boundaries: np.ndarray, farthest: np.ndarray, settings: Mapping[str, Any]
) -> np.ndarray:
    """One line through each contract, across the spots of the dataset.

    ``farthest`` is the largest log-moneyness. ``boundaries`` holds the spot over the strike of each
    unit put at which it is exercised. More points lie close to that. If it is NaN, they lie close
    to the strike.
    """
    reach = settings["near_boundary_deviations"] * _deviation(contracts)
    call = contracts["type"] == 1.0
    middle = np.nan_to_num(np.log(boundaries) * np.where(call, -1.0, 1.0), nan=0.0)
    low = np.maximum(middle - reach, -farthest)[:, None]
    high = np.minimum(middle + reach, farthest)[:, None]
    even = farthest[:, None] * np.linspace(-1.0, 1.0, settings["spot_points"])
    inside = np.linspace(0.0, 1.0, settings["points_near_boundary"] + 2)[1:-1]
    log_moneyness = np.sort(np.concatenate((even, low + (high - low) * inside), axis=1), axis=1)
    lines = np.repeat(contracts[:, None], log_moneyness.shape[1], axis=1)
    lines["spot"] = contracts["strike"][:, None] * np.exp(log_moneyness)
    return lines


def volatility_lines(contracts: np.ndarray, settings: Mapping[str, Any]) -> np.ndarray:
    lines = np.repeat(contracts[:, None], settings["volatility_points"], axis=1)
    lines["volatility"] = np.geomspace(*settings["volatility"], settings["volatility_points"])
    return lines


def _deviation(contracts: np.ndarray) -> np.ndarray:
    return contracts["volatility"] * np.sqrt(contracts["maturity"])


# --- Rules ----------------------------------------------------------------------------------------


def falls(values: np.ndarray) -> np.ndarray:
    """How far each value lies above the lowest one that follows it on its line."""
    return values - np.minimum.accumulate(values[:, ::-1], axis=1)[:, ::-1]


def above_chords(places: np.ndarray, values: np.ndarray) -> np.ndarray:
    """How far each value lies above a straight line between two others, at most.

    That is its distance from the lower half of the convex hull of its line.
    """
    lines, points = values.shape
    each = np.arange(lines)
    # The corners of the hull of the points so far, and how many there are.
    corners = np.zeros((lines, points), dtype=np.int64)
    count = np.ones(lines, dtype=np.int64)
    for point in range(1, points):
        open_lines = np.flatnonzero(count > 1)
        while len(open_lines) > 0:
            last = corners[open_lines, count[open_lines] - 1]
            before = corners[open_lines, count[open_lines] - 2]
            width = places[open_lines, last] - places[open_lines, before]
            height = values[open_lines, last] - values[open_lines, before]
            # The last corner goes if it is not below the line from the one before to this point.
            goes = (values[open_lines, point] - values[open_lines, before]) * width <= height * (
                places[open_lines, point] - places[open_lines, before]
            )
            open_lines = open_lines[goes]
            count[open_lines] -= 1
            open_lines = open_lines[count[open_lines] > 1]
        corners[each, count] = point
        count += 1
    result = np.empty_like(values)
    for line in each:
        hull = corners[line, : count[line]]
        lowest = np.interp(places[line], places[line, hull], values[line, hull])
        result[line] = values[line] - lowest
    return result


def rules(lines: np.ndarray, prices: np.ndarray, floors: np.ndarray, moving: str) -> dict:
    """How far each price breaks each rule, as a fraction of spot. Zero or less is fine.

    ``floors`` is the largest of the European price and the value of exercising.
    """
    call = lines["type"] == 1.0
    # Errors are measured in units of spot * exp(-yield * maturity). This is never larger.
    unit = lines["spot"] * np.minimum(1.0, np.exp(-lines["dividend_yield"] * lines["maturity"]))
    most = np.where(
        call,
        lines["spot"],
        lines["strike"] * np.maximum(1.0, np.exp(-lines["rate"] * lines["maturity"])),
    )
    broken = {"above its upper bound": prices - most, "below its floor": floors - prices}
    if moving == "spot":
        broken["moves the wrong way with the spot"] = falls(np.where(call, prices, -prices))
        broken["above a straight line"] = above_chords(lines["spot"], prices)
    else:
        broken["falls with volatility"] = falls(prices)
    return {name: amount / unit for name, amount in broken.items()}


def flat_steps(prices: np.ndarray, vegas: np.ndarray, smallest: float) -> tuple[int, int]:
    """Steps along lines at which the price must rise, and how many of them it does not.

    It must rise if ``vegas``, as a fraction of spot, is above ``smallest`` at both ends.
    """
    visible = vegas > smallest
    must_rise = visible[:, 1:] & visible[:, :-1]
    return int(must_rise.sum()), int((must_rise & ~(np.diff(prices, axis=1) > 0.0)).sum())


def slopes(lines: np.ndarray, deltas: np.ndarray, expected: np.ndarray) -> dict[str, np.ndarray]:
    """The same for the deltas along lines in the spot. ``expected`` holds the exact ones."""
    call = lines["type"] == 1.0
    lowest, highest = np.where(call, 0.0, -1.0), np.where(call, 1.0, 0.0)
    jumps = np.zeros_like(deltas)
    jumps[:, 1:] = np.abs(np.diff(deltas, axis=1) - np.diff(expected, axis=1))
    return {
        "outside its bounds": np.maximum(lowest - deltas, deltas - highest),
        "falls with the spot": falls(deltas),
        "unexpected change between neighbours": jumps,
    }


# --- Where a price becomes the value of exercising ------------------------------------------------


def exercise_values(lines: np.ndarray) -> np.ndarray:
    return np.where(lines["type"] == 1.0, 1.0, -1.0) * (lines["spot"] - lines["strike"])


def exercised(lines: np.ndarray, results: np.ndarray) -> np.ndarray:
    """Where a pricer says to exercise now. It then returns the exercise value and no vega."""
    value = exercise_values(lines)
    same = results[..., 0] <= value + 1e-13 * lines["spot"]
    return (value > 0.0) & same & (results[..., 2] == 0.0)


def switches(lines: np.ndarray, results: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The lines on which the pricer both holds and exercises.

    Returns their numbers, and the points on both sides of the switch: held, and exercised. Calls
    are exercised at high spots and puts at low ones.
    """
    now = exercised(lines, results)
    call = lines["type"][:, 0] == 1.0
    points = now.shape[1]
    first = np.where(call, np.argmax(now, axis=1), points - 1 - np.argmax(now[:, ::-1], axis=1))
    held = first + np.where(call, -1, 1)
    chosen = np.flatnonzero(now.any(axis=1) & (held >= 0) & (held < points))
    return chosen, held[chosen], first[chosen]

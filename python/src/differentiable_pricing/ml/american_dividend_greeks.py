"""Greeks from shifted inputs, as a check of the exact ones for cash dividends (task 10C).

A slope comes from 32 prices in a window around the put, through which a polynomial of fifth degree
is fitted. That averages out rounding errors, which matter because the prices are rounded to seven
or eight digits. What the fit leaves over tells how sure the slope is. A kink nearby spoils the fit
in a wide window, so there are three windows, and the one with the surest slope counts.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Final

import numpy as np

from .american_dividend_pricer import PERIODS

GREEKS: Final = ("delta", "gamma", "vega", "theta", "rho")
WINDOWS: Final = 0.25 ** np.arange(3)
STEPS: Final = np.arange(1, 17) / 16.0
# The even powers cancel in the difference between a step up and a step down.
POWERS: Final = STEPS[:, None] ** (1, 3, 5)
FIT: Final = np.linalg.pinv(POWERS)

# Puts and one spot for each of them, to the price and the five Greeks, per unit and per year.
Quotes = Callable[[np.ndarray, np.ndarray], np.ndarray]


def as_judged(quotes: np.ndarray, spots: np.ndarray) -> np.ndarray:
    """In units of the spot, gamma for a move of 1%, theta for a day, rho for a percentage point."""
    one = np.ones_like(spots)
    units = (1.0 / spots, one, 0.01 * spots, 1.0 / spots, one / (365.0 * spots), 0.01 / spots)
    return quotes * np.stack(units, 1)


def slopes(values: np.ndarray, widths: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The slope of a function for each put, and its standard error.

    ``values`` has the shape (puts, 2, windows, steps): below and above, for every window and step.
    ``widths`` says how far the largest window reaches.
    """
    changes = 0.5 * (values[:, 1] - values[:, 0])
    terms = changes @ FIT.T
    left_over = changes - terms @ POWERS.T
    noise = np.sqrt(np.sum(left_over**2, -1) / (len(STEPS) - len(FIT)))
    reach = np.outer(widths, WINDOWS)
    errors = noise * np.linalg.norm(FIT[0]) / reach
    puts, best = np.arange(len(values)), errors.argmin(1)
    return (terms[..., 0] / reach)[puts, best], errors[puts, best]


def from_shifts(
    quotes: Quotes, problems: np.ndarray, spots: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The five Greeks of each put, as they are judged, and their standard errors."""
    rate, _, volatility, maturity, dividends = problems[:, :5].T
    first_date = np.where(dividends > 0, problems[:, 5], maturity)
    shifts = np.array([-1.0, 1.0])[:, None, None] * np.outer(WINDOWS, STEPS)
    many = np.repeat(problems, shifts.size, axis=0)
    has_dividend = np.arange(PERIODS) < many[:, 4:5]

    def moved(name: str, widths: np.ndarray) -> np.ndarray:
        """Prices, in units of the spot, and deltas, with one input lower or higher."""
        by = np.outer(widths, shifts).ravel()
        changed, at = many.copy(), np.repeat(spots, shifts.size)
        if name == "spot":
            at = at * np.exp(by)
        elif name == "date":
            changed[:, 3] -= by
            changed[:, 5 : 5 + PERIODS] -= by[:, None] * has_dividend
        else:
            changed[:, {"rate": 0, "volatility": 2}[name]] += by
        price, delta = quotes(changed, at)[:, :2].T.reshape(2, len(spots), *shifts.shape)
        return np.stack((price / spots[:, None, None, None], delta))

    width = np.minimum(0.04, 0.2 * volatility * np.sqrt(maturity))
    by_spot = moved("spot", width)
    # Gamma comes from the change of delta, because the prices are rounded.
    found = [slopes(by_spot[0], width), slopes(0.01 * by_spot[1], width)]
    for name, widths, per in (
        ("volatility", 0.08 * volatility, 1.0),
        ("date", 0.2 * first_date, 1.0 / 365.0),
        ("rate", 0.08 * rate, 0.01),
    ):
        found.append(slopes(moved(name, widths)[0] * per, widths))
    values, errors = zip(*found, strict=True)
    return np.stack(values, 1), np.stack(errors, 1)

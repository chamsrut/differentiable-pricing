"""Greeks from shifted inputs, as a check of the exact ones for cash dividends (task 10C).

A slope comes from 33 prices in a window around the put, through which a polynomial of sixth degree
is fitted. That averages out rounding errors, which matter because the prices are rounded to seven
or eight digits. What the fit leaves over tells how sure the slope is. A kink nearby spoils the fit
in a wide window, so there are four windows, and the one with the surest slope counts.

Next to today's boundary and to other switches of the pricer, no window may give a sure slope. There
is a second check for these puts: what a price gains over a window has to be the integral of the
exact Greek. That also holds across a kink, and it needs only one side of the put.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Final

import numpy as np

from .american_dividend_pricer import PERIODS

GREEKS: Final = ("delta", "gamma", "vega", "theta", "rho")
WINDOWS: Final = 0.25 ** np.arange(4)
STEPS: Final = np.arange(17) / 16.0  # through a window. The first one is the put itself.
SIDES: Final = np.array([-1.0, 1.0])
THROUGH: Final = np.concatenate((-STEPS[:0:-1], STEPS))  # both sides of the put
POWERS: Final = THROUGH[:, None] ** np.arange(7)
FIT: Final = np.linalg.pinv(POWERS)
# A straight line through every second step.
LINE: Final = STEPS[::2, None] ** (0, 1)
LINE_FIT: Final = np.linalg.pinv(LINE)

# How far the widest window moves the rate, and today's date towards the first ex-date.
RATE_SHIFT: Final = 0.08  # relative to the rate
DATE_SHIFT: Final = 0.2  # relative to the time until that date

# Puts and one spot for each of them, to the price and the five Greeks, per unit and per year.
Quotes = Callable[[np.ndarray, np.ndarray], np.ndarray]


def as_judged(quotes: np.ndarray, spots: np.ndarray) -> np.ndarray:
    """In units of the spot, gamma for a move of 1%, theta for a day, rho for a percentage point."""
    one = np.ones_like(spots)
    units = (1.0 / spots, one, 0.01 * spots, 1.0 / spots, one / (365.0 * spots), 0.01 / spots)
    return quotes * np.stack(units, 1)


def is_held(prices: np.ndarray, spots: np.ndarray) -> np.ndarray:
    """Whether puts with a strike of one are worth more than exercising them."""
    return prices > 1.0 - spots + 1e-12


@dataclass(frozen=True)
class GammaErrors:
    """How far gamma, for a move of 1%, is from its label.

    Gamma jumps to zero where a put is exercised. So a put only counts if the label and the pricer
    agree whether it is.
    """

    rmse: float  # of the puts that count
    disagree: float  # the share of the puts that do not count
    rmse_with_all: float
    largest_price_error: float  # of the puts that do not count, relative to the spot


def gamma_errors(labels: np.ndarray, quotes: np.ndarray, spots: np.ndarray) -> GammaErrors:
    """Compares two methods. Both give the price and the five Greeks, per unit and per year."""
    apart = as_judged(quotes, spots) - as_judged(labels, spots)
    counts = is_held(labels[:, 0], spots) == is_held(quotes[:, 0], spots)

    def rmse(which: np.ndarray) -> float:
        return float(np.sqrt(np.mean(apart[which, 2] ** 2)))

    return GammaErrors(
        rmse=rmse(counts),
        disagree=float(np.mean(~counts)),
        rmse_with_all=rmse(np.ones_like(counts)),
        largest_price_error=float(np.abs(apart[~counts, 0]).max(initial=0.0)),
    )


# Both functions take numbers with the shape (puts, 2, windows, steps): below and above each put,
# for every window and step. ``widths`` says how far the largest window of each put reaches.


def slopes(
    values: np.ndarray, held: np.ndarray, widths: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The slope of a function for each put, and its standard error.

    Only windows count in which the put is ``held`` everywhere. Without any, the error is infinite.
    """
    through = np.concatenate((values[:, 0, :, :0:-1], values[:, 1]), -1)
    changes = through - values[:, 1, :, :1]
    terms = changes @ FIT.T
    left_over = changes - terms @ POWERS.T
    noise = np.sqrt(np.sum(left_over**2, -1) / (len(THROUGH) - len(FIT)))
    reach = np.outer(widths, WINDOWS)
    errors = noise * np.linalg.norm(FIT[1]) / reach
    errors[~held.all((1, 3))] = np.inf
    puts, best = np.arange(len(values)), errors.argmin(1)
    return (terms[..., 1] / reach)[puts, best], errors[puts, best]


def mismatches(
    values: np.ndarray, greek: np.ndarray, held: np.ndarray, widths: np.ndarray
) -> np.ndarray:
    """How far a Greek is from the slope of its function, on average over a window.

    If the Greek is right, the function less the integral of the Greek is the same everywhere. The
    result is the slope of that difference in the window where it is surest, without its sign, and
    on average over both sides. A side where the put is not ``held`` everywhere does not count,
    because an exercised put tells nothing about the Greeks of the others.
    """
    ends = greek[..., ::2]
    simpson = (ends[..., :-1] + 4.0 * greek[..., 1::2] + ends[..., 1:]) * STEPS[1] / 3.0
    integral = np.concatenate((np.zeros_like(ends[..., :1]), np.cumsum(simpson, -1)), -1)
    reach = widths[:, None, None] * SIDES[:, None] * WINDOWS
    rest = (values[..., ::2] - values[..., :1]) / reach[..., None] - integral
    terms = rest @ LINE_FIT.T
    doubts = np.linalg.norm(rest - terms @ LINE.T, axis=-1)
    doubts[~held.all(-1)] = np.inf
    best = doubts.argmin(-1)[..., None]
    apart = np.abs(np.take_along_axis(terms[..., 1], best, -1)[..., 0])
    counts = held.all(-1).any(-1)
    with np.errstate(invalid="ignore"):
        return np.where(counts, apart, 0.0).sum(1) / counts.sum(1)


@dataclass(frozen=True)
class Shifted:
    """What shifted inputs say about the five Greeks of some puts, as these are judged."""

    slopes: np.ndarray  # (puts, 5)
    errors: np.ndarray  # the standard errors of the slopes
    mismatches: np.ndarray  # of the exact Greeks
    compared: np.ndarray  # false if the put is exercised in every window, on both sides


def from_shifts(quotes: Quotes, problems: np.ndarray, spots: np.ndarray) -> Shifted:
    rate, _, volatility, maturity, dividends = problems[:, :5].T
    first_date = np.where(dividends > 0, problems[:, 5], maturity)
    shifts = SIDES[:, None, None] * np.outer(WINDOWS, STEPS)
    many = np.repeat(problems, shifts.size, axis=0)
    has_dividend = np.arange(PERIODS) < many[:, 4:5]

    def moved(name: str, widths: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The spots, price and Greeks, and who holds the put, with one input lower or higher."""
        by = np.outer(widths, shifts).ravel()
        changed, at = many.copy(), np.repeat(spots, shifts.size)
        if name == "spot":
            at = at * np.exp(by)
        elif name == "date":
            changed[:, 3] -= by
            changed[:, 5 : 5 + PERIODS] -= by[:, None] * has_dividend
        else:
            changed[:, {"rate": 0, "volatility": 2}[name]] += by
        shape = (-1, len(spots), *shifts.shape)
        results = quotes(changed, at).T.reshape(shape)
        if not np.isfinite(results[0]).all():
            raise RuntimeError("some of the shifted puts have no price")
        at = at.reshape(shape[1:])
        return at, results, is_held(results[0], at)

    found = []

    def compare(function: np.ndarray, greek: np.ndarray, held: np.ndarray, widths: Any) -> None:
        found.append(
            (
                *slopes(function, held, widths),
                mismatches(function, greek, held, widths),
                held.all(-1).any((1, 2)),
            )
        )

    here = spots[:, None, None, None]
    width = np.minimum(0.04, 0.8 * volatility * np.sqrt(maturity))
    at, (price, delta, gamma, *_), held = moved("spot", width)
    compare(price / here, at * delta / here, held, width)
    # Gamma comes from the change of delta, because the prices are rounded.
    compare(0.01 * delta, 0.01 * at * gamma, held, width)
    for name, widths, greek, unit in (
        ("volatility", 0.08 * volatility, 3, 1.0),
        ("date", DATE_SHIFT * first_date, 4, 1.0 / 365.0),
        ("rate", RATE_SHIFT * rate, 5, 0.01),
    ):
        _, results, held = moved(name, widths)
        judged = results * unit / here
        compare(judged[0], judged[greek], held, widths)
    return Shifted(*(np.stack(each, 1) for each in zip(*found, strict=True)))

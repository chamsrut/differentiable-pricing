"""The C++ pricer for stocks with cash dividends, for the training of its network (task 10C).

Training measures every error after the whole C++ pricer, so there is no second version of the
formula in Python. The functions are in ``cpp/fast/apps/dividend_training.cpp``. The strike is 1,
and all amounts are in units of it.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np

PERIODS: Final = 14  # an option can have so many dividends
PROBLEM: Final = 5 + 2 * PERIODS  # numbers for each problem
# What the network sees, and what it finds.
OPTION_INPUTS: Final = 4
PERIOD_INPUTS: Final = 18
LATE_TERMS: Final = 10
PERIOD_TERMS: Final = 5
TERMS: Final = LATE_TERMS + PERIODS * PERIOD_TERMS

INPUTS: Final = OPTION_INPUTS + PERIODS * PERIOD_INPUTS
GREEKS: Final = ("price", "delta", "gamma", "vega", "theta", "rho")
ROWS: Final = 4  # a number, its derivatives for the rate and the volatility, and that for the date


@dataclass(frozen=True)
class NetworkInputs:
    """What the network sees of some problems.

    ``used`` says which periods have terms. The numbers of the others are zero.
    """

    option: np.ndarray  # (problems, ..., 4)
    periods: np.ndarray  # (problems, ..., 14, 18)
    used: np.ndarray  # (problems, 14)


def problems_of(rows: np.ndarray) -> np.ndarray:
    """The problems in rows of the dataset, in the form that C++ reads."""
    names = ("rate", "yield", "volatility", "maturity", "dividends")
    return np.hstack([*(rows[name][:, None] for name in names), rows["date"], rows["amount"]])


class Pricer:
    """The functions of the shared library. Processes that are forked later can use them too."""

    def __init__(self, library: Path) -> None:
        self._library = ctypes.CDLL(str(library))
        numbers = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
        count = ctypes.c_size_t
        results = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
        self._inputs = self._function(
            "dp_dividend_inputs", count, numbers, ctypes.c_int32, numbers, results
        )
        reactions = ctypes.POINTER(ctypes.c_float)
        choices = ctypes.POINTER(ctypes.c_uint8)
        self._prices = self._function(
            *("dp_dividend_prices", count, count, numbers, numbers, choices, numbers),
            *(ctypes.c_double, numbers, reactions),
        )
        self._quotes = self._function(
            "dp_dividend_quotes", count, numbers, numbers, numbers, numbers
        )
        self._europeans = self._function("dp_dividend_europeans", count, numbers, numbers, numbers)

    def _function(self, name: str, *arguments: Any) -> Any:
        function = getattr(self._library, name)
        function.argtypes = arguments
        function.restype = ctypes.c_char_p

        def call(*values: Any) -> None:
            if message := function(*values):
                raise ValueError(message.decode())

        return call

    def inputs(self, problems: np.ndarray, *, slopes: bool = False) -> NetworkInputs:
        """What the network sees.

        With ``slopes``, the arrays have one more axis, in second place: the numbers themselves,
        their derivatives for the rate, those for the volatility, and how they change per year from
        day to day.
        """
        problems = _numbers(problems, (len(problems), PROBLEM))
        found = np.empty((len(problems), ROWS if slopes else 1, INPUTS))
        first_and_count = np.empty((len(problems), 2), np.int32)
        self._inputs(len(problems), problems, int(slopes), found, first_and_count)
        option, periods = np.split(found, [OPTION_INPUTS], axis=2)
        periods = periods.reshape(*found.shape[:2], PERIODS, PERIOD_INPUTS)
        place = np.arange(PERIODS)
        used = (place >= first_and_count[:, :1]) & (place < first_and_count[:, 1:])
        if not slopes:
            option, periods = option[:, 0], periods[:, 0]
        return NetworkInputs(option, periods, used)

    def prices(
        self,
        problems: np.ndarray,
        spots: np.ndarray,
        terms: np.ndarray,
        waiting: np.ndarray | None = None,
    ) -> np.ndarray:
        """The price and delta of each problem at each of its spots: (problems, 2, spots).

        ``waiting`` is only for training, and has the shape of the spots. Where it is true, nobody
        may exercise the put right now, even if the pricer would. All prices then leave out the
        correction of dividend_waiting.hpp.
        """
        return self._price(problems, spots, terms, waiting, 0.0, None)

    def reactions(
        self,
        problems: np.ndarray,
        spots: np.ndarray,
        terms: np.ndarray,
        step: float,
        waiting: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """The same, and how each of these numbers changes with each term.

        The second array has the shape (problems, 2, spots, terms). The terms rise by ``step``, one
        at a time. If today's boundary would pass the spot, where delta has a kink, the term falls
        instead. Where a put is exercised, nothing changes.
        """
        reactions = np.empty((*spots.shape[:1], 2, *spots.shape[1:], TERMS), np.float32)
        return self._price(problems, spots, terms, waiting, step, reactions), reactions

    def _price(
        self,
        problems: np.ndarray,
        spots: np.ndarray,
        terms: np.ndarray,
        waiting: np.ndarray | None,
        step: float,
        reactions: np.ndarray | None,
    ) -> np.ndarray:
        count, places = spots.shape
        values = np.empty((count, 2, places))
        choices, where = None, None
        if waiting is not None:
            flags = _numbers(waiting, spots.shape, np.uint8)
            choices = flags.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        if reactions is not None:
            where = reactions.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self._prices(
            *(count, places, _numbers(problems, (count, PROBLEM)), _numbers(spots, spots.shape)),
            *(choices, _numbers(terms, (count, TERMS)), step, values, where),
        )
        return values

    def quotes(self, problems: np.ndarray, spots: np.ndarray, terms: np.ndarray) -> np.ndarray:
        """The price and all Greeks of each problem at one spot, in the order of ``GREEKS``.

        The terms have four rows for each problem: the terms, their derivatives for the rate, those
        for the volatility, and how they change per year from day to day.
        """
        count = len(spots)
        values = np.empty((count, len(GREEKS)))
        self._quotes(
            *(count, _numbers(problems, (count, PROBLEM)), _numbers(spots, (count,))),
            *(_numbers(terms, (count, ROWS, TERMS)), values),
        )
        return values

    def europeans(self, problems: np.ndarray, spots: np.ndarray) -> np.ndarray:
        """The same for European puts, which need no network."""
        count = len(spots)
        values = np.empty((count, len(GREEKS)))
        self._europeans(
            *(count, _numbers(problems, (count, PROBLEM)), _numbers(spots, (count,)), values)
        )
        return values


def _numbers(values: np.ndarray, shape: tuple[int, ...], kind: Any = np.float64) -> np.ndarray:
    """The array as C++ needs it. Another shape would make it read the wrong memory."""
    if values.shape != shape:
        raise ValueError(f"an array has the shape {values.shape}, not {shape}")
    return np.ascontiguousarray(values, dtype=kind)

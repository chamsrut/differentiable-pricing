"""The control of task 10C: a plain network that returns the value of early exercise.

It shows whether the formula of the pricer is necessary. The network has about as many weights as
the largest one that corrects the start curve, and it is trained on the same data in the same way.
Its first part reads the dividends one by one, from the last one back to the first, and keeps some
numbers in memory. Two more layers see this memory, the option, and the spot. Their result, times
the interest on the strike until expiry, is what early exercise adds to the European price. It
cannot be worth more than that interest.

The weights come as one vector, layer by layer in the order of a model file: the memory, the two
layers, and the result. A layer has one row of weights for each output, and then one constant for
each output. ``cpp/fast/src/dividend_plain_network.hpp`` serves the network.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import torch
from torch import Tensor

from .american_dividend_file import as_stored
from .american_dividend_network import active, spread_weights, steepness
from .american_dividend_pricer import GREEKS, PERIODS, Pricer
from .american_dividend_training import BATCH, Share

FORM: Final = "value_of_early_exercise"
OPTION: Final = 3  # numbers of the option
DIVIDEND: Final = 4  # numbers of each dividend
_SMALLEST: Final = 1e-9  # deviation of an input that is always the same


# --- What the network sees ------------------------------------------------------------------------


@dataclass(frozen=True)
class Seen:
    """What the network sees of some problems. All amounts are in units of the strike."""

    option: Tensor  # (problems, 3)
    dividends: Tensor  # (problems, dividends, 4)
    paid: Tensor  # (problems, dividends), whether there is such a dividend
    spots: Tensor  # (problems, spots): ln(spot) in standard deviations until expiry

    def __len__(self) -> int:
        return len(self.option)

    def __getitem__(self, rows: Tensor | slice) -> Seen:
        """Some problems, without the dividends that none of them has."""
        paid = self.paid[rows]
        count = int(paid.any(dim=0).sum())
        return Seen(
            self.option[rows], self.dividends[rows, :count], paid[:, :count], self.spots[rows]
        )


def as_seen(problems: Tensor, log_spots: Tensor) -> Seen:
    """Can be differentiated in every number of a problem and in the log of the spots."""
    rate, borrow_cost, volatility, maturity, count = problems[:, :5].unbind(1)
    dates, amounts = problems[:, 5:].split(PERIODS, 1)
    root = torch.sqrt(maturity)
    deviation = volatility * root
    interest, cost = rate * root / volatility, borrow_cost * root / volatility
    option = torch.stack(
        (
            torch.log(0.01 + interest),
            torch.asinh(10.0 * (interest - cost)),
            torch.log(0.02 + deviation),
        ),
        1,
    )
    paid = torch.arange(PERIODS) < count[:, None]
    # Harmless numbers where there is no dividend, because they are never used.
    dates = torch.where(paid, dates, 1.0)
    amounts = torch.where(paid, amounts, 1.0)
    since = torch.diff(dates, dim=1, prepend=torch.zeros_like(dates[:, :1]))
    since = torch.where(paid, since, 1.0)
    earned = rate[:, None] * since  # on the strike, since the ex-date before or since today
    dividends = torch.stack(
        (
            torch.sqrt(dates / maturity[:, None]),
            torch.sqrt(since / maturity[:, None]),
            amounts / (amounts + earned),
            torch.log(amounts / deviation[:, None]),
        ),
        2,
    )
    return Seen(option, dividends, paid, log_spots / deviation[:, None])


def most_worth(problems: Tensor) -> Tensor:
    """The interest on the strike until expiry. Early exercise cannot be worth more."""
    return -torch.expm1(-problems[:, 0] * problems[:, 3])


# --- The network ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Size:
    memory: int
    width: int

    @property
    def shapes(self) -> tuple[tuple[int, ...], ...]:
        memory, width = self.memory, self.width
        return (
            *((memory, OPTION + DIVIDEND + memory), (memory,)),
            *((width, memory + OPTION + 1), (width,), (width, width), (width,)),
            *((1, width), (1,)),
        )

    @property
    def weights(self) -> int:
        return sum(math.prod(shape) for shape in self.shapes)

    def layers(self, weights: Tensor) -> Iterator[Tensor]:
        """Views of the vector of weights, as matrices and constants in turn."""
        parts = torch.split(weights, [math.prod(shape) for shape in self.shapes])
        return (part.view(shape) for part, shape in zip(parts, self.shapes, strict=True))


def network(weights: Tensor, size: Size, seen: Seen) -> Tensor:
    """The results and their slopes in ``seen.spots``: (problems, 2, spots)."""
    keep, keep_start, first, first_start, second, second_start, out, out_start = size.layers(
        weights
    )
    memory = seen.option.new_zeros(len(seen), size.memory)
    for place in reversed(range(seen.dividends.shape[1])):
        inputs = torch.cat((seen.option, seen.dividends[:, place], memory), 1)
        found = active(inputs @ keep.T + keep_start)
        memory = torch.where(seen.paid[:, place, None], found, memory)
    known = torch.cat((memory, seen.option), 1) @ first[:, :-1].T + first_start
    sums = known[:, None] + seen.spots[..., None] * first[:, -1]
    slopes = steepness(sums) * first[:, -1]
    sums = active(sums) @ second.T + second_start
    slopes = steepness(sums) * (slopes @ second.T)
    return torch.stack((active(sums) @ out[0] + out_start, slopes @ out[0]), 1)


@dataclass(frozen=True)
class Scales:
    """Training sees every input with a mean of 0 and a deviation of 1, see ``to_file``."""

    option: tuple[Tensor, Tensor]
    dividend: tuple[Tensor, Tensor]
    spot: tuple[Tensor, Tensor]

    def apply(self, seen: Seen) -> Seen:
        option, dividends, spots = (
            (values - mean) / deviation
            for values, (mean, deviation) in (
                *((seen.option, self.option), (seen.dividends, self.dividend)),
                (seen.spots, self.spot),
            )
        )
        return Seen(option, dividends, seen.paid, spots)

    def to_file(self, weights: Tensor, size: Size) -> Tensor:
        """The weights of the same network for inputs as they are."""
        keep, keep_start, first, first_start, *others = size.layers(weights)
        memory = (torch.zeros(size.memory).to(weights), torch.ones(size.memory).to(weights))
        parts: list[Tensor] = []
        for matrix, constants, scales in (
            (keep, keep_start, (self.option, self.dividend, memory)),
            (first, first_start, (memory, self.option, self.spot)),
        ):
            mean, deviation = (torch.cat(each) for each in zip(*scales, strict=True))
            parts += [matrix / deviation, constants - (matrix / deviation) @ mean]
        return torch.cat([part.flatten() for part in (*parts, *others)])


def scales_of(seen: Seen) -> Scales:
    dividends = seen.dividends[seen.paid]
    return Scales(
        (seen.option.mean(0), seen.option.std(0) + _SMALLEST),
        (dividends.mean(0), dividends.std(0) + _SMALLEST),
        (seen.spots.mean()[None], seen.spots.std()[None]),
    )


def first_weights(size: Size, generator: torch.Generator) -> Tensor:
    """Random weights for scaled inputs. The result is zero, so every price is the European one."""
    weights = torch.zeros(size.weights, dtype=torch.float64)
    keep, keep_start, first, first_start, second, second_start, *_ = size.layers(weights)
    for matrix, constants in ((keep, keep_start), (first, first_start), (second, second_start)):
        spread_weights(matrix, constants, generator)
    return weights


# --- Prices ---------------------------------------------------------------------------------------


def quotes(
    pricer: Pricer, size: Size, weights: Tensor, problems: np.ndarray, spots: np.ndarray
) -> np.ndarray:
    """The price and all Greeks of one put for each problem, with the weights of a model file."""
    given = torch.tensor(problems, dtype=torch.float64)
    log_spot = torch.tensor(np.log(spots), dtype=torch.float64, requires_grad=True)
    rate, borrow_cost, volatility, maturity, count = given[:, :5].unbind(1)
    # The date moves towards every ex-date and towards expiry.
    rate, volatility, date = (
        each.clone().requires_grad_() for each in (rate, volatility, torch.zeros_like(rate))
    )
    dates, amounts = given[:, 5:].split(PERIODS, 1)
    moved = torch.cat(
        (
            torch.stack((rate, borrow_cost, volatility, maturity - date, count), 1),
            *(dates - date[:, None], amounts),
        ),
        1,
    )
    result = network(weights, size, as_seen(moved, log_spot[:, None]))[:, 0, 0]
    early = most_worth(moved) * result
    by_spot, *others = torch.autograd.grad(
        early.sum(), (log_spot, rate, volatility, date), create_graph=True
    )
    (bend,) = torch.autograd.grad(by_spot.sum(), log_spot)
    by_rate, by_volatility, by_date = (each.detach().numpy() for each in others)
    slope = by_spot.detach().numpy()

    found = pricer.europeans(problems, spots)
    added = {
        "price": early.detach().numpy(),
        "delta": slope / spots,
        "gamma": (bend.numpy() - slope) / spots**2,
        "vega": by_volatility,
        "theta": by_date,
        "rho": by_rate,
    }
    found += np.stack([added[name] for name in GREEKS], 1)
    exercised = found[:, 0] <= 1.0 - spots
    found[exercised] = 0.0
    found[exercised, 0], found[exercised, 1] = 1.0 - spots[exercised], -1.0
    return found


# --- Training -------------------------------------------------------------------------------------


class PlainShare(Share):
    """For the plain network.

    A put that the network exercises too early would teach it nothing, because its price does not
    depend on the weights. So in training the network never exercises a put whose label is that of a
    held one. That cannot make an error smaller. ``validation_values`` are real prices.
    """

    def __init__(self, pricer: Pricer, size: Size, scales: Scales, *common: Any) -> None:
        super().__init__(*common)
        self.size = size
        self.scales = scales
        # Problems with a similar number of dividends are neighbours, so a batch has few empty ones.
        self.examples = self.examples[np.argsort(self.examples.problems[:, 4], kind="stable")]
        self._own = _Prices(pricer, self.examples.problems, self.examples.spots, scales)
        self._validated = _Prices(pricer, self.validation.problems, self.validation.spots, None)
        self._weights = torch.empty(0)
        self._matters = np.empty(0)

    def _errors_and_held(self, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The errors, and which puts have a price that depends on the weights."""
        examples = self.examples
        values = self._own.held(torch.from_numpy(weights), self.size)
        exercise = 1.0 - examples.spots
        held = (examples.delta > -1.0) | (values[:, 0] > exercise)
        price, delta = np.where(held, values[:, 0], exercise), np.where(held, values[:, 1], -1.0)
        return self.goal.errors(np.stack((price, delta), 1), examples), held

    def errors(self, weights: np.ndarray) -> np.ndarray:
        return self._errors_and_held(weights)[0]

    def prepare(self, weights: np.ndarray) -> np.ndarray:
        self._weights = torch.from_numpy(weights)
        errors, held = self._errors_and_held(weights)
        price = 1.0 / (self.goal.price * self.examples.spots)
        self._matters = held[:, None] * np.stack(
            (price * self._own.per_result, self._own.per_slope / self.goal.delta), 1
        )
        return errors

    def derivatives(self, rows: np.ndarray) -> np.ndarray:
        seen = self._own.seen[torch.from_numpy(rows)]

        def results(weights: Tensor, *of_one: Tensor) -> Tensor:
            return network(weights, self.size, Seen(*(each[None] for each in of_one)))[0]

        found = torch.func.vmap(torch.func.jacrev(results), in_dims=(None, 0, 0, 0, 0))(
            self._weights, seen.option, seen.dividends, seen.paid, seen.spots
        )
        found *= torch.from_numpy(self._matters[rows])[..., None]
        return found.flatten(1, 2).numpy()

    def pull(self, numbers: np.ndarray) -> np.ndarray:
        weights = self._weights.clone().requires_grad_()
        total = torch.zeros_like(self._weights)
        for start in range(0, len(self.examples), 16 * BATCH):
            some = slice(start, start + 16 * BATCH)
            factors = torch.from_numpy(numbers[some] * self._matters[some])
            sums = (network(weights, self.size, self._own.seen[some]) * factors).sum()
            total += torch.autograd.grad(sums, weights)[0]
        return total.numpy()

    def validation_values(self, weights: np.ndarray) -> np.ndarray:
        stored = as_stored(self.scales.to_file(torch.from_numpy(weights), self.size))
        values = self._validated.held(stored, self.size)
        exercise = 1.0 - self.validation.spots
        held = values[:, 0] > exercise
        return np.stack(
            (np.where(held, values[:, 0], exercise), np.where(held, values[:, 1], -1.0)), 1
        )


class _Prices:
    """Prices and deltas of some puts for any weights, if nobody exercises them today."""

    def __init__(
        self, pricer: Pricer, problems: np.ndarray, spots: np.ndarray, scales: Scales | None
    ) -> None:
        """Without ``scales``, the weights have to be those of a model file."""
        given = torch.from_numpy(problems)
        self.seen = as_seen(given, torch.from_numpy(np.log(spots)))
        each_spot = np.repeat(problems, spots.shape[1], 0), spots.ravel()
        europeans = pricer.europeans(*each_spot)[:, :2].reshape(*spots.shape, 2)
        self._europeans = np.moveaxis(europeans, 2, 1)
        # How much a price rises with the result of the network, and a delta with its slope.
        self.per_result = np.broadcast_to(most_worth(given).numpy()[:, None], spots.shape)
        deviation = problems[:, 2] * np.sqrt(problems[:, 3])
        self.per_slope = self.per_result / (deviation[:, None] * spots)
        if scales is not None:
            self.seen = scales.apply(self.seen)
            self.per_slope = self.per_slope / float(scales.spot[1])

    def held(self, weights: Tensor, size: Size) -> np.ndarray:
        """As (problems, 2, spots)."""
        found = [
            network(weights, size, self.seen[start : start + 16 * BATCH])
            for start in range(0, len(self.seen), 16 * BATCH)
        ]
        factors = np.stack((self.per_result, self.per_slope), 1)
        return self._europeans + factors * torch.cat(found).numpy()

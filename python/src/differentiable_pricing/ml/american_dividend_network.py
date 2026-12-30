"""The small network for American puts on stocks with cash dividends (task 10C).

``cpp/fast/src/dividend_network.hpp`` describes the network and serves it. One half finds the ten
terms for the time between the last ex-date and expiry. The other one finds the five terms of each
period before an ex-date. Both have one hidden layer, whose units are sqrt(1 + x^2). In the second
half, the numbers of a period also reach its terms directly.

The weights always come as one vector, layer by layer in the order of a model file. A layer has one
row of weights for each output, and then one constant for each output.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

import numpy as np
import torch
from torch import Tensor

from .american_dividend_pricer import (
    LATE_TERMS,
    OPTION_INPUTS,
    PERIOD_INPUTS,
    PERIOD_TERMS,
    ROWS,
    NetworkInputs,
    Pricer,
)

FORM: Final = "corrects_start_curve"
WIDTHS: Final = (32, 48, 96)  # those that C++ can serve


@dataclass(frozen=True)
class Seen:
    """What the network sees of some problems, as tensors."""

    late: Tensor  # (problems, 4), the numbers of the option for the first half
    periods: Tensor  # (problems, periods, 22), the same for the second half, and those of a period
    used: Tensor  # (problems, periods), one where a period has terms, and zero elsewhere

    def __len__(self) -> int:
        return len(self.late)

    def __getitem__(self, rows: Tensor | slice) -> Seen:
        """Some problems, without the periods that none of them uses."""
        used = self.used[rows]
        count = int(used.any(dim=0).nonzero().max()) + 1 if used.any() else 0
        return Seen(self.late[rows], self.periods[rows, :count], used[:, :count])


def as_seen(inputs: NetworkInputs) -> Seen:
    """With slopes, the first axis is for the numbers and their three derivatives."""
    option, periods = (torch.from_numpy(each) for each in (inputs.option, inputs.periods))
    if option.ndim == 3:
        option, periods = option.transpose(0, 1), periods.transpose(0, 1)
    repeated = option.unsqueeze(-2).expand(*periods.shape[:-1], OPTION_INPUTS)
    used = torch.from_numpy(inputs.used).to(option.dtype)
    return Seen(option, torch.cat((repeated, periods), -1), used)


# --- The network ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Layers:
    """The weights of each layer, as views of one vector."""

    late_hidden: Tensor
    late_hidden_start: Tensor
    late_out: Tensor
    late_out_start: Tensor
    hidden: Tensor
    hidden_start: Tensor
    direct: Tensor
    direct_start: Tensor
    out: Tensor


def _shapes(width: int) -> tuple[tuple[int, ...], ...]:
    return (
        *((width, OPTION_INPUTS), (width,), (LATE_TERMS, width), (LATE_TERMS,)),
        *((width, OPTION_INPUTS + PERIOD_INPUTS), (width,)),
        *((PERIOD_TERMS, PERIOD_INPUTS), (PERIOD_TERMS,), (PERIOD_TERMS, width)),
    )


def weight_count(width: int) -> int:
    return sum(math.prod(shape) for shape in _shapes(width))


def layers(weights: Tensor, width: int) -> Layers:
    shapes = _shapes(width)
    parts = torch.split(weights, [math.prod(shape) for shape in shapes])
    return Layers(*(part.view(shape) for part, shape in zip(parts, shapes, strict=True)))


def active(x: Tensor) -> Tensor:
    return torch.sqrt(1.0 + x * x)


def steepness(x: Tensor) -> Tensor:
    return x / torch.sqrt(1.0 + x * x)


def network_terms(weights: Tensor, width: int, seen: Seen) -> tuple[Tensor, Tensor]:
    """The terms before expiry, (problems, 10), and those of the periods, (problems, periods, 5)."""
    own = layers(weights, width)
    late_units = active(seen.late @ own.late_hidden.T + own.late_hidden_start)
    late = late_units @ own.late_out.T + own.late_out_start
    units = active(seen.periods @ own.hidden.T + own.hidden_start)
    direct = seen.periods[..., OPTION_INPUTS:] @ own.direct.T + own.direct_start
    return late, (units @ own.out.T + direct) * seen.used[..., None]


def derivatives(
    weights: Tensor, width: int, seen: Seen, by_late: Tensor, by_periods: Tensor
) -> Tensor:
    """How some numbers depend on the weights: (problems, numbers, weights).

    ``by_late`` and ``by_periods`` say how the numbers depend on the terms, with the shapes
    (problems, numbers, 10) and (problems, numbers, periods, 5). Unused periods have to be zero.
    """
    own = layers(weights, width)
    late_sums = seen.late @ own.late_hidden.T + own.late_hidden_start
    by_late_unit = (by_late @ own.late_out) * steepness(late_sums)[:, None]
    sums = seen.periods @ own.hidden.T + own.hidden_start
    by_unit = (by_periods @ own.out) * steepness(sums)[:, None]
    # A weight acts in every period, so all periods are added up.
    from_term = by_periods.transpose(2, 3)
    blocks = (
        *(by_late_unit[..., None] * seen.late[:, None, None], by_late_unit),
        *(by_late[..., None] * active(late_sums)[:, None, None], by_late),
        *(by_unit.transpose(2, 3) @ seen.periods[:, None], by_unit.sum(2)),
        *(from_term @ seen.periods[:, None, :, OPTION_INPUTS:], by_periods.sum(2)),
        from_term @ active(sums)[:, None],
    )
    return torch.cat([block.flatten(2) for block in blocks], 2)


def quotes(
    pricer: Pricer, width: int, weights: Tensor, problems: np.ndarray, spots: np.ndarray
) -> np.ndarray:
    """The price and all Greeks of one put for each problem, with the weights of a model file."""
    seen = as_seen(pricer.inputs(problems, slopes=True))

    def terms(late: Tensor, periods: Tensor) -> Tensor:
        before_expiry, of_periods = network_terms(weights, width, Seen(late, periods, seen.used))
        return torch.cat((before_expiry, of_periods.flatten(1)), 1)

    here = (seen.late[0], seen.periods[0])
    rows = [terms(*here)]
    for slope in range(1, ROWS):
        change = (seen.late[slope], seen.periods[slope])
        rows.append(torch.autograd.functional.jvp(terms, here, change)[1])
    return pricer.quotes(problems, spots, torch.stack(rows, 1).numpy())


# --- Scales ---------------------------------------------------------------------------------------


def _powers_from_chebyshev() -> Tensor:
    """Column k has the powers of z in the Chebyshev polynomial T_k(2z - 1)."""
    powers = torch.zeros(PERIOD_TERMS, PERIOD_TERMS, dtype=torch.float64)
    powers[0, 0] = 1.0
    powers[:2, 1] = torch.tensor([-1.0, 2.0])
    for k in range(2, PERIOD_TERMS):
        powers[1:, k] = 4.0 * powers[:-1, k - 1]
        powers[:, k] -= 2.0 * powers[:, k - 1] + powers[:, k - 2]
    return powers


@dataclass(frozen=True)
class Scales:
    """How training sees the inputs and the terms.

    Second-order steps work best if everything has a similar size. So every input is shifted and
    scaled to a mean of 0 and a deviation of 1 over the training data. And the terms of a period are
    those of Chebyshev polynomials, which differ more from each other than powers do. ``to_file``
    gives the weights of the same network without any of that.
    """

    late_mean: Tensor
    late_deviation: Tensor
    period_mean: Tensor
    period_deviation: Tensor

    def apply(self, seen: Seen) -> Seen:
        return Seen(
            (seen.late - self.late_mean) / self.late_deviation,
            (seen.periods - self.period_mean) / self.period_deviation,
            seen.used,
        )

    def to_file(self, weights: Tensor, width: int) -> Tensor:
        own = layers(weights, width)
        late_hidden = own.late_hidden / self.late_deviation
        hidden = own.hidden / self.period_deviation
        of_period = slice(OPTION_INPUTS, None)
        direct = own.direct / self.period_deviation[of_period]
        parts = (
            *(late_hidden, own.late_hidden_start - late_hidden @ self.late_mean),
            *(own.late_out, own.late_out_start),
            *(hidden, own.hidden_start - hidden @ self.period_mean),
            POWERS @ direct,
            POWERS @ (own.direct_start - direct @ self.period_mean[of_period]),
            POWERS @ own.out,
        )
        return torch.cat([part.flatten() for part in parts])


POWERS: Final = _powers_from_chebyshev()


def scales_of(seen: Seen) -> Scales:
    used = seen.periods[seen.used > 0.0]
    smallest = 1e-9  # for an input that is always the same
    return Scales(
        *(seen.late.mean(0), seen.late.std(0) + smallest),
        *(used.mean(0), used.std(0) + smallest),
    )


def spread_weights(matrix: Tensor, constants: Tensor, generator: torch.Generator) -> None:
    """Fills a layer by the rule of Nguyen and Widrow (1990), for scaled inputs.

    It spreads the bends of the hidden units over the range of their inputs.
    """

    def random(*shape: int) -> Tensor:
        return torch.rand(*shape, generator=generator, dtype=torch.float64) * 2.0 - 1.0

    outputs, inputs = matrix.shape
    size = 0.49 * outputs ** (1.0 / inputs)
    directions = random(outputs, inputs)
    matrix.copy_(size * directions / directions.norm(dim=1, keepdim=True))
    constants.copy_(size * random(outputs))


def first_weights(width: int, generator: torch.Generator) -> Tensor:
    """Random weights for scaled inputs. All terms are zero, so the boundary is the start curve."""
    weights = torch.zeros(weight_count(width), dtype=torch.float64)
    own = layers(weights, width)
    spread_weights(own.late_hidden, own.late_hidden_start, generator)
    spread_weights(own.hidden, own.hidden_start, generator)
    return weights


def smoothness_penalty(width: int, strength: float) -> Tensor:
    """What the square of each weight adds to the loss of the training.

    Prices and deltas hardly change if the boundary has ripples, but gamma does. Ripples come from
    terms of a high degree. So a weight that leads to a term of degree k costs strength^2 k^4.
    """
    penalty = torch.zeros(weight_count(width), dtype=torch.float64)
    own = layers(penalty, width)
    late, period = (
        (strength * torch.arange(terms, dtype=torch.float64) ** 2) ** 2
        for terms in (LATE_TERMS, PERIOD_TERMS)
    )
    own.late_out.copy_(late[:, None])
    own.late_out_start.copy_(late)
    own.direct.copy_(period[:, None])
    own.direct_start.copy_(period)
    own.out.copy_(period[:, None])
    return penalty

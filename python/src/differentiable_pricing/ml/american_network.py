"""American prices from a small network inside ALO's formula, in double precision (task 10B).

The pricer that is timed and judged is ``cpp/fast/src/network.cpp``. This module holds the same
formulas in a form that torch can differentiate, so that the network can be trained on the price it
leads to. Both must agree on the test vectors of a model.

Every contract is priced as a put with a strike of one. A call becomes one by swapping spot with
strike and rate with dividend yield. An exercise boundary is described by its gap, which is
ln(strike / boundary) in standard deviations of the whole life.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Final

import numpy as np
import torch
from torch import Tensor

POINTS: Final = 15
GUESS_STEPS: Final = 2
REACH: Final = 0.25  # in standard deviations: how far the known error at the boundary is removed
VEGA_STEP: Final = 0.01  # relative change of the volatility behind the vega
LARGEST_EXPIRY_GAP: Final = 30.0

BOUNDARY_FORMS: Final = ("corrects_first_guess", "whole_boundary", "corrects_shared_curve")
FORMS: Final = (*BOUNDARY_FORMS, "premium")


def _rule() -> tuple[Tensor, Tensor, Tensor]:
    """Square roots of the time from now and of the time left, and the weights.

    The last moment is now. In the price formula it stands for the European price instead, which has
    the same form as the other terms.
    """
    nodes, weights = np.polynomial.legendre.leggauss(POINTS)
    angle = np.pi / 4.0 * (1.0 + nodes)
    accrual = weights * np.pi / 2.0 * np.sin(angle) * np.cos(angle)
    return (
        torch.tensor(np.append(np.sin(angle), 1.0)),
        torch.tensor(np.append(np.cos(angle), 1.0)),
        torch.tensor(np.append(accrual, 0.0)),
    )


ROOT, LEFT, ACCRUAL = _rule()
MOMENTS: Final = POINTS + 1
_IS_EUROPEAN: Final = torch.tensor([0.0] * POINTS + [1.0], dtype=torch.float64)
# How much each output of a boundary network adds to the gap at every moment: u * T_k(2u - 1).
CORRECTIONS: Final = LEFT * torch.cos(
    torch.arange(7.0, dtype=torch.float64)[:, None] * torch.arccos(2.0 * LEFT - 1.0)
)


@dataclass(frozen=True)
class UnitPuts:
    """Contracts as puts with a strike of one. Every field has one entry per contract."""

    is_call: Tensor
    spot: Tensor
    maturity: Tensor
    rate: Tensor
    dividend_yield: Tensor
    volatility: Tensor

    def __len__(self) -> int:
        return len(self.spot)

    def __getitem__(self, rows: Tensor | slice) -> UnitPuts:
        return UnitPuts(*(getattr(self, name)[rows] for name in self.__dataclass_fields__))

    def scaled(self, factor: float = 1.0) -> Scaled:
        """The same puts with a maturity of one, and the volatility multiplied by a factor."""
        return Scaled(
            self.rate * self.maturity,
            self.dividend_yield * self.maturity,
            self.volatility * factor * torch.sqrt(self.maturity),
        )


@dataclass(frozen=True)
class Scaled:
    """All that the exercise boundary depends on."""

    rate: Tensor
    dividend_yield: Tensor
    deviation: Tensor

    @property
    def drift(self) -> Tensor:
        return (self.rate - self.dividend_yield) / self.deviation - 0.5 * self.deviation


def unit_puts(rows: np.ndarray) -> UnitPuts:
    """Converts rows of the dataset, or of any array with the same columns."""

    def column(name: str) -> Tensor:
        return torch.tensor(rows[name], dtype=torch.float64)

    is_call = column("type") == 1.0
    moneyness = column("spot") / column("strike")
    rate, dividend_yield = column("rate"), column("dividend_yield")
    return UnitPuts(
        is_call,
        torch.where(is_call, 1.0 / moneyness, moneyness),
        column("maturity"),
        torch.where(is_call, dividend_yield, rate),
        torch.where(is_call, rate, dividend_yield),
        column("volatility"),
    )


def may_exercise_early(puts: UnitPuts) -> Tensor:
    """Where waiting can cost something. Everywhere else the price is the European one."""
    return (puts.rate > 0.0) | ((puts.rate == 0.0) & (puts.dividend_yield < 0.0))


def normal_cdf(x: Tensor) -> Tensor:
    return 0.5 * torch.erfc(x * -math.sqrt(0.5))


def normal_pdf(x: Tensor) -> Tensor:
    return torch.exp(-0.5 * x * x) * (1.0 / math.sqrt(2.0 * math.pi))


# --- Where a boundary starts ----------------------------------------------------------------------


def first_guess(put: Scaled, steps: int = GUESS_STEPS) -> Tensor:
    """The gaps of Li's QD+ approximation at every moment, one row per put.

    Halley steps from a closed-form start, as in ``cpp/fast/src/boundary_solver.hpp``.
    """
    rate, dividend_yield, life = (x[:, None] for x in (put.rate, put.dividend_yield, put.deviation))
    time = LEFT * LEFT
    deviation = life * LEFT
    drift = (rate - dividend_yield) / life * LEFT
    rate_discount = torch.exp(-rate * time)
    yield_discount = torch.exp(-dividend_yield * time)
    variance = life * life
    half = 1.0 - 2.0 * (rate - dividend_yield) / variance

    # rate / (1 - rate_discount), which tends to 1 / time for a rate of zero.
    z = rate * time
    series = 1.0 + z / 2.0 + z * z * (1.0 / 12.0 - z * z / 720.0)
    small = z.abs() < 0.01
    accrual = torch.where(small, series, z / -torch.expm1(-torch.where(small, 1.0, z))) / time

    root = torch.sqrt(half * half + 8.0 * accrual / variance)
    slope = 2.0 * accrual * accrual / variance / root
    exponent = (half - root) / 2.0
    alpha = -2.0 / variance / root
    beta = alpha * rate_discount * (accrual - slope / root) - exponent

    # The boundary falls from its value at expiry towards that of a put without expiry.
    perpetual = (half - torch.sqrt(half * half + 8.0 * rate / variance)) / 2.0
    lowest = perpetual / (perpetual - 1.0)
    highest = torch.where(rate >= dividend_yield, 1.0, rate / dividend_yield)
    distance = highest - lowest
    spot = lowest + distance * torch.exp(-2.0 * deviation * highest / distance)
    for _ in range(steps):
        d1 = torch.log(spot) / deviation + drift + deviation / 2.0
        d2 = d1 - deviation
        exercised = rate_discount * normal_cdf(-d2)
        held = yield_discount * normal_cdf(-d1)
        density = yield_discount * normal_pdf(d1)
        gain = 1.0 - spot - exercised + spot * held
        theta = rate * exercised - spot * (dividend_yield * held + deviation / 2.0 / time * density)
        value = (1.0 - held) * spot - beta * gain + alpha * theta
        charm = density / time * (d2 / 2.0 - drift) - dividend_yield * held
        first = (1.0 - held) * (1.0 + beta) + density / deviation + alpha * charm
        colour = dividend_yield + (drift * d1 + (1.0 - d1 * d2) / 2.0) / time
        second = density / deviation / spot * (1.0 - d1 / deviation + beta + alpha * colour)
        spot = torch.maximum(
            spot - value * first / (first * first - 0.5 * value * second), spot * 0.05
        )
    return -torch.log(spot) / life


def expiry_start(put: Scaled) -> Tensor:
    """A start that is right only at expiry, for the network that has no first guess."""
    ratio = torch.where(put.dividend_yield > put.rate, put.dividend_yield / put.rate, 1.0)
    expiry = torch.clamp(torch.log(ratio) / put.deviation, max=LARGEST_EXPIRY_GAP)[:, None]
    return (expiry + torch.sqrt(expiry * expiry + LEFT * LEFT)) / 2.0


def _polynomial(x: Tensor, constants: tuple[float, ...]) -> Tensor:
    result = torch.full_like(x, constants[-1])
    for constant in constants[-2::-1]:
        result = result * x + constant
    return result


def shared_curve(put: Scaled) -> Tensor:
    """The gaps of a curve that nearly all puts share, for a network that corrects it.

    ``cpp/fast/src/shared_curve.hpp`` explains it. ``interest`` and ``dividends`` are those of the
    time left, in standard deviations of that time.
    """
    interest = (put.rate / put.deviation)[:, None] * LEFT
    dividends = (put.dividend_yield / put.deviation)[:, None] * LEFT
    deviation = put.deviation[:, None] * LEFT
    centre = 0.5055 + 0.1294 * deviation + 0.3138 * interest
    centre = centre + dividends * (0.0371 * dividends - 0.2876)
    excess = deviation * (0.0538 + 0.0199 * deviation + 0.0991 * interest + 0.4683 * dividends)
    stretch = 1.0 + excess

    # The step starts from the boundary at expiry or from the level that fits the cost of waiting.
    # Both count from the centre.
    paid = torch.clamp(put.dividend_yield, min=0.0)
    net = (put.rate - put.dividend_yield) / put.deviation
    cost = 0.5 * (net + torch.sqrt(net * net + paid * paid)) + 1e-9
    growth = (paid / cost)[:, None] * LEFT
    log_cost = torch.log(LEFT * cost[:, None]) + growth * (growth + 6.0) / (4.0 * growth + 6.0)
    level = _polynomial(torch.clamp(log_cost, -10.0, 1.5), (0.5599, -0.3533, 0.0285, 0.0030))
    later = level * (1.0 - excess) - centre
    above = torch.log((paid + 1e-30) / (put.rate + 1e-12))[:, None] / deviation - later
    share = torch.clamp(above / 6.0 + 0.5, 0.0, 1.0)
    start = later + torch.clamp(above - 3.0, min=0.0) + share**3 * (6.0 - 3.0 * share)

    guess = start + centre
    x = stretch * guess
    w = 1.0 / (x + 0.2)
    constants = (0.0571, -0.1000, 1.0268, -0.5547, 0.2057)
    slopes = tuple(power * constant for power, constant in enumerate(constants))
    factor = _polynomial(w, constants)
    change = w * w * _polynomial(w, slopes[1:])
    steepness = x * factor + change
    density = torch.exp(-0.5 * x * x)
    lost = dividends * torch.exp(-deviation * start)
    value = interest - lost - density * factor
    first = deviation * lost + stretch * density * steepness
    second = -deviation * deviation * lost - stretch * stretch * density * (
        x * (steepness + change) - factor
    )
    step = 2.0 * value * first / (2.0 * first * first - value * second + 1e-36)
    return LEFT * torch.maximum(guess - step, 0.5 * guess)


# What a boundary network corrects.
STARTS: Final = {
    "corrects_first_guess": first_guess,
    "whole_boundary": expiry_start,
    "corrects_shared_curve": shared_curve,
}


# --- The network ----------------------------------------------------------------------------------


def boundary_inputs(put: Scaled) -> Tensor:
    """The inputs of a boundary network, before they are scaled."""
    a, b = put.rate / put.deviation, put.dividend_yield / put.deviation
    carry = a + torch.clamp(-b, min=0.0)
    x = torch.clamp((b - a) / ((carry + 0.001) * put.deviation), -200.0, 30.0)
    return torch.stack(
        (
            torch.log(0.01 + carry),
            torch.asinh(x),
            torch.log(0.01 + a),
            torch.log(0.02 + put.deviation),
        ),
        dim=1,
    )


def premium_inputs(spot: Tensor, put: Scaled) -> Tensor:
    """The inputs of a network that gives the value of early exercise, before they are scaled."""
    a, b = put.rate / put.deviation, put.dividend_yield / put.deviation
    return torch.stack(
        (
            torch.log(spot) / put.deviation,
            torch.log(0.01 + a),
            torch.asinh(10.0 * (a - b)),
            torch.log(0.02 + put.deviation),
        ),
        dim=1,
    )


@dataclass(frozen=True)
class Network:
    """A small network with the activation x / sqrt(1 + x^2) between its layers.

    ``parameters`` holds the weights and then the constants of every layer, one after another. The
    weights of a layer have one row per output.
    """

    form: str
    widths: tuple[int, ...]
    input_low: Tensor
    input_high: Tensor
    parameters: Tensor

    def layers(self, parameters: Tensor | None = None) -> list[tuple[Tensor, Tensor]]:
        rest = self.parameters if parameters is None else parameters
        result = []
        for inputs, outputs in itertools.pairwise(self.widths):
            weights, constants, rest = rest.split(
                [inputs * outputs, outputs, len(rest) - (inputs + 1) * outputs]
            )
            result.append((weights.view(outputs, inputs), constants))
        return result

    def scale(self, inputs: Tensor) -> Tensor:
        middle = (self.input_low + self.input_high) / 2.0
        return (inputs - middle) * (2.0 / (self.input_high - self.input_low))

    def __call__(self, inputs: Tensor, parameters: Tensor | None = None) -> Tensor:
        """The outputs for inputs that are already scaled."""
        *hidden, (weights, constants) = self.layers(parameters)
        values = inputs
        for layer_weights, layer_constants in hidden:
            values = values @ layer_weights.T + layer_constants
            values = values / torch.sqrt(1.0 + values * values)
        return values @ weights.T + constants

    def with_slope(self, inputs: Tensor, parameters: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """The outputs, and how fast they change with the first input before it is scaled."""
        *hidden, (weights, constants) = self.layers(parameters)
        values = inputs
        slopes = torch.zeros_like(inputs)
        slopes[:, 0] = 2.0 / (self.input_high[0] - self.input_low[0])
        for layer_weights, layer_constants in hidden:
            values = values @ layer_weights.T + layer_constants
            root = 1.0 / torch.sqrt(1.0 + values * values)
            values = values * root
            slopes = (slopes @ layer_weights.T) * root * root * root
        return values @ weights.T + constants, slopes @ weights.T


def weight_count(widths: tuple[int, ...]) -> int:
    return sum((i + 1) * o for i, o in itertools.pairwise(widths))


# --- The price ------------------------------------------------------------------------------------


def _hold(put: Scaled, spot: Tensor, distance: Tensor, gaps: Tensor) -> tuple[Tensor, Tensor]:
    """What the formula gives for holding the put, and its slope in the spot.

    ``distance`` is ln(spot / strike) in standard deviations.
    """
    deviation = put.deviation[:, None]
    # The European price does not depend on the boundary.
    gap = torch.where(_IS_EUROPEAN == 1.0, 0.0, gaps)
    above = (distance[:, None] + gap) / ROOT + ROOT * put.drift[:, None]
    time = ROOT * ROOT
    rate, dividend_yield = put.rate[:, None], put.dividend_yield[:, None]
    strike = (ACCRUAL * rate + _IS_EUROPEAN) * torch.exp(-time * rate)
    stock = (ACCRUAL * dividend_yield + _IS_EUROPEAN) * torch.exp(-time * dividend_yield)
    stock = stock * spot[:, None]
    below = -above - ROOT * deviation
    stock_held = stock * normal_cdf(below)
    price = strike * normal_cdf(-above) - stock_held
    slope = (stock * normal_pdf(below) - strike * normal_pdf(above)) / (ROOT * deviation)
    return price.sum(dim=1), (slope - stock_held).sum(dim=1) / spot


def errors_at_boundary(put: Scaled, gaps: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """The boundary now, and the errors of the price and of its slope there.

    At the boundary the put is worth its exercise value, and the slope of its price is -1.
    """
    now = gaps[:, -1]
    boundary = torch.exp(-now * put.deviation)
    price, slope = _hold(put, boundary, -now, gaps)
    return boundary, price - (1.0 - boundary), slope + 1.0


def european(put: Scaled, spot: Tensor) -> tuple[Tensor, Tensor]:
    """The price without early exercise, and its slope."""
    d1 = torch.log(spot) / put.deviation + put.drift + put.deviation
    stock = torch.exp(-put.dividend_yield) * normal_cdf(-d1)
    exercised = normal_cdf(put.deviation - d1)
    return torch.exp(-put.rate) * exercised - spot * stock, -stock


def price_from_gaps(put: Scaled, spot: Tensor, gaps: Tensor) -> tuple[Tensor, Tensor]:
    """The American price and its slope, from a boundary."""
    distance = torch.log(spot) / put.deviation
    price, slope = _hold(put, spot, distance, gaps)

    # Close to the boundary, subtract the error there, less and less with the distance.
    h = (distance + gaps[:, -1]) / REACH
    near = torch.nonzero((h > 0.0) & (h < 1.0)).squeeze(1)
    if len(near) > 0:
        close = Scaled(put.rate[near], put.dividend_yield[near], put.deviation[near])
        boundary, price_error, slope_error = errors_at_boundary(close, gaps[near])
        width = REACH * close.deviation
        per_reach = slope_error * boundary * width
        h_near = h[near]
        fade = 1.0 - h_near
        price = price.index_add(
            0,
            near,
            -fade * fade * (price_error * (1.0 + 2.0 * h_near) + per_reach * h_near),
        )
        slope = slope.index_add(
            0,
            near,
            -fade
            * (per_reach * (1.0 - 3.0 * h_near) - price_error * 6.0 * h_near)
            / (width * spot[near]),
        )
    return _largest(put, spot, price, slope, exercised=h <= 0.0)


def hold_with_premium(
    put: Scaled, spot: Tensor, share: Tensor, share_slope: Tensor
) -> tuple[Tensor, Tensor]:
    """The value of holding the put and its slope, from a network without a boundary.

    ``share`` is the value of early exercise as a share of an upper bound for it. ``share_slope`` is
    its derivative in ln(spot / strike), counted in standard deviations.
    """
    price, slope = european(put, spot)
    lost_yield = torch.clamp(torch.expm1(-put.dividend_yield), min=0.0)
    bound = -torch.expm1(-put.rate) + spot * lost_yield
    slope = slope + lost_yield * share + bound * share_slope / (put.deviation * spot)
    return price + bound * share, slope


def price_from_premium(
    put: Scaled, spot: Tensor, share: Tensor, share_slope: Tensor
) -> tuple[Tensor, Tensor]:
    """The American price and its slope, from the output of a network without a boundary."""
    price, slope = hold_with_premium(put, spot, share, share_slope)
    return _largest(put, spot, price, slope, exercised=torch.zeros_like(spot) > 0)


def _largest(
    put: Scaled, spot: Tensor, price: Tensor, slope: Tensor, *, exercised: Tensor
) -> tuple[Tensor, Tensor]:
    """The largest of this price, the European price, and the value of exercising now."""
    floor, floor_slope = european(put, spot)
    use_floor = floor > price
    price = torch.where(use_floor, floor, price)
    slope = torch.where(use_floor, floor_slope, slope)
    exercised = exercised | (price <= 1.0 - spot)
    return torch.where(exercised, 1.0 - spot, price), torch.where(exercised, -1.0, slope)


# --- Whole contracts ------------------------------------------------------------------------------


def premium_share(network: Network, spot: Tensor, put: Scaled) -> tuple[Tensor, Tensor]:
    """The output of a network without a boundary, and its slope in the first input."""
    share, slope = network.with_slope(network.scale(premium_inputs(spot, put)))
    return share[:, 0], slope[:, 0]


def network_gaps(network: Network, put: Scaled) -> Tensor:
    """The exercise boundary that a network gives."""
    corrections = network(network.scale(boundary_inputs(put))) @ CORRECTIONS
    return STARTS[network.form](put) + corrections


def _unit_put_greeks(network: Network, puts: UnitPuts) -> tuple[Tensor, Tensor, Tensor]:
    def price(factor: float) -> tuple[Tensor, Tensor]:
        put = puts.scaled(factor)
        if network.form == "premium":
            return price_from_premium(put, puts.spot, *premium_share(network, puts.spot, put))
        return price_from_gaps(put, puts.spot, network_gaps(network, put))

    value, slope = price(1.0)
    change = price(1.0 + VEGA_STEP)[0] - price(1.0 - VEGA_STEP)[0]
    vega = torch.where(slope == -1.0, 0.0, change / (2.0 * VEGA_STEP * puts.volatility))
    return value, slope, vega


def network_greeks(network: Network, rows: np.ndarray) -> np.ndarray:
    """Price, delta, and vega of every contract, one row each."""
    puts = unit_puts(rows)
    price, slope = european(puts.scaled(), puts.spot)
    put = puts.scaled()
    d1 = torch.log(puts.spot) / put.deviation + put.drift + put.deviation
    vega = puts.spot * torch.exp(-put.dividend_yield) * normal_pdf(d1)
    vega = vega * torch.sqrt(puts.maturity)
    early = torch.nonzero(may_exercise_early(puts)).squeeze(1)
    with torch.no_grad():
        for values, american in zip(
            (price, slope, vega), _unit_put_greeks(network, puts[early]), strict=True
        ):
            values[early] = american
    delta = torch.where(puts.is_call, price - puts.spot * slope, slope)
    # A unit put is worth this many units of the contract's currency.
    unit = torch.tensor(np.where(rows["type"] == 1.0, rows["spot"], rows["strike"]))
    return torch.stack((unit * price, delta, unit * vega), dim=1).numpy()

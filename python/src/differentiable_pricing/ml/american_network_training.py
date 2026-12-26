"""Training of the small networks for American options (task 10B).

A network is trained on the price that it leads to, not on a boundary: every error below is measured
after the whole pricer of ``american_network.py``. Adam brings the weights close to a solution.
Levenberg-Marquardt then uses second-order steps, which are affordable because the networks are
small. Everything is in double precision.
"""

from __future__ import annotations

import itertools
import math
import multiprocessing
import time
import warnings
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from multiprocessing.connection import Connection
from typing import Any, Final

import numpy as np
import torch
from torch import Tensor

from .american_network import (
    CORRECTIONS,
    VEGA_STEP,
    Network,
    UnitPuts,
    boundary_inputs,
    errors_at_boundary,
    expiry_start,
    first_guess,
    hold_with_premium,
    may_exercise_early,
    premium_inputs,
    price_from_gaps,
    price_from_premium,
    unit_puts,
    weight_count,
)

# The volatilities behind a price and its vega.
FACTORS: Final = (1.0, 1.0 + VEGA_STEP, 1.0 - VEGA_STEP)
ERRORS: Final = ("price", "delta", "vega", "boundary_price", "boundary_delta")
CHUNK: Final = 2048  # contracts at a time, so that the numbers in use fit into the caches
CORES: Final = 4
EVERY: Final = slice(None)


class Workers:
    """One process per core, each with a copy of ``owner`` that works on its share of the rows.

    The copies use the memory of this process, so the contracts exist only once. Threads would be
    slower: Python lets only one of them at a time start the next of many small operations.
    """

    def __init__(self, owner: object) -> None:
        context = multiprocessing.get_context("fork")
        self._pipes: list[Connection] = []
        for _ in range(CORES):
            here, there = context.Pipe()
            self._pipes.append(here)
            worker = context.Process(target=self._serve, args=(owner, there), daemon=True)
            with warnings.catch_warnings():
                # Python warns about the threads of this process. They belong to Torch, which a
                # worker uses with one thread only.
                warnings.simplefilter("ignore", DeprecationWarning)
                worker.start()
            there.close()

    def _serve(self, owner: object, pipe: Connection) -> None:
        # If a worker kept these open, no other worker would notice the end of the main process.
        for other in self._pipes:
            other.close()
        torch.set_num_threads(1)
        while True:
            try:
                work, parameters, rows = pipe.recv()
            except EOFError:
                return
            pipe.send(getattr(owner, work)(torch.from_numpy(parameters), torch.from_numpy(rows)))

    def run(self, work: str, parameters: Tensor, rows: Tensor) -> list[np.ndarray]:
        """What every worker returns for its share."""
        shares = torch.tensor_split(rows, CORES)
        for pipe, share in zip(self._pipes, shares, strict=True):
            pipe.send((work, parameters.numpy(), share.numpy()))
        try:
            return [pipe.recv() for pipe in self._pipes]
        except EOFError:
            raise RuntimeError("a worker process failed, and its message is above") from None


# --- What a network is trained on -----------------------------------------------------------------


@dataclass(frozen=True)
class Examples:
    """Contracts that can be exercised early, with everything that stays the same in training."""

    puts: UnitPuts
    # Labels of the unit put.
    price: Tensor
    slope: Tensor
    vega: Tensor
    # The inputs of the network, not scaled, at each of its points.
    inputs: Tensor
    # Where the boundaries start at the three volatilities. For a network without a boundary, the
    # boundary of the labels now, or zero if there is none to learn from.
    start: Tensor

    def __len__(self) -> int:
        return len(self.puts)

    def __getitem__(self, rows: Tensor | slice) -> Examples:
        values = (getattr(self, name)[rows] for name in self.__dataclass_fields__)
        return Examples(*values)

    def chunks(self, rows: Tensor) -> Iterator[Examples]:
        for some in torch.split(rows, CHUNK):
            if len(some) > 0:
                yield self[some]


def make_examples(form: str, rows: np.ndarray, boundaries: np.ndarray | None = None) -> Examples:
    """Prepares rows of the dataset. All of them must be exercisable early.

    ``boundaries`` holds the spot over the strike of each unit put at which the label method
    exercises it now. Only a network without a boundary needs it. It has the spot as an input, so it
    must not learn from boundaries far away from all contracts. Those are given as NaN.
    """
    puts = unit_puts(rows)
    if not bool(may_exercise_early(puts).all()):
        raise ValueError("a contract that is never exercised early cannot teach the network")

    def column(name: str) -> Tensor:
        return torch.tensor(rows[name], dtype=torch.float64)

    unit = torch.where(puts.is_call, column("spot"), column("strike"))
    price, delta = column("price") / unit, column("delta")
    inputs, start = [], []
    for first in range(0, len(puts), CHUNK):
        part = puts[slice(first, first + CHUNK)]
        scaled = [part.scaled(factor) for factor in FACTORS]
        if form == "premium":
            if boundaries is None:
                raise ValueError("a network without a boundary needs those of the labels")
            boundary = torch.tensor(boundaries[first : first + CHUNK], dtype=torch.float64)
            boundary = torch.nan_to_num(boundary, nan=0.0)
            points = [premium_inputs(part.spot, put) for put in scaled]
            points.append(premium_inputs(_boundary_or_spot(boundary, part), scaled[0]))
            start.append(boundary)
        else:
            guess = first_guess if form == "corrects_first_guess" else expiry_start
            points = [boundary_inputs(put) for put in scaled]
            start.append(torch.stack([guess(put) for put in scaled], dim=1))
        inputs.append(torch.stack(points, dim=1))
    examples = Examples(
        puts,
        price,
        torch.where(puts.is_call, (price - delta) / puts.spot, delta),
        # A few labels far from the boundary are slightly negative.
        torch.clamp(column("vega"), min=0.0) / unit,
        torch.cat(inputs),
        torch.cat(start),
    )
    for name in ("price", "slope", "vega", "inputs", "start"):
        if not bool(torch.isfinite(getattr(examples, name)).all()):
            raise ValueError(f"some values of {name} are not finite")
    return examples


def _boundary_or_spot(boundary: Tensor, puts: UnitPuts) -> Tensor:
    """Where the network is evaluated at the boundary. Without one, the result does not count."""
    return torch.where(boundary > 0.0, boundary, puts.spot)


@dataclass(frozen=True)
class Goal:
    """The five errors of a contract, each divided by its limit.

    The first three are those of the price, delta, and vega. The other two are the errors at the
    exercise boundary, where the price is the value of exercising and has the same slope.
    """

    form: str
    limits: Mapping[str, float]

    @property
    def with_slope(self) -> tuple[bool, ...]:
        """For every point of a contract, whether the slope of the network's output is needed."""
        return (True, False, False, True) if self.form == "premium" else (False, False, False)

    def outputs(self, network: Network, examples: Examples, parameters: Tensor) -> list[Tensor]:
        """What the network returns at every point, each followed by its slope if needed."""
        inputs = network.scale(examples.inputs)
        result = []
        for point, with_slope in enumerate(self.with_slope):
            if with_slope:
                result.extend(network.with_slope(inputs[:, point], parameters))
            else:
                result.append(network(inputs[:, point], parameters))
        return result

    def price_errors(self, network: Network, examples: Examples) -> Tensor:
        """Only the errors of the price, not divided by their limit."""
        puts, put = examples.puts, examples.puts.scaled()
        inputs = network.scale(examples.inputs[:, 0])
        if self.form == "premium":
            share = network(inputs)[:, 0]
            price, _ = price_from_premium(put, puts.spot, share, torch.zeros_like(share))
        else:
            gaps = examples.start[:, 0] + network(inputs) @ CORRECTIONS
            price, _ = price_from_gaps(put, puts.spot, gaps)
        carry = torch.exp(torch.where(puts.is_call, put.rate, put.dividend_yield))
        return (price - examples.price) * carry * torch.where(puts.is_call, 1.0, 1.0 / puts.spot)

    def errors(self, outputs: list[Tensor], examples: Examples) -> Tensor:
        """One row per contract, one column per name in ``ERRORS``."""
        puts = examples.puts
        put = puts.scaled()
        if self.form == "premium":
            share, share_slope, up, down, at_boundary, slope_at_boundary = (
                output[:, 0] for output in outputs
            )
            price, slope = price_from_premium(put, puts.spot, share, share_slope)
            moved = [
                price_from_premium(puts.scaled(factor), puts.spot, output, torch.zeros_like(output))
                for factor, output in zip(FACTORS[1:], (up, down), strict=True)
            ]
            boundary = _boundary_or_spot(examples.start, puts)
            held, held_slope = hold_with_premium(put, boundary, at_boundary, slope_at_boundary)
            counts = examples.start > 0.0
            boundary_price = torch.where(counts, held - (1.0 - boundary), 0.0)
            boundary_slope = torch.where(counts, held_slope + 1.0, 0.0)
        else:
            gaps = [
                examples.start[:, point] + output @ CORRECTIONS
                for point, output in enumerate(outputs)
            ]
            price, slope = price_from_gaps(put, puts.spot, gaps[0])
            moved = [
                price_from_gaps(puts.scaled(factor), puts.spot, each)
                for factor, each in zip(FACTORS[1:], gaps[1:], strict=True)
            ]
            boundary, boundary_price, boundary_slope = errors_at_boundary(put, gaps[0])
        change = (moved[0][0] - moved[1][0]) / (2.0 * VEGA_STEP * puts.volatility)
        vega = torch.where(slope == -1.0, 0.0, change)

        # Prices are measured in units of spot * exp(-dividend yield * maturity) of the contract. A
        # call has its spot and strike, and its rate and dividend yield, swapped here.
        call = puts.is_call
        carry = torch.exp(torch.where(call, put.rate, put.dividend_yield))
        per_spot = torch.where(call, 1.0, 1.0 / puts.spot)
        price_error = price - examples.price
        slope_error = slope - examples.slope
        errors = {
            "price": price_error * per_spot,
            "delta": torch.where(call, price_error - puts.spot * slope_error, slope_error),
            "vega": (vega - examples.vega) * per_spot,
            "boundary_price": boundary_price * torch.where(call, 1.0, 1.0 / boundary),
            "boundary_delta": torch.where(
                call, boundary_price - boundary * boundary_slope, boundary_slope
            ),
        }
        columns = [carry * errors[name] / self.limits[name] for name in ERRORS]
        return torch.stack(columns, dim=1)


# --- Derivatives ----------------------------------------------------------------------------------
#
# Here the weights are ordered by neuron: each has its weights and then its constant, which acts
# like the weight of one more input that is always one.


def by_neuron(widths: tuple[int, ...]) -> Tensor:
    """The place in the model file of every weight in the order used here."""
    places = []
    first = 0
    for inputs, outputs in itertools.pairwise(widths):
        weights = torch.arange(first, first + inputs * outputs).view(outputs, inputs)
        first += inputs * outputs
        constants = torch.arange(first, first + outputs)
        first += outputs
        places.append(torch.cat((weights, constants[:, None]), dim=1).flatten())
    return torch.cat(places)


def _with_constant(values: Tensor, constant: float) -> Tensor:
    return torch.nn.functional.pad(values, (0, 1), value=constant)


class Evaluation:
    """One pass through a network that remembers what the derivatives in its weights need."""

    def __init__(self, network: Network, inputs: Tensor, with_slope: bool) -> None:
        *hidden, (weights, constants) = self._layers = network.layers()
        slopes = None
        if with_slope:
            slopes = torch.zeros_like(inputs)
            slopes[:, 0] = 2.0 / (network.input_high[0] - network.input_low[0])
        # The inputs of every layer, and their slopes.
        self.inputs = [_with_constant(inputs, 1.0)]
        self.slopes = [] if slopes is None else [_with_constant(slopes, 0.0)]
        self._first: list[Tensor] = []  # derivatives of the activations
        self._second: list[Tensor] = []
        values = inputs
        for layer_weights, layer_constants in hidden:
            values = values @ layer_weights.T + layer_constants
            root = 1.0 / torch.sqrt(1.0 + values * values)
            self._first.append(root * root * root)
            if slopes is not None:
                slopes = slopes @ layer_weights.T
                self._second.append(-3.0 * values * root * root * self._first[-1] * slopes)
                slopes = slopes * self._first[-1]
                self.slopes.append(_with_constant(slopes, 0.0))
            values = values * root
            self.inputs.append(_with_constant(values, 1.0))
        self.outputs = [values @ weights.T + constants]
        if slopes is not None:
            self.outputs.append(slopes @ weights.T)

    def neurons(self, factors: list[Tensor], chosen: Tensor | slice = EVERY) -> list[list[Tensor]]:
        """How a sum over the outputs changes with what every neuron of every layer adds up.

        ``factors`` holds the factor of every output in that sum, for the chosen contracts. With
        slopes, each layer has a second entry, for the slopes of its neurons.
        """
        result = [factors]
        for index in range(len(self._layers) - 2, -1, -1):
            weights = self._layers[index + 1][0]
            back = [factor @ weights for factor in result[0]]
            bend = self._first[index][chosen]
            first = back[0] * bend
            if len(back) == 1:
                result.insert(0, [first])
            else:
                first = first + back[1] * self._second[index][chosen]
                result.insert(0, [first, back[1] * bend])
        return result

    def add_derivatives(self, rows: Tensor, factors: list[Tensor], chosen: Tensor) -> None:
        """Adds the derivatives of a sum over the outputs in all weights, a row per contract."""
        first = 0
        for layer, neurons in enumerate(self.neurons(factors, chosen)):
            shape = (len(rows), neurons[0].shape[1], self.inputs[layer].shape[1])
            block = rows[:, first : first + shape[1] * shape[2]].view(shape)
            block.addcmul_(neurons[0][:, :, None], self.inputs[layer][chosen][:, None, :])
            if len(neurons) > 1:
                block.addcmul_(neurons[1][:, :, None], self.slopes[layer][chosen][:, None, :])
            first += shape[1] * shape[2]


class SharedCurvature:
    """The sum of products of derivatives, for errors that depend on one evaluation of a network.

    The derivative of an error in the weights of a layer is a product of two vectors: one entry per
    neuron, and the inputs of the layer. All errors share the inputs. The sum over many contracts is
    therefore a single matrix product, between products of neurons and products of inputs. That
    takes far fewer operations than multiplying whole rows of derivatives.
    """

    def __init__(self, widths: tuple[int, ...]) -> None:
        self._sizes = [(outputs, inputs + 1) for inputs, outputs in itertools.pairwise(widths)]
        self._upper = [
            [torch.triu_indices(size, size).unbind() for size in sizes] for sizes in self._sizes
        ]
        self._sums: dict[tuple[int, int], Tensor] = {}

    def add(self, evaluation: Evaluation, factors: list[Tensor]) -> None:
        """Adds the errors whose derivatives in the outputs are ``factors``."""
        each = [evaluation.neurons([factor]) for factor in factors]
        neurons = [
            torch.stack([layers[layer][0] for layers in each], dim=2)
            for layer in range(len(self._sizes))
        ]
        for left, right in itertools.combinations_with_replacement(range(len(self._sizes)), 2):
            pairs = neurons[left] @ neurons[right].transpose(1, 2)
            inputs = evaluation.inputs[left][:, :, None] * evaluation.inputs[right][:, None, :]
            if left == right:
                # Both are symmetric, so a quarter of the work is enough.
                rows, columns = self._upper[left]
                product = pairs[:, rows[0], rows[1]].T @ inputs[:, columns[0], columns[1]]
            else:
                product = pairs.flatten(1).T @ inputs.flatten(1)
            key = (left, right)
            self._sums[key] = self._sums[key] + product if key in self._sums else product

    def merge(self, other: SharedCurvature) -> None:
        for key, product in other._sums.items():
            self._sums[key] += product

    def matrix(self) -> Tensor:
        ends = list(itertools.accumulate((n * i for n, i in self._sizes), initial=0))
        total = torch.zeros(ends[-1], ends[-1], dtype=torch.float64)
        for (left, right), product in self._sums.items():
            (left_neurons, left_inputs), (right_neurons, right_inputs) = (
                self._sizes[left],
                self._sizes[right],
            )
            if left == right:
                for dimension, (size, upper) in enumerate(
                    zip(self._sizes[left], self._upper[left], strict=True)
                ):
                    place = torch.zeros(size, size, dtype=torch.long)
                    place[upper[0], upper[1]] = place[upper[1], upper[0]] = torch.arange(
                        len(upper[0])
                    )
                    product = product.index_select(dimension, place.flatten())
            block = (
                product.view(left_neurons, right_neurons, left_inputs, right_inputs)
                .transpose(1, 2)
                .reshape(left_neurons * left_inputs, right_neurons * right_inputs)
            )
            total[ends[left] : ends[left + 1], ends[right] : ends[right + 1]] = block
            if left != right:
                total[ends[right] : ends[right + 1], ends[left] : ends[left + 1]] = block.T
        return total


class Derivatives:
    """The errors of some contracts, and how they depend on the outputs of the network."""

    def __init__(self, goal: Goal, network: Network, examples: Examples) -> None:
        inputs = network.scale(examples.inputs)
        self._weights = len(network.parameters)
        self.evaluations = [
            Evaluation(network, inputs[:, point], with_slope)
            for point, with_slope in enumerate(goal.with_slope)
        ]
        outputs = [out.requires_grad_() for each in self.evaluations for out in each.outputs]
        errors = goal.errors(outputs, examples)
        # For every error and every evaluation, the derivatives in its outputs. Contracts do not
        # affect each other, so those of a sum over all contracts are those of every contract.
        self.factors: list[list[list[Tensor]]] = []
        for column in range(len(ERRORS)):
            gradients = iter(
                torch.autograd.grad(
                    errors[:, column].sum(),
                    outputs,
                    retain_graph=True,
                    allow_unused=True,
                    materialize_grads=True,
                )
            )
            self.factors.append([[next(gradients) for _ in e.outputs] for e in self.evaluations])

    def rows(self, column: int) -> tuple[Tensor, Tensor]:
        """The derivatives of one error in all weights.

        Returns the places of the contracts whose error depends on the network, and one row for each
        of them. The error of a contract that is exercised now, for example, does not.
        """
        parts = [factor for factors in self.factors[column] for factor in factors]
        chosen = torch.nonzero(torch.cat(parts, dim=1).any(dim=1))[:, 0]
        result = torch.zeros(len(chosen), self._weights, dtype=torch.float64)
        for evaluation, factors in zip(self.evaluations, self.factors[column], strict=True):
            if any(bool(factor.any()) for factor in factors):
                evaluation.add_derivatives(result, [each[chosen] for each in factors], chosen)
        return chosen, result


def add_products(total: Tensor, rows: Tensor) -> None:
    """Adds ``rows.T @ rows``, but only its lower triangle and a little more."""
    size = 512
    for first in range(0, len(total), size):
        columns = slice(first, first + size)
        total[first:, columns].addmm_(rows[:, first:].T, rows[:, columns])


def curvature(goal: Goal, network: Network, examples: Examples) -> Tensor:
    """The Gauss-Newton approximation of the second derivatives of half the loss.

    That is the mean over the contracts of the products of the derivatives of their errors. It is
    symmetric, and only the lower triangle is right.
    """
    vega = ERRORS.index("vega")
    premium = goal.form == "premium"

    def add_up(part: Examples) -> tuple[Tensor, SharedCurvature]:
        torch.set_num_threads(1)  # each thread has a core of its own
        total = torch.zeros((len(network.parameters),) * 2, dtype=torch.float64)
        shared = SharedCurvature(network.widths)
        size = 512
        for first in range(0, len(part), size):
            derivatives = Derivatives(goal, network, part[first : first + size])
            # In a boundary network, only the vega needs more than one evaluation of the network.
            for column in range(len(ERRORS)) if premium else (vega,):
                add_products(total, derivatives.rows(column)[1])
            if not premium:
                factors = [each[0][0] for i, each in enumerate(derivatives.factors) if i != vega]
                shared.add(derivatives.evaluations[0], factors)
        return total, shared

    size = math.ceil(len(examples) / CORES)
    parts = [examples[first : first + size] for first in range(0, len(examples), size)]
    with ThreadPoolExecutor(CORES) as pool:
        (total, shared), *others = pool.map(add_up, parts)
    torch.set_num_threads(CORES)
    for other_total, other_shared in others:
        total += other_total
        shared.merge(other_shared)
    if not premium:
        total += shared.matrix()
    total /= len(examples)
    return total


# --- Training -------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Settings:
    """How to train. The same for every attempt."""

    seconds: float
    adam_steps: int
    adam_contracts: int
    adam_first_rate: float
    adam_last_rate: float
    contracts: int
    trial_contracts: int
    curvature_contracts_per_weight: float
    fewest_curvature_contracts: int
    curvature_memory: float
    first_damping: float
    damping_factor: float
    most_damping_trials: int
    validate_every_adam_steps: int


@dataclass
class State:
    """Everything that a stopped run needs to continue."""

    parameters: Tensor
    generator: Tensor
    damping: float
    mean: Tensor  # of Adam
    square: Tensor
    adam_step: int = 0
    step: int = 0
    seconds: float = 0.0
    best_rmse: float = math.inf
    best_step: str = ""
    best_parameters: Tensor | None = None
    history: list[dict[str, Any]] = field(default_factory=list)


def initial_parameters(form: str, widths: tuple[int, ...], generator: torch.Generator) -> Tensor:
    """Random weights by the rule of Nguyen and Widrow (1990).

    It spreads the bends of the neurons evenly over the range of their inputs. The last layer starts
    small, so that a boundary starts close to its first guess. The value of early exercise starts
    halfway to its upper bound. At zero, the pricer would return the European price, and half of the
    contracts would teach nothing.
    """
    parts = []
    for layer, (inputs, outputs) in enumerate(itertools.pairwise(widths)):
        weights = torch.rand(outputs, inputs, generator=generator, dtype=torch.float64) * 2 - 1
        constants = torch.rand(outputs, generator=generator, dtype=torch.float64) * 2 - 1
        if layer < len(widths) - 2:
            size = 0.7 * outputs ** (1.0 / inputs)
            weights *= size / weights.norm(dim=1, keepdim=True)
            constants *= size
        else:
            weights *= 0.01 / math.sqrt(inputs)
            constants *= 0.01
            if form == "premium":
                constants += 0.5
        parts += [weights.flatten(), constants]
    return torch.cat(parts)


class Trainer:
    def __init__(
        self,
        network: Network,
        goal: Goal,
        settings: Settings,
        examples: Examples,
        validation: Examples,
        validation_contracts: int,
        seed: int,
    ) -> None:
        """``validation_contracts`` also counts the contracts that are never exercised early."""
        self.network = network
        self.goal = goal
        self.settings = settings
        self.examples = examples
        self.validation = validation
        self.validation_contracts = validation_contracts
        self.order = by_neuron(network.widths)
        self._workers: Workers | None = None
        # Not part of the state: after a restart, the mean starts again.
        self._curvature: Tensor | None = None
        self._curvature_steps = 0
        self.generator = torch.Generator().manual_seed(seed)
        parameters = initial_parameters(network.form, network.widths, self.generator)
        self.state = State(
            parameters,
            self.generator.get_state(),
            settings.first_damping,
            torch.zeros_like(parameters),
            torch.zeros_like(parameters),
        )

    def resume(self, state: State) -> None:
        self.state = state
        self.generator.set_state(state.generator)

    # --- Measuring ---

    def _with(self, parameters: Tensor) -> Network:
        return replace(self.network, parameters=parameters)

    def _on_all_cores(self, work: str, parameters: Tensor, rows: Tensor) -> list[np.ndarray]:
        if self._workers is None:
            self._workers = Workers(self)
        return self._workers.run(work, parameters, rows)

    def loss(self, rows: Tensor, parameters: Tensor) -> float:
        """The mean over these contracts of the sum of their squared errors."""
        return float(np.sum(self._on_all_cores("squares", parameters, rows))) / len(rows)

    def loss_and_gradient(self, rows: Tensor) -> tuple[np.ndarray, Tensor]:
        """The mean squared error of every kind, and the gradient of half their sum."""
        found = self._on_all_cores("squares_and_gradient", self.state.parameters, rows)
        total = np.sum(found, axis=0) / len(rows)
        return total[: len(ERRORS)], torch.from_numpy(total[len(ERRORS) :])

    def price_rmse(self, parameters: Tensor) -> float:
        """The error of the price on the validation set, with weights in single precision."""
        stored = parameters.to(torch.float32).to(torch.float64)
        found = self._on_all_cores("price_squares", stored, torch.arange(len(self.validation)))
        return math.sqrt(float(np.sum(found)) / self.validation_contracts)

    # The next three run in the worker processes. They return sums over their rows.

    def squares(self, parameters: Tensor, rows: Tensor) -> np.ndarray:
        total = np.zeros(1)
        with torch.no_grad():
            for part in self.examples.chunks(rows):
                errors = self.goal.errors(self.goal.outputs(self.network, part, parameters), part)
                total += float((errors * errors).sum())
        return total

    def squares_and_gradient(self, parameters: Tensor, rows: Tensor) -> np.ndarray:
        """The squares of every kind of error, and then the gradient of half their sum."""
        total = np.zeros(len(ERRORS) + len(parameters))
        for part in self.examples.chunks(rows):
            weights = parameters.clone().requires_grad_()
            errors = self.goal.errors(self.goal.outputs(self.network, part, weights), part)
            squares = (errors * errors).sum(dim=0)
            (gradient,) = torch.autograd.grad(squares.sum() / 2.0, weights)
            total += torch.cat((squares.detach(), gradient)).numpy()
        return total

    def price_squares(self, parameters: Tensor, rows: Tensor) -> np.ndarray:
        total = np.zeros(1)
        with torch.no_grad():
            for part in self.validation.chunks(rows):
                errors = self.goal.price_errors(self._with(parameters), part)
                total += float((errors * errors).sum())
        return total

    def validate(self, step: str) -> float:
        rmse = self.price_rmse(self.state.parameters)
        if rmse < self.state.best_rmse:
            self.state.best_rmse = rmse
            self.state.best_step = step
            self.state.best_parameters = self.state.parameters.clone()
        return rmse

    # --- Steps ---

    def draw(self, count: int) -> Tensor:
        """The rows of different contracts, chosen at random."""
        count = min(count, len(self.examples))
        return torch.randperm(len(self.examples), generator=self.generator)[:count].clone()

    def adam_step(self) -> None:
        settings, state = self.settings, self.state
        rows = torch.randint(
            len(self.examples), (settings.adam_contracts,), generator=self.generator
        )
        _, gradient = self.loss_and_gradient(rows)
        # The rate falls along half a cosine.
        progress = state.adam_step / settings.adam_steps
        rate = settings.adam_last_rate + (settings.adam_first_rate - settings.adam_last_rate) * (
            0.5 + 0.5 * math.cos(math.pi * progress)
        )
        state.adam_step += 1
        state.mean = 0.9 * state.mean + 0.1 * gradient
        state.square = 0.999 * state.square + 0.001 * gradient * gradient
        mean = state.mean / (1.0 - 0.9**state.adam_step)
        square = state.square / (1.0 - 0.999**state.adam_step)
        state.parameters = state.parameters - rate * mean / (torch.sqrt(square) + 1e-12)

    def _updated_curvature(self, rows: Tensor) -> Tensor:
        """A mean over the last steps. The curvature changes slowly, so each needs few contracts."""
        settings = self.settings
        wanted = int(settings.curvature_contracts_per_weight * len(self.state.parameters))
        wanted = max(wanted, settings.fewest_curvature_contracts)
        network = self._with(self.state.parameters)
        latest = curvature(self.goal, network, self.examples[rows[:wanted]])
        # The first few means count every step the same.
        self._curvature_steps += 1
        share = max(1.0 - settings.curvature_memory, 1.0 / self._curvature_steps)
        if self._curvature is None:
            self._curvature = latest
        else:
            self._curvature.lerp_(latest, share)
        return self._curvature

    def second_order_step(self) -> dict[str, Any]:
        """One Levenberg-Marquardt step on new contracts, with the best damping that is found."""
        settings, state = self.settings, self.state
        rows = self.draw(settings.contracts)
        squares, gradient = self.loss_and_gradient(rows)
        gradient = gradient[self.order]
        matrix = self._updated_curvature(rows).clone()
        # Damping keeps a step small in directions that the errors hardly depend on. The mean of the
        # diagonal protects weights that seem to have no effect at all.
        diagonal = matrix.diagonal().clone()
        scale = diagonal + diagonal.mean()
        rows = rows[: settings.trial_contracts]
        before = self.loss(rows, state.parameters)
        trials: dict[int, tuple[float, Tensor]] = {}

        def loss_with(power: int) -> float:
            if power not in trials:
                damping = state.damping * settings.damping_factor**power
                matrix.diagonal().copy_(diagonal + damping * scale)
                factor, failed = torch.linalg.cholesky_ex(matrix)
                moved = state.parameters.clone()
                loss = math.inf
                if int(failed) == 0:
                    moved[self.order] -= torch.cholesky_solve(gradient[:, None], factor)[:, 0]
                    loss = self.loss(rows, moved)
                trials[power] = (loss if math.isfinite(loss) else math.inf, moved)
            return trials[power][0]

        # Walk towards less damping while that helps, otherwise towards more.
        best = 0
        direction = -1 if loss_with(-1) < loss_with(0) else 1
        while len(trials) < settings.most_damping_trials and (
            loss_with(best + direction) < loss_with(best)
        ):
            best += direction
        after, parameters = trials[best]
        state.damping *= settings.damping_factor**best
        if after < before:
            state.parameters = parameters
        else:
            state.damping *= settings.damping_factor**2
        state.step += 1
        return {
            "loss": before,
            "after": min(after, before),
            "damping": state.damping,
            "trials": len(trials),
            **{
                name: math.sqrt(float(square)) for name, square in zip(ERRORS, squares, strict=True)
            },
        }

    def run(self, report: Callable[[dict[str, Any]], None], save: Callable[[State], None]) -> None:
        """Trains until the time is over. Saves after every report, so a stopped run continues."""
        settings, state = self.settings, self.state
        before = state.seconds
        start = time.monotonic()

        def finish(step: str, line: dict[str, Any]) -> None:
            line = {"step": step, "validation_price_rmse": self.validate(step), **line}
            state.seconds = before + time.monotonic() - start
            line["seconds"] = round(state.seconds, 1)
            state.history.append(line)
            state.generator = self.generator.get_state()
            report(line)
            save(state)

        while state.adam_step < settings.adam_steps and (
            before + time.monotonic() - start < settings.seconds
        ):
            self.adam_step()
            if state.adam_step % settings.validate_every_adam_steps == 0:
                finish(f"adam {state.adam_step}", {})
        while before + time.monotonic() - start < settings.seconds:
            line = self.second_order_step()
            finish(f"second order {state.step}", line)


def new_network(form: str, hidden: tuple[int, ...], examples: Examples) -> Network:
    """A network for these examples, whose inputs set its scale. It has no weights yet."""
    outputs = 1 if form == "premium" else len(CORRECTIONS)
    widths = (examples.inputs.shape[2], *hidden, outputs)
    flat = examples.inputs.flatten(0, 1)
    empty = torch.zeros(weight_count(widths), dtype=torch.float64)
    return Network(form, widths, flat.amin(dim=0), flat.amax(dim=0), empty)

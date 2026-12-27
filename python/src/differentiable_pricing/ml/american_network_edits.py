"""Direct edits of the weights of a trained network (task 10B).

``solve_last_layer`` keeps every hidden neuron and finds the best last layer for all training
contracts at once. ``remove_neurons`` takes out the neurons that the errors need least, and changes
all other weights in the same moment so that they take over (Hassibi and Stork, 1993, for whole
neurons). Both use the curvature of the training loss, so neither searches blindly.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from dataclasses import replace

import numpy as np
import torch
from torch import Tensor

from .american_network import Network
from .american_network_training import (
    ERRORS,
    Derivatives,
    Examples,
    Goal,
    Workers,
    by_neuron,
    curvature,
)

# --- The last layer -------------------------------------------------------------------------------


def last_layer_rows(derivatives: Derivatives, column: int) -> Tensor:
    """The derivatives of one error in the weights of the last layer, one row per contract.

    The weights are ordered by neuron, as in the module for training.
    """
    first, *others = (
        factor[:, :, None] * values[:, None, :]
        for evaluation, factors in zip(
            derivatives.evaluations, derivatives.factors[column], strict=True
        )
        for factor, values in zip(
            factors,
            [each[-1] for each in (evaluation.inputs, evaluation.slopes) if each],
            strict=True,
        )
    )
    for other in others:
        first += other
    return first.flatten(1)


class LastLayer:
    """What the best last layer of a network depends on, added up over many contracts."""

    def __init__(self, goal: Goal, network: Network, examples: Examples) -> None:
        self.goal = goal
        self.network = network
        self.examples = examples
        self.size = (network.widths[-2] + 1) * network.widths[-1]
        # Where its weights are in the model file.
        self.places = by_neuron(network.widths)[-self.size :]
        self._workers = Workers(self)

    def sums(self, parameters: Tensor, rows: Tensor) -> np.ndarray:
        """Runs in the worker processes. The products, the gradient, and the squares, in one row."""
        products = torch.zeros(self.size, self.size, dtype=torch.float64)
        gradient = torch.zeros(self.size, dtype=torch.float64)
        squares = torch.zeros(1, dtype=torch.float64)
        network = replace(self.network, parameters=parameters)
        for part in self.examples.chunks(rows):
            derivatives = Derivatives(self.goal, network, part)
            with torch.no_grad():
                errors = self.goal.errors(self.goal.outputs(network, part, parameters), part)
            for column in range(len(ERRORS)):
                lines = last_layer_rows(derivatives, column)
                products.addmm_(lines.T, lines)
                gradient.addmv_(lines.T, errors[:, column])
            squares += (errors * errors).sum()
        return torch.cat((products.flatten(), gradient, squares)).numpy()

    def measure(self, parameters: Tensor) -> tuple[float, Tensor]:
        """The loss over all contracts, and the change of the last layer that should minimize it."""
        found = self._workers.run("sums", parameters, torch.arange(len(self.examples)))
        total = torch.from_numpy(np.sum(found, axis=0)) / len(self.examples)
        products = total[: self.size * self.size].view(self.size, self.size)
        gradient = total[self.size * self.size : -1]
        # Without this tiny addition, neurons that do almost the same would make it unsolvable.
        products.diagonal().mul_(1.0 + 1e-12)
        products.diagonal().add_(1e-15 * products.diagonal().mean())
        factor = torch.linalg.cholesky(products)
        return float(total[-1]), -torch.cholesky_solve(gradient[:, None], factor)[:, 0]


def solve_last_layer(
    goal: Goal,
    network: Network,
    examples: Examples,
    report: Callable[[dict[str, float]], None] = lambda line: None,
    smallest_gain: float = 1e-6,
    most_rounds: int = 12,
) -> Network:
    """The network with the last layer that gives the lowest loss over all examples.

    The errors are almost straight lines in these weights, so a few rounds are enough. A round that
    does not help is tried again with half the change.
    """
    layer = LastLayer(goal, network, examples)
    best_loss, change = layer.measure(network.parameters)
    best = network.parameters
    report({"round": 0, "loss": best_loss})
    share = 1.0
    for number in range(1, most_rounds + 1):
        moved = best.clone()
        moved[layer.places] += share * change
        loss, next_change = layer.measure(moved)
        report({"round": number, "loss": loss, "share": share})
        if loss < best_loss:
            gain = 1.0 - loss / best_loss
            best_loss, best, change, share = loss, moved, next_change, 1.0
            if gain < smallest_gain:
                break
        else:
            share /= 2.0
            if share < 0.1:
                break
    return replace(network, parameters=best)


# --- Fewer neurons --------------------------------------------------------------------------------


def neuron_places(widths: tuple[int, ...], layer: int, neuron: int) -> tuple[Tensor, Tensor]:
    """Where the weights into and out of a hidden neuron are, with weights ordered by neuron.

    ``layer`` counts the hidden layers from zero.
    """
    starts = list(
        itertools.accumulate(((i + 1) * o for i, o in itertools.pairwise(widths)), initial=0)
    )
    row, next_row = widths[layer] + 1, widths[layer + 1] + 1
    into = starts[layer] + neuron * row + torch.arange(row)
    out = starts[layer + 1] + neuron + torch.arange(widths[layer + 2]) * next_row
    return into, out


class Shrinking:
    """A network that loses one neuron after another.

    Near its trained weights, the loss is a quadratic function whose second derivatives are the
    curvature. So the best values of all other weights without a neuron, and what its removal costs,
    have a closed form. It needs only the inverse of the curvature.
    """

    def __init__(self, network: Network, matrix: Tensor) -> None:
        """``matrix`` is the curvature with the weights ordered by neuron. It must be invertible."""
        self.network = network
        self.widths = network.widths
        self.values = network.parameters[by_neuron(network.widths)].clone()
        self.inverse = torch.cholesky_inverse(torch.linalg.cholesky(matrix))

    def _pull(self, layer: int, neuron: int) -> tuple[float, Tensor, Tensor, Tensor]:
        """What it costs to remove a neuron, and what the change of the other weights needs.

        The weights out of the neuron go to zero. Those into it then have no effect, so they must
        not be used to make up for anything: they stay as they are.
        """
        into, out = neuron_places(self.widths, layer, neuron)
        gone = torch.cat((into, out))
        change = torch.cat((torch.zeros(len(into), dtype=torch.float64), -self.values[out]))
        factor = torch.linalg.cholesky(self.inverse[gone][:, gone])
        pull = torch.cholesky_solve(change[:, None], factor)[:, 0]
        return 0.5 * float(change @ pull), gone, factor, pull

    def cheapest(self, targets: tuple[int, ...]) -> tuple[float, int, int]:
        """The cost, layer, and place of the neuron to remove next, in a layer above its target."""
        return min(
            (self._pull(layer, neuron)[0], layer, neuron)
            for layer, target in enumerate(targets)
            for neuron in range(self.widths[layer + 1])
            if self.widths[layer + 1] > target
        )

    def remove(self, layer: int, neuron: int) -> float:
        """Removes a neuron, lets all others take over, and returns the expected rise of the loss.

        The loss here is half the sum of the squared errors per contract.
        """
        cost, gone, factor, pull = self._pull(layer, neuron)
        moved = self.values + self.inverse[:, gone] @ pull
        kept = torch.ones(len(self.values), dtype=torch.bool)
        kept[gone] = False
        link = self.inverse[kept][:, gone]
        self.inverse = self.inverse[kept][:, kept] - link @ torch.cholesky_solve(link.T, factor)
        self.values = moved[kept]
        widths = list(self.widths)
        widths[layer + 1] -= 1
        self.widths = tuple(widths)
        return cost

    def result(self) -> Network:
        parameters = torch.empty_like(self.values)
        parameters[by_neuron(self.widths)] = self.values
        return replace(self.network, widths=self.widths, parameters=parameters)


def remove_neurons(
    goal: Goal,
    network: Network,
    examples: Examples,
    targets: tuple[int, ...],
    count: int,
    dampings: tuple[float, ...] = (1e-6, 1e-4, 1e-2),
) -> tuple[Network, dict[str, float]]:
    """Removes up to ``count`` neurons, the cheapest first, down to ``targets`` neurons per layer.

    ``examples`` gives the curvature and the loss. The loss is a quadratic function only near the
    trained weights. Damping keeps the other weights from moving too far to make up for a neuron.
    Several values are tried, and the one with the lowest loss wins. Returns the smaller network,
    and the loss before, as expected, and after.
    """
    if len(targets) != len(network.widths) - 2:
        raise ValueError("give the number of neurons to keep for every hidden layer")
    if any(
        not 0 < target <= width for target, width in zip(targets, network.widths[1:-1], strict=True)
    ):
        raise ValueError("a layer cannot keep more neurons than it has, or none")
    matrix = curvature(goal, network, examples)
    diagonal = matrix.diagonal().clone()

    def loss(network: Network) -> float:
        total = 0.0
        with torch.no_grad():
            for part in examples.chunks(torch.arange(len(examples))):
                errors = goal.errors(goal.outputs(network, part, network.parameters), part)
                total += float((errors * errors).sum())
        return total / len(examples)

    found = []
    for damping in dampings:
        matrix.diagonal().copy_(diagonal + damping * (diagonal + diagonal.mean()))
        shrinking = Shrinking(network, matrix)
        cost = 0.0
        for _ in range(min(count, sum(network.widths[1:-1]) - sum(targets))):
            _, layer, neuron = shrinking.cheapest(targets)
            cost += shrinking.remove(layer, neuron)
        smaller = shrinking.result()
        found.append((loss(smaller), damping, cost, smaller))
    after, damping, cost, smaller = min(found, key=lambda each: each[0])
    if not math.isfinite(after):
        raise ValueError("no damping gave a usable network")
    before = loss(network)
    # The curvature belongs to half the loss.
    line = {"before": before, "expected": before + 2.0 * cost, "after": after, "damping": damping}
    return smaller, line

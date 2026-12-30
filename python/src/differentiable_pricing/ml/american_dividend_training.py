"""Training of the small networks for American puts on stocks with cash dividends (task 10C).

Every error is measured after the whole pricer. For the network that corrects the start curve, that
is the C++ code that will serve it. C++ also says how each price and delta changes with each number
that the network returns, and the derivatives of the network itself come from Python.

Every step is a second-order step (Levenberg and Marquardt) on all problems. The search for a step
also takes the bend of the errors into account: that is the geodesic acceleration of Transtrum and
Sethna (2012). It works best for long steps, at the beginning. Then the step is corrected a few
times for the errors at its end, with the same derivatives, as in the method of Shamanskii (1967).
That costs little, because the derivatives take most of the time, and it works best for short steps.
"""

from __future__ import annotations

import math
import mmap
import multiprocessing
import os
import time
import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from multiprocessing.connection import Connection
from typing import Any, Final

import numpy as np
import torch
from torch import Tensor

from .american_dividend_file import as_stored
from .american_dividend_network import (
    POWERS,
    Scales,
    as_seen,
    derivatives,
    network_terms,
)
from .american_dividend_pricer import (
    LATE_TERMS,
    PERIOD_TERMS,
    PERIODS,
    TERMS,
    Pricer,
    problems_of,
)

BATCH: Final = 64  # problems whose derivatives are in memory at the same time
# The errors of one problem mostly change together. Directions that add less than this to its
# curvature, relative to the largest one, are left out. About a third of them are left.
SMALLEST_DIRECTION: Final = 1e-7
MOST_DAMPING: Final = 1e3  # with more, a step changes nothing
# Prices are in single precision. With 10,000 problems, their rounding changes the loss by a few
# times this part of it. With 200,000, it is less than this.
ROUNDING: Final = 1e-5
DIRECTIONS: Final = 4096  # so many are added to a curvature at once, because that is faster


# --- Problems and goal ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Examples:
    """Problems with their labels: the price and delta of a put at each of its spots."""

    problems: np.ndarray
    spots: np.ndarray
    price: np.ndarray
    delta: np.ndarray

    @property
    def held(self) -> np.ndarray:
        """Which puts are worth more than what they pay if someone exercises them right now."""
        return self.delta > -1.0

    def __len__(self) -> int:
        return len(self.problems)

    def __getitem__(self, rows: np.ndarray | slice) -> Examples:
        return Examples(
            *(each[rows] for each in (self.problems, self.spots, self.price, self.delta))
        )


def examples_of(rows: np.ndarray) -> Examples:
    """Rows of the dataset."""
    return Examples(
        problems_of(rows), *(np.array(rows[name]) for name in ("spot", "price", "delta"))
    )


@dataclass(frozen=True)
class Goal:
    """What training makes small.

    A problem counts with the mean square of its errors in price and delta, each divided by its
    limit. A few problems have much larger errors than all others, because no boundary of our form
    fits them well. They would decide where the network goes. So with a mean square of s, a problem
    counts as size^2 log(1 + s / size^2), where ``outlier`` is the size. That is s for small errors,
    and much less for large ones.
    """

    price: float  # the limit for the error of a price, which is divided by the spot
    delta: float
    outlier: float

    def errors(self, values: np.ndarray, examples: Examples) -> np.ndarray:
        """Prices and deltas as (problems, 2, spots) become errors in units of their limits."""
        price = (values[:, 0] - examples.price) / (self.price * examples.spots)
        return np.stack((price, (values[:, 1] - examples.delta) / self.delta), 1)

    def losses(self, errors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """What each problem counts, and how fast that grows with its mean square."""
        square, size = np.mean(errors**2, (1, 2)), self.outlier**2
        return size * np.log1p(square / size), 1.0 / (1.0 + square / size)


@dataclass(frozen=True)
class Settings:
    """How to train. The same for every attempt."""

    seconds: float
    # A number that the network returns rises by this much to see what changes.
    reaction_step: float
    first_damping: float
    damping_factor: float
    most_damping_trials: int
    # The bend of the errors is measured this far along the step. If it would change the step by
    # more than the second number times its size, it is not used.
    bend_step: float
    most_bend: float
    # So many times at most, a step is corrected for the errors at its end.
    most_corrections: int
    # The training ends early if this many steps lowered the loss by less than this part of it.
    patience: int
    least_progress: float


# --- Processes ------------------------------------------------------------------------------------


def shared_zeros(*shape: int) -> np.ndarray:
    """Zeros that this process shares with all processes that it starts later."""
    return np.frombuffer(mmap.mmap(-1, 8 * math.prod(shape)), np.float64).reshape(shape)


class Workers:
    """One process for each core. Each keeps an object of its own and calls its methods.

    They are copies of this process, so everything it has in memory is there from the start.
    """

    def __init__(self, count: int, make: Callable[[int], object]) -> None:
        context = multiprocessing.get_context("fork")
        self._pipes: list[Connection] = []
        for index in range(count):
            here, there = context.Pipe()
            self._pipes.append(here)
            worker = context.Process(target=self._serve, args=(make, index, there), daemon=True)
            with warnings.catch_warnings():
                # Python warns about the threads of this process. They belong to Torch, and a worker
                # uses only one.
                warnings.simplefilter("ignore", DeprecationWarning)
                worker.start()
            there.close()

    def _serve(self, make: Callable[[int], object], index: int, pipe: Connection) -> None:
        # If a worker kept these open, no other worker would notice the end of the main process.
        for other in self._pipes:
            other.close()
        torch.set_num_threads(1)
        owner = make(index)
        while True:
            try:
                work, arguments = pipe.recv()
            except EOFError:
                return
            pipe.send(getattr(owner, work)(*arguments))

    def run(self, work: str, *arguments: Any) -> list[Any]:
        """What this method returns for each worker."""
        for pipe in self._pipes:
            pipe.send((work, arguments))
        try:
            return [pipe.recv() for pipe in self._pipes]
        except EOFError:
            raise RuntimeError("a worker process failed, and its message is above") from None

    def close(self) -> None:
        for pipe in self._pipes:
            pipe.close()


# --- The share of a worker ------------------------------------------------------------------------


class Share(ABC):
    """The problems of one worker, and what it keeps between two calls.

    There is a class for each kind of network, which says how the errors depend on the weights. All
    sums are over the problems of this worker.

    Delta jumps where a put changes from being held to being exercised right now, even if its price
    is almost right. A jump can keep every step of the training from being worth it. So training
    looks at puts close to today's boundary in its own way:

    - If the label holds a put, the network holds it as well, even if its boundary is too high.
      Otherwise the put would also teach it nothing, because its price would not depend on the
      weights. This never makes an error of a price smaller.
    - If the label exercises a put, only its price counts, and not its delta.

    Where a put should wait for the first ex-date, the pricer knows its price almost without the
    network, and corrects its own (cpp/fast/src/dividend_waiting.hpp). Training leaves that out.
    Otherwise such a put would hardly teach the network anything, or even the opposite of what is
    right.

    ``validation_values`` are those of the pricer, without any of this. So the errors on the
    validation set, which every step reports, also show what these rules hide.
    """

    def __init__(
        self,
        goal: Goal,
        settings: Settings,
        examples: Examples,
        validation: Examples,
        curvatures: np.ndarray,
        index: int,
    ) -> None:
        """``validation`` is this worker's part of the validation set.

        ``curvatures`` is shared by all processes. It has one matrix for each worker, and then their
        sum.
        """
        self.goal = goal
        self.settings = settings
        self.examples = examples
        self.validation = validation
        self._curvatures = curvatures
        self._index = index
        # At the weights of the last `begin`: the errors, and how much each one counts.
        self._errors = np.empty(0)
        self._factors = np.empty(0)

    def errors_of(self, values: np.ndarray) -> np.ndarray:
        """The errors that count, from prices and deltas as (problems, 2, spots)."""
        errors = self.goal.errors(values, self.examples)
        errors[:, 1] *= self.examples.held
        return errors

    @abstractmethod
    def errors(self, weights: np.ndarray) -> np.ndarray:
        """The error of every price and delta, as (problems, 2, spots)."""

    @abstractmethod
    def prepare(self, weights: np.ndarray) -> np.ndarray:
        """The same. It also keeps what the next two need at these weights."""

    @abstractmethod
    def derivatives(self, rows: np.ndarray) -> np.ndarray:
        """How the errors of some problems depend on the weights: (problems, errors, weights)."""

    @abstractmethod
    def pull(self, numbers: np.ndarray) -> np.ndarray:
        """The sum over all errors of the derivative times the number: (weights,)."""

    @abstractmethod
    def validation_values(self, weights: np.ndarray) -> np.ndarray:
        """Prices and deltas of the validation set, with the weights as a model file has them."""

    # --- What the main process calls ---

    def begin(self, weights: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        """The loss, the sums of squared errors in price and delta, and half the loss's gradient."""
        self._errors = self.prepare(weights)
        loss, self._factors, gradient = self._add_up(self._errors)
        return loss, np.sum(self._errors**2, (0, 2)), gradient

    def look(self, weights: np.ndarray) -> tuple[float, np.ndarray]:
        """The loss, and half its gradient if the derivatives were those of the last `begin`."""
        loss, _, gradient = self._add_up(self.errors(weights))
        return loss, gradient

    def _add_up(self, errors: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        """The loss, how much each error counts, and half the gradient of the loss."""
        losses, growth = self.goal.losses(errors)
        factors = np.broadcast_to(growth[:, None, None] / errors[0].size, errors.shape)
        return float(losses.sum()), factors, self.pull(factors * errors)

    def bend(self, weights: np.ndarray, step: np.ndarray) -> np.ndarray:
        """The second derivative of the errors along the step, pulled back to the weights."""
        far = self.settings.bend_step
        around = self.errors(weights + far * step) + self.errors(weights - far * step)
        return self.pull(self._factors * (around - 2.0 * self._errors) / far**2)

    def curvature(self) -> None:
        """The second derivatives of half the loss, if the errors were straight lines."""
        total = self._curvatures[self._index]
        total[:] = 0.0
        waiting: list[np.ndarray] = []

        def add_waiting() -> None:
            together = np.concatenate(waiting)
            total[:] += together.T @ together
            waiting.clear()

        for start in range(0, len(self.examples), BATCH):
            rows = np.arange(start, min(start + BATCH, len(self.examples)))
            found = self.derivatives(rows)
            found *= np.sqrt(self._factors[rows].reshape(len(rows), -1, 1))
            sizes, directions = np.linalg.eigh(found @ found.transpose(0, 2, 1))
            matters = sizes > SMALLEST_DIRECTION * sizes[:, -1:]
            matters &= sizes > 0.0  # a put that is exercised has no derivatives
            waiting.append((directions.transpose(0, 2, 1) @ found)[matters])
            if sum(map(len, waiting)) >= DIRECTIONS:
                add_waiting()
        if waiting:
            add_waiting()

    def add_curvatures(self) -> None:
        """Adds up some rows of the matrices of all workers. Together, the workers do all rows."""
        *own, total = self._curvatures
        rows = np.array_split(np.arange(len(total)), len(own))[self._index]
        if len(rows) > 0:
            some = slice(rows[0], rows[-1] + 1)
            total[some] = sum(each[some] for each in own)

    def validate(self, weights: np.ndarray) -> np.ndarray:
        """The sums of squared errors in price and delta on the validation set."""
        errors = self.goal.errors(self.validation_values(weights), self.validation)
        return np.sum(errors**2, (0, 2))


class CorrectionShare(Share):
    """For the network that corrects the start curve (american_dividend_network.py)."""

    def __init__(self, pricer: Pricer, width: int, scales: Scales, *common: Any) -> None:
        super().__init__(*common)
        self.pricer = pricer
        self.width = width
        self.scales = scales
        # Problems with a similar number of periods are neighbours, so a batch has few empty ones.
        inputs = pricer.inputs(self.examples.problems)
        last = np.where(inputs.used.any(1), PERIODS - np.argmax(inputs.used[:, ::-1], 1), 0)
        order = np.argsort(last, kind="stable")
        self.examples = self.examples[order]
        self._seen = scales.apply(as_seen(inputs)[torch.from_numpy(order)])
        self._validation_seen = as_seen(pricer.inputs(self.validation.problems))
        self._weights = torch.empty(0)
        self._reactions = np.empty(0)

    def _terms(self, weights: np.ndarray) -> np.ndarray:
        late, periods = network_terms(torch.from_numpy(weights), self.width, self._seen)
        return _as_terms(late, periods @ POWERS.T)

    def errors(self, weights: np.ndarray) -> np.ndarray:
        examples = self.examples
        return self.errors_of(
            self.pricer.prices(
                examples.problems, examples.spots, self._terms(weights), examples.held
            )
        )

    def prepare(self, weights: np.ndarray) -> np.ndarray:
        examples = self.examples
        self._weights = torch.from_numpy(weights)
        values, self._reactions = self.pricer.reactions(
            *(examples.problems, examples.spots, self._terms(weights)),
            *(self.settings.reaction_step, examples.held),
        )
        self._reactions[:, 0] /= (self.goal.price * examples.spots[..., None]).astype(np.float32)
        self._reactions[:, 1] *= (examples.held[..., None] / self.goal.delta).astype(np.float32)
        return self.errors_of(values)

    def _from_reactions(self, rows: np.ndarray, reactions: np.ndarray) -> Tensor:
        """The derivatives of some numbers for the weights, from those for the terms."""
        seen = self._seen[torch.from_numpy(rows)]
        count = seen.used.shape[1]
        by_terms = torch.from_numpy(reactions.astype(np.float64))
        by_late, by_periods = by_terms.split([LATE_TERMS, PERIODS * PERIOD_TERMS], 2)
        by_periods = by_periods.unflatten(2, (PERIODS, PERIOD_TERMS))[:, :, :count] @ POWERS
        return derivatives(self._weights, self.width, seen, by_late, by_periods)

    def derivatives(self, rows: np.ndarray) -> np.ndarray:
        reactions = self._reactions[rows].reshape(len(rows), -1, TERMS)
        return self._from_reactions(rows, reactions).numpy()

    def pull(self, numbers: np.ndarray) -> np.ndarray:
        total = np.zeros(len(self._weights))
        for start in range(0, len(self.examples), BATCH):
            rows = np.arange(start, min(start + BATCH, len(self.examples)))
            # One number for each term of a problem is enough.
            reactions = np.einsum("pes,pest->pt", numbers[rows], self._reactions[rows])
            total += self._from_reactions(rows, reactions[:, None]).sum((0, 1)).numpy()
        return total

    def validation_values(self, weights: np.ndarray) -> np.ndarray:
        stored = as_stored(self.scales.to_file(torch.from_numpy(weights), self.width))
        terms = _as_terms(*network_terms(stored, self.width, self._validation_seen))
        return self.pricer.prices(self.validation.problems, self.validation.spots, terms)


def _as_terms(late: Tensor, periods: Tensor) -> np.ndarray:
    """The terms of a network in the form that the pricer takes, with every period."""
    terms = np.zeros((len(late), TERMS))
    terms[:, :LATE_TERMS] = late.numpy()
    of_periods = periods.flatten(1).numpy()
    terms[:, LATE_TERMS : LATE_TERMS + of_periods.shape[1]] = of_periods
    return terms


# --- Training -------------------------------------------------------------------------------------


@dataclass
class State:
    """Everything that a stopped run needs to continue."""

    weights: Tensor
    damping: float
    step: int = 0
    seconds: float = 0.0
    best_rmse: float = math.inf  # of the price on the validation set
    best_step: int = 0
    best_weights: Tensor | None = None
    history: list[dict[str, Any]] = field(default_factory=list)  # one line for each step
    code: str = ""  # what identifies the code that measured the numbers above
    since: int = 0  # the first line of the history that comes from this code
    idle: int = 0  # so many steps in a row have brought nothing that rounding errors cannot explain


class Trainer:
    """Trains until there is a reason to stop. ``run`` does everything."""

    def __init__(
        self,
        first_weights: Tensor,
        make_share: Callable[..., Share],
        goal: Goal,
        settings: Settings,
        examples: Examples,
        validation: Examples,
        cores: int | None = None,
        penalty: Tensor | None = None,
    ) -> None:
        """``make_share`` gets the arguments of ``Share`` and runs in the worker processes.

        ``penalty`` says what the square of each weight adds to the loss.
        """
        self.goal = goal
        self.settings = settings
        self.state = State(first_weights, settings.first_damping)
        self.cores = cores or len(os.sched_getaffinity(0))
        self._counts = np.array([examples.price.size, validation.price.size])
        self._problems = len(examples)
        self._weights = len(first_weights)
        self._penalty = torch.zeros_like(first_weights) if penalty is None else penalty
        self._curvatures = shared_zeros(self.cores + 1, self._weights, self._weights)

        def make(index: int) -> Share:
            own, own_validation = (
                each[np.arange(index, len(each), self.cores)] for each in (examples, validation)
            )
            return make_share(goal, settings, own, own_validation, self._curvatures, index)

        self._workers = Workers(self.cores, make)

    def close(self) -> None:
        self._workers.close()

    def _add_up(self, weights: Tensor, found: list[Any]) -> tuple[float, Tensor]:
        """The loss and half its gradient, from the first and the last number of each worker."""
        loss = sum(each[0] for each in found) / self._problems
        gradient = torch.from_numpy(sum(each[-1] for each in found) / self._problems)
        pulled = self._penalty * weights
        return loss + float((pulled * weights).sum()), gradient + pulled

    def look(self, weights: Tensor) -> tuple[float, Tensor]:
        """The loss, and half its gradient if the derivatives were those of the last step."""
        loss, gradient = self._add_up(weights, self._workers.run("look", weights.numpy()))
        return (loss if math.isfinite(loss) else math.inf), gradient

    def validate(self, weights: Tensor) -> tuple[float, float]:
        """The RMSE of price and delta on the validation set, for the weights of a model file."""
        squares = sum(self._workers.run("validate", weights.numpy())) / self._counts[1]
        price, delta = np.sqrt(squares)
        return float(price * self.goal.price), float(delta * self.goal.delta)

    def step(self) -> dict[str, Any]:
        """One step with the best damping that is found."""
        settings, state = self.settings, self.state
        here = state.weights
        if state.idle == 1:
            # With much damping, a step gains so little that rounding errors hide it, and the walk
            # below gets lost. So it starts anew once.
            state.damping = settings.first_damping
        found = self._workers.run("begin", here.numpy())
        before, gradient = self._add_up(here, found)
        price, delta = np.sqrt(sum(each[1] for each in found) / self._counts[0])
        self._workers.run("curvature")
        self._workers.run("add_curvatures")
        curvature = torch.from_numpy(self._curvatures[-1]) / self._problems
        curvature.diagonal().add_(self._penalty)
        # Damping keeps a step small in directions that the errors hardly depend on. The mean of the
        # diagonal protects weights that seem to have no effect at all.
        diagonal = curvature.diagonal().clone()
        scale = diagonal + 1e-3 * diagonal.mean()
        trials: dict[int, tuple[float, Tensor, int]] = {}

        def try_damping(power: int) -> tuple[float, Tensor, int]:
            """The lowest loss with this damping, its weights, and after how many corrections."""
            damping = state.damping * settings.damping_factor**power * scale
            damped = curvature.clone()
            damped.diagonal().copy_(diagonal + damping)
            factor, failed = torch.linalg.cholesky_ex(damped)
            if int(failed) != 0:
                return math.inf, here, 0

            def solve(right: Tensor) -> Tensor:
                return -torch.cholesky_solve(right[:, None], factor)[:, 0]

            step = solve(gradient)
            loss, slope = self.look(here + step)
            bend = sum(self._workers.run("bend", here.numpy(), step.numpy())) / self._problems
            correction = 0.5 * solve(torch.from_numpy(bend))
            sizes = [float((each * each * scale).sum()) for each in (correction, step)]
            if math.sqrt(sizes[0]) <= settings.most_bend * math.sqrt(sizes[1]):
                # In a short step, the bend is mostly rounding errors, so it does not always help.
                bent, its_slope = self.look(here + step + correction)
                if bent < loss:
                    loss, slope, step = bent, its_slope, step + correction
            lowest = (loss, here + step, 0)
            for corrections in range(1, settings.most_corrections + 1):
                # The same step again, but from the errors that are really found at its end.
                step = step + solve(slope + damping * step)
                loss, slope = self.look(here + step)
                if not loss < lowest[0]:
                    break
                lowest = (loss, here + step, corrections)
            return lowest

        def loss_with(power: int) -> float:
            if power not in trials:
                trials[power] = try_damping(power)
            return trials[power][0]

        # Walk towards less damping while the loss does not rise, otherwise towards more. If it is
        # higher than before, only more damping surely helps: it makes the step shorter and turns it
        # downhill. Two losses are the same if only rounding tells them apart.
        rounding = ROUNDING * before
        best = 0
        direction = -1 if loss_with(-1) <= min(loss_with(0), before) + rounding else 1
        while len(trials) < settings.most_damping_trials and (
            loss_with(best - 1) <= min(loss_with(best), before) + rounding
            if direction < 0
            else loss_with(best + 1) < loss_with(best) - rounding
            or loss_with(best) > before + rounding
        ):
            best += direction
        after, moved, corrections = trials[best]
        state.damping = min(state.damping * settings.damping_factor**best, MOST_DAMPING)
        accepted = after <= before + rounding
        state.idle = 0 if after < before - rounding else state.idle + 1
        if accepted:
            state.weights = moved
        else:
            after = before
        state.step += 1
        return {
            "loss": before,
            "after": after,
            "accepted": accepted,
            "damping": state.damping,
            "trials": len(trials),
            "corrections": corrections,
            "price_rmse": float(price * self.goal.price),
            "delta_rmse": float(delta * self.goal.delta),
        }

    def continue_from(self, state: State, code: str) -> None:
        """Goes on from a saved state.

        If other code has saved it, its errors say nothing about this code. Then its weights are
        measured again, and its progress so far does not count. The search for the damping starts
        anew, too. The time that it used still counts.
        """
        self.state = state
        if state.code == code:
            return
        found = [(state.step, state.weights)]
        if state.best_weights is not None:
            found.append((state.best_step, state.best_weights))
        state.best_rmse, state.best_step, state.best_weights = math.inf, 0, None
        for step, weights in found:
            self._keep_if_best(self.validate(weights)[0], step, weights)
        state.code, state.since = code, len(state.history)
        state.damping, state.idle = self.settings.first_damping, 0

    def _keep_if_best(self, price_rmse: float, step: int, weights: Tensor) -> None:
        state = self.state
        if price_rmse < state.best_rmse:
            state.best_rmse, state.best_step = price_rmse, step
            state.best_weights = weights.clone()

    def reason_to_stop(self) -> str | None:
        settings, lines = self.settings, self.state.history[self.state.since :]
        if self.state.seconds >= settings.seconds:
            return "the time was over"
        # Without a change and with the most damping, every further step would be the same.
        if len(lines) > 1 and not any(
            line["accepted"] or line["damping"] < MOST_DAMPING for line in lines[-2:]
        ):
            return "no step lowered the loss any more"
        losses = [line["after"] for line in lines[-1 - settings.patience :]]
        if (
            len(losses) > settings.patience
            and losses[-1] > (1.0 - settings.least_progress) * losses[0]
        ):
            return f"{settings.patience} steps lowered the loss by less than the least progress"
        return None

    def run(self, report: Callable[[dict[str, Any]], None], save: Callable[[State], None]) -> str:
        """Trains until the end, and says why it ended.

        Saves after every step, so a stopped run continues.
        """
        state = self.state
        before, start = state.seconds, time.monotonic()
        while (reason := self.reason_to_stop()) is None:
            line = self.step()
            price, delta = self.validate(state.weights)
            self._keep_if_best(price, state.step, state.weights)
            state.seconds = before + time.monotonic() - start
            line = {
                "step": state.step,
                "validation_price_rmse": price,
                "validation_delta_rmse": delta,
                **line,
                "seconds": round(state.seconds, 1),
            }
            state.history.append(line)
            report(line)
            save(state)
        return reason

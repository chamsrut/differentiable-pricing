#!/usr/bin/env python3
"""Summarize the results of task 10B, freeze them, or check the frozen copy.

    python3 scripts/freeze_american_network_results.py --draft FOLDER
    python3 scripts/freeze_american_network_results.py --freeze
    python3 scripts/freeze_american_network_results.py --check

Everything comes from committed files: the record of task 10B, the speed comparison behind the
choice, the same comparison on another machine, the report of the final evaluation, and the chosen
model. --draft writes the summary and the chart to another folder, for a review. It also works
before the final evaluation. --freeze writes them to docs/. Use it only after a human has reviewed a
draft. --check makes both again and compares, and CI runs it once they are frozen. Nothing is
measured, and no dataset is read.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, Final

from freeze_american_baselines_results import GRID, INK, MUTED, SURFACE, line, text
from generate_american_dataset import ROOT, digest, write

CONFIG: Final = "configs/american_network_v1.toml"
RECORD: Final = "docs/american-network-attempts.jsonl"
SPEED: Final = "docs/american-network-speed.json"
SPEED_ELSEWHERE: Final = "docs/american-network-speed-elsewhere.json"
FINAL: Final = "docs/american-network-final-evaluation.json"
MODEL: Final = "cpp/fast/models/american-network-v1"
TABLE_INSIDE: Final = "table inside the design"  # its name in the speed comparison
RESULTS: Final = "docs/results/american_network_results_v1.json"
CHART: Final = "docs/figures/american_network_error_time.svg"

GATES: Final = range(1, 8)  # gate 8 is CI
# The roadmap's own limits, which are looser: the price RMSE, and nanoseconds per price.
ROADMAP_LIMITS: Final = {"price_rmse": 3e-5, "ns": 3000.0}
FIXED_ERRORS: Final = (1e-4, 1e-5, 3e-6, 1e-6)  # the plan allows the network 3e-6


def compact_json(report: Mapping[str, Any]) -> bytes:
    """JSON with one line for each value, or for each entry of a list of objects."""
    parts = []
    for name, value in report.items():
        if isinstance(value, list) and value and isinstance(value[0], Mapping):
            lines = ",\n".join("    " + json.dumps(entry, allow_nan=False) for entry in value)
            parts.append(f"  {json.dumps(name)}: [\n{lines}\n  ]")
        else:
            parts.append(f"  {json.dumps(name)}: {json.dumps(value, allow_nan=False)}")
    return ("{\n" + ",\n".join(parts) + "\n}\n").encode()


# --- Summary --------------------------------------------------------------------------------------


class Sources:
    """The committed files, as they are now."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.digests: dict[str, str] = {}
        self._read(CONFIG)
        self.record = [json.loads(line) for line in self._read(RECORD).splitlines()]
        self.speed = json.loads(self._read(SPEED))
        self.model_sha256 = digest(self._read(f"{MODEL}/manifest.txt"))
        self.elsewhere = self._read_if_there(SPEED_ELSEWHERE)
        self.final = self._read_if_there(FINAL)

    def _read(self, name: str) -> bytes:
        content = (self.root / name).read_bytes()
        self.digests[name] = digest(content)
        return content

    def _read_if_there(self, name: str) -> dict[str, Any] | None:
        return json.loads(self._read(name)) if (self.root / name).exists() else None

    def entries(self, event: str, **values: Any) -> list[dict[str, Any]]:
        return [
            entry
            for entry in self.record
            if entry["event"] == event and all(entry.get(name) == values[name] for name in values)
        ]

    def gate(self, gate: int, model_sha256: str) -> dict[str, Any] | None:
        """The last result of a gate for this model."""
        about = {} if gate == 1 else {"model_sha256": model_sha256}
        found = self.entries("gate", gate=gate, **about)
        return found[-1] if found else None


def mix_ups(sources: Sources) -> list[str]:
    """Signs that the committed files do not belong together."""
    found = []
    choices = sources.entries("choice")
    if len(choices) != 1 or choices[0]["model_sha256"] != sources.model_sha256:
        found.append("the committed model is not the chosen one")
    speed = sources.gate(4, sources.model_sha256)
    if speed is None or speed["comparison_sha256"] != sources.digests[SPEED]:
        found.append("the speed comparison is not the one behind the choice")
    if any(
        entry["config_sha256"] != sources.digests[CONFIG]
        for entry in sources.record
        if "config_sha256" in entry
    ):
        found.append("something was measured with another configuration")
    if sources.elsewhere is not None:
        about = [
            (
                speed["config_sha256"],
                speed["contracts"],
                [network["attempt"] for network in speed["networks"]],
            )
            for speed in (sources.speed, sources.elsewhere)
        ]
        if about[0] != about[1]:
            found.append("the comparison on another machine is about something else")
    if sources.final is not None:
        end = sources.entries("final_finished")
        if len(end) != 1 or end[0]["report_sha256"] != sources.digests[FINAL]:
            found.append("the report of the final evaluation is not the recorded one")
        if sources.final["model_sha256"] != sources.model_sha256:
            found.append("the final evaluation is about another model")
    return found


def attempts(sources: Sources) -> list[dict[str, Any]]:
    """One line for each attempt, with the last result of every gate that it reached."""
    lines = []
    for number in sorted({entry["attempt"] for entry in sources.entries("attempt_started")}):
        start = sources.entries("attempt_started", attempt=number)[0]
        found = {name: start[name] for name in ("attempt", "kind", "form", "hidden", "reason")}
        ends = sources.entries("attempt_finished", attempt=number)
        if not ends:
            lines.append({**found, "finished": False})
            continue
        end = ends[-1]
        found |= {name: end[name] for name in ("weights", "seconds", "model_sha256")}
        accuracy, speed, shape = (sources.gate(gate, end["model_sha256"]) for gate in (3, 4, 5))
        if accuracy is not None:
            found["errors"] = {
                place: {name: check["value"] for name, check in checks.items()}
                for place, checks in accuracy["checks"].items()
            }
            found["accurate"] = accuracy["passed"]
        if speed is not None:
            found["ns"] = speed["checks"]["random: ns for one price"]["value"]
            found["fast"] = speed["passed"]
        if shape is not None:
            found["right_shape"] = shape["passed"]
        lines.append(found)
    return lines


def weight_edits(sources: Sources) -> list[dict[str, Any]]:
    """Each edit beside ordinary training with the same data and time, on new contracts."""
    lines = []
    for end in sources.entries("attempt_finished"):
        if "scores" in end:
            start = sources.entries("attempt_started", attempt=end["attempt"])[0]
            edited, trained = (
                end["scores"][name]["all"]["price_rmse"] for name in ("edited", "trained")
            )
            lines.append(
                {
                    **{name: start[name] for name in ("attempt", "edit", "parent", "rival")},
                    "seconds": end["seconds_of_the_edit"],
                    "scores": end["scores"],
                    "better_than_training": edited < trained,
                }
            )
    return lines


def exponent(points: Iterable[tuple[float, float]]) -> float:
    """The power p in time ~ (1 / error) ** p, by least squares on logarithms."""
    # Not sum(): since Python 3.12 it rounds differently, and --check compares every digit.
    logs = [(math.log(error), math.log(ns)) for error, ns in points]
    middle = [math.fsum(values) / len(logs) for values in zip(*logs, strict=True)]
    spread = math.fsum((error - middle[0]) ** 2 for error, _ in logs)
    return -math.fsum((error - middle[0]) * (ns - middle[1]) for error, ns in logs) / spread


def price_and_time(pricer: Mapping[str, Any]) -> tuple[float, float]:
    """The price RMSE of a pricer, and its nanoseconds for one price, on random contracts."""
    return (
        pricer["errors"]["random"]["price"]["rmse"],
        pricer["times"]["random"]["one_price_ns"]["median"],
    )


def front(points: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
    """The settings, as time and error, that no faster one beats. The fastest comes first."""
    found: list[tuple[float, float]] = []
    for time, error in sorted(points):
        if not found or error < found[-1][1]:
            found.append((time, error))
    return found


def complexity(speed: Mapping[str, Any]) -> list[dict[str, Any]]:
    """What a smaller error costs, for every method with at least four settings worth using.

    A setting that is slower and less accurate than another one says nothing about the method, and
    neither do settings with almost the same error. The settings of the improved ALO come from the
    whole search, with the quick times of that search.
    """
    methods: dict[str, list[tuple[float, float]]] = {
        "Improved ALO": [
            (line["quick_ns"]["one_price_ns"], line["rmse"]["random"][0])
            for line in speed["alo_search"]
        ]
    }
    for pricer in speed["pricers"]:
        if pricer["method"] not in ("Network", "Improved ALO"):
            error, ns = price_and_time(pricer)
            methods.setdefault(pricer["method"], []).append((ns, error))
    found = []
    for method, points in methods.items():
        useful = front(points)
        if len(useful) >= 4 and useful[0][1] >= 4.0 * useful[-1][1]:
            power = exponent((error, ns) for ns, error in useful)
            found.append(
                {
                    "method": method,
                    "settings": len(useful),
                    "errors_from_to": [useful[0][1], useful[-1][1]],
                    "exponent": power,
                    "half_the_error_costs_times": 2.0**power,
                }
            )
    return found


def at_fixed_errors(speed: Mapping[str, Any], network: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The fastest setting of every other method whose price RMSE is at most a given number.

    Gate 4 compares settings that are at least as accurate as the network. Where a larger error is
    good enough, a method like ALO has faster settings, and the network's lead is smaller.
    """
    own_error, own_ns = price_and_time(network)
    found = []
    for limit in FIXED_ERRORS:
        good = sorted(
            (ns, pricer["method"], pricer["setting"])
            for pricer in speed["pricers"]
            for error, ns in [price_and_time(pricer)]
            if pricer["method"] != "Network" and error <= limit
        )
        fastest: dict[str, dict[str, Any]] = {}
        for ns, method, setting in good:
            about = {"setting": setting, "ns": ns, "times_the_network": ns / own_ns}
            fastest.setdefault(method, about)
        found.append(
            {"price_rmse_at_most": limit, "network_too": own_error <= limit, "fastest": fastest}
        )
    return found


def about_speed(speed: Mapping[str, Any], attempt: int) -> dict[str, Any]:
    """A machine, and what a comparison on it says about one network."""
    network = next(line for line in speed["networks"] if line["attempt"] == attempt)
    pricers = {(pricer["method"], pricer["setting"]): pricer for pricer in speed["pricers"]}
    own = ("Network", f"attempt {attempt}")
    rivals = [network["rivals"]["random: price"][name] for name in ("ALO", TABLE_INSIDE)]
    same_accuracy = [own, *((rival["method"], rival["setting"]) for rival in rivals if rival)]
    return {
        "machine": {"cpu": speed["cpu"], "cores": speed["cores"], **speed["machine"]},
        "network": pricers[own],
        "rivals": network["rivals"],
        # The puts of such a chain share one boundary, and the calls another. ALO finds only two.
        "ns_per_price_on_chains_with_one_volatility": {
            f"{method} {setting}": pricers[method, setting]["times"]["chains"]["batch_price_ns"][
                "median"
            ]
            for method, setting in same_accuracy
        },
        "tables_as_good": network["tables_as_good"],
        "outside_the_trained_range": network["outside_the_trained_range"],
        "all_cores": speed["all_cores"],
    }


def summarize(sources: Sources) -> dict[str, Any]:
    choice = sources.entries("choice")[0]
    number, model = choice["attempt"], choice["model_sha256"]
    gates = []
    for gate in GATES:
        result = sources.gate(gate, model)
        if result is not None:
            about = {} if gate == 1 else {"model_sha256": model}
            times = len(sources.entries("gate", gate=gate, **about))
            found = {name: result[name] for name in ("gate", "passed", "utc", "commit", "checks")}
            gates.append({**found, "times_measured": times})
    passed = [line["gate"] for line in gates if line["passed"]]
    speed = about_speed(sources.speed, number)
    error, ns = price_and_time(speed["network"])
    return {
        "sources": sources.digests,
        "outcome": (
            "not finished" if sources.final is None else "go" if passed == list(GATES) else "no-go"
        ),
        "chosen": {"attempt": number, "model_sha256": model, "weights": weights(sources, number)},
        "gates": gates,
        "attempts": attempts(sources),
        "weight_edits": weight_edits(sources),
        **speed,
        "on_another_machine": (
            None if sources.elsewhere is None else about_speed(sources.elsewhere, number)
        ),
        "meets_the_limits_of_the_roadmap": {
            "price_rmse": error <= ROADMAP_LIMITS["price_rmse"],
            "ns": ns <= ROADMAP_LIMITS["ns"],
        },
        "bytes": {
            f"{pricer['method']} {pricer['setting']}": pricer["times"]["random"]["bytes"]
            for pricer in sources.speed["pricers"]
            if pricer["times"]["random"]["bytes"] > 0
        },
        "at_fixed_errors": at_fixed_errors(sources.speed, speed["network"]),
        "complexity": complexity(sources.speed),
        "final": None if sources.final is None else final_errors(sources.final),
    }


def weights(sources: Sources, attempt: int) -> int:
    return int(sources.entries("attempt_finished", attempt=attempt)[-1]["weights"])


def final_errors(report: Mapping[str, Any]) -> dict[str, Any]:
    """The errors on the final set without the tables by type, maturity, and so on."""
    pairs = ("network against reference", "network against labels", "labels against reference")
    return {
        "contracts": report["contracts"],
        "changed_since_the_start": report["changed_since_the_start"],
        "passed": all(check["passed"] for check in report["checks"].values()),
        **{
            place: {pair: report[place][pair]["all"] for pair in pairs}
            for place in ("all", "near_boundary")
        },
        "rivals": len(report["rivals"]),
        "rivals_that_failed": [
            f"{line['method']} {line['setting']}" for line in report["rivals"] if "failed" in line
        ],
    }


# --- Chart ----------------------------------------------------------------------------------------

NETWORK, ALO, TABLES, OTHERS = "#f47230", "#257de0", "#00b894", "#97a3b6"
WIDTH, HEIGHT, TOP, BOTTOM = 1080, 576, 150, 508
# In microseconds. The close-up shows those that fit around the network's own time.
TIMES: Final = {0.1: "0.1 µs", 1: "1 µs", 10: "10 µs", 100: "100 µs", 1e3: "1 ms", 1e4: "10 ms"}
CLOSER_TIMES: Final = {**TIMES, 0.03: "0.03 µs", 0.3: "0.3 µs", 3: "3 µs", 30: "30 µs"}
COLORS: Final = {
    "Network": NETWORK,
    "ALO": ALO,
    "Improved ALO": ALO,
    "Boundary table": TABLES,
    "Interpolation table": TABLES,
}


class Panel:
    """A part of the chart with its own logarithmic scales, in microseconds and as an error."""

    def __init__(
        self, sides: tuple[float, float], times: tuple[float, float], errors: tuple[float, float]
    ) -> None:
        self.left, self.right = sides
        self.times = times
        self.errors = errors

    def across(self, microseconds: float) -> float:
        first, last = self.times
        share = math.log(microseconds / first) / math.log(last / first)
        return self.left + share * (self.right - self.left)

    def down(self, error: float) -> float:
        smallest, largest = self.errors
        return TOP + math.log(largest / error) / math.log(largest / smallest) * (BOTTOM - TOP)

    def shows(self, microseconds: float, error: float) -> bool:
        return (
            self.times[0] <= microseconds <= self.times[1]
            and self.errors[0] <= error <= self.errors[1]
        )

    def axes(self, title: str, ticks: Mapping[float, str]) -> list[str]:
        parts = [
            f'<text x="{self.left}" y="{TOP - 16}" font-size="15" font-weight="600" '
            f'fill="{INK}">{title}</text>'
        ]
        for microseconds, name in ticks.items():
            if not self.times[0] <= microseconds <= self.times[1]:
                continue
            x = self.across(microseconds)
            parts.append(line(x, TOP, x, BOTTOM, GRID))
            parts.append(text(x, BOTTOM + 21, name, 12, "middle", MUTED))
        first, last = (math.log10(error) for error in self.errors)
        for power in range(math.ceil(first), math.floor(last) + 1):
            y = self.down(10.0**power)
            parts.append(line(self.left, y, self.right, y, GRID))
            parts.append(
                f'<text x="{self.left - 9}" y="{y + 4:.1f}" font-size="12" text-anchor="end" '
                f'fill="{MUTED}">10<tspan dy="-5" font-size="9">{power}</tspan></text>'
            )
        middle = (self.left + self.right) / 2
        parts.append(text(middle, BOTTOM + 47, "Median time per price", 13, "middle", MUTED))
        return parts


# Where each method is named: which of its points on the front, the offset of the text, its side.
Label = tuple[int, float, float, str, str]
OVERVIEW: Final[dict[str, Label]] = {
    "Existing tree": (-1, 10, 4, "start", "Project's tree"),
    "Existing PDE": (1, 10, -4, "start", "Project's PDE"),
    "Extrapolated tree": (-1, 0, 21, "middle", "Best tree"),
    "Direct-solve PDE": (-1, 11, 4, "start", "Best PDE"),
    "ALO": (-1, 10, 6, "start", "ALO"),
    "Network": (0, -12, 5, "end", "Network"),
}
CLOSE_UP: Final[dict[str, Label]] = {
    "QD+": (0, 0, -11, "middle", "QD+"),
    "Extrapolated tree": (1, -6, 20, "end", "Best tree"),
    "ALO": (3, 11, 1, "start", "ALO from step 1"),
    "Improved ALO": (1, -11, 5, "end", "Improved ALO"),
    "Interpolation table": (0, 10, 4, "start", "Table of prices"),
    "Boundary table": (2, 15, 27, "middle", "Table in the network's place"),
    "Network": (0, 13, 5, "start", "Network"),
}


def marks(
    panel: Panel, speed: Mapping[str, Any], labels: Mapping[str, Label], attempt: int
) -> list[str]:
    """The lines, dots, and names of all methods. The network is drawn last, on top."""
    methods: dict[str, list[tuple[float, float]]] = {}
    for pricer in speed["pricers"]:
        if pricer["method"] != "Network" or pricer["setting"] == f"attempt {attempt}":
            error, ns = price_and_time(pricer)
            methods.setdefault(pricer["method"], []).append((ns / 1e3, error))
    lines, dots, names = [], [], []
    order = ("Boundary table", "Interpolation table", "ALO", "Improved ALO", "Network")
    for method in sorted(methods, key=lambda name: order.index(name) if name in order else -1):
        color, points = COLORS.get(method, OTHERS), front(methods[method])
        shown = [
            (panel.across(microseconds), panel.down(error))
            for microseconds, error in points
            if panel.shows(microseconds, error)
        ]
        if len(shown) > 1:
            path = " ".join(f"{x:.1f},{y:.1f}" for x, y in shown)
            lines.append(
                f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="2" '
                'stroke-linejoin="round" stroke-linecap="round"/>'
            )
        radius = 7.0 if method == "Network" else 4.5
        dots += [
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{radius}" fill="{color}" stroke="{SURFACE}" '
            'stroke-width="2"/>'
            for x, y in shown
        ]
        if shown and method in labels:
            index, dx, dy, anchor, name = labels[method]
            x, y = shown[min(index, len(shown) - 1)]
            weight = ' font-weight="700"' if method == "Network" else ""
            names.append(
                f'<text x="{x + dx:.1f}" y="{y + dy:.1f}" font-size="13" text-anchor="{anchor}" '
                f'fill="{INK}"{weight}>{name}</text>'
            )
    return [*lines, *dots, *names]


def chart(sources: Sources) -> bytes:
    """Error against time per price on random contracts, one price at a time."""
    speed, attempt = sources.speed, sources.entries("choice")[0]["attempt"]
    own = next(p for p in speed["pricers"] if p["setting"] == f"attempt {attempt}")
    microseconds = price_and_time(own)[1] / 1e3
    every = Panel((92, 520), (0.02, 1e5), (1e-9, 2e-2))
    fastest = Panel((640, 1050), (0.4 * microseconds, 20 * microseconds), (5e-8, 1e-3))
    contracts = speed["contracts"]["random"]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" role="img">',
        "<title>Error and time per price of the network and of every other pricer</title>",
        "<style>text { font-family: Inter, ui-sans-serif, system-ui, sans-serif; }</style>",
        f'<rect width="{WIDTH}" height="{HEIGHT}" rx="18" fill="{SURFACE}"/>',
        f'<text x="36" y="42" font-size="23" font-weight="700" fill="{INK}">'
        "The network against every other pricer, one American option at a time</text>",
        text(
            36,
            68,
            f"Up to {contracts:,} random contracts, one core of an {speed['cpu']}. "
            "Lower left is better.",
            14,
            fill=MUTED,
        ),
    ]
    x = 36.0
    for color, name in (
        (NETWORK, "Network inside the formula"),
        (ALO, "ALO"),
        (TABLES, "Lookup tables"),
        (OTHERS, "Other methods"),
    ):
        parts.append(f'<circle cx="{x + 5:.0f}" cy="94" r="5" fill="{color}"/>')
        parts.append(text(x + 17, 99, name, 13, fill=MUTED))
        x += 48.0 + 7.0 * len(name)
    parts += every.axes("All pricers", TIMES)
    parts += marks(every, speed, OVERVIEW, attempt)
    parts += fastest.axes("Closer up", CLOSER_TIMES)
    parts += marks(fastest, speed, CLOSE_UP, attempt)
    parts.append(
        f'<text transform="translate(26 {(TOP + BOTTOM) / 2:.0f}) rotate(-90)" font-size="13" '
        f'text-anchor="middle" fill="{MUTED}">RMSE as a fraction of the discounted spot</text>'
    )
    return ("\n".join([*parts, "</svg>"]) + "\n").encode()


# --- Commands -------------------------------------------------------------------------------------


def main(arguments: list[str] | None = None, root: Path = ROOT) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--draft", type=Path, metavar="FOLDER")
    what.add_argument("--freeze", action="store_true")
    what.add_argument("--check", action="store_true")
    options = parser.parse_args(arguments)

    sources = Sources(root)
    if found := mix_ups(sources):
        sys.exit("wrong files:\n  " + "\n  ".join(found))
    if sources.final is None and options.draft is None:
        sys.exit("the final evaluation has not finished yet")
    files = {RESULTS: compact_json(summarize(sources)), CHART: chart(sources)}
    if options.draft is not None:
        for name, content in files.items():
            write(options.draft / Path(name).name, content)
        print(f"a draft is in {options.draft}")
        return
    for name, content in files.items():
        if options.freeze:
            write(root / name, content)
        elif (root / name).read_bytes() != content:
            sys.exit(f"{name} is not what this script writes")
    print("frozen; now run --check" if options.freeze else "frozen results ok")


if __name__ == "__main__":
    main()

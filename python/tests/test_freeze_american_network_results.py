"""The freeze script of task 10B: what it says, and that --check notices any change."""

import importlib.util
import json
import shutil
import xml.etree.ElementTree as ElementTree
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[2]
ERRORS = ("price_rmse", "price_p99", "price_max", "delta_rmse", "vega_rmse")
TABLE_MB = 700_000


@pytest.fixture
def freeze(monkeypatch) -> ModuleType:
    scripts = ROOT / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    path = scripts / "freeze_american_network_results.py"
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pricer(method: str, setting: str, ns: float, error: float, bytes_: int = 0) -> dict:
    """Every list of contracts has other errors and times, so that a mix-up shows."""

    def times(factor: float) -> dict:
        one, batch = {"median": ns * factor}, {"median": ns * factor / 10}
        return {"one_price_ns": one, "batch_price_ns": batch, "bytes": bytes_}

    return {
        "method": method,
        "setting": setting,
        "errors": {
            "random": {"price": {"rmse": error}},
            "near_boundary": {"price": {"rmse": 3 * error}},
        },
        "times": {"random": times(1), "near_boundary": times(1.2), "chains": times(0.5)},
    }


def speed_report(cpu: str = "CPU") -> dict:
    """A comparison in which a tree needs four times the time for half the error."""
    trees = [pricer("Existing tree", str(n), 1000.0 * 4**n, 1e-3 / 2**n) for n in range(5)]
    return {
        "config_sha256": "one configuration",
        "cpu": cpu,
        "cores": 360,
        "machine": {"compiler": "GCC", "flags": "-O3"},
        "contracts": {"random": 20000},
        "pricers": [
            pricer("Network", "attempt 1", 630.0, 6e-7, 2000),
            pricer("Network", "attempt 3", 700.0, 5e-7, 2200),
            pricer("Boundary table", "30x15x12", 590.0, 6e-7, TABLE_MB),
            pricer("Improved ALO", "7/4/8/15", 1500.0, 4e-7),
            pricer("Improved ALO", "5/2/4/15", 945.0, 2e-6),
            *trees,
            # Slower and less accurate than another setting, so it says nothing about the method.
            pricer("Existing tree", "bad", 900_000.0, 1e-4),
            # These say nothing either, because their errors are almost the same.
            *(pricer("Interpolation table", str(n), 200.0 + n, 9e-6 - 1e-6 * n) for n in range(5)),
        ],
        # Half the error costs twice the time. Every third setting is a bad one.
        "alo_search": [
            {"rmse": {"random": [1e-5 / 2**n + (n % 3 == 1)]}, "quick_ns": {"one_price_ns": 2.0**n}}
            for n in range(12)
        ],
        "networks": [
            {
                "attempt": attempt,
                "rivals": {
                    "random: price": {
                        "network_ns": ns,
                        "ALO": {"method": "Improved ALO", "setting": "7/4/8/15"},
                        "table inside the design": table,
                    }
                },
                "tables_as_good": ["30x15x12"],
                "outside_the_trained_range": {"left_to_alo": 3},
            }
            for attempt, ns, table in (
                (1, 630.0, {"method": "Boundary table", "setting": "30x15x12"}),
                (3, 700.0, None),
            )
        ],
        "all_cores": [{"method": "Network", "setting": "attempt 1", "prices_per_second": 1e9}],
    }


def final_report(freeze: ModuleType, model: str) -> dict:
    pairs = ("network against reference", "network against labels", "labels against reference")
    found = {pair: {"all": {"price": {"rmse": 6e-7}}, "by_type": {}} for pair in pairs}
    return {
        "model_sha256": model,
        "contracts": 200000,
        "changed_since_the_start": ["scripts/evaluate_american_network.py"],
        "all": {"left_to_alo": 0, **found},
        "near_boundary": {"left_to_alo": 5, **found},
        "checks": {"price_rmse": {"value": 6e-7, "limit": 3e-6, "passed": True}},
        "rivals": [
            {"method": "ALO", "setting": "5/2/8/16", "errors": {}},
            {"method": "Existing PDE", "setting": "50x25", "failed": "its program ended"},
        ],
    }


class Folder:
    """A small copy of the repository that holds made-up results."""

    def __init__(self, freeze: ModuleType, root: Path) -> None:
        self.freeze = freeze
        self.root = root
        for name in (freeze.CONFIG, freeze.RECORD, freeze.SPEED, f"{freeze.MODEL}/manifest.txt"):
            (root / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / freeze.CONFIG, root / freeze.CONFIG)
        self.config = freeze.digest((root / freeze.CONFIG).read_bytes())
        (root / freeze.MODEL / "manifest.txt").write_text("the chosen model\n")
        self.model = freeze.digest(b"the chosen model\n")
        comparison = freeze.compact_json(speed_report())
        (root / freeze.SPEED).write_bytes(comparison)
        self.lines: list[dict] = []
        self.fill(freeze.digest(comparison))
        self.save()

    def add(self, event: str, **values) -> dict:
        about = {"utc": "2026-12-27 00:00:00", "commit": "0" * 40, "config_sha256": self.config}
        self.lines.append({"event": event, **about, **values})
        return self.lines[-1]

    def gate(self, gate: int, passed: bool = True, **values) -> dict:
        return self.add("gate", gate=gate, passed=passed, **{"checks": {}, **values})

    def start(self, attempt: int, kind: str = "training", **values) -> None:
        network = {"form": "corrects_first_guess", "hidden": [32, 32], "reason": "a try"}
        self.add("attempt_started", attempt=attempt, kind=kind, **network, **values)

    def finish(self, attempt: int, model: str, **values) -> None:
        about = {"weights": 1447, "seconds": 9000, "model_sha256": model}
        self.add("attempt_finished", attempt=attempt, **about, **values)

    def fill(self, comparison: str) -> None:
        self.gate(1)
        self.start(1)
        self.finish(1, self.model)
        errors = {name: {"value": 6e-7, "limit": 3e-6, "passed": True} for name in ERRORS}
        self.gate(2, model_sha256=self.model)
        self.gate(3, model_sha256=self.model, checks={"all": errors, "near_boundary": errors})
        self.start(2)  # it was stopped and never came back
        self.start(3, kind="weight edit", edit="last-layer", parent=1, rival=1)
        scores = {
            name: {"all": {"price_rmse": value}}
            for name, value in (("edited", 5e-7), ("trained", 6e-7), ("parent", 7e-7))
        }
        self.finish(3, "another model", seconds_of_the_edit=60, scores=scores)
        self.gate(3, passed=False, model_sha256="another model", checks={"all": errors})
        self.gate(5, model_sha256=self.model)
        time = {"random: ns for one price": {"value": 630.0, "limit": 1000, "passed": True}}
        # The first comparison met a busy machine. The second one counts.
        self.gate(4, False, model_sha256=self.model, comparison_sha256="old", checks=time)
        self.gate(4, model_sha256=self.model, comparison_sha256=comparison, checks=time)
        self.add("choice", attempt=1, model_sha256=self.model)
        self.gate(6, model_sha256=self.model)

    def finish_the_evaluation(self, *, passed: bool = True) -> None:
        self.gate(7, passed, model_sha256=self.model)
        content = json.dumps(final_report(self.freeze, self.model)).encode()
        (self.root / self.freeze.FINAL).write_bytes(content)
        self.add("final_finished", report_sha256=self.freeze.digest(content))
        self.save()

    def save(self) -> None:
        lines = "".join(json.dumps(line) + "\n" for line in self.lines)
        (self.root / self.freeze.RECORD).write_text(lines)

    def run(self, *arguments: str) -> None:
        self.freeze.main(list(arguments), self.root)

    def summary(self) -> dict:
        return self.freeze.summarize(self.freeze.Sources(self.root))


@pytest.fixture
def folder(freeze, tmp_path) -> Folder:
    return Folder(freeze, tmp_path / "copy")


def test_a_draft_comes_before_the_final_evaluation_but_a_frozen_copy_does_not(folder, tmp_path):
    folder.run("--draft", str(tmp_path / "draft"))
    summary = json.loads((tmp_path / "draft/american_network_results_v1.json").read_text())
    assert summary["outcome"] == "not finished" and summary["final"] is None
    assert (tmp_path / "draft/american_network_error_time.svg").exists()
    for command in ("--freeze", "--check"):
        with pytest.raises(SystemExit, match="has not finished"):
            folder.run(command)
    assert not (folder.root / folder.freeze.RESULTS).exists()


def test_any_change_after_freezing_is_noticed(folder):
    folder.finish_the_evaluation()
    folder.run("--freeze")
    folder.run("--check")
    freeze = folder.freeze
    names = (freeze.RESULTS, freeze.CHART, freeze.RECORD, freeze.SPEED, freeze.FINAL)
    for name in (*names, freeze.CONFIG, f"{freeze.MODEL}/manifest.txt"):
        path = folder.root / name
        before = path.read_bytes()
        changed = before.replace(b"630.0", b"630.1", 1)
        path.write_bytes(changed if changed != before else before + b" ")
        with pytest.raises(SystemExit):
            folder.run("--check")
        path.write_bytes(before)
    folder.run("--check")


@pytest.mark.parametrize(("passed", "outcome"), [(True, "go"), (False, "no-go")])
def test_the_outcome_needs_every_gate(folder, passed, outcome):
    folder.finish_the_evaluation(passed=passed)
    summary = folder.summary()
    assert summary["outcome"] == outcome
    assert [gate["gate"] for gate in summary["gates"]] == [1, 2, 3, 4, 5, 6, 7]
    # The first result of gate 4 stays visible.
    assert [gate["times_measured"] for gate in summary["gates"]] == [1, 1, 1, 2, 1, 1, 1]
    assert summary["final"]["rivals_that_failed"] == ["Existing PDE 50x25"]
    changed = summary["final"]["changed_since_the_start"]
    assert changed == ["scripts/evaluate_american_network.py"]


def test_a_gate_without_a_result_is_not_a_go(folder):
    folder.finish_the_evaluation()
    folder.lines = [line for line in folder.lines if line.get("gate") != 6]
    folder.save()
    assert folder.summary()["outcome"] == "no-go"


def test_the_summary_lists_every_attempt_and_edit(folder):
    summary = folder.summary()
    first, second, third = summary["attempts"]
    assert first["errors"]["near_boundary"] == dict.fromkeys(ERRORS, 6e-7)
    assert (first["ns"], first["accurate"], first["fast"], first["right_shape"]) == (
        630.0,
        True,
        True,
        True,
    )
    assert (second["attempt"], second["finished"]) == (2, False)
    assert third["accurate"] is False and "ns" not in third
    (edit,) = summary["weight_edits"]
    assert (edit["edit"], edit["parent"], edit["better_than_training"]) == ("last-layer", 1, True)
    assert summary["chosen"]["weights"] == 1447
    assert summary["tables_as_good"] == ["30x15x12"]
    assert summary["bytes"]["Boundary table 30x15x12"] == TABLE_MB
    assert summary["meets_the_limits_of_the_roadmap"] == {"price_rmse": True, "ns": True}


def test_the_summary_shows_the_same_comparison_on_another_machine(folder, tmp_path):
    freeze = folder.freeze
    summary = folder.summary()
    assert summary["machine"]["cores"] == 360 and summary["on_another_machine"] is None
    assert summary["all_cores"][0]["prices_per_second"] == 1e9

    path = folder.root / freeze.SPEED_ELSEWHERE
    path.write_bytes(freeze.compact_json(speed_report("a slower CPU")))
    summary = folder.summary()
    elsewhere = summary["on_another_machine"]
    assert (summary["machine"]["cpu"], elsewhere["machine"]["cpu"]) == ("CPU", "a slower CPU")
    shared = ("network", "rivals", "tables_as_good", "outside_the_trained_range", "all_cores")
    assert all(elsewhere[name] == summary[name] for name in shared)
    folder.run("--draft", str(tmp_path / "draft"))

    # Once frozen, it cannot change or disappear without --check noticing.
    folder.finish_the_evaluation()
    folder.run("--freeze")
    folder.run("--check")
    content = path.read_bytes()
    path.write_bytes(content.replace(b"630.0", b"640.0", 1))
    with pytest.raises(SystemExit):
        folder.run("--check")
    path.unlink()
    with pytest.raises(SystemExit):
        folder.run("--check")
    # It has to be about the same contracts, configuration, and networks.
    fewer = speed_report()["networks"][:1]
    for change in ({"contracts": "other"}, {"config_sha256": "other"}, {"networks": fewer}):
        path.write_bytes(freeze.compact_json({**speed_report(), **change}))
        with pytest.raises(SystemExit, match="is about something else"):
            folder.run("--draft", str(tmp_path / "draft"))


def test_the_cost_of_half_the_error(folder):
    alo, tree = folder.summary()["complexity"]
    assert (alo["method"], alo["settings"]) == ("Improved ALO", 8)
    assert alo["half_the_error_costs_times"] == pytest.approx(2.0)
    assert (tree["method"], tree["settings"]) == ("Existing tree", 5)
    assert tree["errors_from_to"] == [1e-3, 1e-3 / 16]
    assert tree["exponent"] == pytest.approx(2.0)
    assert tree["half_the_error_costs_times"] == pytest.approx(4.0)


def test_the_fit_is_the_same_in_every_python_version(folder):
    """CI runs 3.11, where sum() rounds more coarsely than since 3.12."""
    points = [(1.5e-4 / 3**step, 7.0 * (step + 1) ** 3) for step in range(12)]
    # An exact sum does not depend on the order. A coarse one does, in the last digits.
    assert folder.freeze.exponent(points) == folder.freeze.exponent(reversed(points))


def test_the_summary_shows_where_the_lead_is_smaller(folder):
    summary = folder.summary()
    assert summary["ns_per_price_on_chains_with_one_volatility"] == {
        "Network attempt 1": 31.5,
        "Improved ALO 7/4/8/15": 75.0,
        "Boundary table 30x15x12": 29.5,
    }
    # No table was good enough for attempt 3, so there is none to show.
    other = folder.freeze.about_speed(speed_report(), 3)
    assert other["ns_per_price_on_chains_with_one_volatility"] == {
        "Network attempt 3": 35.0,
        "Improved ALO 7/4/8/15": 75.0,
    }

    lines = summary["at_fixed_errors"]
    assert [line["price_rmse_at_most"] for line in lines] == [1e-4, 1e-5, 3e-6, 1e-6]
    assert all(line["network_too"] for line in lines)
    allowed, strict = lines[2]["fastest"], lines[3]["fastest"]
    # The faster setting of ALO is good enough for the plan's limit, but not for the last one.
    assert allowed["Improved ALO"]["setting"] == "5/2/4/15"
    assert allowed["Improved ALO"]["ns"] == 945.0
    assert allowed["Improved ALO"]["times_the_network"] == pytest.approx(1.5)
    assert strict["Improved ALO"]["setting"] == "7/4/8/15"
    # The tree is only accurate enough for the first one, and the network never counts as a rival.
    assert [("Existing tree" in line["fastest"]) for line in lines] == [True, False, False, False]
    assert not any("Network" in line["fastest"] for line in lines)

    # A network that is not accurate enough itself is marked.
    inaccurate = pricer("Network", "attempt 9", 100.0, 2e-6)
    lines = folder.freeze.at_fixed_errors(speed_report(), inaccurate)
    assert [line["network_too"] for line in lines] == [True, True, True, False]


@pytest.mark.parametrize(
    ("event", "name", "message"),
    [
        ("choice", "model_sha256", "not the chosen one"),
        ("gate", "comparison_sha256", "not the one behind the choice"),
        ("attempt_started", "config_sha256", "another configuration"),
        ("final_finished", "report_sha256", "not the recorded one"),
    ],
)
def test_files_that_do_not_belong_together_are_refused(folder, tmp_path, event, name, message):
    folder.finish_the_evaluation()
    line = [line for line in folder.lines if line["event"] == event and name in line][-1]
    line[name] = "something else"
    folder.save()
    with pytest.raises(SystemExit, match=message):
        folder.run("--draft", str(tmp_path / "draft"))


def test_the_chart_shows_the_chosen_network_only(folder):
    freeze = folder.freeze
    drawing = freeze.chart(freeze.Sources(folder.root)).decode()
    ElementTree.fromstring(drawing)
    assert drawing.count(f'r="7.0" fill="{freeze.NETWORK}"') == 2  # one dot in each panel
    assert "Up to 20,000 random contracts" in drawing
    assert "nan" not in drawing and "inf" not in drawing


@pytest.mark.parametrize("nanoseconds", [40.0, 271.0, 5000.0])
def test_the_close_up_fits_around_the_network(folder, nanoseconds):
    freeze = folder.freeze
    sources = freeze.Sources(folder.root)
    for pricer in sources.speed["pricers"]:
        if pricer["method"] == "Network":
            pricer["times"]["random"]["one_price_ns"]["median"] = nanoseconds
    drawing = freeze.chart(sources).decode()
    assert drawing.count(f'r="7.0" fill="{freeze.NETWORK}"') == 2  # one dot in each panel
    assert drawing.count(">Network</text>") == 2

"""Tests of the speed comparison of task 10B, with rivals planted on purpose."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import american_network_models as models
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))

import benchmark_american_network as speed
import freeze_american_network_results as freeze
import measure_american_network as measure
from benchmark_american_network import KINDS, LISTS, Pricer
from differentiable_pricing.ml.american_network_record import add_entry, read_record

NETWORK = Pricer("Network", "model")
CONFIG = measure.load_config()


def small_config(contracts: int) -> dict:
    return {**CONFIG, "speed": {**CONFIG["speed"], "contracts": contracts, "rounds": 2}}


def found_errors(price: float, delta: float = 1e-5, vega: float = 1e-5) -> dict[str, np.ndarray]:
    """Errors of 100 contracts with these RMSEs, on both lists."""
    signs = np.where(np.arange(100) % 2 == 0, 1.0, -1.0)
    return dict.fromkeys(LISTS, signs[:, None] * np.array([price, delta, vega]))


def times_of(price: float, with_greeks: float) -> dict[str, dict]:
    return {KINDS[0].time: {"median": price}, KINDS[1].time: {"median": with_greeks}}


def judged(rivals: dict[Pricer, tuple[dict[str, np.ndarray], dict]]) -> dict:
    """The verdict on a network with an error of 1e-6 that takes 600 and 1,800 ns."""
    everything = {NETWORK: (found_errors(1e-6), times_of(600.0, 1800.0)), **rivals}
    return speed.judge(
        NETWORK,
        {pricer: errors for pricer, (errors, _) in everything.items()},
        {name: {pricer: times for pricer, (_, times) in everything.items()} for name in LISTS},
        CONFIG,
    )


ACCURATE_ALO = (found_errors(9e-7), times_of(960.0, 2900.0))


def failed(verdict: dict) -> set[str]:
    assert verdict["passed"] == all(check["passed"] for check in verdict["checks"].values())
    return {name for name, check in verdict["checks"].items() if not check["passed"]}


def test_a_network_passes_if_it_is_fast_enough_at_equal_error() -> None:
    verdict = judged(
        {
            Pricer("Improved ALO", "7/4/8/15"): ACCURATE_ALO,
            # Faster than the network, but less accurate.
            Pricer("Improved ALO", "4/1/4/7"): (found_errors(1.1e-6), times_of(300.0, 900.0)),
            Pricer("QD+", "-"): (found_errors(1e-4), times_of(300.0, 900.0)),
            # Tables do not decide the gate.
            Pricer("Interpolation table", "9x9"): (found_errors(5e-7), times_of(200.0, 800.0)),
            Pricer("Boundary table", "9x9"): (found_errors(1.2e-6), times_of(650.0, 1900.0)),
        }
    )
    assert not failed(verdict)
    assert len(verdict["checks"]) == 2 * (1 + 2 * 2)
    rival = verdict["rivals"]["random: price"]["ALO"]
    assert (rival["setting"], rival["ns"]) == ("7/4/8/15", 960.0)
    assert rival["times_the_network"] == pytest.approx(1.6)
    assert verdict["rivals"]["random: price"]["another baseline"] is None
    assert verdict["rivals"]["random: price"]["interpolation table"]["ns"] == 200.0
    assert verdict["rivals"]["random: price"]["table inside the design"] is None
    # It is less accurate than the network, but it meets the same limits and is as fast.
    assert verdict["tables_as_good"] == ["9x9"]


@pytest.mark.parametrize(
    ("pricer", "price", "times", "names"),
    [
        (Pricer("ALO", "5/2/8/16"), 1e-6, (890.0, 2900.0), {"price: times as fast as ALO"}),
        (
            Pricer("Improved ALO", "5/2/8/15"),
            1e-6,
            (910.0, 2600.0),
            {"price, delta, and vega: times as fast as ALO"},
        ),
        (
            Pricer("Extrapolated tree", "64"),
            1e-6,
            (590.0, 1900.0),
            {"price: times as fast as another baseline"},
        ),
    ],
)
def test_a_network_fails_if_a_rival_is_too_close(
    pricer: Pricer, price: float, times: tuple[float, float], names: set[str]
) -> None:
    rivals = {
        Pricer("Improved ALO", "7/4/8/15"): ACCURATE_ALO,
        pricer: (found_errors(price), times_of(*times)),
    }
    assert failed(judged(rivals)) == {f"{name}: {end}" for name in LISTS for end in names}


def test_a_rival_needs_accurate_greeks_only_where_they_are_timed() -> None:
    inaccurate = (found_errors(5e-7, vega=2e-5), times_of(700.0, 2000.0))
    verdict = judged(
        {
            Pricer("Improved ALO", "7/4/8/15"): ACCURATE_ALO,
            Pricer("Improved ALO", "5/2/8/15"): inaccurate,
        }
    )
    assert failed(verdict) == {f"{name}: price: times as fast as ALO" for name in LISTS}


def test_a_rival_with_the_same_price_error_is_reported_whatever_its_greeks() -> None:
    # Five percent more error in vega means nothing in practice, but the gate excludes this rival.
    close = (found_errors(1e-6, vega=1.05e-5), times_of(910.0, 2000.0))
    verdict = judged(
        {
            Pricer("Improved ALO", "7/4/8/15"): ACCURATE_ALO,
            Pricer("Improved ALO", "5/2/8/15"): close,
        }
    )
    assert not failed(verdict)
    assert not any(speed.EQUAL_PRICE.title in name for name in verdict["checks"])
    for name in LISTS:
        with_greeks = verdict["rivals"][f"{name}: price, delta, and vega"]["ALO"]
        assert with_greeks["setting"] == "7/4/8/15"
        close_one = verdict["rivals"][f"{name}: {speed.EQUAL_PRICE.title}"]["ALO"]
        assert (close_one["setting"], close_one["ns"]) == ("5/2/8/15", 2000.0)
        assert close_one["times_the_network"] == pytest.approx(2000.0 / 1800.0)


def test_a_slow_network_fails() -> None:
    verdict = speed.judge(
        NETWORK,
        {NETWORK: found_errors(1e-6), Pricer("ALO", "x"): found_errors(1e-7)},
        {
            name: {NETWORK: times_of(1100, 2000), Pricer("ALO", "x"): times_of(9000, 9000)}
            for name in LISTS
        },
        CONFIG,
    )
    assert failed(verdict) == {f"{name}: ns for one price" for name in LISTS}


def test_errors_are_compared_on_the_contracts_that_both_have_priced() -> None:
    network = found_errors(1e-6)["random"].copy()
    network[:10] = 1e-7  # it is better on the first ten
    rival = np.full_like(network, np.nan)
    rival[:10] = 5e-7
    assert not speed.as_accurate(rival, network, 1)
    assert speed.as_accurate(found_errors(5e-7)["random"], network, 1)
    rival[:10] = 0.9e-7
    assert speed.as_accurate(rival, network, 3)
    assert not speed.as_accurate(np.full_like(network, np.nan), network, 1)


def test_the_search_keeps_the_fastest_settings_that_are_accurate_enough() -> None:
    def setting(index: int) -> Pricer:
        return Pricer("Improved ALO", str(index))

    # Each setting is a little slower and more accurate than the one before.
    count = 60
    found = {
        setting(i): dict.fromkeys(LISTS, np.array([1e-5, 1e-3, 1e-3]) * 0.9**i)
        for i in range(count)
    }
    times = {setting(i): times_of(500.0 * 1.02**i, 1500.0 * 1.02**i) for i in range(count)}
    network = dict.fromkeys(LISTS, np.array([1.001e-5 * 0.9**20, 1.001e-3 * 0.9**30, 1e-3]))
    chosen = speed.worth_timing(found, times, [network])
    # The price needs setting 20, and delta needs setting 30. Four of each are timed.
    assert {setting(i) for i in (*range(20, 24), *range(30, 34))} <= set(chosen)
    chart = {next(i for i in range(count) if 1e-5 * 0.9**i <= x) for x in speed.CHART_ERRORS[:-2]}
    assert {setting(i) for i in chart} <= set(chosen)
    assert len(chosen) <= 8 + len(speed.CHART_ERRORS)


def test_a_chain_fills_a_batch() -> None:
    contracts = models.random_contracts(1, seed=31)[:3]
    chains = speed.make_chains(contracts, CONFIG).reshape(3, 256)
    farthest = measure.farthest_spot(contracts, CONFIG)
    for chain, contract, most in zip(chains, contracts, farthest, strict=True):
        assert chain["type"].tolist() == [0.0] * 128 + [1.0] * 128
        np.testing.assert_array_equal(chain["strike"][:128], chain["strike"][128:])
        log_moneyness = np.log(chain["strike"][:128] / contract["spot"])
        np.testing.assert_allclose(log_moneyness[[0, -1]], [-most, most])
        assert bool((np.diff(log_moneyness) > 0.0).all())
        for name in ("spot", "maturity", "rate", "dividend_yield", "volatility"):
            assert bool((chain[name] == contract[name]).all())


def test_slow_pricers_get_fewer_contracts() -> None:
    assert speed.contracts_for_errors(1e3, 100_000) == 100_000
    assert speed.contracts_for_errors(1e6, 100_000) == 10_000
    assert speed.contracts_for_errors(1e9, 100_000) == 200
    assert speed.contracts_for_errors(1e9, 50) == 50


def test_the_break_even_counts_the_labels_and_all_cores() -> None:
    assert speed.break_even(600.0, 1100.0, 9795.0) == pytest.approx(4 * 10_000 / 500e-9)
    assert speed.break_even(600.0, 600.0, 9795.0) == math.inf


def test_every_setting_and_baseline_is_included() -> None:
    settings = speed.improved_alo()
    assert len(set(settings)) == 2 * 576
    assert Pricer("Improved ALO", "5/2/8/15") in settings
    assert Pricer("Improved ALO", "5/2/8/15 from shared curve") in settings
    known = speed.baselines()
    assert len(known) == 41
    assert known[Pricer("ALO", "16/10/16/96")] > 5e4


class PretendPrograms:
    """Stands in for the C++ programs. Each method has an error and a speed of its own."""

    def __init__(self) -> None:
        self.errors = {"Network": 1e-6, "ALO": 1e-7, "Improved ALO": 8e-7, "Boundary table": 5e-7}
        self.ns = {"Network": 600.0, "ALO": 9000.0, "Improved ALO": 1500.0, "Boundary table": 640.0}
        self.timed: list[tuple[list[Pricer], int, str]] = []

    def path(self, name: str) -> None:
        return None

    def draw(self, count: int, seed: int, config: dict) -> np.ndarray:
        rows = models.random_contracts(1 + count // 5, seed=seed)
        return rows[rows["rate"] > 0.0]

    def move_near_boundary(self, rows: np.ndarray, config: dict, count: int) -> np.ndarray:
        assert count == len(rows)
        moved = rows.copy()
        moved["spot"] = 77.0  # to recognize them
        return moved

    def price(self, method: str, setting: str, rows: np.ndarray) -> np.ndarray:
        signs = np.where(np.arange(len(rows)) % 2 == 0, 1.0, -1.0)
        unit = rows["spot"] * np.exp(-rows["dividend_yield"] * rows["maturity"])
        results = np.full((len(rows), 4), 0.1) * unit[:, None]
        results[:, 0] += signs * unit * self.errors.get(method, 1e-3) * (setting != "24/24/32/256")
        results[:, 3] = 1.0
        # The network does not cover every contract near the boundary.
        if method == "Network":
            results[(rows["spot"] == 77.0) & (rows["maturity"] < 0.2), 3] = 0.0
        if method == "Existing tree":
            results[::3] = [np.nan, np.nan, np.nan, 0.0]
        return results

    def run(self, name: str, pricer: Pricer, rows: np.ndarray, columns: int) -> np.ndarray:
        return self.price(*pricer, rows)

    def output(self, name: str, arguments: list, rows: np.ndarray) -> bytes:
        if name == "dp_all_cores":
            pairs = zip(arguments[2::2], arguments[3::2], strict=True)
            lines = [{**Pricer(*pair)._asdict(), "prices_per_second": len(rows)} for pair in pairs]
            return "\n".join(map(json.dumps, lines)).encode()
        _, _, calls, *names = arguments
        pricers = [Pricer(*pair) for pair in zip(names[::2], names[1::2], strict=True)]
        self.timed.append((pricers, len(rows), calls))
        machine = {"cpu": "x", "compiler": "x", "flags": "x", "batch": 256, "rounds": 2}
        lines = [
            {**pricer._asdict(), **times_of(self.ns.get(pricer.method, 1e6), 5e3)}
            for pricer in pricers
        ]
        return "\n".join(map(json.dumps, [machine, *lines])).encode()


def test_the_whole_comparison(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(speed, "QUIET_SECONDS", 0.0)
    monkeypatch.setattr(speed, "require_quiet", lambda idle, used_here: idle)
    programs = PretendPrograms()
    settings = speed.improved_alo()[:3]
    slow = {Pricer("Existing tree", "64"): 1e9, Pricer("ALO", "5/2/8/16"): 6e3}
    report, verdicts = speed.compare(small_config(400), programs, [NETWORK], settings, slow)

    assert report["contracts"] == {"random": 400, "near_boundary": 400, "chains": 512}
    assert 0.0 < report["left_out_near_the_boundary"]["model"] < 0.5
    pricers = {Pricer(line["method"], line["setting"]): line for line in report["pricers"]}
    assert set(pricers) >= {NETWORK, *speed.TABLES, *slow}
    tree = pricers[Pricer("Existing tree", "64")]["errors"]["random"]
    assert tree["contracts"] == 133  # two in three of the first 200
    assert tree["price"]["rmse"] == pytest.approx(1e-3)
    assert pricers[NETWORK]["errors"]["near_boundary"]["contracts"] == 400
    # The search first, then both lists and the chains, and at last the stress list.
    timed = [(len(names), count, calls) for names, count, calls in programs.timed]
    assert timed[:4] == [
        (3, 400, "one"),
        (len(pricers), 400, "both"),
        (len(pricers), 400, "one"),
        (len(pricers), 512, "batch"),
    ]
    verdict = verdicts[NETWORK]
    assert failed(verdict) == {
        f"{name}: price, delta, and vega: times as fast as ALO" for name in LISTS
    }
    assert verdict["rivals"]["random: price"]["ALO"]["times_the_network"] == 2.5
    assert verdict["outside_the_trained_range"]["contracts"] == 200
    # At the end, all cores at once: the network, the tables, and the closest settings of ALO, here
    # one for the price and another one with delta and vega.
    together = {Pricer(line["method"], line["setting"]): line for line in report["all_cores"]}
    closest = {
        Pricer(
            verdict["rivals"][title]["ALO"]["method"], verdict["rivals"][title]["ALO"]["setting"]
        )
        for title in ("random: price", "random: price, delta, and vega")
    }
    assert len(closest) == 2 and set(together) == {NETWORK, *speed.TABLES, *closest}
    assert together[NETWORK]["prices_per_second"] == 400  # it got the random contracts
    json.dumps(measure.writable({"report": report, "verdict": verdict}), allow_nan=False)


def test_times_count_only_on_a_quiet_machine(monkeypatch: pytest.MonkeyPatch) -> None:
    assert 0.0 <= speed.IdleShare()() <= 1.0
    monkeypatch.setattr(speed.os, "cpu_count", lambda: 4)
    for idle, used_here in ((0.98, 0.0), (0.73, 1.0)):
        assert speed.require_quiet(idle, used_here) == idle
    for idle, used_here in ((0.96, 0.0), (0.71, 1.0)):
        with pytest.raises(RuntimeError, match="something else was running"):
            speed.require_quiet(idle, used_here)
    # A large machine needs a little more for itself.
    monkeypatch.setattr(speed.os, "cpu_count", lambda: 360)
    assert speed.require_quiet(1.0 - 1.3 / 360, 1.0) == 1.0 - 1.3 / 360
    with pytest.raises(RuntimeError, match=r"something else was running on 0\.45 cores"):
        speed.require_quiet(1.0 - 1.45 / 360, 1.0)

    monkeypatch.setattr(speed.os, "cpu_count", lambda: 4)
    monkeypatch.setattr(speed, "QUIET_SECONDS", 0.0)
    for quiet in range(5):  # at the start, before the first timing, and during each of the others
        shares = iter([*[1.0, 1.0, 0.75, 0.75, 0.75][:quiet], 0.6])
        monkeypatch.setattr(speed.IdleShare, "__call__", lambda share, left=shares: next(left))
        programs = PretendPrograms()
        with pytest.raises(RuntimeError, match="something else was running"):
            speed.compare(small_config(400), programs, [NETWORK], speed.improved_alo()[:1], {})
        assert len(programs.timed) == (0 if quiet < 2 else quiet)


def test_the_comparison_does_not_need_all_cores(capsys: pytest.CaptureFixture[str]) -> None:
    class Broken(PretendPrograms):
        def output(self, name: str, arguments: list, rows: np.ndarray) -> bytes:
            raise subprocess.CalledProcessError(1, name)

    assert speed.time_all_cores(Broken(), [NETWORK], models.random_contracts(2, seed=34)) == []
    assert "no result for all cores at once" in capsys.readouterr().out


def test_the_limits_hold_on_one_type_of_machine(monkeypatch: pytest.MonkeyPatch) -> None:
    assert speed.processor()["model name"]
    rented = {"vendor_id": "AuthenticAMD", "cpu family": "26", "model name": "any"}
    for cores, about, holds in (
        (360, rented, True),
        (4, rented, False),
        (360, {**rented, "cpu family": "25"}, False),
        (360, {**rented, "vendor_id": "GenuineIntel"}, False),
        (360, {}, False),
    ):
        monkeypatch.setattr(speed.os, "cpu_count", lambda cores=cores: cores)
        monkeypatch.setattr(speed, "processor", lambda about=about: about)
        assert speed.limits_hold_here() == holds


def test_no_setting_of_alo_is_dropped_without_a_word() -> None:
    settings = speed.improved_alo()[:3]

    class Broken(PretendPrograms):
        def run(self, name: str, pricer: Pricer, rows: np.ndarray, columns: int) -> np.ndarray:
            results = super().run(name, pricer, rows, columns)
            if pricer == settings[1]:
                results[7, 0] = np.nan
            return results

    rows = models.random_contracts(2, seed=33)
    lists = dict.fromkeys(LISTS, rows)
    references = dict.fromkeys(LISTS, PretendPrograms().price("ALO", "24/24/32/256", rows))
    assert set(speed.search_alo(PretendPrograms(), settings, lists, references)) == set(settings)
    with pytest.raises(ValueError, match=settings[1].setting):
        speed.search_alo(Broken(), settings, lists, references)


def test_a_result_that_is_not_a_number_is_an_error() -> None:
    class Broken(PretendPrograms):
        def price(self, method: str, setting: str, rows: np.ndarray) -> np.ndarray:
            results = super().price(method, setting, rows)
            results[5, 0] = np.nan
            return results

    rows = models.random_contracts(2, seed=32)
    reference = np.zeros((len(rows), 4))
    with pytest.raises(ValueError, match="no number for 1 contracts"):
        speed.measured_errors(Broken(), Pricer("ALO", "x"), rows, reference, 20)
    # Only the project's old PDE solver may fail to converge.
    found = speed.measured_errors(Broken(), Pricer("Existing PDE", "x"), rows, reference, 20)
    assert np.flatnonzero(np.isnan(found[:20, 0])).tolist() == [5]


def record_of(record: Path, event: str, attempt: int) -> dict:
    (entry,) = (
        line
        for line in read_record(record)
        if (line["event"], line.get("attempt")) == (event, attempt)
    )
    return entry


def test_every_network_gets_an_entry_from_the_same_comparison(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    record = tmp_path / "record.jsonl"
    config = {**small_config(400), "record": str(record), "output": str(tmp_path)}
    monkeypatch.setattr(speed, "ROOT", tmp_path)
    monkeypatch.setattr(measure, "ROOT", tmp_path)
    for attempt in (1, 2):
        models.write_test_model("corrects_first_guess", tmp_path / f"attempt-{attempt:02d}/model")
        entry = {**measure.about_network(config, attempt), "seconds": 9795}
        add_entry(record, "attempt_finished", entry)
    models.write_test_model("whole_boundary", tmp_path / "attempt-03/model")
    add_entry(record, "attempt_finished", {"attempt": 3, "model_sha256": "x", "seconds": 1})
    monkeypatch.setattr(speed, "load_config", lambda: config)
    monkeypatch.setattr(speed, "require_clean_tree", lambda config: "a commit")
    monkeypatch.setattr(speed, "QUIET_SECONDS", 0.0)
    monkeypatch.setattr(speed, "require_quiet", lambda idle, used_here: idle)
    monkeypatch.setattr(speed, "baselines", lambda: {Pricer("ALO", "5/2/8/16"): 6e3})
    settings = speed.improved_alo()[:2]
    monkeypatch.setattr(speed, "improved_alo", lambda: settings)

    class Programs(PretendPrograms):
        def __init__(self, folder: Path) -> None:
            super().__init__()
            self.digests = {"dp_time": "abc"}

    monkeypatch.setattr(speed, "Programs", Programs)
    before = record.read_bytes()
    for attempts, problem in ((["1", "4"], "is not finished"), (["1", "3"], "not the one in")):
        with pytest.raises(SystemExit) as end:
            speed.main(attempts)
        assert problem in str(end.value)
    assert record.read_bytes() == before
    # The limits hold on one type of machine. Elsewhere, the comparison does not count.
    monkeypatch.setattr(speed, "cpu_model", lambda: "another one")
    monkeypatch.setattr(speed, "limits_hold_here", lambda: False)
    with pytest.raises(SystemExit) as end:
        speed.main(["2", "1"])
    assert end.value.code == 1 and record.read_bytes() == before
    assert "nothing here counts as gate 4" in capsys.readouterr().out
    (elsewhere,) = tmp_path.glob("speed-*.json")
    assert json.loads(elsewhere.read_bytes())["cpu"] == "another one"

    # Without attempts, it takes those that meet the error limits, and all of them need an accuracy.
    # The first two have the same model here.
    monkeypatch.setattr(speed, "limits_hold_here", lambda: True)
    add_entry(record, "attempt_started", {"attempt": 4})
    with pytest.raises(SystemExit) as end:
        speed.main([])
    assert end.value.code == "attempt 4 is not finished"
    add_entry(record, "attempt_started", {"attempt": 3})  # attempt 4 was given up
    for attempt, accurate in ((1, True), (3, False)):
        with pytest.raises(SystemExit) as end:
            speed.main([])
        assert end.value.code == f"first measure the accuracy of attempt {attempt}"
        model = record_of(record, "attempt_finished", attempt)["model_sha256"]
        about = {"model_sha256": model, "config_sha256": config["sha256"]}
        add_entry(record, "gate", {"gate": 3, "attempt": attempt, "passed": accurate, **about})
    with pytest.raises(SystemExit) as end:
        speed.main([])
    assert end.value.code == 1  # the stand-in is too slow with delta and vega
    first, second = read_record(record)[-2:]
    assert [entry["attempt"] for entry in (first, second)] == [1, 2]
    assert [entry["compared_with"] for entry in (first, second)] == [[2], [1]]
    assert first["comparison_sha256"] == second["comparison_sha256"]
    content = (tmp_path / first["comparison"]).read_bytes()
    assert measure.digest(content) == first["comparison_sha256"]
    comparison = json.loads(content)
    assert len(comparison["alo_search"]) == 2
    # The committed copy names the networks without a path of this machine, and the freeze script
    # of the results can read it.
    for part in ("pricers", "all_cores"):
        names = [line["setting"] for line in comparison[part] if line["method"] == "Network"]
        assert sorted(names) == ["attempt 1", "attempt 2"]
    assert str(tmp_path).encode() not in content
    assert sorted(comparison["left_out_near_the_boundary"]) == ["attempt 1", "attempt 2"]
    assert [line["attempt"] for line in comparison["networks"]] == [1, 2]
    for line in comparison["pricers"]:
        error, ns = freeze.price_and_time(line)
        assert error >= 0.0 and ns > 0.0
    for line in comparison["networks"]:
        assert {"rivals", "tables_as_good", "outside_the_trained_range"} < set(line)
    report = json.loads((tmp_path / "attempt-01/speed.json").read_text())
    rival = report["rivals"]["random: price"]["ALO"]
    assert rival["setting"] in {pricer.setting for pricer in settings}
    assert rival["break_even_prices"] == pytest.approx(4 * 10_000 / 900e-9)
    output = capsys.readouterr().out
    assert "gate 4 FAILED" in output and "every network has its entry in the record" in output

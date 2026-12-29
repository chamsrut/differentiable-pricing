"""Tests of the script that shows training attempts in MLflow, with a stand-in for MLflow."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import log_american_dividend_attempts as script  # noqa: E402

ENTITIES = SimpleNamespace(
    Param=lambda name, value: (name, value),
    Metric=lambda name, value, time, step: (name, value, time, step),
    RunTag=lambda name, value: (name, value),
)


class Client:
    """The few functions of MLflow that the script calls."""

    def __init__(self) -> None:
        self.runs: list[Any] = []
        self.calls: list[str] = []

    def search_runs(self, experiments: list[str], condition: str) -> list[Any]:
        assert experiments == ["7"]
        return [run for run in self.runs if condition == f"tags.attempt = '{run.number}'"]

    def create_run(self, experiment: str, start: int, tags: dict[str, str], run_name: str) -> Any:
        run = SimpleNamespace(
            number=tags["attempt"],
            info=SimpleNamespace(run_id=run_name, status="RUNNING", start=start, end=None),
            data=SimpleNamespace(tags=dict(tags), metrics={}, params={}, history=[], models=[]),
        )
        self.runs.append(run)
        return run

    def _run(self, identity: str) -> Any:
        return next(run for run in self.runs if run.info.run_id == identity)

    def log_batch(self, identity: str, metrics: Any = (), params: Any = (), tags: Any = ()) -> None:
        assert len(metrics) <= 1000  # the most that MLflow takes
        data = self._run(identity).data
        data.params.update(params)
        data.tags.update(tags)
        data.history += metrics
        data.metrics.update({name: value for name, value, _, _ in metrics})

    def log_metric(self, identity: str, name: str, value: float) -> None:
        self.calls.append(name)
        self._run(identity).data.metrics[name] = value

    def log_artifacts(self, identity: str, folder: str, place: str) -> None:
        self._run(identity).data.models.append((folder, place))

    def set_terminated(self, identity: str, status: str, end: int) -> None:
        self._run(identity).info.status, self._run(identity).info.end = status, end


def project(root: Path, entries: list[dict[str, Any]], steps: int) -> list[dict[str, Any]]:
    """Writes the record and the history of attempt 2, and reads them again."""
    (root / "docs").mkdir(exist_ok=True)
    (root / script.RECORD).write_text("".join(json.dumps(entry) + "\n" for entry in entries))
    folder = root / script.OUTPUT / "attempt-02"
    folder.mkdir(parents=True, exist_ok=True)
    lines = [{"step": k + 1, "seconds": 2.5 * k, "loss": 1.0 / (k + 1)} for k in range(steps)]
    (folder / "history.json").write_text(json.dumps({"steps": lines}))
    return script.read_attempts(root)


START = {
    **{name: "text" for name in script.ABOUT},
    **{"event": "attempt_started", "utc": "2027-01-02 03:04:05", "attempt": 2, "widths": [48]},
}
END = {
    **{"event": "attempt_finished", "utc": "2027-01-02 05:04:05", "attempt": 2, "weights": 2169},
    **{"validation_price_rmse": 1e-6, "selected_step": 230},
}


def test_a_running_attempt_can_be_watched(tmp_path: Path) -> None:
    earlier_gate = {"event": "gate", "gate": 1, "passed": True, "checks": {}}
    client = Client()
    (attempt,) = project(tmp_path, [earlier_gate, START], 230)
    assert script.add_attempt(client, ENTITIES, "7", attempt) == 230
    (run,) = client.runs
    assert run.data.params == {**dict.fromkeys(script.ABOUT, "text"), "widths": "[48]"}
    losses = [(value, time, step) for name, value, time, step in run.data.history if name == "loss"]
    assert [step for _, _, step in losses] == list(range(1, 231))
    assert losses[2] == (1.0 / 3.0, 1798859045000 + 5000, 3)
    assert run.info.start == 1798859045000

    # Only new steps are added.
    (attempt,) = project(tmp_path, [earlier_gate, START], 233)
    assert script.add_attempt(client, ENTITIES, "7", attempt) == 3
    assert script.add_attempt(client, ENTITIES, "7", attempt) == 0
    assert len([line for line in run.data.history if line[0] == "loss"]) == 233
    assert run.info.status == "RUNNING"
    assert len(client.runs) == 1


def test_results_and_gates_follow(tmp_path: Path) -> None:
    client = Client()
    check = {"value": 2e-8, "limit": 5e-7, "passed": True}
    gates = [
        {
            **{"event": "gate", "gate": 3, "attempt": 2, "passed": True},
            "checks": {"greeks": {"rho": check}},
        },
        {
            **{"event": "gate", "gate": 5, "attempt": 2, "passed": False},
            "checks": {"whole stock": {**check, "value": "nan"}},
        },
    ]
    (attempt,) = project(tmp_path, [START, END, *gates], 230)
    attempt["model"].mkdir()
    for _ in range(2):
        script.add_attempt(client, ENTITIES, "7", attempt)
    (run,) = client.runs
    found = {name: value for name, value in run.data.metrics.items() if "/" in name}
    assert str(found.pop("gate 5/whole stock")) == "nan"
    assert found == {
        "result/weights": 2169.0,
        "result/validation_price_rmse": 1e-6,
        "result/selected_step": 230.0,
        "gate 3/passed": 1.0,
        "gate 3/greeks/rho": 2e-8,
        "gate 5/passed": 0.0,
    }
    assert run.info.status == "FINISHED"
    assert run.info.end == 1798859045000 + 2 * 3600 * 1000
    assert run.data.models == [(str(attempt["model"]), "model")]


def test_the_committed_record_can_be_read() -> None:
    numbers = [attempt["number"] for attempt in script.read_attempts(ROOT)]
    assert numbers == sorted(set(numbers))

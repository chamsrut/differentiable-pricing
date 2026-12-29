#!/usr/bin/env python3
"""Show the training attempts of task 10C in MLflow.

    pip install mlflow
    python3 scripts/log_american_dividend_attempts.py [--root FOLDER] [--every SECONDS]

It reads the record of attempts and the history of each training run, and adds what is new to a
database, which `mlflow ui` shows. The files of the project count, and the database is only a view
of them. It can be deleted and made again at any time. FOLDER holds the files of the project, or a
copy of those that a rented machine sent. With --every, new steps are added again and again, so a
training run can be watched.

Apart from MLflow, this needs only Python 3.8 or newer.
"""

from __future__ import annotations

import argparse
import calendar
import json
import os
import re
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RECORD = "docs/american-dividend-attempts.jsonl"
OUTPUT = "artifacts/american-dividend-network-v1"
EXPERIMENT = "American options with cash dividends"
ABOUT = ("form", "widths", "reason", "seed", "training_rows", "cpu", "cores", "commit")
BATCH = 100  # steps in one call


def milliseconds(utc: str) -> int:
    return 1000 * calendar.timegm(time.strptime(utc, "%Y-%m-%d %H:%M:%S"))


def read_attempts(root: Path) -> list[dict[str, Any]]:
    """What the record and the histories say about each attempt that has started."""
    record = root / RECORD
    entries = [json.loads(line) for line in record.read_text().splitlines()]
    attempts = {}
    for entry in entries:
        if entry["event"] == "attempt_started":
            folder = root / OUTPUT / f"attempt-{entry['attempt']:02d}"
            history = folder / "history.json"
            attempts[entry["attempt"]] = {
                "number": entry["attempt"],
                "about": {name: str(entry[name]) for name in ABOUT},
                "start": milliseconds(entry["utc"]),
                "steps": json.loads(history.read_text())["steps"] if history.exists() else [],
                "results": {},
                "end": None,
                "model": folder / "model",
            }
        elif entry["event"] == "attempt_finished":
            attempt = attempts[entry["attempt"]]
            attempt["end"] = milliseconds(entry["utc"])
            names = ("weights", "validation_price_rmse", "selected_step")
            attempt["results"].update({f"result/{name}": float(entry[name]) for name in names})
        elif entry["event"] == "gate" and "attempt" in entry:
            gate = f"gate {entry['gate']}"
            results = attempts[entry["attempt"]]["results"]
            results[f"{gate}/passed"] = float(entry["passed"])
            for part, checks in entry["checks"].items():
                # Some gates have groups of checks, and others only checks.
                group = checks if "value" not in checks else {"": checks}
                for name, check in group.items():
                    results["/".join(filter(None, (gate, part, name)))] = float(check["value"])
    return [attempts[number] for number in sorted(attempts)]


def add_attempt(client: Any, entities: Any, experiment: str, attempt: dict[str, Any]) -> int:
    """Adds what the database does not have yet. Returns the number of new steps."""
    number = attempt["number"]
    found = client.search_runs([experiment], f"tags.attempt = '{number}'")
    if found:
        run = found[0]
    else:
        run = client.create_run(
            experiment,
            attempt["start"],
            tags={"attempt": str(number), "steps": "0"},
            run_name=f"attempt {number}",
        )
        parameters = [entities.Param(name, value) for name, value in attempt["about"].items()]
        client.log_batch(run.info.run_id, params=parameters)
    identity, done = run.info.run_id, int(run.data.tags["steps"])
    for first in range(done, len(attempt["steps"]), BATCH):
        steps = attempt["steps"][first : first + BATCH]
        client.log_batch(
            identity,
            metrics=[
                entities.Metric(name, float(value), at, step["step"])
                for step in steps
                for at in [attempt["start"] + round(1000 * step["seconds"])]
                for name, value in step.items()
                if name != "step"
            ],
            tags=[entities.RunTag("steps", str(first + len(steps)))],
        )
    for name, value in attempt["results"].items():
        name = re.sub(r"[^\w /-]", "", name)
        if run.data.metrics.get(name) != value:
            client.log_metric(identity, name, value)
    if attempt["end"] and run.info.status == "RUNNING":
        if attempt["model"].exists():
            client.log_artifacts(identity, str(attempt["model"]), "model")
        client.set_terminated(identity, "FINISHED", attempt["end"])
    return max(0, len(attempt["steps"]) - done)


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--every", type=float, metavar="SECONDS")
    options = parser.parse_args(arguments)
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    try:
        from mlflow import entities
        from mlflow.tracking import MlflowClient
    except ImportError:
        parser.exit(1, "MLflow is missing. Install it with: pip install mlflow\n")

    folder = (ROOT / OUTPUT).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    store = f"sqlite:///{folder / 'mlflow.db'}"
    client = MlflowClient(tracking_uri=store)
    known = client.get_experiment_by_name(EXPERIMENT)
    files = (folder / "mlflow-files").as_uri()
    experiment = known.experiment_id if known else client.create_experiment(EXPERIMENT, files)
    print(f"To see the runs: mlflow ui --backend-store-uri {store}", flush=True)
    while True:
        for attempt in read_attempts(options.root):
            new = add_attempt(client, entities, experiment, attempt)
            if new or not options.every:
                print(f"attempt {attempt['number']}: {new} new steps", flush=True)
        if not options.every:
            return
        time.sleep(options.every)


if __name__ == "__main__":
    main()

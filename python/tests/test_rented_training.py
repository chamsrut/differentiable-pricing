"""The script that trains networks on a rented machine, with stand-ins for all that takes long."""

from __future__ import annotations

import contextlib
import fcntl
import http.client
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path
from typing import Any

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import rented_training as script  # noqa: E402

KEY = "a-key"
ATTEMPT = "artifacts/american-dividend-network-v1/attempt-{:02d}"

# It adds one to its state five times. The file "bug" says what goes wrong with which attempt.
TRAINING = """
import fcntl, json, os, sys, time
from pathlib import Path

root, number = Path(__file__).resolve().parents[1], int(sys.argv[1])
folder = root / f"artifacts/american-dividend-network-v1/attempt-{number:02d}"
state, record = folder / "state.pt", root / "docs/american-dividend-attempts.jsonl"

def write(path, text):
    path.with_suffix(".partial").write_text(text)
    path.with_suffix(".partial").replace(path)

def add(event):
    lock = os.open(root / "docs", os.O_RDONLY)
    fcntl.flock(lock, fcntl.LOCK_EX)
    cores = len(os.sched_getaffinity(0))
    entry = {"event": event, "attempt": number, "rest": sys.argv[2:], "cores": cores}
    write(record, record.read_text() + json.dumps(entry) + "\\n")
    os.close(lock)

assert (root / "data/american-dividend-v1/manifest.json").exists()
bugs = (root / "bug").read_text() if (root / "bug").exists() else ""
if f"early {number}" in bugs:
    sys.exit("the dataset is wrong")
steps = int(state.read_text()) if state.exists() else 0
add("attempt_continued" if steps else "attempt_started")
print("the log of attempt", number, flush=True)
while steps < 5:
    steps += 1
    write(state, str(steps))
    line = lambda k: {"step": k, "seconds": 60.0 * k, "validation_price_rmse": 1.0 / k}
    lines = [line(k) for k in range(1, steps + 1)]
    write(folder / "history.json", json.dumps({"steps": lines}))
    if f"always {number}" in bugs and steps >= 3 or f"once {number}" in bugs and steps == 3:
        sys.exit(f"a bug in attempt {number}")
    while f"silent {number}" in bugs and steps == 3 or f"slow {number}" in bugs and steps >= 3:
        time.sleep(0.05)
        if "slow" in bugs:
            print("not yet", flush=True)
    time.sleep(0.05)
(folder / "model").mkdir(exist_ok=True)
(folder / "model/weights.bin").write_text(f"weights {number}")
(folder / "programs").mkdir(exist_ok=True)
(folder / "programs/large").write_text("nobody needs this")
add("attempt_finished")
"""
DATASET = """
import subprocess, sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
if "--small" in sys.argv:
    # Like the real one, it refuses a folder with files of another version.
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root)
    made_by = root / sys.argv[sys.argv.index("--output") + 1] / "commit"
    made_by.parent.mkdir(parents=True, exist_ok=True)
    if made_by.exists() and made_by.read_bytes() != commit:
        sys.exit("holds parts of another version")
    made_by.write_bytes(commit)
    sys.exit(0)
with (root.parent / "dataset runs").open("a") as runs:
    runs.write(" ".join(sys.argv[1:]) + "\\n")
manifest = root / "data/american-dividend-v1/manifest.json"
manifest.parent.mkdir(parents=True)
(manifest.parent / "final.npy").write_text("secret")
if "--expect" in sys.argv:
    assert Path(sys.argv[-1]).read_text() == "the manifest"
else:
    manifest.write_text("the manifest")
"""


def git(folder: Path, *arguments: str) -> str:
    about = ["-c", "user.name=T", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false"]
    done = subprocess.run(["git", *about, *arguments], cwd=folder, check=True, stdout=-1, text=True)
    return done.stdout.strip()


class Machine:
    """A computer of its own: a home folder with a copy of the repository, and the script there."""

    def __init__(
        self, folder: Path, github: Path, port: int, version: str = "HEAD", **variables: str
    ) -> None:
        self.home, self.address = folder, f"http://127.0.0.1:{port}"
        self.project = folder / "pricing"
        programs = {
            "venv/bin/python": f'[ "$1" = "-m" ] || exec {sys.executable} "$@"',
            "bin/ufw": "",
            "bin/cmake": "",
            "bin/ctest": 'echo "all tests passed" > "$HOME/tests.txt"',
        }
        for name, does in programs.items():
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            (folder / name).write_text(f"#!/bin/sh\n{does}\n")
            (folder / name).chmod(0o755)
        git(folder, "clone", "-q", "-b", "main", str(github), str(self.project))
        git(self.project, "checkout", "-q", "--detach", version)
        self.process = subprocess.Popen(
            [sys.executable, "scripts/rented_training.py"],
            cwd=self.project,
            env={
                **os.environ,
                **{"HOME": str(folder), "BRANCH": "main", "PORT": str(port)},
                **{"PATH": f"{folder / 'bin'}:{os.environ['PATH']}", "UPLOAD_KEY": KEY},
                **variables,
            },
            stdout=subprocess.DEVNULL,
            start_new_session=True,
        )

    def page(self, name: str) -> bytes:
        with urllib.request.urlopen(f"{self.address}/{name}", timeout=10) as answer:
            return answer.read()

    def status(self) -> dict[str, Any]:
        try:
            return json.loads(self.page("status.json"))
        except (OSError, http.client.HTTPException):  # it has just started, or starts again
            return {"waits_for_files": False, "saved": None, "done": False}

    def log(self) -> str:
        file = self.home / "results/log.txt"
        return file.read_text() if file.exists() else ""

    def wait(self, condition: Callable[[], bool]) -> None:
        end = time.monotonic() + 40
        while not condition():
            assert self.process.poll() is None and time.monotonic() < end, self.log()
            time.sleep(0.02)

    def files(self) -> dict[str, bytes]:
        return script.files_in(self.page("saved.tar.gz"))

    def upload(self, content: bytes, key: str) -> int:
        request = urllib.request.Request(f"{self.address}/saved.tar.gz", content, method="PUT")
        request.add_header("X-Signature", script.sign(content, key.encode()))
        try:
            with urllib.request.urlopen(request, timeout=10) as answer:
                return answer.status
        except urllib.error.HTTPError as error:
            return error.code

    def take_away(self) -> None:
        """Ends everything that runs on this machine."""
        with contextlib.suppress(ProcessLookupError):
            os.killpg(self.process.pid, signal.SIGKILL)
        self.process.wait()


@pytest.fixture
def github(tmp_path: Path) -> Path:
    """A repository with the real script, but nothing in it takes long."""
    folder = tmp_path / "github"
    (folder / "scripts").mkdir(parents=True)
    text = (SCRIPTS / "rented_training.py").read_text()
    done = "INSTALL = 'touch \"$HOME/installed\"'"
    text = re.sub(r'INSTALL = r""".*?"""', done, text, flags=re.S)
    text = re.sub(r"^(PAUSE|SECONDS_BETWEEN_\w+) = [\d.]+", r"\1 = 0.02", text, flags=re.M)
    text = re.sub(r"^MOST_SILENCE = [\d.]+", "MOST_SILENCE = 3.0", text, flags=re.M)
    text = text.replace("SHARES = 4 ", "SHARES = 1 ").replace("shares[share]", "shares[0]")
    (folder / "scripts/rented_training.py").write_text(text)
    (folder / "scripts/train_american_dividend_network.py").write_text(TRAINING)
    (folder / "scripts/generate_american_dividend_dataset.py").write_text(DATASET)
    (folder / "docs").mkdir()
    (folder / script.RECORD).write_text('{"event": "gate"}\n')
    (folder / ".gitignore").write_text("/data/\n/artifacts/\n*.partial\n")
    git(folder, "init", "-q", "-b", "main")
    git(folder, "add", "-A")
    git(folder, "commit", "-q", "-m", "a start")
    return folder


@pytest.fixture
def start(tmp_path: Path, github: Path, free_port: int) -> Iterator[Callable[..., Machine]]:
    machines: list[Machine] = []

    def another(**variables: str) -> Machine:
        number = len(machines) + 1
        machines.append(Machine(tmp_path / f"machine-{number}", github, free_port, **variables))
        return machines[-1]

    yield another
    for machine in machines:
        machine.take_away()


@pytest.fixture
def free_port() -> int:
    with script.Server(("127.0.0.1", 0), script.Visit) as server:
        return server.server_address[1]


def events(files: dict[str, bytes], number: int) -> list[str]:
    entries = [json.loads(line) for line in files[script.RECORD].splitlines()]
    return [each["event"] for each in entries if each.get("attempt") == number]


def test_a_whole_training(start):
    machine = start()
    machine.wait(lambda: machine.status()["done"])
    files = machine.files()
    each = ("history.json", "log.txt", "model/weights.bin", "state.pt")
    expected = {f"{ATTEMPT.format(number)}/{name}" for number in range(1, 5) for name in each}
    assert set(files) == {script.RECORD, f"{script.DATASET}/manifest.json", *expected}
    for number in range(1, 5):
        assert events(files, number) == ["attempt_started", "attempt_finished"]
        assert files[f"{ATTEMPT.format(number)}/state.pt"] == b"5"
        assert files[f"{ATTEMPT.format(number)}/model/weights.bin"] == b"weights %d" % number
    log = machine.log()
    assert re.search(r"^[-\d]+ [:\d]+ all done$", log, re.M)
    assert log.index("all tests passed") < log.index("attempt 1 has started")
    assert re.search(r"attempt \d: step \d after \d min, best price RMSE \d", log)
    assert machine.page("log.txt").decode() == log
    assert (machine.home / "dataset runs").read_text() == "\n"  # the whole dataset
    shown = {path.name for path in (machine.home / "results").iterdir()}
    assert shown == {"log.txt", "saved.tar.gz", "status.json"}


def test_another_machine_goes_on(start):
    first = start()
    first.wait(lambda: first.status()["saved"] is not None)
    content = first.page("saved.tar.gz")
    first.take_away()
    saved = script.files_in(content)

    second = start(WAITS_FOR_FILES="yes")
    second.wait(lambda: second.status()["waits_for_files"])
    assert second.upload(content, "another key") == 403
    assert second.upload(b"", KEY) == 403
    assert "got" not in second.log() and second.status()["waits_for_files"]
    assert second.upload(content, KEY) == 204
    second.wait(lambda: second.status()["done"])
    files = second.files()
    assert files[script.RECORD].startswith(saved[script.RECORD])
    for number in range(1, 5):
        before = events(saved, number)
        after = []
        if before[-1:] != ["attempt_finished"]:
            has_state = f"{ATTEMPT.format(number)}/state.pt" in saved
            after = ["attempt_continued" if has_state else "attempt_started", "attempt_finished"]
        assert events(files, number) == before + after
    runs = (second.home / "dataset runs").read_text()
    if b"attempt_started" in saved[script.RECORD]:
        assert runs.startswith("--partitions train validation --expect ")
    assert not second.status()["waits_for_files"]


def change(github: Path, bugs: str, **files: str) -> str:
    """A new commit on the branch."""
    (github / "bug").write_text(bugs)
    for name, text in files.items():
        (github / f"scripts/{name}.py").write_text(text)
    git(github, "add", "-A")
    git(github, "commit", "-q", "-m", "a change")
    return git(github, "rev-parse", "HEAD")


WAITS = "it failed, and only starts again when main has a new commit"


def test_one_failure_does_not_stop_the_others(start, github):
    change(github, bugs="always 2, once 3")
    machine = start()
    machine.wait(lambda: machine.status()["done"])
    log = machine.log()
    assert log.count("attempt 2 has failed, with these last lines:") == script.MOST_STARTS
    assert log.count("attempt 3 has failed, with these last lines:") == 1
    assert "a bug in attempt 2" in log and "a bug in attempt 3" in log
    assert re.search(r"^[-\d]+ [:\d]+ done, but these attempts have failed: 2$", log, re.M)
    files = machine.files()
    assert events(files, 2) == ["attempt_started", *["attempt_continued"] * 2]
    assert events(files, 3) == ["attempt_started", "attempt_continued", "attempt_finished"]
    for number in (1, 4):
        assert events(files, number) == ["attempt_started", "attempt_finished"]


def test_all_go_on_after_a_correction(start, github):
    change(github, bugs="always 1, always 2, always 3, always 4")
    machine = start()
    machine.wait(lambda: WAITS in machine.log())
    assert "no attempt has finished, and these have failed: " in machine.log()
    assert not machine.status()["done"]
    before = ["attempt_started", *["attempt_continued"] * (script.MOST_STARTS - 1)]
    assert [events(machine.files(), number) for number in range(1, 5)] == [before] * 4

    change(github, bugs="none")
    machine.wait(lambda: machine.status()["done"])
    files = machine.files()
    for number in range(1, 5):
        assert events(files, number) == [*before, "attempt_continued", "attempt_finished"]
        assert files[f"{ATTEMPT.format(number)}/state.pt"] == b"5"
    assert (machine.home / "dataset runs").read_text() == "\n"  # only once


def test_a_correction_reaches_a_failed_attempt_while_the_others_run(start, github):
    change(github, bugs="always 2, slow 1, slow 3, slow 4")
    machine = start()
    failure = "attempt 2 only starts again when main has a new commit"
    machine.wait(lambda: failure in machine.log())
    time.sleep(0.1)
    assert WAITS not in machine.log() and not machine.status()["done"]
    change(github, bugs="none")
    machine.wait(lambda: machine.status()["done"])
    assert "all attempts go on with the new commit on main" in machine.log()
    assert WAITS not in machine.log()
    files = machine.files()
    for number in (1, 3, 4):
        expected = ["attempt_started", "attempt_continued", "attempt_finished"]
        assert events(files, number) == expected
    continued = ["attempt_continued"] * script.MOST_STARTS
    assert events(files, 2) == ["attempt_started", *continued, "attempt_finished"]


def saved_by_another_machine(github: Path, *entries: dict[str, Any]) -> bytes:
    lines = "".join(json.dumps(entry) + "\n" for entry in entries).encode()
    record = (github / script.RECORD).read_bytes() + lines
    manifest = f"{script.DATASET}/manifest.json"
    return script.pack_files({script.RECORD: record, manifest: b"the manifest"})


def test_an_attempt_that_finished_elsewhere_does_not_hide_a_failure(start, github):
    change(github, bugs="always 1, always 2, always 3")
    done = [{"event": f"attempt_{what}", "attempt": 4} for what in ("started", "finished")]
    machine = start(WAITS_FOR_FILES="yes")
    machine.wait(lambda: machine.status()["waits_for_files"])
    assert machine.upload(saved_by_another_machine(github, *done), KEY) == 204
    machine.wait(lambda: WAITS in machine.log())
    assert not machine.status()["done"]
    change(github, bugs="none")
    machine.wait(lambda: machine.status()["done"])
    files = machine.files()
    assert events(files, 4) == ["attempt_started", "attempt_finished"]
    assert all(events(files, number)[-1] == "attempt_finished" for number in range(1, 5))


def test_a_machine_never_goes_back_to_an_older_version(start, github):
    """The copy on the owner's computer lacks the correction that the last machine had."""
    every = "always 1, always 2, always 3, always 4"
    first = change(github, bugs=every)
    second = change(github, bugs="none")
    change(github, bugs=every)  # nobody has asked for this one yet
    entry = {"event": "attempt_started", "attempt": 1, "commit": second}
    machine = start(version=first, WAITS_FOR_FILES="yes")
    machine.wait(lambda: machine.status()["waits_for_files"])
    assert machine.upload(saved_by_another_machine(github, entry), KEY) == 204
    machine.wait(lambda: machine.status()["done"])
    assert f"the last machine had a newer version: {second}" in machine.log()
    assert git(machine.project, "rev-parse", "HEAD") == second
    assert "has failed" not in machine.log()


def test_a_newer_version_stays(start, github):
    first = git(github, "rev-parse", "HEAD")
    second = change(github, bugs="none")
    machine = start(WAITS_FOR_FILES="yes")
    machine.wait(lambda: machine.status()["waits_for_files"])
    entry = {"event": "attempt_started", "attempt": 1, "commit": first}
    assert machine.upload(saved_by_another_machine(github, entry), KEY) == 204
    machine.wait(lambda: machine.status()["done"])
    assert git(machine.project, "rev-parse", "HEAD") == second


def test_a_record_that_does_not_fit_is_noticed_first(start, github):
    machine = start(WAITS_FOR_FILES="yes")
    machine.wait(lambda: machine.status()["waits_for_files"])
    files = {script.RECORD: b'{"event": "another"}\n'}
    assert machine.upload(script.pack_files(files), KEY) == 204
    machine.wait(lambda: WAITS in machine.log())
    assert "do not fit together" in machine.log()
    assert not (machine.home / "installed").exists()


def test_a_silent_attempt_starts_again(start, github):
    change(github, bugs="silent 2")
    machine = start()
    machine.wait(lambda: machine.status()["done"])
    assert machine.log().count("attempt 2 does not answer any more") == 1
    assert re.search(r"^[-\d]+ [:\d]+ all done$", machine.log(), re.M)
    files = machine.files()
    assert events(files, 2) == ["attempt_started", "attempt_continued", "attempt_finished"]


def test_it_waits_for_a_version_that_starts(start, github):
    change(github, bugs="always 1, always 2, always 3, always 4")
    good = (github / "scripts/rented_training.py").read_text()
    machine = start()
    machine.wait(lambda: WAITS in machine.log())
    change(github, bugs="none", rented_training="this is no program\n")
    machine.wait(lambda: "this did not work" in machine.log())
    assert not machine.status()["done"] and b"no attempt" in machine.page("log.txt")
    change(github, bugs="none", rented_training=good)
    machine.wait(lambda: machine.status()["done"])


def test_a_correction_may_change_the_dataset_before_the_first_attempt(start, github):
    change(github, bugs="early 1, early 2, early 3, early 4")
    machine = start()
    machine.wait(lambda: WAITS in machine.log())
    assert "the dataset is wrong" in machine.log()
    change(github, bugs="none")
    machine.wait(lambda: machine.status()["done"])
    assert (machine.home / "dataset runs").read_text() == "\n\n"  # twice, and the whole one


def test_visitors_cannot_keep_the_machine_busy(tmp_path, monkeypatch):
    (tmp_path / "log.txt").write_text("the log")
    monkeypatch.setattr(script, "MOST_VISITORS", threading.active_count() + 4)
    monkeypatch.setattr(script.Visit, "timeout", 0.5)
    pages = partial(script.Visit, directory=str(tmp_path))
    with script.Server(("127.0.0.1", 0), pages) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        silent = [socket.create_connection(server.server_address, 10) for _ in range(20)]
        assert threading.active_count() <= script.MOST_VISITORS + 1
        assert [each.recv(1) for each in silent] == [b""] * 20  # it hangs up
        address = f"http://127.0.0.1:{server.server_address[1]}/log.txt"
        with urllib.request.urlopen(address, timeout=10) as answer:
            assert answer.read() == b"the log"
        for each in silent:
            each.close()
        server.shutdown()


def test_the_archive_waits_for_the_record(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / script.RECORD).write_text("old\n")
    found: list[bytes] = []
    lock = os.open(tmp_path / "docs", os.O_RDONLY)
    fcntl.flock(lock, fcntl.LOCK_EX)
    thread = threading.Thread(target=lambda: found.append(script.pack(tmp_path)))
    thread.start()
    time.sleep(0.1)
    assert not found
    (tmp_path / script.RECORD).write_text("old\nnew\n")
    os.close(lock)
    thread.join(10)
    assert script.files_in(found[0]) == {script.RECORD: b"old\nnew\n"}
    assert script.pack(tmp_path) == found[0]


def test_one_record_must_continue_the_other():
    assert script.newest_record(b"a\n", b"a\nb\n") == b"a\nb\n"
    assert script.newest_record(b"a\nb\n", b"a\n") == b"a\nb\n"
    with pytest.raises(ValueError, match="do not fit together"):
        script.newest_record(b"a\nb\n", b"a\nc\n")


@pytest.mark.parametrize("neighbours", [True, False])
def test_each_attempt_gets_whole_cores_on_one_chip(neighbours, tmp_path):
    """360 threads as on the machine at Verda. The two of a core are next to each other, or not."""
    owner = {}
    for cpu in range(360):
        chip = cpu // 180
        core = cpu // 2 if neighbours else chip * 90 + cpu % 90
        owner[cpu] = (chip, core)
    for cpu, about in owner.items():
        threads = [other for other, same in owner.items() if same == about]
        folder = tmp_path / f"cpu{cpu}/topology"
        folder.mkdir(parents=True)
        (folder / "physical_package_id").write_text(f"{about[0]}\n")
        listed = ("-" if neighbours else ",").join(map(str, threads))
        (folder / "thread_siblings_list").write_text(f"{listed}\n")
    (tmp_path / "cpufreq").mkdir()
    shares = script.shares_of_the_machine(4, tmp_path)
    cpus = []
    for share in shares:
        numbers = set()
        for part in share.split(","):
            first, _, last = part.partition("-")
            numbers |= set(range(int(first), int(last or first) + 1))
        assert len(numbers) == 90
        assert len({owner[number] for number in numbers}) == 45
        assert len({owner[number][0] for number in numbers}) == 1
        cpus += numbers
    assert sorted(cpus) == list(range(360))
    with pytest.raises(ValueError, match="too few"):
        script.shares_of_the_machine(181, tmp_path)


def test_it_finds_the_cores_of_this_machine():
    (share,) = script.shares_of_the_machine(1)
    count = "import os; print(len(os.sched_getaffinity(0)))"
    command = ["taskset", "-c", share, sys.executable, "-c", count]
    shown = subprocess.run(command, stdout=subprocess.PIPE, check=True)
    assert int(shown.stdout) == len(os.sched_getaffinity(0))


def test_the_commands_for_a_new_machine_are_valid():
    for commands in (script.INSTALL, script.PREPARE):
        subprocess.run(["bash", "-n", "-c", commands], check=True)
    assert shutil.which("taskset")
    assert "--no-tests=error" in script.PREPARE  # or a wrong name would pass as a success
    root = SCRIPTS.parent
    for name in re.findall(r"(?:scripts|cpp|configs)/[\w/.]+", script.INSTALL + script.PREPARE):
        assert (root / name).exists(), name

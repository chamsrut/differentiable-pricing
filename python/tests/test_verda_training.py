"""The training on a rented machine must survive the loss of that machine."""

from __future__ import annotations

import json
import os
import re
import stat
import time
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import pytest
from verda_imitation import (
    COMMIT,
    FAILURE,
    START,
    Verda,
    answers,
    imitation_of_verda,
    load,
    signals_as_before,
)

DONE = START + "2026-12-28 11:15:00 all done\n"
RECORD = "docs/american-dividend-attempts.jsonl"
STATE = "artifacts/american-dividend-network-v1/attempt-01/state.pt"
STARTED = b'{"event": "attempt_started", "attempt": 1}\n'
CONTINUED = b'{"event": "attempt_continued", "attempt": 1}\n'


def finished(*numbers: int) -> bytes:
    entries = [{"event": "attempt_finished", "attempt": number} for number in numbers]
    return b"".join(json.dumps(entry).encode() + b"\n" for entry in entries)


class Machines:
    """What the rented machines show and take, besides their logs."""

    def __init__(self, script: ModuleType, folder: Path) -> None:
        self.rented = script.rented_training
        self.project = folder / "on the machine"
        self.key = folder / "copies/key"
        self.archives: dict[str, bytes] = {}
        self.done: set[str] = set()
        self.waiting: set[str] = set()
        self.uploads: list[tuple[str, bytes, str]] = []
        self.damaged = 0  # so many copies are not complete

    def train(self, machine: str, record: bytes, state: bytes) -> None:
        """The files on this machine have changed."""
        for name, content in ((RECORD, record), (STATE, state)):
            self.rented.write(self.project / name, content)
        self.archives[machine] = self.rented.pack(self.project)

    def page(self, machine: str, name: str) -> tuple[int, bytes]:
        archive = self.archives.get(machine)
        if name == "status.json":
            status = {
                "waits_for_files": machine in self.waiting,
                "saved": self.rented.sign(archive, self.key.read_bytes()) if archive else None,
                "done": machine in self.done,
            }
            return 200, json.dumps(status).encode()
        assert name == "saved.tar.gz" and archive is not None
        if self.damaged:
            self.damaged -= 1
            return 200, archive[:-1]
        return 200, archive

    def upload(self, machine: str, name: str, content: bytes, signature: str) -> int:
        assert name == "saved.tar.gz"
        self.uploads.append((machine, content, signature))
        self.waiting.discard(machine)
        self.archives[machine] = content
        return 204


@pytest.fixture
def verda() -> Iterator[Verda]:
    with imitation_of_verda() as imitation:
        yield imitation


@pytest.fixture
def script(verda: Verda, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[ModuleType]:
    monkeypatch.setattr("builtins.input", lambda prompt: "y")
    module = load("verda_training", verda, tmp_path, monkeypatch)
    monkeypatch.setattr(module, "ROOT", tmp_path / "project")
    monkeypatch.setattr(module, "PAUSED", "")
    module.rented_training.write(module.ROOT / RECORD, b"")
    folder = tmp_path / "copies"
    module.main = lambda: module.verda_rental.main(module.Training(folder), "")
    with signals_as_before(module):
        yield module


@pytest.fixture
def machines(script: ModuleType, verda: Verda, tmp_path: Path) -> Machines:
    machines = Machines(script, tmp_path)
    verda.other_page = machines.page
    verda.after_an_upload = machines.upload
    return machines


def copies(tmp_path: Path) -> dict[str, bytes]:
    folder = tmp_path / "copies"
    return {name: (folder / name).read_bytes() for name in (RECORD, STATE)}


def variables(order: dict) -> dict[str, str]:
    return dict(re.findall(r"--setenv=(\w+)=(\S*) ", order["startup_script"]))


def test_the_whole_training(script, verda, machines, tmp_path, capsys):
    machines.damaged = 2
    steps = [
        lambda: machines.train("machine-1", STARTED, b"first state"),
        lambda: machines.train("machine-1", STARTED + finished(1, 2, 3, 4), b"last state"),
        lambda: machines.done.add("machine-1"),
    ]
    verda.after_a_log = lambda text: steps.pop(0)() if steps else None
    assert script.main() == 0
    assert copies(tmp_path) == {RECORD: STARTED + finished(1, 2, 3, 4), STATE: b"last state"}
    assert (tmp_path / "copies/saved.tar.gz").read_bytes() == machines.archives["machine-1"]
    assert (tmp_path / "copies/log.txt").read_text() == START
    (order,) = verda.orders()
    assert order["hostname"] == order["os_volume"]["name"] == "pricing-training"
    last_line = order["startup_script"].splitlines()[-1]
    assert last_line.startswith("systemd-run --unit=pricing-training -p LimitNOFILE=65536 --setenv")
    assert f"checkout -q --detach {COMMIT}\n" in order["startup_script"]
    assert last_line.endswith(" python3 /root/pricing/scripts/rented_training.py")
    given = variables(order)
    assert given == {"UPLOAD_KEY": (tmp_path / "copies/key").read_text(), "WAITS_FOR_FILES": ""}
    assert re.fullmatch("[0-9a-f]{64}", given["UPLOAD_KEY"])
    shown = capsys.readouterr().out
    assert "probably takes two and a quarter hours" in shown
    assert "some attempts have failed" not in shown
    assert shown.count("To watch the training curves") == 1
    assert "Nothing of this training is left at Verda." in shown
    assert not machines.uploads and not verda.left()


def test_another_machine_goes_on_with_the_saved_files(script, verda, machines, tmp_path):
    """Verda takes the first machine away after it has saved something."""
    verda.logs = [[START, START, "taken away"], [START]]

    def after_a_log(text: str) -> None:
        if len(verda.machines) == 1:
            machines.train("machine-1", STARTED, b"half a training")
        elif not machines.uploads:
            machines.waiting.add("machine-2")
        else:
            machines.train("machine-2", STARTED + CONTINUED + finished(1), b"all of it")
            machines.done.add("machine-2")

    verda.after_a_log = after_a_log
    first_copy = {}
    train = machines.upload

    def upload(machine: str, name: str, content: bytes, signature: str) -> int:
        first_copy.update(copies(tmp_path))
        key = variables(verda.orders()[-1])["UPLOAD_KEY"].encode()
        assert script.rented_training.is_signed(content, signature, key)
        assert not script.rented_training.is_signed(content + b"x", signature, key)
        return train(machine, name, content, signature)

    verda.after_an_upload = upload
    assert script.main() == 0
    assert first_copy == {RECORD: STARTED, STATE: b"half a training"}
    ((machine, content, _),) = machines.uploads
    assert machine == "machine-2"
    assert script.rented_training.files_in(content) == first_copy
    first, second = map(variables, verda.orders())
    assert first["UPLOAD_KEY"] == second["UPLOAD_KEY"]
    assert (first["WAITS_FOR_FILES"], second["WAITS_FOR_FILES"]) == ("", "yes")
    assert copies(tmp_path)[STATE] == b"all of it"
    assert not verda.left()


def test_a_later_start_goes_on_as_well(script, verda, machines, monkeypatch):
    """The computer was off in between, and the user wants no second machine at first."""
    verda.logs = [[START, START, "taken away"], [START]]
    verda.after_a_log = lambda text: machines.train("machine-1", STARTED, b"a state")
    answers(monkeypatch, ("Rent it now?", "y"), ("Rent it now?", "n"))
    assert script.main() == 1
    assert len(verda.orders()) == 1 and not verda.left()

    answers(monkeypatch, ("Rent it now?", "y"))
    machines.waiting.add("machine-2")
    verda.after_a_log = lambda text: machines.done.add("machine-2") if machines.uploads else None
    assert script.main() == 0
    assert variables(verda.orders()[1])["WAITS_FOR_FILES"] == "yes"
    assert [machine for machine, _, _ in machines.uploads] == ["machine-2"]


def test_nothing_is_rented_for_a_finished_training(script, verda, machines, capsys):
    """The machine is taken away after its last result was copied, but before it says so."""
    verda.logs = [[START, START, "taken away"]]
    verda.after_a_log = lambda text: machines.train("machine-1", finished(1, 2, 3, 4), b"the end")
    assert script.main() == 0
    assert script.main() == 0
    assert len(verda.orders()) == 1 and not verda.left()
    assert "so no machine is needed" in capsys.readouterr().out


def test_nothing_is_rented_during_a_pause(script, verda, monkeypatch, capsys):
    monkeypatch.setattr(script, "PAUSED", "Please wait.")
    assert script.main() == 1
    assert "Please wait." in capsys.readouterr().out
    assert not verda.orders()


def test_an_unfinished_attempt_needs_a_machine(script, tmp_path):
    training = script.Training(tmp_path / "copies")
    assert not training.is_finished()
    record = tmp_path / "copies" / RECORD
    record.parent.mkdir()
    record.write_bytes(finished(1, 2, 4))
    assert not training.is_finished()
    record.write_bytes(finished(3, 1, 2, 4))
    assert training.is_finished()


def test_no_machine_is_rented_if_it_could_not_go_on(script, verda, machines, tmp_path, capsys):
    training = script.Training(tmp_path / "copies")
    machines.train("no machine", STARTED, b"a state")
    archive = machines.archives["no machine"]
    training.archive.write_bytes(archive[: len(archive) // 2])
    assert script.main() == 1
    assert "no machine can go on with " in capsys.readouterr().out
    training.archive.write_bytes(archive)
    (script.ROOT / RECORD).write_bytes(b'{"event": "gate"}\n')
    assert script.main() == 1
    assert "do not fit together" in capsys.readouterr().out
    assert not verda.orders()


def test_an_old_machine_gets_no_more_time(script, verda, machines, monkeypatch, tmp_path, capsys):
    """The computer was off for hours. The files of this time are copied all the same."""
    verda.logs = [[START + "2026-12-28 12:01:00 attempt 1: no step yet\n"]]
    verda.add("pricing-training", "pricing-training")
    script.Training(tmp_path / "copies").key()
    machines.train("machine-1", STARTED, b"a state")
    machines.damaged = 1
    answers(monkeypatch, ("Go on with the training there?", "y"))
    assert script.main() == 1
    assert copies(tmp_path) == {RECORD: STARTED, STATE: b"a state"}
    assert "the time limit is reached" in capsys.readouterr().out
    assert not verda.orders() and not verda.left()


def test_it_says_if_an_attempt_has_failed(script, verda, machines, capsys):
    machines.train("machine-1", STARTED + finished(1, 2, 4), b"a state")
    machines.done.add("machine-1")
    assert script.main() == 0
    assert "But some attempts have failed" in capsys.readouterr().out


def test_only_the_user_can_read_the_key(script, tmp_path):
    training = script.Training(tmp_path / "copies")
    (tmp_path / "copies/key.partial").touch(0o600)  # the computer went off while it was written
    assert re.fullmatch(b"[0-9a-f]{64}", training.key())
    assert training.key() == script.Training(tmp_path / "copies").key()
    assert stat.S_IMODE(os.stat(tmp_path / "copies/key").st_mode) == 0o600


def test_a_copy_that_the_machine_has_not_signed_changes_nothing(script, machines, tmp_path):
    training = script.Training(tmp_path / "copies")
    content = machines.rented.pack_files({RECORD: STARTED})
    script.page = lambda address, asked: content
    with pytest.raises(OSError, match="is damaged"):
        training.fetch("an address", machines.rented.sign(content, b"another key"))
    assert not training.archive.exists() and not (tmp_path / "copies" / RECORD).exists()
    training.fetch("an address", machines.rented.sign(content, training.key()))
    assert (tmp_path / "copies" / RECORD).read_bytes() == STARTED


@pytest.mark.parametrize("name", ["../outside", "/tmp/outside", f"{STATE}/../outside", "key"])
def test_a_machine_can_only_send_the_files_of_a_training(name, script, machines, tmp_path):
    training = script.Training(tmp_path / "copies")
    content = machines.rented.pack_files({name: b"anything"})
    script.page = lambda address, asked: content
    with pytest.raises(ValueError, match="does not belong"):
        training.fetch("an address", machines.rented.sign(content, training.key()))
    assert not training.archive.exists()


def test_lasting_trouble_is_shown_once(script, verda, machines, monkeypatch, capsys):
    """The log still comes, but no copy of the files."""
    monkeypatch.setattr(script.verda_rental, "MINUTES_TO_WARN", 0.5)
    machines.damaged = 10**6
    machines.train("machine-1", STARTED, b"a state")
    start = time.monotonic()

    def after_a_log(text: str) -> None:
        if time.monotonic() > start + 0.5:
            machines.damaged = 0
            machines.done.add("machine-1")

    verda.after_a_log = after_a_log
    assert script.main() == 0
    shown = capsys.readouterr().out
    assert shown.count("something has been wrong with the machine") == 1
    assert "the copy of its files is damaged. It still costs money" in shown


def test_a_failure_on_the_machine_is_shown(script, verda, machines, capsys):
    verda.logs = [[START, START + FAILURE, START + FAILURE + DONE]]
    verda.after_a_log = lambda text: machines.done.add("machine-1") if DONE in text else None
    assert script.main() == 0
    shown = capsys.readouterr().out
    assert "This has failed. Put the last lines above into the chat" in shown
    assert "180 minutes in any case" in shown

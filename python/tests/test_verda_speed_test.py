"""The scripts that rent a machine must never leave one behind, and never reveal the secret."""

from __future__ import annotations

import fcntl
import hashlib
import os
import signal
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from verda_imitation import (
    FAILURE,
    QUICK,
    SCRIPTS,
    SECRET,
    START,
    Verda,
    answers,
    imitation_of_verda,
    load,
    signals_as_before,
)

NAME = "pricing-speed-test"
RESULTS = b"the results of the speed test"
CHECKSUM = hashlib.sha256(RESULTS).hexdigest()
ARCHIVE = "results-092500.tar.gz"
MORE = START + "0.3 µs per price\n"
END = f"{CHECKSUM}  {ARCHIVE}\n2026-12-28 09:25:00 all done\n"


@pytest.fixture
def verda() -> Iterator[Verda]:
    with imitation_of_verda() as imitation:
        imitation.logs = [[START, MORE, MORE + END]]
        imitation.bad_copies = []
        imitation.other_page = lambda machine_id, name: (
            imitation.bad_copies.pop(0) if imitation.bad_copies else (200, RESULTS)
        )
        yield imitation


@pytest.fixture
def questions(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """What the script has asked. A test can set the answers, which are yes otherwise."""
    asked: list[str] = []

    def ask(prompt: str) -> str:
        asked.append(prompt)
        return "y"

    monkeypatch.setattr("builtins.input", ask)
    return asked


@pytest.fixture
def script(
    verda: Verda, questions: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[ModuleType]:
    module = load("verda_speed_test", verda, tmp_path, monkeypatch)
    module.main = lambda: module.verda_rental.main(module.SpeedTest(), "")
    with signals_as_before(module):
        yield module


def test_the_whole_test(script, verda, questions, tmp_path, capsys):
    assert script.main() == 0
    assert (tmp_path / ARCHIVE).read_bytes() == RESULTS
    assert (tmp_path / "speed-test-log.txt").read_text() == MORE + END
    assert len(questions) == 1 and not verda.left()
    (order,) = verda.orders()
    assert order["is_spot"] is order["spot_min_commitment"] is True
    assert order["expected_price_per_hour"] == order["max_price_per_hour"] == 1.728
    assert order["location_code"] == "FIN-02" and order["ssh_key_ids"] == ["key-1"]
    assert order["image"] == "24.04.base"
    assert order["os_volume"]["on_spot_discontinue"] == "delete_permanently"
    assert order["startup_script"].startswith("#!/bin/bash\n")
    assert "scripts/rented_speed_test.sh" in order["startup_script"]
    shown = capsys.readouterr()
    assert SECRET not in shown.out + shown.err
    assert "costs at most 1.728 USD an hour" in shown.out and MORE + END in shown.out
    assert "Nothing of this test is left" in shown.out
    assert SECRET not in "".join(each.read_text() for each in tmp_path.iterdir())


@pytest.mark.parametrize("answer", ["", "n", "no", "maybe"])
def test_it_rents_nothing_without_a_yes(answer, script, verda, monkeypatch):
    answers(monkeypatch, ("Rent it now?", answer))
    assert script.main() == 1
    assert not verda.orders()


def test_it_rents_nothing_with_wrong_credentials(script, verda, monkeypatch, capsys):
    monkeypatch.setenv("VERDA_CLIENT_SECRET", "wrong")
    assert script.main() == 1
    assert not verda.orders()
    assert "Invalid client secret" in capsys.readouterr().out


def test_only_one_window_at_a_time(script, verda, tmp_path, capsys):
    with (tmp_path / f"{NAME}-{os.getuid()}.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert script.main() == 1
    assert "another window" in capsys.readouterr().out
    assert not verda.requests


def test_another_machine_can_follow_if_one_is_taken_away(script, verda, questions, tmp_path):
    verda.logs = [[START, "taken away"], [START, START + END]]
    assert script.main() == 0
    assert len(verda.orders()) == len(questions) == 2 and not verda.left()
    assert (tmp_path / ARCHIVE).read_bytes() == RESULTS


def test_no_other_machine_follows_without_a_yes(script, verda, monkeypatch):
    verda.logs = [[START, "taken away"]]
    answers(monkeypatch, ("Rent it now?", "y"), ("Rent it now?", "n"))
    assert script.main() == 1
    assert len(verda.orders()) == 1 and not verda.left()


def test_no_other_machine_follows_if_something_is_left(script, verda, monkeypatch, capsys):
    verda.logs = [[START, "taken away"]]
    verda.disk_stays_forever = True
    monkeypatch.setattr(script.verda_rental, "MINUTES_TO_DELETE", 2.0)
    assert script.main() == 1
    assert len(verda.orders()) == 1
    assert "MAY STILL COST MONEY" in capsys.readouterr().out


def test_it_goes_on_with_a_machine_from_an_earlier_start(script, verda, questions):
    verda.add(NAME, NAME)
    verda.add("a machine for something else", "its disk")
    assert script.main() == 0
    assert len(questions) == 1 and not verda.orders()
    assert verda.left() == ["machine-2", "disk-2"]


@pytest.mark.parametrize(
    "status, question", [("running", "Go on with the test there?"), ("deleting", "Rent it now?")]
)
def test_a_no_deletes_what_an_earlier_start_left(status, question, script, verda, monkeypatch):
    verda.add(NAME, NAME, status)
    answers(monkeypatch, (question, "n"))
    assert script.main() == 1
    assert not verda.orders() and not verda.left()


def test_it_only_deletes_if_told_so(script, verda, questions, tmp_path, monkeypatch):
    verda.broken_lists = 3  # so it is not clear at once that there is something to delete
    verda.add(NAME, NAME)
    verda.add("a machine for something else", "its disk")
    (tmp_path / "speed-test-log.txt").write_text("an earlier log")
    monkeypatch.setattr(sys, "argv", ["verda_speed_test.py", "--delete"])
    assert script.main() == 0
    assert not questions and not verda.orders()
    assert verda.left() == ["machine-2", "disk-2"]
    assert (tmp_path / "speed-test-log.txt").read_text() == "an earlier log"


def test_a_disk_without_its_machine_is_deleted(script, verda, monkeypatch):
    for name in (NAME, "another disk"):
        verda.add("already gone", name, "discontinued")
    monkeypatch.setattr(sys, "argv", ["verda_speed_test.py", "--delete"])
    assert script.main() == 0
    assert verda.left() == ["disk-2"]


def test_it_waits_until_a_machine_is_free(script, verda, capsys):
    verda.answers = [(503, {"code": "service_unavailable", "message": "No capacity available"})]
    assert script.main() == 0
    assert "No capacity available" in capsys.readouterr().out
    assert len(verda.orders()) == 2 and len(verda.machines) == 1


def test_it_never_pays_more_than_agreed(script, verda, monkeypatch):
    def agree(prompt: str) -> str:
        verda.price = "1.9"
        return "y"

    monkeypatch.setattr("builtins.input", agree)
    monkeypatch.setattr(script.verda_rental, "MINUTES_FOR_A_FREE_MACHINE", 2.0)
    assert script.main() == 1
    assert not verda.orders()


@pytest.mark.parametrize("status, tries", [(402, 1), (403, 1), (400, 2)])
def test_a_refusal_ends_the_test(status, tries, script, verda, capsys):
    verda.answers = [(status, {"code": "a code", "message": "the quota is 100 vCPUs"})] * 9
    assert script.main() == 1
    assert "The test has to stop: the quota is 100 vCPUs" in capsys.readouterr().out
    assert len(verda.orders()) == tries and not verda.machines


def test_a_location_may_need_a_private_network(script, verda, capsys):
    verda.answers = [(400, {"code": "invalid_request", "message": "needs a private network"})]
    assert script.main() == 0
    first, second = verda.orders()
    assert second == {**first, "private_ip": "auto", "public_ip": "auto"}
    assert "needs a private network" in capsys.readouterr().out


def test_another_image_follows_if_one_is_out_of_date(script, verda, capsys):
    """This happened on the first real try: Verda no longer had an image that it still named."""
    verda.images = {"24.04.cuda12.9"}
    assert script.main() == 0
    tried = ["24.04.base", "ubuntu-24.04", "24.04.cuda13.4.docker", "24.04.cuda12.9"]
    assert [each["image"] for each in verda.orders()] == tried
    assert "FIN-02 does not accept ubuntu-24.04: Operating system" in capsys.readouterr().out
    assert not verda.left()


def test_it_stops_if_no_location_has_an_image(script, verda, capsys):
    verda.images = set()
    assert script.main() == 1
    places = Counter(each["location_code"] for each in verda.orders())
    assert places == {"FIN-02": 4, "us-southwest-1": 4}
    assert "The test has to stop: Operating system or volume not found" in capsys.readouterr().out


def test_it_rents_nothing_without_the_right_system(script, verda, monkeypatch, capsys):
    monkeypatch.setattr(script.verda_rental, "SYSTEM", "22.04")
    assert script.main() == 1
    assert "no image with Ubuntu 22.04" in capsys.readouterr().out
    assert not verda.orders()


@pytest.mark.parametrize("wrong_code", [0, 500, 524])
def test_a_machine_is_found_if_its_id_got_lost(wrong_code, script, verda):
    verda.wrong_code = wrong_code
    verda.lost_answers = 0 if wrong_code else 1
    verda.delay = QUICK["MINUTE"]
    assert script.main() == 0
    assert len(verda.orders()) == 1 and not verda.left()


def test_a_bad_copy_is_fetched_again(script, verda, tmp_path):
    verda.bad_copies = [(404, b""), (200, RESULTS[1:])]
    assert script.main() == 0
    assert (tmp_path / ARCHIVE).read_bytes() == RESULTS


def test_the_results_are_saved_elsewhere_if_need_be(script, tmp_path, monkeypatch, capsys):
    (tmp_path / ARCHIVE).mkdir()  # so nothing can be saved under this name
    (tmp_path / "home").mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    assert script.main() == 0
    assert (tmp_path / "home" / ARCHIVE).read_bytes() == RESULTS
    assert str(tmp_path / "home" / ARCHIVE) in capsys.readouterr().out


def test_it_logs_in_again(script, verda):
    verda.logins_expire = True
    assert script.main() == 0
    assert verda.token > 2 and not verda.left()


def test_deleting_is_repeated_until_it_works(script, verda, capsys):
    verda.refused_deletions = 3
    verda.disk_outlives_its_machine = True
    assert script.main() == 0
    assert capsys.readouterr().out.count("still provisioning") == 3
    counts = Counter((method, path[3:]) for method, path, _ in verda.requests)
    assert counts["PUT", "/instances"] == 4 and counts["DELETE", "/volumes/disk-1"] == 1
    assert not verda.left()


@pytest.mark.parametrize("answer", [{"odd": True}, "odd", 7, None, [{"status": "error"}]])
def test_odd_answers_do_not_stop_the_deletion(answer, script, verda, monkeypatch):
    ask, odd = script.verda_rental.Verda.ask, [answer] * 3

    def oddly(self: Any, method: str, path: str, body: Any = None) -> Any:
        true = ask(self, method, path, body)
        started = "PUT" in [each[0] for each in verda.requests]
        return odd.pop() if odd and started else true

    monkeypatch.setattr(script.verda_rental.Verda, "ask", oddly)
    assert script.main() == 0
    assert not odd and not verda.left()


def test_it_says_so_if_deleting_does_not_work(script, verda, monkeypatch, capsys):
    verda.refused_deletions = 10**9
    monkeypatch.setattr(script.verda_rental, "MINUTES_TO_DELETE", 2.0)
    assert script.main() == 1
    assert "MAY STILL COST MONEY" in capsys.readouterr().out


@pytest.mark.parametrize("last, finished", [(START + FAILURE, False), (START + END, True)])
def test_the_time_limit_also_counts_sleep(last, finished, script, verda, monkeypatch, capsys):
    """The computer sleeps for a day while the test runs. Results from this time still count."""
    verda.logs = [[START, last]]
    now, asleep = time.time, []
    verda.after_a_log = lambda text: asleep.append(86400) if text == START else None
    monkeypatch.setattr(time, "time", lambda: now() + sum(asleep))
    assert script.main() == (0 if finished else 1)
    shown = capsys.readouterr().out
    assert ("time limit" in shown) is ("This has failed" in shown) is not finished
    assert not verda.left()


def test_a_machine_without_a_log_is_deleted(script, verda, monkeypatch, capsys):
    verda.logs = [[""]]
    monkeypatch.setattr(script.verda_rental, "MINUTES_WITHOUT_LOG", 0.0)
    assert script.main() == 1
    assert "shows no log" in capsys.readouterr().out
    assert len(verda.orders()) == 1 and not verda.left()


def test_an_unexpected_error_leaves_nothing_behind(script, verda, monkeypatch):
    monkeypatch.setattr(script, "collect", lambda address, log: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        script.main()
    assert len(verda.orders()) == 1 and not verda.left()


@pytest.mark.parametrize("only_known_from", ["the answer", "the list"])
def test_a_signal_while_renting_loses_no_machine(only_known_from, script, verda):
    verda.during_an_order = lambda: os.kill(os.getpid(), signal.SIGINT)
    verda.delay = QUICK["MINUTE"]
    verda.lists_are_empty = only_known_from == "the answer"
    verda.lost_answers = 1 if only_known_from == "the list" else 0
    assert script.main() == 1
    assert len(verda.orders()) == 1 and not verda.left()


@pytest.mark.parametrize("stopped", [True, False])
def test_no_signal_stops_the_deletion(stopped, script, verda, monkeypatch):
    say = script.verda_rental.say

    def impatient(text: str) -> None:
        if text.strip() == "Stopped." or "Deleting" in text:
            signal.raise_signal(signal.SIGTERM)
        say(text)

    monkeypatch.setattr(script.verda_rental, "say", impatient)
    if stopped:
        monkeypatch.setattr(script, "collect", lambda *_: signal.raise_signal(signal.SIGINT))
    assert script.main() == (1 if stopped else 0)
    assert not verda.left()


@pytest.mark.parametrize("name", ["SIGINT", "SIGTERM", "SIGHUP", "SIGQUIT"])
def test_a_signal_deletes_the_machine(name, script, verda, tmp_path):
    """Ctrl+C, a polite kill, a closed window, and Ctrl+\\, each one twice. Ctrl+Z does nothing."""
    verda.logs = [[MORE]]
    verda.refused_deletions = 3
    settings = "".join(f"rental.{key} = {value!r}\n" for key, value in QUICK.items())
    program = (
        "import pathlib, sys\n"
        f"sys.path.insert(0, {str(SCRIPTS)!r})\n"
        "import verda_rental as rental\n"
        "from verda_speed_test import SpeedTest\n"
        f"{settings}rental.API = {verda.api!r}\n"
        f"rental.LOCKS = pathlib.Path({str(tmp_path)!r})\n"
        "sys.exit(rental.main(SpeedTest(), ''))\n"
    )
    process = subprocess.Popen(
        [sys.executable, "-c", program],
        cwd=tmp_path,
        env={**os.environ, "PYTHONIOENCODING": "ascii"},  # so it cannot show the µ
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    process.stdin.write("y\n")
    process.stdin.flush()
    log = tmp_path / "speed-test-log.txt"
    deadline = time.monotonic() + 60
    while not (log.exists() and log.read_text()):
        assert time.monotonic() < deadline
        time.sleep(0.02)
    process.send_signal(signal.SIGTSTP)
    for _ in range(2):
        process.send_signal(getattr(signal, name))
        time.sleep(0.02)
    shown, _ = process.communicate(timeout=60)
    assert process.returncode == 1
    assert "Stopped." in shown and "Nothing of this test is left" in shown
    assert len(verda.orders()) == 1 and not verda.left()

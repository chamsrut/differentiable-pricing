"""The script that rents a machine must never leave one behind, and never reveal the secret."""

from __future__ import annotations

import fcntl
import hashlib
import importlib.util
import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections import Counter
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "verda_speed_test.py"
NAME = "pricing-speed-test"
SECRET = "a-secret-that-nobody-may-see"
RESULTS = b"the results of the speed test"
CHECKSUM = hashlib.sha256(RESULTS).hexdigest()
ARCHIVE = "results-092500.tar.gz"
START = "2026-12-28 09:00:00 commit 1234 on 360 cores\n"
MORE = START + "0.3 µs per price\n"
END = f"{CHECKSUM}  {ARCHIVE}\n2026-12-28 09:25:00 all done\n"
FAILURE = "2026-12-28 09:05:00 it failed, and starts again when the branch has a new commit\n"
QUICK = {"PAUSE": 0.01, "MINUTE": 0.1}  # so a minute lasts a tenth of a second here
ORDER = ("POST", "/v1/instances")
LISTED = ["26.04.base", "24.04.cuda13.4.docker", "ubuntu-24.04", "24.04.base", "24.04.cluster"]


class Verda:
    """A small imitation of the API at Verda, and of the machines that it rents out."""

    def __init__(self) -> None:
        self.machines: dict[str, dict[str, Any]] = {}
        self.disks: dict[str, dict[str, str]] = {}
        self.requests: list[tuple[str, str, Any]] = []
        self.token = 0
        self.price = "1.728"
        self.listed = LISTED
        self.images = {"26.04.base", "24.04.base", "24.04.cuda13.4.docker", "24.04.cluster"}
        self.logs = [[START, MORE, MORE + END]]  # how it grows, one list per machine
        self.during_an_order = lambda: None
        self.after_a_log = lambda text: None
        # What can go wrong:
        self.answers: list[tuple[int, Any]] = []  # to the next orders, instead of a machine
        self.lost_answers = 0  # to orders that do work
        self.wrong_code = 0  # the same
        self.delay = 0.0  # until a new machine is shown anywhere, in seconds
        self.lists_are_empty = False
        self.broken_lists = 0
        self.logins_expire = False
        self.refused_deletions = 0
        self.disk_outlives_its_machine = False
        self.disk_stays_forever = False
        self.bad_copies: list[tuple[int, bytes]] = []

    def add(self, hostname: str, disk_name: str, status: str = "running") -> str:
        number = len(self.machines) + 1
        self.machines[f"machine-{number}"] = {
            "id": f"machine-{number}",
            "hostname": hostname,
            "status": status,
            "ip": None,
            "os_volume_id": f"disk-{number}",
            "log": list(self.logs[min(number, len(self.logs)) - 1]),
            "since": time.monotonic(),
        }
        self.disks[f"disk-{number}"] = {
            "id": f"disk-{number}",
            "name": disk_name,
            "status": "attached",
        }
        return f"machine-{number}"

    def order(self, body: dict[str, Any]) -> tuple[int, Any]:
        self.during_an_order()
        if self.answers:
            return self.answers.pop(0)
        if body["image"] not in self.images:
            return 404, {"code": "not_found", "message": "Operating system or volume not found"}
        machine_id = self.add(body["hostname"], body["os_volume"]["name"])
        if self.wrong_code:
            return self.wrong_code, {"message": "it took too long"}
        return 202, machine_id

    def look(self, machine: dict[str, Any], address: str) -> dict[str, Any]:
        """A machine gets its address, or is gone, only after somebody has looked at it."""
        shown = {key: value for key, value in machine.items() if key not in ("log", "since")}
        machine["ip"] = f"{address}/{machine['id']}"
        if machine["status"] == "deleting":
            machine["status"] = "discontinued"
        return shown

    def change(self, body: dict[str, Any]) -> tuple[int, Any]:
        assert body["action"] == "delete" and body["delete_permanently"] is True
        if self.refused_deletions:
            self.refused_deletions -= 1
            return 207, [{"status": "error", "error": "still provisioning", "statusCode": 403}]
        (machine_id,) = body["id"]
        machine = self.machines[machine_id]
        assert machine["status"] == "running"
        assert body["volume_ids"] == [machine["os_volume_id"]]
        machine["status"] = "deleting"
        stays = self.disk_outlives_its_machine or self.disk_stays_forever
        self.disks[machine["os_volume_id"]]["status"] = "detached" if stays else "deleted"
        return 202, [{"instanceId": machine_id, "action": "delete", "status": "success"}]

    def answer(self, method: str, path: str, body: Any, token: str, address: str) -> Any:
        if path == "/v1/oauth2/token":
            if body["client_secret"] != SECRET:
                return 401, {"code": "unauthorized_request", "message": "Invalid client secret"}
            self.token += 1
            return 200, {"access_token": f"token-{self.token}", "expires_in": 3600}
        if token != f"Bearer token-{self.token}":
            return 401, {"code": "unauthorized_request", "message": "Access token is invalid"}
        if self.logins_expire and method == "GET" and len(self.requests) % 5 == 0:
            self.token += 1  # so the next request comes with an old one
        parts = path.split("?")[0].split("/")[2:]
        if parts[0] == "instance-types":
            place = {"location_code": "FIN-02", "price_per_hour": "4.320", "spot_price": self.price}
            places = [place, {**place, "location_code": "us-southwest-1"}]
            return 200, [
                {"instance_type": "CPU.4V.16G", "location_prices": []},
                {
                    "instance_type": "CPU-TURIN.360V.1440G",
                    "location_prices": places,
                    "supported_os": ["26.04.cuda", "24.04.cuda12.9", "ubuntu-24.04"],
                },
            ]
        if parts[0] == "instance-availability":
            assert path.endswith("?is_spot=true")
            types = ["CPU-TURIN.360V.1440G"]
            places = ["FIN-02", "us-southwest-1"]
            return 200, [{"location_code": each, "availabilities": types} for each in places]
        if parts == ["images"]:
            assert path.endswith("?instance_type=CPU-TURIN.360V.1440G")
            return 200, [
                {"image_type": each, "is_cluster": "cluster" in each} for each in self.listed
            ]
        if parts == ["balance"]:
            return 200, {"amount": 25, "currency": "usd"}
        if parts == ["ssh-keys"]:
            return 200, [{"id": "key-1", "name": "laptop"}]
        if (method, path) == ORDER:
            return self.order(body)
        if method == "PUT":
            return self.change(body)
        if len(parts) == 1 and self.broken_lists:
            self.broken_lists -= 1
            return 500, {"code": "server_error", "message": "try again later"}
        if parts[0] == "instances":
            old = time.monotonic() - self.delay
            shown = {key: each for key, each in self.machines.items() if each["since"] <= old}
            if len(parts) == 1:
                machines = [] if self.lists_are_empty else shown.values()
                return 200, [self.look(each, address) for each in machines]
            machine = shown.get(parts[1])
            return (200, self.look(machine, address)) if machine else (404, {"message": "unknown"})
        assert parts[0] == "volumes"
        if len(parts) == 1:
            return 200, [] if self.lists_are_empty else list(self.disks.values())
        if method == "DELETE":
            assert body == {"is_permanent": True}
            if not self.disk_stays_forever:
                self.disks[parts[1]]["status"] = "deleted"
            return 202, None
        return 200, self.disks[parts[1]]

    def page(self, machine_id: str, name: str) -> tuple[int, bytes]:
        machine = self.machines[machine_id]
        if name != "log.txt":
            return self.bad_copies.pop(0) if self.bad_copies else (200, RESULTS)
        log = machine["log"]
        text = log.pop(0) if len(log) > 1 else log[0]
        if text == "taken away":
            machine["status"] = "discontinued"
            stays = self.disk_stays_forever
            self.disks[machine["os_volume_id"]]["status"] = "detached" if stays else "deleted"
            return 404, b""
        self.after_a_log(text)
        return 200, text.encode()

    def orders(self) -> list[dict[str, Any]]:
        return [body for method, path, body in self.requests if (method, path) == ORDER]

    def left(self) -> list[str]:
        """The machines and the disks that still cost money."""
        things = {**self.machines, **self.disks}
        return [key for key, each in things.items() if each["status"] not in GONE]


GONE = ("discontinued", "deleted")


@pytest.fixture
def verda() -> Iterator[Verda]:
    imitation = Verda()

    class Handler(BaseHTTPRequestHandler):
        def do(self) -> None:
            size = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(size)) if size else None
            address = f"127.0.0.1:{self.server.server_address[1]}"
            if self.path.startswith("/v1/"):
                imitation.requests.append((self.command, self.path, body))
                token = self.headers.get("Authorization", "")
                status, content = imitation.answer(self.command, self.path, body, token, address)
                if imitation.lost_answers and (self.command, self.path) == ORDER:
                    imitation.lost_answers -= 1
                    self.close_connection = True
                    return
                # An id comes without quotation marks.
                data = (content if isinstance(content, str) else json.dumps(content)).encode()
            else:
                status, data = imitation.page(*self.path.strip("/").split("/"))
            self.send_response(status)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        do_GET = do_POST = do_PUT = do_DELETE = do

        def log_message(self, *arguments: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
    thread.start()
    imitation.api = f"http://127.0.0.1:{server.server_address[1]}/v1"
    yield imitation
    server.shutdown()
    thread.join()
    server.server_close()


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
    spec = importlib.util.spec_from_file_location("verda_speed_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name, value in {**QUICK, "API": verda.api, "LOCK": tmp_path / "lock"}.items():
        monkeypatch.setattr(module, name, value)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("VERDA_CLIENT_ID", "an-id")
    monkeypatch.setenv("VERDA_CLIENT_SECRET", SECRET)
    monkeypatch.setattr(sys, "argv", ["verda_speed_test.py"])
    before = {each: signal.getsignal(each) for each in (*module.SIGNALS, signal.SIGTSTP)}
    yield module
    for each, handler in before.items():
        signal.signal(each, handler)


def answers(monkeypatch: pytest.MonkeyPatch, *replies: tuple[str, str]) -> None:
    """Expects these questions, and gives these answers."""
    rest = list(replies)

    def ask(prompt: str) -> str:
        question, reply = rest.pop(0)
        assert question in prompt
        return reply

    monkeypatch.setattr("builtins.input", ask)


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


def test_only_one_window_at_a_time(script, verda, capsys):
    with script.LOCK.open("w") as lock:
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
    monkeypatch.setattr(script, "MINUTES_TO_DELETE", 2.0)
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
    monkeypatch.setattr(script, "MINUTES_FOR_A_FREE_MACHINE", 2.0)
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
    monkeypatch.setattr(script, "SYSTEM", "22.04")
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
    ask, odd = script.Verda.ask, [answer] * 3

    def oddly(self: Any, method: str, path: str, body: Any = None) -> Any:
        true = ask(self, method, path, body)
        started = "PUT" in [each[0] for each in verda.requests]
        return odd.pop() if odd and started else true

    monkeypatch.setattr(script.Verda, "ask", oddly)
    assert script.main() == 0
    assert not odd and not verda.left()


def test_it_says_so_if_deleting_does_not_work(script, verda, monkeypatch, capsys):
    verda.refused_deletions = 10**9
    monkeypatch.setattr(script, "MINUTES_TO_DELETE", 2.0)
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
    assert ("time limit" in shown) is ("The test failed" in shown) is not finished
    assert not verda.left()


def test_a_machine_without_a_log_is_deleted(script, verda, monkeypatch, capsys):
    verda.logs = [[""]]
    monkeypatch.setattr(script, "MINUTES_WITHOUT_LOG", 0.0)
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
    say = script.say

    def impatient(text: str) -> None:
        if text.strip() == "Stopped." or "Deleting" in text:
            signal.raise_signal(signal.SIGTERM)
        say(text)

    monkeypatch.setattr(script, "say", impatient)
    if stopped:
        monkeypatch.setattr(script, "collect", lambda *_: signal.raise_signal(signal.SIGINT))
    assert script.main() == (1 if stopped else 0)
    assert not verda.left()


@pytest.mark.parametrize("name", ["SIGINT", "SIGTERM", "SIGHUP", "SIGQUIT"])
def test_a_signal_deletes_the_machine(name, script, verda, tmp_path):
    """Ctrl+C, a polite kill, a closed window, and Ctrl+\\, each one twice. Ctrl+Z does nothing."""
    verda.logs = [[MORE]]
    verda.refused_deletions = 3
    settings = "".join(f"module.{key} = {value!r}\n" for key, value in QUICK.items())
    program = (
        "import importlib.util, pathlib, sys\n"
        f"spec = importlib.util.spec_from_file_location('verda_speed_test', {str(SCRIPT)!r})\n"
        "module = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(module)\n"
        f"{settings}module.API = {verda.api!r}\n"
        f"module.LOCK = pathlib.Path({str(tmp_path / 'lock')!r})\n"
        "sys.exit(module.main())\n"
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

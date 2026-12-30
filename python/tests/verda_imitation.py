"""An imitation of Verda and of its machines, for the tests of the scripts that rent one."""

from __future__ import annotations

import contextlib
import importlib
import json
import signal
import sys
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
SECRET = "a-secret-that-nobody-may-see"
START = "2026-12-28 09:00:00 commit 1234 on 360 cores\n"
FAILURE = "2026-12-28 09:05:00 it failed, and starts again when the branch has a new commit\n"
COMMIT = "1234567890123456789012345678901234567890"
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
        self.logs = [[START]]  # how it grows, one list per machine
        self.other_page = lambda machine_id, name: (404, b"")
        self.after_an_upload = lambda machine_id, name, content, signature: 403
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
            return self.other_page(machine_id, name)
        log = machine["log"]
        text = log.pop(0) if len(log) > 1 else log[0]
        if text == "taken away":
            self.take_away(machine_id)
            return 404, b""
        self.after_a_log(text)
        return 200, text.encode()

    def take_away(self, machine_id: str) -> None:
        machine = self.machines[machine_id]
        machine["status"] = "discontinued"
        stays = self.disk_stays_forever
        self.disks[machine["os_volume_id"]]["status"] = "detached" if stays else "deleted"

    def orders(self) -> list[dict[str, Any]]:
        return [body for method, path, body in self.requests if (method, path) == ORDER]

    def left(self) -> list[str]:
        """The machines and the disks that still cost money."""
        things = {**self.machines, **self.disks}
        return [key for key, each in things.items() if each["status"] not in GONE]


GONE = ("discontinued", "deleted")


@contextlib.contextmanager
def imitation_of_verda() -> Iterator[Verda]:
    """Verda and its machines on a port of this computer."""
    imitation = Verda()

    class Handler(BaseHTTPRequestHandler):
        def do(self) -> None:
            sent = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            address = f"127.0.0.1:{self.server.server_address[1]}"
            if self.path.startswith("/v1/"):
                body = json.loads(sent) if sent else None
                imitation.requests.append((self.command, self.path, body))
                token = self.headers.get("Authorization", "")
                status, content = imitation.answer(self.command, self.path, body, token, address)
                if imitation.lost_answers and (self.command, self.path) == ORDER:
                    imitation.lost_answers -= 1
                    self.close_connection = True
                    return
                # An id comes without quotation marks.
                data = (content if isinstance(content, str) else json.dumps(content)).encode()
            elif self.command == "PUT":
                signature = self.headers["X-Signature"]
                place = self.path.strip("/").split("/")
                status, data = imitation.after_an_upload(*place, sent, signature), b""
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


def load(name: str, verda: Verda, folder: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """A fresh copy of a script that rents a machine, which talks to the imitation, and quickly."""
    monkeypatch.syspath_prepend(str(SCRIPTS))
    for each in ("verda_rental", name):
        monkeypatch.delitem(sys.modules, each, raising=False)
    script = importlib.import_module(name)
    settings = {**QUICK, "API": verda.api, "LOCKS": folder, "version": lambda: COMMIT}
    for each, value in settings.items():
        monkeypatch.setattr(script.verda_rental, each, value)
    monkeypatch.chdir(folder)
    monkeypatch.setenv("VERDA_CLIENT_ID", "an-id")
    monkeypatch.setenv("VERDA_CLIENT_SECRET", SECRET)
    monkeypatch.setattr(sys, "argv", [f"{name}.py"])
    return script


@contextlib.contextmanager
def signals_as_before(script: ModuleType) -> Iterator[None]:
    all_signals = (*script.verda_rental.SIGNALS, signal.SIGTSTP)
    before = {each: signal.getsignal(each) for each in all_signals}
    try:
        yield
    finally:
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

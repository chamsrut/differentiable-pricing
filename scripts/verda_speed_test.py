#!/usr/bin/env python3
"""Rents a machine at Verda, lets it run the speed test of task 10B, and deletes it (DEC-058).

    python3 verda_speed_test.py             # the whole test, probably less than an hour
    python3 verda_speed_test.py --delete    # only delete what an earlier start left behind

It needs Python 3.8 or newer and nothing else, and it runs on Linux, in WSL, and on a Mac. It asks
for the Cloud API credentials, which https://console.verda.com creates on the page "Credentials".
It stores them nowhere. VERDA_CLIENT_ID and VERDA_CLIENT_SECRET can hold them instead.

It shows the price, and asks before it rents a spot machine. Nobody has to log in there: the
machine runs scripts/rented_speed_test.sh, which shows its results on port 80. This script copies
them into the current folder. However it ends, it first deletes the machine and its disk. Only if
it is cut off, because the computer goes off for example, do they stay and cost money. The next
start finds them, and goes on with the machine or deletes it.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import getpass
import hashlib
import http.client
import json
import os
import re
import signal
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

API = "https://api.verda.com/v1"  # described at https://api.verda.com/v1/docs
CONSOLE = "https://console.verda.com"
MACHINE = "CPU-TURIN.360V.1440G"
SYSTEM = "24.04"  # part of the name of each image with Ubuntu 24.04
NAME = "pricing-speed-test"  # of the machine and its disk, so that a later start finds them
DISK_GB = 50
LOG = Path("speed-test-log.txt")
LOCK = Path(tempfile.gettempdir(), f"{NAME}-{os.getuid()}.lock")
STARTUP_SCRIPT = """#!/bin/bash
until command -v git; do apt-get update && apt-get install -y git || sleep 10; done
until [ -d /root/pricing ]; do
    git clone -b claude/zen-clarke-wxzy51 \\
        https://github.com/chamsrut/differentiable-pricing /root/pricing || sleep 10
done
systemd-run --unit=speed-test bash /root/pricing/scripts/rented_speed_test.sh
"""

MINUTE = 60.0  # seconds
PAUSE = 15.0  # seconds between two looks at the machine
MINUTES_FOR_THE_TEST = 180.0
MINUTES_FOR_A_FREE_MACHINE = 60.0
MINUTES_TO_APPEAR = 3.0  # until Verda surely shows a new machine
MINUTES_WITHOUT_LOG = 20.0
MINUTES_WITHOUT_ANSWER = 60.0
MINUTES_TO_DELETE = 60.0

GONE = ("discontinued", "notfound", "deleted", "canceled")
FAILED = ("error", "no_capacity", "installation_failed")
SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT)


class Refused(Exception):
    """Verda did not accept a request."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(f"{message} (code {status})")
        self.status = status


class Problem(Exception):
    """The test cannot go on."""


TROUBLE = (Refused, OSError, http.client.HTTPException)


def is_unclear(error: Exception) -> bool:
    """Whether the request may have worked all the same, or may work soon."""
    status = getattr(error, "status", 500)
    return status >= 500 or status in (408, 429)


def say(text: str) -> None:
    """Prints, unless the terminal is gone. The machine must be deleted even then."""
    with contextlib.suppress(OSError):
        print(text, flush=True)


def yes(question: str) -> bool:
    return input(f"{question} [y/N] ").strip().lower() in ("y", "yes")


class Signals:
    """The first Ctrl+C, or closed window, ends the test. The next ones do nothing."""

    def __init__(self) -> None:
        self.held = self.waiting = False

    def listen(self) -> None:
        for each in SIGNALS:
            signal.signal(each, self.stop)
        signal.signal(signal.SIGTSTP, signal.SIG_IGN)  # Ctrl+Z would leave the machine alone

    def stop(self, *_: object) -> None:
        if self.held:
            self.waiting = True
        else:
            self.ignore()
            raise KeyboardInterrupt

    def ignore(self) -> None:
        for each in SIGNALS:
            signal.signal(each, signal.SIG_IGN)

    @contextlib.contextmanager
    def hold(self) -> Iterator[None]:
        """Lets a signal wait, so that no machine is rented without being noted."""
        self.held = True
        try:
            yield
        finally:
            self.held = False
            if self.waiting:
                self.stop()


signals = Signals()


def patiently(request: Callable[[], Any]) -> Any:
    """Repeats a request while the connection or Verda has trouble."""
    end = time.monotonic() + MINUTES_WITHOUT_ANSWER * MINUTE
    while True:
        try:
            return request()
        except TROUBLE as error:
            if not is_unclear(error) or time.monotonic() > end:
                raise
        time.sleep(PAUSE)


class Verda:
    """The few requests that this script needs, and what it has rented."""

    def __init__(self, client_id: str, client_secret: str) -> None:
        self.credentials = {
            "grant_type": "client_credentials",
            "client_id": client_id,
            "client_secret": client_secret,
        }
        self.token = ""
        self.currency = "USD"
        self.rented: set[str] = set()  # machines
        self.stored: set[str] = set()  # disks
        self.complete = 0.0  # from this time on, Verda surely shows every machine

    def send(self, method: str, path: str, body: Any = None) -> Any:
        """Sends one request, and returns the answer."""
        request = urllib.request.Request(API + path, method=method)
        request.add_header("Content-Type", "application/json")
        if self.token:
            request.add_header("Authorization", f"Bearer {self.token}")
        if body is not None:
            request.data = json.dumps(body).encode()
        try:
            with urllib.request.urlopen(request, timeout=120) as answer:
                text = answer.read().decode()
        except urllib.error.HTTPError as error:
            text = error.read().decode(errors="replace")
            with contextlib.suppress(ValueError, KeyError, TypeError):
                text = json.loads(text)["message"]
            raise Refused(error.code, str(text)[:500]) from None
        try:
            return json.loads(text)
        except ValueError:
            return text

    def log_in(self) -> None:
        self.token = ""
        self.token = self.send("POST", "/oauth2/token", self.credentials)["access_token"]

    def ask(self, method: str, path: str, body: Any = None) -> Any:
        """Sends one request, and logs in again if the last login is too old."""
        try:
            return self.send(method, path, body)
        except Refused as error:
            if error.status != 401:
                raise
        self.log_in()
        return self.send(method, path, body)

    def kind(self) -> dict[str, Any]:
        """What Verda says about this type of machine."""
        for each in self.ask("GET", f"/instance-types?currency={self.currency.lower()}"):
            if each["instance_type"] == MACHINE:
                return each
        raise Problem(f"Verda no longer offers {MACHINE}")

    def prices(self) -> dict[str, float]:
        """What a spot machine costs per hour, for each location."""
        places = self.kind()["location_prices"]
        return {each["location_code"]: float(each["spot_price"]) for each in places}

    def images(self) -> list[str]:
        """Images with the right system, first the listed ones, and plain ones before others."""
        listed = self.ask("GET", f"/images?instance_type={MACHINE}")
        names = sorted((each["image_type"] for each in listed if not each["is_cluster"]), key=len)
        names += sorted(self.kind()["supported_os"], key=len)  # some of them are out of date
        names = [each for each in dict.fromkeys(names) if SYSTEM in each]
        if not names:
            raise Problem(f"Verda has no image with Ubuntu {SYSTEM} for this machine")
        return names[:8]

    def offers(self) -> list[tuple[float, str]]:
        """The price and the location of each spot machine that is free, the cheapest first."""
        prices = self.prices()
        free = [
            place["location_code"]
            for place in self.ask("GET", "/instance-availability?is_spot=true")
            if MACHINE in place["availabilities"]
        ]
        return sorted((prices[place], place) for place in free if place in prices)

    def machines(self) -> list[dict[str, Any]]:
        """The machines of this start and of earlier ones that are not gone yet."""
        machines = self.ask("GET", "/instances")
        return [each for each in machines if each["hostname"] == NAME and not is_gone(each)]

    def disks(self) -> list[dict[str, Any]]:
        disks = self.ask("GET", "/volumes")
        return [each for each in disks if each["name"] == NAME and not is_gone(each)]

    def look(self, path: str) -> dict[str, Any] | None:
        """What Verda says about a machine or a disk, or nothing if it is gone."""
        try:
            thing = self.ask("GET", path)
        except Refused as error:
            if error.status != 404:
                raise
            return None
        return None if is_gone(thing) else thing

    def machine(self, machine_id: str) -> dict[str, Any] | None:
        machine = self.look(f"/instances/{machine_id}")
        if machine is not None and machine["os_volume_id"]:
            self.stored.add(machine["os_volume_id"])
        return machine

    def deploy(self, order: dict[str, Any], images: list[str]) -> str:
        """Orders a machine, with another image or network if Verda does not accept the first."""
        rest = list(images)
        while True:
            image = rest[0]
            try:
                machine_id = self.ask("POST", "/instances", {**order, "image": image})
            except Refused as error:
                if error.status == 404 and len(rest) > 1:
                    rest.pop(0)
                elif error.status == 400 and "private_ip" not in order:
                    # Newer locations have public addresses only together with a private network.
                    order = {**order, "private_ip": "auto", "public_ip": "auto"}
                else:
                    raise
                say(f"{order['location_code']} does not accept {image}: {error}. Trying again.")
            else:
                say(f"Rented a machine in {order['location_code']} with the image {image}.")
                return machine_id

    def rent(self, place: str, price: float, images: list[str]) -> str | None:
        """Rents a spot machine, and returns its id, or nothing if there is no clear answer."""
        keys = [key["id"] for key in patiently(lambda: self.ask("GET", "/ssh-keys"))]
        if not keys:
            say("There is no SSH key at Verda. If this fails, please add one on the same page.")
        order = {
            "instance_type": MACHINE,
            "hostname": NAME,
            "description": "Speed test of differentiable-pricing",
            "location_code": place,
            "is_spot": True,
            "expected_price_per_hour": price,  # Verda refuses if it has become more expensive
            "max_price_per_hour": price,  # and this holds as long as the machine runs
            "spot_min_commitment": True,  # costs 10 minutes at least, and is safe for that long
            "os_volume": {
                "name": NAME,
                "size": DISK_GB,
                "on_spot_discontinue": "delete_permanently",
            },
            "ssh_key_ids": keys,
            "startup_script": STARTUP_SCRIPT,
        }
        machine_id = None
        with signals.hold():
            try:
                machine_id = self.deploy(order, images)
            except TROUBLE as error:
                price_has_risen = getattr(error, "status", None) == 409
                if not is_unclear(error) and not price_has_risen:
                    raise
                say(f"No machine from {place} yet: {error}. Please wait.")
            self.complete = time.monotonic() + MINUTES_TO_APPEAR * MINUTE
            if machine_id is not None:
                self.rented.add(machine_id)
        return machine_id

    def delete_machine(self, machine_id: str) -> bool:
        """Has a machine deleted together with its disk. Returns whether it is gone by now."""
        machine = self.machine(machine_id)
        if machine is None:
            return True
        if machine["status"] != "deleting":
            order = {"action": "delete", "id": [machine_id], "delete_permanently": True}
            if machine["os_volume_id"]:
                order["volume_ids"] = [machine["os_volume_id"]]
            answer = json.dumps(self.ask("PUT", "/instances", order))
            if "error" in answer:
                raise Problem(answer)
        return False

    def delete_disk(self, disk_id: str) -> bool:
        """Has a disk deleted that outlived its machine. Returns whether it is gone by now."""
        disk = self.look(f"/volumes/{disk_id}")
        if disk is None:
            return True
        if disk["status"] not in ("deleting", "canceling", "detaching"):
            self.ask("DELETE", f"/volumes/{disk_id}", {"is_permanent": True})
        return False


def is_gone(thing: dict[str, Any]) -> bool:
    return thing["status"] in GONE


def rent(verda: Verda) -> str | None:
    """Asks the user, and rents a machine as soon as one is free. Returns nothing after a no."""
    balance = patiently(lambda: verda.ask("GET", "/balance"))
    verda.currency = balance["currency"].upper()
    most = max(patiently(verda.prices).values())
    say(f"\nA spot machine {MACHINE} costs at most {most} {verda.currency} an hour before VAT.")
    say(f"The balance at Verda is {balance['amount']:.2f} {verda.currency}.")
    say("The test probably takes less than an hour. Then the machine and its disk are deleted,")
    say(f"and in any case after {MINUTES_FOR_THE_TEST:.0f} minutes.")
    if not yes("Rent it now?"):
        return None
    images = patiently(verda.images)
    end = time.monotonic() + MINUTES_FOR_A_FREE_MACHINE * MINUTE
    while time.monotonic() < end:
        refusal = None
        for price, place in patiently(verda.offers):
            if price > most:
                continue
            try:
                machine_id = verda.rent(place, price, images)
            except Refused as error:
                if error.status != 404:
                    raise
                say(f"{place} has no image for this machine: {error}")
                refusal = error
                continue
            if machine_id is not None:
                return machine_id
            time.sleep(max(0.0, verda.complete - time.monotonic()))
            machines = patiently(verda.machines)
            if machines:  # so the order has worked all the same
                return machines[0]["id"]
        if refusal is not None:
            raise refusal
        say("No machine is free at this price. The next try is in a minute.")
        time.sleep(MINUTE)
    raise Problem("no machine was free")


def page(address: str, name: str) -> bytes:
    """Reads a file that the machine shows."""
    try:
        with urllib.request.urlopen(f"http://{address}/{name}", timeout=30) as answer:
            return answer.read()
    except urllib.error.HTTPError as error:
        raise OSError(f"{name} cannot be read: {error}") from None


def collect(address: str, log: str) -> None:
    """Copies the newest archive to this computer, and checks that it is complete."""
    checksum, name = re.findall(r"^([0-9a-f]{64})  (results-\d+\.tar\.gz)$", log, re.M)[-1]

    def copy() -> bytes:
        content = page(address, name)
        if hashlib.sha256(content).hexdigest() != checksum:
            raise OSError(f"the copy of {name} is damaged")
        return content

    content = patiently(copy)
    for folder in (Path.cwd(), Path.home(), Path(tempfile.gettempdir())):
        with contextlib.suppress(OSError):
            (folder / name).write_bytes(content)
            say(f"\nThe results are here: {folder / name}")
            return
    raise Problem("the results cannot be saved")


def watch(verda: Verda, machine_id: str) -> bool:
    """Shows the log of a machine until its results are here. Returns False if it is gone."""
    log, address, start = "", None, time.time()  # which goes on while the computer sleeps
    while True:
        machine = patiently(lambda: verda.machine(machine_id))
        minutes = (time.time() - start) / MINUTE
        if machine is None or machine["status"] in FAILED:
            if address or minutes > MINUTES_TO_APPEAR:
                return False
        elif machine["ip"]:
            if address is None:
                address = machine["ip"]
                say(f"\nIts address, for the chat: {address}")
                say("Its log starts in a few minutes. Please keep the computer awake. To stop,")
                say("press Ctrl+C and wait for the deletion. Do not just close the window.\n")
            with contextlib.suppress(*TROUBLE):
                text = page(address, "log.txt").decode(errors="replace")
                text = text[: text.rfind("\n") + 1]  # only complete lines
                new, log = text[len(log) :], text
                if new:
                    say(new[:-1])
                    LOG.write_text(log, encoding="utf-8")
                if "it failed, and starts again" in new:
                    say("\nThe test failed. Put the last lines above into the chat, and leave this")
                    say("window open: the machine starts again as soon as GitHub has a fix.\n")
            if re.search(r"^[-\d]+ [:\d]+ all done$", log, re.M):
                collect(address, log)
                say("The machine stays two more minutes, so that the chat can fetch them too.")
                time.sleep(2 * MINUTE)
                return True
        if not log and minutes > MINUTES_WITHOUT_LOG:
            raise Problem("the machine shows no log, so its start must have failed")
        if minutes > MINUTES_FOR_THE_TEST:
            raise Problem("the time limit is reached")
        time.sleep(PAUSE)


def run_test(verda: Verda) -> bool:
    """Runs the test on one machine after the other, until one finishes it or the user says no."""
    LOG.write_text("", encoding="utf-8")  # better to fail now than after the test
    while True:
        machines = [each for each in patiently(verda.machines) if each["status"] != "deleting"]
        if machines:
            say("\nA machine from an earlier start still exists, and it costs money.")
            if not yes("Go on with the test there? Otherwise it gets deleted now."):
                return False
        machine_id = machines[0]["id"] if machines else rent(verda)
        if machine_id is None:
            return False
        if watch(verda, machine_id):
            return True
        say("\nThe machine did not start, or Verda has taken it away. The test has to start again.")
        if not clean_up(verda):
            return False


def attempt(action: Callable[..., Any], *arguments: Any) -> Any:
    """Returns nothing if this fails, for whatever reason, because the machine must not stay."""
    try:
        return action(*arguments)
    except Exception as error:
        say(f"Not deleted yet: {error}")
        return None


def clean_up(verda: Verda) -> bool:
    """Deletes all machines and disks of this script. Returns whether nothing is left."""
    end, told = time.monotonic() + MINUTES_TO_DELETE * MINUTE, False
    say("\nChecking what is left at Verda. Please wait.")
    while time.monotonic() < end:
        all_shown = time.monotonic() > verda.complete
        machines, disks = attempt(verda.machines), attempt(verda.disks)
        verda.rented.update(each["id"] for each in machines or ())
        verda.stored.update(each["id"] for each in disks or ())
        if not told and (verda.rented or verda.stored):
            say("Deleting the machine and its disk. This can take some minutes.")
            told = True
        gone = {each for each in verda.rented if attempt(verda.delete_machine, each)}
        if all_shown:
            verda.rented -= gone
        if not verda.rented:
            verda.stored -= {each for each in verda.stored if attempt(verda.delete_disk, each)}
        if all_shown and not (machines is None or disks is None or verda.rented or verda.stored):
            say("Nothing of this test is left at Verda.")
            return True
        time.sleep(PAUSE)
    say("\nTHE MACHINE OR ITS DISK MAY STILL COST MONEY.")
    say(f"Start this script with --delete, or delete {NAME} and its disk at {CONSOLE}")
    return False


def log_in() -> Verda:
    say(f"The Cloud API credentials come from {CONSOLE}, page Credentials.")
    verda = Verda(
        (os.environ.get("VERDA_CLIENT_ID") or input("Client ID: ")).strip(),
        (os.environ.get("VERDA_CLIENT_SECRET") or getpass.getpass("Client secret: ")).strip(),
    )
    verda.log_in()
    return verda


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--delete", action="store_true", help="only delete what is left behind")
    only_delete = parser.parse_args().delete
    sys.stdout.reconfigure(errors="replace")  # no odd character in the log may stop anything

    with LOCK.open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            verda = log_in()
        except BlockingIOError:
            say("This script already runs in another window. Ctrl+C there deletes the machine.")
            return 1
        except (KeyboardInterrupt, EOFError):
            say("\nStopped before the login.")
            return 1
        except TROUBLE as error:
            say(f"The login did not work: {error}")
            return 1

        finished = False
        try:
            try:
                signals.listen()
                finished = only_delete or run_test(verda)
            finally:
                signals.ignore()  # so nothing can interrupt the deletion below
        except (KeyboardInterrupt, EOFError):
            say("\nStopped.")
        except (Problem, *TROUBLE) as error:
            say(f"\nThe test has to stop: {error}")
        finally:
            clean = clean_up(verda)
        return 0 if finished and clean else 1


if __name__ == "__main__":
    sys.exit(main())

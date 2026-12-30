"""Rents a machine at Verda for one job, watches it, and deletes it (DEC-058).

verda_speed_test.py and verda_training.py use this. They need Python 3.8 or newer and nothing else,
and they run on Linux, in WSL, and on a Mac.

Nobody has to log in to the machine. It gets a script that it runs when it starts, and it shows its
log and its results on port 80. However a job ends, the machine and its disk are deleted first. Only
if this program is cut off, because the computer goes off for example, do they stay and cost money.
The next start finds them, and goes on with the machine or deletes it.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import getpass
import http.client
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

API = "https://api.verda.com/v1"  # described at https://api.verda.com/v1/docs
CONSOLE = "https://console.verda.com"
MACHINE = "CPU-TURIN.360V.1440G"
SYSTEM = "24.04"  # part of the name of each image with Ubuntu 24.04
DISK_GB = 50
LOCKS = Path(tempfile.gettempdir())
REPOSITORY = "https://github.com/chamsrut/differentiable-pricing"
BRANCH = "claude/zen-clarke-wxzy51"

MINUTE = 60.0  # seconds
PAUSE = 15.0  # seconds between two looks at the machine
MINUTES_FOR_A_FREE_MACHINE = 60.0
MINUTES_TO_APPEAR = 3.0  # until Verda surely shows a new machine
MINUTES_WITHOUT_LOG = 20.0
MINUTES_TO_WARN = 5.0  # after which the user hears that the machine does not answer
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
    """The job cannot go on."""


TROUBLE = (Refused, OSError, http.client.HTTPException)


class Job(ABC):
    """What a machine is rented for."""

    name: str  # of the machine and its disk, so that a later start finds them
    what: str  # one word for the job
    expectation: str  # how long it probably takes
    minutes: float  # after which the machine is deleted in any case
    log: Path  # gets a copy of the machine's log

    @abstractmethod
    def command(self) -> str:
        """What the machine runs as root. It has a copy of the repository in /root/pricing."""

    @abstractmethod
    def look(self, address: str, log: str) -> bool:
        """Fetches what is new. Returns whether the job is done and all results are here.

        If something is wrong with the answers of the machine, this fails, and the next look follows
        soon.
        """

    def is_finished(self) -> bool:
        """Whether all results are here, so that no machine is needed."""
        return False

    def check(self) -> None:  # noqa: B027
        """Fails with a Problem if a machine could not work with the files that are here."""


def version() -> str:
    """The commit of the project on this computer. Every machine gets the same one."""
    command = ["git", "-C", str(Path(__file__).parent), "rev-parse", "HEAD"]
    return subprocess.run(command, stdout=subprocess.PIPE, check=True).stdout.decode().strip()


def startup_script(job: Job) -> str:
    return f"""#!/bin/bash
until command -v git; do apt-get update && apt-get install -y git || sleep 10; done
until [ -d /root/pricing ]; do
    git clone -b {BRANCH} \\
        {REPOSITORY} /root/pricing || sleep 10
done
git -C /root/pricing checkout -q --detach {version()}
systemd-run --unit={job.name} -p LimitNOFILE=65536 {job.command()}
"""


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
    """The first Ctrl+C, or closed window, ends the job. The next ones do nothing."""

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
    """The few requests that a job needs, and what it has rented."""

    def __init__(self, job: Job, client_id: str, client_secret: str) -> None:
        self.job = job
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
        name, machines = self.job.name, self.ask("GET", "/instances")
        return [each for each in machines if each["hostname"] == name and not is_gone(each)]

    def disks(self) -> list[dict[str, Any]]:
        name, disks = self.job.name, self.ask("GET", "/volumes")
        return [each for each in disks if each["name"] == name and not is_gone(each)]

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
            "hostname": self.job.name,
            "description": f"The {self.job.what} of differentiable-pricing",
            "location_code": place,
            "is_spot": True,
            "expected_price_per_hour": price,  # Verda refuses if it has become more expensive
            "max_price_per_hour": price,  # and this holds as long as the machine runs
            "spot_min_commitment": True,  # costs 10 minutes at least, and is safe for that long
            "os_volume": {
                "name": self.job.name,
                "size": DISK_GB,
                "on_spot_discontinue": "delete_permanently",
            },
            "ssh_key_ids": keys,
            "startup_script": startup_script(self.job),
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
    verda.job.check()
    balance = patiently(lambda: verda.ask("GET", "/balance"))
    verda.currency = balance["currency"].upper()
    most = max(patiently(verda.prices).values())
    say(f"\nA spot machine {MACHINE} costs at most {most} {verda.currency} an hour before VAT.")
    say(f"The balance at Verda is {balance['amount']:.2f} {verda.currency}.")
    say(f"{verda.job.expectation} Then the machine and its disk are deleted,")
    say(f"and in any case after {verda.job.minutes:.0f} minutes.")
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


def show_log(job: Job, address: str, known: str) -> str:
    """Prints what is new in the log of the machine, and returns all of it."""
    text = page(address, "log.txt").decode(errors="replace")
    log = text[: text.rfind("\n") + 1]  # only complete lines
    new = log[len(known) :]
    if new:
        say(new[:-1])
        job.log.write_text(log, encoding="utf-8")
    if "starts again when" in new:
        say("\nThis has failed. Put the last lines above into the chat, and leave this window")
        say("open: the machine tries it again as soon as GitHub has a fix. It is deleted after")
        say(f"{job.minutes:.0f} minutes in any case.\n")
    return log


def minutes_in(log: str) -> float:
    """The time from the first line of a log to the last one, by the clock of the machine."""
    lines = re.findall(r"^(\d+-\d+-\d+ \d+:\d+:\d+) ", log, re.M)
    times = [datetime.strptime(each, "%Y-%m-%d %H:%M:%S") for each in lines]
    return (times[-1] - times[0]).total_seconds() / 60.0 if times else 0.0


def watch(verda: Verda, machine_id: str) -> bool:
    """Shows the log of a machine until its results are here. Returns False if it is gone."""
    job, log, address = verda.job, "", None
    start = answered = time.time()  # which goes on while the computer sleeps
    before = 0.0  # minutes that the machine had worked when this began
    warned = False
    while True:
        machine = patiently(lambda: verda.machine(machine_id))
        minutes = (time.time() - start) / MINUTE
        looked = False
        if machine is None or machine["status"] in FAILED:
            if address or minutes > MINUTES_TO_APPEAR:
                return False
        elif machine["ip"]:
            if address is None:
                address = machine["ip"]
                say(f"\nIts address, for the chat: {address}")
                say("Its log starts in a few minutes. Please keep the computer awake. To stop,")
                say("press Ctrl+C and wait for the deletion. Do not just close the window.\n")
            try:
                first = not log
                log = show_log(job, address, log)
                if first:
                    before = max(0.0, minutes_in(log) - minutes)
                if job.look(address, log):
                    say("The machine stays two more minutes, so that the chat can fetch them too.")
                    time.sleep(2 * MINUTE)
                    return True
                answered, warned, looked = time.time(), False, True
            except (*TROUBLE, ValueError) as error:
                silence = (time.time() - answered) / MINUTE
                if log and not warned and silence > MINUTES_TO_WARN:
                    say(f"\nFor {silence:.0f} minutes, something has been wrong with the machine:")
                    say(f"{error}. It still costs money. If this goes on, press Ctrl+C.\n")
                    warned = True
        if not log and minutes > MINUTES_WITHOUT_LOG:
            raise Problem("the machine shows no log, so its start must have failed")
        # Before a machine is deleted, there are some tries to copy what is new.
        if before + minutes > job.minutes and (looked or minutes > MINUTES_TO_WARN):
            raise Problem("the time limit is reached")
        time.sleep(PAUSE)


def is_done(log: str) -> bool:
    """Whether the last line of a job is in the log."""
    return re.search(r"^[-\d]+ [:\d]+ all done$", log, re.M) is not None


def run(verda: Verda) -> bool:
    """Runs the job on one machine after the other, until one finishes it or the user says no."""
    job = verda.job
    job.log.write_text("", encoding="utf-8")  # better to fail now than after the job
    while True:
        if job.is_finished():
            say(f"\nAll results of the {job.what} are here, so no machine is needed.")
            return True
        machines = [each for each in patiently(verda.machines) if each["status"] != "deleting"]
        if machines:
            say("\nA machine from an earlier start still exists, and it costs money.")
            if not yes(f"Go on with the {job.what} there? Otherwise it gets deleted now."):
                return False
        machine_id = machines[0]["id"] if machines else rent(verda)
        if machine_id is None:
            return False
        if watch(verda, machine_id):
            return True
        say("\nThe machine did not start, or Verda has taken it away. Another one has to follow.")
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
    """Deletes all machines and disks of this job. Returns whether nothing is left."""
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
            say(f"Nothing of this {verda.job.what} is left at Verda.")
            return True
        time.sleep(PAUSE)
    say("\nTHE MACHINE OR ITS DISK MAY STILL COST MONEY.")
    say(f"Start this script with --delete, or delete {verda.job.name} and its disk at {CONSOLE}")
    return False


def log_in(job: Job) -> Verda:
    say(f"The Cloud API credentials come from {CONSOLE}, page Credentials.")
    verda = Verda(
        job,
        (os.environ.get("VERDA_CLIENT_ID") or input("Client ID: ")).strip(),
        (os.environ.get("VERDA_CLIENT_SECRET") or getpass.getpass("Client secret: ")).strip(),
    )
    verda.log_in()
    return verda


def main(job: Job, description: str) -> int:
    parser = argparse.ArgumentParser(
        description=description, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--delete", action="store_true", help="only delete what is left behind")
    only_delete = parser.parse_args().delete
    sys.stdout.reconfigure(errors="replace")  # no odd character in the log may stop anything

    with (LOCKS / f"{job.name}-{os.getuid()}.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            verda = log_in(job)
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
                finished = only_delete or run(verda)
            finally:
                signals.ignore()  # so nothing can interrupt the deletion below
        except (KeyboardInterrupt, EOFError):
            say("\nStopped.")
        except (Problem, *TROUBLE) as error:
            say(f"\nThe {job.what} has to stop: {error}")
        finally:
            clean = clean_up(verda)
        return 0 if finished and clean else 1

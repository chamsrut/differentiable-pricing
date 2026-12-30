#!/usr/bin/env python3
"""Rents a machine at Verda, trains networks of task 10C there, and deletes it.

    python3 scripts/verda_training.py             # probably two and a quarter hours
    python3 scripts/verda_training.py --delete    # only delete what an earlier start left behind

It needs Python 3.8 or newer and nothing else, and it runs on Linux, in WSL, and on a Mac. It asks
for the Cloud API credentials, which https://console.verda.com creates on the page "Credentials".
It stores them nowhere. VERDA_CLIENT_ID and VERDA_CLIENT_SECRET can hold them instead.

It shows the price, and asks before it rents a spot machine. Nobody has to log in there: the machine
runs scripts/rented_training.py, which says what it trains. Every few minutes, this script copies
the files of the training to artifacts/rented-training. If Verda takes the machine away, or if this
script is stopped, the next start goes on from there, and loses a few minutes at most.

However it ends, it first deletes the machine and its disk. Only if it is cut off, because the
computer goes off for example, do they stay and cost money. The next start finds them, and goes on
with the machine or deletes it.
"""

from __future__ import annotations

import json
import os
import secrets
import sys
import tarfile
import urllib.error
import urllib.request
from pathlib import Path

import rented_training
import verda_rental
from verda_rental import Problem, page, say

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "artifacts/rented-training"
# Why no machine may be rented for now. Empty if one may.
PAUSED = "The pricer gets a correction before the training starts. The chat says when it is ready."
MLFLOW = f"""
To watch the training curves, open a second window, and run these two lines there. The first one is
only necessary once. Then open http://localhost:5000 in the browser.
    python3 -m venv ~/mlflow && ~/mlflow/bin/pip install -q mlflow
    ~/mlflow/bin/python {ROOT}/scripts/log_american_dividend_attempts.py {FOLDER} --watch
"""


class Training(verda_rental.Job):
    name = "pricing-training"
    what = "training"
    expectation = "The training probably takes two and a quarter hours."
    minutes = 180.0

    def __init__(self, folder: Path = FOLDER) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        self.folder = folder
        self.log = folder / "log.txt"
        self.archive = folder / "saved.tar.gz"
        self.told = False

    def key(self) -> bytes:
        """Signs the files on their way to and from a machine. Later starts need the same one."""
        path = self.folder / "key"
        if not path.exists():
            unfinished = self.folder / "key.partial"
            with os.fdopen(os.open(unfinished, os.O_WRONLY | os.O_CREAT, 0o600), "w") as file:
                file.write(secrets.token_hex(32))
            unfinished.replace(path)
        return path.read_bytes()

    def is_finished(self) -> bool:
        return rented_training.all_are_finished(self.folder)

    def check(self) -> None:
        if PAUSED:
            raise Problem(PAUSED)
        if not self.archive.exists():
            return
        committed = (ROOT / rented_training.RECORD).read_bytes()
        try:
            files = rented_training.files_in(self.archive.read_bytes())
            rented_training.newest_record(committed, files[rented_training.RECORD])
        except (ValueError, KeyError, EOFError, OSError, tarfile.TarError) as error:
            raise Problem(f"no machine can go on with {self.archive}: {error}") from None

    def command(self) -> str:
        waits = "yes" if self.archive.exists() else ""
        return (
            f"--setenv=UPLOAD_KEY={self.key().decode()} --setenv=WAITS_FOR_FILES={waits} "
            "python3 /root/pricing/scripts/rented_training.py"
        )

    def look(self, address: str, log: str) -> bool:
        status = json.loads(page(address, "status.json"))
        if status["waits_for_files"]:
            self.send(address)
            return False
        if status["saved"] not in (None, self.signature()):
            self.fetch(address, status["saved"])
        if status["saved"] and not self.told:
            say(MLFLOW)
            self.told = True
        if status["done"]:
            say(f"\nThe results are here: {self.folder}")
            if not self.is_finished():
                say("But some attempts have failed. Put the last lines above into the chat.")
        return status["done"]

    def signature(self) -> str | None:
        """Identifies the archive that is here."""
        if not self.archive.exists():
            return None
        return rented_training.sign(self.archive.read_bytes(), self.key())

    def send(self, address: str) -> None:
        """Gives a new machine the files of the last one."""
        content = self.archive.read_bytes()
        request = urllib.request.Request(f"http://{address}/saved.tar.gz", content, method="PUT")
        request.add_header("X-Signature", rented_training.sign(content, self.key()))
        try:
            urllib.request.urlopen(request, timeout=120).close()
        except urllib.error.HTTPError as error:
            raise OSError(f"it does not take the files of the last one ({error})") from None
        say("The new machine has the files of the last one.")

    def fetch(self, address: str, signature: str) -> None:
        """Copies the files of the machine, if all of them have arrived and it has signed them."""
        content = page(address, "saved.tar.gz")
        if not rented_training.is_signed(content, signature, self.key()):
            raise OSError("the copy of its files is damaged")
        for name, file in rented_training.files_in(content).items():
            rented_training.write(self.folder / name, file)
        rented_training.write(self.archive, content)


if __name__ == "__main__":
    sys.exit(verda_rental.main(Training(), __doc__))

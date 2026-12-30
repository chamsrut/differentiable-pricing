#!/usr/bin/env python3
"""Runs the training attempts of task 10C on a rented machine, and shows their files on port 80.

scripts/verda_training.py does everything else: it rents the machine, copies the files, and deletes
the machine. The entries of a machine continue the record of task 10C as it is in Git. So until they
are in Git themselves, nobody may add anything else to it.

http://ADDRESS/log.txt shows what the machine is doing. http://ADDRESS/saved.tar.gz has everything
that another machine needs to go on: the record, the manifest of the dataset, and for each attempt
its state, training curve, log, and model file. The dataset is not in it, because every machine can
make the same one. http://ADDRESS/status.json has the digest of that archive.

The attempts run at the same time, each on a quarter of the machine. Once one of them has failed too
often, a new commit on the branch makes all of them go on with that version. Nobody has to log in.
Two variables can be set for a machine that follows another one. With WAITS_FOR_FILES, it first
waits for an upload of such an archive, and UPLOAD_KEY is the key that must have signed it. It never
goes on with an older version than the last machine had.

It needs Python 3.8 or newer. Everything else, it installs.
"""

from __future__ import annotations

import contextlib
import fcntl
import gzip
import hashlib
import hmac
import io
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import traceback
from collections.abc import Callable, Iterator, Sequence
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, NoReturn

# What this rental trains: the arguments of the training script for each attempt.
ATTEMPTS: Sequence[Sequence[str]] = (["1"], ["2"], ["3"], ["4"])
SHARES = 4  # of the machine. Each attempt gets one, so that all have equally many cores.

ROOT = Path(__file__).resolve().parents[1]
HOME = Path(os.environ.setdefault("HOME", "/root"))
RESULTS = HOME / "results"  # everybody can read what is in there
PYTHON = HOME / "venv/bin/python"
BRANCH = os.environ.get("BRANCH", "claude/zen-clarke-wxzy51")
PORT = int(os.environ.get("PORT", "80"))
KEY = os.environ.get("UPLOAD_KEY", "").encode()
LARGEST_UPLOAD = 100_000_000
MOST_VISITORS = 100  # at the same time
MOST_STARTS = 3  # of one attempt, if it fails again and again
MOST_SILENCE = 900.0  # seconds without a new line from an attempt. A step takes less than a minute.
PAUSE = 20.0  # seconds between two looks at the attempts
SECONDS_BETWEEN_COPIES = 60.0
SECONDS_BETWEEN_NEWS = 300.0

RECORD = "docs/american-dividend-attempts.jsonl"
MANIFEST = "docs/american-dividend-dataset.json"  # in Git after the first rental
DATASET = "data/american-dividend-v1"
OUTPUT = "artifacts/american-dividend-network-v1"
SAVED = re.compile(
    rf"{re.escape(RECORD)}|{DATASET}/manifest\.json"
    rf"|{OUTPUT}/attempt-\d\d/(state\.pt|history\.json|log\.txt|model/\w+\.\w+)"
)

INSTALL = r"""
timeout 900 cloud-init status --wait
systemctl stop '*.timer' apt-daily apt-daily-upgrade unattended-upgrades snapd.socket snapd
export DEBIAN_FRONTEND=noninteractive
set -e
dpkg --configure -a  # in case an update was stopped halfway
apt-get -q update
apt-get -qq -y -o DPkg::Lock::Timeout=600 install \
    build-essential cmake ninja-build python3-dev python3-venv >/dev/null
python3 -m venv "$HOME/venv"
"$HOME/venv/bin/python" -m pip install -q --disable-pip-version-check "torch>=2.4,<3" \
    --index-url https://download.pytorch.org/whl/cpu
touch "$HOME/installed"
"""
# The tests show whether the code gives the right results on this processor, and whether this
# machine makes the same dataset as others.
PREPARE = r"""
set -e
"$HOME/venv/bin/python" -m pip install -q --disable-pip-version-check . "numpy>=2.0"
cmake -S cpp/fast -B build/fast -G Ninja -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build build/fast >/dev/null
ctest --test-dir build/fast --parallel 20 --output-on-failure -R 'math|wide|dividend' -Q \
    --no-tests=error -O "$HOME/tests.txt" || { tail -40 "$HOME/tests.txt"; exit 1; }
tail -3 "$HOME/tests.txt"
"$HOME/venv/bin/python" scripts/generate_american_dividend_dataset.py --small \
    --output "$(mktemp -d)" --expect cpp/fast/data/small_dividend_dataset.json
"""


# --- The files that another machine needs ---------------------------------------------------------


@contextlib.contextmanager
def no_new_entries(root: Path) -> Iterator[None]:
    """Whoever adds something to the record locks its folder first."""
    folder = os.open(root / Path(RECORD).parent, os.O_RDONLY)
    try:
        fcntl.flock(folder, fcntl.LOCK_EX)
        yield
    finally:
        os.close(folder)


def pack(root: Path) -> bytes:
    """An archive of the saved files.

    An attempt is in the record before it has a state, and its model file is complete before the
    record says that it has finished. So while nobody can add an entry, everything fits together.
    """
    with no_new_entries(root):
        paths = [root / RECORD, root / DATASET / "manifest.json", *(root / OUTPUT).rglob("*")]
        names = sorted(str(path.relative_to(root)) for path in paths if path.is_file())
        return pack_files({n: (root / n).read_bytes() for n in names if SAVED.fullmatch(n)})


def pack_files(files: dict[str, bytes]) -> bytes:
    """The same files always give the same archive."""
    content = io.BytesIO()
    with tarfile.open(fileobj=content, mode="w") as archive:
        for name, data in files.items():
            member = tarfile.TarInfo(name)
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
    return gzip.compress(content.getvalue(), mtime=0)


def files_in(archive: bytes) -> dict[str, bytes]:
    """The files of an archive by their names. Nothing else may be in it."""
    files = {}
    with tarfile.open(fileobj=io.BytesIO(archive)) as opened:
        for member in opened:
            if not member.isreg() or not SAVED.fullmatch(member.name):
                raise ValueError(f"{member.name} does not belong into this archive")
            files[member.name] = opened.extractfile(member).read()  # type: ignore[union-attr]
    return files


def write(path: Path, content: bytes) -> None:
    """Replaces a file in one step. Nobody ever sees half of it, not even after a power cut."""
    path.parent.mkdir(parents=True, exist_ok=True)
    unfinished = path.with_name(path.name + ".partial")
    with unfinished.open("wb") as file:
        file.write(content)
        file.flush()
        os.fsync(file.fileno())
    unfinished.replace(path)


def newest_record(committed: bytes, saved: bytes) -> bytes:
    """Two versions of the record. One of them must continue the other."""
    longer, shorter = sorted((committed, saved), key=len, reverse=True)
    if not longer.startswith(shorter):
        raise ValueError("the saved record and the one in Git do not fit together")
    return longer


def last_version(files: dict[str, bytes]) -> str | None:
    """The commit that the last machine used, according to the saved record."""
    entries = map(json.loads, files.get(RECORD, b"").splitlines())
    commits = [entry["commit"] for entry in entries if "commit" in entry]
    return commits[-1] if commits else None


# --- What the machine shows -----------------------------------------------------------------------


def say(text: str) -> None:
    """Adds a line to the log. Its beginning is what the other script looks for."""
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())} {text}\n"
    with (RESULTS / "log.txt").open("a", encoding="utf-8") as log:
        log.write(line)
    print(line, end="", flush=True)


def show(*, waits_for_files: bool = False, done: bool = False) -> None:
    """What the other script needs to know. The signature shows it that a copy is complete."""
    archive = RESULTS / "saved.tar.gz"
    saved = sign(archive.read_bytes(), KEY) if archive.exists() else None
    status = {"waits_for_files": waits_for_files, "saved": saved, "done": done}
    write(RESULTS / "status.json", json.dumps(status).encode())


def publish() -> None:
    write(RESULTS / "saved.tar.gz", pack(ROOT))
    show()


class Server(ThreadingHTTPServer):
    """Each visitor gets a thread, but not if there are too many of them."""

    def process_request(self, request: Any, client_address: Any) -> None:
        if threading.active_count() > MOST_VISITORS:
            self.shutdown_request(request)
        else:
            super().process_request(request, client_address)


class Visit(SimpleHTTPRequestHandler):
    """Shows the results to everybody, and takes one archive from whoever has the key."""

    timeout = 60  # seconds without a word
    uploads: queue.Queue[bytes] = queue.Queue(maxsize=1)

    def do_PUT(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        content = self.rfile.read(length) if 0 < length <= LARGEST_UPLOAD else b""
        signature = self.headers.get("X-Signature", "")
        good = is_signed(content, signature, KEY)
        if good:
            with contextlib.suppress(queue.Full):
                self.uploads.put_nowait(content)
        self.send_response(204 if good else 403)
        self.end_headers()

    def log_message(self, *_: object) -> None:
        pass


def sign(content: bytes, key: bytes) -> str:
    return hmac.new(key, content, hashlib.sha256).hexdigest()


def is_signed(content: bytes, signature: str, key: bytes) -> bool:
    expected = sign(content, key).encode()
    return bool(key and content) and hmac.compare_digest(expected, signature.encode())


def serve() -> Server:
    server = Server(("", PORT), partial(Visit, directory=str(RESULTS)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


# --- The job --------------------------------------------------------------------------------------


def shell(commands: str) -> None:
    """Runs these commands in the repository. Their output goes to the log."""
    with (RESULTS / "log.txt").open("ab") as log:
        subprocess.run(["bash", "-c", commands], cwd=ROOT, stdout=log, stderr=log, check=True)


def python(*arguments: str) -> None:
    with (RESULTS / "log.txt").open("ab") as log:
        subprocess.run([str(PYTHON), *arguments], cwd=ROOT, stdout=log, stderr=log, check=True)


def install() -> None:
    """What a new machine lacks, once nothing else is installing or updating anything."""
    tries = 0
    while not (HOME / "installed").exists():
        try:
            shell(INSTALL)
        except subprocess.CalledProcessError:
            tries += 1
            if tries == 10:
                raise
            say("the installation failed, and starts again soon")
            time.sleep(PAUSE)


def earlier_files() -> dict[str, bytes]:
    """The files to go on with, from an earlier start here or from another machine."""
    archive = RESULTS / "saved.tar.gz"
    if archive.exists():
        return files_in(archive.read_bytes())
    if not os.environ.get("WAITS_FOR_FILES"):
        return {}
    say("waiting for the files of the last machine")
    show(waits_for_files=True)
    content = Visit.uploads.get()
    files = files_in(content)
    write(archive, content)
    show()
    say(f"got {len(files)} files")
    return files


def make_dataset(files: dict[str, bytes]) -> None:
    """The whole dataset the first time. Later only what training reads, and it must be the same.

    As long as no attempt has started, a correction may still change the dataset. So until then,
    another version makes it again.
    """
    manifest, committed = ROOT / DATASET / "manifest.json", ROOT / MANIFEST
    known = committed.read_bytes() if committed.exists() else None
    if known is None and b'"attempt_started"' in files.get(RECORD, b""):
        known = files.get(f"{DATASET}/manifest.json")
    if known is not None and manifest.exists() and manifest.read_bytes() == known:
        return
    if manifest.parent.exists():
        shutil.rmtree(manifest.parent)
    program = "scripts/generate_american_dividend_dataset.py"
    if known is None:
        python(program)
        return
    expected = HOME / "expected_manifest.json"
    write(expected, known)
    python(program, "--partitions", "train", "validation", "--expect", str(expected))
    write(manifest, known)


def restore(files: dict[str, bytes]) -> None:
    for name, content in files.items():
        path = ROOT / name
        write(path, newest_record(path.read_bytes(), content) if name == RECORD else content)


def shares_of_the_machine(count: int, system: Path = Path("/sys/devices/system/cpu")) -> list[str]:
    """Equal parts of the machine, as lists for taskset.

    The two threads of a core stay together, and so do neighbours on the same chip.
    """
    cores = set()
    for topology in system.glob("cpu[0-9]*/topology"):
        chip = int((topology / "physical_package_id").read_text())
        threads = (topology / "thread_siblings_list").read_text().strip()
        cores.add((chip, int(re.split("[-,]", threads)[0]), threads))
    size = len(cores) // count
    if size == 0:
        raise ValueError(f"{len(cores)} cores are too few for {count} attempts")
    ordered = [threads for _, _, threads in sorted(cores)]
    return [",".join(ordered[first * size : (first + 1) * size]) for first in range(count)]


def attempt_folder(attempt: int) -> Path:
    return ROOT / OUTPUT / f"attempt-{attempt:02d}"


def finished_attempts(root: Path = ROOT) -> set[int]:
    entries = map(json.loads, (root / RECORD).read_text().splitlines())
    return {entry["attempt"] for entry in entries if entry["event"] == "attempt_finished"}


def all_are_finished(root: Path) -> bool:
    """Whether the files in this folder have the results of every attempt of this rental."""
    if not (root / RECORD).exists():
        return False
    return {int(attempt[0]) for attempt in ATTEMPTS} <= finished_attempts(root)


def news(number: int) -> str:
    """Where an attempt is, according to its training curve."""
    history = attempt_folder(number) / "history.json"
    steps = json.loads(history.read_text())["steps"] if history.exists() else []
    if not steps:
        return f"attempt {number}: no step yet"
    best = min(step["validation_price_rmse"] for step in steps)
    return (
        f"attempt {number}: step {steps[-1]['step']} after {steps[-1]['seconds'] / 60:.0f} min, "
        f"best price RMSE {best:.2e}"
    )


def git(*arguments: str) -> str:
    output = subprocess.run(["git", *arguments], cwd=ROOT, stdout=subprocess.PIPE, check=True)
    return output.stdout.decode().strip()


def is_there_a_new_commit() -> bool:
    try:
        git("fetch", "-q", "origin", BRANCH)
        return git("rev-parse", "FETCH_HEAD") != git("rev-parse", "HEAD")
    except subprocess.CalledProcessError:
        return False


def is_older_than(commit: str) -> bool:
    """Whether this is an earlier version than that commit of the branch."""
    before = subprocess.run(["git", "merge-base", "--is-ancestor", "HEAD", commit], cwd=ROOT)
    return before.returncode == 0 and git("rev-parse", "HEAD") != commit


def start_again_with(commit: str) -> NoReturn:
    """Replaces this program by the one of that commit, which finds all files that are here."""
    git("checkout", "-q", "--force", "--detach", commit)
    test = [sys.executable, "-c", "import rented_training"]
    subprocess.run(test, cwd=ROOT / "scripts", check=True)  # or nobody would wait for a better one
    os.execv(sys.executable, [sys.executable, str(Path(__file__).resolve())])


def quietly(action: Callable[[], object]) -> None:
    """For what may fail without harm, because it is done again soon."""
    try:
        action()
    except Exception as error:
        say(f"this did not work: {error!r}")


class Attempts:
    """The training runs of this rental that had not finished when this program started."""

    def __init__(self) -> None:
        done, shares = finished_attempts(), shares_of_the_machine(SHARES)
        self.commands = {
            int(arguments[0]): [
                *("taskset", "-c", shares[share], str(PYTHON)),
                *("scripts/train_american_dividend_network.py", *arguments),
            ]
            for share, arguments in enumerate(ATTEMPTS)
            if int(arguments[0]) not in done
        }
        self.starts = dict.fromkeys(self.commands, 0)
        self.running: dict[int, subprocess.Popen[Any]] = {}
        self.finished: list[int] = []
        self.failed: list[int] = []

    def start(self, number: int) -> None:
        path = attempt_folder(number) / "log.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()  # so that it does not seem to be silent already
        with path.open("ab") as log:
            self.running[number] = subprocess.Popen(
                self.commands[number], cwd=ROOT, stdout=log, stderr=log
            )
        self.starts[number] += 1
        say(f"attempt {number} has started")

    def look(self) -> None:
        """Notes which attempts have ended. A failed one gets another chance, up to a limit."""
        for number, process in list(self.running.items()):
            log = attempt_folder(number) / "log.txt"
            if process.poll() is None:
                if time.time() - log.stat().st_mtime < MOST_SILENCE:
                    continue
                say(f"attempt {number} does not answer any more")
                process.kill()
                process.wait()
            del self.running[number]
            if process.returncode == 0:
                say(f"attempt {number} has finished")
                self.finished.append(number)
                continue
            last = "\n".join(log.read_text(errors="replace").splitlines()[-15:])
            say(f"attempt {number} has failed, with these last lines:\n{last}")
            if self.starts[number] < MOST_STARTS:
                self.start(number)
            else:
                say(f"attempt {number} only starts again when {BRANCH} has a new commit")
                self.failed.append(number)

    def stop(self) -> None:
        """Each attempt loses one step at most."""
        for process in self.running.values():
            process.terminate()
        for process in self.running.values():
            process.wait()


def train() -> str:
    """Runs all attempts until each has ended, and says how that went.

    If one of them fails, the others go on until there is a new commit, which may correct it. If all
    of them fail, so does this function.
    """
    attempts = Attempts()
    copied = told = time.monotonic()
    try:
        for number in attempts.commands:
            attempts.start(number)
        while attempts.running:
            time.sleep(PAUSE)
            attempts.look()
            if attempts.running and attempts.failed and is_there_a_new_commit():
                break
            if time.monotonic() > copied + SECONDS_BETWEEN_COPIES:
                quietly(publish)
                copied = time.monotonic()
            if attempts.running and time.monotonic() > told + SECONDS_BETWEEN_NEWS:
                quietly(lambda: say("; ".join(map(news, attempts.running))))
                told = time.monotonic()
    finally:
        attempts.stop()
        publish()
    if attempts.running:
        say(f"all attempts go on with the new commit on {BRANCH}")
        start_again_with("FETCH_HEAD")
    if not attempts.failed:
        return "all done"
    failed = ", ".join(map(str, attempts.failed))
    if not attempts.finished:
        raise RuntimeError(f"no attempt has finished, and these have failed: {failed}")
    return f"done, but these attempts have failed: {failed}"


def job() -> str:
    files = earlier_files()
    last = last_version(files)
    if last is not None and is_older_than(last):
        say(f"the last machine had a newer version: {last}")
        start_again_with(last)
    newest_record((ROOT / RECORD).read_bytes(), files.get(RECORD, b""))  # or all is in vain
    install()
    shell(PREPARE)
    make_dataset(files)
    restore(files)
    return train()


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(FileNotFoundError):  # the image may have a firewall
        subprocess.run(["ufw", "allow", f"{PORT}/tcp"], check=False)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, stdout=subprocess.PIPE)
    say(f"commit {commit.stdout.decode().strip()} on {os.cpu_count()} cores")
    show()
    serve()
    try:
        result = job()
    except Exception:
        say(traceback.format_exc().rstrip())
        say(f"it failed, and only starts again when {BRANCH} has a new commit")
        while True:
            if is_there_a_new_commit():
                quietly(lambda: start_again_with("FETCH_HEAD"))
            time.sleep(PAUSE)
    say(result)
    show(done=True)
    threading.Event().wait()  # so that the results can be fetched


if __name__ == "__main__":
    main()

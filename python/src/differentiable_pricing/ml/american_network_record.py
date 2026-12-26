"""The append-only record of task 10B: every attempt, every look at a holdout, every gate.

The file holds one JSON object per line. Each entry has the digest of everything before it, so a
line that was changed or removed later shows.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
from collections.abc import Iterator, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


class RecordError(ValueError):
    """The record was changed, or an entry would break its rules."""


class AlreadyRecordedError(RecordError):
    """Something that may happen only once is in the record already."""


@contextlib.contextmanager
def locked(folder: Path, *, wait: bool = True) -> Iterator[None]:
    """Keeps out every other process that locks the same folder.

    Without ``wait``, this fails if another process has it. The lock ends with the process at the
    latest.
    """
    handle = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        except BlockingIOError:
            raise RuntimeError(f"another process is using {folder}") from None
        yield
    finally:
        os.close(handle)


def _digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def read_record(path: Path) -> list[dict[str, Any]]:
    """All entries, after checking that each one still follows what was before it."""
    content = path.read_bytes() if path.exists() else b""
    if content and not content.endswith(b"\n"):
        raise RecordError(f"{path} ends in the middle of an entry")
    entries = []
    place = 0
    for line in content.splitlines(keepends=True):
        entry = json.loads(line)
        if entry.get("previous") != _digest(content[:place]):
            raise RecordError(f"line {len(entries) + 1} of {path} does not follow the lines above")
        entries.append(entry)
        place += len(line)
    return entries


def add_entry(
    path: Path, event: str, entry: Mapping[str, Any], *, once: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Adds one entry at the end of the record and returns it as written.

    With ``once``, this fails if an entry of the same kind already has these values. Several
    processes can add entries at the same time. A crash leaves the record as it was or complete.
    """
    with locked(path.parent):
        if once is not None and find_entries(path, event, **once):
            raise AlreadyRecordedError(f"{path} already has {event} with {dict(once)}")
        read_record(path)
        content = path.read_bytes() if path.exists() else b""
        complete = {
            "event": event,
            "utc": datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S"),
            **entry,
            "previous": _digest(content),
        }
        line = json.dumps(complete, allow_nan=False) + "\n"
        partial = path.with_name(path.name + ".partial")
        with partial.open("wb") as stream:
            stream.write(content + line.encode())
            stream.flush()
            os.fsync(stream.fileno())
        partial.replace(path)
    return complete


def find_entries(path: Path, event: str, **values: Any) -> list[dict[str, Any]]:
    """The entries of one kind that have these values."""
    return [
        entry
        for entry in read_record(path)
        if entry["event"] == event and all(entry.get(name) == values[name] for name in values)
    ]

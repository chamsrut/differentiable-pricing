"""Reads the dataset of task 10A for task 10B.

The final set belongs to the final evaluation alone. Nothing here opens it, and nothing asks whether
it is there. Every look at a holdout is recorded before it happens.
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Final

import numpy as np

from .american_network_record import AlreadyRecordedError, add_entry

FREE: Final = ("train", "validation", "stress")
RECORDED: Final = ("holdout_1", "holdout_2")
CONTRACT: Final = (
    "type",
    "spot",
    "strike",
    "maturity",
    "rate",
    "dividend_yield",
    "volatility",
)
LABELS: Final = ("price", "delta", "vega")


class PartitionError(ValueError):
    """A partition that this code may not read, or a file that is not the frozen one."""


def read_partition(
    dataset: Path,
    manifest: Path,
    partition: str,
    *,
    record: Path | None = None,
    reason: str = "",
) -> np.ndarray:
    """All rows of a partition, after comparing its files with the frozen manifest.

    A holdout needs the record and a reason. The second holdout can be read only once.
    """
    if partition in RECORDED:
        if record is None or not reason:
            raise PartitionError(f"every use of {partition} must be recorded with its reason")
        once = {"partition": partition} if partition == "holdout_2" else None
        try:
            add_entry(record, "holdout", {"partition": partition, "reason": reason}, once=once)
        except AlreadyRecordedError:
            raise PartitionError(f"{partition} was already used") from None
    elif partition not in FREE:
        raise PartitionError(f"{partition} is not open to this code")
    files = json.loads(manifest.read_bytes())["files"]
    parts = []
    for name in sorted(name for name in files if name.split("/")[0] == partition):
        content = (dataset / name).read_bytes()
        if hashlib.sha256(content).hexdigest() != files[name]["sha256"]:
            raise PartitionError(f"{dataset / name} is not the frozen file")
        parts.append(np.load(io.BytesIO(content), allow_pickle=False))
    if not parts:
        raise PartitionError(f"the manifest has no files of {partition}")
    return np.concatenate(parts)


def can_exercise_early(rows: np.ndarray) -> np.ndarray:
    """Whether waiting can cost something. Everywhere else the price is the European one."""
    call = rows["type"] == 1.0
    # A call is a put with its rate and dividend yield swapped.
    rate = np.where(call, rows["dividend_yield"], rows["rate"])
    dividend_yield = np.where(call, rows["rate"], rows["dividend_yield"])
    return (rate > 0.0) | ((rate == 0.0) & (dividend_yield < 0.0))

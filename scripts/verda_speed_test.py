#!/usr/bin/env python3
"""Rents a machine at Verda, lets it run the speed test of task 10B, and deletes it (DEC-058).

    python3 scripts/verda_speed_test.py             # the whole test, probably less than an hour
    python3 scripts/verda_speed_test.py --delete    # only delete what an earlier start left behind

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

import contextlib
import hashlib
import re
import sys
import tempfile
from pathlib import Path

import verda_rental
from verda_rental import Problem, page, say


def collect(address: str, log: str) -> None:
    """Copies the newest archive to this computer, and checks that it is complete."""
    checksum, name = re.findall(r"^([0-9a-f]{64})  (results-\d+\.tar\.gz)$", log, re.M)[-1]
    content = page(address, name)
    if hashlib.sha256(content).hexdigest() != checksum:
        raise OSError(f"the copy of {name} is damaged")
    for folder in (Path.cwd(), Path.home(), Path(tempfile.gettempdir())):
        with contextlib.suppress(OSError):
            (folder / name).write_bytes(content)
            say(f"\nThe results are here: {folder / name}")
            return
    raise Problem("the results cannot be saved")


class SpeedTest(verda_rental.Job):
    name = "pricing-speed-test"
    what = "test"
    expectation = "The test probably takes less than an hour."
    minutes = 180.0
    log = Path("speed-test-log.txt")

    def command(self) -> str:
        return "bash /root/pricing/scripts/rented_speed_test.sh"

    def look(self, address: str, log: str) -> bool:
        if not verda_rental.is_done(log):
            return False
        collect(address, log)
        return True


if __name__ == "__main__":
    sys.exit(verda_rental.main(SpeedTest(), __doc__))

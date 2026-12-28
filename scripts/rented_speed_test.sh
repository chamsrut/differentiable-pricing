#!/usr/bin/env bash
# Runs the speed test of task 10B on a rented machine, and shows the results on port 80 (DEC-058).
#
# Wait until no attempt is running, and add nothing to the record of task 10B until the results are
# back. The new entries continue the record as it is when the machine starts.
#
# scripts/verda_speed_test.py does everything else: it rents the machine, copies the results, and
# deletes the machine. By hand, it goes like this:
#
# 1. Rent a machine of the type CPU-TURIN.360V.1440G at Verda, with Ubuntu 24.04 and a public
#    address. Give it this startup script:
#
#        #!/bin/bash
#        until command -v git; do apt-get update && apt-get install -y git || sleep 10; done
#        until [ -d /root/pricing ]; do
#            git clone -b claude/zen-clarke-wxzy51 \
#                https://github.com/chamsrut/differentiable-pricing /root/pricing || sleep 10
#        done
#        systemd-run --unit=speed-test bash /root/pricing/scripts/rented_speed_test.sh
#
# 2. http://ADDRESS/log.txt shows what it is doing. Once it says "all done", http://ADDRESS/ lists
#    an archive with the record, its new entries, and the reports.
# 3. Delete the machine, and select its storage too, because both cost money until then.
#
# Nobody has to log in. After a failure, it waits for a new commit on the branch and starts again.
set -uo pipefail
export HOME=${HOME:-/root} DEBIAN_FRONTEND=noninteractive
BRANCH=${BRANCH:-claude/zen-clarke-wxzy51}
PORT=${PORT:-80}
PAUSE=${PAUSE:-60}
RESULTS=$HOME/results
PYTHON=$HOME/venv/bin/python
RECORD=docs/american-network-attempts.jsonl
MODELS=cpp/fast/models/american-network-v1-attempts
OUTPUT=artifacts/american-network-v1

say() { echo "$(date -u '+%F %T') $*"; }

install_once() {
    apt-get -q update &&
        apt-get -qq -y -o DPkg::Lock::Timeout=600 install \
            build-essential cmake ninja-build python3-dev python3-venv >/dev/null &&
        python3 -m venv "$HOME/venv" &&
        "$PYTHON" -m pip install -q . "numpy>=2.0"
}

install() { # what a new machine lacks, once nothing else is installing or updating anything
    timeout 900 cloud-init status --wait
    systemctl stop '*.timer' apt-daily apt-daily-upgrade unattended-upgrades snapd.socket snapd
    local try
    for try in {1..10}; do
        install_once && return 0
        say "try $try to install failed, and the next one starts soon"
        sleep "$PAUSE"
    done
    return 1
}

is_the_right_machine() {
    "$PYTHON" - <<'END'
import sys

sys.path.insert(0, "scripts")
import benchmark_american_network as benchmark

if not benchmark.limits_hold_here():
    sys.exit(f"the limits do not hold on this type of machine: {benchmark.processor()}")
END
}

pack() { # under a new name each time, so that nothing is lost if it runs again
    local name
    name=results-$(date -u '+%H%M%S').tar.gz
    tar -czf "$RESULTS/unfinished" "$RECORD" $(compgen -G "$OUTPUT/speed-*.json") \
        $(compgen -G "$OUTPUT/*/speed.json") &&
        mv "$RESULTS/unfinished" "$RESULTS/$name" &&
        (cd "$RESULTS" && sha256sum "$name")
}

measure() {
    local try
    mkdir -p "$OUTPUT" && cp -r "$MODELS"/attempt-* "$OUTPUT/" || return 1
    for try in {1..10}; do
        "$PYTHON" scripts/benchmark_american_network.py 2>&1 | tee "$RESULTS/comparison.txt"
        if compgen -G "$OUTPUT/speed-*.json" >/dev/null; then
            pack && grep -q "every network has its entry" "$RESULTS/comparison.txt"
            return # whatever the verdict on the networks
        fi
        grep -q "something else was running" "$RESULTS/comparison.txt" || return 1
        say "try $try met a machine that was not quiet, and the next one starts soon"
        sleep "$PAUSE"
    done
    return 1
}

is_there_a_new_commit() {
    git fetch -q origin "$BRANCH" && [ "$(git rev-parse FETCH_HEAD)" != "$(git rev-parse HEAD)" ]
}

cd "$(dirname "$0")/.." || exit 1
if [ -z "${LOGGED:-}" ]; then
    export LOGGED=yes
    mkdir -p "$RESULTS"
    command -v ufw >/dev/null && ufw allow "$PORT/tcp" # the image may have a firewall
    python3 -m http.server "$PORT" --directory "$RESULTS" >/dev/null 2>&1 &
    exec > >(tee -a "$RESULTS/log.txt") 2>&1
fi
say "commit $(git rev-parse HEAD) on $(nproc) cores"
lscpu
if install && is_the_right_machine && measure; then
    say "all done"
    sleep infinity # so that the results can be fetched
fi
say "it failed, and starts again when $BRANCH has a new commit"
until is_there_a_new_commit; do sleep 20; done
rm -f "$OUTPUT"/speed-*.json
git checkout -q --force --detach FETCH_HEAD
exec bash scripts/rented_speed_test.sh

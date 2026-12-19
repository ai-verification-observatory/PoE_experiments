"""Measure runtime of local per-CPU workers in predicted and adjacent time windows."""

import argparse
import csv
import json
import os
import re
import time
from contextlib import ExitStack
from pathlib import Path

CLOCK = time.monotonic_ns
PROTOCOL = json.loads((Path(__file__).parent / "results/protocol.json").read_text())


def wait_until(target):
    seconds = (target - CLOCK()) / 1e9
    if seconds > 0:
        time.sleep(seconds)


def snapshot(files):
    counts = {}
    for fd in files:
        try:
            counts[fd] = int(os.pread(fd, 160, 0).split()[0])
        except (OSError, ValueError, IndexError):
            continue
    return counts


def measure(center, cpus):
    width = PROTOCOL["worker_window_ms"] * 1000000
    wait_until(center - 950000000)
    with ExitStack() as stack:
        files = []
        for path in Path("/proc").glob("[0-9]*/comm"):
            try:
                match = re.match(r"kworker/(\d+):", path.read_text(errors="replace"))
                if match and int(match[1]) in cpus:
                    stream = stack.enter_context((path.parent / "schedstat").open("rb"))
                    files.append(stream.fileno())
            except OSError:
                continue
        if not files:
            raise RuntimeError("no readable worker counters on selected CPUs")
        samples = []
        for sign in (-3, -1, 1, 3):
            target = center + sign * width // 2
            wait_until(target)
            if CLOCK() > target + width // 2:
                raise RuntimeError("missed sampling window")
            samples.append(snapshot(files))
    for phase, before, after in zip(
        ("before", "predicted", "after"), samples[:-1], samples[1:], strict=True
    ):
        changes = [after[k] - before[k] for k in before.keys() & after.keys()]
        if not changes:
            raise RuntimeError("no continuous worker observations")
        lo = PROTOCOL["worker_min_ms"] * 1000000
        hi = PROTOCOL["worker_max_ms"] * 1000000
        yield phase, sum(lo <= ns <= hi for ns in changes), max(changes) / 1000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "anchor_ns", type=int, help="begin_ns of a previous local polling pause"
    )
    parser.add_argument("cpus", type=int, nargs="+", help="allocated CPUs to observe")
    parser.add_argument("--windows", type=int, default=3)
    parser.add_argument("--period-ms", type=int, default=10240)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cpus = set(args.cpus)
    if not cpus <= os.sched_getaffinity(0) or args.windows < 1 or args.period_ms < 1200:
        parser.error("check CPU allocation, period and window count")
    observer = int(os.environ["POE_OBSERVER_CPU"])
    if observer in cpus or observer not in os.sched_getaffinity(0):
        parser.error("select a separate allocated observer CPU")
    os.sched_setaffinity(0, {observer})
    first = CLOCK() + 1200000000
    period = args.period_ms * 1000000
    first += (args.anchor_ns - first) % period
    with args.out.open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["center_delta_ms", "phase", "hits", "largest_worker_us"])
        for i in range(args.windows):
            for row in measure(first + i * period, cpus):
                writer.writerow((i * args.period_ms, *row))


if __name__ == "__main__":
    main()

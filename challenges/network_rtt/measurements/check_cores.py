"""Poll the clock on requested CPUs simultaneously. No GPU, packets or known timer phase needed."""

import argparse
import csv
import os
import subprocess
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def summarize(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    gaps = [float(r["gap_us"]) for r in rows]
    waits = [float(r["wait_us"]) for r in rows]
    # The logger records gaps >=30 us and all observed preemptions.
    return {
        "cpu": int(path.stem[3:]),
        "max_logged_gap_us": max(gaps, default=0),
        "max_wait_us": max(waits, default=0),
        "gaps_above_100us": sum(g > 100 for g in gaps),
        "gaps_above_1ms": sum(g > 1000 for g in gaps),
    }


def sample(cpus, seconds, out):
    if len(cpus) != len(set(cpus)) or not set(cpus).issubset(os.sched_getaffinity(0)):
        raise ValueError("Specify distinct CPUs allowed for this process")
    if not 0 < seconds <= 120:
        raise ValueError(
            "Choose a positive duration up to 120 seconds for the fixed event buffer"
        )
    nodes = [
        int(next(Path(f"/sys/devices/system/cpu/cpu{c}").glob("node[0-9]*")).name[4:])
        for c in cpus
    ]
    print(
        "Starting simultaneous CPU probes for", seconds, "seconds on", cpus, flush=True
    )
    jobs = []
    at = time.monotonic_ns() + 800_000_000
    with (out / "bounds.csv").open("x") as f:
        csv.writer(f).writerows([["start_ns", "end_ns"], [at, at + int(seconds * 1e9)]])
    try:
        for cpu, node in zip(cpus, nodes):
            cmd = [
                "numactl",
                f"--membind={node}",
                str(HERE / "build" / "spin"),
                str(cpu),
                str(at),
                str(int(seconds * 1e9)),
                str(out / f"cpu{cpu}.csv"),
            ]
            jobs.append(subprocess.Popen(cmd))
        for job in jobs:
            status = job.wait()
            if status:
                raise RuntimeError(
                    f"Probe failed with status {status} on CPU {job.args[3]}"
                )
    finally:
        for job in jobs:
            if job.poll() is None:
                job.terminate()
                job.wait()
    summary = [summarize(out / f"cpu{c}.csv") for c in cpus]
    with (out / "summary.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=summary[0].keys())
        w.writeheader()
        w.writerows(summary)
    print((out / "summary.csv").read_text(), end="")
    print("A quiet sample only covers the measurement interval.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cpus", type=int, nargs="+")
    parser.add_argument("--seconds", type=float, default=32)
    parser.add_argument("--save", type=Path, help="New directory for raw observations")
    args = parser.parse_args()
    if args.save:
        args.save.mkdir(parents=True)
        sample(args.cpus, args.seconds, args.save)
    else:
        with tempfile.TemporaryDirectory() as d:
            sample(args.cpus, args.seconds, Path(d))


if __name__ == "__main__":
    main()

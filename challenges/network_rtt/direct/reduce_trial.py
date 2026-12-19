"""Reduce a completed run to anonymous duration counts and consecutive block summaries."""

import argparse
import csv
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from summarize import read_endpoint, require, write_csv


def quantile(values, pct):
    k = (len(values) * pct - 1) // 100
    return int(np.partition(values, k)[k])


def stop_window(source, out, start, end, keep):
    pause = json.loads((source / "pause.json").read_text())
    a, b = pause["start_ns"], pause["end_ns"]
    ids = np.flatnonzero(keep & (start >= a) & (end <= b))
    require(len(ids) and np.all(np.diff(ids) == 1), "no continuous stopped sample")
    t0 = int(start[keep][0])
    require(
        t0 < a < b < end[-1] and pause["stopped_threads"] > 0, "invalid stop window"
    )
    info = {
        "threads": pause["stopped_threads"],
        "begin_ns": a - t0,
        "end_ns": b - t0,
        "first_seq": int(ids[0]) + 1,
        "last_seq": int(ids[-1]) + 1,
        "n": len(ids),
        "bin_ns": 100_000_000,
    }
    (out / "stop.json").write_text(json.dumps(info, indent=2) + "\n")
    # Chart bins count completions. The headline also requires the start to
    # be within the stop window. Keep the final partial bin separate.
    edges = np.arange(t0, end[-1] + info["bin_ns"] + 1, info["bin_ns"])
    bins = np.searchsorted(end[keep], edges)
    latency = (end - start)[keep]
    rows = []
    for i, (lo, hi) in enumerate(itertools.pairwise(bins)):
        p99 = quantile(latency[lo:hi], 99) if hi > lo else ""
        rows.append((i, hi - lo, p99))
    write_csv(out / "bins.csv", ("bin", "completions", "p99_ns"), rows)
    return (end - start)[ids]


def reduce_trial(source, out, cfg):
    out.mkdir()
    plan = {
        key: cfg[key]
        for key in (
            "mode",
            "schedule",
            "n",
            "per",
            "blocks",
            "hz",
            "warm",
            "skip",
            "inference",
        )
    }
    per, blocks, warm, skip = (plan[k] for k in ("per", "blocks", "warm", "skip"))
    n = warm + blocks * (per + skip)
    require(plan["n"] == blocks * per, "unexpected count")
    keep = np.zeros(n, dtype=bool)
    keep[warm:].reshape(blocks, per + skip)[:, skip:] = True
    is_udp = plan["mode"] == "udp"
    if is_udp:
        records, _ = read_endpoint(source / "witness.bin", n, 10)
        before, begin, sent, tx, rx, wall, got, checked, verified, cpu = records
        require(
            np.all(
                (before <= begin)
                & (begin <= sent)
                & (tx > 0)
                & (rx > tx)
                & (rx <= wall)
                & (got <= checked)
                & (checked <= verified)
            ),
            "witness times",
        )
        require(
            np.all(tx[1:] > rx[:-1]) and np.all(begin[1:] >= verified[:-1]),
            "overlapping requests",
        )
        require(np.isin(cpu, cfg["witness"][:2]).all(), "unexpected reader")
        values = {"witness": rx - tx, "verified": verified - begin}
    else:
        start, end, reads = np.fromfile(source / "witness.bin", "<i8").reshape(n, 3).T
        require(
            np.all((end > start) & (reads > 0)) and np.all(start[1:] > end[:-1]),
            "RC times",
        )
        values = {"witness": end - start}
    if plan["inference"]:
        with (source / "cycles.csv").open() as f:
            cycles = [row for row in csv.DictReader(f) if row["window"] == "overlap"]
        require(len(cycles) > 1, "missing inference overlap")
        plan["overlap_cycles"] = len(cycles)
        if plan["mode"] == "local":
            require(
                int(cycles[0]["start"]) < start[0] < end[-1] < int(cycles[-1]["end"]),
                "local trial outside inference",
            )
    arrived, answer, finished = np.fromfile(source / "gpu.bin", "<i8").reshape(n, 3).T
    require(
        np.all((answer > arrived) & (finished >= answer))
        and np.all(arrived[1:] > finished[:-1]),
        "GPU times",
    )
    values.update(answer=answer - arrived, publish=finished - arrived)
    # Differences are always within one clock domain. The GPU endpoint for
    # UDP is send completion, for RC it is publication of the ready flag.
    measured = {name: v[keep] for name, v in values.items()}
    blocks_out = []
    for metric, samples in measured.items():
        for i, block in enumerate(samples.reshape(blocks, per)):
            blocks_out.append(
                (
                    metric,
                    i + 1,
                    per,
                    quantile(block, 50),
                    max(block),
                    int((block > 100000).sum()),
                )
            )
    if plan["schedule"] == "pause":
        require(plan["mode"] == "split", "pause needs a shared monotonic clock")
        measured["stopped"] = stop_window(source, out, start, end, keep)
    write_csv(
        out / "blocks.csv",
        ("metric", "block", "n", "median_ns", "max_ns", "over_100us"),
        blocks_out,
    )

    def histograms():
        for metric, samples in measured.items():
            durations, counts = np.unique(samples, return_counts=True)
            for duration, count in zip(durations, counts):
                yield metric, duration, count

    write_csv(out / "timings.csv", ("metric", "ns", "count"), histograms())
    (out / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    reduce_trial(
        args.source, args.out, json.loads((args.source / "run.json").read_text())
    )

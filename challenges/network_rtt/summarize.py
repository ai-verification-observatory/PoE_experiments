"""Reduce a completed trial to durations and counts, without endpoint metadata."""

import argparse
import csv
import json
import struct
from pathlib import Path

import numpy as np

# Index = witness bit + 2 * responder bit.
ARMS = ("1x1", "2x1", "1x2", "2x2")
MS = 1_000_000


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def write_csv(path, columns, rows):
    with path.open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def read_endpoint(path, count, width):
    records = np.memmap(path, dtype="<i8", mode="r", shape=(count, width))
    logs = []
    with path.open("rb") as stream:
        stream.seek(records.nbytes)
        for _ in range(2):
            (size,) = struct.unpack("<Q", stream.read(8))
            require(size <= 250000, "invalid gap log length")
            events = np.fromfile(stream, "<i8", size * 6).reshape(size, 6)
            require((events[:, 0] < events[:, 1]).all(), "invalid polling interval")
            logs.append(events)
        require(not stream.read(1), "unexpected extra records")
    return records.T, logs[0]


def gaps(side, events, rx, wall, monotonic, backup, arm, bit):
    # This local offset is only for matching an RX stamp to a primary gap.
    # No offset estimates enter the measured durations or cross between hosts.
    offset = int(np.median(wall - monotonic))
    arrivals = rx - offset
    require((np.diff(arrivals) > 0).all(), "nonmonotonic arrivals")
    for start, end, *_ in events:
        if start < monotonic[0] or end > monotonic[-1] or end - start <= 500_000:
            continue
        lo, hi = np.searchsorted(arrivals, (start + 5000, end - 5000))
        indices = np.arange(lo, hi)
        measured = indices[arm[indices] >= 0]
        dual = measured[(arm[measured] & bit) != 0]
        yield (side, end - start, len(measured) - len(dual), len(dual), int(backup[dual].sum()))


def histogram(metrics, arms):
    # Exact integer ns, one row per distinct duration, no per-packet chronology.
    for name, durations in metrics.items():
        by_arm = [np.unique(durations[arm], return_counts=True) for arm in arms]
        values = np.unique(np.concatenate([v for v, _ in by_arm]))
        counts = np.zeros((len(values), len(ARMS)), dtype=np.int64)
        for i, (v, n) in enumerate(by_arm):
            counts[np.searchsorted(values, v), i] = n
        for ns, row in zip(values, counts):
            yield (name, ns, *row)


def summarize(source, out):
    config = json.loads((source / "run.json").read_text())
    order = [int(x) for x in config["order"]]
    require(
        len(order) % 4 == 0
        and all(sorted(order[i : i + 4]) == list(range(4)) for i in range(0, len(order), 4)),
        "incomplete randomized round",
    )
    per, warm, skip = (int(config[key]) for key in ("per", "warm", "skip"))
    n = warm + (per + skip) * len(order)
    require(config["n"] == per * len(order), "unexpected measured count")
    arm = np.full(n, -1, dtype=np.int8)
    blocks = []
    for i, a in enumerate(order):
        start = warm + i * (per + skip) + skip
        block = slice(start, start + per)
        arm[block] = a
        blocks.append((i // 4 + 1, ARMS[a], block))
    w, wg = read_endpoint(source / "witness.bin", n, 10)
    r, rg = read_endpoint(source / "server.bin", n, 8)
    due, before, sent, tx, rx, wall, got, checked, verified, wc = w
    req_rx, req_wall, req_got, start, end, send, reply_tx, rc = r
    rtt = rx - tx
    application = verified - before
    service = reply_tx - req_rx
    call = end - start
    require(
        (
            (0 < tx)
            & (rx <= wall)
            & (due <= before)
            & (before <= sent)
            & (before <= got)
            & (got <= checked)
            & (checked <= verified)
        ).all(),
        "invalid witness timestamps",
    )
    require(
        ((0 < req_rx) & (req_rx <= req_wall) & (req_got <= start) & (end <= send)).all(),
        "invalid responder timestamps",
    )
    require(
        ((application >= rtt) & (rtt >= service) & (service >= call) & (call > 0)).all(),
        "inconsistent elapsed times",
    )
    require(
        (
            (tx[1:] > rx[:-1])
            & (req_rx[1:] > reply_tx[:-1])
            & (due[1:] >= verified[:-1])
            & (before[1:] >= sent[:-1])
        ).all(),
        "overlapping requests",
    )
    for cpu, allowed, bit in ((wc, config["witness"], 1), (rc, config["responder"], 2)):
        require(
            ((cpu == allowed[0]) | ((cpu == allowed[1]) & ((arm & bit) != 0))).all(),
            "unexpected listener",
        )
    wb, rb = wc == config["witness"][1], rc == config["responder"][1]
    if config["inference"]:
        with (source / "cycles.csv").open() as stream:
            cycles = [row for row in csv.DictReader(stream) if row["window"] == "overlap"]
        require(
            int(cycles[0]["start"]) <= req_got[0] < send[-1] <= int(cycles[-1]["end"]),
            "inference did not bracket the trial",
        )

    # Public fields are constructed explicitly. Never copy a raw configuration,
    # CPU assignment, absolute counter, path, nonce, job identifier or label.
    out.mkdir()
    plan = {
        "rounds": len(order) // 4,
        "packets_per_block": per,
        "warmup": warm,
        "skipped_per_block": skip,
        "wait_rate_hz": int(config["hz"]),
        "busy_poll_us": int(config["busy"]),
        "inference": bool(config["inference"]),
    }
    with (out / "plan.json").open("x") as stream:
        json.dump(plan, stream, indent=2)
        stream.write("\n")
    metrics = {
        "rtt": rtt,
        "adjusted": rtt - call,
        "verified": application,
        "service_adjusted": service - call,
    }
    arms = [arm == i for i in range(4)]
    write_csv(out / "timings.csv", ("metric", "ns", *ARMS), histogram(metrics, arms))

    def median(values):
        index = (len(values) - 1) // 2
        return np.partition(values, index)[index]

    round_rows = []
    for number, name, block in blocks:
        round_rows.append(
            (
                number,
                name,
                per,
                *(median(v[block]) for v in metrics.values()),
                (rtt[block] > MS).sum(),
                (application[block] > MS).sum(),
                wb[block].sum(),
                rb[block].sum(),
            )
        )
    write_csv(
        out / "rounds.csv",
        (
            "round",
            "listeners",
            "requests",
            *(f"median_{key}_ns" for key in metrics),
            "rtt_over_ms",
            "verified_over_ms",
            "witness_backup",
            "responder_backup",
        ),
        sorted(round_rows),
    )
    rows = list(gaps("witness", wg, rx, wall, got, wb, arm, 1))
    rows.extend(gaps("responder", rg, req_rx, req_wall, req_got, rb, arm, 2))
    write_csv(
        out / "gaps.csv",
        ("side", "gap_ns", "one_reader_arrivals", "two_reader_arrivals", "backup_received"),
        sorted(rows),
    )

    slow = [
        (
            ARMS[arm[i]],
            rtt[i],
            application[i],
            sent[i] - before[i],
            req_wall[i] - req_rx[i],
            call[i],
            wall[i] - rx[i],
            verified[i] - got[i],
        )
        for i in np.flatnonzero((arm >= 0) & (application > MS))
    ]
    write_csv(
        out / "slow.csv",
        (
            "listeners",
            "rtt_ns",
            "verified_ns",
            "through_send_ns",
            "request_pickup_ns",
            "call_ns",
            "reply_pickup_ns",
            "after_pickup_ns",
        ),
        sorted(slow),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path, help="new directory")
    args = parser.parse_args()
    summarize(args.source, args.output)

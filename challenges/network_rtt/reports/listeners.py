"""Validate the concurrent listener trials, including the separate pilot."""

import json
from collections import Counter
from pathlib import Path

from .common import quantile, read_rows, require, table, us

HERE = Path(__file__).resolve().parents[1]
ARMS = ("1x1", "1x2", "2x1", "2x2")
METRICS = ("rtt", "adjusted", "verified", "service_adjusted")
MS = 1_000_000


def late(hist):
    return sum(count for ns, count in hist.items() if ns > MS)


def check_rows(path):
    plan = json.loads((path / "plan.json").read_text())
    hist = {(arm, metric): {} for arm in ARMS for metric in METRICS}
    for row in read_rows(path / "timings.csv"):
        ns = int(row["ns"])
        for arm in ARMS:
            count = int(row[arm])
            target = hist[arm, row["metric"]]
            require(ns >= 0 and count >= 0 and ns not in target, "invalid histogram")
            if count:
                target[ns] = count
    blocks = read_rows(path / "rounds.csv")
    slow = read_rows(path / "slow.csv")
    per = plan["packets_per_block"]
    rounds = plan["rounds"]
    require(len(blocks) == 4 * rounds, "wrong block count")
    for arm in ARMS:
        group = [r for r in blocks if r["listeners"] == arm]
        require(
            sorted(int(r["round"]) for r in group) == list(range(1, rounds + 1)),
            "missing or repeated block",
        )
        require(all(int(r["requests"]) == per for r in group), "wrong block size")
        for field, readers in (
            ("witness_backup", arm[0]),
            ("responder_backup", arm[-1]),
        ):
            total = sum(int(r[field]) for r in group)
            require(
                total == 0 if readers == "1" else 0 < total < per * rounds,
                f"unexpected listener counts in {arm} for {field}",
            )
        for metric in METRICS:
            dist = hist[arm, metric]
            require(sum(dist.values()) == per * rounds, "wrong sample count")
            require(
                all(int(r[f"median_{metric}_ns"]) in dist for r in group),
                "block median outside distribution",
            )
        for metric in ("rtt", "verified"):
            dist = hist[arm, metric]
            count = sum(int(r[metric + "_over_ms"]) for r in group)
            require(late(dist) == count, "millisecond count differs from blocks")
            tail = Counter(
                int(r[metric + "_ns"]) for r in slow if r["listeners"] == arm
            )
            require(
                all(dist.get(ns, 0) >= n for ns, n in tail.items()), "outlier missing"
            )
            require(late(tail) == count, "millisecond count differs from slow rows")
    require(
        all(r["listeners"] in ARMS and int(r["verified_ns"]) > MS for r in slow),
        "unexpected slow record",
    )
    gaps = read_rows(path / "gaps.csv")
    for row in gaps:
        require(
            row["side"] in ("witness", "responder")
            and int(row["gap_ns"]) > 500000
            and 0 <= int(row["backup_received"]) <= int(row["two_reader_arrivals"]),
            "invalid gap record",
        )
    return plan, hist, blocks, slow, gaps


def median_range(trial, arm, metric):
    _, hist, blocks, _, _ = trial
    medians = [int(x[f"median_{metric}_ns"]) for x in blocks if x["listeners"] == arm]
    pooled = quantile(hist[arm, metric], 50)
    return f"{us(pooled)} [{us(min(medians))}–{us(max(medians))}]"


def label(arm):
    return arm.replace("x", " / ")


def print_trial(trial):
    plan, hist, *_ = trial
    per = plan["packets_per_block"]
    rounds = plan["rounds"]
    rate = plan["wait_rate_hz"]
    schedule = (
        f"{1e6 / rate:g} µs mean wait" if rate >= 100 else f"about {rate} pings/s"
    )
    intro = f"{rounds} rounds × {per:,} pings per configuration ({rounds * per:,} total per configuration), {schedule}."
    data = []
    for arm in ARMS:
        rtt, adj, verified = (hist[arm, m] for m in METRICS[:3])
        data.append(
            [
                label(arm),
                median_range(trial, arm, "rtt"),
                us(quantile(rtt, 99)) if rounds * per >= 100 else "—",
                us(max(rtt)),
                us(max(adj)),
                us(max(verified)),
                late(rtt),
                late(verified),
            ]
        )
    return (
        intro
        + "\n\n"
        + table(
            [
                "Witness / responder",
                "Median RTT [range]",
                "p99 RTT",
                "Max RTT",
                "Max RTT minus call",
                "Max verified",
                "RTT >1 ms",
                "Verified >1 ms",
            ],
            data,
        )
    )


def report():
    baseline, contention, sparse, pilot = [
        check_rows(HERE / "results" / key)
        for key in ("baseline", "contention", "sparse", "pilot")
    ]
    parts = []
    for trial in (baseline, contention, sparse, pilot):
        require(trial[0]["inference"], "unexpected CPU-only run in GPU study")
        for key in ("warmup", "skipped_per_block", "busy_poll_us"):
            require(trial[0][key] == baseline[0][key], "inconsistent settings")
    plan = baseline[0]
    settings = json.loads((HERE / "results/protocol.json").read_text())
    parts.append(
        f"The {settings['model']} {settings['precision']} workload ran batches of "
        f"{settings['batch']} sequences, each with a {settings['prefix_tokens']}-token "
        f"prefill and {settings['decode_steps']} greedy decode steps. The probe returned "
        f"{settings['response_bytes']} bytes from a {settings['allocation_gib']} GiB allocation."
    )
    parts.append(
        f"Each run discarded {plan['warmup']} initial warmups and {plan['skipped_per_block']} more pings "
        f"per block. The socket busy-poll budget was {plan['busy_poll_us']} µs."
    )
    parts.extend(["### Ordinary placement", print_trial(baseline)])
    adj = []
    for arm in ARMS:
        rtt = baseline[1][arm, "adjusted"]
        service = baseline[1][arm, "service_adjusted"]
        adj.append(
            [
                label(arm),
                median_range(baseline, arm, "adjusted"),
                us(quantile(rtt, 99)),
                us(max(rtt)),
                us(max(service)),
            ]
        )
    parts.append(
        "Subtracting the complete GPU call separately from each observation gives the following times."
    )
    parts.append(
        table(
            [
                "Witness / responder",
                "Median adjusted RTT [range]",
                "p99 adjusted RTT",
                "Max adjusted RTT",
                "Max adjusted responder time",
            ],
            adj,
        )
    )
    for row in baseline[3]:
        if int(row["through_send_ns"]) > MS:
            parts.append(
                f"The slowest verification here included {us(int(row['through_send_ns']))} µs "
                f"from the start of encryption until the send call returned. Its RTT was "
                f"{us(int(row['rtt_ns']))} µs. The send interval overlaps RTT."
            )
    parts.extend(["### Deliberate CPU contention", print_trial(contention)])
    coverage = []
    for side in ("responder", "witness"):
        gaps = [r for r in contention[4] if r["side"] == side]
        backup = sum(int(r["backup_received"]) for r in gaps)
        inside = sum(int(r["two_reader_arrivals"]) for r in gaps)
        field = "request_pickup_ns" if side == "responder" else "reply_pickup_ns"
        slow = sum(int(r[field]) > MS for r in contention[3])
        coverage.append([side, len(gaps), inside, backup, slow])
    parts.append(
        "The middle columns count packets arriving inside long primary polling gaps with both readers enabled. "
        "The last column counts late pickups across all configurations."
    )
    parts.append(
        table(
            [
                "Endpoint",
                "Long gaps",
                "Packets inside",
                "Taken by backup",
                "Pickup >1 ms",
            ],
            coverage,
        )
    )
    require(
        all(
            int(row["two_reader_arrivals"]) + int(row["one_reader_arrivals"]) == 0
            for row in sparse[4]
        ),
        "revisit sparse overlap interpretation",
    )
    parts.extend(
        [
            "### Infrequent challenges",
            print_trial(sparse),
            (
                "The sparse sample is too small to characterize the tail. No measured packets arrived "
                "clearly inside a long primary gap."
            ),
            "### A stall after pickup in the contention pilot",
        ]
    )
    before = len(parts)
    for row in pilot[3]:
        if row["listeners"] == "2x2" and int(row["after_pickup_ns"]) > MS:
            parts.append(
                f"With both backups active in the pilot, one reply took {us(int(row['verified_ns']))} µs "
                f"to verify despite a {us(int(row['rtt_ns']))} µs RTT. The witness spent "
                f"{us(int(row['after_pickup_ns']))} µs after pickup."
            )
    require(len(parts) == before + 1, "recheck the pilot example")
    return "\n\n".join(parts)

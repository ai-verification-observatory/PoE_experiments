"""Rebuild duration rows from private little-endian trial records. Requires NumPy."""

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


def write(path, rows):
    if not rows:
        raise ValueError(f"No records for {path.name}")
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def records(path, width, n=None):
    raw = np.fromfile(path, "<i8")
    require(path.stat().st_size == raw.nbytes, "partial word")
    data = raw.reshape(-1, width)
    require(n is None or len(data) == n, "unexpected record count")
    return data


def endpoint(path, width, n):
    # Both listeners append a variable-size polling log after the fixed records.
    data = np.memmap(path, dtype="<i8", mode="r", shape=(n, width))
    events = []
    with path.open("rb") as stream:
        stream.seek(data.nbytes)
        for _ in range(2):
            size_bytes = stream.read(8)
            require(len(size_bytes) == 8, "truncated polling logs")
            size = int.from_bytes(size_bytes, "little")
            require(
                size <= 250000 and stream.tell() <= path.stat().st_size,
                "invalid gap count",
            )
            events.append(np.fromfile(stream, "<i8", size * 6).reshape(size, 6))
        require(not stream.read(1), "trailing records")
    return data.T, events


def stats(ns):
    a = np.sort(ns)
    n = len(a)
    require(n and a[0] > 0, "missing or nonpositive interval")
    return {
        "n": n,
        "median_ns": int(a[(n - 1) // 2]),
        "p99_ns": int(a[(99 * n - 1) // 100]) if n >= 100 else "",
        "max_ns": int(a[-1]),
        "above100": int(np.count_nonzero(a > 100000)),
        "above1000": int(np.count_nonzero(a > 1000000)),
    }


def histogram(ns):
    return [
        {"ns": int(value), "count": int(count)}
        for value, count in zip(*np.unique(ns, return_counts=True))
    ]


def blocks(ns, per):
    return [
        dict(block=i, **stats(values))
        for i, values in enumerate(ns.reshape(-1, per), 1)
    ]


def pairs(src, cfg):
    """Same-device TX/RX or SEND/RECV completions. Never substitute a host timestamp."""
    n, warm = cfg["n"], cfg["warm"]
    per, skip = cfg.get("per", n), cfg.get("skip", 0)
    require(
        per > 0 and n % per == 0 and warm > 0 and skip >= 0, "inconsistent schedule"
    )
    total = warm + n + (n // per) * skip
    tx, rx = records(src / "pairs.bin", 2, total).T
    require(
        tx[0] > 0 and (rx > tx).all() and (tx[1:] > rx[:-1]).all(),
        "invalid or nonserial pair",
    )
    ns = rx - tx
    used = np.zeros(total, dtype=bool)
    used[warm:].reshape(-1, per + skip)[:, skip:] = True
    kept = ns[used]
    return (
        dict(
            excluded=total - n,
            first_ns=int(ns[0]),
            excluded_max_ns=int(ns[~used].max()),
            min_gap_ns=int((tx[warm + 1 :] - rx[warm:-1]).min()) if n > 1 else "",
            **stats(kept),
        ),
        blocks(kept, per),
        histogram(kept),
    )


def dual(src, cfg):
    per, skip, warm = cfg["per"], cfg["skip"], cfg["warm"]
    loads = cfg.get("loads", "0" * len(cfg["order"]))
    total = warm + len(loads) * (skip + per)
    require(
        len(loads) == len(cfg["order"])
        and set(cfg["order"]) == {"3"}
        and len(loads) * per == cfg["n"]
        and skip > 0,
        "two-reader block plan",
    )
    w, _ = endpoint(src / "witness.bin", 10, total)
    r, events = endpoint(src / "server.bin", 8, total)
    rtt = w[4] - w[3]
    call = r[4] - r[3]
    service = r[6] - r[0]
    require(
        (w[3] > 0).all()
        and (w[3, 1:] > w[4, :-1]).all()
        and (r[0] > 0).all()
        and (service >= call).all()
        and (call > 0).all(),
        "endpoint timestamps",
    )
    logs = {}
    if "loads" in cfg:
        logs = {name: records(src / (name + ".bin"), 3) for name in ("h2d", "d2h")}
    rows = []
    arms = np.full(total, -1)
    for i, code in enumerate(map(int, loads)):
        a = warm + i * (per + skip) + skip
        b = a + per
        arms[a:b] = code
        lo, hi = r[5, a - 1], r[5, b - 1]
        require(hi > lo, "nonpositive block length")
        row = dict(block=i + 1, code=code, wall_ns=int(hi - lo), **stats(rtt[a:b]))
        for side, (direction, log) in enumerate(logs.items()):
            v = log[log[:, 0] == i]
            active = bool((min(code, 3)) & (1 << side))
            require(bool(len(v)) == active, "load plan and copy trace disagree")
            ticks = v[(lo < v[:, 1]) & (v[:, 1] <= hi)]
            require(
                not active
                or (len(ticks) and (v[:, 2] == (8 if code > 3 else 32) * 2**20).all()),
                "missing copies",
            )
            row[direction + "_bytes"] = int(ticks[:, 2].sum())
        rows.append(row)
    summary = []
    for code in sorted(set(map(int, loads))):
        keep = arms == code
        summary.append(
            dict(
                code=code,
                **stats(rtt[keep]),
                call_ns=stats(call[keep])["median_ns"],
                adjusted_ns=stats((rtt - call)[keep])["median_ns"],
                service_max_ns=int(service[keep].max()),
            )
        )
    return summary, rows, events


def single(src, cfg):
    n, warm = cfg["n"], cfg["warm"]
    w = records(src / "witness.bin", 8, n + warm)[warm:].T
    s = records(src / "server.bin", 6)[warm : warm + n].T
    require(
        len(s[0]) == n
        and (w[0] == 0).all()
        and (w[4] > 0).all()
        and (w[5] > w[4]).all(),
        "witness rows",
    )
    rtt = w[5] - w[4]
    call = s[3] - s[2]
    require((call > 0).all(), "GPU or CPU call")
    if cfg["mode"] == "settings":
        block = cfg["block"]
        require(block > 128 and len(cfg["order"]) * block == n, "invalid settings plan")
        arm = np.repeat(cfg["order"], block)
        keep = np.arange(n) % block >= 128
        rows = [
            dict(block=i, mask=mask, **stats(rtt[i * block + 128 : (i + 1) * block]))
            for i, mask in enumerate(cfg["order"])
        ]
        return [
            dict(mask=mask, **stats(rtt[keep & (arm == mask)]))
            for mask in sorted(set(arm))
        ], rows
    events = src / "server.bin.gpu_ms"
    ordinary = np.ones(n, dtype=bool)
    if cfg["mode"] == "one_round":
        values = np.fromfile(events, "<f4")[warm:]
        require(
            len(values) == n and ((values == -1) | (values > 0)).all(), "event records"
        )
        ordinary = values == -1
        if not cfg.get("prepared"):
            require(
                ((~ordinary).reshape(-1, 6).sum(axis=1) == 1).all(), "event sampling"
            )
    rows = [
        {
            "event": int(not ordinary[i]),
            "rtt_ns": int(rtt[i]),
            "call_ns": int(call[i]),
            "application_ns": int(w[7, i] - w[2, i]),
            "event_ns": round(float(values[i]) * 1000000) if not ordinary[i] else "",
        }
        for i in range(n)
    ]
    return [
        dict(**stats(rtt[ordinary]), call_ns=stats(call[ordinary])["median_ns"])
    ], rows


def scheduling(src, cfg):
    n, warm = cfg["n"], cfg["warm"]
    start, end, _ = records(src / "witness.bin", 3, n + warm)[warm:].T
    a, _, b = records(src / "gpu.bin", 3, n + warm)[warm:].T
    require((start[1:] > end[:-1]).all() and (b > a).all(), "RC trial order")
    rtt = end - start
    slow = np.flatnonzero(rtt > 100000)
    rows = []
    tapped = (src / "tap.bin").exists()
    if tapped:
        observations = records(src / "cpu.bin", 26, n + warm)[warm:]
        tap = records(src / "tap.bin", 1, n + warm)[warm:, 0]
    for i in slow:
        row = {
            "request": int(i + warm + 1),
            "rtt_ns": int(rtt[i]),
            "gpu_ns": int(b[i] - a[i]),
            "wait_ns": "",
            "visible_ns": "",
            "involuntary": "",
        }
        if tapped:
            o = observations[i]
            row.update(
                wait_ns=int(o[14] - o[4]),
                involuntary=int(o[15] - o[5]),
                visible_ns=int(tap[i] - start[i]) if tap[i] else "",
            )
        rows.append(row)
    return stats(rtt), rows


def overlaps(src, cfg, events, scan_file):
    """Match scan brackets to long poll gaps on either reader, including shifted controls."""
    n = cfg["warm"] + cfg["n"] + cfg["skip"] * len(cfg["order"])
    r = np.memmap(src / "server.bin", dtype="<i8", mode="r", shape=(n, 8))
    first, last = r[0, 2], r[-1, 5]
    gaps = []
    for trace in events:
        for a, b, *_ in trace:
            if a < first or b > last or b - a < 80000:
                continue
            if cfg.get("loopback"):
                k = int(np.searchsorted(r[:, 2], a)) - cfg["warm"]
                if (
                    k < 0
                    or k >= n - cfg["warm"]
                    or k % (cfg["per"] + cfg["skip"]) < cfg["skip"]
                ):
                    continue
            gaps.append((a, b))
    with scan_file.open() as stream:
        samples = list(csv.DictReader(stream))
    require(samples, "no NUMA counter available")
    output = []
    for prev, row in itertools.pairwise(samples):
        lo, hi = int(row["prior_before"]), int(row["after"])
        if lo < first or hi > last:
            continue
        require(
            int(row["seq"]) == int(prev["seq"]) + 1 and lo <= hi, "scan counter skipped"
        )
        point = {}
        for key, delta in [
            ("before_us", -100000000),
            ("during_us", 0),
            ("after_us", 100000000),
        ]:
            if not cfg.get("loopback") and (lo + delta < first or hi + delta > last):
                point[key] = ""
            else:
                point[key] = max(
                    (
                        (b - a) / 1000
                        for a, b in gaps
                        if a <= hi + delta and b >= lo + delta
                    ),
                    default=0,
                )
        output.append(point)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scans", type=Path, help="scan brackets recorded by observe.py"
    )
    parser.add_argument("trial", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    src = args.trial
    cfg = json.loads((src / "run.json").read_text())
    out = args.output
    out.mkdir()
    mode = cfg["mode"]
    if mode in ("nic", "nic-gpu", "send"):
        row, groups, hist = pairs(src, cfg)
        write(out / "histogram.csv", hist)
        summary = [row]
    elif mode in ("pcie", "scan"):
        summary, groups, events = dual(src, cfg)
        if args.scans:
            matched = overlaps(src, cfg, events, args.scans)
            if matched:
                write(out / "overlap.csv", matched)
            print("Scan changes in interval", len(matched))
    elif mode == "rc":
        row, groups = scheduling(src, cfg)
        summary = [row]
    elif mode in ("one_round", "settings", "cpu"):
        summary, groups = single(src, cfg)
    else:
        raise ValueError("unknown mode")
    write(out / "summary.csv", summary)
    if groups:
        write(out / "details.csv", groups)
    for row in summary:
        print(row)


if __name__ == "__main__":
    main()

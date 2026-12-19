"""Reproduce the NIC and diagnostic reports from portable rows with the Python standard library."""

import argparse
import itertools
import json
import re
import sys
from collections import Counter
from pathlib import Path

if not __package__:
    sys.path.insert(1, str(Path(__file__).resolve().parents[1]))

from reports.common import check_reports, quantile, read_rows, require, table, us

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "results"


def read(name):
    return read_rows(DATA / (name + ".csv"))


def check_histogram(row):
    name = row["job"]
    counts = {}
    for x in read(name):
        ns, n = int(x["ns"]), int(x["count"])
        require(ns > 0 and n > 0 and ns not in counts, name + " invalid duration/count")
        counts[ns] = n
    size = sum(counts.values())
    require(
        size == int(row["n"]) and max(counts) == int(row["max_ns"]),
        name + " histogram count or max",
    )
    for p, key in [(50, "median_ns"), (99, "p99_ns")]:
        expected = "" if p == 99 and size < 100 else str(quantile(counts, p))
        require(row[key] == expected, name + " " + key)
    for t in (100, 1000):
        require(
            sum(c for k, c in counts.items() if k > 1000 * t) == int(row[f"above{t}"]),
            name + " exceedances",
        )


def range_of_blocks(row, blocks):
    require(blocks, row["job"] + " missing blocks")
    for key in ["n", "above100", "above1000"]:
        require(
            int(row[key]) == sum(int(x[key]) for x in blocks), row["job"] + " " + key
        )
    require(max(int(x["max_ns"]) for x in blocks) == int(row["max_ns"]), "block maxima")
    medians = [int(x["median_ns"]) for x in blocks]
    require(min(medians) <= int(row["median_ns"]) <= max(medians), "block range")
    if len(blocks) == 1:
        return us(row["median_ns"])
    return f"{us(row['median_ns'])} [{us(min(medians))}–{us(max(medians))}]"


def paired(p, jobs):
    nic, send, starts = [], [], []
    for x in read("pairs"):
        key = x["job"]
        check_histogram(x)
        blocks = [b for b in read("pair_blocks") if b["job"] == key]
        med = range_of_blocks(x, blocks)
        j = jobs[key]
        require(
            int(x["excluded"]) == int(j["warm"]) + len(blocks) * int(j["skip"]),
            "warmup count",
        )
        row = [
            key,
            f"{int(x['n']):,}",
            len(blocks),
            med,
            us(x["p99_ns"]),
            us(x["max_ns"]),
            f"{int(x['above100']):,}",
        ]
        if key.startswith("nic-"):
            mode, schedule = j["plan"].split()
            path = {"nic": "Listeners", "nic-gpu": "GPU queue"}[mode]
            label = f"{path} · {schedule}"
            row[0] = f"[{label}](measurements/results/{key}.csv)"
            nic.append(row)
            starts.append(
                [
                    label,
                    x["excluded"],
                    us(x["first_ns"]),
                    us(x["excluded_max_ns"]),
                    us(max(int(x["max_ns"]), int(x["excluded_max_ns"]))),
                ]
            )
        else:
            send.append(row + [us(x["min_gap_ns"])])
    require(len(nic) == 4 and len(send) == 4, "expected NIC and SEND studies")
    header = "|Measured|Blocks|Median [range]|p99|Maximum|>100 µs"
    n = jobs["nic-dense"]
    l = p["loaded"]
    b = p["probe"]
    return {
        "nic": f"""The witness sent a {b["request_bytes"]}-byte request over {p["link_gbps"]} GbE and verified a {b["reply_bytes"]}-byte reply. Each challenge selected {b["bytes"]} bytes from a synthetic {b["allocation_gib"]} GiB GPU allocation. The {n["model"]} ran {l["model"]} {l["precision"]} inference with {l["batch"]} sequences, {l["prefill"]} prefill positions and {l["decode"]} decode steps. The power limit recorded for these NIC runs was {float(n["power_limit_w"]):g} W.

The dense schedule waited an average of {1000000 / int(n["hz"]):g} µs after a verified reply. Sparse runs targeted {jobs["nic-sparse"]["hz"]} challenges/s. Both excluded {n["warm"]} initial exchanges and {n["skip"]} transitions per block.

"""
        + table("Responder · schedule" + header, nic),
        "starts": table(
            "Responder · schedule|Excluded|First request|Max excluded|Max including startup",
            starts,
        ),
        "send": f"""The delayed-poll control slept for {p["send_delay_us"] / 1000:g} ms before collecting completions. All jobs used a CPU helper for the outgoing doorbell.

"""
        + table("Job" + header + "|Shortest gap to next send", send),
    }


def copies(p):
    labels = ["None", "To GPU", "From GPU", "Both continuous"] + [
        f"Both every {v} µs" for v in p["periods_us"].values()
    ]
    rows = []
    blocks = read("copy_blocks")
    pooled = read("copies")
    for x in pooled:
        b = [r for r in blocks if (r["job"], r["code"]) == (x["job"], x["code"])]
        med = range_of_blocks(x, b)
        elapsed = sum(int(r["wall_ns"]) for r in b)
        rates = [sum(int(r[d + "_bytes"]) for r in b) / elapsed for d in ("h2d", "d2h")]
        rows.append(
            [
                x["job"],
                labels[int(x["code"])],
                f"{int(x['n']):,}",
                len(b),
                *(f"{v:.2f}" for v in rates),
                med,
                us(x["p99_ns"]),
                us(x["max_ns"]),
                us(x["call_ns"]),
                us(x["adjusted_ns"]),
            ]
        )
    full = {x["code"]: x for x in pooled if x["job"] == "copy-full"}
    delta = [
        (int(full["3"][k]) - int(full["0"][k])) / 1000 for k in ("median_ns", "p99_ns")
    ]
    stages = []
    for x, m in zip(read("stages"), read("copy_maxima"), strict=True):
        require(us(full[m["arm"]]["max_ns"]) == x["rtt_us"], "wrong maximum")
        stages.append(
            [
                x["condition"],
                x["rtt_us"],
                x["pickup_us"],
                x["call_us"],
                x["after_call_to_send_us"],
                x["matched_gap_us"] or "—",
                m["series_max_rest_us"],
            ]
        )
    return {
        "copy": f"""The copy streams transferred {p["copy_mib"]} MiB slices. In the full run, continuous copies both ways added **{delta[0]:.2f} µs** at the median and **{delta[1]:.2f} µs** at p99. Transfer rates are decimal GB/s into and out of the GPU.

"""
        + table(
            "Job|Copies|Pings|Blocks|In|Out|Median [range]|p99|Max|Call median|Adjusted median",
            rows,
        ),
        "stages": table(
            "Copies|Max RTT|Pickup|Call|Call end to send|Periodic gap|Max outside series",
            stages,
        ),
    }


def scheduling():
    rows = []
    for x in read("rc"):
        slow = [v for v in read("rc_slow") if v["job"] == x["job"]]
        peak = max(slow, key=lambda v: int(v["rtt_ns"]))
        require(
            len(slow) == int(x["above100"]) and peak["rtt_ns"] == x["max_ns"],
            "RC slow rows",
        )
        rows.append(
            [
                x["job"],
                f"{int(x['n']):,}",
                us(x["median_ns"]),
                us(x["p99_ns"]),
                us(x["max_ns"]),
                peak["request"],
                us(peak["gpu_ns"]),
                us(peak["visible_ns"]),
                peak["external_wait_us"],
            ]
        )
    return table(
        "Job|Measured|Median|p99|Max|Request at max|GPU interval|Visible by|Witness wait",
        rows,
    )


def host(p):
    workers = read("workers")
    predicted = [x for x in workers if x["phase"] == "predicted"]
    controls = [x for x in workers if x["phase"] != "predicted"]
    periods = {
        int(y["center_delta_ms"]) - int(x["center_delta_ms"])
        for x, y in itertools.pairwise(predicted)
    }
    require(len(periods) == 1 and len(controls) == 2 * len(predicted), "worker survey")
    matched = [
        x for x in read("matched") if float(x["worker_us"]) >= p["worker_min_ms"] * 1000
    ]
    equal = sum(float(x["worker_us"]) == float(x["delay_us"]) for x in matched)
    live = read("worker_live")
    rows = []
    for k in ["same", "elsewhere", "unresolved"]:
        v = [x for x in live if x["placement"] == k]
        rows.append(
            [
                k,
                len(v),
                sum(float(x["max_adjusted_us"]) > 1000 for x in v),
                f"{max(float(x['max_adjusted_us']) for x in v):,.3f}",
            ]
        )
    a = read("historical")
    hits = lambda values: sum(int(v["hits"]) for v in values)
    return {
        "workers": f"""In the earlier UDP runs, {sum(int(x["rx_wait_majority_lower_bound"]) for x in a)} of {sum(int(x["n"]) for x in a)} first attempts over 1 ms spent most of the interval waiting for the responder to collect the request.

A separate survey found {hits(predicted)} worker bursts in {len(predicted)} predicted windows spaced {periods.pop() / 1000:g} s apart and {hits(controls)} in {len(controls)} adjacent controls. Each window was approximately {p["worker_window_ms"]} ms. The candidate range was {p["worker_min_ms"]}–{p["worker_max_ms"]:.2f} ms of worker CPU time. In {equal} of {len(matched)} affected CPU-only windows, the recorded scheduler wait equalled the worker runtime.

"""
        + table(
            "Worker placement in live tests|Windows|Adjusted RTT >1 ms|Largest adjusted RTT",
            rows,
        ),
        "affinity": table(
            "Sparse leg|Seconds|Pings|Worker here / windows|Gaps >1 ms in predicted windows|Max gap|Max adjusted service",
            [
                [
                    v["leg"],
                    f"{float(v['seconds']):.2f}",
                    v["requests"],
                    v["worker_here"] + " / " + v["windows"],
                    v["predicted_with_gap_over_1ms"],
                    v["max_gap_us"],
                    v["adjusted_max_us"],
                ]
                for v in read("affinity")
            ],
        )
        + "\n\n"
        + table(
            "CPU-only placement|Windows|Worker on prior CPU|Windows with gap >1 ms|Longest gap",
            [
                [
                    v[k]
                    for k in (
                        "mode",
                        "windows",
                        "same_cpu_before",
                        "windows_over_1ms",
                        "max_gap_us",
                    )
                ]
                for v in read("mask")
            ],
        ),
        "policy": table(
            "CPU-only job|Attempts|p99|Max RTT|Longest poll gap|Scan overlap|Minor faults|Wait",
            [
                [
                    v[k]
                    for k in (
                        "job",
                        "n",
                        "p99_us",
                        "max_rtt_us",
                        "max_gap_us",
                        "scan_change_overlap",
                        "minor",
                        "wait_us",
                    )
                ]
                for v in read("policy")
            ],
        ),
    }


def scans(p):
    rows = []
    for x in read("scan"):
        key = x["job"]
        v = [y for y in read("overlap") if y["job"] == key]
        b = [z for z in read("scan_blocks") if z["job"] == key]
        shifted = [
            float(y[k]) for y in v for k in ("before_us", "after_us") if y[k] != ""
        ]
        during = sum(float(y["during_us"]) > 0 for y in v)
        rows.append(
            [
                key,
                f"{int(x['n']):,}",
                len(b),
                range_of_blocks(x, b),
                us(x["p99_ns"]),
                us(x["max_ns"]),
                us(x["service_max_ns"]),
                f"{during} / {len(v)}",
                f"{sum(s > 0 for s in shifted)} / {len(shifted)}",
            ]
        )
    intro = f"""The observer compared scan brackets with polling gaps of at least {p["min_gap_us"]} µs, then shifted each bracket by ±{p["scan_control_shift_ms"]} ms for the controls. Counts include gaps between challenges."""
    return (
        intro
        + "\n\n"
        + table(
            "Job|Pings|Blocks|Median [range]|p99|Max RTT|Max service|Scans with gap|Shifted",
            rows,
        )
        + "\n\n"
        + table(
            "Long calls in loop-tap|Answer visible by|Minimum time left in call",
            [list(x.values()) for x in read("early")],
        )
    )


def settings(jobs):
    rows = []
    labels = {
        "0": "Baseline",
        "1": "Witness timing",
        "65": "Also nearby core",
        "2113": "Also blocking",
    }
    entries = read("settings")
    blocks = read("setting_blocks")
    for x in entries:
        k = x["job"]
        b = [a for a in blocks if a["job"] == k and a["mask"] == x["mask"]]
        med = range_of_blocks(x, b)
        if x["mask"] in labels:
            rows.append(
                [
                    k,
                    jobs[k]["hz"],
                    labels[x["mask"]],
                    x["n"],
                    len(b),
                    med,
                    us(x["p99_ns"]),
                    us(x["max_ns"]),
                ]
            )
    return table("Job|Target/s|Setting|Measured|Blocks|Median [range]|p99|Max", rows)


def chain(p, jobs):
    rate = jobs["chain-idle"]["hz"]
    rows = []
    samples = read("chain")
    work = read("chain_work")
    rates = []
    for job in ("chain-idle", "chain-qwen", "chain-prepared", "chain-full"):
        require(jobs[job]["hz"] == rate, "inconsistent lane-chain rates")
        data = [x for x in samples if x["job"] == job]
        for event in ("0", "1"):
            obs = [x for x in data if x["event"] == event]
            if not obs:
                continue

            def values(k, group=obs):
                return Counter(int(x[k + "_ns"]) for x in group)

            def median(k):
                return us(quantile(values(k), 50))

            rows.append(
                [
                    job,
                    "events" if int(event) else "ordinary",
                    len(obs),
                    median("rtt"),
                    us(quantile(values("rtt"), 99)) if len(obs) >= 100 else "—",
                    us(max(values("rtt"))),
                    median("call"),
                    median("application"),
                    median("event") if int(event) else "—",
                ]
            )
        cfg = p["loaded"]
        per = cfg["batch"] * (cfg["prefill"] + cfg["decode"])
        speed = {
            x["phase"]: per * int(x["cycles"]) * 1e9 / int(x["elapsed_ns"])
            for x in work
            if x["job"] == job
        }
        if speed:
            rates.append(
                [
                    job,
                    *(
                        f"{speed[k]:,.0f}"
                        for k in ("warm", "before", "overlap", "after")
                    ),
                ]
            )
    c = p["chain"]
    return (
        f"""The open-loop schedule targeted {rate} challenges/s. Mode {c["mode"]} used {c["lanes"]:,} lanes, each requesting {c["blocks_per_lane"]} blocks of {c["block_bytes"]} bytes. That is {c["lanes"] * c["blocks_per_lane"] * c["block_bytes"]:,} requested bytes per round in a synthetic {c["region_mib"]:,} MiB region. The earlier full trial used {c["reference_rounds"]} rounds and BLAKE3.

"""
        + table(
            "Job|Sample|Pings|Median|p99|Max|Call median|App median|CUDA median", rows
        )
        + "\n\n"
        + table("Model positions/s|Warmup|Before|Overlap|After", rates)
    )


def sections():
    protocol = json.loads((DATA / "protocol.json").read_text())
    jobs = {r["job"]: r for r in read("jobs")}
    used = {
        r["job"]
        for key in ["pairs", "copies", "rc", "scan", "settings", "chain", "policy"]
        for r in read(key)
    }
    require(used == set(jobs), "unmatched job metadata")
    for key, j in jobs.items():
        require(
            re.fullmatch("[0-9a-f]{64}", j["measured_script_sha256"]), key + " hash"
        )
    return {
        **paired(protocol, jobs),
        **copies(protocol),
        **host(protocol),
        "rc": scheduling(),
        "scan": scans(protocol),
        "settings": settings(jobs),
        "chain": chain(protocol, jobs),
        "integrity": table(
            "Test|Board|Exit|Observed",
            [
                [x[k] for k in ("test", "board", "status", "observation")]
                for x in read("integrity")
            ],
        ),
    }


def verify(parts):
    reports = ROOT.parent / "reports"
    check_reports(
        parts,
        [
            ROOT.parent / "README.md",
            reports / "pcie.md",
            reports / "stalls.md",
            reports / "chain.md",
            reports / "roce.md",
        ],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="verify embedded tables and source rows"
    )
    args = parser.parse_args()
    parts = sections()
    if args.check:
        verify(parts)
        print("Verified distributions, block totals and reports.")
    else:
        for name, value in parts.items():
            print("##", name, "\n\n" + value + "\n")


if __name__ == "__main__":
    main()

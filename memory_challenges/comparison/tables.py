# tables.py: the README's tables from the shipped rows (CPU only, seconds).
# Recomputes the summary points from the per-launch rows (results/9481_xva.csv, 9482_xam.csv) and the job summaries
# (results/9481_xva.json, 9482_xam.json: power windows, verification, GPU), checks them against the summary of record
# (results/cr_xcmp_points.csv and .json), and prints the tables of README.md.
#   python memory_challenges/comparison/tables.py
# Conventions (as in the summary of record):
#   - time = median over the 21 timed launches of the main kernel; for the two variants with a response hash (lane_chain
#     mode 15: A3_nomix, B3_nomix_S32) the median of main kernel + hash. The per-launch rows' time_hash_us of the other
#     variants is the empty interval between two CUDA events (~2.85 us) and is not counted.
#   - read-only reference: shape A = A2_chain (the read-only lane chain of the same shape); shape B = the fastest B2
#     variant (one chain of 128 dependent 1 MiB reads). Bulk reference: the bulk read of the same byte count.
import csv, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
JOBS = ("9481_xva", "9482_xam")
HASHED = ("A3_nomix", "B3_nomix_S32")
FIELDS = ["job", "shape", "variant", "bytes", "reps", "time_us", "main_us", "hash_us", "min_us", "max_us", "tbps", "readonly_ref",
          "x_readonly", "bulk_ref", "x_bulk", "x_chain_S32", "power_w", "clock_mhz", "clock_min_mhz", "frac_power_cap", "verified", "gpu"]
LABEL = {
    "A2_chain": "read-only lane chain (lane_chain mode 1, S 1200, B 8)",
    "A1_chase": "**verification-arena** `chase_honest`",
    "A3_nomix": "**ours**: lane_chain mode 15 (S 1200, B 8)",
    "bulk": "bulk streaming read",
    "B1_posm": "**Amodo** honest static chain (graph path, image on)",
    "B2_graph2_256x256": "read-only chain: graph of read + finish kernels per link, 256 x 256",
    "B2_graph2_128x512": "read-only chain: graph of read + finish kernels per link, 128 x 512",
    "B2_graph1_256x256": "read-only chain: graph of one fused kernel per link, 256 x 256",
    "B2_graph1_128x512": "read-only chain: graph of one fused kernel per link, 128 x 512",
    "B2_persist_264x256": "read-only chain: persistent kernel, grid sync per link, 264 x 256",
    "B2_persist_132x512": "read-only chain: persistent kernel, grid sync per link, 132 x 512 (**the floor**)",
    "B3_nomix_S32": "ours: lane_chain mode 15, S 32 (4,224 lanes x 32 steps)",
    "B3ref_chain_S32": "read-only lane chain, S 32 (lane_chain mode 1)",
    "bulk_128MiB": "bulk streaming read, 128 MiB",
    "bulk_138MB": "bulk streaming read, 138 MB",
}


def points():
    out = []
    for job in JOBS:
        rows = list(csv.DictReader(open(os.path.join(RES, f"{job}.csv"))))
        summ = json.load(open(os.path.join(RES, f"{job}.json")))
        jp = {p["variant"]: p for p in summ["points"]}
        pts = {}
        for v, p in jp.items():
            r = [x for x in rows if x["variant"] == v]
            assert len(r) == p["reps"] == summ["reps"]
            main = np.array([float(x["time_main_us"]) for x in r]); hsh = np.array([float(x["time_hash_us"]) for x in r])
            tot = np.array([float(x["time_total_us"]) for x in r]) if v in HASHED else main
            pw = p.get("power", {})
            pts[v] = dict(job=summ["job"], shape=p["shape"], variant=v, bytes=p["bytes"], reps=p["reps"], time_us=float(np.median(tot)),
                          main_us=float(np.median(main)), hash_us=float(np.median(hsh)) if v in HASHED else 0.0,
                          min_us=float(tot.min()), max_us=float(tot.max()), power_w=pw.get("power_w_energy"),
                          clock_mhz=pw.get("clock_mhz_median"), clock_min_mhz=pw.get("clock_mhz_min"),
                          frac_power_cap=pw.get("frac_sw_power_cap"), verified=p["verify"]["ok"], gpu=summ["gpu"]["uuid"])
        shape = next(iter(pts.values()))["shape"]
        ro = "A2_chain" if shape == "A" else min((v for v in pts if v.startswith("B2")), key=lambda v: pts[v]["time_us"])
        for v, q in pts.items():
            bulk = "bulk" if shape == "A" else ("bulk_138MB" if q["bytes"] == pts["bulk_138MB"]["bytes"] else "bulk_128MiB")
            q.update(tbps=q["bytes"] / q["time_us"] / 1e6, readonly_ref=ro, x_readonly=q["time_us"] / pts[ro]["time_us"],
                     bulk_ref=bulk, x_bulk=q["time_us"] / pts[bulk]["time_us"])
            if v.startswith("B3"): q["x_chain_S32"] = q["time_us"] / pts["B3ref_chain_S32"]["time_us"]
            out.append(q)
    return out, {job: json.load(open(os.path.join(RES, f"{job}.json"))) for job in JOBS}


def check_record(pts):
    # the summary of record: every field of the CSV (as written: ratios and TB/s to 4 decimals) and of the JSON
    bad = []
    rec = list(csv.DictReader(open(os.path.join(RES, "cr_xcmp_points.csv"))))
    assert [r["variant"] for r in rec] == [p["variant"] for p in pts], "variant order"
    for r, p in zip(rec, pts):
        for f in FIELDS:
            v = p.get(f, "")
            if isinstance(v, float) and f in ("tbps", "x_readonly", "x_bulk", "x_chain_S32"): v = round(v, 4)
            if str(v) != r[f]: bad.append(f"csv {p['variant']}.{f}: {v} != {r[f]}")
    recj = json.load(open(os.path.join(RES, "cr_xcmp_points.json")))
    for r, p in zip(recj, pts):
        for f, rv in r.items():
            v = p[f]
            same = abs(v - rv) <= 1e-9 * abs(rv) if isinstance(rv, float) and not isinstance(rv, bool) else v == rv
            if not same: bad.append(f"json {p['variant']}.{f}: {v} != {rv}")
    return bad


def fmt(x, nd=1):
    return f"{x:,.{nd}f}"


def ratio(x, nd):
    return f"{x:.{nd}f}" if x < 10 else f"{x:.1f}"


def main():
    pts, summ = points()
    bad = check_record(pts)
    print(f"summary of record (results/cr_xcmp_points.csv, .json): {'reproduced, every field' if not bad else 'MISMATCH'}")
    for b in bad: print("  ", b)
    P = {p["variant"]: p for p in pts}

    print("\n## Table 1: medians of 21 timed launches (time = main kernel, plus the response hash where there is one)\n")
    print("| shape | design | bytes | time µs (main / hash) | min–max µs | TB/s | × read-only | × bulk | W | MHz median / min |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for p in pts:
        t = fmt(p["time_us"]) + (f" ({fmt(p['main_us'])} / {fmt(p['hash_us'])})" if p["variant"] in HASHED else "")
        xr = ratio(p["x_readonly"], 3) if p["shape"] == "A" or not p["variant"].startswith(("B3", "bulk")) else "—"
        print(f"| {p['shape']} | {LABEL[p['variant']]} | {p['bytes']:,} | {t} | {fmt(p['min_us'])}–{fmt(p['max_us'])} | "
              f"{p['tbps']:.4g} | {xr} | {ratio(p['x_bulk'], 2)} | {p['power_w']:.1f} | {p['clock_mhz']} / {p['clock_min_mhz']} |")

    a1, a2, a3 = P["A1_chase"], P["A2_chain"], P["A3_nomix"]
    b1, fl, g2 = P["B1_posm"], P[P["B1_posm"]["readonly_ref"]], P["B2_graph2_256x256"]
    b3, b3r = P["B3_nomix_S32"], P["B3ref_chain_S32"]
    print("\n## Ratios to read-only\n")
    print(f"- shape A: verification-arena {a1['x_readonly']:.3f}x; ours {a3['x_readonly']:.3f}x with the hash, "
          f"{a3['main_us'] / a2['time_us']:.3f}x main kernel only (hash {fmt(a3['hash_us'])} µs); read-only chain "
          f"{a2['x_bulk']:.3f}x bulk")
    print(f"- shape B: Amodo {b1['x_readonly']:.1f}x the floor ({fl['variant']}), {b1['x_bulk']:.1f}x bulk; "
          f"the floor itself {fl['x_bulk']:.2f}x bulk; graph of read + finish kernels {g2['x_readonly']:.3f}x the floor")
    print(f"- ours at shape B (not one chain): {b3['x_chain_S32']:.3f}x its own read-only chain with the hash, "
          f"{b3['main_us'] / b3r['time_us']:.3f}x main kernel only (hash {fmt(b3['hash_us'])} µs)")
    n = summ["9482_xam"]["points"][0]["info"]["n"]
    print(f"- per link (shape B, {n} links): Amodo {b1['time_us'] / n:.1f} µs, floor {fl['time_us'] / n:.2f} µs, graph of "
          f"read + finish kernels {g2['time_us'] / n:.2f} µs, bulk read {P['bulk_128MiB']['time_us'] / n:.2f} µs per MiB")

    inf = summ["9482_xam"]["points"][0]["info"]
    ops = 2 * (inf["block"] // inf["k"]) * inf["k"] * inf["r"]          # int8 matmul per link: (block / k) x k times k x r
    tc = summ["9482_xam"]["b1_split"]["posm_link_partial_tc_kernel"]
    print(f"- Amodo's matmul per link: {inf['block'] // inf['k']} x {inf['k']} times {inf['k']} x {inf['r']} int8 = "
          f"{ops / 1e9:.2f} G op; at {tc['us_per_chain'] / tc['calls_per_chain']:.1f} µs per partial_tc launch = "
          f"{ops / (tc['us_per_chain'] / tc['calls_per_chain']) / 1e6:.1f} T op/s")

    sp = summ["9482_xam"]["b1_split"]
    tot = sum(v["us_per_chain"] for v in sp.values())
    print(f"\n## Table 2: Amodo per-kernel split (CUPTI, plain multi-kernel enqueue, mean of 3 chains; sum {fmt(tot, 0)} µs "
          f"vs {fmt(b1['time_us'], 0)} µs timed through the graph)\n")
    print("| kernel | calls per chain | µs per chain | µs per link | share |")
    print("|---|---|---|---|---|")
    for k, v in sorted(sp.items(), key=lambda kv: -kv[1]["us_per_chain"]):
        per = f"{v['us_per_chain'] / v['calls_per_chain']:.1f}" if v["calls_per_chain"] > 1 else ""
        print(f"| `{k.strip()}` | {v['calls_per_chain']:.0f} | {fmt(v['us_per_chain'])} | {per} | {100 * v['us_per_chain'] / tot:.1f}% |")
    print("\nverification:", ", ".join(f"{p['variant']} {'ok' if p['verified'] else 'FAIL'}" for p in pts))
    sys.exit(1 if bad or not all(p["verified"] for p in pts) else 0)


if __name__ == "__main__":
    main()

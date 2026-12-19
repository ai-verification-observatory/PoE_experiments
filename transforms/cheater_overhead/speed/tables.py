# Every table of README.md, from the shipped rows (CPU, a few seconds, standard library only).
#   python transforms/cheater_overhead/speed/tables.py [section ...]
# Sections: data, torch, honest, scores, memory, progress, breakdown, diagnostics, theory, checks (default: all).
# Rows: results/harness.jsonl (every scored run), results/hard_limits.json (the blind hard-limit model),
# results/data_manifests/ (the data sets), results/dev/ri_lowrank9_dev.jsonl (arm A's timing probes),
# results/diagnostics/*.log (arm B's diagnostic job logs). Kernel names in the rows are the private module names
# (ri_honest = honest_decode, ri_lowrankN = cheater_lowrank_vN with ri_lowrank = v1, ri_sparseN = cheater_sparse_vN
# with ri_sparse = v1; README.md has the table).
import glob, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
L, D, N = 36, 4096, 12288
CODES = L * D * N
HONEST_BYTES = CODES + L * 32 * 96 * 4
FS = [0.125, 0.25, 0.5, 1.0]
MS = [1, 8, 64]
FNAME = {0.0: "0", 0.125: "1/8", 0.25: "1/4", 0.5: "1/2", 1.0: "1"}
SETS = ["sparse_resid", "sparse_hadamard", "sparse_kron"]
PUBLIC = {"ri_honest": "honest_decode", "ri_lowrank": "cheater_lowrank_v1", "ri_sparse": "cheater_sparse_v1"}
for n in range(2, 12):
    PUBLIC[f"ri_lowrank{n}"] = f"cheater_lowrank_v{n}"
    PUBLIC[f"ri_sparse{n}"] = f"cheater_sparse_v{n}"
MIB = 2 ** 20


def rows():
    return [json.loads(x) for x in open(os.path.join(RES, "harness.jsonl"))]


R = rows()


def scored(kernel, set_name):
    """The scored cells of one module on one set: every row timed interleaved against ri_honest (excludes the
    preliminary run of an earlier ri_sparse revision, job 8970, timed against its own f = 0 path)."""
    sel = [r for r in R if r["kernel"] == kernel and r["set"] == set_name and r.get("ratio_vs") == "ri_honest"
           and r["timing"]]
    jobs = sorted({r["job"] for r in sel})
    assert len(jobs) <= 1, (kernel, set_name, jobs)
    return {(r["f"], r["M"]): r for r in sel}


def fmt_ratio(x):
    return "" if x is None else (f"{x:.2f}" if x < 10 else f"{x:.1f}")


def table(head, body):
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for b in body:
        print("| " + " | ".join(str(x) for x in b) + " |")
    print()


def sec_data():
    print("## Data sets (results/data_manifests/; prepare_sets.py, job 6874)\n")
    body = []
    for s in ["lowrank_kron"] + SETS:
        m = json.load(open(os.path.join(RES, "data_manifests", s + ".json")))
        st, ly = m["stats"], m["layers"]
        mv = [x["moved"] for x in ly]
        body.append([s, f"{st['compact_err_max']:.1e}", f"{100 * min(mv):.1f}–{100 * max(mv):.1f}% (mean {100 * st['moved_mean']:.1f}%)",
                     f"{100 * st['quant_rel_l2_mean']:.2f}%"])
    table(["Set", "Compact form vs exact declared values (max rel.)", "Codes moved by the GPTQ stand-in mask",
           "Quantisation error (rel. L2)"], body)


def sec_torch():
    print("## Torch references (jobs 6875, 6876; decode_harness.py base)\n")
    body = []
    for r in R:
        if r["kernel"] in ("torch_floor", "torch_scaled_mm") and r["timing"] and r["job"] in ("6875", "6876"):
            what = r.get("variant") or f"layout {r.get('layout')}, M padded to {r.get('pad_to')}"
            us = r["timing"]["median_us"]
            body.append([r["job"], r["kernel"], what, r["M"], f"{us:.1f}", f"{CODES / us / 1e6:.2f}",
                         r["power"].get("power_w_energy") or r["power"].get("power_w_median"),
                         r["power"].get("clock_mhz_median"), f"{r['checks'].get('out_max_rel'):.1e}" if r["checks"].get("out_max_rel") else ""])
    table(["Job", "Kernel", "Variant", "M", "Median µs", "TB/s (codes)", "Power W", "SM MHz", "Output error"], body)


def honest_rows():
    out = {}
    for r in R:
        if r["job"] == "8988" and r["timing"]:
            out[(r["kernel"], r["M"])] = r
    return out


def sec_honest():
    print("## Honest kernel and its read-only twin (job 8988, interleaved x3, 3 x 200 replays each)\n")
    h = honest_rows()
    body = []
    for M in MS:
        a, b = h[("ri_honest", M)], h[("ri_honest.ReadOnly", M)]
        ta, tb = a["timing"], b["timing"]
        body.append([M, f"{ta['median_us']:.1f}", f"{tb['median_us']:.1f}", f"{ta['median_us'] / tb['median_us']:.4f}",
                     f"{CODES / ta['median_us'] / 1e6:.2f}", f"{CODES / tb['median_us'] / 1e6:.2f}",
                     f"{ta['p99_us'] / ta['median_us']:.4f}", a["power"]["power_w_energy"], b["power"]["power_w_energy"],
                     a["power"]["clock_mhz_median"], a["power"]["frac_sw_power_cap"], f"{a['checks']['out_max_rel']:.1e}"])
    table(["M", "Honest µs", "Twin µs", "Honest / twin", "Honest TB/s", "Twin TB/s", "Honest p99 / median",
           "Honest W", "Twin W", "SM MHz", "Power-capped share", "Output error"], body)
    # the honest kernel as comparator in every scored job
    meds = {M: [] for M in MS}; spread = {M: [] for M in MS}
    for r in R:
        if r["kernel"] == "ri_honest" and r["timing"] and r.get("ratio_vs") == "ri_honest" and r["job"] != "8988":
            meds[r["M"]].append(r["timing"]["median_us"]); spread[r["M"]].append(r["timing"]["p99_us"] / r["timing"]["median_us"])
    print("Honest kernel as comparator in the scored cheater jobs: " + "; ".join(
        f"M = {M}: median {min(meds[M]):.1f}–{max(meds[M]):.1f} µs, p99 / median {min(spread[M]):.3f}–{max(spread[M]):.3f}"
        for M in MS) + "\n")


def score_table(kernel, set_name, note=""):
    c = scored(kernel, set_name)
    job = next(iter(c.values()))["job"]
    print(f"### {PUBLIC[kernel]} ({kernel}) on {set_name}, job {job}{note}\n")
    body = []
    for f in FS:
        line = [FNAME[f]]
        for M in MS:
            r = c.get((f, M))
            line.append(f"{fmt_ratio(r['ratio'])} ({r['timing']['median_us']:.0f})" if r else "")
        r1 = c.get((f, 1))
        held = r1["memory"]["held_bytes"]
        line += [f"{held / MIB:.0f}", f"{100 * (HONEST_BYTES - held) / CODES:.1f}%"]
        body.append(line)
    table(["f", "M = 1: cheater / honest (µs)", "M = 8", "M = 64", "Held MiB", "Saving (% of codes)"], body)
    return c


def sec_scores():
    print("## Best cheaters against the honest kernel (cheater median / honest median, same job, interleaved)\n")
    print(f"Honest kernel holds {HONEST_BYTES / MIB:.1f} MiB of codes and scales (plus {10.4:.1f} MiB of scratch).\n")
    score_table("ri_lowrank9", "lowrank_kron")
    for s in SETS:
        score_table("ri_sparse7", s)
    c5 = scored("ri_sparse5", "sparse_resid")[(1.0, 64)]
    print(f"resid f = 1, M = 64 in cheater_sparse_v5 (ri_sparse5, job {c5['job']}): {c5['ratio']:.2f} "
          f"({c5['timing']['median_us']:.0f} µs)\n")
    # against the read-only floor (the twin at M = 1 reads the same bytes as at every M)
    print("### Against the read-only floor (the M = 1 twin of the same job, which reads the same bytes)\n")
    body = []
    for kernel, s in [("ri_lowrank9", "lowrank_kron")] + [("ri_sparse7", x) for x in SETS]:
        c = scored(kernel, s)
        job = next(iter(c.values()))["job"]
        line = [f"{PUBLIC[kernel]} {s}"]
        for f in FS:
            tw = [r for r in R if r["job"] == job and r["kernel"] == "ri_honest.ReadOnly" and r["f"] == 0 and r["M"] == 1]
            fl = sorted(r["timing"]["median_us"] for r in tw)[len(tw) // 2]
            line.append(" / ".join(fmt_ratio(c[(f, M)]["timing"]["median_us"] / fl) for M in MS))
        body.append(line)
    table(["Module, set", "f = 1/8 (M = 1 / 8 / 64)", "f = 1/4", "f = 1/2", "f = 1"], body)
    # power
    body = []
    for kernel, s in [("ri_lowrank9", "lowrank_kron")] + [("ri_sparse7", x) for x in SETS]:
        c = scored(kernel, s)
        for M in MS:
            ps = [c[(f, M)]["power"]["power_w_energy"] for f in FS]
            cap = max(c[(f, M)]["power"]["frac_sw_power_cap"] for f in FS)
            ck = min(c[(f, M)]["power"]["clock_mhz_median"] for f in FS)
            body.append([f"{PUBLIC[kernel]} {s}", M, f"{min(ps):.0f}–{max(ps):.0f}", cap, ck])
    print("### Power of the cheaters (energy counter, 2 s windows of back-to-back replays, f = 1/8 .. 1)\n")
    table(["Module, set", "M", "Power W", "Max power-capped share", "Min median SM MHz"], body)


def corr_bits(r):
    a = dict(r["memory"]["allocations"])
    rows_ = int(round(r["f"] * D))
    if not rows_:
        return None
    keys = [k for k in a if k in ("compact.corr", "compact.exc", "compact.excoff", "corr_symbols", "corr_esc", "corr_esc_offsets")]
    return sum(a[k] for k in keys) * 8 / (L * rows_ * N)


def sec_memory():
    print("## Corrections per compacted code (from the allocations of the scored runs)\n")
    body = []
    for kernel, s in [("ri_lowrank9", "lowrank_kron")] + [("ri_sparse7", x) for x in SETS]:
        c = scored(kernel, s)
        body.append([f"{PUBLIC[kernel]} {s}"] + [f"{corr_bits(c[(f, 1)]):.3f}" for f in FS])
    table(["Module, set", "f = 1/8", "f = 1/4", "f = 1/2", "f = 1"], body)
    dev = [json.loads(x) for x in open(os.path.join(RES, "dev", "ri_lowrank9_dev.jsonl"))]
    ck = [x for x in dev if x["kind"] == "check_timing" and x["hash"].startswith("d0ec2efc")][0]
    st = [x["stats"] for x in ck["rows"] if x["f"] == 1.0][0]
    print(f"cheater_lowrank_v9 correction stream at f = 1 (job {ck['job']}, the scored source): "
          f"{st['bits_per_code']:.3f} bits per code = nibbles {st['bits_nibbles']:.3f} + exceptions {st['bits_exceptions']:.3f} "
          f"({100 * st['exception_frac']:.2f}% of codes, 32 bits each) + padding {st['bits_padding']:.4f} + offsets "
          f"{st['bits_excoff']:.4f}; codes that differ from the rebuild {100 * st['nonzero_frac']:.1f}%; empirical entropy "
          f"of the step {st['entropy_d_bits']:.2f} bits\n")


def sec_progress():
    print("## Progress over the scored versions (cheater / honest at M = 1; f = 1/8 and 1)\n")
    body = []
    for kernel in ["ri_lowrank", "ri_lowrank2", "ri_lowrank6", "ri_lowrank9"]:
        c = scored(kernel, "lowrank_kron")
        body.append([PUBLIC[kernel], "lowrank_kron", fmt_ratio(c[(0.125, 1)]["ratio"]), fmt_ratio(c[(1.0, 1)]["ratio"]),
                     fmt_ratio(c[(1.0, 64)]["ratio"])])
    for kernel in ["ri_sparse", "ri_sparse2", "ri_sparse5", "ri_sparse7"]:
        for s in SETS:
            c = scored(kernel, s)
            body.append([PUBLIC[kernel], s, fmt_ratio(c[(0.125, 1)]["ratio"]), fmt_ratio(c[(1.0, 1)]["ratio"]),
                         fmt_ratio(c[(1.0, 64)]["ratio"])])
    table(["Module", "Set", "f = 1/8, M = 1", "f = 1, M = 1", "f = 1, M = 64"], body)


def sec_breakdown():
    print("## Where arm A's time goes (cheater_lowrank_v9 bench, job 9063: compact kernel alone, f = 1, all 36 layers)\n")
    dev = [json.loads(x) for x in open(os.path.join(RES, "dev", "ri_lowrank9_dev.jsonl"))]
    body = []
    for M in (1, 8):
        p = {x["mode"]: sorted(x["medians"])[1] for x in dev if x["kind"] == "probe" and x["M"] == M}
        # modes: 0 full; 11 no corrections, no exceptions; 12 also no rebuild (exception staging kept); 13 also no
        # wgmma; 14 full minus the exception staging
        staging = p[0] - p[14]
        corrections = p[14] - p[11]
        pipeline = p[12] - staging            # loads incl. the correction stream, barriers, wgmma, scaling
        rebuild = p[11] - pipeline
        wgmma = p[12] - p[13]
        body.append([M, f"{p[0]:.1f}", f"{pipeline:.0f}", f"{wgmma:.0f}", f"{rebuild:.0f}", f"{corrections:.0f}", f"{staging:.0f}"])
    table(["M", "Full µs", "Pipeline (incl. wgmma)", "of which wgmma", "Rank-8 rebuild", "4-bit corrections",
           "Exception staging"], body)


def parse(name):
    return open(os.path.join(RES, "diagnostics", name)).read()


def sec_diagnostics():
    print("## Arm B diagnostics (job logs in results/diagnostics/)\n")
    print("### Overlap of compact and literal rows (cheater_sparse_v9 diago, sparse_resid, M = 1, eager, two rounds)\n")
    body = []
    for name in sorted(glob.glob(os.path.join(RES, "diagnostics", "ri_sparse9_ov.*.log"))):
        t = open(name).read()
        job = re.search(r"== job (\d+)", t).group(1)
        f = re.search(r"diago --f ([0-9.]+)", t).group(1)
        v = {k: [float(x) for x in re.findall(rf"{k}: ([0-9.]+) us", t)] for k in ("fused_step", "compact_only", "literal_only", "serial_step")}
        rng = lambda a: f"{min(a):.0f}–{max(a):.0f}"
        perfect = max(sum(v["compact_only"]) / 2, sum(v["literal_only"]) / 2)
        serial = sum(v["serial_step"]) / 2; fused = sum(v["fused_step"]) / 2
        body.append([job, f, rng(v["compact_only"]), rng(v["literal_only"]), rng(v["serial_step"]), rng(v["fused_step"]),
                     f"{perfect:.0f}", f"{100 * (serial - fused) / (serial - perfect):.0f}%"])
    table(["Job", "f", "Compact rows alone µs", "Literal rows alone", "Both in series", "Fused kernel",
           "Perfect overlap", "Overlap recovered"], body)
    print("### Early start of the literal warps (cheater_sparse_v9 diagf, auto_e0 = off, auto_e1 = on; eager, M = 1)\n")
    body = []
    for name in sorted(glob.glob(os.path.join(RES, "diagnostics", "ri_sparse9_ab.*.log"))):
        t = open(name).read()
        job = re.search(r"== job (\d+)", t).group(1)
        f = re.search(r"--f ([0-9.]+)", t).group(1)
        e0 = [float(x) for x in re.findall(r"auto_e0: step median ([0-9.]+)", t)]
        e1 = [float(x) for x in re.findall(r"auto_e1: step median ([0-9.]+)", t)]
        body.append([job, f, " / ".join(f"{x:.1f}" for x in e0), " / ".join(f"{x:.1f}" for x in e1)])
    table(["Job", "f", "Off (µs, two rounds)", "On"], body)
    print("### V path of the Hadamard / Kronecker sets (development build of cheater_sparse_v7, diagv, f = 1/8, M = 1, eager)\n")
    body = []
    for name in sorted(glob.glob(os.path.join(RES, "diagnostics", "ri_sparse7_diagv.*.log"))):
        t = open(name).read()
        job = re.search(r"== job (\d+)", t).group(1)
        s = re.search(r"--set (\S+)", t).group(1)
        np_ = re.search(r"(\d+) passes of (\d+) layers x (\d+) rows", t)
        g = [float(x) for x in re.findall(r"gather: ([0-9.]+) us per pass", t)]
        m = [float(x) for x in re.findall(r"gemms: ([0-9.]+) us per pass", t)]
        va = [float(x) for x in re.findall(r"values: ([0-9.]+) us per pass", t)]
        li = [float(x) for x in re.findall(r"literal: ([0-9.]+) us", t)]
        st = [float(x) for x in re.findall(r"step: ([0-9.]+) us", t)]
        npass = int(np_.group(1))
        tot = npass * (min(g) + min(m) + min(va)) + min(li)
        body.append([job, s, f"{npass} x {np_.group(2)} layers x {np_.group(3)} rows", f"{min(g):.0f}", f"{min(m):.0f}",
                     f"{min(va):.0f}", f"{min(li):.0f}", f"{tot:.0f}", f"{min(st):.0f}–{max(st):.0f}"])
    table(["Job", "Set", "Passes", "Gather µs / pass", "Two GEMMs / pass", "Values kernel / pass", "Literal rows",
           "Sum of the parts", "Step"], body)


def best_measured(arm, f, M):
    if arm == "A":
        return scored("ri_lowrank9", "lowrank_kron")[(f, M)]["ratio"]
    s = {"B-resid": "sparse_resid", "B-hadamard": "sparse_hadamard", "B-kron": "sparse_kron"}[arm]
    x = scored("ri_sparse7", s)[(f, M)]["ratio"]
    if (s, f, M) == ("sparse_resid", 1.0, 64):
        x = min(x, scored("ri_sparse5", s)[(f, M)]["ratio"])
    return x


def sec_theory():
    th = json.load(open(os.path.join(RES, "hard_limits.json")))
    print("## Pre-registered predictions (hard_limits.py, written before any kernel) and the outcome\n")
    h = th["honest"]
    print("Honest kernel at its bound: " + "; ".join(f"M = {M}: {h[str(M)]['T_us']:.1f} µs ({h[str(M)]['binding']}, "
                                                    f"{h[str(M)]['power_W']:.0f} W)" for M in MS)
          + f"; read-only floor {th['meta']['read_only_floor_us']:.1f} µs\n")
    body = []
    for c in th["cells"]:
        if c["f"] == 0:
            continue
        body.append([c["arm"], FNAME[c["f"]], c["M"], f"{c['pasted_model']:.2f}", f"{c['vs_honest']:.2f}", c["binding"],
                     fmt_ratio(best_measured(c["arm"], c["f"], c["M"]))])
    table(["Arm", "f", "M", "First model", "Hard-limit bound", "Binds", "Measured (best kernel)"], body)
    body = []
    for s in th["summary"]:
        body.append([s["arm"], s["M"], f"{s['pasted_f_no_slowdown']:.2f}", f"{s['f_no_slowdown_vs_honest']:.2f}",
                     f"{s['saved_pct_at_that_f']:.1f}%", f"{s['f1_vs_honest']:.2f}", s["f1_binding"]])
    table(["Arm", "M", "First model: no-slowdown f", "Hard limits: no-slowdown f", "Saved there", "Bound at f = 1",
           "Binds at f = 1"], body)


def sec_checks():
    print("## Checks over every scored run in results/harness.jsonl\n")
    cheat = [r for r in R if r["kernel"].startswith("ri_") and not r["kernel"].startswith("ri_honest") and r["timing"]]
    codes = [r for r in cheat if r["checks"].get("codes_checked")]
    jobs = sorted({r["job"] for r in cheat}, key=int)
    print(f"{len(cheat)} cheater cells in {len(jobs)} jobs ({jobs[0]}–{jobs[-1]}); "
          f"{sum(r['checks']['codes_checked'] for r in codes):,} emitted compact codes checked, "
          f"{sum(r['checks'].get('codes_bad', 0) for r in codes)} wrong; outputs within tolerance in "
          f"{sum(1 for r in cheat if r['checks'].get('out_ok'))} of {len(cheat)} cells, "
          f"max error {max(r['checks'].get('out_max_rel', 0) for r in cheat):.1e} (tolerance 2e-3)\n")
    mods = sorted({r["kernel"] for r in cheat}, key=lambda k: (k.rstrip("0123456789"), int(re.sub(r'\D', '', k) or 1)))
    print("Modules scored: " + ", ".join(f"{k} ({'shipped as ' + PUBLIC[k] if PUBLIC[k] in SHIPPED else 'not shipped'})" for k in mods) + "\n")


SHIPPED = {os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(HERE, "*.py"))}

SECTIONS = dict(data=sec_data, torch=sec_torch, honest=sec_honest, scores=sec_scores, memory=sec_memory,
                progress=sec_progress, breakdown=sec_breakdown, diagnostics=sec_diagnostics, theory=sec_theory,
                checks=sec_checks)

if __name__ == "__main__":
    for s in (sys.argv[1:] or list(SECTIONS)):
        SECTIONS[s]()

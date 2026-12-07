# serving_tables: the README's tables and derived numbers from the rows in results/ (CPU only, seconds; numpy only).
# New in the public release: it collects what the measured scripts printed (serve_analyze's tables, from the saved
# summary.json) and the numbers that were read off the rows by hand (pooled pause latencies, step-time shares, position
# in the step, the interruptible-DeepGEMM suite per shape). The other tables come from the measured scripts unchanged:
# serve_ab.py, pause_table.py, pause_phase.py, deepgemm_suite_table.py, deepgemm_vllm_compare.py (README.md, "How to
# rerun").
#   python memory_challenges/serving/serving_tables.py [section ...]     sections: analysis, serve, profile, suite, r3
import csv, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SERVE = os.path.join(HERE, "results", "serve")
PAUSE = os.path.join(HERE, "results", "pause")
sys.path.insert(0, HERE)


def pct(v, q):
    v = np.asarray(v, dtype=np.float64)
    return float(np.percentile(v, q)) if v.size else float("nan")


def line(label, v):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return f"| {label} | {len(v)} | {pct(v, 50):.1f} | {pct(v, 90):.1f} | {pct(v, 99):.1f} | {max(v) if v else float('nan'):.1f} |"


def breakdown(run):
    rows = []
    with open(os.path.join(SERVE, run, "breakdown.csv")) as f:
        for r in csv.DictReader(f):
            for k, v in list(r.items()):
                if v == "": r[k] = None
                else:
                    try: r[k] = float(v)
                    except ValueError: pass
            rows.append(r)
    return rows


def analysis():
    # serve_analyze's printed tables (analysis.txt) from the saved summary.json of each run
    import serve_analyze as A
    for run in ("9562_idle", "9563_serve", "9603_serve", "9648_serve"):
        out = json.load(open(os.path.join(SERVE, run, "summary.json")))
        A.table(out); A.table2(out)


def serve():
    s = json.load(open(os.path.join(SERVE, "9603_serve", "summary.json")))
    st = s["steps"]
    busy = {c: st[c]["dur_us"]["mean"] * st[c]["n"] for c in ("decode", "mixed", "prefill") if st[c]["n"]}
    gaps = st["gaps_us"]["mean"] * st["gaps_us"]["n"]
    tot = sum(busy.values()) + gaps
    print("\n### 9603: step timeline (summary.json 'steps'); time share = n x mean duration / (steps + gaps)")
    print("| class | n | duration median, us | share of time |")
    print("|---|---|---|---|")
    for c, t in busy.items():
        print(f"| {c} | {st[c]['n']} | {st[c]['dur_us']['median']:.0f} | {100 * t / tot:.2f}% |")
    print(f"| gaps between steps | {st['gaps_us']['n']} | {st['gaps_us']['median']:.1f} | {100 * gaps / tot:.2f}% |")
    f = s["finish"]
    print(f"requests: {f['requests']} issued, {f['ok']} completed, {f['stop']} by EOS, {f['length']} by length; "
          f"completion tokens median {f['completion_tokens']['median']:.0f}, prompt tokens median {f['prompt_tokens']['median']:.0f}")
    rows = [r for r in breakdown("9603_serve") if r["kind"] == "challenge" and r["ok"] == "True"]
    busy_rows = [r for r in rows if r["state"] == "busy"]
    print("\n### 9603: pause = host RX stamp -> first challenge CTA, busy phases pooled over B and verifier, us")
    print("| step class at arrival | n | median | p90 | p99 | max |")
    print("|---|---|---|---|---|---|")
    for c in ("decode", "mixed", "between"):
        print(line(c, [r["pause_arrival_to_first_cta"] for r in busy_rows if r["step_class"] == c]))
    print(f"(prefill-only arrivals: {sum(1 for r in busy_rows if r['step_class'] == 'prefill')})")
    print("\n### 9603: pause vs position of the arrival in its step (thirds), busy, pooled, us")
    print("| class, third | n | median | p90 | p99 | max |")
    print("|---|---|---|---|---|---|")
    for c in ("decode", "mixed"):
        for i, (lo, hi) in enumerate(((0, 1 / 3), (1 / 3, 2 / 3), (2 / 3, 1.0001))):
            sel = [r["pause_arrival_to_first_cta"] for r in busy_rows if r["step_class"] == c and r["pos_in_step_frac"] is not None
                   and lo <= r["pos_in_step_frac"] < hi]
            print(line(f"{c}, {('early', 'mid', 'late')[i]}", sel))
    print("\n### 9603: pause vs requests finishing in the step of arrival, busy, pooled, us")
    print("| class, finished in this step | n | median | p90 | p99 | max |")
    print("|---|---|---|---|---|---|")
    for c in ("decode", "mixed"):
        for fin in (1.0, 0.0):
            sel = [r["pause_arrival_to_first_cta"] for r in busy_rows if r["step_class"] == c and r["finished_this_step"] == fin]
            print(line(f"{c}, {'yes' if fin else 'no'}", sel))
    print("\n### 9603: share of busy challenges per step class")
    n = len(busy_rows)
    for c in ("decode", "mixed", "between"):
        k = sum(1 for r in busy_rows if r["step_class"] == c)
        print(f"- {c}: {k} of {n} ({100 * k / n:.1f}%)")
    print("\n### outliers: challenges with RTT > 7 ms (all runs) and their host receive -> launch")
    for run in ("9562_idle", "9603_serve", "9648_serve"):
        for r in breakdown(run):
            if r["kind"] == "challenge" and r.get("rtt_kernel") and r["rtt_kernel"] > 7000:
                print(f"- {run} {r['state']} {r['where']} B={r['B']:.0f}: RTT {r['rtt_kernel']:.0f} us, host receive -> launch "
                      f"{r['host_receive_to_launch']:.0f} us")


def profile():
    d = json.load(open(os.path.join(PAUSE, "9577_vllm_profile.json")))
    print("\n### 9577: vLLM kernel profile (random-token load): share of GPU time in single-wave kernels")
    print("| phase | kernels | busy fraction | single-wave time share | longest kernel, us |")
    print("|---|---|---|---|---|")
    for ph, x in d["phases"].items():
        s = x["summary"]
        print(f"| {ph} | {s['kernels']} | {s['busy_frac']:.3f} | {s['single_wave_time_share']:.3f} | {s['longest_kernel_us']:.0f} |")


def suite():
    full = json.load(open(os.path.join(PAUSE, "9676_dg_suite.json")))
    print("\n### 9676: interruptible DeepGEMM suite, last-SM pause latency per shape (median of per-test medians; worst p99)")
    print("| shape | instance-M tests | patched median | unpatched median | patched worst p99 | unpatched worst p99 | time ratio median |")
    print("|---|---|---|---|---|---|---|")
    allp, allu = [], []
    for shape in ("qkv", "o", "gate_up", "down"):
        P, U, P99, U99, TR = [], [], [], [], []
        for r in full["instances"]:
            if r["label"].split()[0] != shape: continue
            for t in r["tests"]:
                lat = t.get("latency") or {}
                if not lat: continue
                P.append(lat["patched"]["last_sm"]["median"]); U.append(lat["unpatched"]["last_sm"]["median"])
                P99.append(lat["patched"]["last_sm"]["p99"]); U99.append(lat["unpatched"]["last_sm"]["p99"])
                if t.get("time_ratio"): TR.append(t["time_ratio"])
        allp += P; allu += U
        print(f"| {shape} | {len(P)} | {np.median(P):.1f} | {np.median(U):.1f} | {max(P99):.0f} | {max(U99):.0f} | {np.median(TR):.3f} |")
    print(f"| all | {len(allp)} | {np.median(allp):.1f} | {np.median(allu):.1f} | | | |")
    resp = sum(t["responses"] for r in full["instances"] for t in r["tests"])
    bad = sum(t["responses_bad"] for r in full["instances"] for t in r["tests"])
    print(f"challenge responses {resp - bad} / {resp} correct; instances {len(full['instances'])}; "
          f"labels per shape: " + ", ".join(f"{s} {sum(1 for r in full['instances'] if r['label'].split()[0] == s)}"
                                            for s in ("qkv", "o", "gate_up", "down")))


def r3():
    # patch r3 (job 9666): triggers that hit the 50 ms wait bound (rows in the release asset)
    p = os.path.join(PAUSE, "9666_vllm_pause.csv")
    if not os.path.exists(p):
        print("\n### 9666: results/pause/9666_vllm_pause.csv is in the release asset `serving` (not unpacked)"); return
    import pause_phase
    rs = pause_phase.rows(p)
    for w in ("traced", "untraced"):
        sel = [r for r in rs if r.get("wave") == w]
        n50 = sum(1 for r in sel if (r.get("last_sm_us") or 0) > 40_000)
        mx = max((r.get("last_sm_us") or 0) for r in sel) if sel else float("nan")
        print(f"- 9666 {w} wave: {n50} of {len(sel)} triggers above 40 ms (max last SM {mx:.0f} us)")


SECTIONS = {"analysis": analysis, "serve": serve, "profile": profile, "suite": suite, "r3": r3}

if __name__ == "__main__":
    for name in (sys.argv[1:] or ["serve", "profile", "suite", "r3"]):
        SECTIONS[name]()

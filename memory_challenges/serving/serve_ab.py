# serve_ab (cr_serve_bench_ab in the private tree): A/B table of two analyzed serve runs (CPU only; reads
# results/serve/<run>/summary.json and breakdown.csv).
# Usage: python memory_challenges/serving/serve_ab.py 9603_serve 9648_serve     (output: results/serve/ab_9603_vs_9648.txt)
# A/B: 9603 (no carveout) vs 9648 (carveout 100 on all challenge kernels); reads summary.json + breakdown.csv
import json, sys, os, pandas as pd, numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "serve") + "/"
A, B = sys.argv[1], sys.argv[2]
sa, sb = json.load(open(R + A + "/summary.json")), json.load(open(R + B + "/summary.json"))
da = pd.read_csv(R + A + "/breakdown.csv", low_memory=False); db = pd.read_csv(R + B + "/breakdown.csv", low_memory=False)
def st(s):
    s = s.dropna(); return (s.median(), s.quantile(.9), s.quantile(.99), s.max()) if len(s) else (np.nan,) * 4
F = ["rtt_kernel", "pause_arrival_to_first_cta", "graph_begin_to_first_cta", "cta_start_spread", "challenge_kernel", "response_hash"]
print("| state | class | verifier | B | field | n A / B | A median / p90 / p99 / max | B median / p90 / p99 / max |")
print("|---|---|---|---|---|---|---|---|")
for state in ["vllm_loaded_idle", "busy"]:
    for cls in (["all"] if state != "busy" else ["all", "decode", "mixed"]):
        for where in ["loopback", "remote"]:
            for Bv in [16, 8]:
                def sel(d):
                    x = d[(d.state == state) & (d.kind == "challenge") & (d["where"] == where) & (pd.to_numeric(d.B, errors="coerce") == Bv)]
                    return x if cls == "all" else x[x.step_class == cls]
                xa, xb = sel(da), sel(db)
                for f in F:
                    if cls != "all" and f not in ("rtt_kernel", "pause_arrival_to_first_cta", "response_hash"): continue
                    a, b = st(xa[f]), st(xb[f])
                    print(f"| {state} | {cls} | {where} | {Bv} | {f} | {len(xa)} / {len(xb)} | " + " / ".join(f"{v:.1f}" for v in a) + " | " + " / ".join(f"{v:.1f}" for v in b) + " |")
print()
ta = {t["window"]: t for t in sa["throughput"]}; tb = {t["window"]: t for t in sb["throughput"]}
print("| window | A gen tok/s | B gen tok/s | A running | B running | A KV | B KV |"); print("|---|---|---|---|---|---|---|")
for w in ta:
    if w in tb: print(f"| {w} | {ta[w]['gen_tok_s']:.0f} | {tb[w]['gen_tok_s']:.0f} | {ta[w]['running_mean']:.1f} | {tb[w]['running_mean']:.1f} | {ta[w]['kv_usage_mean']:.3f} | {tb[w]['kv_usage_mean']:.3f} |")
print("finish A", {k: sa["finish"][k] for k in ("requests", "ok", "stop", "length")}, "B", {k: sb["finish"][k] for k in ("requests", "ok", "stop", "length")})
for s, n in ((sa, A), (sb, B)):
    stp = s["steps"]; print(n, "steps", stp["n"], {k: (stp[k]["n"] if isinstance(stp[k], dict) and "n" in stp[k] else stp[k]) for k in ("decode", "prefill", "mixed")})

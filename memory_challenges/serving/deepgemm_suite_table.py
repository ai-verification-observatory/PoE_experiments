# deepgemm_suite_table (cr_pause_bench_dgtable in the private tree): CPU only. Pass / fail table of the interruptible
# DeepGEMM suite (pause_bench.py dg): one row per instance and tested M; columns = the suite's checks 1-7. Reads the
# full-speed and the sanitizer JSON of one job.  python memory_challenges/serving/deepgemm_suite_table.py JOB
import json, sys, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); R = f"{HERE}/results/pause"
job = sys.argv[1]
full = json.load(open(f"{R}/{job}_dg_suite.json")); san = json.load(open(f"{R}/{job}_dg_suite_san.json"))
san_ok = {(r["label"], t["M"]): not t["fails"] for r in san["instances"] for t in r["tests"]}
san_lab = {r["label"]: all(not t["fails"] for t in r["tests"]) for r in san["instances"]}
def ok(b): return "pass" if b else "FAIL"
def chk(t, k):
    c = t.get(k); return c is not None and c["identical"] and c["tiles_once"] and not c["mailbox_timeouts"] and not c["wait_timeouts"]
hdr = ["instance (shape BM BN stages multicast)", "M range", "M", "tiles", "1 no pause: bit-identical x3, tiles once",
       "1 fp64 max rel err", "1 time patched/unpatched (us)", "2 pauses e/m/l/r/rep", "2 responses", "3 PDL mid-chain",
       "4 graph replay (no pause / pause)", "5 determinism", "6 last SM med / p99 patched (us)", "6 last SM med / p99 unpatched (us)",
       "6 challenge main med (us, patched GEMM)", "7 memcheck (min M)", "retarget (vLLM path)", "local B p/u", "fails"]
rows = []; agg = dict(tests=0, fails=0)
for r in full["instances"]:
    for t in r["tests"]:
        agg["tests"] += 1; agg["fails"] += bool(t["fails"])
        np_ok = all(chk(t, f"nopause_{i}") for i in range(3))
        modes = ["early", "mid", "late", "random", "repeated"]
        pm = "/".join("p" if chk(t, f"pause_{m}") and t[f"pause_{m}"]["wait_ok"] else "F" for m in modes)
        lat = t.get("latency", {}); lp = (lat.get("patched") or {}).get("last_sm") or {}; lu = (lat.get("unpatched") or {}).get("last_sm") or {}
        mp = (lat.get("patched") or {}).get("main") or {}
        det = np_ok and all(t.get(f"nopause_{i}", {}).get("identical") for i in range(3))
        rows.append([r["label"], f"{r['M_range'][0]}-{r['M_range'][1]}", t["M"], t["tiles"], ok(np_ok),
                     f"{t['fp64_max_rel_err']:.2e}" if "fp64_max_rel_err" in t else "-",
                     f"{t.get('t_patched_us', 0):.1f}/{t.get('t_unpatched_us', 0):.1f} = {t.get('time_ratio', 0):.3f}",
                     pm, f"{t['responses'] - t['responses_bad']}/{t['responses']}", ok(chk(t, "pdl_chain")),
                     f"{ok(chk(t, 'graph_replay_0'))}/{ok(chk(t, 'graph_replay_1'))}", ok(det),
                     f"{lp.get('median', float('nan')):.1f} / {lp.get('p99', float('nan')):.1f}",
                     f"{lu.get('median', float('nan')):.1f} / {lu.get('p99', float('nan')):.1f}",
                     f"{mp.get('median', float('nan')):.1f}",
                     ok(san_ok.get((r["label"], t["M"]), san_lab.get(r["label"], False))) if r["label"] in san_lab else "n/a",
                     ok(t.get("retarget_identical", False) and t.get("retarget_blob_diff_bytes") == 0),
                     f"{t.get('local_bytes_patched')}/{t.get('local_bytes_unpatched')}", "; ".join(t["fails"]) or "-"])
print("| " + " | ".join(hdr) + " |"); print("|" + "---|" * len(hdr))
for x in rows: print("| " + " | ".join(str(v) for v in x) + " |")
tr = [t.get("time_ratio") for r in full["instances"] for t in r["tests"] if t.get("time_ratio")]
lp = [t["latency"]["patched"]["last_sm"]["median"] for r in full["instances"] for t in r["tests"] if t.get("latency")]
lu = [t["latency"]["unpatched"]["last_sm"]["median"] for r in full["instances"] for t in r["tests"] if t.get("latency")]
print(f"\n{agg['tests']} instance-M tests over {len(full['instances'])} instances, {agg['fails']} failing; sanitizer pass: "
      f"{len(san['instances'])} instances, {sum(len(r['tests']) for r in san['instances'])} tests, {len(san['fails'])} failures. "
      f"time ratio median {np.median(tr):.3f} (range {min(tr):.3f}-{max(tr):.3f}); last-SM median of medians patched "
      f"{np.median(lp):.1f} us vs unpatched {np.median(lu):.1f} us")

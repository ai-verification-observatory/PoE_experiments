# pause_phase (cr_pause_bench_phase in the private tree): CPU-only. Pause latency conditioned on where the trigger
# landed (serving phase at arrival). Paths are relative to memory_challenges/serving/:
#   synthetic: python memory_challenges/serving/pause_phase.py results/pause/<job>_bench_B8.csv [...]
#       per mechanism x workload: latency by position in the step (quartiles of frac_step) and, for op-marked kinds
#       (fp8_prefill, attn_prefill, pgemm), by the running op's remaining time; slope / correlation of last-SM latency
#       on the op's remaining time (a drain bound by the running kernel gives last SM ~ op_remaining)
#   vLLM: python memory_challenges/serving/pause_phase.py results/pause/<job>_vllm_pause.csv
#       per mechanism: by phase (between / decode_only / prefill_only / mixed), by kernel class at arrival, and last SM
#       vs the remaining time of the longest-running kernel at arrival (traced wave)
import csv, sys, math, os
import numpy as np

def rows(p):
    # pause_bench.write_csv does not quote: kernel names (template arguments) carry commas; re-join them into the one
    # name field of the row ('kernel' if a kernel was running, else 'next_kernel')
    lines = open(p).read().splitlines(); h = lines[0].split(","); recs = []
    for ln in lines[1:]:
        parts = ln.split(","); extra = len(parts) - len(h)
        if extra > 0:
            j = h.index("next_kernel") if parts[h.index("kernels_running")] == "0" else h.index("kernel")
            parts = parts[:j] + [",".join(parts[j:j + extra + 1])] + parts[j + extra + 1:]
        recs.append(dict(zip(h, parts)))
    out = []
    for r in recs:
        if r.get("phase") == "between" and r.get("gap_to_next_us") in ("", "None", None):
            r["phase"] = "after_wave"            # after the wave's last step (GPU idle; e.g. profiler teardown)
        if r.get("phase") == "between" and r.get("gap_since_prev_us") in ("", "None", None):
            r["phase"] = "before_wave"
        d = {}
        for k, v in r.items():
            if v in ("", "None"): d[k] = None; continue
            try: d[k] = float(v)
            except ValueError: d[k] = {"True": True, "False": False}.get(v, v)
        out.append(d)
    return out

def q(a, p): return float(np.percentile(a, p)) if len(a) else float("nan")
def f(v): return "-" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.1f}"

def line(label, rr):
    ls = [r["last_sm_us"] for r in rr if r.get("last_sm_us") is not None]
    fs = [r["first_sm_us"] for r in rr if r.get("first_sm_us") is not None]
    rt = [r["trig_to_done_us"] for r in rr if r.get("trig_to_done_us") is not None]
    return (f"| {label} | {len(rr)} | {f(q(fs, 50))} | {f(q(ls, 50))} | {f(q(ls, 99))} | {f(max(ls) if ls else None)} | "
            f"{f(q(rt, 50))} | {f(q(rt, 99))} |")

HDR = "| cell | n | first SM med | last SM med | last SM p99 | last SM max | trigger -> response med | p99 |\n|---|---|---|---|---|---|---|---|"

def fit(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    if x.size < 5 or np.std(x) == 0: return None
    b, a = np.polyfit(x, y, 1); r = np.corrcoef(x, y)[0, 1]
    return f"last SM = {a:.1f} us + {b:.2f} x remaining (r = {r:.2f}, n = {x.size})"

def synthetic(rs, name):
    print(f"\n### {name}\n{HDR}")
    fits = []
    for key in sorted({(r.get("mech"), r.get("wl")) for r in rs if r.get("wl") not in (None, "idle")}, key=str):
        rr = [r for r in rs if (r.get("mech"), r.get("wl")) == key]
        ins = [r for r in rr if r.get("in_step")]
        print(line(f"{key[0]} {key[1]} all", rr))
        out = [r for r in rr if r.get("in_step") is False]
        if out: print(line(f"{key[0]} {key[1]} between steps", out))
        for lo, hi in ((0, .25), (.25, .5), (.5, .75), (.75, 1.0001)):
            sel = [r for r in ins if r.get("frac_step") is not None and lo <= r["frac_step"] < hi]
            if sel: print(line(f"{key[0]} {key[1]} step {lo:.2f}-{min(hi, 1):.2f}", sel))
        op = [r for r in ins if r.get("op_remaining_us") is not None]
        if op:
            for lo, hi in ((0, .25), (.25, .5), (.5, .75), (.75, 1.0001)):
                sel = [r for r in op if lo <= r["frac_op"] < hi]
                if sel: print(line(f"{key[0]} {key[1]} op time-into {lo:.2f}-{min(hi, 1):.2f}", sel))
            ft = fit([r["op_remaining_us"] for r in op], [r["last_sm_us"] for r in op])
            if ft: fits.append(f"{key[0]} {key[1]}: {ft}; op duration median {q([r['op_us'] for r in op], 50):.0f} us")
    for x in fits: print(f"- {x}")

def vllm(rs, name):
    print(f"\n### {name}\n{HDR}")
    for m in sorted({r["mech"] for r in rs}):
        rr = [r for r in rs if r["mech"] == m]
        print(line(f"{m} all", rr))
        for ph in ("between", "decode_only", "prefill_only", "mixed", "empty", "before_wave", "after_wave"):
            sel = [r for r in rr if r.get("phase") == ph]
            if sel: print(line(f"{m} {ph}", sel))
        for kc in sorted({r.get("kernel_cls") for r in rr if r.get("kernel_cls")}):
            sel = [r for r in rr if r.get("kernel_cls") == kc]
            print(line(f"{m} kernel {kc}", sel))
    for m in sorted({r["mech"] for r in rs}):
        kr = [r for r in rs if r["mech"] == m and r.get("kernel_remaining_us") is not None]
        ft = fit([r["kernel_remaining_us"] for r in kr], [r["last_sm_us"] for r in kr])
        if ft: print(f"- {m}: {ft} (remaining time of the longest-running vLLM kernel at arrival)")

if __name__ == "__main__":
    for p in sys.argv[1:]:
        if not os.path.exists(p): p = os.path.join(os.path.dirname(os.path.abspath(__file__)), p)
        rs = rows(p)
        (vllm if "_vllm_" in p else synthetic)(rs, p.split("/")[-1])

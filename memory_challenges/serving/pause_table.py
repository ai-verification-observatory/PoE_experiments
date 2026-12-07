# pause_table (cr_pause_bench_table in the private tree): CPU-only summary of pause_bench result JSONs as a markdown
# table (mechanism x workload). Paths are relative to memory_challenges/serving/:
#   python memory_challenges/serving/pause_table.py results/pause/<job>_bench_B8.json[:label] [coop / twoproc / green / vllm JSONs ...]
import json, sys, os
def g(c, k, q="median"):
    v = c.get(k) or {}
    return v.get(q) if isinstance(v, dict) else None
def f(v, d=0):
    return "-" if v is None else f"{v:.{d}f}"
rows = []
for p in sys.argv[1:]:
    p, _, extra = p.partition(":")                # optional label suffix, e.g. results/pause/9999_bench_B8.json:carveout 100
    if not os.path.exists(p): p = os.path.join(os.path.dirname(os.path.abspath(__file__)), p)
    d = json.load(open(p)); cmd = d.get("cmd"); job = d.get("job")
    for c in d["cells"]:
        if c.get("wl") in ("unavailable",): continue
        if cmd == "coop" and c.get("wl") == "idle": continue          # idle reference of the coop job (bench has it)
        mech = c.get("mech", "?") + (f" ({c['variant']})" if c.get("variant") else "")
        if cmd == "twoproc": mech = "2proc " + mech
        if c.get("sms_challenge"): mech += f" ({c['sms_challenge']} / {c.get('sms_inference')} SMs)"
        if d.get("carveout") is not None: mech += f" [carveout {d['carveout']}]"
        elif extra: mech += f" [{extra}]"
        lat = f"{f(g(c,'first_sm_us'),1)} / {f(g(c,'med_sm_us'),1)} / {f(g(c,'last_sm_us'),1)}"
        tail = f"{f(g(c,'last_sm_us','p99'),0)} / {f(g(c,'last_sm_us','max'),0)}"
        tot = g(c, "total_us"); main = g(c, "main_us"); t2d = g(c, "trig_to_done_us")
        cost = c.get("armed_step_cost", c.get("coop_step_cost", c.get("inference_cost")))
        if cmd == "twoproc" and c.get("step_us_base") and c.get("step_us_armed"):
            cost = c["step_us_armed"] / c["step_us_base"] - 1
        cost = f"{cost:+.1%}" if isinstance(cost, float) else (cost or "-")
        ex = g(c, "inference_extra_us"); ex99 = g(c, "inference_extra_us", "p99")
        rows.append(f"| {mech} | {c.get('wl')} | {lat} | {tail} | {f(main)} / {f(tot)} | {f(t2d)} | {f(ex)} / {f(ex99)} | {cost} | {c.get('n')} | {job} |")
print("| mechanism | workload | pause latency first / median / last SM (us, medians) | last SM p99 / max (us) | challenge main / total (us) | trigger -> response (us) | inference extra per challenge (us, median / p99) | standing cost | n | job |")
print("|---|---|---|---|---|---|---|---|---|---|")
print("\n".join(rows))

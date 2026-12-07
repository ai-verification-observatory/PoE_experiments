# deepgemm_vllm_compare (cr_pause_bench_dgcmp in the private tree): CPU only. Interruptible DeepGEMM in vLLM (pause_vllm.py
# pause --dgpatch 1) vs job 9647 (unpatched), armwait rows:
# pause latency by serving phase and by kernel class at arrival, challenge main time vs vLLM idle, throughput and
# output identity (child leg = unpatched in the same job).  python memory_challenges/serving/deepgemm_vllm_compare.py NEWJOB [BASEJOB]
import json, sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); R = f"{HERE}/results/pause"
new = json.load(open(f"{R}/{sys.argv[1]}_vllm_pause.json")); base = json.load(open(f"{R}/{sys.argv[2] if len(sys.argv) > 2 else '9647'}_vllm_pause.json"))
def f(d, k): x = d.get(k) or {}; return f"{x.get('median', float('nan')):.1f} / {x.get('p99', float('nan')):.1f}"
print(f"| by | value | n base / new | last SM med / p99 base (us) | new | main med / p99 base | new | trig->done med / p99 base | new |")
print("|---|---|---|---|---|---|---|---|---|")
for by in ("phase", "kernel_cls"):
    vals = sorted({c["value"] for c in base["cond"] + new["cond"] if c["by"] == by and c["mech"] == "armwait"})
    for v in vals:
        b = next((c for c in base["cond"] if c["by"] == by and c["mech"] == "armwait" and c["value"] == v), {})
        n = next((c for c in new["cond"] if c["by"] == by and c["mech"] == "armwait" and c["value"] == v), {})
        print(f"| {by} | {v} | {b.get('n', 0)} / {n.get('n', 0)} | {f(b, 'last_sm_us')} | {f(n, 'last_sm_us')} | {f(b, 'main_us')} | "
              f"{f(n, 'main_us')} | {f(b, 'trig_to_done_us')} | {f(n, 'trig_to_done_us')} |")
for wl in ("vllm_idle", "vllm_busy"):
    b = next(c for c in base["cells"] if c["mech"] == "armwait" and c["wl"] == wl); n = next(c for c in new["cells"] if c["mech"] == "armwait" and c["wl"] == wl)
    print(f"{wl}: base last SM {f(b, 'last_sm_us')} main {f(b, 'main_us')} | new last SM {f(n, 'last_sm_us')} main {f(n, 'main_us')}")
bi = next(c for c in base["cells"] if c["mech"] == "armwait" and c["wl"] == "vllm_idle")["main_us"]["median"]
ni = next(c for c in new["cells"] if c["mech"] == "armwait" and c["wl"] == "vllm_idle")["main_us"]["median"]
bb = next(c for c in base["cells"] if c["mech"] == "armwait" and c["wl"] == "vllm_busy")["main_us"]["median"]
nb = next(c for c in new["cells"] if c["mech"] == "armwait" and c["wl"] == "vllm_busy")["main_us"]["median"]
print(f"main time busy / idle: base {bb / bi:.4f}, new {nb / ni:.4f}")
print("dg_reference:", json.dumps({k: v for k, v in new.get("dg_reference", {}).items() if k != "dg_phases"}))
print("waves:", {w: dict(wall_s=round(x["wall_s"], 2), triggers=x["triggers"], slowdown=x["finish"].get("slowdown_vs_reference"),
                         identical=x["finish"].get("outputs_identical_to_reference")) for w, x in new["waves"].items()})
print("base waves:", {w: dict(wall_s=round(x["wall_s"], 2), triggers=x["triggers"], slowdown=x["finish"].get("slowdown_vs_reference")) for w, x in base["waves"].items()})
print("dg:", json.dumps(new.get("dg", {}).get("final")), "unpatchable:", new.get("dg", {}).get("unpatchable", [])[:3])

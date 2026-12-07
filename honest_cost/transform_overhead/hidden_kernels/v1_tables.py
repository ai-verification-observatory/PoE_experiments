# v1_tables.py (CPU, seconds): the protocol-v1 tables (per MLP, decode step) from results/bfp8v1_compare.jsonl and
# results/e2ev1_decode.jsonl.  python -m hidden_kernels.v1_tables [TAG ...]   (default: every tag starting with "v1_")
# M5 differences are paired by round (arms interleaved in one session): median over rounds of (us_a - us_b) and the
# range [min, max] of the per-round differences.
import json, os, sys, statistics as S

HERE = os.path.dirname(os.path.abspath(__file__))

def rows(path):
    return [json.loads(l) for l in open(path)] if os.path.exists(path) else []

PAIRS = [   # (label, arm a, arm b): a - b
    ("b32 v1 - v0", "bfp8v1_blockhaar_a:b32", "bfp8_blockhaar_a:b32"),
    ("b256 v1 - v0", "bfp8v1_blockhaar_b:b256", "bfp8_blockhaar_b:b256"),
    ("b256 v1 - v0 (v0 forced SCB CS 2)", "bfp8v1_blockhaar_b:b256", "bfp8_blockhaar_b:b256@path=scb@scbcs=2"),
    ("Had v1 - v0 (both signed)", "bfp8v1_hadamard_b:v1", "bfp8v1_hadamard_b:v0"),
    ("Had signed v0 - unsigned", "bfp8v1_hadamard_b:v0", "bfp8_hadamard_b:tc"),
    ("Had signed v1 - unsigned", "bfp8v1_hadamard_b:v1", "bfp8_hadamard_b:tc"),
    ("fused b256 v1 - v0", "bfp8v1_fused:b256", "bfp8_fused:b256"),
]

def m5(tags):
    R = [r for r in rows(f"{HERE}/results/bfp8v1_compare.jsonl") if r.get("phase") == "time" and r.get("tag") in tags]
    by = {}
    for r in R: by[(r["setting"], r["model"], r["M"], f"{r['module']}:{r['variant']}")] = r
    keys = sorted({(s, m, M) for s, m, M, _ in by}, key=lambda k: (k[0], k[1], k[2]))
    print("M5 per-MLP times (median of rounds, us; spread = (max - min) / median; extra = over the fair baseline / identity)")
    for s, m, M in keys:
        arms = sorted(a for (s2, m2, M2, a) in by if (s2, m2, M2) == (s, m, M))
        for a in arms:
            r = by[(s, m, M, a)]
            print(f"  {s:8s} {m:3s} M={M:3d} {a:44s} {r['protocol']:8s} signs={int(r['signs'])} {r['us']:8.3f} us "
                  f"(spread {100 * r['spread']:4.1f}%) extra {r['extra_us']:+7.3f} vs {r['fair_base_variant']} {r['fair_base_us']:.3f}"
                  f"{'' if r['ok'] else '  INVALID'}  job {r['job']}")
        for lab, a, b in PAIRS:
            ra, rb = by.get((s, m, M, a)), by.get((s, m, M, b))
            if not (ra and rb): continue
            d = [x - y for x, y in zip(ra["rounds_us"], rb["rounds_us"])]
            print(f"  {s:8s} {m:3s} M={M:3d}   {lab:40s} {S.median(d):+7.3f} us  [{min(d):+.3f}, {max(d):+.3f}] "
                  f"({100 * S.median(d) / rb['us']:+.1f}% of {b.split(':')[0]})")

def m6():
    R = [r for r in rows(f"{HERE}/results/e2ev1_decode.jsonl") if r.get("phase") == "summary"]
    print("M6 decode step (Qwen3-32B, 32k context; mean of rounds, ms; overhead vs base)")
    for r in R:
        print(f"  job {r['job']} {r['setting']:5s} B={r['B']} {r['variant']:7s} {r.get('protocol', ''):8s} signs={int(bool(r.get('signs')))} "
              f"{r['step_ms']:8.3f} ms (rounds {min(r['rounds']):.3f}-{max(r['rounds']):.3f}) {r['overhead_pct']:+6.2f} % "
              f"= {r['per_layer_us']:+6.2f} us/layer  module {r.get('module')} {r.get('module_variant')}")

if __name__ == "__main__":
    tags = sys.argv[1:] or sorted({r.get("tag") for r in rows(f"{HERE}/results/bfp8v1_compare.jsonl") if str(r.get("tag", "")).startswith("v1_")})
    m5(set(tags)); print(); m6()

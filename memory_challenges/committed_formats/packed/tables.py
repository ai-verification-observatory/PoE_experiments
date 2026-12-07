# Rebuild the round-1 packed tables (README.md) from results/*.jsonl (CPU only).
#   python memory_challenges/committed_formats/packed/tables.py [--gtags a,b] [--ptags a] [--dtags a]
import os, json, argparse, statistics
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")
STEP_MS = {1: 16.04, 4: 24.41}       # whole Qwen3-32B decode step at 32k context, FP8 (transform_overhead: the decode-step measurement, README.md there)

def rows(f, tags=None):
    p = os.path.join(R, f)
    if not os.path.exists(p): return []
    out = [json.loads(l) for l in open(p)]
    return [r for r in out if tags is None or r.get("tag") in tags]

def size_table():
    rs = rows("size.jsonl")
    if not rs: return
    print("| layer | tensor | bits/code | H(byte) | H(exp) | Huffman exp | raw s+m | headers | lane pad | tile pad + offsets | max tile block (B) | host check |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rs:
        n = r["codes"]
        print(f"| {r['layer']} | {r['name']} | {r['bits_per_code']:.4f} | {r['H_byte_bits_per_code']:.4f} | {r['H_exp_bits_per_code']:.4f} | "
              f"{r['huff_bits_per_code']:.4f} | {8 * r['raw_bytes'] / n:.4f} | {8 * r['hdr_bytes'] / n:.4f} | {r['lane_pad_bits'] / n:.4f} | "
              f"{8 * (r['tile_pad_bytes'] + r['off_bytes'] + r['table_bytes']) / n:.4f} | {r['max_block']} | {r['host_bad']} |")

def best(rs, pred):
    c = [r for r in rs if pred(r) and r.get("ok", True)]
    return min(c, key=lambda r: r["us"]) if c else None

def gemv_tables(tags):
    rs = rows("gemv.jsonl", tags)
    if not rs: return
    # median over runs (tags) of each (shape, M, kernel)
    agg = defaultdict(list)
    for r in rs: agg[(r["shape"], r["M"], r["kernel"])].append(r)
    med = {k: dict(v[0], us=statistics.median(x["us"] for x in v), runs=len(v),
                   p10=min(x["p10"] for x in v), p90=max(x["p90"] for x in v)) for k, v in agg.items()}
    ms = sorted({k[1] for k in med}); shapes = ["gu", "down"]
    print("| shape | M | packed (best stages) | u8 twin (best stages) | CUTLASS swap-AB | cuBLAS block | cuBLAS per-tensor | packed / twin | packed / best block-FP8 lib |")
    print("|---|---|---|---|---|---|---|---|---|")
    per = {}
    for sh in shapes:
        for M in ms:
            g = lambda pre: best(list(med.values()), lambda r: r["shape"] == sh and r["M"] == M and r["kernel"].startswith(pre))
            pk, tw, cu, cb, pt = g("packed"), g("twin"), g("cutlass_sw"), g("cublas_bw"), g("cublas_pt")
            if not pk: continue
            lib = min([x for x in (cu, cb) if x], key=lambda r: r["us"])
            per[(sh, M)] = dict(pk=pk["us"], tw=tw["us"] if tw else None, lib=lib["us"])
            f = lambda r: f"{r['us']:.1f} ({r['kernel'].split('_')[-1]})" if r else "-"
            print(f"| {sh} | {M} | {pk['us']:.1f} ({pk['kernel'][-2:]}, {pk['weight_TBps']:.2f} TB/s) | {f(tw)} | {f(cu)} | {f(cb)} | {f(pt)} | "
                  f"{pk['us'] / tw['us']:.3f} | {pk['us'] / lib['us']:.3f} |")
    print()
    print("| M | packed | twin | block-FP8 lib | packed / lib | added per layer vs lib | per 64-layer step | step share (B = M) |")
    print("|---|---|---|---|---|---|---|---|")
    for M in ms:
        if ("gu", M) not in per or ("down", M) not in per: continue
        pk = per[("gu", M)]["pk"] + per[("down", M)]["pk"]; tw = per[("gu", M)]["tw"] + per[("down", M)]["tw"]
        lb = per[("gu", M)]["lib"] + per[("down", M)]["lib"]
        d = pk - lb; step = STEP_MS.get(M)
        share = f"{64 * d / 1000 / step * 100:+.1f}% of {step} ms" if step else "-"
        print(f"| {M} | {pk:.1f} | {tw:.1f} | {lb:.1f} | {pk / lb:.3f} | {d:+.1f} us | {64 * d / 1000:+.2f} ms | {share} |")

def decode_table(tags):
    rs = rows("decode.jsonl", tags)
    if not rs: return
    print("| shape | kernel | us (p10-p90) | G codes/s | output GB/s | input + output GB/s |")
    print("|---|---|---|---|---|---|")
    for r in rs:
        print(f"| {r['shape']} | {r['kernel']} | {r['us']:.1f} ({r['p10']:.1f}-{r['p90']:.1f}) | {r['codes_per_s'] / 1e9:.0f} | "
              f"{r['out_GBps']:.0f} | {r['total_GBps']:.0f} |")

def prefill_table(tags):
    rs = rows("prefill.jsonl", tags)
    if not rs: return
    print("| shape | M | decode pass | best FP8 GEMM (lib) | decode + same GEMM | ratio |")
    print("|---|---|---|---|---|---|")
    tot = defaultdict(lambda: [0.0, 0.0])
    for sh in ("gu", "down"):
        for M in sorted({r["M"] for r in rs}):
            sel = [r for r in rs if r["shape"] == sh and r["M"] == M]
            if not sel: continue
            dec = [r for r in sel if r["kernel"] == "decode"][0]
            libs = [r for r in sel if r["kernel"] not in ("decode",) and not r["kernel"].startswith("decode+")]
            b = min(libs, key=lambda r: r["us"])
            both = [r for r in sel if r["kernel"] == "decode+" + b["kernel"]][0]
            tot[M][0] += b["us"]; tot[M][1] += both["us"]
            print(f"| {sh} | {M} | {dec['us']:.0f} | {b['us']:.0f} ({b['kernel']}) | {both['us']:.0f} | {both['us'] / b['us']:.3f} |")
    for M, (a, b) in sorted(tot.items()):
        print(f"| layer | {M} | | {a:.0f} | {b:.0f} | {b / a:.3f} |")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gtags", default=None); ap.add_argument("--ptags", default=None); ap.add_argument("--dtags", default=None)
    a = ap.parse_args()
    sp = lambda s: set(s.split(",")) if s else None
    size_table(); print(); decode_table(sp(a.dtags)); print(); gemv_tables(sp(a.gtags)); print(); prefill_table(sp(a.ptags))

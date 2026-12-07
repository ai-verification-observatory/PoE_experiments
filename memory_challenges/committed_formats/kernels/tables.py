# Tables of the codebook kernels (README.md) from results/decode.jsonl and results/prefill.jsonl (CPU only, standard library).
#   python memory_challenges/committed_formats/kernels/tables.py [--dtags v4,v4r,v5] [--ptags v4,v1]
# Decode: per (shape, M, kernel) the median over the runs (tags); per family the variant with the lowest median.
import json, os, argparse, statistics as st
HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--dtags", default="v4,v4r,v5"); ap.add_argument("--ptags", default="v4,v1")
a = ap.parse_args()
DT, PT = a.dtags.split(","), a.ptags.split(",")
SHAPES = ("32B_gu", "32B_down")
WBYTES = {"32B_gu": 51200 * 5120, "32B_down": 5120 * 25600}

def load(f, tags):
    p = os.path.join(HERE, "results", f)
    return [r for r in (json.loads(l) for l in open(p)) if r.get("tag") in tags and r.get("ok", True)] if os.path.exists(p) else []

def agg(rows):
    d = {}
    for r in rows: d.setdefault((r["shape"], r["M"], r["kernel"]), []).append(r["us"])
    return {k: (st.median(v), len(v), min(v), max(v)) for k, v in d.items()}

FAM = {"EQ8": lambda k: k.startswith("eq8_") and "_G" not in k and "_g" not in k,
       "twin": lambda k: k.startswith("e4m3twin") and "_G" not in k and "_g" not in k,
       "EQ8 1-table": lambda k: k.startswith("eq8single"),
       "FP8 block": lambda k: k.startswith("cutlass") or k == "cublas_bw",
       "FP8 per-tensor": lambda k: k == "cublas_pt"}

def best(A, shape, M, fam):
    c = [(v[0], k[2], v) for k, v in A.items() if k[0] == shape and k[1] == M and FAM[fam](k[2])]
    return min(c) if c else None

D = agg(load("decode.jsonl", DT))
if D:
    Ms = sorted({k[1] for k in D})
    print(f"## Decode, us per GEMM (median of runs {DT}; weight-read TB/s)\n")
    print("| shape | M | EQ8 | E4M3 twin | best block-FP8 lib | cuBLAS per-tensor | EQ8 / twin | EQ8 / block-FP8 |")
    print("|---|---|---|---|---|---|---|---|")
    for s in SHAPES:
        for M in Ms:
            e, t, l, pt = (best(D, s, M, f) for f in ("EQ8", "twin", "FP8 block", "FP8 per-tensor"))
            if not (e and t and l): continue
            f = lambda b: f"{b[0]:.1f} ({WBYTES[s] / b[0] / 1e6:.2f})"
            print(f"| {s} | {M} | {f(e)} | {f(t)} | {f(l)} | {f(pt) if pt else '-'} | {e[0] / t[0]:.3f} | {e[0] / l[0]:.3f} |")
    print("\nVariants chosen (EQ8 / twin / FP8 lib):")
    for s in SHAPES:
        print("  " + s + ": " + "; ".join(f"M={M} " + " / ".join((best(D, s, M, f) or (0, '-'))[1] for f in ("EQ8", "twin", "FP8 block")) for M in Ms))
    print("\n## Per layer: gate|up + down GEMMs (us), and per decode step (64 layers)\n")
    print("| M | EQ8 | twin | block-FP8 | EQ8 / FP8 | + us / layer | + ms / step | lookup-only estimate: FP8 x EQ8/twin, + ms / step |")
    print("|---|---|---|---|---|---|---|---|")
    for M in Ms:
        try:
            e = sum(best(D, s, M, "EQ8")[0] for s in SHAPES); t = sum(best(D, s, M, "twin")[0] for s in SHAPES)
            l = sum(best(D, s, M, "FP8 block")[0] for s in SHAPES)
            est = sum(best(D, s, M, "FP8 block")[0] * best(D, s, M, "EQ8")[0] / best(D, s, M, "twin")[0] for s in SHAPES)
        except TypeError: continue
        print(f"| {M} | {e:.1f} | {t:.1f} | {l:.1f} | {e / l:.3f} | +{e - l:.1f} | +{64 * (e - l) / 1000:.2f} | "
              f"{est / l:.3f}, +{64 * (est - l) / 1000:.2f} |")

P = agg(load("prefill.jsonl", PT[:1]))
if P:
    print(f"\n## Prefill, us per GEMM (median, run {PT[0]})\n")
    ks = ["bf16_mm_eq8", "eq8_deq", "eq8_deq+mm", "e4m3_deq", "e4m3_deq+mm", "cublas_pt", "cublas_bw", "cutlass_ex67", "cutlass_128x128"]
    print("| shape | M | " + " | ".join(ks) + " |"); print("|---|---|" + "---|" * len(ks))
    for s in SHAPES:
        for M in sorted({k[1] for k in P}):
            print(f"| {s} | {M} | " + " | ".join(f"{P[(s, M, k)][0]:.0f}" if (s, M, k) in P else "-" for k in ks) + " |")
    print("\n## Prefill per layer (gate|up + down), us, and EQ8 / E4M3 ratios\n")
    print("| M | EQ8 lower (BF16 GEMM) | EQ8 upper (dequant + BF16 GEMM) | E4M3 block-FP8 (best lib) | E4M3 per-tensor cuBLAS | "
          "ratio lower / upper vs block | vs per-tensor |")
    print("|---|---|---|---|---|---|---|")
    for M in sorted({k[1] for k in P}):
        lo = sum(P[(s, M, "bf16_mm_eq8")][0] for s in SHAPES); up = sum(P[(s, M, "eq8_deq+mm")][0] for s in SHAPES)
        bl = sum(min(P[(s, M, k)][0] for k in ("cublas_bw", "cutlass_ex67", "cutlass_128x128") if (s, M, k) in P) for s in SHAPES)
        pt = sum(P[(s, M, "cublas_pt")][0] for s in SHAPES)
        print(f"| {M} | {lo:.0f} | {up:.0f} | {bl:.0f} | {pt:.0f} | {lo / bl:.2f} / {up / bl:.2f} | {lo / pt:.2f} / {up / pt:.2f} |")

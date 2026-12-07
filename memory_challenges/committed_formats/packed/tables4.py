# Rebuild the round-2 packed tables (README.md) from results/pk4_*.jsonl and pk3's prefill rows (CPU only).
#   python memory_challenges/committed_formats/packed/tables4.py --mod pk6 [--stag s4] [--dtags a,b] [--ptags a,b] [--otags a]   (mod: pk4..pk7)
import os, json, argparse, statistics
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "results"); MOD = "pk4"

def rows(f, tags=None):
    p = os.path.join(R, f)
    if not os.path.exists(p): return []
    out = [json.loads(l) for l in open(p)]
    return [r for r in out if tags is None or r.get("tag") in tags]

def size_table(tags):
    rs = rows(MOD + "_size.jsonl", tags)
    if not rs: return
    print("| layer | tensor | bits/code | H(byte) | hole | cheater saves | Huffman over H | stream byte pad | base pad | headers | offsets + table | host check |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rs:
        n = r["codes"]; H = r["H_byte_bits_per_code"]; b = r["bits_per_code"]
        print(f"| {r['layer']} | {r['name']} | {b:.4f} | {H:.4f} | {b - H:.4f} | {100 * (1 - H / b):.2f}% | {r['huff_bits_per_code'] - H:.4f} | "
              f"{r['lane_pad_bits'] / n:.4f} | {r['base_pad_bits'] / n:.4f} | {8 * r['hdr_bytes'] / n:.4f} | {8 * (r['off_bytes'] + r['table_bytes']) / n:.4f} | {r['host_bad']} |")

def agg(rs, key):
    a = defaultdict(list)
    for r in rs: a[key(r)].append(r)
    return {k: dict(v[0], us=statistics.median(x["us"] for x in v), runs=len(v), p10=min(x["p10"] for x in v),
                    p90=max(x["p90"] for x in v)) for k, v in a.items()}

def decode_table(tags):
    rs = rows(MOD + "_decode.jsonl", tags)
    if not rs: return
    m = agg(rs, lambda r: (r["shape"], r["kernel"]))
    print("| shape | kernel | us (p10-p90) | runs | G codes/s | in + out GB/s |")
    print("|---|---|---|---|---|---|")
    for (sh, k), r in sorted(m.items(), key=lambda x: (x[0][0], x[1]["us"])):
        print(f"| {sh} | {k} | {r['us']:.1f} ({r['p10']:.1f}-{r['p90']:.1f}) | {r['runs']} | {r['codes_per_s'] / 1e9:.0f} | {r['total_GBps']:.0f} |")

def prefill_table(f, tags, label):
    rs = rows(f, tags)
    if not rs: return
    m = agg(rs, lambda r: (r["shape"], r["M"], r["kernel"]))
    print(f"{label}")
    print("| shape | M | decode pass | best FP8 GEMM (lib) | decode + same GEMM | ratio | runs |")
    print("|---|---|---|---|---|---|---|")
    tot = defaultdict(lambda: [0.0, 0.0, 0.0])
    for sh in ("gu", "down"):
        for M in sorted({k[1] for k in m}):
            sel = {k[2]: v for k, v in m.items() if k[0] == sh and k[1] == M}
            if "decode" not in sel: continue
            libs = {k: v for k, v in sel.items() if k != "decode" and not k.startswith("decode+")}
            b = min(libs, key=lambda k: libs[k]["us"]); both = sel["decode+" + b]
            tot[M][0] += sel["decode"]["us"]; tot[M][1] += libs[b]["us"]; tot[M][2] += both["us"]
            print(f"| {sh} | {M} | {sel['decode']['us']:.0f} | {libs[b]['us']:.0f} ({b}) | {both['us']:.0f} | {both['us'] / libs[b]['us']:.3f} | {both['runs']} |")
    for M, (d, a, b) in sorted(tot.items()):
        print(f"| layer | {M} | {d:.0f} | {a:.0f} | {b:.0f} | {b / a:.3f} | |")

def overlap_table(tags):
    rs = rows(MOD + "_overlap.jsonl", tags)
    if not rs: return
    m = agg(rs, lambda r: (r["M"], r["kernel"]))
    print("| M | GEMMs alone (gate\\|up + down) | decode pass alone | decode then GEMMs | visible | decode overlapped (2nd stream) | visible | runs |")
    print("|---|---|---|---|---|---|---|---|")
    for M in sorted({k[0] for k in m}):
        g = m[(M, "gemms")]["us"]; d = m[(M, "decode_only")]["us"]; s = m[(M, "decode_then_gemms")]["us"]; o = m[(M, "decode_overlapped")]["us"]
        print(f"| {M} | {g:.0f} ({m[(M, 'gemms')]['libs']}) | {d:.0f} | {s:.0f} ({s / g:.3f}) | {s - g:+.0f} us | {o:.0f} ({o / g:.3f}) | {o - g:+.0f} us | {m[(M, 'gemms')]['runs']} |")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ("stag", "dtags", "ptags", "p3tags", "otags"): ap.add_argument("--" + k, default=None)
    ap.add_argument("--mod", default="pk4")
    a = ap.parse_args(); MOD = a.mod; sp = lambda s: set(s.split(",")) if s else None
    size_table(sp(a.stag)); print(); decode_table(sp(a.dtags)); print()
    prefill_table(MOD + "_prefill.jsonl", sp(a.ptags), MOD); print()
    prefill_table("prefill.jsonl", sp(a.p3tags or "p3"), "pk3 (job 6380)"); print(); overlap_table(sp(a.otags))

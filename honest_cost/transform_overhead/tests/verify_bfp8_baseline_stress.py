# Verifier's stress test of bfp8_baseline (released set + auto), VALID inputs only (independent review, 2026-11-04).
# Never edits the module. Run from honest_cost/transform_overhead/ (PYTHONPATH=<repo root>):
#   python -m tests.verify_bfp8_baseline_stress [--models 8B,32B] [--quick]
# Every call gets fresh random inputs; outputs are compared with common_bfp8.reference + common_bfp8.quant_groups:
#   - no NaN left in h8 / hs (everything written);
#   - scales vs the reference rule: max relative deviation (strict 1e-4, bench 2e-2);
#   - FP8 codes vs the reference quantiser: max difference in code steps (<= 1) and fraction of differing codes (<= 1e-3);
#   - dequantised error vs the exact reference (bench tolerances on randn inputs; on special inputs: no worse than the
#     reference quantiser itself + a margin);
#   - nothing written outside the logical outputs: guard rows around h8, NaN-filled padding / guard floats around hs for
#     several valid layouts (ld = ld_for(M), M, M + 1, ld_for(M) + 8; storage offset 0, 1, 4 floats);
#   - determinism (same input twice -> identical bytes), stale outputs (reuse of the previous call's buffers), auto ==
#     the variant it dispatches to (bitwise), CUDA-graph replays with new data copied into the captured input, many
#     back-to-back launches of all variants on different buffers before one sync.
import argparse, math, time
import torch
from hidden_kernels import common as C
from hidden_kernels import common_bfp8 as B
from hidden_kernels import bfp8_baseline as BB
from hidden_kernels import bfp8_baseline_release as REL

ID = ("identity",)
F8 = torch.float8_e4m3fn
FAILS = []

def fail(msg):
    FAILS.append(msg); print("   FAIL " + msg, flush=True)

def gen_gu(M, n, dist, seed, guard=True):
    # gu (M x 2n BF16, contiguous) as rows 1..M of a larger random buffer (guard rows around it); valid finite inputs
    g = torch.Generator(device="cuda").manual_seed(seed)
    big = torch.randn(M + 2, 2 * n, device="cuda", generator=g, dtype=torch.float32)
    gate, up = big[:, :n], big[:, n:]
    G = n // 128
    if dist == "wide":       # per-(row, group) magnitudes over many decades: groups must not share scales
        a = torch.pow(10.0, torch.empty(M + 2, G, 1, device="cuda").uniform_(-2, 1.5, generator=g))
        b = torch.pow(10.0, torch.empty(M + 2, G, 1, device="cuda").uniform_(-3, 3, generator=g))
        gate.view(M + 2, G, 128).mul_(a); up.view(M + 2, G, 128).mul_(b)
    elif dist == "big":      # large |gate|: exp overflow / underflow paths of the SiLU
        gate.mul_(40.0)
    elif dist == "zeros":    # whole groups and whole rows of gate = 0 -> h = 0 -> amax clamp (1e-10)
        zg = torch.rand(M + 2, G, 1, device="cuda", generator=g) < 0.3
        gate.view(M + 2, G, 128).masked_fill_(zg, 0.0)
        zr = torch.rand(M + 2, 1, device="cuda", generator=g) < 0.2
        gate.masked_fill_(zr, 0.0)
    elif dist == "tiny":     # amax below / around 1e-10 in many groups
        s = torch.pow(10.0, torch.empty(M + 2, G, 1, device="cuda").uniform_(-7, -4, generator=g))
        gate.view(M + 2, G, 128).mul_(s); up.view(M + 2, G, 128).mul_(s)
    elif dist == "outlier":  # one large element per group, the rest small (most codes subnormal / zero)
        gate.mul_(0.01)
        pos = torch.randint(0, 128, (M + 2, G), device="cuda", generator=g)
        gate.view(M + 2, G, 128).scatter_(2, pos[..., None], 30.0)
    big = big.to(torch.bfloat16)
    return big[1:M + 1] if guard else big[1:M + 1].contiguous()

def make_out(M, n, ld, off):
    # h8 = rows 1..M of an (M + 2) x n buffer filled with 0x7F (NaN); hs = (M, n/128) strides (1, ld) at storage offset
    # `off` of a NaN-filled buffer with guard floats after it
    G = n // 128
    hbig = torch.empty(M + 2, n, device="cuda", dtype=F8); hbig.view(torch.uint8).fill_(0x7F)
    buf = torch.full((off + G * ld + 37,), float("nan"), device="cuda", dtype=torch.float32)
    hs = buf.as_strided((M, G), (1, ld), off)
    return hbig, hbig[1:M + 1], buf, hs

def guards_ok(hbig, buf, M, n, ld, off):
    G = n // 128
    hb = hbig.view(torch.uint8)
    ok_h = bool((hb[0] == 0x7F).all()) and bool((hb[M + 1] == 0x7F).all())
    mask = torch.zeros(buf.numel(), dtype=torch.bool, device="cuda")
    idx = off + (torch.arange(G, device="cuda")[None, :] * ld + torch.arange(M, device="cuda")[:, None]).reshape(-1)
    mask[idx] = True
    ok_s = bool(torch.isnan(buf[~mask]).all())
    return ok_h, ok_s

def code_index(c):
    c = c.to(torch.int32)
    return (c & 0x7F) * (1 - 2 * ((c >> 7) & 1))

def compare(h8, hs, gu, chunk=4096):
    # kernel output vs the reference rule, chunked over rows (exact: the computation is row-wise)
    M, n = h8.shape
    st = dict(nan=0, nan_s=0, es=0.0, maxstep=0, ndiff=0, num=0.0, den=0.0, et=0.0, numq=0.0, etq=0.0)
    for r0 in range(0, M, chunk):
        r1 = min(M, r0 + chunk)
        ref = B.reference(gu[r0:r1], ID, ID)
        q_ref, s_ref = B.quant_groups(ref)
        hk = h8[r0:r1].view(torch.uint8)
        st["nan"] += int(((hk & 0x7F) == 0x7F).sum())
        hsf = hs[r0:r1].float()
        st["nan_s"] += int((~torch.isfinite(hsf)).sum())
        st["es"] = max(st["es"], ((hsf - s_ref).abs() / s_ref).max().item())
        d = (code_index(hk) - code_index(q_ref.view(torch.uint8))).abs()
        st["maxstep"] = max(st["maxstep"], int(d.max())); st["ndiff"] += int((d > 0).sum()); del d
        out = B.dequant(h8[r0:r1], hs[r0:r1]); outq = B.dequant(q_ref, s_ref)
        dd = out - ref; dq = outq - ref
        rn = ref.norm(dim=1)
        st["num"] += float((dd.norm() ** 2).item()); st["den"] += float((ref.norm() ** 2).item())
        st["numq"] += float((dq.norm() ** 2).item())
        st["et"] = max(st["et"], (dd.norm(dim=1) / rn.clamp(min=1e-30)).max().item())
        st["etq"] = max(st["etq"], (dq.norm(dim=1) / rn.clamp(min=1e-30)).max().item())
        del ref, q_ref, s_ref, out, outq, dd, dq
    st["e"] = math.sqrt(st["num"] / st["den"]) if st["den"] > 0 else 0.0
    st["eq"] = math.sqrt(st["numq"] / st["den"]) if st["den"] > 0 else 0.0
    st["frac"] = st["ndiff"] / (M * n)
    return st

def judge(st, dist, what):
    bad = []
    if st["nan"] or st["nan_s"]: bad.append(f"unwritten/NaN h8 {st['nan']} hs {st['nan_s']}")
    if not st["es"] <= 1e-4: bad.append(f"scale dev {st['es']:.3g} > 1e-4")
    if st["maxstep"] > 1: bad.append(f"code step diff {st['maxstep']} > 1")
    if st["frac"] > 1e-3: bad.append(f"code mismatch fraction {st['frac']:.3g} > 1e-3")
    if dist == "randn":
        if not (st["e"] < B.TOL and st["et"] < B.TOL_TOKEN): bad.append(f"err {st['e']:.4f}/{st['et']:.4f} over bench tolerance")
    else:
        if not (st["e"] <= st["eq"] * 1.01 + 1e-4 and st["et"] <= st["etq"] * 1.01 + 1e-3):
            bad.append(f"err {st['e']:.4g}/{st['et']:.4g} worse than the reference quantiser {st['eq']:.4g}/{st['etq']:.4g}")
    if bad: fail(f"{what}: " + "; ".join(bad))
    return not bad

def layouts(M):
    lf = B.ld_for(M)
    return [(lf, 0), (M, 0), (M + 1, 1), (lf + 8, 4)]

DISTS = ["randn", "wide", "big", "zeros", "tiny", "outlier"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="8B,32B"); ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    variants = ["auto"] + list(REL.RELEASED)
    worst = {}
    for key in a.models.split(","):
        n = C.MODELS[key]["n"]
        vs = [v for v in variants if B.ledger_ok("bfp8_baseline", v, key)]
        if len(vs) < len(variants): fail(f"{key}: no bring-up pass for {sorted(set(variants) - set(vs))} (skipped)")
        sts = {v: BB.setup(key, v) for v in vs}
        # auto's switch points +-1 for both tables, odd tails, and prefill sizes
        Ms = [1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 23, 24, 25, 31, 33, 47, 48, 49, 63, 64, 65, 95, 96, 97, 127, 129, 191,
              192, 193, 255, 256, 257, 511, 1000, 1023, 1024, 1025, 2047, 2049, 4097, 8191]
        if a.quick: Ms = [1, 2, 5, 17, 49, 97, 193, 1025, 2049]
        print(f"== {key} n={n}: variants {vs}", flush=True)
        seed = 10_000 if key == "8B" else 20_000
        for M in Ms:
            reps = 6 if M <= 300 else 2 if M <= 2049 else 1
            for v in vs:
                st = sts[v]
                for r in range(reps):
                    seed += 1
                    dist = DISTS[(r + M) % len(DISTS)] if r else "randn"
                    ld, off = layouts(M)[(r + M) % 4]
                    gu = gen_gu(M, n, dist, seed)
                    hbig, h8, buf, hs = make_out(M, n, ld, off)
                    BB.run(st, gu, h8, hs); torch.cuda.synchronize()
                    s = compare(h8, hs, gu)
                    what = f"{v} {key} M={M} rep{r} {dist} ld={ld} off={off}"
                    judge(s, dist, what)
                    ok_h, ok_s = guards_ok(hbig, buf, M, n, ld, off)
                    if not (ok_h and ok_s): fail(f"{what}: wrote outside the logical outputs (h8 guards ok {ok_h}, hs padding/guards ok {ok_s})")
                    w = worst.setdefault((v, key), dict(es=0.0, maxstep=0, frac=0.0, e=0.0, et=0.0, n=0))
                    w["es"] = max(w["es"], s["es"]); w["maxstep"] = max(w["maxstep"], s["maxstep"]); w["frac"] = max(w["frac"], s["frac"])
                    if dist == "randn": w["e"] = max(w["e"], s["e"]); w["et"] = max(w["et"], s["et"])
                    w["n"] += 1
                    if r == 0:
                        # determinism and stale outputs: same input again into the used buffers -> identical bytes;
                        # then a new input into the same (not refilled) buffers -> equal to a fresh NaN-filled call
                        h_a, s_a = h8.clone(), hs.clone()
                        BB.run(st, gu, h8, hs); torch.cuda.synchronize()
                        if not (torch.equal(h8.view(torch.uint8), h_a.view(torch.uint8)) and torch.equal(hs, s_a)):
                            fail(f"{what}: not deterministic (same input, different bytes)")
                        gu2 = gen_gu(M, n, "wide", seed + 500_000)
                        BB.run(st, gu2, h8, hs); torch.cuda.synchronize()
                        hb2, h8f, bf2, hsf = make_out(M, n, ld, off)
                        BB.run(st, gu2, h8f, hsf); torch.cuda.synchronize()
                        if not (torch.equal(h8.view(torch.uint8), h8f.view(torch.uint8)) and torch.equal(hs, hsf)):
                            fail(f"{what}: output depends on the buffers' previous contents")
                        if v == "auto":
                            vv = BB.auto_variant(n, M)
                            hb3, h83, bf3, hs3 = make_out(M, n, ld, off)
                            BB.run(sts[vv] if vv in sts else BB.setup(key, vv), gu2, h83, hs3); torch.cuda.synchronize()
                            if not (torch.equal(h8.view(torch.uint8), h83.view(torch.uint8)) and torch.equal(hs, hs3)):
                                fail(f"{what}: auto differs from {vv}")
                        del h_a, s_a, gu2, hb2, h8f, bf2, hsf
                    del gu, hbig, h8, buf, hs
            torch.cuda.empty_cache()
            print(f"   {key} M={M}: {reps} calls x {len(vs)} variants checked ({time.time() - t0:.0f} s, failures so far {len(FAILS)})", flush=True)
        print(f"   {key}: per-call checks done ({time.time() - t0:.0f} s)", flush=True)

        # CUDA graphs: capture once, then replay with new data copied into the captured input (no caching across calls)
        for M in ([1, 5, 64, 129, 2049] if not a.quick else [5, 129]):
            for v in vs:
                st = sts[v]
                gu = gen_gu(M, n, "randn", seed + 1); seed += 1
                hbig, h8, buf, hs = make_out(M, n, B.ld_for(M), 0)
                for _ in range(3): BB.run(st, gu, h8, hs)
                torch.cuda.synchronize(); g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g): BB.run(st, gu, h8, hs)
                for k in range(4):
                    seed += 1
                    gu.copy_(gen_gu(M, n, DISTS[k % len(DISTS)], seed))
                    if k % 2 == 0: hbig.view(torch.uint8).fill_(0x7F); buf.fill_(float("nan"))
                    g.replay(); torch.cuda.synchronize()
                    s = compare(h8, hs, gu)
                    judge(s, DISTS[k % len(DISTS)], f"graph {v} {key} M={M} replay{k}")
                    ok_h, ok_s = guards_ok(hbig, buf, M, n, B.ld_for(M), 0)
                    if not (ok_h and ok_s): fail(f"graph {v} {key} M={M} replay{k}: wrote outside the logical outputs")
                del g, gu, hbig, h8, buf, hs
        print(f"   {key}: graph replays done ({time.time() - t0:.0f} s)", flush=True)

        # back-to-back: every variant on 6 different input / output sets, 5 rounds, one sync at the end
        for M in ([3, 37, 300] if not a.quick else [37]):
            sets = []
            for k in range(6):
                seed += 1
                gu = gen_gu(M, n, DISTS[k % len(DISTS)], seed)
                outs = {v: make_out(M, n, B.ld_for(M), 0) for v in vs}
                sets.append((gu, outs, DISTS[k % len(DISTS)]))
            for _ in range(5):
                for gu, outs, _d in sets:
                    for v in vs: BB.run(sts[v], gu, outs[v][1], outs[v][3])
            torch.cuda.synchronize()
            for k, (gu, outs, d) in enumerate(sets):
                for v in vs:
                    s = compare(outs[v][1], outs[v][3], gu)
                    judge(s, d, f"back-to-back {v} {key} M={M} set{k}")
            del sets; torch.cuda.empty_cache()
        print(f"   {key}: back-to-back done ({time.time() - t0:.0f} s)", flush=True)

        # the largest M auto accepts (32-bit offsets: 4 M n < 2^32; grid y <= 65535), then the first it refuses (host)
        top = 65535 if key == "8B" else (2 ** 32 - 1) // (4 * n)
        for M in ([top] if not a.quick else []):
            seed += 1
            gu = gen_gu(M, n, "randn", seed, guard=False)
            hbig, h8, buf, hs = make_out(M, n, B.ld_for(M), 0)
            BB.run(sts["auto"], gu, h8, hs); torch.cuda.synchronize()
            s = compare(h8, hs, gu)
            judge(s, "randn", f"auto {key} M={M} (largest accepted, {BB.auto_variant(n, M)})")
            ok_h, ok_s = guards_ok(hbig, buf, M, n, B.ld_for(M), 0)
            if not (ok_h and ok_s): fail(f"auto {key} M={M}: wrote outside the logical outputs")
            print(f"   auto {key} M={M} ({BB.auto_variant(n, M)}): e {s['e']:.4f}/{s['et']:.4f} es {s['es']:.2e} "
                  f"maxstep {s['maxstep']} frac {s['frac']:.2e}", flush=True)
            del gu, hbig, h8, buf, hs; torch.cuda.empty_cache()
            M1 = M + 1
            gu = torch.zeros(M1, 2 * n, device="cuda", dtype=torch.bfloat16)
            h8 = B.empty_h8(M1, n); hs = B.empty_hs(M1, n)
            try:
                BB.run(sts["auto"], gu, h8, hs); torch.cuda.synchronize()
                print(f"   auto {key} M={M1}: accepted", flush=True)
            except (ValueError, RuntimeError) as ex:
                print(f"   NOTE auto {key} M={M1}: refused on the host (nothing launched): {ex}", flush=True)
            del gu, h8, hs; torch.cuda.empty_cache()

    print("SUMMARY worst per (variant, model): scale dev / max code step / max code-mismatch fraction / randn err / worst token / calls", flush=True)
    for (v, key), w in worst.items():
        print(f"   {v:>10} {key:>4}: es {w['es']:.2e}  step {w['maxstep']}  frac {w['frac']:.2e}  e {w['e']:.4f}  et {w['et']:.4f}  n {w['n']}", flush=True)
    print(f"STRESS {'PASSED' if not FAILS else f'FAILED ({len(FAILS)} failures)'} in {time.time() - t0:.0f} s", flush=True)

if __name__ == "__main__":
    main()

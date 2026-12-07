# Independent verifier's test of bfp8_blockhaar_b code v9 (hash 3f1836ff6865): the SiLU-rule fix in kernels R and RC2.
# VALID inputs only; no module edits. Run from honest_cost/transform_overhead/ (PYTHONPATH=<repo root>):
#   python -m tests.verify_bfp8_blockhaar_b_v9 --models 8B [--part main|controls]
# part main (b256 default dispatch and b256@path=r, many M around the D / SCB / R / RC2 boundaries), per (variant, M):
#  1. three fresh inputs A (randn), B (randn), C (structured: up scaled per (token, block) by 2^k, k in [-8, 4], ~5 % zero
#     blocks, one all-zero token); each single call checked against common_bfp8.reference (common_bfp8.errors: overall,
#     worst token, scale) and against two BF16 emulations of the declared computation with the kernel's own BF16 factors:
#       E9: S = silu(G) FP32, h = bf16(S * U)            (the rule; what v9 claims)
#       E8: S = bf16(silu(G)), h = bf16(S * U)           (v8's rounding, ruled out)
#     The fraction of FP8 bytes that differ from each emulation's 1 x 128 quantisation (common_bfp8.quant_groups) tells
#     which one the kernel computes (FP32 summation order alone flips very few bytes); scales are compared with E9's;
#  2. back-to-back calls A, B, C, A without a sync, compared bitwise with step 1;
#  3. REPS rounds of run(A), run(B) into the same buffers + a fresh randn input every 5th round (checked against its
#     reference): A and B bitwise equal to step 1 every time (a race or state dependence shows as a bit difference);
#  4. scale layouts ld = M + 37 and ld = 2M + 1 with storage offset 5 (padding sentinels must stay); gu / h8 as row
#     slices of larger buffers (extra rows NaN / 0x7F must not influence / be written);
#  5. a CUDA graph of run(gx, ...) on a static input buffer, replayed after copying A, B and a fresh input D into gx:
#     outputs must follow the data (A, B bitwise as step 1; D within tolerance of its reference);
#  6. the module's error flag after every step.
# part controls: every default variant at a few M (all kernel paths), step 1 only (reference + E9 / E8 discriminator).
import argparse, time
import torch
from hidden_kernels import common as C
from hidden_kernels import common_bfp8 as B
import hidden_kernels.bfp8_blockhaar_b as mod

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_float32_matmul_precision("highest")
SENT = -7.25
MS_BIG = [383, 511, 512, 513, 1000, 1023, 1024, 1025, 2047, 2048, 2049, 3000, 4095, 4096, 4097, 6000, 8191, 8192]
MS_MAIN = {"8B": list(range(1, 301)) + MS_BIG, "32B": list(range(1, 301)) + MS_BIG}
MS_R = [1, 2, 3, 4, 5, 7, 8, 16, 17, 31, 33, 37, 63, 64, 65, 100, 127, 128, 129, 255, 256, 257, 300, 1000, 2049, 4097,
        8192]
MS_CTRL = [1, 2, 8, 64, 256, 2049]


def randn_in(M, n, seed):
    g = torch.Generator(device=C.DEV).manual_seed(seed)
    return torch.randn(M, 2 * n, device=C.DEV, dtype=torch.bfloat16, generator=g)


def struct_in(M, n, b, seed):
    g = torch.Generator(device=C.DEV).manual_seed(seed)
    gu = torch.randn(M, 2 * n, device=C.DEV, dtype=torch.float32, generator=g)
    nb = n // b
    k = torch.randint(-8, 5, (M, nb), device=C.DEV, generator=g).float()
    fac = torch.exp2(k) * (torch.rand(M, nb, device=C.DEV, generator=g) > 0.05).float()
    gu[:, n:] = (gu[:, n:].reshape(M, nb, b) * fac[..., None]).reshape(M, n)
    if M >= 3:
        gu[M // 2, :] = 0.0                                      # one all-zero token (gate and up)
    return gu.to(torch.bfloat16).contiguous()


def emulate(gu, st, fp32_silu):
    # the declared computation with the kernel's BF16 factors: G, U, Y in FP32 (no TF32), h rounded to BF16 once
    n, b = st["n"], st["b"]
    M = gu.shape[0]
    B1 = st["b1t"].t().float()                                   # b1t[j, k] = bf16(B1[k, j])
    B2 = st["b2n"].t().float()                                   # b2n[j, k] = bf16(B2[k, j])
    out = torch.empty(M, n, device=gu.device, dtype=torch.float32)
    step = max(1, (1 << 27) // (2 * n))                          # chunk rows to bound memory
    for r0 in range(0, M, step):
        r1 = min(M, r0 + step)
        gate = gu[r0:r1, :n].float().reshape(r1 - r0, n // b, b)
        up = gu[r0:r1, n:].float().reshape(r1 - r0, n // b, b)
        G = gate @ B1
        U = up @ B1
        S = G / (1.0 + torch.exp(-G))
        if not fp32_silu:
            S = S.bfloat16().float()
        H = (S * U).bfloat16().float()
        out[r0:r1] = (H @ B2).reshape(r1 - r0, n)
        del gate, up, G, U, S, H
    return out


def new_out(M, n, ld=None, off=0):
    h8 = B.empty_h8(M, n)
    if ld is None:
        return h8, B.empty_hs(M, n)
    buf = torch.full((off + (n // 128 - 1) * ld + M + 11,), SENT, device=C.DEV, dtype=torch.float32)
    hs = buf.as_strided((M, n // 128), (1, ld), off)
    hs.fill_(float("nan"))
    return h8, hs


def same(a, b):
    return bool(torch.equal(a[0].view(torch.uint8), b[0].view(torch.uint8))) and \
        bool(torch.equal(a[1].float().contiguous().view(torch.int32), b[1].float().contiguous().view(torch.int32)))


def ref_ok(o, ref):
    e, et, es = B.errors(*o, ref)
    return (e < B.TOL and et < B.TOL_TOKEN and es < B.TOL_SCALE), (e, et, es)


def discriminate(o, gu, st):
    # fraction of FP8 bytes differing from E9 / E8, and the worst relative scale difference from E9
    res = {}
    for name, f32 in (("E9", True), ("E8", False)):
        y = emulate(gu, st, f32)
        q, s = B.quant_groups(y)
        res[name] = float((o[0].view(torch.uint8) != q.view(torch.uint8)).float().mean().item())
        dev = (o[1].float() - s).abs() / s
        res["s" + name] = float(dev.max().item())                   # worst relative scale difference
        res["f" + name] = float((dev > 1e-4).float().mean().item())  # fraction of groups whose scale differs by > 1e-4
        del y, q, s, dev
    return res


def single(st, gu):
    o = new_out(gu.shape[0], st["n"])
    mod.run(st, gu, *o)
    torch.cuda.synchronize()
    return o


def run_config(st, key, variant, M, reps, deep, log):
    n, b = st["n"], st["b"]
    path = mod.pick_path(st, M)
    sd = (1000003 * M + 7919 * b + (99991 if key == "32B" else 0) + (55 if "@" in variant else 0))
    ins = [randn_in(M, n, sd), randn_in(M, n, sd + 1), struct_in(M, n, b, sd + 2)]
    refs = [B.reference(x, st["U"], st["V"]) for x in ins]
    mod.error_flag(st)
    base, okall, errs, disc = [], True, [], []
    for x, r in zip(ins, refs):
        o = single(st, x)
        ok, e = ref_ok(o, r)
        okall &= ok
        errs.append(e)
        d = discriminate(o, x, st)
        disc.append(d)
        base.append(o)
    # zero token of input C: every scale of that token must be 1e-10 / 448 and every byte 0
    zt_ok = True
    if M >= 3:
        smin = torch.tensor(B.AMAX_MIN / 448, dtype=torch.float32, device=C.DEV)
        zt_ok = bool(((base[2][0][M // 2].view(torch.uint8) & 0x7F) == 0).all().item()) and \
            bool(((base[2][1][M // 2].float() - smin).abs() <= 1e-6 * smin).all().item())
    flag = mod.error_flag(st)
    e9 = max(d["E9"] for d in disc)
    e8 = min(d["E8"] for d in disc)
    se9 = max(d["sE9"] for d in disc)
    fe9 = max(d["fE9"] for d in disc)
    fe8 = min(d["fE8"] for d in disc)
    # E9 matched: few FP8 bytes differ (FP32 summation order only), far fewer than from E8; a scale may differ from E9's
    # by up to one BF16 ulp of a dominant h element (2^-8 .. 2^-7 relative), but only in a small fraction of groups
    disc_ok = e9 < 2e-3 and e8 > 20 * max(e9, 1e-6) and se9 < 1e-2 and fe9 < 1e-2 and fe8 > 10 * max(fe9, 1e-5)
    rec = dict(key=key, variant=variant, M=M, path=path, err=max(e[0] for e in errs), tok=max(e[1] for e in errs),
               scale=max(e[2] for e in errs), mE9=e9, mE8=e8, sE9=se9, fE9=fe9, fE8=fe8, zt=zt_ok, flag=flag)
    ok = okall and disc_ok and zt_ok and not flag
    if deep:
        # 2. back-to-back, no sync
        outs = [new_out(M, n) for _ in range(4)]
        for i, j in enumerate([0, 1, 2, 0]):
            mod.run(st, ins[j], *outs[i])
        torch.cuda.synchronize()
        b2b = all(same(outs[i], base[j]) for i, j in enumerate([0, 1, 2, 0]))
        del outs
        # 3. repeated calls, fresh input every 5th round
        oa, ob = new_out(M, n), new_out(M, n)
        rep_bad, fresh_bad = 0, 0
        for r in range(reps):
            mod.run(st, ins[0], *oa)
            mod.run(st, ins[1], *ob)
            if r % 5 == 4:
                x = randn_in(M, n, sd + 100 + r)
                fo = new_out(M, n)
                mod.run(st, x, *fo)
                torch.cuda.synchronize()
                fresh_bad += not ref_ok(fo, B.reference(x, st["U"], st["V"]))[0]
                del x, fo
            torch.cuda.synchronize()
            rep_bad += (not same(oa, base[0])) + (not same(ob, base[1]))
        del oa, ob
        # 4. scale layouts and row slices
        lay_bad = 0
        for ld, off in ((M + 37, 0), (2 * M + 1, 5)):
            h8, hs = new_out(M, n, ld, off)
            mod.run(st, ins[2], h8, hs)
            torch.cuda.synchronize()
            buf = hs.as_strided((hs.untyped_storage().nbytes() // 4,), (1,), 0)
            mask = torch.ones_like(buf, dtype=torch.bool)
            idx = (torch.arange(n // 128, device=C.DEV)[:, None] * ld + torch.arange(M, device=C.DEV)[None, :] + off).reshape(-1)
            mask[idx] = False
            pad_ok = bool((buf[mask] == SENT).all().item())
            lay_bad += (not pad_ok) + (not same((h8, hs), base[2]))
            del h8, hs, buf, mask, idx
        gbig = torch.full((M + 2, 2 * n), float("nan"), device=C.DEV, dtype=torch.bfloat16)
        gbig[1:M + 1] = ins[0]
        hbig = torch.empty(M + 2, n, device=C.DEV, dtype=C.F8)
        hbig.view(torch.uint8).fill_(0x7F)
        hs2 = B.empty_hs(M, n)
        mod.run(st, gbig[1:M + 1], hbig[1:M + 1], hs2)
        torch.cuda.synchronize()
        lay_bad += not (bool((hbig[0].view(torch.uint8) == 0x7F).all().item())
                        and bool((hbig[M + 1].view(torch.uint8) == 0x7F).all().item())
                        and same((hbig[1:M + 1], hs2), base[0]))
        del gbig, hbig, hs2
        # 5. CUDA graph on a static input buffer; the data changes between replays
        gx = ins[0].clone()
        go = new_out(M, n)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                mod.run(st, gx, *go)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            mod.run(st, gx, *go)
        g_bad = 0
        xd = randn_in(M, n, sd + 999)
        for src, want in ((ins[1], base[1]), (ins[0], base[0]), (xd, None), (ins[2], base[2])):
            gx.copy_(src)
            go[0].view(torch.uint8).fill_(0x7F)
            go[1].fill_(float("nan"))
            gr.replay()
            torch.cuda.synchronize()
            if want is not None:
                g_bad += not same(go, want)
            else:
                g_bad += not ref_ok(go, B.reference(xd, st["U"], st["V"]))[0]
        del gr, gx, go, xd
        flag2 = mod.error_flag(st)
        rec.update(b2b=b2b, rep_bad=rep_bad, fresh_bad=fresh_bad, lay_bad=lay_bad, g_bad=g_bad, flag2=flag2)
        ok = ok and b2b and rep_bad == 0 and fresh_bad == 0 and lay_bad == 0 and g_bad == 0 and not flag2
    rec["ok"] = ok
    log.append(rec)
    extra = (f" b2b {'ok' if rec['b2b'] else 'DIFF'} reps-bad {rec['rep_bad']}/{2 * reps} fresh-bad {rec['fresh_bad']} "
             f"layout-bad {rec['lay_bad']} graph-bad {rec['g_bad']}") if deep else ""
    print(f"{key:>3} {variant:>12} M={M:5d} {path:>4}: err {rec['err']:.4f} tok {rec['tok']:.4f} scale {rec['scale']:.4f} "
          f"| FP8 bytes != E9 {e9:.2e}  != E8 {e8:.2e} | scale vs E9 max {se9:.1e}, groups >1e-4: E9 {fe9:.1e} E8 {fe8:.1e} | zero-token {'ok' if zt_ok else 'BAD'} "
          f"flag {int(bool(flag))}{extra} -> {'ok' if ok else 'FAIL'}", flush=True)
    del ins, refs, base
    torch.cuda.empty_cache()
    return ok


def cross_m(st, key, variant):
    # calls at different M back to back without a sync (one st), repeated; each output bitwise equal to its single call
    n = st["n"]
    Ms = [1, 64, 129, 2049, 100, 8192, 3, 300, 127, 1000]
    ins = {M: randn_in(M, n, 4242 + M) for M in Ms}
    base = {M: single(st, ins[M]) for M in Ms}
    bad = 0
    for r in range(10):
        outs = {M: new_out(M, n) for M in Ms}
        for M in (Ms if r % 2 == 0 else Ms[::-1]):
            mod.run(st, ins[M], *outs[M])
        torch.cuda.synchronize()
        bad += sum(not same(outs[M], base[M]) for M in Ms)
        del outs
    flag = mod.error_flag(st)
    ok = bad == 0 and not flag
    print(f"{key:>3} {variant:>12} cross-M back-to-back {Ms} x 10 rounds: bad {bad} flag {int(bool(flag))} "
          f"paths {[mod.pick_path(st, M) for M in Ms]} -> {'ok' if ok else 'FAIL'}", flush=True)
    del ins, base
    torch.cuda.empty_cache()
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="8B,32B")
    ap.add_argument("--part", default="main")
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--Ms", default="")
    a = ap.parse_args()
    print(f"module hash {B.module_hash('bfp8_blockhaar_b')[:12]}", flush=True)
    t0 = time.time()
    allok = True
    for key in a.models.split(","):
        if a.part == "main":
            plan = [("b256", [int(x) for x in a.Ms.split(",")] if a.Ms else MS_MAIN[key]), ("b256@path=r", MS_R)]
        else:
            plan = [(v, MS_CTRL) for v in mod.VARIANTS]
        for variant, Ms in plan:
            if not B.ledger_ok("bfp8_blockhaar_b", variant, key):
                print(f"SKIP {variant} {key}: no sanitized bring-up pass for the current hash", flush=True)
                allok = False
                continue
            st = mod.setup(key, variant)
            log = []
            for M in Ms:
                reps = a.reps if M <= 2049 else max(4, a.reps // 3)
                allok &= run_config(st, key, variant, M, reps, a.part == "main", log)
            if a.part == "main":
                allok &= cross_m(st, key, variant)
            del st
            torch.cuda.empty_cache()
    print(f"elapsed {time.time() - t0:.0f} s", flush=True)
    print("VERIFY ALL OK" if allok else "VERIFY FAILURES", flush=True)


if __name__ == "__main__":
    main()

# Verifier's stress test of bfp8_blockhaar_a (valid inputs only; never modifies the module). Run from honest_cost/transform_overhead/ (PYTHONPATH=<repo root>):
#   python -m tests.verify_bfp8_blockhaar_a_stress --models 8B
# Checks, per default variant (b32 .. b1024) and model:
#   1. sweep of M over every dispatch boundary (fresh random inputs per call; three input kinds: randn, per-token scaled,
#      zero tokens / zero channel ranges) with hs of a non-default leading dimension and storage offset on every other call;
#   2. a random sequence of M on the same setup dict (scratch reuse, no state carried between calls);
#   3. back-to-back calls on distinct buffers with the same M, no sync in between (races on the shared H scratch / PDL);
#   4. CUDA graph of 4 calls on distinct buffers, replayed 3 times with new input values written in place.
# Every output is compared with common_bfp8.reference / errors (the bench's tolerances) and with an emulation of the
# kernel's declared precision path (BF16 factors, FP32 accumulation, H rounded to BF16) quantised by quant_groups:
# max relative scale deviation and the fraction of FP8 codes that differ. Scale padding (positions outside the logical
# (t, g) set of hs) must stay NaN (no stray writes); the error flag must stay 0.
import argparse, random, sys, time
import torch
from hidden_kernels import common as C
from hidden_kernels import common_bfp8 as B
from hidden_kernels import bfp8_blockhaar_a as mod

SWEEP = [1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 513, 1023, 1024,
         2047, 2048, 2049, 2056, 4096, 4097, 8191, 8192]
SEQ_POOL = [1, 2, 5, 8, 13, 16, 33, 64, 65, 100, 255, 256, 300, 512, 513, 1000, 2048, 2049]


def make_input(M, n, kind, seed):
    g = torch.Generator(device=C.DEV).manual_seed(seed)
    gu = torch.randn(M, 2 * n, device=C.DEV, dtype=torch.float32, generator=g)
    if kind == 1:                                   # per-token magnitudes over ~3.5 decades
        sc = 10 ** (torch.rand(M, 1, device=C.DEV, generator=g) * 3.5 - 2.0)
        gu = gu * sc
    elif kind == 2:                                 # zero tokens and zero channel ranges (zero 128-groups for b <= 128)
        t = torch.arange(M, device=C.DEV)
        gu[t % 5 == 1] = 0
        z = (t % 5 == 2)
        gu[z, 0:128] = 0                            # gate channels 0..127
        gu[z, n + 256:n + 512] = 0                  # up channels 256..511
    return gu.to(torch.bfloat16).contiguous()


def make_hs(M, n, odd):
    G = n // 128
    if odd:
        ld, off = M + 5, 3                          # legal: ld >= M, 4-byte aligned, kernels must honour hs.stride(1)
    else:
        ld, off = B.ld_for(M), 0
    buf = torch.full((off + (G - 1) * ld + M + 37,), float("nan"), device=C.DEV, dtype=torch.float32)
    hs = buf.as_strided((M, G), (1, ld), off)
    return hs, buf, ld, off


def emulate(gu, st):
    # the declared precision path: BF16 factors, FP32 accumulation, H = silu(g) * u rounded to BF16, Y in FP32
    b = st["b"]; M, n2 = gu.shape; n = n2 // 2
    B1 = st["T1t"].t().float(); B2 = st["T2t"].t().float()
    g = (gu[:, :n].float().reshape(M, n // b, b) @ B1).reshape(M, n)
    u = (gu[:, n:].float().reshape(M, n // b, b) @ B1).reshape(M, n)
    h = (g / (1 + torch.exp(-g)) * u).to(torch.bfloat16).float()
    return (h.reshape(M, n // b, b) @ B2).reshape(M, n)


def evaluate(st, gu, h8, hs, buf, ld, off):
    M, n = h8.shape; G = n // 128
    ref = B.reference(gu, st["U"], st["V"])
    e, et, es = B.errors(h8, hs, ref)
    del ref
    ye = emulate(gu, st)
    qe, se = B.quant_groups(ye)
    del ye
    es_em = ((hs.float() - se).abs() / se).max().item() if torch.isfinite(hs).all() else float("inf")
    qm = (h8.view(torch.uint8) != qe.view(torch.uint8)).float().mean().item()
    del qe, se
    mask = torch.ones(buf.numel(), dtype=torch.bool, device=C.DEV)
    idx = off + (torch.arange(G, device=C.DEV)[:, None] * ld + torch.arange(M, device=C.DEV)[None, :]).reshape(-1)
    mask[idx] = False
    pad_ok = bool(torch.isnan(buf[mask]).all())
    flag = mod.error_flag(st)
    good = e < B.TOL and et < B.TOL_TOKEN and es < B.TOL_SCALE and pad_ok and not flag
    suspect = es_em > 1e-3 or qm > 0.01
    return dict(e=e, et=et, es=es, es_em=es_em, qm=qm, pad_ok=pad_ok, flag=flag, good=good, suspect=suspect)


class Stats:
    def __init__(self): self.n = 0; self.fail = []; self.susp = []; self.max = dict(e=0, et=0, es=0, es_em=0, qm=0)
    def add(self, tag, r):
        self.n += 1
        for k in self.max: self.max[k] = max(self.max[k], r[k])
        if not r["good"]: self.fail.append((tag, r))
        if r["suspect"]: self.susp.append((tag, r))


def fmt(r):
    return (f"e {r['e']:.4f}/{r['et']:.4f} s {r['es']:.4f} | emul s {r['es_em']:.2e} q-mismatch {100 * r['qm']:.3f}% "
            f"pad {'ok' if r['pad_ok'] else 'WRITTEN'}{' FLAG' if r['flag'] else ''}{'' if r['good'] else ' FAIL'}"
            f"{' SUSPECT' if r['suspect'] else ''}")


def one_call(st, M, n, kind, seed, odd):
    gu = make_input(M, n, kind, seed)
    h8 = B.empty_h8(M, n); hs, buf, ld, off = make_hs(M, n, odd)
    mod.run(st, gu, h8, hs); torch.cuda.synchronize()
    r = evaluate(st, gu, h8, hs, buf, ld, off)
    del gu, h8, hs, buf
    return r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--models", default="8B,32B"); ap.add_argument("--variants")
    a = ap.parse_args()
    variants = a.variants.split(",") if a.variants else list(mod.VARIANTS)
    rnd = random.Random(12345)
    all_ok = True; seed = 50000
    for key in a.models.split(","):
        n = C.MODELS[key]["n"]
        for v in variants:
            t0 = time.time()
            st = mod.setup(key, v); S = Stats()
            # 1. sweep over dispatch boundaries
            for i, M in enumerate(SWEEP):
                seed += 1; kind = i % 3; odd = (i % 2 == 1)
                r = one_call(st, M, n, kind, seed, odd); S.add(f"sweep M={M} kind={kind} odd_ld={odd}", r)
                if not r["good"] or r["suspect"] or M in (1, 256, 2048, 8192):
                    print(f"   {key} {v} sweep M={M:5d} kind={kind} odd_ld={int(odd)}: {fmt(r)}", flush=True)
            # 2. random M sequence on the same setup dict
            for i in range(30):
                seed += 1; M = rnd.choice(SEQ_POOL); kind = rnd.randrange(3); odd = rnd.random() < 0.5
                r = one_call(st, M, n, kind, seed, odd); S.add(f"seq#{i} M={M} kind={kind} odd_ld={odd}", r)
                if not r["good"] or r["suspect"]: print(f"   {key} {v} seq#{i} M={M}: {fmt(r)}", flush=True)
            # 3. back-to-back calls, distinct buffers, same M, no sync in between
            for M in (1, 5, 64, 300, 2048):
                sets = []
                for k in range(6):
                    seed += 1
                    gu = make_input(M, n, k % 3, seed); h8 = B.empty_h8(M, n); hs, buf, ld, off = make_hs(M, n, k % 2 == 1)
                    sets.append((gu, h8, hs, buf, ld, off))
                torch.cuda.synchronize()
                for gu, h8, hs, _, _, _ in sets: mod.run(st, gu, h8, hs)
                torch.cuda.synchronize()
                for k, (gu, h8, hs, buf, ld, off) in enumerate(sets):
                    r = evaluate(st, gu, h8, hs, buf, ld, off); S.add(f"b2b M={M} call {k}", r)
                    if not r["good"] or r["suspect"]: print(f"   {key} {v} back-to-back M={M} call {k}: {fmt(r)}", flush=True)
                del sets; torch.cuda.empty_cache()
            # 4. CUDA graph of 4 calls on distinct buffers, replayed with new input values
            for M in (1, 16, 256, 2048):
                sets = []
                for k in range(4):
                    seed += 1
                    gu = make_input(M, n, 0, seed); h8 = B.empty_h8(M, n); hs, buf, ld, off = make_hs(M, n, k % 2 == 1)
                    sets.append((gu, h8, hs, buf, ld, off))
                for gu, h8, hs, _, _, _ in sets: mod.run(st, gu, h8, hs)        # eager warm-up (scratch, attributes)
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    for gu, h8, hs, _, _, _ in sets: mod.run(st, gu, h8, hs)
                for rep in range(3):
                    for k, (gu, h8, hs, buf, ld, off) in enumerate(sets):
                        seed += 1
                        gu.copy_(make_input(M, n, (rep + k) % 3, seed)); h8.view(torch.uint8).fill_(0x7F); buf.fill_(float("nan"))
                    g.replay(); torch.cuda.synchronize()
                    for k, (gu, h8, hs, buf, ld, off) in enumerate(sets):
                        r = evaluate(st, gu, h8, hs, buf, ld, off); S.add(f"graph M={M} rep {rep} call {k}", r)
                        if not r["good"] or r["suspect"]: print(f"   {key} {v} graph M={M} rep {rep} call {k}: {fmt(r)}", flush=True)
                del g, sets; torch.cuda.empty_cache()
            ok = not S.fail; all_ok &= ok
            mx = S.max
            print(f"== {key} {v}: {S.n} checked calls, {len(S.fail)} FAIL, {len(S.susp)} suspect; max e {mx['e']:.4f} "
                  f"et {mx['et']:.4f} es {mx['es']:.4f} | vs emulation: max scale dev {mx['es_em']:.2e}, max q-mismatch "
                  f"{100 * mx['qm']:.3f}%  ({time.time() - t0:.0f} s)", flush=True)
            for tag, r in S.fail[:5]: print(f"   FAIL {tag}: {fmt(r)}", flush=True)
            del st; torch.cuda.empty_cache()
    print("STRESS: ALL PASSED" if all_ok else "STRESS: FAILURES", flush=True)
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()

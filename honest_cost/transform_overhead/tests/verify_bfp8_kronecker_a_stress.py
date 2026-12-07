# Independent verifier's stress test of bfp8_kronecker_a (default variant "kron" only, VALID inputs only).
# Run from honest_cost/transform_overhead/ (PYTHONPATH=<repo root>):
#   python -m tests.verify_bfp8_kronecker_a_stress [--models 8B,32B] [--Ms ..] [--reps R]
# Per (model, M), one st per model shared by every M:
#  1. fresh structured random inputs A, B, C (randn; every token scaled by 2^k, k in [-10, 6]; one all-zero token and
#     one token with zero up), each checked against common_bfp8.reference (common_bfp8.errors: whole output, worst token,
#     every scale) plus a per-(token, group) relative error and exact zero output / scale 1e-10/448 for zero tokens;
#  2. back-to-back calls A, B, C, A without a sync, outputs compared bitwise with step 1;
#  3. R repeated calls on A into one buffer, each compared bitwise with step 1 (a race shows as a bit difference);
#  4. scale layout ld = M + 37 with storage offset 5 (padding sentinels must stay untouched); gu and h8 as row slices of
#     larger buffers whose extra rows are NaN (gu) / 0x7F (h8) and must not influence / be written; compared bitwise;
#  5. one CUDA graph of run(A), run(B), run(C) replayed, outputs bitwise equal to step 1;
#  6. the module's (sticky) error flag after every step.
import argparse, time
import torch
from hidden_kernels import common as C
from hidden_kernels import common_bfp8 as B
import hidden_kernels.bfp8_kronecker_a as mod

MS = {"8B": [1, 2, 3, 7, 31, 63, 100, 131, 132, 133, 134, 199, 263, 264, 265, 397, 1000, 2048, 4097, 8192],
      "32B": [1, 2, 13, 14, 15, 16, 33, 34, 44, 45, 88, 89, 131, 132, 133, 255, 256, 257, 264, 265, 1000, 4097, 8192]}
SENT = -7.25


def make_inputs(M, n, seed):
    g = torch.Generator(device=C.DEV).manual_seed(seed)
    gu = torch.randn(M, 2 * n, device=C.DEV, dtype=torch.float32, generator=g)
    k = torch.randint(-10, 7, (M, 1), device=C.DEV, generator=g).float()
    gu = gu * torch.exp2(k)
    if M >= 3:
        gu[M // 2] = 0.0                       # all-zero token
        gu[M // 3, n:] = 0.0                   # zero up -> y = 0
    return gu.to(torch.bfloat16).contiguous()


def group_check(h8, hs, ref):
    M, n = h8.shape
    deq = B.dequant(h8, hs).reshape(M, n // 128, 128)
    r = ref.reshape(M, n // 128, 128)
    rn = r.norm(dim=-1); dn = (deq - r).norm(dim=-1)
    zero = rn == 0
    bad_zero = int((zero & (dn != 0)).sum().item())
    smin = torch.tensor(B.AMAX_MIN, dtype=torch.float32, device=hs.device) / 448
    bad_zero_scale = int((zero & ((hs.float() - smin).abs() > 0.02 * smin)).sum().item())
    rel = torch.where(zero, torch.zeros_like(rn), dn / rn.clamp(min=1e-30))
    return float(rel.max().item()), bad_zero, bad_zero_scale, int(zero.sum().item())


def full_check(h8, hs, ref):
    e, et, es = B.errors(h8, hs, ref)
    gmax, bz, bzs, nz = group_check(h8, hs, ref)
    ok = e < B.TOL and et < B.TOL_TOKEN and es < B.TOL_SCALE and gmax < 0.08 and bz == 0 and bzs == 0
    return ok, f"e {e:.4f}/{et:.4f} s{es:.4f} g{gmax:.4f} zero {nz}/{bz}/{bzs}"


def new_out(M, n):
    return B.empty_h8(M, n), B.empty_hs(M, n)


def same(a, b):
    return bool(torch.equal(a[0].view(torch.uint8), b[0].view(torch.uint8))) and \
        bool(torch.equal(a[1].float().contiguous().view(torch.int32), b[1].float().contiguous().view(torch.int32)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="8B,32B")
    ap.add_argument("--Ms")
    ap.add_argument("--reps", type=int, default=12)
    ap.add_argument("--graph-replays", type=int, default=4)
    a = ap.parse_args()
    allok = True
    t0 = time.time()
    for key in a.models.split(","):
        n = C.MODELS[key]["n"]
        if not B.ledger_ok("bfp8_kronecker_a", "kron", key):
            print(f"SKIP kron {key}: no sanitized bring-up pass of the current code", flush=True); allok = False; continue
        Ms = [int(x) for x in a.Ms.split(",")] if a.Ms else MS[key]
        st = mod.setup(key, "kron")
        for M in Ms:
            msgs, ok = [], True
            seeds = [7777 * M + 31 * i + (55555 if key == "32B" else 0) for i in range(3)]
            ins = [make_inputs(M, n, s) for s in seeds]
            refs = [B.reference(x, st["U"], st["V"]) for x in ins]
            # 1. single calls
            base = []
            for i, x in enumerate(ins):
                o = new_out(M, n); mod.run(st, x, *o); torch.cuda.synchronize()
                g, m = full_check(*o, refs[i]); ok &= g; msgs.append(f"single{i} {m}{'' if g else ' FAIL'}"); base.append(o)
            ok &= not mod.error_flag(st)
            # 2. back-to-back without sync
            outs = [new_out(M, n) for _ in range(4)]
            for i, j in enumerate([0, 1, 2, 0]):
                mod.run(st, ins[j], *outs[i])
            torch.cuda.synchronize()
            b2b = all(same(outs[i], base[j]) for i, j in enumerate([0, 1, 2, 0]))
            ok &= b2b; msgs.append(f"b2b {'bitwise' if b2b else 'DIFF'}")
            del outs
            # 3. repeats into one buffer
            o = new_out(M, n); ndiff = 0
            for r in range(a.reps):
                mod.run(st, ins[0], *o); torch.cuda.synchronize()
                ndiff += 0 if same(o, base[0]) else 1
            ok &= ndiff == 0; msgs.append(f"reps {a.reps - ndiff}/{a.reps} bitwise")
            del o
            # 4. layouts: ld = M + 37, storage offset 5, sentinels; gu / h8 row slices of larger buffers
            ld, off = M + 37, 5
            buf = torch.full((off + (n // 128 - 1) * ld + M + 11,), SENT, device=C.DEV, dtype=torch.float32)
            hs = buf.as_strided((M, n // 128), (1, ld), off); hs.fill_(float("nan"))
            gbig = torch.full((M + 2, 2 * n), float("nan"), device=C.DEV, dtype=torch.bfloat16)
            gbig[1:M + 1] = ins[1]
            hbig = B.empty_h8(M + 2, n)
            mod.run(st, gbig[1:M + 1], hbig[1:M + 1], hs); torch.cuda.synchronize()
            lay_same = same((hbig[1:M + 1], hs), base[1])
            mask = torch.ones_like(buf, dtype=torch.bool)
            idx = (off + torch.arange(n // 128, device=C.DEV)[:, None] * ld + torch.arange(M, device=C.DEV)[None, :]).reshape(-1)
            mask[idx] = False
            sent_ok = bool((buf[mask] == SENT).all().item())
            edge_ok = bool((hbig[0].view(torch.uint8) == 0x7F).all().item()) and bool((hbig[M + 1].view(torch.uint8) == 0x7F).all().item())
            g4 = lay_same and sent_ok and edge_ok
            ok &= g4; msgs.append(f"layout {'ok' if g4 else 'FAIL'} (bitwise {lay_same}, sentinels {sent_ok}, h8 edges {edge_ok})")
            del buf, hs, gbig, hbig
            ok &= not mod.error_flag(st)
            # 5. CUDA graph replays
            outs = [new_out(M, n) for _ in range(3)]
            s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for i in range(3): mod.run(st, ins[i], *outs[i])
            torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr):
                for i in range(3): mod.run(st, ins[i], *outs[i])
            gok = True
            for _ in range(a.graph_replays):
                for o in outs:
                    o[0].view(torch.uint8).fill_(0x7F); o[1].fill_(float("nan"))
                gr.replay(); torch.cuda.synchronize()
                gok &= all(same(outs[i], base[i]) for i in range(3))
            ok &= gok; msgs.append(f"graph {'bitwise' if gok else 'DIFF'}")
            del gr, outs
            fl = mod.error_flag(st)
            ok &= not fl
            allok &= ok
            print(f"{key} M={M:5d} {'OK  ' if ok else 'FAIL'} flag={fl} | " + " | ".join(msgs), flush=True)
            del ins, refs, base; torch.cuda.empty_cache()
        del st; torch.cuda.empty_cache()
    print(f"STRESS {'ALL OK' if allok else 'FAILURES'} ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()

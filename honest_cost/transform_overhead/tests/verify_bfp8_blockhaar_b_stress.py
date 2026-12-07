# Independent verifier's stress test of bfp8_blockhaar_b (default dispatch variants only, VALID inputs only).
# Run from honest_cost/transform_overhead/ (PYTHONPATH=<repo root>):
#   python -m tests.verify_bfp8_blockhaar_b_stress [--models 8B,32B] [--variants ..]
#       [--Ms ..] [--reps R]
# Per (model, variant, M), with one st per (model, variant) shared by every M (so H scratch buffers of several M coexist):
#  1. fresh structured random inputs A, B, C (randn gate; up scaled per (token, b-block) by 2^k, k in [-12, 6], with
#     zeroed blocks and zeroed whole 128-channel groups); each checked against common_bfp8.reference: whole-output and
#     worst-token error, every written scale vs the reference scale (common_bfp8.errors), plus a per-(token, group)
#     relative error of the dequantised output (zero groups must give exactly 0 and scale 1e-10/448);
#  2. back-to-back calls A, B, C, A without a sync (shared scratch, PDL chains), outputs compared bitwise with step 1;
#  3. R repeated calls on A into one buffer, each compared bitwise with step 1 (a race shows as a bit difference);
#  4. scale layouts: ld = M, ld = M + 37, ld = 2M + 1, with storage offset 5, every padding float a sentinel that must
#     stay untouched; gu and h8 as row slices of larger buffers whose extra rows are NaN (gu) / 0x7F (h8) and must not
#     influence / be written;
#  5. one CUDA graph of run(A), run(B), run(C) replayed several times, outputs bitwise equal to step 1;
#  6. the module's error flag after every step.
import argparse, math, os, sys, time
import torch
from hidden_kernels import common as C
from hidden_kernels import common_bfp8 as B
import hidden_kernels.bfp8_blockhaar_b as mod

DEF_MS = [1, 2, 3, 4, 5, 7, 8, 16, 17, 31, 33, 47, 64, 65, 100, 127, 128, 129, 191, 255, 256, 257, 1000, 2049, 4097, 8192]
SENT = -7.25


def make_inputs(M, n, b, seed):
    g = torch.Generator(device=C.DEV).manual_seed(seed)
    gu = torch.randn(M, 2 * n, device=C.DEV, dtype=torch.float32, generator=g)
    nb = n // b
    k = torch.randint(-12, 7, (M, nb), device=C.DEV, generator=g).float()
    fac = torch.exp2(k)
    fac = fac * (torch.rand(M, nb, device=C.DEV, generator=g) > 0.05).float()            # ~5 % zero blocks
    up = gu[:, n:].reshape(M, nb, b) * fac[..., None]
    up = up.reshape(M, n // 128, 128)
    zg = (torch.rand(M, n // 128, device=C.DEV, generator=g) > 0.05).float()             # ~5 % zero groups
    up = up * zg[..., None]
    gu[:, n:] = up.reshape(M, n)
    if M >= 3:
        gu[M // 2, n:] = 0.0                                                             # one all-zero token
    return gu.to(torch.bfloat16).contiguous()


def group_check(h8, hs, ref):
    M, n = h8.shape
    deq = B.dequant(h8, hs).reshape(M, n // 128, 128)
    r = ref.reshape(M, n // 128, 128)
    rn = r.norm(dim=-1)
    dn = (deq - r).norm(dim=-1)
    zero = rn == 0
    bad_zero = int((zero & (dn != 0)).sum().item())
    smin = torch.tensor(B.AMAX_MIN, dtype=torch.float32, device=hs.device) / 448
    bad_zero_scale = int((zero & ((hs.float() - smin).abs() > 0.02 * smin)).sum().item())
    rel = torch.where(zero, torch.zeros_like(rn), dn / rn.clamp(min=1e-30))
    return float(rel.max().item()), bad_zero, bad_zero_scale, int(zero.sum().item())


def full_check(tag, h8, hs, ref, log):
    e, et, es = B.errors(h8, hs, ref)
    gmax, bz, bzs, nz = group_check(h8, hs, ref)
    ok = e < B.TOL and et < B.TOL_TOKEN and es < B.TOL_SCALE and gmax < 0.06 and bz == 0 and bzs == 0
    log.append((tag, e, et, es, gmax, nz, bz, bzs, ok))
    return ok


def new_out(M, n, ld=None, off=0):
    h8 = B.empty_h8(M, n)
    if ld is None:
        hs = B.empty_hs(M, n)
    else:
        buf = torch.full((off + (n // 128 - 1) * ld + M + 11,), SENT, device=C.DEV, dtype=torch.float32)
        hs = buf.as_strided((M, n // 128), (1, ld), off)
        hs.fill_(float("nan"))
    return h8, hs


def same(a, b):
    return bool(torch.equal(a[0].view(torch.uint8), b[0].view(torch.uint8))) and \
        bool(torch.equal(a[1].float().view(torch.int32), b[1].float().view(torch.int32)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="8B,32B")
    ap.add_argument("--variants", default=",".join(mod.VARIANTS))
    ap.add_argument("--Ms", default=",".join(map(str, DEF_MS)))
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--graph-replays", type=int, default=5)
    a = ap.parse_args()
    Ms = [int(x) for x in a.Ms.split(",")]
    allok = True
    t0 = time.time()
    for key in a.models.split(","):
        n = C.MODELS[key]["n"]
        for variant in a.variants.split(","):
            if variant not in mod.VARIANTS or not B.ledger_ok("bfp8_blockhaar_b", variant, key):
                print(f"SKIP {variant} {key}: not a default variant with a sanitized bring-up pass", flush=True)
                allok = False; continue
            st = mod.setup(key, variant)
            b = st["b"]
            mod.error_flag(st)                                                           # reset
            for M in Ms:
                log = []
                path = mod.pick_path(st, M)
                seeds = [1000003 * M + 7919 * b + 17 * i + (99991 if key == "32B" else 0) for i in range(3)]
                ins = [make_inputs(M, n, b, s) for s in seeds]
                refs = [B.reference(x, st["U"], st["V"]) for x in ins]
                # 1. single calls, synchronised
                base = []
                for i, x in enumerate(ins):
                    o = new_out(M, n); mod.run(st, x, *o); torch.cuda.synchronize()
                    full_check(f"single{i}", *o, refs[i], log); base.append(o)
                f1 = mod.error_flag(st)
                # 2. back-to-back without sync: A, B, C, A
                outs = [new_out(M, n) for _ in range(4)]
                for i, j in enumerate([0, 1, 2, 0]):
                    mod.run(st, ins[j], *outs[i])
                torch.cuda.synchronize()
                b2b = all(same(outs[i], base[j]) for i, j in enumerate([0, 1, 2, 0]))
                f2 = mod.error_flag(st)
                # 3. repeated calls on A, alternating with B so the scratch changes between them
                o = new_out(M, n); ob = new_out(M, n); rep_bad = 0
                for r in range(a.reps if M <= 2049 else max(3, a.reps // 4)):
                    mod.run(st, ins[0], *o)
                    mod.run(st, ins[1], *ob)
                    torch.cuda.synchronize()
                    rep_bad += (not same(o, base[0])) + (not same(ob, base[1]))
                f3 = mod.error_flag(st)
                # 4. scale layouts and sliced gu / h8
                lay_bad = 0
                for ld, off in ((M, 0), (M + 37, 0), (2 * M + 1, 5)):
                    h8, hs = new_out(M, n, ld, off)
                    mod.run(st, ins[2], h8, hs); torch.cuda.synchronize()
                    buf = hs.as_strided((hs.untyped_storage().nbytes() // 4,), (1,), 0)
                    mask = torch.ones_like(buf, dtype=torch.bool)
                    idx = (torch.arange(n // 128, device=C.DEV)[:, None] * ld + torch.arange(M, device=C.DEV)[None, :] + off).reshape(-1)
                    mask[idx] = False
                    pad_ok = bool((buf[mask] == SENT).all().item())
                    vals_ok = bool(torch.equal(hs.float().contiguous().view(torch.int32), base[2][1].float().contiguous().view(torch.int32))) \
                        and bool(torch.equal(h8.view(torch.uint8), base[2][0].view(torch.uint8)))
                    lay_bad += (not pad_ok) + (not vals_ok)
                    if not (pad_ok and vals_ok):
                        print(f"   LAYOUT FAIL ld={ld} off={off}: pad_ok={pad_ok} vals_ok={vals_ok}", flush=True)
                gbig = torch.full((M + 2, 2 * n), float("nan"), device=C.DEV, dtype=torch.bfloat16)
                gbig[1:M + 1] = ins[0]
                hbig = torch.empty(M + 2, n, device=C.DEV, dtype=C.F8); hbig.view(torch.uint8).fill_(0x7F)
                hs2 = B.empty_hs(M, n)
                mod.run(st, gbig[1:M + 1], hbig[1:M + 1], hs2); torch.cuda.synchronize()
                slice_ok = bool((hbig[0].view(torch.uint8) == 0x7F).all().item()) and bool((hbig[M + 1].view(torch.uint8) == 0x7F).all().item()) \
                    and same((hbig[1:M + 1], hs2), base[0])
                lay_bad += not slice_ok
                if not slice_ok: print("   SLICE FAIL (gu / h8 row slices)", flush=True)
                del gbig, hbig
                f4 = mod.error_flag(st)
                # 5. CUDA graph of A, B, C (warm-up calls already happened above)
                go = [new_out(M, n) for _ in range(3)]
                s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for i in range(3): mod.run(st, ins[i], *go[i])
                torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
                gr = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gr):
                    for i in range(3): mod.run(st, ins[i], *go[i])
                g_bad = 0
                for r in range(a.graph_replays):
                    for o_ in go: o_[0].view(torch.uint8).fill_(0x7F); o_[1].fill_(float("nan"))
                    gr.replay(); torch.cuda.synchronize()
                    g_bad += sum(not same(go[i], base[i]) for i in range(3))
                del gr
                f5 = mod.error_flag(st)
                flags = f1 or f2 or f3 or f4 or f5
                ok = all(r[-1] for r in log) and b2b and rep_bad == 0 and lay_bad == 0 and g_bad == 0 and not flags
                allok &= ok
                worst = max(log, key=lambda r: r[4])
                print(f"{key} {variant:>5} M={M:5d} {path:>4}: err {max(r[1] for r in log):.4f} tok {max(r[2] for r in log):.4f} "
                      f"scale {max(r[3] for r in log):.4f} group {worst[4]:.4f} zero-groups {sum(r[5] for r in log)} "
                      f"(bad {sum(r[6] for r in log)}/{sum(r[7] for r in log)}) b2b {'ok' if b2b else 'DIFF'} "
                      f"reps-bad {rep_bad} layout-bad {lay_bad} graph-bad {g_bad} flag {int(bool(flags))} "
                      + ("ok" if ok else "FAIL"), flush=True)
                del ins, refs, base, outs, o, ob, go
                torch.cuda.empty_cache()
            del st; torch.cuda.empty_cache()
    print(f"elapsed {time.time() - t0:.0f} s", flush=True)
    print("STRESS ALL OK" if allok else "STRESS FAILURES", flush=True)


if __name__ == "__main__":
    main()

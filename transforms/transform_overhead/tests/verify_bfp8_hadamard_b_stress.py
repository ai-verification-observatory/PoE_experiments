# Verifier stress test for bfp8_hadamard_b (valid inputs only). Fresh random inputs per call (varied per-token
# magnitudes, so the 1 x 128 scales differ widely between groups and tokens), non-default ld (not a multiple of 4,
# larger than M), outputs carved from larger NaN/0x7F-filled buffers to catch writes outside the logical tensors
# (the sanitizer only sees allocation bounds), many back-to-back calls without syncs (cross-call state / races),
# error flag after each batch. Every call is compared with common_bfp8.reference + quant_groups.
import sys, torch
from hidden_kernels import common as C
from hidden_kernels import common_bfp8 as B
from hidden_kernels import bfp8_hadamard_b as mod

def gen(M, n, seed):
    g = torch.Generator(device=B.DEV).manual_seed(seed)
    x = torch.randn(M, 2 * n, device=B.DEV, generator=g)
    mag = 10 ** (torch.rand(M, 1, device=B.DEV, generator=g) * 3 - 1.5)          # per-token 0.03 .. 30
    gm = 10 ** (torch.rand(1, 2 * n // 128, device=B.DEV, generator=g) * 2 - 1)    # per-128-channel 0.1 .. 10 (input side)
    x = (x.reshape(M, -1, 128) * gm[..., None]).reshape(M, 2 * n) * mag
    return x.to(torch.bfloat16).contiguous()

def outs(M, n, ld):
    ng = n // B.GROUP
    hbuf = torch.empty(M + 3, n, device=B.DEV, dtype=B.F8); hbuf.view(torch.uint8).fill_(0x7F)
    h8 = hbuf[:M]                                                                  # contiguous view, rows M.. are guards
    sbuf = torch.full((ng * ld + 64,), float("nan"), device=B.DEV, dtype=torch.float32)
    hs = sbuf.as_strided((M, ng), (1, ld))
    return hbuf, h8, sbuf, hs

def guards_ok(hbuf, sbuf, M, n, ld):
    ng = n // B.GROUP
    ok = bool((hbuf[M:].view(torch.uint8) == 0x7F).all())
    s2 = sbuf[:ng * ld].reshape(ng, ld)
    ok &= bool(torch.isnan(s2[:, M:]).all()) and bool(torch.isnan(sbuf[ng * ld:]).all())
    return ok

def main():
    models = sys.argv[1].split(",") if len(sys.argv) > 1 else ["8B", "32B"]
    Ms = [1, 3, 9, 16, 31, 33, 66, 67, 130, 133, 257, 777, 3001]
    worst = {}; fails = 0
    for key in models:
        n = C.MODELS[key]["n"]
        st = mod.setup(key, "tc")
        for M in Ms:
            for ld in (M, M + 5):
                pend = []
                for r in range(4 if M <= 777 else 2):               # back-to-back calls, no sync in between
                    gu = gen(M, n, seed=hash((key, M, ld, r)) % (1 << 30))
                    hbuf, h8, sbuf, hs = outs(M, n, ld)
                    mod.run(st, gu, h8, hs)
                    pend.append((gu, hbuf, h8, sbuf, hs))
                torch.cuda.synchronize()
                if mod.error_flag(st):
                    print(f"ERROR FLAG {key} M={M} ld={ld}"); return 2
                for r, (gu, hbuf, h8, sbuf, hs) in enumerate(pend):
                    ref = B.reference(gu, st["U"], st["V"])
                    e, et, es = B.errors(h8, hs, ref)
                    q_ref, s_ref = B.quant_groups(ref)
                    # fraction of FP8 codes differing from the reference quantisation of the exact y (info only)
                    dq = (h8.view(torch.uint8) != q_ref.view(torch.uint8)).float().mean().item()
                    g_ok = guards_ok(hbuf, sbuf, M, n, ld)
                    ok = e <= B.TOL and et <= B.TOL_TOKEN and es <= B.TOL_SCALE and g_ok
                    w = worst.setdefault(key, [0, 0, 0, 0])
                    worst[key] = [max(w[0], e), max(w[1], et), max(w[2], es), max(w[3], dq)]
                    if not ok:
                        fails += 1
                        print(f"FAIL {key} M={M} ld={ld} r={r}: e={e:.4f} et={et:.4f} es={es:.4f} guards={g_ok}")
            print(f"{key} M={M}: done (worst so far e={worst[key][0]:.4f} et={worst[key][1]:.4f} "
                  f"es={worst[key][2]:.4f} code-diff={worst[key][3]:.4f})", flush=True)
        # call-order independence: same input twice, interleaved with a different input, must give identical bits
        for M in (5, 129, 2049):
            a, b_ = gen(M, n, 11), gen(M, n, 12)
            o1, o2, o3 = outs(M, n, M + 3), outs(M, n, M + 3), outs(M, n, M + 3)
            mod.run(st, a, o1[1], o1[3]); mod.run(st, b_, o2[1], o2[3]); mod.run(st, a, o3[1], o3[3])
            torch.cuda.synchronize()
            same = torch.equal(o1[1].view(torch.uint8), o3[1].view(torch.uint8)) and torch.equal(o1[3], o3[3])
            print(f"{key} M={M} determinism across interleaved calls: {'same' if same else 'DIFFERENT'}")
            if not same: fails += 1
        if mod.error_flag(st): print(f"ERROR FLAG {key}"); return 2
    print("worst:", {k: [round(x, 4) for x in v] for k, v in worst.items()})
    print("STRESS PASS" if fails == 0 else f"STRESS FAIL ({fails})")
    return 0 if fails == 0 else 1

if __name__ == "__main__":
    sys.exit(main())

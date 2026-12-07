# Independent verifier: where does a > 2 % scale deviation come from? (bfp8_blockhaar_b; VALID inputs only)
#   python -m tests.verify_bfp8_blockhaar_b_scaledev --model 32B --variant b32 --Ms 1000,8192
# For the stress test's structured inputs (same seeds) and for plain randn inputs: the kernel's scales vs the exact FP32
# reference, an emulation of an honest BF16 pipeline (BF16 factors, FP32 products, FP32 SiLU, h rounded to BF16, FP32
# accumulation) vs the exact reference, and the kernel vs that emulation. If the kernel tracks the emulation closely and
# the emulation itself exceeds 2 %, the deviation is inherent to BF16 factors, not a kernel defect.
import argparse
import torch
from hidden_kernels import common as C
from hidden_kernels import common_bfp8 as B
import hidden_kernels.bfp8_blockhaar_b as mod
from tests.verify_bfp8_blockhaar_b_stress import make_inputs


def emulate(gu, B1, B2):
    M, n2 = gu.shape; n = n2 // 2; b = B1.shape[0]
    b1 = B1.to(torch.bfloat16).float(); b2 = B2.to(torch.bfloat16).float()
    g = (gu[:, :n].float().reshape(M, -1, b) @ b1).reshape(M, n)
    u = (gu[:, n:].float().reshape(M, -1, b) @ b1).reshape(M, n)
    h = (torch.nn.functional.silu(g) * u).to(torch.bfloat16).float()
    return (h.reshape(M, -1, b) @ b2).reshape(M, n)


def scale_of(y):
    M, n = y.shape
    return y.reshape(M, n // 128, 128).abs().amax(-1).clamp(min=B.AMAX_MIN) / 448


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="32B"); ap.add_argument("--variant", default="b32")
    ap.add_argument("--Ms", default="1000,8192")
    a = ap.parse_args()
    key, variant = a.model, a.variant
    assert variant in mod.VARIANTS and B.ledger_ok("bfp8_blockhaar_b", variant, key)
    n = C.MODELS[key]["n"]
    st = mod.setup(key, variant); b = st["b"]
    B1, B2 = st["U"][1], st["V"][1]
    for M in [int(x) for x in a.Ms.split(",")]:
        for kind in ("structured", "randn"):
            for i in range(3):
                if kind == "structured":
                    gu = make_inputs(M, n, b, 1000003 * M + 7919 * b + 17 * i + (99991 if key == "32B" else 0))
                else:
                    gu = B.make_gu(M, n, seed=5000 + 17 * M + i)
                h8, hs = B.empty_h8(M, n), B.empty_hs(M, n)
                mod.run(st, gu, h8, hs); torch.cuda.synchronize()
                flag = mod.error_flag(st)
                ref = B.reference(gu, st["U"], st["V"]); emu = emulate(gu, B1, B2)
                s_ref, s_emu, s_k = scale_of(ref), scale_of(emu), hs.float()
                d_k = (s_k - s_ref).abs() / s_ref
                d_e = (s_emu - s_ref).abs() / s_ref
                d_ke = (s_k - s_emu).abs() / s_emu
                e, et, es = B.errors(h8, hs, ref)
                cnt = lambda d, t: int((d > t).sum().item())
                print(f"{key} {variant} M={M} {kind}#{i}: kernel-vs-exact max {d_k.max().item():.4f} (>1% {cnt(d_k, .01)}, >2% {cnt(d_k, .02)}) | "
                      f"BF16-emulation-vs-exact max {d_e.max().item():.4f} (>1% {cnt(d_e, .01)}, >2% {cnt(d_e, .02)}) | kernel-vs-emulation max "
                      f"{d_ke.max().item():.5f} | groups {d_k.numel()} | errors() {e:.4f}/{et:.4f}/s{es:.4f} flag {int(flag)}", flush=True)
                if d_k.max().item() > 0.015:
                    t, g = divmod(int(d_k.argmax().item()), n // 128)
                    yr = ref[t, 128 * g:128 * g + 128]; ye = emu[t, 128 * g:128 * g + 128]
                    gate = gu[t, 128 * g:128 * g + 128].float(); up = gu[t, n + 128 * g:n + 128 * g + 128].float()
                    jm = int(yr.abs().argmax().item())
                    print(f"   worst group t={t} g={g}: s_exact {s_ref[t, g].item():.6e} s_kernel {s_k[t, g].item():.6e} "
                          f"s_emu {s_emu[t, g].item():.6e}; amax element {jm}: exact {yr[jm].item():.6e} emu {ye[jm].item():.6e}; "
                          f"|up| per 32-block {[round(x, 6) for x in up.reshape(4, 32).norm(dim=1).tolist()]}; "
                          f"|y| per 32-block {[round(x, 6) for x in yr.reshape(4, 32).norm(dim=1).tolist()]}", flush=True)
                del gu, h8, hs, ref, emu; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

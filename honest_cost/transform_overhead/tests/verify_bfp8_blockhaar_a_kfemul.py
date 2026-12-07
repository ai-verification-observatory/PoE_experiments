# Verifier's check (valid inputs only): which precision path does b256 follow at each M? FP8-code mismatch of the module's
# output against two emulations: (a) BF16 factors, FP32 accumulation, H rounded to BF16 (the declared path); (b) as (a)
# but u = up @ U also rounded to BF16 before silu(g) * u (kernel F's documented P1 rounding).
#   python -m tests.verify_bfp8_blockhaar_a_kfemul
import torch
from hidden_kernels import common as C
from hidden_kernels import common_bfp8 as B
from hidden_kernels import bfp8_blockhaar_a as mod


def emul(gu, st, round_u):
    b = st["b"]; M, n2 = gu.shape; n = n2 // 2
    B1 = st["T1t"].t().float(); B2 = st["T2t"].t().float()
    g = (gu[:, :n].float().reshape(M, n // b, b) @ B1).reshape(M, n)
    u = (gu[:, n:].float().reshape(M, n // b, b) @ B1).reshape(M, n)
    if round_u: u = u.to(torch.bfloat16).float()
    h = (g / (1 + torch.exp(-g)) * u).to(torch.bfloat16).float()
    return (h.reshape(M, n // b, b) @ B2).reshape(M, n)


def main():
    for key in ("8B", "32B"):
        n = C.MODELS[key]["n"]
        for v in ("b256", "b128", "b512"):
            st = mod.setup(key, v)
            for M in (1, 8, 64, 255, 256, 300, 2048, 8192):
                gu = B.make_gu(M, n, seed=90000 + M)
                h8, hs = B.empty_h8(M, n), B.empty_hs(M, n)
                mod.run(st, gu, h8, hs); torch.cuda.synchronize()
                e, et, es = B.errors(h8, hs, B.reference(gu, st["U"], st["V"]))
                out = []
                for ru in (False, True):
                    qe, se = B.quant_groups(emul(gu, st, ru))
                    qm = (h8.view(torch.uint8) != qe.view(torch.uint8)).float().mean().item()
                    sd = ((hs.float() - se).abs() / se).max().item()
                    out.append(f"{'u->bf16' if ru else 'declared'}: q-mismatch {100 * qm:6.3f}% scale dev {sd:.2e}")
                print(f"{key} {v} M={M:5d} err {e:.4f}/{et:.4f} s {es:.4f} flag {mod.error_flag(st)} | " + " | ".join(out), flush=True)
                del gu, h8, hs; torch.cuda.empty_cache()
            del st


if __name__ == "__main__":
    main()

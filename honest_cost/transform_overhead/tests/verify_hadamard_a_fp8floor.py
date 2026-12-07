# Separates hadamard_a's own error from FP8 quantisation for biased (uniform [-1, 3)) inputs: kernel error vs the error
# of quantising the exact float32 reference to e4m3 with the same static scale. Valid inputs only.
import torch
from hidden_kernels import common as C, hadamard_a as mod
from hidden_kernels.bench import errors
for key in ("8B", "32B"):
    n = C.MODELS[key]["n"]; st = mod.setup(key, "f4")
    for M in (1, 4, 132, 300):
        g = torch.Generator(device=C.DEV).manual_seed(M)
        gu = (torch.rand(M, 2 * n, device=C.DEV, generator=g) * 4 - 1).to(torch.bfloat16)
        ref = C.reference(gu, st["U"], st["V"]); s = C.static_scale(ref)
        h8 = torch.empty(M, n, device=C.DEV, dtype=C.F8); mod.run(st, gu, h8, s); torch.cuda.synchronize()
        q = (ref / s).clamp(-448, 448).to(C.F8).float() * s
        pre = errors(h8.float() * s, ref); fq = errors(q, ref)
        print(f"{key} M={M}: kernel {pre[0]:.4f}/{pre[1]:.4f}  fp8(exact ref) {fq[0]:.4f}/{fq[1]:.4f}", flush=True)

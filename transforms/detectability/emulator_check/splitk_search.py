"""Which split-K structure reproduces cuBLAS's nvjet splitK + splitKreduce kernels on the Qwen3-4B down_proj (K = 9728)?
Hypothesis family: K cut into S contiguous slices (64-aligned, CUTLASS-style ceil, or equal), each slice one emulator K-walk
to an FP32 partial, partials summed in FP32 in slice order (sequential or pairwise tree); BF16 output = RN of the FP32 sum."""
import math, sys
import numpy as np, torch, torch.nn.functional as F
data, repo_src = sys.argv[1:3]; sys.path.insert(0, repo_src)
from tc_profiles import get_profile
from tc_emulator import TensorCoreEmulator
T, D, FF = 256, 2560, 9728
load = lambda name, shape: np.fromfile(f"{data}/{name}.bin", dtype=np.float32).reshape(shape)
A0, B = load("emu_down_input", (T, FF)), load("down_w", (FF, D))
emu = TensorCoreEmulator(get_profile("H100", "bf16", "fp32"))
w = torch.from_numpy(B.T.copy()).bfloat16().cuda()

def cuts(S, mode):
    if mode == "ceil64": n = math.ceil(FF / (S * 64)) * 64; return [(s * n, min((s + 1) * n, FF)) for s in range(S) if s * n < FF]
    q = FF // 64; b = [round(i * q / S) * 64 for i in range(S + 1)]; return list(zip(b[:-1], b[1:]))   # balanced 64-blocks

for M in [1, 16, 64, 100, 256]:
    A = A0[:M]; a = torch.from_numpy(A).bfloat16().cuda()
    y32 = torch.mm(a, w.T, out_dtype=torch.float32).cpu().numpy(); y16 = F.linear(a, w).float().cpu().numpy()
    best = []
    for mode in ["ceil64", "balanced"]:
        for S in range(2, 17):
            parts = [emu.matmul(np.ascontiguousarray(A[:, s:e]), np.ascontiguousarray(B[s:e])) for s, e in cuts(S, mode)]
            seq = np.zeros_like(parts[0])
            for p in parts: seq = (seq + p).astype(np.float32)
            tree = list(parts)
            while len(tree) > 1: tree = [(tree[i] + tree[i + 1]).astype(np.float32) if i + 1 < len(tree) else tree[i] for i in range(0, len(tree), 2)]
            for red, y in [("seq", seq), ("tree", tree[0])]:
                m32 = (y.view(np.int32) == y32.view(np.int32)).mean()
                m16 = (torch.from_numpy(y).bfloat16().float().numpy() == y16).mean()
                best.append((m32, m16, f"{mode} S={S} {red}"))
    best.sort(reverse=True)
    print(f"M={M:4d}: " + " | ".join(f"{d}: FP32 {m32:.3%} BF16 {m16:.3%}" for m32, m16, d in best[:3]), flush=True)

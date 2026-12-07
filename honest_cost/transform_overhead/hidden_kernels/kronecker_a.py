# Kronecker-of-two-Haar hidden-side transform fused with SiLU * up and FP8 quantisation (see README.md).
# U = P1 (x) Q1, V = P2 (x) Q2 (each factor a dense Haar matrix, applied as a dense BF16 matmul: c = R + C), with a token
# row viewed row-major as X (R x C):  x @ (P (x) Q) = vec(P^T X Q).   8B: R x C = 96 x 128, 32B: 160 x 160.
# Per token: G = P1^T Xg Q1, U = P1^T Xu Q1, H = silu(G) * U, Y = P2^T H Q2, h8 = fp8(Y / s) (saturating at +-448).
# Declared factorisation = the one applied: U = [P1 (R x R), Q1 (C x C)], V = [P2, Q2], each a dense BF16 matmul with
# FP32 accumulation (c = R + C: 224 for 8B, 320 for 32B). SiLU (every dispatched path: k8, g3, r5, r4): FP32
# silu(g) = g / (1 + exp(-g)) with ex2.approx + rcp.approx as baseline v2 (since the 2026-10-28 23:40 rule). The
# non-dispatched comparison variants g6, r3, k32, g32 still use tanh.approx: excluded from results.
#
# Variants (VARIANTS[0] is the best; the others are kept for comparison):
#   kron  best per model and M (see _DISPATCH)
#   k8    8B: g6 with the TMA factor loads, g3's SiLU / S3 order (kronecker_a_k8.py)
#   g3    8B: Gluon g3 snapshot (kronecker_a_g3.py, both warpgroups "ahead")
#   g6    8B: Gluon g6 (kronecker_a_g.py)
#   r5    32B: one persistent CUDA kernel (wgmma, TMA), groups of 3 SMs with roles g / u / y, every GEMM chained in
#         registers (no intermediate through SMEM); u forms H^T, y copies it in as a ready SMEM image (kronecker_a_r5.py)
#   r4    32B: one persistent CUDA kernel (wgmma, TMA), groups of 4 SMs with roles g / u / y0 / y1 exchanging G, U
#         through an L2-resident ring (kronecker_a_r4.py)
#   r3    32B: the same with groups of 3 SMs (g / u / y), kronecker_a_r3.py; SiLU tanh.approx.f32 unless KA_SILU=1
#   k32   32B: two kernels (S1 + S2 + SiLU -> H BF16 scratch; S3 + S4 + FP8), kronecker_a_k32.py
#   g32   32B: predecessor's single-CTA Gluon kernel (kronecker_a_g32.py), slow (spills, serialised factor streaming)
import torch
from hidden_kernels import common as CM

VARIANTS = ["kron", "k8", "g3", "g6", "r5", "r4", "r3", "k32", "g32"]
# measured (results/kronecker_a.jsonl, job 2593): k8 is faster at M <= 2048, g3 at M = 8192
_DISPATCH = {"8B": [(2048, "k8"), (1 << 40, "g3")], "32B": [(14, "r5"), (128, "r4"), (1 << 40, "r5")]}
# 32B r5 at M <= 14 runs its split (decode) mode: 9 one-warpgroup CTAs per token (kronecker_a_r5.run, split_max = 14)


def _impl(name):
    if name == "k8":
        from hidden_kernels import kronecker_a_k8 as m
    elif name == "g3":
        from hidden_kernels import kronecker_a_g3 as m
    elif name == "g6":
        from hidden_kernels import kronecker_a_g as m
    elif name == "k32":
        from hidden_kernels import kronecker_a_k32 as m
    elif name == "g32":
        from hidden_kernels import kronecker_a_g32 as m
    elif name == "r3":
        from hidden_kernels import kronecker_a_r3 as m
    elif name == "r4":
        from hidden_kernels import kronecker_a_r4 as m
    elif name == "r5":
        from hidden_kernels import kronecker_a_r5 as m
    else:
        raise ValueError(name)
    return m


_MODEL_OF = {"k8": "8B", "g3": "8B", "g6": "8B", "k32": "32B", "g32": "32B", "r3": "32B", "r4": "32B", "r5": "32B"}


def _setup_one(key, name):
    if _MODEL_OF.get(name, key) != key:
        raise ValueError(f"kronecker_a: variant {name} is for {_MODEL_OF[name]}, not {key}")
    m = _impl(name)
    st = m.setup(key, "kron")
    if name == "g3":
        st["ah"] = (1, 1)
        st["abl"] = 0
    st["impl"] = m
    st["impl_name"] = name
    st["n"] = CM.MODELS[key]["n"]
    return st


def setup(key, variant):
    if variant != "kron":
        return _setup_one(key, variant)
    # "kron": per-M dispatch between measured kernels, [(M_max, impl), ...] (first entry whose M_max >= M)
    st = dict(n=CM.MODELS[key]["n"], disp=[(mx, _setup_one(key, name)) for mx, name in _DISPATCH[key]])
    st0 = st["disp"][0][1]
    st.update(U=st0["U"], V=st0["V"], per_token=st0["per_token"])
    return st


def _pick(st, M):
    if "disp" not in st:
        return st
    for mx, sub in st["disp"]:
        if M <= mx:
            return sub
    return st["disp"][-1][1]


def _check(st, gu, h8, s):
    # host-side checks: a bad buffer raises here instead of faulting on the GPU (TMA descriptors need 16-byte aligned
    # bases and 16-byte multiple row pitches; the kernels assume contiguous [M, 2n] / [M, n] row-major buffers)
    n = st["n"]
    if not (isinstance(gu, torch.Tensor) and isinstance(h8, torch.Tensor) and isinstance(s, torch.Tensor)):
        raise TypeError("kronecker_a: gu, h8, s must be tensors")
    if not (gu.is_cuda and h8.is_cuda and s.is_cuda):
        raise ValueError("kronecker_a: gu, h8, s must be CUDA tensors")
    if not (gu.device == h8.device == s.device):
        raise ValueError("kronecker_a: gu, h8, s must be on the same device")
    if gu.dtype != torch.bfloat16 or gu.dim() != 2 or gu.shape[1] != 2 * n or gu.shape[0] < 1:
        raise ValueError(f"kronecker_a: gu must be [M >= 1, {2 * n}] bfloat16, got {tuple(gu.shape)} {gu.dtype}")
    M = gu.shape[0]
    if h8.dtype != torch.float8_e4m3fn or tuple(h8.shape) != (M, n):
        raise ValueError(f"kronecker_a: h8 must be [{M}, {n}] float8_e4m3fn, got {tuple(h8.shape)} {h8.dtype}")
    if s.dtype != torch.float32 or s.numel() != 1:
        raise ValueError("kronecker_a: s must be a 1-element float32 tensor")
    if not (gu.is_contiguous() and h8.is_contiguous() and s.is_contiguous()):
        raise ValueError("kronecker_a: gu, h8, s must be contiguous")
    if gu.data_ptr() % 16 or h8.data_ptr() % 16 or s.data_ptr() % 4:
        raise ValueError("kronecker_a: gu and h8 must be 16-byte aligned, s 4-byte aligned")
    if M * 2 * n >= 2 ** 40:
        raise ValueError("kronecker_a: M too large")


def run(st, gu, h8, s):
    _check(st, gu, h8, s)
    sub = _pick(st, gu.shape[0])
    sub["impl"].run(sub, gu, h8, s)

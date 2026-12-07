# bfp8_kronecker_a: Kronecker-of-two-Haar hidden-side transform fused with SiLU * up and the block-scaled (1 x 128)
# FP8 quantisation of h (README.md). Port of kronecker_a.py (per-tensor FP8) to the block format.
# U = P1 (x) Q1, V = P2 (x) Q2 (each factor a dense Haar matrix, applied as a dense BF16 matmul with FP32 accumulation:
# c = R + C), a token row viewed row-major as X (R x C): x @ (P (x) Q) = vec(P^T X Q). 8B: R x C = 96 x 128 (c = 224),
# 32B: 160 x 160 (c = 320). Per token: G = P1^T Xg Q1, U = P1^T Xu Q1, H = silu(G) * U (FP32 silu with ex2.approx +
# rcp.approx as baseline v2), Y = P2^T H Q2, then per 128-group of y: s = max(amax, 1e-10) / 448, h8 = e4m3(y / s)
# (saturating), scales token-major at hs[g * ld + t].
#
# VARIANTS[0] = "kron": the best kernel per model and M (_DISPATCH). Sub-kernels (also selectable as variants for
# development; each is brought up separately):
#   r5   32B: persistent CUDA kernel, roles g / u / y per group of 3 SMs (decode: 9 one-warpgroup CTAs per group)
#   r4   32B: persistent CUDA kernel, roles g / u / y0 / y1 per group of 4 SMs (M = 15..256)
#   k8s  8B: synchronous Gluon kernel (no mbarrier, no TMA, no spin wait), one 8-warp CTA per token stream
#   k8b  8B: k8s with cp.async operand loads, batched async wgmma, S1(t + 1) under the epilogue of t, no wgmma
#        serialisation (ptxas C7512 avoided)
#   c9   8B: CUDA, TMA + bounded mbarrier waits; split mode (both warpgroups on one token, decode) / ping-pong (each
#        warpgroup owns whole tokens, prefill); c9s / c9p force one mode (development)
import torch
from hidden_kernels import common as CM

VARIANTS = ["kron"]
GROUP = 128
_DISPATCH = {"8B": [(1 << 40, "c9")], "32B": [(14, "r5"), (256, "r4"), (1 << 40, "r5")]}
_MODEL_OF = {"r5": "32B", "r4": "32B", "k8s": "8B", "k8b": "8B", "c9": "8B", "c9s": "8B", "c9p": "8B", "c9x": "8B", "c9s00": "8B", "c9s10": "8B", "c9s01": "8B"}


def _impl(name):
    if name == "r5":
        from hidden_kernels import bfp8_kronecker_a_r5 as m
    elif name == "r4":
        from hidden_kernels import bfp8_kronecker_a_r4 as m
    elif name == "k8s":
        from hidden_kernels import bfp8_kronecker_a_k8s as m
    elif name == "k8b":
        from hidden_kernels import bfp8_kronecker_a_k8b as m
    elif name.startswith("c9"):
        from hidden_kernels import bfp8_kronecker_a_c9 as m
    else:
        raise ValueError(f"bfp8_kronecker_a: unknown kernel {name}")
    return m


def _setup_one(key, name):
    if _MODEL_OF.get(name) != key:
        raise ValueError(f"bfp8_kronecker_a: kernel {name} is for {_MODEL_OF.get(name)}, not {key}")
    m = _impl(name)
    st = m.setup(key, name if name.startswith("c9") else "kron")
    st["impl"] = m
    st["impl_name"] = name
    st["n"] = CM.MODELS[key]["n"]
    return st


def setup(key, variant):
    if variant != "kron":
        st = _setup_one(key, variant)
        st["disp"] = [(1 << 40, st)]
        return st
    if key not in _DISPATCH:
        raise ValueError(f"bfp8_kronecker_a: no kernel for {key} yet")
    subs = {name: _setup_one(key, name) for name in dict.fromkeys(n for _, n in _DISPATCH[key])}   # one state per kernel
    disp = [(mx, subs[name]) for mx, name in _DISPATCH[key]]
    st0 = disp[0][1]
    return dict(n=CM.MODELS[key]["n"], disp=disp, U=st0["U"], V=st0["V"], per_token=st0["per_token"])


def _pick(st, M):
    for mx, sub in st["disp"]:
        if M <= mx:
            return sub
    return st["disp"][-1][1]


def _check(st, gu, h8, hs):
    # host-side checks: a bad buffer raises here instead of faulting on the GPU. Returns hs_ext, the number of FP32
    # elements past hs.data_ptr() the kernel may touch: (n / 128 - 1) * ld + M (element (t, g) at g * ld + t).
    n = st["n"]
    if not all(isinstance(x, torch.Tensor) for x in (gu, h8, hs)):
        raise TypeError("bfp8_kronecker_a: gu, h8, hs must be tensors")
    if not (gu.is_cuda and h8.is_cuda and hs.is_cuda and gu.device == h8.device == hs.device):
        raise ValueError("bfp8_kronecker_a: gu, h8, hs must be CUDA tensors on one device")
    if gu.dtype != torch.bfloat16 or gu.dim() != 2 or gu.shape[1] != 2 * n or gu.shape[0] < 1:
        raise ValueError(f"bfp8_kronecker_a: gu must be [M >= 1, {2 * n}] bfloat16, got {tuple(gu.shape)} {gu.dtype}")
    M = gu.shape[0]
    if h8.dtype != torch.float8_e4m3fn or tuple(h8.shape) != (M, n):
        raise ValueError(f"bfp8_kronecker_a: h8 must be [{M}, {n}] float8_e4m3fn, got {tuple(h8.shape)} {h8.dtype}")
    if not (gu.is_contiguous() and h8.is_contiguous()):
        raise ValueError("bfp8_kronecker_a: gu and h8 must be contiguous")
    if gu.data_ptr() % 16 or h8.data_ptr() % 16:
        raise ValueError("bfp8_kronecker_a: gu and h8 must be 16-byte aligned")
    ng = n // GROUP
    if hs.dtype != torch.float32 or hs.dim() != 2 or tuple(hs.shape) != (M, ng):
        raise ValueError(f"bfp8_kronecker_a: hs must be ({M}, {ng}) float32, got {tuple(hs.shape)} {hs.dtype}")
    if hs.stride(0) != 1 or hs.stride(1) < M:
        raise ValueError(f"bfp8_kronecker_a: hs strides must be (1, ld >= M), got {hs.stride()}")
    ld = hs.stride(1)
    if ld >= 2 ** 31 or hs.data_ptr() % 4:
        raise ValueError("bfp8_kronecker_a: hs ld too large or hs not 4-byte aligned")
    hs_ext = (ng - 1) * ld + M
    avail = hs.untyped_storage().nbytes() // 4 - hs.storage_offset()
    if hs_ext > avail:
        raise ValueError(f"bfp8_kronecker_a: hs storage holds {avail} floats past its start, the layout needs {hs_ext}")
    if M * 2 * n >= 2 ** 40:
        raise ValueError("bfp8_kronecker_a: M too large")
    return hs_ext


def run(st, gu, h8, hs):
    hs_ext = _check(st, gu, h8, hs)
    sub = _pick(st, gu.shape[0])
    sub["impl"].run(sub, gu, h8, hs, hs_ext)


def error_flag(st):
    # True if any bounded wait of any sub-kernel timed out (sticky error words; read after the kernels finished)
    return any(bool(sub["err"].any().item()) for _, sub in st["disp"] if "err" in sub)

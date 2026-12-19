# bfp8v1_blockhaar_a (protocol v1, 2026-12-07): block-diagonal Haar b = 32, decode only (M <= 64), protocol v1:
# U_gate = blockdiag(B1g), U_up = blockdiag(B1u) (independent), V = blockdiag(B2), B1g = haar(32, 42) (bfp8_blockhaar_a's
# B1), B1u = haar(32, 62), B2 = haar(32, 52) (its B2). The kernel is bfp8_blockhaar_a's kernel E (kE, the path its default
# dispatch takes for b = 32 at every decode M on both models: ke = 2^30 for 32B, 2048 for 8B) with the up GEMM reading B1u
# (bfp8v1_blockhaar_a_kernel.cu). Same 1 x 128 output stage, same SiLU (__expf / __fdividef, fast math), same launch shape.
import os
import torch
from hidden_kernels import common as C

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.join(HERE, "build", "bfp8v1_blockhaar_a")
SRC = "bfp8v1_blockhaar_a_kernel.cu"
VARIANTS = ["b32"]
MMAX = 64
_CPP = ("#include <torch/extension.h>\n"
        "void decode_small_v1(torch::Tensor gu, torch::Tensor b1f, torch::Tensor b1uf, torch::Tensor b2f, torch::Tensor h8, "
        "torch::Tensor hs, int64_t b, int64_t chk, torch::Tensor err);\n")
_ext = {}


def ext():
    if "e" not in _ext:
        from torch.utils.cpp_extension import load_inline
        os.makedirs(BUILD, exist_ok=True)
        src = open(os.path.join(HERE, SRC)).read()
        _ext["e"] = load_inline(name="bfp8v1_blockhaar_a_ext", cpp_sources=[_CPP], cuda_sources=[src],
                                functions=["decode_small_v1"], build_directory=BUILD, verbose=False,
                                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20",
                                                   "--use_fast_math", "-lineinfo", "-Xptxas=-v"],    # as bfp8_blockhaar_a
                                extra_ldflags=[])
    return _ext["e"]


def build_objects():
    ext()
    return [os.path.join(BUILD, "cuda.cuda.o")]


def frag_b(Bt):
    # (copied from bfp8_blockhaar_a_cuda.frag_b) B^T (N x K, bf16) -> mma.sync m16n8k16 B fragments:
    # [kk][nn][lane][2 x u32], n = 8 nn + lane/4, k = 16 kk + 2 (lane%4)
    b = Bt.shape[0]
    x = Bt.reshape(b // 8, 8, b // 16, 2, 4, 2)            # (nn, r, kk, h, q, e): n = 8 nn + r, k = 16 kk + 8 h + 2 q + e
    return x.permute(2, 0, 1, 4, 3, 5).contiguous()         # (kk, nn, r, q, h, e) -> lane = 4 r + q, words h


def setup(key, variant):
    if variant not in VARIANTS: raise ValueError(f"bfp8v1_blockhaar_a: unknown variant {variant}")
    b = 32
    B1g, B1u, B2 = C.haar(b, 10 + b), C.haar(b, 30 + b), C.haar(b, 20 + b)
    bt = lambda B: B.t().contiguous().to(torch.bfloat16)
    st = dict(U=("block", B1g), V=("block", B2), per_token=False, b=b, n=C.MODELS[key]["n"],
              T1f=frag_b(bt(B1g)), T1uf=frag_b(bt(B1u)), T2f=frag_b(bt(B2)),
              Ug=[("spec", ("block", B1g))], Uu=[("spec", ("block", B1u))], Vs=[("spec", ("block", B2))],
              protocol="v1", signs=False, mmax=MMAX,
              err=torch.zeros(1, dtype=torch.int32, device=C.DEV))
    ext()
    return st


def reference(st, gu):
    from hidden_kernels import v1_reference as R
    return R.reference(gu, st)


def error_flag(st):
    return bool(st["err"].item() != 0)


def check_args(st, gu, h8, hs):
    # host-side guards (as bfp8_blockhaar_a.check_args, plus the decode range): raise instead of launching
    if not (isinstance(gu, torch.Tensor) and isinstance(h8, torch.Tensor) and isinstance(hs, torch.Tensor)):
        raise TypeError("gu, h8, hs must be tensors")
    if not (gu.is_cuda and h8.is_cuda and hs.is_cuda) or not (gu.device == h8.device == hs.device):
        raise ValueError("gu, h8, hs must be on the same CUDA device")
    if gu.dtype != torch.bfloat16 or h8.dtype != torch.float8_e4m3fn or hs.dtype != torch.float32:
        raise TypeError(f"dtypes: gu {gu.dtype} (bf16), h8 {h8.dtype} (float8_e4m3fn), hs {hs.dtype} (float32)")
    if gu.dim() != 2 or h8.dim() != 2 or hs.dim() != 2:
        raise ValueError("gu must be M x 2n, h8 M x n, hs (M, n/128)")
    M, n = h8.shape
    b = st["b"]
    if not 1 <= M <= MMAX: raise ValueError(f"bfp8v1_blockhaar_a: decode only, 1 <= M <= {MMAX}")
    if gu.shape[0] != M or gu.shape[1] != 2 * n or n != st["n"] or n % b or n % 128:
        raise ValueError(f"shapes: gu {tuple(gu.shape)}, h8 {tuple(h8.shape)}, n expected {st['n']}")
    if not (gu.is_contiguous() and h8.is_contiguous()):
        raise ValueError("gu and h8 must be contiguous")
    if gu.data_ptr() % 16 or h8.data_ptr() % 16:
        raise ValueError("gu and h8 must be 16-byte aligned")
    G = n // 128
    if tuple(hs.shape) != (M, G) or hs.stride(0) != 1 or hs.stride(1) < M:
        raise ValueError(f"hs must be (M, n/128) = ({M}, {G}) with strides (1, ld >= M), got {tuple(hs.shape)} {hs.stride()}")
    ld = hs.stride(1)
    if (G - 1) * ld + M >= 2 ** 31:
        raise ValueError("hs too large for 32-bit indexing")
    if hs.untyped_storage().nbytes() < (hs.storage_offset() + (G - 1) * ld + M) * 4 or hs.data_ptr() % 4:
        raise ValueError("hs storage too small or misaligned")
    for k in ("T1f", "T1uf", "T2f"):
        t = st[k]
        if t.device != gu.device or not t.is_contiguous() or t.numel() != b * b or t.data_ptr() % 16:
            raise ValueError(f"fragment tensor {k} invalid")


def run(st, gu, h8, hs):
    check_args(st, gu, h8, hs)
    ext().decode_small_v1(gu, st["T1f"], st["T1uf"], st["T2f"], h8, hs, st["b"], 0, st["err"])

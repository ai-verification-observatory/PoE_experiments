# Block-diagonal Haar hidden-side transform (blockhaar_a): U = blockdiag(B1), V = blockdiag(B2), B1 = haar(b, 10 + b),
# B2 = haar(b, 20 + b). Every (token, block) pair is one row of a GEMM (M*n/b) x b x b; row (t, j) of gate starts at
# gu[t, j*b], of up at gu[t, n + j*b], of the output at h8[t, j*b]. The kernels address these rows through TMA tensor
# maps over the 4-D view (b, n/b, gate|up, M) of gu and the 3-D view (b, n/b, M) of h8, with boxes of R_box rows of
# T_box tokens (R_box * T_box = rows per tile), so no tile wastes HBM traffic.
# Every factor is applied as a dense BF16 b x b matmul with FP32 accumulation (tensor cores): c = b, as declared.
#   b <= 128   kernel A (CUDA, sm_90a): fused, persistent, B1^T and B2^T resident in SMEM, TMA producer warpgroup,
#              2 consumer warpgroups (wgmma), H stays in registers as the A operand of the V GEMM, FP8 via TMA store.
#   b = 256    M >= 256: kernel F (blockhaar_a_kf, CUDA): one fused persistent kernel, B1 resident, X streamed once, B2
#              streamed once per 128-row tile; U = up @ B1 is rounded to BF16 (a BF16 GEMM output) and held in registers
#              while G = gate @ B1 accumulates; H = silu(G) * U (FP32, rounded to BF16) stays in registers as the A operand of
#              H @ B2; SiLU via ex2 + rcp (silu_f); software-pipelined epilogues (version 2).
#              M < 256: B-stationary split (CUDA): K1 keeps a 128-column slice of B1 resident and streams X (gate, up) to
#              produce H = silu(gate @ B1) * (up @ B1) in BF16; K2 keeps a slice of B2 and streams H, FP8 out.
#   b >= 512   split GEMMs (CUDA): K1 dual GEMM (128 x 128 tiles, G and U accumulators) -> H BF16; K2 GEMM
#              (128 x 256 tiles) -> FP8. Persistent, TMA 4-stage pipeline, 2 cooperative consumer warpgroups.
#              (b = 512 small M uses the B-stationary split.)
# H (b >= 256) goes through a BF16 scratch buffer kept per M in the setup dict (re-written by every call).
# FINAL dispatch (tag "final", 2026-10-28 23:0x, all checks pass), see run():
#   b = 32: kE (mma.sync, no smem) for M <= 2048, kernel A (sub 1, 6 stages) above.
#   b = 64: kernel A (sub 1, 6 stages) for M <= 512, (sub 2, 4 stages) above.   b = 128: kernel A (sub 1, 4 stages).
#   b = 256: kD (M = 1), B-stationary slice split (2 <= M < 256), kernel F v2 (M >= 256).
#   b = 512: kD (M = 1), slice split (M <= 512), split GEMMs (M > 512).   b = 1024: kD (M = 1), split GEMMs (M >= 2).
# SiLU (since 23:40, FP32-accurate rule): silu(g) = g / (1 + exp(-g)) via __expf / __fdividef (ex2.approx + div.approx,
# FP32) on EVERY path: SILU_DEFAULT = "e" in blockhaar_a_cuda.py, and kernel F uses the same silu_f (blockhaar_a_kf.ext
# follows the same switch). BHA_SILU=t selects the old tanh.approx builds (not default, excluded from final results).
# Not dispatched (tested, slower): kG3 / Triton / fused_256 / fused3_256 (explore), kP / kQ
# (blockhaar_a_kp.py), kR (blockhaar_a_kr.py; its last edit never compiled), kF v0/v1/v3/v4 and kW (blockhaar_a_kf.py).
import torch
from hidden_kernels import common as C
from hidden_kernels import blockhaar_a_cuda as K
from hidden_kernels import blockhaar_a_kf as KF

VARIANTS = ["b32", "b64", "b128", "b256", "b512", "b1024"]


def setup(key, variant):
    b = int(variant[1:])
    B1, B2 = C.haar(b, 10 + b), C.haar(b, 20 + b)                       # U = blockdiag(B1), V = blockdiag(B2)
    st = dict(U=("block", B1), V=("block", B2), per_token=False, b=b, n=C.MODELS[key]["n"],
              # B^T in BF16 (row = output column, K contiguous): the K-major wgmma B operand
              T1t=B1.t().contiguous().to(torch.bfloat16), T2t=B2.t().contiguous().to(torch.bfloat16),
              scratch={})
    st["T1f"] = K.frag_b(st["T1t"]); st["T2f"] = K.frag_b(st["T2t"])      # mma.sync fragment order (decode paths)
    st["noerr"] = torch.zeros(1, dtype=torch.int32, device=C.DEV)         # error-flag slot (unused by unchecked kernels)
    K.ext()                                                               # build / load the extension
    if b == 256:
        KF.ext(); st["kferr"] = torch.zeros(1, dtype=torch.int32, device=C.DEV)   # kernel F timeout flag (stays 0)
    return st


def pick_box(M, nb, rows):
    # (R_box, T_box), R_box * T_box = rows: tile = R_box consecutive blocks of T_box consecutive tokens. Minimise the
    # zero-filled (out-of-range) rows; ties -> larger R_box (longer contiguous runs)
    best = None
    r = 1
    while r <= min(rows, 256):
        t = rows // r
        if r * t == rows and t <= 256:
            waste = (-(-nb // r) * r) * (-(-M // t) * t)
            key = (waste, -r)
            if best is None or key < best[0]: best = (key, r, t)
        r *= 2
    return best[1], best[2]


def _scratch(st, M, n):
    t = st["scratch"].get(M)
    if t is None:
        t = torch.empty(M, n, device=C.DEV, dtype=torch.bfloat16); st["scratch"][M] = t
    return t


KF_MIN_M = 256                                                            # b = 256: kernel F from this M on
DECODE_M = 1                                                              # b >= 256: kD (mma.sync) decode path up to this M
KE_MAX_M = 2048                                                           # b = 32: kE up to this M, kernel A above
_CFG_A = {32: ((1, 6), (1, 6)), 64: ((1, 6), (2, 4)), 128: ((1, 4), (1, 4))}   # (sub, stages): small M, large M


def check_args(st, gu, h8, s):
    # host-side guards: every kernel below indexes gu / h8 by these shapes and uses 16-byte vector or TMA accesses, so
    # anything unexpected raises here instead of launching (a device fault drains the whole node)
    if not (isinstance(gu, torch.Tensor) and isinstance(h8, torch.Tensor) and isinstance(s, torch.Tensor)):
        raise TypeError("gu, h8, s must be tensors")
    if not (gu.is_cuda and h8.is_cuda and s.is_cuda) or not (gu.device == h8.device == s.device):
        raise ValueError("gu, h8, s must be on the same CUDA device")
    if gu.dtype != torch.bfloat16 or h8.dtype != torch.float8_e4m3fn or s.dtype != torch.float32:
        raise TypeError(f"dtypes: gu {gu.dtype} (bf16), h8 {h8.dtype} (float8_e4m3fn), s {s.dtype} (float32)")
    if gu.dim() != 2 or h8.dim() != 2 or s.numel() != 1:
        raise ValueError("gu must be M x 2n, h8 M x n, s one element")
    M, n = h8.shape
    if M < 1 or gu.shape[0] != M or gu.shape[1] != 2 * n or n != st["n"]:
        raise ValueError(f"shapes: gu {tuple(gu.shape)}, h8 {tuple(h8.shape)}, n expected {st['n']}")
    if M * (n // st["b"]) >= 2 ** 31:
        raise ValueError("M too large for 32-bit (token, block) row indexing")
    if not (gu.is_contiguous() and h8.is_contiguous() and s.is_contiguous()):
        raise ValueError("gu, h8, s must be contiguous")
    if gu.data_ptr() % 16 or h8.data_ptr() % 16 or s.data_ptr() % 4:
        raise ValueError("gu and h8 must be 16-byte aligned (s 4-byte)")


def run(st, gu, h8, s):
    check_args(st, gu, h8, s)
    M, n = h8.shape; b = st["b"]; nb = n // b
    ext = K.ext()
    if b == 32 and M <= KE_MAX_M:
        ext.decode_small(gu, st["T1f"], st["T2f"], h8, s, b)              # kE: register-resident mma.sync, no smem
    elif b <= 128:
        sub, stages = _CFG_A[b][0 if M <= 512 else 1]
        R, T = pick_box(M, nb, 64 * sub)
        ext.fused_small(gu, h8, s, st["T1t"], st["T2t"], b, sub, stages, R, T, 0)
    elif b == 256 and M >= KF_MIN_M:
        KF.run_kf(st, gu, h8, s, 0, 2)                                    # fused, software-pipelined (version 2)
    elif M <= DECODE_M:
        hb = _scratch(st, M, n)                                           # kD: mma.sync, K split over 8 warps
        ext.decode_k1(gu, st["T1f"], hb, s, M, n, b, 1, 0, st["noerr"])
        ext.decode_k2(hb, st["T2f"], h8, s, M, n, b, 1, 0, st["noerr"])
    elif b == 256 or (b == 512 and M <= 512):
        R, T = pick_box(M, nb, 64)
        hb = _scratch(st, M, n)
        ext.slice_k1(gu, st["T1t"], hb, s, M, n, b, R, T)
        ext.slice_k2(hb, st["T2t"], h8, s, M, n, b, R, T)
    else:
        R, T = pick_box(M, nb, 128)
        hb = _scratch(st, M, n)
        ext.gemm_k1(gu, st["T1t"], hb, s, M, n, b, 4, 0, R, T, 0)
        ext.gemm_k2(hb, st["T2t"], h8, s, M, n, b, 4, 0, R, T, 0)

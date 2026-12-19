# Hadamard hidden-side transform, per-token design (one program holds a whole token), Triton.
# U = V = H_n (normalised Hadamard), applied as a Kronecker product of normalised Hadamard factors:
#   8B : n = 12288 = 12 * 32 * 32   -> [H12 (Paley I, q=11), H32, H32]          (c = 76)
#   32B: n = 25600 = 100 * 16 * 16  -> [H100 (Paley II, q=49), H16, H16]        (c = 132)
# Factors are applied as +-1 sign matrices on BF16 tensor cores (exact), the normalisation 1/sqrt(n) in FP32.
#
# Variants:
#   g1: Gluon (Triton's explicit-layout dialect), mma.sync. Per token: phase 1 applies the Sylvester part of U to each
#       (32 x 32) tile of gate and up in registers (one warp per tile; F^T D G as two mma steps, the accumulator of one
#       step is the B operand of the transposed tile for the next, so no data movement), tiles go to shared memory;
#       phase 2 contracts the odd axis (H12) per position slab, SiLU * up, contracts the odd axis of V, back to shared
#       memory; phase 3 applies the Sylvester part of V per tile in registers, FP8, store.
#   t1: plain Triton, whole token as one tensor, dense factor dots with reshape / permute between axes.
import math, os
import torch, triton, triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.ampere import mma_v2, async_copy
from triton.experimental.gluon.language.nvidia.hopper import warpgroup_mma, fence_async_shared
from hidden_kernels import common as C

# Final (2026-10-28 23:00): the default variant list is f4 only, the measured and checked kernels (see "final variants"
# below). f3 (8B g2, c = 76; 32B identical to f4; last checked 15:27, 3x slower than f4) and t1 (plain
# Triton, never run on the GPU) stay selectable only by name (--variants f3 / t1) and are not part of the final numbers;
# t1 must get a small-M --check-only run before anything else.
VARIANTS = ["f4"]


# ---------------- Hadamard matrices ----------------
def conference_50():
    # symmetric conference matrix S of order 50 (zero diagonal, +-1 elsewhere, S S^T = 49 I) from the quadratic character
    # of GF(49) = GF(7)[i]/(i^2 + 1) (x^2 + 1 is irreducible over GF(7) since 7 = 3 mod 4); float64 on the CPU
    p = 7
    els = [(a, b) for b in range(p) for a in range(p)]
    sq = {((a * a - b * b) % p, (2 * a * b) % p) for (a, b) in els if (a, b) != (0, 0)}
    chi = lambda e: 0 if e == (0, 0) else (1 if e in sq else -1)
    q = p * p
    Q = torch.tensor([[chi(((x[0] - y[0]) % p, (x[1] - y[1]) % p)) for y in els] for x in els], dtype=torch.float64)
    S = torch.zeros(q + 1, q + 1, dtype=torch.float64); S[0, 1:] = 1; S[1:, 0] = 1; S[1:, 1:] = Q
    assert torch.equal(S, S.T) and torch.equal(S @ S.T, q * torch.eye(q + 1, dtype=torch.float64))
    return S


def paley2_49():
    # normalised Paley type II Hadamard matrix of order 2 (q + 1) = 100, q = 49 = 1 mod 4:
    # H = S (x) P + I (x) R with P = [[1,1],[1,-1]], R = [[1,-1],[-1,-1]], S the conference matrix above. float64.
    # (Applied as: with x[2p + r] -> X_r[p], U = X_0 + X_1, V = X_0 - X_1:  y[2q] = (S U)[q] + V[q],
    #  y[2q + 1] = (S V)[q] - U[q]; the kernel uses exactly this, i.e. two 50-point contractions plus 2-point butterflies.)
    S = conference_50()
    P = torch.tensor([[1., 1.], [1., -1.]], dtype=torch.float64); R = torch.tensor([[1., -1.], [-1., -1.]], dtype=torch.float64)
    H = torch.kron(S, P) + torch.kron(torch.eye(50, dtype=torch.float64), R)
    assert torch.equal(H @ H.T, 100 * torch.eye(100, dtype=torch.float64)), "H100 is not Hadamard"
    return (H / 10).to(C.DEV).contiguous()


def odd_factor(m):
    return C.paley1(11) if m == 12 else paley2_49() if m == 100 else None


def sign_matrix(F):
    # +-1 sign matrix (float64, on F's device) of a normalised Hadamard factor
    m = F.shape[0]
    S = torch.round(F * math.sqrt(m))
    assert torch.equal(S.abs(), torch.ones_like(S))
    return S


def pad(S, p):
    Z = torch.zeros(p, p, dtype=S.dtype, device=S.device); Z[:S.shape[0], :S.shape[1]] = S
    return Z


def signs(F, p=None):
    S = sign_matrix(F)
    return (pad(S, p) if p else S).to(torch.bfloat16).contiguous()


# ================= g1: Gluon, mma.sync =================
def _perm32():
    # k_mma (index seen by the mma, bits b4 b3 q1 q0 e) -> memory position 8 q + 4 b4 + 2 b3 + e: each thread's 8 K values
    # of a row are 8 consecutive memory elements (one 16-byte load / 8-byte FP8 store)
    return [8 * ((k >> 1) & 3) + 4 * ((k >> 4) & 1) + 2 * ((k >> 3) & 1) + (k & 1) for k in range(32)]


@gluon.jit
def _idx3(D0: gl.constexpr, D1: gl.constexpr, D2: gl.constexpr, L: gl.constexpr):
    i0 = gl.arange(0, D0, layout=gl.SliceLayout(1, gl.SliceLayout(2, L)))
    i1 = gl.arange(0, D1, layout=gl.SliceLayout(0, gl.SliceLayout(2, L)))
    i2 = gl.arange(0, D2, layout=gl.SliceLayout(0, gl.SliceLayout(1, L)))
    return (gl.expand_dims(gl.expand_dims(i0, 1), 2), gl.expand_dims(gl.expand_dims(i1, 0), 2),
            gl.expand_dims(gl.expand_dims(i2, 0), 1))


@gluon.jit
def _idx4(D0: gl.constexpr, D1: gl.constexpr, D2: gl.constexpr, D3: gl.constexpr, L: gl.constexpr):
    i0 = gl.arange(0, D0, layout=gl.SliceLayout(1, gl.SliceLayout(2, gl.SliceLayout(3, L))))
    i1 = gl.arange(0, D1, layout=gl.SliceLayout(0, gl.SliceLayout(2, gl.SliceLayout(3, L))))
    i2 = gl.arange(0, D2, layout=gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(3, L))))
    i3 = gl.arange(0, D3, layout=gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(2, L))))
    return (gl.expand_dims(gl.expand_dims(gl.expand_dims(i0, 1), 2), 3),
            gl.expand_dims(gl.expand_dims(gl.expand_dims(i1, 0), 2), 3),
            gl.expand_dims(gl.expand_dims(gl.expand_dims(i2, 0), 1), 3),
            gl.expand_dims(gl.expand_dims(gl.expand_dims(i3, 0), 1), 2))


@gluon.jit
def _load_fac(ptr, W: gl.constexpr, R: gl.constexpr, K: gl.constexpr, L: gl.constexpr):
    # R x K bf16 matrix (row-major at ptr), broadcast to every warp: [W, R, K] in layout L
    i0, i1, i2 = _idx3(W, R, K, L)
    return gl.load(ptr + i0 * 0 + i1 * K + i2)


@gluon.jit
def _sylv_in(x, A1, A2, MMA: gl.constexpr, OPB: gl.constexpr, W: gl.constexpr):
    # x: [W, 32 (j), 32 (k_mem)] bf16 tiles (blocked, 8 consecutive k per thread) -> A2 . X . A1^T as [W, 32 (b), 32 (c)] fp32
    x = gl.reshape(x, [W, 32, 4, 2, 2, 2])
    x = gl.permute(x, [0, 3, 4, 2, 5, 1])
    x = gl.convert_layout(gl.reshape(x, [W, 32, 32]), OPB, assert_trivial=True)          # [W, k_mma, j]
    e1 = mma_v2(A1, x, gl.zeros([W, 32, 32], gl.float32, MMA))                            # [W, c, j]
    e1 = gl.convert_layout(gl.permute(e1.to(gl.bfloat16), [0, 2, 1]), OPB, assert_trivial=True)
    return mma_v2(A2, e1, gl.zeros([W, 32, 32], gl.float32, MMA))                         # [W, b, c]


@gluon.jit
def _k8b(gu_ptr, h_ptr, s_ptr, fac_ptr, n, g_scale, o_scale, W: gl.constexpr, P: gl.constexpr):
    m = gl.program_id(0).to(gl.int64)
    MMA: gl.constexpr = gl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[W, 1, 1], instr_shape=[1, 16, 8])
    OPA: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=MMA, k_width=2)
    OPB: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=MMA, k_width=2)
    BLK: gl.constexpr = gl.BlockedLayout(size_per_thread=[1, 1, 8], threads_per_warp=[1, 8, 4], warps_per_cta=[W, 1, 1],
                                         order=[2, 1, 0])
    # [i, b, c] bf16 with an XOR swizzle: 16-byte bank group = (c3^b1^i0, c4^b2^i1, b0^i2), conflict-free for 8 consecutive
    # b rows (tile phases, ldmatrix / stmatrix) and for 8 consecutive i rows (slab phase)
    SHL: gl.constexpr = gl.SharedLinearLayout(offset_bases=[[0, 0, 1], [0, 0, 2], [0, 0, 4], [0, 0, 8], [0, 0, 16], [0, 1, 0],
                                                            [0, 2, 8], [0, 4, 16], [0, 8, 0], [0, 16, 0], [1, 0, 8],
                                                            [2, 0, 16], [4, 1, 0], [8, 0, 0]])
    NT: gl.constexpr = 12 // W              # tile groups (one 32 x 32 tile per warp)
    NCH: gl.constexpr = 32 // W             # position chunks in phase 2 (one b-row of 32 positions per warp)

    A1 = _load_fac(fac_ptr, W, 32, 32, OPA)
    A2 = _load_fac(fac_ptr + 1024, W, 32, 32, OPA)
    A3 = _load_fac(fac_ptr + 2048, W, 32, 32, OPA)
    A4 = _load_fac(fac_ptr + 3072, W, 32, 32, OPA)
    H12 = _load_fac(fac_ptr + 4096, W, 16, 16, OPB)          # [W, i, a]
    H12T = _load_fac(fac_ptr + 4096 + 256, W, 16, 16, OPA)   # [W, a', a]

    SG = gl.allocate_shared_memory(gl.bfloat16, [16, 32, 32], SHL)     # [i, b, c]; rows 12..15 stay zero (K padding)
    SU = gl.allocate_shared_memory(gl.bfloat16, [16, 32, 32], SHL)
    z = gl.zeros([4, 32, 32], gl.bfloat16, BLK)
    SG.slice(12, 4, dim=0).store(z)
    SU.slice(12, 4, dim=0).store(z)

    # ---- phase 1: Sylvester part of U on each tile of gate and up (registers), to shared memory ----
    t0, t1, t2 = _idx3(W, 32, 32, BLK)
    toff = t0 * 1024 + t1 * 32 + t2
    gbase = gu_ptr + m * 2 * n
    for t in gl.static_range(NT):
        xg = gl.load(gbase + t * W * 1024 + toff)
        SG.slice(t * W, W, dim=0).store(_sylv_in(xg, A1, A2, MMA, OPB, W).to(gl.bfloat16))
        xu = gl.load(gbase + n + t * W * 1024 + toff)
        SU.slice(t * W, W, dim=0).store(_sylv_in(xu, A1, A2, MMA, OPB, W).to(gl.bfloat16))
    gl.barrier()

    # ---- phase 2: odd axis of U (H12) per position, SiLU * up, odd axis of V, back to shared memory (in SG) ----
    for c in gl.static_range(NCH):
        xg = SG.slice(c * W, W, dim=1).permute([1, 2, 0]).load(OPA)   # [W, P, i]
        gT = mma_v2(xg, H12, gl.zeros([W, P, 16], gl.float32, MMA)) * g_scale                    # [W, P, a]
        xu = SU.slice(c * W, W, dim=1).permute([1, 2, 0]).load(OPA)
        uT = mma_v2(xu, H12, gl.zeros([W, P, 16], gl.float32, MMA))
        hT = gl.fdiv(gT, 1.0 + gl.exp2(gT * -1.4426950408889634)) * uT
        hB = gl.convert_layout(gl.permute(hT.to(gl.bfloat16), [0, 2, 1]), OPB, assert_trivial=True)  # [W, a, P]
        w = mma_v2(H12T, hB, gl.zeros([W, 16, P], gl.float32, MMA))                                # [W, a', P]
        SG.slice(c * W, W, dim=1).permute([1, 0, 2]).store(w.to(gl.bfloat16))
    gl.barrier()

    # ---- phase 3: Sylvester part of V per tile (registers), FP8, store ----
    osc = o_scale / gl.load(s_ptr)
    obase = h_ptr + m * n
    for t in gl.static_range(NT):
        d = SG.slice(t * W, W, dim=0).permute([0, 2, 1]).load(OPB)          # [W, c, b]
        e1 = mma_v2(A3, d, gl.zeros([W, 32, 32], gl.float32, MMA))                                 # [W, c'x, b]
        e1 = gl.convert_layout(gl.permute(e1.to(gl.bfloat16), [0, 2, 1]), OPB, assert_trivial=True)
        y = mma_v2(A4, e1, gl.zeros([W, 32, 32], gl.float32, MMA))                                  # [W, b', c'x]
        y = gl.minimum(gl.maximum(y * osc, -448.0), 448.0).to(gl.float8e4nv)
        y = gl.reshape(y, [W, 32, 2, 2, 4, 2])
        y = gl.permute(y, [0, 1, 4, 2, 3, 5])
        y = gl.convert_layout(gl.reshape(y, [W, 32, 32]), BLK, assert_trivial=True)
        gl.store(obase + t * W * 1024 + toff, y)


@gluon.jit
def _stamp(dbg_ptr, m, k: gl.constexpr, NW: gl.constexpr):
    # debug: every thread writes its %clock64 to dbg[m, k, thread] (16 slots per token); at k == 0 also %globaltimer
    # (slot 14) and %smid (15), at k == 4 %globaltimer (slot 13). Slots 0..4: phase boundaries, 8..12: inside phases.
    L: gl.constexpr = gl.BlockedLayout(size_per_thread=[1], threads_per_warp=[32], warps_per_cta=[NW], order=[0])
    idx = gl.arange(0, NW * 32, layout=L)
    t = gl.inline_asm_elementwise("mov.u64 $0, %clock64;", "=l,r", [idx], dtype=gl.int64, is_pure=False, pack=1)
    gl.store(dbg_ptr + (m * 16 + k) * (NW * 32) + idx, t)
    if k == 0:
        g = gl.inline_asm_elementwise("mov.u64 $0, %globaltimer;", "=l,r", [idx], dtype=gl.int64, is_pure=False, pack=1)
        gl.store(dbg_ptr + (m * 16 + 14) * (NW * 32) + idx, g)
        sm = gl.inline_asm_elementwise("mov.u32 $0, %smid;", "=r,r", [idx], dtype=gl.int32, is_pure=False, pack=1)
        gl.store(dbg_ptr + (m * 16 + 15) * (NW * 32) + idx, sm.to(gl.int64))
    if k == 4:
        g = gl.inline_asm_elementwise("mov.u64 $0, %globaltimer;", "=l,r", [idx], dtype=gl.int64, is_pure=False, pack=1)
        gl.store(dbg_ptr + (m * 16 + 13) * (NW * 32) + idx, g)


# XOR swizzle for the [16 (i), 32 (b), 32 (c)] bf16 exchange buffers (offset bit -> logical (i, b, c)): the 16-byte bank
# group is (c3^b1^i0, c4^b2^i1, b0^i2), a bijection over 8 consecutive b rows (tile phases: ldmatrix / stmatrix rows) and
# over 8 consecutive i rows (slab phase). Gluon cannot sub-view such a layout, so every access covers the whole buffer.
SWZ_8B = [[0, 0, 1], [0, 0, 2], [0, 0, 4], [0, 0, 8], [0, 0, 16], [0, 1, 0], [0, 2, 8], [0, 4, 16], [0, 8, 0], [0, 16, 0],
          [1, 0, 8], [2, 0, 16], [4, 1, 0], [8, 0, 0]]


@gluon.jit
def _k8b_w16(gu_ptr, h_ptr, s_ptr, fac_ptr, n, g_scale, o_scale, dbg_ptr, OB: gl.constexpr, DBG: gl.constexpr):
    # 16 warps, one 32 x 32 tile (one i) per warp in the tile phases (tiles 12..15 are zero padding)
    m = gl.program_id(0).to(gl.int64)
    MMA: gl.constexpr = gl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[16, 1, 1], instr_shape=[1, 16, 8])
    OPA: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=MMA, k_width=2)
    OPB: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=MMA, k_width=2)
    BLK: gl.constexpr = gl.BlockedLayout(size_per_thread=[1, 1, 8], threads_per_warp=[1, 8, 4], warps_per_cta=[16, 1, 1],
                                         order=[2, 1, 0])
    SHL: gl.constexpr = gl.SharedLinearLayout(offset_bases=OB)
    SG = gl.allocate_shared_memory(gl.bfloat16, [16, 32, 32], SHL)
    SU = gl.allocate_shared_memory(gl.bfloat16, [16, 32, 32], SHL)
    t0, t1, t2 = _idx3(16, 32, 32, BLK)
    toff = gl.minimum(t0, 11) * 1024 + t1 * 32 + t2
    tmask = t0 < 12
    gbase = gu_ptr + m * 2 * n
    if DBG:
        _stamp(dbg_ptr, m, 0, 16)

    # ---- phase 1: Sylvester part of U per tile (registers) ----
    A1 = _load_fac(fac_ptr, 16, 32, 32, OPA)
    A2 = _load_fac(fac_ptr + 1024, 16, 32, 32, OPA)
    xg = gl.load(gbase + toff, mask=tmask, other=0.)
    xu = gl.load(gbase + n + toff, mask=tmask, other=0.)
    eg = _sylv_in(xg, A1, A2, MMA, OPB, 16)
    if DBG:
        _stamp(dbg_ptr, m, 1, 16)
    SG.store(eg.to(gl.bfloat16))
    SU.store(_sylv_in(xu, A1, A2, MMA, OPB, 16).to(gl.bfloat16))
    gl.barrier()
    if DBG:
        _stamp(dbg_ptr, m, 2, 16)

    # ---- phase 2: H12 of U per position, SiLU * up, H12 of V (2 b rows of 32 positions per warp) ----
    H12 = _load_fac(fac_ptr + 4096, 32, 16, 16, OPB)          # [b, i, a]
    H12T = _load_fac(fac_ptr + 4096 + 256, 32, 16, 16, OPA)   # [b, a', a]
    gT = mma_v2(SG.permute([1, 2, 0]).load(OPA), H12, gl.zeros([32, 32, 16], gl.float32, MMA)) * (0.5 * g_scale)
    uT = mma_v2(SU.permute([1, 2, 0]).load(OPA), H12, gl.zeros([32, 32, 16], gl.float32, MMA))
    hT = (gT + gT * _tanh(gT)) * uT                                                      # silu(g) * u, g = 2 gT
    hB = gl.convert_layout(gl.permute(hT.to(gl.bfloat16), [0, 2, 1]), OPB, assert_trivial=True)       # [b, a, c]
    w = mma_v2(H12T, hB, gl.zeros([32, 16, 32], gl.float32, MMA))                                       # [b, a', c]
    gl.barrier()
    SG.permute([1, 0, 2]).store(w.to(gl.bfloat16))
    gl.barrier()
    if DBG:
        _stamp(dbg_ptr, m, 3, 16)

    # ---- phase 3: Sylvester part of V per tile (registers), FP8, store ----
    A3 = _load_fac(fac_ptr + 2048, 16, 32, 32, OPA)
    A4 = _load_fac(fac_ptr + 3072, 16, 32, 32, OPA)
    d = SG.permute([0, 2, 1]).load(OPB)                                                                  # [a', c, b]
    e1 = mma_v2(A3, d, gl.zeros([16, 32, 32], gl.float32, MMA))
    e1 = gl.convert_layout(gl.permute(e1.to(gl.bfloat16), [0, 2, 1]), OPB, assert_trivial=True)
    y = mma_v2(A4, e1, gl.zeros([16, 32, 32], gl.float32, MMA))                                           # [a', b', c'x]
    y = gl.permute(gl.reshape(y * (o_scale / gl.load(s_ptr)), [16, 32, 2, 2, 4, 2]), [0, 1, 4, 2, 3, 5])
    y = gl.convert_layout(gl.reshape(y, [16, 32, 32]), BLK, assert_trivial=True)
    gl.store((h_ptr + m * n).to(gl.pointer_type(gl.int8)) + toff, _fp8x4(y), mask=tmask)        # e4m3, satfinite
    if DBG:
        _stamp(dbg_ptr, m, 4, 16)


# ---- g3: [H12, H4, H16, H16], 16 warps, 16 x 16 tiles two-sided in registers, H4 as in-thread butterflies ----
# exchange buffer [16 (i), 64 (m = l * 16 + b), 16 (c)] bf16, XOR swizzle: bank group (c3^b2^i0, b0^i1, b1^i2)
SWZ_G3 = ((0, 0, 1), (0, 0, 2), (0, 0, 4), (0, 0, 8), (0, 1, 0), (0, 2, 0), (0, 4, 8), (0, 8, 0), (0, 16, 0), (0, 32, 0),
          (1, 0, 8), (2, 1, 0), (4, 2, 0), (8, 0, 0))


def _perm16():
    # k_mma (bits kh q1 q0 e) -> memory position 4 q + 2 kh + e: each thread's 4 K values of a row are 4 consecutive elements
    return [4 * ((k >> 1) & 3) + 2 * ((k >> 3) & 1) + (k & 1) for k in range(16)]


@gluon.jit
def _tanh(x):
    return gl.inline_asm_elementwise("tanh.approx.f32 $0, $1;", "=r,r", [x], dtype=gl.float32, is_pure=True, pack=1)


@gluon.jit
def _silu_v2(x):
    # silu(x) as in baseline v2: x * rcp.approx(1 + ex2.approx(-x log2 e)), FP32
    e = gl.inline_asm_elementwise("ex2.approx.ftz.f32 $0, $1;", "=r,r", [x * -1.4426950408889634], dtype=gl.float32,
                                  is_pure=True, pack=1)
    return x * gl.inline_asm_elementwise("rcp.approx.ftz.f32 $0, $1;", "=r,r", [1.0 + e], dtype=gl.float32,
                                         is_pure=True, pack=1)


@gluon.jit
def _fp8x4(x):
    # fp32 -> e4m3 (round to nearest, saturating to +-448, like .to(float8e4nv)), four consecutive elements per 32-bit
    # register (avoids the byte unpack / repack the generic conversion emits before a 4-byte store)
    return gl.inline_asm_elementwise(
        "{ .reg .b16 lo, hi; cvt.rn.satfinite.e4m3x2.f32 lo, $2, $1; cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3; "
        "mov.b32 $0, {lo, hi}; }", "=r,r,r,r,r", [x], dtype=gl.int8, is_pure=True, pack=4)


@gluon.jit
def _split4(x, D0: gl.constexpr, D1: gl.constexpr, D2: gl.constexpr):
    # x: [D0, D1, D2, 4] -> x[..., l] for l = 0..3 (D2 == 1: x is [D0, D1, 4])
    if D2 == 1:
        x = gl.reshape(x, [D0, D1, 2, 2])
    else:
        x = gl.reshape(x, [D0, D1, D2, 2, 2])      # [.., l1, l0]
    p, q = gl.split(x)                              # l0 = 0 / 1
    x0, x2 = gl.split(p)
    x1, x3 = gl.split(q)
    return x0, x1, x2, x3


@gluon.jit
def _join4(x0, x1, x2, x3):
    # four [D0, D1, D2] -> [D0, D1, D2, 2 (l0), 2 (l1)]
    return gl.join(gl.join(x0, x1), gl.join(x2, x3))


@gluon.jit
def _addsub_bf16x2(a, b):
    # (a + b, a - b) on bf16 tensors with packed bf16x2 instructions (2 elements per instruction)
    s = gl.inline_asm_elementwise("add.rn.bf16x2 $0, $1, $2;", "=r,r,r", [a, b], dtype=gl.bfloat16, is_pure=True, pack=2)
    d = gl.inline_asm_elementwise("sub.rn.bf16x2 $0, $1, $2;", "=r,r,r", [a, b], dtype=gl.bfloat16, is_pure=True, pack=2)
    return s, d


@gluon.jit
def _h4_bf16(y0, y1, y2, y3):
    # Sylvester H4 across four bf16 tensors, packed bf16x2 arithmetic
    a0, a1 = _addsub_bf16x2(y0, y1)
    a2, a3 = _addsub_bf16x2(y2, y3)
    z0, z2 = _addsub_bf16x2(a0, a2)
    z1, z3 = _addsub_bf16x2(a1, a3)
    return z0, z1, z2, z3


@gluon.jit
def _h4(y0, y1, y2, y3):
    # Sylvester H4 (unnormalised) across four tensors
    a0 = y0 + y1
    a1 = y0 - y1
    a2 = y2 + y3
    a3 = y2 - y3
    return a0 + a2, a1 + a3, a0 - a2, a1 - a3


@gluon.jit
def _k8b_g3(gu_ptr, h_ptr, s_ptr, fac_ptr, M, n, g_scale, o_scale, dbg_ptr, OB: gl.constexpr, DBG: gl.constexpr,
            PERSIST: gl.constexpr, TPC: gl.constexpr = 1, H4BF: gl.constexpr = False, EARLY: gl.constexpr = False,
            TBF: gl.constexpr = False, ABL: gl.constexpr = 0):
    MMA: gl.constexpr = gl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[16, 1, 1], instr_shape=[1, 16, 8])
    OPA: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=MMA, k_width=2)
    OPB: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=MMA, k_width=2)
    BLK: gl.constexpr = gl.BlockedLayout(size_per_thread=[1, 1, 4], threads_per_warp=[1, 8, 4], warps_per_cta=[16, 1, 1],
                                         order=[2, 1, 0])
    SHL: gl.constexpr = gl.SharedLinearLayout(offset_bases=OB)
    SG = gl.allocate_shared_memory(gl.bfloat16, [16, 64, 16], SHL)
    SU = gl.allocate_shared_memory(gl.bfloat16, [16, 64, 16], SHL)
    A1 = _load_fac(fac_ptr, 16, 16, 16, OPA)
    A2 = _load_fac(fac_ptr + 256, 16, 16, 16, OPA)
    A3 = _load_fac(fac_ptr + 512, 16, 16, 16, OPA)
    A4 = _load_fac(fac_ptr + 768, 16, 16, 16, OPA)
    H12 = _load_fac(fac_ptr + 1024, 16, 16, 16, OPB)
    H12T = _load_fac(fac_ptr + 1280, 16, 16, 16, OPA)
    BLK4: gl.constexpr = gl.BlockedLayout(size_per_thread=[1, 1, 1, 4], threads_per_warp=[1, 1, 8, 4],
                                          warps_per_cta=[1, 16, 1, 1], order=[3, 2, 1, 0])
    tl_, ti, tj, tk = _idx4(4, 16, 16, 16, BLK4)        # [l, i, j, k]
    toff = gl.minimum(ti, 11) * 1024 + tl_ * 256 + tj * 16 + tk     # addresses always in range
    tmask = ti < 12
    osc = o_scale / gl.load(s_ptr)
    if PERSIST:
        for mm in range(gl.program_id(0), M, gl.num_programs(0)):
            m = mm.to(gl.int64)
            _g3_token(gu_ptr + m * 2 * n, h_ptr + m * n, n, toff, tmask, SG, SU, A1, A2, A3, A4, H12, H12T, g_scale,
                      osc, dbg_ptr, m, MMA, OPA, OPB, BLK4, DBG)
    elif TPC > 1:
        for t in gl.static_range(TPC):
            m = gl.program_id(0).to(gl.int64) * TPC + t
            mt = tmask & (m < M)
            _g3_token(gu_ptr + m * 2 * n, h_ptr + m * n, n, toff, mt, SG, SU, A1, A2, A3, A4, H12, H12T, g_scale,
                      osc, dbg_ptr, m, MMA, OPA, OPB, BLK4, DBG)
    else:
        m = gl.program_id(0).to(gl.int64)
        _g3_token(gu_ptr + m * 2 * n, h_ptr + m * n, n, toff, tmask, SG, SU, A1, A2, A3, A4, H12, H12T, g_scale,
                  osc, dbg_ptr, m, MMA, OPA, OPB, BLK4, DBG, H4BF, EARLY, TBF, ABL)


@gluon.jit
def _opaque_zero(L: gl.constexpr, D0: gl.constexpr, D1: gl.constexpr, D2: gl.constexpr):
    # a [D0, D1, D2] int32 zero tensor the compiler cannot fold or hoist (side-effecting asm), to keep loop bodies self-contained
    i0, i1, i2 = _idx3(D0, D1, D2, L)
    t = i0 * 0 + i1 * 0 + i2
    return gl.inline_asm_elementwise("mov.u32 $0, 0;", "=r,r", [t], dtype=gl.int32, is_pure=False, pack=1)


@gluon.jit
def _load_fac_z(ptr, z, R: gl.constexpr, K: gl.constexpr, L: gl.constexpr):
    i0, i1, i2 = _idx3(16, R, K, L)
    return gl.load(ptr + z + i1 * K + i2)


@gluon.jit
def _k8b_g4(gu_ptr, h_ptr, s_ptr, fac_ptr, M, n, g_scale, o_scale, dbg_ptr, OB: gl.constexpr, DBG: gl.constexpr,
            ONE: gl.constexpr = False):
    # persistent version of g3: a static round robin over tokens; every loop iteration reloads its constants through an
    # opaque zero so that nothing is held live across iterations (the loop otherwise needs ~119 registers)
    MMA: gl.constexpr = gl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[16, 1, 1], instr_shape=[1, 16, 8])
    OPA: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=MMA, k_width=2)
    OPB: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=MMA, k_width=2)
    SHL: gl.constexpr = gl.SharedLinearLayout(offset_bases=OB)
    SG = gl.allocate_shared_memory(gl.bfloat16, [16, 64, 16], SHL)
    SU = gl.allocate_shared_memory(gl.bfloat16, [16, 64, 16], SHL)
    BLK4: gl.constexpr = gl.BlockedLayout(size_per_thread=[1, 1, 1, 4], threads_per_warp=[1, 1, 8, 4],
                                          warps_per_cta=[1, 16, 1, 1], order=[3, 2, 1, 0])
    for mm in range(gl.program_id(0), gl.program_id(0) + 1 if ONE else M, 1 if ONE else gl.num_programs(0)):
        m = mm.to(gl.int64)
        za = _opaque_zero(OPA, 16, 16, 16)
        zb = gl.convert_layout(za, OPB)
        A1 = _load_fac_z(fac_ptr, za, 16, 16, OPA)
        A2 = _load_fac_z(fac_ptr + 256, za, 16, 16, OPA)
        A3 = _load_fac_z(fac_ptr + 512, za, 16, 16, OPA)
        A4 = _load_fac_z(fac_ptr + 768, za, 16, 16, OPA)
        H12 = _load_fac_z(fac_ptr + 1024, zb, 16, 16, OPB)
        H12T = _load_fac_z(fac_ptr + 1280, za, 16, 16, OPA)
        tl_, ti, tj, tk = _idx4(4, 16, 16, 16, BLK4)
        toff = gl.minimum(ti, 11) * 1024 + tl_ * 256 + tj * 16 + tk     # addresses always in range
        tmask = ti < 12
        osc = o_scale / gl.load(s_ptr)
        _g3_token(gu_ptr + m * 2 * n, h_ptr + m * n, n, toff, tmask, SG, SU, A1, A2, A3, A4, H12, H12T, g_scale,
                  osc, dbg_ptr, m, MMA, OPA, OPB, BLK4, DBG)


@gluon.jit
def _g3_token(gbase, obase, n, toff, tmask, SG, SU, A1, A2, A3, A4, H12, H12T, g_scale, osc, dbg_ptr, m,
              MMA: gl.constexpr, OPA: gl.constexpr, OPB: gl.constexpr, BLK4: gl.constexpr, DBG: gl.constexpr,
              H4BF: gl.constexpr = False, EARLY: gl.constexpr = False, TBF: gl.constexpr = False,
              ABL: gl.constexpr = 0):
    # ABL (timing ablations only, wrong output): 1 no SiLU, 8 no phase 2
    if DBG:
        _stamp(dbg_ptr, m, 0, 16)

    # ---- phase 1: H16 (x) H16 per (i, l) tile, H4 across l (registers); gate -> SG, up -> SU ----
    if EARLY:
        xin1 = gl.load(gbase + n + toff, mask=tmask, other=0.)
    for v in gl.static_range(2):
        if EARLY and v == 1:
            x = xin1
        else:
            x = gl.load(gbase + v * n + toff, mask=tmask, other=0.)                 # [l, i, j, k_mem]
        x = gl.permute(gl.reshape(x, [4, 16, 16, 4, 2, 2]), [1, 4, 3, 5, 0, 2])        # [i, kh, q, e, l, j]
        x = gl.convert_layout(gl.reshape(x, [16, 16, 64]), OPB, assert_trivial=True)  # [i, k_mma, (l, j)]
        e1 = mma_v2(A1, x, gl.zeros([16, 16, 64], gl.float32, MMA))                   # [i, c, (l, j)]
        e1 = gl.permute(gl.reshape(e1.to(gl.bfloat16), [16, 16, 4, 16]), [0, 3, 1, 2])  # [i, j, c, l]
        e0, e1_, e2, e3 = _split4(e1, 16, 16, 16)
        y0 = mma_v2(A2, gl.convert_layout(e0, OPB, assert_trivial=True), gl.zeros([16, 16, 16], gl.float32, MMA))
        y1 = mma_v2(A2, gl.convert_layout(e1_, OPB, assert_trivial=True), gl.zeros([16, 16, 16], gl.float32, MMA))
        y2 = mma_v2(A2, gl.convert_layout(e2, OPB, assert_trivial=True), gl.zeros([16, 16, 16], gl.float32, MMA))
        y3 = mma_v2(A2, gl.convert_layout(e3, OPB, assert_trivial=True), gl.zeros([16, 16, 16], gl.float32, MMA))
        if H4BF:
            z0, z1, z2, z3 = _h4_bf16(y0.to(gl.bfloat16), y1.to(gl.bfloat16), y2.to(gl.bfloat16), y3.to(gl.bfloat16))
        else:
            z0, z1, z2, z3 = _h4(y0, y1, y2, y3)                                        # [i, b, c] per l'
        z = gl.permute(_join4(z0, z1, z2, z3), [0, 4, 3, 1, 2])                         # [i, l1, l0, b, c]
        z = gl.reshape(z, [16, 64, 16]).to(gl.bfloat16)
        if v == 0:
            SG.store(z)
            if DBG:
                _stamp(dbg_ptr, m, 1, 16)
        else:
            SU.store(z)
    gl.barrier()
    if DBG:
        _stamp(dbg_ptr, m, 2, 16)

    # ---- phase 2: H12 of U per position (l, b, c), SiLU * up, H12 of V ----
    if ABL & 8:
        gl.barrier()
    else:
        xg = SG.permute([1, 2, 0]).load(OPA)                                            # [(l, b), c, i]
        xu = SU.permute([1, 2, 0]).load(OPA)
        xg0, xg1, xg2, xg3 = _split4(gl.permute(gl.reshape(xg, [4, 16, 16, 16]), [1, 2, 3, 0]), 16, 16, 16)
        xu0, xu1, xu2, xu3 = _split4(gl.permute(gl.reshape(xu, [4, 16, 16, 16]), [1, 2, 3, 0]), 16, 16, 16)
        w0 = _slab(xg0, xu0, H12, H12T, g_scale, MMA, OPA, OPB, TBF, ABL)
        w1 = _slab(xg1, xu1, H12, H12T, g_scale, MMA, OPA, OPB, TBF, ABL)
        w2 = _slab(xg2, xu2, H12, H12T, g_scale, MMA, OPA, OPB, TBF, ABL)
        w3 = _slab(xg3, xu3, H12, H12T, g_scale, MMA, OPA, OPB, TBF, ABL)
        w = gl.permute(_join4(w0, w1, w2, w3), [1, 4, 3, 0, 2])                        # [a', l1, l0, b, c]
        gl.barrier()
        SG.store(gl.reshape(w, [16, 64, 16]).to(gl.bfloat16))
        gl.barrier()
    if DBG:
        _stamp(dbg_ptr, m, 3, 16)

    # ---- phase 3: H16 (x) H16 per (a', l) tile, H4 across l, FP8, store ----
    d = SG.permute([0, 2, 1]).load(OPB)                                                 # [a', c, (l, b)]
    e1 = mma_v2(A3, d, gl.zeros([16, 16, 64], gl.float32, MMA))                         # [a', c'x, (l, b)]
    if DBG:
        e1 = e1 + 0.0
        gl.barrier()
        _stamp(dbg_ptr, m, 9, 16)
    e1 = gl.permute(gl.reshape(e1.to(gl.bfloat16), [16, 16, 4, 16]), [0, 3, 1, 2])     # [a', b, c'x, l]
    e0, e1_, e2, e3 = _split4(e1, 16, 16, 16)
    y0 = mma_v2(A4, gl.convert_layout(e0, OPB, assert_trivial=True), gl.zeros([16, 16, 16], gl.float32, MMA))
    y1 = mma_v2(A4, gl.convert_layout(e1_, OPB, assert_trivial=True), gl.zeros([16, 16, 16], gl.float32, MMA))
    y2 = mma_v2(A4, gl.convert_layout(e2, OPB, assert_trivial=True), gl.zeros([16, 16, 16], gl.float32, MMA))
    y3 = mma_v2(A4, gl.convert_layout(e3, OPB, assert_trivial=True), gl.zeros([16, 16, 16], gl.float32, MMA))
    z0, z1, z2, z3 = _h4(y0, y1, y2, y3)                                                # [a', b', c'x] per l''
    if DBG:
        gl.barrier()
        _stamp(dbg_ptr, m, 10, 16)
    z = gl.permute(_join4(z0, z1, z2, z3), [4, 3, 0, 1, 2])                             # [l1, l0, a', b', c'x]
    z = gl.permute(gl.reshape(z * osc, [64, 16, 2, 4, 2]), [0, 1, 3, 2, 4])             # [(l, a'), b', q, nb, e]
    z = gl.convert_layout(gl.reshape(z, [4, 16, 16, 16]), BLK4, assert_trivial=True)
    gl.store(obase.to(gl.pointer_type(gl.int8)) + toff, _fp8x4(z), mask=tmask)          # e4m3 bytes
    if DBG:
        _stamp(dbg_ptr, m, 4, 16)
    gl.barrier()


@gluon.jit
def _tanh_bf16(x):
    # tanh of fp32 values through tanh.approx.bf16x2 (two elements per MUFU op), result back in fp32
    t = gl.inline_asm_elementwise("tanh.approx.bf16x2 $0, $1;", "=r,r", [x.to(gl.bfloat16)], dtype=gl.bfloat16,
                                  is_pure=True, pack=2)
    return t.to(gl.float32)


@gluon.jit
def _slab(xg, xu, H12, H12T, g_scale, MMA: gl.constexpr, OPA: gl.constexpr, OPB: gl.constexpr,
          TBF: gl.constexpr = False, ABL: gl.constexpr = 0):
    # xg, xu: [b, c, i] (A operand) -> W = H12^T . (silu(g) * u) as [b, a', c] fp32
    # SiLU mode TBF: 2 = FP32 g * rcp(1 + ex2(-g log2 e)) (_silu_v2, as baseline v2; default of f4 since 23:40),
    # True / 1 = tanh.approx.bf16x2, False / 0 = tanh.approx.f32 (tanh modes: not allowed for final results)
    xg = gl.convert_layout(xg, OPA, assert_trivial=True)
    xu = gl.convert_layout(xu, OPA, assert_trivial=True)
    g = mma_v2(xg, H12, gl.zeros([16, 16, 16], gl.float32, MMA)) * (0.5 * g_scale)       # [b, c, a], g / 2
    u = mma_v2(xu, H12, gl.zeros([16, 16, 16], gl.float32, MMA))
    if ABL & 1:
        h = g * u                                                                        # ablation: no SiLU
    elif TBF == 2:
        h = _silu_v2(g + g) * u                                                          # G = 2 g (exact): silu(G) * u, FP32
    elif TBF:
        h = (g + g * _tanh_bf16(g)) * u
    else:
        h = (g + g * _tanh(g)) * u                                                       # silu(2 g) * u
    hb = gl.convert_layout(gl.permute(h.to(gl.bfloat16), [0, 2, 1]), OPB, assert_trivial=True)  # [b, a, c]
    return mma_v2(H12T, hb, gl.zeros([16, 16, 16], gl.float32, MMA))                     # [b, a', c]


def _setup_g3(key):
    assert key == "8B"
    n = C.MODELS[key]["n"]
    A, F4, F16 = odd_factor(12), C.sylvester(4), C.sylvester(16)
    H, S12 = sign_matrix(F16), sign_matrix(A)
    pi = torch.tensor(_perm16(), device=H.device)
    fac = torch.cat([H[pi, :].T.reshape(-1), H.T.reshape(-1), H[:, pi].T.reshape(-1), H.T.reshape(-1),
                     pad(S12, 16).reshape(-1), pad(S12.T, 16).reshape(-1), H.T.reshape(-1)]).to(torch.bfloat16).contiguous()
    spec = ("kron", [A, F4, F16, F16])
    return dict(U=spec, V=spec, per_token=True, n=n, fac=fac, g_scale=1.0 / math.sqrt(n), o_scale=1.0 / n)


NUM_SMS = 132


def _run_g3(st, gu, h8, s, dbg=None):
    M, n = h8.shape
    grid = M if st.get("ctas_per_sm") is None else min(M, st["ctas_per_sm"] * NUM_SMS)
    return _k8b_g3[(grid,)](gu, h8, s, st["fac"], M, n, st["g_scale"], st["o_scale"], dbg if dbg is not None else s,
                            OB=SWZ_G3, DBG=dbg is not None, PERSIST=st.get("ctas_per_sm") is not None,
                            H4BF=st.get("h4bf", False), EARLY=st.get("early", False), TBF=st.get("tbf", False),
                            ABL=st.get("abl", 0), num_warps=16, maxnreg=st.get("maxnreg"))


# ---- g5 (32B): [H100 (Paley II), H16, H16], 16 warps. x[i] with i = 2p + r (p < 50, r < 2).
# phase 1: 4 rounds (gate / up x p-half hh); a round holds tiles (p, r) for p = 32 hh + 16 t' + w (t' < 2, w = warp), r < 2;
#          two-sided H16 (x) H16 in registers, then the Paley butterflies U = Y0 + Y1, V = Y0 - Y1 (in-thread, fp32)
#          -> SU[v][hh], SV[v][hh] [32 (p), 256 (pos)] bf16
# phase 2: G0 = U S + V, G1 = V S - U (S: 50 x 50 conference matrix padded to 64, in shared memory; wgmma with the
#          +-V / U terms as initial accumulators), SiLU(gate) * up, then the same for V's H100 (butterflies in fp32)
# phase 3: 2 rounds (r) of 64 tiles, two-sided H16 (x) H16, FP8, store.
# exchange buffers [32 (p), 256 (pos = 16 b + c)] bf16, XOR swizzle: bank group (c3^b2^p0, b0^p1, b1^p2)
SWZ_32B = ((0, 1), (0, 2), (0, 4), (0, 8), (0, 16), (0, 32), (0, 72), (0, 128), (1, 8), (2, 16), (4, 32), (8, 0), (16, 0))
# phase-3 buffers [64 (q'), 256 (pos)]
SWZ_32B3 = SWZ_32B + ((32, 0),)


@gluon.jit
def _tile_in(x, A1, A2, MMA: gl.constexpr, OPB: gl.constexpr):
    # x: [16 (w), 16 (j), 16 (k_mem)] bf16 -> A2 . X . A1^T as [w, b, c] fp32
    x = gl.permute(gl.reshape(x, [16, 16, 4, 2, 2]), [0, 3, 2, 4, 1])                  # [w, kh, q, e, j]
    x = gl.convert_layout(gl.reshape(x, [16, 16, 16]), OPB, assert_trivial=True)      # [w, k_mma, j]
    e1 = mma_v2(A1, x, gl.zeros([16, 16, 16], gl.float32, MMA))                        # [w, c, j]
    e1 = gl.convert_layout(gl.permute(e1.to(gl.bfloat16), [0, 2, 1]), OPB, assert_trivial=True)
    return mma_v2(A2, e1, gl.zeros([16, 16, 16], gl.float32, MMA))                     # [w, b, c]


@gluon.jit
def _cols2(x, R: gl.constexpr, C2: gl.constexpr):
    # [R, 2 * C2] -> column halves ([R, C2], [R, C2])
    return gl.split(gl.permute(gl.reshape(x, [R, 2, C2]), [0, 2, 1]))


@gluon.jit
def _cat2(lo, hi, R: gl.constexpr, C2: gl.constexpr):
    return gl.reshape(gl.permute(gl.join(lo, hi), [0, 2, 1]), [R, 2 * C2])


@gluon.jit
def _cols4(x, R: gl.constexpr, C4: gl.constexpr):
    # [R, 4 * C4] -> four column quarters [R, C4]
    return _split4(gl.permute(gl.reshape(x, [R, 4, C4]), [0, 2, 1]), R, C4, 1)


@gluon.jit
def _cat4(x0, x1, x2, x3, R: gl.constexpr, C4: gl.constexpr):
    return gl.reshape(gl.permute(_join4(x0, x1, x2, x3), [0, 3, 2, 1]), [R, 4 * C4])


@gluon.jit
def _silu_half(g, gs, TBF: gl.constexpr = False):
    g = g * gs
    if TBF:
        return g + g * _tanh_bf16(g)                     # tanh through tanh.approx.bf16x2
    return g + g * _tanh(g)                              # silu(2 g)


@gluon.jit
def _g5_load(gbase, rr: gl.constexpr, n, tt, tw, tj, tk):
    # phase-1 round rr = 2 v + hh: tiles (p, r) with p = 32 hh + 16 t' + w, t = 2 t' + r
    tp = (rr % 2) * 32 + (tt // 2) * 16 + tw
    return gl.load(gbase + (rr // 2) * n + (gl.minimum(tp, 49) * 2 + tt % 2) * 256 + tj * 16 + tk, mask=tp < 50, other=0.)


@gluon.jit
def _k32b_g5(gu_ptr, h_ptr, s_ptr, fac_ptr, n, g_scale, o_scale, OB: gl.constexpr, OB3: gl.constexpr,
             PH: gl.constexpr = 7, TBF: gl.constexpr = False, dbg_ptr=None, DBG: gl.constexpr = False):
    m = gl.program_id(0).to(gl.int64)
    MMA: gl.constexpr = gl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[16, 1, 1], instr_shape=[1, 16, 8])
    OPA: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=MMA, k_width=2)
    OPB: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=MMA, k_width=2)
    MMA3: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[16, 1], instr_shape=[16, 16, 16])
    OPA3: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=MMA3, k_width=2)
    SSL: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width=32, element_bitwidth=16, rank=2)
    SHL: gl.constexpr = gl.SharedLinearLayout(offset_bases=OB)
    SHL3: gl.constexpr = gl.SharedLinearLayout(offset_bases=OB3)
    BLK4: gl.constexpr = gl.BlockedLayout(size_per_thread=[1, 1, 1, 4], threads_per_warp=[1, 1, 8, 4],
                                          warps_per_cta=[1, 16, 1, 1], order=[3, 2, 1, 0])
    BL2: gl.constexpr = gl.BlockedLayout([1, 8], [16, 2], [16, 1], [1, 0])
    sr = gl.arange(0, 64, layout=gl.SliceLayout(1, BL2))
    sc = gl.arange(0, 16, layout=gl.SliceLayout(0, BL2))
    SQ = gl.allocate_shared_memory(gl.bfloat16, [4, 64, 16], SSL)                  # S[:, 16 qi : 16 qi + 16]
    for qi in gl.static_range(4):
        SQ.index(qi).store(gl.load(fac_ptr + 1024 + qi * 16 + sr[:, None] * 64 + sc[None, :]))
    SGU = gl.allocate_shared_memory(gl.bfloat16, [2, 32, 256], SHL)   # gate U, [p-half, p, pos]
    SGV = gl.allocate_shared_memory(gl.bfloat16, [2, 32, 256], SHL)
    SUU = gl.allocate_shared_memory(gl.bfloat16, [2, 32, 256], SHL)   # up U
    SUV = gl.allocate_shared_memory(gl.bfloat16, [2, 32, 256], SHL)
    SGU0 = SGU.index(0)
    SGU1 = SGU.index(1)
    SGV0 = SGV.index(0)
    SGV1 = SGV.index(1)
    SUU0 = SUU.index(0)
    SUU1 = SUU.index(1)
    SUV0 = SUV.index(0)
    SUV1 = SUV.index(1)
    fence_async_shared()
    tt, tw, tj, tk = _idx4(4, 16, 16, 16, BLK4)        # round tile index t = 2 t' + r, warp w
    gbase = gu_ptr + m * 2 * n
    if DBG:
        _stamp(dbg_ptr, m, 0, 16)

    # ---- phase 1 ----
    if PH & 1:
        A1 = _load_fac(fac_ptr, 16, 16, 16, OPA)
        A2 = _load_fac(fac_ptr + 256, 16, 16, 16, OPA)
        xn = _g5_load(gbase, 0, n, tt, tw, tj, tk)
        for rr in gl.static_range(4):
            v = rr // 2
            hh = rr % 2
            x = xn
            if rr < 3:
                xn = _g5_load(gbase, rr + 1, n, tt, tw, tj, tk)                         # next round's tiles in flight
            x0, x1, x2, x3 = _split4(gl.permute(x, [1, 2, 3, 0]), 16, 16, 16)        # t = (t', r)
            y0 = _tile_in(x0, A1, A2, MMA, OPB)
            y1 = _tile_in(x1, A1, A2, MMA, OPB)
            ua = (y0 + y1).to(gl.bfloat16)
            va = (y0 - y1).to(gl.bfloat16)
            y2 = _tile_in(x2, A1, A2, MMA, OPB)
            y3 = _tile_in(x3, A1, A2, MMA, OPB)
            ub = (y2 + y3).to(gl.bfloat16)
            vb = (y2 - y3).to(gl.bfloat16)
            zu = gl.reshape(gl.permute(gl.join(ua, ub), [3, 0, 1, 2]), [32, 256])    # [(t', w), (b, c)]
            zv = gl.reshape(gl.permute(gl.join(va, vb), [3, 0, 1, 2]), [32, 256])
            if v == 0:
                if hh == 0:
                    SGU0.store(zu)
                    SGV0.store(zv)
                else:
                    SGU1.store(zu)
                    SGV1.store(zv)
            else:
                if hh == 0:
                    SUU0.store(zu)
                    SUV0.store(zv)
                else:
                    SUU1.store(zu)
                    SUV1.store(zv)
        gl.barrier()
    if DBG:
        _stamp(dbg_ptr, m, 1, 16)

    # ---- phase 2 (wgmma) ----
    SW0 = SGU._reinterpret(gl.bfloat16, [64, 256], SHL3)       # W buffers alias the gate U / V buffers
    SW1 = SGV._reinterpret(gl.bfloat16, [64, 256], SHL3)
    if PH & 2:
        gs = 0.5 * g_scale
        # gate: silu of G0 = U S + V, G1 = V S - U in 4 column parts (S[:, 16 qi : 16 qi + 16]), kept as bf16
        ug = gl.convert_layout(_cat2(SGU0.permute([1, 0]).load(OPA3), SGU1.permute([1, 0]).load(OPA3), 256, 32), OPA3,
                               assert_trivial=True)
        vg = gl.convert_layout(_cat2(SGV0.permute([1, 0]).load(OPA3), SGV1.permute([1, 0]).load(OPA3), 256, 32), OPA3,
                               assert_trivial=True)
        ugq = _cols4(ug, 256, 16)
        vgq = _cols4(vg, 256, 16)
        s0 = ()
        s1 = ()
        for qi in gl.static_range(4):
            s0 = s0 + (_silu_half(warpgroup_mma(ug, SQ.index(qi), gl.convert_layout(vgq[qi].to(gl.float32), MMA3,
                                                                                     assert_trivial=True)), gs, TBF).to(gl.bfloat16),)
            s1 = s1 + (_silu_half(warpgroup_mma(vg, SQ.index(qi), gl.convert_layout(-ugq[qi].to(gl.float32), MMA3,
                                                                                      assert_trivial=True)), gs, TBF).to(gl.bfloat16),)
        # up: h_s = silu(G_s) * U'_s, then the butterflies of V's Paley step
        gl.barrier()
        if DBG:
            _stamp(dbg_ptr, m, 2, 16)
        uu = gl.convert_layout(_cat2(SUU0.permute([1, 0]).load(OPA3), SUU1.permute([1, 0]).load(OPA3), 256, 32), OPA3,
                               assert_trivial=True)
        vu = gl.convert_layout(_cat2(SUV0.permute([1, 0]).load(OPA3), SUV1.permute([1, 0]).load(OPA3), 256, 32), OPA3,
                               assert_trivial=True)
        uuq = _cols4(uu, 256, 16)
        vuq = _cols4(vu, 256, 16)
        uhq = ()
        vhq = ()
        for qi in gl.static_range(4):
            h0 = s0[qi].to(gl.float32) * warpgroup_mma(uu, SQ.index(qi), gl.convert_layout(vuq[qi].to(gl.float32), MMA3,
                                                                                             assert_trivial=True))
            h1 = s1[qi].to(gl.float32) * warpgroup_mma(vu, SQ.index(qi), gl.convert_layout(-uuq[qi].to(gl.float32), MMA3,
                                                                                              assert_trivial=True))
            uhq = uhq + ((h0 + h1).to(gl.bfloat16),)
            vhq = vhq + ((h0 - h1).to(gl.bfloat16),)
        uh = gl.convert_layout(_cat4(uhq[0], uhq[1], uhq[2], uhq[3], 256, 16), OPA3, assert_trivial=True)
        vh = gl.convert_layout(_cat4(vhq[0], vhq[1], vhq[2], vhq[3], 256, 16), OPA3, assert_trivial=True)
        w0 = ()
        w1 = ()
        for qi in gl.static_range(4):
            w0 = w0 + (warpgroup_mma(uh, SQ.index(qi), gl.convert_layout(vhq[qi].to(gl.float32), MMA3,
                                                                         assert_trivial=True)).to(gl.bfloat16),)
        for qi in gl.static_range(4):
            w1 = w1 + (warpgroup_mma(vh, SQ.index(qi), gl.convert_layout(-uhq[qi].to(gl.float32), MMA3,
                                                                         assert_trivial=True)).to(gl.bfloat16),)
        gl.barrier()
        SW0.permute([1, 0]).store(_cat4(w0[0], w0[1], w0[2], w0[3], 256, 16))
        SW1.permute([1, 0]).store(_cat4(w1[0], w1[1], w1[2], w1[3], 256, 16))
        gl.barrier()
    if DBG:
        _stamp(dbg_ptr, m, 3, 16)

    # ---- phase 3 ----
    if PH & 4:
        A3 = _load_fac(fac_ptr + 512, 16, 16, 16, OPA)
        A4 = _load_fac(fac_ptr + 768, 16, 16, 16, OPA)
        osc = o_scale / gl.load(s_ptr)
        obase = h_ptr + m * n
        tp = tt * 16 + tw                                                               # q' of each tile
        toff = gl.minimum(tp, 49) * 512 + tj * 16 + tk
        for r in gl.static_range(2):
            if r == 0:
                d = SW0.reshape([64, 16, 16]).permute([0, 2, 1]).load(OPB)              # [(t, w), c, b]
            else:
                d = SW1.reshape([64, 16, 16]).permute([0, 2, 1]).load(OPB)
            d0, d1, d2, d3 = _split4(gl.permute(gl.reshape(d, [4, 16, 16, 16]), [1, 2, 3, 0]), 16, 16, 16)
            z0 = _tile_out(d0, A3, A4, MMA, OPB)
            z1 = _tile_out(d1, A3, A4, MMA, OPB)
            z2 = _tile_out(d2, A3, A4, MMA, OPB)
            z3 = _tile_out(d3, A3, A4, MMA, OPB)
            z = gl.permute(_join4(z0, z1, z2, z3), [4, 3, 0, 1, 2])                      # [t1, t0, w, b', c'x]
            z = (z * osc).to(gl.float8e4nv)                                             # satfinite: +-448
            z = gl.permute(gl.reshape(z, [4, 16, 16, 2, 4, 2]), [0, 1, 2, 4, 3, 5])       # [t, w, b', q, nb, e]
            z = gl.convert_layout(gl.reshape(z, [4, 16, 16, 16]), BLK4, assert_trivial=True)
            gl.store(obase + r * 256 + toff, z, mask=tp < 50)
        if DBG:
            _stamp(dbg_ptr, m, 4, 16)


@gluon.jit
def _tile_out(d, A3, A4, MMA: gl.constexpr, OPB: gl.constexpr):
    # d: [16 (w), 16 (c), 16 (b)] (B operand of the tile^T) -> A4 . D . A3^T as [w, b', c'x] fp32
    d = gl.convert_layout(d, OPB, assert_trivial=True)
    e1 = mma_v2(A3, d, gl.zeros([16, 16, 16], gl.float32, MMA))                           # [w, c'x, b]
    e1 = gl.convert_layout(gl.permute(e1.to(gl.bfloat16), [0, 2, 1]), OPB, assert_trivial=True)
    return mma_v2(A4, e1, gl.zeros([16, 16, 16], gl.float32, MMA))                         # [w, b', c'x]


@gluon.jit
def _p5_phase2(SGU, SGV, SUU, SUV, SW0, SW1, SQ, g_scale, MMA3: gl.constexpr, OPA3: gl.constexpr,
               TBF: gl.constexpr = False):
    SGU0 = SGU.index(0)
    SGU1 = SGU.index(1)
    SGV0 = SGV.index(0)
    SGV1 = SGV.index(1)
    SUU0 = SUU.index(0)
    SUU1 = SUU.index(1)
    SUV0 = SUV.index(0)
    SUV1 = SUV.index(1)
    gs = 0.5 * g_scale
    # gate: silu of G0 = U S + V, G1 = V S - U in 4 column parts (S[:, 16 qi : 16 qi + 16]), kept as bf16
    ug = gl.convert_layout(_cat2(SGU0.permute([1, 0]).load(OPA3), SGU1.permute([1, 0]).load(OPA3), 256, 32), OPA3,
                           assert_trivial=True)
    vg = gl.convert_layout(_cat2(SGV0.permute([1, 0]).load(OPA3), SGV1.permute([1, 0]).load(OPA3), 256, 32), OPA3,
                           assert_trivial=True)
    ugq = _cols4(ug, 256, 16)
    vgq = _cols4(vg, 256, 16)
    s0 = ()
    s1 = ()
    for qi in gl.static_range(4):
        s0 = s0 + (_silu_half(warpgroup_mma(ug, SQ.index(qi), gl.convert_layout(vgq[qi].to(gl.float32), MMA3,
                                                                                 assert_trivial=True)), gs, TBF).to(gl.bfloat16),)
        s1 = s1 + (_silu_half(warpgroup_mma(vg, SQ.index(qi), gl.convert_layout(-ugq[qi].to(gl.float32), MMA3,
                                                                                  assert_trivial=True)), gs, TBF).to(gl.bfloat16),)
    # up: h_s = silu(G_s) * U'_s, then the butterflies of V's Paley step
    gl.barrier()
    uu = gl.convert_layout(_cat2(SUU0.permute([1, 0]).load(OPA3), SUU1.permute([1, 0]).load(OPA3), 256, 32), OPA3,
                           assert_trivial=True)
    vu = gl.convert_layout(_cat2(SUV0.permute([1, 0]).load(OPA3), SUV1.permute([1, 0]).load(OPA3), 256, 32), OPA3,
                           assert_trivial=True)
    uuq = _cols4(uu, 256, 16)
    vuq = _cols4(vu, 256, 16)
    uhq = ()
    vhq = ()
    for qi in gl.static_range(4):
        h0 = s0[qi].to(gl.float32) * warpgroup_mma(uu, SQ.index(qi), gl.convert_layout(vuq[qi].to(gl.float32), MMA3,
                                                                                         assert_trivial=True))
        h1 = s1[qi].to(gl.float32) * warpgroup_mma(vu, SQ.index(qi), gl.convert_layout(-uuq[qi].to(gl.float32), MMA3,
                                                                                          assert_trivial=True))
        uhq = uhq + ((h0 + h1).to(gl.bfloat16),)
        vhq = vhq + ((h0 - h1).to(gl.bfloat16),)
    uh = gl.convert_layout(_cat4(uhq[0], uhq[1], uhq[2], uhq[3], 256, 16), OPA3, assert_trivial=True)
    vh = gl.convert_layout(_cat4(vhq[0], vhq[1], vhq[2], vhq[3], 256, 16), OPA3, assert_trivial=True)
    w0 = ()
    w1 = ()
    for qi in gl.static_range(4):
        w0 = w0 + (warpgroup_mma(uh, SQ.index(qi), gl.convert_layout(vhq[qi].to(gl.float32), MMA3,
                                                                     assert_trivial=True)).to(gl.bfloat16),)
    for qi in gl.static_range(4):
        w1 = w1 + (warpgroup_mma(vh, SQ.index(qi), gl.convert_layout(-uhq[qi].to(gl.float32), MMA3,
                                                                     assert_trivial=True)).to(gl.bfloat16),)
    gl.barrier()
    SW0.permute([1, 0]).store(_cat4(w0[0], w0[1], w0[2], w0[3], 256, 16))
    SW1.permute([1, 0]).store(_cat4(w1[0], w1[1], w1[2], w1[3], 256, 16))
    gl.barrier()



@gluon.jit
def _p5_phase3(SW0, SW1, fac_ptr, s_ptr, h_ptr, m, n, o_scale, tt, tw, tj, tk, MMA: gl.constexpr, OPA: gl.constexpr,
               OPB: gl.constexpr, BLK4: gl.constexpr):
    A3 = _load_fac(fac_ptr + 512, 16, 16, 16, OPA)
    A4 = _load_fac(fac_ptr + 768, 16, 16, 16, OPA)
    osc = o_scale / gl.load(s_ptr)
    obase = h_ptr + m * n
    tp = tt * 16 + tw                                                               # q' of each tile
    toff = gl.minimum(tp, 49) * 512 + tj * 16 + tk
    for r in gl.static_range(2):
        if r == 0:
            d = SW0.reshape([64, 16, 16]).permute([0, 2, 1]).load(OPB)              # [(t, w), c, b]
        else:
            d = SW1.reshape([64, 16, 16]).permute([0, 2, 1]).load(OPB)
        d0, d1, d2, d3 = _split4(gl.permute(gl.reshape(d, [4, 16, 16, 16]), [1, 2, 3, 0]), 16, 16, 16)
        z0 = _tile_out(d0, A3, A4, MMA, OPB)
        z1 = _tile_out(d1, A3, A4, MMA, OPB)
        z2 = _tile_out(d2, A3, A4, MMA, OPB)
        z3 = _tile_out(d3, A3, A4, MMA, OPB)
        z = gl.permute(_join4(z0, z1, z2, z3), [4, 3, 0, 1, 2])                      # [t1, t0, w, b', c'x]
        z = (z * osc).to(gl.float8e4nv)                                             # satfinite: +-448
        z = gl.permute(gl.reshape(z, [4, 16, 16, 2, 4, 2]), [0, 1, 2, 4, 3, 5])       # [t, w, b', q, nb, e]
        z = gl.convert_layout(gl.reshape(z, [4, 16, 16, 16]), BLK4, assert_trivial=True)
        gl.store(obase + r * 256 + toff, z, mask=tp < 50)




@gluon.jit
def _p5_store_uv(zu, zv, v: gl.constexpr, hh: gl.constexpr, SGU, SGV, SUU, SUV):
    if v == 0:
        SGU.index(hh).store(zu)
        SGV.index(hh).store(zv)
    else:
        SUU.index(hh).store(zu)
        SUV.index(hh).store(zv)


@gluon.jit
def _tile_in_b(x, A1, A2, MMA: gl.constexpr, OPB: gl.constexpr):
    # x: [16 (w), 16 (k), 16 (j)] bf16 already in the B-operand layout (natural k order) -> A2 . X . A1^T [w, b, c] fp32
    x = gl.convert_layout(x, OPB, assert_trivial=True)
    e1 = mma_v2(A1, x, gl.zeros([16, 16, 16], gl.float32, MMA))                        # [w, c, j]
    e1 = gl.convert_layout(gl.permute(e1.to(gl.bfloat16), [0, 2, 1]), OPB, assert_trivial=True)
    return mma_v2(A2, e1, gl.zeros([16, 16, 16], gl.float32, MMA))                     # [w, b, c]


@gluon.jit
def _p5_round(x0, x1, x2, x3, A1, A2, v: gl.constexpr, hh: gl.constexpr, SGU, SGV, SUU, SUV, BSRC: gl.constexpr,
              MMA: gl.constexpr, OPB: gl.constexpr):
    # four tiles (t = 2 t' + r) of one phase-1 round -> Paley butterflies -> U / V buffers
    if BSRC:
        y0 = _tile_in_b(x0, A1, A2, MMA, OPB)
        y1 = _tile_in_b(x1, A1, A2, MMA, OPB)
    else:
        y0 = _tile_in(x0, A1, A2, MMA, OPB)
        y1 = _tile_in(x1, A1, A2, MMA, OPB)
    ua = (y0 + y1).to(gl.bfloat16)
    va = (y0 - y1).to(gl.bfloat16)
    if BSRC:
        y2 = _tile_in_b(x2, A1, A2, MMA, OPB)
        y3 = _tile_in_b(x3, A1, A2, MMA, OPB)
    else:
        y2 = _tile_in(x2, A1, A2, MMA, OPB)
        y3 = _tile_in(x3, A1, A2, MMA, OPB)
    ub = (y2 + y3).to(gl.bfloat16)
    vb = (y2 - y3).to(gl.bfloat16)
    zu = gl.reshape(gl.permute(gl.join(ua, ub), [3, 0, 1, 2]), [32, 256])
    zv = gl.reshape(gl.permute(gl.join(va, vb), [3, 0, 1, 2]), [32, 256])
    _p5_store_uv(zu, zv, v, hh, SGU, SGV, SUU, SUV)


@gluon.jit
def _k32b_g9(gu_ptr, h_ptr, s_ptr, fac_ptr, M, n, g_scale, o_scale, OB: gl.constexpr, OB3: gl.constexpr):
    # persistent g5: the next token's gate tiles are prefetched with cp.async during phases 2 and 3; up tiles are loaded
    # from global memory one round ahead
    MMA: gl.constexpr = gl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[16, 1, 1], instr_shape=[1, 16, 8])
    OPA: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=MMA, k_width=2)
    OPB: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=MMA, k_width=2)
    MMA3: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[16, 1], instr_shape=[16, 16, 16])
    OPA3: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=MMA3, k_width=2)
    SSL: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width=32, element_bitwidth=16, rank=2)
    SHL: gl.constexpr = gl.SharedLinearLayout(offset_bases=OB)
    SHL3: gl.constexpr = gl.SharedLinearLayout(offset_bases=OB3)
    PSL: gl.constexpr = gl.SwizzledSharedLayout(vec=8, per_phase=4, max_phase=2, order=[2, 1, 0])
    BLK4: gl.constexpr = gl.BlockedLayout(size_per_thread=[1, 1, 1, 4], threads_per_warp=[1, 1, 8, 4],
                                          warps_per_cta=[1, 16, 1, 1], order=[3, 2, 1, 0])
    CPL: gl.constexpr = gl.BlockedLayout(size_per_thread=[1, 1, 8], threads_per_warp=[1, 16, 2],
                                         warps_per_cta=[16, 1, 1], order=[2, 1, 0])
    BL2: gl.constexpr = gl.BlockedLayout([1, 8], [16, 2], [16, 1], [1, 0])
    sr = gl.arange(0, 64, layout=gl.SliceLayout(1, BL2))
    sc = gl.arange(0, 16, layout=gl.SliceLayout(0, BL2))
    SQ = gl.allocate_shared_memory(gl.bfloat16, [4, 64, 16], SSL)
    for qi in gl.static_range(4):
        SQ.index(qi).store(gl.load(fac_ptr + 1024 + qi * 16 + sr[:, None] * 64 + sc[None, :]))
    SGU = gl.allocate_shared_memory(gl.bfloat16, [2, 32, 256], SHL)
    SGV = gl.allocate_shared_memory(gl.bfloat16, [2, 32, 256], SHL)
    SUU = gl.allocate_shared_memory(gl.bfloat16, [2, 32, 256], SHL)
    SUV = gl.allocate_shared_memory(gl.bfloat16, [2, 32, 256], SHL)
    PG = gl.allocate_shared_memory(gl.bfloat16, [2, 64, 16, 16], PSL)   # next gate tiles [hh, (t, w), j, k]
    SW0 = SGU._reinterpret(gl.bfloat16, [64, 256], SHL3)
    SW1 = SGV._reinterpret(gl.bfloat16, [64, 256], SHL3)
    fence_async_shared()
    tt, tw, tj, tk = _idx4(4, 16, 16, 16, BLK4)
    ctw, cj, ck = _idx3(64, 16, 16, CPL)                              # cp.async indices: tile (t, w), j, k
    cp0 = ((ctw // 16) // 2) * 16 + ctw % 16                            # p - 32 hh
    coff0 = (cp0 * 2 + (ctw // 16) % 2) * 256 + cj * 16 + ck            # hh = 0 (p < 32: always valid)
    coff1 = (gl.minimum(cp0 + 32, 49) * 2 + (ctw // 16) % 2) * 256 + cj * 16 + ck
    cmask1 = (cp0 + 32 + cj * 0 + ck * 0) < 50
    pid = gl.program_id(0)
    nprog = gl.num_programs(0)
    g0 = gu_ptr + gl.minimum(pid, M - 1).to(gl.int64) * 2 * n
    async_copy.async_load(PG.index(0), g0 + coff0, mask=(cp0 + cj * 0 + ck * 0 >= 0) & (pid < M))
    async_copy.async_load(PG.index(1), g0 + coff1, mask=cmask1 & (pid < M))
    async_copy.commit_group()
    for mm in range(pid, M, nprog):
        m = mm.to(gl.int64)
        gbase = gu_ptr + m * 2 * n
        A1n = _load_fac(fac_ptr + 5120, 16, 16, 16, OPA)                  # natural-order A1 (gate tiles via ldmatrix)
        A1 = _load_fac(fac_ptr, 16, 16, 16, OPA)                          # permuted A1 (up tiles from global memory)
        A2 = _load_fac(fac_ptr + 256, 16, 16, 16, OPA)
        xn = _g5_load(gbase, 2, n, tt, tw, tj, tk)                         # up round 0 in flight
        async_copy.wait_group(0)
        gl.barrier()
        for hh in gl.static_range(2):                                     # gate rounds from shared memory
            xb = PG.index(hh).permute([0, 2, 1]).load(OPB)                # [(t, w), k, j]
            x0, x1, x2, x3 = _split4(gl.permute(gl.reshape(xb, [4, 16, 16, 16]), [1, 2, 3, 0]), 16, 16, 16)
            _p5_round(x0, x1, x2, x3, A1n, A2, 0, hh, SGU, SGV, SUU, SUV, True, MMA, OPB)
        gl.barrier()
        mn = mm + nprog
        gn = gu_ptr + gl.minimum(mn, M - 1).to(gl.int64) * 2 * n
        async_copy.async_load(PG.index(0), gn + coff0, mask=(cp0 + cj * 0 + ck * 0 >= 0) & (mn < M))
        async_copy.async_load(PG.index(1), gn + coff1, mask=cmask1 & (mn < M))
        async_copy.commit_group()
        for hh in gl.static_range(2):                                     # up rounds from global memory
            x = xn
            if hh == 0:
                xn = _g5_load(gbase, 3, n, tt, tw, tj, tk)
            x0, x1, x2, x3 = _split4(gl.permute(x, [1, 2, 3, 0]), 16, 16, 16)
            _p5_round(x0, x1, x2, x3, A1, A2, 1, hh, SGU, SGV, SUU, SUV, False, MMA, OPB)
        gl.barrier()
        _p5_phase2(SGU, SGV, SUU, SUV, SW0, SW1, SQ, g_scale, MMA3, OPA3, True)
        _p5_phase3(SW0, SW1, fac_ptr, s_ptr, h_ptr, m, n, o_scale, tt, tw, tj, tk, MMA, OPA, OPB, BLK4)
        gl.barrier()
    async_copy.wait_group(0)


def _run_g9(st, gu, h8, s):
    M, n = h8.shape
    return _k32b_g9[(min(M, NUM_SMS),)](gu, h8, s, st["fac"], M, n, st["g_scale"], st["o_scale"], OB=SWZ_32B,
                                       OB3=SWZ_32B3, num_warps=16)


def _setup_g5(key):
    assert key == "32B"
    n = C.MODELS[key]["n"]
    A, F16 = odd_factor(100), C.sylvester(16)
    H = sign_matrix(F16)
    pi = torch.tensor(_perm16(), device=H.device)
    S64 = pad(conference_50(), 64).to(H.device)
    fac = torch.cat([H[pi, :].T.reshape(-1), H.T.reshape(-1), H[:, pi].T.reshape(-1), H.T.reshape(-1),
                     S64.reshape(-1), H.T.reshape(-1)]).to(torch.bfloat16).contiguous()
    spec = ("kron", [A, F16, F16])
    return dict(U=spec, V=spec, per_token=True, n=n, fac=fac, g_scale=1.0 / math.sqrt(n), o_scale=1.0 / n, tbf=True)


def _run_g5(st, gu, h8, s, dbg=None):
    M, n = h8.shape
    return _k32b_g5[(M,)](gu, h8, s, st["fac"], n, st["g_scale"], st["o_scale"], OB=SWZ_32B, OB3=SWZ_32B3,
                          TBF=st.get("tbf", False), dbg_ptr=dbg if dbg is not None else s, DBG=dbg is not None,
                          num_warps=16)


# ---- g7 (8B prefill): g3's math, 1 persistent CTA per SM (16 warps, up to 128 registers), the next token's gate / up tiles
# prefetched with cp.async into shared memory while phases 2 and 3 of the current token run; phase 1 reads its tiles with
# ldmatrix (natural k order).
@gluon.jit
def _k8b_g7(gu_ptr, h_ptr, s_ptr, fac_ptr, M, n, g_scale, o_scale, OB: gl.constexpr):
    MMA: gl.constexpr = gl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[16, 1, 1], instr_shape=[1, 16, 8])
    OPA: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=MMA, k_width=2)
    OPB: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=MMA, k_width=2)
    SHL: gl.constexpr = gl.SharedLinearLayout(offset_bases=OB)
    PSL: gl.constexpr = gl.SwizzledSharedLayout(vec=8, per_phase=4, max_phase=2, order=[2, 1, 0])
    CPL: gl.constexpr = gl.BlockedLayout(size_per_thread=[1, 1, 1, 8], threads_per_warp=[1, 1, 16, 2],
                                         warps_per_cta=[1, 16, 1, 1], order=[3, 2, 1, 0])
    BLK4: gl.constexpr = gl.BlockedLayout(size_per_thread=[1, 1, 1, 4], threads_per_warp=[1, 1, 8, 4],
                                          warps_per_cta=[1, 16, 1, 1], order=[3, 2, 1, 0])
    SG = gl.allocate_shared_memory(gl.bfloat16, [16, 64, 16], SHL)
    SU = gl.allocate_shared_memory(gl.bfloat16, [16, 64, 16], SHL)
    PG = gl.allocate_shared_memory(gl.bfloat16, [64, 16, 16], PSL)       # prefetched gate tiles [(l, i), j, k]
    PU = gl.allocate_shared_memory(gl.bfloat16, [64, 16, 16], PSL)
    cl_, ci, cj, ck = _idx4(4, 16, 16, 16, CPL)
    coff = gl.minimum(ci, 11) * 1024 + cl_ * 256 + cj * 16 + ck     # addresses always in range
    ci_full = ci + cl_ * 0 + cj * 0 + ck * 0
    zt = gl.zeros([64, 16, 16], gl.bfloat16, gl.BlockedLayout([1, 1, 8], [1, 16, 2], [16, 1, 1], [2, 1, 0]))
    PG.store(zt)                                                          # padding tiles (i >= 12) stay zero
    PU.store(zt)
    pid = gl.program_id(0)
    nprog = gl.num_programs(0)
    m0 = gl.minimum(pid, M - 1).to(gl.int64)
    async_copy.async_load(PG, gl.reshape(gu_ptr + m0 * 2 * n + coff, [64, 16, 16]),
                          mask=gl.reshape((ci_full < 12) & (pid < M), [64, 16, 16]))
    async_copy.async_load(PU, gl.reshape(gu_ptr + m0 * 2 * n + n + coff, [64, 16, 16]),
                          mask=gl.reshape((ci_full < 12) & (pid < M), [64, 16, 16]))
    async_copy.commit_group()
    osc = o_scale / gl.load(s_ptr)
    for mm in range(pid, M, nprog):
        m = mm.to(gl.int64)
        A1 = _load_fac(fac_ptr + 1536, 16, 16, 16, OPA)                   # natural-order A1 (tiles come via ldmatrix)
        A2 = _load_fac(fac_ptr + 256, 16, 16, 16, OPA)
        async_copy.wait_group(0)
        gl.barrier()
        # ---- phase 1 ----
        for v in gl.static_range(2):
            if v == 0:
                x = PG.permute([0, 2, 1]).load(OPB)                       # [(l, i), k, j]
            else:
                x = PU.permute([0, 2, 1]).load(OPB)
            x = gl.permute(gl.reshape(x, [4, 16, 16, 16]), [1, 2, 0, 3])  # [i, k, l, j]
            x = gl.convert_layout(gl.reshape(x, [16, 16, 64]), OPB, assert_trivial=True)
            e1 = mma_v2(A1, x, gl.zeros([16, 16, 64], gl.float32, MMA))
            e1 = gl.permute(gl.reshape(e1.to(gl.bfloat16), [16, 16, 4, 16]), [0, 3, 1, 2])
            e0, e1_, e2, e3 = _split4(e1, 16, 16, 16)
            y0 = mma_v2(A2, gl.convert_layout(e0, OPB, assert_trivial=True), gl.zeros([16, 16, 16], gl.float32, MMA))
            y1 = mma_v2(A2, gl.convert_layout(e1_, OPB, assert_trivial=True), gl.zeros([16, 16, 16], gl.float32, MMA))
            y2 = mma_v2(A2, gl.convert_layout(e2, OPB, assert_trivial=True), gl.zeros([16, 16, 16], gl.float32, MMA))
            y3 = mma_v2(A2, gl.convert_layout(e3, OPB, assert_trivial=True), gl.zeros([16, 16, 16], gl.float32, MMA))
            z0, z1, z2, z3 = _h4(y0, y1, y2, y3)
            z = gl.reshape(gl.permute(_join4(z0, z1, z2, z3), [0, 4, 3, 1, 2]), [16, 64, 16]).to(gl.bfloat16)
            if v == 0:
                SG.store(z)
            else:
                SU.store(z)
        gl.barrier()
        # prefetch the next token's tiles (the buffers were consumed above)
        mn = mm + nprog
        mnl = gl.minimum(mn, M - 1).to(gl.int64)                        # in-range address; masked when mn >= M
        async_copy.async_load(PG, gl.reshape(gu_ptr + mnl * 2 * n + coff, [64, 16, 16]),
                              mask=gl.reshape((ci_full < 12) & (mn < M), [64, 16, 16]))
        async_copy.async_load(PU, gl.reshape(gu_ptr + mnl * 2 * n + n + coff, [64, 16, 16]),
                              mask=gl.reshape((ci_full < 12) & (mn < M), [64, 16, 16]))
        async_copy.commit_group()
        # ---- phase 2 ----
        H12 = _load_fac(fac_ptr + 1024, 16, 16, 16, OPB)
        H12T = _load_fac(fac_ptr + 1280, 16, 16, 16, OPA)
        xg = SG.permute([1, 2, 0]).load(OPA)
        xu = SU.permute([1, 2, 0]).load(OPA)
        xg0, xg1, xg2, xg3 = _split4(gl.permute(gl.reshape(xg, [4, 16, 16, 16]), [1, 2, 3, 0]), 16, 16, 16)
        xu0, xu1, xu2, xu3 = _split4(gl.permute(gl.reshape(xu, [4, 16, 16, 16]), [1, 2, 3, 0]), 16, 16, 16)
        w0 = _slab(xg0, xu0, H12, H12T, g_scale, MMA, OPA, OPB)
        w1 = _slab(xg1, xu1, H12, H12T, g_scale, MMA, OPA, OPB)
        w2 = _slab(xg2, xu2, H12, H12T, g_scale, MMA, OPA, OPB)
        w3 = _slab(xg3, xu3, H12, H12T, g_scale, MMA, OPA, OPB)
        w = gl.permute(_join4(w0, w1, w2, w3), [1, 4, 3, 0, 2])
        gl.barrier()
        SG.store(gl.reshape(w, [16, 64, 16]).to(gl.bfloat16))
        gl.barrier()
        # ---- phase 3 ----
        A3 = _load_fac(fac_ptr + 512, 16, 16, 16, OPA)
        A4 = _load_fac(fac_ptr + 768, 16, 16, 16, OPA)
        d = SG.permute([0, 2, 1]).load(OPB)
        e1 = mma_v2(A3, d, gl.zeros([16, 16, 64], gl.float32, MMA))
        e1 = gl.permute(gl.reshape(e1.to(gl.bfloat16), [16, 16, 4, 16]), [0, 3, 1, 2])
        e0, e1_, e2, e3 = _split4(e1, 16, 16, 16)
        y0 = mma_v2(A4, gl.convert_layout(e0, OPB, assert_trivial=True), gl.zeros([16, 16, 16], gl.float32, MMA))
        y1 = mma_v2(A4, gl.convert_layout(e1_, OPB, assert_trivial=True), gl.zeros([16, 16, 16], gl.float32, MMA))
        y2 = mma_v2(A4, gl.convert_layout(e2, OPB, assert_trivial=True), gl.zeros([16, 16, 16], gl.float32, MMA))
        y3 = mma_v2(A4, gl.convert_layout(e3, OPB, assert_trivial=True), gl.zeros([16, 16, 16], gl.float32, MMA))
        z0, z1, z2, z3 = _h4(y0, y1, y2, y3)
        z = gl.permute(_join4(z0, z1, z2, z3), [4, 3, 0, 1, 2])
        z = gl.permute(gl.reshape(z * osc, [64, 16, 2, 4, 2]), [0, 1, 3, 2, 4])
        tl_, ti, tj, tk = _idx4(4, 16, 16, 16, BLK4)
        z = gl.convert_layout(gl.reshape(z, [4, 16, 16, 16]), BLK4, assert_trivial=True)
        gl.store((h_ptr + m * n).to(gl.pointer_type(gl.int8)) + gl.minimum(ti, 11) * 1024 + tl_ * 256 + tj * 16 + tk,
                 _fp8x4(z), mask=ti < 12)
        gl.barrier()
    async_copy.wait_group(0)


@gluon.jit
def _g10_p1(PG, PU, SGx, SUx, A1n, A2, MMA: gl.constexpr, OPB: gl.constexpr):
    # phase 1 from prefetched tiles (natural k order) into the exchange buffers SGx / SUx
    for v in gl.static_range(2):
        if v == 0:
            x = PG.permute([0, 2, 1]).load(OPB)                       # [(l, i), k, j]
        else:
            x = PU.permute([0, 2, 1]).load(OPB)
        x = gl.permute(gl.reshape(x, [4, 16, 16, 16]), [1, 2, 0, 3])  # [i, k, l, j]
        x = gl.convert_layout(gl.reshape(x, [16, 16, 64]), OPB, assert_trivial=True)
        e1 = mma_v2(A1n, x, gl.zeros([16, 16, 64], gl.float32, MMA))
        e1 = gl.permute(gl.reshape(e1.to(gl.bfloat16), [16, 16, 4, 16]), [0, 3, 1, 2])
        e0, e1_, e2, e3 = _split4(e1, 16, 16, 16)
        y0 = mma_v2(A2, gl.convert_layout(e0, OPB, assert_trivial=True), gl.zeros([16, 16, 16], gl.float32, MMA))
        y1 = mma_v2(A2, gl.convert_layout(e1_, OPB, assert_trivial=True), gl.zeros([16, 16, 16], gl.float32, MMA))
        y2 = mma_v2(A2, gl.convert_layout(e2, OPB, assert_trivial=True), gl.zeros([16, 16, 16], gl.float32, MMA))
        y3 = mma_v2(A2, gl.convert_layout(e3, OPB, assert_trivial=True), gl.zeros([16, 16, 16], gl.float32, MMA))
        z0, z1, z2, z3 = _h4(y0, y1, y2, y3)
        z = gl.reshape(gl.permute(_join4(z0, z1, z2, z3), [0, 4, 3, 1, 2]), [16, 64, 16]).to(gl.bfloat16)
        if v == 0:
            SGx.store(z)
        else:
            SUx.store(z)


@gluon.jit
def _g10_p2(SGx, SUx, H12, H12T, g_scale, MMA: gl.constexpr, OPA: gl.constexpr, OPB: gl.constexpr):
    xg = SGx.permute([1, 2, 0]).load(OPA)
    xu = SUx.permute([1, 2, 0]).load(OPA)
    xg0, xg1, xg2, xg3 = _split4(gl.permute(gl.reshape(xg, [4, 16, 16, 16]), [1, 2, 3, 0]), 16, 16, 16)
    xu0, xu1, xu2, xu3 = _split4(gl.permute(gl.reshape(xu, [4, 16, 16, 16]), [1, 2, 3, 0]), 16, 16, 16)
    w0 = _slab(xg0, xu0, H12, H12T, g_scale, MMA, OPA, OPB, True)
    w1 = _slab(xg1, xu1, H12, H12T, g_scale, MMA, OPA, OPB, True)
    w2 = _slab(xg2, xu2, H12, H12T, g_scale, MMA, OPA, OPB, True)
    w3 = _slab(xg3, xu3, H12, H12T, g_scale, MMA, OPA, OPB, True)
    w = gl.permute(_join4(w0, w1, w2, w3), [1, 4, 3, 0, 2])
    gl.barrier()
    SGx.store(gl.reshape(w, [16, 64, 16]).to(gl.bfloat16))


@gluon.jit
def _g10_p3(SGx, A3, A4, osc, obase, MMA: gl.constexpr, OPB: gl.constexpr, BLK4: gl.constexpr):
    d = SGx.permute([0, 2, 1]).load(OPB)
    e1 = mma_v2(A3, d, gl.zeros([16, 16, 64], gl.float32, MMA))
    e1 = gl.permute(gl.reshape(e1.to(gl.bfloat16), [16, 16, 4, 16]), [0, 3, 1, 2])
    e0, e1_, e2, e3 = _split4(e1, 16, 16, 16)
    y0 = mma_v2(A4, gl.convert_layout(e0, OPB, assert_trivial=True), gl.zeros([16, 16, 16], gl.float32, MMA))
    y1 = mma_v2(A4, gl.convert_layout(e1_, OPB, assert_trivial=True), gl.zeros([16, 16, 16], gl.float32, MMA))
    y2 = mma_v2(A4, gl.convert_layout(e2, OPB, assert_trivial=True), gl.zeros([16, 16, 16], gl.float32, MMA))
    y3 = mma_v2(A4, gl.convert_layout(e3, OPB, assert_trivial=True), gl.zeros([16, 16, 16], gl.float32, MMA))
    z0, z1, z2, z3 = _h4(y0, y1, y2, y3)
    z = gl.permute(_join4(z0, z1, z2, z3), [4, 3, 0, 1, 2])
    z = gl.permute(gl.reshape(z * osc, [64, 16, 2, 4, 2]), [0, 1, 3, 2, 4])
    tl_, ti, tj, tk = _idx4(4, 16, 16, 16, BLK4)
    z = gl.convert_layout(gl.reshape(z, [4, 16, 16, 16]), BLK4, assert_trivial=True)
    gl.store(obase.to(gl.pointer_type(gl.int8)) + gl.minimum(ti, 11) * 1024 + tl_ * 256 + tj * 16 + tk,
             _fp8x4(z), mask=ti < 12)


@gluon.jit
def _g10_prefetch(PG, PU, gu_ptr, mn, M, n, coff, ci_full):
    g = gu_ptr + gl.minimum(mn, M - 1).to(gl.int64) * 2 * n
    async_copy.async_load(PG, gl.reshape(g + coff, [64, 16, 16]), mask=gl.reshape((ci_full < 12) & (mn < M), [64, 16, 16]))
    async_copy.async_load(PU, gl.reshape(g + n + coff, [64, 16, 16]),
                          mask=gl.reshape((ci_full < 12) & (mn < M), [64, 16, 16]))
    async_copy.commit_group()


@gluon.jit
def _k8b_g10(gu_ptr, h_ptr, s_ptr, fac_ptr, M, n, g_scale, o_scale, OB: gl.constexpr):
    # persistent, software-pipelined across tokens: [P2(k)] | [P3(k) + P1(k+1)] | [P2(k+1)] | ..., two exchange
    # buffer sets (by token parity), inputs prefetched with cp.async two intervals ahead
    MMA: gl.constexpr = gl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[16, 1, 1], instr_shape=[1, 16, 8])
    OPA: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=MMA, k_width=2)
    OPB: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=MMA, k_width=2)
    SHL: gl.constexpr = gl.SharedLinearLayout(offset_bases=OB)
    PSL: gl.constexpr = gl.SwizzledSharedLayout(vec=8, per_phase=4, max_phase=2, order=[2, 1, 0])
    CPL: gl.constexpr = gl.BlockedLayout(size_per_thread=[1, 1, 1, 8], threads_per_warp=[1, 1, 16, 2],
                                         warps_per_cta=[1, 16, 1, 1], order=[3, 2, 1, 0])
    BLK4: gl.constexpr = gl.BlockedLayout(size_per_thread=[1, 1, 1, 4], threads_per_warp=[1, 1, 8, 4],
                                          warps_per_cta=[1, 16, 1, 1], order=[3, 2, 1, 0])
    SG = gl.allocate_shared_memory(gl.bfloat16, [2, 16, 64, 16], SHL)    # by token parity
    SU = gl.allocate_shared_memory(gl.bfloat16, [2, 16, 64, 16], SHL)
    PG = gl.allocate_shared_memory(gl.bfloat16, [64, 16, 16], PSL)
    PU = gl.allocate_shared_memory(gl.bfloat16, [64, 16, 16], PSL)
    cl_, ci, cj, ck = _idx4(4, 16, 16, 16, CPL)
    coff = gl.minimum(ci, 11) * 1024 + cl_ * 256 + cj * 16 + ck
    ci_full = ci + cl_ * 0 + cj * 0 + ck * 0
    zt = gl.zeros([64, 16, 16], gl.bfloat16, gl.BlockedLayout([1, 1, 8], [1, 16, 2], [16, 1, 1], [2, 1, 0]))
    PG.store(zt)
    PU.store(zt)
    pid = gl.program_id(0)
    nprog = gl.num_programs(0)
    osc = o_scale / gl.load(s_ptr)
    gl.barrier()
    _g10_prefetch(PG, PU, gu_ptr, pid, M, n, coff, ci_full)
    async_copy.wait_group(0)
    gl.barrier()
    A1n = _load_fac(fac_ptr + 1536, 16, 16, 16, OPA)
    A2 = _load_fac(fac_ptr + 256, 16, 16, 16, OPA)
    _g10_p1(PG, PU, SG.index(0), SU.index(0), A1n, A2, MMA, OPB)
    gl.barrier()
    _g10_prefetch(PG, PU, gu_ptr, pid + nprog, M, n, coff, ci_full)
    it = 0
    for mm in range(pid, M, nprog):
        par = it % 2
        H12 = _load_fac(fac_ptr + 1024, 16, 16, 16, OPB)
        H12T = _load_fac(fac_ptr + 1280, 16, 16, 16, OPA)
        _g10_p2(SG.index(par), SU.index(par), H12, H12T, g_scale, MMA, OPA, OPB)
        async_copy.wait_group(0)
        gl.barrier()
        A3 = _load_fac(fac_ptr + 512, 16, 16, 16, OPA)
        A4 = _load_fac(fac_ptr + 768, 16, 16, 16, OPA)
        _g10_p3(SG.index(par), A3, A4, osc, h_ptr + mm.to(gl.int64) * n, MMA, OPB, BLK4)
        if mm + nprog < M:
            A1n = _load_fac(fac_ptr + 1536, 16, 16, 16, OPA)
            A2 = _load_fac(fac_ptr + 256, 16, 16, 16, OPA)
            _g10_p1(PG, PU, SG.index(1 - par), SU.index(1 - par), A1n, A2, MMA, OPB)
        gl.barrier()
        _g10_prefetch(PG, PU, gu_ptr, mm + 2 * nprog, M, n, coff, ci_full)
        it += 1
    async_copy.wait_group(0)


def _run_g10(st, gu, h8, s):
    M, n = h8.shape
    return _k8b_g10[(min(M, NUM_SMS),)](gu, h8, s, st["fac"], M, n, st["g_scale"], st["o_scale"], OB=SWZ_G3,
                                       num_warps=16)


def _run_g7(st, gu, h8, s):
    M, n = h8.shape
    if M <= 2 * NUM_SMS:                      # decode / small batches: one token per CTA, 2 CTAs per SM (g3)
        return _run_g3(st, gu, h8, s)
    return _k8b_g7[(min(M, NUM_SMS),)](gu, h8, s, st["fac"], M, n, st["g_scale"], st["o_scale"], OB=SWZ_G3, num_warps=16)


def _setup_g1(key):
    assert key == "8B"
    n = C.MODELS[key]["n"]
    A, F = odd_factor(12), C.sylvester(32)
    H, S12 = sign_matrix(F), sign_matrix(A)
    pi = torch.tensor(_perm32(), device=H.device)
    A1 = H[pi, :].T                 # A1[c, k_mma] = H[pi(k_mma), c]
    A2 = H.T                        # A2[b, j] = H[j, b]
    A3 = H[:, pi].T                 # A3[c'x, c] = H[c, pi(c'x)]
    A4 = H.T
    fac = torch.cat([A1.reshape(-1), A2.reshape(-1), A3.reshape(-1), A4.reshape(-1),
                     pad(S12, 16).reshape(-1), pad(S12.T, 16).reshape(-1)]).to(torch.bfloat16).contiguous()
    spec = ("kron", [A, F, F])
    return dict(U=spec, V=spec, per_token=True, n=n, fac=fac, g_scale=1.0 / math.sqrt(n), o_scale=1.0 / n,
                W=4, P=32)


def _run_g1(st, gu, h8, s):
    M, n = h8.shape
    return _k8b[(M,)](gu, h8, s, st["fac"], n, st["g_scale"], st["o_scale"], W=st["W"], P=st["P"], num_warps=st["W"])


def _run_g2(st, gu, h8, s, dbg=None):
    M, n = h8.shape
    return _k8b_w16[(M,)](gu, h8, s, st["fac"], n, st["g_scale"], st["o_scale"], dbg if dbg is not None else s,
                          OB=tuple(map(tuple, SWZ_8B)), DBG=dbg is not None, num_warps=16)


# ================= t1: plain Triton, dense factor dots with reshape / permute =================
@triton.jit
def _t_in(x, AT, F1, F2, P: tl.constexpr, R1: tl.constexpr, R2: tl.constexpr):
    # x: (P, R1*R2) [i, j, k] bf16 -> (P*R2, R1) [a, c, b] fp32 (contract i with A, k with F2, j with F1)
    z = tl.dot(AT, x)
    z = tl.reshape(z.to(tl.bfloat16), (P * R1, R2))
    z = tl.dot(z, F2)
    z = tl.reshape(z.to(tl.bfloat16), (P, R1, R2))
    z = tl.reshape(tl.permute(z, (0, 2, 1)), (P * R2, R1))
    return tl.dot(z, F1)


@triton.jit
def _t_out(h, AT, F1, F2, P: tl.constexpr, R1: tl.constexpr, R2: tl.constexpr):
    # h: (P*R2, R1) [a, c, b] bf16 -> (P, R1*R2) [a', b', c'] fp32
    z = tl.dot(h, F1)
    z = tl.reshape(z.to(tl.bfloat16), (P, R2, R1))
    z = tl.reshape(tl.permute(z, (0, 2, 1)), (P * R1, R2))
    z = tl.dot(z, F2)
    z = tl.reshape(z.to(tl.bfloat16), (P, R1 * R2))
    return tl.dot(AT, z)


@triton.jit
def _kernel_t1(gu_ptr, h_ptr, s_ptr, at_ptr, f1_ptr, f2_ptr, n, g_scale, o_scale,
               ODD: tl.constexpr, P: tl.constexpr, R1: tl.constexpr, R2: tl.constexpr):
    m = tl.program_id(0).to(tl.int64)
    R: tl.constexpr = R1 * R2
    rows = tl.arange(0, P)[:, None]
    offs = rows * R + tl.arange(0, R)[None, :]
    mask = rows < ODD
    AT = tl.load(at_ptr + tl.arange(0, P)[:, None] * P + tl.arange(0, P)[None, :])
    F1 = tl.load(f1_ptr + tl.arange(0, R1)[:, None] * R1 + tl.arange(0, R1)[None, :])
    F2 = tl.load(f2_ptr + tl.arange(0, R2)[:, None] * R2 + tl.arange(0, R2)[None, :])
    base = gu_ptr + m * 2 * n
    g = _t_in(tl.load(base + offs, mask=mask, other=0.), AT, F1, F2, P, R1, R2) * g_scale
    u = _t_in(tl.load(base + n + offs, mask=mask, other=0.), AT, F1, F2, P, R1, R2)
    h = (g * tl.sigmoid(g) * u).to(tl.bfloat16)
    y = _t_out(h, AT, F1, F2, P, R1, R2) * (o_scale / tl.load(s_ptr))
    tl.store(h_ptr + m * n + offs, tl.clamp(y, -448., 448.).to(tl.float8e4nv), mask=mask)


CFG_T1 = {"8B": dict(odd=12, P=16, R1=32, R2=32), "32B": dict(odd=100, P=128, R1=16, R2=16)}


def _setup_t1(key):
    cfg = CFG_T1[key]; n = C.MODELS[key]["n"]
    A, F1, F2 = odd_factor(cfg["odd"]), C.sylvester(cfg["R1"]), C.sylvester(cfg["R2"])
    spec = ("kron", [A, F1, F2])
    return dict(U=spec, V=spec, per_token=True, n=n, cfg=cfg,
                AT=signs(A.T.contiguous(), cfg["P"]), F1=signs(F1), F2=signs(F2),
                g_scale=1.0 / math.sqrt(n), o_scale=1.0 / n, num_warps={"8B": 8, "32B": 16}[key])


def _run_t1(st, gu, h8, s):
    M, n = h8.shape; cfg = st["cfg"]
    return _kernel_t1[(M,)](gu, h8, s, st["AT"], st["F1"], st["F2"], n, st["g_scale"], st["o_scale"],
                            ODD=cfg["odd"], P=cfg["P"], R1=cfg["R1"], R2=cfg["R2"], num_warps=st["num_warps"])


IRSPEC = {"_k8b_g10": dict(sig={"gu_ptr": "*bf16", "h_ptr": "*fp8e4nv", "s_ptr": "*fp32", "fac_ptr": "*bf16", "M": "i32",
                                "n": "i32", "g_scale": "fp32", "o_scale": "fp32", "OB": "constexpr"},
                           const={"OB": SWZ_G3}, num_warps=16),
          "_k32b_g9": dict(sig={"gu_ptr": "*bf16", "h_ptr": "*fp8e4nv", "s_ptr": "*fp32", "fac_ptr": "*bf16",
                                 "M": "i32", "n": "i32", "g_scale": "fp32", "o_scale": "fp32", "OB": "constexpr",
                                 "OB3": "constexpr"},
                            const={"OB": SWZ_32B, "OB3": SWZ_32B3}, num_warps=16),
          "_k8b_g7": dict(sig={"gu_ptr": "*bf16", "h_ptr": "*fp8e4nv", "s_ptr": "*fp32", "fac_ptr": "*bf16", "M": "i32",
                               "n": "i32", "g_scale": "fp32", "o_scale": "fp32", "OB": "constexpr"},
                          const={"OB": SWZ_G3}, num_warps=16),
          "_k8b_g4": dict(sig={"gu_ptr": "*bf16", "h_ptr": "*fp8e4nv", "s_ptr": "*fp32", "fac_ptr": "*bf16", "M": "i32",
                               "n": "i32", "g_scale": "fp32", "o_scale": "fp32", "dbg_ptr": "*i64", "OB": "constexpr",
                               "DBG": "constexpr"},
                          const={"OB": SWZ_G3, "DBG": False}, num_warps=16),
          "_k32b_g5": dict(sig={"gu_ptr": "*bf16", "h_ptr": "*fp8e4nv", "s_ptr": "*fp32", "fac_ptr": "*bf16", "n": "i32",
                                 "g_scale": "fp32", "o_scale": "fp32", "OB": "constexpr", "OB3": "constexpr",
                                 "PH": "constexpr", "TBF": "constexpr", "dbg_ptr": "*i64", "DBG": "constexpr"},
                            const={"OB": SWZ_32B, "OB3": SWZ_32B3, "PH": 7, "TBF": True, "DBG": False}, num_warps=16),
          "_k8b_g3": dict(sig={"gu_ptr": "*bf16", "h_ptr": "*fp8e4nv", "s_ptr": "*fp32", "fac_ptr": "*bf16", "M": "i32", "n": "i32",
                               "g_scale": "fp32", "o_scale": "fp32", "dbg_ptr": "*i64", "OB": "constexpr",
                               "DBG": "constexpr", "PERSIST": "constexpr", "TPC": "constexpr", "H4BF": "constexpr",
                               "EARLY": "constexpr", "TBF": "constexpr", "ABL": "constexpr"},
                          const={"OB": SWZ_G3, "DBG": False, "PERSIST": False, "TPC": 1, "H4BF": True, "EARLY": True,
                                 "TBF": True, "ABL": 0}, num_warps=16),
          "_k8b": dict(sig={"gu_ptr": "*bf16", "h_ptr": "*fp8e4nv", "s_ptr": "*fp32", "fac_ptr": "*bf16", "n": "i32",
                            "g_scale": "fp32", "o_scale": "fp32", "W": "constexpr", "P": "constexpr"},
                       const={"W": 4, "P": 32}, num_warps=4),
          "_k8b_w16": dict(sig={"gu_ptr": "*bf16", "h_ptr": "*fp8e4nv", "s_ptr": "*fp32", "fac_ptr": "*bf16", "n": "i32",
                                "g_scale": "fp32", "o_scale": "fp32", "dbg_ptr": "*i64", "OB": "constexpr",
                                "DBG": "constexpr"},
                           const={"OB": tuple(map(tuple, SWZ_8B)), "DBG": True}, num_warps=16)}


# ---------------- module interface ----------------
G3_FAMILY = ("g3", "g4", "g3r", "g4r", "g3h", "g7", "g3e", "g3t", "g3d", "g10")


K32_VARIANTS = ("g11", "g12", "g13", "g14", "g15", "g16", "g17", "g18", "g19", "g20")       # hadamard_a_k32.py


def setup(key, variant):
    if variant in K32_VARIANTS:
        from hidden_kernels import hadamard_a_k32 as K
        assert key == "32B", "k32 variants are 32B only"
        st = getattr(K, "setup_" + variant)(key); st["variant"] = variant
        return st
    if variant.startswith("g3dx"):                       # timing ablations of g3d (wrong output by design)
        st = _setup_g3(key); st["variant"] = "g3d"
        st.update(early=True, tbf=True, h4bf=True, abl=int(variant[4:]))
        return st
    if variant.startswith("g18x"):                       # timing ablations of g18 (wrong output by design)
        from hidden_kernels import hadamard_a_k32 as K
        assert key == "32B"
        st = K.setup_g18x(key, int(variant[4:])); st["variant"] = "g18"
        return st
    if variant in ("f4", "f3"):
        st = _setup_g5(key) if key == "32B" else _setup_g3(key) if variant == "f4" else _setup_g1(key)
        st["variant"] = variant
        return st
    if key == "32B" and variant in G3_FAMILY + ("g5", "g9"):
        st = _setup_g5(key); st["variant"] = "g9" if variant == "g9" else "g5"
        return st
    st = _setup_g3(key) if variant in G3_FAMILY else _setup_g1(key) if variant in ("g1", "g2") else _setup_t1(key)
    st["variant"] = variant
    if variant in ("g4", "g4r"):
        st["ctas_per_sm"] = 2
    if variant in ("g4r", "g3r", "g3h"):
        st["maxnreg"] = 64
    if variant == "g3h":
        st["h4bf"] = True
    if variant in ("g3e", "g3d"):
        st["early"] = True
    if variant in ("g3t", "g3d"):
        st["tbf"] = True
    if variant == "g3d":
        st["h4bf"] = True
    return st


# ---------------- final variants ----------------
# f4: finest factorisation, measured kernels only.
#     8B [H12, H4, H16, H16] (c = 48): g3d config of g3 (one token per CTA, inputs loaded up front, packed bf16 H4 in
#        phase 1) at every M (job 2531: best or within 0.3% at every M). SiLU since 23:40: FP32 g * rcp(1 + ex2(-g log2 e))
#        with ex2.approx + rcp.approx as baseline v2 (TBF = 2, _silu_v2); HA_SILU=tanh restores the old
#        tanh.approx.bf16x2 SiLU (not allowed for final results).
#     32B [H100 (Paley II), H16, H16] (c = 132): hadamard_a_k32 g12 (one token per CTA) for M <= NUM_SMS,
#        persistent g18 above (gate and up of the next token prefetched by cp.async, phase 2 as RS wgmma).
#        TANH ONLY (phase 2 incl. SiLU in bf16x2 arithmetic, tanh.approx.bf16x2): EXCLUDED FROM FINAL RESULTS since the
#        23:40 FP32-SiLU rule (an FP32 SiLU there needs a phase-2 rewrite; hadamard_b covers 32B Hadamard).
# f3: coarser 8B factorisation [H12, H32, H32] (c = 76), 32 x 32 tiles (g2); 32B as f4.
# t1: plain Triton, whole token as one tensor, dense factor dots with reshape / permute.
F4_8B = dict(early=True, tbf=2 if os.environ.get("HA_SILU", "ex2") != "tanh" else True, h4bf=True)


def _run_f4_8b(st, gu, h8, s):
    M = h8.shape[0]
    return _k8b_g3[(M,)](gu, h8, s, st["fac"], M, h8.shape[1], st["g_scale"], st["o_scale"], s, OB=SWZ_G3, DBG=False,
                         PERSIST=False, H4BF=F4_8B["h4bf"], EARLY=F4_8B["early"], TBF=F4_8B["tbf"], num_warps=16)


def _run_f4_32b(st, gu, h8, s):
    from hidden_kernels import hadamard_a_k32 as K
    return K.run_g12(st, gu, h8, s) if h8.shape[0] <= NUM_SMS else K.run_g18(st, gu, h8, s)


def _host_check(st, gu, h8, s):
    # raise in Python instead of launching on anything the kernels do not handle (a device fault drains the node)
    n = st["n"]
    if not (isinstance(gu, torch.Tensor) and isinstance(h8, torch.Tensor) and isinstance(s, torch.Tensor)):
        raise TypeError("gu, h8, s must be tensors")
    if gu.dtype != torch.bfloat16 or h8.dtype != torch.float8_e4m3fn or s.dtype != torch.float32:
        raise TypeError(f"dtypes: gu {gu.dtype} (bf16), h8 {h8.dtype} (float8_e4m3fn), s {s.dtype} (float32)")
    if not (gu.is_cuda and h8.is_cuda and s.is_cuda) or not (gu.device == h8.device == s.device):
        raise ValueError("gu, h8, s must be on the same CUDA device")
    if gu.dim() != 2 or h8.dim() != 2 or gu.shape[0] < 1 or gu.shape[1] != 2 * n or tuple(h8.shape) != (gu.shape[0], n):
        raise ValueError(f"shapes: gu {tuple(gu.shape)} must be (M, {2 * n}) with M >= 1, h8 {tuple(h8.shape)} (M, {n})")
    if gu.shape[0] * 2 * n >= 2 ** 62:
        raise ValueError("M too large")
    if not (gu.is_contiguous() and h8.is_contiguous()) or s.numel() < 1:
        raise ValueError("gu and h8 must be contiguous, s must have an element")
    if gu.data_ptr() % 16 or h8.data_ptr() % 16 or s.data_ptr() % 4:
        raise ValueError("gu and h8 must be 16-byte aligned, s 4-byte aligned")


def run(st, gu, h8, s):
    _host_check(st, gu, h8, s)
    v = st["variant"]
    is32 = st["n"] == C.MODELS["32B"]["n"]
    if v == "f4":
        return _run_f4_32b(st, gu, h8, s) if is32 else _run_f4_8b(st, gu, h8, s)
    if v == "f3":
        return _run_f4_32b(st, gu, h8, s) if is32 else _run_g2(st, gu, h8, s)
    if v in K32_VARIANTS:
        from hidden_kernels import hadamard_a_k32 as K
        return getattr(K, "run_" + v)(st, gu, h8, s)
    if v == "g5":
        return _run_g5(st, gu, h8, s)
    if v == "g9":
        return _run_g9(st, gu, h8, s)
    if v == "g7":
        return _run_g7(st, gu, h8, s)
    if v == "g10":
        return _run_g10(st, gu, h8, s)
    if v in G3_FAMILY:
        return _run_g3(st, gu, h8, s)
    return _run_g2(st, gu, h8, s) if v == "g2" else _run_g1(st, gu, h8, s) if v == "g1" else _run_t1(st, gu, h8, s)

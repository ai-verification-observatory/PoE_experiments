# Development module for kronecker_a, 32B (R x C = 160 x 160) Gluon kernel. Same interface as a kernel module.
# Transposed orientation, the [C, R] matrices are split by rows c between three consumer warpgroups (WG k owns rows
# [64k, 64k + 64); C is padded to 192 with zero rows of Q1^T / Q2^T, so WG2 computes 32 zero rows: 1.2x MMA work):
#   S1  W^T = Q1^T X^T      A = Q1^T rows (registers), B = X^T (SMEM, one region each for gate and up)
#   S2  G^T = W^T P1        A = W^T (registers), B = P1 (SMEM), in 5 column chunks of 32, SiLU per chunk
#   S3  B^T = H^T P2        A = H^T (registers), B = P2 (SMEM)
#   S4  Y^T = Q2^T B^T      A = Q2^T rows (registers), B = B^T (SMEM, all three warpgroups' rows)
# SMEM regions (~210 KB): X_g (50 KB), X_u (50 KB), R1 (60 KB: P1 -> B^T -> FP8 output staging), R2 (50 KB: P2).
# A 1-warp producer streams X_g, X_u, P1, P2 per token with TMA; the consumers hand regions back with mbarriers.
import os
import torch, triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import (tma, mbarrier, fence_async_shared, warpgroup_mma,
                                                              warpgroup_mma_wait)
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor
from hidden_kernels import common as CM

VARIANTS = ["kron"]
SHAPES = {"8B": (96, 128), "32B": (160, 160)}


def _mma(n, w=4):
    return gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[w, 1], instr_shape=[16, n, 16])


M128 = gl.constexpr(_mma(128))
M32 = gl.constexpr(_mma(32))
A128 = gl.constexpr(gl.DotOperandLayout(operand_index=0, parent=_mma(128), k_width=2))
A32 = gl.constexpr(gl.DotOperandLayout(operand_index=0, parent=_mma(32), k_width=2))
SW128 = gl.constexpr(gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=16, rank=2))
SW64 = gl.constexpr(gl.NVMMASharedLayout(swizzle_byte_width=64, element_bitwidth=16, rank=2))
SW64F8 = gl.constexpr(gl.NVMMASharedLayout(swizzle_byte_width=64, element_bitwidth=8, rank=2))


@gluon.jit
def _tanh(x):
    return gl.inline_asm_elementwise("tanh.approx.f32 $0, $1;", "=f,f", [x], dtype=gl.float32, is_pure=True, pack=1)


@gluon.jit
def _silu_mul(g, u):
    h = g * 0.5
    return (h + h * _tanh(h)) * u


@gluon.jit
def _load2d(ptr, R: gl.constexpr, Cn: gl.constexpr, stride, layout: gl.constexpr):
    r = gl.arange(0, R, layout=gl.SliceLayout(1, layout))
    c = gl.arange(0, Cn, layout=gl.SliceLayout(0, layout))
    return gl.load(ptr + r[:, None] * stride + c[None, :])


@gluon.jit
def _a(x, layout: gl.constexpr):
    return gl.convert_layout(x, layout, assert_trivial=True)


@gluon.jit
def _halves(x, H: gl.constexpr):
    # [64, 2H] -> two [64, H] (columns 0:H, H:2H), a split of register bits
    return gl.split(gl.permute(gl.reshape(x, [64, 2, H]), [0, 2, 1]))


@gluon.jit
def _t2(r2a, r2b, r2c, i: gl.constexpr):
    # P2 tile i = (kc, n) = (i // 5, i % 5) of 25, stored in allocations of 16 + 8 + 1 tiles [32, 32]
    if i < 16:
        return r2a.index(i)
    elif i < 24:
        return r2b.index(i - 16)
    else:
        return r2c.index(0)


# ---------------- producer ----------------
@gluon.jit
def _load_x(d128x64, d32x64, d128x32, d32x32, xa, xb, xc, xd, bar, row):
    # X half (160 rows r x 160 cols c') of one token, as K-major tiles: xa [2, 128, 64], xb [2, 32, 64], xc [128, 32],
    # xd [32, 32] (rows 0:128 | 128:160, cols 0:64 | 64:128 | 128:160)
    mbarrier.expect(bar, 160 * 160 * 2)
    for kb in gl.static_range(2):
        tma.async_load(d128x64, [row, kb * 64], bar, xa.index(kb))
        tma.async_load(d32x64, [row + 128, kb * 64], bar, xb.index(kb))
    tma.async_load(d128x32, [row, 128], bar, xc)
    tma.async_load(d32x32, [row + 128, 128], bar, xd)


@gluon.jit
def _producer32(d128x64, d32x64, d128x32, d32x32, p1_desc, p2_desc, xga, xgb, xgc, xgd, xua, xub, xuc, xud, r1, r2a,
                r2b, r2c, bars, M):
    pid = gl.program_id(0)
    G = gl.num_programs(0)
    n_my = (M - pid + G - 1) // G
    for it in range(n_my):
        row = (pid + it * G) * 320
        pp = (it + 1) & 1          # parity of the previous token's completion
        mbarrier.wait(bars.index(4), pp, pred=it > 0)       # xg_free
        _load_x(d128x64, d32x64, d128x32, d32x32, xga, xgb, xgc, xgd, bars.index(0), row)
        mbarrier.wait(bars.index(5), pp, pred=it > 0)       # xu_free
        _load_x(d128x64, d32x64, d128x32, d32x32, xua, xub, xuc, xud, bars.index(1), row + 160)
        mbarrier.wait(bars.index(6), pp, pred=it > 0)       # r1_free (staging of the previous token drained)
        mbarrier.expect(bars.index(2), 15 * 64 * 32 * 2)
        for kc in gl.static_range(3):
            for n in gl.static_range(5):
                tma.async_load(p1_desc, [kc * 64, n * 32], bars.index(2), r1.index(kc * 5 + n))
        mbarrier.wait(bars.index(7), pp, pred=it > 0)       # p2_free
        mbarrier.expect(bars.index(3), 25 * 32 * 32 * 2)
        for kc in gl.static_range(5):
            for n in gl.static_range(5):
                tma.async_load(p2_desc, [kc * 32, n * 32], bars.index(3), _t2(r2a, r2b, r2c, kc * 5 + n))


# ---------------- consumer (warpgroup wg owns rows [64 wg, 64 wg + 64) of the [C, R] matrices) ----------------
@gluon.jit
def _s1(q0, q1, q2, xa, xb, xc, xd):
    # W^T rows of this WG = Q1^T[rows, :] @ X^T: N = r split 128 | 32, K = c' split 64 | 64 | 32
    wa = warpgroup_mma(q0, xa.index(0).permute([1, 0]), gl.zeros([64, 128], gl.float32, M128), use_acc=False,
                       is_async=True)
    wa = warpgroup_mma(q1, xa.index(1).permute([1, 0]), wa, is_async=True)
    wa = warpgroup_mma(q2, xc.permute([1, 0]), wa, is_async=True)
    wb = warpgroup_mma(_a(q0, A32), xb.index(0).permute([1, 0]), gl.zeros([64, 32], gl.float32, M32), use_acc=False,
                       is_async=True)
    wb = warpgroup_mma(_a(q1, A32), xb.index(1).permute([1, 0]), wb, is_async=True)
    wb = warpgroup_mma(_a(q2, A32), xd.permute([1, 0]), wb, is_async=True)
    return warpgroup_mma_wait(0, deps=[wa, wb])


@gluon.jit
def _s1_split(q0, q1, q2, xa, xb, xc, xd):
    # as _s1, but the N = 128 and N = 32 tiles are waited and converted one after the other (lower register peak)
    wa = warpgroup_mma(q0, xa.index(0).permute([1, 0]), gl.zeros([64, 128], gl.float32, M128), use_acc=False,
                       is_async=True)
    wa = warpgroup_mma(q1, xa.index(1).permute([1, 0]), wa, is_async=True)
    wa = warpgroup_mma(q2, xc.permute([1, 0]), wa, is_async=True)
    wa = warpgroup_mma_wait(0, deps=[wa])
    w0, w1 = _halves(wa.to(gl.bfloat16), 64)
    wb = warpgroup_mma(_a(q0, A32), xb.index(0).permute([1, 0]), gl.zeros([64, 32], gl.float32, M32), use_acc=False,
                       is_async=True)
    wb = warpgroup_mma(_a(q1, A32), xb.index(1).permute([1, 0]), wb, is_async=True)
    wb = warpgroup_mma(_a(q2, A32), xd.permute([1, 0]), wb, is_async=True)
    wb = warpgroup_mma_wait(0, deps=[wb])
    return _a(w0, A32), _a(w1, A32), _a(wb.to(gl.bfloat16), A32)


@gluon.jit
def _kchunks(wa, wb):
    # [64, 128] | [64, 32] fp32 -> bf16 A operands for K-chunks 64 | 64 | 32
    w0, w1 = _halves(wa.to(gl.bfloat16), 64)
    return _a(w0, A32), _a(w1, A32), _a(wb.to(gl.bfloat16), A32)


@gluon.jit
def _s2chunk(g0, g1, g2, u0, u1, u2, r1, n: gl.constexpr):
    # columns [32n, 32n + 32) of G^T and U^T (K = r: 64 | 64 | 32), SiLU -> H^T chunk n (bf16 A operand of S3)
    z32 = gl.zeros([64, 32], gl.float32, M32)
    gn = warpgroup_mma(g0, r1.index(n), z32, use_acc=False, is_async=True)
    gn = warpgroup_mma(g1, r1.index(5 + n), gn, is_async=True)
    gn = warpgroup_mma(g2, r1.index(10 + n).slice(0, 32), gn, is_async=True)
    un = warpgroup_mma(u0, r1.index(n), z32, use_acc=False, is_async=True)
    un = warpgroup_mma(u1, r1.index(5 + n), un, is_async=True)
    un = warpgroup_mma(u2, r1.index(10 + n).slice(0, 32), un, is_async=True)
    gn, un = warpgroup_mma_wait(0, deps=[gn, un])
    return _a(_silu_mul(gn, un).to(gl.bfloat16), A32)


@gluon.jit
def _s3chunk(h0, h1, h2, h3, h4, r2a, r2b, r2c, n: gl.constexpr):
    # columns [32n, 32n + 32) of B^T = sum_kc H^T[:, kc] @ P2[kc, n]
    bn = warpgroup_mma(h0, _t2(r2a, r2b, r2c, n), gl.zeros([64, 32], gl.float32, M32), use_acc=False, is_async=True)
    bn = warpgroup_mma(h1, _t2(r2a, r2b, r2c, 5 + n), bn, is_async=True)
    bn = warpgroup_mma(h2, _t2(r2a, r2b, r2c, 10 + n), bn, is_async=True)
    bn = warpgroup_mma(h3, _t2(r2a, r2b, r2c, 15 + n), bn, is_async=True)
    bn = warpgroup_mma(h4, _t2(r2a, r2b, r2c, 20 + n), bn, is_async=True)
    return bn


@gluon.jit
def _s4chunk(q0, q1, q2, r1, n: gl.constexpr):
    # columns [32n, 32n + 32) of Y^T = sum_k Q2^T[:, k] @ B^T[k, n] (k: rows 0:64 | 64:128 | 128:160)
    yn = warpgroup_mma(q0, r1.index(n), gl.zeros([64, 32], gl.float32, M32), use_acc=False, is_async=True)
    yn = warpgroup_mma(q1, r1.index(5 + n), yn, is_async=True)
    yn = warpgroup_mma(q2, r1.index(10 + n).slice(0, 32), yn, is_async=True)
    return yn


@gluon.jit
def _stage(stg, yn, inv_s, wg: gl.constexpr, n: gl.constexpr):
    y8 = (yn * inv_s).to(gl.float8e4nv)                    # cvt.rn.satfinite: saturates to +-448
    stg.index(wg * 3 + n // 2).slice((n % 2) * 32, 32).permute([1, 0]).store(y8)


@gluon.jit
def _consumer32(xga, xgb, xgc, xgd, xua, xub, xuc, xud, r1, r2a, r2b, r2c, stg, bars, q1t_ptr, q2t_ptr, y64_desc, y32_desc,
                s_ptr, M, wg: gl.constexpr):
    D: gl.constexpr = 160
    pid = gl.program_id(0)
    G = gl.num_programs(0)
    n_my = (M - pid + G - 1) // G
    inv_s = 1.0 / gl.load(s_ptr)
    for it in range(n_my):
        t = pid + it * G
        ph = it & 1
        if it > 0:
            tma.store_wait(0)
            mbarrier.arrive(bars.index(6))                  # r1_free: staging of token it-1 has been read
        # ---- S1 (gate, then up)
        qb = q1t_ptr + wg * 64 * D
        q0 = _load2d(qb, 64, 64, D, A128)
        q1 = _load2d(qb + 64, 64, 64, D, A128)
        q2 = _load2d(qb + 128, 64, 32, D, A128)
        mbarrier.wait(bars.index(0), ph)                    # xg_full
        wa, wb = _s1(q0, q1, q2, xga, xgb, xgc, xgd)
        mbarrier.arrive(bars.index(4))                      # xg_free
        g0, g1, g2 = _kchunks(wa, wb)
        mbarrier.wait(bars.index(1), ph)                    # xu_full
        u0, u1, u2 = _s1_split(q0, q1, q2, xua, xub, xuc, xud)
        mbarrier.arrive(bars.index(5))                      # xu_free
        # ---- S2 in column chunks of 32 with SiLU per chunk -> H^T chunks (the K-chunks of S3)
        mbarrier.wait(bars.index(2), ph)                    # p1_full
        h0 = _s2chunk(g0, g1, g2, u0, u1, u2, r1, 0)
        h1 = _s2chunk(g0, g1, g2, u0, u1, u2, r1, 1)
        h2 = _s2chunk(g0, g1, g2, u0, u1, u2, r1, 2)
        h3 = _s2chunk(g0, g1, g2, u0, u1, u2, r1, 3)
        h4 = _s2chunk(g0, g1, g2, u0, u1, u2, r1, 4)
        mbarrier.arrive(bars.index(8))                      # s2_done (R1 may be overwritten once all arrived)
        # ---- S3
        mbarrier.wait(bars.index(3), ph)                    # p2_full
        b0 = _s3chunk(h0, h1, h2, h3, h4, r2a, r2b, r2c, 0)
        b1 = _s3chunk(h0, h1, h2, h3, h4, r2a, r2b, r2c, 1)
        b2 = _s3chunk(h0, h1, h2, h3, h4, r2a, r2b, r2c, 2)
        b3 = _s3chunk(h0, h1, h2, h3, h4, r2a, r2b, r2c, 3)
        b4 = _s3chunk(h0, h1, h2, h3, h4, r2a, r2b, r2c, 4)
        b0, b1, b2, b3, b4 = warpgroup_mma_wait(0, deps=[b0, b1, b2, b3, b4])
        mbarrier.arrive(bars.index(7))                      # p2_free
        qb2 = q2t_ptr + wg * 64 * D
        q0 = _load2d(qb2, 64, 64, D, A32)
        q1 = _load2d(qb2 + 64, 64, 64, D, A32)
        q2 = _load2d(qb2 + 128, 64, 32, D, A32)
        # ---- B^T rows of this WG -> R1 tiles (wg, n)
        mbarrier.wait(bars.index(8), ph)                    # s2_done: nobody reads P1 any more
        r1.index(wg * 5 + 0).store(b0.to(gl.bfloat16))
        r1.index(wg * 5 + 1).store(b1.to(gl.bfloat16))
        r1.index(wg * 5 + 2).store(b2.to(gl.bfloat16))
        r1.index(wg * 5 + 3).store(b3.to(gl.bfloat16))
        r1.index(wg * 5 + 4).store(b4.to(gl.bfloat16))
        fence_async_shared()
        mbarrier.arrive(bars.index(9))                      # b2_ready
        mbarrier.wait(bars.index(9), ph)
        # ---- S4
        y0 = _s4chunk(q0, q1, q2, r1, 0)
        y1 = _s4chunk(q0, q1, q2, r1, 1)
        y2 = _s4chunk(q0, q1, q2, r1, 2)
        y3 = _s4chunk(q0, q1, q2, r1, 3)
        y4 = _s4chunk(q0, q1, q2, r1, 4)
        y0, y1, y2, y3, y4 = warpgroup_mma_wait(0, deps=[y0, y1, y2, y3, y4])
        mbarrier.arrive(bars.index(10))                     # s4_done
        # ---- FP8 out: staging (aliases R1) [r, c'] tiles -> TMA store
        mbarrier.wait(bars.index(10), ph)
        _stage(stg, y0, inv_s, wg, 0)
        _stage(stg, y1, inv_s, wg, 1)
        _stage(stg, y2, inv_s, wg, 2)
        _stage(stg, y3, inv_s, wg, 3)
        _stage(stg, y4, inv_s, wg, 4)
        fence_async_shared()
        gl.barrier()
        tma.async_store(y64_desc, [t * D, wg * 64], stg.index(wg * 3 + 0))
        tma.async_store(y64_desc, [t * D + 64, wg * 64], stg.index(wg * 3 + 1))
        tma.async_store(y32_desc, [t * D + 128, wg * 64], stg.index(wg * 3 + 2).slice(0, 32))
    tma.store_wait(0)


@gluon.jit
def _k32ws(d128x64, d32x64, d128x32, d32x32, p1_desc, p2_desc, y64_desc, y32_desc, s_ptr, q1t_ptr, q2t_ptr, M):
    xga = gl.allocate_shared_memory(gl.bfloat16, [2, 128, 64], SW128)
    xgb = gl.allocate_shared_memory(gl.bfloat16, [2, 32, 64], SW128)
    xgc = gl.allocate_shared_memory(gl.bfloat16, [128, 32], SW64)
    xgd = gl.allocate_shared_memory(gl.bfloat16, [32, 32], SW64)
    xua = gl.allocate_shared_memory(gl.bfloat16, [2, 128, 64], SW128)
    xub = gl.allocate_shared_memory(gl.bfloat16, [2, 32, 64], SW128)
    xuc = gl.allocate_shared_memory(gl.bfloat16, [128, 32], SW64)
    xud = gl.allocate_shared_memory(gl.bfloat16, [32, 32], SW64)
    r1 = gl.allocate_shared_memory(gl.bfloat16, [16, 64, 32], SW64)    # 15 used: P1 / B^T tiles (kc, n)
    r2a = gl.allocate_shared_memory(gl.bfloat16, [16, 32, 32], SW64)   # P2 tiles (kc, n), 16 + 8 + 1
    r2b = gl.allocate_shared_memory(gl.bfloat16, [8, 32, 32], SW64)
    r2c = gl.allocate_shared_memory(gl.bfloat16, [1, 32, 32], SW64)
    stg = r1._reinterpret(gl.float8e4nv, [16, 64, 64], SW64F8)         # FP8 output staging (aliases R1)
    bars = gl.allocate_shared_memory(gl.int64, [16, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(4):
        mbarrier.init(bars.index(i), count=1)              # xg_full, xu_full, p1_full, p2_full
    for i in gl.static_range(4, 11):
        mbarrier.init(bars.index(i), count=3)              # xg_free, xu_free, r1_free, p2_free, s2_done, b2_ready, s4
    fence_async_shared()
    gl.barrier()
    gl.warp_specialize([
        (_consumer32, (xga, xgb, xgc, xgd, xua, xub, xuc, xud, r1, r2a, r2b, r2c, stg, bars, q1t_ptr, q2t_ptr, y64_desc, y32_desc,
                       s_ptr, M, 0)),
        (_consumer32, (xga, xgb, xgc, xgd, xua, xub, xuc, xud, r1, r2a, r2b, r2c, stg, bars, q1t_ptr, q2t_ptr, y64_desc, y32_desc,
                       s_ptr, M, 1)),
        (_consumer32, (xga, xgb, xgc, xgd, xua, xub, xuc, xud, r1, r2a, r2b, r2c, stg, bars, q1t_ptr, q2t_ptr, y64_desc, y32_desc,
                       s_ptr, M, 2)),
        (_producer32, (d128x64, d32x64, d128x32, d32x32, p1_desc, p2_desc, xga, xgb, xgc, xgd, xua, xub, xuc, xud, r1,
                       r2a, r2b, r2c, bars, M)),
    ], worker_num_warps=[4, 4, 1], worker_num_regs=[160, 160, 24])


def setup(key, variant):
    R, Cc = SHAPES[key]
    P1, Q1 = CM.haar(R, 1), CM.haar(Cc, 2)
    P2, Q2 = CM.haar(R, 3), CM.haar(Cc, 4)
    bf = torch.bfloat16
    st = dict(U=("kron", [P1, Q1]), V=("kron", [P2, Q2]), per_token=True, key=key, R=R, C=Cc, nprog=CM.NUM_SMS,
              descs={})
    q1t = torch.zeros(192, Cc, device=CM.DEV, dtype=bf); q1t[:Cc] = Q1.T.to(bf)
    q2t = torch.zeros(192, Cc, device=CM.DEV, dtype=bf); q2t[:Cc] = Q2.T.to(bf)
    st.update(q1t=q1t, q2t=q2t, p1=P1.contiguous().to(bf), p2=P2.contiguous().to(bf))
    st["p1_desc"] = TensorDescriptor(st["p1"], [R, R], [R, 1], [64, 32], SW64.value)
    st["p2_desc"] = TensorDescriptor(st["p2"], [R, R], [R, 1], [32, 32], SW64.value)
    return st


def _descs(st, gu, h8, M):
    key = (gu.data_ptr(), h8.data_ptr(), M)
    d = st["descs"].get(key)
    if d is None:
        g2 = gu.view(M * 320, 160)
        h2 = h8.view(M * 160, 160)
        d = (TensorDescriptor(g2, [M * 320, 160], [160, 1], [128, 64], SW128.value),
             TensorDescriptor(g2, [M * 320, 160], [160, 1], [32, 64], SW128.value),
             TensorDescriptor(g2, [M * 320, 160], [160, 1], [128, 32], SW64.value),
             TensorDescriptor(g2, [M * 320, 160], [160, 1], [32, 32], SW64.value),
             TensorDescriptor(h2, [M * 160, 160], [160, 1], [64, 64], SW64F8.value),
             TensorDescriptor(h2, [M * 160, 160], [160, 1], [32, 64], SW64F8.value))
        st["descs"][key] = d
    return d


def run(st, gu, h8, s):
    M = h8.shape[0]
    assert st["key"] == "32B"
    d = _descs(st, gu, h8, M)
    g = (min(M, st["nprog"]),)
    _k32ws[g](d[0], d[1], d[2], d[3], st["p1_desc"], st["p2_desc"], d[4], d[5], s, st["q1t"], st["q2t"], M,
              num_warps=4)

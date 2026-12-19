# kronecker_a 8B (R x C = 96 x 128) Gluon kernel "k8" = g6 (TMA factor loads by the producer) with g3's _mid (SPLIT=0). Same interface as a kernel module.
# Transposed orientation: the [C, R] matrices are split by rows between two consumer warpgroups (WG k owns rows c in
# [64k, 64k + 64)), M = 128 = C exactly (no padding):
#   S1  W^T = Q1^T X^T      A = Q1^T rows (registers, ldmatrix'ed from SMEM per token), B = X^T (SMEM, TMA ring)
#   S2  G^T = W^T P1        A = W^T (registers, straight from the S1 accumulators), B = P1 (SMEM)
#   S3  B^T = H^T P2        A = H^T = silu(G^T) * U^T (registers), B = P2 (SMEM)
#   S4  Y^T = Q2^T B^T      A = Q2^T rows (registers, resident), B = B^T (SMEM, both halves, exchanged via mbarrier)
# Warp-specialized: WG0 = default partition, WG1 = worker, 1 TMA producer warp (factors once, then the X ring).
# Each WG runs per token t: SiLU(t) + S3(t) + B(t) -> SMEM | S1(t+1) + S2(t+1) | S4(t) + FP8 out (SMEM staging + TMA
# store); the two WGs settle half a token apart, so one's MMA phases overlap the other's CUDA-core phases.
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
M64 = gl.constexpr(_mma(64))
M32 = gl.constexpr(_mma(32))
A128 = gl.constexpr(gl.DotOperandLayout(operand_index=0, parent=_mma(128), k_width=2))
A64 = gl.constexpr(gl.DotOperandLayout(operand_index=0, parent=_mma(64), k_width=2))
A32 = gl.constexpr(gl.DotOperandLayout(operand_index=0, parent=_mma(32), k_width=2))
SW128 = gl.constexpr(gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=16, rank=2))
SW64 = gl.constexpr(gl.NVMMASharedLayout(swizzle_byte_width=64, element_bitwidth=16, rank=2))
SW64F8 = gl.constexpr(gl.NVMMASharedLayout(swizzle_byte_width=64, element_bitwidth=8, rank=2))
NSLOT = gl.constexpr(2)


@gluon.jit
def _tanh(x):
    return gl.inline_asm_elementwise("tanh.approx.f32 $0, $1;", "=f,f", [x], dtype=gl.float32, is_pure=True, pack=1)


@gluon.jit
def _ex2(x):
    return gl.inline_asm_elementwise("ex2.approx.ftz.f32 $0, $1;", "=f,f", [x], dtype=gl.float32, is_pure=True, pack=1)


@gluon.jit
def _rcp(x):
    return gl.inline_asm_elementwise("rcp.approx.ftz.f32 $0, $1;", "=f,f", [x], dtype=gl.float32, is_pure=True, pack=1)


@gluon.jit
def _silu_mul(g, u):
    # silu(g) * u in FP32 as in baseline v2: silu(g) = g / (1 + exp(-g)) = g * rcp.approx(1 + ex2.approx(-g log2 e))
    # (large negative g gives -0, not NaN). The old tanh.approx form (h + h tanh(h), h = g / 2) is no longer allowed.
    return g * _rcp(1.0 + _ex2(g * -1.4426950408889634)) * u


@gluon.jit
def _clk(x):
    return gl.inline_asm_elementwise("mov.u64 $0, %clock64;", "=l,r", [x], dtype=gl.int64, is_pure=False, pack=1)


@gluon.jit
def _tr(tp, ev: gl.constexpr, it, TRACE: gl.constexpr):
    # timestamp event ev of iteration it (CTA 0 only, when TRACE)
    if TRACE:
        pid = gl.program_id(0)
        gl.store(tp + ev * 64 + it, _clk(pid), mask=(pid == 0) & (it < 64))


@gluon.jit
def _load2d(ptr, R: gl.constexpr, Cn: gl.constexpr, stride, layout: gl.constexpr):
    r = gl.arange(0, R, layout=gl.SliceLayout(1, layout))
    c = gl.arange(0, Cn, layout=gl.SliceLayout(0, layout))
    return gl.load(ptr + r[:, None] * stride + c[None, :])


@gluon.jit
def _a(x, layout: gl.constexpr):
    return gl.convert_layout(x, layout, assert_trivial=True)


# ---------------- producer: factors once, then the X ring ----------------
@gluon.jit
def _producer(xa_desc, xb_desc, q_desc, paa_desc, pab_desc, pba_desc, pbb_desc, xs, xt, q1s,
              p1aa, p1ab, p1ba, p1bb, p2aa, p2ab, p2ba, p2bb, fac, full, empty, M):
    # issue order: Q1^T tiles (fac[0]), X of the first token, P1 / P2 blocks (fac[1]), X of the next tokens.
    # q1s[wg * 2 + kb] = Q1^T[64 wg : 64 wg + 64, 64 kb : 64 kb + 64]; P2 blocks at row 96 of the stacked [P1; P2]
    pid = gl.program_id(0)
    G = gl.num_programs(0)
    n_my = (M - pid + G - 1) // G
    mbarrier.expect(fac.index(0), 4 * 64 * 64 * 2)
    for i in gl.static_range(4):
        tma.async_load(q_desc, [(i // 2) * 64, (i % 2) * 64], fac.index(0), q1s.index(i))
    _load_x(xa_desc, xb_desc, xs, xt, full.index(0), 0, pid * 192)
    fp = fac.index(1)
    mbarrier.expect(fp, 2 * (64 * 64 + 64 * 32 + 32 * 64 + 32 * 32) * 2)
    tma.async_load(paa_desc, [0, 0], fp, p1aa)
    tma.async_load(pab_desc, [0, 64], fp, p1ab)
    tma.async_load(pba_desc, [64, 0], fp, p1ba)
    tma.async_load(pbb_desc, [64, 64], fp, p1bb)
    tma.async_load(paa_desc, [96, 0], fp, p2aa)
    tma.async_load(pab_desc, [96, 64], fp, p2ab)
    tma.async_load(pba_desc, [160, 0], fp, p2ba)
    tma.async_load(pbb_desc, [160, 64], fp, p2bb)
    for it in range(1, n_my):
        s = it % NSLOT
        mbarrier.wait(empty.index(s), ((it // NSLOT) + 1) & 1, pred=it >= NSLOT)
        _load_x(xa_desc, xb_desc, xs, xt, full.index(s), s, (pid + it * G) * 192)


@gluon.jit
def _load_x(xa_desc, xb_desc, xs, xt, bar, s, row):
    # X of one token into ring slot s: per K-block kb, xs [128, 64] = g 0:64 | u 0:64, xt [64, 64] = g 64:96 | u 64:96
    mbarrier.expect(bar, 2 * 192 * 64 * 2)
    for kb in gl.static_range(2):
        d0 = xs.index(s * 2 + kb)
        d1 = xt.index(s * 2 + kb)
        tma.async_load(xa_desc, [row, kb * 64], bar, d0.slice(0, 64))
        tma.async_load(xa_desc, [row + 96, kb * 64], bar, d0.slice(64, 64))
        tma.async_load(xb_desc, [row + 64, kb * 64], bar, d1.slice(0, 32))
        tma.async_load(xb_desc, [row + 160, kb * 64], bar, d1.slice(32, 32))


# ---------------- consumer stages (per warpgroup, rows c in [64 wg, 64 wg + 64)) ----------------
@gluon.jit
def _rmul(x0, x1, paa, pab, pba, pbb):
    # [64, 96] (as [64,64] | [64,32]) @ P (96 x 96, blocks a = 0:64, b = 64:96), A operands from registers
    oa = warpgroup_mma(_a(x0, A64), paa, gl.zeros([64, 64], gl.float32, M64), use_acc=False, is_async=True)
    oa = warpgroup_mma(_a(x1, A64), pba, oa, is_async=True)
    ob = warpgroup_mma(_a(x0, A32), pab, gl.zeros([64, 32], gl.float32, M32), use_acc=False, is_async=True)
    ob = warpgroup_mma(_a(x1, A32), pbb, ob, is_async=True)
    return oa, ob


@gluon.jit
def _front(xs, xt, full, empty, it, q1s, wg: gl.constexpr, p1aa, p1ab, p1ba, p1bb, tp, TRACE: gl.constexpr,
           pbar=None, WAITP: gl.constexpr = False):
    # S1 + S2 of the token in X slot it % NSLOT -> G^T, U^T (fp32 accumulators: [64, 64] and [64, 32] each)
    s = it % NSLOT
    q1a = q1s.index(wg * 2 + 0).load(A128)
    q1b = q1s.index(wg * 2 + 1).load(A128)
    mbarrier.wait(full.index(s), (it // NSLOT) & 1)
    _tr(tp, 3, it - 1, TRACE)
    a0 = warpgroup_mma(q1a, xs.index(s * 2 + 0).permute([1, 0]), gl.zeros([64, 128], gl.float32, M128),
                       use_acc=False, is_async=True)
    a0 = warpgroup_mma(q1b, xs.index(s * 2 + 1).permute([1, 0]), a0, is_async=True)
    a1 = warpgroup_mma(_a(q1a, A64), xt.index(s * 2 + 0).permute([1, 0]), gl.zeros([64, 64], gl.float32, M64),
                       use_acc=False, is_async=True)
    a1 = warpgroup_mma(_a(q1b, A64), xt.index(s * 2 + 1).permute([1, 0]), a1, is_async=True)
    a0, a1 = warpgroup_mma_wait(0, deps=[a0, a1])
    _tr(tp, 4, it - 1, TRACE)
    mbarrier.arrive(empty.index(s))
    wg0, wu0 = gl.split(gl.permute(gl.reshape(a0, [64, 2, 64]), [0, 2, 1]))
    wg1, wu1 = gl.split(gl.permute(gl.reshape(a1, [64, 2, 32]), [0, 2, 1]))
    wg0 = wg0.to(gl.bfloat16)              # all four conversions before the S2 issue: the FP32 S1 accumulators
    wg1 = wg1.to(gl.bfloat16)              # die here (fewer live registers than converting the up half later)
    wu0 = wu0.to(gl.bfloat16)
    wu1 = wu1.to(gl.bfloat16)
    if WAITP:
        mbarrier.wait(pbar, 0)
    ga, gb = _rmul(wg0, wg1, p1aa, p1ab, p1ba, p1bb)
    ua, ub = _rmul(wu0, wu1, p1aa, p1ab, p1ba, p1bb)
    ga, gb, ua, ub = warpgroup_mma_wait(0, deps=[ga, gb, ua, ub])
    _tr(tp, 5, it - 1, TRACE)
    return ga, gb, ua, ub


@gluon.jit
def _mid(ga, gb, ua, ub, it, wg: gl.constexpr, p2aa, p2ab, p2ba, p2bb, b2a, b2b, b2full, tp, TRACE: gl.constexpr,
         SPLIT: gl.constexpr):
    # SiLU, S3, B^T half -> SMEM. SPLIT: issue the S3 half that needs columns 0:64 of H^T before the SiLU of 64:96
    # (g6; more registers live) instead of SiLU of both halves first (g3)
    _tr(tp, 0, it, TRACE)
    if SPLIT:
        ha = _silu_mul(ga, ua).to(gl.bfloat16)
        ba = warpgroup_mma(_a(ha, A64), p2aa, gl.zeros([64, 64], gl.float32, M64), use_acc=False, is_async=True)
        bb = warpgroup_mma(_a(ha, A32), p2ab, gl.zeros([64, 32], gl.float32, M32), use_acc=False, is_async=True)
        hb = _silu_mul(gb, ub).to(gl.bfloat16)
        ba = warpgroup_mma(_a(hb, A64), p2ba, ba, is_async=True)
        bb = warpgroup_mma(_a(hb, A32), p2bb, bb, is_async=True)
    else:
        ha = _silu_mul(ga, ua).to(gl.bfloat16)
        hb = _silu_mul(gb, ub).to(gl.bfloat16)
        ba, bb = _rmul(ha, hb, p2aa, p2ab, p2ba, p2bb)
    ba, bb = warpgroup_mma_wait(0, deps=[ba, bb])
    _tr(tp, 1, it, TRACE)
    buf = it % 2
    b2a.index(buf).slice(wg * 64, 64).store(ba.to(gl.bfloat16))
    b2b.index(buf).slice(wg * 64, 64).store(bb.to(gl.bfloat16))
    fence_async_shared()
    mbarrier.arrive(b2full.index(buf))
    _tr(tp, 2, it, TRACE)


@gluon.jit
def _back(it, t, q2a, q2b, b2a, b2b, b2full, ya_desc, yb_desc, ysa, ysb, inv_s, wg: gl.constexpr, tp,
          TRACE: gl.constexpr):
    # S4 for rows c' of this warpgroup, FP8 out through SMEM staging + TMA store
    buf = it % 2
    mbarrier.wait(b2full.index(buf), (it // 2) & 1)
    _tr(tp, 6, it, TRACE)
    ba = b2a.index(buf)
    bb = b2b.index(buf)
    ya = warpgroup_mma(q2a, ba.slice(0, 64), gl.zeros([64, 64], gl.float32, M64), use_acc=False, is_async=True)
    ya = warpgroup_mma(q2b, ba.slice(64, 64), ya, is_async=True)
    yb = warpgroup_mma(_a(q2a, A32), bb.slice(0, 64), gl.zeros([64, 32], gl.float32, M32), use_acc=False,
                       is_async=True)
    yb = warpgroup_mma(_a(q2b, A32), bb.slice(64, 64), yb, is_async=True)
    ya, yb = warpgroup_mma_wait(0, deps=[ya, yb])
    _tr(tp, 7, it, TRACE)
    ya8 = (ya * inv_s).to(gl.float8e4nv)   # cvt.rn.satfinite.e4m3x2: saturates to +-448 like the clamp
    yb8 = (yb * inv_s).to(gl.float8e4nv)
    tma.store_wait(0)                      # previous token's TMA store has finished reading the staging tiles
    ysa.permute([1, 0]).store(ya8)         # Y^T[c', r] -> staging[r, c']
    ysb.permute([1, 0]).store(yb8)
    fence_async_shared()
    gl.barrier()
    tma.async_store(ya_desc, [t * 96, wg * 64], ysa)
    tma.async_store(yb_desc, [t * 96 + 64, wg * 64], ysb)
    _tr(tp, 8, it, TRACE)


@gluon.jit
def _consumer(xs, xt, full, empty, fac, q1s, q2t_ptr, p1aa, p1ab, p1ba, p1bb, p2aa, p2ab, p2ba, p2bb, b2a, b2b,
              b2full, ya_desc, yb_desc, ysa, ysb, s_ptr, M, wg: gl.constexpr, trace_ptr, TRACE: gl.constexpr,
              SPLIT: gl.constexpr, EARLYP: gl.constexpr):
    tp = trace_ptr + wg * 12 * 64
    pid = gl.program_id(0)
    G = gl.num_programs(0)
    n_my = (M - pid + G - 1) // G
    inv_s = 1.0 / gl.load(s_ptr)
    _tr(tp, 9, 0, TRACE)
    q2a = _load2d(q2t_ptr + wg * 64 * 128, 64, 64, 128, A64)
    q2b = _load2d(q2t_ptr + wg * 64 * 128 + 64, 64, 64, 128, A64)
    mbarrier.wait(fac.index(0), 0)
    _tr(tp, 10, 0, TRACE)
    if EARLYP:
        mbarrier.wait(fac.index(1), 0)
        ga, gb, ua, ub = _front(xs, xt, full, empty, 0, q1s, wg, p1aa, p1ab, p1ba, p1bb, tp, TRACE)
    else:
        ga, gb, ua, ub = _front(xs, xt, full, empty, 0, q1s, wg, p1aa, p1ab, p1ba, p1bb, tp, TRACE, fac.index(1), True)
    for it in range(n_my):
        t = pid + it * G
        _mid(ga, gb, ua, ub, it, wg, p2aa, p2ab, p2ba, p2bb, b2a, b2b, b2full, tp, TRACE, SPLIT)
        if it + 1 < n_my:
            ga, gb, ua, ub = _front(xs, xt, full, empty, it + 1, q1s, wg, p1aa, p1ab, p1ba, p1bb, tp, TRACE)
        _back(it, t, q2a, q2b, b2a, b2b, b2full, ya_desc, yb_desc, ysa, ysb, inv_s, wg, tp, TRACE)
    tma.store_wait(0)


@gluon.jit
def _k8ws(xa_desc, xb_desc, ya_desc, yb_desc, q_desc, paa_desc, pab_desc, pba_desc, pbb_desc, s_ptr, q2t_ptr, M,
          trace_ptr, TRACE: gl.constexpr, SPLIT: gl.constexpr,
          EARLYP: gl.constexpr, WREGS: gl.constexpr):
    xs = gl.allocate_shared_memory(gl.bfloat16, [NSLOT * 2, 128, 64], SW128)
    xt = gl.allocate_shared_memory(gl.bfloat16, [NSLOT * 2, 64, 64], SW128)
    q1s = gl.allocate_shared_memory(gl.bfloat16, [4, 64, 64], SW128)
    p1aa = gl.allocate_shared_memory(gl.bfloat16, [64, 64], SW128)
    p1ab = gl.allocate_shared_memory(gl.bfloat16, [64, 32], SW64)
    p1ba = gl.allocate_shared_memory(gl.bfloat16, [32, 64], SW128)
    p1bb = gl.allocate_shared_memory(gl.bfloat16, [32, 32], SW64)
    p2aa = gl.allocate_shared_memory(gl.bfloat16, [64, 64], SW128)
    p2ab = gl.allocate_shared_memory(gl.bfloat16, [64, 32], SW64)
    p2ba = gl.allocate_shared_memory(gl.bfloat16, [32, 64], SW128)
    p2bb = gl.allocate_shared_memory(gl.bfloat16, [32, 32], SW64)
    b2a = gl.allocate_shared_memory(gl.bfloat16, [2, 128, 64], SW128)
    b2b = gl.allocate_shared_memory(gl.bfloat16, [2, 128, 32], SW64)
    ysa = gl.allocate_shared_memory(gl.float8e4nv, [2, 64, 64], SW64F8)
    ysb = gl.allocate_shared_memory(gl.float8e4nv, [2, 32, 64], SW64F8)
    full = gl.allocate_shared_memory(gl.int64, [NSLOT, 1], mbarrier.MBarrierLayout())
    empty = gl.allocate_shared_memory(gl.int64, [NSLOT, 1], mbarrier.MBarrierLayout())
    b2full = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    fac = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(NSLOT):
        mbarrier.init(full.index(i), count=1)
        mbarrier.init(empty.index(i), count=2)
    for i in gl.static_range(2):
        mbarrier.init(b2full.index(i), count=2)
    mbarrier.init(fac.index(0), count=1)
    mbarrier.init(fac.index(1), count=1)
    fence_async_shared()
    gl.barrier()
    gl.warp_specialize([
        (_consumer, (xs, xt, full, empty, fac, q1s, q2t_ptr, p1aa, p1ab, p1ba, p1bb, p2aa, p2ab, p2ba, p2bb, b2a, b2b,
                     b2full, ya_desc, yb_desc, ysa.index(0), ysb.index(0), s_ptr, M, 0, trace_ptr, TRACE, SPLIT, EARLYP)),
        (_consumer, (xs, xt, full, empty, fac, q1s, q2t_ptr, p1aa, p1ab, p1ba, p1bb, p2aa, p2ab, p2ba, p2bb, b2a, b2b,
                     b2full, ya_desc, yb_desc, ysa.index(1), ysb.index(1), s_ptr, M, 1, trace_ptr, TRACE, SPLIT, EARLYP)),
        (_producer, (xa_desc, xb_desc, q_desc, paa_desc, pab_desc, pba_desc, pbb_desc, xs, xt, q1s,
                     p1aa, p1ab, p1ba, p1bb, p2aa, p2ab, p2ba, p2bb, fac, full, empty, M)),
    ], worker_num_warps=[4, 1], worker_num_regs=[WREGS, 24])


def setup(key, variant):
    R, Cc = SHAPES[key]
    P1, Q1 = CM.haar(R, 1), CM.haar(Cc, 2)
    P2, Q2 = CM.haar(R, 3), CM.haar(Cc, 4)
    bf = torch.bfloat16
    st = dict(U=("kron", [P1, Q1]), V=("kron", [P2, Q2]), per_token=True, key=key, R=R, C=Cc, nprog=CM.NUM_SMS,
              descs={})
    st["q1t"] = Q1.T.contiguous().to(bf)
    st["q2t"] = Q2.T.contiguous().to(bf)
    st["p12"] = torch.cat([P1, P2], 0).contiguous().to(bf)               # [192, 96]: P1 rows 0:96, P2 rows 96:192
    st["q_desc"] = TensorDescriptor(st["q1t"], [128, 128], [128, 1], [64, 64], SW128.value)
    st["paa_desc"] = TensorDescriptor(st["p12"], [192, 96], [96, 1], [64, 64], SW128.value)
    st["pab_desc"] = TensorDescriptor(st["p12"], [192, 96], [96, 1], [64, 32], SW64.value)
    st["pba_desc"] = TensorDescriptor(st["p12"], [192, 96], [96, 1], [32, 64], SW128.value)
    st["pbb_desc"] = TensorDescriptor(st["p12"], [192, 96], [96, 1], [32, 32], SW64.value)
    st["trace"] = torch.zeros(2 * 12 * 64, device=CM.DEV, dtype=torch.int64)
    st["do_trace"] = int(os.environ.get("KA_TRACE", "0"))
    st["split"] = int(os.environ.get("KA_SPLIT", "0"))
    st["earlyp"] = int(os.environ.get("KA_EARLYP", "1"))
    st["wregs"] = int(os.environ.get("KA_WREGS", "248"))
    return st


def _descs(st, gu, h8, M):
    key = (gu.data_ptr(), h8.data_ptr(), M)
    d = st["descs"].get(key)
    if d is None:
        R, Cc = st["R"], st["C"]
        g2 = gu.view(M * 2 * R, Cc)
        h2 = h8.view(M * R, Cc)
        d = (TensorDescriptor(g2, [M * 2 * R, Cc], [Cc, 1], [64, 64], SW128.value),
             TensorDescriptor(g2, [M * 2 * R, Cc], [Cc, 1], [32, 64], SW128.value),
             TensorDescriptor(h2, [M * R, Cc], [Cc, 1], [64, 64], SW64F8.value),
             TensorDescriptor(h2, [M * R, Cc], [Cc, 1], [32, 64], SW64F8.value))
        st["descs"][key] = d
    return d


def run(st, gu, h8, s):
    M = h8.shape[0]
    xa, xb, ya, yb = _descs(st, gu, h8, M)
    g = (min(M, st["nprog"]),)
    _k8ws[g](xa, xb, ya, yb, st["q_desc"], st["paa_desc"], st["pab_desc"], st["pba_desc"], st["pbb_desc"], s,
             st["q2t"], M, st["trace"], TRACE=st["do_trace"], SPLIT=st["split"], EARLYP=st["earlyp"], WREGS=st["wregs"],
             num_warps=4)

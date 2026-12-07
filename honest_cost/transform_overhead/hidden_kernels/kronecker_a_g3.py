# Snapshot g3 (warp-specialized, TMA-store epilogue; 208.6 us @8B M=8192). Same interface as a kernel module.
# Transposed orientation for 8B (R x C = 96 x 128): the [C, R] matrices are split by rows between two consumer
# warpgroups (WG k owns rows c in [64k, 64k + 64)):
#   S1  W^T = Q1^T X^T      A = Q1^T half (registers, ldmatrix'ed from SMEM per token), B = X^T (SMEM, TMA ring)
#   S2  G^T = W^T P1        A = W^T (registers, straight from the S1 accumulators), B = P1 (SMEM)
#   S3  B^T = H^T P2        A = H^T = silu(G^T) * U^T (registers), B = P2 (SMEM)
#   S4  Y^T = Q2^T B^T      A = Q2^T half (registers, resident), B = B^T (SMEM, both halves, exchanged via mbarrier)
# g3: warp-specialized: WG0 = default partition, WG1 = worker, 1 TMA producer warp. WG0 runs S1/S2 of token t+1
# before S4 of token t ("ahead"), WG1 runs tokens in order, so their MMA and CUDA-core phases interleave.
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
LD = gl.constexpr(gl.BlockedLayout(size_per_thread=[1, 8], threads_per_warp=[4, 8], warps_per_cta=[4, 1], order=[1, 0]))
OUT = gl.constexpr(gl.BlockedLayout(size_per_thread=[16, 1], threads_per_warp=[4, 8], warps_per_cta=[1, 4], order=[0, 1]))
# output: each thread holds 16 consecutive c' (bytes) of one r; warp w keeps rows c' in [16w, 16w + 16) as in the MMA
# layout, so the conversion stays inside a warp
OUTW = gl.constexpr(gl.BlockedLayout(size_per_thread=[16, 1], threads_per_warp=[1, 32], warps_per_cta=[4, 1], order=[0, 1]))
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
def _load2d(ptr, R: gl.constexpr, Cn: gl.constexpr, stride, layout: gl.constexpr):
    r = gl.arange(0, R, layout=gl.SliceLayout(1, layout))
    c = gl.arange(0, Cn, layout=gl.SliceLayout(0, layout))
    return gl.load(ptr + r[:, None] * stride + c[None, :])


@gluon.jit
def _a(x, layout: gl.constexpr):
    return gl.convert_layout(x, layout, assert_trivial=True)


# ---------------- producer: X ring (per slot and K-block kb: [192, 64] = g 0:64 | u 0:64 | g 64:96 | u 64:96) --------
@gluon.jit
def _producer(xa_desc, xb_desc, xs, xt, full, empty, M):
    pid = gl.program_id(0)
    G = gl.num_programs(0)
    n_my = (M - pid + G - 1) // G
    for it in range(n_my):
        s = it % NSLOT
        mbarrier.wait(empty.index(s), ((it // NSLOT) + 1) & 1, pred=it >= NSLOT)
        bar = full.index(s)
        mbarrier.expect(bar, 2 * 192 * 64 * 2)
        row = (pid + it * G) * 192
        for kb in gl.static_range(2):
            d0 = xs.index(s * 2 + kb)
            d1 = xt.index(s * 2 + kb)
            tma.async_load(xa_desc, [row, kb * 64], bar, d0.slice(0, 64))
            tma.async_load(xa_desc, [row + 96, kb * 64], bar, d0.slice(64, 64))
            tma.async_load(xb_desc, [row + 64, kb * 64], bar, d1.slice(0, 32))
            tma.async_load(xb_desc, [row + 160, kb * 64], bar, d1.slice(32, 32))


# ---------------- consumer stages (per warpgroup, rows c in [64 wg, 64 wg + 64)) ----------------
@gluon.jit
def _front(xs, xt, full, empty, it, q1s, wg: gl.constexpr, p1aa, p1ab, p1ba, p1bb):
    # S1 + S2 of the token in X slot it % NSLOT -> G^T, U^T (fp32 accumulators: [64, 64] and [64, 32] each)
    s = it % NSLOT
    q1a = q1s.index(wg * 2 + 0).load(A128)
    q1b = q1s.index(wg * 2 + 1).load(A128)
    mbarrier.wait(full.index(s), (it // NSLOT) & 1)
    a0 = warpgroup_mma(q1a, xs.index(s * 2 + 0).permute([1, 0]), gl.zeros([64, 128], gl.float32, M128),
                       use_acc=False, is_async=True)
    a0 = warpgroup_mma(q1b, xs.index(s * 2 + 1).permute([1, 0]), a0, is_async=True)
    a1 = warpgroup_mma(_a(q1a, A64), xt.index(s * 2 + 0).permute([1, 0]), gl.zeros([64, 64], gl.float32, M64),
                       use_acc=False, is_async=True)
    a1 = warpgroup_mma(_a(q1b, A64), xt.index(s * 2 + 1).permute([1, 0]), a1, is_async=True)
    a0, a1 = warpgroup_mma_wait(0, deps=[a0, a1])
    mbarrier.arrive(empty.index(s))
    wg0, wu0 = gl.split(gl.permute(gl.reshape(a0, [64, 2, 64]), [0, 2, 1]))
    wg1, wu1 = gl.split(gl.permute(gl.reshape(a1, [64, 2, 32]), [0, 2, 1]))
    wg0 = wg0.to(gl.bfloat16)
    wg1 = wg1.to(gl.bfloat16)
    wu0 = wu0.to(gl.bfloat16)
    wu1 = wu1.to(gl.bfloat16)
    ga, gb = _rmul(wg0, wg1, p1aa, p1ab, p1ba, p1bb)
    ua, ub = _rmul(wu0, wu1, p1aa, p1ab, p1ba, p1bb)
    return warpgroup_mma_wait(0, deps=[ga, gb, ua, ub])


@gluon.jit
def _rmul(x0, x1, paa, pab, pba, pbb):
    # [64, 96] (as [64,64] | [64,32]) @ P (96 x 96, blocks a = 0:64, b = 64:96), A operands from registers
    oa = warpgroup_mma(_a(x0, A64), paa, gl.zeros([64, 64], gl.float32, M64), use_acc=False, is_async=True)
    oa = warpgroup_mma(_a(x1, A64), pba, oa, is_async=True)
    ob = warpgroup_mma(_a(x0, A32), pab, gl.zeros([64, 32], gl.float32, M32), use_acc=False, is_async=True)
    ob = warpgroup_mma(_a(x1, A32), pbb, ob, is_async=True)
    return oa, ob


@gluon.jit
def _mid(ga, gb, ua, ub, it, wg: gl.constexpr, p2aa, p2ab, p2ba, p2bb, b2a, b2b, b2full, ABL: gl.constexpr):
    # SiLU, S3, B^T half -> SMEM, signal
    if ABL & 1:
        ha = (ga * ua).to(gl.bfloat16)
        hb = (gb * ub).to(gl.bfloat16)
    else:
        ha = _silu_mul(ga, ua).to(gl.bfloat16)
        hb = _silu_mul(gb, ub).to(gl.bfloat16)
    ba, bb = _rmul(ha, hb, p2aa, p2ab, p2ba, p2bb)
    ba, bb = warpgroup_mma_wait(0, deps=[ba, bb])
    buf = it % 2
    b2a.index(buf).slice(wg * 64, 64).store(ba.to(gl.bfloat16))
    b2b.index(buf).slice(wg * 64, 64).store(bb.to(gl.bfloat16))
    fence_async_shared()
    mbarrier.arrive(b2full.index(buf))


@gluon.jit
def _back(it, t, q2a, q2b, b2a, b2b, b2full, ya_desc, yb_desc, ysa, ysb, inv_s, wg: gl.constexpr,
          ABL: gl.constexpr):
    # S4 for rows c' of this warpgroup, FP8 out
    N: gl.constexpr = 12288
    buf = it % 2
    mbarrier.wait(b2full.index(buf), (it // 2) & 1)
    ba = b2a.index(buf)
    bb = b2b.index(buf)
    ya = warpgroup_mma(q2a, ba.slice(0, 64), gl.zeros([64, 64], gl.float32, M64), use_acc=False, is_async=True)
    ya = warpgroup_mma(q2b, ba.slice(64, 64), ya, is_async=True)
    yb = warpgroup_mma(_a(q2a, A32), bb.slice(0, 64), gl.zeros([64, 32], gl.float32, M32), use_acc=False,
                       is_async=True)
    yb = warpgroup_mma(_a(q2b, A32), bb.slice(64, 64), yb, is_async=True)
    ya, yb = warpgroup_mma_wait(0, deps=[ya, yb])
    ya8 = gl.clamp(ya * inv_s, -448.0, 448.0).to(gl.float8e4nv)
    yb8 = gl.clamp(yb * inv_s, -448.0, 448.0).to(gl.float8e4nv)
    tma.store_wait(0)                      # previous token's TMA store has finished reading the staging tiles
    ysa.permute([1, 0]).store(ya8)         # Y^T[c', r] -> staging[r, c']
    ysb.permute([1, 0]).store(yb8)
    fence_async_shared()
    gl.barrier()
    if (ABL & 2) == 0:
        tma.async_store(ya_desc, [t * 96, wg * 64], ysa)
        tma.async_store(yb_desc, [t * 96 + 64, wg * 64], ysb)


@gluon.jit
def _consumer(xs, xt, full, empty, q1s, q2t_ptr, p1aa, p1ab, p1ba, p1bb, p2aa, p2ab, p2ba, p2bb, b2a, b2b, b2full,
              ya_desc, yb_desc, ysa, ysb, s_ptr, M, wg: gl.constexpr, AHEAD: gl.constexpr, ABL: gl.constexpr):
    pid = gl.program_id(0)
    G = gl.num_programs(0)
    n_my = (M - pid + G - 1) // G
    inv_s = 1.0 / gl.load(s_ptr)
    q2a = _load2d(q2t_ptr + wg * 64 * 128, 64, 64, 128, A64)
    q2b = _load2d(q2t_ptr + wg * 64 * 128 + 64, 64, 64, 128, A64)
    ga, gb, ua, ub = _front(xs, xt, full, empty, 0, q1s, wg, p1aa, p1ab, p1ba, p1bb)
    for it in range(n_my):
        t = pid + it * G
        _mid(ga, gb, ua, ub, it, wg, p2aa, p2ab, p2ba, p2bb, b2a, b2b, b2full, ABL)
        if AHEAD:
            if it + 1 < n_my:
                ga, gb, ua, ub = _front(xs, xt, full, empty, it + 1, q1s, wg, p1aa, p1ab, p1ba, p1bb)
            _back(it, t, q2a, q2b, b2a, b2b, b2full, ya_desc, yb_desc, ysa, ysb, inv_s, wg, ABL)
        else:
            _back(it, t, q2a, q2b, b2a, b2b, b2full, ya_desc, yb_desc, ysa, ysb, inv_s, wg, ABL)
            if it + 1 < n_my:
                ga, gb, ua, ub = _front(xs, xt, full, empty, it + 1, q1s, wg, p1aa, p1ab, p1ba, p1bb)
    tma.store_wait(0)


@gluon.jit
def _k8ws(xa_desc, xb_desc, ya_desc, yb_desc, s_ptr, q1t_ptr, p1_ptr, p2_ptr, q2t_ptr, M, ABL: gl.constexpr,
          AH0: gl.constexpr, AH1: gl.constexpr):
    R: gl.constexpr = 96
    xs = gl.allocate_shared_memory(gl.bfloat16, [NSLOT * 2, 128, 64], SW128)
    xt = gl.allocate_shared_memory(gl.bfloat16, [NSLOT * 2, 64, 64], SW128)
    full = gl.allocate_shared_memory(gl.int64, [NSLOT, 1], mbarrier.MBarrierLayout())
    empty = gl.allocate_shared_memory(gl.int64, [NSLOT, 1], mbarrier.MBarrierLayout())
    b2full = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(NSLOT):
        mbarrier.init(full.index(i), count=1)
        mbarrier.init(empty.index(i), count=2)
    for i in gl.static_range(2):
        mbarrier.init(b2full.index(i), count=2)
    # Q1^T halves: [wg * 2 + kb] = Q1^T[64 wg : 64 wg + 64, 64 kb : 64 kb + 64]
    q1s = gl.allocate_shared_memory(gl.bfloat16, [4, 64, 64], SW128)
    for i in gl.static_range(4):
        q1s.index(i).store(_load2d(q1t_ptr + (i // 2) * 64 * 128 + (i % 2) * 64, 64, 64, 128, LD))
    p1aa = gl.allocate_shared_memory(gl.bfloat16, [64, 64], SW128, _load2d(p1_ptr, 64, 64, R, LD))
    p1ab = gl.allocate_shared_memory(gl.bfloat16, [64, 32], SW64, _load2d(p1_ptr + 64, 64, 32, R, LD))
    p1ba = gl.allocate_shared_memory(gl.bfloat16, [32, 64], SW128, _load2d(p1_ptr + 64 * R, 32, 64, R, LD))
    p1bb = gl.allocate_shared_memory(gl.bfloat16, [32, 32], SW64, _load2d(p1_ptr + 64 * R + 64, 32, 32, R, LD))
    p2aa = gl.allocate_shared_memory(gl.bfloat16, [64, 64], SW128, _load2d(p2_ptr, 64, 64, R, LD))
    p2ab = gl.allocate_shared_memory(gl.bfloat16, [64, 32], SW64, _load2d(p2_ptr + 64, 64, 32, R, LD))
    p2ba = gl.allocate_shared_memory(gl.bfloat16, [32, 64], SW128, _load2d(p2_ptr + 64 * R, 32, 64, R, LD))
    p2bb = gl.allocate_shared_memory(gl.bfloat16, [32, 32], SW64, _load2d(p2_ptr + 64 * R + 64, 32, 32, R, LD))
    b2a = gl.allocate_shared_memory(gl.bfloat16, [2, 128, 64], SW128)
    b2b = gl.allocate_shared_memory(gl.bfloat16, [2, 128, 32], SW64)
    ysa = gl.allocate_shared_memory(gl.float8e4nv, [2, 64, 64], SW64F8)
    ysb = gl.allocate_shared_memory(gl.float8e4nv, [2, 32, 64], SW64F8)
    fence_async_shared()
    gl.barrier()
    gl.warp_specialize([
        (_consumer, (xs, xt, full, empty, q1s, q2t_ptr, p1aa, p1ab, p1ba, p1bb, p2aa, p2ab, p2ba, p2bb, b2a, b2b,
                     b2full, ya_desc, yb_desc, ysa.index(0), ysb.index(0), s_ptr, M, 0, AH0, ABL)),
        (_consumer, (xs, xt, full, empty, q1s, q2t_ptr, p1aa, p1ab, p1ba, p1bb, p2aa, p2ab, p2ba, p2bb, b2a, b2b,
                     b2full, ya_desc, yb_desc, ysa.index(1), ysb.index(1), s_ptr, M, 1, AH1, ABL)),
        (_producer, (xa_desc, xb_desc, xs, xt, full, empty, M)),
    ], worker_num_warps=[4, 1], worker_num_regs=[232, 24])


def setup(key, variant):
    R, Cc = SHAPES[key]
    P1, Q1 = CM.haar(R, 1), CM.haar(Cc, 2)
    P2, Q2 = CM.haar(R, 3), CM.haar(Cc, 4)
    bf = torch.bfloat16
    st = dict(U=("kron", [P1, Q1]), V=("kron", [P2, Q2]), per_token=True, key=key, R=R, C=Cc,
              q1t=Q1.T.contiguous().to(bf), p1=P1.contiguous().to(bf), p2=P2.contiguous().to(bf),
              q2t=Q2.T.contiguous().to(bf), nprog=CM.NUM_SMS, descs={})
    st["abl"] = int(os.environ.get("KA_ABL", "0"))
    st["ah"] = tuple(int(x) for x in os.environ.get("KA_AH", "1,0").split(","))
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
    _k8ws[g](xa, xb, ya, yb, s, st["q1t"], st["p1"], st["p2"], st["q2t"], M, ABL=st["abl"], AH0=st["ah"][0],
             AH1=st["ah"][1], num_warps=4)

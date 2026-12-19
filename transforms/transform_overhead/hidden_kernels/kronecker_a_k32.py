# kronecker_a, 32B (R x C = 160 x 160): two persistent warp-specialized Gluon kernels, one token per CTA iteration.
#   K1 (S1, S2, SiLU):  W = X Q1 (X = [Xg; Xu], 320 x 160), G = P1^T Wg, U = P1^T Wu, H = silu(G) * U -> BF16 scratch
#   K2 (S3, S4, FP8):   B = P2^T H, Y = B Q2, h8 = fp8(Y / s)
# Why two kernels: all four 160 x 160 BF16 factors (205 KB) plus one token's data (102 KB) do not fit in one SM's shared
# memory, and splitting the work at H (the smallest intermediate, 2 bytes / element) lets each kernel keep its factors
# resident. Cost: H goes through global memory (+4 bytes / element of traffic).
# wgmma M is 64 rows per warpgroup, and 160 = 2.5 x 64:
#   S1  A = X row tiles (SMEM, TMA ring; 320 rows = 5 tiles, no padding), B = Q1 (SMEM, resident), N = 64 | 64 | 32
#   S2  A = P1^T rows (registers, resident; 3 warpgroups x 64 rows = 192, rows 160..191 zero: 1.2x MMA work),
#       B = W (SMEM, written by S1; MN-major, K = r), N = c in chunks 64 | 64 | 32, SiLU per chunk, H stored to global
#   S3  A = P2^T rows (registers, resident, padded to 192 like P1^T), B = H (SMEM, TMA ring, 5 column tiles of 32)
#   S4  A = S3's output chunk (registers, K = 32 per chunk), B = Q2 rows (SMEM, resident), N = 64 | 64 | 32
# MMA work per token: 8.2M (S1) + 9.8M (S2) + 4.9M (S3) + 4.9M (S4) = 27.9M multiply-adds (1.13x the 24.6M of the
# declared factorisation: the padding of S2-S4).
import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import (tma, mbarrier, fence_async_shared, warpgroup_mma,
                                                              warpgroup_mma_wait)
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor
from hidden_kernels import common as CM

VARIANTS = ["kron"]
D = 160                 # R = C = 160
NTOK = D * D            # elements per token (n = 25600)
D_ = gl.constexpr(D)
NTOK_ = gl.constexpr(NTOK)


def _mma(n, w=4):
    return gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[w, 1], instr_shape=[16, n, 16])


M64 = gl.constexpr(_mma(64))
M32 = gl.constexpr(_mma(32))
A64 = gl.constexpr(gl.DotOperandLayout(operand_index=0, parent=_mma(64), k_width=2))
A32 = gl.constexpr(gl.DotOperandLayout(operand_index=0, parent=_mma(32), k_width=2))
SW128 = gl.constexpr(gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=16, rank=2))
SW64 = gl.constexpr(gl.NVMMASharedLayout(swizzle_byte_width=64, element_bitwidth=16, rank=2))
SW64F8 = gl.constexpr(gl.NVMMASharedLayout(swizzle_byte_width=64, element_bitwidth=8, rank=2))
SW32F8 = gl.constexpr(gl.NVMMASharedLayout(swizzle_byte_width=32, element_bitwidth=8, rank=2))


@gluon.jit
def _tanh(x):
    return gl.inline_asm_elementwise("tanh.approx.f32 $0, $1;", "=f,f", [x], dtype=gl.float32, is_pure=True, pack=1)


@gluon.jit
def _silu_mul(g, u):
    # silu(g) * u = (h + h tanh(h)) * u with h = g / 2   (sigmoid(g) = (1 + tanh(g / 2)) / 2)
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
def _store_rows(base, val, wg: gl.constexpr, c0: gl.constexpr, NC: gl.constexpr, layout: gl.constexpr):
    # val [64, NC] (rows 64 wg + i, columns c0 + j) -> base[(64 wg + i) * 160 + c0 + j] for rows < 160 (masked)
    r = gl.arange(0, 64, layout=gl.SliceLayout(1, layout)) + wg * 64
    c = gl.arange(0, NC, layout=gl.SliceLayout(0, layout)) + c0
    off = r[:, None] * D_ + c[None, :]
    gl.store(base + off, val, mask=(r[:, None] < D_) & (c[None, :] < D_))


@gluon.jit
def _tma_out(val, stg, d64, d32, row0, col, FULL: gl.constexpr):
    # val [64, N] -> staging -> TMA store at (row0, col); FULL = False: store only the first 32 rows (the M tile of
    # rows 128:192, whose rows 160:192 are the zero padding)
    tma.store_wait(0)                       # the previous store from this staging buffer has been read
    stg.store(val)
    fence_async_shared()
    gl.barrier()
    if FULL:
        tma.async_store(d64, [row0, col], stg)
    else:
        tma.async_store(d32, [row0, col], stg.slice(0, 32))


@gluon.jit
def _halves(x, H: gl.constexpr):
    # [64, 2H] -> two [64, H] (columns 0:H, H:2H), a split of register bits
    return gl.split(gl.permute(gl.reshape(x, [64, 2, H]), [0, 2, 1]))


# ================= K1: S1 + S2 + SiLU =================
# X tiles of a token (64 rows of [g | u] x 160 columns c', three K pieces c' 0:64 | 64:128 | 128:160):
#   tile 0 = g rows 0:64, tile 1 = g rows 64:128, tile 2 = g rows 128:160 + u rows 128:160, tile 3 = u 0:64, 4 = u 64:128
# so G and U take the same K split of r (0:64 | 64:128 | 128:160) and share one set of P1^T fragments.
@gluon.jit
def _load_xtile(x64, x32, x64s, x32s, xa, xb, xc, bar, row0, i: gl.constexpr):
    if i == 2:
        tma.async_load(x64s, [row0 + 128, 0], bar, xa.slice(0, 32))
        tma.async_load(x64s, [row0 + 128, 64], bar, xb.slice(0, 32))
        tma.async_load(x32s, [row0 + 128, 128], bar, xc.slice(0, 32))
        tma.async_load(x64s, [row0 + 288, 0], bar, xa.slice(32, 32))
        tma.async_load(x64s, [row0 + 288, 64], bar, xb.slice(32, 32))
        tma.async_load(x32s, [row0 + 288, 128], bar, xc.slice(32, 32))
    elif i < 2:
        tma.async_load(x64, [row0 + i * 64, 0], bar, xa)
        tma.async_load(x64, [row0 + i * 64, 64], bar, xb)
        tma.async_load(x32, [row0 + i * 64, 128], bar, xc)
    else:
        tma.async_load(x64, [row0 + 160 + (i - 3) * 64, 0], bar, xa)
        tma.async_load(x64, [row0 + 160 + (i - 3) * 64, 64], bar, xb)
        tma.async_load(x32, [row0 + 160 + (i - 3) * 64, 128], bar, xc)


@gluon.jit
def _k1_producer(x64, x32, x64s, x32s, q64, q64s, q32, q32s, xa, xb, xc, qa01, qa2, qb01, qb2, qc01, qc2, full, empty,
                 qbar, M, NS: gl.constexpr):
    pid = gl.program_id(0)
    G = gl.num_programs(0)
    n_my = (M - pid + G - 1) // G
    # Q1 [c', c]: K pieces (rows) 0:64 | 64:128 | 128:160, N pieces (columns) a 0:64 | b 64:128 | c 128:160
    mbarrier.expect(qbar, D_ * D_ * 2)
    for k in gl.static_range(2):
        tma.async_load(q64, [64 * k, 0], qbar, qa01.index(k))
        tma.async_load(q64, [64 * k, 64], qbar, qb01.index(k))
        tma.async_load(q32, [64 * k, 128], qbar, qc01.index(k))
    tma.async_load(q64s, [128, 0], qbar, qa2)
    tma.async_load(q64s, [128, 64], qbar, qb2)
    tma.async_load(q32s, [128, 128], qbar, qc2)
    for it in range(n_my):
        row0 = (pid + it * G) * (2 * D_)
        for i in gl.static_range(5):
            g = it * 5 + i
            s = g % NS
            mbarrier.wait(empty.index(s), ((g // NS) + 1) & 1, pred=g >= NS)
            bar = full.index(s)
            mbarrier.expect(bar, 64 * D_ * 2)
            _load_xtile(x64, x32, x64s, x32s, xa.index(s), xb.index(s), xc.index(s), bar, row0, i)


@gluon.jit
def _k1_consumer(xa, xb, xc, qa01, qa2, qb01, qb2, qc01, qc2, w0, w1, w2, full, empty, qbar, wfull, wfree, p1t_ptr,
                 ho64, ho32, stg, M, wg: gl.constexpr, NS: gl.constexpr, ABL: gl.constexpr):
    # two consumer warpgroups. S1: X tiles g = 5 it + i with g % 2 == wg. S2: M tile wg (P1^T rows 64 wg : 64 wg + 64)
    # every token, M tile 2 (rows 128:192, zero beyond 160) on alternate tokens; P1^T fragments of both tiles resident
    pid = gl.program_id(0)
    G = gl.num_programs(0)
    n_my = (M - pid + G - 1) // G
    pb = p1t_ptr + wg * 64 * D_
    pf0 = _load2d(pb, 64, 64, D_, A64)
    pf1 = _load2d(pb + 64, 64, 64, D_, A64)
    pf2 = _load2d(pb + 128, 64, 32, D_, A64)
    pb = p1t_ptr + 128 * D_
    pt0 = _load2d(pb, 64, 64, D_, A64)
    pt1 = _load2d(pb + 64, 64, 64, D_, A64)
    pt2 = _load2d(pb + 128, 64, 32, D_, A64)
    mbarrier.wait(qbar, 0)
    for it in range(n_my):
        t = pid + it * G
        ph = it & 1
        # ---- S1: W tile i = X tile i @ Q1
        for i in gl.static_range(5):
            g = it * 5 + i
            if g % 2 == wg:
                s = g % NS
                mbarrier.wait(full.index(s), (g // NS) & 1)
                xas = xa.index(s)
                xbs = xb.index(s)
                xcs = xc.index(s)
                if (ABL & 4) != 0:   # development ablation: S1 MMAs on one K piece only
                    xbs = xas
                a0 = warpgroup_mma(xas, qa01.index(0), gl.zeros([64, 64], gl.float32, M64), use_acc=False,
                                   is_async=True)
                a0 = warpgroup_mma(xbs, qa01.index(1), a0, is_async=True)
                a0 = warpgroup_mma(xcs, qa2, a0, is_async=True)
                a1 = warpgroup_mma(xas, qb01.index(0), gl.zeros([64, 64], gl.float32, M64), use_acc=False,
                                   is_async=True)
                a1 = warpgroup_mma(xbs, qb01.index(1), a1, is_async=True)
                a1 = warpgroup_mma(xcs, qb2, a1, is_async=True)
                a2 = warpgroup_mma(xas, qc01.index(0), gl.zeros([64, 32], gl.float32, M32), use_acc=False,
                                   is_async=True)
                a2 = warpgroup_mma(xbs, qc01.index(1), a2, is_async=True)
                a2 = warpgroup_mma(xcs, qc2, a2, is_async=True)
                a0, a1, a2 = warpgroup_mma_wait(0, deps=[a0, a1, a2])
                mbarrier.arrive(empty.index(s))
                mbarrier.wait(wfree, ph ^ 1, pred=it > 0)        # S2 of the previous token is done with W
                w0.index(i).store(a0.to(gl.bfloat16))
                w1.index(i).store(a1.to(gl.bfloat16))
                w2.index(i).store(a2.to(gl.bfloat16))
                fence_async_shared()
                mbarrier.arrive(wfull)
        mbarrier.wait(wfull, ph)                                  # all 5 W tiles of this token stored
        # ---- S2 + SiLU
        _s2_tile(pf0, pf1, pf2, w0, w1, w2, wfree, stg, ho64, ho32, t * D_ + wg * 64, True, ABL)
        if it % 2 == wg:
            _s2_tile(pt0, pt1, pt2, w0, w1, w2, wfree, stg, ho64, ho32, t * D_ + 128, False, ABL)
    tma.store_wait(0)


@gluon.jit
def _s2_tile(pa0, pa1, pa2, w0, w1, w2, wfree, stg, ho64, ho32, hrow, FULL: gl.constexpr, ABL: gl.constexpr):
    # one M tile of S2 (64 rows r' of G, U), column chunks c 0:64 | 64:128 | 128:160, SiLU, H -> TMA stores
    if (ABL & 2) == 0:
        g0, u0 = _s2(pa0, pa1, pa2, w0, M64, A64, 64)
        g0, u0 = warpgroup_mma_wait(0, deps=[g0, u0])
        if (ABL & 1) == 0:
            h0, h1 = _halves(_silu_mul(g0, u0).to(gl.bfloat16), 32)
            _tma_out(h0, stg, ho64, ho32, hrow, 0, FULL)
            _tma_out(h1, stg, ho64, ho32, hrow, 32, FULL)
        g1, u1 = _s2(pa0, pa1, pa2, w1, M64, A64, 64)
        g1, u1 = warpgroup_mma_wait(0, deps=[g1, u1])
        if (ABL & 1) == 0:
            h0, h1 = _halves(_silu_mul(g1, u1).to(gl.bfloat16), 32)
            _tma_out(h0, stg, ho64, ho32, hrow, 64, FULL)
            _tma_out(h1, stg, ho64, ho32, hrow, 96, FULL)
        g2, u2 = _s2(pa0, pa1, pa2, w2, M32, A32, 32)
        g2, u2 = warpgroup_mma_wait(0, deps=[g2, u2])
        mbarrier.arrive(wfree)                                    # this tile no longer reads W
        if (ABL & 1) == 0:
            _tma_out(_silu_mul(g2, u2).to(gl.bfloat16), stg, ho64, ho32, hrow, 128, FULL)
    else:
        mbarrier.arrive(wfree)


@gluon.jit
def _s2(pa0, pa1, pa2, w, LM: gl.constexpr, LA: gl.constexpr, N: gl.constexpr):
    # G chunk = P1^T rows @ Wg[:, chunk] (K = r: tile 0 | tile 1 | tile 2 rows 0:32),
    # U chunk = P1^T rows @ Wu[:, chunk] (K = r: tile 3 | tile 4 | tile 2 rows 32:64)
    gg = warpgroup_mma(_a(pa0, LA), w.index(0), gl.zeros([64, N], gl.float32, LM), use_acc=False, is_async=True)
    gg = warpgroup_mma(_a(pa1, LA), w.index(1), gg, is_async=True)
    gg = warpgroup_mma(_a(pa2, LA), w.index(2).slice(0, 32), gg, is_async=True)
    uu = warpgroup_mma(_a(pa0, LA), w.index(3), gl.zeros([64, N], gl.float32, LM), use_acc=False, is_async=True)
    uu = warpgroup_mma(_a(pa1, LA), w.index(4), uu, is_async=True)
    uu = warpgroup_mma(_a(pa2, LA), w.index(2).slice(32, 32), uu, is_async=True)
    return gg, uu


@gluon.jit
def _k1(x64, x32, x64s, x32s, q64, q64s, q32, q32s, p1t_ptr, ho64, ho32, M, NS: gl.constexpr, WREGS: gl.constexpr,
        ABL: gl.constexpr):
    xa = gl.allocate_shared_memory(gl.bfloat16, [NS, 64, 64], SW128)    # X tile, c' 0:64
    xb = gl.allocate_shared_memory(gl.bfloat16, [NS, 64, 64], SW128)    # c' 64:128
    xc = gl.allocate_shared_memory(gl.bfloat16, [NS, 64, 32], SW64)     # c' 128:160
    qa01 = gl.allocate_shared_memory(gl.bfloat16, [2, 64, 64], SW128)   # Q1 rows 0:128 (2 K pieces), columns 0:64
    qa2 = gl.allocate_shared_memory(gl.bfloat16, [32, 64], SW128)       # rows 128:160
    qb01 = gl.allocate_shared_memory(gl.bfloat16, [2, 64, 64], SW128)   # columns 64:128
    qb2 = gl.allocate_shared_memory(gl.bfloat16, [32, 64], SW128)
    qc01 = gl.allocate_shared_memory(gl.bfloat16, [2, 64, 32], SW64)    # columns 128:160
    qc2 = gl.allocate_shared_memory(gl.bfloat16, [32, 32], SW64)
    w0 = gl.allocate_shared_memory(gl.bfloat16, [5, 64, 64], SW128)     # W tiles (rows as the X tiles), c 0:64
    w1 = gl.allocate_shared_memory(gl.bfloat16, [5, 64, 64], SW128)     # c 64:128
    w2 = gl.allocate_shared_memory(gl.bfloat16, [5, 64, 32], SW64)      # c 128:160
    stg = gl.allocate_shared_memory(gl.bfloat16, [2, 64, 32], SW64)     # H output staging, one per warpgroup
    full = gl.allocate_shared_memory(gl.int64, [NS, 1], mbarrier.MBarrierLayout())
    empty = gl.allocate_shared_memory(gl.int64, [NS, 1], mbarrier.MBarrierLayout())
    bars = gl.allocate_shared_memory(gl.int64, [3, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(NS):
        mbarrier.init(full.index(i), count=1)
        mbarrier.init(empty.index(i), count=1)
    mbarrier.init(bars.index(0), count=1)          # Q1 loaded
    mbarrier.init(bars.index(1), count=5)          # W full (5 tiles)
    mbarrier.init(bars.index(2), count=3)          # W free (the 3 S2 tiles are done)
    fence_async_shared()
    gl.barrier()
    gl.warp_specialize([
        (_k1_consumer, (xa, xb, xc, qa01, qa2, qb01, qb2, qc01, qc2, w0, w1, w2, full, empty, bars.index(0),
                        bars.index(1), bars.index(2), p1t_ptr, ho64, ho32, stg.index(0), M, 0, NS, ABL)),
        (_k1_consumer, (xa, xb, xc, qa01, qa2, qb01, qb2, qc01, qc2, w0, w1, w2, full, empty, bars.index(0),
                        bars.index(1), bars.index(2), p1t_ptr, ho64, ho32, stg.index(1), M, 1, NS, ABL)),
        (_k1_producer, (x64, x32, x64s, x32s, q64, q64s, q32, q32s, xa, xb, xc, qa01, qa2, qb01, qb2, qc01, qc2, full,
                        empty, bars.index(0), M, NS)),
    ], worker_num_warps=[4, 1], worker_num_regs=[WREGS, 24])


# ================= K2: S3 + S4 + FP8 =================
@gluon.jit
def _k2_producer(h128, h32, q64, q32, hh, hl, qa, qb, qc, full, empty, qbar, M, NS: gl.constexpr):
    pid = gl.program_id(0)
    G = gl.num_programs(0)
    n_my = (M - pid + G - 1) // G
    # Q2 [c, c'] in K chunks of 32 rows, N pieces a 0:64 | b 64:128 | c 128:160
    mbarrier.expect(qbar, D_ * D_ * 2)
    for j in gl.static_range(5):
        tma.async_load(q64, [32 * j, 0], qbar, qa.index(j))
        tma.async_load(q64, [32 * j, 64], qbar, qb.index(j))
        tma.async_load(q32, [32 * j, 128], qbar, qc.index(j))
    for it in range(n_my):
        s = it % NS
        mbarrier.wait(empty.index(s), ((it // NS) + 1) & 1, pred=it >= NS)
        bar = full.index(s)
        mbarrier.expect(bar, D_ * D_ * 2)
        row = (pid + it * G) * D_
        for j in gl.static_range(5):
            tma.async_load(h128, [row, 32 * j], bar, hh.index(s * 5 + j))
            tma.async_load(h32, [row + 128, 32 * j], bar, hl.index(s * 5 + j))


@gluon.jit
def _k2_consumer(hh, hl, qa, qb, qc, full, empty, qbar, p2t_ptr, yo64, yo32, yn64, yn32, stg, stgn, s_ptr, M,
                 wg: gl.constexpr, NS: gl.constexpr, ABL: gl.constexpr):
    # two consumer warpgroups: M tile wg (P2^T rows 64 wg : 64 wg + 64) every token, M tile 2 (rows 128:192, zero
    # beyond 160) on alternate tokens; P2^T fragments (K pieces r' 0:128 | 128:160) of both tiles resident
    pid = gl.program_id(0)
    G = gl.num_programs(0)
    n_my = (M - pid + G - 1) // G
    pfh = _load2d(p2t_ptr + wg * 64 * D_, 64, 128, D_, A32)
    pfl = _load2d(p2t_ptr + wg * 64 * D_ + 128, 64, 32, D_, A32)
    pth = _load2d(p2t_ptr + 128 * D_, 64, 128, D_, A32)
    ptl = _load2d(p2t_ptr + 128 * D_ + 128, 64, 32, D_, A32)
    inv_s = 1.0 / gl.load(s_ptr)
    mbarrier.wait(qbar, 0)
    for it in range(n_my):
        t = pid + it * G
        s = it % NS
        mbarrier.wait(full.index(s), (it // NS) & 1)
        _k2_tile(pfh, pfl, hh, hl, s, empty, qa, qb, qc, yo64, yo32, yn64, yn32, stg, stgn, inv_s, t * D_ + wg * 64,
                 True, ABL)
        if it % 2 == wg:
            _k2_tile(pth, ptl, hh, hl, s, empty, qa, qb, qc, yo64, yo32, yn64, yn32, stg, stgn, inv_s, t * D_ + 128,
                     False, ABL)
    tma.store_wait(0)


@gluon.jit
def _k2_tile(pah, pal, hh, hl, s, empty, qa, qb, qc, yo64, yo32, yn64, yn32, stg, stgn, inv_s, yrow,
             FULL: gl.constexpr, ABL: gl.constexpr):
    # S3: B[:, 32 j : 32 j + 32] = P2^T rows @ H[:, 32 j : 32 j + 32], kept as BF16 A fragments (K chunks of S4)
    b0 = _s3(pah, pal, hh.index(s * 5 + 0), hl.index(s * 5 + 0), inv_s, ABL)
    b1 = _s3(pah, pal, hh.index(s * 5 + 1), hl.index(s * 5 + 1), inv_s, ABL)
    b2 = _s3(pah, pal, hh.index(s * 5 + 2), hl.index(s * 5 + 2), inv_s, ABL)
    b3 = _s3(pah, pal, hh.index(s * 5 + 3), hl.index(s * 5 + 3), inv_s, ABL)
    b4 = _s3(pah, pal, hh.index(s * 5 + 4), hl.index(s * 5 + 4), inv_s, ABL)
    if (ABL & 4) == 0:
        b0, b1, b2, b3, b4 = warpgroup_mma_wait(0, deps=[b0, b1, b2, b3, b4])
    mbarrier.arrive(empty.index(s))                               # this tile no longer reads the H slot
    b0 = b0.to(gl.bfloat16)
    b1 = b1.to(gl.bfloat16)
    b2 = b2.to(gl.bfloat16)
    b3 = b3.to(gl.bfloat16)
    b4 = b4.to(gl.bfloat16)
    # S4: Y[:, piece] = sum_j B[:, chunk j] @ Q2[chunk j rows, piece], pieces c' 0:64 | 64:128 | 128:160
    y = _s4(b0, b1, b2, b3, b4, qa, M64, A64, 64, ABL)
    if (ABL & 1) == 0:
        _tma_out((y * inv_s).to(gl.float8e4nv), stg, yo64, yo32, yrow, 0, FULL)   # cvt.rn.satfinite: +-448
    y = _s4(b0, b1, b2, b3, b4, qb, M64, A64, 64, ABL)
    if (ABL & 1) == 0:
        _tma_out((y * inv_s).to(gl.float8e4nv), stg, yo64, yo32, yrow, 64, FULL)
    y = _s4(b0, b1, b2, b3, b4, qc, M32, A32, 32, ABL)
    if (ABL & 1) == 0:
        _tma_out((y * inv_s).to(gl.float8e4nv), stgn, yn64, yn32, yrow, 128, FULL)


@gluon.jit
def _s3(pah, pal, hh, hl, inv_s, ABL: gl.constexpr):
    # issue only (async); the caller waits for all five chunks at once
    if (ABL & 4) == 0:
        b = warpgroup_mma(pah, hh, gl.zeros([64, 32], gl.float32, M32), use_acc=False, is_async=True)
        b = warpgroup_mma(pal, hl, b, is_async=True)
    else:
        b = gl.zeros([64, 32], gl.float32, M32) + inv_s
    return b


@gluon.jit
def _s4(b0, b1, b2, b3, b4, q, LM: gl.constexpr, LA: gl.constexpr, N: gl.constexpr, ABL: gl.constexpr):
    y = gl.zeros([64, N], gl.float32, LM)
    if (ABL & 2) == 0:
        y = warpgroup_mma(_a(b0, LA), q.index(0), y, use_acc=False, is_async=True)
        y = warpgroup_mma(_a(b1, LA), q.index(1), y, is_async=True)
        y = warpgroup_mma(_a(b2, LA), q.index(2), y, is_async=True)
        y = warpgroup_mma(_a(b3, LA), q.index(3), y, is_async=True)
        y = warpgroup_mma(_a(b4, LA), q.index(4), y, is_async=True)
        y = warpgroup_mma_wait(0, deps=[y])
    return y


@gluon.jit
def _k2(h128, h32, q64, q32, p2t_ptr, yo64, yo32, yn64, yn32, s_ptr, M, NS: gl.constexpr, WREGS: gl.constexpr, ABL: gl.constexpr):
    hh = gl.allocate_shared_memory(gl.bfloat16, [NS * 5, 128, 32], SW64)   # H [r' 0:128, c] column tiles of 32
    hl = gl.allocate_shared_memory(gl.bfloat16, [NS * 5, 32, 32], SW64)    # H [r' 128:160, c]
    qa = gl.allocate_shared_memory(gl.bfloat16, [5, 32, 64], SW128)        # Q2 [c, c'] row chunks of 32, c' 0:64
    qb = gl.allocate_shared_memory(gl.bfloat16, [5, 32, 64], SW128)        # c' 64:128
    qc = gl.allocate_shared_memory(gl.bfloat16, [5, 32, 32], SW64)         # c' 128:160
    stg = gl.allocate_shared_memory(gl.float8e4nv, [2, 64, 64], SW64F8)    # Y output staging (c' pieces of 64)
    stgn = gl.allocate_shared_memory(gl.float8e4nv, [2, 64, 32], SW32F8)   # (c' 128:160)
    full = gl.allocate_shared_memory(gl.int64, [NS, 1], mbarrier.MBarrierLayout())
    empty = gl.allocate_shared_memory(gl.int64, [NS, 1], mbarrier.MBarrierLayout())
    qbar = gl.allocate_shared_memory(gl.int64, [1, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(NS):
        mbarrier.init(full.index(i), count=1)
        mbarrier.init(empty.index(i), count=3)
    mbarrier.init(qbar.index(0), count=1)
    fence_async_shared()
    gl.barrier()
    gl.warp_specialize([
        (_k2_consumer, (hh, hl, qa, qb, qc, full, empty, qbar.index(0), p2t_ptr, yo64, yo32, yn64, yn32, stg.index(0),
                        stgn.index(0), s_ptr, M, 0, NS, ABL)),
        (_k2_consumer, (hh, hl, qa, qb, qc, full, empty, qbar.index(0), p2t_ptr, yo64, yo32, yn64, yn32, stg.index(1),
                        stgn.index(1), s_ptr, M, 1, NS, ABL)),
        (_k2_producer, (h128, h32, q64, q32, hh, hl, qa, qb, qc, full, empty, qbar.index(0), M, NS)),
    ], worker_num_warps=[4, 1], worker_num_regs=[WREGS, 24])


# ================= host =================
def _td(t, rows, cols, br, bc, lay):
    return TensorDescriptor(t, [rows, cols], [cols, 1], [br, bc], lay)


def setup(key, variant):
    assert key == "32B", "kronecker_a_k32 is the 32B (160 x 160) kernel"
    R = Cc = D
    P1, Q1 = CM.haar(R, 1), CM.haar(Cc, 2)
    P2, Q2 = CM.haar(R, 3), CM.haar(Cc, 4)
    bf = torch.bfloat16
    st = dict(U=("kron", [P1, Q1]), V=("kron", [P2, Q2]), per_token=True, key=key, R=R, C=Cc, nprog=CM.NUM_SMS,
              descs={}, hbuf=None, NS1=3, NS2=3, WREGS1=232, WREGS2=232)
    p1t = torch.zeros(192, D, device=CM.DEV, dtype=bf); p1t[:D] = P1.T.to(bf)
    p2t = torch.zeros(192, D, device=CM.DEV, dtype=bf); p2t[:D] = P2.T.to(bf)
    st["p1t"], st["p2t"] = p1t.contiguous(), p2t.contiguous()
    st["q1"], st["q2"] = Q1.contiguous().to(bf), Q2.contiguous().to(bf)
    sw128, sw64 = SW128.value, SW64.value
    st["q1d"] = (_td(st["q1"], D, D, 64, 64, sw128), _td(st["q1"], D, D, 32, 64, sw128),
                 _td(st["q1"], D, D, 64, 32, sw64), _td(st["q1"], D, D, 32, 32, sw64))
    st["q2d"] = (_td(st["q2"], D, D, 32, 64, sw128), _td(st["q2"], D, D, 32, 32, sw64))
    return st


def _hbuf(st, M, dev):
    # BF16 scratch for H (M x 25600); allocated on the first call at a new largest M (bench / graph warm-up calls run
    # before capture), reused afterwards
    hb = st["hbuf"]
    if hb is None or hb.shape[0] < M:
        hb = torch.empty(M, NTOK, device=dev, dtype=torch.bfloat16)
        st["hbuf"] = hb
        st["descs"] = {}
    return hb


def _descs(st, gu, h8, M):
    hb = _hbuf(st, M, gu.device)
    key = (gu.data_ptr(), h8.data_ptr(), hb.data_ptr(), M)
    d = st["descs"].get(key)
    if d is None:
        g2 = gu.view(M * 2 * D, D)
        h2 = hb[:M].view(M * D, D)
        y2 = h8.view(M * D, D)
        sw128, sw64, f64, f32 = SW128.value, SW64.value, SW64F8.value, SW32F8.value
        d = dict(x=(_td(g2, M * 2 * D, D, 64, 64, sw128), _td(g2, M * 2 * D, D, 64, 32, sw64),
                    _td(g2, M * 2 * D, D, 32, 64, sw128), _td(g2, M * 2 * D, D, 32, 32, sw64)),
                 hin=(_td(h2, M * D, D, 128, 32, sw64), _td(h2, M * D, D, 32, 32, sw64)),
                 hout=(_td(h2, M * D, D, 64, 32, sw64), _td(h2, M * D, D, 32, 32, sw64)),
                 yout=(_td(y2, M * D, D, 64, 64, f64), _td(y2, M * D, D, 32, 64, f64),
                       _td(y2, M * D, D, 64, 32, f32), _td(y2, M * D, D, 32, 32, f32)))
        st["descs"][key] = d
    return hb, d


def run(st, gu, h8, s):
    M = h8.shape[0]
    hb, d = _descs(st, gu, h8, M)
    g = (min(M, st["nprog"]),)
    only = st.get("only", 0)          # development: 1 = K1 only, 2 = K2 only (wrong output)
    if only != 2:
        _k1[g](*d["x"], *st["q1d"], st["p1t"], *d["hout"], M, NS=st["NS1"], WREGS=st["WREGS1"],
               ABL=st.get("abl1", 0), num_warps=4)
    if only != 1:
        _k2[g](*d["hin"], *st["q2d"], st["p2t"], *d["yout"], s, M, NS=st["NS2"], WREGS=st["WREGS2"],
               ABL=st.get("abl2", 0), num_warps=4)

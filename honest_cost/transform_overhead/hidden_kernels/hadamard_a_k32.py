# 32B kernels of hadamard_a (helper of hadamard_a.py): U = V = H100 (Paley II over GF(49)) (x) H16 (x) H16, n = 25600.
#
# g11: one token per CTA, 16 warps. Token x[i, pos], i = 2p + r (p < 50, r < 2), pos = 16 b + c.
#   phase 1 (mma.sync, as g5): two-sided H16 (x) H16 per tile (p, r) in registers, Paley butterflies U = Y0 + Y1,
#            V = Y0 - Y1 -> bf16 -> slot buffers [p (64, rows >= 50 zero), pos (256)] (gate U, gate V, up U, up V).
#   phase 2 (wgmma, A = S in registers, B = slot buffer straight from shared memory, M = q (64), N = pos split over the
#            4 warpgroups, K = p): G0 = S U + V, G1 = S V - U (gate), the same for up, h_r = silu(G_r) * H_r,
#            V's Paley step U' = h0 + h1, V' = h0 - h1 -> slots 0 / 1, W0 = S U' + V', W1 = S V' - U' -> slots 2 / 3.
#            Each warpgroup only touches its own 64 columns of every slot.
#   phase 3 (mma.sync, as g5): two-sided H16 (x) H16 per output tile (q', r'), FP8, store.
# Slots: one [4, 64, 256] bf16 allocation in the 128-byte NVMMA swizzle (wgmma B operand, N-major), viewed for the tile
# phases through a SharedLinearLayout with the same bytes: column = c0..2 | b0..2 << 3 | c3 << 6 | b3 << 7 (a free
# permutation of positions, since phase 2 is position-wise), so an 8 x 8 (b, c) block is one 128-byte swizzle row:
# ldmatrix / stmatrix without bank conflicts. Verified against format_hardware_view of the NVMMA layout.
import math
import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.ampere import mma_v2, async_copy
from triton.experimental.gluon.language.nvidia.hopper import warpgroup_mma, warpgroup_mma_wait, fence_async_shared
from hidden_kernels import common as C
from hidden_kernels.hadamard_a import (_idx4, _split4, _join4, _tile_in, _tile_out, _silu_half, _g5_load, _load_fac,
                                       _setup_g5, NUM_SMS, _stamp, _fp8x4, _addsub_bf16x2,
                                       _tile_in_b, _idx3)

# offset bit -> (slot, p, b, c) and (slot, p-half, p', b, c)
SWZ_K4 = ((0, 0, 0, 1), (0, 0, 0, 2), (0, 0, 0, 4), (0, 0, 1, 0), (0, 0, 2, 0), (0, 0, 4, 0), (0, 1, 1, 0), (0, 2, 2, 0),
          (0, 4, 4, 0), (0, 8, 0, 0), (0, 16, 0, 0), (0, 32, 0, 0), (1, 0, 0, 0), (2, 0, 0, 0), (0, 0, 0, 8), (0, 0, 8, 0))
SWZ_K3 = tuple(t[1:] for t in SWZ_K4 if t[0] == 0)          # one slot: offset bit -> (p, b, c), 14 bits


@gluon.jit
def _g11_round(x, A1, A2, MMA: gl.constexpr, OPB: gl.constexpr):
    # one phase-1 round: tiles (p, r) with p = 16 t' + w (+ 32 hh), t = 2 t' + r -> Paley butterflies, [(t', w), b, c]
    x0, x1, x2, x3 = _split4(gl.permute(x, [1, 2, 3, 0]), 16, 16, 16)
    y0 = _tile_in(x0, A1, A2, MMA, OPB)
    y1 = _tile_in(x1, A1, A2, MMA, OPB)
    ua = (y0 + y1).to(gl.bfloat16)
    va = (y0 - y1).to(gl.bfloat16)
    y2 = _tile_in(x2, A1, A2, MMA, OPB)
    y3 = _tile_in(x3, A1, A2, MMA, OPB)
    ub = (y2 + y3).to(gl.bfloat16)
    vb = (y2 - y3).to(gl.bfloat16)
    zu = gl.reshape(gl.permute(gl.join(ua, ub), [3, 0, 1, 2]), [32, 16, 16])
    zv = gl.reshape(gl.permute(gl.join(va, vb), [3, 0, 1, 2]), [32, 16, 16])
    return zu, zv


@gluon.jit
def _cat_p(z0, z1):
    # two [32, 16, 16] p halves -> [64, 16, 16], p = 32 hh + p'
    return gl.reshape(gl.permute(gl.join(z0, z1), [3, 0, 1, 2]), [64, 16, 16])


@gluon.jit
def _k32b_g11(gu_ptr, h_ptr, s_ptr, fac_ptr, n, g_scale, o_scale, OB3: gl.constexpr, TBF: gl.constexpr,
              dbg_ptr=None, DBG: gl.constexpr = False):
    m = gl.program_id(0).to(gl.int64)
    MMA: gl.constexpr = gl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[16, 1, 1], instr_shape=[1, 16, 8])
    OPA: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=MMA, k_width=2)
    OPB: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=MMA, k_width=2)
    MMA3: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 4], instr_shape=[16, 64, 16])
    OPA3: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=MMA3, k_width=2)
    NVL2: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=16, rank=2)
    SH3: gl.constexpr = gl.SharedLinearLayout(offset_bases=OB3)
    BLK4: gl.constexpr = gl.BlockedLayout(size_per_thread=[1, 1, 1, 4], threads_per_warp=[1, 1, 8, 4],
                                          warps_per_cta=[1, 16, 1, 1], order=[3, 2, 1, 0])
    BL2: gl.constexpr = gl.BlockedLayout([1, 8], [8, 4], [8, 2], [1, 0])
    Q0 = gl.allocate_shared_memory(gl.bfloat16, [64, 256], NVL2)       # slots: gate U, gate V, up U, up V
    Q1 = gl.allocate_shared_memory(gl.bfloat16, [64, 256], NVL2)
    Q2 = gl.allocate_shared_memory(gl.bfloat16, [64, 256], NVL2)
    Q3 = gl.allocate_shared_memory(gl.bfloat16, [64, 256], NVL2)
    T0 = Q0._reinterpret(gl.bfloat16, [64, 16, 16], SH3)                # the same bytes as [p, b, c]
    T1 = Q1._reinterpret(gl.bfloat16, [64, 16, 16], SH3)
    T2 = Q2._reinterpret(gl.bfloat16, [64, 16, 16], SH3)
    T3 = Q3._reinterpret(gl.bfloat16, [64, 16, 16], SH3)
    SSQ = gl.allocate_shared_memory(gl.bfloat16, [64, 64], NVL2)
    sr = gl.arange(0, 64, layout=gl.SliceLayout(1, BL2))
    sc = gl.arange(0, 64, layout=gl.SliceLayout(0, BL2))
    SSQ.store(gl.load(fac_ptr + 1024 + sr[:, None] * 64 + sc[None, :]))            # S (50 x 50, zero padded to 64)
    tt, tw, tj, tk = _idx4(4, 16, 16, 16, BLK4)
    gbase = gu_ptr + m * 2 * n
    if DBG:
        _stamp(dbg_ptr, m, 0, 16)

    # ---- phase 1: rounds rr = 2 v + hh (v: gate / up, hh: p half), tiles (p, r), p = 32 hh + 16 t' + w ----
    A1 = _load_fac(fac_ptr, 16, 16, 16, OPA)
    A2 = _load_fac(fac_ptr + 256, 16, 16, 16, OPA)
    x0 = _g5_load(gbase, 0, n, tt, tw, tj, tk)
    x1 = _g5_load(gbase, 1, n, tt, tw, tj, tk)
    zu0, zv0 = _g11_round(x0, A1, A2, MMA, OPB)
    x2 = _g5_load(gbase, 2, n, tt, tw, tj, tk)
    zu1, zv1 = _g11_round(x1, A1, A2, MMA, OPB)
    T0.store(_cat_p(zu0, zu1))
    T1.store(_cat_p(zv0, zv1))
    if DBG:
        _stamp(dbg_ptr, m, 8, 16)
    x3 = _g5_load(gbase, 3, n, tt, tw, tj, tk)
    zu0, zv0 = _g11_round(x2, A1, A2, MMA, OPB)
    zu1, zv1 = _g11_round(x3, A1, A2, MMA, OPB)
    T2.store(_cat_p(zu0, zu1))
    T3.store(_cat_p(zv0, zv1))
    fence_async_shared()
    gl.barrier()

    if DBG:
        _stamp(dbg_ptr, m, 1, 16)
    # ---- phase 2: wgmma, A = S (registers), B = slots ----
    Sa = SSQ                                                           # A operand straight from shared memory
    gs = 0.5 * g_scale
    G0 = warpgroup_mma(Sa, Q0, Q1.load(MMA3).to(gl.float32))       # S gU + gV
    s0 = _silu_half(G0, gs, TBF).to(gl.bfloat16)
    H0 = warpgroup_mma(Sa, Q2, Q3.load(MMA3).to(gl.float32))       # S uU + uV
    h0 = s0.to(gl.float32) * H0
    if DBG:
        _stamp(dbg_ptr, m, 9, 16)
    G1 = warpgroup_mma(Sa, Q1, -Q0.load(MMA3).to(gl.float32))      # S gV - gU
    s1 = _silu_half(G1, gs, TBF).to(gl.bfloat16)
    H1 = warpgroup_mma(Sa, Q3, -Q2.load(MMA3).to(gl.float32))      # S uV - uU
    h1 = s1.to(gl.float32) * H1
    if DBG:
        _stamp(dbg_ptr, m, 10, 16)
    up = (h0 + h1).to(gl.bfloat16)
    vp = (h0 - h1).to(gl.bfloat16)
    Q0.store(up)                     # own 64 columns of slots 0 / 1 (read above by this warpgroup only)
    Q1.store(vp)
    fence_async_shared()
    gl.barrier()
    W0 = warpgroup_mma(Sa, Q0, vp.to(gl.float32))                            # S U' + V'
    W1 = warpgroup_mma(Sa, Q1, -up.to(gl.float32))                           # S V' - U'
    if DBG:
        _stamp(dbg_ptr, m, 11, 16)
    Q2.store(W0.to(gl.bfloat16))
    Q3.store(W1.to(gl.bfloat16))
    gl.barrier()
    if DBG:
        _stamp(dbg_ptr, m, 2, 16)

    # ---- phase 3: 2 rounds (r') of 64 tiles (q' = 16 t + w), two-sided H16 (x) H16, FP8, store ----
    A3 = _load_fac(fac_ptr + 512, 16, 16, 16, OPA)
    A4 = _load_fac(fac_ptr + 768, 16, 16, 16, OPA)
    osc = o_scale / gl.load(s_ptr)
    obase = h_ptr + m * n
    tp = tt * 16 + tw
    toff = gl.minimum(tp, 49) * 512 + tj * 16 + tk
    for r in gl.static_range(2):
        if r == 0:
            d = T2.permute([0, 2, 1]).load(OPB)                                          # [(t, w), c, b]
        else:
            d = T3.permute([0, 2, 1]).load(OPB)
        d0, d1, d2, d3 = _split4(gl.permute(gl.reshape(d, [4, 16, 16, 16]), [1, 2, 3, 0]), 16, 16, 16)
        z0 = _tile_out(d0, A3, A4, MMA, OPB)
        z1 = _tile_out(d1, A3, A4, MMA, OPB)
        z2 = _tile_out(d2, A3, A4, MMA, OPB)
        z3 = _tile_out(d3, A3, A4, MMA, OPB)
        z = gl.permute(_join4(z0, z1, z2, z3), [4, 3, 0, 1, 2])                          # [t1, t0, w, b', c'x]
        z = (z * osc).to(gl.float8e4nv)                                                 # satfinite: +-448
        z = gl.permute(gl.reshape(z, [4, 16, 16, 2, 4, 2]), [0, 1, 2, 4, 3, 5])           # [t, w, b', q, nb, e]
        z = gl.convert_layout(gl.reshape(z, [4, 16, 16, 16]), BLK4, assert_trivial=True)
        gl.store(obase + r * 256 + toff, z, mask=tp < 50)
    if DBG:
        _stamp(dbg_ptr, m, 4, 16)


# ---- g12: g11 with the elementwise work in packed bf16x2 arithmetic (one instruction per two elements): the wgmma
# results S X are rounded to bf16 and the +-V terms, SiLU (tanh.approx.bf16x2), products and Paley butterflies are
# add/sub/mul/fma.rn.bf16x2; phase-1 butterflies in bf16x2; FP8 through cvt.rn.satfinite.e4m3x2 (4 elements per
# register); the phase-3 factors and the output scale are loaded at the start.
@gluon.jit
def _badd(a, b):
    return gl.inline_asm_elementwise("add.rn.bf16x2 $0, $1, $2;", "=r,r,r", [a, b], dtype=gl.bfloat16, is_pure=True,
                                     pack=2)


@gluon.jit
def _bsub(a, b):
    return gl.inline_asm_elementwise("sub.rn.bf16x2 $0, $1, $2;", "=r,r,r", [a, b], dtype=gl.bfloat16, is_pure=True,
                                     pack=2)


@gluon.jit
def _bmul(a, b):
    return gl.inline_asm_elementwise("mul.rn.bf16x2 $0, $1, $2;", "=r,r,r", [a, b], dtype=gl.bfloat16, is_pure=True,
                                     pack=2)


@gluon.jit
def _bsilu(g):
    # g + g tanh(g) = silu(2 g), bf16x2
    return gl.inline_asm_elementwise("{ .reg .b32 t; tanh.approx.bf16x2 t, $1; fma.rn.bf16x2 $0, $1, t, $1; }",
                                     "=r,r", [g], dtype=gl.bfloat16, is_pure=True, pack=2)


@gluon.jit
def _g12_round(x, A1, A2, MMA: gl.constexpr, OPB: gl.constexpr):
    x0, x1, x2, x3 = _split4(gl.permute(x, [1, 2, 3, 0]), 16, 16, 16)
    y0 = _tile_in(x0, A1, A2, MMA, OPB).to(gl.bfloat16)
    y1 = _tile_in(x1, A1, A2, MMA, OPB).to(gl.bfloat16)
    ua, va = _addsub_bf16x2(y0, y1)
    y2 = _tile_in(x2, A1, A2, MMA, OPB).to(gl.bfloat16)
    y3 = _tile_in(x3, A1, A2, MMA, OPB).to(gl.bfloat16)
    ub, vb = _addsub_bf16x2(y2, y3)
    zu = gl.reshape(gl.permute(gl.join(ua, ub), [3, 0, 1, 2]), [32, 16, 16])
    zv = gl.reshape(gl.permute(gl.join(va, vb), [3, 0, 1, 2]), [32, 16, 16])
    return zu, zv


@gluon.jit
def _k32b_g12(gu_ptr, h_ptr, s_ptr, fac_ptr, n, g_scale, o_scale, OB3: gl.constexpr, dbg_ptr=None,
              DBG: gl.constexpr = False):
    m = gl.program_id(0).to(gl.int64)
    MMA: gl.constexpr = gl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[16, 1, 1], instr_shape=[1, 16, 8])
    OPA: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=MMA, k_width=2)
    OPB: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=MMA, k_width=2)
    MMA3: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 4], instr_shape=[16, 64, 16])
    NVL2: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=16, rank=2)
    SH3: gl.constexpr = gl.SharedLinearLayout(offset_bases=OB3)
    BLK4: gl.constexpr = gl.BlockedLayout(size_per_thread=[1, 1, 1, 4], threads_per_warp=[1, 1, 8, 4],
                                          warps_per_cta=[1, 16, 1, 1], order=[3, 2, 1, 0])
    BL2: gl.constexpr = gl.BlockedLayout([1, 8], [8, 4], [8, 2], [1, 0])
    Q0 = gl.allocate_shared_memory(gl.bfloat16, [64, 256], NVL2)
    Q1 = gl.allocate_shared_memory(gl.bfloat16, [64, 256], NVL2)
    Q2 = gl.allocate_shared_memory(gl.bfloat16, [64, 256], NVL2)
    Q3 = gl.allocate_shared_memory(gl.bfloat16, [64, 256], NVL2)
    T0 = Q0._reinterpret(gl.bfloat16, [64, 16, 16], SH3)
    T1 = Q1._reinterpret(gl.bfloat16, [64, 16, 16], SH3)
    T2 = Q2._reinterpret(gl.bfloat16, [64, 16, 16], SH3)
    T3 = Q3._reinterpret(gl.bfloat16, [64, 16, 16], SH3)
    SSQ = gl.allocate_shared_memory(gl.bfloat16, [64, 64], NVL2)
    sr = gl.arange(0, 64, layout=gl.SliceLayout(1, BL2))
    sc = gl.arange(0, 64, layout=gl.SliceLayout(0, BL2))
    SSQ.store(gl.load(fac_ptr + 1024 + sr[:, None] * 64 + sc[None, :]))
    tt, tw, tj, tk = _idx4(4, 16, 16, 16, BLK4)
    gbase = gu_ptr + m * 2 * n
    if DBG:
        _stamp(dbg_ptr, m, 0, 16)

    # ---- phase 1 ----
    A1 = _load_fac(fac_ptr, 16, 16, 16, OPA)
    A2 = _load_fac(fac_ptr + 256, 16, 16, 16, OPA)
    x0 = _g5_load(gbase, 0, n, tt, tw, tj, tk)
    x1 = _g5_load(gbase, 1, n, tt, tw, tj, tk)
    A3 = _load_fac(fac_ptr + 512, 16, 16, 16, OPA)
    A4 = _load_fac(fac_ptr + 768, 16, 16, 16, OPA)
    osc = o_scale / gl.load(s_ptr)
    zu0, zv0 = _g12_round(x0, A1, A2, MMA, OPB)
    x2 = _g5_load(gbase, 2, n, tt, tw, tj, tk)
    zu1, zv1 = _g12_round(x1, A1, A2, MMA, OPB)
    T0.store(_cat_p(zu0, zu1))
    T1.store(_cat_p(zv0, zv1))
    x3 = _g5_load(gbase, 3, n, tt, tw, tj, tk)
    zu0, zv0 = _g12_round(x2, A1, A2, MMA, OPB)
    zu1, zv1 = _g12_round(x3, A1, A2, MMA, OPB)
    T2.store(_cat_p(zu0, zu1))
    T3.store(_cat_p(zv0, zv1))
    fence_async_shared()
    gl.barrier()
    if DBG:
        _stamp(dbg_ptr, m, 1, 16)

    # ---- phase 2: wgmma S X (A and B from shared memory), elementwise in bf16x2 ----
    z32 = gl.zeros([64, 256], gl.float32, MMA3)
    gsb = (z32 + 0.5 * g_scale).to(gl.bfloat16)
    a = warpgroup_mma(SSQ, Q0, z32, use_acc=False).to(gl.bfloat16)                    # S gU
    if DBG:
        _stamp(dbg_ptr, m, 5, 16)
    s0 = _bsilu(_bmul(_badd(a, Q1.load(MMA3)), gsb))                                   # silu(g_scale (S gU + gV))
    if DBG:
        _stamp(dbg_ptr, m, 6, 16)
    b = warpgroup_mma(SSQ, Q2, z32, use_acc=False).to(gl.bfloat16)                    # S uU
    if DBG:
        _stamp(dbg_ptr, m, 7, 16)
    h0 = _bmul(s0, _badd(b, Q3.load(MMA3)))
    if DBG:
        _stamp(dbg_ptr, m, 8, 16)
    a = warpgroup_mma(SSQ, Q1, z32, use_acc=False).to(gl.bfloat16)                    # S gV
    s1 = _bsilu(_bmul(_bsub(a, Q0.load(MMA3)), gsb))
    b = warpgroup_mma(SSQ, Q3, z32, use_acc=False).to(gl.bfloat16)                    # S uV
    h1 = _bmul(s1, _bsub(b, Q2.load(MMA3)))
    if DBG:
        _stamp(dbg_ptr, m, 9, 16)
    up, vp = _addsub_bf16x2(h0, h1)                                                   # V's Paley step
    Q0.store(up)
    Q1.store(vp)
    fence_async_shared()
    gl.barrier()
    if DBG:
        _stamp(dbg_ptr, m, 11, 16)
    w0 = _badd(warpgroup_mma(SSQ, Q0, z32, use_acc=False).to(gl.bfloat16), vp)        # S U' + V'
    if DBG:
        _stamp(dbg_ptr, m, 12, 16)
    w1 = _bsub(warpgroup_mma(SSQ, Q1, z32, use_acc=False).to(gl.bfloat16), up)        # S V' - U'
    Q2.store(w0)
    Q3.store(w1)
    if DBG:
        _stamp(dbg_ptr, m, 10, 16)
    gl.barrier()
    if DBG:
        _stamp(dbg_ptr, m, 2, 16)

    # ---- phase 3 ----
    obase = (h_ptr + m * n).to(gl.pointer_type(gl.int8))
    tp = tt * 16 + tw
    toff = gl.minimum(tp, 49) * 512 + tj * 16 + tk
    for r in gl.static_range(2):
        if r == 0:
            d = T2.permute([0, 2, 1]).load(OPB)
        else:
            d = T3.permute([0, 2, 1]).load(OPB)
        d0, d1, d2, d3 = _split4(gl.permute(gl.reshape(d, [4, 16, 16, 16]), [1, 2, 3, 0]), 16, 16, 16)
        z0 = _tile_out(d0, A3, A4, MMA, OPB)
        z1 = _tile_out(d1, A3, A4, MMA, OPB)
        z2 = _tile_out(d2, A3, A4, MMA, OPB)
        z3 = _tile_out(d3, A3, A4, MMA, OPB)
        z = gl.permute(_join4(z0, z1, z2, z3), [4, 3, 0, 1, 2]) * osc                    # [t1, t0, w, b', c'x]
        z = gl.permute(gl.reshape(z, [4, 16, 16, 2, 4, 2]), [0, 1, 2, 4, 3, 5])           # [t, w, b', q, nb, e]
        z = gl.convert_layout(gl.reshape(z, [4, 16, 16, 16]), BLK4, assert_trivial=True)
        gl.store(obase + r * 256 + toff, _fp8x4(z), mask=tp < 50)
    if DBG:
        _stamp(dbg_ptr, m, 4, 16)


def setup_g12(key):
    return _setup_g5(key)


def run_g12(st, gu, h8, s, dbg=None):
    M, n = h8.shape
    return _k32b_g12[(M,)](gu, h8, s, st["fac"], n, st["g_scale"], st["o_scale"], OB3=SWZ_K3,
                           dbg_ptr=dbg if dbg is not None else s, DBG=dbg is not None, num_warps=16)


# ---- g13: g12 made persistent (one CTA per SM, static round robin over tokens); the next token's gate tiles are
# prefetched with cp.async into shared memory (64 KB) while phases 2 and 3 of the current token run (g9's scheme); the
# up tiles are loaded from global memory into registers one round ahead.
@gluon.jit
def _g13_round_b(xb, A1n, A2, MMA: gl.constexpr, OPB: gl.constexpr):
    # xb: [(t, w), k, j] B-operand tiles (natural k order) of one round -> Paley butterflies, [(t', w), b, c]
    x0, x1, x2, x3 = _split4(gl.permute(gl.reshape(xb, [4, 16, 16, 16]), [1, 2, 3, 0]), 16, 16, 16)
    y0 = _tile_in_b(x0, A1n, A2, MMA, OPB).to(gl.bfloat16)
    y1 = _tile_in_b(x1, A1n, A2, MMA, OPB).to(gl.bfloat16)
    ua, va = _addsub_bf16x2(y0, y1)
    y2 = _tile_in_b(x2, A1n, A2, MMA, OPB).to(gl.bfloat16)
    y3 = _tile_in_b(x3, A1n, A2, MMA, OPB).to(gl.bfloat16)
    ub, vb = _addsub_bf16x2(y2, y3)
    zu = gl.reshape(gl.permute(gl.join(ua, ub), [3, 0, 1, 2]), [32, 16, 16])
    zv = gl.reshape(gl.permute(gl.join(va, vb), [3, 0, 1, 2]), [32, 16, 16])
    return zu, zv


@gluon.jit
def _g12_phase2(SSQ, Q0, Q1, Q2, Q3, g_scale, MMA3: gl.constexpr):
    z32 = gl.zeros([64, 256], gl.float32, MMA3)
    gsb = (z32 + 0.5 * g_scale).to(gl.bfloat16)
    a = warpgroup_mma(SSQ, Q0, z32, use_acc=False).to(gl.bfloat16)
    s0 = _bsilu(_bmul(_badd(a, Q1.load(MMA3)), gsb))
    b = warpgroup_mma(SSQ, Q2, z32, use_acc=False).to(gl.bfloat16)
    h0 = _bmul(s0, _badd(b, Q3.load(MMA3)))
    a = warpgroup_mma(SSQ, Q1, z32, use_acc=False).to(gl.bfloat16)
    s1 = _bsilu(_bmul(_bsub(a, Q0.load(MMA3)), gsb))
    b = warpgroup_mma(SSQ, Q3, z32, use_acc=False).to(gl.bfloat16)
    h1 = _bmul(s1, _bsub(b, Q2.load(MMA3)))
    up, vp = _addsub_bf16x2(h0, h1)
    Q0.store(up)
    Q1.store(vp)
    fence_async_shared()
    gl.barrier()
    w0 = _badd(warpgroup_mma(SSQ, Q0, z32, use_acc=False).to(gl.bfloat16), vp)
    w1 = _bsub(warpgroup_mma(SSQ, Q1, z32, use_acc=False).to(gl.bfloat16), up)
    Q2.store(w0)
    Q3.store(w1)
    gl.barrier()


@gluon.jit
def _g14_phase2(SSQ, Q0, Q1, Q2, Q3, g_scale, MMA3: gl.constexpr):
    # phase 2 with async wgmma, two in flight: the next product runs while this warpgroup does the elementwise work
    z32 = gl.zeros([64, 256], gl.float32, MMA3)
    gsb = (z32 + 0.5 * g_scale).to(gl.bfloat16)
    tA = warpgroup_mma(SSQ, Q0, z32, use_acc=False, is_async=True)                   # S gU
    tB = warpgroup_mma(SSQ, Q2, z32, use_acc=False, is_async=True)                   # S uU
    gv = Q1.load(MMA3)
    uv = Q3.load(MMA3)
    a = warpgroup_mma_wait(1, deps=[tA])
    s0 = _bsilu(_bmul(_badd(a.to(gl.bfloat16), gv), gsb))
    tC = warpgroup_mma(SSQ, Q1, z32, use_acc=False, is_async=True)                   # S gV
    b = warpgroup_mma_wait(1, deps=[tB])
    h0 = _bmul(s0, _badd(b.to(gl.bfloat16), uv))
    tD = warpgroup_mma(SSQ, Q3, z32, use_acc=False, is_async=True)                   # S uV
    gu = Q0.load(MMA3)
    uu = Q2.load(MMA3)
    c = warpgroup_mma_wait(1, deps=[tC])
    s1 = _bsilu(_bmul(_bsub(c.to(gl.bfloat16), gu), gsb))
    d = warpgroup_mma_wait(0, deps=[tD])
    h1 = _bmul(s1, _bsub(d.to(gl.bfloat16), uu))
    up, vp = _addsub_bf16x2(h0, h1)
    Q0.store(up)
    Q1.store(vp)
    fence_async_shared()
    gl.barrier()
    tE = warpgroup_mma(SSQ, Q0, z32, use_acc=False, is_async=True)                   # S U'
    tF = warpgroup_mma(SSQ, Q1, z32, use_acc=False, is_async=True)                   # S V'
    e = warpgroup_mma_wait(1, deps=[tE])
    Q2.store(_badd(e.to(gl.bfloat16), vp))
    f = warpgroup_mma_wait(0, deps=[tF])
    Q3.store(_bsub(f.to(gl.bfloat16), up))
    gl.barrier()


@gluon.jit
def _g15_phase2(SSQ, Q0, Q1, Q2, Q3, g_scale, MMA3: gl.constexpr):
    # phase 2 with A = S in registers (RS wgmma: only B is read from shared memory, which halves phase 2's shared
    # memory traffic; SS wgmma at N = 64 per warpgroup reads A and B, about the shared memory bandwidth)
    OPA3: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=MMA3, k_width=2)
    Sa = SSQ.load(OPA3)
    z32 = gl.zeros([64, 256], gl.float32, MMA3)
    gsb = (z32 + 0.5 * g_scale).to(gl.bfloat16)
    a = warpgroup_mma(Sa, Q0, z32, use_acc=False).to(gl.bfloat16)
    s0 = _bsilu(_bmul(_badd(a, Q1.load(MMA3)), gsb))
    b = warpgroup_mma(Sa, Q2, z32, use_acc=False).to(gl.bfloat16)
    h0 = _bmul(s0, _badd(b, Q3.load(MMA3)))
    a = warpgroup_mma(Sa, Q1, z32, use_acc=False).to(gl.bfloat16)
    s1 = _bsilu(_bmul(_bsub(a, Q0.load(MMA3)), gsb))
    b = warpgroup_mma(Sa, Q3, z32, use_acc=False).to(gl.bfloat16)
    h1 = _bmul(s1, _bsub(b, Q2.load(MMA3)))
    up, vp = _addsub_bf16x2(h0, h1)
    Q0.store(up)
    Q1.store(vp)
    fence_async_shared()
    gl.barrier()
    w0 = _badd(warpgroup_mma(Sa, Q0, z32, use_acc=False).to(gl.bfloat16), vp)
    w1 = _bsub(warpgroup_mma(Sa, Q1, z32, use_acc=False).to(gl.bfloat16), up)
    Q2.store(w0)
    Q3.store(w1)
    gl.barrier()


@gluon.jit
def _g16_gate(SSQ, Q0, Q1, g_scale, MMA3: gl.constexpr):
    # gate half of phase 2 (needs only the gate slots): s_r = silu(g_scale G_r), G0 = S gU + gV, G1 = S gV - gU
    z32 = gl.zeros([64, 256], gl.float32, MMA3)
    gsb = (z32 + 0.5 * g_scale).to(gl.bfloat16)
    a = warpgroup_mma(SSQ, Q0, z32, use_acc=False).to(gl.bfloat16)
    s0 = _bsilu(_bmul(_badd(a, Q1.load(MMA3)), gsb))
    a = warpgroup_mma(SSQ, Q1, z32, use_acc=False).to(gl.bfloat16)
    s1 = _bsilu(_bmul(_bsub(a, Q0.load(MMA3)), gsb))
    return s0, s1


@gluon.jit
def _g16_up(SSQ, Q0, Q1, Q2, Q3, s0, s1, MMA3: gl.constexpr):
    # up half of phase 2 and V's H100: h_r = s_r (S uU +- ...), U' / V' -> slots 0 / 1, W -> slots 2 / 3
    z32 = gl.zeros([64, 256], gl.float32, MMA3)
    b = warpgroup_mma(SSQ, Q2, z32, use_acc=False).to(gl.bfloat16)
    h0 = _bmul(s0, _badd(b, Q3.load(MMA3)))
    b = warpgroup_mma(SSQ, Q3, z32, use_acc=False).to(gl.bfloat16)
    h1 = _bmul(s1, _bsub(b, Q2.load(MMA3)))
    up, vp = _addsub_bf16x2(h0, h1)
    Q0.store(up)
    Q1.store(vp)
    fence_async_shared()
    gl.barrier()
    w0 = _badd(warpgroup_mma(SSQ, Q0, z32, use_acc=False).to(gl.bfloat16), vp)
    w1 = _bsub(warpgroup_mma(SSQ, Q1, z32, use_acc=False).to(gl.bfloat16), up)
    Q2.store(w0)
    Q3.store(w1)
    gl.barrier()


@gluon.jit
def _g12_phase3(T2, T3, A3, A4, osc, obase, tp, toff, MMA: gl.constexpr, OPB: gl.constexpr, BLK4: gl.constexpr):
    for r in gl.static_range(2):
        if r == 0:
            d = T2.permute([0, 2, 1]).load(OPB)
        else:
            d = T3.permute([0, 2, 1]).load(OPB)
        d0, d1, d2, d3 = _split4(gl.permute(gl.reshape(d, [4, 16, 16, 16]), [1, 2, 3, 0]), 16, 16, 16)
        z0 = _tile_out(d0, A3, A4, MMA, OPB)
        z1 = _tile_out(d1, A3, A4, MMA, OPB)
        z2 = _tile_out(d2, A3, A4, MMA, OPB)
        z3 = _tile_out(d3, A3, A4, MMA, OPB)
        z = gl.permute(_join4(z0, z1, z2, z3), [4, 3, 0, 1, 2]) * osc
        z = gl.permute(gl.reshape(z, [4, 16, 16, 2, 4, 2]), [0, 1, 2, 4, 3, 5])
        z = gl.convert_layout(gl.reshape(z, [4, 16, 16, 16]), BLK4, assert_trivial=True)
        gl.store(obase + r * 256 + toff, _fp8x4(z), mask=tp < 50)


@gluon.jit
def _k32b_g13(gu_ptr, h_ptr, s_ptr, fac_ptr, M, n, g_scale, o_scale, OB3: gl.constexpr, dbg_ptr=None,
              DBG: gl.constexpr = False, P2A: gl.constexpr = False, P2R: gl.constexpr = False):
    MMA: gl.constexpr = gl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[16, 1, 1], instr_shape=[1, 16, 8])
    OPA: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=MMA, k_width=2)
    OPB: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=MMA, k_width=2)
    MMA3: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 4], instr_shape=[16, 64, 16])
    NVL2: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=16, rank=2)
    SH3: gl.constexpr = gl.SharedLinearLayout(offset_bases=OB3)
    PSL: gl.constexpr = gl.SwizzledSharedLayout(vec=8, per_phase=4, max_phase=2, order=[2, 1, 0])
    BLK4: gl.constexpr = gl.BlockedLayout(size_per_thread=[1, 1, 1, 4], threads_per_warp=[1, 1, 8, 4],
                                          warps_per_cta=[1, 16, 1, 1], order=[3, 2, 1, 0])
    CPL: gl.constexpr = gl.BlockedLayout(size_per_thread=[1, 1, 8], threads_per_warp=[1, 16, 2],
                                         warps_per_cta=[16, 1, 1], order=[2, 1, 0])
    BL2: gl.constexpr = gl.BlockedLayout([1, 8], [8, 4], [8, 2], [1, 0])
    Q0 = gl.allocate_shared_memory(gl.bfloat16, [64, 256], NVL2)
    Q1 = gl.allocate_shared_memory(gl.bfloat16, [64, 256], NVL2)
    Q2 = gl.allocate_shared_memory(gl.bfloat16, [64, 256], NVL2)
    Q3 = gl.allocate_shared_memory(gl.bfloat16, [64, 256], NVL2)
    T0 = Q0._reinterpret(gl.bfloat16, [64, 16, 16], SH3)
    T1 = Q1._reinterpret(gl.bfloat16, [64, 16, 16], SH3)
    T2 = Q2._reinterpret(gl.bfloat16, [64, 16, 16], SH3)
    T3 = Q3._reinterpret(gl.bfloat16, [64, 16, 16], SH3)
    SSQ = gl.allocate_shared_memory(gl.bfloat16, [64, 64], NVL2)
    PG = gl.allocate_shared_memory(gl.bfloat16, [2, 64, 16, 16], PSL)    # next gate tiles [hh, (t, w), j, k]
    sr = gl.arange(0, 64, layout=gl.SliceLayout(1, BL2))
    sc = gl.arange(0, 64, layout=gl.SliceLayout(0, BL2))
    SSQ.store(gl.load(fac_ptr + 1024 + sr[:, None] * 64 + sc[None, :]))
    tt, tw, tj, tk = _idx4(4, 16, 16, 16, BLK4)
    tp = tt * 16 + tw
    toff = gl.minimum(tp, 49) * 512 + tj * 16 + tk
    ctw, cj, ck = _idx3(64, 16, 16, CPL)                                  # cp.async: tile (t, w), j, k
    cp0 = ((ctw // 16) // 2) * 16 + ctw % 16                                # p - 32 hh
    coff0 = (cp0 * 2 + (ctw // 16) % 2) * 256 + cj * 16 + ck                # hh = 0: p < 32, always valid
    coff1 = (gl.minimum(cp0 + 32, 49) * 2 + (ctw // 16) % 2) * 256 + cj * 16 + ck
    cmask1 = (cp0 + 32 + cj * 0 + ck * 0) < 50
    cmask0 = (cp0 + cj * 0 + ck * 0) >= 0
    pid = gl.program_id(0)
    nprog = gl.num_programs(0)
    g0 = gu_ptr + gl.minimum(pid, M - 1).to(gl.int64) * 2 * n
    async_copy.async_load(PG.index(0), g0 + coff0, mask=cmask0 & (pid < M))
    async_copy.async_load(PG.index(1), g0 + coff1, mask=cmask1 & (pid < M))
    async_copy.commit_group()
    osc = o_scale / gl.load(s_ptr)
    for mm in range(pid, M, nprog):
        m = mm.to(gl.int64)
        gbase = gu_ptr + m * 2 * n
        A1n = _load_fac(fac_ptr + 5120, 16, 16, 16, OPA)                   # natural-order A1 (tiles via ldmatrix)
        A1 = _load_fac(fac_ptr, 16, 16, 16, OPA)                           # permuted A1 (tiles from global memory)
        A2 = _load_fac(fac_ptr + 256, 16, 16, 16, OPA)
        xu0 = _g5_load(gbase, 2, n, tt, tw, tj, tk)                         # up round 0 in flight
        async_copy.wait_group(0)
        gl.barrier()
        if DBG:
            _stamp(dbg_ptr, m, 0, 16)
        zu0, zv0 = _g13_round_b(PG.index(0).permute([0, 2, 1]).load(OPB), A1n, A2, MMA, OPB)
        zu1, zv1 = _g13_round_b(PG.index(1).permute([0, 2, 1]).load(OPB), A1n, A2, MMA, OPB)
        T0.store(_cat_p(zu0, zu1))
        T1.store(_cat_p(zv0, zv1))
        gl.barrier()                                                        # PG consumed by every warp
        if DBG:
            _stamp(dbg_ptr, m, 8, 16)
        mn = mm + nprog
        gn = gu_ptr + gl.minimum(mn, M - 1).to(gl.int64) * 2 * n
        async_copy.async_load(PG.index(0), gn + coff0, mask=cmask0 & (mn < M))
        async_copy.async_load(PG.index(1), gn + coff1, mask=cmask1 & (mn < M))
        async_copy.commit_group()
        xu1 = _g5_load(gbase, 3, n, tt, tw, tj, tk)
        zu0, zv0 = _g12_round(xu0, A1, A2, MMA, OPB)
        zu1, zv1 = _g12_round(xu1, A1, A2, MMA, OPB)
        T2.store(_cat_p(zu0, zu1))
        T3.store(_cat_p(zv0, zv1))
        fence_async_shared()
        gl.barrier()
        if DBG:
            _stamp(dbg_ptr, m, 1, 16)
        if P2A:
            _g14_phase2(SSQ, Q0, Q1, Q2, Q3, g_scale, MMA3)
        elif P2R:
            _g15_phase2(SSQ, Q0, Q1, Q2, Q3, g_scale, MMA3)
        else:
            _g12_phase2(SSQ, Q0, Q1, Q2, Q3, g_scale, MMA3)
        if DBG:
            _stamp(dbg_ptr, m, 2, 16)
        A3 = _load_fac(fac_ptr + 512, 16, 16, 16, OPA)
        A4 = _load_fac(fac_ptr + 768, 16, 16, 16, OPA)
        _g12_phase3(T2, T3, A3, A4, osc, (h_ptr + m * n).to(gl.pointer_type(gl.int8)), tp, toff, MMA, OPB, BLK4)
        if DBG:
            _stamp(dbg_ptr, m, 4, 16)
    async_copy.wait_group(0)


@gluon.jit
def _k32b_g16(gu_ptr, h_ptr, s_ptr, fac_ptr, M, n, g_scale, o_scale, OB3: gl.constexpr, dbg_ptr=None,
              DBG: gl.constexpr = False):
    MMA: gl.constexpr = gl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[16, 1, 1], instr_shape=[1, 16, 8])
    OPA: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=MMA, k_width=2)
    OPB: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=MMA, k_width=2)
    MMA3: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 4], instr_shape=[16, 64, 16])
    NVL2: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=16, rank=2)
    SH3: gl.constexpr = gl.SharedLinearLayout(offset_bases=OB3)
    PSL: gl.constexpr = gl.SwizzledSharedLayout(vec=8, per_phase=4, max_phase=2, order=[2, 1, 0])
    BLK4: gl.constexpr = gl.BlockedLayout(size_per_thread=[1, 1, 1, 4], threads_per_warp=[1, 1, 8, 4],
                                          warps_per_cta=[1, 16, 1, 1], order=[3, 2, 1, 0])
    CPL: gl.constexpr = gl.BlockedLayout(size_per_thread=[1, 1, 8], threads_per_warp=[1, 16, 2],
                                         warps_per_cta=[16, 1, 1], order=[2, 1, 0])
    BL2: gl.constexpr = gl.BlockedLayout([1, 8], [8, 4], [8, 2], [1, 0])
    Q0 = gl.allocate_shared_memory(gl.bfloat16, [64, 256], NVL2)
    Q1 = gl.allocate_shared_memory(gl.bfloat16, [64, 256], NVL2)
    Q2 = gl.allocate_shared_memory(gl.bfloat16, [64, 256], NVL2)
    Q3 = gl.allocate_shared_memory(gl.bfloat16, [64, 256], NVL2)
    T0 = Q0._reinterpret(gl.bfloat16, [64, 16, 16], SH3)
    T1 = Q1._reinterpret(gl.bfloat16, [64, 16, 16], SH3)
    T2 = Q2._reinterpret(gl.bfloat16, [64, 16, 16], SH3)
    T3 = Q3._reinterpret(gl.bfloat16, [64, 16, 16], SH3)
    SSQ = gl.allocate_shared_memory(gl.bfloat16, [64, 64], NVL2)
    PG = gl.allocate_shared_memory(gl.bfloat16, [2, 64, 16, 16], PSL)    # next gate tiles [hh, (t, w), j, k]
    sr = gl.arange(0, 64, layout=gl.SliceLayout(1, BL2))
    sc = gl.arange(0, 64, layout=gl.SliceLayout(0, BL2))
    SSQ.store(gl.load(fac_ptr + 1024 + sr[:, None] * 64 + sc[None, :]))
    tt, tw, tj, tk = _idx4(4, 16, 16, 16, BLK4)
    tp = tt * 16 + tw
    toff = gl.minimum(tp, 49) * 512 + tj * 16 + tk
    ctw, cj, ck = _idx3(64, 16, 16, CPL)                                  # cp.async: tile (t, w), j, k
    cp0 = ((ctw // 16) // 2) * 16 + ctw % 16                                # p - 32 hh
    coff0 = (cp0 * 2 + (ctw // 16) % 2) * 256 + cj * 16 + ck                # hh = 0: p < 32, always valid
    coff1 = (gl.minimum(cp0 + 32, 49) * 2 + (ctw // 16) % 2) * 256 + cj * 16 + ck
    cmask1 = (cp0 + 32 + cj * 0 + ck * 0) < 50
    cmask0 = (cp0 + cj * 0 + ck * 0) >= 0
    pid = gl.program_id(0)
    nprog = gl.num_programs(0)
    g0 = gu_ptr + gl.minimum(pid, M - 1).to(gl.int64) * 2 * n
    async_copy.async_load(PG.index(0), g0 + coff0, mask=cmask0 & (pid < M))
    async_copy.async_load(PG.index(1), g0 + coff1, mask=cmask1 & (pid < M))
    async_copy.commit_group()
    osc = o_scale / gl.load(s_ptr)
    for mm in range(pid, M, nprog):
        m = mm.to(gl.int64)
        gbase = gu_ptr + m * 2 * n
        A1n = _load_fac(fac_ptr + 5120, 16, 16, 16, OPA)                   # natural-order A1 (tiles via ldmatrix)
        A1 = _load_fac(fac_ptr, 16, 16, 16, OPA)                           # permuted A1 (tiles from global memory)
        A2 = _load_fac(fac_ptr + 256, 16, 16, 16, OPA)
        xu0 = _g5_load(gbase, 2, n, tt, tw, tj, tk)                         # up round 0 in flight
        async_copy.wait_group(0)
        gl.barrier()
        if DBG:
            _stamp(dbg_ptr, m, 0, 16)
        zu0, zv0 = _g13_round_b(PG.index(0).permute([0, 2, 1]).load(OPB), A1n, A2, MMA, OPB)
        zu1, zv1 = _g13_round_b(PG.index(1).permute([0, 2, 1]).load(OPB), A1n, A2, MMA, OPB)
        T0.store(_cat_p(zu0, zu1))
        T1.store(_cat_p(zv0, zv1))
        fence_async_shared()
        gl.barrier()                                                        # PG consumed, gate slots complete
        if DBG:
            _stamp(dbg_ptr, m, 8, 16)
        mn = mm + nprog
        gn = gu_ptr + gl.minimum(mn, M - 1).to(gl.int64) * 2 * n
        async_copy.async_load(PG.index(0), gn + coff0, mask=cmask0 & (mn < M))
        async_copy.async_load(PG.index(1), gn + coff1, mask=cmask1 & (mn < M))
        async_copy.commit_group()
        xu1 = _g5_load(gbase, 3, n, tt, tw, tj, tk)
        s0, s1 = _g16_gate(SSQ, Q0, Q1, g_scale, MMA3)                      # while the up tiles arrive
        if DBG:
            _stamp(dbg_ptr, m, 9, 16)
        zu0, zv0 = _g12_round(xu0, A1, A2, MMA, OPB)
        zu1, zv1 = _g12_round(xu1, A1, A2, MMA, OPB)
        T2.store(_cat_p(zu0, zu1))
        T3.store(_cat_p(zv0, zv1))
        fence_async_shared()
        gl.barrier()
        if DBG:
            _stamp(dbg_ptr, m, 1, 16)
        _g16_up(SSQ, Q0, Q1, Q2, Q3, s0, s1, MMA3)
        if DBG:
            _stamp(dbg_ptr, m, 2, 16)
        A3 = _load_fac(fac_ptr + 512, 16, 16, 16, OPA)
        A4 = _load_fac(fac_ptr + 768, 16, 16, 16, OPA)
        _g12_phase3(T2, T3, A3, A4, osc, (h_ptr + m * n).to(gl.pointer_type(gl.int8)), tp, toff, MMA, OPB, BLK4)
        if DBG:
            _stamp(dbg_ptr, m, 4, 16)
    async_copy.wait_group(0)


@gluon.jit
def _k32b_g17(gu_ptr, h_ptr, s_ptr, fac_ptr, M, n, g_scale, o_scale, OB3: gl.constexpr, dbg_ptr=None,
              DBG: gl.constexpr = False):
    MMA: gl.constexpr = gl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[16, 1, 1], instr_shape=[1, 16, 8])
    OPA: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=MMA, k_width=2)
    OPB: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=MMA, k_width=2)
    MMA3: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 4], instr_shape=[16, 64, 16])
    NVL2: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=16, rank=2)
    SH3: gl.constexpr = gl.SharedLinearLayout(offset_bases=OB3)
    PSL: gl.constexpr = gl.SwizzledSharedLayout(vec=8, per_phase=4, max_phase=2, order=[2, 1, 0])
    BLK4: gl.constexpr = gl.BlockedLayout(size_per_thread=[1, 1, 1, 4], threads_per_warp=[1, 1, 8, 4],
                                          warps_per_cta=[1, 16, 1, 1], order=[3, 2, 1, 0])
    CPL: gl.constexpr = gl.BlockedLayout(size_per_thread=[1, 1, 8], threads_per_warp=[1, 16, 2],
                                         warps_per_cta=[16, 1, 1], order=[2, 1, 0])
    BL2: gl.constexpr = gl.BlockedLayout([1, 8], [8, 4], [8, 2], [1, 0])
    Q0 = gl.allocate_shared_memory(gl.bfloat16, [64, 256], NVL2)
    Q1 = gl.allocate_shared_memory(gl.bfloat16, [64, 256], NVL2)
    Q2 = gl.allocate_shared_memory(gl.bfloat16, [64, 256], NVL2)
    Q3 = gl.allocate_shared_memory(gl.bfloat16, [64, 256], NVL2)
    T0 = Q0._reinterpret(gl.bfloat16, [64, 16, 16], SH3)
    T1 = Q1._reinterpret(gl.bfloat16, [64, 16, 16], SH3)
    T2 = Q2._reinterpret(gl.bfloat16, [64, 16, 16], SH3)
    T3 = Q3._reinterpret(gl.bfloat16, [64, 16, 16], SH3)
    SSQ = gl.allocate_shared_memory(gl.bfloat16, [64, 64], NVL2)
    PG = gl.allocate_shared_memory(gl.bfloat16, [2, 64, 16, 16], PSL)    # next gate tiles [hh, (t, w), j, k]
    R2 = Q2._reinterpret(gl.bfloat16, [64, 16, 16], PSL)                # raw up tiles of round hh = 0 / 1, in the
    R3 = Q3._reinterpret(gl.bfloat16, [64, 16, 16], PSL)                # up slots before phase 1 fills them
    sr = gl.arange(0, 64, layout=gl.SliceLayout(1, BL2))
    sc = gl.arange(0, 64, layout=gl.SliceLayout(0, BL2))
    SSQ.store(gl.load(fac_ptr + 1024 + sr[:, None] * 64 + sc[None, :]))
    tt, tw, tj, tk = _idx4(4, 16, 16, 16, BLK4)
    tp = tt * 16 + tw
    toff = gl.minimum(tp, 49) * 512 + tj * 16 + tk
    ctw, cj, ck = _idx3(64, 16, 16, CPL)                                  # cp.async: tile (t, w), j, k
    cp0 = ((ctw // 16) // 2) * 16 + ctw % 16                                # p - 32 hh
    coff0 = (cp0 * 2 + (ctw // 16) % 2) * 256 + cj * 16 + ck                # hh = 0: p < 32, always valid
    coff1 = (gl.minimum(cp0 + 32, 49) * 2 + (ctw // 16) % 2) * 256 + cj * 16 + ck
    cmask1 = (cp0 + 32 + cj * 0 + ck * 0) < 50
    cmask0 = (cp0 + cj * 0 + ck * 0) >= 0
    pid = gl.program_id(0)
    nprog = gl.num_programs(0)
    g0 = gu_ptr + gl.minimum(pid, M - 1).to(gl.int64) * 2 * n
    async_copy.async_load(PG.index(0), g0 + coff0, mask=cmask0 & (pid < M))
    async_copy.async_load(PG.index(1), g0 + coff1, mask=cmask1 & (pid < M))
    async_copy.commit_group()
    osc = o_scale / gl.load(s_ptr)
    for mm in range(pid, M, nprog):
        m = mm.to(gl.int64)
        gbase = gu_ptr + m * 2 * n
        A1n = _load_fac(fac_ptr + 5120, 16, 16, 16, OPA)                   # natural-order A1 (tiles via ldmatrix)
        A2 = _load_fac(fac_ptr + 256, 16, 16, 16, OPA)
        async_copy.wait_group(0)
        gl.barrier()
        if DBG:
            _stamp(dbg_ptr, m, 0, 16)
        # up tiles of this token -> the free up slots (cp.async), then the next token's gate tiles
        async_copy.async_load(R2, gbase + n + coff0, mask=cmask0)
        async_copy.async_load(R3, gbase + n + coff1, mask=cmask1)
        async_copy.commit_group()
        zu0, zv0 = _g13_round_b(PG.index(0).permute([0, 2, 1]).load(OPB), A1n, A2, MMA, OPB)
        zu1, zv1 = _g13_round_b(PG.index(1).permute([0, 2, 1]).load(OPB), A1n, A2, MMA, OPB)
        T0.store(_cat_p(zu0, zu1))
        T1.store(_cat_p(zv0, zv1))
        fence_async_shared()
        gl.barrier()                                                        # PG consumed, gate slots complete
        if DBG:
            _stamp(dbg_ptr, m, 8, 16)
        mn = mm + nprog
        gn = gu_ptr + gl.minimum(mn, M - 1).to(gl.int64) * 2 * n
        async_copy.async_load(PG.index(0), gn + coff0, mask=cmask0 & (mn < M))
        async_copy.async_load(PG.index(1), gn + coff1, mask=cmask1 & (mn < M))
        async_copy.commit_group()
        s0, s1 = _g16_gate(SSQ, Q0, Q1, g_scale, MMA3)                      # while the up tiles arrive
        if DBG:
            _stamp(dbg_ptr, m, 9, 16)
        async_copy.wait_group(1)                                            # up tiles (the gate prefetch may pend)
        gl.barrier()
        xb0 = R2.permute([0, 2, 1]).load(OPB)
        xb1 = R3.permute([0, 2, 1]).load(OPB)
        gl.barrier()                                                        # raw tiles read before the slots are written
        A1n = _load_fac(fac_ptr + 5120, 16, 16, 16, OPA)
        zu0, zv0 = _g13_round_b(xb0, A1n, A2, MMA, OPB)
        zu1, zv1 = _g13_round_b(xb1, A1n, A2, MMA, OPB)
        T2.store(_cat_p(zu0, zu1))
        T3.store(_cat_p(zv0, zv1))
        fence_async_shared()
        gl.barrier()
        if DBG:
            _stamp(dbg_ptr, m, 1, 16)
        _g16_up(SSQ, Q0, Q1, Q2, Q3, s0, s1, MMA3)
        if DBG:
            _stamp(dbg_ptr, m, 2, 16)
        A3 = _load_fac(fac_ptr + 512, 16, 16, 16, OPA)
        A4 = _load_fac(fac_ptr + 768, 16, 16, 16, OPA)
        _g12_phase3(T2, T3, A3, A4, osc, (h_ptr + m * n).to(gl.pointer_type(gl.int8)), tp, toff, MMA, OPB, BLK4)
        if DBG:
            _stamp(dbg_ptr, m, 4, 16)
    async_copy.wait_group(0)


# ---- g18 (resumed 2026-10-28 22:30): g13 with
#   (a) the next token's UP tiles prefetched too (cp.async into slots 0 / 1, which phase 2 frees after its first four
#       products): phase 1 of a token reads both gate (PG) and up (slots 0 / 1) from shared memory, nothing from global;
#       order per token: phase 1 up (raw slots 0|1 -> up U / V in slots 2 / 3), phase 1 gate (PG -> slots 0 / 1),
#       prefetch gate(t+1) -> PG, phase 2 (U' / V' written to slots 2 / 3, W in place in slots 2 / 3; after the U' / V'
#       barrier: prefetch up(t+1) -> slots 0|1), phase 3 (slots 2 / 3 -> FP8 -> global);
#   (b) RS wgmma in phase 2 (A = S held in registers, B = slots): phase 2 was bound by shared-memory bandwidth (SS at
#       N = 64 per warpgroup re-reads S once per warpgroup and product: 384 KB of the ~640 KB a token moves through
#       shared memory in phase 2);
#   (c) the H16 factor fragments (H for both tile sides, A3 for phase 3) loaded once (H16 is symmetric: A1n = A2 =
#       A4 = H), no per-token global loads in front of the first mma.
@gluon.jit
def _g18_mma(Sa, Q, z32, ABL: gl.constexpr):
    if ABL & 2:
        return z32.to(gl.bfloat16)                                                     # ablation: no product
    return warpgroup_mma(Sa, Q, z32, use_acc=False).to(gl.bfloat16)


@gluon.jit
def _g18_ld(Q, gsb, MMA3: gl.constexpr, ABL: gl.constexpr):
    if ABL & 4:
        return gsb                                                                     # ablation: no slot load
    return Q.load(MMA3)


@gluon.jit
def _g18_silu(x, ABL: gl.constexpr):
    if ABL & 1:
        return x                                                                       # ablation: no SiLU
    return _bsilu(x)


@gluon.jit
def _g18_phase2(Sa, Q0, Q1, Q2, Q3, R0, R1, upn, coff0, coff1, cm0, cm1, g_scale, MMA3: gl.constexpr,
                dbg_ptr, m, ABL: gl.constexpr = 0, DBG: gl.constexpr = False):
    # ABL (timing ablations only, wrong output): 1 no SiLU, 2 no wgmma, 4 no elementwise slot loads, 8 no phase 2
    z32 = gl.zeros([64, 256], gl.float32, MMA3)
    gsb = (z32 + 0.5 * g_scale).to(gl.bfloat16)
    if ABL & 8:
        gl.barrier()
        async_copy.async_load(R0, upn + coff0, mask=cm0)
        async_copy.async_load(R1, upn + coff1, mask=cm1)
        async_copy.commit_group()
        gl.barrier()
    else:
        a = _g18_mma(Sa, Q0, z32, ABL)                                                    # S gU
        s0 = _g18_silu(_bmul(_badd(a, _g18_ld(Q1, gsb, MMA3, ABL)), gsb), ABL)            # silu(g_scale (S gU + gV))
        if DBG:
            _stamp(dbg_ptr, m, 5, 16)
        b = _g18_mma(Sa, Q2, z32, ABL)                                                    # S uU
        h0 = _bmul(s0, _badd(b, _g18_ld(Q3, gsb, MMA3, ABL)))
        if DBG:
            _stamp(dbg_ptr, m, 6, 16)
        a = _g18_mma(Sa, Q1, z32, ABL)                                                    # S gV
        s1 = _g18_silu(_bmul(_bsub(a, _g18_ld(Q0, gsb, MMA3, ABL)), gsb), ABL)
        if DBG:
            _stamp(dbg_ptr, m, 7, 16)
        b = _g18_mma(Sa, Q3, z32, ABL)                                                    # S uV
        h1 = _bmul(s1, _bsub(b, _g18_ld(Q2, gsb, MMA3, ABL)))
        up, vp = _addsub_bf16x2(h0, h1)                                                   # V's Paley step
        if DBG:
            _stamp(dbg_ptr, m, 9, 16)
        Q2.store(up)                                                                      # (each warp rewrites exactly
        Q3.store(vp)                                                                      #  the elements it read)
        fence_async_shared()
        gl.barrier()                                                                      # slots 0 / 1 read by all warps
        if DBG:
            _stamp(dbg_ptr, m, 11, 16)
        async_copy.async_load(R0, upn + coff0, mask=cm0)                                  # next token's up tiles
        async_copy.async_load(R1, upn + coff1, mask=cm1)
        async_copy.commit_group()
        w0 = _badd(_g18_mma(Sa, Q2, z32, ABL), vp)                                        # S U' + V'
        if DBG:
            _stamp(dbg_ptr, m, 12, 16)
        w1 = _bsub(_g18_mma(Sa, Q3, z32, ABL), up)                                        # S V' - U'
        Q2.store(w0)                                                                      # in place: both products done
        Q3.store(w1)
        gl.barrier()


# ---- g19: g18 with phase 2 software-pipelined: every product is split into two column halves (cols 0..127 / 128..255
# of the slots; warpgroup g owns columns 32 g .. 32 g + 31 of each half, a free choice since phase 2 is position-wise),
# issued as async RS wgmma (m64n32k16) with two in flight, so the tensor cores run the next half-product while the
# warpgroup does the elementwise work (SiLU, products, Paley steps, shared-memory loads / stores) of the previous one.
@gluon.jit
def _g19_phase2(Sa, Q0, Q1, Q2, Q3, R0, R1, upn, coff0, coff1, cm0, cm1, g_scale, MMA3H: gl.constexpr):
    z = gl.zeros([64, 128], gl.float32, MMA3H)
    gsb = (z + 0.5 * g_scale).to(gl.bfloat16)
    q0a = Q0.slice(0, 128, 1)
    q0b = Q0.slice(128, 128, 1)
    q1a = Q1.slice(0, 128, 1)
    q1b = Q1.slice(128, 128, 1)
    q2a = Q2.slice(0, 128, 1)
    q2b = Q2.slice(128, 128, 1)
    q3a = Q3.slice(0, 128, 1)
    q3b = Q3.slice(128, 128, 1)
    t0 = warpgroup_mma(Sa, q0a, z, use_acc=False, is_async=True)                     # S gU
    t1 = warpgroup_mma(Sa, q0b, z, use_acc=False, is_async=True)
    a = warpgroup_mma_wait(1, deps=[t0])
    s0a = _bsilu(_bmul(_badd(a.to(gl.bfloat16), q1a.load(MMA3H)), gsb))               # silu(g_scale (S gU + gV))
    t2 = warpgroup_mma(Sa, q2a, z, use_acc=False, is_async=True)                     # S uU
    a = warpgroup_mma_wait(1, deps=[t1])
    s0b = _bsilu(_bmul(_badd(a.to(gl.bfloat16), q1b.load(MMA3H)), gsb))
    t3 = warpgroup_mma(Sa, q2b, z, use_acc=False, is_async=True)
    b = warpgroup_mma_wait(1, deps=[t2])
    h0a = _bmul(s0a, _badd(b.to(gl.bfloat16), q3a.load(MMA3H)))
    t4 = warpgroup_mma(Sa, q1a, z, use_acc=False, is_async=True)                     # S gV
    b = warpgroup_mma_wait(1, deps=[t3])
    h0b = _bmul(s0b, _badd(b.to(gl.bfloat16), q3b.load(MMA3H)))
    t5 = warpgroup_mma(Sa, q1b, z, use_acc=False, is_async=True)
    a = warpgroup_mma_wait(1, deps=[t4])
    s1a = _bsilu(_bmul(_bsub(a.to(gl.bfloat16), q0a.load(MMA3H)), gsb))
    t6 = warpgroup_mma(Sa, q3a, z, use_acc=False, is_async=True)                     # S uV
    a = warpgroup_mma_wait(1, deps=[t5])
    s1b = _bsilu(_bmul(_bsub(a.to(gl.bfloat16), q0b.load(MMA3H)), gsb))
    t7 = warpgroup_mma(Sa, q3b, z, use_acc=False, is_async=True)
    b = warpgroup_mma_wait(1, deps=[t6])
    upa, vpa = _addsub_bf16x2(h0a, _bmul(s1a, _bsub(b.to(gl.bfloat16), q2a.load(MMA3H))))   # V's Paley step
    q2a.store(upa)                                     # half a of slots 2 / 3 no longer read (t2, t6 done; t7 reads
    q3a.store(vpa)                                     # half b); each warp rewrites the elements it read
    b = warpgroup_mma_wait(0, deps=[t7])
    upb, vpb = _addsub_bf16x2(h0b, _bmul(s1b, _bsub(b.to(gl.bfloat16), q2b.load(MMA3H))))
    q2b.store(upb)
    q3b.store(vpb)
    fence_async_shared()
    gl.barrier()                                                                      # slots 0 / 1 read by all warps
    async_copy.async_load(R0, upn + coff0, mask=cm0)                                  # next token's up tiles
    async_copy.async_load(R1, upn + coff1, mask=cm1)
    async_copy.commit_group()
    t8 = warpgroup_mma(Sa, q2a, z, use_acc=False, is_async=True)                     # S U'
    t9 = warpgroup_mma(Sa, q3a, z, use_acc=False, is_async=True)                     # S V'
    e = warpgroup_mma_wait(1, deps=[t8])
    w0a = _badd(e.to(gl.bfloat16), vpa)
    t10 = warpgroup_mma(Sa, q2b, z, use_acc=False, is_async=True)
    e = warpgroup_mma_wait(1, deps=[t9])
    w1a = _bsub(e.to(gl.bfloat16), upa)
    q2a.store(w0a)                                                                    # in place: t8, t9 done
    q3a.store(w1a)
    t11 = warpgroup_mma(Sa, q3b, z, use_acc=False, is_async=True)
    e = warpgroup_mma_wait(1, deps=[t10])
    w0b = _badd(e.to(gl.bfloat16), vpb)
    e = warpgroup_mma_wait(0, deps=[t11])
    w1b = _bsub(e.to(gl.bfloat16), upb)
    q2b.store(w0b)
    q3b.store(w1b)
    gl.barrier()


# ---- g20: g19's async halves in a lower-register order: column half a is finished (G0, H0, G1, H1 -> U', V' stored)
# before half b starts, with the next half-product always issued before the elementwise work of the current one
# (at most two in flight); the W products likewise. Fewer values live at once than g19 (which spilled 96 B).
@gluon.jit
def _g20_half(Sa, qg0, qg1, qu0, qu1, gsb, z, MMA3H: gl.constexpr, t0, nxt, NXT: gl.constexpr):
    # one column half of phase 2: t0 = S gU already in flight; issues S uU, S gV, S uV and (NXT) the first product of
    # the next half (S nxt), returns U', V' and the in-flight token of the next half (t0 again if not NXT)
    t1 = warpgroup_mma(Sa, qu0, z, use_acc=False, is_async=True)                     # S uU
    a = warpgroup_mma_wait(1, deps=[t0])
    s0 = _bsilu(_bmul(_badd(a.to(gl.bfloat16), qg1.load(MMA3H)), gsb))                # silu(g_scale (S gU + gV))
    t2 = warpgroup_mma(Sa, qg1, z, use_acc=False, is_async=True)                     # S gV
    b = warpgroup_mma_wait(1, deps=[t1])
    h0 = _bmul(s0, _badd(b.to(gl.bfloat16), qu1.load(MMA3H)))
    t3 = warpgroup_mma(Sa, qu1, z, use_acc=False, is_async=True)                     # S uV
    a = warpgroup_mma_wait(1, deps=[t2])
    s1 = _bsilu(_bmul(_bsub(a.to(gl.bfloat16), qg0.load(MMA3H)), gsb))
    if NXT:
        tn = warpgroup_mma(Sa, nxt, z, use_acc=False, is_async=True)                 # next half's first product
        b = warpgroup_mma_wait(1, deps=[t3])
    else:
        tn = t0
        b = warpgroup_mma_wait(0, deps=[t3])
    up, vp = _addsub_bf16x2(h0, _bmul(s1, _bsub(b.to(gl.bfloat16), qu0.load(MMA3H))))
    return up, vp, tn


@gluon.jit
def _g20_phase2(Sa, Q0, Q1, Q2, Q3, R0, R1, upn, coff0, coff1, cm0, cm1, g_scale, MMA3H: gl.constexpr):
    z = gl.zeros([64, 128], gl.float32, MMA3H)
    gsb = (z + 0.5 * g_scale).to(gl.bfloat16)
    q0a = Q0.slice(0, 128, 1)
    q0b = Q0.slice(128, 128, 1)
    q1a = Q1.slice(0, 128, 1)
    q1b = Q1.slice(128, 128, 1)
    q2a = Q2.slice(0, 128, 1)
    q2b = Q2.slice(128, 128, 1)
    q3a = Q3.slice(0, 128, 1)
    q3b = Q3.slice(128, 128, 1)
    t = warpgroup_mma(Sa, q0a, z, use_acc=False, is_async=True)                      # S gU, half a
    upa, vpa, t = _g20_half(Sa, q0a, q1a, q2a, q3a, gsb, z, MMA3H, t, q0b, True)
    q2a.store(upa)                                     # half a of slots 2 / 3: all its reads are done (t1, t3
    q3a.store(vpa)                                     # waited, loads issued); each warp rewrites what it read
    upb, vpb, t = _g20_half(Sa, q0b, q1b, q2b, q3b, gsb, z, MMA3H, t, q0b, False)
    q2b.store(upb)
    q3b.store(vpb)
    fence_async_shared()
    gl.barrier()                                                                      # slots 0 / 1 read by all warps
    async_copy.async_load(R0, upn + coff0, mask=cm0)                                  # next token's up tiles
    async_copy.async_load(R1, upn + coff1, mask=cm1)
    async_copy.commit_group()
    t8 = warpgroup_mma(Sa, q2a, z, use_acc=False, is_async=True)                     # S U'
    t9 = warpgroup_mma(Sa, q3a, z, use_acc=False, is_async=True)                     # S V'
    e = warpgroup_mma_wait(1, deps=[t8])
    w0a = _badd(e.to(gl.bfloat16), vpa)
    t10 = warpgroup_mma(Sa, q2b, z, use_acc=False, is_async=True)
    e = warpgroup_mma_wait(1, deps=[t9])
    w1a = _bsub(e.to(gl.bfloat16), upa)
    q2a.store(w0a)                                                                    # in place: t8, t9 done
    q3a.store(w1a)
    t11 = warpgroup_mma(Sa, q3b, z, use_acc=False, is_async=True)
    e = warpgroup_mma_wait(1, deps=[t10])
    w0b = _badd(e.to(gl.bfloat16), vpb)
    e = warpgroup_mma_wait(0, deps=[t11])
    w1b = _bsub(e.to(gl.bfloat16), upb)
    q2b.store(w0b)
    q3b.store(w1b)
    gl.barrier()


@gluon.jit
def _k32b_g18(gu_ptr, h_ptr, s_ptr, fac_ptr, M, n, g_scale, o_scale, OB3: gl.constexpr, dbg_ptr=None,
              DBG: gl.constexpr = False, P2P: gl.constexpr = 0, ABL: gl.constexpr = 0):
    MMA: gl.constexpr = gl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[16, 1, 1], instr_shape=[1, 16, 8])
    OPA: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=MMA, k_width=2)
    OPB: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=MMA, k_width=2)
    MMA3: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 4], instr_shape=[16, 64, 16])
    OPA3: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=MMA3, k_width=2)
    MMA3H: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 4], instr_shape=[16, 32, 16])
    OPA3H: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=MMA3H, k_width=2)
    NVL2: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=16, rank=2)
    SH3: gl.constexpr = gl.SharedLinearLayout(offset_bases=OB3)
    PSL: gl.constexpr = gl.SwizzledSharedLayout(vec=8, per_phase=4, max_phase=2, order=[2, 1, 0])
    BLK4: gl.constexpr = gl.BlockedLayout(size_per_thread=[1, 1, 1, 4], threads_per_warp=[1, 1, 8, 4],
                                          warps_per_cta=[1, 16, 1, 1], order=[3, 2, 1, 0])
    CPL: gl.constexpr = gl.BlockedLayout(size_per_thread=[1, 1, 8], threads_per_warp=[1, 16, 2],
                                         warps_per_cta=[16, 1, 1], order=[2, 1, 0])
    BL2: gl.constexpr = gl.BlockedLayout([1, 8], [8, 4], [8, 2], [1, 0])
    Q0 = gl.allocate_shared_memory(gl.bfloat16, [64, 256], NVL2)
    Q1 = gl.allocate_shared_memory(gl.bfloat16, [64, 256], NVL2)
    Q2 = gl.allocate_shared_memory(gl.bfloat16, [64, 256], NVL2)
    Q3 = gl.allocate_shared_memory(gl.bfloat16, [64, 256], NVL2)
    T0 = Q0._reinterpret(gl.bfloat16, [64, 16, 16], SH3)
    T1 = Q1._reinterpret(gl.bfloat16, [64, 16, 16], SH3)
    T2 = Q2._reinterpret(gl.bfloat16, [64, 16, 16], SH3)
    T3 = Q3._reinterpret(gl.bfloat16, [64, 16, 16], SH3)
    R0 = Q0._reinterpret(gl.bfloat16, [64, 16, 16], PSL)                # raw up tiles, round hh = 0 / 1
    R1 = Q1._reinterpret(gl.bfloat16, [64, 16, 16], PSL)
    SSQ = gl.allocate_shared_memory(gl.bfloat16, [64, 64], NVL2)
    PG = gl.allocate_shared_memory(gl.bfloat16, [2, 64, 16, 16], PSL)    # raw gate tiles [hh, (t, w), j, k]
    sr = gl.arange(0, 64, layout=gl.SliceLayout(1, BL2))
    sc = gl.arange(0, 64, layout=gl.SliceLayout(0, BL2))
    SSQ.store(gl.load(fac_ptr + 1024 + sr[:, None] * 64 + sc[None, :]))
    tt, tw, tj, tk = _idx4(4, 16, 16, 16, BLK4)
    tp = tt * 16 + tw
    toff = gl.minimum(tp, 49) * 512 + tj * 16 + tk
    ctw, cj, ck = _idx3(64, 16, 16, CPL)                                  # cp.async: tile (t, w), j, k
    cp0 = ((ctw // 16) // 2) * 16 + ctw % 16                                # p - 32 hh
    coff0 = (cp0 * 2 + (ctw // 16) % 2) * 256 + cj * 16 + ck                # hh = 0: p < 32, always valid
    coff1 = (gl.minimum(cp0 + 32, 49) * 2 + (ctw // 16) % 2) * 256 + cj * 16 + ck
    cmask1 = (cp0 + 32 + cj * 0 + ck * 0) < 50
    cmask0 = (cp0 + cj * 0 + ck * 0) >= 0
    pid = gl.program_id(0)
    nprog = gl.num_programs(0)
    g0 = gu_ptr + gl.minimum(pid, M - 1).to(gl.int64) * 2 * n
    async_copy.async_load(PG.index(0), g0 + coff0, mask=cmask0 & (pid < M))
    async_copy.async_load(PG.index(1), g0 + coff1, mask=cmask1 & (pid < M))
    async_copy.async_load(R0, g0 + n + coff0, mask=cmask0 & (pid < M))
    async_copy.async_load(R1, g0 + n + coff1, mask=cmask1 & (pid < M))
    async_copy.commit_group()
    osc = o_scale / gl.load(s_ptr)
    Hf = _load_fac(fac_ptr + 5120, 16, 16, 16, OPA)                       # H16 (natural order; symmetric)
    A3 = _load_fac(fac_ptr + 512, 16, 16, 16, OPA)                        # phase-3 left factor (permuted columns)
    fence_async_shared()
    gl.barrier()
    if P2P > 0:
        Sa = SSQ.load(OPA3H)                                              # S (64 x 64, padded) as the wgmma A operand
    else:
        Sa = SSQ.load(OPA3)
    for mm in range(pid, M, nprog):
        m = mm.to(gl.int64)
        async_copy.wait_group(0)
        gl.barrier()
        if DBG:
            _stamp(dbg_ptr, m, 0, 16)
        # ---- phase 1, up: raw tiles in slots 0|1 -> up U / V in slots 2 / 3 ----
        zu0, zv0 = _g13_round_b(R0.permute([0, 2, 1]).load(OPB), Hf, Hf, MMA, OPB)
        zu1, zv1 = _g13_round_b(R1.permute([0, 2, 1]).load(OPB), Hf, Hf, MMA, OPB)
        T2.store(_cat_p(zu0, zu1))
        T3.store(_cat_p(zv0, zv1))
        gl.barrier()                                                        # raw up tiles consumed by every warp
        if DBG:
            _stamp(dbg_ptr, m, 8, 16)
        # ---- phase 1, gate: PG -> gate U / V in slots 0 / 1 ----
        zu0, zv0 = _g13_round_b(PG.index(0).permute([0, 2, 1]).load(OPB), Hf, Hf, MMA, OPB)
        zu1, zv1 = _g13_round_b(PG.index(1).permute([0, 2, 1]).load(OPB), Hf, Hf, MMA, OPB)
        T0.store(_cat_p(zu0, zu1))
        T1.store(_cat_p(zv0, zv1))
        fence_async_shared()
        gl.barrier()                                                        # PG consumed, slots complete
        if DBG:
            _stamp(dbg_ptr, m, 1, 16)
        mn = mm + nprog
        gn = gu_ptr + gl.minimum(mn, M - 1).to(gl.int64) * 2 * n
        async_copy.async_load(PG.index(0), gn + coff0, mask=cmask0 & (mn < M))
        async_copy.async_load(PG.index(1), gn + coff1, mask=cmask1 & (mn < M))
        async_copy.commit_group()
        # ---- phase 2 (prefetches up(t+1) into slots 0|1 once they are free) ----
        if P2P == 2:
            _g20_phase2(Sa, Q0, Q1, Q2, Q3, R0, R1, gn + n, coff0, coff1, cmask0 & (mn < M), cmask1 & (mn < M),
                        g_scale, MMA3H)
        elif P2P == 1:
            _g19_phase2(Sa, Q0, Q1, Q2, Q3, R0, R1, gn + n, coff0, coff1, cmask0 & (mn < M), cmask1 & (mn < M),
                        g_scale, MMA3H)
        else:
            _g18_phase2(Sa, Q0, Q1, Q2, Q3, R0, R1, gn + n, coff0, coff1, cmask0 & (mn < M), cmask1 & (mn < M),
                        g_scale, MMA3, dbg_ptr, m, ABL, DBG)
        if DBG:
            _stamp(dbg_ptr, m, 2, 16)
        # ---- phase 3: slots 2 / 3 -> FP8 ----
        _g12_phase3(T2, T3, A3, Hf, osc, (h_ptr + m * n).to(gl.pointer_type(gl.int8)), tp, toff, MMA, OPB, BLK4)
        if DBG:
            _stamp(dbg_ptr, m, 4, 16)
    async_copy.wait_group(0)


def setup_g18(key):
    return _setup_g5(key)


def run_g18(st, gu, h8, s, dbg=None):
    M, n = h8.shape
    return _k32b_g18[(min(M, NUM_SMS),)](gu, h8, s, st["fac"], M, n, st["g_scale"], st["o_scale"], OB3=SWZ_K3,
                                        dbg_ptr=dbg if dbg is not None else s, DBG=dbg is not None,
                                        P2P=st.get("p2p", 0), ABL=st.get("abl", 0), num_warps=16)


def setup_g18x(key, abl):
    # timing ablations of g18 (wrong output by design): g18x1 no SiLU, x2 no wgmma, x4 no slot loads, x8 no phase 2
    st = _setup_g5(key); st["abl"] = abl
    return st


def setup_g19(key):
    st = _setup_g5(key); st["p2p"] = 1
    return st


def setup_g20(key):
    st = _setup_g5(key); st["p2p"] = 2
    return st


def run_g20(st, gu, h8, s, dbg=None):
    return run_g18(st, gu, h8, s, dbg)


def run_g19(st, gu, h8, s, dbg=None):
    return run_g18(st, gu, h8, s, dbg)


def setup_g13(key):
    return _setup_g5(key)


def setup_g14(key):
    st = _setup_g5(key); st["p2a"] = True
    return st


def run_g14(st, gu, h8, s, dbg=None):
    return run_g13(st, gu, h8, s, dbg)


def setup_g16(key):
    return _setup_g5(key)


def run_g16(st, gu, h8, s, dbg=None):
    M, n = h8.shape
    return _k32b_g16[(min(M, NUM_SMS),)](gu, h8, s, st["fac"], M, n, st["g_scale"], st["o_scale"], OB3=SWZ_K3,
                                        dbg_ptr=dbg if dbg is not None else s, DBG=dbg is not None, num_warps=16)


def setup_g17(key):
    return _setup_g5(key)


def run_g17(st, gu, h8, s, dbg=None):
    M, n = h8.shape
    return _k32b_g17[(min(M, NUM_SMS),)](gu, h8, s, st["fac"], M, n, st["g_scale"], st["o_scale"], OB3=SWZ_K3,
                                        dbg_ptr=dbg if dbg is not None else s, DBG=dbg is not None, num_warps=16)


def setup_g15(key):
    st = _setup_g5(key); st["p2r"] = True
    return st


def run_g15(st, gu, h8, s, dbg=None):
    return run_g13(st, gu, h8, s, dbg)


def run_g13(st, gu, h8, s, dbg=None):
    M, n = h8.shape
    return _k32b_g13[(min(M, NUM_SMS),)](gu, h8, s, st["fac"], M, n, st["g_scale"], st["o_scale"], OB3=SWZ_K3,
                                        dbg_ptr=dbg if dbg is not None else s, DBG=dbg is not None,
                                        P2A=st.get("p2a", False), P2R=st.get("p2r", False), num_warps=16)


def setup_g11(key):
    st = _setup_g5(key)
    st["tbf"] = True
    return st


def run_g11(st, gu, h8, s, dbg=None):
    M, n = h8.shape
    return _k32b_g11[(M,)](gu, h8, s, st["fac"], n, st["g_scale"], st["o_scale"], OB3=SWZ_K3, TBF=st.get("tbf", True),
                           dbg_ptr=dbg if dbg is not None else s, DBG=dbg is not None, num_warps=16)


IRSPEC = {"_k32b_g18": dict(sig={"gu_ptr": "*bf16", "h_ptr": "*fp8e4nv", "s_ptr": "*fp32", "fac_ptr": "*bf16", "M": "i32",
                                 "n": "i32", "g_scale": "fp32", "o_scale": "fp32", "OB3": "constexpr", "dbg_ptr": "*i64",
                                 "DBG": "constexpr", "P2P": "constexpr", "ABL": "constexpr"},
                            const={"OB3": SWZ_K3, "DBG": False, "P2P": 0, "ABL": 0},
                            num_warps=16),
          "_k32b_g17": dict(sig={"gu_ptr": "*bf16", "h_ptr": "*fp8e4nv", "s_ptr": "*fp32", "fac_ptr": "*bf16", "M": "i32",
                                 "n": "i32", "g_scale": "fp32", "o_scale": "fp32", "OB3": "constexpr", "dbg_ptr": "*i64",
                                 "DBG": "constexpr"}, const={"OB3": SWZ_K3, "DBG": False}, num_warps=16),
          "_k32b_g16": dict(sig={"gu_ptr": "*bf16", "h_ptr": "*fp8e4nv", "s_ptr": "*fp32", "fac_ptr": "*bf16", "M": "i32",
                                 "n": "i32", "g_scale": "fp32", "o_scale": "fp32", "OB3": "constexpr", "dbg_ptr": "*i64",
                                 "DBG": "constexpr"}, const={"OB3": SWZ_K3, "DBG": False}, num_warps=16),
          "_k32b_g13": dict(sig={"gu_ptr": "*bf16", "h_ptr": "*fp8e4nv", "s_ptr": "*fp32", "fac_ptr": "*bf16", "M": "i32",
                                 "n": "i32", "g_scale": "fp32", "o_scale": "fp32", "OB3": "constexpr", "dbg_ptr": "*i64",
                                 "DBG": "constexpr", "P2A": "constexpr", "P2R": "constexpr"},
                            const={"OB3": SWZ_K3, "DBG": False, "P2A": False, "P2R": True},
                            num_warps=16),
          "_k32b_g12": dict(sig={"gu_ptr": "*bf16", "h_ptr": "*fp8e4nv", "s_ptr": "*fp32", "fac_ptr": "*bf16", "n": "i32",
                                 "g_scale": "fp32", "o_scale": "fp32", "OB3": "constexpr", "dbg_ptr": "*i64",
                                 "DBG": "constexpr"}, const={"OB3": SWZ_K3, "DBG": False}, num_warps=16),
          "_k32b_g11": dict(sig={"gu_ptr": "*bf16", "h_ptr": "*fp8e4nv", "s_ptr": "*fp32", "fac_ptr": "*bf16", "n": "i32",
                                 "g_scale": "fp32", "o_scale": "fp32", "OB3": "constexpr",
                                 "TBF": "constexpr", "dbg_ptr": "*i64", "DBG": "constexpr"},
                            const={"OB3": SWZ_K3, "TBF": True, "DBG": False}, num_warps=16)}


def launch_args(variant, st, gu, h8, s):
    # (jit fn, positional args, keyword args) of a variant, for compile-only reports (hadamard_a_info)
    M, n = h8.shape
    if variant == "g11":
        return _k32b_g11, (gu, h8, s, st["fac"], n, st["g_scale"], st["o_scale"]), dict(OB3=SWZ_K3, TBF=st.get("tbf", True),
                                                                                       num_warps=16)
    if variant == "g12":
        return _k32b_g12, (gu, h8, s, st["fac"], n, st["g_scale"], st["o_scale"]), dict(OB3=SWZ_K3, num_warps=16)
    if variant in ("g13", "g14", "g15"):
        return _k32b_g13, (gu, h8, s, st["fac"], M, n, st["g_scale"], st["o_scale"]), dict(
            OB3=SWZ_K3, P2A=st.get("p2a", False), P2R=st.get("p2r", False), num_warps=16)
    if variant == "g16":
        return _k32b_g16, (gu, h8, s, st["fac"], M, n, st["g_scale"], st["o_scale"]), dict(OB3=SWZ_K3, num_warps=16)
    if variant in ("g18", "g19", "g20"):
        return _k32b_g18, (gu, h8, s, st["fac"], M, n, st["g_scale"], st["o_scale"]), dict(
            OB3=SWZ_K3, P2P=st.get("p2p", 0), num_warps=16)
    if variant == "g17":
        return _k32b_g17, (gu, h8, s, st["fac"], M, n, st["g_scale"], st["o_scale"]), dict(OB3=SWZ_K3, num_warps=16)
    if variant in ("g3d", "f4_8b"):
        from hidden_kernels import hadamard_a as H
        return H._k8b_g3, (gu, h8, s, st["fac"], M, n, st["g_scale"], st["o_scale"], s), dict(
            OB=H.SWZ_G3, DBG=False, PERSIST=False, H4BF=True, EARLY=True, TBF=True, num_warps=16)
    raise KeyError(variant)

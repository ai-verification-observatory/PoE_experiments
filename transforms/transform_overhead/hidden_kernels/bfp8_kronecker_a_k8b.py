# bfp8_kronecker_a, 8B (R x C = 96 x 128): "k8b" = k8s (the synchronous Gluon port of kronecker_a_k8, block-scaled FP8
# output, README.md) with (1) X and the factors brought into SMEM by cp.async (Ampere async copies: no registers, no
# mbarrier; completion by cp.async.wait_group, a hardware wait), (2) each GEMM stage's wgmmas issued asynchronously with
# one wgmma.wait_group per stage, (3) S1 of the next token issued before the current token's quantisation (tensor cores
# busy during the epilogue), (4) register budget kept below ptxas' wgmma-serialisation threshold (C7512): S2 for
# gate then up with G^T held as BF16 (as kronecker_a r5, which rounds G^T to BF16 for its ring), quantisation in a
# [16 x 1]-per-thread layout (amax by in-thread max + 3 shuffles, one scale per column). Description of k8s follows. k8 was warp-specialised with TMA rings and mbarrier waits; Gluon has no bounded mbarrier wait, so this
# kernel uses NO mbarrier, NO TMA and NO spin wait at all: one CTA of 8 warps (two warpgroups, M = 128 = C rows split
# 64 / 64 between them) streams tokens t = pid, pid + G, ...; operands go to SMEM with plain loads / stores, every
# wgmma is synchronous, and the only CTA-wide synchronisation is bar.sync (gl.barrier).
# Transposed orientation (as k8): per token, X (96 x 128, row-major view of the gate / up row) and
#   S1  W^T = Q1^T X^T      [128 c', 192 (gate r 0:64 | up r 0:64 ; gate r 64:96 | up r 64:96)]; A = Q1^T (SMEM)
#   S2  G^T = W^T P1        A = W^T (registers, from the S1 accumulators), B = P1 (SMEM), same for U^T
#   S3  B^T = H^T P2        A = H^T = silu(G^T) * U^T (FP32 SiLU g / (1 + ex2.approx(-g log2 e)), reciprocal by Newton)
#   S4  Y^T = Q2^T B^T      A = Q2^T (SMEM), B = B^T (SMEM, written by both warpgroups, bar.sync)
# Output (new): a 1 x 128 group of y is one row r of Y = one column of Y^T [128 c'', 96 r'']: amax = max over the 128
# rows (gl.max axis 0, the compiler's cross-warp reduction), s = max(amax, 1e-10) / 448, q = e4m3(y * 448 / max(..))
# (cvt.rn.satfinite), h8[t, 128 r + c''] through a [16 c'' x 1 r] per-thread blocked layout (16-byte stores), scale at
# hs[r * ld + t]. Declared factorisation = the one applied: U = [P1 (96), Q1 (128)], V = [P2, Q2], dense BF16 matmuls
# with FP32 accumulation (c = 224).
# Next token's X is prefetched into registers before S1 and written to SMEM after S1 (bar.sync in between).
# Safety: every global access has a host-checked extent: X loads gu[t, 0:2n] and h8 stores h8[t, 0:n] for t < M only
# (masked t < M as well), scale stores hs[r * ld + t] with r < 96, t < M (max index 95 ld + M - 1 < hs_ext, host-checked);
# factor loads are fixed-size (host-checked shapes). SMEM: compile-time Gluon allocations only (no computed indices).
import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import fence_async_shared, warpgroup_mma, warpgroup_mma_wait
from triton.experimental.gluon.language.nvidia.ampere import async_copy
from hidden_kernels import common as CM

VARIANTS = ["kron"]
R8, C8 = 96, 128
N8 = R8 * C8
NUM_SMS = CM.NUM_SMS


def _mma(n):
    return gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[8, 1], instr_shape=[16, n, 16])


M128 = gl.constexpr(_mma(128))
M64 = gl.constexpr(_mma(64))
M32 = gl.constexpr(_mma(32))
A64 = gl.constexpr(gl.DotOperandLayout(operand_index=0, parent=_mma(64), k_width=2))
A32 = gl.constexpr(gl.DotOperandLayout(operand_index=0, parent=_mma(32), k_width=2))
SW128 = gl.constexpr(gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=16, rank=2))
SW64 = gl.constexpr(gl.NVMMASharedLayout(swizzle_byte_width=64, element_bitwidth=16, rank=2))
# global -> register layouts: 8 consecutive bf16 (16 bytes) per thread along the contiguous dim
LD64 = gl.constexpr(gl.BlockedLayout(size_per_thread=[1, 8], threads_per_warp=[4, 8], warps_per_cta=[8, 1], order=[1, 0]))
LD32 = gl.constexpr(gl.BlockedLayout(size_per_thread=[1, 8], threads_per_warp=[8, 4], warps_per_cta=[8, 1], order=[1, 0]))
# output layout: 16 consecutive c'' (16 FP8 bytes) of one column r'' per thread
OUT = gl.constexpr(gl.BlockedLayout(size_per_thread=[16, 1], threads_per_warp=[8, 4], warps_per_cta=[1, 8], order=[0, 1]))


@gluon.jit
def _ex2(x):
    return gl.inline_asm_elementwise("ex2.approx.ftz.f32 $0, $1;", "=f,f", [x], dtype=gl.float32, is_pure=True, pack=1)


@gluon.jit
def _rcp_nr(d):
    # 1 / d for d >= 1, FP32-accurate (more accurate than rcp.approx): bit-trick seed (rel. error < 13 %), three Newton
    # steps on the FMA pipe, so the SFU (MUFU) only does ex2 (one SFU op per element instead of two)
    x = (0x7EF311C7 - d.to(gl.int32, bitcast=True)).to(gl.float32, bitcast=True)
    x = x * (2.0 - d * x)
    x = x * (2.0 - d * x)
    x = x * (2.0 - d * x)
    return x


@gluon.jit
def _silu_mul(g, u):
    # silu(g) * u in FP32: g / (1 + exp(-g)) = g / (1 + ex2.approx(-g log2 e)), the exponent clamped at 126 so that
    # 1 + e stays finite (for g < -87 the factor is below 2^-126 either way); the reciprocal by _rcp_nr
    return g * _rcp_nr(1.0 + _ex2(gl.minimum(g * -1.4426950408889634, 126.0))) * u


@gluon.jit
def _a(x, layout: gl.constexpr):
    return gl.convert_layout(x, layout, assert_trivial=True)


@gluon.jit
def _ld2(ptr, R: gl.constexpr, Cn: gl.constexpr, stride, L: gl.constexpr):
    # fixed-size [R, Cn] tile load (factor matrices; host-checked shapes)
    r = gl.arange(0, R, layout=gl.SliceLayout(1, L))
    c = gl.arange(0, Cn, layout=gl.SliceLayout(0, L))
    return gl.load(ptr + r[:, None] * stride + c[None, :])


@gluon.jit
def _ax(gu_ptr, t, M, N: gl.constexpr, xs0, xs1, xt0, xt1):
    # cp.async of token t's X (t < M; else zero-fill, no access) into the four SMEM tiles, one commit group:
    #   xs[kb] [128, 64]: rows 0:64 gate r 0:64, rows 64:128 up r 0:64, columns c = 64 kb + 0:64
    #   xt[kb] [64, 64]:  rows 0:32 gate r 64:96, rows 32:64 up r 64:96
    base = gu_ptr + t.to(gl.int64) * (2 * N)
    ok = t < M
    i = gl.arange(0, 128, layout=gl.SliceLayout(1, LD64))
    c = gl.arange(0, 64, layout=gl.SliceLayout(0, LD64))
    offs = ((i // 64) * N + (i % 64) * 128)[:, None] + c[None, :]
    m = (offs < 2 * N) & ok
    async_copy.async_load(xs0, base + offs, mask=m)
    async_copy.async_load(xs1, base + offs + 64, mask=m)
    j = gl.arange(0, 64, layout=gl.SliceLayout(1, LD32))
    c2 = gl.arange(0, 64, layout=gl.SliceLayout(0, LD32))
    offt = ((j // 32) * N + (64 + j % 32) * 128)[:, None] + c2[None, :]
    mt = (offt < 2 * N) & ok
    async_copy.async_load(xt0, base + offt, mask=mt)
    async_copy.async_load(xt1, base + offt + 64, mask=mt)
    async_copy.commit_group()


@gluon.jit
def _afac(dst, ptr, R: gl.constexpr, Cn: gl.constexpr, stride, L: gl.constexpr):
    # cp.async of a fixed-size [R, Cn] factor tile (host-checked shapes)
    r = gl.arange(0, R, layout=gl.SliceLayout(1, L))
    c = gl.arange(0, Cn, layout=gl.SliceLayout(0, L))
    async_copy.async_load(dst, ptr + r[:, None] * stride + c[None, :])


@gluon.jit
def _s1(q1s0, q1s1, xs0, xs1, xt0, xt1):
    # S1 issue (async): W^T = Q1^T X^T for gate and up
    s0 = warpgroup_mma(q1s0, xs0.permute([1, 0]), gl.zeros([128, 128], gl.float32, M128), use_acc=False, is_async=True)
    s0 = warpgroup_mma(q1s1, xs1.permute([1, 0]), s0, is_async=True)
    s1 = warpgroup_mma(q1s0, xt0.permute([1, 0]), gl.zeros([128, 64], gl.float32, M64), use_acc=False, is_async=True)
    s1 = warpgroup_mma(q1s1, xt1.permute([1, 0]), s1, is_async=True)
    return s0, s1


@gluon.jit
def _rmul(x0, x1, paa, pab, pba, pbb):
    # [128, 96] (as [128, 64] | [128, 32]) @ P (96 x 96: blocks aa = [0:64, 0:64], ab = [0:64, 64:96], ba, bb)
    oa = warpgroup_mma(_a(x0, A64), paa, gl.zeros([128, 64], gl.float32, M64), use_acc=False, is_async=True)
    oa = warpgroup_mma(_a(x1, A64), pba, oa, is_async=True)
    ob = warpgroup_mma(_a(x0, A32), pab, gl.zeros([128, 32], gl.float32, M32), use_acc=False, is_async=True)
    ob = warpgroup_mma(_a(x1, A32), pbb, ob, is_async=True)
    return oa, ob


@gluon.jit
def _quant_store(y, r0: gl.constexpr, NR: gl.constexpr, t, M, h8_ptr, hs_ptr, ld, N: gl.constexpr):
    # y: Y^T [128 c'', NR r''] FP32 (columns r0 .. r0 + NR - 1). Group r = one column: amax over the 128 rows. In the OUT
    # layout one column lives in 8 lanes of one warp (16 rows each): in-thread max + shuffles, no cross-warp reduction.
    yo = gl.convert_layout(y, OUT)
    am = gl.max(gl.abs(yo), axis=0)
    den = gl.maximum(am, 1e-10)
    inv = 448.0 / den
    q = (yo * inv[None, :]).to(gl.float8e4nv)          # cvt.rn.satfinite: |q| <= 448
    ok = t < M
    rs = r0 + gl.arange(0, NR, layout=gl.SliceLayout(0, OUT))
    gl.store(hs_ptr + rs * ld + t, den * (1.0 / 448.0), mask=(rs < 96) & ok)
    cc = gl.arange(0, 128, layout=gl.SliceLayout(1, OUT))
    offs = rs[None, :] * 128 + cc[:, None]
    gl.store(h8_ptr + t.to(gl.int64) * N + offs, q, mask=(offs < N) & ok)


@gluon.jit(do_not_specialize=["M", "ld"])
def _k8b(gu_ptr, h8_ptr, hs_ptr, q1t_ptr, q2t_ptr, p1_ptr, p2_ptr, M, ld, N: gl.constexpr, OVL: gl.constexpr):
    pid = gl.program_id(0)
    G = gl.num_programs(0)
    # ---- SMEM ----
    q1s0 = gl.allocate_shared_memory(gl.bfloat16, [128, 64], SW128)
    q1s1 = gl.allocate_shared_memory(gl.bfloat16, [128, 64], SW128)
    q2s0 = gl.allocate_shared_memory(gl.bfloat16, [128, 64], SW128)
    q2s1 = gl.allocate_shared_memory(gl.bfloat16, [128, 64], SW128)
    p1aa = gl.allocate_shared_memory(gl.bfloat16, [64, 64], SW128)
    p1ab = gl.allocate_shared_memory(gl.bfloat16, [64, 32], SW64)
    p1ba = gl.allocate_shared_memory(gl.bfloat16, [32, 64], SW128)
    p1bb = gl.allocate_shared_memory(gl.bfloat16, [32, 32], SW64)
    p2aa = gl.allocate_shared_memory(gl.bfloat16, [64, 64], SW128)
    p2ab = gl.allocate_shared_memory(gl.bfloat16, [64, 32], SW64)
    p2ba = gl.allocate_shared_memory(gl.bfloat16, [32, 64], SW128)
    p2bb = gl.allocate_shared_memory(gl.bfloat16, [32, 32], SW64)
    xs0 = gl.allocate_shared_memory(gl.bfloat16, [128, 64], SW128)
    xs1 = gl.allocate_shared_memory(gl.bfloat16, [128, 64], SW128)
    xt0 = gl.allocate_shared_memory(gl.bfloat16, [64, 64], SW128)
    xt1 = gl.allocate_shared_memory(gl.bfloat16, [64, 64], SW128)
    b2a = gl.allocate_shared_memory(gl.bfloat16, [128, 64], SW128)
    b2b = gl.allocate_shared_memory(gl.bfloat16, [128, 32], SW64)
    # ---- prologue: S1's operands first (Q1^T, X of the first token), then P1, P2, Q2^T, as two cp.async groups ----
    _afac(q1s0, q1t_ptr, 128, 64, 128, LD64)
    _afac(q1s1, q1t_ptr + 64, 128, 64, 128, LD64)
    _ax(gu_ptr, pid, M, N, xs0, xs1, xt0, xt1)                     # commits group 1 (Q1^T + X)
    _afac(p1aa, p1_ptr, 64, 64, 96, LD64)
    _afac(p1ab, p1_ptr + 64, 64, 32, 96, LD32)
    _afac(p1ba, p1_ptr + 64 * 96, 32, 64, 96, LD64)
    _afac(p1bb, p1_ptr + 64 * 96 + 64, 32, 32, 96, LD32)
    _afac(p2aa, p2_ptr, 64, 64, 96, LD64)
    _afac(p2ab, p2_ptr + 64, 64, 32, 96, LD32)
    _afac(p2ba, p2_ptr + 64 * 96, 32, 64, 96, LD64)
    _afac(p2bb, p2_ptr + 64 * 96 + 64, 32, 32, 96, LD32)
    _afac(q2s0, q2t_ptr, 128, 64, 128, LD64)
    _afac(q2s1, q2t_ptr + 64, 128, 64, 128, LD64)
    async_copy.commit_group()                                      # group 2 (P1, P2, Q2^T)
    async_copy.wait_group(1)
    fence_async_shared()
    gl.barrier()
    s0, s1 = _s1(q1s0, q1s1, xs0, xs1, xt0, xt1)
    s0, s1 = warpgroup_mma_wait(0, deps=[s0, s1])
    async_copy.wait_group(0)
    fence_async_shared()
    gl.barrier()                         # every warp's S1 reads of xs done; P1 / P2 / Q2^T visible
    _ax(gu_ptr, pid + G, M, N, xs0, xs1, xt0, xt1)                 # X of the second token (zero-fill past M)
    n_my = (M - pid + G - 1) // G
    for it in range(n_my):
        t = pid + it * G
        # s0, s1 = S1(t) (complete); xs is being filled with X(t + G)
        wg0, wu0 = gl.split(gl.permute(gl.reshape(s0, [128, 2, 64]), [0, 2, 1]))
        wg1, wu1 = gl.split(gl.permute(gl.reshape(s1, [128, 2, 32]), [0, 2, 1]))
        wg0 = wg0.to(gl.bfloat16)
        wg1 = wg1.to(gl.bfloat16)
        wu0 = wu0.to(gl.bfloat16)
        wu1 = wu1.to(gl.bfloat16)
        # S2 for gate (4 wgmmas, one wait), G^T to BF16, then for up
        ga, gb = _rmul(wg0, wg1, p1aa, p1ab, p1ba, p1bb)
        ga, gb = warpgroup_mma_wait(0, deps=[ga, gb])
        ga = ga.to(gl.bfloat16)
        gb = gb.to(gl.bfloat16)
        ua, ub = _rmul(wu0, wu1, p1aa, p1ab, p1ba, p1bb)
        ua, ub = warpgroup_mma_wait(0, deps=[ua, ub])
        # SiLU (FP32), S3
        ha = _silu_mul(ga.to(gl.float32), ua).to(gl.bfloat16)
        hb = _silu_mul(gb.to(gl.float32), ub).to(gl.bfloat16)
        ba, bb = _rmul(ha, hb, p2aa, p2ab, p2ba, p2bb)
        ba, bb = warpgroup_mma_wait(0, deps=[ba, bb])
        b2a.store(ba.to(gl.bfloat16))
        b2b.store(bb.to(gl.bfloat16))
        async_copy.wait_group(0)             # this thread's cp.async of X(t + G) landed
        fence_async_shared()                 # b2 (generic stores) and X(t + G) (cp.async) -> wgmma (async proxy)
        gl.barrier()
        # S4: Y^T = Q2^T B^T
        ya = warpgroup_mma(q2s0, b2a.slice(0, 64), gl.zeros([128, 64], gl.float32, M64), use_acc=False, is_async=True)
        ya = warpgroup_mma(q2s1, b2a.slice(64, 64), ya, is_async=True)
        yb = warpgroup_mma(q2s0, b2b.slice(0, 64), gl.zeros([128, 32], gl.float32, M32), use_acc=False, is_async=True)
        yb = warpgroup_mma(q2s1, b2b.slice(64, 64), yb, is_async=True)
        ya, yb = warpgroup_mma_wait(0, deps=[ya, yb])
        if it + 1 < n_my:
            if OVL:
                n0, n1 = _s1(q1s0, q1s1, xs0, xs1, xt0, xt1)          # S1(t + G) runs under the epilogue of t
                _quant_store(ya, 0, 64, t, M, h8_ptr, hs_ptr, ld, N)
                _quant_store(yb, 64, 32, t, M, h8_ptr, hs_ptr, ld, N)
                s0, s1 = warpgroup_mma_wait(0, deps=[n0, n1])
            else:
                _quant_store(ya, 0, 64, t, M, h8_ptr, hs_ptr, ld, N)
                _quant_store(yb, 64, 32, t, M, h8_ptr, hs_ptr, ld, N)
                n0, n1 = _s1(q1s0, q1s1, xs0, xs1, xt0, xt1)
                s0, s1 = warpgroup_mma_wait(0, deps=[n0, n1])
            gl.barrier()                     # every warp's S1 reads of xs and S4 reads of b2 are done
            _ax(gu_ptr, t + 2 * G, M, N, xs0, xs1, xt0, xt1)
        else:
            _quant_store(ya, 0, 64, t, M, h8_ptr, hs_ptr, ld, N)
            _quant_store(yb, 64, 32, t, M, h8_ptr, hs_ptr, ld, N)


def setup(key, variant):
    if key != "8B":
        raise ValueError("bfp8_kronecker_a k8b is the 8B kernel")
    P1, Q1 = CM.haar(R8, 1), CM.haar(C8, 2)
    P2, Q2 = CM.haar(R8, 3), CM.haar(C8, 4)
    bf = torch.bfloat16
    st = dict(U=("kron", [P1, Q1]), V=("kron", [P2, Q2]), per_token=True, key=key)
    st["q1t"] = Q1.T.contiguous().to(bf)
    st["q2t"] = Q2.T.contiguous().to(bf)
    st["p1"] = P1.contiguous().to(bf)
    st["p2"] = P2.contiguous().to(bf)
    st["nprog"] = NUM_SMS
    st["ovl"] = 1
    return st


def run(st, gu, h8, hs, hs_ext):
    # the dispatcher (bfp8_kronecker_a._check) checked gu, h8, hs (dtypes, shapes, contiguity, alignment, hs extent)
    M = gu.shape[0]
    ld = hs.stride(1)
    if gu.shape[1] != 2 * N8 or tuple(h8.shape) != (M, N8):
        raise ValueError("k8b: shape mismatch")
    if 95 * ld + M > hs_ext or 95 * ld + M >= 2 ** 31:
        raise ValueError("k8b: scale layout out of range")
    for nm, shp in (("q1t", (128, 128)), ("q2t", (128, 128)), ("p1", (96, 96)), ("p2", (96, 96))):
        f = st[nm]
        if tuple(f.shape) != shp or not f.is_contiguous() or f.dtype != torch.bfloat16 or f.data_ptr() % 16:
            raise ValueError(f"k8b: factor {nm} must be a contiguous 16-byte aligned bf16 {shp}")
    grid = (min(M, st["nprog"]),)
    _k8b[grid](gu, h8, hs, st["q1t"], st["q2t"], st["p1"], st["p2"], M, ld, N=N8, OVL=st["ovl"], num_warps=8)

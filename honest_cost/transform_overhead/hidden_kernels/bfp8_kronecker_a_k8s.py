# bfp8_kronecker_a, 8B (R x C = 96 x 128): "k8s", a synchronous Gluon port of kronecker_a_k8 to block-scaled FP8 output
# (README.md). k8 was warp-specialised with TMA rings and mbarrier waits; Gluon has no bounded mbarrier wait, so this
# kernel uses NO mbarrier, NO TMA and NO spin wait at all: one CTA of 8 warps (two warpgroups, M = 128 = C rows split
# 64 / 64 between them) streams tokens t = pid, pid + G, ...; operands go to SMEM with plain loads / stores, every
# wgmma is synchronous, and the only CTA-wide synchronisation is bar.sync (gl.barrier).
# Transposed orientation (as k8): per token, X (96 x 128, row-major view of the gate / up row) and
#   S1  W^T = Q1^T X^T      [128 c', 192 (gate r 0:64 | up r 0:64 ; gate r 64:96 | up r 64:96)]; A = Q1^T (SMEM)
#   S2  G^T = W^T P1        A = W^T (registers, from the S1 accumulators), B = P1 (SMEM), same for U^T
#   S3  B^T = H^T P2        A = H^T = silu(G^T) * U^T (FP32 SiLU g * rcp.approx(1 + ex2.approx(-g log2 e)), as v2)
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
from triton.experimental.gluon.language.nvidia.hopper import fence_async_shared, warpgroup_mma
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
def _rcp(x):
    return gl.inline_asm_elementwise("rcp.approx.ftz.f32 $0, $1;", "=f,f", [x], dtype=gl.float32, is_pure=True, pack=1)


@gluon.jit
def _silu_mul(g, u):
    # silu(g) * u in FP32 as baseline v2: g / (1 + exp(-g)) = g * rcp.approx(1 + ex2.approx(-g log2 e))
    return g * _rcp(1.0 + _ex2(g * -1.4426950408889634)) * u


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
def _ldx(gu_ptr, t, M, N: gl.constexpr):
    # X of token t (t < M, else zeros without any access) as the four SMEM tiles' contents:
    #   xs[kb] [128, 64]: rows 0:64 gate r 0:64, rows 64:128 up r 0:64, columns c = 64 kb + 0:64
    #   xt[kb] [64, 64]:  rows 0:32 gate r 64:96, rows 32:64 up r 64:96
    base = gu_ptr + t.to(gl.int64) * (2 * N)
    ok = t < M
    i = gl.arange(0, 128, layout=gl.SliceLayout(1, LD64))
    c = gl.arange(0, 64, layout=gl.SliceLayout(0, LD64))
    offs = ((i // 64) * N + (i % 64) * 128)[:, None] + c[None, :]
    m = (offs < 2 * N) & ok
    xs0 = gl.load(base + offs, mask=m, other=0.0)
    xs1 = gl.load(base + offs + 64, mask=m, other=0.0)
    j = gl.arange(0, 64, layout=gl.SliceLayout(1, LD32))
    c2 = gl.arange(0, 64, layout=gl.SliceLayout(0, LD32))
    offt = ((j // 32) * N + (64 + j % 32) * 128)[:, None] + c2[None, :]
    mt = (offt < 2 * N) & ok
    xt0 = gl.load(base + offt, mask=mt, other=0.0)
    xt1 = gl.load(base + offt + 64, mask=mt, other=0.0)
    return xs0, xs1, xt0, xt1


@gluon.jit
def _rmul(x0, x1, paa, pab, pba, pbb):
    # [128, 96] (as [128, 64] | [128, 32]) @ P (96 x 96: blocks aa = [0:64, 0:64], ab = [0:64, 64:96], ba, bb)
    oa = warpgroup_mma(_a(x0, A64), paa, gl.zeros([128, 64], gl.float32, M64), use_acc=False)
    oa = warpgroup_mma(_a(x1, A64), pba, oa)
    ob = warpgroup_mma(_a(x0, A32), pab, gl.zeros([128, 32], gl.float32, M32), use_acc=False)
    ob = warpgroup_mma(_a(x1, A32), pbb, ob)
    return oa, ob


@gluon.jit
def _quant_store(y, r0: gl.constexpr, NR: gl.constexpr, t, M, h8_ptr, hs_ptr, ld, N: gl.constexpr):
    # y: Y^T [128 c'', NR r''] FP32 (columns r0 .. r0 + NR - 1). Group r = one column: amax over the 128 rows.
    am = gl.max(gl.abs(y), axis=0)
    den = gl.maximum(am, 1e-10)
    inv = 448.0 / den
    q = (y * inv[None, :]).to(gl.float8e4nv)          # cvt.rn.satfinite: |q| <= 448
    ok = t < M
    rs = r0 + gl.arange(0, NR, layout=gl.SliceLayout(0, y.type.layout))
    gl.store(hs_ptr + rs * ld + t, den * (1.0 / 448.0), mask=(rs < 96) & ok)
    qo = gl.convert_layout(q, OUT)
    cc = gl.arange(0, 128, layout=gl.SliceLayout(1, OUT))
    rr = r0 + gl.arange(0, NR, layout=gl.SliceLayout(0, OUT))
    offs = rr[None, :] * 128 + cc[:, None]
    gl.store(h8_ptr + t.to(gl.int64) * N + offs, qo, mask=(offs < N) & ok)


@gluon.jit(do_not_specialize=["M", "ld"])
def _k8s(gu_ptr, h8_ptr, hs_ptr, q1t_ptr, q2t_ptr, p1_ptr, p2_ptr, M, ld, N: gl.constexpr):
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
    # ---- factors (fixed shapes) ----
    q1s0.store(_ld2(q1t_ptr, 128, 64, 128, LD64))
    q1s1.store(_ld2(q1t_ptr + 64, 128, 64, 128, LD64))
    q2s0.store(_ld2(q2t_ptr, 128, 64, 128, LD64))
    q2s1.store(_ld2(q2t_ptr + 64, 128, 64, 128, LD64))
    p1aa.store(_ld2(p1_ptr, 64, 64, 96, LD64))
    p1ab.store(_ld2(p1_ptr + 64, 64, 32, 96, LD32))
    p1ba.store(_ld2(p1_ptr + 64 * 96, 32, 64, 96, LD64))
    p1bb.store(_ld2(p1_ptr + 64 * 96 + 64, 32, 32, 96, LD32))
    p2aa.store(_ld2(p2_ptr, 64, 64, 96, LD64))
    p2ab.store(_ld2(p2_ptr + 64, 64, 32, 96, LD32))
    p2ba.store(_ld2(p2_ptr + 64 * 96, 32, 64, 96, LD64))
    p2bb.store(_ld2(p2_ptr + 64 * 96 + 64, 32, 32, 96, LD32))
    # ---- first token's X ----
    a0, a1, a2, a3 = _ldx(gu_ptr, pid, M, N)
    xs0.store(a0)
    xs1.store(a1)
    xt0.store(a2)
    xt1.store(a3)
    fence_async_shared()
    gl.barrier()
    n_my = (M - pid + G - 1) // G
    for it in range(n_my):
        t = pid + it * G
        # prefetch the next token's X into registers (zeros, no access, past the last token)
        a0, a1, a2, a3 = _ldx(gu_ptr, t + G, M, N)
        # S1: W^T = Q1^T X^T for gate and up: [128, 128] (r 0:64 of gate | up) and [128, 64] (r 64:96 of gate | up)
        s0 = warpgroup_mma(q1s0, xs0.permute([1, 0]), gl.zeros([128, 128], gl.float32, M128), use_acc=False)
        s0 = warpgroup_mma(q1s1, xs1.permute([1, 0]), s0)
        s1 = warpgroup_mma(q1s0, xt0.permute([1, 0]), gl.zeros([128, 64], gl.float32, M64), use_acc=False)
        s1 = warpgroup_mma(q1s1, xt1.permute([1, 0]), s1)
        gl.barrier()                         # both warpgroups finished reading xs / xt (and b2 of the last token)
        xs0.store(a0)
        xs1.store(a1)
        xt0.store(a2)
        xt1.store(a3)
        wg0, wu0 = gl.split(gl.permute(gl.reshape(s0, [128, 2, 64]), [0, 2, 1]))
        wg1, wu1 = gl.split(gl.permute(gl.reshape(s1, [128, 2, 32]), [0, 2, 1]))
        wg0 = wg0.to(gl.bfloat16)
        wg1 = wg1.to(gl.bfloat16)
        wu0 = wu0.to(gl.bfloat16)
        wu1 = wu1.to(gl.bfloat16)
        # S2
        ga, gb = _rmul(wg0, wg1, p1aa, p1ab, p1ba, p1bb)
        ua, ub = _rmul(wu0, wu1, p1aa, p1ab, p1ba, p1bb)
        # SiLU, S3
        ha = _silu_mul(ga, ua).to(gl.bfloat16)
        hb = _silu_mul(gb, ub).to(gl.bfloat16)
        ba, bb = _rmul(ha, hb, p2aa, p2ab, p2ba, p2bb)
        b2a.store(ba.to(gl.bfloat16))
        b2b.store(bb.to(gl.bfloat16))
        fence_async_shared()                 # b2 and the next token's X (generic stores) -> wgmma (async proxy)
        gl.barrier()
        # S4: Y^T = Q2^T B^T
        ya = warpgroup_mma(q2s0, b2a.slice(0, 64), gl.zeros([128, 64], gl.float32, M64), use_acc=False)
        ya = warpgroup_mma(q2s1, b2a.slice(64, 64), ya)
        yb = warpgroup_mma(q2s0, b2b.slice(0, 64), gl.zeros([128, 32], gl.float32, M32), use_acc=False)
        yb = warpgroup_mma(q2s1, b2b.slice(64, 64), yb)
        _quant_store(ya, 0, 64, t, M, h8_ptr, hs_ptr, ld, N)
        _quant_store(yb, 64, 32, t, M, h8_ptr, hs_ptr, ld, N)


def setup(key, variant):
    if key != "8B":
        raise ValueError("bfp8_kronecker_a k8s is the 8B kernel")
    P1, Q1 = CM.haar(R8, 1), CM.haar(C8, 2)
    P2, Q2 = CM.haar(R8, 3), CM.haar(C8, 4)
    bf = torch.bfloat16
    st = dict(U=("kron", [P1, Q1]), V=("kron", [P2, Q2]), per_token=True, key=key)
    st["q1t"] = Q1.T.contiguous().to(bf)
    st["q2t"] = Q2.T.contiguous().to(bf)
    st["p1"] = P1.contiguous().to(bf)
    st["p2"] = P2.contiguous().to(bf)
    st["nprog"] = NUM_SMS
    return st


def run(st, gu, h8, hs, hs_ext):
    # the dispatcher (bfp8_kronecker_a._check) checked gu, h8, hs (dtypes, shapes, contiguity, alignment, hs extent)
    M = gu.shape[0]
    ld = hs.stride(1)
    if gu.shape[1] != 2 * N8 or tuple(h8.shape) != (M, N8):
        raise ValueError("k8s: shape mismatch")
    if 95 * ld + M > hs_ext or 95 * ld + M >= 2 ** 31:
        raise ValueError("k8s: scale layout out of range")
    for nm, shp in (("q1t", (128, 128)), ("q2t", (128, 128)), ("p1", (96, 96)), ("p2", (96, 96))):
        f = st[nm]
        if tuple(f.shape) != shp or not f.is_contiguous() or f.dtype != torch.bfloat16 or f.data_ptr() % 16:
            raise ValueError(f"k8s: factor {nm} must be a contiguous 16-byte aligned bf16 {shp}")
    grid = (min(M, st["nprog"]),)
    _k8s[grid](gu, h8, hs, st["q1t"], st["q2t"], st["p1"], st["p2"], M, ld, N=N8, num_warps=8)

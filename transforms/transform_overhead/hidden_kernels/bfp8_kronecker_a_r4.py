# bfp8_kronecker_a, 32B (R x C = 160 x 160): "r4" (port of kronecker_a_r4.py to block-scaled FP8 output, README.md),
# the per-tensor run's kernel for M = 16..128. One persistent cooperative CUDA kernel, groups of 4 SMs with roles g, u,
# y0, y1 (y0 / y1 take the group's even / odd tokens):
#   role g (and role u): G = P1^T Xg Q1 (U = P1^T Xu Q1) for the group's tokens; G / U go to an L2-resident ring in
#                        global memory (BF16, in the wgmma A-fragment layout of the consumer), with release/acquire
#                        counters per (group, M tile).
#   role y:             H = silu(G) * U, Y = P2^T H Q2, then the 1 x 128 block quantisation (NEW in this port, the same
#                        code as bfp8_kronecker_a_r5's y role: per-row lo / hi group partial amax from the FP32
#                        accumulators, quad shuffles, row-neighbour shuffles, s = max(amax, 1e-10) / 448, q = e4m3(y * 448 /
#                        max(amax, 1e-10)) (cvt.rn.satfinite), token-major scales hs[g * ld + t]); all 80 accumulators
#                        are FP32 here (no BF16 hold as in r5).
# Per role and token, two chained GEMMs on 160 x 160 with M tiles of 64 rows (3 tiles, the last one half padding):
#   g/u  S1  W = X Q1        A = X tile (SMEM, TMA, K-major), B = Q1^T (SMEM, resident), N = 160
#        S2  G = P1^T W      A = P1^T tile (registers, resident), B = W (SMEM, MN-major, N = 128 + 32)
#   y    S3  Z = H Q2'       A = H (registers: G, U fragments loaded from the ring, SiLU), B = Q2'^T (SMEM)
#        S4  Y' = P2^T Z     A = P2^T tile (SMEM, K-major), B = Z (SMEM, MN-major)
# Q2' = Q2 with its columns permuted (fixed permutation, set up once) so that each thread's accumulator columns of Y'
# are 8 consecutive output bytes. Declared factorisation: U = [P1 (160), Q1 (160)], V = [P2, Q2], each a dense BF16
# matmul with FP32 accumulation (c = 320). SiLU: FP32 g / (1 + exp(-g)) with ex2.approx + rcp.approx as baseline v2 (the
# only SiLU in this file). Removed from the per-tensor file: the old packed-BF16 SiLU path, the debug build, profiling stamps, env
# knobs (NSLOT = 4, 33 groups, cooperative launch always).
# Safety: shared-memory addresses are compile-time layouts; every new or changed global access is predicated by
# host-passed bounds (h8 store: t < M, r < 160; scale store: g < 200, t < M, idx < hs_ext); the host checks shapes,
# dtypes, strides, storage extents, 16-byte alignment and co-residency before launching; every wait is bounded
# (%globaltimer) and sets an error flag on timeout instead of trapping.
import os, torch
from torch.utils.cpp_extension import load_inline
from hidden_kernels import common as CM

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.join(HERE, "build", "bfp8_kronecker_a", "r4")
VARIANTS = ["kron"]
D = 160
NGRP = 33          # groups of 4 CTAs (132 SMs)
NROLE = 4
NCNT = 15          # counters per group: rdy g[3], rdy u[3], free y0[3], free y1[3], done[3]
NSLOT = 4          # ring slots (tokens) per group


def _wg(n, rs, ta, tb, name):
    na = n // 2
    regs = ", ".join(f"%{i}" for i in range(na))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(na))
    if rs:
        return f"""
__device__ __forceinline__ void {name}(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t db, int sc) {{
  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{na + 5}, 0;\\n"
    "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, {{%{na}, %{na + 1}, %{na + 2}, %{na + 3}}}, %{na + 4}, p, 1, 1, {tb};\\n}}\\n"
    : {outs} : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(db), "r"(sc));
}}"""
    return f"""
__device__ __forceinline__ void {name}(float* d, uint64_t da, uint64_t db, int sc) {{
  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{na + 2}, 0;\\n"
    "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{na}, %{na + 1}, p, 1, 1, {ta}, {tb};\\n}}\\n"
    : {outs} : "l"(da), "l"(db), "r"(sc));
}}"""


WRAPPERS = "\n".join([
    _wg(160, False, 0, 0, "mma_ss_n160"),      # S1: A, B K-major
    _wg(160, True, 0, 0, "mma_rs_n160"),       # S3: A regs, B K-major
    _wg(128, True, 0, 1, "mma_rs_n128_t"),     # S2: A regs, B MN-major
    _wg(32, True, 0, 1, "mma_rs_n32_t"),
    _wg(128, False, 0, 1, "mma_ss_n128_t"),    # S4: A K-major (SMEM), B MN-major
    _wg(32, False, 0, 1, "mma_ss_n32_t"),
])

SRC = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cudaTypedefs.h>
#include <torch/types.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <stdint.h>


namespace ka3 {
constexpr int D = 160, NTOK = D * D, NSLOT = __NSLOT__, NGRP_MAX = __NGRP__;
constexpr int NGS = NTOK / 128;                   // 1 x 128 scale groups per token (200)
// shared memory layout (bytes from a 1024-aligned base); role g/u and role y share the offsets
constexpr int OFF_Q = 0;                         // Q^T: QA [160][64] SW128 | QB [160][64] SW128 | QC [160][32] SW64
constexpr int OFF_X = 51200, XSLOT = 20480;      // g/u: X slot per WG: XA [64][64] SW128 | XB | XC [64][32] SW64
constexpr int OFF_P = 51200;                     // y: P2^T (192 rows): PA [192][64] SW128 | PB | PC [192][32] SW64
constexpr int OFF_W = 112640, WBUF = 51200;      // W / Z [2]: blocks n 0:64, 64:128 ([160 k][64] SW128) | n 128:160 (SW64)
constexpr int OFF_BAR = 215040;                  // xfull[3] | qbar | wready[2] | wfree[2]
constexpr int SMEM_ALLOC = OFF_BAR + 64 + 1024;
constexpr unsigned long long TIMEOUT_NS = 200000000ull;   // 0.2 s per wait, then error flag
}  // namespace ka3
using namespace ka3;

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ bool mbar_try(uint32_t bar, uint32_t par) {
  uint32_t ok;
  asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(bar), "r"(par) : "memory");
  return ok != 0;
}
__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t;
}
// bounded waits: on timeout (or once any wait of this launch timed out) set / see the error flag and continue
__device__ __noinline__ void mbar_wait_slow(uint32_t bar, uint32_t par, int* err) {
  const unsigned long long t0 = gtimer();
  while (!mbar_try(bar, par)) {
    if (*(volatile int*)err) return;
    if (gtimer() - t0 > TIMEOUT_NS) { atomicOr(err, 2); return; }
  }
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t par, int* err) {
  if (!mbar_try(bar, par)) mbar_wait_slow(bar, par, err);
}
__device__ __forceinline__ unsigned ld_acquire(const unsigned* p) {
  unsigned v; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __noinline__ void poll_ge(const unsigned* p, unsigned target, int* err) {
  if (ld_acquire(p) >= target) return;
  const unsigned long long t0 = gtimer();
  while (ld_acquire(p) < target) {
    if (*(volatile int*)err) return;
    if (gtimer() - t0 > TIMEOUT_NS) { atomicOr(err, 4); return; }
  }
}
__device__ __forceinline__ void red_release_add(unsigned* p, unsigned v) {
  asm volatile("fence.acq_rel.gpu;\nred.release.gpu.global.add.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void named_bar(int id, int count) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(count) : "memory"); }
__device__ __forceinline__ void tma_load_2d(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
               :: "r"(dst), "l"((uint64_t)tm), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
template <int N> __device__ __forceinline__ void fence_regs(float* d) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
}
// shared-memory matrix descriptor; swz: 1 = 128B, 2 = 64B
__device__ __forceinline__ uint64_t mdesc(uint32_t saddr, uint32_t lbo, uint32_t sbo, uint32_t swz) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16) |
         ((uint64_t)((sbo >> 4) & 0x3FFF) << 32) | ((uint64_t)swz << 62);
}
__device__ __forceinline__ uint32_t swz128(uint32_t o) { return o ^ (((o >> 7) & 7) << 4); }
__device__ __forceinline__ uint32_t swz64(uint32_t o) { return o ^ (((o >> 7) & 3) << 4); }
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
  uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ uint32_t pack_e4m3x4(float a, float b, float c, float d) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(b), "f"(a));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(d), "f"(c));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ float ex2_approx(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float rcp_approx(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
// silu(g) = g / (1 + exp(-g)) in FP32 as in baseline v2: g * rcp.approx(1 + ex2.approx(-g log2 e)) (large negative g
// gives -0, not NaN)
__device__ __forceinline__ float silu_f(float g) { return g * rcp_approx(1.f + ex2_approx(g * -1.4426950408889634f)); }
// silu(g) * u on a bf16x2 pair each: FP32 arithmetic, silu_f (ex2.approx + rcp.approx), product rounded to BF16
__device__ __forceinline__ uint32_t silu_mul2(uint32_t g2, uint32_t u2) {
  const float g0 = __uint_as_float(g2 << 16), g1 = __uint_as_float(g2 & 0xFFFF0000u);
  const float u0 = __uint_as_float(u2 << 16), u1 = __uint_as_float(u2 & 0xFFFF0000u);
  return pack_bf16(silu_f(g0) * u0, silu_f(g1) * u1);
}

__WRAPPERS__

// K-major operand tile split in K as 64 | 64 | 32 (SW128, SW128, SW64 sub-tiles of `rows` rows); k-step kk descriptor
__device__ __forceinline__ uint64_t kdesc(uint32_t base, int rows, int kk) {
  if (kk < 4) return mdesc(base + kk * 32, 16, 1024, 1);
  if (kk < 8) return mdesc(base + rows * 128 + (kk - 4) * 32, 16, 1024, 1);
  return mdesc(base + rows * 256 + (kk - 8) * 32, 16, 512, 2);
}

// accumulator rows (row0, row0 + 8) of this warp's 16-row slab, columns 8 j + 2 q + {0,1}: store as BF16 into an
// MN-major W / Z buffer (K = row, N = column) with stmatrix (four 8 x 8 blocks per instruction: (rows 0-7 | 8-15) x
// (columns 8 j | 8 j + 8)); lane L gives the address of row L % 8 of block L / 8. Slabs at rows >= 160 are skipped.
__device__ __forceinline__ void store_mn(uint32_t wb, const float* acc, int slab0, int l, int* err) {
  if (slab0 >= D) return;                         // warp-uniform: padding rows
  const int mb = l >> 3, r = slab0 + 8 * (mb & 1) + (l & 7);
#pragma unroll
  for (int jp = 0; jp < 10; ++jp) {
    const int c = 8 * (2 * jp + (mb >> 1));
    uint32_t a;
    if (jp < 8) a = wb + swz128((uint32_t)((c >> 6) * 20480 + r * 128 + (c & 63) * 2));
    else a = wb + 40960 + swz64((uint32_t)(r * 64 + (c - 128) * 2));
    const float* x = acc + 8 * jp;
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};"
                 :: "r"(a), "r"(pack_bf16(x[0], x[1])), "r"(pack_bf16(x[2], x[3])), "r"(pack_bf16(x[4], x[5])),
                    "r"(pack_bf16(x[6], x[7])) : "memory");
  }
}

// ---------------- 1 x 128 block quantisation of a y tile (NEW in the block-FP8 port) ----------------
// Thread (warp w, lane 4 rr + q) holds rows r = row0 + 8 h (row0 = 64 tile + 16 w + rr, h = 0, 1) and output columns
// 32 J + 8 q + (0..7), J = 0..4 (after the column permutation of Q2'), as accumulator values
// a[16 J' + {0, 1, 4, 5, 8, 9, 12, 13} + 2 h] of the part holding J (J' = J - first J of the part).
// Row r covers flat indices 160 r .. 160 r + 159, i.e. the groups lo = 5 (r >> 2) + rb (columns 0 .. 127 - 32 rb, i.e.
// the J with J + rb < 4) and hi = lo + 1 (the other J), rb = r & 3 = rr & 3 (the same for both h). A group is the hi
// part of row r - 1 plus the lo part of row r (rb > 0), or the lo part of row r alone (rb = 0), or the hi part of a row
// with rb = 3 alone; rows 4 j .. 4 j + 3 (5 groups) live in one half-warp (lanes 16 (rr >> 2) .. + 15).
__device__ __forceinline__ float amax8(const float* a, int h) {
  return fmaxf(fmaxf(fmaxf(fabsf(a[2 * h]), fabsf(a[2 * h + 1])), fmaxf(fabsf(a[4 + 2 * h]), fabsf(a[5 + 2 * h]))),
               fmaxf(fmaxf(fabsf(a[8 + 2 * h]), fabsf(a[9 + 2 * h])), fmaxf(fabsf(a[12 + 2 * h]), fabsf(a[13 + 2 * h]))));
}
// this thread's partial amax of the J-blocks J0 .. J0 + NJ - 1 (FP32 accumulators acc) into plo[h] / phi[h]
template <int NJ>
__device__ __forceinline__ void part_amax(const float* acc, int J0, int rb, float* plo, float* phi) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
#pragma unroll
    for (int J = 0; J < NJ; ++J) {
      const float m = amax8(acc + 16 * J, h);
      if (J0 + J + rb < 4) plo[h] = fmaxf(plo[h], m); else phi[h] = fmaxf(phi[h], m);
    }
  }
}
// group amax of this row's lo and hi groups (quad reduction + row neighbours), scale s = max(amax, 1e-10) / 448 and its
// reciprocal multiplier 448 / max(amax, 1e-10). All 32 lanes of the warp must call it (full-mask shuffles).
__device__ __forceinline__ void grp_scale(float plo, float phi, int rb, float& slo, float& shi, float& ilo, float& ihi) {
  plo = fmaxf(plo, __shfl_xor_sync(0xffffffffu, plo, 1));
  plo = fmaxf(plo, __shfl_xor_sync(0xffffffffu, plo, 2));
  phi = fmaxf(phi, __shfl_xor_sync(0xffffffffu, phi, 1));
  phi = fmaxf(phi, __shfl_xor_sync(0xffffffffu, phi, 2));
  const float prev_hi = __shfl_up_sync(0xffffffffu, phi, 4);     // row r - 1 (lane - 4, same q): used only if rb > 0
  const float alo = rb > 0 ? fmaxf(plo, prev_hi) : plo;
  const float next_lo = __shfl_down_sync(0xffffffffu, alo, 4);   // row r + 1's lo group = this row's hi group (rb < 3)
  const float ahi = rb < 3 ? next_lo : phi;
  const float mlo = fmaxf(alo, 1e-10f), mhi = fmaxf(ahi, 1e-10f);
  slo = __fdiv_rn(mlo, 448.f);
  shi = __fdiv_rn(mhi, 448.f);
  ilo = __fdiv_rn(448.f, mlo);
  ihi = __fdiv_rn(448.f, mhi);
}
__device__ __forceinline__ void st_v2(uint8_t* p, uint32_t a, uint32_t b) {
  asm volatile("st.global.v2.b32 [%0], {%1, %2};" :: "l"(p), "r"(a), "r"(b) : "memory");
}
// 8 output bytes (columns 32 J + 8 q + 0..7 of row h) from FP32 accumulators a (= acc + 16 J')
__device__ __forceinline__ void st_q8(uint8_t* dst, const float* a, int h, float inv) {
  st_v2(dst, pack_e4m3x4(a[2 * h] * inv, a[2 * h + 1] * inv, a[4 + 2 * h] * inv, a[5 + 2 * h] * inv),
             pack_e4m3x4(a[8 + 2 * h] * inv, a[9 + 2 * h] * inv, a[12 + 2 * h] * inv, a[13 + 2 * h] * inv));
}
// token-major scale store of row r's groups: lo (every rb) and, for rb = 3, hi; idx = g * ld + t, predicated by the
// host-passed bounds g < NGS, idx < hs_ext ((NGS - 1) * ld + M, checked against hs's storage on the host)
__device__ __forceinline__ void st_scales(float* hs, int ld, long long hs_ext, int t, int r, int rb, float slo, float shi) {
  const int g0 = 5 * (r >> 2) + rb;
  const long long i0 = (long long)g0 * ld + t;
  if (g0 < NGS && i0 < hs_ext) hs[i0] = slo;
  if (rb == 3) {
    const long long i1 = i0 + ld;
    if (g0 + 1 < NGS && i1 < hs_ext) hs[i1] = shi;
  }
}
__global__ void __launch_bounds__(384, 1)
ka32(const __grid_constant__ CUtensorMap tmXa, const __grid_constant__ CUtensorMap tmXc,
     const __grid_constant__ CUtensorMap tmXa32, const __grid_constant__ CUtensorMap tmXc32,
     const __grid_constant__ CUtensorMap tmQ1a, const __grid_constant__ CUtensorMap tmQ1c,
     const __grid_constant__ CUtensorMap tmQ2a, const __grid_constant__ CUtensorMap tmQ2c,
     const __grid_constant__ CUtensorMap tmPa, const __grid_constant__ CUtensorMap tmPc,
     const uint4* __restrict__ p1frag, uint4* ring, unsigned* cnt, int* err, uint8_t* __restrict__ h8,
     float* __restrict__ hs, int ld, long long hs_ext, int M) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t sraw = smem_u32(smem_raw);
  const uint32_t sb = (sraw + 1023) & ~1023u;
  const int role = blockIdx.x % 4, grp = blockIdx.x / 4, G = gridDim.x / 4;
  const int n_my = grp < M ? (M - grp + G - 1) / G : 0;
  if (n_my == 0) return;
  const int yid = role - 2;                        // role y0 / y1: group tokens k = yid, yid + 2, ...
  if (role >= 2 && n_my <= yid) return;
  const int tid = threadIdx.x, wg = tid >> 7, wt = tid & 127, w = wt >> 5, l = wt & 31, q = l & 3, rr = l >> 2;
  const uint32_t bar_x = sb + OFF_BAR, bar_q = bar_x + 24, bar_wr = bar_x + 32, bar_wf = bar_x + 48;
  const bool live = !(wg == 2 && w >= 2);          // rows 160..191 of the last M tile are padding
  const int row0 = 64 * wg + 16 * w + rr;          // this thread's accumulator / A-fragment rows: row0, row0 + 8
  if (tid == 0) {
    for (int i = 0; i < 3; ++i) mbar_init(bar_x + 8 * i, 1);
    mbar_init(bar_q, 1);
    for (int i = 0; i < 2; ++i) { mbar_init(bar_wr + 8 * i, 384); mbar_init(bar_wf + 8 * i, 384); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (tid == 0) {
    if (role < 2) {
      mbar_expect_tx(bar_q, 51200);
      tma_load_2d(sb + OFF_Q, &tmQ1a, bar_q, 0, 0);
      tma_load_2d(sb + OFF_Q + 20480, &tmQ1a, bar_q, 64, 0);
      tma_load_2d(sb + OFF_Q + 40960, &tmQ1c, bar_q, 128, 0);
    } else {
      mbar_expect_tx(bar_q, 51200 + 61440);
      tma_load_2d(sb + OFF_Q, &tmQ2a, bar_q, 0, 0);
      tma_load_2d(sb + OFF_Q + 20480, &tmQ2a, bar_q, 64, 0);
      tma_load_2d(sb + OFF_Q + 40960, &tmQ2c, bar_q, 128, 0);
      tma_load_2d(sb + OFF_P, &tmPa, bar_q, 0, 0);
      tma_load_2d(sb + OFF_P + 24576, &tmPa, bar_q, 64, 0);
      tma_load_2d(sb + OFF_P + 49152, &tmPc, bar_q, 128, 0);
    }
  }
  if (role < 2) {
    // ======================= role g / u: G = P1^T X Q1 =======================
    const int roff = role * D;                     // gate rows 0:160, up rows 160:320 of a token's [320][160] view
    const uint32_t xs = sb + OFF_X + wg * XSLOT, bx = bar_x + 8 * wg;
    auto issue_x = [&](int t) {                    // X tile wg of token t -> slot wg
      const int row = t * 2 * D + roff + 64 * wg;
      if (wg < 2) {
        mbar_expect_tx(bx, 20480);
        tma_load_2d(xs, &tmXa, bx, 0, row);
        tma_load_2d(xs + 8192, &tmXa, bx, 64, row);
        tma_load_2d(xs + 16384, &tmXc, bx, 128, row);
      } else {                                     // rows 128:160 only (32-row boxes); rows 32:64 of the slot unused
        mbar_expect_tx(bx, 10240);
        tma_load_2d(xs, &tmXa32, bx, 0, row);
        tma_load_2d(xs + 8192, &tmXa32, bx, 64, row);
        tma_load_2d(xs + 16384, &tmXc32, bx, 128, row);
      }
    };
    if (wt == 0) issue_x(grp);
    // P1^T fragments of M tile wg (A operand of S2), 10 k-steps x 4 registers
    uint32_t pa[10][4];
#pragma unroll
    for (int kk = 0; kk < 10; ++kk) {
      const uint4 v = p1frag[((wg * 10 + kk) * 4 + w) * 32 + l];
      pa[kk][0] = v.x; pa[kk][1] = v.y; pa[kk][2] = v.z; pa[kk][3] = v.w;
    }
    mbar_wait(bar_q, 0, err);
    unsigned* rdy = cnt + grp * 15 + role * 3 + wg;
    const unsigned* fre = cnt + grp * 15 + 6 + wg;
    for (int k = 0; k < n_my; ++k) {
      const int t = grp + k * G, s = k & 1;
      // ---- S1: W tile = X tile Q1
      mbar_wait(bx, k & 1, err);
      float acc[80];
      wgmma_fence();
#pragma unroll
      for (int kk = 0; kk < 10; ++kk) mma_ss_n160(acc, kdesc(xs, 64, kk), kdesc(sb + OFF_Q, 160, kk), kk > 0);
      wgmma_commit();
      wgmma_wait<0>();
      fence_regs<80>(acc);
      if (wt == 0 && k + 1 < n_my) issue_x(t + G);           // slot read by the MMAs above: refill
      const uint32_t wb = sb + OFF_W + s * WBUF;
      if (k >= 2) mbar_wait(bar_wf + 8 * s, ((k >> 1) - 1) & 1, err);
      store_mn(wb, acc, 64 * wg + 16 * w, l, err);
      fence_proxy_async();
      mbar_arrive(bar_wr + 8 * s);
      // ---- S2: G tile = P1^T tile W (async); meanwhile release the previous token's G (stored one token ago, so the
      // release fence finds the stores done) and wait for this token's ring slot
      mbar_wait(bar_wr + 8 * s, (k >> 1) & 1, err);
      float g128[64], g32[16];
      wgmma_fence();
#pragma unroll
      for (int kk = 0; kk < 10; ++kk) {
        mma_rs_n128_t(g128, pa[kk][0], pa[kk][1], pa[kk][2], pa[kk][3], mdesc(wb + kk * 2048, 20480, 1024, 1), kk > 0);
        mma_rs_n32_t(g32, pa[kk][0], pa[kk][1], pa[kk][2], pa[kk][3], mdesc(wb + 40960 + kk * 1024, 10240, 512, 2), kk > 0);
      }
      wgmma_commit();
      const int slot = k % NSLOT;
      named_bar(1 + wg, 128);                                  // all threads' G stores of token k - 1 issued
      if (wt == 0) {
        if (k >= 1) red_release_add(rdy, 1u);
        if (k >= NSLOT) poll_ge(fre + 3 * ((k - NSLOT) & 1), (unsigned)(((k - NSLOT) >> 1) + 1), err);
      }
      named_bar(1 + wg, 128);                                  // ring slot of token k is free
      wgmma_wait<0>();
      fence_regs<64>(g128);
      fence_regs<16>(g32);
      mbar_arrive(bar_wf + 8 * s);
      // ---- G tile -> ring slot (A-fragment layout of role y's S3); released during the next token's S2
      if (live) {
        uint4* dst = ring + ((size_t)((grp * NSLOT + slot) * 2 + role) * 3 + wg) * 1280 + w * 32 + l;
#pragma unroll
        for (int kk = 0; kk < 10; ++kk) {
          const float* a = kk < 8 ? g128 + 8 * kk : g32 + 8 * (kk - 8);
          uint4 v = make_uint4(pack_bf16(a[0], a[1]), pack_bf16(a[2], a[3]), pack_bf16(a[4], a[5]), pack_bf16(a[6], a[7]));
          asm volatile("st.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(dst + kk * 128), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
        }
      }
    }
    named_bar(1 + wg, 128);                                    // release the last token's G
    if (wt == 0) red_release_add(rdy, 1u);
  } else {
    // ======================= role y: H = silu(G) * U, Y = P2^T H Q2 =======================
    mbar_wait(bar_q, 0, err);
    const int rb = rr & 3;                                     // row index in its 4-row block (both rows h)
    const unsigned* rg = cnt + grp * 15 + wg;
    const unsigned* ru = cnt + grp * 15 + 3 + wg;
    unsigned* fre = cnt + grp * 15 + 6 + 3 * yid + wg;
    const int n_y = (n_my - yid + 1) / 2;
    uint4 gq[5], uq[5];                                        // ring fragments in flight (4 k-steps ahead)
    auto ring_g = [&](int k) -> const uint4* {
      return ring + ((size_t)((grp * NSLOT + k % NSLOT) * 2 + 0) * 3 + wg) * 1280 + w * 32 + l;
    };
    auto ldfrag = [&](int b, const uint4* gp, int kk) {
      if (live) {
        asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(gq[b].x), "=r"(gq[b].y), "=r"(gq[b].z), "=r"(gq[b].w) : "l"(gp + kk * 128));
        asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(uq[b].x), "=r"(uq[b].y), "=r"(uq[b].z), "=r"(uq[b].w) : "l"(gp + 3 * 1280 + kk * 128));
      } else { gq[b] = make_uint4(0, 0, 0, 0); uq[b] = gq[b]; }
    };
    if (wt == 0) { poll_ge(rg, (unsigned)(yid + 1), err); poll_ge(ru, (unsigned)(yid + 1), err); }
    named_bar(1 + wg, 128);
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) ldfrag(kk, ring_g(yid), kk);
    for (int j = 0; j < n_y; ++j) {
      const int k = yid + 2 * j, t = grp + k * G, s = j & 1;
      const uint4* gp = ring_g(k);
      // ---- S3: Z tile = H tile Q2', H fragments computed from the ring (loads 4 k-steps ahead)
      float z[80];
#pragma unroll
      for (int kk = 0; kk < 10; ++kk) {
        if (kk + 4 < 10) ldfrag((kk + 4) % 5, gp, kk + 4);
        const int b = kk % 5;
        const uint32_t h0 = silu_mul2(gq[b].x, uq[b].x), h1 = silu_mul2(gq[b].y, uq[b].y);
        const uint32_t h2 = silu_mul2(gq[b].z, uq[b].z), h3 = silu_mul2(gq[b].w, uq[b].w);
        wgmma_fence();
        mma_rs_n160(z, h0, h1, h2, h3, kdesc(sb + OFF_Q, 160, kk), kk > 0);
        wgmma_commit();
        wgmma_wait<2>();
      }
      wgmma_wait<0>();
      fence_regs<80>(z);
      named_bar(1 + wg, 128);                                  // every thread's ring loads of token k have returned
      if (wt == 0) asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;" :: "l"(fre) : "memory");
      // ---- Z tile -> SMEM (MN-major), S4: Y' tile = P2^T tile Z (async; meanwhile prefetch the next token)
      const uint32_t zb = sb + OFF_W + s * WBUF;
      if (j >= 2) mbar_wait(bar_wf + 8 * s, ((j >> 1) - 1) & 1, err);
      store_mn(zb, z, 64 * wg + 16 * w, l, err);
      fence_proxy_async();
      mbar_arrive(bar_wr + 8 * s);
      mbar_wait(bar_wr + 8 * s, (j >> 1) & 1, err);
      float y128[64], y32[16];
      wgmma_fence();
#pragma unroll
      for (int kk = 0; kk < 10; ++kk) {
        uint64_t da;
        if (kk < 4) da = mdesc(sb + OFF_P + wg * 8192 + kk * 32, 16, 1024, 1);
        else if (kk < 8) da = mdesc(sb + OFF_P + 24576 + wg * 8192 + (kk - 4) * 32, 16, 1024, 1);
        else da = mdesc(sb + OFF_P + 49152 + wg * 4096 + (kk - 8) * 32, 16, 512, 2);
        mma_ss_n128_t(y128, da, mdesc(zb + kk * 2048, 20480, 1024, 1), kk > 0);
        mma_ss_n32_t(y32, da, mdesc(zb + 40960 + kk * 1024, 10240, 512, 2), kk > 0);
      }
      wgmma_commit();
      if (j + 1 < n_y) {
        if (wt == 0) { poll_ge(rg, (unsigned)(k + 3), err); poll_ge(ru, (unsigned)(k + 3), err); }
        named_bar(1 + wg, 128);
        const uint4* gn = ring_g(k + 2);
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) ldfrag(kk, gn, kk);
      }
      wgmma_wait<0>();
      fence_regs<64>(y128);
      fence_regs<16>(y32);
      mbar_arrive(bar_wf + 8 * s);
      // ---- 1 x 128 groups: thread holds output columns 32 J + 8 q + (0..7) of rows row0, row0 + 8 (J = 0..3: y128,
      // J = 4: y32); per-row lo / hi partial amax from FP32, scales, FP8 (8 bytes per row and J), token-major scales
      float plo[2] = {0.f, 0.f}, phi[2] = {0.f, 0.f};
      part_amax<4>(y128, 0, rb, plo, phi);
      part_amax<1>(y32, 4, rb, plo, phi);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        float slo, shi, ilo, ihi;
        grp_scale(plo[h], phi[h], rb, slo, shi, ilo, ihi);      // every lane (shuffles), padding rows included
        const int r = row0 + 8 * h;
        if (r < D && t < M) {
          uint8_t* dst = h8 + (size_t)t * NTOK + r * D + 8 * q;
#pragma unroll
          for (int J = 0; J < 5; ++J) st_q8(dst + 32 * J, J < 4 ? y128 + 16 * J : y32, h, J + rb < 4 ? ilo : ihi);
          if (q == 0) st_scales(hs, ld, hs_ext, t, r, rb, slo, shi);
        }
      }
    }
    // this y CTA has consumed all its tokens; the last of the group's active y CTAs (1 if n_my == 1, else 2) resets
    // this tile's counters for the next launch (the other y CTA and roles g / u no longer read them)
    named_bar(1 + wg, 128);
    if (wt == 0) {
      unsigned* c = cnt + grp * 15;
      const unsigned nact = n_my >= 2 ? 2u : 1u;
      unsigned old;
      asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(c + 12 + wg) : "memory");
      if (old == nact - 1) {
#pragma unroll
        for (int i = 0; i < 5; ++i) asm volatile("st.relaxed.gpu.global.u32 [%0], 0;" :: "l"(c + 3 * i + wg) : "memory");
      }
    }
  }
}

// ------------------------------------------------------------------ host
static PFN_cuTensorMapEncodeTiled_v12000 g_encode = nullptr;
static CUtensorMap make_map(const void* ptr, uint64_t rows, uint64_t cols, uint64_t row_bytes, uint32_t box_c, uint32_t box_r,
                            CUtensorMapSwizzle sw) {
  if (!g_encode) {
    cudaDriverEntryPointQueryResult qr; void* fn = nullptr;
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &qr);
    TORCH_CHECK(fn != nullptr && qr == cudaDriverEntryPointSuccess, "cuTensorMapEncodeTiled not available");
    g_encode = (PFN_cuTensorMapEncodeTiled_v12000)fn;
  }
  CUtensorMap m;
  cuuint64_t dims[2] = {cols, rows}, strides[1] = {row_bytes};
  cuuint32_t box[2] = {box_c, box_r}, es[2] = {1, 1};
  CUresult r = g_encode(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, es,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, sw, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
  return m;
}

void ka32_run(torch::Tensor gu, torch::Tensor h8, torch::Tensor hs, int64_t hs_ext, torch::Tensor q1t, torch::Tensor q2pt,
              torch::Tensor p2tp, torch::Tensor p1frag, torch::Tensor ring, torch::Tensor cnt, torch::Tensor err,
              int64_t ngrp, int64_t coop) {
  const at::cuda::CUDAGuard guard(gu.device());
  const int64_t M = h8.size(0);
  TORCH_CHECK(gu.is_cuda() && gu.scalar_type() == at::kBFloat16 && gu.is_contiguous() && gu.dim() == 2 &&
              gu.size(0) == M && gu.size(1) == 2 * NTOK, "gu");
  TORCH_CHECK(h8.is_cuda() && h8.is_contiguous() && h8.dim() == 2 && h8.size(1) == NTOK && h8.element_size() == 1, "h8");
  TORCH_CHECK(M >= 1 && M * 2 * D < (1ll << 31), "M out of range");
  TORCH_CHECK(((uintptr_t)gu.data_ptr() % 16) == 0 && ((uintptr_t)h8.data_ptr() % 16) == 0, "alignment");
  // scales: FP32 (M, NGS), strides (1, ld >= M); hs_ext = (NGS - 1) * ld + M elements must exist past data_ptr
  TORCH_CHECK(hs.is_cuda() && hs.scalar_type() == at::kFloat && hs.dim() == 2 && hs.size(0) == M && hs.size(1) == NGS &&
              hs.stride(0) == 1 && hs.stride(1) >= M && hs.stride(1) < (1ll << 31) && ((uintptr_t)hs.data_ptr() % 4) == 0, "hs");
  const int64_t ld = hs.stride(1);
  TORCH_CHECK(hs_ext == (int64_t)(NGS - 1) * ld + M, "hs_ext");
  TORCH_CHECK((int64_t)(hs.storage().nbytes() / 4) - hs.storage_offset() >= hs_ext, "hs storage too small");
  for (auto* tp : {&q1t, &q2pt, &p2tp, &p1frag, &ring, &cnt, &err})
    TORCH_CHECK(tp->is_cuda() && tp->is_contiguous() && ((uintptr_t)tp->data_ptr() % 16) == 0, "aux tensor");
  TORCH_CHECK(q1t.numel() == NTOK && q2pt.numel() == NTOK && p2tp.numel() == 192 * D && p1frag.numel() == 192 * D &&
              q1t.element_size() == 2 && q2pt.element_size() == 2 && p2tp.element_size() == 2 && p1frag.element_size() == 2,
              "factor sizes");
  TORCH_CHECK(ring.numel() * ring.element_size() >= (int64_t)NGRP_MAX * NSLOT * 2 * 3 * 1280 * 16, "ring size");
  TORCH_CHECK(cnt.numel() >= NGRP_MAX * 15 && cnt.element_size() == 4 && err.numel() >= 1 && err.element_size() == 4, "cnt / err");
  TORCH_CHECK(ngrp >= 1 && ngrp <= NGRP_MAX, "ngrp");
  const int G = (int)std::min<int64_t>(ngrp, M);
  const uint64_t xr = (uint64_t)M * 2 * D;
  CUtensorMap tmXa = make_map(gu.data_ptr(), xr, D, D * 2, 64, 64, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tmXc = make_map(gu.data_ptr(), xr, D, D * 2, 32, 64, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tmXa32 = make_map(gu.data_ptr(), xr, D, D * 2, 64, 32, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tmXc32 = make_map(gu.data_ptr(), xr, D, D * 2, 32, 32, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tmQ1a = make_map(q1t.data_ptr(), D, D, D * 2, 64, 160, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tmQ1c = make_map(q1t.data_ptr(), D, D, D * 2, 32, 160, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tmQ2a = make_map(q2pt.data_ptr(), D, D, D * 2, 64, 160, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tmQ2c = make_map(q2pt.data_ptr(), D, D, D * 2, 32, 160, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tmPa = make_map(p2tp.data_ptr(), 192, D, D * 2, 64, 192, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tmPc = make_map(p2tp.data_ptr(), 192, D, D * 2, 32, 192, CU_TENSOR_MAP_SWIZZLE_64B);
  static bool attr = false;
  if (!attr) {
    TORCH_CHECK(cudaFuncSetAttribute(ka32, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_ALLOC) == cudaSuccess, "smem attr");
    attr = true;
  }
  // co-residency of the CTAs that wait on each other: 1 CTA per SM (dynamic SMEM), at most 132 CTAs, cooperative launch
  int nsm = 0, occ = 0;
  TORCH_CHECK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, gu.device().index()) == cudaSuccess, "sm count");
  TORCH_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, ka32, 384, SMEM_ALLOC) == cudaSuccess, "occupancy");
  TORCH_CHECK(occ >= 1 && 4 * G <= occ * nsm && coop == 1, "CTAs not co-resident: ", 4 * G, " blocks, ", occ, " per SM, ", nsm, " SMs");
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(4 * G); cfg.blockDim = dim3(384); cfg.dynamicSmemBytes = SMEM_ALLOC;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at_[1];
  at_[0].id = cudaLaunchAttributeCooperative; at_[0].val.cooperative = 1;
  cfg.attrs = at_; cfg.numAttrs = 1;
  cudaError_t e = cudaLaunchKernelEx(&cfg, ka32, tmXa, tmXc, tmXa32, tmXc32, tmQ1a, tmQ1c, tmQ2a, tmQ2c, tmPa, tmPc,
                                     (const uint4*)p1frag.data_ptr(), (uint4*)ring.data_ptr(), (unsigned*)cnt.data_ptr(),
                                     (int*)err.data_ptr(), (uint8_t*)h8.data_ptr(), (float*)hs.data_ptr(), (int)ld, (long long)hs_ext,
                                     (int)M);
  TORCH_CHECK(e == cudaSuccess, "ka32 launch failed: ", cudaGetErrorString(e));
}
"""

CPP = ("void ka32_run(torch::Tensor gu, torch::Tensor h8, torch::Tensor hs, int64_t hs_ext, torch::Tensor q1t, "
       "torch::Tensor q2pt, torch::Tensor p2tp, torch::Tensor p1frag, torch::Tensor ring, torch::Tensor cnt, "
       "torch::Tensor err, int64_t ngrp, int64_t coop);")

_ext = {}


def cuda_source():
    return SRC.replace("__WRAPPERS__", WRAPPERS).replace("__NSLOT__", str(NSLOT)).replace("__NGRP__", str(NGRP))


CFLAGS = ["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20", "-lineinfo", "-Xptxas=-v"]


def ext():
    tag = f"_n{NSLOT}"
    if tag not in _ext:
        bd = BUILD + tag
        os.makedirs(bd, exist_ok=True)
        _ext[tag] = load_inline(name="bfp8_ka_r4" + tag, cpp_sources=[CPP], cuda_sources=[cuda_source()],
                                functions=["ka32_run"], build_directory=bd, verbose=False, extra_cuda_cflags=CFLAGS)
    return _ext[tag]


def frag_a(A):
    # A [64 T, 160] -> wgmma m64k16 A fragments [T][kk 10][warp 4][lane 32][8 bf16]: lane = 4 rr + q holds rows
    # 16 w + rr (+8) and columns 16 kk + 2 q (+1, +8, +9), registers a0..a3 = (r, k), (r + 8, k), (r, k + 8), (r + 8, k + 8)
    T = A.shape[0] // 64
    x = A.reshape(T, 4, 2, 8, 10, 2, 4, 2)                 # (T, w, h, rr, kk, half, q, e)
    return x.permute(0, 4, 1, 3, 6, 5, 2, 7).contiguous()  # (T, kk, w, rr, q, half, h, e)


def out_perm():
    # logical accumulator column n = 8 j + 2 q + e, j = 4 J + m  ->  physical column 32 J + 8 q + 2 m + e
    p = torch.empty(D, dtype=torch.long)
    for J in range(5):
        for m in range(4):
            for q in range(4):
                for e in range(2):
                    p[8 * (4 * J + m) + 2 * q + e] = 32 * J + 8 * q + 2 * m + e
    return p


def setup(key, variant):
    if key != "32B":
        raise ValueError("bfp8_kronecker_a_r4 is the 32B (160 x 160) kernel")
    P1, Q1 = CM.haar(D, 1), CM.haar(D, 2)
    P2, Q2 = CM.haar(D, 3), CM.haar(D, 4)
    bf, dev = torch.bfloat16, CM.DEV
    st = dict(U=("kron", [P1, Q1]), V=("kron", [P2, Q2]), per_token=True, key=key)
    st["q1t"] = Q1.T.contiguous().to(bf)                                   # S1 B (K-major): Q1^T [n][k]
    st["q2pt"] = Q2[:, out_perm().to(dev)].T.contiguous().to(bf)          # S3 B: Q2'^T
    p1tp = torch.zeros(192, D, device=dev, dtype=bf); p1tp[:D] = P1.T.to(bf)
    p2tp = torch.zeros(192, D, device=dev, dtype=bf); p2tp[:D] = P2.T.to(bf)
    st["p1frag"] = frag_a(p1tp)                                            # S2 A (registers)
    st["p2tp"] = p2tp                                                      # S4 A (SMEM, K-major)
    st["ring"] = torch.zeros(NGRP * NSLOT * 2 * 3 * 1280 * 4, device=dev, dtype=torch.int32)   # 5.4 MB per slot
    st["cnt"] = torch.zeros(NGRP * NCNT, device=dev, dtype=torch.int32)
    st["err"] = torch.zeros(1, device=dev, dtype=torch.int32)
    st["ngrp"] = NGRP                                                      # 33 groups x 4 CTAs = 132 SMs
    return st


def run(st, gu, h8, hs, hs_ext):
    # gu, h8, hs checked by the caller (bfp8_kronecker_a._check) and again by ka32_run on the host before launching
    ext().ka32_run(gu, h8, hs, hs_ext, st["q1t"], st["q2pt"], st["p2tp"], st["p1frag"], st["ring"], st["cnt"],
                   st["err"], st["ngrp"], 1)

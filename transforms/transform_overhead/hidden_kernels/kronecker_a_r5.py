# kronecker_a, 32B (R x C = 160 x 160): "r5", one persistent CUDA kernel with three CTA roles per group of 3 SMs, every
# GEMM chained in registers (the first GEMM of each role multiplies from the left, so its accumulators are the A operand
# of the second): no intermediate goes through shared memory and the three warpgroups of a CTA never wait for each other
# between the GEMMs.
#   role g:  E = Q1^T Xg^T  (A = Q1^T, registers;  B = Xg, K-major via TMA),   G^T = E P1  (A = E, B = P1^T K-major)
#            -> G^T to an L2-resident ring (A-fragment layout), release per (group, M tile)
#   role u:  the same for U^T (A = Q1^T from SMEM: registers are needed for G^T), then H^T = silu(G^T) * U^T (G^T from
#            the ring) -> H^T to a second ring as a ready-made swizzled SMEM image of the B operand of role y's S3
#   role y:  H^T image -> SMEM by one bulk copy; T = P2^T H (A = P2^T registers, B = H^T K-major), Y' = T Q2' (A = T),
#            h8 = fp8(Y' / s) stored through the column permutation of Q2' (8 consecutive bytes per thread and row)
# Second GEMMs run in two N parts (96 | 64 output columns) so that a thread holds at most ~130 live registers.
# Declared factorisation = the one applied: U = [P1 (160), Q1 (160)], V = [P2, Q2], each a dense BF16 matmul with FP32
# accumulation (c = 320); the M padding (3 x 64 rows for 160) costs 1.2x MMA issue. SiLU: FP32
# g / (1 + exp(-g)) with ex2.approx + rcp.approx as baseline v2 (KA_SILU=0, default since the 2026-10-28 23:40 rule;
# KA_SILU=1: old packed BF16 tanh.approx, not allowed for results). FP8: cvt.rn.satfinite (saturates at +-448).
# Safety: shared-memory addresses are compile-time layouts; global indices are bounded by construction; the host checks
# shapes, dtypes, contiguity and 16-byte alignment before launching; every wait is bounded (%globaltimer) and sets an
# error flag on timeout instead of trapping; counters are reset by their last reader at the end of each launch.
import os, torch
from torch.utils.cpp_extension import load_inline
from hidden_kernels import common as CM
from hidden_kernels.kronecker_a_r3 import _wg, frag_a, out_perm

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.join(HERE, "build", "kronecker_a", "r5")
VARIANTS = ["kron"]
D = 160
NGRP = 44          # groups of 3 CTAs (132 SMs)
NROLE = 3
NSG = int(os.environ.get("KA_NSG", "3"))   # G^T ring slots (tokens) per group
NSH = int(os.environ.get("KA_NSH", "3"))   # H^T ring slots per group
RING_G = 3 * 1280
TILE = 51200
NCNT = 12
PROF_NAMES = {0: ["wait X", "S1", "S2a", "st a", "S2b", "st b"], 2: ["wait H", "S3", "S4a", "out a", "S4b", "out b"]}

WRAPPERS = "\n".join([
    _wg(160, False, 0, 0, "mma_ss_n160"),      # u S1: A = Q1^T (SMEM, K-major), B K-major
    _wg(160, True, 0, 0, "mma_rs_n160"),       # g S1, y S3: A registers, B K-major
    _wg(80, True, 0, 0, "mma_rs_n80"),         # g S1, y S3 in N halves
    _wg(96, True, 0, 0, "mma_rs_n96"),         # second GEMMs, part a
    _wg(64, True, 0, 0, "mma_rs_n64"),         # part b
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
#include <type_traits>

#ifndef KA_HCH
#define KA_HCH 0
#endif
#ifndef KA_STICKY
#define KA_STICKY 1
#endif
#ifndef KA_DEBUG
#define KA_DEBUG 0
#endif

namespace ka5 {
constexpr int D = 160, NTOK = D * D, NSG = __NSG__, NSH = __NSH__, NGRP_MAX = __NGRP__, NCNT = 12;
constexpr int TILE = 51200;                       // one 160 x 160 BF16 operand: [160][64] SW128 | [160][64] SW128 | [160][32] SW64
constexpr int OFF_B = 0;                          // second-GEMM B operand (g, u: P1^T; y: Q2'^T), K-major
constexpr int OFF_A_U = 51200;                    // u: Q1^T padded to 192 rows, K-major A: [192][64] | [192][64] | [192][32]
constexpr int OFF_D_GY = 51200, OFF_D_U = 112640; // data buffers (X for g / u, H^T for y), TILE bytes each
constexpr int OFF_BAR = 215040;                   // full[3] | free[3] | qbar | s1d[3]
constexpr int SMEM_ALLOC = OFF_BAR + 128 + 1024;
constexpr int RING_G = 3 * 1280;                  // uint4 per (group, slot) of the G ring (A-fragment layout)
constexpr unsigned long long TIMEOUT_NS = 200000000ull;   // 0.2 s per wait, then error flag
}  // namespace ka5
using namespace ka5;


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
__device__ __forceinline__ float tanh_approx(float x) { float y; asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float ex2_approx(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float rcp_approx(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
// silu(g) = g / (1 + exp(-g)) in FP32 as in baseline v2: g * rcp.approx(1 + ex2.approx(-g log2 e)) (large negative g
// gives -0, not NaN)
__device__ __forceinline__ float silu_f(float g) { return g * rcp_approx(1.f + ex2_approx(g * -1.4426950408889634f)); }
// silu(g) * u on a bf16x2 pair each.
// KA_SILU 0 (default): FP32 arithmetic, silu_f (ex2.approx + rcp.approx), product rounded to BF16;
//         1 (old, not allowed for results): packed BF16 arithmetic, silu(g) = h + h tanh(h), h = g / 2 (tanh.approx.bf16x2)
#ifndef KA_SILU
#define KA_SILU 0
#endif
__device__ __forceinline__ uint32_t silu_mul2(uint32_t g2, uint32_t u2) {
#if KA_SILU == 1
  uint32_t h, t, sv, r;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(h) : "r"(g2), "r"(0x3F003F00u));
  asm("tanh.approx.bf16x2 %0, %1;" : "=r"(t) : "r"(h));
  asm("fma.rn.bf16x2 %0, %1, %2, %1;" : "=r"(sv) : "r"(h), "r"(t));
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(sv), "r"(u2));
  return r;
#else
  const float g0 = __uint_as_float(g2 << 16), g1 = __uint_as_float(g2 & 0xFFFF0000u);
  const float u0 = __uint_as_float(u2 << 16), u1 = __uint_as_float(u2 & 0xFFFF0000u);
  return pack_bf16(silu_f(g0) * u0, silu_f(g1) * u1);
#endif
}

__WRAPPERS__

// K-major operand tile split in K as 64 | 64 | 32 (SW128, SW128, SW64 sub-tiles of `rows` rows); k-step kk descriptor
__device__ __forceinline__ uint64_t kdesc(uint32_t base, int rows, int kk) {
  if (kk < 4) return mdesc(base + kk * 32, 16, 1024, 1);
  if (kk < 8) return mdesc(base + rows * 128 + (kk - 4) * 32, 16, 1024, 1);
  return mdesc(base + rows * 256 + (kk - 8) * 32, 16, 512, 2);
}


#ifndef KA_CHAIN
#define KA_CHAIN 0
#endif
#ifndef KA_STAG
#define KA_STAG 0
#endif
__device__ __forceinline__ void stagger(int wg) {           // experiment: warpgroup wg starts wg * KA_STAG clocks late
  if (KA_STAG > 0 && wg > 0) {
    const long long t0 = clock64();
    while (clock64() - t0 < (long long)wg * KA_STAG) { }
  }
}
// B operand [160 n][160 k] K-major (chunks of k: 64 | 64 | 32), rows n0.. of it, k-step kk
__device__ __noinline__ void poll_ge_c(const unsigned* p, unsigned target, int* err, int code) {
  if (ld_acquire(p) >= target) return;
  const unsigned long long t0 = gtimer();
  while (ld_acquire(p) < target) {
    if (KA_STICKY && *(volatile int*)err) return;
    if (gtimer() - t0 > TIMEOUT_NS) { atomicOr(err, code); return; }
  }
}
__device__ __noinline__ void mbar_wait_slow_c(uint32_t bar, uint32_t par, int* err, int code) {
  const unsigned long long t0 = gtimer();
  while (!mbar_try(bar, par)) {
    if (KA_STICKY && *(volatile int*)err) return;
    if (gtimer() - t0 > TIMEOUT_NS) { atomicOr(err, code); return; }
  }
}
__device__ __forceinline__ void mbar_wait_c(uint32_t bar, uint32_t par, int* err, int code) {
  if (!mbar_try(bar, par)) mbar_wait_slow_c(bar, par, err, code);
}
__device__ __forceinline__ uint64_t bdesc(uint32_t base, int n0, int kk) {
  if (kk < 4) return mdesc(base + n0 * 128 + kk * 32, 16, 1024, 1);
  if (kk < 8) return mdesc(base + 20480 + n0 * 128 + (kk - 4) * 32, 16, 1024, 1);
  return mdesc(base + 40960 + n0 * 64 + (kk - 8) * 32, 16, 512, 2);
}
// A operand [192 m][160 k] K-major, M tile wg, k-step kk
__device__ __forceinline__ uint64_t adesc(uint32_t base, int wg, int kk) {
  if (kk < 4) return mdesc(base + wg * 8192 + kk * 32, 16, 1024, 1);
  if (kk < 8) return mdesc(base + 24576 + wg * 8192 + (kk - 4) * 32, 16, 1024, 1);
  return mdesc(base + 49152 + wg * 4096 + (kk - 8) * 32, 16, 512, 2);
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void fence_proxy_async_global() { asm volatile("fence.proxy.async.global;" ::: "memory"); }
// byte offset of element (row n, column k) in a TILE image (K-major, chunks of k, swizzled as TMA / wgmma expect)
__device__ __forceinline__ uint32_t img_off(int n, int k) {
  return k < 128 ? (uint32_t)((k >> 6) * 20480) + swz128((uint32_t)(n * 128 + (k & 63) * 2))
                 : 40960u + swz64((uint32_t)(n * 64 + (k - 128) * 2));
}
__device__ __forceinline__ uint4 ld_cg(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ void st_v4(uint4* p, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
  asm volatile("st.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(p), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}
__device__ __forceinline__ void st_b32(uint8_t* p, uint32_t a) {
  asm volatile("st.global.b32 [%0], %1;" :: "l"(p), "r"(a) : "memory");
}
// H^T = silu(G^T) * U^T for one 16-column k-chunk of this thread (rows r0, r0 + 8; columns kc + {0,1}, kc + 8 + {0,1})
// -> TILE image (rows c' = H^T row, k = r')
__device__ __forceinline__ void store_h(uint8_t* img, uint4 g, const float* o, int r0, int kc) {
  const uint32_t h0 = silu_mul2(g.x, pack_bf16(o[0], o[1])), h1 = silu_mul2(g.y, pack_bf16(o[2], o[3]));
  const uint32_t h2 = silu_mul2(g.z, pack_bf16(o[4], o[5])), h3 = silu_mul2(g.w, pack_bf16(o[6], o[7]));
  st_b32(img + img_off(r0, kc), h0);
  st_b32(img + img_off(r0 + 8, kc), h1);
  st_b32(img + img_off(r0, kc + 8), h2);
  st_b32(img + img_off(r0 + 8, kc + 8), h3);
}
// u: H^T = silu(G^T) * U^T for k-chunks 2J, 2J + 1 (G^T fragments g0, g1; U^T accumulators o[0:16]) stored as two 16-byte
// vectors (rows r0, r0 + 8) at image column kap = 32 J + 8 q: the image's k order is permuted (column 32 J + 8 q + 2 m + e
// holds H row r' = 32 J + 8 m + 2 q + e), and y's A operand P2^T has its columns permuted the same way (setup)
__device__ __forceinline__ void store_h2(uint8_t* img, uint4 g0, uint4 g1, const float* o, int r0, int kap) {
  const uint32_t x0 = silu_mul2(g0.x, pack_bf16(o[0], o[1])), y0 = silu_mul2(g0.y, pack_bf16(o[2], o[3]));
  const uint32_t z0 = silu_mul2(g0.z, pack_bf16(o[4], o[5])), w0 = silu_mul2(g0.w, pack_bf16(o[6], o[7]));
  const uint32_t x1 = silu_mul2(g1.x, pack_bf16(o[8], o[9])), y1 = silu_mul2(g1.y, pack_bf16(o[10], o[11]));
  const uint32_t z1 = silu_mul2(g1.z, pack_bf16(o[12], o[13])), w1 = silu_mul2(g1.w, pack_bf16(o[14], o[15]));
  st_v4(reinterpret_cast<uint4*>(img + img_off(r0, kap)), x0, z0, x1, z1);
  st_v4(reinterpret_cast<uint4*>(img + img_off(r0 + 8, kap)), y0, w0, y1, w1);
}
// FP8 output of output-column groups J0.. (4 accumulator n8 chunks each: 32 J + 8 q + 0..7 after the column permutation)
template <int NJ>
__device__ __forceinline__ void out_fp8(uint8_t* __restrict__ h8, const float* acc, int t, int row0, int q, int J0, float inv_s) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int r = row0 + 8 * h;
    if (r < D) {
      uint8_t* dst = h8 + (size_t)t * NTOK + r * D + 8 * q;
#pragma unroll
      for (int J = 0; J < NJ; ++J) {
        const float* a = acc + 16 * J;
        const uint32_t lo = pack_e4m3x4(a[2 * h] * inv_s, a[2 * h + 1] * inv_s, a[4 + 2 * h] * inv_s, a[4 + 2 * h + 1] * inv_s);
        const uint32_t hi = pack_e4m3x4(a[8 + 2 * h] * inv_s, a[8 + 2 * h + 1] * inv_s, a[12 + 2 * h] * inv_s, a[12 + 2 * h + 1] * inv_s);
        asm volatile("st.global.v2.b32 [%0], {%1, %2};" :: "l"(dst + 32 * (J0 + J)), "r"(lo), "r"(hi) : "memory");
      }
    }
  }
}
#define PACK_A(dst, e) _Pragma("unroll") for (int kk = 0; kk < 10; ++kk) { \
    dst[kk][0] = pack_bf16(e[8 * kk], e[8 * kk + 1]); dst[kk][1] = pack_bf16(e[8 * kk + 2], e[8 * kk + 3]); \
    dst[kk][2] = pack_bf16(e[8 * kk + 4], e[8 * kk + 5]); dst[kk][3] = pack_bf16(e[8 * kk + 6], e[8 * kk + 7]); }

__global__ void __launch_bounds__(384, 1)
ka5k(const __grid_constant__ CUtensorMap tmXa, const __grid_constant__ CUtensorMap tmXc,
     const __grid_constant__ CUtensorMap tmP1a, const __grid_constant__ CUtensorMap tmP1c,
     const __grid_constant__ CUtensorMap tmQ2a, const __grid_constant__ CUtensorMap tmQ2c,
     const __grid_constant__ CUtensorMap tmQ1a, const __grid_constant__ CUtensorMap tmQ1c,
     const __grid_constant__ CUtensorMap tmH,
     const uint4* __restrict__ q1frag, const uint4* __restrict__ p2frag, uint4* ringg, uint8_t* ringh, unsigned* cnt,
     int* err, uint8_t* __restrict__ h8, const float* __restrict__ sp, int M, long long* prof, int split) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t sb = (smem_u32(smem_raw) + 1023) & ~1023u;
  // split = 0: CTAs of 3 warpgroups (one per M tile), 3 CTAs (g, u, y) per group of tokens;
  // split = 1 (decode): CTAs of 1 warpgroup, 9 CTAs (g, u, y) x (M tile 0, 1, 2) per group, each with a whole SM's tensor
  // cores (the M tiles of every role are independent: only the H^T image is needed whole, and y copies it per CTA)
  const int nsub = split ? 9 : 3, sub = blockIdx.x % nsub, grp = blockIdx.x / nsub, G = gridDim.x / nsub;
  const int role = split ? sub / 3 : sub, nthr = split ? 128 : 384, nyc = split ? 3 : 1;
  const int n_my = grp < M ? (M - grp + G - 1) / G : 0;
  if (n_my == 0) return;
  const int tid = threadIdx.x, wg = split ? sub % 3 : tid >> 7, wt = tid & 127, w = wt >> 5, l = wt & 31, q = l & 3, rr = l >> 2;
  const int NB = role == 1 ? 2 : 3;
  const uint32_t bar_full = sb + OFF_BAR, bar_free = bar_full + 24, bar_q = bar_full + 48, bar_s1d = bar_full + 56;
  // KA_CHAIN (experiment, off: 1.42x slower, it serialises every warpgroup's S1 overheads into one critical path)
  // (3 warpgroups per CTA): warpgroup w issues its first GEMM of token k only after warpgroup w - 1 has finished
  // its first GEMM of token k (w = 0: after warpgroup 2 finished token k - 1): the warpgroups run staggered, so one's
  // epilogue overlaps the others' MMAs (in phase, all three idle the tensor cores at the same time)
  const bool chain = KA_CHAIN && !split;
  auto chain_wait = [&](int k) {
    if (!chain || (wg == 0 && k == 0)) return;
    const int pw = wg == 0 ? 2 : wg - 1, pk = wg == 0 ? k - 1 : k;
    mbar_wait_c(bar_s1d + 8 * pw, pk & 1, err, 1 << 14);
  };
  auto chain_arrive = [&](int k) { if (chain) mbar_arrive(bar_s1d + 8 * wg); };
  const uint32_t db0 = sb + (role == 1 ? OFF_D_U : OFF_D_GY);
  const bool live = !(wg == 2 && w >= 2);          // rows 160..191 of the last M tile are padding
  const int row0 = 64 * wg + 16 * w + rr;          // accumulator / A-fragment rows row0, row0 + 8
  unsigned* c = cnt + grp * NCNT;                  // rdy_g[3] | fre_g[3] | rdy_h[3] | fre_h
  long long* pr = (prof != nullptr && grp == 0 && wt == 0) ? prof + (role * 3 + wg) * 256 * 8 : nullptr;
#define STAMP(k, ev) do { if (pr != nullptr && (k) < 256) { long long c_; asm volatile("mov.u64 %0, %%clock64;" : "=l"(c_)); pr[(k) * 8 + (ev)] = c_; } } while (0)
  if (tid == 0) {
    for (int i = 0; i < 3; ++i) { mbar_init(bar_full + 8 * i, 1); mbar_init(bar_free + 8 * i, nthr); }
    mbar_init(bar_q, 1);
    for (int i = 0; i < 3; ++i) mbar_init(bar_s1d + 8 * i, 128);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (tid == 0) {
    if (role == 2) {
      mbar_expect_tx(bar_q, TILE);
      tma_load_2d(sb + OFF_B, &tmQ2a, bar_q, 0, 0);
      tma_load_2d(sb + OFF_B + 20480, &tmQ2a, bar_q, 64, 0);
      tma_load_2d(sb + OFF_B + 40960, &tmQ2c, bar_q, 128, 0);
    } else {
      mbar_expect_tx(bar_q, role == 1 ? TILE + 61440 : TILE);
      tma_load_2d(sb + OFF_B, &tmP1a, bar_q, 0, 0);
      tma_load_2d(sb + OFF_B + 20480, &tmP1a, bar_q, 64, 0);
      tma_load_2d(sb + OFF_B + 40960, &tmP1c, bar_q, 128, 0);
      if (role == 1) {
        tma_load_2d(sb + OFF_A_U, &tmQ1a, bar_q, 0, 0);
        tma_load_2d(sb + OFF_A_U + 24576, &tmQ1a, bar_q, 64, 0);
        tma_load_2d(sb + OFF_A_U + 49152, &tmQ1c, bar_q, 128, 0);
      }
    }
  }
  __syncwarp();
  auto gu_body = [&](auto R_) {
    constexpr int ROLE = decltype(R_)::value, NBR = ROLE == 1 ? 2 : 3;
    // ============ role g (u): G^T (U^T) = (X Q1)^T P1 for X = gate (up); u also forms H^T = silu(G^T) * U^T ============
    // S1: E = Q1^T X^T (A = Q1^T: registers for g, SMEM for u; B = X, K-major as loaded by TMA); S2: E P1 (A = E's
    // accumulators, B = P1^T K-major), in two N parts (96 | 64 columns) to bound registers
    auto issue_x = [&](int kq) {
      const int t = grp + kq * G, b = kq % NBR, row = t * 2 * D + ROLE * D;
      const uint32_t dst = db0 + b * TILE, fb = bar_full + 8 * b;
      mbar_expect_tx(fb, TILE);
      tma_load_2d(dst, &tmXa, fb, 0, row);
      tma_load_2d(dst + 20480, &tmXa, fb, 64, row);
      tma_load_2d(dst + 40960, &tmXc, fb, 128, row);
    };
    if (tid == 0) for (int kq = 0; kq < NBR - 1 && kq < n_my; ++kq) issue_x(kq);
    __syncwarp();
    uint32_t qa[10][4];
    if constexpr (ROLE == 0) {
#pragma unroll
      for (int kk = 0; kk < 10; ++kk) {
        const uint4 v = q1frag[((wg * 10 + kk) * 4 + w) * 32 + l];
        qa[kk][0] = v.x; qa[kk][1] = v.y; qa[kk][2] = v.z; qa[kk][3] = v.w;
      }
    }
    mbar_wait_c(bar_q, 0, err, 16);
    stagger(wg);
    unsigned* rdy = c + (ROLE == 0 ? 0 : 6) + wg;
    for (int k = 0; k < n_my; ++k) {
      const int b = k % NBR;
      STAMP(k, 0);
      mbar_wait_c(bar_full + 8 * b, (k / NBR) & 1, err, 32);
      STAMP(k, 1);
      const uint32_t xb = db0 + b * TILE;
      // S1 for g in two N halves (80 columns each): with the A fragments resident, a single N = 160 pass makes ptxas
      // serialise the wgmmas (C7512); u's S1 (A from SMEM) runs as one N = 160 pass
      const int sg = k % NSG;
      uint4* gsl = ringg + (size_t)(grp * NSG + sg) * RING_G + wg * 1280 + w * 32 + l;   // k-chunk kk at + 128 kk
      uint8_t* himg = ringh + (size_t)(grp * NSH + k % NSH) * TILE;
      uint4 gv[10];                                            // u: G^T(k) fragments, prefetched while S1 runs
      uint32_t ea[10][4];
      chain_wait(k);
#pragma unroll
      for (int hf = 0; hf < (ROLE == 0 ? 2 : 1); ++hf) {
        float e[ROLE == 0 ? 40 : 80];
        wgmma_fence();
        if constexpr (ROLE == 0) {
#pragma unroll
          for (int kk = 0; kk < 10; ++kk) mma_rs_n80(e, qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], bdesc(xb, 80 * hf, kk), kk > 0);
        } else {
#pragma unroll
          for (int kk = 0; kk < 10; ++kk) mma_ss_n160(e, adesc(sb + OFF_A_U, wg, kk), bdesc(xb, 0, kk), kk > 0);
        }
        wgmma_commit();
        if (hf == 0) {
          if (tid == 0 && k + NBR - 1 < n_my) {                 // refill the buffer of token k - 1 with token k + NBR - 1
            if (k >= 1) mbar_wait_c(bar_free + 8 * ((k - 1) % NBR), ((k - 1) / NBR) & 1, err, 64);
            issue_x(k + NBR - 1);
          }
          __syncwarp();
          if (k >= 1) {                                        // release token k - 1's G^T / H^T (stored one token ago)
            named_bar(1 + wg, 128);
            if (wt == 0) red_release_add(rdy, 1u);
          }
          if constexpr (ROLE == 1) {                           // G^T(k) ready, H^T slot free: prefetch G^T(k) under S1
            if (wt == 0) { poll_ge_c(c + wg, (unsigned)(k + 1), err, 2048); if (k >= NSH) poll_ge_c(c + 9, (unsigned)((k - NSH + 1) * nyc), err, 4096); }
            named_bar(1 + wg, 128);
#pragma unroll
            for (int i = 0; i < 10; ++i) gv[i] = live ? ld_cg(gsl + 128 * i) : make_uint4(0, 0, 0, 0);
          }
        }
        wgmma_wait<0>();
        fence_regs<(ROLE == 0 ? 40 : 80)>(e);
        constexpr int NI = ROLE == 0 ? 5 : 10;
#pragma unroll
        for (int i = 0; i < NI; ++i) {
          ea[NI * hf + i][0] = pack_bf16(e[8 * i], e[8 * i + 1]); ea[NI * hf + i][1] = pack_bf16(e[8 * i + 2], e[8 * i + 3]);
          ea[NI * hf + i][2] = pack_bf16(e[8 * i + 4], e[8 * i + 5]); ea[NI * hf + i][3] = pack_bf16(e[8 * i + 6], e[8 * i + 7]);
        }
      }
      mbar_arrive(bar_free + 8 * b);
      chain_arrive(k);
      STAMP(k, 2);
      if constexpr (ROLE == 0) {
        if (k >= NSG) { if (wt == 0) poll_ge_c(c + 3 + wg, (unsigned)(k - NSG + 1), err, 1024); named_bar(1 + wg, 128); }
      }
      {
        float o[48];
        wgmma_fence();
#pragma unroll
        for (int kk = 0; kk < 10; ++kk) mma_rs_n96(o, ea[kk][0], ea[kk][1], ea[kk][2], ea[kk][3], bdesc(sb + OFF_B, 0, kk), kk > 0);
        wgmma_commit();
        wgmma_wait<0>();
        fence_regs<48>(o);
        STAMP(k, 3);
        if (live) {
          if constexpr (ROLE == 0) {
#pragma unroll
            for (int i = 0; i < 6; ++i) {
              const float* a = o + 8 * i;
              st_v4(gsl + 128 * i, pack_bf16(a[0], a[1]), pack_bf16(a[2], a[3]), pack_bf16(a[4], a[5]), pack_bf16(a[6], a[7]));
            }
          } else {
#pragma unroll
            for (int J = 0; J < 3; ++J) store_h2(himg, gv[2 * J], gv[2 * J + 1], o + 16 * J, row0, 32 * J + 8 * q);
          }
        }
        STAMP(k, 4);
      }
      {
        float o[32];
        wgmma_fence();
#pragma unroll
        for (int kk = 0; kk < 10; ++kk) mma_rs_n64(o, ea[kk][0], ea[kk][1], ea[kk][2], ea[kk][3], bdesc(sb + OFF_B, 96, kk), kk > 0);
        wgmma_commit();
        wgmma_wait<0>();
        fence_regs<32>(o);
        STAMP(k, 5);
        if (live) {
          if constexpr (ROLE == 0) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              const float* a = o + 8 * i;
              st_v4(gsl + 128 * (6 + i), pack_bf16(a[0], a[1]), pack_bf16(a[2], a[3]), pack_bf16(a[4], a[5]), pack_bf16(a[6], a[7]));
            }
          } else {
#pragma unroll
            for (int J = 0; J < 2; ++J) store_h2(himg, gv[6 + 2 * J], gv[7 + 2 * J], o + 16 * J, row0, 32 * (3 + J) + 8 * q);
          }
        }
      }
      if constexpr (ROLE == 1) {                                         // every thread's G^T loads of token k have returned
        named_bar(1 + wg, 128);
        if (wt == 0) asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;" :: "l"(c + 3 + wg) : "memory");
      }
      STAMP(k, 6);
    }
    named_bar(1 + wg, 128);
    if (wt == 0) {
      red_release_add(rdy, 1u);                                // the last token's G^T / H^T
      if constexpr (ROLE == 1) {                                         // g has stopped polling fre_g and released all its G^T
        asm volatile("st.relaxed.gpu.global.u32 [%0], 0;" :: "l"(c + wg) : "memory");
        asm volatile("st.relaxed.gpu.global.u32 [%0], 0;" :: "l"(c + 3 + wg) : "memory");
      }
    }
  };
  if (role == 0) {
    gu_body(std::integral_constant<int, 0>{});
  } else if (role == 1) {
    gu_body(std::integral_constant<int, 1>{});
  } else {
    // ============ role y: T = P2^T H (A = P2^T registers, B = H^T image bulk-copied into SMEM), Y' = T Q2' ============
    int nxt = 0;                                               // tid 0: next token whose H^T to copy in
    auto h_ready = [&](int kq) {
      return ld_acquire(c + 6) > (unsigned)kq && ld_acquire(c + 7) > (unsigned)kq && ld_acquire(c + 8) > (unsigned)kq;
    };
    auto issue_h = [&](int kq) {
      fence_proxy_async_global();
      const int b = kq % NB;
      mbar_expect_tx(bar_full + 8 * b, TILE);
#if KA_HCH == 0
      // H^T image as a plain 2D tensor [rows of 128 B] (no swizzle: the image is already swizzled), 2 boxes of 200 rows
      const int hrow = (grp * NSH + kq % NSH) * 400;
      tma_load_2d(db0 + b * TILE, &tmH, bar_full + 8 * b, 0, hrow);
      tma_load_2d(db0 + b * TILE + 25600, &tmH, bar_full + 8 * b, 0, hrow + 200);
#else
      const uint8_t* src = ringh + (size_t)(grp * NSH + kq % NSH) * TILE;
#pragma unroll
      for (int i = 0; i < KA_HCH; ++i)
        bulk_g2s(db0 + b * TILE + i * (TILE / KA_HCH), src + i * (TILE / KA_HCH), TILE / KA_HCH, bar_full + 8 * b);
#endif
    };
    auto try_issue = [&](int k) {                              // non-blocking: copy in what is ready and has a free buffer
      while (nxt < n_my && nxt <= k + NB - 1 && (nxt < NB || mbar_try(bar_free + 8 * (nxt % NB), ((nxt / NB) - 1) & 1)) &&
             h_ready(nxt)) { issue_h(nxt); ++nxt; if (!KA_STICKY) atomicOr(err, 1 << 18); }
    };
    if (tid == 0) try_issue(0);
    __syncwarp();          // TMA / bulk copies issued by one lane while its warp-mates spin in a wait never completed
    uint32_t pa[10][4];
#pragma unroll
    for (int kk = 0; kk < 10; ++kk) {
      const uint4 v = p2frag[((wg * 10 + kk) * 4 + w) * 32 + l];
      pa[kk][0] = v.x; pa[kk][1] = v.y; pa[kk][2] = v.z; pa[kk][3] = v.w;
    }
    const float inv_s = 1.0f / sp[0];
    mbar_wait_c(bar_q, 0, err, 128);
    stagger(wg);
    for (int k = 0; k < n_my; ++k) {
      const int t = grp + k * G, b = k % NB;
      STAMP(k, 0);
      if (tid == 0 && nxt <= k) {                              // blocking: token k must be on its way
        if (k >= NB) mbar_wait_c(bar_free + 8 * b, ((k / NB) - 1) & 1, err, 256);
        poll_ge_c(c + 6, (unsigned)(k + 1), err, 8192); poll_ge_c(c + 7, (unsigned)(k + 1), err, 8192); poll_ge_c(c + 8, (unsigned)(k + 1), err, 8192);
        if (!KA_STICKY) atomicOr(err, 1 << 16);
        issue_h(k); nxt = k + 1;
        if (!KA_STICKY) atomicOr(err, 1 << 17);
      }
      __syncwarp();
      mbar_wait_c(bar_full + 8 * b, (k / NB) & 1, err, 512);
      if (tid == 0) { fence_proxy_async_global(); red_release_add(c + 9, 1u); }   // H^T(k) is in SMEM: ring slot free
      __syncwarp();
      if (!KA_STICKY && prof != nullptr && grp == 0 && k == 0) {   // diagnosis: dump the H^T buffer as seen in SMEM
        uint4* dd = reinterpret_cast<uint4*>(prof + 9 * 256 * 8);
        for (int i = tid; i < TILE / 16; i += nthr) {
          uint4 v;
          asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(db0 + b * TILE + 16 * i));
          dd[i] = v;
        }
      }
      STAMP(k, 1);
      chain_wait(k);
      uint32_t ta[10][4];
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {                         // S3 in two N halves (register budget, see S1)
        float e[40];
        wgmma_fence();
#pragma unroll
        for (int kk = 0; kk < 10; ++kk) mma_rs_n80(e, pa[kk][0], pa[kk][1], pa[kk][2], pa[kk][3], bdesc(db0 + b * TILE, 80 * hf, kk), kk > 0);
        wgmma_commit();
        if (tid == 0) try_issue(k);
        __syncwarp();
        wgmma_wait<0>();
        fence_regs<40>(e);
#pragma unroll
        for (int i = 0; i < 5; ++i) {
          ta[5 * hf + i][0] = pack_bf16(e[8 * i], e[8 * i + 1]); ta[5 * hf + i][1] = pack_bf16(e[8 * i + 2], e[8 * i + 3]);
          ta[5 * hf + i][2] = pack_bf16(e[8 * i + 4], e[8 * i + 5]); ta[5 * hf + i][3] = pack_bf16(e[8 * i + 6], e[8 * i + 7]);
        }
      }
      mbar_arrive(bar_free + 8 * b);
      chain_arrive(k);
      STAMP(k, 2);
      {
        float o[48];
        wgmma_fence();
#pragma unroll
        for (int kk = 0; kk < 10; ++kk) mma_rs_n96(o, ta[kk][0], ta[kk][1], ta[kk][2], ta[kk][3], bdesc(sb + OFF_B, 0, kk), kk > 0);
        wgmma_commit();
        if (tid == 0) try_issue(k);
      __syncwarp();
        wgmma_wait<0>();
        fence_regs<48>(o);
        STAMP(k, 3);
        out_fp8<3>(h8, o, t, row0, q, 0, inv_s);
        STAMP(k, 4);
      }
      {
        float o[32];
        wgmma_fence();
#pragma unroll
        for (int kk = 0; kk < 10; ++kk) mma_rs_n64(o, ta[kk][0], ta[kk][1], ta[kk][2], ta[kk][3], bdesc(sb + OFF_B, 96, kk), kk > 0);
        wgmma_commit();
        if (tid == 0) try_issue(k);
      __syncwarp();
        wgmma_wait<0>();
        fence_regs<32>(o);
        STAMP(k, 5);
        out_fp8<2>(h8, o, t, row0, q, 3, inv_s);
      }
      STAMP(k, 6);
    }
    if (tid == 0) {                                            // the group's last y CTA to finish resets for the next launch
      unsigned old;
      asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(c + 10) : "memory");
      if (old == (unsigned)(nyc - 1)) {
#pragma unroll
        for (int i = 6; i < 11; ++i) asm volatile("st.relaxed.gpu.global.u32 [%0], 0;" :: "l"(c + i) : "memory");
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


void ka5_run(torch::Tensor gu, torch::Tensor h8, torch::Tensor s, torch::Tensor q1tp, torch::Tensor q1frag,
             torch::Tensor p1t, torch::Tensor p2frag, torch::Tensor q2pt, torch::Tensor ringg, torch::Tensor ringh,
             torch::Tensor cnt, torch::Tensor err, torch::Tensor prof, int64_t ngrp, int64_t coop, int64_t split) {
  const at::cuda::CUDAGuard guard(gu.device());
  const int64_t M = h8.size(0);
  TORCH_CHECK(gu.is_cuda() && gu.scalar_type() == at::kBFloat16 && gu.is_contiguous() && gu.dim() == 2 &&
              gu.size(0) == M && gu.size(1) == 2 * NTOK, "gu");
  TORCH_CHECK(h8.is_cuda() && h8.is_contiguous() && h8.dim() == 2 && h8.size(1) == NTOK && h8.element_size() == 1, "h8");
  TORCH_CHECK(s.is_cuda() && s.scalar_type() == at::kFloat && s.numel() == 1, "s");
  TORCH_CHECK(M >= 1 && M * 2 * D < (1ll << 31), "M out of range");
  TORCH_CHECK(((uintptr_t)gu.data_ptr() % 16) == 0 && ((uintptr_t)h8.data_ptr() % 16) == 0, "alignment");
  for (auto* tp : {&q1tp, &q1frag, &p1t, &p2frag, &q2pt, &ringg, &ringh, &cnt, &err})
    TORCH_CHECK(tp->is_cuda() && tp->is_contiguous() && ((uintptr_t)tp->data_ptr() % 16) == 0, "aux tensor");
  TORCH_CHECK(q1tp.numel() == 192 * D && q1frag.numel() == 192 * D && p1t.numel() == NTOK && p2frag.numel() == 192 * D &&
              q2pt.numel() == NTOK && q1tp.element_size() == 2 && p1t.element_size() == 2 && q2pt.element_size() == 2 &&
              q1frag.element_size() == 2 && p2frag.element_size() == 2, "factor sizes");
  TORCH_CHECK(ringg.numel() * ringg.element_size() >= (int64_t)NGRP_MAX * NSG * RING_G * 16, "ringg size");
  TORCH_CHECK(ringh.numel() * ringh.element_size() >= (int64_t)NGRP_MAX * NSH * TILE, "ringh size");
  TORCH_CHECK(cnt.numel() >= NGRP_MAX * NCNT && cnt.element_size() == 4 && err.numel() >= 1, "cnt / err");
  TORCH_CHECK(ngrp >= 1 && ngrp <= NGRP_MAX && (split == 0 || (split == 1 && 9 * ngrp <= 132)), "ngrp / split");
  const int G = (int)std::min<int64_t>(ngrp, M);
  const uint64_t xr = (uint64_t)M * 2 * D;
  CUtensorMap tmXa = make_map(gu.data_ptr(), xr, D, D * 2, 64, 160, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tmXc = make_map(gu.data_ptr(), xr, D, D * 2, 32, 160, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tmP1a = make_map(p1t.data_ptr(), D, D, D * 2, 64, 160, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tmP1c = make_map(p1t.data_ptr(), D, D, D * 2, 32, 160, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tmQ2a = make_map(q2pt.data_ptr(), D, D, D * 2, 64, 160, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tmQ2c = make_map(q2pt.data_ptr(), D, D, D * 2, 32, 160, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tmQ1a = make_map(q1tp.data_ptr(), 192, D, D * 2, 64, 192, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tmQ1c = make_map(q1tp.data_ptr(), 192, D, D * 2, 32, 192, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tmH = make_map(ringh.data_ptr(), (uint64_t)NGRP_MAX * NSH * 400, 64, 128, 64, 200, CU_TENSOR_MAP_SWIZZLE_NONE);
  static bool attr = false;
  if (!attr) {
    TORCH_CHECK(cudaFuncSetAttribute(ka5k, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_ALLOC) == cudaSuccess, "smem attr");
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((split ? 9 : 3) * G); cfg.blockDim = dim3(split ? 128 : 384); cfg.dynamicSmemBytes = SMEM_ALLOC;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at_[1];
  at_[0].id = cudaLaunchAttributeCooperative; at_[0].val.cooperative = 1;
  cfg.attrs = at_; cfg.numAttrs = coop ? 1 : 0;
  cudaError_t e = cudaLaunchKernelEx(&cfg, ka5k, tmXa, tmXc, tmP1a, tmP1c, tmQ2a, tmQ2c, tmQ1a, tmQ1c, tmH,
                                     (const uint4*)q1frag.data_ptr(), (const uint4*)p2frag.data_ptr(), (uint4*)ringg.data_ptr(),
                                     (uint8_t*)ringh.data_ptr(), (unsigned*)cnt.data_ptr(), (int*)err.data_ptr(),
                                     (uint8_t*)h8.data_ptr(), (const float*)s.data_ptr(), (int)M,
                                     prof.numel() >= 9 * 256 * 8 ? (long long*)prof.data_ptr() : (long long*)nullptr, (int)split);
  TORCH_CHECK(e == cudaSuccess, "ka5 launch failed: ", cudaGetErrorString(e));
}
"""

CPP = ("void ka5_run(torch::Tensor gu, torch::Tensor h8, torch::Tensor s, torch::Tensor q1tp, torch::Tensor q1frag, "
       "torch::Tensor p1t, torch::Tensor p2frag, torch::Tensor q2pt, torch::Tensor ringg, torch::Tensor ringh, "
       "torch::Tensor cnt, torch::Tensor err, torch::Tensor prof, int64_t ngrp, int64_t coop, int64_t split);")

_ext = {}


def ext():
    silu = int(os.environ.get("KA_SILU", "0"))   # 0: FP32 ex2 + rcp SiLU (default); 1: old BF16 tanh
    assert silu in (0, 1)
    sticky = int(os.environ.get("KA_STICKY", "1"))           # 0 (diagnosis): every timed-out wait sets its own code
    hch = int(os.environ.get("KA_HCH", "0"))   # 0: H^T image by 2 TMA tensor loads; n > 0: n bulk copies
    assert hch in (0, 1, 2, 4, 5, 8, 10, 16, 20, 25)
    stag = int(os.environ.get("KA_STAG", "0"))
    chain = int(os.environ.get("KA_CHAIN", "0"))   # experiment (1393.6 vs 980.2 us at M = 8192, job 2948): keep 0
    tag = f"_s{'e' if silu == 0 else silu}_g{NSG}_h{NSH}" + ("" if sticky else "_ns") + ("" if hch == 0 else f"_c{hch}") + (f"_t{stag}" if stag else "") + ("_ch" if chain else "")
    if tag not in _ext:
        bd = BUILD + tag
        os.makedirs(bd, exist_ok=True)
        src = (SRC.replace("__WRAPPERS__", WRAPPERS).replace("__NSG__", str(NSG)).replace("__NSH__", str(NSH))
               .replace("__NGRP__", str(NGRP)))
        _ext[tag] = load_inline(name="ka_r5" + tag, cpp_sources=[CPP], cuda_sources=[src], functions=["ka5_run"],
                                build_directory=bd, verbose=False,
                                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20",
                                                   "-lineinfo", "-Xptxas=-v", f"-DKA_SILU={silu}", f"-DKA_STICKY={sticky}", f"-DKA_HCH={hch}", f"-DKA_STAG={stag}", f"-DKA_CHAIN={chain}"])
    return _ext[tag]


def setup(key, variant):
    assert key == "32B", "kronecker_a_r5 is the 32B (160 x 160) kernel"
    P1, Q1 = CM.haar(D, 1), CM.haar(D, 2)
    P2, Q2 = CM.haar(D, 3), CM.haar(D, 4)
    bf, dev = torch.bfloat16, CM.DEV
    st = dict(U=("kron", [P1, Q1]), V=("kron", [P2, Q2]), per_token=True, key=key)
    q1tp = torch.zeros(192, D, device=dev, dtype=bf); q1tp[:D] = Q1.T.to(bf)
    p2tp = torch.zeros(192, D, device=dev, dtype=bf); p2tp[:D, out_perm().to(dev)] = P2.T.to(bf)   # k order of the H^T image
    st["q1tp"] = q1tp                                                   # u S1 A (SMEM, K-major)
    st["q1frag"] = frag_a(q1tp)                                         # g S1 A (registers)
    st["p1t"] = P1.T.contiguous().to(bf)                                # S2 B (K-major): P1^T [r'][r]
    st["p2frag"] = frag_a(p2tp)                                         # y S3 A (registers)
    st["q2pt"] = Q2[:, out_perm().to(dev)].T.contiguous().to(bf)       # y S4 B: Q2'^T
    st["ringg"] = torch.zeros(NGRP * NSG * RING_G * 4, device=dev, dtype=torch.int32)
    st["ringh"] = torch.zeros(NGRP * NSH * TILE, device=dev, dtype=torch.uint8)
    st["cnt"] = torch.zeros(NGRP * NCNT, device=dev, dtype=torch.int32)
    st["err"] = torch.zeros(1, device=dev, dtype=torch.int32)
    st["ngrp"] = int(os.environ.get("KA_NGRP", str(NGRP)))
    st["coop"] = int(os.environ.get("KA_COOP", "1"))
    st["split_max"] = int(os.environ.get("KA_SPLIT_MAX", "14"))       # decode: 9 one-warpgroup CTAs per group up to this M
    st["ngrp_split"] = 14                                               # 9 x 14 = 126 SMs
    st["prof"] = torch.zeros(1, device=dev, dtype=torch.int64)     # development: 9 * 256 * 8 int64 enables stamps
    return st


def run(st, gu, h8, s):
    split = 1 if gu.shape[0] <= st["split_max"] else 0
    ext().ka5_run(gu, h8, s, st["q1tp"], st["q1frag"], st["p1t"], st["p2frag"], st["q2pt"], st["ringg"], st["ringh"],
                  st["cnt"], st["err"], st["prof"], st["ngrp_split"] if split else st["ngrp"], st["coop"], split)

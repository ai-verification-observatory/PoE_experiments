// bfp8_hadamard_b: block-scaled FP8 port (README.md, 2026-11-04) of hadamard_b_kernel.cu v7 (ex2 SiLU, tag ex2final).
// Fused un-rotate (U) -> SiLU * up -> rotate (V) -> 1 x 128 block FP8 for U = V = a normalised Hadamard matrix.
// Changes against v7: the output stage of phase 3 (per-128-group amax over the warp, dynamic scale, quantisation by the
// reciprocal, token-major FP32 scale store at hs[g * ld + t], bounds-predicated); kernel signatures (hs, ld, extent
// instead of the static scale); compile-time switches that were off (tanh SiLU, bf16x2 SiLU, BST, P3R, LDEF/STCS,
// K8T) and the profiling modes / debug dump removed, so every compiled path is reachable from run().
// The token (n = NSLAB * 512) is viewed as NSLAB slabs of 512 = [32 rows r = (a, p_hi)][16 cols c = p_lo].
//   phase 1: per slab of gate and of up: H512 = H2 (x) H16 (x) H16: an H16 tensor-core step on c, an exact FP32
//            butterfly on a, an H16 tensor-core step on p_hi (mma.sync m16n8k16 BF16, FP32 accumulate)
//   phase 2: per 16 positions (8 positions x a in {0,1}): cross-slab mixing (8B: H24 = H12 (x) H2; 32B: H100 through its
//            Paley II structure, a 50 x 50 conference-matrix GEMM plus a 2 x 2 term), SiLU * up, the V cross-slab mixing
//   phase 3: per slab: H512 again (H16 step on p_hi, butterfly on a, H16 step on c); a slab is 4 groups of 128 output
//            channels (rows 8k .. 8k + 7); per group: warp amax (redux.sync), scale, FP8, store h and the group scale
// Kernels:
//   hb_persist (large M): one CTA per SM slot loops over tokens; NBUF token buffers in shared memory, refilled by TMA
//              (the up half after phase 2, the gate half after phase 3) while the other buffer is processed.
//   (hb_kernel with CS = 1, one CTA per token in place, exists only as template code: not instantiated.)
//   hb_kernel, CS > 1 (small M): a thread-block cluster of CS CTAs per token; phase 1 is split by slab, phase 2 by
//              positions, phase 3 by slab; the two all-to-all exchanges are DSMEM bulk copies (cp.async.bulk
//              shared::cluster) that complete bytes on the receiver's mbarrier (no cluster barriers on the path).
// Loads: one TMA bulk copy (1 KB) per slab, each with its own mbarrier. Intermediates live in shared memory (BF16,
// swizzled for conflict-free ldmatrix / stmatrix).
#include <torch/types.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <algorithm>

namespace hb {

#ifndef HB_DEBUG
#define HB_DEBUG 0
#endif
__device__ unsigned int g_hb_err = 0;          // bit 0: mbarrier wait timed out; other bits: debug address checks
extern __shared__ __align__(1024) uint8_t hb_smem[];

__device__ __forceinline__ uint32_t s2u(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
// debug builds: every shared-memory access is checked against the dynamic shared-memory window and its alignment;
// a bad address sets a flag and the access is skipped (never a device fault)
__device__ __forceinline__ bool sok(uint32_t addr, uint32_t bytes, uint32_t align, uint32_t code) {
  if constexpr (!HB_DEBUG) return true;
  uint32_t sz;
  asm volatile("mov.u32 %0, %%dynamic_smem_size;\n" : "=r"(sz));
  const uint32_t lo = s2u(hb_smem);
  if (addr < lo || addr + bytes > lo + sz || (addr & (align - 1)) != 0) { atomicOr(&g_hb_err, code); return false; }
  return true;
}

__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ float bf_lo(uint32_t x) { return __uint_as_float(x << 16); }
__device__ __forceinline__ float bf_hi(uint32_t x) { return __uint_as_float(x & 0xFFFF0000u); }
// -bf_lo / -bf_hi as one integer instruction each (sign flip folded in) instead of unpack + FADD negation (v7 HB_NEGI)
__device__ __forceinline__ float nbf_lo(uint32_t x) {
  uint32_t r;
  asm("mad.lo.u32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(x), "n"(65536), "n"(0x80000000u));   // (x << 16) ^ sign
  return __uint_as_float(r);
}
__device__ __forceinline__ float nbf_hi(uint32_t x) {
  uint32_t r;
  asm("lop3.b32 %0, %1, %2, %3, 0x6A;\n" : "=r"(r) : "r"(x), "n"(0xFFFF0000u), "n"(0x80000000u));  // (a & b) ^ c
  return __uint_as_float(r);
}
// BFLY (v7 HB_BFLY16 = 2: 32B only): the exact-in-FP32 H2 butterflies of phases 1 and 3 done after the BF16 packing, in
// bf16x2 arithmetic (round to nearest; one extra BF16 rounding, half the instructions). HB_BFLY16 bit 0: 8B, bit 1: 32B.
#ifndef HB_BFLY16
#define HB_BFLY16 2
#endif
template <int NSLAB> constexpr bool bfly16() { return ((HB_BFLY16 >> (NSLAB == 50 ? 1 : 0)) & 1) != 0; }
__device__ __forceinline__ uint32_t bf2_add(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("add.rn.bf16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
__device__ __forceinline__ uint32_t bf2_sub(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("sub.rn.bf16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b));
  return r;
}

__device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// mixing GEMM step ks of KS (v7 with HB_K8T = 0: every step is m16n8k16)
template <int KS>
__device__ __forceinline__ void mmix(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, int) {
  mma(d, a, b0, b1);
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t (&r)[4], uint32_t addr) {
  if (!sok(addr, 16, 16, 2)) { r[0] = r[1] = r[2] = r[3] = 0u; return; }
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void stsm_x4_t(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  if (!sok(addr, 16, 16, 4)) return;
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n"
               :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
__device__ __forceinline__ void stsm_x2_t(uint32_t addr, uint32_t r0, uint32_t r1) {
  if (!sok(addr, 16, 16, 4)) return;
  asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1,%2};\n" :: "r"(addr), "r"(r0), "r"(r1) : "memory");
}
__device__ __forceinline__ void lds64(uint32_t& a, uint32_t& b, uint32_t addr) {
  if (!sok(addr, 8, 8, 8)) { a = b = 0u; return; }
  asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];\n" : "=r"(a), "=r"(b) : "r"(addr));
}
__device__ __forceinline__ uint4 lds128(uint32_t addr) {
  uint4 v;
  if (!sok(addr, 16, 16, 8)) return make_uint4(0u, 0u, 0u, 0u);
  asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr));
  return v;
}
__device__ __forceinline__ uint32_t fp8x4(float v0, float v1, float v2, float v3) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(lo) : "f"(v1), "f"(v0));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(hi) : "f"(v3), "f"(v2));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ void zero4(float (&c)[4]) { c[0] = c[1] = c[2] = c[3] = 0.f; }

// SiLU in FP32 exactly as baseline v2 (baseline_kernel.cu: ex2.approx.ftz + rcp.approx.ftz, inline PTX, no range
// guards; r1 used __expf / __fdividef, whose non-ftz range guards cost ~5 extra instructions per element):
//   from the unnormalised phase-2 outputs cg = sqrt(N) g, cu = sqrt(N) u:  sigmoid(g) = rcp(1 + ex2(cg * ce)),
//   ce = -log2(e) / sqrt(N);  h' = cg * sigmoid(g) * cu = N h  (the factor N, and N^(1/2) of the unnormalised V, end up
//   in C6 = N^(3/2) y and are divided out by the dynamic group scale, see p3_unit).
__device__ __forceinline__ float ex2_approx(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float rcp_approx(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
// silu_pre(cg) = cg * sigmoid(g) once the gate GEMM is done (overlapping the up GEMM), then * cu
__device__ __forceinline__ float silu_pre(float cg, float ce) { return cg * rcp_approx(1.0f + ex2_approx(cg * ce)); }
__device__ __forceinline__ float silu_mul(float cg, float cu, float ce) { return silu_pre(cg, ce) * cu; }

// mbarrier + TMA bulk copy
__device__ __forceinline__ void mbar_init(uint32_t addr, uint32_t count) {
  if (!sok(addr, 8, 8, 16)) return;
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(addr), "r"(count) : "memory");
}
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void fence_mbar_init() { asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
__device__ __forceinline__ void mbar_expect_tx(uint32_t addr, uint32_t bytes) {
  if (!sok(addr, 8, 8, 16)) return;
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(addr), "r"(bytes) : "memory");
}
__device__ __forceinline__ void tma_load_1d(uint32_t dst, const void* src, uint32_t bytes, uint32_t mbar) {
  if (!sok(dst, bytes, 16, 32) || !sok(mbar, 8, 8, 32) || (HB_DEBUG && ((reinterpret_cast<uintptr_t>(src) & 15) || (bytes & 15)))) {
    if (HB_DEBUG) atomicOr(&g_hb_err, 32u);
    return;
  }
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(mbar) : "memory");
}
// token data load of the persistent kernel (1 KB slab-vector)
__device__ __forceinline__ void tma_load_tok(uint32_t dst, const void* src, uint32_t mbar) {
  tma_load_1d(dst, src, 1024, mbar);
}
__device__ __forceinline__ void st_out32(uint8_t* p, uint32_t v) { *reinterpret_cast<uint32_t*>(p) = v; }
__device__ __forceinline__ bool mbar_try(uint32_t addr, uint32_t parity) {
  uint32_t ok;
  if (!sok(addr, 8, 8, 16)) return true;
  asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(addr), "r"(parity) : "memory");
  return ok != 0;
}
// bounded spin: a lost arrival sets an error flag and the kernel carries on (wrong output, no hang, no fault).
// Bounds (slow path only, after the first failed try): 2^22 polls, or 2 s of %globaltimer, or the error flag already set
// by any thread of the grid (then every later wait gives up at once instead of running its own full bound: under the
// sanitizer gate's memcheck a suppressed access made each bounded wait take minutes, 2026-11-04).
__device__ __forceinline__ uint64_t gtimer() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;\n" : "=l"(t)); return t; }
__device__ __forceinline__ void mbar_wait(uint32_t addr, uint32_t parity) {
  if (mbar_try(addr, parity)) return;
  const uint64_t t0 = gtimer();
  uint32_t n = 0;
  while (!mbar_try(addr, parity)) {
    if ((++n & 255u) == 0u) {
      if ((*(volatile unsigned int*)&g_hb_err & 1u) != 0u) return;
      if (n > (1u << 22) || gtimer() - t0 > 2000000000ull) { atomicOr(&g_hb_err, 1u); return; }
    }
  }
}

// clusters / distributed shared memory
__device__ __forceinline__ int cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r));
  return (int)r;
}
// DSMEM bulk copy (local shared::cta -> remote shared::cluster), completes bytes on the remote mbarrier
__device__ __forceinline__ void bulk_s2c(uint32_t dst, uint32_t src, uint32_t bytes, uint32_t mbar) {
  asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               :: "r"(dst), "r"(src), "r"(bytes), "r"(mbar) : "memory");
}
__device__ __forceinline__ int cluster_ncta() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_nctarank;\n" : "=r"(r));
  return (int)r;
}
// bulk copy of `bytes` from local src to the same-layout local offset dst / mbarrier mbar of CTA `rank` in the cluster
__device__ __forceinline__ void bulk_to(uint32_t dst, int rank, uint32_t src, uint32_t bytes, uint32_t mbar) {
  if (!sok(dst, bytes, 16, 128) || !sok(mbar, 8, 8, 128) || !sok(src, bytes, 16, 128)) return;
  if (HB_DEBUG && (rank < 0 || rank >= cluster_ncta() || (bytes & 15))) { atomicOr(&g_hb_err, 128u); return; }
  uint32_t rd, rm;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(rd) : "r"(dst), "r"(rank));
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(rm) : "r"(mbar), "r"(rank));
  bulk_s2c(rd, src, bytes, rm);
}
// plain arrival on a local mbarrier (release, CTA scope): publishes this thread's earlier shared-memory stores to the
// threads that complete their wait on the phase (used for the exchange chunks a CTA keeps for itself, see below)
__device__ __forceinline__ void mbar_arrive(uint32_t addr) {
  if (!sok(addr, 8, 8, 16)) return;
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(addr) : "memory");
}
// 16-byte shared-memory copy (generic proxy): the chunks of the all-to-all exchanges whose destination is this CTA itself.
// (r3 and earlier sent those through cp.async.bulk.shared::cluster.shared::cta to the CTA's own mapa address; the
// sanitizer gate's memcheck rejects a DSMEM bulk copy whose destination is not a remote CTA, 2026-11-04 13:15 UTC.)
__device__ __forceinline__ void sts128(uint32_t addr, uint4 v) {
  if (!sok(addr, 16, 16, 4)) return;
  asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" :: "r"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ void bulk_commit() { asm volatile("cp.async.bulk.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void bulk_wait_read0() { asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory"); }
// order of the chunks of one (slab, CTA) block: conflict-free stmatrix / ldmatrix with the padded block strides
__device__ __forceinline__ int swz(int lc) { return lc ^ ((lc >> 3) & 3); }
__device__ __forceinline__ void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cluster_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory"); }


// ---------------- wgmma (warpgroup MMA, A from registers, B from shared memory by descriptor) ----------------
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
__device__ __forceinline__ void wg_wait1() { asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); }
template <int N4> __device__ __forceinline__ void fence_f(float (&d)[N4][4]) {
#pragma unroll
  for (int i = 0; i < N4; ++i)
#pragma unroll
    for (int e = 0; e < 4; ++e) asm volatile("" : "+f"(d[i][e]) :: "memory");
}
template <int K> __device__ __forceinline__ void fence_r(uint32_t (&a)[K][4]) {
#pragma unroll
  for (int i = 0; i < K; ++i)
#pragma unroll
    for (int e = 0; e < 4; ++e) asm volatile("" : "+r"(a[i][e]) :: "memory");
}
// no-swizzle K-major descriptor: LBO = distance of K-adjacent core matrices, SBO = distance of N-adjacent ones
__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {
  return (uint64_t)((saddr & 0x3FFFFu) >> 4) | ((uint64_t)(lbo >> 4) << 16) | ((uint64_t)(sbo >> 4) << 32);
}
template <int NT> struct Wg;
template <> struct Wg<3> {   // m64n24k16
  static __device__ __forceinline__ void mma(float (&d)[3][4], const uint32_t (&a)[4], uint64_t desc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %17, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, p, 1, 1, 0;\n}\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]),
                   "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
  }
};
template <> struct Wg<7> {   // m64n56k16
  static __device__ __forceinline__ void mma(float (&d)[7][4], const uint32_t (&a)[4], uint64_t desc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %33, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27}, "
                 "{%28,%29,%30,%31}, %32, p, 1, 1, 0;\n}\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]),
                   "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]),
                   "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]),
                   "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
                   "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
  }
};

// physical 16-byte chunk of logical chunk (row r in [0,32), half h in {0,1}) in slab q (64 chunks of 16 B per slab):
// conflict-free for 8 rows of one slab and for 8 slabs of one chunk
__device__ __forceinline__ int phys(int q, int r, int h) { return (2 * r + h) ^ ((r >> 2) & 1) ^ (q & 7); }

// fragment table in shared memory: row of NREGP uint32 per lane (NREGP / 4 odd: conflict-free LDS.128)
template <int OFF, int CNT>
__device__ __forceinline__ void load_tab(uint32_t* dst, uint32_t tl) {
  static_assert(OFF % 4 == 0 && CNT % 4 == 0, "aligned");
#pragma unroll
  for (int i = 0; i < CNT / 4; ++i) {
    const uint4 v = lds128(tl + (OFF + 4 * i) * 4);
    dst[4 * i] = v.x; dst[4 * i + 1] = v.y; dst[4 * i + 2] = v.z; dst[4 * i + 3] = v.w;
  }
}
// the same from global memory (read-only path), row = this lane's table row
template <int OFF, int CNT>
__device__ __forceinline__ void load_tab_g(uint32_t* dst, const uint32_t* row) {
  static_assert(OFF % 4 == 0 && CNT % 4 == 0, "aligned");
#pragma unroll
  for (int i = 0; i < CNT / 4; ++i) {
    const uint4 v = __ldg(reinterpret_cast<const uint4*>(row + OFF + 4 * i));
    dst[4 * i] = v.x; dst[4 * i + 1] = v.y; dst[4 * i + 2] = v.z; dst[4 * i + 3] = v.w;
  }
}
constexpr int nregp(int nreg) { return ((nreg / 4) % 2 == 1) ? nreg : nreg + 4; }

// shared-memory layout (bytes). CS = 1: everything in place in STG (the token row). CS > 1: STG holds this CTA's
// phase-1 slabs and then OUT2 [out slab][this CTA's chunks] (phase-2 output); OB1 [slab][dest CTA][block] is the
// phase-1 outbox; P2 [slab-vector][this CTA's chunks] receives phase-1 output from all CTAs; P3 [this CTA's out slabs]
// [source CTA][block] receives phase-2 output. A (slab, CTA) block holds CH = 64 / CS chunks of 16 bytes.
template <int NSLAB, int CS, int TABB>
struct Lay {
  static constexpr int NSV = 2 * NSLAB;
  static constexpr int SV_PER = (NSV + CS - 1) / CS;
  static constexpr int SL_PER = (NSLAB + CS - 1) / CS;
  static constexpr int MT_PER = 32 / CS;
  static constexpr int CH = 64 / CS;                      // chunks of one (slab, CTA) block
  static constexpr int RS = CH + 1;                       // odd chunk stride of P2 / OUT2 rows: conflict-free
  static constexpr int BS = CS == 16 ? 5 : CS == 8 ? 9 : CS == 4 ? 18 : CH;   // block stride in OB1 and P3 (chunks)
  static constexpr int STG = 0;                           // CS > 1: this CTA's input slabs, then the phase-2 outbox OUT2
  static constexpr int STG_B = SV_PER * 1024, OUT2_B = CS == 1 ? 0 : NSLAB * RS * 16;
  static constexpr int OUT2 = STG;
  static constexpr int OB1 = STG + (STG_B > OUT2_B ? STG_B : OUT2_B);   // phase-1 outbox [slab][dest][block]
  static constexpr int P2 = OB1 + (CS == 1 ? 0 : SV_PER * CS * BS * 16);
  static constexpr int P3 = P2 + (CS == 1 ? 0 : NSV * RS * 16);         // [out slab][source CTA][block]
  static constexpr int HX = P3 + (CS == 1 ? 0 : SL_PER * CS * BS * 16);   // n-split h exchange: 4 x 2 KB
  static constexpr int ZERO = HX + (CS == 1 ? 0 : 4 * 2048);
  static constexpr int DUMMY = ZERO + 128;
  static constexpr int TAB = DUMMY + 128;
  static constexpr int MBAR = TAB + TABB;
  static constexpr int BAR_TAB = MBAR + SV_PER * 8, BAR_P2 = BAR_TAB + 8, BAR_P3 = BAR_P2 + 8;
  static constexpr int TOTAL = BAR_P3 + 8;
};

// ---------------- phase 1 unit: NB slab-vectors, H512, result written back in place (swizzled) ----------------
template <int NSLAB, int CS, int NB>
__device__ __forceinline__ void p1_unit(uint32_t stg, uint32_t mb, uint32_t p2, uint32_t bar2, const int (&li)[NB], int lo1,
                                        const uint32_t (&A1)[4], const uint32_t (&B16)[2][2], int lane, uint32_t par = 0,
                                        uint32_t ob1 = 0, bool wt = true, int rank = 0) {
  using L = Lay<NSLAB, CS, 0>;
  const int g = lane >> 2, t = lane & 3, j = lane >> 3, i = lane & 7;
  uint32_t X[NB][4][2];
#pragma unroll
  for (int b = 0; b < NB; ++b) {
    if (wt) mbar_wait(mb + li[b] * 8, par);
    const uint32_t base = stg + li[b] * 1024;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) lds64(X[b][nt][0], X[b][nt][1], base + (g + 8 * nt) * 32 + t * 8);
  }
  float C1[NB][4][4];                       // [m = c'][n = r]: H16 on c
#pragma unroll
  for (int b = 0; b < NB; ++b)
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) { zero4(C1[b][nt]); mma(C1[b][nt], A1, X[b][nt][0], X[b][nt][1]); }
  float C2[NB][4][4];                       // H16 on p_hi, separately for a' = 0, 1
  if constexpr (bfly16<NSLAB>()) {
#pragma unroll
  for (int b = 0; b < NB; ++b) {            // pack, then H2 on a (bit 4 of r = bit 1 of the n-tile index) in bf16x2
    uint32_t P[4][2];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      P[nt][0] = pack_bf16(C1[b][nt][0], C1[b][nt][1]); P[nt][1] = pack_bf16(C1[b][nt][2], C1[b][nt][3]);
    }
#pragma unroll
    for (int a = 0; a < 2; ++a) {
      uint32_t A2[4];
#pragma unroll
      for (int q = 0; q < 4; ++q)
        A2[q] = a == 0 ? bf2_add(P[q >> 1][q & 1], P[2 + (q >> 1)][q & 1]) : bf2_sub(P[q >> 1][q & 1], P[2 + (q >> 1)][q & 1]);
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) { zero4(C2[b][2 * a + nt]); mma(C2[b][2 * a + nt], A2, B16[nt][0], B16[nt][1]); }
    }
  }
  } else {
#pragma unroll
  for (int b = 0; b < NB; ++b)              // H2 on a (bit 4 of r = bit 1 of the n-tile index), exact in FP32
#pragma unroll
    for (int nt = 0; nt < 2; ++nt)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float x = C1[b][nt][e], y = C1[b][nt + 2][e];
        C1[b][nt][e] = x + y; C1[b][nt + 2][e] = x - y;
      }
#pragma unroll
  for (int b = 0; b < NB; ++b)
#pragma unroll
    for (int a = 0; a < 2; ++a) {
      const uint32_t A2[4] = {pack_bf16(C1[b][2 * a][0], C1[b][2 * a][1]), pack_bf16(C1[b][2 * a][2], C1[b][2 * a][3]),
                              pack_bf16(C1[b][2 * a + 1][0], C1[b][2 * a + 1][1]),
                              pack_bf16(C1[b][2 * a + 1][2], C1[b][2 * a + 1][3])};
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) { zero4(C2[b][2 * a + nt]); mma(C2[b][2 * a + nt], A2, B16[nt][0], B16[nt][1]); }
    }
  }
#pragma unroll
  for (int b = 0; b < NB; ++b) {
    const uint32_t base = stg + li[b] * 1024;
    const int sv = lo1 + li[b];
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int rr = 8 * (2 * q + (j >> 1)) + i, hh = j & 1;
      uint32_t addr;
      if constexpr (CS == 1) {
        addr = base + phys(sv, rr, hh) * 16;              // in place
      } else {                                            // outbox block of the CTA that owns these positions
        const int mt = 2 * (rr & 15) + hh, d = mt / L::MT_PER, lc = 2 * (mt % L::MT_PER) + (rr >> 4);
        addr = ob1 + ((li[b] * CS + d) * L::BS + swz(lc)) * 16;
      }
      stsm_x4_t(addr,
                pack_bf16(C2[b][2 * q][0], C2[b][2 * q][1]), pack_bf16(C2[b][2 * q][2], C2[b][2 * q][3]),
                pack_bf16(C2[b][2 * q + 1][0], C2[b][2 * q + 1][1]), pack_bf16(C2[b][2 * q + 1][2], C2[b][2 * q + 1][3]));
    }
  }
  if constexpr (CS > 1) {                   // one DSMEM bulk copy per remote destination CTA and slab-vector
    fence_proxy_async();
    __syncwarp();
    if (lane < CS && lane != rank) {
#pragma unroll
      for (int b = 0; b < NB; ++b) {
        const int sv = lo1 + li[b];
        bulk_to(p2 + sv * L::RS * 16, lane, ob1 + (li[b] * CS + lane) * L::BS * 16, L::CH * 16, bar2);
      }
      bulk_commit();
    }
    // the block destined for this CTA itself: lanes l < CH copy its chunk l (16 bytes) with plain shared-memory accesses
    // (the same source and destination ranges the bulk copy had); every thread arrives on bar2 once after phase 1
    if (lane < L::CH) {
#pragma unroll
      for (int b = 0; b < NB; ++b) {
        const int sv = lo1 + li[b];
        sts128(p2 + (sv * L::RS + lane) * 16, lds128(ob1 + ((li[b] * CS + rank) * L::BS + lane) * 16));
      }
    }
  }
}

// ---------------- phase 2 unit: MB m-tiles of 16 positions (8 positions x the 2 halves a = 0, 1) ----------------
template <int NSLAB, int KS, int NT, bool KTERM, int CS, int MB>
__device__ __forceinline__ void p2_unit(uint32_t sb, uint32_t p2, uint32_t out2, uint32_t p3, uint32_t bar3, uint32_t zb,
                                        uint32_t db, const int (&mt)[MB], const uint32_t (&Bm)[KS][NT][2], float ce,
                                        int lane) {
  using L = Lay<NSLAB, CS, 0>;
  const int j = lane >> 3, i = lane & 7;
  uint32_t Ag[MB][KS][4], Au[MB][KS][4];
#pragma unroll
  for (int b = 0; b < MB; ++b) {
    const int a = j & 1, rr = (mt[b] >> 1) + 16 * a, hh = mt[b] & 1, lc = 2 * (mt[b] % L::MT_PER) + a;
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int slab = 16 * ks + 8 * (j >> 1) + i;
      uint32_t ag, au;
      if constexpr (CS == 1) {
        const int pg = phys(slab, rr, hh), pu = phys(NSLAB + slab, rr, hh);
        ag = slab < NSLAB ? sb + slab * 1024 + pg * 16 : zb + (pg & 7) * 16;
        au = slab < NSLAB ? sb + (NSLAB + slab) * 1024 + pu * 16 : zb + (pu & 7) * 16;
      } else {
        const int og = slab * L::RS + swz(lc), ou = (NSLAB + slab) * L::RS + swz(lc);
        ag = slab < NSLAB ? p2 + og * 16 : zb + (og & 7) * 16;
        au = slab < NSLAB ? p2 + ou * 16 : zb + (ou & 7) * 16;
      }
      ldsm_x4_t(Ag[b][ks], ag);
      ldsm_x4_t(Au[b][ks], au);
    }
  }
  float Cg[MB][NT][4], Cu[MB][NT][4];
#pragma unroll
  for (int b = 0; b < MB; ++b)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      if constexpr (KTERM) {   // z @ (I50 (x) K (x) I256), K = [[0,-1],[1,0]]: out(a=0) += z(a=1), out(a=1) -= z(a=0)
        const int s = nt >> 1;
        const uint32_t pg = (nt & 1) ? Ag[b][s][3] : Ag[b][s][1], ng = (nt & 1) ? Ag[b][s][2] : Ag[b][s][0];
        const uint32_t pu = (nt & 1) ? Au[b][s][3] : Au[b][s][1], nu = (nt & 1) ? Au[b][s][2] : Au[b][s][0];
        Cg[b][nt][0] = bf_lo(pg); Cg[b][nt][1] = bf_hi(pg); Cg[b][nt][2] = nbf_lo(ng); Cg[b][nt][3] = nbf_hi(ng);
        Cu[b][nt][0] = bf_lo(pu); Cu[b][nt][1] = bf_hi(pu); Cu[b][nt][2] = nbf_lo(nu); Cu[b][nt][3] = nbf_hi(nu);
      } else {
        zero4(Cg[b][nt]); zero4(Cu[b][nt]);
      }
    }
#pragma unroll
  for (int ks = 0; ks < KS; ++ks)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
      for (int b = 0; b < MB; ++b) {
        mmix<KS>(Cg[b][nt], Ag[b][ks], Bm[ks][nt][0], Bm[ks][nt][1], ks);
        mmix<KS>(Cu[b][nt], Au[b][ks], Bm[ks][nt][0], Bm[ks][nt][1], ks);
      }
  uint32_t Ah[MB][KS][4];
  float Cy[MB][NT][4];
  float H[MB][NT][4];
#pragma unroll
  for (int b = 0; b < MB; ++b)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        H[b][nt][e] = silu_mul(Cg[b][nt][e], Cu[b][nt][e], ce);
      }
#pragma unroll
  for (int b = 0; b < MB; ++b)
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      Ah[b][ks][0] = pack_bf16(H[b][2 * ks][0], H[b][2 * ks][1]);
      Ah[b][ks][1] = pack_bf16(H[b][2 * ks][2], H[b][2 * ks][3]);
      if (2 * ks + 1 < NT) {
        Ah[b][ks][2] = pack_bf16(H[b][2 * ks + 1][0], H[b][2 * ks + 1][1]);
        Ah[b][ks][3] = pack_bf16(H[b][2 * ks + 1][2], H[b][2 * ks + 1][3]);
      } else {
        Ah[b][ks][2] = 0u; Ah[b][ks][3] = 0u;
      }
    }
#pragma unroll
  for (int b = 0; b < MB; ++b)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      if constexpr (KTERM) {   // h @ (I50 (x) K^T (x) I256): out(a=0) -= h(a=1), out(a=1) += h(a=0)
        Cy[b][nt][0] = -H[b][nt][2]; Cy[b][nt][1] = -H[b][nt][3]; Cy[b][nt][2] = H[b][nt][0]; Cy[b][nt][3] = H[b][nt][1];
      } else {
        zero4(Cy[b][nt]);
      }
    }
#pragma unroll
  for (int ks = 0; ks < KS; ++ks)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
      for (int b = 0; b < MB; ++b) mmix<KS>(Cy[b][nt], Ah[b][ks], Bm[ks][nt][0], Bm[ks][nt][1], ks);
#pragma unroll
  for (int b = 0; b < MB; ++b) {
    const int a = j & 1, rr = (mt[b] >> 1) + 16 * a, hh = mt[b] & 1, lc = 2 * (mt[b] % L::MT_PER) + a;
#pragma unroll
    for (int q = 0; q < (NT + 1) / 2; ++q) {
      const int js = 8 * (2 * q + (j >> 1)) + i;
      uint32_t addr;
      if constexpr (CS == 1) {
        const int p = phys(js, rr, hh);
        addr = js < NSLAB ? sb + js * 1024 + p * 16 : db + (p & 7) * 16;
      } else {
        const int o = js * L::RS + swz(lc);
        addr = js < NSLAB ? out2 + o * 16 : db + (o & 7) * 16;
      }
      if (2 * q + 1 < NT) {
        stsm_x4_t(addr, pack_bf16(Cy[b][2 * q][0], Cy[b][2 * q][1]), pack_bf16(Cy[b][2 * q][2], Cy[b][2 * q][3]),
                  pack_bf16(Cy[b][2 * q + 1][0], Cy[b][2 * q + 1][1]), pack_bf16(Cy[b][2 * q + 1][2], Cy[b][2 * q + 1][3]));
      } else {
        stsm_x2_t(addr, pack_bf16(Cy[b][2 * q][0], Cy[b][2 * q][1]), pack_bf16(Cy[b][2 * q][2], Cy[b][2 * q][3]));
      }
    }
  }
}


// ---------------- phase 2 unit, wgmma: the 4 warps of a warpgroup take 4 m-tiles (64 rows) ----------------
// wgmma B descriptors of the KS k-steps of the mixing matrix image at bimg (computed once per kernel)
template <int KS, int NT>
__device__ __forceinline__ void make_desc(uint64_t (&dsc)[KS], uint32_t bimg) {
  constexpr uint32_t LBO = NT * 128, KSTEP = 2 * NT * 128;   // K-adjacent core matrices NT*128 apart, N-adjacent 128
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) dsc[ks] = wg_desc(bimg + ks * KSTEP, LBO, 128);
}
template <int NSLAB, int KS, int NT, bool KTERM, int CS>
__device__ __forceinline__ void p2_wg(uint32_t sb, uint32_t p2, uint32_t out2, uint32_t p3, uint32_t bar3, uint32_t zb,
                                      uint32_t db, int mt, bool valid, const uint64_t (&dsc)[KS], float ce, int lane) {
  using L = Lay<NSLAB, CS, 0>;
  const int j = lane >> 3, i = lane & 7;
  const int a = j & 1, rr = (mt >> 1) + 16 * a, hh = mt & 1, lc = 2 * (mt % L::MT_PER) + a;
  uint32_t Ag[KS][4], Au[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    const int slab = 16 * ks + 8 * (j >> 1) + i;
    const bool real = valid && slab < NSLAB;
    uint32_t ag, au;
    if constexpr (CS == 1) {
      const int pg = phys(slab, rr, hh), pu = phys(NSLAB + slab, rr, hh);
      ag = real ? sb + slab * 1024 + pg * 16 : zb + (pg & 7) * 16;
      au = real ? sb + (NSLAB + slab) * 1024 + pu * 16 : zb + (pu & 7) * 16;
    } else {
      const int og = slab * L::RS + swz(lc), ou = (NSLAB + slab) * L::RS + swz(lc);
      ag = real ? p2 + og * 16 : zb + (og & 7) * 16;
      au = real ? p2 + ou * 16 : zb + (ou & 7) * 16;
    }
    ldsm_x4_t(Ag[ks], ag);
    ldsm_x4_t(Au[ks], au);
  }
  float Cg[NT][4], Cu[NT][4];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    if constexpr (KTERM) {
      const int s = nt >> 1;
      const uint32_t pg = (nt & 1) ? Ag[s][3] : Ag[s][1], ng = (nt & 1) ? Ag[s][2] : Ag[s][0];
      const uint32_t pu = (nt & 1) ? Au[s][3] : Au[s][1], nu = (nt & 1) ? Au[s][2] : Au[s][0];
      Cg[nt][0] = bf_lo(pg); Cg[nt][1] = bf_hi(pg); Cg[nt][2] = nbf_lo(ng); Cg[nt][3] = nbf_hi(ng);
      Cu[nt][0] = bf_lo(pu); Cu[nt][1] = bf_hi(pu); Cu[nt][2] = nbf_lo(nu); Cu[nt][3] = nbf_hi(nu);
    } else {
      zero4(Cg[nt]); zero4(Cu[nt]);
    }
  }
  fence_f(Cg); fence_f(Cu);
  wg_fence();
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) Wg<NT>::mma(Cg, Ag[ks], dsc[ks]);
  wg_commit();                         // group 1: the gate GEMM (v7 HB_WGSPLIT = 1)
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) Wg<NT>::mma(Cu, Au[ks], dsc[ks]);
  wg_commit();
  uint32_t Ah[KS][4];
  float Cy[NT][4];
  float H[NT][4];
  {                                    // SiLU(g) while the up GEMM is still running (v7 HB_WGSPLIT = 1)
    wg_wait1();
    fence_f(Cg); fence_r(Ag);
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
      for (int e = 0; e < 4; ++e) Cg[nt][e] = silu_pre(Cg[nt][e], ce);
    wg_wait0();
    fence_f(Cg); fence_f(Cu); fence_r(Au);
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
      for (int e = 0; e < 4; ++e) H[nt][e] = Cg[nt][e] * Cu[nt][e];
  }
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    Ah[ks][0] = pack_bf16(H[2 * ks][0], H[2 * ks][1]);
    Ah[ks][1] = pack_bf16(H[2 * ks][2], H[2 * ks][3]);
    if (2 * ks + 1 < NT) {
      Ah[ks][2] = pack_bf16(H[2 * ks + 1][0], H[2 * ks + 1][1]);
      Ah[ks][3] = pack_bf16(H[2 * ks + 1][2], H[2 * ks + 1][3]);
    } else {
      Ah[ks][2] = 0u; Ah[ks][3] = 0u;
    }
  }
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    if constexpr (KTERM) {
      Cy[nt][0] = -H[nt][2]; Cy[nt][1] = -H[nt][3]; Cy[nt][2] = H[nt][0]; Cy[nt][3] = H[nt][1];
    } else {
      zero4(Cy[nt]);
    }
  }
  fence_f(Cy); fence_r(Ah);
  wg_fence();
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) Wg<NT>::mma(Cy, Ah[ks], dsc[ks]);
  wg_commit();
  wg_wait0();
  fence_f(Cy); fence_r(Ah);
  if (!valid) return;
#pragma unroll
  for (int q = 0; q < (NT + 1) / 2; ++q) {
    const int js = 8 * (2 * q + (j >> 1)) + i;
    uint32_t addr;
    if constexpr (CS == 1) {
      const int p = phys(js, rr, hh);
      addr = js < NSLAB ? sb + js * 1024 + p * 16 : db + (p & 7) * 16;
    } else {
      const int o = js * L::RS + swz(lc);
      addr = js < NSLAB ? out2 + o * 16 : db + (o & 7) * 16;
    }
    if (2 * q + 1 < NT) {
      stsm_x4_t(addr, pack_bf16(Cy[2 * q][0], Cy[2 * q][1]), pack_bf16(Cy[2 * q][2], Cy[2 * q][3]),
                pack_bf16(Cy[2 * q + 1][0], Cy[2 * q + 1][1]), pack_bf16(Cy[2 * q + 1][2], Cy[2 * q + 1][3]));
    } else {
      stsm_x2_t(addr, pack_bf16(Cy[2 * q][0], Cy[2 * q][1]), pack_bf16(Cy[2 * q][2], Cy[2 * q][3]));
    }
  }
}


// ---------------- phase 2, n-split (cluster kernels): NSPLIT warps share one m-tile ----------------
// Warp w of the group computes the output n-tiles [w * NTW, (w + 1) * NTW) of both GEMMs; the SiLU * up result is
// exchanged as packed BF16 A-fragment registers through shared memory (hx, one buffer per group) and a named barrier.
__device__ __forceinline__ void named_bar(int id, int nthreads) {
  asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(nthreads) : "memory");
}
__device__ __forceinline__ void sts32(uint32_t addr, uint32_t v) {
  if (!sok(addr, 4, 4, 64)) return;
  asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(addr), "r"(v) : "memory"); }
__device__ __forceinline__ uint32_t lds32(uint32_t addr) {
  uint32_t v;
  if (!sok(addr, 4, 4, 64)) return 0u;
  asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(v) : "r"(addr));
  return v;
}
template <int NSLAB, int KS, int NT, bool KTERM, int CS, int NSPLIT>
__device__ __forceinline__ void p2_split(uint32_t p2, uint32_t out2, uint32_t zb, uint32_t db, uint32_t hx, int bar_id,
                                         int mt, int w, uint32_t tl, float ce, int lane) {
  using L = Lay<NSLAB, CS, 0>;
  constexpr int NTW = (NT + NSPLIT - 1) / NSPLIT;
  const int j = lane >> 3, i = lane & 7;
  const int a = j & 1, lc = 2 * (mt % L::MT_PER) + a;
  uint32_t Ag[KS][4], Au[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    const int slab = 16 * ks + 8 * (j >> 1) + i;
    const int og = slab * L::RS + swz(lc), ou = (NSLAB + slab) * L::RS + swz(lc);
    ldsm_x4_t(Ag[ks], slab < NSLAB ? p2 + og * 16 : zb + (og & 7) * 16);
    ldsm_x4_t(Au[ks], slab < NSLAB ? p2 + ou * 16 : zb + (ou & 7) * 16);
  }
  uint32_t Bm[KS][NTW][2];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks)
#pragma unroll
    for (int q = 0; q < NTW; ++q) {
      const int nt = w * NTW + q;
      if (nt < NT) lds64(Bm[ks][q][0], Bm[ks][q][1], tl + (16 + (ks * NT + nt) * 2) * 4);
      else { Bm[ks][q][0] = 0u; Bm[ks][q][1] = 0u; }
    }
  float Cg[NTW][4], Cu[NTW][4];
#pragma unroll
  for (int q = 0; q < NTW; ++q) {
    const int nt = w * NTW + q;
    if (KTERM && nt < NT) {
      const int s2 = nt >> 1;
      uint32_t pg = 0, ng = 0, pu = 0, nu = 0;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks)                       // runtime n-tile -> pick the k-step registers
        if (ks == s2) {
          pg = (nt & 1) ? Ag[ks][3] : Ag[ks][1]; ng = (nt & 1) ? Ag[ks][2] : Ag[ks][0];
          pu = (nt & 1) ? Au[ks][3] : Au[ks][1]; nu = (nt & 1) ? Au[ks][2] : Au[ks][0];
        }
      Cg[q][0] = bf_lo(pg); Cg[q][1] = bf_hi(pg); Cg[q][2] = nbf_lo(ng); Cg[q][3] = nbf_hi(ng);
      Cu[q][0] = bf_lo(pu); Cu[q][1] = bf_hi(pu); Cu[q][2] = nbf_lo(nu); Cu[q][3] = nbf_hi(nu);
    } else {
      zero4(Cg[q]); zero4(Cu[q]);
    }
  }
#pragma unroll
  for (int ks = 0; ks < KS; ++ks)
#pragma unroll
    for (int q = 0; q < NTW; ++q) {
      mmix<KS>(Cg[q], Ag[ks], Bm[ks][q][0], Bm[ks][q][1], ks);
      mmix<KS>(Cu[q], Au[ks], Bm[ks][q][0], Bm[ks][q][1], ks);
    }
  float H[NTW][4];
#pragma unroll
  for (int q = 0; q < NTW; ++q)
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      H[q][e] = silu_mul(Cg[q][e], Cu[q][e], ce);
    }
#pragma unroll
  for (int q = 0; q < NTW; ++q) {                           // publish the packed h fragments of my n-tiles
    const int nt = w * NTW + q;
    if (nt < NT) {
      sts32(hx + ((nt * 2 + 0) * 32 + lane) * 4, pack_bf16(H[q][0], H[q][1]));
      sts32(hx + ((nt * 2 + 1) * 32 + lane) * 4, pack_bf16(H[q][2], H[q][3]));
    }
  }
  named_bar(bar_id, NSPLIT * 32);
  uint32_t Ah[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    Ah[ks][0] = lds32(hx + ((4 * ks + 0) * 32 + lane) * 4);
    Ah[ks][1] = lds32(hx + ((4 * ks + 1) * 32 + lane) * 4);
    if (2 * ks + 1 < NT) {
      Ah[ks][2] = lds32(hx + ((4 * ks + 2) * 32 + lane) * 4);
      Ah[ks][3] = lds32(hx + ((4 * ks + 3) * 32 + lane) * 4);
    } else {
      Ah[ks][2] = 0u; Ah[ks][3] = 0u;
    }
  }
  named_bar(bar_id, NSPLIT * 32);                            // hx may be overwritten by the next m-tile
  float Cy[NTW][4];
#pragma unroll
  for (int q = 0; q < NTW; ++q) {
    if (KTERM) { Cy[q][0] = -H[q][2]; Cy[q][1] = -H[q][3]; Cy[q][2] = H[q][0]; Cy[q][3] = H[q][1]; }
    else zero4(Cy[q]);
  }
#pragma unroll
  for (int ks = 0; ks < KS; ++ks)
#pragma unroll
    for (int q = 0; q < NTW; ++q) mmix<KS>(Cy[q], Ah[ks], Bm[ks][q][0], Bm[ks][q][1], ks);
#pragma unroll
  for (int q = 0; q < NTW; ++q) {
    const int nt = w * NTW + q;
    if (nt < NT) {
      const int js = 8 * nt + i;
      const int o = js * L::RS + swz(lc);
      stsm_x2_t(js < NSLAB ? out2 + o * 16 : db + (o & 7) * 16, pack_bf16(Cy[q][0], Cy[q][1]), pack_bf16(Cy[q][2], Cy[q][3]));
    }
  }
}

// ---------------- phase 3 unit: NB slabs, H512, 1 x 128 block quantisation, store h and the group scales ----------------
// The scale tensor of the block format: element (t, g) at hs[g * ld + t]; ext = (N / 128 - 1) * ld + M (host-checked
// against the storage of hs), the bound of every scale store.
// HB_STH = 1: the scale stores carry an L2 evict_last cache hint (a 32-byte sector of scales holds 8 consecutive tokens
// of one group, written by 8 different CTAs: keep the partially written sectors in L2 until they are complete).
#ifndef HB_STH
#define HB_STH 0
#endif
// HB_RED: 0 = per-group warp reduction with redux.sync (4 per slab, natural A16 row order); 1 = shuffle layout (A16 rows
// permuted by the host table, 2 groups per lane over 16 lanes, 5 shuffles per slab). Must match frag_table(perm=).
#ifndef HB_RED
#define HB_RED 0
#endif
struct HsOut {
  float* hs; int ld; int ext;   // host-checked: (n/128) * ld < 2^31, so every index fits in 32 bits
  float mfl, sc;                // 1e-10 N^(3/2) and 1 / (448 N^(3/2)) (C6 = N^(3/2) y)
  uint64_t pol;                 // HB_STH: L2 evict_last policy
  uint32_t ss;                  // HB_SST (persistent kernel, chunked mode): shared-memory staging row of this token's
                                // n/128 scales (group g at ss + 4 g); 0 = store the scales to global memory directly
};
__device__ __forceinline__ HsOut make_hsout(float* hs, int ld, int ext, int N) {
  const float n15 = (float)N * sqrtf((float)N);
  uint64_t pol = 0;
  if constexpr (HB_STH) asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol));
  return HsOut{hs, ld, ext, 1e-10f * n15, 1.0f / (448.0f * n15), pol, 0u};
}
__device__ __forceinline__ void sts32f(uint32_t addr, float v) {
  if (!sok(addr, 4, 4, 4)) return;
  asm volatile("st.shared.f32 [%0], %1;\n" :: "r"(addr), "f"(v) : "memory");
}
__device__ __forceinline__ void st_scale(float* p, float v, uint64_t pol) {
  if constexpr (HB_STH) asm volatile("st.global.L2::cache_hint.f32 [%0], %1, %2;\n" :: "l"(p), "f"(v), "l"(pol) : "memory");
  else *p = v;
}
// the scale of group grp (< n/128) of token tok: staged in shared memory (o.ss != 0, flushed by the persistent kernel
// once per chunk of tokens) or stored to hs[grp * ld + tok], predicated by the host-passed extent
__device__ __forceinline__ void put_scale(const HsOut& o, int grp, int tok, float v) {
  if (o.ss != 0u) { sts32f(o.ss + 4u * (uint32_t)grp, v); return; }
  const unsigned idx = (unsigned)(grp * o.ld + tok);
  if (idx < (unsigned)o.ext) st_scale(o.hs + idx, v, o.pol);
}
template <int NSLAB, int CS, int NB>
__device__ __forceinline__ void p3_unit(uint32_t p3, int lo3, uint8_t* orow, const HsOut& o, int tok,
                                        const int (&js)[NB], const uint32_t (&A16)[4], const uint32_t (&B4)[2][2], int lane) {
  using L = Lay<NSLAB, CS, 0>;
  const int g = lane >> 2, t = lane & 3, j = lane >> 3, i = lane & 7;
  uint32_t Bd[NB][2][4];                    // B[k = r][n = c], r blocks of 8
#pragma unroll
  for (int b = 0; b < NB; ++b)
#pragma unroll
    for (int nh = 0; nh < 2; ++nh) {
      const int r = 8 * j + i;
      uint32_t addr;
      if constexpr (CS == 1) {
        addr = p3 + (js[b] - lo3) * 1024 + phys(js[b], r, nh) * 16;
      } else {
        const int mt = 2 * (r & 15) + nh, src = mt / L::MT_PER, lc = 2 * (mt % L::MT_PER) + (r >> 4);
        addr = p3 + ((js[b] - lo3) * CS * L::BS + src * L::BS + swz(lc)) * 16;
      }
      ldsm_x4_t(Bd[b][nh], addr);
    }
  float C5[NB][2][2][4];                    // [a][nh]: H16 on p_hi for each half a
#pragma unroll
  for (int b = 0; b < NB; ++b)
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
      for (int nh = 0; nh < 2; ++nh) {
        zero4(C5[b][a][nh]);
        mma(C5[b][a][nh], A16, Bd[b][nh][2 * a], Bd[b][nh][2 * a + 1]);
      }
  float C6[NB][2][2][4];                    // H16 on c, output columns permuted so that each thread holds 4 contiguous
  if constexpr (bfly16<NSLAB>()) {
#pragma unroll
  for (int b = 0; b < NB; ++b) {            // pack, then H2 on a in bf16x2
    uint32_t Q[2][2][2];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
      for (int nh = 0; nh < 2; ++nh) {
        Q[a][nh][0] = pack_bf16(C5[b][a][nh][0], C5[b][a][nh][1]); Q[a][nh][1] = pack_bf16(C5[b][a][nh][2], C5[b][a][nh][3]);
      }
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      uint32_t A4[4];
#pragma unroll
      for (int q = 0; q < 4; ++q)
        A4[q] = mt == 0 ? bf2_add(Q[0][q >> 1][q & 1], Q[1][q >> 1][q & 1]) : bf2_sub(Q[0][q >> 1][q & 1], Q[1][q >> 1][q & 1]);
#pragma unroll
      for (int nn = 0; nn < 2; ++nn) { zero4(C6[b][mt][nn]); mma(C6[b][mt][nn], A4, B4[nn][0], B4[nn][1]); }
    }
  }
  } else {
#pragma unroll
  for (int b = 0; b < NB; ++b)              // H2 on a, exact in FP32
#pragma unroll
    for (int nh = 0; nh < 2; ++nh)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float x = C5[b][0][nh][e], y = C5[b][1][nh][e];
        C5[b][0][nh][e] = x + y; C5[b][1][nh][e] = x - y;
      }
#pragma unroll
  for (int b = 0; b < NB; ++b)
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      const uint32_t A4[4] = {pack_bf16(C5[b][mt][0][0], C5[b][mt][0][1]), pack_bf16(C5[b][mt][0][2], C5[b][mt][0][3]),
                              pack_bf16(C5[b][mt][1][0], C5[b][mt][1][1]), pack_bf16(C5[b][mt][1][2], C5[b][mt][1][3])};
#pragma unroll
      for (int nn = 0; nn < 2; ++nn) { zero4(C6[b][mt][nn]); mma(C6[b][mt][nn], A4, B4[nn][0], B4[nn][1]); }
    }
  }
#if HB_RED == 1
  // 1 x 128 block quantisation, HB_RED = 1 (shuffle layout). The fragment table's A16 has its rows permuted
  // (bfp8_hadamard_b.frag_table(perm=True)): accumulator row mrow = g + 8 hf of m-tile mt holds slab row
  // rp = 16 mt + 8 (g >> 2) + 4 hf + (g & 3). Group k of slab js = rows 8k .. 8k + 7, so k = 2 mt + (g >> 2): this lane
  // holds 8 values of group 2 * 0 + G and 8 of group 2 * 1 + G (G = lane >> 4), each group spread over the 16 lanes
  // with the same G. Reduction: in-lane max of 8 values per mt; lanes exchange across xor 8 so that lane bit 3 picks the
  // mt it keeps (one shuffle for both groups), then xor 4, 2, 1: every lane holds the amax of group 2 hi + G
  // (hi = lane bit 3); one more xor-8 shuffle brings the other mt's factor. Scales: lanes 0, 8, 16, 24 store groups
  // 0, 2, 1, 3. Same quantisation rule as HB_RED = 0 (m = max(amax, K AMAX_MIN), s = m / (448 K), q = fp8(C6 448 / m)).
  // The h stores of one (mt, hf) cover rows 16 mt + 4 hf + {0..3, 8..11}: 4 full 32-byte sectors per warp store.
#pragma unroll
  for (int b = 0; b < NB; ++b) {
    float am[2];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
      am[mt] = fmaxf(fmaxf(fmaxf(fabsf(C6[b][mt][0][0]), fabsf(C6[b][mt][0][1])), fmaxf(fabsf(C6[b][mt][0][2]), fabsf(C6[b][mt][0][3]))),
                     fmaxf(fmaxf(fabsf(C6[b][mt][1][0]), fabsf(C6[b][mt][1][1])), fmaxf(fabsf(C6[b][mt][1][2]), fabsf(C6[b][mt][1][3]))));
    const bool hi = (lane & 8) != 0;
    float v = hi ? am[1] : am[0];
    const float sd = hi ? am[0] : am[1];
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, sd, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    v = fmaxf(v, o.mfl);
    {   // lanes 0, 8, 16, 24 store the scale of group 4 js + 2 hi + G of token tok; predicated by the host-passed extent
      if ((lane & 7) == 0) put_scale(o, 4 * js[b] + (hi ? 2 : 0) + (lane >> 4), tok, v * o.sc);
    }
    const float f = 448.0f * rcp_approx(v);
    const float fo = __shfl_xor_sync(0xffffffffu, f, 8);
    const float fm[2] = {hi ? fo : f, hi ? f : fo};
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int rp = 16 * mt + 8 * (g >> 2) + 4 * hf + (g & 3);
        const uint32_t w = fp8x4(C6[b][mt][0][2 * hf] * fm[mt], C6[b][mt][0][2 * hf + 1] * fm[mt],
                                 C6[b][mt][1][2 * hf] * fm[mt], C6[b][mt][1][2 * hf + 1] * fm[mt]);
        st_out32(orow + js[b] * 512 + rp * 16 + 4 * t, w);
      }
  }
#else
  // 1 x 128 block quantisation (README.md). y = C6 / K, K = N^(3/2) (unnormalised factors, h' = N h). Group k of
  // slab js = rows 8k .. 8k + 7 = (mt, hf) with k = 2 mt + hf: this lane holds 4 of its 128 values (row 16 mt + 8 hf + g,
  // columns 4t .. 4t + 3); the other 124 are in the other 31 lanes of the warp.
  //   amax_k = warp max of |C6| (redux.sync.max.u32 on the bit patterns: for non-negative floats the unsigned order is
  //            the float order); m_k = max(amax_k, K AMAX_MIN) = K max(amax_y, AMAX_MIN)  (o.mfl = K AMAX_MIN)
  //   s_k = m_k / (448 K) = max(amax_y, AMAX_MIN) / 448  (o.sc = 1 / (448 K));
  //   q = fp8_satfinite(C6 * 448 rcp(m_k)) = fp8(clamp(y / s_k, +-448))  (rcp.approx.ftz: m_k >= K 1e-10 is normal)
#pragma unroll
  for (int b = 0; b < NB; ++b) {
    float am[4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int hf = 0; hf < 2; ++hf)
        am[2 * mt + hf] = fmaxf(fmaxf(fabsf(C6[b][mt][0][2 * hf]), fabsf(C6[b][mt][0][2 * hf + 1])),
                                fmaxf(fabsf(C6[b][mt][1][2 * hf]), fabsf(C6[b][mt][1][2 * hf + 1])));
#pragma unroll
    for (int k = 0; k < 4; ++k)
      am[k] = fmaxf(__uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(am[k]))), o.mfl);
    {   // lane k < 4 stores the scale of group 4 js + k of token tok; predicated by the host-passed extent
      const float mk = (lane & 2) ? ((lane & 1) ? am[3] : am[2]) : ((lane & 1) ? am[1] : am[0]);
      if (lane < 4) put_scale(o, 4 * js[b] + (lane & 3), tok, mk * o.sc);
    }
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int rp = 16 * mt + g + 8 * hf;
        const float f = 448.0f * rcp_approx(am[2 * mt + hf]);
        const uint32_t w = fp8x4(C6[b][mt][0][2 * hf] * f, C6[b][mt][0][2 * hf + 1] * f,
                                 C6[b][mt][1][2 * hf] * f, C6[b][mt][1][2 * hf + 1] * f);
        st_out32(orow + js[b] * 512 + rp * 16 + 4 * t, w);
      }
  }
#endif
}

template <int NSLAB, int KS, int NT, bool KTERM, int NW, int MINB, int CS, int P1B, int P2B, int P3B, bool WG,
          int NSPLIT = 1>
__global__ void __launch_bounds__(NW * 32, MINB)
hb_kernel(const uint8_t* __restrict__ gu, uint8_t* __restrict__ out, float* __restrict__ hs, int hs_ld,
          int hs_ext, const uint32_t* __restrict__ tab) {
  static_assert(CS >= 2, "cluster kernels only (the one-CTA-per-token CS = 1 path of v7 is not compiled)");
  constexpr int N = NSLAB * 512, NTH = NW * 32, NREG = 16 + 2 * KS * NT, NSV = 2 * NSLAB, NREGP = nregp(NREG);
  constexpr int TABB = 32 * NREGP * 4 + NT * 2 * KS * 128;
  using L = Lay<NSLAB, CS, TABB>;
  static_assert(NTH >= L::SV_PER && NTH >= NSLAB, "one lane per slab-vector / out slab issues its copies");
  uint8_t* const smem = hb_smem;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int rank = CS == 1 ? 0 : cluster_rank();
  const size_t m = blockIdx.x / CS;
  const uint32_t sb = s2u(smem), stg = sb + L::STG, p2 = sb + L::P2, out2 = sb + L::OUT2, p3 = sb + L::P3;
  const uint32_t zb = sb + L::ZERO, db = sb + L::DUMMY, mb = sb + L::MBAR, tb = sb + L::TAB;
  const uint32_t bar2 = sb + L::BAR_P2, bar3 = sb + L::BAR_P3, ob1 = sb + L::OB1;
  const int lo1 = rank * NSV / CS, nsv = (rank + 1) * NSV / CS - lo1;
  {  // TMA: lane l of warp w loads this CTA's slab-vector w + NW * l
    const int li = warp + NW * lane;
    if (li < nsv) {
      const uint32_t bar = mb + 8 * li;
      mbar_init(bar, 1);
      fence_mbar_init();
      mbar_expect_tx(bar, 1024);
      tma_load_1d(stg + li * 1024, gu + m * (size_t)(4 * N) + (size_t)(lo1 + li) * 1024, 1024, bar);
    }
    if (CS > 1 && tid == NTH - 2) {          // exchange barriers: complete when all expected bytes have arrived
      const int lo3 = rank * NSLAB / CS, hi3 = (rank + 1) * NSLAB / CS;
      // arrivals: this thread's expect_tx plus one plain arrival per thread after its local (self) chunk copies;
      // bytes: every chunk from the other CS - 1 CTAs (a (slab-vector, CTA) block is CH * 16 = 1024 / CS bytes)
      mbar_init(bar2, 1 + NTH);
      mbar_init(bar3, 1 + NTH);
      fence_mbar_init();
      mbar_expect_tx(bar2, (NSV - nsv) * L::CH * 16);
      mbar_expect_tx(bar3, (hi3 - lo3) * (CS - 1) * L::CH * 16);
    }
    if (tid == NTH - 1) {                    // the fragment table, one copy
      const uint32_t bar = sb + L::BAR_TAB;
      mbar_init(bar, 1);
      fence_mbar_init();
      mbar_expect_tx(bar, TABB);
      tma_load_1d(tb, tab, TABB, bar);
    }
    __syncwarp();
  }
  __syncthreads();                           // the table's mbarrier is initialised before anyone waits on it
  if (tid < 8) reinterpret_cast<uint4*>(smem + L::ZERO)[tid] = make_uint4(0u, 0u, 0u, 0u);
  if constexpr (CS > 1) cluster_arrive_relaxed();   // the barrier inits are published by fence.mbarrier_init
  const uint32_t tl = tb + lane * NREGP * 4;
  mbar_wait(sb + L::BAR_TAB, 0);
  uint32_t A1[4], B16[2][2];
  load_tab<0, 4>(A1, tl);
  load_tab<4, 4>(&B16[0][0], tl);
  if constexpr (CS > 1) cluster_wait();     // all CTAs of the cluster are running before any remote store

  // ---------------- phase 1 ----------------
  {
    int s = warp;
    if constexpr (P1B >= 2) {
      for (; s + NW < nsv; s += 2 * NW) { const int li[2] = {s, s + NW}; p1_unit<NSLAB, CS, 2>(stg, mb, p2, bar2, li, lo1, A1, B16, lane, 0, ob1, true, rank); }
    }
    for (; s < nsv; s += NW) { const int li[1] = {s}; p1_unit<NSLAB, CS, 1>(stg, mb, p2, bar2, li, lo1, A1, B16, lane, 0, ob1, true, rank); }
  }
  if constexpr (CS == 1) __syncthreads();
  else { mbar_arrive(bar2); mbar_wait(bar2, 0); }   // this thread's self-chunk stores are done (release)

  // ---------------- phase 2 ----------------
  if constexpr (NSPLIT > 1) {
    static_assert(CS > 1 && NW % NSPLIT == 0 && NW / NSPLIT <= 4, "n-split: cluster kernels, <= 4 groups");
    const float ce = -1.4426950408889634f / sqrtf((float)N);
    const int grp = warp / NSPLIT, w = warp % NSPLIT;
    constexpr int NGRP = NW / NSPLIT;
    for (int q = grp; q < L::MT_PER; q += NGRP)
      p2_split<NSLAB, KS, NT, KTERM, CS, NSPLIT>(p2, out2, zb, db, sb + L::HX + grp * 2048, 1 + grp, rank * L::MT_PER + q, w,
                                                 tl, ce, lane);
  } else if constexpr (WG) {
    uint64_t dsc[KS];
    make_desc<KS, NT>(dsc, tb + 32 * NREGP * 4);
    const float ce = -1.4426950408889634f / sqrtf((float)N);
    const int mt0 = rank * L::MT_PER, wg = warp >> 2, wq = warp & 3;
    constexpr int NWG = NW / 4;
    for (int q = 4 * wg; q < L::MT_PER; q += 4 * NWG) {      // warpgroup-uniform trip count
      const bool valid = q + wq < L::MT_PER;
      p2_wg<NSLAB, KS, NT, KTERM, CS>(sb, p2, out2, p3, bar3, zb, db, mt0 + (valid ? q + wq : q), valid, dsc,
                                       ce, lane);
    }
  } else {
    uint32_t Bm[KS][NT][2];
    load_tab<16, 2 * KS * NT>(&Bm[0][0][0], tl);
    const float ce = -1.4426950408889634f / sqrtf((float)N);
    const int mt0 = rank * L::MT_PER;
    int q = warp;
    if constexpr (P2B == 2) {
      for (; q + NW < L::MT_PER; q += 2 * NW) {
        const int mt[2] = {mt0 + q, mt0 + q + NW};
        p2_unit<NSLAB, KS, NT, KTERM, CS, 2>(sb, p2, out2, p3, bar3, zb, db, mt, Bm, ce, lane);
      }
    }
    for (; q < L::MT_PER; q += NW) {
      const int mt[1] = {mt0 + q};
      p2_unit<NSLAB, KS, NT, KTERM, CS, 1>(sb, p2, out2, p3, bar3, zb, db, mt, Bm, ce, lane);
    }
  }
  if constexpr (CS == 1) __syncthreads();
  else {                                     // one DSMEM bulk copy per out slab to the CTA that owns it in phase 3
    fence_proxy_async();
    __syncthreads();
    if (tid < NSLAB) {
      const int js = tid, own = (js * CS + CS - 1) / NSLAB, lo3o = own * NSLAB / CS;
      if (own != rank) {                     // remote owner: one DSMEM bulk copy
        bulk_to(p3 + ((js - lo3o) * CS * L::BS + rank * L::BS) * 16, own, out2 + js * L::RS * 16, L::CH * 16, bar3);
        bulk_commit();
      }
    }
    {   // the out slabs this CTA owns itself (own == rank <=> lo3 <= js < hi3): chunk k = (js - lo3) * CH + c copied with
        // plain shared-memory accesses (the bulk copy's source and destination ranges), then one arrival per thread
      const int lo3 = rank * NSLAB / CS, hi3 = (rank + 1) * NSLAB / CS;
      for (int k = tid; k < (hi3 - lo3) * L::CH; k += NTH) {
        const int js = lo3 + k / L::CH, c = k % L::CH;
        sts128(p3 + (((js - lo3) * CS + rank) * L::BS + c) * 16, lds128(out2 + (js * L::RS + c) * 16));
      }
      mbar_arrive(bar3);
    }
    mbar_wait(bar3, 0);
  }

  // ---------------- phase 3 ----------------
  {
    uint32_t A16[4], B4[2][2];
    load_tab<8, 4>(A16, tl);
    load_tab<12, 4>(&B4[0][0], tl);
    const HsOut o = make_hsout(hs, hs_ld, hs_ext, N);
    uint8_t* orow = out + m * (size_t)N;
    const int lo3 = rank * NSLAB / CS, hi3 = (rank + 1) * NSLAB / CS;
    const uint32_t src3 = CS == 1 ? sb : p3;
    int s = lo3 + warp;
    if constexpr (P3B >= 2) {
      for (; s + NW < hi3; s += 2 * NW) { const int js[2] = {s, s + NW}; p3_unit<NSLAB, CS, 2>(src3, CS == 1 ? 0 : lo3, orow, o, (int)m, js, A16, B4, lane); }
    }
    for (; s < hi3; s += NW) { const int js[1] = {s}; p3_unit<NSLAB, CS, 1>(src3, CS == 1 ? 0 : lo3, orow, o, (int)m, js, A16, B4, lane); }
  }
  if constexpr (CS > 1) bulk_wait_read0();  // outgoing bulk copies have read our shared memory before we exit
}


// (s + NSLAB) mod 2 NSLAB for s in [0, 2 NSLAB): the up slab-vectors first
template <int NSLAB> __device__ __forceinline__ int rot_sv(int s) { return s < NSLAB ? s + NSLAB : s - NSLAB; }

// ---------------- persistent prefill kernel: one CTA per SM slot, NBUF token buffers, TMA prefetch ----------------
// Token mapping (iteration it of CTA c, G CTAs): chk = 0: t = c + it G (v7). chk = 1 (HB_SST: CHK > 0, chosen by the
// host when it does not lengthen the longest CTA): chunks of CHK consecutive tokens, t = CHK (c + (it / CHK) G) + it % CHK;
// the scales of a chunk are staged in shared memory (SSC [CHK][n/128] FP32) and flushed after the chunk's last phase 3 as
// 16-byte stores of 4 consecutive tokens of one group (CHK = 8: a whole 32-byte sector of hs), instead of 4-byte stores
// of 8 different CTAs into one sector.
// Buffer it % NBUF holds iteration it's token. After phase 2 the up half of the buffer is free and is refilled with the
// up half of the token NBUF iterations ahead; after phase 3 the gate half is refilled.
// (v7 hb_persist with PROF = false, HB_BST = HB_P3R = HB_LDEF = 0; output stage: p3_unit's block quantisation.)
#ifndef HB_SST8
#define HB_SST8 0
#endif
// HB_OVL = 1: no CTA barrier after phase 3. Each warp, after its phase-3 slabs (and fence.proxy.async), increments a
// shared counter (atom.acq_rel); the last warp of the CTA to do so issues the gate-half refill of this buffer for the
// token NBUF iterations ahead (the refill that otherwise follows the barrier). The other warps go straight on to the
// next token's phase 1: with NBUF >= 2 in another buffer; with NBUF = 1 in this buffer's up half (refilled after phase 2,
// never read by phase 3, which reads only the gate half) and then the gate half, whose mbarriers wait for that refill.
#ifndef HB_OVL
#define HB_OVL 0
#endif
#ifndef HB_SST32
#define HB_SST32 0
#endif
__device__ __forceinline__ void sts32u(uint32_t addr, uint32_t v) {
  if (!sok(addr, 4, 4, 4)) return;
  asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(addr), "r"(v) : "memory");
}
// shared-memory atomic add, acquire-release at CTA scope; returns the old value
__device__ __forceinline__ uint32_t atom_add_acqrel(uint32_t addr, uint32_t v) {
  uint32_t old;
  if (!sok(addr, 4, 4, 4)) return 0xffffffffu;
  asm volatile("atom.acq_rel.cta.shared::cta.add.u32 %0, [%1], %2;\n" : "=r"(old) : "r"(addr), "r"(v) : "memory");
  return old;
}
__device__ __forceinline__ float lds32f(uint32_t addr) {
  float v;
  if (!sok(addr, 4, 4, 8)) return 0.f;
  asm volatile("ld.shared.f32 %0, [%1];\n" : "=f"(v) : "r"(addr));
  return v;
}
__device__ __forceinline__ void stg128f(float* p, float a, float b, float c, float d) {
  asm volatile("st.global.v4.f32 [%0], {%1,%2,%3,%4};\n" :: "l"(p), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}
template <int NSLAB, int KS, int NT, bool KTERM, int NW, int MINB, int NBUF, int P1B, int P2B, int P3B, bool WG, bool TG>
__global__ void __launch_bounds__(NW * 32, MINB)
hb_persist(const uint8_t* __restrict__ gu, uint8_t* __restrict__ out, float* __restrict__ hs, int hs_ld,
           int hs_ext, const uint32_t* __restrict__ tab, int M, int chk, int vec) {
  constexpr int N = NSLAB * 512, NTH = NW * 32, NREG = 16 + 2 * KS * NT, NSV = 2 * NSLAB, NREGP = nregp(NREG);
  constexpr int CHK = NSLAB == 50 ? HB_SST32 : HB_SST8, NG = 4 * NSLAB;
  static_assert(CHK == 0 || CHK == 4 || CHK == 8, "HB_SST chunk: 0, 4 or 8 tokens");
  constexpr bool OVL = HB_OVL != 0;
  static_assert(!(OVL && CHK > 0), "HB_OVL and HB_SST exclude each other (the staged flush needs the phase-3 barrier)");
  constexpr int TABB = 32 * NREGP * 4 + NT * 2 * KS * 128;
  constexpr int BUFB = NSV * 1024;
  // TG: the per-lane fragment table is read from global memory (L1); only the wgmma B image goes to shared memory
  constexpr int TABS = TG ? NT * 2 * KS * 128 : TABB;
  static_assert(NTH >= NSV, "one lane per slab-vector issues its TMA copies");
  uint8_t* const smem = hb_smem;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const uint32_t sb = s2u(smem), zb = sb + NBUF * BUFB, db = zb + 128, tb = db + 128;
  const uint32_t mb = tb + TABS, btab = mb + NBUF * NSV * 8;
  const uint32_t ssb = (btab + 8 + 15) & ~15u;   // HB_SST staging [CHK][NG] FP32 (LP8 / LP32 reserve 16 + CHK NG 4 bytes)
  const uint32_t cnt3 = btab + 8;                // HB_OVL phase-3 completion counter (LP8 / LP32 reserve 16 bytes)
  const uint32_t bimg = TG ? tb : tb + 32 * NREGP * 4;
  const uint32_t* const trow = tab + lane * NREGP;
  const int G = gridDim.x, c = blockIdx.x;
  const bool staged = CHK > 0 && chk != 0;
  auto tok_of = [&](int i) -> int { return staged ? CHK * (c + (i / (CHK > 0 ? CHK : 1)) * G) + i % (CHK > 0 ? CHK : 1) : c + i * G; };
  const int my_sv = warp + NW * lane;            // the slab-vector whose copies this lane issues
  if (my_sv < NSV) {
#pragma unroll
    for (int b = 0; b < NBUF; ++b) mbar_init(mb + (b * NSV + my_sv) * 8, 1);
    fence_mbar_init();
#pragma unroll
    for (int b = 0; b < NBUF; ++b) {
      const int t = tok_of(b);
      if (t < M) {
        const uint32_t bar = mb + (b * NSV + my_sv) * 8;
        mbar_expect_tx(bar, 1024);
        tma_load_tok(sb + b * BUFB + my_sv * 1024, gu + (size_t)t * (4 * N) + (size_t)my_sv * 1024, bar);
      }
    }
  }
  if (tid == NTH - 1) {
    mbar_init(btab, 1);
    fence_mbar_init();
    mbar_expect_tx(btab, TABS);
    tma_load_1d(tb, TG ? tab + 32 * NREGP : tab, TABS, btab);
  }
  if (tid < 8) reinterpret_cast<uint4*>(smem + NBUF * BUFB)[tid] = make_uint4(0u, 0u, 0u, 0u);
  if constexpr (OVL) { if (tid == 0) sts32u(cnt3, 0u); }
  __syncthreads();
  const uint32_t tl = tb + lane * NREGP * 4;
  mbar_wait(btab, 0);
  uint32_t A1[4], B16[2][2];
  if constexpr (TG) { load_tab_g<0, 4>(A1, trow); load_tab_g<4, 4>(&B16[0][0], trow); }
  else { load_tab<0, 4>(A1, tl); load_tab<4, 4>(&B16[0][0], tl); }
  const HsOut o0 = make_hsout(hs, hs_ld, hs_ext, N);
  const float ce = -1.4426950408889634f / sqrtf((float)N);
  uint64_t dsc[KS];
  make_desc<KS, NT>(dsc, bimg);
  for (int it = 0;; ++it) {
    const int t = tok_of(it);
    if (t >= M) break;
    const int b = it % NBUF;
    const uint32_t par = (it / NBUF) & 1;
    const uint32_t buf = sb + b * BUFB, mbb = mb + b * NSV * 8;
    const int tn = tok_of(it + NBUF);             // the token that refills this buffer
    // phase 1: the up slab-vectors first (they are refilled first)
    {
      int s = warp;
      if constexpr (P1B >= 4) {
        for (; s + 3 * NW < NSV; s += 4 * NW) {
          const int li[4] = {rot_sv<NSLAB>(s), rot_sv<NSLAB>(s + NW), rot_sv<NSLAB>(s + 2 * NW), rot_sv<NSLAB>(s + 3 * NW)};
          p1_unit<NSLAB, 1, 4>(buf, mbb, 0, 0, li, 0, A1, B16, lane, par, 0, true);
        }
      }
      if constexpr (P1B >= 2) {
        for (; s + NW < NSV; s += 2 * NW) {
          const int li[2] = {rot_sv<NSLAB>(s), rot_sv<NSLAB>(s + NW)};
          p1_unit<NSLAB, 1, 2>(buf, mbb, 0, 0, li, 0, A1, B16, lane, par, 0, true);
        }
      }
      for (; s < NSV; s += NW) { const int li[1] = {rot_sv<NSLAB>(s)}; p1_unit<NSLAB, 1, 1>(buf, mbb, 0, 0, li, 0, A1, B16, lane, par, 0, true); }
    }
    __syncthreads();
    // phase 2
    if constexpr (WG) {
      const int wg = warp >> 2, wq = warp & 3;
      constexpr int NWG = NW / 4;
      for (int q = 4 * wg; q < 32; q += 4 * NWG)
        p2_wg<NSLAB, KS, NT, KTERM, 1>(buf, 0, 0, 0, 0, zb, db, q + wq, true, dsc, ce, lane);
    } else {
      uint32_t Bm[KS][NT][2];
      if constexpr (TG) load_tab_g<16, 2 * KS * NT>(&Bm[0][0][0], trow);
      else load_tab<16, 2 * KS * NT>(&Bm[0][0][0], tl);
      int q = warp;
      if constexpr (P2B == 2) {
        for (; q + NW < 32; q += 2 * NW) {
          const int mt[2] = {q, q + NW};
          p2_unit<NSLAB, KS, NT, KTERM, 1, 2>(buf, 0, 0, 0, 0, zb, db, mt, Bm, ce, lane);
        }
      }
      for (; q < 32; q += NW) { const int mt[1] = {q}; p2_unit<NSLAB, KS, NT, KTERM, 1, 1>(buf, 0, 0, 0, 0, zb, db, mt, Bm, ce, lane); }
    }
    fence_proxy_async();                          // generic accesses before the async-proxy refill
    __syncthreads();
    if (my_sv >= NSLAB && my_sv < NSV && tn < M) {
      const uint32_t bar = mbb + my_sv * 8;
      mbar_expect_tx(bar, 1024);
      tma_load_tok(buf + my_sv * 1024, gu + (size_t)tn * (4 * N) + (size_t)my_sv * 1024, bar);
    }
    // phase 3
    {
      uint32_t A16[4], B4[2][2];
      if constexpr (TG) { load_tab_g<8, 4>(A16, trow); load_tab_g<12, 4>(&B4[0][0], trow); }
      else { load_tab<8, 4>(A16, tl); load_tab<12, 4>(&B4[0][0], tl); }
      uint8_t* orow = out + (size_t)t * N;
      HsOut o = o0;
      if (staged) o.ss = ssb + (uint32_t)((it % (CHK > 0 ? CHK : 1)) * NG * 4);   // slot it % CHK < CHK
      int s = warp;
      if constexpr (P3B >= 4) {
        for (; s + 3 * NW < NSLAB; s += 4 * NW) {
          const int js[4] = {s, s + NW, s + 2 * NW, s + 3 * NW};
          p3_unit<NSLAB, 1, 4>(buf, 0, orow, o, t, js, A16, B4, lane);
        }
      }
      if constexpr (P3B == 3) {
        for (; s + 2 * NW < NSLAB; s += 3 * NW) {
          const int js[3] = {s, s + NW, s + 2 * NW};
          p3_unit<NSLAB, 1, 3>(buf, 0, orow, o, t, js, A16, B4, lane);
        }
      }
      if constexpr (P3B >= 2) {
        for (; s + NW < NSLAB; s += 2 * NW) {
          const int js[2] = {s, s + NW};
          p3_unit<NSLAB, 1, 2>(buf, 0, orow, o, t, js, A16, B4, lane);
        }
      }
      for (; s < NSLAB; s += NW) {
        const int js[1] = {s};
        p3_unit<NSLAB, 1, 1>(buf, 0, orow, o, t, js, A16, B4, lane);
      }
    }
    fence_proxy_async();
    if constexpr (OVL) {
      // the last warp to finish phase 3 refills the gate half of this buffer (slab-vectors sv < NSLAB) for token tn
      __syncwarp();
      uint32_t last = 0u;
      if (lane == 0) last = atom_add_acqrel(cnt3, 1u) == (uint32_t)(NW * (it + 1) - 1) ? 1u : 0u;
      __syncwarp();
      last = __shfl_sync(0xffffffffu, last, 0);
      if (last != 0u && tn < M) {
        fence_proxy_async();
        for (int sv = lane; sv < NSLAB; sv += 32) {
          const uint32_t bar = mbb + sv * 8;
          mbar_expect_tx(bar, 1024);
          tma_load_tok(buf + sv * 1024, gu + (size_t)tn * (4 * N) + (size_t)sv * 1024, bar);
        }
      }
    } else {
      __syncthreads();
      if (my_sv < NSLAB && tn < M) {
        const uint32_t bar = mbb + my_sv * 8;
        mbar_expect_tx(bar, 1024);
        tma_load_tok(buf + my_sv * 1024, gu + (size_t)tn * (4 * N) + (size_t)my_sv * 1024, bar);
      }
    }
    if constexpr (CHK > 0) {
      // flush the staged scales after the last token of a chunk (or the CTA's last token): item k = (quad h, group g),
      // g fastest (conflict-free shared reads); tokens t0 + 4 h .. t0 + 4 h + 3 of group g. Every store predicated by
      // token < M and index < ext (host-passed); one 16-byte store when vec (host: ld % 4 == 0, hs 16-byte aligned; then
      // idx = g ld + t0 + 4 h is a multiple of 4) and all 4 tokens are valid, else scalar stores.
      if (staged && (it % CHK == CHK - 1 || tok_of(it + 1) >= M)) {
        const int t0 = t - it % CHK;
        for (int k = tid; k < NG * (CHK / 4); k += NTH) {
          const int g = k % NG, h = k / NG, tq = t0 + 4 * h;
          float v[4];
#pragma unroll
          for (int j = 0; j < 4; ++j) v[j] = lds32f(ssb + (uint32_t)(((4 * h + j) * NG + g) * 4));
          const unsigned idx = (unsigned)(g * hs_ld + tq);
          if (vec != 0 && tq + 3 < M && idx + 3u < (unsigned)hs_ext) {
            stg128f(hs + idx, v[0], v[1], v[2], v[3]);
          } else {
#pragma unroll
            for (int j = 0; j < 4; ++j)
              if (tq + j < M && idx + (unsigned)j < (unsigned)hs_ext) hs[idx + j] = v[j];
          }
        }
      }
    }
  }
}

#ifndef HB8_NW
#define HB8_NW 8
#endif
#ifndef HB8_MINB
#define HB8_MINB 2
#endif
#ifndef HB8_P1B
#define HB8_P1B 2
#endif
#ifndef HB8_P2B
#define HB8_P2B 2
#endif
#ifndef HB8_P3B
#define HB8_P3B 2
#endif
#ifndef HB8_WG
#define HB8_WG 0
#endif
#ifndef HB8_NBUF
#define HB8_NBUF 2
#endif
#ifndef HB8_TG
#define HB8_TG 0
#endif
#ifndef HB32_TG
#define HB32_TG 0
#endif
#ifndef HB32_NW
#define HB32_NW 8
#endif
#ifndef HB32_MINB
#define HB32_MINB 1
#endif
#ifndef HB32_P1B
#define HB32_P1B 2
#endif
#ifndef HB32_P2B
#define HB32_P2B 1
#endif
#ifndef HB32_P3B
#define HB32_P3B 2
#endif
#ifndef HB32_WG
#define HB32_WG 0
#endif
#ifndef HB32_NBUF
#define HB32_NBUF 2
#endif
// cluster kernels (decode): warps per CTA by cluster size; HB_CP3B = slabs per phase-3 unit (1 or 2; 2 overlaps the
// output-stage reductions of two slabs of a warp)
#ifndef HB_CP3B
#define HB_CP3B 1
#endif
static_assert(HB_CP3B == 1 || HB_CP3B == 2, "HB_CP3B: 1 or 2");
#define K8(CS, NWC, NSP) hb_kernel<24, 2, 3, false, NWC, 1, CS, 2, 1, HB_CP3B, HB8_WG != 0, NSP>
#define K32(CS, NWC, NSP) hb_kernel<50, 4, 7, true, NWC, 1, CS, 2, 1, HB_CP3B, HB32_WG != 0, NSP>
// (cluster size, warps per CTA, warps per m-tile in phase 2)
#define C8_2 K8(2, 8, 1)
#define C8_4 K8(4, 8, 1)
#define C8_8 K8(8, 4, 1)
#define C8_16 K8(16, 4, 2)
#define C32_2 K32(2, 8, 1)
#define C32_4 K32(4, 8, 1)
#define C32_8 K32(8, 8, 2)
#define C32_16 K32(16, 8, 4)
#define KP8 hb_persist<24, 2, 3, false, HB8_NW, HB8_MINB, HB8_NBUF, HB8_P1B, HB8_P2B, HB8_P3B, HB8_WG != 0, HB8_TG != 0>
#define KP32 hb_persist<50, 4, 7, true, HB32_NW, HB32_MINB, HB32_NBUF, HB32_P1B, HB32_P2B, HB32_P3B, HB32_WG != 0, HB32_TG != 0>
#define LP8 (HB8_NBUF * 48 * 1024 + 256 + (HB8_TG ? 0 : 32 * nregp(16 + 2 * 2 * 3) * 4) + 3 * 2 * 2 * 128 + (HB8_NBUF * 48 + 1) * 8 \
             + (HB_SST8 ? 16 + HB_SST8 * 96 * 4 : 0) + (HB_OVL ? 16 : 0))
#define LP32 (HB32_NBUF * 100 * 1024 + 256 + (HB32_TG ? 0 : 32 * nregp(16 + 2 * 4 * 7) * 4) + 7 * 2 * 4 * 128 + (HB32_NBUF * 100 + 1) * 8 \
              + (HB_SST32 ? 16 + HB_SST32 * 200 * 4 : 0) + (HB_OVL ? 16 : 0))

#define LT8(CS) Lay<24, CS, 32 * nregp(16 + 2 * 2 * 3) * 4 + 3 * 2 * 2 * 128>::TOTAL
#define LT32(CS) Lay<50, CS, 32 * nregp(16 + 2 * 4 * 7) * 4 + 7 * 2 * 4 * 128>::TOTAL
static_assert(LP8 <= 227 * 1024 && LP32 <= 227 * 1024, "persistent kernel shared memory");
template <typename Kern>
void set_attrs(Kern k, int smem, int cs) {
  C10_CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  if (cs > 8) C10_CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
}
// the CTAs of one cluster wait on each other (DSMEM exchange): check on the host that a whole cluster fits on the GPU
template <typename Kern>
int max_clusters(Kern k, int threads, int smem, int cs) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(cs); cfg.blockDim = dim3(threads); cfg.dynamicSmemBytes = smem;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = cs; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr; cfg.numAttrs = 1;
  int n = 0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveClusters(&n, k, &cfg));
  return n;
}
template <typename Kern>
void launch(Kern k, int ctas, int threads, int smem, int cs, cudaStream_t st, const uint8_t* gp, uint8_t* op,
            float* hp, int ld, int ext, const uint32_t* tp) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(ctas); cfg.blockDim = dim3(threads); cfg.dynamicSmemBytes = smem; cfg.stream = st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = cs; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr; cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, k, gp, op, hp, ld, ext, tp));
}

}  // namespace hb

static int g_ctas8 = 0, g_ctas32 = 0;
// cluster kernels: (cluster size, threads per CTA), as dispatched in hb_launch
#define CL8(X) X(C8_2, 2, 256, 8) X(C8_4, 4, 256, 8) X(C8_8, 8, 128, 8) X(C8_16, 16, 128, 8)
#define CL32(X) X(C32_2, 2, 256, 32) X(C32_4, 4, 256, 32) X(C32_8, 8, 256, 32) X(C32_16, 16, 256, 32)
int64_t hb_err(bool reset) {     // the device error flag (bit 0: a bounded mbarrier wait timed out), optionally cleared
  unsigned int v = 0;
  C10_CUDA_CHECK(cudaMemcpyFromSymbol(&v, hb::g_hb_err, sizeof(v)));
  if (reset) { const unsigned int z = 0; C10_CUDA_CHECK(cudaMemcpyToSymbol(hb::g_hb_err, &z, sizeof(z))); }
  return (int64_t)v;
}
int64_t hb_ctas(int64_t model) { return model == 0 ? g_ctas8 : g_ctas32; }   // persistent grid (SMs x CTAs per SM)
void hb_init() {
  using namespace hb;
  set_attrs(KP8, LP8, 1);
  set_attrs(KP32, LP32, 1);
  int nsm = 0, dev = 0, o8 = 0, o32 = 0;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev));
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o8, KP8, 32 * HB8_NW, LP8));
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o32, KP32, 32 * HB32_NW, LP32));
  TORCH_CHECK(o8 >= 1 && o32 >= 1, "bfp8_hadamard_b: persistent kernel does not fit on an SM");
  g_ctas8 = nsm * o8;
  g_ctas32 = nsm * o32;
#define SETA(K, CS, TH, MD) set_attrs(K, LT##MD(CS), CS); \
  TORCH_CHECK(max_clusters(K, TH, LT##MD(CS), CS) >= 1, "bfp8_hadamard_b: a cluster of ", CS, " CTAs does not fit");
  CL8(SETA)
  CL32(SETA)
#undef SETA
}

void hb_launch(torch::Tensor gu, torch::Tensor h8, torch::Tensor hs, torch::Tensor tab, int64_t model, int64_t cs) {
  using namespace hb;
  // argument checks on the host: never launch on shapes, dtypes, strides or alignments the kernels do not handle
  const int64_t N = model == 0 ? 24 * 512 : 50 * 512, NG = N / 128;
  TORCH_CHECK(model == 0 || model == 1, "bfp8_hadamard_b: model must be 0 (8B) or 1 (32B)");
  TORCH_CHECK(cs == 0 || cs == 2 || cs == 4 || cs == 8 || cs == 16, "bfp8_hadamard_b: cluster size");
  TORCH_CHECK(g_ctas8 > 0 && g_ctas32 > 0, "bfp8_hadamard_b: hb_init not called");
  TORCH_CHECK(gu.is_cuda() && gu.scalar_type() == at::kBFloat16 && gu.dim() == 2 && gu.is_contiguous() &&
              gu.size(1) == 2 * N, "bfp8_hadamard_b: gu must be a contiguous CUDA bf16 [M, 2n] tensor");
  TORCH_CHECK(h8.is_cuda() && h8.scalar_type() == at::kFloat8_e4m3fn && h8.dim() == 2 && h8.is_contiguous() &&
              h8.size(0) == gu.size(0) && h8.size(1) == N, "bfp8_hadamard_b: h8 must be a contiguous fp8 [M, n] tensor");
  TORCH_CHECK(tab.is_cuda() && tab.scalar_type() == at::kInt && tab.is_contiguous(), "bfp8_hadamard_b: fragment table");
  TORCH_CHECK(tab.numel() * 4 >= (model == 0 ? 32 * nregp(16 + 12) * 4 + 3 * 4 * 128 : 32 * nregp(16 + 56) * 4 + 7 * 8 * 128),
              "bfp8_hadamard_b: fragment table too small");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(gu.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(h8.data_ptr()) % 16 == 0 &&
              reinterpret_cast<uintptr_t>(tab.data_ptr()) % 16 == 0, "bfp8_hadamard_b: 16-byte alignment");
  TORCH_CHECK(gu.size(0) >= 1 && gu.size(0) <= (int64_t)1 << 24, "bfp8_hadamard_b: M out of range");
  const int64_t M = gu.size(0);
  // the scale tensor: FP32, logical (M, n / 128), token-major: element (t, g) at hs.data_ptr() + g * ld + t, ld >= M
  TORCH_CHECK(hs.is_cuda() && hs.scalar_type() == at::kFloat && hs.dim() == 2 && hs.size(0) == M && hs.size(1) == NG,
              "bfp8_hadamard_b: hs must be a CUDA float32 (M, n/128) tensor");
  TORCH_CHECK(hs.stride(0) == 1 && hs.stride(1) >= M && hs.stride(1) < ((int64_t)1 << 31),
              "bfp8_hadamard_b: hs strides must be (1, ld) with M <= ld < 2^31");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(hs.data_ptr()) % 4 == 0, "bfp8_hadamard_b: hs 4-byte alignment");
  const int64_t ld = hs.stride(1), ext = (NG - 1) * ld + M;
  TORCH_CHECK(NG * ld < ((int64_t)1 << 31), "bfp8_hadamard_b: (n/128) * ld must be < 2^31 (32-bit scale indices)");
  const int64_t avail = (int64_t)(hs.storage().nbytes() / 4) - hs.storage_offset();
  TORCH_CHECK(hs.storage_offset() >= 0 && ext <= avail, "bfp8_hadamard_b: hs storage too small for (n/128 - 1) * ld + M");
  TORCH_CHECK(gu.device() == h8.device() && gu.device() == hs.device() && gu.device() == tab.device(),
              "bfp8_hadamard_b: all tensors must be on the same device");
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const uint8_t* gp = reinterpret_cast<const uint8_t*>(gu.data_ptr());
  uint8_t* op = reinterpret_cast<uint8_t*>(h8.data_ptr());
  float* hp = hs.data_ptr<float>();
  const uint32_t* tp = reinterpret_cast<const uint32_t*>(tab.data_ptr());
  const int Mi = (int)M;
  if (cs == 0) {   // persistent
    // HB_SST: chunked token mapping + staged scales when it does not lengthen the longest CTA (in tokens), else v7's
    const int64_t CH = model == 0 ? HB_SST8 : HB_SST32, G = model == 0 ? g_ctas8 : g_ctas32;
    int chk = 0;
    int64_t grid = std::min<int64_t>(M, G);
    if (CH > 0) {
      const int64_t nch = (M + CH - 1) / CH;
      if (((nch + G - 1) / G) * CH <= (M + G - 1) / G) { chk = 1; grid = std::min<int64_t>(nch, G); }
    }
    const int vec = (ld % 4 == 0 && reinterpret_cast<uintptr_t>(hp) % 16 == 0) ? 1 : 0;
    if (model == 0) KP8<<<(int)grid, 32 * HB8_NW, LP8, st>>>(gp, op, hp, (int)ld, (int)ext, tp, Mi, chk, vec);
    else KP32<<<(int)grid, 32 * HB32_NW, LP32, st>>>(gp, op, hp, (int)ld, (int)ext, tp, Mi, chk, vec);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  TORCH_CHECK(cs * M < ((int64_t)1 << 31), "bfp8_hadamard_b: grid too large");
  const int ctas = (int)(cs * M);
  if (model == 0) {
    switch (cs) {
      case 2: launch(C8_2, ctas, 256, LT8(2), 2, st, gp, op, hp, (int)ld, (int)ext, tp); break;
      case 4: launch(C8_4, ctas, 256, LT8(4), 4, st, gp, op, hp, (int)ld, (int)ext, tp); break;
      case 8: launch(C8_8, ctas, 128, LT8(8), 8, st, gp, op, hp, (int)ld, (int)ext, tp); break;
      default: launch(C8_16, ctas, 128, LT8(16), 16, st, gp, op, hp, (int)ld, (int)ext, tp); break;
    }
  } else {
    switch (cs) {
      case 2: launch(C32_2, ctas, 256, LT32(2), 2, st, gp, op, hp, (int)ld, (int)ext, tp); break;
      case 4: launch(C32_4, ctas, 256, LT32(4), 4, st, gp, op, hp, (int)ld, (int)ext, tp); break;
      case 8: launch(C32_8, ctas, 256, LT32(8), 8, st, gp, op, hp, (int)ld, (int)ext, tp); break;
      default: launch(C32_16, ctas, 256, LT32(16), 16, st, gp, op, hp, (int)ld, (int)ext, tp); break;
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

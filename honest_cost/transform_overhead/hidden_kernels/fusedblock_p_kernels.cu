// fusedblock_p: chained kernels with programmatic dependent launch (PDL).
//
// Kernel 1 (gemm_kernel): persistent FP8 GEMM, one CTA per SM, TMA (SWIZZLE_128B) + wgmma m64nBNk32 e4m3, FP32 acc.
//   Warps 0-3 = consumer warpgroup (wgmma + epilogue), warp 4 = TMA producer. A = x8 tile (64 token rows, rows >= M are
//   zero-filled by TMA), B = W8p tile (BN weight rows, K-major). W8p is a fixed row permutation of W8: tile t holds
//   [gate rows | up rows] of neurons [t*BN/2, (t+1)*BN/2), so a thread holds gate and up of the same neuron.
//   Work: a host-built static list of pieces (tile, k0, k1) per CTA, in block order (round-robin chunks of C K-steps,
//   remainder spread evenly), so all CTAs stream the same number of K-steps and blocks complete progressively.
//   MODE 0 (transform variants): raw FP32 accumulators go to ws[j][m][0:2b] (gate | up of block j; plain stores for a
//   piece covering a whole tile, red.add otherwise; ws is all-zero between calls), then blk_cnt[j] += k1 - k0 (release).
//   MODE 1 (identity, "id"): h8 = e4m3(silu(g) * u / s) directly from registers when a piece covers a whole tile;
//   otherwise red.add into ws (tile-major) and the last-arriving piece (tile_cnt) does the SiLU epilogue and re-zeroes.
//   Every CTA executes griddepcontrol.launch_dependents first, so kernel 2 can be scheduled while kernel 1 streams.
//
// Kernel 2 (xform_kernel): launched with the programmatic-stream-serialization attribute (PDL) and a cluster of P = b/NC
//   CTAs per block (all clusters of the grid, block order). Prologue (overlaps kernel 1): load this CTA's NC-column
//   slices of B1^T and B2^T into SMEM. Then a bounded wait (globaltimer, error flag, no trap) on blk_cnt[j], then
//   U (mma.sync m16n8k16 BF16, A = gate/up rows from ws, FP32 -> BF16), FP32 SiLU (ex2.approx + rcp.approx), BF16 h
//   slice pushed to every CTA of the cluster (DSMEM), cluster barrier, V on the full h, / s, e4m3, store; zero the
//   consumed ws rows; the last CTA to finish resets blk_cnt (so ws and the counters are clean for the next call).
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>

namespace fbp {

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint64_t gptr(const void* p) { return (uint64_t)__cvta_generic_to_global(p); }
__device__ __forceinline__ uint64_t globaltimer() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }

__device__ __forceinline__ void mbar_init(uint64_t* b, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(tx) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void fence_barrier_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
// Bounded mbarrier wait (pattern of blockhaar_b_common.cuh): after ~2 s sets *err and returns; once *err is set, every
// later wait gives up after at most 1024 polls. Control flow stays uniform; results are then wrong and the flag reports it.
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity, unsigned* err) {
  asm volatile("{\n .reg .pred p;\n .reg .u64 t0, t1;\n .reg .u32 i, f;\n"
               " mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
               " @p bra DONE%=;\n"
               " mov.u64 t0, %%globaltimer;\n mov.u32 i, 0;\n"
               "LOOP%=:\n"
               " mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
               " @p bra DONE%=;\n"
               " add.u32 i, i, 1;\n and.b32 f, i, 1023;\n setp.ne.u32 p, f, 0;\n @p bra LOOP%=;\n"
               " ld.volatile.global.u32 f, [%2];\n setp.ne.u32 p, f, 0;\n @p bra DONE%=;\n"
               " mov.u64 t1, %%globaltimer;\n sub.u64 t1, t1, t0;\n setp.lt.u64 p, t1, 2000000000;\n @p bra LOOP%=;\n"
               " atom.global.exch.b32 f, [%2], 1;\n"
               "DONE%=:\n}"
               :: "r"(smem_u32(b)), "r"(parity), "l"(gptr(err)) : "memory");
}
__device__ __forceinline__ void prefetch_tmap(const CUtensorMap* m) {
  asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)m) : "memory");
}
__device__ __forceinline__ void tma_load_2d(void* dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
               :: "r"(smem_u32(dst)), "l"((uint64_t)m), "r"(smem_u32(bar)), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void tma_load_2d_hint(void* dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1,
                                                 uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
               " [%0], [%1, {%3, %4}], [%2], %5;"
               :: "r"(smem_u32(dst)), "l"((uint64_t)m), "r"(smem_u32(bar)), "r"(c0), "r"(c1), "l"(pol) : "memory");
}
// wgmma shared-memory matrix descriptor: K-major, 128B swizzle (layout 1), SBO = 1024 (8 rows x 128 B)
__device__ __forceinline__ uint64_t make_desc(uint32_t saddr) {
  uint64_t d = 0;
  d |= (uint64_t)((saddr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}
__device__ __forceinline__ void nbar_sync(int id, int cnt) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(cnt) : "memory"); }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }

__device__ __forceinline__ float ex2f(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float rcpf(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
// baseline v2: silu(g) * u / s = (g * rcp(s + s * 2^(-g log2 e))) * u, FP32 ex2.approx / rcp.approx
__device__ __forceinline__ float act_s(float g, float u, float s) {
  return (g * rcpf(fmaf(s, ex2f(g * -1.4426950408889634f), s))) * u;
}
// FP32 SiLU as v2 (g / (1 + exp(-g)) with ex2.approx + rcp.approx)
__device__ __forceinline__ float silu_f(float g) { return g * rcpf(1.0f + ex2f(g * -1.4426950408889634f)); }
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ uint16_t fp8x2(float lo, float hi) {
  return (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2(lo, hi), __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(gptr(p)) : "memory");
  return v;
}
__device__ __forceinline__ unsigned ld_volatile_u32(const unsigned* p) {
  unsigned v;
  asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(gptr(p)) : "memory");
  return v;
}
// bounded wait until *p >= target (one thread). Budget 200 ms of globaltimer; on timeout set *err and return.
__device__ __noinline__ void wait_count(const int* p, int target, unsigned* err) {
  if (ld_acquire(p) >= target) return;
  const uint64_t t0 = globaltimer();
  unsigned ns = 64;
  while (true) {
    __nanosleep(ns);
    if (ld_acquire(p) >= target) return;
    if (ld_volatile_u32(err)) return;
    if (globaltimer() - t0 > 200000000ull) { atomicExch(err, 1u); return; }
    ns = ns < 256 ? 2 * ns : 256;               // backoff: few L2 requests from waiting CTAs
  }
}

// ---- cluster / DSMEM ----
__device__ __forceinline__ uint32_t cluster_ctarank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
__device__ __forceinline__ void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
__device__ __forceinline__ void cluster_arrive_release() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
__device__ __forceinline__ void cluster_wait_acquire() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
__device__ __forceinline__ uint32_t mapa(uint32_t addr, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}
// DSMEM store that signals 4 bytes of transaction count on the destination CTA's mbarrier (same SMEM offset rule)
__device__ __forceinline__ void st_async_u32(uint32_t raddr, uint32_t v, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.u32 [%0], %1, [%2];"
               :: "r"(raddr), "r"(v), "r"(rbar) : "memory");
}
__device__ __forceinline__ void mbar_wait_cluster(uint64_t* b, uint32_t parity, unsigned* err) {
  asm volatile("{\n .reg .pred p;\n .reg .u64 t0, t1;\n .reg .u32 i, f;\n"
               " mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n"
               " @p bra DONE%=;\n"
               " mov.u64 t0, %%globaltimer;\n mov.u32 i, 0;\n"
               "LOOP%=:\n"
               " mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n"
               " @p bra DONE%=;\n"
               " add.u32 i, i, 1;\n and.b32 f, i, 1023;\n setp.ne.u32 p, f, 0;\n @p bra LOOP%=;\n"
               " ld.volatile.global.u32 f, [%2];\n setp.ne.u32 p, f, 0;\n @p bra DONE%=;\n"
               " mov.u64 t1, %%globaltimer;\n sub.u64 t1, t1, t0;\n setp.lt.u64 p, t1, 2000000000;\n @p bra LOOP%=;\n"
               " atom.global.exch.b32 f, [%2], 1;\n"
               "DONE%=:\n}"
               :: "r"(smem_u32(b)), "r"(parity), "l"(gptr(err)) : "memory");
}
__device__ __forceinline__ void st_cluster_u32(uint32_t addr, uint32_t v) {
  asm volatile("st.shared::cluster.u32 [%0], %1;" :: "r"(addr), "r"(v) : "memory");
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(smem_u32(dst)), "l"(gptr(src)) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }
__device__ __forceinline__ void mma_bf16(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

}  // namespace fbp
// @@WGMMA@@ (generated wgmma_f8<N> / fence_acc<N> wrappers are inserted here by fusedblock_p.py)
namespace fbp {

__device__ __forceinline__ void st_gu(void* p, uint32_t v, uint64_t pol) {
  if (pol) asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;" :: "l"(gptr(p)), "r"(v), "l"(pol) : "memory");
  else *(uint32_t*)p = v;
}

// =====================================================================================================================
// Kernel 1: persistent FP8 GEMM
// =====================================================================================================================
#ifndef KROT
#define KROT 0                                  // K-rotation multiplier per CTA (0: no rotation; 7 measured slower)
#endif
template <int BN, int ST, int MODE>
__global__ void __launch_bounds__(192, 1) gemm_kernel(
    const __grid_constant__ CUtensorMap tm_x, const __grid_constant__ CUtensorMap tm_w,
    const int4* __restrict__ work, const int* __restrict__ woff,
    float* __restrict__ ws, uint8_t* __restrict__ h8,
    const float* __restrict__ sxp, const float* __restrict__ swp, const float* __restrict__ sp,
    int* __restrict__ tile_cnt, int* __restrict__ blk_cnt, unsigned* __restrict__ err,
    int M, int n, int b, int KSarg, int qoff)
{
  const bool evl = KSarg < 0;                   // MODE 2 gu stores with an L2 evict_last policy
  const int KS = evl ? -KSarg : KSarg;
  constexpr int XB = 64 * 128;                  // x tile: 64 rows x 128 K (FP8)
  constexpr int WB = BN * 128;                  // W tile: BN rows x 128 K
  constexpr int STAGE = XB + WB;
  constexpr int NACC = BN / 2;                  // FP32 accumulators per thread (m64nBN over 128 threads)
  constexpr int HALF = BN / 2;                  // neurons per tile
  constexpr int NI = BN / 8;                    // 8-column groups per thread row
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  __shared__ __align__(8) uint64_t full_bar[ST], empty_bar[ST];
  __shared__ int s_last;
  __shared__ int s_epi;                         // flag-producing epilogues finished by the consumer (signal warp reads)
  const int tid = threadIdx.x;
  if (tid == 0) {
    for (int i = 0; i < ST; ++i) { mbar_init(&full_bar[i], 1); mbar_init(&empty_bar[i], 4); }
    fence_barrier_init();
    prefetch_tmap(&tm_x); prefetch_tmap(&tm_w);
    s_epi = 0;
  }
  __syncthreads();
  const int e0 = woff[blockIdx.x], e1 = woff[blockIdx.x + 1];

  if (tid >= 160) {                             // signal warp: publishes block flags off the wgmma warpgroup's path
    if (tid == 160 && (MODE == 0 || (MODE == 2 && b > 0))) {
      int seen = 0;
      for (int e = e0; e < e1; ++e) {
        const int4 w = work[e];
        const bool fullp = (w.y == 0 && w.z == KS);
        if (MODE == 2 && !fullp) continue;      // MODE 2 split tiles: the last arriver signals inline
        // wait (bounded) until the consumer has finished this piece's stores
        int v;
        asm volatile("ld.acquire.cta.shared.s32 %0, [%1];" : "=r"(v) : "r"(smem_u32(&s_epi)) : "memory");
        if (v <= seen) {
          const uint64_t t0 = globaltimer();
          while (true) {
            __nanosleep(20);
            asm volatile("ld.acquire.cta.shared.s32 %0, [%1];" : "=r"(v) : "r"(smem_u32(&s_epi)) : "memory");
            if (v > seen) break;
            if (ld_volatile_u32(err)) break;
            if (globaltimer() - t0 > 2000000000ull) { atomicExch(err, 1u); break; }
          }
        }
        ++seen;
        const int q0 = w.x * (BN / 2), j = q0 / b;
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        atomicAdd(&blk_cnt[j], MODE == 0 ? (w.z - w.y) : 1);
      }
    }
    return;
  }
  if (tid >= 128) {                             // producer warp
    if (tid == 128) {
      uint64_t pol;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
      int it = 0;
      for (int e = e0; e < e1; ++e) {
        const int4 w = work[e];
        const int L = w.z - w.y, rot = (KROT * (int)blockIdx.x) % L;
        for (int i = 0; i < L; ++i, ++it) {
          const int ks = w.y + (i + rot) % L;   // K order rotated per CTA (spreads the x8 lines read at any moment)
          const int s = it % ST, k = it / ST;
          if (k > 0) mbar_wait(&empty_bar[s], (k - 1) & 1, err);
          uint8_t* stp = smem + s * STAGE;
          mbar_expect_tx(&full_bar[s], STAGE);
          tma_load_2d(stp, &tm_x, &full_bar[s], ks * 128, 0);
          tma_load_2d_hint(stp + XB, &tm_w, &full_bar[s], ks * 128, w.x * BN, pol);
        }
      }
    }
    return;
  }

  // consumer warpgroup
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
  const uint32_t sbase = smem_u32(smem);
  const float sxsw = __ldg(sxp) * __ldg(swp);
  const float sv = __ldg(sp);
  int it = 0;
  int epi_cnt = 0;                              // thread 0: flag-producing epilogues finished
  uint64_t gu_pol = 0;                          // MODE 2: L2 policy of the gu stores (KS < 0: evict_last; 0: plain)
  if (evl) asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(gu_pol));
  for (int e = e0; e < e1; ++e) {
    const int4 w = work[e];
    const int tile = w.x, k0 = w.y, k1 = w.z;
    float acc[NACC];
    #pragma unroll
    for (int i = 0; i < NACC; ++i) acc[i] = 0.f;
    int prev_s = 0;
    for (int ks = k0; ks < k1; ++ks, ++it) {    // (the producer rotates the K order; the sum is order-free)
      const int s = it % ST, k = it / ST;
      mbar_wait(&full_bar[s], k & 1, err);
      const uint32_t xa = sbase + s * STAGE, wa = xa + XB;
      wg_fence();
      #pragma unroll
      for (int kk = 0; kk < 4; ++kk)
        wgmma_f8<BN>(acc, make_desc(xa + kk * 32), make_desc(wa + kk * 32), (ks > k0 || kk > 0) ? 1 : 0);
      wg_commit();
      if (ks > k0) {
        wg_wait<1>();
        __syncwarp();
        if (lane == 0) mbar_arrive(&empty_bar[prev_s]);
      }
      prev_s = s;
    }
    wg_wait<0>();
    fence_acc<BN>(acc);
    __syncwarp();
    if (lane == 0) mbar_arrive(&empty_bar[prev_s]);

    const bool full = (k0 == 0 && k1 == KS);
    const int q0 = tile * HALF;                 // first neuron of the tile
    if constexpr (MODE == 0) {
      const int j = q0 / b, lq0 = q0 - j * b;
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int m = 16 * warp + g + 8 * h;
        if (m < M) {
          float* row = ws + ((size_t)j * M + m) * (size_t)(2 * b) + lq0;
          #pragma unroll
          for (int i = 0; i < NI; ++i) {
            const int col = (i < NI / 2) ? (8 * i + 2 * c) : (b + 8 * (i - NI / 2) + 2 * c);
            const float2 v = make_float2(acc[4 * i + 2 * h], acc[4 * i + 2 * h + 1]);
            float2* p = (float2*)(row + col);
            if (full) *p = v;
            else atomicAdd(p, v);
          }
        }
      }
      nbar_sync(1, 128);                        // all consumer stores of this piece issued
      if (tid == 0) {                           // hand over to the signal warp (it fences and bumps blk_cnt[j])
        ++epi_cnt;
        asm volatile("st.release.cta.shared.s32 [%0], %1;" :: "r"(smem_u32(&s_epi)), "r"(epi_cnt) : "memory");
      }
    } else {
      if (full) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int m = 16 * warp + g + 8 * h;
          if (m < M) {
            if constexpr (MODE == 1) {
              uint8_t* row = h8 + (size_t)m * n + q0;
              #pragma unroll
              for (int i = 0; i < NI / 2; ++i) {
                const float g0 = acc[4 * i + 2 * h] * sxsw, g1 = acc[4 * i + 2 * h + 1] * sxsw;
                const float u0 = acc[4 * (i + NI / 2) + 2 * h] * sxsw, u1 = acc[4 * (i + NI / 2) + 2 * h + 1] * sxsw;
                *(uint16_t*)(row + 8 * i + 2 * c) = fp8x2(act_s(g0, u0, sv), act_s(g1, u1, sv));
              }
            } else {                            // MODE 2: canonical BF16 gu [M][2n] = [gate | up], scaled
              uint8_t* grow = h8 + ((size_t)m * 2 * n + (q0 - qoff)) * 2;   // qoff, n: neuron sub-range output
              uint8_t* urow = grow + (size_t)n * 2;
              #pragma unroll
              for (int i = 0; i < NI / 2; ++i) {
                st_gu(grow + (8 * i + 2 * c) * 2, pack_bf16(acc[4 * i + 2 * h] * sxsw, acc[4 * i + 2 * h + 1] * sxsw),
                      gu_pol);
                st_gu(urow + (8 * i + 2 * c) * 2,
                      pack_bf16(acc[4 * (i + NI / 2) + 2 * h] * sxsw, acc[4 * (i + NI / 2) + 2 * h + 1] * sxsw), gu_pol);
              }
            }
          }
        }
        if (MODE == 2 && b > 0) {               // per-block flag via the signal warp: one more finished tile
          nbar_sync(1, 128);
          if (tid == 0) {
            ++epi_cnt;
            asm volatile("st.release.cta.shared.s32 [%0], %1;" :: "r"(smem_u32(&s_epi)), "r"(epi_cnt) : "memory");
          }
        }
      } else {
        float* tw = ws + (size_t)tile * M * BN;   // tile-major [m][BN]
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int m = 16 * warp + g + 8 * h;
          if (m < M) {
            #pragma unroll
            for (int i = 0; i < NI; ++i)
              atomicAdd((float2*)(tw + (size_t)m * BN + 8 * i + 2 * c),
                        make_float2(acc[4 * i + 2 * h], acc[4 * i + 2 * h + 1]));
          }
        }
        nbar_sync(1, 128);
        if (tid == 0) {
          __threadfence();
          const int old = atomicAdd(&tile_cnt[tile], k1 - k0);
          const int last = (old + (k1 - k0) == KS);
          if (last) __threadfence();
          s_last = last;
        }
        nbar_sync(1, 128);
        if (s_last) {
          constexpr int Q = HALF / 4;             // float4 groups per half row
          const float4 z4 = make_float4(0.f, 0.f, 0.f, 0.f);
          #pragma unroll 4
          for (int idx = tid; idx < M * Q; idx += 128) {
            const int m = idx / Q, q4 = idx - m * Q;
            float* pg = tw + (size_t)m * BN + 4 * q4;
            const float4 gv = __ldcg((const float4*)pg), uv = __ldcg((const float4*)(pg + HALF));
            *(float4*)pg = z4;
            *(float4*)(pg + HALF) = z4;
            if constexpr (MODE == 1) {
              const uint32_t lo = fp8x2(act_s(gv.x * sxsw, uv.x * sxsw, sv), act_s(gv.y * sxsw, uv.y * sxsw, sv));
              const uint32_t hi = fp8x2(act_s(gv.z * sxsw, uv.z * sxsw, sv), act_s(gv.w * sxsw, uv.w * sxsw, sv));
              *(uint32_t*)(h8 + (size_t)m * n + q0 + 4 * q4) = lo | (hi << 16);
            } else {
              uint8_t* grow = h8 + ((size_t)m * 2 * n + (q0 - qoff) + 4 * q4) * 2;
              *(uint2*)grow = make_uint2(pack_bf16(gv.x * sxsw, gv.y * sxsw), pack_bf16(gv.z * sxsw, gv.w * sxsw));
              *(uint2*)(grow + (size_t)n * 2) =
                  make_uint2(pack_bf16(uv.x * sxsw, uv.y * sxsw), pack_bf16(uv.z * sxsw, uv.w * sxsw));
            }
          }
          if (tid == 0) tile_cnt[tile] = 0;
        }
        nbar_sync(1, 128);                      // s_last is reused by the next piece
        if (MODE == 2 && b > 0 && s_last && tid == 0) { __threadfence(); atomicAdd(&blk_cnt[q0 / b], 1); }
      }
    }
  }
}

// =====================================================================================================================
// Kernel 2: block transform, PDL-launched, cluster of P = B / NC CTAs per (block, token chunk)
// =====================================================================================================================
template <int B, int NC, int TM>
__global__ void __launch_bounds__(128, 1) xform_kernel(
    float* __restrict__ ws, uint8_t* __restrict__ h8,
    const __nv_bfloat16* __restrict__ b1t, const __nv_bfloat16* __restrict__ b2t,
    const float* __restrict__ sxp, const float* __restrict__ swp, const float* __restrict__ sp,
    int* __restrict__ blk_cnt, int* __restrict__ done_cnt, unsigned* __restrict__ err,
    int M, int n, int nb, int target, int nmc)
{
  constexpr int P = B / NC;
  constexpr int RT = TM / 16, KW = 4 / RT;      // row tiles x K parts = 4 warps
  constexpr int KR = B / KW;                    // K range per warp
  constexpr int NT = NC / 8;                    // n8 tiles per CTA
  constexpr int PB = B * 2 + 16;                // padded row pitch in bytes (conflict-free 32-bit fragment loads)
  extern __shared__ __align__(16) uint8_t smem[];
  uint8_t* sB1 = smem;                          // [NC][PB]: B1^T rows col0..col0+NC-1
  uint8_t* sB2 = sB1 + NC * PB;                 // [NC][PB]
  uint8_t* sH = sB2 + NC * PB;                  // [TM][PB]: full h of the block (BF16), filled by all cluster CTAs
  float* sRed = (float*)(sH + TM * PB);         // [4 warps][NT][4][32][2] partials (KW > 1)

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
  const uint32_t rank = cluster_ctarank();
  const int cid = blockIdx.x / P;
  const int j = cid / nmc, mc = cid - j * nmc, m0 = mc * TM;
  const int col0 = (int)rank * NC;

  cluster_arrive_relaxed();                     // phase 0: every CTA of the cluster has started (waited before DSMEM)

  for (int idx = tid; idx < NC * (B / 8); idx += 128) {
    const int r = idx / (B / 8), c8 = idx - r * (B / 8);
    cp_async16(sB1 + r * PB + c8 * 16, b1t + (size_t)(col0 + r) * B + c8 * 8);
    cp_async16(sB2 + r * PB + c8 * 16, b2t + (size_t)(col0 + r) * B + c8 * 8);
  }
  cp_async_commit();
  if (tid == 0) wait_count(&blk_cnt[j], target, err);
  cp_async_wait_all();
  __syncthreads();

  const float sc = __ldg(sxp) * __ldg(swp);
  const int rt = warp % RT, kp = warp / RT;
  const int lr0 = 16 * rt + g, lr1 = lr0 + 8;                 // local rows
  const int r0 = m0 + lr0, r1 = m0 + lr1;
  const bool v0 = r0 < M, v1 = r1 < M;
  const float* G0 = ws + ((size_t)j * M + (v0 ? r0 : 0)) * (size_t)(2 * B);
  const float* G1 = ws + ((size_t)j * M + (v1 ? r1 : 0)) * (size_t)(2 * B);

  // ---- U: g = gate @ B1[:, slice], u = up @ B1[:, slice] ----
  float ag[NT][4], au[NT][4];
  #pragma unroll
  for (int t = 0; t < NT; ++t)
    #pragma unroll
    for (int q = 0; q < 4; ++q) { ag[t][q] = 0.f; au[t][q] = 0.f; }
  const float2 z2 = make_float2(0.f, 0.f);
  #pragma unroll 4
  for (int kk = kp * KR; kk < (kp + 1) * KR; kk += 16) {
    uint32_t Ag[4], Au[4];
    {
      const float2 x00 = v0 ? __ldcg((const float2*)(G0 + kk + 2 * c)) : z2;
      const float2 x10 = v1 ? __ldcg((const float2*)(G1 + kk + 2 * c)) : z2;
      const float2 x01 = v0 ? __ldcg((const float2*)(G0 + kk + 2 * c + 8)) : z2;
      const float2 x11 = v1 ? __ldcg((const float2*)(G1 + kk + 2 * c + 8)) : z2;
      const float2 y00 = v0 ? __ldcg((const float2*)(G0 + B + kk + 2 * c)) : z2;
      const float2 y10 = v1 ? __ldcg((const float2*)(G1 + B + kk + 2 * c)) : z2;
      const float2 y01 = v0 ? __ldcg((const float2*)(G0 + B + kk + 2 * c + 8)) : z2;
      const float2 y11 = v1 ? __ldcg((const float2*)(G1 + B + kk + 2 * c + 8)) : z2;
      Ag[0] = pack_bf16(x00.x, x00.y); Ag[1] = pack_bf16(x10.x, x10.y);
      Ag[2] = pack_bf16(x01.x, x01.y); Ag[3] = pack_bf16(x11.x, x11.y);
      Au[0] = pack_bf16(y00.x, y00.y); Au[1] = pack_bf16(y10.x, y10.y);
      Au[2] = pack_bf16(y01.x, y01.y); Au[3] = pack_bf16(y11.x, y11.y);
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      const uint8_t* bp = sB1 + (t * 8 + g) * PB + (kk + 2 * c) * 2;
      const uint32_t b0 = *(const uint32_t*)bp, b1 = *(const uint32_t*)(bp + 16);
      mma_bf16(ag[t], Ag, b0, b1);
      mma_bf16(au[t], Au, b0, b1);
    }
  }
  if constexpr (KW > 1) {
    float* my = sRed + warp * (NT * 4 * 32 * 2);
    if (kp > 0) {
      #pragma unroll
      for (int t = 0; t < NT; ++t)
        #pragma unroll
        for (int q = 0; q < 4; ++q) *(float2*)(my + ((t * 4 + q) * 32 + lane) * 2) = make_float2(ag[t][q], au[t][q]);
    }
    __syncthreads();
    if (kp == 0) {
      #pragma unroll
      for (int p2 = 1; p2 < KW; ++p2) {
        const float* ot = sRed + (rt + p2 * RT) * (NT * 4 * 32 * 2);
        #pragma unroll
        for (int t = 0; t < NT; ++t)
          #pragma unroll
          for (int q = 0; q < 4; ++q) {
            const float2 v = *(const float2*)(ot + ((t * 4 + q) * 32 + lane) * 2);
            ag[t][q] += v.x; au[t][q] += v.y;
          }
      }
    }
  }
  cluster_wait_acquire();                       // phase 0 complete: all cluster CTAs started
  if (kp == 0) {
    // h = silu(g) * u (FP32, v2 SiLU), BF16, pushed to every CTA's sH at columns col0 + ...
    const uint32_t hb = smem_u32(sH);
    #pragma unroll
    for (int t = 0; t < NT; ++t)
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int lr = h ? lr1 : lr0;
        const float h0 = silu_f(ag[t][2 * h] * sc) * (au[t][2 * h] * sc);
        const float h1 = silu_f(ag[t][2 * h + 1] * sc) * (au[t][2 * h + 1] * sc);
        const uint32_t pk = pack_bf16(h0, h1);
        const uint32_t la = hb + lr * PB + (col0 + t * 8 + 2 * c) * 2;
        #pragma unroll
        for (int dst = 0; dst < P; ++dst) st_cluster_u32(mapa(la, (uint32_t)dst), pk);
      }
  }
  cluster_arrive_release();
  cluster_wait_acquire();                       // phase 1: full h visible in every CTA; all U reads of ws done

  // zero this cluster's ws rows (this CTA's share of the 2B columns) for the next call
  {
    constexpr int CW = 2 * B / P;               // floats per row per CTA (multiple of 4)
    const int rows = min(TM, M - m0);
    for (int idx = tid; idx < rows * (CW / 4); idx += 128) {
      const int r = idx / (CW / 4), q = idx - r * (CW / 4);
      *(float4*)(ws + ((size_t)j * M + m0 + r) * (size_t)(2 * B) + rank * CW + 4 * q) = make_float4(0.f, 0.f, 0.f, 0.f);
    }
  }

  // ---- V: y = h @ B2[:, slice] ----
  float ay[NT][4];
  #pragma unroll
  for (int t = 0; t < NT; ++t)
    #pragma unroll
    for (int q = 0; q < 4; ++q) ay[t][q] = 0.f;
  #pragma unroll 4
  for (int kk = kp * KR; kk < (kp + 1) * KR; kk += 16) {
    uint32_t A[4];
    const uint8_t* ap = sH + lr0 * PB + (kk + 2 * c) * 2;
    A[0] = *(const uint32_t*)ap;
    A[1] = *(const uint32_t*)(ap + 8 * PB);
    A[2] = *(const uint32_t*)(ap + 16);
    A[3] = *(const uint32_t*)(ap + 8 * PB + 16);
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      const uint8_t* bp = sB2 + (t * 8 + g) * PB + (kk + 2 * c) * 2;
      mma_bf16(ay[t], A, *(const uint32_t*)bp, *(const uint32_t*)(bp + 16));
    }
  }
  if constexpr (KW > 1) {
    float* my = sRed + warp * (NT * 4 * 32 * 2);
    if (kp > 0) {
      #pragma unroll
      for (int t = 0; t < NT; ++t)
        #pragma unroll
        for (int q = 0; q < 4; ++q) my[((t * 4 + q) * 32 + lane) * 2] = ay[t][q];
    }
    __syncthreads();
    if (kp == 0) {
      #pragma unroll
      for (int p2 = 1; p2 < KW; ++p2) {
        const float* ot = sRed + (rt + p2 * RT) * (NT * 4 * 32 * 2);
        #pragma unroll
        for (int t = 0; t < NT; ++t)
          #pragma unroll
          for (int q = 0; q < 4; ++q) ay[t][q] += ot[((t * 4 + q) * 32 + lane) * 2];
      }
    }
  }
  if (kp == 0) {
    const float inv_s = 1.0f / __ldg(sp);
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int m = h ? r1 : r0;
      if (m < M) {
        uint8_t* row = h8 + (size_t)m * n + (size_t)j * B + col0;
        #pragma unroll
        for (int t = 0; t < NT; ++t)
          *(uint16_t*)(row + t * 8 + 2 * c) = fp8x2(ay[t][2 * h] * inv_s, ay[t][2 * h + 1] * inv_s);
      }
    }
  }
  __syncthreads();
  if (tid == 0) {
    __threadfence();
    const int old = atomicAdd(done_cnt, 1);
    if (old == (int)gridDim.x - 1) {            // every CTA has passed its wait: reset the block counters
      for (int q = 0; q < nb; ++q) blk_cnt[q] = 0;
      *done_cnt = 0;
      __threadfence();
    }
  }
}


// =====================================================================================================================
// Kernel 2 (v2): persistent, B-stationary transform. Q clusters of P = B / NC CTAs (Q chosen on the host so that every
// cluster is co-resident with the GEMM CTAs); cluster q handles blocks q, q + Q, ... in order, token rows in chunks of
// TM. B1^T / B2^T column slices are loaded once (overlapping kernel 1 through PDL). Warps: RT = TM/16 row tiles x
// CG = 4/RT column groups (no cross-warp reduction). h is double-buffered, so one cluster barrier per chunk suffices.
// =====================================================================================================================
template <int B, int NC, int TM>
__global__ void __launch_bounds__(128, 1) xformp_kernel(
    float* __restrict__ ws, uint8_t* __restrict__ h8,
    const __nv_bfloat16* __restrict__ b1t, const __nv_bfloat16* __restrict__ b2t,
    const float* __restrict__ sxp, const float* __restrict__ swp, const float* __restrict__ sp,
    int* __restrict__ blk_cnt, int* __restrict__ done_cnt, unsigned* __restrict__ err,
    int M, int n, int nb, int target, int Q, unsigned long long* __restrict__ dbg)
{
  constexpr int P = B / NC;
  constexpr int RT = TM / 16, CG = 4 / RT;
  constexpr int NCW = NC / CG, NT = NCW / 8;
  constexpr int KC = NT >= 4 ? 1 : 4 / NT;      // independent accumulator chains along K (latency hiding)
  constexpr int PB = B * 2 + 16;
  constexpr int CW = 2 * B / P;                 // ws floats per row zeroed by this CTA
  constexpr int PA = 4 * B + 16;                // staged A row pitch (gate | up, BF16) in bytes
  constexpr uint32_t HBYTES = TM * B * 2;       // bytes of h received per chunk (P CTAs x TM rows x NC cols x 2 B)
  static_assert(RT * CG == 4 && NT >= 1 && NCW % 8 == 0 && CW % 4 == 0 && (B / 16) % KC == 0, "bad geometry");
  extern __shared__ __align__(16) uint8_t smem[];
  uint8_t* sB1 = smem;                          // [NC][PB]
  uint8_t* sB2 = sB1 + NC * PB;                 // [NC][PB]
  uint8_t* sH = sB2 + NC * PB;                  // [2][TM][PB]
  uint8_t* sA = sH + 2 * TM * PB;               // [TM][PA]: gate | up rows of the chunk, BF16
  __shared__ __align__(8) uint64_t hbar[2];     // per h buffer: complete when all P CTAs' st.async bytes arrived

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
  const uint32_t rank = cluster_ctarank();
  const int q = blockIdx.x / P;
  const int col0 = (int)rank * NC;
  const int rt = warp % RT, cg = warp / RT, wcol = cg * NCW;
  const bool rec = dbg != nullptr && q == 0 && rank == 0 && tid == 0;
  int nrec = 0;
#define FBP_TS(ph) do { if (rec && nrec < 16) { dbg[2 + nrec * 8 + (ph)] = globaltimer(); \
                                                dbg[132 + nrec * 8 + (ph)] = clock64(); } } while (0)
  if (rec) { dbg[0] = globaltimer(); dbg[130] = clock64(); }

  if (tid == 0) {
    mbar_init(&hbar[0], 1); mbar_init(&hbar[1], 1);
    fence_barrier_init();
  }
  cluster_arrive_relaxed();                     // all CTAs started and their mbarriers initialised (waited below)
  for (int idx = tid; idx < NC * (B / 8); idx += 128) {
    const int r = idx / (B / 8), c8 = idx - r * (B / 8);
    cp_async16(sB1 + r * PB + c8 * 16, b1t + (size_t)(col0 + r) * B + c8 * 8);
    cp_async16(sB2 + r * PB + c8 * 16, b2t + (size_t)(col0 + r) * B + c8 * 8);
  }
  cp_async_commit();
  const float sc = __ldg(sxp) * __ldg(swp);
  const float inv_s = 1.0f / __ldg(sp);
  cp_async_wait_all();
  __syncthreads();
  cluster_wait_acquire();
  if (rec) { dbg[1] = globaltimer(); dbg[131] = clock64(); }
  const uint32_t hbar0 = smem_u32(&hbar[0]);   // hbar[1] = hbar0 + 8

  int buf = 0;
  uint32_t hph = 0u;                            // bit b: parity of the next phase of hbar[b]
  // tasks: TM consecutive ws rows (row = block * M + token), so a task covers TM / M blocks when M < TM
  const int R = nb * M, ntask = (R + TM - 1) / TM;
  for (int tk = q; tk < ntask; tk += Q) {
    const int row0 = tk * TM, rows = min(TM, R - row0);
    FBP_TS(0);
    {                                           // one poller (last block), then all blocks confirmed in parallel
      const int jlo = row0 / M, jhi = (row0 + rows - 1) / M;
      if (tid == 0) wait_count(&blk_cnt[jhi], target, err);
      __syncthreads();
      if (tid <= jhi - jlo) wait_count(&blk_cnt[jlo + tid], target, err);
    }
    __syncthreads();
    FBP_TS(1);
    {
      if (tid == 0) mbar_expect_tx(&hbar[buf], HBYTES);
      const int lr0 = 16 * rt + g, lr1 = lr0 + 8;
      const bool v0 = lr0 < rows, v1 = lr1 < rows;
      {
        // stage the task's rows (FP32, contiguous in ws) as BF16 into sA; 16 float4 loads per thread per batch,
        // all issued before use (one L2 round trip per batch)
        constexpr int F4R = 2 * B / 4;
        const int nval = rows * F4R;
        const float4* src = (const float4*)(ws + (size_t)row0 * (size_t)(2 * B));
        for (int base = 0; base < nval; base += 16 * 128) {
          float4 v[16];
          #pragma unroll
          for (int u = 0; u < 16; ++u) {
            const int i = base + u * 128 + tid;
            v[u] = i < nval ? __ldcg(src + i) : make_float4(0.f, 0.f, 0.f, 0.f);
          }
          #pragma unroll
          for (int u = 0; u < 16; ++u) {
            const int i = base + u * 128 + tid;
            if (i < nval) {
              const int r = i / F4R, e = i - r * F4R;
              *(uint2*)(sA + r * PA + e * 8) = make_uint2(pack_bf16(v[u].x, v[u].y), pack_bf16(v[u].z, v[u].w));
            }
          }
        }
      }
      __syncthreads();
      FBP_TS(2);
      float ag[KC][NT][4], au[KC][NT][4];
      #pragma unroll
      for (int k = 0; k < KC; ++k)
        #pragma unroll
        for (int t = 0; t < NT; ++t)
          #pragma unroll
          for (int e = 0; e < 4; ++e) { ag[k][t][e] = 0.f; au[k][t][e] = 0.f; }
      const uint8_t* a0p = sA + lr0 * PA;
      const uint8_t* a1p = sA + lr1 * PA;
      #pragma unroll 1
      for (int k0 = 0; k0 < B; k0 += 16 * KC) {
        #pragma unroll
        for (int k = 0; k < KC; ++k) {
          const int kk = k0 + 16 * k;
          uint32_t Ag[4], Au[4];
          Ag[0] = v0 ? *(const uint32_t*)(a0p + (kk + 2 * c) * 2) : 0u;
          Ag[1] = v1 ? *(const uint32_t*)(a1p + (kk + 2 * c) * 2) : 0u;
          Ag[2] = v0 ? *(const uint32_t*)(a0p + (kk + 2 * c + 8) * 2) : 0u;
          Ag[3] = v1 ? *(const uint32_t*)(a1p + (kk + 2 * c + 8) * 2) : 0u;
          Au[0] = v0 ? *(const uint32_t*)(a0p + (B + kk + 2 * c) * 2) : 0u;
          Au[1] = v1 ? *(const uint32_t*)(a1p + (B + kk + 2 * c) * 2) : 0u;
          Au[2] = v0 ? *(const uint32_t*)(a0p + (B + kk + 2 * c + 8) * 2) : 0u;
          Au[3] = v1 ? *(const uint32_t*)(a1p + (B + kk + 2 * c + 8) * 2) : 0u;
          #pragma unroll
          for (int t = 0; t < NT; ++t) {
            const uint8_t* bp = sB1 + (wcol + t * 8 + g) * PB + (kk + 2 * c) * 2;
            const uint32_t b0 = *(const uint32_t*)bp, b1 = *(const uint32_t*)(bp + 16);
            mma_bf16(ag[k][t], Ag, b0, b1);
            mma_bf16(au[k][t], Au, b0, b1);
          }
        }
      }
      FBP_TS(3);
      // h = silu(g) * u (FP32, v2 SiLU) -> BF16, st.async into sH[buf] of every CTA (signals its hbar[buf])
      uint8_t* hbuf = sH + buf * (TM * PB);
      const uint32_t hb = smem_u32(hbuf);
      #pragma unroll
      for (int t = 0; t < NT; ++t)
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
          float gs0 = 0.f, gs1 = 0.f, us0 = 0.f, us1 = 0.f;
          #pragma unroll
          for (int k = 0; k < KC; ++k) {
            gs0 += ag[k][t][2 * h]; gs1 += ag[k][t][2 * h + 1]; us0 += au[k][t][2 * h]; us1 += au[k][t][2 * h + 1];
          }
          const int lr = h ? lr1 : lr0;
          const uint32_t pk = pack_bf16(silu_f(gs0 * sc) * (us0 * sc), silu_f(gs1 * sc) * (us1 * sc));
          const uint32_t la = hb + lr * PB + (col0 + wcol + t * 8 + 2 * c) * 2;
          #pragma unroll
          for (int dst = 0; dst < P; ++dst)
            st_async_u32(mapa(la, (uint32_t)dst), pk, mapa(hbar0 + 8u * (uint32_t)buf, (uint32_t)dst));
        }
      FBP_TS(4);
      mbar_wait_cluster(&hbar[buf], (hph >> buf) & 1u, err);   // all P CTAs' h slices arrived (=> their U done)
      hph ^= 1u << buf;
      FBP_TS(5);
      for (int idx = tid; idx < rows * (CW / 4); idx += 128) {
        const int r = idx / (CW / 4), e = idx - r * (CW / 4);
        *(float4*)(ws + (size_t)(row0 + r) * (size_t)(2 * B) + rank * CW + 4 * e) = make_float4(0.f, 0.f, 0.f, 0.f);
      }
      float ay[KC][NT][4];
      #pragma unroll
      for (int k = 0; k < KC; ++k)
        #pragma unroll
        for (int t = 0; t < NT; ++t)
          #pragma unroll
          for (int e = 0; e < 4; ++e) ay[k][t][e] = 0.f;
      #pragma unroll 1
      for (int k0 = 0; k0 < B; k0 += 16 * KC) {
        #pragma unroll
        for (int k = 0; k < KC; ++k) {
          const int kk = k0 + 16 * k;
          uint32_t A[4];
          const uint8_t* ap = hbuf + lr0 * PB + (kk + 2 * c) * 2;
          A[0] = *(const uint32_t*)ap;
          A[1] = *(const uint32_t*)(ap + 8 * PB);
          A[2] = *(const uint32_t*)(ap + 16);
          A[3] = *(const uint32_t*)(ap + 8 * PB + 16);
          #pragma unroll
          for (int t = 0; t < NT; ++t) {
            const uint8_t* bp = sB2 + (wcol + t * 8 + g) * PB + (kk + 2 * c) * 2;
            mma_bf16(ay[k][t], A, *(const uint32_t*)bp, *(const uint32_t*)(bp + 16));
          }
        }
      }
      FBP_TS(6);
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        if (h ? v1 : v0) {
          const int rho = row0 + (h ? lr1 : lr0);
          const int jb = rho / M, m = rho - jb * M;
          uint8_t* row = h8 + (size_t)m * n + (size_t)jb * B + col0 + wcol;
          #pragma unroll
          for (int t = 0; t < NT; ++t) {
            float y0 = 0.f, y1 = 0.f;
            #pragma unroll
            for (int k = 0; k < KC; ++k) { y0 += ay[k][t][2 * h]; y1 += ay[k][t][2 * h + 1]; }
            *(uint16_t*)(row + t * 8 + 2 * c) = fp8x2(y0 * inv_s, y1 * inv_s);
          }
        }
      }
      FBP_TS(7);
      if (rec) ++nrec;
      buf ^= 1;
    }
  }
#undef FBP_TS
  __syncthreads();
  if (tid == 0) {
    __threadfence();
    const int old = atomicAdd(done_cnt, 1);
    if (old == (int)gridDim.x - 1) {
      for (int k = 0; k < nb; ++k) blk_cnt[k] = 0;
      *done_cnt = 0;
      __threadfence();
    }
  }
}


// =====================================================================================================================
// Kernel 2 (v4, "dflow"): blockhaar_b's kernel D (dk_kernel, two split-K passes over 16-row tiles x NS columns,
// 8 warps split K) adapted for a per-block dataflow chain. Rows are block-major (r = block * M + token), so the grid
// order follows the GEMM's block order. Pass 1 waits (bounded) for the GEMM tiles of its blocks (blk_cnt), computes
// H = bf16(silu(gate @ B1) * (up @ B1)) and bumps rt_cnt[row tile]; pass 2 waits for rt_cnt[row tile] == B / NS and
// computes h8 = e4m3(H @ B2 / s). Both prefetch their B slice before waiting and trigger their own dependents early;
// all three kernels are chained with programmatic dependent launch. The last pass-2 CTA resets the counters.
// A operands are read with ld.global.cg (they are written by a still-running kernel).
// =====================================================================================================================
__device__ __forceinline__ uint4 ldg_nc_v4f(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(gptr(p)));
  return r;
}
__device__ __forceinline__ uint4 ldg_cg_v4(const void* p) {
  uint4 r;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(gptr(p)));
  return r;
}
template <int B, int NS, bool P1>
__global__ void __launch_bounds__(256) dflow_kernel(
    const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ bt, void* __restrict__ out,
    const float* __restrict__ s_ptr, int n, int nb, int M, int R,
    int* __restrict__ blk_cnt, int blk_target, int* __restrict__ rt_cnt, int* __restrict__ done_cnt,
    unsigned* __restrict__ err)
{
  constexpr int NT = NS / 8, KW = B / 8, NCH = KW / 32, NA = P1 ? 2 : 1;
  __shared__ float red[8][16][NS * NA + 1];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
  const int rt = blockIdx.x;
  const int r0 = rt * 16 + g, n0 = blockIdx.y * NS, kb = warp * KW + 8 * c;

  uint4 av[NA][2][NCH], bv[NT][NCH];
  #pragma unroll
  for (int t = 0; t < NT; ++t)
    #pragma unroll
    for (int ch = 0; ch < NCH; ++ch) bv[t][ch] = ldg_nc_v4f(bt + (size_t)(n0 + 8 * t + g) * B + kb + 32 * ch);
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if constexpr (P1) {                           // one poller (last block), then all blocks confirmed in parallel
    const int rows = min(16, R - rt * 16);
    const int jlo = (rt * 16) / M, jhi = (rt * 16 + rows - 1) / M;
    if (tid == 0) wait_count(&blk_cnt[jhi], blk_target, err);
    __syncthreads();
    if (tid <= jhi - jlo) wait_count(&blk_cnt[jlo + tid], blk_target, err);
  } else {
    if (tid == 0) wait_count(&rt_cnt[rt], B / NS, err);
  }
  __syncthreads();
  #pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int r = r0 + 8 * h;
    if (r < R) {
      const __nv_bfloat16* p;
      if constexpr (P1) { const int j = r / M, m = r - j * M; p = a + (size_t)m * 2 * n + (size_t)j * B + kb; }
      else p = a + (size_t)r * B + kb;
      #pragma unroll
      for (int o = 0; o < NA; ++o)
        #pragma unroll
        for (int ch = 0; ch < NCH; ++ch) av[o][h][ch] = ldg_cg_v4(p + (size_t)o * n + 32 * ch);
    } else {
      #pragma unroll
      for (int o = 0; o < NA; ++o)
        #pragma unroll
        for (int ch = 0; ch < NCH; ++ch) av[o][h][ch] = make_uint4(0, 0, 0, 0);
    }
  }
  float acc[NA][NT][4];
  #pragma unroll
  for (int o = 0; o < NA; ++o)
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[o][t][0] = acc[o][t][1] = acc[o][t][2] = acc[o][t][3] = 0.f;
  #pragma unroll
  for (int ch = 0; ch < NCH; ++ch)
    #pragma unroll
    for (int t = 0; t < NT; ++t)
      #pragma unroll
      for (int o = 0; o < NA; ++o) {
        uint32_t A0[4] = {av[o][0][ch].x, av[o][1][ch].x, av[o][0][ch].y, av[o][1][ch].y};
        uint32_t A1[4] = {av[o][0][ch].z, av[o][1][ch].z, av[o][0][ch].w, av[o][1][ch].w};
        mma_bf16(acc[o][t], A0, bv[t][ch].x, bv[t][ch].y);
        mma_bf16(acc[o][t], A1, bv[t][ch].z, bv[t][ch].w);
      }
  #pragma unroll
  for (int o = 0; o < NA; ++o)
    #pragma unroll
    for (int t = 0; t < NT; ++t)
      #pragma unroll
      for (int e = 0; e < 4; ++e)
        red[warp][g + 8 * (e >> 1)][(8 * t + 2 * c + (e & 1)) * NA + o] = acc[o][t][e];
  __syncthreads();
  for (int it = tid; it < 8 * NS; it += 256) {
    const int row = it / (NS / 2), col = 2 * (it - row * (NS / 2));
    const int r = rt * 16 + row;
    float v[2][NA];
    #pragma unroll
    for (int e = 0; e < 2; ++e)
      #pragma unroll
      for (int o = 0; o < NA; ++o) {
        float sacc = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) sacc += red[w][row][(col + e) * NA + o];
        v[e][o] = sacc;
      }
    if (r < R) {
      if constexpr (P1) {
        *(uint32_t*)((__nv_bfloat16*)out + (size_t)r * B + n0 + col) =
            pack_bf16(silu_f(v[0][0]) * v[0][1], silu_f(v[1][0]) * v[1][1]);
      } else {
        const float inv_s = 1.0f / __ldg(s_ptr);
        const int j = r / M, m = r - j * M;
        *(uint16_t*)((uint8_t*)out + (size_t)m * n + (size_t)j * B + n0 + col) = fp8x2(v[0][0] * inv_s, v[1][0] * inv_s);
      }
    }
  }
  __syncthreads();
  if (tid == 0) {
    __threadfence();
    if constexpr (P1) {
      atomicAdd(&rt_cnt[rt], 1);
    } else {
      const int old = atomicAdd(done_cnt, 1);
      if (old == (int)(gridDim.x * gridDim.y) - 1) {   // every CTA of both passes is past its wait
        for (int k = 0; k < nb; ++k) blk_cnt[k] = 0;
        for (int k = 0; k < (int)gridDim.x; ++k) rt_cnt[k] = 0;
        *done_cnt = 0;
        __threadfence();
      }
    }
  }
}
}  // namespace fbp

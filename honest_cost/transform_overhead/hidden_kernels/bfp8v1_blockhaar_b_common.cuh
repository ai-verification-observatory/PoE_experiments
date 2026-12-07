// bfp8v1_blockhaar_b_common.cuh: verbatim copy of bfp8_blockhaar_b_common.cuh (protocol v1)
// bfp8_blockhaar_b: shared device helpers (PTX wrappers for mbarrier, TMA, wgmma, conversions).
#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace bfb {

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

__device__ __forceinline__ void mbar_init(uint64_t* b, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(tx) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory");
}
// Hang guard (no trap): a wait that has not completed after ~2 s sets g_bfb_timeout and returns, and every later wait
// (any launch) returns after at most 1024 more polls once the flag is set. Control flow stays the same, so named
// barriers still pair up and the kernel finishes with wrong results (the check fails, timeout_flag() reports it) instead
// of hanging the GPU. The flag is sticky until the host resets it (timeout_flag(1)). The fast path is one try_wait; the
// slow path lives in the same inline PTX block (scoped temporaries only), so it costs no registers at the call site
// beyond the barrier address.
__device__ unsigned int g_bfb_timeout = 0;
#define BFB_WAIT_ASM(SEM)                                                                                               \
  asm volatile("{\n .reg .pred p;\n .reg .u64 t0, t1;\n .reg .u32 i, f;\n"                                          \
               " mbarrier.try_wait.parity" SEM ".shared::cta.b64 p, [%0], %1;\n"                                    \
               " @p bra DONE%=;\n"                                                                                     \
               " mov.u64 t0, %%globaltimer;\n mov.u32 i, 0;\n"                                                         \
               "LOOP%=:\n"                                                                                              \
               " mbarrier.try_wait.parity" SEM ".shared::cta.b64 p, [%0], %1;\n"                                    \
               " @p bra DONE%=;\n"                                                                                     \
               " add.u32 i, i, 1;\n and.b32 f, i, 1023;\n setp.ne.u32 p, f, 0;\n @p bra LOOP%=;\n"                     \
               " ld.volatile.global.u32 f, [%2];\n setp.ne.u32 p, f, 0;\n @p bra DONE%=;\n"                             \
               " mov.u64 t1, %%globaltimer;\n sub.u64 t1, t1, t0;\n setp.lt.u64 p, t1, 2000000000;\n @p bra LOOP%=;\n" \
               " atom.global.exch.b32 f, [%2], 1;\n"                                                                  \
               "DONE%=:\n}"                                                                                             \
               :: "r"(smem_u32(b)), "r"(parity), "l"((uint64_t)__cvta_generic_to_global(&g_bfb_timeout)) : "memory")
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) { BFB_WAIT_ASM(""); }
__device__ __forceinline__ void fence_barrier_init() {
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__device__ __forceinline__ void prefetch_tmap(const CUtensorMap* m) {
  asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)m) : "memory");
}
__device__ __forceinline__ void tma_load_2d(void* dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
               :: "r"(smem_u32(dst)), "l"((uint64_t)m), "r"(smem_u32(bar)), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void tma_load_3d(void* dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];"
               :: "r"(smem_u32(dst)), "l"((uint64_t)m), "r"(smem_u32(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}


// wgmma shared-memory matrix descriptor: K-major, swizzled (layout 1 = 128B, 2 = 64B, 3 = 32B), SBO = 8-row group stride
__device__ __forceinline__ uint64_t make_desc(uint32_t saddr, uint32_t sbo_bytes, uint32_t layout) {
  uint64_t d = 0;
  d |= (uint64_t)((saddr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;                        // LBO: unused for swizzled K-major
  d |= (uint64_t)((sbo_bytes >> 4) & 0x3FFF) << 32;
  d |= (uint64_t)layout << 62;
  return d;
}

// named barriers (id 0 is __syncthreads): sync waits for cnt threads, arrive only signals
__device__ __forceinline__ void nbar_sync(int id, int cnt) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(cnt) : "memory"); }
__device__ __forceinline__ void nbar_arrive(int id, int cnt) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(cnt) : "memory"); }

__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }

// SiLU in FP32 exactly as baseline v2: x * rcp(1 + ex2(-x log2 e)) (ex2.approx + rcp.approx, two MUFU ops).
__device__ __forceinline__ float silu_f(float x) {
  float e, r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(x * -1.4426950408889634f));
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.0f + e));
  return x * r;
}
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
// four floats -> four e4m3 bytes (a at the lowest address), saturating to +-448 (= clamp then convert)
__device__ __forceinline__ uint32_t fp8x4(float a, float b, float c, float d) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(b), "f"(a));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(d), "f"(c));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ void st_global_v4(void* p, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
  asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(p), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}
__device__ __forceinline__ void st_global_v2(void* p, uint32_t a, uint32_t b) {
  asm volatile("st.global.v2.u32 [%0], {%1, %2};" :: "l"(p), "r"(a), "r"(b) : "memory");
}

// ---- programmatic dependent launch (PDL) between the two passes of the two-pass paths (D1 -> D2q, G/GT pass A -> G
// pass B). trigger: this CTA allows the dependent grid to be scheduled; wait: block until the prerequisite grid has
// completed and its memory is visible (a no-op when the grid was launched without the PDL attribute).
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
// the same wait, made data-dependent on `dep` (a value computed from earlier loads) so that ptxas cannot hoist it above
// those loads: the wait executes on both branches (p and !p), so it always happens, whatever dep is
__device__ __forceinline__ void pdl_wait_after(uint32_t dep) {
  asm volatile("{\n .reg .pred p;\n setp.eq.u32 p, %0, 0;\n @p griddepcontrol.wait;\n @!p griddepcontrol.wait;\n}"
               :: "r"(dep) : "memory");
}

// ---- clusters ----
__device__ __forceinline__ uint32_t cluster_ctarank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}
__device__ __forceinline__ void cluster_sync_all() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
// st.shared::cluster of one float to the same shared-memory offset in CTA `rank` of the cluster
__device__ __forceinline__ void st_cluster_f32(const float* local, uint32_t rank, float v) {
  uint32_t ra;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(smem_u32(local)), "r"(rank));
  asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(ra), "f"(v) : "memory");
}

// ---- block-scaled FP8 output stage (1 x 128 groups, README.md) ----
// amax over the lanes of a quad (xor 1, 2: the four threads holding one accumulator row) and, with ROWS = 2 / 4,
// over 2 / 4 consecutive accumulator rows (lanes 4 / 4, 8 apart). All 32 lanes must execute it (full mask).
template <int ROWS>
__device__ __forceinline__ float group_max(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
  if constexpr (ROWS >= 2) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
  if constexpr (ROWS >= 4) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
  return v;
}
__device__ __forceinline__ float amax2(float m, float a, float b) { return fmaxf(m, fmaxf(fabsf(a), fabsf(b))); }
// s = max(amax, 1e-10) / 448, computed as max(amax, 1e-10) * fp32(1 / 448) (within 1 ulp of the IEEE quotient; no
// division subroutine call); inv = 448 / max(amax, 1e-10) via rcp.approx (the quantisation multiplier: y * inv, then
// cvt.rn.satfinite clamps to +-448)
__device__ __forceinline__ float group_inv(float amax) { return __fdividef(448.0f, fmaxf(amax, 1e-10f)); }
__device__ __forceinline__ float group_scale(float amax) { return fmaxf(amax, 1e-10f) * (1.0f / 448.0f); }
// token-major scale store hs[gi * ld + m]; every caller has already checked m < M and gi < n / 128; the index is
// predicated again by lim = (n / 128 - 1) * ld + M (host-checked against the tensor's storage)
__device__ __forceinline__ void st_scale(float* hs, int gi, int ld, int m, long long lim, float s) {
  const long long idx = (long long)gi * ld + m;
  if (idx >= 0 && idx < lim) hs[idx] = s;
}

}  // namespace bfb

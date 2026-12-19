// bfp8_fused_g: the chained transform of bfp8_fused at 64-token tiles for b >= 512 (per-tensor design p,
// in the block format): kernel G of bfp8_blockhaar_b (2026-11-04), COPIED from
// bfp8_blockhaar_b_common.cuh, _gemm.cu, _hostcommon.cuh, _host.cu (snapshot of 14:45 UTC; files last changed 13:21-
// 13:37 UTC) with one change, marked "[bfp8_fused change]" in gemm_kernel's producer: pass A also waits for the
// prerequisite grid (griddepcontrol.wait) before its first gate/up load, after optionally loading its constant B1
// tiles, so that it can be PDL-launched behind bfp8_fused's MODE 4 GEMM. The wgmma wrappers are the static output of
// bfp8_blockhaar_b._gen_wgmma (SS forms, N = 64, 128, 256). Built as its own extension by bfp8_fused._load_g().
// bfp8_blockhaar_b: shared device helpers (PTX wrappers for mbarrier, TMA, wgmma, conversions).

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

namespace bfb {
template <int N> __device__ __forceinline__ void wgmma_ss(float* d, uint64_t da, uint64_t db, int sc);
template <int N> __device__ __forceinline__ void fence_acc(float* d);
template <> __device__ __forceinline__ void wgmma_ss<64>(float* d, uint64_t da, uint64_t db, int sc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]) : "l"(da), "l"(db), "r"(sc));
}
template <> __device__ __forceinline__ void fence_acc<64>(float* d) {
  asm volatile("" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]) :: "memory");
}
template <> __device__ __forceinline__ void wgmma_ss<128>(float* d, uint64_t da, uint64_t db, int sc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]) : "l"(da), "l"(db), "r"(sc));
}
template <> __device__ __forceinline__ void fence_acc<128>(float* d) {
  asm volatile("" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]) :: "memory");
}
template <> __device__ __forceinline__ void wgmma_ss<256>(float* d, uint64_t da, uint64_t db, int sc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %130, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, %128, %129, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127]) : "l"(da), "l"(db), "r"(sc));
}
template <> __device__ __forceinline__ void fence_acc<256>(float* d) {
  asm volatile("" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127]) :: "memory");
}
}  // namespace bfb
// bfp8_blockhaar_b, kernel G: persistent warp-specialised wgmma GEMM over the b-wide block view, used as two passes for large b:
//   SWIGLU: H = silu(gate @ B1) * (up @ B1)   (A operands from the 3-D gate/up maps, BF16 H out, natural column order)
//   FP8:    Y = H @ B2 (A operand = H as an [R, b] matrix), then per (token, 128-channel group) of Y:
//           s = max(amax |Y|, 1e-10) / 448, h8 = e4m3(sat(Y * 448 / max(amax, 1e-10))), hs[g * ld + t] = s.
//           A group is 128 consecutive output columns of one GEMM row = 16 accumulator column octets of the
//           row's quad (BN >= 128, so a group never spans two N tiles; host-checked).
// CTA tile: NWG x 64 rows (one 64-row unit per consumer warpgroup) x BN columns, K loop over b in blocks of 64.
// B operands are stored K-major with columns permuted within each 64-wide block so that each thread's outputs are contiguous.
namespace bfb {

// PP (ping-pong, NWG = 2): the consumer warpgroups take alternate tiles of 64 rows each; the stage ring is filled in
// tile order, so their mainloops follow each other and one's epilogue overlaps the other's wgmma. Otherwise the
// NWG warpgroups share every stage (cooperative, CTA tile NWG x 64 rows).
template <int BN, int NWG, bool SWIGLU, int S, bool PP>
__global__ void __launch_bounds__(128 * (NWG + 1), 1) gemm_kernel(
    const __grid_constant__ CUtensorMap tm_a0, const __grid_constant__ CUtensorMap tm_a1,
    const __grid_constant__ CUtensorMap tm_b,
    void* __restrict__ out, float* __restrict__ hs, int ld, long long hs_lim,
    int M, int nb, int b, int T, int J, int n_jt, int n_units, int n_ntiles, int num_tiles, int pre)
{
  constexpr int NA = SWIGLU ? 2 : 1;
  constexpr int A_SUB = 64 * 128;                  // 64 rows x 64 K x 2 B
  constexpr int AW = PP ? 1 : NWG;                 // row units per stage
  constexpr int A_BYTES = AW * NA * A_SUB;
  constexpr int B_BYTES = BN * 128;
  constexpr int STAGE = A_BYTES + B_BYTES;
  constexpr int NACC = BN / 2;
  const int KB = b / 64;
  const int R = M * nb;

  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  __shared__ __align__(8) uint64_t full_bar[S], empty_bar[S];

  const int wg = threadIdx.x / 128;
  if constexpr (SWIGLU) pdl_trigger();             // pass A: let pass B's CTAs be scheduled (they wait for this grid)
  if (threadIdx.x == 0) {
    for (int s = 0; s < S; ++s) { mbar_init(&full_bar[s], 1); mbar_init(&empty_bar[s], AW * 4); }
    fence_barrier_init();
    prefetch_tmap(&tm_a0); if (SWIGLU) prefetch_tmap(&tm_a1); prefetch_tmap(&tm_b);
  }
  __syncthreads();

  if (wg == 0) {
    if (threadIdx.x == 0) {
      // pass B: with pre != 0, the B operand (B2, constant) of this CTA's first npre <= S stages is loaded before
      // griddepcontrol.wait (under PDL it overlaps pass A); every H (pass A output) load comes after the wait. Stages
      // it < npre are first uses (phase 0): their expect_tx (whole STAGE) is issued here, their A loads in the main loop.
      // [bfp8_fused change: the B-operand prefetch and the PDL wait now apply to BOTH passes. Pass A is launched
      // under PDL behind bfp8_fused's MODE 4 GEMM: its B1 tiles (constant) may load first, every gate/up load
      // comes after griddepcontrol.wait (the GEMM grid complete and its gu stores visible). Pass B as before.]
      int npre = 0;
      for (int tile = blockIdx.x; pre && tile < num_tiles && npre < S; tile += gridDim.x) {
        const int up = tile / n_ntiles, nt = tile - up * n_ntiles;
        (void)up;
        for (int kb = 0; kb < KB && npre < S; ++kb, ++npre) {
          mbar_expect_tx(&full_bar[npre], STAGE);
          tma_load_2d(smem + npre * STAGE + A_BYTES, &tm_b, &full_bar[npre], kb * 64, nt * BN);
        }
      }
      pdl_wait();                                  // pass A: gu (the GEMM's output); pass B: H (pass A's output)
      int it = 0;
      for (int tile = blockIdx.x; tile < num_tiles; tile += gridDim.x) {
        const int up = tile / n_ntiles, nt = tile - up * n_ntiles;
        for (int kb = 0; kb < KB; ++kb, ++it) {
          const int s = it % S, k = it / S;
          uint8_t* st = smem + s * STAGE;
          if (it >= npre) {
            if (k > 0) mbar_wait(&empty_bar[s], (k - 1) & 1);
            mbar_expect_tx(&full_bar[s], STAGE);
          }
          #pragma unroll
          for (int w = 0; w < AW; ++w) {
            const int u = up * AW + w;
            if constexpr (SWIGLU) {
              const int mt = u / n_jt, jt = u - mt * n_jt;
              tma_load_3d(st + (w * 2) * A_SUB, &tm_a0, &full_bar[s], kb * 64, jt * J, mt * T);
              tma_load_3d(st + (w * 2 + 1) * A_SUB, &tm_a1, &full_bar[s], kb * 64, jt * J, mt * T);
            } else {
              tma_load_2d(st + w * A_SUB, &tm_a0, &full_bar[s], kb * 64, u * 64);
            }
          }
          if (it >= npre) tma_load_2d(st + A_BYTES, &tm_b, &full_bar[s], kb * 64, nt * BN);
        }
      }
    }
    return;
  }

  const int cw = wg - 1;
  const int wi = (threadIdx.x / 32) & 3, lane = threadIdx.x & 31, g = lane >> 2, c = lane & 3;
  const uint32_t sbase = smem_u32(smem);
  static_assert(SWIGLU || BN % 128 == 0, "gemm_kernel: the FP8 pass needs whole 128-column groups per N tile");

  // PP: a warpgroup starts its mainloop only after the other one has issued its previous mainloop (named barriers 1:
  // 0 -> 1, 2: 1 -> 0). Besides ordering the tensor work, this keeps every full-barrier wait at most one phase ahead.
  const int cnt = (num_tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
  for (int i = PP ? cw : 0;; i += PP ? 2 : 1) {
    const int tile = blockIdx.x + i * gridDim.x;
    if (tile >= num_tiles) break;
    const int up = tile / n_ntiles, nt = tile - up * n_ntiles;
    const int u = PP ? up : up * NWG + cw;
    float acc0[NACC], acc1[SWIGLU ? NACC : 2];
    int prev_s = 0;
    int it = i * KB;
    if (PP && i > 0) nbar_sync(cw == 0 ? 2 : 1, 256);
    for (int kb = 0; kb < KB; ++kb, ++it) {
      const int s = it % S, k = it / S;
      mbar_wait(&full_bar[s], k & 1);
      const uint32_t st = sbase + s * STAGE;
      const uint32_t a0 = st + (PP ? 0 : cw) * NA * A_SUB, bb = st + A_BYTES;
      wg_fence();
      #pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const uint64_t db = make_desc(bb + ks * 32, 1024, 1);
        const int sc = (kb | ks) != 0;
        wgmma_ss<BN>(acc0, make_desc(a0 + ks * 32, 1024, 1), db, sc);
        if constexpr (SWIGLU) wgmma_ss<BN>(acc1, make_desc(a0 + A_SUB + ks * 32, 1024, 1), db, sc);
      }
      wg_commit();
      if (kb > 0) {
        wg_wait<1>();
        __syncwarp();
        if (lane == 0) mbar_arrive(&empty_bar[prev_s]);
      }
      prev_s = s;
    }
    if (PP && i + 1 < cnt) nbar_arrive(cw == 0 ? 1 : 2, 256);
    wg_wait<0>();
    fence_acc<BN>(acc0);
    if constexpr (SWIGLU) fence_acc<BN>(acc1);
    __syncwarp();
    if (lane == 0) mbar_arrive(&empty_bar[prev_s]);

    #pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int lr = 16 * wi + g + 8 * half;
      const int ro = 2 * half;
      if constexpr (SWIGLU) {
        const int mt = u / n_jt, jt = u - mt * n_jt;
        const int t = lr / J, jj = lr - t * J;
        const int m = mt * T + t, j = jt * J + jj;
        if (m < M && j < nb) {
          uint8_t* rowp = (uint8_t*)out + ((size_t)m * nb + j) * (size_t)b * 2 + (size_t)nt * BN * 2;
          #pragma unroll
          for (int q = 0; q < BN / 64; ++q) {
            uint32_t w[8];
            #pragma unroll
            for (int tt = 0; tt < 8; ++tt) {
              const int idx = 4 * (8 * q + tt) + ro;
              w[tt] = pack_bf16(silu_f(acc0[idx]) * acc1[idx], silu_f(acc0[idx + 1]) * acc1[idx + 1]);
            }
            st_global_v4(rowp + 128 * q + 32 * c, w[0], w[1], w[2], w[3]);
            st_global_v4(rowp + 128 * q + 32 * c + 16, w[4], w[5], w[6], w[7]);
          }
        }
      } else {
        const int r = u * 64 + lr;
        const int m = r / nb, j = r - m * nb;
        #pragma unroll
        for (int k = 0; k < BN / 128; ++k) {          // group k of this N tile: octets i = 16 k .. 16 k + 15
          float am = 0.0f;
          #pragma unroll
          for (int ii = 16 * k; ii < 16 * k + 16; ++ii) am = amax2(am, acc0[4 * ii + ro], acc0[4 * ii + ro + 1]);
          am = group_max<1>(am);
          const float inv = group_inv(am);
          if (r < R) {
            uint8_t* rowp = (uint8_t*)out + (size_t)r * b + (size_t)nt * BN;
            #pragma unroll
            for (int q = 2 * k; q < 2 * k + 2; ++q) {
              uint32_t w[4];
              #pragma unroll
              for (int jw = 0; jw < 4; ++jw) {
                const int i0 = 8 * q + 2 * jw;
                w[jw] = fp8x4(acc0[4 * i0 + ro] * inv, acc0[4 * i0 + ro + 1] * inv,
                              acc0[4 * (i0 + 1) + ro] * inv, acc0[4 * (i0 + 1) + ro + 1] * inv);
              }
              st_global_v4(rowp + 64 * q + 16 * c, w[0], w[1], w[2], w[3]);
            }
            if (c == 0) st_scale(hs, (j * b + nt * BN) / 128 + k, ld, m, hs_lim, group_scale(am));
          }
        }
      }
    }
  }
}

}  // namespace bfb

// bfp8_blockhaar_b: host helpers shared by all extensions (tensor maps, smem attribute)
#include <ATen/cuda/CUDAContext.h>
#include <cudaTypedefs.h>
#include <algorithm>

namespace bfb {
static PFN_cuTensorMapEncodeTiled_v12000 encode_fn() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    void* p = nullptr;
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
    TORCH_CHECK(p != nullptr && q == cudaDriverEntryPointSuccess, "cuTensorMapEncodeTiled not available");
    fn = (PFN_cuTensorMapEncodeTiled_v12000)p;
  }
  return fn;
}
static CUtensorMap make_map(const void* ptr, int rank, const cuuint64_t* dims, const cuuint64_t* strides,
                            const cuuint32_t* box, CUtensorMapSwizzle sw) {
  CUtensorMap m;
  cuuint32_t es[3] = {1, 1, 1};
  CUresult r = encode_fn()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, rank, const_cast<void*>(ptr), dims, strides, box, es,
                           CU_TENSOR_MAP_INTERLEAVE_NONE, sw, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                           CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
  return m;
}
// gate / up of gu (M x 2n) viewed as [M][nb][b], box {bk, J, T}
static void gate_up_maps(const torch::Tensor& gu, int M, int n, int b, int bk, int T, int J, CUtensorMapSwizzle sw,
                         CUtensorMap& tg, CUtensorMap& tu) {
  const int nb = n / b;
  cuuint64_t dims[3] = {(cuuint64_t)b, (cuuint64_t)nb, (cuuint64_t)M};
  cuuint64_t strides[2] = {(cuuint64_t)b * 2, (cuuint64_t)n * 4};
  cuuint32_t box[3] = {(cuuint32_t)bk, (cuuint32_t)J, (cuuint32_t)T};
  const char* base = (const char*)gu.data_ptr();
  tg = make_map(base, 3, dims, strides, box, sw);
  tu = make_map(base + (size_t)n * 2, 3, dims, strides, box, sw);
}
// a row-major [rows][cols] BF16 matrix, box {bk, box_rows}
static CUtensorMap mat_map(const void* p, int rows, int cols, int bk, int box_rows, CUtensorMapSwizzle sw) {
  cuuint64_t d[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
  cuuint64_t s[1] = {(cuuint64_t)cols * 2};
  cuuint32_t bx[2] = {(cuuint32_t)bk, (cuuint32_t)box_rows};
  return make_map(p, 2, d, s, bx, sw);
}

template <typename K>
static void set_smem(K kern, int smem) {
  TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess,
              "cudaFuncSetAttribute failed");
}

// launch with the programmatic-stream-serialization attribute when pdl is true (the kernel may then start before the
// previous kernel in the stream has finished; it calls pdl_wait() before reading that kernel's output)
template <typename... KArgs, typename... Args>
static void launch_ex(void (*kern)(KArgs...), dim3 grid, dim3 block, int smem, cudaStream_t stream, bool pdl,
                      Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid; cfg.blockDim = block; cfg.dynamicSmemBytes = smem; cfg.stream = stream;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = pdl ? 1 : 0;
  TORCH_CHECK(cudaLaunchKernelEx(&cfg, kern, static_cast<KArgs>(args)...) == cudaSuccess, "cudaLaunchKernelEx failed");
}

// The scale tensor hs (README.md): FP32, logical (M, n / 128), element (t, g) at hs.data_ptr() + g * ld + t,
// ld = hs.stride(1) >= M. Checked again here (the Python module checks first); returns the store bound
// lim = (n / 128 - 1) * ld + M, which every kernel's scale store is predicated on.
struct ScaleOut { float* p; int ld; long long lim; };
static ScaleOut scale_out(const torch::Tensor& hs, int M, int n) {
  TORCH_CHECK(hs.is_cuda() && hs.scalar_type() == torch::kFloat32 && hs.dim() == 2, "hs: CUDA float32 2-D tensor");
  TORCH_CHECK(hs.size(0) == M && hs.size(1) == n / 128 && n % 128 == 0, "hs: shape must be (M, n / 128)");
  TORCH_CHECK(hs.stride(0) == 1 && hs.stride(1) >= M && hs.stride(1) < (1ll << 31), "hs: strides must be (1, ld >= M)");
  const long long ld = hs.stride(1);
  const long long lim = (long long)(n / 128 - 1) * ld + M;
  TORCH_CHECK(lim < (1ll << 31), "hs: index range exceeds 32 bits");
  const long long avail = (long long)(hs.storage().nbytes() / 4) - (long long)hs.storage_offset();
  TORCH_CHECK(avail >= lim, "hs: storage too small for its layout");
  TORCH_CHECK(((uintptr_t)hs.data_ptr()) % 4 == 0, "hs: 4-byte alignment");
  return ScaleOut{hs.data_ptr<float>(), (int)ld, lim};
}

// gu (M x 2n BF16), h8 (M x n FP8): dtypes, contiguity, shapes, 32-bit element range, 16-byte alignment
static void check_common(const torch::Tensor& gu, const torch::Tensor& h8, int b) {
  TORCH_CHECK(gu.is_cuda() && h8.is_cuda() && gu.scalar_type() == torch::kBFloat16 && h8.scalar_type() == torch::kFloat8_e4m3fn,
              "gu bf16 / h8 e4m3 on CUDA");
  TORCH_CHECK(gu.dim() == 2 && h8.dim() == 2 && gu.is_contiguous() && h8.is_contiguous(), "gu, h8: contiguous 2-D");
  const int64_t M = h8.size(0), n = h8.size(1);
  TORCH_CHECK(M >= 1 && gu.size(0) == M && gu.size(1) == 2 * n && n % b == 0 && n % 128 == 0, "gu / h8 shapes");
  TORCH_CHECK(M * 2 * n < (1ll << 31), "32-bit element indexing");
  TORCH_CHECK(((uintptr_t)gu.data_ptr()) % 16 == 0 && ((uintptr_t)h8.data_ptr()) % 16 == 0, "16-byte alignment");
}
static void check_mat(const torch::Tensor& t, int b) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == torch::kBFloat16 && t.dim() == 2 && t.size(0) == b && t.size(1) == b &&
              t.is_contiguous() && ((uintptr_t)t.data_ptr()) % 16 == 0, "transform matrix: contiguous b x b bf16, 16-B aligned");
}

}  // namespace bfb

// hang-guard flag of this extension (see mbar_wait_slow); optionally reset it
int64_t timeout_flag(int64_t reset) {
  unsigned int v = 0;
  TORCH_CHECK(cudaMemcpyFromSymbol(&v, bfb::g_bfb_timeout, sizeof(v)) == cudaSuccess, "timeout_flag: read failed");
  if (reset) {
    const unsigned int z = 0;
    TORCH_CHECK(cudaMemcpyToSymbol(bfb::g_bfb_timeout, &z, sizeof(z)) == cudaSuccess, "timeout_flag: reset failed");
  }
  return (int64_t)v;
}

namespace bfb {
template <int BN, int NWG, bool SWIGLU, bool PP = false>
static void launch_gemm(const CUtensorMap& ta0, const CUtensorMap& ta1, const CUtensorMap& tb, void* out, const ScaleOut& so,
                        int M, int nb, int b, int T, int J, int n_jt, int n_units, int grid_max, cudaStream_t stream,
                        bool pdl = false, int pre = 0) {
  constexpr int STAGE = (PP ? 1 : NWG) * (SWIGLU ? 2 : 1) * 64 * 128 + BN * 128;
  constexpr int S0 = (200 * 1024) / STAGE;
  constexpr int S = S0 > 8 ? 8 : S0;
  constexpr int smem = S * STAGE + 1024;
  static bool init = false;
  if (!init) { set_smem(gemm_kernel<BN, NWG, SWIGLU, S, PP>, smem); init = true; }
  TORCH_CHECK(b % BN == 0, "gemm: b % BN");
  const int n_ntiles = b / BN;
  const int units = PP ? n_units : (n_units + NWG - 1) / NWG;
  const long long num_tiles_l = (long long)units * n_ntiles;
  TORCH_CHECK(num_tiles_l < (1ll << 31), "gemm: tile count");
  const int num_tiles = (int)num_tiles_l;
  const int grid = std::min(num_tiles, grid_max);
  launch_ex(gemm_kernel<BN, NWG, SWIGLU, S, PP>, dim3(grid), dim3(128 * (NWG + 1)), smem, stream, pdl,
            ta0, ta1, tb, out, so.p, so.ld, so.lim, M, nb, b, T, J, n_jt, n_units, n_ntiles, num_tiles, pre);
}
}  // namespace bfb

// bfp8_fused chain (README.md "Fused", b >= 512 at 64-token tiles): after bfp8_fused's MODE 4 GEMM wrote gu, the two
// passes of kernel G: pass A H = silu(gate @ B1p) * (up @ B1p) (BF16 scratch H), launched under PDL behind the GEMM
// (pdlA), pass B Y = H @ B2p -> 1 x 128 quantisation (h8, hs), launched under PDL behind pass A (as in
// bfp8_blockhaar_b's split_run with passes = 3). preA / preB: B tiles of the first stages loaded before the PDL wait.
void g_run(torch::Tensor gu, torch::Tensor h8, torch::Tensor hs, torch::Tensor b1p, torch::Tensor b2p,
           torch::Tensor H, int64_t T, int64_t J, int64_t bnA, int64_t nwgA, int64_t bnB, int64_t nwgB,
           int64_t grid_max, int64_t pdlA, int64_t preA, int64_t preB) {
  using namespace bfb;
  const int b = b1p.size(0);
  check_common(gu, h8, b); check_mat(b1p, b); check_mat(b2p, b);
  const int M = h8.size(0), n = h8.size(1), nb = n / b, R = M * nb;
  TORCH_CHECK(b % 128 == 0 && b >= 256, "g_run: b in 256..1024");
  TORCH_CHECK(H.is_cuda() && H.scalar_type() == torch::kBFloat16 && H.is_contiguous() && H.numel() >= (int64_t)M * n &&
              ((uintptr_t)H.data_ptr()) % 16 == 0, "g_run: H scratch (M x n bf16, contiguous, 16-B aligned)");
  TORCH_CHECK(T * J == 64 && T >= 1 && J >= 1, "g_run: tile T x J = 64 rows");
  TORCH_CHECK(grid_max >= 1 && grid_max <= 132, "g_run: grid");
  const ScaleOut so = scale_out(hs, M, n);
  const CUtensorMapSwizzle sw = CU_TENSOR_MAP_SWIZZLE_128B;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  {
    CUtensorMap tg, tu;
    gate_up_maps(gu, M, n, b, 64, T, J, sw, tg, tu);
    TORCH_CHECK(bnA <= b, "g_run: bnA");
    CUtensorMap tb = mat_map(b1p.data_ptr(), b, b, 64, bnA, sw);
    const int n_jt = (nb + J - 1) / J, n_units = n_jt * ((M + T - 1) / T);
    void* o = H.data_ptr();
    const bool pl = pdlA != 0;
    const int pre = preA != 0;
    if (bnA == 128 && nwgA == 22) launch_gemm<128, 2, true, true>(tg, tu, tb, o, so, M, nb, b, T, J, n_jt, n_units, grid_max, stream, pl, pre);
    else if (bnA == 64 && nwgA == 1) launch_gemm<64, 1, true>(tg, tu, tb, o, so, M, nb, b, T, J, n_jt, n_units, grid_max, stream, pl, pre);
    else TORCH_CHECK(false, "g_run: unsupported A config");
  }
  {
    TORCH_CHECK(bnB <= b && bnB % 128 == 0, "g_run: bnB must be a multiple of 128 (whole groups per N tile)");
    CUtensorMap ta = mat_map(H.data_ptr(), R, b, 64, 64, sw);
    CUtensorMap tb = mat_map(b2p.data_ptr(), b, b, 64, bnB, sw);
    const int n_units = (R + 63) / 64;
    void* o = h8.data_ptr();
    const int pre = preB != 0;
    if (bnB == 256 && nwgB == 2) launch_gemm<256, 2, false>(ta, ta, tb, o, so, M, nb, b, 1, 1, 1, n_units, grid_max, stream, true, pre);
    else if (bnB == 128 && nwgB == 1) launch_gemm<128, 1, false>(ta, ta, tb, o, so, M, nb, b, 1, 1, 1, n_units, grid_max, stream, true, pre);
    else TORCH_CHECK(false, "g_run: unsupported B config");
  }
}

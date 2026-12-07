# CUDA C++ sources of kronecker_b (helper file): generated wgmma wrappers + the fused per-token kernels.
import os
from torch.utils.cpp_extension import load_inline

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = f"{HERE}/build/kronecker_b"


def wgmma_fn(N, rs):
    # wgmma.mma_async m64nNk16 f32 += bf16 * bf16; rs: A from registers (4 x b32), else A from a smem descriptor.
    # B always from a smem descriptor, K-major (no transpose). scale_d = 0 -> D = A*B (accumulator input ignored).
    nd = N // 2
    dl = ", ".join(f"%{i}" for i in range(nd))
    if rs:
        al = ", ".join(f"%{nd + i}" for i in range(4)); bi = nd + 4; si = nd + 5
        body = (f'"{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{si}, 0;\\n"\n'
                f'"wgmma.mma_async.sync.aligned.m64n{N}k16.f32.bf16.bf16 {{{dl}}}, {{{al}}}, %{bi}, p, 1, 1, 0;\\n}}\\n"')
        ins = '"r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(bdesc), "r"(scale_d)'
        sig = f"DEVI void wg_rs_{N}(float* d, const uint32_t* a, uint64_t bdesc, int scale_d)"
    else:
        ai = nd; bi = nd + 1; si = nd + 2
        body = (f'"{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{si}, 0;\\n"\n'
                f'"wgmma.mma_async.sync.aligned.m64n{N}k16.f32.bf16.bf16 {{{dl}}}, %{ai}, %{bi}, p, 1, 1, 0, 0;\\n}}\\n"')
        ins = '"l"(adesc), "l"(bdesc), "r"(scale_d)'
        sig = f"DEVI void wg_ss_{N}(float* d, uint64_t adesc, uint64_t bdesc, int scale_d)"
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(nd))
    return f"{sig} {{\n  asm volatile({body}\n  : {outs}\n  : {ins});\n}}\n"


COMMON = r'''
#include <cuda.h>
#include <cuda_runtime.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <type_traits>
#include <torch/types.h>
#include <ATen/cuda/CUDAContext.h>
#define DEVI __device__ __forceinline__

DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEVI void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count)); }
DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory"); }
DEVI void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
DEVI void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n .reg .pred p;\n WAIT:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @p bra DONE;\n bra WAIT;\n DONE:\n }"
               :: "r"(bar), "r"(parity) : "memory");
}
DEVI void fence_barrier_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
DEVI void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
DEVI void tma_load_2d(const void* map, uint32_t bar, uint32_t dst, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
DEVI void bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
DEVI void named_bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEVI void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
template <int N> DEVI void fence_f(float* r) {
  #pragma unroll
  for (int i = 0; i < N; i++) asm volatile("" : "+f"(r[i]) :: "memory");
}
DEVI uint32_t opaque(uint32_t x) { asm volatile("" : "+r"(x)); return x; }   // blocks hoisting of descriptors
template <int N> DEVI void fence_u(uint32_t* r) {
  #pragma unroll
  for (int i = 0; i < N; i++) asm volatile("" : "+r"(r[i]) :: "memory");
}
// smem matrix descriptor, 128-byte swizzle, K-major: rows of 128 B (64 bf16), 8-row atoms of 1024 B (SBO)
DEVI uint64_t desc_sw128(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
DEVI uint64_t desc_sw64(uint32_t saddr) {     // 64-byte swizzle, K-major: rows of 64 B, 8-row atoms of 512 B
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
// bounds checks of the debug (DBG) kernel variants: an out-of-range address sets a bit in *err and is redirected to a
// safe location (no access for global memory), so a layout bug shows up as an error flag instead of a GPU fault
DEVI bool gchk(const void* p, int bytes, const void* lo, const void* hi, int* err, int code) {
  const uint8_t* q = (const uint8_t*)p;
  const bool ok = q >= (const uint8_t*)lo && q + bytes <= (const uint8_t*)hi && ((uintptr_t)q % (bytes < 16 ? bytes : 16)) == 0;
  if (!ok) atomicOr(err, code);
  return ok;
}
DEVI uint32_t schk(uint32_t a, int bytes, uint32_t lo, uint32_t hi, int* err, int code) {
  if (a < lo || a + bytes > hi || (a & 15)) { atomicOr(err, code); return lo; }
  return a;
}
DEVI uint32_t pack_bf16(float lo, float hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&v);
}
DEVI uint16_t pack_fp8(float lo, float hi) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}
DEVI void stmatrix_x4_trans(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
               :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
DEVI float ex2_approx(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DEVI float rcp_approx(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
// silu(g) * u with one MUFU op: e = 2^(-g log2 e) on MUFU, 1 / (1 + e) by 3 Newton steps on the FMA pipe from a
// bit-trick seed (rel. error 12% -> 1.5e-2 -> 2e-4 -> 5e-8, i.e. fp32 accurate). The clamp keeps 1 + e finite.
DEVI float tanh_approx(float x) { float y; asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
#ifndef KB_SILU
#define KB_SILU 0
#endif
#if KB_SILU == 1
// silu(g) * u = a (1 + tanh a) u with a = g / 2: one MUFU op (tanh.approx, rel. error ~2^-11) and 3 FP32 ops
DEVI float silu_mul(float g, float u) { const float a = 0.5f * g; return fmaf(a, tanh_approx(a), a) * u; }
#else
DEVI float silu_mul(float g, float u) {
  const float d = 1.f + ex2_approx(fminf(g * -1.4426950408889634f, 126.f));
  float y = __int_as_float(0x7EF311C7 - __float_as_int(d));
  y = y * fmaf(-d, y, 2.f);
  y = y * fmaf(-d, y, 2.f);
  y = y * fmaf(-d, y, 2.f);
  return g * u * y;
}
#endif
DEVI void tma_store_2d(const void* map, uint32_t src, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];"
               :: "l"(map), "r"(src), "r"(c0), "r"(c1) : "memory");
}
DEVI void bulk_commit() { asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }
template <int N> DEVI void bulk_wait_read() { asm volatile("cp.async.bulk.wait_group.read %0;" :: "n"(N) : "memory"); }

static PFN_cuTensorMapEncodeTiled_v12000 g_encode = nullptr;
static void make_map_2d(CUtensorMap* map, const void* ptr, CUtensorMapDataType dt, int esize, uint64_t inner, uint64_t outer,
                        uint32_t box_inner, uint32_t box_outer, CUtensorMapSwizzle sw) {
  if (!g_encode) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&g_encode, 12000, cudaEnableDefault, &q);
    TORCH_CHECK(g_encode != nullptr, "cuTensorMapEncodeTiled not found");
  }
  cuuint64_t dims[2] = {inner, outer};
  cuuint64_t strides[1] = {inner * esize};
  cuuint32_t box[2] = {box_inner, box_outer};
  cuuint32_t es[2] = {1, 1};
  CUresult r = g_encode(map, dt, 2, const_cast<void*>(ptr), dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, sw,
                        CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed ", (int)r);
}
'''

# ---------------------------------------------------------------- 8B kernel, v1 ----------------------------------------
# One CTA per SM (persistent over tokens), 2 consumer warpgroups + 1 producer warp. Per token (R = 96, C = 128):
#   S1  Q^T = B1^T X^T     A = B1^T fragments in registers (WG w: rows c' in [64w, 64w+64)), B = X (smem, TMA, SW128)
#   S2  G^T = Q^T A1       A = Q^T (registers, chained), B = A1^T (smem)        (same for up)
#   H^T = silu(G^T) * U^T  (registers)
#   S3  D3 = H^T A2        A = H^T (registers), B = A2^T (smem)
#   D3 -> smem (stmatrix.trans: K-major B operand of S4)
#   S4  Y^T = B2^T D3      A = B2^T (smem), B = D3 (smem)        -> FP8 -> smem staging (transpose) -> global
K8 = r'''
namespace k8 {
constexpr int R = 96, C = 128, NN = R * C;
constexpr int OFF_A1 = 0, OFF_A2 = 24576, OFF_B2 = 49152, OFF_X = 81920, XSTAGE = 49152, NSTAGE = 2;
constexpr int OFF_D3 = OFF_X + NSTAGE * XSTAGE, OFF_Y = OFF_D3 + 24576, OFF_BAR = OFF_Y + 2 * 12288;
constexpr int SMEM = OFF_BAR + 64 + 1024;
}
#define PMARK(i) if (PROF && (threadIdx.x & 127) == 0) { long long now_ = clock64(); pacc[i] += now_ - plast; plast = now_; }
#define K8_S1(acc, xb) _Pragma("unroll") for (int kk = 0; kk < 8; kk++) \
    wg_rs_96(acc, &b1f[4 * kk], desc_sw128((xb) + (kk >> 2) * 12288 + (kk & 3) * 32), kk);

// Y^T (rows c3 = 64wg + 16wi + 2(lane/4) + {0,1} after the B2^T row permutation, cols r2 = 8jb + 2(lane%4) + {0,1})
// -> FP8 (c3, c3+1) pairs -> stmatrix.trans -> 128B-swizzled staging tile [r2][c3] (96 x 128 B) -> one TMA store
DEVI void k8_epilogue(const float* y, float inv_s, uint32_t ys, const CUtensorMap* omap, int trow, int wg, int wi, int lane) {
  if (threadIdx.x == 0) bulk_wait_read<1>();                       // the store that used this buffer 2 tokens ago is done
  named_bar_sync(3, 256);
  #pragma unroll
  for (int s3 = 0; s3 < 3; s3++) {
    uint32_t rg[4];
    #pragma unroll
    for (int j = 0; j < 4; j++) {
      const int jb = 4 * s3 + j;
      const uint32_t v0 = pack_fp8(y[4 * jb] * inv_s, y[4 * jb + 2] * inv_s);
      const uint32_t v1 = pack_fp8(y[4 * jb + 1] * inv_s, y[4 * jb + 3] * inv_s);
      rg[j] = v0 | (v1 << 16);
    }
    const int jq = lane >> 3, i = lane & 7;
    stmatrix_x4_trans(ys + (8 * (4 * s3 + jq) + i) * 128 + (((4 * wg + wi) ^ i) << 4), rg[0], rg[1], rg[2], rg[3]);
  }
  fence_proxy_async();
  named_bar_sync(3, 256);
  if (threadIdx.x == 0) { tma_store_2d(omap, ys, 0, trow); bulk_commit(); }
}

template <int PROF>
__global__ void __launch_bounds__(256, 1)
k8_kernel(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ CUtensorMap omap,
          const uint4* __restrict__ b1frag, const uint8_t* __restrict__ a1img,
          const uint8_t* __restrict__ a2img, const uint8_t* __restrict__ b2img, uint8_t* __restrict__ out,
          const float* __restrict__ sp, int M, long long* prof) {
  using namespace k8;
  long long pacc[12] = {0}; long long plast = clock64();
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t sbase = (smem_u32(smem_raw) + 1023) & ~1023u;
  const uint32_t bar_full = sbase + OFF_BAR, bar_f = bar_full + 32;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int G = gridDim.x;
  // thread 0 issues all TMA traffic: factors once, X of token j into stage j % 2 (tokens 0, 1 here; token k + 2 at the
  // end of iteration k, after the barrier that proves both warpgroups are done reading stage k % 2)
  auto load_x = [&](int j) {
    const int tok = blockIdx.x + j * G, st = j % NSTAGE;
    const uint32_t xs = sbase + OFF_X + st * XSTAGE;
    mbar_expect_tx(bar_full + 8 * st, XSTAGE);
    #pragma unroll
    for (int w = 0; w < 2; w++)
      #pragma unroll
      for (int kb = 0; kb < 2; kb++) tma_load_2d(&xmap, bar_full + 8 * st, xs + w * 24576 + kb * 12288, 64 * kb, tok * 192 + 96 * w);
  };
  if (threadIdx.x == 0) {
    for (int i = 0; i < NSTAGE; i++) mbar_init(bar_full + 8 * i, 1);
    mbar_init(bar_f, 1);
    fence_barrier_init();
    mbar_expect_tx(bar_f, 24576 * 2 + 32768);
    bulk_load(sbase + OFF_A1, a1img, 24576, bar_f);
    bulk_load(sbase + OFF_A2, a2img, 24576, bar_f);
    bulk_load(sbase + OFF_B2, b2img, 32768, bar_f);
    load_x(0);
    if (blockIdx.x + G < M) load_x(1);
  }
  __syncthreads();
  // consumers: warpgroup wg owns rows c' (and c3) in [64wg, 64wg + 64)
  const int wg = warp >> 2, wi = warp & 3;
  uint32_t b1f[32];
  #pragma unroll
  for (int kk = 0; kk < 8; kk++) {
    uint4 v = b1frag[((wg * 4 + wi) * 8 + kk) * 32 + lane];
    b1f[4 * kk] = v.x; b1f[4 * kk + 1] = v.y; b1f[4 * kk + 2] = v.z; b1f[4 * kk + 3] = v.w;
  }
  const float inv_s = 1.f / sp[0];
  mbar_wait(bar_f, 0);
  float p1g[48], p1u[48], y4[48];
  int k = 0, t = blockIdx.x;                                       // grid <= M: every CTA has a first token
  mbar_wait(bar_full, 0);                                           // prologue: S1 of the first token
  wg_fence();
  K8_S1(p1g, sbase + OFF_X)
  wg_commit();
  K8_S1(p1u, sbase + OFF_X + 24576)
  wg_commit();
  PMARK(10);
  for (; t < M; t += gridDim.x, k++) {
    const int st = k % NSTAGE;
    const bool has_prev = k > 0, has_next = t + (int)gridDim.x < M;
    const uint32_t a1s = opaque(sbase + OFF_A1), a2s = opaque(sbase + OFF_A2);
    // (1) S1(t) done -> Q^T fragments; the up conversion overlaps S2 gate h0 (a wait<1> here makes ptxas serialize)
    wg_wait<0>(); fence_f<48>(p1g); fence_f<48>(p1u);
    PMARK(0);
    uint32_t qg[24], qu[24];
    #pragma unroll
    for (int i = 0; i < 24; i++) qg[i] = pack_bf16(p1g[2 * i], p1g[2 * i + 1]);
    // (2) S2(t) in two N halves (r' in [0,48), [48,96))
    float g0[24], u0[24], g1[24], u1[24];
    wg_fence();
    #pragma unroll
    for (int j = 0; j < 6; j++) wg_rs_48(g0, &qg[4 * j], desc_sw128(a1s + (j >> 2) * 12288 + (j & 3) * 32), j);
    wg_commit();                                                    // A0
    #pragma unroll
    for (int i = 0; i < 24; i++) qu[i] = pack_bf16(p1u[2 * i], p1u[2 * i + 1]);
    wg_fence();
    #pragma unroll
    for (int j = 0; j < 6; j++) wg_rs_48(u0, &qu[4 * j], desc_sw128(a1s + (j >> 2) * 12288 + (j & 3) * 32), j);
    wg_commit();                                                    // A1
    #pragma unroll
    for (int j = 0; j < 6; j++) wg_rs_48(g1, &qg[4 * j], desc_sw128(a1s + (j >> 2) * 12288 + 6144 + (j & 3) * 32), j);
    #pragma unroll
    for (int j = 0; j < 6; j++) wg_rs_48(u1, &qu[4 * j], desc_sw128(a1s + (j >> 2) * 12288 + 6144 + (j & 3) * 32), j);
    wg_commit();                                                    // B
    PMARK(1);
    // (3) SiLU on the first half while S2 h1 runs
    wg_wait<1>(); fence_f<24>(g0); fence_f<24>(u0);
    PMARK(2);
    uint32_t hf[24];
    #pragma unroll
    for (int i = 0; i < 12; i++) hf[i] = pack_bf16(silu_mul(g0[2 * i], u0[2 * i]), silu_mul(g0[2 * i + 1], u0[2 * i + 1]));
    // (4) S3 k-steps 0..2
    float d3[48];
    wg_fence();
    #pragma unroll
    for (int j = 0; j < 3; j++) wg_rs_96(d3, &hf[4 * j], desc_sw128(a2s + j * 32), j);
    wg_commit();                                                    // C
    PMARK(3);
    // (5) S2 h1 done -> S4 of the previous token (D3(t-1) is in smem)
    wg_wait<1>(); fence_f<24>(g1); fence_f<24>(u1); fence_u<24>(qg); fence_u<24>(qu);
    PMARK(4);
    wg_commit();                                                    // D (empty)
    // (6) SiLU on the second half
    #pragma unroll
    for (int i = 0; i < 12; i++) hf[12 + i] = pack_bf16(silu_mul(g1[2 * i], u1[2 * i]), silu_mul(g1[2 * i + 1], u1[2 * i + 1]));
    PMARK(5);
    // (7) S3 k-steps 3..5
    wg_fence();
    #pragma unroll
    for (int j = 3; j < 6; j++) wg_rs_96(d3, &hf[4 * j], desc_sw128(a2s + (j >> 2) * 12288 + (j & 3) * 32), 1);
    // S4 of the previous token (D3(t-1) is in smem; first token: S4 of garbage, result unused)
    const uint32_t b2s = opaque(sbase + OFF_B2), d3s = opaque(sbase + OFF_D3);
    #pragma unroll
    for (int kk = 0; kk < 8; kk++)
      wg_ss_96(y4, desc_sw128(b2s + (kk >> 2) * 16384 + wg * 8192 + (kk & 3) * 32), desc_sw128(d3s + (kk >> 2) * 12288 + (kk & 3) * 32), kk);
    wg_commit();                                                    // E
    // (8) S4(t-1) done; S1 gate of the next token; epilogue of the previous token; S1 up of the next token
    wg_wait<0>(); fence_f<48>(y4); fence_f<48>(d3); fence_u<24>(hf);
    PMARK(6);
    const int st1 = (k + 1) % NSTAGE;
    const uint32_t xs1 = opaque(sbase + OFF_X + st1 * XSTAGE);
    if (has_next) mbar_wait(bar_full + 8 * st1, ((k + 1) / NSTAGE) & 1);
    wg_fence();                                                     // (last token: S1 of a stale buffer, result unused)
    K8_S1(p1g, xs1)
    wg_commit();                                                    // F
    if (has_prev) k8_epilogue(y4, inv_s, sbase + OFF_Y + ((k - 1) & 1) * 12288, &omap, (t - (int)gridDim.x) * R, wg, wi, lane);
    PMARK(7);
    wg_fence();
    K8_S1(p1u, xs1 + 24576)
    wg_commit();                                                    // G
    // (9) S3(t) done -> D3(t) to smem, K-major (rows r2, k = c'), block wg
    PMARK(8);
    const uint32_t d3w = opaque(sbase + OFF_D3);
    #pragma unroll
    for (int jb = 0; jb < 12; jb += 2) {
      const int q = lane >> 3, i = lane & 7;
      const int row = 8 * (jb + (q >> 1)) + i;
      stmatrix_x4_trans(d3w + wg * 12288 + row * 128 + (((2 * wi + (q & 1)) ^ i) << 4),
                        pack_bf16(d3[4 * jb], d3[4 * jb + 1]), pack_bf16(d3[4 * jb + 2], d3[4 * jb + 3]),
                        pack_bf16(d3[4 * jb + 4], d3[4 * jb + 5]), pack_bf16(d3[4 * jb + 6], d3[4 * jb + 7]));
    }
    fence_proxy_async();
    named_bar_sync(2, 256);                                         // D3(t) complete (and S4(t-1) done in both WGs)
    if (threadIdx.x == 0 && t + 2 * G < M) load_x(k + 2);           // both WGs are done reading X stage k % 2
    PMARK(9);
  }
  {                                                                 // drain: S4 + epilogue of the last token
    const uint32_t b2s = opaque(sbase + OFF_B2), d3s = opaque(sbase + OFF_D3);
    wg_fence();
    #pragma unroll
    for (int kk = 0; kk < 8; kk++)
      wg_ss_96(y4, desc_sw128(b2s + (kk >> 2) * 16384 + wg * 8192 + (kk & 3) * 32), desc_sw128(d3s + (kk >> 2) * 12288 + (kk & 3) * 32), kk);
    wg_commit(); wg_wait<0>(); fence_f<48>(y4);
    k8_epilogue(y4, inv_s, sbase + OFF_Y + ((k - 1) & 1) * 12288, &omap, (t - (int)gridDim.x) * R, wg, wi, lane);
  }
  if (threadIdx.x == 0) bulk_wait_read<0>();
  PMARK(11);
  if (PROF && (threadIdx.x & 127) == 0) {
    for (int i = 0; i < 12; i++) atomicAdd((unsigned long long*)&prof[wg * 16 + i], (unsigned long long)pacc[i]);
    atomicAdd((unsigned long long*)&prof[wg * 16 + 12], (unsigned long long)k);
  }
}

void k8_run(torch::Tensor gu, torch::Tensor h8, torch::Tensor s, torch::Tensor b1frag, torch::Tensor a1img,
            torch::Tensor a2img, torch::Tensor b2img, int64_t grid, torch::Tensor prof) {
  using namespace k8;
  const int M = h8.size(0);
  CUtensorMap xmap;
  make_map_2d(&xmap, gu.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, C, (uint64_t)M * 2 * R, 64, R,
              CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap omap;
  make_map_2d(&omap, h8.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8, 1, C, (uint64_t)M * R, C, R, CU_TENSOR_MAP_SWIZZLE_128B);
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(k8_kernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    cudaFuncSetAttribute(k8_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM); attr = true; }
  const int g = (int)std::min<int64_t>(grid, M);
  auto kern = prof.numel() > 0 ? k8_kernel<1> : k8_kernel<0>;
  kern<<<g, 256, SMEM, at::cuda::getCurrentCUDAStream()>>>(xmap, omap, (const uint4*)b1frag.data_ptr(),
      (const uint8_t*)a1img.data_ptr(), (const uint8_t*)a2img.data_ptr(), (const uint8_t*)b2img.data_ptr(),
      (uint8_t*)h8.data_ptr(), s.data_ptr<float>(), M, prof.numel() > 0 ? (long long*)prof.data_ptr() : nullptr);
}
std::vector<int64_t> k8_attrs() {
  cudaFuncAttributes a; cudaFuncGetAttributes(&a, k8_kernel<0>);
  return {a.numRegs, (int64_t)a.localSizeBytes, (int64_t)a.sharedSizeBytes, a.maxThreadsPerBlock};
}
'''

# ---------------------------------------------------------------- 8B kernel, ping-pong (v5) ----------------------------
# Same math as k8 (c' halves per warpgroup), but the two warpgroups are decoupled so that they run half an iteration
# apart (one's SiLU / epilogue overlaps the other's MMAs): D3 is double-buffered with mbarriers (full / empty) instead of
# CTA barriers, each warpgroup stores its own 64-column half of the output tile (SW64 TMA store), and the X stage refill
# is issued by whichever warpgroup releases the stage last. A1^T / A2^T images use SW128 (k 0..63) + SW64 (k 64..95).
K8P = r'''
namespace k8p {
constexpr int R = 96, C = 128;
constexpr int FIMG = 18432;                                   // 96 rows x K 96: SW128 (12288) + SW64 (6144)
constexpr int OFF_A1 = 0, OFF_A2 = FIMG, OFF_B2 = 2 * FIMG, OFF_X = OFF_B2 + 32768, XSTAGE = 49152;
constexpr int OFF_D3 = OFF_X + 2 * XSTAGE, D3B = 24576, OFF_Y = OFF_D3 + 2 * D3B, YB = 6144, OFF_BAR = OFF_Y + 2 * YB;
constexpr int SMEM = OFF_BAR + 128 + 1024;                    // 80 bytes of mbarriers / counters, 1 KB alignment slack
}
DEVI uint64_t k8p_fdesc(uint32_t base, int s, int nh) {          // A1^T / A2^T image, k-step s, N rows from 48 nh
  return s < 4 ? desc_sw128(base + nh * 6144 + 32 * s) : desc_sw64(base + 12288 + nh * 3072 + 32 * (s - 4));
}
#define K8P_S1(acc, xb) _Pragma("unroll") for (int kk = 0; kk < 8; kk++) \
    wg_rs_96(acc, &b1f[4 * kk], desc_sw128((xb) + (kk >> 2) * 12288 + (kk & 3) * 32), kk);

// this warpgroup's half of Y (c3 in [64wg, 64wg + 64) after the B2^T row permutation) -> FP8 -> SW64 staging -> TMA
template <int DBG>
DEVI void k8p_epilogue(const float* y, float inv_s, uint32_t ys, const CUtensorMap* omap, int trow, int wg, int wi, int lane,
                       uint32_t ylo, uint32_t yhi, int* err) {
  if ((threadIdx.x & 127) == 0) bulk_wait_read<0>();             // this WG's previous store has read the staging tile
  named_bar_sync(1 + wg, 128);
  #pragma unroll
  for (int s3 = 0; s3 < 3; s3++) {
    uint32_t rg[4];
    #pragma unroll
    for (int j = 0; j < 4; j++) {
      const int jb = 4 * s3 + j;
      const uint32_t v0 = pack_fp8(y[4 * jb] * inv_s, y[4 * jb + 2] * inv_s);
      const uint32_t v1 = pack_fp8(y[4 * jb + 1] * inv_s, y[4 * jb + 3] * inv_s);
      rg[j] = v0 | (v1 << 16);
    }
    const int jq = lane >> 3, i = lane & 7, r = 8 * (4 * s3 + jq) + i;
    uint32_t sa = ys + r * 64 + ((wi ^ ((r >> 1) & 3)) << 4);
    if (DBG) sa = schk(sa, 16, ylo, yhi, err, 4);
    stmatrix_x4_trans(sa, rg[0], rg[1], rg[2], rg[3]);
  }
  fence_proxy_async();
  named_bar_sync(1 + wg, 128);
  if ((threadIdx.x & 127) == 0) { tma_store_2d(omap, ys, 64 * wg, trow); bulk_commit(); }
}

template <int PROF, int SINGLE, int DBG>
__global__ void __launch_bounds__(256, 1)
k8p_kernel(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ CUtensorMap omap,
           const uint4* __restrict__ b1frag, const uint8_t* __restrict__ a1img,
           const uint8_t* __restrict__ a2img, const uint8_t* __restrict__ b2img,
           const float* __restrict__ sp, int M, long long* prof, int* err) {
  using namespace k8p;
  long long pacc[12] = {0}; long long plast = clock64();
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t sbase = (smem_u32(smem_raw) + 1023) & ~1023u;
  uint8_t* sgen = smem_raw + (sbase - smem_u32(smem_raw));
  const uint32_t bar_full = sbase + OFF_BAR, bar_d3f = bar_full + 16, bar_d3e = bar_full + 32, bar_f = bar_full + 48;
  int* xcnt = reinterpret_cast<int*>(sgen + OFF_BAR + 72);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int G = gridDim.x;
  auto load_x = [&](int j) {
    const int tok = blockIdx.x + j * G, st = j & 1;
    const uint32_t xs = sbase + OFF_X + st * XSTAGE;
    mbar_expect_tx(bar_full + 8 * st, XSTAGE);
    #pragma unroll
    for (int w = 0; w < 2; w++)
      #pragma unroll
      for (int kb = 0; kb < 2; kb++) tma_load_2d(&xmap, bar_full + 8 * st, xs + w * 24576 + kb * 12288, 64 * kb, tok * 192 + 96 * w);
  };
  if (threadIdx.x == 0) {
    for (int i = 0; i < 2; i++) { mbar_init(bar_full + 8 * i, 1); mbar_init(bar_d3f + 8 * i, 2); mbar_init(bar_d3e + 8 * i, 2); }
    for (int i = 0; i < 3; i++) mbar_init(bar_f + 8 * i, 1);
    xcnt[0] = 0; xcnt[1] = 0;
    fence_barrier_init();
    load_x(0);                                                    // in order of need: X, A1^T (S2), A2^T (S3), B2^T (S4)
    mbar_expect_tx(bar_f, FIMG); bulk_load(sbase + OFF_A1, a1img, FIMG, bar_f);
    mbar_expect_tx(bar_f + 8, FIMG); bulk_load(sbase + OFF_A2, a2img, FIMG, bar_f + 8);
    mbar_expect_tx(bar_f + 16, 32768); bulk_load(sbase + OFF_B2, b2img, 32768, bar_f + 16);
    if (!SINGLE && blockIdx.x + G < M) load_x(1);
  }
  __syncthreads();
  const int wg = warp >> 2, wi = warp & 3;
  const bool leader = (threadIdx.x & 127) == 0;
  uint32_t b1f[32];
  #pragma unroll
  for (int kk = 0; kk < 8; kk++) {
    const int idx = ((wg * 4 + wi) * 8 + kk) * 32 + lane;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (!DBG || gchk(b1frag + idx, 16, b1frag, b1frag + 2048, err, 1)) v = b1frag[idx];
    b1f[4 * kk] = v.x; b1f[4 * kk + 1] = v.y; b1f[4 * kk + 2] = v.z; b1f[4 * kk + 3] = v.w;
  }
  const float inv_s = 1.f / sp[0];
  if (SINGLE) {                                                    // one token per CTA: straight chain, no pipelining
    const int t = blockIdx.x;
    float ag[48], au[48];
    mbar_wait(bar_full, 0);
    wg_fence();
    K8P_S1(ag, sbase + OFF_X)
    wg_commit();
    K8P_S1(au, sbase + OFF_X + 24576)
    wg_commit();
    const uint32_t a1s = opaque(sbase + OFF_A1), a2s = opaque(sbase + OFF_A2);
    mbar_wait(bar_f, 0);
    wg_wait<1>(); fence_f<48>(ag);
    uint32_t qg[24], qu[24];
    #pragma unroll
    for (int i = 0; i < 24; i++) qg[i] = pack_bf16(ag[2 * i], ag[2 * i + 1]);
    float g0[24], u0[24], g1[24], u1[24];
    wg_fence();
    #pragma unroll
    for (int j = 0; j < 6; j++) wg_rs_48(g0, &qg[4 * j], k8p_fdesc(a1s, j, 0), j);
    wg_commit();
    wg_wait<1>(); fence_f<48>(au);
    #pragma unroll
    for (int i = 0; i < 24; i++) qu[i] = pack_bf16(au[2 * i], au[2 * i + 1]);
    wg_fence();
    #pragma unroll
    for (int j = 0; j < 6; j++) wg_rs_48(u0, &qu[4 * j], k8p_fdesc(a1s, j, 0), j);
    wg_commit();
    #pragma unroll
    for (int j = 0; j < 6; j++) wg_rs_48(g1, &qg[4 * j], k8p_fdesc(a1s, j, 1), j);
    #pragma unroll
    for (int j = 0; j < 6; j++) wg_rs_48(u1, &qu[4 * j], k8p_fdesc(a1s, j, 1), j);
    wg_commit();
    wg_wait<1>(); fence_f<24>(g0); fence_f<24>(u0);
    uint32_t hf[24];
    #pragma unroll
    for (int i = 0; i < 12; i++) hf[i] = pack_bf16(silu_mul(g0[2 * i], u0[2 * i]), silu_mul(g0[2 * i + 1], u0[2 * i + 1]));
    mbar_wait(bar_f + 8, 0);
    float d3[48];
    wg_fence();
    #pragma unroll
    for (int j = 0; j < 3; j++) wg_rs_96(d3, &hf[4 * j], k8p_fdesc(a2s, j, 0), j);
    wg_commit();
    wg_wait<1>(); fence_f<24>(g1); fence_f<24>(u1); fence_u<24>(qg); fence_u<24>(qu);
    #pragma unroll
    for (int i = 0; i < 12; i++) hf[12 + i] = pack_bf16(silu_mul(g1[2 * i], u1[2 * i]), silu_mul(g1[2 * i + 1], u1[2 * i + 1]));
    wg_fence();
    #pragma unroll
    for (int j = 3; j < 6; j++) wg_rs_96(d3, &hf[4 * j], k8p_fdesc(a2s, j, 0), 1);
    wg_commit();
    wg_wait<0>(); fence_f<48>(d3); fence_u<24>(hf);
    const uint32_t d3w = opaque(sbase + OFF_D3);
    #pragma unroll
    for (int jb = 0; jb < 12; jb += 2) {
      const int q = lane >> 3, i = lane & 7;
      const int row = 8 * (jb + (q >> 1)) + i;
      uint32_t sa = d3w + wg * 12288 + row * 128 + (((2 * wi + (q & 1)) ^ i) << 4);
      if (DBG) sa = schk(sa, 16, sbase + OFF_D3, sbase + OFF_D3 + 2 * D3B, err, 2);
      stmatrix_x4_trans(sa,
                        pack_bf16(d3[4 * jb], d3[4 * jb + 1]), pack_bf16(d3[4 * jb + 2], d3[4 * jb + 3]),
                        pack_bf16(d3[4 * jb + 4], d3[4 * jb + 5]), pack_bf16(d3[4 * jb + 6], d3[4 * jb + 7]));
    }
    fence_proxy_async();
    named_bar_sync(4, 256);                                         // both D3 halves written
    mbar_wait(bar_f + 16, 0);
    const uint32_t b2s = opaque(sbase + OFF_B2);
    wg_fence();
    #pragma unroll
    for (int kk = 0; kk < 8; kk++)
      wg_ss_96(ag, desc_sw128(b2s + (kk >> 2) * 16384 + wg * 8192 + (kk & 3) * 32), desc_sw128(d3w + (kk >> 2) * 12288 + (kk & 3) * 32), kk);
    wg_commit(); wg_wait<0>(); fence_f<48>(ag);
    k8p_epilogue<DBG>(ag, inv_s, sbase + OFF_Y + wg * YB, &omap, t * R, wg, wi, lane, sbase + OFF_Y, sbase + OFF_Y + 2 * YB, err);
    if (leader) bulk_wait_read<0>();
    return;
  }
  for (int i = 0; i < 3; i++) mbar_wait(bar_f + 8 * i, 0);
  float p1g[48], p1u[48], y4[48];
  int k = 0, t = blockIdx.x;                                       // grid <= M: every CTA has a first token
  const bool pingpong = blockIdx.x + G < M;                         // >= 2 tokens: run the warpgroups half an iteration apart
  if (wg == 1 && pingpong) named_bar_sync(5, 256);                 // WG1 starts once WG0 has issued its first S2
  mbar_wait(bar_full, 0);
  wg_fence();
  K8P_S1(p1g, sbase + OFF_X)
  wg_commit();
  K8P_S1(p1u, sbase + OFF_X + 24576)
  wg_commit();
  PMARK(10);
  auto iter = [&](auto hp_, auto hn_) {
    constexpr bool HP = decltype(hp_)::value, HN = decltype(hn_)::value;
    const int st = k & 1;
    const uint32_t a1s = opaque(sbase + OFF_A1), a2s = opaque(sbase + OFF_A2);
    // (1) S1(t) done: release X stage (second warpgroup to get here refills it with token k + 2)
    wg_wait<0>(); fence_f<48>(p1g); fence_f<48>(p1u);
    if (leader && (atomicAdd(&xcnt[st], 1) & 1) && t + 2 * G < M) load_x(k + 2);
    PMARK(0);
    uint32_t qg[24], qu[24];
    #pragma unroll
    for (int i = 0; i < 24; i++) qg[i] = pack_bf16(p1g[2 * i], p1g[2 * i + 1]);
    // (2) S2(t) in two N halves
    float g0[24], u0[24], g1[24], u1[24];
    wg_fence();
    #pragma unroll
    for (int j = 0; j < 6; j++) wg_rs_48(g0, &qg[4 * j], k8p_fdesc(a1s, j, 0), j);
    wg_commit();
    #pragma unroll
    for (int i = 0; i < 24; i++) qu[i] = pack_bf16(p1u[2 * i], p1u[2 * i + 1]);
    wg_fence();
    #pragma unroll
    for (int j = 0; j < 6; j++) wg_rs_48(u0, &qu[4 * j], k8p_fdesc(a1s, j, 0), j);
    wg_commit();
    #pragma unroll
    for (int j = 0; j < 6; j++) wg_rs_48(g1, &qg[4 * j], k8p_fdesc(a1s, j, 1), j);
    #pragma unroll
    for (int j = 0; j < 6; j++) wg_rs_48(u1, &qu[4 * j], k8p_fdesc(a1s, j, 1), j);
    wg_commit();
    if (k == 0 && wg == 0 && pingpong) asm volatile("bar.arrive 5, 256;" ::: "memory");
    PMARK(1);
    // (3) SiLU h0 while S2 h1 runs, then S3 k-steps 0..2
    wg_wait<1>(); fence_f<24>(g0); fence_f<24>(u0);
    PMARK(2);
    uint32_t hf[24];
    #pragma unroll
    for (int i = 0; i < 12; i++) hf[i] = pack_bf16(silu_mul(g0[2 * i], u0[2 * i]), silu_mul(g0[2 * i + 1], u0[2 * i + 1]));
    float d3[48];
    wg_fence();
    #pragma unroll
    for (int j = 0; j < 3; j++) wg_rs_96(d3, &hf[4 * j], k8p_fdesc(a2s, j, 0), j);
    wg_commit();
    PMARK(3);
    // (4) S2 h1 done: S4 of the previous token (both D3(t-1) halves present) runs during SiLU h1, then S3 k-steps 3..5
    wg_wait<1>(); fence_f<24>(g1); fence_f<24>(u1); fence_u<24>(qg); fence_u<24>(qu);
    PMARK(4);
    const int pb = (k - 1) & 1;
    if constexpr (HP) {
      mbar_wait(bar_d3f + 8 * pb, ((k - 1) >> 1) & 1);
      const uint32_t b2s = opaque(sbase + OFF_B2), d3p = opaque(sbase + OFF_D3 + pb * D3B);
      wg_fence();
      #pragma unroll
      for (int kk = 0; kk < 8; kk++)
        wg_ss_96(y4, desc_sw128(b2s + (kk >> 2) * 16384 + wg * 8192 + (kk & 3) * 32), desc_sw128(d3p + (kk >> 2) * 12288 + (kk & 3) * 32), kk);
    }
    wg_commit();
    #pragma unroll
    for (int i = 0; i < 12; i++) hf[12 + i] = pack_bf16(silu_mul(g1[2 * i], u1[2 * i]), silu_mul(g1[2 * i + 1], u1[2 * i + 1]));
    PMARK(5);
    wg_fence();
    #pragma unroll
    for (int j = 3; j < 6; j++) wg_rs_96(d3, &hf[4 * j], k8p_fdesc(a2s, j, 0), 1);
    wg_commit();
    wg_wait<0>(); fence_f<48>(y4); fence_f<48>(d3); fence_u<24>(hf);
    if (HP && leader) mbar_arrive(bar_d3e + 8 * pb);         // this WG is done reading D3(t-1)
    PMARK(6);
    // (5) S1 gate(t+1), epilogue(t-1), S1 up(t+1)
    const int st1 = (k + 1) & 1;
    const uint32_t xs1 = opaque(sbase + OFF_X + st1 * XSTAGE);
    if constexpr (HN) {
      mbar_wait(bar_full + 8 * st1, ((k + 1) >> 1) & 1);
      wg_fence();
      K8P_S1(p1g, xs1)
    }
    wg_commit();
    if constexpr (HP) k8p_epilogue<DBG>(y4, inv_s, sbase + OFF_Y + wg * YB, &omap, (t - G) * R, wg, wi, lane, sbase + OFF_Y, sbase + OFF_Y + 2 * YB, err);
    PMARK(7);
    if constexpr (HN) {
      wg_fence();
      K8P_S1(p1u, xs1 + 24576)
    }
    wg_commit();
    PMARK(8);
    // (6) D3(t) half -> buffer k & 1 (after both WGs finished S4 of its previous content)
    const int cb = k & 1;
    mbar_wait(bar_d3e + 8 * cb, ((k >> 1) & 1) ^ 1);
    const uint32_t d3w = opaque(sbase + OFF_D3 + cb * D3B);
    #pragma unroll
    for (int jb = 0; jb < 12; jb += 2) {
      const int q = lane >> 3, i = lane & 7;
      const int row = 8 * (jb + (q >> 1)) + i;
      uint32_t sa = d3w + wg * 12288 + row * 128 + (((2 * wi + (q & 1)) ^ i) << 4);
      if (DBG) sa = schk(sa, 16, sbase + OFF_D3, sbase + OFF_D3 + 2 * D3B, err, 2);
      stmatrix_x4_trans(sa,
                        pack_bf16(d3[4 * jb], d3[4 * jb + 1]), pack_bf16(d3[4 * jb + 2], d3[4 * jb + 3]),
                        pack_bf16(d3[4 * jb + 4], d3[4 * jb + 5]), pack_bf16(d3[4 * jb + 6], d3[4 * jb + 7]));
    }
    fence_proxy_async();
    named_bar_sync(1 + wg, 128);
    if (leader) mbar_arrive(bar_d3f + 8 * cb);
    PMARK(9);
  };
  using T_ = std::true_type; using F_ = std::false_type;
  // tokens of this CTA: K >= 1; peeled first / last iterations so the edges issue no dummy MMAs
  const int K = (M - 1 - (int)blockIdx.x) / G + 1;
  if (K == 1) { iter(F_{}, F_{}); t += G; k++; }
  else {
    iter(F_{}, T_{}); t += G; k++;
    for (; k < K - 1; t += G, k++) iter(T_{}, T_{});
    iter(T_{}, F_{}); t += G; k++;
  }
  {                                                                 // drain: S4 + epilogue of the last token
    const int pb = (k - 1) & 1;
    mbar_wait(bar_d3f + 8 * pb, ((k - 1) >> 1) & 1);
    const uint32_t b2s = opaque(sbase + OFF_B2), d3p = opaque(sbase + OFF_D3 + pb * D3B);
    wg_fence();
    #pragma unroll
    for (int kk = 0; kk < 8; kk++)
      wg_ss_96(y4, desc_sw128(b2s + (kk >> 2) * 16384 + wg * 8192 + (kk & 3) * 32), desc_sw128(d3p + (kk >> 2) * 12288 + (kk & 3) * 32), kk);
    wg_commit(); wg_wait<0>(); fence_f<48>(y4);
    k8p_epilogue<DBG>(y4, inv_s, sbase + OFF_Y + wg * YB, &omap, (t - G) * R, wg, wi, lane, sbase + OFF_Y, sbase + OFF_Y + 2 * YB, err);
  }
  if (leader) bulk_wait_read<0>();
  PMARK(11);
  if (PROF && (threadIdx.x & 127) == 0) {
    for (int i = 0; i < 12; i++) atomicAdd((unsigned long long*)&prof[wg * 16 + i], (unsigned long long)pacc[i]);
    atomicAdd((unsigned long long*)&prof[wg * 16 + 12], (unsigned long long)k);
  }
}

void k8p_run(torch::Tensor gu, torch::Tensor h8, torch::Tensor s, torch::Tensor b1frag, torch::Tensor a1img,
             torch::Tensor a2img, torch::Tensor b2img, int64_t grid, torch::Tensor prof, int64_t single_max, torch::Tensor err) {
  using namespace k8p;
  TORCH_CHECK(gu.is_contiguous() && h8.is_contiguous() && gu.size(1) == 2 * R * C && h8.size(1) == R * C && gu.size(0) == h8.size(0));
  TORCH_CHECK(b1frag.numel() * b1frag.element_size() == 32768 && a1img.numel() == FIMG && a2img.numel() == FIMG && b2img.numel() == 32768);
  for (auto* t : {&gu, &h8, &b1frag, &a1img, &a2img, &b2img})
    TORCH_CHECK(((uintptr_t)t->data_ptr() % 256) == 0, "kronecker_b k8p: buffer not 256-byte aligned");
  const int M = h8.size(0);
  CUtensorMap xmap, omap;
  make_map_2d(&xmap, gu.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, C, (uint64_t)M * 2 * R, 64, R, CU_TENSOR_MAP_SWIZZLE_128B);
  make_map_2d(&omap, h8.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8, 1, C, (uint64_t)M * R, 64, R, CU_TENSOR_MAP_SWIZZLE_64B);
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(k8p_kernel<0, 0, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    cudaFuncSetAttribute(k8p_kernel<1, 0, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    cudaFuncSetAttribute(k8p_kernel<0, 1, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    cudaFuncSetAttribute(k8p_kernel<1, 1, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    cudaFuncSetAttribute(k8p_kernel<0, 0, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    cudaFuncSetAttribute(k8p_kernel<0, 1, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM); attr = true; }
  const bool single = M <= std::max<int64_t>(grid, single_max);       // one token per CTA (several waves if M > grid)
  const int g = single ? M : (int)std::min<int64_t>(grid, M);
  const bool dbg = err.numel() > 0;
  auto kern = dbg ? (single ? k8p_kernel<0, 1, 1> : k8p_kernel<0, 0, 1>) :
              prof.numel() > 0 ? (single ? k8p_kernel<1, 1, 0> : k8p_kernel<1, 0, 0>) : (single ? k8p_kernel<0, 1, 0> : k8p_kernel<0, 0, 0>);
  kern<<<g, 256, SMEM, at::cuda::getCurrentCUDAStream()>>>(xmap, omap, (const uint4*)b1frag.data_ptr(),
      (const uint8_t*)a1img.data_ptr(), (const uint8_t*)a2img.data_ptr(), (const uint8_t*)b2img.data_ptr(),
      s.data_ptr<float>(), M, prof.numel() > 0 ? (long long*)prof.data_ptr() : nullptr, dbg ? err.data_ptr<int>() : nullptr);
}
'''

# ---------------------------------------------------------------- 32B kernel --------------------------------------------
# R = C = 160: the four Haar factors (4 x 51 KB) cannot all stay in one SM's shared memory next to a token, so the SMs
# split into roles. U-SMs (2/3) hold B1, A1 and compute H^T = silu(G^T) * U^T per token; V-SMs (1/3) hold A2, B2 and
# compute Y from H^T for pairs of tokens. H^T goes through L2 (per-token ready flags, discarded after use).
# Every stage is "data as A" (M = 320 rows = 5 m64 tiles: gate|up stacked in S1/S2, two tokens stacked in S3/S4):
#   U:  S1  Q = X B1        A = X rows (g/u, r), registers (16-B loads, K order permuted), B = B1 (smem)
#           Q -> smem transposed (stmatrix.trans): S2's A tiles, rows (g, c') / (u, c') interleaved by 8
#       S2  G^T|U^T = Q^T A1  A = Q^T (smem), B = A1 (smem, N order permuted)  -> silu * up -> H^T rows (global, bf16)
#   V:  S3  D3 = H^T A2      A = H^T rows (t, c'), registers from L2, B = A2 (smem)
#           D3 -> smem transposed: S4's A tiles, rows (t, r2)
#       S4  Y = D3^T B2      A = D3^T (smem), B = B2 (smem, N order permuted) -> FP8 -> global
K32 = r'''
namespace k32 {
constexpr int R = 160, NN = 25600, MATB = NN * 2;        // bytes of one bf16 160 x 160 matrix
constexpr int TILE = 20480, FIMG = 51200;                // 64-row A tile / 160-row B image, K = 160 (SW128 | SW128 | SW64)
constexpr int OFF_F0 = 0, OFF_F1 = FIMG, OFF_BUF = 2 * FIMG, OFF_BAR = OFF_BUF + 5 * TILE;
constexpr int SMEM = OFF_BAR + 64 + 1024;
}
DEVI uint32_t k32_akoff(int s) { return s < 4 ? 32 * s : s < 8 ? 8192 + 32 * (s - 4) : 16384 + 32 * (s - 8); }
DEVI uint32_t k32_bkoff(int s) { return s < 4 ? 32 * s : s < 8 ? 20480 + 32 * (s - 4) : 40960 + 32 * (s - 8); }
DEVI uint64_t k32_desc(uint32_t a, int s) { return s < 8 ? desc_sw128(a) : desc_sw64(a); }
// 16-byte chunk holding K positions k..k+7 (k % 8 == 0) of row `row` of a 64-row A tile
DEVI uint32_t k32_chunk(uint32_t tile, int row, int k) {
  if (k < 128) return tile + (k >> 6) * 8192 + row * 128 + ((((k & 63) >> 3) ^ (row & 7)) << 4);
  return tile + 16384 + row * 64 + ((((k - 128) >> 3) ^ ((row >> 1) & 3)) << 4);
}
DEVI uint4 ldg_nc(const void* p) { return __ldg(reinterpret_cast<const uint4*>(p)); }
DEVI uint4 ldg_cg(const void* p) {
  uint4 v; asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v; }
DEVI uint64_t gtimer() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
// bounded spin on a global flag: false (and *err |= code) after 2 s
DEVI bool spin_flag(const int* f, int* err, int code);
DEVI int ld_acquire(const int* p) { int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
DEVI void st_release(int* p, int v) { asm volatile("st.release.gpu.global.b32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
DEVI bool spin_flag(const int* f, int* err, int code) {
  if (ld_acquire(f) != 0) return true;
  if (err && *(volatile int*)err) return false;          // an earlier wait timed out (sticky): never wait again
  const uint64_t t0 = gtimer();
  while (ld_acquire(f) == 0)
    if (gtimer() - t0 > 2000000000ull) { if (err) atomicOr(err, code); return false; }
  return true;
}
DEVI void discard_l2(const void* p) { asm volatile("discard.global.L2 [%0], 128;" :: "l"(p) : "memory"); }
DEVI void prefetch_l2(const void* p, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p), "r"(bytes) : "memory"); }

// A-operand fragments of one m64 tile row pair from global: rows rho0 = 64i + 16w + q, rho1 = rho0 + 8; thread p loads
// K elements [32kb + 8p, +8) of both rows; fragment K order: step 2kb+j takes elements 4j..4j+3 of each 16-byte load.
template <int ROLE, int DBG>
DEVI void k32_load(uint32_t* f, const uint8_t* src0, const uint8_t* src1, bool v0, bool v1, int p,
                   const uint8_t* lo, const uint8_t* hi, int* err) {
  #pragma unroll
  for (int kb = 0; kb < 5; kb++) {
    uint4 a = make_uint4(0, 0, 0, 0), b = make_uint4(0, 0, 0, 0);
    if (v0 && (DBG != 1 || gchk(src0 + 64 * kb + 16 * p, 16, lo, hi, err, 1)))
      a = ROLE == 0 ? ldg_nc(src0 + 64 * kb + 16 * p) : ldg_cg(src0 + 64 * kb + 16 * p);
    if (v1 && (DBG != 1 || gchk(src1 + 64 * kb + 16 * p, 16, lo, hi, err, 1)))
      b = ROLE == 0 ? ldg_nc(src1 + 64 * kb + 16 * p) : ldg_cg(src1 + 64 * kb + 16 * p);
    f[8 * kb + 0] = a.x; f[8 * kb + 1] = b.x; f[8 * kb + 2] = a.y; f[8 * kb + 3] = b.y;   // step 2kb
    f[8 * kb + 4] = a.z; f[8 * kb + 5] = b.z; f[8 * kb + 6] = a.w; f[8 * kb + 7] = b.w;   // step 2kb + 1
  }
}

template <int ROLE, int DBG>
DEVI void k32_body(const uint8_t* __restrict__ gu, uint8_t* __restrict__ hbuf, int* __restrict__ flags, uint8_t* __restrict__ out,
                   const uint8_t* __restrict__ fimg0, const uint8_t* __restrict__ fimg1, const float* __restrict__ sp, int M, int NW,
                   int* err, const int bid, long long* prof) {
  using namespace k32;
  long long pacc[6] = {0, 0, 0, 0, 0, 0}, plast = clock64();
#define K32_MARK(i) if (DBG == 2 && (threadIdx.x & 127) == 0) { const long long now_ = clock64(); pacc[i] += now_ - plast; plast = now_; }
  const uint8_t* lo = ROLE == 0 ? gu : hbuf;                     // buffer that phase A reads, and its end
  const uint8_t* hi = lo + (size_t)M * (ROLE == 0 ? 2 : 1) * MATB;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t sbase = (smem_u32(smem_raw) + 1023) & ~1023u;
  const uint32_t bar_f = sbase + OFF_BAR;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, wg = warp >> 2, w = warp & 3, q = lane >> 2, p = lane & 3;
  if (threadIdx.x == 0) {
    mbar_init(bar_f, 1); fence_barrier_init();
    mbar_expect_tx(bar_f, 2 * FIMG);
    bulk_load(sbase + OFF_F0, fimg0, FIMG, bar_f);
    bulk_load(sbase + OFF_F1, fimg1, FIMG, bar_f);
  }
  __syncthreads();
  const float inv_s = ROLE == 1 ? 1.f / sp[0] : 0.f;
  mbar_wait(bar_f, 0);
  // work items: U -> token t = bid + k NW ; V -> token pair (2v, 2v+1), v = bid + k NW
  const int nitems = ROLE == 0 ? M : (M + 1) / 2;
  // tiles of this WG: phase A (registers in) and phase B (smem in): WG0 A {0,1,2} B {3,4}; WG1 A {3,4} B {0,1,2}.
  // A V pair with one token (odd M) only needs tiles 0..2 in both phases: WG0 {0, 2}, WG1 {1}.
  auto tiles = [&](int it, int& a0, int& na, int& as, int& b0, int& nb, int& bs) {
    if (ROLE == 1 && 2 * it + 1 >= M) { a0 = b0 = wg; na = nb = wg ? 1 : 2; as = bs = 2; }
    else { a0 = wg ? 3 : 0; na = wg ? 2 : 3; b0 = wg ? 0 : 3; nb = wg ? 3 : 2; as = bs = 1; }
  };
  uint32_t af[40], nf[40];
  float acc[80];
  auto src_rows = [&](int item, int i, const uint8_t*& s0, const uint8_t*& s1, bool& v0, bool& v1) {
    const int r0 = 64 * i + 16 * w + q, r1 = r0 + 8;
    if (ROLE == 0) {
      const uint8_t* base = gu + (size_t)item * 2 * MATB;
      s0 = base + (r0 >= R) * MATB + (r0 % R) * 320; s1 = base + (r1 >= R) * MATB + (r1 % R) * 320; v0 = v1 = true;
    } else {
      const int t0 = 2 * item + (r0 >= R), t1 = 2 * item + (r1 >= R);
      v0 = t0 < M; v1 = t1 < M;
      s0 = hbuf + (size_t)(v0 ? t0 : 0) * MATB + (r0 % R) * 320; s1 = hbuf + (size_t)(v1 ? t1 : 0) * MATB + (r1 % R) * 320;
    }
  };
  int item = bid;
  if (item < nitems) {
    if (ROLE == 1 && threadIdx.x == 0) {
      if (spin_flag(flags + 2 * item, err, 64) && 2 * item + 1 < M) spin_flag(flags + 2 * item + 1, err, 64);
    }
    if (ROLE == 1) named_bar_sync(3, 256);
    int a0, na, as, b0, nb, bs; tiles(item, a0, na, as, b0, nb, bs);
    const uint8_t *s0, *s1; bool v0, v1;
    src_rows(item, a0, s0, s1, v0, v1);
    k32_load<ROLE, DBG>(nf, s0, s1, v0, v1, p, lo, hi, err);
  }
  K32_MARK(4);
  for (; item < nitems; item += NW) {
    int a0, na, as, b0, nb, bs; tiles(item, a0, na, as, b0, nb, bs);
    pacc[5] += 1;
    const uint32_t f0s = opaque(sbase + OFF_F0), f1s = opaque(sbase + OFF_F1), buf = opaque(sbase + OFF_BUF);
    if (ROLE == 0 && threadIdx.x == 0 && item + NW < nitems) prefetch_l2(gu + (size_t)(item + NW) * 2 * MATB, 2 * MATB);
    // ---- phase A: tiles a0 .. a0 + na - 1, A from registers; result transposed into the smem A tiles of phase B
    for (int ii = 0; ii < na; ii++) {
      const int i = a0 + as * ii;
      #pragma unroll
      for (int j = 0; j < 40; j++) af[j] = nf[j];
      wg_fence();
      #pragma unroll
      for (int st = 0; st < 10; st++) wg_rs_160(acc, &af[4 * st], k32_desc(f0s + k32_bkoff(st), st), st);
      wg_commit();
      if (ii + 1 < na) {                                         // next tile of this item
        const uint8_t *s0, *s1; bool v0, v1;
        src_rows(item, i + as, s0, s1, v0, v1);
        k32_load<ROLE, DBG>(nf, s0, s1, v0, v1, p, lo, hi, err);
      }
      wg_wait<0>(); fence_f<80>(acc); fence_u<40>(af);
      #pragma unroll
      for (int jb = 0; jb < 20; jb += 2) {
        const int mi = lane >> 3, m = lane & 7, jbp = jb + (mi >> 1), hh = mi & 1;
        const int rho = 64 * i + 16 * w + 8 * hh;                // first of 8 consecutive rows of this 8x8 block
        const int n = 8 * jbp + m;                               // output column of the stage (memory row after trans)
        uint32_t addr;
        if (ROLE == 0) {   // Q^T: c' = n, rows (tensor, r): S2 tile n/32, row 16((n%32)/8) + 8 tensor + n%8, K = r
          const int ten = rho >= R, r0 = rho % R;
          addr = k32_chunk(buf + (n >> 5) * TILE, 16 * ((n & 31) >> 3) + 8 * ten + (n & 7), r0);
        } else {           // D3^T: r2 = n, rows (token, c'): S4 row 160 token + r2, K = c'
          const int tk = rho >= R, c0 = rho % R, srow = R * tk + n;
          addr = k32_chunk(buf + (srow >> 6) * TILE, srow & 63, c0);
        }
        if (DBG == 1) addr = schk(addr, 16, buf, buf + 5 * TILE, err, 2);
        stmatrix_x4_trans(addr, pack_bf16(acc[4 * jb], acc[4 * jb + 1]), pack_bf16(acc[4 * jb + 2], acc[4 * jb + 3]),
                          pack_bf16(acc[4 * jb + 4], acc[4 * jb + 5]), pack_bf16(acc[4 * jb + 6], acc[4 * jb + 7]));
      }
    }
    K32_MARK(0);
    fence_proxy_async();
    named_bar_sync(1, 256);                                      // all phase-B A tiles written
    if (ROLE == 1) {                                             // H^T of this pair consumed: release flags, drop lines
      const int t0 = 2 * item;
      if (threadIdx.x == 0) { flags[t0] = 0; if (t0 + 1 < M) flags[t0 + 1] = 0; }
      for (int ln = threadIdx.x; ln < 2 * MATB / 128; ln += 256) {
        const int tk = t0 + ln / (MATB / 128);
        if (tk < M && (DBG != 1 || gchk(hbuf + (size_t)tk * MATB + (ln % (MATB / 128)) * 128, 128, hbuf, hbuf + (size_t)M * MATB, err, 8)))
          discard_l2(hbuf + (size_t)tk * MATB + (ln % (MATB / 128)) * 128);
      }
    }
    const int nxt = item + NW;
    K32_MARK(1);
    // ---- phase B: tiles b0 .. b0 + nb - 1, A from smem
    for (int jj = 0; jj < nb; jj++) {
      const int j = b0 + bs * jj;
      wg_fence();
      #pragma unroll
      for (int st = 0; st < 10; st++)
        wg_ss_160(acc, k32_desc(buf + j * TILE + k32_akoff(st), st), k32_desc(f1s + k32_bkoff(st), st), st);
      wg_commit();
      if (jj == 0 && nxt < nitems && ROLE == 0) {                 // U: next token's X does not depend on anyone
        const uint8_t *s0, *s1; bool v0, v1;
        src_rows(nxt, a0, s0, s1, v0, v1);                       // (U: same tile assignment for every token)
        k32_load<ROLE, DBG>(nf, s0, s1, v0, v1, p, lo, hi, err);
      }
      wg_wait<0>(); fence_f<80>(acc);
      if (ROLE == 0) {   // rows 16w + q: (g, c'), 16w + q + 8: (u, c'), c' = 32j + 8w + q; cols -> r' = 40p + 2jb + e
        const int cp = 32 * j + 8 * w + q;
        uint32_t hw[20];
        #pragma unroll
        for (int jb = 0; jb < 20; jb++)
          hw[jb] = pack_bf16(silu_mul(acc[4 * jb], acc[4 * jb + 2]), silu_mul(acc[4 * jb + 1], acc[4 * jb + 3]));
        uint4* dst = reinterpret_cast<uint4*>(hbuf + (size_t)item * MATB + cp * 320 + 80 * p);
        #pragma unroll
        for (int x = 0; x < 5; x++)
          if (DBG != 1 || gchk(dst + x, 16, hbuf, hbuf + (size_t)M * MATB, err, 16))
            dst[x] = make_uint4(hw[4 * x], hw[4 * x + 1], hw[4 * x + 2], hw[4 * x + 3]);
      } else {           // rows (token, r2), cols -> c3 = 40p + 2jb + e
        #pragma unroll
        for (int hh = 0; hh < 2; hh++) {
          const int rho = 64 * j + 16 * w + q + 8 * hh, tk = 2 * item + (rho >= R), r2 = rho % R;
          if (tk < M) {
            uint32_t ow[10];
            #pragma unroll
            for (int x = 0; x < 10; x++)
              ow[x] = pack_fp8(acc[8 * x + 2 * hh] * inv_s, acc[8 * x + 2 * hh + 1] * inv_s) |
                      ((uint32_t)pack_fp8(acc[8 * x + 4 + 2 * hh] * inv_s, acc[8 * x + 4 + 2 * hh + 1] * inv_s) << 16);
            uint2* dst = reinterpret_cast<uint2*>(out + (size_t)tk * NN + r2 * R + 40 * p);
            #pragma unroll
            for (int x = 0; x < 5; x++)
              if (DBG != 1 || gchk(dst + x, 8, out, out + (size_t)M * NN, err, 32)) dst[x] = make_uint2(ow[2 * x], ow[2 * x + 1]);
          }
        }
      }
    }
    K32_MARK(2);
    if (ROLE == 0) __threadfence();                              // H^T stores visible before the flag
    if (ROLE == 1 && threadIdx.x == 0 && nxt < nitems) {         // V: wait until the next pair's H^T is ready
      if (spin_flag(flags + 2 * nxt, err, 64) && 2 * nxt + 1 < M) spin_flag(flags + 2 * nxt + 1, err, 64);
    }
    named_bar_sync(2, 256);                                      // phase B done: smem A tiles free
    if (ROLE == 0 && threadIdx.x == 0) st_release(flags + item, 1);
    if (ROLE == 1 && nxt < nitems) {                             // V: next pair's H^T is ready (thread 0 waited above)
      int na0, nna, nas, nb0, nnb, nbs; tiles(nxt, na0, nna, nas, nb0, nnb, nbs);
      const uint8_t *s0, *s1; bool v0, v1;
      src_rows(nxt, na0, s0, s1, v0, v1);
      k32_load<ROLE, DBG>(nf, s0, s1, v0, v1, p, lo, hi, err);
    }
    K32_MARK(3);
  }
  if (DBG == 2 && (threadIdx.x & 127) == 0)
    for (int i = 0; i < 6; i++) atomicAdd((unsigned long long*)&prof[(ROLE * 2 + (threadIdx.x >> 7)) * 8 + i], (unsigned long long)pacc[i]);
#undef K32_MARK
}

// one launch: CTAs [0, NU) are U-SMs, [NU, NU + NV) are V-SMs (lower indices are dispatched first, so every V-SM only
// ever waits on U-SMs that are already running)
template <int DBG>
__global__ void __launch_bounds__(256, 1)
k32_kernel(const uint8_t* __restrict__ gu, uint8_t* __restrict__ hbuf, int* __restrict__ flags, uint8_t* __restrict__ out,
           const uint8_t* __restrict__ u0, const uint8_t* __restrict__ u1, const uint8_t* __restrict__ v0,
           const uint8_t* __restrict__ v1, const float* __restrict__ sp, int M, int NU, int NV, int* err, long long* prof) {
  if ((int)blockIdx.x < NU) k32_body<0, DBG>(gu, hbuf, flags, out, u0, u1, sp, M, NU, err, blockIdx.x, prof);
  else k32_body<1, DBG>(gu, hbuf, flags, out, v0, v1, sp, M, NV, err, blockIdx.x - NU, prof);
}

void k32_run(torch::Tensor gu, torch::Tensor h8, torch::Tensor s, torch::Tensor hbuf, torch::Tensor flags,
             torch::Tensor uimg0, torch::Tensor uimg1, torch::Tensor vimg0, torch::Tensor vimg1, int64_t nu_max, int64_t nv_max,
             torch::Tensor err, torch::Tensor prof, bool dbg) {
  using namespace k32;
  const int M = h8.size(0);
  TORCH_CHECK(gu.is_contiguous() && h8.is_contiguous() && gu.size(1) == 2 * NN && h8.size(1) == NN && gu.size(0) == M);
  TORCH_CHECK(hbuf.numel() >= (int64_t)M * MATB && flags.numel() >= M && flags.scalar_type() == torch::kInt32);
  TORCH_CHECK(uimg0.numel() == FIMG && uimg1.numel() == FIMG && vimg0.numel() == FIMG && vimg1.numel() == FIMG);
  for (auto* t : {&gu, &h8, &hbuf, &uimg0, &uimg1, &vimg0, &vimg1})
    TORCH_CHECK(((uintptr_t)t->data_ptr() % 256) == 0, "kronecker_b k32: buffer not 256-byte aligned");
  TORCH_CHECK(err.numel() >= 1 && err.scalar_type() == torch::kInt32, "kronecker_b k32: err flag");
  int* errp = err.data_ptr<int>();                     // always on: bounded waits record timeouts here (sticky)
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(k32_kernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    cudaFuncSetAttribute(k32_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    cudaFuncSetAttribute(k32_kernel<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM); attr = true; }
  const int nu = (int)std::min<int64_t>(nu_max, M), nv = (int)std::min<int64_t>(nv_max, (M + 1) / 2);
  const bool prf = prof.numel() > 0;
  (dbg ? k32_kernel<1> : prf ? k32_kernel<2> : k32_kernel<0>)<<<nu + nv, 256, SMEM, at::cuda::getCurrentCUDAStream()>>>(
      (const uint8_t*)gu.data_ptr(), (uint8_t*)hbuf.data_ptr(), flags.data_ptr<int>(), (uint8_t*)h8.data_ptr(),
      (const uint8_t*)uimg0.data_ptr(), (const uint8_t*)uimg1.data_ptr(), (const uint8_t*)vimg0.data_ptr(),
      (const uint8_t*)vimg1.data_ptr(), s.data_ptr<float>(), M, nu, nv, errp, prf ? (long long*)prof.data_ptr() : nullptr);
}
'''

# ---------------------------------------------------------------- 32B kernel, clusters (v6) ---------------------------
# Same math and smem layouts as k32 (U-role: B1, A1 -> H^T; V-role: A2, B2 -> Y), but
#  - roles live in clusters of 3 CTAs (rank 0, 1: U for tokens 2p, 2p + 1; rank 2: V for the pair p), so every wait is
#    on a CTA that is co-scheduled with the waiter (cluster guarantee): no global flags, no co-residency assumption;
#  - H^T goes through a fixed L2 ring (NSLOT slots per U CTA, independent of M), handshakes are DSMEM mbarriers
#    (U -> V "full", V -> U "empty"), all waits are bounded (2 s, then an error bit and no further waiting: no hang);
#  - each 64-row tile is split into two N = 80 halves: 10 units per phase, 5 per warpgroup (balanced), software-
#    pipelined (unit u + 1 is issued before the epilogue of unit u, across the phase B -> next item boundary too).
K32C = r'''
namespace k32c {
constexpr int R = 160, NN = 25600, MATB = NN * 2;
constexpr int TILE = 20480, FIMG = 51200, NSLOT = 2;
constexpr int OFF_F0 = 0, OFF_F1 = FIMG, OFF_BUF = 2 * FIMG, OFF_BAR = OFF_BUF + 5 * TILE;
constexpr int NBAR = 1 + 3 * NSLOT;                 // factors, full[2][NSLOT] (V side), empty[NSLOT] (U side)
constexpr int SMEM = OFF_BAR + 8 * NBAR + 1024;
}
DEVI uint32_t cluster_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
DEVI uint32_t mapa_rank(uint32_t a, uint32_t rank) {
  uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r; }
DEVI void mbar_arrive_cluster(uint32_t caddr) {
  asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" :: "r"(caddr) : "memory"); }
DEVI void cluster_sync_all() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory"); }
DEVI uint32_t mbar_try_acq(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}"
               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  return ok;
}
// bounded wait: after 2 s sets *err |= code and `abort` (all later waits of this thread return at once): wrong output,
// but the kernel terminates (no hang, no trap)
DEVI void mbar_wait_b(uint32_t bar, uint32_t parity, int* err, int code, bool& abort) {
  if (abort || mbar_try_acq(bar, parity)) return;
  const uint64_t t0 = gtimer();
  while (!mbar_try_acq(bar, parity))
    if (gtimer() - t0 > 2000000000ull) { atomicOr(err, code); abort = true; return; }
}

#define K32C_ISSUE_A(acc, f, h) { const uint32_t f0s_ = opaque(sbase + OFF_F0); wg_fence(); \
    _Pragma("unroll") for (int st = 0; st < 10; st++) \
      wg_rs_80(acc, &(f)[4 * st], k32_desc(f0s_ + k32_bkoff(st) + (h) * (st < 8 ? 10240 : 5120), st), st); wg_commit(); }
#define K32C_ISSUE_B(acc, tile, h) { const uint32_t f1s_ = opaque(sbase + OFF_F1), bt_ = opaque(sbase + OFF_BUF) + (tile) * TILE; \
    wg_fence(); _Pragma("unroll") for (int st = 0; st < 10; st++) \
      wg_ss_80(acc, k32_desc(bt_ + k32_akoff(st), st), k32_desc(f1s_ + k32_bkoff(st) + (h) * (st < 8 ? 10240 : 5120), st), st); \
    wg_commit(); }

// branch-free k32_chunk (a branch between a wgmma wait and the accumulator reads makes ptxas serialize the wgmma)
DEVI uint32_t k32c_chunk(uint32_t tile, int row, int k) {
  const uint32_t a = (k >> 6) * 8192 + row * 128 + ((((k & 63) >> 3) ^ (row & 7)) << 4);
  const uint32_t b = 16384 + row * 64 + ((((k - 128) >> 3) ^ ((row >> 1) & 3)) << 4);
  return tile + (k < 128 ? a : b);
}

template <int ROLE, int DBG>
DEVI void k32c_body(const uint8_t* __restrict__ gu, uint8_t* __restrict__ hring, uint8_t* __restrict__ out,
                    const float* __restrict__ sp, const int M, int* __restrict__ err, const int cid, const int NC,
                    const int rank, const uint32_t sbase) {
  using namespace k32c;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, wg = warp >> 2, w = warp & 3, q = lane >> 2, p = lane & 3;
  const bool leader = (threadIdx.x & 127) == 0;
  bool abort = false;
  const uint32_t bar_f = sbase + OFF_BAR;
  auto bar_full = [&](int u, int s) { return sbase + OFF_BAR + 8 + 8 * (u * NSLOT + s); };
  auto bar_empty = [&](int s) { return sbase + OFF_BAR + 8 + 16 * NSLOT + 8 * s; };
  const float inv_s = ROLE == 1 ? 1.f / sp[0] : 0.f;
  const int npairs = (M + 1) / 2;
  const int nown = ROLE == 0 ? (rank == 0 ? npairs : M / 2) : npairs;     // pairs this CTA works on: cid + i NC < nown
  const int nit = cid < nown ? (nown - 1 - cid) / NC + 1 : 0;
  int nfull = nit;                                                           // V: last pair with one token -> peeled
  if (ROLE == 1 && nit > 0 && (M & 1) && cid + (nit - 1) * NC == npairs - 1) nfull = nit - 1;
  const size_t ringb = (size_t)NC * 2 * NSLOT * MATB;
  const uint8_t* lo = ROLE == 0 ? gu : hring;
  const uint8_t* hi = ROLE == 0 ? gu + (size_t)M * 2 * MATB : hring + ringb;
  auto slot = [&](int u, int s) { return hring + ((size_t)(cid * 2 + u) * NSLOT + s) * MATB; };
  // A fragments (rows 64 tile + 16 w + q, + 8) of item i: U -> X rows (gate | up), V -> H^T rows (token 2p | 2p + 1)
  auto loadF = [&](uint32_t* f, int i, int tile) {
    const int r0 = 64 * tile + 16 * w + q, r1 = r0 + 8, pi = cid + i * NC;
    const uint8_t *s0, *s1; bool v0, v1;
    if (ROLE == 0) {
      const uint8_t* base = gu + (size_t)(2 * pi + rank) * 2 * MATB;
      s0 = base + (r0 >= R) * MATB + (r0 % R) * 320; s1 = base + (r1 >= R) * MATB + (r1 % R) * 320; v0 = v1 = true;
    } else {
      const int ntok = min(2, M - 2 * pi), s = i % NSLOT;
      v0 = (r0 >= R ? 1 : 0) < ntok; v1 = (r1 >= R ? 1 : 0) < ntok;
      s0 = slot(r0 >= R, s) + (r0 % R) * 320; s1 = slot(r1 >= R, s) + (r1 % R) * 320;
    }
    k32_load<ROLE, DBG>(f, s0, s1, v0, v1, p, lo, hi, err);
  };
  // phase A epilogue: tile result (bf16) transposed into the phase-B A tiles (same layouts as k32)
  auto epiA = [&](const float* acc, int tile, int h) {
    const uint32_t buf = sbase + OFF_BUF;
    #pragma unroll
    for (int jb = 0; jb < 10; jb += 2) {
      const int mi = lane >> 3, m = lane & 7, jbp = jb + (mi >> 1), hh = mi & 1;
      const int rho = 64 * tile + 16 * w + 8 * hh, n = 80 * h + 8 * jbp + m;
      uint32_t addr;
      if (ROLE == 0) { const int ten = rho >= R, r0 = rho % R; addr = k32c_chunk(buf + (n >> 5) * TILE, 16 * ((n & 31) >> 3) + 8 * ten + (n & 7), r0); }
      else { const int tk = rho >= R, c0 = rho % R, srow = R * tk + n; addr = k32c_chunk(buf + (srow >> 6) * TILE, srow & 63, c0); }
      if (DBG) addr = schk(addr, 16, buf, buf + 5 * TILE, err, 2);
      stmatrix_x4_trans(addr, pack_bf16(acc[4 * jb], acc[4 * jb + 1]), pack_bf16(acc[4 * jb + 2], acc[4 * jb + 3]),
                        pack_bf16(acc[4 * jb + 4], acc[4 * jb + 5]), pack_bf16(acc[4 * jb + 6], acc[4 * jb + 7]));
    }
  };
  // phase B epilogue: U -> silu(g) * u -> H^T rows c' (bf16, ring slot); V -> FP8 rows (token, r2) of the output
  auto epiB = [&](const float* acc, int tile, int h, int i) {
    const int pi = cid + i * NC;
    if (ROLE == 0) {
      const int cp = 32 * tile + 8 * w + q;
      uint32_t hw[10];
      #pragma unroll
      for (int jb = 0; jb < 10; jb++)
        hw[jb] = pack_bf16(silu_mul(acc[4 * jb], acc[4 * jb + 2]), silu_mul(acc[4 * jb + 1], acc[4 * jb + 3]));
      uint2* dst = reinterpret_cast<uint2*>(slot(rank, i % NSLOT) + cp * 320 + 80 * p + 40 * h);
      #pragma unroll
      for (int x = 0; x < 5; x++)
        if (DBG != 1 || gchk(dst + x, 8, hring, hring + ringb, err, 16)) dst[x] = make_uint2(hw[2 * x], hw[2 * x + 1]);
    } else {
      #pragma unroll
      for (int hh = 0; hh < 2; hh++) {
        const int rho = 64 * tile + 16 * w + q + 8 * hh, tk = 2 * pi + (rho >= R), r2 = rho % R;
        uint32_t v[5];                              // converted unconditionally (no branch around accumulator reads)
        #pragma unroll
        for (int x = 0; x < 5; x++)
          v[x] = pack_fp8(acc[8 * x + 2 * hh] * inv_s, acc[8 * x + 2 * hh + 1] * inv_s) |
                 ((uint32_t)pack_fp8(acc[8 * x + 4 + 2 * hh] * inv_s, acc[8 * x + 4 + 2 * hh + 1] * inv_s) << 16);
        if (tk < M) {
          uint32_t* dst = reinterpret_cast<uint32_t*>(out + (size_t)tk * NN + r2 * R + 40 * p + 20 * h);
          #pragma unroll
          for (int x = 0; x < 5; x++)
            if (DBG != 1 || gchk(dst + x, 4, out, out + (size_t)M * NN, err, 32)) dst[x] = v[x];
        }
      }
    }
  };
  auto wait_full = [&](int i) {                     // V: H^T of item i written by both U CTAs
    const int pi = cid + i * NC, s = i % NSLOT, par = (i / NSLOT) & 1;
    mbar_wait_b(bar_full(0, s), par, err, 0x100, abort);
    if (2 * pi + 1 < M) mbar_wait_b(bar_full(1, s), par, err, 0x200, abort);
  };
  auto release_slot = [&](int i) {                  // V: H^T of item i consumed (its fragments fed finished MMAs)
    const int pi = cid + i * NC, s = i % NSLOT;
    mbar_arrive_cluster(mapa_rank(bar_empty(s), 0));
    if (2 * pi + 1 < M) mbar_arrive_cluster(mapa_rank(bar_empty(s), 1));
  };
  float acc0[40], acc1[40];
  uint32_t fA[40], fB[40];
  // units of a full item (5 tiles x 2 N halves), per warpgroup: (T0,0) (T0,1) (T1,0) (T1,1) (2,wg)
  const int T0 = wg ? 3 : 0, T1 = wg ? 4 : 1, T2 = 2, H4 = wg;
  // item body: starts and ends with no wgmma in flight (a group carried in flight across the loop back-edge and re-issued
  // in the body makes ptxas serialize every wgmma, C7514). HN (compile time): another full item follows; its first two
  // tiles' fragments are loaded during this item's phase B.
  auto item = [&](int i, auto hn_) {
    constexpr bool HN = decltype(hn_)::value;
    const int s = i % NSLOT;
    if (ROLE == 0 && threadIdx.x == 0 && HN)        // next token's X into L2 (read during phase B of this item)
      prefetch_l2(gu + (size_t)(2 * (cid + (i + 1) * NC) + rank) * 2 * MATB, 2 * MATB);
    // ---------------- phase A
    K32C_ISSUE_A(acc0, fA, 0)
    K32C_ISSUE_A(acc1, fA, 1)
    wg_wait<1>(); fence_f<40>(acc0);
    named_bar_sync(6 - wg, 256);                    // the other warpgroup has finished reading buf (item i - 1)
    epiA(acc0, T0, 0);
    K32C_ISSUE_A(acc0, fB, 0)
    wg_wait<1>(); fence_f<40>(acc1); fence_u<40>(fA);
    epiA(acc1, T0, 1);
    loadF(fA, i, T2);
    K32C_ISSUE_A(acc1, fB, 1)
    wg_wait<1>(); fence_f<40>(acc0);
    epiA(acc0, T1, 0);
    K32C_ISSUE_A(acc0, fA, H4)
    wg_wait<1>(); fence_f<40>(acc1); fence_u<40>(fB);
    epiA(acc1, T1, 1);
    wg_wait<0>(); fence_f<40>(acc0); fence_u<40>(fA);
    epiA(acc0, T2, H4);
    fence_proxy_async();
    named_bar_sync(4, 256);                         // all phase-B A tiles written
    if (ROLE == 1 && threadIdx.x == 0) release_slot(i);
    // ---------------- phase B
    K32C_ISSUE_B(acc1, T0, 0)
    K32C_ISSUE_B(acc0, T0, 1)
    if constexpr (HN) {
      if (ROLE == 1) wait_full(i + 1);
      loadF(fA, i + 1, T0); loadF(fB, i + 1, T1);
    }
    if (ROLE == 0) mbar_wait_b(bar_empty(s), ((i / NSLOT) & 1) ^ 1, err, 0x800, abort);   // slot s free again
    wg_wait<1>(); fence_f<40>(acc1);
    epiB(acc1, T0, 0, i);
    K32C_ISSUE_B(acc1, T1, 0)
    wg_wait<1>(); fence_f<40>(acc0);
    epiB(acc0, T0, 1, i);
    K32C_ISSUE_B(acc0, T1, 1)
    wg_wait<1>(); fence_f<40>(acc1);
    epiB(acc1, T1, 0, i);
    K32C_ISSUE_B(acc1, T2, H4)
    wg_wait<1>(); fence_f<40>(acc0);
    epiB(acc0, T1, 1, i);
    wg_wait<0>(); fence_f<40>(acc1);
    if constexpr (HN) asm volatile("bar.arrive %0, 256;" :: "r"(5 + wg) : "memory");   // my reads of buf are done
    epiB(acc1, T2, H4, i);
    if (ROLE == 0) {                                // this warpgroup's half of H^T(item i) is in the slot: tell V
      __threadfence();
      named_bar_sync(1 + wg, 128);
      if (leader) mbar_arrive_cluster(mapa_rank(bar_full(rank, s), 2));
    }
  };
  mbar_wait_b(bar_f, 0, err, 0x400, abort);
  if (nfull > 0) {
    if (ROLE == 1) wait_full(0);
    loadF(fA, 0, T0); loadF(fB, 0, T1);
    asm volatile("bar.arrive %0, 256;" :: "r"(5 + wg) : "memory");   // buf is free (pairs with item 0's sync)
    int i = 0;
    for (; i < nfull - 1; i++) item(i, std::true_type{});
    item(i, std::false_type{});
  }
  if (ROLE == 1 && nit > nfull) {                   // V: final pair with a single token (M odd): 3 tiles per phase
    const int i = nfull, S0 = wg, S2 = 2;           // units: WG0 (0,0) (0,1) (2,0); WG1 (1,0) (1,1) (2,1)
    wait_full(i);
    loadF(fA, i, S0); loadF(fB, i, S2);
    named_bar_sync(4, 256);                         // both warpgroups done with buf
    K32C_ISSUE_A(acc0, fA, 0)
    K32C_ISSUE_A(acc1, fA, 1)
    wg_wait<1>(); fence_f<40>(acc0);
    epiA(acc0, S0, 0);
    K32C_ISSUE_A(acc0, fB, wg)
    wg_wait<1>(); fence_f<40>(acc1);
    epiA(acc1, S0, 1);
    wg_wait<0>(); fence_f<40>(acc0); fence_u<40>(fA); fence_u<40>(fB);
    epiA(acc0, S2, wg);
    fence_proxy_async();
    named_bar_sync(4, 256);
    K32C_ISSUE_B(acc1, S0, 0)
    K32C_ISSUE_B(acc0, S0, 1)
    wg_wait<1>(); fence_f<40>(acc1);
    epiB(acc1, S0, 0, i);
    K32C_ISSUE_B(acc1, S2, wg)
    wg_wait<1>(); fence_f<40>(acc0);
    epiB(acc0, S0, 1, i);
    wg_wait<0>(); fence_f<40>(acc1);
    epiB(acc1, S2, wg, i);
  }
}

template <int DBG>
__global__ void __cluster_dims__(3, 1, 1) __launch_bounds__(256, 1)
k32c_kernel(const uint8_t* __restrict__ gu, uint8_t* __restrict__ hring, uint8_t* __restrict__ out,
            const uint8_t* __restrict__ u0, const uint8_t* __restrict__ u1, const uint8_t* __restrict__ v0,
            const uint8_t* __restrict__ v1, const float* __restrict__ sp, int M, int* __restrict__ err) {
  using namespace k32c;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t sbase = (smem_u32(smem_raw) + 1023) & ~1023u;
  const int rank = (int)cluster_rank(), cid = blockIdx.x / 3, NC = gridDim.x / 3;
  const uint32_t bar = sbase + OFF_BAR;
  if (threadIdx.x == 0) {
    for (int i = 0; i < NBAR; i++) mbar_init(bar + 8 * i, (i >= 1 && i <= 2 * NSLOT) ? 2 : 1);
    fence_barrier_init();
    mbar_expect_tx(bar, 2 * FIMG);
    bulk_load(sbase + OFF_F0, rank < 2 ? u0 : v0, FIMG, bar);
    bulk_load(sbase + OFF_F1, rank < 2 ? u1 : v1, FIMG, bar);
  }
  cluster_sync_all();                               // barrier inits visible cluster-wide before any remote arrive
#ifndef K32C_ROLES
#define K32C_ROLES 3
#endif
#if K32C_ROLES & 1
  if (rank < 2) k32c_body<0, DBG>(gu, hring, out, sp, M, err, cid, NC, rank, sbase);
#endif
#if K32C_ROLES & 2
  if (rank == 2) k32c_body<1, DBG>(gu, hring, out, sp, M, err, cid, NC, rank, sbase);
#endif
  cluster_sync_all();                               // no CTA exits while a peer may still arrive on its barriers
}

static int64_t g_k32c_maxc = -1;
int64_t k32c_max_clusters() {
  using namespace k32c;
  if (g_k32c_maxc < 0) {
    for (auto f : {k32c_kernel<0>, k32c_kernel<1>})
      TORCH_CHECK(cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) == cudaSuccess, "smem attr");
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(3 * 132); cfg.blockDim = dim3(256); cfg.dynamicSmemBytes = SMEM;
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = 3; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
    cfg.attrs = at; cfg.numAttrs = 1;
    int n = 0;
    cudaError_t e = cudaOccupancyMaxActiveClusters(&n, (void*)k32c_kernel<0>, &cfg);
    TORCH_CHECK(e == cudaSuccess && n > 0, "cudaOccupancyMaxActiveClusters failed: ", cudaGetErrorString(e), " n=", n);
    g_k32c_maxc = n;
  }
  return g_k32c_maxc;
}

void k32c_run(torch::Tensor gu, torch::Tensor h8, torch::Tensor s, torch::Tensor hring, torch::Tensor u0, torch::Tensor u1,
              torch::Tensor v0, torch::Tensor v1, int64_t nc_max, torch::Tensor err, bool dbg) {
  using namespace k32c;
  const int64_t M = h8.size(0);
  TORCH_CHECK(M >= 1 && M < (1LL << 30) / MATB * 8, "kronecker_b k32c: bad M");
  TORCH_CHECK(gu.is_cuda() && gu.is_contiguous() && gu.scalar_type() == torch::kBFloat16 && gu.dim() == 2 &&
              gu.size(0) == M && gu.size(1) == 2 * NN, "kronecker_b k32c: gu must be M x 51200 bf16 contiguous");
  TORCH_CHECK(h8.is_contiguous() && h8.dim() == 2 && h8.size(1) == NN && h8.element_size() == 1, "kronecker_b k32c: h8");
  TORCH_CHECK(s.numel() == 1 && s.scalar_type() == torch::kFloat32, "kronecker_b k32c: s");
  TORCH_CHECK(err.numel() >= 1 && err.scalar_type() == torch::kInt32, "kronecker_b k32c: err");
  for (auto* t : {&u0, &u1, &v0, &v1}) TORCH_CHECK(t->numel() == FIMG && t->is_contiguous(), "kronecker_b k32c: factor image");
  for (auto* t : {&gu, &h8, &hring, &u0, &u1, &v0, &v1})
    TORCH_CHECK(((uintptr_t)t->data_ptr() % 16) == 0, "kronecker_b k32c: buffer not 16-byte aligned");
  const int64_t maxc = k32c_max_clusters();
  const int nc = (int)std::min<int64_t>(std::min<int64_t>(nc_max, maxc), (M + 1) / 2);
  TORCH_CHECK(nc >= 1 && hring.numel() >= (int64_t)nc * 2 * NSLOT * MATB, "kronecker_b k32c: H ring too small");
  (dbg ? k32c_kernel<1> : k32c_kernel<0>)<<<3 * nc, 256, SMEM, at::cuda::getCurrentCUDAStream()>>>(
      (const uint8_t*)gu.data_ptr(), (uint8_t*)hring.data_ptr(), (uint8_t*)h8.data_ptr(), (const uint8_t*)u0.data_ptr(),
      (const uint8_t*)u1.data_ptr(), (const uint8_t*)v0.data_ptr(), (const uint8_t*)v1.data_ptr(), s.data_ptr<float>(),
      (int)M, err.data_ptr<int>());
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "kronecker_b k32c: launch failed");
}
'''

CPP = r'''
#include <torch/extension.h>
void k8_run(torch::Tensor gu, torch::Tensor h8, torch::Tensor s, torch::Tensor b1frag, torch::Tensor a1img,
            torch::Tensor a2img, torch::Tensor b2img, int64_t grid, torch::Tensor prof);
std::vector<int64_t> k8_attrs();
void k32_run(torch::Tensor gu, torch::Tensor h8, torch::Tensor s, torch::Tensor hbuf, torch::Tensor flags,
             torch::Tensor uimg0, torch::Tensor uimg1, torch::Tensor vimg0, torch::Tensor vimg1, int64_t nu_max, int64_t nv_max,
             torch::Tensor err, torch::Tensor prof, bool dbg);
void k8p_run(torch::Tensor gu, torch::Tensor h8, torch::Tensor s, torch::Tensor b1frag, torch::Tensor a1img,
             torch::Tensor a2img, torch::Tensor b2img, int64_t grid, torch::Tensor prof, int64_t single_max, torch::Tensor err);
int64_t k32c_max_clusters();
void k32c_run(torch::Tensor gu, torch::Tensor h8, torch::Tensor s, torch::Tensor hring, torch::Tensor u0, torch::Tensor u1,
              torch::Tensor v0, torch::Tensor v1, int64_t nc_max, torch::Tensor err, bool dbg);
'''


EARLY_S4 = """    const int pb = (k - 1) & 1;
    if constexpr (HP) {
      mbar_wait(bar_d3f + 8 * pb, ((k - 1) >> 1) & 1);
      const uint32_t b2s = opaque(sbase + OFF_B2), d3p = opaque(sbase + OFF_D3 + pb * D3B);
      wg_fence();
      #pragma unroll
      for (int kk = 0; kk < 8; kk++)
        wg_ss_96(y4, desc_sw128(b2s + (kk >> 2) * 16384 + wg * 8192 + (kk & 3) * 32), desc_sw128(d3p + (kk >> 2) * 12288 + (kk & 3) * 32), kk);
    }
    wg_commit();
"""


def build(name="kronecker_b_v6", verbose=False, silu=None):
    # KB_S4_LATE=1: in the 8B ping-pong body issue S4 of the previous token after (not during) the second SiLU half
    # (fewer registers in flight: 224 instead of 250). silu (or env KB_SILU): 0 = ex2.approx + Newton (FP32 accurate;
    # default since the 2026-10-28 23:40 FP32-SiLU rule), 1 = tanh.approx (old; not allowed for results).
    silu = int(os.environ.get("KB_SILU", "0")) if silu is None else silu
    assert silu in (0, 1)
    k8p = K8P
    if os.environ.get("KB_S4_LATE") == "1":
        assert EARLY_S4 in k8p
        k8p = k8p.replace(EARLY_S4, "    const int pb = (k - 1) & 1;\n").replace(
            """    for (int j = 3; j < 6; j++) wg_rs_96(d3, &hf[4 * j], k8p_fdesc(a2s, j, 0), 1);
    wg_commit();
    wg_wait<0>(); fence_f<48>(y4);""", """    for (int j = 3; j < 6; j++) wg_rs_96(d3, &hf[4 * j], k8p_fdesc(a2s, j, 0), 1);
""" + EARLY_S4.replace("    const int pb = (k - 1) & 1;\n", "") + """    wg_wait<0>(); fence_f<48>(y4);""")
        assert k8p.count("fence_f<48>(y4); fence_f<48>(d3)") == 1
        name += "_s4late"
    name += f"_s{silu}"
    bdir = f"{BUILD}/{name}"
    os.makedirs(bdir, exist_ok=True)
    wg = ((96, True), (96, False), (48, True), (160, True), (160, False), (80, True), (80, False))
    src = COMMON + "".join(wgmma_fn(N, rs) for N, rs in wg) + K8 + k8p + K32 + K32C
    return load_inline(name, cpp_sources=CPP, cuda_sources=src,
                       functions=["k8_run", "k8_attrs", "k32_run", "k8p_run", "k32c_run", "k32c_max_clusters"],
                       extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math",
                                          "-Xptxas=-v", f"-DKB_SILU={silu}"],
                       build_directory=bdir, verbose=verbose)

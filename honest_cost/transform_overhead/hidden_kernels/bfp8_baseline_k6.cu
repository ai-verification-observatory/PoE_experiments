// bfp8_baseline k6: DIAGNOSTIC variants (never released). k4 configuration c2 (4 warps, VEC 8, one row per warp, rows
// fastest in the grid) with one extra cost added at a time, the output unchanged (correct): DIAG
//   0: none (control, = k4_c2)
//   1: the scale is stored twice (a second store of the same value to the same address from lane 1 of the group)
//   2: the scale is stored by all 16 lanes of the group (same value, same address)
//   3: the amax shuffle chain runs twice (the second pass is idempotent)
//   4: 8 extra FMULs per lane by a runtime 1.0f (p.one) on the outputs before quantisation (issue cost)
//   5: no scale store from this warp's group-first lane; instead lane 0 of every warp stores both of its groups' scales
//      after a shuffle (one lane per warp issues both stores)
// SiLU and quantisation exactly as k3 / k4. Memory safety: as k4 (RP = 1): a warp works only if row < M, its column tile
// ct < tpr and col + 8 <= n (warp-uniform early return otherwise); loads row * 2n + col and + n (16 bytes, aligned),
// h8 store row * n + col (8 bytes); every scale store index idx = (col_g / 128) * ld + row is predicated
// idx < hs_extent = (n / 128 - 1) * ld + M (launcher-checked against hs's storage); in DIAG 5, col_g is the column of the
// group's first lane (col of lane 0 or lane 16 of the same tile, both < n). No shared memory, no inter-CTA waits.
#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <stdint.h>

#define DEVI __device__ __forceinline__

struct P6 {
  const uint8_t* gu; uint8_t* h; float* hs;
  uint32_t M, n, ld;
  uint32_t tpr;            // column tiles per row = n / 256
  float one;               // 1.0f (DIAG 4)
  uint64_t hs_extent;      // (n / 128 - 1) * ld + M
};

DEVI float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DEVI float rcp(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DEVI float act(float g, float u) { return (g * rcp(1.0f + ex2(g * -1.4426950408889634f))) * u; }
DEVI uint32_t q2(float a, float b, float inv) {
  return __nv_cvt_float2_to_fp8x2(make_float2(a * inv, b * inv), __NV_SATFINITE, __NV_E4M3);
}

template <int DIAG>
__global__ void __launch_bounds__(128) k_bq6(P6 p) {
  const uint32_t lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  const uint32_t row = blockIdx.x, ct = blockIdx.y * 4 + w;
  const uint32_t col = ct * 256 + lane * 8;
  if (!(row < p.M && ct < p.tpr && col + 8 <= p.n)) return;      // warp-uniform
  const uint8_t* gp = p.gu + ((size_t)row * 2 * p.n + col) * 2;
  uint32_t g[4], u[4];
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(g[0]), "=r"(g[1]), "=r"(g[2]), "=r"(g[3]) : "l"(gp));
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(u[0]), "=r"(u[1]), "=r"(u[2]), "=r"(u[3]) : "l"(gp + (size_t)p.n * 2));
  float y[8];
  float am = 0.f;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    y[2 * i] = act(__uint_as_float(g[i] << 16), __uint_as_float(u[i] << 16));
    y[2 * i + 1] = act(__uint_as_float(g[i] & 0xffff0000u), __uint_as_float(u[i] & 0xffff0000u));
    am = fmaxf(am, fmaxf(fabsf(y[2 * i]), fabsf(y[2 * i + 1])));
  }
#pragma unroll
  for (int o = 8; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
  if constexpr (DIAG == 3) {
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
  }
  am = fmaxf(am, 1e-10f);
  const float inv = 448.0f * rcp(am);
  if constexpr (DIAG == 4) {
#pragma unroll
    for (int i = 0; i < 8; i++) y[i] *= p.one;
  }
  uint8_t* hp = p.h + (size_t)row * p.n + col;
  asm volatile("st.global.v2.u32 [%0], {%1,%2};" ::"l"(hp), "r"(q2(y[0], y[1], inv) | (q2(y[2], y[3], inv) << 16)),
               "r"(q2(y[4], y[5], inv) | (q2(y[6], y[7], inv) << 16)) : "memory");
  const float s = am * (1.0f / 448.0f);
  if constexpr (DIAG == 5) {
    const float s1 = __shfl_sync(0xffffffffu, s, 16);             // the second group's scale, from lane 16
    if (lane == 0) {
      const uint64_t i0 = (uint64_t)(col >> 7) * p.ld + row, i1 = i0 + p.ld;   // groups 2 ct and 2 ct + 1
      if (i0 < p.hs_extent) p.hs[i0] = s;
      if (i1 < p.hs_extent) p.hs[i1] = s1;
    }
  } else {
    const uint64_t idx = (uint64_t)(col >> 7) * p.ld + row;
    const bool st = DIAG == 2 ? true : DIAG == 1 ? (lane & 15) <= 1 : (lane & 15) == 0;
    if (st && idx < p.hs_extent) p.hs[idx] = s;
  }
}

typedef void (*KFn)(P6);
static const KFn TABLE6[] = {k_bq6<0>, k_bq6<1>, k_bq6<2>, k_bq6<3>, k_bq6<4>, k_bq6<5>};

int64_t launch6(int64_t diag, int64_t gu, int64_t h, int64_t hs, int64_t M, int64_t n, int64_t ld, int64_t hs_numel,
                int64_t stream) {
  if (diag < 0 || diag > 5 || M < 1 || n <= 0 || n % 256 || ld < M || ld >= (1ll << 31)) return -1;
  if ((gu & 15) || (h & 15) || (hs & 3)) return -1;
  if (M >= (1ll << 31) || M * (int64_t)n >= (1ll << 40) || 2 * (int64_t)n >= (1ll << 31)) return -1;
  P6 p;
  p.gu = (const uint8_t*)gu; p.h = (uint8_t*)h; p.hs = (float*)hs;
  p.M = (uint32_t)M; p.n = (uint32_t)n; p.ld = (uint32_t)ld; p.tpr = (uint32_t)(n / 256); p.one = 1.0f;
  p.hs_extent = (uint64_t)(n / 128 - 1) * ld + M;
  if ((int64_t)p.hs_extent > hs_numel) return -1;
  const int64_t ncb = (p.tpr + 3) / 4;
  if (ncb > 65535) return -1;
  void* args[] = {&p};
  return (int64_t)cudaLaunchKernel((const void*)TABLE6[diag], dim3((unsigned)M, (unsigned)ncb), dim3(128), args, 0,
                                   (cudaStream_t)stream);
}

// bfp8_baseline k7 (FROZEN once released): the k3 / k4 computation with NV coalesced 256-column chunks per warp, to
// amortise the per-tile instruction overhead (index math, reduction, reciprocal, stores) over 8 NV elements per lane.
//   h = silu(gate) * up in FP32: (g * rcp.approx(1 + ex2.approx(-g log2 e))) * u, exactly baseline v2 / k1 / k3 / k4;
//   per token t and 128-group: am = max(amax |h|, 1e-10), q = cvt.rn.satfinite.e4m3(h * 448 * rcp.approx(am)),
//   s = am * (1 / 448) stored token-major at hs[g * ld + t].
// Work unit: a warp covers one row and W = 256 NV consecutive columns (warp tile ct of the row): lane l loads 8
// consecutive elements (one 16-byte load of gate, one of up) at column ct W + 256 c + 8 l of each chunk c < NV, so every
// warp load instruction is one contiguous 512-byte access; the 16 lanes of a 128-group reduce its amax with 4 xor
// shuffles (the NV chunks' chains interleaved); the group's first lane stores the chunk's scale. Grid: 2-D, no integer
// division: ORD 0: x = column block (WPB warp tiles), y = row; ORD 1: x = row, y = column block (rows fastest).
// Memory safety: a warp works only if row < M, ct < tpr = n / W and (ct + 1) W <= n (host-passed M, n, tpr; the launcher
// requires n % W == 0); the check is warp-uniform (all three quantities are the same for every lane), so the full-mask
// shuffles that follow run on all 32 lanes. Then for every lane and chunk col = ct W + 256 c + 8 l <= (ct + 1) W - 8,
// so the gate / up loads (row * 2n + col and + n: 16 bytes, 16-byte aligned since col % 8 == 0 and gu is 16-byte
// aligned) and the h8 store (row * n + col: 8 bytes, 8-byte aligned) stay inside row `row` < M. Scale store index
// idx = (col / 128) * ld + row is additionally predicated idx < hs_extent = (n / 128 - 1) * ld + M, which the launcher
// checks against hs's storage float count. Register arrays are indexed with compile-time constants only. No shared
// memory, no inter-CTA waits, no wgmma.
#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <stdint.h>

#define DEVI __device__ __forceinline__

struct P7 {
  const uint8_t* gu; uint8_t* h; float* hs;
  uint32_t M, n, ld;
  uint32_t tpr;            // warp tiles per row = n / (256 NV)
  uint64_t hs_extent;      // (n / 128 - 1) * ld + M
};

DEVI float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DEVI float rcp(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DEVI float act(float g, float u) { return (g * rcp(1.0f + ex2(g * -1.4426950408889634f))) * u; }
DEVI uint32_t q2(float a, float b, float inv) {
  return __nv_cvt_float2_to_fp8x2(make_float2(a * inv, b * inv), __NV_SATFINITE, __NV_E4M3);
}

template <int WPB, int NV, int ORD>
__global__ void __launch_bounds__(WPB * 32) k_bq7(P7 p) {
  static_assert(NV == 1 || NV == 2 || NV == 4, "NV 1, 2 or 4");
  constexpr uint32_t W = 256 * NV;
  const uint32_t lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  const uint32_t row = ORD ? blockIdx.x : blockIdx.y;
  const uint32_t ct = (ORD ? blockIdx.y : blockIdx.x) * WPB + w;
  if (row >= p.M || ct >= p.tpr || (uint64_t)(ct + 1) * W > p.n) return;     // warp-uniform
  const uint32_t col0 = ct * W + lane * 8;
  const uint8_t* gp = p.gu + ((size_t)row * 2 * p.n + col0) * 2;
  uint32_t g[NV][4], u[NV][4];
#pragma unroll
  for (int c = 0; c < NV; c++) {
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(g[c][0]), "=r"(g[c][1]), "=r"(g[c][2]), "=r"(g[c][3])
                 : "l"(gp + 512 * c));
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(u[c][0]), "=r"(u[c][1]), "=r"(u[c][2]), "=r"(u[c][3])
                 : "l"(gp + (size_t)p.n * 2 + 512 * c));
  }
  float y[NV][8], am[NV];
#pragma unroll
  for (int c = 0; c < NV; c++) {
#pragma unroll
    for (int i = 0; i < 4; i++) {
      y[c][2 * i] = act(__uint_as_float(g[c][i] << 16), __uint_as_float(u[c][i] << 16));
      y[c][2 * i + 1] = act(__uint_as_float(g[c][i] & 0xffff0000u), __uint_as_float(u[c][i] & 0xffff0000u));
      const float m2 = fmaxf(fabsf(y[c][2 * i]), fabsf(y[c][2 * i + 1]));
      am[c] = i == 0 ? m2 : fmaxf(am[c], m2);
    }
  }
#pragma unroll
  for (int o = 8; o > 0; o >>= 1) {
#pragma unroll
    for (int c = 0; c < NV; c++) am[c] = fmaxf(am[c], __shfl_xor_sync(0xffffffffu, am[c], o));
  }
  uint8_t* hp = p.h + (size_t)row * p.n + col0;
#pragma unroll
  for (int c = 0; c < NV; c++) {
    am[c] = fmaxf(am[c], 1e-10f);
    const float inv = 448.0f * rcp(am[c]);
    asm volatile("st.global.v2.u32 [%0], {%1,%2};" ::"l"(hp + 256 * c),
                 "r"(q2(y[c][0], y[c][1], inv) | (q2(y[c][2], y[c][3], inv) << 16)),
                 "r"(q2(y[c][4], y[c][5], inv) | (q2(y[c][6], y[c][7], inv) << 16)) : "memory");
  }
  if ((lane & 15) == 0) {
#pragma unroll
    for (int c = 0; c < NV; c++) {
      const uint64_t idx = (uint64_t)((col0 + 256 * c) >> 7) * p.ld + row;
      if (idx < p.hs_extent) p.hs[idx] = am[c] * (1.0f / 448.0f);
    }
  }
}

typedef void (*KFn)(P7);
struct KE7 { KFn fn; int wpb, nv, ord; };
// configuration ids used by bfp8_baseline_r7.py (same order as its CFG table)
static const KE7 TABLE7[] = {
  {k_bq7<4, 1, 1>, 4, 1, 1},   // 0
  {k_bq7<4, 2, 0>, 4, 2, 0},   // 1
  {k_bq7<4, 2, 1>, 4, 2, 1},   // 2
  {k_bq7<8, 2, 0>, 8, 2, 0},   // 3
  {k_bq7<8, 2, 1>, 8, 2, 1},   // 4
  {k_bq7<2, 2, 1>, 2, 2, 1},   // 5
  {k_bq7<4, 4, 0>, 4, 4, 0},   // 6
  {k_bq7<4, 4, 1>, 4, 4, 1},   // 7
  {k_bq7<2, 4, 1>, 2, 4, 1},   // 8
  {k_bq7<8, 1, 0>, 8, 1, 0},   // 9
};
static const int NCFG7 = sizeof(TABLE7) / sizeof(TABLE7[0]);

// Launch configuration `cfg` on `stream` (graph-capturable). Returns the CUDA error, or -1 for arguments the host
// wrapper should have rejected (nothing launched then).
int64_t launch7(int64_t cfg, int64_t gu, int64_t h, int64_t hs, int64_t M, int64_t n, int64_t ld, int64_t hs_numel,
                int64_t stream) {
  if (cfg < 0 || cfg >= NCFG7 || M < 1 || M >= (1ll << 31) || n <= 0 || n % 128 || ld < M || ld >= (1ll << 31))
    return -1;
  if ((gu & 15) || (h & 15) || (hs & 3)) return -1;
  const KE7& e = TABLE7[cfg];
  const int64_t W = 256 * (int64_t)e.nv;
  if (n % W || M * (int64_t)n >= (1ll << 40) || 2 * (int64_t)n >= (1ll << 31)) return -1;
  P7 p;
  p.gu = (const uint8_t*)gu; p.h = (uint8_t*)h; p.hs = (float*)hs;
  p.M = (uint32_t)M; p.n = (uint32_t)n; p.ld = (uint32_t)ld;
  p.tpr = (uint32_t)(n / W);
  p.hs_extent = (uint64_t)(n / 128 - 1) * ld + M;
  if ((int64_t)p.hs_extent > hs_numel) return -1;
  const int64_t ncb = (p.tpr + e.wpb - 1) / e.wpb;
  if (ncb < 1) return 0;
  dim3 grid;
  if (e.ord == 0) { if (M > 65535) return -1; grid = dim3((unsigned)ncb, (unsigned)M); }
  else { if (ncb > 65535) return -1; grid = dim3((unsigned)M, (unsigned)ncb); }
  void* args[] = {&p};
  return (int64_t)cudaLaunchKernel((const void*)e.fn, grid, dim3(e.wpb * 32), args, 0, (cudaStream_t)stream);
}

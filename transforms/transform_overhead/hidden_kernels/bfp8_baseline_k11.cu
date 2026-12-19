// bfp8_baseline k11 (FROZEN once released): a small-M latency kernel. One warp per (row, 128-group): lane l holds 4
// consecutive elements (one 8-byte load of gate, one of up), so each lane's serial MUFU work is halved against the
// VEC-8 kernels (8 + 1 MUFU instead of 16 + 1); the 32-lane amax uses k10's latency-oriented two-stage reduction
// (radix 4: xor 1, 2, 3; radix 8: xor 4, 8, ..., 28; each stage followed by a max tree). Branch-free like k9.
//   h = silu(gate) * up in FP32: (g * rcp.approx(1 + ex2.approx(-g log2 e))) * u, exactly baseline v2 / k1 / k3 / k4 / k8;
//   per token t and 128-group: am = max(amax |h|, 1e-10), q = cvt.rn.satfinite.e4m3(h * 448 * rcp.approx(am)),
//   s = am * (1 / 448) stored token-major at hs[g * ld + t].
// Grid: 2-D: ORD 0: x = column block (WPB groups), y = row; ORD 1: x = row, y = column block.
// Memory safety: the host guarantees n % 128 == 0, tpr = n / 128, 4 M n < 2^32 (all 32-bit byte offsets fit) and
// hs_extent = (n / 128 - 1) ld + M < 2^32. A warp returns at once unless ct < tpr and row < M (warp-uniform: neither
// depends on the lane), so every shuffle runs on all 32 lanes. col = 128 ct + 4 l <= 128 tpr - 4 = n - 4: gate / up
// loads at byte offsets 2 (row 2n + col) and + 2n (8 bytes each, 8-byte aligned: col % 4 == 0, gu 16-byte aligned) and
// the h8 store at row n + col (4 bytes, 4-byte aligned) stay inside row `row` < M. Lane 0 stores the scale at
// idx = ct ld + row only if idx < hs_extent (host-passed, launcher-checked against hs's storage float count).
// No shared memory, no inter-CTA waits.
#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <stdint.h>

#define DEVI __device__ __forceinline__

struct P11 {
  const uint8_t* gu; uint8_t* h; float* hs;
  uint32_t M, n, ld;
  uint32_t tpr;            // groups per row = n / 128
  uint32_t hs_extent;      // (n / 128 - 1) * ld + M  (< 2^32, host-checked)
};

DEVI float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DEVI float rcp(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DEVI float act(float g, float u) { return (g * rcp(1.0f + ex2(g * -1.4426950408889634f))) * u; }
DEVI uint32_t q2(float a, float b, float inv) {
  return __nv_cvt_float2_to_fp8x2(make_float2(a * inv, b * inv), __NV_SATFINITE, __NV_E4M3);
}

template <int WPB, int ORD>
__global__ void __launch_bounds__(WPB * 32) k_bq11(P11 p) {
  const uint32_t lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  const uint32_t row = ORD ? blockIdx.x : blockIdx.y;
  const uint32_t ct = (ORD ? blockIdx.y : blockIdx.x) * WPB + w;
  if (ct >= p.tpr || row >= p.M) return;                           // warp-uniform
  const uint32_t col = ct * 128 + 4 * lane;
  uint32_t g[2], u[2];
  const uint8_t* gp = p.gu + 2ull * (row * (2 * p.n) + col);       // 32-bit element offset (host: 4 M n < 2^32)
  asm volatile("ld.global.v2.u32 {%0,%1}, [%2];" : "=r"(g[0]), "=r"(g[1]) : "l"(gp));
  asm volatile("ld.global.v2.u32 {%0,%1}, [%2];" : "=r"(u[0]), "=r"(u[1]) : "l"(gp + 2ull * p.n));
  float y[4];
#pragma unroll
  for (int i = 0; i < 2; i++) {
    y[2 * i] = act(__uint_as_float(g[i] << 16), __uint_as_float(u[i] << 16));
    y[2 * i + 1] = act(__uint_as_float(g[i] & 0xffff0000u), __uint_as_float(u[i] & 0xffff0000u));
  }
  float am = fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3])));
  {
    const float a1 = __shfl_xor_sync(0xffffffffu, am, 1), a2 = __shfl_xor_sync(0xffffffffu, am, 2),
                a3 = __shfl_xor_sync(0xffffffffu, am, 3);
    am = fmaxf(fmaxf(am, a1), fmaxf(a2, a3));
    float b[7];
#pragma unroll
    for (int k = 0; k < 7; k++) b[k] = __shfl_xor_sync(0xffffffffu, am, 4 * (k + 1));
    am = fmaxf(fmaxf(fmaxf(am, b[0]), fmaxf(b[1], b[2])), fmaxf(fmaxf(b[3], b[4]), fmaxf(b[5], b[6])));
  }
  am = fmaxf(am, 1e-10f);
  const float inv = 448.0f * rcp(am);
  asm volatile("st.global.u32 [%0], %1;" ::"l"(p.h + (uint64_t)(row * p.n + col)),
               "r"(q2(y[0], y[1], inv) | (q2(y[2], y[3], inv) << 16)) : "memory");
  const uint32_t idx = ct * p.ld + row;
  if (lane == 0 && idx < p.hs_extent) p.hs[idx] = am * (1.0f / 448.0f);
}

typedef void (*KFn)(P11);
struct KE11 { KFn fn; int wpb, ord; };
// configuration ids used by bfp8_baseline_r11.py (same order as its CFG table)
static const KE11 TABLE11[] = {
  {k_bq11<4, 0>, 4, 0},   // 0
  {k_bq11<4, 1>, 4, 1},   // 1
  {k_bq11<8, 0>, 8, 0},   // 2
  {k_bq11<8, 1>, 8, 1},   // 3
  {k_bq11<2, 1>, 2, 1},   // 4
};
static const int NCFG11 = sizeof(TABLE11) / sizeof(TABLE11[0]);

// Launch configuration `cfg` on `stream` (graph-capturable). Returns the CUDA error, or -1 for arguments the host
// wrapper should have rejected (nothing launched then).
int64_t launch11(int64_t cfg, int64_t gu, int64_t h, int64_t hs, int64_t M, int64_t n, int64_t ld, int64_t hs_numel,
                 int64_t stream) {
  if (cfg < 0 || cfg >= NCFG11 || M < 1 || n <= 0 || n % 128 || ld < M) return -1;
  if (4 * M * n >= (1ll << 32)) return -1;                                   // all byte offsets fit in 32 bits
  const int64_t ext = (n / 128 - 1) * ld + M;
  if (ext >= (1ll << 32) || ext > hs_numel) return -1;
  if ((gu & 15) || (h & 15) || (hs & 3)) return -1;
  const KE11& e = TABLE11[cfg];
  P11 p;
  p.gu = (const uint8_t*)gu; p.h = (uint8_t*)h; p.hs = (float*)hs;
  p.M = (uint32_t)M; p.n = (uint32_t)n; p.ld = (uint32_t)ld;
  p.tpr = (uint32_t)(n / 128);
  p.hs_extent = (uint32_t)ext;
  const int64_t ncb = (p.tpr + e.wpb - 1) / e.wpb;
  dim3 grid;
  if (e.ord == 0) { if (M > 65535) return -1; grid = dim3((unsigned)ncb, (unsigned)M); }
  else { if (ncb > 65535) return -1; grid = dim3((unsigned)M, (unsigned)ncb); }
  void* args[] = {&p};
  return (int64_t)cudaLaunchKernel((const void*)e.fn, grid, dim3(e.wpb * 32), args, 0, (cudaStream_t)stream);
}

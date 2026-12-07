// bfp8_baseline k10 (FROZEN once released): k8 / k9 (RP = 1 / 2, branch-free) with a latency-oriented amax
// reduction: the 16 lanes of a 128-group combine in two radix-4 stages (three independent xor shuffles 1, 2, 3, then
// 4, 8, 12, each stage followed by a 2-level max tree) instead of four dependent xor-shuffle levels: two shuffle
// latencies on the critical path instead of four, for +2 SHFL +2 FMNMX per tile. Aimed at M <= 64, where the per-warp
// chain (load -> SiLU -> amax -> quantise -> store) sets the time.
//   h = silu(gate) * up in FP32: (g * rcp.approx(1 + ex2.approx(-g log2 e))) * u, exactly baseline v2 / k1 / k3 / k4 / k8;
//   per token t and 128-group: am = max(amax |h|, 1e-10), q = cvt.rn.satfinite.e4m3(h * 448 * rcp.approx(am)),
//   s = am * (1 / 448) stored token-major at hs[g * ld + t].
// Work unit: a warp covers RP rows x SEG = 256 / RP columns: lane l works on row rb RP + l / L (L = 32 / RP) and 8
// consecutive elements at column ct SEG + 8 (l mod L). Grid: 2-D: ORD 0: x = column block (WPB warp tiles), y = row
// block; ORD 1: x = row block, y = column block.
// Memory safety (as k9): the host guarantees n % 256 == 0, tpr = n / SEG, 4 M n < 2^32 (all 32-bit byte offsets fit)
// and hs_extent = (n / 128 - 1) ld + M < 2^32. A warp returns at once unless ct < tpr and rb RP < M (warp-uniform).
// Every lane loads row rl = min(row, M - 1) < M: byte offsets 2 (rl 2n + col) and + 2n with col = ct SEG + 8 (l mod L)
// <= n - 8 (16 bytes each, 16-byte aligned), inside row rl. h8 is stored only if row < M (row n + col, 8 bytes, 8-byte
// aligned); the scale only by group-first lanes with row < M and idx = (col / 128) ld + row < hs_extent (host-passed,
// launcher-checked against hs's storage float count). Shuffles (xor 1, 2, 3, 4, 8, 12: partners stay inside the
// lane's 16-lane group) run on all 32 lanes under warp-uniform control flow. No shared memory, no inter-CTA waits.
#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <stdint.h>

#define DEVI __device__ __forceinline__

struct P10 {
  const uint8_t* gu; uint8_t* h; float* hs;
  uint32_t M, n, ld;
  uint32_t tpr;            // column tiles per row = n / SEG
  uint32_t hs_extent;      // (n / 128 - 1) * ld + M  (< 2^32, host-checked)
};

DEVI float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DEVI float rcp(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DEVI float act(float g, float u) { return (g * rcp(1.0f + ex2(g * -1.4426950408889634f))) * u; }
DEVI uint32_t q2(float a, float b, float inv) {
  return __nv_cvt_float2_to_fp8x2(make_float2(a * inv, b * inv), __NV_SATFINITE, __NV_E4M3);
}

template <int WPB, int RP, int ORD>
__global__ void __launch_bounds__(WPB * 32) k_bq10(P10 p) {
  static_assert(RP == 1 || RP == 2, "RP 1 or 2");
  constexpr uint32_t L = 32 / RP, SEG = 8 * L;
  const uint32_t lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  const uint32_t rb = ORD ? blockIdx.x : blockIdx.y;
  const uint32_t ct = (ORD ? blockIdx.y : blockIdx.x) * WPB + w;
  if (ct >= p.tpr || rb * RP >= p.M) return;                       // warp-uniform
  const uint32_t row = rb * RP + (RP == 1 ? 0u : lane / L);
  const uint32_t rl = min(row, p.M - 1);                           // clamped row for the loads (always < M)
  const uint32_t col = ct * SEG + 8 * (lane % L);
  uint32_t g[4], u[4];
  const uint8_t* gp = p.gu + 2ull * (rl * (2 * p.n) + col);        // 32-bit element offset (host: 4 M n < 2^32)
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(g[0]), "=r"(g[1]), "=r"(g[2]), "=r"(g[3]) : "l"(gp));
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(u[0]), "=r"(u[1]), "=r"(u[2]), "=r"(u[3])
               : "l"(gp + 2ull * p.n));
  float y[8];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    y[2 * i] = act(__uint_as_float(g[i] << 16), __uint_as_float(u[i] << 16));
    y[2 * i + 1] = act(__uint_as_float(g[i] & 0xffff0000u), __uint_as_float(u[i] & 0xffff0000u));
  }
  float am = fmaxf(fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3]))),
                   fmaxf(fmaxf(fabsf(y[4]), fabsf(y[5])), fmaxf(fabsf(y[6]), fabsf(y[7]))));
  {
    const float a1 = __shfl_xor_sync(0xffffffffu, am, 1), a2 = __shfl_xor_sync(0xffffffffu, am, 2),
                a3 = __shfl_xor_sync(0xffffffffu, am, 3);
    am = fmaxf(fmaxf(am, a1), fmaxf(a2, a3));
    const float b1 = __shfl_xor_sync(0xffffffffu, am, 4), b2 = __shfl_xor_sync(0xffffffffu, am, 8),
                b3 = __shfl_xor_sync(0xffffffffu, am, 12);
    am = fmaxf(fmaxf(am, b1), fmaxf(b2, b3));
  }
  am = fmaxf(am, 1e-10f);
  const float inv = 448.0f * rcp(am);
  const bool active = RP == 1 || row < p.M;
  if (active)
    asm volatile("st.global.v2.u32 [%0], {%1,%2};" ::"l"(p.h + (uint64_t)(row * p.n + col)),
                 "r"(q2(y[0], y[1], inv) | (q2(y[2], y[3], inv) << 16)),
                 "r"(q2(y[4], y[5], inv) | (q2(y[6], y[7], inv) << 16)) : "memory");
  const uint32_t idx = (col >> 7) * p.ld + row;
  if (active && (lane & 15) == 0 && idx < p.hs_extent) p.hs[idx] = am * (1.0f / 448.0f);
}

typedef void (*KFn)(P10);
struct KE10 { KFn fn; int wpb, rp, ord; };
// configuration ids used by bfp8_baseline_r10.py (same order as its CFG table)
static const KE10 TABLE10[] = {
  {k_bq10<4, 1, 0>, 4, 1, 0},   // 0 (k8_c0 layout)
  {k_bq10<4, 1, 1>, 4, 1, 1},   // 1 (k8_c1 layout)
  {k_bq10<4, 2, 0>, 4, 2, 0},   // 2 (k9_c0 layout)
  {k_bq10<4, 2, 1>, 4, 2, 1},   // 3 (k9_c1 layout)
};
static const int NCFG10 = sizeof(TABLE10) / sizeof(TABLE10[0]);

// Launch configuration `cfg` on `stream` (graph-capturable). Returns the CUDA error, or -1 for arguments the host
// wrapper should have rejected (nothing launched then).
int64_t launch10(int64_t cfg, int64_t gu, int64_t h, int64_t hs, int64_t M, int64_t n, int64_t ld, int64_t hs_numel,
                int64_t stream) {
  if (cfg < 0 || cfg >= NCFG10 || M < 1 || n <= 0 || n % 256 || ld < M) return -1;
  if (4 * M * n >= (1ll << 32)) return -1;                                   // all byte offsets fit in 32 bits
  const int64_t ext = (n / 128 - 1) * ld + M;
  if (ext >= (1ll << 32) || ext > hs_numel) return -1;
  if ((gu & 15) || (h & 15) || (hs & 3)) return -1;
  const KE10& e = TABLE10[cfg];
  P10 p;
  p.gu = (const uint8_t*)gu; p.h = (uint8_t*)h; p.hs = (float*)hs;
  p.M = (uint32_t)M; p.n = (uint32_t)n; p.ld = (uint32_t)ld;
  p.tpr = (uint32_t)(n / (256 / e.rp));
  p.hs_extent = (uint32_t)ext;
  const int64_t ncb = (p.tpr + e.wpb - 1) / e.wpb, nrb = (M + e.rp - 1) / e.rp;
  dim3 grid;
  if (e.ord == 0) { if (nrb > 65535) return -1; grid = dim3((unsigned)ncb, (unsigned)nrb); }
  else { if (ncb > 65535) return -1; grid = dim3((unsigned)nrb, (unsigned)ncb); }
  void* args[] = {&p};
  return (int64_t)cudaLaunchKernel((const void*)e.fn, grid, dim3(e.wpb * 32), args, 0, (cudaStream_t)stream);
}

// bfp8_baseline k3 (FROZEN once released): k1's design (row-major warp tiles of 32 * VEC consecutive elements of one row,
// one tile per warp, no loop, xor-shuffle amax inside the 128 / VEC lanes of a group) with
//   - VEC = 8 (16-byte loads, two groups per warp) or VEC = 16 (two 16-byte loads each of gate and up per lane, four
//     groups per warp, 3 shuffles) at any M, and the CTA size as a template parameter (k1 used VEC 4 / 256 threads below
//     M n = 2.5M; k2's measurements showed that VEC 8 is much faster at M = 256);
//   - the scale as max(amax, 1e-10) * (1 / 448) in every lane (one FMUL; k1 divided in the storing lane only, a divergent
//     IEEE-division subroutine on the critical path), q = cvt.rn.satfinite.e4m3(h * 448 * rcp.approx(max(amax, 1e-10))).
// SiLU exactly as k1 / baseline v2: (g * rcp.approx(1 + ex2.approx(-g log2 e))) * u in FP32.
// Memory safety: the warp-uniform tile index t is checked against ntiles = M * tpr; row = t / tpr and
// col = (t mod tpr) * 32 VEC + VEC lane are then additionally predicated row < M and col + VEC <= n (host-passed bounds)
// before the gate/up loads (row * 2n + col, + n; VEC elements) and the h8 store (row * n + col, VEC bytes); the scale
// store index (col / 128) * ld + row is predicated idx < hs_extent = (n / 128 - 1) * ld + M, which the launcher checks
// against the float count of hs's storage. No shared memory, no inter-CTA waits.
#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <stdint.h>

#define DEVI __device__ __forceinline__

struct P3 {
  const uint8_t* gu; uint8_t* h; float* hs;
  uint32_t M, n, ld;
  uint32_t tpr;            // warp tiles per row = n / (32 VEC)
  uint32_t magic, shift;   // fast division by tpr (exact for dividends < 2^31)
  uint32_t ntiles;         // M * tpr
  uint64_t hs_extent;      // (n / 128 - 1) * ld + M
};

DEVI uint32_t fdiv(uint32_t x, uint32_t magic, uint32_t shift) { return (__umulhi(x, magic) + x) >> shift; }
DEVI void ld16(const uint8_t* p, uint32_t* w) {
  asm("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(w[0]), "=r"(w[1]), "=r"(w[2]), "=r"(w[3]) : "l"(p));
}
DEVI float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DEVI float rcp(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DEVI float act(float g, float u) { return (g * rcp(1.0f + ex2(g * -1.4426950408889634f))) * u; }
DEVI uint32_t q2(float a, float b, float inv) {
  return __nv_cvt_float2_to_fp8x2(make_float2(a * inv, b * inv), __NV_SATFINITE, __NV_E4M3);
}

template <int THREADS, int VEC>
__global__ void __launch_bounds__(THREADS) k_bq3(P3 p) {
  static_assert(VEC == 8 || VEC == 16, "VEC 8 or 16");
  constexpr int LPG = 128 / VEC;                                // lanes per 128-element group
  const uint32_t lane = threadIdx.x & 31;
  const uint32_t t = blockIdx.x * (THREADS / 32) + (threadIdx.x >> 5);
  if (t >= p.ntiles) return;                                    // warp-uniform
  const uint32_t row = fdiv(t, p.magic, p.shift), col = (t - row * p.tpr) * (32 * VEC) + lane * VEC;
  if (row >= p.M || col + VEC > p.n) return;                    // explicit bounds (never taken for valid tiles)
  const uint8_t* gp = p.gu + ((size_t)row * 2 * p.n + col) * 2;
  uint32_t g[VEC / 2], u[VEC / 2];
  ld16(gp, g);
  if constexpr (VEC == 16) ld16(gp + 16, g + 4);
  ld16(gp + (size_t)p.n * 2, u);
  if constexpr (VEC == 16) ld16(gp + (size_t)p.n * 2 + 16, u + 4);
  float y[VEC];
  float am = 0.f;
#pragma unroll
  for (int i = 0; i < VEC / 2; i++) {
    y[2 * i] = act(__uint_as_float(g[i] << 16), __uint_as_float(u[i] << 16));
    y[2 * i + 1] = act(__uint_as_float(g[i] & 0xffff0000u), __uint_as_float(u[i] & 0xffff0000u));
    am = fmaxf(am, fmaxf(fabsf(y[2 * i]), fabsf(y[2 * i + 1])));
  }
#pragma unroll
  for (int o = LPG / 2; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
  am = fmaxf(am, 1e-10f);
  const float inv = 448.0f * rcp(am);
  uint8_t* hp = p.h + (size_t)row * p.n + col;
  asm volatile("st.global.v2.u32 [%0], {%1,%2};" ::"l"(hp), "r"(q2(y[0], y[1], inv) | (q2(y[2], y[3], inv) << 16)),
               "r"(q2(y[4], y[5], inv) | (q2(y[6], y[7], inv) << 16)) : "memory");
  if constexpr (VEC == 16)
    asm volatile("st.global.v2.u32 [%0], {%1,%2};" ::"l"(hp + 8), "r"(q2(y[8], y[9], inv) | (q2(y[10], y[11], inv) << 16)),
                 "r"(q2(y[12], y[13], inv) | (q2(y[14], y[15], inv) << 16)) : "memory");
  if ((lane & (LPG - 1)) == 0) {
    const uint64_t idx = (uint64_t)(col >> 7) * p.ld + row;
    if (idx < p.hs_extent) p.hs[idx] = am * (1.0f / 448.0f);
  }
}

typedef void (*KFn)(P3);
struct KE3 { KFn fn; int threads; int vec; };
// configuration ids used by bfp8_baseline_r3.py
static const KE3 TABLE3[] = {
  {k_bq3<128, 8>, 128, 8},    // 0
  {k_bq3<64, 8>, 64, 8},      // 1
  {k_bq3<32, 8>, 32, 8},      // 2
  {k_bq3<256, 8>, 256, 8},    // 3
  {k_bq3<128, 16>, 128, 16},  // 4
  {k_bq3<64, 16>, 64, 16},    // 5
  {k_bq3<32, 16>, 32, 16},    // 6
};
static const int NCFG3 = sizeof(TABLE3) / sizeof(TABLE3[0]);

// Launch configuration `cfg` on `stream` (graph-capturable). Returns the CUDA error, or -1 for arguments the host
// wrapper should have rejected (nothing launched then).
int64_t launch3(int64_t cfg, int64_t gu, int64_t h, int64_t hs, int64_t M, int64_t n, int64_t ld, int64_t hs_numel,
                int64_t stream) {
  if (cfg < 0 || cfg >= NCFG3 || M < 1 || n <= 0 || n % 128 || ld < M || ld >= (1ll << 31)) return -1;
  const KE3& e = TABLE3[cfg];
  if (n % (32 * e.vec) || M * (n / (32 * e.vec)) >= (1ll << 31) || M * n >= (1ll << 40)) return -1;
  P3 p;
  p.gu = (const uint8_t*)gu; p.h = (uint8_t*)h; p.hs = (float*)hs;
  p.M = (uint32_t)M; p.n = (uint32_t)n; p.ld = (uint32_t)ld;
  p.tpr = (uint32_t)(n / (32 * e.vec));
  uint32_t sh = 0; while ((1u << sh) < p.tpr) sh++;
  p.shift = sh; p.magic = (uint32_t)(((1ull << 32) * ((1ull << sh) - p.tpr)) / p.tpr + 1);
  p.ntiles = (uint32_t)(M * p.tpr);
  p.hs_extent = (uint64_t)(n / 128 - 1) * ld + M;
  if ((int64_t)p.hs_extent > hs_numel) return -1;
  const int64_t wpb = e.threads / 32, grid = (p.ntiles + wpb - 1) / wpb;
  if (grid == 0) return 0;
  void* args[] = {&p};
  return (int64_t)cudaLaunchKernel((const void*)e.fn, dim3((unsigned)grid), dim3(e.threads), args, 0, (cudaStream_t)stream);
}

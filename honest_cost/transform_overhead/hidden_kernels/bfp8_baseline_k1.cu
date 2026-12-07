// bfp8_baseline release k1 (FROZEN once released): the block-scaled FP8 baseline kernel between the two MLP GEMMs,
// no transform. h = silu(gate) * up in FP32 (exactly baseline v2's SiLU: g * rcp.approx(1 + ex2.approx(-g log2 e))),
// then the 1 x 128 dynamic quantisation of common_bfp8.py: per token t and group of 128 channels g,
//     s[t, g] = max(amax_g |h|, 1e-10) / 448,  q = fp8_e4m3(satfinite(h * (448 / max(amax, 1e-10))))
// h8 (M x n e4m3, row-major); hs FP32 token-major: element (t, g) at hs + g * ld + t (ld = hs.stride(1) >= M).
//
// Port of the per-tensor baseline v2 (baseline_kernel.cu): one warp tile = 32 * VEC consecutive elements of one row,
// lane l owns elements [VEC l, VEC l + VEC): one VEC*2-byte load of gate and one of up (16 bytes for VEC = 8), one
// VEC-byte store. Tiles are numbered row-major so the grid sweeps memory front to back; one tile per warp, no loop.
// A 128-element group is 128 / VEC lanes (16 for VEC = 8, the whole warp for VEC = 4): its amax is reduced with
// xor shuffles inside those lanes, and the group's first lane stores the scale (4 bytes, token-major).
#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <stdint.h>

#define DEVI __device__ __forceinline__

struct P {
  const uint8_t* gu; uint8_t* h; float* hs;
  uint32_t n;              // row length in elements (multiple of 32 VEC)
  uint32_t ld;             // hs column stride (floats), >= M
  uint32_t tpr;            // warp tiles per row = n / (32 VEC)
  uint32_t magic, shift;   // fast division by tpr (exact for dividends < 2^31)
  uint32_t ntiles;         // M * tpr
};

DEVI uint32_t fdiv(uint32_t x, uint32_t magic, uint32_t shift) { return (__umulhi(x, magic) + x) >> shift; }

template <int VEC> DEVI void ldv(const uint8_t* p, uint32_t* w) {
  if constexpr (VEC == 8)
    asm("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(w[0]), "=r"(w[1]), "=r"(w[2]), "=r"(w[3]) : "l"(p));
  else {
    static_assert(VEC == 4, "VEC 4 or 8");
    asm("ld.global.v2.u32 {%0,%1}, [%2];" : "=r"(w[0]), "=r"(w[1]) : "l"(p));
  }
}

DEVI float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DEVI float rcp(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
// silu(g) * u = (g * rcp(1 + e)) * u, e = 2^(-g log2 e), FP32 (baseline v2's formula without the folded static scale;
// g * rcp(..) before * u, so a large negative g gives -0, not NaN)
DEVI float act(float g, float u) { return (g * rcp(1.0f + ex2(g * -1.4426950408889634f))) * u; }
DEVI uint32_t q2(float a, float b, float inv) {
  return __nv_cvt_float2_to_fp8x2(make_float2(a * inv, b * inv), __NV_SATFINITE, __NV_E4M3);
}

template <int THREADS, int VEC>
__global__ void __launch_bounds__(THREADS) k_bq(P p) {
  constexpr int LPG = 128 / VEC;                                // lanes per 128-element group
  const int lane = threadIdx.x & 31;
  const uint32_t t = blockIdx.x * (THREADS / 32) + (threadIdx.x >> 5);
  if (t >= p.ntiles) return;                                    // warp-uniform
  const uint32_t row = fdiv(t, p.magic, p.shift), col = (t - row * p.tpr) * (32 * VEC) + lane * VEC;
  const uint8_t* gp = p.gu + ((size_t)row * 2 * p.n + col) * 2;
  uint32_t g[VEC / 2], u[VEC / 2];
  ldv<VEC>(gp, g);
  ldv<VEC>(gp + (size_t)p.n * 2, u);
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
  if constexpr (VEC == 8)
    asm volatile("st.global.v2.u32 [%0], {%1,%2};" ::"l"(hp), "r"(q2(y[0], y[1], inv) | (q2(y[2], y[3], inv) << 16)),
                 "r"(q2(y[4], y[5], inv) | (q2(y[6], y[7], inv) << 16)) : "memory");
  else
    asm volatile("st.global.u32 [%0], %1;" ::"l"(hp), "r"(q2(y[0], y[1], inv) | (q2(y[2], y[3], inv) << 16)) : "memory");
  if ((lane & (LPG - 1)) == 0) p.hs[(size_t)(col >> 7) * p.ld + row] = am / 448.0f;
}

typedef void (*KFn)(P);
struct KE { KFn fn; int threads; int vec; };
// configuration ids used by bfp8_baseline_r1.py
static const KE TABLE[] = {
  {k_bq<256, 4>, 256, 4},   // 0: decode (M * n < 2.5M): 4 elements per lane, one group per warp
  {k_bq<128, 8>, 128, 8},   // 1: prefill: 8 elements per lane (16-byte loads), two groups per warp
};

// Launch configuration `cfg` on `stream` (graph-capturable: no allocation, no synchronisation). Returns the CUDA error,
// or -1 for a configuration / shape the host wrapper should have rejected (nothing is launched then).
int64_t launch(int64_t cfg, int64_t gu, int64_t h, int64_t hs, int64_t M, int64_t n, int64_t ld, int64_t stream) {
  if (cfg < 0 || cfg > 1 || M < 1 || n <= 0 || ld < M || ld >= (1ll << 31)) return -1;
  const KE& e = TABLE[cfg];
  if (n % (32 * e.vec) || M * (n / (32 * e.vec)) >= (1ll << 31) || ld * (n / 128) >= (1ll << 40)) return -1;
  P p;
  p.gu = (const uint8_t*)gu; p.h = (uint8_t*)h; p.hs = (float*)hs; p.n = (uint32_t)n; p.ld = (uint32_t)ld;
  p.tpr = (uint32_t)(n / (32 * e.vec));
  uint32_t sh = 0; while ((1u << sh) < p.tpr) sh++;
  p.shift = sh; p.magic = (uint32_t)(((1ull << 32) * ((1ull << sh) - p.tpr)) / p.tpr + 1);
  p.ntiles = (uint32_t)(M * p.tpr);
  const int64_t wpb = e.threads / 32, grid = (p.ntiles + wpb - 1) / wpb;
  if (grid == 0) return 0;
  void* args[] = {&p};
  return (int64_t)cudaLaunchKernel((const void*)e.fn, dim3((unsigned)grid), dim3(e.threads), args, 0, (cudaStream_t)stream);
}

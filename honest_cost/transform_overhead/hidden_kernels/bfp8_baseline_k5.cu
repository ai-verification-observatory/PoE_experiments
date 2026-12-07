// bfp8_baseline k5 (FROZEN once released): k3's computation (row-major warp tiles of 256 consecutive elements of one
// row, VEC = 8: one 16-byte load of gate and of up per lane, xor-shuffle amax inside the 16 lanes of a group) in a
// persistent grid-stride loop with register prefetch: a warp handles tiles gw, gw + GW, gw + 2 GW, ... (gw = global
// warp index, GW = warps in the grid, so every step of the grid sweeps memory front to back) and issues the loads of the
// tile PD steps ahead before it computes the current one, so that its MUFU work overlaps the next tiles' memory traffic.
//   h = silu(gate) * up in FP32: (g * rcp.approx(1 + ex2.approx(-g log2 e))) * u, exactly baseline v2 / k1 / k3;
//   am = max(amax |h|, 1e-10), q = cvt.rn.satfinite.e4m3(h * 448 * rcp.approx(am)), s = am * (1 / 448) at hs[g ld + t].
// Memory safety: a tile index t is used only if t < ntiles = M * tpr (warp-uniform); row = t / tpr (exact magic
// division for t < 2^31) and col = (t mod tpr) * 256 + 8 lane are additionally predicated row < M and col + 8 <= n
// (host-passed) before the gate / up loads (row * 2n + col and + n, 16 bytes each, 16-byte aligned) and the h8 store
// (row * n + col, 8 bytes); the scale store index (col / 128) * ld + row is predicated idx < hs_extent =
// (n / 128 - 1) * ld + M, launcher-checked against hs's storage float count. Register buffers are indexed with
// compile-time constants only (the step loop is unrolled PD + 1 times). Shuffles run on all 32 lanes (warp-uniform control
// flow: the tile checks are per warp). No shared memory, no inter-CTA waits.
#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <stdint.h>

#define DEVI __device__ __forceinline__

struct P5 {
  const uint8_t* gu; uint8_t* h; float* hs;
  uint32_t M, n, ld;
  uint32_t tpr;            // warp tiles per row = n / 256
  uint32_t magic, shift;   // fast division by tpr (exact for dividends < 2^31)
  uint32_t ntiles;         // M * tpr
  uint64_t hs_extent;      // (n / 128 - 1) * ld + M
};

DEVI uint32_t fdiv(uint32_t x, uint32_t magic, uint32_t shift) { return (__umulhi(x, magic) + x) >> shift; }
DEVI float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DEVI float rcp(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DEVI float act(float g, float u) { return (g * rcp(1.0f + ex2(g * -1.4426950408889634f))) * u; }
DEVI uint32_t q2(float a, float b, float inv) {
  return __nv_cvt_float2_to_fp8x2(make_float2(a * inv, b * inv), __NV_SATFINITE, __NV_E4M3);
}

struct Tile { uint32_t g[4], u[4]; uint32_t row, col; bool ok; };

DEVI void issue(const P5& p, uint32_t t, uint32_t lane, Tile& T) {
  T.ok = false;
  if (t < p.ntiles) {                                            // warp-uniform
    T.row = fdiv(t, p.magic, p.shift);
    T.col = (t - T.row * p.tpr) * 256 + lane * 8;
    if (T.row < p.M && T.col + 8 <= p.n) {
      T.ok = true;
      const uint8_t* gp = p.gu + ((size_t)T.row * 2 * p.n + T.col) * 2;
      asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(T.g[0]), "=r"(T.g[1]), "=r"(T.g[2]), "=r"(T.g[3]) : "l"(gp));
      asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(T.u[0]), "=r"(T.u[1]), "=r"(T.u[2]), "=r"(T.u[3])
                   : "l"(gp + (size_t)p.n * 2));
    }
  }
}

DEVI void finish(const P5& p, uint32_t lane, const Tile& T) {
  // called by all 32 lanes of the warp for a tile t < ntiles (warp-uniform); the shuffles below run on all lanes
  float y[8];
  float am = 0.f;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    y[2 * i] = act(__uint_as_float(T.g[i] << 16), __uint_as_float(T.u[i] << 16));
    y[2 * i + 1] = act(__uint_as_float(T.g[i] & 0xffff0000u), __uint_as_float(T.u[i] & 0xffff0000u));
    am = fmaxf(am, fmaxf(fabsf(y[2 * i]), fabsf(y[2 * i + 1])));
  }
#pragma unroll
  for (int o = 8; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
  am = fmaxf(am, 1e-10f);
  const float inv = 448.0f * rcp(am);
  if (T.ok) {
    uint8_t* hp = p.h + (size_t)T.row * p.n + T.col;
    asm volatile("st.global.v2.u32 [%0], {%1,%2};" ::"l"(hp), "r"(q2(y[0], y[1], inv) | (q2(y[2], y[3], inv) << 16)),
                 "r"(q2(y[4], y[5], inv) | (q2(y[6], y[7], inv) << 16)) : "memory");
    if ((lane & 15) == 0) {
      const uint64_t idx = (uint64_t)(T.col >> 7) * p.ld + T.row;
      if (idx < p.hs_extent) p.hs[idx] = am * (1.0f / 448.0f);
    }
  }
}

template <int WPB, int PD>
__global__ void __launch_bounds__(WPB * 32) k_bq5(P5 p) {
  const uint32_t lane = threadIdx.x & 31;
  const uint32_t gw = blockIdx.x * WPB + (threadIdx.x >> 5), GW = gridDim.x * WPB;
  Tile T[PD + 1];
#pragma unroll
  for (int k = 0; k < PD; k++) issue(p, gw + k * GW, lane, T[k]);
  for (uint32_t base = gw; base < p.ntiles; base += (PD + 1) * GW) {
#pragma unroll
    for (int s = 0; s <= PD; s++) {
      const uint32_t t = base + s * GW;
      if (t >= p.ntiles) return;                                 // warp-uniform
      issue(p, t + PD * GW, lane, T[(s + PD) % (PD + 1)]);       // prefetch PD steps ahead
      finish(p, lane, T[s]);
    }
  }
}

typedef void (*KFn)(P5);
struct KE5 { KFn fn; int wpb; };
static const KE5 TABLE5[] = {
  {k_bq5<4, 1>, 4},   // 0
  {k_bq5<4, 2>, 4},   // 1
  {k_bq5<8, 1>, 8},   // 2
  {k_bq5<4, 3>, 4},   // 3
};
static const int NCFG5 = sizeof(TABLE5) / sizeof(TABLE5[0]);

// Launch kernel `kid` with at most `max_ctas` CTAs (fewer when the problem has fewer warp tiles). Returns the CUDA error,
// or -1 for arguments the host wrapper should have rejected (nothing launched then).
int64_t launch5(int64_t kid, int64_t max_ctas, int64_t gu, int64_t h, int64_t hs, int64_t M, int64_t n, int64_t ld,
                int64_t hs_numel, int64_t stream) {
  if (kid < 0 || kid >= NCFG5 || max_ctas < 1 || max_ctas > 65536 || M < 1 || n <= 0 || n % 256 || ld < M ||
      ld >= (1ll << 31)) return -1;
  if ((gu & 15) || (h & 15) || (hs & 3)) return -1;
  const KE5& e = TABLE5[kid];
  const int64_t tpr = n / 256, ntiles = M * tpr;
  if (ntiles + 4 * max_ctas * e.wpb >= (1ll << 31) || M * n >= (1ll << 40)) return -1;   // t + PD GW stays < 2^31
  P5 p;
  p.gu = (const uint8_t*)gu; p.h = (uint8_t*)h; p.hs = (float*)hs;
  p.M = (uint32_t)M; p.n = (uint32_t)n; p.ld = (uint32_t)ld;
  p.tpr = (uint32_t)tpr;
  uint32_t sh = 0; while ((1u << sh) < p.tpr) sh++;
  p.shift = sh; p.magic = (uint32_t)(((1ull << 32) * ((1ull << sh) - p.tpr)) / p.tpr + 1);
  p.ntiles = (uint32_t)ntiles;
  p.hs_extent = (uint64_t)(n / 128 - 1) * ld + M;
  if ((int64_t)p.hs_extent > hs_numel) return -1;
  int64_t grid = (ntiles + e.wpb - 1) / e.wpb;
  if (grid > max_ctas) grid = max_ctas;
  void* args[] = {&p};
  return (int64_t)cudaLaunchKernel((const void*)e.fn, dim3((unsigned)grid), dim3(e.wpb * 32), args, 0, (cudaStream_t)stream);
}

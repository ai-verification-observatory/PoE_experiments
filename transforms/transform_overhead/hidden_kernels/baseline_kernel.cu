// The baseline kernel between the two GEMMs (hidden_kernels/baseline.py): h8 = fp8_e4m3(clamp(silu(gate) * up / s, +-448))
// with gu = [gate | up] (M x 2n BF16, row-major), h8 (M x n, e4m3), s a 1-element float32 static scale. No transform.
// The kernel streams 4 bytes in and 1 byte out per element; it is HBM-bound in prefill and L2/latency-bound in decode.
//
// Work unit: a warp tile = 32 * VEC consecutive elements of one row; lane l owns elements [VEC l, VEC l + VEC): one
// VEC*2-byte load of gate and one of up (16 bytes for VEC = 8: every warp load instruction is one contiguous 512-byte
// access) and one VEC-byte store. Tiles are numbered row-major (t = row * n / (32 VEC) + column tile), so consecutive
// warps and blocks touch consecutive memory and the grid sweeps HBM front to back; a 2D (row, column-block) grid with
// rows fastest (as in the v0 kernel) strides through memory at the row pitch and loses ~4% of HBM bandwidth.
// One tile per warp, no grid-stride loop: in decode, a loop serialises each warp's load -> MUFU math -> store and the
// MUFU work (2 ops per element) then stops overlapping with memory traffic.
#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <stdint.h>

#define DEVI __device__ __forceinline__

struct P {
  const uint8_t* gu; uint8_t* h; const float* s;
  uint32_t n;              // row length in elements (multiple of 32 VEC)
  uint32_t tpr;            // warp tiles per row = n / (32 VEC)
  uint32_t magic, shift;   // fast division by tpr (exact for dividends < 2^31)
  uint32_t ntiles;         // M * tpr
};

DEVI uint32_t fdiv(uint32_t x, uint32_t magic, uint32_t shift) { return (__umulhi(x, magic) + x) >> shift; }

// LM 0: ld.global (default caching). LM 1: ld.global.L1::no_allocate (only faster when the output stays L2-resident
// across back-to-back calls on the same buffers; kept as a variant for that comparison)
template <int VEC, int LM> DEVI void ldv(const uint8_t* p, uint32_t* w) {
  if constexpr (VEC == 8) {
    if constexpr (LM == 1) asm("ld.global.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(w[0]), "=r"(w[1]), "=r"(w[2]), "=r"(w[3]) : "l"(p));
    else asm("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(w[0]), "=r"(w[1]), "=r"(w[2]), "=r"(w[3]) : "l"(p));
  } else {
    static_assert(VEC == 4, "VEC 4 or 8");
    if constexpr (LM == 1) asm("ld.global.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(w[0]), "=r"(w[1]) : "l"(p));
    else asm("ld.global.v2.u32 {%0,%1}, [%2];" : "=r"(w[0]), "=r"(w[1]) : "l"(p));
  }
}

DEVI float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DEVI float rcp(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
// silu(g) * u / s = g * u / (s (1 + e)), e = 2^(-g log2 e): evaluated as (g * rcp(fma(s, e, s))) * u in FP32 (ex2.approx,
// rcp.approx: ~2 ulp each). Folding s into the sigmoid's denominator saves the separate 1/s multiply (8.5 instead of 9.5
// instructions per element; decode is partly issue-bound): 2-6% faster in decode. g * rcp(...) is formed before * u, so
// a large negative g gives -0 (not NaN) like the reference's silu(g) * u. Against the exact FP32 reference, the result
// differs only at extreme magnitudes (baseline_test.py): rcp.approx.ftz flushes a subnormal 1 / (s (1 + e)) to zero
// (g below about -87 + ln s), which shows only if |u / s| > ~1e33; and g / s overflowing FP32 with u = 0 gives NaN, not 0.
DEVI float act(float g, float u, float s) { return (g * rcp(fmaf(s, ex2(g * -1.4426950408889634f), s))) * u; }
// one bf16x2 word of gate and one of up -> two e4m3 bytes (cvt.rn.satfinite: round to nearest even, clamp to +-448)
DEVI uint32_t f2(uint32_t g, uint32_t u, float s) {
  const float a = act(__uint_as_float(g << 16), __uint_as_float(u << 16), s);
  const float b = act(__uint_as_float(g & 0xffff0000u), __uint_as_float(u & 0xffff0000u), s);
  return __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}

template <int THREADS, int VEC, int LM>
__global__ void __launch_bounds__(THREADS) k_act(P p) {
  const int lane = threadIdx.x & 31;
  const uint32_t t = blockIdx.x * (THREADS / 32) + (threadIdx.x >> 5);
  if (t >= p.ntiles) return;                                    // warp-uniform
  const uint32_t row = fdiv(t, p.magic, p.shift), col = (t - row * p.tpr) * (32 * VEC) + lane * VEC;
  const uint8_t* gp = p.gu + ((size_t)row * 2 * p.n + col) * 2;
  uint32_t g[VEC / 2], u[VEC / 2];
  ldv<VEC, LM>(gp, g);
  ldv<VEC, LM>(gp + (size_t)p.n * 2, u);
  // The scale is read after the data loads are issued; it is first needed after the ex2 of the data. (A reciprocal of s
  // computed up front, or hoisted out of a loop, stalls the warp on the scale load before its data loads are issued:
  // one extra L2 round trip, ~0.1-0.2 us, on every decode call.)
  const float s = *p.s;
  uint8_t* hp = p.h + (size_t)row * p.n + col;
  if constexpr (VEC == 8)
    asm volatile("st.global.v2.u32 [%0], {%1,%2};" ::"l"(hp), "r"(f2(g[0], u[0], s) | (f2(g[1], u[1], s) << 16)),
                 "r"(f2(g[2], u[2], s) | (f2(g[3], u[3], s) << 16)) : "memory");
  else
    asm volatile("st.global.u32 [%0], %1;" ::"l"(hp), "r"(f2(g[0], u[0], s) | (f2(g[1], u[1], s) << 16)) : "memory");
}

typedef void (*KFn)(P);
struct KE { KFn fn; int threads; int vec; };
// configuration ids used by baseline.py
static const KE TABLE[] = {
  {k_act<256, 4, 0>, 256, 4}, {k_act<128, 8, 0>, 128, 8},   // 0, 1: default loads
  {k_act<256, 4, 1>, 256, 4}, {k_act<128, 8, 1>, 128, 8},   // 2, 3: L1::no_allocate
};

// Launch configuration `cfg` on `stream` (graph-capturable: no allocation, no synchronisation). Returns the CUDA error.
int64_t launch(int64_t cfg, int64_t gu, int64_t h, int64_t s, int64_t M, int64_t n, int64_t stream) {
  const KE& e = TABLE[cfg];
  P p;
  p.gu = (const uint8_t*)gu; p.h = (uint8_t*)h; p.s = (const float*)s; p.n = (uint32_t)n;
  p.tpr = (uint32_t)(n / (32 * e.vec));
  uint32_t sh = 0; while ((1u << sh) < p.tpr) sh++;
  p.shift = sh; p.magic = (uint32_t)(((1ull << 32) * ((1ull << sh) - p.tpr)) / p.tpr + 1);
  p.ntiles = (uint32_t)(M * p.tpr);
  const int64_t wpb = e.threads / 32, grid = (p.ntiles + wpb - 1) / wpb;
  if (grid == 0) return 0;
  void* args[] = {&p};
  return (int64_t)cudaLaunchKernel((const void*)e.fn, dim3((unsigned)grid), dim3(e.threads), args, 0, (cudaStream_t)stream);
}

// bfp8_baseline k2 (decode-oriented variants; FROZEN once released): same computation as k1 (bfp8_baseline_k1.cu):
// h = silu(gate) * up in FP32 (g * rcp.approx(1 + ex2.approx(-g log2 e)) * u, baseline v2's SiLU), then per token t and
// group g of 128 channels s = max(amax, 1e-10) / 448, q = cvt.rn.satfinite.e4m3(h * 448 * rcp.approx(max(amax, 1e-10))),
// h8 [M, n] e4m3, hs token-major (t, g) at g * ld + t.
//
// One warp = one 128-element group of one row (VEC = 4 elements per lane, 8-byte loads of gate and of up, one 4-byte
// store); the group's amax is one redux.sync.max.u32 over the warp (|h| >= 0, so its FP32 bit pattern orders like an
// unsigned integer) instead of k1's five xor shuffles. A CTA covers RT rows x CT groups (RT * CT = WPB warps; warp w =
// (w / CT, w % CT)), CTAs ordered (row block, column block) with column blocks fastest.
//   STAGE = false: each warp's lane 0 stores its scale (k1's pattern: up to 8 CTAs on different SMs write 4-byte pieces
//                  of the same 32-byte sector of hs);
//   STAGE = true:  scales go to shared memory, and after one __syncthreads warp 0 stores the CTA's RT x CT scales with
//                  RT consecutive tokens per group (one 4 RT-byte run per group).
// Memory safety: every global index is predicated by bounds passed from the host: a warp works only if row < M and
// ct < tpr (= n / 128), so gate/up loads (row * 2n + 128 ct + 4 lane .. + 3, and + n) stay inside gu [M, 2n] and the h8
// store (row * n + 128 ct + 4 lane .. + 3) inside h8 [M, n]; the scale store index ct * ld + row is predicated by row < M,
// ct < tpr and idx < hs_extent = (tpr - 1) * ld + M (host-checked to fit the hs storage). Shared memory: ssc[w] with
// w < WPB; warp 0's read index r * CT + c < RT * CT = WPB. No inter-CTA waits.
#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <stdint.h>

#define DEVI __device__ __forceinline__

struct P2 {
  const uint8_t* gu; uint8_t* h; float* hs;
  uint32_t M, n, ld;
  uint32_t tpr;            // groups (column tiles) per row = n / 128
  uint32_t RT, CT, lct;    // rows and groups per CTA (RT * CT = WPB, both powers of two), lct = log2(CT)
  uint32_t ncb;            // column blocks per row = tpr / CT
  uint32_t magic, shift;   // fast division by ncb (exact for dividends < 2^31)
  uint64_t hs_extent;      // (tpr - 1) * ld + M
};

DEVI uint32_t fdiv(uint32_t x, uint32_t magic, uint32_t shift) { return (__umulhi(x, magic) + x) >> shift; }
DEVI float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DEVI float rcp(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DEVI float act(float g, float u) { return (g * rcp(1.0f + ex2(g * -1.4426950408889634f))) * u; }
DEVI uint32_t q2(float a, float b, float inv) {
  return __nv_cvt_float2_to_fp8x2(make_float2(a * inv, b * inv), __NV_SATFINITE, __NV_E4M3);
}

template <int WPB, bool STAGE>
__global__ void __launch_bounds__(WPB * 32) k_bq2(P2 p) {
  __shared__ float ssc[WPB];
  const uint32_t lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  const uint32_t rb = fdiv(blockIdx.x, p.magic, p.shift), cb = blockIdx.x - rb * p.ncb;
  const uint32_t wr = w >> p.lct, wc = w & (p.CT - 1);
  const uint32_t row = rb * p.RT + wr, ct = cb * p.CT + wc;
  if (row < p.M && ct < p.tpr) {                                  // warp-uniform
    const uint32_t col = ct * 128 + lane * 4;
    const uint8_t* gp = p.gu + ((size_t)row * 2 * p.n + col) * 2;
    uint32_t g[2], u[2];
    asm("ld.global.v2.u32 {%0,%1}, [%2];" : "=r"(g[0]), "=r"(g[1]) : "l"(gp));
    asm("ld.global.v2.u32 {%0,%1}, [%2];" : "=r"(u[0]), "=r"(u[1]) : "l"(gp + (size_t)p.n * 2));
    float y[4];
    y[0] = act(__uint_as_float(g[0] << 16), __uint_as_float(u[0] << 16));
    y[1] = act(__uint_as_float(g[0] & 0xffff0000u), __uint_as_float(u[0] & 0xffff0000u));
    y[2] = act(__uint_as_float(g[1] << 16), __uint_as_float(u[1] << 16));
    y[3] = act(__uint_as_float(g[1] & 0xffff0000u), __uint_as_float(u[1] & 0xffff0000u));
    const float al = fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3])));
    const float am = fmaxf(__uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(al))), 1e-10f);
    const float inv = 448.0f * rcp(am);
    uint8_t* hp = p.h + (size_t)row * p.n + col;
    asm volatile("st.global.u32 [%0], %1;" ::"l"(hp), "r"(q2(y[0], y[1], inv) | (q2(y[2], y[3], inv) << 16)) : "memory");
    if (lane == 0) {
      const float s = am / 448.0f;
      if constexpr (STAGE) ssc[w] = s;
      else {
        const uint64_t idx = (uint64_t)ct * p.ld + row;
        if (idx < p.hs_extent) p.hs[idx] = s;
      }
    }
  }
  if constexpr (STAGE) {
    __syncthreads();
    if (w == 0 && lane < WPB) {
      const uint32_t c = lane / p.RT, r = lane - c * p.RT;       // consecutive lanes: consecutive rows of one group
      const uint32_t row2 = rb * p.RT + r, ct2 = cb * p.CT + c;
      const uint64_t idx = (uint64_t)ct2 * p.ld + row2;
      if (row2 < p.M && ct2 < p.tpr && idx < p.hs_extent) p.hs[idx] = ssc[r * p.CT + c];
    }
  }
}

typedef void (*KFn)(P2);
struct KE2 { KFn fn; int wpb; };
// configuration ids used by bfp8_baseline_r2.py
static const KE2 TABLE2[] = {
  {k_bq2<8, false>, 8},   // 0: 8 warps, direct scale stores
  {k_bq2<8, true>, 8},    // 1: 8 warps, staged scale stores
  {k_bq2<4, true>, 4},    // 2: 4 warps, staged scale stores
};

// Launch configuration `cfg` with RT rows per CTA (power of two dividing the CTA's warps). Returns the CUDA error, or -1
// for arguments the host wrapper should have rejected (nothing launched then).
int64_t launch2(int64_t cfg, int64_t rt, int64_t gu, int64_t h, int64_t hs, int64_t M, int64_t n, int64_t ld,
                int64_t hs_numel, int64_t stream) {
  if (cfg < 0 || cfg > 2 || M < 1 || n <= 0 || n % 128 || ld < M || ld >= (1ll << 31)) return -1;
  const KE2& e = TABLE2[cfg];
  if (rt < 1 || rt > e.wpb || (rt & (rt - 1))) return -1;
  P2 p;
  p.gu = (const uint8_t*)gu; p.h = (uint8_t*)h; p.hs = (float*)hs;
  p.M = (uint32_t)M; p.n = (uint32_t)n; p.ld = (uint32_t)ld; p.tpr = (uint32_t)(n / 128);
  p.RT = (uint32_t)rt; p.CT = (uint32_t)(e.wpb / rt);
  p.lct = 0; while ((1u << p.lct) < p.CT) p.lct++;
  if (p.tpr % p.CT) return -1;
  p.ncb = p.tpr / p.CT;
  const int64_t nrb = (M + rt - 1) / rt, grid = nrb * p.ncb;
  if (grid >= (1ll << 31) || M * (int64_t)n >= (1ll << 40)) return -1;
  p.hs_extent = (uint64_t)(p.tpr - 1) * ld + M;
  if ((int64_t)p.hs_extent > hs_numel) return -1;
  uint32_t sh = 0; while ((1u << sh) < p.ncb) sh++;
  p.shift = sh; p.magic = (uint32_t)(((1ull << 32) * ((1ull << sh) - p.ncb)) / p.ncb + 1);
  void* args[] = {&p};
  return (int64_t)cudaLaunchKernel((const void*)e.fn, dim3((unsigned)grid), dim3(e.wpb * 32), args, 0, (cudaStream_t)stream);
}

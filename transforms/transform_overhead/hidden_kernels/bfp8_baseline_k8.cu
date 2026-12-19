// bfp8_baseline k8 (FROZEN once released): k4's computation and layouts (VEC 8, RP rows per warp, grid order ORD) with
// the per-tile instruction overhead trimmed (32-bit offsets with host-checked ranges and one IMAD.WIDE per pointer, a
// 32-bit scale-index bound, no 64-bit tile-end test). At M = 256 the k4 kernels are close to issue-bound (145
// instructions per lane per 8 elements, MUFU pipe 136 cycles per warp), so fewer overhead instructions per tile is the
// one lever that keeps the number of warps in flight (k7 showed that more elements per warp loses).
//   h = silu(gate) * up in FP32: (g * rcp.approx(1 + ex2.approx(-g log2 e))) * u, exactly baseline v2 / k1 / k3 / k4;
//   per token t and 128-group: am = max(amax |h|, 1e-10), q = cvt.rn.satfinite.e4m3(h * 448 * rcp.approx(am)),
//   s = am * (1 / 448) stored token-major at hs[g * ld + t].
// Work unit: a warp covers RP rows x SEG = 256 / RP columns: lane l works on row rb RP + l / L (L = 32 / RP lanes per
// row) and 8 consecutive elements at column ct SEG + 8 (l mod L); the 16 lanes of a 128-group reduce its amax with 4 xor
// shuffles. RP = 1: the group's first lane stores its scale. RP = 2: lane 0 gathers row rb 2 + 1's scale of the same
// group (shuffle down 16) and stores both tokens' scales as one 8-byte store when allowed (vst), else two scalar stores.
// Grid: 2-D: ORD 0: x = column block (WPB warp tiles), y = row block; ORD 1: x = row block, y = column block.
// Memory safety: the host guarantees n % 256 == 0, tpr = n / SEG, 4 M n < 2^32 (all 32-bit byte offsets below fit) and
// hs_extent = (n / 128 - 1) ld + M < 2^32. A warp returns at once unless ct < tpr and rb RP < M (warp-uniform: neither
// depends on the lane). A lane is active iff its row < M (only the second half of the last row block can be inactive,
// RP = 2, odd M); only active lanes load gate / up at byte offset 2 (row 2n + col) (+ 2n): col = ct SEG + 8 (l mod L)
// <= tpr SEG - 8 = n - 8, so both 16-byte loads (16-byte aligned: col % 8 == 0, gu 16-byte aligned) lie in row `row`;
// inactive lanes compute on zeros. Only active lanes store h8 at row n + col (8 bytes, 8-byte aligned). Scale index
// idx = (col / 128) ld + row (< 2^32: col / 128 <= n / 128 - 1, row < M) is stored only if idx < hs_extent (host-passed,
// launcher-checked against hs's storage float count); the RP = 2 vector store needs vst (ld even and hs 8-byte aligned,
// host-computed; row even then makes idx even, so the address is 8-byte aligned), row + 1 < M and idx + 1 < hs_extent.
// Shuffles run on all 32 lanes (full mask) under warp-uniform control flow. No shared memory, no inter-CTA waits.
#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <stdint.h>

#define DEVI __device__ __forceinline__

struct P8 {
  const uint8_t* gu; uint8_t* h; float* hs;
  uint32_t M, n, ld;
  uint32_t tpr;            // column tiles per row = n / SEG
  uint32_t hs_extent;      // (n / 128 - 1) * ld + M  (< 2^32, host-checked)
  uint32_t vst;            // RP = 2: 8-byte scale stores allowed (ld even, hs 8-byte aligned)
};

DEVI float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DEVI float rcp(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DEVI float act(float g, float u) { return (g * rcp(1.0f + ex2(g * -1.4426950408889634f))) * u; }
DEVI uint32_t q2(float a, float b, float inv) {
  return __nv_cvt_float2_to_fp8x2(make_float2(a * inv, b * inv), __NV_SATFINITE, __NV_E4M3);
}

template <int WPB, int RP, int ORD>
__global__ void __launch_bounds__(WPB * 32) k_bq8(P8 p) {
  static_assert(RP == 1 || RP == 2, "RP 1 or 2");
  constexpr uint32_t L = 32 / RP, SEG = 8 * L;
  const uint32_t lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  const uint32_t rb = ORD ? blockIdx.x : blockIdx.y;
  const uint32_t ct = (ORD ? blockIdx.y : blockIdx.x) * WPB + w;
  if (ct >= p.tpr || rb * RP >= p.M) return;                       // warp-uniform
  const uint32_t row = rb * RP + (RP == 1 ? 0u : lane / L);
  const uint32_t col = ct * SEG + 8 * (lane % L);
  const bool active = RP == 1 || row < p.M;
  uint32_t g[4] = {0u, 0u, 0u, 0u}, u[4] = {0u, 0u, 0u, 0u};
  if (active) {
    const uint8_t* gp = p.gu + 2ull * (row * (2 * p.n) + col);       // 32-bit element offset (host: 4 M n < 2^32)
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(g[0]), "=r"(g[1]), "=r"(g[2]), "=r"(g[3]) : "l"(gp));
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(u[0]), "=r"(u[1]), "=r"(u[2]), "=r"(u[3])
                 : "l"(gp + 2ull * p.n));
  }
  float y[8];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    y[2 * i] = act(__uint_as_float(g[i] << 16), __uint_as_float(u[i] << 16));
    y[2 * i + 1] = act(__uint_as_float(g[i] & 0xffff0000u), __uint_as_float(u[i] & 0xffff0000u));
  }
  float am = fmaxf(fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3]))),
                   fmaxf(fmaxf(fabsf(y[4]), fabsf(y[5])), fmaxf(fabsf(y[6]), fabsf(y[7]))));
#pragma unroll
  for (int o = 8; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
  am = fmaxf(am, 1e-10f);
  const float inv = 448.0f * rcp(am);
  if (active)
    asm volatile("st.global.v2.u32 [%0], {%1,%2};" ::"l"(p.h + (uint64_t)(row * p.n + col)),
                 "r"(q2(y[0], y[1], inv) | (q2(y[2], y[3], inv) << 16)),
                 "r"(q2(y[4], y[5], inv) | (q2(y[6], y[7], inv) << 16)) : "memory");
  const float s = am * (1.0f / 448.0f);
  const uint32_t idx = (col >> 7) * p.ld + row;
  if constexpr (RP == 1) {
    if ((lane & 15) == 0 && idx < p.hs_extent) p.hs[idx] = s;
  } else {
    const float s1 = __shfl_down_sync(0xffffffffu, s, 16);           // row + 1's scale of the same group (lane 16)
    if (lane == 0) {                                                 // row = rb 2 < M (warp check above)
      if (p.vst && row + 1 < p.M && idx + 1 < p.hs_extent) {
        asm volatile("st.global.v2.f32 [%0], {%1,%2};" ::"l"(p.hs + idx), "f"(s), "f"(s1) : "memory");
      } else {
        if (idx < p.hs_extent) p.hs[idx] = s;
        if (row + 1 < p.M && idx + 1 < p.hs_extent) p.hs[idx + 1] = s1;
      }
    }
  }
}

typedef void (*KFn)(P8);
struct KE8 { KFn fn; int wpb, rp, ord; };
// configuration ids used by bfp8_baseline_r8.py (same order as its CFG table)
static const KE8 TABLE8[] = {
  {k_bq8<4, 1, 0>, 4, 1, 0},   // 0 (k4_c0 layout)
  {k_bq8<4, 1, 1>, 4, 1, 1},   // 1 (k4_c2 layout)
  {k_bq8<4, 2, 0>, 4, 2, 0},   // 2 (k4_c4 layout)
  {k_bq8<4, 2, 1>, 4, 2, 1},   // 3 (k4_c5 layout)
  {k_bq8<8, 1, 0>, 8, 1, 0},   // 4
  {k_bq8<8, 2, 0>, 8, 2, 0},   // 5
};
static const int NCFG8 = sizeof(TABLE8) / sizeof(TABLE8[0]);

// Launch configuration `cfg` on `stream` (graph-capturable). Returns the CUDA error, or -1 for arguments the host
// wrapper should have rejected (nothing launched then).
int64_t launch8(int64_t cfg, int64_t gu, int64_t h, int64_t hs, int64_t M, int64_t n, int64_t ld, int64_t hs_numel,
                int64_t stream) {
  if (cfg < 0 || cfg >= NCFG8 || M < 1 || n <= 0 || n % 256 || ld < M) return -1;
  if (4 * M * n >= (1ll << 32)) return -1;                                   // all byte offsets fit in 32 bits
  const int64_t ext = (n / 128 - 1) * ld + M;
  if (ext >= (1ll << 32) || ext > hs_numel) return -1;
  if ((gu & 15) || (h & 15) || (hs & 3)) return -1;
  const KE8& e = TABLE8[cfg];
  P8 p;
  p.gu = (const uint8_t*)gu; p.h = (uint8_t*)h; p.hs = (float*)hs;
  p.M = (uint32_t)M; p.n = (uint32_t)n; p.ld = (uint32_t)ld;
  p.tpr = (uint32_t)(n / (256 / e.rp));
  p.hs_extent = (uint32_t)ext;
  p.vst = (ld % 2 == 0 && hs % 8 == 0) ? 1u : 0u;
  const int64_t ncb = (p.tpr + e.wpb - 1) / e.wpb, nrb = (M + e.rp - 1) / e.rp;
  dim3 grid;
  if (e.ord == 0) { if (nrb > 65535) return -1; grid = dim3((unsigned)ncb, (unsigned)nrb); }
  else { if (ncb > 65535) return -1; grid = dim3((unsigned)nrb, (unsigned)ncb); }
  void* args[] = {&p};
  return (int64_t)cudaLaunchKernel((const void*)e.fn, grid, dim3(e.wpb * 32), args, 0, (cudaStream_t)stream);
}

// bfp8_baseline k4 (FROZEN once released): the k3 computation with a lean 2-D grid and three new layout knobs.
//   h = silu(gate) * up in FP32: (g * rcp.approx(1 + ex2.approx(-g log2 e))) * u, exactly baseline v2 / k1 / k3;
//   per token t and 128-group: am = max(amax |h|, 1e-10), q = cvt.rn.satfinite.e4m3(h * 448 * rcp.approx(am)),
//   s = am * (1 / 448) stored token-major at hs[g * ld + t].
// Work unit: a warp covers RP rows x SEG = (32 / RP) * VEC consecutive columns: lane l works on row rb * RP + l / L
// (L = 32 / RP lanes per row segment) and VEC consecutive elements at column ct * SEG + (l mod L) * VEC; the 128 / VEC
// lanes of a group reduce the amax with xor shuffles inside the segment. A warp handles NT column tiles (ILP: all loads
// first). Grid: 2-D, no integer division: ORD 0: x = column block (WPB * NT tiles), y = row block; ORD 1: x = row block,
// y = column block (rows fastest, as the Triton baseline's grid).
// Scale stores: RP = 1: the group's first lane stores its scale (k3). RP = 2 / 4: the first segment's group-first lane
// gathers the other rows' scales of the same group by shuffles and stores RP consecutive tokens as one 8- / 16-byte
// vector (when the host allows it: ld % RP == 0 and hs 4 RP-byte aligned, and all RP rows exist), else one scalar store
// per existing row.
// Memory safety: every global access is predicated by host-passed bounds. A lane is active only if row < M, its column
// tile ct < tpr = n / SEG, and col + VEC <= n (col = ct * SEG + (l mod L) * VEC); only active lanes load gate / up
// (row * 2n + col, + n; VEC elements, 16-byte aligned for VEC >= 8, 8-byte for VEC 4) and store h8 (row * n + col; VEC
// bytes), inactive lanes compute on zeros and store nothing. Scale stores: index idx = (col / 128) * ld + row (+ k for
// the k-th gathered row) is used only if that row < M and idx (+ RP - 1 for a vector store) < hs_extent =
// (n / 128 - 1) * ld + M, which the launcher checks against hs's storage float count. Shuffles are executed by all 32
// lanes (full mask, warp-uniform control flow). No shared memory, no inter-CTA waits.
#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <stdint.h>

#define DEVI __device__ __forceinline__

struct P4 {
  const uint8_t* gu; uint8_t* h; float* hs;
  uint32_t M, n, ld;
  uint32_t tpr;            // column tiles per row = n / SEG
  uint32_t vst;            // 1: vector scale stores allowed (ld % RP == 0, hs 4 RP-byte aligned)
  uint64_t hs_extent;      // (n / 128 - 1) * ld + M
};

DEVI float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DEVI float rcp(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DEVI float act(float g, float u) { return (g * rcp(1.0f + ex2(g * -1.4426950408889634f))) * u; }
DEVI uint32_t q2(float a, float b, float inv) {
  return __nv_cvt_float2_to_fp8x2(make_float2(a * inv, b * inv), __NV_SATFINITE, __NV_E4M3);
}

template <int VEC> DEVI void ldv(const uint8_t* p, uint32_t* w) {
  if constexpr (VEC == 4) {
    asm volatile("ld.global.v2.u32 {%0,%1}, [%2];" : "=r"(w[0]), "=r"(w[1]) : "l"(p));
  } else {
#pragma unroll
    for (int k = 0; k < VEC / 8; k++)
      asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(w[4 * k]), "=r"(w[4 * k + 1]), "=r"(w[4 * k + 2]),
                   "=r"(w[4 * k + 3]) : "l"(p + 16 * k));
  }
}

template <int VEC> DEVI void stq(uint8_t* p, const float* y, float inv) {
  if constexpr (VEC == 4) {
    asm volatile("st.global.u32 [%0], %1;" ::"l"(p), "r"(q2(y[0], y[1], inv) | (q2(y[2], y[3], inv) << 16)) : "memory");
  } else if constexpr (VEC == 8) {
    asm volatile("st.global.v2.u32 [%0], {%1,%2};" ::"l"(p), "r"(q2(y[0], y[1], inv) | (q2(y[2], y[3], inv) << 16)),
                 "r"(q2(y[4], y[5], inv) | (q2(y[6], y[7], inv) << 16)) : "memory");
  } else {
    asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(p), "r"(q2(y[0], y[1], inv) | (q2(y[2], y[3], inv) << 16)),
                 "r"(q2(y[4], y[5], inv) | (q2(y[6], y[7], inv) << 16)), "r"(q2(y[8], y[9], inv) | (q2(y[10], y[11], inv) << 16)),
                 "r"(q2(y[12], y[13], inv) | (q2(y[14], y[15], inv) << 16)) : "memory");
  }
}

template <int WPB, int VEC, int RP, int ORD, int NT>
__global__ void __launch_bounds__(WPB * 32) k_bq4(P4 p) {
  static_assert(VEC == 4 || VEC == 8 || VEC == 16, "VEC 4, 8 or 16");
  static_assert(RP == 1 || RP == 2 || RP == 4, "RP 1, 2 or 4");
  constexpr int L = 32 / RP;            // lanes per row segment
  constexpr int SEG = L * VEC;          // columns per warp tile
  constexpr int LPG = 128 / VEC;        // lanes per 128-group
  static_assert(SEG % 128 == 0 && LPG <= L, "a group must lie inside one row segment");
  const uint32_t lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  const uint32_t rb = ORD ? blockIdx.x : blockIdx.y, cb = ORD ? blockIdx.y : blockIdx.x;
  const uint32_t sl = lane % L;
  const uint32_t row = rb * RP + lane / L;
  uint32_t g[NT][VEC / 2], u[NT][VEC / 2], col[NT];
  bool act_[NT];
#pragma unroll
  for (int j = 0; j < NT; j++) {
    const uint32_t ct = (cb * NT + j) * WPB + w;
    col[j] = ct * SEG + sl * VEC;
    act_[j] = row < p.M && ct < p.tpr && col[j] + VEC <= p.n;
    if constexpr (RP == 1 && NT == 1) {
      if (!act_[j]) return;                                    // warp-uniform for RP = 1 (one row, one tile per warp)
    }
    if (act_[j]) {
      const uint8_t* gp = p.gu + ((size_t)row * 2 * p.n + col[j]) * 2;
      ldv<VEC>(gp, g[j]);
      ldv<VEC>(gp + (size_t)p.n * 2, u[j]);
    } else {
#pragma unroll
      for (int i = 0; i < VEC / 2; i++) { g[j][i] = 0u; u[j][i] = 0u; }
    }
  }
#pragma unroll
  for (int j = 0; j < NT; j++) {
    float y[VEC];
    float am = 0.f;
#pragma unroll
    for (int i = 0; i < VEC / 2; i++) {
      y[2 * i] = act(__uint_as_float(g[j][i] << 16), __uint_as_float(u[j][i] << 16));
      y[2 * i + 1] = act(__uint_as_float(g[j][i] & 0xffff0000u), __uint_as_float(u[j][i] & 0xffff0000u));
      am = fmaxf(am, fmaxf(fabsf(y[2 * i]), fabsf(y[2 * i + 1])));
    }
#pragma unroll
    for (int o = LPG / 2; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    am = fmaxf(am, 1e-10f);
    const float inv = 448.0f * rcp(am);
    if (act_[j]) stq<VEC>(p.h + (size_t)row * p.n + col[j], y, inv);
    const float s = am * (1.0f / 448.0f);
    const uint64_t idx = (uint64_t)(col[j] >> 7) * p.ld + row;
    if constexpr (RP == 1) {
      if (act_[j] && (sl % LPG) == 0 && idx < p.hs_extent) p.hs[idx] = s;
    } else {
      float sv[RP];
      sv[0] = s;
#pragma unroll
      for (int k = 1; k < RP; k++) sv[k] = __shfl_down_sync(0xffffffffu, s, k * L);
      // lanes of the first segment that start a group store the RP rows' scales of that group
      const uint32_t ct = (cb * NT + j) * WPB + w;
      if (lane < (uint32_t)L && (sl % LPG) == 0 && ct < p.tpr && col[j] + VEC <= p.n && row < p.M) {
        if (p.vst && row + RP <= p.M && idx + RP <= p.hs_extent) {
          if constexpr (RP == 2) {
            asm volatile("st.global.v2.f32 [%0], {%1,%2};" ::"l"(p.hs + idx), "f"(sv[0]), "f"(sv[1]) : "memory");
          } else {
            asm volatile("st.global.v4.f32 [%0], {%1,%2,%3,%4};" ::"l"(p.hs + idx), "f"(sv[0]), "f"(sv[1]), "f"(sv[2]),
                         "f"(sv[3]) : "memory");
          }
        } else {
#pragma unroll
          for (int k = 0; k < RP; k++)
            if (row + k < p.M && idx + k < p.hs_extent) p.hs[idx + k] = sv[k];
        }
      }
    }
  }
}

typedef void (*KFn)(P4);
struct KE4 { KFn fn; int wpb, vec, rp, ord, nt; };
// configuration ids used by bfp8_baseline_r4.py (same order as its CFG table)
static const KE4 TABLE4[] = {
  {k_bq4<4, 8, 1, 0, 1>, 4, 8, 1, 0, 1},     // 0
  {k_bq4<8, 4, 1, 0, 1>, 8, 4, 1, 0, 1},     // 1
  {k_bq4<4, 8, 1, 1, 1>, 4, 8, 1, 1, 1},     // 2
  {k_bq4<8, 4, 1, 1, 1>, 8, 4, 1, 1, 1},     // 3
  {k_bq4<4, 8, 2, 0, 1>, 4, 8, 2, 0, 1},     // 4
  {k_bq4<4, 8, 2, 1, 1>, 4, 8, 2, 1, 1},     // 5
  {k_bq4<4, 16, 4, 0, 1>, 4, 16, 4, 0, 1},   // 6
  {k_bq4<8, 8, 2, 0, 1>, 8, 8, 2, 0, 1},     // 7
  {k_bq4<4, 8, 1, 0, 2>, 4, 8, 1, 0, 2},     // 8
  {k_bq4<8, 8, 1, 0, 1>, 8, 8, 1, 0, 1},     // 9
  {k_bq4<2, 8, 2, 0, 1>, 2, 8, 2, 0, 1},     // 10
  {k_bq4<4, 4, 1, 0, 1>, 4, 4, 1, 0, 1},     // 11
  {k_bq4<2, 16, 4, 0, 1>, 2, 16, 4, 0, 1},   // 12
  {k_bq4<4, 16, 2, 0, 1>, 4, 16, 2, 0, 1},   // 13
  {k_bq4<2, 8, 1, 0, 1>, 2, 8, 1, 0, 1},     // 14
  {k_bq4<4, 8, 2, 0, 2>, 4, 8, 2, 0, 2},     // 15
  {k_bq4<8, 8, 1, 1, 1>, 8, 8, 1, 1, 1},     // 16
  {k_bq4<2, 8, 1, 1, 1>, 2, 8, 1, 1, 1},     // 17
  {k_bq4<8, 8, 2, 1, 1>, 8, 8, 2, 1, 1},     // 18
  {k_bq4<2, 8, 2, 1, 1>, 2, 8, 2, 1, 1},     // 19
  {k_bq4<4, 4, 1, 1, 1>, 4, 4, 1, 1, 1},     // 20
  {k_bq4<4, 16, 4, 1, 1>, 4, 16, 4, 1, 1},   // 21
};
static const int NCFG4 = sizeof(TABLE4) / sizeof(TABLE4[0]);

// Launch configuration `cfg` on `stream` (graph-capturable). Returns the CUDA error, or -1 for arguments the host
// wrapper should have rejected (nothing launched then). hs_ptr_align: the largest power of two (<= 16) dividing hs's
// address, from the host.
int64_t launch4(int64_t cfg, int64_t gu, int64_t h, int64_t hs, int64_t M, int64_t n, int64_t ld, int64_t hs_numel,
                int64_t stream) {
  if (cfg < 0 || cfg >= NCFG4 || M < 1 || n <= 0 || n % 128 || ld < M || ld >= (1ll << 31)) return -1;
  if ((gu & 15) || (h & 15) || (hs & 3)) return -1;
  const KE4& e = TABLE4[cfg];
  const int64_t L = 32 / e.rp, seg = L * e.vec;
  if (n % seg || M * (int64_t)n >= (1ll << 40) || 2 * (int64_t)n >= (1ll << 31)) return -1;
  P4 p;
  p.gu = (const uint8_t*)gu; p.h = (uint8_t*)h; p.hs = (float*)hs;
  p.M = (uint32_t)M; p.n = (uint32_t)n; p.ld = (uint32_t)ld;
  p.tpr = (uint32_t)(n / seg);
  p.vst = (ld % e.rp == 0 && hs % (4 * e.rp) == 0) ? 1u : 0u;
  p.hs_extent = (uint64_t)(n / 128 - 1) * ld + M;
  if ((int64_t)p.hs_extent > hs_numel) return -1;
  const int64_t ncb = (p.tpr + e.wpb * e.nt - 1) / (e.wpb * e.nt), nrb = (M + e.rp - 1) / e.rp;
  if (ncb < 1 || nrb < 1) return 0;
  dim3 grid;
  if (e.ord == 0) { if (nrb > 65535 || ncb >= (1ll << 31)) return -1; grid = dim3((unsigned)ncb, (unsigned)nrb); }
  else { if (ncb > 65535 || nrb >= (1ll << 31)) return -1; grid = dim3((unsigned)nrb, (unsigned)ncb); }
  void* args[] = {&p};
  return (int64_t)cudaLaunchKernel((const void*)e.fn, grid, dim3(e.wpb * 32), args, 0, (cudaStream_t)stream);
}

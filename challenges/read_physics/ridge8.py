# ridge8: the near-ridge sparse challenge on an FP8-deployed model. Per challenged MLP row, gather one
# 128 B unit (128 FP8 E4M3 codes, inside one 128 x 128 scale block; block scales are NOT read) at core's keyed offset
# (U = 128), and compute y = w . X on the FP8 tensor cores (wgmma E4M3 x E4M3, FP32 accumulation), X in
# FP8_E4M3^{128 x m} derived in-kernel from the nonce (no HBM traffic for X). No response hash (out of scope): y goes to a
# zero-traffic sink, a store guarded by a runtime kernel argument that is 0 during timing.
#
# Rows and offsets: exactly core's derivation: key = mix64(seed + GOLD), h_g = mix64(key ^ g*GOLD),
# unit u = (h_g >> 32) mod (row_bytes / 128), so m = 0 reads the same units as core.Challenge(U=128).
# X: X[k][j] = E4M3 bits of fmix32(kx ^ ((k << 16 | j) * 0x9E3779B1)): random sign and 3-bit mantissa, exponent field
# 3..6 (|x| in [2^-4, 0.9375]), kx = low 32 bits of mix64(key ^ XSALT).
#
# Kernel (adapted from ridge.py wsp4m2, the warp-specialised producer/consumer kernel of the BF16 round):
#   CTA = 2 consumer warpgroups (wgmma, register A) + 4 producer warps (row hash, offset, cp.async gather). Tiles of BM
#   consecutive slots (rows) in address order; persistent grid striding over tiles; a STAGES-deep ring of 128 B-per-row
#   stages in shared memory, 16 B chunks XOR-swizzled by (row & 7) (conflict-free ldmatrix); per stage an mbarrier pair
#   (full: cp.async completion of the 128 producer lanes; empty: 8 consumer warps after their ldmatrix).
#   Consumer warpgroup cw takes 64-row blocks; per block 4 ldmatrix.x4 (one per k32 step; the FP8 m64nNk32 A fragment
#   has the same byte layout as the BF16 m64nNk16 one) and per N-chunk 4 chained wgmma m64nNIk32 (NI = 64, or 32 / 16
#   when m is not a multiple of 64). X lives in shared memory (K-major, no swizzle: core matrix (n-group, 16-byte
#   k-chunk) at ng*1024 + kc*128; descriptor LBO 128, SBO 1024; k-step s starts at + 256 s).
#   Variants: 1 = BM 128, two A buffers, 2 CTAs/SM bound; 2 = BM 256 (two 64-row blocks per warpgroup), one A buffer,
#   2 CTAs/SM bound; 3 = BM 256, two A buffers, 1 CTA/SM bound.
#   CO (compute-only): same kernel, each unit read from a small L2-resident buffer at (offset in matrix) & cmask.
import os, sys, math, hashlib, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import core

BUILD = f"{HERE}/build/ridge8"
M32, M64 = core.M32, core.M64
GOLD = core.GOLD
XSALT = 0x5851F42D4C957F2D
MS8 = (0, 16, 32, 48, 64, 96, 128, 192, 256, 384, 512)
UNIT = 128
# v3 (BM=256, ABUF=2, MINB=1) is removed: it faulted a GPU with an illegal memory access on 2026-11-02 (an
# accumulator-scratch race in its sink-off SASS) and backs no reported number. v1 is the published kernel.
VARIANTS = {1: dict(BM=128, ABUF=2, MINB=2, name="v1_bm128_a2_b2"),
            2: dict(BM=256, ABUF=1, MINB=2, name="v2_bm256_a1_b2")}

def _ni(m):
    return 16 if m == 0 else (64 if m % 64 == 0 else 32 if m % 32 == 0 else 16)

def _wg8_wrapper(N):
    # wgmma m64nNk32 E4M3 x E4M3 -> FP32, A from registers (4 x b32), B from a shared-memory descriptor
    nr = N // 2
    regs = ", ".join(f"%{i}" for i in range(nr))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(nr))
    return (f"__device__ __forceinline__ void wg8_n{N}(float (&d)[{nr}], const u32 (&a)[4], u64 desc, int scale_d) {{\n"
            f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nr + 4}, 0;\\n"\n'
            f'               "wgmma.mma_async.sync.aligned.m64n{N}k32.f32.e4m3.e4m3 {{{regs}}}, {{%{nr}, %{nr + 1}, %{nr + 2}, %{nr + 3}}}, %{nr + 5}, p, 1, 1;\\n}}\\n"\n'
            f'               : {outs}\n'
            f'               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(scale_d), "l"(desc) : "memory");\n}}\n')

def _pick(v):
    cfg = VARIANTS[v]
    lines = [f"template <bool CO> KFn pick_v{v}(int mc) {{", "  switch (mc) {"]
    for m in MS8:
        lines.append(f"    case {m}: return r8_kernel<{m}, CO, {cfg['MINB']}, {cfg['BM']}, {cfg['ABUF']}>;")
    lines += ["    default: return nullptr;", "  }", "}"]
    return "\n".join(lines) + "\n"

CUDA_HEAD = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <vector>
typedef unsigned long long u64; typedef unsigned int u32;
#define GOLD 0x9E3779B97F4A7C15ULL
#define XSALT 0x5851F42D4C957F2DULL
struct Mat { u64 base; u32 rb; u32 first; };

__host__ __device__ __forceinline__ u64 mix64(u64 x) {
  x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33; return x;
}
__device__ __forceinline__ u32 fmix32(u32 v) {
  v ^= v >> 16; v *= 0x85EBCA6Bu; v ^= v >> 13; v *= 0xC2B2AE35u; v ^= v >> 16; return v;
}
// E4M3 bits of X[k][j]: random sign and 3-bit mantissa, exponent field 3..6 (|x| in [2^-4, 0.9375]; never NaN)
__device__ __forceinline__ u32 xb8(u32 kx, u32 k, u32 j) {
  const u32 v = fmix32(kx ^ (((k << 16) | j) * 0x9E3779B1u));
  return (v & 0x87u) | ((3u + ((v >> 8) & 3u)) << 3);
}
__device__ __forceinline__ int find_mat(const u32* __restrict__ first, int M, u32 g) {
  int lo = 0, hi = M;
  while (hi - lo > 1) { int mid = (lo + hi) >> 1; if (__ldg(first + mid) <= g) lo = mid; else hi = mid; }
  return lo;
}
__device__ __forceinline__ void cp16(u32 dst, const void* src, u64 pol) {
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "l"(pol) : "memory");
}
__device__ __forceinline__ void ldsm_x4(u32 (&a)[4], u32 addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(addr) : "memory");
}
__device__ __forceinline__ u64 gdesc(u32 saddr, u32 lbo, u32 sbo) {
  return (u64)((saddr >> 4) & 0x3FFFu) | ((u64)((lbo >> 4) & 0x3FFFu) << 16) | ((u64)((sbo >> 4) & 0x3FFFu) << 32);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
__device__ __forceinline__ void wg_wait1() { asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); }
__device__ __forceinline__ void mbar_init(u32 a, u32 count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_arrive(u32 a) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(a) : "memory");
}
__device__ __forceinline__ void cp_mbar_arrive(u32 a) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(a) : "memory");
}
// wait with a 0.5 s globaltimer timeout: sets err |= 4 and returns false (never traps)
__device__ __forceinline__ bool mbar_wait(u32 a, u32 parity, u32* err) {
  u64 t0 = 0;
  for (u32 n = 0;; n++) {
    u32 ok;
    asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(a), "r"(parity) : "memory");
    if (ok) return true;
    if ((n & 255u) == 255u) {
      u64 t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
      if (t0 == 0) t0 = t;
      else if (t - t0 > 500000000ull) { atomicOr(err, 4u); return false; }
    }
  }
}
"""

CUDA_KERNEL = r"""
// Operand fences (as CUTLASS's warpgroup_fence_operand): empty asm that "reads and writes" the registers, so that ptxas
// keeps them live up to this point and cannot reuse their physical registers (as scratch, or for the other A buffer)
// while an asynchronous wgmma may still read (A) or write (accumulator) them. Missing fences here caused the GPU fault of 2026-11-02.
template <int N> __device__ __forceinline__ void fence_f(float (&d)[N]) {
  #pragma unroll
  for (int i = 0; i < N; i++) asm volatile("" : "+f"(d[i]) :: "memory");
}
template <int MB> __device__ __forceinline__ void fence_a(u32 (&a)[MB][4][4]) {
  #pragma unroll
  for (int b = 0; b < MB; b++)
    #pragma unroll
    for (int k = 0; k < 4; k++) asm volatile("" : "+r"(a[b][k][0]), "+r"(a[b][k][1]), "+r"(a[b][k][2]), "+r"(a[b][k][3]) :: "memory");
}
template <int N> __device__ __forceinline__ void wg8(float (&d)[N / 2], const u32 (&a)[4], u64 desc, int sc) {
  if constexpr (N == 16) wg8_n16(d, a, desc, sc);
  else if constexpr (N == 32) wg8_n32(d, a, desc, sc);
  else wg8_n64(d, a, desc, sc);
}

template <int MC, bool CO, int MINB, int BMT, int ABUF>
__global__ void __launch_bounds__(384, MINB) r8_kernel(const Mat* __restrict__ tab, const u32* __restrict__ first,
    int M, const u32* __restrict__ rows, u32 nslots, u64 key, u32 kx, int stages, u64 cbase, u64 cmask,
    float* __restrict__ yout, int dump, u32 dshift, u32* err) {
  constexpr int NPW = 4, BM = BMT, MB = BMT / 128;      // producer warps; rows per tile; 64-row blocks per warpgroup
  constexpr int NI = MC == 0 ? 16 : (MC % 64 == 0 ? 64 : (MC % 32 == 0 ? 32 : 16)), NC = MC > 0 ? MC / NI : 0;
  static_assert(MC == 0 || MC % NI == 0, "r8: m must be a multiple of the wgmma width");
  constexpr u32 XB = MC * 128;                          // bytes of X (E4M3, 128 k per column) in shared memory
  constexpr u32 SB = BM * 128;                          // bytes per ring stage
  extern __shared__ __align__(1024) unsigned char smem[];
  const u32 xbase = (u32)__cvta_generic_to_shared(smem), sbase = xbase + XB;
  const u32 bbase = sbase + (u32)stages * SB;           // full[0..S), then empty[0..S), 8 B each
  const u32 tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const u32 ntiles = (nslots + BM - 1) / BM;
  const u32 dmask = (1u << dshift) - 1u;

  // X -> shared memory: 16-byte row q = (n-group q/64, k-chunk (q/8)%8, column 8*(q/64) + q%8), at byte 16 q
  for (u32 q = tid; q < (u32)MC * 8u; q += blockDim.x) {
    const u32 ng = q >> 6, kc = (q >> 3) & 7u, j = 8u * ng + (q & 7u), k0 = 16u * kc;
    u32 w[4];
    #pragma unroll
    for (int t = 0; t < 4; t++) {
      const u32 k = k0 + 4u * t;
      w[t] = xb8(kx, k, j) | (xb8(kx, k + 1, j) << 8) | (xb8(kx, k + 2, j) << 16) | (xb8(kx, k + 3, j) << 24);
    }
    *(uint4*)(smem + 16u * q) = make_uint4(w[0], w[1], w[2], w[3]);
  }
  if (tid == 0) {
    for (int s = 0; s < stages; s++) { mbar_init(bbase + 8u * s, 32u * NPW); mbar_init(bbase + 8u * (stages + s), 8u); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();

  if (warp >= 8) {                                   // ---------------- producer warps
    constexpr int RPW = BM / 32 / NPW;                // 32-row rounds per producer warp and tile
    const u32 pw = warp - 8;
    u64 pol; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
    int m = -1; u32 mf = 0, mn = 0, mrb = 0, nu = 1, magic = 0; u64 mb = 0;
    auto setmat = [&](u32 g) {
      m = find_mat(first, M, g);
      const Mat t = tab[m]; mb = t.base; mrb = t.rb; mf = t.first; mn = __ldg(first + m + 1);
      nu = mrb / 128u; magic = 0xFFFFFFFFu / nu;      // exact x mod nu below: q = umulhi(x, magic) is q or q - 1
    };
    int it = 0;
    for (u32 tile = blockIdx.x; tile < ntiles; tile += gridDim.x, it++) {
      const int s = it % stages; const u32 k = (u32)(it / stages);
      if (!mbar_wait(bbase + 8u * (stages + s), (k & 1u) ^ 1u, err)) break;
      const u32 sb = sbase + (u32)s * SB;
      const bool fast = (rows == nullptr);
      if (fast) {
        const u32 g0 = tile * BM;
        if (m < 0 || g0 >= mn || g0 < mf) setmat(g0);
      }
      const bool tile_in = fast && (tile * BM + BM - 1 < mn) && (tile * BM >= mf);
      u64 src[RPW];
      #pragma unroll
      for (int i = 0; i < RPW; i++) {
        const u32 rd = pw + NPW * i;
        const u32 slot = tile * BM + rd * 32 + lane;
        src[i] = 0;
        if (slot < nslots) {
          const u32 g = rows ? __ldg(rows + slot) : slot;
          if (!tile_in && (m < 0 || g >= mn || g < mf)) setmat(g);
          const u64 h = mix64(key ^ ((u64)g * GOLD));
          const u32 x = (u32)(h >> 32);
          u32 u = x - __umulhi(x, magic) * nu; if (u >= nu) u -= nu;    // = x mod nu (core's offset), exact
          const u64 off = (u64)(g - mf) * mrb + (u64)u * 128u;
          const bool bad = (m < 0) | (m >= M) | (g < mf) | (g >= mn) | (u * 128u + 128u > mrb) | (mf != __ldg(first + m));
          if (bad) atomicOr(err, 1u);
          else src[i] = CO ? (cbase + (off & cmask)) : (mb + off);
        }
      }
      #pragma unroll
      for (int i = 0; i < RPW; i++) {
        const u32 rd = pw + NPW * i;
        #pragma unroll
        for (int j = 0; j < 8; j++) {
          // lane -> (row 4 j + lane / 8, chunk lane % 8): 8 lanes write one 128 B row (swizzled chunks)
          const u32 ri = lane >> 3, c = lane & 7u;
          const u64 sl = __shfl_sync(0xffffffffu, src[i], 4 * j + ri);
          const u32 r = rd * 32 + 4 * j + ri, p = c ^ (r & 7u);
          if (sl) cp16(sb + r * 128u + p * 16u, (const void*)(sl + 16u * c), pol);
        }
      }
      cp_mbar_arrive(bbase + 8u * s);
    }
    asm volatile("cp.async.wait_all;\n" ::: "memory");
    return;
  }
  // ---------------- consumer warps 0..7: warpgroup cw = warp / 4 takes blocks b of 64 rows: [64 (MB cw + b), + 64)
  float acc[NI / 2];
  #pragma unroll
  for (int i = 0; i < NI / 2; i++) acc[i] = 0.f;
  u32 A0[MB][4][4], A1[MB][4][4];
  #pragma unroll
  for (int b = 0; b < MB; b++)
    #pragma unroll
    for (int k = 0; k < 4; k++)
      #pragma unroll
      for (int r = 0; r < 4; r++) { A0[b][k][r] = 0u; A1[b][k][r] = 0u; }
  // runtime zero (stages >= 2 is host-checked): the first k-step's scale-d is not a compile-time 0, so ptxas treats
  // the accumulator as read by every wgmma and keeps it live (never scratch) across chunks and tiles
  const int zf = stages < 0;
  const u32 wbase = (warp >> 2) * (64 * MB) + (warp & 3) * 16;   // block b of this warp: rows wbase + 64 b .. + 15
  auto step = [&](u32 tile, int it, u32 (&a)[MB][4][4], u32 (&aprev)[MB][4][4]) -> bool {
    const int s = it % stages; const u32 k = (u32)(it / stages);
    if (!mbar_wait(bbase + 8u * s, k & 1u, err)) return false;
    const u32 abase = sbase + (u32)s * SB;
    #pragma unroll
    for (int b = 0; b < MB; b++) {
      const u32 wr = wbase + 64 * b;
      if constexpr (MC > 0) {
        const u32 q = lane >> 3, R = wr + (q & 1) * 8 + (lane & 7);
        #pragma unroll
        for (int ks = 0; ks < 4; ks++)
          ldsm_x4(a[b][ks], abase + R * 128u + (((2u * ks + (q >> 1)) ^ (R & 7u)) * 16u));
      } else if (dump) {                   // m = 0: the sink copies this warp's 16 gathered units of block b (bytes)
        for (u32 i = lane; i < 16 * 128; i += 32) {
          const u32 r = wr + (i >> 7), kk = i & 127u, sl = tile * BM + r;
          if (sl < nslots && (sl & dmask) == 0) {
            const u32 p = (kk >> 4) ^ (r & 7u);
            yout[(u64)(sl >> dshift) * 128 + kk] = (float)smem[XB + (u32)s * SB + r * 128u + p * 16u + (kk & 15u)];
          }
        }
      }
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(bbase + 8u * (stages + s));     // stage s is free once this warp has read it
    if constexpr (MC > 0) {
      wg_fence();
      #pragma unroll
      for (int b = 0; b < MB; b++) {
        #pragma unroll
        for (int nc = 0; nc < NC; nc++) {
          const u32 xb = xbase + (u32)nc * ((u32)NI / 8u * 1024u);
          #pragma unroll
          for (int ks = 0; ks < 4; ks++) wg8<NI>(acc, a[b][ks], gdesc(xb + 256u * ks, 128u, 1024u), (ks > 0) | zf);
          if (dump) {                      // sink: off (dump = 0) during timing
            wg_commit(); wg_wait0();
            const u32 r0 = wbase + 64 * b + (lane >> 2);
            #pragma unroll
            for (int i = 0; i < NI / 8; i++) {
              const u32 col = nc * NI + 8 * i + 2 * (lane & 3);
              #pragma unroll
              for (int hh = 0; hh < 2; hh++) {
                const u32 sl = tile * BM + r0 + 8 * hh;
                if (sl < nslots && (sl & dmask) == 0) {
                  float* yp = yout + (u64)(sl >> dshift) * MC + col;
                  yp[0] = acc[4 * i + 2 * hh]; yp[1] = acc[4 * i + 2 * hh + 1];
                }
              }
            }
            wg_fence();
          }
        }
      }
      wg_commit();
      if constexpr (ABUF == 2) { wg_wait1(); fence_a<MB>(aprev); }  // previous tile's group done: its A buffer is free
      else { wg_wait0(); fence_a<MB>(a); }          // single A buffer: this tile's group is done before the next ldmatrix
      fence_f<NI / 2>(acc);
    }
    return true;
  };
  int it = 0;
  for (u32 tile = blockIdx.x; tile < ntiles;) {
    if (!step(tile, it, A0, A1)) break;
    tile += gridDim.x; it++;
    if (tile >= ntiles) break;
    if (!step(tile, it, ABUF == 2 ? A1 : A0, A0)) break;
    tile += gridDim.x; it++;
  }
  if constexpr (MC > 0) { wg_wait0(); fence_a<MB>(A0); fence_a<MB>(A1); fence_f<NI / 2>(acc); }
}

typedef void (*KFn)(const Mat*, const u32*, int, const u32*, u32, u64, u32, int, u64, u64, float*, int, u32, u32*);
"""

CUDA_TAIL = r"""
struct Cfg { KFn fn; const Mat* tab; const u32* first; int M; const u32* rows; u32 nslots; int stages; u64 cbase, cmask;
             u32* err; int grid, smem, nthr; };
static std::vector<Cfg> cfgs;

int64_t make_cfg(int64_t mc, int64_t variant, int64_t co, int64_t tab, int64_t first, int64_t M, int64_t rows,
                 int64_t nslots, int64_t stages, int64_t cbase, int64_t cmask, int64_t err, int64_t ctas_per_sm,
                 int64_t grid_max) {
  KFn fn = nullptr; int BM = 0;
  if (variant == 1) { fn = co ? pick_v1<true>((int)mc) : pick_v1<false>((int)mc); BM = 128; }
  else if (variant == 2) { fn = co ? pick_v2<true>((int)mc) : pick_v2<false>((int)mc); BM = 256; }
  TORCH_CHECK(fn != nullptr, "ridge8: no kernel for this configuration");
  TORCH_CHECK(stages >= 2 && stages <= 12, "ridge8: stages in 2..12");
  const int smem = (int)(mc * 128 + stages * BM * 128 + 16 * stages);
  const int nthr = 384;
  TORCH_CHECK(smem <= 227 * 1024, "ridge8: shared memory > 227 KB");
  TORCH_CHECK(cudaFuncSetAttribute((const void*)fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess,
              "ridge8: smem attribute");
  int nb = 0; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, (const void*)fn, nthr, smem);
  TORCH_CHECK(nb >= 1, "ridge8: zero occupancy");
  int dev; cudaGetDevice(&dev); cudaDeviceProp pr; cudaGetDeviceProperties(&pr, dev);
  const int cps = ctas_per_sm > 0 ? (int)std::min<int64_t>(ctas_per_sm, nb) : nb;
  const int64_t ntiles = (nslots + BM - 1) / BM;
  int grid = (int)std::min<int64_t>(ntiles, (int64_t)cps * pr.multiProcessorCount);
  if (grid_max > 0) grid = (int)std::min<int64_t>(grid, grid_max);
  Cfg c{fn, (const Mat*)tab, (const u32*)first, (int)M, (const u32*)rows, (u32)nslots, (int)stages, (u64)cbase,
        (u64)cmask, (u32*)err, grid, smem, nthr};
  cfgs.push_back(c);
  return (int64_t)cfgs.size() - 1;
}

static inline void go(const Cfg& c, int64_t seed, float* yout, int dump, u32 dshift) {
  const u64 key = mix64((u64)seed + GOLD);
  const u32 kx = (u32)mix64(key ^ XSALT);
  c.fn<<<c.grid, c.nthr, c.smem, at::cuda::getCurrentCUDAStream()>>>(c.tab, c.first, c.M, c.rows, c.nslots, key, kx,
      c.stages, c.cbase, c.cmask, yout, dump, dshift, c.err);
}
void launch(int64_t h, int64_t seed) { go(cfgs[h], seed, nullptr, 0, 0); }
void launch_rows(int64_t h, int64_t seed, int64_t rows) { Cfg c = cfgs[h]; c.rows = (const u32*)rows; go(c, seed, nullptr, 0, 0); }
void set_rows(int64_t h, int64_t rows) { cfgs[h].rows = (const u32*)rows; }
void launch_dump(int64_t h, int64_t seed, int64_t yout, int64_t dshift) { go(cfgs[h], seed, (float*)yout, 1, (u32)dshift); }
std::vector<int64_t> cfg_info(int64_t h) {   // registers, max active CTAs per SM, grid, smem bytes, local (spill) bytes
  const Cfg& c = cfgs[h];
  cudaFuncAttributes a; cudaFuncGetAttributes(&a, (const void*)c.fn);
  int nb = 0; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, (const void*)c.fn, c.nthr, c.smem);
  return {a.numRegs, nb, c.grid, c.smem, (int64_t)a.localSizeBytes};
}
"""

CUDA_SRC = (CUDA_HEAD + "".join(_wg8_wrapper(n) for n in (16, 32, 64)) + CUDA_KERNEL
            + "".join(_pick(v) for v in sorted(VARIANTS)) + CUDA_TAIL)

CPP_DECL = r"""
#include <vector>
int64_t make_cfg(int64_t mc, int64_t variant, int64_t co, int64_t tab, int64_t first, int64_t M, int64_t rows,
                 int64_t nslots, int64_t stages, int64_t cbase, int64_t cmask, int64_t err, int64_t ctas_per_sm,
                 int64_t grid_max);
void launch(int64_t h, int64_t seed);
void launch_rows(int64_t h, int64_t seed, int64_t rows);
void set_rows(int64_t h, int64_t rows);
void launch_dump(int64_t h, int64_t seed, int64_t yout, int64_t dshift);
std::vector<int64_t> cfg_info(int64_t h);
"""

def src_tag():
    return hashlib.sha1((CUDA_SRC + CPP_DECL).encode()).hexdigest()[:10]

_ext = None
def ext():
    global _ext
    if _ext is None:
        from torch.utils.cpp_extension import load_inline
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
        tag = src_tag()
        bdir = f"{BUILD}/{tag}"
        os.makedirs(bdir, exist_ok=True)
        t0 = time.time()
        _ext = load_inline(name=f"ridge8_ext_{tag}", cpp_sources=CPP_DECL, cuda_sources=CUDA_SRC,
                           functions=["make_cfg", "launch", "launch_rows", "set_rows", "launch_dump", "cfg_info"],
                           extra_cuda_cflags=["-O3", "-std=c++20", "-lineinfo"], build_directory=bdir, verbose=False)
        print(f"ridge8 extension {tag} ready in {time.time() - t0:.0f} s", flush=True)
    return _ext

# ------------------------------------------------------------------------------------------------------- FP8 quantiser
@torch.no_grad()
def quant_fp8(W):
    # Qwen's FP8 recipe (128 x 128 blocks, round to nearest, BF16 arithmetic), as reproduced bit-exactly in
    # m1_rotation_quality_master.ipynb cell 11: scale = amax / 448 rounded to BF16; codes = W / scale computed in BF16
    # (the division rounds to BF16), then cast to E4M3. Returns (codes float8_e4m3fn [R, C], scale_inv BF16 [R/128, C/128],
    # number of all-zero blocks). All-zero blocks (scale 0) get codes 0 (0/0 would be NaN; none expected).
    assert W.is_cuda and W.dtype == torch.bfloat16 and W.dim() == 2
    R, C = W.shape
    assert R % 128 == 0 and C % 128 == 0, W.shape
    S = (W.float().reshape(R // 128, 128, C // 128, 128).abs().amax((1, 3)) / 448).bfloat16()
    Sx = S.repeat_interleave(128, 0).repeat_interleave(128, 1)
    q = W / Sx
    nz = int((S == 0).sum().item())
    if nz: q = torch.where(Sx == 0, torch.zeros_like(q), q)
    del Sx
    codes = q.float().clamp(-448, 448).to(torch.float8_e4m3fn)
    return codes, S, nz

LINEAR = ("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight",
          "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight")

def is_linear(k):
    return k.startswith("model.layers.") and k.split(".", 3)[3] in LINEAR

@torch.no_grad()
def deploy_fp8(W, target_bytes=None, filler_chunk=1 << 30):
    # in place: every decoder-block linear weight -> FP8 codes (W[k]) + BF16 block scales (W[k + "_scale_inv"]); the
    # BF16 tensor is freed after its codes exist. Embeddings, LM head and norms stay BF16. Then filler allocations
    # (random bytes, 1 GiB chunks) bring the resident footprint back to target_bytes (default: the BF16 footprint).
    # Allocation: the codes are staged on the host while the BF16 tensors are freed, the freed segments are released
    # (empty_cache), and the codes come back to the GPU in file order, one allocation each (as load_weights does), so
    # the FP8 tensors do not sit in fragments of the BF16 segments and the filler fits.
    t0 = time.time()
    n0 = sum(t.numel() * t.element_size() for t in W.values())
    keys = [k for k in W if is_linear(k)]
    nzb = 0
    host = {}
    for k in keys:
        c, s, nz = quant_fp8(W[k]); nzb += nz
        host[k] = c.view(torch.uint8).cpu()
        W[k + "_scale_inv"] = s
        del c; W[k] = None
    torch.cuda.synchronize(); torch.cuda.empty_cache()
    for k in keys:
        W[k] = host.pop(k).cuda().view(torch.float8_e4m3fn)
    torch.cuda.synchronize()
    n1 = sum(t.numel() * t.element_size() for t in W.values())
    target = n0 if target_bytes is None else target_bytes
    filler = []
    left = target - n1
    g = torch.Generator(device="cuda"); g.manual_seed(12345)
    while left > 0:
        nb = min(filler_chunk, left) // 2 * 2
        if nb <= 0: break
        filler.append(torch.randint(-2 ** 15, 2 ** 15, (nb // 2,), dtype=torch.int16, device="cuda", generator=g))
        left -= nb
    torch.cuda.synchronize()
    nf = sum(t.numel() * 2 for t in filler)
    info = dict(bf16_bytes=n0, fp8_model_bytes=n1, filler_bytes=nf, footprint_bytes=n1 + nf, n_quantised=len(keys),
                zero_blocks=nzb, torch_allocated=torch.cuda.memory_allocated(), torch_reserved=torch.cuda.memory_reserved(),
                seconds=time.time() - t0)
    print(f"FP8 deploy: {len(keys)} linear weights quantised ({nzb} all-zero blocks); model {n1 / 1e9:.2f} GB "
          f"(BF16 was {n0 / 1e9:.2f} GB), filler {nf / 1e9:.2f} GB, resident footprint {(n1 + nf) / 1e9:.2f} GB; torch "
          f"allocated {info['torch_allocated'] / 1e9:.2f} GB, reserved {info['torch_reserved'] / 1e9:.2f} GB; "
          f"{info['seconds']:.0f} s", flush=True)
    return filler, info

# ------------------------------------------------------------------------------------------------------------ launcher
def smem_bytes(m, variant, stages):
    return m * 128 + stages * VARIANTS[variant]["BM"] * 128 + 16 * stages

class Ridge8:
    # table: core.Table over uint8 views of the FP8 code tensors; m in MS8; variant in VARIANTS; stages: ring depth;
    # cps: CTAs per SM (None: max occupancy); compute_only: units from cbuf (uint8 CUDA tensor, power-of-two size) at
    # (offset in matrix) & (size - 1); rows: optional sorted int32 CUDA tensor of global row indices (subset challenge)
    def __init__(self, table, m, variant=1, stages=4, cps=None, compute_only=False, cbuf=None, rows=None, grid_max=0):
        assert m in MS8 and variant in VARIANTS and 2 <= stages <= 12
        assert all(rb % UNIT == 0 for rb in table.rb)
        self.table, self.m, self.variant, self.stages, self.co = table, m, variant, stages, bool(compute_only)
        self.BM = VARIANTS[variant]["BM"]
        self.scratch = torch.zeros(16, dtype=torch.int64, device="cuda")          # error flag
        cbase = cmask = 0
        if compute_only:
            assert cbuf is not None and cbuf.is_cuda and cbuf.dtype == torch.uint8 and cbuf.dim() == 1
            nb = cbuf.numel(); assert nb >= 4096 and nb & (nb - 1) == 0 and cbuf.data_ptr() % 256 == 0
            cbase, cmask = cbuf.data_ptr(), nb - 1
        self.cbuf, self.cmask = cbuf, cmask
        if rows is not None:
            assert rows.is_cuda and rows.dtype == torch.int32 and rows.dim() == 1 and rows.is_contiguous()
            r = rows.cpu().numpy()
            assert r.size >= 1 and r.min() >= 0 and r.max() < table.N and np.all(np.diff(r) >= 0)
            nslots = int(r.size)
        else:
            nslots = table.N
        assert 1 <= nslots < 2 ** 31
        self.rows, self.nslots = rows, nslots
        self.h = ext().make_cfg(m, variant, int(self.co), table.mats.data_ptr(), table.first.data_ptr(), table.M,
                                rows.data_ptr() if rows is not None else 0, nslots, stages, cbase, cmask,
                                self.scratch.data_ptr(), cps or 0, grid_max)
        h = self.h; L = _ext.launch
        self.launch = lambda seed: L(h, seed)

    def info(self):
        regs, nb, grid, smem, local = ext().cfg_info(self.h)
        return dict(regs=regs, ctas_per_sm_max=nb, grid=grid, smem=smem, local_bytes=local, BM=self.BM,
                    stages=self.stages, kvariant=VARIANTS[self.variant]["name"], ni=_ni(self.m))

    def name(self, extra=""):
        i = self.info()
        return f"{'CO' if self.co else 'fused'}_v{self.variant}_m{self.m}_st{self.stages}_g{i['grid']}{extra}"

    def error(self):
        return int(self.scratch[0].item()) & M32

    def set_rows(self, rows):
        self.rows = rows; _ext.set_rows(self.h, rows.data_ptr())

    def dump(self, seed, dshift=0):
        cols = self.m if self.m else 128
        n = (self.nslots + (1 << dshift) - 1) >> dshift
        y = torch.full((n, cols), float("nan"), dtype=torch.float32, device="cuda")
        ext().launch_dump(self.h, seed, y.data_ptr(), dshift)
        torch.cuda.synchronize()
        slots = np.arange(0, self.nslots, 1 << dshift, dtype=np.int64)
        assert slots.size == n
        return slots, y

# ----------------------------------------------------------------------------------------------------------- reference
def _fmix32_np(v):
    v = v ^ (v >> np.uint32(16)); v = v * np.uint32(0x85EBCA6B)
    v = v ^ (v >> np.uint32(13)); v = v * np.uint32(0xC2B2AE35)
    return v ^ (v >> np.uint32(16))

def x_matrix8(seed, m):
    # X [128, m] as float64 (exact E4M3 values), from the same generator as the kernel
    key = core.key_of(seed)
    kx = np.uint32(int(core._mix64_np(np.uint64(key ^ XSALT))) & M32)
    k = np.arange(128, dtype=np.uint32)[:, None]; j = np.arange(m, dtype=np.uint32)[None, :]
    with np.errstate(over="ignore"):
        v = _fmix32_np(kx ^ (((k << np.uint32(16)) | j) * np.uint32(0x9E3779B1)))
    sgn = np.where(v & np.uint32(0x80), -1.0, 1.0)
    e = (3 + ((v >> np.uint32(8)) & np.uint32(3))).astype(np.int64)
    mant = (v & np.uint32(7)).astype(np.float64)
    return sgn * np.ldexp(1.0 + mant / 8.0, e - 7)

def ref_offsets(table, seed, slots, rows=None):
    key = np.uint64(core.key_of(seed))
    g = slots.astype(np.uint64) if rows is None else rows.cpu().numpy()[slots].astype(np.uint64)
    with np.errstate(over="ignore"):
        h = core._mix64_np(key ^ (g * np.uint64(GOLD)))
    first = np.array(table.first0, dtype=np.int64)
    mi = np.searchsorted(first, g.astype(np.int64), side="right") - 1
    rb = np.array(table.rb, dtype=np.int64)[mi]
    u = ((h >> np.uint64(32)) % (rb.astype(np.uint64) // np.uint64(UNIT))).astype(np.int64)
    off = (g.astype(np.int64) - first[mi]) * rb + u * UNIT
    return mi, off

def ref_units8(table, seed, slots, rows=None, cbuf=None):
    # the 128 code bytes each slot reads (uint8 CUDA tensor [n, 128]), by core's row/offset derivation
    mi, off = ref_offsets(table, seed, slots, rows)
    B = torch.zeros((len(slots), 128), dtype=torch.uint8, device="cuda")
    if cbuf is not None:
        idx = torch.from_numpy((off & (cbuf.numel() - 1))[:, None] + np.arange(128)[None, :]).cuda()
        assert int(idx.min()) >= 0 and int(idx.max()) < cbuf.numel()
        return cbuf[idx]
    for m in np.unique(mi):
        sel = np.nonzero(mi == m)[0]
        t = table.tensors[m].view(-1)
        idx = torch.from_numpy(off[sel][:, None] + np.arange(128)[None, :]).cuda()
        assert int(idx.min()) >= 0 and int(idx.max()) < t.numel()
        B[torch.from_numpy(sel).cuda()] = t[idx]
    return B

BOUND8 = 2.0 ** -8      # pass criterion: |y_gpu - y_exact| <= BOUND8 * sum_k |w_k x_k| (README.md)
BOUND_FP32 = 2.0 ** -18  # informational: the FP32-accumulation bound of the BF16 round (two 16-product steps)

def check(ch, seed, dshift=0, verbose=True):
    slots, y = ch.dump(seed, dshift)
    err = ch.error()
    B = ref_units8(ch.table, seed, slots, ch.rows, ch.cbuf if ch.co else None)
    if ch.m == 0:
        ok = bool(torch.equal(y, B.float())) and err == 0
        st = dict(n_rows=len(slots), exact=ok, err=err)
    else:
        W = B.view(torch.float8_e4m3fn).double()
        X = torch.from_numpy(x_matrix8(seed, ch.m)).cuda()
        y64 = W @ X                                   # exact in float64 (products 8 significant bits, 32-bit range)
        sab = W.abs() @ X.abs()
        yg = y.double()
        d = (yg - y64).abs()
        fin = bool(torch.isfinite(yg).all())
        r = d / sab.clamp_min(1e-300)
        nbad = int((d > BOUND8 * sab).sum())
        rr = r.flatten()
        q = torch.quantile(rr[: min(rr.numel(), 1 << 24)].float(), torch.tensor([0.5, 0.99], device="cuda")).tolist()
        st = dict(n_rows=len(slots), n_vals=int(yg.numel()), finite=fin, n_out_of_bound=nbad, bound=BOUND8,
                  max_err_over_sumabs=float(rr.max()), med_err_over_sumabs=q[0], p99_err_over_sumabs=q[1],
                  frac_outside_fp32_bound=float((d > BOUND_FP32 * sab).double().mean()),
                  frac_exact=float((d == 0).double().mean()), err=err)
        ok = fin and nbad == 0 and err == 0
    if verbose:
        print(f"CHECK m={ch.m} v{ch.variant} co={int(ch.co)} st={ch.stages} seed={seed} dshift={dshift}: "
              f"{'PASS' if ok else 'FAIL'} {st}", flush=True)
    return ok, st

def sinkoff_stage(ch, seed=777, counts=(1, 5, 50), verbose=False):
    # bring-up of the sink-off (timing) path: 1, then 5, then 50 sink-off launches, each batch followed by a sync and
    # an error-flag check; returns False at the first nonzero flag (a device fault raises in the sync instead)
    s = seed
    for k in counts:
        for _ in range(k): s += 1; ch.launch(s)
        torch.cuda.synchronize()
        e = ch.error()
        if e:
            print(f"SINKOFF FAIL m={ch.m} v{ch.variant} co={int(ch.co)} st={ch.stages} after {k} launches: err={e}", flush=True)
            return False
    if verbose: print(f"SINKOFF m={ch.m} v{ch.variant} co={int(ch.co)} st={ch.stages} {ch.info()}: {sum(counts)} launches, flag 0", flush=True)
    return True

def determinism(ch, seed, dshift=0):
    _, y1 = ch.dump(seed, dshift); _, y2 = ch.dump(seed, dshift)
    same = bool(torch.equal(y1.view(torch.int32), y2.view(torch.int32)))
    print(f"DETERMINISM m={ch.m} v{ch.variant} co={int(ch.co)} seed={seed} dshift={dshift}: "
          f"{'IDENTICAL' if same else 'DIFFERENT'} ({y1.numel()} values, bitwise)", flush=True)
    return same

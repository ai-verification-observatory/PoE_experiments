# ridge: the near-ridge sparse challenge. Per challenged MLP row, gather one 64 B unit (32 BF16 weights
# w) at core's keyed offset, and compute y = w . X on the tensor cores (BF16 in, FP32 accumulation), X in BF16^{32 x m}
# derived from the nonce. No response hash (out of scope since the 14:40 scope change): y goes to a zero-traffic sink, a
# store guarded by a runtime kernel argument that is 0 during timing (check mode sets it and writes y for a row subset).
#
# Rows and offsets: exactly core's derivation (core.py): key = mix64(seed + GOLD), h_g = mix64(key ^ g*GOLD),
# unit u = (h_g >> 32) mod (row_bytes / 64), so m = 0 reads the same units as core.Challenge(U=64).
# X: X[k][j] = xbits(kx, k, j), kx = low 32 bits of mix64(key ^ XSALT); |x| in [2^-4, 1), random sign and mantissa.
#
# Kernel (CUDA C++, sm_90a, mma.sync.m16n8k16 BF16 -> FP32):
#   persistent grid (CTAs per SM x 132), 8 warps per CTA, tiles of BM consecutive slots in address order, CTAs stride
#   over tiles; a STAGES-deep cp.async ring in shared memory holds the gathered units (64 B per row, chunk-swizzled so
#   that ldmatrix is conflict-free); warp w owns columns [w*m/8, (w+1)*m/8) of X, held in registers as MMA B fragments
#   for the whole kernel (no HBM or smem traffic for X); per 16-row m-tile each warp loads the A fragments with two
#   ldmatrix.x4 and issues 2 MMAs (k = 0..15, 16..31) per 8-column n-tile.
#   CO (compute-only): same code, but each unit is read from a small L2-resident buffer at (offset in matrix) & cmask.
#   m = 0 (read-only): same gather pipeline, no MMA.
import os, sys, math, hashlib
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import core

BUILD = f"{HERE}/build/ridge"
M32, M64 = core.M32, core.M64
GOLD = core.GOLD
XSALT = 0x5851F42D4C957F2D
MS = (0, 128, 256, 384, 512, 640, 768, 1024)
MS_WS = (0, 16, 32, 64, 96, 128, 256, 384, 512, 640, 768, 1024)
UNIT = 64

CUDA_SRC = r"""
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
// BF16 bits of X[k][j]: random sign and 7-bit mantissa, exponent 123..126 (|x| in [2^-4, 1))
__device__ __forceinline__ u32 xbits(u32 kx, u32 k, u32 j) {
  const u32 v = fmix32(kx ^ (((k << 16) | j) * 0x9E3779B1u));
  return (v & 0x807Fu) | ((123u + ((v >> 8) & 3u)) << 7);
}
__device__ __forceinline__ int find_mat(const u32* __restrict__ first, int M, u32 g) {
  int lo = 0, hi = M;
  while (hi - lo > 1) { int mid = (lo + hi) >> 1; if (__ldg(first + mid) <= g) lo = mid; else hi = mid; }
  return lo;
}
__device__ __forceinline__ void cp16(u32 dst, const void* src, u64 pol) {
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "l"(pol) : "memory");
}
__device__ __forceinline__ void commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void wait_pending(int n) {   // at most n most recent groups still pending (n uniform)
  switch (n) {
    case 0: asm volatile("cp.async.wait_group 0;\n" ::: "memory"); break;
    case 1: asm volatile("cp.async.wait_group 1;\n" ::: "memory"); break;
    case 2: asm volatile("cp.async.wait_group 2;\n" ::: "memory"); break;
    case 3: asm volatile("cp.async.wait_group 3;\n" ::: "memory"); break;
    case 4: asm volatile("cp.async.wait_group 4;\n" ::: "memory"); break;
    case 5: asm volatile("cp.async.wait_group 5;\n" ::: "memory"); break;
    case 6: asm volatile("cp.async.wait_group 6;\n" ::: "memory"); break;
    case 7: asm volatile("cp.async.wait_group 7;\n" ::: "memory"); break;
    case 8: asm volatile("cp.async.wait_group 8;\n" ::: "memory"); break;
    case 9: asm volatile("cp.async.wait_group 9;\n" ::: "memory"); break;
    case 10: asm volatile("cp.async.wait_group 10;\n" ::: "memory"); break;
    default: asm volatile("cp.async.wait_group 0;\n" ::: "memory"); break;
  }
}
__device__ __forceinline__ void ldsm_x4(u32 (&a)[4], u32 addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(addr) : "memory");
}
__device__ __forceinline__ void mma16816(float (&d)[4], const u32 (&a)[4], u32 b0, u32 b1, const float (&c)[4]) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
               "{%10,%11,%12,%13};\n"
               : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
                 "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

// MC = m (columns of X), BM = rows per tile, CO = compute-only (units from the small L2-resident buffer)
template <int MC, int BM, bool CO>
__global__ void __launch_bounds__(256) ridge_kernel(const Mat* __restrict__ tab, const u32* __restrict__ first, int M,
    const u32* __restrict__ rows, u32 nslots, u64 key, u32 kx, int stages, u64 cbase, u64 cmask,
    float* __restrict__ yout, int dump, u32 dshift, u32* err) {
  constexpr int NW = 8, NT = MC / (8 * NW);       // 8-column n-tiles per warp
  constexpr int CPT = BM / 64, TPR = 4 / CPT;     // 16 B chunks per loader thread; loader threads per row
  extern __shared__ __align__(128) unsigned char smem[];
  const u32 sbase = (u32)__cvta_generic_to_shared(smem);
  const u32 tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const u32 lr = tid / TPR, lc0 = (tid % TPR) * CPT;          // loader: row in tile, first chunk
  const u32 ntiles = (nslots + BM - 1) / BM;
  const u32 dmask = (1u << dshift) - 1u;
  u64 pol; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
  int m = -1; u32 mf = 0, mn = 0, mrb = 0; u64 mb = 0;

  // this warp's columns of X as B fragments (k = 2t, 2t+1 | 2t+8, 2t+9 for k-step 0, +16 for k-step 1; n = lane/4)
  u32 bf[NT > 0 ? NT : 1][4];
  #pragma unroll
  for (int nt = 0; nt < NT; nt++) {
    const u32 j = (warp * NT + nt) * 8 + (lane >> 2), t = lane & 3;
    #pragma unroll
    for (int ks = 0; ks < 2; ks++) {
      const u32 k0 = 16 * ks + 2 * t;
      bf[nt][2 * ks] = xbits(kx, k0, j) | (xbits(kx, k0 + 1, j) << 16);
      bf[nt][2 * ks + 1] = xbits(kx, k0 + 8, j) | (xbits(kx, k0 + 9, j) << 16);
    }
  }

  auto issue = [&](u32 tile, int st) {
    if (tile < ntiles) {
      const u32 s = tile * BM + lr;
      if (s < nslots) {
        const u32 g = rows ? __ldg(rows + s) : s;
        if (m < 0 || g >= mn || g < mf) {
          m = find_mat(first, M, g);
          const Mat t = tab[m]; mb = t.base; mrb = t.rb; mf = t.first; mn = __ldg(first + m + 1);
        }
        const u64 h = mix64(key ^ ((u64)g * GOLD));
        const u32 u = (u32)(h >> 32) % (mrb / 64u);
        const u64 off = (u64)(g - mf) * mrb + (u64)u * 64u;
        const bool bad = (m < 0) | (m >= M) | (g < mf) | (g >= mn) | (u * 64u + 64u > mrb) | (mf != __ldg(first + m));
        if (bad) atomicOr(err, 1u);
        else {
          const char* src = CO ? (const char*)(cbase + (off & cmask)) : (const char*)(mb + off);
          #pragma unroll
          for (int c = 0; c < CPT; c++) {
            const u32 cc = lc0 + c, p = cc ^ ((lr >> 1) & 3u);
            cp16(sbase + (u32)st * (BM * 64) + lr * 64 + p * 16, src + cc * 16, pol);
          }
        }
      }
    }
    commit();
  };

  for (int s = 0; s < stages - 1; s++) issue(blockIdx.x + (u32)s * gridDim.x, s);
  int it = 0;
  for (u32 tile = blockIdx.x; tile < ntiles; tile += gridDim.x, it++) {
    wait_pending(stages - 2);
    __syncthreads();                     // tile `it` has landed for every thread; stage (it-1) % stages is free
    issue(tile + (u32)(stages - 1) * gridDim.x, (it + stages - 1) % stages);
    const u32 abase = sbase + (u32)(it % stages) * (BM * 64);
    if (NT > 0) {
      #pragma unroll 1
      for (int mt = 0; mt < BM / 16; mt++) {
        const u32 q = lane >> 3, R = mt * 16 + (q & 1) * 8 + (lane & 7);
        u32 a0[4], a1[4];
        ldsm_x4(a0, abase + R * 64 + (((0u + (q >> 1)) ^ ((R >> 1) & 3u)) * 16));
        ldsm_x4(a1, abase + R * 64 + (((2u + (q >> 1)) ^ ((R >> 1) & 3u)) * 16));
        constexpr int NG = (NT % 4 == 0) ? 4 : 2;      // n-tiles per group: k-step 0 for the group, then k-step 1
        #pragma unroll
        for (int g0 = 0; g0 < NT; g0 += NG) {
          const float z[4] = {0.f, 0.f, 0.f, 0.f};
          float d[NG][4];
          #pragma unroll
          for (int i = 0; i < NG; i++) mma16816(d[i], a0, bf[g0 + i][0], bf[g0 + i][1], z);
          #pragma unroll
          for (int i = 0; i < NG; i++) mma16816(d[i], a1, bf[g0 + i][2], bf[g0 + i][3], d[i]);
          if (dump) {                      // sink: off (dump = 0) during timing
            const u32 r0 = mt * 16 + (lane >> 2);
            #pragma unroll
            for (int i = 0; i < NG; i++) {
              const u32 col = (warp * NT + g0 + i) * 8 + 2 * (lane & 3);
              #pragma unroll
              for (int hh = 0; hh < 2; hh++) {
                const u32 s = tile * BM + r0 + 8 * hh;
                if (s < nslots && (s & dmask) == 0) {
                  float* yp = yout + (u64)(s >> dshift) * MC + col;
                  yp[0] = d[i][2 * hh]; yp[1] = d[i][2 * hh + 1];
                }
              }
            }
          }
        }
      }
    } else if (dump) {                     // m = 0: the sink copies the gathered units
      for (u32 i = tid; i < BM * 32; i += 256) {
        const u32 r = i >> 5, k = i & 31, s = tile * BM + r;
        if (s < nslots && (s & dmask) == 0) {
          const u32 p = (k >> 3) ^ ((r >> 1) & 3u);
          const unsigned short b = *(const unsigned short*)(smem + (it % stages) * (BM * 64) + r * 64 + p * 16 + (k & 7) * 2);
          yout[(u64)(s >> dshift) * 32 + k] = __uint_as_float(((u32)b) << 16);
        }
      }
    }
  }
  asm volatile("cp.async.wait_all;\n" ::: "memory");
}


// ---------------------------------------------------------------------------------------------- wgmma variant
// 2 warpgroups per CTA, BM = 128: warpgroup k takes tile rows [64k, 64k + 64), warp w its 16 rows; A (the gathered units)
// from registers (ldmatrix, same fragment layout as mma.m16n8k16), B = X from shared memory (K-major, no swizzle: core
// matrix (n-group ng, k-chunk kc) of 8 columns x 8 k at byte ng*512 + kc*128, row r = column 8ng + r), m64n128k16 per
// instruction, two k-steps per 128-column chunk, one accumulator set reused across chunks.
__device__ __forceinline__ u64 gdesc(u32 saddr, u32 lbo, u32 sbo) {
  return (u64)((saddr >> 4) & 0x3FFFu) | ((u64)((lbo >> 4) & 0x3FFFu) << 16) | ((u64)((sbo >> 4) & 0x3FFFu) << 32);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
__device__ __forceinline__ void wg_mma128(float (&d)[64], const u32 (&a)[4], u64 desc, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %68, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %69, p, 1, 1, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(scale_d), "l"(desc) : "memory");
}

template <int MC, bool CO>
__global__ void __launch_bounds__(256) ridge_wg_kernel(const Mat* __restrict__ tab, const u32* __restrict__ first, int M,
    const u32* __restrict__ rows, u32 nslots, u64 key, u32 kx, int stages, u64 cbase, u64 cmask,
    float* __restrict__ yout, int dump, u32 dshift, u32* err) {
  constexpr int BM = 128, NC = MC / 128, CPT = 2, TPR = 2;
  constexpr u32 XB = MC * 64;                     // bytes of X in shared memory
  extern __shared__ __align__(1024) unsigned char smem[];
  const u32 xbase = (u32)__cvta_generic_to_shared(smem), sbase = xbase + XB;
  const u32 tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const u32 lr = tid / TPR, lc0 = (tid % TPR) * CPT;
  const u32 ntiles = (nslots + BM - 1) / BM;
  const u32 dmask = (1u << dshift) - 1u;
  u64 pol; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
  int m = -1; u32 mf = 0, mn = 0, mrb = 0; u64 mb = 0;

  // X -> shared memory (16-byte row q: n-group q/32, k-chunk (q/8)%4, column 8*(q/32) + q%8)
  for (u32 q = tid; q < (u32)MC * 4u; q += 256) {
    const u32 ng = q >> 5, kc = (q >> 3) & 3u, j = 8u * ng + (q & 7u), k0 = 8u * kc;
    uint4 v;
    v.x = xbits(kx, k0, j) | (xbits(kx, k0 + 1, j) << 16); v.y = xbits(kx, k0 + 2, j) | (xbits(kx, k0 + 3, j) << 16);
    v.z = xbits(kx, k0 + 4, j) | (xbits(kx, k0 + 5, j) << 16); v.w = xbits(kx, k0 + 6, j) | (xbits(kx, k0 + 7, j) << 16);
    *(uint4*)(smem + ng * 512u + kc * 128u + (q & 7u) * 16u) = v;
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();

  auto issue = [&](u32 tile, int st) {
    if (tile < ntiles) {
      const u32 s = tile * BM + lr;
      if (s < nslots) {
        const u32 g = rows ? __ldg(rows + s) : s;
        if (m < 0 || g >= mn || g < mf) {
          m = find_mat(first, M, g);
          const Mat t = tab[m]; mb = t.base; mrb = t.rb; mf = t.first; mn = __ldg(first + m + 1);
        }
        const u64 h = mix64(key ^ ((u64)g * GOLD));
        const u32 u = (u32)(h >> 32) % (mrb / 64u);
        const u64 off = (u64)(g - mf) * mrb + (u64)u * 64u;
        const bool bad = (m < 0) | (m >= M) | (g < mf) | (g >= mn) | (u * 64u + 64u > mrb) | (mf != __ldg(first + m));
        if (bad) atomicOr(err, 1u);
        else {
          const char* src = CO ? (const char*)(cbase + (off & cmask)) : (const char*)(mb + off);
          #pragma unroll
          for (int c = 0; c < CPT; c++) {
            const u32 cc = lc0 + c, p = cc ^ ((lr >> 1) & 3u);
            cp16(sbase + (u32)st * (BM * 64) + lr * 64 + p * 16, src + cc * 16, pol);
          }
        }
      }
    }
    commit();
  };

  float acc[64];
  #pragma unroll
  for (int i = 0; i < 64; i++) acc[i] = 0.f;
  const u32 wrow = (warp >> 2) * 64 + (warp & 3) * 16;
  for (int s = 0; s < stages - 1; s++) issue(blockIdx.x + (u32)s * gridDim.x, s);
  int it = 0;
  for (u32 tile = blockIdx.x; tile < ntiles; tile += gridDim.x, it++) {
    wait_pending(stages - 2);
    __syncthreads();
    issue(tile + (u32)(stages - 1) * gridDim.x, (it + stages - 1) % stages);
    const u32 abase = sbase + (u32)(it % stages) * (BM * 64);
    const u32 q = lane >> 3, R = wrow + (q & 1) * 8 + (lane & 7);
    u32 a0[4], a1[4];
    ldsm_x4(a0, abase + R * 64 + (((0u + (q >> 1)) ^ ((R >> 1) & 3u)) * 16));
    ldsm_x4(a1, abase + R * 64 + (((2u + (q >> 1)) ^ ((R >> 1) & 3u)) * 16));
    wg_fence();
    #pragma unroll
    for (int nc = 0; nc < NC; nc++) {
      const u32 xb = xbase + (u32)nc * (16u * 512u);
      wg_mma128(acc, a0, gdesc(xb, 128u, 512u), 0);          // k 0..15: k-chunks 0, 1
      wg_mma128(acc, a1, gdesc(xb + 256u, 128u, 512u), 1);   // k 16..31: k-chunks 2, 3
      if (dump) {                                            // sink: off (dump = 0) during timing
        wg_commit(); wg_wait0();
        const u32 r0 = wrow + (lane >> 2);
        #pragma unroll
        for (int i = 0; i < 16; i++) {
          const u32 col = nc * 128 + 8 * i + 2 * (lane & 3);
          #pragma unroll
          for (int hh = 0; hh < 2; hh++) {
            const u32 s = tile * BM + r0 + 8 * hh;
            if (s < nslots && (s & dmask) == 0) {
              float* yp = yout + (u64)(s >> dshift) * MC + col;
              yp[0] = acc[4 * i + 2 * hh]; yp[1] = acc[4 * i + 2 * hh + 1];
            }
          }
        }
        wg_fence();
      }
    }
    wg_commit();
    wg_wait0();                // this tile's MMAs have consumed a0/a1 before the registers are reused
  }
  asm volatile("cp.async.wait_all;\n" ::: "memory");
}


// ------------------------------------------------------------------------------------- warp-specialised variant (ws)
// CTA = 8 consumer warps (2 warpgroups, 64 tile rows each, wgmma) + 1 producer warp (warp 8). Per stage s of the ring:
// full[s] (32 producer-lane arrivals, triggered by cp.async completion: cp.async.mbarrier.arrive.noinc) and empty[s]
// (8 consumer-warp arrivals after their ldmatrix). No CTA-wide barrier after the prologue, no wgmma wait_group 0 per
// tile (A fragments double-buffered in registers, wait_group 1). Producer: lane l hashes row l of each 32-row round,
// then 4 cp.async instructions, each covering 8 rows x 64 B (4 lanes per row, row address by shuffle).
// Waits are guarded by a 0.5 s globaltimer timeout that sets err |= 4 and leaves the loop (never traps).
__device__ __forceinline__ void wg_mma_n16(float (&d)[8], const u32 (&a)[4], u64 desc, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %12, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %13, p, 1, 1, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(scale_d), "l"(desc) : "memory");
}
__device__ __forceinline__ void wg_mma_n32(float (&d)[16], const u32 (&a)[4], u64 desc, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %20, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %21, p, 1, 1, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(scale_d), "l"(desc) : "memory");
}
__device__ __forceinline__ void wg_mma_n64(float (&d)[32], const u32 (&a)[4], u64 desc, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %36, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %37, p, 1, 1, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(scale_d), "l"(desc) : "memory");
}
__device__ __forceinline__ void wg_mma_n96(float (&d)[48], const u32 (&a)[4], u64 desc, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %52, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, {%48, %49, %50, %51}, %53, p, 1, 1, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(scale_d), "l"(desc) : "memory");
}
__device__ __forceinline__ void wg_mma_n128(float (&d)[64], const u32 (&a)[4], u64 desc, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %68, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %69, p, 1, 1, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(scale_d), "l"(desc) : "memory");
}

template <int N> __device__ __forceinline__ void wg_mma_n(float (&d)[N / 2], const u32 (&a)[4], u64 desc, int sc) {
  if constexpr (N == 16) wg_mma_n16(d, a, desc, sc);
  else if constexpr (N == 32) wg_mma_n32(d, a, desc, sc);
  else if constexpr (N == 64) wg_mma_n64(d, a, desc, sc);
  else if constexpr (N == 96) wg_mma_n96(d, a, desc, sc);
  else wg_mma_n128(d, a, desc, sc);
}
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


// A from shared memory (descriptor) variant helpers: wgmma m64nNk16 with both operands in smem (K-major, no swizzle)
__device__ __forceinline__ void wgs_mma_n16(float (&d)[8], u64 da, u64 db, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, p, 1, 1, 0, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
               : "l"(da), "l"(db), "r"(scale_d) : "memory");
}
__device__ __forceinline__ void wgs_mma_n32(float (&d)[16], u64 da, u64 db, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, %16, %17, p, 1, 1, 0, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
               : "l"(da), "l"(db), "r"(scale_d) : "memory");
}
__device__ __forceinline__ void wgs_mma_n64(float (&d)[32], u64 da, u64 db, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1, 0, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
               : "l"(da), "l"(db), "r"(scale_d) : "memory");
}
__device__ __forceinline__ void wgs_mma_n96(float (&d)[48], u64 da, u64 db, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %50, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, %48, %49, p, 1, 1, 0, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
               : "l"(da), "l"(db), "r"(scale_d) : "memory");
}
__device__ __forceinline__ void wgs_mma_n128(float (&d)[64], u64 da, u64 db, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
               : "l"(da), "l"(db), "r"(scale_d) : "memory");
}

template <int N> __device__ __forceinline__ void wgs_mma_n(float (&d)[N / 2], u64 da, u64 db, int sc) {
  if constexpr (N == 16) wgs_mma_n16(d, da, db, sc);
  else if constexpr (N == 32) wgs_mma_n32(d, da, db, sc);
  else if constexpr (N == 64) wgs_mma_n64(d, da, db, sc);
  else if constexpr (N == 96) wgs_mma_n96(d, da, db, sc);
  else wgs_mma_n128(d, da, db, sc);
}
__device__ __forceinline__ void wg_wait_n(int n) {     // wgmma.wait_group with a uniform runtime depth (0..6)
  switch (n) {
    case 0: asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); break;
    case 1: asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); break;
    case 2: asm volatile("wgmma.wait_group.sync.aligned 2;\n" ::: "memory"); break;
    case 3: asm volatile("wgmma.wait_group.sync.aligned 3;\n" ::: "memory"); break;
    case 4: asm volatile("wgmma.wait_group.sync.aligned 4;\n" ::: "memory"); break;
    case 5: asm volatile("wgmma.wait_group.sync.aligned 5;\n" ::: "memory"); break;
    default: asm volatile("wgmma.wait_group.sync.aligned 6;\n" ::: "memory"); break;
  }
}

template <int MC, bool CO, int NIMAX, int MINB, int NPW, bool ASM, int BMT = 128, int ABUF = 2>
__global__ void __launch_bounds__(256 + 32 * NPW, MINB) ridge_ws_kernel(const Mat* __restrict__ tab, const u32* __restrict__ first,
    int M, const u32* __restrict__ rows, u32 nslots, u64 key, u32 kx, int stages, u64 cbase, u64 cmask,
    float* __restrict__ yout, int dump, u32 dshift, u32* err) {
  constexpr int BM = BMT, MB = BMT / 128;           // rows per tile; 64-row blocks per consumer warpgroup and tile
  static_assert(BMT == 128 || ((BMT == 256 || BMT == 512) && !ASM), "ridge_ws: BM 256/512 only with register A");
  // wgmma N per instruction: NIMAX if it divides m, else m itself (16, 32, 96); NC chunks
  constexpr int NI = MC == 0 ? 16 : (MC % NIMAX == 0 ? NIMAX : MC), NC = MC > 0 ? MC / NI : 0;
  static_assert(MC == 0 || (NI <= 128 && MC % NI == 0), "ridge_ws: m must be a multiple of the wgmma width");
  constexpr u32 XB = MC * 64;
  extern __shared__ __align__(1024) unsigned char smem[];
  const u32 xbase = (u32)__cvta_generic_to_shared(smem), sbase = xbase + XB;
  const u32 bbase = sbase + (u32)stages * (BM * 64);            // full[0..S), then empty[0..S), 8 B each
  const u32 tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const u32 ntiles = (nslots + BM - 1) / BM;
  const u32 dmask = (1u << dshift) - 1u;

  for (u32 q = tid; q < (u32)MC * 4u; q += blockDim.x) {        // X -> shared memory (layout as in ridge_wg_kernel)
    const u32 ng = q >> 5, kc = (q >> 3) & 3u, j = 8u * ng + (q & 7u), k0 = 8u * kc;
    uint4 v;
    v.x = xbits(kx, k0, j) | (xbits(kx, k0 + 1, j) << 16); v.y = xbits(kx, k0 + 2, j) | (xbits(kx, k0 + 3, j) << 16);
    v.z = xbits(kx, k0 + 4, j) | (xbits(kx, k0 + 5, j) << 16); v.w = xbits(kx, k0 + 6, j) | (xbits(kx, k0 + 7, j) << 16);
    *(uint4*)(smem + ng * 512u + kc * 128u + (q & 7u) * 16u) = v;
  }
  if (tid == 0) {
    for (int s = 0; s < stages; s++) { mbar_init(bbase + 8u * s, 32u * NPW); mbar_init(bbase + 8u * (stages + s), 8u); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();

  if (warp >= 8) {                                   // ---------------- producer warps (NPW)
    constexpr int RPW = BM / 32 / NPW;                // 32-row rounds per producer warp and tile
    const u32 pw = warp - 8;
    u64 pol; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
    int m = -1; u32 mf = 0, mn = 0, mrb = 0, nu = 1, magic = 0; u64 mb = 0;
    auto setmat = [&](u32 g) {
      m = find_mat(first, M, g);
      const Mat t = tab[m]; mb = t.base; mrb = t.rb; mf = t.first; mn = __ldg(first + m + 1);
      nu = mrb / 64u; magic = 0xFFFFFFFFu / nu;      // exact x mod nu below: q = umulhi(x, magic) is q or q - 1
    };
    int it = 0;
    for (u32 tile = blockIdx.x; tile < ntiles; tile += gridDim.x, it++) {
      const int s = it % stages; const u32 k = (u32)(it / stages);
      if (!mbar_wait(bbase + 8u * (stages + s), (k & 1u) ^ 1u, err)) break;
      const u32 sb = sbase + (u32)s * (BM * 64);
      // full mode: if the whole tile lies in the cached matrix (or in the next one), one lookup per tile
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
          const u64 off = (u64)(g - mf) * mrb + (u64)u * 64u;
          const bool bad = (m < 0) | (m >= M) | (g < mf) | (g >= mn) | (u * 64u + 64u > mrb) | (mf != __ldg(first + m));
          if (bad) atomicOr(err, 1u);
          else src[i] = CO ? (cbase + (off & cmask)) : (mb + off);
        }
      }
      #pragma unroll
      for (int i = 0; i < RPW; i++) {
        const u32 rd = pw + NPW * i;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
          // register-A layout: lane -> (row lane/4, chunk lane%4), rows at 64 B, chunks XOR-swizzled;
          // smem-A layout (core matrices): lane -> (row lane%8, chunk lane/8), so that each quarter-warp writes one
          // contiguous 128 B core-matrix column (no bank conflict on the cp.async smem writes)
          const u32 ri = ASM ? (lane & 7u) : (lane >> 2), c = ASM ? (lane >> 3) : (lane & 3u);
          const u64 sl = __shfl_sync(0xffffffffu, src[i], 8 * j + ri);
          const u32 r = rd * 32 + 8 * j + ri, p = c ^ ((r >> 1) & 3u);
          const u32 dst = ASM ? sb + (r >> 3) * 512u + c * 128u + (r & 7u) * 16u : sb + r * 64 + p * 16;
          if (sl) cp16(dst, (const void*)(sl + 16u * c), pol);
        }
      }
      cp_mbar_arrive(bbase + 8u * s);
    }
    asm volatile("cp.async.wait_all;\n" ::: "memory");
    return;
  }
  // ---------------- consumer warps 0..7 (warpgroup cw = warp / 4 takes tile rows [64 cw, 64 cw + 64))
  const u32 wrow = (warp >> 2) * 64 + (warp & 3) * 16;
  if constexpr (ASM) {
    // A from shared memory: the stage of tile j is released (empty arrive) once tile j's wgmma group has completed,
    // i.e. after wait_group(D) at tile j + D; D = stages / 2 groups in flight, stages - D loads in flight
    const int D = MC > 0 ? max(1, stages / 2) : 0;
    float acc[NI / 2];
    #pragma unroll
    for (int i = 0; i < NI / 2; i++) acc[i] = 0.f;
    const u32 cw = warp >> 2;
    int it = 0;
    for (u32 tile = blockIdx.x; tile < ntiles; tile += gridDim.x, it++) {
      const int s = it % stages; const u32 k = (u32)(it / stages);
      if (!mbar_wait(bbase + 8u * s, k & 1u, err)) break;
      const u32 abase = sbase + (u32)s * (BM * 64);
      if constexpr (MC > 0) {
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");   // cp.async (generic) -> wgmma (async proxy)
        wg_fence();
        const u32 ab = abase + cw * 4096u;                                 // this warpgroup's 64 rows (8 core-matrix rows)
        #pragma unroll
        for (int nc = 0; nc < NC; nc++) {
          const u32 xb = xbase + (u32)nc * ((u32)NI / 8u * 512u);
          wgs_mma_n<NI>(acc, gdesc(ab, 128u, 512u), gdesc(xb, 128u, 512u), 0);
          wgs_mma_n<NI>(acc, gdesc(ab + 256u, 128u, 512u), gdesc(xb + 256u, 128u, 512u), 1);
          if (dump) {
            wg_commit(); wg_wait0();
            const u32 r0 = wrow + (lane >> 2);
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
        wg_commit();
        wg_wait_n(D);                       // tile it - D's group is complete: release its stage
        __syncwarp();
        if (it >= D && lane == 0) mbar_arrive(bbase + 8u * (stages + (it - D) % stages));
      } else {
        if (dump) {
          for (u32 i = lane; i < 16 * 32; i += 32) {
            const u32 r = wrow + (i >> 5), kk = i & 31, sl = tile * BM + r;
            if (sl < nslots && (sl & dmask) == 0) {
              const unsigned short b = *(const unsigned short*)(smem + XB + (u32)s * (BM * 64) + (r >> 3) * 512u
                                                               + (kk >> 3) * 128u + (r & 7u) * 16u + (kk & 7) * 2);
              yout[(u64)(sl >> dshift) * 32 + kk] = __uint_as_float(((u32)b) << 16);
            }
          }
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(bbase + 8u * (stages + s));
      }
    }
    if constexpr (MC > 0) wg_wait0();
    return;
  }
  float acc[NI / 2];
  #pragma unroll
  for (int i = 0; i < NI / 2; i++) acc[i] = 0.f;
  u32 A0[MB][2][4], A1[MB][2][4];
  const u32 wbase = (warp >> 2) * (64 * MB) + (warp & 3) * 16;   // block b of this warp: rows wbase + 64 b .. + 15
  auto step = [&](u32 tile, int it, u32 (&a)[MB][2][4]) -> bool {
    const int s = it % stages; const u32 k = (u32)(it / stages);
    if (!mbar_wait(bbase + 8u * s, k & 1u, err)) return false;
    const u32 abase = sbase + (u32)s * (BM * 64);
    #pragma unroll
    for (int b = 0; b < MB; b++) {
      const u32 wr = wbase + 64 * b;
      if constexpr (MC > 0) {
        const u32 q = lane >> 3, R = wr + (q & 1) * 8 + (lane & 7);
        ldsm_x4(a[b][0], abase + R * 64 + (((0u + (q >> 1)) ^ ((R >> 1) & 3u)) * 16));
        ldsm_x4(a[b][1], abase + R * 64 + (((2u + (q >> 1)) ^ ((R >> 1) & 3u)) * 16));
      } else if (dump) {                   // m = 0: the sink copies this warp's 16 gathered units of block b
        for (u32 i = lane; i < 16 * 32; i += 32) {
          const u32 r = wr + (i >> 5), kk = i & 31, sl = tile * BM + r;
          if (sl < nslots && (sl & dmask) == 0) {
            const u32 p = (kk >> 3) ^ ((r >> 1) & 3u);
            const unsigned short bb = *(const unsigned short*)(smem + XB + (u32)s * (BM * 64) + r * 64 + p * 16 + (kk & 7) * 2);
            yout[(u64)(sl >> dshift) * 32 + kk] = __uint_as_float(((u32)bb) << 16);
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
          const u32 xb = xbase + (u32)nc * ((u32)NI / 8u * 512u);
          wg_mma_n<NI>(acc, a[b][0], gdesc(xb, 128u, 512u), 0);
          wg_mma_n<NI>(acc, a[b][1], gdesc(xb + 256u, 128u, 512u), 1);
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
      if constexpr (ABUF == 2) wg_wait1();  // the previous tile's group is done: its A buffer may be reloaded
      else wg_wait0();                      // single A buffer: this tile's group is done before the next ldmatrix
    }
    return true;
  };
  int it = 0;
  for (u32 tile = blockIdx.x; tile < ntiles;) {
    if (!step(tile, it, A0)) break;
    tile += gridDim.x; it++;
    if (tile >= ntiles) break;
    if (!step(tile, it, ABUF == 2 ? A1 : A0)) break;
    tile += gridDim.x; it++;
  }
  if constexpr (MC > 0) wg_wait0();
}

typedef void (*KFn)(const Mat*, const u32*, int, const u32*, u32, u64, u32, int, u64, u64, float*, int, u32, u32*);

template <bool CO, int NIMAX, int MINB, int NPW, bool ASM = false, int BMT = 128, int ABUF = 2> KFn pick_ws(int mc) {
  switch (mc) {
    case 0: return ridge_ws_kernel<0, CO, NIMAX, MINB, NPW, ASM, BMT, ABUF>;       case 16: return ridge_ws_kernel<16, CO, NIMAX, MINB, NPW, ASM, BMT, ABUF>;
    case 32: return ridge_ws_kernel<32, CO, NIMAX, MINB, NPW, ASM, BMT, ABUF>;     case 64: return ridge_ws_kernel<64, CO, NIMAX, MINB, NPW, ASM, BMT, ABUF>;
    case 96: return ridge_ws_kernel<96, CO, NIMAX, MINB, NPW, ASM, BMT, ABUF>;
    case 128: return ridge_ws_kernel<128, CO, NIMAX, MINB, NPW, ASM, BMT, ABUF>;   case 256: return ridge_ws_kernel<256, CO, NIMAX, MINB, NPW, ASM, BMT, ABUF>;
    case 384: return ridge_ws_kernel<384, CO, NIMAX, MINB, NPW, ASM, BMT, ABUF>;   case 512: return ridge_ws_kernel<512, CO, NIMAX, MINB, NPW, ASM, BMT, ABUF>;
    case 640: return ridge_ws_kernel<640, CO, NIMAX, MINB, NPW, ASM, BMT, ABUF>;   case 768: return ridge_ws_kernel<768, CO, NIMAX, MINB, NPW, ASM, BMT, ABUF>;
    case 1024: return ridge_ws_kernel<1024, CO, NIMAX, MINB, NPW, ASM, BMT, ABUF>;
    default: return nullptr;
  }
}
template <bool CO, int NIMAX, int MINB, int NPW, bool ASM> KFn pick_ws_small(int mc) {   // m <= 256 only (register cap)
  switch (mc) {
    case 0: return ridge_ws_kernel<0, CO, NIMAX, MINB, NPW, ASM>;     case 16: return ridge_ws_kernel<16, CO, NIMAX, MINB, NPW, ASM>;
    case 32: return ridge_ws_kernel<32, CO, NIMAX, MINB, NPW, ASM>;   case 64: return ridge_ws_kernel<64, CO, NIMAX, MINB, NPW, ASM>;
    case 128: return ridge_ws_kernel<128, CO, NIMAX, MINB, NPW, ASM>;   case 256: return ridge_ws_kernel<256, CO, NIMAX, MINB, NPW, ASM>;
    default: return nullptr;                                            // (m = 96: its 96-wide accumulator does not fit)
  }
}
template <bool CO> KFn pick_wg(int mc) {
  switch (mc) {
    case 128: return ridge_wg_kernel<128, CO>; case 256: return ridge_wg_kernel<256, CO>;
    case 384: return ridge_wg_kernel<384, CO>; case 512: return ridge_wg_kernel<512, CO>;
    case 640: return ridge_wg_kernel<640, CO>; case 768: return ridge_wg_kernel<768, CO>;
    case 1024: return ridge_wg_kernel<1024, CO>;
    default: return nullptr;
  }
}
template <int BM, bool CO> KFn pick_m(int mc) {
  switch (mc) {
    case 0: return ridge_kernel<0, BM, CO>;     case 128: return ridge_kernel<128, BM, CO>;
    case 256: return ridge_kernel<256, BM, CO>; case 384: return ridge_kernel<384, BM, CO>;
    case 512: return ridge_kernel<512, BM, CO>; case 640: return ridge_kernel<640, BM, CO>;
    case 768: return ridge_kernel<768, BM, CO>; case 1024: return ridge_kernel<1024, BM, CO>;
    default: return nullptr;
  }
}

struct Cfg { KFn fn; const Mat* tab; const u32* first; int M; const u32* rows; u32 nslots; int stages; u64 cbase, cmask;
             u32* err; int grid, smem, nthr; };
static std::vector<Cfg> cfgs;

int64_t make_cfg(int64_t mc, int64_t BM, int64_t co, int64_t tab, int64_t first, int64_t M, int64_t rows,
                 int64_t nslots, int64_t stages, int64_t cbase, int64_t cmask, int64_t err, int64_t ctas_per_sm,
                 int64_t grid_max, int64_t wg) {
  KFn fn = nullptr;
  // warp-specialised, N 64 per wgmma: wg 3 = 1 producer warp, 2 CTAs/SM bound; 4 = 2 producer warps, 2/SM; 5 = 4 producer warps, 1/SM
  if (wg == 3) { if (BM == 128) fn = co ? pick_ws<true, 64, 2, 1>((int)mc) : pick_ws<false, 64, 2, 1>((int)mc); }
  else if (wg == 4) { if (BM == 128) fn = co ? pick_ws<true, 64, 2, 2>((int)mc) : pick_ws<false, 64, 2, 2>((int)mc); }
  else if (wg == 5) { if (BM == 128) fn = co ? pick_ws<true, 64, 1, 4>((int)mc) : pick_ws<false, 64, 1, 4>((int)mc); }
  // A from shared memory: 6 = 4 producer warps (384 threads), 7 = 2 producer warps (320 threads); N 64 per wgmma
  else if (wg == 6) { if (BM == 128) fn = co ? pick_ws<true, 64, 1, 4, true>((int)mc) : pick_ws<false, 64, 1, 4, true>((int)mc); }
  else if (wg == 7) { if (BM == 128) fn = co ? pick_ws<true, 64, 1, 2, true>((int)mc) : pick_ws<false, 64, 1, 2, true>((int)mc); }
  // the same with launch bounds for 2 CTAs/SM and 4 producer warps (wg 8), or 3 CTAs/SM and 2 producer warps (wg 9, m <= 256)
  else if (wg == 8) { if (BM == 128) fn = co ? pick_ws<true, 64, 2, 4, true>((int)mc) : pick_ws<false, 64, 2, 4, true>((int)mc); }
  // register A, BM 256 (two 64-row blocks per consumer warpgroup and tile), 4 producer warps: 10 = 2 CTAs/SM bound, 11 = 1
  else if (wg == 10) { if (BM == 256) fn = co ? pick_ws<true, 64, 2, 4, false, 256>((int)mc) : pick_ws<false, 64, 2, 4, false, 256>((int)mc); }
  else if (wg == 11) { if (BM == 256) fn = co ? pick_ws<true, 64, 1, 4, false, 256>((int)mc) : pick_ws<false, 64, 1, 4, false, 256>((int)mc); }
  // register A, BM 512 (four 64-row blocks per warpgroup), single A buffer, 2 CTAs/SM bound: 12 = 4 producer warps, 13 = 2
  else if (wg == 12) { if (BM == 512) fn = co ? pick_ws<true, 64, 2, 4, false, 512, 1>((int)mc) : pick_ws<false, 64, 2, 4, false, 512, 1>((int)mc); }
  else if (wg == 13) { if (BM == 512) fn = co ? pick_ws<true, 64, 2, 2, false, 512, 1>((int)mc) : pick_ws<false, 64, 2, 2, false, 512, 1>((int)mc); }
  else if (wg == 9) { if (BM == 128 && mc <= 256) fn = co ? pick_ws_small<true, 64, 3, 2, true>((int)mc) : pick_ws_small<false, 64, 3, 2, true>((int)mc); }
  else if (wg) { if (BM == 128 && mc > 0) fn = co ? pick_wg<true>((int)mc) : pick_wg<false>((int)mc); }
  else if (BM == 128) fn = co ? pick_m<128, true>((int)mc) : pick_m<128, false>((int)mc);
  else if (BM == 64) fn = co ? pick_m<64, true>((int)mc) : pick_m<64, false>((int)mc);
  TORCH_CHECK(fn != nullptr, "ridge: no kernel for this configuration");
  TORCH_CHECK(stages >= 2 && stages <= 12, "ridge: stages in 2..12");
  const int smem = (int)(stages * BM * 64 + (wg ? mc * 64 : 0) + (wg >= 2 ? 16 * stages : 0));
  const int nthr = wg == 3 ? 288 : (wg == 4 || wg == 7 || wg == 9 || wg == 13) ? 320 : (wg == 5 || wg == 6 || wg == 8 || wg == 10 || wg == 11 || wg == 12) ? 384 : 256;
  TORCH_CHECK(cudaFuncSetAttribute((const void*)fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess,
              "ridge: smem attribute");
  int nb = 0; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, (const void*)fn, nthr, smem);
  TORCH_CHECK(nb >= 1, "ridge: zero occupancy");
  int dev; cudaGetDevice(&dev); cudaDeviceProp pr; cudaGetDeviceProperties(&pr, dev);
  const int cps = ctas_per_sm > 0 ? (int)std::min<int64_t>(ctas_per_sm, nb) : nb;
  const int64_t ntiles = (nslots + BM - 1) / BM;
  int grid = (int)std::min<int64_t>(ntiles, (int64_t)cps * pr.multiProcessorCount);
  if (grid_max > 0) grid = (int)std::min<int64_t>(grid, grid_max);     // tests of the striding / ring wrap path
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
// subset challenges: the sorted row list of this challenge (host-checked int32[nslots]) replaces the configured one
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

CPP_DECL = r"""
#include <vector>
int64_t make_cfg(int64_t mc, int64_t BM, int64_t co, int64_t tab, int64_t first, int64_t M, int64_t rows,
                 int64_t nslots, int64_t stages, int64_t cbase, int64_t cmask, int64_t err, int64_t ctas_per_sm,
                 int64_t grid_max, int64_t wg);
void launch(int64_t h, int64_t seed);
void launch_rows(int64_t h, int64_t seed, int64_t rows);
void set_rows(int64_t h, int64_t rows);
void launch_dump(int64_t h, int64_t seed, int64_t yout, int64_t dshift);
std::vector<int64_t> cfg_info(int64_t h);
"""

_ext = None
def ext():
    global _ext
    if _ext is None:
        from torch.utils.cpp_extension import load_inline
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
        tag = hashlib.sha1((CUDA_SRC + CPP_DECL).encode()).hexdigest()[:10]
        bdir = f"{BUILD}/{tag}"
        os.makedirs(bdir, exist_ok=True)
        _ext = load_inline(name=f"ridge_ext_{tag}", cpp_sources=CPP_DECL, cuda_sources=CUDA_SRC,
                           functions=["make_cfg", "launch", "launch_rows", "set_rows", "launch_dump", "cfg_info"],
                           extra_cuda_cflags=["-O3", "-std=c++20", "-lineinfo"], build_directory=bdir, verbose=False)
    return _ext

def src_tag():
    return hashlib.sha1((CUDA_SRC + CPP_DECL).encode()).hexdigest()[:10]

# ------------------------------------------------------------------------------------------------------------ launcher
class Ridge:
    # table: core.Table; m in MS; BM rows per tile (64 or 128); stages: cp.async ring depth; cps: CTAs per SM (None:
    # max occupancy); compute_only: units from cbuf (uint8 CUDA tensor, power-of-two size) at (offset in matrix) & (size-1);
    # rows: optional sorted int32 CUDA tensor of global row indices (subset challenge), else every row of the table
    def __init__(self, table, m, BM=128, stages=6, cps=None, compute_only=False, cbuf=None, rows=None, grid_max=0,
                 wg=False):
        # wg: 0 / False = mma.sync kernel, 1 / True = wgmma kernel (m > 0, BM = 128), 2 = warp-specialised wgmma kernel
        # ("ws": producer warp + 2 consumer warpgroups, mbarrier ring; m in MS_WS, BM = 128)
        # 3 = "ws64": the same with N = 64 per wgmma and 2 CTAs/SM (m != 96)
        # 10 / 11: register A, BM = 256 (two 64-row blocks per consumer warpgroup), 4 producer warps, 2 / 1 CTAs/SM bound
        wg = int(wg)
        # 12 / 13: register A, BM = 512 (four blocks per warpgroup), single A buffer, 4 / 2 producer warps, 2 CTAs/SM bound
        if wg in (10, 11): BM = 256
        if wg in (12, 13): BM = 512
        assert BM in (64, 128, 256, 512) and 2 <= stages <= 12
        if wg >= 2: assert wg in range(3, 14) and m in MS_WS and BM == (512 if wg >= 12 else 256 if wg >= 10 else 128) and not (wg == 9 and (m > 256 or m == 96))
        if wg <= 1: assert m in MS
        if wg == 1: assert m > 0 and BM == 128
        self.wg = wg
        assert all(rb % UNIT == 0 for rb in table.rb)
        self.table, self.m, self.BM, self.stages, self.co = table, m, BM, stages, bool(compute_only)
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
        self.h = ext().make_cfg(m, BM, int(self.co), table.mats.data_ptr(), table.first.data_ptr(), table.M,
                                rows.data_ptr() if rows is not None else 0, nslots, stages, cbase, cmask,
                                self.scratch.data_ptr(), cps or 0, grid_max, int(self.wg))
        h = self.h; L = _ext.launch
        self.launch = lambda seed: L(h, seed)

    def info(self):
        regs, nb, grid, smem, local = ext().cfg_info(self.h)
        return dict(regs=regs, ctas_per_sm_max=nb, grid=grid, smem=smem, local_bytes=local, BM=self.BM,
                    stages=self.stages, mma={0: "mma.sync", 1: "wgmma", 3: "ws64-p1", 4: "ws64-p2", 5: "ws64-p4", 6: "wsA-p4", 7: "wsA-p2", 8: "wsA-p4-2cta", 9: "wsA-p2-3cta", 10: "ws-p4-bm256-2cta", 11: "ws-p4-bm256", 12: "ws-p4-bm512-2cta-a1", 13: "ws-p2-bm512-2cta-a1"}[self.wg])

    def error(self):
        return int(self.scratch[0].item()) & M32

    def dump(self, seed, dshift=0):
        # check mode: run the challenge with the sink on; returns (slots, y) for the dumped slots s with s % 2^dshift == 0:
        # y float32 [n, max(m, 32)... m] (m = 0: the gathered units as float)
        cols = self.m if self.m else 32
        n = (self.nslots + (1 << dshift) - 1) >> dshift
        y = torch.full((n, cols), float("nan"), dtype=torch.float32, device="cuda")
        ext().launch_dump(self.h, seed, y.data_ptr(), dshift)
        torch.cuda.synchronize()
        slots = np.arange(0, self.nslots, 1 << dshift, dtype=np.int64)
        assert slots.size == n
        return slots, y


# ------------------------------------------------------------------------------------------------------ subsets
def subset_rows(N, seed, S):
    # core's subset draw (slot i -> row (mix64(key ^ PICK ^ i*PICKM) >> 32) mod N, with replacement), sorted by address
    key = np.uint64(core.key_of(seed))
    i = np.arange(S, dtype=np.uint64)
    with np.errstate(over="ignore"):
        g = (core._mix64_np(key ^ np.uint64(core.PICK) ^ (i * np.uint64(core.PICKM))) >> np.uint64(32)) % np.uint64(N)
    return np.sort(g.astype(np.int64)).astype(np.int32)

class SubsetRows:
    # per-seed sorted row lists on the GPU for a Ridge built with rows=<any S-row list>: seeds 1..n_measure (and the
    # check seeds) exactly; warm-up seeds (negative) cycle through a pool of n_pool lists (warm-up is not measured)
    def __init__(self, ch, S, seeds, n_pool=32):
        assert ch.rows is not None and ch.nslots == S
        self.ch, self.S, self.N = ch, S, ch.table.N
        self.lists = {}
        for sd in list(seeds) + [-(k + 1) for k in range(n_pool)]:
            r = subset_rows(self.N, sd, S)
            assert r.size == S and r.min() >= 0 and r.max() < self.N and np.all(np.diff(r) >= 0)
            self.lists[sd] = torch.from_numpy(r).cuda()
        self.n_pool = n_pool
        L = _ext.launch_rows; h = ch.h; lists = self.lists
        def launch(seed):
            t = lists.get(seed)
            if t is None: t = lists[-((-seed - 1) % n_pool + 1)]
            L(h, seed, t.data_ptr())
        self.launch = launch
    def use(self, seed):
        # make `seed`'s list the configured one (for ch.dump / check, whose reference reads ch.rows)
        t = self.lists[seed]; self.ch.rows = t; _ext.set_rows(self.ch.h, t.data_ptr())

# ----------------------------------------------------------------------------------------------------------- reference
def _fmix32_np(v):
    v = v ^ (v >> np.uint32(16)); v = v * np.uint32(0x85EBCA6B)
    v = v ^ (v >> np.uint32(13)); v = v * np.uint32(0xC2B2AE35)
    return v ^ (v >> np.uint32(16))

def x_matrix(seed, m):
    # X [32, m] as float64 (exact BF16 values), from the same generator as the kernel
    key = core.key_of(seed)
    kx = np.uint32(int(core._mix64_np(np.uint64(key ^ XSALT))) & M32)
    k = np.arange(32, dtype=np.uint32)[:, None]; j = np.arange(m, dtype=np.uint32)[None, :]
    with np.errstate(over="ignore"):
        v = _fmix32_np(kx ^ (((k << np.uint32(16)) | j) * np.uint32(0x9E3779B1)))
    bits = (v & np.uint32(0x807F)) | ((np.uint32(123) + ((v >> np.uint32(8)) & np.uint32(3))) << np.uint32(7))
    return (bits << np.uint32(16)).view(np.float32).astype(np.float64)

def ref_units(table, seed, slots, rows=None, cbuf=None):
    # the 32 BF16 weights each slot reads (float64 [n, 32]), by core's row/offset derivation; cbuf: compute-only mapping
    key = np.uint64(core.key_of(seed))
    g = slots.astype(np.uint64) if rows is None else rows.cpu().numpy()[slots].astype(np.uint64)
    with np.errstate(over="ignore"):
        h = core._mix64_np(key ^ (g * np.uint64(GOLD)))
    first = np.array(table.first0, dtype=np.int64)
    mi = np.searchsorted(first, g.astype(np.int64), side="right") - 1
    rb = np.array(table.rb, dtype=np.int64)[mi]
    u = ((h >> np.uint64(32)) % (rb.astype(np.uint64) // np.uint64(UNIT))).astype(np.int64)
    off = (g.astype(np.int64) - first[mi]) * rb + u * UNIT                    # byte offset of the unit in its matrix
    W = np.zeros((len(slots), 32), dtype=np.float64)
    if cbuf is not None:
        idx = torch.from_numpy(((off & (cbuf.numel() - 1)) // 2)[:, None] + np.arange(32)[None, :]).cuda()
        assert int(idx.min()) >= 0 and int(idx.max()) < cbuf.numel() // 2
        W[:] = cbuf.view(torch.bfloat16)[idx].double().cpu().numpy()
        return W
    for m in np.unique(mi):
        sel = np.nonzero(mi == m)[0]
        t = table.tensors[m].view(-1)
        idx = torch.from_numpy((off[sel] // 2)[:, None] + np.arange(32)[None, :]).cuda()
        assert int(idx.min()) >= 0 and int(idx.max()) < t.numel()
        W[sel] = t[idx].double().cpu().numpy()
    return W

BOUND = 2.0 ** -18     # |y_gpu - y_exact| <= BOUND * sum_k |w_k x_k| (FP32 accumulation, two 16-product MMA steps)

def check(ch, seed, dshift=0, verbose=True):
    # check mode: sink on, compare y with a float64 reference; returns (ok, stats)
    slots, y = ch.dump(seed, dshift)
    err = ch.error()
    W = ref_units(ch.table, seed, slots, ch.rows, ch.cbuf if ch.co else None)
    yg = y.double().cpu().numpy()
    if ch.m == 0:
        ok = bool(np.array_equal(yg, W)) and err == 0
        st = dict(n_rows=len(slots), exact=ok, err=err)
    else:
        X = x_matrix(seed, ch.m)
        y64 = W @ X
        bnd = BOUND * (np.abs(W) @ np.abs(X))
        d = np.abs(yg - y64)
        fin = np.isfinite(yg).all()
        ratio = float(np.max(d / np.maximum(np.abs(W) @ np.abs(X), 1e-300)))
        nbad = int(np.sum(d > bnd))
        # informational: after BF16 rounding of y (as a BF16 response would carry), vs BF16 rounding of the exact value
        yb = torch.from_numpy(yg).to(torch.bfloat16).double().numpy()
        eb = torch.from_numpy(y64).to(torch.bfloat16).double().numpy()
        st = dict(n_rows=len(slots), n_vals=int(yg.size), finite=bool(fin), n_out_of_bound=nbad,
                  max_err_over_sumabs=ratio, bound=BOUND, bf16_mismatch=int(np.sum(yb != eb)), err=err,
                  zero_rows=int(np.sum(np.all(W == 0, axis=1))))
        ok = fin and nbad == 0 and err == 0
    if verbose:
        print(f"CHECK m={ch.m} {['sync', 'wg', 'ws', 'ws64', 'wsp2', 'wsp4', 'wsa4', 'wsa2', 'wsa4b2', 'wsa2b3', 'wsp4m2', 'wsp4m2u', 'wsp4m4', 'wsp2m4'][ch.wg]} co={int(ch.co)} BM={ch.BM} st={ch.stages} seed={seed} dshift={dshift}: "
              f"{'PASS' if ok else 'FAIL'} {st}", flush=True)
    return ok, st

def determinism(ch, seed, dshift=0):
    _, y1 = ch.dump(seed, dshift); _, y2 = ch.dump(seed, dshift)
    same = bool(torch.equal(y1.view(torch.int32), y2.view(torch.int32)))
    print(f"DETERMINISM m={ch.m} co={int(ch.co)} seed={seed} dshift={dshift}: {'IDENTICAL' if same else 'DIFFERENT'} "
          f"({y1.numel()} values, bitwise)", flush=True)
    return same

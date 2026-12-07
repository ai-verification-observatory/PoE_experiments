// readonly_floor_kernels.cuh (cr_xam_kernels.cuh in the measured code; our own code, not Amodo's): the read-only floor
// of the Amodo shape (B2) and a plain streaming read (bulk), included by amodo_accounting.py.
// B2: one chain of n links over 1 MiB blocks. Link l reads the whole block j_l (65,536 16-byte words) and hashes it,
//   S_l = sum_p (w0_p + ka + p G1) (w1_p + kb + p G2) mod 2^64, p = 0 .. 65535 (w0_p, w1_p = the two u64 of word p),
//   d_{l+1} = fmix64(S_l ^ d_l ^ (l + 1) STEP), j_{l+1} = umulhi(d_{l+1}, nblk); d_0 from the nonce, j_0 = umulhi(d_0, nblk).
//   ka, kb, d0 come from a device parameter block (rewritten per challenge), so a captured graph serves every nonce.
//   Three launch structures: graph of per-link read + finish kernels (Amodo's structure), graph of one fused kernel
//   per link (the last CTA to finish folds the partials), and one persistent cooperative kernel with a grid-wide sync
//   per link (every CTA folds the partials itself; partials double-buffered by link parity).
// Every index is bounded by construction: j = umulhi(d, nblk) < nblk, and the host checks nblk * blk16 * 16 <= region.
#pragma once
#include <cooperative_groups.h>
#include <cstdint>
namespace cg = cooperative_groups;
typedef unsigned long long xu64;
#define XAM_G1 0x9E3779B97F4A7C15ull
#define XAM_G2 0xD6E8FEB86659FD93ull
#define XAM_STEP 0xA0761D6478BD642Full

__device__ __forceinline__ xu64 xam_fmix64(xu64 x) {
  x ^= x >> 33; x *= 0xff51afd7ed558ccdull; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ull; return x ^ (x >> 33);
}
struct XamArgs {
  const uint4* base;     // region (16-byte aligned)
  xu64 nblk, blk16;      // blocks, 16-byte words per block (65,536 for 1 MiB)
  const xu64* kp;        // device parameter block: [ka, kb, d0]
  xu64* partials;        // per CTA (x2 for the persistent kernel)
  xu64* state;           // [d, j] between the graph's kernels
  xu64* trace;           // j_l per link
  xu64* out;             // [d_n]
  unsigned* counter;     // fused kernel: CTAs done with this link (reset by the last one)
  unsigned n;            // links
};

__device__ __forceinline__ xu64 xam_partial(const uint4* __restrict__ blk, xu64 blk16, xu64 ka, xu64 kb, xu64 t0, xu64 ts) {
  xu64 acc = 0;
#pragma unroll 4
  for (xu64 p = t0; p < blk16; p += ts) {
    const uint4 v = __ldcg(blk + p);
    const xu64 w0 = ((xu64)v.y << 32) | v.x, w1 = ((xu64)v.w << 32) | v.z;
    acc += (w0 + ka + p * XAM_G1) * (w1 + kb + p * XAM_G2);
  }
  return acc;
}
// CTA-wide sum (blockDim.x a multiple of 32, at most 1024); result valid in thread 0; ends with a barrier
__device__ __forceinline__ xu64 xam_cta_sum(xu64 v, xu64* sh) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
  const int w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  if ((threadIdx.x & 31) == 0) sh[w] = v;
  __syncthreads();
  if (w == 0) {
    v = (int)threadIdx.x < nw ? sh[threadIdx.x] : 0ull;
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
  }
  __syncthreads();
  return v;
}
__device__ __forceinline__ void xam_step(const XamArgs& a, unsigned link, xu64 s, xu64& d, xu64& j) {
  d = xam_fmix64(s ^ d ^ ((xu64)(link + 1) * XAM_STEP));
  j = __umul64hi(d, a.nblk);
}

__global__ void xam_init(XamArgs a) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    const xu64 d = a.kp[2];
    a.state[0] = d; a.state[1] = __umul64hi(d, a.nblk); *a.counter = 0u;
  }
}
// (1) graph, two kernels per link: read (grid of CTAs, one partial each) ...
__global__ void __launch_bounds__(1024) xam_read(XamArgs a) {
  __shared__ xu64 sh[32];
  const xu64 j = a.state[1];
  const xu64 s = xam_partial(a.base + j * a.blk16, a.blk16, a.kp[0], a.kp[1],
                             (xu64)blockIdx.x * blockDim.x + threadIdx.x, (xu64)gridDim.x * blockDim.x);
  const xu64 t = xam_cta_sum(s, sh);
  if (threadIdx.x == 0) a.partials[blockIdx.x] = t;
}
// ... and finish (one CTA): fold the partials, next block
__global__ void __launch_bounds__(1024) xam_finish(XamArgs a, unsigned link, unsigned nparts) {
  __shared__ xu64 sh[32];
  xu64 s = 0;
  for (unsigned i = threadIdx.x; i < nparts; i += blockDim.x) s += a.partials[i];
  s = xam_cta_sum(s, sh);
  if (threadIdx.x == 0) {
    xu64 d = a.state[0], j = a.state[1];
    a.trace[link] = j;
    xam_step(a, link, s, d, j);
    a.state[0] = d; a.state[1] = j;
    if (link + 1 == a.n) a.out[0] = d;
  }
}
// (2) graph, one kernel per link: the last CTA to finish folds the partials (threadfence reduction)
__global__ void __launch_bounds__(1024) xam_fused(XamArgs a, unsigned link) {
  __shared__ xu64 sh[32];
  __shared__ int last;
  const xu64 j0 = a.state[1];
  const xu64 s = xam_partial(a.base + j0 * a.blk16, a.blk16, a.kp[0], a.kp[1],
                             (xu64)blockIdx.x * blockDim.x + threadIdx.x, (xu64)gridDim.x * blockDim.x);
  const xu64 t = xam_cta_sum(s, sh);
  if (threadIdx.x == 0) {
    a.partials[blockIdx.x] = t;
    __threadfence();
    last = atomicAdd(a.counter, 1u) == gridDim.x - 1;
  }
  __syncthreads();
  if (!last) return;
  __threadfence();
  xu64 u = 0;
  for (unsigned i = threadIdx.x; i < gridDim.x; i += blockDim.x) u += __ldcg(a.partials + i);
  u = xam_cta_sum(u, sh);
  if (threadIdx.x == 0) {
    xu64 d = a.state[0], j = j0;
    a.trace[link] = j;
    xam_step(a, link, u, d, j);
    a.state[0] = d; a.state[1] = j;
    if (link + 1 == a.n) a.out[0] = d;
    *a.counter = 0u;
  }
}
// (3) one persistent cooperative kernel, a grid-wide sync per link (launched only with a co-resident grid)
__global__ void __launch_bounds__(1024) xam_persist(XamArgs a) {
  cg::grid_group grid = cg::this_grid();
  __shared__ xu64 sh[32];
  __shared__ xu64 tot;
  const xu64 ka = a.kp[0], kb = a.kp[1];
  xu64 d = a.kp[2], j = __umul64hi(d, a.nblk);
  const xu64 t0 = (xu64)blockIdx.x * blockDim.x + threadIdx.x, ts = (xu64)gridDim.x * blockDim.x;
  for (unsigned l = 0; l < a.n; l++) {
    const xu64 s = xam_cta_sum(xam_partial(a.base + j * a.blk16, a.blk16, ka, kb, t0, ts), sh);
    xu64* part = a.partials + (xu64)(l & 1u) * gridDim.x;
    if (threadIdx.x == 0) part[blockIdx.x] = s;
    grid.sync();
    if (threadIdx.x < 32) {
      xu64 u = 0;
      for (unsigned i = threadIdx.x; i < gridDim.x; i += 32) u += __ldcg(part + i);
      for (int o = 16; o > 0; o >>= 1) u += __shfl_down_sync(0xffffffffu, u, o);
      if (threadIdx.x == 0) tot = u;
    }
    __syncthreads();
    if (blockIdx.x == 0 && threadIdx.x == 0) a.trace[l] = j;
    xam_step(a, l, tot, d, j);
    __syncthreads();
  }
  if (blockIdx.x == 0 && threadIdx.x == 0) a.out[0] = d;
}
// plain streaming read: every 16-B word of [p, p + 16 n16) once, sum of its four u32 (kept, so the loads are live)
__global__ void __launch_bounds__(256) xam_bulk(const uint4* __restrict__ p, unsigned long long n16, unsigned long long* __restrict__ out) {
  unsigned long long acc = 0;
  const unsigned long long st = (unsigned long long)gridDim.x * blockDim.x;
  unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  for (; i + 3 * st < n16; i += 4 * st) {
    const uint4 a = __ldcs(p + i), b = __ldcs(p + i + st), c = __ldcs(p + i + 2 * st), d = __ldcs(p + i + 3 * st);
    acc += (unsigned long long)a.x + a.y + a.z + a.w + b.x + b.y + b.z + b.w;
    acc += (unsigned long long)c.x + c.y + c.z + c.w + d.x + d.y + d.z + d.w;
  }
  for (; i < n16; i += st) { const uint4 a = __ldcs(p + i); acc += (unsigned long long)a.x + a.y + a.z + a.w; }
  for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
  if ((threadIdx.x & 31) == 0) atomicAdd(out, acc);
}

# b3_u128: the U = 128 track of the BLAKE3 challenge-response optimisation (README.md).
# Response (fixed): the standard BLAKE3 keyed hash (first 32 bytes) of the challenged 128-byte units in slot order
# (core.py's rows and units), key words from core_b3.key_words_np; bit-identical to core_b3's reference.
# Design:
#   leaf kernel   persistent, statically balanced: warp task k = the 32 consecutive chunks 32k .. 32k+31 (one per lane);
#                 task k runs on warp rank k mod W (rank = warp-in-block fastest), so every SM sub-partition gets the
#                 same number of tasks (+-1). Each lane hashes its 1024-byte chunk (8 units = 16 blocks) with the next
#                 64-byte block loaded into registers while the current one compresses; the chunk's chaining value goes
#                 to cvbuf (or, for a one-chunk message, the root output to out).
#   tree          reduce4 kernels over cvbuf: each thread merges an aligned group of 4 chaining values (dense, from
#                 global), then the in-block tree over rblock threads; levels until n <= final_n, which one block of
#                 256 threads finishes with the root (BLAKE3's left-balanced tree: pairwise, odd last value carried).
#   compression   fully unrolled, the message schedule baked in as literal indices (no permutation moves); the adds can be
#                 forced onto the FMA pipe (IMAD with an opaque multiplier one = 1), leaving rotations (SHF) and XORs (LOP3)
#                 alone on the ALU pipe. Best (r8m, ADDV 13, b3_bulk's mix5p): a + m as IMAD with the opaque one, + b and
#                 the c-adds as plain adds (ptxas: IMAD.IADD, 2 register reads), rotations by 16 / 8 as PRMT, 12 / 7 as SHF.
# The BLAKE3 G function / round structure follows Pearl Research Labs' CUDA code (miner/pearl-gemm/csrc/blake3/blake3.cuh,
# commit d7c517d, ISC License, Copyright (c) 2025-2026 Pearl Research Labs), as used in core_b3.py; here it is emitted by
# a generator with the message permutation resolved at generation time. The tree helpers are adapted from core_b3.py.
import os, sys, hashlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import core_b3

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = f"{HERE}/build/b3_u128"
U = 128
# variant -> addv (1 = every add as IMAD with an opaque one, 5 = the same with PRMT rotations by 16 and 8), rblock (tree
# block size), final_n / grid_n (test coverage). Only the register-prefetch leaf survives; the other leaf kernels tried
# (cp.async per thread, warp-cooperative coalesced cp.async, one compression per iteration, two units ahead) and the
# fused tree final were slower.
CFG = {"r3m": dict(addv=1), "r4p": dict(addv=5), "r7t": dict(addv=1, rblock=256), "r8m": dict(addv=13),
       # test variant (bring-up coverage, not for timing): one block, so every warp runs several tasks, and small tree
       # blocks, so that multi-block tree levels with ping-pong buffers run on the small bring-up tables
       "r3m_tt": dict(addv=1, rblock=32, final_n=32, grid_n=1), "r8m_tt": dict(addv=13, rblock=32, final_n=32, grid_n=1),
       "r9d": dict(addv=13, kind=2), "r9e": dict(addv=13, kind=3),
       "r9d_tt": dict(addv=13, kind=2, rblock=32, final_n=32, grid_n=1),
       "r10": dict(addv=29), "r10_tt": dict(addv=29, rblock=32, final_n=32, grid_n=1),
       "r11": dict(addv=45), "r11_tt": dict(addv=45, rblock=32, final_n=32, grid_n=1),
       "r12": dict(addv=77), "r12_tt": dict(addv=77, rblock=32, final_n=32, grid_n=1),
       # r13: r8m + first tree level with 16 values per thread; r13_tt: reduce16 on every bring-up S >= 37 (final_n 1),
       # multi-block on the big table (b16 8), partial groups (cnt 5, 6, 13) and the root inside reduce16 (S = 37)
       "r13": dict(addv=13, kind=4), "r13_tt": dict(addv=13, kind=4, rblock=32, final_n=1, grid_n=1, b16=8)}
# r8m: round-2 best (bulk's mix5p adds), -3 % vs r4p in six jobs; r4p: round-1 best. Kept in CFG, not in VARIANTS (see
# the notes): r9d / r9e two chunks per lane +24-27 %; r10 lockstep tree pairs 0; r11 fastmod +2 %; r12 lean checks +1.4 %;
# r13 radix-16 first tree level 0
VARIANTS = ["r8m", "r4p", "r8m_tt"]   # r9d / r9e (two chunks per lane): +24-27 %; r10: no gain       # r4p: round-1 best (0.6-0.7 % ahead of r3m in two jobs); r8m: round 2 (mix5p adds)

PERM = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8]
SIGMA = [list(range(16))]
for _ in range(6): SIGMA.append([SIGMA[-1][p] for p in PERM])
GS = [(0, 4, 8, 12), (1, 5, 9, 13), (2, 6, 10, 14), (3, 7, 11, 15), (0, 5, 10, 15), (1, 6, 11, 12), (2, 7, 8, 13), (3, 4, 9, 14)]

def gen_rounds():
    # the 7 rounds of one compression as straight-line code over v0..v15 and m[0..15]; ADD2(x, y) and ADD3(x, m, y)
    # (= x + m + y, the message word first: it is ready early) are defined per variant
    out = []
    for r in range(7):
        s = SIGMA[r]
        for gi, (a, b, c, d) in enumerate(GS):
            x, y = s[2 * gi], s[2 * gi + 1]
            out.append(f"v{a} = ADD3(v{a}, m[{x}], v{b}); v{d} = ROT16(v{d} ^ v{a}); v{c} = ADD2(v{c}, v{d}); "
                       f"v{b} = ROTR(v{b} ^ v{c}, 12);")
            out.append(f"v{a} = ADD3(v{a}, m[{y}], v{b}); v{d} = ROT8(v{d} ^ v{a}); v{c} = ADD2(v{c}, v{d}); "
                       f"v{b} = ROTR(v{b} ^ v{c}, 7);")
    return "\n  ".join(out)

def gen_rounds2():
    # two independent compressions (states v / w, messages m / n) interleaved G by G (r9d: two chunks per lane)
    out = []
    for r in range(7):
        s = SIGMA[r]
        for gi, (a, b, c, d) in enumerate(GS):
            x, y = s[2 * gi], s[2 * gi + 1]
            for st, mm in (("v", "m"), ("w", "n")):
                out.append(f"{st}{a} = ADD3({st}{a}, {mm}[{x}], {st}{b}); {st}{d} = ROT16({st}{d} ^ {st}{a}); "
                           f"{st}{c} = ADD2({st}{c}, {st}{d}); {st}{b} = ROTR({st}{b} ^ {st}{c}, 12);")
            for st, mm in (("v", "m"), ("w", "n")):
                out.append(f"{st}{a} = ADD3({st}{a}, {mm}[{y}], {st}{b}); {st}{d} = ROT8({st}{d} ^ {st}{a}); "
                           f"{st}{c} = ADD2({st}{c}, {st}{d}); {st}{b} = ROTR({st}{b} ^ {st}{c}, 7);")
    return "\n  ".join(out)

CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <vector>
typedef unsigned long long u64; typedef unsigned int u32;
#define GOLD 0x9E3779B97F4A7C15ULL
#define PICK 0xD6E8FEB86659FD93ULL
#define PICKM 0xA0761D6478BD642FULL
#define KEYC 0x2545F4914F6CDD1DULL
#define F_CHUNK_START 1u
#define F_CHUNK_END 2u
#define F_PARENT 4u
#define F_ROOT 8u
#define F_KEYED 16u
struct Mat { u64 base; u32 rb; u32 first; };

__host__ __device__ __forceinline__ u64 mix64(u64 x) {
  x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33; return x;
}
__device__ __forceinline__ int find_mat(const u32* __restrict__ first, int M, u32 g) {
  int lo = 0, hi = M;
  while (hi - lo > 1) { int mid = (lo + hi) >> 1; if (__ldg(first + mid) <= g) lo = mid; else hi = mid; }
  return lo;
}
__device__ __forceinline__ u32 imad_add(u32 x, u32 y, u32 one) {
  u32 r; asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(x), "r"(one), "r"(y)); return r;
}
#define ROTR(x, n) __funnelshift_r((x), (x), (n))
// ADDV bit 4: the rotations by 16 and 8 as byte permutes (PRMT x, sel, RZ: one source register) instead of SHF.R.W
template <bool P> __device__ __forceinline__ u32 rot16(u32 x) { return P ? __byte_perm(x, 0u, 0x1032u) : ROTR(x, 16); }
template <bool P> __device__ __forceinline__ u32 rot8(u32 x) { return P ? __byte_perm(x, 0u, 0x0321u) : ROTR(x, 8); }

// one BLAKE3 compression of the 64-byte block m with chaining value cv (in / out), counter (< 2^32), block_len 64
template <int ADDV>
__device__ __forceinline__ void compress(const u32 (&m)[16], u32 (&cv)[8], u32 counter, u32 flags, u32 one) {
  u32 v0 = cv[0], v1 = cv[1], v2 = cv[2], v3 = cv[3], v4 = cv[4], v5 = cv[5], v6 = cv[6], v7 = cv[7];
  u32 v8 = 0x6A09E667u, v9 = 0xBB67AE85u, v10 = 0x3C6EF372u, v11 = 0xA54FF53Au;
  u32 v12 = counter, v13 = 0u, v14 = 64u, v15 = flags;
  constexpr bool PR = (ADDV & 4) != 0;
#define ROT16(x) rot16<PR>(x)
#define ROT8(x) rot8<PR>(x)
  if ((ADDV & 8) != 0) {                               // bulk's mix5p adds: a + m as IMAD with the opaque one, + b and
                                                        // the c-adds as plain adds (ptxas: IMAD.IADD, 2 register reads)
#define ADD2(x, y) ((x) + (y))
#define ADD3(x, mm, y) (imad_add((x), (mm), one) + (y))
    ROUNDS
#undef ADD2
#undef ADD3
  } else if ((ADDV & 3) == 1) {
#define ADD2(x, y) imad_add((x), (y), one)
#define ADD3(x, mm, y) imad_add(imad_add((x), (mm), one), (y), one)
    ROUNDS
#undef ADD2
#undef ADD3
  } else {                                              // plain adds (ptxas: IADD3 + IMAD.IADD; r1p, 7 % slower)
#define ADD2(x, y) ((x) + (y))
#define ADD3(x, mm, y) ((x) + (mm) + (y))
    ROUNDS
#undef ADD2
#undef ADD3
  }
#undef ROT16
#undef ROT8
  cv[0] = v0 ^ v8; cv[1] = v1 ^ v9; cv[2] = v2 ^ v10; cv[3] = v3 ^ v11;
  cv[4] = v4 ^ v12; cv[5] = v5 ^ v13; cv[6] = v6 ^ v14; cv[7] = v7 ^ v15;
}
__device__ __forceinline__ void key_words(u64 key, u32* kw) {
  #pragma unroll
  for (int j = 0; j < 4; j++) { const u64 x = mix64(key ^ ((u64)(j + 1) * KEYC)); kw[2 * j] = (u32)x; kw[2 * j + 1] = (u32)(x >> 32); }
}
template <int ADDV>
__device__ __forceinline__ void parent_cv(const u32* l, const u32* r, const u32* kw, u32 (&o)[8], bool root, u32 one) {
  u32 m[16];
  #pragma unroll
  for (int i = 0; i < 8; i++) { m[i] = l[i]; m[8 + i] = r[i]; o[i] = kw[i]; }
  compress<ADDV>(m, o, 0u, F_KEYED | F_PARENT | (root ? F_ROOT : 0u), one);
}

// BLAKE3's tree over the v chaining values tree[0 .. v-1] (one per thread, 9-word stride; adapted from core_b3): adjacent
// pairs merge level by level, an odd last value is carried up. top: this group is the whole tree (its last merge is the
// root). Thread 0 writes the result to dst. All threads of the block must call it.
template <int ADDV>
__device__ __forceinline__ void tree_reduce(u32* tree, u32 v, const u32* kw, bool top, u32* dst, u32 one) {
  u32 n = v;
  while (n > 1) {
    const u32 half = n >> 1, nn = (n + 1) >> 1;
    u32 l[8], r[8], o[8];
    const bool act = threadIdx.x < half, carry = (n & 1u) && threadIdx.x == half;
    if (act) {
      #pragma unroll
      for (int i = 0; i < 8; i++) { l[i] = tree[(2 * threadIdx.x) * 9 + i]; r[i] = tree[(2 * threadIdx.x + 1) * 9 + i]; }
    }
    if (carry) {
      #pragma unroll
      for (int i = 0; i < 8; i++) o[i] = tree[(n - 1) * 9 + i];
    }
    __syncthreads();
    if (act) parent_cv<ADDV>(l, r, kw, o, top && nn == 1u, one);
    if (act || carry) {
      #pragma unroll
      for (int i = 0; i < 8; i++) tree[threadIdx.x * 9 + i] = o[i];
    }
    __syncthreads();
    n = nn;
  }
  if (threadIdx.x == 0) {
    #pragma unroll
    for (int i = 0; i < 8; i++) dst[i] = tree[i];
  }
  __syncthreads();
}

// 64 bytes (16 words) of a unit; zeros if !ok. Plain ld.global: the two 16-byte loads of each 32-byte sector must meet
// in L1 (with .nc.L1::no_allocate the leaf was 1.6x slower, r7n)
__device__ __forceinline__ void ld64(const char* p, bool ok, u32 (&w)[16]) {
  if (ok) {
    #pragma unroll
    for (int i = 0; i < 4; i++) {
      uint4 x;
      asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w) : "l"(p + 16 * i));
      w[4 * i] = x.x; w[4 * i + 1] = x.y; w[4 * i + 2] = x.z; w[4 * i + 3] = x.w;
    }
  } else {
    #pragma unroll
    for (int i = 0; i < 16; i++) w[i] = 0u;
  }
}

// leaf kernel (128 threads = 4 warps per block): warp task k = chunks 32k .. 32k+31, on warp rank k mod W, rank =
// (warp in block) + 4 * block. Chunk c = the units of slots 8c .. 8c+7 (< nslots), 2 blocks of 64 bytes per unit.
template <int ADDV, bool SUBSET, bool CHECK>
__global__ void __launch_bounds__(128) leaf_kernel(const Mat* __restrict__ tab, const u32* __restrict__ first, int M,
    u32 nslots, u32 N, u32 nchunks, u32 ntasks, u64 key, u32 one, u32* __restrict__ cvout, u32* __restrict__ out,
    u32* __restrict__ err) {
  __shared__ u32 skw[8];
  if (threadIdx.x == 0) key_words(key, skw);
  __syncthreads();
  const u32 lane = threadIdx.x & 31u;
  const u32 W = gridDim.x * 4u;
  int m = -1; u32 mf = 0, mn = 0, mrb = 0, mnu = 1; u64 mb = 0;
  u64 mM = 0;                                           // ADDV bit 32: ~0 / mnu + 1 (Lemire's fastmod), per matrix
  constexpr bool FM = (ADDV & 32) != 0 && !SUBSET;
  constexpr bool LC = (ADDV & 64) != 0 && !SUBSET;      // ADDV bit 64: the per-matrix CHECK tests once per cache refill
  bool mbad = false;
  for (u32 task = (threadIdx.x >> 5) + 4u * blockIdx.x; task < ntasks; task += W) {
    const u32 c = task * 32u + lane;
    if (c >= nchunks) continue;
    const u32 s0 = c * 8u;
    const u32 nu = min(8u, nslots - s0);                // units in this chunk (>= 1)
    const bool single = nchunks == 1u;
    u32 cv[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) cv[i] = skw[i];
    // address of the unit of slot s (core.py's row and unit)
    auto unit = [&](u32 s, bool& ok) -> const char* {
      u32 g = s;
      if (SUBSET) g = (u32)((mix64(key ^ PICK ^ ((u64)s * PICKM)) >> 32) % N);
      if (SUBSET || m < 0 || g >= mn || g < mf) {
        m = find_mat(first, M, g);
        const Mat t = tab[m]; mb = t.base; mrb = t.rb; mf = t.first; mn = __ldg(first + m + 1); mnu = mrb / 128u;
        if (FM) mM = mnu ? 0xFFFFFFFFFFFFFFFFull / mnu + 1ull : 0ull;
        if (LC && CHECK) mbad = (m < 0) | (m >= M) | (g < mf) | (g >= mn) | (mf != __ldg(first + m)) | (mnu == 0u);
      }
      const u64 h = mix64(key ^ ((u64)g * GOLD));
      // FM: x mod d = ((~0 / d + 1) * x mod 2^64) * d >> 64, exact for 32-bit x and d >= 1 (Lemire et al. 2019)
      const u32 off = (FM ? (u32)__umul64hi(mM * (u64)(u32)(h >> 32), (u64)mnu) : ((u32)(h >> 32) % mnu)) * 128u;
      ok = true;
      if (CHECK) {
        // LC: on a cache hit, mf <= g < mn holds and m, mf, mnu, first[m] are those tested at the refill
        const bool bad = LC ? (mbad | (off + 128u > mrb))
                            : ((m < 0) | (m >= M) | (g < mf) | (g >= mn) | (off + 128u > mrb) | (mf != __ldg(first + m)) | (mnu == 0u));
        if (bad) { atomicOr(err, 1u); ok = false; }
      }
      return (const char*)mb + (u64)(g - mf) * mrb + off;
    };
    bool ok;
    const char* p = unit(s0, ok);
    u32 a[16], b[16];
    ld64(p, ok, a);
    for (u32 k = 0; k < nu; k++) {
      ld64(p + 64, ok, b);                        // second half of unit k, in flight during the first's compression
      {
        const u32 fl = F_KEYED | (k == 0u ? F_CHUNK_START : 0u);
        compress<ADDV>(a, cv, c, fl, one);
      }
      if (k + 1u < nu) { p = unit(s0 + k + 1u, ok); ld64(p, ok, a); }   // first half of the next unit
      {
        const bool last = k + 1u == nu;
        const u32 fl = F_KEYED | (last ? F_CHUNK_END : 0u) | ((single && last) ? F_ROOT : 0u);
        compress<ADDV>(b, cv, c, fl, one);
      }
    }
    uint4* dst = (uint4*)(single ? out : cvout + (u64)c * 8u);     // 32-byte aligned (out: misc + 0; cvout: c * 32 bytes)
    dst[0] = make_uint4(cv[0], cv[1], cv[2], cv[3]); dst[1] = make_uint4(cv[4], cv[5], cv[6], cv[7]);
  }
}

// two compressions in lockstep (mix5p adds, PRMT rotations: ADDV 13 only): (m, cv, counter ctr0, flags fl0) and
// (n, cw, ctr1, fl1), block_len 64 each
__device__ __forceinline__ void compress2(const u32 (&m)[16], const u32 (&n)[16], u32 (&cv)[8], u32 (&cw)[8], u32 ctr0,
                                          u32 ctr1, u32 fl0, u32 fl1, u32 one) {
  u32 v0 = cv[0], v1 = cv[1], v2 = cv[2], v3 = cv[3], v4 = cv[4], v5 = cv[5], v6 = cv[6], v7 = cv[7];
  u32 v8 = 0x6A09E667u, v9 = 0xBB67AE85u, v10 = 0x3C6EF372u, v11 = 0xA54FF53Au;
  u32 v12 = ctr0, v13 = 0u, v14 = 64u, v15 = fl0;
  u32 w0 = cw[0], w1 = cw[1], w2 = cw[2], w3 = cw[3], w4 = cw[4], w5 = cw[5], w6 = cw[6], w7 = cw[7];
  u32 w8 = 0x6A09E667u, w9 = 0xBB67AE85u, w10 = 0x3C6EF372u, w11 = 0xA54FF53Au;
  u32 w12 = ctr1, w13 = 0u, w14 = 64u, w15 = fl1;
#define ROT16(x) rot16<true>(x)
#define ROT8(x) rot8<true>(x)
#define ADD2(x, y) ((x) + (y))
#define ADD3(x, mm, y) (imad_add((x), (mm), one) + (y))
  ROUNDS2
#undef ADD2
#undef ADD3
#undef ROT16
#undef ROT8
  cv[0] = v0 ^ v8; cv[1] = v1 ^ v9; cv[2] = v2 ^ v10; cv[3] = v3 ^ v11;
  cv[4] = v4 ^ v12; cv[5] = v5 ^ v13; cv[6] = v6 ^ v14; cv[7] = v7 ^ v15;
  cw[0] = w0 ^ w8; cw[1] = w1 ^ w9; cw[2] = w2 ^ w10; cw[3] = w3 ^ w11;
  cw[4] = w4 ^ w12; cw[5] = w5 ^ w13; cw[6] = w6 ^ w14; cw[7] = w7 ^ w15;
}

// leaf kernel, two chunks per lane in lockstep (r9d): warp task k = chunks 64k .. 64k+63; lane l hashes chunks
// c0 = 64k + l and c1 = c0 + 32 with interleaved compressions. c1 may be missing (>= nchunks: nu1 = 0) or shorter than
// c0 (only the message's last chunk is partial, and c1 > c0): chain 1 then runs on stale message words (no loads) and its
// chaining value is saved right after its last block (k + 1 == nu1) and stored only if nu1 > 0.
template <bool SUBSET, bool CHECK, int MINB>
__global__ void __launch_bounds__(128, MINB) leaf_kernel2(const Mat* __restrict__ tab, const u32* __restrict__ first, int M,
    u32 nslots, u32 N, u32 nchunks, u32 ntasks, u64 key, u32 one, u32* __restrict__ cvout, u32* __restrict__ out,
    u32* __restrict__ err) {
  __shared__ u32 skw[8];
  if (threadIdx.x == 0) key_words(key, skw);
  __syncthreads();
  const u32 lane = threadIdx.x & 31u;
  const u32 W = gridDim.x * 4u;
  const u32 ntasks2 = (nchunks + 63u) >> 6;
  int m = -1; u32 mf = 0, mn = 0, mrb = 0, mnu = 1; u64 mb = 0;
  for (u32 task = (threadIdx.x >> 5) + 4u * blockIdx.x; task < ntasks2; task += W) {
    const u32 c0 = task * 64u + lane;
    if (c0 >= nchunks) continue;
    const u32 c1 = c0 + 32u;
    const u32 s0 = c0 * 8u, s1 = c1 * 8u;
    const u32 nu0 = min(8u, nslots - s0);               // >= 1
    const u32 nu1 = c1 < nchunks ? min(8u, nslots - s1) : 0u;   // <= nu0
    const bool single = nchunks == 1u;
    u32 cv[8], cw[8], fw[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) { cv[i] = skw[i]; cw[i] = skw[i]; fw[i] = 0u; }
    auto unit = [&](u32 s, bool& ok) -> const char* {
      u32 g = s;
      if (SUBSET) g = (u32)((mix64(key ^ PICK ^ ((u64)s * PICKM)) >> 32) % N);
      if (SUBSET || m < 0 || g >= mn || g < mf) {
        m = find_mat(first, M, g);
        const Mat t = tab[m]; mb = t.base; mrb = t.rb; mf = t.first; mn = __ldg(first + m + 1); mnu = mrb / 128u;
      }
      const u64 h = mix64(key ^ ((u64)g * GOLD));
      const u32 off = ((u32)(h >> 32) % mnu) * 128u;
      ok = true;
      if (CHECK) {
        const bool bad = (m < 0) | (m >= M) | (g < mf) | (g >= mn) | (off + 128u > mrb) | (mf != __ldg(first + m)) | (mnu == 0u);
        if (bad) { atomicOr(err, 1u); ok = false; }
      }
      return (const char*)mb + (u64)(g - mf) * mrb + off;
    };
    bool ok0, ok1 = false;
    const char* p0 = unit(s0, ok0);
    const char* p1 = p0;                                // never dereferenced while ok1 is false
    if (nu1 > 0u) p1 = unit(s1, ok1);
    u32 a[16], b[16], e[16], f[16];
    ld64(p0, ok0, a);
    ld64(p1, ok1, e);
    for (u32 k = 0; k < nu0; k++) {
      ld64(p0 + 64, ok0, b);                            // second halves, in flight during the first compressions
      ld64(p1 + 64, ok1, f);
      {
        const u32 fl = F_KEYED | (k == 0u ? F_CHUNK_START : 0u);
        compress2(a, e, cv, cw, c0, c1, fl, fl, one);
      }
      if (k + 1u < nu0) { p0 = unit(s0 + k + 1u, ok0); ld64(p0, ok0, a); }
      if (k + 1u < nu1) { p1 = unit(s1 + k + 1u, ok1); ld64(p1, ok1, e); } else ok1 = false;
      {
        const bool last0 = k + 1u == nu0, last1 = k + 1u == nu1;
        const u32 fl0 = F_KEYED | (last0 ? F_CHUNK_END : 0u) | ((single && last0) ? F_ROOT : 0u);
        const u32 fl1 = F_KEYED | (last1 ? F_CHUNK_END : 0u);
        compress2(b, f, cv, cw, c0, c1, fl0, fl1, one);
        if (last1) {
          #pragma unroll
          for (int i = 0; i < 8; i++) fw[i] = cw[i];
        }
      }
    }
    uint4* dst = (uint4*)(single ? out : cvout + (u64)c0 * 8u);
    dst[0] = make_uint4(cv[0], cv[1], cv[2], cv[3]); dst[1] = make_uint4(cv[4], cv[5], cv[6], cv[7]);
    if (nu1 > 0u) {                                     // c1 < nchunks
      uint4* d1 = (uint4*)(cvout + (u64)c1 * 8u);
      d1[0] = make_uint4(fw[0], fw[1], fw[2], fw[3]); d1[1] = make_uint4(fw[4], fw[5], fw[6], fw[7]);
    }
  }
}

// tree kernel: a block of blockDim.x threads (power of two <= 256) over the 4 * blockDim.x consecutive chaining values
// in[base ..] (n in all): each thread merges its aligned group of 4 (pairwise; an odd last value is carried), then the
// in-block tree merges the thread results; one value per block (gout[block]) or the hash (out) if this is the only block
template <int ADDV>
__global__ void __launch_bounds__(256) reduce4_kernel(const u32* __restrict__ in, u32 n, u64 key, u32 one, u32* gout, u32* out) {
  extern __shared__ u32 tree[];                         // blockDim.x * 9 words
  __shared__ u32 skw[8];
  if (threadIdx.x == 0) key_words(key, skw);
  __syncthreads();
  const u32 G = 4u * blockDim.x, base = blockIdx.x * G, vb = min(G, n - base), v = (vb + 3u) >> 2;
  const bool top = gridDim.x == 1;
  const u32 t = threadIdx.x;
  if (t < v) {
    const u32 i0 = base + 4u * t, cnt = min(4u, n - i0);
    const bool whole = top && v == 1u;                  // this thread's merges are the whole tree
    const uint4* s4 = (const uint4*)(in + (u64)i0 * 8u);
    u32 a[8], b[8], m[16];
    if ((ADDV & 16) != 0 && cnt == 4u) {                // ADDV bit 16 (r10): the two pair merges in lockstep, then
      u32 n2[16];                                       // their parent (2 dependent compressions instead of 3)
      #pragma unroll
      for (int i = 0; i < 4; i++) {
        const uint4 x = s4[i], y = s4[4 + i];
        m[4 * i] = x.x; m[4 * i + 1] = x.y; m[4 * i + 2] = x.z; m[4 * i + 3] = x.w;
        n2[4 * i] = y.x; n2[4 * i + 1] = y.y; n2[4 * i + 2] = y.z; n2[4 * i + 3] = y.w;
      }
      #pragma unroll
      for (int i = 0; i < 8; i++) { a[i] = skw[i]; b[i] = skw[i]; }
      compress2(m, n2, a, b, 0u, 0u, F_KEYED | F_PARENT, F_KEYED | F_PARENT, one);
      #pragma unroll
      for (int i = 0; i < 8; i++) { m[i] = a[i]; m[8 + i] = b[i]; a[i] = skw[i]; }
      compress<ADDV>(m, a, 0u, F_KEYED | F_PARENT | (whole ? F_ROOT : 0u), one);
    } else {
    #pragma unroll
    for (int i = 0; i < 8; i++) a[i] = skw[i];
    #pragma unroll
    for (int i = 0; i < 2; i++) { const uint4 x = s4[i]; m[4 * i] = x.x; m[4 * i + 1] = x.y; m[4 * i + 2] = x.z; m[4 * i + 3] = x.w; }
    if (cnt >= 2u) {
      #pragma unroll
      for (int i = 2; i < 4; i++) { const uint4 x = s4[i]; m[4 * i] = x.x; m[4 * i + 1] = x.y; m[4 * i + 2] = x.z; m[4 * i + 3] = x.w; }
      compress<ADDV>(m, a, 0u, F_KEYED | F_PARENT | ((whole && cnt == 2u) ? F_ROOT : 0u), one);
    } else {
      #pragma unroll
      for (int i = 0; i < 8; i++) a[i] = m[i];
    }
    if (cnt >= 3u) {
      #pragma unroll
      for (int i = 0; i < 2; i++) { const uint4 x = s4[4 + i]; m[4 * i] = x.x; m[4 * i + 1] = x.y; m[4 * i + 2] = x.z; m[4 * i + 3] = x.w; }
      #pragma unroll
      for (int i = 0; i < 8; i++) b[i] = m[i];
      if (cnt == 4u) {
        #pragma unroll
        for (int i = 2; i < 4; i++) { const uint4 x = s4[4 + i]; m[4 * i] = x.x; m[4 * i + 1] = x.y; m[4 * i + 2] = x.z; m[4 * i + 3] = x.w; }
        #pragma unroll
        for (int i = 0; i < 8; i++) b[i] = skw[i];
        compress<ADDV>(m, b, 0u, F_KEYED | F_PARENT, one);
      }
      #pragma unroll
      for (int i = 0; i < 8; i++) { m[i] = a[i]; m[8 + i] = b[i]; a[i] = skw[i]; }
      compress<ADDV>(m, a, 0u, F_KEYED | F_PARENT | (whole ? F_ROOT : 0u), one);
    }
    }
    #pragma unroll
    for (int i = 0; i < 8; i++) tree[t * 9 + i] = a[i];
  }
  __syncthreads();
  tree_reduce<ADDV>(tree, v, skw, top, top ? out : gout + (u64)blockIdx.x * 8, one);
}

// first tree level, 16 values per thread (r13): a block of blockDim.x threads over the 16 * blockDim.x consecutive
// chaining values in[base ..] (n in all); each thread merges its aligned group of up to 16 with BLAKE3's chaining-value
// stack (one compression site, the next value loaded while merging; a partial last group gives the same left-balanced
// tree as pairwise merging with the odd last value carried), then the in-block tree; one value per block (gout[block]),
// or the hash (out) if this is the only block. Stack: 4 entries of 8 words per thread in shared memory, word-major.
template <int ADDV>
__global__ void __launch_bounds__(256) reduce16_kernel(const u32* __restrict__ in, u32 n, u64 key, u32 one, u32* gout, u32* out) {
  extern __shared__ u32 tree[];                         // blockDim.x * 9 words, then the stacks (32 * blockDim.x words)
  __shared__ u32 skw[8];
  if (threadIdx.x == 0) key_words(key, skw);
  __syncthreads();
  const u32 B = blockDim.x, G = 16u * B, base = blockIdx.x * G, vb = min(G, n - base), v = (vb + 15u) >> 4;
  const bool top = gridDim.x == 1;
  const u32 t = threadIdx.x;
  u32* stk = tree + 9u * B;
  if (t < v) {
    const u32 i0 = base + 16u * t, cnt = min(16u, n - i0);   // 1 <= cnt <= 16
    const bool whole = top && v == 1u;                  // this thread's merges are the whole tree
    u32 r[8], nx[8], m[16];
    {
      const uint4* s4 = (const uint4*)(in + (u64)i0 * 8u);
      const uint4 x0 = s4[0], x1 = s4[1];
      nx[0] = x0.x; nx[1] = x0.y; nx[2] = x0.z; nx[3] = x0.w; nx[4] = x1.x; nx[5] = x1.y; nx[6] = x1.z; nx[7] = x1.w;
    }
    u32 sp = 0;                                         // stack depth = popcount(j) <= 3 before the push of value j
    #pragma unroll 1
    for (u32 j = 0; j < cnt; j++) {
      #pragma unroll
      for (int i = 0; i < 8; i++) r[i] = nx[i];
      if (j + 1u < cnt) {                               // the next value, in flight during the merges
        const uint4* s4 = (const uint4*)(in + (u64)(i0 + j + 1u) * 8u);
        const uint4 x0 = s4[0], x1 = s4[1];
        nx[0] = x0.x; nx[1] = x0.y; nx[2] = x0.z; nx[3] = x0.w; nx[4] = x1.x; nx[5] = x1.y; nx[6] = x1.z; nx[7] = x1.w;
      }
      u32 tt = j + 1u;
      #pragma unroll 1
      while ((tt & 1u) == 0u && sp > 0u) {              // merge the stack top (left) with r (right)
        sp--;
        #pragma unroll
        for (int i = 0; i < 8; i++) { m[i] = stk[(sp * 8u + i) * B + t]; m[8 + i] = r[i]; r[i] = skw[i]; }
        compress<ADDV>(m, r, 0u, F_KEYED | F_PARENT | ((whole && j + 1u == cnt && sp == 0u) ? F_ROOT : 0u), one);
        tt >>= 1;
      }
      if (sp < 4u) {
        #pragma unroll
        for (int i = 0; i < 8; i++) stk[(sp * 8u + i) * B + t] = r[i];
        sp++;
      }
    }
    sp--;                                               // sp >= 1 here (every iteration pushed)
    #pragma unroll
    for (int i = 0; i < 8; i++) r[i] = stk[(sp * 8u + i) * B + t];
    #pragma unroll 1
    while (sp > 0u) {                                   // merge down (a partial group: right to left)
      sp--;
      #pragma unroll
      for (int i = 0; i < 8; i++) { m[i] = stk[(sp * 8u + i) * B + t]; m[8 + i] = r[i]; r[i] = skw[i]; }
      compress<ADDV>(m, r, 0u, F_KEYED | F_PARENT | ((whole && sp == 0u) ? F_ROOT : 0u), one);
    }
    #pragma unroll
    for (int i = 0; i < 8; i++) tree[t * 9 + i] = r[i];
  }
  __syncthreads();
  tree_reduce<ADDV>(tree, v, skw, top, top ? out : gout + (u64)blockIdx.x * 8, one);
}

typedef void (*LFn)(const Mat*, const u32*, int, u32, u32, u32, u32, u64, u32, u32*, u32*, u32*);
typedef void (*RFn)(const u32*, u32, u64, u32, u32*, u32*);
template <int ADDV> LFn pick_leaf(int kind, bool subset, bool check) {
  if (kind == 2 && (ADDV & 8) != 0)
    return subset ? (check ? leaf_kernel2<true, true, 3> : leaf_kernel2<true, false, 3>)
                  : (check ? leaf_kernel2<false, true, 3> : leaf_kernel2<false, false, 3>);
  if (kind == 3 && (ADDV & 8) != 0)                         // the same with at most 128 registers (4 blocks per SM)
    return subset ? (check ? leaf_kernel2<true, true, 4> : leaf_kernel2<true, false, 4>)
                  : (check ? leaf_kernel2<false, true, 4> : leaf_kernel2<false, false, 4>);
  if (kind == 4) kind = 0;
  if (kind != 0) return nullptr;
  return subset ? (check ? leaf_kernel<ADDV, true, true> : leaf_kernel<ADDV, true, false>)
                : (check ? leaf_kernel<ADDV, false, true> : leaf_kernel<ADDV, false, false>);
}
struct Cfg { LFn leaf; RFn red; const Mat* tab; const u32* first; int M; u32 nslots, N, nchunks, ntasks;
             u32 *b0, *b1, *out, *err; int grid, rblock; u32 one; int smem; int final_n; RFn red16; int b16; };
static std::vector<Cfg> cfgs;

int64_t make_cfg(int64_t addv, int64_t kind, int64_t subset, int64_t check, int64_t tab, int64_t first, int64_t M,
                 int64_t nslots, int64_t N, int64_t b0, int64_t b1, int64_t outp, int64_t errp, int64_t grid, int64_t rblock,
                 int64_t one, int64_t final_n) {
  const int b16 = (int)(kind >> 8); kind &= 255;         // kind 4: leaf as kind 0, first tree level by reduce16 (block b16)
  LFn leaf = nullptr; RFn red = nullptr, red16 = nullptr;
  if (addv == 1) { leaf = pick_leaf<1>((int)kind, subset, check); red = reduce4_kernel<1>; }
  else if (addv == 5) { leaf = pick_leaf<5>((int)kind, subset, check); red = reduce4_kernel<5>; }
  else if (addv == 13) { leaf = pick_leaf<13>((int)kind, subset, check); red = reduce4_kernel<13>; red16 = reduce16_kernel<13>; }
  else if (addv == 29) { leaf = pick_leaf<29>((int)kind, subset, check); red = reduce4_kernel<29>; }
  else if (addv == 45) { leaf = pick_leaf<45>((int)kind, subset, check); red = reduce4_kernel<45>; }
  else if (addv == 77) { leaf = pick_leaf<77>((int)kind, subset, check); red = reduce4_kernel<77>; red16 = reduce16_kernel<77>; }
  TORCH_CHECK(leaf != nullptr, "b3_u128: no kernel for this configuration");
  TORCH_CHECK(nslots >= 1 && nslots < (1ll << 31) && N >= 1 && N < (1ll << 31) && M >= 1, "b3_u128: sizes");
  const int64_t nchunks = (nslots + 7) / 8, ntasks = (nchunks + 31) / 32;
  TORCH_CHECK(grid >= 1 && grid <= 65535, "b3_u128: grid");
  TORCH_CHECK(rblock >= 32 && rblock <= 256 && (rblock & (rblock - 1)) == 0, "b3_u128: rblock");
  TORCH_CHECK(final_n >= 1 && final_n <= 1024, "b3_u128: final_n (the last tree level runs in one block of 256 x 4)");
  const int smem = 0;
  if (kind == 4) {
    TORCH_CHECK(red16 != nullptr && b16 >= 8 && b16 <= 256 && (b16 & (b16 - 1)) == 0 && 4 * b16 >= rblock, "b3_u128: b16");
  } else {
    red16 = nullptr;
  }
  Cfg c{leaf, red, (const Mat*)tab, (const u32*)first, (int)M, (u32)nslots, (u32)N, (u32)nchunks, (u32)ntasks,
        (u32*)b0, (u32*)b1, (u32*)outp, (u32*)errp, (int)grid, (int)rblock, (u32)one, smem, (int)final_n, red16, b16};
  cfgs.push_back(c);
  return (int64_t)cfgs.size() - 1;
}
// part: 0 = the whole challenge, 1 = the leaf kernel only, 2 = the tree only (diagnostics of the same kernels)
void launch_part(int64_t h, int64_t seed, int64_t part) {
  const Cfg& c = cfgs[h];
  const u64 key = mix64((u64)seed + GOLD);
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  if (part != 2)
    c.leaf<<<c.grid, 128, c.smem, st>>>(c.tab, c.first, c.M, c.nslots, c.N, c.nchunks, c.ntasks, key, c.one, c.b0, c.out, c.err);
  if (part == 1) return;
  u32 n = c.nchunks;
  u32 *in = c.b0, *nxt = c.b1;
  while (n > 1) {                                       // 4 values per thread; the last level in one block of 256
    if (c.red16 && n > 4u * (u32)c.final_n) {          // r13: 16 values per thread (block b16) while n > 4 final_n
      const u32 B = (u32)c.b16, G = 16u * B, ng = (n + G - 1) / G;
      c.red16<<<ng, B, B * 41 * 4, st>>>(in, n, key, c.one, nxt, c.out);
      u32* tmp = in; in = nxt; nxt = tmp; n = ng;
      continue;
    }
    const u32 B = n > (u32)c.final_n ? (u32)c.rblock : 256u, G = 4u * B, ng = (n + G - 1) / G;
    c.red<<<ng, B, B * 9 * 4, st>>>(in, n, key, c.one, nxt, c.out);
    u32* tmp = in; in = nxt; nxt = tmp; n = ng;
  }
}
void launch(int64_t h, int64_t seed) { launch_part(h, seed, 0); }
std::vector<int64_t> cfg_info(int64_t h) {
  const Cfg& c = cfgs[h];
  cudaFuncAttributes a; cudaFuncGetAttributes(&a, (const void*)c.leaf);
  int nb = 0; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, (const void*)c.leaf, 128, c.smem);
  return {a.numRegs, nb, c.grid, 128, (int64_t)a.localSizeBytes};
}
int64_t occupancy(int64_t h) {
  int nb = 0; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, (const void*)cfgs[h].leaf, 128, cfgs[h].smem); return nb;
}
""".replace("ROUNDS2", gen_rounds2()).replace("ROUNDS", gen_rounds())

CPP_DECL = r"""
#include <vector>
int64_t make_cfg(int64_t addv, int64_t kind, int64_t subset, int64_t check, int64_t tab, int64_t first, int64_t M,
                 int64_t nslots, int64_t N, int64_t b0, int64_t b1, int64_t outp, int64_t errp, int64_t grid, int64_t rblock,
                 int64_t one, int64_t final_n);
void launch(int64_t h, int64_t seed);
void launch_part(int64_t h, int64_t seed, int64_t part);
std::vector<int64_t> cfg_info(int64_t h);
int64_t occupancy(int64_t h);
"""

_ext = None
def ext():
    global _ext
    if _ext is None:
        from torch.utils.cpp_extension import load_inline
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
        tag = hashlib.sha1((CUDA_SRC + CPP_DECL).encode()).hexdigest()[:10]
        bdir = f"{BUILD}/{tag}"; os.makedirs(bdir, exist_ok=True)
        _ext = load_inline(name=f"b3_u128_ext_{tag}", cpp_sources=CPP_DECL, cuda_sources=CUDA_SRC,
                           functions=["make_cfg", "launch", "launch_part", "cfg_info", "occupancy"],
                           extra_cuda_cflags=["-O3", "-std=c++20"], build_directory=bdir, verbose=False)
    return _ext

class Launcher:
    def __init__(self, table, S=None, check=True, addv=1, kind=0, bps=0, rblock=128, final_n=1024, grid_n=0, b16=0):
        assert addv in (1, 5, 13, 29, 45, 77) and kind in (0, 2, 3, 4) and (kind in (0, 4) or addv in (13, 29))
        assert kind != 4 or addv in (13, 77)
        b16 = b16 or rblock
        assert b16 in (8, 16, 32, 64, 128, 256) and 4 * b16 >= rblock      # level-1 output fits b1 (sized for reduce4)
        kind_arg = kind | (b16 << 8)
        assert all(rb % 128 == 0 and rb >= 128 for rb in table.rb)
        assert all(b % 256 == 0 for b in table.base)                     # 16-byte loads stay aligned
        nslots = table.N if S is None else int(S)
        assert 1 <= nslots < 2 ** 31
        nchunks = -(-nslots // 8); ntasks = -(-nchunks // 32)
        nsm = torch.cuda.get_device_properties(0).multi_processor_count
        self.b0 = torch.zeros(nchunks * 8, dtype=torch.int32, device="cuda")
        self.b1 = torch.zeros(max(1, -(-nchunks // (4 * rblock))) * 8, dtype=torch.int32, device="cuda")   # tree level 1
        self.misc = torch.zeros(64, dtype=torch.int32, device="cuda")                  # out [0, 8), err [32]
        self.out = self.misc[:8]
        assert self.b0.data_ptr() % 32 == 0 and self.b1.data_ptr() % 32 == 0 and self.misc.data_ptr() % 32 == 0
        e = ext()
        h0 = e.make_cfg(addv, kind_arg, int(S is not None), int(check), table.mats.data_ptr(), table.first.data_ptr(), table.M,
                        nslots, table.N, self.b0.data_ptr(), self.b1.data_ptr(), self.misc.data_ptr(),
                        self.misc[32:].data_ptr(), 1, rblock, 1, final_n)
        occ = e.occupancy(h0)
        assert occ >= 1
        per_sm = occ if not bps else min(bps, occ)
        wtasks = ntasks if kind in (0, 4) else -(-nchunks // 64)         # warp tasks: 32 chunks (kind 0, 4) or 64 (2, 3)
        grid = max(1, min(-(-wtasks // 4), per_sm * nsm))
        if grid_n: grid = min(grid, int(grid_n))                          # test variants: several tasks per warp
        self.h = e.make_cfg(addv, kind_arg, int(S is not None), int(check), table.mats.data_ptr(), table.first.data_ptr(), table.M,
                            nslots, table.N, self.b0.data_ptr(), self.b1.data_ptr(), self.misc.data_ptr(),
                            self.misc[32:].data_ptr(), grid, rblock, 1, final_n)
        self.table, self.nslots, self.nchunks, self.grid = table, nslots, nchunks, grid
        h = self.h
        self.launch = lambda seed: e.launch(h, seed)
    def launch_part(self, seed, part):
        ext().launch_part(self.h, seed, part)
    def response(self, seed):
        ext().launch(self.h, seed)
        return core_b3.words_hex(self.out.cpu().numpy().view(np.uint32))
    def error(self):
        return int(self.misc[32].item()) & 0xFFFFFFFF
    def info(self):
        regs, nb, grid, block, local = ext().cfg_info(self.h)
        return dict(regs=regs, blocks_per_sm=nb, grid=grid, block=block, local_bytes=local)

def make(table, variant, S=None, check=True):
    assert variant in VARIANTS, variant
    return Launcher(table, S=S, check=check, **CFG[variant])

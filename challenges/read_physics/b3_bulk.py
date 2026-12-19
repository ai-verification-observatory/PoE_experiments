# b3_bulk: the bulk track of the BLAKE3 challenge-response optimisation (README.md).
# Response: the standard BLAKE3 keyed hash (first 32 bytes) of every MLP matrix in table order, with core_b3's key words;
# bit-identical to core_b3.bulk_reference.
# Design (best variant mix5p_k16_l2; measurements in results/b3_bulk.jsonl):
#   leaf kernel   one thread per K = 16 consecutive 1024-byte chunks (an aligned subtree of BLAKE3's tree): 16
#                 compressions per chunk with the next 64-byte block loaded into registers while the current one is
#                 compressed (ld.global.L2::256B: L2 prefetch-size hint), then the in-thread parent merges (BLAKE3's
#                 chaining-value stack, kept in shared memory); one chaining value per thread to global memory (FUSE:
#                 one per CTA after core_b3's in-block tree), or the hash itself if the message is one thread's subtree
#   reduce        core_b3's reduce kernel (groups of 2048 chaining values per CTA), launched until one value is left
#   compression   fully unrolled 7 rounds with the message schedule baked in at generation time (permutations are
#                 register renaming). MODE 7: a + x as IMAD with an opaque kernel parameter one = 1, + b and the c-adds
#                 as plain adds that ptxas then places on IMAD.IADD, rotations by 16 and 8 as single-source PRMT: the
#                 ALU pipe carries only 32 LOP3 + 16 SHF + 16 PRMT per round, the FMA pipe 16 IMAD + 32 IMAD.IADD.
#                 The kernel then runs at the 700 W power cap (~1.8-1.85 GHz), so energy per compression, not the
#                 ALU-pipe count, sets the speed.
# The BLAKE3 G function, round order and message permutation follow Pearl Research Labs' CUDA code as used in core_b3
# (miner/pearl-gemm/csrc/blake3/blake3.cuh, commit d7c517d, ISC License, Copyright (c) 2025-2026 Pearl Research Labs).
import os, sys, hashlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import core_b3

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = f"{HERE}/build/b3_bulk"
U = None

# variant: (MODE, LD, K, block, min blocks per SM for __launch_bounds__, FUSE)
#   FUSE 1 = the leaf kernel also reduces its CTA's BLK chaining values (core_b3's in-block tree) to one per CTA
#   MODE 0 = plain C adds (ptxas picks IADD3 / IMAD.IADD), 1 = every add forced to IMAD (opaque one),
#   4 = the a-adds forced to IMAD, the c-adds left to ptxas; 5 = only a + x forced (a + x + b: IMAD then ptxas);
#   6 / 7 = 4 / 5 with the rotations by 16 and 8 as single-source PRMT; 8 = 7 with the rotation by 16 of the even
#   G's (4 per round) as IMAD.WIDE.U32 + add on the FMA pipe (60 ALU-pipe instructions per round); 9 / 10 = 7 with
#   the a-adds of G 0 and 4 / of G 0 of each round as plain 3-input adds (IADD3: 68 / 66 ALU-pipe, fewer instructions)
#   LD 1 = ld.global.v4 (L1 allocate), 2 = ld.global.L2::256B.v4 (L2 prefetch-size hint), 4 = 2 plus a
#   prefetch.global.L2 of the 128-byte line 256 bytes ahead of the block pair being loaded
CFG = {
    "mix5p_k16_l2": (7, 2, 16, 128, 4, 0),     # best (final)
    "mix5p_f16": (7, 2, 16, 128, 4, 1),        # + in-CTA tree in the leaf kernel (no gain)
    "imad_k16_l2": (1, 2, 16, 128, 4, 0),      # every add on IMAD with 3 register reads
    "iadd_k16": (0, 1, 16, 128, 4, 0),         # ptxas's adds (80 ALU-pipe per round), no L2 hint
}
VARIANTS = list(CFG) + ["base"]          # base = core_b3.Bulk (P=1, ld=1, block=256), the starting point

PERM = core_b3.PERM
GIDX = [(0, 4, 8, 12), (1, 5, 9, 13), (2, 6, 10, 14), (3, 7, 11, 15), (0, 5, 10, 15), (1, 6, 11, 12), (2, 7, 8, 13),
        (3, 4, 9, 14)]

def schedule():
    # message word of slot i in round r: round r uses block_r[i] = block_{r-1}[PERM[i]] (core_b3's BLAKE3_PERMUTE)
    s = [list(range(16))]
    for _ in range(6): s.append([s[-1][PERM[i]] for i in range(16)])
    return s

def rounds_src():
    out = []
    for sg in schedule():
        for g, (a, b, c, d) in enumerate(GIDX):
            out.append(f"G(s{a}, s{b}, s{c}, s{d}, m[{sg[2 * g]}], m[{sg[2 * g + 1]}], {g});")
    return " \\\n  ".join(out)

DEV_SRC = r"""
#include <cuda_runtime.h>
#include <stdint.h>
typedef unsigned long long u64; typedef unsigned int u32;
#define KEYC 0x2545F4914F6CDD1DULL
#define F_CHUNK_START 1u
#define F_CHUNK_END 2u
#define F_PARENT 4u
#define F_ROOT 8u
#define F_KEYED 16u

__host__ __device__ __forceinline__ u64 mix64(u64 x) {
  x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33; return x;
}
__device__ __forceinline__ u32 madd(u32 x, u32 y, u32 one) {
  u32 r; asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(x), "r"(one), "r"(y)); return r;
}
__device__ __forceinline__ u32 rotr(u32 x, int n) { return __funnelshift_r(x, x, n); }
// right rotations by 16 and 8 as single-source byte permutes (PRMT x, sel, RZ: one register read instead of two)
__device__ __forceinline__ u32 rotr16p(u32 x) { u32 r; asm("prmt.b32 %0, %1, 0, 0x1032;" : "=r"(r) : "r"(x)); return r; }
// rotation by 16 on the FMA pipe: IMAD.WIDE.U32 x * 2^16 = {x << 16, x >> 16}, then lo + hi (disjoint bits; ptxas
// puts the add on IMAD.IADD while the ALU pipe is the busier one)
__device__ __forceinline__ u32 rotr16w(u32 x) {
  u64 w; asm("mul.wide.u32 %0, %1, 65536;" : "=l"(w) : "r"(x)); return (u32)w + (u32)(w >> 32);
}
__device__ __forceinline__ u32 rotr8p(u32 x) { u32 r; asm("prmt.b32 %0, %1, 0, 0x0321;" : "=r"(r) : "r"(x)); return r; }

// BLAKE3's G (Pearl Research Labs' round order, ISC License); MODE 1: adds on the FMA pipe (IMAD with opaque one)
template <int MODE, int GI> __device__ __forceinline__ void gfun(u32& a, u32& b, u32& c, u32& d, u32 x, u32 y, u32 one) {
  if (MODE == 9 || MODE == 10) {         // MODE 7, but in G 0 and 4 (MODE 9) or G 0 (MODE 10) of each round the
                                         // a-adds are plain 3-input adds (IADD3 on the ALU pipe: fewer instructions)
    const bool plain = MODE == 9 ? (GI == 0 || GI == 4) : GI == 0;
    a = plain ? a + b + x : madd(a, x, one) + b; d = rotr16p(d ^ a); c = c + d; b = rotr(b ^ c, 12);
    a = plain ? a + b + y : madd(a, y, one) + b; d = rotr8p(d ^ a);  c = c + d; b = rotr(b ^ c, 7);
  } else if (MODE == 8) {                // MODE 7; in the even G's of a round the rotation by 16 runs on the FMA pipe
    a = madd(a, x, one) + b;
    d = (GI & 1) == 0 ? rotr16w(d ^ a) : rotr16p(d ^ a);
    c = c + d; b = rotr(b ^ c, 12);
    a = madd(a, y, one) + b; d = rotr8p(d ^ a);  c = c + d; b = rotr(b ^ c, 7);
  } else if (MODE == 0) {
    a = a + b + x; d = rotr(d ^ a, 16); c = c + d; b = rotr(b ^ c, 12);
    a = a + b + y; d = rotr(d ^ a, 8);  c = c + d; b = rotr(b ^ c, 7);
  } else if (MODE == 5) {                // a + x forced to IMAD, + b and the c-adds left to ptxas
    a = madd(a, x, one) + b; d = rotr(d ^ a, 16); c = c + d; b = rotr(b ^ c, 12);
    a = madd(a, y, one) + b; d = rotr(d ^ a, 8);  c = c + d; b = rotr(b ^ c, 7);
  } else if (MODE == 6) {                // MODE 4 with PRMT rotations by 16 and 8
    a = madd(madd(a, x, one), b, one); d = rotr16p(d ^ a); c = c + d; b = rotr(b ^ c, 12);
    a = madd(madd(a, y, one), b, one); d = rotr8p(d ^ a);  c = c + d; b = rotr(b ^ c, 7);
  } else if (MODE == 7) {                // MODE 5 with PRMT rotations by 16 and 8
    a = madd(a, x, one) + b; d = rotr16p(d ^ a); c = c + d; b = rotr(b ^ c, 12);
    a = madd(a, y, one) + b; d = rotr8p(d ^ a);  c = c + d; b = rotr(b ^ c, 7);
  } else if (MODE == 4) {                // a-adds forced to IMAD, c-adds left to ptxas
    a = madd(madd(a, x, one), b, one); d = rotr(d ^ a, 16); c = c + d; b = rotr(b ^ c, 12);
    a = madd(madd(a, y, one), b, one); d = rotr(d ^ a, 8);  c = c + d; b = rotr(b ^ c, 7);
  } else {
    a = madd(madd(a, x, one), b, one); d = rotr(d ^ a, 16); c = madd(c, d, one); b = rotr(b ^ c, 12);
    a = madd(madd(a, y, one), b, one); d = rotr(d ^ a, 8);  c = madd(c, d, one); b = rotr(b ^ c, 7);
  }
}
#define B3_ROUNDS \
  @ROUNDS@

// one BLAKE3 compression of a full 64-byte block: cv <- first 8 words of compress(cv, m, counter = ctr, 64, flags)
template <int MODE> __device__ __forceinline__ void compress(const u32 (&m)[16], u32 (&cv)[8], u32 ctr, u32 flags, u32 one) {
  u32 s0 = cv[0], s1 = cv[1], s2 = cv[2], s3 = cv[3], s4 = cv[4], s5 = cv[5], s6 = cv[6], s7 = cv[7];
  u32 s8 = 0x6A09E667u, s9 = 0xBB67AE85u, s10 = 0x3C6EF372u, s11 = 0xA54FF53Au;
  u32 s12 = ctr, s13 = 0u, s14 = 64u, s15 = flags;
#define G(a, b, c, d, x, y, gi) gfun<MODE, gi>(a, b, c, d, x, y, one)
  B3_ROUNDS
#undef G
  cv[0] = s0 ^ s8; cv[1] = s1 ^ s9; cv[2] = s2 ^ s10; cv[3] = s3 ^ s11;
  cv[4] = s4 ^ s12; cv[5] = s5 ^ s13; cv[6] = s6 ^ s14; cv[7] = s7 ^ s15;
}

template <int LD> __device__ __forceinline__ void ld16(const char* p, u32& a, u32& b, u32& c, u32& d) {
  if (LD == 2 || LD == 4) asm volatile("ld.global.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "l"(p));
  else asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "l"(p));
}
// one 64-byte block; p == nullptr (only after a failed bounds check) gives zeros
template <int LD, bool CHECK> __device__ __forceinline__ void ld_block(const char* p, u32 (&w)[16]) {
  if (CHECK && p == nullptr) {
    #pragma unroll
    for (int i = 0; i < 16; i++) w[i] = 0u;
    return;
  }
  #pragma unroll
  for (int i = 0; i < 4; i++) ld16<LD>(p + 16 * i, w[4 * i], w[4 * i + 1], w[4 * i + 2], w[4 * i + 3]);
}
__device__ __forceinline__ int find_mat(const u32* __restrict__ fchunk, int M, u32 c) {
  int lo = 0, hi = M;                       // fchunk[0] = 0 <= c < fchunk[M] = nchunks
  while (hi - lo > 1) { int mid = (lo + hi) >> 1; if (__ldg(fchunk + mid) <= c) lo = mid; else hi = mid; }
  return lo;
}
// address of chunk c in matrix m; CHECK: m and c must be consistent, else the error flag and nullptr
template <bool CHECK> __device__ __forceinline__ const char* chunk_ptr(const u64* __restrict__ mbase,
    const u32* __restrict__ fchunk, int M, int m, u32 c, u32* err) {
  if (CHECK && ((m < 0) | (m >= M))) { atomicOr(err, 2u); return nullptr; }
  const u32 f0 = __ldg(fchunk + m);
  if (CHECK && ((c < f0) | (c >= __ldg(fchunk + m + 1)))) { atomicOr(err, 2u); return nullptr; }
  return (const char*)__ldg(mbase + m) + (u64)(c - f0) * 1024ull;
}

// core_b3's tree reduce (in-CTA levels over v chaining values, 9-word stride; all threads must call it)
template <int MODE> __device__ __forceinline__ void parent_cv(const u32* l, const u32* r, const u32 (&kw)[8], u32 (&o)[8],
                                                              bool root, u32 one) {
  u32 m[16];
  #pragma unroll
  for (int i = 0; i < 8; i++) { m[i] = l[i]; m[8 + i] = r[i]; o[i] = kw[i]; }
  compress<MODE>(m, o, 0u, F_KEYED | F_PARENT | (root ? F_ROOT : 0u), one);
}
template <int MODE> __device__ __forceinline__ void tree_reduce(u32* tree, u32 v, const u32 (&kw)[8], bool top, u32* dst, u32 one) {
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
    if (act) parent_cv<MODE>(l, r, kw, o, top && nn == 1u, one);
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
// leaf kernel: thread u hashes chunks [u K, min(u K + K, nchunks)) and merges them into one chaining value (BLAKE3's
// left-balanced subtree; the CV stack lives in shared memory, [LOGK][8][BLK] words); gout[u] (8 words), or out if
// nunits == 1 (then the last compression carries ROOT)
template <int MODE, int LD, int K, int LOGK, int BLK, int MINB, bool FUSE, bool CHECK>
__global__ void __launch_bounds__(BLK, MINB) leaf_kernel(const u64* __restrict__ mbase, const u32* __restrict__ fchunk,
    int M, u32 nchunks, u32 nunits, u64 key, u32 one, u32* __restrict__ gout, u32* __restrict__ out, u32* err) {
  extern __shared__ u32 stk[];
  __shared__ u32 skw[8];
  if (threadIdx.x < 4) {
    const u64 x = mix64(key ^ ((u64)(threadIdx.x + 1) * KEYC));
    skw[2 * threadIdx.x] = (u32)x; skw[2 * threadIdx.x + 1] = (u32)(x >> 32);
  }
  __syncthreads();
  __shared__ u32 tree[FUSE ? BLK * 9 : 1];
  const u32 u = blockIdx.x * BLK + threadIdx.x;
  if (!FUSE && u >= nunits) return;
  const bool single = nunits == 1u;
  u32 cv[8];
  if (u < nunits) {
  const u32 c0 = u * (u32)K;                       // < nchunks (u < nunits = ceil(nchunks / K)); host: nchunks + K < 2^32
  const u32 n = min((u32)K, nchunks - c0);
  int m = find_mat(fchunk, M, c0);
  const char* p = chunk_ptr<CHECK>(mbase, fchunk, M, m, c0, err);
  u32 A[16], B[16];
  ld_block<LD, CHECK>(p, A);
  int sp = 0;
  for (u32 i = 0; i < n; i++) {
    const u32 c = c0 + i;
    const char* pn = nullptr;
    if (i + 1 < n) {
      const u32 cn = c + 1;
      while (m + 1 < M && cn >= __ldg(fchunk + m + 1)) m++;
      pn = chunk_ptr<CHECK>(mbase, fchunk, M, m, cn, err);
    }
    #pragma unroll
    for (int k = 0; k < 8; k++) cv[k] = skw[k];
    const u32 rootc = (single && n == 1u) ? F_ROOT : 0u;
    #pragma unroll 1
    for (u32 jj = 0; jj < 8; jj++) {
      if (LD == 4 && !(CHECK && p == nullptr)) {
        // L2 prefetch of the line 256 bytes ahead: chunk offset 128 jj + 256 (< 1024: this chunk) or the next chunk's
        // offset 128 jj - 768 (< 128; none after the unit's last chunk)
        const u32 off = 128 * jj + 256;
        const char* q = off < 1024u ? p + off : (pn != nullptr ? pn + (off - 1024u) : nullptr);
        if (q != nullptr) asm volatile("prefetch.global.L2 [%0];" :: "l"(q));
      }
      ld_block<LD, CHECK>((CHECK && p == nullptr) ? nullptr : p + 128 * jj + 64, B);
      compress<MODE>(A, cv, c, F_KEYED | (jj == 0 ? F_CHUNK_START : 0u), one);
      // block 2 jj + 2, or block 0 of the next chunk, or (last chunk of the unit) a redundant reload of block 0
      const char* q = jj < 7 ? ((CHECK && p == nullptr) ? nullptr : p + 128 * jj + 128) : (pn != nullptr ? pn : p);
      ld_block<LD, CHECK>(q, A);
      compress<MODE>(B, cv, c, F_KEYED | (jj == 7 ? (F_CHUNK_END | rootc) : 0u), one);
    }
    p = pn;
    // BLAKE3's stack merge: after chunk count done, merge while done is even
    u32 done = i + 1;
    while ((done & 1u) == 0u) {
      if (CHECK && sp <= 0) { atomicOr(err, 4u); break; }
      sp--;
      u32 msg[16];
      #pragma unroll
      for (int k = 0; k < 8; k++) { msg[k] = stk[(sp * 8 + k) * BLK + threadIdx.x]; msg[8 + k] = cv[k]; cv[k] = skw[k]; }
      const bool root = single && (i + 1 == n) && sp == 0;
      compress<MODE>(msg, cv, 0u, F_KEYED | F_PARENT | (root ? F_ROOT : 0u), one);
      done >>= 1;
    }
    if (i + 1 < n) {
      if (CHECK && sp >= LOGK) { atomicOr(err, 4u); }
      else {
        #pragma unroll
        for (int k = 0; k < 8; k++) stk[(sp * 8 + k) * BLK + threadIdx.x] = cv[k];
        sp++;
      }
    }
  }
  // a partial last subtree: fold the remaining stack from the top down
  while (sp > 0) {
    sp--;
    u32 msg[16];
    #pragma unroll
    for (int k = 0; k < 8; k++) { msg[k] = stk[(sp * 8 + k) * BLK + threadIdx.x]; msg[8 + k] = cv[k]; cv[k] = skw[k]; }
    compress<MODE>(msg, cv, 0u, F_KEYED | F_PARENT | ((single && sp == 0) ? F_ROOT : 0u), one);
  }
  if (!FUSE) {
    u32* dst = single ? out : gout + (u64)u * 8;
    #pragma unroll
    for (int k = 0; k < 8; k++) dst[k] = cv[k];
  } else {
    #pragma unroll
    for (int k = 0; k < 8; k++) tree[threadIdx.x * 9 + k] = cv[k];
  }
  }  // u < nunits
  if (FUSE) {
    // the CTA's subtree: its v = min(BLK, nunits - blockIdx.x BLK) >= 1 chaining values (aligned, BLK a power of two)
    // -> gout[blockIdx.x], or the hash if this is the only CTA (nunits == 1: the thread already applied ROOT, v = 1)
    __syncthreads();
    u32 kw[8];
    #pragma unroll
    for (int k = 0; k < 8; k++) kw[k] = skw[k];
    const u32 v = min((u32)BLK, nunits - blockIdx.x * BLK);
    tree_reduce<MODE>(tree, v, kw, gridDim.x == 1, gridDim.x == 1 ? out : gout + (u64)blockIdx.x * 8, one);
  }
}

// core_b3's tree reduce and reduce kernel (one tree level of groups of 2 blockDim.x chaining values per CTA, then the
// in-CTA levels), with this file's compression
template <int MODE>
__global__ void __launch_bounds__(1024) reduce_kernel(const u32* __restrict__ in, u32 n, u64 key, u32 one, u32* gout, u32* out) {
  extern __shared__ u32 tree[];
  u32 kw[8];
  #pragma unroll
  for (int j = 0; j < 4; j++) { const u64 x = mix64(key ^ ((u64)(j + 1) * KEYC)); kw[2 * j] = (u32)x; kw[2 * j + 1] = (u32)(x >> 32); }
  const u32 GS = 2 * blockDim.x, base = blockIdx.x * GS, v = min(GS, n - base), n1 = (v + 1) >> 1;
  const bool top = gridDim.x == 1;
  const u32 t = threadIdx.x;
  if (t < (v >> 1)) {
    u32 o[8];
    parent_cv<MODE>(in + (u64)(base + 2 * t) * 8, in + (u64)(base + 2 * t + 1) * 8, kw, o, top && n1 == 1u, one);
    #pragma unroll
    for (int i = 0; i < 8; i++) tree[t * 9 + i] = o[i];
  } else if ((v & 1u) && t == (v >> 1)) {
    #pragma unroll
    for (int i = 0; i < 8; i++) tree[t * 9 + i] = in[(u64)(base + v - 1) * 8 + i];
  }
  __syncthreads();
  tree_reduce<MODE>(tree, n1, kw, top, top ? out : gout + (u64)blockIdx.x * 8, one);
}
"""

HOST_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <vector>
#define GOLD 0x9E3779B97F4A7C15ULL
typedef void (*LFn)(const u64*, const u32*, int, u32, u32, u64, u32, u32*, u32*, u32*);
typedef void (*RFn)(const u32*, u32, u64, u32, u32*, u32*);
struct Cfg { LFn fn; RFn rfn; const u64* mbase; const u32* fchunk; int M; u32 nchunks, nunits; u32 *b0, *b1, *out, *err;
             int grid, block, smem, fuse; };
static std::vector<Cfg> cfgs;
static LFn pick_leaf(int idx, bool check) {
  switch (idx) {
@LEAF_CASES@
    default: return nullptr;
  }
}
static RFn pick_reduce(int idx) {
  switch (idx) {
@RED_CASES@
    default: return nullptr;
  }
}
int64_t make_cfg(int64_t idx, int64_t check, int64_t mbase, int64_t fchunk, int64_t M, int64_t nchunks, int64_t nunits,
                 int64_t b0, int64_t b1, int64_t outp, int64_t errp, int64_t grid, int64_t block, int64_t smem, int64_t fuse) {
  LFn fn = pick_leaf((int)idx, check != 0); RFn rfn = pick_reduce((int)idx);
  TORCH_CHECK(fn != nullptr && rfn != nullptr, "b3_bulk: no kernel for this configuration");
  TORCH_CHECK(grid >= 1 && grid < (1ll << 31) && nunits >= 1 && nchunks >= 1 && nchunks < (1ll << 32), "b3_bulk: grid / chunks");
  TORCH_CHECK(smem >= 0 && smem <= 48 * 1024, "b3_bulk: shared memory");
  Cfg c{fn, rfn, (const u64*)mbase, (const u32*)fchunk, (int)M, (u32)nchunks, (u32)nunits, (u32*)b0, (u32*)b1, (u32*)outp,
        (u32*)errp, (int)grid, (int)block, (int)smem, (int)fuse};
  cfgs.push_back(c);
  return (int64_t)cfgs.size() - 1;
}
void launch(int64_t h, int64_t seed) {
  const Cfg& c = cfgs[h];
  const u64 key = mix64((u64)seed + GOLD);
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  c.fn<<<c.grid, c.block, c.smem, st>>>(c.mbase, c.fchunk, c.M, c.nchunks, c.nunits, key, 1u, c.b0, c.out, c.err);
  u32 n = c.fuse ? (u32)c.grid : c.nunits;           // chaining values the leaf kernel wrote
  u32 *in = c.b0, *nxt = c.b1;
  const u32 rblock = 1024;
  while (n > 1) {
    const u32 G = 2u * rblock, ng = (n + G - 1) / G;
    c.rfn<<<ng, rblock, rblock * 9 * 4, st>>>(in, n, key, 1u, nxt, c.out);
    u32* tmp = in; in = nxt; nxt = tmp; n = ng;
  }
}
std::vector<int64_t> cfg_info(int64_t h) {
  const Cfg& c = cfgs[h];
  cudaFuncAttributes a; cudaFuncGetAttributes(&a, (const void*)c.fn);
  int nb = 0; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, (const void*)c.fn, c.block, c.smem);
  return {a.numRegs, nb, c.grid, c.block, (int64_t)a.localSizeBytes, c.smem};
}
"""

CPP_DECL = r"""
#include <vector>
int64_t make_cfg(int64_t idx, int64_t check, int64_t mbase, int64_t fchunk, int64_t M, int64_t nchunks, int64_t nunits,
                 int64_t b0, int64_t b1, int64_t outp, int64_t errp, int64_t grid, int64_t block, int64_t smem, int64_t fuse);
void launch(int64_t h, int64_t seed);
std::vector<int64_t> cfg_info(int64_t h);
"""

def _logk(K):
    assert K >= 2 and K & (K - 1) == 0, K
    return K.bit_length() - 1

def leaf_targs(name, check):
    mode, ld, K, blk, minb, fuse = CFG[name]
    return f"{mode}, {ld}, {K}, {_logk(K)}, {blk}, {minb}, {'true' if fuse else 'false'}, {'true' if check else 'false'}"

def cuda_source():
    dev = DEV_SRC.replace("@ROUNDS@", rounds_src())
    names = list(CFG)
    leaf = "\n".join(f"    case {i}: return check ? leaf_kernel<{leaf_targs(n, True)}> : leaf_kernel<{leaf_targs(n, False)}>;"
                     for i, n in enumerate(names))
    red = "\n".join(f"    case {i}: return reduce_kernel<{CFG[n][0]}>;" for i, n in enumerate(names))
    return dev + HOST_SRC.replace("@LEAF_CASES@", leaf).replace("@RED_CASES@", red)

_ext = None
def ext():
    global _ext
    if _ext is None:
        from torch.utils.cpp_extension import load_inline
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
        src = cuda_source()
        tag = hashlib.sha1((src + CPP_DECL).encode()).hexdigest()[:10]
        bdir = f"{BUILD}/{tag}"; os.makedirs(bdir, exist_ok=True)
        _ext = load_inline(name=f"b3_bulk_ext_{tag}", cpp_sources=CPP_DECL, cuda_sources=src,
                           functions=["make_cfg", "launch", "cfg_info"],
                           extra_cuda_cflags=["-O3", "-std=c++20"], build_directory=bdir, verbose=False)
    return _ext

class Bulk:
    def __init__(self, table, name, check=True):
        mode, ld, K, blk, minb, fuse = CFG[name]
        assert blk in (64, 128, 256) and K in (2, 4, 8, 16, 32)
        fc = core_b3.bulk_chunks(table)                     # asserts every matrix is a multiple of 1024 bytes
        nchunks = fc[-1]
        assert 1 <= nchunks and nchunks + K < 2 ** 32
        assert len(fc) == table.M + 1 and fc[0] == 0 and all(fc[i] < fc[i + 1] for i in range(table.M))
        for m in range(table.M):
            assert table.base[m] > 0 and table.base[m] % 16 == 0, m
            assert (fc[m + 1] - fc[m]) * 1024 == table.rows[m] * table.rb[m], m
        if table.tensors is not None:
            for m, t in enumerate(table.tensors):
                assert t.is_cuda and t.is_contiguous() and t.data_ptr() == table.base[m], m
                assert t.numel() * t.element_size() == (fc[m + 1] - fc[m]) * 1024, m
        nunits = -(-nchunks // K)
        grid = -(-nunits // blk)
        assert 1 <= grid < 2 ** 31
        smem = _logk(K) * 8 * blk * 4
        assert smem <= 48 * 1024
        self.table, self.name, self.check, self.nchunks, self.nunits = table, name, check, nchunks, nunits
        self.mbase = torch.tensor(np.array(table.base, dtype=np.uint64).view(np.int64), device="cuda")
        self.fchunk = torch.from_numpy(np.array(fc, dtype=np.uint32).view(np.int32)).to("cuda")
        nout = grid if fuse else nunits                     # chaining values written by the leaf kernel
        self.b0 = torch.zeros(nout * 8, dtype=torch.int32, device="cuda")
        self.b1 = torch.zeros(max(1, -(-nout // 2048)) * 8, dtype=torch.int32, device="cuda")
        self.misc = torch.zeros(64, dtype=torch.int32, device="cuda")                  # out [0, 8), err [32]
        self.out = self.misc[:8]
        idx = list(CFG).index(name)
        self.h = ext().make_cfg(idx, int(check), self.mbase.data_ptr(), self.fchunk.data_ptr(), table.M, nchunks, nunits,
                                self.b0.data_ptr(), self.b1.data_ptr(), self.misc.data_ptr(), self.misc[32:].data_ptr(),
                                grid, blk, smem, int(fuse))
        h = self.h; e = ext()
        self.launch = lambda seed: e.launch(h, seed)
    def response(self, seed):
        ext().launch(self.h, seed)
        return core_b3.words_hex(self.out.cpu().numpy().view(np.uint32))
    def error(self):
        return int(self.misc[32].item()) & 0xFFFFFFFF
    def info(self):
        regs, nb, grid, block, local, smem = ext().cfg_info(self.h)
        mode, ld, K, blk, minb, fuse = CFG[self.name]
        return dict(regs=regs, blocks_per_sm=nb, grid=grid, block=block, local_bytes=local, smem=smem, K=K, mode=mode, ld=ld,
                    fuse=fuse)

def make(table, variant, S=None, check=True):
    assert variant in VARIANTS, variant
    if variant == "base":
        return core_b3.Bulk(table, check=check, P=1, ld=1, block=256)
    return Bulk(table, variant, check=check)

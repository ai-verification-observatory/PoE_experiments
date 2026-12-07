# core_b3: the sparse row challenge and the bulk read of core.py with a collision-resistant response: the standard keyed
# BLAKE3 hash instead of the NH sum. The verifier must not see plaintext weights (NH sums are linear in them), and the
# response must be collision resistant for the prover and the verifier, who both know the key: so every challenged byte
# goes through BLAKE3 itself (no universal-hash front end, no XOR of leaf hashes, which Bellare-Micciancio's XHASH attack
# breaks).
#   challenge   response = BLAKE3 keyed hash (key words from the challenge seed) of the challenged units concatenated in
#               slot order (U = 32 / 64 / 128 bytes per unit; core.py's rows and units): 1024-byte chunks (chunk counter =
#               chunk index), then BLAKE3's binary tree of parent nodes; first 32 output bytes
#   bulk        the same of every MLP matrix of the table in table order
# 2026-11-04: an earlier version XORed per-unit leaves (job 3996, rows without the construction field); not collision
# resistant, superseded. The BLAKE3 round and permutation are Pearl Research Labs' CUDA code
# (miner/pearl-gemm/csrc/blake3/blake3.cuh, commit d7c517d, ISC License, Copyright (c) 2025-2026 Pearl Research Labs),
# used verbatim on plain register arrays. The numpy reference is checked against every official BLAKE3 test vector
# (keyed_hash, 0 ... 102400-byte inputs, multi-chunk trees included; common/blake3_test_vectors.json).
# From the repository root (PYTHONPATH=., POE_MODEL_CACHE set; one H100 80GB):
#   python memory_challenges/read_physics/core_b3.py check     bring-up: test vectors, synthetic tables, every kernel
#   python memory_challenges/read_physics/core_b3.py measure   real Qwen3-32B weights: verify, explore, final (with NH)
import os, sys, json, time, hashlib, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import reads_common as common; import core

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = f"{HERE}/build/core_b3"
VECTORS = os.path.join(os.path.dirname(os.path.dirname(HERE)), "common", "blake3_test_vectors.json")   # official BLAKE3 test vectors
M64, M32 = (1 << 64) - 1, (1 << 32) - 1
KEYC = 0x2545F4914F6CDD1D
NSLOT = 64
CHUNK_START, CHUNK_END, PARENT, ROOT, KEYED = 1, 2, 4, 8, 16
IV = np.array([0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A, 0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19], np.uint32)
PERM = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8]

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
#define NSLOT 64
#define F_CHUNK_START 1u
#define F_CHUNK_END 2u
#define F_ROOT 8u
#define F_PARENT 4u
#define F_KEYED 16u
struct Mat { u64 base; u32 rb; u32 first; };

__host__ __device__ __forceinline__ u64 mix64(u64 x) {
  x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33; return x;
}
template <int LD> __device__ __forceinline__ uint4 ld16(const void* p) {
  uint4 r;
  if (LD == 0) asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  else if (LD == 1) asm("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  else if (LD == 3) asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  else asm("{\n .reg .b64 pol;\n createpolicy.fractional.L2::evict_first.b64 pol, 1.0;\n"
           " ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], pol;\n}"
           : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ int find_mat(const u32* __restrict__ first, int M, u32 g) {
  int lo = 0, hi = M;
  while (hi - lo > 1) { int mid = (lo + hi) >> 1; if (__ldg(first + mid) <= g) lo = mid; else hi = mid; }
  return lo;
}

// ---- BLAKE3 round and permutation: Pearl Research Labs, miner/pearl-gemm/csrc/blake3/blake3.cuh (ISC License) ----
#define BLAKE3_ROUND()                                          \
  do {                                                          \
    rState(0) = add32(rState(0), add32(rState(4), rBlock(0)));  \
    rState(12) = rightrotate32(rState(12) ^ rState(0), 16);     \
    rState(8) = add32(rState(8), rState(12));                   \
    rState(4) = rightrotate32(rState(4) ^ rState(8), 12);       \
    rState(0) = add32(rState(0), add32(rState(4), rBlock(1)));  \
    rState(12) = rightrotate32(rState(12) ^ rState(0), 8);      \
    rState(8) = add32(rState(8), rState(12));                   \
    rState(4) = rightrotate32(rState(4) ^ rState(8), 7);        \
    rState(1) = add32(rState(1), add32(rState(5), rBlock(2)));  \
    rState(13) = rightrotate32(rState(13) ^ rState(1), 16);     \
    rState(9) = add32(rState(9), rState(13));                   \
    rState(5) = rightrotate32(rState(5) ^ rState(9), 12);       \
    rState(1) = add32(rState(1), add32(rState(5), rBlock(3)));  \
    rState(13) = rightrotate32(rState(13) ^ rState(1), 8);      \
    rState(9) = add32(rState(9), rState(13));                   \
    rState(5) = rightrotate32(rState(5) ^ rState(9), 7);        \
    rState(2) = add32(rState(2), add32(rState(6), rBlock(4)));  \
    rState(14) = rightrotate32(rState(14) ^ rState(2), 16);     \
    rState(10) = add32(rState(10), rState(14));                 \
    rState(6) = rightrotate32(rState(6) ^ rState(10), 12);      \
    rState(2) = add32(rState(2), add32(rState(6), rBlock(5)));  \
    rState(14) = rightrotate32(rState(14) ^ rState(2), 8);      \
    rState(10) = add32(rState(10), rState(14));                 \
    rState(6) = rightrotate32(rState(6) ^ rState(10), 7);       \
    rState(3) = add32(rState(3), add32(rState(7), rBlock(6)));  \
    rState(15) = rightrotate32(rState(15) ^ rState(3), 16);     \
    rState(11) = add32(rState(11), rState(15));                 \
    rState(7) = rightrotate32(rState(7) ^ rState(11), 12);      \
    rState(3) = add32(rState(3), add32(rState(7), rBlock(7)));  \
    rState(15) = rightrotate32(rState(15) ^ rState(3), 8);      \
    rState(11) = add32(rState(11), rState(15));                 \
    rState(7) = rightrotate32(rState(7) ^ rState(11), 7);       \
    rState(0) = add32(rState(0), add32(rState(5), rBlock(8)));  \
    rState(15) = rightrotate32(rState(15) ^ rState(0), 16);     \
    rState(10) = add32(rState(10), rState(15));                 \
    rState(5) = rightrotate32(rState(5) ^ rState(10), 12);      \
    rState(0) = add32(rState(0), add32(rState(5), rBlock(9)));  \
    rState(15) = rightrotate32(rState(15) ^ rState(0), 8);      \
    rState(10) = add32(rState(10), rState(15));                 \
    rState(5) = rightrotate32(rState(5) ^ rState(10), 7);       \
    rState(1) = add32(rState(1), add32(rState(6), rBlock(10))); \
    rState(12) = rightrotate32(rState(12) ^ rState(1), 16);     \
    rState(11) = add32(rState(11), rState(12));                 \
    rState(6) = rightrotate32(rState(6) ^ rState(11), 12);      \
    rState(1) = add32(rState(1), add32(rState(6), rBlock(11))); \
    rState(12) = rightrotate32(rState(12) ^ rState(1), 8);      \
    rState(11) = add32(rState(11), rState(12));                 \
    rState(6) = rightrotate32(rState(6) ^ rState(11), 7);       \
    rState(2) = add32(rState(2), add32(rState(7), rBlock(12))); \
    rState(13) = rightrotate32(rState(13) ^ rState(2), 16);     \
    rState(8) = add32(rState(8), rState(13));                   \
    rState(7) = rightrotate32(rState(7) ^ rState(8), 12);       \
    rState(2) = add32(rState(2), add32(rState(7), rBlock(13))); \
    rState(13) = rightrotate32(rState(13) ^ rState(2), 8);      \
    rState(8) = add32(rState(8), rState(13));                   \
    rState(7) = rightrotate32(rState(7) ^ rState(8), 7);        \
    rState(3) = add32(rState(3), add32(rState(4), rBlock(14))); \
    rState(14) = rightrotate32(rState(14) ^ rState(3), 16);     \
    rState(9) = add32(rState(9), rState(14));                   \
    rState(4) = rightrotate32(rState(4) ^ rState(9), 12);       \
    rState(3) = add32(rState(3), add32(rState(4), rBlock(15))); \
    rState(14) = rightrotate32(rState(14) ^ rState(3), 8);      \
    rState(9) = add32(rState(9), rState(14));                   \
    rState(4) = rightrotate32(rState(4) ^ rState(9), 7);        \
  } while (0)
#define BLAKE3_PERMUTE()         \
  do {                           \
    rOrigBlock(0) = rBlock(0);   \
    rOrigBlock(1) = rBlock(1);   \
    rOrigBlock(2) = rBlock(2);   \
    rOrigBlock(3) = rBlock(3);   \
    rOrigBlock(4) = rBlock(4);   \
    rOrigBlock(5) = rBlock(5);   \
    rOrigBlock(6) = rBlock(6);   \
    rOrigBlock(7) = rBlock(7);   \
    rOrigBlock(8) = rBlock(8);   \
    rOrigBlock(9) = rBlock(9);   \
    rOrigBlock(10) = rBlock(10); \
    rOrigBlock(11) = rBlock(11); \
    rOrigBlock(12) = rBlock(12); \
    rOrigBlock(13) = rBlock(13); \
    rOrigBlock(14) = rBlock(14); \
    rOrigBlock(15) = rBlock(15); \
    rBlock(0) = rOrigBlock(2);   \
    rBlock(1) = rOrigBlock(6);   \
    rBlock(2) = rOrigBlock(3);   \
    rBlock(3) = rOrigBlock(10);  \
    rBlock(4) = rOrigBlock(7);   \
    rBlock(5) = rOrigBlock(0);   \
    rBlock(6) = rOrigBlock(4);   \
    rBlock(7) = rOrigBlock(13);  \
    rBlock(8) = rOrigBlock(1);   \
    rBlock(9) = rOrigBlock(11);  \
    rBlock(10) = rOrigBlock(12); \
    rBlock(11) = rOrigBlock(5);  \
    rBlock(12) = rOrigBlock(9);  \
    rBlock(13) = rOrigBlock(14); \
    rBlock(14) = rOrigBlock(15); \
    rBlock(15) = rOrigBlock(8);  \
  } while (0)
__device__ __forceinline__ u32 add32(u32 x, u32 y) { return x + y; }
__device__ __forceinline__ u32 rightrotate32(u32 x, u32 n) { return (x << (32 - n)) | (x >> n); }
// ---- end of Pearl's code ----

// one BLAKE3 compression: cv (8 words) <- first half of the output of (cv, m, counter, block_len, flags)
__device__ __forceinline__ void b3_compress(const u32 (&m)[16], u32 (&cv)[8], u64 counter, u32 block_len, u32 flags) {
  u32 st[16], blk[16], orig[16];
#define rState(i) st[i]
#define rBlock(i) blk[i]
#define rOrigBlock(i) orig[i]
  #pragma unroll
  for (int i = 0; i < 16; i++) blk[i] = m[i];
  #pragma unroll
  for (int i = 0; i < 8; i++) st[i] = cv[i];
  st[8] = 0x6A09E667u; st[9] = 0xBB67AE85u; st[10] = 0x3C6EF372u; st[11] = 0xA54FF53Au;
  st[12] = (u32)counter; st[13] = (u32)(counter >> 32); st[14] = block_len; st[15] = flags;
  #pragma unroll
  for (int r = 0; r < 6; r++) { BLAKE3_ROUND(); BLAKE3_PERMUTE(); }
  BLAKE3_ROUND();
  #pragma unroll
  for (int i = 0; i < 8; i++) cv[i] = st[i] ^ st[i + 8];
#undef rState
#undef rBlock
#undef rOrigBlock
}
__device__ __forceinline__ void key_words(u64 key, u32 (&kw)[8]) {
  #pragma unroll
  for (int j = 0; j < 4; j++) { const u64 x = mix64(key ^ ((u64)(j + 1) * KEYC)); kw[2 * j] = (u32)x; kw[2 * j + 1] = (u32)(x >> 32); }
}
__device__ __forceinline__ void parent_cv(const u32* l, const u32* r, const u32 (&kw)[8], u32 (&o)[8], bool root) {
  u32 m[16];
  #pragma unroll
  for (int i = 0; i < 8; i++) { m[i] = l[i]; m[8 + i] = r[i]; o[i] = kw[i]; }
  b3_compress(m, o, 0ULL, 64u, F_KEYED | F_PARENT | (root ? F_ROOT : 0u));
}

// BLAKE3's tree over the v chaining values tree[0 .. v-1] (one per thread, 9-word stride): adjacent pairs merge level by
// level, an odd last value is carried up; this is BLAKE3's left-balanced tree for aligned power-of-two groups. top: this
// group is the whole tree, so the last merge is the root. Thread 0 writes the result to dst. All threads must call it.
__device__ __forceinline__ void tree_reduce(u32* tree, u32 v, const u32 (&kw)[8], bool top, u32* dst) {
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
    if (act) parent_cv(l, r, kw, o, top && nn == 1u);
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

// leaf kernels: one thread per 1024-byte chunk of the message, P blocks of 64 bytes loaded ahead of their compressions;
// each block of threads is a group of blockDim.x consecutive chunks (a power of two), reduced to one chaining value
// (gout[group]) or, if it is the only group, to the hash (out). Persistent grids stride over the groups.
//   challenge message: the units of slots 0 .. nslots-1 (U bytes each) in slot order; the units are core.py's
//   bulk message: every matrix of the table in table order (each a multiple of 1024 bytes; fchunk = first chunk index)
template <int U, int P, int LD, bool SUBSET, bool CHECK, bool BULK>
__global__ void __launch_bounds__(256) leaf_kernel(const Mat* __restrict__ tab, const u32* __restrict__ first,
    const u32* __restrict__ fchunk, int M, u32 nslots, u32 N, u32 nchunks, u64 key, u32 single, u32* gout, u32* out,
    u32* err) {
  __shared__ u32 tree[256 * 9];
  u32 kw[8]; key_words(key, kw);
  const u64 L = BULK ? (u64)nchunks * 1024 : (u64)nslots * U;
  const u32 ngroups = (nchunks + blockDim.x - 1) / blockDim.x;
  int m = -1; u32 mf = 0, mn = 0, mrb = 0; u64 mb = 0;
  for (u32 grp = blockIdx.x; grp < ngroups; grp += gridDim.x) {
    const u32 c = grp * blockDim.x + threadIdx.x;
    const u32 v = min((u32)blockDim.x, nchunks - grp * blockDim.x);
    u32 cv[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) cv[i] = kw[i];
    if (c < nchunks) {
      const u64 c0 = (u64)c * 1024;
      const u32 len = (u32)min((u64)1024, L - c0);
      const u32 nb = (len + 63) / 64;
      const char* cbase = nullptr;
      if (BULK) {
        const int mm = find_mat(fchunk, M, c);
        const Mat t = tab[mm];
        if (CHECK && ((c < __ldg(fchunk + mm)) | (c >= __ldg(fchunk + mm + 1)))) { atomicOr(err, 2u); }
        cbase = (const char*)t.base + (u64)(c - __ldg(fchunk + mm)) * 1024;
      }
      for (u32 j0 = 0; j0 < nb; j0 += P) {
        u32 w[P][16];
        #pragma unroll
        for (int p = 0; p < P; p++) {
          const u32 j = j0 + p;
          #pragma unroll
          for (int i = 0; i < 16; i++) w[p][i] = 0u;
          if (j < nb) {
            if (BULK) {
              #pragma unroll
              for (int i = 0; i < 4; i++) {
                const uint4 x = ld16<LD>(cbase + j * 64 + 16 * i);
                w[p][4 * i] = x.x; w[p][4 * i + 1] = x.y; w[p][4 * i + 2] = x.z; w[p][4 * i + 3] = x.w;
              }
            } else {
              const u64 b0 = c0 + (u64)j * 64;                    // message offset of block j
              constexpr int Q = U <= 64 ? 64 / U : 1;            // units per block (U = 128: half a unit)
              #pragma unroll
              for (int q = 0; q < Q; q++) {
                const u64 s = b0 / U + q;
                if (s < nslots) {
                  u32 g = (u32)s;
                  if (SUBSET) g = (u32)(mix64(key ^ PICK ^ (s * PICKM)) >> 32) % N;
                  if (SUBSET || m < 0 || g >= mn || g < mf) {
                    m = find_mat(first, M, g);
                    const Mat t = tab[m]; mb = t.base; mrb = t.rb; mf = t.first; mn = __ldg(first + m + 1);
                  }
                  const u64 h = mix64(key ^ ((u64)g * GOLD));
                  const u32 u = (u32)(h >> 32) % (mrb / U);
                  const u32 off = u * U + (U == 128 ? (u32)((b0 >> 6) & 1u) * 64u : 0u);
                  constexpr int V = U <= 64 ? U / 16 : 4;          // 16-byte loads for this block
                  bool ok = true;
                  if (CHECK) {
                    const bool bad = (m < 0) | (m >= M) | (g < mf) | (g >= mn) | (off + 16 * V > mrb) | (mf != __ldg(first + m));
                    if (bad) { atomicOr(err, 1u); ok = false; }
                  }
                  if (ok) {
                    const char* p8 = (const char*)mb + (u64)(g - mf) * mrb + off;
                    #pragma unroll
                    for (int i = 0; i < V; i++) {
                      const uint4 x = ld16<LD>(p8 + 16 * i);
                      const int o = q * (U / 4) + 4 * i;
                      w[p][o] = x.x; w[p][o + 1] = x.y; w[p][o + 2] = x.z; w[p][o + 3] = x.w;
                    }
                  }
                }
              }
            }
          }
        }
        #pragma unroll
        for (int p = 0; p < P; p++) {
          const u32 j = j0 + p;
          if (j < nb) {
            const u32 bl = min(64u, len - j * 64);
            const u32 fl = F_KEYED | (j == 0 ? F_CHUNK_START : 0u) | (j == nb - 1 ? F_CHUNK_END : 0u)
                         | ((single && j == nb - 1) ? F_ROOT : 0u);
            b3_compress(w[p], cv, (u64)c, bl, fl);
          }
        }
      }
    }
    if (threadIdx.x < v) {
      #pragma unroll
      for (int i = 0; i < 8; i++) tree[threadIdx.x * 9 + i] = cv[i];
    }
    __syncthreads();
    tree_reduce(tree, v, kw, ngroups == 1, ngroups == 1 ? out : gout + (u64)grp * 8);
  }
}

// one tree level above the leaves: groups of 2 blockDim.x chaining values -> one each (gout), or the hash (out) if this
// is the only group
__global__ void __launch_bounds__(1024) reduce_kernel(const u32* __restrict__ in, u32 n, u64 key, u32* gout, u32* out) {
  extern __shared__ u32 tree[];
  u32 kw[8]; key_words(key, kw);
  const u32 G = 2 * blockDim.x, base = blockIdx.x * G, v = min(G, n - base), n1 = (v + 1) >> 1;
  const bool top = gridDim.x == 1;
  const u32 t = threadIdx.x;
  if (t < (v >> 1)) {
    u32 o[8];
    parent_cv(in + (u64)(base + 2 * t) * 8, in + (u64)(base + 2 * t + 1) * 8, kw, o, top && n1 == 1u);
    #pragma unroll
    for (int i = 0; i < 8; i++) tree[t * 9 + i] = o[i];
  } else if ((v & 1u) && t == (v >> 1)) {
    #pragma unroll
    for (int i = 0; i < 8; i++) tree[t * 9 + i] = in[(u64)(base + v - 1) * 8 + i];
  }
  __syncthreads();
  tree_reduce(tree, n1, kw, top, top ? out : gout + (u64)blockIdx.x * 8);
}

typedef void (*KFn)(const Mat*, const u32*, const u32*, int, u32, u32, u32, u64, u32, u32*, u32*, u32*);
template <int U, int P> KFn pick_ld(int ld, bool subset, bool check) {
#define PC(L) (subset ? (check ? leaf_kernel<U, P, L, true, true, false> : leaf_kernel<U, P, L, true, false, false>) \
                      : (check ? leaf_kernel<U, P, L, false, true, false> : leaf_kernel<U, P, L, false, false, false>))
  switch (ld) { case 0: return PC(0); case 1: return PC(1); case 5: return PC(5); default: return nullptr; }
#undef PC
}
template <int U> KFn pick_p(int p, int ld, bool subset, bool check) {
  switch (p) { case 1: return pick_ld<U, 1>(ld, subset, check); case 2: return pick_ld<U, 2>(ld, subset, check);
               case 4: return pick_ld<U, 4>(ld, subset, check); default: return nullptr; }
}
template <int P> KFn pick_b(int ld, bool check) {
  switch (ld) { case 0: return check ? leaf_kernel<64, P, 0, false, true, true> : leaf_kernel<64, P, 0, false, false, true>;
                case 1: return check ? leaf_kernel<64, P, 1, false, true, true> : leaf_kernel<64, P, 1, false, false, true>;
                case 3: return check ? leaf_kernel<64, P, 3, false, true, true> : leaf_kernel<64, P, 3, false, false, true>;
                default: return nullptr; }
}

struct Cfg { KFn fn; const Mat* tab; const u32* first; const u32* fchunk; int M; u32 nslots, N, nchunks;
             u32 *b0, *b1, *out, *err; int grid, block, rblock; };
static std::vector<Cfg> cfgs;

// kind 0: challenge (U, P blocks ahead, ld, subset, check); kind 1: bulk (P, ld, check). b0 / b1: tree level buffers of
// ceil(nchunks / block) x 8 words each; rblock: reduce block size (power of two, groups of 2 rblock)
int64_t make_cfg(int64_t kind, int64_t U, int64_t P, int64_t ld, int64_t subset, int64_t check, int64_t tab, int64_t first,
                 int64_t fchunk, int64_t M, int64_t nslots, int64_t N, int64_t nchunks, int64_t b0, int64_t b1, int64_t outp,
                 int64_t errp, int64_t grid, int64_t block, int64_t rblock) {
  KFn fn = nullptr;
  if (kind == 0) {
    if (U == 32) fn = pick_p<32>(P, ld, subset, check);
    else if (U == 64) fn = pick_p<64>(P, ld, subset, check);
    else if (U == 128) fn = pick_p<128>(P, ld, subset, check);
  } else {
    if (P == 1) fn = pick_b<1>(ld, check); else if (P == 2) fn = pick_b<2>(ld, check); else if (P == 4) fn = pick_b<4>(ld, check);
  }
  TORCH_CHECK(fn != nullptr, "core_b3: no kernel for this configuration");
  TORCH_CHECK(block == 32 || block == 64 || block == 128 || block == 256, "core_b3: block must be 32 .. 256");
  TORCH_CHECK(rblock >= 1 && rblock <= 1024 && (rblock & (rblock - 1)) == 0, "core_b3: rblock must be a power of two <= 1024");
  TORCH_CHECK(grid >= 1 && grid < (1ll << 31) && nchunks >= 1 && nchunks < (1ll << 32), "core_b3: grid / chunks");
  Cfg c{fn, (const Mat*)tab, (const u32*)first, (const u32*)fchunk, (int)M, (u32)nslots, (u32)N, (u32)nchunks,
        (u32*)b0, (u32*)b1, (u32*)outp, (u32*)errp, (int)grid, (int)block, (int)rblock};
  cfgs.push_back(c);
  return (int64_t)cfgs.size() - 1;
}
void launch(int64_t h, int64_t seed) {
  const Cfg& c = cfgs[h];
  const u64 key = mix64((u64)seed + GOLD);
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  c.fn<<<c.grid, c.block, 0, st>>>(c.tab, c.first, c.fchunk, c.M, c.nslots, c.N, c.nchunks, key, c.nchunks == 1u ? 1u : 0u,
                                   c.b0, c.out, c.err);
  u32 n = (c.nchunks + c.block - 1) / c.block;
  u32 *in = c.b0, *nxt = c.b1;
  while (n > 1) {
    const u32 G = 2u * (u32)c.rblock, ng = (n + G - 1) / G;
    reduce_kernel<<<ng, c.rblock, c.rblock * 9 * 4, st>>>(in, n, key, nxt, c.out);
    u32* tmp = in; in = nxt; nxt = tmp; n = ng;
  }
}
std::vector<int64_t> cfg_info(int64_t h) {
  const Cfg& c = cfgs[h];
  cudaFuncAttributes a; cudaFuncGetAttributes(&a, (const void*)c.fn);
  int nb = 0; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, (const void*)c.fn, c.block, 0);
  return {a.numRegs, nb, c.grid, c.block, (int64_t)a.localSizeBytes};
}
int64_t occupancy(int64_t h, int64_t block) {
  int nb = 0; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, (const void*)cfgs[h].fn, (int)block, 0); return nb;
}
"""

CPP_DECL = r"""
#include <vector>
int64_t make_cfg(int64_t kind, int64_t U, int64_t P, int64_t ld, int64_t subset, int64_t check, int64_t tab, int64_t first,
                 int64_t fchunk, int64_t M, int64_t nslots, int64_t N, int64_t nchunks, int64_t b0, int64_t b1, int64_t outp,
                 int64_t errp, int64_t grid, int64_t block, int64_t rblock);
void launch(int64_t h, int64_t seed);
std::vector<int64_t> cfg_info(int64_t h);
int64_t occupancy(int64_t h, int64_t block);
"""

_ext = None
def ext():
    global _ext
    if _ext is None:
        from torch.utils.cpp_extension import load_inline
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
        tag = hashlib.sha1((CUDA_SRC + CPP_DECL).encode()).hexdigest()[:10]
        bdir = f"{BUILD}/{tag}"; os.makedirs(bdir, exist_ok=True)
        _ext = load_inline(name=f"core_b3_ext_{tag}", cpp_sources=CPP_DECL, cuda_sources=CUDA_SRC,
                           functions=["make_cfg", "launch", "cfg_info", "occupancy"],
                           extra_cuda_cflags=["-O3", "-std=c++20"], build_directory=bdir, verbose=False)
    return _ext

# ---------------------------------------------------------------------------------------------------------- launchers
def bulk_chunks(table):
    # first chunk index per matrix (M + 1 entries) of the bulk message; every matrix must be a multiple of 1024 bytes
    fc = [0]
    for r, b in zip(table.rows, table.rb):
        assert (r * b) % 1024 == 0
        fc.append(fc[-1] + r * b // 1024)
    assert fc[-1] < 2 ** 32
    return fc

class _Launcher:
    def _setup(self, kind, table, U, P, ld, subset, check, nslots, nchunks, block, bps, grid_n, rblock):
        self.table, self.nchunks = table, nchunks
        ngroups = -(-nchunks // block)
        grid = ngroups
        if bps: grid = min(grid, bps * torch.cuda.get_device_properties(0).multi_processor_count)
        if grid_n: grid = min(grid, int(grid_n))
        self.fchunk = torch.tensor(bulk_chunks(table) if kind == 1 else [0, 1], dtype=torch.int64, device="cuda").to(torch.int32)
        self.b0 = torch.zeros(ngroups * 8, dtype=torch.int32, device="cuda")
        self.b1 = torch.zeros(max(1, -(-ngroups // 2)) * 8, dtype=torch.int32, device="cuda")
        self.misc = torch.zeros(64, dtype=torch.int32, device="cuda")                  # out [0, 8), err [32]
        self.out = self.misc[:8]
        self.h = ext().make_cfg(kind, U, P, ld, int(subset), int(check), table.mats.data_ptr(), table.first.data_ptr(),
                                self.fchunk.data_ptr(), table.M, nslots, table.N, nchunks, self.b0.data_ptr(),
                                self.b1.data_ptr(), self.misc.data_ptr(), self.misc[32:].data_ptr(), grid, block, rblock)
        h = self.h; e = ext()
        self.launch = lambda seed: e.launch(h, seed)
    def response(self, seed):
        ext().launch(self.h, seed)
        return words_hex(self.out.cpu().numpy().view(np.uint32))
    def error(self):
        return int(self.misc[32].item()) & M32
    def info(self):
        regs, nb, grid, block, local = ext().cfg_info(self.h)
        return dict(regs=regs, blocks_per_sm=nb, grid=grid, block=block, local_bytes=local)

class Challenge(_Launcher):
    # standard keyed BLAKE3 of the challenged units in slot order (core.py's rows and units); U in {32, 64, 128};
    # S = None (every row) or rows drawn by the seed; P blocks loaded ahead (1, 2, 4); ld: 0 = ld.global.nc.L1::no_allocate,
    # 1 = ld.global, 5 = 0 + L2 evict_first; block = chunks per leaf group (power of two, 32 .. 256); blocks_per_sm:
    # persistent grid; rblock: reduce block size (groups of 2 rblock); check: bounds-checked indexing with error flag
    def __init__(self, table, U=64, S=None, P=2, ld=0, check=True, block=128, blocks_per_sm=None, grid_n=None, rblock=1024):
        assert U in (32, 64, 128) and P in (1, 2, 4) and ld in (0, 1, 5) and block in (32, 64, 128, 256)
        assert all(rb % U == 0 for rb in table.rb)
        nslots = table.N if S is None else int(S)
        assert 1 <= nslots < 2 ** 31
        nchunks = max(1, -(-nslots * U // 1024))
        self.U, self.S, self.P, self.ld, self.check, self.nslots, self.block, self.bps = U, S, P, ld, check, nslots, block, blocks_per_sm
        self._setup(0, table, U, P, ld, S is not None, check, nslots, nchunks, block, blocks_per_sm, grid_n, rblock)

class Bulk(_Launcher):
    # standard keyed BLAKE3 of every MLP matrix in table order
    def __init__(self, table, P=2, ld=1, check=True, block=128, blocks_per_sm=None, grid_n=None, rblock=1024):
        assert P in (1, 2, 4) and ld in (0, 1, 3) and block in (32, 64, 128, 256)
        nchunks = bulk_chunks(table)[-1]
        self.P, self.ld, self.check, self.block, self.bps = P, ld, check, block, blocks_per_sm
        self._setup(1, table, 64, P, ld, False, check, table.N, nchunks, block, blocks_per_sm, grid_n, rblock)

# ------------------------------------------------------------------------------------------------- numpy reference
def words_hex(w):
    return b"".join(int(x).to_bytes(4, "little") for x in w).hex()      # BLAKE3 output bytes are little-endian words

def _rot(x, n):
    return (x >> np.uint32(n)) | (x << np.uint32(32 - n))

def _g(v, a, b, c, d, mx, my):
    v[a] = v[a] + v[b] + mx; v[d] = _rot(v[d] ^ v[a], 16); v[c] = v[c] + v[d]; v[b] = _rot(v[b] ^ v[c], 12)
    v[a] = v[a] + v[b] + my; v[d] = _rot(v[d] ^ v[a], 8); v[c] = v[c] + v[d]; v[b] = _rot(v[b] ^ v[c], 7)

def compress_np(cv, m, counter, block_len, flags):
    # BLAKE3 compression (spec 2.2), vectorised over n columns: cv [8, n], m [16, n] uint32; counter, block_len and flags
    # scalars or [n]; returns the 8-word chaining value [8, n]
    n = m.shape[1]
    counter = np.broadcast_to(np.asarray(counter, dtype=np.uint64), (n,))
    v = [cv[i].astype(np.uint32).copy() for i in range(8)] + [np.full(n, IV[i], np.uint32) for i in range(4)]
    v += [(counter & np.uint64(M32)).astype(np.uint32), (counter >> np.uint64(32)).astype(np.uint32),
          np.broadcast_to(np.asarray(block_len, np.uint32), (n,)).copy(), np.broadcast_to(np.asarray(flags, np.uint32), (n,)).copy()]
    mm = [m[i].astype(np.uint32) for i in range(16)]
    with np.errstate(over="ignore"):
        for r in range(7):
            _g(v, 0, 4, 8, 12, mm[0], mm[1]); _g(v, 1, 5, 9, 13, mm[2], mm[3])
            _g(v, 2, 6, 10, 14, mm[4], mm[5]); _g(v, 3, 7, 11, 15, mm[6], mm[7])
            _g(v, 0, 5, 10, 15, mm[8], mm[9]); _g(v, 1, 6, 11, 12, mm[10], mm[11])
            _g(v, 2, 7, 8, 13, mm[12], mm[13]); _g(v, 3, 4, 9, 14, mm[14], mm[15])
            if r < 6: mm = [mm[p] for p in PERM]
    return np.stack([v[i] ^ v[i + 8] for i in range(8)])

def blake3_keyed(kw, msg, batch=1 << 20):
    # standard BLAKE3 keyed hash (first 32 output bytes, hex) of the byte string msg (numpy uint8), with key words kw
    # (8 x uint32): 1024-byte chunks (chunk counter = chunk index), then the tree of parent nodes (adjacent pairs merge
    # level by level, an odd last value is carried up = BLAKE3's left-balanced tree)
    L = int(msg.size); nch = max(1, -(-L // 1024))
    cvs = []
    for c0 in range(0, nch, batch):
        c1 = min(nch, c0 + batch); n = c1 - c0
        buf = np.zeros(n * 1024, np.uint8); seg = msg[c0 * 1024: min(L, c1 * 1024)]; buf[:seg.size] = seg
        Wd = buf.view("<u4").astype(np.uint32).reshape(n, 256)
        clen = np.minimum(1024, L - np.arange(c0, c1, dtype=np.int64) * 1024).astype(np.int64)
        nb = np.maximum(1, -(-clen // 64))
        cv = np.repeat(kw[:, None], n, axis=1)
        for j in range(16):
            act = j < nb
            if not act.any(): break
            idx = np.nonzero(act)[0]
            bl = np.clip(clen[idx] - 64 * j, 0, 64).astype(np.uint32)
            fl = np.full(idx.size, KEYED, np.uint32)
            if j == 0: fl |= CHUNK_START
            last = (nb[idx] - 1) == j
            fl[last] |= CHUNK_END | (ROOT if nch == 1 else 0)
            cv[:, idx] = compress_np(cv[:, idx], Wd[idx, 16 * j: 16 * j + 16].T, np.arange(c0, c1, dtype=np.uint64)[idx], bl, fl)
        cvs.append(cv)
    lvl = np.concatenate(cvs, axis=1)
    while lvl.shape[1] > 1:
        n = lvl.shape[1]; half = n // 2
        root = (n + 1) // 2 == 1
        m = np.concatenate([lvl[:, 0:2 * half:2], lvl[:, 1:2 * half:2]], axis=0)
        par = compress_np(np.repeat(kw[:, None], half, axis=1), m, 0, 64, KEYED | PARENT | (ROOT if root else 0))
        lvl = np.concatenate([par, lvl[:, n - 1:n]], axis=1) if n % 2 else par
    return words_hex(lvl[:, 0])

def test_vectors():
    d = json.load(open(VECTORS)); key = np.frombuffer(d["key"].encode(), dtype="<u4").astype(np.uint32)
    n = bad = 0
    for c in d["cases"]:
        msg = (np.arange(c["input_len"]) % 251).astype(np.uint8)
        got, want = blake3_keyed(key, msg), c["keyed_hash"][:64]
        n += 1
        if got != want: bad += 1; print(f"TEST VECTOR FAIL len={c['input_len']}: {got} vs {want}")
    print(f"BLAKE3 test vectors (keyed_hash, every case, up to {max(c['input_len'] for c in d['cases'])} bytes): "
          f"{n} cases, {bad} failures", flush=True)
    return bad == 0 and n > 0

def key_words_np(seed):
    key = np.uint64(core.key_of(seed))
    kw = []
    for j in range(4):
        x = int(core._mix64_np(np.array([key ^ np.uint64(((j + 1) * KEYC) & M64)], dtype=np.uint64))[0])
        kw += [x & M32, x >> 32]
    return np.array(kw, dtype=np.uint32)

def challenge_message(table, U, seed, S=None):
    # the challenged units in slot order (core.py's rows and units), as one byte string
    assert table.tensors is not None
    g, h = core._rows_and_hash(table, seed, S)
    first = np.array(table.first0, dtype=np.int64)
    mi_all = np.searchsorted(first, g.astype(np.int64), side="right") - 1
    rb = np.array(table.rb, dtype=np.uint64)[mi_all]
    off = ((h >> np.uint64(32)) % (rb // np.uint64(U))) * np.uint64(U)
    W = np.zeros((g.size, U // 4), np.uint32)
    for mi in np.unique(mi_all):
        sel = np.nonzero(mi_all == mi)[0]
        t = table.tensors[mi]
        Wt = t.view(-1).view(torch.int32).view(table.rows[mi], table.rb[mi] // 4)
        for c0 in range(0, sel.size, 1 << 20):
            s = sel[c0:c0 + (1 << 20)]
            local = torch.from_numpy(g[s].astype(np.int64) - first[mi]).to(t.device)
            cols = (off[s] // np.uint64(4)).astype(np.int64)[:, None] + np.arange(U // 4, dtype=np.int64)[None, :]
            W[s] = Wt[local[:, None], torch.from_numpy(cols).to(t.device)].cpu().numpy().view(np.uint32)
    return W.view(np.uint8).reshape(-1)

def reference(table, U, seed, S=None):
    return blake3_keyed(key_words_np(seed), challenge_message(table, U, seed, S))

def bulk_reference(table, seed):
    msg = np.concatenate([t.contiguous().view(-1).view(torch.uint8).cpu().numpy() for t in table.tensors])
    return blake3_keyed(key_words_np(seed), msg)

# ------------------------------------------------------------------------------------------------ bring-up
def module_hash():
    files = sorted([f"{HERE}/core_b3.py"] + glob.glob(f"{HERE}/core_b3_*"))
    files = [f for f in files if os.path.isfile(f) and not f.endswith("_notes.md")]
    h = hashlib.sha256()
    for f in files:
        with open(f, "rb") as fh: h.update(fh.read())
    return h.hexdigest()


# ---------------------------------------------------------------------------------------------------------- driver
def check():
    job = os.environ.get("SLURM_JOB_ID", "local"); h0 = module_hash()
    print(f"BRINGUP core_b3 hash {h0[:12]}", flush=True)
    if not test_vectors(): print("BRINGUP FAILED (test vectors)"); raise SystemExit(1)
    torch.manual_seed(0)
    small = [(40, 5120), (40, 5120), (8, 25600), (33, 5120), (40, 5120), (7, 25600)]     # BF16 elements
    big = [(160, 5120), (96, 25600)] * 6                                                  # deeper trees
    n = 0
    def one(obj, ref, label):
        nonlocal n
        got = obj.response(label[1]); torch.cuda.synchronize(); err = obj.error(); n += 1
        if got != ref or err:
            print(f"FAIL {label}: {got} vs {ref} err={err}", flush=True); raise SystemExit(1)   # stop at the first failure
    for name, shapes in (("small", small), ("big", big)):
        ts = [torch.randint(-2 ** 15, 2 ** 15, s, dtype=torch.int16, device="cuda").view(torch.bfloat16) for s in shapes]
        tab = core.Table(tensors=ts)
        refs = {}
        for U in (32, 64, 128):
            for S in (None, 1, 2, 37, 300, 1000):
                for seed in (1, -5):
                    refs[(U, S, seed)] = reference(tab, U, seed, S)
        for U in (32, 64, 128):
            for P in (1, 2, 4):
                for ld in (0, 1, 5):
                    for chk in (True, False):
                        for S in (None, 1, 2, 37, 300, 1000):
                            for block, bps, gn, rb in ((128, None, None, 1024), (256, 2, None, 1024), (32, None, 3, 2), (64, None, None, 1)):
                                if name == "big" and (ld, chk) != (0, True) and block != 32: continue
                                ch = Challenge(tab, U=U, S=S, P=P, ld=ld, check=chk, block=block, blocks_per_sm=bps, grid_n=gn, rblock=rb)
                                for seed in (1, -5):
                                    one(ch, refs[(U, S, seed)], (f"{name} U={U} P={P} ld={ld} chk={chk} S={S} block={block} bps={bps} grid={gn} rblock={rb}", seed))
            print(f"{name} U={U}: {n} checks so far, 0 failures", flush=True)
        bref = {seed: bulk_reference(tab, seed) for seed in (1, 7)}
        for P in (1, 2, 4):
            for ld in (0, 1, 3):
                for chk in (True, False):
                    for block, bps, gn, rb in ((128, None, None, 1024), (256, 2, None, 1024), (32, None, 3, 2), (64, None, None, 1)):
                        b = Bulk(tab, P=P, ld=ld, check=chk, block=block, blocks_per_sm=bps, grid_n=gn, rblock=rb)
                        for seed in (1, 7):
                            one(b, bref[seed], (f"{name} bulk P={P} ld={ld} chk={chk} block={block} bps={bps} grid={gn} rblock={rb}", seed))
        print(f"{name}: {n} checks so far, 0 failures; sample {ch.info()} {b.info()}", flush=True)
    if module_hash() != h0: print("BRINGUP ABORTED: source changed during the run"); raise SystemExit(1)
    print("CHECK PASS")

def timed(name, launcher, U, rows, useful, tab, extra=None, hash_name="blake3"):
    t = common.timeit(launcher.launch, repeats=30, warmup_ms=300)
    f = core.row_fields(t, useful); f["rows_per_s"] = rows / (t["mean_us"] * 1e-6)
    rec = dict(variant=name, unit_bytes=U, rows=rows, useful_bytes=useful, footprint_bytes=tab.n_bytes, data="real",
               load="idle", hash=hash_name, construction="blake3-standard" if hash_name == "blake3" else "nh-sum",
               **t, **f, **(extra or {}))
    common.log_row("core_b3", **rec)
    print(f"{name:52s} U={U!s:>4} mean {t['mean_us']:9.2f} sd {t['sd_us']:6.2f} min {t['min_us']:9.2f} us  "
          f"{f['GBps_useful']:8.1f} GB/s useful  frac {f['frac_peak']:.3f}  {extra or ''}", flush=True)
    return t

def measure():
    t0 = time.time()
    W = common.load_weights()
    mt = common.mlp_table(W)
    tab = core.Table(mt=mt, tensors=[W[k] for k in mt["keys"]])
    N = tab.N
    print(f"table: {tab.M} matrices, {N} rows, {tab.n_bytes / 1e9:.2f} GB, {bulk_chunks(tab)[-1]} bulk chunks", flush=True)
    small = core.Table(tensors=[W[k] for k in mt["keys"][:3]])
    refs, ok = {}, True
    for U in (32, 64, 128):                                       # all-row and subset checks of one configuration
        for S in (None, 100000):
            for seed in (11 + U, -12 - U):
                refs[(U, S, seed)] = reference(tab, U, seed, S)
                ch = Challenge(tab, U=U, S=S)
                got = ch.response(seed)
                if got != refs[(U, S, seed)] or ch.error(): ok = False; print(f"FAIL real U={U} S={S} seed={seed}", flush=True)
    b = Bulk(small)
    if b.response(3) != bulk_reference(small, 3) or b.error(): ok = False; print("FAIL bulk (3 matrices)", flush=True)
    print("real-weight checks:", "PASS" if ok else "FAIL", f"({time.time() - t0:.0f}s)", flush=True)
    if not ok: raise SystemExit(1)
    best = {}
    for U in (32, 64, 128):                                       # explore, each configuration verified on one seed
        seed = 11 + U
        for P in (1, 2, 4):
            for ld in (0, 1, 5):
                for block, bps in ((128, None), (256, None), (64, None), (128, 8), (256, 4)):
                    ch = Challenge(tab, U=U, P=P, ld=ld, block=block, blocks_per_sm=bps)
                    if ch.response(seed) != refs[(U, None, seed)] or ch.error(): print(f"FAIL explore U={U} P={P} ld={ld} block={block} bps={bps}"); continue
                    t = timed(f"b3std_P{P}_ld{ld}_b{block}_bps{bps}", ch, U, N, N * U, tab, extra=ch.info())
                    if U not in best or t["mean_us"] < best[U][0]: best[U] = (t["mean_us"], dict(P=P, ld=ld, block=block, blocks_per_sm=bps))
    print("best per U:", best, flush=True)
    bresp = None
    for P in (1, 2, 4):
        for ld in (0, 1, 3):
            for block in (128, 256, 64):
                b = Bulk(tab, P=P, ld=ld, block=block)
                r = b.response(5)
                if bresp is None: bresp = r
                if r != bresp or b.error(): print(f"FAIL bulk explore P={P} ld={ld} block={block}: disagrees"); continue
                t = timed(f"b3std_bulk_P{P}_ld{ld}_b{block}", b, None, N, tab.n_bytes, tab, extra=b.info())
                if "bulk" not in best or t["mean_us"] < best["bulk"][0]: best["bulk"] = (t["mean_us"], dict(P=P, ld=ld, block=block))
    print("best bulk:", best["bulk"], flush=True)
    for rep in ("_a", "_b"):                                      # final: best per U and bulk, interleaved with core's NH
        for U in (32, 64, 128):
            ch = Challenge(tab, U=U, **best[U][1])
            if ch.response(11 + U) != refs[(U, None, 11 + U)]: print(f"FAIL final U={U}"); continue
            timed(f"final_b3std_{'_'.join(f'{k}{v}' for k, v in best[U][1].items())}{rep}", ch, U, N, N * U, tab, extra=ch.info())
            nh = core.Challenge(tab, U=U)
            timed(f"final_nh_core_default{rep}", nh, U, N, N * U, tab, extra=nh.info(), hash_name="nh")
        b = Bulk(tab, **best["bulk"][1])
        timed(f"final_b3std_bulk_{'_'.join(f'{k}{v}' for k, v in best['bulk'][1].items())}{rep}", b, None, N, tab.n_bytes, tab, extra=b.info())
        nb = core.Bulk(tab, UNR=4, ld=0, check=True)
        timed(f"final_nh_core_bulk{rep}", nb, None, N, tab.n_bytes, tab, extra=nb.info(), hash_name="nh")
    print(f"measure done ({time.time() - t0:.0f}s)")

if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "check": check()
    elif mode == "measure": measure()
    elif mode == "vectors": raise SystemExit(0 if test_vectors() else 1)

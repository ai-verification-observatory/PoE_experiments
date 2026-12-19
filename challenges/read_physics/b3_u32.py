# b3_u32: the U = 32 track of the BLAKE3 challenge-response optimisation (README.md).
# The response is the standard BLAKE3 keyed hash (first 32 bytes) of the challenged 32-byte units in slot order (core.py's
# rows and units), bit for bit core_b3's reference.
#   base   core_b3's kernel with its best configuration in job 3998 (P=2 ld=0 block=128)
#   u3     leaf32: one thread per 1024-byte chunk, as core_b3, but the units are fetched with cp.async into a per-thread
#          ring of K = 3 64-byte stages in shared memory (2 message blocks in flight while the thread compresses; the
#          loads hold no registers: 64 registers, 8 blocks of 128 per SM, every chunk in flight in one wave); the
#          compression fully unrolled with the message schedule baked in; the in-block tree with warp shuffles; core_b3's
#          reduce kernel above the 880 groups.
#   s9k8   ws32: warp-specialised, one block per SM: 9 hash warps (thread = chunk, groups of 32 chunks) and 3 gather warps
#          that fill each hash warp's 8-stage ring with cp.async, mbarrier full / empty handshakes (bounded waits).
#   (wc32, the warp-cooperative loader, and other leaf32 / ws32 configurations are in the source for the record and
#   not instantiated.)
# The BLAKE3 round and permutation are Pearl Research Labs' CUDA code (miner/pearl-gemm/csrc/blake3/blake3.cuh, commit
# d7c517d, ISC License, Copyright (c) 2025-2026 Pearl Research Labs), copied from core_b3.py.
import os, sys, hashlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import core_b3

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = f"{HERE}/build/b3_u32"
U = 32
# variant -> kernel configuration (R: 0 leaf32, < 0 ws32 with -R hash warps and minb gather warps; K stages; block)
CFG = {"u3": dict(K=3, block=128, ld=0, minb=8),                   # per-thread ring, one-shot: every chunk in flight
       "s9k8": dict(R=-9, K=8, block=384, ld=0, minb=3, bps=1)}    # warp-specialised: 9 hash + 3 gather warps per SM
VARIANTS = ["u3", "s9k8", "base"]

KERNEL_SRC = r"""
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
// 16-byte asynchronous copy global -> shared (L2 only); LD 5: with an L2 evict_first cache policy
template <int LD> __device__ __forceinline__ void cp16(u32 dst, const void* src) {
  if (LD == 0) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
  else asm volatile("{\n .reg .b64 pol;\n createpolicy.fractional.L2::evict_first.b64 pol, 1.0;\n"
                    " cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, pol;\n}\n" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }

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

// message schedule: after r of Pearl's BLAKE3_PERMUTE steps (block[i] <- orig[PERM[i]]), word i of the block is message
// word Sch<r, i>::v of the input, so a fully unrolled compression renames registers instead of moving them
template <int I> struct Perm { static constexpr int v = I == 0 ? 2 : I == 1 ? 6 : I == 2 ? 3 : I == 3 ? 10 : I == 4 ? 7 :
    I == 5 ? 0 : I == 6 ? 4 : I == 7 ? 13 : I == 8 ? 1 : I == 9 ? 11 : I == 10 ? 12 : I == 11 ? 5 : I == 12 ? 9 :
    I == 13 ? 14 : I == 14 ? 15 : 8; };
template <int R, int I> struct Sch { static constexpr int v = Sch<R - 1, Perm<I>::v>::v; };
template <int I> struct Sch<0, I> { static constexpr int v = I; };
template <int RR> __device__ __forceinline__ void b3_round(u32 (&st)[16], const u32 (&m)[16]) {
#define rState(i) st[i]
#define rBlock(i) m[Sch<RR, i>::v]
  BLAKE3_ROUND();
#undef rState
#undef rBlock
}
// one BLAKE3 compression: cv (8 words) <- first half of the output of (cv, m, counter, block_len, flags); 7 rounds, fully
// unrolled with the message schedule baked in
__device__ __forceinline__ void b3_compress(const u32 (&m)[16], u32 (&cv)[8], u64 counter, u32 block_len, u32 flags) {
  u32 st[16];
  #pragma unroll
  for (int i = 0; i < 8; i++) st[i] = cv[i];
  st[8] = 0x6A09E667u; st[9] = 0xBB67AE85u; st[10] = 0x3C6EF372u; st[11] = 0xA54FF53Au;
  st[12] = (u32)counter; st[13] = (u32)(counter >> 32); st[14] = block_len; st[15] = flags;
  b3_round<0>(st, m); b3_round<1>(st, m); b3_round<2>(st, m); b3_round<3>(st, m);
  b3_round<4>(st, m); b3_round<5>(st, m); b3_round<6>(st, m);
  #pragma unroll
  for (int i = 0; i < 8; i++) cv[i] = st[i] ^ st[i + 8];
}
__device__ __forceinline__ void key_words(u64 key, u32 (&kw)[8]) {
  #pragma unroll
  for (int j = 0; j < 4; j++) { const u64 x = mix64(key ^ ((u64)(j + 1) * KEYC)); kw[2 * j] = (u32)x; kw[2 * j + 1] = (u32)(x >> 32); }
}
// parent node: o <- compress(kw, l || r, 0, 64, KEYED | PARENT [| ROOT]); o may alias l
__device__ __forceinline__ void parent_cv(const u32 (&l)[8], const u32 (&r)[8], const u32 (&kw)[8], u32 (&o)[8], bool root) {
  u32 m[16];
  #pragma unroll
  for (int i = 0; i < 8; i++) { m[i] = l[i]; m[8 + i] = r[i]; }
  #pragma unroll
  for (int i = 0; i < 8; i++) o[i] = kw[i];
  b3_compress(m, o, 0ULL, 64u, F_KEYED | F_PARENT | (root ? F_ROOT : 0u));
}

// In-block BLAKE3 tree over the v (1 .. blockDim.x) chunk chaining values of this group, cv held by thread t = chunk index
// in the group (threads >= v hold nothing). Level l: node i is held by thread i << l; the pair (2i, 2i + 1) merges into
// thread 2i << l, an odd last node is carried up (BLAKE3's left-balanced tree for an aligned power-of-two group). Levels
// 0 .. 4 inside each warp with shuffles, the rest in warp 0 over the warps' nodes (shared memory wn). top: this group is
// the whole tree, so the merge that leaves one node is the root. Returns the group's node in thread 0. All threads call it.
__device__ __forceinline__ void block_tree(u32 (&cv)[8], u32 v, const u32 (&kw)[8], bool top, u32* wn, u32 t) {
  u32 n = v;
  #pragma unroll 1
  for (int l = 0; l < 5; l++) {
    if (n > 1) {                                                  // n is uniform over the block
      const u32 s = 1u << l;
      u32 r[8];
      #pragma unroll
      for (int i = 0; i < 8; i++) r[i] = __shfl_down_sync(0xffffffffu, cv[i], s);
      if ((t & (2 * s - 1)) == 0 && (t >> l) + 1 < n) parent_cv(cv, r, kw, cv, top && n == 2);
      n = (n + 1) >> 1;
    }
  }
  if (n > 1) {                                                    // blockDim.x > 32 and v > 32: n <= blockDim.x / 32
    if ((t & 31) == 0 && (t >> 5) < n) {
      #pragma unroll
      for (int i = 0; i < 8; i++) wn[(t >> 5) * 8 + i] = cv[i];
    }
    __syncthreads();
    if (t < 32) {
      #pragma unroll
      for (int i = 0; i < 8; i++) cv[i] = t < n ? wn[t * 8 + i] : 0u;
      #pragma unroll 1
      for (int l = 0; l < 3; l++) {
        if (n > 1) {
          const u32 s = 1u << l;
          u32 r[8];
          #pragma unroll
          for (int i = 0; i < 8; i++) r[i] = __shfl_down_sync(0xffffffffu, cv[i], s);
          if ((t & (2 * s - 1)) == 0 && (t >> l) + 1 < n) parent_cv(cv, r, kw, cv, top && n == 2);
          n = (n + 1) >> 1;
        }
      }
    }
  }
}

// leaf kernel, U = 32: one thread per 1024-byte chunk (32 slots, 16 blocks of 2 units); a block of B = blockDim.x threads
// hashes groups of B consecutive chunks (B a power of two <= 128): groups blockIdx.x, blockIdx.x + gridDim.x, ... (one-shot
// grid: one group per block; persistent grid: the groups in flight form a sliding window of consecutive chunks, like
// NH's one-shot sweep). The two units of block j of a chunk are copied with cp.async into stage q % K of the thread's own
// ring in shared memory, where q = 16 i + j counts the blocks of the thread's chunks i = 0, 1, ... in order, K - 1 blocks
// ahead of the compression and across chunk boundaries; each thread reads only what it copied itself, so
// cp.async.wait_group alone orders it (no barrier). Stage layout [K][4][B] x 16 bytes: the 4 quarters of a 64-byte block
// are B x 16 bytes apart, so a warp's 16-byte shared loads are conflict-free. After each chunk the block reduces its
// group to one node: gout[group], or the hash to out if there is one group.
template <int K, int LD, int MINB, bool SUBSET, bool CHECK>
__global__ void __launch_bounds__(128, MINB) leaf32(const Mat* __restrict__ tab, const u32* __restrict__ first, int M,
    u32 nslots, u32 N, u32 nchunks, u64 key, u32* gout, u32* out, u32* err) {
  extern __shared__ uint4 ring[];                                 // K * 4 * blockDim.x
  __shared__ u32 wn[4 * 8];                                        // warp nodes of the block tree (blockDim.x <= 128)
  const u32 t = threadIdx.x, B = blockDim.x;
  u32 kw[8]; key_words(key, kw);
  const u32 ngroups = (nchunks + B - 1) / B;
  const u32 niter = blockIdx.x < ngroups ? (ngroups - 1 - blockIdx.x) / gridDim.x + 1 : 0;   // groups of this block
  const u64 L = (u64)nslots * 32;
  int m = -1; u32 mf = 0, mn = 0, mrb = 0, mnu = 1; u64 mb = 0;
  const u32 rbase = (u32)__cvta_generic_to_shared(ring) + t * 16;
  // blocks in chunk c (0 if c is past the end)
  auto nblocks = [&](u32 c) -> u32 {
    if (c >= nchunks) return 0u;
    const u32 len = (u32)min((u64)1024, L - (u64)c * 1024);
    return (len + 63) / 64;
  };
  // issue the copies of block j of chunk c (slots 32 c + 2 j + h, h = 0, 1) into stage st
  auto issue = [&](u32 c, u32 j, u32 st) {
    #pragma unroll
    for (int h = 0; h < 2; h++) {
      const u32 s = c * 32 + 2 * j + h;                           // c < nchunks: s < nslots + 32 < 2^31 + 32
      const u32 d = rbase + (st * 4 + 2 * h) * B * 16;
      bool ok = s < nslots;
      if (ok) {
        u32 g = s;
        if (SUBSET) g = (u32)(mix64(key ^ PICK ^ ((u64)s * PICKM)) >> 32) % N;
        if (SUBSET || m < 0 || g >= mn || g < mf) {
          m = find_mat(first, M, g);
          const Mat tm = tab[m]; mb = tm.base; mrb = tm.rb; mf = tm.first; mn = __ldg(first + m + 1); mnu = max(1u, mrb / 32);
        }
        const u64 hh = mix64(key ^ ((u64)g * GOLD));
        const u32 off = ((u32)(hh >> 32) % mnu) * 32;
        if (CHECK) {
          const bool bad = (m < 0) | (m >= M) | (g < mf) | (g >= mn) | (off + 32 > mrb) | (mf != __ldg(first + m));
          if (bad) { atomicOr(err, 1u); ok = false; }
        }
        if (ok) {
          const char* p = (const char*)mb + (u64)(g - mf) * mrb + off;
          cp16<LD>(d, p); cp16<LD>(d + B * 16, p + 16);
        }
      }
      if (!ok) {
        asm volatile("st.shared.v4.u32 [%0], {%1, %1, %1, %1};\n" :: "r"(d), "r"(0u) : "memory");
        asm volatile("st.shared.v4.u32 [%0], {%1, %1, %1, %1};\n" :: "r"(d + B * 16), "r"(0u) : "memory");
      }
    }
  };
  const u32 nq = niter * 16;
  // issue cursor: block qi = 16 ii + ji of this thread's chunks (chunk ci, nbi blocks)
  u32 ii = 0, ji = 0, ci = blockIdx.x * B + t, nbi = nblocks(ci), si = 0;
  auto issue_next = [&]() {
    if (ii < niter && ji < nbi) issue(ci, ji, si);
    cp_commit();
    si = si + 1 == K ? 0 : si + 1;
    if (++ji == 16) { ji = 0; ii++; ci += gridDim.x * B; nbi = ii < niter ? nblocks(ci) : 0u; }
  };
  #pragma unroll 1
  for (int k = 0; k < K - 1; k++) issue_next();
  u32 cv[8];
  #pragma unroll
  for (int i = 0; i < 8; i++) cv[i] = kw[i];
  u32 c = blockIdx.x * B + t, nb = nblocks(c), sr = 0;
  #pragma unroll 1
  for (u32 q = 0; q < nq; q++) {
    const u32 j = q & 15;
    issue_next();                                                 // block q + K - 1 into the stage read at q - 1
    cp_wait<K - 1>();                                             // block q has landed
    if (j < nb) {
      u32 w[16];
      #pragma unroll
      for (int qq = 0; qq < 4; qq++) {
        uint4 x;
        asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w)
                     : "r"(rbase + (sr * 4 + qq) * B * 16) : "memory");
        w[4 * qq] = x.x; w[4 * qq + 1] = x.y; w[4 * qq + 2] = x.z; w[4 * qq + 3] = x.w;
      }
      const u32 len = (u32)min((u64)1024, L - (u64)c * 1024);
      const u32 bl = min(64u, len - j * 64);
      const u32 fl = F_KEYED | (j == 0 ? F_CHUNK_START : 0u) | (j == nb - 1 ? F_CHUNK_END : 0u)
                   | ((nchunks == 1u && j == nb - 1) ? F_ROOT : 0u);
      b3_compress(w, cv, (u64)c, bl, fl);
    }
    sr = sr + 1 == K ? 0 : sr + 1;
    if (j == 15) {                                                // end of this chunk: the group's tree (block-uniform)
      const u32 grp = blockIdx.x + (q >> 4) * gridDim.x;
      const u32 v = min(B, nchunks - grp * B);
      block_tree(cv, v, kw, ngroups == 1, wn, t);
      if (t == 0) {
        u32* dst = ngroups == 1 ? out : gout + (u64)grp * 8;
        #pragma unroll
        for (int i = 0; i < 8; i++) dst[i] = cv[i];
      }
      __syncthreads();                                            // wn is reused by the next group's tree
      #pragma unroll
      for (int i = 0; i < 8; i++) cv[i] = kw[i];
      c += gridDim.x * B; nb = nblocks(c);
    }
  }
  cp_wait<0>();
}

// warp-cooperative leaf kernel, U = 32: one warp per block, one thread per chunk; a block hashes groups of 32 consecutive
// chunks (groups blockIdx.x, blockIdx.x + gridDim.x, ...). A stage is R rows (R / 2 message blocks) of each of the 32
// chunks; the warp copies a stage with cp.async so that load instruction k covers rows k*32 .. k*32+31 of the stage slab
// (slab row rr = chunk (rr / R), row (rr % R)): 32 / R chunks x R consecutive rows, i.e. a span of 32 rows (R = 32)
// up to 32 x 32 / R rows, instead of 32 chunks 32 rows apart. Lane l computes the address of one row and copies its two
// 16-byte halves. K stages in flight per warp, across chunk boundaries; __syncwarp orders the lanes' copies (after
// cp.async.wait_group) and the reuse of a stage. Stage layout [K][R/2][4][32] x 16 bytes (conflict-free 16-byte reads).
template <int R, int K, int LD, int MINB, bool SUBSET, bool CHECK>
__global__ void __launch_bounds__(32, MINB) wc32(const Mat* __restrict__ tab, const u32* __restrict__ first, int M,
    u32 nslots, u32 N, u32 nchunks, u64 key, u32* gout, u32* out, u32* err) {
  extern __shared__ uint4 ring[];                                 // K * (R/2) * 4 * 32 x 16 bytes
  __shared__ u32 wn[8];                                            // unused (one warp per block)
  constexpr int Z = 32 / R;                                        // stages per chunk
  const u32 lane = threadIdx.x;
  u32 kw[8]; key_words(key, kw);
  const u32 ngroups = (nchunks + 31) / 32;
  const u32 niter = blockIdx.x < ngroups ? (ngroups - 1 - blockIdx.x) / gridDim.x + 1 : 0;
  const u64 L = (u64)nslots * 32;
  int m = -1; u32 mf = 0, mn = 0, mrb = 0, mnu = 1; u64 mb = 0;
  const u32 rbase = (u32)__cvta_generic_to_shared(ring);
  auto nblocks = [&](u32 c) -> u32 {
    if (c >= nchunks) return 0u;
    const u32 len = (u32)min((u64)1024, L - (u64)c * 1024);
    return (len + 63) / 64;
  };
  const u32 nz = niter * Z;
  u32 zi = 0, si = 0;                                              // issue cursor: stage zi of this block, ring slot si
  auto issue_next = [&]() {
    if (zi < nz) {
      const u32 grp = blockIdx.x + (zi / Z) * gridDim.x, row0 = (zi % Z) * R;
      #pragma unroll 1
      for (int k = 0; k < R; k++) {
        const u32 rr = k * 32 + lane, tt = rr / R, ri = rr % R;
        const u32 c = grp * 32 + tt;                                // < ngroups * 32
        const u32 s = c * 32 + row0 + ri;                           // < ngroups * 1024 <= nslots + 1023 + 31*32
        const u32 d = rbase + (((si * (R / 2) + (ri >> 1)) * 4 + 2 * (ri & 1)) * 32 + tt) * 16;
        bool ok = s < nslots;
        if (ok) {
          u32 g = s;
          if (SUBSET) g = (u32)(mix64(key ^ PICK ^ ((u64)s * PICKM)) >> 32) % N;
          if (SUBSET || m < 0 || g >= mn || g < mf) {
            m = find_mat(first, M, g);
            const Mat tm = tab[m]; mb = tm.base; mrb = tm.rb; mf = tm.first; mn = __ldg(first + m + 1); mnu = max(1u, mrb / 32);
          }
          const u64 hh = mix64(key ^ ((u64)g * GOLD));
          const u32 off = ((u32)(hh >> 32) % mnu) * 32;
          if (CHECK) {
            const bool bad = (m < 0) | (m >= M) | (g < mf) | (g >= mn) | (off + 32 > mrb) | (mf != __ldg(first + m));
            if (bad) { atomicOr(err, 1u); ok = false; }
          }
          if (ok) {
            const char* p = (const char*)mb + (u64)(g - mf) * mrb + off;
            cp16<LD>(d, p); cp16<LD>(d + 32 * 16, p + 16);
          }
        }
        if (!ok) {
          asm volatile("st.shared.v4.u32 [%0], {%1, %1, %1, %1};\n" :: "r"(d), "r"(0u) : "memory");
          asm volatile("st.shared.v4.u32 [%0], {%1, %1, %1, %1};\n" :: "r"(d + 32 * 16), "r"(0u) : "memory");
        }
      }
    }
    cp_commit();
    zi++; si = si + 1 == K ? 0 : si + 1;
  };
  #pragma unroll 1
  for (int k = 0; k < K - 1; k++) issue_next();
  u32 cv[8];
  #pragma unroll
  for (int i = 0; i < 8; i++) cv[i] = kw[i];
  u32 c = blockIdx.x * 32 + lane, nb = nblocks(c), sr = 0;
  #pragma unroll 1
  for (u32 z = 0; z < nz; z++) {
    __syncwarp();                                                   // every lane has read the stage refilled now
    issue_next();                                                   // stage z + K - 1 into the slot read at z - 1
    cp_wait<K - 1>();                                               // this lane's copies of stage z have landed
    __syncwarp();                                                   // ... and every other lane's
    const u32 zz = z % Z;
    #pragma unroll 1
    for (int bb = 0; bb < R / 2; bb++) {
      const u32 j = zz * (R / 2) + bb;
      if (j < nb) {
        u32 w[16];
        #pragma unroll
        for (int qq = 0; qq < 4; qq++) {
          uint4 x;
          asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w)
                       : "r"(rbase + (((sr * (R / 2) + bb) * 4 + qq) * 32 + lane) * 16) : "memory");
          w[4 * qq] = x.x; w[4 * qq + 1] = x.y; w[4 * qq + 2] = x.z; w[4 * qq + 3] = x.w;
        }
        const u32 len = (u32)min((u64)1024, L - (u64)c * 1024);
        const u32 bl = min(64u, len - j * 64);
        const u32 fl = F_KEYED | (j == 0 ? F_CHUNK_START : 0u) | (j == nb - 1 ? F_CHUNK_END : 0u)
                     | ((nchunks == 1u && j == nb - 1) ? F_ROOT : 0u);
        b3_compress(w, cv, (u64)c, bl, fl);
      }
    }
    sr = sr + 1 == K ? 0 : sr + 1;
    if (zz == Z - 1) {                                              // end of this chunk: the group's tree (warp-uniform)
      const u32 grp = blockIdx.x + (z / Z) * gridDim.x;
      const u32 v = min(32u, nchunks - grp * 32);
      block_tree(cv, v, kw, ngroups == 1, wn, lane);                // v <= 32: warp levels only, wn untouched
      if (lane == 0) {
        u32* dst = ngroups == 1 ? out : gout + (u64)grp * 8;
        #pragma unroll
        for (int i = 0; i < 8; i++) dst[i] = cv[i];
      }
      #pragma unroll
      for (int i = 0; i < 8; i++) cv[i] = kw[i];
      c += gridDim.x * 32; nb = nblocks(c);
    }
  }
  cp_wait<0>();
}

// ---- warp-specialised leaf kernel (ws32) ----
__device__ __forceinline__ void mb_init(u32 bar, u32 count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mb_arrive(u32 bar) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared.b64 st, [%0];\n}\n" :: "r"(bar) : "memory");
}
// arrive on bar once every cp.async this thread issued before has completed (expected count includes this arrival)
__device__ __forceinline__ void mb_arrive_cp(u32 bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];\n" :: "r"(bar) : "memory");
}
// bounded wait for the completion of the phase of parity par; returns false (and sets err bit 4) on timeout
__device__ __forceinline__ bool mb_wait(u32 bar, u32 par, u32* err) {
  #pragma unroll 1
  for (u32 it = 0; it < (1u << 22); it++) {
    u32 ok;
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(bar), "r"(par) : "memory");
    if (ok) return true;
  }
  atomicOr(err, 4u);
  return false;
}
// 16-byte cp.async with a source size (0: zero fill, nothing read)
template <int LD> __device__ __forceinline__ void cp16z(u32 dst, const void* src, u32 n) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(n) : "memory");
}

// Warp-specialised leaf kernel, U = 32: one block per SM (persistent), H hash warps and G gather warps. Hash-warp slot
// (block b, warp h) = b * H + h hashes the groups of 32 consecutive chunks slot, slot + gridDim.x * H, ... (one thread
// per chunk); its message blocks come through a ring of K stages in shared memory (stage = block j of its 32 chunks:
// 64 rows, 2 KB), filled by gather warp h % G with cp.async. Handshakes per stage: full[h][s] (32 arrivals, one per
// gather lane, each when that lane's copies have landed: cp.async.mbarrier.arrive.noinc) and empty[h][s] (1 arrival,
// hash lane 0 after a __syncwarp once the stage is read). The gather warps never wait on memory, only on free stages,
// so the memory system stays fed while the hash warps compute. All waits are bounded (error bit 4 on timeout).
// Stage layout [H][K][4][32] x 16 bytes (conflict-free 16-byte reads).
template <int K, int H, int G, int LD, bool SUBSET, bool CHECK>
__global__ void __launch_bounds__(32 * (H + G), 1) ws32(const Mat* __restrict__ tab, const u32* __restrict__ first, int M,
    u32 nslots, u32 N, u32 nchunks, u64 key, u32* gout, u32* out, u32* err) {
  extern __shared__ uint4 ring[];                                 // H * K * 4 * 32 x 16 bytes
  __shared__ __align__(8) unsigned long long fullb[H * K], emptyb[H * K];
  __shared__ u32 wn[8];                                            // unused (warp-level trees only)
  const u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const u32 rbase = (u32)__cvta_generic_to_shared(ring);
  const u32 fb = (u32)__cvta_generic_to_shared(fullb), eb = (u32)__cvta_generic_to_shared(emptyb);
  if (threadIdx.x == 0) {
    #pragma unroll 1
    for (int i = 0; i < H * K; i++) { mb_init(fb + 8 * i, 32u); mb_init(eb + 8 * i, 1u); }
  }
  __syncthreads();
  const u32 ngroups = (nchunks + 31) / 32;
  const u32 nhs = gridDim.x * H;                                   // hash-warp slots
  const u64 L = (u64)nslots * 32;
  auto rounds_of = [&](u32 h) -> u32 {
    const u32 s0 = blockIdx.x * H + h;
    return s0 < ngroups ? (ngroups - 1 - s0) / nhs + 1 : 0u;
  };
  auto nblocks = [&](u32 c) -> u32 {
    if (c >= nchunks) return 0u;
    const u32 len = (u32)min((u64)1024, L - (u64)c * 1024);
    return (len + 63) / 64;
  };
  if (warp < H) {                                                  // ---- hash warp
    const u32 h = warp, nq = rounds_of(h) * 16;
    u32 kw[8]; key_words(key, kw);
    u32 cv[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) cv[i] = kw[i];
    u32 s = 0, k = 0;                                               // stage q % K, use q / K
    #pragma unroll 1
    for (u32 q = 0; q < nq; q++) {
      const u32 j = q & 15, grp = blockIdx.x * H + h + (q >> 4) * nhs;   // grp < ngroups (q < rounds * 16)
      const u32 c = grp * 32 + lane, nb = nblocks(c);
      mb_wait(fb + 8 * (h * K + s), k & 1u, err);
      u32 w[16];
      #pragma unroll
      for (int qq = 0; qq < 4; qq++) {
        uint4 x;
        asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w)
                     : "r"(rbase + (((h * K + s) * 4 + qq) * 32 + lane) * 16) : "memory");
        w[4 * qq] = x.x; w[4 * qq + 1] = x.y; w[4 * qq + 2] = x.z; w[4 * qq + 3] = x.w;
      }
      __syncwarp();
      if (lane == 0) mb_arrive(eb + 8 * (h * K + s));             // the stage may be refilled
      if (j < nb) {
        const u32 len = (u32)min((u64)1024, L - (u64)c * 1024);
        const u32 bl = min(64u, len - j * 64);
        const u32 fl = F_KEYED | (j == 0 ? F_CHUNK_START : 0u) | (j == nb - 1 ? F_CHUNK_END : 0u)
                     | ((nchunks == 1u && j == nb - 1) ? F_ROOT : 0u);
        b3_compress(w, cv, (u64)c, bl, fl);
      }
      if (j == 15) {                                                // end of this group of 32 chunks (warp-uniform)
        const u32 v = min(32u, nchunks - grp * 32);
        block_tree(cv, v, kw, ngroups == 1, wn, lane);              // v <= 32: warp levels only (t = lane)
        if (lane == 0) {
          u32* dst = ngroups == 1 ? out : gout + (u64)grp * 8;
          #pragma unroll
          for (int i = 0; i < 8; i++) dst[i] = cv[i];
        }
        #pragma unroll
        for (int i = 0; i < 8; i++) cv[i] = kw[i];
      }
      if (++s == K) { s = 0; k++; }
    }
  } else {                                                         // ---- gather warp
    // gather warp gw fills (h, q) for h = gw, gw + G, ... (G <= H), or for h = gw % H and q % (G / H) == gw / H
    // (G a multiple of H): one gather warp per fill, so every fill has exactly 32 arrivals
    static_assert(G <= H || G % H == 0, "G <= H or a multiple of H");
    constexpr u32 P = G > H ? G / H : 1u, HSTEP = G > H ? H : G;
    const u32 gw = warp - H, h0 = G > H ? gw % H : gw, qph = G > H ? gw / H : 0u;
    const u32 nqmax = h0 < H ? rounds_of(h0) * 16 : 0u;             // rounds_of is non-increasing in h
    const char* zsrc = (const char*)tab[0].base;                    // valid address for zero-fill copies (nothing read)
    int m = -1; u32 mf = 0, mn = 0, mrb = 0, mnu = 1; u64 mb = 0;
    u32 s = 0, k = 0;
    #pragma unroll 1
    for (u32 q = 0; q < nqmax; q++) {
      const u32 j = q & 15;
      #pragma unroll 1
      #pragma unroll 1
      for (u32 h = h0; h < H; h += HSTEP) {
        if (q % P != qph || q >= rounds_of(h) * 16) continue;        // warp-uniform
        if (k >= 1) mb_wait(eb + 8 * (h * K + s), (k - 1) & 1u, err);
        const u32 grp = blockIdx.x * H + h + (q >> 4) * nhs;        // < ngroups
        const u32 c = grp * 32 + lane;
        #pragma unroll
        for (int hh = 0; hh < 2; hh++) {
          const u32 sl = c * 32 + 2 * j + hh;                       // < ngroups * 1024 < 2^31 + 1024
          const u32 d = rbase + (((h * K + s) * 4 + 2 * hh) * 32 + lane) * 16;
          const char* p = zsrc; u32 n = 0;
          if (sl < nslots) {
            u32 g = sl;
            if (SUBSET) g = (u32)(mix64(key ^ PICK ^ ((u64)sl * PICKM)) >> 32) % N;
            if (SUBSET || m < 0 || g >= mn || g < mf) {
              m = find_mat(first, M, g);
              const Mat tm = tab[m]; mb = tm.base; mrb = tm.rb; mf = tm.first; mn = __ldg(first + m + 1); mnu = max(1u, mrb / 32);
            }
            const u64 hv = mix64(key ^ ((u64)g * GOLD));
            const u32 off = ((u32)(hv >> 32) % mnu) * 32;
            bool ok = true;
            if (CHECK) {
              const bool bad = (m < 0) | (m >= M) | (g < mf) | (g >= mn) | (off + 32 > mrb) | (mf != __ldg(first + m));
              if (bad) { atomicOr(err, 1u); ok = false; }
            }
            if (ok) { p = (const char*)mb + (u64)(g - mf) * mrb + off; n = 16; }
          }
          cp16z<LD>(d, p, n); cp16z<LD>(d + 32 * 16, n ? p + 16 : p, n);
        }
        mb_arrive_cp(fb + 8 * (h * K + s));
      }
      if (++s == K) { s = 0; k++; }
    }
    asm volatile("cp.async.wait_all;\n" ::: "memory");             // no copies outstanding when the warp exits
  }
}

// core_b3's tree over v chaining values in shared memory (9-word stride), for the reduce kernel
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
// one tree level above the leaves (core_b3): groups of 2 blockDim.x chaining values -> one each (gout), or the hash (out)
__global__ void __launch_bounds__(1024) reduce_kernel(const u32* __restrict__ in, u32 n, u64 key, u32* gout, u32* out) {
  extern __shared__ u32 tree[];
  u32 kw[8]; key_words(key, kw);
  const u32 G = 2 * blockDim.x, base = blockIdx.x * G, v = min(G, n - base), n1 = (v + 1) >> 1;
  const bool top = gridDim.x == 1;
  const u32 t = threadIdx.x;
  if (t < (v >> 1)) {
    u32 l[8], r[8], o[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) { l[i] = in[(u64)(base + 2 * t) * 8 + i]; r[i] = in[(u64)(base + 2 * t + 1) * 8 + i]; }
    parent_cv(l, r, kw, o, top && n1 == 1u);
    #pragma unroll
    for (int i = 0; i < 8; i++) tree[t * 9 + i] = o[i];
  } else if ((v & 1u) && t == (v >> 1)) {
    #pragma unroll
    for (int i = 0; i < 8; i++) tree[t * 9 + i] = in[(u64)(base + v - 1) * 8 + i];
  }
  __syncthreads();
  tree_reduce(tree, n1, kw, top, top ? out : gout + (u64)blockIdx.x * 8);
}
"""

HOST_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <vector>
""" + KERNEL_SRC + r"""
typedef void (*KFn)(const Mat*, const u32*, int, u32, u32, u32, u64, u32*, u32*, u32*);
template <int K, int LD, int MINB> KFn pick3(bool subset, bool check) {
  if (subset) return check ? leaf32<K, LD, MINB, true, true> : leaf32<K, LD, MINB, true, false>;
  return check ? leaf32<K, LD, MINB, false, true> : leaf32<K, LD, MINB, false, false>;
}
template <int R, int K, int LD, int MINB> KFn pickw(bool subset, bool check) {
  if (subset) return check ? wc32<R, K, LD, MINB, true, true> : wc32<R, K, LD, MINB, true, false>;
  return check ? wc32<R, K, LD, MINB, false, true> : wc32<R, K, LD, MINB, false, false>;
}
template <int K, int H, int G> KFn picks(bool subset, bool check) {
  if (subset) return check ? ws32<K, H, G, 0, true, true> : ws32<K, H, G, 0, true, false>;
  return check ? ws32<K, H, G, 0, false, true> : ws32<K, H, G, 0, false, false>;
}
// R = 0: leaf32 (one thread per chunk, own ring); R > 0: wc32 (warp-cooperative, block = 32); R < 0: ws32 with
// H = -R hash warps and G = minb gather warps (block = 32 (H + G))
static KFn pick(int R, int K, int ld, int minb, bool subset, bool check) {
#define PS(KK, HH, GG) if (R == -HH && K == KK && minb == GG && ld == 0) return picks<KK, HH, GG>(subset, check);
  PS(8, 9, 3)
#undef PS
#define PK(KK, LL, MB) if (R == 0 && K == KK && ld == LL && minb == MB) return pick3<KK, LL, MB>(subset, check);
  PK(3, 0, 8)
#undef PK
#define PW(RR, KK, LL, MB) if (R == RR && K == KK && ld == LL && minb == MB) return pickw<RR, KK, LL, MB>(subset, check);
#undef PW
  return nullptr;
}
struct Cfg { KFn fn; const Mat* tab; const u32* first; int M; u32 nslots, N, nchunks; u32 *b0, *b1, *out, *err;
             int grid, block, smem, rblock, gsize; };
static std::vector<Cfg> cfgs;
int64_t make_cfg(int64_t R, int64_t K, int64_t ld, int64_t minb, int64_t subset, int64_t check, int64_t tab, int64_t first, int64_t M,
                 int64_t nslots, int64_t N, int64_t nchunks, int64_t b0, int64_t b1, int64_t outp, int64_t errp, int64_t block,
                 int64_t rblock, int64_t grid_n) {
  KFn fn = pick((int)R, (int)K, (int)ld, (int)minb, subset != 0, check != 0);
  TORCH_CHECK(fn != nullptr, "b3_u32: no kernel for this configuration");
  TORCH_CHECK(R < 0 ? block == 32 * (-R + minb) : (block == 32 || block == 64 || block == 128), "b3_u32: block");
  TORCH_CHECK(R <= 0 || block == 32, "b3_u32: the warp-cooperative kernel needs block 32");
  TORCH_CHECK(grid_n >= 1 && grid_n < (1ll << 31), "b3_u32: grid");
  TORCH_CHECK(rblock >= 1 && rblock <= 1024 && (rblock & (rblock - 1)) == 0, "b3_u32: rblock must be a power of two <= 1024");
  TORCH_CHECK(nslots >= 1 && nslots < (1ll << 31) && N >= 1 && N < (1ll << 31) && M >= 1, "b3_u32: slots / rows");
  TORCH_CHECK(nchunks == (nslots * 32 + 1023) / 1024, "b3_u32: chunks");
  const int64_t gsize = R < 0 ? 32 : block;                       // chunks per group
  const int64_t grid = std::min(grid_n, R < 0 ? ((nchunks + 31) / 32 + (-R) - 1) / (-R) : (nchunks + block - 1) / block);
  TORCH_CHECK(grid >= 1 && grid < (1ll << 31), "b3_u32: grid");
  const int smem = R == 0 ? (int)(K * 4 * block * 16) : R > 0 ? (int)(K * (R / 2) * 4 * 32 * 16) : (int)((-R) * K * 4 * 32 * 16);
  TORCH_CHECK(smem <= 200 * 1024, "b3_u32: shared memory");
  TORCH_CHECK(cudaFuncSetAttribute((const void*)fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess,
              "b3_u32: shared memory attribute");
  Cfg c{fn, (const Mat*)tab, (const u32*)first, (int)M, (u32)nslots, (u32)N, (u32)nchunks, (u32*)b0, (u32*)b1,
        (u32*)outp, (u32*)errp, (int)grid, (int)block, smem, (int)rblock, (int)gsize};
  cfgs.push_back(c);
  return (int64_t)cfgs.size() - 1;
}
void launch(int64_t h, int64_t seed) {
  const Cfg& c = cfgs[h];
  const u64 key = mix64((u64)seed + GOLD);
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  c.fn<<<c.grid, c.block, c.smem, st>>>(c.tab, c.first, c.M, c.nslots, c.N, c.nchunks, key, c.b0, c.out, c.err);
  u32 n = (c.nchunks + (u32)c.gsize - 1) / (u32)c.gsize;         // groups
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
  int nb = 0; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, (const void*)c.fn, c.block, c.smem);
  return {a.numRegs, nb, c.grid, c.block, (int64_t)a.localSizeBytes, c.smem};
}
"""

CPP_DECL = r"""
#include <vector>
int64_t make_cfg(int64_t R, int64_t K, int64_t ld, int64_t minb, int64_t subset, int64_t check, int64_t tab, int64_t first, int64_t M,
                 int64_t nslots, int64_t N, int64_t nchunks, int64_t b0, int64_t b1, int64_t outp, int64_t errp, int64_t block,
                 int64_t rblock, int64_t grid_n);
void launch(int64_t h, int64_t seed);
std::vector<int64_t> cfg_info(int64_t h);
"""

_ext = None
def ext():
    global _ext
    if _ext is None:
        from torch.utils.cpp_extension import load_inline
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
        tag = hashlib.sha1((HOST_SRC + CPP_DECL).encode()).hexdigest()[:10]
        bdir = f"{BUILD}/{tag}"; os.makedirs(bdir, exist_ok=True)
        _ext = load_inline(name=f"b3_u32_ext_{tag}", cpp_sources=CPP_DECL, cuda_sources=HOST_SRC,
                           functions=["make_cfg", "launch", "cfg_info"],
                           extra_cuda_cflags=["-O3", "-std=c++20"], build_directory=bdir, verbose=False)
    return _ext

class Leaf32:
    def __init__(self, table, S=None, check=True, R=0, K=3, block=128, ld=0, minb=8, rblock=512, bps=None):
        assert ld in (0, 5) and R in (0, 4, 8, 16, 32, -7, -9)
        if R < 0: assert block == 32 * (-R + minb) and K in (6, 8, 10)
        else: assert block in (32, 64, 128) and K in (2, 3) and (R == 0 or block == 32)
        assert all(rb % 32 == 0 and rb >= 32 for rb in table.rb)
        assert all(b % 16 == 0 for b in table.base)
        nslots = table.N if S is None else int(S)
        assert 1 <= nslots < 2 ** 31
        nchunks = -(-nslots * 32 // 1024)
        ngroups = -(-nchunks // (32 if R < 0 else block))
        assert ngroups < 2 ** 31
        self.table = table
        self.b0 = torch.zeros(ngroups * 8, dtype=torch.int32, device="cuda")
        self.b1 = torch.zeros(max(1, -(-ngroups // (2 * rblock))) * 8, dtype=torch.int32, device="cuda")
        self.R, self.K, self.bps = R, K, bps
        self.misc = torch.zeros(64, dtype=torch.int32, device="cuda")                  # out [0, 8), err [32]
        self.out = self.misc[:8]
        e = ext()
        grid_n = bps * torch.cuda.get_device_properties(0).multi_processor_count if bps else 2 ** 31 - 1
        if bps and table.N < 10000: grid_n = 1      # bring-up tables: one block strides over every group (test coverage)
        self.h = e.make_cfg(R, K, ld, minb, int(S is not None), int(check), table.mats.data_ptr(), table.first.data_ptr(),
                            table.M, nslots, table.N, nchunks, self.b0.data_ptr(), self.b1.data_ptr(),
                            self.misc.data_ptr(), self.misc[32:].data_ptr(), block, rblock, grid_n)
        h = self.h
        self.launch = lambda seed: e.launch(h, seed)
    def response(self, seed):
        ext().launch(self.h, seed)
        return core_b3.words_hex(self.out.cpu().numpy().view(np.uint32))
    def error(self):
        return int(self.misc[32].item()) & 0xFFFFFFFF
    def info(self):
        regs, nb, grid, block, local, smem = ext().cfg_info(self.h)
        return dict(regs=regs, blocks_per_sm=nb, grid=grid, block=block, local_bytes=local, smem=smem)

def make(table, variant, S=None, check=True):
    assert variant in VARIANTS, variant
    if variant == "base":
        return core_b3.Challenge(table, U=U, S=S, check=check, P=2, ld=0, block=128)
    return Leaf32(table, S=S, check=check, **CFG[variant])

# b3_u64: the U = 64 track of the BLAKE3 challenge-response optimisation (README.md; the
# timings of every variant are in results/b3_u64.jsonl).
# The response is the standard BLAKE3 keyed hash (first 32 bytes) of the challenged units (core.py's rows and units,
# U = 64 bytes each) concatenated in slot order; it equals core_b3.reference bit for bit.
# Kernel leaf64p (one launch per challenge):
#   - one CTA of 128 threads per group of 256 chunks (1024-byte BLAKE3 chunks = 16 units = 16 compressions); grid =
#     ngroups; 72 registers and 20 KB of shared memory, so 7 CTAs/SM and all 880 groups of the real table are resident
#     at once (one wave). Thread t hashes chunk 256 g + t, then chunk 256 g + 128 + t: every thread has the same work;
#   - every lane copies its OWN unit with 4 x cp.async (16 B, immediate offsets) into its own 80-byte slot of a 2-stage
#     ring (stride 80: conflict-free LDS.128), one block ahead of the compression; the matrix lookup and the bounds
#     checks run once per chunk; a unit costs mix64 + a Lemire fastmod (64-bit magic per matrix, host table) + one
#     address multiply-add (a general per-unit path covers chunks that straddle matrices and S-subsets);
#   - the compression is fully unrolled with the message schedule baked in (no permutation moves); the three-input adds
#     are forced onto IMAD (`mad.lo` with a runtime one), the two-input adds left to ptxas (IMAD.IADD), so the ALU pipe
#     carries only the 32 rotations + 32 XORs per round; the pair loop is NOT unrolled (one copy of the hot loop: the
#     instruction cache matters, -3.7 %);
#   - in-block tree in shared memory (aliasing the ring), then a fused hierarchical reduce: the last CTA (atomic counter)
#     of each aligned super group of 8 groups reduces their 8 chaining values, the last super group reduces the
#     super chaining values to the root. No CTA ever waits for another; the last arrivers reset the counters.
# The BLAKE3 G function follows Pearl Research Labs' round (miner/pearl-gemm/csrc/blake3/blake3.cuh, commit d7c517d,
# ISC License, Copyright (c) 2025-2026 Pearl Research Labs), used through core_b3.py; the message schedule is BLAKE3's
# permutation applied r times. tree_reduce is core_b3's.
import os, sys, hashlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import core_b3

U = 64
HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = f"{HERE}/build/b3_u64"

# P2mHu: the final kernel (round 1, unchanged in round 2). The PROF template flag (globaltimer phase stamps, round 1's
# P2mHuT) is kept in the kernel but no longer instantiated.
# Round 2 (notes "ROUND 2"): the kernel template also carries the measured round-2 options, none of which beat P2mHu:
# TPB = 32 (W32, 1-warp CTAs over 64-chunk groups: +11.7 %), TAM = 1 (plain-add tree compressions: +1.3 %), TW
# (warp-only last tree levels: +5.6 % with TAM 1), LAM = 2 (bulk's mix5p leaf G: 0 %), TV (tree warp spread over
# sub-partitions: S 0 %, SB +2.6 %). Only P2mHu and P2mHuS (TV = 1, tied with P2mHu) are instantiated.
CFG = {
    "P2mHu":  dict(cfg=0, prof=False, tpb=128),
    "P2mHuS": dict(cfg=7, prof=False, tpb=128),
}
VARIANTS = ["P2mHu", "P2mHuS"]

# ------------------------------------------------------------------------------------------- generated CUDA source
SCHED = [list(range(16))]
for _ in range(6): SCHED.append([SCHED[-1][p] for p in core_b3.PERM])
GIDX = [(0, 4, 8, 12), (1, 5, 9, 13), (2, 6, 10, 14), (3, 7, 11, 15), (0, 5, 10, 15), (1, 6, 11, 12), (2, 7, 8, 13), (3, 4, 9, 14)]

def _rounds():
    out = []
    for r in range(7):
        s = SCHED[r]
        for i, (a, b, c, d) in enumerate(GIDX):
            out.append(f"  G_(v{a}, v{b}, v{c}, v{d}, m{s[2 * i]}, m{s[2 * i + 1]});")
    return "\n".join(out)

KERNEL_SRC = r"""
#include <cuda_runtime.h>
#include <stdint.h>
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
constexpr int NSTAGE = 2;                    // ring stages per lane: copies run one block ahead
struct Mat { u64 base; u32 rb; u32 first; };

__host__ __device__ __forceinline__ u64 mix64(u64 x) {
  x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33; return x;
}
__device__ __forceinline__ int find_mat(const u32* __restrict__ first, int M, u32 g) {
  int lo = 0, hi = M;
  while (hi - lo > 1) { int mid = (lo + hi) >> 1; if (__ldg(first + mid) <= g) lo = mid; else hi = mid; }
  return lo;
}
// three-input adds as two IMADs with a runtime one (ptxas cannot fold them into IADD3 on the ALU pipe); two-input adds
// plain (ptxas emits IMAD.IADD on the FMA pipe)
__device__ __forceinline__ u32 imad_add(u32 a, u32 b, u32 one) {
  u32 r; asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(one), "r"(b)); return r;
}
__device__ __forceinline__ u32 add3(u32 a, u32 b, u32 x, u32 one) { return imad_add(imad_add(a, x, one), b, one); }
__device__ __forceinline__ u32 rotr(u32 x, u32 n) { return __funnelshift_r(x, x, n); }
__device__ __forceinline__ u32 rotr16p(u32 x) { u32 r; asm("prmt.b32 %0, %1, 0, 0x1032;" : "=r"(r) : "r"(x)); return r; }
__device__ __forceinline__ u32 rotr8p(u32 x) { u32 r; asm("prmt.b32 %0, %1, 0, 0x0321;" : "=r"(r) : "r"(x)); return r; }
// BLAKE3 G (spec 2.2; the add / xor / rotate sequence of Pearl Research Labs' BLAKE3_ROUND, ISC License)
#define G_(a, b, c, d, x, y)                                                                          \
  if (AM == 0) {                                                                                      \
    a = add3(a, b, x, one); d = rotr(d ^ a, 16); c = c + d; b = rotr(b ^ c, 12);                      \
    a = add3(a, b, y, one); d = rotr(d ^ a, 8);  c = c + d; b = rotr(b ^ c, 7);                       \
  } else if (AM == 1) {                                                                               \
    a = a + b + x; d = rotr(d ^ a, 16); c = c + d; b = rotr(b ^ c, 12);                               \
    a = a + b + y; d = rotr(d ^ a, 8);  c = c + d; b = rotr(b ^ c, 7);                                \
  } else {                                                                                            \
    a = imad_add(a, x, one) + b; d = rotr16p(d ^ a); c = c + d; b = rotr(b ^ c, 12);                  \
    a = imad_add(a, y, one) + b; d = rotr8p(d ^ a);  c = c + d; b = rotr(b ^ c, 7);                   \
  }
// one compression, fully unrolled with the message schedule baked in: cv <- first 8 output words
template <int AM> __device__ __forceinline__ void compress(const u32 (&m)[16], u32 (&cv)[8], u32 ctr_lo, u32 ctr_hi, u32 blen, u32 flags,
                                         u32 one) {
  const u32 m0 = m[0], m1 = m[1], m2 = m[2], m3 = m[3], m4 = m[4], m5 = m[5], m6 = m[6], m7 = m[7],
            m8 = m[8], m9 = m[9], m10 = m[10], m11 = m[11], m12 = m[12], m13 = m[13], m14 = m[14], m15 = m[15];
  u32 v0 = cv[0], v1 = cv[1], v2 = cv[2], v3 = cv[3], v4 = cv[4], v5 = cv[5], v6 = cv[6], v7 = cv[7];
  u32 v8 = 0x6A09E667u, v9 = 0xBB67AE85u, v10 = 0x3C6EF372u, v11 = 0xA54FF53Au;
  u32 v12 = ctr_lo, v13 = ctr_hi, v14 = blen, v15 = flags;
@ROUNDS@
  cv[0] = v0 ^ v8; cv[1] = v1 ^ v9; cv[2] = v2 ^ v10; cv[3] = v3 ^ v11;
  cv[4] = v4 ^ v12; cv[5] = v5 ^ v13; cv[6] = v6 ^ v14; cv[7] = v7 ^ v15;
}
__device__ __forceinline__ void key_words(u64 key, u32 (&kw)[8]) {
  #pragma unroll
  for (int j = 0; j < 4; j++) { const u64 x = mix64(key ^ ((u64)(j + 1) * KEYC)); kw[2 * j] = (u32)x; kw[2 * j + 1] = (u32)(x >> 32); }
}
template <int AM> __device__ __forceinline__ void parent_cv(const u32* l, const u32* r, const u32 (&kw)[8], u32 (&o)[8], bool root, u32 one) {
  u32 m[16];
  #pragma unroll
  for (int i = 0; i < 8; i++) { m[i] = l[i]; m[8 + i] = r[i]; o[i] = kw[i]; }
  compress<AM>(m, o, 0u, 0u, 64u, F_KEYED | F_PARENT | (root ? F_ROOT : 0u), one);
}
// BLAKE3's tree over v chaining values tree[0 .. v-1] (9-word stride): adjacent pairs merge level by level, an odd last
// value is carried up (left-balanced tree for aligned power-of-two groups); top: this is the whole tree (last merge =
// root). Thread 0 writes the result to dst. Every thread of the block calls it (v is block-uniform); needs v <= 2 x
// blockDim. From core_b3.
template <int AM, bool TW = false> __device__ __forceinline__ void tree_reduce(u32* tree, u32 v, const u32 (&kw)[8], bool top, u32* dst, u32 one,
                                                                              u32 vt) {
  u32 n = v;
  while (n > (TW ? 64u : 1u)) {
    const u32 half = n >> 1, nn = (n + 1) >> 1;
    u32 l[8], r[8], o[8];
    const bool act = vt < half, carry = (n & 1u) && vt == half;
    if (act) {
      #pragma unroll
      for (int i = 0; i < 8; i++) { l[i] = tree[(2 * vt) * 9 + i]; r[i] = tree[(2 * vt + 1) * 9 + i]; }
    }
    if (carry) {
      #pragma unroll
      for (int i = 0; i < 8; i++) o[i] = tree[(n - 1) * 9 + i];
    }
    __syncthreads();
    if (act) parent_cv<AM>(l, r, kw, o, top && nn == 1u, one);
    if (act || carry) {
      #pragma unroll
      for (int i = 0; i < 8; i++) tree[vt * 9 + i] = o[i];
    }
    __syncthreads();
    n = nn;
  }
  // TW: n <= 64 values left: half <= 32 active threads and an odd n <= 63 carries thread half <= 31, i.e. warp 0 alone
  if (TW && vt < 32u) {
    while (n > 1) {
      const u32 half = n >> 1, nn = (n + 1) >> 1;
      u32 l[8], r[8], o[8];
      const bool act = vt < half, carry = (n & 1u) && vt == half;
      if (act) {
        #pragma unroll
        for (int i = 0; i < 8; i++) { l[i] = tree[(2 * vt) * 9 + i]; r[i] = tree[(2 * vt + 1) * 9 + i]; }
      }
      if (carry) {
        #pragma unroll
        for (int i = 0; i < 8; i++) o[i] = tree[(n - 1) * 9 + i];
      }
      __syncwarp();
      if (act) parent_cv<AM>(l, r, kw, o, top && nn == 1u, one);
      if (act || carry) {
        #pragma unroll
        for (int i = 0; i < 8; i++) tree[vt * 9 + i] = o[i];
      }
      __syncwarp();
      n = nn;
    }
  }
  if (vt == 0) {
    #pragma unroll
    for (int i = 0; i < 8; i++) dst[i] = tree[i];
  }
  __syncthreads();
}
__device__ __forceinline__ void cp16(u32 dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int NW> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(NW) : "memory"); }
// x mod d for 32-bit x, d >= 1, with Lemire's 64-bit magic M = floor((2^64 - 1) / d) + 1 (host table per matrix)
__device__ __forceinline__ u32 fastmod(u32 x, u64 M, u32 d) { return (u32)__umul64hi(M * (u64)x, (u64)d); }
__device__ __forceinline__ u64 gtimer() { u64 t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }

// leaf64p: see the header of b3_u64.py. gout: ngroups x 8 words (group chaining values); gtmp: nsup x 8 words (super
// group chaining values); cnt: nsup counters, ctr[1]: super-group counter (all zero between launches); out: 8 words;
// err: error flag. PROF: diagnostics in prof = (u64*)(ctr + 8), 12 u64.
template <bool SUBSET, bool CHECK, bool PROF, int TPB, int TAM, int LAM = 0, bool TW = false, int TV = 0>
__global__ void __launch_bounds__(TPB, TPB == 128 ? 7 : 28) leaf64p(const Mat* __restrict__ tab, const u32* __restrict__ first,
    const u64* __restrict__ magic, int M, u32 nslots, u32 N, u32 nchunks, u64 key, u32 one, u32* gout, u32* gtmp,
    u32* ctr, u32* out, u32* err, u32* cnt) {
  constexpr u32 GCH = 2u * TPB, SGS = TPB == 128 ? 8u : 64u;   // chunks per group, groups per super group
  static_assert(SGS <= 2u * TPB && GCH * 36u <= (TPB / 32) * NSTAGE * 2560u, "tree sizes");
  extern __shared__ uint4 ring[];                        // TPB / 32 warps x NSTAGE x 32 lanes x 80 bytes; the tree aliases it
  u32* tree = (u32*)ring;
  __shared__ u32 slast, sw0;
  if (threadIdx.x == 0) {                                // tree warp w0 (CTA-uniform via shared; read after the barrier)
    u32 w0 = 0;
    if (TV == 1) { u32 wi; asm volatile("mov.u32 %0, %%warpid;" : "=r"(wi)); w0 = ((wi >> 2) - wi) & 3u; }
    if (TV == 2) w0 = (blockIdx.x / 132u) & 3u;
    sw0 = TPB == 128 ? w0 : 0u;
  }
  u64* prof = (u64*)(ctr + 8);
  u64 pt0 = 0, pc0 = 0;
  if (PROF && threadIdx.x == 0) { pt0 = gtimer(); pc0 = clock64(); atomicMin((unsigned long long*)prof, (unsigned long long)pt0); }
  u32 kw[8]; key_words(key, kw);
  const u32 lane = threadIdx.x & 31u, wid = threadIdx.x >> 5;
  const u32 slot0 = (u32)__cvta_generic_to_shared(ring) + wid * (NSTAGE * 2560u) + lane * 80u;
  const uint4* rslot = (const uint4*)((const char*)ring + wid * (NSTAGE * 2560u) + lane * 80u);
  const u32 ngroups = (nchunks + GCH - 1u) / GCH;
  const u32 grp = blockIdx.x;                            // host: gridDim.x == ngroups
  int m = -1; u32 mf = 0, mn = 0, mrb = 0, mnu = 1; u64 mb = 0;
  // general path: the global address of the unit of slot s, or 0 (error flag 1) if a CHECK fails
  auto unit_addr = [&](u32 s) -> u64 {
    u32 g = s;
    if (SUBSET) g = (u32)(mix64(key ^ PICK ^ ((u64)s * PICKM)) >> 32) % N;
    if (SUBSET || m < 0 || g >= mn || g < mf) {
      m = find_mat(first, M, g);
      const Mat t = tab[m]; mb = t.base; mrb = t.rb; mf = t.first; mn = __ldg(first + m + 1); mnu = mrb / 64u;
    }
    const u64 h = mix64(key ^ ((u64)g * GOLD));
    const u32 off = ((u32)(h >> 32) % mnu) * 64u;
    if (CHECK) {
      const bool bad = (m < 0) | (m >= M) | (g < mf) | (g >= mn) | (off + 64u > mrb) | (mf != __ldg(first + m));
      if (bad) { atomicOr(err, 1u); return 0ull; }
    }
    return mb + (u64)(g - mf) * mrb + off;
  };
  // issuer state: chunk ic (inb blocks, rows is0 ..), next block ij; fast: all rows in one matrix (row is0 at rowp,
  // frb bytes per row, fnu units per row, fmg its fastmod magic), checked once per chunk
  u32 ic, inb, is0, ij = 0, ipass = 0, frb = 0, fnu = 1; u64 rowp = 0, fmg = 0; bool fast = false;
  auto setup = [&](u32 c) {
    ic = c; inb = c < nchunks ? min(16u, nslots - c * 16u) : 0u; is0 = c * 16u; fast = false;
    if (!SUBSET && inb > 0u) {
      const int fm = find_mat(first, M, is0);
      const Mat t = tab[fm];
      const u32 fn = __ldg(first + fm + 1);
      fast = (is0 + inb <= fn) && (is0 >= t.first);
      if (CHECK) fast = fast && (fm >= 0) && (fm < M) && (t.first == __ldg(first + fm)) && (t.rb >= 64u);
      if (fast) { frb = t.rb; fnu = t.rb / 64u; fmg = __ldg(magic + fm); rowp = t.base + (u64)(is0 - t.first) * t.rb; }
    }
  };
  auto issue_next = [&](u32 st) {                       // the issuer's next block -> stage st; always one commit
    if (ij == 16u && ipass == 0u) { ipass = 1u; ij = 0u; setup(ic + (u32)TPB); }
    if (ij < inb) {
      u64 a;
      if (fast) {
        const u64 h = mix64(key ^ ((u64)(is0 + ij) * GOLD));
        const u32 r = fastmod((u32)(h >> 32), fmg, fnu);
        a = rowp + (u64)ij * frb + r * 64u;
        if (CHECK && r >= fnu) { atomicOr(err, 1u); a = 0ull; }
      } else {
        a = unit_addr(is0 + ij);
      }
      if (a != 0ull) {
        const u32 d = slot0 + st * 2560u;
        cp16(d, (const char*)a); cp16(d + 16u, (const char*)a + 16); cp16(d + 32u, (const char*)a + 32); cp16(d + 48u, (const char*)a + 48);
      }
    }
    ij++;
    cp_commit();
  };
  const u32 single = nchunks == 1u ? F_ROOT : 0u;
  const u32 c0 = grp * GCH + threadIdx.x;
  setup(c0);
  #pragma unroll
  for (u32 j = 0; j < (u32)NSTAGE - 1u; j++) issue_next(j);
  u32 cst = 0, ist = NSTAGE - 1;
  u32 cv0[8], cv[8];
  #pragma unroll 1
  for (u32 q = 0; q < 2u; q++) {                         // chunk c0, then c0 + TPB: one stream of blocks
    const u32 c = c0 + q * (u32)TPB;
    const u32 nb = c < nchunks ? min(16u, nslots - c * 16u) : 0u;
    #pragma unroll
    for (int i = 0; i < 8; i++) cv[i] = kw[i];
    for (u32 j = 0; j < nb; j++) {
      cp_wait<NSTAGE - 2>();                               // this lane's copies of block j are done
      const uint4* sp = rslot + cst * 160u;
      u32 W[16];
      #pragma unroll
      for (u32 p = 0; p < 4; p++) {
        const uint4 x = sp[p];
        W[4 * p] = x.x; W[4 * p + 1] = x.y; W[4 * p + 2] = x.z; W[4 * p + 3] = x.w;
      }
      issue_next(ist);
      cst = cst + 1u == (u32)NSTAGE ? 0u : cst + 1u; ist = ist + 1u == (u32)NSTAGE ? 0u : ist + 1u;
      compress<LAM>(W, cv, c, 0u, 64u, F_KEYED | (j == 0 ? F_CHUNK_START : 0u) | (j + 1 == nb ? F_CHUNK_END | single : 0u), one);
    }
    if (q == 0u) {
      #pragma unroll
      for (int i = 0; i < 8; i++) cv0[i] = cv[i];
    }
  }
  cp_wait<0>();
  __syncthreads();                                         // every warp is done with its ring: the tree may alias it
  if (PROF && threadIdx.x == 0) atomicMax((unsigned long long*)prof + 1, (unsigned long long)gtimer());
  const u32 v = min(GCH, nchunks - grp * GCH);
  const u32 vt = (threadIdx.x + (u32)TPB - 32u * sw0) & ((u32)TPB - 1u);   // a permutation of 0 .. TPB - 1
  if (threadIdx.x < v) {
    #pragma unroll
    for (int i = 0; i < 8; i++) tree[threadIdx.x * 9 + i] = cv0[i];
  }
  if (threadIdx.x + (u32)TPB < v) {
    #pragma unroll
    for (int i = 0; i < 8; i++) tree[(threadIdx.x + (u32)TPB) * 9 + i] = cv[i];
  }
  __syncthreads();
  tree_reduce<TAM, TW>(tree, v, kw, ngroups == 1u, ngroups == 1u ? out : gout + (u64)grp * 8, one, vt);
  if (PROF && threadIdx.x == 0) {
    const u64 t = gtimer();
    atomicMax((unsigned long long*)prof + 2, (unsigned long long)t);
    if (blockIdx.x == 0) { prof[10] = clock64() - pc0; prof[11] = t - pt0; }
  }
  if (ngroups == 1u) return;                               // tree_reduce (top) wrote out
  // hierarchical fused reduce: the last CTA of super group sg (SGS aligned groups) reduces them into gtmp[sg]
  const u32 sg = grp / SGS, nsup = (ngroups + SGS - 1u) / SGS, ssz = min(SGS, ngroups - sg * SGS);
  if (threadIdx.x == 0) { __threadfence(); slast = atomicAdd(cnt + sg, 1u) == ssz - 1u ? 1u : 0u; }
  __syncthreads();
  if (!slast) return;
  __threadfence();
  for (u32 i = threadIdx.x; i < ssz; i += (u32)TPB) {
    #pragma unroll
    for (int q = 0; q < 8; q++) tree[i * 9 + q] = __ldcg(gout + (u64)(sg * SGS + i) * 8 + q);
  }
  __syncthreads();
  const bool stop = nsup == 1u;
  tree_reduce<TAM, TW>(tree, ssz, kw, stop, stop ? out : gtmp + (u64)sg * 8, one, vt);
  if (threadIdx.x == 0) cnt[sg] = 0u;                      // every group of sg has counted: reset for the next launch
  if (stop) return;
  // the last super group's CTA reduces the nsup super chaining values to the hash
  if (threadIdx.x == 0) { __threadfence(); slast = atomicAdd(ctr + 1, 1u) == nsup - 1u ? 1u : 0u; }
  __syncthreads();
  if (!slast) return;
  __threadfence();
  for (u32 i = threadIdx.x; i < nsup; i += (u32)TPB) {
    #pragma unroll
    for (int q = 0; q < 8; q++) tree[i * 9 + q] = __ldcg(gtmp + (u64)i * 8 + q);
  }
  __syncthreads();
  tree_reduce<TAM, TW>(tree, nsup, kw, true, out, one, vt);
  if (threadIdx.x == 0) {
    if (PROF) {
      prof[4] = __ldcg((const unsigned long long*)prof); prof[5] = __ldcg((const unsigned long long*)prof + 1);
      prof[6] = __ldcg((const unsigned long long*)prof + 2); prof[7] = gtimer();
      prof[0] = ~0ull; prof[1] = 0ull; prof[2] = 0ull;
    }
    ctr[1] = 0u;
  }
}
""".replace("@ROUNDS@", _rounds())

BIND_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <vector>
typedef void (*PFn)(const Mat*, const u32*, const u64*, int, u32, u32, u32, u64, u32, u32*, u32*, u32*, u32*, u32*, u32*);
template <bool PROF, int TPB, int TAM, int LAM, bool TW, int TV = 0> PFn pick(bool subset, bool check) {
  return subset ? (check ? leaf64p<true, true, PROF, TPB, TAM, LAM, TW, TV> : leaf64p<true, false, PROF, TPB, TAM, LAM, TW, TV>)
                : (check ? leaf64p<false, true, PROF, TPB, TAM, LAM, TW, TV> : leaf64p<false, false, PROF, TPB, TAM, LAM, TW, TV>);
}
struct Cfg { PFn fn; const Mat* tab; const u32* first; const u64* magic; int M; u32 nslots, N, nchunks;
             u32 *gout, *gtmp, *ctr, *out, *err, *cnt; int grid, smem, tpb; };
static std::vector<Cfg> cfgs;
int64_t make_cfg(int64_t cfg, int64_t subset, int64_t check, int64_t tab, int64_t first, int64_t magic, int64_t M,
                 int64_t nslots, int64_t N, int64_t nchunks, int64_t gout, int64_t gtmp, int64_t outp, int64_t errp,
                 int64_t ctrp, int64_t cntp, int64_t grid) {
  PFn fn = cfg == 0 ? pick<false, 128, 0, 0, false>(subset, check) : cfg == 7 ? pick<false, 128, 0, 0, false, 1>(subset, check)
         : nullptr;
  const int tpb = (cfg == 2 || cfg == 3) ? 32 : 128, gch = 2 * tpb, sgs = tpb == 128 ? 8 : 64;
  const int smem = (tpb / 32) * NSTAGE * 2560;
  TORCH_CHECK(fn != nullptr, "b3_u64: no kernel for this configuration");
  TORCH_CHECK(smem >= gch * 9 * 4 && smem >= sgs * 9 * 4 && sgs <= 2 * tpb, "b3_u64: the trees must fit in the ring");
  TORCH_CHECK(tab && first && magic && gout && gtmp && outp && errp && ctrp && cntp, "b3_u64: null pointer");
  TORCH_CHECK(nslots >= 1 && nslots < (1ll << 31) && nchunks == (nslots + 15) / 16 && nchunks < (1ll << 27), "b3_u64: slots / chunks");
  const int64_t nsup = (grid + sgs - 1) / sgs;
  TORCH_CHECK(grid == (nchunks + gch - 1) / gch && nsup <= 2 * tpb && nsup * 9 * 4 <= smem,
              "b3_u64: grid must be ngroups, nsup <= 2 x threads per CTA and its tree must fit");
  TORCH_CHECK(cudaFuncSetAttribute((const void*)fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess, "b3_u64: smem attribute");
  TORCH_CHECK(cudaFuncSetAttribute((const void*)fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100) == cudaSuccess, "b3_u64: carveout");
  Cfg c{fn, (const Mat*)tab, (const u32*)first, (const u64*)magic, (int)M, (u32)nslots, (u32)N, (u32)nchunks,
        (u32*)gout, (u32*)gtmp, (u32*)ctrp, (u32*)outp, (u32*)errp, (u32*)cntp, (int)grid, smem, tpb};
  cfgs.push_back(c);
  return (int64_t)cfgs.size() - 1;
}
void launch(int64_t h, int64_t seed) {
  const Cfg& c = cfgs[h];
  const u64 key = mix64((u64)seed + GOLD);
  c.fn<<<c.grid, c.tpb, c.smem, at::cuda::getCurrentCUDAStream()>>>(c.tab, c.first, c.magic, c.M, c.nslots, c.N, c.nchunks,
                                                                 key, 1u, c.gout, c.gtmp, c.ctr, c.out, c.err, c.cnt);
}
std::vector<int64_t> cfg_info(int64_t h) {
  const Cfg& c = cfgs[h];
  cudaFuncAttributes a; cudaFuncGetAttributes(&a, (const void*)c.fn);
  int nb = 0; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, (const void*)c.fn, c.tpb, c.smem);
  return {a.numRegs, nb, c.grid, c.tpb, (int64_t)a.localSizeBytes, c.smem};
}
"""

CPP_DECL = r"""
#include <vector>
int64_t make_cfg(int64_t cfg, int64_t subset, int64_t check, int64_t tab, int64_t first, int64_t magic, int64_t M,
                 int64_t nslots, int64_t N, int64_t nchunks, int64_t gout, int64_t gtmp, int64_t outp, int64_t errp,
                 int64_t ctrp, int64_t cntp, int64_t grid);
void launch(int64_t h, int64_t seed);
std::vector<int64_t> cfg_info(int64_t h);
"""

_ext = None
def ext():
    global _ext
    if _ext is None:
        from torch.utils.cpp_extension import load_inline
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
        src = KERNEL_SRC + BIND_SRC
        tag = hashlib.sha1((src + CPP_DECL).encode()).hexdigest()[:10]
        bdir = f"{BUILD}/{tag}"; os.makedirs(bdir, exist_ok=True)
        _ext = load_inline(name=f"b3_u64_ext_{tag}", cpp_sources=CPP_DECL, cuda_sources=src,
                           functions=["make_cfg", "launch", "cfg_info"],
                           extra_cuda_cflags=["-O3", "-std=c++20"], build_directory=bdir, verbose=False)
    return _ext

class Leaf64:
    # standard keyed BLAKE3 of the U = 64 units of slots 0 .. nslots-1 (S = None: every row; else S rows drawn by the
    # seed); one CTA of 128 threads per 256-chunk group, one kernel launch per challenge
    def __init__(self, table, variant, S=None, check=True):
        cfg = CFG[variant]
        assert all(rb % U == 0 and rb >= U for rb in table.rb), "row bytes must be multiples of 64"
        assert all(b % 256 == 0 for b in table.base), "matrix bases must be 256-byte aligned"
        assert table.mats.is_contiguous() and table.first.numel() == table.M + 1
        nslots = table.N if S is None else int(S)
        assert 1 <= nslots < 2 ** 31 and table.N < 2 ** 31
        tpb = cfg["tpb"]; gch, sgs = 2 * tpb, (8 if tpb == 128 else 64)
        nchunks = -(-nslots // 16)
        ngroups = -(-nchunks // gch)
        nsup = -(-ngroups // sgs)
        assert nsup <= 2 * tpb and nsup * 36 <= (tpb // 32) * 2 * 2560, "too many super groups (one shared-memory tree)"
        self.table, self.variant, self.S, self.check, self.nslots, self.nchunks = table, variant, S, check, nslots, nchunks
        self.gout = torch.zeros(ngroups * 8, dtype=torch.int32, device="cuda")              # group chaining values
        self.gtmp = torch.zeros(nsup * 8, dtype=torch.int32, device="cuda")                 # super-group chaining values
        self.cnt = torch.zeros(nsup + 1, dtype=torch.int32, device="cuda")                  # per super group, zero between launches
        self.misc = torch.zeros(96, dtype=torch.int32, device="cuda")      # out [0, 8), err [32], ctr [40, 42), prof u64 [48, 72)
        self.misc[48:50] = -1                                              # prof[0] = ~0 (atomicMin of the start stamps)
        self.out = self.misc[:8]
        mg = [(((1 << 64) - 1) // (rb // U) + 1) & ((1 << 64) - 1) for rb in table.rb]     # Lemire fastmod magic per matrix
        self.magic = torch.tensor(np.array(mg, dtype=np.uint64).view(np.int64), device="cuda")
        self.h = ext().make_cfg(cfg["cfg"], int(S is not None), int(check), table.mats.data_ptr(), table.first.data_ptr(),
                                self.magic.data_ptr(), table.M, nslots, table.N, nchunks, self.gout.data_ptr(),
                                self.gtmp.data_ptr(), self.misc.data_ptr(), self.misc[32:].data_ptr(),
                                self.misc[40:].data_ptr(), self.cnt.data_ptr(), ngroups)
        h = self.h; e = ext()
        self.launch = lambda seed: e.launch(h, seed)
    def response(self, seed):
        ext().launch(self.h, seed)
        return core_b3.words_hex(self.out.cpu().numpy().view(np.uint32))
    def error(self):
        return int(self.misc[32].item()) & core_b3.M32
    def info(self):
        regs, nb, grid, block, local, smem = ext().cfg_info(self.h)
        d = dict(regs=regs, blocks_per_sm=nb, grid=grid, block=block, local_bytes=local, smem=smem, kernel="leaf64p")
        if CFG[self.variant]["prof"]:     # phases of the last launch (us from the first CTA's start), CTA 0's clock
            p = self.misc[48:72].cpu().numpy().view(np.uint64).astype(np.float64)
            if p[4] > 0 and p[7] >= p[4]:
                d.update(prof_leaves_done_us=(p[5] - p[4]) / 1e3, prof_trees_done_us=(p[6] - p[4]) / 1e3,
                         prof_reduce_done_us=(p[7] - p[4]) / 1e3, prof_cta0_mhz=p[10] / max(p[11], 1.0) * 1e3)
            print(f"   PROF {self.variant}: leaves {d.get('prof_leaves_done_us')} trees {d.get('prof_trees_done_us')} "
                  f"reduce {d.get('prof_reduce_done_us')} us, CTA 0 at {d.get('prof_cta0_mhz')} MHz", flush=True)
        return d

def make(table, variant, S=None, check=True):
    assert variant in VARIANTS, variant
    return Leaf64(table, variant, S=S, check=check)

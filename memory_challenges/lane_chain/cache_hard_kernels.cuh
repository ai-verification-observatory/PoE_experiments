// cr_table kernels: Stage 3 of the lane-chained memory challenge, key-table lookups that keep on-chip memory occupied
// (specification in README.md). Built on the lane chain's kernels (copied, not shared: cr_chain was still being
// edited): the lane chain, the Stage 2a digest (cr_chain mode 2, "digest (a)"), the BLAKE3 response kernels.
// Every warp is an independent lane; no barrier across CTAs. B = 16 blocks of 128 B per step (4 loads of 16 B per
// thread), 32 warps per SM.
// Modes:
//   2   Stage 2a baseline: cr_chain's mode 2 (chain + keyed 4 x 64-bit digest after the next loads), 256-thread CTAs
//   20  shared-memory table, digest only: per CTA (one 1024-thread CTA per SM, 32 warps) a table of nent 8-B entries
//       is copied from global memory (filled once by a sequential hash chain) into shared memory at kernel start;
//       per 128-B block, L lookups at index umulhi(32 bits of mix64(block fold + keyed constant), nent); the values
//       go into the lane digest. Lookups after the next loads are issued (off the critical path).
//   21  shared-memory table, address chain: as 20, but the lookups run before the next loads and their sum also goes
//       into the address fold (the next step's addresses depend on every value looked up)
//   22  one global table (L2), digest only; 23  one global table, address chain (256-thread CTAs, 4 per SM)
// EV (modes 20/21): eviction penalty: lookups with idx < ev_n go to EV 1: a 1 GiB HBM table at an index spread over
//   all of it (stand-in, other values), EV 2: an L2-resident copy of the per-CTA tables (same values).
// Block fold: the 64-bit sum of the 8 threads' NH (the address fold's per-thread terms) of that block's 128 B, by a
//   reduce-scatter over the 8 threads of a block group (4 x 64-bit shuffles for the 4 slots); threads sub and sub^1
//   then hold the fold of block (2*bit2(sub) + bit1(sub))*4 + g and do its lookups i = e + 2r, e = sub & 1.
// All indices are in range by construction (multiply-high against the size) and checked on the host before launch.
// The BLAKE3 round and permutation below are Pearl Research Labs' CUDA code as used in core_b3.py
// (miner/pearl-gemm/csrc/blake3/blake3.cuh, commit d7c517d, ISC License, Copyright (c) 2025-2026 Pearl Research Labs).
#pragma once
#include <cuda_runtime.h>
#include <stdint.h>
typedef unsigned long long u64; typedef unsigned int u32;

#define CT_GOLD 0x9E3779B97F4A7C15ULL
#define CT_LANE 0xD6E8FEB86659FD93ULL
#define CT_STEP 0xA0761D6478BD642FULL
#define CT_KA   0xE7037ED1A0B428DBULL
#define CT_NH   0x8EBC6AF09C88C6E3ULL
#define CT_DK   0x589965CC75374CC3ULL
#define CT_DM   0x1D8E4E27C47D124FULL
#define CT_KEYC 0x2545F4914F6CDD1DULL
#define CT_KI   0x94D049BB133111EBULL      // lookup-index key (from the nonce)
#define CT_TS   0x632BE59BD9B4E019ULL      // table seeds (one chain per table)
#define CT_TC   0xBF58476D1CE4E5B9ULL      // table chain step
#define F_CHUNK_START 1u
#define F_CHUNK_END 2u
#define F_PARENT 4u
#define F_ROOT 8u
#define F_KEYED 16u

struct TabArgs {
  const unsigned char* base; u64 nblk; u64 key; u32 S; u32 lanes;
  u64* out; u64* dig64; u32* trace; u32* err;
  u32 zero;                                      // 0 at run time, opaque to the compiler (ordering dependencies)
  const u64* tab;     // modes 20/21: per-CTA tables (CTA c at tab + c * nent); 22/23: the one global table
  u32 nent;           // entries per table (8 B each)
  u32 load_lo;        // modes 20/21: entries [load_lo, nent) are copied into shared memory (even; <= ev_n)
  u32 ev_n;           // EV != 0: lookups with idx < ev_n go to the eviction target
  u32 hshift;         // EV 1: HBM index = (...) >> hshift, table of 2^(32 - hshift) entries
  const u64* etab;    // EV 1: the HBM table; EV 2: the L2 copy of the per-CTA tables (CTA c at etab + c * nent)
  u32* ltrace;        // TRACE: per (sample slot, step, block, lookup i): idx, read index | source flag, value lo, hi
  const int* smap;    // TRACE: lane -> sample slot or -1
  u64* stamps;        // modes 20/21: per CTA: globaltimer at entry, after the table load; clock64 delta; smid
};

__host__ __device__ __forceinline__ u64 ct_mix64(u64 x) {
  x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33; return x;
}
// 16-byte load: ld.global.nc, no L1 allocation, L2 evict_first policy (core_ro's ld 5; cr_chain's cc_ld)
__device__ __forceinline__ uint4 ct_ld(const void* p) {
  uint4 r;
  asm("{\n .reg .b64 pol;\n createpolicy.fractional.L2::evict_first.b64 pol, 1.0;\n"
      " ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], pol;\n}"
      : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ uint4 ct_lds(const u32* p) {     // shared-memory 16-B read, kept at its place of use
  uint4 r; const u32 a = (u32)__cvta_generic_to_shared(p);    // (volatile: ptxas may not keep the keys in registers)
  asm volatile("ld.volatile.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a));
  return r;
}
__device__ __forceinline__ u64 ct_wsum(u64 v) {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ u64 ct_nh(uint4 v, u32 k0, u32 k1, u32 k2, u32 k3) {
  return (u64)(v.x + k0) * (u64)(v.y + k1) + (u64)(v.z + k2) * (u64)(v.w + k3);
}
// table lookups: global table (modes 22/23): ld.global.nc (L1 and L2 allowed, as an honest prover would)
__device__ __forceinline__ u64 ct_ldt(const u64* p) { return __ldg((const unsigned long long*)p); }
// eviction target 1 (HBM table): no L1 allocation, L2 evict_first (random over 1 GiB: misses L2)
__device__ __forceinline__ u64 ct_ld_hbm(const u64* p) {
  u64 r;
  asm volatile("{\n .reg .b64 pol;\n createpolicy.fractional.L2::evict_first.b64 pol, 1.0;\n"
      " ld.global.nc.L1::no_allocate.L2::cache_hint.u64 %0, [%1], pol;\n}" : "=l"(r) : "l"(p));
  return r;
}
// eviction target 2 (the cheater's L2 copy) and its pre-warm: L2 evict_last
__device__ __forceinline__ u64 ct_ld_l2(const u64* p) {
  u64 r;
  asm volatile("{\n .reg .b64 pol;\n createpolicy.fractional.L2::evict_last.b64 pol, 1.0;\n"
      " ld.global.nc.L2::cache_hint.u64 %0, [%1], pol;\n}" : "=l"(r) : "l"(p));
  return r;
}
__device__ __forceinline__ void ct_cp16(void* smem, const void* gmem) {   // cp.async 16 B, global -> shared
  const u32 s = (u32)__cvta_generic_to_shared(smem);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(s), "l"(gmem) : "memory");
}
__device__ __forceinline__ void ct_cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void ct_cp_wait() { asm volatile("cp.async.wait_all;" ::: "memory"); }
__device__ __forceinline__ u64 ct_gtimer() { u64 r; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(r)); return r; }
__device__ __forceinline__ u32 ct_smid() { u32 r; asm volatile("mov.u32 %0, %%smid;" : "=r"(r)); return r; }
__device__ __forceinline__ u64 ct_shx(u64 v, int m) { return __shfl_xor_sync(0xffffffffu, v, m); }
// block folds by a reduce-scatter over the 8 threads of a block group (sub = t & 7): n[j] = this thread's NH of slot j
// (block 4j + g). Returns the sum over the group's 8 threads of slot jj = 2*bit2(sub) + bit1(sub), i.e. the fold of
// block 4*jj + g; threads sub and sub^1 return the same. 4 x 64-bit shuffles instead of 4 x 3.
__device__ __forceinline__ u64 ct_bfold(const u64 (&n)[4], u32 sub) {
  const bool b2 = (sub >> 2) & 1u, b1 = (sub >> 1) & 1u;
  u64 ka = b2 ? n[2] : n[0], kb = b2 ? n[3] : n[1];
  const u64 sa = b2 ? n[0] : n[2], sb = b2 ? n[1] : n[3];
  ka += ct_shx(sa, 4); kb += ct_shx(sb, 4);
  u64 k = b1 ? kb : ka; const u64 s2 = b1 ? ka : kb;
  k += ct_shx(s2, 2);
  k += ct_shx(k, 1);
  return k;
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

// one BLAKE3 compression: cv (8 words) <- first half of the output of (cv, m, counter, block_len, flags) (core_b3's)
__device__ __forceinline__ void ct_compress(const u32 (&m)[16], u32 (&cv)[8], u64 counter, u32 block_len, u32 flags) {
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
__device__ __forceinline__ void ct_key_words(u64 key, u32 (&kw)[8]) {
  #pragma unroll
  for (int j = 0; j < 4; j++) { const u64 x = ct_mix64(key ^ ((u64)(j + 1) * CT_KEYC)); kw[2 * j] = (u32)x; kw[2 * j + 1] = (u32)(x >> 32); }
}
// parent node: o <- compress(kw, l || r, 0, 64, KEYED | PARENT | root)
__device__ __forceinline__ void ct_parent(const u32 (&l)[8], const u32 (&r)[8], const u32 (&kw)[8], u32 (&o)[8], bool root) {
  u32 m[16];
  #pragma unroll
  for (int i = 0; i < 8; i++) { m[i] = l[i]; m[8 + i] = r[i]; o[i] = kw[i]; }
  ct_compress(m, o, 0ULL, 64u, F_KEYED | F_PARENT | (root ? F_ROOT : 0u));
}


// issue the B/4 loads of one step for this thread: block b = j*4 + g of step s, the thread's 16 bytes at sub*16.
// idx < nblk by construction; branch-free check (follow-up, 23:20 CET): an index out of range would be replaced by
// block 0 and counted in `bad` (error flag at the end of the kernel), so the loop has no per-load branches
template <int J, bool TRACE>
__device__ __forceinline__ void ct_issue(uint4 (&v)[J], u64 x, const unsigned char* base, u64 nblk, u32 g, u32 sub,
                                         u32* trace, u64 tbase, u32& bad) {
  #pragma unroll
  for (int j = 0; j < J; j++) {
    const u32 b = (u32)j * 4u + g;
    const u64 idx = __umul64hi(ct_mix64(x + (u64)(b + 1) * CT_GOLD), nblk);
    const bool ok = idx < nblk;
    v[j] = ct_ld(base + (ok ? idx : 0ULL) * 128ULL);
    bad |= ok ? 0u : 1u;
    if (TRACE && sub == 0) trace[tbase + b] = (u32)idx;
  }
}

// main kernel. MODE 2 is cr_chain's mode 2 path (Stage 2a baseline) unchanged; 20-23 add the table lookups (see top).
// NTH threads per CTA (256 for 2, 22, 23; 1024 for 20, 21: one CTA per SM holds the SM's table), MINB CTAs per SM.
template <int MODE, int L, int EV, bool TRACE, int NTH, int MINB>
__global__ void __launch_bounds__(NTH, MINB) ct_table(TabArgs a) {
  constexpr int B = 16, J = 4;
  constexpr bool SM = (MODE == 20 || MODE == 21);     // per-CTA table in shared memory
  constexpr bool GT = (MODE == 22 || MODE == 23);     // one global table
  constexpr bool AC = (MODE == 21 || MODE == 23);     // address chain: lookups feed the next addresses
  constexpr bool LK = (SM || GT) && L > 0;
  constexpr int RMAX = (L + 1) / 2;                   // lookups per thread per step (L = 1: threads with sub even only)
  static_assert(MODE == 2 || SM || GT, "mode");
  static_assert(L == 0 || L == 1 || L == 2 || L == 4 || L == 8, "L");
  static_assert(EV == 0 || (SM && L > 0), "eviction from the shared-memory table only");
  static_assert(MODE != 2 || L == 0, "baseline");
  static_assert(!SM || NTH == 1024, "one CTA of 32 warps per SM");
  __shared__ __align__(16) u32 dk[512];
  __shared__ __align__(16) u32 nhk[LK ? 128 : 4];    // table modes: the NH key words in shared memory (4 registers fewer)
  extern __shared__ __align__(16) u64 tabs[];          // modes 20/21: this CTA's table (nent entries)
  const u32 t = threadIdx.x & 31u, g = t >> 3, sub = t & 7u;
  const u32 lane = blockIdx.x * (u32)(NTH / 32) + (threadIdx.x >> 5);
  const u64 key = a.key;
  u64 st0 = 0, ck0 = 0;
  if constexpr (SM) {
    if (threadIdx.x == 0) { st0 = ct_gtimer(); ck0 = clock64(); }
    // the table copy (cp.async, 16 B each) is issued first; it is waited for after step 0's loads are issued
    const u64* src = a.tab + (u64)blockIdx.x * a.nent;
    for (u32 i = a.load_lo + 2u * threadIdx.x; i < a.nent; i += 2u * (u32)NTH) ct_cp16(tabs + i, src + i);
    ct_cp_commit();
  }
  for (u32 i = threadIdx.x; i < 256u; i += (u32)NTH) {
    const u64 v = ct_mix64(key ^ ((u64)(i + 1) * CT_DK)); dk[2 * i] = (u32)v; dk[2 * i + 1] = (u32)(v >> 32);
  }
  if constexpr (LK) {
    for (u32 i = threadIdx.x; i < 32u; i += (u32)NTH) {
      const u64 a01 = ct_mix64(key ^ ((u64)(2 * i + 1) * CT_NH)), a23 = ct_mix64(key ^ ((u64)(2 * i + 2) * CT_NH));
      nhk[4 * i] = (u32)a01; nhk[4 * i + 1] = (u32)(a01 >> 32); nhk[4 * i + 2] = (u32)a23; nhk[4 * i + 3] = (u32)(a23 >> 32);
    }
  }
  if constexpr (!SM) {
    __syncthreads();
    if (lane >= a.lanes) return;                 // whole warps only
  }
  const u32 S = a.S;
  const u64 nblk = a.nblk;
  const unsigned char* base = a.base + sub * 16u;
  const u64 lanemix = ct_mix64(key ^ CT_KA) + (u64)lane * CT_LANE;
  const u64 n01 = ct_mix64(key ^ ((u64)(2 * t + 1) * CT_NH)), n23 = ct_mix64(key ^ ((u64)(2 * t + 2) * CT_NH));
  const u32 k0b = (u32)n01, k1b = (u32)(n01 >> 32), k2b = (u32)n23, k3b = (u32)(n23 >> 32);
  // every NH key word + (result of this step's digest & zero), so that no instruction reading the next step's data
  // (which stalls the warp until it arrives) can be scheduled before this step's digest (cr_chain)
  u32 k0 = k0b, k1 = k1b, k2 = k2b, k3 = k3b;
  const u32 zero = a.zero;
  auto rekey = [&](u32 w) {
    const u32 d = w & zero;
    if constexpr (LK) {                          // table modes: key words re-read from shared memory (same values)
      const uint4 kb = ct_lds(nhk + t * 4); k0 = kb.x + d; k1 = kb.y + d; k2 = kb.z + d; k3 = kb.w + d;
    } else { k0 = k0b + d; k1 = k1b + d; k2 = k2b + d; k3 = k3b + d; }
  };
  const u64 M = ct_mix64(key ^ CT_DM) | 1ULL;
  u32* trace = a.trace; u32* err = a.err;
  const u64 tlane = (u64)lane * S;
  u64 x = ct_mix64(lanemix);                     // address seed of step 0
  u32 bad = 0;                                   // out-of-range block indices (never, by construction)
  u64 acc[4] = {0ULL, 0ULL, 0ULL, 0ULL};
  uint4 v0[J], v1[J];
  // lookups: index key from the nonce; e = sub & 1 selects which of the block's lookups this thread does
  const u64 kI = ct_mix64(key ^ CT_KI);
  const u32 e = sub & 1u;
  const u64 kie = kI + (u64)e * CT_GOLD, kie2 = kI + (u64)(e + 2u) * CT_GOLD;
  const u32 R = (L & 1) ? ((u32)L + 1u - e) / 2u : (u32)L / 2u;     // this thread's lookups per step
  const u32 jj = 2u * ((sub >> 2) & 1u) + ((sub >> 1) & 1u);
  const u32 blk = jj * 4u + g;                   // the block whose fold this thread holds after ct_bfold
  const u32 nent = a.nent, ev_n = a.ev_n, hshift = a.hshift;
  const int slot = TRACE ? a.smap[lane < a.lanes ? lane : 0] : -1;
  if constexpr (SM) {
    if (lane < a.lanes) ct_issue<J, TRACE>(v0, x, base, nblk, g, sub, trace, tlane * (u64)B, bad);
    ct_cp_wait();
    __syncthreads();                             // table and digest keys in shared memory (CTA barrier only)
    if (threadIdx.x == 0) {
      u64* p = a.stamps + (u64)blockIdx.x * 4u;
      p[0] = st0; p[1] = ct_gtimer(); p[2] = (u64)(clock64() - (long long)ck0); p[3] = ct_smid();
    }
    if (lane >= a.lanes) return;                 // whole warps only
  } else {
    ct_issue<J, TRACE>(v0, x, base, nblk, g, sub, trace, tlane * (u64)B, bad);
  }

  auto digest = [&](const uint4 (&cur)[J]) {    // acc_r <- acc_r * M + K_r . piece, per slot in order (Horner)
    #pragma unroll
    for (int r = 0; r < 4; r++) {                // rows are independent: one key read per row and step
      const uint4 kr = ct_lds(dk + r * 128 + t * 4);
      #pragma unroll
      for (int j = 0; j < J; j++)
        acc[r] = acc[r] * M + (u64)kr.x * cur[j].x + (u64)kr.y * cur[j].y + (u64)kr.z * cur[j].z + (u64)kr.w * cur[j].w;
    }
  };
  // this thread's lookups of block blk (fold Fb) in step s: lookup i = e + 2r for r < R; the value goes into digest
  // row r (acc[r] += value, before this step's Horner update) and into csum (the address fold, mode 21/23)
  auto lookups = [&](u64 Fb, u32 s, u64& csum) {
    u64 hb[2];
    hb[0] = ct_mix64(Fb + kie);
    if constexpr (RMAX > 2) hb[1] = ct_mix64(Fb + kie2);
    #pragma unroll
    for (int r = 0; r < RMAX; r++) {
      if ((u32)r < R) {
        u64 v;
        const u64 h = hb[r >> 1];
        const u32 part = (r & 1) ? (u32)(h >> 32) : (u32)h;
        const u32 idx = __umulhi(part, nent);    // < nent by construction
        u32 ridx = idx;
        if constexpr (EV == 0) {
          if constexpr (SM) v = tabs[idx]; else v = ct_ldt(a.tab + idx);
        } else {
          if (idx < ev_n) {
            if constexpr (EV == 1) {             // HBM stand-in: index from the other half, < 2^(32 - hshift)
              const u32 other = (r & 1) ? (u32)h : (u32)(h >> 32);
              const u32 hi = (other ^ __funnelshift_l(part, part, 16)) >> hshift;
              v = ct_ld_hbm(a.etab + hi); ridx = hi | 0x80000000u;
            } else {                             // the cheater's L2 copy of this CTA's table
              v = ct_ld_l2(a.etab + (u64)blockIdx.x * nent + idx); ridx = idx | 0x40000000u;
            }
          } else v = tabs[idx];
        }
        if (TRACE && slot >= 0) {
          u32* d = a.ltrace + ((((u64)slot * S + s) * 16u + blk) * 8u + (e + 2u * (u32)r)) * 4u;
          d[0] = idx; d[1] = ridx; d[2] = (u32)v; d[3] = (u32)(v >> 32);
        }
        acc[r] += v; csum += v;
      }
    }
  };
  // one step: the data of step s are in cur (loads outstanding); issue step s+1 into nxt
  auto step = [&](uint4 (&cur)[J], uint4 (&nxt)[J], u32 s) {
    const bool more = s + 1u < S;
    const u64 tb = (tlane + s + 1u) * (u64)B;
    if constexpr (!LK) {                         // mode 2 (and 20 with L = 0): cr_chain's mode 2 step
      u64 f = 0;
      #pragma unroll
      for (int j = 0; j < J; j++) f += ct_nh(cur[j], k0, k1, k2, k3);
      x = ct_mix64(ct_wsum(f) + lanemix + (u64)(s + 1u) * CT_STEP);
      if (more) ct_issue<J, TRACE>(nxt, x, base, nblk, g, sub, trace, tb, bad);
      digest(cur);
      rekey((u32)(acc[0] ^ acc[1] ^ acc[2] ^ acc[3]));
    } else {
      u64 n[J], f = 0;
      #pragma unroll
      for (int j = 0; j < J; j++) { n[j] = ct_nh(cur[j], k0, k1, k2, k3); f += n[j]; }
      const u64 Fb = ct_bfold(n, sub);           // (modes 20/22: independent of the address fold's shuffles)
      if constexpr (AC) {                        // lookups on the critical path: next addresses from fold + values
        u64 c = e ? 0ULL : Fb;                   // each block's fold once (threads with sub even) + every value
        lookups(Fb, s, c);
        x = ct_mix64(ct_wsum(c) + lanemix + (u64)(s + 1u) * CT_STEP);
        if (more) ct_issue<J, TRACE>(nxt, x, base, nblk, g, sub, trace, tb, bad);
      } else {                                   // lookups after the next loads are issued
        x = ct_mix64(ct_wsum(f) + lanemix + (u64)(s + 1u) * CT_STEP);
        if (more) ct_issue<J, TRACE>(nxt, x, base, nblk, g, sub, trace, tb, bad);
        u64 c = 0;
        lookups(Fb, s, c);
      }
      digest(cur);
      rekey((u32)(acc[0] ^ acc[1] ^ acc[2] ^ acc[3]));
    }
  };

  u32 s0 = 0;
  #pragma unroll 1
  for (; s0 + 2u <= S; s0 += 2u) { step(v0, v1, s0); step(v1, v0, s0 + 1u); }
  if (s0 < S) step(v0, v1, s0);

  if (bad) atomicOr(err, 1u);
  if (t == 0) a.out[lane] = x;
  #pragma unroll
  for (int r = 0; r < 4; r++) { const u64 d = ct_wsum(acc[r]); if (t == 0) a.dig64[(u64)lane * 4 + r] = d; }
}

// the tables: nchains sequential hash chains of nent entries each (chain c at t + c * nent):
// T[0] = mix64(tkey ^ (c + 1) * TS), T[i] = mix64(T[i-1] ^ i * TC); one thread per chain
__global__ void __launch_bounds__(32) ct_fill(u64* t, u32 nchains, u32 nent, u64 tkey) {
  const u32 c = blockIdx.x * 32u + threadIdx.x;
  if (c >= nchains) return;
  u64* p = t + (u64)c * nent;
  u64 v = ct_mix64(tkey ^ ((u64)(c + 1) * CT_TS));
  p[0] = v;
  for (u32 i = 1; i < nent; i++) { v = ct_mix64(v ^ ((u64)i * CT_TC)); p[i] = v; }
}

// EV 2: the cheater's evicted entries (the first evn of each of ntab tables of nent) into L2 (evict_last), before
// the timed launch (not timed: the cheater keeps them resident)
__global__ void __launch_bounds__(256) ct_prewarm(const u64* __restrict__ e, u32 ntab, u32 nent, u32 evn, u64* sink) {
  u64 s = 0;
  for (u32 c = blockIdx.x; c < ntab; c += gridDim.x)
    for (u32 i = threadIdx.x; i < evn; i += 256u) s ^= ct_ld_l2(e + (u64)c * nent + i);
  if (s == 0x5DEECE66DULL) sink[threadIdx.x & 7u] = s;   // keeps the loads; sink has 8 entries
}


// final response, step 1: one warp per 32 chunks of 1024 B of msg (L bytes, L % 16 == 0, 16-B aligned): the warp
// stages its 32 KiB in shared memory with coalesced 16-B loads (one round trip), then each thread runs its chunk's
// compressions from shared memory (chunk stride 257 words: no bank conflicts); a single chunk is the root
__global__ void __launch_bounds__(32) ct_b3_leaf(const uint4* __restrict__ msg, u64 L, u64 key, u32 nchunks, u32* cvs,
                                                  u32* resp) {
  __shared__ u32 sm[32 * 257];
  const u32 t = threadIdx.x;
  const u64 v0 = (u64)blockIdx.x * 2048ULL;     // first 16-B vector of this warp's 32 chunks
  const u64 nv = L >> 4;
  #pragma unroll 8
  for (u32 k = 0; k < 64u; k++) {
    const u32 i = t + 32u * k;                   // vector i of the span: chunk i >> 6, words (i & 63) * 4 ..
    const u64 v = v0 + i;
    const uint4 x = (v < nv) ? msg[v] : make_uint4(0u, 0u, 0u, 0u);
    u32* d = sm + (i >> 6) * 257u + (i & 63u) * 4u;
    d[0] = x.x; d[1] = x.y; d[2] = x.z; d[3] = x.w;
  }
  __syncwarp();
  const u32 i = blockIdx.x * 32u + t;
  if (i >= nchunks) return;
  u32 kw[8], cv[8];
  ct_key_words(key, kw);
  #pragma unroll
  for (int k = 0; k < 8; k++) cv[k] = kw[k];
  const u64 c0 = (u64)i * 1024ULL;
  const u64 clen = (L - c0 < 1024ULL) ? (L - c0) : 1024ULL;
  const u32 nb = clen == 0 ? 1u : (u32)((clen + 63ULL) / 64ULL);
  const u32* src = sm + t * 257u;
  for (u32 b = 0; b < nb; b++) {
    u32 m[16];
    #pragma unroll
    for (int k = 0; k < 16; k++) m[k] = src[b * 16u + k];
    const u64 rem = clen - (u64)b * 64ULL;
    const u32 bl = rem < 64ULL ? (u32)rem : 64u;
    u32 flags = F_KEYED | (b == 0 ? F_CHUNK_START : 0u);
    if (b == nb - 1u) flags |= F_CHUNK_END | (nchunks == 1u ? F_ROOT : 0u);
    ct_compress(m, cv, (u64)i, bl, flags);
  }
  u32* dst = (nchunks == 1u) ? resp : cvs + (u64)i * 8ULL;
  #pragma unroll
  for (int k = 0; k < 8; k++) dst[k] = cv[k];
}

// final response, step 2: BLAKE3's tree over n chaining values in groups of 1024 per CTA (adjacent pairs merge level by
// level, an odd last value is carried up); top: one group is the whole tree, its last merge is the root
__global__ void __launch_bounds__(512) ct_b3_tree(const u32* __restrict__ in, u32 n, u64 key, int top, u32* out) {
  __shared__ u32 sm[1024 * 8];
  const u32 tid = threadIdx.x;
  const u32 g0 = blockIdx.x * 1024u;
  u32 m = (n - g0 < 1024u) ? (n - g0) : 1024u;
  for (u32 i = tid; i < m * 8u; i += blockDim.x) sm[i] = in[(u64)g0 * 8ULL + i];
  __syncthreads();
  u32 kw[8];
  ct_key_words(key, kw);
  while (m > 1u) {
    const u32 half = m >> 1;
    const bool root = top && m == 2u;
    u32 o[8];
    if (tid < half) {
      u32 l[8], r[8];
      #pragma unroll
      for (int k = 0; k < 8; k++) { l[k] = sm[16 * tid + k]; r[k] = sm[16 * tid + 8 + k]; }
      ct_parent(l, r, kw, o, root);
    }
    __syncthreads();
    if (tid < half) {
      #pragma unroll
      for (int k = 0; k < 8; k++) sm[8 * tid + k] = o[k];
    }
    if ((m & 1u) && tid == 0) {
      #pragma unroll
      for (int k = 0; k < 8; k++) sm[8 * half + k] = sm[8 * (m - 1u) + k];
    }
    __syncthreads();
    m = half + (m & 1u);
  }
  if (tid < 8) out[(u64)blockIdx.x * 8ULL + tid] = sm[tid];
}

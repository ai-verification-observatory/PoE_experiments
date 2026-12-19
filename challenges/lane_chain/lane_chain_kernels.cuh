// lane_chain kernels (cr_chain_kernels.cuh in the measured code): a lane-chained memory challenge. Every warp is an independent
// lane; there is no barrier across warps (a CTA syncs once at the start to fill its digest-key table in shared memory).
// The region is NBLK blocks of 128 B; a step reads B blocks (8 threads per block, one 16-B load each, so B/4 loads per
// thread), and the block index is the multiply-high of a 64-bit hash with NBLK (in range by construction; still checked,
// error flag and no load if not).
// Modes:
//   0 counter   addresses from a counter: x_s = mix64(lanemix + s*C_STEP); every byte folded per thread (NH), reduced
//               over the warp once at the end (lane output); the next loads wait for the fold (false dependency, no
//               instruction), so one step is in flight per lane, as in the chain
//   1 chain     x_s = mix64(F_{s-1} + lanemix + s*C_STEP), F = warp sum of NH over all bytes of step s-1
//   2 digest    chain (1) plus a running keyed linear digest (4 x 64 bits per lane) of every block, computed after the
//               next step's loads are issued (off the critical path)
//   3 digaddr   the digest of (2) computed before the next loads; the address seed is a keyed linear functional of the
//               full running digest (one 64-bit warp all-reduce by linearity), no separate fold
//   4 blake3    chain (1) plus per-thread standard keyed BLAKE3 of every byte the thread reads, after the next loads
//   5 digest_tc chain (1) plus a keyed linear digest on the tensor cores, after the next loads: per load slot one
//               mma.m16n8k32 (u8 data x s8 keys -> s32, mod 2^32) of the warp's 512 B (= 4 blocks) as a 16 x 32 byte
//               matrix in the mma fragment layout times a 32 x 8 key matrix per slot; the 16 x 8 accumulator is
//               multiplied by an odd key Mt before each step (Horner); lane digest = 8 x 32 bits (keyed row fold)
//   13, 14      request 6: the HMMA op of 11, fmix32 per FP32 output word, keyed Horner fold (4 x 64 bits); 13
//               addresses from the data fold, 14 from the mixed fold; response over lane digests + final seeds
//   15 nomix_ii request 7: the HMMA op of 11 (TN = 8), no mixer: ONE keyed Horner row over the raw FP32 output bits,
//               acc <- acc * M + sum_i K[t][i] * w_i mod 2^64 (u32 keys = row 0 of mode 14's, M = mode 14's M_0);
//               lane digest D = warp sum of acc; next addresses from D (rule ii, mode 14's address map); lane record
//               [D, final address seed] (16 B), response = keyed BLAKE3 of the records in lane order
//   12          mode 5 with one odd Horner multiplier per output column (task 4: closes the 2-adic pair cancellation)
//   7, 8        modes 2 and 5 with the response (BLAKE3 over the lane digests) in the kernel's tail (follow-up 3)
//   6 prefetch  counter addresses (as 0) with two steps in flight per lane: step s+1's loads are outstanding while
//               step s is folded, then step s+2 is issued into the buffer just folded (a real dependency on the fold
//               through an opaque zero keeps it at exactly two steps); same outputs as mode 0
// B = 32 (8 loads per thread per step) exists for modes 0, 1 and 6 only.
// The BLAKE3 round and permutation below are Pearl Research Labs' CUDA code as used in core_b3.py
// (miner/pearl-gemm/csrc/blake3/blake3.cuh, commit d7c517d, ISC License, Copyright (c) 2025-2026 Pearl Research Labs).
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
typedef unsigned long long u64; typedef unsigned int u32;

#define CC_GOLD 0x9E3779B97F4A7C15ULL
#define CC_LANE 0xD6E8FEB86659FD93ULL
#define CC_STEP 0xA0761D6478BD642FULL
#define CC_KA   0xE7037ED1A0B428DBULL
#define CC_NH   0x8EBC6AF09C88C6E3ULL
#define CC_DK   0x589965CC75374CC3ULL
#define CC_DM   0x1D8E4E27C47D124FULL
#define CC_P    0xC2B2AE3D27D4EB4FULL
#define CC_KEYC 0x2545F4914F6CDD1DULL
#define CC_TK   0x9FB21C651E98DF25ULL
#define CC_TM   0x7C15F39CC0605CEDULL
#define CC_TR   0xD1B54A32D192ED03ULL
#define CC_FK   0xF1357AEA2E62A9C5ULL
#define CC_TM2  0x2127599BF4325C37ULL
#define CC_MK   0x4CF5AD432745937FULL
#define CC_MM   0x9E6C63D0676A9A99ULL
#define CC_STK 16
#define F_CHUNK_START 1u
#define F_CHUNK_END 2u
#define F_PARENT 4u
#define F_ROOT 8u
#define F_KEYED 16u

struct ChainArgs {
  const unsigned char* base; u64 nblk; u64 key; u32 S; u32 lanes;
  u64* out; u64* dig64; u32* dig32; u32* trace; u32* err;
  u32 zero;                                      // 0 at run time, opaque to the compiler (ordering dependencies)
  // fused response (follow-up 3): BLAKE3 tree levels over the lane digests; level 0 = 1024-B chunks, level l >= 1 =
  // groups of 32 level-(l-1) nodes; fn[l] nodes at level l, their CVs at fcv + fcvoff[l], arrival counters for
  // level-l nodes at fcnt + fcntoff[l] (level 0: lanes per chunk); fn[last] = 1
  u32* fcnt; u32* fcv; u32* fresp; u32 fn[6]; u32 fcvoff[6]; u32 fcntoff[6]; u32 fdb;
  // task 5 trace: per-round tensor-op outputs of the sampled lanes (smap[lane] = sample slot or -1)
  u32* optrace; const int* smap;
  // E6 (nvl_challenge_check): SM-group slices. G <= 1: unchanged. G > 1: lane L reads only blocks
  // [(L % G) * (nblk / G), (L % G + 1) * (nblk / G)); Q = 1: each warp claims the next lane of its SM group's slice
  // (qcnt[0..G-1] claim counters, qcnt[G] arrivals; the last arrival resets them); place[2L] = SM id | on-slice<<31,
  // place[2L+1] += 1 (executions of lane L)
  u32 G; u32 Q; u32* qcnt; u32* place;
};

__device__ __forceinline__ u32 cc_smid() { u32 r; asm volatile("mov.u32 %0, %%smid;" : "=r"(r)); return r; }
__device__ __forceinline__ u32 cc_nsmid() { u32 r; asm volatile("mov.u32 %0, %%nsmid;" : "=r"(r)); return r; }
__host__ __device__ __forceinline__ u64 cc_mix64(u64 x) {
  x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33; return x;
}
// 16-byte load: ld.global.nc, no L1 allocation, L2 evict_first policy (core_ro's ld 5)
__device__ __forceinline__ uint4 cc_ld(const void* p) {
  uint4 r;
  asm("{\n .reg .b64 pol;\n createpolicy.fractional.L2::evict_first.b64 pol, 1.0;\n"
      " ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], pol;\n}"
      : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ uint4 cc_lds(const u32* p) {     // shared-memory 16-B read, kept at its place of use
  uint4 r; const u32 a = (u32)__cvta_generic_to_shared(p);    // (volatile: ptxas may not keep the keys in registers)
  asm volatile("ld.volatile.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a));
  return r;
}
// E10 (nvl_challenge_check): the same warp sum mod 2^64 with three 32-bit warp reductions (exact: the 16-bit halves of
// the low words sum to < 2^21; the high words only matter mod 2^32)
__device__ __forceinline__ u64 cc_wsum_redux(u64 v) {
  const u32 lo = (u32)v, hi = (u32)(v >> 32);
  const u32 s0 = __reduce_add_sync(0xffffffffu, lo & 0xffffu), s1 = __reduce_add_sync(0xffffffffu, lo >> 16);
  const u32 s2 = __reduce_add_sync(0xffffffffu, hi);
  return (u64)s0 + ((u64)s1 << 16) + ((u64)s2 << 32);
}
// E10: e4m3x2 -> f16x2 from the low / high 16 bits of a word (the high half without a shift: F2FP reads R.H1)
__device__ __forceinline__ u32 cc_e4m3x2_lo(u32 x) {
  u32 d; asm("{ .reg .b16 l, h; mov.b32 {l, h}, %1; cvt.rn.f16x2.e4m3x2 %0, l; }" : "=r"(d) : "r"(x)); return d;
}
__device__ __forceinline__ u32 cc_e4m3x2_hi(u32 x) {
  u32 d; asm("{ .reg .b16 l, h; mov.b32 {l, h}, %1; cvt.rn.f16x2.e4m3x2 %0, h; }" : "=r"(d) : "r"(x)); return d;
}
// E10: acc += a * b (32 x 32 -> 64 bits), one IMAD.WIDE.U32
__device__ __forceinline__ void cc_madw(u64& acc, u32 a, u32 b) { asm("mad.wide.u32 %0, %1, %2, %0;" : "+l"(acc) : "r"(a), "r"(b)); }
__device__ __forceinline__ u64 cc_wsum(u64 v) {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
// d += A (16 x 32 u8, fragment a0..a3) * B (32 x 8 s8, fragment b0, b1), s32 accumulators
__device__ __forceinline__ void cc_mma(u32 (&d)[4], uint4 a, u32 b0, u32 b1) {
  asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
// task 5: two E4M3 codes (16 bits) -> f16x2, exact (low byte -> low half)
__device__ __forceinline__ u32 cc_e4m3x2(u32 x) {
  u32 d; asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(d) : "h"((unsigned short)(x & 0xffffu))); return d;
}
// d += A (16 x 16 f16, fragment a0..a3) * B (16 x 8 f16, fragment b0, b1), f32 accumulators (HMMA)
__device__ __forceinline__ void cc_hmma(float (&d)[4], u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// request 6: murmur3's 32-bit finaliser (fmix32), the xor-shift-multiply mixer applied to every FP32 output word
__device__ __forceinline__ u32 cc_fmix32(u32 h) {
  h ^= h >> 16; h *= 0x85ebca6bu; h ^= h >> 13; h *= 0xc2b2ae35u; h ^= h >> 16; return h;
}
__device__ __forceinline__ uint2 cc_lds2(const u32* p) {
  uint2 r; const u32 a = (u32)__cvta_generic_to_shared(p);
  asm volatile("ld.volatile.shared.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "r"(a));
  return r;
}
__device__ __forceinline__ u64 cc_nh(uint4 v, u32 k0, u32 k1, u32 k2, u32 k3) {
  return (u64)(v.x + k0) * (u64)(v.y + k1) + (u64)(v.z + k2) * (u64)(v.w + k3);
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
__device__ __forceinline__ void cc_compress(const u32 (&m)[16], u32 (&cv)[8], u64 counter, u32 block_len, u32 flags) {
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
__device__ __forceinline__ void cc_key_words(u64 key, u32 (&kw)[8]) {
  #pragma unroll
  for (int j = 0; j < 4; j++) { const u64 x = cc_mix64(key ^ ((u64)(j + 1) * CC_KEYC)); kw[2 * j] = (u32)x; kw[2 * j + 1] = (u32)(x >> 32); }
}
// parent node: o <- compress(kw, l || r, 0, 64, KEYED | PARENT | root)
__device__ __forceinline__ void cc_parent(const u32 (&l)[8], const u32 (&r)[8], const u32 (&kw)[8], u32 (&o)[8], bool root) {
  u32 m[16];
  #pragma unroll
  for (int i = 0; i < 8; i++) { m[i] = l[i]; m[8 + i] = r[i]; o[i] = kw[i]; }
  cc_compress(m, o, 0ULL, 64u, F_KEYED | F_PARENT | (root ? F_ROOT : 0u));
}

// issue the B/4 loads of one step for this thread: block b = j*4 + g of step s, the thread's 16 bytes at sub*16.
// idx < nblk by construction; branch-free check (follow-up, 23:20 CET): an index out of range would be replaced by
// block 0 and counted in `bad` (error flag at the end of the kernel), so the loop has no per-load branches
// E8 (nvl_challenge_check), SH = true: the same block indices, but thread t computes only block t's index (t < 4J) and
// the 8 threads that read a block get it by one 32-bit shuffle (nblk < 2^32), instead of each of them hashing it
template <int J, bool TRACE, int SH = 0>
__device__ __forceinline__ void cc_issue(uint4 (&v)[J], u64 x, const unsigned char* base, u64 nblk, u32 g, u32 sub,
                                         u32* trace, u64 tbase, u32& bad) {
  if constexpr (SH == 2) {                       // E10: shared indices; the range check once, on the computed index
    const u32 t = (g << 3) | sub;
    const u64 myl = __umul64hi(cc_mix64(x + (u64)(t + 1u) * CC_GOLD), nblk);   // < nblk by construction
    bad |= (myl < nblk) ? 0u : 1u;
    const u32 my = (u32)myl;
    #pragma unroll
    for (int j = 0; j < J; j++) {
      const u32 b = (u32)j * 4u + g;
      const u32 idx = __shfl_sync(0xffffffffu, my, (int)b);
      v[j] = cc_ld(base + (u64)idx * 128ULL);
      if (TRACE && sub == 0) trace[tbase + b] = idx;
    }
    return;
  }
  if constexpr (SH == 1) {
    const u32 t = (g << 3) | sub;
    const u32 my = (u32)__umul64hi(cc_mix64(x + (u64)(t + 1u) * CC_GOLD), nblk);   // index of block b = t
    #pragma unroll
    for (int j = 0; j < J; j++) {
      const u32 b = (u32)j * 4u + g;
      const u64 idx = (u64)__shfl_sync(0xffffffffu, my, (int)b);
      const bool ok = idx < nblk;
      v[j] = cc_ld(base + (ok ? idx : 0ULL) * 128ULL);
      bad |= ok ? 0u : 1u;
      if (TRACE && sub == 0) trace[tbase + b] = (u32)idx;
    }
    return;
  }
  #pragma unroll
  for (int j = 0; j < J; j++) {
    const u32 b = (u32)j * 4u + g;
    const u64 idx = __umul64hi(cc_mix64(x + (u64)(b + 1) * CC_GOLD), nblk);
    const bool ok = idx < nblk;
    v[j] = cc_ld(base + (ok ? idx : 0ULL) * 128ULL);
    bad |= ok ? 0u : 1u;
    if (TRACE && sub == 0) trace[tbase + b] = (u32)idx;
  }
}

// fused response tail (follow-up 3): called by every lane (whole warp) after its digest of a.fdb bytes (32 or 1024)
// is in global memory. No barrier: the last lane to arrive in a 1024-B chunk (counter per chunk) computes the chunk's
// chaining value; the last node to arrive in a group of 32 computes the group's subtree (pairwise, odd last carried:
// BLAKE3's tree), and so on up to the root, which writes the response. Every warp that is not last simply returns;
// the counters are reset by their last arrival, so the next launch starts from zero.
__device__ __forceinline__ void cc_fused_tail(const ChainArgs& a, u32 lane, u32 t, u64 key) {
  const u32 full = 0xffffffffu;
  const u64 L = (u64)a.lanes * a.fdb;
  const u32 lpc = 1024u / a.fdb;                 // lanes per chunk: 32 or 1
  const u32 c = lane / lpc;
  const u32 nlc = (a.lanes - c * lpc < lpc) ? (a.lanes - c * lpc) : lpc;
  __threadfence(); __syncwarp();
  u32 prev = 0;
  if (t == 0) prev = atomicAdd(a.fcnt + a.fcntoff[0] + c, 1u);
  prev = __shfl_sync(full, prev, 0);
  if (prev != nlc - 1u) return;
  if (t == 0) atomicExch(a.fcnt + a.fcntoff[0] + c, 0u);
  __threadfence();
  u32 kw[8], cv[8], w[8];
  cc_key_words(key, kw);
  {                                              // this thread's 32 B of the chunk (words 8t .. 8t+7)
    const u64 byte0 = (u64)c * 1024ULL + (u64)t * 32ULL;
    uint4 x0 = make_uint4(0u, 0u, 0u, 0u), x1 = x0;
    if (byte0 < L) { const uint4* q = (const uint4*)(a.dig32) + (byte0 >> 4); x0 = __ldcg(q); x1 = __ldcg(q + 1); }
    w[0] = x0.x; w[1] = x0.y; w[2] = x0.z; w[3] = x0.w; w[4] = x1.x; w[5] = x1.y; w[6] = x1.z; w[7] = x1.w;
  }
  #pragma unroll
  for (int k = 0; k < 8; k++) cv[k] = kw[k];
  const u64 clen = (L - (u64)c * 1024ULL < 1024ULL) ? (L - (u64)c * 1024ULL) : 1024ULL;
  const u32 nb = (u32)((clen + 63ULL) / 64ULL);
  for (u32 b = 0; b < nb; b++) {                 // the chunk's compressions (every thread computes the same)
    u32 m[16];
    #pragma unroll
    for (int k = 0; k < 8; k++) { m[k] = __shfl_sync(full, w[k], 2 * b); m[8 + k] = __shfl_sync(full, w[k], 2 * b + 1); }
    const u64 rem = clen - (u64)b * 64ULL;
    u32 flags = F_KEYED | (b == 0 ? F_CHUNK_START : 0u);
    if (b == nb - 1u) flags |= F_CHUNK_END | (a.fn[0] == 1u ? F_ROOT : 0u);
    cc_compress(m, cv, (u64)c, rem < 64ULL ? (u32)rem : 64u, flags);
  }
  if (a.fn[0] == 1u) { if (t < 8) a.fresp[t] = cv[t]; return; }
  u32 node = c;
  for (int lvl = 0; lvl < 5; lvl++) {
    if (t < 8) a.fcv[a.fcvoff[lvl] + node * 8u + t] = cv[t];
    __threadfence(); __syncwarp();
    const u32 grp = node >> 5, nl = a.fn[lvl];
    const u32 kids = (nl - grp * 32u < 32u) ? (nl - grp * 32u) : 32u;
    u32 p = 0;
    if (t == 0) p = atomicAdd(a.fcnt + a.fcntoff[lvl + 1] + grp, 1u);
    p = __shfl_sync(full, p, 0);
    if (p != kids - 1u) return;
    if (t == 0) atomicExch(a.fcnt + a.fcntoff[lvl + 1] + grp, 0u);
    __threadfence();
    u32 h[8];
    {
      uint4 x0 = make_uint4(0u, 0u, 0u, 0u), x1 = x0;
      if (t < kids) { const uint4* q = (const uint4*)(a.fcv + a.fcvoff[lvl] + (grp * 32u + t) * 8u); x0 = __ldcg(q); x1 = __ldcg(q + 1); }
      h[0] = x0.x; h[1] = x0.y; h[2] = x0.z; h[3] = x0.w; h[4] = x1.x; h[5] = x1.y; h[6] = x1.z; h[7] = x1.w;
    }
    const bool top = (a.fn[lvl + 1] == 1u);
    u32 m = kids;
    while (m > 1u) {                             // one tree level per pass: thread t merges children 2t, 2t+1
      const u32 half = m >> 1;
      u32 l[8], r[8], o[8], cy[8];
      #pragma unroll
      for (int k = 0; k < 8; k++) {
        l[k] = __shfl_sync(full, h[k], (2 * t) & 31u); r[k] = __shfl_sync(full, h[k], (2 * t + 1) & 31u);
        cy[k] = __shfl_sync(full, h[k], m - 1u);
      }
      cc_parent(l, r, kw, o, top && m == 2u);
      #pragma unroll
      for (int k = 0; k < 8; k++) h[k] = (t < half) ? o[k] : (((m & 1u) && t == half) ? cy[k] : h[k]);
      m = half + (m & 1u);
    }
    #pragma unroll
    for (int k = 0; k < 8; k++) cv[k] = __shfl_sync(full, h[k], 0);
    node = grp;
    if (top) { if (t < 8) a.fresp[t] = cv[t]; return; }
  }
}

template <int B, int MODE_, bool TRACE, int MINB, int TN = 8>
__global__ void __launch_bounds__(256, MINB) cc_chain(ChainArgs a) {
  // modes 7 and 8 = modes 2 and 5 with the response computed in this kernel's tail (follow-up 3); modes 9 and 10
  // (task 5): every round, the step's data as E4M3 -> FP16 through a keyed HMMA op (TN output columns, f32), whose
  // output bits are hashed (per-thread standard BLAKE3 streams); 9: addresses from the NH fold, op and hash after the
  // next loads; 10: addresses from the round's hash output (op and hash on the critical path; TN >= 32); 11: mode 9's
  // op with its output only rotate-xor folded (no hash), to separate the op's cost from the hash's
  // E8: modes 17, 18, 19 = modes 1, 15, 16 with each block index computed once per warp and shared (SHADDR)
  // E10: modes 20, 21 = modes 1, 15 with shared indices (range check once per computed index), warp sums by REDUX,
  // conversions of high halves without shifts, the fold's products by explicit mad.wide (LEAN)
  constexpr int SHADDR = (MODE_ == 17 || MODE_ == 18 || MODE_ == 19) ? 1 : (MODE_ == 20 || MODE_ == 21) ? 2 : 0;
  constexpr bool LEAN = (SHADDR == 2);
  constexpr int MODE = (MODE_ == 7) ? 2 : (MODE_ == 8 || MODE_ == 12) ? 5 : (MODE_ == 17 || MODE_ == 20) ? 1
                     : (MODE_ == 18 || MODE_ == 21) ? 15 : (MODE_ == 19) ? 16 : MODE_;
  // mode 12 (task 4): mode 5 with an independent odd Horner multiplier per output column n (Mt_n) instead of one
  constexpr bool PERCOL = (MODE_ == 12);
  constexpr bool TOP = (MODE == 9 || MODE == 10);
  constexpr bool OPONLY = (MODE == 11);          // task 5 diagnostic: the op of mode 9 without the hash
  // request 6: the op of mode 11, each FP32 output word through fmix32, then a keyed Horner fold into 4 x 64 bits
  // (as digest (a), one multiplier per row); 13: addresses from the data fold, 14: from the mixed fold
  constexpr bool MIX = (MODE == 13 || MODE == 14);
  // request 7: the op of mode 11, then one keyed Horner row over the raw FP32 output bits (no mixer), rule (ii)
  // E7 (nvl_challenge_check): mode 16 = mode 15's op and one-row fold, but rule (i): the next addresses come from the
  // NH fold of the data (as the read-only chain), the loads are issued first, the op and fold run while they are out
  constexpr bool FOLD1 = (MODE == 15 || MODE == 16);
  constexpr bool TOPK = TOP || OPONLY || MIX || FOLD1;
  constexpr bool FUSE = (MODE_ == 7 || MODE_ == 8 || TOP);
  constexpr int NT = TN / 8;                     // HMMA n-tiles per round
  constexpr int WPS = TN / 2;                    // f32 output words per thread per round
  constexpr int SPB5 = (WPS >= 16) ? 1 : 16 / WPS;
  static_assert(!TOPK || ((B == 8 || B == 16) && (TN == 8 || TN == 16 || TN == 32 || TN == 64)), "task 5 shapes");
  static_assert(MODE != 10 || TN >= 32, "rule (ii) needs a compression every round");
  static_assert((MODE != 15 && MODE != 16) || TN == 8, "request 7 is built for TN = 8");
  constexpr int J = B / 4;                       // 16-B loads per thread per step
  constexpr int SPB = (J >= 4) ? 1 : 4 / J;      // steps per 64-B BLAKE3 block (mode 4; B <= 16 there)
  constexpr int UF = (MODE == 4 && SPB > 2) ? SPB : (TOP && SPB5 > 2) ? SPB5 : 2;
  constexpr bool DIG = (MODE == 2 || MODE == 3);
  // counter and chain fold a step before issuing the next one and use one data buffer: with two, ptxas kept both
  // live and spilled loaded data right after the load at B = 32 (follow-up 2, 23:25 CET); 2, 4, 5 overlap work with
  // the next loads and 6 keeps two steps in flight, so they need two; 3 spilled more with one, so it keeps two
  constexpr bool ONEBUF = (MODE == 0 || MODE == 1);
  static_assert(B == 4 || B == 8 || B == 16 || (B == 32 && (MODE == 0 || MODE == 1 || MODE == 6)), "B");
  __shared__ __align__(16) u32 dk[DIG ? 512 : 4];
  __shared__ __align__(16) u32 ktab[TOPK ? J * 2 * NT * 64 : 2];  // task 5 FP16 keys: (j, h, q, t) -> b0, b1
  __shared__ __align__(16) u32 mk[MIX ? 4 * 32 * WPS + 8 : 4];     // request 6 fold keys (r, t, i), then M_r (4 x u64)
  const u32 t = threadIdx.x & 31u, g = t >> 3, sub = t & 7u;
  u32 lane = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const u64 key = a.key;
  if constexpr (DIG) {
    for (u32 i = threadIdx.x; i < 256u; i += blockDim.x) {
      const u64 v = cc_mix64(key ^ ((u64)(i + 1) * CC_DK)); dk[2 * i] = (u32)v; dk[2 * i + 1] = (u32)(v >> 32);
    }
    __syncthreads();
  }
  if constexpr (TOPK) {                          // keys i/1024, i in [-1024, 1023]: exact in FP16, |key| <= 1
    for (u32 i = threadIdx.x; i < (u32)(J * 2 * NT * 32); i += blockDim.x) {
      const u64 v = cc_mix64(key ^ ((u64)(i + 1) * CC_FK));
      u32 hh[4];
      #pragma unroll
      for (int c = 0; c < 4; c++) {
        const int iv = (int)((v >> (16 * c)) & 2047ULL) - 1024;
        hh[c] = (u32)__half_as_ushort(__float2half_rn((float)iv * (1.0f / 1024.0f)));
      }
      ktab[2 * i] = hh[0] | (hh[1] << 16); ktab[2 * i + 1] = hh[2] | (hh[3] << 16);
    }
    if constexpr (MIX) {
      for (u32 i = threadIdx.x; i < (u32)(2 * 32 * WPS); i += blockDim.x) {
        const u64 v = cc_mix64(key ^ ((u64)(i + 1) * CC_MK)); mk[2 * i] = (u32)v; mk[2 * i + 1] = (u32)(v >> 32);
      }
      if (threadIdx.x < 4u) {                    // one odd Horner multiplier per row (task 4's lesson)
        const u64 v = cc_mix64(key ^ ((u64)(threadIdx.x + 1) * CC_MM)) | 1ULL;
        mk[4 * 32 * WPS + 2 * threadIdx.x] = (u32)v; mk[4 * 32 * WPS + 2 * threadIdx.x + 1] = (u32)(v >> 32);
      }
    }
    __syncthreads();
  }
  const u32 G = a.G > 1u ? a.G : 1u;
  u32 sl_sm = 0, sl_grp = 0;
  if (G > 1u) {                                  // E6: SM group of this warp; with Q, claim a lane of its slice
    sl_sm = cc_smid(); sl_grp = (u32)(((u64)sl_sm * G) / cc_nsmid()); if (sl_grp >= G) sl_grp = G - 1u;
    if (a.Q) {
      u32 L = 0xffffffffu;
      if (t == 0) {
        for (u32 i = 0; i < G; ++i) {
          const u32 s = (sl_grp + i) % G;
          const u32 cnt = (a.lanes + G - 1u - s) / G;          // lanes s, s+G, ... below a.lanes
          if (*(volatile u32*)&a.qcnt[s] >= cnt) continue;
          const u32 k = atomicAdd(&a.qcnt[s], 1u);
          if (k < cnt) { L = s + G * k; break; }
        }
        const u32 nw = gridDim.x * (blockDim.x >> 5);
        if (atomicAdd(&a.qcnt[G], 1u) == nw - 1u) {           // last warp to claim: reset for the next launch
          for (u32 i = 0; i <= G; ++i) a.qcnt[i] = 0u;
        }
      }
      lane = __shfl_sync(0xffffffffu, L, 0);
    }
  }
  if (lane >= a.lanes) return;                   // whole warps only
  const u32 S = a.S;
  u64 nblk = a.nblk;
  const unsigned char* base = a.base + sub * 16u;
  if (G > 1u) {
    nblk = a.nblk / G; base += (u64)(lane % G) * nblk * 128ULL;
    if (a.place != nullptr && t == 0) {
      a.place[2 * lane] = sl_sm | ((sl_grp == lane % G) ? 0x80000000u : 0u); atomicAdd(&a.place[2 * lane + 1], 1u);
    }
  }
  const u64 lanemix = cc_mix64(key ^ CC_KA) + (u64)lane * CC_LANE;
  const u64 n01 = cc_mix64(key ^ ((u64)(2 * t + 1) * CC_NH)), n23 = cc_mix64(key ^ ((u64)(2 * t + 2) * CC_NH));
  const u32 k0b = (u32)n01, k1b = (u32)(n01 >> 32), k2b = (u32)n23, k3b = (u32)(n23 >> 32);
  // modes 2 and 4: every NH key word + (result of this step's digest or hash & zero), so that no instruction reading the
  // next step's data (which stalls the warp until it arrives) can be scheduled before this step's digest or hash
  u32 k0 = k0b, k1 = k1b, k2 = k2b, k3 = k3b;
  const u32 zero = a.zero;
  auto rekey = [&](u32 w) { const u32 d = w & zero; k0 = k0b + d; k1 = k1b + d; k2 = k2b + d; k3 = k3b + d; };
  const u64 M = cc_mix64(key ^ CC_DM) | 1ULL;
  const u64 P1 = cc_mix64(key ^ (1ULL * CC_P)) | 1ULL, P2 = cc_mix64(key ^ (2ULL * CC_P)) | 1ULL,
            P3 = cc_mix64(key ^ (3ULL * CC_P)) | 1ULL;
  u32* trace = a.trace; u32* err = a.err;
  const u64 tlane = (u64)lane * S;
  u64 x = cc_mix64(lanemix);                     // address seed of step 0 (all modes)
  u32 bad = 0;                                   // out-of-range block indices (never, by construction)
  u64 fsum = 0;
  u64 acc[4] = {0ULL, 0ULL, 0ULL, 0ULL};
  // mode 4: per-thread BLAKE3 state over this thread's 16-B pieces in read order (S*B/16 64-B blocks)
  u32 kw[8], cv[8], buf[16];
  u32 stk[(MODE == 4 || TOP) ? CC_STK : 1][8];
  u32 sp = 0, mblk = 0;
  const u32 NB = (MODE == 4) ? S * (u32)B / 16u : TOP ? S * (u32)TN / 32u : 1u, NC = (NB + 15u) / 16u;
  u32 hout[8];                                   // task 5 rule (ii): output of the round's last compression
  const int slot = (TRACE && TOPK) ? a.smap[lane] : -1;
  u32 opfold = 0;                                // mode 11: rotate-xor fold of the op output words
  u64 macc[4] = {0ULL, 0ULL, 0ULL, 0ULL};        // request 6 fold, per thread
  u64 facc = 0ULL, MF = 1ULL;                    // request 7: one-row fold and its odd multiplier (= mode 14's M_0)
  u32 fk[WPS];                                   // request 7: this thread's u32 keys K[t][i] (= mode 14's row 0)
  if constexpr (FOLD1) {
    MF = cc_mix64(key ^ CC_MM) | 1ULL;
    #pragma unroll
    for (int i = 0; i < WPS / 2; i++) {
      const u64 v = cc_mix64(key ^ ((u64)((int)t * (WPS / 2) + i + 1) * CC_MK)); fk[2 * i] = (u32)v; fk[2 * i + 1] = (u32)(v >> 32);
    }
  }
  u32 tcd[4] = {0u, 0u, 0u, 0u}, tkb0[J], tkb1[J];
  const u32 Mt = (u32)cc_mix64(key ^ CC_TM) | 1u;
  const u32 Mtc0 = PERCOL ? ((u32)cc_mix64(key ^ ((u64)(2 * (t & 3u) + 1) * CC_TM2)) | 1u) : Mt;   // column 2 tig
  const u32 Mtc1 = PERCOL ? ((u32)cc_mix64(key ^ ((u64)(2 * (t & 3u) + 2) * CC_TM2)) | 1u) : Mt;   // column 2 tig + 1
  if constexpr (MODE == 5) {
    #pragma unroll
    for (int j = 0; j < J; j++) {
      const u64 v = cc_mix64(key ^ ((u64)(1 + j * 32 + (int)t) * CC_TK)); tkb0[j] = (u32)v; tkb1[j] = (u32)(v >> 32);
    }
  }
  if constexpr (MODE == 4 || TOP) {
    cc_key_words(key, kw);
    #pragma unroll
    for (int i = 0; i < 8; i++) cv[i] = kw[i];
    #pragma unroll
    for (int i = 0; i < 16; i++) buf[i] = 0u;
  }
  uint4 v0[J], v1[J];

  auto digest = [&](const uint4 (&cur)[J]) {    // acc_r <- acc_r * M + K_r . piece, per slot in order (Horner)
    #pragma unroll
    for (int r = 0; r < 4; r++) {                // rows are independent: one key read per row and step
      const uint4 kr = cc_lds(dk + r * 128 + t * 4);
      #pragma unroll
      for (int j = 0; j < J; j++)
        acc[r] = acc[r] * M + (u64)kr.x * cur[j].x + (u64)kr.y * cur[j].y + (u64)kr.z * cur[j].z + (u64)kr.w * cur[j].w;
    }
  };
  auto blockdone = [&]() {                       // buf holds block mblk of this thread's stream: compress it
    const u32 bic = mblk & 15u; const u32 chunk = mblk >> 4; const bool last = (mblk == NB - 1u);
    u32 flags = F_KEYED | (bic == 0u ? F_CHUNK_START : 0u);
    if (bic == 15u || last) flags |= F_CHUNK_END;
    if (last && NC == 1u) flags |= F_ROOT;
    cc_compress(buf, cv, (u64)chunk, 64u, flags);
    #pragma unroll
    for (int i = 0; i < 8; i++) hout[i] = cv[i];
    rekey(cv[0] ^ cv[1] ^ cv[2] ^ cv[3] ^ cv[4] ^ cv[5] ^ cv[6] ^ cv[7]);
    if (bic == 15u && !last) {                   // chunk done and more follows: push with BLAKE3's merge rule
      u32 total = chunk + 1u;
      while ((total & 1u) == 0u) {
        if (sp == 0u) { atomicOr(err, 4u); break; }
        sp--;
        u32 l[8];
        #pragma unroll
        for (int i = 0; i < 8; i++) l[i] = stk[sp][i];
        cc_parent(l, cv, kw, cv, false);
        total >>= 1;
      }
      if (sp < (u32)CC_STK) {
        #pragma unroll
        for (int i = 0; i < 8; i++) stk[sp][i] = cv[i];
        sp++;
      } else atomicOr(err, 4u);
      #pragma unroll
      for (int i = 0; i < 8; i++) cv[i] = kw[i];
    }
    mblk++;
  };
  auto absorb = [&](const uint4 (&cur)[J], int u) {   // mode 4: pieces into the 64-B buffer, compress when full
    const int pos = (u % SPB) * J * 4;
    #pragma unroll
    for (int j = 0; j < J; j++) {
      buf[pos + 4 * j] = cur[j].x; buf[pos + 4 * j + 1] = cur[j].y; buf[pos + 4 * j + 2] = cur[j].z; buf[pos + 4 * j + 3] = cur[j].w;
    }
    if ((u % SPB) == SPB - 1) blockdone();
  };
  // task 5: the round's op Y_q = sum_{j,h} A_{j,h} K_{j,h,q} (A: the thread's 8 data bytes of slot j, half h, as E4M3 ->
  // FP16 in the m16n8k16 A fragment; K: keyed FP16 16 x 8), f32 out; its bits go into the thread's BLAKE3 stream
  auto topstep = [&](const uint4 (&cur)[J], u32 s, int u) {
    #pragma unroll
    for (int q = 0; q < NT; q++) {
      float c4[4] = {0.f, 0.f, 0.f, 0.f};
      #pragma unroll
      for (int j = 0; j < J; j++) {
        #pragma unroll
        for (int h = 0; h < 2; h++) {
          const u32 lo = h ? cur[j].z : cur[j].x, hi = h ? cur[j].w : cur[j].y;
          const uint2 kb = cc_lds2(ktab + 2 * (((j * 2 + h) * NT + q) * 32 + (int)t));
          if constexpr (LEAN) cc_hmma(c4, cc_e4m3x2_lo(lo), cc_e4m3x2_hi(lo), cc_e4m3x2_lo(hi), cc_e4m3x2_hi(hi), kb.x, kb.y);
          else cc_hmma(c4, cc_e4m3x2(lo), cc_e4m3x2(lo >> 16), cc_e4m3x2(hi), cc_e4m3x2(hi >> 16), kb.x, kb.y);
        }
      }
      const u32 w0 = __float_as_uint(c4[0]), w1 = __float_as_uint(c4[1]), w2 = __float_as_uint(c4[2]), w3 = __float_as_uint(c4[3]);
      if (TRACE && slot >= 0) {
        u32* d = a.optrace + (((u64)slot * S + s) * NT + q) * 128ULL + t * 4u;
        d[0] = w0; d[1] = w1; d[2] = w2; d[3] = w3;
      }
      if constexpr (OPONLY) {
        opfold = __funnelshift_l(opfold, opfold, 1) ^ w0; opfold = __funnelshift_l(opfold, opfold, 1) ^ w1;
        opfold = __funnelshift_l(opfold, opfold, 1) ^ w2; opfold = __funnelshift_l(opfold, opfold, 1) ^ w3;
        if (q == NT - 1) rekey(opfold);
      } else if constexpr (MIX) {                // acc_r <- acc_r * M_r + sum_i K[r][t][i] * fmix32(word i), i = 4q + c
        const u32 m0 = cc_fmix32(w0), m1 = cc_fmix32(w1), m2 = cc_fmix32(w2), m3 = cc_fmix32(w3);
        if (q == 0) {
          #pragma unroll
          for (int r = 0; r < 4; r++) {
            const uint2 mr = cc_lds2(mk + 4 * 32 * WPS + 2 * r);
            macc[r] *= ((u64)mr.y << 32) | mr.x;
          }
        }
        #pragma unroll
        for (int r = 0; r < 4; r++) {
          const uint4 kr = cc_lds(mk + (r * 32 + (int)t) * WPS + 4 * q);
          macc[r] += (u64)kr.x * m0 + (u64)kr.y * m1 + (u64)kr.z * m2 + (u64)kr.w * m3;
        }
        if constexpr (MODE == 13) { if (q == NT - 1) rekey((u32)(macc[0] ^ macc[1] ^ macc[2] ^ macc[3])); }
      } else if constexpr (FOLD1) {              // acc <- acc * M + sum_i K[t][i] * w_i, raw f32 bits, i = 4q + c
        if (q == 0) facc *= MF;
        if constexpr (LEAN) { cc_madw(facc, fk[4 * q], w0); cc_madw(facc, fk[4 * q + 1], w1); cc_madw(facc, fk[4 * q + 2], w2); cc_madw(facc, fk[4 * q + 3], w3); }
        else facc += (u64)fk[4 * q] * w0 + (u64)fk[4 * q + 1] * w1 + (u64)fk[4 * q + 2] * w2 + (u64)fk[4 * q + 3] * w3;
        if constexpr (MODE == 16) { if (q == NT - 1) rekey((u32)facc ^ (u32)(facc >> 32)); }  // next fold after this op
      } else {
        const int pos = ((u % SPB5) * WPS + 4 * q) & 15;
        buf[pos] = w0; buf[pos + 1] = w1; buf[pos + 2] = w2; buf[pos + 3] = w3;
        if (pos == 12) blockdone();
        else if (q == NT - 1) rekey(w0 ^ w1 ^ w2 ^ w3);
      }
    }
  };
  // one step: the data of step s are in cur (loads outstanding); issue step s+1 into nxt
  auto step = [&](uint4 (&cur)[J], uint4 (&nxt)[J], u32 s, int u) {
    const bool more = s + 1u < S;
    const u64 tb = (tlane + s + 1u) * (u64)B;
    if constexpr (MODE == 0) {
      u64 f = 0;
      #pragma unroll
      for (int j = 0; j < J; j++) f += cc_nh(cur[j], k0, k1, k2, k3);
      fsum += f;
      u64 xn = cc_mix64(lanemix + (u64)(s + 1u) * CC_STEP);
      asm volatile("" : "+l"(xn) : "l"(f));     // the next loads wait for this step's fold (no instruction)
      if (more) cc_issue<J, TRACE, SHADDR>(nxt, xn, base, nblk, g, sub, trace, tb, bad);
    } else if constexpr (MODE == 6) {           // cur holds step s; step s+1 is already in flight in nxt
      u64 f = 0;
      #pragma unroll
      for (int j = 0; j < J; j++) f += cc_nh(cur[j], k0, k1, k2, k3);
      fsum += f;
      const u64 xn = cc_mix64(lanemix + (u64)(s + 2u) * CC_STEP) + (f & (u64)zero);   // waits for the fold
      if (s + 2u < S) {
        const u32 b0 = bad;
        cc_issue<J, TRACE, SHADDR>(cur, xn, base, nblk, g, sub, trace, (tlane + s + 2u) * (u64)B, bad);
        rekey(bad ^ b0 ^ (u32)xn);   // the next fold (step s+1) may not move above this issue (ptxas did that)
      }
    } else if constexpr (MODE == 14) {          // request 6 rule (ii): op, mixer and fold, then addresses from it
      topstep(cur, s, u);
      const u64 e = cc_wsum(macc[0] + P1 * macc[1] + P2 * macc[2] + P3 * macc[3]);
      x = cc_mix64(e + lanemix + (u64)(s + 1u) * CC_STEP);
      if (more) cc_issue<J, TRACE, SHADDR>(nxt, x, base, nblk, g, sub, trace, tb, bad);
    } else if constexpr (MODE == 15) {          // request 7 rule (ii): op and one-row fold, then addresses from it
      topstep(cur, s, u);
      x = cc_mix64((LEAN ? cc_wsum_redux(facc) : cc_wsum(facc)) + lanemix + (u64)(s + 1u) * CC_STEP);
      if (more) cc_issue<J, TRACE, SHADDR>(nxt, x, base, nblk, g, sub, trace, tb, bad);
    } else if constexpr (MODE == 10) {          // rule (ii): op and hash, then addresses from the hash output
      topstep(cur, s, u);
      x = cc_mix64(cc_wsum((u64)hout[0] | ((u64)hout[1] << 32)) + lanemix + (u64)(s + 1u) * CC_STEP);
      if (more) cc_issue<J, TRACE, SHADDR>(nxt, x, base, nblk, g, sub, trace, tb, bad);
    } else if constexpr (MODE == 3) {
      digest(cur);
      const u64 e = cc_wsum(acc[0] + P1 * acc[1] + P2 * acc[2] + P3 * acc[3]);
      x = cc_mix64(e + lanemix + (u64)(s + 1u) * CC_STEP);
      if (more) cc_issue<J, TRACE, SHADDR>(nxt, x, base, nblk, g, sub, trace, tb, bad);
    } else {
      u64 f = 0;
      #pragma unroll
      for (int j = 0; j < J; j++) f += cc_nh(cur[j], k0, k1, k2, k3);
      x = cc_mix64((LEAN ? cc_wsum_redux(f) : cc_wsum(f)) + lanemix + (u64)(s + 1u) * CC_STEP);
      if (more) cc_issue<J, TRACE, SHADDR>(nxt, x, base, nblk, g, sub, trace, tb, bad);
      if constexpr (MODE == 2) {
        digest(cur);
        rekey((u32)(acc[0] ^ acc[1] ^ acc[2] ^ acc[3]));
      }
      if constexpr (MODE == 4) {
        absorb(cur, u);
      }
      if constexpr (MODE == 9 || MODE == 11 || MODE == 13 || MODE == 16) topstep(cur, s, u);
      if constexpr (MODE == 5) {                 // tensor-core digest: C <- Mt * C + sum_j A_j * K_j
        tcd[0] *= Mtc0; tcd[1] *= Mtc1; tcd[2] *= Mtc0; tcd[3] *= Mtc1;   // c0, c2: column 2tig; c1, c3: 2tig+1
        #pragma unroll
        for (int j = 0; j < J; j++) cc_mma(tcd, cur[j], tkb0[j], tkb1[j]);
        rekey(tcd[0] ^ tcd[1] ^ tcd[2] ^ tcd[3]);
      }
    }
  };

  cc_issue<J, TRACE, SHADDR>(v0, x, base, nblk, g, sub, trace, tlane * (u64)B, bad);
  if constexpr (MODE == 6) {                     // second step in flight from the start
    if (S > 1u) cc_issue<J, TRACE, SHADDR>(v1, cc_mix64(lanemix + CC_STEP), base, nblk, g, sub, trace, (tlane + 1u) * (u64)B, bad);
  }
  u32 s0 = 0;
  #pragma unroll 1
  for (; s0 + (u32)UF <= S; s0 += (u32)UF) {
    #pragma unroll
    for (int u = 0; u < UF; u += 2) {
      if constexpr (ONEBUF) { step(v0, v0, s0 + (u32)u, u); step(v0, v0, s0 + (u32)u + 1u, u + 1); }
      else { step(v0, v1, s0 + (u32)u, u); step(v1, v0, s0 + (u32)u + 1u, u + 1); }
    }
  }
  if (s0 < S) step(v0, v1, s0, 0);               // modes 0-3 and mode 4 with B = 16 (host checks S for mode 4)

  if (bad) atomicOr(err, 1u);
  if (MODE == 0 || MODE == 6) x = cc_wsum(fsum);
  if (t == 0) a.out[lane] = x;
  if constexpr (DIG) {
    #pragma unroll
    for (int r = 0; r < 4; r++) { const u64 d = cc_wsum(acc[r]); if (t == 0) a.dig64[(u64)lane * 4 + r] = d; }
  }
  if constexpr (MODE == 5) {                     // out[n] = sum_m R[m] C[m][n] mod 2^32: rows gid, gid + 8 here
    const u32 gid = t >> 2;
    const u32 r0 = (u32)cc_mix64(key ^ ((u64)(gid + 1) * CC_TR)) | 1u, r8 = (u32)cc_mix64(key ^ ((u64)(gid + 9) * CC_TR)) | 1u;
    u32 p0 = r0 * tcd[0] + r8 * tcd[2], p1 = r0 * tcd[1] + r8 * tcd[3];
    #pragma unroll
    for (int o = 4; o < 32; o <<= 1) { p0 += __shfl_xor_sync(0xffffffffu, p0, o); p1 += __shfl_xor_sync(0xffffffffu, p1, o); }
    if (gid == 0) { a.dig32[(u64)lane * 8 + 2 * t] = p0; a.dig32[(u64)lane * 8 + 2 * t + 1] = p1; }
  }
  if constexpr (MODE == 4 || TOP) {
    while (sp > 0u) {                            // the last chunk's CV merges with the stack, root at the bottom
      sp--;
      u32 l[8];
      #pragma unroll
      for (int i = 0; i < 8; i++) l[i] = stk[sp][i];
      cc_parent(l, cv, kw, cv, sp == 0u);
    }
    #pragma unroll
    for (int i = 0; i < 8; i++) a.dig32[((u64)lane * 32 + t) * 8 + i] = cv[i];
  }
  if constexpr (OPONLY) a.dig32[(u64)lane * 32 + t] = opfold;
  if constexpr (MIX) {                           // lane record: D0..D3, the final address seed, 0 (48 B)
    #pragma unroll
    for (int r = 0; r < 4; r++) { const u64 d = cc_wsum(macc[r]); if (t == 0) a.dig64[(u64)lane * 6 + r] = d; }
    if (t == 0) { a.dig64[(u64)lane * 6 + 4] = x; a.dig64[(u64)lane * 6 + 5] = 0ULL; }
  }
  if constexpr (FOLD1) {                         // request 7 lane record: D, the final address seed (16 B)
    const u64 d = cc_wsum(facc);
    if (t == 0) { a.dig64[(u64)lane * 2] = d; a.dig64[(u64)lane * 2 + 1] = x; }
  }
  if constexpr (FUSE) cc_fused_tail(a, lane, t, key);
}

// final response, step 1: one warp per 32 chunks of 1024 B of msg (L bytes, L % 16 == 0, 16-B aligned): the warp
// stages its 32 KiB in shared memory with coalesced 16-B loads (one round trip), then each thread runs its chunk's
// compressions from shared memory (chunk stride 257 words: no bank conflicts); a single chunk is the root
__global__ void __launch_bounds__(32) cc_b3_leaf(const uint4* __restrict__ msg, u64 L, u64 key, u32 nchunks, u32* cvs,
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
  cc_key_words(key, kw);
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
    cc_compress(m, cv, (u64)i, bl, flags);
  }
  u32* dst = (nchunks == 1u) ? resp : cvs + (u64)i * 8ULL;
  #pragma unroll
  for (int k = 0; k < 8; k++) dst[k] = cv[k];
}

// final response, step 2: BLAKE3's tree over n chaining values in groups of 1024 per CTA (adjacent pairs merge level by
// level, an odd last value is carried up); top: one group is the whole tree, its last merge is the root
__global__ void __launch_bounds__(512) cc_b3_tree(const u32* __restrict__ in, u32 n, u64 key, int top, u32* out) {
  __shared__ u32 sm[1024 * 8];
  const u32 tid = threadIdx.x;
  const u32 g0 = blockIdx.x * 1024u;
  u32 m = (n - g0 < 1024u) ? (n - g0) : 1024u;
  for (u32 i = tid; i < m * 8u; i += blockDim.x) sm[i] = in[(u64)g0 * 8ULL + i];
  __syncthreads();
  u32 kw[8];
  cc_key_words(key, kw);
  while (m > 1u) {
    const u32 half = m >> 1;
    const bool root = top && m == 2u;
    u32 o[8];
    if (tid < half) {
      u32 l[8], r[8];
      #pragma unroll
      for (int k = 0; k < 8; k++) { l[k] = sm[16 * tid + k]; r[k] = sm[16 * tid + 8 + k]; }
      cc_parent(l, r, kw, o, root);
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

# chain.py (rt_t3 in the result rows; release v2): the T3 design (the defender's v4): a chain of R full v1_sparse rounds
# over the one-arena table of declared FP8 codes, timed against its chained read-only twin and R one-pass ridge8 reads.
# Forked from sparse.py release v16 (hash b5456888d51f); sparse.py is not imported.
#
# Table: as rt_v1's arena: the 384 code tensors in table order in one (9,830,400 x 5,120) uint8 allocation; segment G is
# row G; NU = 40 units of 128 B per segment; group k = segments of layers 8k..8k+7 (G // (24 x 25,600)).
#
# Design (all on the device; K = the 32-byte key, B3 = standard keyed BLAKE3, first 32 bytes):
#   k00 = bytes 0..7 of B3(K, "RTv4T3-seg") as LE u64;  T = B3(K, "RTv4T3-tab" || i as u32 LE), i < 160; A, B as v1
#   round r < R reads ONE unit in EVERY segment G < N (a complete v1_sparse): with k0_r,
#     h = mix64(k0_r ^ G GOLD), u = (h >> 32) mod 40, h2 = mix64(h ^ PICK), alpha = lo32(h2), beta = hi32(h2),
#     term = ((x + A[p] + alpha) mod 2^32) ((y + B[p] + beta) mod 2^32) over the unit's 16 words (v1's fold)
#   S^r_k = sum of round r's terms over group k, mod 2^64 (16 group sums = 1,024 bits per round)
#   k0_0 = k00; k0_{r+1} = round_seed(k00, r + 1, Z_r) = mix64(k00 ^ mix64((r + 1) GOLD ^ Z_r)), Z_r = sum_k S^r_k
#     mod 2^64 (rt_v1's round_seed, Z read from the 16 group sums of round r)
#   c_{-1} = 32 zero bytes; c_r = B3(K, c_{r-1} || S^r_0 || ... || S^r_15) (160 B: 3 compressions, LE u64);
#   the response is c_{R-1}.
# Chained read-only twin (same dependency structure, no fold): k0_0 = k00 from the host, the same units per round,
#   consumers XOR-fold every 16-byte vector into a sink X_r (core_ro's sink, summed mod 2^64), k0_{r+1} =
#   round_seed(k00, r + 1, X_r); output X_{R-1}.
# One-pass comparator: R back-to-back launches of ridge8 v1 m = 0 (pinned), each a one-pass read of one unit per segment
#   with an independent host seed (the same bytes per round as a v1_sparse round; seeds random, not the chain's).
#
# Kernels (CUDA, this file; extension built in build/chain/ next to this file): t3_kernel<HONEST>, sparse.py's chal_kernel
# (4 cp.async producer warps, 4-stage ring, 8 consumer warps, 2 CTAs/SM, persistent grid) with every round over all N
# segments. Per round the consumers reduce their per-lane group slots into per-round global slots (16 group sums or
# one sink). Two variants: one launch per round (the next launch's producers read round r's slots), or one cooperative
# launch with a grid-wide arrival counter between rounds (bounded 2 s waits, then an error flag). The chain step c_r
# runs in the last CTA (which has the fewest tiles), consumer lane 0, right after the round boundary (cooperative) or
# at the start of the next launch, overlapping the next round's first loads; the final step in the last CTA to finish.
#
# From the repository root (PYTHONPATH=.; one H100 80GB):
#   python memory_challenges/tile_challenge/chain.py check               every configuration on small tables against the CPU
#                                                                   reference (optionally first under compute-sanitizer,
#                                                                   with HK_SANITIZE=1)
#   python memory_challenges/tile_challenge/chain.py measure --codes <POE_DECLARED_DIR>/block256_v1 --tag T [--n 500] [--rounds 3]
import os, sys, json, time, hashlib, argparse, fcntl

HERE = os.path.dirname(os.path.abspath(__file__))
ROT = os.path.dirname(HERE)                         # memory_challenges/
CR = os.path.join(ROT, "read_physics")

def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def module_hash(module_file):
    # sha256 of this module's source, recorded in every run row (the published rows hold the hashes of the code that
    # produced them; README.md lists how these public files differ from it)
    return _sha256(module_file)

# every imported kernel source and reference: their sha256 are recorded in every run row (not checked against fixed
# values: the public copies differ from the measured releases by the edits listed in README.md)
PINS = {os.path.join(CR, f): _sha256(os.path.join(CR, f)) for f in ("core.py", "ridge8.py", "reads_common.py", "core_b3.py")}

sys.path.insert(0, CR); sys.path.insert(0, HERE)
import numpy as np
import torch
import core, ridge8
import verifier as rt_honest                       # loaders (filler, declared codes)
import reference as V                              # BLAKE3 (checked against the official vectors), mix64, unit keys
PINS2 = {os.path.join(HERE, "verifier.py"): _sha256(os.path.join(HERE, "verifier.py")),
         os.path.join(HERE, "reference.py"): _sha256(os.path.join(HERE, "reference.py"))}

BUILD = os.path.join(HERE, "build", "chain")
for _m in (core, ridge8): _m.BUILD = os.path.join(BUILD, _m.__name__)     # build caches out of read_physics/
RESULTS = os.path.join(HERE, "results", "rt_t3.jsonl")
JOB = os.environ.get("SLURM_JOB_ID", "local")
M64, M32 = (1 << 64) - 1, (1 << 32) - 1
GOLD, PICK = core.GOLD, core.PICK
NU, NG, MAXR, UNIT, BM = 40, 16, 64, 128, 128
WS_S, WS_CNT, WS_ARR, WS_K0, WS_OUT, WS_ERR, WS_SINK, WS_C, WS_T, WS_SIZE = 0, 16384, 16400, 16416, 16432, 16448, 16464, 16480, 16512, 17152
SEG_LABEL, TAB_LABEL, NTAB = b"RTv4T3-seg", b"RTv4T3-tab", 160

CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <vector>
typedef unsigned long long u64; typedef unsigned int u32;
#define GOLD 0x9E3779B97F4A7C15ULL
#define PICK 0xD6E8FEB86659FD93ULL
#define NG 16
#define MAXR 64
#define NU 40u
#define UNIT 128
#define BM 128
#define F_CHUNK_START 1u
#define F_CHUNK_END 2u
#define F_ROOT 8u
#define F_KEYED 16u
#define WAIT_NS 2000000000ull
#define WS_S 0
#define WS_CNT 16384
#define WS_ARR 16400
#define WS_K0 16416
#define WS_OUT 16432
#define WS_ERR 16448
#define WS_SINK 16464
#define WS_C 16480
#define WS_T 16512
#define WS_SIZE 17152
struct Mat { u64 base; u32 rb; u32 first; };
struct KP {
  const Mat* tab; const u32* first; const u32* gfirst; u64* ws;
  int M, ngrp, stages, pad0;
  u32 N, nrounds, rbeg, rend, ntab, seglen, tablen, tabipos;
  u32 kw[8]; u32 segm[16]; u32 tabm[16];
  u64 k00tw;                                           // twin: round 0's seed from the host
};

__host__ __device__ __forceinline__ u64 mix64(u64 x) {
  x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33; return x;
}
__device__ __forceinline__ u32 rotr(u32 x, u32 n) { return __funnelshift_r(x, x, n); }
__device__ __forceinline__ void b3g(u32 (&v)[16], int a, int b, int c, int d, u32 mx, u32 my) {
  v[a] = v[a] + v[b] + mx; v[d] = rotr(v[d] ^ v[a], 16); v[c] = v[c] + v[d]; v[b] = rotr(v[b] ^ v[c], 12);
  v[a] = v[a] + v[b] + my; v[d] = rotr(v[d] ^ v[a], 8); v[c] = v[c] + v[d]; v[b] = rotr(v[b] ^ v[c], 7);
}
// one BLAKE3 compression (spec 2.2): cv <- first 8 words of the output for (cv, m, counter, block_len, flags)
__device__ __forceinline__ void b3_compress(const u32 (&m0)[16], u32 (&cv)[8], u64 counter, u32 block_len, u32 flags) {
  u32 v[16], m[16];
  #pragma unroll
  for (int i = 0; i < 16; i++) m[i] = m0[i];
  #pragma unroll
  for (int i = 0; i < 8; i++) v[i] = cv[i];
  v[8] = 0x6A09E667u; v[9] = 0xBB67AE85u; v[10] = 0x3C6EF372u; v[11] = 0xA54FF53Au;
  v[12] = (u32)counter; v[13] = (u32)(counter >> 32); v[14] = block_len; v[15] = flags;
  #pragma unroll 1
  for (int r = 0; r < 7; r++) {
    b3g(v, 0, 4, 8, 12, m[0], m[1]); b3g(v, 1, 5, 9, 13, m[2], m[3]);
    b3g(v, 2, 6, 10, 14, m[4], m[5]); b3g(v, 3, 7, 11, 15, m[6], m[7]);
    b3g(v, 0, 5, 10, 15, m[8], m[9]); b3g(v, 1, 6, 11, 12, m[10], m[11]);
    b3g(v, 2, 7, 8, 13, m[12], m[13]); b3g(v, 3, 4, 9, 14, m[14], m[15]);
    if (r < 6) {
      u32 t[16];
      t[0] = m[2]; t[1] = m[6]; t[2] = m[3]; t[3] = m[10]; t[4] = m[7]; t[5] = m[0]; t[6] = m[4]; t[7] = m[13];
      t[8] = m[1]; t[9] = m[11]; t[10] = m[12]; t[11] = m[5]; t[12] = m[9]; t[13] = m[14]; t[14] = m[15]; t[15] = m[8];
      #pragma unroll
      for (int i = 0; i < 16; i++) m[i] = t[i];
    }
  }
  #pragma unroll
  for (int i = 0; i < 8; i++) cv[i] = v[i] ^ v[i + 8];
}
// k00: bytes 0..7 of B3(K, seg label) (one block, one chunk, root)
__device__ __forceinline__ u64 seg_seed(const KP& p) {
  u32 m[16], cv[8];
  #pragma unroll
  for (int i = 0; i < 16; i++) m[i] = p.segm[i];
  #pragma unroll
  for (int i = 0; i < 8; i++) cv[i] = p.kw[i];
  b3_compress(m, cv, 0ull, p.seglen, F_KEYED | F_CHUNK_START | F_CHUNK_END | F_ROOT);
  return (u64)cv[0] | ((u64)cv[1] << 32);
}
// table entry i: B3(K, tab label || i as u32 LE), 8 words to dst[0..7]
__device__ __forceinline__ void tab_entry(const KP& p, u32 i, u32* dst) {
  u32 m[16], cv[8];
  #pragma unroll
  for (int j = 0; j < 16; j++) {
    u32 w = p.tabm[j];
    #pragma unroll
    for (int b = 0; b < 4; b++) {
      const u32 pos = p.tabipos + (u32)b;
      if ((pos >> 2) == (u32)j) w |= ((i >> (8 * b)) & 0xFFu) << (8u * (pos & 3u));
    }
    m[j] = w;
  }
  #pragma unroll
  for (int k = 0; k < 8; k++) cv[k] = p.kw[k];
  b3_compress(m, cv, 0ull, p.tablen, F_KEYED | F_CHUNK_START | F_CHUNK_END | F_ROOT);
  #pragma unroll
  for (int k = 0; k < 8; k++) dst[k] = cv[k];
}
// c <- B3(K, cp (32 B) || S_0 .. S_15 (128 B, LE u64)): one chunk of three blocks (64, 64, 32 bytes)
__device__ __forceinline__ void chain_hash(const KP& p, const u32 (&cp)[8], const u64 (&S)[NG], u32 (&out)[8]) {
  u32 m[16];
  #pragma unroll
  for (int k = 0; k < 8; k++) out[k] = p.kw[k];
  #pragma unroll
  for (int k = 0; k < 8; k++) m[k] = cp[k];
  #pragma unroll
  for (int k = 0; k < 4; k++) { m[8 + 2 * k] = (u32)S[k]; m[9 + 2 * k] = (u32)(S[k] >> 32); }
  b3_compress(m, out, 0ull, 64u, F_KEYED | F_CHUNK_START);
  #pragma unroll
  for (int k = 0; k < 8; k++) { m[2 * k] = (u32)S[4 + k]; m[2 * k + 1] = (u32)(S[4 + k] >> 32); }
  b3_compress(m, out, 0ull, 64u, F_KEYED);
  #pragma unroll
  for (int k = 0; k < 4; k++) { m[2 * k] = (u32)S[12 + k]; m[2 * k + 1] = (u32)(S[12 + k] >> 32); }
  #pragma unroll
  for (int k = 8; k < 16; k++) m[k] = 0u;
  b3_compress(m, out, 0ull, 32u, F_KEYED | F_CHUNK_END | F_ROOT);
}
// the chain step for round r: c_r = B3(K, c_{r-1} || S^r) with c_{r-1} at ws[WS_C..+3] (c_{-1} = 0), result there
__device__ __forceinline__ void chain_step(const KP& p, u32 r) {
  u64* ws = p.ws;
  u64 S[NG]; u32 cp[8], out[8];
  #pragma unroll
  for (int k = 0; k < NG; k++) S[k] = __ldcg(ws + WS_S + 16u * (16u * r + (u32)k));
  #pragma unroll
  for (int k = 0; k < 4; k++) { const u64 c = __ldcg(ws + WS_C + k); cp[2 * k] = (u32)c; cp[2 * k + 1] = (u32)(c >> 32); }
  chain_hash(p, cp, S, out);
  #pragma unroll
  for (int k = 0; k < 4; k++) ws[WS_C + k] = (u64)out[2 * k] | ((u64)out[2 * k + 1] << 32);
}
__device__ __forceinline__ u64 round_seed(u64 k00, u32 i, u64 z) { return mix64(k00 ^ mix64(((u64)i * GOLD) ^ z)); }
__device__ __forceinline__ int find_mat(const u32* __restrict__ first, int M, u32 g) {
  int lo = 0, hi = M;
  while (hi - lo > 1) { int mid = (lo + hi) >> 1; if (__ldg(first + mid) <= g) lo = mid; else hi = mid; }
  return lo;
}
__device__ __forceinline__ int group_of(const u32* __restrict__ gfirst, int ngrp, u32 g) {
  int k = 0;
  for (int j = 1; j < ngrp; j++) k += (__ldg(gfirst + j) <= g) ? 1 : 0;
  return k;
}
__device__ __forceinline__ u64 gtimer() { u64 t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ void cp16(u32 dst, const void* src, u64 pol) {
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "l"(pol) : "memory");
}
__device__ __forceinline__ void mbar_init(u32 a, u32 count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_arrive(u32 a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(a) : "memory"); }
__device__ __forceinline__ void cp_mbar_arrive(u32 a) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(a) : "memory"); }
// bounded wait (2 s of %globaltimer): sets err |= 4 and returns false, never traps
__device__ __forceinline__ bool mbar_wait(u32 a, u32 parity, u32* err) {
  u64 t0 = 0;
  for (u32 n = 0;; n++) {
    u32 ok;
    asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(a), "r"(parity) : "memory");
    if (ok) return true;
    if ((n & 255u) == 255u) {
      const u64 t = gtimer();
      if (t0 == 0) t0 = t;
      else if (t - t0 > WAIT_NS) { atomicOr(err, 4u); return false; }
    }
  }
}
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ u32 ld_acq(const u32* p) { u32 v; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ u64 ld_acq64(const u64* p) { u64 v; asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ u64 warp_sum(u64 v) {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
// grid-wide wait (cooperative launch only, one warp): lane 0 polls the arrival counter with a 2 s budget (timeout:
// err |= 8, false; never traps). After the acquire and a warp barrier, lane k < nz reads slot k of the round (acquire,
// gpu scope). Returns warp-uniformly; v = this lane's slot value (0 for lanes >= nz).
__device__ __forceinline__ bool grid_wait(const u32* cnt, u32 target, const u64* slots, u32 nz, u64& v, u32* err) {
  const u32 lane = threadIdx.x & 31u;
  u32 ok = 1;
  if (lane == 0) {
    const u64 t0 = gtimer();
    while (ld_acq(cnt) < target) {
      if (gtimer() - t0 > WAIT_NS) { atomicOr(err, 8u); ok = 0; break; }
      __nanosleep(64);
    }
  }
  ok = __shfl_sync(0xffffffffu, ok, 0);
  __syncwarp();
  v = 0ull;
  if (ok && lane < nz) v = ld_acq64(slots + 16u * lane);
  return ok != 0;
}
__device__ __forceinline__ u32 swz(u32 c, u32 r) { return c ^ (r & 7u); }

// ------------------------------------------------------------------------------------------- chained full rounds
// CTA = 8 consumer warps (0..7) + 4 producer warps (8..11). Shared memory: ring [stages][BM rows][UNIT B] | key table
// [NU UNIT B] | mbarriers full[stages], empty[stages] | misc[8] u64 (k0, k00, -, next seed, stop, last CTA) |
// wsum [8 warps][NG] u64 | (honest) acc_sh [8 warps][NG][32 lanes] u64. Producers and the consumers' load path are
// rt_v1's chal_kernel<128, 128> (v15/v16); every round covers all N segments.
template <bool HONEST>
__global__ void __launch_bounds__(384, 2) t3_kernel(const KP p) {
  constexpr int NPW = 4, LPR = UNIT / 16, RPJ = 32 / LPR, RPW = BM / 32 / NPW, RPWC = BM / 8, NPASS = RPWC / RPJ;
  static_assert(RPW >= 1 && RPW * 32 * NPW == BM && NPASS >= 1 && NPASS * RPJ == RPWC && RPWC == 16, "tile");
  constexpr u32 SB = BM * UNIT;                                  // ring bytes per stage
  constexpr u32 NZ = HONEST ? (u32)NG : 1u;                      // slots per round: 16 group sums, or the twin's sink
  extern __shared__ __align__(1024) unsigned char smem[];
  const u32 sbase = (u32)__cvta_generic_to_shared(smem);
  const u32 stages = (u32)p.stages;
  const u32 offT = stages * SB;                                  // key table offset
  const u32 bbase = sbase + offT + NU * UNIT;                    // full[s] at bbase + 8 s, empty[s] at bbase + 8 (stages + s)
  u64* misc = (u64*)(smem + offT + NU * UNIT + 16u * stages);
  u64* wsum = misc + 8;
  u64* acc_sh = wsum + 8 * NG;
  u64* ws = p.ws;
  u32* err = (u32*)(ws + WS_ERR);
  u32* cnt = (u32*)(ws + WS_CNT);
  u32* arr = (u32*)(ws + WS_ARR);
  const u32 tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
  const u32 ntiles = (p.N + BM - 1) / BM;
  const bool hasher = HONEST && (blockIdx.x == gridDim.x - 1);  // the CTA with the fewest tiles computes the chain

  if (warp == 8) {                                   // ---- first producer warp: barriers and this launch's seed
    if (lane == 0) {
      for (u32 s = 0; s < stages; s++) { mbar_init(bbase + 8u * s, 32u * NPW); mbar_init(bbase + 8u * (stages + s), 8u); }
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    u64 k0, k00;
    if (p.rbeg == 0) {
      if (HONEST) k0 = seg_seed(p); else k0 = p.k00tw;
      k00 = k0;
      if (blockIdx.x == 0 && lane == 0 && p.nrounds > 1) ws[WS_K0] = k0;      // for the later rounds' launches
    } else {                                           // one launch per round: round rbeg - 1's slots, written by the
      k00 = __ldcg(ws + WS_K0);                        // previous launch
      u64 z = (lane < NZ) ? __ldcg(ws + WS_S + 16u * (16u * (p.rbeg - 1u) + lane)) : 0ull;
      z = warp_sum(z);
      k0 = round_seed(k00, p.rbeg, z);
    }
    if (lane == 0) { misc[0] = k0; misc[1] = k00; }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
  if (warp >= 8) bar_sync(2, 32 * NPW);              // producers: barriers initialised, seed in shared memory
  else {                                             // consumers: key table, accumulators
    if (HONEST) {
      u32* tsm = (u32*)(smem + offT);
      if (p.rbeg == 0) {
        for (u32 i = tid; i < p.ntab; i += 256u) {
          tab_entry(p, i, tsm + 8u * i);
          if (blockIdx.x == 0 && p.nrounds > 1) {
            #pragma unroll
            for (int k = 0; k < 8; k++) ((u32*)(ws + WS_T))[8u * i + k] = tsm[8u * i + k];
          }
        }
      } else {
        for (u32 q = tid; q < 8u * p.ntab; q += 256u) tsm[q] = __ldcg((const u32*)(ws + WS_T) + q);
      }
      for (u32 i = tid; i < 8u * NG * 32u; i += 256u) acc_sh[i] = 0ull;
    }
  }
  if (warp >= 8) bar_arrive(3, 384); else bar_sync(3, 384);   // consumers wait for the seed and barrier init

  if (warp >= 8) {                                   // ---------------- producer warps (rt_v1's gather)
    const u32 pw = warp - 8;
    u64 pol; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
    int m = -1; u32 mf = 0, mn = 0, mrb = 0, nu = 1, magic = 0; u64 mb = 0;
    auto setmat = [&](u32 g) {
      m = find_mat(p.first, p.M, g);
      const Mat t = p.tab[m]; mb = t.base; mrb = t.rb; mf = t.first; mn = __ldg(p.first + m + 1);
      nu = mrb / (u32)UNIT; if (nu == 0) nu = 1; magic = 0xFFFFFFFFu / nu;   // exact x mod nu below
    };
    u64 k0 = misc[0];
    bool stop = false;
    u32 it = 0;
    for (u32 r = p.rbeg; r < p.rend; r++) {
      if (r > p.rbeg) {                                // round boundary (cooperative launch): the consumers passed the
        bar_sync(4, 384);                              // grid-wide wait and left the next seed in misc[3]
        k0 = misc[3]; if (misc[4]) stop = true;
      }
      for (u32 tile = blockIdx.x; tile < ntiles; tile += gridDim.x, it++) {
        if (stop) continue;
        const u32 s = it % stages, kph = it / stages;
        if (!mbar_wait(bbase + 8u * (stages + s), (kph & 1u) ^ 1u, err)) { stop = true; continue; }
        const u32 sb = sbase + s * SB;
        const u32 g0 = tile * BM;
        if (m < 0 || g0 >= mn || g0 < mf) setmat(g0);
        const bool tile_in = (g0 + BM - 1 < mn) && (g0 >= mf);
        u64 src[RPW];
        #pragma unroll
        for (int i = 0; i < RPW; i++) {
          const u32 rd = pw + NPW * i;
          const u32 slot = g0 + rd * 32u + lane;
          src[i] = 0;
          if (slot < p.N) {
            const u32 g = slot;
            if (!tile_in && (m < 0 || g >= mn || g < mf)) setmat(g);
            const u64 h = mix64(k0 ^ ((u64)g * GOLD));
            const u32 x = (u32)(h >> 32);
            u32 u = x - __umulhi(x, magic) * nu; if (u >= nu) u -= nu;
            const u64 off = (u64)(g - mf) * mrb + (u64)u * (u32)UNIT;
            const bool bad = (m < 0) | (m >= p.M) | (g >= p.N) | (g < mf) | (g >= mn) | (u * (u32)UNIT + (u32)UNIT > mrb)
                           | (mrb != NU * (u32)UNIT) | (mf != __ldg(p.first + m));
            if (bad) atomicOr(err, 1u);
            else src[i] = mb + off;
          }
        }
        #pragma unroll
        for (int i = 0; i < RPW; i++) {
          const u32 rd = pw + NPW * i;
          #pragma unroll
          for (int j = 0; j < LPR; j++) {
            const u32 ri = lane / LPR, c = lane % LPR;
            const u64 sl = __shfl_sync(0xffffffffu, src[i], RPJ * j + ri);
            const u32 r = rd * 32u + RPJ * j + ri;
            if (sl) cp16(sb + r * UNIT + swz(c, r) * 16u, (const void*)(sl + 16u * c), pol);
          }
        }
        cp_mbar_arrive(bbase + 8u * s);                // this thread's cp.async completions
      }
    }
    asm volatile("cp.async.wait_all;\n" ::: "memory");
    return;
  }
  // ---------------- consumer warps 0..7: warp w takes rows [RPWC w, RPWC (w + 1)) of each tile
  if (hasher && p.rbeg >= 1 && tid == 0) chain_step(p, p.rbeg - 1u);   // one launch per round: c_{rbeg-1}, overlapping
                                                                       // this launch's first loads
  const u32 wbase = warp * RPWC;
  u64 k0 = misc[0];
  const u64 k00 = misc[1];
  u64 acc = 0, csum = 0;
  int curg = 0, gkc = 0; u32 glo = 1, ghi = 0;      // running group sum; this lane's cached group interval
  u32 uu = 0, al = 0, be = 0, gk = 0;                // this lane's row keys (kept across iterations, see below)
  const unsigned char* tsm8 = smem + (stages * SB);
  u32 gmask = 0;                                     // groups this lane has flushed into this round
  auto flush = [&](int ng) {                         // this lane's running sum -> its own slot of its group (no atomics)
    acc_sh[(warp * NG + (u32)curg) * 32u + lane] += acc;
    gmask |= 1u << curg;
    acc = 0; curg = ng;
  };
  bool stop = false;
  u32 it = 0;
  for (u32 r = p.rbeg; r < p.rend; r++) {
    u32 jt = 0;                                      // this round's iteration count (parity: whose keys are ready)
    for (u32 tile = blockIdx.x; tile < ntiles; tile += gridDim.x, it++, jt++) {
      if (stop) continue;
      const u32 s = it % stages, kph = it / stages;
      if (!mbar_wait(bbase + 8u * s, kph & 1u, err)) { stop = true; continue; }
      const unsigned char* stg = smem + s * SB;
      uint4 d[NPASS]; u32 vq[NPASS];
      #pragma unroll
      for (int q = 0; q < NPASS; q++) {
        const u32 rq = q * RPJ + lane / LPR, c = lane % LPR, rw = wbase + rq;
        vq[q] = (tile * BM + rw < p.N) ? 1u : 0u;
        d[q] = vq[q] ? *(const uint4*)(stg + rw * UNIT + swz(c, rw) * 16u) : make_uint4(0, 0, 0, 0);
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(bbase + 8u * (stages + s));     // stage s is free: everything below is off its path
      // row keys, one row per lane: on even iterations lanes 0..15 take this tile's rows and lanes 16..31 the rows of
      // this CTA's next tile (tile + gridDim, same slots relative to it), which the odd iteration reads from lanes 16..31
      const bool ahead = (jt & 1u) != 0u;
      if (HONEST && !ahead) {
        const u32 slot = (tile + (lane >= 16u ? gridDim.x : 0u)) * BM + wbase + (lane % (u32)RPWC);
        uu = 0; al = 0; be = 0; gk = 0;
        if (slot < p.N) {
          const u32 g = slot;
          const u64 h = mix64(k0 ^ ((u64)g * GOLD));
          uu = (u32)(h >> 32) % NU;
          const u64 h2 = mix64(h ^ PICK);
          al = (u32)h2; be = (u32)(h2 >> 32);
          if (g < glo || g >= ghi) { gkc = group_of(p.gfirst, p.ngrp, g); glo = __ldg(p.gfirst + gkc); ghi = __ldg(p.gfirst + gkc + 1); }
          gk = (u32)gkc;
        }
      }
      #pragma unroll
      for (int q = 0; q < NPASS; q++) {
        const u32 c = lane % LPR, rq = q * RPJ + lane / LPR, kl = rq + (ahead ? 16u : 0u);
        if (HONEST) {
          const u32 uq = __shfl_sync(0xffffffffu, uu, kl) % NU, aq = __shfl_sync(0xffffffffu, al, kl);
          const u32 bq = __shfl_sync(0xffffffffu, be, kl);
          const int gq = (int)(__shfl_sync(0xffffffffu, gk, kl) & (u32)(NG - 1));
          if (vq[q]) {
            const uint4 t = *(const uint4*)(tsm8 + uq * UNIT + c * 16u);
            const u64 term = (u64)(d[q].x + t.x + aq) * (u64)(d[q].y + t.y + bq) + (u64)(d[q].z + t.z + aq) * (u64)(d[q].w + t.w + bq);
            if (gq != curg) flush(gq);
            acc += term;
          }
        } else if (vq[q]) csum += (u64)(d[q].x ^ d[q].y ^ d[q].z ^ d[q].w);
      }
    }
    // ---- end of round r: this CTA's round totals -> the round's global slots (16 group sums, or the sink)
    if (HONEST) {
      flush(curg);
      #pragma unroll 4
      for (int g = 0; g < NG; g++) {                 // warp totals per group; the lane slots are cleared for round r + 1
        u64 v = 0ull;
        if ((gmask >> g) & 1u) { const u32 i = (warp * NG + (u32)g) * 32u + lane; v = acc_sh[i]; acc_sh[i] = 0ull; }
        v = warp_sum(v);
        if (lane == 0) wsum[warp * NG + (u32)g] = v;
      }
      gmask = 0;
    } else {
      const u64 v = warp_sum(csum); csum = 0;
      if (lane == 0) wsum[warp * NG] = v;
    }
    bar_sync(1, 256);
    if (tid < NZ) {
      u64 v = 0ull;
      #pragma unroll
      for (int w = 0; w < 8; w++) v += wsum[w * NG + tid];
      if (v) atomicAdd((unsigned long long*)(ws + WS_S + 16u * (16u * r + tid)), (unsigned long long)v);
    }
    __threadfence();
    bar_sync(1, 256);
    const bool more = (r + 1 < p.rend);
    if (more) {                                      // cooperative launch: grid-wide dependency on round r's slots
      if (warp == 0) {
        if (lane == 0) { __threadfence(); atomicAdd(arr, 1u); }
        u64 v = 0ull;
        const bool ok = !stop && grid_wait(arr, (r + 1 - p.rbeg) * gridDim.x, ws + WS_S + 16u * 16u * r, NZ, v, err);
        const u64 z = warp_sum(v);
        if (lane == 0) { misc[3] = round_seed(k00, r + 1, z); misc[4] = ok ? 0ull : 1ull; }
      }
      bar_sync(1, 256);
      k0 = misc[3]; if (misc[4]) stop = true;
      bar_arrive(4, 384);                            // release the producers into round r + 1
      if (hasher && tid == 0 && !stop) chain_step(p, r);   // c_r, overlapping round r + 1's first loads
    }
  }
  // ---- end of launch: the last CTA of the last round hashes (honest) or stores the sink (twin), then resets
  if (tid == 0) { __threadfence(); const u32 t = atomicAdd(cnt, 1u); misc[5] = (t == gridDim.x - 1) ? 1ull : 0ull; }
  bar_sync(1, 256);
  if (misc[5]) {
    __threadfence();
    if (p.rend == p.nrounds) {
      const u32 rl = p.nrounds - 1u;
      u64 S[NG]; u32 cp[8];
      #pragma unroll
      for (int k = 0; k < NG; k++) S[k] = 0ull;
      #pragma unroll
      for (int k = 0; k < 8; k++) cp[k] = 0u;
      if (tid == 0) {
        #pragma unroll
        for (int k = 0; k < (int)NZ; k++) S[k] = __ldcg(ws + WS_S + 16u * (16u * rl + (u32)k));
        if (HONEST) {
          #pragma unroll
          for (int k = 0; k < 4; k++) { const u64 c = __ldcg(ws + WS_C + k); cp[2 * k] = (u32)c; cp[2 * k + 1] = (u32)(c >> 32); }
        }
      }
      bar_sync(1, 256);                              // the last round's slots are read before they are cleared
      for (u32 i = tid; i < 16u * p.nrounds; i += 256u) ws[WS_S + 16u * i] = 0ull;
      if (tid == 0) {
        if (HONEST) {
          u32 out[8];
          chain_hash(p, cp, S, out);
          #pragma unroll
          for (int k = 0; k < 8; k++) ((u32*)(ws + WS_OUT))[k] = out[k];
          #pragma unroll
          for (int k = 0; k < 4; k++) ws[WS_C + k] = 0ull;
        } else ws[WS_SINK] = S[0];
        atomicExch(arr, 0u);
      }
    }
    if (tid == 0) { atomicExch(cnt, 0u); __threadfence(); }
  }
}

typedef void (*KFn)(const KP);
struct Cfg { KFn fn; KP p; int grid, block, smem; bool coop; };
static std::vector<Cfg> cfgs;

// msg: seg words 0..15, seglen, tab words 0..15, tablen, tabipos (35 entries, key-free message templates)
int64_t make_cfg(int64_t honest, int64_t stages, int64_t tab, int64_t first, int64_t gfirst, int64_t M, int64_t ngrp,
                 int64_t N, int64_t nrounds, int64_t coop, int64_t ntab, int64_t ws, int64_t grid_max, std::vector<int64_t> msg) {
  TORCH_CHECK(msg.size() == 35, "rt_t3: message template size");
  TORCH_CHECK(M >= 1 && ngrp >= 1 && ngrp <= NG && N >= 1 && N < (1ll << 31), "rt_t3: sizes");
  TORCH_CHECK(nrounds >= 1 && nrounds <= MAXR && (!coop || nrounds > 1), "rt_t3: rounds");
  TORCH_CHECK(ntab >= 1 && ntab * 32 == (int64_t)NU * UNIT && ntab <= 160, "rt_t3: ntab");
  TORCH_CHECK(msg[16] >= 0 && msg[16] <= 64 && msg[33] >= 4 && msg[33] <= 64 && msg[34] >= 0 && msg[34] + 4 <= msg[33], "rt_t3: message lengths");
  TORCH_CHECK(stages >= 2 && stages <= 8, "rt_t3: stages");
  TORCH_CHECK(ws != 0 && ws % 256 == 0 && tab != 0 && first != 0 && gfirst != 0, "rt_t3: pointers");
  KFn fn = honest ? t3_kernel<true> : t3_kernel<false>;
  const int block = 384;
  const int smem = (int)(stages * BM * UNIT + NU * UNIT + 16 * stages + 8 * 8 + 8 * 8 * NG + (honest ? 8 * 8 * NG * 32 : 0));
  TORCH_CHECK(smem <= 227 * 1024, "rt_t3: shared memory");
  {      // the attribute is per function: only ever raise it (configurations share functions)
    cudaFuncAttributes fa; TORCH_CHECK(cudaFuncGetAttributes(&fa, (const void*)fn) == cudaSuccess, "rt_t3: attributes");
    if (smem > fa.maxDynamicSharedSizeBytes)
      TORCH_CHECK(cudaFuncSetAttribute((const void*)fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess, "rt_t3: smem attribute");
  }
  int nb = 0; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, (const void*)fn, block, smem);
  TORCH_CHECK(nb >= 1, "rt_t3: zero occupancy");
  int dev; cudaGetDevice(&dev); cudaDeviceProp pr; cudaGetDeviceProperties(&pr, dev);
  const int64_t ntiles = (N + BM - 1) / BM;          // every round has all ntiles tiles; grid <= ntiles: every CTA has
  int64_t grid = std::min<int64_t>(ntiles, (int64_t)std::min(nb, 2) * pr.multiProcessorCount);   // >= 1 tile per round
  if (grid_max > 0) grid = std::min<int64_t>(grid, grid_max);
  TORCH_CHECK(grid >= 1 && grid < (1ll << 31), "rt_t3: grid");
  if (coop) TORCH_CHECK(grid <= (int64_t)nb * pr.multiProcessorCount, "rt_t3: cooperative grid larger than co-resident capacity");
  KP p{};
  p.tab = (const Mat*)tab; p.first = (const u32*)first; p.gfirst = (const u32*)gfirst; p.ws = (u64*)ws;
  p.M = (int)M; p.ngrp = (int)ngrp; p.stages = (int)stages; p.N = (u32)N; p.nrounds = (u32)nrounds;
  p.rbeg = 0; p.rend = 1; p.ntab = (u32)ntab;
  for (int i = 0; i < 16; i++) p.segm[i] = (u32)msg[i];
  p.seglen = (u32)msg[16];
  for (int i = 0; i < 16; i++) p.tabm[i] = (u32)msg[17 + i];
  p.tablen = (u32)msg[33]; p.tabipos = (u32)msg[34];
  cfgs.push_back(Cfg{fn, p, (int)grid, block, smem, coop != 0});
  return (int64_t)cfgs.size() - 1;
}

static void go(Cfg& c, KP& p) {
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  if (c.coop) {
    p.rbeg = 0; p.rend = p.nrounds;
    void* args[] = {(void*)&p};
    const cudaError_t e = cudaLaunchCooperativeKernel((const void*)c.fn, dim3(c.grid), dim3(c.block), args, (size_t)c.smem, st);
    TORCH_CHECK(e == cudaSuccess, "rt_t3: cooperative launch failed: ", cudaGetErrorString(e));
  } else {
    for (u32 r = 0; r < p.nrounds; r++) { p.rbeg = r; p.rend = r + 1; c.fn<<<c.grid, c.block, c.smem, st>>>(p); }
  }
}
static void set_key(KP& p, int64_t q0, int64_t q1, int64_t q2, int64_t q3) {
  const u64 q[4] = {(u64)q0, (u64)q1, (u64)q2, (u64)q3};
  for (int i = 0; i < 4; i++) { p.kw[2 * i] = (u32)q[i]; p.kw[2 * i + 1] = (u32)(q[i] >> 32); }
}
// honest: the key (32 bytes as 4 little-endian int64)
void launch(int64_t h, int64_t q0, int64_t q1, int64_t q2, int64_t q3) {
  Cfg& c = cfgs.at(h); KP p = c.p; set_key(p, q0, q1, q2, q3); go(c, p);
}
// twin: round 0's seed k00
void launch_twin(int64_t h, int64_t k00) {
  Cfg& c = cfgs.at(h); KP p = c.p; p.k00tw = (u64)k00; go(c, p);
}
// key-to-host in one call: the honest launch(es), one async copy of the digest and the error flag (workspace entries
// WS_OUT..WS_ERR, 136 bytes) into the caller's page-locked buffer, one stream sync; returns the sync's cudaError_t
int64_t launch_sync(int64_t h, int64_t q0, int64_t q1, int64_t q2, int64_t q3, int64_t host_ptr) {
  launch(h, q0, q1, q2, q3);
  Cfg& c = cfgs.at(h); cudaStream_t st = at::cuda::getCurrentCUDAStream();
  cudaMemcpyAsync((void*)host_ptr, (const void*)(c.p.ws + WS_OUT), (size_t)(WS_ERR + 1 - WS_OUT) * 8, cudaMemcpyDeviceToHost, st);
  return (int64_t)cudaStreamSynchronize(st);
}
std::vector<int64_t> cfg_info(int64_t h) {   // registers, max CTAs per SM, grid, block, smem, local bytes
  const Cfg& c = cfgs.at(h);
  cudaFuncAttributes a; cudaFuncGetAttributes(&a, (const void*)c.fn);
  int nb = 0; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, (const void*)c.fn, c.block, c.smem);
  return {a.numRegs, nb, c.grid, c.block, c.smem, (int64_t)a.localSizeBytes};
}
"""

CPP_DECL = r"""
#include <vector>
int64_t make_cfg(int64_t honest, int64_t stages, int64_t tab, int64_t first, int64_t gfirst, int64_t M, int64_t ngrp,
                 int64_t N, int64_t nrounds, int64_t coop, int64_t ntab, int64_t ws, int64_t grid_max, std::vector<int64_t> msg);
void launch(int64_t h, int64_t q0, int64_t q1, int64_t q2, int64_t q3);
void launch_twin(int64_t h, int64_t k00);
int64_t launch_sync(int64_t h, int64_t q0, int64_t q1, int64_t q2, int64_t q3, int64_t host_ptr);
std::vector<int64_t> cfg_info(int64_t h);
"""

_ext = None
def ext():
    global _ext
    if _ext is None:
        from torch.utils.cpp_extension import load_inline
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
        tag = hashlib.sha1((CUDA_SRC + CPP_DECL).encode()).hexdigest()[:10]
        bdir = os.path.join(BUILD, "rt_t3", tag)
        os.makedirs(bdir, exist_ok=True)
        t0 = time.time()
        _ext = load_inline(name=f"rt_t3_ext_{tag}", cpp_sources=CPP_DECL, cuda_sources=CUDA_SRC,
                           functions=["make_cfg", "launch", "launch_twin", "launch_sync", "cfg_info"],
                           extra_cuda_cflags=["-O3", "-std=c++20", "-lineinfo"], build_directory=bdir, verbose=False)
        say(f"rt_t3 extension {tag} ready in {time.time() - t0:.0f} s")
    return _ext

def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)

# ======================================================================================================= host side
def u2s(x):                                        # u64 -> int64 (two's complement), for the int64 launch arguments
    x &= M64
    return x - (1 << 64) if x >> 63 else x

_INV1, _INV2 = pow(0xff51afd7ed558ccd, -1, 1 << 64), pow(0xc4ceb9fe1a85ec53, -1, 1 << 64)
def unmix64(x):
    x ^= x >> 33; x = (x * _INV2) & M64; x ^= x >> 33; x = (x * _INV1) & M64; return x ^ (x >> 33)

def core_seed(k0):
    # the seed whose core key mix64(seed + GOLD) is k0: ridge8 then reads v1's units for k0
    s = (unmix64(k0 & M64) - GOLD) & M64
    assert V.mix64_py((s + GOLD) & M64) == k0 & M64
    return u2s(s)

def key_q(K):                                      # 32 key bytes -> 4 int64 (little endian)
    assert len(K) == 32
    return [u2s(int.from_bytes(K[8 * i: 8 * i + 8], "little")) for i in range(4)]

def msg_template():
    seg, tabp = SEG_LABEL, TAB_LABEL
    assert len(seg) <= 64 and len(tabp) + 4 <= 64
    sw = np.frombuffer(seg.ljust(64, b"\0"), dtype="<u4").astype(np.int64).tolist()
    tw = np.frombuffer(tabp.ljust(64, b"\0"), dtype="<u4").astype(np.int64).tolist()
    return sw + [len(seg)] + tw + [len(tabp) + 4, len(tabp)]

def round_seed_py(k00, i, z):
    return V.mix64_py((k00 ^ V.mix64_py((((i * GOLD) & M64) ^ (z & M64)))) & M64)

# ------------------------------------------------------------------------------------------------ tables (rt_v1 v16)
class SegTable:
    # the segment view (rows of 5,120 B) of the 384 (or 3 L) code tensors, or of one arena allocation holding them in
    # table order (tensor_rows = segment rows per original tensor); host checks before any launch (raises): uint8, CUDA,
    # contiguous, 2-D, storage offset 0, 256-byte aligned base, numel % 5120 == 0, equal segment counts; core.Table adds
    # row bytes % 128 == 0, contiguous rows, N < 2^31
    def __init__(self, ts, tensor_rows=None):
        segb = 5120
        views = []
        for i, t in enumerate(ts):
            ok = (t.is_cuda and t.dtype == torch.uint8 and t.dim() == 2 and t.is_contiguous() and t.storage_offset() == 0
                  and t.data_ptr() % 256 == 0 and t.numel() % segb == 0)
            if not ok: raise ValueError(f"table entry {i}: {tuple(t.shape)} {t.dtype} not a valid code tensor")
            views.append(t.view(t.numel() // segb, segb))
        R = views[0].shape[0]
        if any(v.shape[0] != R for v in views): raise ValueError("table: unequal segment counts")
        self.tab = core.Table(tensors=views)
        self.R, self.segb, self.M, self.N = R, segb, len(views), self.tab.N
        self.Rt = R if tensor_rows is None else int(tensor_rows)
        if len(views) == 1 and tensor_rows is None: raise ValueError("arena: give tensor_rows")
        if self.N >= 2 ** 31 or self.Rt < 1 or self.N % self.Rt or (self.N // self.Rt) % 3: raise ValueError("table size")
        self.arena = len(views) == 1
        self.gsz = 24 * self.Rt
        self.ngrp = -(-self.N // self.gsz)                        # groups of 8 layers = 24 tensors
        if self.ngrp > NG: raise ValueError("too many groups")
        gf = [self.gsz * k for k in range(self.ngrp)] + [self.N]
        self.gfirst = torch.tensor(gf, dtype=torch.int32, device="cuda")

def arena_tables(arena, tensor_bytes):
    if not (arena.is_cuda and arena.dtype == torch.uint8 and arena.dim() == 2 and arena.shape[1] == 5120
            and arena.is_contiguous() and arena.storage_offset() == 0 and arena.data_ptr() % 256 == 0
            and arena.untyped_storage().nbytes() == arena.numel() and tensor_bytes % 5120 == 0
            and arena.numel() % tensor_bytes == 0 and (arena.numel() // tensor_bytes) % 3 == 0):
        raise ValueError("arena: not an exact aligned contiguous uint8 (rows, 5120) allocation")
    return SegTable([arena], tensor_rows=tensor_bytes // 5120)

def arena_from(ts):
    nb = ts[0].numel()
    if any(t.numel() != nb or t.dtype != torch.uint8 for t in ts): raise ValueError("arena: unequal tensors")
    arena = torch.empty((len(ts) * nb // 5120, 5120), dtype=torch.uint8, device="cuda")
    flat = arena.view(-1)
    for i, t in enumerate(ts): flat[i * nb:(i + 1) * nb].copy_(t.view(-1))
    torch.cuda.synchronize()
    return arena, nb

def arena_load_codes(order):
    nb = order[0][1][0] * order[0][1][1]
    if any(r * c != nb for _, (r, c) in order): raise ValueError("arena: unequal code files")
    arena = torch.empty((len(order) * nb // 5120, 5120), dtype=torch.uint8, device="cuda")
    flat = arena.view(-1)
    for i, (path, (r, c)) in enumerate(order):
        a = np.fromfile(path, dtype=np.uint8)
        if a.size != nb: raise ValueError(f"{path}: read {a.size} bytes, expected {nb}")
        flat[i * nb:(i + 1) * nb].copy_(torch.from_numpy(a))
    torch.cuda.synchronize()
    return arena, nb

# ------------------------------------------------------------------------------------------------ launcher
class T3:
    # one configured chain: honest (key -> digest) or twin (k00 -> sink X_{R-1}); R rounds; coop or one launch per round
    def __init__(self, st, honest=True, rounds=16, coop=True, stages=4, grid_max=0):
        if st.segb != 5120: raise ValueError("rt_t3: 5,120-byte segments")
        if not 1 <= rounds <= MAXR: raise ValueError("rt_t3: rounds")
        if coop and rounds < 2: raise ValueError("rt_t3: coop needs rounds >= 2")
        if not 2 <= stages <= 8: raise ValueError("rt_t3: stages")
        if coop and os.environ.get("HK_SANITIZE") == "1" and not grid_max:
            grid_max = 132       # sanitizer pass only: instrumentation may lower occupancy below 2 CTAs/SM (rt_v1 notes)
        self.st, self.honest, self.rounds, self.coop, self.stages = st, honest, rounds, coop, stages
        self.ws = torch.zeros(WS_SIZE, dtype=torch.int64, device="cuda")
        if self.ws.data_ptr() % 256: raise ValueError("workspace alignment")
        self.hbuf = torch.zeros(WS_SINK + 1 - WS_OUT, dtype=torch.int64).pin_memory()   # digest .. sink, one copy
        self.hsync = torch.zeros(WS_ERR + 1 - WS_OUT, dtype=torch.int64).pin_memory()    # launch_sync's 136-B target
        assert self.hsync.is_pinned() and self.hsync.numel() * 8 == (WS_ERR + 1 - WS_OUT) * 8
        self.h = ext().make_cfg(int(honest), stages, st.tab.mats.data_ptr(), st.tab.first.data_ptr(), st.gfirst.data_ptr(),
                                st.M, st.ngrp, st.N, rounds, int(coop), NTAB, self.ws.data_ptr(), grid_max, msg_template())
        self._L = ext().launch if honest else ext().launch_twin

    def name(self):
        return f"{'honest' if self.honest else 'twin'}_R{self.rounds}_{'coop' if self.coop else 'launch'}_st{self.stages}"

    def info(self):
        regs, nb, grid, block, smem, local = ext().cfg_info(self.h)
        return dict(regs=regs, ctas_per_sm=nb, grid=grid, block=block, smem=smem, local_bytes=local, rounds=self.rounds,
                    coop=self.coop, kernel=self.name())

    def go(self, param):
        if self.honest: q = key_q(param); self._L(self.h, q[0], q[1], q[2], q[3])
        else: self._L(self.h, u2s(param))

    def result(self):                               # digest (hex) or sink (int), and the error flag
        self.hbuf.copy_(self.ws[WS_OUT:WS_SINK + 1], non_blocking=True)
        torch.cuda.current_stream().synchronize()
        h = self.hbuf.numpy()
        out = h[0:4].view(np.uint8).tobytes().hex() if self.honest else int(h[WS_SINK - WS_OUT]) & M64
        return out, int(h[WS_ERR - WS_OUT]) & M32

    def run(self, param):
        self.go(param); torch.cuda.synchronize(); return self.result()

    def run_sync(self, q):                          # the pinned host path in one C++ call (honest only)
        e = ext().launch_sync(self.h, q[0], q[1], q[2], q[3], self.hsync.data_ptr())
        h = self.hsync.numpy()
        return h[0:4].view(np.uint8).tobytes().hex(), int(h[WS_ERR - WS_OUT]) & M32, int(e)

    def timing_fn(self, params):
        L, h = self._L, self.h
        if self.honest:
            qs = [key_q(K) for K in params]
            return lambda j: L(h, *qs[j])
        ks = [u2s(k) for k in params]
        return lambda j: L(h, ks[j])

# ------------------------------------------------------------------------------------------------ references
def schedule(K):
    # A, B (uint64 arrays), k00 from K by v1_reference's vectorised BLAKE3 (checked against the official vectors there)
    kws = np.repeat(V.kw_of(K)[:, None], NTAB + 1, axis=1)
    out = V.b3_short_many(kws, [TAB_LABEL + i.to_bytes(4, "little") for i in range(NTAB)] + [SEG_LABEL])
    T = out[:, :NTAB].T.reshape(-1)
    return T[0::2].astype(np.uint64), T[1::2].astype(np.uint64), int(out[0, NTAB]) | (int(out[1, NTAB]) << 32)

def chain_bytes(c, S):
    assert len(c) == 32 and len(S) == NG
    return c + b"".join(int(s & M64).to_bytes(8, "little") for s in S)

def unit_terms(Wb, u, al, be, A, B):
    # per-unit sum of the NH terms (uint64, wraps mod 2^64); numpy
    W = np.ascontiguousarray(Wb).view("<u8").astype(np.uint64)
    m32 = np.uint64(M32); wpu = UNIT // 8
    p = (u.astype(np.int64)[:, None] * wpu + np.arange(wpu, dtype=np.int64)[None, :])
    with np.errstate(over="ignore"):
        a = (A[p] + al[:, None]) & m32; b = (B[p] + be[:, None]) & m32
        t = (((W & m32) + a) & m32) * (((W >> np.uint64(32)) + b) & m32)
        return t.sum(axis=1, dtype=np.uint64)

def xor_fold(Wb):
    w = np.ascontiguousarray(Wb).view("<u4").reshape(-1, 4)
    f = (w[:, 0] ^ w[:, 1] ^ w[:, 2] ^ w[:, 3]).astype(np.uint64)
    return int(f.sum(dtype=np.uint64)) & M64

def ref_flat_chain(flat, base, nseg, R, K=None, k00=None, honest=True):
    # host-only reference for small tables: flat byte offsets base[t] + 5120 s + 128 u into the row-major tensors (CPU
    # copies), numpy uint64 arithmetic. Honest: digest hex; twin: X_{R-1}
    if honest: A, B, k00 = schedule(K)
    M = len(base); Nt = M * nseg; gsz = 24 * nseg
    Gs = np.arange(Nt, dtype=np.int64); t_, s_ = Gs // nseg, Gs % nseg
    grp = Gs // gsz
    k0, c, Z = k00, bytes(32), 0
    for r in range(R):
        u, al, be = V.seg_params_np(k0, Gs)
        off = (np.asarray(base, np.int64)[t_][:, None] + 5120 * s_[:, None] + UNIT * u.astype(np.int64)[:, None]
               + np.arange(UNIT, dtype=np.int64)[None, :])
        Wb = flat[off]
        if honest:
            per = unit_terms(Wb, u, al, be, A, B)
            S = [0] * NG
            for k in np.unique(grp): S[int(k)] = int(per[grp == k].sum(dtype=np.uint64)) & M64
            Z = sum(S) & M64
            c = V.b3(K, chain_bytes(c, S))
        else:
            Z = xor_fold(Wb)
        if r + 1 < R: k0 = round_seed_py(k00, r + 1, Z)
    return c.hex() if honest else Z

def gather_units(st, G, u):
    # bytes of unit u[i] of segment G[i] (numpy uint8 [n, 128]) by torch gathers; indices checked on the host first
    G = np.asarray(G, np.int64); u = np.asarray(u, np.int64)
    out = np.empty((G.size, UNIT), np.uint8)
    if G.size == 0: return out
    assert G.min() >= 0 and G.max() < st.N and u.min() >= 0 and u.max() < NU
    m, s = G // st.R, G % st.R
    order = np.argsort(m, kind="stable"); bnd = np.searchsorted(m[order], np.arange(st.M + 1))
    ar = np.arange(UNIT, dtype=np.int64)
    for mi in range(st.M):
        sel = order[bnd[mi]:bnd[mi + 1]]
        if sel.size == 0: continue
        flat = st.tab.tensors[mi].view(-1)
        for c0 in range(0, sel.size, 1 << 18):
            sc = sel[c0:c0 + (1 << 18)]
            idx = (s[sc] * st.segb + u[sc] * UNIT)[:, None] + ar[None, :]
            assert idx.min() >= 0 and idx.max() < flat.numel()
            out[sc] = flat[torch.from_numpy(idx).cuda()].cpu().numpy()
    return out

def ref_gather_chain(st, R, K=None, k00=None, honest=True, chunk=1 << 20):
    # second reference for larger tables: torch gathers (host-checked indices) + numpy uint64 arithmetic
    if honest: A, B, k00 = schedule(K)
    k0, c, Z = k00, bytes(32), 0
    for r in range(R):
        S, X = [0] * NG, 0
        for c0 in range(0, st.N, chunk):
            G = np.arange(c0, min(st.N, c0 + chunk), dtype=np.int64)
            u, al, be = V.seg_params_np(k0, G)
            Wb = gather_units(st, G, u)
            if honest:
                t = unit_terms(Wb, u, al, be, A, B); grp = G // st.gsz
                for k in np.unique(grp): S[int(k)] = (S[int(k)] + int(t[grp == k].sum(dtype=np.uint64))) & M64
            else: X = (X + xor_fold(Wb)) & M64
        if honest: Z = sum(S) & M64; c = V.b3(K, chain_bytes(c, S))
        else: Z = X
        if r + 1 < R: k0 = round_seed_py(k00, r + 1, Z)
    return c.hex() if honest else Z

_C1, _C2 = u2s(0xff51afd7ed558ccd), u2s(0xc4ceb9fe1a85ec53)
def _lsr(x, n): return (x >> n) & ((1 << (64 - n)) - 1)
def _mix64_t(x):
    x = x ^ _lsr(x, 33); x = x * _C1; x = x ^ _lsr(x, 33); x = x * _C2; return x ^ _lsr(x, 33)

def _round_t(st, k0, AB, honest, chunk=1 << 21):
    # one full round on the GPU with torch (independent of the kernels): mix64 with wrap-around int64 products (checked
    # against numpy in check), unit gather by advanced indexing on the (rows, 40, 32) int32 view, the 32 x 32-bit
    # products split into 16-bit limbs so that every partial sum is exact in int64. Honest: 16 group sums; twin: sink
    hh = torch.zeros(NG, dtype=torch.int64, device="cuda"); mid = torch.zeros_like(hh); ll = torch.zeros_like(hh)
    xs = 0
    ar16 = torch.arange(16, dtype=torch.int64, device="cuda")
    for mi, t in enumerate(st.tab.tensors):
        f0, R = st.tab.first0[mi], t.shape[0]
        W3 = t.view(torch.int32).view(R, NU, 32)
        for a in range(0, R, chunk):
            b = min(R, a + chunk); n = b - a
            G = torch.arange(f0 + a, f0 + b, dtype=torch.int64, device="cuda")
            h = _mix64_t(torch.bitwise_xor(G * u2s(GOLD), u2s(k0)))
            u = _lsr(h, 32) % NU
            W = W3[a:b][torch.arange(n, device="cuda"), u].to(torch.int64) & M32          # (n, 32) words as u32
            if honest:
                A_t, B_t = AB
                h2 = _mix64_t(torch.bitwise_xor(h, u2s(PICK)))
                al = (h2 & M32)[:, None]; be = _lsr(h2, 32)[:, None]
                p = u[:, None] * 16 + ar16[None, :]
                X = (W[:, 0::2] + A_t[p] + al) & M32
                Y = (W[:, 1::2] + B_t[p] + be) & M32
                Xh, Xl, Yh, Yl = X >> 16, X & 0xFFFF, Y >> 16, Y & 0xFFFF
                grp = torch.div(G, st.gsz, rounding_mode="floor")
                hh.index_add_(0, grp, (Xh * Yh).sum(1)); mid.index_add_(0, grp, (Xh * Yl + Xl * Yh).sum(1))
                ll.index_add_(0, grp, (Xl * Yl).sum(1))
                del X, Y, Xh, Xl, Yh, Yl, p, h2
            else:
                v = W.view(n, 8, 4)
                xs += int((v[:, :, 0] ^ v[:, :, 1] ^ v[:, :, 2] ^ v[:, :, 3]).sum().item())
            del W, h, u, G
    if honest:
        H, Mi, L = hh.tolist(), mid.tolist(), ll.tolist()
        return [((H[k] << 32) + (Mi[k] << 16) + L[k]) & M64 for k in range(NG)]
    return xs & M64

def ref_chain_t(st, R, K=None, k00=None, honest=True):
    if honest:
        A, B, k00 = schedule(K)
        AB = (torch.from_numpy(A.astype(np.int64)).cuda(), torch.from_numpy(B.astype(np.int64)).cuda())
    else: AB = None
    k0, c = k00, bytes(32)
    for r in range(R):
        if honest:
            S = _round_t(st, k0, AB, True); Z = sum(S) & M64; c = V.b3(K, chain_bytes(c, S))
        else: Z = _round_t(st, k0, None, False)
        if r + 1 < R: k0 = round_seed_py(k00, r + 1, Z)
    return c.hex() if honest else Z

_REF = {}
SKIP = "skipped (sanitizer pass)"
def ref_cached(st, R, param, honest):
    # the torch reference, cached per (table, R, key or seed). In the sanitizer pass (pass 1 of the bring-up) chains on
    # tables larger than 100,000 segments are compared only for R <= 2 (the instrumented reference would take minutes);
    # pass 2 runs the same command at full speed and compares every response.
    if os.environ.get("HK_SANITIZE") == "1" and st.N > 100_000 and R > 2: return SKIP
    key = (id(st), R, bytes(param) if honest else int(param), honest)
    if key not in _REF:
        _REF[key] = ref_chain_t(st, R, K=param, honest=True) if honest else ref_chain_t(st, R, k00=param, honest=False)
    return _REF[key]

# ------------------------------------------------------------------------------------------------ entries
class Entry:
    # one timed thing. ptype "key" (32 bytes), "k0" (64-bit seed) or "k0list" (R seeds); mode "event" (CUDA events
    # around the launch call: device time) or "wall" (wall clock of one C++ call: launch, 136-B copy, sync: key-to-host)
    def __init__(self, name, role, ptype, timing_fn, run, ref=None, ucheck=None, info=None, last=None, mode="event", R=0, variant=""):
        self.name, self.role, self.ptype, self.timing_fn, self.run, self.ref, self.ucheck = name, role, ptype, timing_fn, run, ref, ucheck
        self.info, self.last, self.mode, self.R, self.variant = info or {}, last, mode, R, variant

def e_t3(st, label, honest, R, coop):
    v = T3(st, honest=honest, rounds=R, coop=coop)
    ref = (lambda p: ref_cached(st, R, p, honest))
    return Entry(label, "honest" if honest else "twin", "key" if honest else "k0", v.timing_fn, v.run, ref,
                 info=dict(**v.info()), last=v.result, R=R, variant="coop" if coop else "launch"), v

def e_k2h(st, label, v):
    # key-to-host of an honest chain: wall clock of launch_sync (launch(es), one 136-B copy into page-locked memory, sync)
    R = v.rounds; L, h, ptr = ext().launch_sync, v.h, v.hsync.data_ptr()
    rc = [0]
    def timing_fn(params):
        qs = [key_q(K) for K in params]
        def f(j): rc[0] = L(h, *qs[j], ptr)
        return f
    def run(K):
        d, e, c = v.run_sync(key_q(K)); return d, e | (0 if c == 0 else 1 << 16)
    def last():
        hs = v.hsync.numpy(); return hs[0:4].view(np.uint8).tobytes().hex(), (int(hs[WS_ERR - WS_OUT]) & M32) | (0 if rc[0] == 0 else 1 << 16)
    return Entry(label, "honest_k2h", "key", timing_fn, run, lambda K: ref_cached(st, R, K, True),
                 info=dict(**v.info(), path="launch_sync"), last=last, mode="wall", R=R, variant="coop" if v.coop else "launch")

def _units_ok(st, k0, slots, G, y):
    u = V.seg_params_np(k0, G)[0].astype(np.int64)
    want = gather_units(st, G, u)
    got = y.to(torch.int32).cpu().numpy().astype(np.uint8)
    return bool(np.array_equal(got.reshape(want.shape), want)) and bool(torch.isfinite(y).all().item())

def e_r8x(st, label, R, stages=4):
    # R back-to-back launches of ridge8 v1 m = 0 (read-only, cp.async gather; rt_v1's fastest read for 128-B units),
    # each with its own host seed: R one-pass v1_sparse reads, no dependency between them
    r8 = ridge8.Ridge8(st.tab, 0, variant=1, stages=stages)
    L, h = ridge8._ext.launch, r8.h
    def run(ks):
        for k in ks: L(h, core_seed(k))
        torch.cuda.synchronize(); return None, r8.error()
    def timing_fn(params):
        seeds = [[core_seed(k) for k in ks] for ks in params]
        def f(j):
            for s in seeds[j]: L(h, s)
        return f
    def ucheck(ks, dshift=0):
        k0 = ks[-1]
        slots, y = r8.dump(core_seed(k0), dshift)
        return _units_ok(st, k0, slots, slots, y) and r8.error() == 0
    return Entry(label, "readonly", "k0list", timing_fn, run, None, ucheck, info=dict(kernel=r8.name(), **r8.info(), launches=R),
                 last=lambda: (None, r8.error()), R=R, variant="ridge8")

def t3_entries(st, R):
    # every entry has its own launcher (own workspace): the key-to-host entries must not overwrite the device-time
    # entries' digests before the end-of-round check of their last timed sample (bring-up job 4898)
    E = [e_t3(st, f"R{R}_honest_coop", True, R, True)[0], e_t3(st, f"R{R}_honest_launch", True, R, False)[0],
         e_t3(st, f"R{R}_twin_coop", False, R, True)[0], e_t3(st, f"R{R}_twin_launch", False, R, False)[0],
         e_r8x(st, f"R{R}_ridge8_x{R}", R)]
    E += [e_k2h(st, f"R{R}_honest_coop_k2h", T3(st, honest=True, rounds=R, coop=True)),
          e_k2h(st, f"R{R}_honest_launch_k2h", T3(st, honest=True, rounds=R, coop=False))]
    return E

# ------------------------------------------------------------------------------------------------ timing
def gen_params(E, rng, n):
    if E.ptype == "key": return [rng.bytes(32) for _ in range(n)]
    if E.ptype == "k0list": return [[int.from_bytes(rng.bytes(8), "little") for _ in range(E.R)] for _ in range(n)]
    return [int.from_bytes(rng.bytes(8), "little") for _ in range(n)]

def bench(entries, n_round, warmup_ms, rng, nwarm=64, after_round=None):
    # rt_v1's protocol, interleaved per sample: warm-up >= warmup_ms on every entry (fresh params), then per sample j
    # every entry once (order rotated by j), each alone: "event" entries between two CUDA events around the launch call
    # with a sync before and after; "wall" entries by perf_counter around the one C++ call (which itself syncs), after a
    # sync. A fresh key / seed for every sample of every entry. Two rounds (a, b), each with its own warm-up.
    out = {E.name: dict(times=[], rounds=[], params=[]) for E in entries}
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for rnd in ("a", "b"):
        P = {E.name: gen_params(E, rng, n_round + nwarm) for E in entries}
        F = {E.name: E.timing_fn(P[E.name]) for E in entries}
        t0, w = time.perf_counter(), 0
        while (time.perf_counter() - t0) * 1e3 < warmup_ms or w == 0:
            for E in entries: F[E.name](n_round + (w % nwarm))
            torch.cuda.synchronize(); w += 1
        for j in range(n_round):
            k = j % len(entries)
            for E in entries[k:] + entries[:k]:
                if E.mode == "wall":
                    torch.cuda.synchronize(); c0 = time.perf_counter(); F[E.name](j); c1 = time.perf_counter()
                    t = (c1 - c0) * 1e6
                else:
                    e0.record(); F[E.name](j); e1.record(); torch.cuda.synchronize(); t = e0.elapsed_time(e1) * 1e3
                o = out[E.name]; o["times"].append(t); o["rounds"].append(rnd)
        for E in entries:
            out[E.name]["params"].append(P[E.name][n_round - 1])            # the last timed sample of the round
            out[E.name].setdefault("warmups", []).append(w)
        if after_round: after_round(rnd, {E.name: P[E.name][n_round - 1] for E in entries})
        del F
    return out

_NV = {}
def nvml():
    if "h" not in _NV:
        try:
            import pynvml
            pynvml.nvmlInit()
            u = str(torch.cuda.get_device_properties(0).uuid)
            _NV["m"], _NV["h"] = pynvml, pynvml.nvmlDeviceGetHandleByUUID(u if u.startswith("GPU-") else "GPU-" + u)
        except Exception as e:
            say(f"NVML unavailable: {e}"); _NV["h"] = None
    return _NV.get("m"), _NV["h"]

def burst(E, rng, ms=600.0):
    # diagnostic: the entry back to back for ~ms, NVML's SM clock, power and throttle reasons read meanwhile
    m, h = nvml()
    params = gen_params(E, rng, 16); fn = E.timing_fn(params)
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    fn(0); torch.cuda.synchronize()
    t0, n, gpu_ms, reads = time.perf_counter(), 0, 0.0, []
    while (time.perf_counter() - t0) * 1e3 < ms:
        e0.record()
        for _ in range(4): fn(n % 16); n += 1
        e1.record()
        if h is not None and (time.perf_counter() - t0) * 1e3 > ms / 3:
            try:
                reads.append((m.nvmlDeviceGetClockInfo(h, m.NVML_CLOCK_SM), m.nvmlDeviceGetPowerUsage(h) / 1e3,
                              int(m.nvmlDeviceGetCurrentClocksThrottleReasons(h))))
            except Exception: pass
        torch.cuda.synchronize(); gpu_ms += e0.elapsed_time(e1)
    r = dict(calls=n, us_per_call=gpu_ms * 1e3 / max(n, 1))
    if reads:
        r.update(sm_mhz_mean=float(np.mean([x[0] for x in reads])), sm_mhz_min=int(min(x[0] for x in reads)),
                 power_w_mean=float(np.mean([x[1] for x in reads])), power_w_max=float(max(x[1] for x in reads)),
                 throttle_reasons=sorted({x[2] for x in reads}), n_reads=len(reads))
    return r

def jstats(ts):
    a = np.asarray(ts, dtype=np.float64); med = float(np.median(a))
    over = np.nonzero(a > 1.05 * med)[0]
    runs = int(np.sum(np.diff(over) > 1)) + 1 if over.size else 0
    return dict(n=int(a.size), mean=float(a.mean()), sd=float(a.std(ddof=1)), min=float(a.min()), median=med,
                p99=float(np.percentile(a, 99)), p999=float(np.percentile(a, 99.9)), max=float(a.max()),
                above_med_1pct=float((a > 1.01 * med).mean()), above_med_2pct=float((a > 1.02 * med).mean()),
                above_med_5pct=float((a > 1.05 * med).mean()), above_med_10pct=float((a > 1.10 * med).mean()),
                decile_medians=[float(np.median(c)) for c in np.array_split(a, 10)],
                over5_count=int(over.size), over5_runs=runs, over5_positions=[int(x) for x in over[:50]])

def ratio_stats(h, t):
    h, t = np.asarray(h, np.float64), np.asarray(t, np.float64)
    r = h / t
    return dict(median=float(np.median(r)), p99=float(np.percentile(r, 99)), p1=float(np.percentile(r, 1)),
                mean=float(r.mean()), min=float(r.min()), max=float(r.max()), ratio_of_medians=float(np.median(h) / np.median(t)),
                ratio_of_means=float(h.mean() / t.mean()))

_GPU = {}
def log(rec):
    os.makedirs(os.path.dirname(RESULTS), exist_ok=True)
    line = (json.dumps(dict(module="rt_t3", **rec, job=JOB, gpu_uuid=_GPU.get("uuid", ""),
                            time=time.strftime("%Y-%m-%dT%H:%M:%S"))) + "\n").encode()
    fd = os.open(RESULTS, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        fcntl.lockf(fd, fcntl.LOCK_EX)
        v = memoryview(line)
        while v: n = os.write(fd, v); v = v[n:]
    finally:
        fcntl.lockf(fd, fcntl.LOCK_UN); os.close(fd)

def pstr(p):
    if isinstance(p, (bytes, bytearray)): return p.hex()
    if isinstance(p, list): return ",".join(f"{x:016x}" for x in p)
    return f"{p:016x}"

def vstr(x):
    return f"{x:016x}" if isinstance(x, int) else x

def verify(E, param, label, logrec=None):
    got, err = E.run(param)
    ok, ref = err == 0, None
    r0 = time.time()
    if E.ref is not None:
        ref = E.ref(param)
        if ref is not SKIP: ok = ok and got == ref
    rs = time.time() - r0
    if logrec is not None:
        log(dict(kind="verify", **logrec, entry=E.name, param=pstr(param), got=vstr(got), ref=vstr(ref), err=err, match=ok, ref_s=rs))
    say(f"verify {label} {E.name:28s} {pstr(param)[:16]}: {'OK  ' if ok else 'FAIL'} got {str(vstr(got))[:18]} ref {str(vstr(ref))[:18]} err={err}")
    return ok

def last_ok(E, param, label, logrec=None):
    torch.cuda.synchronize()
    got, err = E.last()
    ok = err == 0
    ref = None
    if E.ref is not None:
        ref = E.ref(param)
        if ref is not SKIP: ok = ok and got == ref
    if logrec is not None:
        log(dict(kind="verify_timed", **logrec, entry=E.name, param=pstr(param), got=vstr(got), ref=vstr(ref), err=err, match=ok))
    say(f"last timed {label} {E.name:28s}: {'OK' if ok else 'FAIL'} err={err}")
    return ok

def verify_entries(entries, rng, label, need, logrec=None, nkeys=2, dshift=0):
    # every entry on fresh params; honest coop, launch and both key-to-host entries share keys (one reference per key),
    # both twins share seeds
    keys = [rng.bytes(32) for _ in range(nkeys)]
    k00s = [int.from_bytes(rng.bytes(8), "little") for _ in range(nkeys)]
    for E in entries:
        ps = keys if E.ptype == "key" else k00s if E.ptype == "k0" else gen_params(E, rng, nkeys)
        for p in ps:
            need(verify(E, p, label, logrec), f"{label} {E.name}")
            if E.ucheck:
                u = E.ucheck(p, dshift); need(u, f"{label} {E.name} units")
                if logrec is not None: log(dict(kind="verify_units", **logrec, entry=E.name, param=pstr(p), match=u, dshift=dshift))
        say(f"{label} {E.name}: {E.info}")

# ------------------------------------------------------------------------------------------------ check
SMALL5 = {"gate": (20, 5120), "up": (20, 5120), "down": (4, 25600)}         # 20 segments of 5,120 B per tensor
SHAPES, LAYERS, FILLER_SEED = rt_honest.SHAPES, rt_honest.LAYERS, rt_honest.FILLER_SEED
CHECK_R = (2, 16, 34)                                                        # measure times 16 and 34

def check():
    h0 = module_hash(__file__)
    say(f"BRINGUP rt_t3 hash {h0[:12]}; pinned: " + ", ".join(f"{os.path.basename(p)} {h[:12]}" for p, h in PINS.items()))
    if not V.test_vectors(): print("BRINGUP FAILED (BLAKE3 test vectors)"); raise SystemExit(1)
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(b"rt_t3 check").digest()[:8], "little"))
    fails = []
    def need(ok, what):
        if not ok: fails.append(what); say(f"FAIL {what}")
        return ok
    for _ in range(100):                                            # host helpers
        k0 = int.from_bytes(rng.bytes(8), "little")
        need(V.mix64_py((core_seed(k0) + GOLD) & M64) == k0, "core_seed")
    xs = np.frombuffer(rng.bytes(8 * 4096), dtype=np.int64).copy()   # torch mix64 (wrap-around int64) = numpy mix64
    need(np.array_equal(_mix64_t(torch.from_numpy(xs).cuda()).cpu().numpy().view(np.uint64), V.mix64_np(xs.view(np.uint64))), "mix64 torch")
    ext()
    # ---- small arena: 384 tensors with the real row lengths, 20 segments of 5,120 B per tensor (7,680 segments, 16
    # groups), copied into one allocation (measure's layout); three references: flat bytes on the CPU (numpy), torch on
    # the GPU (limbs), torch gathers + numpy
    ts = rt_honest.make_filler(SMALL5, LAYERS, FILLER_SEED + 17)
    rt_honest.check_tensors(ts, SMALL5, LAYERS)
    flat, base = V.flat_table([t.cpu() for t in ts])
    arena, nb = arena_from(ts)
    del ts; torch.cuda.empty_cache()
    TA = arena_tables(arena, nb)
    assert TA.N == 7680 and TA.ngrp == 16
    for R in (1, 2, 3, 16, 34):                                     # the references agree with each other
        K = rng.bytes(32); k00 = int.from_bytes(rng.bytes(8), "little")
        need(ref_flat_chain(flat, base, 20, R, K=K) == ref_chain_t(TA, R, K=K) == ref_gather_chain(TA, R, K=K), f"ref honest R{R}")
        need(ref_flat_chain(flat, base, 20, R, k00=k00, honest=False) == ref_chain_t(TA, R, k00=k00, honest=False)
             == ref_gather_chain(TA, R, k00=k00, honest=False), f"ref twin R{R}")
    say(f"references agree ({len(fails)} failures so far)")
    drive(TA, rng, "small_arena", 0, need)
    del TA, arena, flat; _REF.clear(); torch.cuda.empty_cache()
    # ---- the first 9 layers at full size in one arena (691,200 segments, 2 groups; persistent grids stride)
    ts = rt_honest.make_filler(SHAPES, 9, FILLER_SEED + 18)
    rt_honest.check_tensors(ts, SHAPES, 9)
    arena, nb = arena_from(ts)
    del ts; torch.cuda.empty_cache()
    TA = arena_tables(arena, nb)
    assert TA.N == 691_200 and TA.ngrp == 2
    K = rng.bytes(32); k00 = int.from_bytes(rng.bytes(8), "little")
    need(ref_gather_chain(TA, 2, K=K) == ref_chain_t(TA, 2, K=K), "full_L9 reference R2")
    need(ref_gather_chain(TA, 2, k00=k00, honest=False) == ref_chain_t(TA, 2, k00=k00, honest=False), "full_L9 twin reference R2")
    drive(TA, rng, "full_L9_arena", 4, need)
    del TA, arena; _REF.clear(); torch.cuda.empty_cache()
    if fails: print(f"BRINGUP FAILED: {len(fails)} failures: {fails[:10]}", flush=True); raise SystemExit(1)
    if module_hash(__file__) != h0: print("BRINGUP ABORTED: source changed during the run"); raise SystemExit(1)
    print("CHECK PASS", flush=True)

def drive(T, rng, tname, dshift, need):
    # every configuration measure() times (R = 16, 34) and R = 2, through the same builders and the same bench()
    for R in CHECK_R:
        entries = t3_entries(T, R)
        verify_entries(entries, rng, f"{tname} R{R}", need, dshift=dshift)
        def hook(rnd, last):
            for E in entries: need(last_ok(E, last[E.name], f"{tname} R{R} round {rnd}"), f"{tname} R{R} {E.name} timed")
        bench(entries, 2, 2.0, rng, nwarm=2, after_round=hook)
        del entries; torch.cuda.empty_cache()

# ------------------------------------------------------------------------------------------------ measure
def measure(a):
    t0 = time.time()
    tag = a.tag or os.path.basename(os.path.normpath(a.codes))
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(f"rt_t3 {tag} {JOB} {time.time()}".encode()).digest()[:8], "little"))
    order, how = rt_honest.codes_files(a.codes, a.index)
    say(f"codes: 384 files from {how}")
    arena, nb = arena_load_codes(order)
    T = arena_tables(arena, nb)
    assert T.N == 9_830_400 and T.M == 1 and T.ngrp == 16 and arena.numel() == 50_331_648_000
    dev = torch.cuda.get_device_properties(0)
    _GPU["uuid"] = str(getattr(dev, "uuid", ""))
    Rs = [int(x) for x in a.rounds.split(",")]
    run = dict(kind="run", tag=tag, data="codes", codes_dir=os.path.abspath(a.codes), codes_source=how,
               manifest_sha256=_sha256(os.path.join(a.codes, "manifest.json")), module_hash=module_hash(__file__),
               pins={os.path.relpath(p, ROT): h for p, h in {**PINS, **PINS2}.items()}, gpu=torch.cuda.get_device_name(0),
               torch=torch.__version__, load_s=time.time() - t0, n_per_round=a.n, rounds=Rs, arena_base=f"{arena.data_ptr():#x}")
    log(run)
    say(f"arena {tag} loaded in {run['load_s']:.0f}s; GPU {run['gpu']} {_GPU['uuid']}; job {JOB}; R = {Rs}")
    pr = dict(tag=tag)
    entries = []
    for R in Rs: entries += t3_entries(T, R)
    for E in entries: log(dict(kind="config", **pr, entry=E.name, role=E.role, R=E.R, variant=E.variant, mode=E.mode, **E.info))
    fails = []
    def need(ok, what):
        if not ok: fails.append(what); say(f"FAIL {what}")
        return ok
    tv = time.time()
    verify_entries(entries, rng, "full", need, pr, nkeys=2, dshift=10)
    say(f"verified in {time.time() - tv:.0f}s")
    if fails: print(f"MEASURE ABORTED: {fails}; nothing timed", flush=True); raise SystemExit(1)
    allok = True
    def hook(rnd, last):
        nonlocal allok
        for E in entries: allok &= last_ok(E, last[E.name], f"round {rnd}", dict(pr, round=rnd))
    tb = time.time()
    res = bench(entries, a.n, 300.0, rng, after_round=hook)
    say(f"timed: {len(entries)} entries x {2 * a.n} samples in {time.time() - tb:.0f}s")
    st = {}
    for E in entries:
        r = res[E.name]; st[E.name] = jstats(r["times"])
        ra = [t for t, x in zip(r["times"], r["rounds"]) if x == "a"]; rb = [t for t, x in zip(r["times"], r["rounds"]) if x == "b"]
        log(dict(kind="samples", **pr, entry=E.name, role=E.role, R=E.R, variant=E.variant, mode=E.mode, times_us=r["times"],
                 rounds=r["rounds"], warmups=r["warmups"]))
        log(dict(kind="summary", **pr, entry=E.name, role=E.role, R=E.R, variant=E.variant, mode=E.mode, kernel=E.info.get("kernel"),
                 **st[E.name], median_a=float(np.median(ra)), median_b=float(np.median(rb))))
    print(f"\n{'entry':28s} {'mode':5s} {'n':>5s} {'mean':>10s} {'sd':>7s} {'min':>10s} {'median':>10s} {'p99':>10s} {'p99.9':>10s} "
          f"{'max':>10s} {'>2%':>6s} {'>5%':>6s}  med a/b", flush=True)
    for E in entries:
        s_ = st[E.name]; r = res[E.name]
        ma = np.median([t for t, x in zip(r["times"], r["rounds"]) if x == "a"]); mb = np.median([t for t, x in zip(r["times"], r["rounds"]) if x == "b"])
        print(f"{E.name:28s} {E.mode:5s} {s_['n']:5d} {s_['mean']:10.2f} {s_['sd']:7.2f} {s_['min']:10.2f} {s_['median']:10.2f} "
              f"{s_['p99']:10.2f} {s_['p999']:10.2f} {s_['max']:10.2f} {s_['above_med_2pct']:6.3f} {s_['above_med_5pct']:6.3f}  {ma:.2f}/{mb:.2f}", flush=True)
    print(flush=True)
    for H in entries:                                               # gaps: honest (device) over every comparator, same R
        if H.role != "honest": continue
        for X in entries:
            if X.R != H.R or X.role not in ("twin", "readonly"): continue
            rs = ratio_stats(res[H.name]["times"], res[X.name]["times"])
            log(dict(kind="ratio", **pr, honest=H.name, other=X.name, other_role=X.role, R=H.R, **rs))
            print(f"ratio {H.name:24s} / {X.name:24s}: per-sample median {rs['median']:.4f} (p1 {rs['p1']:.4f}, p99 {rs['p99']:.4f}); "
                  f"medians {rs['ratio_of_medians']:.4f}", flush=True)
    for E in entries:                                               # back-to-back bursts with NVML readings
        if E.mode != "event": continue
        b = burst(E, rng)
        log(dict(kind="burst", **pr, entry=E.name, role=E.role, R=E.R, **b))
        say(f"burst {E.name:28s} {b.get('us_per_call', 0):10.2f} us/call, SM {b.get('sm_mhz_mean', 0):.0f} MHz "
            f"(min {b.get('sm_mhz_min', 0)}), {b.get('power_w_mean', 0):.0f} W (max {b.get('power_w_max', 0):.0f}), throttle {b.get('throttle_reasons')}")
    for E in entries:                                               # error flags after everything
        e = E.last()[1]
        if e: allok = False; say(f"ERROR FLAG {E.name}: {e}")
    if not allok: print("MEASURE WARNING: an error flag or a timed response was wrong", flush=True); raise SystemExit(1)
    say(f"measure done ({time.time() - t0:.0f}s)")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("check", "measure"))
    ap.add_argument("--codes")
    ap.add_argument("--index")
    ap.add_argument("--tag", default="")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--rounds", default="16,34")
    a = ap.parse_args()
    if a.mode == "check": check()
    else:
        if not a.codes: raise SystemExit("measure: give --codes DIR")
        if a.n < 2: raise SystemExit("measure: --n >= 2")
        measure(a)

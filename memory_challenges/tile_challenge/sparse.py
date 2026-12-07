# sparse.py (rt_v1 in the result rows; release v16): honest kernels and read-only twins of the defender's ("blue") v1
# challenge family, timed on the 128-layer table of declared FP8 codes. Designs (README.md): v1_sparse and v1_bulk,
# mode S, their key-drawn mix (the T2 design), chained rounds, and T1 subsets (key-chosen segments, defined below).
#
# Table: 128 layers x (gate, up, down) uint8 code tensors, one allocation each (gate, up 25600 x 5120; down 5120 x 25600).
# Every kernel reads a "segment view" of each tensor (a free reshape): rows of 5,120 B (v1, chains, subsets, bulk) or
# 2,560 B (mode S). In that view global row g IS the design's segment index G (G = 76800 l + 25600 j + s, resp.
# 153600 l + 51200 j + s), and every row holds NU = 40 units of UNIT = 128 B (resp. 40 sectors of 64 B).
#
# Key schedule (all on the device, in every CTA; K = the 32-byte key, B3 = standard keyed BLAKE3, first 32 bytes):
#   k0 = bytes 0..7 of B3(K, seg label) as LE u64       seg label: "RTv1-seg" (v1, subsets), "RTv2c-seg" (chains),
#                                                                  "RTv2g-seg" (mode S)
#   T  = B3(K, tab label || i as u32 LE), i < ntab        tab label: "RTv1-tab" (ntab 160), "RTv2g-tab" (ntab 80)
#   A[p] = T[2p], B[p] = T[2p+1] (u32 words of the concatenation)
#   per segment G: h = mix64(k0 ^ G*GOLD), u = (h >> 32) mod 40, h2 = mix64(h ^ PICK), alpha = lo32(h2), beta = hi32(h2)
#   word i of the unit (bytes 8i..8i+7; x = low u32, y = high u32), p = (UNIT/8) u + i:
#   term = ((x + A[p] + alpha) mod 2^32) * ((y + B[p] + beta) mod 2^32)  (exact 64-bit product)
#   S_k = sum of terms over segments of layers 8k..8k+7, mod 2^64; R = B3(K, S_0 || ... || S_15)  (128 B, 2 compressions)
# v1_bulk: every word of every segment (p = 0..639, u unused). Chains (README.md): rounds i < k over contiguous
#   ranges [floor(i N / k), floor((i+1) N / k)); k0_0 from "RTv2c-seg", k0_i = mix64(k0_0 ^ mix64(i GOLD ^ Z_{i-1})),
#   Z_i = sum of round i's unit terms mod 2^64; S_k accumulated over all rounds. Two implementations: one launch per
#   round (the seed derived on the device from Z in global memory), or one cooperative persistent launch with a
#   grid-wide arrival counter between rounds (bounded waits: a 2 s %globaltimer budget, then an error flag).
# T1 subsets (defined here; the designs leave it open): S slots, slot i -> segment G_i = (mix64(k0 ^ PICK ^ i PICKM)
#   >> 32) mod N (core.py's subset rule with k0 as its key; with replacement, unsorted), then v1's unit, keys and
#   groups for G_i; k0 and T from "RTv1-seg" / "RTv1-tab".
#
# Kernels (CUDA, this file; own extension built in build/sparse/ next to this file):
#   chal_kernel<UNIT, BM, HONEST, SUBSET>: ridge8's load structure (4 producer warps gather each row's unit with
#     cp.async into a STAGES-deep shared-memory ring, mbarrier full/empty pairs) + 8 consumer warps. Honest consumers fold
#     each unit with the table keys (shared memory) into 16 group sums; the last CTA hashes them. The read-only twin is
#     the same kernel with HONEST = false: same producers (k0 given by the host), consumers XOR-fold each 16-byte vector
#     into a sink (core_ro's sink).
#   bulk_kernel<HONEST, UNR>: core.py's bulk structure (a warp per 5,120-B row, UNR 16-byte loads in flight per lane).
# Existing kernels timed as further read-only twins (sources pinned below): ridge8 v1 m = 0 (128 B units), ridge wsp4m2
# m = 0 (64 B units), core_ro challenge and bulk, core.Challenge (v0's NH). Given the seed s = core_key^-1(k0) they read
# exactly the same units as the v1 kernels for k0 (checked in `check`).
#
# From the repository root (PYTHONPATH=.; one H100 80GB):
#   python memory_challenges/tile_challenge/sparse.py check                 every kernel on small tables against the CPU
#                                                                      reference (optionally first under compute-sanitizer,
#                                                                      with HK_SANITIZE=1)
#   python memory_challenges/tile_challenge/sparse.py measure --stage a..e --codes <POE_DECLARED_DIR>/block256_v1 --tag T
#   python memory_challenges/tile_challenge/sparse.py measure --stage a --filler --tag T
import os, sys, json, time, hashlib, argparse, fcntl, math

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
PINS = {os.path.join(CR, f): _sha256(os.path.join(CR, f)) for f in ("core.py", "core_ro.py", "ridge8.py", "ridge.py", "reads_common.py", "core_b3.py")}

sys.path.insert(0, CR); sys.path.insert(0, HERE)
import numpy as np
import torch
import reads_common as common; import core, core_ro, ridge8, ridge
import verifier as rt_honest                       # loaders (filler, declared codes)
import reference as V                              # the CPU reference of v1_sparse (reference.py)
PINS2 = {os.path.join(HERE, "verifier.py"): _sha256(os.path.join(HERE, "verifier.py")),
         os.path.join(HERE, "reference.py"): _sha256(os.path.join(HERE, "reference.py"))}

BUILD = os.path.join(HERE, "build", "sparse")
for _m in (core, core_ro, ridge8, ridge): _m.BUILD = os.path.join(BUILD, _m.__name__)   # build caches out of read_physics/
RESULTS = os.path.join(HERE, "results", "rt_v1.jsonl")
JOB = os.environ.get("SLURM_JOB_ID", "local")
M64, M32 = (1 << 64) - 1, (1 << 32) - 1
GOLD, PICK, PICKM = core.GOLD, core.PICK, core.PICKM
NU, NG, MAXR = 40, 16, 16
WS_SLOTS, WS_Z, WS_CNT, WS_ARR, WS_K0, WS_OUT, WS_ERR, WS_SINK, WS_T, WS_SIZE = 0, 256, 512, 528, 544, 560, 576, 592, 640, 1536
LABELS = {"v1": (b"RTv1-seg", b"RTv1-tab", 160), "chain": (b"RTv2c-seg", b"RTv1-tab", 160),
          "modeS": (b"RTv2g-seg", b"RTv2g-tab", 80)}

CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <vector>
#include <chrono>
typedef unsigned long long u64; typedef unsigned int u32;
#define GOLD 0x9E3779B97F4A7C15ULL
#define PICK 0xD6E8FEB86659FD93ULL
#define PICKM 0xA0761D6478BD642FULL
#define NG 16
#define MAXR 16
#define NU 40u
#define F_CHUNK_START 1u
#define F_CHUNK_END 2u
#define F_ROOT 8u
#define F_KEYED 16u
#define WAIT_NS 2000000000ull
#define WS_SLOTS 0
#define WS_Z 256
#define WS_CNT 512
#define WS_ARR 528
#define WS_K0 544
#define WS_OUT 560
#define WS_ERR 576
#define WS_SINK 592
#define WS_T 640
struct Mat { u64 base; u32 rb; u32 first; };
struct KP {
  const Mat* tab; const u32* first; const u32* gfirst; u64* ws;
  int M, ngrp, stages, pad0;
  u32 N, nslots, nrounds, rbeg, rend, ntab, seglen, tablen, tabipos, win;   // win: T1 window (segments), 0 = off
  u32 kw[8]; u32 segm[16]; u32 tabm[16];
  u64 k0tw[MAXR];
  u32 diag, gdiv;      // diag: diagnostic switches (timing only; the digest is then wrong): 1 no table, 2 no multiply
                       // gdiv: segments per group (24 R), for the subsets' group = min(G / gdiv, ngrp - 1)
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
// k0: bytes 0..7 of B3(K, seg label) (one block, one chunk, root)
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
// R = B3(K, S_0 || ... || S_15): one chunk of two 64-byte blocks
__device__ __forceinline__ void response_hash(const KP& p, const u64 (&S)[NG], u32* out) {
  u32 m[16], cv[8];
  #pragma unroll
  for (int k = 0; k < 8; k++) cv[k] = p.kw[k];
  #pragma unroll
  for (int k = 0; k < 8; k++) { m[2 * k] = (u32)S[k]; m[2 * k + 1] = (u32)(S[k] >> 32); }
  b3_compress(m, cv, 0ull, 64u, F_KEYED | F_CHUNK_START);
  #pragma unroll
  for (int k = 0; k < 8; k++) { m[2 * k] = (u32)S[8 + k]; m[2 * k + 1] = (u32)(S[8 + k] >> 32); }
  b3_compress(m, cv, 0ull, 64u, F_KEYED | F_CHUNK_END | F_ROOT);
  #pragma unroll
  for (int k = 0; k < 8; k++) out[k] = cv[k];
}
__device__ __forceinline__ u64 round_seed(u64 k00, u32 i, u64 z) { return mix64(k00 ^ mix64(((u64)i * GOLD) ^ z)); }
#define WSALT 0xC6A4A7935BD1E995ULL
// T1 window: start = (mix64(k0 ^ WSALT) >> 32) mod (N - win + 1); the window is [start, start + win) of G
__device__ __forceinline__ u32 wstart(u64 k0, u32 N, u32 win) { return (u32)(mix64(k0 ^ WSALT) >> 32) % (N - win + 1u); }
__device__ __forceinline__ u32 rstart(u32 n, u32 k, u32 i) { return (u32)(((u64)n * (u64)i) / (u64)k); }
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
__device__ __forceinline__ uint4 lds16(u32 a) {
  uint4 r; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a) : "memory");
  return r;
}
__device__ __forceinline__ uint4 ldg16nc(const void* p) {
  uint4 r; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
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
// grid-wide wait for the arrival counter (cooperative launch only): lane 0 polls with a 2 s budget; on timeout
// err |= 8 and false (never traps). Returns, warp-uniformly, the round sum Z read after the acquire.
__device__ __forceinline__ bool grid_wait(const u32* cnt, u32 target, const u64* z, u64& zv, u32* err) {
  u32 ok = 1; u64 zz = 0;
  if ((threadIdx.x & 31u) == 0) {
    const u64 t0 = gtimer();
    while (ld_acq(cnt) < target) {
      if (gtimer() - t0 > WAIT_NS) { atomicOr(err, 8u); ok = 0; break; }
      __nanosleep(64);
    }
    if (ok && z) zz = ld_acq64(z);
  }
  ok = __shfl_sync(0xffffffffu, ok, 0); zz = __shfl_sync(0xffffffffu, zz, 0);
  zv = zz;
  return ok != 0;
}
__device__ __forceinline__ u32 swz(u32 c, u32 r, int unit) { return unit == 128 ? (c ^ (r & 7u)) : (c ^ ((r >> 1) & 3u)); }

// ------------------------------------------------------------------------------------------- sparse challenge kernel
// CTA = 8 consumer warps (0..7) + 4 producer warps (8..11). Shared memory: ring [stages][BM rows][UNIT B] | key table
// [NU UNIT B] | mbarriers full[stages], empty[stages] | sacc[NG] u64 | misc[8] u64 (k0, k00, zacc, next seed, stop) |
// (honest) acc_sh. Producers are identical in the honest kernel and its twin (ridge8's gather: one lane per row
// computes the offset, 8 or 4 lanes copy the unit, one cp.async arrive per thread). Consumers load their rows of the
// stage, release it (empty arrive), and only then compute the row keys and the fold, so no honest work delays a stage.
// PRE (honest only): k0 and the key table come from the workspace (written by prologue_kernel) and the response hash
// is left to epilogue_kernel, so this kernel contains no BLAKE3 code. Honest consumers keep a running sum per lane and,
// when the row's group changes, add it to the lane's own slot acc_sh[warp][group][lane] (32 KB, plain shared loads and
// stores, no atomics: 64-bit shared atomics are CAS loops on sm_90, and 256 lanes changing group together serialise).
template <int UNIT, int BM, bool HONEST, bool SUBSET, bool PRE>
__global__ void __launch_bounds__(384, 2) chal_kernel(const KP p) {
  constexpr int NPW = 4, LPR = UNIT / 16, RPJ = 32 / LPR, RPW = BM / 32 / NPW, RPWC = BM / 8, NPASS = RPWC / RPJ;
  static_assert(UNIT == 64 || UNIT == 128, "unit");
  static_assert(RPW >= 1 && RPW * 32 * NPW == BM && NPASS >= 1 && NPASS * RPJ == RPWC && RPWC <= 32, "tile");
  constexpr u32 SB = BM * UNIT;                                 // ring bytes per stage
  extern __shared__ __align__(1024) unsigned char smem[];
  const u32 sbase = (u32)__cvta_generic_to_shared(smem);
  const u32 stages = (u32)p.stages;
  const u32 offT = stages * SB;                                  // key table offset
  const u32 bbase = sbase + offT + NU * UNIT;                    // full[s] at bbase + 8 s, empty[s] at bbase + 8 (stages + s)
  u64* sacc = (u64*)(smem + offT + NU * UNIT + 16u * stages);
  u64* misc = sacc + NG;                 // [0] k0 (this launch's first round), [1] k00, [2] zacc, [3] next seed, [4] stop; 8 slots
  u64* acc_sh = misc + 8;                // honest only: [8 warps][NG groups][32 lanes]
  u64* ws = p.ws;
  u32* err = (u32*)(ws + WS_ERR);
  u32* cnt = (u32*)(ws + WS_CNT);
  u32* arr = (u32*)(ws + WS_ARR);
  const u32 tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;

  if (warp == 8) {                                   // ---- first producer warp: barriers and this launch's seed
    if (lane == 0) {
      for (u32 s = 0; s < stages; s++) { mbar_init(bbase + 8u * s, 32u * NPW); mbar_init(bbase + 8u * (stages + s), 8u); }
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    u64 k0, k00;
    if (HONEST) {
      if (PRE || p.rbeg > 0) {                         // k00 from the prologue or round 0; later rounds: Z from global
        k00 = __ldcg(ws + WS_K0);
        k0 = p.rbeg == 0 ? k00 : round_seed(k00, p.rbeg, __ldcg(ws + WS_Z + 16u * (p.rbeg - 1u)));
      } else {
        if constexpr (!PRE) { k0 = (p.diag & 4u) ? p.k0tw[0] : seg_seed(p); k00 = k0; } else { k0 = 0; k00 = 0; }
        if (blockIdx.x == 0 && lane == 0 && p.nrounds > 1) ws[WS_K0] = k0;      // for the later rounds' launches
      }
    } else { k0 = p.k0tw[p.rbeg]; k00 = 0; }
    if (lane == 0) { misc[0] = k0; misc[1] = k00; }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
  if (warp >= 8) bar_sync(2, 32 * NPW);              // producers: barriers initialised, seed in shared memory
  else {                                             // consumers: key table, accumulators
    if (HONEST) {
      u32* tsm = (u32*)(smem + offT);
      if (!PRE && p.rbeg == 0) {
        for (u32 i = tid; i < p.ntab; i += 256u) {
          if (p.diag & 8u) {
            #pragma unroll
            for (int k = 0; k < 8; k++) tsm[8u * i + k] = 0u;
          } else if constexpr (!PRE) tab_entry(p, i, tsm + 8u * i);
          if (blockIdx.x == 0 && p.nrounds > 1) {
            #pragma unroll
            for (int k = 0; k < 8; k++) ((u32*)(ws + WS_T))[8u * i + k] = tsm[8u * i + k];
          }
        }
      } else {
        for (u32 q = tid; q < 8u * p.ntab; q += 256u) tsm[q] = __ldcg((const u32*)(ws + WS_T) + q);
      }
    }
    if (tid < NG) sacc[tid] = 0ull;
    if (tid == NG) misc[2] = 0ull;
    if (HONEST) for (u32 i = tid; i < 8u * NG * 32u; i += 256u) acc_sh[i] = 0ull;
  }
  if (warp >= 8) bar_arrive(3, 384); else bar_sync(3, 384);   // consumers wait for the seed and barrier init

  if (warp >= 8) {                                   // ---------------- producer warps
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
      u32 s0 = SUBSET ? 0u : rstart(p.nslots, p.nrounds, r), s1 = SUBSET ? p.nslots : rstart(p.nslots, p.nrounds, r + 1);
      if (!SUBSET && p.win) { s0 = wstart(k0, p.N, p.win); s1 = s0 + p.win; }
      const u32 ntiles = (s1 - s0 + BM - 1) / BM;
      for (u32 tile = blockIdx.x; tile < ntiles; tile += gridDim.x, it++) {
        if (stop) continue;
        const u32 s = it % stages, kph = it / stages;
        if (!mbar_wait(bbase + 8u * (stages + s), (kph & 1u) ^ 1u, err)) { stop = true; continue; }
        const u32 sb = sbase + s * SB;
        const u32 g0 = s0 + tile * BM;
        if (!SUBSET) { if (m < 0 || g0 >= mn || g0 < mf) setmat(g0); }
        const bool tile_in = !SUBSET && (g0 + BM - 1 < mn) && (g0 >= mf);
        u64 src[RPW];
        #pragma unroll
        for (int i = 0; i < RPW; i++) {
          const u32 rd = pw + NPW * i;
          const u32 slot = g0 + rd * 32u + lane;
          src[i] = 0;
          if (slot < s1) {
            const u32 g = SUBSET ? ((u32)(mix64(k0 ^ PICK ^ ((u64)slot * PICKM)) >> 32) % p.N) : slot;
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
            if (sl) cp16(sb + r * UNIT + swz(c, r, UNIT) * 16u, (const void*)(sl + 16u * c), pol);
          }
        }
        cp_mbar_arrive(bbase + 8u * s);                // this thread's cp.async completions
      }
    }
    asm volatile("cp.async.wait_all;\n" ::: "memory");
    return;
  }
  // ---------------- consumer warps 0..7: warp w takes rows [RPWC w, RPWC (w + 1)) of each tile
  const u32 wbase = warp * RPWC;
  u64 k0 = misc[0];
  const u64 k00 = misc[1];
  u64 acc = 0, zr = 0, csum = 0;
  int curg = 0, gkc = 0; u32 glo = 1, ghi = 0;      // running group sum; this lane's cached group interval
  u32 uu = 0, al = 0, be = 0, gk = 0;                // this lane's row keys (kept across iterations, see below)
  const unsigned char* tsm8 = smem + offT;
  u32 gmask = 0;                                     // groups this lane has flushed into (for the final reduction)
  auto flush = [&](int ng) {                         // this lane's running sum -> its own slot of its group (no atomics)
    acc_sh[(warp * NG + (u32)curg) * 32u + lane] += acc;
    gmask |= 1u << curg;
    zr += acc; acc = 0; curg = ng;
  };
  bool stop = false;
  u32 it = 0;
  for (u32 r = p.rbeg; r < p.rend; r++) {
    u32 s0 = SUBSET ? 0u : rstart(p.nslots, p.nrounds, r), s1 = SUBSET ? p.nslots : rstart(p.nslots, p.nrounds, r + 1);
    if (!SUBSET && p.win) { s0 = wstart(k0, p.N, p.win); s1 = s0 + p.win; }
    const u32 ntiles = (s1 - s0 + BM - 1) / BM;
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
        vq[q] = (s0 + tile * BM + rw < s1) ? 1u : 0u;
        d[q] = vq[q] ? *(const uint4*)(stg + rw * UNIT + swz(c, rw, UNIT) * 16u) : make_uint4(0, 0, 0, 0);
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(bbase + 8u * (stages + s));     // stage s is free: everything below is off its path
      // row keys, one row per lane. RPWC = 32: every lane a row of this tile. RPWC = 16: on even iterations lanes 0..15
      // take this tile's rows and lanes 16..31 the rows of this CTA's next tile (tile + gridDim, same slots relative to
      // it), which the odd iteration then reads from lanes 16..31 without recomputing
      const bool ahead = (RPWC == 16) && (jt & 1u);
      if (HONEST && !ahead) {
        const u32 slot = s0 + (tile + ((RPWC == 16 && lane >= 16u) ? gridDim.x : 0u)) * BM + wbase + (lane % (u32)RPWC);
        uu = 0; al = 0; be = 0; gk = 0;
        if (slot < s1) {
          const u32 g = SUBSET ? ((u32)(mix64(k0 ^ PICK ^ ((u64)slot * PICKM)) >> 32) % p.N) : slot;
          const u64 h = mix64(k0 ^ ((u64)g * GOLD));
          uu = (u32)(h >> 32) % NU;
          const u64 h2 = mix64(h ^ PICK);
          al = (u32)h2; be = (u32)(h2 >> 32);
          if constexpr (SUBSET) gk = min(g / p.gdiv, (u32)(p.ngrp - 1));   // random rows: no cache
          else {
            if (g < glo || g >= ghi) { gkc = group_of(p.gfirst, p.ngrp, g); glo = __ldg(p.gfirst + gkc); ghi = __ldg(p.gfirst + gkc + 1); }
            gk = (u32)gkc;
          }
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
            const uint4 t = (p.diag & 1u) ? make_uint4(0u, 0u, 0u, 0u) : *(const uint4*)(tsm8 + uq * UNIT + c * 16u);
            const u64 term = (p.diag & 2u)
                ? (u64)(((d[q].x + t.x + aq) ^ (d[q].y + t.y + bq)) + ((d[q].z + t.z + aq) ^ (d[q].w + t.w + bq)))
                : (u64)(d[q].x + t.x + aq) * (u64)(d[q].y + t.y + bq) + (u64)(d[q].z + t.z + aq) * (u64)(d[q].w + t.w + bq);
            if (gq != curg) flush(gq);
            acc += term;
          }
        } else if (vq[q]) csum += (u64)(d[q].x ^ d[q].y ^ d[q].z ^ d[q].w);
      }
    }
    // ---- end of round r
    const bool more = (r + 1 < p.rend);
    if (HONEST) {
      flush(curg);
      if (p.nrounds > 1) {                             // this round's sum Z: one warp reduction, one atomic per warp
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) zr += __shfl_xor_sync(0xffffffffu, zr, o);
        if (lane == 0) atomicAdd((unsigned long long*)&misc[2], (unsigned long long)zr);
      }
      zr = 0;
    }
    if ((HONEST && p.nrounds > 1) || more) {
      bar_sync(1, 256);
      if (warp == 0) {
        if (lane == 0) {
          if (HONEST && p.nrounds > 1) { atomicAdd((unsigned long long*)(ws + WS_Z + 16u * r), (unsigned long long)misc[2]); misc[2] = 0ull; }
          if (more) { __threadfence(); atomicAdd(arr, 1u); }
        }
        if (more) {                                    // only consumer warp 0 polls the grid-wide arrival counter
          u64 z = 0;
          const bool ok = !stop && grid_wait(arr, (r + 1 - p.rbeg) * gridDim.x, HONEST ? (ws + WS_Z + 16u * r) : nullptr, z, err);
          if (lane == 0) { misc[3] = HONEST ? round_seed(k00, r + 1, z) : p.k0tw[r + 1]; misc[4] = ok ? 0ull : 1ull; }
        }
      }
      if (more) {
        bar_sync(1, 256);
        k0 = misc[3]; if (misc[4]) stop = true;
        bar_arrive(4, 384);                            // release the producers into round r + 1
      }
    }
  }
  // ---- end of launch: CTA sums -> global slots; the last CTA of the last round hashes and resets
  if (HONEST) {                                      // private group sums -> sacc: one warp reduction per group
    u32 wm = __reduce_or_sync(0xffffffffu, gmask);   // only the groups some lane of this warp touched
    while (wm) {
      const int g = __ffs(wm) - 1; wm &= wm - 1u;
      u64 v = acc_sh[(warp * NG + (u32)g) * 32u + lane];
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0 && v) atomicAdd((unsigned long long*)&sacc[g], (unsigned long long)v);
    }
  } else {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) csum += __shfl_xor_sync(0xffffffffu, csum, o);
    if (lane == 0) atomicAdd((unsigned long long*)&sacc[0], (unsigned long long)csum);
  }
  bar_sync(1, 256);
  if (tid < NG) { const u64 v = sacc[tid]; if (v) atomicAdd((unsigned long long*)(ws + WS_SLOTS + 16u * tid), (unsigned long long)v); }
  __threadfence();
  bar_sync(1, 256);
  if (tid == 0) {
    const u32 t = atomicAdd(cnt, 1u);
    if (t == gridDim.x - 1) {
      __threadfence();
      if (p.rend == p.nrounds && !(HONEST && PRE)) {  // (PRE: epilogue_kernel hashes and resets)
        if (HONEST) {
          if constexpr (!PRE) {
            u64 S[NG];
            #pragma unroll
            for (int k = 0; k < NG; k++) S[k] = atomicExch((unsigned long long*)(ws + WS_SLOTS + 16 * k), 0ull);
            if (p.diag & 16u) { for (int k = 0; k < 8; k++) ((u32*)(ws + WS_OUT))[k] = (u32)S[k]; }
            else response_hash(p, S, (u32*)(ws + WS_OUT));
          }
        } else {
          ws[WS_SINK] = atomicExch((unsigned long long*)(ws + WS_SLOTS), 0ull);
        }
        for (u32 i = 0; i < p.nrounds && i < MAXR; i++) atomicExch((unsigned long long*)(ws + WS_Z + 16u * i), 0ull);
        atomicExch(arr, 0u);
      }
      atomicExch(cnt, 0u);
      __threadfence();
    }
  }
}

// prologue (PRE): one CTA of 192 threads; thread i < ntab writes table entry i to ws[WS_T], warp 5 writes k0 to ws[WS_K0]
__global__ void __launch_bounds__(192) prologue_kernel(const KP p) {
  const u32 tid = threadIdx.x;
  if (tid < p.ntab) tab_entry(p, tid, (u32*)(p.ws + WS_T) + 8u * tid);
  if ((tid >> 5) == 5) { const u64 k = seg_seed(p); if ((tid & 31u) == 0) p.ws[WS_K0] = k; }
}
// epilogue (PRE): one warp; lane 0 takes the 16 group sums (resetting them), hashes, writes the digest, resets Z, arrivals
__global__ void __launch_bounds__(32) epilogue_kernel(const KP p) {
  if (threadIdx.x != 0) return;
  u64* ws = p.ws;
  u64 S[NG];
  #pragma unroll
  for (int k = 0; k < NG; k++) { S[k] = ws[WS_SLOTS + 16 * k]; ws[WS_SLOTS + 16 * k] = 0ull; }
  response_hash(p, S, (u32*)(ws + WS_OUT));
  for (u32 i = 0; i < p.nrounds && i < MAXR; i++) ws[WS_Z + 16u * i] = 0ull;
  *(u32*)(ws + WS_ARR) = 0u;
}

// ------------------------------------------------------------------------------------------------- bulk kernel
// every word of every 5,120-byte row (core.py's bulk structure: warps stride over rows, UNR 16-byte loads in flight
// per lane). Honest: v1_bulk's fold with the key table; twin: core_ro's XOR sink.
template <bool HONEST, int UNR>
__global__ void __launch_bounds__(256, 4) bulk_kernel(const KP p) {
  __shared__ __align__(16) u32 tsm[NU * 32];
  __shared__ u64 sacc[NG];
  __shared__ u64 k0s;
  u64* ws = p.ws;
  u32* err = (u32*)(ws + WS_ERR);
  u32* cnt = (u32*)(ws + WS_CNT);
  const u32 tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
  if (HONEST) {
    for (u32 i = tid; i < p.ntab; i += blockDim.x) tab_entry(p, i, tsm + 8u * i);
    if (warp == 5) { const u64 k = seg_seed(p); if (lane == 0) k0s = k; }
  }
  if (tid < NG) sacc[tid] = 0ull;
  __syncthreads();
  const u64 k0 = HONEST ? k0s : 0ull;
  const u32 gw = (blockIdx.x * blockDim.x + tid) >> 5, nw = (gridDim.x * blockDim.x) >> 5;
  u64 acc = 0; int curg = 0, gkc = 0; u32 glo = 1, ghi = 0;
  int m = -1; u32 mf = 0, mn = 0, mrb = 0; u64 mb = 0;
  for (u32 g = gw; g < p.N; g += nw) {
    if (m < 0 || g >= mn || g < mf) {
      m = find_mat(p.first, p.M, g);
      const Mat t = p.tab[m]; mb = t.base; mrb = t.rb; mf = t.first; mn = __ldg(p.first + m + 1);
    }
    if ((m < 0) | (m >= p.M) | (g < mf) | (g >= mn) | (mf != __ldg(p.first + m)) | (mrb != NU * 128u)) { atomicOr(err, 2u); continue; }
    u32 al = 0, be = 0; int gk = 0;
    if (HONEST) {
      const u64 h2 = mix64(mix64(k0 ^ ((u64)g * GOLD)) ^ PICK);
      al = (u32)h2; be = (u32)(h2 >> 32);
      if (g < glo || g >= ghi) { gkc = group_of(p.gfirst, p.ngrp, g); glo = __ldg(p.gfirst + gkc); ghi = __ldg(p.gfirst + gkc + 1); }
      gk = gkc;
    }
    const uint4* pp = (const uint4*)(mb + (u64)(g - mf) * mrb);
    const u32 n16 = mrb >> 4;                          // 320
    u64 rs = 0;
    for (u32 i = lane; i < n16; i += 32u * UNR) {
      uint4 v[UNR];
      #pragma unroll
      for (int k = 0; k < UNR; k++) { const u32 idx = i + 32u * k; v[k] = idx < n16 ? ldg16nc(pp + idx) : make_uint4(0, 0, 0, 0); }
      #pragma unroll
      for (int k = 0; k < UNR; k++) {
        const u32 idx = i + 32u * k;
        if (idx < n16) {
          if (HONEST) {
            const uint4 t = *(const uint4*)(tsm + 4u * idx);
            rs += (u64)(v[k].x + t.x + al) * (u64)(v[k].y + t.y + be) + (u64)(v[k].z + t.z + al) * (u64)(v[k].w + t.w + be);
          } else rs += (u64)(v[k].x ^ v[k].y ^ v[k].z ^ v[k].w);
        }
      }
    }
    if (HONEST && gk != curg) {                      // warp-uniform (all lanes share the row): one atomic per warp
      u64 v = acc;
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) atomicAdd((unsigned long long*)&sacc[curg], (unsigned long long)v);
      acc = 0; curg = gk;
    }
    acc += rs;
  }
  if (HONEST) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) atomicAdd((unsigned long long*)&sacc[curg], (unsigned long long)acc);
  } else {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) atomicAdd((unsigned long long*)&sacc[0], (unsigned long long)acc);
  }
  __syncthreads();
  if (tid < NG) { const u64 v = sacc[tid]; if (v) atomicAdd((unsigned long long*)(ws + WS_SLOTS + 16u * tid), (unsigned long long)v); }
  __threadfence();
  __syncthreads();
  if (tid == 0) {
    const u32 t = atomicAdd(cnt, 1u);
    if (t == gridDim.x - 1) {
      __threadfence();
      if (HONEST) {
        u64 S[NG];
        #pragma unroll
        for (int k = 0; k < NG; k++) S[k] = atomicExch((unsigned long long*)(ws + WS_SLOTS + 16 * k), 0ull);
        response_hash(p, S, (u32*)(ws + WS_OUT));
      } else ws[WS_SINK] = atomicExch((unsigned long long*)(ws + WS_SLOTS), 0ull);
      atomicExch(cnt, 0u);
      __threadfence();
    }
  }
}

typedef void (*KFn)(const KP);
struct Cfg { KFn fn; KP p; int grid, block, smem; bool coop, pre; };
static std::vector<Cfg> cfgs;

template <int UNIT, int BM> KFn pick_c(bool honest, bool subset, bool pre) {
  if (honest && pre) return subset ? chal_kernel<UNIT, BM, true, true, true> : chal_kernel<UNIT, BM, true, false, true>;
  if (honest) return subset ? chal_kernel<UNIT, BM, true, true, false> : chal_kernel<UNIT, BM, true, false, false>;
  return subset ? chal_kernel<UNIT, BM, false, true, false> : chal_kernel<UNIT, BM, false, false, false>;
}

// kind 0: sparse (unit, bm, honest, subset, stages); kind 1: bulk (honest, unr). vec: [kw-free message templates]
//   seg words 0..15, seglen, tab words 0..15, tablen, tabipos (34 entries)
int64_t make_cfg(int64_t kind, int64_t unit, int64_t bm, int64_t honest, int64_t subset, int64_t stages, int64_t unr,
                 int64_t tab, int64_t first, int64_t gfirst, int64_t M, int64_t ngrp, int64_t N, int64_t nslots,
                 int64_t nrounds, int64_t coop, int64_t ntab, int64_t ws, int64_t grid_max, std::vector<int64_t> msg,
                 int64_t pre, int64_t diag, int64_t gdiv, int64_t win) {
  TORCH_CHECK(!pre || (honest && kind == 0), "rt_v1: pre only for honest sparse kernels");
  TORCH_CHECK(diag >= 0 && diag < 32 && (diag == 0 || (honest && kind == 0)), "rt_v1: diag");
  TORCH_CHECK(gdiv >= 1 && gdiv < (1ll << 31), "rt_v1: gdiv");
  TORCH_CHECK(win == 0 || (kind == 0 && !subset && nrounds == 1 && !coop && win >= 1 && win <= N && nslots == win), "rt_v1: window");
  TORCH_CHECK(msg.size() == 35, "rt_v1: message template size");
  TORCH_CHECK(M >= 1 && ngrp >= 1 && ngrp <= NG && N >= 1 && N < (1ll << 31) && nslots >= 1 && nslots < (1ll << 31), "rt_v1: sizes");
  TORCH_CHECK(nrounds >= 1 && nrounds <= MAXR && (!subset || nrounds == 1) && (!coop || nrounds > 1), "rt_v1: rounds");
  TORCH_CHECK(ntab >= 1 && ntab * 32 == (int64_t)NU * (kind == 0 ? unit : 128) && ntab <= 160, "rt_v1: ntab");
  TORCH_CHECK(msg[16] >= 0 && msg[16] <= 64 && msg[33] >= 4 && msg[33] <= 64 && msg[34] >= 0 && msg[34] + 4 <= msg[33], "rt_v1: message lengths");
  KFn fn = nullptr; int block = 256, smem = 0;
  if (kind == 0) {
    if (unit == 128 && bm == 128) fn = pick_c<128, 128>(honest, subset, pre);
    else if (unit == 64 && bm == 256) fn = pick_c<64, 256>(honest, subset, pre);
    TORCH_CHECK(stages >= 2 && stages <= 8, "rt_v1: stages");
    block = 384;
    smem = (int)(stages * bm * unit + NU * unit + 16 * stages + 8 * (NG + 8) + (honest ? 8 * 8 * NG * 32 : 0));
  } else {
    TORCH_CHECK(!coop && nrounds == 1 && !subset, "rt_v1: bulk is one round");
    if (unr == 4) fn = honest ? bulk_kernel<true, 4> : bulk_kernel<false, 4>;
    else if (unr == 2) fn = honest ? bulk_kernel<true, 2> : bulk_kernel<false, 2>;
    block = 256; smem = 0;
  }
  TORCH_CHECK(fn != nullptr, "rt_v1: no kernel for this configuration");
  TORCH_CHECK(smem <= 227 * 1024, "rt_v1: shared memory");
  if (smem > 48 * 1024) {      // the attribute is per function: only ever raise it (configurations share functions)
    cudaFuncAttributes fa; TORCH_CHECK(cudaFuncGetAttributes(&fa, (const void*)fn) == cudaSuccess, "rt_v1: attributes");
    if (smem > fa.maxDynamicSharedSizeBytes)
      TORCH_CHECK(cudaFuncSetAttribute((const void*)fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess, "rt_v1: smem attribute");
  }
  int nb = 0; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, (const void*)fn, block, smem);
  TORCH_CHECK(nb >= 1, "rt_v1: zero occupancy");
  int dev; cudaGetDevice(&dev); cudaDeviceProp pr; cudaGetDeviceProperties(&pr, dev);
  int64_t grid;
  if (kind == 0) {
    // grid <= the tile count of every round: every CTA has >= 1 tile in each round (the cooperative round boundary
    // relies on it, see the notes), and never more CTAs than 2 per SM
    int64_t ntmin = 1ll << 40;
    for (int64_t r = 0; r < nrounds; r++) {
      const int64_t a = nslots * r / nrounds, b = nslots * (r + 1) / nrounds;
      ntmin = std::min<int64_t>(ntmin, (b - a + bm - 1) / bm);
    }
    TORCH_CHECK(ntmin >= 1, "rt_v1: a round without tiles");
    grid = std::min<int64_t>(ntmin, (int64_t)std::min(nb, 2) * pr.multiProcessorCount);
  } else grid = (int64_t)nb * pr.multiProcessorCount;
  if (grid_max > 0) grid = std::min<int64_t>(grid, grid_max);
  TORCH_CHECK(grid >= 1 && grid < (1ll << 31), "rt_v1: grid");
  if (coop) TORCH_CHECK(grid <= (int64_t)nb * pr.multiProcessorCount, "rt_v1: cooperative grid larger than co-resident capacity");
  KP p{};
  p.tab = (const Mat*)tab; p.first = (const u32*)first; p.gfirst = (const u32*)gfirst; p.ws = (u64*)ws;
  p.M = (int)M; p.ngrp = (int)ngrp; p.stages = (int)stages; p.N = (u32)N; p.nslots = (u32)nslots; p.nrounds = (u32)nrounds;
  p.rbeg = 0; p.rend = 1; p.ntab = (u32)ntab;
  for (int i = 0; i < 16; i++) p.segm[i] = (u32)msg[i];
  p.seglen = (u32)msg[16];
  for (int i = 0; i < 16; i++) p.tabm[i] = (u32)msg[17 + i];
  p.tablen = (u32)msg[33]; p.tabipos = (u32)msg[34]; p.diag = (u32)diag; p.gdiv = (u32)gdiv; p.win = (u32)win;
  cfgs.push_back(Cfg{fn, p, (int)grid, block, smem, coop != 0, pre != 0});
  return (int64_t)cfgs.size() - 1;
}

static void go(Cfg& c, KP& p) {
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  if (c.pre) prologue_kernel<<<1, 192, 0, st>>>(p);
  if (c.coop) {
    p.rbeg = 0; p.rend = p.nrounds;
    void* args[] = {(void*)&p};
    const cudaError_t e = cudaLaunchCooperativeKernel((const void*)c.fn, dim3(c.grid), dim3(c.block), args, (size_t)c.smem, st);
    TORCH_CHECK(e == cudaSuccess, "rt_v1: cooperative launch failed: ", cudaGetErrorString(e));
  } else {
    for (u32 r = 0; r < p.nrounds; r++) { p.rbeg = r; p.rend = r + 1; c.fn<<<c.grid, c.block, c.smem, st>>>(p); }
  }
  if (c.pre) { p.rbeg = 0; p.rend = p.nrounds; epilogue_kernel<<<1, 32, 0, st>>>(p); }
}
// honest: the key (32 bytes as 4 little-endian int64)
void launch(int64_t h, int64_t q0, int64_t q1, int64_t q2, int64_t q3) {
  Cfg& c = cfgs[h]; KP p = c.p;
  const u64 q[4] = {(u64)q0, (u64)q1, (u64)q2, (u64)q3};
  for (int i = 0; i < 4; i++) { p.kw[2 * i] = (u32)q[i]; p.kw[2 * i + 1] = (u32)(q[i] >> 32); }
  p.k0tw[0] = mix64(q[0] ^ mix64(q[1]));             // used only by diagnostic 4 (k0 given)
  go(c, p);
}
// ---- T2 mix (the defender's v3): the type of each challenge from the key, on the host before the launch.
// Rule (README.md): M = byte 0 of B3(K, "RTv2g-mode") AND 1; M = 1: v1_sparse (mode L), M = 0: mode S.
static inline u32 hrotr(u32 x, u32 n) { return (x >> n) | (x << (32 - n)); }
static void hg(u32 (&v)[16], int a, int b, int c, int d, u32 mx, u32 my) {
  v[a] = v[a] + v[b] + mx; v[d] = hrotr(v[d] ^ v[a], 16); v[c] = v[c] + v[d]; v[b] = hrotr(v[b] ^ v[c], 12);
  v[a] = v[a] + v[b] + my; v[d] = hrotr(v[d] ^ v[a], 8); v[c] = v[c] + v[d]; v[b] = hrotr(v[b] ^ v[c], 7);
}
static u32 mode_bit_host(const u64 (&q)[4]) {          // one BLAKE3 compression on the host
  static const int PERM[16] = {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8};
  u32 m[16] = {0}, v[16];
  const char* lab = "RTv2g-mode";                      // 10 bytes, little-endian words
  for (int i = 0; i < 10; i++) m[i >> 2] |= (u32)(unsigned char)lab[i] << (8 * (i & 3));
  for (int i = 0; i < 4; i++) { v[2 * i] = (u32)q[i]; v[2 * i + 1] = (u32)(q[i] >> 32); }
  v[8] = 0x6A09E667u; v[9] = 0xBB67AE85u; v[10] = 0x3C6EF372u; v[11] = 0xA54FF53Au;
  v[12] = 0; v[13] = 0; v[14] = 10u; v[15] = F_KEYED | F_CHUNK_START | F_CHUNK_END | F_ROOT;
  for (int r = 0; r < 7; r++) {
    hg(v, 0, 4, 8, 12, m[0], m[1]); hg(v, 1, 5, 9, 13, m[2], m[3]); hg(v, 2, 6, 10, 14, m[4], m[5]); hg(v, 3, 7, 11, 15, m[6], m[7]);
    hg(v, 0, 5, 10, 15, m[8], m[9]); hg(v, 1, 6, 11, 12, m[10], m[11]); hg(v, 2, 7, 8, 13, m[12], m[13]); hg(v, 3, 4, 9, 14, m[14], m[15]);
    if (r < 6) { u32 t[16]; for (int i = 0; i < 16; i++) t[i] = m[PERM[i]]; for (int i = 0; i < 16; i++) m[i] = t[i]; }
  }
  return (v[0] ^ v[8]) & 1u;                           // byte 0 of the output, bit 0
}
// one launch call for the mix: the mode bit on the host, then the chosen honest kernel; returns the mode bit
int64_t launch_mix(int64_t hL, int64_t hS, int64_t q0, int64_t q1, int64_t q2, int64_t q3) {
  const u64 q[4] = {(u64)q0, (u64)q1, (u64)q2, (u64)q3};
  const u32 M = mode_bit_host(q);
  launch(M ? hL : hS, q0, q1, q2, q3);
  return (int64_t)M;
}
// key-to-host in one call: the honest launch, one async copy of the digest and the error flag (workspace entries
// 560..576, 136 bytes) into the caller's page-locked buffer, one stream sync; returns the sync's cudaError_t
int64_t launch_sync(int64_t h, int64_t q0, int64_t q1, int64_t q2, int64_t q3, int64_t host_ptr) {
  launch(h, q0, q1, q2, q3);
  Cfg& c = cfgs[h]; cudaStream_t st = at::cuda::getCurrentCUDAStream();
  cudaMemcpyAsync((void*)host_ptr, (const void*)(c.p.ws + WS_OUT), (size_t)(WS_ERR + 1 - WS_OUT) * 8, cudaMemcpyDeviceToHost, st);
  return (int64_t)cudaStreamSynchronize(st);
}
// host cost of the mode bit alone (ns per call, averaged over n calls)
double mode_bit_ns(int64_t n) {
  u64 q[4] = {1, 2, 3, 4}; u32 acc = 0;
  auto t0 = std::chrono::steady_clock::now();
  for (int64_t i = 0; i < n; i++) { q[0] = (u64)i * 0x9E3779B97F4A7C15ULL; acc += mode_bit_host(q); }
  auto t1 = std::chrono::steady_clock::now();
  volatile u32 sink = acc; (void)sink;
  return std::chrono::duration<double, std::nano>(t1 - t0).count() / (double)(n > 0 ? n : 1);
}
// twin: k0 of round 0; round r >= 1 uses mix64(k0 + r)
void launch_twin(int64_t h, int64_t k0) {
  Cfg& c = cfgs[h]; KP p = c.p;
  for (u32 r = 0; r < MAXR; r++) p.k0tw[r] = r == 0 ? (u64)k0 : mix64((u64)k0 + r);
  go(c, p);
}
std::vector<int64_t> cfg_info(int64_t h) {   // registers, max CTAs per SM, grid, block, smem, local bytes
  const Cfg& c = cfgs[h];
  cudaFuncAttributes a; cudaFuncGetAttributes(&a, (const void*)c.fn);
  int nb = 0; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, (const void*)c.fn, c.block, c.smem);
  return {a.numRegs, nb, c.grid, c.block, c.smem, (int64_t)a.localSizeBytes};
}
"""

CPP_DECL = r"""
#include <vector>
int64_t make_cfg(int64_t kind, int64_t unit, int64_t bm, int64_t honest, int64_t subset, int64_t stages, int64_t unr,
                 int64_t tab, int64_t first, int64_t gfirst, int64_t M, int64_t ngrp, int64_t N, int64_t nslots,
                 int64_t nrounds, int64_t coop, int64_t ntab, int64_t ws, int64_t grid_max, std::vector<int64_t> msg,
                 int64_t pre, int64_t diag, int64_t gdiv, int64_t win);
void launch(int64_t h, int64_t q0, int64_t q1, int64_t q2, int64_t q3);
void launch_twin(int64_t h, int64_t k0);
std::vector<int64_t> cfg_info(int64_t h);
int64_t launch_mix(int64_t hL, int64_t hS, int64_t q0, int64_t q1, int64_t q2, int64_t q3);
double mode_bit_ns(int64_t n);
int64_t launch_sync(int64_t h, int64_t q0, int64_t q1, int64_t q2, int64_t q3, int64_t host_ptr);
"""

_ext = None
def ext():
    global _ext
    if _ext is None:
        from torch.utils.cpp_extension import load_inline
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
        tag = hashlib.sha1((CUDA_SRC + CPP_DECL).encode()).hexdigest()[:10]
        bdir = os.path.join(BUILD, "rt_v1", tag)
        os.makedirs(bdir, exist_ok=True)
        t0 = time.time()
        _ext = load_inline(name=f"rt_v1_ext_{tag}", cpp_sources=CPP_DECL, cuda_sources=CUDA_SRC,
                           functions=["make_cfg", "launch", "launch_twin", "cfg_info", "launch_mix", "mode_bit_ns", "launch_sync"],
                           extra_cuda_cflags=["-O3", "-std=c++20", "-lineinfo"], build_directory=bdir, verbose=False)
        say(f"rt_v1 extension {tag} ready in {time.time() - t0:.0f} s")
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
    # the seed whose core key mix64(seed + GOLD) is k0: core/core_ro/ridge8/ridge then read v1's units for k0
    s = (unmix64(k0 & M64) - GOLD) & M64
    assert V.mix64_py((s + GOLD) & M64) == k0 & M64
    return u2s(s)

def key_q(K):                                      # 32 key bytes -> 4 int64 (little endian)
    assert len(K) == 32
    return [u2s(int.from_bytes(K[8 * i: 8 * i + 8], "little")) for i in range(4)]

def msg_template(labels):
    seg, tabp, ntab = LABELS[labels]
    assert len(seg) <= 64 and len(tabp) + 4 <= 64
    sw = np.frombuffer(seg.ljust(64, b"\0"), dtype="<u4").astype(np.int64).tolist()
    tw = np.frombuffer(tabp.ljust(64, b"\0"), dtype="<u4").astype(np.int64).tolist()
    return sw + [len(seg)] + tw + [len(tabp) + 4, len(tabp)], ntab

# ------------------------------------------------------------------------------------------------ tables
class SegTable:
    # the segment view of the 384 (or 3 L) code tensors: every tensor reshaped (free) to rows of segb bytes; host checks
    # before any launch (raises): uint8, CUDA, contiguous, 2-D, storage offset 0, 256-byte aligned base, numel % segb == 0,
    # every tensor the same number of rows; core.Table adds row bytes % 128 == 0, contiguous rows, N < 2^31
    # Arena layout: ts = [one (rows, 5120) uint8 tensor holding all 384 tensors in table
    # order]; tensor_rows = segment rows per original tensor in this view (G and the 16 group boundaries unchanged).
    def __init__(self, ts, segb, tensor_rows=None):
        assert segb in (2560, 5120)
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
        self.Rt = R if tensor_rows is None else int(tensor_rows)  # segment rows per original tensor (groups: 24 Rt)
        if len(views) == 1 and tensor_rows is None: raise ValueError("arena: give tensor_rows")
        if self.N >= 2 ** 31 or self.Rt < 1 or self.N % self.Rt or (self.N // self.Rt) % 3: raise ValueError("table size")
        self.arena = len(views) == 1
        self.ngrp = -(-self.N // (24 * self.Rt))                  # groups of 8 layers = 24 tensors
        if self.ngrp > NG: raise ValueError("too many groups")
        gf = [24 * self.Rt * k for k in range(self.ngrp)] + [self.N]
        self.gfirst = torch.tensor(gf, dtype=torch.int32, device="cuda")
        self.gfirst_np = np.array(gf, dtype=np.int64)

# ------------------------------------------------------------------------------------------------ launchers
class V1:
    # one configured kernel of this module. kind "sparse" (unit 128 / 64 B, bm rows per tile, S = None or the subset
    # size, rounds, coop) or "bulk"; honest (key -> digest) or twin (k0 -> XOR sink)
    def __init__(self, st, kind="sparse", unit=128, bm=128, honest=True, S=None, rounds=1, coop=False, labels="v1",
                 stages=4, unr=4, grid_max=0, pre=False, diag=0, win=0):
        assert kind in ("sparse", "bulk") and labels in LABELS and 1 <= rounds <= MAXR
        if kind == "sparse":
            assert (unit, bm) in ((128, 128), (64, 256)) and 2 <= stages <= 8 and (honest or not pre)
            if st.segb != NU * unit: raise ValueError(f"unit {unit} needs {NU * unit}-byte segments, table has {st.segb}")
            if S is not None and (rounds != 1 or not 1 <= S < 2 ** 31): raise ValueError("subset: one round, 1 <= S < 2^31")
            if coop and rounds < 2: raise ValueError("coop needs rounds >= 2")
        else:
            if st.segb != 5120 or S is not None or rounds != 1 or coop or pre: raise ValueError("bulk: 5120-byte rows, one round")
        msg, ntab = msg_template(labels)
        if ntab * 32 != NU * (unit if kind == "sparse" else 128): raise ValueError("table size vs unit")
        if coop and os.environ.get("HK_SANITIZE") == "1" and not grid_max:
            grid_max = 132       # sanitizer pass only: instrumentation may lower occupancy below 2 CTAs/SM (see notes)
        self.st, self.kind, self.unit, self.bm, self.honest, self.S, self.rounds, self.coop = st, kind, unit, bm, honest, S, rounds, coop
        self.labels, self.stages, self.pre, self.diag = labels, stages, pre, diag
        self.ws = torch.zeros(WS_SIZE, dtype=torch.int64, device="cuda")
        self.hbuf = torch.zeros(WS_SINK + 1 - WS_OUT, dtype=torch.int64).pin_memory()   # digest .. sink, one copy
        self.hsync = torch.zeros(WS_ERR + 1 - WS_OUT, dtype=torch.int64).pin_memory()    # launch_sync's 136-B target
        assert self.hsync.is_pinned() and self.hsync.numel() * 8 >= (WS_ERR + 1 - WS_OUT) * 8
        nslots = st.N if S is None else int(S)
        if win:
            if kind != "sparse" or S is not None or rounds != 1 or coop or not 1 <= win <= st.N: raise ValueError("window")
            nslots = int(win)
        self.win = int(win)
        self.h = ext().make_cfg(0 if kind == "sparse" else 1, unit, bm, int(honest), int(S is not None), stages, unr,
                                st.tab.mats.data_ptr(), st.tab.first.data_ptr(), st.gfirst.data_ptr(), st.M, st.ngrp, st.N,
                                nslots, rounds, int(coop), ntab, self.ws.data_ptr(), grid_max, msg, int(pre), int(diag),
                                24 * st.Rt, int(win))
        e, h = ext(), self.h
        self._L = e.launch if honest else e.launch_twin

    def name(self):
        r = f"r{self.rounds}{'coop' if self.coop else 'launch'}" if self.rounds > 1 else ""
        s = f"S{self.S}" if self.S else ""
        return f"{'honest' if self.honest else 'twin'}_{self.kind}_U{self.unit}_bm{self.bm}_st{self.stages}_{self.labels}{s}{r}{'_pre' if self.pre else ''}{f'_diag{self.diag}' if self.diag else ''}{f'_win{self.win}' if self.win else ''}"

    def info(self):
        regs, nb, grid, block, smem, local = ext().cfg_info(self.h)
        return dict(regs=regs, ctas_per_sm=nb, grid=grid, block=block, smem=smem, local_bytes=local)

    def go(self, param):                            # enqueue; param = 32-byte key (honest) or k0 (twin)
        if self.honest: q = key_q(param); self._L(self.h, q[0], q[1], q[2], q[3])
        else: self._L(self.h, u2s(param))

    def result(self):                               # digest (hex) or sink (int), and the error flag: one 264-byte
        self.hbuf.copy_(self.ws[WS_OUT:WS_SINK + 1], non_blocking=True)      # device-to-host copy, then a stream sync
        torch.cuda.current_stream().synchronize()
        h = self.hbuf.numpy()
        out = h[0:4].view(np.uint8).tobytes().hex() if self.honest else int(h[WS_SINK - WS_OUT]) & M64
        return out, int(h[WS_ERR - WS_OUT]) & M32

    def run(self, param):
        self.go(param); torch.cuda.synchronize(); return self.result()

    def run_sync(self, q):
        # the pinned host path in one C++ call (honest only): launch, 136-B copy to page-locked memory, one sync
        e = _ext.launch_sync(self.h, q[0], q[1], q[2], q[3], self.hsync.data_ptr())
        h = self.hsync.numpy()
        return h[0:4].view(np.uint8).tobytes().hex(), int(h[WS_ERR - WS_OUT]) & M32, e

    def timing_fn(self, params):
        # fn(j) enqueues sample j (params pre-converted, so the timed window holds only the launch call)
        L, h = self._L, self.h
        if self.honest:
            qs = [key_q(K) for K in params]
            return lambda j: L(h, *qs[j])
        ks = [u2s(k) for k in params]
        return lambda j: L(h, ks[j])

# ------------------------------------------------------------------------------------------------ references
def schedule(K, labels):
    # A, B (uint64 arrays), k0 from K by v1_reference's vectorised BLAKE3 (checked against the official vectors there)
    seg, tabp, ntab = LABELS[labels]
    kws = np.repeat(V.kw_of(K)[:, None], ntab + 1, axis=1)
    out = V.b3_short_many(kws, [tabp + i.to_bytes(4, "little") for i in range(ntab)] + [seg])
    T = out[:, :ntab].T.reshape(-1)
    return T[0::2].astype(np.uint64), T[1::2].astype(np.uint64), int(out[0, ntab]) | (int(out[1, ntab]) << 32)

def subset_G(k0, S, N):
    i = np.arange(S, dtype=np.uint64)
    with np.errstate(over="ignore"):
        return ((V.mix64_np(np.uint64(k0) ^ np.uint64(PICK) ^ (i * np.uint64(PICKM))) >> np.uint64(32)) % np.uint64(N)).astype(np.int64)

def gather_units(st, G, u, unit):
    # bytes of unit u[i] of segment G[i] (numpy uint8 [n, unit]), by torch gathers from the segment views; every index
    # is checked on the host before it reaches the GPU
    G = np.asarray(G, np.int64); u = np.asarray(u, np.int64)
    out = np.empty((G.size, unit), np.uint8)
    if G.size == 0: return out
    assert G.min() >= 0 and G.max() < st.N and u.min() >= 0 and u.max() < NU
    m, s = G // st.R, G % st.R
    order = np.argsort(m, kind="stable"); bnd = np.searchsorted(m[order], np.arange(st.M + 1))
    ar = np.arange(unit, dtype=np.int64)
    for mi in range(st.M):
        sel = order[bnd[mi]:bnd[mi + 1]]
        if sel.size == 0: continue
        flat = st.tab.tensors[mi].view(-1)
        for c0 in range(0, sel.size, 1 << 18):
            sc = sel[c0:c0 + (1 << 18)]
            idx = (s[sc] * st.segb + u[sc] * unit)[:, None] + ar[None, :]
            assert idx.min() >= 0 and idx.max() < flat.numel()
            out[sc] = flat[torch.from_numpy(idx).cuda()].cpu().numpy()
    return out

def unit_terms(Wb, u, al, be, A, B, unit):
    # per-unit sum of the NH terms (uint64, wraps mod 2^64)
    W = np.ascontiguousarray(Wb).view("<u8").astype(np.uint64)
    m32 = np.uint64(M32); wpu = unit // 8
    p = (u.astype(np.int64)[:, None] * wpu + np.arange(wpu, dtype=np.int64)[None, :])
    with np.errstate(over="ignore"):
        a = (A[p] + al[:, None]) & m32; b = (B[p] + be[:, None]) & m32
        t = (((W & m32) + a) & m32) * (((W >> np.uint64(32)) + b) & m32)
        return t.sum(axis=1, dtype=np.uint64)

def xor_fold(Wb):
    w = np.ascontiguousarray(Wb).view("<u4").reshape(-1, 4)
    f = (w[:, 0] ^ w[:, 1] ^ w[:, 2] ^ w[:, 3]).astype(np.uint64)
    return int(f.sum(dtype=np.uint64)) & M64

def round_k0s_honest(k00, rounds, Zs):
    return [k00] + [V.mix64_py(k00 ^ V.mix64_py(((i * GOLD) & M64) ^ Zs[i - 1])) for i in range(1, rounds)]

def twin_k0(k0, r):
    return k0 & M64 if r == 0 else V.mix64_py((k0 + r) & M64)

WSALT = 0xC6A4A7935BD1E995
def wstart_py(k0, N, W):
    return (V.mix64_py((k0 ^ WSALT) & M64) >> 32) % (N - W + 1)

def ref_sparse(st, unit, K, labels, S=None, rounds=1, chunk=1 << 20, win=0):
    # honest response of a sparse configuration (gather reference); returns (digest hex, S list, Z list)
    A, B, k00 = schedule(K, labels)
    Sg, Zs, k0 = [0] * NG, [], k00
    for r in range(rounds):
        if win: w0 = wstart_py(k0, st.N, win); Gall = np.arange(w0, w0 + win, dtype=np.int64)
        elif S is not None: Gall = subset_G(k0, S, st.N)
        else: Gall = np.arange(st.N * r // rounds, st.N * (r + 1) // rounds, dtype=np.int64)
        Z = 0
        for c0 in range(0, Gall.size, chunk):
            G = Gall[c0:c0 + chunk]
            u, al, be = V.seg_params_np(k0, G)
            t = unit_terms(gather_units(st, G, u, unit), u, al, be, A, B, unit)
            Z = (Z + int(t.sum(dtype=np.uint64))) & M64
            grp = G // (24 * st.Rt)
            for k in np.unique(grp): Sg[int(k)] = (Sg[int(k)] + int(t[grp == k].sum(dtype=np.uint64))) & M64
        Zs.append(Z)
        if r + 1 < rounds: k0 = V.mix64_py(k00 ^ V.mix64_py((((r + 1) * GOLD) & M64) ^ Z))
    return V.response(K, Sg)[0].hex(), Sg, Zs

def units_of(st, k0, unit, S=None, rounds=1, twin=True, win=0):
    # (G, u) of every unit a twin (or ridge/core_ro with core_seed(k0)) reads, round by round (twin round seeds)
    out = []
    for r in range(rounds):
        kr = twin_k0(k0, r) if twin else k0
        if win: w0 = wstart_py(kr, st.N, win); G = np.arange(w0, w0 + win, dtype=np.int64)
        else: G = subset_G(kr, S, st.N) if S is not None else np.arange(st.N * r // rounds, st.N * (r + 1) // rounds, dtype=np.int64)
        out.append((G, V.seg_params_np(kr, G)[0].astype(np.int64)))
    return out

def ref_twin(st, k0, unit, S=None, rounds=1, chunk=1 << 20, win=0):
    tot = 0
    for G, u in units_of(st, k0, unit, S, rounds, win=win):
        for c0 in range(0, G.size, chunk):
            tot = (tot + xor_fold(gather_units(st, G[c0:c0 + chunk], u[c0:c0 + chunk], unit))) & M64
    return tot

def ref_bulk(st, K):
    # v1_bulk on the GPU with torch integer ops (16-bit limbs, exact in int64 per tensor), independent of the kernel
    if st.arena: raise ValueError("ref_bulk: per-tensor layout only")
    A, B, k0 = schedule(K, "v1")
    At = torch.from_numpy(A.astype(np.int64)).cuda()[None, :]; Bt = torch.from_numpy(B.astype(np.int64)).cuda()[None, :]
    Sg = [0] * NG
    for mi, t in enumerate(st.tab.tensors):
        R = t.shape[0]
        G = np.arange(st.tab.first0[mi], st.tab.first0[mi] + R, dtype=np.uint64)
        with np.errstate(over="ignore"):
            h2 = V.mix64_np(V.mix64_np(np.uint64(k0) ^ (G * np.uint64(GOLD))) ^ np.uint64(PICK))
        al = torch.from_numpy((h2 & np.uint64(M32)).astype(np.int64)).cuda()[:, None]
        be = torch.from_numpy((h2 >> np.uint64(32)).astype(np.int64)).cuda()[:, None]
        W = t.view(torch.int32).view(R, 1280).to(torch.int64) & M32
        X = (W[:, 0::2] + ((At + al) & M32)) & M32
        Y = (W[:, 1::2] + ((Bt + be) & M32)) & M32
        del W
        Xh, Xl, Yh, Yl = X >> 16, X & 0xFFFF, Y >> 16, Y & 0xFFFF
        tot = (int((Xh * Yh).sum().item()) << 32) + (int((Xh * Yl + Xl * Yh).sum().item()) << 16) + int((Xl * Yl).sum().item())
        k = (mi // 3) // 8
        Sg[k] = (Sg[k] + tot) & M64
        del X, Y, Xh, Xl, Yh, Yl
    return V.response(K, Sg)[0].hex(), Sg

def ref_flat(flat, base, nseg, segb, unit, K, labels, S=None, rounds=1, bulk=False):
    # second, host-only reference for small tables (v1_reference.fold_np's structure, generalised): flat byte offsets
    # base[t] + segb s + unit u into the natural row-major tensors; words assembled from single bytes
    A, B, k00 = schedule(K, labels)
    M = len(base); Nt = M * nseg
    Sg, k0 = [0] * NG, k00
    for r in range(rounds):
        Gs = subset_G(k0, S, Nt) if S is not None else np.arange(Nt * r // rounds, Nt * (r + 1) // rounds, dtype=np.int64)
        t_, s_ = Gs // nseg, Gs % nseg
        u, al, be = V.seg_params_np(k0, Gs)
        units = np.arange(NU, dtype=np.int64)[None, :] if bulk else u.astype(np.int64)[:, None]
        wpu = unit // 8
        off = (np.asarray(base, np.int64)[t_][:, None, None] + segb * s_[:, None, None] + unit * units[:, :, None]
               + 8 * np.arange(wpu, dtype=np.int64)[None, None, :])
        W = np.zeros(off.shape, np.uint64)
        for b in range(8): W |= flat[off + b].astype(np.uint64) << np.uint64(8 * b)
        p = units[:, :, None] * wpu + np.arange(wpu, dtype=np.int64)[None, None, :]
        m32 = np.uint64(M32)
        with np.errstate(over="ignore"):
            a = (A[p] + al[:, None, None]) & m32; b_ = (B[p] + be[:, None, None]) & m32
            term = (((W & m32) + a) & m32) * (((W >> np.uint64(32)) + b_) & m32)
            per = term.reshape(len(Gs), -1).sum(axis=1, dtype=np.uint64)
        Z = int(per.sum(dtype=np.uint64))
        grp = (t_ // 3) // 8
        for k in np.unique(grp): Sg[int(k)] = (Sg[int(k)] + int(per[grp == k].sum(dtype=np.uint64))) & M64
        if r + 1 < rounds: k0 = V.mix64_py(k00 ^ V.mix64_py((((r + 1) * GOLD) & M64) ^ Z))
    return V.response(K, Sg)[0].hex()

_C1, _C2 = u2s(0xff51afd7ed558ccd), u2s(0xc4ceb9fe1a85ec53)
def _lsr(x, n): return (x >> n) & ((1 << (64 - n)) - 1)
def _mix64_t(x):
    x = x ^ _lsr(x, 33); x = x * _C1; x = x ^ _lsr(x, 33); x = x * _C2; return x ^ _lsr(x, 33)
_AR = {}
def subset_rows_t(k0, S, N):
    # subset_G on the GPU (torch int64, wrap-around products; checked bit for bit against numpy in `check`), sorted,
    # int32, and host-validated (0 <= row < N) before ridge8 may read it
    if S not in _AR: _AR[S] = torch.arange(S, dtype=torch.int64, device="cuda")
    h = _mix64_t(torch.bitwise_xor(_AR[S] * u2s(PICKM), u2s((k0 ^ PICK) & M64)))
    g = torch.sort(_lsr(h, 32) % N).values.to(torch.int32)
    lo, hi = int(g[0].item()), int(g[-1].item())
    if not (0 <= lo and hi < N): raise ValueError("subset rows out of range")
    return g

# ------------------------------------------------------------------------------------------------ entries
class Entry:
    # one kernel timed in a stage. ptype "key" (32 bytes, honest) or "k0" (64-bit seed). run(param) -> (response or
    # None, error flag); ref(param) -> expected response or None; ucheck(param) -> True if the units read equal v1's
    def __init__(self, name, role, ptype, timing_fn, run, ref=None, ucheck=None, info=None, obj=None, last=None):
        self.name, self.role, self.ptype, self.timing_fn, self.run, self.ref, self.ucheck = name, role, ptype, timing_fn, run, ref, ucheck
        self.info, self.obj, self.last = info or {}, obj, last

def e_v1(st, label, **kw):
    v = V1(st, **kw)
    unit, S, rounds, labels = v.unit, v.S, v.rounds, v.labels
    if v.diag:                                         # diagnostic: timing only, its digest is not v1's
        return Entry(label, "diag", "key", v.timing_fn, v.run, None, info=dict(kernel=v.name(), **v.info()), obj=v,
                     last=v.result)
    if v.honest:
        ref = (lambda K: ref_bulk(st, K)[0]) if v.kind == "bulk" else (lambda K: ref_sparse(st, unit, K, labels, S, rounds, win=v.win)[0])
    else:
        cache = {}
        def ref(k0):
            if v.kind == "bulk":
                if "b" not in cache: cache["b"] = core_ro.bulk_reference(st.tab)
                return cache["b"]
            return ref_twin(st, k0, unit, S, rounds, win=v.win)
    return Entry(label, "honest" if v.honest else "twin", "key" if v.honest else "k0", v.timing_fn, v.run, ref,
                 info=dict(kernel=v.name(), **v.info()), obj=v, last=v.result)

def _units_ok(st, unit, k0, slots, G, y):
    u = V.seg_params_np(k0, G)[0].astype(np.int64)
    want = gather_units(st, G, u, unit)
    if unit == 128: got = y.to(torch.int32).cpu().numpy().astype(np.uint8)
    else: got = ((y.view(torch.int32) >> 16) & 0xFFFF).cpu().numpy().astype("<u2").view(np.uint8)
    return bool(np.array_equal(got.reshape(want.shape), want)) and bool(torch.isfinite(y).all().item() or unit == 64)

def window_rows_t(k0, W, N):
    w0 = wstart_py(k0, N, W)
    g = torch.arange(w0, w0 + W, dtype=torch.int32, device="cuda")
    if not (0 <= w0 and w0 + W <= N): raise ValueError("window rows out of range")
    return g

def e_r8(st, label, S=None, stages=4, cps=None, win=False):
    # ridge8 v1 m = 0 (read-only, cp.async gather), the fastest measured read-only kernel for 128 B units; cps None =
    # its maximum occupancy (3 CTAs/SM at m = 0), 2 = this module's CTA count
    rowgen = (lambda k, S_, N: window_rows_t(k, S_, N)) if win else subset_rows_t
    rows0 = rowgen(12345, S, st.N) if S else None
    r8 = ridge8.Ridge8(st.tab, 0, variant=1, stages=stages, rows=rows0, cps=cps)
    L, LR, h = ridge8._ext.launch, ridge8._ext.launch_rows, r8.h
    keep = {}
    def run(k0):
        if S: rw = rowgen(k0, S, st.N); keep["r"] = rw; LR(h, core_seed(k0), rw.data_ptr())
        else: L(h, core_seed(k0))
        torch.cuda.synchronize(); return None, r8.error()
    def timing_fn(params):
        seeds = [core_seed(k) for k in params]
        if not S: return lambda j: L(h, seeds[j])
        rows = [rowgen(k, S, st.N) for k in params]; keep["t"] = rows
        ptrs = [r.data_ptr() for r in rows]
        return lambda j: LR(h, seeds[j], ptrs[j])
    def ucheck(k0, dshift=0):
        if S:
            if S >= 10 ** 5: dshift = max(dshift, 4)               # dump every 16th slot of the large subsets
            rw = rowgen(k0, S, st.N); r8.set_rows(rw)
            slots, y = r8.dump(core_seed(k0), dshift); G = rw.cpu().numpy().astype(np.int64)[slots]
        else:
            slots, y = r8.dump(core_seed(k0), dshift); G = slots
        return _units_ok(st, 128, k0, slots, G, y) and r8.error() == 0
    return Entry(label, "readonly", "k0", timing_fn, run, None, ucheck, info=dict(kernel=r8.name(), **r8.info()), obj=r8,
                 last=lambda: (None, r8.error()))

def e_ridge(st, label, stages=4, wg=10):
    # ridge.py wsp4m2 m = 0 (read-only, 64 B units), the fastest measured read-only kernel for 64 B units
    rg = ridge.Ridge(st.tab, 0, stages=stages, wg=wg)
    L, h = ridge._ext.launch, rg.h
    def run(k0):
        L(h, core_seed(k0)); torch.cuda.synchronize(); return None, rg.error()
    def timing_fn(params):
        seeds = [core_seed(k) for k in params]
        return lambda j: L(h, seeds[j])
    def ucheck(k0, dshift=0):
        slots, y = rg.dump(core_seed(k0), dshift)
        return _units_ok(st, 64, k0, slots, slots, y) and rg.error() == 0
    return Entry(label, "readonly", "k0", timing_fn, run, None, ucheck, info=dict(kernel=f"ridge_wg{wg}_m0_st{stages}", **rg.info()), obj=rg,
                 last=lambda: (None, rg.error()))

def e_cro(st, label, U, S=None, T=None, R=None):
    # core_ro's read-only twin (core.py's load structure, XOR sink): the same units as v1 for seed core_seed(k0)
    T = T or (4 if U == 128 else 2); R = R or (4 if U == 128 else 2)
    c = core_ro.Challenge(st.tab, U=U, S=S, T=T, R=R, ld=5, blocks_per_sm=4)
    L, h = core_ro.ext().launch, c.h
    def run(k0): r = c.response(core_seed(k0)); torch.cuda.synchronize(); return r, c.error()
    def timing_fn(params):
        seeds = [core_seed(k) for k in params]
        return lambda j: L(h, seeds[j])
    return Entry(label, "readonly", "k0", timing_fn, run, lambda k0: ref_twin(st, k0, U, S, 1),
                 info=dict(kernel=f"core_ro_U{U}_T{T}_R{R}_ld5_bps4", **c.info()), obj=c, last=lambda: (int(c.out.item()) & M64, c.error()))

def e_core(st, label, U=128):
    # core.Challenge (the v0 NH kernel, affine keys, one 64-bit sum): reads the same units; its own reference
    c = core.Challenge(st.tab, U=U)
    L, h = core.ext().launch, c.h
    def run(k0): r = c.response(core_seed(k0)); torch.cuda.synchronize(); return r, c.error()
    def timing_fn(params):
        seeds = [core_seed(k) for k in params]
        return lambda j: L(h, seeds[j])
    return Entry(label, "readonly", "k0", timing_fn, run, lambda k0: core.reference(st.tab, U, core_seed(k0)),
                 info=dict(kernel=f"core_nh_U{U}_default", **c.info()), obj=c, last=lambda: (int(c.out.item()) & M64, c.error()))

def e_cro_bulk(tab, label):
    b = core_ro.Bulk(tab, UNR=4, ld=0)
    L, h = core_ro.ext().launch, b.h
    cache = {}
    def ref(k0):
        if "b" not in cache: cache["b"] = core_ro.bulk_reference(tab)
        return cache["b"]
    def run(k0): r = b.response(3); torch.cuda.synchronize(); return r, b.error()
    def timing_fn(params): return lambda j: L(h, 3)
    return Entry(label, "readonly", "k0", timing_fn, run, ref, info=dict(kernel="core_ro_bulk_UNR4_ld0", **b.info()), obj=b,
                 last=lambda: (int(b.out.item()) & M64, b.error()))

def mode_of(K):
    # the T2 mix (defender v3) (README.md): M = byte 0 of B3(K, "RTv2g-mode") AND 1; 1 = v1_sparse, 0 = mode S
    return V.b3(K, b"RTv2g-mode")[0] & 1

def e_mix(s5, s25, label):
    # one honest responder for the mix: the host derives M from the key (one BLAKE3 compression in C++) and launches the
    # v1_sparse or the mode S honest kernel, inside the same launch call (and the same timed window)
    VL = V1(s5, labels="v1"); VS = V1(s25, unit=64, bm=256, labels="modeS")
    LM, hL, hS = ext().launch_mix, VL.h, VS.h
    def run(K):
        q = key_q(K); M = LM(hL, hS, *q)
        return (VL if M else VS).result()
    def timing_fn(params):
        qs = [key_q(K) for K in params]
        return lambda j: LM(hL, hS, *qs[j])
    def ref(K):
        return ref_sparse(s5, 128, K, "v1")[0] if mode_of(K) else ref_sparse(s25, 64, K, "modeS")[0]
    E = Entry(label, "honest", "key", timing_fn, run, ref, info=dict(kernel="mix: " + VL.name() + " | " + VS.name(), **VL.info()),
              obj=None, last=lambda K: (VL if mode_of(K) else VS).result())
    E.last_takes_param, E.keep_params = True, True
    E.go = lambda K: LM(hL, hS, *key_q(K)); E.result = lambda K: (VL if mode_of(K) else VS).result()
    return E

SUBSETS = (10 ** 4, 10 ** 5, 10 ** 6)
WINDOWS = (1 << 18, 1 << 20, 3 << 19)

def stage_entries(stage, T, sub=None):
    # the kernels of one stage (measure and check build them through this one function). T: tables ("s5", "s25", "nat")
    s5, s25 = T["s5"], T.get("s25")                     # (arena tables carry s5 only: stage f)
    if stage == "a":
        return [e_v1(s5, "v1_honest", labels="v1"), e_v1(s5, "v1_honest_pre", labels="v1", pre=True),
                e_v1(s5, "v1_twin", honest=False, labels="v1"),
                e_v1(s5, "diag_no_table", labels="v1", diag=1), e_v1(s5, "diag_no_mul", labels="v1", diag=2),
                e_v1(s5, "diag_neither", labels="v1", diag=3),
                e_r8(s5, "ridge8_m0"), e_r8(s5, "ridge8_m0_cps2", cps=2), e_cro(s5, "core_ro_U128", 128),
                e_core(s5, "core_nh_U128")]
    if stage == "b":
        return [e_v1(s25, "S_honest", unit=64, bm=256, labels="modeS"),
                e_v1(s25, "S_twin", unit=64, bm=256, honest=False, labels="modeS"),
                e_ridge(s25, "ridge_wsp4m2_m0"), e_cro(s25, "core_ro_U64", 64)]
    if stage == "c":
        E = []
        for honest, pre in ((True, False), (False, False)):
            for k, coop in ((1, False), (2, False), (5, False), (2, True), (5, True)):
                nm = f"chain_k{k}_{'coop' if coop else 'launch'}_{'honest' if honest else 'twin'}{'_pre' if pre else ''}"
                E.append(e_v1(s5, nm, honest=honest, labels="chain", rounds=k, coop=coop, pre=pre))
        return E + [e_r8(s5, "ridge8_m0")]
    if stage == "d":
        return [e_v1(s5, "bulk_honest", kind="bulk"), e_v1(s5, "bulk_twin", kind="bulk", honest=False),
                e_cro_bulk(s5.tab, "core_ro_bulk_5120rows"), e_cro_bulk(T["nat"], "core_ro_bulk_natural")]
    if stage == "h": stage = "g"                       # stage h: the T1 window parts, arena layout
    if stage == "g":                                   # arena layout throughout (T from arena_tables)
        if sub == "modeS":
            return [e_v1(s25, "S_honest", unit=64, bm=256, labels="modeS"),
                    e_v1(s25, "S_twin", unit=64, bm=256, honest=False, labels="modeS"), e_ridge(s25, "ridge_wsp4m2_m0")]
        if sub == "chain":
            E = [e_v1(s5, "chain_k1_launch_honest", labels="chain")]
            for k in (2, 5):
                E += [e_v1(s5, f"chain_k{k}_coop_honest", labels="chain", rounds=k, coop=True),
                      e_v1(s5, f"chain_k{k}_coop_twin", honest=False, labels="chain", rounds=k, coop=True)]
            return E + [e_r8(s5, "ridge8_m0")]
        if sub == "mix":
            return [e_mix(s5, s25, "mix_honest"), e_v1(s5, "v1_honest", labels="v1"),
                    e_v1(s25, "S_honest", unit=64, bm=256, labels="modeS"), e_v1(s5, "v1_twin", honest=False, labels="v1"),
                    e_v1(s25, "S_twin", unit=64, bm=256, honest=False, labels="modeS"), e_r8(s5, "ridge8_m0"),
                    e_ridge(s25, "ridge_wsp4m2_m0")]
        if sub.startswith("W"):                        # T1 window: W consecutive segments at a key-chosen start
            W = min(int(sub[1:]), s5.N // 2)           # (small check tables: at most half the table)
            return [e_v1(s5, f"T1_W{W}_honest", labels="v1", win=W), e_v1(s5, f"T1_W{W}_twin", honest=False, labels="v1", win=W),
                    e_r8(s5, f"T1_W{W}_ridge8", S=W, win=True),
                    e_v1(s5, f"T1_W{W}_diag_none", labels="v1", win=W, diag=28)]
        S = int(sub)
        E = [e_v1(s5, f"T1_S{S}_honest", labels="v1", S=S), e_v1(s5, f"T1_S{S}_twin", honest=False, labels="v1", S=S),
             e_r8(s5, f"T1_S{S}_ridge8_sorted", S=S)]
        if S in (10 ** 4, 10 ** 6):                    # what dominates: k0 given, no table, no hash, none of them
            E += [e_v1(s5, f"T1_S{S}_diag_nok0", labels="v1", S=S, diag=4), e_v1(s5, f"T1_S{S}_diag_notable", labels="v1", S=S, diag=8),
                  e_v1(s5, f"T1_S{S}_diag_nohash", labels="v1", S=S, diag=16), e_v1(s5, f"T1_S{S}_diag_none", labels="v1", S=S, diag=28)]
        return E
    if stage == "f":                                   # T: tables over either layout (part "tensors" or "arena")
        return [e_v1(s5, "v1_honest", labels="v1"), e_v1(s5, "v1_twin", honest=False, labels="v1"), e_r8(s5, "ridge8_m0")]
    if stage == "e":
        if sub == "long": return [e_v1(s5, "v1_honest", labels="v1"), e_r8(s5, "ridge8_m0")]
        S = int(sub)
        return [e_v1(s5, f"T1_S{S}_honest", labels="v1", S=S), e_v1(s5, f"T1_S{S}_twin", honest=False, labels="v1", S=S),
                e_cro(s5, f"T1_S{S}_core_ro", 128, S=S), e_r8(s5, f"T1_S{S}_ridge8_sorted", S=S)]
    raise ValueError(stage)

STAGE_PARTS = {"a": [None], "b": [None], "c": [None], "d": [None], "e": [str(s) for s in SUBSETS] + ["long"],
               "f": ["tensors", "arena"], "g": ["mix", "modeS"] + [str(s) for s in SUBSETS] + ["chain"],
               "h": [f"W{w}" for w in WINDOWS], "p": ["hostpath"]}
NSAMP = {"a": 1000, "b": 1000, "c": 1000, "d": 800, "e": 1000, "long": 4000, "f": 1000, "g": 1000, "h": 1000, "mix": 2000,
         "p": 1000}

# ------------------------------------------------------------------------------------------------ timing
def both_modes(rng, n_each=1):
    # keys whose mix type covers both v1_sparse and mode S (for verifying the mix responder)
    got = {0: [], 1: []}
    while min(len(v) for v in got.values()) < n_each:
        K = rng.bytes(32); m = mode_of(K)
        if len(got[m]) < n_each: got[m].append(K)
    return got[1] + got[0]

def gen_params(E, rng, n):
    if E.ptype == "key": return [rng.bytes(32) for _ in range(n)]
    return [int.from_bytes(rng.bytes(8), "little") for _ in range(n)]

def bench(entries, n_round, warmup_ms, rng, nwarm=256, after_round=None):
    # common.timeit's protocol, interleaved per sample: warm-up >= warmup_ms on every kernel (fresh params), then per
    # sample j every kernel once (order rotated by j), each timed alone between two CUDA events with a sync before
    # and after; a fresh key / seed for every sample of every kernel. Two rounds (a, b), each with its own warm-up.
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
                e0.record(); F[E.name](j); e1.record(); torch.cuda.synchronize()
                o = out[E.name]; o["times"].append(e0.elapsed_time(e1) * 1e3); o["rounds"].append(rnd)
        for E in entries:
            out[E.name]["params"].append(P[E.name][n_round - 1])            # the last timed sample of the round
            if getattr(E, "keep_params", False): out[E.name].setdefault("all_params", []).extend(P[E.name][:n_round])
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

def burst(E, rng, ms=400.0):
    # diagnostic: the kernel back to back for ~ms (chunks of launches, fresh params cycled from 64), with NVML's SM
    # clock, power and throttle reasons read while each chunk runs; returns the GPU time per launch and the readings
    m, h = nvml()
    params = gen_params(E, rng, 64); fn = E.timing_fn(params)
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    fn(0); torch.cuda.synchronize()
    e0.record(); fn(1); e1.record(); torch.cuda.synchronize()
    per = max(e0.elapsed_time(e1), 0.005)                       # ms per launch
    chunk = max(1, int(8.0 / per))                               # ~8 ms of work per chunk
    t0, n, gpu_ms, reads = time.perf_counter(), 0, 0.0, []
    while (time.perf_counter() - t0) * 1e3 < ms:
        e0.record()
        for _ in range(chunk): fn(n % 64); n += 1
        e1.record()
        if h is not None and (time.perf_counter() - t0) * 1e3 > ms / 3:
            try:
                reads.append((m.nvmlDeviceGetClockInfo(h, m.NVML_CLOCK_SM), m.nvmlDeviceGetPowerUsage(h) / 1e3,
                              int(m.nvmlDeviceGetCurrentClocksThrottleReasons(h))))
            except Exception: pass
        torch.cuda.synchronize(); gpu_ms += e0.elapsed_time(e1)
    r = dict(launches=n, us_per_launch=gpu_ms * 1e3 / max(n - 0, 1))
    if reads:
        r.update(sm_mhz_mean=float(np.mean([x[0] for x in reads])), sm_mhz_min=int(min(x[0] for x in reads)),
                 power_w_mean=float(np.mean([x[1] for x in reads])), power_w_max=float(max(x[1] for x in reads)),
                 throttle_reasons=sorted({x[2] for x in reads}), n_reads=len(reads))
    return r

def host_path_bench(T, rng, n_round, pr=None, label="p"):
    # key-to-host-digest wall time of the arena v1 honest kernel by two host paths, interleaved per sample (order
    # alternating): "python" = V1.go then V1.result (one 264-B async copy into pinned memory by torch, stream sync, numpy);
    # "pinned_sync" = launch_sync (launch, one 136-B cudaMemcpyAsync into page-locked memory, one sync, all in C++).
    v = V1(T["s5"], labels="v1")
    ok = True
    for K in [rng.bytes(32) for _ in range(2)]:     # both paths against the reference
        ref = ref_sparse(T["s5"], 128, K, "v1")[0]
        a = v.run(K); b = v.run_sync(key_q(K))
        ok &= a[0] == ref and a[1] == 0 and b[0] == ref and b[1] == 0 and b[2] == 0
        if pr is not None: log(dict(kind="verify", **pr, entry="hostpath", param=K.hex(), got=b[0], ref=ref, err=b[1], match=ok))
    say(f"host paths {label}: both against the reference {'OK' if ok else 'FAIL'}")
    out = {"python": [], "pinned_sync": []}; rounds = []
    for rnd in ("a", "b"):
        keys = [rng.bytes(32) for _ in range(n_round + 50)]
        qs = [key_q(K) for K in keys]
        for j in range(50): v.run_sync(qs[n_round + j]); v.go(keys[n_round + j]); v.result()       # warm-up
        last = {}
        for j in range(n_round):
            for path in (("python", "pinned_sync") if j % 2 == 0 else ("pinned_sync", "python")):
                K = keys[j] if path == "python" else rng.bytes(32)
                q = key_q(K)
                torch.cuda.synchronize()
                if path == "python":
                    c0 = time.perf_counter(); v.go(K); r = v.result(); c1 = time.perf_counter()
                else:
                    c0 = time.perf_counter(); r = v.run_sync(q); c1 = time.perf_counter()
                out[path].append((c1 - c0) * 1e6); last[path] = (K, r)
            rounds.append(rnd)
        for path, (K, r) in last.items():            # the last sample of each path and round against the reference
            ref = ref_sparse(T["s5"], 128, K, "v1")[0]; m = r[0] == ref and r[1] == 0
            ok &= m
            if pr is not None: log(dict(kind="verify_timed", **pr, entry=f"hostpath_{path}", round=rnd, param=K.hex(), got=r[0], ref=ref, match=m))
    return out, rounds, ok

def jstats(ts):
    a = np.asarray(ts, dtype=np.float64); med = float(np.median(a))
    over = np.nonzero(a > 1.05 * med)[0]
    runs = int(np.sum(np.diff(over) > 1)) + 1 if over.size else 0
    longest, cur = 0, 0
    for i in range(over.size):
        cur = cur + 1 if i and over[i] == over[i - 1] + 1 else 1; longest = max(longest, cur)
    return dict(n=int(a.size), mean=float(a.mean()), sd=float(a.std(ddof=1)), min=float(a.min()), median=med,
                p99=float(np.percentile(a, 99)), p999=float(np.percentile(a, 99.9)), max=float(a.max()),
                above_med_1pct=float((a > 1.01 * med).mean()), above_med_2pct=float((a > 1.02 * med).mean()),
                above_med_5pct=float((a > 1.05 * med).mean()), above_med_10pct=float((a > 1.10 * med).mean()),
                within_half_pct=float((np.abs(a - med) <= 0.005 * med).mean()),
                decile_medians=[float(np.median(c)) for c in np.array_split(a, 10)],
                over5_count=int(over.size), over5_runs=runs, over5_longest_run=longest,
                over5_positions=[int(x) for x in over[:50]])

def ratio_stats(h, t):
    h, t = np.asarray(h, np.float64), np.asarray(t, np.float64)
    r = h / t
    return dict(median=float(np.median(r)), p99=float(np.percentile(r, 99)), p1=float(np.percentile(r, 1)),
                mean=float(r.mean()), min=float(r.min()), max=float(r.max()), ratio_of_medians=float(np.median(h) / np.median(t)),
                ratio_of_means=float(h.mean() / t.mean()))

def log(rec):
    os.makedirs(os.path.dirname(RESULTS), exist_ok=True)
    line = (json.dumps(dict(module="rt_v1", **rec, job=JOB, time=time.strftime("%Y-%m-%dT%H:%M:%S"))) + "\n").encode()
    fd = os.open(RESULTS, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        fcntl.lockf(fd, fcntl.LOCK_EX)
        v = memoryview(line)
        while v: n = os.write(fd, v); v = v[n:]
    finally:
        fcntl.lockf(fd, fcntl.LOCK_UN); os.close(fd)

def pstr(p):
    return p.hex() if isinstance(p, (bytes, bytearray)) else f"{p:016x}"

def verify(E, param, label, logrec=None):
    # one response against the reference (and the units check for read-only kernels without a response)
    got, err = E.run(param)
    ok, ref = err == 0, None
    if E.ref is not None:
        r0 = time.time(); ref = E.ref(param); rs = time.time() - r0
        ok = ok and got == ref
    else: rs = 0.0
    if logrec is not None:
        log(dict(kind="verify", **logrec, entry=E.name, param=pstr(param), got=got if not isinstance(got, int) else f"{got:016x}",
                 ref=ref if not isinstance(ref, int) else f"{ref:016x}", err=err, match=ok, ref_s=rs))
    say(f"verify {label} {E.name:28s} {pstr(param)[:16]}: {'OK  ' if ok else 'FAIL'} got {str(got)[:18]} ref {str(ref)[:18]} err={err}")
    return ok

# ------------------------------------------------------------------------------------------------ tables from tensors
SHAPES, KINDS, LAYERS = rt_honest.SHAPES, rt_honest.KINDS, rt_honest.LAYERS
SMALL5 = {"gate": (20, 5120), "up": (20, 5120), "down": (4, 25600)}         # v1_reference's NS = 20 shapes
FILLER_SEED = rt_honest.FILLER_SEED

def tables(ts):
    return dict(s5=SegTable(ts, 5120), s25=SegTable(ts, 2560), nat=core.Table(tensors=ts))

def arena_tables(arena, tensor_bytes):
    # one (rows, 5120) uint8 allocation holding the 384 (or 3 L) tensors in table order; host checks as SegTable's
    if not (arena.is_cuda and arena.dtype == torch.uint8 and arena.dim() == 2 and arena.shape[1] == 5120
            and arena.is_contiguous() and arena.storage_offset() == 0 and arena.data_ptr() % 256 == 0
            and arena.untyped_storage().nbytes() == arena.numel() and tensor_bytes % 5120 == 0
            and arena.numel() % tensor_bytes == 0 and (arena.numel() // tensor_bytes) % 3 == 0):
        raise ValueError("arena: not an exact aligned contiguous uint8 (rows, 5120) allocation")
    return dict(s5=SegTable([arena], 5120, tensor_rows=tensor_bytes // 5120),
                s25=SegTable([arena], 2560, tensor_rows=tensor_bytes // 2560))

def arena_from(ts):
    # the same bytes in one allocation (table order); the caller frees ts afterwards
    nb = ts[0].numel()
    if any(t.numel() != nb or t.dtype != torch.uint8 for t in ts): raise ValueError("arena: unequal tensors")
    arena = torch.empty((len(ts) * nb // 5120, 5120), dtype=torch.uint8, device="cuda")
    flat = arena.view(-1)
    for i, t in enumerate(ts): flat[i * nb:(i + 1) * nb].copy_(t.view(-1))
    torch.cuda.synchronize()
    return arena, nb

def arena_load_codes(order):
    # the declared codes straight into one allocation (the per-tensor layout would not fit next to it)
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

def last_ok(E, param, label, logrec=None):
    # the launcher's current output (its last timed launch) against the reference for that sample's key or seed
    torch.cuda.synchronize()
    got, err = E.last(param) if getattr(E, "last_takes_param", False) else E.last()
    ok = err == 0
    ref = None
    if E.ref is not None: ref = E.ref(param); ok = ok and got == ref
    if logrec is not None:
        log(dict(kind="verify_timed", **logrec, entry=E.name, param=pstr(param), got=got if not isinstance(got, int) else f"{got:016x}",
                 ref=ref if not isinstance(ref, int) else f"{ref:016x}", err=err, match=ok))
    say(f"last timed {label} {E.name:28s}: {'OK' if ok else 'FAIL'} err={err}")
    return ok

# ------------------------------------------------------------------------------------------------ check
def check():
    h0 = module_hash(__file__)
    say(f"BRINGUP rt_v1 hash {h0[:12]}; pinned: " + ", ".join(f"{os.path.basename(p)} {h[:12]}" for p, h in PINS.items()))
    if not V.test_vectors(): print("BRINGUP FAILED (BLAKE3 test vectors)"); raise SystemExit(1)
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(b"rt_v1 check").digest()[:8], "little"))
    fails = []
    def need(ok, what):
        if not ok: fails.append(what); say(f"FAIL {what}")
        return ok
    for _ in range(100):                                            # host helpers
        k0 = int.from_bytes(rng.bytes(8), "little")
        need(V.mix64_py((core_seed(k0) + GOLD) & M64) == k0, "core_seed")
    ext()
    # ---- small table: 384 tensors with the real row lengths, NS = 20 segments of 5,120 B per tensor
    ts = rt_honest.make_filler(SMALL5, LAYERS, FILLER_SEED + 7)
    rt_honest.check_tensors(ts, SMALL5, LAYERS)
    T = tables(ts)
    tsc = [t.cpu() for t in ts]
    flat, base = V.flat_table(tsc)
    for i in range(2):                                              # the references agree with each other
        K = rng.bytes(32)
        r_np = V.ref_np(tsc, 20, K)[0].hex()
        need(ref_sparse(T["s5"], 128, K, "v1")[0] == r_np == ref_flat(flat, base, 20, 5120, 128, K, "v1"), "ref v1 sparse")
        rb = V.ref_np(tsc, 20, K, bulk=True)[0].hex()
        need(ref_bulk(T["s5"], K)[0] == rb == ref_flat(flat, base, 20, 5120, 128, K, "v1", bulk=True), "ref v1 bulk")
        need(ref_sparse(T["s25"], 64, K, "modeS")[0] == ref_flat(flat, base, 40, 2560, 64, K, "modeS"), "ref mode S")
        for k in (2, 5):
            need(ref_sparse(T["s5"], 128, K, "chain", rounds=k)[0] == ref_flat(flat, base, 20, 5120, 128, K, "chain", rounds=k), f"ref chain k{k}")
        for S in (37, 1000):
            need(ref_sparse(T["s5"], 128, K, "v1", S=S)[0] == ref_flat(flat, base, 20, 5120, 128, K, "v1", S=S), f"ref subset {S}")
    for S in (1000, 10 ** 6):                                       # GPU subset rows = numpy rule
        k0 = int.from_bytes(rng.bytes(8), "little")
        need(np.array_equal(subset_rows_t(k0, S, T["s5"].N).cpu().numpy(), np.sort(subset_G(k0, S, T["s5"].N)).astype(np.int32)), "subset rows torch")
    say(f"references agree ({len(fails)} failures so far)")
    drive_all(T, rng, "small", dshift=0, need=need)
    drive_arena(ts, T, rng, "small", 0, need)
    del T, ts, tsc, flat; torch.cuda.empty_cache()
    # ---- the first 9 layers at full size (2 groups; 691,200 segments: persistent grids stride, rounds > grid)
    ts = rt_honest.make_filler(SHAPES, 9, FILLER_SEED + 8)
    rt_honest.check_tensors(ts, SHAPES, 9)
    T = tables(ts)
    drive_all(T, rng, "full_L9", dshift=4, need=need)
    drive_arena(ts, T, rng, "full_L9", 4, need)
    del T, ts; torch.cuda.empty_cache()
    if fails: print(f"BRINGUP FAILED: {len(fails)} failures: {fails[:10]}", flush=True); raise SystemExit(1)
    if module_hash(__file__) != h0: print("BRINGUP ABORTED: source changed during the run"); raise SystemExit(1)
    print("CHECK PASS", flush=True)

def drive_arena(ts, T, rng, tname, dshift, need):
    # stage f: the per-tensor part on T, then the same bytes copied into one arena allocation; the references of both
    # layouts must agree, and every kernel must match them in both
    drive_all(T, rng, tname, dshift, need, stages="f", parts=["tensors"])
    arena, nb = arena_from(ts)
    TA = arena_tables(arena, nb)
    for i in range(2):
        K = rng.bytes(32)
        need(ref_sparse(TA["s5"], 128, K, "v1")[0] == ref_sparse(T["s5"], 128, K, "v1")[0], f"{tname} arena reference")
    drive_all(TA, rng, tname + "_arena", dshift, need, stages="f", parts=["arena"])
    for i in range(2):                                 # the 2,560-byte arena view gives the per-tensor mode S answer
        K = rng.bytes(32)
        need(ref_sparse(TA["s25"], 64, K, "modeS")[0] == ref_sparse(T["s25"], 64, K, "modeS")[0], f"{tname} arena mode S reference")
    drive_all(TA, rng, tname + "_arena", dshift, need, stages="gh")
    hp, rnds, okp = host_path_bench(TA, rng, 2, None, tname)
    need(okp and len(hp["pinned_sync"]) == 4, f"{tname} host paths")
    del TA, arena; torch.cuda.empty_cache()

def drive_all(T, rng, tname, dshift, need, stages="abcde", parts=None):
    # every stage's kernels through the same builders and the same bench() that measure uses
    for stage in stages:
        for part in (parts or STAGE_PARTS[stage]):
            entries = stage_entries(stage, T, part)
            for E in entries:
                for p in (both_modes(rng) if getattr(E, "keep_params", False) else gen_params(E, rng, 2)):
                    need(verify(E, p, f"{tname} {stage}{part or ''}"), f"{tname} {stage} {part} {E.name}")
                    if E.ucheck: need(E.ucheck(p, dshift), f"{tname} {stage} {part} {E.name} units")
                say(f"{tname} {stage}{part or ''} {E.name}: {E.info}")
            def hook(rnd, last):
                for E in entries: need(last_ok(E, last[E.name], f"{tname} {stage}{part or ''} round {rnd}"), f"{tname} {stage} {part} {E.name} timed")
            bench(entries, 2, 2.0, rng, nwarm=2, after_round=hook)
            del entries; torch.cuda.empty_cache()

# ------------------------------------------------------------------------------------------------ measure
def measure(a):
    if bool(a.filler) == bool(a.codes): raise SystemExit("measure: give exactly one of --filler and --codes DIR")
    t0 = time.time()
    tag = a.tag or ("filler" if a.filler else os.path.basename(os.path.normpath(a.codes)))
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(f"rt_v1 {tag} {a.stage} {JOB} {time.time()}".encode()).digest()[:8], "little"))
    src = dict(data="filler", filler_seed=FILLER_SEED)
    if a.codes:
        order, how = rt_honest.codes_files(a.codes, a.index)
        say(f"codes: 384 files from {how}")
        src = dict(data="codes", codes_dir=os.path.abspath(a.codes), codes_source=how,
                   manifest_sha256=_sha256(os.path.join(a.codes, "manifest.json")))
        if a.stage not in ("g", "h", "p"): ts = rt_honest.load_codes(order)
    elif a.stage not in ("g", "h", "p"):
        ts = rt_honest.make_filler(SHAPES, LAYERS, FILLER_SEED)
    if a.stage in ("g", "h", "p"):                                   # arena layout throughout
        if a.codes: arena, nb = arena_load_codes(order)
        else:
            tsf = rt_honest.make_filler(SHAPES, LAYERS, FILLER_SEED); arena, nb = arena_from(tsf); del tsf
            torch.cuda.empty_cache()
        ts = None
        T = arena_tables(arena, nb)
        assert T["s5"].N == 9_830_400 and T["s25"].N == 19_660_800 and T["s5"].M == 1 and T["s5"].ngrp == 16
        assert arena.numel() == 50_331_648_000
    else:
        rt_honest.check_tensors(ts, SHAPES, LAYERS)
        T = tables(ts)
        assert T["s5"].N == 9_830_400 and T["s25"].N == 19_660_800 and T["nat"].n_bytes == 50_331_648_000
    dev = torch.cuda.get_device_properties(0)
    run = dict(kind="run", tag=tag, stage=a.stage, **src, module_hash=module_hash(__file__),
               pins={os.path.relpath(p, ROT): h for p, h in {**PINS, **PINS2}.items()}, gpu=torch.cuda.get_device_name(0),
               gpu_uuid=str(getattr(dev, "uuid", "")), torch=torch.__version__, load_s=time.time() - t0, nsamp=NSAMP)
    log(run)
    say(f"table {tag} ({src['data']}) loaded in {run['load_s']:.0f}s; GPU {run['gpu']} {run['gpu_uuid']}; stage {a.stage}")
    rec0 = dict(tag=tag, stage=a.stage)
    allok = True
    for part in (a.parts.split(",") if a.parts else STAGE_PARTS[a.stage]):
        if part not in STAGE_PARTS[a.stage]: raise SystemExit(f"unknown part {part} of stage {a.stage}")
        if part == "arena":                                          # stage f, second phase: one 50.33 GB allocation
            import gc
            E = H = X = None                                         # loop variables still held the last entries
            del T, ts; gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache()
            left = torch.cuda.memory_allocated()
            say(f"per-tensor layout freed: {left / 1e9:.2f} GB still allocated")
            if left > 4e9: raise RuntimeError("the per-tensor layout is still allocated; not building the arena")
            t1 = time.time()
            if a.codes: arena, nb = arena_load_codes(order)
            else:
                tsf = rt_honest.make_filler(SHAPES, LAYERS, FILLER_SEED); arena, nb = arena_from(tsf); del tsf
                torch.cuda.empty_cache()
            T = arena_tables(arena, nb)
            assert T["s5"].N == 9_830_400 and T["s5"].M == 1 and T["s5"].ngrp == 16 and arena.numel() == 50_331_648_000
            log(dict(kind="arena", **rec0, base=f"{arena.data_ptr():#x}", bytes=arena.numel(), load_s=time.time() - t1))
            say(f"arena: one allocation of {arena.numel()} bytes at {arena.data_ptr():#x}, loaded in {time.time() - t1:.0f}s")
        if part == "hostpath":                                       # stage p: host paths only
            pr = dict(rec0, part=part)
            hp, rnds, okp = host_path_bench(T, rng, NSAMP["p"], pr)
            allok &= okp
            for path, ts_ in hp.items():
                st_ = jstats(ts_)
                ra = [t for t, x in zip(ts_, rnds) if x == "a"]; rb = [t for t, x in zip(ts_, rnds) if x == "b"]
                log(dict(kind="samples", **pr, entry=f"hostpath_{path}", role="honest", times_us=ts_, rounds=rnds))
                log(dict(kind="summary", **pr, entry=f"hostpath_{path}", role="honest", kernel="v1 honest, arena, key-to-host",
                         **st_, median_a=float(np.median(ra)), median_b=float(np.median(rb)), mean_a=float(np.mean(ra)), mean_b=float(np.mean(rb))))
                say(f"host path {path:12s}: median {st_['median']:.2f} mean {st_['mean']:.2f} sd {st_['sd']:.2f} p99 {st_['p99']:.2f} "
                    f"p99.9 {st_['p999']:.2f} max {st_['max']:.2f} us; >2% {st_['above_med_2pct']:.3f} >5% {st_['above_med_5pct']:.3f}")
            rs = ratio_stats(hp["pinned_sync"], hp["python"])
            log(dict(kind="ratio", **pr, honest="hostpath_pinned_sync", other="hostpath_python", other_role="honest", **rs))
            say(f"pinned_sync / python per sample: median {rs['median']:.4f} p99 {rs['p99']:.4f}")
            continue
        entries = stage_entries(a.stage, T, part)
        pr = dict(rec0, part=part)
        for E in entries: log(dict(kind="config", **pr, entry=E.name, role=E.role, **E.info))
        ok = True                                                    # ---- 3 fresh keys per kernel against the reference
        for E in entries:
            for p in (both_modes(rng, 2) if getattr(E, "keep_params", False) else gen_params(E, rng, 3)):
                ok &= verify(E, p, f"{a.stage}{part or ''}", pr)
                if E.ucheck:
                    u = E.ucheck(p, 10); ok &= u
                    log(dict(kind="verify_units", **pr, entry=E.name, param=pstr(p), match=u, dshift=10))
        if not ok:
            print("MEASURE ABORTED: a response disagrees with its reference; nothing timed", flush=True); raise SystemExit(1)
        n = NSAMP[part if part in ("long", "mix") else a.stage]
        def hook(rnd, last):
            nonlocal allok
            for E in entries: allok &= last_ok(E, last[E.name], f"{a.stage}{part or ''} round {rnd}", dict(pr, round=rnd))
        tb = time.time()
        res = bench(entries, n, 300.0, rng, after_round=hook)
        say(f"timed {a.stage}{part or ''}: {len(entries)} kernels x {2 * n} samples in {time.time() - tb:.0f}s")
        for E in entries:                                            # the mix: split its samples by the drawn type
            if not getattr(E, "keep_params", False): continue
            r = res[E.name]
            modes = [mode_of(K) for K in r["all_params"]]
            t = np.asarray(r["times"])
            for M, nm, alone in ((1, "v1_sparse", "v1_honest"), (0, "mode_S", "S_honest")):
                sel = np.asarray(modes) == M
                if not sel.any(): continue
                js = jstats(t[sel])
                am = float(np.median(res[alone]["times"])) if alone in res else None
                log(dict(kind="mix_split", **pr, entry=E.name, mode=nm, share=float(sel.mean()), alone=alone,
                         alone_median=am, median_over_alone=(js["median"] / am) if am else None,
                         modes=[int(x) for x in modes], **js))
                say(f"mix {nm}: {int(sel.sum())} samples ({sel.mean():.3f}), median {js['median']:.2f} p99 {js['p99']:.2f} "
                    f"max {js['max']:.2f}; alone median {am:.2f} -> ratio {js['median'] / am:.4f}")
            nsb = ext().mode_bit_ns(100000)
            log(dict(kind="mode_bit_host", **pr, ns_per_call=nsb))
            say(f"mode bit on the host: {nsb:.0f} ns per call (one BLAKE3 compression in C++)")
        st = {}
        for E in entries:
            r = res[E.name]
            st[E.name] = jstats(r["times"])
            ra = [t for t, x in zip(r["times"], r["rounds"]) if x == "a"]; rb = [t for t, x in zip(r["times"], r["rounds"]) if x == "b"]
            log(dict(kind="samples", **pr, entry=E.name, role=E.role, times_us=r["times"], rounds=r["rounds"], warmups=r["warmups"]))
            log(dict(kind="summary", **pr, entry=E.name, role=E.role, kernel=E.info.get("kernel"), **st[E.name],
                     median_a=float(np.median(ra)), median_b=float(np.median(rb)), mean_a=float(np.mean(ra)), mean_b=float(np.mean(rb))))
        print(f"\n{'entry':30s} {'n':>5s} {'mean':>9s} {'sd':>7s} {'min':>9s} {'median':>9s} {'p99':>9s} {'p99.9':>9s} {'max':>9s} "
              f"{'>1%':>6s} {'>2%':>6s} {'>5%':>6s} {'>10%':>6s}  med a/b", flush=True)
        for E in entries:
            s_ = st[E.name]; r = res[E.name]
            ma = np.median([t for t, x in zip(r["times"], r["rounds"]) if x == "a"]); mb = np.median([t for t, x in zip(r["times"], r["rounds"]) if x == "b"])
            print(f"{E.name:30s} {s_['n']:5d} {s_['mean']:9.2f} {s_['sd']:7.2f} {s_['min']:9.2f} {s_['median']:9.2f} {s_['p99']:9.2f} "
                  f"{s_['p999']:9.2f} {s_['max']:9.2f} {s_['above_med_1pct']:6.3f} {s_['above_med_2pct']:6.3f} {s_['above_med_5pct']:6.3f} "
                  f"{s_['above_med_10pct']:6.3f}  {ma:.2f}/{mb:.2f}", flush=True)
        print(flush=True)
        for H in entries:
            if H.role not in ("honest", "diag"): continue
            for X in entries:
                if X.role in ("honest", "diag"): continue
                rs = ratio_stats(res[H.name]["times"], res[X.name]["times"])
                log(dict(kind="ratio", **pr, honest=H.name, other=X.name, other_role=X.role, **rs))
                print(f"ratio {H.name:30s} / {X.name:30s}: per-sample median {rs['median']:.4f} p99 {rs['p99']:.4f}; "
                      f"medians {rs['ratio_of_medians']:.4f}", flush=True)
        for E in entries:                                            # back-to-back bursts with NVML readings
            b = burst(E, rng)
            log(dict(kind="burst", **pr, entry=E.name, role=E.role, **b))
            say(f"burst {E.name:30s} {b.get('us_per_launch', 0):9.2f} us/launch, SM {b.get('sm_mhz_mean', 0):.0f} MHz "
                f"(min {b.get('sm_mhz_min', 0)}), {b.get('power_w_mean', 0):.0f} W (max {b.get('power_w_max', 0):.0f}), "
                f"throttle {b.get('throttle_reasons')}")
        # host round trip of the honest kernels: key packing + launch + sync + 32-byte digest copy (wall clock)
        for H in entries:
            if H.role != "honest": continue
            ps = gen_params(H, rng, 200); ws_ = []
            for p in ps:
                torch.cuda.synchronize(); c0 = time.perf_counter()
                if H.obj is not None: H.obj.go(p); out = H.obj.result()
                else: H.go(p); out = H.result(p)
                ws_.append((time.perf_counter() - c0) * 1e6)
            allok &= out[1] == 0
            log(dict(kind="host_roundtrip", **pr, entry=H.name, **jstats(ws_), times_us=ws_))
            say(f"host round trip {H.name}: median {np.median(ws_):.1f} us, p99 {np.percentile(ws_, 99):.1f} us (key packing, launch, sync, digest copy)")
        for E in entries:                                            # error flags after everything
            e = (E.last(res[E.name]["params"][-1]) if getattr(E, "last_takes_param", False) else E.last())[1]
            if e: allok = False; say(f"ERROR FLAG {E.name}: {e}")
        del entries, res; torch.cuda.empty_cache()
    if not allok: print("MEASURE WARNING: an error flag or a timed response was wrong", flush=True); raise SystemExit(1)
    say(f"measure done ({time.time() - t0:.0f}s)")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("check", "measure"))
    ap.add_argument("--stage", choices=tuple("abcdefghp"), default="a")
    ap.add_argument("--filler", action="store_true")
    ap.add_argument("--codes")
    ap.add_argument("--index")
    ap.add_argument("--tag", default="")
    ap.add_argument("--parts", default="")
    a = ap.parse_args()
    if a.mode == "check": check()
    else: measure(a)

// pause_bench kernels and host glue (cr_pause_kernels in the private tree; README.md).
// Microbenchmarks of the lowest-latency ways to pause ongoing inference on an H100 and launch the memory challenge.
//
// The challenge is the lane chain's frozen mode 15 `nomix_ii` (source 5f6bbcf5343c): lane_chain_kernels.cuh of
// memory_challenges/lane_chain (the measured build compiled cr_pause_chain.cuh, a byte-identical copy of it), included
// here with __global__ mapped to __device__ __forceinline__, so that its three kernels (cc_chain, cc_b3_leaf,
// cc_b3_tree) become device functions that the wrappers below call unchanged. The wrappers only add: a %globaltimer
// stamp and %smid at each CTA's start and end, the nonce read once from host-mapped memory by the first CTA of a graph
// or pre-armed launch (built before the nonce exists) and broadcast to the other CTAs through device memory (revision
// 2: host-mapped reads by many CTAs serialise at ~1 us each), two monotonic counters (CTAs started, CTAs finished; the
// sequence number is derived from the started counter; the last finisher clears the cooperative pause flag and writes
// pause_done), and the response published to host-mapped memory.
// Memory safety: every buffer is allocated and size-checked on the host (pause_bench.py); the wrappers index ts[4*block
// + 0..3] with block < grid (ts holds 4*grid u64) and cnt[0..15]; host-mapped control words are read with acquire.sys
// loads and written with release.sys stores. Spin-waits (calibration, armed wait, cooperative GEMM) are bounded by a
// %globaltimer timeout; on timeout they set an error bit and return. No traps, no device asserts.
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>
#include <time.h>
#include <vector>
#include <cstring>

#pragma push_macro("__global__")
#pragma push_macro("__launch_bounds__")
#undef __global__
#define __global__ __device__ __forceinline__
#undef __launch_bounds__
#define __launch_bounds__(...)
#include "lane_chain_kernels.cuh"     // memory_challenges/lane_chain (on the include path)
#pragma pop_macro("__launch_bounds__")
#pragma pop_macro("__global__")

// ------------------------------------------------------------------------------------------------ device helpers
__device__ __forceinline__ u64 cp_gt() { u64 t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ u32 cp_smid() { u32 s; asm volatile("mov.u32 %0, %%smid;" : "=r"(s)); return s; }
__device__ __forceinline__ u32 cp_ld_acq32(const u32* p) {
  u32 v; asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ u64 cp_ld_acq64(const u64* p) {
  u64 v; asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ u32 cp_ld_rlx32(const u32* p) {
  u32 v; asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ void cp_st_rel32(u32* p, u32 v) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ u32 cp_ld_acq_gpu32(const u32* p) {      // device memory, GPU scope
  u32 v; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ void cp_st_rel_gpu32(u32* p, u32 v) {
  asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

// host-mapped control block (pinned, cudaHostAllocMapped); one per Pauser
struct CpCtl {
  u64 nonce;            // host: nonce of the next challenge (graph / armed launches read it at CTA start)
  u32 seq;              // host: sequence number of the next challenge (graph launches)
  u32 go;               // host: armed launches wait until go >= their sequence number
  u32 abort_;           // host: 1 = armed launches return without work (disarm)
  u32 done;             // GPU: sequence number of the last published response
  u32 err;              // GPU: error bits (1 armed-wait timeout, 2 calibration timeout, 4 skipped challenge,
                        //      8 sequence mismatch, 16 broadcast-wait timeout)
  u32 pause_req;        // unused since revision 2 (the cooperative pause flag is cnt[5], device memory)
  u32 resp[8];          // GPU: response words of challenge `done`
  u64 t_done;           // GPU: %globaltimer when the response was published
  u32 cal_flag, cal_ack;
  u32 pad[16];
};

// ------------------------------------------------------------------------------------------ challenge wrappers
struct CpArgs {
  CpCtl* ctl;           // host-mapped control block (device view), or nullptr
  int from_ctl;         // 1: nonce from ctl (read once by the leader CTA, broadcast in device memory); 0: a.key
  int armed;            // 1: skip unless ctl->go >= seq and ctl->abort_ == 0 (the armed wait ended by timeout/abort)
  u32 seq;              // expected sequence number (0: graph launch, derived from cnt[0] only)
  u32 grid;
  u64* keyout;          // device u64[2]: [0] key for the hash kernels, [1] %globaltimer at the end of the main kernel
  u64* ts;              // device u64[4 * grid]: start, end, smid, 0
  u32* cnt;             // device u32[16]: 0 CTAs started (cumulative), 1 CTAs finished (cumulative), 2 pause_done,
                        //   3 skip flag of the current challenge, 4 seq of the current challenge, 5 cooperative pause
                        //   flag (1 = paused; set in stream order before the challenge, cleared by its last CTA),
                        //   6 leader broadcast (seq whose key/skip are published), 7 / 9 cooperative hash-phase
                        //   yield claims for the leaf / tree kernel (cumulative; cp_tree resets the allowances),
                        //   8 leaf CTAs finished (cumulative), 10..15 unused
};
#define CP_HASH_YIELDS 2u          // wave 2 (tree, 1 CTA): GEMM CTAs per challenge that free their SM slot; wave 1
                                   // (leaf) frees one slot per leaf CTA (revision 4d: a leaf CTA's 33 KB of shared
                                   // memory fits beside one GEMM CTA only once per freed slot)
#define CP_HASH_DELAY_NS 8000ull   // wave 1 8 us after the main kernel's end (leaf queued by then), wave 2 8 us after
                                   // the leaf kernel's CTAs are done (tree queued by then)
#define CP_BCAST_TIMEOUT_NS 100000000ull

template <int B>
__global__ void __launch_bounds__(256, 4) cp_chal(ChainArgs a, CpArgs p) {
  __shared__ u64 s_key, s_t0;                    // the start stamp lives in shared memory (no register held across)
  __shared__ u32 s_skip, s_seq;
  if (threadIdx.x == 0) {
    s_t0 = cp_gt();
    // CTAs of challenge s (s = 1, 2, ... on this Pauser) take cnt[0] values (s-1)*grid .. s*grid-1 (the stream
    // serialises challenges; disarmed launches run through here too), so the sequence number needs no host read
    const u32 old = atomicAdd(&p.cnt[0], 1u);
    const u32 seq = old / p.grid + 1u;
    u64 key = a.key; u32 skip = 0u;
    const bool leader = (old % p.grid) == 0u;    // first CTA of this challenge to start
    if (p.seq != 0u && p.seq != seq && leader && p.ctl != nullptr) atomicOr(&p.ctl->err, 8u);
    if (p.ctl != nullptr && p.from_ctl) {
      if (leader) {                              // one host-mapped read of the nonce (and go / abort if armed)
        key = cc_mix64(cp_ld_acq64(&p.ctl->nonce) + CC_GOLD);
        if (p.armed) skip = (cp_ld_acq32(&p.ctl->go) < seq || cp_ld_acq32(&p.ctl->abort_) != 0u) ? 1u : 0u;
        p.keyout[0] = key; p.cnt[3] = skip; p.cnt[4] = seq;
        cp_st_rel_gpu32(&p.cnt[6], seq);         // publish key / skip to the other CTAs (device memory)
      } else {                                   // wait (bounded) for the leader's broadcast, device memory only
        bool ok = true;
        while (cp_ld_acq_gpu32(&p.cnt[6]) < seq) {
          if (cp_gt() - s_t0 > CP_BCAST_TIMEOUT_NS) { ok = false; break; }
        }
        if (ok) { key = *(volatile const u64*)p.keyout; skip = *(volatile const u32*)&p.cnt[3]; }
        else { skip = 1u; atomicOr(&p.ctl->err, 16u); }
      }
    } else if (leader) { p.keyout[0] = key; p.cnt[3] = 0u; p.cnt[4] = seq; }
    s_key = key; s_skip = skip; s_seq = seq;
  }
  __syncthreads();
  if (!s_skip) {
    ChainArgs b = a; b.key = s_key;
    cc_chain<B, 15, false, 4, 8>(b);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    const u64 t1 = cp_gt();
    u64* q = p.ts + 4ull * blockIdx.x;
    q[0] = s_t0; q[1] = t1; q[2] = cp_smid(); q[3] = s_seq;
    __threadfence();
    const u32 f = atomicAdd(&p.cnt[1], 1u);
    if (f + 1u == s_seq * p.grid) {              // last CTA of challenge s_seq: main kernel done
      p.keyout[1] = cp_gt();                     // revision 4b: end stamp for the GEMM's hash-phase yield delay,
      __threadfence();
      atomicExch(&p.cnt[5], 0u);                 // then the cooperative pause flag is cleared (pause_done: cp_tree)
    }
  }
}

__global__ void __launch_bounds__(32) cp_leaf(const uint4* __restrict__ msg, u64 L, const u64* keyp, u32* cnt,
                                              u32 nchunks, u32* cvs, u32* resp) {
  if (cnt[3] == 0u) cc_b3_leaf(msg, L, keyp[0], nchunks, cvs, resp);   // skipped challenge: no work (uniform)
  __syncthreads();
  if (threadIdx.x == 0) { __threadfence(); atomicAdd(&cnt[8], 1u); }   // leaf CTAs finished (revision 4c)
}

// top-level tree (one CTA): response, then %globaltimer, response and done published to the host-mapped block; then
// the hash-phase yield allowances are reset and pause_done cnt[2] = seq (revision 4d)
__global__ void __launch_bounds__(512) cp_tree(const u32* __restrict__ in, u32 n, const u64* keyp, u32* cnt,
                                               u32* out, CpCtl* ctl, u64* tend) {
  const bool skip = cnt[3] != 0u;
  if (!skip) cc_b3_tree(in, n, keyp[0], 1, out);
  __syncthreads();
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    const u64 t = cp_gt();
    tend[0] = t;
    if (ctl != nullptr) {
      #pragma unroll
      for (int k = 0; k < 8; k++) ctl->resp[k] = skip ? 0u : out[k];
      ctl->t_done = t;
      if (skip) atomicOr(&ctl->err, 4u);
      __threadfence_system();
      cp_st_rel32(&ctl->done, cnt[4]);
    }
    // revision 4d: response published: reset the hash-phase yield allowances (wave 1: one per leaf CTA), then
    // pause_done = seq
    atomicExch(&cnt[7], cnt[4] * ((n + 31u) / 32u));
    atomicExch(&cnt[9], cnt[4] * CP_HASH_YIELDS);
    __threadfence();
    atomicExch(&cnt[2], cnt[4]);
  }
}

// pre-armed wait kernel (Amodo's "pre-armed chain" style): one thread spins on the host-mapped go word with
// __nanosleep between polls; bounded by timeout_ns (then error bit 1, and the challenge wrapper skips its work)
__global__ void __launch_bounds__(32) cp_armwait(CpCtl* ctl, u32 seq, u64 timeout_ns, u32 sleep_ns, u32* pflag) {
  if (threadIdx.x != 0) return;
  const u64 t0 = cp_gt();
  for (;;) {
    if (cp_ld_acq32(&ctl->abort_) != 0u) return;
    if (cp_ld_acq32(&ctl->go) >= seq) {
      if (pflag != nullptr) atomicExch(pflag, 1u);   // cooperative pause flag (device memory)
      return;
    }
    if (cp_gt() - t0 > timeout_ns) { atomicOr(&ctl->err, 1u); return; }
    if (sleep_ns) __nanosleep(sleep_ns);
  }
}

// host <-> %globaltimer calibration: one thread; for i = 1..n waits for cal_flag == i (bounded), stamps, acks i
__global__ void __launch_bounds__(32) cp_cal(CpCtl* ctl, int n, u64* gts, u64 timeout_ns) {
  if (threadIdx.x != 0) return;
  for (int i = 1; i <= n; i++) {
    const u64 t0 = cp_gt();
    while (cp_ld_acq32(&ctl->cal_flag) != (u32)i) {
      if (cp_gt() - t0 > timeout_ns) { atomicOr(&ctl->err, 2u); return; }
    }
    gts[i - 1] = cp_gt();
    cp_st_rel32(&ctl->cal_ack, (u32)i);
  }
}

// %globaltimer resolution: n consecutive reads by one thread
__global__ void __launch_bounds__(32) cp_gtres(u64* out, int n) {
  if (threadIdx.x != 0) return;
  for (int i = 0; i < n; i++) out[i] = cp_gt();
}

// marker for the workload streams: appends %globaltimer to buf[atomicAdd(ctr, 1)] (dropped past cap)
__global__ void __launch_bounds__(32) cp_mark(u64* buf, u32* ctr, u32 cap, u32 tag) {
  if (threadIdx.x != 0) return;
  const u32 i = atomicAdd(ctr, 1u);
  if (i < cap) { buf[2ull * i] = cp_gt(); buf[2ull * i + 1] = tag; }
}

// ------------------------------------------------------------------------- synthetic persistent GEMM (FP16 mma)
// C[M, N] (f32) = A[M, K] (f16, row-major) x W[N, K]^T (f16, row-major = nn.Linear weight). 128 x 128 tiles, BK = 32,
// 256 threads (8 warps, 2 x 4, warp tile 64 x 32), two cp.async stages, ldmatrix + mma.sync.m16n8k16 (f32 accumulate).
// Persistent: thread 0 takes tiles from an atomic counter until none are left. Cooperative pause (coop = 1), revision 2:
// at every tile boundary thread 0 reads the pause flag cnt[5] (device memory; set in stream order before the challenge
// by cuStreamWriteValue32 or by the armed spin kernel, cleared by the challenge's last CTA). If no tile is left it
// exits. If paused and the challenge is not yet fully resident (cnt[0] < (pause_done + 1) * chal_grid), it exits so
// that its SM is freed, provided at least `reserve` CTAs of the grid have not started yet (they will finish the
// tiles); else it waits (bounded) for the flag to clear. Hash phase (main kernel done, response not yet published,
// pause_done set by cp_tree): one GEMM CTA per leaf CTA exits (within the reserve) CP_HASH_DELAY_NS after the main
// kernel's end (wave 1, for the leaf kernel, queued by then; a leaf CTA's 33 KB of shared memory fits only once beside
// the remaining GEMM CTA of an SM), and CP_HASH_YIELDS more CP_HASH_DELAY_NS after the leaf kernel's CTAs are done
// (wave 2, for the tree kernel; with one wave, check 8, the slot the leaf freed was refilled by a GEMM CTA before the
// tree was queued; with 2 wave-1 exits for 3 leaf CTAs, check 9, the third leaf CTA waited). Without a churn of GEMM CTAs (revision 4, which let
// every CTA exit there, burnt the reserve in microseconds and stalled; check 7). The grid is oversubscribed (ntiles +
// extra CTAs), so CTAs that start after the pause take the remaining tiles: the hardware resumes the GEMM, nothing is redone, no host
// action, and the reserve rule guarantees that every tile is done. Host checks: M % 128 == 0, N % 128 == 0,
// K % 32 == 0, 16-B aligned operands, ntiles = (M / 128) * (N / 128).
#define PG_BM 128
#define PG_BN 128
#define PG_BK 32
#define PG_LD 40
struct PgArgs {
  const __half* A; const __half* W; float* C;
  int M, N, K, ntiles, tiles_n;
  int* tile_ctr;                 // device int[2], zeroed before every launch: [0] next tile, [1] CTAs started
  int coop;
  u32* cnt;                      // challenge counters (device): [0] started, [1] finished, [2] pause_done, [5] pause
                                 //   flag, [7] / [9] hash-phase yield claims (leaf / tree), [8] leaf CTAs finished
  const u64* tmain;              // device: %globaltimer at the end of the challenge's main kernel (keyout[1])
  u32 leaf_ctas;                 // CTAs of the challenge's leaf hash kernel (= wave-1 exits per challenge)
  u32 chal_grid;
  u32 grid, reserve;             // this launch's grid; CTAs that must stay unstarted for an exit on pause
  u32* stats;                    // device u32[8]: 0 tiles done, 1 CTAs exited on pause, 2 waits, 3 wait timeouts,
                                 //                4 CTAs started, 5 CTAs that found no tile, 6 hash-phase yields
  u64 wait_timeout_ns;
};
__device__ __forceinline__ void pg_cp16(void* s, const void* g) {
  const u32 a = (u32)__cvta_generic_to_shared(s);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(a), "l"(g) : "memory");
}
__device__ __forceinline__ void pg_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void pg_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ void pg_ldsm4(u32& r0, u32& r1, u32& r2, u32& r3, const void* s) {
  const u32 a = (u32)__cvta_generic_to_shared(s);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a) : "memory");
}
__device__ __forceinline__ void pg_mma(float (&d)[4], u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__global__ void __launch_bounds__(256, 1) cp_pgemm(PgArgs p) {
  __shared__ __align__(16) __half sA[2][PG_BM * PG_LD];
  __shared__ __align__(16) __half sW[2][PG_BN * PG_LD];
  __shared__ int s_tile;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, wm = w >> 2, wn = w & 3;
  const int KT = p.K / PG_BK;
  if (tid == 0) { atomicAdd(&p.stats[4], 1u); atomicAdd(&p.tile_ctr[1], 1); }
  for (;;) {
    if (tid == 0) {
      int tile = -1;
      bool take = true;
      if (p.coop) {
        if (*(volatile const int*)p.tile_ctr >= p.ntiles) take = false;          // nothing left: exit
        else {
          const u64 t0 = cp_gt(); bool counted = false;
          while (*(volatile const u32*)&p.cnt[5] != 0u) {                        // paused (bounded)
            const u32 target = (*(volatile const u32*)&p.cnt[2] + 1u) * p.chal_grid;
            const bool resident = *(volatile const u32*)&p.cnt[0] >= target;
            const bool can_exit = (u32)*(volatile const int*)&p.tile_ctr[1] + p.reserve <= p.grid;
            if (!resident && can_exit) { tile = -2; take = false; break; }   // free this SM for the challenge
            if (!counted) { atomicAdd(&p.stats[2], 1u); counted = true; }
            if (cp_gt() - t0 > p.wait_timeout_ns) { atomicAdd(&p.stats[3], 1u); break; }
            __nanosleep(500);
          }
          if (take) {                            // hash phase: main kernel done, response not yet published
            const u32 done = *(volatile const u32*)&p.cnt[2];
            const u32 allow1 = (done + 1u) * p.leaf_ctas, allow = (done + 1u) * CP_HASH_YIELDS;
            if (*(volatile const u32*)&p.cnt[1] >= (done + 1u) * p.chal_grid
                && (u32)*(volatile const int*)&p.tile_ctr[1] + p.reserve <= p.grid) {
              if (*(volatile const u32*)&p.cnt[7] < allow1 && atomicAdd(&p.cnt[7], 1u) < allow1) {   // wave 1 (leaf)
                __threadfence();                 // the flag was cleared after the stamp (+ fence) by the last CTA
                const u64 te = *(volatile const u64*)p.tmain;
                while (cp_gt() < te + CP_HASH_DELAY_NS) __nanosleep(500);       // <= 8 us
                tile = -3; take = false;
              } else if (*(volatile const u32*)&p.cnt[9] < allow && atomicAdd(&p.cnt[9], 1u) < allow) {   // wave 2
                const u64 t0w = cp_gt();         // wait (bounded 200 us) until the leaf CTAs are done or published
                while (*(volatile const u32*)&p.cnt[8] < (done + 1u) * p.leaf_ctas
                       && *(volatile const u32*)&p.cnt[2] == done && cp_gt() - t0w < 200000ull) __nanosleep(500);
                const u64 tl = cp_gt();
                while (cp_gt() < tl + CP_HASH_DELAY_NS) __nanosleep(500);       // tree queued by then
                tile = -3; take = false;
              }
            }
          }
        }
      }
      if (take) { tile = atomicAdd(p.tile_ctr, 1); if (tile >= p.ntiles) tile = -1; }
      s_tile = tile;
    }
    __syncthreads();
    const int tile = s_tile;
    if (tile < 0) {
      if (tid == 0) atomicAdd(&p.stats[tile == -2 ? 1 : (tile == -3 ? 6 : 5)], 1u);
      return;
    }
    const int m0 = (tile / p.tiles_n) * PG_BM, n0 = (tile % p.tiles_n) * PG_BN;
    float acc[4][4][4];
    #pragma unroll
    for (int i = 0; i < 4; i++)
      #pragma unroll
      for (int j = 0; j < 4; j++)
        #pragma unroll
        for (int k = 0; k < 4; k++) acc[i][j][k] = 0.f;
    auto load = [&](int st, int k0) {
      #pragma unroll
      for (int i = 0; i < 2; i++) {
        const int c = tid + i * 256, row = c >> 2, col = (c & 3) * 8;
        pg_cp16(&sA[st][row * PG_LD + col], p.A + (size_t)(m0 + row) * p.K + k0 + col);
        pg_cp16(&sW[st][row * PG_LD + col], p.W + (size_t)(n0 + row) * p.K + k0 + col);
      }
    };
    load(0, 0); pg_commit();
    for (int kt = 0; kt < KT; kt++) {
      if (kt + 1 < KT) load((kt + 1) & 1, (kt + 1) * PG_BK);
      pg_commit();
      pg_wait<1>();
      __syncthreads();
      const int st = kt & 1;
      #pragma unroll
      for (int kk = 0; kk < PG_BK; kk += 16) {
        u32 af[4][4], bf[4][2];
        #pragma unroll
        for (int mi = 0; mi < 4; mi++) {
          const int mat = lane >> 3, r = lane & 7;
          const int row = wm * 64 + mi * 16 + (mat & 1) * 8 + r, col = kk + (mat >> 1) * 8;
          pg_ldsm4(af[mi][0], af[mi][1], af[mi][2], af[mi][3], &sA[st][row * PG_LD + col]);
        }
        #pragma unroll
        for (int nj = 0; nj < 2; nj++) {
          const int mat = lane >> 3, r = lane & 7;
          const int row = wn * 32 + nj * 16 + (mat >> 1) * 8 + r, col = kk + (mat & 1) * 8;
          pg_ldsm4(bf[2 * nj][0], bf[2 * nj][1], bf[2 * nj + 1][0], bf[2 * nj + 1][1], &sW[st][row * PG_LD + col]);
        }
        #pragma unroll
        for (int mi = 0; mi < 4; mi++)
          #pragma unroll
          for (int ni = 0; ni < 4; ni++)
            pg_mma(acc[mi][ni], af[mi][0], af[mi][1], af[mi][2], af[mi][3], bf[ni][0], bf[ni][1]);
      }
      __syncthreads();
    }
    #pragma unroll
    for (int mi = 0; mi < 4; mi++)
      #pragma unroll
      for (int ni = 0; ni < 4; ni++) {
        const int row = m0 + wm * 64 + mi * 16 + (lane >> 2), col = n0 + wn * 32 + ni * 8 + 2 * (lane & 3);
        *(float2*)(p.C + (size_t)row * p.N + col) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
        *(float2*)(p.C + (size_t)(row + 8) * p.N + col) = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
      }
    if (tid == 0) atomicAdd(&p.stats[0], 1u);
  }
}

// ------------------------------------------------------------------------------------------------- host side
static inline int64_t cp_now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (int64_t)t.tv_sec * 1000000000LL + t.tv_nsec; }
#define CP_CHECK(x) do { cudaError_t e_ = (x); TORCH_CHECK(e_ == cudaSuccess, "pause_bench: ", #x, ": ", cudaGetErrorString(e_)); } while (0)

static PFN_cuStreamWaitValue32_v11070 cp_wait32 = nullptr;
static PFN_cuStreamWriteValue32_v11070 cp_write32 = nullptr;
static void cp_load_memops() {
  if (cp_wait32 && cp_write32) return;
  cudaDriverEntryPointQueryResult q;
  void* f = nullptr;
  CP_CHECK(cudaGetDriverEntryPointByVersion("cuStreamWaitValue32", &f, 12000, cudaEnableDefault, &q));
  TORCH_CHECK(q == cudaDriverEntryPointSuccess && f != nullptr, "pause_bench: cuStreamWaitValue32 not found");
  cp_wait32 = (PFN_cuStreamWaitValue32_v11070)f;
  f = nullptr;
  CP_CHECK(cudaGetDriverEntryPointByVersion("cuStreamWriteValue32", &f, 12000, cudaEnableDefault, &q));
  TORCH_CHECK(q == cudaDriverEntryPointSuccess && f != nullptr, "pause_bench: cuStreamWriteValue32 not found");
  cp_write32 = (PFN_cuStreamWriteValue32_v11070)f;
}
// cooperative pause flag (cnt[5] = 1), in stream order before the challenge: executed by the GPU front end, no SM
static void cp_signal_pause(cudaStream_t s, u32* cnt) {
  CUresult r = cp_write32((CUstream)s, (CUdeviceptr)(cnt + 5), 1u, CU_STREAM_WRITE_VALUE_DEFAULT);
  TORCH_CHECK(r == CUDA_SUCCESS, "pause_bench: cuStreamWriteValue32 failed: ", (int)r);
}

enum { MECH_PLAIN = 0, MECH_GRAPH = 1, MECH_ARMSPIN = 2, MECH_ARMWAIT = 3 };
struct Pauser {
  int B = 8, mech = 0, grid = 0;
  ChainArgs a;
  CpArgs p;
  CpCtl* ctl_h = nullptr; CpCtl* ctl_d = nullptr;
  const u32* dig32 = nullptr; u64 L = 0; u32 nchunks = 0;
  u32* cvs = nullptr; u32* resp = nullptr; u64* tend = nullptr;
  cudaStream_t s = nullptr; bool own_stream = false;
  cudaGraphExec_t gx = nullptr;
  u32 seq = 0;          // last sequence number triggered
  u32 armed = 0;        // sequence number currently armed (0: none)
  u64 arm_timeout_ns = 0; u32 arm_sleep_ns = 200;
  int signal_pause = 0; // 1: set the cooperative pause flag cnt[5] in stream order before the challenge
};
static std::vector<Pauser*> g_pz;

static void cp_launch_main(Pauser& z, u32 seq, int from_ctl, int armed, u64 nonce) {
  ChainArgs a = z.a; a.key = cc_mix64(nonce + CC_GOLD);
  CpArgs p = z.p; p.seq = seq; p.from_ctl = from_ctl; p.armed = armed;
  if (z.B == 8) cp_chal<8><<<z.grid, 256, 0, z.s>>>(a, p);
  else cp_chal<16><<<z.grid, 256, 0, z.s>>>(a, p);
  cp_leaf<<<(z.nchunks + 31) / 32, 32, 0, z.s>>>((const uint4*)z.dig32, z.L, z.p.keyout, z.p.cnt, z.nchunks, z.cvs, z.resp);   // leaf_ctas = (nchunks + 31) / 32
  cp_tree<<<1, 512, 0, z.s>>>(z.cvs, z.nchunks, z.p.keyout, z.p.cnt, z.resp, z.ctl_d, z.tend);
}

static void cp_build_graph(Pauser& z) {           // pre-instantiated graph: [pause flag], main (nonce from ctl), leaf, tree
  if (z.gx) { CP_CHECK(cudaGraphExecDestroy(z.gx)); z.gx = nullptr; }
  cudaGraph_t g;
  CP_CHECK(cudaStreamBeginCapture(z.s, cudaStreamCaptureModeThreadLocal));
  if (z.signal_pause) cp_signal_pause(z.s, z.p.cnt);
  cp_launch_main(z, 0u, 1, 0, 0ull);
  CP_CHECK(cudaStreamEndCapture(z.s, &g));
  CP_CHECK(cudaGraphInstantiate(&z.gx, g, 0));
  CP_CHECK(cudaGraphDestroy(g));
  CP_CHECK(cudaGraphUpload(z.gx, z.s));
  CP_CHECK(cudaStreamSynchronize(z.s));
}

int64_t pz_create(int64_t B, int64_t mech, int64_t base, int64_t nblk, int64_t lanes, int64_t out, int64_t dig,
                  int64_t err, int64_t trbuf, int64_t cvs, int64_t resp, int64_t keyout, int64_t ts, int64_t cnt,
                  int64_t tend, int64_t stream, int64_t arm_timeout_ms) {
  TORCH_CHECK(B == 8 || B == 16, "pause_bench: B must be 8 or 16");
  TORCH_CHECK(mech >= 0 && mech <= 3, "pause_bench: mechanism");
  TORCH_CHECK(lanes >= 8 && lanes % 8 == 0 && lanes < (1LL << 26) && nblk >= 1 && nblk < (1LL << 32), "pause_bench: sizes");
  TORCH_CHECK(dig % 16 == 0 && base % 128 == 0, "pause_bench: alignment");
  const u64 L = (u64)lanes * 16ull; const u32 nch = (u32)((L + 1023) / 1024);
  TORCH_CHECK(nch >= 2 && nch <= 1024, "pause_bench: the response hash needs 2..1024 chunks (one tree CTA)");
  Pauser* z = new Pauser();
  z->B = (int)B; z->mech = (int)mech; z->grid = (int)(lanes / 8);
  memset(&z->a, 0, sizeof(ChainArgs));
  z->a.base = (const unsigned char*)base; z->a.nblk = (u64)nblk; z->a.key = 0; z->a.S = 600u; z->a.lanes = (u32)lanes;
  z->a.out = (u64*)out; z->a.dig64 = (u64*)dig; z->a.dig32 = (u32*)dig; z->a.trace = (u32*)trbuf; z->a.err = (u32*)err;
  z->a.zero = 0u;
  void* hp = nullptr;
  CP_CHECK(cudaHostAlloc(&hp, sizeof(CpCtl), cudaHostAllocMapped | cudaHostAllocPortable));
  memset(hp, 0, sizeof(CpCtl));
  z->ctl_h = (CpCtl*)hp;
  void* dp = nullptr; CP_CHECK(cudaHostGetDevicePointer(&dp, hp, 0)); z->ctl_d = (CpCtl*)dp;
  z->p.ctl = z->ctl_d; z->p.from_ctl = 0; z->p.armed = 0; z->p.seq = 0; z->p.grid = (u32)z->grid;
  z->p.keyout = (u64*)keyout; z->p.ts = (u64*)ts; z->p.cnt = (u32*)cnt;
  z->dig32 = (const u32*)dig; z->L = L; z->nchunks = nch; z->cvs = (u32*)cvs; z->resp = (u32*)resp; z->tend = (u64*)tend;
  if (stream == 0) {
    int lo = 0, hi = 0; CP_CHECK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
    CP_CHECK(cudaStreamCreateWithPriority(&z->s, cudaStreamNonBlocking, hi)); z->own_stream = true;
  } else z->s = (cudaStream_t)stream;
  z->arm_timeout_ns = (u64)arm_timeout_ms * 1000000ull;
  cp_load_memops();
  if (mech == MECH_GRAPH) cp_build_graph(*z);
  g_pz.push_back(z);
  return (int64_t)g_pz.size() - 1;
}

static Pauser& pz(int64_t h) { TORCH_CHECK(h >= 0 && h < (int64_t)g_pz.size() && g_pz[h], "pause_bench: handle"); return *g_pz[h]; }

void pz_set(int64_t h, int64_t signal_pause, int64_t arm_sleep_ns) {
  Pauser& z = pz(h);
  TORCH_CHECK(z.armed == 0, "pause_bench: pz_set while armed");
  const bool rebuild = z.mech == MECH_GRAPH && (int)signal_pause != z.signal_pause;
  z.signal_pause = (int)signal_pause; z.arm_sleep_ns = (u32)arm_sleep_ns;
  if (rebuild) cp_build_graph(z);
}

// arm (pre-armed mechanisms): enqueue [wait for go >= seq+1] -> challenge (nonce from ctl) -> hash on the stream
int64_t pz_arm(int64_t h) {
  Pauser& z = pz(h);
  TORCH_CHECK(z.mech == MECH_ARMSPIN || z.mech == MECH_ARMWAIT, "pause_bench: arm() is for the pre-armed mechanisms");
  TORCH_CHECK(z.armed == 0, "pause_bench: already armed");
  const u32 sq = z.seq + 1u;
  if (z.mech == MECH_ARMSPIN)
    cp_armwait<<<1, 32, 0, z.s>>>(z.ctl_d, sq, z.arm_timeout_ns, z.arm_sleep_ns, z.signal_pause ? z.p.cnt + 5 : nullptr);
  else {
    CUresult r = cp_wait32((CUstream)z.s, (CUdeviceptr)&z.ctl_d->go, sq, CU_STREAM_WAIT_VALUE_GEQ);
    TORCH_CHECK(r == CUDA_SUCCESS, "pause_bench: cuStreamWaitValue32 failed: ", (int)r);
    if (z.signal_pause) cp_signal_pause(z.s, z.p.cnt);
  }
  cp_launch_main(z, sq, 1, 1, 0ull);
  CP_CHECK(cudaGetLastError());
  z.armed = sq;
  return (int64_t)sq;
}

// trigger: host CLOCK_MONOTONIC ns at entry and after the action; the action per mechanism
std::vector<int64_t> pz_trigger(int64_t h, int64_t nonce) {
  Pauser& z = pz(h);
  const int64_t t0 = cp_now();
  const u32 sq = z.seq + 1u;
  cudaError_t ge = cudaSuccess;
  if (z.mech == MECH_PLAIN) {
    if (z.signal_pause) cp_signal_pause(z.s, z.p.cnt);
    cp_launch_main(z, sq, 0, 0, (u64)nonce);
  } else if (z.mech == MECH_GRAPH) {
    z.ctl_h->nonce = (u64)nonce;
    __atomic_store_n(&z.ctl_h->seq, sq, __ATOMIC_RELEASE);
    ge = cudaGraphLaunch(z.gx, z.s);
  } else {
    TORCH_CHECK(z.armed == sq, "pause_bench: not armed");
    z.ctl_h->nonce = (u64)nonce;
    __atomic_store_n(&z.ctl_h->go, sq, __ATOMIC_RELEASE);
    z.armed = 0;
  }
  const int64_t t1 = cp_now();
  z.seq = sq;
  CP_CHECK(ge);
  CP_CHECK(cudaGetLastError());
  return {t0, t1, (int64_t)sq};
}

// wait for the response of the last trigger: spin on the host-mapped done word (bounded); returns host ns when seen
// (or -1 on timeout), done, err
std::vector<int64_t> pz_wait(int64_t h, int64_t timeout_ms) {
  Pauser& z = pz(h);
  pybind11::gil_scoped_release nogil;            // other Python threads (the serving loop) run while we spin
  const int64_t t0 = cp_now(), lim = timeout_ms * 1000000LL;
  for (;;) {
    const u32 d = __atomic_load_n(&z.ctl_h->done, __ATOMIC_ACQUIRE);
    if (d >= z.seq) return {cp_now(), (int64_t)d, (int64_t)z.ctl_h->err};
    if (cp_now() - t0 > lim) return {-1, (int64_t)d, (int64_t)z.ctl_h->err};
  }
}

std::vector<int64_t> pz_resp(int64_t h) {
  Pauser& z = pz(h);
  std::vector<int64_t> r(10);
  for (int k = 0; k < 8; k++) r[k] = (int64_t)z.ctl_h->resp[k];
  r[8] = (int64_t)z.ctl_h->t_done; r[9] = (int64_t)z.ctl_h->done;
  return r;
}

// disarm: abort the armed launch (its kernels return without work), wait for the stream, clear the abort word
void pz_disarm(int64_t h) {
  Pauser& z = pz(h);
  pybind11::gil_scoped_release nogil;
  if (z.armed) {
    __atomic_store_n(&z.ctl_h->abort_, 1u, __ATOMIC_RELEASE);
    __atomic_store_n(&z.ctl_h->go, z.armed, __ATOMIC_RELEASE);
    CP_CHECK(cudaStreamSynchronize(z.s));
    z.seq = z.armed; z.armed = 0;
    __atomic_store_n(&z.ctl_h->abort_, 0u, __ATOMIC_RELEASE);
  }
}

void pz_sync(int64_t h) { CP_CHECK(cudaStreamSynchronize(pz(h).s)); }
int64_t pz_stream(int64_t h) { return (int64_t)pz(h).s; }
int64_t pz_ctl_dev(int64_t h) { return (int64_t)pz(h).ctl_d; }
int64_t pz_pause_flag_dev(int64_t h) { return (int64_t)(pz(h).p.cnt + 5); }
int64_t pz_err(int64_t h) { return (int64_t)pz(h).ctl_h->err; }
void pz_clear_err(int64_t h) { pz(h).ctl_h->err = 0u; }

// calibration: n host<->GPU ping-pongs on the Pauser's stream (GPU otherwise idle); returns 3n values:
// host ns before the flag store, host ns when the ack was seen, %globaltimer when the GPU saw the flag
std::vector<int64_t> pz_calibrate(int64_t h, int64_t n, int64_t gts) {
  Pauser& z = pz(h);
  pybind11::gil_scoped_release nogil;
  TORCH_CHECK(n >= 1 && n <= 100000, "pause_bench: calibration count");
  CpCtl* c = z.ctl_h;
  c->cal_flag = 0; c->cal_ack = 0;
  __atomic_thread_fence(__ATOMIC_SEQ_CST);
  cp_cal<<<1, 32, 0, z.s>>>(z.ctl_d, (int)n, (u64*)gts, 2000000000ull);
  CP_CHECK(cudaGetLastError());
  std::vector<int64_t> r(3 * n, -1);
  // let the kernel start: wait a little (it spins on cal_flag == 1)
  const int64_t ts = cp_now(); while (cp_now() - ts < 2000000LL) {}
  for (int64_t i = 1; i <= n; i++) {
    const int64_t t0 = cp_now();
    __atomic_store_n(&c->cal_flag, (u32)i, __ATOMIC_RELEASE);
    bool ok = true;
    while (__atomic_load_n(&c->cal_ack, __ATOMIC_ACQUIRE) != (u32)i) { if (cp_now() - t0 > 1000000000LL) { ok = false; break; } }
    const int64_t t1 = cp_now();
    if (!ok) break;
    r[3 * (i - 1)] = t0; r[3 * (i - 1) + 1] = t1;
    const int64_t tw = cp_now(); while (cp_now() - tw < 20000LL) {}   // 20 us between pings
  }
  CP_CHECK(cudaStreamSynchronize(z.s));
  return r;                                      // %globaltimer values are copied from gts by the caller
}

void gtres(int64_t out, int64_t n) {
  TORCH_CHECK(n >= 1 && n <= (1 << 20), "pause_bench: gtres count");
  cp_gtres<<<1, 32, 0, at::cuda::getCurrentCUDAStream()>>>((u64*)out, (int)n);
  CP_CHECK(cudaGetLastError());
}

void mark(int64_t buf, int64_t ctr, int64_t cap, int64_t tag) {
  cp_mark<<<1, 32, 0, at::cuda::getCurrentCUDAStream()>>>((u64*)buf, (u32*)ctr, (u32)cap, (u32)tag);
}

std::vector<int64_t> chal_info(int64_t B) {    // registers, local bytes, CTAs/SM at 256 threads, static smem
  cudaFuncAttributes a;
  const void* f = (B == 8) ? (const void*)cp_chal<8> : (const void*)cp_chal<16>;
  CP_CHECK(cudaFuncGetAttributes(&a, f));
  int nb = 0; CP_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, f, 256, 0));
  return {a.numRegs, (int64_t)a.localSizeBytes, nb, (int64_t)a.sharedSizeBytes};
}

// persistent GEMM launch on the current torch stream (tile counter and stats zeroed by the caller in-stream)
void pgemm(int64_t A, int64_t W, int64_t C, int64_t M, int64_t N, int64_t K, int64_t tile_ctr, int64_t coop,
           int64_t cnt, int64_t tmain, int64_t chal_grid, int64_t leaf_ctas, int64_t stats, int64_t grid,
           int64_t reserve, int64_t wait_timeout_us) {
  TORCH_CHECK(M >= 128 && N >= 128 && K >= 32 && M % 128 == 0 && N % 128 == 0 && K % 32 == 0, "pause_bench: pgemm shape");
  TORCH_CHECK(A % 16 == 0 && W % 16 == 0 && C % 16 == 0, "pause_bench: pgemm alignment");
  TORCH_CHECK(grid >= 1 && grid <= (1 << 20), "pause_bench: pgemm grid");
  TORCH_CHECK(!coop || (cnt != 0 && tmain != 0 && tmain % 8 == 0 && chal_grid >= 1 && leaf_ctas >= 1 && reserve >= 1
                        && reserve <= grid),
              "pause_bench: pgemm coop args");
  TORCH_CHECK(tile_ctr % 8 == 0 && stats % 4 == 0, "pause_bench: pgemm counter alignment");
  PgArgs p;
  p.A = (const __half*)A; p.W = (const __half*)W; p.C = (float*)C; p.M = (int)M; p.N = (int)N; p.K = (int)K;
  p.tiles_n = (int)(N / 128); p.ntiles = (int)((M / 128) * (N / 128)); p.tile_ctr = (int*)tile_ctr; p.coop = (int)coop;
  p.cnt = (u32*)cnt; p.tmain = (const u64*)tmain; p.chal_grid = (u32)chal_grid; p.leaf_ctas = (u32)leaf_ctas;
  p.stats = (u32*)stats;
  p.grid = (u32)grid; p.reserve = (u32)reserve;
  p.wait_timeout_ns = (u64)wait_timeout_us * 1000ull;
  cp_pgemm<<<(int)grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(p);
}

// revision 4e (experiment): shared-memory carveout preference (percent of the maximum, -1 = driver default) of the
// challenge kernels and the cooperative GEMM, so that all of them ask for the same L1 / shared split: hypothesis (check
// 9 / 10): a CTA of a kernel whose preferred split differs from an SM's current one waits until that SM drains, so the
// hash kernels (33 / 32 KB shared) wait for the persistent GEMM's launch to end. Host-side launch attribute only.
// ------------------------------------------------------------- cooperative DeepGEMM (sm90_fp8_gemm_1d2d) test launcher
// The unpatched launch (function, grid, block, dynamic smem, cluster dims, parameter bytes incl. the TMA descriptors) is
// read from a CUDA graph into which DeepGEMM's own host code captured one fp8_gemm_nt call; the patched kernel (same
// template arguments, compiled from deepgemm_interruptible_1d2d.cuh / deepgemm_interruptible_sched.cuh) is launched with the same parameters
// plus the cooperative ones and an oversubscribed grid. Driver entry points are resolved at run time (no libcuda link).
#include <string>
#include <map>
struct DgL {
  CUfunction fn = nullptr, pfn = nullptr; CUmodule pmod = nullptr;
  unsigned grid = 0, block = 0, smem = 0, cluster = 1; std::vector<uint8_t> blob; std::vector<size_t> off, sz;
  std::string name;
};
static std::map<int64_t, DgL> g_dg; static int64_t g_dg_next = 1;
#define CP_DRV(T, var, nm) static T var = nullptr; if (!var) { void* f_ = nullptr; cudaDriverEntryPointQueryResult q_; \
  CP_CHECK(cudaGetDriverEntryPointByVersion(nm, &f_, 12040, cudaEnableDefault, &q_)); \
  TORCH_CHECK(q_ == cudaDriverEntryPointSuccess && f_, "pause_bench: driver entry point ", nm); var = (T)f_; }
#define CU_OK(x) do { CUresult r_ = (x); TORCH_CHECK(r_ == CUDA_SUCCESS, "pause_bench: ", #x, " failed: ", (int)r_); } while (0)

std::vector<int64_t> dg_extract(int64_t graph) {
  CP_DRV(decltype(&cuGraphKernelNodeGetParams), pGetParams, "cuGraphKernelNodeGetParams");
  CP_DRV(decltype(&cuFuncGetName), pGetName, "cuFuncGetName");
  CP_DRV(decltype(&cuFuncGetParamInfo), pParamInfo, "cuFuncGetParamInfo");
  CP_DRV(decltype(&cuGraphKernelNodeGetAttribute), pGetAttr, "cuGraphKernelNodeGetAttribute");
  cudaGraph_t g = (cudaGraph_t)graph; size_t n = 0;
  CP_CHECK(cudaGraphGetNodes(g, nullptr, &n));
  std::vector<cudaGraphNode_t> nodes(n); CP_CHECK(cudaGraphGetNodes(g, nodes.data(), &n));
  int64_t nk = 0, found = 0, h = 0;
  for (size_t i = 0; i < n; i++) {
    cudaGraphNodeType t; CP_CHECK(cudaGraphNodeGetType(nodes[i], &t));
    if (t != cudaGraphNodeTypeKernel) continue;
    nk++;
    CUDA_KERNEL_NODE_PARAMS kp; std::memset(&kp, 0, sizeof(kp));
    CU_OK(pGetParams((CUgraphNode)nodes[i], &kp));
    const char* nm = nullptr; CU_OK(pGetName(&nm, kp.func));
    if (!nm || std::strstr(nm, "sm90_fp8_gemm_1d2d_impl") == nullptr) continue;
    found++;
    DgL d; d.fn = kp.func; d.name = nm; d.grid = kp.gridDimX; d.block = kp.blockDimX; d.smem = kp.sharedMemBytes;
    TORCH_CHECK(kp.gridDimY == 1 && kp.gridDimZ == 1 && kp.blockDimY == 1 && kp.blockDimZ == 1, "pause_bench: dg launch dims");
    CUlaunchAttributeValue v; std::memset(&v, 0, sizeof(v));
    if (pGetAttr((CUgraphNode)nodes[i], CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION, &v) == CUDA_SUCCESS && v.clusterDim.x >= 1)
      d.cluster = v.clusterDim.x;
    TORCH_CHECK(kp.kernelParams != nullptr, "pause_bench: dg node has no kernelParams");
    for (unsigned k = 0; k < 64; k++) {
      size_t o = 0, z = 0;
      if (pParamInfo(kp.func, k, &o, &z) != CUDA_SUCCESS) break;
      size_t base = d.blob.size(); d.blob.resize(base + z); std::memcpy(d.blob.data() + base, kp.kernelParams[k], z);
      d.off.push_back(base); d.sz.push_back(z);
    }
    TORCH_CHECK(d.off.size() == 9, "pause_bench: unexpected dg parameter count ", d.off.size());
    h = g_dg_next++; g_dg[h] = d;
  }
  TORCH_CHECK(found == 1, "pause_bench: expected one sm90_fp8_gemm_1d2d node, found ", found, " (kernel nodes ", nk, ")");
  DgL& d = g_dg[h];
  return {h, (int64_t)d.grid, (int64_t)d.block, (int64_t)d.smem, (int64_t)d.cluster, (int64_t)d.off.size(), (int64_t)n, nk};
}

std::string dg_name(int64_t h) { TORCH_CHECK(g_dg.count(h), "pause_bench: dg handle"); return g_dg[h].name; }

std::vector<int64_t> dg_load_patched(int64_t h, std::string cubin) {
  CP_DRV(decltype(&cuModuleLoadData), pLoad, "cuModuleLoadData");
  CP_DRV(decltype(&cuModuleGetFunctionCount), pCount, "cuModuleGetFunctionCount");
  CP_DRV(decltype(&cuModuleEnumerateFunctions), pEnum, "cuModuleEnumerateFunctions");
  CP_DRV(decltype(&cuFuncSetAttribute), pSetAttr, "cuFuncSetAttribute");
  CP_DRV(decltype(&cuFuncGetAttribute), pGetFAttr, "cuFuncGetAttribute");
  CP_DRV(decltype(&cuFuncGetParamInfo), pParamInfo, "cuFuncGetParamInfo");
  TORCH_CHECK(g_dg.count(h), "pause_bench: dg handle"); DgL& d = g_dg[h];
  static std::map<std::string, std::pair<CUmodule, CUfunction>> mods;   // one module load per cubin path
  if (mods.count(cubin)) { d.pmod = mods[cubin].first; d.pfn = mods[cubin].second; }
  else {
    FILE* f = std::fopen(cubin.c_str(), "rb"); TORCH_CHECK(f, "pause_bench: cannot open ", cubin);
    std::fseek(f, 0, SEEK_END); long len = std::ftell(f); std::fseek(f, 0, SEEK_SET);
    std::vector<char> img(len); TORCH_CHECK(std::fread(img.data(), 1, len, f) == (size_t)len, "pause_bench: read cubin"); std::fclose(f);
    CU_OK(pLoad(&d.pmod, img.data()));
    unsigned cnt = 0; CU_OK(pCount(&cnt, d.pmod)); TORCH_CHECK(cnt == 1, "pause_bench: patched cubin has ", cnt, " functions");
    CU_OK(pEnum(&d.pfn, 1, d.pmod));
    mods[cubin] = {d.pmod, d.pfn};
  }
  size_t o = 0, z = 0; unsigned np = 0; while (pParamInfo(d.pfn, np, &o, &z) == CUDA_SUCCESS) np++;
  TORCH_CHECK(np == 17, "pause_bench: patched kernel has ", np, " parameters (expected 9 + 8)");
  for (unsigned k = 0; k < 9; k++) { CU_OK(pParamInfo(d.pfn, k, &o, &z)); TORCH_CHECK(z == d.sz[k], "pause_bench: param ", k, " size differs"); }
  CU_OK(pSetAttr(d.pfn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, (int)d.smem));
  if (d.cluster > 1) CU_OK(pSetAttr(d.pfn, CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1));
  int regs = 0, ssmem = 0, lmem = 0, regs0 = 0, ssmem0 = 0, lmem0 = 0;
  CU_OK(pGetFAttr(&regs, CU_FUNC_ATTRIBUTE_NUM_REGS, d.pfn)); CU_OK(pGetFAttr(&ssmem, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, d.pfn));
  CU_OK(pGetFAttr(&lmem, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, d.pfn));
  CU_OK(pGetFAttr(&regs0, CU_FUNC_ATTRIBUTE_NUM_REGS, d.fn)); CU_OK(pGetFAttr(&ssmem0, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, d.fn));
  CU_OK(pGetFAttr(&lmem0, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, d.fn));
  return {regs, ssmem, lmem, regs0, ssmem0, lmem0};
}

// which: 0 = unpatched function with its own grid and parameters, 1 = patched with `grid` CTAs (multiple of the
// cluster size) and the cooperative parameters. pdl: programmatic stream serialization attribute.
static void dg_launch_core(const DgL& d, const uint8_t* blob, int64_t which, int64_t grid, int64_t ctl, int64_t stats,
                           int64_t hits, int64_t cnt, int64_t chal_grid, int64_t reserve, int64_t timeout_ns, int64_t pdl,
                           int64_t stream) {
  CP_DRV(decltype(&cuLaunchKernelEx), pLaunch, "cuLaunchKernelEx");
  std::vector<void*> args(9);
  for (int k = 0; k < 9; k++) args[k] = (void*)(blob + d.off[k]);
  uint32_t* a_ctl = (uint32_t*)ctl; uint32_t* a_stats = (uint32_t*)stats; uint32_t* a_hits = (uint32_t*)hits;
  const uint32_t* a_cnt = (const uint32_t*)cnt; uint32_t a_cg = (uint32_t)chal_grid, a_grid = (uint32_t)grid, a_res = (uint32_t)reserve;
  uint64_t a_to = (uint64_t)timeout_ns;
  CUfunction fn = d.fn; unsigned gx = d.grid;
  if (which == 1) {
    TORCH_CHECK(d.pfn, "pause_bench: patched kernel not loaded");
    TORCH_CHECK(ctl != 0 && ctl % 16 == 0, "pause_bench: dg ctl");
    TORCH_CHECK(grid >= (int64_t)d.grid && grid % d.cluster == 0 && grid <= 65535, "pause_bench: dg grid");
    TORCH_CHECK(reserve >= 0 && reserve <= grid && timeout_ns > 0 && timeout_ns <= 1000000000LL, "pause_bench: dg reserve / timeout");
    TORCH_CHECK(cnt == 0 || (cnt % 4 == 0 && chal_grid >= 1), "pause_bench: dg cnt");
    args.push_back(&a_ctl); args.push_back(&a_stats); args.push_back(&a_hits); args.push_back(&a_cnt);
    args.push_back(&a_cg); args.push_back(&a_grid); args.push_back(&a_res); args.push_back(&a_to);
    fn = d.pfn; gx = (unsigned)grid;
  }
  CUlaunchAttribute at[2]; unsigned na = 0;
  if (d.cluster > 1) { at[na].id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION; at[na].value.clusterDim.x = d.cluster;
                       at[na].value.clusterDim.y = 1; at[na].value.clusterDim.z = 1; na++; }
  if (pdl) { at[na].id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION; at[na].value.programmaticStreamSerializationAllowed = 1; na++; }
  CUlaunchConfig cfg; std::memset(&cfg, 0, sizeof(cfg));
  cfg.gridDimX = gx; cfg.gridDimY = 1; cfg.gridDimZ = 1; cfg.blockDimX = d.block; cfg.blockDimY = 1; cfg.blockDimZ = 1;
  cfg.sharedMemBytes = d.smem; cfg.hStream = (CUstream)stream; cfg.attrs = na ? at : nullptr; cfg.numAttrs = na;
  CU_OK(pLaunch(&cfg, fn, args.data(), nullptr));
}

void dg_launch(int64_t h, int64_t which, int64_t grid, int64_t ctl, int64_t stats, int64_t hits, int64_t cnt,
               int64_t chal_grid, int64_t reserve, int64_t timeout_ns, int64_t pdl, int64_t stream) {
  TORCH_CHECK(g_dg.count(h), "pause_bench: dg handle"); const DgL& d = g_dg[h];
  dg_launch_core(d, d.blob.data(), which, grid, ctl, stats, hits, cnt, chal_grid, reserve, timeout_ns, pdl, stream);
}

// Retargeting (vLLM run): a template launch, captured from DeepGEMM for one instance, one M and one set of tensor
// shapes / strides, is pointed at other tensors of the same shapes and strides: the global address of each of the four
// TMA descriptors is replaced with cuTensorMapReplaceAddress (dims, strides, box, swizzle unchanged) and the sfb pointer
// (parameter 0) is replaced. shape_m must equal the template's (the descriptors encode M). The caller checks shapes,
// strides and dtypes against the template's tensors; here: parameter layout, M, non-null 16-B aligned addresses.
static void dg_retarget_blob(const DgL& d, std::vector<uint8_t>& out, int64_t a, int64_t sfa, int64_t b, int64_t sfb,
                             int64_t dd, int64_t m) {
  CP_DRV(decltype(&cuTensorMapReplaceAddress), pRepl, "cuTensorMapReplaceAddress");
  TORCH_CHECK(d.sz.size() == 9 && d.sz[0] == 8 && d.sz[1] == 8 && d.sz[2] == 4 && d.sz[3] == 4 && d.sz[4] == 4 &&
              d.sz[5] == 128 && d.sz[6] == 128 && d.sz[7] == 128 && d.sz[8] == 128, "pause_bench: dg parameter layout");
  uint32_t m0 = 0; std::memcpy(&m0, d.blob.data() + d.off[2], 4);
  TORCH_CHECK((int64_t)m0 == m, "pause_bench: dg retarget M ", m, " != template M ", m0);
  TORCH_CHECK(a && sfa && b && sfb && dd && a % 16 == 0 && sfa % 16 == 0 && b % 16 == 0 && dd % 16 == 0 && sfb % 16 == 0,
              "pause_bench: dg retarget addresses must be non-null and 16-byte aligned");
  out = d.blob;
  std::memcpy(out.data() + d.off[0], &sfb, 8);
  const int64_t addr[4] = {a, b, dd, sfa};                 // parameters 5..8: tensor_map_a, _b, _d, _sfa
  for (int i = 0; i < 4; i++) {
    alignas(64) CUtensorMap tm; std::memcpy(&tm, out.data() + d.off[5 + i], 128);
    CU_OK(pRepl(&tm, (void*)addr[i]));
    std::memcpy(out.data() + d.off[5 + i], &tm, 128);
  }
}

int64_t dg_retarget(int64_t h, int64_t a, int64_t sfa, int64_t b, int64_t sfb, int64_t dd, int64_t m) {
  TORCH_CHECK(g_dg.count(h), "pause_bench: dg handle"); DgL n = g_dg[h];
  dg_retarget_blob(g_dg[h], n.blob, a, sfa, b, sfb, dd, m);
  int64_t h2 = g_dg_next++; g_dg[h2] = n; return h2;
}

// bytes in which two handles' parameter blobs differ (-1: different layout or function)
int64_t dg_blob_cmp(int64_t h1, int64_t h2) {
  TORCH_CHECK(g_dg.count(h1) && g_dg.count(h2), "pause_bench: dg handle");
  const DgL& x = g_dg[h1]; const DgL& y = g_dg[h2];
  if (x.fn != y.fn || x.off != y.off || x.sz != y.sz || x.blob.size() != y.blob.size() || x.grid != y.grid ||
      x.block != y.block || x.smem != y.smem || x.cluster != y.cluster) return -1;
  int64_t nd = 0; for (size_t i = 0; i < x.blob.size(); i++) nd += x.blob[i] != y.blob[i];
  return nd;
}

void dg_free(int64_t h) { g_dg.erase(h); }     // the module stays loaded (shared by the instance's templates)

// vLLM run: retarget template h to (a, sfa, b, sfb, d) and launch the patched kernel (no stats / hit counters, no PDL)
void dg_launch_v(int64_t h, int64_t a, int64_t sfa, int64_t b, int64_t sfb, int64_t dd, int64_t m, int64_t grid,
                 int64_t ctl, int64_t cnt, int64_t chal_grid, int64_t reserve, int64_t timeout_ns, int64_t stream) {
  TORCH_CHECK(g_dg.count(h), "pause_bench: dg handle"); const DgL& d = g_dg[h];
  thread_local std::vector<uint8_t> blob;
  dg_retarget_blob(d, blob, a, sfa, b, sfb, dd, m);
  dg_launch_core(d, blob.data(), 1, grid, ctl, 0, 0, cnt, chal_grid, reserve, timeout_ns, 0, stream);
}

std::vector<int64_t> set_carveout(int64_t pct) {
  TORCH_CHECK(pct == -1 || (pct >= 0 && pct <= 100), "pause_bench: carveout must be -1 or 0..100");
  const void* f[5] = {(const void*)cp_chal<8>, (const void*)cp_chal<16>, (const void*)cp_leaf, (const void*)cp_tree,
                      (const void*)cp_pgemm};
  std::vector<int64_t> rc;
  for (int i = 0; i < 5; i++) rc.push_back((int64_t)cudaFuncSetAttribute(f[i], cudaFuncAttributePreferredSharedMemoryCarveout, (int)pct));
  return rc;
}

std::vector<int64_t> pgemm_info() {
  cudaFuncAttributes a; CP_CHECK(cudaFuncGetAttributes(&a, (const void*)cp_pgemm));
  int nb = 0; CP_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, (const void*)cp_pgemm, 256, 0));
  return {a.numRegs, (int64_t)a.localSizeBytes, nb, (int64_t)a.sharedSizeBytes};
}

std::vector<int64_t> dev_attrs() {
  int dev = 0; CP_CHECK(cudaGetDevice(&dev));
  int memops = -1, mops64 = -1, hostreg = -1, prio_lo = 0, prio_hi = 0, pageable = -1;
  cudaDeviceGetAttribute(&hostreg, cudaDevAttrCanUseHostPointerForRegisteredMem, dev);
  cudaDeviceGetAttribute(&pageable, cudaDevAttrPageableMemoryAccess, dev);
  cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi);
  cp_load_memops();
  // stream memops are core since CUDA 12 (no attribute in the runtime); report 1 if the entry point resolved
  memops = cp_wait32 != nullptr ? 1 : 0;
  return {memops, mops64, hostreg, pageable, prio_lo, prio_hi};
}

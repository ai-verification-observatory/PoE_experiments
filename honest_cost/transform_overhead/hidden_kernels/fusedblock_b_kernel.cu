// fusedblock_b: fused FP8 gate/up GEMM + block-Haar transform (U = blockdiag(B1), SiLU*up, V = blockdiag(B2), e4m3)
// with persistent thread-block clusters exchanging gate/up and h through distributed shared memory. 32B only (d = 5120, n = 25600).
//
// Per CTA (384 threads):
//   warp 0  (lane 0)  TMA producer: W tile [128 rows x 128 B] + x tile [MT x 128 B] per stage, SWIZZLE_128B
//   warp 1  (lane 0)  factor producer: B1/B2 slice chunks [R x 64] BF16 (pre-swizzled images) by cp.async.bulk
//   warps 4-7 (WG1)   GEMM: FP8 wgmma m64nMTk32, D[neuron][token]; then (transform) BF16 gate/up slice -> own SMEM ->
//                     bulk copies to every peer CTA, or (identity) SiLU*up/s -> e4m3 -> h8
//   warps 8-11 (WG2)  transform: g,u = B1slice^T . GU (BF16 wgmma), h = silu(g) u -> own SMEM + peers, y = B2slice^T . H
//                     -> /s -> e4m3 -> h8
// Hang guard: every mbarrier wait is bounded (globaltimer) and sets g_fbb_err instead of trapping.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace fbb {

#define DEVI __device__ __forceinline__

constexpr int D = 5120;
constexpr int NN = 25600;
constexpr int BK = 128;
constexpr int KT = D / BK;

__device__ unsigned int g_fbb_err = 0;

DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

DEVI void mbar_init(uint32_t b, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(count) : "memory");
}
DEVI void mbar_expect_tx(uint32_t b, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(tx) : "memory");
}
DEVI void mbar_arrive(uint32_t b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(b) : "memory");
}
DEVI uint32_t mapa(uint32_t a, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}
// arrive (release, cluster scope) on the barrier at shared::cta offset b of CTA `rank` of this cluster
DEVI void mbar_arrive_remote(uint32_t b, uint32_t rank) {
  asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" :: "r"(mapa(b, rank)) : "memory");
}
DEVI void mbar_arrive_remote_relaxed(uint32_t b, uint32_t rank) {
  asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];" :: "r"(mapa(b, rank)) : "memory");
}
// Bounded wait (pattern of blockhaar_b_common.cuh): after ~2 s without completion, set g_fbb_err and return; once the
// flag is set every later wait returns after at most 1024 more polls. No trap, no assert.
#define FBB_WAIT_ASM(SEM)                                                                                               \
  asm volatile("{\n .reg .pred p;\n .reg .u64 t0, t1;\n .reg .u32 i, f;\n"                                          \
               " mbarrier.try_wait.parity" SEM ".shared::cta.b64 p, [%0], %1;\n"                                    \
               " @p bra DONE%=;\n"                                                                                     \
               " mov.u64 t0, %%globaltimer;\n mov.u32 i, 0;\n"                                                         \
               "LOOP%=:\n"                                                                                              \
               " mbarrier.try_wait.parity" SEM ".shared::cta.b64 p, [%0], %1;\n"                                    \
               " @p bra DONE%=;\n"                                                                                     \
               " add.u32 i, i, 1;\n and.b32 f, i, 1023;\n setp.ne.u32 p, f, 0;\n @p bra LOOP%=;\n"                     \
               " ld.volatile.global.u32 f, [%2];\n setp.ne.u32 p, f, 0;\n @p bra DONE%=;\n"                             \
               " mov.u64 t1, %%globaltimer;\n sub.u64 t1, t1, t0;\n setp.lt.u64 p, t1, 2000000000;\n @p bra LOOP%=;\n" \
               " atom.global.exch.b32 f, [%2], 1;\n"                                                                  \
               "DONE%=:\n}"                                                                                             \
               :: "r"(b), "r"(parity), "l"((uint64_t)__cvta_generic_to_global(&g_fbb_err)) : "memory")
DEVI void mbar_wait(uint32_t b, uint32_t parity) { FBB_WAIT_ASM(""); }
DEVI void mbar_wait_cl(uint32_t b, uint32_t parity) { FBB_WAIT_ASM(".acquire.cluster"); }

DEVI void tma_load_2d(uint32_t dst, const CUtensorMap* m, uint32_t bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
               :: "r"(dst), "l"((uint64_t)m), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
DEVI void tma_load_2d_hint(uint32_t dst, const CUtensorMap* m, uint32_t bar, int c0, int c1, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
               " [%0], [%1, {%3, %4}], [%2], %5;"
               :: "r"(dst), "l"((uint64_t)m), "r"(bar), "r"(c0), "r"(c1), "l"(pol) : "memory");
}
DEVI void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"((uint64_t)src), "r"(bytes), "r"(bar) : "memory");
}
DEVI void bulk_g2s_hint(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"((uint64_t)src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
DEVI void prefetch_l2(const void* src, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"((uint64_t)src), "r"(bytes) : "memory");
}
DEVI uint64_t policy_evict_last() {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
  return pol;
}
// local shared::cta [src, src+bytes) -> the same offset `dst` in CTA `rank`, completing on barrier `bar` of that CTA
DEVI void bulk_s2peer(uint32_t dst, uint32_t src, uint32_t bytes, uint32_t bar, uint32_t rank) {
  asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(mapa(dst, rank)), "r"(src), "r"(bytes), "r"(mapa(bar, rank)) : "memory");
}
DEVI void prefetch_tmap(const CUtensorMap* m) { asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)m) : "memory"); }
DEVI void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
DEVI void nbar_sync(int id, int cnt) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(cnt) : "memory"); }
DEVI void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
DEVI uint32_t cluster_ctarank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }

// wgmma shared-memory descriptor: K-major, 128-byte swizzle, SBO = 1024 (8-row group stride)
DEVI uint64_t desc(uint32_t saddr) {
  uint64_t d = 0;
  d |= (uint64_t)((saddr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEVI void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }

DEVI float silu(float x) {
  float e, r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(x * -1.4426950408889634f));
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.0f + e));
  return x * r;
}
DEVI uint8_t to_e4m3(float v) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(0.0f), "f"(v));
  return (uint8_t)(r & 0xff);
}
DEVI void st_bf16(uint32_t a, float v) {
  const __nv_bfloat16 h = __float2bfloat16_rn(v);
  asm volatile("st.shared.b16 [%0], %1;" :: "r"(a), "h"(*reinterpret_cast<const uint16_t*>(&h)) : "memory");
}
DEVI uint32_t pack_bf16(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
DEVI void stsm4t(uint32_t a, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
               :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
DEVI void stsm2t(uint32_t a, uint32_t r0, uint32_t r1) {
  asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};" :: "r"(a), "r"(r0), "r"(r1) : "memory");
}
// byte offset of element (row, col) in a [rows][64 x 16-bit] K-major 128B-swizzled tile (1024-B aligned base)
DEVI uint32_t swz16(int row, int col) { return row * 128 + ((((col >> 3) ^ row) & 7) << 4) + (col & 7) * 2; }

DEVI void store4(uint8_t* row, int m, int g, uint32_t byte, bool valid) {
  const uint32_t b1 = __shfl_down_sync(0xffffffffu, byte, 4), b2 = __shfl_down_sync(0xffffffffu, byte, 8),
                 b3 = __shfl_down_sync(0xffffffffu, byte, 12);
  if (valid && (g & 3) == 0) *reinterpret_cast<uint32_t*>(row + m) = byte | (b1 << 8) | (b2 << 16) | (b3 << 24);
}
// Store the warp's 16 x MT part (rows 16 w .. 16 w + 15) of a D[neuron][token] wgmma accumulator, transformed by f,
// into a [MT tokens][64 neurons] 128B-swizzled BF16 tile at `base` (stmatrix.trans: each 8 x 8 block is transposed).
// Accumulator index 4 i + 2 h + e holds (neuron 16 w + 8 h + g, token 8 i + 2 c + e).
template <int MT, class F> DEVI void store_tile_t(uint32_t base, int w, int lane, F f) {
  const int rr = lane & 7, k = lane >> 3;
  if constexpr (MT == 8) {
    const uint32_t a = base + swz16(rr, 16 * w + 8 * (k & 1));
    stsm2t(a, pack_bf16(f(0), f(1)), pack_bf16(f(2), f(3)));
  } else {
#pragma unroll
    for (int i = 0; i < MT / 8; i += 2) {
      const uint32_t a = base + swz16(8 * (i + (k >> 1)) + rr, 16 * w + 8 * (k & 1));
      stsm4t(a, pack_bf16(f(4 * i), f(4 * i + 1)), pack_bf16(f(4 * i + 2), f(4 * i + 3)),
             pack_bf16(f(4 * i + 4), f(4 * i + 5)), pack_bf16(f(4 * i + 6), f(4 * i + 7)));
    }
  }
}
struct Params {
  uint8_t* out;            // h8 + t0 * NN
  const float* sx; const float* sw; const float* s;
  const uint8_t* timg;     // factor images: [CS][2 KC][R x 64] BF16, pre-swizzled
  int mvalid;              // valid tokens of this token tile
  int nb;                  // blocks (units for the identity) in n
  int t0;                  // first token of this tile (x row coordinate)
  int ncl;                 // clusters in the grid
  unsigned long long* ts;  // optional per-CTA timestamps (diagnostics): [cta][8]
};
DEVI unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }

// MODE 0: identity (SiLU*up only), 1: transform, factors resident in SMEM, 2: transform, factors streamed (ring of NTS)
template <int MODE, int B, int CS, int MT, int STAGES, int NTS, int HP>
struct Cfg {
  static constexpr bool IDENT = MODE == 0, RES = MODE == 1;
  // a CTA streams its R neurons as NSUB sub-blocks of 64 neurons (128 weight rows: 64 gate + 64 up), so every weight
  // tile is [128 rows x 128 B] whatever the cluster geometry
  static constexpr int R = B / CS, RT = R / 64, NSUB = R / 64, ROWS = 128, MTL = 2, KC = B / 64;
  static constexpr int W_BYTES = ROWS * 128, X_BYTES = MT * 128, STAGE = W_BYTES + X_BYTES;
  static constexpr int CH = R * 128;
  static constexpr int TBUF = IDENT ? 0 : (RES ? 2 * KC * CH : NTS * CH);
  // HP transform passes per block, MTT = MT / HP tokens each (GU/H buffers hold MTT tokens; needs NSUB == 1)
  static constexpr int MTT = MT / HP;
  static constexpr int GU_BYTES = IDENT ? 0 : KC * 2 * MTT * 128, GU_SLICE = RT * 2 * MTT * 128;
  static constexpr int H_BYTES = IDENT ? 0 : KC * MTT * 128, H_SLICE = RT * MTT * 128;
  static constexpr int NTSB = MODE == 2 ? NTS : 1;
  // last block: its B2 chunks go into the weight stages freed after the final weight tile (2 chunks per stage), so the
  // exposed V step never waits for L2
  static constexpr int CPS = W_BYTES >= CH ? W_BYTES / CH : 1;   // factor chunks per weight stage (2 for R = 64)
  static constexpr bool VST = MODE == 2 && W_BYTES >= CH && CPS * STAGES >= KC;
  static constexpr int NBAR = 2 * STAGES + 2 * NTSB + 5;
  // H (h of the block, BF16) is aliased into the GU buffer (written only after every CTA's U step, gu_empty), except
  // with two token passes (SEPH): then H has its own buffer, so the GEMM WG can push the second pass's gate/up as soon
  // as every CTA finished U of the first pass (not V)
  static constexpr bool SEPH = HP == 2;
  static constexpr int OFF_T = STAGES * STAGE, OFF_GU = OFF_T + TBUF, OFF_H = SEPH ? OFF_GU + GU_BYTES : OFF_GU,
                       OFF_BAR = SEPH ? OFF_H + H_BYTES : OFF_GU + GU_BYTES;
  static constexpr int SMEM = 1024 + OFF_BAR + NBAR * 8;
  static_assert(R % 64 == 0 && R <= 256, "R must be 64, 128 or 256");
  static_assert(MT == 8 || MT == 16 || MT == 32 || MT == 64, "MT");
  static_assert(H_BYTES <= GU_BYTES || IDENT, "alias");
  static_assert(SMEM <= 232448, "shared memory");
  static_assert(MODE != 2 || NTS >= 2, "ring needs >= 2 slots");
  static_assert(HP == 1 || (HP == 2 && NSUB == 1 && MTT >= 8 && !IDENT), "token passes");
};

template <int N> DEVI void wgmma_f8(float* d, uint64_t da, uint64_t db, int sc);
template <int N> DEVI void wgmma_bf(float* d, uint64_t da, uint64_t db, int sc);
template <int N> DEVI void fence_acc(float* d);

template <int MODE, int B, int CS, int MT, int STAGES, int NTS, int HP>
__global__ void __launch_bounds__(384, 1) fbb_kernel(const __grid_constant__ CUtensorMap tmW,
                                                    const __grid_constant__ CUtensorMap tmX, const Params p) {
  using K = Cfg<MODE, B, CS, MT, STAGES, NTS, HP>;
  constexpr int R = K::R, RT = K::RT, NSUB = K::NSUB, MTL = K::MTL, KC = K::KC, NACC = MT / 2, MTT = K::MTT;
  extern __shared__ uint8_t smem_raw[];
  const uint32_t sbase = (smem_u32(smem_raw) + 1023u) & ~1023u;
  const uint32_t sStage = sbase, sT = sbase + K::OFF_T, sGU = sbase + K::OFF_GU, sH = sbase + K::OFF_H;
  const uint32_t sBar = sbase + K::OFF_BAR;
  // barriers: full[STAGES], empty[STAGES], tfull[NTSB], tempty[NTSB], res, gu_full, gu_empty, h_full, h_empty
  const uint32_t bFull = sBar, bEmpty = sBar + 8 * STAGES, bTFull = sBar + 16 * STAGES,
                 bTEmpty = bTFull + 8 * K::NTSB, bRes = bTEmpty + 8 * K::NTSB, bGUf = bRes + 8, bGUe = bRes + 16,
                 bHf = bRes + 24, bHe = bRes + 32;
  const int tid = threadIdx.x;
  const uint32_t r = CS > 1 ? cluster_ctarank() : 0u;
  const int cid = blockIdx.x / CS;

  if (tid == 0) {
    for (int i = 0; i < STAGES; ++i) { mbar_init(bFull + 8 * i, 1); mbar_init(bEmpty + 8 * i, 1); }
    for (int i = 0; i < K::NTSB; ++i) { mbar_init(bTFull + 8 * i, 1); mbar_init(bTEmpty + 8 * i, 1); }
    mbar_init(bRes, 1);
    mbar_init(bGUf, 1); mbar_init(bGUe, CS);
    mbar_init(bHf, 1); mbar_init(bHe, CS);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    prefetch_tmap(&tmW); prefetch_tmap(&tmX);
  }
  __syncthreads();
  if constexpr (CS > 1) cluster_sync();   // every CTA's barriers exist before any remote access
  if (p.ts && tid == 0) {
    unsigned int smid; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    p.ts[blockIdx.x * 16 + 0] = gtime(); p.ts[blockIdx.x * 16 + 6] = smid;
  }

  if (tid == 0) {
    // ---------------- TMA producer ----------------
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    const uint64_t polf = policy_evict_last();
    int s = 0; uint32_t ph = 0;
    for (int j = cid; j < p.nb; j += p.ncl)
    for (int sub = 0; sub < NSUB; ++sub) {
      const int row0 = ((j * CS + (int)r) * NSUB + sub) * 128;
      for (int kt = 0; kt < KT; ++kt) {
        if constexpr (K::VST) {
          if (j + p.ncl >= p.nb && sub == NSUB - 1 && kt == KT - 12)
            for (int q = 0; q < KC; ++q) prefetch_l2(p.timg + ((size_t)r * 2 * KC + KC + q) * K::CH, K::CH);
        }
        mbar_wait(bEmpty + 8 * s, ph ^ 1);
        mbar_expect_tx(bFull + 8 * s, K::STAGE);
        const uint32_t st = sStage + s * K::STAGE;
        tma_load_2d_hint(st, &tmW, bFull + 8 * s, kt * BK, row0, pol);
        tma_load_2d(st + K::W_BYTES, &tmX, bFull + 8 * s, kt * BK, p.t0);
        if (++s == STAGES) { s = 0; ph ^= 1; }
      }
    }
    if constexpr (K::VST) {
      if (cid < p.nb) {
        for (int pq = 0; pq < KC / K::CPS; ++pq) {
          mbar_wait(bEmpty + 8 * s, ph ^ 1);
          mbar_expect_tx(bFull + 8 * s, K::CPS * K::CH);
          const uint32_t st = sStage + s * K::STAGE;
          const uint8_t* src = p.timg + ((size_t)r * 2 * KC + KC + K::CPS * pq) * K::CH;
#pragma unroll
          for (int c2 = 0; c2 < K::CPS; ++c2) bulk_g2s_hint(st + c2 * K::CH, src + c2 * K::CH, K::CH, bFull + 8 * s, polf);
          if (++s == STAGES) { s = 0; ph ^= 1; }
        }
      }
    }
  } else if (tid == 32) {
    // ---------------- factor producer ----------------
    const uint64_t polf = policy_evict_last();
    if constexpr (MODE == 1) {
      mbar_expect_tx(bRes, 2 * KC * K::CH);
      for (int q = 0; q < 2 * KC; ++q)
        bulk_g2s_hint(sT + q * K::CH, p.timg + ((size_t)r * 2 * KC + q) * K::CH, K::CH, bRes, polf);
    } else if constexpr (MODE == 2) {
      int slot = 0; uint32_t ph = 0;
      for (int j = cid; j < p.nb; j += p.ncl)
      for (int hp = 0; hp < HP; ++hp) {
        const int nq = (K::VST && j + p.ncl >= p.nb) ? KC : 2 * KC;
        for (int q = 0; q < nq; ++q) {
          mbar_wait(bTEmpty + 8 * slot, ph ^ 1);
          mbar_expect_tx(bTFull + 8 * slot, K::CH);
          bulk_g2s_hint(sT + slot * K::CH, p.timg + ((size_t)r * 2 * KC + q) * K::CH, K::CH, bTFull + 8 * slot, polf);
          if (++slot == NTS) { slot = 0; ph ^= 1; }
        }
      }
    }
  } else if (tid >= 128 && tid < 256) {
    // ---------------- GEMM warpgroup ----------------
    const int wt = tid - 128, w = wt >> 5, lane = wt & 31, g = lane >> 2, c = lane & 3;
    const float scale = __ldg(p.sx) * __ldg(p.sw);
    float acc[MTL][NACC];
    int s = 0, prev = 0; uint32_t ph = 0; int it = 0;
    for (int j = cid; j < p.nb; j += p.ncl, ++it)
    for (int sub = 0; sub < NSUB; ++sub) {
#pragma unroll 1
      for (int kt = 0; kt < KT; ++kt) {
        mbar_wait(bFull + 8 * s, ph);
        wg_fence();       // (also keeps the warpgroup's warps in step: removing it cost 2.5 us)
        const uint32_t wa = sStage + s * K::STAGE, xa = wa + K::W_BYTES;
        const uint64_t dw = desc(wa), dx = desc(xa);      // + (byte offset >> 4) moves along K / rows
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
#pragma unroll
          for (int mt = 0; mt < MTL; ++mt)
            wgmma_f8<MT>(acc[mt], dw + (uint64_t)((mt * 8192 + kk * 32) >> 4), dx + (uint64_t)((kk * 32) >> 4), (kt | kk) != 0);
        }
        wg_commit();
        wg_wait<1>();
        if (kt > 0 && wt == 0) mbar_arrive(bEmpty + 8 * prev);
        prev = s;
        if (++s == STAGES) { s = 0; ph ^= 1; }
      }
      wg_wait<0>();
#pragma unroll
      for (int mt = 0; mt < MTL; ++mt) fence_acc<MT>(acc[mt]);
      if (wt == 0) mbar_arrive(bEmpty + 8 * prev);
      if (p.ts && wt == 0 && sub == NSUB - 1) p.ts[blockIdx.x * 16 + (it == 0 ? 1 : 2)] = gtime();

      if constexpr (K::IDENT) {
        const float inv_s = 1.0f / __ldg(p.s);
#pragma unroll
        for (int i = 0; i < MT / 8; ++i)
#pragma unroll
          for (int hf = 0; hf < 2; ++hf)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
              const int n = 8 * i + 2 * c + e, m = 16 * w + g + 8 * hf;
              const float gv = acc[0][4 * i + 2 * hf + e] * scale, uv = acc[1][4 * i + 2 * hf + e] * scale;
              store4(p.out + (size_t)n * NN + (size_t)j * B + (size_t)r * R + sub * 64, m, g,
                     to_e4m3(silu(gv) * uv * inv_s), n < p.mvalid);
            }
      } else {
        const int kc = (int)r * NSUB + sub;              // this sub-block's input chunk of the block
#pragma unroll
        for (int hp = 0; hp < HP; ++hp) {
          const int pi = it * HP + hp;                   // transform pass
          // every GU buffer of the cluster is free: all CTAs finished V (aliased H) or U (SEPH) of the previous pass
          if (pi > 0 && sub == 0) mbar_wait_cl(K::SEPH ? bGUe : bHe, (pi - 1) & 1);
#pragma unroll
          for (int mt = 0; mt < MTL; ++mt)
            store_tile_t<MTT>(sGU + (kc * 2 + mt) * MTT * 128, w, lane,
                              [&](int x) { return acc[mt][x + hp * (MTT / 2)] * scale; });
          fence_proxy_async();
          nbar_sync(1, 128);
          if (wt < CS && wt != (int)r) {
            const uint32_t src = sGU + kc * 2 * MTT * 128;
            bulk_s2peer(src, src, 2 * MTT * 128, bGUf, wt);
          }
          if (wt == 0 && sub == NSUB - 1) {
            if constexpr (CS > 1) mbar_expect_tx(bGUf, (CS - 1) * K::GU_SLICE);
            else mbar_arrive(bGUf);
            if (p.ts) p.ts[blockIdx.x * 16 + 14] = gtime();
          }
        }
      }
    }
  } else if (tid >= 256) {
    // ---------------- transform warpgroup ----------------
    if constexpr (!K::IDENT) {
      const int tt = tid - 256, w = tt >> 5, lane = tt & 31, g = lane >> 2, c = lane & 3;
      const float inv_s = 1.0f / __ldg(p.s);
      if constexpr (K::RES) mbar_wait(bRes, 0);
      int slot = 0, pslot = 0; uint32_t tph = 0; int it = 0;
      for (int j = cid; j < p.nb; j += p.ncl, ++it)
      for (int hp = 0; hp < HP; ++hp) {
        const int pi = it * HP + hp;
        mbar_wait_cl(bGUf, pi & 1);
        if (p.ts && tt == 0) p.ts[blockIdx.x * 16 + 8] = gtime();
        // independent accumulator chains: chain = k-step kk % NCH (a single chain is latency-bound at small N)
        constexpr int NCH = (MTT * RT <= 16) ? 4 : (MTT * RT <= 32) ? 2 : 1;
        float agu[NCH][RT][MTT];   // wgmma N = 2 MTT: columns [0, MTT) gate tokens, [MTT, 2 MTT) up tokens
        // ---- U: [g^T | u^T] = B1slice^T . [gate^T | up^T] ----
#pragma unroll 1
        for (int kc = 0; kc < KC; ++kc) {
          uint32_t A;
          if constexpr (K::RES) A = sT + kc * K::CH;
          else { mbar_wait(bTFull + 8 * slot, tph); A = sT + slot * K::CH; }
          wg_fence();
          const uint64_t dA = desc(A), dG = desc(sGU + (kc * 2) * MTT * 128);
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) {
#pragma unroll
            for (int rt = 0; rt < RT; ++rt)
              wgmma_bf<2 * MTT>(agu[kk % NCH][rt], dA + (uint64_t)((rt * 8192 + kk * 32) >> 4),
                                dG + (uint64_t)((kk * 32) >> 4), (kc != 0) || (kk >= NCH));
          }
          wg_commit();
          if constexpr (!K::RES) {
            wg_wait<1>();
            if (kc > 0 && tt == 0) mbar_arrive(bTEmpty + 8 * pslot);
            pslot = slot;
            if (++slot == NTS) { slot = 0; tph ^= 1; }
          }
        }
        wg_wait<0>();
#pragma unroll
        for (int ch = 0; ch < NCH; ++ch)
#pragma unroll
          for (int rt = 0; rt < RT; ++rt) fence_acc<2 * MTT>(agu[ch][rt]);
#pragma unroll
        for (int ch = 1; ch < NCH; ++ch)
#pragma unroll
          for (int rt = 0; rt < RT; ++rt)
#pragma unroll
            for (int x = 0; x < MTT; ++x) agu[0][rt][x] += agu[ch][rt][x];
        if constexpr (!K::RES) { if (tt == 0) mbar_arrive(bTEmpty + 8 * pslot); }
        if (p.ts && tt == 0) p.ts[blockIdx.x * 16 + 9] = gtime();
        nbar_sync(2, 128);
        if (tt < CS) mbar_arrive_remote_relaxed(bGUe, tt);
        // ---- h = silu(g) u -> own H slice -> peers ----
        if constexpr (K::SEPH) { if (pi > 0) mbar_wait_cl(bHe, (pi - 1) & 1); }   // H buffers free
        else mbar_wait_cl(bGUe, pi & 1);                                             // H aliases GU: all U done
#pragma unroll
        for (int rt = 0; rt < RT; ++rt) {
          const uint32_t base = sH + ((int)r * RT + rt) * MTT * 128;
          store_tile_t<MTT>(base, w, lane, [&](int x) { return silu(agu[0][rt][x]) * agu[0][rt][x + MTT / 2]; });
        }
        fence_proxy_async();
        nbar_sync(2, 128);
        if (tt < CS && tt != (int)r) {
          const uint32_t src = sH + r * K::H_SLICE;
          bulk_s2peer(src, src, K::H_SLICE, bHf, tt);
        }
        if (tt == 0) {
          if constexpr (CS > 1) mbar_expect_tx(bHf, (CS - 1) * K::H_SLICE);
          else mbar_arrive(bHf);
          if (p.ts) p.ts[blockIdx.x * 16 + 10] = gtime();
        }
        mbar_wait_cl(bHf, pi & 1);
        if (p.ts && tt == 0) p.ts[blockIdx.x * 16 + 11] = gtime();
        // ---- V: y^T = B2slice^T . h^T ----
        float ay[NCH][RT][MTT / 2];
        const bool lastb = K::VST && (j + p.ncl >= p.nb);
        const int L0 = ((p.nb - cid + p.ncl - 1) / p.ncl) * NSUB * KT;   // weight stage loads of this CTA
#pragma unroll 1
        for (int kc = 0; kc < KC; ++kc) {
          uint32_t A;
          if constexpr (K::RES) A = sT + (KC + kc) * K::CH;
          else if (lastb) {
            const int idx = L0 + kc / K::CPS, sti = idx % STAGES;
            if (kc % K::CPS == 0) mbar_wait(bFull + 8 * sti, (idx / STAGES) & 1);
            if (p.ts && tt == 0 && kc == 0) p.ts[blockIdx.x * 16 + 13] = gtime();
            if (p.ts && tt == 0 && kc == KC - 1) p.ts[blockIdx.x * 16 + 15] = gtime();
            A = sStage + sti * K::STAGE + (kc % K::CPS) * K::CH;
          } else { mbar_wait(bTFull + 8 * slot, tph); A = sT + slot * K::CH; }
          wg_fence();
          const uint64_t dA = desc(A), dH = desc(sH + kc * MTT * 128);
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) {
#pragma unroll
            for (int rt = 0; rt < RT; ++rt)
              wgmma_bf<MTT>(ay[kk % NCH][rt], dA + (uint64_t)((rt * 8192 + kk * 32) >> 4),
                            dH + (uint64_t)((kk * 32) >> 4), (kc != 0) || (kk >= NCH));
          }
          wg_commit();
          if constexpr (!K::RES) {
            if (!lastb) {
              wg_wait<1>();
              if (kc > 0 && tt == 0) mbar_arrive(bTEmpty + 8 * pslot);
              pslot = slot;
              if (++slot == NTS) { slot = 0; tph ^= 1; }
            }
          }
        }
        wg_wait<0>();
#pragma unroll
        for (int ch = 0; ch < NCH; ++ch)
#pragma unroll
          for (int rt = 0; rt < RT; ++rt) fence_acc<MTT>(ay[ch][rt]);
#pragma unroll
        for (int ch = 1; ch < NCH; ++ch)
#pragma unroll
          for (int rt = 0; rt < RT; ++rt)
#pragma unroll
            for (int x = 0; x < MTT / 2; ++x) ay[0][rt][x] += ay[ch][rt][x];
        if (p.ts && tt == 0) p.ts[blockIdx.x * 16 + 12] = gtime();
        if constexpr (!K::RES) { if (tt == 0 && !lastb) mbar_arrive(bTEmpty + 8 * pslot); }
        nbar_sync(2, 128);
        if (tt < CS) mbar_arrive_remote_relaxed(bHe, tt);
        // ---- y / s -> e4m3 -> h8 ----
#pragma unroll
        for (int rt = 0; rt < RT; ++rt)
#pragma unroll
          for (int i = 0; i < MTT / 8; ++i)
#pragma unroll
            for (int hf = 0; hf < 2; ++hf)
#pragma unroll
              for (int e = 0; e < 2; ++e) {
                const int n = 8 * i + 2 * c + e + hp * MTT, m = 16 * w + g + 8 * hf;
                store4(p.out + (size_t)n * NN + (size_t)j * B + (size_t)r * R + rt * 64, m, g,
                       to_e4m3(ay[0][rt][4 * i + 2 * hf + e] * inv_s), n < p.mvalid);
              }
        if (p.ts && tt == 0) p.ts[blockIdx.x * 16 + 3] = gtime();
      }
    }
  }
  __syncwarp();
  if (p.ts && (tid == 128 || tid == 256)) p.ts[blockIdx.x * 16 + (tid == 128 ? 4 : 5)] = gtime();
  if constexpr (CS > 1) cluster_sync();   // no CTA exits while a peer may still touch its shared memory
  if (tid == 0 && *(volatile unsigned int*)&g_fbb_err) __nanosleep(20000);
}

}  // namespace fbb

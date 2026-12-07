// bfp8v1_fused (protocol v1, 2026-12-07): copy of bfp8_fused_kernel.cu for protocol v1 in MODE 1 (factors resident):
// a third resident factor slice B1u (U_up = blockdiag(B1u), independent of U_gate = blockdiag(B1g)); the factor image is
// [CS][3 KC][R x 64] (B1g chunks, B2 chunks, B1u chunks). U becomes two wgmma per k-step, g^T = B1g_slice^T . gate^T and
// u^T = B1u_slice^T . up^T (N = MTT each, instead of one N = 2 MTT wgmma on [gate | up] with B1's slice). Other modes
// keep bfp8_fused's code and are not instantiated by bfp8v1_fused. Original header follows.
// bfp8_fused: fused BLOCK-SCALED FP8 gate/up GEMM + block-Haar transform (U = blockdiag(B1), SiLU*up, V = blockdiag(B2))
// + 1 x 128 dynamic quantisation of h (token-major scales), with persistent thread-block clusters exchanging gate/up and
// h through distributed shared memory. Ported from fusedblock_b_kernel.cu (per-tensor FP8).
// 32B only (d = 5120, n = 25600).
//
// Per CTA (384 threads):
//   warp 0  (lane 0)  TMA producer: W tile [128 rows x 128 B] + x tile [MT x 128 B] + x-scale tile [MT floats] per stage
//   warp 1  (lane 0)  factor producer: B1/B2 slice chunks [R x 64] BF16 (pre-swizzled images) by cp.async.bulk
//   warps 4-7 (WG1)   GEMM: per 128-wide K slice FP8 wgmma m64nMTk32 into fresh registers, then promotion
//                     acc += partial * (x scale of the token, K group) * (weight scale of the 128 x 128 block)
//                     (DeepGEMM sm90_fp8_gemm_1d2d / CUTLASS example 67 style); then (transform) BF16 gate/up slice ->
//                     own SMEM -> bulk copies to every peer CTA, or (identity) SiLU*up -> 1 x 128 quantisation -> h8, hs
//   warps 8-11 (WG2)  transform: g,u = B1slice^T . GU (BF16 wgmma), h = silu(g) u -> own SMEM + peers,
//                     y = B2slice^T . H -> per-token amax over the 128-group (partner CTA through DSMEM when a CTA holds
//                     64 outputs) -> s = max(amax, 1e-10) / 448 -> e4m3(y / s) -> h8, s -> hs[g * ld + t]
// Hang guard: every mbarrier wait is bounded (globaltimer) and sets g_bff_err instead of trapping.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace bff {

#define DEVI __device__ __forceinline__

constexpr int D = 5120;
constexpr int NN = 25600;
constexpr int BK = 128;
constexpr int KT = D / BK;          // 40 K groups
constexpr int NG = NN / 128;        // 200 output scale groups per token
constexpr int WSU = 8;              // max 64-neuron units per CTA whose weight scales are staged (host-checked)

__device__ unsigned int g_bff_err = 0;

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
DEVI void mbar_arrive_remote_relaxed(uint32_t b, uint32_t rank) {
  asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];" :: "r"(mapa(b, rank)) : "memory");
}
// Bounded wait: after ~2 s without completion, set g_bff_err and return; once the flag is set every later wait returns
// after at most 1024 more polls. No trap, no assert.
#define BFF_WAIT_ASM(SEM)                                                                                               \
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
               :: "r"(b), "r"(parity), "l"((uint64_t)__cvta_generic_to_global(&g_bff_err)) : "memory")
DEVI void mbar_wait(uint32_t b, uint32_t parity) { BFF_WAIT_ASM(""); }
DEVI void mbar_wait_cl(uint32_t b, uint32_t parity) { BFF_WAIT_ASM(".acquire.cluster"); }

DEVI void tma_load_2d(uint32_t dst, const CUtensorMap* m, uint32_t bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
               :: "r"(dst), "l"((uint64_t)m), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
DEVI void tma_load_2d_hint(uint32_t dst, const CUtensorMap* m, uint32_t bar, int c0, int c1, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
               " [%0], [%1, {%3, %4}], [%2], %5;"
               :: "r"(dst), "l"((uint64_t)m), "r"(bar), "r"(c0), "r"(c1), "l"(pol) : "memory");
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
// one float into CTA `rank`'s shared memory at the same offset `a`, completing 4 bytes on that CTA's barrier `bar`
DEVI void st_async_peer(uint32_t a, float v, uint32_t bar, uint32_t rank) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];"
               :: "r"(mapa(a, rank)), "r"(__float_as_uint(v)), "r"(mapa(bar, rank)) : "memory");
}
DEVI unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
// diagnostic stamp k (< 16) of this CTA: only when the variant passed a buffer (p.ts), index bounded by p.ts_n
#define BFF_TS(k, v) do { const int ti_ = (int)blockIdx.x * 16 + (k); if (p.ts != nullptr && ti_ < p.ts_n) p.ts[ti_] = (v); } while (0)
DEVI void prefetch_tmap(const CUtensorMap* m) { asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)m) : "memory"); }
DEVI void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
DEVI void nbar_sync(int id, int cnt) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(cnt) : "memory"); }
DEVI void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
DEVI void cluster_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
DEVI void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
DEVI uint32_t cluster_ctarank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
DEVI float lds(uint32_t a) { float v; asm volatile("ld.shared.f32 %0, [%1];" : "=f"(v) : "r"(a) : "memory"); return v; }
DEVI float2 lds2(uint32_t a) {
  float2 v; asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(v.x), "=f"(v.y) : "r"(a) : "memory"); return v;
}
DEVI void sts(uint32_t a, float v) { asm volatile("st.shared.f32 [%0], %1;" :: "r"(a), "f"(v) : "memory"); }
DEVI void sts8(uint32_t a, uint8_t v) { asm volatile("st.shared.u8 [%0], %1;" :: "r"(a), "h"((uint16_t)v) : "memory"); }
DEVI uint4 lds16(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
  return v;
}
DEVI void sts16(uint32_t a, uint4 v) {
  asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" :: "r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
DEVI void stg16(uint8_t* p, uint4 v) {
  asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
DEVI void sts2(uint32_t a, float2 v) { asm volatile("st.shared.v2.f32 [%0], {%1, %2};" :: "r"(a), "f"(v.x), "f"(v.y) : "memory"); }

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
// 1 / s = 448 / max(amax, 1e-10), as 448 x rcp.approx (rel. error ~2^-23; the format allows multiplying by a
// reciprocal); s itself = max(amax, 1e-10) x fl(1 / 448) (within 1 ulp of the division). Replaces two IEEE divisions
// per token and thread (division subroutine with a slow-path call) in the epilogues.
DEVI float qinv(float amx) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(amx));
  return 448.0f * r;
}
DEVI uint8_t to_e4m3(float v) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(0.0f), "f"(v));
  return (uint8_t)(r & 0xff);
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

// 4 consecutive output neurons (rows m .. m+3, lanes g .. g+3 of the same c) of one token packed into one 4-byte store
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
// max over the 8 lanes of a quad column (lanes with the same c = lane & 3): rows g = 0..7
DEVI float max_over_g(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
  return v;
}

struct Params {
  uint8_t* out;            // h8 + t0 * NN
  float* hs;               // hs + t0 (token-major scales: element (t, g) at g * ldh + t)
  const float* wsp;        // weight scales by unit: [nunits][KT][2] (gate block scale, up block scale)
  const uint8_t* timg;     // factor images: [CS][2 KC][R x 64] BF16, pre-swizzled
  int ldh;                 // hs column stride (>= M)
  int mvalid;              // valid tokens of this token tile
  int nb;                  // blocks (pairs of units for the identity) in n
  int t0;                  // first token of this tile (x row coordinate)
  int ncl;                 // clusters in the grid
  int nunits;              // 64-neuron units in n (= NN / 64), bound of the weight-scale index
  unsigned long long* ts;  // diagnostics (variants *_ts only, else nullptr): 16 globaltimer stamps per CTA
  int ts_n;                // elements of ts (bound of every stamp index)
  uint8_t* gu;             // MODE 4 only: BF16 gate|up rows [mvalid][2 NN] (gu buffer + t0 * 2 NN * 2 bytes), else nullptr
};

// MODE 0: identity (SiLU*up only), 1: transform, factors resident in SMEM, 2: transform, factors streamed (ring of NTS),
// 3: identity with two GEMM warpgroups (warps 4-7 and 8-11), each owning one of the CTA's two 128-groups; the producer
// interleaves their weight tiles stage by stage (even stages -> WG 0, odd stages -> WG 1)
// 4: GEMM only, MODE 3's structure, epilogue = BF16 gate / up rows into a gu buffer [M][2 NN] (gate | up, canonical
// order); triggers programmatic dependent launch at entry (the chained transform kernels, bfp8_fused_g.cu, wait for it)
template <int MODE, int B, int CS, int MT, int STAGES, int NTS, int HP, int SH>
struct Cfg {
  static constexpr bool IDENT = MODE == 0 || MODE == 3 || MODE == 4, RES = MODE == 1, TWO = MODE == 3 || MODE == 4;
  static constexpr bool GUW = MODE == 4;                              // GEMM-only: BF16 gate / up out
  static constexpr int NGW = TWO ? 2 : 1;                             // GEMM warpgroups
  // a CTA streams its R neurons as NSUB sub-blocks of 64 neurons (128 weight rows: 64 gate + 64 up), so every weight
  // tile is [128 rows x 128 B] whatever the cluster geometry
  static constexpr int R = B / CS, RT = R / 64, NSUB = R / 64, MTL = 2, KC = B / 64;
  static constexpr int W_BYTES = 128 * 128, X_BYTES = MT * 128, STAGE = W_BYTES + X_BYTES;
  static constexpr int XS_BYTES = MT * 4, XSB = XS_BYTES < 128 ? 128 : XS_BYTES;   // x-scale tile per stage
  static constexpr int CH = R * 128;
  static constexpr int TBUF = IDENT ? 0 : (RES ? 3 * KC * CH : NTS * CH);   // v1: B1g, B2, B1u slices resident
  static constexpr int MTT = MT / HP;
  static constexpr int GU_BYTES = IDENT ? 0 : KC * 2 * MTT * 128, GU_SLICE = RT * 2 * MTT * 128;
  static constexpr int H_BYTES = IDENT ? 0 : KC * MTT * 128, H_SLICE = RT * MTT * 128;
  static constexpr int NTSB = MODE == 2 ? NTS : 1;
  static constexpr int CPS = W_BYTES >= CH ? W_BYTES / CH : 1;   // factor chunks per weight stage (2 for R = 64)
  static constexpr bool VST = MODE == 2 && W_BYTES >= CH && CPS * STAGES >= KC;
  // full, empty, tfull, tempty, res, h_empty, amx, gu_full[CS], h_full[CS], park[HP - 1], gu_empty[HP]
  static constexpr int NBAR = 2 * STAGES + 2 * NTSB + 3 + 2 * CS + (HP - 1) + HP;
  static constexpr bool SEPH = HP > 1 || SH != 0;      // separate H buffer (token passes, or SH)
  static constexpr bool PAIR = !IDENT && R == 64;      // a 128-group spans CTA r and its partner r ^ 1
  static constexpr int OFF_XS = STAGES * STAGE;
  static constexpr int OFF_T = (OFF_XS + STAGES * XSB + 1023) / 1024 * 1024;
  static constexpr int OFF_GU = OFF_T + TBUF, OFF_H = SEPH ? OFF_GU + GU_BYTES : OFF_GU;
  // token passes (HP > 1): at passes hp >= 1 the GEMM warpgroup parks its gate/up slice in PARK slot hp - 1 and goes
  // on streaming; the transform warpgroup copies it into its own GU slot and pushes it to the peers once every CTA
  // finished U of the previous pass (v10; v9 pushed to itself by a shared::cluster bulk copy, which the sanitizer
  // rejects: "not located in remote CTA")
  static constexpr int PARK_ONE = HP > 1 ? 2 * MTT * 128 : 0, PARK_BYTES = (HP - 1) * PARK_ONE;
  static constexpr int OFF_PARK = SEPH ? OFF_H + H_BYTES : OFF_GU + GU_BYTES;
  static constexpr int OFF_WS = OFF_PARK + PARK_BYTES;
  static constexpr int WS_BYTES = WSU * KT * 8;
  static constexpr int RED_HALF = 4 * MT * 4;                         // [4 warps][MT tokens] partial amax
  static constexpr int OFF_RED = OFF_WS + WS_BYTES;
  static constexpr int OFF_HOLD = OFF_RED + NGW * 2 * RED_HALF;      // RED: per GEMM warpgroup, two halves
  static constexpr int HOLD_ONE = (IDENT && !GUW) ? (MT / 2) * 128 * 4 + MT * 4 : 0;   // first unit's h + amax (identity)
  static constexpr int HOLD_BYTES = NGW * HOLD_ONE;
  static constexpr int OFF_OUT = OFF_HOLD + HOLD_BYTES;                // identity, MT >= 32: staged e4m3 output tile
  // (MODE 4: two BF16 tiles [MT][64], gate and up, per GEMM warpgroup)
  static constexpr int OUT_ONE = GUW ? 2 * MT * 128 : ((IDENT && MT >= 32) ? MT * 128 : 0), OUT_BYTES = NGW * OUT_ONE;
  static constexpr int OFF_AMX = OFF_OUT + OUT_BYTES;
  static constexpr int AMX_HALF = 4 * MT * 4;                         // partner's per-warp partial amax [4][MT]
  static constexpr int AMX_BYTES = PAIR ? 2 * AMX_HALF : 0;           // two pass parities
  static constexpr int OFF_BAR = (OFF_AMX + AMX_BYTES + 7) / 8 * 8;
  static constexpr int SMEM = 1024 + OFF_BAR + NBAR * 8;
  static_assert(R == 64 || R == 128, "R must be 64 or 128");
  static_assert(MT == 8 || MT == 16 || MT == 32 || MT == 64, "MT");
  static_assert(H_BYTES <= GU_BYTES || IDENT, "alias");
  static_assert(SMEM <= 232448, "shared memory");
  static_assert(MODE != 2 || NTS >= 2, "ring needs >= 2 slots");
  static_assert(HP == 1 || ((HP == 2 || HP == 4) && NSUB == 1 && MTT >= 8 && !IDENT), "token passes");
  static_assert(PARK_ONE == 0 || (PARK_ONE == GU_SLICE && OFF_PARK % 1024 == 0 && PARK_ONE % 1024 == 0), "park slots");
  static_assert(SH == 0 || (SH == 1 && !IDENT), "separate H");
  static_assert(!IDENT || (NSUB == 2 && CS == 1 && HP == 1), "identity: one CTA owns whole 128-groups (2 units)");
  static_assert(!PAIR || (CS % 2 == 0), "partner CTA");
  static_assert(!TWO || STAGES % 2 == 0, "two GEMM warpgroups alternate stages");
  static_assert(OFF_OUT % 16 == 0, "16-byte aligned output tile");
  static_assert(OFF_XS % 1024 == 0 && OFF_GU % 1024 == 0 && OFF_H % 1024 == 0 && OFF_WS % 1024 == 0, "alignment");
};

template <int N> DEVI void wgmma_f8(float* d, uint64_t da, uint64_t db, int sc);
template <int N> DEVI void wgmma_bf(float* d, uint64_t da, uint64_t db, int sc);
template <int N> DEVI void fence_acc(float* d);

template <int MODE, int B, int CS, int MT, int STAGES, int NTS, int HP, int SH>
__global__ void __launch_bounds__(384, 1) bff_kernel(const __grid_constant__ CUtensorMap tmW,
                                                    const __grid_constant__ CUtensorMap tmX,
                                                    const __grid_constant__ CUtensorMap tmXS, const Params p) {
  using K = Cfg<MODE, B, CS, MT, STAGES, NTS, HP, SH>;
  constexpr int R = K::R, RT = K::RT, NSUB = K::NSUB, MTL = K::MTL, KC = K::KC, NACC = MT / 2, MTT = K::MTT;
  extern __shared__ uint8_t smem_raw[];
  const uint32_t sbase = (smem_u32(smem_raw) + 1023u) & ~1023u;
  const uint32_t sStage = sbase, sXS = sbase + K::OFF_XS, sT = sbase + K::OFF_T, sGU = sbase + K::OFF_GU,
                 sH = sbase + K::OFF_H, sWS = sbase + K::OFF_WS, sRED = sbase + K::OFF_RED, sHOLD = sbase + K::OFF_HOLD,
                 sAMX = sbase + K::OFF_AMX, sOUT = sbase + K::OFF_OUT, sPARK = sbase + K::OFF_PARK;
  const uint32_t sBar = sbase + K::OFF_BAR;
  // barriers: full[STAGES], empty[STAGES], tfull[NTSB], tempty[NTSB], res, h_empty, amx, gu_full[CS], h_full[CS] (one
  // per source CTA q: its GU / H slice has arrived in this CTA), park[HP - 1] (slot hp - 1 written), gu_empty[HP]
  // (gu_empty[hp]: every CTA finished U of a pass with this token-pass index hp; one phase per block, so that every
  // parity wait is on the current or the immediately preceding phase; v10's single gu_empty with waits on two phases
  // per block deadlocked: a parity wait cannot name a phase two back)
  const uint32_t bFull = sBar, bEmpty = sBar + 8 * STAGES, bTFull = sBar + 16 * STAGES,
                 bTEmpty = bTFull + 8 * K::NTSB, bRes = bTEmpty + 8 * K::NTSB, bHe = bRes + 8,
                 bAmx = bRes + 16, bGUf = bRes + 24, bHf = bGUf + 8 * CS, bPark = bHf + 8 * CS,
                 bGUe = bPark + 8 * (HP - 1);
  const int tid = threadIdx.x;
  // MODE 4: let the chained transform grid be scheduled (it waits for this grid's completion before reading gu)
  if constexpr (K::GUW) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const uint32_t r = CS > 1 ? cluster_ctarank() : 0u;
  const int cid = blockIdx.x / CS;
  bool carr = false;   // this thread already arrived on the final cluster barrier (transform WG, after its last DSMEM use)
  // transform chunk order of this CTA: the i-th 64-wide chunk (of U's input gate/up and V's input h) processed is
  // rot(i), starting with this CTA's own chunks r NSUB .. r NSUB + NSUB - 1, so U and V start on local data while the
  // peers' slices are still arriving; the factor chunks are streamed in the same order. i < KC, r NSUB < KC.
  auto rot = [&](int i) { const int k = i + (int)r * NSUB; return k >= KC ? k - KC : k; };

  if (tid == 0) {
    for (int i = 0; i < STAGES; ++i) { mbar_init(bFull + 8 * i, 1); mbar_init(bEmpty + 8 * i, 4); }
    for (int i = 0; i < K::NTSB; ++i) { mbar_init(bTFull + 8 * i, 1); mbar_init(bTEmpty + 8 * i, 1); }
    mbar_init(bRes, 1);
    for (int q = 0; q < CS; ++q) { mbar_init(bGUf + 8 * q, 1); mbar_init(bHf + 8 * q, 1); }
    for (int q = 0; q < HP; ++q) mbar_init(bGUe + 8 * q, CS);
    mbar_init(bHe, CS);
    mbar_init(bAmx, 1);
    for (int q = 0; q < HP - 1; ++q) mbar_init(bPark + 8 * q, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    prefetch_tmap(&tmW); prefetch_tmap(&tmX); prefetch_tmap(&tmXS);
  }
  __syncthreads();
  if constexpr (CS > 1) cluster_sync();   // every CTA's barriers exist before any remote access

  if (tid == 0) {
    BFF_TS(0, gtime());
    { uint32_t smid; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid)); BFF_TS(6, (unsigned long long)smid); }
    // ---------------- TMA producer ----------------
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    const uint64_t polf = policy_evict_last();
    int s = 0; uint32_t ph = 0;
    if constexpr (K::TWO) {
      // two GEMM warpgroups: blocks j0 = cid (WG 0) and j0 + ncl (WG 1) (host: nb == 2 ncl), interleaved per K group;
      // with STAGES even, stage s goes to WG s % 2
      for (int sub = 0; sub < NSUB; ++sub)
      for (int kt = 0; kt < KT; ++kt)
      for (int jj = 0; jj < 2; ++jj) {
        const int row0 = ((cid + jj * p.ncl) * NSUB + sub) * 128;
        mbar_wait(bEmpty + 8 * s, ph ^ 1);
        mbar_expect_tx(bFull + 8 * s, K::STAGE + K::XS_BYTES);
        const uint32_t st = sStage + s * K::STAGE;
        tma_load_2d_hint(st, &tmW, bFull + 8 * s, kt * BK, row0, pol);
        tma_load_2d(st + K::W_BYTES, &tmX, bFull + 8 * s, kt * BK, p.t0);
        tma_load_2d(sXS + s * K::XSB, &tmXS, bFull + 8 * s, p.t0, kt);
        if (++s == STAGES) { s = 0; ph ^= 1; }
      }
    } else
    for (int j = cid; j < p.nb; j += p.ncl)
    for (int sub = 0; sub < NSUB; ++sub) {
      const int row0 = ((j * CS + (int)r) * NSUB + sub) * 128;
      for (int kt = 0; kt < KT; ++kt) {
        if constexpr (K::VST) {
          if (j + p.ncl >= p.nb && sub == NSUB - 1 && kt == KT - 12)
            for (int q = 0; q < KC; ++q) prefetch_l2(p.timg + ((size_t)r * 2 * KC + KC + q) * K::CH, K::CH);
        }
        mbar_wait(bEmpty + 8 * s, ph ^ 1);
        mbar_expect_tx(bFull + 8 * s, K::STAGE + K::XS_BYTES);
        const uint32_t st = sStage + s * K::STAGE;
        tma_load_2d_hint(st, &tmW, bFull + 8 * s, kt * BK, row0, pol);
        tma_load_2d(st + K::W_BYTES, &tmX, bFull + 8 * s, kt * BK, p.t0);
        tma_load_2d(sXS + s * K::XSB, &tmXS, bFull + 8 * s, p.t0, kt);
        if (++s == STAGES) { s = 0; ph ^= 1; }
      }
    }
    if constexpr (K::VST) {
      if (cid < p.nb) {
        for (int pq = 0; pq < KC / K::CPS; ++pq) {
          mbar_wait(bEmpty + 8 * s, ph ^ 1);
          mbar_expect_tx(bFull + 8 * s, K::CPS * K::CH);
          const uint32_t st = sStage + s * K::STAGE;
#pragma unroll
          for (int c2 = 0; c2 < K::CPS; ++c2)
            bulk_g2s_hint(st + c2 * K::CH, p.timg + ((size_t)r * 2 * KC + KC + rot(K::CPS * pq + c2)) * K::CH, K::CH,
                          bFull + 8 * s, polf);
          if (++s == STAGES) { s = 0; ph ^= 1; }
        }
      }
    }
  } else if (tid == 32) {
    // ---------------- factor producer ----------------
    const uint64_t polf = policy_evict_last();
    if constexpr (MODE == 1) {
      mbar_expect_tx(bRes, 3 * KC * K::CH);                       // v1: B1g, B2 and B1u slices of this CTA
      for (int q = 0; q < 3 * KC; ++q)
        bulk_g2s_hint(sT + q * K::CH, p.timg + ((size_t)r * 3 * KC + q) * K::CH, K::CH, bRes, polf);
    } else if constexpr (MODE == 2) {
      int slot = 0; uint32_t ph = 0;
      for (int j = cid; j < p.nb; j += p.ncl)
      for (int hp = 0; hp < HP; ++hp) {
        const int nq = (K::VST && j + p.ncl >= p.nb) ? KC : 2 * KC;
        for (int q = 0; q < nq; ++q) {
          mbar_wait(bTEmpty + 8 * slot, ph ^ 1);
          mbar_expect_tx(bTFull + 8 * slot, K::CH);
          const int qc = q < KC ? rot(q) : KC + rot(q - KC);
          bulk_g2s_hint(sT + slot * K::CH, p.timg + ((size_t)r * 2 * KC + qc) * K::CH, K::CH, bTFull + 8 * slot, polf);
          if (++slot == NTS) { slot = 0; ph ^= 1; }
        }
      }
    }
  } else if ((tid >= 128 && tid < 256) || (K::TWO && tid >= 256)) {
    // ---------------- GEMM warpgroup (MODE 3: two of them, wgi = 0 / 1) ----------------
    const int wgi = K::TWO ? (tid >> 8) : 0;              // tid 128..255 -> 0, 256..383 -> 1
    const int wt = tid & 127, w = wt >> 5, lane = wt & 31, g = lane >> 2, c = lane & 3;
    const int nbid = 1 + wgi;                             // named barrier of this warpgroup (ids 1, 2)
    // stage this warpgroup's weight block scales (gate, up) for every unit it streams, all K groups: [iu][kt][2]
    {
      const int nblk = cid < p.nb ? (p.nb - cid + p.ncl - 1) / p.ncl : 0;
      const int iu0 = K::TWO ? wgi * NSUB : 0, niu = K::TWO ? NSUB : nblk * NSUB;
      for (int i = wt; i < niu * KT; i += 128) {
        const int iu = iu0 + i / KT, kt = i - (i / KT) * KT;
        const int u = ((cid + (iu / NSUB) * p.ncl) * CS + (int)r) * NSUB + iu % NSUB;
        if (iu < WSU && u < p.nunits)
          sts2(sWS + (iu * KT + kt) * 8, __ldg(reinterpret_cast<const float2*>(p.wsp) + (size_t)u * KT + kt));
      }
      nbar_sync(nbid, 128);
    }
    float acc[MTL][NACC], part[MTL][NACC];
    // promotion of one 128-wide K group: a += pp * (x scale of the token, kt) * (weight block scale wsc, kt)
    // x scales: in registers read before the waits (MT <= 32), else read from the stage's x-scale tile here (MT = 64:
    // 16 more live registers would spill)
    constexpr bool XREG = MT <= 32;
    auto promote = [&](float* a, const float* pp, float wsc, const float* xsv, uint32_t xsa) {
#pragma unroll
      for (int i = 0; i < MT / 8; ++i) {
        float x0, x1;
        if constexpr (XREG) { x0 = xsv[2 * i]; x1 = xsv[2 * i + 1]; }
        else { const float2 xv = lds2(xsa + (8 * i + 2 * c) * 4); x0 = xv.x; x1 = xv.y; }
        const float s0 = wsc * x0, s1 = wsc * x1;
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int x = 4 * i + 2 * hf;
          a[x] = fmaf(pp[x], s0, a[x]);
          a[x + 1] = fmaf(pp[x + 1], s1, a[x + 1]);
        }
      }
    };
    // stage sequence: this warpgroup's q-th stage is s = q mod STAGES, parity (q / STAGES) & 1, with q = NGW i + wgi
    int q = wgi;
    for (int j = cid + wgi * p.ncl, it = wgi; j < p.nb; j += K::NGW * p.ncl, it += K::NGW)
    for (int sub = 0; sub < NSUB; ++sub) {
      const uint32_t wsa = sWS + (it * NSUB + sub) * KT * 8;     // (it * NSUB + sub) < WSU: host-checked
#pragma unroll
      for (int mt = 0; mt < MTL; ++mt)
#pragma unroll
        for (int x = 0; x < NACC; ++x) acc[mt][x] = 0.0f;
      // Per K group kt: the gate product (part[0]) and the up product (part[1]) are committed as two wgmma groups;
      // wait_group 1 retires the gate group, whose promotion then overlaps the up group's wgmmas; wait_group 0 retires
      // the up group. No wgmma is in flight across the loop back-edge: a group in flight across it made ptxas
      // serialise every wgmma of the kernel (C7514, v2). Scales are read into registers before the waits.
#pragma unroll 1
      for (int kt = 0; kt < KT; ++kt) {
        const int s = q % STAGES; const uint32_t ph = (uint32_t)(q / STAGES) & 1u;
        q += K::NGW;
        mbar_wait(bFull + 8 * s, ph);
        const uint32_t wa = sStage + s * K::STAGE, xa = wa + K::W_BYTES;
        const uint64_t dw = desc(wa), dx = desc(xa);      // + (byte offset >> 4) moves along K / rows
        fence_acc<MT>(part[0]);
        fence_acc<MT>(part[1]);
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
          wgmma_f8<MT>(part[0], dw + (uint64_t)((kk * 32) >> 4), dx + (uint64_t)((kk * 32) >> 4), kk != 0);
        wg_commit();                                      // gate group
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
          wgmma_f8<MT>(part[1], dw + (uint64_t)((8192 + kk * 32) >> 4), dx + (uint64_t)((kk * 32) >> 4), kk != 0);
        wg_commit();                                      // up group
        const float2 wsc = lds2(wsa + kt * 8);           // (gate block scale, up block scale) of K group kt
        const uint32_t xsa = sXS + s * K::XSB;            // x-scale tile of this stage: MT floats
        float xsv[XREG ? MT / 4 : 1];                     // x scales of this thread's tokens 8 i + 2 c + e
        if constexpr (XREG) {
#pragma unroll
          for (int i = 0; i < MT / 8; ++i) {
            const float2 xv = lds2(xsa + (8 * i + 2 * c) * 4);
            xsv[2 * i] = xv.x; xsv[2 * i + 1] = xv.y;
          }
        }
        wg_wait<1>();                                     // gate group retired (up group may run)
        fence_acc<MT>(part[0]);
        promote(acc[0], part[0], wsc.x, xsv, xsa);
        wg_wait<0>();                                     // up group retired
        fence_acc<MT>(part[1]);
        promote(acc[1], part[1], wsc.y, xsv, xsa);
        __syncwarp();
        if (lane == 0) mbar_arrive(bEmpty + 8 * s);       // one arrive per GEMM warp (count 4), after its last read
      }
      if (wt == 0 && sub == NSUB - 1) {
        if (it == 0) BFF_TS(1, gtime());
        if (j + p.ncl >= p.nb) BFF_TS(2, gtime());
      }

      if constexpr (K::GUW) {
        // ---- MODE 4 epilogue: BF16 gate / up of unit u = 2 j + sub (neurons 64 u .. 64 u + 63) -> gu rows: tiles
        //      [MT tokens][64 neurons] by stmatrix, then coalesced 16-byte stores (row < mvalid) ----
        const uint32_t tg = sOUT + wgi * K::OUT_ONE, tu = tg + MT * 128;
        store_tile_t<MT>(tg, w, lane, [&](int x) { return acc[0][x]; });
        store_tile_t<MT>(tu, w, lane, [&](int x) { return acc[1][x]; });
        nbar_sync(nbid, 128);
        const int u = j * NSUB + sub;                     // < NN / 64 (j < nb = NN / 128, sub < 2)
#pragma unroll
        for (int k = wt; k < MT * 16; k += 128) {
          const int row = k >> 4, q = k & 15, lc = q & 7;  // token row, 16-byte chunk (gate 0..7, up 8..15)
          if (row < p.mvalid && u < p.nunits) {
            const uint32_t src = (q < 8 ? tg : tu) + row * 128 + ((lc ^ (row & 7)) << 4);
            stg16(p.gu + (size_t)row * (4 * NN) + (q < 8 ? 0 : 2 * NN) + (size_t)u * 128 + lc * 16, lds16(src));
          }
        }
        nbar_sync(nbid, 128);                             // tiles free for the next unit
        if (wt == 0 && j + p.ncl >= p.nb) BFF_TS(10, gtime());
      } else if constexpr (K::IDENT) {
        // ---- identity epilogue: h = silu(gate) * up; 1 x 128 quantisation over the pair of units (sub 0, sub 1) ----
        float hv[NACC];
#pragma unroll
        for (int x = 0; x < NACC; ++x) hv[x] = silu(acc[0][x]) * acc[1][x];
        float am[MT / 4];
#pragma unroll
        for (int i = 0; i < MT / 8; ++i)
#pragma unroll
          for (int e = 0; e < 2; ++e) am[2 * i + e] = max_over_g(fmaxf(fabsf(hv[4 * i + e]), fabsf(hv[4 * i + 2 + e])));
        const uint32_t red = sRED + (wgi * 2 + sub) * K::RED_HALF;
        if (g == 0) {
#pragma unroll
          for (int i = 0; i < MT / 8; ++i)
#pragma unroll
            for (int e = 0; e < 2; ++e) sts(red + (w * MT + 8 * i + 2 * c + e) * 4, am[2 * i + e]);
        }
        nbar_sync(nbid, 128);
#pragma unroll
        for (int i = 0; i < MT / 8; ++i)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int n = 8 * i + 2 * c + e;
            am[2 * i + e] = fmaxf(fmaxf(lds(red + n * 4), lds(red + (MT + n) * 4)),
                                  fmaxf(lds(red + (2 * MT + n) * 4), lds(red + (3 * MT + n) * 4)));
          }
        const uint32_t hold = sHOLD + wgi * K::HOLD_ONE, amh = hold + (MT / 2) * 128 * 4;
        if (sub == 0) {
          // first 64 neurons of the 128-group: keep h (thread-private slots) and the per-token amax for sub 1
#pragma unroll
          for (int x = 0; x < NACC; ++x) sts(hold + (x * 128 + wt) * 4, hv[x]);
          if (w == 0 && g == 0) {
#pragma unroll
            for (int i = 0; i < MT / 8; ++i)
#pragma unroll
              for (int e = 0; e < 2; ++e) sts(amh + (8 * i + 2 * c + e) * 4, am[2 * i + e]);
          }
        } else {
          uint8_t* base = p.out + (size_t)j * 128;
          // MT >= 32: the e4m3 bytes go to an SMEM tile [MT][128] (16-byte chunks XOR-swizzled by row & 7, byte stores,
          // no shuffles), then the warpgroup copies it out with coalesced 16-byte stores; MT <= 16: direct 4-byte
          // stores (store4)
          constexpr bool STAGED = K::OUT_ONE > 0;
          const uint32_t ot = sOUT + wgi * K::OUT_ONE;
#pragma unroll
          for (int i = 0; i < MT / 8; ++i)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
              const int n = 8 * i + 2 * c + e;
              const float amx = fmaxf(fmaxf(am[2 * i + e], lds(amh + n * 4)), 1e-10f);
              const float sc = amx * (1.0f / 448.0f), inv = qinv(amx);
#pragma unroll
              for (int hf = 0; hf < 2; ++hf) {
                const int x = 4 * i + 2 * hf + e, m = 16 * w + g + 8 * hf;
                const uint8_t q0 = to_e4m3(lds(hold + (x * 128 + wt) * 4) * inv), q1 = to_e4m3(hv[x] * inv);
                if constexpr (STAGED) {
                  // row n < MT, columns m and 64 + m < 128: byte (n, col) at n 128 + ((col >> 4) ^ (n & 7)) 16 + col & 15
                  sts8(ot + n * 128 + ((((m >> 4) ^ n) & 7) << 4) + (m & 15), q0);
                  sts8(ot + n * 128 + (((((64 + m) >> 4) ^ n) & 7) << 4) + (m & 15), q1);
                } else {
                  store4(base + (size_t)n * NN, m, g, q0, n < p.mvalid);
                  store4(base + (size_t)n * NN + 64, m, g, q1, n < p.mvalid);
                }
              }
              if (w == 0 && g == 0 && n < p.mvalid && j < NG) p.hs[(size_t)j * p.ldh + n] = sc;
            }
          if constexpr (STAGED) {
            nbar_sync(nbid, 128);
            // copy-out: MT rows x 8 chunks of 16 bytes; chunk k: row k >> 3 (< MT), logical chunk k & 7
#pragma unroll
            for (int k = wt; k < MT * 8; k += 128) {
              const int row = k >> 3, ch = k & 7;
              if (row < p.mvalid)
                stg16(base + (size_t)row * NN + ch * 16, lds16(ot + row * 128 + ((ch ^ (row & 7)) << 4)));
            }
          }
          if (wt == 0 && j + p.ncl >= p.nb) BFF_TS(10, gtime());
        }
      } else {
        const int kc = (int)r * NSUB + sub;              // this sub-block's input chunk of the block
#pragma unroll
        for (int hp = 0; hp < HP; ++hp) {
          const int pi = it * HP + hp;                   // transform pass
          if constexpr (HP > 1) {
            if (hp > 0) {
              // pass hp >= 1: park this CTA's gate/up slice (tokens hp MTT ..) in PARK slot hp - 1 and go on streaming;
              // the transform warpgroup copies / pushes it. The slot is free: its previous content (block it - 1)
              // was consumed by every CTA's U of pass (it - 1) HP + hp, which precedes the bGUe waits below at hp = 0
#pragma unroll
              for (int mt = 0; mt < MTL; ++mt)
                store_tile_t<MTT>(sPARK + (hp - 1) * K::PARK_ONE + mt * MTT * 128, w, lane,
                                  [&](int x) { return acc[mt][x + hp * (MTT / 2)]; });
              fence_proxy_async();
              nbar_sync(1, 128);
              if (wt == 0) mbar_arrive(bPark + 8 * (hp - 1));
              if (wt == 0 && j + p.ncl >= p.nb && hp == HP - 1) BFF_TS(3, gtime());
              continue;
            }
            // hp = 0 (NSUB = 1): every GU buffer of the cluster is free once all CTAs finished U of every pass of the
            // previous block: phase it - 1 of gu_empty[h] for every h (phase it - 2 was waited at block it - 1; phase
            // it needs this warpgroup's slices of block it, written below)
            if (it > 0)
              for (int h = 0; h < HP; ++h) mbar_wait_cl(bGUe + 8 * h, (uint32_t)(it - 1) & 1u);
          } else {
            // every GU buffer of the cluster is free: all CTAs finished V (aliased H) or U (SEPH) of the previous pass
            if (pi > 0 && sub == 0) mbar_wait_cl(K::SEPH ? bGUe : bHe, (pi - 1) & 1);
          }
#pragma unroll
          for (int mt = 0; mt < MTL; ++mt)
            store_tile_t<MTT>(sGU + (kc * 2 + mt) * MTT * 128, w, lane,
                              [&](int x) { return acc[mt][x + hp * (MTT / 2)]; });
          fence_proxy_async();
          nbar_sync(1, 128);
          if (wt < CS && wt != (int)r) {
            const uint32_t src = sGU + kc * 2 * MTT * 128;
            bulk_s2peer(src, src, 2 * MTT * 128, bGUf + 8 * r, wt);     // peer wt's barrier for source r
          }
          if (sub == NSUB - 1 && wt < CS) {
            if (wt == (int)r) mbar_arrive(bGUf + 8 * r);                  // own slice written (all NSUB sub-blocks)
            else mbar_expect_tx(bGUf + 8 * wt, K::GU_SLICE);              // peer wt's slice: GU_SLICE bytes
          }
          if (wt == 0 && sub == NSUB - 1 && j + p.ncl >= p.nb && hp == HP - 1) BFF_TS(3, gtime());
        }
      }
    }
  } else if (!K::TWO && tid >= 256) {
    // ---------------- transform warpgroup ----------------
    if constexpr (!K::IDENT) {
      const int tt = tid - 256, w = tt >> 5, lane = tt & 31, g = lane >> 2, c = lane & 3;
      if constexpr (K::RES) mbar_wait(bRes, 0);
      int slot = 0, pslot = 0; uint32_t tph = 0; int it = 0;
      for (int j = cid; j < p.nb; j += p.ncl, ++it)
      for (int hp = 0; hp < HP; ++hp) {
        const int pi = it * HP + hp;
        const bool lastp = (j + p.ncl >= p.nb) && hp == HP - 1;    // diagnostics: last pass of the last block
        if constexpr (HP > 1) {
          if (hp > 0) {
            // pass hp >= 1: once every CTA finished U of pass pi - 1 (all GU slots of the cluster free) and the GEMM
            // warpgroup parked this CTA's slice, push it to every peer (lane tt -> CTA tt != r, on tt's barrier for
            // source r; and expect tt's slice on this CTA's barrier for source tt), and copy it locally into this
            // CTA's own GU slot r (no shared::cluster copy to the issuing CTA itself)
            mbar_wait_cl(bGUe + 8 * (hp - 1), (uint32_t)it & 1u);    // pass pi - 1 = it HP + hp - 1
            mbar_wait(bPark + 8 * (hp - 1), (uint32_t)it & 1u);
            const uint32_t src = sPARK + (hp - 1) * K::PARK_ONE, own = sGU + (int)r * K::GU_SLICE;
            if (tt < CS && tt != (int)r) {
              bulk_s2peer(own, src, K::PARK_ONE, bGUf + 8 * r, tt);
              mbar_expect_tx(bGUf + 8 * tt, K::GU_SLICE);
            }
#pragma unroll
            for (int k = tt; k < K::PARK_ONE / 16; k += 128) sts16(own + 16 * k, lds16(src + 16 * k));
            fence_proxy_async();
            nbar_sync(2, 128);
            if (tt == 0) mbar_arrive(bGUf + 8 * r);                       // own slice of this pass in place
          }
        }
        if (tt == 0 && lastp) BFF_TS(4, gtime());
        // independent accumulator chains: chain = k-step kk % NCH
        constexpr int NCH = (MTT * RT <= 16) ? 4 : (MTT * RT <= 32) ? 2 : 1;
        static_assert(K::RES, "bfp8v1_fused: MODE 1 (resident factors) only");
        // v1: g^T = B1g_slice^T . gate^T and u^T = B1u_slice^T . up^T, two N = MTT accumulators (same registers as
        // bfp8_fused's one N = 2 MTT accumulator [g | u])
        float agv[NCH][RT][MTT / 2], auv[NCH][RT][MTT / 2];
#pragma unroll 1
        for (int i = 0; i < KC; ++i) {
          const int kc = rot(i);
          if (kc % NSUB == 0) mbar_wait_cl(bGUf + 8 * (kc / NSUB), pi & 1);   // source CTA kc / NSUB's slice
          const uint32_t Ag = sT + kc * K::CH, Au = sT + (2 * KC + kc) * K::CH;   // B1g chunk kc, B1u chunk kc
          wg_fence();
          const uint64_t dAg = desc(Ag), dAu = desc(Au), dG = desc(sGU + (kc * 2) * MTT * 128),
                         dU = desc(sGU + (kc * 2 + 1) * MTT * 128);
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) {
#pragma unroll
            for (int rt = 0; rt < RT; ++rt) {
              wgmma_bf<MTT>(agv[kk % NCH][rt], dAg + (uint64_t)((rt * 8192 + kk * 32) >> 4),
                            dG + (uint64_t)((kk * 32) >> 4), (i != 0) || (kk >= NCH));
              wgmma_bf<MTT>(auv[kk % NCH][rt], dAu + (uint64_t)((rt * 8192 + kk * 32) >> 4),
                            dU + (uint64_t)((kk * 32) >> 4), (i != 0) || (kk >= NCH));
            }
          }
          wg_commit();
          if constexpr (!K::RES) {
            wg_wait<1>();
            if (i > 0 && tt == 0) mbar_arrive(bTEmpty + 8 * pslot);
            pslot = slot;
            if (++slot == NTS) { slot = 0; tph ^= 1; }
          }
        }
        wg_wait<0>();
#pragma unroll
        for (int ch = 0; ch < NCH; ++ch)
#pragma unroll
          for (int rt = 0; rt < RT; ++rt) { fence_acc<MTT>(agv[ch][rt]); fence_acc<MTT>(auv[ch][rt]); }
#pragma unroll
        for (int ch = 1; ch < NCH; ++ch)
#pragma unroll
          for (int rt = 0; rt < RT; ++rt)
#pragma unroll
            for (int x = 0; x < MTT / 2; ++x) { agv[0][rt][x] += agv[ch][rt][x]; auv[0][rt][x] += auv[ch][rt][x]; }
        if constexpr (!K::RES) { if (tt == 0) mbar_arrive(bTEmpty + 8 * pslot); }
        nbar_sync(2, 128);
        if (tt == 0 && lastp) BFF_TS(5, gtime());
        if (tt < CS) mbar_arrive_remote_relaxed(bGUe + 8 * hp, tt);
        // ---- h = silu(g) u -> own H slice -> peers ----
        if constexpr (K::SEPH) { if (pi > 0) mbar_wait_cl(bHe, (pi - 1) & 1); }   // H buffers free
        else mbar_wait_cl(bGUe, pi & 1);                                             // H aliases GU: all U done
#pragma unroll
        for (int rt = 0; rt < RT; ++rt) {
          const uint32_t base = sH + ((int)r * RT + rt) * MTT * 128;
          store_tile_t<MTT>(base, w, lane, [&](int x) { return silu(agv[0][rt][x]) * auv[0][rt][x]; });
        }
        fence_proxy_async();
        nbar_sync(2, 128);
        if (tt < CS && tt != (int)r) {
          const uint32_t src = sH + r * K::H_SLICE;
          bulk_s2peer(src, src, K::H_SLICE, bHf + 8 * r, tt);            // peer tt's barrier for source r
        }
        if (tt < CS) {
          if (tt == (int)r) mbar_arrive(bHf + 8 * r);                     // own h slice written
          else mbar_expect_tx(bHf + 8 * tt, K::H_SLICE);                  // peer tt's slice: H_SLICE bytes
        }
        if (tt == 0 && lastp) BFF_TS(7, gtime());
        // ---- V: y^T = B2slice^T . h^T ----
        float ay[NCH][RT][MTT / 2];
        const bool lastb = K::VST && (j + p.ncl >= p.nb);
        const int L0 = ((p.nb - cid + p.ncl - 1) / p.ncl) * NSUB * KT;   // weight stage loads of this CTA
#pragma unroll 1
        for (int i = 0; i < KC; ++i) {
          const int kc = rot(i);
          if (kc % RT == 0) mbar_wait_cl(bHf + 8 * (kc / RT), pi & 1);         // source CTA kc / RT's h slice
          uint32_t A;
          if constexpr (K::RES) A = sT + (KC + kc) * K::CH;
          else if (lastb) {
            const int idx = L0 + i / K::CPS, sti = idx % STAGES;
            if (i % K::CPS == 0) mbar_wait(bFull + 8 * sti, (idx / STAGES) & 1);
            A = sStage + sti * K::STAGE + (i % K::CPS) * K::CH;               // chunk rot(i) (producer order)
          } else { mbar_wait(bTFull + 8 * slot, tph); A = sT + slot * K::CH; }
          wg_fence();
          const uint64_t dA = desc(A), dH = desc(sH + kc * MTT * 128);
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) {
#pragma unroll
            for (int rt = 0; rt < RT; ++rt)
              wgmma_bf<MTT>(ay[kk % NCH][rt], dA + (uint64_t)((rt * 8192 + kk * 32) >> 4),
                            dH + (uint64_t)((kk * 32) >> 4), (i != 0) || (kk >= NCH));
          }
          wg_commit();
          if constexpr (!K::RES) {
            if (!lastb) {
              wg_wait<1>();
              if (i > 0 && tt == 0) mbar_arrive(bTEmpty + 8 * pslot);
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
        if constexpr (!K::RES) { if (tt == 0 && !lastb) mbar_arrive(bTEmpty + 8 * pslot); }
        nbar_sync(2, 128);
        if (tt == 0 && lastp) BFF_TS(8, gtime());
        if (tt < CS) mbar_arrive_remote_relaxed(bHe, tt);
        // ---- 1 x 128 quantisation: per-token amax over the group (this CTA's R outputs; with R = 64 the partner
        //      CTA r ^ 1 holds the other half), s = max(amax, 1e-10) / 448, q = e4m3(y / s) ----
        float am[MTT / 4];
#pragma unroll
        for (int i = 0; i < MTT / 8; ++i)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            float v = 0.0f;
#pragma unroll
            for (int rt = 0; rt < RT; ++rt)
              v = fmaxf(v, fmaxf(fabsf(ay[0][rt][4 * i + e]), fabsf(ay[0][rt][4 * i + 2 + e])));
            am[2 * i + e] = max_over_g(v);
          }
        // per-warp partial amax [4 warps][MTT tokens]: into this CTA's RED half and (R = 64) at the same time into the
        // partner's AMX half by st.async, so the local reduction and the remote exchange overlap (one step, not two)
        const uint32_t red = sRED + (pi & 1) * K::RED_HALF;
        const uint32_t amx = sAMX + (pi & 1) * K::AMX_HALF;
        if constexpr (K::PAIR) { if (tt == 0) mbar_expect_tx(bAmx, 4 * MTT * 4); }
        if (g == 0) {
#pragma unroll
          for (int i = 0; i < MTT / 8; ++i)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
              const uint32_t o = (w * MTT + 8 * i + 2 * c + e) * 4;      // < 4 * MTT * 4 <= RED_HALF, AMX_HALF
              sts(red + o, am[2 * i + e]);
              if constexpr (K::PAIR) st_async_peer(amx + o, am[2 * i + e], bAmx, r ^ 1u);
            }
        }
        nbar_sync(2, 128);
#pragma unroll
        for (int i = 0; i < MTT / 8; ++i)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int n = 8 * i + 2 * c + e;
            am[2 * i + e] = fmaxf(fmaxf(lds(red + n * 4), lds(red + (MTT + n) * 4)),
                                  fmaxf(lds(red + (2 * MTT + n) * 4), lds(red + (3 * MTT + n) * 4)));
          }
        if constexpr (K::PAIR) {
          mbar_wait_cl(bAmx, pi & 1);
#pragma unroll
          for (int i = 0; i < MTT / 8; ++i)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
              const int n = 8 * i + 2 * c + e;
              am[2 * i + e] = fmaxf(am[2 * i + e],
                                    fmaxf(fmaxf(lds(amx + n * 4), lds(amx + (MTT + n) * 4)),
                                          fmaxf(lds(amx + (2 * MTT + n) * 4), lds(amx + (3 * MTT + n) * 4))));
            }
        }
        if (tt == 0 && lastp) BFF_TS(9, gtime());
        // last pass: every DSMEM access of this warpgroup is done (all incoming GU / H / amax data received and waited
        // on, remote arrives issued): arrive on the final cluster barrier now, so that the exit barrier's latency
        // overlaps the quantisation and the stores; the wait stays at the end of the kernel (lastp is uniform)
        if constexpr (CS > 1) { if (lastp) { __syncwarp(); cluster_arrive(); carr = true; } }
        const int grp = (j * B + (int)r * R) / 128;
#pragma unroll
        for (int i = 0; i < MTT / 8; ++i)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int n = 8 * i + 2 * c + e + hp * MTT;
            const float amx = fmaxf(am[2 * i + e], 1e-10f);
            const float sc = amx * (1.0f / 448.0f), inv = qinv(amx);
#pragma unroll
            for (int rt = 0; rt < RT; ++rt)
#pragma unroll
              for (int hf = 0; hf < 2; ++hf) {
                const int m = 16 * w + g + 8 * hf;
                store4(p.out + (size_t)n * NN + (size_t)j * B + (size_t)r * R + rt * 64, m, g,
                       to_e4m3(ay[0][rt][4 * i + 2 * hf + e] * inv), n < p.mvalid);
              }
            if (w == 0 && g == 0 && n < p.mvalid && grp < NG && (!K::PAIR || (r & 1u) == 0u))
              p.hs[(size_t)grp * p.ldh + n] = sc;
          }
        if (tt == 0 && lastp) BFF_TS(10, gtime());
      }
    }
  }
  __syncwarp();
  if (tid == 256 || (K::IDENT && tid == 128)) BFF_TS(11, gtime());
  // no CTA exits while a peer may still touch its shared memory: every thread arrives exactly once (the transform WG
  // possibly early, above), then waits
  if constexpr (CS > 1) { if (!carr) cluster_arrive(); cluster_wait(); }
  if (tid == 0) BFF_TS(12, gtime());
  if (tid == 0 && *(volatile unsigned int*)&g_bff_err) __nanosleep(20000);
}

}  // namespace bff

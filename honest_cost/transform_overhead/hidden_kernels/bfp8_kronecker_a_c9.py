# bfp8_kronecker_a, 8B (R x C = 96 x 128): "c9", a CUDA kernel with bounded mbarrier waits (replaces the Gluon k8b,
# whose two warpgroups work on one token in lock step). A token row viewed row-major as X (96 r x 128 c).
# One CTA per SM, 2 warpgroups (256 threads), tokens blockIdx.x + k * gridDim.x. Orientation:
#   S1  W^T = Q1^T X^T    M = c' (2 tiles of 64), N = r (96), K = c (128): A = Q1^T K-major (SMEM), B = X [r][c] (SMEM, TMA)
#   S2  G^T = W^T P1      A = W^T (registers, from S1's accumulators), B = P1^T [r'][r] K-major (SMEM); the same for U^T;
#       G and U rounded to BF16 (as kronecker_a); H^T = silu(G^T) * U^T (FP32 SiLU, ex2.approx + rcp.approx as baseline
#       v2), rounded to BF16
#   S3  Z^T = H^T P2      A = H^T (registers), B = P2^T K-major; Z^T [c'][r''] (= (P2^T H)^T) -> BF16 -> SMEM with
#                         stmatrix, MN-major [K = c'][M = r''] in two 64-wide r'' chunks (r'' 96..127 = padding)
#   S4  Y = Z Q2'         normal orientation, M = r'' (2 tiles of 64, rows 96..127 padding and discarded), N = c'' 128,
#                         K = c' 128: A = Z (SMEM, MN-major, transposed A), B = Q2'^T K-major (Q2' = Q2 with columns
#                         permuted so that each thread's accumulator columns are 8 consecutive output bytes)
#   out: one 1 x 128 group per row r'' of Y: thread amax over 32 values + quad shuffles, s = max(amax, 1e-10) / 448,
#        q = e4m3(y * 448 / max(amax, 1e-10)) (satfinite), 8-byte stores, scales hs[r'' * ld + t].
# Z lives in the token's X slot (X is dead once S1 of both halves and both tiles has completed).
# Modes (template SPLIT): split (decode): both warpgroups work on every token, warpgroup w = c' tile w (S1-S3) and r'' tile
# w (S4), named barriers of 256 threads; X slots double-buffered (token k + 1 prefetched). Ping-pong (prefill): warpgroup
# w owns the tokens k = w (mod 2) and does both tiles itself, with its own X slot, so one warpgroup's MMAs overlap the
# other's SiLU / conversions / quantisation; only warpgroup-local named barriers.
# Declared factorisation = the one applied: U = [P1 (96), Q1 (128)], V = [P2, Q2] as dense BF16 matmuls, FP32
# accumulation (c = 224); M padding only in S4 (128 rows for 96).
# Safety: shared-memory addresses are compile-time layouts inside SMEM_ALLOC; X and factors by TMA (hardware bounds);
# every global store predicated by host-passed bounds (h8: r'' < 96, t < M; hs: r'' < 96, idx < hs_ext); every
# mbarrier wait bounded (%globaltimer, 0.2 s) and sets the error word instead of trapping; no inter-CTA waits.
import os, torch
from torch.utils.cpp_extension import load_inline
from hidden_kernels import common as CM

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.join(HERE, "build", "bfp8_kronecker_a", "c9")
R, C = 96, 128


def _wg(n, rs, ta, tb, name):
    # wgmma m64nNk16 BF16 -> FP32 wrapper; rs: A from registers; ta / tb: A / B MN-major (transposed)
    na = n // 2
    regs = ", ".join(f"%{i}" for i in range(na))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(na))
    if rs:
        return f"""
__device__ __forceinline__ void {name}(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t db, int sc) {{
  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{na + 5}, 0;\\n"
    "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, {{%{na}, %{na + 1}, %{na + 2}, %{na + 3}}}, %{na + 4}, p, 1, 1, {tb};\\n}}\\n"
    : {outs} : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(db), "r"(sc));
}}"""
    return f"""
__device__ __forceinline__ void {name}(float* d, uint64_t da, uint64_t db, int sc) {{
  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{na + 2}, 0;\\n"
    "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{na}, %{na + 1}, p, 1, 1, {ta}, {tb};\\n}}\\n"
    : {outs} : "l"(da), "l"(db), "r"(sc));
}}"""


def out_perm():
    # logical accumulator column n = 8 j + 2 q + e, j = 4 J + m  ->  physical column 32 J + 8 q + 2 m + e (128 columns)
    p = torch.empty(C, dtype=torch.long)
    for J in range(4):
        for m in range(4):
            for q in range(4):
                for e in range(2):
                    p[8 * (4 * J + m) + 2 * q + e] = 32 * J + 8 * q + 2 * m + e
    return p


def _wg0(n, rs, ta, tb, name):
    # first wgmma of a batch (D = A B, scale-d false): output-only accumulator constraints ("=f"), so that every batch
    # defines fresh PTX registers. With "+f" on an undefined accumulator, NVPTX reused one register set for the gate
    # and the up S2 results, and ptxas then merged the two identical BF16 conversions of that register set (the up
    # conversion replaced the gate one, the gate GEMMs were removed as dead): H = silu(U) * U (c8 / c9 wrong results).
    na = n // 2
    regs = ", ".join(f"%{i}" for i in range(na))
    outs = ", ".join(f'"=f"(d[{i}])' for i in range(na))
    if rs:
        return f"""
__device__ __forceinline__ void {name}(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t db) {{
  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, 0, 0;\\n"
    "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, {{%{na}, %{na + 1}, %{na + 2}, %{na + 3}}}, %{na + 4}, p, 1, 1, {tb};\\n}}\\n"
    : {outs} : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(db));
}}"""
    return f"""
__device__ __forceinline__ void {name}(float* d, uint64_t da, uint64_t db) {{
  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, 0, 0;\\n"
    "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{na}, %{na + 1}, p, 1, 1, {ta}, {tb};\\n}}\\n"
    : {outs} : "l"(da), "l"(db));
}}"""


WRAPPERS = "\n".join([
    _wg(96, False, 0, 0, "mma_ss_n96"),        # S1: A = Q1^T K-major, B = X K-major
    _wg(96, True, 0, 0, "mma_rs_n96"),         # S2, S3: A registers, B = P^T K-major
    _wg(128, False, 1, 0, "mma_ss_n128_ta"),   # S4: A = Z MN-major, B = Q2'^T K-major
    _wg0(96, False, 0, 0, "mma_ss_n96_0"),
    _wg0(96, True, 0, 0, "mma_rs_n96_0"),
    _wg0(128, False, 1, 0, "mma_ss_n128_ta_0"),
])

SRC = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cudaTypedefs.h>
#include <torch/types.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <stdint.h>

namespace kc9 {
constexpr int R = 96, C = 128, NTOK = R * C, NGS = R;     // one 1 x 128 scale group per row of Y
constexpr int XB = R * 128;                       // one [96 r][64 c] BF16 block, 128B swizzle (12288 B)
constexpr int XSLOT = 4 * XB;                     // X slot: gate c 0:64 | gate c 64:128 | up c 0:64 | up c 64:128
constexpr int QCH = 128 * 128;                    // one [128 rows][64 k] K-major SW128 chunk (16384 B)
constexpr int PC0 = R * 128, PC1 = R * 64;        // P^T [96 r'][96 r]: k 0:64 SW128 (12288 B) | k 64:96 SW64 (6144 B)
constexpr int ZCH = 128 * 128;                    // Z chunk: [128 c'][64 r''] SW128 (16384 B); 2 chunks in the X slot
constexpr int OFF_Q1 = 0, OFF_Q2 = 2 * QCH;       // Q1^T [c'][c], Q2'^T [c''][c']: 2 chunks each
constexpr int OFF_P1 = 4 * QCH;                   // 65536
constexpr int OFF_P2 = OFF_P1 + PC0 + PC1;        // 83968
constexpr int OFF_X = OFF_P2 + PC0 + PC1;         // 102400: 2 slots
constexpr int OFF_ZP = OFF_X + 2 * XSLOT;         // 200704: ping-pong Z buffer (24576 B, shared by the warpgroups)
constexpr int OFF_BAR = OFF_ZP + 2 * XB;          // 225280: X half barriers [4] | factor barriers [4] | Z release
constexpr int SMEM_ALLOC = OFF_BAR + 128 + 1024;  // 226432 incl. the alignment slack of the dynamic SMEM base to 1024
constexpr unsigned long long TIMEOUT_NS = 200000000ull;   // 0.2 s per wait, then error flag
// layout checked by hand: 2 ZCH = 32768 <= XSLOT; OFF_P1, OFF_P1 + PC0, OFF_P2, OFF_P2 + PC0, OFF_X, XSLOT multiples of 1024
}  // namespace kc9
using namespace kc9;

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ bool mbar_try(uint32_t bar, uint32_t par) {
  uint32_t ok;
  asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(bar), "r"(par) : "memory");
  return ok != 0;
}
__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t;
}
// bounded wait: on timeout (or once any wait of any launch timed out: sticky error word) set the flag and continue
// (inline, no call: some waits happen while wgmmas are in flight)
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t par, int* err, int code) {
  if (mbar_try(bar, par)) return;
  const unsigned long long t0 = gtimer();
  while (!mbar_try(bar, par)) {
    if (*(volatile int*)err) return;
    if (gtimer() - t0 > TIMEOUT_NS) { atomicOr(err, code); return; }
  }
}
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void named_bar(int id, int count) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(count) : "memory"); }
__device__ __forceinline__ void tma_load_2d(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
               :: "r"(dst), "l"((uint64_t)tm), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
template <int N> __device__ __forceinline__ void fence_regs(float* d) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
}
// shared-memory matrix descriptor; swz: 1 = 128B, 2 = 64B
__device__ __forceinline__ uint64_t mdesc(uint32_t saddr, uint32_t lbo, uint32_t sbo, uint32_t swz) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16) |
         ((uint64_t)((sbo >> 4) & 0x3FFF) << 32) | ((uint64_t)swz << 62);
}
__device__ __forceinline__ uint32_t swz128(uint32_t o) { return o ^ (((o >> 7) & 7) << 4); }
__device__ __forceinline__ uint32_t swz64(uint32_t o) { return o ^ (((o >> 7) & 3) << 4); }
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
  uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ uint32_t pack_e4m3x4(float a, float b, float c, float d) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(b), "f"(a));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(d), "f"(c));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ float ex2_approx(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float rcp_approx(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
// silu(g) = g / (1 + exp(-g)) in FP32 as in baseline v2: g * rcp.approx(1 + ex2.approx(-g log2 e))
// 1 / d for d >= 1, FP32-accurate (more accurate than rcp.approx): bit-trick seed (rel. error < 13 %), three Newton steps
// on the FMA pipe, so the SFU only does ex2 (as k8b); the exponent is clamped at 126 so that 1 + e stays finite
__device__ __forceinline__ float rcp_nr(float d) {
  float x = __int_as_float(0x7EF311C7 - __float_as_int(d));
  x = x * (2.f - d * x);
  x = x * (2.f - d * x);
  x = x * (2.f - d * x);
  return x;
}
// silu(g) = g / (1 + exp(-g)) in FP32: NEWTON: reciprocal by rcp_nr; else baseline v2's g * rcp.approx(1 + ex2.approx(..))
template <bool NEWTON> __device__ __forceinline__ float silu_f(float g) {
  if constexpr (NEWTON) return g * rcp_nr(1.f + ex2_approx(fminf(g * -1.4426950408889634f, 126.f)));
  else return g * rcp_approx(1.f + ex2_approx(g * -1.4426950408889634f));
}
// silu(g) * u on a bf16x2 pair each, FP32 arithmetic, product rounded to BF16
template <bool NEWTON> __device__ __forceinline__ uint32_t silu_mul2(uint32_t g2, uint32_t u2) {
  const float g0 = __uint_as_float(g2 << 16), g1 = __uint_as_float(g2 & 0xFFFF0000u);
  const float u0 = __uint_as_float(u2 << 16), u1 = __uint_as_float(u2 & 0xFFFF0000u);
  return pack_bf16(silu_f<NEWTON>(g0) * u0, silu_f<NEWTON>(g1) * u1);
}

__WRAPPERS__

// K-major [rows][128 k] as two [rows][64 k] SW128 chunks of `chunk` bytes: k-step kk
__device__ __forceinline__ uint64_t km_desc(uint32_t base, uint32_t chunk, int kk) {
  return mdesc(base + (kk >> 2) * chunk + (kk & 3) * 32, 16, 1024, 1);
}
// P^T [96 r'][96 r] K-major: k 0:64 SW128 chunk, k 64:96 SW64 chunk
__device__ __forceinline__ uint64_t p_desc(uint32_t base, int kk) {
  return kk < 4 ? mdesc(base + kk * 32, 16, 1024, 1) : mdesc(base + PC0 + (kk - 4) * 32, 16, 512, 2);
}
// Z = (Z^T)^T as S4's MN-major A operand, compact, in the up half of the token's X slot (dead after S1 up):
//   zc1 = [128 c'][32 r'' 64..95] SW64 (8192 B), then zc0 = zc1 + 8192 = [128 c'][64 r'' 0..63] SW128 (16384 B).
// zr[i] = rows (c' slab0 + rr + 8 (i & 1)), columns r'' = 8 (i >> 1) + 2 q + {0, 1}; stmatrix x4 = (rows 0-7 | 8-15) x
// (columns 16 jp | 16 jp + 8); lane L gives the address of row L % 8 of block L / 8. c' < 128, r'' < 96: every address
// inside [zc1, zc1 + 24576).
__device__ __forceinline__ void store_z(uint32_t zc1, const uint32_t* zr, int slab0, int l) {
  const int mb = l >> 3, cp = slab0 + 8 * (mb & 1) + (l & 7);
#pragma unroll
  for (int jp = 0; jp < 6; ++jp) {
    const int r2 = 16 * jp + 8 * (mb >> 1);        // < 96; < 64 exactly when jp < 4
    const uint32_t a = jp < 4 ? zc1 + 8192 + swz128((uint32_t)(cp * 128 + r2 * 2))
                              : zc1 + swz64((uint32_t)(cp * 64 + (r2 - 64) * 2));
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};"
                 :: "r"(a), "r"(zr[4 * jp]), "r"(zr[4 * jp + 1]), "r"(zr[4 * jp + 2]), "r"(zr[4 * jp + 3]) : "memory");
  }
}
__device__ __forceinline__ void st_v2(uint8_t* p, uint32_t a, uint32_t b) {
  asm volatile("st.global.v2.b32 [%0], {%1, %2};" :: "l"(p), "r"(a), "r"(b) : "memory");
}
__device__ __forceinline__ float amax8(const float* a, int h) {
  return fmaxf(fmaxf(fmaxf(fabsf(a[2 * h]), fabsf(a[2 * h + 1])), fmaxf(fabsf(a[4 + 2 * h]), fabsf(a[5 + 2 * h]))),
               fmaxf(fmaxf(fabsf(a[8 + 2 * h]), fabsf(a[9 + 2 * h])), fmaxf(fabsf(a[12 + 2 * h]), fabsf(a[13 + 2 * h]))));
}
// 8 output bytes (columns 32 J + 8 q + 0..7 of row h) from FP32 accumulators a = acc + 16 J
__device__ __forceinline__ void st_q8(uint8_t* dst, const float* a, int h, float inv) {
  st_v2(dst, pack_e4m3x4(a[2 * h] * inv, a[2 * h + 1] * inv, a[4 + 2 * h] * inv, a[5 + 2 * h] * inv),
             pack_e4m3x4(a[8 + 2 * h] * inv, a[9 + 2 * h] * inv, a[12 + 2 * h] * inv, a[13 + 2 * h] * inv));
}

template <bool SPLIT, bool NEWTON, bool PIPE>
__global__ void __launch_bounds__(256, 1)
c9k(const __grid_constant__ CUtensorMap tmX, const __grid_constant__ CUtensorMap tmQ1, const __grid_constant__ CUtensorMap tmQ2,
    const __grid_constant__ CUtensorMap tmP1a, const __grid_constant__ CUtensorMap tmP1b,
    const __grid_constant__ CUtensorMap tmP2a, const __grid_constant__ CUtensorMap tmP2b,
    int* err, uint8_t* __restrict__ h8, float* __restrict__ hs, int ld, long long hs_ext, int M) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t sb = (smem_u32(smem_raw) + 1023) & ~1023u;
  const int G = gridDim.x;
  const int n_my = (int)blockIdx.x < M ? (M - (int)blockIdx.x + G - 1) / G : 0;
  if (n_my == 0) return;                           // CTA-uniform
  const int tid = threadIdx.x, wg = tid >> 7, wt = tid & 127, w = wt >> 5, l = wt & 31, q = l & 3, rr = l >> 2;
  // barriers: gate half of slot s (bar_a + 8 s), up half (bar_b + 8 s), factors
  const uint32_t bar_a = sb + OFF_BAR, bar_b = bar_a + 16, bq1 = bar_a + 32, bp1 = bar_a + 40, bp2 = bar_a + 48, bq2 = bar_a + 56, bzr = bar_a + 64,
                 bar_a1 = bar_a + 72, bq1b = bar_a + 88;   // gate half: chunk 0 at bar_a, chunk 1 at bar_a1; Q1^T: bq1 / bq1b
  auto issue_chunk = [&](int kq, int hf, int c) {  // 64-column chunk c of the gate (hf 0) / up (hf 1) half of token kq
    const int t = (int)blockIdx.x + kq * G, row = t * 2 * R + hf * R;
    const uint32_t dst = sb + OFF_X + (kq & 1) * XSLOT + (2 * hf + c) * XB;
    // split: gate chunks on bar_a / bar_a1 (XB each); ping-pong: whole gate half on bar_a (2 XB, as v6); up on bar_b
    const bool chunked = SPLIT && hf == 0;
    const uint32_t fb = (hf ? bar_b : ((chunked && c) ? bar_a1 : bar_a)) + 8 * (kq & 1);
    if (c == 0 || chunked) mbar_expect_tx(fb, chunked ? XB : 2 * XB);
    tma_load_2d(dst, &tmX, fb, 64 * c, row);
  };
  auto issue_half = [&](int kq, int hf) { issue_chunk(kq, hf, 0); issue_chunk(kq, hf, 1); };
  if (tid == 0) {
    mbar_init(bar_a, 1); mbar_init(bar_a + 8, 1); mbar_init(bar_b, 1); mbar_init(bar_b + 8, 1);
    mbar_init(bar_a1, 1); mbar_init(bar_a1 + 8, 1); mbar_init(bq1b, 1);
    mbar_init(bq1, 1); mbar_init(bp1, 1); mbar_init(bp2, 1); mbar_init(bq2, 1); mbar_init(bzr, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (tid == 0) {
    // in the order of first use: S1 needs Q1^T and X, S2 P1^T, S3 P2^T, S4 Q2'^T
    // (S1 gate's first four k-steps need only Q1^T chunk 0 and X gate chunk 0)
    mbar_expect_tx(bq1, QCH);
    tma_load_2d(sb + OFF_Q1, &tmQ1, bq1, 0, 0);
    issue_chunk(0, 0, 0);
    mbar_expect_tx(bq1b, QCH);
    tma_load_2d(sb + OFF_Q1 + QCH, &tmQ1, bq1b, 64, 0);
    issue_chunk(0, 0, 1);
    issue_half(0, 1);
    mbar_expect_tx(bp1, PC0 + PC1);
    tma_load_2d(sb + OFF_P1, &tmP1a, bp1, 0, 0);
    tma_load_2d(sb + OFF_P1 + PC0, &tmP1b, bp1, 64, 0);
    mbar_expect_tx(bp2, PC0 + PC1);
    tma_load_2d(sb + OFF_P2, &tmP2a, bp2, 0, 0);
    tma_load_2d(sb + OFF_P2 + PC0, &tmP2b, bp2, 64, 0);
    mbar_expect_tx(bq2, 2 * QCH);
    tma_load_2d(sb + OFF_Q2, &tmQ2, bq2, 0, 0);
    tma_load_2d(sb + OFF_Q2 + QCH, &tmQ2, bq2, 64, 0);
    if (n_my > 1) { issue_half(1, 0); issue_half(1, 1); }
  }
  __syncwarp();          // TMA issued by one lane while its warp-mates would spin in a wait (r5 lesson)
  constexpr int NT = SPLIT ? 1 : 2;                // tiles per warpgroup
  const int k0 = SPLIT ? 0 : wg, kstep = SPLIT ? 1 : 2;
  for (int k = k0; k < n_my; k += kstep) {
    const int t = (int)blockIdx.x + k * G, s = k & 1;
    const uint32_t xs = sb + OFF_X + s * XSLOT;    // X of token k, then its Z
    mbar_wait(bar_a + 8 * s, (k >> 1) & 1, err, 2);
    mbar_wait(bq1, 0, err, 1);                     // (a completed phase: returns at once after the first token)
    if (!SPLIT) mbar_wait(bq1b, 0, err, 1);         // ping-pong: all of Q1^T before S1 (the gate half is one barrier)
    uint32_t zr[NT][24];                           // Z^T tiles (BF16 pairs), stored once X is dead
#pragma unroll
    for (int ti = 0; ti < NT; ++ti) {
      const int T = SPLIT ? wg : ti;               // c' tile
      const uint32_t qa = sb + OFF_Q1 + T * 64 * 128;
      uint32_t ha[6][4];
      uint32_t gb[6][4];
#pragma unroll
      for (int half = 0; half < 2; ++half) {       // 0: gate -> G^T; 1: up -> U^T, H^T
        uint32_t ea[6][4];
        if (half == 1) mbar_wait(bar_b + 8 * s, (k >> 1) & 1, err, 2);
        {
          float e[48];
          wgmma_fence();
          mma_ss_n96_0(e, km_desc(qa, QCH, 0), km_desc(xs + 2 * half * XB, XB, 0));
#pragma unroll
          for (int kk = 1; kk < 8; ++kk) {
            if (SPLIT && kk == 4 && half == 0) {   // split: second chunks of Q1^T and X gate (inline waits, no call)
              mbar_wait(bar_a1 + 8 * s, (k >> 1) & 1, err, 2);
              mbar_wait(bq1b, 0, err, 1);
            }
            mma_ss_n96(e, km_desc(qa, QCH, kk), km_desc(xs + 2 * half * XB, XB, kk), 1);
          }
          wgmma_commit();
          wgmma_wait<0>();
          fence_regs<48>(e);
          if (!SPLIT && ti == NT - 1) {            // ping-pong: this X half is dead -> prefetch token k + 2's
            named_bar(2 + wg, 128);
            if (wt == 0 && k + 2 < n_my) issue_half(k + 2, half);
            __syncwarp();
          }
#pragma unroll
          for (int i = 0; i < 6; ++i) {
            ea[i][0] = pack_bf16(e[8 * i], e[8 * i + 1]); ea[i][1] = pack_bf16(e[8 * i + 2], e[8 * i + 3]);
            ea[i][2] = pack_bf16(e[8 * i + 4], e[8 * i + 5]); ea[i][3] = pack_bf16(e[8 * i + 6], e[8 * i + 7]);
          }
        }
        mbar_wait(bp1, 0, err, 3);
        float o[48];
        wgmma_fence();
        mma_rs_n96_0(o, ea[0][0], ea[0][1], ea[0][2], ea[0][3], p_desc(sb + OFF_P1, 0));
#pragma unroll
        for (int kk = 1; kk < 6; ++kk) mma_rs_n96(o, ea[kk][0], ea[kk][1], ea[kk][2], ea[kk][3], p_desc(sb + OFF_P1, kk), 1);
        wgmma_commit();
        wgmma_wait<0>();
        fence_regs<48>(o);
        if (half == 0) {
#pragma unroll
          for (int i = 0; i < 6; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) gb[i][j] = pack_bf16(o[8 * i + 2 * j], o[8 * i + 2 * j + 1]);
        } else {
#pragma unroll
          for (int i = 0; i < 6; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) ha[i][j] = silu_mul2<NEWTON>(gb[i][j], pack_bf16(o[8 * i + 2 * j], o[8 * i + 2 * j + 1]));
        }
      }
      mbar_wait(bp2, 0, err, 4);
      float z[48];
      wgmma_fence();
#pragma unroll
      mma_rs_n96_0(z, ha[0][0], ha[0][1], ha[0][2], ha[0][3], p_desc(sb + OFF_P2, 0));
#pragma unroll
      for (int kk = 1; kk < 6; ++kk) mma_rs_n96(z, ha[kk][0], ha[kk][1], ha[kk][2], ha[kk][3], p_desc(sb + OFF_P2, kk), 1);
      wgmma_commit();
      wgmma_wait<0>();
      fence_regs<48>(z);
#pragma unroll
      for (int i = 0; i < 24; ++i) zr[ti][i] = pack_bf16(z[2 * i], z[2 * i + 1]);
    }
    // every S1 that reads this X slot has completed (split: both warpgroups) -> Z may overwrite it
    // split: Z in the up half of the slot (both warpgroups' S1 up done); ping-pong: the shared Z buffer, once the
    // previous token (the other warpgroup) has released it at the end of its S4
    const uint32_t zc1 = SPLIT ? xs + 2 * XB : sb + OFF_ZP;
    if (SPLIT) named_bar(1, 256);
    else if (k > 0) mbar_wait(bzr, (k - 1) & 1, err, 6);
#pragma unroll
    for (int ti = 0; ti < NT; ++ti) store_z(zc1, zr[ti], 64 * (SPLIT ? wg : ti) + 16 * w, l);
    fence_proxy_async();                           // Z (generic-proxy stores) -> S4's wgmma and the next TMA (async proxy)
    if (SPLIT) named_bar(1, 256); else named_bar(2 + wg, 128);
    mbar_wait(bq2, 0, err, 5);
    // S4 (A = Z rows r'' of tile m: m 0: zc0 (SW128, K step 2048 B); m 1: zc1 (SW64, 32-wide atoms, K step 1024 B; the
    // second atom (r'' 96..127, discarded rows) reads zc0's first 8 KB)); ping-pong: both tiles issued back to back, the
    // quantisation of tile 0 runs while S4 of tile 1 is in flight
    auto zdesc = [&](int m, int kk) { return m == 0 ? mdesc(zc1 + 8192 + kk * 2048, 16384, 1024, 1) : mdesc(zc1 + kk * 1024, 8192, 512, 2); };
    // 1 x 128 block quantisation of S4 tile m: one group per row r''; thread holds columns 32 J + 8 q + 0..7 of rows h
    auto quant = [&](const float* y, int m) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        float mx = fmaxf(fmaxf(amax8(y, h), amax8(y + 16, h)), fmaxf(amax8(y + 32, h), amax8(y + 48, h)));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        mx = fmaxf(mx, 1e-10f);
        const float inv = 448.f * rcp_approx(mx);   // reciprocal multiply (no IEEE-division slow-path call while
                                                    // a wgmma is in flight); mx >= 1e-10
        const int r = 64 * m + 16 * w + rr + 8 * h;
        if (r < R && t < M) {
          uint8_t* dst = h8 + (size_t)t * NTOK + r * C + 8 * q;
#pragma unroll
          for (int J = 0; J < 4; ++J) st_q8(dst + 32 * J, y + 16 * J, h, inv);
          const long long idx = (long long)r * ld + t;
          if (q == 0 && idx < hs_ext) hs[idx] = mx * (1.f / 448.f);
        }
      }
    };
    if constexpr (SPLIT) {
      float y[64];
      wgmma_fence();
      mma_ss_n128_ta_0(y, zdesc(wg, 0), km_desc(sb + OFF_Q2, QCH, 0));
#pragma unroll
      for (int kk = 1; kk < 8; ++kk) mma_ss_n128_ta(y, zdesc(wg, kk), km_desc(sb + OFF_Q2, QCH, kk), 1);
      wgmma_commit();
      wgmma_wait<0>();
      fence_regs<64>(y);
      quant(y, wg);
    } else {
      float y0[64], y1[64];
      wgmma_fence();
      mma_ss_n128_ta_0(y0, zdesc(0, 0), km_desc(sb + OFF_Q2, QCH, 0));
#pragma unroll
      for (int kk = 1; kk < 8; ++kk) mma_ss_n128_ta(y0, zdesc(0, kk), km_desc(sb + OFF_Q2, QCH, kk), 1);
      wgmma_commit();
      mma_ss_n128_ta_0(y1, zdesc(1, 0), km_desc(sb + OFF_Q2, QCH, 0));
#pragma unroll
      for (int kk = 1; kk < 8; ++kk) mma_ss_n128_ta(y1, zdesc(1, kk), km_desc(sb + OFF_Q2, QCH, kk), 1);
      wgmma_commit();
      wgmma_wait<1>();
      fence_regs<64>(y0);
      quant(y0, 0);
      wgmma_wait<0>();
      fence_regs<64>(y1);
      quant(y1, 1);
    }
    // every S4 read of Z (this slot) has completed -> refill the slot with token k + 2
    if (SPLIT) named_bar(1, 256); else named_bar(2 + wg, 128);
    if (SPLIT) { if (tid == 0 && k + 2 < n_my) { issue_half(k + 2, 0); issue_half(k + 2, 1); } }
    else if (wt == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bzr) : "memory");   // Z released
    __syncwarp();
  }
}

// ------------------------------------------------------------------ host
static PFN_cuTensorMapEncodeTiled_v12000 g_encode = nullptr;
static CUtensorMap make_map(const void* ptr, uint64_t rows, uint64_t cols, uint64_t row_bytes, uint32_t box_c, uint32_t box_r,
                            CUtensorMapSwizzle sw) {
  if (!g_encode) {
    cudaDriverEntryPointQueryResult qr; void* fn = nullptr;
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &qr);
    TORCH_CHECK(fn != nullptr && qr == cudaDriverEntryPointSuccess, "cuTensorMapEncodeTiled not available");
    g_encode = (PFN_cuTensorMapEncodeTiled_v12000)fn;
  }
  CUtensorMap m;
  cuuint64_t dims[2] = {cols, rows}, strides[1] = {row_bytes};
  cuuint32_t box[2] = {box_c, box_r}, es[2] = {1, 1};
  CUresult r = g_encode(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, es,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, sw, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
  return m;
}

void c9_run(torch::Tensor gu, torch::Tensor h8, torch::Tensor hs, int64_t hs_ext, torch::Tensor q1t, torch::Tensor q2pt,
            torch::Tensor p1t, torch::Tensor p2t, torch::Tensor err, int64_t nprog, int64_t split, int64_t flags) {
  const at::cuda::CUDAGuard guard(gu.device());
  const int64_t M = h8.size(0);
  TORCH_CHECK(gu.is_cuda() && gu.scalar_type() == at::kBFloat16 && gu.is_contiguous() && gu.dim() == 2 &&
              gu.size(0) == M && gu.size(1) == 2 * NTOK, "gu");
  TORCH_CHECK(h8.is_cuda() && h8.is_contiguous() && h8.dim() == 2 && h8.size(1) == NTOK && h8.element_size() == 1, "h8");
  TORCH_CHECK(M >= 1 && M * 2 * R < (1ll << 31), "M out of range");
  TORCH_CHECK(((uintptr_t)gu.data_ptr() % 16) == 0 && ((uintptr_t)h8.data_ptr() % 16) == 0, "alignment");
  TORCH_CHECK(hs.is_cuda() && hs.scalar_type() == at::kFloat && hs.dim() == 2 && hs.size(0) == M && hs.size(1) == NGS &&
              hs.stride(0) == 1 && hs.stride(1) >= M && hs.stride(1) < (1ll << 31) && ((uintptr_t)hs.data_ptr() % 4) == 0, "hs");
  const int64_t ld = hs.stride(1);
  TORCH_CHECK(hs_ext == (int64_t)(NGS - 1) * ld + M, "hs_ext");
  TORCH_CHECK((int64_t)(hs.storage().nbytes() / 4) - hs.storage_offset() >= hs_ext, "hs storage too small");
  for (auto* tp : {&q1t, &q2pt, &p1t, &p2t, &err})
    TORCH_CHECK(tp->is_cuda() && tp->is_contiguous() && ((uintptr_t)tp->data_ptr() % 16) == 0, "aux tensor");
  TORCH_CHECK(q1t.numel() == C * C && q2pt.numel() == C * C && q1t.element_size() == 2 && q2pt.element_size() == 2 &&
              p1t.numel() == R * R && p2t.numel() == R * R && p1t.element_size() == 2 && p2t.element_size() == 2 &&
              err.numel() >= 1 && err.element_size() == 4, "factor sizes");
  TORCH_CHECK(nprog >= 1 && nprog <= 1024, "nprog");
  const int G = (int)std::min<int64_t>(nprog, M);
  CUtensorMap tmX = make_map(gu.data_ptr(), (uint64_t)M * 2 * R, C, C * 2, 64, R, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tmQ1 = make_map(q1t.data_ptr(), C, C, C * 2, 64, C, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tmQ2 = make_map(q2pt.data_ptr(), C, C, C * 2, 64, C, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tmP1a = make_map(p1t.data_ptr(), R, R, R * 2, 64, R, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tmP1b = make_map(p1t.data_ptr(), R, R, R * 2, 32, R, CU_TENSOR_MAP_SWIZZLE_64B);
  CUtensorMap tmP2a = make_map(p2t.data_ptr(), R, R, R * 2, 64, R, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tmP2b = make_map(p2t.data_ptr(), R, R, R * 2, 32, R, CU_TENSOR_MAP_SWIZZLE_64B);
#define C9_LAUNCH(S_, N_, P_) do { static bool attr = false; \
    if (!attr) { TORCH_CHECK(cudaFuncSetAttribute(c9k<S_, N_, P_>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_ALLOC) == cudaSuccess, "smem attr"); attr = true; } \
    c9k<S_, N_, P_><<<G, 256, SMEM_ALLOC, at::cuda::getCurrentCUDAStream()>>>(tmX, tmQ1, tmQ2, tmP1a, tmP1b, tmP2a, tmP2b, \
        (int*)err.data_ptr(), (uint8_t*)h8.data_ptr(), (float*)hs.data_ptr(), (int)ld, (long long)hs_ext, (int)M); } while (0)
  // flags: bit 0 NEWTON, bit 1 PIPE
  if (split && flags == 0) C9_LAUNCH(true, false, false);
  else if (!split && flags == 0) C9_LAUNCH(false, false, false);
  else TORCH_CHECK(false, "c9: unsupported mode / flags");
  cudaError_t e = cudaGetLastError();
  TORCH_CHECK(e == cudaSuccess, "c9 launch failed: ", cudaGetErrorString(e));
}
"""

CPP = ("void c9_run(torch::Tensor gu, torch::Tensor h8, torch::Tensor hs, int64_t hs_ext, torch::Tensor q1t, "
       "torch::Tensor q2pt, torch::Tensor p1t, torch::Tensor p2t, torch::Tensor err, int64_t nprog, int64_t split, int64_t flags);")

_ext = {}
CFLAGS = ["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20", "-lineinfo", "-Xptxas=-v"]


def cuda_source():
    return SRC.replace("__WRAPPERS__", WRAPPERS)


def ext():
    if "c9" not in _ext:
        os.makedirs(BUILD, exist_ok=True)
        _ext["c9"] = load_inline(name="bfp8_ka_c9", cpp_sources=[CPP], cuda_sources=[cuda_source()], functions=["c9_run"],
                                 build_directory=BUILD, verbose=False, extra_cuda_cflags=CFLAGS)
    return _ext["c9"]


# mode per M: "split" (both warpgroups on every token) up to SPLIT_MAX tokens, ping-pong above
SPLIT_MAX = {"c9s": 1 << 40, "c9p": 0, "c9": 1 << 40, "c9x": 1 << 40}
# flags per variant: bit 0 Newton reciprocal in SiLU, bit 1 S1 gate / up pipelined (split mode; ping-pong always 3)
FLAGS = {}
# "c9" (the dispatch's kernel): split mode for decode (M <= 132: at most one token per SM), ping-pong above (job bka_b27)
PINGPONG_M = {"c9": (133, 1 << 40)}


def setup(key, variant):
    if key != "8B":
        raise ValueError("bfp8_kronecker_a_c9 is the 8B (96 x 128) kernel")
    if variant not in SPLIT_MAX:
        raise ValueError(f"bfp8_kronecker_a_c9: unknown variant {variant}")
    P1, Q1 = CM.haar(R, 1), CM.haar(C, 2)
    P2, Q2 = CM.haar(R, 3), CM.haar(C, 4)
    bf, dev = torch.bfloat16, CM.DEV
    st = dict(U=("kron", [P1, Q1]), V=("kron", [P2, Q2]), per_token=True, key=key)
    st["p1t"] = P1.T.contiguous().to(bf)                                # S2 B (K-major): P1^T [r'][r]
    st["p2t"] = P2.T.contiguous().to(bf)                                # S3 B: P2^T [r''][r']
    st["q1t"] = Q1.T.contiguous().to(bf)                                # S1 A (K-major): Q1^T [c'][c]
    st["q2pt"] = Q2[:, out_perm().to(dev)].T.contiguous().to(bf)       # S4 B: Q2'^T [c''][c'] (output columns permuted)
    st["err"] = torch.zeros(1, device=dev, dtype=torch.int32)
    st["nprog"] = CM.NUM_SMS
    st["split_max"] = SPLIT_MAX[variant]
    st["debug"] = variant == "c9x"
    st["flags"] = FLAGS.get(variant, 3)
    st["pp"] = PINGPONG_M.get(variant, (1, 0))
    return st


def run(st, gu, h8, hs, hs_ext):
    # gu, h8, hs checked by the caller (bfp8_kronecker_a._check) and again by c9_run on the host before launching
    if st.get("debug"):
        return debug_run(st, gu, h8, hs, hs_ext)
    M = gu.shape[0]
    split = 1 if M <= st["split_max"] and not (st["pp"][0] <= M <= st["pp"][1]) else 0
    ext().c9_run(gu, h8, hs, hs_ext, st["q1t"], st["q2pt"], st["p1t"], st["p2t"], st["err"], st["nprog"], split,
                 0)


# ---- development only (variant c9x; never timed): diagnose wrong results in bring-up by comparing the dequantised
# output of both modes against hypotheses (factor transposes, gate / up swap) and printing per-block errors.
def _hyp(gu, st, tp1, tq1, tp2, tq2, swap):
    P1, Q1 = st["U"][1]; P2, Q2 = st["V"][1]
    P1 = P1.T if tp1 else P1; Q1 = Q1.T if tq1 else Q1; P2 = P2.T if tp2 else P2; Q2 = Q2.T if tq2 else Q2
    x = gu.double()
    M = x.shape[0]
    g, u = x[:, :R * C].reshape(M, R, C), x[:, R * C:].reshape(M, R, C)
    if swap:
        g, u = u, g
    G = P1.T @ g @ Q1
    U = P1.T @ u @ Q1
    H = torch.nn.functional.silu(G) * U
    return (P2.T @ H @ Q2).reshape(M, R * C)


def debug_run(st, gu, h8, hs, hs_ext):
    # linear probes: (A) gate chosen so that G = 16 everywhere (silu(G) ~ G) and up = a unit X entry -> Y is linear in
    # the up input; (B) up chosen so that U = 1 and gate = 0.05 x unit (silu(G) ~ G / 2). X_eff = P1 P2 Y Q2^T Q1^T / k
    # must be the unit matrix E_rc if the kernel is right.
    P1, Q1 = st["U"][1]; P2, Q2 = st["V"][1]
    dev = gu.device
    pos = [(0, 0), (0, 1), (0, 8), (1, 0), (8, 0), (5, 77), (70, 3), (95, 127), (64, 64)]
    Gc = P1 @ torch.full((R, C), 16.0, dtype=torch.float64, device=dev) @ Q1.T
    Uc = P1 @ torch.ones((R, C), dtype=torch.float64, device=dev) @ Q1.T
    rows = []
    for (r, c) in pos:
        E = torch.zeros(R, C, dtype=torch.float64, device=dev); E[r, c] = 1.0
        rows.append(torch.cat([Gc.reshape(-1), E.reshape(-1)]))
    for (r, c) in pos:
        E = torch.zeros(R, C, dtype=torch.float64, device=dev); E[r, c] = 0.05
        rows.append(torch.cat([E.reshape(-1), Uc.reshape(-1)]))
    g2 = torch.stack(rows).to(torch.bfloat16).contiguous()
    M2 = g2.shape[0]
    h82 = torch.zeros(M2, R * C, dtype=torch.float8_e4m3fn, device=dev)
    ld2 = (M2 + 3) // 4 * 4
    hs2 = torch.zeros(R * ld2, dtype=torch.float32, device=dev).as_strided((M2, R), (1, ld2))
    ext2 = (R - 1) * ld2 + M2
    for split in (1, 0):
        h82.zero_(); hs2.zero_()
        ext().c9_run(g2, h82, hs2, ext2, st["q1t"], st["q2pt"], st["p1t"], st["p2t"], st["err"], st["nprog"], split, 0)
        torch.cuda.synchronize()
        y = (h82.float().reshape(M2, R, C) * hs2.float()[:, :, None]).double()
        out = []
        for i in range(M2):
            k = 16.0 if i < len(pos) else 0.025
            Xe = P1 @ P2 @ y[i] @ Q2.T @ Q1.T / k
            j = int(Xe.abs().argmax()); rr_, cc_ = divmod(j, C)
            exp = pos[i % len(pos)]
            E = torch.zeros(R, C, dtype=torch.float64, device=dev); E[exp] = 1.0 if i < len(pos) else 0.05 / 0.05
            res = (Xe - E).norm().item()
            out.append(f"{'A' if i < len(pos) else 'B'}{exp}->({rr_},{cc_}) v={Xe[rr_, cc_].item():.3f} res={res:.3f} |Xe|={Xe.norm().item():.3f}")
        print(f"   C9X split={split} flag={int(st['err'].item())}:", flush=True)
        for o in out:
            print("      " + o, flush=True)
    ext().c9_run(gu, h8, hs, hs_ext, st["q1t"], st["q2pt"], st["p1t"], st["p2t"], st["err"], st["nprog"], 1, 0)

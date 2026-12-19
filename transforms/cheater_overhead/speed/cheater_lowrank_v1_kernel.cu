// cheater_lowrank_v1 (private name ri_lowrank; arm A of the inference red team, see README.md): the compact rows of every
// layer (rows [0, RC), RC = f * 4096) are rebuilt every step from the folded rank-8 factors, down'_l = L_l R_l:
//   x = (L_l[row, :] / ws) . R_l[:, col]  on TF32 tensor cores (mma m16n8k8: K = 8 = rank), FP32 accumulate,
//   code = E4M3(x) (cvt.rn.satfinite), then the correction stream turns it into the declared code bit for bit:
//   - 4-bit corrections in thread order (two's complement d in [-8, 7]) added in "u-space" (sign-magnitude codes mapped
//     to a monotone int8: u = c for c < 0x80, u = int8(c ^ 0x7F) otherwise; -0 -> -1, +0 -> 0), 4 codes per SIMD word;
//   - exceptions (|d| > 7 or -8 > d): the declared code itself, per chunk in a list of 32-bit entries (thread, slot,
//     code), scattered through shared-memory mailboxes and patched in registers by the owning thread.
// The corrected codes stay in registers and are the register-A operand of wgmma m64nNk32 E4M3 (QGMMA) against the
// activations in shared memory (cp.async ring, natural column order), exactly as the honest gemmS path consumes them.
// CTA = 2 warpgroups = 128 compact rows (one scale row tile), lockstep over 128-column chunks; ranges balanced over CTAs
// to one chunk; tiles cut by a range boundary finished by the second arriver (as ri_honest). Modes: 0 GEMV, 1 emit
// the uncorrected codes (to build the correction stream), 2 emit the corrected codes (emit_codes; the GEMV's codes).
// Every wgmma group is fenced, issued, committed and waited inside one asm block. No traps or asserts: impossible
// states set err and return.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cstdint>

typedef unsigned int u32;
typedef unsigned long long u64;

struct GC {
  const float* Lc;       // [L, RC, 8] left factors of the compact rows (row-major)
  const float* Rf;       // [L, CPT, 16 nt, 32 lanes, 2]: lane (g, tig) of n-tile nt: R[tig][col], R[tig + 4][col],
                         //   col = 16 (nt >> 1) + 4 (g >> 1) + 2 (nt & 1) + (g & 1) inside the chunk
  const float* WS;       // [L, RC / 128, CPT] weight scales of the compact rows
  const uint8_t* corr;   // [L, RC / 128, CPT, 256 threads, 32 B] corrections (see thread order below)
  const u32* exc;        // exception entries; each chunk's list starts 16-B aligned, padded with 0xFFFFFFFF
  const u32* excoff;     // [L * RC / 128 * CPT + 1] start of each chunk's list, in 16-B pieces (4 entries)
  const uint8_t* A8; const float* AS;   // activations [L, M, K] E4M3, scales [L, M, CPT]
  float* out; float* part; u32* cnt; u32* err;
  uint8_t* emit;         // modes 1 / 2: [L, RC, K] codes
  int L, RC, K, M, G, ostride, maxr; long long total;   // total = L * (RC / 128) * CPT CTA chunks
};
struct Cur { int kc, r16, l; };
__device__ __forceinline__ void adv(Cur& c, int CPT, int TPL) {
  if (++c.kc == CPT) { c.kc = 0; if (++c.r16 == TPL) { c.r16 = 0; ++c.l; } }
}
// stage layout (bytes): R fragments 4096 | exceptions CAPE x 4 | B N x 128 (core matrix (n8, kb) at
// (8 n8 + kb) 128) | activation scales N x 4 | weight scale 4 | pad to 128
template <int N> struct CL {
  static constexpr int RF = 0, EXC = 4096, CAPE = 512, B = EXC + CAPE * 4, AS = B + N * 128, WS = AS + N * 4,
                       BYTES = ((WS + 16 + 127) / 128) * 128;
};
constexpr int MB_MASK = 0, MB_PATCH = 2048, MB_BYTES = 2048 + 256 * 64;   // mailboxes: 256 x u64 masks, 256 x 64 B

__device__ __forceinline__ void cpa16(u32 dst, const void* src, u32 n) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(n) : "memory");
}
__device__ __forceinline__ void cpa4(u32 dst, const void* src, u32 n) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" :: "r"(dst), "l"(src), "r"(n) : "memory");
}
__device__ __forceinline__ uint4 ldc(const void* p) {     // corrections: streamed once
  uint4 r;
  asm("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
template <int MODE>
__device__ __forceinline__ void loadcorr(uint4 (&c)[2], const GC& p, const Cur& cu, int tid, int CPT, int TPL) {
  if (MODE == 1 || cu.l >= p.L) { c[0] = make_uint4(0, 0, 0, 0); c[1] = c[0]; return; }
  const uint8_t* cs = p.corr + (((size_t)cu.l * TPL + cu.r16) * CPT + cu.kc) * 8192 + tid * 32;
  c[0] = ldc(cs); c[1] = ldc(cs + 16);
}
__device__ __forceinline__ void cpa_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int P> __device__ __forceinline__ void cpa_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(P) : "memory"); }

template <int N, int MODE>
__device__ __forceinline__ void issueC(const GC& p, const Cur& c, u32 sb, int tid, int CPT, int TPL, int pieces, u32 pc0) {
  if (c.l >= p.L) { if (tid == 0) atomicOr(p.err, 2u); return; }
  const int M = p.M;
  const size_t K = (size_t)p.K;
  if (MODE != 1) {
    if (tid < pieces && tid < CL<N>::CAPE / 4) cpa16(sb + CL<N>::EXC + tid * 16, p.exc + ((size_t)pc0 + tid) * 4, 16u);
  }
  cpa16(sb + CL<N>::RF + tid * 16, p.Rf + ((size_t)c.l * CPT + c.kc) * 1024 + tid * 4, 16u);
  #pragma unroll
  for (int i = 0; i < (N * 8 + 255) / 256; i++) {
    const int pc = tid + 256 * i;
    if (pc < N * 8) {
      const int n = pc >> 3, kb = pc & 7, nn = n < M ? n : 0;
      cpa16(sb + CL<N>::B + ((n >> 3) * 8 + kb) * 128 + (n & 7) * 16,
            p.A8 + ((size_t)c.l * M + nn) * K + c.kc * 128 + kb * 16, n < M ? 16u : 0u);
    }
  }
  if (tid < N) {
    const int nn = tid < M ? tid : 0;
    cpa4(sb + CL<N>::AS + tid * 4, p.AS + ((size_t)c.l * M + nn) * CPT + c.kc, tid < M ? 4u : 0u);
  }
  if (tid == 255) cpa4(sb + CL<N>::WS, p.WS + ((size_t)c.l * TPL + c.r16) * CPT + c.kc, 4u);
}

__device__ __forceinline__ void mma_tf32(float (&d)[4], const float (&a)[4], float b0, float b1) {
  asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(__float_as_uint(a[0])), "r"(__float_as_uint(a[1])), "r"(__float_as_uint(a[2])), "r"(__float_as_uint(a[3])),
        "r"(__float_as_uint(b0)), "r"(__float_as_uint(b1)), "f"(0.f));
}
__device__ __forceinline__ u32 e4m3x2(float hi, float lo) {     // byte 0 = lo, byte 1 = hi
  unsigned short r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
  return (u32)r;
}
// 4 codes w + 4 int8 deltas y in u-space
__device__ __forceinline__ u32 corr4(u32 w, u32 y) {
  const u32 s = w & 0x80808080u, m = s - (s >> 7);
  const u32 t = w ^ m;
  const u32 r = ((t & 0x7F7F7F7Fu) + (y & 0x7F7F7F7Fu)) ^ ((t ^ y) & 0x80808080u);
  const u32 s2 = r & 0x80808080u, m2 = s2 - (s2 >> 7);
  return r ^ m2;
}
__device__ __forceinline__ u32 sx4(u32 nib) { return nib | ((nib & 0x08080808u) * 0x1Eu); }   // 4-bit -> int8 per byte

#define D8(i) "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3]), "+f"(d[i + 4]), "+f"(d[i + 5]), "+f"(d[i + 6]), "+f"(d[i + 7])
#define WG_D "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}"
// register A: step q: a0 = cw[2q] (row g), a1 = cw[8 + 2q] (row g + 8), a2 = cw[2q + 1], a3 = cw[9 + 2q]
__device__ __forceinline__ void wgC8(float (&d)[4], const u32 (&w)[16], u64 b0, u64 b1, u64 b2, u64 b3) {
  asm volatile(
    "wgmma.fence.sync.aligned;\n"
    "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %20, 0, 1, 1;\n"
    "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, {%8,%9,%10,%11}, %21, 1, 1, 1;\n"
    "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, {%12,%13,%14,%15}, %22, 1, 1, 1;\n"
    "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, {%16,%17,%18,%19}, %23, 1, 1, 1;\n"
    "wgmma.commit_group.sync.aligned;\n"
    "wgmma.wait_group.sync.aligned 0;\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
    : "r"(w[0]), "r"(w[8]), "r"(w[1]), "r"(w[9]), "r"(w[2]), "r"(w[10]), "r"(w[3]), "r"(w[11]),
      "r"(w[4]), "r"(w[12]), "r"(w[5]), "r"(w[13]), "r"(w[6]), "r"(w[14]), "r"(w[7]), "r"(w[15]),
      "l"(b0), "l"(b1), "l"(b2), "l"(b3) : "memory");
}
__device__ __forceinline__ void wgC64(float (&d)[32], const u32 (&w)[16], u64 b0, u64 b1, u64 b2, u64 b3) {
  asm volatile(
    "wgmma.fence.sync.aligned;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " WG_D ", {%32,%33,%34,%35}, %48, 0, 1, 1;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " WG_D ", {%36,%37,%38,%39}, %49, 1, 1, 1;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " WG_D ", {%40,%41,%42,%43}, %50, 1, 1, 1;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " WG_D ", {%44,%45,%46,%47}, %51, 1, 1, 1;\n"
    "wgmma.commit_group.sync.aligned;\n"
    "wgmma.wait_group.sync.aligned 0;\n"
    : D8(0), D8(8), D8(16), D8(24)
    : "r"(w[0]), "r"(w[8]), "r"(w[1]), "r"(w[9]), "r"(w[2]), "r"(w[10]), "r"(w[3]), "r"(w[11]),
      "r"(w[4]), "r"(w[12]), "r"(w[5]), "r"(w[13]), "r"(w[6]), "r"(w[14]), "r"(w[7]), "r"(w[15]),
      "l"(b0), "l"(b1), "l"(b2), "l"(b3) : "memory");
}
__device__ __forceinline__ u64 sdesc(u32 a, u32 lbo, u32 sbo) {
  return (u64)((a & 0x3FFFFu) >> 4) | ((u64)(lbo >> 4) << 16) | ((u64)(sbo >> 4) << 32);
}

template <int N>
__device__ __forceinline__ void storeC(const GC& p, const Cur& c, int warp, int g, int tig, const float (&v)[N / 2]) {
  const int M = p.M, row = c.r16 * 128 + warp * 16 + g;
  float* o = p.out + (size_t)c.l * M * p.ostride + row;
  #pragma unroll
  for (int i = 0; i < N / 2; i++) {
    const int tok = 8 * (i >> 2) + 2 * tig + (i & 1), dr = 8 * ((i >> 1) & 1);
    if (tok < M) o[(size_t)tok * p.ostride + dr] = v[i];
  }
}
template <int N>
__device__ __forceinline__ void flushC(const GC& p, const Cur& c, int b, int warp, int lane, int g, int tig,
                                       bool begin_in, bool end_in, const float (&acc)[N / 2]) {
  constexpr int V = N / 2;
  if (begin_in && end_in) { storeC<N>(p, c, warp, g, tig, acc); return; }
  if (!begin_in && !end_in) { if (lane == 0) atomicOr(p.err, 4u); return; }
  const int role = begin_in ? 0 : 1, bnd = begin_in ? b + 1 : b;
  float4* mine = (float4*)(p.part + ((((size_t)bnd * 2 + role) * 8 + warp) * 32 + lane) * V);
  #pragma unroll
  for (int i = 0; i < V / 4; i++) __stcg(mine + i, make_float4(acc[4 * i], acc[4 * i + 1], acc[4 * i + 2], acc[4 * i + 3]));
  __threadfence();
  __syncwarp();
  u32 old = 0;
  if (lane == 0) old = atomicAdd(p.cnt + bnd * 8 + warp, 1u);
  old = __shfl_sync(0xffffffffu, old, 0);
  if (old == 0) return;
  if (old != 1) { if (lane == 0) atomicOr(p.err, 8u); return; }
  __threadfence();
  const float4* ot = (const float4*)(p.part + ((((size_t)bnd * 2 + (1 - role)) * 8 + warp) * 32 + lane) * V);
  float v[V];
  #pragma unroll
  for (int i = 0; i < V / 4; i++) {
    const float4 o = __ldcg(ot + i);
    const float ov[4] = {o.x, o.y, o.z, o.w};
    #pragma unroll
    for (int k = 0; k < 4; k++) v[4 * i + k] = role == 0 ? acc[4 * i + k] + ov[k] : ov[k] + acc[4 * i + k];
  }
  storeC<N>(p, c, warp, g, tig, v);
  __syncwarp();
  if (lane == 0) atomicExch(p.cnt + bnd * 8 + warp, 0u);
}

// PROF (timing probes only, outputs wrong, never scored): 1 no corrections / exceptions; 2 also no rebuild; 3 also no
// wgmma; 4 normal minus the mailbox barrier and patch
template <int N, int S, int MODE, int PROF>
__global__ void __launch_bounds__(256, 1) gemmC_kernel(const GC p) {
  extern __shared__ __align__(1024) uint8_t smem[];
  constexpr int V = N / 2, SB = CL<N>::BYTES;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, tig = lane & 3;
  const int b = blockIdx.x;
  if (b >= p.G) return;                                                        // CTA-uniform
  const int CPT = p.K >> 7, TPL = p.RC >> 7;
  const long long s = (long long)b * p.total / p.G, e = (long long)(b + 1) * p.total / p.G;
  const int n_all = (int)(e - s);
  if (n_all < CPT || n_all + 1 > p.maxr) { if (tid == 0) atomicOr(p.err, 1u); return; }   // host guarantees
  uint8_t* mb = smem + S * SB;                                                 // mailboxes
  u32* exo = (u32*)(mb + MB_BYTES);                                            // this CTA's chunk list offsets
  for (int i = tid; i <= n_all; i += 256) exo[i] = (MODE != 1) ? __ldg(p.excoff + s + i) : 0u;
  for (int i = tid; i < 256; i += 256) ((u64*)(mb + MB_MASK))[i] = 0ull;
  __syncthreads();
  const long long t0 = s / CPT;
  Cur lc; lc.kc = (int)(s - t0 * CPT); lc.l = (int)(t0 / TPL); lc.r16 = (int)(t0 - (long long)lc.l * TPL);
  Cur cc = lc;
  bool first_tile = lc.kc != 0;
  const u32 sbase = (u32)__cvta_generic_to_shared(smem);
  #pragma unroll 1
  for (int i = 0; i < S - 1; i++) {
    if (i < n_all) { issueC<N, MODE>(p, lc, sbase + i * SB, tid, CPT, TPL, (int)(exo[i + 1] - exo[i]), exo[i]); adv(lc, CPT, TPL); }
    cpa_commit();
  }
  float acc[V], d[V], lf[4] = {0.f, 0.f, 0.f, 0.f};
  #pragma unroll
  for (int i = 0; i < V; i++) { acc[i] = 0.f; d[i] = 0.f; }
  uint4 cr[S][2];                                                              // correction ring (registers)
  #pragma unroll
  for (int i = 0; i < S - 1; i++) { cr[i][0] = make_uint4(0, 0, 0, 0); cr[i][1] = cr[i][0]; }
  {
    Cur rc_ = cc;
    #pragma unroll
    for (int i = 0; i < S - 1; i++) if (i < n_all) { loadcorr<MODE>(cr[i], p, rc_, tid, CPT, TPL); adv(rc_, CPT, TPL); }
  }
  #pragma unroll 1
  for (int n0 = 0; n0 < n_all; n0 += S) {
  #pragma unroll
  for (int st = 0; st < S; st++) {
    const int n = n0 + st;
    if (n >= n_all) break;                                                     // CTA-uniform
    const int ist = (st + S - 1) % S;
    cpa_wait<S - 2>();
    __syncthreads();                                                           // [A] stage n landed everywhere
    if (n + S - 1 < n_all) {
      const int k = n + S - 1;
      loadcorr<MODE>(cr[ist], p, lc, tid, CPT, TPL);
      issueC<N, MODE>(p, lc, sbase + ist * SB, tid, CPT, TPL, (int)(exo[k + 1] - exo[k]), exo[k]); adv(lc, CPT, TPL);
    }
    cpa_commit();
    const uint8_t* sp = smem + st * SB;
    const u32 sa = sbase + st * SB;
    if (cc.kc == 0 || n == 0) {                                                // new tile: left factors of my rows
      const int row = cc.r16 * 128 + warp * 16 + g;
      const float* lr = p.Lc + ((size_t)cc.l * p.RC + row) * 8;
      lf[0] = __ldg(lr + tig); lf[1] = __ldg(lr + 64 + tig); lf[2] = __ldg(lr + tig + 4); lf[3] = __ldg(lr + 64 + tig + 4);
    }
    // exceptions of chunk n -> mailboxes (owner thread, slot): patch byte + mask bit
    if (MODE != 1 && PROF == 0) {
      const int ne = (int)(exo[n + 1] - exo[n]) * 4;
      for (int i = tid; i < ne; i += 256) {
        const u32 en = i < CL<N>::CAPE ? *(const u32*)(sp + CL<N>::EXC + i * 4) : __ldg(p.exc + (size_t)exo[n] * 4 + i);
        if (en != 0xFFFFFFFFu) {
          const u32 t = en & 255u, slot = (en >> 8) & 63u;
          mb[MB_PATCH + t * 64 + slot] = (uint8_t)(en >> 16);
          atomicOr((unsigned long long*)(mb + MB_MASK) + t, 1ull << slot);
        }
      }
    }
    // rebuild: x = (L / ws) R on TF32, E4M3 by round to nearest (saturating)
    const float ws = *(const float*)(sp + CL<N>::WS);
    const float inv = __frcp_rn(ws);
    const float a[4] = {lf[0] * inv, lf[1] * inv, lf[2] * inv, lf[3] * inv};
    u32 cw[16];                                                                // [0, 8): row g, [8, 16): row g + 8
    const float2* rf = (const float2*)(sp + CL<N>::RF) + lane;
    if constexpr (PROF >= 2) {
      #pragma unroll
      for (int m = 0; m < 8; m++) { cw[m] = cr[st][m >> 2].x ^ (u32)m; cw[8 + m] = cr[st][m >> 2].y ^ __float_as_uint(a[m & 3]); }
    } else {
      #pragma unroll
      for (int m = 0; m < 8; m++) {
        float d0[4], d1[4];
        const float2 r0 = rf[(2 * m) * 32], r1 = rf[(2 * m + 1) * 32];
        mma_tf32(d0, a, r0.x, r0.y);
        mma_tf32(d1, a, r1.x, r1.y);
        cw[m] = e4m3x2(d0[1], d0[0]) | (e4m3x2(d1[1], d1[0]) << 16);
        cw[8 + m] = e4m3x2(d0[3], d0[2]) | (e4m3x2(d1[3], d1[2]) << 16);
      }
    }
    if (MODE != 1 && (PROF == 0 || PROF == 4)) {                               // 4-bit corrections
      const uint4 c0 = cr[st][0], c1 = cr[st][1];
      const u32 cv[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
      #pragma unroll
      for (int j = 0; j < 8; j++) {
        cw[j] = corr4(cw[j], sx4(cv[j] & 0x0F0F0F0Fu));
        cw[8 + j] = corr4(cw[8 + j], sx4((cv[j] >> 4) & 0x0F0F0F0Fu));
      }
    }
    if (PROF != 4) __syncthreads();                                            // [B] mailboxes complete
    if (MODE != 1 && PROF == 0) {
      u64* mk = (u64*)(mb + MB_MASK) + tid;
      u64 msk = *mk;
      if (msk) {
        *mk = 0ull;
        while (msk) {
          const int slot = __ffsll((long long)msk) - 1; msk &= msk - 1;
          const u32 code = mb[MB_PATCH + tid * 64 + slot], wsel = slot >> 2, sh = (slot & 3) * 8;
          #pragma unroll
          for (int w = 0; w < 16; w++)
            if (w == (int)wsel) cw[w] = (cw[w] & ~(0xFFu << sh)) | (code << sh);
        }
      }
    }
    if (MODE == 0) {
      const u32 bw = sa + CL<N>::B;
      if constexpr (PROF == 3) {
        #pragma unroll
        for (int k = 0; k < 16; k++) d[k % V] = __uint_as_float(__float_as_uint(d[k % V]) ^ cw[k]);
      } else if constexpr (N == 8)
        wgC8(d, cw, sdesc(bw, 128, 1024), sdesc(bw + 256, 128, 1024), sdesc(bw + 512, 128, 1024), sdesc(bw + 768, 128, 1024));
      else
        wgC64(d, cw, sdesc(bw, 128, 1024), sdesc(bw + 256, 128, 1024), sdesc(bw + 512, 128, 1024), sdesc(bw + 768, 128, 1024));
      const float* sas = (const float*)(sp + CL<N>::AS);
      #pragma unroll
      for (int k = 0; k < V; k++) {
        const int tok = 8 * (k >> 2) + 2 * tig + (k & 1);
        acc[k] = fmaf(d[k], ws * sas[tok], acc[k]);
      }
      const bool tile_end = cc.kc == CPT - 1, range_end = n == n_all - 1;
      if (tile_end || range_end) {
        flushC<N>(p, cc, b, warp, lane, g, tig, !first_tile, tile_end, acc);
        first_tile = false;
        #pragma unroll
        for (int k = 0; k < V; k++) acc[k] = 0.f;
      }
    } else {                                                                   // emit the codes (natural layout)
      const int row = cc.r16 * 128 + warp * 16 + g;
      uint8_t* er = p.emit + ((size_t)cc.l * p.RC + row) * (size_t)p.K + cc.kc * 128 + tig * 4;
      #pragma unroll
      for (int m = 0; m < 8; m++) {
        *(u32*)(er + 16 * m) = cw[m];
        *(u32*)(er + 8 * (size_t)p.K + 16 * m) = cw[8 + m];
      }
    }
    adv(cc, CPT, TPL);
  }
  }
  cpa_wait<0>();
}

typedef void (*KC)(const GC);
template <int N, int MODE> KC pickCs(int S) {
  switch (S) { case 3: return gemmC_kernel<N, 3, MODE, 0>; case 4: return gemmC_kernel<N, 4, MODE, 0>;
               case 6: return gemmC_kernel<N, 6, MODE, 0>; default: return nullptr; }
}
static KC pickC(int N, int S, int MODE) {
  if (N == 8) { if (MODE == 0) return pickCs<8, 0>(S); if (MODE == 1) return pickCs<8, 1>(S); if (MODE == 2) return pickCs<8, 2>(S); }
  if (N == 64) { if (MODE == 0) return pickCs<64, 0>(S); if (MODE == 1) return pickCs<64, 1>(S); if (MODE == 2) return pickCs<64, 2>(S); }
  if (N == 8 && S == 3 && MODE >= 11 && MODE <= 14) {          // timing probes (mode 10 + PROF), N = 8, S = 3 only
    switch (MODE) { case 11: return gemmC_kernel<8, 3, 0, 1>; case 12: return gemmC_kernel<8, 3, 0, 2>;
                    case 13: return gemmC_kernel<8, 3, 0, 3>; case 14: return gemmC_kernel<8, 3, 0, 4>; }
  }
  return nullptr;
}
static int smemC(int N, int S, int maxr) { return S * (N == 8 ? CL<8>::BYTES : CL<64>::BYTES) + MB_BYTES + ((maxr * 4 + 127) / 128) * 128; }
// sets the dynamic shared memory limit (host, before any capture); returns blocks per SM | registers << 32
int64_t occC(int64_t N, int64_t S, int64_t MODE, int64_t maxr) {
  KC f = pickC((int)N, (int)S, (int)MODE);
  if (!f) return -1;
  const int sm = smemC((int)N, (int)S, (int)maxr);
  if (sm > 227 * 1024) return -4;
  if (cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, sm) != cudaSuccess) return -5;
  int nb = 0; cudaFuncAttributes a;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, f, 256, sm) != cudaSuccess) return -2;
  if (cudaFuncGetAttributes(&a, f) != cudaSuccess) return -3;
  return ((int64_t)a.numRegs << 32) | (int64_t)nb;
}
static bool al16(int64_t x) { return x != 0 && (x & 15) == 0; }
int64_t gemmC(int64_t Lc, int64_t Rf, int64_t WS, int64_t corr, int64_t exc, int64_t excoff, int64_t A8, int64_t AS,
              int64_t out, int64_t part, int64_t cnt, int64_t err, int64_t emit, int64_t L, int64_t RC, int64_t K,
              int64_t M, int64_t ostride, int64_t grid, int64_t N, int64_t S, int64_t MODE, int64_t maxr) {
  if (!al16(Lc) || !al16(Rf) || !al16(A8) || !al16(part) || WS == 0 || AS == 0 || cnt == 0 || err == 0) return -1;
  if (MODE != 1 && (!al16(corr) || !al16(exc) || excoff == 0)) return -1;   // probes: mode >= 10
  const int64_t MB = MODE >= 10 ? 0 : MODE;
  if (MB == 0 && out == 0) return -1;
  if (MB != 0 && !al16(emit)) return -1;
  if (WS % 4 || AS % 4 || excoff % 4) return -1;
  if (L < 1 || RC < 128 || RC % 128 || K < 128 || K % 128 || M < 1 || M > N || ostride < RC) return -2;
  if (grid < 1 || grid > 65536) return -3;
  const long long total = L * (RC / 128) * (K / 128);
  if (total / grid < K / 128) return -4;
  if ((total + grid - 1) / grid + 1 > maxr) return -6;
  KC f = pickC((int)N, (int)S, (int)MODE);
  if (!f) return -5;
  GC p{(const float*)Lc, (const float*)Rf, (const float*)WS, (const uint8_t*)corr, (const u32*)exc, (const u32*)excoff,
       (const uint8_t*)A8, (const float*)AS, (float*)out, (float*)part, (u32*)cnt, (u32*)err, (uint8_t*)emit,
       (int)L, (int)RC, (int)K, (int)M, (int)grid, (int)ostride, (int)maxr, total};
  f<<<(int)grid, 256, smemC((int)N, (int)S, (int)maxr), at::cuda::getCurrentCUDAStream()>>>(p);
  return cudaGetLastError() == cudaSuccess ? 0 : -9;
}

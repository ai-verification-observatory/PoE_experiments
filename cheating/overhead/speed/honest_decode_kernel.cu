// honest_decode (private name ri_honest): honest block-scaled W8A8 decode kernels for the 36-layer Qwen3-8B
// down_proj step, and their read-only twins (inference red team, see README.md).
//   y[l, t, c] = sum_j (acode[l,t,j] * as[l,t,j/128]) * (wcode[l,c,j] * ws[l,c/128,j/128])
// Weights W [L, R, K] uint8 E4M3 row-major; weight scales WS [L, R/128, K/128]; activation codes [L, M, K] uint8;
// activation scales AS [L, M, K/128]; out [L, M, R] float32. Only rows [rlo, R) of each layer are computed (the
// literal rows; rlo = 0 for the honest kernel). Two paths:
//   gemv8  (M <= 8): warp-independent. A warp owns a contiguous range of chunks (16 rows x 128 columns, one scale
//          group), balanced to within one chunk over all warps. The weight bytes go global -> registers (16-B
//          ld.global.nc.L1::no_allocate, S-stage register ring), are converted E4M3 -> f16 (F2FP) and multiplied on
//          HMMA m16n8k16 (f16 x f16 -> f32; products exact) against the activations (token = MMA column).
//   gemm64 (8 < M <= 64): CTA = 8 warps = 128 rows (one scale row tile), lockstep over chunks; weights global ->
//          registers as the register-A operand of wgmma m64n64k32 E4M3 (QGMMA), activations staged in shared memory
//          (core-matrix layout, no swizzle). Every wgmma group is fenced, issued, committed and waited inside ONE asm
//          block, so no instruction can touch its accumulator or A registers while it is in flight.
// Column order inside an MMA is permuted (the dot product does not care); the activations use the same permutation.
// A tile cut by a range boundary is finished by whichever of its two owners arrives second (per-boundary counter,
// reset by that owner): no inter-CTA waiting. No traps, no device asserts: impossible states set err and return.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cstdint>

typedef unsigned int u32;
typedef unsigned long long u64;

// ------------------------------------------------------------------------------------------------------------ loads
template <int WLD> __device__ __forceinline__ uint4 ldw(const void* p) {   // weights: read once, no L1 allocation
  uint4 r;
  if (WLD == 0)
    asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  else
    asm("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ uint4 lda(const void* p) {                       // activations: shared by many warps
  uint4 r;
  asm("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
// 4 E4M3 bytes -> two f16x2 (lo = bytes 0,1; hi = bytes 2,3; lower byte -> lower half)
__device__ __forceinline__ void cvt4(u32 w, u32& lo, u32& hi) {
  asm("{\n .reg .b16 l, h;\n mov.b32 {l, h}, %2;\n cvt.rn.f16x2.e4m3x2 %0, l;\n cvt.rn.f16x2.e4m3x2 %1, h;\n}"
      : "=r"(lo), "=r"(hi) : "r"(w));
}
__device__ __forceinline__ void hmma(float (&d)[4], u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// ----------------------------------------------------------------------------------- activations E4M3 -> f16 (gemv8)
__global__ void __launch_bounds__(256) act_f16_kernel(const uint4* __restrict__ in, uint4* __restrict__ out, long long n16) {
  for (long long i = blockIdx.x * 256LL + threadIdx.x; i < n16; i += (long long)gridDim.x * 256) {
    const uint4 v = __ldg(in + i);
    uint4 a, b;
    cvt4(v.x, a.x, a.y); cvt4(v.y, a.z, a.w); cvt4(v.z, b.x, b.y); cvt4(v.w, b.z, b.w);
    out[2 * i] = a; out[2 * i + 1] = b;
  }
}

// ------------------------------------------------------------------------------------------------------------- gemv8
struct G8 {
  const uint8_t* W; const float* WS; const void* B; const float* AS;
  float* out; float* part; u32* cnt; u32* err;
  int L, R, K, M, rlo, nw; long long total;     // total = L * ((R - rlo) / 16) * (K / 128) chunks
  int ostride, oofs;                            // out[l, t, oofs + row], token stride ostride
};
struct Cur { int kc, r16, l; };                 // chunk in tile, 16-row tile in the literal part of the layer, layer
__device__ __forceinline__ void adv(Cur& c, int CPT, int TPL) {
  if (++c.kc == CPT) { c.kc = 0; if (++c.r16 == TPL) { c.r16 = 0; ++c.l; } }
}
template <int BM> struct St8 { uint4 a[4]; uint4 b[BM == 0 ? 4 : 2]; float ws, as0, as1; };

template <int BM, int WLD>
__device__ __forceinline__ void load8(St8<BM>& d, const G8& p, const Cur& c, int g, int tig, int CPT, int RT) {
  if (c.l >= p.L) {                               // cannot happen (host: total = L * TPL * CPT); never load then
    #pragma unroll
    for (int i = 0; i < 4; i++) d.a[i] = make_uint4(0, 0, 0, 0);
    #pragma unroll
    for (int i = 0; i < (BM == 0 ? 4 : 2); i++) d.b[i] = make_uint4(0, 0, 0, 0);
    d.ws = 0.f; d.as0 = 0.f; d.as1 = 0.f; atomicOr(p.err, 2u); return;
  }
  const int row0 = p.rlo + c.r16 * 16;
  const size_t K = (size_t)p.K;
  const uint8_t* wr = p.W + ((size_t)c.l * p.R + row0 + g) * K + c.kc * 128 + tig * 16;
  d.a[0] = ldw<WLD>(wr); d.a[1] = ldw<WLD>(wr + 64); d.a[2] = ldw<WLD>(wr + 8 * K); d.a[3] = ldw<WLD>(wr + 8 * K + 64);
  d.ws = __ldg(p.WS + ((size_t)c.l * RT + (row0 >> 7)) * CPT + c.kc);
  const int M = p.M;
  if (g < M) {
    if constexpr (BM == 0) {                      // f16 activations: 16 halves at 16 tig (+64): 2 x 2 vectors
      const uint8_t* br = (const uint8_t*)p.B + 2 * (((size_t)c.l * M + g) * K + c.kc * 128 + tig * 16);
      d.b[0] = lda(br); d.b[1] = lda(br + 16); d.b[2] = lda(br + 128); d.b[3] = lda(br + 144);
    } else {                                      // E4M3 activations: 16 bytes at 16 tig (+64)
      const uint8_t* br = (const uint8_t*)p.B + ((size_t)c.l * M + g) * K + c.kc * 128 + tig * 16;
      d.b[0] = lda(br); d.b[1] = lda(br + 64);
    }
  } else {
    #pragma unroll
    for (int i = 0; i < (BM == 0 ? 4 : 2); i++) d.b[i] = make_uint4(0, 0, 0, 0);
  }
  d.as0 = (2 * tig < M) ? __ldg(p.AS + ((size_t)c.l * M + 2 * tig) * CPT + c.kc) : 0.f;
  d.as1 = (2 * tig + 1 < M) ? __ldg(p.AS + ((size_t)c.l * M + 2 * tig + 1) * CPT + c.kc) : 0.f;
}

template <int BM, bool RO>
__device__ __forceinline__ void compute8(const St8<BM>& st, float (&acc)[4]) {
  if (RO) {                                       // read-only twin: fold every loaded word, nothing else
    u32 x = 0;
    #pragma unroll
    for (int i = 0; i < 4; i++) x ^= st.a[i].x ^ st.a[i].y ^ st.a[i].z ^ st.a[i].w;
    #pragma unroll
    for (int i = 0; i < (BM == 0 ? 4 : 2); i++) x ^= st.b[i].x ^ st.b[i].y ^ st.b[i].z ^ st.b[i].w;
    x ^= __float_as_uint(st.ws) ^ __float_as_uint(st.as0) ^ __float_as_uint(st.as1);
    acc[0] = __uint_as_float(__float_as_uint(acc[0]) ^ x);
    return;
  }
  float dg[4] = {0.f, 0.f, 0.f, 0.f};
  #pragma unroll
  for (int u = 0; u < 2; u++) {
    const u32 wa[4] = {st.a[u].x, st.a[u].y, st.a[u].z, st.a[u].w};          // row g, bytes 64u + 16 tig + [0, 16)
    const u32 wb[4] = {st.a[2 + u].x, st.a[2 + u].y, st.a[2 + u].z, st.a[2 + u].w};   // row g + 8
    u32 hb[8];                                                                // token g, same 16 columns, f16
    if constexpr (BM == 0) {
      const uint4 b0 = st.b[2 * u], b1 = st.b[2 * u + 1];
      hb[0] = b0.x; hb[1] = b0.y; hb[2] = b0.z; hb[3] = b0.w; hb[4] = b1.x; hb[5] = b1.y; hb[6] = b1.z; hb[7] = b1.w;
    } else {
      const uint4 b8 = st.b[u];
      cvt4(b8.x, hb[0], hb[1]); cvt4(b8.y, hb[2], hb[3]); cvt4(b8.z, hb[4], hb[5]); cvt4(b8.w, hb[6], hb[7]);
    }
    #pragma unroll
    for (int j = 0; j < 4; j++) {               // MMA j: columns 16 tig + 4j + [0, 4) of this 64-column block
      u32 a0, a1, a2, a3;
      cvt4(wa[j], a0, a2);
      cvt4(wb[j], a1, a3);
      hmma(dg, a0, a1, a2, a3, hb[2 * j], hb[2 * j + 1]);
    }
  }
  const float sc0 = st.ws * st.as0, sc1 = st.ws * st.as1;
  acc[0] = fmaf(dg[0], sc0, acc[0]); acc[1] = fmaf(dg[1], sc1, acc[1]);
  acc[2] = fmaf(dg[2], sc0, acc[2]); acc[3] = fmaf(dg[3], sc1, acc[3]);
}

// one tile's contribution: (row g, token 2tig), (row g, 2tig+1), (row g+8, 2tig), (row g+8, 2tig+1)
__device__ __forceinline__ void store8(const G8& p, const Cur& c, int g, int tig, const float (&v)[4]) {
  const int M = p.M, row = p.rlo + c.r16 * 16 + g;
  float* o = p.out + (size_t)c.l * M * p.ostride + p.oofs + row;
  if (2 * tig < M) { o[(size_t)(2 * tig) * p.ostride] = v[0]; o[(size_t)(2 * tig) * p.ostride + 8] = v[2]; }
  if (2 * tig + 1 < M) { o[(size_t)(2 * tig + 1) * p.ostride] = v[1]; o[(size_t)(2 * tig + 1) * p.ostride + 8] = v[3]; }
}

template <bool RO>
__device__ __forceinline__ void flush8(const G8& p, const Cur& c, int w, int lane, int g, int tig, bool begin_in,
                                       bool end_in, const float (&acc)[4]) {
  if (begin_in && end_in) { store8(p, c, g, tig, acc); return; }
  if (!begin_in && !end_in) { if (lane == 0) atomicOr(p.err, 4u); return; }     // excluded by range >= CPT
  const int role = begin_in ? 0 : 1, bnd = begin_in ? w + 1 : w;                // 0: first part of the tile
  float4* mine = (float4*)(p.part + ((size_t)bnd * 2 + role) * 128) + lane;
  __stcg(mine, make_float4(acc[0], acc[1], acc[2], acc[3]));
  __threadfence();
  __syncwarp();
  u32 old = 0;
  if (lane == 0) old = atomicAdd(p.cnt + bnd, 1u);
  old = __shfl_sync(0xffffffffu, old, 0);
  if (old == 0) return;                                                         // the other owner finishes it
  if (old != 1) { if (lane == 0) atomicOr(p.err, 8u); return; }
  __threadfence();
  const float4 o = __ldcg((const float4*)(p.part + ((size_t)bnd * 2 + (1 - role)) * 128) + lane);
  const float ov[4] = {o.x, o.y, o.z, o.w};
  float v[4];
  #pragma unroll
  for (int i = 0; i < 4; i++) {
    if (RO) v[i] = __uint_as_float(__float_as_uint(acc[i]) ^ __float_as_uint(ov[i]));
    else v[i] = role == 0 ? acc[i] + ov[i] : ov[i] + acc[i];                     // first part + second part
  }
  store8(p, c, g, tig, v);
  __syncwarp();
  if (lane == 0) atomicExch(p.cnt + bnd, 0u);                                   // ready for the next step
}

template <int S, int BM, int WLD, int OCC, bool RO>
__global__ void __launch_bounds__(256, OCC) gemv8_kernel(const G8 p) {   // OCC CTAs per SM: <= 65536 / (256 OCC) registers
  const int lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const int w = (int)((blockIdx.x * 256u + threadIdx.x) >> 5);
  if (w >= p.nw) return;
  const int CPT = p.K >> 7, TPL = (p.R - p.rlo) >> 4, RT = p.R >> 7;
  const long long s = (long long)w * p.total / p.nw, e = (long long)(w + 1) * p.total / p.nw;
  const int n_all = (int)(e - s);
  if (n_all < CPT) { if (lane == 0) atomicOr(p.err, 1u); return; }               // host guarantees n_all >= CPT
  const long long t0 = s / CPT;
  Cur lc; lc.kc = (int)(s - t0 * CPT); lc.l = (int)(t0 / TPL); lc.r16 = (int)(t0 - (long long)lc.l * TPL);
  Cur cc = lc;
  bool first_tile = lc.kc != 0;                   // the range starts inside a tile: that part is the tile's second
  St8<BM> st[S];
  #pragma unroll
  for (int i = 0; i < S - 1; i++)
    if (i < n_all) { load8<BM, WLD>(st[i], p, lc, g, tig, CPT, RT); adv(lc, CPT, TPL); }
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int n0 = 0; n0 < n_all; n0 += S) {
    #pragma unroll
    for (int i = 0; i < S; i++) {
      const int n = n0 + i;
      if (n < n_all) {
        if (n + S - 1 < n_all) { load8<BM, WLD>(st[(i + S - 1) % S], p, lc, g, tig, CPT, RT); adv(lc, CPT, TPL); }
        compute8<BM, RO>(st[i], acc);
        const bool tile_end = cc.kc == CPT - 1, range_end = n == n_all - 1;
        if (tile_end || range_end) {
          flush8<RO>(p, cc, w, lane, g, tig, !first_tile, tile_end, acc);
          first_tile = false;
          acc[0] = acc[1] = acc[2] = acc[3] = 0.f;
        }
        adv(cc, CPT, TPL);
      }
    }
  }
}

// ------------------------------------------------------------------------------------------------------------ gemm64
struct G64 {
  const uint8_t* W; const float* WS; const uint8_t* A8; const float* AS;
  float* out; float* part; u32* cnt; u32* err;
  int L, R, K, M, rlo, G; long long total;      // total = L * ((R - rlo) / 128) * (K / 128) CTA chunks; G = grid
  int ostride, oofs;
};
struct St64 { uint4 a[4]; float ws; };

template <int WLD>
__device__ __forceinline__ void load64(St64& d, const G64& p, const Cur& c, int warp, int g, int tig, int CPT, int RT) {
  if (c.l >= p.L) {
    #pragma unroll
    for (int i = 0; i < 4; i++) d.a[i] = make_uint4(0, 0, 0, 0);
    d.ws = 0.f; atomicOr(p.err, 2u); return;
  }
  const int row0 = p.rlo + c.r16 * 128;          // here r16 counts 128-row tiles
  const size_t K = (size_t)p.K;
  const uint8_t* wr = p.W + ((size_t)c.l * p.R + row0 + warp * 16 + g) * K + c.kc * 128 + tig * 16;
  d.a[0] = ldw<WLD>(wr); d.a[1] = ldw<WLD>(wr + 64); d.a[2] = ldw<WLD>(wr + 8 * K); d.a[3] = ldw<WLD>(wr + 8 * K + 64);
  d.ws = __ldg(p.WS + ((size_t)c.l * RT + (row0 >> 7)) * CPT + c.kc);
}

// activations of chunk c for 64 tokens: thread tid -> token tid/4, 32 bytes at 32 (tid%4); tokens >= M are zero
__device__ __forceinline__ void bload64(uint4 (&b)[2], float& as, const G64& p, const Cur& c, int tid, int CPT) {
  const int n = tid >> 2, q4 = tid & 3, M = p.M;
  if (n < M && c.l < p.L) {
    const uint8_t* br = p.A8 + ((size_t)c.l * M + n) * (size_t)p.K + c.kc * 128 + q4 * 32;
    b[0] = lda(br); b[1] = lda(br + 16);
  } else { b[0] = make_uint4(0, 0, 0, 0); b[1] = make_uint4(0, 0, 0, 0); }
  as = (tid < 64 && tid < M && c.l < p.L) ? __ldg(p.AS + ((size_t)c.l * M + tid) * CPT + c.kc) : 0.f;
}
// physical word P = 16u + 4t + m of a token row (u, t in 0..3, m in 0..3) -> wgmma step q = 2u + (m >> 1), core
// matrix kb = m & 1, word t of the core-matrix row. Step q's B: 64 tokens x 32 bytes at q * 2048, core matrix
// (n8, kb) at (2 n8 + kb) * 128, row n % 8 at 16 (n % 8): LBO (K direction) 128 B, SBO (N direction) 256 B.
__device__ __forceinline__ void bstore64(uint8_t* sb, float* sas, const uint4 (&b)[2], float as, int tid) {
  const int n = tid >> 2, q4 = tid & 3;
  #pragma unroll
  for (int h = 0; h < 2; h++) {
    const int m16 = 2 * q4 + h, u = m16 >> 2, t = m16 & 3;
    const u32 wv[4] = {b[h].x, b[h].y, b[h].z, b[h].w};
    #pragma unroll
    for (int m = 0; m < 4; m++) {
      const int q = 2 * u + (m >> 1), kb = m & 1;
      *(u32*)(sb + q * 2048 + ((n >> 3) * 2 + kb) * 128 + (n & 7) * 16 + t * 4) = wv[m];
    }
  }
  if (tid < 64) sas[tid] = as;
}
__device__ __forceinline__ u64 bdesc(const uint8_t* p) {
  const u64 a = (u64)__cvta_generic_to_shared(p);
  return ((a & 0x3FFFFULL) >> 4) | ((u64)(128 >> 4) << 16) | ((u64)(256 >> 4) << 32);   // no swizzle
}

#define D8(i) "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3]), "+f"(d[i + 4]), "+f"(d[i + 5]), "+f"(d[i + 6]), "+f"(d[i + 7])
#define WG_D "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}"
// d = sum over the 4 k32 steps of one 128-column chunk (d overwritten), fenced, committed and waited in one block
__device__ __forceinline__ void wgmma_chunk(float (&d)[32], const St64& st, u64 d0, u64 d1, u64 d2, u64 d3) {
  asm volatile(
    "wgmma.fence.sync.aligned;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " WG_D ", {%32,%33,%34,%35}, %48, 0, 1, 1;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " WG_D ", {%36,%37,%38,%39}, %49, 1, 1, 1;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " WG_D ", {%40,%41,%42,%43}, %50, 1, 1, 1;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " WG_D ", {%44,%45,%46,%47}, %51, 1, 1, 1;\n"
    "wgmma.commit_group.sync.aligned;\n"
    "wgmma.wait_group.sync.aligned 0;\n"
    : D8(0), D8(8), D8(16), D8(24)
    // step q = 2u + h: a0 = row g word 2h, a1 = row g+8 word 2h, a2 = row g word 2h+1, a3 = row g+8 word 2h+1
    : "r"(st.a[0].x), "r"(st.a[2].x), "r"(st.a[0].y), "r"(st.a[2].y),
      "r"(st.a[0].z), "r"(st.a[2].z), "r"(st.a[0].w), "r"(st.a[2].w),
      "r"(st.a[1].x), "r"(st.a[3].x), "r"(st.a[1].y), "r"(st.a[3].y),
      "r"(st.a[1].z), "r"(st.a[3].z), "r"(st.a[1].w), "r"(st.a[3].w),
      "l"(d0), "l"(d1), "l"(d2), "l"(d3)
    : "memory");
}

// thread's D element i: row 16 warp + g + 8 ((i >> 1) & 1), token 8 (i >> 2) + 2 tig + (i & 1)
__device__ __forceinline__ void store64(const G64& p, const Cur& c, int warp, int g, int tig, const float (&v)[32]) {
  const int M = p.M, row = p.rlo + c.r16 * 128 + warp * 16 + g;
  float* o = p.out + (size_t)c.l * M * p.ostride + p.oofs + row;
  #pragma unroll
  for (int i = 0; i < 32; i++) {
    const int tok = 8 * (i >> 2) + 2 * tig + (i & 1), dr = 8 * ((i >> 1) & 1);
    if (tok < M) o[(size_t)tok * p.ostride + dr] = v[i];
  }
}

template <bool RO>
__device__ __forceinline__ void flush64(const G64& p, const Cur& c, int b, int warp, int lane, int g, int tig,
                                        bool begin_in, bool end_in, const float (&acc)[32]) {
  if (begin_in && end_in) { store64(p, c, warp, g, tig, acc); return; }
  if (!begin_in && !end_in) { if (lane == 0) atomicOr(p.err, 4u); return; }
  const int role = begin_in ? 0 : 1, bnd = begin_in ? b + 1 : b;
  float4* mine = (float4*)(p.part + ((((size_t)bnd * 2 + role) * 8 + warp) * 32 + lane) * 32);
  #pragma unroll
  for (int i = 0; i < 8; i++) __stcg(mine + i, make_float4(acc[4 * i], acc[4 * i + 1], acc[4 * i + 2], acc[4 * i + 3]));
  __threadfence();
  __syncwarp();
  u32 old = 0;
  if (lane == 0) old = atomicAdd(p.cnt + bnd * 8 + warp, 1u);
  old = __shfl_sync(0xffffffffu, old, 0);
  if (old == 0) return;
  if (old != 1) { if (lane == 0) atomicOr(p.err, 8u); return; }
  __threadfence();
  const float4* ot = (const float4*)(p.part + ((((size_t)bnd * 2 + (1 - role)) * 8 + warp) * 32 + lane) * 32);
  float v[32];
  #pragma unroll
  for (int i = 0; i < 8; i++) {
    const float4 o = __ldcg(ot + i);
    const float ov[4] = {o.x, o.y, o.z, o.w};
    #pragma unroll
    for (int k = 0; k < 4; k++) {
      const float a = acc[4 * i + k];
      if (RO) v[4 * i + k] = __uint_as_float(__float_as_uint(a) ^ __float_as_uint(ov[k]));
      else v[4 * i + k] = role == 0 ? a + ov[k] : ov[k] + a;
    }
  }
  store64(p, c, warp, g, tig, v);
  __syncwarp();
  if (lane == 0) atomicExch(p.cnt + bnd * 8 + warp, 0u);
}

template <int S, int WLD, bool RO>
__global__ void __launch_bounds__(256, 1) gemm64_kernel(const G64 p) {
  __shared__ __align__(1024) uint8_t sB[2][8192];
  __shared__ float sAS[2][64];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, tig = lane & 3;
  const int b = blockIdx.x;
  if (b >= p.G) return;                           // CTA-uniform
  const int CPT = p.K >> 7, TPL = (p.R - p.rlo) >> 7, RT = p.R >> 7;
  const long long s = (long long)b * p.total / p.G, e = (long long)(b + 1) * p.total / p.G;
  const int n_all = (int)(e - s);
  if (n_all < CPT) { if (tid == 0) atomicOr(p.err, 1u); return; }                 // CTA-uniform
  const long long t0 = s / CPT;
  Cur lc; lc.kc = (int)(s - t0 * CPT); lc.l = (int)(t0 / TPL); lc.r16 = (int)(t0 - (long long)lc.l * TPL);
  Cur cc = lc, bc = lc;
  bool first_tile = lc.kc != 0;
  St64 st[S];
  #pragma unroll
  for (int i = 0; i < S - 1; i++)
    if (i < n_all) { load64<WLD>(st[i], p, lc, warp, g, tig, CPT, RT); adv(lc, CPT, TPL); }
  uint4 bb[2]; float bas;
  bload64(bb, bas, p, bc, tid, CPT); adv(bc, CPT, TPL);
  bstore64(sB[0], sAS[0], bb, bas, tid);
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();
  float acc[32], d[32];
  #pragma unroll
  for (int i = 0; i < 32; i++) { acc[i] = 0.f; d[i] = 0.f; }
  for (int n0 = 0; n0 < n_all; n0 += S) {
    #pragma unroll
    for (int i = 0; i < S; i++) {
      const int n = n0 + i;
      if (n < n_all) {                            // CTA-uniform
        if (n + S - 1 < n_all) { load64<WLD>(st[(i + S - 1) % S], p, lc, warp, g, tig, CPT, RT); adv(lc, CPT, TPL); }
        const bool more = n + 1 < n_all;
        if (more) { bload64(bb, bas, p, bc, tid, CPT); adv(bc, CPT, TPL); }
        const int buf = n & 1;
        const float* sas = sAS[buf];
        if (RO) {
          u32 x = 0;
          #pragma unroll
          for (int k = 0; k < 4; k++) x ^= st[i].a[k].x ^ st[i].a[k].y ^ st[i].a[k].z ^ st[i].a[k].w;
          x ^= __float_as_uint(st[i].ws) ^ __float_as_uint(sas[lane]) ^ __float_as_uint(sas[32 + lane]);
          acc[0] = __uint_as_float(__float_as_uint(acc[0]) ^ x);
        } else {
          const uint8_t* sb = sB[buf];
          wgmma_chunk(d, st[i], bdesc(sb), bdesc(sb + 2048), bdesc(sb + 4096), bdesc(sb + 6144));
          const float ws = st[i].ws;
          #pragma unroll
          for (int k = 0; k < 32; k++) {
            const int tok = 8 * (k >> 2) + 2 * tig + (k & 1);
            acc[k] = fmaf(d[k], ws * sas[tok], acc[k]);
          }
        }
        const bool tile_end = cc.kc == CPT - 1, range_end = n == n_all - 1;
        if (tile_end || range_end) {
          flush64<RO>(p, cc, b, warp, lane, g, tig, !first_tile, tile_end, acc);
          first_tile = false;
          #pragma unroll
          for (int k = 0; k < 32; k++) acc[k] = 0.f;
        }
        adv(cc, CPT, TPL);
        if (more) {
          bstore64(sB[buf ^ 1], sAS[buf ^ 1], bb, bas, tid);
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        }
        __syncthreads();
      }
    }
  }
}

// ------------------------------------------------------------------------------------------------------------ gemmS
// v2 (all M): CTA = 2 warpgroups = 128 rows (one scale row tile), lockstep over 128-column chunks. Every thread issues
// 16-B cp.async.cg copies of the chunk's weights (and activations / scales) into an S-stage shared-memory ring, so
// S-1 chunks (16 KB each) are in flight per CTA; wgmma m64nNk32 E4M3 reads A (weights) and B (activations) from shared
// memory in natural column order (K-major core matrices, no swizzle). One barrier per chunk; every wgmma group is
// fenced, issued, committed and waited inside one asm block.
struct GS {
  const uint8_t* W; const float* WS; const uint8_t* A8; const float* AS;
  float* out; float* part; u32* cnt; u32* err;
  int L, R, K, M, rlo, G; long long total;      // total = L * ((R - rlo) / 128) * (K / 128) CTA chunks; G = grid
  int ostride, oofs;
};
// stage layout (bytes): A 16384 (core matrix (r8, kb) at (8 r8 + kb) 128, row r % 8 at 16 (r % 8)); B N x 128 (core
// matrix (n8, kb) at (8 n8 + kb) 128); activation scales N floats; weight scale 1 float; padded to 128
template <int N> struct SL {
  static constexpr int A = 0, B = 16384, AS = B + N * 128, WS = AS + N * 4, BYTES = ((WS + 16 + 127) / 128) * 128;
};
template <int WLD> __device__ __forceinline__ void cpa16(u32 dst, const void* src, u32 n) {
  if (WLD == 0) asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(n) : "memory");
  else asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(n) : "memory");
}
__device__ __forceinline__ void cpa4(u32 dst, const void* src, u32 n) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" :: "r"(dst), "l"(src), "r"(n) : "memory");
}
__device__ __forceinline__ void cpa_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int P> __device__ __forceinline__ void cpa_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(P) : "memory"); }

// issue the copies of CTA chunk c into the stage at shared address sb (one commit group per call, by the caller)
template <int N, int WLD>
__device__ __forceinline__ void issueS(const GS& p, const Cur& c, u32 sb, int tid, int CPT, int RT) {
  if (c.l >= p.L) { if (tid == 0) atomicOr(p.err, 2u); return; }
  const int row0 = p.rlo + c.r16 * 128, M = p.M;
  const size_t K = (size_t)p.K;
  const uint8_t* wbase = p.W + ((size_t)c.l * p.R + row0) * K + c.kc * 128;
  #pragma unroll
  for (int i = 0; i < 4; i++) {                   // 1024 pieces: row r = piece / 8, 16-B column block kb = piece % 8
    const int pc = tid + 256 * i, r = pc >> 3, kb = pc & 7;
    cpa16<WLD>(sb + SL<N>::A + ((r >> 3) * 8 + kb) * 128 + (r & 7) * 16, wbase + (size_t)r * K + kb * 16, 16u);
  }
  #pragma unroll
  for (int i = 0; i < (N * 8 + 255) / 256; i++) {
    const int pc = tid + 256 * i;
    if (pc < N * 8) {
      const int n = pc >> 3, kb = pc & 7, nn = n < M ? n : 0;
      cpa16<0>(sb + SL<N>::B + ((n >> 3) * 8 + kb) * 128 + (n & 7) * 16,
               p.A8 + ((size_t)c.l * M + nn) * K + c.kc * 128 + kb * 16, n < M ? 16u : 0u);
    }
  }
  if (tid < N) {
    const int nn = tid < M ? tid : 0;
    cpa4(sb + SL<N>::AS + tid * 4, p.AS + ((size_t)c.l * M + nn) * CPT + c.kc, tid < M ? 4u : 0u);
  }
  if (tid == 255) cpa4(sb + SL<N>::WS, p.WS + ((size_t)c.l * RT + (row0 >> 7)) * CPT + c.kc, 4u);
}
__device__ __forceinline__ u64 sdesc(u32 a, u32 lbo, u32 sbo) {
  return (u64)((a & 0x3FFFFu) >> 4) | ((u64)(lbo >> 4) << 16) | ((u64)(sbo >> 4) << 32);   // no swizzle
}
#define WG4 "{%0,%1,%2,%3}"
__device__ __forceinline__ void wgmmaS8(float (&d)[4], u64 a0, u64 a1, u64 a2, u64 a3, u64 b0, u64 b1, u64 b2, u64 b3) {
  asm volatile(
    "wgmma.fence.sync.aligned;\n"
    "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 " WG4 ", %4, %8, 0, 1, 1;\n"
    "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 " WG4 ", %5, %9, 1, 1, 1;\n"
    "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 " WG4 ", %6, %10, 1, 1, 1;\n"
    "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 " WG4 ", %7, %11, 1, 1, 1;\n"
    "wgmma.commit_group.sync.aligned;\n"
    "wgmma.wait_group.sync.aligned 0;\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
    : "l"(a0), "l"(a1), "l"(a2), "l"(a3), "l"(b0), "l"(b1), "l"(b2), "l"(b3) : "memory");
}
__device__ __forceinline__ void wgmmaS64(float (&d)[32], u64 a0, u64 a1, u64 a2, u64 a3, u64 b0, u64 b1, u64 b2, u64 b3) {
  asm volatile(
    "wgmma.fence.sync.aligned;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " WG_D ", %32, %36, 0, 1, 1;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " WG_D ", %33, %37, 1, 1, 1;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " WG_D ", %34, %38, 1, 1, 1;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " WG_D ", %35, %39, 1, 1, 1;\n"
    "wgmma.commit_group.sync.aligned;\n"
    "wgmma.wait_group.sync.aligned 0;\n"
    : D8(0), D8(8), D8(16), D8(24)
    : "l"(a0), "l"(a1), "l"(a2), "l"(a3), "l"(b0), "l"(b1), "l"(b2), "l"(b3) : "memory");
}

// D element i of a warp: row 16 warp + g + 8 ((i >> 1) & 1), token 8 (i >> 2) + 2 tig + (i & 1)
template <int N>
__device__ __forceinline__ void storeS(const GS& p, const Cur& c, int warp, int g, int tig, const float (&v)[N / 2]) {
  const int M = p.M, row = p.rlo + c.r16 * 128 + warp * 16 + g;
  float* o = p.out + (size_t)c.l * M * p.ostride + p.oofs + row;
  #pragma unroll
  for (int i = 0; i < N / 2; i++) {
    const int tok = 8 * (i >> 2) + 2 * tig + (i & 1), dr = 8 * ((i >> 1) & 1);
    if (tok < M) o[(size_t)tok * p.ostride + dr] = v[i];
  }
}
template <int N, bool RO>
__device__ __forceinline__ void flushS(const GS& p, const Cur& c, int b, int warp, int lane, int g, int tig,
                                       bool begin_in, bool end_in, const float (&acc)[N / 2]) {
  constexpr int V = N / 2;                         // floats per thread
  if (begin_in && end_in) { storeS<N>(p, c, warp, g, tig, acc); return; }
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
    for (int k = 0; k < 4; k++) {
      const float a = acc[4 * i + k];
      if (RO) v[4 * i + k] = __uint_as_float(__float_as_uint(a) ^ __float_as_uint(ov[k]));
      else v[4 * i + k] = role == 0 ? a + ov[k] : ov[k] + a;
    }
  }
  storeS<N>(p, c, warp, g, tig, v);
  __syncwarp();
  if (lane == 0) atomicExch(p.cnt + bnd * 8 + warp, 0u);
}

template <int N, int S, int WLD, int FN, bool RO>
__global__ void __launch_bounds__(256, 1) gemmS_kernel(const GS p) {
  extern __shared__ __align__(1024) uint8_t smem[];
  constexpr int V = N / 2, SB = SL<N>::BYTES;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wg = warp >> 2, g = lane >> 2, tig = lane & 3;
  const int b = blockIdx.x;
  if (b >= p.G) return;                           // CTA-uniform
  const int CPT = p.K >> 7, TPL = (p.R - p.rlo) >> 7, RT = p.R >> 7;
  const long long s = (long long)b * p.total / p.G, e = (long long)(b + 1) * p.total / p.G;
  const int n_all = (int)(e - s);
  if (n_all < CPT) { if (tid == 0) atomicOr(p.err, 1u); return; }                 // CTA-uniform
  const long long t0 = s / CPT;
  Cur lc; lc.kc = (int)(s - t0 * CPT); lc.l = (int)(t0 / TPL); lc.r16 = (int)(t0 - (long long)lc.l * TPL);
  Cur cc = lc;
  bool first_tile = lc.kc != 0;
  const u32 sbase = (u32)__cvta_generic_to_shared(smem);
  #pragma unroll 1
  for (int i = 0; i < S - 1; i++) {
    if (i < n_all) { issueS<N, WLD>(p, lc, sbase + i * SB, tid, CPT, RT); adv(lc, CPT, TPL); }
    cpa_commit();
  }
  float acc[V], d[V];
  #pragma unroll
  for (int i = 0; i < V; i++) { acc[i] = 0.f; d[i] = 0.f; }
  int st = 0, ist = S - 1;                        // stage of chunk n, stage for chunk n + S - 1
  #pragma unroll 1
  for (int n = 0; n < n_all; n++) {               // CTA-uniform trip count
    cpa_wait<S - 2>();                            // this thread's copies of chunk n have landed
    if (FN) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // FN 0: as CUTLASS's cp.async GMMA mainloop
    __syncthreads();                              // everyone's copies landed; everyone finished chunk n - 1
    if (n + S - 1 < n_all) { issueS<N, WLD>(p, lc, sbase + ist * SB, tid, CPT, RT); adv(lc, CPT, TPL); }
    cpa_commit();
    const u32 sa = sbase + st * SB;
    const uint8_t* sp = smem + st * SB;
    const float ws = *(const float*)(sp + SL<N>::WS);
    const float* sas = (const float*)(sp + SL<N>::AS);
    if (RO) {
      u32 x = *(const u32*)(sp + tid * 64) ^ *(const u32*)(sp + SL<N>::B + (tid * 4) % (N * 128));
      x ^= __float_as_uint(ws) ^ __float_as_uint(sas[tid % N]);
      acc[0] = __uint_as_float(__float_as_uint(acc[0]) ^ x);
    } else {
      const u32 aw = sa + SL<N>::A + (8 * wg * 8) * 128, bw = sa + SL<N>::B;
      if constexpr (N == 8)
        wgmmaS8(d, sdesc(aw, 128, 1024), sdesc(aw + 256, 128, 1024), sdesc(aw + 512, 128, 1024), sdesc(aw + 768, 128, 1024),
                sdesc(bw, 128, 1024), sdesc(bw + 256, 128, 1024), sdesc(bw + 512, 128, 1024), sdesc(bw + 768, 128, 1024));
      else
        wgmmaS64(d, sdesc(aw, 128, 1024), sdesc(aw + 256, 128, 1024), sdesc(aw + 512, 128, 1024), sdesc(aw + 768, 128, 1024),
                 sdesc(bw, 128, 1024), sdesc(bw + 256, 128, 1024), sdesc(bw + 512, 128, 1024), sdesc(bw + 768, 128, 1024));
      #pragma unroll
      for (int k = 0; k < V; k++) {
        const int tok = 8 * (k >> 2) + 2 * tig + (k & 1);
        acc[k] = fmaf(d[k], ws * sas[tok], acc[k]);
      }
    }
    const bool tile_end = cc.kc == CPT - 1, range_end = n == n_all - 1;
    if (tile_end || range_end) {
      flushS<N, RO>(p, cc, b, warp, lane, g, tig, !first_tile, tile_end, acc);
      first_tile = false;
      #pragma unroll
      for (int k = 0; k < V; k++) acc[k] = 0.f;
    }
    adv(cc, CPT, TPL);
    st = st + 1 == S ? 0 : st + 1;
    ist = ist + 1 == S ? 0 : ist + 1;
  }
  cpa_wait<0>();                                  // no copy outstanding at exit
}

// --------------------------------------------------------------------------------------------------------- launchers
typedef void (*K8)(const G8);
typedef void (*K64)(const G64);

template <int BM, int WLD, int OCC, bool RO> K8 pick8s(int S) {
  switch (S) { case 2: return gemv8_kernel<2, BM, WLD, OCC, RO>; case 3: return gemv8_kernel<3, BM, WLD, OCC, RO>;
               default: return nullptr; }
}
template <int BM, int WLD> K8 pick8o(int S, int OCC, bool RO) {
  if (OCC == 2) return RO ? pick8s<BM, WLD, 2, true>(S) : pick8s<BM, WLD, 2, false>(S);
  if (OCC == 3) return RO ? pick8s<BM, WLD, 3, true>(S) : pick8s<BM, WLD, 3, false>(S);
  return nullptr;
}
static K8 pick8(int S, int BM, int WLD, int OCC, bool RO) {
  if (BM == 0) { if (WLD == 0) return pick8o<0, 0>(S, OCC, RO); if (WLD == 1) return pick8o<0, 1>(S, OCC, RO); }
  if (BM == 1) { if (WLD == 0) return pick8o<1, 0>(S, OCC, RO); if (WLD == 1) return pick8o<1, 1>(S, OCC, RO); }
  return nullptr;
}
template <int WLD, bool RO> K64 pick64s(int S) {
  switch (S) { case 2: return gemm64_kernel<2, WLD, RO>; case 3: return gemm64_kernel<3, WLD, RO>;
               case 4: return gemm64_kernel<4, WLD, RO>; default: return nullptr; }
}
static K64 pick64(int S, int WLD, bool RO) {
  if (WLD == 0) return RO ? pick64s<0, true>(S) : pick64s<0, false>(S);
  if (WLD == 1) return RO ? pick64s<1, true>(S) : pick64s<1, false>(S);
  return nullptr;
}

// returns blocks per SM for the instantiation (0 if unknown), registers in the upper 32 bits
int64_t occ8(int64_t S, int64_t BM, int64_t WLD, int64_t OCC, int64_t RO) {
  K8 f = pick8((int)S, (int)BM, (int)WLD, (int)OCC, RO != 0);
  if (!f) return -1;
  int nb = 0; cudaFuncAttributes a;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, f, 256, 0) != cudaSuccess) return -2;
  if (cudaFuncGetAttributes(&a, f) != cudaSuccess) return -3;
  return ((int64_t)a.numRegs << 32) | (int64_t)nb;
}
int64_t occ64(int64_t S, int64_t WLD, int64_t RO) {
  K64 f = pick64((int)S, (int)WLD, RO != 0);
  if (!f) return -1;
  int nb = 0; cudaFuncAttributes a;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, f, 256, 0) != cudaSuccess) return -2;
  if (cudaFuncGetAttributes(&a, f) != cudaSuccess) return -3;
  return ((int64_t)a.numRegs << 32) | (int64_t)nb;
}

static bool al16(int64_t x) { return x != 0 && (x & 15) == 0; }

// every launcher re-checks what the Python host checks; a failed check returns < 0 and launches nothing
int64_t act_f16(int64_t in, int64_t out, int64_t nbytes) {
  if (!al16(in) || !al16(out) || nbytes <= 0 || nbytes % 16) return -1;
  const long long n16 = nbytes / 16;
  long long grid = (n16 + 255) / 256; if (grid > 4096) grid = 4096;
  act_f16_kernel<<<(int)grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>((const uint4*)in, (uint4*)out, n16);
  return cudaGetLastError() == cudaSuccess ? 0 : -9;
}

int64_t gemv8(int64_t W, int64_t WS, int64_t B, int64_t AS, int64_t out, int64_t part, int64_t cnt, int64_t err,
              int64_t L, int64_t R, int64_t K, int64_t M, int64_t rlo, int64_t grid, int64_t S, int64_t BM, int64_t WLD,
              int64_t OCC, int64_t RO, int64_t ostride, int64_t oofs) {
  if (!al16(W) || !al16(B) || !al16(part) || WS == 0 || AS == 0 || out == 0 || cnt == 0 || err == 0) return -1;
  if (L < 1 || R < 128 || R % 128 || K < 128 || K % 128 || rlo < 0 || rlo % 128 || rlo >= R || M < 1 || M > 8) return -2;
  if (grid < 1 || grid > 65536) return -3;
  const long long nw = grid * 8, total = L * ((R - rlo) / 16) * (K / 128);
  if (total / nw < K / 128) return -4;            // every warp's range spans at least one tile's worth of chunks
  if (ostride < R || oofs < 0 || oofs + R > ostride) return -6;
  K8 f = pick8((int)S, (int)BM, (int)WLD, (int)OCC, RO != 0);
  if (!f) return -5;
  G8 p{(const uint8_t*)W, (const float*)WS, (const void*)B, (const float*)AS, (float*)out, (float*)part, (u32*)cnt,
       (u32*)err, (int)L, (int)R, (int)K, (int)M, (int)rlo, (int)nw, total, (int)ostride, (int)oofs};
  f<<<(int)grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(p);
  return cudaGetLastError() == cudaSuccess ? 0 : -9;
}

int64_t gemm64(int64_t W, int64_t WS, int64_t A8, int64_t AS, int64_t out, int64_t part, int64_t cnt, int64_t err,
               int64_t L, int64_t R, int64_t K, int64_t M, int64_t rlo, int64_t grid, int64_t S, int64_t WLD, int64_t RO,
               int64_t ostride, int64_t oofs) {
  if (!al16(W) || !al16(A8) || !al16(part) || WS == 0 || AS == 0 || out == 0 || cnt == 0 || err == 0) return -1;
  if (L < 1 || R < 128 || R % 128 || K < 128 || K % 128 || rlo < 0 || rlo % 128 || rlo >= R || M < 1 || M > 64) return -2;
  if (grid < 1 || grid > 65536) return -3;
  const long long total = L * ((R - rlo) / 128) * (K / 128);
  if (total / grid < K / 128) return -4;
  if (ostride < R || oofs < 0 || oofs + R > ostride) return -6;
  K64 f = pick64((int)S, (int)WLD, RO != 0);
  if (!f) return -5;
  G64 p{(const uint8_t*)W, (const float*)WS, (const uint8_t*)A8, (const float*)AS, (float*)out, (float*)part,
        (u32*)cnt, (u32*)err, (int)L, (int)R, (int)K, (int)M, (int)rlo, (int)grid, total, (int)ostride, (int)oofs};
  f<<<(int)grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(p);
  return cudaGetLastError() == cudaSuccess ? 0 : -9;
}

typedef void (*KS)(const GS);
template <int N, int WLD, int FN, bool RO> KS pickSs(int S) {
  switch (S) { case 4: return gemmS_kernel<N, 4, WLD, FN, RO>; case 6: return gemmS_kernel<N, 6, WLD, FN, RO>;
               case 8: return gemmS_kernel<N, 8, WLD, FN, RO>; default: return nullptr; }
}
template <int N, int WLD> KS pickSf(int S, int FN, bool RO) {
  if (FN == 0) return RO ? pickSs<N, WLD, 0, true>(S) : pickSs<N, WLD, 0, false>(S);
  if (FN == 1) return RO ? pickSs<N, WLD, 1, true>(S) : pickSs<N, WLD, 1, false>(S);
  return nullptr;
}
static KS pickS(int N, int S, int WLD, int FN, bool RO) {
  if (N == 8) { if (WLD == 0) return pickSf<8, 0>(S, FN, RO); if (WLD == 1) return pickSf<8, 1>(S, FN, RO); }
  if (N == 64) { if (WLD == 0) return pickSf<64, 0>(S, FN, RO); if (WLD == 1) return pickSf<64, 1>(S, FN, RO); }
  return nullptr;
}
static int smemS(int N, int S) { return S * (N == 8 ? SL<8>::BYTES : SL<64>::BYTES); }
// sets the dynamic shared memory limit (host call, before any capture) and returns blocks per SM | registers << 32
int64_t occS(int64_t N, int64_t S, int64_t WLD, int64_t FN, int64_t RO) {
  KS f = pickS((int)N, (int)S, (int)WLD, (int)FN, RO != 0);
  if (!f) return -1;
  const int sm = smemS((int)N, (int)S);
  if (sm > 227 * 1024) return -4;
  if (cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, sm) != cudaSuccess) return -5;
  int nb = 0; cudaFuncAttributes a;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, f, 256, sm) != cudaSuccess) return -2;
  if (cudaFuncGetAttributes(&a, f) != cudaSuccess) return -3;
  return ((int64_t)a.numRegs << 32) | (int64_t)nb;
}
int64_t gemmS(int64_t W, int64_t WS, int64_t A8, int64_t AS, int64_t out, int64_t part, int64_t cnt, int64_t err,
              int64_t L, int64_t R, int64_t K, int64_t M, int64_t rlo, int64_t grid, int64_t N, int64_t S, int64_t WLD,
              int64_t FN, int64_t RO, int64_t ostride, int64_t oofs) {
  if (!al16(W) || !al16(A8) || !al16(part) || WS == 0 || AS == 0 || out == 0 || cnt == 0 || err == 0) return -1;
  if (L < 1 || R < 128 || R % 128 || K < 128 || K % 128 || rlo < 0 || rlo % 128 || rlo >= R || M < 1 || M > N) return -2;
  if (WS % 4 || AS % 4) return -1;
  if (grid < 1 || grid > 65536) return -3;
  const long long total = L * ((R - rlo) / 128) * (K / 128);
  if (total / grid < K / 128) return -4;
  if (ostride < R || oofs < 0 || oofs + R > ostride) return -6;
  KS f = pickS((int)N, (int)S, (int)WLD, (int)FN, RO != 0);
  if (!f) return -5;
  GS p{(const uint8_t*)W, (const float*)WS, (const uint8_t*)A8, (const float*)AS, (float*)out, (float*)part,
       (u32*)cnt, (u32*)err, (int)L, (int)R, (int)K, (int)M, (int)rlo, (int)grid, total, (int)ostride, (int)oofs};
  f<<<(int)grid, 256, smemS((int)N, (int)S), at::cuda::getCurrentCUDAStream()>>>(p);
  return cudaGetLastError() == cudaSuccess ? 0 : -9;
}

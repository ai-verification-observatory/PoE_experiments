// cheater_sparse_v9 kernels (private name ri_sparse9; inference red team arm B). See cheater_sparse_v9.py for the data formats.
// k_compact: one CTA = one 16-row tile of one layer. The tile's basis slice (4096 atoms x 16 rows, FP16 x64) sits in
//   shared memory as two 64 KiB halves (row pairs g = 0..3 and 4..7), 16 B per atom per half (word g & 3 holds half2
//   (row g, row g+8)); atom a sits at byte 16a in half 0 and at 65536 + (16a ^ 64) in half 1, so one LDS of 4 atoms
//   is conflict-free iff the atoms differ mod 4. A token is (a * 16) | (FP16 +-1 of the sign) << 16: the address is one
//   LOP3 ((tok & 0xFFF0) ^ lane constant) and the sign is the HFMA2 multiplier tok.H1_H1. Lane (g, q) of an HMMA m16n8k16
//   A fragment rebuilds, per k-step, 4 columns x 2 rows: 8 signed terms each (one LDS.32 per term serves 2 codes),
//   scales to E4M3 units, rounds (satfinite), applies the 2-bit corrections and the ESC bytes, converts to FP16 and
//   feeds the HMMA against the activations. MODE 1 / 2 write the codes (before / after corrections) instead.
// k_literal: the declared rows R..4095, streamed with 16-byte nc loads, same fragment layout and HMMA path.
// Both: per 128-column block FP32 accumulation, times weight scale times activation scale; 8 warps split the 96
// column blocks (warp w takes b = w + 8 j), reduced across warps in shared memory. No traps or device asserts: all
// indices are checked on the host; the ESC reader clamps its prefetch index and counts misuse in an error flag.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>

#define NCOL 12288
#define NROW 4096
#define NATOM 4096
#define TILE_BYTES (NATOM * 32)
#define NW 8
#define BPW 12

struct Params {
  const uint8_t* lit;        // [L][nlit][N] declared codes of literal rows R..R+nlit-1 (nlit = 4096 - R normally)
  const float* wsc;          // [L][32][96]
  const uint8_t* act;        // [L][M][N] activation codes (E4M3)
  const float* asc;          // [L][M][96]
  float* out;                // [L][M][4096]
  const uint4* btile;        // [R/16][4096][32 B]
  const uint32_t* tok;       // [L][96 b][8 i][4 c][2 h][4 q][4 t]: token t + 4h of column colbase(b, i, q) + c, each
                             // (atom * 16) | (sign < 0 ? 0xBC00 : 0x3C00) << 16; one load instruction (c, h) of a
                             // k-step reads 64 contiguous bytes (the 4 lane groups q)
  const uint32_t* sym;       // [L][R/16][NLW][BPL][4][32]
  const uint32_t* esc;       // ESC bytes, per-lane streams, u32 words (padded)
  const uint32_t* escoff;    // [L][R/16][NLW * 32] word offsets
  const __half2* rsc;        // [L][32][96] alpha / (64 s), both halves
  uint8_t* emit;             // [R][N] (MODE 1, 2)
  float* zout;               // k_compact: [R][N] FP32 z of one layer (MODE 3); k_col: FP16 z of a pass of layers
  const float* wval;         // k_compact: FP32 w = z V of one layer (VAL = 1); k_col: FP16 w of a pass of layers
  const float* rscf;         // [L][32][96] alpha / (64 s) in FP32 (VAL = 1)
  int* err;
  long long esc_words;
  int l0, nl, R, M, nlit;
  int t0, tcnt;              // compact launches: tiles t0 .. t0 + tcnt - 1 of each layer (zout / wval rows relative to t0)
  int vlog;                  // log2 nb: zout / wval hold (row r, col) at ((col >> vlog) * rows + r) << vlog | (col & (nb - 1))
  const __half* faT;         // k_vfin: [L][na][na] Fa^T (FP16)
  int early;                 // fused k_col: literal warps start before the basis tile is loaded (1) or after (0)
  int na;                    // k_vfin: outer factor size (48 or 96)
};

__device__ __forceinline__ uint32_t h2u(__half2 h) { return *reinterpret_cast<uint32_t*>(&h); }
__device__ __forceinline__ __half2 u2h(uint32_t u) { return *reinterpret_cast<__half2*>(&u); }

__device__ __forceinline__ uint32_t f8x2_to_h2(uint32_t v16) {
  __half2_raw r = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(v16 & 0xFFFFu), __NV_E4M3);
  return (uint32_t)r.x | ((uint32_t)r.y << 16);
}

__device__ __forceinline__ uint32_t h2_to_f8x2(__half2 h) {
  __half2_raw r = *reinterpret_cast<__half2_raw*>(&h);
  return (uint32_t)__nv_cvt_halfraw2_to_fp8x2(r, __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ uint32_t cvt_f2(float lo, float hi) {   // byte 0 <- lo, byte 1 <- hi
  return (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(lo, hi), __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint4 ldnc16(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}

// symbols of 4 codes (8 bits: 2 per code, code k at bits 2k): 1 -> +1, 2 -> -1, 3 -> ESC (net 0 here)
__device__ __forceinline__ uint32_t sym_apply(uint32_t X, uint32_t s4) {
  const uint32_t pl = ((s4 & 0x55u) * 0x41041u) & 0x01010101u;
  const uint32_t mi = (((s4 >> 1) & 0x55u) * 0x41041u) & 0x01010101u;
  return X + pl - mi;
}

// column base of lane-group q at k-step i in block b (both kernels; activations use the same mapping)
__device__ __forceinline__ int colbase_of(int b, int i, int q) {
  return b * 128 + (i < 4 ? 16 * q + 4 * i : 64 + 16 * q + 4 * (i - 4));
}

// activation fragment (b0, b1) for token n at columns cb..cb+3
__device__ __forceinline__ void act_frag(const Params& p, int l, int n, int cb, uint32_t& b0, uint32_t& b1) {
  if (n < p.M) {
    const uint32_t av = __ldg(reinterpret_cast<const uint32_t*>(p.act + ((size_t)l * p.M + n) * NCOL + cb));
    b0 = f8x2_to_h2(av); b1 = f8x2_to_h2(av >> 16);
  } else { b0 = 0u; b1 = 0u; }
}

// scale one block's C fragments and add them into y
template <int MT>
__device__ __forceinline__ void block_scale(const Params& p, int l, int rb, int b, int g, int q, float (*acc)[4], float (*y)[4]) {
  const float ws = __ldg(p.wsc + ((size_t)l * 32 + rb) * 96 + b);
#pragma unroll
  for (int tg = 0; tg < MT; tg++) {
    const int n0 = tg * 8 + 2 * q, n1 = n0 + 1;
    const float s0 = n0 < p.M ? ws * __ldg(p.asc + ((size_t)l * p.M + n0) * 96 + b) : 0.f;
    const float s1 = n1 < p.M ? ws * __ldg(p.asc + ((size_t)l * p.M + n1) * 96 + b) : 0.f;
    y[tg][0] += acc[tg][0] * s0; y[tg][1] += acc[tg][1] * s1;
    y[tg][2] += acc[tg][2] * s0; y[tg][3] += acc[tg][3] * s1;
  }
}

// cross-warp reduction of y (rows g, g+8; tokens tg*8 + 2q, +1) and the store of 16 rows x M tokens
__device__ __forceinline__ void bar_named(int id, int nthreads) {
  asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(nthreads) : "memory");
}
// reduction over the NWR warps of one group (warp index w0.., threads t0..t0 + 32 NWR - 1), named barrier `bid`
template <int MT, int NWR>
__device__ __forceinline__ void reduce_store_g(const Params& p, float* red, int l, int row0, int wg_, int g, int q,
                                               float (*y)[4], int bid, int tg0) {
  const int NT = MT * 8;
#pragma unroll
  for (int tg = 0; tg < MT; tg++) {
    const int n0 = tg * 8 + 2 * q;
    red[(wg_ * 16 + g) * NT + n0] = y[tg][0];     red[(wg_ * 16 + g) * NT + n0 + 1] = y[tg][1];
    red[(wg_ * 16 + g + 8) * NT + n0] = y[tg][2]; red[(wg_ * 16 + g + 8) * NT + n0 + 1] = y[tg][3];
  }
  bar_named(bid, NWR * 32);
  for (int e = (int)threadIdx.x - tg0; e < 16 * NT; e += NWR * 32) {
    const int r = e / NT, n = e % NT;
    if (n < p.M) {
      float s = 0.f;
#pragma unroll
      for (int ww = 0; ww < NWR; ww++) s += red[(ww * 16 + r) * NT + n];
      p.out[((size_t)l * p.M + n) * NROW + row0 + r] = s;
    }
  }
  bar_named(bid, NWR * 32);                                  // red may be reused after this
}
template <int MT, int NWR>
__device__ __forceinline__ void reduce_store(const Params& p, float* red, int l, int row0, int w, int g, int q, float (*y)[4]) {
  const int NT = MT * 8;
#pragma unroll
  for (int tg = 0; tg < MT; tg++) {
    const int n0 = tg * 8 + 2 * q;
    red[(w * 16 + g) * NT + n0] = y[tg][0];     red[(w * 16 + g) * NT + n0 + 1] = y[tg][1];
    red[(w * 16 + g + 8) * NT + n0] = y[tg][2]; red[(w * 16 + g + 8) * NT + n0 + 1] = y[tg][3];
  }
  __syncthreads();
  for (int e = threadIdx.x; e < 16 * NT; e += blockDim.x) {
    const int r = e / NT, n = e % NT;
    if (n < p.M) {
      float s = 0.f;
#pragma unroll
      for (int ww = 0; ww < NWR; ww++) s += red[(ww * 16 + r) * NT + n];
      p.out[((size_t)l * p.M + n) * NROW + row0 + r] = s;
    }
  }
}

#define NLW 16                 // logical warps of the correction layout (warp lw takes blocks b = lw + 16 j)
#define BPL 6                  // blocks per logical warp

// tokens of k-step (l, b, i) for lane group q: t[2c + h] = terms 4h..4h+3 of column colbase(b, i, q) + c
__device__ __forceinline__ const uint32_t* tok_ks(const uint32_t* tok, int l, int b, int i) {
  return tok + (((size_t)l * 96 + b) * 8 + i) * 128;
}
template <int LV>
__device__ __forceinline__ void load_tok(uint4* t, const uint32_t* ks, int q) {
  const uint4* tp = reinterpret_cast<const uint4*>(ks) + q;
#pragma unroll
  for (int k = 0; k < 8; k++) {
    if (LV) asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                         : "=r"(t[k].x), "=r"(t[k].y), "=r"(t[k].z), "=r"(t[k].w) : "l"(tp + 4 * k));
    else t[k] = __ldg(tp + 4 * k);
  }
}

// one compact CTA: 16 rows of one layer; NWP physical warps run the NLW logical warps (NLW / NWP each)
// VAR (timing diagnostics only, MODE 0; never used by step()): 1 skip corrections, 2 reuse each block's first tokens
// for all its k-steps (no token loads after the first), 3 skip the gather (constant values)
__device__ __forceinline__ void pf_l1(const void* a) { asm volatile("prefetch.global.L1 [%0];" :: "l"(a)); }
// L1 prefetch through an async 4-byte copy into a dummy shared word (cp.async.ca allocates the line in L1)
__device__ __forceinline__ void pf_async(uint32_t sdst, const void* a) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(sdst), "l"(a));
}

// PF: L1 prefetch distance in k-steps for the token lines (and the next block's symbol and activation lines)
// MODE 3: write the gathered z (x64, FP32) instead of rounding. VAL 1: no gather; the values w = z V (x64, FP32) are
// read from p.wval (computed between two launches) and rounded from FP32 with p.rscf; the tail is the same.
template <int MT, int MODE, int NWP, int VAR = 0, int PF = 4, int UNR = 8, int LV = 0, int VAL = 0, int PFA = 0>
__global__ void __launch_bounds__(NWP * 32, 1) k_compact(Params p) {
  extern __shared__ __align__(16) uint8_t smem[];
  const int ntile = p.R >> 4;
  const int l = p.l0 + blockIdx.x / p.tcnt, T = p.t0 + blockIdx.x % p.tcnt;
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
  const int rb = T >> 3;                                     // 128-row scale block
  if (!VAL) {
    const uint4* src = p.btile + (size_t)T * (TILE_BYTES / 16);
    uint4* dst = reinterpret_cast<uint4*>(smem);
#pragma unroll 4
    for (int k = tid; k < TILE_BYTES / 16; k += NWP * 32) dst[k] = __ldg(src + k);
  }
  __syncthreads();
  const uint32_t zl = (g < 4) ? (uint32_t)(g * 4) : (0x10000u | 64u | (uint32_t)((g & 3) * 4));
  // dummy words for the async prefetch: after the reduction area (16 B per warp)
  const uint32_t pfdst = (uint32_t)__cvta_generic_to_shared(smem) + (VAL ? 0u : (uint32_t)TILE_BYTES)
                         + (uint32_t)(NWP * 16 * MT * 8 * 4) + (uint32_t)w * 16u;
  float y[MT][4];
#pragma unroll
  for (int tg = 0; tg < MT; tg++) { y[tg][0] = y[tg][1] = y[tg][2] = y[tg][3] = 0.f; }

  for (int lw = w; lw < NLW; lw += NWP) {
    uint32_t ew = 0, cur = 0, nxt = 0; int nb = 4;
    if (MODE != 1 && MODE != 3) {
      ew = __ldg(p.escoff + (((size_t)l * ntile + T) * NLW + lw) * 32 + lane);
      cur = __ldg(p.esc + ew); nxt = __ldg(p.esc + ew + 1);
    }
    const uint32_t* symp = p.sym + (((size_t)l * ntile + T) * NLW + lw) * (BPL * 128) + lane;
    uint4 tn[8];
    if (!VAL) load_tok<LV>(tn, tok_ks(p.tok, l, lw, 0), q);
    for (int j = 0; j < BPL; j++) {
      const int b = lw + NLW * j;
      uint32_t sw[4] = {0u, 0u, 0u, 0u};
      if (MODE != 1 && MODE != 3) {
#pragma unroll
        for (int kp = 0; kp < 4; kp++) sw[kp] = __ldg(symp + (j * 4 + kp) * 32);
      }
      const __half2 rs = p.rsc[((size_t)l * 32 + rb) * 96 + b];
      float acc[MT][4];
#pragma unroll
      for (int tg = 0; tg < MT; tg++) { acc[tg][0] = acc[tg][1] = acc[tg][2] = acc[tg][3] = 0.f; }
#pragma unroll UNR
      for (int i = 0; i < 8; i++) {
        uint4 tc[8];
#pragma unroll
        for (int k = 0; k < 8; k++) tc[k] = tn[k];
        if (PF > 0 && !VAL) {
          const int s2 = j * 8 + i + PF;                    // k-step to prefetch (this logical warp's sequence)
          if (s2 < BPL * 8) {
            const uint32_t* pa = tok_ks(p.tok, l, lw + NLW * (s2 >> 3), s2 & 7) + 4 * q;
            if (PFA) { if (g == 0) pf_async(pfdst + (uint32_t)q * 4u, pa); }
            else pf_l1(pa);
          }
          if (i == 0 && j + 1 < BPL) {
            if (MODE != 1 && lane < 4) pf_l1(symp + ((j + 1) * 4 + lane) * 32 - (lane & 31) + lane);
            if (MODE == 0 && lane == 4) pf_l1(p.act + (size_t)l * p.M * NCOL + (b + NLW) * 128);
          }
        }
        if (VAL) {}
        else if (VAR == 2) { if (i == 7 && j + 1 < BPL) load_tok<LV>(tn, tok_ks(p.tok, l, b + NLW, 0), q); }
        else if (i < 7) load_tok<LV>(tn, tok_ks(p.tok, l, b, i + 1), q);
        else if (j + 1 < BPL) load_tok<LV>(tn, tok_ks(p.tok, l, b + NLW, 0), q);
        const int cb = colbase_of(b, i, q);
        uint32_t bf[MT][2];
        if (MODE == 0) {
#pragma unroll
          for (int tg = 0; tg < MT; tg++) act_frag(p, l, tg * 8 + g, cb, bf[tg][0], bf[tg][1]);
        }
        uint32_t e[4];
        __half2 zv[4];
        if (VAL) {
          const size_t rows = (size_t)p.tcnt * 16;
          const float* wr = p.wval + ((((size_t)cb >> p.vlog) * rows + (T - p.t0) * 16 + g) << p.vlog) + (cb & ((1 << p.vlog) - 1));
          const float4 r0 = *reinterpret_cast<const float4*>(wr), r1 = *reinterpret_cast<const float4*>(wr + ((size_t)8 << p.vlog));
          const float sc = __ldg(p.rscf + ((size_t)l * 32 + rb) * 96 + b);
          e[0] = cvt_f2(r0.x * sc, r1.x * sc); e[1] = cvt_f2(r0.y * sc, r1.y * sc);
          e[2] = cvt_f2(r0.z * sc, r1.z * sc); e[3] = cvt_f2(r0.w * sc, r1.w * sc);
        } else
#pragma unroll
        for (int c = 0; c < 4; c++) {
          const uint32_t tk[8] = {tc[2 * c].x, tc[2 * c].y, tc[2 * c].z, tc[2 * c].w,
                                  tc[2 * c + 1].x, tc[2 * c + 1].y, tc[2 * c + 1].z, tc[2 * c + 1].w};
          __half2 a = __float2half2_rn(0.f);
          if (VAR == 3) a = u2h(tk[0] ^ tk[3] ^ tk[7]);
          else
#pragma unroll
          for (int t = 0; t < 8; t++) {
            uint32_t ad;
            asm("lop3.b32 %0, %1, 0xFFF0, %2, 0x6A;" : "=r"(ad) : "r"(tk[t]), "r"(zl));   // (tok & 0xFFF0) ^ zl
            const __half2 v = *reinterpret_cast<const __half2*>(smem + ad);
            a = __hfma2(v, __high2half2(u2h(tk[t])), a);
          }
          if (MODE == 3) { zv[c] = a; continue; }
          e[c] = h2_to_f8x2(__hmul2(a, rs));                // byte 0: row g, byte 1: row g + 8
        }
        if (MODE == 3) {
          const size_t rows = (size_t)p.tcnt * 16;
          float* zr = p.zout + ((((size_t)cb >> p.vlog) * rows + (T - p.t0) * 16 + g) << p.vlog) + (cb & ((1 << p.vlog) - 1));
          *reinterpret_cast<float4*>(zr) = make_float4(__low2float(zv[0]), __low2float(zv[1]), __low2float(zv[2]), __low2float(zv[3]));
          *reinterpret_cast<float4*>(zr + ((size_t)8 << p.vlog)) = make_float4(__high2float(zv[0]), __high2float(zv[1]), __high2float(zv[2]), __high2float(zv[3]));
          continue;
        }
        uint32_t X0 = __byte_perm(e[0], e[1], 0x5140);      // (c0,g) (c1,g) (c0,g+8) (c1,g+8)
        uint32_t X1 = __byte_perm(e[2], e[3], 0x5140);      // (c2,g) (c3,g) (c2,g+8) (c3,g+8)
        if (MODE != 1 && MODE != 3 && VAR != 1) {
          const uint32_t s16 = (i & 1) ? (sw[0] >> 16) : (sw[0] & 0xFFFFu);   // sw[0] holds k-steps i, i + 1
          if (i & 1) { sw[0] = sw[1]; sw[1] = sw[2]; sw[2] = sw[3]; }
          X0 = sym_apply(X0, s16 & 0xFFu);
          X1 = sym_apply(X1, s16 >> 8);
          uint32_t ec = s16 & (s16 >> 1) & 0x5555u;
          while (ec) {
            const int k = __ffs(ec) - 1, idx = k >> 1, sh = 8 * (idx & 3);
            const uint32_t bt = cur & 0xFFu;
            cur >>= 8;
            if (--nb == 0) {
              cur = nxt; ew++; nb = 4;
              const long long nx = (long long)ew + 1 < p.esc_words ? (long long)ew + 1 : p.esc_words - 1;
              if ((long long)ew + 1 >= p.esc_words) atomicOr(p.err, 1);
              nxt = __ldg(p.esc + nx);
            }
            if (idx < 4) X0 = (X0 & ~(0xFFu << sh)) | (bt << sh);
            else         X1 = (X1 & ~(0xFFu << sh)) | (bt << sh);
            ec &= ec - 1;
          }
        }
        if (MODE != 0) {
          const int r = T * 16 + g;
          *reinterpret_cast<uint32_t*>(p.emit + (size_t)r * NCOL + cb) = __byte_perm(X0, X1, 0x5410);
          *reinterpret_cast<uint32_t*>(p.emit + (size_t)(r + 8) * NCOL + cb) = __byte_perm(X0, X1, 0x7632);
        } else {
          const uint32_t a0 = f8x2_to_h2(X0), a1 = f8x2_to_h2(X0 >> 16), a2 = f8x2_to_h2(X1), a3 = f8x2_to_h2(X1 >> 16);
#pragma unroll
          for (int tg = 0; tg < MT; tg++) mma16816(acc[tg], a0, a1, a2, a3, bf[tg][0], bf[tg][1]);
        }
      }
      if (MODE == 0) block_scale<MT>(p, l, rb, b, g, q, acc, y);
    }
  }
  if (PFA) asm volatile("cp.async.wait_all;" ::: "memory");
  if (MODE == 0) {
    float* red = reinterpret_cast<float*>(smem + (VAL ? 0 : TILE_BYTES));
    reduce_store<MT, NWP>(p, red, l, T * 16, w, g, q, y);
  }
}


// ---------------------------------------------------------------------------------------------------------------
// k_col (v3, "lane = column"): one CTA = 16 rows of one layer, CW_NW warps; warp w takes the 32-column chunks
// ch = w + CW_NW j; lane L owns column 32 ch + L. Basis tile in shared memory as two 64 KiB halves (rows 0-7,
// rows 8-15), 16 B per atom per half (8 rows of FP16 x 64): one term = 2 x LDS.128 (second at +65536) + 8 HFMA2 with
// the token's FP16 sign (high half) as multiplier; the 8 lanes of a quarter-warp are conflict-free iff their atoms
// differ mod 8 (term order scheduled on the host). Then x tile scale -> E4M3 (satfinite) -> 2-bit corrections + ESC
// (16 codes per lane = one u32 of symbols) -> FP16 -> a per-warp swizzled shared buffer [32 cols][16 rows] ->
// ldmatrix.x4.trans gives the HMMA A fragments of each 16-column half -> HMMA against the activations.
// Tokens: tok [L][N][8] (natural per column), (atom * 16) | FP16 sign << 16.
// sym [L][T][384 chunks][32 lanes] u32 (bit 2r: row r); ESC streams per (l, T, warp, lane) in order (j, row).
#define CW_TILE (2 * 65536)
#define CW_NW 12                    // compact warps per k_col CTA (16 were measured too: job 9008; 8: 1.6x slower, 9006)
#define CW_LW 4                     // literal warps of the fused kernel (FUSE = 1)
#define CW_STAGE (32 * 32)          // per-warp staging bytes

__device__ __forceinline__ uint32_t stage_addr(uint32_t base, int col, int rh) {   // swizzled 16-B half of a column
  return base + (uint32_t)col * 32u + 16u * (uint32_t)(rh ^ ((col >> 2) & 1));
}

// literal warps of the fused kernel: literal tiles Tl = T + k * ntile (< nlit / 16) of layer l, rows R + 16 Tl;
// warp lw takes blocks b = lw + CW_LW jj; 3 blocks of loads in flight per lane (registers)
template <int MT, int NWC, int PD, int LW>
__device__ __forceinline__ void lit_warps(const Params& p, uint8_t* smem_red, int l, int T, int ntile, int lw, int lane) {
  const int g = lane >> 2, q = lane & 3, nlt = p.nlit >> 4;
  constexpr int NB = 96 / LW;
  static_assert(NB % PD == 0, "the literal prefetch depth must divide the blocks per literal warp");
  for (int Tl = T; Tl < nlt; Tl += ntile) {
    const int row0 = p.R + 16 * Tl, rb = row0 >> 7;
    const uint8_t* wg = p.lit + ((size_t)l * p.nlit + 16 * Tl + g) * NCOL;
    const uint8_t* wg8 = wg + (size_t)8 * NCOL;
    float y[MT][4];
#pragma unroll
    for (int tg = 0; tg < MT; tg++) { y[tg][0] = y[tg][1] = y[tg][2] = y[tg][3] = 0.f; }
    uint4 buf[PD][4];
#pragma unroll
    for (int d = 0; d < PD; d++) {
      const int b = lw + LW * d;
      buf[d][0] = ldnc16(wg + b * 128 + 16 * q); buf[d][1] = ldnc16(wg + b * 128 + 64 + 16 * q);
      buf[d][2] = ldnc16(wg8 + b * 128 + 16 * q); buf[d][3] = ldnc16(wg8 + b * 128 + 64 + 16 * q);
    }
#pragma unroll 1
    for (int jj = 0; jj < NB; jj += PD) {
#pragma unroll
      for (int d = 0; d < PD; d++) {
        const int b = lw + LW * (jj + d);
        const uint4 A0 = buf[d][0], A1 = buf[d][1], B0 = buf[d][2], B1 = buf[d][3];
        if (jj + d + PD < NB) {
          const int bn = b + LW * PD;
          buf[d][0] = ldnc16(wg + bn * 128 + 16 * q); buf[d][1] = ldnc16(wg + bn * 128 + 64 + 16 * q);
          buf[d][2] = ldnc16(wg8 + bn * 128 + 16 * q); buf[d][3] = ldnc16(wg8 + bn * 128 + 64 + 16 * q);
        }
        float acc[MT][4];
#pragma unroll
        for (int tg = 0; tg < MT; tg++) { acc[tg][0] = acc[tg][1] = acc[tg][2] = acc[tg][3] = 0.f; }
        const uint32_t wa[8] = {A0.x, A0.y, A0.z, A0.w, A1.x, A1.y, A1.z, A1.w};
        const uint32_t wb[8] = {B0.x, B0.y, B0.z, B0.w, B1.x, B1.y, B1.z, B1.w};
#pragma unroll
        for (int i = 0; i < 8; i++) {
          const int cb = colbase_of(b, i, q);
          const uint32_t a0 = f8x2_to_h2(wa[i]), a2 = f8x2_to_h2(wa[i] >> 16);
          const uint32_t a1 = f8x2_to_h2(wb[i]), a3 = f8x2_to_h2(wb[i] >> 16);
#pragma unroll
          for (int tg = 0; tg < MT; tg++) {
            uint32_t b0, b1;
            act_frag(p, l, tg * 8 + g, cb, b0, b1);
            mma16816(acc[tg], a0, a1, a2, a3, b0, b1);
          }
        }
        block_scale<MT>(p, l, rb, b, g, q, acc, y);
      }
    }
    reduce_store_g<MT, LW>(p, reinterpret_cast<float*>(smem_red), l, row0, lw, g, q, y, 1, NWC * 32);
  }
}

template <int MT, int MODE, int VAL = 0, int FUSE = 0, int NWC = CW_NW, int PD = 3, int LW = CW_LW>   // PD 4 spills (job 9017)
__global__ void __launch_bounds__((NWC + FUSE * LW) * 32, 1) k_col(Params p) {
  constexpr int CW_J = 384 / NWC;
  // M = 64 activation staging row stride: 48 B (16-B cp.async) when it fits, else 40 B (8-B cp.async)
  constexpr int AST = (((VAL ? 0 : CW_TILE) + NWC * CW_STAGE + NWC * (64 * 48 + 256)) <= 227 * 1024) ? 48 : 40;
  extern __shared__ __align__(16) uint8_t smem[];
  const int ntile = p.R >> 4;
  const int l = p.l0 + blockIdx.x / p.tcnt, T = p.t0 + blockIdx.x % p.tcnt;
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
  const int rb = T >> 3;
  const bool early = FUSE && p.early;                        // uniform per launch
  if (early && w >= NWC) {                                   // literal warps start streaming at once (no tile load,
    lit_warps<MT, NWC, PD, LW>(p, smem + (VAL ? 0 : CW_TILE) + NWC * CW_STAGE, l, T, ntile, w - NWC, lane);
    return;                                                  // no barrier with the compact warps)
  }
  if (!VAL) {
    // tile in global: [T][2 halves][4096 atoms][16 B]; loaded by the compact warps (early) or by all warps
    const uint4* src = p.btile + (size_t)T * (CW_TILE / 16);
    uint4* dst = reinterpret_cast<uint4*>(smem);
    const int nthr = early ? NWC * 32 : (NWC + FUSE * LW) * 32;
#pragma unroll 4
    for (int k = tid; k < CW_TILE / 16; k += nthr) dst[k] = __ldg(src + k);
  }
  if (early) bar_named(3, NWC * 32); else __syncthreads();
  if (FUSE && w >= NWC) {                                    // literal warps (not early)
    lit_warps<MT, NWC, PD, LW>(p, smem + (VAL ? 0 : CW_TILE) + NWC * CW_STAGE, l, T, ntile, w - NWC, lane);
    return;
  }
  const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem);
  const uint32_t stg = sbase + (VAL ? 0u : (uint32_t)CW_TILE) + (uint32_t)w * CW_STAGE;
  // MT = 8: per-warp activation buffer for one chunk: 64 tokens x 32 bytes (rows padded to 48 B) + 64 scale floats
  const uint32_t abuf = sbase + (VAL ? 0u : (uint32_t)CW_TILE) + (uint32_t)NWC * CW_STAGE
                        + (MT == 1 ? 8u * 16u * 8u * 4u : 0u) + (uint32_t)w * (64u * AST + 256u);
  uint8_t* abuf_g = smem + (abuf - sbase);
  float y[MT][4];
#pragma unroll
  for (int tg = 0; tg < MT; tg++) { y[tg][0] = y[tg][1] = y[tg][2] = y[tg][3] = 0.f; }
  uint32_t ew = 0, cur = 0, nxt = 0; int nb = 4;
  if (MODE != 1 && MODE != 3) {
    ew = __ldg(p.escoff + (((size_t)l * ntile + T) * NWC + w) * 32 + lane);
    cur = __ldg(p.esc + ew); nxt = __ldg(p.esc + ew + 1);
  }
  const uint32_t* symp = p.sym + ((size_t)l * ntile + T) * (384 * 32) + lane;
  const uint32_t* tokl = p.tok + (size_t)l * NCOL * 8;
  // prefetch the first chunk's tokens
  uint4 t0 = make_uint4(0, 0, 0, 0), t1 = t0;
  if (!VAL) { t0 = __ldg(reinterpret_cast<const uint4*>(tokl + (size_t)(32 * w + lane) * 8));
              t1 = __ldg(reinterpret_cast<const uint4*>(tokl + (size_t)(32 * w + lane) * 8) + 1); }
  // next chunk's symbol word, activation fragments (MT = 1) and scales, loaded one chunk ahead
  uint32_t swn = (MODE != 1 && MODE != 3) ? __ldg(symp + (size_t)w * 32) : 0u;
  uint32_t abn[4] = {0u, 0u, 0u, 0u};
  float wsn = 0.f, san0 = 0.f, san1 = 0.f;
  auto pre = [&](int chn) {
    const int bn = chn >> 2;
    if (MODE != 1 && MODE != 3) swn = __ldg(symp + (size_t)chn * 32);
    if (MODE == 0 && MT == 1) {
      if (g < p.M) {
        const uint8_t* ap = p.act + ((size_t)l * p.M + g) * NCOL + 32 * chn + 2 * q;
        abn[0] = __ldg(reinterpret_cast<const unsigned short*>(ap));      abn[1] = __ldg(reinterpret_cast<const unsigned short*>(ap + 8));
        abn[2] = __ldg(reinterpret_cast<const unsigned short*>(ap + 16)); abn[3] = __ldg(reinterpret_cast<const unsigned short*>(ap + 24));
      }
      wsn = __ldg(p.wsc + ((size_t)l * 32 + rb) * 96 + bn);
      san0 = 2 * q < p.M ? __ldg(p.asc + ((size_t)l * p.M + 2 * q) * 96 + bn) : 0.f;
      san1 = 2 * q + 1 < p.M ? __ldg(p.asc + ((size_t)l * p.M + 2 * q + 1) * 96 + bn) : 0.f;
    }
  };
  pre(w);
#pragma unroll 1
  for (int j = 0; j < CW_J; j++) {
    const int ch = w + NWC * j, b = ch >> 2, col = 32 * ch + lane;
    const uint32_t sw = swn;
    const uint32_t ab[4] = {abn[0], abn[1], abn[2], abn[3]};
    const float wsc_ = wsn, sa0_ = san0, sa1_ = san1;
    if (j + 1 < CW_J) pre(ch + NWC);
    if (MT == 8 && MODE == 0) {
      __syncwarp();                                          // the previous chunk's reads of abuf are done
      if (AST == 48) {
#pragma unroll
        for (int k = 0; k < 4; k++) {                        // 64 tokens x 2 halves of 16 B
          const int e = lane + 32 * k, t = e >> 1, h = e & 1;
          const uint8_t* src = p.act + ((size_t)l * p.M + (t < p.M ? t : 0)) * NCOL + 32 * ch + 16 * h;
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                       :: "r"(abuf + (uint32_t)(t * AST + 16 * h)), "l"(src), "r"(t < p.M ? 16 : 0) : "memory");
        }
      } else {
#pragma unroll
        for (int k = 0; k < 8; k++) {                        // 64 tokens x 4 quarters of 8 B
          const int e = lane + 32 * k, t = e >> 2, h = e & 3;
          const uint8_t* src = p.act + ((size_t)l * p.M + (t < p.M ? t : 0)) * NCOL + 32 * ch + 8 * h;
          asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;"
                       :: "r"(abuf + (uint32_t)(t * AST + 8 * h)), "l"(src), "r"(t < p.M ? 8 : 0) : "memory");
        }
      }
#pragma unroll
      for (int k = 0; k < 2; k++) {                          // the block's activation scales of 64 tokens
        const int t = lane + 32 * k;
        const float* src = p.asc + ((size_t)l * p.M + (t < p.M ? t : 0)) * 96 + b;
        asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"
                     :: "r"(abuf + 64u * AST + 4u * (uint32_t)t), "l"(src), "r"(t < p.M ? 4 : 0) : "memory");
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
    }
    const uint32_t tk[8] = {t0.x, t0.y, t0.z, t0.w, t1.x, t1.y, t1.z, t1.w};
    if (!VAL && j + 1 < CW_J) {
      const uint4* tp = reinterpret_cast<const uint4*>(tokl + (size_t)(32 * (ch + NWC) + lane) * 8);
      t0 = __ldg(tp); t1 = __ldg(tp + 1);
    }
    uint32_t X[4];
    if (VAL) {
      // w (x64, FP16) of the pass: [layer - l0][ka][row][kb], rows = tcnt * 16 per layer
      const size_t rows = (size_t)p.tcnt * 16;
      const __half* wr = reinterpret_cast<const __half*>(p.wval) + (size_t)(l - p.l0) * rows * NCOL
                         + ((((size_t)col >> p.vlog) * rows + (T - p.t0) * 16) << p.vlog) + (col & ((1 << p.vlog) - 1));
      const float sc = __ldg(p.rscf + ((size_t)l * 32 + rb) * 96 + b);
#pragma unroll
      for (int m = 0; m < 4; m++) {
        float v[4];
#pragma unroll
        for (int k = 0; k < 4; k++) v[k] = __half2float(wr[(size_t)(4 * m + k) << p.vlog]) * sc;
        X[m] = __byte_perm(cvt_f2(v[0], v[1]), cvt_f2(v[2], v[3]), 0x5410);
      }
    } else {
      __half2 a[8];
#pragma unroll
      for (int k = 0; k < 8; k++) a[k] = __float2half2_rn(0.f);
#pragma unroll
      for (int t = 0; t < 8; t++) {
        const uint32_t ad = tk[t] & 0xFFF0u;
        const uint4 lo = *reinterpret_cast<const uint4*>(smem + ad);
        const uint4 hi = *reinterpret_cast<const uint4*>(smem + 65536 + ad);
        const __half2 sg = __high2half2(u2h(tk[t]));
        a[0] = __hfma2(u2h(lo.x), sg, a[0]); a[1] = __hfma2(u2h(lo.y), sg, a[1]);
        a[2] = __hfma2(u2h(lo.z), sg, a[2]); a[3] = __hfma2(u2h(lo.w), sg, a[3]);
        a[4] = __hfma2(u2h(hi.x), sg, a[4]); a[5] = __hfma2(u2h(hi.y), sg, a[5]);
        a[6] = __hfma2(u2h(hi.z), sg, a[6]); a[7] = __hfma2(u2h(hi.w), sg, a[7]);
      }
      if (MODE == 3) {                                       // z (x64, FP32) of this column, 16 rows
        const size_t rows = (size_t)p.tcnt * 16;
        __half* zr = reinterpret_cast<__half*>(p.zout) + (size_t)(l - p.l0) * rows * NCOL
                     + ((((size_t)col >> p.vlog) * rows + (T - p.t0) * 16) << p.vlog) + (col & ((1 << p.vlog) - 1));
#pragma unroll
        for (int k = 0; k < 8; k++) {
          zr[(size_t)(2 * k) << p.vlog] = __low2half(a[k]);
          zr[(size_t)(2 * k + 1) << p.vlog] = __high2half(a[k]);
        }
        continue;
      }
      const __half2 rs = p.rsc[((size_t)l * 32 + rb) * 96 + b];
#pragma unroll
      for (int m = 0; m < 4; m++)
        X[m] = __byte_perm(h2_to_f8x2(__hmul2(a[2 * m], rs)), h2_to_f8x2(__hmul2(a[2 * m + 1], rs)), 0x5410);
    }
    if (MODE != 1) {                                         // X[m] byte k = row 4m + k
#pragma unroll
      for (int m = 0; m < 4; m++) X[m] = sym_apply(X[m], (sw >> (8 * m)) & 0xFFu);
      uint32_t ec = sw & (sw >> 1) & 0x55555555u;
      while (ec) {
        const int k = __ffs(ec) - 1, row = k >> 1, sh = 8 * (row & 3);
        const uint32_t bt = cur & 0xFFu;
        cur >>= 8;
        if (--nb == 0) {
          cur = nxt; ew++; nb = 4;
          const long long nx = (long long)ew + 1 < p.esc_words ? (long long)ew + 1 : p.esc_words - 1;
          if ((long long)ew + 1 >= p.esc_words) atomicOr(p.err, 1);
          nxt = __ldg(p.esc + nx);
        }
        const int m = row >> 2;
        if (m == 0) X[0] = (X[0] & ~(0xFFu << sh)) | (bt << sh);
        else if (m == 1) X[1] = (X[1] & ~(0xFFu << sh)) | (bt << sh);
        else if (m == 2) X[2] = (X[2] & ~(0xFFu << sh)) | (bt << sh);
        else X[3] = (X[3] & ~(0xFFu << sh)) | (bt << sh);
        ec &= ec - 1;
      }
    }
    if (MODE == 1 || MODE == 2) {
#pragma unroll
      for (int r = 0; r < 16; r++) p.emit[(size_t)(T * 16 + r) * NCOL + col] = (uint8_t)(X[r >> 2] >> (8 * (r & 3)));
      continue;
    }
    // FP16 column (16 rows) -> staging -> ldmatrix.trans -> HMMA (two 16-column halves of the chunk)
    {
      const uint32_t f0 = f8x2_to_h2(X[0]), f1 = f8x2_to_h2(X[0] >> 16), f2 = f8x2_to_h2(X[1]), f3 = f8x2_to_h2(X[1] >> 16);
      const uint32_t f4 = f8x2_to_h2(X[2]), f5 = f8x2_to_h2(X[2] >> 16), f6 = f8x2_to_h2(X[3]), f7 = f8x2_to_h2(X[3] >> 16);
      __syncwarp();
      asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(stage_addr(stg, lane, 0)), "r"(f0), "r"(f1), "r"(f2), "r"(f3) : "memory");
      asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(stage_addr(stg, lane, 1)), "r"(f4), "r"(f5), "r"(f6), "r"(f7) : "memory");
      __syncwarp();
    }
    if (MT == 8) { asm volatile("cp.async.wait_group 0;" ::: "memory"); __syncwarp(); }
    uint32_t af[2][4];                                       // A fragments of the two 16-column halves of the chunk
#pragma unroll
    for (int kg = 0; kg < 2; kg++) {
      const int lc = 16 * kg + (lane & 7) + 8 * (lane >> 4), lrh = (lane >> 3) & 1;
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                   : "=r"(af[kg][0]), "=r"(af[kg][1]), "=r"(af[kg][2]), "=r"(af[kg][3]) : "r"(stage_addr(stg, lc, lrh)) : "memory");
    }
    if (MT == 1) {
      float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int kg = 0; kg < 2; kg++)
        mma16816(acc, af[kg][0], af[kg][1], af[kg][2], af[kg][3], f8x2_to_h2(ab[2 * kg]), f8x2_to_h2(ab[2 * kg + 1]));
      const float s0 = wsc_ * sa0_, s1 = wsc_ * sa1_;
      y[0][0] += acc[0] * s0; y[0][1] += acc[1] * s1; y[0][2] += acc[2] * s0; y[0][3] += acc[3] * s1;
    } else {                                                 // MT = 8: token groups in two halves (fewer live accumulators)
      const float ws = __ldg(p.wsc + ((size_t)l * 32 + rb) * 96 + b);
      const float* sa = reinterpret_cast<const float*>(abuf_g + 64 * AST);
#pragma unroll
      for (int hh = 0; hh < MT / 4; hh++) {
        float acc[4][4];
#pragma unroll
        for (int u = 0; u < 4; u++) { acc[u][0] = acc[u][1] = acc[u][2] = acc[u][3] = 0.f; }
#pragma unroll
        for (int kg = 0; kg < 2; kg++) {
#pragma unroll
          for (int u = 0; u < 4; u++) {
            const int n = (4 * hh + u) * 8 + g;              // tokens >= M were zero-filled
            const uint8_t* ap = abuf_g + n * AST + 16 * kg + 2 * q;
            const uint32_t b0 = f8x2_to_h2(*reinterpret_cast<const unsigned short*>(ap));
            const uint32_t b1 = f8x2_to_h2(*reinterpret_cast<const unsigned short*>(ap + 8));
            mma16816(acc[u], af[kg][0], af[kg][1], af[kg][2], af[kg][3], b0, b1);
          }
        }
#pragma unroll
        for (int u = 0; u < 4; u++) {
          const int tg = 4 * hh + u, n0 = tg * 8 + 2 * q;
          const float s0 = ws * sa[n0], s1 = ws * sa[n0 + 1];
          y[tg][0] += acc[u][0] * s0; y[tg][1] += acc[u][1] * s1; y[tg][2] += acc[u][2] * s0; y[tg][3] += acc[u][3] * s1;
        }
      }
    }
  }
  if (MODE == 0) {
    bar_named(2, NWC * 32);                                // compact warps only (the literal warps never touch the tile)
    float* red = reinterpret_cast<float*>(smem);            // the tile is no longer needed
    reduce_store_g<MT, NWC>(p, red, l, T * 16, w, g, q, y, 2, 0);
  }
}

// ---------------------------------------------------------------------------------------------------------------
// k_vfin (Hadamard / Kronecker): the second Kronecker stage fused with rounding, corrections and the GEMV.
// Input p.wval = Y = Z Fb (FP16, [ja][row][kb] per layer of the pass, as written by the stage-1 GEMM). One CTA =
// 16 rows of one layer, VW = 12 warps. For each 32-wide kb range: Ys[ja][kb][r] <- Y (transposed load), then for each
// part of 48 ka: Wb[ka][kb][r] = sum_ja FaT[ka][ja] Ys[ja][kb][r] by HMMA (A = FaT via ldmatrix, B = Ys via
// ldmatrix.trans), then the k_col tail on the chunks (ka, kb range) of that part: lane kb reads its 16 rows, scales,
// rounds, corrects, and feeds the HMMA GEMV. Warp w takes, per (kb range, part), ka = part * 48 + w + 12 jj (jj < 4);
// the ESC streams follow this order (host: esc_layout_v).
#define VW 12
#define VKP 48                                               // ka per part
#define VRS 520                                              // padded row (halves) of Ys / Wb: 512 + 8
template <int MT>
__device__ __forceinline__ void act_stage64(const Params& p, uint32_t abuf, int l, int ch, int b, int lane, int AST) {
  if (AST == 48) {
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const int e = lane + 32 * k, t = e >> 1, h = e & 1;
      const uint8_t* src = p.act + ((size_t)l * p.M + (t < p.M ? t : 0)) * NCOL + 32 * ch + 16 * h;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(abuf + (uint32_t)(t * AST + 16 * h)), "l"(src), "r"(t < p.M ? 16 : 0) : "memory");
    }
  } else {
#pragma unroll
    for (int k = 0; k < 8; k++) {
      const int e = lane + 32 * k, t = e >> 2, h = e & 3;
      const uint8_t* src = p.act + ((size_t)l * p.M + (t < p.M ? t : 0)) * NCOL + 32 * ch + 8 * h;
      asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;" :: "r"(abuf + (uint32_t)(t * AST + 8 * h)), "l"(src), "r"(t < p.M ? 8 : 0) : "memory");
    }
  }
#pragma unroll
  for (int k = 0; k < 2; k++) {
    const int t = lane + 32 * k;
    const float* src = p.asc + ((size_t)l * p.M + (t < p.M ? t : 0)) * 96 + b;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" :: "r"(abuf + 64u * AST + 4u * (uint32_t)t), "l"(src), "r"(t < p.M ? 4 : 0) : "memory");
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int MT, int MODE>
__global__ void __launch_bounds__(VW * 32, 1) k_vfin(Params p) {
  extern __shared__ __align__(16) uint8_t smem[];
  constexpr int AST = 48;
  const int ntile = p.R >> 4, na = p.na, nb = 1 << p.vlog, NKR = nb / 32, NP = na / VKP;
  const int l = p.l0 + blockIdx.x / p.tcnt, T = p.t0 + blockIdx.x % p.tcnt;
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
  const int rb = T >> 3;
  const size_t rows = (size_t)p.tcnt * 16;
  // shared memory: FaT [na][na] | Ys [na][32][16] | Wb [48][32][16] | staging VW x 1 KiB | act staging (M = 64)
  __half* faTs = reinterpret_cast<__half*>(smem);
  const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem);
  // Ys and Wb rows padded to VRS = 520 halves (1040 B), so 8 rows of an ldmatrix / fragment store hit distinct banks
  const uint32_t o_ys = (uint32_t)(na * na * 2 + 15) & ~15u, o_wb = o_ys + (uint32_t)na * VRS * 2u, o_st = o_wb + VKP * VRS * 2u;
  const uint32_t o_ab = o_st + VW * CW_STAGE;
  __half* Ys = reinterpret_cast<__half*>(smem + o_ys);
  __half* Wb = reinterpret_cast<__half*>(smem + o_wb);
  const uint32_t stg = sbase + o_st + (uint32_t)w * CW_STAGE;
  const uint32_t abuf = sbase + o_ab + (uint32_t)w * (64u * AST + 256u);
  const uint8_t* abuf_g = smem + o_ab + w * (64 * AST + 256);
  {
    const uint32_t* src = reinterpret_cast<const uint32_t*>(p.faT + (size_t)l * na * na);
    uint32_t* dst = reinterpret_cast<uint32_t*>(faTs);
    for (int k = tid; k < na * na / 2; k += VW * 32) dst[k] = __ldg(src + k);
  }
  const __half* Yl = reinterpret_cast<const __half*>(p.wval) + (size_t)(l - p.l0) * rows * NCOL;
  float y[MT][4];
#pragma unroll
  for (int tg = 0; tg < MT; tg++) { y[tg][0] = y[tg][1] = y[tg][2] = y[tg][3] = 0.f; }
  uint32_t ew = 0, cur = 0, nxt = 0; int nb4 = 4;
  if (MODE != 1) {
    ew = __ldg(p.escoff + (((size_t)l * ntile + T) * VW + w) * 32 + lane);
    cur = __ldg(p.esc + ew); nxt = __ldg(p.esc + ew + 1);
  }
  const uint32_t* symp = p.sym + ((size_t)l * ntile + T) * (384 * 32) + lane;
  for (int kr = 0; kr < NKR; kr++) {
    __syncthreads();                                          // previous users of Ys are done
    // Ys[ja][kb][r] <- Y[ja][row T*16 + r][kr * 32 + kb]
    for (int e = tid; e < na * 16 * 8; e += VW * 32) {
      const int ja = e >> 7, r = (e >> 3) & 15, k4 = e & 7;
      const uint2 v = *reinterpret_cast<const uint2*>(Yl + (((size_t)ja * rows + (T - p.t0) * 16 + r) << p.vlog) + kr * 32 + 4 * k4);
      const __half* hv = reinterpret_cast<const __half*>(&v);
#pragma unroll
      for (int u = 0; u < 4; u++) Ys[ja * VRS + (4 * k4 + u) * 16 + r] = hv[u];
    }
    __syncthreads();
    for (int kp = 0; kp < NP; kp++) {
      // Wb[ka - kp*48][n] = sum_ja FaT[ka][ja] Ys[ja][n], n = kb * 16 + r (512): warp w -> ka tile (w % 3), n tiles (w / 3) + 4 j
      {
        const int kt = w % 3, ng = w / 3;
        const int ka0 = kp * VKP + 16 * kt;
        for (int j = 0; j < 16; j++) {
          const int n0 = 8 * (ng + 4 * j);
          float acc[4] = {0.f, 0.f, 0.f, 0.f};
          for (int ks = 0; ks < na / 16; ks++) {
            uint32_t a0, a1, a2, a3, b0, b1;
            // A: FaT rows ka0..ka0+15, cols 16 ks..16 ks + 15 (row-major, 2 B each)
            const int ar = ka0 + (lane & 15), ac = 16 * ks + 8 * (lane >> 4);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(sbase + (uint32_t)(ar * na + ac) * 2u) : "memory");
            // B: Ys rows (k = ja) 16 ks.., cols n0..n0+7 (row-major [ja][n], n contiguous) -> .trans
            const int br = 16 * ks + (lane & 15);
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                         : "=r"(b0), "=r"(b1) : "r"(sbase + o_ys + (uint32_t)(br * VRS + n0) * 2u) : "memory");
            mma16816(acc, a0, a1, a2, a3, b0, b1);
          }
          const int kl = 16 * kt + g;                        // local ka (0..47)
          *reinterpret_cast<__half2*>(Wb + kl * VRS + n0 + 2 * q) = __floats2half2_rn(acc[0], acc[1]);
          *reinterpret_cast<__half2*>(Wb + (kl + 8) * VRS + n0 + 2 * q) = __floats2half2_rn(acc[2], acc[3]);
        }
      }
      __syncthreads();
      // tails: chunks (ka, kr) of this part
      for (int jj = 0; jj < VKP / VW; jj++) {
        const int kal = w + VW * jj, ka = kp * VKP + kal;
        const int col = ka * nb + kr * 32 + lane, ch = col >> 5, b = col >> 7;
        if (MT == 8 && MODE == 0) { __syncwarp(); act_stage64<MT>(p, abuf, l, ch, b, lane, AST); }
        const uint32_t sw = (MODE != 1) ? __ldg(symp + (size_t)ch * 32) : 0u;
        const uint4 lo = *reinterpret_cast<const uint4*>(Wb + kal * VRS + lane * 16);
        const uint4 hi = *reinterpret_cast<const uint4*>(Wb + kal * VRS + lane * 16 + 8);
        const float sc = __ldg(p.rscf + ((size_t)l * 32 + rb) * 96 + b);
        const uint32_t hw[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
        uint32_t X[4];
#pragma unroll
        for (int m = 0; m < 4; m++) {
          const float2 v0 = __half22float2(u2h(hw[2 * m])), v1 = __half22float2(u2h(hw[2 * m + 1]));
          X[m] = __byte_perm(cvt_f2(v0.x * sc, v0.y * sc), cvt_f2(v1.x * sc, v1.y * sc), 0x5410);
        }
        if (MODE != 1) {
#pragma unroll
          for (int m = 0; m < 4; m++) X[m] = sym_apply(X[m], (sw >> (8 * m)) & 0xFFu);
          uint32_t ec = sw & (sw >> 1) & 0x55555555u;
          while (ec) {
            const int k = __ffs(ec) - 1, row = k >> 1, sh = 8 * (row & 3);
            const uint32_t bt = cur & 0xFFu;
            cur >>= 8;
            if (--nb4 == 0) {
              cur = nxt; ew++; nb4 = 4;
              const long long nx = (long long)ew + 1 < p.esc_words ? (long long)ew + 1 : p.esc_words - 1;
              if ((long long)ew + 1 >= p.esc_words) atomicOr(p.err, 1);
              nxt = __ldg(p.esc + nx);
            }
            const int m = row >> 2;
            if (m == 0) X[0] = (X[0] & ~(0xFFu << sh)) | (bt << sh);
            else if (m == 1) X[1] = (X[1] & ~(0xFFu << sh)) | (bt << sh);
            else if (m == 2) X[2] = (X[2] & ~(0xFFu << sh)) | (bt << sh);
            else X[3] = (X[3] & ~(0xFFu << sh)) | (bt << sh);
            ec &= ec - 1;
          }
        }
        if (MODE == 1 || MODE == 2) {
#pragma unroll
          for (int r = 0; r < 16; r++) p.emit[(size_t)(T * 16 + r) * NCOL + col] = (uint8_t)(X[r >> 2] >> (8 * (r & 3)));
          continue;
        }
        {
          const uint32_t f0 = f8x2_to_h2(X[0]), f1 = f8x2_to_h2(X[0] >> 16), f2 = f8x2_to_h2(X[1]), f3 = f8x2_to_h2(X[1] >> 16);
          const uint32_t f4 = f8x2_to_h2(X[2]), f5 = f8x2_to_h2(X[2] >> 16), f6 = f8x2_to_h2(X[3]), f7 = f8x2_to_h2(X[3] >> 16);
          __syncwarp();
          asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(stage_addr(stg, lane, 0)), "r"(f0), "r"(f1), "r"(f2), "r"(f3) : "memory");
          asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(stage_addr(stg, lane, 1)), "r"(f4), "r"(f5), "r"(f6), "r"(f7) : "memory");
          __syncwarp();
        }
        if (MT == 8) { asm volatile("cp.async.wait_group 0;" ::: "memory"); __syncwarp(); }
        uint32_t af[2][4];
#pragma unroll
        for (int kg = 0; kg < 2; kg++) {
          const int lc = 16 * kg + (lane & 7) + 8 * (lane >> 4), lrh = (lane >> 3) & 1;
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                       : "=r"(af[kg][0]), "=r"(af[kg][1]), "=r"(af[kg][2]), "=r"(af[kg][3]) : "r"(stage_addr(stg, lc, lrh)) : "memory");
        }
        const float ws = __ldg(p.wsc + ((size_t)l * 32 + rb) * 96 + b);
        if (MT == 1) {
          float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
          for (int kg = 0; kg < 2; kg++) {
            uint32_t b0 = 0u, b1 = 0u;
            if (g < p.M) {
              const uint8_t* ap = p.act + ((size_t)l * p.M + g) * NCOL + 32 * ch + 16 * kg + 2 * q;
              b0 = f8x2_to_h2(__ldg(reinterpret_cast<const unsigned short*>(ap)));
              b1 = f8x2_to_h2(__ldg(reinterpret_cast<const unsigned short*>(ap + 8)));
            }
            mma16816(acc, af[kg][0], af[kg][1], af[kg][2], af[kg][3], b0, b1);
          }
          const float s0 = 2 * q < p.M ? ws * __ldg(p.asc + ((size_t)l * p.M + 2 * q) * 96 + b) : 0.f;
          const float s1 = 2 * q + 1 < p.M ? ws * __ldg(p.asc + ((size_t)l * p.M + 2 * q + 1) * 96 + b) : 0.f;
          y[0][0] += acc[0] * s0; y[0][1] += acc[1] * s1; y[0][2] += acc[2] * s0; y[0][3] += acc[3] * s1;
        } else {
          const float* sa = reinterpret_cast<const float*>(abuf_g + 64 * AST);
#pragma unroll
          for (int hh = 0; hh < MT / 4; hh++) {
            float acc[4][4];
#pragma unroll
            for (int u = 0; u < 4; u++) { acc[u][0] = acc[u][1] = acc[u][2] = acc[u][3] = 0.f; }
#pragma unroll
            for (int kg = 0; kg < 2; kg++) {
#pragma unroll
              for (int u = 0; u < 4; u++) {
                const int n = (4 * hh + u) * 8 + g;
                const uint8_t* ap = abuf_g + n * AST + 16 * kg + 2 * q;
                const uint32_t b0 = f8x2_to_h2(*reinterpret_cast<const unsigned short*>(ap));
                const uint32_t b1 = f8x2_to_h2(*reinterpret_cast<const unsigned short*>(ap + 8));
                mma16816(acc[u], af[kg][0], af[kg][1], af[kg][2], af[kg][3], b0, b1);
              }
            }
#pragma unroll
            for (int u = 0; u < 4; u++) {
              const int tg = 4 * hh + u, n0 = tg * 8 + 2 * q;
              const float s0 = ws * sa[n0], s1 = ws * sa[n0 + 1];
              y[tg][0] += acc[u][0] * s0; y[tg][1] += acc[u][1] * s1; y[tg][2] += acc[u][2] * s0; y[tg][3] += acc[u][3] * s1;
            }
          }
        }
      }
      __syncthreads();                                       // Wb is rewritten by the next part
    }
  }
  if (MODE == 0) {
    float* red = reinterpret_cast<float*>(smem + o_ys);     // Ys is no longer needed (last __syncthreads above)
    reduce_store_g<MT, VW>(p, red, l, T * 16, w, g, q, y, 2, 0);
  }
}

static int smem_vfin(int MT, int na) {
  const int a = ((na * na * 2 + 15) & ~15) + na * VRS * 2 + VKP * VRS * 2 + VW * CW_STAGE + (MT == 8 ? VW * (64 * 48 + 256) : 0);
  const int r = ((na * na * 2 + 15) & ~15) + VW * 16 * MT * 8 * 4;   // reduction area in Ys
  return a > r ? a : r;
}

static int smem_col(int MT, int val, int nwc = CW_NW) {
  int a = (val ? 0 : CW_TILE) + nwc * CW_STAGE;
  if (MT == 1) a += 8 * 16 * 8 * 4;                                         // + the literal warps' reduction area (fused)
  else {                                                                    // + per-warp activation staging (M = 64)
    const int ast = (a + nwc * (64 * 48 + 256) <= 227 * 1024) ? 48 : 40;
    a += nwc * (64 * ast + 256);
  }
  int r = nwc * 16 * MT * 8 * 4; return a > r ? a : r;
}

template <int MT>
__global__ void __launch_bounds__(256, 2) k_literal(Params p) {
  extern __shared__ __align__(16) uint8_t smem[];
  const int nlit = p.nlit, nlt = nlit >> 4;
  const int l = p.l0 + blockIdx.x / nlt, Tl = blockIdx.x % nlt;
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
  const int row0 = p.R + 16 * Tl, rb = row0 >> 7;
  const uint8_t* wg = p.lit + ((size_t)l * nlit + 16 * Tl + g) * NCOL;
  const uint8_t* wg8 = wg + (size_t)8 * NCOL;
  float y[MT][4];
#pragma unroll
  for (int tg = 0; tg < MT; tg++) { y[tg][0] = y[tg][1] = y[tg][2] = y[tg][3] = 0.f; }
  uint4 A0 = ldnc16(wg + w * 128 + 16 * q), A1 = ldnc16(wg + w * 128 + 64 + 16 * q);
  uint4 B0 = ldnc16(wg8 + w * 128 + 16 * q), B1 = ldnc16(wg8 + w * 128 + 64 + 16 * q);
  for (int j = 0; j < BPW; j++) {
    const int b = w + NW * j;
    uint4 nA0 = A0, nA1 = A1, nB0 = B0, nB1 = B1;
    if (j + 1 < BPW) {
      const int bn = b + NW;
      nA0 = ldnc16(wg + bn * 128 + 16 * q); nA1 = ldnc16(wg + bn * 128 + 64 + 16 * q);
      nB0 = ldnc16(wg8 + bn * 128 + 16 * q); nB1 = ldnc16(wg8 + bn * 128 + 64 + 16 * q);
    }
    float acc[MT][4];
#pragma unroll
    for (int tg = 0; tg < MT; tg++) { acc[tg][0] = acc[tg][1] = acc[tg][2] = acc[tg][3] = 0.f; }
    const uint32_t wa[8] = {A0.x, A0.y, A0.z, A0.w, A1.x, A1.y, A1.z, A1.w};
    const uint32_t wb[8] = {B0.x, B0.y, B0.z, B0.w, B1.x, B1.y, B1.z, B1.w};
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const int cb = colbase_of(b, i, q);
      const uint32_t a0 = f8x2_to_h2(wa[i]), a2 = f8x2_to_h2(wa[i] >> 16);
      const uint32_t a1 = f8x2_to_h2(wb[i]), a3 = f8x2_to_h2(wb[i] >> 16);
#pragma unroll
      for (int tg = 0; tg < MT; tg++) {
        uint32_t b0, b1;
        act_frag(p, l, tg * 8 + g, cb, b0, b1);
        mma16816(acc[tg], a0, a1, a2, a3, b0, b1);
      }
    }
    block_scale<MT>(p, l, rb, b, g, q, acc, y);
    A0 = nA0; A1 = nA1; B0 = nB0; B1 = nB1;
  }
  reduce_store<MT, NW>(p, reinterpret_cast<float*>(smem), l, row0, w, g, q, y);
}

static Params mk(int64_t lit, int64_t wsc, int64_t act, int64_t asc, int64_t out, int64_t btile, int64_t tok,
                 int64_t sym, int64_t esc, int64_t escoff, int64_t rsc, int64_t emit, int64_t err, int64_t esc_words,
                 int64_t l0, int64_t nl, int64_t R, int64_t M, int64_t nlit, int64_t zout, int64_t wval, int64_t rscf) {
  Params p;
  p.lit = (const uint8_t*)lit; p.wsc = (const float*)wsc; p.act = (const uint8_t*)act; p.asc = (const float*)asc;
  p.out = (float*)out; p.btile = (const uint4*)btile; p.tok = (const uint32_t*)tok; p.sym = (const uint32_t*)sym;
  p.esc = (const uint32_t*)esc; p.escoff = (const uint32_t*)escoff; p.rsc = (const __half2*)rsc;
  p.emit = (uint8_t*)emit; p.err = (int*)err; p.esc_words = esc_words;
  p.l0 = (int)l0; p.nl = (int)nl; p.R = (int)R; p.M = (int)M; p.nlit = (int)nlit;
  p.zout = (float*)zout; p.wval = (const float*)wval; p.rscf = (const float*)rscf;
  return p;
}

static int smem_compact(int MT, int nwp) { return TILE_BYTES + nwp * 16 * MT * 8 * 4 + nwp * 16; }
static int smem_small(int MT, int nwp) { return nwp * 16 * MT * 8 * 4 + nwp * 16; }
static int smem_literal(int MT) { return NW * 16 * MT * 8 * 4; }

template <int MT, int MODE, int NWP> static void set_attr_c() {
  cudaFuncSetAttribute(k_compact<MT, MODE, NWP, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_compact(MT, NWP));
}

template <int MT, int MODE, int VAL> static void set_attr_col() {
  cudaFuncSetAttribute(k_col<MT, MODE, VAL>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_col(MT, VAL));
}
void ri_setup() {
  set_attr_col<1, 0, 0>(); set_attr_col<8, 0, 0>(); set_attr_col<1, 1, 0>(); set_attr_col<1, 2, 0>();
  set_attr_col<1, 3, 0>(); set_attr_col<1, 0, 1>(); set_attr_col<8, 0, 1>(); set_attr_col<1, 1, 1>();
  set_attr_col<1, 2, 1>();
  cudaFuncSetAttribute(k_col<1, 0, 0, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_col(1, 0));
  cudaFuncSetAttribute(k_col<1, 0, 0, 1, CW_NW, 3>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_col(1, 0));
  cudaFuncSetAttribute(k_col<1, 0, 0, 1, 8, 3, 8>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_col(1, 0, 8));
  cudaFuncSetAttribute(k_col<1, 1, 0, 0, 8>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_col(1, 0, 8));
  cudaFuncSetAttribute(k_col<1, 2, 0, 0, 8>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_col(1, 0, 8));
  cudaFuncSetAttribute(k_col<1, 0, 0, 0, 8>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_col(1, 0, 8));
  cudaFuncSetAttribute(k_col<8, 0, 0, 0, 8>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_col(8, 0, 8));
  cudaFuncSetAttribute(k_vfin<1, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_vfin(1, 96));
  cudaFuncSetAttribute(k_vfin<8, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_vfin(8, 96));
  cudaFuncSetAttribute(k_vfin<1, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_vfin(1, 96));
  cudaFuncSetAttribute(k_vfin<1, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_vfin(1, 96));
#define SA24(MT_, MODE_, VAL_) cudaFuncSetAttribute(k_col<MT_, MODE_, VAL_, 0, 24>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_col(MT_, VAL_, 24))
  SA24(1, 0, 0); SA24(8, 0, 0); SA24(1, 1, 0); SA24(1, 2, 0); SA24(1, 3, 0); SA24(1, 0, 1); SA24(8, 0, 1); SA24(1, 1, 1); SA24(1, 2, 1);
#undef SA24
  cudaFuncSetAttribute(k_col<1, 0, 0, 0, 32>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_col(1, 0, 32));
  cudaFuncSetAttribute(k_col<1, 1, 0, 0, 32>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_col(1, 0, 32));
  cudaFuncSetAttribute(k_col<1, 2, 0, 0, 32>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_col(1, 0, 32));
  cudaFuncSetAttribute(k_col<1, 0, 0, 1, 16, 3, 8>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_col(1, 0, 16));
  cudaFuncSetAttribute(k_col<1, 0, 0, 1, 16, 3, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_col(1, 0, 16));
  cudaFuncSetAttribute(k_col<1, 0, 0, 1, 24, 3, 8>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_col(1, 0, 24));
  cudaFuncSetAttribute(k_col<1, 0, 0, 1, 16, 2, 8>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_col(1, 0, 16));
  cudaFuncSetAttribute(k_col<1, 0, 0, 1, 12, 2, 8>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_col(1, 0, 12));
#define SA16(MT_, MODE_, VAL_) cudaFuncSetAttribute(k_col<MT_, MODE_, VAL_, 0, 16>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_col(MT_, VAL_, 16))
  SA16(1, 0, 0); SA16(8, 0, 0); SA16(1, 1, 0); SA16(1, 2, 0); SA16(1, 3, 0); SA16(1, 0, 1); SA16(8, 0, 1); SA16(1, 1, 1); SA16(1, 2, 1);
#undef SA16
  set_attr_c<1, 0, 16>(); set_attr_c<8, 0, 8>(); set_attr_c<1, 1, 16>(); set_attr_c<1, 2, 16>();
  set_attr_c<1, 3, 16>();
  cudaFuncSetAttribute(k_compact<1, 0, 16, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_compact(1, 16));
  cudaFuncSetAttribute(k_compact<1, 0, 16, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_compact(1, 16));
  cudaFuncSetAttribute(k_compact<1, 0, 16, 3>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_compact(1, 16));
  cudaFuncSetAttribute(k_compact<1, 0, 16, 0, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_compact(1, 16));
  cudaFuncSetAttribute(k_compact<1, 0, 8, 0, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_compact(1, 8));
  cudaFuncSetAttribute(k_compact<1, 0, 16, 0, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_compact(1, 16));
  cudaFuncSetAttribute(k_compact<1, 0, 16, 0, 8>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_compact(1, 16));
  cudaFuncSetAttribute(k_compact<1, 0, 16, 0, 4, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_compact(1, 16));
  cudaFuncSetAttribute(k_compact<1, 0, 16, 0, 4, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_compact(1, 16));
  cudaFuncSetAttribute(k_compact<1, 0, 8, 0, 4, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_compact(1, 8));
  cudaFuncSetAttribute(k_compact<1, 0, 16, 0, 4, 8, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_compact(1, 16));
  cudaFuncSetAttribute(k_compact<1, 0, 8, 0, 4, 8, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_compact(1, 8));
  cudaFuncSetAttribute(k_compact<1, 0, 16, 0, 0, 8, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_compact(1, 16));
  cudaFuncSetAttribute(k_compact<1, 0, 16, 0, 2, 8, 0, 0, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_compact(1, 16));
  cudaFuncSetAttribute(k_compact<1, 0, 16, 0, 4, 8, 0, 0, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_compact(1, 16));
  cudaFuncSetAttribute(k_compact<1, 0, 16, 0, 8, 8, 0, 0, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_compact(1, 16));
  cudaFuncSetAttribute(k_literal<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_literal(1));
  cudaFuncSetAttribute(k_literal<8>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_literal(8));
}

// kind: 0 compact GEMV, 1 compact emit (pre-correction), 2 compact emit (corrected), 3 literal GEMV
void ri_launch(int64_t kind, int64_t lit, int64_t wsc, int64_t act, int64_t asc, int64_t out, int64_t btile,
               int64_t tok, int64_t sym, int64_t esc, int64_t escoff, int64_t rsc, int64_t emit, int64_t err,
               int64_t esc_words, int64_t l0, int64_t nl, int64_t R, int64_t M, int64_t nlit, int64_t zout, int64_t wval,
               int64_t rscf, int64_t t0, int64_t tcnt, int64_t vlog, int64_t faT, int64_t na, int64_t early) {
  Params p = mk(lit, wsc, act, asc, out, btile, tok, sym, esc, escoff, rsc, emit, err, esc_words, l0, nl, R, M, nlit,
                zout, wval, rscf);
  p.t0 = (int)t0; p.tcnt = (int)tcnt; p.vlog = (int)vlog; p.faT = (const __half*)faT; p.na = (int)na;
  p.early = (int)(early >= 0 ? early : ((R > 0 && R <= 1024) ? 1 : 0));   // -1: auto (on at f <= 1/4)
  TORCH_CHECK(kind < 90 || kind > 92 || ((na == 48 || na == 96) && faT != 0 && (vlog == 7 || vlog == 8) && na * (1 << vlog) == NCOL), "bad k_vfin params");
  TORCH_CHECK(vlog >= 2 && vlog <= 13, "bad vlog");
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const int MT = M <= 8 ? 1 : 8;
  TORCH_CHECK(M >= 1 && M <= 64 && R % 16 == 0 && R >= 0 && R <= NROW && nl >= 1 && nlit % 16 == 0 && nlit >= 0 && R + nlit <= NROW, "bad launch shape");
  if (kind == 3) {
    TORCH_CHECK(nlit > 0, "no literal rows");
    const int grid = (int)nl * ((int)nlit >> 4);
    if (MT == 1) k_literal<1><<<grid, 256, smem_literal(1), st>>>(p);
    else         k_literal<8><<<grid, 256, smem_literal(8), st>>>(p);
  } else {
    TORCH_CHECK(R > 0 && tcnt >= 1 && t0 >= 0 && t0 + tcnt <= (R >> 4), "bad compact tile range");
    const int grid = (int)nl * (int)tcnt;
    if (kind == 0) {
      if (MT == 1) k_compact<1, 0, 16><<<grid, 512, smem_compact(1, 16), st>>>(p);
      else         k_compact<8, 0, 8><<<grid, 256, smem_compact(8, 8), st>>>(p);
    } else if (kind == 1) k_compact<1, 1, 16><<<grid, 512, smem_compact(1, 16), st>>>(p);
    else if (kind == 4) {
      if (MT == 1) k_compact<1, 0, 16, 0, 0, 8, 0, 1><<<grid, 512, smem_small(1, 16), st>>>(p);
      else         k_compact<8, 0, 8, 0, 0, 8, 0, 1><<<grid, 256, smem_small(8, 8), st>>>(p);
    }
    else if (kind == 5)   k_compact<1, 1, 16, 0, 0, 8, 0, 1><<<grid, 512, smem_small(1, 16), st>>>(p);
    else if (kind == 6)   k_compact<1, 2, 16, 0, 0, 8, 0, 1><<<grid, 512, smem_small(1, 16), st>>>(p);
    else if (kind == 7)   k_compact<1, 3, 16><<<grid, 512, smem_compact(1, 16), st>>>(p);
    else if (kind == 30) {
      if (MT == 1) k_col<1, 0><<<grid, CW_NW * 32, smem_col(1, 0), st>>>(p);
      else         k_col<8, 0><<<grid, CW_NW * 32, smem_col(8, 0), st>>>(p);
    }
    else if (kind == 31)  k_col<1, 1><<<grid, CW_NW * 32, smem_col(1, 0), st>>>(p);
    else if (kind == 32)  k_col<1, 2><<<grid, CW_NW * 32, smem_col(1, 0), st>>>(p);
    else if (kind == 33)  k_col<1, 3><<<grid, CW_NW * 32, smem_col(1, 0), st>>>(p);
    else if (kind == 34) {
      if (MT == 1) k_col<1, 0, 1><<<grid, CW_NW * 32, smem_col(1, 1), st>>>(p);
      else         k_col<8, 0, 1><<<grid, CW_NW * 32, smem_col(8, 1), st>>>(p);
    }
    else if (kind == 35)  k_col<1, 1, 1><<<grid, CW_NW * 32, smem_col(1, 1), st>>>(p);
    else if (kind == 36)  k_col<1, 2, 1><<<grid, CW_NW * 32, smem_col(1, 1), st>>>(p);
    else if (kind == 37)  k_col<1, 0, 0, 1><<<grid, (CW_NW + CW_LW) * 32, smem_col(1, 0), st>>>(p);
    else if (kind == 40) {
      if (MT == 1) k_col<1, 0, 0, 0, 16><<<grid, 512, smem_col(1, 0, 16), st>>>(p);
      else         k_col<8, 0, 0, 0, 16><<<grid, 512, smem_col(8, 0, 16), st>>>(p);
    }
    else if (kind == 41)  k_col<1, 1, 0, 0, 16><<<grid, 512, smem_col(1, 0, 16), st>>>(p);
    else if (kind == 42)  k_col<1, 2, 0, 0, 16><<<grid, 512, smem_col(1, 0, 16), st>>>(p);
    else if (kind == 43)  k_col<1, 3, 0, 0, 16><<<grid, 512, smem_col(1, 0, 16), st>>>(p);
    else if (kind == 44) {
      if (MT == 1) k_col<1, 0, 1, 0, 16><<<grid, 512, smem_col(1, 1, 16), st>>>(p);
      else         k_col<8, 0, 1, 0, 16><<<grid, 512, smem_col(8, 1, 16), st>>>(p);
    }
    else if (kind == 45)  k_col<1, 1, 1, 0, 16><<<grid, 512, smem_col(1, 1, 16), st>>>(p);
    else if (kind == 46)  k_col<1, 2, 1, 0, 16><<<grid, 512, smem_col(1, 1, 16), st>>>(p);
    else if (kind == 47)  k_col<1, 0, 0, 1, CW_NW, 3><<<grid, (CW_NW + CW_LW) * 32, smem_col(1, 0), st>>>(p);
    else if (kind == 60) {
      if (MT == 1) k_col<1, 0, 0, 0, 24><<<grid, 768, smem_col(1, 0, 24), st>>>(p);
      else         k_col<8, 0, 0, 0, 24><<<grid, 768, smem_col(8, 0, 24), st>>>(p);
    }
    else if (kind == 61)  k_col<1, 1, 0, 0, 24><<<grid, 768, smem_col(1, 0, 24), st>>>(p);
    else if (kind == 62)  k_col<1, 2, 0, 0, 24><<<grid, 768, smem_col(1, 0, 24), st>>>(p);
    else if (kind == 63)  k_col<1, 3, 0, 0, 24><<<grid, 768, smem_col(1, 0, 24), st>>>(p);
    else if (kind == 64) {
      if (MT == 1) k_col<1, 0, 1, 0, 24><<<grid, 768, smem_col(1, 1, 24), st>>>(p);
      else         k_col<8, 0, 1, 0, 24><<<grid, 768, smem_col(8, 1, 24), st>>>(p);
    }
    else if (kind == 65)  k_col<1, 1, 1, 0, 24><<<grid, 768, smem_col(1, 1, 24), st>>>(p);
    else if (kind == 66)  k_col<1, 2, 1, 0, 24><<<grid, 768, smem_col(1, 1, 24), st>>>(p);
    else if (kind == 70) { TORCH_CHECK(MT == 1, "32-warp k_col: M <= 8 only"); k_col<1, 0, 0, 0, 32><<<grid, 1024, smem_col(1, 0, 32), st>>>(p); }
    else if (kind == 71)  k_col<1, 1, 0, 0, 32><<<grid, 1024, smem_col(1, 0, 32), st>>>(p);
    else if (kind == 72)  k_col<1, 2, 0, 0, 32><<<grid, 1024, smem_col(1, 0, 32), st>>>(p);
    else if (kind == 80)  k_col<1, 0, 0, 1, 16, 3, 8><<<grid, 768, smem_col(1, 0, 16), st>>>(p);
    else if (kind == 82)  k_col<1, 0, 0, 1, 16, 3, 4><<<grid, 640, smem_col(1, 0, 16), st>>>(p);
    else if (kind == 84)  k_col<1, 0, 0, 1, 24, 3, 8><<<grid, 1024, smem_col(1, 0, 24), st>>>(p);
    else if (kind == 86)  k_col<1, 0, 0, 1, 16, 2, 8><<<grid, 768, smem_col(1, 0, 16), st>>>(p);
    else if (kind == 88)  k_col<1, 0, 0, 1, 12, 2, 8><<<grid, 640, smem_col(1, 0, 12), st>>>(p);
    else if (kind == 90) {
      if (MT == 1) k_vfin<1, 0><<<grid, VW * 32, smem_vfin(1, p.na), st>>>(p);
      else         k_vfin<8, 0><<<grid, VW * 32, smem_vfin(8, p.na), st>>>(p);
    }
    else if (kind == 91)  k_vfin<1, 1><<<grid, VW * 32, smem_vfin(1, p.na), st>>>(p);
    else if (kind == 92)  k_vfin<1, 2><<<grid, VW * 32, smem_vfin(1, p.na), st>>>(p);
    else if (kind == 50)  k_col<1, 0, 0, 1, 8, 3, 8><<<grid, 512, smem_col(1, 0, 8), st>>>(p);
    else if (kind == 51)  k_col<1, 1, 0, 0, 8><<<grid, 256, smem_col(1, 0, 8), st>>>(p);
    else if (kind == 52)  k_col<1, 2, 0, 0, 8><<<grid, 256, smem_col(1, 0, 8), st>>>(p);
    else if (kind == 54) {
      if (MT == 1) k_col<1, 0, 0, 0, 8><<<grid, 256, smem_col(1, 0, 8), st>>>(p);
      else         k_col<8, 0, 0, 0, 8><<<grid, 256, smem_col(8, 0, 8), st>>>(p);
    }
    else if (kind == 2)   k_compact<1, 2, 16><<<grid, 512, smem_compact(1, 16), st>>>(p);
    else if (kind == 11)  k_compact<1, 0, 16, 1><<<grid, 512, smem_compact(1, 16), st>>>(p);
    else if (kind == 12)  k_compact<1, 0, 16, 2><<<grid, 512, smem_compact(1, 16), st>>>(p);
    else if (kind == 13)  k_compact<1, 0, 16, 3><<<grid, 512, smem_compact(1, 16), st>>>(p);
    else if (kind == 14)  k_compact<1, 0, 16, 0, 0><<<grid, 512, smem_compact(1, 16), st>>>(p);
    else if (kind == 15)  k_compact<1, 0, 8, 0, 4><<<grid, 256, smem_compact(1, 8), st>>>(p);
    else if (kind == 16)  k_compact<1, 0, 16, 0, 2><<<grid, 512, smem_compact(1, 16), st>>>(p);
    else if (kind == 17)  k_compact<1, 0, 16, 0, 8><<<grid, 512, smem_compact(1, 16), st>>>(p);
    else if (kind == 18)  k_compact<1, 0, 16, 0, 4, 1><<<grid, 512, smem_compact(1, 16), st>>>(p);
    else if (kind == 19)  k_compact<1, 0, 16, 0, 4, 2><<<grid, 512, smem_compact(1, 16), st>>>(p);
    else if (kind == 20)  k_compact<1, 0, 8, 0, 4, 1><<<grid, 256, smem_compact(1, 8), st>>>(p);
    else if (kind == 21)  k_compact<1, 0, 16, 0, 4, 8, 1><<<grid, 512, smem_compact(1, 16), st>>>(p);
    else if (kind == 22)  k_compact<1, 0, 8, 0, 4, 8, 1><<<grid, 256, smem_compact(1, 8), st>>>(p);
    else if (kind == 23)  k_compact<1, 0, 16, 0, 0, 8, 1><<<grid, 512, smem_compact(1, 16), st>>>(p);
    else if (kind == 24)  k_compact<1, 0, 16, 0, 2, 8, 0, 0, 1><<<grid, 512, smem_compact(1, 16), st>>>(p);
    else if (kind == 25)  k_compact<1, 0, 16, 0, 4, 8, 0, 0, 1><<<grid, 512, smem_compact(1, 16), st>>>(p);
    else if (kind == 26)  k_compact<1, 0, 16, 0, 8, 8, 0, 0, 1><<<grid, 512, smem_compact(1, 16), st>>>(p);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::vector<int64_t> ri_attrs() {
  std::vector<int64_t> r;
  cudaFuncAttributes a;
  cudaFuncGetAttributes(&a, k_compact<1, 0, 16>); r.push_back(a.numRegs); r.push_back(a.localSizeBytes);
  cudaFuncGetAttributes(&a, k_compact<8, 0, 8>); r.push_back(a.numRegs); r.push_back(a.localSizeBytes);
  cudaFuncGetAttributes(&a, k_literal<1>); r.push_back(a.numRegs); r.push_back(a.localSizeBytes);
  cudaFuncGetAttributes(&a, k_literal<8>); r.push_back(a.numRegs); r.push_back(a.localSizeBytes);
  cudaFuncGetAttributes(&a, k_compact<1, 2, 16>); r.push_back(a.numRegs); r.push_back(a.localSizeBytes);
  return r;
}

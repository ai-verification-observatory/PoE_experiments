// cb8f kernels = cb8 v6 (2026-11-14 14:40 CET): v5 plus a 4-warp CTA (WN = 4, MT = 1, NT <= 2: 64 rows per unit,
// 4 stages, 73 KB shared memory, 3 CTAs per SM), to test whether more independent CTAs per SM cut the per-call cost.
// Launcher: mode + 64 selects it. Scale and tile indexing generalised to units of 64 rows.
// v5 (cb8e, 2026-11-14 14:30 CET): v4 plus a 16-warp CTA (WN = 16, MT = 1, NT <= 2: 256 rows per unit,
// 5 stages, one 32 KB table per SM instead of two), to keep more bytes in flight per SM (a grid-size scan showed the
// v4 kernel latency-bound per CTA). Launcher: mode + 32 selects it.
// v4 (cb8d, 2026-11-14 14:20 CET): v3 plus an optional tile-major weight layout (p.tiled = 1: every
// 128 x 128 tile stored as 16 KB contiguous, tiles in (row tile, k tile) order), so a unit's load is one or two
// contiguous 16 KB blocks instead of 128 or 256 row segments of 128 B. Launcher: mode + 16 selects it.
// v3 (cb8c, 2026-11-14 14:25 CET): v2 (cb8b) with the split-row-tile reduction loading up to 8 float4 per
// thread before adding (v2: one slot per L2 round trip) and summing every piece from the workspace, own included.
// v2 (2026-11-14 14:15 CET). Changes from cb8_kernels.cu (v1):
// no 64-bit divisions in the unit loop (row/k tile pointers advanced incrementally); EQ8 lookup offsets as
// ((code << 7) | 4 lane) from one shift + one LOP3 (v1: five instructions per weight); prologue loads issued before the
// table fill, which now overlaps them (only token rows >= M of the x stages are zeroed). Otherwise v1's description:
// Decode GEMM y = x @ dequant(W)^T for skinny M, with
//   x  [M, K] BF16 (row-major), W [N, K] one byte per weight, S [N/128, K/128] FP32 tile scales, y [M, N] BF16.
// MODE 0  EQ8, lane-banked table: 256 levels (BF16, duplicated into both halves of a u32), 32 copies so lane l reads
//         only bank l (sT[code * 32 + l]); 32 KB of shared memory; no bank conflicts for any codes.
// MODE 2  EQ8, one shared table (sT[code], 1 KB): random codes give bank conflicts (data point).
// MODE 1  E4M3 twin: identical kernel, the lookup replaced by an exact E4M3 -> BF16 conversion (bit shift into BF16
//         position, then x 2^120 in BF16x2). Its bytes are stored permuted within each 4-byte word (host: [2, 0, 3, 1]).
// Tensor cores: mma.sync m16n8k16 BF16 x BF16 -> FP32, swap-AB (weights are the 16-row A operand, tokens the n = 8 B
// operand; NT n-tiles cover M <= 8 NT tokens, rows >= M are zero). Tile scale: the FP32 accumulator is kept in units
// of the current tile's scale (acc *= s_prev / s at each new k-tile, acc *= s at the end), so no BF16 rounding of the
// scale and no extra accumulator registers.
// Work split: stream-K. Unit = (row tile of CR = 8 warps x 16 MT rows, k tile of 128). Persistent grid of G CTAs;
// CTA c owns units [c U / G, (c+1) U / G). A row tile split between CTAs: each piece stores its FP32 partial in its
// slot, then a per-row-tile counter (atomicAdd); the last arriving piece sums all pieces and writes y, then resets the
// counter. No CTA ever waits on another (no spin, no co-residency requirement).
// Pipeline: STAGES-deep cp.async ring of (weights CR x 128 B, x 8 NT x 128 BF16, MT tile scales) per unit.
// Bounds (host-checked in cb8.py and re-checked by the launcher): N % CR == 0, K % 128 == 0, 1 <= M <= 8 NT,
// 1 <= G <= U, 16-byte aligned W, x, y, ws; tab 256 u32; cnt N / CR ints; ws G x 2 x CR x 8 NT floats.
#ifndef CB8_STANDALONE
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#endif
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

#define CB8_WARPS 8
#define CB8_XSTRIDE 272                      // bytes per token row of x in shared memory (256 + 16 pad)

struct CB8P {
    const uint8_t* W; const float* S; const __nv_bfloat16* X; __nv_bfloat16* Y; const uint32_t* tab;
    float* ws; int* cnt;
    int M, N, K, KT, R, G, tiled; long long U;
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp16(uint32_t dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src));
}
__device__ __forceinline__ void cp4(uint32_t dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template<int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }

__device__ __forceinline__ void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// 4 codes (one u32, byte 0 = lowest k) -> lo = BF16x2 (k+0, k+1), hi = (k+2, k+3)
template<int MODE> __device__ __forceinline__ void conv4(uint32_t w, const uint32_t* tl, uint32_t l4, uint32_t& lo, uint32_t& hi) {
    if (MODE == 0) {          // lane-banked: entry j of lane l at byte j * 128 + 4 l of the table; tl = table base,
                              // l4 = 4 lane: byte offsets (code << 7) | l4 from one shift and one LOP3 each
        const char* tb = reinterpret_cast<const char*>(tl);
        const uint32_t o0 = ((w << 7) & 0x7F80u) | l4, o1 = ((w >> 1) & 0x7F80u) | l4;
        const uint32_t o2 = ((w >> 9) & 0x7F80u) | l4, o3 = ((w >> 17) & 0x7F80u) | l4;
        lo = __byte_perm(*reinterpret_cast<const uint32_t*>(tb + o0), *reinterpret_cast<const uint32_t*>(tb + o1), 0x7610);
        hi = __byte_perm(*reinterpret_cast<const uint32_t*>(tb + o2), *reinterpret_cast<const uint32_t*>(tb + o3), 0x7610);
    } else if (MODE == 2) {   // single table: tl = sT
        lo = __byte_perm(tl[w & 0xFFu], tl[(w >> 8) & 0xFFu], 0x7610);
        hi = __byte_perm(tl[(w >> 16) & 0xFFu], tl[w >> 24], 0x7610);
    } else {                  // E4M3, bytes stored [k+2, k+0, k+3, k+1]: lo from bytes 1, 3; hi from bytes 0, 2
        uint32_t l = (w & 0x80008000u) | ((w >> 4) & 0x07F007F0u);
        uint32_t t = w << 8;
        uint32_t h = (t & 0x80008000u) | ((t >> 4) & 0x07F007F0u);
        const __nv_bfloat162 k120 = __floats2bfloat162_rn(1.329228e36f, 1.329228e36f);   // 2^120, exact in BF16
        __nv_bfloat162 lb = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&l), k120);
        __nv_bfloat162 hb = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&h), k120);
        lo = *reinterpret_cast<uint32_t*>(&lb); hi = *reinterpret_cast<uint32_t*>(&hb);
    }
}

template<int MT, int NT, int WN = CB8_WARPS> struct CB8Cfg {
    static constexpr int CR = WN * 16 * MT;
    static constexpr int STAGES = (WN == 16) ? 5 : (WN == 4) ? 4 : (MT == 2 && NT == 8) ? 3 : 4;
    static constexpr int WST = CR * 128;
    static constexpr int XST = NT * 8 * CB8_XSTRIDE;
    static constexpr int SST = 16;                         // MT floats, padded to 16 bytes
    static constexpr int TAB_BYTES = 256 * 32 * 4;          // allocated for every mode (same occupancy for all modes)
    static constexpr int SMEM = STAGES * (WST + XST + SST) + TAB_BYTES;
};

__device__ __forceinline__ int cta_of(long long u, long long U, int G) { return (int)(((u + 1) * G - 1) / U); }
__device__ __forceinline__ long long start_of(int c, long long U, int G) { return (long long)c * U / G; }

template<int MODE, int NT, int MT, int WN = CB8_WARPS>
__global__ void __launch_bounds__(WN * 32, 1) cb8_gemm(CB8P p) {
    using C = CB8Cfg<MT, NT, WN>;
    constexpr int SR = (C::CR >= 128) ? C::CR / 128 : 1;    // scale rows (128-row tiles) per unit
    constexpr int CR = C::CR, STAGES = C::STAGES, WST = C::WST, XST = C::XST, SST = C::SST;
    extern __shared__ __align__(128) uint8_t smem[];
    uint8_t* sW = smem;
    uint8_t* sX = smem + STAGES * WST;
    uint8_t* sS = sX + STAGES * XST;
    uint32_t* sT = reinterpret_cast<uint32_t*>(sS + STAGES * SST);
    __shared__ int s_old;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, tig = lane & 3;
    const int c = blockIdx.x;
    const long long U = p.U; const int G = p.G, KT = p.KT, M = p.M, K = p.K;
    if (c >= G) return;
    const long long u0 = start_of(c, U, G), u1 = start_of(c + 1, U, G);

    // issue pointer (row tile, k tile), advanced by one unit per issue: no divisions in the loop
    int ir = (int)(u0 / KT), ikt = (int)(u0 - (long long)ir * KT);
    auto issue = [&](int st) {
        const int r = ir, kt = ikt;
        if (++ikt == KT) { ikt = 0; ++ir; }
        const uint32_t dW = smem_u32(sW + st * WST);
        if (p.tiled) {                                      // tile (r MT + j) of k tile kt: 16 KB at ((tile KT + kt) << 14)
            #pragma unroll
            for (int q = tid; q < CR * 8; q += WN * 32) {
                const int row = q >> 3, ch = q & 7;
                const int grow = r * CR + row, tile = grow >> 7, within = grow & 127;
                cp16(dW + row * 128 + ((ch ^ ((row & 1) << 2)) << 4),
                     p.W + (((size_t)tile * KT + kt) << 14) + within * 128 + ch * 16);
            }
        } else {
            const uint8_t* gW = p.W + (size_t)r * CR * K + (size_t)kt * 128;
            #pragma unroll
            for (int q = tid; q < CR * 8; q += WN * 32) {
                const int row = q >> 3, ch = q & 7;
                cp16(dW + row * 128 + ((ch ^ ((row & 1) << 2)) << 4), gW + (size_t)row * K + ch * 16);
            }
        }
        const uint8_t* gX = reinterpret_cast<const uint8_t*>(p.X) + (size_t)kt * 256;
        const uint32_t dX = smem_u32(sX + st * XST);
        for (int q = tid; q < M * 16; q += WN * 32) {
            const int row = q >> 4, ch = q & 15;
            cp16(dX + row * CB8_XSTRIDE + ch * 16, gX + (size_t)row * K * 2 + ch * 16);
        }
        if (tid < SR) cp4(smem_u32(sS + st * SST + tid * 4), p.S + (size_t)((r * CR) / 128 + tid) * KT + kt);
    };

    const int n = (int)(u1 - u0);
    #pragma unroll
    for (int i = 0; i < STAGES - 1; ++i) { if (i < n) issue(i); cp_commit(); }
    // while the first loads fly: zero the token rows >= M of every x stage (cp.async never writes them) and fill the
    // table; the loop's first __syncthreads orders both before any use
    for (int i = tid; i < STAGES * 8 * NT * (CB8_XSTRIDE / 16); i += WN * 32) {
        const int stg = i / (8 * NT * (CB8_XSTRIDE / 16)), rem = i - stg * (8 * NT * (CB8_XSTRIDE / 16));
        const int row = rem / (CB8_XSTRIDE / 16);
        if (row >= M) reinterpret_cast<uint4*>(sX + stg * XST)[rem] = make_uint4(0, 0, 0, 0);
    }
    if (MODE == 0) for (int i = tid; i < 256 * 32; i += WN * 32) sT[i] = p.tab[i >> 5];
    if (MODE == 2) for (int i = tid; i < 256; i += WN * 32) sT[i] = p.tab[i];

    float acc[MT][NT][4];
    #pragma unroll
    for (int m = 0; m < MT; ++m)
        #pragma unroll
        for (int t = 0; t < NT; ++t) { acc[m][t][0] = acc[m][t][1] = acc[m][t][2] = acc[m][t][3] = 0.f; }
    float s_prev = 1.f;
    int kt_start = 0;
    int r = (int)(u0 / KT), kt = (int)(u0 - (long long)r * KT);   // compute pointer
    const int r_first = r;
    int st = 0, st_issue = (STAGES - 1) % STAGES;
    const uint32_t* tl = sT;
    const uint32_t l4 = (uint32_t)lane * 4u;
    const int wrow = warp * 16 * MT;                       // first row of this warp inside the row tile
    const int srow = wrow / 128;                           // its scale row inside the row tile (0 .. SR-1)

    auto store_out = [&](int r) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int i0 = r * CR + wrow + m * 16 + g;
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const int j = t * 8 + 2 * tig;
                if (j < M)     { p.Y[(size_t)j * p.N + i0] = __float2bfloat16_rn(acc[m][t][0]);
                                 p.Y[(size_t)j * p.N + i0 + 8] = __float2bfloat16_rn(acc[m][t][2]); }
                if (j + 1 < M) { p.Y[(size_t)(j + 1) * p.N + i0] = __float2bfloat16_rn(acc[m][t][1]);
                                 p.Y[(size_t)(j + 1) * p.N + i0 + 8] = __float2bfloat16_rn(acc[m][t][3]); }
            }
        }
    };
    constexpr int SLOT = WN * MT * NT * 32;                 // float4 per slot

    for (int i = 0; i < n; ++i) {
        cp_wait<STAGES - 2>();
        __syncthreads();
        if (i + STAGES - 1 < n) issue(st_issue);
        cp_commit();
        st_issue = (st_issue + 1 == STAGES) ? 0 : st_issue + 1;
        const float s = reinterpret_cast<const float*>(sS + st * SST)[srow];
        if (i == 0 || kt == 0) { kt_start = kt; }
        else {
            const float ratio = s_prev / s;
            #pragma unroll
            for (int m = 0; m < MT; ++m)
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                    acc[m][t][0] *= ratio; acc[m][t][1] *= ratio; acc[m][t][2] *= ratio; acc[m][t][3] *= ratio; }
        }
        s_prev = s;
        const uint8_t* bW = sW + st * WST;
        const uint8_t* bX = sX + st * XST;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {                       // two 64-wide k halves of the 128-wide k tile
            uint32_t a[MT][4][4];
            const int chunk = h * 4 + tig;
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                const int ra = wrow + m * 16 + g, rb = ra + 8;
                const uint4 wa = *reinterpret_cast<const uint4*>(bW + ra * 128 + ((chunk ^ ((ra & 1) << 2)) << 4));
                const uint4 wb = *reinterpret_cast<const uint4*>(bW + rb * 128 + ((chunk ^ ((rb & 1) << 2)) << 4));
                const uint32_t va[4] = {wa.x, wa.y, wa.z, wa.w}, vb[4] = {wb.x, wb.y, wb.z, wb.w};
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    conv4<MODE>(va[q], tl, l4, a[m][q][0], a[m][q][2]);
                    conv4<MODE>(vb[q], tl, l4, a[m][q][1], a[m][q][3]);
                }
            }
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const uint8_t* xr = bX + (t * 8 + g) * CB8_XSTRIDE + h * 128 + tig * 32;
                const uint4 x0 = *reinterpret_cast<const uint4*>(xr), x1 = *reinterpret_cast<const uint4*>(xr + 16);
                const uint32_t xb[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
                #pragma unroll
                for (int q = 0; q < 4; ++q)
                    #pragma unroll
                    for (int m = 0; m < MT; ++m) mma16816(acc[m][t], a[m][q], xb[2 * q], xb[2 * q + 1]);
            }
        }
        if (kt == KT - 1 || i == n - 1) {                   // end of this CTA's piece of row tile r
            #pragma unroll
            for (int m = 0; m < MT; ++m)
                #pragma unroll
                for (int t = 0; t < NT; ++t) { acc[m][t][0] *= s; acc[m][t][1] *= s; acc[m][t][2] *= s; acc[m][t][3] *= s; }
            if (kt_start == 0 && kt == KT - 1) {
                store_out(r);
            } else {
                const int slot = (r == r_first) ? 0 : 1;
                float4* my = reinterpret_cast<float4*>(p.ws) + ((size_t)c * 2 + slot) * SLOT;
                #pragma unroll
                for (int m = 0; m < MT; ++m)
                    #pragma unroll
                    for (int t = 0; t < NT; ++t)
                        my[((warp * MT + m) * NT + t) * 32 + lane] = make_float4(acc[m][t][0], acc[m][t][1], acc[m][t][2], acc[m][t][3]);
                __threadfence();
                __syncthreads();
                if (tid == 0) s_old = atomicAdd(p.cnt + r, 1);
                __syncthreads();
                const long long ub = (long long)r * KT;
                const int c_lo = cta_of(ub, U, G), c_hi = cta_of(ub + KT - 1, U, G);
                if (s_old == c_hi - c_lo) {                 // last piece to arrive: reduce and write
                    __threadfence();
                    // every piece (own included, it is in the workspace too), BATCH slots per round trip
                    constexpr int BATCH = (MT * NT >= 8) ? 1 : 8 / (MT * NT);
                    #pragma unroll
                    for (int m = 0; m < MT; ++m)
                        #pragma unroll
                        for (int t = 0; t < NT; ++t) { acc[m][t][0] = acc[m][t][1] = acc[m][t][2] = acc[m][t][3] = 0.f; }
                    for (int cb = c_lo; cb <= c_hi; cb += BATCH) {
                        float4 v[BATCH][MT][NT];
                        #pragma unroll
                        for (int b = 0; b < BATCH; ++b) {
                            const int cc = cb + b;
                            if (cc <= c_hi) {
                                const int sl = (start_of(cc, U, G) >= ub) ? 0 : 1;
                                const float4* o = reinterpret_cast<const float4*>(p.ws) + ((size_t)cc * 2 + sl) * SLOT;
                                #pragma unroll
                                for (int m = 0; m < MT; ++m)
                                    #pragma unroll
                                    for (int t = 0; t < NT; ++t) v[b][m][t] = __ldcg(o + ((warp * MT + m) * NT + t) * 32 + lane);
                            } else {
                                #pragma unroll
                                for (int m = 0; m < MT; ++m)
                                    #pragma unroll
                                    for (int t = 0; t < NT; ++t) v[b][m][t] = make_float4(0.f, 0.f, 0.f, 0.f);
                            }
                        }
                        #pragma unroll
                        for (int b = 0; b < BATCH; ++b)
                            #pragma unroll
                            for (int m = 0; m < MT; ++m)
                                #pragma unroll
                                for (int t = 0; t < NT; ++t) {
                                    acc[m][t][0] += v[b][m][t].x; acc[m][t][1] += v[b][m][t].y;
                                    acc[m][t][2] += v[b][m][t].z; acc[m][t][3] += v[b][m][t].w;
                                }
                    }
                    store_out(r);
                    if (tid == 0) p.cnt[r] = 0;
                }
            }
            #pragma unroll
            for (int m = 0; m < MT; ++m)
                #pragma unroll
                for (int t = 0; t < NT; ++t) { acc[m][t][0] = acc[m][t][1] = acc[m][t][2] = acc[m][t][3] = 0.f; }
        }
        if (++kt == KT) { kt = 0; ++r; }
        st = (st + 1 == STAGES) ? 0 : st + 1;
    }
    cp_wait<0>();
}

// ---------------------------------------------------------------- prefill dequant: W codes -> BF16 [N, K] in HBM
// MODE 0: EQ8 (lane-banked table, natural byte order); MODE 1: E4M3 (natural byte order). out = bf16(level * s).
template<int MODE>
__global__ void __launch_bounds__(256) cb8_dequant(const uint8_t* W, const float* S, const uint32_t* tab,
                                                   __nv_bfloat16* out, int N, int K) {
    __shared__ float sT[256 * 32];
    const int lane = threadIdx.x & 31;
    if (MODE == 0) {
        for (int i = threadIdx.x; i < 256 * 32; i += blockDim.x)
            sT[i] = __uint_as_float((tab[i >> 5] & 0xFFFFu) << 16);
        __syncthreads();
    }
    const int KT = K / 128;
    const long long nchunk = (long long)N * K / 16;
    for (long long q = (long long)blockIdx.x * blockDim.x + threadIdx.x; q < nchunk; q += (long long)gridDim.x * blockDim.x) {
        const long long e0 = q * 16;
        const int row = (int)(e0 / K), col = (int)(e0 - (long long)row * K);
        const float s = S[(size_t)(row >> 7) * KT + (col >> 7)];
        const uint4 v = *reinterpret_cast<const uint4*>(W + e0);
        const uint32_t w[4] = {v.x, v.y, v.z, v.w};
        uint32_t o[8];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float f[4];
            if (MODE == 0) {
                #pragma unroll
                for (int b = 0; b < 4; ++b) f[b] = sT[((w[k] >> (8 * b)) & 0xFFu) * 32 + lane];
            } else {
                __nv_fp8x2_storage_t p0 = (__nv_fp8x2_storage_t)(w[k] & 0xFFFFu), p1 = (__nv_fp8x2_storage_t)(w[k] >> 16);
                __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2(p0, __NV_E4M3), h1 = __nv_cvt_fp8x2_to_halfraw2(p1, __NV_E4M3);
                float2 a = __half22float2(*reinterpret_cast<__half2*>(&h0)), b = __half22float2(*reinterpret_cast<__half2*>(&h1));
                f[0] = a.x; f[1] = a.y; f[2] = b.x; f[3] = b.y;
            }
            __nv_bfloat162 x0 = __floats2bfloat162_rn(f[0] * s, f[1] * s), x1 = __floats2bfloat162_rn(f[2] * s, f[3] * s);
            o[2 * k] = *reinterpret_cast<uint32_t*>(&x0); o[2 * k + 1] = *reinterpret_cast<uint32_t*>(&x1);
        }
        uint4* d = reinterpret_cast<uint4*>(out + e0);
        d[0] = make_uint4(o[0], o[1], o[2], o[3]); d[1] = make_uint4(o[4], o[5], o[6], o[7]);
    }
}

// ---------------------------------------------------------------- host launchers (re-check every bound, return -1)
#ifndef CB8_STANDALONE
template<int MODE, int NT, int MT, int WN> static int smem_set() {
    static bool done = false;
    if (!done) {
        if (cudaFuncSetAttribute(cb8_gemm<MODE, NT, MT, WN>, cudaFuncAttributeMaxDynamicSharedMemorySize, CB8Cfg<MT, NT, WN>::SMEM)
            != cudaSuccess) return -1;
        done = true;
    }
    return 0;
}
template<int MODE, int NT, int MT, int WN = CB8_WARPS> static int64_t run_t(const CB8P& p, cudaStream_t st, bool occ_only) {
    if (smem_set<MODE, NT, MT, WN>()) return -3;
    if (occ_only) {
        int nb = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, cb8_gemm<MODE, NT, MT, WN>, WN * 32, CB8Cfg<MT, NT, WN>::SMEM)
            != cudaSuccess) return -3;
        return nb;
    }
    cb8_gemm<MODE, NT, MT, WN><<<p.G, WN * 32, CB8Cfg<MT, NT, WN>::SMEM, st>>>(p);
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}
template<int MODE> static int64_t disp_mode(const CB8P& p, int nt, int mt, int w16, cudaStream_t st, bool occ) {
    if (w16 == 1) { if (mt != 1) return -1; if (nt == 1) return run_t<MODE, 1, 1, 16>(p, st, occ);
                    if (nt == 2) return run_t<MODE, 2, 1, 16>(p, st, occ); return -1; }
    if (w16 == 2) { if (mt != 1) return -1; if (nt == 1) return run_t<MODE, 1, 1, 4>(p, st, occ);
                    if (nt == 2) return run_t<MODE, 2, 1, 4>(p, st, occ); return -1; }
    if (mt == 1) { if (nt == 1) return run_t<MODE, 1, 1>(p, st, occ); if (nt == 2) return run_t<MODE, 2, 1>(p, st, occ);
                   if (nt == 8) return run_t<MODE, 8, 1>(p, st, occ); }
    if (mt == 2) { if (nt == 1) return run_t<MODE, 1, 2>(p, st, occ); if (nt == 2) return run_t<MODE, 2, 2>(p, st, occ);
                   if (nt == 8) return run_t<MODE, 8, 2>(p, st, occ); }
    return -1;
}
static int64_t smem_of(int nt, int mt) {
    if (mt == 1) { if (nt == 1) return CB8Cfg<1, 1>::SMEM; if (nt == 2) return CB8Cfg<1, 2>::SMEM; if (nt == 8) return CB8Cfg<1, 8>::SMEM; }
    if (mt == 2) { if (nt == 1) return CB8Cfg<2, 1>::SMEM; if (nt == 2) return CB8Cfg<2, 2>::SMEM; if (nt == 8) return CB8Cfg<2, 8>::SMEM; }
    return -1;
}

// sizes: element counts of W, S, X, Y, tab, ws, cnt (from the tensors); occ = 1: return CTAs per SM, launch nothing
int64_t gemm(int64_t W, int64_t S, int64_t X, int64_t Y, int64_t tab, int64_t ws, int64_t cnt,
             int64_t M, int64_t N, int64_t K, int64_t G, int64_t mode, int64_t nt, int64_t mt,
             int64_t nW, int64_t nS, int64_t nX, int64_t nY, int64_t ntab, int64_t nws, int64_t ncnt, int64_t stream, int64_t occ) {
    const int tiled = (int)((mode >> 4) & 1), w16 = (int)((mode >> 5) & 3); mode &= 15;   // w16: 0 = 8, 1 = 16, 2 = 4 warps
    if (w16 == 3 || (w16 && !(mt == 1 && (nt == 1 || nt == 2)))) return -1;
    if (!(mode == 0 || mode == 1 || mode == 2) || !(nt == 1 || nt == 2 || nt == 8) || !(mt == 1 || mt == 2)) return -1;
    const int64_t CR = (w16 == 1 ? 16 : w16 == 2 ? 4 : CB8_WARPS) * 16 * mt;
    CB8P p;
    if (!occ) {
        if (M < 1 || M > 8 * nt || N < CR || N % CR || K < 128 || K % 128 || N > (1 << 30) || K > (1 << 30)) return -1;
        if (nW < N * K || nS < (N / 128) * (K / 128) || nX < M * K || nY < M * N || ntab < 256) return -1;
        if (ncnt < N / CR || nws < G * 2 * CR * 8 * nt) return -1;
        const int64_t U = (N / CR) * (K / 128);
        if (G < 1 || G > U || G > (1 << 20)) return -1;
        if ((W | S | X | Y | tab | ws | cnt) & 15) return -1;
        if (!W || !S || !X || !Y || !tab || !ws || !cnt) return -1;
        p.W = (const uint8_t*)W; p.S = (const float*)S; p.X = (const __nv_bfloat16*)X; p.Y = (__nv_bfloat16*)Y;
        p.tab = (const uint32_t*)tab; p.ws = (float*)ws; p.cnt = (int*)cnt;
        p.M = (int)M; p.N = (int)N; p.K = (int)K; p.KT = (int)(K / 128); p.R = (int)(N / CR); p.G = (int)G; p.U = U; p.tiled = tiled;
    }
    cudaStream_t st = (cudaStream_t)stream;
    if (mode == 0) return disp_mode<0>(p, (int)nt, (int)mt, w16, st, occ != 0);
    if (mode == 1) return disp_mode<1>(p, (int)nt, (int)mt, w16, st, occ != 0);
    return disp_mode<2>(p, (int)nt, (int)mt, w16, st, occ != 0);
}

int64_t smem_bytes(int64_t nt, int64_t mt) { return smem_of((int)nt, (int)mt); }

int64_t dequant(int64_t W, int64_t S, int64_t tab, int64_t out, int64_t N, int64_t K, int64_t mode, int64_t grid,
                int64_t nW, int64_t nS, int64_t ntab, int64_t nout, int64_t stream) {
    if (!(mode == 0 || mode == 1) || N < 128 || N % 128 || K < 128 || K % 128 || N > (1 << 30) || K > (1 << 30)) return -1;
    if (nW < N * K || nS < (N / 128) * (K / 128) || ntab < 256 || nout < N * K) return -1;
    if ((W | S | tab | out) & 15) return -1;
    if (!W || !S || !tab || !out || grid < 1 || grid > (1 << 20)) return -1;
    cudaStream_t st = (cudaStream_t)stream;
    if (mode == 0) cb8_dequant<0><<<(int)grid, 256, 0, st>>>((const uint8_t*)W, (const float*)S, (const uint32_t*)tab, (__nv_bfloat16*)out, (int)N, (int)K);
    else cb8_dequant<1><<<(int)grid, 256, 0, st>>>((const uint8_t*)W, (const float*)S, (const uint32_t*)tab, (__nv_bfloat16*)out, (int)N, (int)K);
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}
#endif

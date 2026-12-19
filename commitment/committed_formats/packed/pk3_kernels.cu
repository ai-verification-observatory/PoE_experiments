// pk3 kernels (2026-11-14 15:35 CET) = pk2 kernels with the sign/mantissa merge forced
// into one LOP3 (inline PTX) and a "sink" mode of pk_decode (decode, XOR-reduce, no output stores: the decoder's own
// throughput without the HBM writes). Format unchanged (PK2).
// pk2 kernels (2026-11-14 15:30 CET) = pk1 kernels with two decode chains per lane:
// the h = 0 half of a lane stream is read forward from the lane start (LaneDec), the h = 1 half backward from the lane
// end (LaneDecB: 64-bit window, bits consumed from the top, index bit-reversed with BREV into the same LUT); the two
// chains are interleaved word by word. Format PK2: pk2.py header. Bounds as below with PK_SLACK = 288 (a lane end can
// lie up to 255 bytes past the clamped lane start) and the backward window clamped at word 18 (inside the header).
// pk1 kernels (2026-11-14 14:20 CET). Format: pk1.py header.
// pk_gemv  Decode GEMV y = x @ dequant(W)^T, x [M, K] BF16, y [M, N] BF16, W one 128 x 128 tile per unit (stream-K).
//   MODE 0 (packed PK1): every thread decodes its own lane stream (64 pair symbols per tile): a 64-bit bit window,
//          one 12-bit lookup (shared-memory LUT, 4096 u32) per pair, which gives both exponents already in BF16 position
//          (value x 2^-120) plus the code length; sign and mantissa from the raw block (PRMT + LOP3); x 2^120 in BF16x2
//          (exact, subnormals included: the cb8 twin's conversion) -> mma.sync A fragments, no shared-memory round trip.
//   MODE 1 (u8 twin): the identical kernel reading plain E4M3 bytes (16 KB per tile, same lane order, bytes permuted
//          [k+2, k, k+3, k+1] within each word as in cb8's twin) and converting with cb8's conv4<1>.
//   CTA = 4 warps, warp = 32 rows (MT = 2), unit = one tile (128 rows x 128 k). mma.sync m16n8k16 BF16, swap-AB
//   (weights = A, tokens = B, NT n-tiles of 8 tokens), FP32 accumulator kept in units of the current tile scale, split
//   row tiles combined by the last-arriving piece (no waiting) -- all as cb8_kernels.cu (codebook8/kernels).
//   Pipeline: STAGES-deep cp.async ring of (exponent block <= capb bytes + raw 8 KB | u8 16 KB, x, scale).
// pk_decode  Packed -> row-major E4M3 codes [N, K] in HBM (prefill path and standalone throughput); one tile per CTA
//   iteration, 128 threads, the same lane decoder.
// Bounds: every global read is inside its buffer for ANY stream content: tile byte ranges are clamped to [0, Eb) and to
// capb; the lane start is clamped to capb, a lane reads at most 35 words past its start (64 lookups of <= 15 bits, one
// refill per two lookups), inside the capb + 160 B stage buffer; LUT indices are 12-bit. The host validates every
// offset, header and stream before any launch (pk1.py validate, host_decode_check) and the launchers re-check sizes.
#ifndef PK_STANDALONE
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#endif
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

#define PK_XSTRIDE 272                       // bytes per token row of x in shared memory (256 + 16 pad)
#define PK_SLACK 288                         // bytes after capb in each exponent stage (lane window over-read)
#define PK_LUTN 4096
#define PK_OFFMAX 1024                       // max units per CTA + 1 (tile offsets cached in shared memory)
#define PK_SMEM_MAX (226 * 1024)                 // opt-in dynamic limit (227 KB minus static shared memory)

struct PKP {
    const uint8_t* E; const uint32_t* toff; const uint8_t* R; const uint32_t* lut;
    const float* S; const __nv_bfloat16* X; __nv_bfloat16* Y; float* ws; int* cnt;
    int M, N, K, KT, G, capb; long long U, Eb;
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

__device__ __forceinline__ uint32_t bf2_x2p120(uint32_t w) {         // BF16x2 x 2^120 (exact)
    const __nv_bfloat162 k120 = __floats2bfloat162_rn(1.329228e36f, 1.329228e36f);
    __nv_bfloat162 v = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&w), k120);
    return *reinterpret_cast<uint32_t*>(&v);
}

// cb8 twin conversion: 4 E4M3 bytes stored [k+2, k+0, k+3, k+1] -> lo = BF16x2 (k+0, k+1), hi = (k+2, k+3)
__device__ __forceinline__ void conv4_twin(uint32_t w, uint32_t& lo, uint32_t& hi) {
    uint32_t l = (w & 0x80008000u) | ((w >> 4) & 0x07F007F0u);
    uint32_t t = w << 8;
    uint32_t h = (t & 0x80008000u) | ((t >> 4) & 0x07F007F0u);
    lo = bf2_x2p120(l); hi = bf2_x2p120(h);
}

__device__ __forceinline__ uint32_t lop3_sel(uint32_t prm, uint32_t ent) {   // (prm & C) | (ent & ~C), C = 0x807F807F
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xE4;" : "=r"(d) : "r"(prm), "r"(ent), "n"(0x807F807F));
    return d;
}

// ---------------------------------------------------------------- lane decoder (PK1)
// Window: win = 64 stream bits starting at bit o0 of word wp[-3]; o = bit offset of the next code in win (o <= 43 at a
// lookup); refill (o >= 32) after every second lookup. Returns the word in BF16 position (x 2^-120): s 15/31,
// e 7..10 / 23..26, m 4..6 / 20..22, all other bits zero.
struct LaneDec {
    uint64_t win; uint32_t nxt; int o; const uint32_t* wp;
    __device__ __forceinline__ void init(const uint8_t* blk, int off) {
        const uint32_t* sw = reinterpret_cast<const uint32_t*>(blk);
        const int wi = off >> 2; o = (off & 3) * 8;
        win = (uint64_t)sw[wi] | ((uint64_t)sw[wi + 1] << 32); nxt = sw[wi + 2]; wp = sw + wi + 3;
    }
    template<int W> __device__ __forceinline__ uint32_t word(const uint32_t* lut, const uint32_t* rh, const uint32_t* rl) {
        const uint32_t cur = (uint32_t)(win >> o);
        const uint32_t ent = lut[cur & 0xFFFu];
        o += (int)(ent & 15u);
        if (W & 1) {
            if (o >= 32) { win = (win >> 32) | ((uint64_t)nxt << 32); nxt = *wp++; o -= 32; }
        }
        constexpr int B = 2 * (W & 1);
        constexpr uint32_t SEL = B | (B << 4) | ((B + 1) << 8) | ((B + 1) << 12);
        const uint32_t src = (W < 8) ? rh[(W >> 1) & 3] : rl[((W - 8) >> 1) & 3];
        const uint32_t prm = __byte_perm(src, 0u, SEL);
        return lop3_sel(prm, ent);
    }
};

// backward chain: win = words (pb, pb + 1); ob = bits consumed from the top of win (next code ends at bit 63 - ob)
struct LaneDecB {
    uint64_t win; uint32_t nxt; int ob; const uint32_t* wp;
    __device__ __forceinline__ void init(const uint8_t* blk, int end) {
        const uint32_t* sw = reinterpret_cast<const uint32_t*>(blk);
        const int t = 8 * end;
        const int pb = max(((t - 1) >> 5) - 1, 18);
        ob = 64 - (t - 32 * pb); ob = min(max(ob, 0), 31);
        win = (uint64_t)sw[pb] | ((uint64_t)sw[pb + 1] << 32); nxt = sw[pb - 1]; wp = sw + pb - 2;
    }
    template<int W> __device__ __forceinline__ uint32_t word(const uint32_t* lut, const uint32_t* rh, const uint32_t* rl) {
        const uint32_t x = (uint32_t)((win << ob) >> 32);
        const uint32_t ent = lut[__brev(x) & 0xFFFu];
        ob += (int)(ent & 15u);
        if (W & 1) {
            if (ob >= 32) { win = (win << 32) | (uint64_t)nxt; nxt = *wp--; ob -= 32; }
        }
        constexpr int B = 2 * (W & 1);
        constexpr uint32_t SEL = B | (B << 4) | ((B + 1) << 8) | ((B + 1) << 12);
        const uint32_t src = (W < 8) ? rh[(W >> 1) & 3] : rl[((W - 8) >> 1) & 3];
        const uint32_t prm = __byte_perm(src, 0u, SEL);
        return lop3_sel(prm, ent);
    }
};

// lane [start, end) inside a tile's exponent block (start clamped to capb, end = start + length <= capb + 255)
__device__ __forceinline__ void lane_range(const uint8_t* blk, int tid, int capb, int& off, int& end) {
    const int lane = tid & 31, warp = tid >> 5;
    const int lenb = blk[tid];
    int incl = lenb;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(0xFFFFFFFFu, incl, d); if (lane >= d) incl += v; }
    const int wb = reinterpret_cast<const uint16_t*>(blk + 128)[warp];
    off = min(wb + incl - lenb, capb); end = off + lenb;
}

// lane start offset inside a tile's exponent block (header: 128 u8 lane lengths, 4 u16 warp bases), clamped to capb
__device__ __forceinline__ int lane_offset(const uint8_t* blk, int tid, int capb) {
    const int lane = tid & 31, warp = tid >> 5;
    const int lenb = blk[tid];
    int incl = lenb;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(0xFFFFFFFFu, incl, d); if (lane >= d) incl += v; }
    const int wb = reinterpret_cast<const uint16_t*>(blk + 128)[warp];
    return min(wb + incl - lenb, capb);
}

__device__ __forceinline__ void raw_prep(const uint8_t* p, uint32_t* rh, uint32_t* rl) {
    const uint4 rr = *reinterpret_cast<const uint4*>(p);
    const uint32_t rv[4] = {rr.x, rr.y, rr.z, rr.w};
    #pragma unroll
    for (int j = 0; j < 4; ++j) { rh[j] = rv[j] & 0xF0F0F0F0u; rl[j] = (rv[j] << 4) & 0xF0F0F0F0u; }
}
// 16 words of step A (forward) and of step B (backward), interleaved; F converts a word (bf2_x2p120 or e4m3_pair)
#define PK_W2(F, OA, OB, W) OA[W] = F(da.word<W>(sL, ra_h, ra_l)); OB[W] = F(db.word<W>(sL, rb_h, rb_l));
#define PK_STEP2(F, OA, OB) PK_W2(F, OA, OB, 0) PK_W2(F, OA, OB, 1) PK_W2(F, OA, OB, 2) PK_W2(F, OA, OB, 3) \
    PK_W2(F, OA, OB, 4) PK_W2(F, OA, OB, 5) PK_W2(F, OA, OB, 6) PK_W2(F, OA, OB, 7) PK_W2(F, OA, OB, 8) PK_W2(F, OA, OB, 9) \
    PK_W2(F, OA, OB, 10) PK_W2(F, OA, OB, 11) PK_W2(F, OA, OB, 12) PK_W2(F, OA, OB, 13) PK_W2(F, OA, OB, 14) PK_W2(F, OA, OB, 15)

template<int NT> struct PKCfg {
    static constexpr int XST = NT * 8 * PK_XSTRIDE;
    static constexpr int SST = 16;
};
__host__ __device__ __forceinline__ int estg_of(int mode, int capb) { return mode == 0 ? capb + PK_SLACK : 16384; }
__host__ __device__ __forceinline__ int rstg_of(int mode) { return mode == 0 ? 8192 : 0; }
static int64_t smem_total(int mode, int nt, int stages, int capb) {
    const int xst = nt * 8 * PK_XSTRIDE;
    int64_t s = (int64_t)stages * (estg_of(mode, capb) + rstg_of(mode) + xst + 16);
    if (mode == 0) s += PK_LUTN * 4 + PK_OFFMAX * 4;
    return s;
}

__device__ __forceinline__ int cta_of(long long u, long long U, int G) { return (int)(((u + 1) * G - 1) / U); }
__device__ __forceinline__ long long start_of(int c, long long U, int G) { return (long long)c * U / G; }

template<int MODE, int NT, int STAGES>
__global__ void __launch_bounds__(128, 1) pk_gemv(PKP p) {
    constexpr int MT = 2, CR = 128, WN = 4;
    constexpr int XST = PKCfg<NT>::XST, SST = PKCfg<NT>::SST;
    const int ESTG = estg_of(MODE, p.capb), RSTG = rstg_of(MODE);
    extern __shared__ __align__(128) uint8_t smem[];
    uint8_t* sE = smem;
    uint8_t* sR = sE + STAGES * ESTG;
    uint8_t* sX = sR + STAGES * RSTG;
    uint8_t* sS = sX + STAGES * XST;
    uint32_t* sL = reinterpret_cast<uint32_t*>(sS + STAGES * SST);
    uint32_t* sO = sL + PK_LUTN;
    __shared__ int s_old;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, tig = lane & 3;
    const int c = blockIdx.x;
    const long long U = p.U; const int G = p.G, KT = p.KT, M = p.M, K = p.K;
    if (c >= G) return;
    const long long u0 = start_of(c, U, G), u1 = start_of(c + 1, U, G);
    const int n = (int)(u1 - u0);
    if (MODE == 0) {
        for (int i = tid; i <= n && i < PK_OFFMAX; i += WN * 32) sO[i] = p.toff[u0 + i];
        for (int i = tid; i < PK_LUTN; i += WN * 32) sL[i] = p.lut[i];
        __syncthreads();
    }

    int ir = (int)(u0 / KT), ikt = (int)(u0 - (long long)ir * KT); long long iu = u0;
    auto issue = [&](int st) {
        const int r = ir, kt = ikt; const long long u = iu;
        if (++ikt == KT) { ikt = 0; ++ir; }
        ++iu;
        const uint32_t dE = smem_u32(sE + st * ESTG);
        if (MODE == 0) {
            const int ui = (int)(u - u0);
            long long b0 = sO[ui], b1 = sO[ui + 1];
            b0 = min(b0 & ~15LL, p.Eb); b1 = min(max(b1, b0), p.Eb);
            const int nch = (int)min((b1 - b0) >> 4, (long long)(p.capb >> 4));
            for (int q = tid; q < nch; q += WN * 32) cp16(dE + q * 16, p.E + b0 + q * 16);
            const uint32_t dR = smem_u32(sR + st * RSTG);
            const uint8_t* gR = p.R + (size_t)u * 8192;
            #pragma unroll
            for (int q = tid; q < 512; q += WN * 32) cp16(dR + q * 16, gR + q * 16);
        } else {
            const uint8_t* gC = p.E + (size_t)u * 16384;
            #pragma unroll
            for (int q = tid; q < 1024; q += WN * 32) cp16(dE + q * 16, gC + q * 16);
        }
        const uint8_t* gX = reinterpret_cast<const uint8_t*>(p.X) + (size_t)kt * 256;
        const uint32_t dX = smem_u32(sX + st * XST);
        for (int q = tid; q < M * 16; q += WN * 32) {
            const int row = q >> 4, ch = q & 15;
            cp16(dX + row * PK_XSTRIDE + ch * 16, gX + (size_t)row * K * 2 + ch * 16);
        }
        if (tid == 0) cp4(smem_u32(sS + st * SST), p.S + (size_t)r * KT + kt);
    };

    #pragma unroll
    for (int i = 0; i < STAGES - 1; ++i) { if (i < n) issue(i); cp_commit(); }
    for (int i = tid; i < STAGES * 8 * NT * (PK_XSTRIDE / 16); i += WN * 32) {   // zero token rows >= M (never loaded)
        const int stg = i / (8 * NT * (PK_XSTRIDE / 16)), rem = i - stg * (8 * NT * (PK_XSTRIDE / 16));
        const int row = rem / (PK_XSTRIDE / 16);
        if (row >= M) reinterpret_cast<uint4*>(sX + stg * XST)[rem] = make_uint4(0, 0, 0, 0);
    }

    float acc[MT][NT][4];
    #pragma unroll
    for (int m = 0; m < MT; ++m)
        #pragma unroll
        for (int t = 0; t < NT; ++t) { acc[m][t][0] = acc[m][t][1] = acc[m][t][2] = acc[m][t][3] = 0.f; }
    float s_prev = 1.f;
    int kt_start = 0;
    int r = (int)(u0 / KT), kt = (int)(u0 - (long long)r * KT);
    const int r_first = r;
    int st = 0, st_issue = (STAGES - 1) % STAGES;
    const int wrow = warp * 16 * MT;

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
        const float s = reinterpret_cast<const float*>(sS + st * SST)[0];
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
        const uint8_t* bE = sE + st * ESTG;
        const uint8_t* bR = sR + st * RSTG;
        const uint8_t* bX = sX + st * XST;
        uint32_t af[2][MT][16];                              // [h][m][4 q + r]
        if (MODE == 0) {
            LaneDec da; LaneDecB db;
            int off, end; lane_range(bE, tid, p.capb, off, end);
            da.init(bE, off); db.init(bE, end);
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                uint32_t ra_h[4], ra_l[4], rb_h[4], rb_l[4];
                raw_prep(bR + (m * 128 + tid) * 16, ra_h, ra_l);          // step c = m (h = 0, forward chain)
                raw_prep(bR + ((2 + m) * 128 + tid) * 16, rb_h, rb_l);    // step c = 2 + m (h = 1, backward chain)
                PK_STEP2(bf2_x2p120, af[0][m], af[1][m])
            }
        } else {
            #pragma unroll
            for (int h = 0; h < 2; ++h)
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    const int cs = h * 2 + m;
                    const uint4 c0 = *reinterpret_cast<const uint4*>(bE + ((cs * 2 + 0) * 128 + tid) * 16);
                    const uint4 c1 = *reinterpret_cast<const uint4*>(bE + ((cs * 2 + 1) * 128 + tid) * 16);
                    const uint32_t cv[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) conv4_twin(cv[j], af[h][m][(j >> 1) * 4 + (j & 1)], af[h][m][(j >> 1) * 4 + 2 + (j & 1)]);
                }
        }
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const uint8_t* xr = bX + (t * 8 + g) * PK_XSTRIDE + h * 128 + tig * 32;
                const uint4 x0 = *reinterpret_cast<const uint4*>(xr), x1 = *reinterpret_cast<const uint4*>(xr + 16);
                const uint32_t xb[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
                #pragma unroll
                for (int q = 0; q < 4; ++q)
                    #pragma unroll
                    for (int m = 0; m < MT; ++m) mma16816(acc[m][t], &af[h][m][4 * q], xb[2 * q], xb[2 * q + 1]);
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

// ---------------------------------------------------------------- packed -> row-major E4M3 codes [N, K]
__device__ __forceinline__ uint32_t e4m3_pair(uint32_t wd) {   // BF16-position word -> E4M3 bytes at 0 (lo) and 2 (hi)
    return ((wd >> 4) & 0x007F007Fu) | ((wd >> 8) & 0x00800080u);
}

__global__ void __launch_bounds__(128) pk_decode(const uint8_t* E, const uint32_t* toff, const uint8_t* R, const uint32_t* lut,
                                                 uint8_t* out, int N, int K, long long T, long long Eb, int capb,
                                                 uint32_t* sinkbuf, int sink) {
    extern __shared__ __align__(128) uint8_t smem[];
    uint32_t* sL = reinterpret_cast<uint32_t*>(smem);
    uint8_t* sR = smem + PK_LUTN * 4;
    uint8_t* sE = sR + 8192;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, tig = lane & 3;
    for (int i = tid; i < PK_LUTN; i += 128) sL[i] = lut[i];
    const int KT = K / 128;
    uint32_t xacc = 0;
    for (long long t = blockIdx.x; t < T; t += gridDim.x) {
        long long b0 = toff[t], b1 = toff[t + 1];
        b0 = min(b0 & ~15LL, Eb); b1 = min(max(b1, b0), Eb);
        const int nch = (int)min((b1 - b0) >> 4, (long long)(capb >> 4));
        for (int q = tid; q < nch; q += 128) cp16(smem_u32(sE + q * 16), E + b0 + q * 16);
        #pragma unroll
        for (int q = tid; q < 512; q += 128) cp16(smem_u32(sR + q * 16), R + (size_t)t * 8192 + q * 16);
        cp_commit(); cp_wait<0>();
        __syncthreads();
        const int rt = (int)(t / KT), kt = (int)(t - (long long)rt * KT);
        LaneDec da; LaneDecB db;
        int off, end; lane_range(sE, tid, capb, off, end);
        da.init(sE, off); db.init(sE, end);
        #pragma unroll
        for (int m = 0; m < 2; ++m) {
            uint32_t ra_h[4], ra_l[4], rb_h[4], rb_l[4];
            raw_prep(sR + (m * 128 + tid) * 16, ra_h, ra_l);
            raw_prep(sR + ((2 + m) * 128 + tid) * 16, rb_h, rb_l);
            uint32_t ta[16], tb[16];
            PK_STEP2(e4m3_pair, ta, tb)
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint32_t* tw = h ? tb : ta;
                #pragma unroll
                for (int rs = 0; rs < 2; ++rs) {
                    const int row = rt * 128 + 32 * warp + 16 * m + g + 8 * rs;
                    uint4 o;
                    o.x = __byte_perm(tw[0 + rs], tw[2 + rs], 0x6420);  o.y = __byte_perm(tw[4 + rs], tw[6 + rs], 0x6420);
                    o.z = __byte_perm(tw[8 + rs], tw[10 + rs], 0x6420); o.w = __byte_perm(tw[12 + rs], tw[14 + rs], 0x6420);
                    if (sink) xacc ^= o.x ^ o.y ^ o.z ^ o.w;
                    else *reinterpret_cast<uint4*>(out + (size_t)row * K + (size_t)kt * 128 + h * 64 + tig * 16) = o;
                }
            }
        }
        __syncthreads();
    }
    if (sink) sinkbuf[(size_t)blockIdx.x * 128 + tid] = xacc;
}

// ---------------------------------------------------------------- host launchers (re-check every bound, return < 0)
#ifndef PK_STANDALONE
template<int MODE, int NT, int ST> static int64_t run_t(const PKP& p, int64_t smem, cudaStream_t st, bool occ_only) {
    static bool done = false;
    if (!done) {
        if (cudaFuncSetAttribute(pk_gemv<MODE, NT, ST>, cudaFuncAttributeMaxDynamicSharedMemorySize, PK_SMEM_MAX) != cudaSuccess) return -3;
        done = true;
    }
    if (occ_only) {
        int nb = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, pk_gemv<MODE, NT, ST>, 128, (size_t)smem) != cudaSuccess) return -3;
        return nb;
    }
    pk_gemv<MODE, NT, ST><<<p.G, 128, (size_t)smem, st>>>(p);
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}
template<int MODE> static int64_t disp(const PKP& p, int nt, int stages, int64_t smem, cudaStream_t st, bool occ) {
    if (stages == 2) { if (nt == 1) return run_t<MODE, 1, 2>(p, smem, st, occ); if (nt == 2) return run_t<MODE, 2, 2>(p, smem, st, occ);
                       if (nt == 8) return run_t<MODE, 8, 2>(p, smem, st, occ); }
    if (stages == 3) { if (nt == 1) return run_t<MODE, 1, 3>(p, smem, st, occ); if (nt == 2) return run_t<MODE, 2, 3>(p, smem, st, occ);
                       if (nt == 8) return run_t<MODE, 8, 3>(p, smem, st, occ); }
    if (stages == 4) { if (nt == 1) return run_t<MODE, 1, 4>(p, smem, st, occ); if (nt == 2) return run_t<MODE, 2, 4>(p, smem, st, occ);
                       if (nt == 8) return run_t<MODE, 8, 4>(p, smem, st, occ); }
    return -1;
}

// sizes: element counts of the tensors; Eb = bytes of E (mode 0: toff[T], validated on the host); occ = 1: query only
int64_t gemv(int64_t E, int64_t toff, int64_t R, int64_t lut, int64_t S, int64_t X, int64_t Y, int64_t ws, int64_t cnt,
             int64_t M, int64_t N, int64_t K, int64_t G, int64_t mode, int64_t nt, int64_t stages, int64_t capb,
             int64_t nE, int64_t ntoff, int64_t nR, int64_t nlut, int64_t nS, int64_t nX, int64_t nY, int64_t nws, int64_t ncnt,
             int64_t Eb, int64_t stream, int64_t occ) {
    if (!(mode == 0 || mode == 1) || !(nt == 1 || nt == 2 || nt == 8) || !(stages == 2 || stages == 3 || stages == 4)) return -1;
    if (mode == 0 && (capb < 16 || capb % 16 || capb > 65536)) return -1;
    if (mode == 1) capb = 16;
    const int64_t smem = smem_total((int)mode, (int)nt, (int)stages, (int)capb);
    if (smem > PK_SMEM_MAX) return -1;
    PKP p;
    if (!occ) {
        if (M < 1 || M > 8 * nt || N < 128 || N % 128 || K < 128 || K % 128 || N > (1 << 28) || K > (1 << 28)) return -1;
        const int64_t T = (N / 128) * (K / 128);
        if (nS < T || nX < M * K || nY < M * N || ncnt < N / 128 || nws < G * 2 * 128 * 8 * nt) return -1;
        if (G < 1 || G > T || G > (1 << 20)) return -1;
        if (mode == 0) {
            if (ntoff < T + 1 || nR < T * 8192 || nlut < PK_LUTN || Eb < 0 || nE < Eb) return -1;
            if ((T + G - 1) / G + 1 > PK_OFFMAX) return -1;
            if ((E | toff | R | lut) & 15) return -1;
            if (!E || !toff || !R || !lut) return -1;
        } else {
            if (nE < T * 16384 || (E & 15) || !E) return -1;
        }
        if ((S | X | Y | ws | cnt) & 15) return -1;
        if (!S || !X || !Y || !ws || !cnt) return -1;
        p.E = (const uint8_t*)E; p.toff = (const uint32_t*)toff; p.R = (const uint8_t*)R; p.lut = (const uint32_t*)lut;
        p.S = (const float*)S; p.X = (const __nv_bfloat16*)X; p.Y = (__nv_bfloat16*)Y; p.ws = (float*)ws; p.cnt = (int*)cnt;
        p.M = (int)M; p.N = (int)N; p.K = (int)K; p.KT = (int)(K / 128); p.G = (int)G; p.capb = (int)capb; p.U = T; p.Eb = Eb;
    }
    cudaStream_t st = (cudaStream_t)stream;
    return mode == 0 ? disp<0>(p, (int)nt, (int)stages, smem, st, occ != 0) : disp<1>(p, (int)nt, (int)stages, smem, st, occ != 0);
}

int64_t decode(int64_t E, int64_t toff, int64_t R, int64_t lut, int64_t out, int64_t N, int64_t K, int64_t capb, int64_t grid,
               int64_t nE, int64_t ntoff, int64_t nR, int64_t nlut, int64_t nout, int64_t Eb, int64_t stream, int64_t occ,
               int64_t sinkbuf, int64_t nsink, int64_t sink) {
    if (capb < 16 || capb % 16 || capb > 65536) return -1;
    const int64_t smem = PK_LUTN * 4 + 8192 + capb + PK_SLACK;
    static bool done = false;
    if (!done) {
        if (cudaFuncSetAttribute(pk_decode, cudaFuncAttributeMaxDynamicSharedMemorySize, PK_SMEM_MAX) != cudaSuccess) return -3;
        done = true;
    }
    if (occ) {
        int nb = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, pk_decode, 128, (size_t)smem) != cudaSuccess) return -3;
        return nb;
    }
    if (N < 128 || N % 128 || K < 128 || K % 128 || N > (1 << 28) || K > (1 << 28)) return -1;
    const int64_t T = (N / 128) * (K / 128);
    if (ntoff < T + 1 || nR < T * 8192 || nlut < PK_LUTN || nout < N * K || Eb < 0 || nE < Eb) return -1;
    if ((E | toff | R | lut | out) & 15) return -1;
    if (!E || !toff || !R || !lut || !out || grid < 1 || grid > (1 << 20)) return -1;
    if (sink && (!sinkbuf || (sinkbuf & 15) || nsink < grid * 128)) return -1;
    pk_decode<<<(int)grid, 128, (size_t)smem, (cudaStream_t)stream>>>((const uint8_t*)E, (const uint32_t*)toff, (const uint8_t*)R,
        (const uint32_t*)lut, (uint8_t*)out, (int)N, (int)K, T, Eb, (int)capb, (uint32_t*)sinkbuf, sink ? 1 : 0);
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}
#endif

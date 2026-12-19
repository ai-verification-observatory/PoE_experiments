// pk4 kernels (2026-11-14 17:15 CET). Format PK4: pk4.py header. Prefill only:
// p4_decode turns a PK4 tensor into row-major E4M3 codes [N, K] in HBM (one pass per layer, then the unchanged FP8 GEMM).
//   CTA = 8 warps sharing one 32 KB shared-memory LUT (16384 u16 entries: byte | length << 8, 14-bit index).
//   One warp decodes one 128 x 128 tile (grid-stride over tiles by warp). Lane l decodes one chain of 512 codes: step
//   j = 0..31 gives the 16 codes of row 4 j + (l >> 3), columns 16 (l & 7) .. + 15 (one 16-byte store; the warp's 32
//   stores per step cover 4 full 128-byte rows). Stream p = l >> 1 holds two chains: lane 2 p reads it forward from its
//   start, lane 2 p + 1 backward from its end. Both directions run the same instructions: the backward lane reads its
//   words in descending order and bit-reverses each (BREV), which turns it into a forward LSB-first reader of the
//   reversed bit sequence; the backward code bits are stored MSB-first downward, so they come out in code order.
//   Stream bytes are read straight from global memory (ld.global.nc, 16-byte loads) into a two-chunk register queue
//   (cur, nxt): one chunk is consumed while the next is in flight. No shared-memory staging of the stream.
// Bounds: every global read is inside its buffer for ANY stream content: 16-byte chunk indices are clamped to
// [0, n16 - 1] (the E buffer is n16 * 16 bytes, padded on the host), header bytes are read with clamped byte indices,
// toff is read at t and t + 1 <= T; LUT indices are 14-bit; output addresses depend only on (t, lane, j) and the
// validated N, K. The host validates every offset, header and stream and decodes every chain against the original
// codes before any launch (pk4.py validate, host_decode_check); the launcher re-checks sizes and alignment.
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define P4_LMAX 14
#define P4_LUTN (1 << P4_LMAX)
#define P4_HDR 18                 // tile header: u16 base, 16 x u8 stream length deltas
#define P4_WARPS 8

__device__ __forceinline__ uint4 ld16(const uint4* E16, long long i, long long n16m1) {
    i = min(max(i, 0LL), n16m1);
    return __ldg(E16 + i);
}
__device__ __forceinline__ uint32_t ldb(const uint8_t* E, long long i, long long nEm1) {
    i = min(max(i, 0LL), nEm1);
    return (uint32_t)__ldg(E + i);
}

// one decode chain: 64-bit window, LSB-first; o = bits consumed from the bottom (o <= 45 at a lookup: refill to o < 32
// after every second lookup, codes <= 14 bits). Words come from a two-chunk register queue in direction dir (+1 / -1);
// rev: bit-reverse each word (backward chains).
struct Chain {
    uint64_t win; int o; uint4 cur, nxt; int qi, dir; long long p; uint32_t rev;
    __device__ __forceinline__ uint32_t fetch(const uint4* E16, long long n16m1) {
        uint32_t w = qi == 0 ? cur.x : qi == 1 ? cur.y : qi == 2 ? cur.z : cur.w;
        w = rev ? __brev(w) : w;
        qi += dir;
        if ((unsigned)qi > 3u) { cur = nxt; nxt = ld16(E16, p, n16m1); p += dir; qi -= 4 * dir; }
        return w;
    }
    // wstart: index of the first u32 word (may be negative: clamped reads), o0: bits to skip in it
    __device__ __forceinline__ void init(const uint4* E16, long long n16m1, long long wstart, int o0, int d, uint32_t r) {
        dir = d; rev = r;
        const long long a = wstart >> 2;
        cur = ld16(E16, a, n16m1); nxt = ld16(E16, a + dir, n16m1); p = a + 2 * dir; qi = (int)(wstart & 3);
        const uint32_t w0 = fetch(E16, n16m1), w1 = fetch(E16, n16m1);
        win = (uint64_t)w0 | ((uint64_t)w1 << 32); o = o0;
    }
    template<int ODD> __device__ __forceinline__ uint32_t sym(const uint16_t* lut, const uint4* E16, long long n16m1) {
        const uint32_t ent = lut[(uint32_t)(win >> o) & (P4_LUTN - 1)];
        o += (int)(ent >> 8);
        if (ODD) {
            if (o >= 32) { win = (win >> 32) | ((uint64_t)fetch(E16, n16m1) << 32); o -= 32; }
        }
        return ent;
    }
};

__device__ __forceinline__ uint32_t pack4(uint32_t e0, uint32_t e1, uint32_t e2, uint32_t e3) {
    return __byte_perm(__byte_perm(e0, e1, 0x0040), __byte_perm(e2, e3, 0x0040), 0x5410);
}

__global__ void __launch_bounds__(P4_WARPS * 32) p4_decode(const uint8_t* E, long long n16, const uint32_t* toff,
        const uint16_t* lut, uint8_t* out, int N, int K, long long T, long long Eb, uint32_t* sinkbuf, int sink) {
    __shared__ __align__(16) uint16_t sL[P4_LUTN];
    for (int i = threadIdx.x; i < P4_LUTN / 2; i += P4_WARPS * 32)
        reinterpret_cast<uint32_t*>(sL)[i] = reinterpret_cast<const uint32_t*>(lut)[i];
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const long long nw = (long long)gridDim.x * P4_WARPS;
    const uint4* E16 = reinterpret_cast<const uint4*>(E);
    const long long n16m1 = n16 - 1, nEm1 = n16 * 16 - 1;
    const int KT = K / 128;
    uint32_t xacc = 0;
    for (long long t = (long long)blockIdx.x * P4_WARPS + warp; t < T; t += nw) {
        const long long b0 = min((long long)toff[t], Eb);
        const long long b1 = min(max((long long)toff[t + 1], b0), Eb);
        const int base = (int)(ldb(E, b0, nEm1) | (ldb(E, b0 + 1, nEm1) << 8));
        const int len = base + (int)ldb(E, b0 + 2 + (lane >> 1), nEm1);
        int incl = (lane & 1) ? 0 : len;                 // inclusive prefix over the 16 streams (even lanes carry them)
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(0xFFFFFFFFu, incl, d); if (lane >= d) incl += v; }
        Chain c;
        if (lane & 1) {                                  // backward: from the stream end, descending words
            const long long e = min(b0 + P4_HDR + incl, b1);
            const long long tb = 8 * e;
            const long long wt = (tb - 1) >> 5;           // word holding the last stream bit
            c.init(E16, n16m1, wt, (int)(32 - (tb - 32 * wt)), -1, 1u);
        } else {                                         // forward: from the stream start
            const long long s = min(b0 + P4_HDR + incl - len, b1);
            c.init(E16, n16m1, s >> 2, (int)(s & 3) * 8, 1, 0u);
        }
        const int rt = (int)(t / KT), kt = (int)(t - (long long)rt * KT);
        uint8_t* ob = out + ((size_t)rt * 128 + (size_t)(lane >> 3)) * (size_t)K + (size_t)kt * 128 + (size_t)(lane & 7) * 16;
        #pragma unroll 1
        for (int j = 0; j < 32; ++j) {
            uint32_t e[16];
            #pragma unroll
            for (int i = 0; i < 16; i += 2) {
                e[i] = c.sym<0>(sL, E16, n16m1);
                e[i + 1] = c.sym<1>(sL, E16, n16m1);
            }
            uint4 o4;
            o4.x = pack4(e[0], e[1], e[2], e[3]);   o4.y = pack4(e[4], e[5], e[6], e[7]);
            o4.z = pack4(e[8], e[9], e[10], e[11]); o4.w = pack4(e[12], e[13], e[14], e[15]);
            if (sink) xacc ^= o4.x ^ o4.y ^ o4.z ^ o4.w;
            else *reinterpret_cast<uint4*>(ob + (size_t)4 * j * (size_t)K) = o4;
        }
    }
    if (sink) sinkbuf[(size_t)blockIdx.x * (P4_WARPS * 32) + threadIdx.x] = xacc;
}

// host launcher: re-checks every size and alignment, returns < 0 without launching on any mismatch; occ = 1: query only
int64_t decode(int64_t E, int64_t nE, int64_t toff, int64_t ntoff, int64_t lut, int64_t nlut, int64_t out, int64_t nout,
               int64_t N, int64_t K, int64_t Eb, int64_t grid, int64_t stream, int64_t occ, int64_t sinkbuf, int64_t nsink,
               int64_t sink) {
    if (occ) {
        int nb = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, p4_decode, P4_WARPS * 32, 0) != cudaSuccess) return -3;
        return nb;
    }
    if (N < 128 || N % 128 || K < 128 || K % 128 || N > (1 << 28) || K > (1 << 28)) return -1;
    const int64_t T = (N / 128) * (K / 128);
    if (nE < 64 || nE % 16 || Eb < 0 || Eb > nE - 32 || ntoff < T + 1 || nlut < P4_LUTN || nout < N * K) return -1;
    if ((E | toff | lut | out) & 15) return -1;
    if (!E || !toff || !lut || !out || grid < 1 || grid > (1 << 20)) return -1;
    if (sink && (!sinkbuf || (sinkbuf & 15) || nsink < grid * P4_WARPS * 32)) return -1;
    p4_decode<<<(int)grid, P4_WARPS * 32, 0, (cudaStream_t)stream>>>((const uint8_t*)E, nE / 16, (const uint32_t*)toff,
        (const uint16_t*)lut, (uint8_t*)out, (int)N, (int)K, T, Eb, (uint32_t*)sinkbuf, sink ? 1 : 0);
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

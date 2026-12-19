// pk8 kernels (2026-11-14 17:45 CET) = pk7 kernels with CTAs of 16 warps instead of 8
// (one 32 KB LUT per 16 warps; 96 KB of shared memory per CTA, 2 CTAs = 32 warps per SM instead of pk7's 3 x 8 = 24).
// Everything else unchanged. pk7's description follows (P7_* names kept).
// pk7 kernels (2026-11-14 17:40 CET). Format PK4 (unchanged; pk4.py header). Prefill only:
// p8_decode = pk6's p6_decode with branch-free refills and a warp-uniform prefetch schedule. Why: in pk6 (SASS) every
// refill and every 16-byte chunk switch was a divergent branch; with 32 lanes some lane almost always takes it, so the
// warp executed the whole refill + cp.async + wait body after every second code (~27 instructions per code; decoder
// ~0.7 T codes/s, compute-bound: sink = decode).
//   Ring: 8 slots of 16 bytes per chain (layout [slot][thread][16 B], 4 KB per slot per CTA); absolute 16-byte chunk c
//   lives in slot c & 7. aw = absolute index of the next u32 word to fetch (forward: ascending; backward: descending,
//   each word bit-reversed). Refill (after every second code): ALWAYS read word aw from the ring (ld.shared), then
//   select it into the window if o >= 32 (no branch).
//   Prefetch: once per step of 16 codes (a warp-uniform point) each lane issues, predicated, up to 3 chunks so that
//   chunks cur .. cur + 7 (cur = chunk of word aw) are issued, commits one group (empty groups allowed) and waits until
//   at most 2 groups are pending. A step consumes at most 8 words (8 refills), so the chunks a step needs (cur .. cur + 2)
//   were issued at least two steps earlier and have landed. Tile start: 8 chunks issued, wait for all (one latency per
//   tile); tile end: wait for all (no prefetch writes into a ring reused by the next tile).
//   CTA = 8 warps; dynamic shared memory 64 KB = LUT 32 KB (16384 u16 = byte | length << 8) + ring 32 KB.
//   One warp per 128 x 128 tile, lane l = one chain of 512 codes (stream l >> 1: lane 2 p forward from the start,
//   lane 2 p + 1 backward from the end), as pk4 and pk6.
// Bounds: as pk4. Every global read is inside its buffer for ANY stream content (16-byte chunk indices clamped to
// [0, n16 - 1] before each cp.async, header bytes read with clamped indices, toff read at t and t + 1 <= T); ring
// addresses depend only on (thread, (aw >> 2) & 7, aw & 3); LUT indices are 14-bit; output addresses depend only on
// (t, lane, j) and the validated N, K. The host validates every offset and header and decodes every chain against the
// original codes before any launch; the launcher re-checks sizes and alignment (and n16 < 2^27 for int indices).
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define P7_LMAX 14
#define P7_LUTN (1 << P7_LMAX)
#define P7_HDR 18
#define P7_WARPS 16
#define P7_T (P7_WARPS * 32)
#define P7_RSTRIDE (P7_T * 16)                    // bytes per ring slot (all threads of the CTA)
#define P7_SMEM (P7_LUTN * 2 + 8 * P7_RSTRIDE)    // 98304

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp16(uint32_t dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template<int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ uint32_t lds32(uint32_t a) {
    uint32_t v; asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(a) : "memory"); return v;
}
__device__ __forceinline__ uint32_t ldb(const uint8_t* E, long long i, long long nEm1) {
    i = min(max(i, 0LL), nEm1);
    return (uint32_t)__ldg(E + i);
}

struct Chain {
    uint64_t win; int o, aw, ni, dir; uint32_t rev, rb;
    __device__ __forceinline__ uint32_t word() const {
        const uint32_t w = lds32(rb + (uint32_t)((aw >> 2) & 7) * P7_RSTRIDE + (uint32_t)(aw & 3) * 4);
        return rev ? __brev(w) : w;
    }
    __device__ __forceinline__ void issue(const uint4* E16, int n16m1) {
        cp16(rb + (uint32_t)(ni & 7) * P7_RSTRIDE, E16 + min(max(ni, 0), n16m1)); ni += dir;
    }
    __device__ __forceinline__ void init(const uint4* E16, int n16m1, int wstart, int o0, int d, uint32_t r, uint32_t rb_) {
        dir = d; rev = r; rb = rb_; aw = wstart; ni = wstart >> 2;
        #pragma unroll
        for (int u = 0; u < 8; ++u) issue(E16, n16m1);
        cp_commit(); cp_wait<0>();
        const uint32_t w0 = word(); aw += dir;
        const uint32_t w1 = word(); aw += dir;
        win = (uint64_t)w0 | ((uint64_t)w1 << 32); o = o0;
    }
    // warp-uniform point (once per 16 codes): keep chunks cur .. cur + 7 issued; at most 2 groups pending afterwards
    __device__ __forceinline__ void prefetch(const uint4* E16, int n16m1) {
        const int cur = aw >> 2;
        #pragma unroll
        for (int u = 0; u < 3; ++u) {
            if ((ni - cur) * dir <= 7) issue(E16, n16m1);
        }
        cp_commit(); cp_wait<2>();
    }
    template<int ODD> __device__ __forceinline__ uint32_t sym(const uint16_t* lut) {
        const uint32_t ent = lut[(uint32_t)(win >> o) & (P7_LUTN - 1)];
        o += (int)(ent >> 8);
        if (ODD) {
            const uint32_t w = word();
            const bool tk = o >= 32;
            win = tk ? ((win >> 32) | ((uint64_t)w << 32)) : win;
            o = tk ? o - 32 : o;
            aw = tk ? aw + dir : aw;
        }
        return ent;
    }
};

__device__ __forceinline__ uint32_t pack4(uint32_t e0, uint32_t e1, uint32_t e2, uint32_t e3) {
    return __byte_perm(__byte_perm(e0, e1, 0x0040), __byte_perm(e2, e3, 0x0040), 0x5410);
}

__global__ void __launch_bounds__(P7_T) p8_decode(const uint8_t* E, int n16, const uint32_t* toff,
        const uint16_t* lut, uint8_t* out, int N, int K, long long T, long long Eb, uint32_t* sinkbuf, int sink) {
    extern __shared__ __align__(128) uint8_t smem[];
    uint16_t* sL = reinterpret_cast<uint16_t*>(smem);
    for (int i = threadIdx.x; i < P7_LUTN / 2; i += P7_T)
        reinterpret_cast<uint32_t*>(sL)[i] = reinterpret_cast<const uint32_t*>(lut)[i];
    __syncthreads();
    const uint32_t rb = smem_u32(smem + P7_LUTN * 2) + threadIdx.x * 16;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const long long nw = (long long)gridDim.x * P7_WARPS;
    const uint4* E16 = reinterpret_cast<const uint4*>(E);
    const int n16m1 = n16 - 1;
    const long long nEm1 = (long long)n16 * 16 - 1;
    const int KT = K / 128;
    uint32_t xacc = 0;
    for (long long t = (long long)blockIdx.x * P7_WARPS + warp; t < T; t += nw) {
        const long long b0 = min((long long)toff[t], Eb);
        const long long b1 = min(max((long long)toff[t + 1], b0), Eb);
        const int base = (int)(ldb(E, b0, nEm1) | (ldb(E, b0 + 1, nEm1) << 8));
        const int len = base + (int)ldb(E, b0 + 2 + (lane >> 1), nEm1);
        int incl = (lane & 1) ? 0 : len;
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(0xFFFFFFFFu, incl, d); if (lane >= d) incl += v; }
        long long ws; int o0;
        if (lane & 1) {
            const long long e = min(b0 + P7_HDR + incl, b1);
            const long long tb = 8 * e, wt = (tb - 1) >> 5;
            ws = wt; o0 = (int)(32 - (tb - 32 * wt));
        } else {
            const long long s = min(b0 + P7_HDR + incl - len, b1);
            ws = s >> 2; o0 = (int)(s & 3) * 8;
        }
        Chain c;
        c.init(E16, n16m1, (int)ws, o0, (lane & 1) ? -1 : 1, (uint32_t)(lane & 1), rb);
        const int rt = (int)(t / KT), kt = (int)(t - (long long)rt * KT);
        uint8_t* ob = out + ((size_t)rt * 128 + (size_t)(lane >> 3)) * (size_t)K + (size_t)kt * 128 + (size_t)(lane & 7) * 16;
        #pragma unroll 1
        for (int j = 0; j < 32; ++j) {
            c.prefetch(E16, n16m1);
            uint32_t e[16];
            #pragma unroll
            for (int i = 0; i < 16; i += 2) {
                e[i] = c.sym<0>(sL);
                e[i + 1] = c.sym<1>(sL);
            }
            uint4 o4;
            o4.x = pack4(e[0], e[1], e[2], e[3]);   o4.y = pack4(e[4], e[5], e[6], e[7]);
            o4.z = pack4(e[8], e[9], e[10], e[11]); o4.w = pack4(e[12], e[13], e[14], e[15]);
            if (sink) xacc ^= o4.x ^ o4.y ^ o4.z ^ o4.w;
            else *reinterpret_cast<uint4*>(ob + (size_t)4 * j * (size_t)K) = o4;
        }
        cp_wait<0>();                                    // no prefetch may land in the ring after the next tile's init
    }
    cp_wait<0>();
    if (sink) sinkbuf[(size_t)blockIdx.x * P7_T + threadIdx.x] = xacc;
}

// host launcher: re-checks every size and alignment, returns < 0 without launching on any mismatch; occ = 1: query only
int64_t decode(int64_t E, int64_t nE, int64_t toff, int64_t ntoff, int64_t lut, int64_t nlut, int64_t out, int64_t nout,
               int64_t N, int64_t K, int64_t Eb, int64_t grid, int64_t stream, int64_t occ, int64_t sinkbuf, int64_t nsink,
               int64_t sink) {
    static bool done = false;
    if (!done) {
        if (cudaFuncSetAttribute(p8_decode, cudaFuncAttributeMaxDynamicSharedMemorySize, P7_SMEM) != cudaSuccess) return -3;
        done = true;
    }
    if (occ) {
        int nb = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, p8_decode, P7_T, P7_SMEM) != cudaSuccess) return -3;
        return nb;
    }
    if (N < 128 || N % 128 || K < 128 || K % 128 || N > (1 << 28) || K > (1 << 28)) return -1;
    const int64_t T = (N / 128) * (K / 128);
    if (nE < 64 || nE % 16 || nE / 16 >= (1LL << 27) || Eb < 0 || Eb > nE - 32 || ntoff < T + 1 || nlut < P7_LUTN || nout < N * K) return -1;
    if ((E | toff | lut | out) & 15) return -1;
    if (!E || !toff || !lut || !out || grid < 1 || grid > (1 << 20)) return -1;
    if (sink && (!sinkbuf || (sinkbuf & 15) || nsink < grid * P7_T)) return -1;
    p8_decode<<<(int)grid, P7_T, P7_SMEM, (cudaStream_t)stream>>>((const uint8_t*)E, (int)(nE / 16), (const uint32_t*)toff,
        (const uint16_t*)lut, (uint8_t*)out, (int)N, (int)K, T, Eb, (uint32_t*)sinkbuf, sink ? 1 : 0);
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

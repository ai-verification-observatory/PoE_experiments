// SPDX-License-Identifier: Apache-2.0
// Adapted from the lane-chain benchmark for the one-round measurement.
// The unmodified mode-15 header retains its original notices in ../../../lane_chain/.
#include "../../../lane_chain/lane_chain_kernels.cuh"
#include <cstdio>
#include <cstring>

namespace {
constexpr u32 lanes = 4224, groups = 8, record_bytes = lanes * 16;
constexpr u32 width = 16, returned_bytes = 32;
static_assert(lanes % groups == 0 && record_bytes == 67584);
struct State {
    ChainArgs a{};
    cudaStream_t stream{};
    cudaEvent_t start{}, stop{};
    unsigned char *region{};
    u32 *host{};
    bool ready = false;
};
State s;
int fail(cudaError_t code, int lineno) {
    std::fprintf(stderr, "one_round.cu line %d, CUDA error %s\n", lineno, cudaGetErrorString(code));
    return int(code);
}
#define CHECK(expr)                                                                                \
    do {                                                                                           \
        cudaError_t e = (expr);                                                                    \
        if (e != cudaSuccess)                                                                      \
            return fail(e, __LINE__);                                                              \
    } while (0)

// Public, indexable synthetic benchmark data. Replace both non-finite E4M3 codes.
__global__ void fill_e4m3(u64 *dest, u64 n, u64 seed) {
    for (u64 i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        u64 v = cc_mix64(i + seed);
#pragma unroll
        for (int j = 0; j < 8; ++j)
            if (((v >> (8 * j)) & 127ULL) == 127ULL)
                v ^= 1ULL << (8 * j);
        dest[i] = v;
    }
}

int run(uint64_t nonce, uint8_t *reply, float *gpu_ms) {
    if (!s.ready || !reply)
        return -1;
    auto &a = s.a;
    a.key = cc_mix64(u64(nonce) + CC_GOLD);
    if (gpu_ms)
        CHECK(cudaEventRecord(s.start, s.stream));
    cc_chain<width, 15, false, 4, 8><<<lanes / 8, 256, 0, s.stream>>>(a);
    CHECK(cudaGetLastError());
    if (gpu_ms)
        CHECK(cudaEventRecord(s.stop, s.stream));
    // The full kernel finishes before this same-stream copy. Every lane writes
    // its two-word record. Return the final two logical records, followed in
    // memory by the existing sticky bounds flag. No final reduction or BLAKE3.
    const auto *last_two =
        reinterpret_cast<const unsigned char *>(a.dig64) + record_bytes - returned_bytes;
    CHECK(cudaMemcpyAsync(s.host, last_two, returned_bytes + sizeof(u32), cudaMemcpyDeviceToHost,
                          s.stream));
    CHECK(cudaStreamSynchronize(s.stream));
    if (s.host[8])
        return -2;
    std::memcpy(reply, s.host, returned_bytes);
    if (gpu_ms)
        CHECK(cudaEventElapsedTime(gpu_ms, s.start, s.stop));
    return 0;
}
} // namespace

extern "C" int probe_close() {
    if (s.stream)
        CHECK(cudaStreamSynchronize(s.stream));
    if (s.start)
        CHECK(cudaEventDestroy(s.start));
    if (s.stop)
        CHECK(cudaEventDestroy(s.stop));
    if (s.host)
        CHECK(cudaFreeHost(s.host));
    if (s.a.out)
        CHECK(cudaFree(s.a.out));
    if (s.a.dig64)
        CHECK(cudaFree(s.a.dig64));
    if (s.a.qcnt)
        CHECK(cudaFree(s.a.qcnt));
    if (s.region)
        CHECK(cudaFree(s.region));
    if (s.stream)
        CHECK(cudaStreamDestroy(s.stream));
    s = {};
    return 0;
}

extern "C" int probe_init(const char *mode, uint64_t bytes, uint64_t seed) {
    if (s.stream || !mode || bytes < 1024 || bytes % 1024 || bytes / 128 >= (1ULL << 32))
        return -1;
    if (std::strcmp(mode, "one_round"))
        return -1;
    int count = 0;
    CHECK(cudaGetDeviceCount(&count));
    if (count != 1)
        return -1;
    CHECK(cudaSetDevice(0));
    size_t available = 0, total = 0;
    CHECK(cudaMemGetInfo(&available, &total));
    if (available < bytes + (1ULL << 30))
        return -1;
    CHECK(cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking));
    CHECK(cudaEventCreate(&s.start));
    CHECK(cudaEventCreate(&s.stop));
    CHECK(cudaMalloc(&s.region, bytes));
    CHECK(cudaMallocHost(&s.host, 36));
    auto &a = s.a;
    CHECK(cudaMalloc(&a.out, lanes * 8));
    CHECK(cudaMalloc(&a.dig64, record_bytes + sizeof(u32)));
    CHECK(cudaMalloc(&a.qcnt, (groups + 1) * 4));
    a.lanes = lanes;
    a.S = 1;
    a.err = reinterpret_cast<u32 *>(a.dig64) + record_bytes / sizeof(u32);
    a.base = s.region;
    a.nblk = bytes / 128;
    a.G = groups;
    a.Q = 1;
    CHECK(cudaMemsetAsync(a.err, 0, 4, s.stream));
    CHECK(cudaMemsetAsync(a.qcnt, 0, (groups + 1) * 4, s.stream));
    fill_e4m3<<<4096, 256, 0, s.stream>>>(reinterpret_cast<u64 *>(s.region), bytes / 8, seed);
    CHECK(cudaGetLastError());
    CHECK(cudaStreamSynchronize(s.stream));
    s.ready = true;
    return 0;
}

extern "C" int probe_run(uint64_t nonce, uint8_t *reply) {
    return run(nonce, reply, nullptr);
}

// Optional single CUDA event interval in milliseconds. probe_run deliberately skips events.
extern "C" int chain_timed(uint64_t nonce, uint8_t *reply, float *gpu_ms) {
    return run(nonce, reply, gpu_ms);
}

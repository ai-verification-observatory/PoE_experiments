#include "gpu.hpp"
#include "frame.cuh"
#include <stdexcept>
#include <string>

#define CK(expr)                                                                                   \
    do {                                                                                           \
        auto e = (expr);                                                                           \
        if (e != cudaSuccess)                                                                      \
            throw std::runtime_error(std::string(#expr) + ": " + cudaGetErrorString(e));           \
    } while (0)
using auth::Block;
using auth::Keys;
using auth::Scratch;
__device__ __forceinline__ U timer() {
    unsigned long long v;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(v));
    return v;
}
__device__ __forceinline__ W acquire(W *p) {
    W v;
    asm volatile("ld.acquire.sys.global.u32 %0,[%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ U acquire(U *p) {
    unsigned long long v;
    asm volatile("ld.acquire.sys.global.u64 %0,[%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void release(W *p, W v) {
    asm volatile("st.release.sys.global.u32 [%0],%1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void release(U *p, U v) {
    asm volatile("st.release.sys.global.u64 [%0],%1;" ::"l"(p), "l"((unsigned long long)v)
                 : "memory");
}

// Submit one of two immutable connected-UDP operations. Linux consumes the
// SQ on a dedicated kernel thread. No application thread services packets.
__device__ int operation(Ring r, W op, int bytes, U deadline) {
    release(r.sq_tail, op + 1);
    while (acquire(r.cq_tail) == op)
        if (timer() > deadline)
            return 1;
    volatile W *cqe = r.cqes + 4 * (op & r.mask);
    int ret = int(cqe[2]);
    if (ret != bytes)
        return ret < 0 ? ret : 2;
    if (cqe[0] != (op & 1))
        return 3;
    release(r.cq_head, op + 1);
    return 0;
}
__device__ void preload(Scratch &s, const Keys *keys) {
    for (int i = threadIdx.x; i < 256; i += 32)
        s.t[i] = keys->t[i];
    __syncwarp();
}
template <bool udp>
__global__ void serve(const Keys *keys, const Block *coeff, const W *data, Mail *box, Ring ring,
                      Status *status, Stamp *stamps, W n) {
    __shared__ Scratch s;
    preload(s, keys);
    for (W i = 0; i < n; i++) {
        int err = 0;
        U start = 0;
        if (!threadIdx.x) {
            U deadline = timer() + 8000000000ULL;
            if (udp)
                err = operation(ring, 2 * i, 40, deadline);
            else
                while (acquire(&box->request.ready) != U(i + 1)) {
                    if (timer() > deadline) {
                        err = 1;
                        break;
                    }
                }
            start = timer();
            if (err)
                status->code = err;
        }
        if (__any_sync(0xffffffff, err))
            return;
        if (!auth::answer(s, i + 1, box->request.frame, box->reply.frame, keys, coeff, data)) {
            if (!threadIdx.x)
                status->code = 4;
            return;
        }
        __threadfence_system();
        __syncwarp();
        if (!threadIdx.x) {
            U answer = timer();
            if (udp)
                err = operation(ring, 2 * i + 1, 72, answer + 8000000000ULL);
            else
                release(&box->reply.ready, U(i + 1));
            stamps[i] = Stamp{start, answer, timer()};
            status->count = i + 1;
            if (err)
                status->code = err;
        }
        if (__any_sync(0xffffffff, err))
            return;
    }
}
// Initialize the same deterministic GiB as the original probe. The responder
// kernel receives the data address and never receives the seed.
__global__ void fill(U *dst, U seed) {
    for (U i = U(blockIdx.x) * blockDim.x + threadIdx.x; i < (1ULL << 27);
         i += gridDim.x * blockDim.x) {
        U x = seed + (i + 1) * 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        dst[i] = x ^ (x >> 31);
    }
}
__global__ void verify(const Keys *keys, const Block *coeff, const W *data, W *in, W *out,
                       int *ok) {
    __shared__ Scratch s;
    preload(s, keys);
    int i = blockIdx.x;
    bool good = auth::answer(s, i + 1, in + 18 * i, out + 18 * i, keys, coeff, data);
    if (!threadIdx.x)
        ok[i] = good;
}
void Device::init(const unsigned char *raw, U seed, int n) {
    int devices;
    CK(cudaGetDeviceCount(&devices));
    if (devices != 1)
        throw std::runtime_error("Allocate exactly one visible GPU");
    int least, most;
    CK(cudaDeviceGetStreamPriorityRange(&least, &most));
    CK(cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, most));
    CK(cudaEventCreateWithFlags(&done, cudaEventBlockingSync | cudaEventDisableTiming));
    Keys h{};
    std::vector<Block> tab;
    auth::prepare(h, tab, raw);
    auto alloc = [&](void **dst, size_t bytes) { CK(cudaMallocAsync(dst, bytes, stream)); };
    alloc(&keys, sizeof(h));
    alloc(&coeff, tab.size() * sizeof(Block));
    alloc((void **)&data, 1ULL << 30);
    alloc((void **)&stamps, n * sizeof(Stamp));
    alloc((void **)&status, sizeof(Status));
    CK(cudaMemcpyAsync(keys, &h, sizeof(h), cudaMemcpyHostToDevice, stream));
    CK(cudaMemcpyAsync(coeff, tab.data(), tab.size() * sizeof(Block), cudaMemcpyHostToDevice,
                       stream));
    CK(cudaMemsetAsync(status, 0, sizeof(Status), stream));
    fill<<<2048, 256, 0, stream>>>((U *)data, seed);
    CK(cudaGetLastError());
    CK(cudaStreamSynchronize(stream));
}
void Device::release() {
    CK(cudaFreeAsync(keys, stream));
    CK(cudaFreeAsync(coeff, stream));
    CK(cudaFreeAsync(data, stream));
    CK(cudaFreeAsync(stamps, stream));
    CK(cudaFreeAsync(status, stream));
    CK(cudaStreamSynchronize(stream));
    CK(cudaEventDestroy(done));
    CK(cudaStreamDestroy(stream));
}
void Device::launch(int n, Mail *mailbox, Ring ring) {
    if (ring.sq_tail)
        serve<true><<<1, 32, 0, stream>>>((Keys *)keys, (Block *)coeff, data, mailbox, ring, status,
                                          stamps, n);
    else
        serve<false><<<1, 32, 0, stream>>>((Keys *)keys, (Block *)coeff, data, mailbox, ring,
                                           status, stamps, n);
    CK(cudaGetLastError());
    CK(cudaEventRecord(done, stream));
}
void Device::wait(int n, Stamp *out) {
    CK(cudaEventSynchronize(done));
    Status result{};
    CK(cudaMemcpyAsync(&result, status, sizeof(result), cudaMemcpyDeviceToHost, stream));
    CK(cudaMemcpyAsync(out, stamps, n * sizeof(Stamp), cudaMemcpyDeviceToHost, stream));
    CK(cudaStreamSynchronize(stream));
    if (result.code || result.count != W(n))
        throw std::runtime_error("device status " + std::to_string(result.code) + " at " +
                                 std::to_string(result.count));
}
void Device::test(int n, const void *request, void *reply, int *ok) {
    W *in, *out;
    int *valid;
    CK(cudaMallocAsync(&in, n * 72, stream));
    CK(cudaMallocAsync(&out, n * 72, stream));
    CK(cudaMallocAsync(&valid, n * 4, stream));
    CK(cudaMemcpyAsync(in, request, n * 72, cudaMemcpyHostToDevice, stream));
    CK(cudaMemsetAsync(out, 0, n * 72, stream));
    verify<<<n, 32, 0, stream>>>((Keys *)keys, (Block *)coeff, data, in, out, valid);
    CK(cudaGetLastError());
    CK(cudaMemcpyAsync(reply, out, n * 72, cudaMemcpyDeviceToHost, stream));
    CK(cudaMemcpyAsync(ok, valid, n * 4, cudaMemcpyDeviceToHost, stream));
    CK(cudaFreeAsync(in, stream));
    CK(cudaFreeAsync(out, stream));
    CK(cudaFreeAsync(valid, stream));
    CK(cudaStreamSynchronize(stream));
}

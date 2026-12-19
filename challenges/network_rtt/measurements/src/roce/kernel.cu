// GPU owns the receive and send queues. Templates for the fixed peer and length
// are prepared once by the host. A CPU helper rings the doorbell.
#include "queue.hpp"
#include "frame.cuh"
#include <stdexcept>
namespace push {
__device__ __forceinline__ W reverse(W x) { return __byte_perm(x, 0, 0x0123); }
__device__ __forceinline__ W load(W *p) {
    W x;
    asm volatile("ld.acquire.sys.global.u32 %0,[%1];" : "=r"(x) : "l"(p) : "memory");
    return x;
}
__device__ __forceinline__ void store(W *p, W x) {
    asm volatile("st.release.sys.global.u32 [%0],%1;" ::"l"(p), "r"(x) : "memory");
}
__device__ __forceinline__ U timer() {
    U x;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(x));
    return x;
}
// CQEs are exactly 64 bytes. Consume only an entry with the right owner phase,
// opcode, queue, descriptor index, and (for receive) sender and datagram size.
__device__ int consume(Cq cq, W i, W local, W peer) {
    W *entry = cq.buf + 16 * (i & (cq.entries - 1));
    U until = timer() + 8000000000ULL;
    W last;
    for (;;) {
        last = reverse(load(entry + 15));
        if ((last & 1) == !!(i & cq.entries) && ((last >> 4) & 15) != 15)
            break;
        if (timer() > until)
            return peer ? 10 : 20;
    }
    const W opcode = (last >> 4) & 15;
    if (opcode != (peer ? 2 : 0))
        return 100 + int(opcode);
    if ((last & 12) != 0)
        return 30; // compressed or inline completion
    if ((last >> 16) != ((peer ? i : 2 * i) & 65535))
        return 31;
    if ((reverse(load(entry + 14)) & 0xffffff) != local)
        return 32;
    if (peer) {
        if ((reverse(load(entry + 6)) & 0xffffff) != peer)
            return 33;
        if (reverse(load(entry + 11)) != 80)
            return 34;
    }
    store(cq.db, reverse((i + 1) & 0xffffff));
    return 0;
}
__device__ void submit(Queues q, W i) {
    // Each SEND uses one control segment, an address vector and one data
    // segment, rounded up to two 64-byte blocks. Only the producer index varies.
    const W pi = 2 * i;
    W first = reverse(((pi & 65535) << 8) | 0x0a); // MLX5_OPCODE_SEND
    W *slot = q.sq + 16 * (pi & (q.send_blocks - 1));
    store(slot, first);
    store(q.db + 1, reverse((pi + 2) & 65535));
    __threadfence_system();
    U word = U(first) | (U(q.ctrl_hi) << 32);
    q.helper->word = word;
    store(&q.helper->count, i + 1);
}
__global__ void answer_loop(Queues q, const auth::Keys *keys, const auth::Block *coeff,
                            const W *data, Status *status, W n) {
    __shared__ auth::Scratch s;
    const W lane = threadIdx.x;
    for (W i = lane; i < 256; i += 32)
        s.t[i] = keys->t[i];
    __syncwarp();
    for (W i = 0; i < n; ++i) {
        int error = 0;
        if (!lane) {
            error = consume(q.rx, i, q.local, q.peer);
            if (error)
                status->code = error;
        }
        if (__any_sync(0xffffffff, error))
            return;
        __syncwarp();
        auto &request = q.in[i & (q.received_slots - 1)];
        if (!auth::answer(s, i + 1, request.payload, q.reply, keys, coeff, data)) {
            if (!lane)
                status->code = 40;
            return;
        }
        __threadfence_system();
        __syncwarp();
        if (!lane) {
            // Fixed descriptors. Repost the consumed receive before replying.
            store(q.db, reverse((q.received_slots + i + 1) & 65535));
            submit(q, i);
            error = consume(q.tx, i, q.local, 0);
            if (error)
                status->code = error;
            else
                status->count = i + 1;
        }
        if (__any_sync(0xffffffff, error))
            return;
    }
}
void start(Device &gpu, Queues q, W n) {
    answer_loop<<<1, 32, 0, gpu.stream>>>(q, (auth::Keys *)gpu.keys, (auth::Block *)gpu.coeff,
                                          gpu.data, gpu.status, n);
    auto rc = cudaGetLastError();
    if (rc != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(rc));
    rc = cudaEventRecord(gpu.done, gpu.stream);
    if (rc != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(rc));
}
} // namespace push

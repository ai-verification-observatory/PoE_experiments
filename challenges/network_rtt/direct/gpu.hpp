#pragma once
#include <cstdint>

using W = uint32_t;
using U = uint64_t;
struct alignas(128) Slot {
    W frame[18];
    alignas(128) U ready;
};
struct Mail {
    Slot request, reply;
};
struct Ring {
    W *sq_tail, *cq_tail, *cq_head, *cqes;
    W mask;
};
struct Stamp {
    U arrived, answer, finished;
};
struct Status {
    int code;
    W count;
};
#ifndef CPU_ONLY
#include <cuda_runtime_api.h>
struct Device {
    void *keys = nullptr, *coeff = nullptr;
    W *data = nullptr;
    Mail *box = nullptr;
    Status *status = nullptr;
    Stamp *stamps = nullptr;
    cudaStream_t stream{};
    cudaEvent_t done{};
    void init(const unsigned char *raw, U seed, int n);
    void release();
    void launch(int n, Mail *mailbox, Ring ring);
    void wait(int n, Stamp *out);
    void test(int n, const void *request, void *reply, int *ok);
};
#endif

// Interpose on the probe's three entry points only. The original polling
// kernel, UDP transport, GPU allocation and inference graphs are unchanged.
#include "dispatch.h"
#include <cuda_runtime_api.h>
#include <atomic>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <algorithm>
#include <dlfcn.h>
#include <sched.h>
#include <thread>
#include <time.h>
#include <vector>
#include <string>

namespace {
using u64 = uint64_t;
using Byte = unsigned char;
constexpr size_t chunk = 8ULL << 20, batch = 4, total = 2 * batch * chunk;
constexpr int warm = 128, skip = 16;
u64 now() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return u64(ts.tv_sec) * 1000000000 + ts.tv_nsec;
}
void need(bool good, const char *op) {
    if (!good) {
        std::fprintf(stderr, "PCIe test failed: %s\n", op);
        std::fflush(stderr);
        std::abort();
    }
}
#define CHECK(expr)                                                                                \
    do {                                                                                           \
        cudaError_t e = (expr);                                                                    \
        if (e != cudaSuccess) {                                                                    \
            fprintf(stderr, "%s: %s\n", #expr, cudaGetErrorString(e));                             \
            need(false, #expr);                                                                    \
        }                                                                                          \
    } while (0)
struct Record {
    u64 block, time, bytes;
};
static_assert(sizeof(Record) == 24);

struct Channel {
    Byte *cpu = nullptr, *gpu = nullptr;
    int side;
    cudaStream_t stream{};
    cudaEvent_t ev[2]{};
    std::vector<Record> trace;
    std::atomic<bool> ready{false}, stop{false};
    std::thread worker;
    void setup(int i) {
        side = i;
        trace.reserve(1100000);
        CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        for (auto &e0 : ev)
            CHECK(cudaEventCreateWithFlags(&e0, cudaEventBlockingSync | cudaEventDisableTiming));
        CHECK(cudaMallocHost(reinterpret_cast<void **>(&cpu), total));
        CHECK(cudaMalloc(reinterpret_cast<void **>(&gpu), total));
        u64 v = 2077 + i;
        for (size_t j = 0; j < total / sizeof(u64); j++) {
            v ^= v << 13;
            v ^= v >> 7;
            v ^= v << 17;
            reinterpret_cast<u64 *>(cpu)[j] = v;
        }
        // H2D uses one immutable host ring. D2H uses a separate device ring.
        CHECK(cudaMemcpyAsync(gpu, cpu, total, cudaMemcpyHostToDevice, stream));
        CHECK(cudaStreamSynchronize(stream));
        if (side == 2)
            std::memset(cpu, 0, total);
    }
    void submit(size_t j) {
        auto off = (j % 8) * chunk;
        if (side == 1)
            CHECK(cudaMemcpyAsync(gpu + off, cpu + off, chunk, cudaMemcpyHostToDevice, stream));
        else
            CHECK(cudaMemcpyAsync(cpu + off, gpu + off, chunk, cudaMemcpyDeviceToHost, stream));
    }
    void save(int block, u64 bytes) { trace.push_back({u64(block), now(), bytes}); }
    void continuous(int block) {
        // Keep two batches in flight. One completion stamp per four copies.
        auto queue = [this](int slot) {
            for (size_t j = 0; j < batch; ++j)
                submit(slot * batch + j);
            CHECK(cudaEventRecord(ev[slot], stream));
        };
        queue(0);
        queue(1);
        for (int i = 0;; ++i) {
            int slot = i & 1;
            CHECK(cudaEventSynchronize(ev[slot]));
            save(block, batch * chunk);
            if (stop.load()) {
                CHECK(cudaEventSynchronize(ev[1 - slot]));
                save(block, batch * chunk);
                break;
            }
            queue(slot);
            if (i == 2)
                ready.store(true);
        }
    }
    void paced(int block, u64 period) {
        u64 target = now();
        for (size_t i = 0; !stop.load(); ++i) {
            submit(i);
            CHECK(cudaEventRecord(ev[0], stream));
            CHECK(cudaEventSynchronize(ev[0]));
            save(block, chunk);
            if (i == 2)
                ready.store(true);
            target += period;
            if (target > now()) {
                timespec ts{long(target / 1000000000), long(target % 1000000000)};
                while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr) == EINTR) {
                }
            } else
                target = now();
        }
    }
    void start(int block, u64 period) {
        stop = false;
        ready = false;
        worker = std::thread([this, block, period]() {
            cpu_set_t mask;
            CPU_ZERO(&mask);
            int cpu = std::stoi(getenv(side == 1 ? "POE_H2D_CPU" : "POE_D2H_CPU"));
            need(cpu >= 0 && cpu < CPU_SETSIZE, "copy CPU");
            CPU_SET(cpu, &mask);
            need(!sched_setaffinity(0, sizeof(mask), &mask), "copy thread affinity");
            CHECK(cudaSetDevice(0));
            if (period)
                paced(block, period);
            else
                continuous(block);
        });
    }
    void close() {
        // Check the final contents of both rings outside all timed blocks.
        Byte *mirror = nullptr;
        CHECK(cudaMallocHost(reinterpret_cast<void **>(&mirror), total));
        CHECK(cudaMemcpyAsync(mirror, gpu, total, cudaMemcpyDeviceToHost, stream));
        CHECK(cudaStreamSynchronize(stream));
        need(!std::memcmp(mirror, cpu, total), "copy ring content");
        CHECK(cudaFreeHost(mirror));
        for (auto &e0 : ev)
            CHECK(cudaEventDestroy(e0));
        CHECK(cudaStreamDestroy(stream));
        CHECK(cudaFree(gpu));
        CHECK(cudaFreeHost(cpu));
        std::string path =
            std::string(getenv("PCIE_RESULTS")) + (side == 1 ? "/h2d.bin" : "/d2h.bin");
        auto f = fopen(path.c_str(), "wbx");
        need(f, "open completion log");
        need(fwrite(trace.data(), sizeof(Record), trace.size(), f) == trace.size(), "log write");
        need(!fclose(f), "close log");
    }
} in, out;

void drain() {
    in.stop = true;
    out.stop = true;
    if (in.worker.joinable())
        in.worker.join();
    if (out.worker.joinable())
        out.worker.join();
}
std::string order;
int blocksize, seq = 0, next_switch = warm + 1, blocks = 0;
void change() {
    drain();
    int b = blocks++;
    need(b < int(order.size()), "order exhausted");
    int kind = order[b] - '0';
    need(kind >= 0 && kind <= 5, "invalid load");
    u64 period = kind == 4 ? 1000000ULL : kind == 5 ? 500000ULL : 0;
    int mask = period ? 3 : kind;
    if (mask & 1)
        in.start(b, period);
    if (mask & 2)
        out.start(b, period);
    while (((mask & 1) && !in.ready.load()) || ((mask & 2) && !out.ready.load()))
        std::this_thread::yield();
    // This whole switch occurs on the first *discarded* transition ping.
    timespec wait{0, 5000000};
    nanosleep(&wait, nullptr);
    next_switch += blocksize;
    fprintf(stderr, "block %d load %d\n", b, kind);
}
decltype(&probe_init) init_fn;
decltype(&probe_run) run_fn;
decltype(&probe_close) close_fn;
} // namespace
int probe_init(const char *mode, uint64_t bytes, uint64_t seed) {
    auto handle = dlopen("./build/probe.so", RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
        fprintf(stderr, "%s\n", dlerror());
        return -1;
    }
    init_fn = (decltype(init_fn))dlsym(handle, "probe_init");
    run_fn = (decltype(run_fn))dlsym(handle, "probe_run");
    close_fn = (decltype(close_fn))dlsym(handle, "probe_close");
    need(init_fn && run_fn && close_fn, "original dispatch ABI");
    order = getenv("PCIE_ORDER");
    blocksize = skip + atoi(getenv("PCIE_PER"));
    CHECK(cudaSetDevice(0));
    in.setup(1);
    out.setup(2);
    return init_fn(mode, bytes, seed);
}
int probe_run(uint64_t index, uint8_t *result) {
    // Device calls are serialized by the one-outstanding-request protocol.
    if (++seq == next_switch)
        change();
    return run_fn(index, result);
}
int probe_close() {
    drain();
    int rc = close_fn();
    if (rc)
        return rc;
    in.close();
    out.close();
    return seq == warm + int(order.size()) * blocksize && blocks == int(order.size()) ? 0 : -1;
}

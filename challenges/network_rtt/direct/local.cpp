// Local inference trial. Two RC queue pairs share a NIC context and have
// separate protection domains. The GPU and NIC share one pinned host buffer.
#define LOCAL_RC
#include "verbs.hpp"

extern "C" int inference_trial(const char *directory, int measured, int hz, const char *ip,
                               int cpu) {
    try {
        require(measured > 0 && measured <= 1000000 && (hz == 3 || hz == 20000), "schedule");
        Pin affinity(cpu);
        setup();
        const int n = measured + WARM;
        Endpoint witness, target;
        if (!witness.open(ip))
            return 77;
        target.ctx = witness.ctx;
        target.idx = witness.idx;
        target.info.gid = witness.info.gid;
        Setup config{};
        randombytes_buf(config.keys, sizeof(config.keys));
        randombytes_buf(&config.seed, 8);
        Device gpu;
        gpu.init(config.keys, config.seed, n);
        alignas(4096) unsigned char page[4096]{};
        auto local = new (page) Mail{};
        alignas(4096) static unsigned char host[65536];
        new (host) Mail{};
        require(cudaHostRegister(host, sizeof(host), cudaHostRegisterMapped) == cudaSuccess,
                "pin GPU mailbox");
        void *device = nullptr;
        require(cudaHostGetDevicePointer(&device, host, 0) == cudaSuccess, "map GPU mailbox");
        witness.allocate(page, false);
        target.allocate(host, true, sizeof(host));
        witness.connect_to(target.info, ip);
        target.connect_to(witness.info, ip);
        config.offset = uintptr_t(host);
        config.token = target.mr->rkey;
        vector<Time> times(n);
        vector<Stamp> gpu_times(n);
        gpu.launch(n, (Mail *)device, Ring{});
        challenge(witness, local, config, hz, times);
        gpu.wait(n, gpu_times.data());
        target.close_all(false);
        witness.close_all();
        gpu.release();
        require(cudaHostUnregister(host) == cudaSuccess, "unpin");
        save(directory, "witness.bin", times.data(), n * sizeof(Time));
        save(directory, "gpu.bin", gpu_times.data(), n * sizeof(Stamp));
        return 0;
    } catch (const exception &e) {
        fprintf(stderr, "local RC: %s\n", e.what());
        return 1;
    }
}

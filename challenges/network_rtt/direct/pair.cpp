// Split CPU-witness and GPU-responder processes. The launcher connects their
// setup pipes directly or over the existing authenticated SSH session.
// Only a fresh, isolated 4 KiB scratch region is shared. No other GPU or
// application memory is registered with the NIC.
#include "verbs.hpp"
static void put(const void *buf, size_t bytes) {
    require(fwrite(buf, 1, bytes, stdout) == bytes && !fflush(stdout), "control write");
}
static void get(void *buf, size_t bytes) {
    require(fread(buf, 1, bytes, stdin) == bytes, "control read");
}
#ifdef CPU_ONLY
static void run(Endpoint &ep, int n, const char *peer, int hz) {
    alignas(4096) unsigned char page[4096]{};
    auto m = new (page) Mail{};
    ep.allocate(page, false);
    put(&ep.info, sizeof(Info));
    Setup config{};
    get(&config, sizeof(config));
    ep.connect_to(config.target, peer);
    vector<Time> times(n);
    challenge(ep, m, config, hz, times);
    ep.close_all();
    put("D", 1);
    put(times.data(), n * sizeof(Time));
}
#else
static U clock_ns(clockid_t type) {
    timespec ts;
    clock_gettime(type, &ts);
    return U(ts.tv_sec) * NS + ts.tv_nsec;
}
static void run(Endpoint &ep, int n, const char *peer, const char *directory) {
    Info src{};
    get(&src, sizeof(src));
    alignas(4096) static unsigned char page[4096];
    new (page) Mail{};
    Setup config{};
    randombytes_buf(config.keys, sizeof(config.keys));
    randombytes_buf(&config.seed, 8);
    Device gpu;
    gpu.init(config.keys, config.seed, n);
    require(cudaHostRegister(page, sizeof(page), cudaHostRegisterMapped) == cudaSuccess,
            "pin GPU mailbox");
    void *device = nullptr;
    require(cudaHostGetDevicePointer(&device, page, 0) == cudaSuccess, "map GPU mailbox");
    ep.allocate(page, true);
    ep.connect_to(src, peer);
    config.offset = uintptr_t(page);
    config.token = ep.mr->rkey;
    config.target = ep.info;
    vector<Time> times(n);
    vector<Stamp> gpu_times(n);
    gpu.launch(n, (Mail *)device, Ring{});
    U t0 = now(), cpu = clock_ns(CLOCK_PROCESS_CPUTIME_ID),
      thread = clock_ns(CLOCK_THREAD_CPUTIME_ID);
    put(&config, sizeof(config));
    gpu.wait(n, gpu_times.data());
    char done;
    get(&done, 1);
    require(done == 'D', "verification status");
    fprintf(stderr,
            "Responder timing including results copy: wall %.3f ms, process %.3f ms, main thread "
            "%.3f ms\n",
            (now() - t0) / 1e6, (clock_ns(CLOCK_PROCESS_CPUTIME_ID) - cpu) / 1e6,
            (clock_ns(CLOCK_THREAD_CPUTIME_ID) - thread) / 1e6);
    get(times.data(), n * sizeof(Time));
    ep.close_all();
    gpu.release();
    require(cudaHostUnregister(page) == cudaSuccess, "unpin");
    save(directory, "witness.bin", times.data(), n * sizeof(Time));
    save(directory, "gpu.bin", gpu_times.data(), n * sizeof(Stamp));
}
#endif
int main(int argc, char **argv) {
    try {
        alarm(300);
        require(argc == 6, "arguments");
        int n = stoi(argv[1]);
        require(n > 0 && n <= 1000000, "count");
        Pin affinity(stoi(argv[5]));
        Endpoint ep;
        if (!ep.open(argv[2])) {
            fprintf(stderr, "No RoCE v2 device for the configured benchmark interface.\n");
            return 77;
        }
        setup();
#ifdef CPU_ONLY
        int hz = stoi(argv[4]);
        require(hz == 3 || hz == 20000, "cadence");
        run(ep, n + WARM, argv[3], hz);
#else
        run(ep, n + WARM, argv[3], argv[4]);
#endif
        fprintf(stderr, "Verified %d plus 128 warmup.\n", n);
        return 0;
    } catch (const exception &e) {
        fprintf(stderr, "split RC: %s\n", e.what());
        return 1;
    }
}

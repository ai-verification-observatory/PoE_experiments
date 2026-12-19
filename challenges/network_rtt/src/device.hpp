// The CPU check uses the same protocol and computes the reference locally.
// GPU runs load the probe on the responder only. No CUDA linkage on the witness.
struct Device {
    void *lib = nullptr;
    int (*run)(u64, ubyte *) = nullptr;
    int (*finish)() = nullptr;
    Device(const string &mode, u64 seed) {
        if (mode == "cpu")
            return;
        require(mode == "tagged", "mode");
#if defined(POE_WATCH)
        lib = dlopen("./measurements/build/watch.so", RTLD_NOW | RTLD_LOCAL);
#elif defined(POE_COPY_LOAD)
        lib = dlopen("./measurements/build/copies.so", RTLD_NOW | RTLD_LOCAL);
#else
        lib = dlopen("./build/probe.so", RTLD_NOW | RTLD_LOCAL);
#endif
        if (!lib)
            throw runtime_error(dlerror());
        auto init = reinterpret_cast<int (*)(const char *, u64, u64)>(dlsym(lib, "probe_init"));
        run = reinterpret_cast<decltype(run)>(dlsym(lib, "probe_run"));
        finish = reinterpret_cast<decltype(finish)>(dlsym(lib, "probe_close"));
        require(init && run && finish, "probe ABI");
        require(!init("persist", 1ULL << 30, seed), "probe init");
    }
    void close() {
        if (!lib)
            return;
        int status = finish();
        dlclose(lib);
        lib = nullptr;
        require(!status, "probe close");
    }
    ~Device() {
        if (lib) {
            finish();
            dlclose(lib);
        }
    }
};

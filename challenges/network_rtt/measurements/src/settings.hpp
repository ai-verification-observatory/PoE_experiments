
// Configuration is local to the two sockets and their polling threads.
// Initial warmups run without busy polling to identify the CPU handling this flow.
struct Tuning {
    bool witness;
    int block, nearby;
    vector<int> masks;
    int votes[CPU_SETSIZE]{}, irq = -1, active = -1, base = -1, napi = 0, last_min = 0;
    int sample_cpu = -1;
    struct Attr {
        uint32_t size, policy;
        uint64_t flags;
        int32_t nice;
        uint32_t priority;
        uint64_t runtime, deadline, period;
        uint32_t min, max;
    };
    static_assert(sizeof(Attr) == 56);
    Tuning(bool w, const char *spec, int n) : witness(w) {
        require(spec != nullptr, "configuration missing");
        string a(spec);
        size_t end = 0;
        auto take = [&]() {
            int num = stoi(a, &end);
            a = a.substr(min(a.size(), end + 1));
            return num;
        };
        active = base = take();
        block = take();
        nearby = take();
        while (!a.empty()) {
            int mask = take();
            require(!(mask & ~(1 | 8 | 64 | 512 | 1024 | 2048)), "unsupported settings mask");
            masks.push_back(mask);
        }
        require(block > 128 && int(masks.size()) * block == n, "block plan");
    }
    void sample(TrialSocket &s, bool train) {
        socklen_t len = sizeof(int);
        int cpu = -1;
        syscheck(!getsockopt(s.fd, SOL_SOCKET, SO_INCOMING_CPU, &cpu, &len), "incoming CPU");
        if (train && cpu >= 0 && cpu < CPU_SETSIZE)
            votes[cpu]++;
        sample_cpu = cpu;
        syscheck(!getsockopt(s.fd, SOL_SOCKET, SO_INCOMING_NAPI_ID, &napi, &len), "incoming NAPI");
    }
    void apply(TrialSocket &s, int k) {
        int mask = masks.at(k);
        if (k == 0) {
            int *p = max_element(votes, votes + CPU_SETSIZE);
            irq = *p >= 64 ? int(p - votes) : -1;
            fprintf(stderr, "FLOW %c incoming=%d votes=%d napi=%d\n", witness ? 'W' : 'R', irq, *p,
                    napi);
        }
        int busy = 25;
        if (!witness) {
            s.blocking = (mask & (512 | 1024 | 2048));
            if (mask & 512)
                busy = 2000;
            if (mask & 2048)
                busy = 20000;
            timeval tv{0, s.blocking ? 30000 : 0};
            syscheck(!setsockopt(s.fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv),
                     "responder timeout");
        }
        syscheck(!setsockopt(s.fd, SOL_SOCKET, SO_BUSY_POLL, &busy, sizeof busy), "busy");
        // The operator supplies a separate allocated CPU sharing the flow's L3.
        int cpu = (mask & 64) ? nearby : base;
        require(cpu >= 0 && cpu < CPU_SETSIZE, "affinity could not be established");
        if (cpu != active) {
            cpu_set_t c;
            CPU_ZERO(&c);
            CPU_SET(cpu, &c);
            syscheck(!sched_setaffinity(0, sizeof c, &c), "affinity");
            active = cpu;
        }
        int want = (mask & 8) ? 1024 : 0;
        if (want != last_min) {
            Attr a{};
            a.size = sizeof(a);
            a.flags = 0x20; // SCHED_FLAG_UTIL_CLAMP_MIN
            a.min = want;
            syscheck(!syscall(SYS_sched_setattr, 0, &a, 0), "uclamp");
            syscheck(!syscall(SYS_sched_getattr, 0, &a, sizeof(a), 0), "uclamp verify");
            require(a.min == unsigned(want), "utilization floor");
            last_min = want;
        }
        if (!witness)
            s.timestamps(!(mask & 1));
        require(sched_getcpu() == cpu, "core mismatch");
    }
    void report(TrialSocket &s, int k) {
        sample(s, false);
        fprintf(stderr, "ARM %c %d %d cpu=%d rx=%d napi=%d\n", witness ? 'W' : 'R', k, masks[k],
                sched_getcpu(), sample_cpu, napi);
    }
};

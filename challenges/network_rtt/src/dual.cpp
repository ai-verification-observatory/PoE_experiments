#include "common.hpp"
namespace pairrtt {
u64 wall() {
    timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return u64(ts.tv_sec) * NS + ts.tv_nsec;
}
constexpr int SKIP = 16;
struct Plan {
    // Bit 0 enables the second witness reader, bit 1 the second responder.
    // Sentinels keep the final iteration and discarded warmups well defined.
    int n, block;
    vector<ubyte> masks;
    Plan(int per, string order)
        : n(WARM + (per + SKIP) * int(order.size())), block(per + SKIP), masks(n + 2, 3) {
        require(per > 0 && n <= 5000000 && order.size() > 0, "schedule");
        for (int id = WARM + 1; id <= n; ++id) {
            auto mask = order[(id - WARM - 1) / block] - '0';
            require(mask >= 0 && mask <= 3, "mask");
            masks[id] = mask;
        }
    }
};
struct Event {
    u64 start, end, prev_id, wait_ns, interval_start, interval_end;
};
// Polling gaps include time processing a packet. Scheduler counters can
// cover a wider interval than a single gap. Only the primary's time line
// is continuous across changes to the enabled listeners.
struct Monitor {
    vector<Event> data;
    u64 prior = 0, base = 0, lastwait = 0;
    int fd = open("/proc/thread-self/schedstat", O_RDONLY | O_CLOEXEC);
    Monitor() {
        syscheck(fd >= 0, "schedstat");
        data.reserve(250000);
    }
    ~Monitor() { close(fd); }
    void tick(u64 id) {
        u64 t = now();
        if (t - base >= 200000 || t - prior >= 80000) {
            char s[120];
            int n = pread(fd, s, sizeof(s) - 1, 0);
            syscheck(n > 0, "schedstat read");
            s[n] = 0;
            char *p = nullptr;
            strtoul(s, &p, 10);
            u64 wait = strtoul(p, nullptr, 10);
            if (prior && (t - prior >= 80000 || wait - lastwait >= 80000)) {
                require(data.size() < 250000, "event buffer full");
                data.push_back({prior, t, id, wait - lastwait, base, now()});
            }
            base = t;
            lastwait = wait;
        }
        prior = t;
    }
};
struct Logs {
    vector<Event> ev[2];
    void write(FILE *f) {
        for (auto &e : ev) {
            u64 n = e.size();
            syscheck(fwrite(&n, sizeof(n), 1, f) == 1, "write count");
            syscheck(fwrite(e.data(), sizeof(Event), n, f) == n, "write wait log");
        }
    }
};
template <class T> void dump(FILE *f, const vector<T> &rows, Logs &logs) {
    syscheck(fwrite(rows.data() + 1, sizeof(T), rows.size() - 1, f) == rows.size() - 1,
             "write records");
    logs.write(f);
}
struct alignas(64) Shared {
    atomic<u64> last{0};
    alignas(64) atomic<bool> stop{false};
    atomic<int> ready{0};
};
#ifdef WITNESS
// All times in ns. Kernel TX/RX and got_rt are realtime. Other clocks
// are monotonic on this endpoint only. See summarize.py for field order.
struct Witness {
    u64 due, before, sent, tx, rx, got_rt, got, checked, verified, cpu;
};
void read_control(void *dst, size_t n) {
    require(fread(dst, 1, n, stdin) == n, "incomplete setup");
}
int witness(int argc, char **argv) {
    alarm(850);
    require(argc == 9, "witness args");
    int per = stoi(argv[1]);
    Plan plan(per, argv[2]);
    int hz = stoi(argv[3]);
    int cpu[2] = {stoi(argv[4]), stoi(argv[5])};
    int sender = stoi(argv[6]);
    require(cpu[0] != cpu[1] && sender != cpu[0] && sender != cpu[1], "distinct CPUs");
    Pin pin(sender);
    setup();
    Socket s(argv[7], 25);
    vector<Witness> rows(plan.n + 1);
    vector<array<ubyte, 16>> nonce(plan.n + 1);
    randombytes_buf(nonce.data(), nonce.size() * sizeof(nonce[0]));
    u64 entropy;
    randombytes_buf(&entropy, sizeof(entropy));
    mt19937_64 rng(entropy);
    exponential_distribution<double> gap(hz / double(NS));
    vector<u64> spacing(plan.n + 1);
    for (auto &d : spacing)
        d = u64(gap(rng));
    Cipher req, rep;
    fwrite(&s.port, 2, 1, stdout);
    fflush(stdout);
    uint16_t port;
    u64 seed;
    read_control(&port, 2);
    read_control(&seed, 8);
    read_control(req.key, 32);
    read_control(rep.key, 32);
    s.peer(argv[8], port);
    Shared state;
    Logs logs;
    auto listener = [&](int i) {
        try {
            Pin bind(cpu[i]);
            Monitor monitor;
            state.ready.fetch_add(1);
            while (!state.stop.load(memory_order_relaxed)) {
                u64 last = state.last.load(memory_order_acquire);
                if (last == u64(plan.n))
                    break;
                // A disabled reader spins away from the socket to hold occupancy fixed.
                if (i && !(plan.masks[last + 1] & 1)) {
                    monitor.prior = monitor.base = 0;
                    _mm_pause();
                    continue;
                }
                monitor.tick(last);
                Frame f;
                u64 stamp;
                if (!s.get(f, rep.len(48), stamp)) {
                    _mm_pause();
                    continue;
                }
                u64 rt = wall(), t = now();
                last = state.last.load(memory_order_acquire);
                Body b{};
                require(f.id == last + 1 && f.id <= u64(plan.n) && rep.open(b, f, 48, last),
                        "reply authentication/order");
                auto &r = rows[last];
                r.rx = stamp;
                r.got_rt = rt;
                r.got = t;
                r.cpu = cpu[i];
                require(!memcmp(b.word, nonce[last].data(), 16), "nonce mismatch");
                r.checked = now();
                ubyte expected[32];
                reference(seed, b.word[0] & MASK, expected);
                require(!memcmp(expected, b.data, 32), "incorrect GPU result");
                r.verified = now();
                state.last.store(last, memory_order_release);
            }
            logs.ev[i] = move(monitor.data);
        } catch (const std::exception &e) {
            fprintf(stderr, "witness listener failure: %s\n", e.what());
            state.stop.store(true);
        }
    };
    thread one(listener, 0), two(listener, 1);
    try {
        while (state.ready.load() != 2) {
            require(!state.stop, "receiver setup failed");
            _mm_pause();
        }
        for (int id = 1; id <= plan.n; ++id) {
            bool warm = id <= WARM || (id - WARM - 1) % plan.block < SKIP;
            u64 due = now() + (warm ? 0 : spacing[id]);
            if (hz < 100 && !warm && due > now() + 300000) {
                u64 goal = due - 100000;
                timespec ts{long(goal / NS), long(goal % NS)};
                while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr) == EINTR) {
                }
            }
            while (now() < due)
                _mm_pause();
            auto &r = rows[id];
            Body b{};
            memcpy(b.word, nonce[id].data(), 16);
            Frame f;
            r.due = due;
            r.before = now();
            req.seal(f, id, b, 16);
            s.put(f, req.len(16));
            r.sent = now();
            u64 deadline = r.sent + 3 * NS;
            while (state.last.load(memory_order_acquire) != u64(id)) {
                require(!state.stop.load(memory_order_relaxed) && now() < deadline,
                        "missing reply");
                _mm_pause();
            }
            uint32_t seq = UINT32_MAX;
            while (!s.get(f, 0, r.tx, &seq)) {
                require(now() < deadline, "witness TX stamp timeout");
                _mm_pause();
            }
            require(seq == unsigned(id - 1), "TX sequence");
        }
    } catch (...) {
        state.stop.store(true);
        one.join();
        two.join();
        throw;
    }
    one.join();
    two.join();
    require(!state.stop, "witness stopped early");
    putchar('D');
    fflush(stdout);
#ifdef POE_NIC_STAMPS
    // Keep host clocks out of the hardware interval. Missing stamps fail in Socket::get.
    vector<array<u64, 2>> pairs(plan.n);
    for (int i = 1; i <= plan.n; ++i) {
        const auto &r = rows[i];
        require(r.tx > rows[i - 1].rx && r.rx > r.tx, "invalid NIC timestamp pair");
        pairs[i - 1] = {r.tx, r.rx};
    }
    syscheck(fwrite(pairs.data(), sizeof(pairs[0]), pairs.size(), stdout) == pairs.size(),
             "write hardware pairs");
#else
    dump(stdout, rows, logs);
#endif
    return 0;
}
} // namespace
int main(int argc, char **argv) {
    try {
        return pairrtt::witness(argc, argv);
    } catch (const std::exception &e) {
        fprintf(stderr, "witness: %s\n", e.what());
        return 1;
    }
}
#else
#include "device.hpp"
struct Reply {
    u64 rx, got_rt, got, start, end, send, tx, cpu;
};
extern "C" int serve(int ctrl, const char *local, const char *remote, int port, int first,
                     int second, int per, const char *order, const char *mode, u64 seed,
                     const ubyte *keys, const char *path) {
    try {
        setup();
        int cpu[2] = {first, second};
        require(first != second, "distinct listener CPUs");
        Plan plan(per, order);
        vector<Reply> rows(plan.n + 1);
        Cipher req, rep;
        memcpy(req.key, keys, 32);
        memcpy(rep.key, keys + 32, 32);
        Socket s(local, 25);
        s.peer(remote, port);
        Device gpu(mode, seed);
        Shared state;
        Logs logs;
        // Exactly one outstanding request. Finish the GPU call before publishing
        // the sequence and sending a reply. This also serializes the GPU mailbox.
        auto listener = [&](int i) {
            try {
                Pin pin(cpu[i]);
                Monitor monitor;
                state.ready.fetch_add(1);
                int stamped = 0;
                u64 loops = 0;
                while (!state.stop.load(memory_order_relaxed)) {
                    u64 last = state.last.load(memory_order_acquire);
                    if (last == u64(plan.n) && (i || stamped == plan.n))
                        break;
                    if (i && !(plan.masks[last + 1] & 2)) {
                        monitor.prior = monitor.base = 0;
                        _mm_pause();
                        continue;
                    }
                    monitor.tick(last);
                    Frame f;
                    u64 stamp;
                    // Only the primary drains the error queue for software TX stamps.
                    if (!i && u64(stamped) < last) {
                        uint32_t seq = UINT32_MAX;
                        if (s.get(f, 0, stamp, &seq)) {
                            require(seq < unsigned(plan.n) && !rows[seq + 1].tx,
                                    "response TX timestamp ID");
                            rows[seq + 1].tx = stamp;
                            ++stamped;
                        }
                    }
                    if (!i && (++loops & 1023) == 0) {
                        char c;
                        int n = recv(ctrl, &c, 1, MSG_DONTWAIT);
                        require(n == 1 || (n < 0 && (errno == EAGAIN || errno == EINTR)),
                                "control disconnected");
                    }
                    if (!s.get(f, req.len(16), stamp)) {
                        _mm_pause();
                        continue;
                    }
                    u64 rt = wall(), got = now();
                    last = state.last.load(memory_order_acquire);
                    Body b{};
                    require(f.id == last + 1 && f.id <= u64(plan.n) && req.open(b, f, 16, last),
                            "request authentication/order");
                    auto &r = rows[last];
                    r.rx = stamp;
                    r.got_rt = rt;
                    r.got = got;
                    r.cpu = cpu[i];
                    u64 slot = b.word[0] & MASK;
                    r.start = now();
                    if (gpu.run)
                        require(!gpu.run(slot, b.data), "GPU call failed");
                    else
                        reference(seed, slot, b.data);
                    r.end = now();
                    rep.seal(f, last, b, 48);
                    state.last.store(last, memory_order_release);
                    r.send = now();
                    s.put(f, rep.len(48));
                }
                logs.ev[i] = move(monitor.data);
            } catch (const std::exception &e) {
                fprintf(stderr, "responder listener failure: %s\n", e.what());
                state.stop.store(true);
                shutdown(ctrl, SHUT_RDWR);
            }
        };
        thread a(listener, 0), b(listener, 1);
        while (state.ready.load() != 2 && !state.stop.load())
            _mm_pause();
        if (state.stop || send(ctrl, &s.port, 2, MSG_NOSIGNAL) != 2)
            state.stop.store(true);
        a.join();
        b.join();
        require(!state.stop, "server stopped early");
        gpu.close();
        FILE *f = fopen(path, "wbx");
        syscheck(f, "open output");
        dump(f, rows, logs);
        syscheck(!fclose(f), "close output");
        return 0;
    } catch (const std::exception &e) {
        fprintf(stderr, "serve failed: %s\n", e.what());
        shutdown(ctrl, SHUT_RDWR);
        return 1;
    }
}
} // namespace
#endif

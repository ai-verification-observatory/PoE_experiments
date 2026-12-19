// Single-reader UDP control, socket placement sweep and sampled lane-chain replay.
#include "common.hpp"
#include <sys/syscall.h>
namespace pairrtt {
struct TrialSocket : Socket {
    using Socket::Socket;
    bool timed = true, blocking = false;
    void timestamps(bool enable) {
        if (timed == enable)
            return;
        timed = enable;
        int f = SOF_TIMESTAMPING_TX_SOFTWARE | SOF_TIMESTAMPING_RX_SOFTWARE |
                SOF_TIMESTAMPING_SOFTWARE | SOF_TIMESTAMPING_OPT_ID | SOF_TIMESTAMPING_OPT_TSONLY;
        if (!timed)
            f = 0;
        syscheck(!setsockopt(fd, SOL_SOCKET, SO_TIMESTAMPING, &f, sizeof f), "timestamping");
    }
    bool get(Frame &f, int len, u64 &stamp, uint32_t *tx = nullptr) {
        alignas(cmsghdr) char ctl[256];
        iovec io{&f, sizeof f};
        msghdr m{};
        m.msg_control = ctl;
        m.msg_controllen = sizeof ctl;
        m.msg_iov = &io;
        m.msg_iovlen = 1;
        int r = recvmsg(fd, &m, (blocking && !tx ? 0 : MSG_DONTWAIT) | (tx ? MSG_ERRQUEUE : 0));
        if (r < 0 && (errno == EAGAIN || errno == EINTR))
            return false;
        syscheck(r >= 0, "recvmsg");
        if (!tx)
            require(r == len && !(m.msg_flags & MSG_TRUNC), "unexpected frame size");
        if (!timed) {
            stamp = 0;
            return true;
        }
        stamp = timestamp(m, tx);
        require(stamp && !(m.msg_flags & MSG_CTRUNC), "missing timestamp");
        return true;
    }
};
#include "settings.hpp"
#ifdef WITNESS
struct Witness {
    u64 parent, due, before, sent, tx, rx, got, checked;
};
void read_control(void *dst, size_t n) {
    require(fread(dst, 1, n, stdin) == n, "incomplete setup");
}
int witness(int argc, char **argv) {
    alarm(180);
    require(argc == 9, "usage: witness n hz busy prepared cpu chain local peer");
    int n = stoi(argv[1]), hz = stoi(argv[2]), busy = stoi(argv[3]);
    bool prepared = stoi(argv[4]);
    Pin pin(stoi(argv[5]));
    bool chain = stoi(argv[6]);
    require(n > 0 && n <= 2000000 && hz > 0 && hz <= 20000 && n <= 120 * hz, "count/rate");
    setup();
    require(!prepared || chain, "prepare only the lane chain");
    TrialSocket s(argv[7], busy);
    Tuning tune(true, argv[5], n);
    int maxrows = WARM + n + n / 100 + 1;
    vector<Witness> rows(maxrows);
    vector<array<u64, 2>> randoms(maxrows);
    randombytes_buf(randoms.data(), randoms.size() * sizeof(randoms[0]));
    vector<u64> schedule(n);
    u64 entropy;
    randombytes_buf(&entropy, sizeof entropy);
    mt19937_64 rng(entropy);
    exponential_distribution<double> spacing(hz / double(NS));
    u64 delta = 0;
    for (auto &d : schedule)
        d = (delta += u64(spacing(rng)));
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
    int total = 0, primary = 0, received = 0, stamped = 0;
    u64 last = 0;
    auto send_one = [&](u64 due) {
        int id = ++total;
        auto &nonce = randoms[id];
        Witness &r = rows[id];
        r.parent = 0;
        r.due = due;
        Body b{};
        memcpy(b.word, nonce.data(), 16);
        Frame f;
        r.before = now();
        req.seal(f, id, b, 16);
        s.put(f, req.len(16));
        r.sent = now();
    };
    auto drain = [&]() {
        Frame f;
        u64 stamp;
        if (stamped < total) {
            uint32_t seq = UINT32_MAX;
            if (s.get(f, 0, stamp, &seq)) {
                require(seq < unsigned(total) && !rows[seq + 1].tx, "witness TX ID");
                rows[seq + 1].tx = stamp;
                ++stamped;
            }
        }
        if (received == total || !s.get(f, rep.len(48), stamp))
            return;
        u64 got = now();
        Body b;
        require(rep.open(b, f, 48, last) && f.id <= u64(total), "reply auth/order");
        auto &r = rows[f.id];
        r.rx = stamp;
        r.got = got;
        require(!memcmp(b.word, randoms[f.id].data(), 16), "wrong nonce");
        r.checked = now();
        if (!chain) {
            ubyte expected[32];
            reference(seed, b.word[0] & MASK, expected);
            require(!memcmp(b.data, expected, 32), "wrong bytes");
        }
        ++received;
        if (!busy && f.id <= WARM)
            tune.sample(s, true);
        else if (!busy && (f.id - WARM - 1) % tune.block == 8)
            tune.report(s, (f.id - WARM - 1) / tune.block);
    };
    for (int i = 1; i <= WARM; ++i) {
        send_one(now());
        u64 until = now() + NS;
        while (received < i || stamped < i) {
            drain();
            require(now() < until, "warmup timeout");
        }
    }
    if (prepared) {
        putchar('W');
        fflush(stdout);
        char go;
        read_control(&go, 1);
        require(go == 'G', "warmup acknowledgement");
    }
    for (int k = 0; k < int(tune.masks.size()); k++) {
        if (!busy)
            tune.apply(s, k);
        int limit = (k + 1) * tune.block;
        u64 start = now() - (primary ? schedule[primary - 1] : 0);
        u64 until = start + schedule[limit - 1] + NS;
        while (primary < limit || received < total || stamped < total) {
            u64 t = now();
            if (t > until)
                throw runtime_error("missing response");
            if (primary < limit && t >= start + schedule[primary]) {
                send_one(start + schedule[primary]);
                ++primary;
            }
            drain();
            _mm_pause();
        }
    }
    require(primary == n, "incomplete trial");
    putchar('D');
    fflush(stdout);
    require(fwrite(rows.data() + 1, sizeof(Witness), total, stdout) == size_t(total),
            "result transfer");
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
struct Server {
    u64 rx, got, start, end, send, tx;
};
struct Device {
    bool active = false, chain;
    int (*init)(const char *, u64, u64) = nullptr;
    int (*run)(u64, ubyte *) = nullptr;
    int (*timed)(u64, ubyte *, float *) = nullptr;
    int (*finish)() = nullptr;
    string name;
    u64 seed;
    Device(string mode, u64 seed) : chain(mode == "one_round"), name(mode), seed(seed) {
        if (name == "cpu")
            return;
        require(chain || mode == "tagged", "mode");
        void *lib = dlopen(chain ? "./measurements/build/one_round.so" : "./build/probe.so",
                           RTLD_NOW | RTLD_LOCAL);
        if (!lib)
            throw runtime_error(dlerror());
        init = (decltype(init))dlsym(lib, "probe_init");
        run = (decltype(run))dlsym(lib, "probe_run");
        finish = (decltype(finish))dlsym(lib, "probe_close");
        timed = (decltype(timed))dlsym(lib, "chain_timed");
        require(init && run && finish && (!chain || timed), "probe ABI");
        open();
    }
    void open() {
        require(!init(name == "tagged" ? "persist" : name.c_str(),
                      chain ? 48000ULL << 20 : 1ULL << 30, seed),
                "probe init");
        active = true;
    }
    void close() {
        if (!active)
            return;
        active = false;
        require(!finish(), "probe close");
    }
    ~Device() {
        if (active)
            finish();
    }
};
extern "C" int serve(int ctrl, const char *local, const char *remote, int port, int cpu, int busy,
                     int n, const char *mode, u64 seed, const ubyte *keys, const char *path,
                     int prepared) {
    try {
        Pin pin(cpu);
        setup();
        Cipher req, rep;
        memcpy(req.key, keys, 32);
        memcpy(rep.key, keys + 32, 32);
        int maxrows = WARM + n + n / 100 + 1;
        vector<Server> rows(maxrows);
        vector<int> sent_id(maxrows);

        Tuning tune(false, getenv("SERVER_PLAN"), n);
        TrialSocket s(local, busy);
        s.peer(remote, port);
        Device gpu(mode, seed);
        // One instrumented call in each group of six primaries. Keep event
        // overhead out of the ordinary RTT distribution. No network retries.
        vector<float> events(maxrows, -1.0f);
        vector<int> sampled(maxrows);
        u64 entropy;
        randombytes_buf(&entropy, sizeof(entropy));
        mt19937_64 gen(entropy);
        uniform_int_distribution<int> offset(0, 5);
        for (int j = 0; !prepared && j + 6 <= n; j += 6)
            sampled[WARM + 1 + j + offset(gen)] = 1;
        vector<Body> audit(gpu.chain ? maxrows : 0);
        syscheck(send(ctrl, &s.port, 2, MSG_NOSIGNAL) == 2, "signal ready");
        int sent = 0, stamped = 0;
        u64 last = 0, loops = 0, until = now() + 160 * NS;
        bool done = false;
        while (true) {
            Frame f;
            u64 stamp;
            if (stamped < sent) {
                uint32_t seq = UINT32_MAX;
                if (s.get(f, 0, stamp, &seq)) {
                    require(seq < unsigned(sent) && !rows[sent_id[seq]].tx, "server TX ID");
                    rows[sent_id[seq]].tx = stamp;
                    ++stamped;
                }
            }
            if (done && (stamped == sent || now() > until))
                break;
            if (((++loops & 255) == 0 || last == u64(WARM + n)) && !done) {
                char c;
                int r = recv(ctrl, &c, 1, MSG_DONTWAIT);
                if (r == 1) {
                    done = true;
                    until = now() + NS;
                    continue;
                }
                require(r < 0 && (errno == EAGAIN || errno == EINTR) && now() < until,
                        "control closed or timed out");
            }
            if (done || last == u64(WARM + n) || !s.get(f, req.len(16), stamp)) {
                if (s.blocking)
                    loops = 255;
                _mm_pause();
                continue;
            }
            u64 got = now();
            Body b{};
            require(req.open(b, f, 16, last) && last < u64(maxrows), "request auth/order");
            if (!busy && last <= WARM)
                tune.sample(s, true);
            else if (!busy) {
                int pos = (last - WARM - 1) % tune.block, k = (last - WARM - 1) / tune.block;
                if (!pos) {
                    require(stamped == sent, "pending TX at transition");
                    bool prior = s.timed;
                    tune.apply(s, k);
                    if (prior != s.timed)
                        stamped = sent = 0;
                }
                if (pos == 8)
                    tune.report(s, k);
            }
            auto &r = rows[last];
            r.rx = stamp;
            r.got = got;
            u64 slot = gpu.chain ? b.word[0] : (b.word[0] & MASK);
            r.start = now();
            if (gpu.chain && sampled[last]) {
                require(!gpu.timed(slot, b.data, &events[last]), "CUDA event timing");
            } else if (gpu.run) {
                if (gpu.run(slot, b.data))
                    throw runtime_error("GPU call failed");
            } else
                reference(seed, slot, b.data);
            r.end = now();
            if (gpu.chain)
                audit[last] = b;
            rep.seal(f, last, b, 48);
            if (s.timed)
                sent_id[sent++] = last;
            r.send = now();
            s.put(f, rep.len(48));
        }
        gpu.close();
        if (gpu.chain) {
            gpu.open();
            for (u64 i = WARM + 1; i <= last; ++i)
                if (rows[i].got) {
                    ubyte expected[32];
                    require(!gpu.run(audit[i].word[0], expected) &&
                                !memcmp(expected, audit[i].data, 32),
                            "chain replay");
                }
            gpu.close();
        }
        require(last == u64(WARM + n) && stamped == sent, "incomplete responder log");
        if (gpu.chain) {
            FILE *aux = fopen((string(path) + ".gpu_ms").c_str(), "wbx");
            syscheck(aux, "open event log");
            size_t records = fwrite(events.data() + 1, sizeof(float), last, aux);
            syscheck(!fclose(aux) && records == last, "write event log");
        }
        FILE *result = fopen(path, "wbx");
        syscheck(result, "open server file");
        size_t count = fwrite(rows.data() + 1, sizeof(Server), maxrows - 1, result);
        syscheck(!fclose(result) && count == size_t(maxrows - 1), "write results");
        return 0;
    } catch (const exception &e) {
        fprintf(stderr, "responder: %s\n", e.what());
        shutdown(ctrl, SHUT_RDWR);
        return 1;
    }
}
} // namespace
#endif

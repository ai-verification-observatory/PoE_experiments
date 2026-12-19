// Local reliable connection with CPU scheduling counters and optional mailbox observer.
#include "base.hpp"
#include "detail.hpp"
static void target_buffer(Link &link) {
    auto &host = link.host;
    auto &ptr = link.ptr;
    auto &remote = link.remote;
    auto target = link.target;
    constexpr size_t length = 65536;

    require(!posix_memalign(&host, 4096, length), "host buffer");
    memset(host, 0, length);
    driver(cuMemHostRegister(host, length, CU_MEMHOSTREGISTER_DEVICEMAP), "pin host mailbox");
    driver(cuMemHostGetDevicePointer(&ptr, host, 0), "map host mailbox");
    remote = ibv_reg_mr(target, host, length,
                        IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_WRITE);
}
struct TraceLink : Link {
    void transfer(void *address, W len, bool put, Gap &gap) {
        U phase = put ? (len == 40 ? 10 : 20) : (len == 8 ? 30 : 40);
        uintptr_t off = uintptr_t(address) - uintptr_t(&io);
        require(off + len <= sizeof(io), "mailbox bounds");
        ibv_sge sg{uintptr_t(address), len, local->lkey};
        ibv_send_wr wr{}, *bad = nullptr;
        wr.sg_list = &sg;
        wr.num_sge = 1;
        wr.send_flags = IBV_SEND_SIGNALED;
        wr.opcode = put ? IBV_WR_RDMA_WRITE : IBV_WR_RDMA_READ;
        wr.wr.rdma.remote_addr = uintptr_t(host) + off;
        wr.wr.rdma.rkey = remote->rkey;
        gap.tick(now(), phase);
        verbs(ibv_post_send(a, &wr, &bad), "post witness operation");
        U sent = now();
        gap.tick(sent, phase + 1);
        U deadline = sent + 1000000000;
        ibv_wc wc{};
        for (;;) {
            int n = ibv_poll_cq(cq, 1, &wc);
            U t = now();
            gap.tick(t, phase + 2);
            if (n == 1)
                break;
            if (n < 0 || t > deadline)
                throw runtime_error("local completion timeout");
            _mm_pause();
        }
        if (wc.status != IBV_WC_SUCCESS)
            throw runtime_error(string(put ? "write " : "read ") + to_string(len) +
                                " bytes, after " + to_string(operations) +
                                " completions: " + ibv_wc_status_str(wc.status) + " vendor " +
                                to_string(wc.vendor_err));
        ++operations;
        require(wc.opcode == (put ? IBV_WC_RDMA_WRITE : IBV_WC_RDMA_READ), "operation mismatch");
    }
};
extern "C" int inference_trial(const char *directory, int n, int hz) {
    try {
        require(n > 0 && n <= 1000000 && (hz == 20000 || hz == 3), "schedule");
        constexpr int warm = 128;
        int count = n + warm;
        Pin affinity(stoi(getenv("POE_HELPER_CPU")));
        setup();
        U seed;
        randombytes_buf(&seed, 8);
        Cipher req, rep;
        ubyte keys[64];
        memcpy(keys, req.key, 32);
        memcpy(keys + 32, rep.key, 32);
        Device gpu;
        gpu.init(keys, seed, count);
        TraceLink link;
        link.start();
        vector<Stamp> gpu_log(count);
        vector<Timings> timing(count);
        vector<array<ubyte, 16>> nonce(count);
        randombytes_buf(nonce.data(), count * 16);
        vector<U> delays(count);
        U rngseed;
        randombytes_buf(&rngseed, 8);
        mt19937_64 rng(rngseed);
        exponential_distribution<double> gap(hz / double(NS));
        for (auto &d : delays)
            d = U(gap(rng));
        require(link.host, "host buffer only");
        int fd = open("/proc/thread-self/schedstat", O_RDONLY | O_CLOEXEC);
        syscheck(fd >= 0, "open schedstat");
        vector<Observation> obs(count);
        Tap tap((Mail *)link.host, count);
        gpu.launch(count, reinterpret_cast<Mail *>(link.ptr), Ring{});
        U last = 0;
        for (int i = 0; i < count; i++) {
            if (i >= warm) {
                U due = now() + delays[i];
                if (hz < 100 && delays[i] > 300000) {
                    U target = due - 100000;
                    timespec wake{long(target / NS), long(target % NS)};
                    while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &wake, nullptr) ==
                           EINTR) {
                    }
                }
                while (now() < due)
                    _mm_pause();
            }
            U id = i + 1;
            Body body{};
            memcpy(body.word, nonce[i].data(), 16);
            Frame frame{};
            req.seal(frame, id, body, 16);
            memcpy(link.io.request.frame, &frame, 40);
            link.io.request.ready = id;
            auto &t = timing[i];
            auto &o = obs[i];
            o.before = sample(fd);
            t.start = now();
            o.gap.last = t.start;
            // The serial witness waits for each completion. Data then sequence
            // arrive on the same ordered connection. The GPU publishes the
            // response sequence after all lanes have fenced the response.
            link.transfer(link.io.request.frame, 40, true, o.gap);
            link.transfer(&link.io.request.ready, 8, true, o.gap);
            o.posted = now();
            do {
                link.transfer(&link.io.reply.ready, 8, false, o.gap);
                ++t.reads;
                if (now() - t.start > 1000000000ULL)
                    throw runtime_error("GPU completion timeout at " + to_string(id));
            } while (link.io.reply.ready != id);
            o.flag = now();
            link.transfer(link.io.reply.frame, 72, false, o.gap);
            t.end = now();
            o.gap.tick(t.end, 50);
            o.after = sample(fd);
            Frame answer{};
            memcpy(&answer, link.io.reply.frame, 72);
            Body got{};
            require(rep.open(got, answer, 48, last) && last == id, "reply authentication/order");
            reference(seed, body.word[0] & MASK, body.data);
            require(!memcmp(&got, &body, 48), "nonce or GPU bytes mismatch");
        }
        gpu.wait(count, gpu_log.data());
        tap.join();
        close(fd);
        link.finish();
        driver(cuMemHostUnregister(link.host), "unregister host");
        free(link.host);
        gpu.release();
        auto save = [&](const char *name, const void *ptr, size_t bytes) {
            string path = string(directory) + "/" + name;
            auto f = fopen(path.c_str(), "wbx");
            syscheck(f && fwrite(ptr, bytes, 1, f) == 1 && !fclose(f), "save records");
        };
        save("cpu.bin", obs.data(), obs.size() * sizeof(Observation));
        if (!tap.times.empty())
            save("tap.bin", tap.times.data(), tap.times.size() * sizeof(U));
        save("witness.bin", timing.data(), timing.size() * sizeof(Timings));
        save("gpu.bin", gpu_log.data(), gpu_log.size() * sizeof(Stamp));
        printf("Verified %d plus %d warmup. No responder CPU call in the loop.\n", n, warm);
        return 0;
    } catch (const exception &e) {
        fprintf(stderr, "local RoCE error: %s\n", e.what());
        return 1;
    }
}

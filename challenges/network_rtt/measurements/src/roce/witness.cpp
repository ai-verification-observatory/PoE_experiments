// CPU-only witness. No clock read by the CPU enters either timestamp field.
#include "ud.hpp"
using namespace push;
struct alignas(128) Buffers {
    Frame out;
    alignas(128) ubyte header[grh];
    Frame in;
};
static_assert(offsetof(Buffers, in) == offsetof(Buffers, header) + grh);
static u64 completion(ibv_cq *cq, u64 id, unsigned source = 0) {
    auto x = reinterpret_cast<ibv_cq_ex *>(cq);
    ibv_poll_cq_attr a{};
    const auto deadline = now() + 4 * NS;
    int rc;
    while ((rc = ibv_start_poll(x, &a)) == ENOENT) {
        if (now() > deadline)
            throw runtime_error(source ? "reply missing" : "send completion missing");
        _mm_pause();
    }
    check(rc, "poll");
    bool valid = x->status == IBV_WC_SUCCESS && x->wr_id == id &&
                 ibv_wc_read_opcode(x) == (source ? IBV_WC_RECV : IBV_WC_SEND);
    if (valid && source)
        valid = ibv_wc_read_src_qp(x) == source && ibv_wc_read_byte_len(x) == grh + 72;
    const auto ns = valid ? ibv_wc_read_completion_wallclock_ns(x) : 0;
    ibv_end_poll(x);
    require(ns, "incorrect completion or missing NIC timestamp");
    return ns;
}
int main(int argc, char **argv) {
    try {
        alarm(300);
        require(argc == 7, "arguments");
        int n = stoi(argv[1]) + WARM, hz = stoi(argv[2]);
        const int pause_us = stoi(argv[5]);
        require(pause_us == 0 || (pause_us == 2000 && n <= 512), "poll delay");
        require(n > WARM && n <= 1000000 + WARM && (hz == 3 || hz == 20000), "schedule");
        setup();
        Pin bind(stoi(argv[6]));
        Buffers buf{};
        Endpoint ep;
        if (!ep.open(argv[3])) {
            fprintf(stderr, "No RoCE v2 endpoint on the witness interface\n");
            return 77;
        }
        ep.allocate(&buf, sizeof(buf));
        vector<array<ubyte, 16>> nonce(n);
        randombytes_buf(nonce.data(), 16 * n);
        u64 entropy;
        randombytes_buf(&entropy, 8);
        mt19937_64 rng(entropy);
        exponential_distribution<double> gap(hz / double(NS));
        vector<Times> rows(n);
        require(fwrite(&ep.me, sizeof(Peer), 1, stdout) == 1 && !fflush(stdout), "offer");
        Challenge cfg{};
        require(fread(&cfg, sizeof(cfg), 1, stdin) == 1, "setup");
        ep.address(cfg.responder, argv[4]);
        Cipher req, rep;
        memcpy(req.key, cfg.keys, 32);
        memcpy(rep.key, cfg.keys + 32, 32);
        u64 last = 0;
        for (int i = 0; i < n; ++i) {
            u64 id = i + 1;
            ep.recv(buf.header, grh + 72, id);
            Body b{};
            memcpy(b.word, nonce[i].data(), 16);
            req.seal(buf.out, id, b, 16);
            ibv_sge sg{uintptr_t(&buf.out), 40, ep.mr->lkey};
            ibv_send_wr wr{}, *bad = nullptr;
            wr.wr_id = id;
            wr.opcode = IBV_WR_SEND;
            wr.send_flags = IBV_SEND_SIGNALED;
            wr.sg_list = &sg;
            wr.num_sge = 1;
            wr.wr.ud.ah = ep.ah;
            wr.wr.ud.remote_qpn = cfg.responder.qpn;
            wr.wr.ud.remote_qkey = cfg.responder.qkey;
            if (i >= WARM) {
                u64 due = now() + u64(gap(rng));
                if (hz < 100 && due > now() + 300000) {
                    u64 goal = due - 100000;
                    timespec ts{long(goal / NS), long(goal % NS)};
                    while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr) == EINTR) {
                    }
                }
                while (now() < due)
                    _mm_pause();
            }
            // The receive is already posted. No network operation depends on the
            // witness polling either of these two local completion queues.
            check(ibv_post_send(ep.qp, &wr, &bad), "send challenge");
            if (pause_us && i >= WARM) {
                timespec ts{0, long(pause_us) * 1000};
                while (nanosleep(&ts, &ts) < 0)
                    syscheck(errno == EINTR, "sleep");
            }
            u64 tx = completion(ep.tx, id);
            u64 rx = completion(ep.rx, id, cfg.responder.qpn);
            require(rx > tx && (!i || tx > rows[i - 1].rx), "invalid NIC timestamp pair");
            Body got{};
            require(rep.open(got, buf.in, 48, last) && last == id, "reply authentication or order");
            reference(cfg.seed, b.word[0] & MASK, b.data);
            require(!memcmp(&got, &b, sizeof(b)), "nonce or GPU answer");
            rows[i] = {tx, rx};
        }
        fprintf(stderr, "Verified %d authenticated replies including warmup, one SEND each\n", n);
        require(putchar('D') != EOF && !fflush(stdout), "done");
        require(fwrite(rows.data(), sizeof(Times), n, stdout) == size_t(n) && !fflush(stdout),
                "timestamps");
        return 0;
    } catch (const exception &e) {
        fprintf(stderr, "witness: %s\n", e.what());
        return 1;
    }
}

#pragma once
#include <infiniband/verbs.h>
#include "gpu.hpp"
#include "../src/common.hpp"
using namespace pairrtt;

struct Info {
    ibv_gid gid;
    unsigned qpn;
};
struct Setup {
    Info target;
    U offset, seed;
    W token;
    unsigned char keys[64];
};
struct Time {
    U start, end, polls;
};
static void checked(int err, const char *op) {
    if (err)
        throw runtime_error(string(op) + ": " + strerror(err > 0 ? err : errno));
}
struct Endpoint {
    ibv_context *ctx = nullptr;
    ibv_pd *pd = nullptr;
    ibv_cq *cq = nullptr;
    ibv_qp *qp = nullptr;
    ibv_mr *mr = nullptr;
    Info info{};
    int idx = -1;
    // Match the supplied interface address on the first port.
    bool open(const char *ip) {
        int n = 0;
        auto list = ibv_get_device_list(&n);
        if (!list || !n) {
            if (list)
                ibv_free_device_list(list);
            return false;
        }
        in_addr addr{};
        require(inet_pton(AF_INET, ip, &addr) == 1, "local address");
        for (int i = 0; i < n && !ctx; i++) {
            auto c = ibv_open_device(list[i]);
            if (!c)
                continue;
            ibv_port_attr port{};
            if (!ibv_query_port(c, 1, &port) && port.state == IBV_PORT_ACTIVE &&
                port.link_layer == IBV_LINK_LAYER_ETHERNET) {
                for (int j = 0; j < port.gid_tbl_len; j++) {
                    ibv_gid_entry row{};
                    if (!ibv_query_gid_ex(c, 1, j, &row, 0) &&
                        row.gid_type == IBV_GID_TYPE_ROCE_V2 &&
                        IN6_IS_ADDR_V4MAPPED(reinterpret_cast<const in6_addr *>(&row.gid)) &&
                        !memcmp(row.gid.raw + 12, &addr, 4)) {
                        info.gid = row.gid;
                        idx = j;
                        ctx = c;
                        break;
                    }
                }
            }
            if (!ctx)
                ibv_close_device(c);
        }
        ibv_free_device_list(list);
        return ctx != nullptr;
    }
    void allocate(void *buf, bool target, size_t length = 4096) {
        pd = ibv_alloc_pd(ctx);
        cq = ibv_create_cq(ctx, 32, nullptr, nullptr, 0);
        syscheck(pd && cq, "verbs resources");
        ibv_qp_init_attr p{};
        p.send_cq = p.recv_cq = cq;
        p.cap = {16, 1, 1, 1, 0};
        p.qp_type = IBV_QPT_RC;
        qp = ibv_create_qp(pd, &p);
        syscheck(qp, "create RC endpoint");
        info.qpn = qp->qp_num;
        int access = target ? (IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_WRITE) : 0;
        mr = ibv_reg_mr(pd, buf, length, IBV_ACCESS_LOCAL_WRITE | access);
        syscheck(mr, "register mailbox");
        ibv_qp_attr a{};
        a.qp_state = IBV_QPS_INIT;
        a.port_num = 1;
        a.qp_access_flags = access;
        checked(ibv_modify_qp(qp, &a,
                              IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS),
                "INIT");
    }
    void connect_to(Info peer, const char *ip) {
        in_addr addr{};
        require(inet_pton(AF_INET, ip, &addr) == 1 &&
                    IN6_IS_ADDR_V4MAPPED(reinterpret_cast<const in6_addr *>(&peer.gid)) &&
                    !memcmp(peer.gid.raw + 12, &addr, 4),
                "unexpected peer");
        ibv_qp_attr a{};
        a.qp_state = IBV_QPS_RTR;
        a.path_mtu = IBV_MTU_1024;
        a.dest_qp_num = peer.qpn;
        a.max_dest_rd_atomic = 1;
        a.min_rnr_timer = 12;
        a.ah_attr.is_global = 1;
        a.ah_attr.port_num = 1;
        a.ah_attr.grh.dgid = peer.gid;
        a.ah_attr.grh.sgid_index = idx;
        a.ah_attr.grh.hop_limit = 1;
        checked(ibv_modify_qp(qp, &a,
                              IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                                  IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER),
                "RTR");
        a = {};
        a.qp_state = IBV_QPS_RTS;
        a.timeout = 14;
        a.retry_cnt = 3;
        a.rnr_retry = 3;
        a.max_rd_atomic = 1;
        checked(ibv_modify_qp(qp, &a,
                              IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
                                  IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC),
                "RTS");
    }
    void close_all(bool close_context = true) {
        ibv_wc wc{};
        require(ibv_poll_cq(cq, 1, &wc) == 0, "unconsumed completion");
        checked(ibv_destroy_qp(qp), "close queue");
        checked(ibv_dereg_mr(mr), "release region");
        checked(ibv_destroy_cq(cq), "close CQ");
        checked(ibv_dealloc_pd(pd), "release protection domain");
        if (close_context)
            checked(ibv_close_device(ctx), "close NIC");
    }
};
static_assert(sizeof(Mail) <= 4096);
[[maybe_unused]] static void save(const char *directory, const char *name, const void *ptr,
                                  size_t bytes) {
    auto path = string(directory) + "/" + name;
    auto f = fopen(path.c_str(), "wbx");
    syscheck(f && fwrite(ptr, bytes, 1, f) == 1 && !fclose(f), "save trace");
}

#if defined(CPU_ONLY) || defined(LOCAL_RC)
// The CPU owns the active queue. Wait for every completion, issue the
// request before the ready flag and fetch the reply only after publication.
static void challenge(Endpoint &ep, Mail *m, const Setup &config, int hz, vector<Time> &times) {
    int n = int(times.size());
    Cipher req, rep;
    memcpy(req.key, config.keys, 32);
    memcpy(rep.key, config.keys + 32, 32);

    auto op = [&](void *addr, W len, bool wr) {
        U off = uintptr_t(addr) - uintptr_t(m);
        require(off + len <= sizeof(Mail), "offset");
        ibv_sge sge{uintptr_t(addr), len, ep.mr->lkey};
        ibv_send_wr work{}, *bad = nullptr;
        work.sg_list = &sge;
        work.num_sge = 1;
        work.send_flags = IBV_SEND_SIGNALED;
        work.opcode = wr ? IBV_WR_RDMA_WRITE : IBV_WR_RDMA_READ;
        work.wr.rdma.remote_addr = config.offset + off;
        work.wr.rdma.rkey = config.token;
        checked(ibv_post_send(ep.qp, &work, &bad), "post");
        ibv_wc wc{};
        U end = now() + NS;
        int done;
        while ((done = ibv_poll_cq(ep.cq, 1, &wc)) == 0) {
            require(now() < end, "CQ timeout");
            _mm_pause();
        }
        require(done == 1 && wc.status == IBV_WC_SUCCESS &&
                    wc.opcode == (wr ? IBV_WC_RDMA_WRITE : IBV_WC_RDMA_READ),
                "operation failed");
    };
    U last = 0;
    vector<array<ubyte, 16>> nonce(n);
    randombytes_buf(nonce.data(), 16 * n);
    U entropy;
    randombytes_buf(&entropy, 8);
    mt19937_64 rng(entropy);
    exponential_distribution<double> gap(hz / double(NS));
    for (int i = 0; i < n; i++) {
        if (i >= WARM) {
            U due = now() + U(gap(rng));
            if (hz < 100 && due > now() + 300000) {
                U wake = due - 100000;
                timespec target{long(wake / NS), long(wake % NS)};
                while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &target, nullptr) == EINTR) {
                }
            }
            while (now() < due)
                _mm_pause();
        }
        U id = i + 1;
        Body body{};
        memcpy(body.word, nonce[i].data(), 16);
        Frame f{};
        req.seal(f, id, body, 16);
        memcpy(m->request.frame, &f, 40);
        m->request.ready = id;
        auto &t = times[i];
        t.start = now();
        op(m->request.frame, 40, true);
        op(&m->request.ready, 8, true);
        do {
            op(&m->reply.ready, 8, false);
            ++t.polls;
            require(now() - t.start < 2 * NS, "answer timeout");
        } while (m->reply.ready != id);
        op(m->reply.frame, 72, false);
        t.end = now();
        Body got{};
        memcpy(&f, m->reply.frame, 72);
        require(rep.open(got, f, 48, last) && last == id, "verification");
        reference(config.seed, body.word[0] & MASK, body.data);
        require(!memcmp(&got, &body, 48), "bad GPU response");
    }
}
#endif

// An isolated RoCE v2 unreliable-datagram queue pair. No remote memory access.
#pragma once
#include <infiniband/verbs.h>
#ifndef CPU_ONLY
#include <infiniband/mlx5dv.h>
#endif
#include "common.hpp"

namespace push {
using namespace pairrtt;
constexpr unsigned depth = 32;
constexpr unsigned grh = 40; // receive headroom required by UD
struct Peer {
    ibv_gid gid;
    uint32_t qpn, qkey;
};
struct Challenge {
    Peer responder;
    u64 seed;
    ubyte keys[64];
};
struct Times {
    u64 tx, rx;
};
static_assert(sizeof(Frame) == 72 && sizeof(Times) == 16);

inline void check(int rc, const char *op) {
    if (rc)
        throw runtime_error(string(op) + " " + strerror(rc > 0 ? rc : errno));
}
struct Endpoint {
    ibv_context *ctx = nullptr;
    ibv_pd *pd = nullptr;
    ibv_qp *qp = nullptr;
    ibv_cq *rx = nullptr, *tx = nullptr;
    ibv_ah *ah = nullptr;
    ibv_mr *mr = nullptr;
    Peer me{};
    int idx = -1;
    bool open(const char *ip) {
        in_addr a{};
        require(inet_pton(AF_INET, ip, &a) == 1, "local address");
        int n = 0;
        auto list = ibv_get_device_list(&n);
        if (!list)
            return false;
        for (int i = 0; i < n && !ctx; i++) {
            auto c = ibv_open_device(list[i]);
            if (!c)
                continue;
            ibv_port_attr p{};
            if (!ibv_query_port(c, 1, &p) && p.state == IBV_PORT_ACTIVE &&
                p.link_layer == IBV_LINK_LAYER_ETHERNET) {
                for (int j = 0; j < p.gid_tbl_len; j++) {
                    ibv_gid_entry g{};
                    if (!ibv_query_gid_ex(c, 1, j, &g, 0) && g.gid_type == IBV_GID_TYPE_ROCE_V2 &&
                        g.gid.raw[10] == 255 && g.gid.raw[11] == 255 &&
                        !memcmp(g.gid.raw + 12, &a, 4)) {
                        me.gid = g.gid;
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
    void allocate(void *buf, size_t bytes) {
        pd = ibv_alloc_pd(ctx);
        syscheck(pd, "pd");
        mr = ibv_reg_mr(pd, buf, bytes, IBV_ACCESS_LOCAL_WRITE);
        syscheck(mr, "local buffer registration");
        ibv_qp_init_attr_ex q{};
        q.cap = {depth, depth, 1, 1, 0};
        q.qp_type = IBV_QPT_UD;
        q.comp_mask = IBV_QP_INIT_ATTR_PD;
        q.pd = pd;
#ifdef CPU_ONLY
        auto stamped = [&] {
            ibv_cq_init_attr_ex a{};
            a.cqe = 64;
            a.wc_flags = IBV_WC_STANDARD_FLAGS | IBV_WC_EX_WITH_COMPLETION_TIMESTAMP_WALLCLOCK;
            auto cq = ibv_create_cq_ex(ctx, &a);
            syscheck(cq, "timestamped CQ");
            return ibv_cq_ex_to_cq(cq);
        };
        q.send_cq = tx = stamped();
        q.recv_cq = rx = stamped();
        qp = ibv_create_qp_ex(ctx, &q);
#else
        q.send_cq = tx = ibv_create_cq(ctx, 64, nullptr, nullptr, 0);
        q.recv_cq = rx = ibv_create_cq(ctx, 64, nullptr, nullptr, 0);
        syscheck(tx && rx, "completion queues");
        mlx5dv_qp_init_attr dv{};
        dv.comp_mask = MLX5DV_QP_INIT_ATTR_MASK_QP_CREATE_FLAGS;
        dv.create_flags = MLX5DV_QP_CREATE_DISABLE_SCATTER_TO_CQE;
        qp = mlx5dv_create_qp(ctx, &q, &dv);
#endif
        syscheck(qp, "UD queue");
        me.qpn = qp->qp_num;
        do {
            randombytes_buf(&me.qkey, 4);
            me.qkey &= 0x7fffffff;
        } while (!me.qkey);
        ibv_qp_attr a{};
        a.qp_state = IBV_QPS_INIT;
        a.port_num = 1;
        a.qkey = me.qkey;
        check(ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_QKEY),
              "init");
        a = {};
        a.qp_state = IBV_QPS_RTR;
        check(ibv_modify_qp(qp, &a, IBV_QP_STATE), "rtr");
        a.qp_state = IBV_QPS_RTS;
        check(ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_SQ_PSN), "rts");
    }
    void address(Peer p, const char *ip) {
        in_addr addr{};
        require(inet_pton(AF_INET, ip, &addr) == 1 && !memcmp(p.gid.raw + 12, &addr, 4) &&
                    p.qpn > 1 && p.qpn < 0x1000000 && p.qkey && !(p.qkey >> 31),
                "peer");
        ibv_ah_attr a{};
        a.port_num = 1;
        a.is_global = 1;
        a.grh.hop_limit = 1;
        a.grh.dgid = p.gid;
        a.grh.sgid_index = idx;
        ah = ibv_create_ah(pd, &a);
        syscheck(ah, "address handle");
    }
    void recv(void *buf, unsigned bytes, u64 id) {
        ibv_sge sg{uintptr_t(buf), bytes, mr->lkey};
        ibv_recv_wr wr{}, *bad = nullptr;
        wr.wr_id = id;
        wr.sg_list = &sg;
        wr.num_sge = 1;
        check(ibv_post_recv(qp, &wr, &bad), "post receive");
    }
    ~Endpoint() {
        if (qp)
            ibv_destroy_qp(qp);
        if (ah)
            ibv_destroy_ah(ah);
        if (tx)
            ibv_destroy_cq(tx);
        if (rx)
            ibv_destroy_cq(rx);
        if (mr)
            ibv_dereg_mr(mr);
        if (pd)
            ibv_dealloc_pd(pd);
        if (ctx)
            ibv_close_device(ctx);
    }
};
} // namespace push

// Strictly local benchmark. A CPU witness uses its own RC queue to write
// into a scratch allocation and fetch results through the same NIC.
// There is no remote address input or exchange of memory keys on the wire.
#include <infiniband/verbs.h>
#include <cuda.h>
#include "gpu.hpp"
#include "common.hpp"
using namespace pairrtt;

static void verbs(int rc, const char *op) {
    if (rc)
        throw runtime_error(string(op) + ": " + strerror(rc > 0 ? rc : errno));
}
static void driver(CUresult rc, const char *op) {
    if (rc != CUDA_SUCCESS) {
        const char *why = nullptr;
        cuGetErrorName(rc, &why);
        throw runtime_error(string(op) + ": " + (why ? why : "CUDA error"));
    }
}
struct Timings {
    U start, end, reads;
};
struct Link;
static void target_buffer(Link &);
struct Link {
    ibv_context *ctx = nullptr;
    ibv_pd *witness = nullptr, *target = nullptr;
    ibv_cq *cq = nullptr, *passive = nullptr;
    ibv_qp *a = nullptr, *b = nullptr;
    ibv_mr *local = nullptr, *remote = nullptr;
    alignas(4096) Mail io{};
    CUdeviceptr ptr = 0;
    void *host = nullptr;
    unsigned long operations = 0;
    int fd = -1;
    ibv_gid_entry entry{};
    void connect_local(ibv_qp *qp, ibv_qp *dest, bool responder) {
        ibv_qp_attr v{};
        v.qp_state = IBV_QPS_INIT;
        v.port_num = 1;
        v.pkey_index = 0;
        v.qp_access_flags = responder ? (IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_WRITE) : 0;
        verbs(ibv_modify_qp(qp, &v,
                            IBV_QP_STATE | IBV_QP_PORT | IBV_QP_PKEY_INDEX | IBV_QP_ACCESS_FLAGS),
              "INIT");
        v = {};
        v.qp_state = IBV_QPS_RTR;
        v.path_mtu = IBV_MTU_1024;
        v.dest_qp_num = dest->qp_num;
        v.rq_psn = 0;
        v.max_dest_rd_atomic = 1;
        v.min_rnr_timer = 12;
        v.ah_attr.is_global = 1;
        v.ah_attr.port_num = 1;
        v.ah_attr.grh.dgid = entry.gid;
        v.ah_attr.grh.sgid_index = entry.gid_index;
        v.ah_attr.grh.hop_limit = 1;
        verbs(ibv_modify_qp(qp, &v,
                            IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                                IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER),
              "RTR");
        v = {};
        v.qp_state = IBV_QPS_RTS;
        v.timeout = 14;
        v.retry_cnt = 3;
        v.rnr_retry = 3;
        v.sq_psn = 0;
        v.max_rd_atomic = 1;
        verbs(ibv_modify_qp(qp, &v,
                            IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
                                IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC),
              "RTS");
    }
    void start() {
        int ndev = 0;
        auto list = ibv_get_device_list(&ndev);
        syscheck(list, "get device list");
        const char *name = getenv("POE_RDMA_DEVICE"), *index = getenv("POE_GID_INDEX");
        require(name && index, "select POE_RDMA_DEVICE and POE_GID_INDEX");
        for (int i = 0; i < ndev; i++)
            if (!strcmp(ibv_get_device_name(list[i]), name))
                ctx = ibv_open_device(list[i]);
        ibv_free_device_list(list);
        syscheck(ctx, "open benchmark NIC");
        verbs(ibv_query_gid_ex(ctx, 1, stoi(index), &entry, 0), "RoCE GID");
        require(entry.gid_type == IBV_GID_TYPE_ROCE_V2, "RoCE v2");
        witness = ibv_alloc_pd(ctx);
        target = ibv_alloc_pd(ctx);
        cq = ibv_create_cq(ctx, 32, nullptr, nullptr, 0);
        passive = ibv_create_cq(ctx, 32, nullptr, nullptr, 0);
        syscheck(witness && target && cq && passive, "queue resources");
        ibv_qp_init_attr p{};
        p.send_cq = p.recv_cq = cq;
        p.cap = {16, 1, 1, 1, 0};
        p.qp_type = IBV_QPT_RC;
        a = ibv_create_qp(witness, &p);
        p.send_cq = p.recv_cq = passive;
        b = ibv_create_qp(target, &p);
        syscheck(a && b, "create RC queues");
        local = ibv_reg_mr(witness, &io, sizeof(io), IBV_ACCESS_LOCAL_WRITE);
        syscheck(local, "register CPU buffers");
        target_buffer(*this);
        syscheck(remote, "register isolated mailbox");
        connect_local(a, b, false);
        connect_local(b, a, true);
    }
    void finish() {
        ibv_wc pending{};
        require(ibv_poll_cq(passive, 1, &pending) == 0, "unexpected event on passive responder");
        verbs(ibv_destroy_qp(a), "sender close");
        verbs(ibv_destroy_qp(b), "responder close");
        verbs(ibv_dereg_mr(local), "host deregister");
        verbs(ibv_dereg_mr(remote), "GPU deregister");
        verbs(ibv_destroy_cq(cq), "active cq");
        verbs(ibv_destroy_cq(passive), "passive cq");
        verbs(ibv_dealloc_pd(witness), "active pd");
        verbs(ibv_dealloc_pd(target), "passive pd");
        verbs(ibv_close_device(ctx), "close device");
    }
};

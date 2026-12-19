#include "ud.hpp"
#include "queue.hpp"
#include <set>

namespace push {
static_assert(sizeof(mlx5_cqe64) == 64 && offsetof(mlx5_cqe64, op_own) == 63 &&
              offsetof(mlx5_cqe64, flags_rqpn) == 24 && offsetof(mlx5_cqe64, byte_cnt) == 44 &&
              offsetof(mlx5_cqe64, sop_drop_qpn) == 56 && offsetof(mlx5_cqe64, wqe_counter) == 60);
static_assert(MLX5_OPCODE_SEND == 10 && MLX5_CQE_RESP_SEND == 2 && MLX5_CQE_REQ == 0);
static_assert(MLX5_RCV_DBR == 0 && MLX5_SND_DBR == 1 && sizeof(Datagram) == 128);
struct alignas(4096) Storage {
    Datagram in[depth];
    alignas(128) W reply[18];
    Signal signal;
};
struct Send {
    mlx5_wqe_ctrl_seg ctrl;
    mlx5_wqe_datagram_seg peer;
    mlx5_wqe_data_seg data;
};
static_assert(sizeof(Send) == 80);
static void ck(cudaError_t rc) {
    if (rc != cudaSuccess)
        throw runtime_error(cudaGetErrorString(rc));
}
static constexpr uintptr_t page = 4096;
struct Mappings {
    set<uintptr_t> pages;
    void map(void *buf, size_t bytes) {
        const auto start = uintptr_t(buf);
        require(start && bytes, "queue buffer");
        for (uintptr_t p = start & ~(page - 1); p < start + bytes; p += page) {
            if (pages.count(p))
                continue;
            ck(cudaHostRegister((void *)p, page, cudaHostRegisterMapped));
            pages.insert(p);
            void *ptr = nullptr;
            ck(cudaHostGetDevicePointer(&ptr, (void *)p, 0));
            require(uintptr_t(ptr) == p, "requires unified addresses");
        }
    }
    ~Mappings() {
        for (auto p : pages)
            cudaHostUnregister((void *)p);
    }
};
static bool power2(unsigned n) { return n && !(n & (n - 1)); }
static Cq map_cq(ibv_cq *cq, Mappings &m) {
    mlx5dv_cq c{};
    mlx5dv_obj obj{};
    obj.cq.in = cq;
    obj.cq.out = &c;
    check(mlx5dv_init_obj(&obj, MLX5DV_OBJ_CQ), "completion layout");
    require(c.cqe_size == 64 && power2(c.cqe_cnt), "expected 64 byte CQEs");
    m.map(c.buf, 64 * c.cqe_cnt);
    m.map(c.dbrec, 8);
    return Cq{(W *)c.buf, (W *)c.dbrec, c.cqe_cnt};
}
static Queues prepare(Endpoint &ep, Peer peer, Storage &buffers, Mappings &m, mlx5dv_qp &qp) {
    mlx5dv_obj obj{};
    mlx5dv_ah ah{};
    obj.qp.in = ep.qp;
    obj.qp.out = &qp;
    obj.ah.in = ep.ah;
    obj.ah.out = &ah;
    check(mlx5dv_init_obj(&obj, MLX5DV_OBJ_QP | MLX5DV_OBJ_AH), "queue layout");
    require(qp.sq.stride == 64 && power2(qp.sq.wqe_cnt) && qp.sq.wqe_cnt >= 2 &&
                qp.rq.wqe_cnt == depth && qp.bf.reg && !(qp.bf.size % 8) && ah.av,
            "unsupported queue layout");
    fprintf(stderr, "Explicit CPU doorbell helper. GPU handles both queues.\n");
    Queues q{};
    q.helper = &buffers.signal;
    m.map(&buffers, sizeof(buffers));
    for (unsigned i = 0; i < depth; i++)
        ep.recv(&buffers.in[i], 80, i);
    q.rx = map_cq(ep.rx, m);
    q.tx = map_cq(ep.tx, m);
    m.map(qp.sq.buf, qp.sq.wqe_cnt * 64);
    m.map(qp.dbrec, 8);
    q.sq = (W *)qp.sq.buf;
    q.db = qp.dbrec;
    q.send_blocks = qp.sq.wqe_cnt;
    q.received_slots = qp.rq.wqe_cnt;
    q.peer = peer.qpn;
    q.local = ep.me.qpn;
    q.in = buffers.in;
    q.reply = buffers.reply;
    Send w{};
    mlx5dv_set_ctrl_seg(&w.ctrl, 0, MLX5_OPCODE_SEND, 0, q.local, MLX5_WQE_CTRL_CQ_UPDATE, 5, 0, 0);
    w.peer.av = *ah.av;
    w.peer.av.key.qkey.qkey = htobe32(peer.qkey);
    w.peer.av.dqp_dct = htobe32(0x80000000u | peer.qpn);
    mlx5dv_set_data_seg(&w.data, 72, ep.mr->lkey, uintptr_t(buffers.reply));
    for (W i = 0; i < q.send_blocks; i += 2)
        memcpy(q.sq + i * 16, &w, sizeof(w));
    q.ctrl_hi = w.ctrl.qpn_ds;
    fprintf(stderr, "UD queues initialized. RX slots %u, TX slots %u, CQ sizes %u/%u\n", depth,
            q.send_blocks / 2, q.rx.entries, q.tx.entries);
    return q;
}
// The helper does one MMIO write per GPU request.
// It never sees a packet, an authentication key, a CQE or a timing value here.
static int assist(Signal *signal, mlx5dv_qp &qp, W n, cudaEvent_t done) {
    W count = 0;
    while (count < n) {
        W spins = 0;
        while (__atomic_load_n(&signal->count, __ATOMIC_ACQUIRE) == count) {
            _mm_pause();
            if (++spins == 65536) {
                if (cudaEventQuery(done) != cudaErrorNotReady)
                    return count;
                spins = 0;
            }
        }
        auto reg = (volatile U *)((char *)qp.bf.reg + (count & 1) * qp.bf.size);
        *reg = signal->word;
        _mm_sfence();
        ++count;
    }
    return count;
}
static void transfer(int fd, void *buf, size_t bytes, bool output) {
    auto ptr = static_cast<char *>(buf);
    while (bytes) {
        auto n = output ? write(fd, ptr, bytes) : read(fd, ptr, bytes);
        if (n < 0 && errno == EINTR)
            continue;
        require(n > 0, "control pipe");
        ptr += n;
        bytes -= n;
    }
}
extern "C" int respond(int input, int output, const char *local, const char *remote, int n,
                       const char *trace) {
    try {
        setup();
        require(n > WARM && n <= 1000000 + WARM && sysconf(_SC_PAGESIZE) == page, "arguments");
        Pin pin(stoi(getenv("POE_HELPER_CPU")));
        Peer peer{};
        transfer(input, &peer, sizeof(peer), false);
        auto storage = make_unique<Storage>();
        Endpoint ep;
        require(ep.open(local), "no RoCE v2 responder");
        ep.allocate(storage.get(), sizeof(Storage));
        ep.address(peer, remote);
        ck(cudaSetDevice(0));
        Mappings m;
        mlx5dv_qp qp{};
        Queues q = prepare(ep, peer, *storage, m, qp);
        Challenge cfg{};
        cfg.responder = ep.me;
        randombytes_buf(cfg.keys, sizeof(cfg.keys));
        randombytes_buf(&cfg.seed, 8);
        Device gpu;
        gpu.init(cfg.keys, cfg.seed, n);
        start(gpu, q, n);
        // Keep the registered pages alive until the persistent kernel exits,
        // including a broken setup pipe or a missing challenge.
        int helped = 0;
        try {
            transfer(output, &cfg, sizeof(cfg), true);
            helped = assist(q.helper, qp, n, gpu.done);
        } catch (...) {
            cudaEventSynchronize(gpu.done);
            gpu.release();
            throw;
        }
        ck(cudaEventSynchronize(gpu.done));
        Status result{};
        ck(cudaMemcpy(&result, gpu.status, sizeof(result), cudaMemcpyDeviceToHost));
        gpu.release();
        fprintf(stderr, "GPU received and sent %u, error %d, helper writes %d\n", result.count,
                result.code, helped);
        require(!result.code && result.count == unsigned(n) && helped == n,
                "GPU queue failure");
        char marker;
        transfer(input, &marker, 1, false);
        require(marker == 'D', "witness failed");
        vector<Times> rows(n);
        transfer(input, rows.data(), sizeof(Times) * n, false);
        auto f = fopen(trace, "wbx");
        syscheck(f, "trace");
        bool ok = fwrite(rows.data(), sizeof(Times), n, f) == size_t(n);
        syscheck(!fclose(f) && ok, "trace write");
        return 0;
    } catch (const exception &e) {
        fprintf(stderr, "responder: %s\n", e.what());
        return 1;
    }
}
} // namespace push

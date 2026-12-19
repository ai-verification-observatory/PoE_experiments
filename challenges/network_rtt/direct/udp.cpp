#include <linux/io_uring.h>
#include <sys/syscall.h>
#include <sys/mman.h>
#include "gpu.hpp"
#include "../src/common.hpp"
using namespace pairrtt;
static void check(cudaError_t result) {
    if (result != cudaSuccess)
        throw runtime_error(cudaGetErrorString(result));
}
struct Session {
    int fd = -1;
    unsigned char *region = nullptr, *mapped = nullptr;
    io_uring_params p{};
    Ring ring{};
    Mail *box = nullptr;
    ~Session() {
        if (fd >= 0)
            close(fd);
        if (mapped)
            cudaHostUnregister(region);
        if (region && region != MAP_FAILED)
            munmap(region, 12288);
    }
    void prepare(int sock, int cpu) {
        require(sysconf(_SC_PAGESIZE) == 4096, "page size");
        region = (unsigned char *)mmap(nullptr, 12288, PROT_READ | PROT_WRITE,
                                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        syscheck(region != MAP_FAILED, "mmap");
        memset(region, 0, 12288);
        auto sqes = (io_uring_sqe *)(region + 4096);
        Mail *host = (Mail *)(region + 8192);
        p.flags = IORING_SETUP_SQPOLL | IORING_SETUP_SQ_AFF | IORING_SETUP_NO_MMAP |
                  IORING_SETUP_NO_SQARRAY;
        p.sq_thread_cpu = cpu;
        p.sq_thread_idle = 12000;
        p.sq_off.user_addr = uintptr_t(sqes);
        p.cq_off.user_addr = uintptr_t(region);
        fd = syscall(__NR_io_uring_setup, 8, &p);
        syscheck(fd >= 0, "io_uring_setup");
        require(p.sq_entries == 8 && p.cq_off.cqes + 16 * p.cq_entries <= 4096, "queue size");
        require((p.features & IORING_FEAT_SQPOLL_NONFIXED) != 0, "SQPOLL support");
        // Host defines the only two operations ahead of time. The GPU sees
        // the indices, completion entries and buffers, and advances the tails.
        for (unsigned i = 0; i < p.sq_entries; ++i) {
            auto &sq = sqes[i];
            bool tx = i & 1;
            sq.opcode = tx ? IORING_OP_SEND : IORING_OP_RECV;
            sq.fd = sock;
            sq.user_data = tx ? 1 : 0;
            sq.addr = uintptr_t(tx ? host->reply.frame : host->request.frame);
            sq.len = tx ? 72 : 40;
            sq.msg_flags = tx ? MSG_NOSIGNAL : MSG_TRUNC;
        }
        check(cudaHostRegister(region, 12288, cudaHostRegisterMapped));
        check(cudaHostGetDevicePointer((void **)&mapped, region, 0));
        box = (Mail *)(mapped + 8192);
        ring = Ring{(W *)(mapped + p.sq_off.tail), (W *)(mapped + p.cq_off.tail),
                    (W *)(mapped + p.cq_off.head), (W *)(mapped + p.cq_off.cqes), p.cq_entries - 1};
    }
    W word(unsigned off) const { return __atomic_load_n((W *)(region + off), __ATOMIC_ACQUIRE); }
    void ready() {
        auto deadline = now() + 3000000000ULL;
        int wakes = 0;
        while (word(p.sq_off.head) == 0) {
            if (word(p.sq_off.tail) && (word(p.sq_off.flags) & IORING_SQ_NEED_WAKEUP)) {
                syscheck(
                    syscall(__NR_io_uring_enter, fd, 0, 0, IORING_ENTER_SQ_WAKEUP, nullptr, 0) >= 0,
                    "wakeup");
                ++wakes;
            }
            require(now() < deadline, "first receive not consumed");
            _mm_pause();
        }
        fprintf(stderr, "First receive posted, startup wakeups %d\n", wakes);
    }
    void diagnose(int sock) {
        unsigned char tmp[80];
        int pending = recv(sock, tmp, sizeof(tmp), MSG_DONTWAIT | MSG_PEEK);
        fprintf(stderr, "SQ head/tail %u %u flags %u CQ head/tail %u %u pending %d\n",
                word(p.sq_off.head), word(p.sq_off.tail), word(p.sq_off.flags), word(p.cq_off.head),
                word(p.cq_off.tail), pending);
    }
    void verify(int n) {
        auto load = [&](unsigned off) {
            return __atomic_load_n((W *)(region + off), __ATOMIC_ACQUIRE);
        };
        require(load(p.sq_off.dropped) == 0 && load(p.cq_off.overflow) == 0 &&
                    load(p.cq_off.tail) == 2 * W(n) && load(p.cq_off.head) == 2 * W(n) &&
                    load(p.sq_off.tail) == 2 * W(n),
                "completion counts");
    }
};
static U cpu_time() {
    timespec t;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
    return U(t.tv_sec) * 1000000000 + t.tv_nsec;
}
// Match the listener harness ABI and its CPU witness schedule.
extern "C" int serve(int ctrl, const char *local, const char *remote, int port, int control_cpu,
                     int sq_cpu, int per, const char *order, const char *, U seed,
                     const unsigned char *keys, const char *path) {
    try {
        Pin affinity(control_cpu);
        setup();
        constexpr int skip = 16;
        int n = WARM + (per + skip) * int(strlen(order));
        require(n > 0 && n <= 2500000, "schedule");
        Device d;
        d.init(keys, seed, n);
        Socket s(local, 25);
        int no_timestamps = 0;
        syscheck(!setsockopt(s.fd, SOL_SOCKET, SO_TIMESTAMPING, &no_timestamps, sizeof(int)),
                 "server stamps off");
        s.peer(remote, port);
        vector<Stamp> log(n);
        Session session;
        session.prepare(s.fd, sq_cpu);
        d.launch(n, session.box, session.ring);
        U t = 0;
        try {
            session.ready();
            syscheck(send(ctrl, &s.port, 2, MSG_NOSIGNAL) == 2, "ready");
            t = cpu_time();
            d.wait(n, log.data());
        } catch (...) {
            cudaEventSynchronize(d.done);
            session.diagnose(s.fd);
            throw;
        }
        fprintf(stderr, "Blocked application thread CPU time plus results copy %.3f ms\n",
                (cpu_time() - t) / 1e6);
        session.verify(n);
        d.release();
        auto f = fopen(path, "wbx");
        syscheck(f && fwrite(log.data(), sizeof(Stamp), n, f) == size_t(n) && !fclose(f),
                 "GPU stamps");
        return 0;
    } catch (const exception &e) {
        fprintf(stderr, "UDP responder failure: %s\n", e.what());
        shutdown(ctrl, SHUT_RDWR);
        return 1;
    }
}

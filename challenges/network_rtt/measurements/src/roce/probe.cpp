// Same-port experiment. All addresses are within two scratch allocations owned
// by this process. No network parameters, shared memory keys or service.
#include "base.hpp"
#include <sys/mman.h>
#include <sys/ioctl.h>
#include <linux/dma-buf.h>
#include <sstream>
#include <iomanip>
constexpr size_t bytes = 65536, flag = offsetof(Slot, ready);
static_assert(flag == 128 && sizeof(Mail) >= 256);
using Page = array<ubyte, bytes>;
static string kind, action;
static bool sync_ops, zero_iova;
static uintptr_t iova;
static int flush_opts, can_map;
static bool system_memory;
static Page initial, expected;
static string hexbytes(const ubyte *p, size_t n) {
    ostringstream s;
    for (size_t i = 0; i < n; ++i)
        s << hex << setfill('0') << setw(2) << int(p[i]);
    return s.str();
}
static int attr(CUdevice_attribute k) {
    int v = -1;
    auto r = cuDeviceGetAttribute(&v, k, 0);
    if (r == CUDA_ERROR_INVALID_VALUE)
        return -1;
    driver(r, "query attribute");
    return v;
}
static void store(Link &l, const Page &buf) {
    if (system_memory)
        memcpy(l.host, buf.data(), bytes);
    else
        driver(cuMemcpyHtoD(l.ptr, buf.data(), bytes), "CUDA write");
    driver(cuCtxSynchronize(), "sync write");
}
static Page readback(Link &l) {
    Page got{};
    // Include a CUDA-side read even for the GPU-mapped host control.
    driver(cuMemcpyDtoH(got.data(), l.ptr, bytes), "CUDA readback");
    if (system_memory)
        require(!memcmp(l.host, got.data(), bytes), "CPU and CUDA disagree on host");
    return got;
}
static void target_buffer(Link &l) {
    system_memory = kind == "host" || kind == "hostfd";
    if (system_memory) {
        driver(cuMemHostAlloc(&l.host, bytes, CU_MEMHOSTALLOC_DEVICEMAP), "pinned host");
        driver(cuMemHostGetDevicePointer(&l.ptr, l.host, 0), "map host");
    } else {
        driver(cuMemAlloc(&l.ptr, bytes), "allocate HBM");
        if (sync_ops) {
            unsigned one = 1;
            driver(cuPointerSetAttribute(&one, CU_POINTER_ATTRIBUTE_SYNC_MEMOPS, l.ptr),
                   "sync memops");
        }
        unsigned sync = 0;
        driver(cuPointerGetAttribute(&sync, CU_POINTER_ATTRIBUTE_SYNC_MEMOPS, l.ptr), "read sync");
        printf("sync_attribute=%u\n", sync);
    }
    store(l, initial);
    require(readback(l) == initial, "initial CUDA check");
    puts("baseline=ok");
    int access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_WRITE;
    if (kind == "host") {
        l.remote = ibv_reg_mr(l.target, l.host, bytes, access);
        iova = uintptr_t(l.host);
    } else {
        auto base = system_memory ? CUdeviceptr(l.host) : l.ptr;
        require(base % sysconf(_SC_PAGESIZE) == 0, "export alignment");
        driver(cuMemGetHandleForAddressRange(&l.fd, base, bytes,
                                             CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0),
               "export dma-buf");
        iova = zero_iova ? 0 : base;
        l.remote = ibv_reg_dmabuf_mr(l.target, 0, bytes, iova, l.fd, access);
    }
    syscheck(l.remote, "register memory region");
    require(l.remote->length == bytes, "registered size");
    puts("registered=ok");
}
static void pattern() {
    initial.fill(0xa5);
    expected = initial;
    for (unsigned i = 0; i < 10; i++) {
        W word = 0x1234abcdU + i;
        memcpy(expected.data() + 4 * i, &word, 4);
    }
    U ready = 42;
    memcpy(expected.data() + flag, &ready, 8);
}
static bool report(const char *tag, const Page &got) {
    size_t altered = 0, unexpected = 0;
    for (size_t i = 0; i < bytes; i++) {
        altered += got[i] != initial[i];
        if (!(i < 40 || (i >= flag && i < flag + 8)))
            unexpected += got[i] != initial[i];
    }
    printf("%s expected=%d original=%d changed=%zu outside=%zu data=%s flag=%s\n", tag,
           int(got == expected), int(got == initial), altered, unexpected,
           hexbytes(got.data(), 40).c_str(), hexbytes(got.data() + flag, 8).c_str());
    return got == expected;
}
static bool complete(ibv_cq *cq, ibv_wc_opcode code, const char *desc) {
    ibv_wc wc{};
    auto deadline = now() + 2 * NS;
    int n;
    while (!(n = ibv_poll_cq(cq, 1, &wc)))
        require(now() < deadline, "CQ timeout");
    require(n == 1, "CQ poll");
    printf("op=%s status=%d vendor=%u bytes=%u\n", desc, int(wc.status), wc.vendor_err,
           wc.status == IBV_WC_SUCCESS ? wc.byte_len : 0);
    if (wc.status != IBV_WC_SUCCESS)
        return false;
    require(wc.opcode == code, "completion opcode");
    return true;
}
static bool rdma(Link &l, size_t off, W len, bool wr) {
    require(off + len <= sizeof(l.io), "RDMA bounds");
    ibv_sge sg{uintptr_t(&l.io) + off, len, l.local->lkey};
    ibv_send_wr req{}, *bad = nullptr;
    req.sg_list = &sg;
    req.num_sge = 1;
    req.send_flags = IBV_SEND_SIGNALED;
    req.opcode = wr ? IBV_WR_RDMA_WRITE : IBV_WR_RDMA_READ;
    req.wr.rdma.remote_addr = iova + off;
    req.wr.rdma.rkey = l.remote->rkey;
    verbs(ibv_post_send(l.a, &req, &bad), "post rdma");
    return complete(l.cq, wr ? IBV_WC_RDMA_WRITE : IBV_WC_RDMA_READ, wr ? "WRITE" : "READ");
}
static bool message(Link &l, bool to_gpu) {
    constexpr W len = 256;
    ibv_sge host{uintptr_t(&l.io), len, l.local->lkey};
    ibv_sge dst{iova, len, l.remote->lkey};
    ibv_recv_wr receive{}, *br = nullptr;
    receive.sg_list = to_gpu ? &dst : &host;
    receive.num_sge = 1;
    verbs(ibv_post_recv(to_gpu ? l.b : l.a, &receive, &br), "post receive");
    ibv_send_wr send{}, *bs = nullptr;
    send.sg_list = to_gpu ? &host : &dst;
    send.num_sge = 1;
    send.opcode = IBV_WR_SEND;
    send.send_flags = IBV_SEND_SIGNALED;
    verbs(ibv_post_send(to_gpu ? l.a : l.b, &send, &bs), "post send");
    bool sent = complete(to_gpu ? l.cq : l.passive, IBV_WC_SEND, "SEND");
    if (!sent)
        return false;
    return complete(to_gpu ? l.passive : l.cq, IBV_WC_RECV, "RECV");
}
static void flush() {
    if (flush_opts >= 0 && (flush_opts & CU_FLUSH_GPU_DIRECT_RDMA_WRITES_OPTION_HOST)) {
        driver(cuFlushGPUDirectRDMAWrites(CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TARGET_CURRENT_CTX,
                                          CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TO_OWNER),
               "GPUDirect flush");
        puts("flushed=owner");
    } else
        puts("flushed=unsupported");
    driver(cuCtxSynchronize(), "sync");
}
static bool run(Link &l) {
    report("reference", expected);
    if (action == "read" || action == "send") {
        // No network writes precede this test. Initialize the source with CUDA.
        store(l, expected);
        require(report("producer", readback(l)), "producer");
        bool ok = action == "read" ? rdma(l, flag, 8, false) : message(l, false);
        require(readback(l) == expected, "source modified during read");
        if (!ok)
            return false;
        int skip = action == "read" ? flag : 0, n = action == "read" ? 8 : 256;
        bool valid = !memcmp((ubyte *)&l.io + skip, expected.data() + skip, n);
        printf("fetched=%d\n", valid);
        return valid;
    }
    memcpy(&l.io, expected.data(), sizeof(l.io));
    bool ok = action == "recv" ? message(l, true) : rdma(l, 0, 40, true) && rdma(l, flag, 8, true);
    bool first = report("immediate", readback(l));
    flush();
    bool second = report("synchronized", readback(l));
    usleep(50000);
    bool third = report("delayed", readback(l));
    store(l, expected);
    require(report("local_copy", readback(l)), "final CUDA write/read");
    return ok && first && second && third;
}
int main(int argc, char **argv) {
    setbuf(stdout, nullptr);
    try {
        require(argc == 5, "probe host|hostfd|gpu write|read|recv|send sync|default ptr|zero");
        kind = argv[1];
        action = argv[2];
        sync_ops = string(argv[3]) == "sync";
        zero_iova = string(argv[4]) == "zero";
        require(kind == "host" || kind == "hostfd" || kind == "gpu", "kind");
        require(action == "write" || action == "read" || action == "recv" || action == "send",
                "action");
        require((!sync_ops && !zero_iova) || kind == "gpu", "GPU options");
        CUcontext gpu;
        driver(cuInit(0), "init");
        driver(cuDevicePrimaryCtxRetain(&gpu, 0), "retain");
        driver(cuCtxSetCurrent(gpu), "context");
        flush_opts = attr(CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_FLUSH_WRITES_OPTIONS);
        can_map = attr(CU_DEVICE_ATTRIBUTE_DMA_BUF_MMAP_SUPPORTED);
        printf("memory=%s action=%s sync=%d zero=%d order=%d flush_options=%d dmabuf=%d hostfd=%d "
               "mmap=%d\n",
               kind.c_str(), action.c_str(), sync_ops, zero_iova,
               attr(CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WRITES_ORDERING), flush_opts,
               attr(CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED),
               attr(CU_DEVICE_ATTRIBUTE_HOST_ALLOC_DMA_BUF_SUPPORTED), can_map);
        pattern();
        Link l;
        l.start();
        bool pass = run(l);
        l.finish();
        if (l.fd >= 0)
            close(l.fd);
        if (system_memory)
            driver(cuMemFreeHost(l.host), "host free");
        else
            driver(cuMemFree(l.ptr), "device free");
        driver(cuCtxSetCurrent(nullptr), "clear");
        driver(cuDevicePrimaryCtxRelease(0), "release");
        puts(pass ? "PASS" : "FAIL");
        return pass ? 0 : 1;
    } catch (const exception &e) {
        fprintf(stderr, "probe: %s\n", e.what());
        return 2;
    }
}

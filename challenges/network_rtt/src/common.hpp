#pragma once
// Common transport, reference data and Linux socket timestamps.
#include <arpa/inet.h>
#include <sys/socket.h>
#include <linux/errqueue.h>
#include <linux/net_tstamp.h>
#include <pthread.h>
#include <dlfcn.h>
#include <immintrin.h>
#include <fcntl.h>
#include <unistd.h>
#include <atomic>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include <random>
#include <memory>
#include <limits>
#include <time.h>
using u64 = uint64_t;
using ubyte = unsigned char;
using ull = unsigned long long;
// Small libsodium ABI subset so a CPU witness needs only the runtime.
extern "C" {
int sodium_init();
int crypto_aead_aes256gcm_is_available();
void randombytes_buf(void *, size_t);
int crypto_aead_aes256gcm_encrypt(ubyte *, ull *, const ubyte *, ull, const ubyte *, ull,
                                  const ubyte *, const ubyte *, const ubyte *);
int crypto_aead_aes256gcm_decrypt(ubyte *, ull *, ubyte *, const ubyte *, ull, const ubyte *, ull,
                                  const ubyte *, const ubyte *);
}
namespace pairrtt {
using namespace std;
u64 now() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return u64(ts.tv_sec) * 1000000000 + ts.tv_nsec;
}
void require(bool ok, const string &what) {
    if (!ok)
        throw runtime_error(what);
}
void syscheck(bool ok, const char *op) {
    if (!ok)
        throw runtime_error(string(op) + " " + strerror(errno));
}
struct Pin {
    cpu_set_t old;
    explicit Pin(int n) {
        require(n >= 0 && n < CPU_SETSIZE, "CPU number");
        cpu_set_t cpus;
        CPU_ZERO(&cpus);
        CPU_SET(n, &cpus);
        syscheck(!sched_getaffinity(0, sizeof(old), &old), "get affinity");
        syscheck(!sched_setaffinity(0, sizeof(cpus), &cpus), "set affinity");
    }
    ~Pin() { sched_setaffinity(0, sizeof(old), &old); }
};
struct Frame {
    u64 id;
    ubyte bytes[64];
};
struct Body {
    u64 word[2];
    ubyte data[32];
};
static_assert(sizeof(Body) == 48);
struct Cipher {
    ubyte key[32];
    Cipher() { randombytes_buf(key, 32); }
    int len(int n) const { return 8 + n + 16; }
    void seal(Frame &f, u64 id, const Body &b, int n) const {
        f.id = id;
        ubyte iv[12] = {};
        memcpy(iv + 4, &id, 8);
        ull size = 0;
        if (crypto_aead_aes256gcm_encrypt(f.bytes, &size, (const ubyte *)&b, n,
                                          (const ubyte *)&f.id, 8, nullptr, iv, key) ||
            size != ull(n + 16))
            throw runtime_error("seal failed");
    }
    bool open(Body &b, const Frame &f, int n, u64 &last) const {
        if (f.id <= last)
            return false;
        {
            ubyte iv[12] = {};
            memcpy(iv + 4, &f.id, 8);
            ull size = 0;
            if (crypto_aead_aes256gcm_decrypt((ubyte *)&b, &size, nullptr, f.bytes, n + 16,
                                              (const ubyte *)&f.id, 8, iv, key) ||
                size != ull(n))
                return false;
        }
        last = f.id;
        return true;
    }
};
void selftest() {
    Cipher a, other;
    Body b{}, decoded{};
    Frame f;
    u64 last = 0;
    randombytes_buf(&b, 48);
    a.seal(f, 1, b, 48);
    f.bytes[20] ^= 1;
    require(!a.open(decoded, f, 48, last) && !last, "tamper check");
    f.bytes[20] ^= 1;
    require(!other.open(decoded, f, 48, last) && !last, "direction check");
    require(a.open(decoded, f, 48, last) && !memcmp(&decoded, &b, 48), "AEAD round trip");
    require(!a.open(decoded, f, 48, last), "duplicate check");
}
u64 timestamp(msghdr &m, uint32_t *id) {
    u64 stamp = 0;
    for (cmsghdr *c = CMSG_FIRSTHDR(&m); c; c = CMSG_NXTHDR(&m, c)) {
        if (c->cmsg_level == SOL_SOCKET && c->cmsg_type == SCM_TIMESTAMPING) {
            require(c->cmsg_len >= CMSG_LEN(sizeof(scm_timestamping)), "short timestamp");
            auto t = (scm_timestamping *)CMSG_DATA(c);
#ifdef POE_NIC_STAMPS
            constexpr int index = 2; // The raw hardware clock on this adapter.
#else
            constexpr int index = 0;
#endif
            stamp = u64(t->ts[index].tv_sec) * 1000000000 + t->ts[index].tv_nsec;
        }
        if (id && c->cmsg_level == SOL_IP && c->cmsg_type == IP_RECVERR) {
            require(c->cmsg_len >= CMSG_LEN(sizeof(sock_extended_err)), "short TX metadata");
            auto e = (sock_extended_err *)CMSG_DATA(c);
            if (e->ee_origin == SO_EE_ORIGIN_TIMESTAMPING)
                *id = e->ee_data;
        }
    }
    return stamp;
}
constexpr int WARM = 128;
constexpr u64 MASK = (1ULL << 25) - 1; // 1 GiB, 32 bytes per block
constexpr u64 NS = 1000000000;
void reference(u64 seed, u64 index, ubyte *out) {
    for (u64 k = 0; k < 4; k++) {
        u64 n = seed + (4 * index + k + 1) * 0x9e3779b97f4a7c15ULL;
        n = (n ^ (n >> 30)) * 0xbf58476d1ce4e5b9ULL;
        n = (n ^ (n >> 27)) * 0x94d049bb133111ebULL;
        n ^= n >> 31;
        memcpy(out + k * 8, &n, 8);
    }
}
void setup() {
    require(sodium_init() >= 0 && crypto_aead_aes256gcm_is_available(), "AES-256-GCM");
    selftest();
}
struct Socket {
    int fd;
    uint16_t port;
    Socket(const char *ip, int busy) {
        fd = socket(AF_INET, SOCK_DGRAM | SOCK_CLOEXEC, 0);
        syscheck(fd >= 0, "socket");
        sockaddr_in a{};
        a.sin_family = AF_INET;
        require(inet_pton(AF_INET, ip, &a.sin_addr) == 1, "local address");
        syscheck(!bind(fd, (sockaddr *)&a, sizeof a), "bind");
        socklen_t len = sizeof a;
        syscheck(!getsockname(fd, (sockaddr *)&a, &len), "getsockname");
        port = ntohs(a.sin_port);
        int buf = 4 << 20;
        syscheck(!setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &buf, sizeof buf), "receive buffer");
        if (busy)
            syscheck(!setsockopt(fd, SOL_SOCKET, SO_BUSY_POLL, &busy, sizeof busy), "busy poll");
#ifdef POE_NIC_STAMPS
        int f = SOF_TIMESTAMPING_TX_HARDWARE | SOF_TIMESTAMPING_RX_HARDWARE |
                SOF_TIMESTAMPING_RAW_HARDWARE | SOF_TIMESTAMPING_OPT_ID;
#else
        int f = SOF_TIMESTAMPING_TX_SOFTWARE | SOF_TIMESTAMPING_RX_SOFTWARE |
                SOF_TIMESTAMPING_SOFTWARE | SOF_TIMESTAMPING_OPT_ID | SOF_TIMESTAMPING_OPT_TSONLY;
#endif
        syscheck(!setsockopt(fd, SOL_SOCKET, SO_TIMESTAMPING, &f, sizeof f), "timestamping");
    }
    ~Socket() { close(fd); }
    void peer(const char *ip, uint16_t p) {
        sockaddr_in a{};
        a.sin_family = AF_INET;
        a.sin_port = htons(p);
        require(inet_pton(AF_INET, ip, &a.sin_addr) == 1, "remote address");
        syscheck(!connect(fd, (sockaddr *)&a, sizeof a), "connect");
    }
    void put(const Frame &f, int len) { syscheck(send(fd, &f, len, MSG_NOSIGNAL) == len, "send"); }
    bool get(Frame &f, int len, u64 &stamp, uint32_t *tx = nullptr) {
        alignas(cmsghdr) char ctl[256];
        iovec io{&f, sizeof f};
        msghdr m{};
        m.msg_control = ctl;
        m.msg_controllen = sizeof ctl;
        m.msg_iov = &io;
        m.msg_iovlen = 1;
        int r = recvmsg(fd, &m, MSG_DONTWAIT | (tx ? MSG_ERRQUEUE : 0));
        if (r < 0 && (errno == EAGAIN || errno == EINTR))
            return false;
        syscheck(r >= 0, "recvmsg");
        if (!tx)
            require(r == len && !(m.msg_flags & MSG_TRUNC), "unexpected frame size");
        stamp = timestamp(m, tx);
        require(stamp && !(m.msg_flags & MSG_CTRUNC), "missing timestamp");
        return true;
    }
};
} // namespace pairrtt

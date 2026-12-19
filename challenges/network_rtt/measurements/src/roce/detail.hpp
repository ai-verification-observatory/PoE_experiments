// Instrument the CPU witness. All syscalls for per-request accounting are
// outside the existing start/end timestamps. Inside we sample monotonic time
// at verbs calls and at every CQ loop iteration.
#include <atomic>
#include <memory>
#include <sys/resource.h>
#include <thread>
struct Usage {
    U begin, cpu, user, kernel, wait, involuntary, voluntary, minor, major, end;
};
static Usage sample(int fd) {
    U a = now();
    char buf[128];
    int n = pread(fd, buf, sizeof(buf) - 1, 0);
    syscheck(n > 0, "schedstat");
    buf[n] = 0;
    char *s = nullptr;
    strtoull(buf, &s, 10);
    U w = strtoull(s, nullptr, 10);
    rusage r{};
    syscheck(!getrusage(RUSAGE_THREAD, &r), "getrusage");
    timespec t{};
    syscheck(!clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t), "thread clock");
    auto ns = [](timeval v) { return U(v.tv_sec) * 1000000000 + U(v.tv_usec) * 1000; };
    return {a,
            U(t.tv_sec) * 1000000000 + U(t.tv_nsec),
            ns(r.ru_utime),
            ns(r.ru_stime),
            w,
            U(r.ru_nivcsw),
            U(r.ru_nvcsw),
            U(r.ru_minflt),
            U(r.ru_majflt),
            now()};
}
struct Gap {
    U last = 0, start = 0, end = 0, where = 0;
    void tick(U t, U stage) {
        if (t - last > end - start) {
            start = last;
            end = t;
            where = stage;
        }
        last = t;
    }
};
struct Observation {
    Usage before, after;
    Gap gap;
    U posted, flag;
};
// Optional independent reader of the GPU-published sequence on the same host.
// A timestamp gives an upper bound on when CPU-visible publication occurred.
class Tap {
    std::atomic<bool> stop{false}, ready{false};
    std::thread worker;

  public:
    std::vector<U> times;
    Tap(Mail *box, int n) {
        if (!getenv("POE_TAP_CPU"))
            return;
        times.resize(n);
        worker = std::thread([this, box, n]() {
            Pin core(stoi(getenv("POE_TAP_CPU")));
            U last = 0;
            ready.store(true);
            while (!stop.load(std::memory_order_relaxed)) {
                U id = __atomic_load_n(&box->reply.ready, __ATOMIC_ACQUIRE);
                if (id != last) {
                    U t = now();
                    require(id > last && id <= U(n), "mail sequence");
                    times[id - 1] = t;
                    last = id;
                }
                _mm_pause();
            }
        });
        while (!ready.load())
            _mm_pause();
    }
    void join() {
        stop.store(true);
        if (worker.joinable())
            worker.join();
    }
    ~Tap() { join(); }
};

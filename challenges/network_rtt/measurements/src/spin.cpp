#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <unistd.h>
#include <fcntl.h>
#include <time.h>
#include <sched.h>
#include <sys/resource.h>
#include <immintrin.h>
#include <vector>
#include <stdexcept>
using U = unsigned long;
static U now(clockid_t c = CLOCK_MONOTONIC) {
    timespec t{};
    clock_gettime(c, &t);
    return t.tv_sec * 1000000000UL + t.tv_nsec;
}
static void sleep_until(U n) {
    timespec t{static_cast<long>(n / 1000000000), static_cast<long>(n % 1000000000)};
    while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &t, nullptr) == EINTR) {
    }
}
struct Reading {
    U start, finish, cpu, wait, preempt, voluntary, faults;
};
struct Event {
    U a, b;
    Reading lo, hi;
};
int main(int argc, char **argv) {
    if (argc != 5)
        return 2;
    int cpu = atoi(argv[1]);
    U at = strtoul(argv[2], nullptr, 10), duration = strtoul(argv[3], nullptr, 10);
    if (cpu < 0 || cpu >= CPU_SETSIZE)
        return 2;
    cpu_set_t c;
    CPU_ZERO(&c);
    CPU_SET(cpu, &c);
    if (sched_setaffinity(0, sizeof(c), &c))
        return 3;
    FILE *out = fopen(argv[4], "wx");
    if (!out)
        return 4;
    int fd = open("/proc/thread-self/schedstat", O_RDONLY | O_CLOEXEC);
    if (fd < 0)
        return 5;
    auto readstats = [&]() {
        Reading s{};
        s.start = now();
        s.cpu = now(CLOCK_THREAD_CPUTIME_ID);
        rusage r{};
        getrusage(RUSAGE_THREAD, &r);
        s.preempt = r.ru_nivcsw;
        s.voluntary = r.ru_nvcsw;
        s.faults = r.ru_minflt;
        char b[200];
        auto n = pread(fd, b, sizeof(b) - 1, 0);
        if (n <= 0)
            throw std::runtime_error("schedstat");
        b[n] = 0;
        U run;
        if (sscanf(b, "%lu %lu", &run, &s.wait) != 2)
            throw std::runtime_error("format");
        s.finish = now();
        return s;
    };
    std::vector<Event> ev(60000);
    size_t n = 0;
    if (now() >= at)
        return 6;
    sleep_until(at);
    Reading last = readstats();
    U end = at + duration, prev = now();
    while (prev < end) {
        _mm_pause();
        U t = now();
        if (t - prev >= 30000 || t - last.start >= 100000) {
            auto r = readstats();
            if (t - prev >= 30000 || r.finish - r.start >= 30000 || last.preempt != r.preempt) {
                if (n == ev.size())
                    return 7;
                ev[n++] = {prev, t, last, r};
            }
            last = r;
        }
        prev = t;
    }
    fprintf(out, "cpu,begin_ns,end_ns,gap_us,counter_us,thread_cpu_us,wait_us,invol,vol,minor\n");
    for (size_t i = 0; i < n; ++i) {
        const auto &v = ev[i];
        auto lo = v.lo, hi = v.hi;
        fprintf(out, "%d,%lu,%lu,%.3f,%.3f,%.3f,%.3f,%lu,%lu,%lu\n", cpu, v.a, v.b,
                (v.b - v.a) / 1e3, (hi.start - lo.start) / 1e3, (hi.cpu - lo.cpu) / 1e3,
                (hi.wait - lo.wait) / 1e3, hi.preempt - lo.preempt, hi.voluntary - lo.voluntary,
                hi.faults - lo.faults);
    }
    fclose(out);
    return 0;
}

// Read-only host monitor on the shared persistent probe.
#define probe_init base_probe_init
#define probe_close base_probe_close
#include "../../src/fast.cu"
#undef probe_init
#undef probe_close
#include <thread>
#include <string>
#include <vector>
#include <atomic>
#include <sched.h>
#include <time.h>

namespace {
struct Seen {
    U before_request, after_request, last_incomplete, all_words_visible;
};
std::vector<Seen> records;
std::thread watcher;
std::atomic<bool> done{false}, armed{false};
U host_time() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return 1000000000ULL * ts.tv_sec + ts.tv_nsec;
}
void observe() {
    cpu_set_t set;
    int cpu = std::stoi(getenv("POE_TAP_CPU"));
    if (cpu < 0 || cpu >= CPU_SETSIZE)
        std::abort();
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    if (sched_setaffinity(0, sizeof(set), &set))
        std::abort();
    U next_rest = host_time() + 1000000ULL;
    U previous = 0;
    armed.store(true);
    while (!done.load(std::memory_order_relaxed)) {
        const U before = host_time();
        if (before >= next_rest) {
            // Periodic rests keep this extra reader below a full CPU. A missed
            // generation or a late observation cannot imply a late GPU answer.
            const timespec delay{0, 100000};
            nanosleep(&delay, nullptr);
            next_rest = host_time() + 1000000ULL;
            continue;
        }
        const U id = __atomic_load_n(&s.cpu->request, __ATOMIC_ACQUIRE) >> 32;
        if (!id || id <= previous) {
            _mm_pause();
            continue;
        }
        if (id >= records.size())
            std::abort();
        previous = id;
        auto &row = records[id];
        row.before_request = before;
        row.after_request = host_time();
        for (;;) {
            const U t = host_time();
            int i = 0;
            for (; i < 8; i++) {
                const U generation = __atomic_load_n(s.cpu->tagged + i, __ATOMIC_ACQUIRE) >> 32;
                if (generation != id)
                    break;
            }
            if (i == 8) {
                row.all_words_visible = host_time();
                break;
            }
            if ((__atomic_load_n(&s.cpu->request, __ATOMIC_ACQUIRE) >> 32) != id || done.load())
                break;
            row.last_incomplete = t;
            _mm_pause();
        }
    }
}
} // namespace
extern "C" int probe_init(const char *mode, uint64_t bytes, uint64_t seed) {
    records.resize(1 + std::stoul(getenv("TAP_COUNT")));
    if (base_probe_init(mode, bytes, seed))
        return -1;
    watcher = std::thread(observe);
    while (!armed.load())
        _mm_pause();
    return 0;
}
extern "C" int probe_close() {
    done.store(true);
    watcher.join();
    const auto count = s.seq;
    if (base_probe_close())
        return -1;
    if (count + 1 != records.size())
        return -1;
    FILE *f = fopen(getenv("TAP_OUT"), "wbx");
    if (!f)
        return -1;
    if (fwrite(records.data() + 1, sizeof(Seen), count, f) != count)
        return -1;
    return fclose(f);
}

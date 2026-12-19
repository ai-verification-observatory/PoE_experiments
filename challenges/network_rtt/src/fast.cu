#include "dispatch.h"
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <cstddef>
#include <algorithm>
#include <immintrin.h>

namespace {
using U = unsigned long long;
struct alignas(32) Block { U w[4]; };
struct alignas(128) Mailbox {
    alignas(128) U request;
    alignas(128) unsigned char padding[128]; // Keep the measured mailbox layout.
    alignas(128) U tagged[8];
};
static_assert(sizeof(Block) == 32);
static_assert(offsetof(Mailbox, tagged) == 256);
struct State {
    cudaStream_t stream{};
    Block *data{};
    Mailbox *cpu{}, *gpu{};
    U seed{}, count{}, seq{};
    bool polling{};
} s;

// Counter-form SplitMix64 for repeatable (non-secret) synthetic bytes.
// This generator only runs on CPU. The GPU code has no access to the seed.
U word(U seed, U i) {
    U n = seed + (i+1) * 0x9e3779b97f4a7c15ULL;
    n = (n ^ (n >> 30)) * 0xbf58476d1ce4e5b9ULL;
    n = (n ^ (n >> 27)) * 0x94d049bb133111ebULL;
    return n ^ (n >> 31);
}

// Each side writes its own naturally aligned 64-bit flag. Single-producer,
// single-consumer. System-scope acquire/release pairs with CPU atomic
// stores/loads, with no cross-device read-modify-write.
__device__ __forceinline__ U acquire(const U *p) {
    U v;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ U ticks() {
    U t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
// Each lane publishes one 32-bit part plus a 32-bit generation, atomically.
// The CPU consumes each word with an atomic load. No order across words is
// assumed, and no data word sits outside the tag-bearing transactions.
__global__ void poll(const Block *src, Mailbox *box) {
    U last=0;
    U start=ticks();
    for (;;) {
        U req = 0;
        int stop=0;
        if (threadIdx.x==0) {
            req=acquire(&box->request);
            stop=(req==~0ULL) || ((req==last) && ticks()-start > 120000000000ULL);
        }
        stop=__shfl_sync(255,stop,0);
        if(stop) return;
        req=__shfl_sync(255,req,0);
        if (req != last) {
            const unsigned *in = reinterpret_cast<const unsigned *>(src + static_cast<unsigned>(req));
            unsigned data;
            asm volatile("ld.global.cg.u32 %0,[%1];" : "=r"(data) : "l"(in+threadIdx.x));
            const U word=(req & 0xffffffff00000000ULL) | data;
            // Unique generation per transfer. Aligned system-scope atomics.
            asm volatile("st.relaxed.sys.global.u64 [%0], %1;" :: "l"(box->tagged+threadIdx.x), "l"(word) : "memory");
            last=req;
            start=ticks();
        }
    }
}

int fail(cudaError_t status, const char* expr) {
    std::fprintf(stderr, "dispatch %s: %s\n",expr, cudaGetErrorString(status));
    return -1;
}
#define CHECK(expr) do { cudaError_t e_=(expr); if (e_ != cudaSuccess) return fail(e_, #expr); } while (0)

int setup() {
    int least, most;
    CHECK(cudaSetDevice(0));
    CHECK(cudaDeviceGetStreamPriorityRange(&least, &most));
    CHECK(cudaStreamCreateWithPriority(&s.stream, cudaStreamNonBlocking, most));
    CHECK(cudaMallocAsync(&s.data, s.count*sizeof(Block), s.stream));
    CHECK(cudaHostAlloc(&s.cpu, sizeof(Mailbox), cudaHostAllocMapped));
    CHECK(cudaHostGetDevicePointer(&s.gpu, s.cpu, 0));
    std::memset(s.cpu, 0, sizeof(Mailbox));

    // Stream from a bounded CPU staging area independently of the probe code.
    const U chunk=std::min(s.count, U(1)<<19);
    Block *stage=nullptr;
    CHECK(cudaMallocHost(&stage, chunk*sizeof(Block)));
    for (U offset=0; offset<s.count; offset+=chunk) {
        const U n=std::min(chunk, s.count-offset);
        for(U i=0; i<n; ++i) {
            for(unsigned k=0; k<4; ++k)
                stage[i].w[k]=word(s.seed,4*(i+offset)+k);
        }
        cudaError_t err=cudaMemcpyAsync(s.data+offset,stage,n*sizeof(Block),cudaMemcpyHostToDevice,s.stream);
        if(err==cudaSuccess) err=cudaStreamSynchronize(s.stream);
        if(err!=cudaSuccess) {
            cudaFreeHost(stage);
            return fail(err, "initialize HBM");
        }
    }
    CHECK(cudaFreeHost(stage));
    poll<<<1,8,0,s.stream>>>(s.data,s.gpu);
    CHECK(cudaGetLastError());
    s.polling=true;
    return 0;
}
} // namespace

int probe_init(const char *mode, uint64_t bytes, uint64_t seed) {
    if (!mode || s.stream || bytes < 32 || (bytes%32) || (bytes>>5) > (1ULL<<32)) return -1;
    if (std::strcmp(mode, "persist")) return -1;
    s.seed=seed;
    s.count=bytes/32;
    if (setup()) { probe_close(); return -1; }
    return 0;
}

int probe_run(uint64_t index, uint8_t *out) {
    if (!out || !s.cpu || index>=s.count) return -1;
    if(++s.seq >= 0xffffffffULL) return -1;
    const U req=(s.seq<<32)|index;
    __atomic_store_n(&s.cpu->request, req, __ATOMIC_RELEASE);
    using Clock=std::chrono::steady_clock;
    const auto limit=Clock::now()+std::chrono::seconds(5);

    unsigned n=0;
    for(unsigned i=0;i<8;i++) {
        U word;
        do {
            word=__atomic_load_n(&s.cpu->tagged[i],__ATOMIC_ACQUIRE);
            if ((word>>32)==s.seq) break;
            _mm_pause();
            if((++n & 65535)==0 && Clock::now()>limit) {
                std::fprintf(stderr,"dispatch: tagged reply timed out\n");
                return -1;
            }
        } while (true);
        const unsigned data=static_cast<unsigned>(word);
        std::memcpy(out+4*i,&data,4);
    }
    return 0;
}

int probe_close(void) {
    if (s.polling) __atomic_store_n(&s.cpu->request, ~0ULL, __ATOMIC_RELEASE);
    if (s.stream) CHECK(cudaStreamSynchronize(s.stream));
    if (s.data) CHECK(cudaFreeAsync(s.data,s.stream));
    if (s.stream) CHECK(cudaStreamSynchronize(s.stream));
    if (s.cpu) CHECK(cudaFreeHost(s.cpu));
    if (s.stream) CHECK(cudaStreamDestroy(s.stream));
    s=State{};
    return 0;
}

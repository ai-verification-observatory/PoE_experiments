// serve_challenge glue (cr_serve_glue in the private tree): wrapper kernels around the frozen mode-15 challenge
// (serve_challenge_kernels.cuh =
// lane_chain_kernels.cuh with three qualifier lines changed), a deterministic finite-E4M3 filler, %globaltimer stamps, a
// CUDA graph per B on a highest-priority stream, and a native UDP responder thread (no Python, no GIL on its path).
// Host-side rules: every size and pointer is checked before launch; no traps, no device asserts; a timeout sets an
// error code and returns.
#pragma once
#include "serve_challenge_kernels.cuh"
#include <cuda_runtime.h>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <time.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <immintrin.h>

#define CRS_C_FILL 0xA24BAED4963EE407ULL
#define CRS_NTS 8

__device__ __forceinline__ u64 crs_gt() { u64 t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }

// device timestamps (u64, %globaltimer ns): 0 begin kernel, 1 first main CTA start, 2 last main CTA start, 3 and 4
// unused (0), 5 hash leaf start (= after the main kernel), 6 end kernel, 7 error flags of the challenge kernel
struct CrsIn { u64 nonce; u64 lid; };                       // pinned, mapped (host writes, begin kernel reads)
struct CrsOut { u32 resp[8]; u64 ts[CRS_NTS]; u64 lid; };   // pinned, mapped (end kernel writes, host spins on lid)
struct CrsCal { u64 g; u64 id; };

// filler: 16 B per thread step, bytes from mix64(seed ^ (2i+1..2) * C), each mapped to a finite E4M3 code (0x7F, 0xFF
// are NaN): r = byte % 254, r + (r >= 127). Deterministic on any GPU (no torch generator).
__global__ void __launch_bounds__(256) crs_fill(uint4* __restrict__ p, u64 nvec, u64 seed) {
  for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < nvec; i += (u64)gridDim.x * blockDim.x) {
    const u64 a = cc_mix64(seed ^ ((2ULL * i + 1ULL) * CRS_C_FILL)), b = cc_mix64(seed ^ ((2ULL * i + 2ULL) * CRS_C_FILL));
    u32 w[4] = {(u32)a, (u32)(a >> 32), (u32)b, (u32)(b >> 32)};
    #pragma unroll
    for (int k = 0; k < 4; k++) {
      u32 o = 0;
      #pragma unroll
      for (int j = 0; j < 4; j++) {
        u32 r = ((w[k] >> (8 * j)) & 0xFFu) % 254u;
        r += (r >= 127u) ? 1u : 0u;
        o |= r << (8 * j);
      }
      w[k] = o;
    }
    p[i] = make_uint4(w[0], w[1], w[2], w[3]);
  }
}
// wrap-around u64 sum of the region (identity check between GPUs) and a count of NaN codes (must be 0)
__global__ void __launch_bounds__(256) crs_checksum(const uint4* __restrict__ p, u64 nvec, u64* out) {
  u64 s = 0, nan = 0;
  for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < nvec; i += (u64)gridDim.x * blockDim.x) {
    const uint4 v = p[i];
    s += ((u64)v.y << 32 | v.x) + ((u64)v.w << 32 | v.z);
    const u32 w[4] = {v.x, v.y, v.z, v.w};
    #pragma unroll
    for (int k = 0; k < 4; k++)
      #pragma unroll
      for (int j = 0; j < 4; j++) { const u32 c = (w[k] >> (8 * j)) & 0x7Fu; nan += (c == 0x7Fu) ? 1ULL : 0ULL; }
  }
  atomicAdd((unsigned long long*)out, (unsigned long long)s);
  atomicAdd((unsigned long long*)(out + 1), (unsigned long long)nan);
}

// graph node 1: key from the nonce (as the lane chain's launch(): key = mix64(nonce + GOLD)), stamps reset
__global__ void __launch_bounds__(32) crs_begin(const CrsIn* in, u64* dkey, u64* ts, u64* dlid, u32* err) {
  if (threadIdx.x == 0) {
    const u64 g = crs_gt();
    const u64 nonce = *((volatile const u64*)&in->nonce), lid = *((volatile const u64*)&in->lid);
    dkey[0] = cc_mix64(nonce + CC_GOLD); dlid[0] = lid;
    ts[0] = g; ts[1] = ~0ULL; ts[2] = 0ULL; ts[3] = 0ULL; ts[4] = 0ULL; ts[5] = 0ULL; ts[6] = 0ULL; ts[7] = 0ULL;
    err[0] = 0u;
  }
}
// graph node 2 (and the direct path): the frozen mode-15 kernel body with the key from device memory; thread 0 of
// every CTA stamps its start (atomics on ts, and slot 2 * blockIdx of cta[2 * ncta]; the odd slots stay 0)
template <int B, bool TR>
__global__ void __launch_bounds__(256, 4) crs_main(ChainArgs a, const u64* __restrict__ dkey, u64* ts, u64* cta) {
  if (threadIdx.x == 0) {
    const u64 t0 = crs_gt();
    atomicMin((unsigned long long*)(ts + 1), (unsigned long long)t0);
    atomicMax((unsigned long long*)(ts + 2), (unsigned long long)t0);
    cta[2 * blockIdx.x] = t0;
  }
  a.key = dkey[0];
  cc_chain<B, 15, TR, 4, 8>(a);
  // no end stamp: a __syncthreads + stamp here made ptxas spill 16 B at B = 16 (frozen kernel: 64 regs, 0 spill);
  // the main kernel's end is bounded by the leaf kernel's start stamp (ts[5]), which runs after it in stream order
}
// graph nodes 3-4: the frozen response-hash bodies (keyed BLAKE3 of the lane records), key from device memory
__global__ void __launch_bounds__(32) crs_leaf(const uint4* __restrict__ msg, u64 L, const u64* __restrict__ dkey, u32 nchunks,
                                               u32* cvs, u32* resp, u64* ts) {
  if (ts != nullptr && blockIdx.x == 0 && threadIdx.x == 0) ts[5] = crs_gt();
  cc_b3_leaf(msg, L, dkey[0], nchunks, cvs, resp);
}
__global__ void __launch_bounds__(512) crs_tree(const u32* __restrict__ in, u32 n, const u64* __restrict__ dkey, int top, u32* out) {
  cc_b3_tree(in, n, dkey[0], top, out);
}
// graph node 5: response, stamps and the challenge kernel's error flags to mapped host memory, lid last
__global__ void __launch_bounds__(32) crs_end(const u32* resp, u64* ts, const u64* dlid, const u32* err, CrsOut* out) {
  if (threadIdx.x == 0) {
    ts[6] = crs_gt(); ts[7] = (u64)err[0];
    volatile CrsOut* o = out;
    for (int i = 0; i < 8; i++) o->resp[i] = resp[i];
    for (int i = 0; i < CRS_NTS; i++) o->ts[i] = ts[i];
    __threadfence_system();
    o->lid = dlid[0];
    __threadfence_system();
  }
}
// clock calibration: one stamp to mapped host memory
__global__ void __launch_bounds__(32) crs_stamp(CrsCal* cal, u64 id) {
  if (threadIdx.x == 0) {
    volatile CrsCal* c = cal;
    c->g = crs_gt();
    __threadfence_system();
    c->id = id;
    __threadfence_system();
  }
}

// vLLM step timeline: one %globaltimer stamp into a slot of a mapped pinned ring, launched on vLLM's own stream at
// step start / end (the host checks the slot index against the ring size before launch)
__global__ void __launch_bounds__(32) crs_tstamp(u64* slot) {
  if (threadIdx.x == 0) {
    *(volatile u64*)slot = crs_gt();
    __threadfence_system();
  }
}

// ------------------------------------------------------------------------------------------------- host side
static u64 crs_timeout_ns = 2000000000ULL;                   // CRS_TIMEOUT_S (longer under the sanitizer)
static const u64 crs_setup_timeout_ns = 600000000000ULL;     // bound for set-up waits (fill, checksum, graph upload)
static inline u64 crs_now() { timespec t; clock_gettime(CLOCK_REALTIME, &t); return (u64)t.tv_sec * 1000000000ULL + (u64)t.tv_nsec; }
static void crs_read_timeout() {
  if (const char* e = getenv("CRS_TIMEOUT_S")) { const double v = atof(e); if (v > 0.0 && v < 1e5) crs_timeout_ns = (u64)(v * 1e9); }
}
// Bounded wait for everything queued on stream st so far: an event, polled with cudaEventQuery under a deadline. No
// host wait in serve_challenge blocks without a deadline (no cudaStreamSynchronize / cudaDeviceSynchronize / sync
// cudaMemcpy). On a timeout or error it returns false and fills *err; the caller reports and goes on.
static bool crs_wait_stream(cudaStream_t st, u64 timeout_ns, const char* what, std::string* err) {
  cudaEvent_t ev = nullptr;
  cudaError_t e = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
  if (e == cudaSuccess) e = cudaEventRecord(ev, st);
  if (e != cudaSuccess) { if (err) *err = std::string(what) + ": " + cudaGetErrorString(e); if (ev) cudaEventDestroy(ev); return false; }
  const u64 t0 = crs_now(); bool ok = false;
  for (;;) {
    e = cudaEventQuery(ev);
    if (e == cudaSuccess) { ok = true; break; }
    if (e != cudaErrorNotReady) { if (err) *err = std::string(what) + ": " + cudaGetErrorString(e); break; }
    if (crs_now() - t0 > timeout_ns) { if (err) *err = std::string(what) + ": timeout"; break; }
    _mm_pause();
  }
  cudaEventDestroy(ev);
  return ok;
}

struct CrsGraph {                                           // one challenge configuration (B) with its own buffers
  int B = 0; u32 lanes = 0, S = 0, nchunks = 0, groups = 0, grid = 0; u64 L = 0;
  u64 *dig = nullptr, *dkey = nullptr, *ts = nullptr, *dlid = nullptr, *cta = nullptr;
  u32 *cvs = nullptr, *cvs2 = nullptr, *resp = nullptr, *err = nullptr, *tr = nullptr;
  u64* cta_h = nullptr; unsigned char* rec_h = nullptr;     // pinned staging for the copies after the reply
  ChainArgs a;
  cudaGraph_t graph = nullptr; cudaGraphExec_t exec = nullptr;
};

// one row of the responder log (all u64; host times CLOCK_REALTIME ns, GPU times %globaltimer ns)
enum { LG_LID, LG_PHASE, LG_SEQ, LG_TYPE, LG_B, LG_NONCE, LG_RX_KERNEL, LG_RX_USER, LG_LAUNCH0, LG_LAUNCH1, LG_SEEN,
       LG_TX0, LG_TX1, LG_STATUS, LG_R0, LG_R1, LG_R2, LG_R3, LG_G0, LG_COLS_BEFORE_TS };
static const int CRS_LOGW = LG_G0 + CRS_NTS;               // + the 8 device stamps

struct CrsReq { u32 magic, type; u64 seq, nonce; u32 B, phase; u64 t_send; };
struct CrsRep { u32 magic, type; u64 seq, nonce; u32 B, status; u64 t_rx_kernel, t_rx_user, t_launch0, t_launch1, t_seen, t_tx;
                u32 resp[8]; u64 ts[CRS_NTS]; u64 lid; };
#define CRS_MAGIC 0x43525356u                               // "CRSV"

struct CrsState {
  int carveout = -1;                                            // shared-memory carveout preference set in crs_setup
  int dev = 0; cudaStream_t st = nullptr; int prio_lo = 0, prio_hi = 0;
  const unsigned char* region = nullptr; u64 region_bytes = 0, nblk = 0;
  CrsIn* in = nullptr; CrsOut* out = nullptr; CrsCal* cal = nullptr;   // pinned mapped
  std::vector<CrsGraph> g;
  u64 lid = 0, cal_id = 0;
  std::thread th; std::atomic<bool> stop{false}, running{false};
  int sock = -1, port = 0; std::string dump_prefix;
  u32 save_every = 0;
  bool nocal = false;                                       // CRS_NOCAL=1: no idle calibration launches (sanitizer pass)
  std::mutex mu;
  std::vector<u64> log;                                     // CRS_LOGW per row
  std::vector<u64> cal_log;                                 // (A, G, C) per sample
  std::vector<u64> cta_log;                                 // (lid, 2 * grid values) per challenge, variable length
  std::vector<unsigned char> rec_log;                       // (lid u64, B u64, L u64, L bytes) per saved challenge
  std::string last_error;
};
static CrsState* crs_s = nullptr;

static bool crs_ok(cudaError_t e, const char* what) {
  if (e == cudaSuccess) return true;
  if (crs_s) crs_s->last_error = std::string(what) + ": " + cudaGetErrorString(e);
  fprintf(stderr, "serve_challenge: CUDA error in %s: %s\n", what, cudaGetErrorString(e));
  return false;
}

// launch the five nodes of one challenge on stream st (used for capture and for the direct check path)
static bool crs_enqueue(CrsState& s, CrsGraph& c, cudaStream_t st) {
  crs_begin<<<1, 32, 0, st>>>(s.in, c.dkey, c.ts, c.dlid, c.err);
  if (c.B == 8) crs_main<8, false><<<c.grid, 256, 0, st>>>(c.a, c.dkey, c.ts, c.cta);
  else crs_main<16, false><<<c.grid, 256, 0, st>>>(c.a, c.dkey, c.ts, c.cta);
  crs_leaf<<<(c.nchunks + 31) / 32, 32, 0, st>>>((const uint4*)c.dig, c.L, c.dkey, c.nchunks, c.cvs, c.resp, c.ts);
  if (c.nchunks > 1) {
    if (c.nchunks <= 1024) crs_tree<<<1, 512, 0, st>>>(c.cvs, c.nchunks, c.dkey, 1, c.resp);
    else { crs_tree<<<c.groups, 512, 0, st>>>(c.cvs, c.nchunks, c.dkey, 0, c.cvs2); crs_tree<<<1, 512, 0, st>>>(c.cvs2, c.groups, c.dkey, 1, c.resp); }
  }
  crs_end<<<1, 32, 0, st>>>(c.resp, c.ts, c.dlid, c.err, s.out);
  return crs_ok(cudaGetLastError(), "enqueue");
}

// wait until the end kernel published lid (spin on mapped memory); false on timeout
static bool crs_wait(CrsState& s, u64 lid, u64 timeout_ns) {
  const u64 t0 = crs_now();
  while (*((volatile u64*)&s.out->lid) != lid) {
    _mm_pause();
    if (crs_now() - t0 > timeout_ns) return false;
  }
  std::atomic_thread_fence(std::memory_order_acquire);
  return true;
}

// one challenge through the graph: returns false on a CUDA error or timeout (last_error says which)
static bool crs_challenge(CrsState& s, CrsGraph& c, u64 nonce, u64* t_launch0, u64* t_launch1, u64* t_seen) {
  const u64 lid = ++s.lid;
  volatile CrsIn* in = s.in;
  in->nonce = nonce; in->lid = lid;
  std::atomic_thread_fence(std::memory_order_seq_cst);
  *t_launch0 = crs_now();
  const cudaError_t e = cudaGraphLaunch(c.exec, s.st);
  *t_launch1 = crs_now();
  if (!crs_ok(e, "cudaGraphLaunch")) return false;
  if (!crs_wait(s, lid, crs_timeout_ns)) { s.last_error = "timeout waiting for the challenge (CRS_TIMEOUT_S)"; return false; }
  *t_seen = crs_now();
  return true;
}

static void crs_calibrate(CrsState& s, int n) {             // (A = before launch, G = GPU stamp, C = host saw it)
  for (int i = 0; i < n; i++) {
    const u64 id = ++s.cal_id;
    const u64 A = crs_now();
    crs_stamp<<<1, 32, 0, s.st>>>(s.cal, id);
    if (!crs_ok(cudaGetLastError(), "stamp")) return;
    const u64 t0 = crs_now();
    while (*((volatile u64*)&s.cal->id) != id) { _mm_pause(); if (crs_now() - t0 > crs_timeout_ns) return; }
    const u64 C = crs_now();
    const u64 G = *((volatile u64*)&s.cal->g);
    std::lock_guard<std::mutex> lk(s.mu);
    s.cal_log.push_back(A); s.cal_log.push_back(G); s.cal_log.push_back(C);
  }
}

// ------------------------------------------------------------------------------------------------- setup
// region: an existing device allocation (cudaMalloc'd by crs_alloc); every challenge geometry is checked here
static bool crs_setup(CrsState& s, const unsigned char* region, u64 region_bytes, u32 lanes, u32 S, const std::vector<int>& Bs, int dev) {
  s.dev = dev; s.region = region; s.region_bytes = region_bytes; s.nblk = region_bytes / 128ULL;
  crs_read_timeout();
  if (!crs_ok(cudaSetDevice(dev), "cudaSetDevice")) return false;
  if (region == nullptr || ((uintptr_t)region % 256) != 0 || region_bytes % 128 != 0 || s.nblk < 1 || s.nblk >= (1ULL << 32)) {
    s.last_error = "region pointer, alignment or size"; return false; }
  if (lanes < 8 || lanes % 8 != 0 || lanes >= (1u << 26) || S < 1 || S >= (1u << 30) || (S * 8u) % 32u != 0) {
    s.last_error = "lanes or S"; return false; }
  if (!crs_ok(cudaDeviceGetStreamPriorityRange(&s.prio_lo, &s.prio_hi), "priority range")) return false;
  if (!crs_ok(cudaStreamCreateWithPriority(&s.st, cudaStreamNonBlocking, s.prio_hi), "stream")) return false;
  // shared-memory carveout preference on every challenge-graph kernel and the calibration stamp, set before capture
  // (pause study, job 9585: with the driver default the hash kernels waited for whole SMs to drain under vLLM's
  // kernels; 100 % cut that phase to ~60 us). CRS_CARVEOUT: 0..100, or -1 for the driver default; default 100.
  {
    const char* e = getenv("CRS_CARVEOUT"); s.carveout = e ? atoi(e) : 100;
    if (s.carveout < -1 || s.carveout > 100) { s.last_error = "CRS_CARVEOUT must be -1 or 0..100"; return false; }
    if (s.carveout >= 0) {
      const void* fs[] = {(const void*)crs_begin, (const void*)crs_main<8, false>, (const void*)crs_main<16, false>, (const void*)crs_leaf,
                          (const void*)crs_tree, (const void*)crs_end, (const void*)crs_stamp};
      for (const void* f : fs)
        if (!crs_ok(cudaFuncSetAttribute(f, cudaFuncAttributePreferredSharedMemoryCarveout, s.carveout), "carveout attribute")) return false;
    }
  }
  void* p = nullptr;
  if (!crs_ok(cudaHostAlloc(&p, 4096, cudaHostAllocMapped | cudaHostAllocPortable), "cudaHostAlloc")) return false;
  memset(p, 0, 4096);
  s.in = (CrsIn*)p; s.out = (CrsOut*)((char*)p + 256); s.cal = (CrsCal*)((char*)p + 1024);
  for (int B : Bs) {
    if (B != 8 && B != 16) { s.last_error = "B must be 8 or 16"; return false; }
    CrsGraph c; c.B = B; c.lanes = lanes; c.S = S; c.grid = lanes / 8; c.L = (u64)lanes * 16ULL;
    c.nchunks = (u32)((c.L + 1023ULL) / 1024ULL); c.groups = (c.nchunks + 1023u) / 1024u;
    if (c.nchunks > (1u << 20)) { s.last_error = "too many chunks"; return false; }
    bool ok = crs_ok(cudaMalloc(&c.dig, c.L), "dig") && crs_ok(cudaMalloc(&c.dkey, 64), "dkey") && crs_ok(cudaMalloc(&c.ts, 64 * 8), "ts")
           && crs_ok(cudaMalloc(&c.dlid, 64), "dlid") && crs_ok(cudaMalloc(&c.cta, (size_t)c.grid * 16), "cta")
           && crs_ok(cudaMalloc(&c.cvs, (size_t)(c.nchunks < 1 ? 1 : c.nchunks) * 32), "cvs") && crs_ok(cudaMalloc(&c.cvs2, (size_t)(c.groups < 1 ? 1 : c.groups) * 32), "cvs2")
           && crs_ok(cudaMalloc(&c.resp, 64), "resp") && crs_ok(cudaMalloc(&c.err, 64), "err") && crs_ok(cudaMalloc(&c.tr, 64), "tr");
    if (!ok) return false;
    cudaMemset(c.dig, 0, c.L); cudaMemset(c.err, 0, 64); cudaMemset(c.ts, 0, 64 * 8);
    // ChainArgs exactly as the lane chain's make_cfg for mode 15 (no trace, no fused tail); key comes from dkey
    c.a = ChainArgs{region, s.nblk, 0ULL, S, lanes, (u64*)c.dig /*out: unused slot below*/, c.dig, (u32*)c.dig, c.tr, c.err, 0u};
    c.a.out = nullptr;
    s.g.push_back(c);
  }
  // lane outputs: one buffer per graph (the lane chain writes a.out[lane]); allocated after the push to keep the code short
  for (auto& c : s.g) { u64* o = nullptr; if (!crs_ok(cudaMalloc(&o, (size_t)c.lanes * 8), "out")) return false; c.a.out = o; }
  for (auto& c : s.g) {
    void* h1 = nullptr; void* h2 = nullptr;
    if (!crs_ok(cudaHostAlloc(&h1, (size_t)c.grid * 16, cudaHostAllocPortable), "cta_h")) return false;
    c.cta_h = (u64*)h1;
    if (!crs_ok(cudaHostAlloc(&h2, c.L, cudaHostAllocPortable), "rec_h")) return false;
    c.rec_h = (unsigned char*)h2;
  }
  for (auto& c : s.g) {
    c.a.fcnt = nullptr; c.a.fcv = nullptr; c.a.fresp = nullptr; c.a.fdb = 0;
    for (int i = 0; i < 6; i++) { c.a.fn[i] = 0; c.a.fcvoff[i] = 0; c.a.fcntoff[i] = 0; }
    c.a.optrace = nullptr; c.a.smap = nullptr;
    if (!crs_ok(cudaStreamBeginCapture(s.st, cudaStreamCaptureModeThreadLocal), "begin capture")) return false;
    crs_enqueue(s, c, s.st);
    if (!crs_ok(cudaStreamEndCapture(s.st, &c.graph), "end capture")) return false;
    if (!crs_ok(cudaGraphInstantiate(&c.exec, c.graph, 0), "instantiate")) return false;
    if (!crs_ok(cudaGraphUpload(c.exec, s.st), "upload")) return false;
  }
  return crs_wait_stream(s.st, crs_setup_timeout_ns, "setup sync", &s.last_error);
}

// ------------------------------------------------------------------------------------------------- responder
static void crs_push_log(CrsState& s, const u64* row) {
  std::lock_guard<std::mutex> lk(s.mu);
  s.log.insert(s.log.end(), row, row + CRS_LOGW);
}
static bool crs_write(const std::string& path, const void* p, size_t n) {
  FILE* f = fopen(path.c_str(), "wb"); if (!f) return false;
  const size_t w = n ? fwrite(p, 1, n, f) : 0; fclose(f); return w == n;
}
static bool crs_dump(CrsState& s, const std::string& prefix) {
  std::lock_guard<std::mutex> lk(s.mu);
  bool ok = crs_write(prefix + "_log.u64", s.log.data(), s.log.size() * 8);
  ok = crs_write(prefix + "_cal.u64", s.cal_log.data(), s.cal_log.size() * 8) && ok;
  ok = crs_write(prefix + "_cta.u64", s.cta_log.data(), s.cta_log.size() * 8) && ok;
  ok = crs_write(prefix + "_rec.bin", s.rec_log.data(), s.rec_log.size()) && ok;
  return ok;
}

// the responder loop: busy-polls a UDP socket (MSG_DONTWAIT), kernel receive timestamps (SO_TIMESTAMPNS, CLOCK_REALTIME);
// 'P' ping: echo at once; 'C' challenge: graph launch on the priority stream, spin on mapped memory, reply; afterwards
// (off the reply path) the per-CTA stamps and, every save_every-th challenge, the lane records are copied back;
// 'D' dump the logs to files; 'Q' stop. A clock-calibration burst (4 stamps) runs every second without traffic.
static void crs_loop(CrsState* sp) {
  CrsState& s = *sp;
  cudaSetDevice(s.dev);
  std::vector<u64> cta_tmp; std::vector<unsigned char> rec_tmp;
  u64 last_cal = 0, nchal = 0;
  char buf[512], cbuf[512];
  while (!s.stop.load(std::memory_order_relaxed)) {
    sockaddr_in src; iovec iov{buf, sizeof(buf)}; msghdr m{};
    m.msg_name = &src; m.msg_namelen = sizeof(src); m.msg_iov = &iov; m.msg_iovlen = 1; m.msg_control = cbuf; m.msg_controllen = sizeof(cbuf);
    const ssize_t n = recvmsg(s.sock, &m, MSG_DONTWAIT);
    if (n < 0) {
      if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) { s.last_error = std::string("recvmsg: ") + strerror(errno); break; }
      const u64 now = crs_now();
      if (!s.nocal && now - last_cal > 1000000000ULL) { crs_calibrate(s, 4); last_cal = crs_now(); }
      _mm_pause();
      continue;
    }
    const u64 t_rx_user = crs_now();
    u64 t_rx_kernel = 0;
    for (cmsghdr* c = CMSG_FIRSTHDR(&m); c; c = CMSG_NXTHDR(&m, c))
      if (c->cmsg_level == SOL_SOCKET && c->cmsg_type == SO_TIMESTAMPNS) {
        timespec ts; memcpy(&ts, CMSG_DATA(c), sizeof(ts)); t_rx_kernel = (u64)ts.tv_sec * 1000000000ULL + (u64)ts.tv_nsec; }
    if (n < (ssize_t)sizeof(CrsReq)) continue;
    CrsReq q; memcpy(&q, buf, sizeof(q));
    if (q.magic != CRS_MAGIC) continue;
    CrsRep r; memset(&r, 0, sizeof(r));
    r.magic = CRS_MAGIC; r.type = q.type; r.seq = q.seq; r.nonce = q.nonce; r.B = q.B; r.t_rx_kernel = t_rx_kernel; r.t_rx_user = t_rx_user;
    u64 row[CRS_LOGW]; memset(row, 0, sizeof(row));
    CrsGraph* cg = nullptr;
    if (q.type == 'C') {
      for (auto& c : s.g) if (c.B == (int)q.B) cg = &c;
      if (!cg) r.status = 2;
      else if (!crs_challenge(s, *cg, q.nonce, &r.t_launch0, &r.t_launch1, &r.t_seen)) r.status = 3;
      else {
        volatile CrsOut* o = s.out;
        for (int i = 0; i < 8; i++) r.resp[i] = o->resp[i];
        for (int i = 0; i < CRS_NTS; i++) r.ts[i] = o->ts[i];
        r.lid = o->lid;
      }
    } else if (q.type == 'D') {
      r.status = crs_dump(s, s.dump_prefix) ? 0 : 4;
    } else if (q.type == 'Q') {
      s.stop.store(true);
    } else if (q.type != 'P') r.status = 5;
    r.t_tx = crs_now();
    sendto(s.sock, &r, sizeof(r), 0, (sockaddr*)&src, m.msg_namelen);
    const u64 t_tx1 = crs_now();
    row[LG_LID] = r.lid; row[LG_PHASE] = q.phase; row[LG_SEQ] = q.seq; row[LG_TYPE] = q.type; row[LG_B] = q.B; row[LG_NONCE] = q.nonce;
    row[LG_RX_KERNEL] = t_rx_kernel; row[LG_RX_USER] = t_rx_user; row[LG_LAUNCH0] = r.t_launch0; row[LG_LAUNCH1] = r.t_launch1;
    row[LG_SEEN] = r.t_seen; row[LG_TX0] = r.t_tx; row[LG_TX1] = t_tx1; row[LG_STATUS] = r.status;
    for (int i = 0; i < 4; i++) row[LG_R0 + i] = (u64)r.resp[2 * i] | ((u64)r.resp[2 * i + 1] << 32);
    for (int i = 0; i < CRS_NTS; i++) row[LG_G0 + i] = r.ts[i];
    crs_push_log(s, row);
    if (q.type == 'C' && cg && r.status == 0) {             // after the reply: per-CTA stamps, sampled lane records
      nchal++;
      cta_tmp.assign(2 + 2 * (size_t)cg->grid, 0ULL); cta_tmp[0] = r.lid; cta_tmp[1] = cg->grid;
      bool ok = crs_ok(cudaMemcpyAsync(cg->cta_h, cg->cta, (size_t)cg->grid * 16, cudaMemcpyDeviceToHost, s.st), "cta copy");
      const bool save = s.save_every > 0 && (nchal % s.save_every) == 1 % s.save_every;
      if (save) ok = ok && crs_ok(cudaMemcpyAsync(cg->rec_h, cg->dig, cg->L, cudaMemcpyDeviceToHost, s.st), "rec copy");
      ok = ok && crs_wait_stream(s.st, crs_timeout_ns, "post copy", &s.last_error);
      if (ok) {
        memcpy(cta_tmp.data() + 2, cg->cta_h, (size_t)cg->grid * 16);
        if (save) { rec_tmp.assign(24 + cg->L, 0); memcpy(rec_tmp.data() + 24, cg->rec_h, cg->L); }
        std::lock_guard<std::mutex> lk(s.mu);
        s.cta_log.insert(s.cta_log.end(), cta_tmp.begin(), cta_tmp.end());
        if (save) { u64 h[3] = {r.lid, (u64)cg->B, cg->L}; memcpy(rec_tmp.data(), h, 24); s.rec_log.insert(s.rec_log.end(), rec_tmp.begin(), rec_tmp.end()); }
      }
    }
  }
  s.running.store(false);
}

static bool crs_start(CrsState& s, int port, const std::string& bind_addr, const std::string& dump_prefix, u32 save_every) {
  if (s.running.load()) { s.last_error = "already running"; return false; }
  s.sock = socket(AF_INET, SOCK_DGRAM, 0);
  if (s.sock < 0) { s.last_error = "socket"; return false; }
  int one = 1;
  setsockopt(s.sock, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  setsockopt(s.sock, SOL_SOCKET, SO_TIMESTAMPNS, &one, sizeof(one));
  sockaddr_in a{}; a.sin_family = AF_INET; a.sin_port = htons((uint16_t)port);
  if (inet_pton(AF_INET, bind_addr.c_str(), &a.sin_addr) != 1) { s.last_error = "bind address"; close(s.sock); s.sock = -1; return false; }
  if (bind(s.sock, (sockaddr*)&a, sizeof(a)) != 0) { s.last_error = std::string("bind: ") + strerror(errno); close(s.sock); s.sock = -1; return false; }
  socklen_t al = sizeof(a); getsockname(s.sock, (sockaddr*)&a, &al); s.port = ntohs(a.sin_port);
  s.dump_prefix = dump_prefix; s.save_every = save_every;
  { const char* e = getenv("CRS_NOCAL"); s.nocal = e && atoi(e) == 1; }
  s.stop.store(false); s.running.store(true);
  s.th = std::thread(crs_loop, &s);
  return true;
}
static void crs_stop_join(CrsState& s) {
  s.stop.store(true);
  if (s.th.joinable()) s.th.join();
  if (s.sock >= 0) { close(s.sock); s.sock = -1; }
}

static void crs_destroy_state() {
  if (!crs_s) return;
  CrsState& s = *crs_s;
  crs_stop_join(s);
  // cudaFree synchronizes the device: only free once this state's stream is idle (bounded); otherwise leak and say so
  if (s.st && !crs_wait_stream(s.st, crs_timeout_ns, "destroy", &s.last_error)) {
    fprintf(stderr, "serve_challenge: destroy skipped (stream not idle: %s); buffers leaked\n", s.last_error.c_str());
    crs_s = nullptr; return;
  }
  for (auto& c : s.g) {
    if (c.exec) cudaGraphExecDestroy(c.exec);
    if (c.graph) cudaGraphDestroy(c.graph);
    void* ps[] = {c.dig, c.dkey, c.ts, c.dlid, c.cta, c.cvs, c.cvs2, c.resp, c.err, c.tr, c.a.out};
    for (void* p : ps) if (p) cudaFree(p);
    if (c.cta_h) cudaFreeHost(c.cta_h);
    if (c.rec_h) cudaFreeHost(c.rec_h);
  }
  if (s.in) cudaFreeHost(s.in);
  if (s.st) cudaStreamDestroy(s.st);
  delete crs_s; crs_s = nullptr;
}

// serve_challenge bindings (cr_serve_bind in the private tree): the functions serve_challenge.py calls through torch's
// load_inline. Sizes, pointer
// alignment and geometry are checked here (TORCH_CHECK raises in Python) before anything is launched.
#pragma once
#include "serve_challenge_glue.cuh"
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

static void crs_chk_ptr(int64_t p, int64_t align, const char* what) {
  TORCH_CHECK(p != 0 && (p % align) == 0, "serve_challenge: pointer ", what, " null or not ", align, "-B aligned");
}
static void crs_bwait(cudaStream_t st, u64 timeout_ns, const char* what) {   // bounded wait or raise in Python
  std::string e; TORCH_CHECK(crs_wait_stream(st, timeout_ns, what, &e), "serve_challenge: ", e);
}
static cudaStream_t crs_aux_stream() {                         // set-up work (fill, checksum): own non-blocking stream
  static cudaStream_t st = nullptr;
  if (!st) TORCH_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess, "serve_challenge: aux stream");
  return st;
}
int64_t crs_alloc(int64_t nbytes) {
  TORCH_CHECK(nbytes > 0 && nbytes % 128 == 0, "serve_challenge: allocation size");
  size_t fr = 0, tot = 0; cudaMemGetInfo(&fr, &tot);
  TORCH_CHECK((size_t)nbytes + (256ull << 20) < fr, "serve_challenge: not enough free device memory (", fr, " free, ", nbytes, " asked + 256 MiB)");
  void* p = nullptr;
  TORCH_CHECK(cudaMalloc(&p, (size_t)nbytes) == cudaSuccess, "serve_challenge: cudaMalloc failed");
  return (int64_t)p;
}
void crs_free(int64_t p) { if (p) cudaFree((void*)p); }
std::vector<int64_t> crs_meminfo() { size_t fr = 0, tot = 0; cudaMemGetInfo(&fr, &tot); return {(int64_t)fr, (int64_t)tot}; }
void crs_fill_region(int64_t p, int64_t nbytes, int64_t seed) {
  crs_chk_ptr(p, 256, "region"); TORCH_CHECK(nbytes > 0 && nbytes % 128 == 0, "serve_challenge: region size");
  const u64 nvec = (u64)nbytes / 16ULL;
  cudaStream_t st = crs_aux_stream();
  crs_fill<<<132 * 8, 256, 0, st>>>((uint4*)p, nvec, (u64)seed);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "serve_challenge: fill launch failed");
  crs_bwait(st, crs_setup_timeout_ns, "fill");
}
std::vector<int64_t> crs_region_sum(int64_t p, int64_t nbytes) {
  crs_chk_ptr(p, 256, "region"); TORCH_CHECK(nbytes > 0 && nbytes % 128 == 0, "serve_challenge: region size");
  static u64* d = nullptr; static u64* h = nullptr;            // kept for the process (no cudaFree: it syncs the device)
  if (!d) TORCH_CHECK(cudaMalloc(&d, 16) == cudaSuccess, "serve_challenge: cudaMalloc");
  if (!h) TORCH_CHECK(cudaHostAlloc((void**)&h, 16, cudaHostAllocPortable) == cudaSuccess, "serve_challenge: cudaHostAlloc");
  cudaStream_t st = crs_aux_stream();
  TORCH_CHECK(cudaMemsetAsync(d, 0, 16, st) == cudaSuccess, "serve_challenge: memset");
  crs_checksum<<<132 * 8, 256, 0, st>>>((const uint4*)p, (u64)nbytes / 16ULL, d);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess && cudaMemcpyAsync(h, d, 16, cudaMemcpyDeviceToHost, st) == cudaSuccess, "serve_challenge: checksum failed");
  crs_bwait(st, crs_setup_timeout_ns, "checksum");
  return {(int64_t)h[0], (int64_t)h[1]};
}
torch::Tensor crs_region_view(int64_t p, int64_t nbytes) {      // non-owning int32 view [nblk, 32] (host replay gathers)
  crs_chk_ptr(p, 256, "region"); TORCH_CHECK(nbytes > 0 && nbytes % 128 == 0, "serve_challenge: region size");
  return torch::from_blob((void*)p, {nbytes / 128, 32}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
}
int64_t crs_init(int64_t region, int64_t nbytes, int64_t lanes, int64_t S, std::vector<int64_t> Bs, int64_t dev) {
  TORCH_CHECK(crs_s == nullptr, "serve_challenge: responder state exists (crs_destroy first)");
  crs_chk_ptr(region, 256, "region");
  crs_s = new CrsState();
  std::vector<int> b(Bs.begin(), Bs.end());
  if (!crs_setup(*crs_s, (const unsigned char*)region, (u64)nbytes, (u32)lanes, (u32)S, b, (int)dev)) {
    const std::string e = crs_s->last_error; crs_destroy_state(); TORCH_CHECK(false, "serve_challenge: setup failed: ", e);
  }
  return 0;
}
void crs_destroy() { crs_destroy_state(); }
std::vector<int64_t> crs_run(int64_t B, int64_t nonce) {        // one challenge through the graph (responder not running)
  TORCH_CHECK(crs_s && !crs_s->running.load(), "serve_challenge: no state, or the responder thread is running");
  CrsGraph* cg = nullptr; for (auto& c : crs_s->g) if (c.B == (int)B) cg = &c;
  TORCH_CHECK(cg, "serve_challenge: no graph for B");
  u64 l0 = 0, l1 = 0, seen = 0;
  const bool ok = crs_challenge(*crs_s, *cg, (u64)nonce, &l0, &l1, &seen);
  TORCH_CHECK(ok, "serve_challenge: challenge failed: ", crs_s->last_error);
  std::vector<int64_t> r;
  volatile CrsOut* o = crs_s->out;
  for (int i = 0; i < 8; i++) r.push_back((int64_t)o->resp[i]);
  for (int i = 0; i < CRS_NTS; i++) r.push_back((int64_t)o->ts[i]);
  r.push_back((int64_t)l0); r.push_back((int64_t)l1); r.push_back((int64_t)seen); r.push_back((int64_t)o->lid);
  return r;
}
torch::Tensor crs_records(int64_t B) {                          // lane records [D, x_S] of the last challenge with B
  TORCH_CHECK(crs_s && !crs_s->running.load(), "serve_challenge: no state, or running");
  CrsGraph* cg = nullptr; for (auto& c : crs_s->g) if (c.B == (int)B) cg = &c;
  TORCH_CHECK(cg, "serve_challenge: no graph for B");
  auto t = torch::empty({(int64_t)cg->lanes, 2}, torch::TensorOptions().dtype(torch::kInt64));
  TORCH_CHECK(cudaMemcpyAsync(cg->rec_h, cg->dig, cg->L, cudaMemcpyDeviceToHost, crs_s->st) == cudaSuccess, "serve_challenge: records copy");
  crs_bwait(crs_s->st, crs_timeout_ns, "records copy");
  memcpy(t.data_ptr(), cg->rec_h, cg->L);
  return t;
}
std::vector<int64_t> crs_cta(int64_t B) {
  TORCH_CHECK(crs_s && !crs_s->running.load(), "serve_challenge: no state, or running");
  CrsGraph* cg = nullptr; for (auto& c : crs_s->g) if (c.B == (int)B) cg = &c;
  TORCH_CHECK(cg, "serve_challenge: no graph for B");
  std::vector<u64> h(2 * (size_t)cg->grid);
  TORCH_CHECK(cudaMemcpyAsync(cg->cta_h, cg->cta, h.size() * 8, cudaMemcpyDeviceToHost, crs_s->st) == cudaSuccess, "serve_challenge: cta copy");
  crs_bwait(crs_s->st, crs_timeout_ns, "cta copy");
  memcpy(h.data(), cg->cta_h, h.size() * 8);
  return std::vector<int64_t>(h.begin(), h.end());
}
std::vector<int64_t> crs_calibrate_now(int64_t n) {
  TORCH_CHECK(crs_s && !crs_s->running.load() && n > 0 && n < 100000, "serve_challenge: calibrate");
  { std::lock_guard<std::mutex> lk(crs_s->mu); crs_s->cal_log.clear(); }
  crs_calibrate(*crs_s, (int)n);
  std::lock_guard<std::mutex> lk(crs_s->mu);
  return std::vector<int64_t>(crs_s->cal_log.begin(), crs_s->cal_log.end());
}
int64_t crs_start(int64_t port, std::string bind, std::string prefix, int64_t save_every) {
  TORCH_CHECK(crs_s, "serve_challenge: no state");
  TORCH_CHECK(port >= 0 && port < 65536 && save_every >= 0, "serve_challenge: port or save_every");
  TORCH_CHECK(crs_start(*crs_s, (int)port, bind, prefix, (u32)save_every), "serve_challenge: start failed: ", crs_s->last_error);
  return crs_s->port;
}
void crs_stop() { if (crs_s) crs_stop_join(*crs_s); }
int64_t crs_dump(std::string prefix) { TORCH_CHECK(crs_s, "serve_challenge: no state"); return crs_dump(*crs_s, prefix) ? 0 : 1; }
std::string crs_error() { return crs_s ? crs_s->last_error : std::string("no state"); }
std::vector<int64_t> crs_info() {                               // per graph: B, regs, local B, CTAs/SM, grid; then priorities
  TORCH_CHECK(crs_s, "serve_challenge: no state");
  std::vector<int64_t> r;
  for (auto& c : crs_s->g) {
    cudaFuncAttributes a; int nb = 0;
    const void* f = (c.B == 8) ? (const void*)crs_main<8, false> : (const void*)crs_main<16, false>;
    cudaFuncGetAttributes(&a, f); cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, f, 256, 0);
    r.insert(r.end(), {(int64_t)c.B, (int64_t)a.numRegs, (int64_t)a.localSizeBytes, (int64_t)nb, (int64_t)c.grid});
  }
  r.push_back(crs_s->prio_hi); r.push_back(crs_s->prio_lo);
  return r;
}
// direct (non-graph) launch of one challenge, as the lane chain's Chain.run(): for check and the verify job. scratch holds
// [dkey, pad x7, ts x8, cta x 2*grid] u64; buffers are torch tensors of the calling process.
void crs_direct(int64_t B, int64_t trace, int64_t base, int64_t nblk, int64_t S, int64_t lanes, int64_t out, int64_t dig,
                int64_t tr, int64_t err, int64_t optrace, int64_t smap, int64_t cvs, int64_t cvs2, int64_t resp,
                int64_t nchunks, int64_t L, int64_t nonce, int64_t scratch) {
  TORCH_CHECK(B == 8 || B == 16, "serve_challenge: B");
  TORCH_CHECK(nblk >= 1 && nblk < (1LL << 32) && S >= 1 && S < (1LL << 31) && (S * 8) % 32 == 0 && lanes >= 1 && lanes < (1LL << 26), "serve_challenge: sizes");
  TORCH_CHECK(L == lanes * 16 && nchunks == (L + 1023) / 1024 && nchunks <= (1LL << 20), "serve_challenge: hash size");
  crs_chk_ptr(base, 128, "base"); crs_chk_ptr(out, 16, "out"); crs_chk_ptr(dig, 16, "dig"); crs_chk_ptr(tr, 4, "tr");
  crs_chk_ptr(err, 4, "err"); crs_chk_ptr(cvs, 16, "cvs"); crs_chk_ptr(cvs2, 16, "cvs2"); crs_chk_ptr(resp, 16, "resp"); crs_chk_ptr(scratch, 16, "scratch");
  if (trace) { crs_chk_ptr(optrace, 16, "optrace"); crs_chk_ptr(smap, 4, "smap"); }
  auto st = at::cuda::getCurrentCUDAStream();
  const u64 key = cc_mix64((u64)nonce + CC_GOLD);
  u64 h[16] = {key, 0, 0, 0, 0, 0, 0, 0, 0, ~0ULL, 0, 0, ~0ULL, 0, 0, 0};
  TORCH_CHECK(cudaMemcpyAsync((void*)scratch, h, sizeof(h), cudaMemcpyHostToDevice, st) == cudaSuccess, "serve_challenge: scratch");
  ChainArgs a{(const unsigned char*)base, (u64)nblk, key, (u32)S, (u32)lanes, (u64*)out, (u64*)dig, (u32*)dig, (u32*)tr, (u32*)err, 0u};
  a.fcnt = nullptr; a.fcv = nullptr; a.fresp = nullptr; a.fdb = 0;
  for (int i = 0; i < 6; i++) { a.fn[i] = 0; a.fcvoff[i] = 0; a.fcntoff[i] = 0; }
  a.optrace = trace ? (u32*)optrace : nullptr; a.smap = trace ? (const int*)smap : nullptr;
  const int grid = (int)((lanes + 7) / 8);
  u64* sc = (u64*)scratch;
  if (B == 8) { if (trace) crs_main<8, true><<<grid, 256, 0, st>>>(a, sc, sc + 8, sc + 16); else crs_main<8, false><<<grid, 256, 0, st>>>(a, sc, sc + 8, sc + 16); }
  else { if (trace) crs_main<16, true><<<grid, 256, 0, st>>>(a, sc, sc + 8, sc + 16); else crs_main<16, false><<<grid, 256, 0, st>>>(a, sc, sc + 8, sc + 16); }
  const u32 nc = (u32)nchunks, groups = (nc + 1023u) / 1024u;
  crs_leaf<<<(nc + 31) / 32, 32, 0, st>>>((const uint4*)dig, (u64)L, sc, nc, (u32*)cvs, (u32*)resp, nullptr);
  if (nc > 1) {
    if (nc <= 1024) crs_tree<<<1, 512, 0, st>>>((u32*)cvs, nc, sc, 1, (u32*)resp);
    else { crs_tree<<<groups, 512, 0, st>>>((u32*)cvs, nc, sc, 0, (u32*)cvs2); crs_tree<<<1, 512, 0, st>>>((u32*)cvs2, groups, sc, 1, (u32*)resp); }
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "serve_challenge: direct launch failed");
  crs_bwait(st, crs_setup_timeout_ns, "direct");
}
// the response-hash wrappers alone on any 16-B aligned buffer (check against the numpy BLAKE3)
void crs_hash_buf(int64_t msg, int64_t L, int64_t nonce, int64_t cvs, int64_t cvs2, int64_t resp, int64_t scratch) {
  TORCH_CHECK(L >= 16 && L % 16 == 0 && L <= (1LL << 30), "serve_challenge: hash_buf length");
  crs_chk_ptr(msg, 16, "msg"); crs_chk_ptr(cvs, 16, "cvs"); crs_chk_ptr(cvs2, 16, "cvs2"); crs_chk_ptr(resp, 16, "resp"); crs_chk_ptr(scratch, 16, "scratch");
  auto st = at::cuda::getCurrentCUDAStream();
  u64 h[2] = {cc_mix64((u64)nonce + CC_GOLD), 0};
  TORCH_CHECK(cudaMemcpyAsync((void*)scratch, h, 16, cudaMemcpyHostToDevice, st) == cudaSuccess, "serve_challenge: scratch");
  const u32 nc = (u32)((L + 1023) / 1024), groups = (nc + 1023u) / 1024u;
  const u64* sc = (const u64*)scratch;
  crs_leaf<<<(nc + 31) / 32, 32, 0, st>>>((const uint4*)msg, (u64)L, sc, nc, (u32*)cvs, (u32*)resp, nullptr);
  if (nc > 1) {
    if (nc <= 1024) crs_tree<<<1, 512, 0, st>>>((u32*)cvs, nc, sc, 1, (u32*)resp);
    else { crs_tree<<<groups, 512, 0, st>>>((u32*)cvs, nc, sc, 0, (u32*)cvs2); crs_tree<<<1, 512, 0, st>>>((u32*)cvs2, groups, sc, 1, (u32*)resp); }
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "serve_challenge: hash_buf launch failed");
  crs_bwait(st, crs_setup_timeout_ns, "hash_buf");
}

// ------------------------------------------------------------------------------------------------- step timeline ring
static u64* crs_ring_h = nullptr; static u64* crs_ring_d = nullptr; static int64_t crs_ring_n = 0;
std::vector<int64_t> crs_ring_init(int64_t n) {               // mapped pinned ring of n u64 slots, zeroed; returns host ptr, n
  TORCH_CHECK(n > 0 && n <= (int64_t(1) << 24), "serve_challenge: ring size");
  if (!crs_ring_h) {
    TORCH_CHECK(cudaHostAlloc((void**)&crs_ring_h, size_t(n) * 8, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess, "serve_challenge: ring alloc");
    std::memset(crs_ring_h, 0, size_t(n) * 8);
    TORCH_CHECK(cudaHostGetDevicePointer((void**)&crs_ring_d, crs_ring_h, 0) == cudaSuccess, "serve_challenge: ring device pointer");
    crs_ring_n = n;
  }
  return {(int64_t)crs_ring_h, crs_ring_n};
}
void crs_ring_stamp(int64_t stream, int64_t slot) {            // stamp kernel on the given stream (vLLM's current stream)
  TORCH_CHECK(crs_ring_d && slot >= 0 && slot < crs_ring_n, "serve_challenge: ring slot out of range");
  crs_tstamp<<<1, 32, 0, (cudaStream_t)stream>>>(crs_ring_d + slot);
  cudaError_t e = cudaGetLastError();
  TORCH_CHECK(e == cudaSuccess, "serve_challenge: ring stamp launch: ", cudaGetErrorString(e));
}

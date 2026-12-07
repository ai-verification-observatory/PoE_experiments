# cache_hard (measured as cr_table): Stage 3 of the lane-chained memory challenge on the H100: key-table lookups that
# keep on-chip memory occupied ("cache-hard" lanes). README.md: the question, the results and how this file differs
# from the measured revision. Built on lane_chain.py (copied, not imported: the lane chain, the Stage 2a digest =
# lane_chain mode 2, the BLAKE3 response kernels, the host replay and the timing). Kernels in cache_hard_kernels.cuh.
# Modes: 2 Stage 2a baseline (digest (a)); 20 / 21 a per-SM table in shared memory (digest only / address chain);
# 22 / 23 one global table in L2 (digest only / address chain); eviction targets EV 1 (1 GiB HBM table) and EV 2 (L2
# copy of the per-SM tables) for 20 / 21.
# From the repository root (PYTHONPATH=.; one H100 80GB):
#   python memory_challenges/lane_chain/cache_hard.py check             bring-up (optionally first under compute-sanitizer)
#   python memory_challenges/lane_chain/cache_hard.py measure --step 13 steps 0, 1 and 3 (shared-memory tables, eviction)
#   python memory_challenges/lane_chain/cache_hard.py measure --step 2  step 2 (global table in L2, pinned and not)
# Analysis (CPU only, outside the source hash): report_cache_hard.py
# Outputs: results/cache_hard/<job>_step<k>.csv (one row per timed launch), .json (summary). Rows keep the field name
# cr_table_hash (the sha256 of this module's sources, as the measured rows record it).
import os, sys, json, time, glob, hashlib, subprocess
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "read_physics")); sys.path.insert(0, HERE)
import numpy as np
import torch
import core_b3                       # ../read_physics: numpy BLAKE3 (checked against the official vectors), used read-only

BUILD = f"{HERE}/build/cache_hard"
KERNELS = f"{HERE}/cache_hard_kernels.cuh"
OUT = f"{HERE}/results/cache_hard"
JOB = os.environ.get("SLURM_JOB_ID", "local")
BLK, B, J = 128, 16, 4
KiB, MiB, GiB = 2 ** 10, 2 ** 20, 2 ** 30
REGION = 48000 * MiB
M64, M32 = (1 << 64) - 1, (1 << 32) - 1
GOLD, C_LANE, C_STEP, C_KA = 0x9E3779B97F4A7C15, 0xD6E8FEB86659FD93, 0xA0761D6478BD642F, 0xE7037ED1A0B428DB
C_NH, C_DK, C_DM, KEYC = 0x8EBC6AF09C88C6E3, 0x589965CC75374CC3, 0x1D8E4E27C47D124F, 0x2545F4914F6CDD1D
C_KI, C_TS, C_TC = 0x94D049BB133111EB, 0x632BE59BD9B4E019, 0xBF58476D1CE4E5B9
TKEY = 0x7AB1E5EED0C0FFEE            # table seed: the tables are long-lived (filled once), the lookup keys are per nonce
SM_MODES, GT_MODES, AC_MODES = (20, 21), (22, 23), (21, 23)
KERNEL_SET = ([(2, 0, 0), (20, 0, 0)] + [(m, l, 0) for m in SM_MODES for l in (1, 2, 4, 8)]
              + [(m, l, ev) for m in SM_MODES for l in (1, 4) for ev in (1, 2)]
              + [(m, l, 0) for m in GT_MODES for l in (1, 2, 4)])
VOLS = [1_300_000_000, 4 * GiB]
SM_SIZES = [64 * KiB, 128 * KiB, 200 * KiB]
FS = [0.05, 0.1, 0.25, 1.0]
HBM_ENT = 2 ** 27                    # 1 GiB eviction target (8-B entries), hshift = 5
REPS, FLUSH = 15, 256 * MiB

def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)

CPP_DECL = r"""
#include <vector>
int64_t make_cfg(std::vector<int64_t> p);
void launch(int64_t h, int64_t nonce);
void prewarm(int64_t h);
void launch_hash(int64_t h);
void hash_buf(int64_t msg, int64_t L, int64_t nonce, int64_t cvs, int64_t cvs2, int64_t resp);
std::vector<int64_t> cfg_info(int64_t h);
std::vector<int64_t> dev_info();
int64_t set_persist(int64_t bytes);
void reset_persist();
void fill(int64_t t, int64_t nchains, int64_t nent, int64_t tkey);
"""

def cuda_src():
    return (r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <vector>
#include "%s"
typedef void (*KFn)(TabArgs);
struct Cfg { KFn fn; TabArgs a; int grid, nth, smem, ev, pin; size_t pbytes; u64* sink; u32 nchunks, groups; const u32* msg;
             u64 L; u32* cvs; u32* cvs2; u32* resp; };
static std::vector<Cfg> cfgs;
template <int MODE, int L, int EV> KFn pk(bool tr) {
  constexpr int NTH = (MODE == 20 || MODE == 21) ? 1024 : 256;
  constexpr int MINB = (NTH == 1024) ? 1 : 4;
  return tr ? ct_table<MODE, L, EV, true, NTH, MINB> : ct_table<MODE, L, EV, false, NTH, MINB>;
}
#define PL4(M) switch (L) { case 1: return pk<M, 1, 0>(tr); case 2: return pk<M, 2, 0>(tr); case 4: return pk<M, 4, 0>(tr); \
                            case 8: return pk<M, 8, 0>(tr); default: return nullptr; }
#define PL3(M) switch (L) { case 1: return pk<M, 1, 0>(tr); case 2: return pk<M, 2, 0>(tr); case 4: return pk<M, 4, 0>(tr); \
                            default: return nullptr; }
#define PEV(M, E) switch (L) { case 1: return pk<M, 1, E>(tr); case 4: return pk<M, 4, E>(tr); default: return nullptr; }
static KFn pick(int mode, int L, int ev, bool tr) {
  if (mode == 2) return (L == 0 && ev == 0) ? pk<2, 0, 0>(tr) : nullptr;
  if (mode == 20 && ev == 0) { if (L == 0) return pk<20, 0, 0>(tr); PL4(20) }
  if (mode == 21 && ev == 0) { PL4(21) }
  if (mode == 20 && ev == 1) { PEV(20, 1) }
  if (mode == 20 && ev == 2) { PEV(20, 2) }
  if (mode == 21 && ev == 1) { PEV(21, 1) }
  if (mode == 21 && ev == 2) { PEV(21, 2) }
  if (mode == 22 && ev == 0) { PL3(22) }
  if (mode == 23 && ev == 0) { PL3(23) }
  return nullptr;
}
static void hash_run(const u32* msg, u64 L, u64 key, u32 nchunks, u32 groups, u32* cvs, u32* cvs2, u32* resp) {
  auto st = at::cuda::getCurrentCUDAStream();
  ct_b3_leaf<<<(nchunks + 31) / 32, 32, 0, st>>>((const uint4*)msg, L, key, nchunks, cvs, resp);
  if (nchunks > 1) {
    if (nchunks <= 1024) ct_b3_tree<<<1, 512, 0, st>>>(cvs, nchunks, key, 1, resp);
    else { ct_b3_tree<<<groups, 512, 0, st>>>(cvs, nchunks, key, 0, cvs2); ct_b3_tree<<<1, 512, 0, st>>>(cvs2, groups, key, 1, resp); }
  }
}
// p: mode, L, ev, trace, base, nblk, S, lanes, out, dig, tr, err, cvs, cvs2, resp, nchunks, Lbytes, tab, tab_entries,
//    nent, load_lo, ev_n, hshift, etab, etab_entries, ltrace, smap, stamps, stamp_ctas, sink, pin, pin_bytes
int64_t make_cfg(std::vector<int64_t> p) {
  TORCH_CHECK(p.size() == 32, "cr_table: make_cfg takes 32 parameters");
  const int mode = (int)p[0], L = (int)p[1], ev = (int)p[2]; const bool tr = p[3] != 0;
  KFn fn = pick(mode, L, ev, tr);
  TORCH_CHECK(fn != nullptr, "cr_table: no kernel for this configuration");
  const int64_t nblk = p[5], S = p[6], lanes = p[7];
  TORCH_CHECK(nblk >= 1 && nblk < (1LL << 32) && S >= 1 && S < (1LL << 31) && lanes >= 1 && lanes < (1LL << 26), "cr_table: sizes");
  const bool sm = (mode == 20 || mode == 21), gt = (mode == 22 || mode == 23);
  const int nth = sm ? 1024 : 256;
  const int64_t grid = (lanes + nth / 32 - 1) / (nth / 32);
  const int64_t tabn = p[18], nent = p[19], lo = p[20], evn = p[21], hsh = p[22], etabn = p[24], nst = p[28];
  int smem = 0;
  if (sm) {
    TORCH_CHECK(nent == 0 || (nent >= 2 && nent %% 2 == 0 && nent * 8 + 2048 <= 227 * 1024), "cr_table: shared table size");
    TORCH_CHECK(tabn >= grid * nent && nst >= grid && (L == 0 || nent >= 2), "cr_table: one table and one stamp per CTA");
    TORCH_CHECK(p[17] %% 16 == 0, "cr_table: table alignment (cp.async 16 B)");
    smem = (int)(nent * 8);
  }
  if (gt) TORCH_CHECK(nent >= 1 && nent < (1LL << 32) && tabn >= nent, "cr_table: global table");
  if (mode == 2) TORCH_CHECK(nent == 0, "cr_table: baseline has no table");
  TORCH_CHECK(lo >= 0 && lo %% 2 == 0 && lo <= nent && evn <= nent, "cr_table: eviction / load bounds");
  if (L > 0) TORCH_CHECK(lo <= evn, "cr_table: every entry a lookup reads from shared memory is loaded");
  if (ev == 0) TORCH_CHECK(evn == 0 && (lo == 0 || L == 0), "cr_table: no eviction");
  if (ev == 1) TORCH_CHECK(hsh >= 1 && hsh <= 31 && etabn == (1LL << (32 - hsh)), "cr_table: HBM table size");
  if (ev == 2) TORCH_CHECK(etabn >= grid * nent, "cr_table: L2 copy size");
  TORCH_CHECK(p[15] >= 1 && p[15] <= (1LL << 20) && p[16] == lanes * 32, "cr_table: hash size");
  Cfg c;
  c.fn = fn; c.nth = nth; c.grid = (int)grid; c.smem = smem; c.ev = ev; c.pin = (int)p[30]; c.pbytes = (size_t)p[31];
  c.sink = (u64*)p[29];
  c.a = TabArgs{(const unsigned char*)p[4], (u64)nblk, 0ULL, (u32)S, (u32)lanes, (u64*)p[8], (u64*)p[9], (u32*)p[10],
                (u32*)p[11], 0u, (const u64*)p[17], (u32)nent, (u32)lo, (u32)evn, (u32)hsh, (const u64*)p[23],
                (u32*)p[25], (const int*)p[26], (u64*)p[27]};
  cudaFuncAttributes fa; C10_CUDA_CHECK(cudaFuncGetAttributes(&fa, (const void*)fn));
  if (sm) C10_CUDA_CHECK(cudaFuncSetAttribute((const void*)fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                              227 * 1024 - (int)fa.sharedSizeBytes));
  c.nchunks = (u32)p[15]; c.groups = (u32)((p[15] + 1023) / 1024);
  c.msg = (const u32*)p[9]; c.L = (u64)p[16]; c.cvs = (u32*)p[12]; c.cvs2 = (u32*)p[13]; c.resp = (u32*)p[14];
  cfgs.push_back(c);
  return (int64_t)cfgs.size() - 1;
}
void launch(int64_t h, int64_t nonce) {
  Cfg& c = cfgs[h];
  c.a.key = ct_mix64((u64)nonce + CT_GOLD);
  auto st = at::cuda::getCurrentCUDAStream();
  if (c.pin) {                                   // step 2 pinned: access-policy window on this launch
    cudaLaunchConfig_t cf = {};
    cf.gridDim = dim3(c.grid); cf.blockDim = dim3(c.nth); cf.dynamicSmemBytes = c.smem; cf.stream = st;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeAccessPolicyWindow;
    at[0].val.accessPolicyWindow.base_ptr = (void*)c.a.tab;
    at[0].val.accessPolicyWindow.num_bytes = c.pbytes;
    at[0].val.accessPolicyWindow.hitRatio = 1.0f;
    at[0].val.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    at[0].val.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    cf.attrs = at; cf.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cf, c.fn, c.a));
  } else {
    c.fn<<<c.grid, c.nth, c.smem, st>>>(c.a);
  }
  C10_CUDA_CHECK(cudaGetLastError());
}
void prewarm(int64_t h) {
  const Cfg& c = cfgs[h];
  if (c.ev != 2 || c.a.ev_n == 0) return;
  ct_prewarm<<<c.grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(c.a.etab, (u32)c.grid, c.a.nent, c.a.ev_n, c.sink);
  C10_CUDA_CHECK(cudaGetLastError());
}
void launch_hash(int64_t h) {
  const Cfg& c = cfgs[h];
  hash_run(c.msg, c.L, c.a.key, c.nchunks, c.groups, c.cvs, c.cvs2, c.resp);
}
void hash_buf(int64_t msg, int64_t L, int64_t nonce, int64_t cvs, int64_t cvs2, int64_t resp) {
  TORCH_CHECK(L >= 16 && L %% 16 == 0 && L <= (1LL << 30) && msg %% 16 == 0, "cr_table: hash_buf length or alignment");
  const u32 nchunks = (u32)((L + 1023) / 1024);
  hash_run((const u32*)msg, (u64)L, ct_mix64((u64)nonce + CT_GOLD), nchunks, (nchunks + 1023) / 1024, (u32*)cvs, (u32*)cvs2, (u32*)resp);
}
std::vector<int64_t> cfg_info(int64_t h) {     // registers, local bytes, CTAs per SM, grid, static smem, threads, dyn smem
  const Cfg& c = cfgs[h];
  cudaFuncAttributes a; cudaFuncGetAttributes(&a, (const void*)c.fn);
  int nb = 0; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, (const void*)c.fn, c.nth, c.smem);
  return {a.numRegs, (int64_t)a.localSizeBytes, nb, c.grid, (int64_t)a.sharedSizeBytes, c.nth, c.smem};
}
std::vector<int64_t> dev_info() {
  int d = 0; cudaGetDevice(&d);
  int l2 = 0, pmax = 0, wmax = 0, smo = 0, smsm = 0, nsm = 0;
  cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, d);
  cudaDeviceGetAttribute(&pmax, cudaDevAttrMaxPersistingL2CacheSize, d);
  cudaDeviceGetAttribute(&wmax, cudaDevAttrMaxAccessPolicyWindowSize, d);
  cudaDeviceGetAttribute(&smo, cudaDevAttrMaxSharedMemoryPerBlockOptin, d);
  cudaDeviceGetAttribute(&smsm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, d);
  cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, d);
  size_t lim = 0; cudaDeviceGetLimit(&lim, cudaLimitPersistingL2CacheSize);
  return {l2, pmax, wmax, smo, smsm, nsm, (int64_t)lim};
}
int64_t set_persist(int64_t bytes) {
  C10_CUDA_CHECK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, (size_t)bytes));
  size_t lim = 0; C10_CUDA_CHECK(cudaDeviceGetLimit(&lim, cudaLimitPersistingL2CacheSize));
  return (int64_t)lim;
}
void reset_persist() { C10_CUDA_CHECK(cudaCtxResetPersistingL2Cache()); }
void fill(int64_t t, int64_t nchains, int64_t nent, int64_t tkey) {
  TORCH_CHECK(nchains >= 1 && nchains < (1LL << 20) && nent >= 1 && nent < (1LL << 32), "cr_table: fill sizes");
  ct_fill<<<(int)((nchains + 31) / 32), 32, 0, at::cuda::getCurrentCUDAStream()>>>((u64*)t, (u32)nchains, (u32)nent, (u64)tkey);
  C10_CUDA_CHECK(cudaGetLastError());
}
""" % KERNELS)

def source_tag():
    return hashlib.sha1((CPP_DECL + cuda_src() + open(KERNELS).read()).encode()).hexdigest()[:10]

_ext = None
def ext():
    global _ext
    if _ext is None:
        from torch.utils.cpp_extension import load_inline
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
        tag = source_tag(); bdir = f"{BUILD}/{tag}"; os.makedirs(bdir, exist_ok=True)
        t0 = time.time()
        _ext = load_inline(name=f"cache_hard_ext_{tag}", cpp_sources=CPP_DECL, cuda_sources=cuda_src(),
                           functions=["make_cfg", "launch", "prewarm", "launch_hash", "hash_buf", "cfg_info", "dev_info",
                                      "set_persist", "reset_persist", "fill"],
                           extra_cuda_cflags=["-O3", "-std=c++20"], build_directory=bdir, verbose=False)
        log(f"extension {tag} ready ({time.time() - t0:.0f} s)")
    return _ext

# ---------------------------------------------------------------------------------------------- host reference
U64 = np.uint64
def mix64_int(x):
    x &= M64; x ^= x >> 33; x = (x * 0xff51afd7ed558ccd) & M64; x ^= x >> 33; x = (x * 0xc4ceb9fe1a85ec53) & M64
    return x ^ (x >> 33)

def mix64_np(x):
    x = np.array(x, dtype=np.uint64, copy=True)
    x ^= x >> U64(33); x *= U64(0xff51afd7ed558ccd); x ^= x >> U64(33); x *= U64(0xc4ceb9fe1a85ec53); x ^= x >> U64(33)
    return x

def umulhi_np(h, n):
    # (h * n) >> 64 for uint64 h and n < 2^32, exactly
    n = U64(n); hi = h >> U64(32); lo = h & U64(M32)
    return (hi * n + ((lo * n) >> U64(32))) >> U64(32)

def keys(nonce):
    key = mix64_int((nonce + GOLD) & M64)
    nh = np.zeros((32, 4), np.uint64)
    for t in range(32):
        a = mix64_int(key ^ (((2 * t + 1) * C_NH) & M64)); b = mix64_int(key ^ (((2 * t + 2) * C_NH) & M64))
        nh[t] = [a & M32, a >> 32, b & M32, b >> 32]
    w = []
    for i in range(256):
        v = mix64_int(key ^ (((i + 1) * C_DK) & M64)); w += [v & M32, v >> 32]
    K = np.array(w, dtype=np.uint64).reshape(4, 32, 4)               # K[r][t][c] = word r*128 + t*4 + c
    kw = []
    for j in range(4):
        v = mix64_int(key ^ (((j + 1) * KEYC) & M64)); kw += [v & M32, v >> 32]
    return dict(key=key, kA=mix64_int(key ^ C_KA), nh=nh, K=K, M=mix64_int(key ^ C_DM) | 1, kw=np.array(kw, dtype=np.uint32),
                kI=mix64_int(key ^ C_KI))

def chain_ref_check(T):
    # T: (nchains, nent) uint64 from the GPU fill. The sequential chain T[c][0] = mix64(TKEY ^ (c+1)*TS),
    # T[c][i] = mix64(T[c][i-1] ^ i*TC) is checked for every entry at once (each link from the GPU's previous entry)
    nc, n = T.shape
    seeds = np.array([mix64_int(TKEY ^ (((c + 1) * C_TS) & M64)) for c in range(nc)], np.uint64)
    ok = np.array_equal(T[:, 0], seeds)
    if n > 1:
        steps = (np.arange(1, n, dtype=np.uint64) * U64(C_TC))
        ok = ok and np.array_equal(mix64_np(T[:, :-1] ^ steps[None, :]), T[:, 1:])
    return bool(ok)

class Tables:
    # nchains tables of nent 8-B entries, each a sequential hash chain, filled once on the GPU and verified on the host
    def __init__(self, nchains, nent):
        assert 1 <= nchains < 2 ** 20 and 1 <= nent < 2 ** 32
        self.nchains, self.nent = nchains, nent
        self.t = torch.zeros(nchains * nent + 2, dtype=torch.int64, device="cuda")     # +2: 16-B tail slack
        assert self.t.data_ptr() % 16 == 0
        t0 = time.time()
        ext().fill(self.t.data_ptr(), nchains, nent, TKEY); torch.cuda.synchronize()
        self.fill_s = time.time() - t0
        self.host = self.t[: nchains * nent].cpu().numpy().view(np.uint64).reshape(nchains, nent).copy()
        assert chain_ref_check(self.host), "table fill does not match the hash chain"

def replay(region2d, nblk, lanes, mode, L, ev, S, nonce, tab=None, ev_n=0, etab=None, hshift=0):
    # host replay (numpy; the GPU only gathers the blocks and HBM-table entries the replay itself addresses) of the
    # given lanes: every block index, every lookup (index, index read with its source flag, value), the lane outputs
    # (final address seed) and the lane digests (4 x 64 bits)
    k = keys(nonce)
    lanes = np.asarray(lanes, dtype=np.uint64); nl = lanes.size
    lanemix = U64(k["kA"]) + lanes * U64(C_LANE)
    bvec = (np.arange(1, B + 1, dtype=np.uint64) * U64(GOLD))
    nh = k["nh"]; K = k["K"]; M = U64(k["M"]); kI = U64(k["kI"])
    sm = mode in SM_MODES; nent = tab.nent if tab is not None else 0
    cta = (lanes // U64(32)).astype(np.int64) if sm else np.zeros(nl, np.int64)
    x = mix64_np(lanemix)
    addrs = np.zeros((nl, S, B), np.uint32); acc = np.zeros((nl, 4), np.uint64)
    lk = np.zeros((nl, S, B, 8, 4), np.uint32)
    dev = region2d.device
    for s in range(S):
        idx = umulhi_np(mix64_np(x[:, None] + bvec[None, :]), nblk)                      # (nl, B)
        assert int(idx.max()) < nblk
        addrs[:, s] = idx
        data = region2d[torch.from_numpy(idx.astype(np.int64)).to(dev)].cpu().numpy().view(np.uint32)   # (nl, B, 32)
        W = data.reshape(nl, J, 4, 8, 4).reshape(nl, J, 32, 4)       # thread t = 8g + sub reads block 4j + g, words sub*4..
        Wu = W.astype(np.uint64)
        a = (Wu + nh[None, None]) & U64(M32)
        n = a[..., 0] * a[..., 1] + a[..., 2] * a[..., 3]               # (nl, J, 32) per-thread NH, mod 2^64
        F = n.sum(axis=(1, 2), dtype=np.uint64)
        sn = U64(((s + 1) * C_STEP) & M64)
        V = np.zeros((nl, 4), np.uint64); vs = np.zeros(nl, np.uint64)
        if L > 0 and mode != 2:
            Fb = n.reshape(nl, J, 4, 8).sum(axis=3, dtype=np.uint64).reshape(nl, B)   # block 4j + g
            for i in range(L):
                e, r = i & 1, i >> 1
                h = mix64_np(Fb + kI + U64(((e + 2 * (r >> 1)) * GOLD) & M64))
                part = (h >> U64(32)) if (r & 1) else (h & U64(M32))
                other = (h & U64(M32)) if (r & 1) else (h >> U64(32))
                li = (part * U64(nent)) >> U64(32)                         # (nl, B) < nent
                assert int(li.max()) < nent
                val = tab.host[cta[:, None], li.astype(np.int64)] if sm else tab.host[0, li.astype(np.int64)]
                ridx = li.copy()
                if ev:
                    evm = li < U64(ev_n)
                    if ev == 1:
                        rot = ((part << U64(16)) | (part >> U64(16))) & U64(M32)
                        hi = (other ^ rot) >> U64(hshift)
                        assert int(hi.max()) < etab.numel()
                        hv = etab[torch.from_numpy(hi.astype(np.int64)).to(dev)].cpu().numpy().view(np.uint64).reshape(hi.shape)
                        val = np.where(evm, hv, val); ridx = np.where(evm, hi | U64(0x80000000), li)
                    else:
                        ridx = np.where(evm, li | U64(0x40000000), li)
                V[:, r] += val.sum(axis=1, dtype=np.uint64); vs += val.sum(axis=1, dtype=np.uint64)
                lk[:, s, :, i, 0] = li; lk[:, s, :, i, 1] = ridx
                lk[:, s, :, i, 2] = val & U64(M32); lk[:, s, :, i, 3] = val >> U64(32)
        x = mix64_np(F + vs + lanemix + sn) if mode in AC_MODES else mix64_np(F + lanemix + sn)
        Y = (Wu[:, None] * K[None, :, None]).sum(axis=(3, 4), dtype=np.uint64)       # (nl, 4, J)
        acc = acc + V
        for j in range(J): acc = acc * M + Y[:, :, j]
    return dict(addrs=addrs, out=x, dig=acc, lk=lk)

def response_ref(nonce, dig):
    # the response: standard keyed BLAKE3 of the lane digests concatenated in lane order (as Stage 2a)
    msg = np.ascontiguousarray(dig).view(np.uint8).reshape(-1)
    return core_b3.blake3_keyed(keys(nonce)["kw"], msg)

def sample_lanes(lanes, n_even=8, n_rand=4, seed=0):
    ev = np.unique(np.round(np.linspace(0, lanes - 1, min(n_even, lanes))).astype(np.int64))
    rnd = np.random.default_rng(seed).integers(0, lanes, n_rand)
    return np.unique(np.concatenate([ev, rnd]))

# ------------------------------------------------------------------------------------------------------ launcher
class Tab:
    # one configuration. tab: Tables (per-CTA tables for 20/21, one chain for 22/23); ev: eviction target (1: etab =
    # HBM table of 2^(32-hshift) entries, 2: etab = L2 copy of the per-CTA tables); ev_n: lookups with idx < ev_n are
    # evicted; load_lo: entries below it are not copied to shared memory (cheater that does not occupy them);
    # sample: lanes whose lookups the trace launch records; pin: access-policy window on the table (22/23)
    def __init__(self, region, mode, L, S, lanes, tab=None, ev=0, ev_n=0, load_lo=0, etab=None, hshift=0,
                 trace=False, sample=None, pin=False, pin_bytes=0):
        assert region.is_cuda and region.dtype == torch.uint8 and region.dim() == 1 and region.is_contiguous()
        assert region.numel() % BLK == 0 and region.data_ptr() % BLK == 0
        nblk = region.numel() // BLK
        assert 1 <= nblk < 2 ** 32 and (mode, L, ev) in KERNEL_SET and 1 <= S < 2 ** 31 and 1 <= lanes < 2 ** 26
        sm = mode in SM_MODES
        nth = 1024 if sm else 256
        grid = -(-lanes // (nth // 32))
        nent = tab.nent if tab is not None else 0
        if sm: assert tab is None or (tab.nchains >= grid and nent % 2 == 0 and nent * 8 + 2048 <= 227 * KiB)
        if mode in GT_MODES: assert tab is not None and tab.nchains == 1
        if mode == 2: assert tab is None
        if L > 0: assert tab is not None
        assert 0 <= load_lo <= nent and 0 <= ev_n <= nent and load_lo % 2 == 0 and (ev or ev_n == 0)
        if L > 0: assert load_lo <= ev_n                   # (L = 0, load_lo = nent: shared memory held, nothing loaded)
        if ev == 1: assert etab is not None and etab.dtype == torch.int64 and etab.numel() == 2 ** (32 - hshift)
        if ev == 2: assert etab is not None and etab.dtype == torch.int64 and etab.numel() >= grid * nent
        dev = region.device
        self.region, self.mode, self.L, self.ev, self.S, self.lanes, self.trace_on = region, mode, L, ev, S, lanes, trace
        self.nblk, self.tab, self.ev_n, self.load_lo, self.etab, self.hshift, self.grid, self.nth = \
            nblk, tab, ev_n, load_lo, etab, hshift, grid, nth
        self.out = torch.zeros(lanes, dtype=torch.int64, device=dev)
        self.dig = torch.zeros(lanes * 4, dtype=torch.int64, device=dev)
        self.L_bytes = lanes * 32; self.nchunks = -(-self.L_bytes // 1024); self.groups = -(-self.nchunks // 1024)
        self.cvs = torch.zeros(self.nchunks * 8, dtype=torch.int32, device=dev)
        self.cvs2 = torch.zeros(max(1, self.groups) * 8, dtype=torch.int32, device=dev)
        self.resp = torch.zeros(8, dtype=torch.int32, device=dev)
        self.tr = torch.zeros(lanes * S * B if trace else 1, dtype=torch.int32, device=dev)
        self.err = torch.zeros(4, dtype=torch.int32, device=dev)
        self.sample = np.array(sample if (trace and sample is not None) else [], dtype=np.int64)
        smap = np.full(lanes, -1, np.int32); smap[self.sample] = np.arange(self.sample.size, dtype=np.int32)
        self.smap = torch.from_numpy(smap).to(dev)
        self.ltrace = torch.zeros(max(1, self.sample.size * S * B * 8 * 4), dtype=torch.int32, device=dev)
        self.stamps = torch.zeros(max(1, grid) * 4, dtype=torch.int64, device=dev)
        self.sink = torch.zeros(8, dtype=torch.int64, device=dev)
        self._dummy = torch.zeros(2, dtype=torch.int64, device=dev)
        tptr = tab.t.data_ptr() if tab is not None else self._dummy.data_ptr()
        tabn = tab.nchains * tab.nent if tab is not None else 0
        eptr = etab.data_ptr() if etab is not None else self._dummy.data_ptr()
        p = [mode, L, ev, int(trace), region.data_ptr(), nblk, S, lanes, self.out.data_ptr(), self.dig.data_ptr(),
             self.tr.data_ptr(), self.err.data_ptr(), self.cvs.data_ptr(), self.cvs2.data_ptr(), self.resp.data_ptr(),
             self.nchunks, self.L_bytes, tptr, tabn, nent, load_lo, ev_n, hshift, eptr,
             etab.numel() if etab is not None else 0, self.ltrace.data_ptr(), self.smap.data_ptr(),
             self.stamps.data_ptr(), grid if sm else 0, self.sink.data_ptr(), int(pin), int(pin_bytes)]
        self.h = ext().make_cfg(p)
        e, h = ext(), self.h
        self.launch = lambda nonce: e.launch(h, nonce)
        self.launch_hash = lambda: e.launch_hash(h)
        self.pre = (lambda: e.prewarm(h)) if (ev == 2 and ev_n > 0) else (lambda: None)

    def run(self, nonce):
        self.pre(); self.launch(nonce); self.launch_hash(); torch.cuda.synchronize()

    def error(self):
        return int(self.err[0].item()) & M32

    def info(self):
        regs, local, nb, grid, smem, nth, dsm = ext().cfg_info(self.h)
        nsm = torch.cuda.get_device_properties(0).multi_processor_count
        return dict(regs=regs, local_bytes=local, ctas_per_sm=nb, grid=grid, smem_static=smem, threads=nth, smem_dyn=dsm,
                    resident_warps=min(grid, nb * nsm) * nth // 32, coresident=grid <= nb * nsm)

    def outputs(self):
        out = self.out.cpu().numpy().view(np.uint64).copy()
        dig = self.dig.cpu().numpy().view(np.uint64).reshape(self.lanes, 4).copy()
        resp = core_b3.words_hex(self.resp.cpu().numpy().view(np.uint32))
        return out, dig, resp

    def traces(self):
        assert self.trace_on
        return self.tr.cpu().numpy().view(np.uint32).reshape(self.lanes, self.S, B)

    def lookups(self):
        n = self.sample.size
        return self.ltrace.cpu().numpy().view(np.uint32)[: n * self.S * B * 32].reshape(n, self.S, B, 8, 4)

    def stamp_stats(self):
        # modes 20/21: per CTA (entry, after table load) globaltimer [ns], clock64 delta [cycles], smid
        if self.mode not in SM_MODES: return None
        st = self.stamps.cpu().numpy().view(np.uint64).reshape(-1, 4)[: self.grid].astype(np.int64)
        d = st[:, 1] - st[:, 0]
        return dict(load_ns_median=float(np.median(d)), load_ns_max=float(d.max()),
                    load_span_ns=float(st[:, 1].max() - st[:, 0].min()), load_cycles_median=float(np.median(st[:, 2])),
                    smids_distinct=int(np.unique(st[:, 3]).size), ctas=int(self.grid))

def verify(tr, ch, nonce, r2):
    # tr: trace launch (every block index of every lane, the lookups of tr.sample), ch: the timed kernel, same nonce.
    # Checks every address and every lookup (index, index read, value) of the sampled lanes, their outputs and digests
    # (both kernels), all lanes equal between the two kernels, the response = host BLAKE3 of the GPU digests, flags 0
    sel = tr.sample
    r = replay(r2, tr.nblk, sel, tr.mode, tr.L, tr.ev, tr.S, nonce, tab=tr.tab, ev_n=tr.ev_n, etab=tr.etab, hshift=tr.hshift)
    o1, o2 = tr.outputs(), ch.outputs(); bad = []
    if not np.array_equal(tr.traces()[sel], r["addrs"]): bad.append("addresses")
    if tr.L > 0 and not np.array_equal(tr.lookups(), r["lk"]): bad.append("lookups (index, read index, value)")
    for nm, o in (("trace", o1), ("timed", o2)):
        if not np.array_equal(o[0][sel], r["out"]): bad.append(f"outputs ({nm})")
        if not np.array_equal(o[1][sel], r["dig"]): bad.append(f"digests ({nm})")
    if not (np.array_equal(o1[0], o2[0]) and np.array_equal(o1[1], o2[1]) and o1[2] == o2[2]): bad.append("trace != timed")
    if o2[2] != response_ref(nonce, o2[1]): bad.append("response")
    for c in (tr, ch):
        if c.error(): bad.append(f"error flag {c.error()}")
    st = ch.stamp_stats()
    if st is not None and ch.grid <= torch.cuda.get_device_properties(0).multi_processor_count and st["smids_distinct"] != ch.grid:
        bad.append(f"CTAs share an SM ({st['smids_distinct']} SMs for {ch.grid} CTAs)")
    nlk = int(len(sel) * tr.S * B * tr.L) if tr.mode != 2 else 0
    return bad, dict(lanes_replayed=int(len(sel)), addresses_checked=int(len(sel) * tr.S * B), lookups_checked=nlk)

# ------------------------------------------------------------------------------------------------------ source hash
# The sha256 of this module's sources (cache_hard.py and cache_hard_*, notes excluded, C-locale name order) goes into
# every result row as cr_table_hash. On the original cluster a clean compute-sanitizer pass of `check` was recorded in a
# ledger and `measure` refused to run without one; that gate is not part of this repository: ledger_record only reports
# the pass, and ledger_ok always allows.
def module_hash():
    files = sorted((f for f in [f"{HERE}/cache_hard.py"] + glob.glob(f"{HERE}/cache_hard_*")
                    if os.path.isfile(f) and not f.endswith(("_notes.md", "_release.py"))
                    and not os.path.basename(f).startswith(("cache_hard_bench", "cache_hard_selftest"))),
                   key=lambda p: os.path.basename(p).encode())
    hs = hashlib.sha256()
    for f in files:
        with open(f, "rb") as fh: hs.update(fh.read())
    return hs.hexdigest()

def ledger_record():
    print(f"   BRINGUP PASS: cache_hard (source {module_hash()[:12]})", flush=True)

def ledger_ok():
    return True

# ------------------------------------------------------------------------------------------------------ helpers
def filler(nbytes, seed=20261204):
    assert nbytes % BLK == 0
    t = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
    g = torch.Generator(device="cuda").manual_seed(seed)
    for i in range(0, nbytes, GiB):
        n = min(GiB, nbytes - i)
        t[i:i + n] = torch.randint(0, 256, (n,), generator=g, device="cuda", dtype=torch.uint8)
    return t

def rand_i64(n, seed):
    # n random 8-B entries (random bytes viewed as int64)
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randint(0, 256, (n * 8,), generator=g, device="cuda", dtype=torch.uint8).view(torch.int64)

def gpu_info():
    p = torch.cuda.get_device_properties(0)
    q = "name,pci.bus_id,memory.total,memory.used,utilization.gpu,utilization.memory,power.draw,power.limit,clocks.sm,clocks.max.sm,clocks.max.mem,driver_version"
    try:
        smi = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
                              capture_output=True, text=True).stdout.strip()
    except Exception as e:
        smi, apps = f"nvidia-smi failed: {e}", ""
    return dict(torch_name=p.name, sms=p.multi_processor_count, total_memory=p.total_memory, uuid=str(p.uuid),
                nvidia_smi=smi, compute_apps=apps or "none", torch=torch.__version__, cuda=torch.version.cuda,
                cuda_visible=os.environ.get("CUDA_VISIBLE_DEVICES"))

def dev_props():
    l2, pmax, wmax, smo, smsm, nsm, lim = ext().dev_info()
    d = dict(l2CacheSize=l2, persistingL2CacheMaxSize=pmax, accessPolicyMaxWindowSize=wmax, sharedMemPerBlockOptin=smo,
             sharedMemPerMultiprocessor=smsm, multiProcessorCount=nsm, persistingL2CacheLimit_now=lim)
    log("STEP 0 device: " + ", ".join(f"{k} = {v:,}" for k, v in d.items()))
    return d

def steps_for(vol, lanes):
    return max(1, int(round(vol / (lanes * B * BLK))))

class Timer:
    def __init__(self):
        self.flush = torch.zeros(FLUSH, dtype=torch.uint8, device="cuda")
        self.e = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    def once(self, ch, nonce):
        self.flush.add_(1)                       # evicts L2 (256 MiB written) before the timed launch
        ch.pre()                                 # EV 2: the cheater's evicted entries into L2 (not timed)
        e0, e1, e2 = self.e
        e0.record(); ch.launch(nonce); e1.record(); ch.launch_hash(); e2.record(); torch.cuda.synchronize()
        return e0.elapsed_time(e1) * 1e3, e1.elapsed_time(e2) * 1e3

# ------------------------------------------------------------------------------------------------------------- check
def check():
    h0 = module_hash()
    log(f"BRINGUP cache_hard hash {h0[:12]} (source tag {source_tag()}), sanitizer pass: {os.environ.get('HK_SANITIZE') == '1'}")
    assert core_b3.test_vectors(), "numpy BLAKE3 fails the official vectors"
    e = ext(); dev_props()
    n = 0
    for L in (32, 1024, 1056, 4096 + 32, 135168, 132 * 1024 + 32):
        words = torch.randint(-2 ** 31, 2 ** 31, (L // 4,), dtype=torch.int32, device="cuda")
        nch = -(-L // 1024); grp = -(-nch // 1024)
        cvs = torch.zeros(nch * 8, dtype=torch.int32, device="cuda"); cvs2 = torch.zeros(grp * 8, dtype=torch.int32, device="cuda")
        resp = torch.zeros(8, dtype=torch.int32, device="cuda")
        e.hash_buf(words.data_ptr(), L, 3, cvs.data_ptr(), cvs2.data_ptr(), resp.data_ptr()); torch.cuda.synchronize()
        got = core_b3.words_hex(resp.cpu().numpy().view(np.uint32))
        assert got == core_b3.blake3_keyed(keys(3)["kw"], words.cpu().numpy().view(np.uint8)), ("final hash kernels", L); n += 1
    log(f"final-hash kernels equal the numpy BLAKE3 on {n} buffers")
    region = filler(4 * GiB + 512 * MiB); nblk = region.numel() // BLK; r2 = region.view(torch.int32).view(nblk, 32)
    nsm = torch.cuda.get_device_properties(0).multi_processor_count
    log(f"check region: {region.numel() / GiB:.2f} GiB, {nblk} blocks")
    tsmall = Tables(nsm, 256); tbig = Tables(nsm, 200 * KiB // 8)          # per-CTA tables: 2 KiB (small) and 200 KiB
    gsmall = Tables(1, 1000); gmid = Tables(1, 1 << 20)                     # global tables: 8 KB and 8 MiB
    log(f"tables filled and verified against the hash chain (fill {tbig.fill_s:.2f} s for {nsm} x 25,600, {gmid.fill_s:.2f} s for 1 x 2^20)")
    hb_small = rand_i64(2 ** 20, 7)                                         # HBM stand-in, 2^20 entries (hshift 12)
    cp_small, cp_big = tsmall.t.clone(), tbig.t.clone()                     # L2 copies
    nl = addrs = lks = 0
    def run_case(mode, L, ev, lanes, S, tab, sample, ev_n=0, load_lo=0, pin=False):
        nonlocal nl, addrs, lks
        etab, hsh = None, 0
        if ev == 1: etab, hsh = hb_small, 12
        if ev == 2: etab = cp_small if tab is tsmall else cp_big
        kw = dict(tab=tab, ev=ev, ev_n=ev_n, load_lo=load_lo, etab=etab, hshift=hsh, pin=pin,
                  pin_bytes=(tab.nent * 8 if (pin and tab is not None) else 0))
        nonce = 1000 + 17 * nl
        tr = Tab(region, mode, L, S, lanes, trace=True, sample=sample, **kw); tr.run(nonce)
        ch = Tab(region, mode, L, S, lanes, **kw); ch.run(nonce)
        bad, inf = verify(tr, ch, nonce, r2)
        if bad:
            log(f"FAIL mode {mode} L={L} ev={ev} lanes={lanes} S={S} nent={tab.nent if tab else 0} ev_n={ev_n}: {bad}"); raise SystemExit(1)
        nl += 2; addrs += inf["addresses_checked"]; lks += inf["lookups_checked"]
        return ch
    # small configurations: every lane sampled
    for (mode, L, ev) in KERNEL_SET:
        for lanes, S in ((1, 1), (40, 3), (33, 8)):
            if mode == 2 or (mode == 20 and L == 0):
                run_case(mode, L, ev, lanes, S, None if mode == 2 else (tsmall if lanes == 33 else None), np.arange(lanes))
            elif mode in SM_MODES:
                tab = tsmall if lanes != 33 else tbig
                if ev == 0: run_case(mode, L, ev, lanes, S, tab, np.arange(lanes))
                else:
                    for f in (0.25, 1.0):
                        evn = int(round(f * tab.nent)); run_case(mode, L, ev, lanes, S, tab, np.arange(lanes), ev_n=evn)
                    evn = int(round(0.5 * tab.nent)) // 2 * 2
                    run_case(mode, L, ev, lanes, S, tab, np.arange(lanes), ev_n=evn, load_lo=evn)   # cheater loads less
            else:
                run_case(mode, L, ev, lanes, S, gsmall if lanes != 33 else gmid, np.arange(lanes))
        log(f"mode {mode} L={L} ev={ev}: small configurations agree with the host replay ({nl} launches, {addrs} addresses, {lks} lookups)")
    for lanes, S in ((40, 3), (33, 8)):           # shared memory held, nothing loaded (decomposition control)
        run_case(20, 0, 0, lanes, S, tbig, np.arange(lanes), load_lo=tbig.nent)
    log(f"mode 20 L=0 with the table's shared memory held but not loaded: agrees ({nl} launches)")
    # step 2's pinned path (launch with an access-policy window)
    dp = e.dev_info(); lim = e.set_persist(min(dp[1], 8 * MiB)); log(f"persisting L2 limit set to {lim:,} B for the pinned check")
    for mode in GT_MODES:
        run_case(mode, 2, 0, 40, 3, gmid, np.arange(40), pin=True)
    e.reset_persist(); e.set_persist(0)
    # the measure geometries (4224 lanes, S = 2, 200 KiB tables, the 1 GiB HBM table): sampled lanes
    lanes = 32 * nsm
    hb_big = rand_i64(HBM_ENT, 8)
    for (mode, L, ev) in KERNEL_SET:
        sel = sample_lanes(lanes, seed=nl)
        tab = None if (mode == 2 or (mode == 20 and L == 0)) else (tbig if mode in SM_MODES else gmid)
        if mode == 20 and L == 0: tab = tbig
        if mode == 20 and L == 0:                # also: shared memory held, nothing loaded
            c0 = Tab(region, 20, 0, 2, lanes, tab=tbig, load_lo=tbig.nent, trace=True, sample=sel); c1 = Tab(region, 20, 0, 2, lanes, tab=tbig, load_lo=tbig.nent)
            nc0 = 40000 + nl; c0.run(nc0); c1.run(nc0); bad, inf = verify(c0, c1, nc0, r2)
            if bad: log(f"FAIL geometry carve-only: {bad}"); raise SystemExit(1)
            nl += 2; addrs += inf["addresses_checked"]; del c0, c1
        etab, hsh, evn = (hb_big, 5, tbig.nent // 4) if ev == 1 else ((cp_big, 0, tbig.nent // 4) if ev == 2 else (None, 0, 0))
        nonce = 50000 + 31 * nl
        tr = Tab(region, mode, L, 2, lanes, tab=tab, ev=ev, ev_n=evn, etab=etab, hshift=hsh, trace=True, sample=sel); tr.run(nonce)
        ch = Tab(region, mode, L, 2, lanes, tab=tab, ev=ev, ev_n=evn, etab=etab, hshift=hsh); ch.run(nonce)
        bad, inf = verify(tr, ch, nonce, r2)
        if bad: log(f"FAIL geometry mode {mode} L={L} ev={ev}: {bad}"); raise SystemExit(1)
        nl += 2; addrs += inf["addresses_checked"]; lks += inf["lookups_checked"]
        log(f"geometry {lanes} lanes mode {mode} L={L} ev={ev}: {len(sel)} lanes replayed; {ch.info()}; stamps {ch.stamp_stats()}")
        del tr, ch
    torch.cuda.synchronize()
    if module_hash() != h0: log("BRINGUP ABORTED: source changed during the run"); raise SystemExit(1)
    log(f"check: {nl} launches verified, {addrs} addresses and {lks} lookups checked against the host replay, error flags 0")
    ledger_record()
    print("CHECK PASS", flush=True)

# --------------------------------------------------------------------------------------------------------- measure
def configs(step, T, nsm):
    # groups of configurations timed interleaved (one launch of each per round); every group starts with the baseline.
    # T: dict of tables / targets. Each config: name, mode, L, kwargs for Tab, and metadata for the summary
    base = dict(name="base", mode=2, L=0, kw={}, meta=dict(kind="base"))
    G = []
    if step == 13:
        g1 = [base, dict(name="ctrl_geom", mode=20, L=0, kw={}, meta=dict(kind="ctrl", size=0)),
              dict(name="ctrl_load200", mode=20, L=0, kw=dict(tab=T["sm"][200 * KiB]), meta=dict(kind="ctrl", size=200 * KiB))]
        for size in SM_SIZES:
            for L in (1, 2, 4, 8):
                for mode in SM_MODES:
                    g1.append(dict(name=f"sm{size // KiB}_L{L}_{'ac' if mode == 21 else 'dg'}", mode=mode, L=L,
                                   kw=dict(tab=T["sm"][size]), meta=dict(kind="sm", size=size, variant="ac" if mode == 21 else "dg")))
        for size in SM_SIZES:                    # decomposition: shared memory held but nothing loaded; loaded, no lookups
            tb = T["sm"][size]
            g1.append(dict(name=f"ctrl_carve{size // KiB}", mode=20, L=0, kw=dict(tab=tb, load_lo=tb.nent),
                           meta=dict(kind="ctrl", size=size)))
            if size != 200 * KiB:
                g1.append(dict(name=f"ctrl_load{size // KiB}", mode=20, L=0, kw=dict(tab=tb), meta=dict(kind="ctrl", size=size)))
        G.append(("step1", g1, None))
        g3 = [base]
        tb = T["sm"][200 * KiB]
        for L in (1, 4):
            for mode in SM_MODES:
                v = "ac" if mode == 21 else "dg"
                g3.append(dict(name=f"sm200_L{L}_{v}", mode=mode, L=L, kw=dict(tab=tb), meta=dict(kind="sm", size=200 * KiB, variant=v, f=0.0)))
                for ev in (1, 2):
                    for f in FS:
                        evn = int(round(f * tb.nent))
                        kw = dict(tab=tb, ev=ev, ev_n=evn, etab=T["hbm"] if ev == 1 else T["l2copy"], hshift=5 if ev == 1 else 0)
                        g3.append(dict(name=f"ev{ev}_f{f}_L{L}_{v}", mode=mode, L=L, kw=kw,
                                       meta=dict(kind="ev", target="HBM" if ev == 1 else "L2", f=f, f_exact=evn / tb.nent, size=200 * KiB, variant=v)))
        for ev in (1, 2):                        # realistic cheater: f = 1 and nothing loaded into shared memory
            for mode in SM_MODES:
                v = "ac" if mode == 21 else "dg"
                kw = dict(tab=tb, ev=ev, ev_n=tb.nent, load_lo=tb.nent, etab=T["hbm"] if ev == 1 else T["l2copy"], hshift=5 if ev == 1 else 0)
                g3.append(dict(name=f"ev{ev}_f1.0_L4_{v}_noload", mode=mode, L=4, kw=kw,
                               meta=dict(kind="ev_noload", target="HBM" if ev == 1 else "L2", f=1.0, f_exact=1.0, size=200 * KiB, variant=v)))
        G.append(("step3", g3, None))
    if step == 2:
        for size, tbl in T["gt"]:
            for pin in (False, True):
                g = [base]
                for L in (1, 2, 4):
                    for mode in GT_MODES:
                        v = "ac" if mode == 23 else "dg"
                        g.append(dict(name=f"gt{size}_L{L}_{v}_{'pin' if pin else 'nopin'}", mode=mode, L=L,
                                      kw=dict(tab=tbl, pin=pin, pin_bytes=min(tbl.nent * 8, T["wmax"]) if pin else 0),
                                      meta=dict(kind="gt", size=size, variant=v, pin=pin)))
                G.append((f"step2_{size}_{'pin' if pin else 'nopin'}", g, pin))
    return G

def measure(step):
    assert ledger_ok(), "cache_hard's current source has no sanitized bring-up pass"
    os.makedirs(OUT, exist_ok=True)
    info = gpu_info(); log(f"GPU before allocation: {json.dumps(info)}")
    e = ext(); dp = dev_props()
    t0 = time.time(); region = filler(REGION); nblk = region.numel() // BLK; r2 = region.view(torch.int32).view(nblk, 32)
    torch.cuda.synchronize(); log(f"region {REGION / GiB:.2f} GiB = {nblk} blocks of 128 B, filled in {time.time() - t0:.1f} s")
    nsm = dp["multiProcessorCount"]; lanes = 32 * nsm
    T = dict(wmax=dp["accessPolicyMaxWindowSize"])
    if step == 13:
        T["sm"] = {s: Tables(nsm, s // 8) for s in SM_SIZES}
        T["hbm"] = rand_i64(HBM_ENT, 11)
        T["l2copy"] = T["sm"][200 * KiB].t.clone()
        log("shared-memory tables (132 per size, sequential chains) filled and verified; HBM table 1 GiB; L2 copy 26 MB")
    if step == 2:
        pm = dp["persistingL2CacheMaxSize"] // 8 * 8
        sizes = [8 * MiB, 16 * MiB, 32 * MiB] + ([pm] if pm not in (8 * MiB, 16 * MiB, 32 * MiB) and pm > 0 else [])
        T["gt"] = []
        for s in sizes:
            t1 = time.time(); tb = Tables(1, s // 8)
            T["gt"].append((s, tb)); log(f"global table {s:,} B: one chain of {s // 8:,} entries, filled in {tb.fill_s:.2f} s, verified ({time.time() - t1:.1f} s)")
    tm = Timer(); rows, points = [], []
    nonce = [10 ** 7 * step]
    def fresh():
        nonce[0] += 1; return nonce[0]
    tag = f"{JOB}_step{step}"
    groups = configs(step, T, nsm)
    for vol in VOLS:
        S = steps_for(vol, lanes); V = lanes * S * B * BLK
        for gname, cf, pin in groups:
            e.reset_persist()
            lim = e.set_persist(dp["persistingL2CacheMaxSize"] if pin else 0)
            chs, ver = {}, {}
            for c in cf:
                chs[c["name"]] = Tab(region, c["mode"], c["L"], S, lanes, **c["kw"])
            for c in cf:                          # verification: trace launch + timed kernel, host replay
                nv = fresh(); sel = sample_lanes(lanes, seed=nv); t1 = time.time()
                tr = Tab(region, c["mode"], c["L"], S, lanes, trace=True, sample=sel, **c["kw"]); tr.run(nv); chs[c["name"]].run(nv)
                bad, inf = verify(tr, chs[c["name"]], nv, r2); del tr
                ver[c["name"]] = dict(ok=not bad, problems=bad, replay_s=round(time.time() - t1, 1), **inf)
                if bad: log(f"VERIFY FAIL {gname} {c['name']} V={V}: {bad}")
            torch.cuda.empty_cache()
            for c in cf: chs[c["name"]].run(fresh())         # warm-up (pinned tables: brought into L2 here)
            ts = {c["name"]: [] for c in cf}; lds = {c["name"]: [] for c in cf}
            for rep in range(REPS):
                for c in cf:
                    nn = fresh(); ch = chs[c["name"]]
                    tmain, thash = tm.once(ch, nn)
                    st = ch.stamp_stats()
                    ts[c["name"]].append((tmain, thash))
                    if st: lds[c["name"]].append(st)
                    rows.append(dict(step=step, group=gname, config=c["name"], mode=c["mode"], L=c["L"], vol_target=vol,
                                     volume_bytes=V, lanes=lanes, S=S, rep=rep, nonce=nn, time_main_us=round(tmain, 3),
                                     time_hash_us=round(thash, 3), time_total_us=round(tmain + thash, 3),
                                     load_ns_median=st["load_ns_median"] if st else "", load_ns_max=st["load_ns_max"] if st else "",
                                     load_span_ns=st["load_span_ns"] if st else "",
                                     load_cycles_median=st["load_cycles_median"] if st else ""))
            bmain = float(np.median([a for a, b in ts["base"]])); btot = float(np.median([a + b for a, b in ts["base"]]))
            for c in cf:
                nm = c["name"]; ch = chs[nm]; inf = ch.info()
                tmn = float(np.median([a for a, b in ts[nm]])); tt = float(np.median([a + b for a, b in ts[nm]]))
                thh = float(np.median([b for a, b in ts[nm]]))
                p = dict(step=step, group=gname, config=nm, mode=c["mode"], L=c["L"], vol_target=vol, volume_bytes=V,
                         lanes=lanes, S=S, blocks=lanes * S * B, lookups=lanes * S * B * c["L"] if c["mode"] != 2 else 0,
                         median_main_us=tmn, median_hash_us=thh, median_total_us=tt,
                         min_main_us=float(min(a for a, b in ts[nm])), max_main_us=float(max(a for a, b in ts[nm])),
                         x_base_total=tt / btot, x_base_main=tmn / bmain, base_total_us=btot, base_main_us=bmain,
                         err=ch.error(), verify=ver[nm], persist_limit=lim, **c["meta"], **inf)
                if lds[nm]:
                    p["load_ns_median"] = float(np.median([d["load_ns_median"] for d in lds[nm]]))
                    p["load_ns_max"] = float(np.median([d["load_ns_max"] for d in lds[nm]]))
                    p["load_span_ns"] = float(np.median([d["load_span_ns"] for d in lds[nm]]))
                    p["load_cycles_median"] = float(np.median([d["load_cycles_median"] for d in lds[nm]]))
                    p["smids_distinct"] = lds[nm][-1]["smids_distinct"]
                points.append(p)
                log(f"V={V / 1e9:.3f} GB {gname:22s} {nm:26s}: total {tt:9.2f} us = {tt / btot:.4f} x base (main {tmn:9.2f} = "
                    f"{tmn / bmain:.4f}); regs {inf['regs']} local {inf['local_bytes']} CTAs/SM {inf['ctas_per_sm']} "
                    f"thr {inf['threads']} smem {inf['smem_dyn']}" + (f"; load {p['load_ns_median'] / 1e3:.2f} us (max {p['load_ns_max'] / 1e3:.2f})" if 'load_ns_median' in p else "")
                    + f"; verify {'ok' if ver[nm]['ok'] else 'FAIL'} ({ver[nm]['lanes_replayed']} lanes); err {ch.error()}")
            del chs; torch.cuda.empty_cache()
            write_out(tag, info, dp, rows, points, step)
    e.reset_persist(); e.set_persist(0)
    write_out(tag, info, dp, rows, points, step, gpu_info())
    log(f"wrote {OUT}/{tag}.csv ({len(rows)} launches), .json")

def write_out(tag, info, dp, rows, points, step, info_after=None):
    summary = dict(job=JOB, step=step, gpu=info, gpu_after=info_after, device=dp, region_bytes=REGION, block_bytes=BLK,
                   reps=REPS, flush_bytes=FLUSH, cr_table_hash=module_hash(), source_tag=source_tag(), points=points,
                   all_verified=all(p["verify"]["ok"] for p in points), all_err_zero=all(p["err"] == 0 for p in points))
    json.dump(summary, open(f"{OUT}/{tag}.json", "w"), indent=1)
    keys_ = list(rows[0].keys()) if rows else []
    with open(f"{OUT}/{tag}.csv", "w") as f:
        f.write(",".join(keys_) + "\n")
        for r in rows: f.write(",".join(str(r[k]) for k in keys_) + "\n")

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    if cmd == "check": check()
    elif cmd == "measure":
        st = int(sys.argv[sys.argv.index("--step") + 1]) if "--step" in sys.argv else 13
        measure(st)
    else: raise SystemExit(f"unknown command {cmd}")

# verification_arena.py (cr_xva in the result rows): like-for-like comparison, shape A (verification-arena's probe
# chase) on one H100 (README.md). One job, all variants interleaved launch by launch:
#   A1  verification-arena's chase_honest (verification_arena_chase.cu = schemes/memory_link_exhaustion/gpu/cuda/chase.cu
#       at 9dfbc91, verbatim; it includes bfly.cuh = verification_arena_bfly.cuh) in its final configuration (K 4224
#       chains = 132 x 32, P 1200 rounds, 8 probes of 128 B, nb 11 blocks of 64 granules, VARENA_CHASE_MIX 1,
#       VARENA_CHASE_WIDE 1, 8 warps per block, nonce and answers in pinned host memory) over a 48,000 MiB region viewed
#       through their granule table (ch_granules_mix of the filler granules). KV table, tags and noise ring off: exactly
#       their chase_honest_launch arguments (ring_base 0, n_ring 1, gran_kv/kv_tab/kv_info null, nb_kv 1, info_off 0).
#   A2  lane_chain mode 1 (chain), S 1200, B 8, 4224 lanes (32 warps/SM): the same-shape read-only chain.
#   A3  lane_chain mode 15 (nomix_ii, TN 8), S 1200, B 8, 4224 lanes, main kernel + BLAKE3 response hash.
#   bulk  a plain streaming read of the same byte count (5,190,451,200 B).
# Timing as lane_chain: CUDA events, 256 MiB L2-evicting write before each timed launch, a fresh nonce per launch,
# power from the energy counter over a back-to-back window.
#
# Third-party code and provenance (github.com/sg-ai-safety-hub/verification-arena, commit
# 9dfbc91469c4c4e388fab4827f72da4813d04164, Apache License 2.0; see THIRD_PARTY.md):
#   - verification_arena_chase.cu, verification_arena_bfly.cuh: verbatim copies of
#     schemes/memory_link_exhaustion/gpu/cuda/{chase.cu,bfly.cuh}, with a 3-line provenance header added.
#   - ported to numpy here: mix64, ch_scale, ch_granules_mix, ch_geometry and ch_chain (with CH_MIX = 1, CH_WIDE = 1) of
#     schemes/memory_link_exhaustion/encodings/ref.py (mix64_int, mix64_np, ch_granules_mix, ch_geometry, chase_replay
#     below); chase_launch passes the same arguments as their chase_honest_launch (encgemm_torch.cu); the constants
#     K_CH, P_CH, NB_CH, WPB are their prover/verifier defaults; the build flags are their build.py's.
#   - everything else (the launchers, the bulk kernel, the timing and verification harness) is ours.
#
# From the repository root (PYTHONPATH=.; one H100 80GB, about 50 GB of HBM):
#   python memory_challenges/comparison/verification_arena.py check     bring-up: every kernel against the host replay
#   python memory_challenges/comparison/verification_arena.py measure   the interleaved measurement
# Outputs: results/<job>_xva.csv (one row per timed launch), .json (points), _probes.npz (offline check of two chains
# against verification-arena's own ref.py, reference_check.py).
import os, sys, json, time, glob, hashlib
HERE = os.path.dirname(os.path.abspath(__file__))
LC = os.path.join(os.path.dirname(HERE), "lane_chain")          # memory_challenges/lane_chain
RP = os.path.join(os.path.dirname(HERE), "read_physics")        # memory_challenges/read_physics (core_b3)
sys.path.insert(0, RP); sys.path.insert(0, LC); sys.path.insert(0, HERE)
import numpy as np
import torch
import lane_chain as CC               # cr_chain in the rows (measured 5f6bbcf5343c): Chain, verify, verify_top, Timer, gpu_info, power

MOD = "verification_arena"
BUILD = f"{HERE}/build/{MOD}"
CHASE = f"{HERE}/verification_arena_chase.cu"
BFLY = f"{HERE}/verification_arena_bfly.cuh"
OUT = f"{HERE}/results"
JOB = os.environ.get("SLURM_JOB_ID", "local")
MiB, GiB = 2 ** 20, 2 ** 30
M64, M32 = (1 << 64) - 1, (1 << 32) - 1
REGION = 48000 * MiB
GRAN = 64 * MiB                       # chase.cu: 2^19 chunks of 128 B per granule
K_CH, P_CH, NB_CH, WPB = 4224, 1200, 11, 8   # prover.py: chase_K 132 * 32, verifier --mchase-p 1200, chase_blocks 11, VARENA_CHASE_WPB 8
S_A, B_A, LANES = 1200, 8, 4224
VBYTES = LANES * S_A * B_A * 128      # 5,190,451,200 B per answer, every variant
REPS = 21
NSLOT = 256                           # pinned nonce slots (ring; never reused while a launch may still read it)

def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)

# ------------------------------------------------------------------------------------------------ extension
CPP = r"""
#include <vector>
void chase_launch(int64_t gran, int64_t tb, int64_t nb, int64_t nonce_dev, int64_t K, int64_t P, int64_t out_dev, int64_t wpb);
int64_t host_dev_ptr(int64_t p);
void bulk_launch(int64_t p, int64_t n16, int64_t out, int64_t grid);
std::vector<int64_t> kinfo(int64_t which, int64_t threads);
"""

def cuda_src():
    return r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <vector>
#include "%s"
// plain streaming read: every 16-B word of [p, p + 16 n16) once, sum of its four u32 (kept, so the loads are live)
__global__ void __launch_bounds__(256) xva_bulk(const uint4* __restrict__ p, unsigned long long n16, unsigned long long* __restrict__ out) {
  unsigned long long acc = 0;
  const unsigned long long st = (unsigned long long)gridDim.x * blockDim.x;
  unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  for (; i + 3 * st < n16; i += 4 * st) {
    const uint4 a = __ldcs(p + i), b = __ldcs(p + i + st), c = __ldcs(p + i + 2 * st), d = __ldcs(p + i + 3 * st);
    acc += (unsigned long long)a.x + a.y + a.z + a.w + b.x + b.y + b.z + b.w;
    acc += (unsigned long long)c.x + c.y + c.z + c.w + d.x + d.y + d.z + d.w;
  }
  for (; i < n16; i += st) { const uint4 a = __ldcs(p + i); acc += (unsigned long long)a.x + a.y + a.z + a.w; }
  for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
  if ((threadIdx.x & 31) == 0) atomicAdd(out, acc);
}
// verification-arena's chase_honest_launch (encgemm_torch.cu), with the pointers from the host: the same arguments
void chase_launch(int64_t gran, int64_t tb, int64_t nb, int64_t nonce_dev, int64_t K, int64_t P, int64_t out_dev, int64_t wpb) {
  TORCH_CHECK(nb >= 1 && nb <= chase::MAX_BLOCKS && nb <= tb && K >= 1 && K < (1 << 26) && P >= 1 && P < (1 << 30)
              && wpb >= 1 && wpb <= 32 && gran %% 16 == 0 && out_dev %% 8 == 0 && nonce_dev %% 8 == 0, "cr_xva: chase arguments");
  const int grid = (int)((K + wpb - 1) / wpb);
  chase::chase_honest<<<grid, 32 * (int)wpb, 0, at::cuda::getCurrentCUDAStream()>>>(
      (const uint64_t*)gran, (int)tb, (int)nb, (const uint32_t*)nonce_dev, (int)K, (int)P, (uint64_t*)out_dev,
      0ull, 1, nullptr, nullptr, 1, nullptr, 0);
}
int64_t host_dev_ptr(int64_t p) {
  void* d = nullptr;
  TORCH_CHECK(cudaHostGetDevicePointer(&d, (void*)p, 0) == cudaSuccess, "cr_xva: not a mapped pinned host pointer");
  return (int64_t)d;
}
void bulk_launch(int64_t p, int64_t n16, int64_t out, int64_t grid) {
  TORCH_CHECK(p %% 16 == 0 && out %% 8 == 0 && n16 >= 1 && grid >= 1 && grid < (1 << 20), "cr_xva: bulk arguments");
  xva_bulk<<<(int)grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>((const uint4*)p, (unsigned long long)n16, (unsigned long long*)out);
}
std::vector<int64_t> kinfo(int64_t which, int64_t threads) {   // registers, local bytes, static smem, CTAs per SM
  const void* f = which == 0 ? (const void*)chase::chase_honest : (const void*)xva_bulk;
  cudaFuncAttributes a; cudaFuncGetAttributes(&a, f);
  int nb = 0; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, f, (int)threads, 0);
  return {a.numRegs, (int64_t)a.localSizeBytes, (int64_t)a.sharedSizeBytes, nb};
}
""" % CHASE

def source_tag():
    return hashlib.sha1((CPP + cuda_src() + open(CHASE).read() + open(BFLY).read()).encode()).hexdigest()[:10]

_ext = None
def ext():
    global _ext
    if _ext is None:
        from torch.utils.cpp_extension import load_inline
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
        tag = source_tag(); bdir = f"{BUILD}/{tag}"; inc = f"{bdir}/inc"; os.makedirs(inc, exist_ok=True)
        # chase.cu includes "bfly.cuh": the hashed copy, written under its include name into the build folder
        with open(f"{inc}/bfly.cuh", "w") as f: f.write(open(BFLY).read())
        t0 = time.time()
        _ext = load_inline(name=f"{MOD}_ext_{tag}", cpp_sources=CPP, cuda_sources=cuda_src(),
                           functions=["chase_launch", "host_dev_ptr", "bulk_launch", "kinfo"],
                           extra_include_paths=[inc], extra_cuda_cflags=["-O3", "-lineinfo", "-DVARENA_CHASE_MIX=1",
                                                                          "-DVARENA_CHASE_WIDE=1"],   # as their build.py
                           build_directory=bdir, verbose=False)
        log(f"extension {tag} ready ({time.time() - t0:.0f} s)")
    return _ext

# ------------------------------------------------------------------------------- verification-arena reference (port)
# encodings/ref.py at 9dfbc91: mix64 (splitmix64 finaliser), ch_scale, ch_granules_mix, ch_geometry, ch_chain with
# CH_MIX = 1, CH_WIDE = 1; vectorised over chains. reference_check.py checks this port against ref.py itself.
CH_GOLD, CH_MULC = 0x9E3779B97F4A7C15, 0xD1B54A32D192ED03
CH_GRAN_PAGES, CH_GRAN_PER_BLOCK, CH_MIX_SEED = 1024, 64, 0x6D69786368617365
U64 = np.uint64
LW = np.array([(31 ** bin(l).count("1")) & M64 for l in range(32)], dtype=np.uint64)

def mix64_int(z):
    z &= M64; z ^= z >> 30; z = (z * 0xBF58476D1CE4E5B9) & M64; z ^= z >> 27; z = (z * 0x94D049BB133111EB) & M64
    return z ^ (z >> 31)

def mix64_np(z):
    z = np.array(z, dtype=np.uint64, copy=True)
    with np.errstate(over="ignore"):
        z ^= z >> U64(30); z *= U64(0xBF58476D1CE4E5B9); z ^= z >> U64(27); z *= U64(0x94D049BB133111EB); z ^= z >> U64(31)
    return z

def ch_granules_mix(nW, nK, nF):
    g = [j * CH_GRAN_PAGES for j in range(nW // CH_GRAN_PAGES)] + \
        [nW + j * CH_GRAN_PAGES for j in range(nK // CH_GRAN_PAGES)] + \
        [nW + nK + j * CH_GRAN_PAGES for j in range(nF // CH_GRAN_PAGES)]
    perm = np.random.default_rng(CH_MIX_SEED).permutation(len(g))
    g = [g[i] for i in perm]
    n = -(-len(g) // CH_GRAN_PER_BLOCK) * CH_GRAN_PER_BLOCK
    return [g[j % len(g)] for j in range(n)]

def ch_geometry(nonce32, tb, nb):
    n64 = mix64_int(nonce32 & M32)
    return n64, (mix64_int(n64) % (tb - nb + 1)) * CH_GRAN_PER_BLOCK, nb << 25

def chase_replay(gather, gran_page, tb, nb, nonce32, chains, P, keep=False):
    # gather(chunk index array (n,) int64) -> uint32 (n, 32): the 128-B chunk at region byte offset 128 * index.
    # Returns the chain states (uint64) and, with keep, every probe's chunk index and words.
    n64, b0, nch = ch_geometry(nonce32, tb, nb)
    gp = np.asarray(gran_page, dtype=np.uint64)
    ch = np.asarray(chains, dtype=np.uint64); nc = ch.size
    with np.errstate(over="ignore"):
        s = mix64_np(U64(n64) ^ mix64_np((ch + U64(1)) * U64(CH_GOLD)))
        lanes = np.arange(32, dtype=np.uint64); kk = np.arange(8, dtype=np.uint64)
        idx_all = np.zeros((nc, P, 8), np.int64) if keep else None
        w_all = np.zeros((nc, P, 8, 32), np.uint32) if keep else None
        for r in range(P):
            h = mix64_np(s[:, None] ^ ((U64(r * 8 + 1) + kk)[None, :] * U64(CH_GOLD)))
            lo = ((h & U64(M32)) * U64(nch)) >> U64(32)
            g = ((h >> U64(32)) * U64(nch) + lo) >> U64(32)                                 # ch_scale, < nch
            assert int(g.max()) < nch
            cidx = gp[(b0 + (g >> U64(19))).astype(np.int64)] * U64(512) + (g & U64(0x7FFFF))   # page * 512 + chunk in page
            w = gather(cidx.astype(np.int64).ravel()).reshape(nc, 8, 32)
            if keep: idx_all[:, r] = cidx.astype(np.int64); w_all[:, r] = w
            t = s[:, None] + lanes[None, :]
            for c in range(8):
                t ^= w[:, c, :].astype(np.uint64)
                t = ((t << U64(23)) | (t >> U64(41))) * U64(CH_MULC)
            s = (t * LW[None, :]).sum(axis=1, dtype=np.uint64) ^ U64((r * CH_GOLD) & M64)
    return s, idx_all, w_all

# ---------------------------------------------------------------------------------------------- launchers
class Chase:
    # A1: chase_honest over the region through the granule table; nonce slots and answers in pinned host memory
    def __init__(self, region, K=K_CH, P=P_CH, nb=NB_CH, wpb=WPB):
        assert region.is_cuda and region.dtype == torch.uint8 and region.dim() == 1 and region.is_contiguous()
        assert region.data_ptr() % 128 == 0 and region.numel() % GRAN == 0
        ngr = region.numel() // GRAN
        self.gran_page = ch_granules_mix(0, 0, ngr * CH_GRAN_PAGES)        # filler granules only (no W, no KV)
        self.tb = len(self.gran_page) // CH_GRAN_PER_BLOCK
        assert len(self.gran_page) == self.tb * CH_GRAN_PER_BLOCK and 1 <= nb <= min(16, self.tb)
        assert all(0 <= p and (p // CH_GRAN_PAGES + 1) * GRAN <= region.numel() for p in self.gran_page)
        base = region.data_ptr()
        self.gran = torch.tensor([base + p * 65536 for p in self.gran_page], dtype=torch.int64, device=region.device)
        assert self.gran.data_ptr() % 16 == 0 and self.gran.numel() == self.tb * 64
        assert 1 <= K < 2 ** 26 and 1 <= P < 2 ** 30 and wpb == 8
        self.region, self.K, self.P, self.nb, self.wpb = region, K, P, nb, wpb
        self.nonce_h = torch.zeros(2 * NSLOT, dtype=torch.int32).pin_memory()     # {nonce, head} per slot (head unused)
        self.out_h = torch.zeros(K, dtype=torch.int64).pin_memory()                # ChaseGraph.host: answers to pinned host
        e = ext()
        self.nonce_d = e.host_dev_ptr(self.nonce_h.data_ptr()); self.out_d = e.host_dev_ptr(self.out_h.data_ptr())
        assert self.nonce_d % 8 == 0 and self.out_d % 8 == 0
        self.slot = 0
        r2 = region.view(torch.int32).view(-1, 32)
        self.gather = lambda idx: r2[torch.from_numpy(idx).to(region.device)].cpu().numpy().view(np.uint32)

    def prep(self, nonce):
        self.slot = (self.slot + 1) % NSLOT
        v = nonce & M32
        self.nonce_h[2 * self.slot] = v - (1 << 32) if v >= (1 << 31) else v          # the u32 nonce word, as int32
        self.cur = nonce & M32

    def go(self):
        ext().chase_launch(self.gran.data_ptr(), self.tb, self.nb, self.nonce_d + 8 * self.slot, self.K, self.P,
                           self.out_d, self.wpb)

    def launch(self, nonce):                     # power window: back-to-back (slots never reused within 64 launches)
        self.prep(nonce); self.go()

    def launch_hash(self): pass

    def outputs(self):
        return self.out_h.numpy().view(np.uint64).copy()

    def info(self):
        regs, local, smem, nb = ext().kinfo(0, 32 * self.wpb)
        grid = -(-self.K // self.wpb); nsm = torch.cuda.get_device_properties(0).multi_processor_count
        return dict(regs=regs, local_bytes=local, smem=smem, ctas_per_sm=nb, grid=grid, threads=32 * self.wpb,
                    coresident=grid <= nb * nsm, total_blocks=self.tb, nb=self.nb, granules=len(set(self.gran_page)))

class Bulk:
    # plain streaming read of V bytes from a nonce-chosen 4 KiB-aligned offset of the region
    def __init__(self, region, V, grid=None):
        assert V % 16 == 0 and 0 < V <= region.numel() and region.data_ptr() % 16 == 0
        self.region, self.V = region, V
        self.grid = grid or 8 * torch.cuda.get_device_properties(0).multi_processor_count
        self.acc = torch.zeros(1, dtype=torch.int64, device=region.device)
        self.off = 0

    def offset(self, nonce):
        span = (self.region.numel() - self.V) // 4096
        return (mix64_int(nonce) % (span + 1)) * 4096

    def prep(self, nonce):
        self.off = self.offset(nonce)
        assert self.off % 16 == 0 and self.off + self.V <= self.region.numel()
        self.acc.zero_()

    def go(self):
        ext().bulk_launch(self.region.data_ptr() + self.off, self.V // 16, self.acc.data_ptr(), self.grid)

    def launch(self, nonce):
        self.prep(nonce); self.go()

    def launch_hash(self): pass

    def ref(self):                               # sum of the u32 words of the range, in chunks (exact in int64)
        tot = 0
        for a in range(self.off, self.off + self.V, 256 * MiB):
            b = min(self.off + self.V, a + 256 * MiB)
            tot += int((self.region[a:b].view(torch.int32).to(torch.int64) & M32).sum().item())
        return tot & M64

    def info(self):
        regs, local, smem, nb = ext().kinfo(1, 256)
        return dict(regs=regs, local_bytes=local, smem=smem, ctas_per_sm=nb, grid=self.grid, threads=256)

class CCv:
    # a lane_chain Chain as a variant (prep = nothing; go = main kernel; the response hash separately)
    def __init__(self, ch): self.ch = ch
    def prep(self, nonce): self.cur = nonce
    def go(self): self.ch.launch(self.cur)
    def launch(self, nonce): self.ch.launch(nonce)
    def launch_hash(self): self.ch.launch_hash()
    def info(self): return self.ch.info()

def once(tm, v, nonce):
    # lane_chain's Timer.once with a host-side prep step first (pinned nonce slot, bulk offset), outside the window
    v.prep(nonce)
    tm.flush.add_(1)                             # evicts L2 (256 MiB written) before the timed launch
    e0, e1, e2 = tm.e
    e0.record(); v.go(); e1.record(); v.launch_hash(); e2.record(); torch.cuda.synchronize()
    return e0.elapsed_time(e1) * 1e3, e1.elapsed_time(e2) * 1e3

# ------------------------------------------------------------------------------------------ verification
def verify_chase(c, nonce, sel, keep_n=0):
    # c ran with this nonce: replay the selected chains on the host (every probe address and word through the port of
    # ref.ch_chain) and compare the chain states; keep_n chains' probes are kept for the offline ref.py check
    out = c.outputs()
    t0 = time.time()
    s, idx, w = chase_replay(c.gather, c.gran_page, c.tb, c.nb, nonce, sel, c.P, keep=keep_n > 0)
    ok = bool(np.array_equal(out[np.asarray(sel)], s))
    keep = None
    if keep_n:
        keep = dict(chains=np.asarray(sel[:keep_n]), idx=idx[:keep_n], words=w[:keep_n], gpu=out[np.asarray(sel[:keep_n])])
    return ok, dict(chains_replayed=int(len(sel)), probes_checked=int(len(sel) * c.P * 8), replay_s=round(time.time() - t0, 1)), keep

def verify_cc(region, r2, m, nonce, ch, S, lanes):
    # lane_chain's own verification: a trace launch with the same nonce, the sampled lanes replayed on the host
    sel = CC.sample_lanes(lanes, seed=nonce % 100000)
    if m in CC.TOP_MODES:
        tr = CC.Chain(region, m, B_A, S, lanes, 4, trace=True, tn=8, sample=sel); tr.run(nonce); ch.run(nonce)
        bad, inf = CC.verify_top(tr, ch, nonce, r2)
    else:
        tr = CC.Chain(region, m, B_A, S, lanes, 4, trace=True); tr.run(nonce); ch.run(nonce)
        bad, na = CC.verify(tr, nonce, sel, r2, trace=tr.traces()); bad2, _ = CC.verify(ch, nonce, sel, r2); bad += bad2
        inf = dict(lanes_replayed=int(sel.size), addresses_checked=int(na))
    del tr
    o1 = ch.outputs(); ch.run(nonce); o2 = ch.outputs()
    if not (np.array_equal(o1[0], o2[0]) and (o1[1] is None or np.array_equal(o1[1], o2[1])) and o1[2] == o2[2]):
        bad.append("repeated launch differs")
    return bad, inf

# ------------------------------------------------------------------------------------------ recorded hashes
def _sha256_files(files):
    hs = hashlib.sha256()
    for f in sorted(files, key=lambda p: os.path.basename(p).encode()):
        with open(f, "rb") as fh: hs.update(fh.read())
    return hs.hexdigest()

def module_hash():
    # sha256 of this module's sources (recorded in the rows; the rows in git hold the hash of the measured cr_xva files)
    return _sha256_files([f"{HERE}/{MOD}.py", CHASE, BFLY])

# --------------------------------------------------------------------------------------------------- check
def check():
    h0 = module_hash(); san = os.environ.get("HK_SANITIZE") == "1"
    log(f"BRINGUP {MOD} hash {h0[:12]} (source tag {source_tag()}), lane_chain {CC.module_hash()[:12]}, sanitizer pass: {san}")
    e = ext(); n = 0
    # the measurement's region: 48,000 MiB of finite-E4M3 filler = 750 granules -> table of 768 entries (12 blocks of
    # 64), byte offsets far past 2^32; nb 1, 2 and the timed 11
    region = CC.filler(REGION, e4m3=True); nblk = region.numel() // 128; r2 = region.view(torch.int32).view(nblk, 32)
    log(f"check region {region.numel() / MiB:.0f} MiB, {nblk} chunks")
    # bulk read: small and odd sizes, offsets, against the host sum
    for V in (16, 4096, 4096 + 48, 64 * MiB, 64 * MiB + 16, 300 * MiB, VBYTES):
        b = Bulk(region, V)
        for nonce in (5, 99):
            b.prep(nonce); b.go(); torch.cuda.synchronize()
            got, ref = int(b.acc.item()) & M64, b.ref()
            if got != ref: log(f"FAIL bulk V={V} nonce={nonce}: {got} != {ref}"); raise SystemExit(1)
            n += 1
    log(f"bulk read equals the host sum on {n} ranges ({b.info()})")
    # chase_honest: small K (every chain replayed) and the timing geometry K 4224 (sampled chains), nb 1 and 2
    for nb in (1, 2, NB_CH):
        for K, P in ((1, 3), (13, 37), (40, 8), (K_CH, 4), (K_CH, 16)):
            c = Chase(region, K=K, P=P, nb=nb)
            for nonce in (7 + n, 0xFFFFFFF0 - n):
                c.prep(nonce); c.go(); torch.cuda.synchronize()
                sel = np.arange(K) if K <= 64 else CC.sample_lanes(K, seed=n)
                ok, inf, _ = verify_chase(c, nonce, sel)
                o1 = c.outputs(); c.prep(nonce); c.go(); torch.cuda.synchronize()
                same = np.array_equal(o1, c.outputs())
                if not (ok and same):
                    log(f"FAIL chase nb={nb} K={K} P={P} nonce={nonce}: replay {ok} repeat {same}"); raise SystemExit(1)
                n += 1
            log(f"chase nb={nb} K={K} P={P}: {len(sel)} chains replayed, states equal; {c.info()}")
            del c
    # the lane_chain configurations this module times (mode 1 and mode 15 at 4224 lanes, B 8), at small S
    for m, S in ((1, 4), (1, 12), (15, 4), (15, 12)):
        ch = CC.Chain(region, m, B_A, S, LANES, 4, tn=8)
        bad, inf = verify_cc(region, r2, m, 70000 + n, ch, S, LANES)
        if bad: log(f"FAIL lane_chain mode {m} S={S}: {bad}"); raise SystemExit(1)
        log(f"lane_chain mode {m} S={S} 4224 lanes: verified {inf}; {ch.info()}"); n += 1
        del ch
    torch.cuda.synchronize()
    if module_hash() != h0: log("BRINGUP ABORTED: source changed during the run"); raise SystemExit(1)
    log(f"check: {n} launches verified")
    print("CHECK PASS", flush=True)

# ------------------------------------------------------------------------------------------------- measure
def measure(power=True):
    os.makedirs(OUT, exist_ok=True)
    info = CC.gpu_info(); log(f"GPU before allocation (idle check): {json.dumps(info)}")
    ext(); CC.ext()
    t0 = time.time()
    region = CC.filler(REGION, e4m3=True); nblk = region.numel() // 128; r2 = region.view(torch.int32).view(nblk, 32)
    rsum = int(region.view(torch.int64).sum().item()) & M64
    torch.cuda.synchronize(); log(f"region {REGION / GiB:.2f} GiB of finite E4M3 codes in {time.time() - t0:.1f} s, int64 sum {rsum:#018x}")
    V = {"A1_chase": Chase(region), "A2_chain": CCv(CC.Chain(region, 1, B_A, S_A, LANES, 4)),
         "A3_nomix": CCv(CC.Chain(region, 15, B_A, S_A, LANES, 4, tn=8)), "bulk": Bulk(region, VBYTES)}
    order = ["A2_chain", "A1_chase", "A3_nomix", "bulk"]
    rng = np.random.default_rng(20261206)
    def fresh(): return int(rng.integers(1, 2 ** 32 - 1))
    ver, keep = {}, {}
    # verification launches (each with its own fresh nonce) before the timed interleave
    for name in order:
        v = V[name]; nv = fresh(); t1 = time.time()
        if name == "A1_chase":
            v.prep(nv); v.go(); torch.cuda.synchronize()
            sel = CC.sample_lanes(K_CH, seed=1)
            ok, inf, kp = verify_chase(v, nv, sel, keep_n=2)
            o1 = v.outputs(); v.prep(nv); v.go(); torch.cuda.synchronize(); same = bool(np.array_equal(o1, v.outputs()))
            bad = ([] if ok else ["chain states"]) + ([] if same else ["repeated launch differs"])
            keep = dict(nonce=nv, gran_page=np.asarray(v.gran_page, np.int64), tb=v.tb, nb=v.nb, P=v.P, **kp)
        elif name == "bulk":
            v.prep(nv); v.go(); torch.cuda.synchronize()
            got, ref = int(v.acc.item()) & M64, v.ref()
            bad = [] if got == ref else [f"bulk sum {got} != {ref}"]; inf = dict(offset=v.off)
        else:
            m = 1 if name == "A2_chain" else 15
            bad, inf = verify_cc(region, r2, m, nv, v.ch, S_A, LANES)
        ver[name] = dict(ok=not bad, problems=bad, nonce=nv, s=round(time.time() - t1, 1), **inf)
        log(f"verify {name}: {'ok' if not bad else 'FAIL ' + str(bad)} {inf}")
    torch.cuda.empty_cache()
    tm = CC.Timer(); rows = []; ts = {k: [] for k in order}; nonces = {k: [] for k in order}
    for name in order: once(tm, V[name], fresh())                  # warm-up
    for rep in range(REPS):                                          # interleaved: A2, A1, A3, bulk, A2, ...
        for name in order:
            nn = fresh(); a, b = once(tm, V[name], nn); ts[name].append((a, b)); nonces[name].append(nn)
            rows.append(dict(job=JOB, shape="A", variant=name, rep=rep, nonce=nn, bytes=VBYTES, time_main_us=round(a, 3),
                             time_hash_us=round(b, 3), time_total_us=round(a + b, 3)))
    # the last timed A1 answer replayed too (sampled chains), so a timed nonce is verified, not only the first one
    nl = nonces["A1_chase"][-1]; ok_last, inf_last, _ = verify_chase(V["A1_chase"], nl, CC.sample_lanes(K_CH, seed=2))
    ver["A1_chase"]["last_timed"] = dict(ok=ok_last, nonce=nl, **inf_last)
    if not ok_last: ver["A1_chase"]["ok"] = False; ver["A1_chase"]["problems"].append("last timed answer")
    log(f"verify A1_chase last timed answer: {'ok' if ok_last else 'FAIL'} {inf_last}")
    med = {k: float(np.median([a + b for a, b in ts[k]])) for k in order}
    ref_ro, ref_bulk = float(np.median([a for a, b in ts["A2_chain"]])), med["bulk"]
    points = []
    for i, name in enumerate(order):
        v = V[name]; mm = float(np.median([a for a, b in ts[name]])); mh = float(np.median([b for a, b in ts[name]]))
        mt = med[name]
        p = dict(shape="A", variant=name, bytes=VBYTES, reps=REPS, median_main_us=mm, median_hash_us=mh, median_total_us=mt,
                 min_total_us=float(min(a + b for a, b in ts[name])), max_total_us=float(max(a + b for a, b in ts[name])),
                 tbps_total=VBYTES / mt / 1e6, x_readonly=mt / ref_ro, x_bulk=mt / ref_bulk, main_x_readonly=mm / ref_ro,
                 verify=ver[name], info=v.info(), timed_nonces=nonces[name])
        if power: p["power"] = CC.power_window(v, 30_000_000 + 1_000_000 * i, mt)
        points.append(p)
        log(f"A {name:9s}: total {mt:9.2f} us (main {mm:9.2f}, hash {mh:6.2f}) = {VBYTES / mt / 1e6:.3f} TB/s, "
            f"{mt / ref_ro:.3f} x read-only chain, {mt / ref_bulk:.3f} x bulk; verify {'ok' if ver[name]['ok'] else 'FAIL'}"
            + (f"; power {p['power'].get('power_w_energy')} W {p['power'].get('clock_mhz_median')} MHz" if 'power' in p else ""))
    tag = f"{JOB}_xva"
    np.savez(f"{OUT}/{tag}_probes.npz", **{k: np.asarray(v) for k, v in keep.items()})
    summary = dict(job=JOB, module=MOD, module_hash=module_hash(), source_tag=source_tag(), cr_chain_hash=CC.module_hash(),
                   gpu=info, gpu_after=CC.gpu_info(), region="48,000 MiB finite E4M3 (cr_chain filler seed)",
                   region_int64_sum=f"{rsum:#018x}", reps=REPS, flush_bytes=CC.FLUSH, points=points,
                   all_verified=all(p["verify"]["ok"] for p in points))
    json.dump(summary, open(f"{OUT}/{tag}.json", "w"), indent=1)
    keys_ = list(rows[0].keys())
    with open(f"{OUT}/{tag}.csv", "w") as f:
        f.write(",".join(keys_) + "\n")
        for r in rows: f.write(",".join(str(r[k]) for k in keys_) + "\n")
    log(f"wrote {OUT}/{tag}.json/.csv/_probes.npz ({len(rows)} timed launches); all verified: {summary['all_verified']}")

if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "check": check()
    elif args and args[0] == "measure": measure(power="--no-power" not in args)
    else: print("usage: verification_arena.py check|measure [--no-power]"); sys.exit(2)

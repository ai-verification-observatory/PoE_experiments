# amodo_accounting.py (cr_xam in the result rows): like-for-like comparison, shape B (Amodo Memory-Accounting's static
# chain) on one H100 (README.md). One job, all variants interleaved launch by launch:
#   B1  Amodo's honest static chain (amodo_posm.cu + amodo_posm_core.h + amodo_codec89.h + amodo_field89.h =
#       memory_accounting/kernels/{posm.cu,posm_core.h,codec89.h,field89.h} at c2c06a2, verbatim), built as
#       core/backend.py builds it (load_inline, "#include <torch/extension.h>" prepended, -O3 -DPOSM_VDE_BITS=89
#       -DPOSM_GROUP64=0 -DPOSM_PACKED128=1 = POSM_VDE_BITS=89 POSM_VDE_TWEAK=element POSM_VDE_LAYOUT=packed128) and
#       driven as prover/strategies.py DeviceProver drives it: chain_multi, tensor path, graph=True, groups = 2 x SMs,
#       256 threads, per_link_prep off (x = 0); experiment shape B = 1 MiB, n = 128 links, k = 1024, r = 2048, g = 1;
#       mode 0 (honest), enc 1 (VDE), img 1 (the prover images every 32-byte group, BLAKE3), contiguous array
#       (no segment table) over the 48,000 MiB region (48,000 blocks).
#   B2  the read-only floor of the same shape: 128 dependent 1 MiB block reads, a keyed hash of the whole block picks
#       the next block (readonly_floor_kernels.cuh): graph of read + finish kernels per link, graph of one fused kernel
#       per link, persistent cooperative kernel with a grid-wide sync per link; two launch geometries each.
#   B3  lane_chain mode 15 (nomix_ii, TN 8), B 8, 4224 lanes, S 32 (138,412,032 B, the closest S to 128 MiB: S must be
#       a multiple of 4), main kernel + BLAKE3 response hash; plus lane_chain mode 1 (chain) at the same S as the
#       read-only chain of that structure (an addition to the planned grid).
#   bulk  plain streaming reads of 134,217,728 B and 138,412,032 B.
# Timing as lane_chain: CUDA events, 256 MiB L2-evicting write before each timed launch, a fresh nonce per launch,
# power from the energy counter over a back-to-back window.
#
# Third-party code and provenance (github.com/Amodo-Design/Memory-Accounting, commit
# c2c06a22871be4ae1529a4f13e830b4b58b05e3a; the repository has no licence file; see THIRD_PARTY.md):
#   - amodo_posm.cu, amodo_posm_core.h, amodo_codec89.h, amodo_field89.h: verbatim copies of
#     memory_accounting/kernels/{posm.cu,posm_core.h,codec89.h,field89.h}, with a 3-line provenance header added.
#   - ported to numpy here from memory_accounting/core/reference.py and core/params.py: splitmix64, siphash24_128 (with
#     _rotl, _sipround), red61, chain_polyk, chain_mixkey, chain_foldk, matrix, image_group (with IMG_KEY), entry and
#     chain for r > 0 (class Ref), Keys.deterministic (keys_deterministic), pack_params with P_FIELDS. The posm build
#     (POSM_CPP, posm_src, flags) follows core/backend.py, the Posm launcher follows prover/strategies.py's DeviceProver,
#     and Posm.info reproduces posm.cu's tc_pick.
#   - ours: readonly_floor_kernels.cuh (B2 and bulk), the B2 and Bulk launchers, the timing and verification harness.
#
# From the repository root (PYTHONPATH=.; one H100 80GB, about 50 GB of HBM):
#   python memory_challenges/comparison/amodo_accounting.py check     bring-up: every kernel against the host replays
#   python memory_challenges/comparison/amodo_accounting.py measure   the interleaved measurement
# Outputs: results/<job>_xam.csv (one row per timed launch), .json (points).
import os, sys, json, time, glob, hashlib
HERE = os.path.dirname(os.path.abspath(__file__))
LC = os.path.join(os.path.dirname(HERE), "lane_chain")          # memory_challenges/lane_chain
RP = os.path.join(os.path.dirname(HERE), "read_physics")        # memory_challenges/read_physics (core_b3)
sys.path.insert(0, RP); sys.path.insert(0, LC); sys.path.insert(0, HERE)
import numpy as np
import torch
import lane_chain as CC               # cr_chain in the rows (measured 5f6bbcf5343c): Chain, verify, verify_top, Timer, gpu_info, power
import core_b3                        # numpy BLAKE3 compression (checked against the official vectors)

MOD = "amodo_accounting"
BUILD = f"{HERE}/build/{MOD}"
POSM = f"{HERE}/amodo_posm.cu"
HDRS = {"posm_core.h": f"{HERE}/amodo_posm_core.h", "codec89.h": f"{HERE}/amodo_codec89.h", "field89.h": f"{HERE}/amodo_field89.h"}
KERN = f"{HERE}/readonly_floor_kernels.cuh"
OUT = f"{HERE}/results"
JOB = os.environ.get("SLURM_JOB_ID", "local")
MiB, GiB = 2 ** 20, 2 ** 30
M64, M32 = (1 << 64) - 1, (1 << 32) - 1
PM61 = (1 << 61) - 1
REGION = 48000 * MiB
BLOCK, NLINK, KK, RR, GG = MiB, 128, 1024, 2048, 1        # experiments/2026-11-24-256: B 1M, 128 links; k, r: verifier defaults
S_B, B_B, LANES = 32, 8, 4224
V_AM = NLINK * BLOCK                                      # 134,217,728 B
V_B3 = LANES * S_B * B_B * 128                            # 138,412,032 B
REPS = 21
NSLOT = 256
POSM_FLAGS = ["-DPOSM_VDE_BITS=89", "-DPOSM_GROUP64=0", "-DPOSM_PACKED128=1"]
B2_CFG = {"B2_graph2_256x256": ("graph2", 256, 256), "B2_graph2_128x512": ("graph2", 128, 512),
          "B2_graph1_256x256": ("graph1", 256, 256), "B2_graph1_128x512": ("graph1", 128, 512),
          "B2_persist_264x256": ("persist", 264, 256), "B2_persist_132x512": ("persist", 132, 512)}

def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)

# ------------------------------------------------------------------------------------------------ extensions
POSM_CPP = ("#include <torch/extension.h>\n"
            "void chain_multi(torch::Tensor mem, torch::Tensor canon, torch::Tensor out, torch::Tensor prm, torch::Tensor state, "
            "torch::Tensor partials, torch::Tensor pw, torch::Tensor mbuf, torch::Tensor ablk, int64_t groups, int64_t threads, "
            "int64_t n, int64_t k, int64_t r, int64_t be, int64_t g, bool per_link_prep, bool tensor, bool graph);\n")

def posm_src():                       # backend.py: cu = "#include <torch/extension.h>\n" + posm.cu
    return "#include <torch/extension.h>\n" + open(POSM).read()

X_CPP = r"""
#include <vector>
void b2_init(std::vector<int64_t> A);
void b2_read(std::vector<int64_t> A, int64_t grid, int64_t threads);
void b2_finish(std::vector<int64_t> A, int64_t link, int64_t nparts, int64_t threads);
void b2_fused(std::vector<int64_t> A, int64_t link, int64_t grid, int64_t threads);
void b2_persist(std::vector<int64_t> A, int64_t grid, int64_t threads);
void bulk_launch(int64_t p, int64_t n16, int64_t out, int64_t grid);
std::vector<int64_t> kinfo(int64_t which, int64_t threads);
"""

def x_src():
    return r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <vector>
#include "%s"
static XamArgs mk(const std::vector<int64_t>& A) {
  TORCH_CHECK(A.size() == 10, "cr_xam: 10 arguments");
  TORCH_CHECK(A[0] %% 16 == 0 && A[1] >= 1 && A[2] >= 1 && A[3] %% 8 == 0 && A[4] %% 8 == 0 && A[5] %% 8 == 0 && A[6] %% 8 == 0
              && A[7] %% 8 == 0 && A[8] %% 4 == 0 && A[9] >= 1 && A[9] <= 4096, "cr_xam: argument alignment or range");
  XamArgs a;
  a.base = (const uint4*)A[0]; a.nblk = (xu64)A[1]; a.blk16 = (xu64)A[2]; a.kp = (const xu64*)A[3]; a.partials = (xu64*)A[4];
  a.state = (xu64*)A[5]; a.trace = (xu64*)A[6]; a.out = (xu64*)A[7]; a.counter = (unsigned*)A[8]; a.n = (unsigned)A[9];
  return a;
}
static void shape_ok(int64_t grid, int64_t threads) {
  TORCH_CHECK(grid >= 1 && grid <= 65535 && threads >= 32 && threads <= 1024 && threads %% 32 == 0, "cr_xam: launch shape");
}
void b2_init(std::vector<int64_t> A) { xam_init<<<1, 32, 0, at::cuda::getCurrentCUDAStream()>>>(mk(A)); }
void b2_read(std::vector<int64_t> A, int64_t grid, int64_t threads) {
  shape_ok(grid, threads); xam_read<<<(int)grid, (int)threads, 0, at::cuda::getCurrentCUDAStream()>>>(mk(A));
}
void b2_finish(std::vector<int64_t> A, int64_t link, int64_t nparts, int64_t threads) {
  shape_ok(1, threads); TORCH_CHECK(link >= 0 && link < A[9] && nparts >= 1, "cr_xam: finish");
  xam_finish<<<1, (int)threads, 0, at::cuda::getCurrentCUDAStream()>>>(mk(A), (unsigned)link, (unsigned)nparts);
}
void b2_fused(std::vector<int64_t> A, int64_t link, int64_t grid, int64_t threads) {
  shape_ok(grid, threads); TORCH_CHECK(link >= 0 && link < A[9], "cr_xam: fused");
  xam_fused<<<(int)grid, (int)threads, 0, at::cuda::getCurrentCUDAStream()>>>(mk(A), (unsigned)link);
}
void b2_persist(std::vector<int64_t> A, int64_t grid, int64_t threads) {
  shape_ok(grid, threads);
  int dev = 0, sms = 0, coop = 0, nb = 0;
  TORCH_CHECK(cudaGetDevice(&dev) == cudaSuccess, "cr_xam: device");
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, dev);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, xam_persist, (int)threads, 0);
  TORCH_CHECK(coop == 1 && grid <= (int64_t)nb * sms, "cr_xam: cooperative grid exceeds co-resident capacity (", grid, " > ", nb, " x ", sms, ")");
  XamArgs a = mk(A);
  void* kargs[] = {(void*)&a};
  const cudaError_t e = cudaLaunchCooperativeKernel((const void*)xam_persist, dim3((unsigned)grid), dim3((unsigned)threads), kargs, 0,
                                                    at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(e == cudaSuccess, "cr_xam: cooperative launch: ", cudaGetErrorString(e));
}
void bulk_launch(int64_t p, int64_t n16, int64_t out, int64_t grid) {
  TORCH_CHECK(p %% 16 == 0 && out %% 8 == 0 && n16 >= 1 && grid >= 1 && grid < (1 << 20), "cr_xam: bulk arguments");
  xam_bulk<<<(int)grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>((const uint4*)p, (unsigned long long)n16, (unsigned long long*)out);
}
std::vector<int64_t> kinfo(int64_t which, int64_t threads) {   // registers, local bytes, static smem, CTAs per SM
  const void* f = which == 0 ? (const void*)xam_read : which == 1 ? (const void*)xam_finish : which == 2 ? (const void*)xam_fused
                : which == 3 ? (const void*)xam_persist : (const void*)xam_bulk;
  cudaFuncAttributes a; cudaFuncGetAttributes(&a, f);
  int nb = 0; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, f, (int)threads, 0);
  return {a.numRegs, (int64_t)a.localSizeBytes, (int64_t)a.sharedSizeBytes, nb};
}
""" % KERN

def source_tag(kind):
    if kind == "posm":
        return hashlib.sha1((POSM_CPP + posm_src() + "".join(open(p).read() for p in HDRS.values()) + " ".join(POSM_FLAGS)).encode()).hexdigest()[:10]
    return hashlib.sha1((X_CPP + x_src() + open(KERN).read()).encode()).hexdigest()[:10]

_pe = _xe = None
def pext():
    global _pe
    if _pe is None:
        from torch.utils.cpp_extension import load_inline
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
        tag = source_tag("posm"); bdir = f"{BUILD}/posm_{tag}"; inc = f"{bdir}/inc"; os.makedirs(inc, exist_ok=True)
        for name, path in HDRS.items():          # the hashed copies, under the include names posm.cu uses
            with open(f"{inc}/{name}", "w") as f: f.write(open(path).read())
        t0 = time.time()
        _pe = load_inline(name=f"{MOD}_posm_{tag}", cpp_sources=[POSM_CPP], cuda_sources=[posm_src()], functions=["chain_multi"],
                          extra_include_paths=[inc], extra_cuda_cflags=["-O3", *POSM_FLAGS], build_directory=bdir, verbose=False)
        log(f"posm extension {tag} ready ({time.time() - t0:.0f} s)")
    return _pe

def xext():
    global _xe
    if _xe is None:
        from torch.utils.cpp_extension import load_inline
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
        tag = source_tag("x"); bdir = f"{BUILD}/x_{tag}"; os.makedirs(bdir, exist_ok=True)
        t0 = time.time()
        _xe = load_inline(name=f"{MOD}_x_{tag}", cpp_sources=X_CPP, cuda_sources=x_src(),
                          functions=["b2_init", "b2_read", "b2_finish", "b2_fused", "b2_persist", "bulk_launch", "kinfo"],
                          extra_cuda_cflags=["-O3"], build_directory=bdir, verbose=False)
        log(f"x extension {tag} ready ({time.time() - t0:.0f} s)")
    return _xe

# ------------------------------------------------------------------ Amodo reference (port of core/reference.py)
# core/reference.py + core/params.py at c2c06a2: siphash24_128, chain_polyk / mixkey / foldk, matrix, image_group,
# entry (r > 0), chain; vectorised with numpy (exact uint64 arithmetic mod 2^64 and mod 2^61 - 1; the matmul in float64,
# exact: |sum| < 1024 * 255 * 128 < 2^53). reference_check.py checks this port against reference.py itself.
U64 = np.uint64
GOLD = 0x9E3779B97F4A7C15
P_FIELDS = ["nb", "be", "r", "n", "nonce", "j0", "k0", "k1", "polyk", "mode", "enc", "seed_t", "seed_c", "perm_on", "perm_seed",
            "perm_bits", "d0_lo", "d0_hi", "link0", "k", "nseg", "segtab", "seed_t_hi", "seed_c_hi", "x", "g", "tseed", "s0", "img",
            "qoff", "qcheat", "canonp", "jstop", "qcheat_hi", "jstop_hi"]
IMG_KEY = np.array([0xC5E47BF5, 0x16A67F13, 0xF6A2A77F, 0x9C4A7548, 0x512FB5EF, 0x151C9922, 0x61415770, 0x00E0861B], np.uint32)

def splitmix64_int(z):
    z = (z + GOLD) & M64; z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64; z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    return z ^ (z >> 31)

def splitmix64_np(z):
    z = np.array(z, dtype=np.uint64, copy=True)
    with np.errstate(over="ignore"):
        z += U64(GOLD); z = (z ^ (z >> U64(30))) * U64(0xBF58476D1CE4E5B9); z = (z ^ (z >> U64(27))) * U64(0x94D049BB133111EB)
    return z ^ (z >> U64(31))

def _rotl(x, b): return ((x << b) | (x >> (64 - b))) & M64
def _sipround(v):
    v0, v1, v2, v3 = v
    v0 = (v0 + v1) & M64; v1 = _rotl(v1, 13); v1 ^= v0; v0 = _rotl(v0, 32)
    v2 = (v2 + v3) & M64; v3 = _rotl(v3, 16); v3 ^= v2
    v0 = (v0 + v3) & M64; v3 = _rotl(v3, 21); v3 ^= v0
    v2 = (v2 + v1) & M64; v1 = _rotl(v1, 17); v1 ^= v2; v2 = _rotl(v2, 32)
    return [v0, v1, v2, v3]

def siphash24_128(k0, k1, m0, m1, m2, m3):
    v = [k0 ^ 0x736F6D6570736575, k1 ^ 0x646F72616E646F6D, k0 ^ 0x6C7967656E657261, k1 ^ 0x7465646279746573]
    v[1] ^= 0xEE
    for m in (m0, m1, m2, m3):
        v[3] ^= m; v = _sipround(_sipround(v)); v[0] ^= m
    b = 32 << 56
    v[3] ^= b; v = _sipround(_sipround(v)); v[0] ^= b
    v[2] ^= 0xEE
    for _ in range(4): v = _sipround(v)
    lo = v[0] ^ v[1] ^ v[2] ^ v[3]
    v[1] ^= 0xDD
    for _ in range(4): v = _sipround(v)
    return lo, v[0] ^ v[1] ^ v[2] ^ v[3]

def red61(x): x = (x & PM61) + (x >> 61); return x - PM61 if x >= PM61 else x
def chain_polyk(k0, k1, nonce, pk): return red61(siphash24_128(k0, k1, nonce, pk, 0x504F4C594B455900, 0)[0] & PM61) or 1
def chain_mixkey(k0, k1, nonce, pk): return siphash24_128(k0, k1, nonce, pk, 0x504F4C594B455900, 0)[1]
def chain_foldk(k0, k1, nonce, pk): return red61(siphash24_128(k0, k1, nonce, pk, 0x464F4C444B455900, 0)[0] & PM61) or 1

def red61_np(x):
    x = (x & U64(PM61)) + (x >> U64(61))
    with np.errstate(over="ignore"):
        return np.where(x >= U64(PM61), x - U64(PM61), x)

def mulmod_np(a, b):
    # a * b mod 2^61 - 1 for uint64 arrays a, b < 2^61 (exact: 32-bit halves, 2^64 = 8, 2^61 = 1 mod p)
    a, b = np.broadcast_arrays(np.asarray(a, np.uint64), np.asarray(b, np.uint64))
    a0, a1, b0, b1 = a & U64(M32), a >> U64(32), b & U64(M32), b >> U64(32)
    lo = a0 * b0; mid = a1 * b0 + a0 * b1; hi = a1 * b1                      # < 2^64, < 2^62, < 2^58
    s = (lo & U64(PM61)) + (lo >> U64(61)) + ((mid & U64((1 << 29) - 1)) << U64(32)) + (mid >> U64(29)) + (hi << U64(3))
    return red61_np(s)                                                        # s < 2^63

def summod_np(x, axis):
    # sum of uint64 values < 2^61 along axis, mod 2^61 - 1 (exact: 32-bit halves summed in uint64)
    lo = (x & U64(M32)).sum(axis=axis, dtype=np.uint64) % U64(PM61)
    hi = (x >> U64(32)).sum(axis=axis, dtype=np.uint64) % U64(PM61)
    return (lo + mulmod_np(hi, U64(1 << 32))) % U64(PM61)

def matrix_np(seed, K, r):
    # M[j][c] = signed byte (j r + c) % 8 of splitmix64(splitmix64(seed ^ "MATRIX\0\1") + (j r + c) // 8)
    ms = splitmix64_int(seed ^ 0x4D41545249580001)
    with np.errstate(over="ignore"):
        g = splitmix64_np(U64(ms) + np.arange(K * r // 8, dtype=np.uint64))
    return g.astype("<u8").view(np.uint8).view(np.int8).reshape(K, r)

def image_np(words, g0):
    # T = BLAKE3 keyed_hash(IMG_KEY, u64le(g0 + i) || 4 words) per 32-byte group i (one compression each)
    w = np.ascontiguousarray(words, dtype=np.uint64).reshape(-1, 4); n = w.shape[0]
    gidx = U64(g0) + np.arange(n, dtype=np.uint64)
    m = np.zeros((16, n), np.uint32)
    m[0] = (gidx & U64(M32)).astype(np.uint32); m[1] = (gidx >> U64(32)).astype(np.uint32)
    for i in range(4):
        m[2 + 2 * i] = (w[:, i] & U64(M32)).astype(np.uint32); m[3 + 2 * i] = (w[:, i] >> U64(32)).astype(np.uint32)
    cv = np.repeat(IMG_KEY[:, None], n, axis=1)
    o = core_b3.compress_np(cv, m, 0, 40, core_b3.CHUNK_START | core_b3.CHUNK_END | core_b3.ROOT | core_b3.KEYED).astype(np.uint64)
    t = np.stack([o[2 * i] | (o[2 * i + 1] << U64(32)) for i in range(4)], axis=1)
    return t.reshape(-1)

class Ref:
    # one challenge's per-chain constants (x = 0: the link seed is the nonce, so matrix and power tables are per chain)
    def __init__(self, p, Mf=None):
        self.p = p; K, r, be, G = p["k"], p["r"], p["be"], p["g"]
        assert r > 0 and G == 1 and p["x"] == 0 and p["s0"] == 0 and p["mode"] == 0 and p["nseg"] == 0 and p["perm_on"] == 0
        self.rows = be * 8 // K; assert self.rows * K == be * 8
        seed = p["nonce"]
        self.ks = chain_polyk(p["k0"], p["k1"], seed, p["polyk"]); self.mixkey = chain_mixkey(p["k0"], p["k1"], seed, p["polyk"])
        self.kn = chain_polyk(p["k0"], p["k1"], p["nonce"], p["polyk"]); self.kf = chain_foldk(p["k0"], p["k1"], p["nonce"], p["polyk"])
        self.T1 = np.array([pow(self.ks, c + 1, PM61) for c in range(r)], np.uint64)
        self.T2 = np.array([pow(self.ks, rl * r, PM61) for rl in range(self.rows)], np.uint64)
        self.Mf = torch.from_numpy(matrix_np(seed, K, r).astype(np.float64))

    def entry(self, words, idx):
        p = self.p
        if p["img"]: words = image_np(words, (p["qoff"] + idx * p["be"]) // 4)
        A = np.ascontiguousarray(words, dtype="<u8").view(np.uint8).reshape(self.rows, p["k"])
        V = (torch.from_numpy(A.astype(np.float64)) @ self.Mf).numpy()
        u = (np.rint(V).astype(np.int64) & M32).astype(np.uint64)                  # (u32) of the exact int32 sum
        mix = red61_np(splitmix64_np(u ^ U64(self.mixkey)) & U64(PM61))
        inner = summod_np(mulmod_np(mix, self.T1[None, :]), axis=1)
        return int(summod_np(mulmod_np(inner, self.T2), axis=0))

    def chain(self, block_words):
        # block_words(j) -> uint64 (be,): the stored words of block j. Returns (d_lo, d_hi, trace)
        p = self.p
        if p["d0_lo"] == 0 and p["d0_hi"] == 0: dlo, dhi = siphash24_128(p["k0"], p["k1"], p["nonce"], 0, 0, 0)
        else: dlo, dhi = p["d0_lo"], p["d0_hi"]
        idx, trace = p["j0"], []
        for link in range(p["n"]):
            T0 = self.entry(block_words(idx), idx)
            H = (T0 * self.kn) % PM61                                              # G = 1: T[0] K_n K_f^0
            trace.append(idx)
            dlo, dhi = siphash24_128(p["k0"], p["k1"], (p["nonce"] + p["link0"] + link) & M64, dlo, dhi, H)
            idx = dlo % p["nb"]
        return dlo, dhi, trace

def keys_deterministic(seed):                 # params.Keys.deterministic
    rng = np.random.default_rng(seed)
    return int(rng.integers(0, 2 ** 63)), int(rng.integers(0, 2 ** 63)), int(rng.integers(1, PM61))

def pack_params(words, block_bytes, n, r, k, g, nonce, j0, keys, img=1, seed_t=0xA11CE, seed_c=0xC0FFEE, perm_seed=0x5EED):
    # params.pack_params for MemoryConfig(words, "vde", perm=False, image=img) and Challenge(block_bytes, n, r, nonce, j0, k, g),
    # mode 0 (honest), whole contiguous array: a dict by field and the u64 block as int64
    be = block_bytes // 8; nb = words // be
    assert 0 <= j0 < nb and words % 128 == 0 and block_bytes % (16 * k) == 0 and r % 16 == 0 and 1 <= n <= 4096
    v = dict(nb=nb, be=be, r=r, n=n, nonce=nonce, j0=j0, k0=keys[0], k1=keys[1], polyk=keys[2], mode=0, enc=1,
             seed_t=seed_t & M64, seed_c=seed_c & M64, perm_on=0, perm_seed=perm_seed, perm_bits=max(words - 1, 1).bit_length(),
             d0_lo=0, d0_hi=0, link0=0, k=k, nseg=0, segtab=0, seed_t_hi=seed_t >> 64, seed_c_hi=seed_c >> 64, x=0, g=g, tseed=0,
             s0=0, img=img, qoff=0, qcheat=0, canonp=0, jstop=0, qcheat_hi=0, jstop_hi=0)
    arr = np.array([v[f] & M64 for f in P_FIELDS], dtype=np.uint64).view(np.int64)
    return v, arr

# ---------------------------------------------------------------------------------------------- launchers
KEYS = keys_deterministic(20261124)

class Posm:
    # B1: Amodo's honest static chain (DeviceProver, tensor kernel, graph) over the region as one contiguous array
    def __init__(self, region, n=NLINK, block=BLOCK, r=RR, k=KK, g=GG, groups=None, threads=256, graph=True):
        assert region.is_cuda and region.dim() == 1 and region.is_contiguous() and region.data_ptr() % 256 == 0
        self.mem = region.view(torch.int64); self.words = self.mem.numel()
        self.be = block // 8; self.nb = self.words // self.be
        assert self.nb >= 1 and block % (16 * k) == 0 and r % 16 == 0 and 128 <= k <= 2048 and k % 16 == 0 and 1 <= n <= 4096
        assert self.nb * self.be <= self.words
        dev = region.device; nsm = torch.cuda.get_device_properties(0).multi_processor_count
        self.n, self.block, self.r, self.k, self.g = n, block, r, k, g
        self.groups = groups or 2 * nsm; self.threads, self.graph = threads, graph
        rows = block // k; span = rows // g
        self.pwcount = r + span + g                                   # T1LEN(r) | T2 (span) | PWN (g)
        mbuf_bytes = (k * r + 255) // 256 * 256 + 4 * r
        self.out = torch.zeros(2 + 4096, dtype=torch.int64, device=dev)
        self.state = torch.zeros(8, dtype=torch.int64, device=dev)
        self.partials = torch.zeros(max(self.groups, 1) * g, dtype=torch.int64, device=dev)
        self.prm = torch.zeros(len(P_FIELDS), dtype=torch.int64, device=dev)
        self.prm_h = torch.zeros(NSLOT, len(P_FIELDS), dtype=torch.int64).pin_memory()
        self.pw = torch.zeros(self.pwcount, dtype=torch.int64, device=dev)
        self.mbuf = torch.zeros(max(mbuf_bytes, 256), dtype=torch.int8, device=dev)
        self.ablk = torch.zeros(block, dtype=torch.int8, device=dev)
        self.slot = 0; self.cur = None
        self.region = region

    def challenge(self, nonce):
        nonce &= (1 << 63) - 1
        j0 = splitmix64_int(nonce ^ 0x4A30) % self.nb                  # start block from the nonce (Challenge.fresh: randbelow)
        return pack_params(self.words, self.block, self.n, self.r, self.k, self.g, nonce, j0, KEYS)

    def prep(self, nonce):
        v, arr = self.challenge(nonce)
        assert v["j0"] < v["nb"] and v["nb"] * v["be"] <= self.words and self.out.numel() >= 2 + v["n"]
        self.slot = (self.slot + 1) % NSLOT
        self.prm_h[self.slot].copy_(torch.from_numpy(arr))
        self.prm.copy_(self.prm_h[self.slot], non_blocking=True)      # as DeviceProver._launch (current stream)
        self.cur = v

    def go(self, graph=None):
        pext().chain_multi(self.mem, self.mem, self.out, self.prm, self.state, self.partials, self.pw, self.mbuf, self.ablk,
                           self.groups, self.threads, self.n, self.k, self.r, self.be, self.g, False, True,
                           self.graph if graph is None else graph)

    def launch(self, nonce): self.prep(nonce); self.go()
    def launch_hash(self): pass

    def outputs(self):
        return self.out[: 2 + self.n].cpu().numpy().view(np.uint64).copy()

    def info(self):
        nsm = torch.cuda.get_device_properties(0).multi_processor_count
        rowtiles, coltiles = (self.block // self.k) >> 4, self.r >> 4
        rt, ct = (4 if self.k <= 1024 else 2), 4                      # posm.cu tc_pick
        units = lambda a, c: ((rowtiles + a - 1) // a) * ((coltiles + c - 1) // c)
        while units(rt, ct) < 2 * nsm and (rt > 1 or ct > 1):
            if rt > 1: rt >>= 1
            else: ct >>= 1
        return dict(groups=self.groups, partial_grid=min(self.groups, units(rt, ct)), RT=rt, CT=ct, threads=self.threads,
                    graph=self.graph, kernels_per_chain=1 + 3 + 3 * self.n, nb=self.nb, block=self.block, n=self.n, r=self.r, k=self.k,
                    tc_smem=rt * 16 * self.k + 4 * rt * 256 * 4 + 8 * 1024)

    def verify(self, nonce):
        o = self.outputs(); v, _ = self.challenge(nonce)
        t0 = time.time()
        ref = Ref(v)
        bw = lambda j: self.mem[j * self.be:(j + 1) * self.be].cpu().numpy().view(np.uint64)
        dlo, dhi, trace = ref.chain(bw)
        ok = int(o[0]) == dlo and int(o[1]) == dhi and [int(x) for x in o[2:2 + self.n]] == trace
        return ok, dict(links=self.n, digest=f"{dlo:016x}{dhi:016x}", replay_s=round(time.time() - t0, 1))

class B2:
    # the read-only floor: graph2 (read + finish kernels per link), graph1 (one fused kernel per link), persist
    def __init__(self, region, kind, grid, threads, n=NLINK, block=BLOCK):
        assert region.is_cuda and region.dim() == 1 and region.data_ptr() % 16 == 0 and block % 16 == 0
        assert kind in ("graph2", "graph1", "persist")
        dev = region.device
        self.nblk = region.numel() // block; self.blk16 = block // 16
        assert self.nblk >= 1 and self.nblk * self.blk16 * 16 <= region.numel() and 1 <= n <= 4096
        self.kind, self.grid, self.threads, self.n, self.block, self.region = kind, grid, threads, n, block, region
        self.kp = torch.zeros(3, dtype=torch.int64, device=dev); self.kp_h = torch.zeros(NSLOT, 3, dtype=torch.int64).pin_memory()
        self.partials = torch.zeros(2 * grid, dtype=torch.int64, device=dev)
        self.state = torch.zeros(2, dtype=torch.int64, device=dev)
        self.trace = torch.zeros(n, dtype=torch.int64, device=dev)
        self.out = torch.zeros(1, dtype=torch.int64, device=dev)
        self.counter = torch.zeros(1, dtype=torch.int32, device=dev)
        self.A = [region.data_ptr(), self.nblk, self.blk16, self.kp.data_ptr(), self.partials.data_ptr(), self.state.data_ptr(),
                  self.trace.data_ptr(), self.out.data_ptr(), self.counter.data_ptr(), n]
        self.slot = 0; self.g = None
        if kind != "persist":
            e = xext(); A = self.A
            torch.cuda.synchronize()
            self.g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.g):
                e.b2_init(A)
                for l in range(n):
                    if kind == "graph2": e.b2_read(A, grid, threads); e.b2_finish(A, l, grid, 256)
                    else: e.b2_fused(A, l, grid, threads)
            torch.cuda.synchronize()

    @staticmethod
    def keys(nonce):
        key = CC.mix64_int((nonce + CC.GOLD) & M64)
        return CC.mix64_int(key ^ 0x6B61), CC.mix64_int(key ^ 0x6B62), CC.mix64_int(key ^ 0x6430)

    def prep(self, nonce):
        ka, kb, d0 = self.keys(nonce)
        self.slot = (self.slot + 1) % NSLOT
        self.kp_h[self.slot].copy_(torch.from_numpy(np.array([ka, kb, d0], dtype=np.uint64).view(np.int64)))
        self.kp.copy_(self.kp_h[self.slot], non_blocking=True)

    def go(self):
        if self.kind == "persist": xext().b2_persist(self.A, self.grid, self.threads)
        else: self.g.replay()

    def launch(self, nonce): self.prep(nonce); self.go()
    def launch_hash(self): pass

    def replay(self, nonce):
        ka, kb, d0 = self.keys(nonce)
        p = np.arange(self.blk16, dtype=np.uint64)
        with np.errstate(over="ignore"):
            A0, B0 = U64(ka) + p * U64(CC.GOLD), U64(kb) + p * U64(0xD6E8FEB86659FD93)
        d = d0; j = (d * self.nblk) >> 64; trace = []
        for l in range(self.n):
            w = self.region[j * self.block:(j + 1) * self.block].cpu().numpy().view(np.uint64)
            with np.errstate(over="ignore"):
                S = int(((w[0::2] + A0) * (w[1::2] + B0)).sum(dtype=np.uint64))
            trace.append(j)
            d = CC.mix64_int(S ^ d ^ (((l + 1) * 0xA0761D6478BD642F) & M64)); j = (d * self.nblk) >> 64
        return d, trace

    def verify(self, nonce):
        d, trace = self.replay(nonce)
        gd = int(self.out.cpu().numpy().view(np.uint64)[0]); gt = [int(x) for x in self.trace.cpu().numpy().view(np.uint64)]
        return gd == d and gt == trace, dict(links=self.n, distinct_blocks=len(set(trace)))

    def info(self):
        e = xext()
        if self.kind == "graph2":
            a, b = e.kinfo(0, self.threads), e.kinfo(1, 256)
            return dict(kind=self.kind, grid=self.grid, threads=self.threads, read_regs=a[0], read_local=a[1], finish_regs=b[0],
                        kernels_per_chain=1 + 2 * self.n)
        if self.kind == "graph1":
            a = e.kinfo(2, self.threads)
            return dict(kind=self.kind, grid=self.grid, threads=self.threads, regs=a[0], local=a[1], kernels_per_chain=1 + self.n)
        a = e.kinfo(3, self.threads); nsm = torch.cuda.get_device_properties(0).multi_processor_count
        return dict(kind=self.kind, grid=self.grid, threads=self.threads, regs=a[0], local=a[1], ctas_per_sm=a[3],
                    coresident=self.grid <= a[3] * nsm, kernels_per_chain=1)

class Bulk:
    def __init__(self, region, V, grid=None):
        assert V % 16 == 0 and 0 < V <= region.numel() and region.data_ptr() % 16 == 0
        self.region, self.V = region, V
        self.grid = grid or 8 * torch.cuda.get_device_properties(0).multi_processor_count
        self.acc = torch.zeros(1, dtype=torch.int64, device=region.device); self.off = 0
    def prep(self, nonce):
        span = (self.region.numel() - self.V) // 4096
        self.off = (CC.mix64_int(nonce) % (span + 1)) * 4096
        assert self.off % 16 == 0 and self.off + self.V <= self.region.numel()
        self.acc.zero_()
    def go(self): xext().bulk_launch(self.region.data_ptr() + self.off, self.V // 16, self.acc.data_ptr(), self.grid)
    def launch(self, nonce): self.prep(nonce); self.go()
    def launch_hash(self): pass
    def ref(self):
        tot = 0
        for a in range(self.off, self.off + self.V, 256 * MiB):
            b = min(self.off + self.V, a + 256 * MiB)
            tot += int((self.region[a:b].view(torch.int32).to(torch.int64) & M32).sum().item())
        return tot & M64
    def info(self):
        a = xext().kinfo(4, 256)
        return dict(regs=a[0], local=a[1], ctas_per_sm=a[3], grid=self.grid, threads=256)

class CCv:
    def __init__(self, ch): self.ch = ch
    def prep(self, nonce): self.cur = nonce
    def go(self): self.ch.launch(self.cur)
    def launch(self, nonce): self.ch.launch(nonce)
    def launch_hash(self): self.ch.launch_hash()
    def info(self): return self.ch.info()

def once(tm, v, nonce):
    # lane_chain's Timer.once with a host-side prep step first (parameter upload, bulk offset), outside the window
    v.prep(nonce)
    tm.flush.add_(1)
    e0, e1, e2 = tm.e
    e0.record(); v.go(); e1.record(); v.launch_hash(); e2.record(); torch.cuda.synchronize()
    return e0.elapsed_time(e1) * 1e3, e1.elapsed_time(e2) * 1e3

def verify_cc(region, r2, m, nonce, ch, S, lanes):
    sel = CC.sample_lanes(lanes, seed=nonce % 100000)
    if m in CC.TOP_MODES:
        tr = CC.Chain(region, m, B_B, S, lanes, 4, trace=True, tn=8, sample=sel); tr.run(nonce); ch.run(nonce)
        bad, inf = CC.verify_top(tr, ch, nonce, r2)
    else:
        tr = CC.Chain(region, m, B_B, S, lanes, 4, trace=True); tr.run(nonce); ch.run(nonce)
        bad, na = CC.verify(tr, nonce, sel, r2, trace=tr.traces()); bad2, _ = CC.verify(ch, nonce, sel, r2); bad += bad2
        inf = dict(lanes_replayed=int(sel.size), addresses_checked=int(na))
    del tr
    o1 = ch.outputs(); ch.run(nonce); o2 = ch.outputs()
    if not (np.array_equal(o1[0], o2[0]) and (o1[1] is None or np.array_equal(o1[1], o2[1])) and o1[2] == o2[2]):
        bad.append("repeated launch differs")
    return bad, inf

def run_verify(v, nonce):
    v.prep(nonce); v.go(); torch.cuda.synchronize()
    return v.verify(nonce)

# ------------------------------------------------------------------------------------------ recorded hashes
def _sha256_files(files):
    hs = hashlib.sha256()
    for f in sorted(files, key=lambda p: os.path.basename(p).encode()):
        with open(f, "rb") as fh: hs.update(fh.read())
    return hs.hexdigest()

def module_hash():
    # sha256 of this module's sources (recorded in the rows; the rows in git hold the hash of the measured cr_xam files)
    return _sha256_files([f"{HERE}/{MOD}.py", POSM, KERN, *HDRS.values()])

# --------------------------------------------------------------------------------------------------- check
def check():
    h0 = module_hash(); san = os.environ.get("HK_SANITIZE") == "1"
    log(f"BRINGUP {MOD} hash {h0[:12]} (posm {source_tag('posm')}, x {source_tag('x')}), lane_chain {CC.module_hash()[:12]}, sanitizer pass: {san}")
    assert core_b3.test_vectors(), "numpy BLAKE3 fails the official vectors"
    pext(); xext(); n = 0
    # the measurement's region (48,000 blocks of 1 MiB, word offsets past 2^32), so the bring-up covers the timed geometry
    region = CC.filler(REGION, e4m3=True); nblk = region.numel() // 128; r2 = region.view(torch.int32).view(nblk, 32)
    log(f"check region {region.numel() / GiB:.1f} GiB ({region.numel() // BLOCK} blocks of 1 MiB)")
    for V in (16, 4096 + 48, 64 * MiB + 16, V_AM, V_B3):
        b = Bulk(region, V)
        for nonce in (3, 77):
            b.prep(nonce); b.go(); torch.cuda.synchronize()
            got, ref = int(b.acc.item()) & M64, b.ref()
            if got != ref: log(f"FAIL bulk V={V}: {got} != {ref}"); raise SystemExit(1)
            n += 1
    log(f"bulk read equals the host sum on {n} ranges ({b.info()})")
    # B1 at the experiment shape, few links: graph (timed path) and the plain multi-kernel enqueue (per-kernel split)
    for nl, graph in ((3, True), (2, False), (5, True), (NLINK, True)):
        pm = Posm(region, n=nl, graph=graph)
        for nonce in (11 + n, (1 << 62) + 5 + n):
            ok, inf = run_verify(pm, nonce)
            o1 = pm.outputs(); pm.prep(nonce); pm.go(); torch.cuda.synchronize(); same = np.array_equal(o1, pm.outputs())
            if not (ok and same): log(f"FAIL B1 n={nl} graph={graph} nonce={nonce}: {ok} {same} {inf}"); raise SystemExit(1)
            n += 1
        log(f"B1 n={nl} graph={graph}: digest and trace equal the host port of reference.chain; {pm.info()}")
        del pm
    # B2 in every launch structure and geometry the timing uses, few links and the full 128
    for name, (kind, grid, thr) in B2_CFG.items():
        for nl in (3, NLINK):
            b2 = B2(region, kind, grid, thr, n=nl)
            for nonce in (21 + n, M64 - 9 - n):
                ok, inf = run_verify(b2, nonce)
                if not ok: log(f"FAIL {name} n={nl} nonce={nonce}"); raise SystemExit(1)
                n += 1
            log(f"{name} n={nl}: digest and trace equal the host replay {inf}; {b2.info()}")
            del b2
    # the lane_chain configurations this module times: mode 15 and mode 1 at S 32, B 8, 4224 lanes
    for m in (15, 1):
        ch = CC.Chain(region, m, B_B, S_B, LANES, 4, tn=8)
        bad, inf = verify_cc(region, r2, m, 80000 + n, ch, S_B, LANES)
        if bad: log(f"FAIL lane_chain mode {m} S={S_B}: {bad}"); raise SystemExit(1)
        log(f"lane_chain mode {m} S={S_B} 4224 lanes: verified {inf}; {ch.info()}"); n += 1
        del ch
    torch.cuda.synchronize()
    if module_hash() != h0: log("BRINGUP ABORTED: source changed during the run"); raise SystemExit(1)
    log(f"check: {n} launches verified")
    print("CHECK PASS", flush=True)

# ------------------------------------------------------------------------------------------------- measure
def kernel_split(pm, nonces):
    # optional: per-kernel time of B1 from the plain multi-kernel enqueue (graph off), CUPTI via torch.profiler
    from torch.profiler import profile, ProfilerActivity
    for nn in nonces[:1]: pm.prep(nn); pm.go(graph=False); torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for nn in nonces: pm.prep(nn); pm.go(graph=False); torch.cuda.synchronize()
    tot = {}
    for ev in prof.events():
        dt = getattr(ev, "device_time", None) or getattr(ev, "cuda_time", 0) or 0
        if ev.device_type is not None and str(ev.device_type).endswith("CUDA"):
            k = ev.name.split("(")[0]; t = tot.setdefault(k, [0, 0.0]); t[0] += 1; t[1] += dt
    return {k: dict(calls_per_chain=c / len(nonces), us_per_chain=round(t / len(nonces), 1)) for k, (c, t) in tot.items()}

def measure(power=True):
    os.makedirs(OUT, exist_ok=True)
    info = CC.gpu_info(); log(f"GPU before allocation (idle check): {json.dumps(info)}")
    pext(); xext(); CC.ext()
    t0 = time.time()
    region = CC.filler(REGION, e4m3=True); nblk = region.numel() // 128; r2 = region.view(torch.int32).view(nblk, 32)
    rsum = int(region.view(torch.int64).sum().item()) & M64
    torch.cuda.synchronize(); log(f"region {REGION / GiB:.2f} GiB of finite E4M3 codes in {time.time() - t0:.1f} s, int64 sum {rsum:#018x}")
    V = {"B1_posm": Posm(region)}
    for name, (kind, grid, thr) in B2_CFG.items(): V[name] = B2(region, kind, grid, thr)
    V["B3_nomix_S32"] = CCv(CC.Chain(region, 15, B_B, S_B, LANES, 4, tn=8))
    V["B3ref_chain_S32"] = CCv(CC.Chain(region, 1, B_B, S_B, LANES, 4))
    V["bulk_128MiB"] = Bulk(region, V_AM); V["bulk_138MB"] = Bulk(region, V_B3)
    order = list(V.keys())
    nbytes = {k: (V_B3 if k in ("B3_nomix_S32", "B3ref_chain_S32", "bulk_138MB") else V_AM) for k in order}
    rng = np.random.default_rng(20261207)
    def fresh(): return int(rng.integers(1, 2 ** 62))
    ver = {}
    for name in order:
        v = V[name]; nv = fresh(); t1 = time.time()
        if name.startswith("bulk"):
            v.prep(nv); v.go(); torch.cuda.synchronize(); got, ref = int(v.acc.item()) & M64, v.ref()
            bad = [] if got == ref else [f"bulk sum {got} != {ref}"]; inf = dict(offset=v.off)
        elif name.startswith("B3"):
            bad, inf = verify_cc(region, r2, 15 if "nomix" in name else 1, nv, v.ch, S_B, LANES)
        else:
            ok, inf = run_verify(v, nv)
            o1 = v.outputs() if name == "B1_posm" else None
            bad = [] if ok else ["digest or trace"]
        ver[name] = dict(ok=not bad, problems=bad, nonce=nv, s=round(time.time() - t1, 1), **inf)
        log(f"verify {name}: {'ok' if not bad else 'FAIL ' + str(bad)} {inf}")
    torch.cuda.empty_cache()
    tm = CC.Timer(); rows = []; ts = {k: [] for k in order}; nonces = {k: [] for k in order}
    for name in order: once(tm, V[name], fresh())
    for rep in range(REPS):
        for name in order:
            nn = fresh(); a, b = once(tm, V[name], nn); ts[name].append((a, b)); nonces[name].append(nn)
            rows.append(dict(job=JOB, shape="B", variant=name, rep=rep, nonce=nn, bytes=nbytes[name], time_main_us=round(a, 3),
                             time_hash_us=round(b, 3), time_total_us=round(a + b, 3)))
    # the last timed B1 and B2 challenges verified too (their nonces were fresh)
    for name in order:
        if name.startswith("B1") or name.startswith("B2"):
            nl = nonces[name][-1]; ok, inf = run_verify(V[name], nl)
            ver[name]["last_timed"] = dict(ok=ok, nonce=nl, **inf)
            if not ok: ver[name]["ok"] = False; ver[name]["problems"].append("last timed challenge")
            log(f"verify {name} last timed challenge: {'ok' if ok else 'FAIL'} {inf}")
    med = {k: float(np.median([a + b for a, b in ts[k]])) for k in order}
    floor_name = min((k for k in order if k.startswith("B2")), key=lambda k: med[k])
    points = []
    for i, name in enumerate(order):
        v = V[name]; mm = float(np.median([a for a, b in ts[name]])); mh = float(np.median([b for a, b in ts[name]])); mt = med[name]
        bulk = med["bulk_138MB"] if nbytes[name] == V_B3 else med["bulk_128MiB"]
        p = dict(shape="B", variant=name, bytes=nbytes[name], reps=REPS, median_main_us=mm, median_hash_us=mh, median_total_us=mt,
                 min_total_us=float(min(a + b for a, b in ts[name])), max_total_us=float(max(a + b for a, b in ts[name])),
                 tbps_total=nbytes[name] / mt / 1e6, x_floor=mt / med[floor_name], floor=floor_name, x_bulk=mt / bulk,
                 verify=ver[name], info=v.info(), timed_nonces=nonces[name])
        if name.startswith("B3"): p["x_chain_S32"] = mt / float(np.median([a for a, b in ts["B3ref_chain_S32"]]))
        if power: p["power"] = CC.power_window(v, 40_000_000 + 1_000_000 * i, mt)
        points.append(p)
        log(f"B {name:20s}: total {mt:9.2f} us (main {mm:9.2f}, hash {mh:6.2f}) = {nbytes[name] / mt / 1e6:.4f} TB/s, "
            f"{mt / med[floor_name]:.3f} x floor ({floor_name}), {mt / bulk:.3f} x bulk; verify {'ok' if ver[name]['ok'] else 'FAIL'}"
            + (f"; power {p['power'].get('power_w_energy')} W {p['power'].get('clock_mhz_median')} MHz" if 'power' in p else ""))
    split = None
    try:
        split = kernel_split(V["B1_posm"], [fresh() for _ in range(3)])
        log(f"B1 per-kernel split (graph off, CUPTI): {json.dumps(split)}")
    except Exception as e:
        split = dict(error=str(e)); log(f"B1 per-kernel split not available: {e}")
    tag = f"{JOB}_xam"
    summary = dict(job=JOB, module=MOD, module_hash=module_hash(), source_tags=dict(posm=source_tag("posm"), x=source_tag("x")),
                   cr_chain_hash=CC.module_hash(), gpu=info, gpu_after=CC.gpu_info(), region="48,000 MiB finite E4M3 (cr_chain filler seed)",
                   region_int64_sum=f"{rsum:#018x}", reps=REPS, flush_bytes=CC.FLUSH, floor=floor_name, points=points, b1_split=split,
                   keys=dict(k0=KEYS[0], k1=KEYS[1], polyk=KEYS[2]), all_verified=all(p["verify"]["ok"] for p in points))
    json.dump(summary, open(f"{OUT}/{tag}.json", "w"), indent=1)
    keys_ = list(rows[0].keys())
    with open(f"{OUT}/{tag}.csv", "w") as f:
        f.write(",".join(keys_) + "\n")
        for r in rows: f.write(",".join(str(r[k]) for k in keys_) + "\n")
    log(f"wrote {OUT}/{tag}.json/.csv ({len(rows)} timed launches); all verified: {summary['all_verified']}")

if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "check": check()
    elif args and args[0] == "measure": measure(power="--no-power" not in args)
    else: print("usage: amodo_accounting.py check|measure [--no-power]"); sys.exit(2)

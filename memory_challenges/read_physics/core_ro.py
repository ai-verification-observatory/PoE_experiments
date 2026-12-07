# core_ro: read-only twins of core.py's challenge and bulk kernels (U = 32 and bulk). Same tables, rows, keyed unit offsets, thread mappings and load flavours as core.py; the
# NH sum is replaced by the cheapest sink that keeps every load alive:
#   response = sum over every 16-byte vector read of (w0 ^ w1 ^ w2 ^ w3) as uint64, mod 2^64
# (w = the vector's four little-endian 32-bit words). It is order independent and is checked against a torch reference.
# Not a protocol response (it leaks plaintext); it measures the read alone.
# From the repository root (PYTHONPATH=., POE_MODEL_CACHE set; one H100 80GB):
#   python memory_challenges/read_physics/core_ro.py check               bring-up: synthetic tables (every S, grid
#                         mode, flavour, check mode) plus every timed configuration once on the real table (optionally
#                         under compute-sanitizer first, with HK_SANITIZE=1)
#   python memory_challenges/read_physics/core_ro.py measure [--tag T]   real Qwen3-32B weights: verify, sweep, then two
#                         interleaved rounds of the best read-only next to core.py's NH defaults
import os, sys, json, time, hashlib, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import reads_common as common; import core

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = f"{HERE}/build/core_ro"
M64, M32 = (1 << 64) - 1, (1 << 32) - 1
NSLOT = 64

CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <vector>
typedef unsigned long long u64; typedef unsigned int u32;
#define GOLD 0x9E3779B97F4A7C15ULL
#define PICK 0xD6E8FEB86659FD93ULL
#define PICKM 0xA0761D6478BD642FULL
#define NSLOT 64
struct Mat { u64 base; u32 rb; u32 first; };

__host__ __device__ __forceinline__ u64 mix64(u64 x) {
  x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33; return x;
}
__device__ __forceinline__ u64 fold(uint4 v) { return (u64)(v.x ^ v.y ^ v.z ^ v.w); }

template <int LD> __device__ __forceinline__ uint4 ld16(const void* p) {
  uint4 r;
  if (LD == 0) asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  else if (LD == 1) asm("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  else if (LD == 3) asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  else asm("{\n .reg .b64 pol;\n createpolicy.fractional.L2::evict_first.b64 pol, 1.0;\n"
                    " ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], pol;\n}"
                    : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}

// largest m with first[m] <= g (first[0] = 0 <= g < first[M] = N)
__device__ __forceinline__ int find_mat(const u32* __restrict__ first, int M, u32 g) {
  int lo = 0, hi = M;
  while (hi - lo > 1) { int mid = (lo + hi) >> 1; if (__ldg(first + mid) <= g) lo = mid; else hi = mid; }
  return lo;
}

// block sum -> slot atomics; the last block collects the slots, writes *out and resets slots and counter (core.py's)
__device__ __forceinline__ void block_finish(u64 sum, u64* slots, u32* counter, u64* out) {
  __shared__ u64 ws[32]; __shared__ int last;
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  if (l == 0) ws[w] = sum;
  __syncthreads();
  if (w == 0) {
    u64 s = (l < (int)(blockDim.x >> 5)) ? ws[l] : 0ULL;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (l == 0) {
      atomicAdd(&slots[(blockIdx.x % NSLOT) * 16], s);
      __threadfence();
      u32 t = atomicAdd(counter, 1u);
      last = (t == gridDim.x - 1);
    }
  }
  __syncthreads();
  if (last && w == 0) {
    __threadfence();
    u64 s = 0;
    for (int i = l; i < NSLOT; i += 32) s += atomicExch(&slots[i * 16], 0ULL);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (l == 0) { *out = s; atomicExch(counter, 0u); __threadfence(); }
  }
}

// row challenge, read only: core.py's chal_kernel (T threads per row, V = U/(16T) 16-byte vectors per thread and row,
// R rows in flight per thread, one-shot or persistent grid), with the NH terms replaced by fold()
template <int U, int T, int R, int LD, bool SUBSET, bool CHECK>
__global__ void __launch_bounds__(256) chal_ro(const Mat* __restrict__ tab, const u32* __restrict__ first, int M,
    u32 nslots, u32 N, u64 key, u64* slots, u32* counter, u64* out, u32* err) {
  constexpr int RPW = 32 / T, V = U / (16 * T);
  static_assert(T >= 1 && 32 % T == 0 && V >= 1 && V * 16 * T == U, "bad T for U");
  const u32 lane = threadIdx.x & 31;
  const u32 sub = lane % T;
  const u32 wpb = blockDim.x >> 5, tile_rows = wpb * R * RPW;
  const u32 ntiles = (nslots + tile_rows - 1) / tile_rows;
  int m = -1; u32 mf = 0, mn = 0, mrb = 0; u64 mb = 0;
  u64 sum = 0;
  for (u32 tile = blockIdx.x; tile < ntiles; tile += gridDim.x) {
    const u32 s0 = (tile * wpb + (threadIdx.x >> 5)) * (R * RPW) + lane / T;
    uint4 v[R][V];
    #pragma unroll
    for (int k = 0; k < R; k++) {
      const u32 s = s0 + k * RPW;
      #pragma unroll
      for (int i = 0; i < V; i++) v[k][i] = make_uint4(0, 0, 0, 0);
      bool ok = s < nslots;
      if (ok) {
        u32 g = s;
        if (SUBSET) g = (u32)(mix64(key ^ PICK ^ ((u64)s * PICKM)) >> 32) % N;
        if (SUBSET || m < 0 || g >= mn) {
          m = find_mat(first, M, g);
          const Mat t = tab[m]; mb = t.base; mrb = t.rb; mf = t.first; mn = __ldg(first + m + 1);
        }
        const u64 h = mix64(key ^ ((u64)g * GOLD));
        const u32 u = (u32)(h >> 32) % (mrb / U);
        const u32 off = u * U + sub * (16 * V);
        if (CHECK) {
          const bool bad = (m < 0) | (m >= M) | (g < mf) | (g >= mn) | (off + 16 * V > mrb) | (mf != __ldg(first + m));
          if (bad) { atomicOr(err, 1u); ok = false; }
        }
        if (ok) {
          const char* p = (const char*)mb + (u64)(g - mf) * mrb + off;
          #pragma unroll
          for (int i = 0; i < V; i++) v[k][i] = ld16<LD>(p + 16 * i);
        }
      }
    }
    #pragma unroll
    for (int k = 0; k < R; k++) {
      #pragma unroll
      for (int i = 0; i < V; i++) sum += fold(v[k][i]);      // vectors not loaded are zero and fold to 0
    }
  }
  block_finish(sum, slots, counter, out);
}

// bulk read, read only: core.py's bulk_kernel (warps stride over rows, a warp reads its row in 512-byte steps, UNR
// loads in flight per thread), with fold() and no per-row key hash
template <int UNR, int LD, bool CHECK>
__global__ void __launch_bounds__(256) bulk_ro(const Mat* __restrict__ tab, const u32* __restrict__ first, int M,
    u32 nslots, u32 N, u64 key, u64* slots, u32* counter, u64* out, u32* err) {
  const u32 lane = threadIdx.x & 31;
  const u32 gw = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, nw = (gridDim.x * blockDim.x) >> 5;
  u64 sum = 0;
  int m = -1; u32 mf = 0, mn = 0, mrb = 0; u64 mb = 0;
  for (u32 g = gw; g < N; g += nw) {
    if (m < 0 || g >= mn) {
      m = find_mat(first, M, g);
      const Mat t = tab[m]; mb = t.base; mrb = t.rb; mf = t.first; mn = __ldg(first + m + 1);
    }
    if (CHECK) {
      if ((m < 0) | (m >= M) | (g < mf) | (g >= mn) | (mf != __ldg(first + m))) { atomicOr(err, 2u); continue; }
    }
    const uint4* p = (const uint4*)((const char*)mb + (u64)(g - mf) * mrb);
    const u32 n16 = mrb >> 4;
    for (u32 i = lane; i < n16; i += 32 * UNR) {
      uint4 v[UNR];
      #pragma unroll
      for (int k = 0; k < UNR; k++) {
        const u32 idx = i + k * 32;
        v[k] = idx < n16 ? ld16<LD>(p + idx) : make_uint4(0, 0, 0, 0);
      }
      #pragma unroll
      for (int k = 0; k < UNR; k++) sum += fold(v[k]);
    }
  }
  block_finish(sum, slots, counter, out);
}

typedef void (*KFn)(const Mat*, const u32*, int, u32, u32, u64, u64*, u32*, u64*, u32*);

template <int U, int T, int R, int LD> KFn pick_c(bool subset, bool check) {
  if (subset) return check ? chal_ro<U, T, R, LD, true, true> : chal_ro<U, T, R, LD, true, false>;
  return check ? chal_ro<U, T, R, LD, false, true> : chal_ro<U, T, R, LD, false, false>;
}
template <int U, int T, int R> KFn pick_ld(int ld, bool subset, bool check) {
  if (ld == 0) return pick_c<U, T, R, 0>(subset, check);
  if (ld == 5) return pick_c<U, T, R, 5>(subset, check);
  return nullptr;
}
template <int U, int T> KFn pick_r(int r, int ld, bool subset, bool check) {
  switch (r) { case 1: return pick_ld<U, T, 1>(ld, subset, check); case 2: return pick_ld<U, T, 2>(ld, subset, check);
               case 4: return pick_ld<U, T, 4>(ld, subset, check); default: return nullptr; }
}
template <int U> KFn pick_t(int t, int r, int ld, bool subset, bool check) {
  if (t == 1) return pick_r<U, 1>(r, ld, subset, check);
  if constexpr (U / 16 >= 2) { if (t == 2) return pick_r<U, 2>(r, ld, subset, check); }
  if constexpr (U / 16 >= 4) { if (t == 4) return pick_r<U, 4>(r, ld, subset, check); }
  if constexpr (U / 16 >= 8) { if (t == 8) return pick_r<U, 8>(r, ld, subset, check); }
  return nullptr;
}
template <int UNR> KFn pick_b(int ld, bool check) {
  switch (ld) { case 0: return check ? bulk_ro<UNR, 0, true> : bulk_ro<UNR, 0, false>;
                case 1: return check ? bulk_ro<UNR, 1, true> : bulk_ro<UNR, 1, false>;
                case 3: return check ? bulk_ro<UNR, 3, true> : bulk_ro<UNR, 3, false>;
                default: return nullptr; }
}

struct Cfg { KFn fn; const Mat* tab; const u32* first; int M; u32 nslots, N; u64* slots; u32* counter; u64* out; u32* err;
             int grid, block; };
static std::vector<Cfg> cfgs;

// kind 0: challenge (U, T, R, ld in {0, 5}, subset, check); kind 1: bulk (R = UNR in {2, 4, 8}, ld in {0, 1, 3})
int64_t make_cfg(int64_t kind, int64_t U, int64_t T, int64_t R, int64_t ld, int64_t subset, int64_t check, int64_t tab,
                 int64_t first, int64_t M, int64_t nslots, int64_t N, int64_t scratch, int64_t grid, int64_t block) {
  KFn fn = nullptr;
  if (kind == 0) {
    if (U == 32) fn = pick_t<32>(T, R, ld, subset, check);
    else if (U == 64) fn = pick_t<64>(T, R, ld, subset, check);
    else if (U == 128) fn = pick_t<128>(T, R, ld, subset, check);
  } else {
    if (R == 2) fn = pick_b<2>(ld, check); else if (R == 4) fn = pick_b<4>(ld, check);
    else if (R == 8) fn = pick_b<8>(ld, check);
  }
  TORCH_CHECK(fn != nullptr, "core_ro: no kernel for this configuration");
  TORCH_CHECK(block == 256 || block == 128 || block == 64, "core_ro: block must be 64, 128 or 256");
  TORCH_CHECK(grid >= 1 && grid < (1LL << 31), "core_ro: grid out of range");
  u64* s = (u64*)scratch;
  Cfg c{fn, (const Mat*)tab, (const u32*)first, (int)M, (u32)nslots, (u32)N, s, (u32*)(s + NSLOT * 16),
        s + NSLOT * 16 + 1, (u32*)(s + NSLOT * 16 + 2), (int)grid, (int)block};
  cfgs.push_back(c);
  return (int64_t)cfgs.size() - 1;
}

void launch(int64_t h, int64_t seed) {
  const Cfg& c = cfgs[h];
  const u64 key = mix64((u64)seed + GOLD);
  c.fn<<<c.grid, c.block, 0, at::cuda::getCurrentCUDAStream()>>>(c.tab, c.first, c.M, c.nslots, c.N, key, c.slots,
                                                                  c.counter, c.out, c.err);
}

std::vector<int64_t> cfg_info(int64_t h) {   // registers, max active blocks per SM, grid, block
  const Cfg& c = cfgs[h];
  cudaFuncAttributes a; cudaFuncGetAttributes(&a, (const void*)c.fn);
  int nb = 0; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, (const void*)c.fn, c.block, 0);
  return {a.numRegs, nb, c.grid, c.block};
}
int64_t occupancy(int64_t h, int64_t block) {
  int nb = 0; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, (const void*)cfgs[h].fn, (int)block, 0); return nb;
}
void set_grid(int64_t h, int64_t grid) {
  TORCH_CHECK(grid >= 1 && grid < (1LL << 31), "core_ro: grid out of range"); cfgs[h].grid = (int)grid;
}
"""

CPP_DECL = r"""
#include <vector>
int64_t make_cfg(int64_t kind, int64_t U, int64_t T, int64_t R, int64_t ld, int64_t subset, int64_t check, int64_t tab,
                 int64_t first, int64_t M, int64_t nslots, int64_t N, int64_t scratch, int64_t grid, int64_t block);
void launch(int64_t h, int64_t seed);
std::vector<int64_t> cfg_info(int64_t h);
int64_t occupancy(int64_t h, int64_t block);
void set_grid(int64_t h, int64_t grid);
"""

_ext = None
def ext():
    global _ext
    if _ext is None:
        from torch.utils.cpp_extension import load_inline
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
        tag = hashlib.sha1((CUDA_SRC + CPP_DECL).encode()).hexdigest()[:10]
        bdir = f"{BUILD}/{tag}"
        os.makedirs(bdir, exist_ok=True)
        _ext = load_inline(name=f"core_ro_ext_{tag}", cpp_sources=CPP_DECL, cuda_sources=CUDA_SRC,
                           functions=["make_cfg", "launch", "cfg_info", "occupancy", "set_grid"],
                           extra_cuda_cflags=["-O3", "-std=c++20"], build_directory=bdir, verbose=False)
    return _ext

# --------------------------------------------------------------------------------------------------------- launchers
class _Launcher:
    def _setup(self, kind, table, U, T, R, ld, subset, check, nslots, grid, block):
        self.table = table
        self.scratch = torch.zeros(NSLOT * 16 + 16, dtype=torch.int64, device="cuda")  # slots, counter, out, err
        self.h = ext().make_cfg(kind, U, T, R, ld, int(subset), int(check), table.mats.data_ptr(), table.first.data_ptr(),
                                table.M, nslots, table.N, self.scratch.data_ptr(), grid, block)
        self.out = self.scratch[NSLOT * 16 + 1: NSLOT * 16 + 2]
        h, e = self.h, ext()
        self.launch = lambda seed: e.launch(h, seed)      # enqueue one read (for timing); result in self.out

    def response(self, seed):
        ext().launch(self.h, seed)
        return int(self.out.item()) & M64

    def error(self):
        return int(self.scratch[NSLOT * 16 + 2].item()) & M32

    def info(self):
        regs, nb, grid, block = ext().cfg_info(self.h)
        return dict(regs=regs, blocks_per_sm=nb, grid=grid, block=block)

class Challenge(_Launcher):
    # read-only row challenge over a core.Table: U in {32, 64, 128}; S = None (every row) or S rows drawn by the seed;
    # T threads per row (1, 2, 4, 8; T <= U/16); R rows in flight per thread (1, 2, 4); ld 0 (ld.global.nc
    # L1::no_allocate) or 5 (as 0 with an L2 evict_first policy); one-shot grid, or blocks_per_sm x SMs persistent
    # blocks, or grid_n blocks (tests of the striding path)
    def __init__(self, table, U=32, S=None, T=1, R=1, ld=5, check=True, block=256, blocks_per_sm=None, grid_n=None):
        assert U in (32, 64, 128) and T in (1, 2, 4, 8) and T <= U // 16 and R in (1, 2, 4) and ld in (0, 5)
        assert block in (64, 128, 256)
        assert all(rb % U == 0 and rb % 128 == 0 for rb in table.rb)
        nslots = table.N if S is None else int(S)
        assert 1 <= nslots < 2 ** 31 and table.N < 2 ** 31
        rows_per_block = (block // 32) * R * (32 // T)
        grid = -(-nslots // rows_per_block)
        if blocks_per_sm: grid = min(grid, int(blocks_per_sm) * torch.cuda.get_device_properties(0).multi_processor_count)
        if grid_n: grid = min(grid, int(grid_n))
        assert 1 <= grid < 2 ** 31
        self.U, self.S, self.T, self.R, self.ld, self.check = U, S, T, R, ld, check
        self._setup(0, table, U, T, R, ld, S is not None, check, nslots, grid, block)

class Bulk(_Launcher):
    # read-only bulk read of every byte of every row; persistent grid (blocks_per_sm per SM, default max occupancy) or
    # grid_n blocks
    def __init__(self, table, UNR=4, ld=0, check=True, block=256, blocks_per_sm=None, grid_n=None):
        assert UNR in (2, 4, 8) and ld in (0, 1, 3) and block in (64, 128, 256)
        assert all(rb % 128 == 0 for rb in table.rb) and table.N < 2 ** 31
        self.UNR, self.ld, self.check = UNR, ld, check
        self._setup(1, table, 32, 1, UNR, ld, False, check, table.N, 1, block)
        nsm = torch.cuda.get_device_properties(0).multi_processor_count
        bps = blocks_per_sm or ext().occupancy(self.h, block)
        grid = int(grid_n) if grid_n else nsm * bps
        assert 1 <= grid < 2 ** 31
        ext().set_grid(self.h, grid)

# -------------------------------------------------------------------------------------------------------- references
def _fold_sum(w32):
    # w32: int32 tensor whose last dimension is a multiple of 4, consecutive groups of 4 = the 16-byte vectors read
    v = w32.reshape(-1, 4)
    f = (v[:, 0] ^ v[:, 1] ^ v[:, 2] ^ v[:, 3]).to(torch.int64) & M32
    return sum(int(c.sum().item()) for c in f.split(1 << 24)) & M64        # each chunk sum < 2^56, exact in int64

def reference(table, U, seed, S=None):
    # torch reference of Challenge: core.py's rows and unit offsets (numpy), gather of the unit's 32-bit words
    assert table.tensors is not None
    g, h = core._rows_and_hash(table, seed, S)
    first = np.array(table.first0, dtype=np.int64)
    m = np.searchsorted(first, g.astype(np.int64), side="right") - 1
    rb = np.array(table.rb, dtype=np.uint64)[m]
    off = ((h >> np.uint64(32)) % (rb // np.uint64(U))) * np.uint64(U)
    total = 0
    for mi in np.unique(m):
        sel = np.nonzero(m == mi)[0]
        t = table.tensors[mi]
        W = t.view(-1).view(torch.int32).view(table.rows[mi], table.rb[mi] // 4)
        local = torch.from_numpy(g[sel].astype(np.int64) - first[mi]).to(t.device)
        cols = (off[sel] // np.uint64(4)).astype(np.int64)[:, None] + np.arange(U // 4, dtype=np.int64)[None, :]
        total += _fold_sum(W[local[:, None], torch.from_numpy(cols).to(t.device)])
    return total & M64

def bulk_reference(table):
    assert table.tensors is not None
    return sum(_fold_sum(t.view(-1).view(torch.int32)) for t in table.tensors) & M64

# ------------------------------------------------------------------------------------------------- source hash
def module_hash():
    files = sorted(f for f in [f"{HERE}/core_ro.py"] + glob.glob(f"{HERE}/core_ro_*")
                   if os.path.isfile(f) and not f.endswith(("_notes.md", "_release.py"))
                   and not os.path.basename(f).startswith(("core_ro_bench", "core_ro_selftest")))
    hs = hashlib.sha256()
    for f in files:
        with open(f, "rb") as fh: hs.update(fh.read())
    return hs.hexdigest()


# ------------------------------------------------------------------------------- the configurations measure() times
# (name, U or None for bulk, kwargs); U = 64 and 128 are anchors against the ridge read-only kernels
CONFIGS = ([(f"ro_U32_T{T}_R{R}_ld{ld}_bps{b}", 32, dict(T=T, R=R, ld=ld, blocks_per_sm=b))
            for T, R, ld, b in ((1, 1, 5, None), (1, 1, 0, None), (1, 2, 5, None), (2, 1, 5, None), (2, 2, 5, None),
                                (1, 2, 5, 4), (1, 4, 5, 4), (2, 2, 5, 4), (2, 4, 5, 4))]
           + [(f"ro_U64_T{T}_R{R}_ld5_bps4", 64, dict(T=T, R=R, ld=5, blocks_per_sm=4)) for T, R in ((2, 2), (4, 2), (2, 4), (4, 4))]
           + [(f"ro_U128_T{T}_R{R}_ld5_bps4", 128, dict(T=T, R=R, ld=5, blocks_per_sm=4)) for T, R in ((4, 4), (8, 4), (4, 2), (8, 2))]
           + [(f"ro_bulk_UNR{u}_ld{ld}", None, dict(UNR=u, ld=ld)) for u in (2, 4, 8) for ld in (0, 1, 3)])

def make(tab, U, kw, check=True):
    return Bulk(tab, check=check, **kw) if U is None else Challenge(tab, U=U, check=check, **kw)

# ------------------------------------------------------------------------------------------------------------- check
def check():
    job = os.environ.get("SLURM_JOB_ID", "local"); h0 = module_hash()
    print(f"BRINGUP core_ro hash {h0[:12]}", flush=True)
    torch.manual_seed(0)
    small = [(40, 5120), (40, 5120), (8, 25600), (33, 5120), (40, 64), (7, 25600)]       # BF16; (40, 64): 128-byte rows
    big = [(160, 5120), (96, 25600)] * 6
    n = 0
    def one(obj, ref, label, seed):
        nonlocal n
        got = obj.response(seed); torch.cuda.synchronize(); err = obj.error(); n += 1
        if got != ref or err:
            print(f"FAIL {label} seed={seed}: {got} vs {ref} err={err}", flush=True); raise SystemExit(1)
    for name, shapes in (("small", small), ("big", big)):
        ts = [torch.randint(-2 ** 15, 2 ** 15, s, dtype=torch.int16, device="cuda").view(torch.bfloat16) for s in shapes]
        tab = core.Table(tensors=ts)
        for U in (32, 64, 128):
            refs = {(S, seed): reference(tab, U, seed, S) for S in (None, 1, 2, 37, 300, 1000) for seed in (1, -5)}
            for T in (t for t in (1, 2, 4, 8) if t <= U // 16):
                for R in (1, 2, 4):
                    for ld in (0, 5):
                        for chk in (True, False):
                            for S in (None, 1, 2, 37, 300, 1000):
                                for block, bps, gn in ((256, None, None), (128, 2, None), (64, None, 3)):
                                    if name == "big" and (ld, chk) != (5, True) and gn is None: continue
                                    ch = Challenge(tab, U=U, S=S, T=T, R=R, ld=ld, check=chk, block=block, blocks_per_sm=bps, grid_n=gn)
                                    for seed in (1, -5):
                                        one(ch, refs[(S, seed)], f"{name} U={U} T={T} R={R} ld={ld} chk={chk} S={S} block={block} bps={bps} grid={gn}", seed)
            print(f"{name} U={U}: {n} checks so far, 0 failures", flush=True)
        bref = bulk_reference(tab)
        for UNR in (2, 4, 8):
            for ld in (0, 1, 3):
                for chk in (True, False):
                    for block, bps, gn in ((256, None, None), (64, 1, None), (128, None, 5)):
                        b = Bulk(tab, UNR=UNR, ld=ld, check=chk, block=block, blocks_per_sm=bps, grid_n=gn)
                        one(b, bref, f"{name} bulk UNR={UNR} ld={ld} chk={chk} block={block} bps={bps} grid={gn}", 3)
        print(f"{name} bulk: {n} checks so far, 0 failures; sample {ch.info()} {b.info()}", flush=True)
        del tab, ts; torch.cuda.empty_cache()
    # every timed configuration once on the real table, through the exact launchers measure() times
    W = common.load_weights()
    mt = common.mlp_table(W)
    tab = core.Table(mt=mt, tensors=[W[k] for k in mt["keys"]])
    refs = {U: reference(tab, U, 11 + U) for U in (32, 64, 128)}
    bresp = None
    for name, U, kw in CONFIGS:
        for chk in (True, False):
            obj = make(tab, U, kw, check=chk)
            if U is None:
                got = obj.response(3); torch.cuda.synchronize(); err = obj.error(); n += 1
                if bresp is None: bresp = got
                if got != bresp or err: print(f"FAIL real {name} chk={chk}: {got} vs {bresp} err={err}", flush=True); raise SystemExit(1)
            else:
                one(obj, refs[U], f"real {name} chk={chk}", 11 + U)
    small3 = core.Table(tensors=[W[k] for k in mt["keys"][:3]])
    one(Bulk(small3), bulk_reference(small3), "real bulk, first 3 matrices", 3)
    print(f"real table: every timed configuration agrees ({n} checks in all)", flush=True)
    if module_hash() != h0: print("BRINGUP ABORTED: source changed during the run"); raise SystemExit(1)
    print("CHECK PASS")

# ----------------------------------------------------------------------------------------------------------- measure
def timed(name, launcher, U, rows, useful, tab, tag, extra=None, hash_name="none"):
    t = common.timeit(launcher.launch, repeats=30, warmup_ms=300)
    f = core.row_fields(t, useful); f["rows_per_s"] = rows / (t["mean_us"] * 1e-6)
    rec = dict(variant=name, unit_bytes=U, rows=rows, useful_bytes=useful, footprint_bytes=tab.n_bytes, data="real",
               load="idle", hash=hash_name, construction="read-only xor-fold" if hash_name == "none" else "nh-sum",
               tag=tag, **t, **f, **(extra or {}))
    common.log_row("core_ro", **rec)
    print(f"{name:40s} U={U!s:>4} mean {t['mean_us']:9.2f} sd {t['sd_us']:6.2f} min {t['min_us']:9.2f} us  "
          f"{f['GBps_useful']:8.1f} GB/s useful  {extra or ''}", flush=True)
    return t["mean_us"]

def measure(tag):
    t0 = time.time()
    W = common.load_weights()
    mt = common.mlp_table(W)
    tab = core.Table(mt=mt, tensors=[W[k] for k in mt["keys"]])
    N = tab.N
    refs = {U: reference(tab, U, 11 + U) for U in (32, 64, 128)}
    bref = bulk_reference(tab)
    print(f"table: {N} rows, {tab.n_bytes / 1e9:.2f} GB; references done ({time.time() - t0:.0f}s)", flush=True)
    best = {}
    for name, U, kw in CONFIGS:                                    # sweep, each configuration verified first
        obj = make(tab, U, kw)
        got = obj.response(3 if U is None else 11 + U)
        if got != (bref if U is None else refs[U]) or obj.error(): print(f"FAIL verify {name}", flush=True); continue
        us = timed(name, obj, U, N, tab.n_bytes if U is None else N * U, tab, tag, extra=obj.info())
        if U not in best or us < best[U][0]: best[U] = (us, name, kw)
    print("best per case:", {k: (round(v[0], 2), v[1]) for k, v in best.items()}, flush=True)
    for rep in ("_a", "_b"):                                       # final: best read-only next to core.py's NH defaults
        for U in (32, None, 64, 128):
            if U not in best: continue
            us, name, kw = best[U]
            obj = make(tab, U, kw)
            useful = tab.n_bytes if U is None else N * U
            timed(f"final_{name}{rep}", obj, U, N, useful, tab, tag, extra=obj.info())
            nh = core.Bulk(tab, UNR=4, ld=0, check=True) if U is None else core.Challenge(tab, U=U)
            timed(f"final_nh_core_{'bulk' if U is None else f'U{U}'}{rep}", nh, U, N, useful, tab, tag, extra=nh.info(), hash_name="nh")
    print(f"measure done ({time.time() - t0:.0f}s)")

if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "check": check()
    elif mode == "measure": measure(sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else "")
    else: raise SystemExit(f"unknown mode {mode}")

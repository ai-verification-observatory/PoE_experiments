# core: the sparse row-challenge kernel and the bulk-read reference (README.md), with slow references.
#
# Hash (same keyed function in challenge and bulk):
#   key        = mix64(seed + GOLD)                       (seed as uint64; mix64 = murmur3 fmix64)
#   row hash   h_g = mix64(key ^ (g * GOLD))              (g = global row index in the table)
#   challenge  unit u_g = (h_g >> 32) mod (row_bytes / U), offset = u_g * U   (in bounds by construction)
#   subset     slot i -> row g_i = (mix64(key ^ PICK ^ (i * PICKM)) >> 32) mod N   (with replacement)
#   word term  for the 8-byte word at word index j of row g, x = low 32 bits, y = high 32 bits (little endian):
#              a = lo32(h) + j*C1, b = hi32(h)*C3 + j*C2 (mod 2^32), term = (x + a mod 2^32) * (y + b mod 2^32)
#   response   = sum of terms over every word read, mod 2^64 (order independent; NH-style keyed hash)
# The challenge reads U bytes (U/8 words) per row; the bulk reference reads every word of every row.
import os, math
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = f"{HERE}/build/core"
M64, M32 = (1 << 64) - 1, (1 << 32) - 1
GOLD = 0x9E3779B97F4A7C15
PICK, PICKM = 0xD6E8FEB86659FD93, 0xA0761D6478BD642F
C1, C2, C3 = 0x9E3779B9, 0xC2B2AE35, 0x85EBCA6B
NSLOT = 64                       # accumulator slots (each in its own 128-byte line)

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
#define C1 0x9E3779B9u
#define C2 0xC2B2AE35u
#define C3 0x85EBCA6Bu
#define NSLOT 64
struct Mat { u64 base; u32 rb; u32 first; };

__host__ __device__ __forceinline__ u64 mix64(u64 x) {
  x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33; return x;
}
__device__ __forceinline__ u64 nh(u32 x, u32 y, u32 a, u32 b) { return (u64)(x + a) * (u64)(y + b); }

template <int LD> __device__ __forceinline__ uint4 ld16(const void* p) {
  uint4 r;
  if (LD == 0) asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  else if (LD == 1) asm("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  else if (LD == 2) asm("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  else if (LD == 3) asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  else if (LD == 4) asm("ld.global.nc.L1::no_allocate.L2::128B.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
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

// block sum -> slot atomics; the last block collects the slots, writes *out and resets slots and counter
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

// row challenge: T = U/16 threads per row, 16 bytes each; a warp covers RPW = 32/T rows per load instruction and
// R*RPW consecutive slots in all (R independent loads in flight per thread). Full mode: slot = global row.
template <int U, int T, int R, int LD, bool SUBSET, bool CHECK>
__global__ void __launch_bounds__(256) chal_kernel(const Mat* __restrict__ tab, const u32* __restrict__ first, int M,
    u32 nslots, u32 N, u64 key, u64* slots, u32* counter, u64* out, u32* err) {
  constexpr int RPW = 32 / T, V = U / (16 * T);      // rows per warp load; 16-byte vectors per thread per row
  const u32 lane = threadIdx.x & 31;
  const u32 sub = lane % T;
  const u32 wpb = blockDim.x >> 5, tile_rows = wpb * R * RPW;
  const u32 ntiles = (nslots + tile_rows - 1) / tile_rows;
  int m = -1; u32 mf = 0, mn = 0, mrb = 0; u64 mb = 0;
  u64 sum = 0;
  // block tiles in address order; grid = ntiles (one-shot) or fewer (persistent: blocks stride over tiles)
  for (u32 tile = blockIdx.x; tile < ntiles; tile += gridDim.x) {
  const u32 s0 = (tile * wpb + (threadIdx.x >> 5)) * (R * RPW) + lane / T;
  uint4 v[R][V]; u64 hv[R]; u32 jv[R]; bool ok[R];
  #pragma unroll
  for (int k = 0; k < R; k++) {
    const u32 s = s0 + k * RPW;
    #pragma unroll
    for (int i = 0; i < V; i++) v[k][i] = make_uint4(0, 0, 0, 0);
    hv[k] = 0; jv[k] = 0;
    ok[k] = s < nslots;
    if (ok[k]) {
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
        if (bad) { atomicOr(err, 1u); ok[k] = false; }
      }
      if (ok[k]) {
        const char* p = (const char*)mb + (u64)(g - mf) * mrb + off;
        #pragma unroll
        for (int i = 0; i < V; i++) v[k][i] = ld16<LD>(p + 16 * i);
      }
      hv[k] = h; jv[k] = off >> 3;
    }
  }
  #pragma unroll
  for (int k = 0; k < R; k++) {
    if (ok[k]) {
      const u32 hl = (u32)hv[k], hh = (u32)(hv[k] >> 32) * C3;
      #pragma unroll
      for (int i = 0; i < V; i++) {
        const u32 j = jv[k] + 2 * i;
        sum += nh(v[k][i].x, v[k][i].y, hl + j * C1, hh + j * C2) + nh(v[k][i].z, v[k][i].w, hl + (j + 1) * C1, hh + (j + 1) * C2);
      }
    }
  }
  }
  block_finish(sum, slots, counter, out);
}

// bulk reference: every word of every row; warps stride over rows, a warp reads its row in 512-byte steps, UNR loads
// in flight per thread
template <int UNR, int LD, bool CHECK>
__global__ void __launch_bounds__(256) bulk_kernel(const Mat* __restrict__ tab, const u32* __restrict__ first, int M,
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
      if ((g < mf) | (g >= mn) | (mf != __ldg(first + m))) { atomicOr(err, 2u); continue; }
    }
    const u64 h = mix64(key ^ ((u64)g * GOLD));
    const u32 hl = (u32)h, hh = (u32)(h >> 32) * C3;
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
      for (int k = 0; k < UNR; k++) {
        const u32 idx = i + k * 32;
        if (idx < n16) {
          const u32 j = idx * 2;
          sum += nh(v[k].x, v[k].y, hl + j * C1, hh + j * C2) + nh(v[k].z, v[k].w, hl + (j + 1) * C1, hh + (j + 1) * C2);
        }
      }
    }
  }
  block_finish(sum, slots, counter, out);
}

typedef void (*KFn)(const Mat*, const u32*, int, u32, u32, u64, u64*, u32*, u64*, u32*);

template <int U, int T, int R, int LD> KFn pick_c(bool subset, bool check) {
  if (subset) return check ? chal_kernel<U, T, R, LD, true, true> : chal_kernel<U, T, R, LD, true, false>;
  return check ? chal_kernel<U, T, R, LD, false, true> : chal_kernel<U, T, R, LD, false, false>;
}
template <int U, int R> KFn pick_ld(int ld, bool subset, bool check) {
  constexpr int T = U / 16;
  switch (ld) { case 0: return pick_c<U, T, R, 0>(subset, check); case 1: return pick_c<U, T, R, 1>(subset, check);
                case 2: return pick_c<U, T, R, 2>(subset, check); case 3: return pick_c<U, T, R, 3>(subset, check);
                case 4: return pick_c<U, T, R, 4>(subset, check); case 5: return pick_c<U, T, R, 5>(subset, check);
                default: return nullptr; }
}
template <int U, int T> KFn pick_t(int r, int ld, bool subset, bool check) {
  if (ld == 0) switch (r) { case 1: return pick_c<U, T, 1, 0>(subset, check); case 2: return pick_c<U, T, 2, 0>(subset, check);
                            case 4: return pick_c<U, T, 4, 0>(subset, check); default: return nullptr; }
  switch (r) { case 1: return pick_c<U, T, 1, 5>(subset, check); case 2: return pick_c<U, T, 2, 5>(subset, check);
               case 4: return pick_c<U, T, 4, 5>(subset, check); default: return nullptr; }
}
template <int U> KFn pick_r(int t, int r, int ld, bool subset, bool check) {
  if (t < U / 16) {       // fewer threads per row (U/(16t) loads per thread and row): flavours 0 and 5, R <= 4
    if (ld != 0 && ld != 5) return nullptr;
    if (t == 1) return pick_t<U, 1>(r, ld, subset, check);
    if (t == 2) return pick_t<U, (U / 16 > 2 ? 2 : 1)>(r, ld, subset, check);
    if (t == 4) return pick_t<U, (U / 16 > 4 ? 4 : 1)>(r, ld, subset, check);
    return nullptr;
  }
  if (t != U / 16) return nullptr;
  switch (r) { case 1: return pick_ld<U, 1>(ld, subset, check); case 2: return pick_ld<U, 2>(ld, subset, check);
               case 4: return pick_ld<U, 4>(ld, subset, check); case 8: return pick_ld<U, 8>(ld, subset, check);
               default: return nullptr; }
}
template <int UNR> KFn pick_b(int ld, bool check) {
  switch (ld) { case 0: return check ? bulk_kernel<UNR, 0, true> : bulk_kernel<UNR, 0, false>;
                case 1: return check ? bulk_kernel<UNR, 1, true> : bulk_kernel<UNR, 1, false>;
                default: return check ? bulk_kernel<UNR, 3, true> : bulk_kernel<UNR, 3, false>; }
}

struct Cfg { KFn fn; const Mat* tab; const u32* first; int M; u32 nslots, N; u64* slots; u32* counter; u64* out; u32* err;
             int grid, block; };
static std::vector<Cfg> cfgs;

// kind 0: challenge (U, T = threads per row, R = rows per thread, ld = load flavour, subset, check); kind 1: bulk (R = UNR)
int64_t make_cfg(int64_t kind, int64_t U, int64_t T, int64_t R, int64_t ld, int64_t subset, int64_t check, int64_t tab,
                 int64_t first, int64_t M, int64_t nslots, int64_t N, int64_t scratch, int64_t grid, int64_t block) {
  KFn fn = nullptr;
  if (kind == 0) {
    if (U == 32) fn = pick_r<32>(T, R, ld, subset, check);
    else if (U == 64) fn = pick_r<64>(T, R, ld, subset, check);
    else if (U == 128) fn = pick_r<128>(T, R, ld, subset, check);
  } else {
    if (R == 2) fn = pick_b<2>(ld, check); else if (R == 4) fn = pick_b<4>(ld, check);
    else if (R == 8) fn = pick_b<8>(ld, check);
  }
  TORCH_CHECK(fn != nullptr, "core: no kernel for this configuration");
  TORCH_CHECK(block == 256 || block == 128 || block == 64, "core: block must be 64, 128 or 256");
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
void set_grid(int64_t h, int64_t grid) { cfgs[h].grid = (int)grid; }
int64_t l2_fetch(int64_t set) {   // set >= 0: cudaLimitMaxL2FetchGranularity := set; returns the current value
  if (set >= 0) TORCH_CHECK(cudaDeviceSetLimit(cudaLimitMaxL2FetchGranularity, (size_t)set) == cudaSuccess, "set limit");
  size_t v = 0; cudaDeviceGetLimit(&v, cudaLimitMaxL2FetchGranularity); return (int64_t)v;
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
int64_t l2_fetch(int64_t set);
"""

_ext = None
def ext():
    global _ext
    if _ext is None:
        from torch.utils.cpp_extension import load_inline
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
        import hashlib
        tag = hashlib.sha1((CUDA_SRC + CPP_DECL).encode()).hexdigest()[:10]    # one build per source version
        bdir = f"{BUILD}/{tag}"
        os.makedirs(bdir, exist_ok=True)
        _ext = load_inline(name=f"core_ext_{tag}", cpp_sources=CPP_DECL, cuda_sources=CUDA_SRC,
                           functions=["make_cfg", "launch", "cfg_info", "occupancy", "set_grid", "l2_fetch"],
                           extra_cuda_cflags=["-O3", "-std=c++20"], build_directory=bdir, verbose=False)
    return _ext

# ------------------------------------------------------------------------------------------------------------- table
class Table:
    # the matrices a challenge covers, host-checked: from common.mlp_table(weights) (mt) and/or a list of 2-D contiguous
    # tensors in table order (needed by the references; any dtype, rows of row_bytes % 128 == 0, 256-byte aligned)
    def __init__(self, mt=None, tensors=None):
        if mt is not None:
            base = [int(x) for x in mt["base"].cpu().tolist()]
            rows = [int(x) for x in mt["rows"].cpu().tolist()]
            rb = [int(x) for x in mt["row_bytes"].cpu().tolist()]
            first = [int(x) for x in mt["first_row"].cpu().tolist()]
        else:
            assert tensors is not None
            base = [t.data_ptr() for t in tensors]; rows = [t.shape[0] for t in tensors]
            rb = [t.shape[1] * t.element_size() for t in tensors]
            first = [0]
            for r in rows[:-1]: first.append(first[-1] + r)
        M = len(base)
        assert M >= 1 and len(rows) == len(rb) == len(first) == M
        assert first[0] == 0
        for m in range(M):
            assert rows[m] >= 1 and rb[m] >= 128 and rb[m] % 128 == 0 and rb[m] < 2 ** 31, m
            assert base[m] > 0 and base[m] % 256 == 0, m
            if m: assert first[m] == first[m - 1] + rows[m - 1], m
        N = first[-1] + rows[-1]
        assert N < 2 ** 31
        if tensors is not None:
            assert len(tensors) == M
            for m, t in enumerate(tensors):
                assert t.is_cuda and t.dim() == 2 and t.is_contiguous(), m
                assert t.data_ptr() == base[m] and t.shape[0] == rows[m] and t.shape[1] * t.element_size() == rb[m], m
        self.tensors = list(tensors) if tensors is not None else None
        self.base, self.rows, self.rb, self.first0 = base, rows, rb, first
        self.M, self.N = M, N
        self.n_bytes = sum(r * b for r, b in zip(rows, rb))
        mats = np.zeros((M, 2), dtype=np.uint64)
        mats[:, 0] = np.array(base, dtype=np.uint64)
        mats[:, 1] = np.array(rb, dtype=np.uint64) | (np.array(first, dtype=np.uint64) << np.uint64(32))
        self.mats = torch.from_numpy(mats.view(np.int64)).to("cuda")                     # struct Mat {base; rb; first}
        self.first = torch.tensor(first + [N], dtype=torch.int32, device="cuda")       # M+1 entries, sentinel N

# --------------------------------------------------------------------------------------------------------- launchers
class _Launcher:
    def _setup(self, kind, table, U, T, R, ld, subset, check, nslots, grid, block):
        self.table = table
        self.scratch = torch.zeros(NSLOT * 16 + 16, dtype=torch.int64, device="cuda")  # slots, counter, out, err
        self.h = ext().make_cfg(kind, U, T, R, ld, int(subset), int(check), table.mats.data_ptr(), table.first.data_ptr(),
                                table.M, nslots, table.N, self.scratch.data_ptr(), grid, block)
        self.out = self.scratch[NSLOT * 16 + 1: NSLOT * 16 + 2]
        self._launch = ext().launch
        h = self.h
        self.launch = lambda seed: _launch_fast(h, seed)   # enqueue one challenge (for timing); response in self.out

    def __call__(self, seed):
        # enqueue on the current stream; returns (response tensor int64[1] holding the uint64, this launcher's error flag
        # tensor int64[1]); the tensors are reused by the next call
        self._launch(self.h, seed)
        return self.out, self.scratch[NSLOT * 16 + 2: NSLOT * 16 + 3]

    def response(self, seed):
        self._launch(self.h, seed)
        return int(self.out.item()) & M64

    def error(self):
        return int(self.scratch[NSLOT * 16 + 2].item()) & M32

    def clear_error(self):
        self.scratch[NSLOT * 16 + 2].zero_()

    def info(self):
        regs, nb, grid, block = ext().cfg_info(self.h)
        return dict(regs=regs, blocks_per_sm=nb, grid=grid, block=block)

def _launch_fast(h, seed):
    _ext.launch(h, seed)

# best tested configuration per U (filled from the explore runs); used for every argument left None
# (explore3, job 3447: U=32 T1 R1 ld5 one-shot 125.8 us; U=64 T2 R2 ld5 bps4 128.8 us; U=128 T4 R4 ld5 bps4 180.8 us)
DEFAULTS = {32: dict(T=1, R=1, ld=5), 64: dict(T=2, R=2, ld=5, bps=4), 128: dict(T=4, R=4, ld=5, bps=4)}

class Challenge(_Launcher):
    # row challenge over `table` (Table): unit U in {32, 64, 128} bytes; S = None (every row) or the number of rows
    # drawn (with replacement) by a hash of the seed; R rows per thread (1, 2, 4, 8); ld = load flavour (0: ld.global.nc
    # L1::no_allocate, 1: ld.global, 2: ld.global.cg, 3: ld.global.cs, 4: as 0 with .L2::128B, 5: as 0 with an L2
    # evict_first cache policy); T = threads per row (U/16, default, or 1); check: bounds-checked indexing with error flag
    def __init__(self, table, U=32, S=None, R=None, ld=None, check=True, block=None, T=None, blocks_per_sm=None,
                 grid_n=None):
        d = DEFAULTS[U]
        R = R if R is not None else d["R"]; ld = ld if ld is not None else d["ld"]; T = T or d["T"]
        block = block or d.get("block", 256)
        blocks_per_sm = blocks_per_sm if blocks_per_sm is not None else d.get("bps")
        assert U in (32, 64, 128) and R in (1, 2, 4, 8) and block in (64, 128, 256) and T in (1, 2, 4, 8) and T <= U // 16
        if T < U // 16: assert ld in (0, 5) and R in (1, 2, 4)
        assert all(rb % U == 0 for rb in table.rb)
        nslots = table.N if S is None else int(S)
        assert 1 <= nslots < 2 ** 31
        rows_per_block = (block // 32) * R * (32 // T)
        grid = -(-nslots // rows_per_block)            # one-shot: one block per tile
        if blocks_per_sm:                              # persistent: blocks_per_sm x SMs blocks stride over the tiles
            grid = min(grid, blocks_per_sm * torch.cuda.get_device_properties(0).multi_processor_count)
        if grid_n: grid = min(grid, int(grid_n))         # explicit grid (tests of the striding path)
        assert grid < 2 ** 31
        self.U, self.S, self.R, self.ld, self.check, self.nslots, self.T = U, S, R, ld, check, nslots, T
        self._setup(0, table, U, T, R, ld, S is not None, check, nslots, grid, block)

class Bulk(_Launcher):
    # bulk reference: the same keyed hash over every byte of every row of `table`; persistent grid (blocks_per_sm per SM)
    def __init__(self, table, UNR=4, ld=0, check=True, block=256, blocks_per_sm=None):
        assert UNR in (2, 4, 8)
        self.UNR, self.ld, self.check = UNR, ld, check
        assert ld in (0, 1, 3)
        self._setup(1, table, 32, 2, UNR, ld, False, check, table.N, 1, block)
        nsm = torch.cuda.get_device_properties(0).multi_processor_count
        bps = blocks_per_sm or ext().occupancy(self.h, block)
        ext().set_grid(self.h, nsm * bps)

def l2_fetch(set=-1):
    # cudaLimitMaxL2FetchGranularity (bytes): set if set >= 0; returns the current value
    return ext().l2_fetch(set)

# -------------------------------------------------------------------------------------------------------- references
def _mix64_np(x):
    x = x ^ (x >> np.uint64(33)); x = x * np.uint64(0xff51afd7ed558ccd)
    x = x ^ (x >> np.uint64(33)); x = x * np.uint64(0xc4ceb9fe1a85ec53)
    return x ^ (x >> np.uint64(33))

def key_of(seed):
    x = (seed + GOLD) & M64
    for c in (0xff51afd7ed558ccd, 0xc4ceb9fe1a85ec53):
        x ^= x >> 33; x = (x * c) & M64
    return x ^ (x >> 33)

def _rows_and_hash(table, seed, S):
    key = np.uint64(key_of(seed))
    if S is None:
        g = np.arange(table.N, dtype=np.uint64)
    else:
        i = np.arange(S, dtype=np.uint64)
        g = (_mix64_np(key ^ np.uint64(PICK) ^ (i * np.uint64(PICKM))) >> np.uint64(32)) % np.uint64(table.N)
    h = _mix64_np(key ^ (g * np.uint64(GOLD)))
    return g, h

def _terms_sum(W, j, h):
    # W: uint64 words [n, k]; j: word indices [n, k]; h: row hashes [n]
    m32 = np.uint64(M32)
    x, y = W & m32, W >> np.uint64(32)
    a = ((h & m32)[:, None] + j * np.uint64(C1)) & m32
    b = (((h >> np.uint64(32)) * np.uint64(C3))[:, None] + j * np.uint64(C2)) & m32
    t = ((x + a) & m32) * ((y + b) & m32)
    return int(t.sum(dtype=np.uint64))

def reference(table, U, seed, S=None):
    # slow reference of Challenge: numpy row/offset hashes, torch gather of the words from the table's tensors
    assert table.tensors is not None
    g, h = _rows_and_hash(table, seed, S)
    first = np.array(table.first0, dtype=np.int64)
    m = np.searchsorted(first, g.astype(np.int64), side="right") - 1
    rb = np.array(table.rb, dtype=np.uint64)[m]
    u = (h >> np.uint64(32)) % (rb // np.uint64(U))
    off = u * np.uint64(U)
    total = 0
    for mi in np.unique(m):
        sel = np.nonzero(m == mi)[0]
        t = table.tensors[mi]
        W = t.view(-1).view(torch.int64).view(table.rows[mi], table.rb[mi] // 8)
        local = torch.from_numpy((g[sel].astype(np.int64) - first[mi])).to(t.device)
        cols = (off[sel] // np.uint64(8)).astype(np.int64)[:, None] + np.arange(U // 8, dtype=np.int64)[None, :]
        Wd = W[local[:, None], torch.from_numpy(cols).to(t.device)].cpu().numpy().view(np.uint64)
        total += _terms_sum(Wd, cols.astype(np.uint64), h[sel])
    return total & M64

def bulk_reference(table, seed, rows_per_chunk=4096):
    assert table.tensors is not None
    key = np.uint64(key_of(seed))
    total = 0
    for mi, t in enumerate(table.tensors):
        W = t.view(-1).view(torch.int64).view(table.rows[mi], table.rb[mi] // 8)
        nw = table.rb[mi] // 8
        for r0 in range(0, table.rows[mi], rows_per_chunk):
            r1 = min(r0 + rows_per_chunk, table.rows[mi])
            g = np.arange(table.first0[mi] + r0, table.first0[mi] + r1, dtype=np.uint64)
            h = _mix64_np(key ^ (g * np.uint64(GOLD)))
            Wd = W[r0:r1].cpu().numpy().view(np.uint64)
            j = np.broadcast_to(np.arange(nw, dtype=np.uint64)[None, :], Wd.shape)
            total += _terms_sum(Wd, j, h)
    return total & M64

# ----------------------------------------------------------------------------------------------------------- metrics
def row_fields(t, useful_bytes):
    s = t["mean_us"] * 1e-6
    return dict(GBps_useful=useful_bytes / s / 1e9, sectors_per_s=useful_bytes / 32 / s, frac_peak=useful_bytes / s / 3.35e12)

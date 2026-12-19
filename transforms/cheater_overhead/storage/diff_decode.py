# Decode speed of the cheater's correction stream. The writeup's T_cheat counts
# the corrections (e = 0.3 B per weight, format B of diff_roundtrip.py) only as bytes; is decoding them on a GPU as
# fast as the honest prover's read of the declared MXFP4 weights? H100, the real streams of Qwen3-8B's MLP weights
# (MXFP4 x MXFP4 rebuild vs GPTQ, chunks of 256; exported by diff_export.py), three kernels over all 108 MLP tensors:
#   read      the honest read: the declared 4-bit codes and E8M0 exponents (4.25 bits per weight), folded into a sum
#   decode2   the decoder, the cheater's own codes and RTN exponents read from memory (a real cheater has them on chip
#             from its rebuild, so this reads 4.25 bits per weight more than it would): output = the declared codes
#   decode3   the same decoder with the cheater's codes made up in registers: only the correction streams are read;
#             the decode's own cost (its output is not the declared codes, so it is checked only through decode2)
# The decoder, per warp of 1024 weights (4 chunks; lane = one 32-weight block): the flag word, a prefix popcount over the
# chunk's lanes for the rank in the sign stream, a 64-bit window of sign bits, a table-driven bit deposit (pdep) of the
# signs onto the flagged weights, the +-1 magnitude steps on 8 codes per 32-bit word at once, the scale symbol, then the
# escapes of the 4 chunks through a per-warp shared buffer. Correctness: decode2 with stores must give the declared codes
# and exponents bit for bit on every tensor, and its folded sum must equal the honest read's.
# From the repository root (PYTHONPATH=.; one H100; after diff_export.py):
#   python transforms/cheater_overhead/storage/diff_decode.py check      bring-up (optionally under compute-sanitizer first):
#                                     synthetic tensors and the first two exported tensors, every kernel and grid mode
#   python transforms/cheater_overhead/storage/diff_decode.py measure [--tag T]   every exported tensor: verify, then time the
#                                     three kernels interleaved
import os, sys, json, time, glob, hashlib
import torch
import diff_reference as R

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = f"{HERE}/build/diff_decode"
RESULTS = f"{HERE}/results/decode"
NF, NSLOT, MAXT, NPDEP = 31, 64, 128, 6561
M64 = (1 << 64) - 1

CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <stdint.h>
typedef unsigned long long u64; typedef unsigned int u32; typedef unsigned short u16; typedef unsigned char u8;
#define NF 31
#define NSLOT 64
#define MAXT 128
#define NPDEP 6561
#define FULL 0xffffffffu

struct Tc {   // the fields of the current tensor (descriptor row of NF u64, see diff_decode.py Data)
  const u32 *flags, *sbits, *sabs, *srel, *esc, *eabs, *erel, *scale, *sesc; const uint4 *cheat, *decl; const u8 *ea, *ed;
  uint4* out; u8* oute;
  u32 flags_w, sbits_w, sbits_n, sabs_w, srel_w, esc_w, esc_n, eabs_w, erel_w, scale_w, sesc_w, sesc_n, sesc_lb, sesc_width;
  u32 n, g0, nchunks, nblk;
};

__device__ __forceinline__ void load_t(const u64* __restrict__ T, int ti, Tc& t) {
  const u64* r = T + (u64)ti * NF;
  t.flags = (const u32*)r[0]; t.flags_w = (u32)r[1]; t.sbits = (const u32*)r[2]; t.sbits_w = (u32)r[3]; t.sbits_n = (u32)r[4];
  t.sabs = (const u32*)r[5]; t.sabs_w = (u32)r[6]; t.srel = (const u32*)r[7]; t.srel_w = (u32)r[8];
  t.esc = (const u32*)r[9]; t.esc_w = (u32)r[10]; t.esc_n = (u32)r[11]; t.eabs = (const u32*)r[12]; t.eabs_w = (u32)r[13];
  t.erel = (const u32*)r[14]; t.erel_w = (u32)r[15]; t.scale = (const u32*)r[16]; t.scale_w = (u32)r[17];
  t.sesc = (const u32*)r[18]; t.sesc_w = (u32)r[19]; t.sesc_n = (u32)r[20]; t.sesc_lb = (u32)r[21]; t.sesc_width = (u32)r[22];
  t.cheat = (const uint4*)r[23]; t.ea = (const u8*)r[24]; t.decl = (const uint4*)r[25]; t.ed = (const u8*)r[26];
  t.out = (uint4*)r[27]; t.oute = (u8*)r[28]; t.n = (u32)r[29]; t.g0 = (u32)r[30];
  t.nchunks = t.n >> 8; t.nblk = t.n >> 5;
}

// word i of a stream of nw words (index clamped: in bounds whatever the data says)
__device__ __forceinline__ u32 ldw(const u32* p, u32 i, u32 nw) { return __ldg(p + min(i, nw - 1u)); }
// `width` (<= 32) bits at bit `pos` of a packed little-endian stream of nw words (a two-word window)
__device__ __forceinline__ u32 field(const u32* p, u32 nw, u64 pos, u32 width) {
  const u32 wi = (u32)(pos >> 5);
  const u64 v = (((u64)ldw(p, wi + 1u, nw) << 32) | ldw(p, wi, nw)) >> (pos & 31);
  return width >= 32 ? (u32)v : ((u32)v & ((1u << width) - 1u));
}

__device__ __forceinline__ int find_t(const u32* s_g0, int nt, u32 g) {
  int lo = 0, hi = nt;
  while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if (s_g0[mid] <= g) lo = mid; else hi = mid; }
  return lo;
}

__device__ __forceinline__ void finish(u64 sum, u64* slots, u32 warp) {
  #pragma unroll
  for (int d = 16; d > 0; d >>= 1) sum += __shfl_xor_sync(FULL, sum, d);
  if ((threadIdx.x & 31) == 0) atomicAdd(&slots[((blockIdx.x * (blockDim.x >> 5) + warp) % NSLOT) * 16], sum);
}

// MODE 2: the cheater's codes and RTN exponents from memory; MODE 3: made up in registers. STORE: write the decoded
// codes and exponents (else fold them into the sum). CHECK: stream consistency checks with an error flag.
template <int MODE, bool STORE, bool CHECK>
__global__ void __launch_bounds__(256) decode_b(const u64* __restrict__ T, int nt, u32 total_groups,
                                                const u32* __restrict__ lut, u64* slots, u32* err) {
  __shared__ u32 s_spread[256]; __shared__ u16 s_off[256]; __shared__ u8 s_pdep[NPDEP + 3]; __shared__ u32 s_g0[MAXT + 1];
  __shared__ __align__(16) u32 s_buf[8][128];
  for (int i = threadIdx.x; i < 256; i += blockDim.x) { s_spread[i] = lut[i]; s_off[i] = (u16)lut[256 + i]; }
  for (int i = threadIdx.x; i < NPDEP; i += blockDim.x) s_pdep[i] = (u8)(lut[512 + (i >> 2)] >> ((i & 3) * 8));
  for (int i = threadIdx.x; i <= nt; i += blockDim.x) s_g0[i] = i < nt ? (u32)T[(u64)i * NF + 30] : total_groups;
  __syncthreads();
  const u32 lane = threadIdx.x & 31, warp = threadIdx.x >> 5, q = lane >> 3, sub = lane & 7;
  const u32 nw = gridDim.x * (blockDim.x >> 5);
  u32* buf = s_buf[warp];
  u64 sum = 0; int ti = -1; Tc t;
  for (u32 g = blockIdx.x * (blockDim.x >> 5) + warp; g < total_groups; g += nw) {
    if (ti < 0 || g < s_g0[ti] || g >= s_g0[ti + 1]) { ti = find_t(s_g0, nt, g); load_t(T, ti, t); }
    const u32 lg = g - t.g0, blk = lg * 32 + lane, ci = lg * 4 + q;
    // 1. flags; rank of this lane's first flagged weight among its chunk's flagged weights
    const u32 f = ldw(t.flags, blk, t.flags_w), p = __popc(f);
    u32 x = p;
    #pragma unroll
    for (int d = 1; d < 8; d <<= 1) { const u32 y = __shfl_up_sync(FULL, x, d, 8); if (sub >= (u32)d) x += y; }
    // 2. this lane's sign bits: chunk start (32-bit superblock start + 13-bit offset) + rank
    const u64 pos = (u64)ldw(t.sabs, ci >> 4, t.sabs_w) + field(t.srel, t.srel_w, (u64)ci * 13, 13) + (x - p);
    u32 s = field(t.sbits, t.sbits_w, pos, 32);
    if (CHECK && pos + p > (u64)t.sbits_n) atomicOr(err, 1u);
    // 3. deposit the sign bits onto the flagged weights, a byte at a time (table of 3^8 entries): M = steps down
    u32 M = 0;
    #pragma unroll
    for (int k = 0; k < 4; k++) {
      const u32 fb = (f >> (8 * k)) & 0xFFu, c = __popc(fb);
      M |= (u32)s_pdep[s_off[fb] + (s & ((1u << c) - 1u))] << (8 * k);
      s >>= c;
    }
    const u32 inc = f & ~M, dec = f & M;
    // 4. the cheater's codes, 8 per word (sign bit 3, magnitude 0-2), stepped +-1 in magnitude: up from 7 stays 7,
    //    down from 0 is 1 with the sign flipped
    uint4 cv;
    if (MODE == 2) cv = __ldg(t.cheat + min(blk, t.nblk - 1u));
    else { const u32 h = blk * 0x9E3779B1u; cv = make_uint4(h, h ^ 0x6B43A9B5u, h + 0x2545F491u, h * 3u); }
    u32 w[4] = {cv.x, cv.y, cv.z, cv.w};
    #pragma unroll
    for (int k = 0; k < 4; k++) {
      const u32 ik = s_spread[(inc >> (8 * k)) & 0xFFu], dk = s_spread[(dec >> (8 * k)) & 0xFFu];
      const u32 mag = w[k] & 0x77777777u, sg = w[k] & 0x88888888u;
      const u32 nz = (mag | (mag >> 1) | (mag >> 2)) & 0x11111111u;
      const u32 dz = dk & ~nz;
      u32 m2 = mag + ik - (dk & nz) + dz;
      m2 -= (m2 >> 3) & 0x11111111u;
      buf[lane * 4 + k] = (m2 & 0x77777777u) | (sg ^ (dz << 3));
    }
    // 5. scale exponent (+127) of this lane's block: 2-bit symbol, or an escape from the sorted global list
    const u32 sym = (ldw(t.scale, blk >> 4, t.scale_w) >> ((blk & 15) * 2)) & 3u;
    u32 e = (MODE == 2 ? (u32)__ldg(t.ea + min(blk, t.nblk - 1u)) : 120u + (blk & 7u)) + (sym == 1u) - (sym == 2u);
    if (sym == 3u) {
      u32 lo = 0, hi = t.sesc_n; bool found = false;
      const u32 kmask = (1u << t.sesc_lb) - 1u;
      while (lo < hi) {
        const u32 mid = (lo + hi) >> 1, ent = field(t.sesc, t.sesc_w, (u64)mid * t.sesc_width, t.sesc_width);
        if ((ent & kmask) == blk) { e = ent >> t.sesc_lb; found = true; break; }
        if ((ent & kmask) < blk) lo = mid + 1; else hi = mid;
      }
      if (CHECK && !found) atomicOr(err, 2u);
    }
    __syncwarp();
    // 6. escapes of the warp's 4 chunks (entries in chunk order): whole 4-bit codes at (chunk, position)
    u32 st = 0;
    if (lane <= 4) {
      const u32 c = lg * 4 + lane;
      st = c < t.nchunks ? ldw(t.eabs, c >> 4, t.eabs_w) + field(t.erel, t.erel_w, (u64)c * 13, 13) : t.esc_n;
    }
    const u32 st0 = __shfl_sync(FULL, st, 0), st1 = __shfl_sync(FULL, st, 1), st2 = __shfl_sync(FULL, st, 2),
              st3 = __shfl_sync(FULL, st, 3), st4 = __shfl_sync(FULL, st, 4);
    if (CHECK && (st1 < st0 || st2 < st1 || st3 < st2 || st4 < st3 || st4 > t.esc_n)) atomicOr(err, 4u);
    const u32 lim = min(st4, t.esc_n);
    for (u32 k = st0 + lane; k < lim; k += 32) {
      const u32 ent = field(t.esc, t.esc_w, (u64)k * 12, 12);
      const u32 wi = ((u32)(k >= st1) + (u32)(k >= st2) + (u32)(k >= st3)) * 256u + (ent & 255u);   // < 1024
      const u32 sh = (wi & 7u) * 4u;
      atomicAnd(&buf[wi >> 3], ~(0xFu << sh)); atomicOr(&buf[wi >> 3], (ent >> 8) << sh);
    }
    __syncwarp();
    // 7. output
    const uint4 o = *reinterpret_cast<const uint4*>(&buf[lane * 4]);
    if (STORE) { const u32 b = min(blk, t.nblk - 1u); t.out[b] = o; t.oute[b] = (u8)e; }
    else sum += (u64)(o.x ^ o.y ^ o.z ^ o.w) + e;
    __syncwarp();
  }
  finish(sum, slots, warp);
}

// the honest read: the declared codes and exponents, folded as decode_b folds its output
template <bool CHECK>
__global__ void __launch_bounds__(256) read_decl(const u64* __restrict__ T, int nt, u32 total_groups,
                                                 const u32* __restrict__ lut, u64* slots, u32* err) {
  __shared__ u32 s_g0[MAXT + 1];
  for (int i = threadIdx.x; i <= nt; i += blockDim.x) s_g0[i] = i < nt ? (u32)T[(u64)i * NF + 30] : total_groups;
  __syncthreads();
  const u32 lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = gridDim.x * (blockDim.x >> 5);
  u64 sum = 0; int ti = -1; Tc t;
  for (u32 g = blockIdx.x * (blockDim.x >> 5) + warp; g < total_groups; g += nw) {
    if (ti < 0 || g < s_g0[ti] || g >= s_g0[ti + 1]) { ti = find_t(s_g0, nt, g); load_t(T, ti, t); }
    const u32 blk = (g - t.g0) * 32 + lane;
    if (CHECK && blk >= t.nblk) atomicOr(err, 8u);
    const u32 b = min(blk, t.nblk - 1u);
    const uint4 v = __ldg(t.decl + b);
    sum += (u64)(v.x ^ v.y ^ v.z ^ v.w) + (u32)__ldg(t.ed + b);
  }
  finish(sum, slots, warp);
}

typedef void (*KFn)(const u64*, int, u32, const u32*, u64*, u32*);
static KFn pick(int kind, int mode, bool store, bool check) {
  if (kind == 0) return check ? read_decl<true> : read_decl<false>;
  if (mode == 2) {
    if (store) return check ? decode_b<2, true, true> : decode_b<2, true, false>;
    return check ? decode_b<2, false, true> : decode_b<2, false, false>;
  }
  if (mode == 3) return check ? decode_b<3, false, true> : decode_b<3, false, false>;
  return nullptr;
}

void launch(int64_t kind, int64_t mode, int64_t store, int64_t check, int64_t T, int64_t nt, int64_t total_groups,
            int64_t lut, int64_t slots, int64_t err, int64_t grid, int64_t block) {
  KFn fn = pick((int)kind, (int)mode, store != 0, check != 0);
  TORCH_CHECK(fn != nullptr, "diff_decode: no such kernel");
  TORCH_CHECK(block == 256 || block == 128, "diff_decode: block must be 128 or 256");
  TORCH_CHECK(nt >= 1 && nt <= MAXT && grid >= 1 && grid < (1LL << 31), "diff_decode: bad nt or grid");
  fn<<<(int)grid, (int)block, 0, at::cuda::getCurrentCUDAStream()>>>((const u64*)T, (int)nt, (u32)total_groups,
      (const u32*)lut, (u64*)slots, (u32*)err);
}

std::vector<int64_t> info(int64_t kind, int64_t mode, int64_t store, int64_t check, int64_t block) {
  KFn fn = pick((int)kind, (int)mode, store != 0, check != 0);
  TORCH_CHECK(fn != nullptr, "diff_decode: no such kernel");
  cudaFuncAttributes a; cudaFuncGetAttributes(&a, (const void*)fn);
  int nb = 0; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, (const void*)fn, (int)block, 0);
  return {a.numRegs, nb, (int64_t)a.sharedSizeBytes};
}
"""

CPP_DECL = r"""
#include <vector>
void launch(int64_t kind, int64_t mode, int64_t store, int64_t check, int64_t T, int64_t nt, int64_t total_groups,
            int64_t lut, int64_t slots, int64_t err, int64_t grid, int64_t block);
std::vector<int64_t> info(int64_t kind, int64_t mode, int64_t store, int64_t check, int64_t block);
"""

_ext = None
def ext():
    global _ext
    if _ext is None:
        from torch.utils.cpp_extension import load_inline
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
        tag = hashlib.sha1((CUDA_SRC + CPP_DECL).encode()).hexdigest()[:10]
        bdir = f"{BUILD}/{tag}"; os.makedirs(bdir, exist_ok=True)
        _ext = load_inline(name=f"diff_decode_ext_{tag}", cpp_sources=CPP_DECL, cuda_sources=CUDA_SRC,
                           functions=["launch", "info"], extra_cuda_cflags=["-O3", "-std=c++20"], build_directory=bdir)
    return _ext

# ---------------------------------------------------------------------------------------------------------- tables
def luts():
    # [0, 256): bit j of a byte -> bit 4j (nibble units); [256, 512): offset of each flag byte's block in the deposit
    # table; [512, ...): the deposit table, bytes (for flag byte b: entry s = the popcount(b) bits of s placed on b's set
    # bits, lowest first), 4 per word
    spread = [sum(1 << (4 * j) for j in range(8) if b >> j & 1) for b in range(256)]
    off, pdep = [], []
    for b in range(256):
        off.append(len(pdep)); pos = [j for j in range(8) if b >> j & 1]
        for s in range(1 << len(pos)): pdep.append(sum(1 << pos[i] for i in range(len(pos)) if s >> i & 1))
    assert len(pdep) == NPDEP
    pdep += [0] * (-len(pdep) % 4)
    words = [pdep[i] | pdep[i + 1] << 8 | pdep[i + 2] << 16 | pdep[i + 3] << 24 for i in range(0, len(pdep), 4)]
    return torch.tensor([x if x < 2 ** 31 else x - 2 ** 32 for x in spread + off + words], dtype=torch.int32)

# ------------------------------------------------------------------------------------------------------------ data
class Data:
    # every array of the given tensors (diff_export dicts) on the GPU, streams padded by two zero words, and the
    # descriptor table: one row of NF int64 per tensor (pointers and sizes, in load_t's order)
    def __init__(self, dicts):
        assert 1 <= len(dicts) <= MAXT
        self.keep, rows, g0 = [], [], 0
        self.dicts = dicts
        dev = "cuda"
        def words(b):
            b = b.to(dev); w = (b.numel() + 3) // 4 + 2
            t = torch.zeros(w * 4, dtype=torch.uint8, device=dev); t[: b.numel()] = b; t = t.view(torch.int32)
            self.keep.append(t); return t.data_ptr(), w
        self.out, self.oute = [], []
        for d in dicts:
            n = d["n"]
            assert n % R.SUPER == 0 and n < 2 ** 31, n
            assert d["sesc_w"] <= 32 and d["sbits_n"] < 2 ** 32 and d["esc_n"] < 2 ** 31
            assert d["cheater"].numel() == n // 2 and d["declared"].numel() == n // 2
            assert d["ea"].numel() == n // 32 and d["ed"].numel() == n // 32
            fl, sb, sa, sr, es, ea_, er, sc, se = (words(d[k]) for k in
                                                   ("flags", "sbits", "sabs", "srel", "esc", "eabs", "erel", "scale", "sesc"))
            assert fl[1] - 2 == n // 32 and sa[1] - 2 >= n // R.SUPER and ea_[1] - 2 >= n // R.SUPER
            assert sr[1] * 32 >= 13 * (n // R.G) and er[1] * 32 >= 13 * (n // R.G) and sc[1] * 16 >= n // 32
            ch, de, eac, edc = (d[k].to(dev).contiguous() for k in ("cheater", "declared", "ea", "ed"))
            out = torch.zeros(n // 2, dtype=torch.uint8, device=dev); oute = torch.zeros(n // 32, dtype=torch.uint8, device=dev)
            for t in (ch, de, out): assert t.data_ptr() % 16 == 0
            self.keep += [ch, de, eac, edc]; self.out.append(out); self.oute.append(oute)
            rows.append([fl[0], fl[1], sb[0], sb[1], d["sbits_n"], sa[0], sa[1], sr[0], sr[1], es[0], es[1], d["esc_n"],
                         ea_[0], ea_[1], er[0], er[1], sc[0], sc[1], se[0], se[1], d["sesc_n"], d["sesc_lb"], d["sesc_w"],
                         ch.data_ptr(), eac.data_ptr(), de.data_ptr(), edc.data_ptr(), out.data_ptr(), oute.data_ptr(), n, g0])
            g0 += n // 1024
        assert g0 < 2 ** 31
        self.T = torch.tensor(rows, dtype=torch.int64, device=dev); assert self.T.shape[1] == NF
        self.nt, self.groups = len(dicts), g0
        self.n = sum(d["n"] for d in dicts)
        self.lut = luts().to(dev)
        self.scratch = torch.zeros(NSLOT * 16 + 16, dtype=torch.int64, device=dev)
        self.stream_bytes = sum(t.numel() * 4 - 8 for t in self.keep if t.dtype == torch.int32)   # unpadded
        self.cheater_bytes = sum(d["cheater"].numel() + d["ea"].numel() for d in dicts)
        self.declared_bytes = sum(d["declared"].numel() + d["ed"].numel() for d in dicts)

    def launcher(self, kind, mode=2, store=False, check=True, grid=None, block=256):
        nsm = torch.cuda.get_device_properties(0).multi_processor_count
        grid = grid or nsm * max(1, ext().info(kind, mode, int(store), int(check), block)[1])
        e, T, nt, gr, lut, sc = ext(), self.T.data_ptr(), self.nt, self.groups, self.lut.data_ptr(), self.scratch.data_ptr()
        return lambda: e.launch(kind, mode, int(store), int(check), T, nt, gr, lut, sc, sc + 8 * (NSLOT * 16 + 2), grid, block)

    def run(self, *a, **k):
        # one launch from clean scratch: (folded sum mod 2^64, error flag)
        self.scratch.zero_(); self.launcher(*a, **k)(); torch.cuda.synchronize()
        s = self.scratch[: NSLOT * 16].view(NSLOT, 16)[:, 0]
        return int(s.sum().item()) & M64, int(self.scratch[NSLOT * 16 + 2].item()) & 0xFFFFFFFF

    def stored_ok(self):
        # decode_b's stored codes and exponents against the declared ones, every tensor
        return all(torch.equal(o.cpu(), d["declared"]) and torch.equal(oe.cpu(), d["ed"])
                   for o, oe, d in zip(self.out, self.oute, self.dicts))

# --------------------------------------------------------------------------------------------- source hash
def module_hash():
    files = sorted(f for f in [f"{HERE}/diff_decode.py"] + glob.glob(f"{HERE}/diff_decode_*")
                   if os.path.isfile(f) and not f.endswith(("_notes.md", "_release.py"))
                   and not os.path.basename(f).startswith(("diff_decode_bench", "diff_decode_selftest")))
    h = hashlib.sha256()
    for f in files:
        with open(f, "rb") as fh: h.update(fh.read())
    return h.hexdigest()


# ----------------------------------------------------------------------------------------------------------- check
def verify(data, label, grids=(None,), blocks=(256,)):
    # every kernel on `data`: stored decode = declared; folded sums: decode2 = read (with and without checks); decode3
    # runs clean. Returns the number of checks
    n = 0
    ref, err = data.run(0, check=True); assert err == 0, f"{label}: read err {err}"
    for grid in grids:
        for block in blocks:
            for o in data.out: o.zero_()
            for oe in data.oute: oe.zero_()
            _, err = data.run(1, 2, store=True, check=True, grid=grid, block=block)
            assert err == 0 and data.stored_ok(), f"{label}: stored decode wrong (err {err}, grid {grid}, block {block})"
            for chk in (True, False):
                s, err = data.run(1, 2, check=chk, grid=grid, block=block)
                assert err == 0 and s == ref, f"{label}: decode2 sum {s} vs read {ref} (err {err}, check {chk}, grid {grid})"
                s2, err = data.run(0, check=chk, grid=grid, block=block)
                assert err == 0 and s2 == ref, f"{label}: read sum differs across grids"
                _, err = data.run(1, 3, check=chk, grid=grid, block=block); assert err == 0, f"{label}: decode3 err {err}"
                n += 4
            n += 1
    print(f"   {label}: {n} kernel checks ok ({data.nt} tensors, {data.n} weights)", flush=True)
    return n

def synthetic():
    # small tensors through the real encoder (diff_export.export_dict): few, many and saturating corrections, scale
    # escapes, zero signs against the cheater; each checked with the torch reference first
    import diff_export as X
    from common.fp4a8 import q_e2m1
    from diff_mxfp4 import rtn_exponents
    out = []
    for i, (rows, cols, noise) in enumerate(((8, 4096, 0.02), (32, 8192, 0.3), (16, 4096, 1.5), (4, 12288, 0.0))):
        g = torch.Generator().manual_seed(10 + i)
        y = torch.randn(rows, cols, generator=g) * 0.02
        w = y * (1 + noise * torch.randn(y.shape, generator=g)); w[0, :64] *= -1; w[1, :32] *= 9
        e = rtn_exponents(w); e[2, :4] += 3; e[3, 5] -= 2
        sc = torch.exp2(e).repeat_interleave(32, 1)
        v = (q_e2m1(w / sc) * sc).bfloat16(); v[0, 100:150] = -0.0
        d, _ = X.export_dict(f"syn{i}", y, v, e)
        d = {k: (t.cpu() if torch.is_tensor(t) else t) for k, t in d.items()}
        assert R.ref_decode(d), f"syn{i}: reference decode failed"
        out.append(d)
    return out

def check():
    job = os.environ.get("SLURM_JOB_ID", "local"); h0 = module_hash()
    print(f"BRINGUP diff_decode hash {h0[:12]}", flush=True)
    syn = synthetic(); n = 0
    print(f"   synthetic: {[d['n'] for d in syn]} weights, escapes {[d['esc_n'] for d in syn]}, "
          f"scale escapes {[d['sesc_n'] for d in syn]}", flush=True)
    for d in syn: n += verify(Data([d]), d["name"], grids=(None, 1, 3), blocks=(256, 128))
    n += verify(Data(syn), "synthetic, all 4 in one launch", grids=(None, 2, 5), blocks=(256, 128))
    real = sorted(glob.glob(f"{R.EXPORT_DIR}/Qwen3-8B/*.pt"))
    if real:
        ds = [torch.load(f) for f in real[:2]]
        n += verify(Data(ds), f"real: {[d['name'] for d in ds]}", grids=(None, 7))
    else:
        print("   (no exported tensors yet: real-data checks skipped)", flush=True)
    if module_hash() != h0: print("BRINGUP ABORTED: source changed during the run"); raise SystemExit(1)
    print(f"   {n} checks, 0 failures; kernels (regs, blocks/SM, static smem): read {ext().info(0, 2, 0, 0, 256)}, "
          f"decode2 {ext().info(1, 2, 0, 0, 256)}, decode3 {ext().info(1, 3, 0, 0, 256)}", flush=True)
    print("CHECK PASS")

# --------------------------------------------------------------------------------------------------------- measure
def timeit(fn, repeats=30, warmup_ms=300):
    t0 = time.perf_counter()
    while (time.perf_counter() - t0) * 1e3 < warmup_ms: fn(); torch.cuda.synchronize()
    e0, e1, ts = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True), []
    for _ in range(repeats):
        torch.cuda.synchronize(); e0.record(); fn(); e1.record(); torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1) * 1e3)
    m = sum(ts) / len(ts)
    return dict(mean_us=m, sd_us=(sum((t - m) ** 2 for t in ts) / (len(ts) - 1)) ** 0.5, min_us=min(ts), times_us=ts)

def measure(tag):
    t0 = time.time(); job = os.environ.get("SLURM_JOB_ID", "local")
    files = sorted(glob.glob(f"{R.EXPORT_DIR}/Qwen3-8B/*.pt")); assert len(files) == 108, len(files)
    ds = [torch.load(f) for f in files]
    data = Data(ds)
    print(f"{data.nt} tensors, {data.n} weights; streams {8 * data.stream_bytes / data.n:.3f} bits per weight, "
          f"declared {8 * data.declared_bytes / data.n:.3f}, cheater's codes {8 * data.cheater_bytes / data.n:.3f} "
          f"({time.time() - t0:.0f}s)", flush=True)
    verify(data, "real, all 108 MLP tensors")
    print(f"verified ({time.time() - t0:.0f}s)", flush=True)
    os.makedirs(RESULTS, exist_ok=True)
    kern = {"read": (0, 2, data.declared_bytes), "decode2": (1, 2, data.stream_bytes + data.cheater_bytes),
            "decode3": (1, 3, data.stream_bytes)}
    res = {}
    for rep in ("_a", "_b"):
        for name, (kind, mode, nbytes) in kern.items():
            t = timeit(data.launcher(kind, mode, check=False))
            regs, bps, smem = ext().info(kind, mode, 0, 0, 256)
            rec = dict(variant=name + rep, kind=name, weights=data.n, bytes_read=nbytes, tensors=data.nt, tag=tag, job=job,
                       gweights_per_s=data.n / t["mean_us"] / 1e3, tb_per_s=nbytes / t["mean_us"] / 1e6,
                       regs=regs, blocks_per_sm=bps, static_smem=smem, gpu=torch.cuda.get_device_name(0),
                       time=time.strftime("%Y-%m-%dT%H:%M:%S"), **t)
            with open(f"{RESULTS}/Qwen3-8B.jsonl", "a") as f: f.write(json.dumps(rec) + "\n")
            res.setdefault(name, []).append(t["mean_us"])
            print(f"   {name + rep:10s} {t['mean_us']:9.1f} us (sd {t['sd_us']:5.1f})  {rec['gweights_per_s']:8.0f} G weights/s  "
                  f"{rec['tb_per_s']:.2f} TB/s of {nbytes / 1e9:.2f} GB read  regs {regs}, {bps} blocks/SM", flush=True)
    r = sum(res["read"]) / 2
    print(f"\nSUMMARY (tag {tag}): mean of 2 interleaved rounds; the honest read of the declared weights = 1")
    for name, xs in res.items():
        m = sum(xs) / 2
        print(f"   {name:8s} {m:9.1f} us  {m / r:.3f} x read  ({data.n / m / 1e3:.0f} G weights/s)", flush=True)
    print(f"done ({time.time() - t0:.0f}s)")

if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "check": check()
    elif cmd == "measure": measure(sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else "")
    else: raise SystemExit("usage: diff_decode.py check | measure [--tag T]")

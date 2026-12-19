# lane_chain (measured as cr_chain): a lane-chained memory challenge on the H100 (README.md: the design, the results
# and how this file differs from the measured revision). Every warp is an independent lane with no barrier across
# warps; a step reads B random 128-B blocks of a 48,000 MiB filler region, and (in the chained modes) the next step's
# addresses come from the data just read.
# Kernels in lane_chain_kernels.cuh. Modes: 0 counter (Stage 1 baseline), 1 chain (Stage 1), 2 digest (Stage 2 a: chain +
# keyed linear 4 x 64-bit digest off the critical path), 3 digaddr (Stage 2: next addresses from the full digest),
# 4 blake3 (Stage 2 c, reference: chain + per-thread standard keyed BLAKE3 of every byte read), 5 digest_tc (Stage 2 b:
# the digest on the tensor cores, u8 x s8 -> s32 mma, a different keyed linear map), 6 prefetch (follow-up 1: counter
# addresses with two steps in flight per lane), 7/8 the response fused into the main kernel (follow-up 3), 9-11 an
# FP16 tensor op per round (follow-up 5, "task 5"), 12 digest_tc with a multiplier per column (follow-up 4, "task 4"),
# 13/14 the op + fmix32 mixer + keyed fold (request 6), 15 nomix_ii: the op + one keyed row, rule (ii) (request 7, the
# final design). Stage 2's response is the standard keyed BLAKE3 of the concatenated lane digests (two or three small
# kernels after the main one).
# From the repository root (PYTHONPATH=.; one H100 80GB):
#   python challenges/lane_chain/lane_chain.py check               bring-up (optionally first under
#                                                          compute-sanitizer --tool memcheck): numpy BLAKE3
#                                                          against the official vectors, the final-hash kernels on
#                                                          buffers of 32 B .. 1.5 MiB, then every mode x B x
#                                                          occupancy x trace on a 4.5 GiB region with a full host
#                                                          replay, then the measure() geometries at small S
#   python challenges/lane_chain/lane_chain.py measure --stage 1   counter and chain, interleaved
#   python challenges/lane_chain/lane_chain.py measure --stage 2   all six modes, interleaved
#   python challenges/lane_chain/lane_chain.py measure --stage 3   follow-ups 1-2: counter, chain, prefetch (two
#                                                          steps in flight), Stage 1 grid plus counter and chain at
#                                                          B = 32, 32 warps/SM
#   python challenges/lane_chain/lane_chain.py measure --stage 4   follow-up 3: digest and digest_tc with the
#                                                          separate hash kernels vs fused into the main kernel's tail
#                                                          (modes 7, 8)
#   python challenges/lane_chain/lane_chain.py measure --stage 5 [--verify-only]   task 5: FP16 tensor op +
#                                                          BLAKE3 per round (modes 9, 10) against the read-only chain;
#                                                          --verify-only repeats the verification launches (second-GPU check)
#   python challenges/lane_chain/lane_chain.py measure --stage 6   task 5 diagnostic: the op without the hash (mode 11)
#   python challenges/lane_chain/lane_chain.py measure --stage 7   task 4: digest_tc with one Horner multiplier per column
#   python challenges/lane_chain/lane_chain.py measure --stage 8   request 6: fmix32 mixer + keyed fold (modes 13,
#                                                          14) vs top_op and the chain; exact-sum shares of the FP32 outputs
#   python challenges/lane_chain/lane_chain.py measure --stage 9 [--verify-only]   request 7: no-mixer one-row fold
#                                                          (mode 15, TN = 8) as a challenge with S = 600 rounds vs the
#                                                          chain; --verify-only (second GPU) recomputes the same challenges
#   python challenges/lane_chain/lane_chain.py compare7 TAG_P TAG_V   request 7: prover vs verifier GPU records (CPU only)
#   python challenges/lane_chain/lane_chain.py replot S1TAG S2TAG  summary figure from saved JSON (CPU only)
# Outputs: results/lane_chain/<job>_s<stage>.csv (one row per timed launch), .json (summary), .png. Rows keep the field
# name cr_chain_hash (the sha256 of this module's sources, as the measured rows record it).
import os, sys, json, time, glob, hashlib, subprocess, threading
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "read_physics")); sys.path.insert(0, HERE)
import numpy as np
import torch
import core_b3                       # ../read_physics: numpy BLAKE3 (checked against the official vectors), used read-only

BUILD = f"{HERE}/build/lane_chain"
KERNELS = f"{HERE}/lane_chain_kernels.cuh"
OUT = f"{HERE}/results/lane_chain"
JOB = os.environ.get("SLURM_JOB_ID", "local")
BLK = 128
KiB, MiB, GiB = 2 ** 10, 2 ** 20, 2 ** 30
REGION = 48000 * MiB
M64, M32 = (1 << 64) - 1, (1 << 32) - 1
MODES = {0: "counter", 1: "chain", 2: "digest", 3: "digaddr", 4: "blake3", 5: "digest_tc", 6: "prefetch",
         7: "digest_f", 8: "digest_tc_f", 9: "top_i", 10: "top_ii", 11: "top_op", 12: "digest_tc_pc", 13: "mix_i",
         14: "mix_ii", 15: "nomix_ii", 16: "nomix_i", 17: "chain_sh", 18: "nomix_ii_sh", 19: "nomix_i_sh", 20: "chain_lean", 21: "nomix_ii_lean"}
TOP_MODES = (9, 10, 11, 13, 14, 15, 16, 18, 19, 21)  # task 5: FP16 tensor op + BLAKE3 per round; rule (i) fold / (ii) hash addresses;
                                     # 11 = the op of 9 without the hash (diagnostic); 13/14 = request 6 (fmix32 + fold);
                                     # 15 = request 7 (no mixer, one 64-bit fold row over the raw FP32 bits, rule ii)
C_MK, C_MM = 0x4CF5AD432745937F, 0x9E6C63D0676A9A99
C_FK = 0xF1357AEA2E62A9C5
C_TM2 = 0x2127599BF4325C37
SHMAP = {17: 1, 18: 15, 19: 16, 20: 1, 21: 15}       # E8: shared-index modes and the mode they compute
FUSED = {7: 2, 8: 5}                 # fused-response modes and the mode whose kernel they extend (follow-up 3)
GOLD, C_LANE, C_STEP, C_KA = 0x9E3779B97F4A7C15, 0xD6E8FEB86659FD93, 0xA0761D6478BD642F, 0xE7037ED1A0B428DB
C_NH, C_DK, C_DM, C_P, KEYC = 0x8EBC6AF09C88C6E3, 0x589965CC75374CC3, 0x1D8E4E27C47D124F, 0xC2B2AE3D27D4EB4F, 0x2545F4914F6CDD1D
C_TK, C_TM, C_TR = 0x9FB21C651E98DF25, 0x7C15F39CC0605CED, 0xD1B54A32D192ED03
STK = 16
VOLS = [64 * MiB, 256 * MiB, 1_300_000_000, 4 * GiB]
GEOMS = [(32, 4), (64, 8)]           # (warps per SM, CTAs of 256 threads per SM = __launch_bounds__ min blocks)
BS = [4, 8, 16]
B32_MODES = (0, 1)                   # B = 32 (follow-up 2) is built for counter and chain only
REPS, FLUSH = 15, 256 * MiB

def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)

CPP_DECL = r"""
#include <vector>
int64_t make_cfg(int64_t B, int64_t mode, int64_t trace, int64_t minb, int64_t base, int64_t nblk, int64_t S,
                 int64_t lanes, int64_t out, int64_t dig, int64_t tr, int64_t err, int64_t cvs, int64_t cvs2,
                 int64_t resp, int64_t nchunks, int64_t L, int64_t tn);
void set_top(int64_t h, int64_t optrace, int64_t smap);
void set_slices(int64_t h, int64_t G, int64_t Q, int64_t qcnt, int64_t place);
void launch(int64_t h, int64_t nonce);
void set_fused(int64_t h, int64_t cnt, int64_t cv, int64_t resp, std::vector<int64_t> n, std::vector<int64_t> cvoff,
               std::vector<int64_t> cntoff, int64_t db);
void launch_hash(int64_t h);
void hash_buf(int64_t msg, int64_t L, int64_t nonce, int64_t cvs, int64_t cvs2, int64_t resp);
std::vector<int64_t> cfg_info(int64_t h);
"""

def cuda_src():
    return (r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <vector>
#include "%s"
typedef void (*KFn)(ChainArgs);
struct Cfg { KFn fn; ChainArgs a; int grid; u32 nchunks, groups; const u32* msg; u64 L; u32* cvs; u32* cvs2; u32* resp; };
static std::vector<Cfg> cfgs;
template <int B, int MODE, bool TR> KFn pm(int minb) { return minb == 8 ? cc_chain<B, MODE, TR, 8> : cc_chain<B, MODE, TR, 4>; }
template <int B, int MODE> KFn pt(bool tr, int minb) { return tr ? pm<B, MODE, true>(minb) : pm<B, MODE, false>(minb); }
template <int B> KFn pmode(int mode, bool tr, int minb) {
  switch (mode) { case 0: return pt<B, 0>(tr, minb); case 1: return pt<B, 1>(tr, minb); case 2: return pt<B, 2>(tr, minb);
                  case 3: return pt<B, 3>(tr, minb); case 4: return pt<B, 4>(tr, minb); case 5: return pt<B, 5>(tr, minb);
                  case 6: return pt<B, 6>(tr, minb); case 7: return pt<B, 7>(tr, minb); case 8: return pt<B, 8>(tr, minb);
                  case 12: return pt<B, 12>(tr, minb);
                  case 17: return pt<B, 17>(tr, minb);
                  case 20: return pt<B, 20>(tr, minb);
                  default: return nullptr; }
}
static KFn pmode32(int mode, bool tr, int minb) {     // B = 32: counter and chain only
  switch (mode) { case 0: return pt<32, 0>(tr, minb); case 1: return pt<32, 1>(tr, minb); default: return nullptr; }
}
static KFn pick(int B, int mode, bool tr, int minb) {
  if (B == 4) return pmode<4>(mode, tr, minb);
  if (B == 8) return pmode<8>(mode, tr, minb);
  if (B == 16) return pmode<16>(mode, tr, minb);
  if (B == 32) return pmode32(mode, tr, minb);
  return nullptr;
}
template <int B, int M, bool TR> KFn ptop(int tn) {      // task 5: 32 warps/SM only
  switch (tn) { case 8: return cc_chain<B, M, TR, 4, 8>; case 16: return cc_chain<B, M, TR, 4, 16>;
                case 32: return cc_chain<B, M, TR, 4, 32>; case 64: return cc_chain<B, M, TR, 4, 64>; default: return nullptr; }
}
template <int B, bool TR> KFn ptop10(int tn) {
  switch (tn) { case 32: return cc_chain<B, 10, TR, 4, 32>; case 64: return cc_chain<B, 10, TR, 4, 64>; default: return nullptr; }
}
template <int B, int M, bool TR> KFn pmix(int tn) {      // request 6: TN = 8 and 16
  switch (tn) { case 8: return cc_chain<B, M, TR, 4, 8>; case 16: return cc_chain<B, M, TR, 4, 16>; default: return nullptr; }
}
static KFn pick_top(int B, int mode, bool tr, int minb, int tn) {
  if (minb != 4) return nullptr;
  if (mode == 15) {                                       // request 7: TN = 8 only
    if (tn != 8) return nullptr;
    if (B == 8) return tr ? cc_chain<8, 15, true, 4, 8> : cc_chain<8, 15, false, 4, 8>;
    if (B == 16) return tr ? cc_chain<16, 15, true, 4, 8> : cc_chain<16, 15, false, 4, 8>;
    return nullptr;
  }
  if (mode == 21) {                                       // E10: mode 15, lean
    if (tn != 8) return nullptr;
    if (B == 8) return tr ? cc_chain<8, 21, true, 4, 8> : cc_chain<8, 21, false, 4, 8>;
    if (B == 16) return tr ? cc_chain<16, 21, true, 4, 8> : cc_chain<16, 21, false, 4, 8>;
    return nullptr;
  }
  if (mode == 18 || mode == 19) {                         // E8: modes 15 and 16 with shared block indices
    if (tn != 8) return nullptr;
    if (mode == 18) {
      if (B == 8) return tr ? cc_chain<8, 18, true, 4, 8> : cc_chain<8, 18, false, 4, 8>;
      if (B == 16) return tr ? cc_chain<16, 18, true, 4, 8> : cc_chain<16, 18, false, 4, 8>;
    } else {
      if (B == 8) return tr ? cc_chain<8, 19, true, 4, 8> : cc_chain<8, 19, false, 4, 8>;
      if (B == 16) return tr ? cc_chain<16, 19, true, 4, 8> : cc_chain<16, 19, false, 4, 8>;
    }
    return nullptr;
  }
  if (mode == 16) {                                       // E7: mode 15 with rule (i) addresses
    if (tn != 8) return nullptr;
    if (B == 8) return tr ? cc_chain<8, 16, true, 4, 8> : cc_chain<8, 16, false, 4, 8>;
    if (B == 16) return tr ? cc_chain<16, 16, true, 4, 8> : cc_chain<16, 16, false, 4, 8>;
    return nullptr;
  }
  if (mode == 13 || mode == 14) {
    if (B == 8) return mode == 13 ? (tr ? pmix<8, 13, true>(tn) : pmix<8, 13, false>(tn)) : (tr ? pmix<8, 14, true>(tn) : pmix<8, 14, false>(tn));
    if (B == 16) return mode == 13 ? (tr ? pmix<16, 13, true>(tn) : pmix<16, 13, false>(tn)) : (tr ? pmix<16, 14, true>(tn) : pmix<16, 14, false>(tn));
    return nullptr;
  }
  if (mode == 9) {
    if (B == 8) return tr ? ptop<8, 9, true>(tn) : ptop<8, 9, false>(tn);
    if (B == 16) return tr ? ptop<16, 9, true>(tn) : ptop<16, 9, false>(tn);
  }
  if (mode == 11) {
    if (B == 8) return tr ? ptop<8, 11, true>(tn) : ptop<8, 11, false>(tn);
    if (B == 16) return tr ? ptop<16, 11, true>(tn) : ptop<16, 11, false>(tn);
  }
  if (mode == 10) {
    if (B == 8) return tr ? ptop10<8, true>(tn) : ptop10<8, false>(tn);
    if (B == 16) return tr ? ptop10<16, true>(tn) : ptop10<16, false>(tn);
  }
  return nullptr;
}
void set_top(int64_t h, int64_t optrace, int64_t smap) { cfgs[h].a.optrace = (u32*)optrace; cfgs[h].a.smap = (const int*)smap; }
void set_slices(int64_t h, int64_t G, int64_t Q, int64_t qcnt, int64_t place) {
  Cfg& c = cfgs[h];
  TORCH_CHECK(G >= 1 && G <= 64 && c.a.nblk / (u64)G >= 1 && (G == 1 || c.a.lanes >= (u32)G) && (Q == 0 || qcnt != 0)
              && (u64)c.grid * 8ULL >= c.a.lanes, "cr_chain: slices");
  c.a.G = (u32)G; c.a.Q = (u32)Q; c.a.qcnt = (u32*)qcnt; c.a.place = (u32*)place;
}
static void hash_run(const u32* msg, u64 L, u64 key, u32 nchunks, u32 groups, u32* cvs, u32* cvs2, u32* resp) {
  auto st = at::cuda::getCurrentCUDAStream();
  cc_b3_leaf<<<(nchunks + 31) / 32, 32, 0, st>>>((const uint4*)msg, L, key, nchunks, cvs, resp);
  if (nchunks > 1) {
    if (nchunks <= 1024) cc_b3_tree<<<1, 512, 0, st>>>(cvs, nchunks, key, 1, resp);
    else { cc_b3_tree<<<groups, 512, 0, st>>>(cvs, nchunks, key, 0, cvs2); cc_b3_tree<<<1, 512, 0, st>>>(cvs2, groups, key, 1, resp); }
  }
}
int64_t make_cfg(int64_t B, int64_t mode, int64_t trace, int64_t minb, int64_t base, int64_t nblk, int64_t S,
                 int64_t lanes, int64_t out, int64_t dig, int64_t tr, int64_t err, int64_t cvs, int64_t cvs2,
                 int64_t resp, int64_t nchunks, int64_t L, int64_t tn) {
  KFn fn = ((mode >= 9 && mode <= 16 && mode != 12) || mode == 18 || mode == 19 || mode == 21) ? pick_top((int)B, (int)mode, trace != 0, (int)minb, (int)tn)
                                     : pick((int)B, (int)mode, trace != 0, (int)minb);
  TORCH_CHECK(fn != nullptr && (minb == 4 || minb == 8), "cr_chain: no kernel for this configuration");
  TORCH_CHECK(nblk >= 1 && nblk < (1LL << 32) && S >= 1 && S < (1LL << 31) && lanes >= 1 && lanes < (1LL << 26), "cr_chain: sizes");
  TORCH_CHECK(nchunks >= 0 && nchunks <= (1LL << 20) && L %% 16 == 0 && dig %% 16 == 0, "cr_chain: hash size or alignment");
  Cfg c;
  c.fn = fn;
  c.a = ChainArgs{(const unsigned char*)base, (u64)nblk, 0ULL, (u32)S, (u32)lanes, (u64*)out, (u64*)dig, (u32*)dig, (u32*)tr, (u32*)err, 0u};
  c.grid = (int)((lanes + 7) / 8);
  c.nchunks = (u32)nchunks; c.groups = (u32)((nchunks + 1023) / 1024);
  c.msg = (const u32*)dig; c.L = (u64)L; c.cvs = (u32*)cvs; c.cvs2 = (u32*)cvs2; c.resp = (u32*)resp;
  cfgs.push_back(c);
  return (int64_t)cfgs.size() - 1;
}
void set_fused(int64_t h, int64_t cnt, int64_t cv, int64_t resp, std::vector<int64_t> n, std::vector<int64_t> cvoff,
               std::vector<int64_t> cntoff, int64_t db) {
  Cfg& c = cfgs[h];
  TORCH_CHECK(n.size() >= 1 && n.size() <= 6 && cvoff.size() == n.size() && cntoff.size() == n.size() + 1 && cntoff.size() <= 6
              && (db == 32 || db == 1024) && n.back() == 1, "cr_chain: fused levels");
  c.a.fcnt = (u32*)cnt; c.a.fcv = (u32*)cv; c.a.fresp = (u32*)resp; c.a.fdb = (u32)db;
  for (int i = 0; i < 6; i++) { c.a.fn[i] = 0; c.a.fcvoff[i] = 0; c.a.fcntoff[i] = 0; }
  for (size_t i = 0; i < n.size(); i++) { c.a.fn[i] = (u32)n[i]; c.a.fcvoff[i] = (u32)cvoff[i]; }
  for (size_t i = 0; i < cntoff.size(); i++) c.a.fcntoff[i] = (u32)cntoff[i];
  c.nchunks = 0;                                 // no separate hash kernels
}
void launch(int64_t h, int64_t nonce) {
  Cfg& c = cfgs[h];
  c.a.key = cc_mix64((u64)nonce + CC_GOLD);
  c.fn<<<c.grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(c.a);
}
void launch_hash(int64_t h) {
  const Cfg& c = cfgs[h];
  if (c.nchunks == 0) return;
  hash_run(c.msg, c.L, c.a.key, c.nchunks, c.groups, c.cvs, c.cvs2, c.resp);
}
void hash_buf(int64_t msg, int64_t L, int64_t nonce, int64_t cvs, int64_t cvs2, int64_t resp) {
  TORCH_CHECK(L >= 16 && L %% 16 == 0 && L <= (1LL << 30) && msg %% 16 == 0, "cr_chain: hash_buf length or alignment");
  const u32 nchunks = (u32)((L + 1023) / 1024);
  hash_run((const u32*)msg, (u64)L, cc_mix64((u64)nonce + CC_GOLD), nchunks, (nchunks + 1023) / 1024, (u32*)cvs, (u32*)cvs2, (u32*)resp);
}
std::vector<int64_t> cfg_info(int64_t h) {     // registers, local bytes per thread, CTAs per SM at 256 threads, grid
  const Cfg& c = cfgs[h];
  cudaFuncAttributes a; cudaFuncGetAttributes(&a, (const void*)c.fn);
  int nb = 0; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, (const void*)c.fn, 256, 0);
  return {a.numRegs, (int64_t)a.localSizeBytes, nb, c.grid, (int64_t)a.sharedSizeBytes};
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
        _ext = load_inline(name=f"lane_chain_ext_{tag}", cpp_sources=CPP_DECL, cuda_sources=cuda_src(),
                           functions=["make_cfg", "launch", "launch_hash", "hash_buf", "cfg_info", "set_fused", "set_top", "set_slices"],
                           extra_cuda_cflags=["-O3", "-std=c++20"], build_directory=bdir, verbose=False)
        log(f"extension {tag} ready ({time.time() - t0:.0f} s)")
    return _ext

# ---------------------------------------------------------------------------------------------------------- launcher
class Chain:
    # one configuration: mode, B blocks per step, S steps, `lanes` warps (grid = lanes / 8 CTAs of 256 threads),
    # minb = CTAs per SM the kernel is compiled for (4: 32 warps per SM, 8: 64); trace: every block index to a buffer
    def __init__(self, region, mode, B, S, lanes, minb, trace=False, tn=8, sample=None, G=1, Q=1):
        assert region.is_cuda and region.dtype == torch.uint8 and region.dim() == 1 and region.is_contiguous()
        assert region.numel() % BLK == 0 and region.data_ptr() % BLK == 0
        nblk = region.numel() // BLK
        assert 1 <= nblk < 2 ** 32 and mode in MODES and B in (4, 8, 16, 32) and minb in (4, 8)
        assert B != 32 or mode in B32_MODES, "B = 32 exists for counter and chain only"
        assert 1 <= S < 2 ** 31 and 1 <= lanes < 2 ** 26 and (lanes + 7) // 8 < 2 ** 31
        self.tn = tn; self.top = mode in TOP_MODES
        if self.top:
            assert B in (8, 16) and minb == 4 and tn in (8, 16, 32, 64) and (mode != 10 or tn >= 32)
            assert mode not in (13, 14) or tn in (8, 16)
            assert mode not in (15, 16, 18, 19, 21) or tn == 8
            assert (S * tn) % 32 == 0, "task 5 needs S*TN a multiple of 32 (whole 64-B blocks per thread)"
            assert -(-(S * tn // 32) // 16) < 2 ** (STK - 1)
        if mode == 4:
            assert (S * B) % 16 == 0, "mode 4 needs S*B a multiple of 16 (whole 64-B BLAKE3 blocks per thread)"
            nb = S * B // 16; nc = -(-nb // 16)
            assert nc < 2 ** (STK - 1), "mode 4: too many chunks per thread for the stack"
        dev = region.device
        self.region, self.mode, self.B, self.S, self.lanes, self.minb, self.trace_on = region, mode, B, S, lanes, minb, trace
        self.nblk = nblk
        self.out = torch.zeros(lanes, dtype=torch.int64, device=dev)
        bm = FUSED.get(mode, mode) if mode != 12 else 5; bm = SHMAP.get(bm, bm); self.bm = bm
        if bm in (2, 3): self.dig = torch.zeros(lanes * 4, dtype=torch.int64, device=dev); L = lanes * 32
        elif bm == 5: self.dig = torch.zeros(lanes * 8, dtype=torch.int32, device=dev); L = lanes * 32
        elif bm in (4, 9, 10): self.dig = torch.zeros(lanes * 256, dtype=torch.int32, device=dev); L = lanes * 1024
        elif bm == 11: self.dig = torch.zeros(lanes * 32, dtype=torch.int32, device=dev); L = 0
        elif bm in (13, 14): self.dig = torch.zeros(lanes * 6, dtype=torch.int64, device=dev); L = lanes * 48
        elif bm in (15, 16): self.dig = torch.zeros(lanes * 2, dtype=torch.int64, device=dev); L = lanes * 16   # [D, x_S]
        else: self.dig = torch.zeros(4, dtype=torch.int64, device=dev); L = 0
        assert L == 0 or self.dig.numel() * self.dig.element_size() == L
        self.L = L
        self.nchunks = -(-L // 1024); self.groups = -(-self.nchunks // 1024)
        assert self.nchunks <= 2 ** 20
        self.cvs = torch.zeros(max(1, self.nchunks) * 8, dtype=torch.int32, device=dev)
        self.cvs2 = torch.zeros(max(1, self.groups) * 8, dtype=torch.int32, device=dev)
        self.resp = torch.zeros(8, dtype=torch.int32, device=dev)
        ntr = lanes * S * B if trace else 1
        self.tr = torch.zeros(ntr, dtype=torch.int32, device=dev)
        self.err = torch.zeros(4, dtype=torch.int32, device=dev)
        self.h = ext().make_cfg(B, mode, int(trace), minb, region.data_ptr(), nblk, S, lanes, self.out.data_ptr(),
                                self.dig.data_ptr(), self.tr.data_ptr(), self.err.data_ptr(), self.cvs.data_ptr(),
                                self.cvs2.data_ptr(), self.resp.data_ptr(), self.nchunks, L, tn)
        h, e = self.h, ext()
        if self.top:                               # sampled lanes' per-round op outputs (trace launches only)
            self.sample = np.array(sample if (trace and sample is not None) else [], dtype=np.int64)
            smap = np.full(lanes, -1, np.int32); smap[self.sample] = np.arange(self.sample.size, dtype=np.int32)
            self.smap = torch.from_numpy(smap).to(dev)
            self.optrace = torch.zeros(max(1, self.sample.size * S * (tn // 8) * 128), dtype=torch.int32, device=dev)
            e.set_top(h, self.optrace.data_ptr(), self.smap.data_ptr())
        self.fused = mode in FUSED or mode in (9, 10)
        if self.fused:                             # BLAKE3 tree levels: chunks, then groups of 32 nodes
            n = [self.nchunks]
            while n[-1] > 1: n.append(-(-n[-1] // 32))
            assert len(n) <= 5 and self.nchunks >= 1
            cvoff = [sum(n[:i]) * 8 for i in range(len(n))]
            cntoff = [0] + [n[0] + sum(n[1:i]) for i in range(1, len(n) + 1)]
            self.fcnt = torch.zeros(cntoff[-1] + 1, dtype=torch.int32, device=dev)
            self.fcv = torch.zeros(sum(n) * 8, dtype=torch.int32, device=dev)
            self.levels = n
            e.set_fused(h, self.fcnt.data_ptr(), self.fcv.data_ptr(), self.resp.data_ptr(), n, cvoff, cntoff, L // lanes)
        self.G, self.Q = G, Q                      # E6: SM-group slices (G = 1: unchanged)
        self.qcnt = torch.zeros(G + 1, dtype=torch.int32, device=dev)
        self.place = torch.zeros(2 * lanes, dtype=torch.int32, device=dev)
        if G > 1:
            assert lanes >= G and nblk // G >= 1
            e.set_slices(h, G, Q, self.qcnt.data_ptr(), self.place.data_ptr())
        self.launch = lambda nonce: e.launch(h, nonce)
        self.launch_hash = (lambda: e.launch_hash(h)) if (L and not self.fused) else (lambda: None)

    def run(self, nonce):
        self.launch(nonce); self.launch_hash(); torch.cuda.synchronize()

    def error(self):
        return int(self.err[0].item()) & M32

    def info(self):
        regs, local, nb, grid, smem = ext().cfg_info(self.h)
        nsm = torch.cuda.get_device_properties(0).multi_processor_count
        return dict(regs=regs, local_bytes=local, ctas_per_sm=nb, grid=grid, smem=smem,
                    resident_warps=min(grid, nb * nsm) * 8, coresident=grid <= nb * nsm)

    def outputs(self):
        out = self.out.cpu().numpy().view(np.uint64).copy()
        if self.bm in (9, 10): dig = self.dig.cpu().numpy().view(np.uint32).reshape(self.lanes, 256).copy()
        elif self.bm == 11: dig = self.dig.cpu().numpy().view(np.uint32).reshape(self.lanes, 32).copy()
        elif self.bm in (13, 14): dig = self.dig.cpu().numpy().view(np.uint64).reshape(self.lanes, 6).copy()
        elif self.bm in (15, 16): dig = self.dig.cpu().numpy().view(np.uint64).reshape(self.lanes, 2).copy()
        elif self.bm in (2, 3): dig = self.dig.cpu().numpy().view(np.uint64).reshape(self.lanes, 4).copy()
        elif self.mode == 4: dig = self.dig.cpu().numpy().view(np.uint32).reshape(self.lanes, 256).copy()
        elif self.bm == 5: dig = self.dig.cpu().numpy().view(np.uint32).reshape(self.lanes, 8).copy()
        else: dig = None
        resp = core_b3.words_hex(self.resp.cpu().numpy().view(np.uint32)) if self.L else None
        return out, dig, resp

    def traces(self):
        assert self.trace_on
        return self.tr.cpu().numpy().view(np.uint32).reshape(self.lanes, self.S, self.B)

# ------------------------------------------------------------------------------------------------- host reference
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
    TK = np.zeros((4, 32, 8), np.int64)                               # tensor-core key matrices B_j (k x n), s8
    for j in range(4):
        for t in range(32):
            v = mix64_int(key ^ (((1 + j * 32 + t) * C_TK) & M64)); gid, tig = t >> 2, t & 3
            for b in range(4):
                TK[j, 4 * tig + b, gid] = np.int8(np.uint8((v >> (8 * b)) & 0xFF))
                TK[j, 16 + 4 * tig + b, gid] = np.int8(np.uint8((v >> (32 + 8 * b)) & 0xFF))
    R = np.array([(mix64_int(key ^ (((m + 1) * C_TR) & M64)) & M32) | 1 for m in range(16)], np.uint64)
    return dict(key=key, kA=mix64_int(key ^ C_KA), nh=nh, K=K, M=mix64_int(key ^ C_DM) | 1, TK=TK, R=R,
                Mt=(mix64_int(key ^ C_TM) & M32) | 1,
                P=[1] + [mix64_int(key ^ ((r * C_P) & M64)) | 1 for r in (1, 2, 3)], kw=np.array(kw, dtype=np.uint32))

def blake3_many(kw, msgs):
    # standard keyed BLAKE3 (first 32 bytes, as 8 little-endian words) of each row of msgs (n x L uint8), vectorised
    # over messages and chunks with core_b3.compress_np; equal to core_b3.blake3_keyed row by row (checked in check())
    n, L = msgs.shape
    nch = max(1, -(-L // 1024))
    buf = np.zeros((n, nch * 1024), np.uint8); buf[:, :L] = msgs
    Wf = buf.view("<u4").astype(np.uint32).reshape(n * nch, 256)
    clen = np.minimum(1024, L - np.arange(nch, dtype=np.int64) * 1024)
    nb = np.maximum(1, -(-clen // 64))
    cidx, nbc, clc = np.tile(np.arange(nch, dtype=np.uint64), n), np.tile(nb, n), np.tile(clen, n)
    cv = np.repeat(kw.astype(np.uint32)[:, None], n * nch, axis=1)
    for j in range(16):
        act = np.nonzero(nbc > j)[0]
        if act.size == 0: break
        bl = np.clip(clc[act] - 64 * j, 0, 64).astype(np.uint32)
        fl = np.full(act.size, core_b3.KEYED, np.uint32)
        if j == 0: fl |= core_b3.CHUNK_START
        last = (nbc[act] - 1) == j
        fl[last] |= core_b3.CHUNK_END | (core_b3.ROOT if nch == 1 else 0)
        cv[:, act] = core_b3.compress_np(cv[:, act], Wf[act, 16 * j: 16 * j + 16].T, cidx[act], bl, fl)
    lvl = cv.reshape(8, n, nch)
    while lvl.shape[2] > 1:
        k = lvl.shape[2]; half = k // 2; root = (k + 1) // 2 == 1
        m = np.concatenate([lvl[:, :, 0:2 * half:2], lvl[:, :, 1:2 * half:2]], axis=0).reshape(16, n * half)
        par = core_b3.compress_np(np.repeat(kw.astype(np.uint32)[:, None], n * half, axis=1), m, 0, 64,
                                  core_b3.KEYED | core_b3.PARENT | (core_b3.ROOT if root else 0)).reshape(8, n, half)
        lvl = np.concatenate([par, lvl[:, :, k - 1:k]], axis=2) if k % 2 else par
    return lvl[:, :, 0].T.copy()

# mma.m16n8k32 A fragment: thread t = 4*gid + tig holds A[gid][4tig + b] (word 0), A[gid + 8][4tig + b] (word 1),
# A[gid][16 + 4tig + b] (word 2), A[gid + 8][16 + 4tig + b] (word 3), byte b of the word (PTX ISA fragment layout)
TC_T, TC_W, TC_B = (np.zeros((16, 32), np.int64) for _ in range(3))
for _t in range(32):
    for _w, (_r, _c) in enumerate(((0, 0), (8, 0), (0, 16), (8, 16))):
        for _b in range(4):
            TC_T[(_t >> 2) + _r, _c + 4 * (_t & 3) + _b] = _t; TC_W[(_t >> 2) + _r, _c + 4 * (_t & 3) + _b] = _w
            TC_B[(_t >> 2) + _r, _c + 4 * (_t & 3) + _b] = _b

def replay(region2d, nblk, lanes, mode, B, S, nonce, G=1):
    # host replay of the given lanes (numpy; the GPU is used only to gather the blocks the replay itself addresses):
    # returns every block index (lanes x S x B), the lane outputs and the lane digests (modes 2-4)
    mode = SHMAP.get(FUSED.get(mode, mode), FUSED.get(mode, mode))                                      # fused modes replay as their base mode
    percol = (mode == 12); mode = 5 if percol else mode               # 12 = 5 with a Horner multiplier per column
    k = keys(nonce)
    lanes = np.asarray(lanes, dtype=np.uint64); nl = lanes.size; J = B // 4
    nbl = nblk // G; soff = (lanes % U64(G)) * U64(nbl)              # E6 slices (G = 1: soff = 0, nbl = nblk)
    lanemix = U64(k["kA"]) + lanes * U64(C_LANE)
    bvec = (np.arange(1, B + 1, dtype=np.uint64) * U64(GOLD))
    nh = k["nh"]; K = k["K"]; M = U64(k["M"]); P = [U64(p) for p in k["P"]]
    x = mix64_np(lanemix)
    addrs = np.zeros((nl, S, B), np.uint32)
    fsum = np.zeros(nl, np.uint64); acc = np.zeros((nl, 4), np.uint64); pieces = []
    C = np.zeros((nl, 16, 8), np.uint64); Mt = U64(k["Mt"])
    if percol: Mt = np.array([(mix64_int(k["key"] ^ (((n + 1) * C_TM2) & M64)) & M32) | 1 for n in range(8)], np.uint64)[None, None, :]
    dev = region2d.device
    for s in range(S):
        if mode in (0, 6): x = mix64_np(lanemix + U64((s * C_STEP) & M64))    # 6 = 0 with two steps in flight
        idx = umulhi_np(mix64_np(x[:, None] + bvec[None, :]), nbl)                       # (nl, B)
        assert int(idx.max()) < nbl
        addrs[:, s] = idx
        gidx = idx + soff[:, None]
        data = region2d[torch.from_numpy(gidx.astype(np.int64)).to(dev)].cpu().numpy().view(np.uint32)  # (nl, B, 32)
        W = data.reshape(nl, J, 4, 8, 4).reshape(nl, J, 32, 4)       # thread t = 8g + sub reads block 4j + g, words sub*4..
        Wu = W.astype(np.uint64)
        sn = U64(((s + 1) * C_STEP) & M64)
        if mode in (0, 1, 2, 4, 5, 6):
            a = (Wu + nh[None, None]) & U64(M32)
            F = (a[..., 0] * a[..., 1] + a[..., 2] * a[..., 3]).sum(axis=(1, 2), dtype=np.uint64)
            if mode in (0, 6): fsum += F
            else: x = mix64_np(F + lanemix + sn)
        if mode in (2, 3):
            Y = (Wu[:, None] * K[None, :, None]).sum(axis=(3, 4), dtype=np.uint64)       # (nl, 4, J)
            for j in range(J): acc = acc * M + Y[:, :, j]
            if mode == 3: x = mix64_np(acc[:, 0] + P[1] * acc[:, 1] + P[2] * acc[:, 2] + P[3] * acc[:, 3] + lanemix + sn)
        if mode == 4: pieces.append(W)
        if mode == 5:                                                 # A_j in the mma fragment layout, K_j, Horner
            Wb = W.view(np.uint8).reshape(nl, J, 32, 4, 4).astype(np.int64)                # (l, j, t, word, byte)
            A = Wb[:, :, TC_T, TC_W, TC_B]                                                 # (l, j, 16, 32)
            Sm = np.einsum("ljmk,jkn->lmn", A, k["TK"][:J])                               # int64, exact
            C = ((C * Mt) + (Sm & M32).astype(np.uint64)) & U64(M32)
    out = fsum if mode in (0, 6) else x
    dig = None
    if mode in (2, 3): dig = acc
    if mode == 5: dig = ((k["R"][None, :, None] * C).sum(axis=1, dtype=np.uint64) & U64(M32)).astype(np.uint32)
    if mode == 4:
        st = np.stack(pieces, axis=1)                                 # (nl, S, J, 32, 4)
        msgs = np.ascontiguousarray(st.transpose(0, 3, 1, 2, 4)).reshape(nl * 32, S * J * 4).view(np.uint8)
        dig = blake3_many(k["kw"], msgs).reshape(nl, 256)
    return dict(addrs=addrs, out=out, dig=dig)

def response_ref(nonce, dig):
    # Stage 2 response: standard keyed BLAKE3 of the lane digests concatenated in lane order
    msg = np.ascontiguousarray(dig).view(np.uint8).reshape(-1)
    return core_b3.blake3_keyed(keys(nonce)["kw"], msg)

def sample_lanes(lanes, n_even=8, n_rand=4, seed=0):
    ev = np.unique(np.round(np.linspace(0, lanes - 1, min(n_even, lanes))).astype(np.int64))
    rnd = np.random.default_rng(seed).integers(0, lanes, n_rand)
    return np.unique(np.concatenate([ev, rnd]))

def verify(ch, nonce, lanes_sel, region2d, trace=None, full_resp_from_replay=False):
    # ch has run with this nonce; trace: block indices of all lanes from a TRACE launch with the same nonce.
    # Checks: every address of every step of the selected lanes, their outputs and digests, the final response
    # against the host BLAKE3 of the GPU's lane digests (and of the replayed digests if all lanes were replayed)
    out, dig, resp = ch.outputs()
    r = replay(region2d, ch.nblk, lanes_sel, ch.mode, ch.B, ch.S, nonce, G=ch.G)
    bad = []
    if trace is not None and not np.array_equal(trace[lanes_sel], r["addrs"]): bad.append("addresses")
    if not np.array_equal(out[lanes_sel], r["out"]): bad.append("outputs")
    if dig is not None and not np.array_equal(dig[lanes_sel], r["dig"]): bad.append("digests")
    if resp is not None:
        if resp != response_ref(nonce, dig): bad.append("response(gpu digests)")
        if full_resp_from_replay and resp != response_ref(nonce, r["dig"]): bad.append("response(replayed digests)")
    if getattr(ch, "fused", False):              # follow-up 3: counters reset; equal to the two-kernel response
        if int(ch.fcnt.abs().sum().item()) != 0: bad.append("fused counters not reset")
        if resp != two_kernel_response(ch, nonce): bad.append("fused response != two-kernel response")
    if ch.error(): bad.append(f"error flag {ch.error()}")
    return bad, len(lanes_sel) * ch.S * ch.B

def two_kernel_response(ch, nonce):
    # the separate leaf + tree kernels of modes 2-5 on this launcher's digest buffer
    nch = -(-ch.L // 1024); grp = -(-nch // 1024); dev = ch.dig.device
    cvs = torch.zeros(nch * 8, dtype=torch.int32, device=dev); cvs2 = torch.zeros(grp * 8, dtype=torch.int32, device=dev)
    r = torch.zeros(8, dtype=torch.int32, device=dev)
    ext().hash_buf(ch.dig.data_ptr(), ch.L, nonce, cvs.data_ptr(), cvs2.data_ptr(), r.data_ptr()); torch.cuda.synchronize()
    return core_b3.words_hex(r.cpu().numpy().view(np.uint32))

# ------------------------------------------------------------------------------------ task 5 host reference (FP)
def e4m3_values():
    v = np.zeros(256)
    for b in range(256):
        sg = -1.0 if b & 0x80 else 1.0; e = (b >> 3) & 15; m = b & 7
        v[b] = np.nan if (e == 15 and m == 7) else sg * ((m / 8) * 2.0 ** -6 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7))
    return v
E4M3 = e4m3_values()
E4M3_I = np.nan_to_num(E4M3 * 512.0).astype(np.int64)                  # exact integers: every finite E4M3 is k * 2^-9
def fmix32_np(h):
    h = h.astype(np.uint32).copy()
    h ^= h >> np.uint32(16); h *= np.uint32(0x85EBCA6B); h ^= h >> np.uint32(13); h *= np.uint32(0xC2B2AE35); h ^= h >> np.uint32(16)
    return h
def mix_keys(key, WPS):
    w = []
    for i in range(2 * 32 * WPS):
        v = mix64_int(key ^ (((i + 1) * C_MK) & M64)); w += [v & M32, v >> 32]
    return np.array(w, dtype=np.uint64).reshape(4, 32, WPS)       # (r, t, i)
EXB = list(range(-14, 17))                                             # binades of |exact| for the split
# m16n8k16 fragments: A element (h, row, k) <- thread t, word w (of its 4 per slot), byte b; C (row, col) <- (t, i)
FA_T, FA_W, FA_B = (np.zeros((2, 16, 16), np.int64) for _ in range(3))
for _h in range(2):
    for _t in range(32):
        _g, _q = _t >> 2, _t & 3
        for _w, _r, _k0 in ((2 * _h, 0, 0), (2 * _h + 1, 0, 8)):
            for _b in range(4):
                _row = _g + (8 if _b >= 2 else 0) + _r; _k = _k0 + 2 * _q + (_b & 1)
                FA_T[_h, _row, _k] = _t; FA_W[_h, _row, _k] = _w; FA_B[_h, _row, _k] = _b
FC_T, FC_I = np.zeros((16, 8), np.int64), np.zeros((16, 8), np.int64)
for _t in range(32):
    for _i in range(4):
        FC_T[(_t >> 2) + 8 * (_i >> 1), 2 * (_t & 3) + (_i & 1)] = _t; FC_I[(_t >> 2) + 8 * (_i >> 1), 2 * (_t & 3) + (_i & 1)] = _i

def fp16_keys(key, J, NT):
    # K[j, h, q] (16 x 8): thread t = 4 gid + tig of table entry ((j*2+h)*NT + q)*32 + t holds halves c = 0..3 at
    # (k, n) = (2tig, gid), (2tig+1, gid), (8+2tig, gid), (9+2tig, gid); value (11 bits of v - 1024) / 1024
    K = np.zeros((J, 2, NT, 16, 8))
    for j in range(J):
        for h in range(2):
            for q in range(NT):
                for t in range(32):
                    v = mix64_int(key ^ ((((((j * 2 + h) * NT + q) * 32 + t) + 1) * C_FK) & M64)); g_, tg = t >> 2, t & 3
                    for c, kk in enumerate((2 * tg, 2 * tg + 1, 8 + 2 * tg, 9 + 2 * tg)):
                        K[j, h, q, kk, g_] = (((v >> (16 * c)) & 2047) - 1024) / 1024.0
    return K

def stream_compressions(kw, words):
    # every compression output of standard keyed BLAKE3 over each row of words (n x nw uint32, nw % 16 == 0),
    # in order (n x NB x 8): rule (ii)'s per-round hash outputs
    n, nw = words.shape; NB = nw // 16; NC = -(-NB // 16)
    outs = np.zeros((n, NB, 8), np.uint32); cv = None
    for m in range(NB):
        if m % 16 == 0: cv = np.repeat(kw.astype(np.uint32)[:, None], n, axis=1)
        fl = core_b3.KEYED | (core_b3.CHUNK_START if m % 16 == 0 else 0)
        if m % 16 == 15 or m == NB - 1: fl |= core_b3.CHUNK_END
        if m == NB - 1 and NC == 1: fl |= core_b3.ROOT
        cv = core_b3.compress_np(cv, words[:, 16 * m: 16 * m + 16].T, m >> 4, 64, fl)
        outs[:, m] = cv.T
    return outs

def replay_top(region2d, nblk, lanes, mode, B, S, TN, nonce, optr, G=1):
    # task 5, host: addresses (rule i from the NH fold of the data, rule ii from the hash outputs of the traced op
    # outputs), thread hashes from the traced op outputs (exact), and the op itself in float64 against the trace
    # (optr: (nl, S, NT, 32, 4) uint32 = f32 bits). Returns addrs, out, dig, max |y32 - y64| / sum |a k|
    mode = SHMAP.get(mode, mode)                                      # E8: same computation as the base mode
    k = keys(nonce); J, NT, WPS = B // 4, TN // 8, TN // 2
    lanes = np.asarray(lanes, dtype=np.uint64); nl = lanes.size
    nbl = nblk // G; soff = (lanes % U64(G)) * U64(nbl)              # E6 slices
    lanemix = U64(k["kA"]) + lanes * U64(C_LANE); bvec = np.arange(1, B + 1, dtype=np.uint64) * U64(GOLD)
    nh = k["nh"]; K = fp16_keys(k["key"], J, NT)
    words = np.ascontiguousarray(optr.transpose(0, 3, 1, 2, 4)).reshape(nl * 32, S * WPS)   # thread streams
    if mode == 10:
        hs = stream_compressions(k["kw"], words).reshape(nl, 32, S * WPS // 16, 8)
        last = (np.arange(1, S + 1) * WPS // 16) - 1                   # each round's last compression
        hv = hs[:, :, last, :2].astype(np.uint64)                       # (nl, 32, S, 2)
        E = (hv[..., 0] | (hv[..., 1] << U64(32))).sum(axis=1, dtype=np.uint64)                # (nl, S)
    x = mix64_np(lanemix); addrs = np.zeros((nl, S, B), np.uint32); worst = 0.0; dev = region2d.device
    Kint = np.rint(K * 1024).astype(np.int64)                         # keys are i/1024: exact integers
    ex = dict(n=0, diff_exact=0, diff_rne=0, zero=0, bins={})          # request 6: GPU f32 vs exact sum
    if mode in (13, 14):
        MK = mix_keys(k["key"], WPS); MMr = np.array([mix64_int(k["key"] ^ (((r + 1) * C_MM) & M64)) | 1 for r in range(4)], np.uint64)
        D = np.zeros((nl, 4), np.uint64); P = [U64(p) for p in k["P"]]
    if mode in (15, 16):                                              # request 7: row 0 of mode 14's keys, M_0
        MK1 = mix_keys(k["key"], WPS)[0]; M1 = U64(mix64_int(k["key"] ^ C_MM) | 1); D1 = np.zeros(nl, np.uint64)
    for s in range(S):
        idx = umulhi_np(mix64_np(x[:, None] + bvec[None, :]), nbl); addrs[:, s] = idx
        data = region2d[torch.from_numpy((idx + soff[:, None]).astype(np.int64)).to(dev)].cpu().numpy().view(np.uint32)
        W = data.reshape(nl, J, 4, 8, 4).reshape(nl, J, 32, 4)
        Wb = W.view(np.uint8).reshape(nl, J, 32, 16)
        A = E4M3[Wb[:, :, FA_T, 4 * FA_W + FA_B]]                       # (nl, J, 2, 16, 16) float64
        Y = np.einsum("ljhrk,jhqkn->lqrn", A, K); Ya = np.einsum("ljhrk,jhqkn->lqrn", np.abs(A), np.abs(K))
        Y32 = optr[:, s].view(np.float32).astype(np.float64)[:, :, FC_T, FC_I]                  # (nl, NT, 16, 8)
        e = float(np.max(np.abs(Y32 - Y) / (Ya + 1e-30)))
        worst = max(worst, e if np.isfinite(e) else float("inf"))       # a NaN or inf output fails the check
        Yi = np.einsum("ljhrk,jhqkn->lqrn", E4M3_I[Wb[:, :, FA_T, 4 * FA_W + FA_B]], Kint)   # exact sum * 2^19, int64
        g64 = Y32 * 524288.0                                           # GPU value * 2^19, exact in float64
        rne = (Yi.astype(np.float64) / 524288.0).astype(np.float32)    # exact sum rounded once to FP32 (RNE)
        d_ex = g64 != Yi.astype(np.float64); d_rn = rne.view(np.uint32) != optr[:, s].view(np.uint32)[:, :, FC_T, FC_I]
        ex["n"] += Yi.size; ex["diff_exact"] += int(d_ex.sum()); ex["diff_rne"] += int(d_rn.sum()); ex["zero"] += int((Yi == 0).sum())
        nzm = Yi != 0
        cl = np.clip(np.floor(np.log2(np.abs(Yi[nzm]).astype(np.float64) / 524288.0)).astype(np.int64), EXB[0], EXB[-1])
        dex, drn = d_ex[nzm], d_rn[nzm]
        for b_ in np.unique(cl):
            m_ = cl == b_
            t_ = ex["bins"].setdefault(int(b_), [0, 0, 0])
            t_[0] += int(m_.sum()); t_[1] += int(dex[m_].sum()); t_[2] += int(drn[m_].sum())
        if mode in (13, 14):                                          # fmix32 per word, keyed fold, Horner per round
            mw = fmix32_np(optr[:, s].reshape(nl, NT, 32, 4)).astype(np.uint64)           # (l, q, t, c)
            mwt = mw.transpose(0, 2, 1, 3).reshape(nl, 32, WPS)                           # word i = 4q + c
            Y6 = (mwt[:, None] * MK[None]).sum(axis=(2, 3), dtype=np.uint64)              # (l, r)
            D = D * MMr[None, :] + Y6
        if mode in (15, 16):                                          # raw f32 bits, one keyed row, Horner per round
            wt = optr[:, s].reshape(nl, NT, 32, 4).transpose(0, 2, 1, 3).reshape(nl, 32, WPS).astype(np.uint64)
            D1 = D1 * M1 + (wt * MK1[None]).sum(axis=(1, 2), dtype=np.uint64)
        sn = U64(((s + 1) * C_STEP) & M64)
        if mode in (9, 11, 13, 16):
            a = (W.astype(np.uint64) + nh[None, None]) & U64(M32)
            F = (a[..., 0] * a[..., 1] + a[..., 2] * a[..., 3]).sum(axis=(1, 2), dtype=np.uint64)
            x = mix64_np(F + lanemix + sn)
        elif mode == 14:
            x = mix64_np(D[:, 0] + P[1] * D[:, 1] + P[2] * D[:, 2] + P[3] * D[:, 3] + lanemix + sn)
        elif mode == 15:
            x = mix64_np(D1 + lanemix + sn)
        else:
            x = mix64_np(E[:, s] + lanemix + sn)
    if mode in (13, 14):
        dig = np.concatenate([D, x[:, None], np.zeros((nl, 1), np.uint64)], axis=1)
        return dict(addrs=addrs, out=x, dig=dig, fp_err=worst, exact=ex)
    if mode in (15, 16):
        return dict(addrs=addrs, out=x, dig=np.stack([D1, x], axis=1), fp_err=worst, exact=ex)
    if mode == 11:                                                    # rotate-xor fold of each thread's words
        f = np.zeros(nl * 32, np.uint64)
        for i in range(words.shape[1]):
            f = (((f << U64(1)) | (f >> U64(31))) & U64(M32)) ^ words[:, i].astype(np.uint64)
        dig = f.astype(np.uint32).reshape(nl, 32)
    else:
        dig = blake3_many(k["kw"], words.view(np.uint8).reshape(nl * 32, -1)).reshape(nl, 256)
    return dict(addrs=addrs, out=x, dig=dig, fp_err=worst, exact=ex)

TOP_TOL = 2.0 ** -14                 # |y32 - y64| <= tol * sum |a k| (f32 accumulation of <= 128 exact products)

def verify_top(tr, ch, nonce, region2d):
    # tr: trace launch (addresses of every lane, op outputs of tr.sample), ch: timed kernel, same nonce
    sel = tr.sample; nl = sel.size; NT = tr.tn // 8
    optr = tr.optrace.cpu().numpy().view(np.uint32)[: nl * tr.S * NT * 128].reshape(nl, tr.S, NT, 32, 4)
    r = replay_top(region2d, tr.nblk, sel, tr.mode, tr.B, tr.S, tr.tn, nonce, optr, G=tr.G)
    o1, o2 = tr.outputs(), ch.outputs(); bad = []
    if not np.array_equal(tr.traces()[sel], r["addrs"]): bad.append("addresses")
    if not np.array_equal(o1[0][sel], r["out"]): bad.append("outputs")
    if not np.array_equal(o1[1][sel], r["dig"]): bad.append("thread hashes (chaining values)")
    if not (np.array_equal(o1[0], o2[0]) and np.array_equal(o1[1], o2[1]) and o1[2] == o2[2]): bad.append("trace != timed kernel")
    if o1[2] is not None:
        if o1[2] != response_ref(nonce, o1[1]): bad.append("response(gpu digests)")
        if tr.fused and o1[2] != two_kernel_response(tr, nonce): bad.append("fused != two-kernel response")
        if nl == tr.lanes and o1[2] != response_ref(nonce, r["dig"]): bad.append("response(replayed lane records)")
    if not r["fp_err"] <= TOP_TOL: bad.append(f"fp error {r['fp_err']:.3g}")
    for c in (tr, ch):
        if c.fused and int(c.fcnt.abs().sum().item()) != 0: bad.append("fused counters not reset")
        if c.error(): bad.append(f"error flag {c.error()}")
    return bad, dict(fp_err=r["fp_err"], lanes_replayed=int(nl), addresses_checked=int(nl * tr.S * tr.B), exact=r["exact"])

# ------------------------------------------------------------------------------------------------------ source hash
# The sha256 of this module's sources (lane_chain.py and lane_chain_*, notes excluded, C-locale name order) goes into
# every result row as cr_chain_hash. On the original cluster a clean compute-sanitizer pass of `check` was recorded in a
# ledger and `measure` refused to run without one; that gate is not part of this repository: ledger_record only reports
# the pass, and ledger_ok always allows (both kept because other studies import this module).
def module_hash():
    files = sorted((f for f in [f"{HERE}/lane_chain.py"] + glob.glob(f"{HERE}/lane_chain_*")
                    if os.path.isfile(f) and not f.endswith(("_notes.md", "_release.py"))
                    and not os.path.basename(f).startswith(("lane_chain_bench", "lane_chain_selftest"))),
                   key=lambda p: os.path.basename(p).encode())
    hs = hashlib.sha256()
    for f in files:
        with open(f, "rb") as fh: hs.update(fh.read())
    return hs.hexdigest()

def ledger_record():
    print(f"   BRINGUP PASS: lane_chain (source {module_hash()[:12]})", flush=True)

def ledger_ok():
    return True

# ------------------------------------------------------------------------------------------------------ helpers
def filler(nbytes, seed=20261204, e4m3=False):
    # random bytes; e4m3: only finite E4M3 codes (0..254 without 0x7F; 0x7F and 0xFF are NaN), for task 5
    assert nbytes % BLK == 0
    t = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
    g = torch.Generator(device="cuda").manual_seed(seed)
    for i in range(0, nbytes, GiB):
        n = min(GiB, nbytes - i)
        if e4m3:
            r = torch.randint(0, 254, (n,), generator=g, device="cuda", dtype=torch.uint8)
            t[i:i + n] = r + (r >= 127).to(torch.uint8)
        else:
            t[i:i + n] = torch.randint(0, 256, (n,), generator=g, device="cuda", dtype=torch.uint8)
    return t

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
                l2_bytes=getattr(p, "L2_cache_size", None), nvidia_smi=smi, compute_apps=apps or "none",
                torch=torch.__version__, cuda=torch.version.cuda, cuda_visible=os.environ.get("CUDA_VISIBLE_DEVICES"))

def steps_for(vol, lanes, B):
    m = max(1, 16 // B)                          # S*B a multiple of 16 (mode 4), same S for every mode at a point
    return max(m, int(round(vol / (lanes * B * BLK) / m)) * m)

class Timer:
    def __init__(self):
        self.flush = torch.zeros(FLUSH, dtype=torch.uint8, device="cuda")
        self.e = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    def once(self, ch, nonce):
        self.flush.add_(1)                       # evicts L2 (256 MiB written) before the timed launch
        e0, e1, e2 = self.e
        e0.record(); ch.launch(nonce); e1.record(); ch.launch_hash(); e2.record(); torch.cuda.synchronize()
        return e0.elapsed_time(e1) * 1e3, e1.elapsed_time(e2) * 1e3

_NV = {}
def power_window(ch, nonce0, median_us, seconds=1.5):
    # back-to-back launches (main kernel + response hash, fresh nonce each) for ~seconds; power from the GPU's energy
    # counter over the window after a 30% ramp, SM clock and clock-event reasons (software power cap 0x4, hardware
    # slowdown 0x8) sampled every 10 ms
    try:
        if "h" not in _NV:
            import pynvml as Nv
            Nv.nvmlInit()
            u = str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid)
            u = u if u.startswith("GPU-") else "GPU-" + u
            try: h = Nv.nvmlDeviceGetHandleByUUID(u)
            except Exception: h = Nv.nvmlDeviceGetHandleByUUID(u.encode())
            _NV.update(m=Nv, h=h)
        Nv, h = _NV["m"], _NV["h"]; Nv.nvmlDeviceGetTotalEnergyConsumption(h)
    except Exception as e:
        return dict(error=f"no NVML: {e}")
    reasons = getattr(Nv, "nvmlDeviceGetCurrentClocksEventReasons", None) or Nv.nvmlDeviceGetCurrentClocksThrottleReasons
    samples, stop = [], threading.Event()
    def sampler():
        while not stop.is_set():
            try: samples.append((time.time(), Nv.nvmlDeviceGetTotalEnergyConsumption(h), Nv.nvmlDeviceGetPowerUsage(h) / 1e3,
                                 Nv.nvmlDeviceGetClockInfo(h, Nv.NVML_CLOCK_SM), reasons(h)))
            except Exception: pass
            time.sleep(0.01)
    n = max(10, int(seconds * 1e6 / max(median_us, 1.0)))
    th = threading.Thread(target=sampler, daemon=True); th.start()
    t0 = time.time()
    for i in range(n):
        ch.launch(nonce0 + i); ch.launch_hash()
        if i % 64 == 63: torch.cuda.synchronize()
    torch.cuda.synchronize(); t1 = time.time(); stop.set(); th.join()
    mid = [x for x in samples if t0 + 0.3 * (t1 - t0) <= x[0] <= t1]
    if len(mid) < 3: return dict(error="too few samples", n=len(samples))
    pe = (mid[-1][1] - mid[0][1]) / 1e3 / (mid[-1][0] - mid[0][0])
    pn = sorted(x[2] for x in mid); ck = sorted(x[3] for x in mid)
    cap = sum(1 for x in mid if x[4] & 0x4) / len(mid); hw = sum(1 for x in mid if x[4] & 0x8) / len(mid)
    return dict(power_w_energy=round(pe, 1), power_w_nvml_median=pn[len(pn) // 2], clock_mhz_median=ck[len(ck) // 2],
                clock_mhz_min=ck[0], frac_sw_power_cap=round(cap, 3), frac_hw_slowdown=round(hw, 3), samples=len(mid),
                window_s=round(t1 - t0, 3), launches=n, us_per_launch_window=round((t1 - t0) / n * 1e6, 2))

# ------------------------------------------------------------------------------------------------------------- check
def check():
    h0 = module_hash()
    log(f"BRINGUP lane_chain hash {h0[:12]} (source tag {source_tag()}), sanitizer pass: {os.environ.get('HK_SANITIZE') == '1'}")
    assert core_b3.test_vectors(), "numpy BLAKE3 fails the official vectors"
    rng = np.random.default_rng(1)
    for L in (32, 64, 1024, 1056, 2048, 3072, 5120, 16384 + 192):
        msgs = rng.integers(0, 256, (3, L), dtype=np.uint8); kw = rng.integers(0, 2 ** 32, 8, dtype=np.uint64).astype(np.uint32)
        got = blake3_many(kw, msgs)
        for i in range(3): assert core_b3.words_hex(got[i]) == core_b3.blake3_keyed(kw, msgs[i]), ("blake3_many", L)
    log("blake3_many equals core_b3.blake3_keyed (8 lengths x 3 messages)")
    e = ext()
    n = 0
    for L in (32, 1024, 1056, 4096 + 32, 33 * KiB + 48, 64 * KiB, 1024 * KiB, 1024 * KiB + 32, 1500 * KiB):   # to 1500 chunks
        words = torch.randint(-2 ** 31, 2 ** 31, (L // 4,), dtype=torch.int32, device="cuda")
        nch = -(-L // 1024); grp = -(-nch // 1024)
        cvs = torch.zeros(nch * 8, dtype=torch.int32, device="cuda"); cvs2 = torch.zeros(grp * 8, dtype=torch.int32, device="cuda")
        resp = torch.zeros(8, dtype=torch.int32, device="cuda")
        for nonce in (3, -7):
            e.hash_buf(words.data_ptr(), L, nonce, cvs.data_ptr(), cvs2.data_ptr(), resp.data_ptr()); torch.cuda.synchronize()
            got = core_b3.words_hex(resp.cpu().numpy().view(np.uint32))
            ref = core_b3.blake3_keyed(keys(nonce)["kw"], words.cpu().numpy().view(np.uint8))
            assert got == ref, ("final hash kernels", L, nonce, got, ref); n += 1
    log(f"final-hash kernels equal the numpy BLAKE3 on {n} buffers (32 B .. 1500 KiB)")
    # small configurations on a 4.5 GiB region (byte offsets past 2^32), every lane replayed on the host
    region = filler(4 * GiB + 512 * MiB, e4m3=True); nblk = region.numel() // BLK; r2 = region.view(torch.int32).view(nblk, 32)
    log(f"check region: {region.numel() / GiB:.2f} GiB, {nblk} blocks (finite E4M3 codes only)")
    n = addrs = 0
    for B in BS + [32]:
        m4 = max(1, 16 // B)
        for mode in ([m for m in MODES if m not in TOP_MODES] if B != 32 else B32_MODES):
            base = [(1, 1), (13, 3), (40, 8), (9, 17)] if mode != 4 else \
                   [(1, m4), (13, 2 * m4), (9, 512 // B), (5, 768 // B), (3, 1088 // B)]       # 1, 2, 3, 5 chunks
            if mode == 4 and B == 16: base.append((7, 1))
            if mode in FUSED: base += [(1057, 2), (33, 3)]       # 34 chunks (two tree levels), a 1-lane last chunk
            for minb in (4, 8):
                for lanes, S in base:
                    if mode == 4 and (S * B) % 16: continue
                    outs = {}
                    for trace in (True, False):
                        ch = Chain(region, mode, B, S, lanes, minb, trace=trace)
                        nonce = 1000 + 17 * n
                        ch.run(nonce)
                        tr = ch.traces() if trace else None
                        bad, na = verify(ch, nonce, np.arange(lanes), r2, trace=tr, full_resp_from_replay=True)
                        if bad: log(f"FAIL {MODES[mode]} B={B} minb={minb} lanes={lanes} S={S} trace={trace}: {bad}"); raise SystemExit(1)
                        o = ch.outputs(); outs[trace] = o
                        n += 1; addrs += na if trace else 0
                        del ch
            log(f"B={B} {MODES[mode]}: all small configurations agree with the host replay ({n} launches so far, {addrs} addresses checked)")
    # the measure() geometries (4224 and 8448 lanes) at small S: trace and timed kernels, sampled lanes replayed
    nsm = torch.cuda.get_device_properties(0).multi_processor_count
    for wps, minb in GEOMS:
        lanes = wps * nsm
        for B in BS + ([32] if wps == 32 else []):
            S = max(2, 16 // B)
            for mode in ([m for m in MODES if m not in TOP_MODES] if B != 32 else B32_MODES):
                nonce = 50000 + 31 * n
                tr_ch = Chain(region, mode, B, S, lanes, minb, trace=True); tr_ch.run(nonce)
                ch = Chain(region, mode, B, S, lanes, minb, trace=False); ch.run(nonce)
                sel = sample_lanes(lanes, seed=n)
                bad, na = verify(tr_ch, nonce, sel, r2, trace=tr_ch.traces())
                bad2, _ = verify(ch, nonce, sel, r2)
                o1, o2 = tr_ch.outputs(), ch.outputs()
                same = np.array_equal(o1[0], o2[0]) and (o1[1] is None or np.array_equal(o1[1], o2[1])) and o1[2] == o2[2]
                inf = ch.info()
                if bad or bad2 or not same:
                    log(f"FAIL geometry {wps} warps/SM B={B} {MODES[mode]}: {bad} {bad2} same={same}"); raise SystemExit(1)
                log(f"geometry {wps} w/SM ({lanes} lanes) B={B} S={S} {MODES[mode]:8s}: {len(sel)} lanes replayed, all lanes "
                    f"equal between trace and timed kernels; regs {inf['regs']} local {inf['local_bytes']} B, "
                    f"{inf['ctas_per_sm']} CTAs/SM (need {minb}), co-resident {inf['coresident']}")
                n += 2; addrs += na
                del tr_ch, ch
    # task 5: FP16 HMMA op + BLAKE3 per round (32 warps/SM), every lane of the small cases sampled
    worst = 0.0
    for B in (8, 16):
        for mode, tns in ((9, (8, 16, 32, 64)), (10, (32, 64)), (11, (8, 16, 32, 64)), (13, (8, 16)), (14, (8, 16)), (15, (8,))):
            for tn in tns:
                for lanes, S in ((1, 4), (13, 8), (40, 4), (3, 36)) + (((2, 600),) if mode == 15 else ()):
                    nonce = 90000 + 13 * n
                    tr = Chain(region, mode, B, S, lanes, 4, trace=True, tn=tn, sample=np.arange(lanes)); tr.run(nonce)
                    ch = Chain(region, mode, B, S, lanes, 4, tn=tn); ch.run(nonce)
                    bad, inf = verify_top(tr, ch, nonce, r2)
                    o1 = ch.outputs(); ch.run(nonce); o2 = ch.outputs()
                    if not (np.array_equal(o1[0], o2[0]) and np.array_equal(o1[1], o2[1]) and o1[2] == o2[2]): bad.append("repeat differs")
                    if bad: log(f"FAIL {MODES[mode]} TN={tn} B={B} lanes={lanes} S={S}: {bad}"); raise SystemExit(1)
                    worst = max(worst, inf["fp_err"]); n += 3; addrs += inf["addresses_checked"]
                    del tr, ch
                log(f"task 5 {MODES[mode]} TN={tn} B={B}: small cases agree (fp error max so far {worst:.3g} of sum|a k|)")
    nsm = torch.cuda.get_device_properties(0).multi_processor_count
    for B in (8, 16):
        for mode, tn in ((9, 8), (9, 64), (10, 32), (11, 64), (13, 8), (14, 16), (15, 8)):
            lanes, S = 32 * nsm, 4; nonce = 95000 + n
            sel = sample_lanes(lanes, seed=n)
            tr = Chain(region, mode, B, S, lanes, 4, trace=True, tn=tn, sample=sel); tr.run(nonce)
            ch = Chain(region, mode, B, S, lanes, 4, tn=tn); ch.run(nonce)
            bad, inf = verify_top(tr, ch, nonce, r2)
            if bad: log(f"FAIL geometry {MODES[mode]} TN={tn} B={B}: {bad}"); raise SystemExit(1)
            worst = max(worst, inf["fp_err"]); n += 2; addrs += inf["addresses_checked"]
            log(f"task 5 geometry {lanes} lanes {MODES[mode]} TN={tn} B={B}: {sel.size} lanes replayed; {ch.info()}")
            del tr, ch
    log(f"task 5: fp error max {worst:.3g} of sum |a k| (tolerance {TOP_TOL:.3g})")
    torch.cuda.synchronize()
    if module_hash() != h0: log("BRINGUP ABORTED: source changed during the run"); raise SystemExit(1)
    log(f"check: {n} launches verified, {addrs} addresses checked against the host replay, error flags 0")
    ledger_record()
    print("CHECK PASS", flush=True)

# --------------------------------------------------------------------------------------------------------- measure
def measure(stage, vols=None, power=True):
    assert ledger_ok(), "lane_chain's current source has no sanitized bring-up pass"
    modes = {1: [0, 1], 2: [0, 1, 2, 3, 4, 5], 3: [0, 1, 6], 4: [1, 2, 7, 5, 8], 7: [1, 5, 12]}[stage]
    if stage == 7: vols = vols or [1_300_000_000, 4 * GiB]
    if stage == 4: vols = vols or [64 * MiB, 1_300_000_000, 4 * GiB]
    vols = vols or VOLS
    os.makedirs(OUT, exist_ok=True)
    info = gpu_info(); log(f"GPU before allocation: {json.dumps(info)}")
    ext()
    t0 = time.time(); region = filler(REGION); nblk = region.numel() // BLK; r2 = region.view(torch.int32).view(nblk, 32)
    log(f"region {REGION / GiB:.2f} GiB = {nblk} blocks of 128 B, filled in {time.time() - t0:.1f} s")
    nsm = torch.cuda.get_device_properties(0).multi_processor_count
    tm = Timer(); rows, points = [], []
    nonce = [10 ** 6 * stage]
    def fresh():
        nonce[0] += 1; return nonce[0]
    tag = f"{JOB}_s{stage}"
    for vol in vols:
        for wps, minb in GEOMS:
            lanes = wps * nsm
            for B in BS + ([32] if (stage == 3 and wps == 32) else []):
                S = steps_for(vol, lanes, B); V = lanes * S * B * BLK
                pm = [m for m in modes if B != 32 or m in B32_MODES]
                chs = {m: Chain(region, m, B, S, lanes, minb) for m in pm}
                ver = {}
                for m in pm:                  # verification: trace launch, timed kernel, host replay
                    nv = fresh()
                    tr = Chain(region, m, B, S, lanes, minb, trace=True); tr.run(nv); chs[m].run(nv)
                    sel = sample_lanes(lanes, seed=nv)
                    full = (vol == min(vols) and m in (2, 3, 4, 5, 7, 8, 12))
                    t1 = time.time()
                    bad, na = verify(tr, nv, np.arange(lanes) if full else sel, r2, trace=tr.traces(), full_resp_from_replay=full)
                    bad2, _ = verify(chs[m], nv, sel, r2)
                    o1, o2 = tr.outputs(), chs[m].outputs()
                    same = np.array_equal(o1[0], o2[0]) and (o1[1] is None or np.array_equal(o1[1], o2[1])) and o1[2] == o2[2]
                    ver[m] = dict(ok=not bad and not bad2 and same, lanes_replayed=int(lanes if full else len(sel)),
                                  addresses_checked=int(na), all_lanes_equal_trace_vs_timed=bool(same), problems=bad + bad2,
                                  replay_s=round(time.time() - t1, 1), response_checked=o1[2] is not None,
                                  response_from_full_replay=bool(full))
                    del tr
                    if not ver[m]["ok"]: log(f"VERIFY FAIL {MODES[m]} vol={V} wps={wps} B={B}: {ver[m]}")
                torch.cuda.empty_cache()
                for m in pm:                  # warm-up
                    chs[m].run(fresh())
                ts = {m: [] for m in pm}
                for rep in range(REPS):          # interleaved: one launch of each mode per round
                    for m in pm:
                        nn = fresh()
                        tmain, thash = tm.once(chs[m], nn)
                        ts[m].append((tmain, thash))
                        rows.append(dict(stage=stage, mode=MODES[m], vol_target=vol, volume_bytes=V, wps=wps, lanes=lanes, B=B,
                                         S=S, bytes_in_flight=lanes * B * BLK, rep=rep, nonce=nn,
                                         time_main_us=round(tmain, 3), time_hash_us=round(thash, 3),
                                         time_total_us=round(tmain + thash, 3)))
                for m in pm:
                    err = chs[m].error(); inf = chs[m].info()
                    tmn = float(np.median([a for a, b in ts[m]])); thh = float(np.median([b for a, b in ts[m]]))
                    tt = float(np.median([a + b for a, b in ts[m]]))
                    p = dict(stage=stage, mode=MODES[m], vol_target=vol, volume_bytes=V, wps=wps, lanes=lanes, B=B, S=S,
                             bytes_in_flight=lanes * B * BLK, median_main_us=tmn, median_hash_us=thh, median_total_us=tt,
                             min_main_us=float(min(a for a, b in ts[m])), max_main_us=float(max(a for a, b in ts[m])),
                             bw_tbps=V / tmn / 1e6, step_us=tmn / S, err=err, verify=ver[m], **inf)
                    if power and vol >= 1_000_000_000:
                        p["power"] = power_window(chs[m], fresh() + 10 ** 5, tt)
                        nonce[0] += 10 ** 5 + p["power"].get("launches", 0) + 1
                    points.append(p)
                    log(f"V={V / MiB:8.1f} MiB {wps} w/SM B={B:2d} S={S:5d} {MODES[m]:8s}: main {tmn:9.2f} us "
                        f"({V / tmn / 1e6:.3f} TB/s, {tmn / S:.3f} us/step) hash {thh:6.2f} us; in flight "
                        f"{lanes * B * BLK / MiB:.2f} MiB; regs {inf['regs']} local {inf['local_bytes']} "
                        f"CTAs/SM {inf['ctas_per_sm']}; verify {'ok' if ver[m]['ok'] else 'FAIL'} "
                        f"({ver[m]['lanes_replayed']} lanes); err {err}" + (f"; power {p['power']}" if 'power' in p else ""))
                del chs; torch.cuda.empty_cache()
                write_out(tag, info, rows, points, stage)
    info_after = gpu_info()
    write_out(tag, info, rows, points, stage, info_after)
    plot(points, f"{OUT}/{tag}.png", stage)
    log(f"wrote {OUT}/{tag}.csv ({len(rows)} launches), .json, .png")

TOP_VARIANTS = [("chain", 1, 8), ("top_i8", 9, 8), ("top_i16", 9, 16), ("top_i32", 9, 32), ("top_i64", 9, 64),
                ("top_ii32", 10, 32), ("top_ii64", 10, 64)]

MIX_VARIANTS = [("chain", 1, 8), ("top_op8", 11, 8), ("top_op16", 11, 16), ("mix_i8", 13, 8), ("mix_i16", 13, 16),
                ("mix_ii8", 14, 8), ("mix_ii16", 14, 16)]
OP_VARIANTS = [("chain", 1, 8), ("top_op8", 11, 8), ("top_op16", 11, 16), ("top_op32", 11, 32), ("top_op64", 11, 64),
               ("top_i8", 9, 8)]

def measure5(verify_only=False, power=True, variants=None, tagx=""):
    # task 5: chain (read-only reference) and the FP16 tensor-op + BLAKE3 modes, 32 warps/SM, B = 8 and 16,
    # 1.3 GB and 4 GiB, interleaved; every variant verified (trace + host replay + float64), repeated launches and
    # (with --verify-only, in a second job) a second GPU must reproduce every response and chaining value
    assert ledger_ok(), "lane_chain's current source has no sanitized bring-up pass"
    os.makedirs(OUT, exist_ok=True)
    info = gpu_info(); log(f"GPU before allocation: {json.dumps(info)}")
    ext()
    region = filler(REGION, e4m3=True); nblk = region.numel() // BLK; r2 = region.view(torch.int32).view(nblk, 32)
    torch.cuda.synchronize(); log(f"region {REGION / GiB:.2f} GiB of finite E4M3 codes")
    nsm = torch.cuda.get_device_properties(0).multi_processor_count; lanes = 32 * nsm
    tm = Timer(); rows, points, det = [], [], []
    nonce = [5 * 10 ** 6]
    def fresh():
        nonce[0] += 1; return nonce[0]
    TOP_V = variants or TOP_VARIANTS
    tag = f"{JOB}_s5{tagx}" + ("_verify" if verify_only else "")
    for ci, (vol, B) in enumerate([(v, b) for v in (1_300_000_000, 4 * GiB) for b in (8, 16)]):
        S = max(4, int(round(vol / (lanes * B * BLK) / 4)) * 4); V = lanes * S * B * BLK
        chs = {name: Chain(region, m, B, S, lanes, 4, tn=tn) for name, m, tn in TOP_V}
        ver = {}
        for vi, (name, m, tn) in enumerate(TOP_V):
            nv = 7 * 10 ** 6 + 100 * ci + vi           # fixed per configuration: the second GPU job uses the same
            sel = sample_lanes(lanes, seed=nv)
            t1 = time.time()
            if m in TOP_MODES:
                tr = Chain(region, m, B, S, lanes, 4, trace=True, tn=tn, sample=sel); tr.run(nv); chs[name].run(nv)
                bad, inf = verify_top(tr, chs[name], nv, r2); del tr
            else:
                tr = Chain(region, m, B, S, lanes, 4, trace=True); tr.run(nv); chs[name].run(nv)
                bad, na = verify(tr, nv, sel, r2, trace=tr.traces()); bad2, _ = verify(chs[name], nv, sel, r2); bad += bad2
                inf = dict(lanes_replayed=int(sel.size), addresses_checked=int(na)); del tr
            o1 = chs[name].outputs(); chs[name].run(nv); o2 = chs[name].outputs()
            rep_same = bool(np.array_equal(o1[0], o2[0]) and (o1[1] is None or np.array_equal(o1[1], o2[1])) and o1[2] == o2[2])
            if not rep_same: bad.append("repeated launch differs")
            dg = hashlib.sha256(o1[1].tobytes()).hexdigest() if o1[1] is not None else None
            det.append(dict(vol=vol, B=B, S=S, variant=name, nonce=nv, response=o1[2], digests_sha256=dg,
                            outputs_sha256=hashlib.sha256(o1[0].tobytes()).hexdigest(), gpu_uuid=info["uuid"]))
            ver[name] = dict(ok=not bad, problems=bad, repeat_bit_identical=rep_same, replay_s=round(time.time() - t1, 1), **inf)
            log(f"verify V={V / 1e9:.3f} GB B={B} {name}: {'ok' if not bad else 'FAIL ' + str(bad)} {inf}")
        torch.cuda.empty_cache()
        if not verify_only:
            for name in chs: chs[name].run(fresh())
            ts = {name: [] for name in chs}
            for rep in range(REPS):
                for name in chs:
                    nn = fresh(); tmain, thash = tm.once(chs[name], nn); ts[name].append(tmain)
                    rows.append(dict(stage=5, variant=name, mode=chs[name].mode, tn=chs[name].tn, vol_target=vol,
                                     volume_bytes=V, wps=32, lanes=lanes, B=B, S=S, rep=rep, nonce=nn, time_us=round(tmain, 3)))
            ref = float(np.median(ts["chain"]))
            for name, m, tn in TOP_V:
                inf = chs[name].info(); med = float(np.median(ts[name]))
                p = dict(stage=5, variant=name, mode=MODES[m], tn=tn, vol_target=vol, volume_bytes=V, wps=32, lanes=lanes,
                         B=B, S=S, median_us=med, min_us=float(min(ts[name])), max_us=float(max(ts[name])),
                         x_chain=med / ref, step_us=med / S, bw_tbps=V / med / 1e6, err=chs[name].error(),
                         verify=ver[name], ops_per_round_hmma=(B // 4) * 2 * (tn // 8) if m in TOP_MODES else 0, **inf)
                if power and vol >= 1_000_000_000:
                    p["power"] = power_window(chs[name], fresh() + 10 ** 5, med); nonce[0] += 10 ** 5 + p["power"].get("launches", 0) + 1
                points.append(p)
                log(f"V={V / 1e9:.3f} GB B={B:2d} S={S:4d} {name:9s}: {med:9.2f} us = {med / ref:.3f} x chain "
                    f"({V / med / 1e6:.3f} TB/s); regs {inf['regs']} local {inf['local_bytes']}; verify {'ok' if ver[name]['ok'] else 'FAIL'}"
                    + (f"; power {p['power'].get('power_w_energy')} W {p['power'].get('clock_mhz_median')} MHz" if 'power' in p else ""))
        else:
            for name, m, tn in TOP_V:
                points.append(dict(stage=5, variant=name, tn=tn, vol_target=vol, B=B, S=S, verify=ver[name], err=chs[name].error()))
        del chs; torch.cuda.empty_cache()
    summary = dict(job=JOB, stage=5, verify_only=verify_only, gpu=info, gpu_after=gpu_info(), region="48,000 MiB finite E4M3",
                   cr_chain_hash=module_hash(), source_tag=source_tag(), points=points, determinism=det, tol=TOP_TOL,
                   all_verified=all(p["verify"]["ok"] for p in points), all_err_zero=all(p["err"] == 0 for p in points))
    json.dump(summary, open(f"{OUT}/{tag}.json", "w"), indent=1)
    if rows:
        keys_ = list(rows[0].keys())
        with open(f"{OUT}/{tag}.csv", "w") as f:
            f.write(",".join(keys_) + "\n")
            for r in rows: f.write(",".join(str(r[k]) for k in keys_) + "\n")
    log(f"wrote {OUT}/{tag}.json ({len(rows)} launches)")

NOMIX_V = [("chain", 1, 8), ("nomix_ii8", 15, 8)]
S7 = 600

def nonces7(bi, vi):
    # request 7: an explicit nonce schedule (no shared counter), so that a verify-only job on another GPU recomputes
    # exactly the prover's challenges: the verification nonce, then one fresh nonce per timed launch
    return 9_000_000 + 100 * bi + vi, [9_100_000 + 10_000 * bi + 100 * vi + r for r in range(REPS)]

def measure7(verify_only=False, power=True):
    # request 7: the no-mixer challenge (mode 15: HMMA op at TN = 8, one keyed 64-bit Horner row over the raw FP32
    # output bits, rule ii) with S = 600 rounds per lane, B = 8 and 16, 32 warps/SM, against the read-only chain at
    # the same S and B, interleaved (chain, nomix, chain, ...), a fresh nonce per launch; every nomix challenge's lane
    # records [D, x_S], lane outputs and response go to <tag>_records.npz for the bit-for-bit comparison (compare7)
    assert ledger_ok(), "lane_chain's current source has no sanitized bring-up pass"
    os.makedirs(OUT, exist_ok=True)
    info = gpu_info(); log(f"GPU before allocation: {json.dumps(info)}")
    ext()
    region = filler(REGION, e4m3=True); nblk = region.numel() // BLK; r2 = region.view(torch.int32).view(nblk, 32)
    rsum = int(region.view(torch.int64).sum().item()) & M64          # filler checksum (same seed on every GPU)
    torch.cuda.synchronize(); log(f"region {REGION / GiB:.2f} GiB of finite E4M3 codes, int64 sum {rsum:#018x}")
    nsm = torch.cuda.get_device_properties(0).multi_processor_count; lanes = 32 * nsm
    tm = Timer(); rows, points, recs = [], [], {}
    tag = f"{JOB}_s9" + ("_verify" if verify_only else "")
    def keep(B, nonce, o):                       # lane outputs, lane records, response words of one nomix challenge
        recs[f"B{B}_n{nonce}_out"] = o[0]; recs[f"B{B}_n{nonce}_rec"] = o[1]
        recs[f"B{B}_n{nonce}_resp"] = np.frombuffer(bytes.fromhex(o[2]), dtype=np.uint8).copy()
    for bi, B in enumerate((8, 16)):
        S = S7; V = lanes * S * B * BLK
        chs = {name: Chain(region, m, B, S, lanes, 4, tn=tn) for name, m, tn in NOMIX_V if not (verify_only and m != 15)}
        ver = {}
        for vi, (name, m, tn) in enumerate(NOMIX_V):
            if name not in chs: continue
            nv = nonces7(bi, vi)[0]; sel = sample_lanes(lanes, seed=nv); t1 = time.time()
            if m in TOP_MODES:
                tr = Chain(region, m, B, S, lanes, 4, trace=True, tn=tn, sample=sel); tr.run(nv); chs[name].run(nv)
                bad, inf = verify_top(tr, chs[name], nv, r2); del tr
            else:
                tr = Chain(region, m, B, S, lanes, 4, trace=True); tr.run(nv); chs[name].run(nv)
                bad, na = verify(tr, nv, sel, r2, trace=tr.traces()); bad2, _ = verify(chs[name], nv, sel, r2); bad += bad2
                inf = dict(lanes_replayed=int(sel.size), addresses_checked=int(na)); del tr
            o1 = chs[name].outputs(); chs[name].run(nv); o2 = chs[name].outputs()
            rep_same = bool(np.array_equal(o1[0], o2[0]) and (o1[1] is None or np.array_equal(o1[1], o2[1])) and o1[2] == o2[2])
            if not rep_same: bad.append("repeated launch differs")
            if m == 15: keep(B, nv, o1)
            ver[name] = dict(ok=not bad, problems=bad, repeat_bit_identical=rep_same, replay_s=round(time.time() - t1, 1), **inf)
            log(f"verify V={V / 1e9:.3f} GB B={B} S={S} {name}: {'ok' if not bad else 'FAIL ' + str(bad)} {inf}")
        torch.cuda.empty_cache()
        if not verify_only:
            for vi, (name, m, tn) in enumerate(NOMIX_V): chs[name].run(9_050_000 + 10 * bi + vi)    # warm-up
            ts = {name: [] for name in chs}
            for rep in range(REPS):              # interleaved: chain, nomix, chain, nomix, ...
                for vi, (name, m, tn) in enumerate(NOMIX_V):
                    nn = nonces7(bi, vi)[1][rep]; tmain, thash = tm.once(chs[name], nn); ts[name].append((tmain, thash))
                    if m == 15: keep(B, nn, chs[name].outputs())
                    rows.append(dict(stage=9, variant=name, mode=m, tn=tn, volume_bytes=V, wps=32, lanes=lanes, B=B, S=S,
                                     rep=rep, nonce=nn, time_main_us=round(tmain, 3), time_hash_us=round(thash, 3),
                                     time_total_us=round(tmain + thash, 3)))
            ref = float(np.median([a for a, b in ts["chain"]]))
            for vi, (name, m, tn) in enumerate(NOMIX_V):
                inf = chs[name].info(); mm = float(np.median([a for a, b in ts[name]]))
                mh = float(np.median([b for a, b in ts[name]])); mt = float(np.median([a + b for a, b in ts[name]]))
                p = dict(stage=9, variant=name, mode=MODES[m], tn=tn, volume_bytes=V, wps=32, lanes=lanes, B=B, S=S,
                         median_main_us=mm, median_hash_us=mh, median_total_us=mt, min_main_us=float(min(a for a, b in ts[name])),
                         max_main_us=float(max(a for a, b in ts[name])), main_x_chain=mm / ref, total_x_chain=mt / ref,
                         step_us=mm / S, bw_tbps=V / mm / 1e6, err=chs[name].error(), verify=ver[name],
                         timed_nonces=nonces7(bi, vi)[1], **inf)
                if power: p["power"] = power_window(chs[name], 20_000_000 + 1_000_000 * (2 * bi + vi), mt)
                points.append(p)
                log(f"V={V / 1e9:.3f} GB B={B:2d} S={S} {name:9s}: main {mm:9.2f} us = {mm / ref:.3f} x chain, hash {mh:6.2f} us, "
                    f"challenge {mt:9.2f} us = {mt / ref:.3f} x chain ({V / mm / 1e6:.3f} TB/s); regs {inf['regs']} local "
                    f"{inf['local_bytes']}; verify {'ok' if ver[name]['ok'] else 'FAIL'}"
                    + (f"; power {p['power'].get('power_w_energy')} W {p['power'].get('clock_mhz_median')} MHz" if 'power' in p else ""))
        else:                                    # second GPU: recompute every challenge the prover timed
            name = "nomix_ii8"; ch = chs[name]
            for nn in nonces7(bi, 1)[1]:
                ch.run(nn); keep(B, nn, ch.outputs())
            points.append(dict(stage=9, variant=name, B=B, S=S, verify=ver[name], err=ch.error(), recomputed=REPS + 1))
            log(f"verify-only B={B}: {REPS + 1} challenges recomputed, err {ch.error()}")
        del chs; torch.cuda.empty_cache()
    np.savez(f"{OUT}/{tag}_records.npz", **recs)
    summary = dict(job=JOB, stage=9, verify_only=verify_only, gpu=info, gpu_after=gpu_info(), region="48,000 MiB finite E4M3",
                   region_int64_sum=f"{rsum:#018x}", S=S7, reps=REPS, record_layout="per lane [D u64 LE, x_S u64 LE], lanes in order",
                   cr_chain_hash=module_hash(), source_tag=source_tag(), points=points, tol=TOP_TOL,
                   all_verified=all(p["verify"]["ok"] for p in points), all_err_zero=all(p["err"] == 0 for p in points))
    json.dump(summary, open(f"{OUT}/{tag}.json", "w"), indent=1)
    if rows:
        keys_ = list(rows[0].keys())
        with open(f"{OUT}/{tag}.csv", "w") as f:
            f.write(",".join(keys_) + "\n")
            for r in rows: f.write(",".join(str(r[k]) for k in keys_) + "\n")
    log(f"wrote {OUT}/{tag}.json, _records.npz ({len(recs) // 3} challenges), {len(rows)} timed launches")

def compare7(tp, tv):
    # request 7, CPU only: the prover's and the verifier's saved challenges, bit for bit (lane outputs, every lane
    # record, response), and each response against the host BLAKE3 of the prover's lane records
    P, Vz = np.load(f"{OUT}/{tp}_records.npz"), np.load(f"{OUT}/{tv}_records.npz")
    jp, jv = json.load(open(f"{OUT}/{tp}.json")), json.load(open(f"{OUT}/{tv}.json"))
    ids = sorted({f.rsplit("_", 1)[0] for f in P.files})
    res = []
    for cid in ids:
        B, nonce = int(cid.split("_")[0][1:]), int(cid.split("_")[1][1:])
        same = {k: (f"{cid}_{k}" in Vz.files) and np.array_equal(P[f"{cid}_{k}"], Vz[f"{cid}_{k}"]) for k in ("out", "rec", "resp")}
        host = core_b3.blake3_keyed(keys(nonce)["kw"], np.ascontiguousarray(P[f"{cid}_rec"]).view(np.uint8).reshape(-1))
        res.append(dict(B=B, nonce=nonce, lanes=int(P[f"{cid}_rec"].shape[0]), **same, host_response=host == P[f"{cid}_resp"].tobytes().hex()))
    out = dict(prover_job=jp["job"], verifier_job=jv["job"], prover_gpu=jp["gpu"]["uuid"], verifier_gpu=jv["gpu"]["uuid"],
               different_gpus=jp["gpu"]["uuid"] != jv["gpu"]["uuid"], prover_hash=jp["cr_chain_hash"], verifier_hash=jv["cr_chain_hash"],
               region_sums=[jp["region_int64_sum"], jv["region_int64_sum"]], challenges=len(res),
               all_bit_identical=all(r["out"] and r["rec"] and r["resp"] for r in res), all_host_response=all(r["host_response"] for r in res),
               verifier_only=sorted({f.rsplit("_", 1)[0] for f in Vz.files} - set(ids)), results=res)
    path = f"{OUT}/{jp['job']}_{jv['job']}_s9_compare.json"; json.dump(out, open(path, "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "results"}, indent=1)); print("wrote", path)

def write_out(tag, info, rows, points, stage, info_after=None):
    summary = dict(job=JOB, stage=stage, gpu=info, gpu_after=info_after, region_bytes=REGION, block_bytes=BLK, reps=REPS,
                   flush_bytes=FLUSH, cr_chain_hash=module_hash(), source_tag=source_tag(), points=points,
                   all_verified=all(p["verify"]["ok"] for p in points), all_err_zero=all(p["err"] == 0 for p in points))
    json.dump(summary, open(f"{OUT}/{tag}.json", "w"), indent=1)
    keys_ = list(rows[0].keys()) if rows else []
    with open(f"{OUT}/{tag}.csv", "w") as f:
        f.write(",".join(keys_) + "\n")
        for r in rows: f.write(",".join(str(r[k]) for k in keys_) + "\n")

def plot(points, path, stage):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    cols = {4: "tab:blue", 8: "tab:orange", 16: "tab:green"}
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6), dpi=140)
    for wps, mk in ((32, "o"), (64, "s")):
        for B in BS:
            for mode, ls in (("chain", "-"), ("counter", "--")):
                pts = sorted((p["volume_bytes"], p["bw_tbps"]) for p in points if p["wps"] == wps and p["B"] == B and p["mode"] == mode)
                if pts: ax[0].plot([a for a, b in pts], [b for a, b in pts], ls, marker=mk, color=cols[B], ms=4,
                                   label=f"{mode} B={B} {wps} w/SM" if mode == "chain" or wps == 32 else None)
    ax[0].set_xscale("log", base=2); ax[0].set_xlabel("volume per launch (bytes)"); ax[0].set_ylabel("TB/s (main kernel)")
    ax[0].set_title("Stage 1: chain (solid) vs counter (dashed)"); ax[0].legend(fontsize=6, ncol=2); ax[0].grid(alpha=0.3)
    big = max(p["vol_target"] for p in points)
    for mode, mk in (("chain", "o"), ("counter", "x")):
        pts = sorted((p["bytes_in_flight"], p["bw_tbps"]) for p in points if p["vol_target"] == big and p["mode"] == mode)
        ax[1].plot([a for a, b in pts], [b for a, b in pts], mk, label=f"{mode}, {big / GiB:.0f} GiB")
    ax[1].set_xscale("log", base=2); ax[1].set_xlabel("bytes in flight (lanes x B x 128)"); ax[1].set_ylabel("TB/s")
    ax[1].set_title("Bandwidth against bytes in flight"); ax[1].legend(fontsize=7); ax[1].grid(alpha=0.3)
    if stage == 2:
        ref = {(p["vol_target"], p["wps"], p["B"]): p["median_main_us"] for p in points if p["mode"] == "chain"}
        labels = []
        for i, mode in enumerate(["counter", "digest", "digest_tc", "digaddr", "blake3"]):
            xs, ys = [], []
            for j, p in enumerate(sorted((p for p in points if p["mode"] == mode and p["vol_target"] == 1_300_000_000),
                                         key=lambda p: (p["wps"], p["B"]))):
                xs.append(j + 0.16 * (i - 2)); ys.append(p["median_total_us"] / ref[(p["vol_target"], p["wps"], p["B"])])
                if i == 0: labels.append(f"{p['wps']}w B{p['B']}")
            ax[2].bar(xs, ys, width=0.16, label=mode)
        ax[2].set_xticks(range(len(labels))); ax[2].set_xticklabels(labels, fontsize=7)
        ax[2].axhline(1.0, color="k", lw=0.8); ax[2].set_ylabel("total time / Stage 1 chain (1.3 GB)")
        ax[2].set_title("Stage 2 variants vs the Stage 1 chain"); ax[2].legend(fontsize=7); ax[2].grid(alpha=0.3, axis="y")
    else:
        for wps, mk in ((32, "o"), (64, "s")):
            for mode, ls in (("chain", "-"), ("counter", "--")):
                pts = sorted((p["B"], p["step_us"]) for p in points if p["vol_target"] == big and p["wps"] == wps and p["mode"] == mode)
                ax[2].plot([a for a, b in pts], [b for a, b in pts], ls, marker=mk, label=f"{mode} {wps} w/SM")
        ax[2].set_xscale("log", base=2); ax[2].set_xlabel("B (blocks per step)"); ax[2].set_ylabel("µs per step")
        ax[2].set_title(f"Time per step at {big / GiB:.0f} GiB"); ax[2].legend(fontsize=7); ax[2].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path)

def replot(s1_tag, s2_tag):
    # summary figure from saved results (CPU only): Stage 1 bandwidth against bytes in flight and against volume,
    # Stage 2 totals at 1.3 GB, 32 warps/SM; colours from common/plotstyle.py
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from common import plotstyle as ps
    s1 = json.load(open(f"{OUT}/{s1_tag}.json"))["points"]; s2 = json.load(open(f"{OUT}/{s2_tag}.json"))["points"]
    col = {"chain": ps.BLUE, "counter": ps.ORANGE, "digest": ps.AQUA, "digest_tc": "#eda100", "digaddr": "#e87ba4",
           "blake3": "#6250d6"}
    fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=150)
    big = 4 * GiB
    for mode in ("chain", "counter"):
        for wps, mk in ((32, "o"), (64, "s")):
            pts = sorted((p["bytes_in_flight"] / MiB, p["bw_tbps"], p["B"]) for p in s1
                         if p["vol_target"] == big and p["wps"] == wps and p["mode"] == mode)
            ax[0].plot([a for a, b, c in pts], [b for a, b, c in pts], marker=mk, ms=8 if mode == "chain" else 7,
                       ls="-" if mode == "chain" else "--", lw=1.5, color=col[mode], mfc=col[mode] if mode == "chain" else "white",
                       label=f"{mode}, {wps} warps/SM")
            if mode == "chain":
                for a, b, c in pts: ax[0].annotate(f"{wps}w B={c}", (a, b), textcoords="offset points",
                                                   xytext=(6, -14) if wps == 64 else (-30, 9), fontsize=7, color=ps.MUTED)
    ax[0].annotate("32 registers: spills", (16.5, 1.9), fontsize=7, color=ps.MUTED, ha="right")
    ax[0].set_xscale("log", base=2); ax[0].set_xticks([2, 4, 8, 16], ["2", "4", "8", "16"])
    ax[0].set_xlabel("bytes in flight = lanes x B x 128 (MiB)"); ax[0].set_ylabel("TB/s (main kernel)")
    ax[0].set_title("Stage 1 at 4 GiB: chain vs counter", fontsize=10); ax[0].legend(fontsize=7, frameon=False); ps.style(ax[0])
    for B, c in ((4, ps.BLUE), (8, ps.ORANGE), (16, ps.AQUA)):
        for mode, ls in (("chain", "-"), ("counter", "--")):
            pts = sorted((p["volume_bytes"], p["bw_tbps"]) for p in s1 if p["wps"] == 32 and p["B"] == B and p["mode"] == mode)
            ax[1].plot([a for a, b in pts], [b for a, b in pts], ls, marker="o", ms=5, color=c, lw=1.5,
                       mfc=c if mode == "chain" else "white", label=f"{mode} B={B}")
    ax[1].set_xscale("log", base=2); ax[1].set_xlabel("volume per launch (bytes)"); ax[1].set_ylabel("TB/s (main kernel)")
    ax[1].set_title("Stage 1, 32 warps/SM: bandwidth vs volume", fontsize=10); ax[1].legend(fontsize=7, ncol=2, frameon=False)
    ps.style(ax[1])
    modes = ["chain", "digest", "digest_tc", "digaddr", "blake3"]; w = 0.15
    pt = {(p["B"], p["mode"]): p for p in s2 if p["vol_target"] == 1_300_000_000 and p["wps"] == 32}
    for i, mode in enumerate(modes):
        for x, B in enumerate((4, 8, 16)):
            p = pt[(B, mode)]; xb = x + (i - 2) * (w + 0.01); ref = pt[(B, "chain")]["median_main_us"]
            ax[2].bar(xb, p["median_main_us"], w, color=col[mode], label=mode if x == 0 else None, zorder=3)
            if mode != "chain":
                ax[2].bar(xb, p["median_hash_us"], w, bottom=p["median_main_us"], color=col[mode], alpha=0.35, hatch="///",
                          edgecolor="white", lw=0, zorder=3)
            tot = p["median_main_us"] + (p["median_hash_us"] if mode != "chain" else 0)
            ax[2].text(xb, tot, f"{tot / ref:.2f}", ha="center", va="bottom", fontsize=6.5, color=ps.MUTED)
    ax[2].set_xticks(range(3), [f"B = {B}" for B in (4, 8, 16)]); ax[2].set_ylabel("µs per launch (1.3 GB)")
    ax[2].set_title("Stage 2 at 1.3 GB, 32 warps/SM (labels: total / chain)", fontsize=10)
    from matplotlib.patches import Patch
    h, l = ax[2].get_legend_handles_labels()
    h.append(Patch(facecolor=ps.GREY, alpha=0.35, hatch="///", edgecolor="white", lw=0)); l.append("response hash (light)")
    ax[2].legend(h, l, fontsize=7, ncol=3, frameon=False, loc="upper center"); ax[2].set_ylim(0, 1800); ps.style(ax[2])
    fig.tight_layout(); path = f"{OUT}/summary_{s1_tag.split('_')[0]}_{s2_tag.split('_')[0]}.png"; fig.savefig(path)
    print("wrote", path)

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    if cmd == "check": check()
    elif cmd == "measure":
        st = int(sys.argv[sys.argv.index("--stage") + 1]) if "--stage" in sys.argv else 1
        if st == 5: measure5(verify_only="--verify-only" in sys.argv, power="--no-power" not in sys.argv)
        elif st == 6: measure5(power="--no-power" not in sys.argv, variants=OP_VARIANTS, tagx="op")
        elif st == 8: measure5(power="--no-power" not in sys.argv, variants=MIX_VARIANTS, tagx="mix")
        elif st == 9: measure7(verify_only="--verify-only" in sys.argv, power="--no-power" not in sys.argv)
        else: measure(st, power="--no-power" not in sys.argv)
    elif cmd == "replot": replot(sys.argv[2], sys.argv[3])
    elif cmd == "compare7": compare7(sys.argv[2], sys.argv[3])
    else: raise SystemExit(f"unknown command {cmd}")

# bfp8_blockhaar_a helper: kernel F, b = 256 fused in one kernel (CUDA sm_90a, own extension in
# build/bfp8_blockhaar_a/kf). Copied from blockhaar_a_kf.py (version 2, the dispatched one); the change is the output
# stage: 1 x 128 block-scaled FP8 (each Y half of a row = 128 columns = one group: amax over the thread's 32 values +
# 2 quad shuffles, scale write hs[(2 j + half) * ld + t]).
# Persistent, one CTA per SM, tiles of 128 (token, block) rows = R_box blocks x T_box tokens (TMA boxes, OOB rows are
# zero-filled on load and clipped on store). 2 consumer warpgroups (64 rows each, cooperative on the tile) + 1 TMA thread.
#   B1^T resident in shared memory (128 KB). Per tile, one ring of 16 KB slots carries, in order:
#     Xg chunks kc = 0..3 ([128 rows x 64 K]), Xu chunks kc = 0..3, B2^T chunks (half h = 0, 1) x (kc = 0..3) ([64 K x 128 N]).
#   (v18d, 2026-11-04 19:00 CET: v17 rounded U to BF16 as a GEMM output, unlike every other path of the module; now
#   H = bf16(silu(G) * U) with silu(G) and U in FP32. To fit the registers, G comes first and U second.)
#   P1: G = Xg @ B1 (wgmma, two m64n128 accumulators, FP32, 128 regs).
#   P2: U = Xu @ B1 in two m64n128 halves (one 64-register FP32 accumulator in turn; the 4 Xu chunks stay in the ring until
#       the second half retires); silu(G) is computed in place in FP32 while each U half runs (16 values after each
#       chunk's wgmma issue, v18e); then
#       H[:, half] = bf16(silu(G) * U) -> registers, already in the wgmma A-fragment layout.
#   P3/P4: Y[:, h] = H @ B2[:, h] (wgmma m64n128k16, A from registers, FP32); Y half 0's quantisation runs during the
#       Y half 1 GEMM; per-row amax -> scale, FP8 via cvt.rn.satfinite -> swizzled staging -> TMA store.
# Every factor is a dense BF16 b x b matmul with FP32 accumulation (c = 256). SiLU: silu_f of the shared HEADER
# (g / (1 + exp(-g)), ex2.approx + div.approx, FP32). Waits on mbarriers are bounded (globaltimer, 2 s): on timeout they
# set *err and continue (never hang or trap).
import os, torch
from torch.utils.cpp_extension import load_inline
from hidden_kernels import bfp8_blockhaar_a_cuda as K

BUILD = os.path.join(K.BUILD, "kf")

KERNEL_F = r'''
__device__ __forceinline__ float bf_lo(uint32_t v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float bf_hi(uint32_t v) { return __uint_as_float(v & 0xFFFF0000u); }

namespace kf {
constexpr int SLOT = 16384, NS = 5, YB = 8192;
constexpr int OFF_B1 = 0, OFF_RING = 131072, OFF_Y = OFF_RING + NS * SLOT, OFF_BAR = OFF_Y + 2 * YB;
constexpr int SMEM = OFF_BAR + 256 + 1024;
static_assert(SMEM <= 232448, "smem");
}

// U half (columns 128 h .. + 127 of U) = Xu @ B1[:, half] into u (m64n128, FP32); bq = B1 base + 16384 h. The Xu chunks
// kc = 0..3 sit in ring slots (qu + kc) % NS (waited for on every call: for the second half the phases are already
// complete and the slots still held, so the waits return at once). After chunk kc's wgmmas are issued, 16 entries of sa
// get silu in place (FP32), so that the MUFU work runs while the wgmmas do; the bounded waits between chunks (and one
// more after the last) are branch boundaries that keep ptxas from sinking that work below the wgmma wait.
// Commit groups: chunks 0-1, 2-3.
__device__ __forceinline__ void u_half(float (&u)[64], float (&sa)[64], uint32_t ring, uint32_t bq, int qu, int wg,
                                       uint32_t bar_full, int* err) {
  using namespace kf;
  asm volatile("mov.b32 %0, %0;" : "+r"(bq));       // opaque: keeps the B descriptors from being hoisted out of the tile loop
#pragma unroll
  for (int kc = 0; kc < 4; ++kc) {
    const int s = (qu + kc) % NS;
    wait_bar(bar_full + 8 * s, ((qu + kc) / NS) & 1, err);
    wgmma_fence();
    const uint32_t xa = ring + s * SLOT + wg * 8192, bb = bq + kc * 32768;
#pragma unroll
    for (int k = 0; k < 4; ++k)
      wgmma_ss_n128(u, make_desc(xa + k * 32, 1024, 1), make_desc(bb + k * 32, 1024, 1), (kc | k) != 0);
    if (kc & 1) wgmma_commit();
#pragma unroll
    for (int i = 0; i < 16; ++i) sa[16 * kc + i] = silu_f(sa[16 * kc + i]);
  }
  wait_bar(bar_full + 8 * ((qu + 3) % NS), ((qu + 3) / NS) & 1, err);   // completed phase, slot held: returns at once
}

// row amax of a 64 x 128 accumulator (rows r, r + 8 of this thread): 32 values each + the quad
__device__ __forceinline__ void amax_rows(const float (&a)[64], float& m0, float& m1) {
  m0 = 0.f; m1 = 0.f;
#pragma unroll
  for (int j = 0; j < 16; ++j) { m0 = amax2(m0, a[4 * j], a[4 * j + 1]); m1 = amax2(m1, a[4 * j + 2], a[4 * j + 3]); }
  m0 = quad_max(m0); m1 = quad_max(m1);
}
// FP8 of 4 column groups (j = 4 kc .. 4 kc + 3) of a 64 x 128 accumulator into the swizzled staging tile
__device__ __forceinline__ void fp8_part(uint32_t ys, const float (&a)[64], int kc, int r, int c, float i0, float i1) {
#pragma unroll
  for (int jj = 0; jj < 4; ++jj) {
    const int j = 4 * kc + jj;
    st_shared_u16(ys + swz<7>(r * 128 + 8 * j + c), pack_e4m3(a[4 * j] * i0, a[4 * j + 1] * i0));
    st_shared_u16(ys + swz<7>((r + 8) * 128 + 8 * j + c), pack_e4m3(a[4 * j + 2] * i1, a[4 * j + 3] * i1));
  }
}

__global__ void __launch_bounds__(384, 1)
kF(const __grid_constant__ CUtensorMap tmX, const __grid_constant__ CUtensorMap tmB1, const __grid_constant__ CUtensorMap tmB2,
   const __grid_constant__ CUtensorMap tmY, float* __restrict__ hs, int ld, long lim_s, int num_tiles, int JT, int R_box,
   int T_box, int nb, int M, int* __restrict__ err) {
  using namespace kf;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  const uint32_t sbase = smem_u32(smem);
  const uint32_t bar_full = sbase + OFF_BAR, bar_empty = bar_full + 8 * NS, bar_b = bar_empty + 8 * NS;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

  if (tid == 0) {
    for (int s = 0; s < NS; ++s) { mbar_init(bar_full + 8 * s, 1); mbar_init(bar_empty + 8 * s, 2); }
    mbar_init(bar_b, 1);
    fence_barrier_init();
  }
  __syncthreads();

  if (warp >= 8) {                                   // ---------------- producer (one thread issues all TMA loads)
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (warp == 8 && lane == 0) {
      mbar_expect_tx(bar_b, 131072);
      for (int kc = 0; kc < 4; ++kc) tma_load_2d(sbase + OFF_B1 + kc * 32768, &tmB1, bar_b, kc * 64, 0);
      int q = 0;
      for (int tile = blockIdx.x; tile < num_tiles; tile += gridDim.x) {
        const int j0 = (tile % JT) * R_box, t0 = (tile / JT) * T_box;
        for (int c = 0; c < 16; ++c, ++q) {
          const int s = q % NS;
          if (q >= NS) wait_bar(bar_empty + 8 * s, ((q / NS) + 1) & 1, err);
          const uint32_t fb = bar_full + 8 * s, dst = sbase + OFF_RING + s * SLOT;
          mbar_expect_tx(fb, SLOT);
          if (c < 8) tma_load_4d(dst, &tmX, fb, (c & 3) * 64, j0, c < 4 ? 0 : 1, t0);     // gate chunks, then up chunks
          else tma_load_2d(dst, &tmB2, fb, (c & 3) * 64, ((c - 8) >> 2) * 128);           // B2^T [64 K x 128 N]
        }
      }
    }
    return;
  }

  // ---------------- consumers: warpgroup wg owns rows 64 wg .. 64 wg + 63 of every tile
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
  const int wg = warp >> 2, wi = warp & 3;
  const bool leader = (wi == 0 && lane == 0);
  const uint32_t ring = sbase + OFF_RING, ys = sbase + OFF_Y + wg * YB;
  const int r = wi * 16 + (lane >> 2), c = 2 * (lane & 3);
  const int rlog = __ffs(R_box) - 1;                 // R_box is a power of two (host-checked)
  wait_bar(bar_b, 0, err);
  int q = 0;
  int prev = -1;                                     // ring slot whose release waits for the next wgmma group to retire
  for (int tile = blockIdx.x; tile < num_tiles; tile += gridDim.x) {
    const int j0 = (tile % JT) * R_box, t0 = (tile / JT) * T_box;
    int jy, ty;
    if (R_box > 64) { jy = j0 + 64 * wg; ty = t0; } else { jy = j0; ty = t0 + wg * (T_box >> 1); }
    float a0[64], a1[64];                            // columns 0..127 / 128..255 of G (FP32), then silu(G) in place
    uint32_t hb[64];
    // ---- P1: G = Xg @ B1
#pragma unroll
    for (int kc = 0; kc < 4; ++kc, ++q) {
      const int s = q % NS;
      wait_bar(bar_full + 8 * s, (q / NS) & 1, err);
      const uint32_t xa = ring + s * SLOT + wg * 8192, bb = sbase + OFF_B1 + kc * 32768;
      wgmma_fence();
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const uint64_t da = make_desc(xa + k * 32, 1024, 1);
        wgmma_ss_n128(a0, da, make_desc(bb + k * 32, 1024, 1), (kc | k) != 0);
        wgmma_ss_n128(a1, da, make_desc(bb + 16384 + k * 32, 1024, 1), (kc | k) != 0);
      }
      wgmma_commit();
      wgmma_wait<1>();
      if (leader && prev >= 0) mbar_arrive(bar_empty + 8 * (prev % NS));
      prev = q;
    }
    wgmma_wait<0>();
    fence_acc(a0); fence_acc(a1);
    if (leader) mbar_arrive(bar_empty + 8 * (prev % NS));
    prev = -1;
    // ---- P2: U = Xu @ B1 in two m64n128 halves; silu(G) in place while each half runs; H = bf16(silu(G) * U), all FP32
    const int qu = q;                                // ring index of Xu chunk 0 (chunks qu .. qu + 3 held until U hi retires)
    const uint32_t b1s = sbase + OFF_B1;
    float ul[64];                                    // the current U half, FP32
    u_half(ul, a0, ring, b1s, qu, wg, bar_full, err);             // groups: [U lo c01, U lo c23]; silu(G lo) in place
    wgmma_wait<0>(); fence_acc(ul);
#pragma unroll
    for (int p = 0; p < 32; ++p) hb[p] = pack_bf16(a0[2 * p] * ul[2 * p], a0[2 * p + 1] * ul[2 * p + 1]);
    u_half(ul, a1, ring, b1s + 16384, qu, wg, bar_full, err);     // [U hi c01, U hi c23]; silu(G hi) in place
    wgmma_wait<1>();                                 // U hi chunks 0, 1 retired: their Xu slots take B2 chunks 1, 2
    if (leader) { mbar_arrive(bar_empty + 8 * (qu % NS)); mbar_arrive(bar_empty + 8 * ((qu + 1) % NS)); }
    wgmma_wait<0>(); fence_acc(ul);
    if (leader) { mbar_arrive(bar_empty + 8 * ((qu + 2) % NS)); mbar_arrive(bar_empty + 8 * ((qu + 3) % NS)); }
#pragma unroll
    for (int p = 0; p < 32; ++p) hb[32 + p] = pack_bf16(a1[2 * p] * ul[2 * p], a1[2 * p + 1] * ul[2 * p + 1]);
    // ---- P3: Y half 0 = H @ B2[:, 0:128]
    float ay1[64];
    const int q3 = qu + 4;
#pragma unroll
    for (int kc = 0; kc < 4; ++kc) {
      const int s = (q3 + kc) % NS;
      wait_bar(bar_full + 8 * s, ((q3 + kc) / NS) & 1, err);
      const uint32_t bs = ring + s * SLOT;
      wgmma_fence();
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int kk = kc * 4 + k;
        wgmma_rs_n128(ay1, hb[4 * kk], hb[4 * kk + 1], hb[4 * kk + 2], hb[4 * kk + 3], make_desc(bs + k * 32, 1024, 1),
                      (kc | k) != 0);
      }
      wgmma_commit();
      if (kc >= 1) { wgmma_wait<1>(); if (leader) mbar_arrive(bar_empty + 8 * ((q3 + kc - 1) % NS)); }
    }
    prev = q3 + 3; q = q3 + 4;
    // ---- P4: Y half 1 = H @ B2[:, 128:256]; Y half 0 quantisation interleaved
    float ay2[64];
    float i00 = 0.f, i01 = 0.f;
#pragma unroll
    for (int kc = 0; kc < 4; ++kc, ++q) {
      const int s = q % NS;
      wait_bar(bar_full + 8 * s, (q / NS) & 1, err);
      const uint32_t bs = ring + s * SLOT;
      wgmma_fence();
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int kk = kc * 4 + k;
        wgmma_rs_n128(ay2, hb[4 * kk], hb[4 * kk + 1], hb[4 * kk + 2], hb[4 * kk + 3], make_desc(bs + k * 32, 1024, 1),
                      (kc | k) != 0);
      }
      wgmma_commit();
      wgmma_wait<1>();
      if (leader && prev >= 0) mbar_arrive(bar_empty + 8 * (prev % NS));
      prev = q;
      if (kc == 0) {
        fence_acc(ay1);
        float m0, m1;
        amax_rows(ay1, m0, m1);
        i00 = inv_of(m0); i01 = inv_of(m1);
        if ((lane & 3) == 0) {                       // scales of Y half 0 (group 2 j) for rows r, r + 8
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const int rr = 64 * wg + r + 8 * hh, tt = t0 + (rr >> rlog), jj = j0 + (rr & (R_box - 1));
            const long si = (long)(2 * jj) * ld + tt;
            if (tt < M && jj < nb && si < lim_s) hs[si] = scale_of(hh ? m1 : m0);
          }
        }
        if (leader) bulk_wait_read<0>();
        named_bar(1 + wg, 128);
      }
      fp8_part(ys, ay1, kc, r, c, i00, i01);
      if (kc == 3) {
        fence_proxy_async(); named_bar(1 + wg, 128);
        if (leader) { if (jy < nb && ty < M) tma_store_3d(&tmY, ys, 0, jy, ty); bulk_commit(); }
      }
    }
    wgmma_wait<0>();
    fence_acc(ay1); fence_acc(ay2);
    if (leader) mbar_arrive(bar_empty + 8 * (prev % NS));
    prev = -1;
    // ---- Y half 1 quantisation
    {
      float m0, m1;
      amax_rows(ay2, m0, m1);
      const float i10 = inv_of(m0), i11 = inv_of(m1);
      if ((lane & 3) == 0) {                         // scales of Y half 1 (group 2 j + 1)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const int rr = 64 * wg + r + 8 * hh, tt = t0 + (rr >> rlog), jj = j0 + (rr & (R_box - 1));
          const long si = (long)(2 * jj + 1) * ld + tt;
          if (tt < M && jj < nb && si < lim_s) hs[si] = scale_of(hh ? m1 : m0);
        }
      }
      if (leader) bulk_wait_read<0>();
      named_bar(1 + wg, 128);
#pragma unroll
      for (int kc = 0; kc < 4; ++kc) fp8_part(ys, ay2, kc, r, c, i10, i11);
      fence_proxy_async(); named_bar(1 + wg, 128);
      if (leader) { if (jy < nb && ty < M) tma_store_3d(&tmY, ys, 128, jy, ty); bulk_commit(); }
    }
  }
  if (leader) bulk_wait<0>();
}

void fusedF_256(torch::Tensor gu, torch::Tensor h8, torch::Tensor hs, torch::Tensor b1t, torch::Tensor b2t,
                int64_t R_box, int64_t T_box, int64_t grid, torch::Tensor err) {
  const at::cuda::CUDAGuard guard(gu.device());
  TORCH_CHECK(gu.is_cuda() && h8.is_cuda() && b1t.is_cuda() && b2t.is_cuda(), "cuda tensors");
  check_err(err);
  TORCH_CHECK(gu.dim() == 2 && h8.dim() == 2, "2-D tensors");
  const int64_t M = h8.size(0), n = h8.size(1), BK = 256, nb = n / BK;
  TORCH_CHECK(M >= 1 && n % BK == 0 && gu.size(0) == M && gu.size(1) == 2 * n, "shapes");
  TORCH_CHECK(M * nb < (1LL << 31), "size");
  check_hs(hs, M, n);
  TORCH_CHECK(gu.scalar_type() == at::kBFloat16 && h8.element_size() == 1 && b1t.scalar_type() == at::kBFloat16 &&
              b2t.scalar_type() == at::kBFloat16, "dtypes");
  TORCH_CHECK(b1t.numel() == BK * BK && b2t.numel() == BK * BK, "B shapes");
  TORCH_CHECK(gu.is_contiguous() && h8.is_contiguous() && b1t.is_contiguous() && b2t.is_contiguous(), "contiguous");
  for (auto* t : {&gu, &h8, &b1t, &b2t}) TORCH_CHECK(((uintptr_t)t->data_ptr() % 16) == 0, "16-byte alignment");
  TORCH_CHECK(R_box * T_box == 128 && R_box >= 1 && T_box >= 1 && R_box <= 128 && (R_box == 128 || T_box % 2 == 0), "box");
  TORCH_CHECK((R_box & (R_box - 1)) == 0, "R_box must be a power of two");
  uint64_t xd[4] = {(uint64_t)BK, (uint64_t)nb, 2, (uint64_t)M}; uint64_t xs[3] = {(uint64_t)BK * 2, (uint64_t)n * 2, (uint64_t)n * 4};
  uint32_t xb[4] = {64, (uint32_t)R_box, 1, (uint32_t)T_box};
  CUtensorMap tmX = make_map(gu.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 4, xd, xs, xb, CU_TENSOR_MAP_SWIZZLE_128B);
  uint64_t bd[2] = {(uint64_t)BK, (uint64_t)BK}; uint64_t bs[1] = {(uint64_t)BK * 2};
  uint32_t bb1[2] = {64, 256}, bb2[2] = {64, 128};
  CUtensorMap tmB1 = make_map(b1t.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, bd, bs, bb1, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tmB2 = make_map(b2t.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, bd, bs, bb2, CU_TENSOR_MAP_SWIZZLE_128B);
  const int Rw = R_box > 64 ? 64 : (int)R_box, Tw = R_box > 64 ? 1 : (int)(T_box / 2);
  uint64_t yd[3] = {(uint64_t)BK, (uint64_t)nb, (uint64_t)M}; uint64_t ysd[2] = {(uint64_t)BK, (uint64_t)n};
  uint32_t yb[3] = {128, (uint32_t)Rw, (uint32_t)Tw};
  CUtensorMap tmY = make_map(h8.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, yd, ysd, yb, CU_TENSOR_MAP_SWIZZLE_128B);
  const int JT = (int)((nb + R_box - 1) / R_box), TT = (int)((M + T_box - 1) / T_box);
  const int num_tiles = JT * TT;
  int nsm = 0; cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, gu.device().index());
  int g = grid > 0 ? (int)grid : nsm;
  g = std::max(1, std::min(g, num_tiles));
  TORCH_CHECK(cudaFuncSetAttribute(kF, cudaFuncAttributeMaxDynamicSharedMemorySize, kf::SMEM) == cudaSuccess, "smem attr");
  const long ld = hs.stride(1), lim_s = (n / 128 - 1) * ld + M;
  kF<<<g, 384, kf::SMEM, at::cuda::getCurrentCUDAStream()>>>(tmX, tmB1, tmB2, tmY, hs.data_ptr<float>(), (int)ld, lim_s,
      num_tiles, JT, (int)R_box, (int)T_box, (int)nb, (int)M, err.data_ptr<int>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
'''

CPP = r"""
#include <torch/extension.h>
void fusedF_256(torch::Tensor gu, torch::Tensor h8, torch::Tensor hs, torch::Tensor b1t, torch::Tensor b2t,
                int64_t R_box, int64_t T_box, int64_t grid, torch::Tensor err);
"""

SOURCE = K.HEADER + K._wgmma_wrappers((128,)) + KERNEL_F

_ext = {}


def ext():
    if "e" not in _ext:
        os.makedirs(BUILD, exist_ok=True)
        _ext["e"] = load_inline(name="bfp8_blockhaar_a_kf", cpp_sources=[CPP], cuda_sources=[SOURCE], functions=["fusedF_256"],
                                build_directory=BUILD, verbose=bool(os.environ.get("BHA_VERBOSE")),
                                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20",
                                                   "--use_fast_math", "-lineinfo", "-Xptxas=-v"],
                                extra_ldflags=[])
    return _ext["e"]

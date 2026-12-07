# blockhaar_a helper: kernel F, b = 256 fused in one kernel (CUDA sm_90a, own extension in build/blockhaar_a/kf).
# Persistent, one CTA per SM, tiles of 128 (token, block) rows = R_box blocks x T_box tokens (TMA boxes, OOB rows are
# zero-filled on load and clipped on store). 2 consumer warpgroups (64 rows each, cooperative on the tile) + 1 TMA thread.
#   B1^T resident in shared memory (128 KB). Per tile, one ring of 16 KB slots carries, in order:
#     Xu chunks kc = 0..3 ([128 rows x 64 K]), Xg chunks kc = 0..3, B2^T chunks (half h = 0, 1) x (kc = 0..3) ([64 K x 128 N]).
#   P1: U = Xu @ B1 (wgmma m64n256k16, FP32), rounded to BF16 (as a BF16 GEMM output) and kept in registers (64 regs).
#   P2: G = Xg @ B1 (FP32, the same 128 accumulator registers); H = silu(G) * U in FP32, rounded to BF16 -> registers,
#       already in the wgmma A-fragment layout.
#   P3/P4: Y[:, h] = H @ B2[:, h] (wgmma m64n128k16, A from registers, FP32); FP8 via cvt.rn.satfinite -> swizzled staging
#       -> TMA store.
# X is read from HBM once, B2 from L2 once per 128 rows: L2->SMEM traffic 256 KB per 128-row tile.
# Every factor is a dense BF16 b x b matmul with FP32 accumulation (c = 256). SiLU: silu_f of blockhaar_a_cuda.HEADER, i.e.
# g / (1 + exp(-g)) with ex2.approx + div.approx (FP32) by default; BHA_SILU=t builds the old tanh.approx variant (separate
# build dir kf, not default; excluded from final results since 23:40). Waits on mbarriers are bounded (globaltimer, 2 s): on timeout they set *err and continue (never hang/trap).
import os, torch
from torch.utils.cpp_extension import load_inline
from hidden_kernels import blockhaar_a_cuda as K

BUILD = os.path.join(K.BUILD, "kf")

KERNEL_F = r'''
static PFN_cuTensorMapEncodeTiled_v12000 g_encode_f = nullptr;
static CUtensorMap make_map_f(void* ptr, CUtensorMapDataType dt, int rank, const uint64_t* dims, const uint64_t* strides_bytes,
                              const uint32_t* box, CUtensorMapSwizzle sw) {
  if (!g_encode_f) {
    cudaDriverEntryPointQueryResult q; void* fn = nullptr;
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q);
    TORCH_CHECK(fn != nullptr && q == cudaDriverEntryPointSuccess, "cuTensorMapEncodeTiled not available");
    g_encode_f = (PFN_cuTensorMapEncodeTiled_v12000)fn;
  }
  CUtensorMap m;
  cuuint64_t d[5], st[5]; cuuint32_t b[5], es[5];
  for (int i = 0; i < rank; ++i) { d[i] = dims[i]; b[i] = box[i]; es[i] = 1; }
  for (int i = 0; i < rank - 1; ++i) st[i] = strides_bytes[i];
  CUresult r = g_encode_f(&m, dt, rank, ptr, d, st, b, es, CU_TENSOR_MAP_INTERLEAVE_NONE, sw,
                          CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
  return m;
}

__device__ __forceinline__ bool mbar_try(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  return ok != 0;
}
// bounded wait: never hangs; on timeout (2 s) sets *err and returns (results are then wrong, no fault)
__device__ __forceinline__ void wait_bar(uint32_t bar, uint32_t parity, int* err) {
  if (mbar_try(bar, parity)) return;
  const unsigned long long t0 = gtimer();
  while (!mbar_try(bar, parity)) {
    if (gtimer() - t0 > 2000000000ull) { atomicOr(err, 1); return; }
  }
}
// SiLU: silu_f from blockhaar_a_cuda.HEADER (ex2 + rcp by default, tanh.approx only with BHA_SILU_TANH)
__device__ __forceinline__ float bf_lo(uint32_t v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float bf_hi(uint32_t v) { return __uint_as_float(v & 0xFFFF0000u); }

namespace kf {
constexpr int SLOT = 16384, NS = 5, YB = 8192;
constexpr int OFF_B1 = 0, OFF_RING = 131072, OFF_Y = OFF_RING + NS * SLOT, OFF_BAR = OFF_Y + 2 * YB;
constexpr int SMEM = OFF_BAR + 256 + 1024;
static_assert(SMEM <= 232448, "smem");
}

// FP8 of 4 column groups (j = 4 kc .. 4 kc + 3) of a 64 x 128 accumulator into the swizzled staging tile
__device__ __forceinline__ void fp8_part(uint32_t ys, const float (&a)[64], int kc, int r, int c, float inv_s) {
#pragma unroll
  for (int jj = 0; jj < 4; ++jj) {
    const int j = 4 * kc + jj;
    st_shared_u16(ys + swz<7>(r * 128 + 8 * j + c), pack_e4m3(a[4 * j] * inv_s, a[4 * j + 1] * inv_s));
    st_shared_u16(ys + swz<7>((r + 8) * 128 + 8 * j + c), pack_e4m3(a[4 * j + 2] * inv_s, a[4 * j + 3] * inv_s));
  }
}
#define KF_H(p) hb[p] = pack_bf16(silu_f(acc[2 * (p)]) * bf_lo(hb[p]), silu_f(acc[2 * (p) + 1]) * bf_hi(hb[p]))

// V = 0: phases in lockstep, no overlap; V = 1: software-pipelined epilogues (H for K >= 128 during the first Y GEMM,
// FP8 of Y half 0 during the Y half 1 GEMM, FP8 of Y half 1 during the next tile's U GEMM)
// ABL (V >= 1, timing-only ablations, wrong output): 1 no TMA loads, 2 no SiLU*U (H = U), 4 no FP8 epilogue,
// 8 no U -> BF16 pack (raw bits)
template <int V, int ABL = 0>
__global__ void __launch_bounds__(384, 1)
kF(const __grid_constant__ CUtensorMap tmX, const __grid_constant__ CUtensorMap tmB1, const __grid_constant__ CUtensorMap tmB2,
   const __grid_constant__ CUtensorMap tmY, const float* __restrict__ sp, int num_tiles, int JT, int R_box, int T_box,
   int nb, int M, int* __restrict__ err) {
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
          if (ABL & 1) { mbar_arrive(fb); continue; }
          mbar_expect_tx(fb, SLOT);
          if (c < 8) tma_load_4d(dst, &tmX, fb, (c & 3) * 64, j0, c < 4 ? 1 : 0, t0);     // up chunks, then gate chunks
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
  const float inv_s = 1.0f / sp[0];
  const uint32_t ring = sbase + OFF_RING, ys = sbase + OFF_Y + wg * YB;
  const int r = wi * 16 + (lane >> 2), c = 2 * (lane & 3);
  wait_bar(bar_b, 0, err);
  int q = 0;
  if constexpr (V >= 1) {
  // every accumulator is one 64-register block (U and G as two m64n128 halves): SASS needs contiguous accumulator ranges,
  // and three blocks + H (64) fit the 232-register budget in every phase
  constexpr bool OVL3 = (V == 1 || V == 2), OVL4 = (V == 1 || V == 4);   // Y half 0 / half 1 epilogue overlapped
  int prev = -1;                                     // ring slot whose release waits for the next wgmma group to retire
  float ay2[64];                                     // Y half 1 of the previous tile (its FP8 epilogue is still pending)
  bool pend = false; int pjy = 0, pty = 0;
  for (int tile = blockIdx.x; tile < num_tiles; tile += gridDim.x) {
    const int j0 = (tile % JT) * R_box, t0 = (tile / JT) * T_box;
    int jy, ty;
    if (R_box > 64) { jy = j0 + 64 * wg; ty = t0; } else { jy = j0; ty = t0 + wg * (T_box >> 1); }
    float a0[64], a1[64];                            // columns 0..127 / 128..255 of U, then of G
    uint32_t hb[64];
    if (pend) {                                      // the previous tile's Y half 1 GEMM retires before U goes live
      wgmma_wait<0>();
      fence_acc(ay2);
      if (leader && prev >= 0) mbar_arrive(bar_empty + 8 * (prev % NS));
      prev = -1;
    }
    // ---- P1: U = Xu @ B1, the previous tile's Y half 1 epilogue interleaved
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
      if (OVL4 && pend) {
        if (kc == 0) { if (leader) bulk_wait_read<0>(); named_bar(1 + wg, 128); }
        if (!(ABL & 4)) fp8_part(ys, ay2, kc, r, c, inv_s);
        if (kc == 3) {
          fence_proxy_async(); named_bar(1 + wg, 128);
          if (leader) { if (pjy < nb && pty < M) tma_store_3d(&tmY, ys, 128, pjy, pty); bulk_commit(); }
        }
      }
    }
    pend = false;
    wgmma_wait<0>();
    fence_acc(a0); fence_acc(a1);
    if (leader) mbar_arrive(bar_empty + 8 * (prev % NS));
    prev = -1;
#pragma unroll
    for (int p = 0; p < 32; ++p) {
      if (ABL & 8) { hb[p] = __float_as_uint(a0[2 * p]); hb[32 + p] = __float_as_uint(a1[2 * p]); }
      else { hb[p] = pack_bf16(a0[2 * p], a0[2 * p + 1]); hb[32 + p] = pack_bf16(a1[2 * p], a1[2 * p + 1]); }
    }
    // ---- P2: G = Xg @ B1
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
    if (!(ABL & 2)) {
#pragma unroll
    for (int p = 0; p < 32; ++p)                     // H for K 0 .. 127
      hb[p] = pack_bf16(silu_f(a0[2 * p]) * bf_lo(hb[p]), silu_f(a0[2 * p + 1]) * bf_hi(hb[p]));
    }
    // ---- P3: Y half 0 = H @ B2[:, 0:128]; K chunks 0, 1 run while H for K 128 .. 255 is computed
    float ay1[64];
    const int q3 = q;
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
      if (kc == 1 && !(ABL & 2)) {                   // H for K 128 .. 255 while chunks 0 and 1 run
#pragma unroll
        for (int p = 0; p < 32; ++p)
          hb[32 + p] = pack_bf16(silu_f(a1[2 * p]) * bf_lo(hb[32 + p]), silu_f(a1[2 * p + 1]) * bf_hi(hb[32 + p]));
      }
      if (kc >= 1) {
        wgmma_wait<1>();
        if (leader) mbar_arrive(bar_empty + 8 * ((q3 + kc - 1) % NS));
      }
    }
    prev = q3 + 3; q = q3 + 4;
    // ---- P4: Y half 1 = H @ B2[:, 128:256], Y half 0 epilogue interleaved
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
      if constexpr (OVL3) {
        if (kc == 0) { fence_acc(ay1); if (leader) bulk_wait_read<0>(); named_bar(1 + wg, 128); }
        if (!(ABL & 4)) fp8_part(ys, ay1, kc, r, c, inv_s);
        if (kc == 3) {
          fence_proxy_async(); named_bar(1 + wg, 128);
          if (leader) { if (jy < nb && ty < M) tma_store_3d(&tmY, ys, 0, jy, ty); bulk_commit(); }
        }
      }
    }
    if constexpr (!OVL3 || !OVL4) {
      wgmma_wait<0>();
      fence_acc(ay1); fence_acc(ay2);
      if (leader) mbar_arrive(bar_empty + 8 * (prev % NS));
      prev = -1;
    }
    if constexpr (!OVL3) {
      if (leader) bulk_wait_read<0>();
      named_bar(1 + wg, 128);
#pragma unroll
      for (int kc = 0; kc < 4; ++kc) if (!(ABL & 4)) fp8_part(ys, ay1, kc, r, c, inv_s);
      fence_proxy_async(); named_bar(1 + wg, 128);
      if (leader) { if (jy < nb && ty < M) tma_store_3d(&tmY, ys, 0, jy, ty); bulk_commit(); }
    }
    if constexpr (!OVL4) {
      if (leader) bulk_wait_read<0>();
      named_bar(1 + wg, 128);
#pragma unroll
      for (int kc = 0; kc < 4; ++kc) if (!(ABL & 4)) fp8_part(ys, ay2, kc, r, c, inv_s);
      fence_proxy_async(); named_bar(1 + wg, 128);
      if (leader) { if (jy < nb && ty < M) tma_store_3d(&tmY, ys, 128, jy, ty); bulk_commit(); }
    } else {
      pend = true; pjy = jy; pty = ty;
    }
  }
  wgmma_wait<0>();
  if (pend) {                                        // the last tile's Y half 1
    fence_acc(ay2);
    if (leader && prev >= 0) mbar_arrive(bar_empty + 8 * (prev % NS));
    if (leader) bulk_wait_read<0>();
    named_bar(1 + wg, 128);
#pragma unroll
    for (int kc = 0; kc < 4; ++kc) if (!(ABL & 4)) fp8_part(ys, ay2, kc, r, c, inv_s);
    fence_proxy_async(); named_bar(1 + wg, 128);
    if (leader) { if (pjy < nb && pty < M) tma_store_3d(&tmY, ys, 128, pjy, pty); bulk_commit(); }
  }
  } else {
  for (int tile = blockIdx.x; tile < num_tiles; tile += gridDim.x) {
    const int j0 = (tile % JT) * R_box, t0 = (tile / JT) * T_box;
    float acc[128];
    uint32_t hb[64];
#pragma unroll
    for (int ph = 0; ph < 2; ++ph) {                 // ph 0: U (up), ph 1: G (gate)
#pragma unroll
      for (int kc = 0; kc < 4; ++kc, ++q) {
        const int s = q % NS;
        wait_bar(bar_full + 8 * s, (q / NS) & 1, err);
        const uint32_t xa = ring + s * SLOT + wg * 8192;
        wgmma_fence();
#pragma unroll
        for (int k = 0; k < 4; ++k)
          wgmma_ss_n256(acc, make_desc(xa + k * 32, 1024, 1), make_desc(sbase + OFF_B1 + kc * 32768 + k * 32, 1024, 1),
                        (kc | k) != 0);
        wgmma_commit();
        if (kc > 0) {
          wgmma_wait<1>();
          if (leader) mbar_arrive(bar_empty + 8 * ((q - 1) % NS));
        }
      }
      wgmma_wait<0>();
      fence_acc(acc);
      if (leader) mbar_arrive(bar_empty + 8 * ((q - 1) % NS));
      if (ph == 0) {
#pragma unroll
        for (int p = 0; p < 64; ++p) hb[p] = pack_bf16(acc[2 * p], acc[2 * p + 1]);
      } else {
#pragma unroll
        for (int p = 0; p < 64; ++p)
          hb[p] = pack_bf16(silu_f(acc[2 * p]) * bf_lo(hb[p]), silu_f(acc[2 * p + 1]) * bf_hi(hb[p]));
      }
    }
    int jy, ty;                                      // this warpgroup's 64 rows as a [Rw blocks x Tw tokens] box
    if (R_box > 64) { jy = j0 + 64 * wg; ty = t0; } else { jy = j0; ty = t0 + wg * (T_box >> 1); }
#pragma unroll
    for (int h = 0; h < 2; ++h) {                    // output columns 128 h .. 128 h + 127
      float ay[64];
#pragma unroll
      for (int kc = 0; kc < 4; ++kc, ++q) {
        const int s = q % NS;
        wait_bar(bar_full + 8 * s, (q / NS) & 1, err);
        const uint32_t bs = ring + s * SLOT;
        wgmma_fence();
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int kk = kc * 4 + k;
          wgmma_rs_n128(ay, hb[4 * kk], hb[4 * kk + 1], hb[4 * kk + 2], hb[4 * kk + 3], make_desc(bs + k * 32, 1024, 1),
                        (kc | k) != 0);
        }
        wgmma_commit();
        if (kc > 0) {
          wgmma_wait<1>();
          if (leader) mbar_arrive(bar_empty + 8 * ((q - 1) % NS));
        }
      }
      wgmma_wait<0>();
      fence_acc(ay);
      if (leader) mbar_arrive(bar_empty + 8 * ((q - 1) % NS));
      if (leader) bulk_wait_read<0>();               // previous store from this staging buffer has read it
      named_bar(1 + wg, 128);
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        st_shared_u16(ys + swz<7>(r * 128 + 8 * j + c), pack_e4m3(ay[4 * j] * inv_s, ay[4 * j + 1] * inv_s));
        st_shared_u16(ys + swz<7>((r + 8) * 128 + 8 * j + c), pack_e4m3(ay[4 * j + 2] * inv_s, ay[4 * j + 3] * inv_s));
      }
      fence_proxy_async();
      named_bar(1 + wg, 128);
      if (leader) {
        if (jy < nb && ty < M) tma_store_3d(&tmY, ys, h * 128, jy, ty);
        bulk_commit();
      }
    }
  }
  }
  if (leader) bulk_wait<0>();
}

void fusedF_256(torch::Tensor gu, torch::Tensor h8, torch::Tensor s, torch::Tensor b1t, torch::Tensor b2t,
                int64_t R_box, int64_t T_box, int64_t grid, torch::Tensor err, int64_t abl) {
  const at::cuda::CUDAGuard guard(gu.device());
  TORCH_CHECK(gu.is_cuda() && h8.is_cuda() && s.is_cuda() && b1t.is_cuda() && b2t.is_cuda() && err.is_cuda(), "cuda tensors");
  TORCH_CHECK(gu.dim() == 2 && h8.dim() == 2, "2-D tensors");
  const int64_t M = h8.size(0), n = h8.size(1), BK = 256, nb = n / BK;
  TORCH_CHECK(M >= 1 && n % BK == 0 && gu.size(0) == M && gu.size(1) == 2 * n, "shapes");
  TORCH_CHECK(M * nb < (1LL << 31), "size");
  TORCH_CHECK(gu.scalar_type() == at::kBFloat16 && h8.element_size() == 1 && b1t.scalar_type() == at::kBFloat16 &&
              b2t.scalar_type() == at::kBFloat16 && s.scalar_type() == at::kFloat && s.numel() == 1 &&
              err.scalar_type() == at::kInt && err.numel() >= 1, "dtypes");
  TORCH_CHECK(b1t.numel() == BK * BK && b2t.numel() == BK * BK, "B shapes");
  TORCH_CHECK(gu.is_contiguous() && h8.is_contiguous() && b1t.is_contiguous() && b2t.is_contiguous(), "contiguous");
  for (auto* t : {&gu, &h8, &b1t, &b2t}) TORCH_CHECK(((uintptr_t)t->data_ptr() % 16) == 0, "16-byte alignment");
  TORCH_CHECK(R_box * T_box == 128 && R_box >= 1 && T_box >= 1 && R_box <= 128 && (R_box == 128 || T_box % 2 == 0), "box");
  // abl = version (0..4) + 16 * ablation bits (version 2 only; timing-only, wrong output)
  using KT = void (*)(CUtensorMap, CUtensorMap, CUtensorMap, CUtensorMap, const float*, int, int, int, int, int, int, int*);
  KT kern = nullptr;
  switch (abl) {
    case 0: kern = kF<0>; break;  case 1: kern = kF<1>; break;  case 2: kern = kF<2>; break;
    case 3: kern = kF<3>; break;  case 4: kern = kF<4>; break;
    case 2 + 16 * 1: kern = kF<2, 1>; break;   case 2 + 16 * 6: kern = kF<2, 6>; break;
    case 2 + 16 * 14: kern = kF<2, 14>; break; case 2 + 16 * 15: kern = kF<2, 15>; break;
    case 2 + 16 * 2: kern = kF<2, 2>; break;   case 2 + 16 * 4: kern = kF<2, 4>; break;
    default: TORCH_CHECK(false, "version / ablation");
  }
  uint64_t xd[4] = {(uint64_t)BK, (uint64_t)nb, 2, (uint64_t)M}; uint64_t xs[3] = {(uint64_t)BK * 2, (uint64_t)n * 2, (uint64_t)n * 4};
  uint32_t xb[4] = {64, (uint32_t)R_box, 1, (uint32_t)T_box};
  CUtensorMap tmX = make_map_f(gu.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 4, xd, xs, xb, CU_TENSOR_MAP_SWIZZLE_128B);
  uint64_t bd[2] = {(uint64_t)BK, (uint64_t)BK}; uint64_t bs[1] = {(uint64_t)BK * 2};
  uint32_t bb1[2] = {64, 256}, bb2[2] = {64, 128};
  CUtensorMap tmB1 = make_map_f(b1t.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, bd, bs, bb1, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tmB2 = make_map_f(b2t.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, bd, bs, bb2, CU_TENSOR_MAP_SWIZZLE_128B);
  const int Rw = R_box > 64 ? 64 : (int)R_box, Tw = R_box > 64 ? 1 : (int)(T_box / 2);
  uint64_t yd[3] = {(uint64_t)BK, (uint64_t)nb, (uint64_t)M}; uint64_t ysd[2] = {(uint64_t)BK, (uint64_t)n};
  uint32_t yb[3] = {128, (uint32_t)Rw, (uint32_t)Tw};
  CUtensorMap tmY = make_map_f(h8.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, yd, ysd, yb, CU_TENSOR_MAP_SWIZZLE_128B);
  const int JT = (int)((nb + R_box - 1) / R_box), TT = (int)((M + T_box - 1) / T_box);
  const int num_tiles = JT * TT;
  int nsm = 0; cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, gu.device().index());
  int g = grid > 0 ? (int)grid : nsm;
  g = std::max(1, std::min(g, num_tiles));
  TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, kf::SMEM) == cudaSuccess, "smem attr");
  kern<<<g, 384, kf::SMEM, at::cuda::getCurrentCUDAStream()>>>(tmX, tmB1, tmB2, tmY, s.data_ptr<float>(), num_tiles, JT,
      (int)R_box, (int)T_box, (int)nb, (int)M, err.data_ptr<int>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
''' + r'''
// ------------------------------------------------------------------ kernel W: b = 256 fused, ping-pong warpgroups
// Same tiles, data flow and arithmetic as kernel F (U first -> BF16, G, H = silu(G) U in registers, Y = H @ B2), but the two
// consumer warpgroups (rows 0..63 / 64..127 of a 128-row tile) alternate their GEMM phases through ordered named barriers
// (CUTLASS ping-pong): tensor-pipe order WG0.P1, WG1.P1, WG0.P2, WG1.P2, WG0.Q0, WG1.Q0, ..., WG0.Q3, WG1.Q3, so each
// warpgroup's epilogue (U pack, SiLU, FP8) runs while the other one's GEMM phase occupies the tensor cores.
// P1: U (4 X chunks), P2: G (4 X chunks), Qj (j = 0..3): Y[:, 64 j : 64 j + 64] = H @ B2[:, 64 j : 64 j + 64] (4 chunks).
// Ring of 8 KB slots in consumption order per tile: Xu(WG0) x4, Xu(WG1) x4, Xg(WG0) x4, Xg(WG1) x4, B2 quarter chunks 16
// ([64 K x 64 N], used by both warpgroups). Empty barriers count 2: an X slot is released by its warpgroup with count 2,
// a B2 slot by each warpgroup with count 1. FP8 Y quarters: [64 rows x 64 B] staging (64B swizzle, 2 per warpgroup) +
// TMA store. Bounded waits (error flag), no traps.
namespace kw {
constexpr int SLOT = 8192, NS = 10, YB = 4096;
constexpr int OFF_B1 = 0, OFF_RING = 131072, OFF_Y = OFF_RING + NS * SLOT, OFF_BAR = OFF_Y + 4 * YB;
constexpr int SMEM = OFF_BAR + 256 + 1024;
constexpr int ORD = 3;                               // named barriers ORD + w: "warpgroup w may issue its next phase"
static_assert(SMEM <= 232448, "smem");
}
__device__ __forceinline__ void mbar_arrive_cnt(uint32_t bar, uint32_t cnt) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(cnt) : "memory");
}

__global__ void __launch_bounds__(384, 1)
kW(const __grid_constant__ CUtensorMap tmX, const __grid_constant__ CUtensorMap tmB1, const __grid_constant__ CUtensorMap tmB2,
   const __grid_constant__ CUtensorMap tmY, const float* __restrict__ sp, int num_tiles, int JT, int R_box, int T_box,
   int nb, int M, int* __restrict__ err) {
  using namespace kw;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  const uint32_t sbase = smem_u32(smem);
  const uint32_t bar_full = sbase + OFF_BAR, bar_empty = bar_full + 8 * NS, bar_b = bar_empty + 8 * NS;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int half_t = R_box > 64 ? 0 : (T_box >> 1);   // token offset of warpgroup 1's rows (R_box <= 64)

  if (tid == 0) {
    for (int s = 0; s < NS; ++s) { mbar_init(bar_full + 8 * s, 1); mbar_init(bar_empty + 8 * s, 2); }
    mbar_init(bar_b, 1);
    fence_barrier_init();
  }
  __syncthreads();

  if (warp >= 8) {                                   // ---------------- producer
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (warp == 8 && lane == 0) {
      mbar_expect_tx(bar_b, 131072);
      for (int kc = 0; kc < 4; ++kc) tma_load_2d(sbase + OFF_B1 + kc * 32768, &tmB1, bar_b, kc * 64, 0);
      int q = 0;
      for (int tile = blockIdx.x; tile < num_tiles; tile += gridDim.x) {
        const int j0 = (tile % JT) * R_box, t0 = (tile / JT) * T_box;
        for (int c = 0; c < 32; ++c, ++q) {
          const int s = q % NS;
          if (q >= NS) wait_bar(bar_empty + 8 * s, ((q / NS) + 1) & 1, err);
          const uint32_t fb = bar_full + 8 * s, dst = sbase + OFF_RING + s * SLOT;
          mbar_expect_tx(fb, SLOT);
          if (c < 16) {                              // X: c = 8 gate? + 4 w + kc  (0..7 up, 8..15 gate)
            const int w = (c >> 2) & 1, kc = c & 3, which = c < 8 ? 1 : 0;
            const int jx = R_box > 64 ? j0 + 64 * w : j0, tx = R_box > 64 ? t0 : t0 + w * half_t;
            tma_load_4d(dst, &tmX, fb, kc * 64, jx, which, tx);
          } else {                                   // B2^T quarter (c - 16) / 4, K chunk (c - 16) % 4
            tma_load_2d(dst, &tmB2, fb, ((c - 16) & 3) * 64, ((c - 16) >> 2) * 64);
          }
        }
      }
    }
    return;
  }

  // ---------------- consumers
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
  const int wg = warp >> 2, wi = warp & 3;
  const bool leader = (wi == 0 && lane == 0);
  const float inv_s = 1.0f / sp[0];
  const uint32_t ring = sbase + OFF_RING;
  const int r = wi * 16 + (lane >> 2), c = 2 * (lane & 3);
  wait_bar(bar_b, 0, err);
  bool first = true;
  int base = 0;                                      // ring item index of this tile's first item
  for (int tile = blockIdx.x; tile < num_tiles; tile += gridDim.x, base += 32) {
    const int j0 = (tile % JT) * R_box, t0 = (tile / JT) * T_box;
    const int jy = R_box > 64 ? j0 + 64 * wg : j0, ty = R_box > 64 ? t0 : t0 + wg * half_t;
    float a0[64], a1[64];
    uint32_t hb[64];
#pragma unroll
    for (int ph = 0; ph < 2; ++ph) {                 // P1 (U, up chunks) then P2 (G, gate chunks)
      if (!(first && wg == 0)) named_bar(ORD + wg, 256);
      first = false;
      const int i0 = base + 8 * ph + 4 * wg;
#pragma unroll
      for (int kc = 0; kc < 4; ++kc) {
        const int it = i0 + kc, s = it % NS;
        wait_bar(bar_full + 8 * s, (it / NS) & 1, err);
        const uint32_t xa = ring + s * SLOT, bb = sbase + OFF_B1 + kc * 32768;
        wgmma_fence();
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const uint64_t da = make_desc(xa + k * 32, 1024, 1);
          wgmma_ss_n128(a0, da, make_desc(bb + k * 32, 1024, 1), (kc | k) != 0);
          wgmma_ss_n128(a1, da, make_desc(bb + 16384 + k * 32, 1024, 1), (kc | k) != 0);
        }
        wgmma_commit();
        if (kc == 3) named_arrive(ORD + (wg ^ 1), 256);
        if (kc >= 1) {
          wgmma_wait<1>();
          if (leader) mbar_arrive_cnt(bar_empty + 8 * ((it - 1) % NS), 2);
        }
      }
      wgmma_wait<0>();
      fence_acc(a0); fence_acc(a1);
      if (leader) mbar_arrive_cnt(bar_empty + 8 * ((i0 + 3) % NS), 2);
      if (ph == 0) {
#pragma unroll
        for (int p = 0; p < 32; ++p) { hb[p] = pack_bf16(a0[2 * p], a0[2 * p + 1]); hb[32 + p] = pack_bf16(a1[2 * p], a1[2 * p + 1]); }
      } else {
#pragma unroll
        for (int p = 0; p < 32; ++p)                 // H for K 0 .. 127 (K 128 .. 255 during Q0)
          hb[p] = pack_bf16(silu_f(a0[2 * p]) * bf_lo(hb[p]), silu_f(a0[2 * p + 1]) * bf_hi(hb[p]));
      }
    }
#pragma unroll
    for (int qj = 0; qj < 4; ++qj) {                 // Y quarter qj: columns 64 qj .. 64 qj + 63
      named_bar(ORD + wg, 256);
      float yq[32];
      const int i0 = base + 16 + 4 * qj;
#pragma unroll
      for (int kc = 0; kc < 4; ++kc) {
        const int it = i0 + kc, s = it % NS;
        if (qj == 0 && kc == 2) {                    // H for K 128 .. 255 while chunks 0, 1 run
#pragma unroll
          for (int p = 0; p < 32; ++p)
            hb[32 + p] = pack_bf16(silu_f(a1[2 * p]) * bf_lo(hb[32 + p]), silu_f(a1[2 * p + 1]) * bf_hi(hb[32 + p]));
        }
        wait_bar(bar_full + 8 * s, (it / NS) & 1, err);
        const uint32_t bs = ring + s * SLOT;
        wgmma_fence();
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int kk = kc * 4 + k;
          wgmma_rs_n64(yq, hb[4 * kk], hb[4 * kk + 1], hb[4 * kk + 2], hb[4 * kk + 3], make_desc(bs + k * 32, 1024, 1),
                       (kc | k) != 0);
        }
        wgmma_commit();
        if (kc == 3) named_arrive(ORD + (wg ^ 1), 256);
        if (kc >= 1 && !(qj == 0 && kc == 1)) {
          wgmma_wait<1>();
          if (leader) mbar_arrive_cnt(bar_empty + 8 * ((it - 1) % NS), 1);
        }
        if (qj == 0 && kc == 2) {                    // chunk 0 (held while H was being finished) is done too
          if (leader) mbar_arrive_cnt(bar_empty + 8 * ((it - 2) % NS), 1);
        }
      }
      wgmma_wait<0>();
      fence_acc(yq);
      if (leader) mbar_arrive_cnt(bar_empty + 8 * ((i0 + 3) % NS), 1);
      // FP8 epilogue of this quarter: staging buffer (wg, qj & 1), 64 rows x 64 B, 64B swizzle
      const uint32_t ys = sbase + OFF_Y + (wg * 2 + (qj & 1)) * YB;
      if (leader) bulk_wait_read<1>();               // the store issued from this buffer two quarters ago has read it
      named_bar(1 + wg, 128);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        st_shared_u16(ys + swz<3>(r * 64 + 8 * j + c), pack_e4m3(yq[4 * j] * inv_s, yq[4 * j + 1] * inv_s));
        st_shared_u16(ys + swz<3>((r + 8) * 64 + 8 * j + c), pack_e4m3(yq[4 * j + 2] * inv_s, yq[4 * j + 3] * inv_s));
      }
      fence_proxy_async();
      named_bar(1 + wg, 128);
      if (leader) {
        if (jy < nb && ty < M) tma_store_3d(&tmY, ys, 64 * qj, jy, ty);
        bulk_commit();
      }
    }
  }
  if (!first && wg == 0) named_bar(ORD + 0, 256);    // consume warpgroup 1's last hand-over
  if (leader) bulk_wait<0>();
}

void fusedW_256(torch::Tensor gu, torch::Tensor h8, torch::Tensor s, torch::Tensor b1t, torch::Tensor b2t,
                int64_t R_box, int64_t T_box, int64_t grid, torch::Tensor err) {
  const at::cuda::CUDAGuard guard(gu.device());
  TORCH_CHECK(gu.is_cuda() && h8.is_cuda() && s.is_cuda() && b1t.is_cuda() && b2t.is_cuda() && err.is_cuda(), "cuda tensors");
  TORCH_CHECK(gu.dim() == 2 && h8.dim() == 2, "2-D tensors");
  const int64_t M = h8.size(0), n = h8.size(1), BK = 256, nb = n / BK;
  TORCH_CHECK(M >= 1 && n % BK == 0 && gu.size(0) == M && gu.size(1) == 2 * n, "shapes");
  TORCH_CHECK(M * nb < (1LL << 31), "size");
  TORCH_CHECK(gu.scalar_type() == at::kBFloat16 && h8.element_size() == 1 && b1t.scalar_type() == at::kBFloat16 &&
              b2t.scalar_type() == at::kBFloat16 && s.scalar_type() == at::kFloat && s.numel() == 1 &&
              err.scalar_type() == at::kInt && err.numel() >= 1, "dtypes");
  TORCH_CHECK(b1t.numel() == BK * BK && b2t.numel() == BK * BK, "B shapes");
  TORCH_CHECK(gu.is_contiguous() && h8.is_contiguous() && b1t.is_contiguous() && b2t.is_contiguous(), "contiguous");
  for (auto* t : {&gu, &h8, &b1t, &b2t}) TORCH_CHECK(((uintptr_t)t->data_ptr() % 16) == 0, "16-byte alignment");
  TORCH_CHECK(R_box * T_box == 128 && R_box >= 1 && T_box >= 1 && R_box <= 128 && (R_box == 128 || T_box % 2 == 0), "box");
  const int Rw = R_box > 64 ? 64 : (int)R_box, Tw = R_box > 64 ? 1 : (int)(T_box / 2);
  uint64_t xd[4] = {(uint64_t)BK, (uint64_t)nb, 2, (uint64_t)M}; uint64_t xs[3] = {(uint64_t)BK * 2, (uint64_t)n * 2, (uint64_t)n * 4};
  uint32_t xb[4] = {64, (uint32_t)Rw, 1, (uint32_t)Tw};
  CUtensorMap tmX = make_map_f(gu.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 4, xd, xs, xb, CU_TENSOR_MAP_SWIZZLE_128B);
  uint64_t bd[2] = {(uint64_t)BK, (uint64_t)BK}; uint64_t bs[1] = {(uint64_t)BK * 2};
  uint32_t bb1[2] = {64, 256}, bb2[2] = {64, 64};
  CUtensorMap tmB1 = make_map_f(b1t.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, bd, bs, bb1, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tmB2 = make_map_f(b2t.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, bd, bs, bb2, CU_TENSOR_MAP_SWIZZLE_128B);
  uint64_t yd[3] = {(uint64_t)BK, (uint64_t)nb, (uint64_t)M}; uint64_t ysd[2] = {(uint64_t)BK, (uint64_t)n};
  uint32_t yb[3] = {64, (uint32_t)Rw, (uint32_t)Tw};
  CUtensorMap tmY = make_map_f(h8.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, yd, ysd, yb, CU_TENSOR_MAP_SWIZZLE_64B);
  const int JT = (int)((nb + R_box - 1) / R_box), TT = (int)((M + T_box - 1) / T_box);
  const int num_tiles = JT * TT;
  int nsm = 0; cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, gu.device().index());
  int g = grid > 0 ? (int)grid : nsm;
  g = std::max(1, std::min(g, num_tiles));
  TORCH_CHECK(cudaFuncSetAttribute(kW, cudaFuncAttributeMaxDynamicSharedMemorySize, kw::SMEM) == cudaSuccess, "smem attr");
  kW<<<g, 384, kw::SMEM, at::cuda::getCurrentCUDAStream()>>>(tmX, tmB1, tmB2, tmY, s.data_ptr<float>(), num_tiles, JT,
      (int)R_box, (int)T_box, (int)nb, (int)M, err.data_ptr<int>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
'''

CPP = r"""
#include <torch/extension.h>
void fusedF_256(torch::Tensor gu, torch::Tensor h8, torch::Tensor s, torch::Tensor b1t, torch::Tensor b2t,
                int64_t R_box, int64_t T_box, int64_t grid, torch::Tensor err, int64_t abl);
void fusedW_256(torch::Tensor gu, torch::Tensor h8, torch::Tensor s, torch::Tensor b1t, torch::Tensor b2t,
                int64_t R_box, int64_t T_box, int64_t grid, torch::Tensor err);
"""

_ext = {}


def ext(silu=None):
    # SiLU build switch shared with the main extension: BHA_SILU = "e" (default, K.SILU_DEFAULT; build dir kf_e) or "t"
    # (tanh.approx, build dir kf; not default)
    silu = silu or os.environ.get("BHA_SILU", K.SILU_DEFAULT)
    assert silu in ("e", "t")
    if silu not in _ext:
        bdir = BUILD if silu == "t" else BUILD + "_e"
        os.makedirs(bdir, exist_ok=True)
        src = K.HEADER + K._wgmma_wrappers((64, 128, 256)) + KERNEL_F
        if silu == "t": src = "#define BHA_SILU_TANH 1\n" + src
        _ext[silu] = load_inline(name="blockhaar_a_kf" + ("" if silu == "t" else "_e"), cpp_sources=[CPP], cuda_sources=[src],
                                 functions=["fusedF_256", "fusedW_256"],
                                 build_directory=bdir, verbose=bool(os.environ.get("BHA_VERBOSE")),
                                 extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20",
                                                    "--use_fast_math", "-lineinfo", "-Xptxas=-v"],
                                 extra_ldflags=[])
    return _ext[silu]


def run_kf(st, gu, h8, s, grid=0, ver=1):
    # caller has run blockhaar_a.check_args (dtypes, shapes, contiguity, 16-byte alignment)
    from hidden_kernels import blockhaar_a as A
    M, n = h8.shape
    R, T = A.pick_box(M, n // 256, 128)
    err = st.get("kferr")
    if err is None:
        err = st["kferr"] = torch.zeros(1, dtype=torch.int32, device=gu.device)
    ext().fusedF_256(gu, h8, s, st["T1t"], st["T2t"], R, T, grid, err, ver)


def run_kw(st, gu, h8, s, grid=0):
    # kernel W (ping-pong); caller has run blockhaar_a.check_args
    from hidden_kernels import blockhaar_a as A
    M, n = h8.shape
    R, T = A.pick_box(M, n // 256, 128)
    err = st.get("kferr")
    if err is None:
        err = st["kferr"] = torch.zeros(1, dtype=torch.int32, device=gu.device)
    ext().fusedW_256(gu, h8, s, st["T1t"], st["T2t"], R, T, grid, err)

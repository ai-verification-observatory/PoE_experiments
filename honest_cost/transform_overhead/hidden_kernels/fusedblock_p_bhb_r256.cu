// blockhaar_b, kernel R (b = 256): persistent, warp-specialised, fused. 384 threads: warpgroups 0, 1 consume (240
// registers each via setmaxnreg), warpgroup 2 produces (24 registers; lanes 0, 1 of its first warp drive one ring each).
// B1^T (128 KB) stays resident in shared memory; gate/up K-blocks and B2 slices stream through one ring of 16 KB slots
// per consumer warpgroup. The two warpgroups work on different 64-row tiles (ping-pong). Per tile:
//   G = gate @ B1 (64 x 256, m64n256k16, 128 FP32 regs)  -> S = bf16(silu(G))     (64 regs, A-fragment layout)
//   U = up @ B1   (same registers)                      -> H = bf16(S * U)        (in place)
//   for each 128-wide half of the output: Y = H @ B2perm[:, half] (wgmma, A from registers) -> FP8 stores
// Each K-block of gate and up is read once from global memory; the B2 slices come from L2.
namespace bhb {

__device__ __forceinline__ void reg_dealloc_24() { asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory"); }
__device__ __forceinline__ void reg_alloc_240() { asm volatile("setmaxnreg.inc.sync.aligned.u32 240;\n" ::: "memory"); }

// FL bits: 1 L2 prefetch, 2 ordered phases; ablations (timing only, wrong results): 4 no wgmma, 8 no epilogue math,
// 16 no TMA loads
template <int SR, int FL>
__global__ void __launch_bounds__(384, 1) r256_kernel(
    const __grid_constant__ CUtensorMap tm_gate, const __grid_constant__ CUtensorMap tm_up,
    const __grid_constant__ CUtensorMap tm_b1, const __grid_constant__ CUtensorMap tm_b2,
    uint8_t* __restrict__ out, const float* __restrict__ s_ptr,
    int M, int n, int nb, int T, int J, int n_jt, int num_tiles)
{
  constexpr int B = 256;
  constexpr int BMAT = B * B * 2;                  // 128 KB: B1^T as 4 K-blocks of [256 rows][128 B]
  constexpr int SLOT = 16384;
  constexpr int NQ = 12;
  constexpr bool PF = FL & 1, ORD = FL & 2, NO_MMA = FL & 4, NO_EPI = FL & 8, NO_TMA = FL & 16;                           // slots per tile: 2 gate, 2 up (two K-blocks each), 8 B2 slices
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  uint8_t* sB1 = smem;
  uint8_t* sR = smem + BMAT;                       // [2][SR][SLOT]
  __shared__ __align__(8) uint64_t full_bar[2][SR], empty_bar[2][SR], b_bar;

  const int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
  if (threadIdx.x == 0) {
    for (int r = 0; r < 2; ++r)
      for (int s = 0; s < SR; ++s) { mbar_init(&full_bar[r][s], 1); mbar_init(&empty_bar[r][s], 4); }
    mbar_init(&b_bar, 1);
    fence_barrier_init();
  }
  if (warp == 8 && lane == 0) {
    prefetch_tmap(&tm_gate); prefetch_tmap(&tm_up); prefetch_tmap(&tm_b1); prefetch_tmap(&tm_b2);
  }
  __syncthreads();

  if (warp >= 8) {
    reg_dealloc_24();
    if (warp == 8 && lane < 2) {
      const int r = lane;
      if (r == 0) {
        mbar_expect_tx(&b_bar, BMAT);
        #pragma unroll
        for (int kb = 0; kb < 4; ++kb) tma_load_2d(sB1 + kb * 256 * 128, &tm_b1, &b_bar, kb * 64, 0);
      }
      // fusedblock_p change: B1 (constant) is issued before the programmatic-dependent-launch wait; gate / up (written
      // by the previous kernel) only after it. Only these two producer lanes read data of the previous kernel.
      FBP_PDL_WAIT();
      uint8_t* ring = sR + r * SR * SLOT;
      int it = 0;
      for (int i = r;; i += 2) {
        const int tile = blockIdx.x + i * gridDim.x;
        if (tile >= num_tiles) break;
        const int mt = tile / n_jt, jt = tile - mt * n_jt;
        const int m0 = mt * T, j0 = jt * J;
        #pragma unroll 1
        for (int q = 0; q < NQ; ++q, ++it) {
          if (PF && q == 4) {                      // entering this tile's B2 slices: pull the ring's next gate / up into L2
            const int nt = tile + 2 * gridDim.x;
            if (nt < num_tiles) {
              const int nmt = nt / n_jt, njt = nt - nmt * n_jt;
              #pragma unroll
              for (int kb = 0; kb < 4; ++kb) {
                tma_prefetch_3d(&tm_gate, kb * 64, njt * J, nmt * T);
                tma_prefetch_3d(&tm_up, kb * 64, njt * J, nmt * T);
              }
            }
          }
          const int s = it % SR, k = it / SR;
          if (k > 0) mbar_wait(&empty_bar[r][s], (k - 1) & 1);
          uint8_t* st = ring + s * SLOT;
          if (NO_TMA) { mbar_arrive(&full_bar[r][s]); continue; }
          mbar_expect_tx(&full_bar[r][s], SLOT);
          if (q < 4) {                             // q = 0, 1: gate K-blocks 2q, 2q+1; q = 2, 3: up
            const CUtensorMap* tm = q < 2 ? &tm_gate : &tm_up;
            const int kb = 2 * (q & 1);
            tma_load_3d(st, tm, &full_bar[r][s], kb * 64, j0, m0);
            tma_load_3d(st + 8192, tm, &full_bar[r][s], (kb + 1) * 64, j0, m0);
          } else {                                 // B2 slice: output half (q - 4) / 4, K-block (q - 4) % 4
            tma_load_2d(st, &tm_b2, &full_bar[r][s], ((q - 4) & 3) * 64, ((q - 4) >> 2) * 128);
          }
        }
      }
    }
    return;
  }

  reg_alloc_240();
  const int r = warp / 4;
  const int wi = warp & 3, g = lane >> 2, c = lane & 3;
  const float inv_s = 1.0f / __ldg(s_ptr);
  const uint32_t b1a = smem_u32(sB1), ra = smem_u32(sR + r * SR * SLOT);
  mbar_wait(&b_bar, 0);

  // ORD: the tensor phases (G, U, Y0, Y1 of each tile) strictly alternate between the warpgroups (named barriers 1:
  // warpgroup 0 -> 1, 2: warpgroup 1 -> 0), so that each one's epilogue overlaps the other's wgmma
  const int cnt = (num_tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
  auto phase_begin = [&](int i, int k) {
    if (!ORD) return;
    if (r == 0) { if (k == 0 ? i > 0 : i + 1 < cnt) nbar_sync(2, 256); }
    else nbar_sync(1, 256);
  };
  auto phase_end = [&](int i, int k) {
    if (!ORD) return;
    if (r == 0) { if (i + 1 < cnt) nbar_arrive(1, 256); }
    else if (k < 3 || i + 1 < cnt) nbar_arrive(2, 256);
  };

  int it = 0;
  for (int i = r;; i += 2) {
    const int tile = blockIdx.x + i * gridDim.x;
    if (tile >= num_tiles) break;
    const int mt = tile / n_jt, jt = tile - mt * n_jt;
    const int m0 = mt * T, j0 = jt * J;

    uint32_t hf[16][4];                            // S, then H (64 x 256 BF16) as 16 k16-step A fragments
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {         // 0: gate, 1: up
      float acc[128];
      int prev_s = 0;
      phase_begin(i, pass);
      #pragma unroll
      for (int qq = 0; qq < 2; ++qq, ++it) {
        const int s = it % SR, k = it / SR;
        mbar_wait(&full_bar[r][s], k & 1);
        const uint32_t st = ra + s * SLOT;
        wg_fence();
        #pragma unroll
        for (int kb2 = 0; kb2 < 2; ++kb2) {
          const int kb = 2 * qq + kb2;
          #pragma unroll
          for (int kk = 0; kk < 4; ++kk)
            if (!NO_MMA) wgmma_ss<256>(acc, make_desc(st + kb2 * 8192 + kk * 32, 1024, 1),
                                       make_desc(b1a + kb * 256 * 128 + kk * 32, 1024, 1), (kb | kk) != 0);
        }
        wg_commit();
        if (qq > 0) {
          wg_wait<1>();
          __syncwarp();
          if (lane == 0) mbar_arrive(&empty_bar[r][prev_s]);
        }
        prev_s = s;
      }
      phase_end(i, pass);
      wg_wait<0>();
      fence_acc<256>(acc);
      __syncwarp();
      if (lane == 0) mbar_arrive(&empty_bar[r][prev_s]);
      if (pass == 0) {
        #pragma unroll
        for (int ks = 0; ks < 16; ++ks)
          #pragma unroll
          for (int q = 0; q < 4; ++q) {
            const int idx = 8 * ks + 2 * q;
            hf[ks][q] = NO_EPI ? pack_bf16(acc[idx], acc[idx + 1]) : pack_bf16(silu_f(acc[idx]), silu_f(acc[idx + 1]));
          }
      } else {
        #pragma unroll
        for (int ks = 0; ks < 16; ++ks)
          #pragma unroll
          for (int q = 0; q < 4; ++q) {
            const int idx = 8 * ks + 2 * q;
            const uint32_t sv = hf[ks][q];
            hf[ks][q] = NO_EPI ? (sv ^ __float_as_uint(acc[idx])) :
                        pack_bf16(__uint_as_float(sv << 16) * acc[idx], __uint_as_float(sv & 0xFFFF0000u) * acc[idx + 1]);
          }
      }
    }

    #pragma unroll
    for (int ch = 0; ch < 2; ++ch) {
      float accY[64];
      int prev_s = 0;
      phase_begin(i, 2 + ch);
      #pragma unroll
      for (int kb = 0; kb < 4; ++kb, ++it) {
        const int s = it % SR, k = it / SR;
        mbar_wait(&full_bar[r][s], k & 1);
        const uint32_t st = ra + s * SLOT;
        wg_fence();
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk)
          if (!NO_MMA) wgmma_rs<128>(accY, hf[4 * kb + kk], make_desc(st + kk * 32, 1024, 1), (kb | kk) != 0);
        wg_commit();
        if (kb > 0) {
          wg_wait<1>();
          __syncwarp();
          if (lane == 0) mbar_arrive(&empty_bar[r][prev_s]);
        }
        prev_s = s;
      }
      phase_end(i, 2 + ch);
      wg_wait<0>();
      fence_acc<128>(accY);
      __syncwarp();
      if (lane == 0) mbar_arrive(&empty_bar[r][prev_s]);

      #pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int lr = 16 * wi + g + 8 * half;
        const int t = lr / J, jj = lr - t * J;
        const int m = m0 + t, j = j0 + jj;
        if (m < M && j < nb) {
          uint8_t* rowp = out + (size_t)m * n + (size_t)j * B + ch * 128;
          const int ro = 2 * half;
          #pragma unroll
          for (int q = 0; q < 2; ++q) {
            uint32_t w[4];
            #pragma unroll
            for (int jw = 0; jw < 4; ++jw) {
              const int i0 = 8 * q + 2 * jw;
              w[jw] = fp8x4(accY[4 * i0 + ro] * inv_s, accY[4 * i0 + ro + 1] * inv_s,
                            accY[4 * (i0 + 1) + ro] * inv_s, accY[4 * (i0 + 1) + ro + 1] * inv_s);
            }
            st_global_v4(rowp + 64 * q + 16 * c, w[0], w[1], w[2], w[3]);
          }
        }
      }
    }
  }
}

}  // namespace bhb

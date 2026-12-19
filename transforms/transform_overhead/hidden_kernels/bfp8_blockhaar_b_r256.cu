// bfp8_blockhaar_b, kernel R (b = 256): persistent, warp-specialised, fused. 384 threads: warpgroups 0, 1 consume (240
// registers each via setmaxnreg), warpgroup 2 produces (24 registers; lanes 0, 1 of its first warp drive one ring each).
// B1^T (128 KB) stays resident in shared memory; gate/up K-blocks and B2 slices stream through one ring of 16 KB slots
// per consumer warpgroup. The two warpgroups work on different 64-row tiles (ping-pong). Per tile:
//   G = gate @ B1 (64 x 256, two m64n128k16 halves, 2 x 64 FP32 regs) -> S = silu(G), FP32 (in place)
//   U = up @ B1 in two 128-column halves (m64n128k16, 64 FP32 regs each) -> H = bf16(S * U), FP32 product
//   (H: 64 regs, A-fragment layout; v9: v8 rounded S to BF16 before the product, against the SiLU rule)
//   for each 128-wide half of the output: Y = H @ B2perm[:, half] (wgmma, A from registers); the half is one
//   128-channel group: a = amax |Y| (32 values per thread and row + quad shuffles), s = max(a, 1e-10) / 448,
//   h8 = e4m3(sat(Y * 448 / max(a, 1e-10))), hs[(2 j + half) * ld + t] = s
// Each K-block of gate and up is read once from global memory; the B2 slices come from L2.
namespace bfb {

__device__ __forceinline__ void reg_dealloc_24() { asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory"); }
__device__ __forceinline__ void reg_alloc_240() { asm volatile("setmaxnreg.inc.sync.aligned.u32 240;\n" ::: "memory"); }

template <int SR>
__global__ void __launch_bounds__(384, 1) r256_kernel(
    const __grid_constant__ CUtensorMap tm_gate, const __grid_constant__ CUtensorMap tm_up,
    const __grid_constant__ CUtensorMap tm_b1, const __grid_constant__ CUtensorMap tm_b2,
    uint8_t* __restrict__ out, float* __restrict__ hs, int ld, long long hs_lim,
    int M, int n, int nb, int T, int J, int n_jt, int num_tiles)
{
  constexpr int B = 256;
  constexpr int BMAT = B * B * 2;                  // 128 KB: B1^T as 4 K-blocks of [256 rows][128 B]
  constexpr int SLOT = 16384;
  constexpr int NQ = 12;
  // slots per tile: 2 gate, 2 up (two K-blocks each), 8 B2 slices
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
      uint8_t* ring = sR + r * SR * SLOT;
      int it = 0;
      for (int i = r;; i += 2) {
        const int tile = blockIdx.x + i * gridDim.x;
        if (tile >= num_tiles) break;
        const int mt = tile / n_jt, jt = tile - mt * n_jt;
        const int m0 = mt * T, j0 = jt * J;
        #pragma unroll 1
        for (int q = 0; q < NQ; ++q, ++it) {
          const int s = it % SR, k = it / SR;
          if (k > 0) mbar_wait(&empty_bar[r][s], (k - 1) & 1);
          uint8_t* st = ring + s * SLOT;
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
  const uint32_t b1a = smem_u32(sB1), ra = smem_u32(sR + r * SR * SLOT);
  mbar_wait(&b_bar, 0);

  int it = 0;
  for (int i = r;; i += 2) {
    const int tile = blockIdx.x + i * gridDim.x;
    if (tile >= num_tiles) break;
    const int mt = tile / n_jt, jt = tile - mt * n_jt;
    const int m0 = mt * T, j0 = jt * J;

    // v9 (SiLU rule fix): h = bf16(silu(g) * u) with silu(g) and the product in FP32 (v8 rounded silu(g) to BF16 first).
    // S = silu(G) stays FP32 (two n128 halves, 64 regs each); U is computed in two 128-column halves (64 regs each) from
    // the same two up slots, which are released only after the second half: peak 128 + 64 live accumulator floats, as in
    // v8 (hf + acc). G as two separate n128 accumulators instead of one n256: with one 128-register block ptxas spilled.
    uint32_t hf[16][4];                            // H (64 x 256 BF16) as 16 k16-step A fragments
    float sgA[64], sgB[64];                       // silu(G), FP32: columns 0..127 / 128..255 (m64n128 accumulator layout)
    {                                              // G = gate @ B1 as two n128 halves (separate accumulators), S = silu(G)
      int prev_s = 0;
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
          for (int kk = 0; kk < 4; ++kk) {
            wgmma_ss<128>(sgA, make_desc(st + kb2 * 8192 + kk * 32, 1024, 1),
                          make_desc(b1a + kb * 256 * 128 + kk * 32, 1024, 1), (kb | kk) != 0);
            wgmma_ss<128>(sgB, make_desc(st + kb2 * 8192 + kk * 32, 1024, 1),
                          make_desc(b1a + kb * 256 * 128 + 128 * 128 + kk * 32, 1024, 1), (kb | kk) != 0);
          }
        }
        wg_commit();
        if (qq > 0) {
          wg_wait<1>();
          __syncwarp();
          if (lane == 0) mbar_arrive(&empty_bar[r][prev_s]);
        }
        prev_s = s;
      }
      wg_wait<0>();
      fence_acc<128>(sgA);
      fence_acc<128>(sgB);
      __syncwarp();
      if (lane == 0) mbar_arrive(&empty_bar[r][prev_s]);
    }
    {                                              // U = up @ B1 in two n128 halves; H = bf16(S * U), FP32 product
      const int su0 = it % SR, su1 = (it + 1) % SR;
      const int ku0 = it / SR, ku1 = (it + 1) / SR;
      #pragma unroll
      for (int hh = 0; hh < 2; ++hh) {             // column half: accumulator octets 16 hh .. 16 hh + 15 of the n256 layout
        // S = silu(G) of this half, FP32, in place. Half 1 after H of half 0 (fewer live registers); the re-wait on the
        // (still full, not yet released) first up slot returns at once and keeps ptxas from hoisting this SiLU into
        // the half-0 phase (a branch: scheduling boundary).
        if (hh == 1) mbar_wait(&full_bar[r][su0], ku0 & 1);
        #pragma unroll
        for (int i = 0; i < 64; ++i) {
          if (hh == 0) sgA[i] = silu_f(sgA[i]);
          else sgB[i] = silu_f(sgB[i]);
        }
        float accU[64];
        #pragma unroll
        for (int qq = 0; qq < 2; ++qq) {
          const int s = qq == 0 ? su0 : su1;
          if (hh == 0 || qq == 1) mbar_wait(&full_bar[r][s], (qq == 0 ? ku0 : ku1) & 1);   // full until released below
          const uint32_t st = ra + s * SLOT;
          wg_fence();
          #pragma unroll
          for (int kb2 = 0; kb2 < 2; ++kb2) {
            const int kb = 2 * qq + kb2;
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk)
              wgmma_ss<128>(accU, make_desc(st + kb2 * 8192 + kk * 32, 1024, 1),
                            make_desc(b1a + kb * 256 * 128 + hh * 128 * 128 + kk * 32, 1024, 1), (kb | kk) != 0);
          }
          wg_commit();
          if (hh == 1 && qq > 0) {                 // second half: the first up slot is free once its wgmmas are done
            wg_wait<1>();
            __syncwarp();
            if (lane == 0) mbar_arrive(&empty_bar[r][su0]);
          }
        }
        wg_wait<0>();
        fence_acc<128>(accU);
        if (hh == 1) {
          __syncwarp();
          if (lane == 0) mbar_arrive(&empty_bar[r][su1]);
        }
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks)
          #pragma unroll
          for (int q = 0; q < 4; ++q) {
            const int idx = 8 * ks + 2 * q;
            hf[8 * hh + ks][q] = pack_bf16((hh == 0 ? sgA[idx] : sgB[idx]) * accU[idx],
                                           (hh == 0 ? sgA[idx + 1] : sgB[idx + 1]) * accU[idx + 1]);
          }
      }
      it += 2;
    }

    #pragma unroll
    for (int ch = 0; ch < 2; ++ch) {
      float accY[64];
      int prev_s = 0;
      #pragma unroll
      for (int kb = 0; kb < 4; ++kb, ++it) {
        const int s = it % SR, k = it / SR;
        mbar_wait(&full_bar[r][s], k & 1);
        const uint32_t st = ra + s * SLOT;
        wg_fence();
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk)
          wgmma_rs<128>(accY, hf[4 * kb + kk], make_desc(st + kk * 32, 1024, 1), (kb | kk) != 0);
        wg_commit();
        if (kb > 0) {
          wg_wait<1>();
          __syncwarp();
          if (lane == 0) mbar_arrive(&empty_bar[r][prev_s]);
        }
        prev_s = s;
      }
      wg_wait<0>();
      fence_acc<128>(accY);
      __syncwarp();
      if (lane == 0) mbar_arrive(&empty_bar[r][prev_s]);

      #pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int lr = 16 * wi + g + 8 * half;
        const int t = lr / J, jj = lr - t * J;
        const int m = m0 + t, j = j0 + jj;
        const int ro = 2 * half;
        float am = 0.0f;
        #pragma unroll
        for (int ii = 0; ii < 16; ++ii) am = amax2(am, accY[4 * ii + ro], accY[4 * ii + ro + 1]);
        am = group_max<1>(am);
        const float inv = group_inv(am);
        if (m < M && j < nb) {
          uint8_t* rowp = out + (size_t)m * n + (size_t)j * B + ch * 128;
          #pragma unroll
          for (int q = 0; q < 2; ++q) {
            uint32_t w[4];
            #pragma unroll
            for (int jw = 0; jw < 4; ++jw) {
              const int i0 = 8 * q + 2 * jw;
              w[jw] = fp8x4(accY[4 * i0 + ro] * inv, accY[4 * i0 + ro + 1] * inv,
                            accY[4 * (i0 + 1) + ro] * inv, accY[4 * (i0 + 1) + ro + 1] * inv);
            }
            st_global_v4(rowp + 64 * q + 16 * c, w[0], w[1], w[2], w[3]);
          }
          if (c == 0) st_scale(hs, 2 * j + ch, ld, m, hs_lim, group_scale(am));
        }
      }
    }
  }
}

}  // namespace bfb

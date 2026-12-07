// bfp8_blockhaar_b, kernel RC2 (b = 256): kernel RC with (SKEW > 0) warpgroup 2 started SKEW ring slots behind
// warpgroup 1, so that one warpgroup's elementwise phases (SiLU, H packing, FP8 epilogues: the tensor cores idle in RC,
// where the two warpgroups run in lockstep) overlap the other's wgmma; the lag sustains itself (it is restored after
// every phase) and is bounded by the ring (SR slots). Otherwise identical to kernel RC (below).
// Kernel RC (b = 256): kernel R in cooperative form. Both consumer warpgroups work on the same 128-row
// tile (warpgroup w: rows 64 w .. 64 w + 63) and share one ring of 16 KB slots, so every B2 slice is loaded once per
// 128 rows instead of once per 64 rows (kernel R: per-warpgroup rings, ping-pong). Ring traffic per 64 rows:
// 128 KB (64 KB gate / up + 64 KB B2) instead of 192 KB; the rings' capacity bounds the bytes in flight, which is what
// limits kernel R (memory-only 192 us, compute-only 214 us, together 283 us at 8B M = 8192).
// Per tile, 16 slots: q = 0..3 gate K-block q (128 rows x 64 K), q = 4..7 up K-block q - 4, q = 8..15 B2perm slice
// (output half (q - 8) / 4, K-block (q - 8) % 4; 128 columns x 64 K). B1^T (128 KB) is resident.
// Per warpgroup: G = gate @ B1 -> S = silu(G) in FP32 (128 regs) ; U = up @ B1 in two 128-column halves -> H =
// bf16(S * U) with the product in FP32 (v9; v8 rounded S to BF16 first, against the SiLU rule) ; Y = H @ B2 in two
// output halves of 128 columns; each half is one 128-channel group: amax |Y| (32 values per thread and row + quad
// shuffles), s = max(a, 1e-10) / 448, h8 = e4m3(sat(Y * 448 / max(a, 1e-10))), hs[(2 j + half) * ld + t] = s.
namespace bfb {

template <int SR, int SKEW>
__global__ void __launch_bounds__(384, 1) rc2_kernel(
    const __grid_constant__ CUtensorMap tm_gate, const __grid_constant__ CUtensorMap tm_up,
    const __grid_constant__ CUtensorMap tm_b1, const __grid_constant__ CUtensorMap tm_b2,
    uint8_t* __restrict__ out, float* __restrict__ hs, int ld, long long hs_lim,
    int M, int n, int nb, int T, int J, int n_jt, int num_tiles)
{
  constexpr int B = 256;
  constexpr int BMAT = B * B * 2;
  constexpr int SLOT = 16384;
  constexpr int NQ = 16;
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  uint8_t* sB1 = smem;
  uint8_t* sR = smem + BMAT;                       // [SR][SLOT]
  __shared__ __align__(8) uint64_t full_bar[SR], empty_bar[SR], b_bar;

  const int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
  if (threadIdx.x == 0) {
    for (int s = 0; s < SR; ++s) { mbar_init(&full_bar[s], 1); mbar_init(&empty_bar[s], 8); }
    mbar_init(&b_bar, 1);
    fence_barrier_init();
  }
  if (warp == 8 && lane == 0) {
    prefetch_tmap(&tm_gate); prefetch_tmap(&tm_up); prefetch_tmap(&tm_b1); prefetch_tmap(&tm_b2);
  }
  __syncthreads();

  if (warp >= 8) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
    if (warp == 8 && lane == 0) {
      mbar_expect_tx(&b_bar, BMAT);
      #pragma unroll
      for (int kb = 0; kb < 4; ++kb) tma_load_2d(sB1 + kb * 256 * 128, &tm_b1, &b_bar, kb * 64, 0);
      int it = 0;
      for (int tile = blockIdx.x; tile < num_tiles; tile += gridDim.x) {
        const int mt = tile / n_jt, jt = tile - mt * n_jt;
        const int m0 = mt * T, j0 = jt * J;
        #pragma unroll 1
        for (int q = 0; q < NQ; ++q, ++it) {
          const int s = it % SR, k = it / SR;
          if (k > 0) mbar_wait(&empty_bar[s], (k - 1) & 1);
          uint8_t* st = sR + s * SLOT;
          mbar_expect_tx(&full_bar[s], SLOT);
          if (q < 8) tma_load_3d(st, q < 4 ? &tm_gate : &tm_up, &full_bar[s], (q & 3) * 64, j0, m0);
          else tma_load_2d(st, &tm_b2, &full_bar[s], ((q - 8) & 3) * 64, ((q - 8) >> 2) * 128);
        }
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 240;\n" ::: "memory");
  const int cw = warp / 4;
  const int wi = warp & 3, g = lane >> 2, c = lane & 3;
  const uint32_t b1a = smem_u32(sB1), ra = smem_u32(sR);
  mbar_wait(&b_bar, 0);

  int it = 0;
  if (SKEW > 0 && cw == 1) nbar_sync(1, 256);
  for (int tile = blockIdx.x; tile < num_tiles; tile += gridDim.x) {
    const int mt = tile / n_jt, jt = tile - mt * n_jt;
    const int m0 = mt * T, j0 = jt * J;

    // v9 (SiLU rule fix): h = bf16(silu(g) * u) with silu(g) and the product in FP32 (v8 rounded silu(g) to BF16 first).
    // S = silu(G) stays FP32 (two n128 halves, 64 regs each); U is computed in two 128-column halves (64 regs each) from
    // the same four up slots, which are released only after the second half (at most 4 of the SR = 6 slots held).
    // G as two separate n128 accumulators instead of one n256: with one 128-register block ptxas spilled.
    uint32_t hf[16][4];
    float sgA[64], sgB[64];                       // silu(G), FP32: columns 0..127 / 128..255 (m64n128 accumulator layout)
    {                                              // G = gate @ B1 as two n128 halves (separate accumulators), S = silu(G)
      int prev_s = 0;
      #pragma unroll
      for (int kb = 0; kb < 4; ++kb, ++it) {
        const int s = it % SR, k = it / SR;
        mbar_wait(&full_bar[s], k & 1);
        const uint32_t st = ra + s * SLOT + cw * 8192;
        wg_fence();
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          wgmma_ss<128>(sgA, make_desc(st + kk * 32, 1024, 1), make_desc(b1a + kb * 256 * 128 + kk * 32, 1024, 1),
                        (kb | kk) != 0);
          wgmma_ss<128>(sgB, make_desc(st + kk * 32, 1024, 1),
                        make_desc(b1a + kb * 256 * 128 + 128 * 128 + kk * 32, 1024, 1), (kb | kk) != 0);
        }
        wg_commit();
        if (SKEW > 0 && cw == 0 && it == SKEW - 1) nbar_arrive(1, 256);
        if (kb > 0) {
          wg_wait<1>();
          __syncwarp();
          if (lane == 0) mbar_arrive(&empty_bar[prev_s]);
        }
        prev_s = s;
      }
      wg_wait<0>();
      fence_acc<128>(sgA);
      fence_acc<128>(sgB);
      __syncwarp();
      if (lane == 0) mbar_arrive(&empty_bar[prev_s]);
    }
    {                                              // U = up @ B1 in two n128 halves; H = bf16(S * U), FP32 product
      #pragma unroll
      for (int hh = 0; hh < 2; ++hh) {             // column half: accumulator octets 16 hh .. 16 hh + 15 of the n256 layout
        // S = silu(G) of this half, FP32, in place. Half 1 after H of half 0 (fewer live registers); the re-wait on the
        // (still full, not yet released) first up slot returns at once and keeps ptxas from hoisting this SiLU into
        // the half-0 phase (a branch: scheduling boundary).
        if (hh == 1) mbar_wait(&full_bar[it % SR], (it / SR) & 1);
        #pragma unroll
        for (int i = 0; i < 64; ++i) {
          if (hh == 0) sgA[i] = silu_f(sgA[i]);
          else sgB[i] = silu_f(sgB[i]);
        }
        float accU[64];
        #pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
          const int s = (it + kb) % SR;
          if (hh == 0 || kb > 0) mbar_wait(&full_bar[s], ((it + kb) / SR) & 1);   // full until released below
          const uint32_t st = ra + s * SLOT + cw * 8192;
          wg_fence();
          #pragma unroll
          for (int kk = 0; kk < 4; ++kk)
            wgmma_ss<128>(accU, make_desc(st + kk * 32, 1024, 1),
                          make_desc(b1a + kb * 256 * 128 + hh * 128 * 128 + kk * 32, 1024, 1), (kb | kk) != 0);
          wg_commit();
          if (SKEW > 0 && hh == 0 && cw == 0 && it + kb == SKEW - 1) nbar_arrive(1, 256);   // never true (it >= 4 here)
          if (hh == 1 && kb > 0) {                 // second half: up slot kb - 1 is free once its wgmmas are done
            wg_wait<1>();
            __syncwarp();
            if (lane == 0) mbar_arrive(&empty_bar[(it + kb - 1) % SR]);
          }
        }
        wg_wait<0>();
        fence_acc<128>(accU);
        if (hh == 1) {
          __syncwarp();
          if (lane == 0) mbar_arrive(&empty_bar[(it + 3) % SR]);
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
      it += 4;
    }

    #pragma unroll
    for (int ch = 0; ch < 2; ++ch) {
      float accY[64];
      int prev_s = 0;
      #pragma unroll
      for (int kb = 0; kb < 4; ++kb, ++it) {
        const int s = it % SR, k = it / SR;
        mbar_wait(&full_bar[s], k & 1);
        const uint32_t st = ra + s * SLOT;
        wg_fence();
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk)
          wgmma_rs<128>(accY, hf[4 * kb + kk], make_desc(st + kk * 32, 1024, 1), (kb | kk) != 0);
        wg_commit();
        if (kb > 0) {
          wg_wait<1>();
          __syncwarp();
          if (lane == 0) mbar_arrive(&empty_bar[prev_s]);
        }
        prev_s = s;
      }
      wg_wait<0>();
      fence_acc<128>(accY);
      __syncwarp();
      if (lane == 0) mbar_arrive(&empty_bar[prev_s]);

      #pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int lr = 64 * cw + 16 * wi + g + 8 * half;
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

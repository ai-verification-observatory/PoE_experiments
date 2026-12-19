// blockhaar_b, kernel S (b <= 128): persistent, warp-specialised. Warpgroup 0 is the TMA producer; warpgroups 1, 2
// consume. Both b x b matrices (B1^T and the column-permuted B2^T, K-major, swizzled) stay resident in shared memory.
// A tile is 64 GEMM rows (T tokens x J blocks) of gate and of up, b wide. Per tile, a consumer warpgroup runs
//   G = gate @ B1, U = up @ B1      (wgmma, both operands in shared memory, FP32 accumulators)
//   H = silu(G) * U                 (registers; the accumulator layout is the A-fragment layout of the next wgmma)
//   Y = H @ B2perm                  (wgmma, A from registers)
//   h8 = e4m3(sat(Y / s))           (registers -> global: the column permutation makes each thread's bytes contiguous)
namespace bhb {

// FL: ablations for timing only (wrong results): 4 no wgmma, 8 no SiLU math, 16 no TMA loads.
// NCW consumer warpgroups take the tiles round-robin (S > NCW keeps every barrier wait at most one phase ahead).
template <int B, int S, int FL = 0, int NCW = 2>
__global__ void __launch_bounds__(128 * (NCW + 1), 1) small_kernel(
    const __grid_constant__ CUtensorMap tm_gate, const __grid_constant__ CUtensorMap tm_up,
    const __grid_constant__ CUtensorMap tm_b1, const __grid_constant__ CUtensorMap tm_b2,
    uint8_t* __restrict__ out, const float* __restrict__ s_ptr,
    int M, int n, int nb, int T, int J, int n_jt, int num_tiles)
{
  constexpr int BK = (B >= 64) ? 64 : B;          // elements per swizzle row
  constexpr int KB = B / BK;                       // K blocks
  constexpr int ROWB = BK * 2;                     // bytes per smem row
  constexpr int ATOM = ROWB * 8;                   // bytes per 8-row group
  constexpr uint32_t LAYOUT = (ROWB == 128) ? 1 : (ROWB == 64 ? 2 : 3);
  constexpr int A_TILE = 64 * B * 2;               // one 64-row tile of gate (or up)
  constexpr int STAGE = 2 * A_TILE;
  constexpr int BMAT = B * B * 2;
  constexpr int NACC = B / 2;                      // FP32 accumulators per thread for a 64 x B tile

  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  uint8_t* sB1 = smem;
  uint8_t* sB2 = smem + BMAT;
  uint8_t* sA = smem + 2 * BMAT;
  __shared__ __align__(8) uint64_t full_bar[S], empty_bar[S], b_bar;

  const int wg = threadIdx.x / 128;
  if (threadIdx.x == 0) {
    for (int s = 0; s < S; ++s) { mbar_init(&full_bar[s], 1); mbar_init(&empty_bar[s], 4); }
    mbar_init(&b_bar, 1);
    fence_barrier_init();
    prefetch_tmap(&tm_gate); prefetch_tmap(&tm_up); prefetch_tmap(&tm_b1); prefetch_tmap(&tm_b2);
  }
  __syncthreads();

  if (wg == 0) {
    if (threadIdx.x == 0) {
      mbar_expect_tx(&b_bar, 2 * BMAT);
      #pragma unroll
      for (int kb = 0; kb < KB; ++kb) {
        tma_load_2d(sB1 + kb * B * ROWB, &tm_b1, &b_bar, kb * BK, 0);
        tma_load_2d(sB2 + kb * B * ROWB, &tm_b2, &b_bar, kb * BK, 0);
      }
      for (int i = 0;; ++i) {
        const int tile = blockIdx.x + i * gridDim.x;
        if (tile >= num_tiles) break;
        const int s = i % S, k = i / S;
        if (k > 0) mbar_wait(&empty_bar[s], (k - 1) & 1);
        const int mt = tile / n_jt, jt = tile - mt * n_jt;
        const int m0 = mt * T, j0 = jt * J;
        uint8_t* st = sA + s * STAGE;
        if (FL & 16) { mbar_arrive(&full_bar[s]); continue; }
        mbar_expect_tx(&full_bar[s], STAGE);
        #pragma unroll
        for (int kb = 0; kb < KB; ++kb) {
          tma_load_3d(st + kb * 64 * ROWB, &tm_gate, &full_bar[s], kb * BK, j0, m0);
          tma_load_3d(st + A_TILE + kb * 64 * ROWB, &tm_up, &full_bar[s], kb * BK, j0, m0);
        }
      }
    }
    return;
  }

  // consumers
  const int cw = wg - 1;
  const int wi = (threadIdx.x / 32) & 3, lane = threadIdx.x & 31, g = lane >> 2, c = lane & 3;
  const float inv_s = 1.0f / __ldg(s_ptr);
  const uint32_t b1a = smem_u32(sB1), b2a = smem_u32(sB2), aa = smem_u32(sA);
  mbar_wait(&b_bar, 0);

  for (int i = cw;; i += NCW) {
    const int tile = blockIdx.x + i * gridDim.x;
    if (tile >= num_tiles) break;
    const int s = i % S, k = i / S;
    const int mt = tile / n_jt, jt = tile - mt * n_jt;
    const int m0 = mt * T, j0 = jt * J;
    mbar_wait(&full_bar[s], k & 1);

    float accG[NACC], accU[NACC];
    const uint32_t ga = aa + s * STAGE, ua = ga + A_TILE;
    wg_fence();
    #pragma unroll
    for (int ks = 0; ks < B / 16; ++ks) {
      const int kb = ks / (BK / 16), kk = ks % (BK / 16);
      const uint64_t db = make_desc(b1a + kb * B * ROWB + kk * 32, ATOM, LAYOUT);
      if (!(FL & 4)) {
        wgmma_ss<B>(accG, make_desc(ga + kb * 64 * ROWB + kk * 32, ATOM, LAYOUT), db, ks > 0);
        wgmma_ss<B>(accU, make_desc(ua + kb * 64 * ROWB + kk * 32, ATOM, LAYOUT), db, ks > 0);
      }
    }
    wg_commit();
    wg_wait<0>();
    fence_acc<B>(accG); fence_acc<B>(accU);
    __syncwarp();
    if (lane == 0) mbar_arrive(&empty_bar[s]);

    uint32_t hf[B / 16][4];
    #pragma unroll
    for (int ks = 0; ks < B / 16; ++ks) {
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int idx = 8 * ks + 2 * q;
        hf[ks][q] = (FL & 8) ? pack_bf16(accG[idx] * accU[idx], accG[idx + 1] * accU[idx + 1])
                             : pack_bf16(silu_f(accG[idx]) * accU[idx], silu_f(accG[idx + 1]) * accU[idx + 1]);
      }
    }

    float accY[NACC];
    wg_fence();
    #pragma unroll
    for (int ks = 0; ks < B / 16; ++ks) {
      const int kb = ks / (BK / 16), kk = ks % (BK / 16);
      if (!(FL & 4)) wgmma_rs<B>(accY, hf[ks], make_desc(b2a + kb * B * ROWB + kk * 32, ATOM, LAYOUT), ks > 0);
    }
    wg_commit();
    wg_wait<0>();
    fence_acc<B>(accY);

    #pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int lr = 16 * wi + g + 8 * half;
      const int t = lr / J, jj = lr - t * J;
      const int m = m0 + t, j = j0 + jj;
      if (m < M && j < nb) {
        uint8_t* rowp = out + (size_t)m * n + (size_t)j * B;
        const int ro = 2 * half;
        if constexpr (B >= 64) {
          #pragma unroll
          for (int q = 0; q < B / 64; ++q) {
            uint32_t w[4];
            #pragma unroll
            for (int jw = 0; jw < 4; ++jw) {
              const int i0 = 8 * q + 2 * jw;
              w[jw] = fp8x4(accY[4 * i0 + ro] * inv_s, accY[4 * i0 + ro + 1] * inv_s,
                            accY[4 * (i0 + 1) + ro] * inv_s, accY[4 * (i0 + 1) + ro + 1] * inv_s);
            }
            st_global_v4(rowp + 64 * q + 16 * c, w[0], w[1], w[2], w[3]);
          }
        } else {
          uint32_t w0 = fp8x4(accY[0 + ro] * inv_s, accY[1 + ro] * inv_s, accY[4 + ro] * inv_s, accY[5 + ro] * inv_s);
          uint32_t w1 = fp8x4(accY[8 + ro] * inv_s, accY[9 + ro] * inv_s, accY[12 + ro] * inv_s, accY[13 + ro] * inv_s);
          st_global_v2(rowp + 8 * c, w0, w1);
        }
      }
    }
  }
}

}  // namespace bhb

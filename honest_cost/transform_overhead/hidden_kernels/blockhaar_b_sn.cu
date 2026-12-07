// blockhaar_b, kernel SN (b = 64, 128; few rows): kernel S with the N dimension of each tile split across the two
// consumer warpgroups, so a tile's serial chain (G/U wgmma -> SiLU -> Y wgmma -> FP8) is half as long. At small M a
// tile's chain is the whole kernel time (S: one warpgroup per 64-row tile, 2-24 tiles in all).
//   warpgroup w (0, 1): G_w = gate @ B1[:, cols_w], U_w = up @ B1[:, cols_w]   (N = b / 2, A and B in shared memory)
//                       H_w = bf16(silu(G_w) * U_w) -> shared memory, K-major 128B-swizzled (the wgmma A layout)
//                       fence.proxy.async + named barrier 1 (both warpgroups: H complete)
//                       Y_w = H @ B2perm[:, cols_w]                        (N = b / 2, A = H and B in shared memory)
//                       h8 = e4m3(sat(Y_w / s))
// H is double-buffered by tile parity; a warpgroup finishes its Y (wgmma wait) before the next tile's barrier, so the
// buffer written for tile i + 2 is no longer read. Stage ring as kernel S (one stage = gate + up of one tile, released
// by both warpgroups: 8 warp arrivals).
namespace bhb {

template <int B, int S>
__global__ void __launch_bounds__(384, 1) sn_kernel(
    const __grid_constant__ CUtensorMap tm_gate, const __grid_constant__ CUtensorMap tm_up,
    const __grid_constant__ CUtensorMap tm_b1, const __grid_constant__ CUtensorMap tm_b2,
    uint8_t* __restrict__ out, const float* __restrict__ s_ptr,
    int M, int n, int nb, int T, int J, int n_jt, int num_tiles)
{
  static_assert(B == 64 || B == 128, "sn_kernel: b = 64 or 128");
  constexpr int BK = 64, KB = B / BK, ROWB = 128, ATOM = 1024;
  constexpr int A_TILE = 64 * B * 2, STAGE = 2 * A_TILE, BMAT = B * B * 2;
  constexpr int N = B / 2, NACC = N / 2;
  constexpr int HBUF = 64 * B * 2;                 // H of one tile: KB blocks of [64 rows][128 B]

  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  uint8_t* sB1 = smem;
  uint8_t* sB2 = smem + BMAT;
  uint8_t* sH = smem + 2 * BMAT;                   // [2][HBUF]
  uint8_t* sA = sH + 2 * HBUF;
  __shared__ __align__(8) uint64_t full_bar[S], empty_bar[S], b_bar;

  const int wg = threadIdx.x / 128;
  if (threadIdx.x == 0) {
    for (int s = 0; s < S; ++s) { mbar_init(&full_bar[s], 1); mbar_init(&empty_bar[s], 8); }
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
        uint8_t* st = sA + s * STAGE;
        mbar_expect_tx(&full_bar[s], STAGE);
        #pragma unroll
        for (int kb = 0; kb < KB; ++kb) {
          tma_load_3d(st + kb * 64 * ROWB, &tm_gate, &full_bar[s], kb * BK, jt * J, mt * T);
          tma_load_3d(st + A_TILE + kb * 64 * ROWB, &tm_up, &full_bar[s], kb * BK, jt * J, mt * T);
        }
      }
    }
    return;
  }

  const int w = wg - 1;                            // column half
  const int tid = threadIdx.x & 127;
  const int wi = tid / 32, lane = tid & 31, g = lane >> 2, c = lane & 3;
  const float inv_s = 1.0f / __ldg(s_ptr);
  const uint32_t b1a = smem_u32(sB1) + w * N * ROWB, b2a = smem_u32(sB2) + w * N * ROWB;
  const uint32_t aa = smem_u32(sA), ha = smem_u32(sH);
  mbar_wait(&b_bar, 0);

  for (int i = 0;; ++i) {
    const int tile = blockIdx.x + i * gridDim.x;
    if (tile >= num_tiles) break;
    const int s = i % S, k = i / S;
    const int mt = tile / n_jt, jt = tile - mt * n_jt;
    mbar_wait(&full_bar[s], k & 1);

    float accG[NACC], accU[NACC];
    const uint32_t ga = aa + s * STAGE, ua = ga + A_TILE;
    wg_fence();
    #pragma unroll
    for (int ks = 0; ks < B / 16; ++ks) {
      const int kb = ks / 4, kk = ks % 4;
      const uint64_t db = make_desc(b1a + kb * B * ROWB + kk * 32, ATOM, 1);
      wgmma_ss<N>(accG, make_desc(ga + kb * 64 * ROWB + kk * 32, ATOM, 1), db, ks > 0);
      wgmma_ss<N>(accU, make_desc(ua + kb * 64 * ROWB + kk * 32, ATOM, 1), db, ks > 0);
    }
    wg_commit();
    wg_wait<0>();
    fence_acc<N>(accG); fence_acc<N>(accU);
    __syncwarp();
    if (lane == 0) mbar_arrive(&empty_bar[s]);

    // H_w -> shared memory: column kc = w N + 8 ii + 2 c (+1) of rows r0 = 16 wi + g, r1 = r0 + 8
    uint8_t* hb = sH + (i & 1) * HBUF;
    const int r0 = 16 * wi + g, r1 = r0 + 8;
    #pragma unroll
    for (int ii = 0; ii < N / 8; ++ii) {
      const int kc = w * N + 8 * ii, kb = kc / 64, ch = (kc % 64) / 8;
      const int idx = 4 * ii;
      *(uint32_t*)(hb + kb * 8192 + r0 * 128 + ((ch ^ (r0 & 7)) << 4) + 4 * c) =
          pack_bf16(silu_f(accG[idx]) * accU[idx], silu_f(accG[idx + 1]) * accU[idx + 1]);
      *(uint32_t*)(hb + kb * 8192 + r1 * 128 + ((ch ^ (r1 & 7)) << 4) + 4 * c) =
          pack_bf16(silu_f(accG[idx + 2]) * accU[idx + 2], silu_f(accG[idx + 3]) * accU[idx + 3]);
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    nbar_sync(1, 256);

    float accY[NACC];
    const uint32_t hsa = ha + (i & 1) * HBUF;
    wg_fence();
    #pragma unroll
    for (int ks = 0; ks < B / 16; ++ks) {
      const int kb = ks / 4, kk = ks % 4;
      wgmma_ss<N>(accY, make_desc(hsa + kb * 8192 + kk * 32, ATOM, 1),
                  make_desc(b2a + kb * B * ROWB + kk * 32, ATOM, 1), ks > 0);
    }
    wg_commit();
    wg_wait<0>();
    fence_acc<N>(accY);

    // logical column l = 8 ii + 2 c + e of this half -> physical (64-block permutation of kernel S):
    //   B = 128 (N = 64, half = 64-block w): 64 w + 16 c + 2 ii + e      (16 contiguous bytes per thread)
    //   B = 64  (N = 32, half w of the block): 16 c + 2 (4 w + ii) + e   (8 contiguous bytes per thread)
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int lr = 16 * wi + g + 8 * half;
      const int t = lr / J, jj = lr - t * J;
      const int m = mt * T + t, j = jt * J + jj;
      if (m < M && j < nb) {
        uint8_t* rowp = out + (size_t)m * n + (size_t)j * B;
        const int ro = 2 * half;
        if constexpr (B == 128) {
          uint32_t wv[4];
          #pragma unroll
          for (int jw = 0; jw < 4; ++jw) {
            const int i0 = 2 * jw;
            wv[jw] = fp8x4(accY[4 * i0 + ro] * inv_s, accY[4 * i0 + ro + 1] * inv_s,
                           accY[4 * (i0 + 1) + ro] * inv_s, accY[4 * (i0 + 1) + ro + 1] * inv_s);
          }
          st_global_v4(rowp + 64 * w + 16 * c, wv[0], wv[1], wv[2], wv[3]);
        } else {
          const uint32_t w0 = fp8x4(accY[0 + ro] * inv_s, accY[1 + ro] * inv_s, accY[4 + ro] * inv_s, accY[5 + ro] * inv_s);
          const uint32_t w1 = fp8x4(accY[8 + ro] * inv_s, accY[9 + ro] * inv_s, accY[12 + ro] * inv_s, accY[13 + ro] * inv_s);
          st_global_v2(rowp + 16 * c + 8 * w, w0, w1);
        }
      }
    }
  }
}

}  // namespace bhb

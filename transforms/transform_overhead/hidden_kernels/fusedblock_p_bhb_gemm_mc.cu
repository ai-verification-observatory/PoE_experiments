// blockhaar_b, kernel GM: kernel G's ping-pong mode with a 2-CTA cluster. The two CTAs of a cluster process tiles of the
// same B column block (N-tile) and adjacent 64-row units, in the same order; every B slice is loaded once per cluster,
// each CTA issuing half of it with TMA multicast into both CTAs' shared memory. A stage is refilled only after the
// consumers of both CTAs released it (empty barriers count local and remote arrivals).
namespace bhb {

template <int BN, bool SWIGLU, int S>
__global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1) gemm_mc_kernel(
    const __grid_constant__ CUtensorMap tm_a0, const __grid_constant__ CUtensorMap tm_a1,
    const __grid_constant__ CUtensorMap tm_b,             // box {64, BN / 2}
    void* __restrict__ out, const float* __restrict__ s_ptr,
    int M, int nb, int b, int T, int J, int n_jt, int n_units, int n_ntiles, int num_ptiles)
{
  constexpr int NA = SWIGLU ? 2 : 1;
  constexpr int A_SUB = 64 * 128;
  constexpr int A_BYTES = NA * A_SUB;
  constexpr int B_BYTES = BN * 128;
  constexpr int STAGE = A_BYTES + B_BYTES;
  constexpr int NACC = BN / 2;
  const int KB = b / 64;
  const int R = M * nb;
  const uint32_t rank = cluster_ctarank(), peer = rank ^ 1;
  const int cid = blockIdx.x >> 1, ncl = gridDim.x >> 1;

  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  __shared__ __align__(8) uint64_t full_bar[S], empty_bar[S];

  const int wg = threadIdx.x / 128;
  if (threadIdx.x == 0) {
    for (int s = 0; s < S; ++s) { mbar_init(&full_bar[s], 1); mbar_init(&empty_bar[s], 8); }
    fence_barrier_init();
    prefetch_tmap(&tm_a0); if (SWIGLU) prefetch_tmap(&tm_a1); prefetch_tmap(&tm_b);
  }
  cluster_sync_all();                              // the peer's barriers are initialised before any multicast / arrive

  // this CTA's tiles: the cluster's pair-tiles p = cid, cid + ncl, ...; row unit 2 (p / n_ntiles) + rank
  const int cnt = cid < num_ptiles ? (num_ptiles - cid + ncl - 1) / ncl : 0;

  if (wg == 0) {
    if (threadIdx.x == 0) {
      int it = 0;
      for (int i = 0; i < cnt; ++i) {
        const int p = cid + i * ncl;
        const int U = p / n_ntiles, nt = p - U * n_ntiles;
        const int u = 2 * U + (int)rank;
        for (int kb = 0; kb < KB; ++kb, ++it) {
          const int s = it % S, k = it / S;
          if (k > 0) mbar_wait(&empty_bar[s], (k - 1) & 1);
          uint8_t* st = smem + s * STAGE;
          mbar_expect_tx(&full_bar[s], STAGE);
          if constexpr (SWIGLU) {
            const int mt = u / n_jt, jt = u - mt * n_jt;
            tma_load_3d(st, &tm_a0, &full_bar[s], kb * 64, jt * J, mt * T);
            tma_load_3d(st + A_SUB, &tm_a1, &full_bar[s], kb * 64, jt * J, mt * T);
          } else {
            tma_load_2d(st, &tm_a0, &full_bar[s], kb * 64, u * 64);
          }
          tma_load_2d_mc(st + A_BYTES + rank * (B_BYTES / 2), &tm_b, &full_bar[s], kb * 64, nt * BN + rank * (BN / 2),
                         (uint16_t)3);
        }
      }
      // tail: every stage this CTA filled has been released by both CTAs' consumers before this CTA may exit
      const int total = cnt * KB;
      for (int s = 0; s < S && s < total; ++s) {
        const int last = s + ((total - 1 - s) / S) * S;
        mbar_wait(&empty_bar[s], (last / S) & 1);
      }
    }
    return;
  }

  const int cw = wg - 1;
  const int wi = (threadIdx.x / 32) & 3, lane = threadIdx.x & 31, g = lane >> 2, c = lane & 3;
  const uint32_t sbase = smem_u32(smem);
  float inv_s = 1.0f;
  if constexpr (!SWIGLU) inv_s = 1.0f / __ldg(s_ptr);

  for (int i = cw; i < cnt; i += 2) {
    const int p = cid + i * ncl;
    const int U = p / n_ntiles, nt = p - U * n_ntiles;
    const int u = 2 * U + (int)rank;
    float acc0[NACC], acc1[SWIGLU ? NACC : 2];
    int prev_s = 0;
    int it = i * KB;
    if (i > 0) nbar_sync(cw == 0 ? 2 : 1, 256);
    for (int kb = 0; kb < KB; ++kb, ++it) {
      const int s = it % S, k = it / S;
      mbar_wait(&full_bar[s], k & 1);
      const uint32_t st = sbase + s * STAGE;
      const uint32_t a0 = st, bb = st + A_BYTES;
      wg_fence();
      #pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const uint64_t db = make_desc(bb + ks * 32, 1024, 1);
        const int sc = (kb | ks) != 0;
        wgmma_ss<BN>(acc0, make_desc(a0 + ks * 32, 1024, 1), db, sc);
        if constexpr (SWIGLU) wgmma_ss<BN>(acc1, make_desc(a0 + A_SUB + ks * 32, 1024, 1), db, sc);
      }
      wg_commit();
      if (kb > 0) {
        wg_wait<1>();
        __syncwarp();
        if (lane == 0) { mbar_arrive(&empty_bar[prev_s]); mbar_arrive_cluster(&empty_bar[prev_s], peer); }
      }
      prev_s = s;
    }
    if (i + 1 < cnt) nbar_arrive(cw == 0 ? 1 : 2, 256);
    wg_wait<0>();
    fence_acc<BN>(acc0);
    if constexpr (SWIGLU) fence_acc<BN>(acc1);
    __syncwarp();
    if (lane == 0) { mbar_arrive(&empty_bar[prev_s]); mbar_arrive_cluster(&empty_bar[prev_s], peer); }

    #pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int lr = 16 * wi + g + 8 * half;
      const int ro = 2 * half;
      if constexpr (SWIGLU) {
        const int mt = u / n_jt, jt = u - mt * n_jt;
        const int t = lr / J, jj = lr - t * J;
        const int m = mt * T + t, j = jt * J + jj;
        if (m < M && j < nb) {
          uint8_t* rowp = (uint8_t*)out + ((size_t)m * nb + j) * (size_t)b * 2 + (size_t)nt * BN * 2;
          #pragma unroll
          for (int q = 0; q < BN / 64; ++q) {
            uint32_t w[8];
            #pragma unroll
            for (int tt = 0; tt < 8; ++tt) {
              const int idx = 4 * (8 * q + tt) + ro;
              w[tt] = pack_bf16(silu_f(acc0[idx]) * acc1[idx], silu_f(acc0[idx + 1]) * acc1[idx + 1]);
            }
            st_global_v4(rowp + 128 * q + 32 * c, w[0], w[1], w[2], w[3]);
            st_global_v4(rowp + 128 * q + 32 * c + 16, w[4], w[5], w[6], w[7]);
          }
        }
      } else {
        const int r = u * 64 + lr;
        if (r < R) {
          uint8_t* rowp = (uint8_t*)out + (size_t)r * b + (size_t)nt * BN;
          #pragma unroll
          for (int q = 0; q < BN / 64; ++q) {
            uint32_t w[4];
            #pragma unroll
            for (int jw = 0; jw < 4; ++jw) {
              const int i0 = 8 * q + 2 * jw;
              w[jw] = fp8x4(acc0[4 * i0 + ro] * inv_s, acc0[4 * i0 + ro + 1] * inv_s,
                            acc0[4 * (i0 + 1) + ro] * inv_s, acc0[4 * (i0 + 1) + ro + 1] * inv_s);
            }
            st_global_v4(rowp + 64 * q + 16 * c, w[0], w[1], w[2], w[3]);
          }
        }
      }
    }
  }
}

}  // namespace bhb

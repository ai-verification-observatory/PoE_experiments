// bfp8v1_blockhaar_b (protocol v1, 2026-12-07): copy of bfp8_blockhaar_b_scb.cu for protocol v1: the up GEMM uses
// an independent block B1u (U_r = up @ B1u[:, cols_r]), loaded per K-block next to B1g's slice (one more tensor map).
// CS = 4 (N = 64): three resident slices (B1g, B1u, B2: 96 KB) fit. CS = 2 (N = 128): three 64 KB slices do not fit in
// 227 KB, so B2's slice is loaded into B1u's buffer once both GEMMs of the first stage are done (all 128 threads past
// wgmma.wait_group 0 and a CTA barrier); its load overlaps the SiLU, the H exchange and the cluster barrier.
// Original header follows.
// bfp8_blockhaar_b, kernel SCB (b = 256; decode): kernel SC (one 64-row tile per cluster of CS CTAs, the output columns of
// all three GEMMs split across the cluster, H exchanged through DSMEM) for b = 256, with one mbarrier per K-block so
// that the gate / up GEMMs start as soon as their first K-block has landed (B2 has its own barrier and is needed last).
// At small M kernels R / RC have only a few 64-row tiles, each a long serial chain on one SM (three 64 x 256 x 256
// GEMMs, the SiLU of 64 x 256 values, 256-320 KB of loads); here one tile's chain is spread over CS SMs.
// CTA r of the cluster (one warpgroup), N = 256 / CS output columns:
//   TMA: gate, up of the tile (64 x 256 each, 4 K-blocks), B1^T rows [r N, r N + N), B2perm^T rows [r N, r N + N)
//   G_r = gate @ B1[:, cols_r], U_r = up @ B1[:, cols_r]                (wgmma m64nN, A and B in shared memory)
//   H_r = bf16(silu(G_r) * U_r) -> written into the H buffer of every CTA of the cluster (DSMEM, K-major 128B-swizzled)
//   barrier.cluster: all H slices are in every CTA; afterwards no CTA touches another's shared memory
//   Y_r = H @ B2perm[:, cols_r]                                        (column permutation of kernel S / G)
//   per (row, 128-channel group): amax |Y| (thread values + quad shuffles); logical columns [128 k, 128 k + 128) are
//   physical group k, so with CS = 2 (N = 128) a CTA holds whole groups; with CS = 4 (N = 64) ranks 2k, 2k + 1 share
//   group k: each writes its 64 row maxima into the partner's sPart (DSMEM), barrier.cluster, then both combine.
//   h8 = e4m3(sat(Y * 448 / max(a, 1e-10))), hs[(2 j + k) * ld + t] = max(a, 1e-10) / 448 (written by the even rank)
namespace bfb {

template <int CS>
__global__ void __cluster_dims__(CS, 1, 1) __launch_bounds__(128, 1) scb_v1_kernel(
    const __grid_constant__ CUtensorMap tm_gate, const __grid_constant__ CUtensorMap tm_up,
    const __grid_constant__ CUtensorMap tm_b1, const __grid_constant__ CUtensorMap tm_b1u, const __grid_constant__ CUtensorMap tm_b2,
    uint8_t* __restrict__ out, float* __restrict__ hs, int ld, long long hs_lim, int M, int n, int nb, int T, int J,
    int n_jt)
{
  constexpr int B = 256;
  constexpr int N = B / CS, NACC = N / 2, KB = B / 64;
  static_assert(N == 64 || N == 128, "scb_kernel: N = 64 or 128");
  constexpr int A_KB = 64 * 128, BS_KB = N * 128;
  constexpr int A_TILE = KB * A_KB, BSL = KB * BS_KB;
  constexpr bool ALIAS = CS == 2;                  // B2's slice reuses B1u's buffer (loaded after the first GEMMs)
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  uint8_t* sG = smem;                              // KB blocks of [64 rows][128 B]
  uint8_t* sU = sG + A_TILE;
  uint8_t* sB1 = sU + A_TILE;                      // KB blocks of [N rows][128 B]
  uint8_t* sB1u = sB1 + BSL;                       // v1: up's block, same layout
  uint8_t* sB2 = ALIAS ? sB1u : sB1u + BSL;
  uint8_t* sH = sB2 + BSL;                         // KB blocks of [64 rows][128 B]
  __shared__ __align__(8) uint64_t bar[KB], bar2;
  __shared__ float sPart[64];                      // CS = 4: the partner CTA's row maxima (written via DSMEM)

  // every CTA of the cluster must have started before any DSMEM access: arrive now, wait before the first remote store
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  const uint32_t r = cluster_ctarank();
  const int tile = blockIdx.x / CS;
  const int mt = tile / n_jt, jt = tile - mt * n_jt;
  const int tid = threadIdx.x, wi = tid / 32, lane = tid & 31, g = lane >> 2, c = lane & 3;
  if (tid == 0) {
    #pragma unroll
    for (int kb = 0; kb < KB; ++kb) mbar_init(&bar[kb], 1);
    mbar_init(&bar2, 1);
    fence_barrier_init();
    prefetch_tmap(&tm_gate); prefetch_tmap(&tm_up); prefetch_tmap(&tm_b1); prefetch_tmap(&tm_b1u); prefetch_tmap(&tm_b2);
    #pragma unroll
    for (int kb = 0; kb < KB; ++kb) {
      mbar_expect_tx(&bar[kb], 2 * A_KB + 2 * BS_KB);
      tma_load_3d(sG + kb * A_KB, &tm_gate, &bar[kb], kb * 64, jt * J, mt * T);
      tma_load_3d(sU + kb * A_KB, &tm_up, &bar[kb], kb * 64, jt * J, mt * T);
      tma_load_2d(sB1 + kb * BS_KB, &tm_b1, &bar[kb], kb * 64, (int)r * N);
      tma_load_2d(sB1u + kb * BS_KB, &tm_b1u, &bar[kb], kb * 64, (int)r * N);
    }
    if constexpr (!ALIAS) {
      mbar_expect_tx(&bar2, BSL);
      #pragma unroll
      for (int kb = 0; kb < KB; ++kb) tma_load_2d(sB2 + kb * BS_KB, &tm_b2, &bar2, kb * 64, (int)r * N);
    }
  }
  __syncthreads();

  float accG[NACC], accU[NACC];
  const uint32_t ga = smem_u32(sG), ua = smem_u32(sU), b1a = smem_u32(sB1), b1ua = smem_u32(sB1u), b2a = smem_u32(sB2),
                 ha = smem_u32(sH);
  #pragma unroll
  for (int kb = 0; kb < KB; ++kb) {
    mbar_wait(&bar[kb], 0);
    wg_fence();
    #pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const uint64_t db = make_desc(b1a + kb * BS_KB + kk * 32, 1024, 1);
      const uint64_t dbu = make_desc(b1ua + kb * BS_KB + kk * 32, 1024, 1);
      wgmma_ss<N>(accG, make_desc(ga + kb * A_KB + kk * 32, 1024, 1), db, (kb | kk) != 0);
      wgmma_ss<N>(accU, make_desc(ua + kb * A_KB + kk * 32, 1024, 1), dbu, (kb | kk) != 0);
    }
    wg_commit();
  }
  wg_wait<0>();
  fence_acc<N>(accG); fence_acc<N>(accU);
  if constexpr (ALIAS) {
    __syncthreads();                               // every warp's wgmma reads of B1u are complete
    if (tid == 0) {
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      mbar_expect_tx(&bar2, BSL);
      #pragma unroll
      for (int kb = 0; kb < KB; ++kb) tma_load_2d(sB2 + kb * BS_KB, &tm_b2, &bar2, kb * 64, (int)r * N);
    }
  }

  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  // H_r -> every CTA's H: column kc = r N + 8 ii + 2 c (+1) of rows r0 = 16 wi + g, r1 = r0 + 8
  const int r0 = 16 * wi + g, r1 = r0 + 8;
  #pragma unroll
  for (int ii = 0; ii < N / 8; ++ii) {
    const int kc = (int)r * N + 8 * ii, kb = kc / 64, ch = (kc % 64) / 8, idx = 4 * ii;
    const uint32_t v0 = pack_bf16(silu_f(accG[idx]) * accU[idx], silu_f(accG[idx + 1]) * accU[idx + 1]);
    const uint32_t v1 = pack_bf16(silu_f(accG[idx + 2]) * accU[idx + 2], silu_f(accG[idx + 3]) * accU[idx + 3]);
    const uint32_t o0 = ha + kb * A_KB + r0 * 128 + ((ch ^ (r0 & 7)) << 4) + 4 * c;
    const uint32_t o1 = ha + kb * A_KB + r1 * 128 + ((ch ^ (r1 & 7)) << 4) + 4 * c;
    #pragma unroll
    for (int d = 0; d < CS; ++d) {
      uint32_t a0, a1;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(a0) : "r"(o0), "r"(d));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(a1) : "r"(o1), "r"(d));
      asm volatile("st.shared::cluster.u32 [%0], %1;" :: "r"(a0), "r"(v0) : "memory");
      asm volatile("st.shared::cluster.u32 [%0], %1;" :: "r"(a1), "r"(v1) : "memory");
    }
  }
  cluster_sync_all();
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  mbar_wait(&bar2, 0);

  float accY[NACC];
  wg_fence();
  #pragma unroll
  for (int ks = 0; ks < B / 16; ++ks) {
    const int kb = ks / 4, kk = ks % 4;
    wgmma_ss<N>(accY, make_desc(ha + kb * A_KB + kk * 32, 1024, 1), make_desc(b2a + kb * BS_KB + kk * 32, 1024, 1),
                ks > 0);
  }
  wg_commit();
  wg_wait<0>();
  fence_acc<N>(accY);

  // logical column L = r N + 8 ii + 2 c + e -> physical 64 (L / 64) + 16 c + 2 ((L % 64) / 8) + e: per 64-column
  // block q of this CTA's N columns, 16 contiguous bytes per thread
  float am[2];
  #pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int ro = 2 * half;
    float a = 0.0f;
    #pragma unroll
    for (int ii = 0; ii < N / 8; ++ii) a = amax2(a, accY[4 * ii + ro], accY[4 * ii + ro + 1]);
    am[half] = group_max<1>(a);
  }
  if constexpr (CS == 4) {
    // row lr's partial maximum -> sPart[lr] of the partner rank r ^ 1 (rows 16 wi + g, + 8 are 0 .. 63)
    if (c == 0) {
      st_cluster_f32(&sPart[16 * wi + g], r ^ 1u, am[0]);
      st_cluster_f32(&sPart[16 * wi + g + 8], r ^ 1u, am[1]);
    }
    cluster_sync_all();                            // the partner's maxima have landed; no DSMEM access after this
    am[0] = fmaxf(am[0], sPart[16 * wi + g]);
    am[1] = fmaxf(am[1], sPart[16 * wi + g + 8]);
  }
  #pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int lr = 16 * wi + g + 8 * half;
    const int t = lr / J, jj = lr - t * J;
    const int m = mt * T + t, j = jt * J + jj;
    const float inv = group_inv(am[half]);
    if (m < M && j < nb) {
      uint8_t* rowp = out + (size_t)m * n + (size_t)j * B + (size_t)r * N;
      const int ro = 2 * half;
      #pragma unroll
      for (int q = 0; q < N / 64; ++q) {
        uint32_t wv[4];
        #pragma unroll
        for (int jw = 0; jw < 4; ++jw) {
          const int i0 = 8 * q + 2 * jw;
          wv[jw] = fp8x4(accY[4 * i0 + ro] * inv, accY[4 * i0 + ro + 1] * inv,
                         accY[4 * (i0 + 1) + ro] * inv, accY[4 * (i0 + 1) + ro + 1] * inv);
        }
        st_global_v4(rowp + 64 * q + 16 * c, wv[0], wv[1], wv[2], wv[3]);
      }
      const int k = (int)r * N / 128;              // this CTA's group within the block
      if (c == 0 && ((int)r * N) % 128 == 0) st_scale(hs, 2 * j + k, ld, m, hs_lim, group_scale(am[half]));
    }
  }
}

}  // namespace bfb

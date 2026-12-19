// blockhaar_b, kernel SC (b = 64, 128; decode): one 64-row tile (T tokens x J blocks) per cluster of CS CTAs, the
// N dimension split across the cluster, so a tile's three GEMMs run on CS SMs instead of one (at small M kernel S has
// only 2-24 tiles, and one tile's tensor work on one SM is the kernel time). CTA r of the cluster (one warpgroup):
//   TMA: gate, up of the tile (64 x b each), B1^T rows [r N, r N + N), B2perm^T rows [r N, r N + N)   (N = b / CS)
//   G_r = gate @ B1[:, cols_r], U_r = up @ B1[:, cols_r]                (wgmma m64nN, A and B in shared memory)
//   H_r = bf16(silu(G_r) * U_r) -> written into the H buffer of every CTA of the cluster (DSMEM, K-major 128B-swizzled,
//          the wgmma A layout)
//   barrier.cluster (arrive.release / wait.acquire): all H slices are in every CTA; afterwards no CTA touches another's
//          shared memory, so a CTA may exit at any time after it
//   Y_r = H @ B2perm[:, cols_r] -> h8 = e4m3(sat(Y_r / s))            (column permutation of kernel S)
namespace bhb {

template <int B, int CS>
__global__ void __cluster_dims__(CS, 1, 1) __launch_bounds__(128, 1) sc_kernel(
    const __grid_constant__ CUtensorMap tm_gate, const __grid_constant__ CUtensorMap tm_up,
    const __grid_constant__ CUtensorMap tm_b1, const __grid_constant__ CUtensorMap tm_b2,
    uint8_t* __restrict__ out, const float* __restrict__ s_ptr, int M, int n, int nb, int T, int J, int n_jt)
{
  static_assert(B == 64 || B == 128, "sc_kernel: b = 64 or 128");
  constexpr int N = B / CS, NACC = N / 2, KB = B / 64;
  static_assert(N == 32 || N == 64, "sc_kernel: N = 32 or 64");
  constexpr int A_TILE = 64 * B * 2, BSL = N * B * 2, HBUF = 64 * B * 2;
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  uint8_t* sG = smem;                              // KB blocks of [64 rows][128 B]
  uint8_t* sU = sG + A_TILE;
  uint8_t* sB1 = sU + A_TILE;                      // KB blocks of [N rows][128 B]
  uint8_t* sB2 = sB1 + BSL;
  uint8_t* sH = sB2 + BSL;                         // KB blocks of [64 rows][128 B]
  __shared__ __align__(8) uint64_t bar;

  // every CTA of the cluster must have started before any DSMEM access: arrive now, wait before the first remote store
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  const uint32_t r = cluster_ctarank();
  const int tile = blockIdx.x / CS;
  const int mt = tile / n_jt, jt = tile - mt * n_jt;
  const int tid = threadIdx.x, wi = tid / 32, lane = tid & 31, g = lane >> 2, c = lane & 3;
  if (tid == 0) {
    mbar_init(&bar, 1);
    fence_barrier_init();
    prefetch_tmap(&tm_gate); prefetch_tmap(&tm_up); prefetch_tmap(&tm_b1); prefetch_tmap(&tm_b2);
    mbar_expect_tx(&bar, 2 * A_TILE + 2 * BSL);
    #pragma unroll
    for (int kb = 0; kb < KB; ++kb) {
      tma_load_3d(sG + kb * 8192, &tm_gate, &bar, kb * 64, jt * J, mt * T);
      tma_load_3d(sU + kb * 8192, &tm_up, &bar, kb * 64, jt * J, mt * T);
      tma_load_2d(sB1 + kb * N * 128, &tm_b1, &bar, kb * 64, (int)r * N);
      tma_load_2d(sB2 + kb * N * 128, &tm_b2, &bar, kb * 64, (int)r * N);
    }
  }
  const float inv_s = 1.0f / __ldg(s_ptr);
  __syncthreads();
  mbar_wait(&bar, 0);

  float accG[NACC], accU[NACC];
  const uint32_t ga = smem_u32(sG), ua = smem_u32(sU), b1a = smem_u32(sB1), b2a = smem_u32(sB2), ha = smem_u32(sH);
  wg_fence();
  #pragma unroll
  for (int ks = 0; ks < B / 16; ++ks) {
    const int kb = ks / 4, kk = ks % 4;
    const uint64_t db = make_desc(b1a + kb * N * 128 + kk * 32, 1024, 1);
    wgmma_ss<N>(accG, make_desc(ga + kb * 8192 + kk * 32, 1024, 1), db, ks > 0);
    wgmma_ss<N>(accU, make_desc(ua + kb * 8192 + kk * 32, 1024, 1), db, ks > 0);
  }
  wg_commit();
  wg_wait<0>();
  fence_acc<N>(accG); fence_acc<N>(accU);

  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  // H_r -> every CTA's H: column kc = r N + 8 ii + 2 c (+1) of rows r0 = 16 wi + g, r1 = r0 + 8
  const int r0 = 16 * wi + g, r1 = r0 + 8;
  #pragma unroll
  for (int ii = 0; ii < N / 8; ++ii) {
    const int kc = (int)r * N + 8 * ii, kb = kc / 64, ch = (kc % 64) / 8, idx = 4 * ii;
    const uint32_t v0 = pack_bf16(silu_f(accG[idx]) * accU[idx], silu_f(accG[idx + 1]) * accU[idx + 1]);
    const uint32_t v1 = pack_bf16(silu_f(accG[idx + 2]) * accU[idx + 2], silu_f(accG[idx + 3]) * accU[idx + 3]);
    const uint32_t o0 = ha + kb * 8192 + r0 * 128 + ((ch ^ (r0 & 7)) << 4) + 4 * c;
    const uint32_t o1 = ha + kb * 8192 + r1 * 128 + ((ch ^ (r1 & 7)) << 4) + 4 * c;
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

  float accY[NACC];
  wg_fence();
  #pragma unroll
  for (int ks = 0; ks < B / 16; ++ks) {
    const int kb = ks / 4, kk = ks % 4;
    wgmma_ss<N>(accY, make_desc(ha + kb * 8192 + kk * 32, 1024, 1), make_desc(b2a + kb * N * 128 + kk * 32, 1024, 1),
                ks > 0);
  }
  wg_commit();
  wg_wait<0>();
  fence_acc<N>(accY);

  // logical column L = r N + 8 ii + 2 c + e -> physical 64 (L / 64) + 16 c + 2 ((L % 64) / 8) + e
  //   N = 64: 64 r + 16 c + 2 ii + e (16 bytes per thread); N = 32: 64 (r / 2) + 16 c + 8 (r % 2) + 2 ii + e (8 bytes)
  #pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int lr = 16 * wi + g + 8 * half;
    const int t = lr / J, jj = lr - t * J;
    const int m = mt * T + t, j = jt * J + jj;
    if (m < M && j < nb) {
      uint8_t* rowp = out + (size_t)m * n + (size_t)j * B;
      const int ro = 2 * half;
      if constexpr (N == 64) {
        uint32_t wv[4];
        #pragma unroll
        for (int jw = 0; jw < 4; ++jw) {
          const int i0 = 2 * jw;
          wv[jw] = fp8x4(accY[4 * i0 + ro] * inv_s, accY[4 * i0 + ro + 1] * inv_s,
                         accY[4 * (i0 + 1) + ro] * inv_s, accY[4 * (i0 + 1) + ro + 1] * inv_s);
        }
        st_global_v4(rowp + 64 * r + 16 * c, wv[0], wv[1], wv[2], wv[3]);
      } else {
        const uint32_t w0 = fp8x4(accY[0 + ro] * inv_s, accY[1 + ro] * inv_s, accY[4 + ro] * inv_s, accY[5 + ro] * inv_s);
        const uint32_t w1 = fp8x4(accY[8 + ro] * inv_s, accY[9 + ro] * inv_s, accY[12 + ro] * inv_s, accY[13 + ro] * inv_s);
        st_global_v2(rowp + 64 * (r / 2) + 16 * c + 8 * (r % 2), w0, w1);
      }
    }
  }
}

}  // namespace bhb

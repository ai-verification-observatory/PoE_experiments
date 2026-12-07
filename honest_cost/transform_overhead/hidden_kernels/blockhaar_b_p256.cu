// blockhaar_b, kernel P (b = 256): a 3-CTA cluster pipeline, nothing but gate/up streamed from memory.
//   ranks 0, 1 ("G-CTAs"): B1^T resident (128 KB), gate / up K-blocks through a TMA ring; per 64-row tile
//                          G = gate @ B1 -> S = bf16(silu(G)); U = up @ B1 -> H = bf16(S * U)  (m64n256k16, A in smem)
//                          H (64 x 256 BF16, 32 KB) is written straight into the Y-CTA's shared memory (DSMEM).
//   rank 2   ("Y-CTA"):    B2perm^T resident (128 KB) + 3 H slots; Y = H @ B2perm (m64n256k16) -> FP8 stores.
// The cluster's tiles t = 0, 1, 2, ... (global tile cid + t * ncl) go to G-CTA t % 2 and H slot t % 3. Each CTA runs
// two consumer warpgroups in ordered ping-pong (named barriers 1, 2), warpgroup 2 is the producer.
namespace bhb {

__device__ __forceinline__ uint32_t mapa_u32(uint32_t local, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(local), "r"(rank));
  return r;
}
__device__ __forceinline__ void st_cluster_u32(uint32_t addr, uint32_t v) {
  asm volatile("st.shared::cluster.u32 [%0], %1;" :: "r"(addr), "r"(v) : "memory");
}
__device__ __forceinline__ void mbar_arrive_remote(uint32_t raddr) {
  asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" :: "r"(raddr) : "memory");
}
__device__ __forceinline__ void fence_proxy_async_cluster() {
  asm volatile("fence.proxy.async.shared::cluster;" ::: "memory");
}
__device__ __forceinline__ void fence_proxy_async_cta() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

template <int SA>
__global__ void __cluster_dims__(3, 1, 1) __launch_bounds__(384, 1) p256_kernel(
    const __grid_constant__ CUtensorMap tm_gate, const __grid_constant__ CUtensorMap tm_up,
    const __grid_constant__ CUtensorMap tm_b1, const __grid_constant__ CUtensorMap tm_b2,
    uint8_t* __restrict__ out, const float* __restrict__ s_ptr,
    int M, int n, int nb, int T, int J, int n_jt, int num_tiles)
{
  constexpr int B = 256, BMAT = B * B * 2, SLOT = 16384, HSLOT = 32768, SH = 3;
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  uint8_t* sB = smem;                              // B1^T (G-CTAs) or B2perm^T (Y-CTA)
  uint8_t* sR = smem + BMAT;                       // G: A ring [SA][16 KB]; Y: H slots [SH][32 KB]
  __shared__ __align__(8) uint64_t full_bar[SA], empty_bar[SA], hfull[SH], hempty[SH], b_bar;

  const uint32_t rank = cluster_ctarank();
  const int cid = blockIdx.x / 3, ncl = gridDim.x / 3;
  const int cnt = cid < num_tiles ? (num_tiles - cid + ncl - 1) / ncl : 0;   // the cluster's tiles
  const int warp = threadIdx.x / 32, lane = threadIdx.x & 31, wg = warp / 4;

  if (threadIdx.x == 0) {
    for (int s = 0; s < SA; ++s) { mbar_init(&full_bar[s], 1); mbar_init(&empty_bar[s], 4); }
    for (int s = 0; s < SH; ++s) { mbar_init(&hfull[s], 128); mbar_init(&hempty[s], 1); }
    mbar_init(&b_bar, 1);
    fence_barrier_init();
  }
  cluster_sync_all();

  if (wg == 2) {                                   // producer warpgroup
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
    if (threadIdx.x == 256) {
      prefetch_tmap(&tm_b1); prefetch_tmap(&tm_b2); prefetch_tmap(&tm_gate); prefetch_tmap(&tm_up);
      mbar_expect_tx(&b_bar, BMAT);
      #pragma unroll
      for (int kb = 0; kb < 4; ++kb) tma_load_2d(sB + kb * 256 * 128, rank == 2 ? &tm_b2 : &tm_b1, &b_bar, kb * 64, 0);
      if (rank < 2) {
        int it = 0;
        for (int t = (int)rank; t < cnt; t += 2) {
          const int tile = cid + t * ncl;
          const int mt = tile / n_jt, jt = tile - mt * n_jt;
          const int m0 = mt * T, j0 = jt * J;
          #pragma unroll 1
          for (int q = 0; q < 4; ++q, ++it) {      // q = 0, 1: gate K-blocks 2q, 2q+1; q = 2, 3: up
            const int s = it % SA, k = it / SA;
            if (k > 0) mbar_wait(&empty_bar[s], (k - 1) & 1);
            uint8_t* st = sR + s * SLOT;
            mbar_expect_tx(&full_bar[s], SLOT);
            const CUtensorMap* tm = q < 2 ? &tm_gate : &tm_up;
            const int kb = 2 * (q & 1);
            tma_load_3d(st, tm, &full_bar[s], kb * 64, j0, m0);
            tma_load_3d(st + 8192, tm, &full_bar[s], (kb + 1) * 64, j0, m0);
          }
        }
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 240;\n" ::: "memory");
  const int cw = wg;                               // consumer warpgroup 0 / 1
  const int wi = warp & 3, g = lane >> 2, c = lane & 3;
  const uint32_t ba = smem_u32(sB), ra = smem_u32(sR);
  mbar_wait(&b_bar, 0);

  if (rank < 2) {
    // ---------------- G-CTA ----------------
    // local tiles j = 0, 1, ... are cluster tiles t = rank + 2 j; warpgroup cw takes j = cw, cw + 2, ...
    const int jcnt = cnt > (int)rank ? (cnt - (int)rank + 1) / 2 : 0;
    for (int j = cw; j < jcnt; j += 2) {
      const int t = (int)rank + 2 * j;
      if (j > 0) nbar_sync(cw == 0 ? 2 : 1, 256);
      uint32_t hf[16][4];
      #pragma unroll
      for (int pass = 0; pass < 2; ++pass) {       // 0: gate, 1: up
        float acc[128];
        int prev_s = 0;
        #pragma unroll
        for (int qq = 0; qq < 2; ++qq) {
          const int it = 4 * j + 2 * pass + qq;
          const int s = it % SA, k = it / SA;
          mbar_wait(&full_bar[s], k & 1);
          const uint32_t st = ra + s * SLOT;
          wg_fence();
          #pragma unroll
          for (int kb2 = 0; kb2 < 2; ++kb2) {
            const int kb = 2 * qq + kb2;
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk)
              wgmma_ss<256>(acc, make_desc(st + kb2 * 8192 + kk * 32, 1024, 1),
                            make_desc(ba + kb * 256 * 128 + kk * 32, 1024, 1), (kb | kk) != 0);
          }
          wg_commit();
          if (qq > 0) {
            wg_wait<1>();
            __syncwarp();
            if (lane == 0) mbar_arrive(&empty_bar[prev_s]);
          }
          prev_s = s;
        }
        if (pass == 1 && j + 1 < jcnt) nbar_arrive(cw == 0 ? 1 : 2, 256);
        wg_wait<0>();
        fence_acc<256>(acc);
        __syncwarp();
        if (lane == 0) mbar_arrive(&empty_bar[prev_s]);
        if (pass == 0) {
          #pragma unroll
          for (int ks = 0; ks < 16; ++ks)
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
              const int idx = 8 * ks + 2 * q;
              hf[ks][q] = pack_bf16(silu_f(acc[idx]), silu_f(acc[idx + 1]));
            }
        } else {
          #pragma unroll
          for (int ks = 0; ks < 16; ++ks)
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
              const int idx = 8 * ks + 2 * q;
              const uint32_t sv = hf[ks][q];
              hf[ks][q] = pack_bf16(__uint_as_float(sv << 16) * acc[idx], __uint_as_float(sv & 0xFFFF0000u) * acc[idx + 1]);
            }
        }
      }
      // H -> H slot t % 3 of the Y-CTA, in the 128B-swizzled K-major layout its wgmma reads
      const int hs = t % SH;
      if (t >= SH) {                               // wait until the Y-CTA released tile t - 3 of this slot
        const int first = (t % 6) >= 3 ? (t % 6) : (t % 6) + 6;
        mbar_wait_cluster(&hempty[hs], ((t - first) / 6) & 1);
      }
      const uint32_t hbase = mapa_u32(ra + hs * HSLOT, 2);
      const int row0 = 16 * wi + g, row1 = row0 + 8;
      #pragma unroll
      for (int ks = 0; ks < 16; ++ks) {
        const uint32_t kbo = (ks >> 2) * 8192;
        const int ch0 = 2 * (ks & 3), ch1 = ch0 + 1;
        st_cluster_u32(hbase + kbo + row0 * 128 + ((ch0 ^ (row0 & 7)) << 4) + 4 * c, hf[ks][0]);
        st_cluster_u32(hbase + kbo + row1 * 128 + ((ch0 ^ (row1 & 7)) << 4) + 4 * c, hf[ks][1]);
        st_cluster_u32(hbase + kbo + row0 * 128 + ((ch1 ^ (row0 & 7)) << 4) + 4 * c, hf[ks][2]);
        st_cluster_u32(hbase + kbo + row1 * 128 + ((ch1 ^ (row1 & 7)) << 4) + 4 * c, hf[ks][3]);
      }
      fence_proxy_async_cluster();
      mbar_arrive_remote(mapa_u32(smem_u32(&hfull[hs]), 2));   // every writing thread releases its own stores
    }
  } else {
    // ---------------- Y-CTA ----------------
    const float inv_s = 1.0f / __ldg(s_ptr);
    for (int t = cw; t < cnt; t += 2) {
      if (t > 0) nbar_sync(cw == 0 ? 2 : 1, 256);
      const int hs = t % SH;
      mbar_wait_cluster(&hfull[hs], (t / SH) & 1);
      fence_proxy_async_cta();
      const uint32_t hb = ra + hs * HSLOT;
      float acc[128];
      wg_fence();
      #pragma unroll
      for (int ks = 0; ks < 16; ++ks) {
        const int kb = ks >> 2, kk = ks & 3;
        wgmma_ss<256>(acc, make_desc(hb + kb * 8192 + kk * 32, 1024, 1),
                      make_desc(ba + kb * 256 * 128 + kk * 32, 1024, 1), ks != 0);
      }
      wg_commit();
      if (t + 1 < cnt) nbar_arrive(cw == 0 ? 1 : 2, 256);
      wg_wait<0>();
      fence_acc<256>(acc);
      nbar_sync(3 + cw, 128);                      // all four warps' wgmma reads of slot hs are complete
      // slot hs is free for tile t + 3, produced by G-CTA (t + 3) % 2
      if (t + SH < cnt && threadIdx.x % 128 == 0)
        mbar_arrive_remote(mapa_u32(smem_u32(&hempty[hs]), (t + SH) % 2));

      const int tile = cid + t * ncl;
      const int mt = tile / n_jt, jt = tile - mt * n_jt;
      #pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int lr = 16 * wi + g + 8 * half;
        const int tt = lr / J, jj = lr - tt * J;
        const int m = mt * T + tt, jx = jt * J + jj;
        if (m < M && jx < nb) {
          uint8_t* rowp = out + (size_t)m * n + (size_t)jx * B;
          const int ro = 2 * half;
          #pragma unroll
          for (int q = 0; q < 4; ++q) {
            uint32_t w[4];
            #pragma unroll
            for (int jw = 0; jw < 4; ++jw) {
              const int i0 = 8 * q + 2 * jw;
              w[jw] = fp8x4(acc[4 * i0 + ro] * inv_s, acc[4 * i0 + ro + 1] * inv_s,
                            acc[4 * (i0 + 1) + ro] * inv_s, acc[4 * (i0 + 1) + ro + 1] * inv_s);
            }
            st_global_v4(rowp + 64 * q + 16 * c, w[0], w[1], w[2], w[3]);
          }
        }
      }
    }
  }
}

}  // namespace bhb

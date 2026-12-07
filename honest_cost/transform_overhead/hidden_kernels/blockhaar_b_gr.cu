// blockhaar_b, kernel GR: kernel G (two-pass path) in ping-pong form with the CTA's B column slice resident in shared
// memory. Every CTA owns one column tile nt = blockIdx.x % n_ntiles for its whole life: it loads B[:, nt*BN .. +BN]
// (b x BN BF16, KB = b / 64 k-blocks of [BN][64], 128B swizzle) once, then streams only A (64-row units: gate + up for
// SWIGLU, H for FP8) through a ring. The two consumer warpgroups take alternate units of the CTA (ping-pong, ordered
// by named barriers as in kernel G's PP mode), so one warpgroup's epilogue (SiLU / FP8 conversion and stores) overlaps
// the other's wgmma work; the B tiles are not re-streamed per 64 rows (kernel G PP) and are not shared by lockstepped
// warpgroups (kernel G cooperative, whose epilogue leaves the tensor cores idle).
//   SWIGLU: H = silu(gate @ B1) * (up @ B1)   (BF16 H out, natural column order through the permuted B1)
//   FP8:    h8 = e4m3(sat((H @ B2) / s))
// Units of a CTA: u = blockIdx.x / n_ntiles + i * (gridDim.x / n_ntiles), i = 0, 1, ...; the CTAs of one unit group
// (same blockIdx.x / n_ntiles) run in step, so each A unit is read from HBM once and from L2 n_ntiles - 1 times.
namespace bhb {

template <int BN, bool SWIGLU, int S>
__global__ void __launch_bounds__(384, 1) gr_kernel(
    const __grid_constant__ CUtensorMap tm_a0, const __grid_constant__ CUtensorMap tm_a1,
    const __grid_constant__ CUtensorMap tm_b,
    void* __restrict__ out, const float* __restrict__ s_ptr,
    int M, int nb, int b, int T, int J, int n_jt, int n_units, int n_ntiles)
{
  constexpr int NA = SWIGLU ? 2 : 1;
  constexpr int A_SUB = 64 * 128;                  // 64 rows x 64 K x 2 B
  constexpr int STAGE = NA * A_SUB;
  constexpr int B_KB = BN * 128;                   // one k-block of the resident B slice
  constexpr int NACC = BN / 2;
  constexpr int MAXKB = 16;
  const int KB = b / 64;
  const int R = M * nb;

  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  uint8_t* sB = smem;
  uint8_t* sA = smem + KB * B_KB;
  __shared__ __align__(8) uint64_t full_bar[S], empty_bar[S], b_bar[MAXKB];

  const int nt = blockIdx.x % n_ntiles;
  const int u0 = blockIdx.x / n_ntiles, ustep = gridDim.x / n_ntiles;
  const int cnt = u0 < n_units ? (n_units - u0 + ustep - 1) / ustep : 0;
  if (cnt == 0 || KB > MAXKB) return;              // uniform per CTA: nothing issued yet

  const int wg = threadIdx.x / 128;
  if (threadIdx.x == 0) {
    for (int s = 0; s < S; ++s) { mbar_init(&full_bar[s], 1); mbar_init(&empty_bar[s], 4); }
    for (int kb = 0; kb < KB; ++kb) mbar_init(&b_bar[kb], 1);
    fence_barrier_init();
    prefetch_tmap(&tm_a0); if (SWIGLU) prefetch_tmap(&tm_a1); prefetch_tmap(&tm_b);
  }
  __syncthreads();

  if (wg == 0) {
    if (threadIdx.x == 0) {
      int it = 0;
      for (int i = 0; i < cnt; ++i) {
        const int u = u0 + i * ustep;
        for (int kb = 0; kb < KB; ++kb, ++it) {
          if (i == 0) {                            // B slice k-block kb, just ahead of the first A stage that needs it
            mbar_expect_tx(&b_bar[kb], B_KB);
            tma_load_2d(sB + kb * B_KB, &tm_b, &b_bar[kb], kb * 64, nt * BN);
          }
          const int s = it % S, k = it / S;
          if (k > 0) mbar_wait(&empty_bar[s], (k - 1) & 1);
          uint8_t* st = sA + s * STAGE;
          mbar_expect_tx(&full_bar[s], STAGE);
          if constexpr (SWIGLU) {
            const int mt = u / n_jt, jt = u - mt * n_jt;
            tma_load_3d(st, &tm_a0, &full_bar[s], kb * 64, jt * J, mt * T);
            tma_load_3d(st + A_SUB, &tm_a1, &full_bar[s], kb * 64, jt * J, mt * T);
          } else {
            tma_load_2d(st, &tm_a0, &full_bar[s], kb * 64, u * 64);
          }
        }
      }
    }
    return;
  }

  const int cw = wg - 1;
  const int wi = (threadIdx.x / 32) & 3, lane = threadIdx.x & 31, g = lane >> 2, c = lane & 3;
  const uint32_t sAa = smem_u32(sA), sBa = smem_u32(sB);
  float inv_s = 1.0f;
  if constexpr (!SWIGLU) inv_s = 1.0f / __ldg(s_ptr);

  // ping-pong order (as kernel G PP): a warpgroup starts its mainloop only after the other has issued its previous one
  // (named barriers 1: 0 -> 1, 2: 1 -> 0), so the ring is consumed in the order the producer fills it.
  for (int i = cw; i < cnt; i += 2) {
    const int u = u0 + i * ustep;
    float acc0[NACC], acc1[SWIGLU ? NACC : 2];
    int prev_s = 0;
    int it = i * KB;
    if (i > 0) nbar_sync(cw == 0 ? 2 : 1, 256);
    for (int kb = 0; kb < KB; ++kb, ++it) {
      const int s = it % S, k = it / S;
      if (i < 2) mbar_wait(&b_bar[kb], 0);
      mbar_wait(&full_bar[s], k & 1);
      const uint32_t a0 = sAa + s * STAGE, bb = sBa + kb * B_KB;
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
        if (lane == 0) mbar_arrive(&empty_bar[prev_s]);
      }
      prev_s = s;
    }
    if (i + 1 < cnt) nbar_arrive(cw == 0 ? 1 : 2, 256);
    wg_wait<0>();
    fence_acc<BN>(acc0);
    if constexpr (SWIGLU) fence_acc<BN>(acc1);
    __syncwarp();
    if (lane == 0) mbar_arrive(&empty_bar[prev_s]);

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

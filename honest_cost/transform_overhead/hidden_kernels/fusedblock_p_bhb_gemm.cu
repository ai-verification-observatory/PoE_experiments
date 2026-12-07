// blockhaar_b, kernel G: persistent warp-specialised wgmma GEMM over the b-wide block view, used as two passes for large b:
//   SWIGLU: H = silu(gate @ B1) * (up @ B1)   (A operands from the 3-D gate/up maps, BF16 H out, natural column order)
//   FP8:    h8 = e4m3(sat((H @ B2) / s))       (A operand = H as an [R, b] matrix)
// CTA tile: NWG x 64 rows (one 64-row unit per consumer warpgroup) x BN columns, K loop over b in blocks of 64.
// B operands are stored K-major with columns permuted within each 64-wide block so that each thread's outputs are contiguous.
namespace bhb {

// PP (ping-pong, NWG = 2): the consumer warpgroups take alternate tiles of 64 rows each; the stage ring is filled in
// tile order, so their mainloops follow each other and one's epilogue overlaps the other's wgmma. Otherwise the
// NWG warpgroups share every stage (cooperative, CTA tile NWG x 64 rows).
template <int BN, int NWG, bool SWIGLU, int S, bool PP>
__global__ void __launch_bounds__(128 * (NWG + 1), 1) gemm_kernel(
    const __grid_constant__ CUtensorMap tm_a0, const __grid_constant__ CUtensorMap tm_a1,
    const __grid_constant__ CUtensorMap tm_b,
    void* __restrict__ out, const float* __restrict__ s_ptr,
    int M, int nb, int b, int T, int J, int n_jt, int n_units, int n_ntiles, int num_tiles)
{
  constexpr int NA = SWIGLU ? 2 : 1;
  constexpr int A_SUB = 64 * 128;                  // 64 rows x 64 K x 2 B
  constexpr int AW = PP ? 1 : NWG;                 // row units per stage
  constexpr int A_BYTES = AW * NA * A_SUB;
  constexpr int B_BYTES = BN * 128;
  constexpr int STAGE = A_BYTES + B_BYTES;
  constexpr int NACC = BN / 2;
  const int KB = b / 64;
  const int R = M * nb;

  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  __shared__ __align__(8) uint64_t full_bar[S], empty_bar[S];

  const int wg = threadIdx.x / 128;
  if (threadIdx.x == 0) {
    for (int s = 0; s < S; ++s) { mbar_init(&full_bar[s], 1); mbar_init(&empty_bar[s], AW * 4); }
    fence_barrier_init();
    prefetch_tmap(&tm_a0); if (SWIGLU) prefetch_tmap(&tm_a1); prefetch_tmap(&tm_b);
  }
  __syncthreads();

  if (wg == 0) {
    if (threadIdx.x == 0) {
      // fusedblock_p change: the B tiles (constant factors) of the first S stages are issued before the
      // programmatic-dependent-launch wait; A (gu or H, written by the previous kernel) only after it. Only this thread
      // reads data of the previous kernel (through TMA), so only it waits.
      int npro = 0;
      for (; npro < S; ++npro) {
        const int tile = (int)blockIdx.x + (npro / KB) * (int)gridDim.x;
        if (tile >= num_tiles) break;
        const int kb = npro % KB, nt = tile - (tile / n_ntiles) * n_ntiles;
        mbar_expect_tx(&full_bar[npro], STAGE);
        tma_load_2d(smem + npro * STAGE + A_BYTES, &tm_b, &full_bar[npro], kb * 64, nt * BN);
      }
      FBP_PDL_WAIT();
      int it = 0;
      for (int tile = blockIdx.x; tile < num_tiles; tile += gridDim.x) {
        const int up = tile / n_ntiles, nt = tile - up * n_ntiles;
        for (int kb = 0; kb < KB; ++kb, ++it) {
          const int s = it % S, k = it / S;
          if (k > 0) mbar_wait(&empty_bar[s], (k - 1) & 1);
          uint8_t* st = smem + s * STAGE;
          if (it >= npro) mbar_expect_tx(&full_bar[s], STAGE);
          #pragma unroll
          for (int w = 0; w < AW; ++w) {
            const int u = up * AW + w;
            if constexpr (SWIGLU) {
              const int mt = u / n_jt, jt = u - mt * n_jt;
              tma_load_3d(st + (w * 2) * A_SUB, &tm_a0, &full_bar[s], kb * 64, jt * J, mt * T);
              tma_load_3d(st + (w * 2 + 1) * A_SUB, &tm_a1, &full_bar[s], kb * 64, jt * J, mt * T);
            } else {
              tma_load_2d(st + w * A_SUB, &tm_a0, &full_bar[s], kb * 64, u * 64);
            }
          }
          if (it >= npro) tma_load_2d(st + A_BYTES, &tm_b, &full_bar[s], kb * 64, nt * BN);
        }
      }
    }
    return;
  }

  const int cw = wg - 1;
  const int wi = (threadIdx.x / 32) & 3, lane = threadIdx.x & 31, g = lane >> 2, c = lane & 3;
  const uint32_t sbase = smem_u32(smem);
  float inv_s = 1.0f;
  if constexpr (!SWIGLU) inv_s = 1.0f / __ldg(s_ptr);

  // PP: a warpgroup starts its mainloop only after the other one has issued its previous mainloop (named barriers 1:
  // 0 -> 1, 2: 1 -> 0). Besides ordering the tensor work, this keeps every full-barrier wait at most one phase ahead.
  const int cnt = (num_tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
  for (int i = PP ? cw : 0;; i += PP ? 2 : 1) {
    const int tile = blockIdx.x + i * gridDim.x;
    if (tile >= num_tiles) break;
    const int up = tile / n_ntiles, nt = tile - up * n_ntiles;
    const int u = PP ? up : up * NWG + cw;
    float acc0[NACC], acc1[SWIGLU ? NACC : 2];
    int prev_s = 0;
    int it = i * KB;
    if (PP && i > 0) nbar_sync(cw == 0 ? 2 : 1, 256);
    for (int kb = 0; kb < KB; ++kb, ++it) {
      const int s = it % S, k = it / S;
      mbar_wait(&full_bar[s], k & 1);
      const uint32_t st = sbase + s * STAGE;
      const uint32_t a0 = st + (PP ? 0 : cw) * NA * A_SUB, bb = st + A_BYTES;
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
    if (PP && i + 1 < cnt) nbar_arrive(cw == 0 ? 1 : 2, 256);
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

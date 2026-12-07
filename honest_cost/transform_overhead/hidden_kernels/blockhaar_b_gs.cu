// blockhaar_b, kernel GS: pass A of the two-pass path (b = 512, 1024) with gate and up split across the two consumer
// warpgroups. Tile = 64 rows (T tokens x J blocks) x 256 output columns of B1. Per K-block stage: gate (8 KB), up
// (8 KB), B1perm^T slice (256 x 64, 32 KB). Warpgroup 1 accumulates G = gate @ B1[:, tile] (m64n256k16, 128 FP32
// registers), warpgroup 2 accumulates U = up @ B1[:, tile]. After the K loop warpgroup 1 writes S = bf16(silu(G)) into
// a 32 KB exchange buffer X (word-major, [64 words][128 threads], conflict-free) and starts the next tile; warpgroup 2
// reads S, forms H = bf16(S * U) and stores it (natural order via the column permutation of B1perm, as kernel G).
// Compared with kernel G (cooperative, 128 rows x 128 columns per tile, gate and up both in each warpgroup), gate and
// up are read from L2 half as often (b / 256 instead of b / 128 times) and the SiLU epilogue of one warpgroup overlaps
// the other's tensor work. Named barriers: 1 = X full (wg 1 -> 2), 2 = X free (wg 2 -> 1).
namespace bhb {

template <int S>
__global__ void __launch_bounds__(384, 1) gs_kernel(
    const __grid_constant__ CUtensorMap tm_gate, const __grid_constant__ CUtensorMap tm_up,
    const __grid_constant__ CUtensorMap tm_b,                // B1perm^T, box {64, 256}
    __nv_bfloat16* __restrict__ out, int M, int nb, int b, int T, int J, int n_jt, int n_ntiles, int num_tiles)
{
  constexpr int A_SUB = 64 * 128;                  // 64 rows x 64 K x 2 B
  constexpr int B_BYTES = 256 * 128;               // 256 rows (output columns) x 64 K x 2 B
  constexpr int STAGE = 2 * A_SUB + B_BYTES;       // 48 KB
  constexpr int XW = 64;                           // exchange words per thread
  const int KB = b / 64;

  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  uint32_t* X = (uint32_t*)(smem + S * STAGE);     // [XW][128]
  __shared__ __align__(8) uint64_t full_bar[S], empty_bar[S];

  const int wg = threadIdx.x / 128;
  if (threadIdx.x == 0) {
    for (int s = 0; s < S; ++s) { mbar_init(&full_bar[s], 1); mbar_init(&empty_bar[s], 8); }
    fence_barrier_init();
    prefetch_tmap(&tm_gate); prefetch_tmap(&tm_up); prefetch_tmap(&tm_b);
  }
  __syncthreads();

  if (wg == 0) {
    if (threadIdx.x == 0) {
      int it = 0;
      for (int tile = blockIdx.x; tile < num_tiles; tile += gridDim.x) {
        const int u = tile / n_ntiles, nt = tile - u * n_ntiles;
        const int mt = u / n_jt, jt = u - mt * n_jt;
        for (int kb = 0; kb < KB; ++kb, ++it) {
          const int s = it % S, k = it / S;
          if (k > 0) mbar_wait(&empty_bar[s], (k - 1) & 1);
          uint8_t* st = smem + s * STAGE;
          mbar_expect_tx(&full_bar[s], STAGE);
          tma_load_3d(st, &tm_gate, &full_bar[s], kb * 64, jt * J, mt * T);
          tma_load_3d(st + A_SUB, &tm_up, &full_bar[s], kb * 64, jt * J, mt * T);
          tma_load_2d(st + 2 * A_SUB, &tm_b, &full_bar[s], kb * 64, nt * 256);
        }
      }
    }
    return;
  }

  const int cw = wg - 1;                           // 0: gate, 1: up
  const int tid = threadIdx.x & 127;
  const int wi = tid / 32, lane = tid & 31, g = lane >> 2, c = lane & 3;
  const uint32_t sbase = smem_u32(smem);
  const int cnt = (num_tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;

  int it = 0;
  for (int i = 0; i < cnt; ++i) {
    const int tile = blockIdx.x + i * gridDim.x;
    const int u = tile / n_ntiles, nt = tile - u * n_ntiles;
    float acc[128];
    int prev_s = 0;
    for (int kb = 0; kb < KB; ++kb, ++it) {
      const int s = it % S, k = it / S;
      mbar_wait(&full_bar[s], k & 1);
      const uint32_t st = sbase + s * STAGE;
      const uint32_t a0 = st + cw * A_SUB, bb = st + 2 * A_SUB;
      wg_fence();
      #pragma unroll
      for (int ks = 0; ks < 4; ++ks)
        wgmma_ss<256>(acc, make_desc(a0 + ks * 32, 1024, 1), make_desc(bb + ks * 32, 1024, 1), (kb | ks) != 0);
      wg_commit();
      if (kb > 0) {
        wg_wait<1>();
        __syncwarp();
        if (lane == 0) mbar_arrive(&empty_bar[prev_s]);
      }
      prev_s = s;
    }
    wg_wait<0>();
    fence_acc<256>(acc);
    __syncwarp();
    if (lane == 0) mbar_arrive(&empty_bar[prev_s]);

    if (cw == 0) {
      // S = bf16(silu(G)) -> X; word w = 2 i + half holds columns 8 i + 2 c (+1) of row 16 wi + g + 8 half
      if (i > 0) nbar_sync(2, 256);                // warpgroup 2 has read the previous tile's X
      #pragma unroll
      for (int ii = 0; ii < 32; ++ii)
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
          const int idx = 4 * ii + 2 * half;
          X[(2 * ii + half) * 128 + tid] = pack_bf16(silu_f(acc[idx]), silu_f(acc[idx + 1]));
        }
      nbar_arrive(1, 256);
    } else {
      nbar_sync(1, 256);
      const int mt = u / n_jt, jt = u - mt * n_jt;
      #pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int lr = 16 * wi + g + 8 * half;
        const int t = lr / J, jj = lr - t * J;
        const int m = mt * T + t, j = jt * J + jj;
        const bool ok = m < M && j < nb;
        uint8_t* rowp = (uint8_t*)out + ((size_t)m * nb + j) * (size_t)b * 2 + (size_t)nt * 512;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          uint32_t w[8];
          #pragma unroll
          for (int tt = 0; tt < 8; ++tt) {
            const int ii = 8 * q + tt, idx = 4 * ii + 2 * half;
            const uint32_t sv = X[(2 * ii + half) * 128 + tid];
            w[tt] = pack_bf16(__uint_as_float(sv << 16) * acc[idx], __uint_as_float(sv & 0xFFFF0000u) * acc[idx + 1]);
          }
          if (ok) {
            st_global_v4(rowp + 128 * q + 32 * c, w[0], w[1], w[2], w[3]);
            st_global_v4(rowp + 128 * q + 32 * c + 16, w[4], w[5], w[6], w[7]);
          }
        }
      }
      if (i + 1 < cnt) nbar_arrive(2, 256);
    }
  }
}

}  // namespace bhb

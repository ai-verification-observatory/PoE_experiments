// bfp8_blockhaar_b, kernel GT (blockhaar_b's plus a PDL trigger: it writes the BF16 H scratch, no output stage): pass A of the two-pass path (b = 512, 1024) in transposed form, H^T = B1^T [gate | up]^T.
// CTA tile: 128 output columns j of B1 (warpgroup w: j = 64 w .. 64 w + 63) x 128 GEMM rows x (T tokens x J blocks).
// Per K-block stage (48 KB): gate rows (128 x 64 K, 16 KB) and up rows (16 KB) back to back, which together form the
// 256-row K-major B operand of one wgmma m64n256k16, and the B1^T slice (128 j x 64 K, 16 KB), the A operand.
// So every wgmma has N = 256 (kernel G: two m64n128 per K step), and the B1 slice is read once per stage per
// warpgroup instead of twice. Accumulator column x < 128 is gate row x, x + 128 the up row x of the same GEMM row, held
// by the same thread: H(x, j) = bf16(silu(G) * U) is thread-local. The H^T fragments are written transposed
// (stmatrix .trans) into a 128B-swizzled [128 x][64 j] staging buffer per warpgroup and stored with one TMA store per
// warpgroup (3-D map over H as [M][nb][b], box {64, J, T}; rows outside M x nb are clipped by the TMA unit).
namespace bfb {

__device__ __forceinline__ void stmatrix_x4_trans(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
               :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
__device__ __forceinline__ void tma_store_3d(const CUtensorMap* m, uint32_t src, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];"
               :: "l"((uint64_t)m), "r"(src), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
__device__ __forceinline__ void bulk_commit() { asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }
__device__ __forceinline__ void bulk_wait_read0() { asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory"); }
__device__ __forceinline__ void bulk_wait0() { asm volatile("cp.async.bulk.wait_group 0;" ::: "memory"); }
__device__ __forceinline__ void fence_proxy_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }

template <int S>
__global__ void __launch_bounds__(384, 1) gt_kernel(
    const __grid_constant__ CUtensorMap tm_gate, const __grid_constant__ CUtensorMap tm_up,
    const __grid_constant__ CUtensorMap tm_b1t,              // B1^T (natural order), box {64, 128}
    const __grid_constant__ CUtensorMap tm_h,                // H as [M][nb][b], box {64, J, T}, store
    int b, int T, int J, int n_jt, int n_ntiles, int num_tiles)
{
  constexpr int A_SUB = 128 * 128;                 // 128 rows x 64 K x 2 B
  constexpr int STAGE = 2 * A_SUB + 128 * 128;     // gate | up | B1^T slice
  constexpr int XBUF = 128 * 128;                  // staging: 128 x (rows) x 64 j x 2 B per warpgroup
  const int KB = b / 64;

  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  uint8_t* sX = smem + S * STAGE;                  // [2][XBUF]
  __shared__ __align__(8) uint64_t full_bar[S], empty_bar[S];

  const int wg = threadIdx.x / 128;
  pdl_trigger();                                   // let pass B's CTAs be scheduled (they wait for this grid)
  if (threadIdx.x == 0) {
    for (int s = 0; s < S; ++s) { mbar_init(&full_bar[s], 1); mbar_init(&empty_bar[s], 8); }
    fence_barrier_init();
    prefetch_tmap(&tm_gate); prefetch_tmap(&tm_up); prefetch_tmap(&tm_b1t); prefetch_tmap(&tm_h);
  }
  __syncthreads();

  if (wg == 0) {
    if (threadIdx.x == 0) {
      int it = 0;
      for (int tile = blockIdx.x; tile < num_tiles; tile += gridDim.x) {
        const int unit = tile / n_ntiles, nt = tile - unit * n_ntiles;
        const int mt = unit / n_jt, jt = unit - mt * n_jt;
        for (int kb = 0; kb < KB; ++kb, ++it) {
          const int s = it % S, k = it / S;
          if (k > 0) mbar_wait(&empty_bar[s], (k - 1) & 1);
          uint8_t* st = smem + s * STAGE;
          mbar_expect_tx(&full_bar[s], STAGE);
          tma_load_3d(st, &tm_gate, &full_bar[s], kb * 64, jt * J, mt * T);
          tma_load_3d(st + A_SUB, &tm_up, &full_bar[s], kb * 64, jt * J, mt * T);
          tma_load_2d(st + 2 * A_SUB, &tm_b1t, &full_bar[s], kb * 64, nt * 128);
        }
      }
    }
    return;
  }

  const int cw = wg - 1;
  const int wi = (threadIdx.x / 32) & 3, lane = threadIdx.x & 31, c = lane & 3;
  const bool leader = (threadIdx.x & 127) == 0;
  const uint32_t sbase = smem_u32(smem);
  const uint32_t xb = smem_u32(sX) + cw * XBUF;
  // stmatrix row address of this lane: matrix q = lane / 8 (q >> 1: second x group, q & 1: second j half), row lane % 8
  const int q = lane >> 3, rr = lane & 7;
  const int jc = 2 * wi + (q & 1);                 // 16-byte chunk (8 j values) within the warpgroup's 64 columns

  int it = 0;
  for (int tile = blockIdx.x; tile < num_tiles; tile += gridDim.x) {
    const int unit = tile / n_ntiles, nt = tile - unit * n_ntiles;
    const int mt = unit / n_jt, jt = unit - mt * n_jt;
    float acc[128];
    int prev_s = 0;
    for (int kb = 0; kb < KB; ++kb, ++it) {
      const int s = it % S, k = it / S;
      mbar_wait(&full_bar[s], k & 1);
      const uint32_t st = sbase + s * STAGE;
      const uint32_t ad = st + 2 * A_SUB + cw * 8192;
      wg_fence();
      #pragma unroll
      for (int ks = 0; ks < 4; ++ks)
        wgmma_ss<256>(acc, make_desc(ad + ks * 32, 1024, 1), make_desc(st + ks * 32, 1024, 1), (kb | ks) != 0);
      wg_commit();
      if (kb > 0) {
        wg_wait<1>();
        __syncwarp();
        if ((lane) == 0) mbar_arrive(&empty_bar[prev_s]);
      }
      prev_s = s;
    }
    wg_wait<0>();
    fence_acc<256>(acc);
    __syncwarp();
    if (lane == 0) mbar_arrive(&empty_bar[prev_s]);

    // staging buffer free (previous TMA store has read it)?
    if (leader) bulk_wait_read0();
    nbar_sync(3 + cw, 128);
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
      uint32_t r[4];
      #pragma unroll
      for (int m4 = 0; m4 < 4; ++m4) {
        const int i8 = 2 * p + (m4 >> 1), h = m4 & 1;
        const int ig = 4 * i8 + 2 * h, iu = ig + 64;
        r[m4] = pack_bf16(silu_f(acc[ig]) * acc[iu], silu_f(acc[ig + 1]) * acc[iu + 1]);
      }
      const int x = 8 * (2 * p + (q >> 1)) + rr;
      stmatrix_x4_trans(xb + x * 128 + ((jc ^ (x & 7)) << 4), r[0], r[1], r[2], r[3]);
    }
    fence_proxy_async_smem();
    nbar_sync(3 + cw, 128);
    if (leader) {
      tma_store_3d(&tm_h, xb, nt * 128 + cw * 64, jt * J, mt * T);
      bulk_commit();
    }
  }
  if (leader) bulk_wait0();
}

}  // namespace bfb

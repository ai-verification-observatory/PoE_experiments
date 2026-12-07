// bfp8_blockhaar_b, kernel S (b <= 128): persistent, warp-specialised. Warpgroup 0 is the TMA producer (one thread
// issues; as in blockhaar_b and v1 of this module); warpgroups 1 .. NCW consume, tile i of this CTA going to consumer
// i % NCW. Two stage-ring protocols, both free of phase aliasing whatever the order in which TMA loads complete
// (the v2 fault, see notes):
//  RING 0 (code v3): every consumer warpgroup has its OWN ring of SP = S / NCW stages (stages cw SP .. cw SP + SP - 1;
//    its li-th tile uses stage cw SP + li % SP, phase li / SP): each full / empty barrier is used by exactly one consumer
//    warpgroup and the producer, strictly alternating, so a consumer always waits on the phase right after the one it
//    consumed itself.
//  RING 1 (code v5): one shared ring of S stages (tile i: stage i % S, phase i / S), plus an "issued" barrier per stage
//    (count 1) that the producer arrives on right after issuing a fill. The producer issues fill i only after tile
//    i - S was consumed, i.e. after fill i - S completed; so a consumer that first waits for "fill i issued" (iss[s],
//    phase i / S) and only then for "fill i complete" (full[s], same phase) can never pass the full wait one phase
//    early. The iss wait itself cannot alias: phases of iss[s] complete in the producer's program order, and the
//    consumer has already observed (acquire on full) the fill of its previous tile i - NCW, issued after the iss arrive
//    of tile i - S (S > NCW), so at least phase i / S - 1 of iss[s] is visible to it. Both b x b matrices (B1^T and the column-permuted B2^T, K-major, swizzled) stay resident in shared memory.
// A tile is 64 GEMM rows (T tokens x J blocks) of gate and of up, b wide. Per tile, a consumer warpgroup runs
//   G = gate @ B1, U = up @ B1      (wgmma, both operands in shared memory, FP32 accumulators)
//   H = silu(G) * U                 (registers; the accumulator layout is the A-fragment layout of the next wgmma)
//   Y = H @ B2perm                  (wgmma, A from registers)
//   per (token, 128-channel group): a = amax |Y| (thread values + shuffles), s = max(a, 1e-10) / 448,
//   h8 = e4m3(sat(Y * 448 / max(a, 1e-10))), hs[g * ld + t] = s
// A 128-channel group is GR = 128 / b consecutive blocks of one token, i.e. GR consecutive tile rows: the host makes J
// a multiple of GR (so groups never cross a token or a tile), and rows r, r + 1 of an 8-row slab sit in lanes 4 apart.
namespace bfb {

// PIPE (code v6; B >= 64): GEMM1 in two column halves (N = B / 2 each, two commit groups), so that the SiLU of half a
// (H columns [0, B/2) = GEMM2 k-steps 0 .. B/32 - 1) runs while the tensor cores compute half b. PIPE 0 = one N = B
// GEMM1 (v3 / v5). (A PIPE 2 that also overlapped GEMM2's first half with SiLU b made ptxas serialise the wgmmas
// (C7512) and spill for b = 128; dropped.)
template <int B, int S, int NCW, int RING, int PIPE>
__global__ void __launch_bounds__(128 * (NCW + 1), 1) small_kernel(
    const __grid_constant__ CUtensorMap tm_gate, const __grid_constant__ CUtensorMap tm_up,
    const __grid_constant__ CUtensorMap tm_b1, const __grid_constant__ CUtensorMap tm_b2,
    uint8_t* __restrict__ out, float* __restrict__ hs, int ld, long long hs_lim,
    int M, int n, int nb, int T, int J, int n_jt, int num_tiles)
{
  static_assert(RING == 0 || RING == 1, "small_kernel: RING 0 or 1");
  static_assert(PIPE == 0 || (B >= 64 && PIPE == 1), "small_kernel: PIPE 1 needs B >= 64");
  static_assert(RING == 1 || (S % NCW == 0 && S / NCW >= 2), "small_kernel: RING 0 needs >= 2 stages per consumer ring");
  static_assert(RING == 0 || S > NCW, "small_kernel: RING 1 needs S > NCW");
  constexpr int SP = S / NCW;                      // RING 0: stages per consumer ring
  constexpr int BK = (B >= 64) ? 64 : B;          // elements per swizzle row
  constexpr int KB = B / BK;                       // K blocks
  constexpr int ROWB = BK * 2;                     // bytes per smem row
  constexpr int ATOM = ROWB * 8;                   // bytes per 8-row group
  constexpr uint32_t LAYOUT = (ROWB == 128) ? 1 : (ROWB == 64 ? 2 : 3);
  constexpr int A_TILE = 64 * B * 2;               // one 64-row tile of gate (or up)
  constexpr int STAGE = 2 * A_TILE;
  constexpr int BMAT = B * B * 2;
  constexpr int NACC = B / 2;                      // FP32 accumulators per thread for a 64 x B tile
  constexpr int GR = 128 / B;                      // tile rows per 128-channel group

  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  uint8_t* sB1 = smem;
  uint8_t* sB2 = smem + BMAT;
  uint8_t* sA = smem + 2 * BMAT;
  __shared__ __align__(8) uint64_t full_bar[S], empty_bar[S], iss_bar[S], b_bar;

  const int wg = threadIdx.x / 128;
  if (threadIdx.x == 0) {
    for (int s = 0; s < S; ++s) { mbar_init(&full_bar[s], 1); mbar_init(&empty_bar[s], 4); mbar_init(&iss_bar[s], 1); }
    mbar_init(&b_bar, 1);
    fence_barrier_init();
    prefetch_tmap(&tm_gate); prefetch_tmap(&tm_up); prefetch_tmap(&tm_b1); prefetch_tmap(&tm_b2);
  }
  __syncthreads();

  if (wg == 0) {                                   // producer warpgroup (thread 0 issues)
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
        int s, k;
        if constexpr (RING == 0) {                 // ring of consumer i % NCW
          const int li = i / NCW;
          s = (i - li * NCW) * SP + li % SP; k = li / SP;
        } else {
          s = i % S; k = i / S;
        }
        if (k > 0) mbar_wait(&empty_bar[s], (k - 1) & 1);
        const int mt = tile / n_jt, jt = tile - mt * n_jt;
        const int m0 = mt * T, j0 = jt * J;
        uint8_t* st = sA + s * STAGE;
        mbar_expect_tx(&full_bar[s], STAGE);
        #pragma unroll
        for (int kb = 0; kb < KB; ++kb) {
          tma_load_3d(st + kb * 64 * ROWB, &tm_gate, &full_bar[s], kb * BK, j0, m0);
          tma_load_3d(st + A_TILE + kb * 64 * ROWB, &tm_up, &full_bar[s], kb * BK, j0, m0);
        }
        if constexpr (RING == 1) mbar_arrive(&iss_bar[s]);   // fill i issued (so fill i - S has completed)
      }
    }
    return;
  }

  // consumers
  const int cw = wg - 1;
  const int wi = (threadIdx.x / 32) & 3, lane = threadIdx.x & 31, g = lane >> 2, c = lane & 3;
  const uint32_t b1a = smem_u32(sB1), b2a = smem_u32(sB2), aa = smem_u32(sA);
  mbar_wait(&b_bar, 0);

  for (int li = 0;; ++li) {
    const int i = li * NCW + cw;
    const int tile = blockIdx.x + i * gridDim.x;
    if (tile >= num_tiles) break;
    const int s = RING == 0 ? cw * SP + li % SP : i % S;   // RING 0: own ring cw SP .. cw SP + SP - 1
    const int k = RING == 0 ? li / SP : i / S;
    const int mt = tile / n_jt, jt = tile - mt * n_jt;
    const int m0 = mt * T, j0 = jt * J;
    if constexpr (RING == 1) mbar_wait(&iss_bar[s], k & 1);   // fill i issued => the full wait below cannot alias
    mbar_wait(&full_bar[s], k & 1);

    const uint32_t ga = aa + s * STAGE, ua = ga + A_TILE;
    uint32_t hf[B / 16][4];
    float accY[NACC];
    if constexpr (PIPE == 0) {
      float accG[NACC], accU[NACC];
      wg_fence();
      #pragma unroll
      for (int ks = 0; ks < B / 16; ++ks) {
        const int kb = ks / (BK / 16), kk = ks % (BK / 16);
        const uint64_t db = make_desc(b1a + kb * B * ROWB + kk * 32, ATOM, LAYOUT);
        wgmma_ss<B>(accG, make_desc(ga + kb * 64 * ROWB + kk * 32, ATOM, LAYOUT), db, ks > 0);
        wgmma_ss<B>(accU, make_desc(ua + kb * 64 * ROWB + kk * 32, ATOM, LAYOUT), db, ks > 0);
      }
      wg_commit();
      wg_wait<0>();
      fence_acc<B>(accG); fence_acc<B>(accU);
      __syncwarp();
      if (lane == 0) mbar_arrive(&empty_bar[s]);

      #pragma unroll
      for (int ks = 0; ks < B / 16; ++ks) {
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          const int idx = 8 * ks + 2 * q;
          hf[ks][q] = pack_bf16(silu_f(accG[idx]) * accU[idx], silu_f(accG[idx + 1]) * accU[idx + 1]);
        }
      }

      wg_fence();
      #pragma unroll
      for (int ks = 0; ks < B / 16; ++ks) {
        const int kb = ks / (BK / 16), kk = ks % (BK / 16);
        wgmma_rs<B>(accY, hf[ks], make_desc(b2a + kb * B * ROWB + kk * 32, ATOM, LAYOUT), ks > 0);
      }
      wg_commit();
      wg_wait<0>();
      fence_acc<B>(accY);
    } else {
      constexpr int NH = B / 2, NAH = NH / 2, KH = B / 32;   // half width, accumulators per half, GEMM2 k-steps per half
      // B1^T rows [NH, B) start NH rows (NH / 8 whole 8-row swizzle atoms) into each K-block of sB1
      float accGa[NAH], accUa[NAH], accGb[NAH], accUb[NAH];
      wg_fence();
      #pragma unroll
      for (int ks = 0; ks < B / 16; ++ks) {
        const int kb = ks / (BK / 16), kk = ks % (BK / 16);
        const uint64_t db = make_desc(b1a + kb * B * ROWB + kk * 32, ATOM, LAYOUT);
        wgmma_ss<NH>(accGa, make_desc(ga + kb * 64 * ROWB + kk * 32, ATOM, LAYOUT), db, ks > 0);
        wgmma_ss<NH>(accUa, make_desc(ua + kb * 64 * ROWB + kk * 32, ATOM, LAYOUT), db, ks > 0);
      }
      wg_commit();                                 // group: half a
      #pragma unroll
      for (int ks = 0; ks < B / 16; ++ks) {
        const int kb = ks / (BK / 16), kk = ks % (BK / 16);
        const uint64_t db = make_desc(b1a + kb * B * ROWB + NH * ROWB + kk * 32, ATOM, LAYOUT);
        wgmma_ss<NH>(accGb, make_desc(ga + kb * 64 * ROWB + kk * 32, ATOM, LAYOUT), db, ks > 0);
        wgmma_ss<NH>(accUb, make_desc(ua + kb * 64 * ROWB + kk * 32, ATOM, LAYOUT), db, ks > 0);
      }
      wg_commit();                                 // group: half b
      wg_wait<1>();                                // half a done (half b in flight)
      fence_acc<NH>(accGa); fence_acc<NH>(accUa);
      #pragma unroll
      for (int ks = 0; ks < KH; ++ks) {
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          const int idx = 8 * ks + 2 * q;
          hf[ks][q] = pack_bf16(silu_f(accGa[idx]) * accUa[idx], silu_f(accGa[idx + 1]) * accUa[idx + 1]);
        }
      }
      wg_wait<0>();                                // half b done: every read of this stage is complete
      fence_acc<NH>(accGb); fence_acc<NH>(accUb);
      __syncwarp();
      if (lane == 0) mbar_arrive(&empty_bar[s]);
      #pragma unroll
      for (int ks = KH; ks < B / 16; ++ks) {
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          const int idx = 8 * (ks - KH) + 2 * q;
          hf[ks][q] = pack_bf16(silu_f(accGb[idx]) * accUb[idx], silu_f(accGb[idx + 1]) * accUb[idx + 1]);
        }
      }
      wg_fence();
      #pragma unroll
      for (int ks = 0; ks < B / 16; ++ks) {
        const int kb = ks / (BK / 16), kk = ks % (BK / 16);
        wgmma_rs<B>(accY, hf[ks], make_desc(b2a + kb * B * ROWB + kk * 32, ATOM, LAYOUT), ks > 0);
      }
      wg_commit();
      wg_wait<0>();
      fence_acc<B>(accY);
    }

    #pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int lr = 16 * wi + g + 8 * half;
      const int t = lr / J, jj = lr - t * J;
      const int m = m0 + t, j = j0 + jj;
      const int ro = 2 * half;
      // group amax: this thread's B / 4 values of the row, the quad, and GR rows (all lanes, uniform control flow;
      // rows outside M x nb hold TMA zero fill and belong to groups that are not stored)
      float am = 0.0f;
      #pragma unroll
      for (int ii = 0; ii < B / 8; ++ii) am = amax2(am, accY[4 * ii + ro], accY[4 * ii + ro + 1]);
      am = group_max<GR>(am);
      const float inv = group_inv(am);
      if (m < M && j < nb) {
        uint8_t* rowp = out + (size_t)m * n + (size_t)j * B;
        if constexpr (B >= 64) {
          #pragma unroll
          for (int q = 0; q < B / 64; ++q) {
            uint32_t w[4];
            #pragma unroll
            for (int jw = 0; jw < 4; ++jw) {
              const int i0 = 8 * q + 2 * jw;
              w[jw] = fp8x4(accY[4 * i0 + ro] * inv, accY[4 * i0 + ro + 1] * inv,
                            accY[4 * (i0 + 1) + ro] * inv, accY[4 * (i0 + 1) + ro + 1] * inv);
            }
            st_global_v4(rowp + 64 * q + 16 * c, w[0], w[1], w[2], w[3]);
          }
        } else {
          uint32_t w0 = fp8x4(accY[0 + ro] * inv, accY[1 + ro] * inv, accY[4 + ro] * inv, accY[5 + ro] * inv);
          uint32_t w1 = fp8x4(accY[8 + ro] * inv, accY[9 + ro] * inv, accY[12 + ro] * inv, accY[13 + ro] * inv);
          st_global_v2(rowp + 8 * c, w0, w1);
        }
        // the group's first row (j % GR == 0, since J and j0 are multiples of GR), lane c = 0 stores the scale
        if (c == 0 && (jj % GR) == 0) st_scale(hs, j / GR, ld, m, hs_lim, group_scale(am));
      }
    }
  }
}

}  // namespace bfb

// blockhaar_b, kernel DK (b >= 256, decode): two passes, each a split-K GEMM over a cluster of CK CTAs with the partial
// sums reduced through DSMEM, so that every CTA reads only a K-slice of the A rows and of the B column slice:
//   pass 1 (P1): H  = bf16(silu(gate @ B1) * (up @ B1))   A = 64 GEMM rows of gate / up (3-D maps, T tokens x J blocks)
//   pass 2:      h8 = e4m3(sat((H @ B2) / s))             A = 64 rows of H as an [R][b] matrix
// Grid (CK, b / NS, row tiles), cluster (CK, 1, 1). CTA (rank r, column tile ct, row tile rt), one warpgroup:
//   TMA: A rows x K [r KS, (r + 1) KS) and the B^T rows ct NS .. ct NS + NS - 1 of the same K range (natural order)
//   wgmma m64nNSk16 (both operands in shared memory) -> FP32 partials -> own shared memory (aliasing the operands)
//   barrier.cluster -> CTA r reduces rows [r 64 / CK, (r + 1) 64 / CK) of the tile over the CK partials (DSMEM loads),
//   applies the epilogue and stores 8 contiguous outputs per thread -> barrier.cluster (no CTA exits while its shared
//   memory may still be read).
// Kernel D (16 rows per CTA, K split over warps) re-reads the B column slice once per 16 rows and the A rows once per NS
// columns; here B is read once per 64 rows and every CTA's loads are KS / b of them.
namespace bhb {

__device__ __forceinline__ float4 ld_dsmem_f4(uint32_t local_addr, uint32_t rank) {
  uint32_t ra;
  float4 v;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(local_addr), "r"(rank));
  asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(ra) : "memory");
  return v;
}

// accumulator (row 16 w + g (+ 8), columns 8 i + 2 c, + 1) -> partials [64][PITCH]
template <int NS, int PITCH>
__device__ __forceinline__ void dk_store_part(const float* acc, float* base, int row, int c) {
  #pragma unroll
  for (int i = 0; i < NS / 8; ++i) {
    *(float2*)(base + row * PITCH + 8 * i + 2 * c) = make_float2(acc[4 * i], acc[4 * i + 1]);
    *(float2*)(base + (row + 8) * PITCH + 8 * i + 2 * c) = make_float2(acc[4 * i + 2], acc[4 * i + 3]);
  }
}

// FL (timing ablations only, wrong results): 1 = each CTA reduces only its own partials, no barrier.cluster (no DSMEM
// access at all); 2 = no wgmma; 4 = no TMA loads (operands uninitialised)
template <int NS, int CK, int KB, bool P1, int FL>
__global__ void __cluster_dims__(CK, 1, 1) __launch_bounds__(128, 1) dk2_kernel(
    const __grid_constant__ CUtensorMap tm_a0, const __grid_constant__ CUtensorMap tm_a1,
    const __grid_constant__ CUtensorMap tm_b, void* __restrict__ out, const float* __restrict__ s_ptr,
    int M, int n, int nb, int b, int T, int J)
{
  constexpr int NA = P1 ? 2 : 1;
  constexpr int A_KB = 64 * 128;                   // 64 rows x 64 K x 2 B
  constexpr int B_KB = NS * 128;                   // NS rows x 64 K x 2 B
  constexpr int NACC = NS / 2;
  constexpr int PITCH = NS + 8;                    // partials row pitch (floats): rows 8 banks apart
  constexpr int PART = 64 * PITCH * 4;             // one 64 x NS FP32 partial
  constexpr int ROWS = 64 / CK;                    // rows reduced by each CTA
  constexpr int SEGS = ROWS * NS / 8;              // 8-column segments reduced by each CTA

  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  uint8_t* sA = smem;                              // [NA][KB][64 rows][128 B]
  uint8_t* sB = smem + NA * KB * A_KB;             // [KB][NS rows][128 B]
  float* sP = (float*)smem;                        // [NA][64][PITCH], written after all wgmma have completed
  __shared__ __align__(8) uint64_t bar;

  const uint32_t r = cluster_ctarank();
  const int ct = blockIdx.y, rt = blockIdx.z;
  const int tid = threadIdx.x, wi = tid / 32, lane = tid & 31, g = lane >> 2, c = lane & 3;
  const int k0 = (int)r * KB * 64;
  int m0 = 0, j0 = 0;
  if constexpr (P1) {
    const int n_jt = (nb + J - 1) / J;
    const int mt = rt / n_jt;
    m0 = mt * T; j0 = (rt - mt * n_jt) * J;
  }
  if (tid == 0 && !(FL & 4)) {
    mbar_init(&bar, 1);
    fence_barrier_init();
    mbar_expect_tx(&bar, KB * (NA * A_KB + B_KB));
    #pragma unroll
    for (int kb = 0; kb < KB; ++kb) {
      if constexpr (P1) {
        tma_load_3d(sA + kb * A_KB, &tm_a0, &bar, k0 + kb * 64, j0, m0);
        tma_load_3d(sA + (KB + kb) * A_KB, &tm_a1, &bar, k0 + kb * 64, j0, m0);
      } else {
        tma_load_2d(sA + kb * A_KB, &tm_a0, &bar, k0 + kb * 64, rt * 64);
      }
      tma_load_2d(sB + kb * B_KB, &tm_b, &bar, k0 + kb * 64, ct * NS);
    }
  }
  const float inv_s = P1 ? 1.0f : 1.0f / __ldg(s_ptr);
  __syncthreads();

  float acc0[NACC], acc1[P1 ? NACC : 1];
  const uint32_t aa = smem_u32(sA), ba = smem_u32(sB);
  if (!(FL & 4)) mbar_wait(&bar, 0);
  if (FL & 2) {
    #pragma unroll
    for (int i = 0; i < NACC; ++i) { acc0[i] = 0.f; if constexpr (P1) acc1[i] = 0.f; }
  } else {
  wg_fence();
  #pragma unroll
  for (int kb = 0; kb < KB; ++kb) {
    #pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const uint64_t db = make_desc(ba + kb * B_KB + kk * 32, 1024, 1);
      wgmma_ss<NS>(acc0, make_desc(aa + kb * A_KB + kk * 32, 1024, 1), db, (kb | kk) != 0);
      if constexpr (P1) wgmma_ss<NS>(acc1, make_desc(aa + (KB + kb) * A_KB + kk * 32, 1024, 1), db, (kb | kk) != 0);
    }
  }
  wg_commit();
  wg_wait<0>();
  fence_acc<NS>(acc0);
  if constexpr (P1) fence_acc<NS>(acc1);
  }
  __syncthreads();                                 // every wgmma has read its operands: the partials may overwrite them

  dk_store_part<NS, PITCH>(acc0, sP, 16 * wi + g, c);
  if constexpr (P1) dk_store_part<NS, PITCH>(acc1, sP + 64 * PITCH, 16 * wi + g, c);
  if (!(FL & 1)) cluster_sync_all();             // all partials of the cluster are written and visible

  const uint32_t pa = smem_u32(sP);
  for (int sg = tid; sg < SEGS; sg += 128) {
    const int lr = (int)r * ROWS + sg / (NS / 8), col = (sg % (NS / 8)) * 8;
    float v0[8], v1[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) { v0[e] = 0.f; v1[e] = 0.f; }
    // peers in rotated order (CTA r starts at peer r + 1: no shared memory is read by the whole cluster at once), all
    // loads of a group of G peers issued before their sums
    constexpr int NQ = (FL & 1) ? 1 : CK, G = NQ < 4 ? NQ : 4;
    const uint32_t off = pa + (uint32_t)(lr * PITCH + col) * 4;
    #pragma unroll
    for (int q0 = 0; q0 < NQ; q0 += G) {
      float4 x[G][2], y[G][2];
      #pragma unroll
      for (int u = 0; u < G; ++u) {
        const uint32_t qq = (FL & 1) ? r : ((r + 1 + q0 + u) & (CK - 1));   // FL 1: own shared memory only
        x[u][0] = ld_dsmem_f4(off, qq); x[u][1] = ld_dsmem_f4(off + 16, qq);
        if constexpr (P1) { y[u][0] = ld_dsmem_f4(off + PART, qq); y[u][1] = ld_dsmem_f4(off + PART + 16, qq); }
      }
      #pragma unroll
      for (int u = 0; u < G; ++u) {
        v0[0] += x[u][0].x; v0[1] += x[u][0].y; v0[2] += x[u][0].z; v0[3] += x[u][0].w;
        v0[4] += x[u][1].x; v0[5] += x[u][1].y; v0[6] += x[u][1].z; v0[7] += x[u][1].w;
        if constexpr (P1) {
          v1[0] += y[u][0].x; v1[1] += y[u][0].y; v1[2] += y[u][0].z; v1[3] += y[u][0].w;
          v1[4] += y[u][1].x; v1[5] += y[u][1].y; v1[6] += y[u][1].z; v1[7] += y[u][1].w;
        }
      }
    }
    if constexpr (P1) {
      const int t = lr / J, jj = lr - t * J;
      const int m = m0 + t, j = j0 + jj;
      if (m < M && j < nb) {
        __nv_bfloat16* hp = (__nv_bfloat16*)out + (size_t)m * n + (size_t)j * b + ct * NS + col;
        st_global_v4(hp, pack_bf16(silu_f(v0[0]) * v1[0], silu_f(v0[1]) * v1[1]),
                     pack_bf16(silu_f(v0[2]) * v1[2], silu_f(v0[3]) * v1[3]),
                     pack_bf16(silu_f(v0[4]) * v1[4], silu_f(v0[5]) * v1[5]),
                     pack_bf16(silu_f(v0[6]) * v1[6], silu_f(v0[7]) * v1[7]));
      }
    } else {
      const int row = rt * 64 + lr;                // GEMM row of the [R][b] view
      if (row < M * nb) {
        uint8_t* op = (uint8_t*)out + (size_t)row * b + ct * NS + col;
        st_global_v2(op, fp8x4(v0[0] * inv_s, v0[1] * inv_s, v0[2] * inv_s, v0[3] * inv_s),
                     fp8x4(v0[4] * inv_s, v0[5] * inv_s, v0[6] * inv_s, v0[7] * inv_s));
      }
    }
  }
  if (!(FL & 1)) cluster_sync_all();             // no CTA leaves while a peer may still read its partials
}

}  // namespace bhb

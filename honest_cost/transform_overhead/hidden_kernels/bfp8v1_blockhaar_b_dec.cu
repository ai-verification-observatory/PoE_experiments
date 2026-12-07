// bfp8v1_blockhaar_b (protocol v1, 2026-12-07): copy of bfp8_blockhaar_b_dec.cu; kernel D1 takes an independent
// up block (protocol v1): G = gate @ B1g, U = up @ B1u (one more B fragment set per thread). D2q and SD unchanged.
// bfp8_blockhaar_b, decode kernels (few rows): plain loads + mma.sync m16n8k16, no TMA / wgmma, one global round trip.
//
// The A fragment of m16n8k16 holds, per thread (g = lane / 4, c = lane % 4), k = 2c, 2c+1, 2c+8, 2c+9 of two k16 steps.
// Loading physical k = 8c .. 8c+7 of a 32-wide chunk with one 16-byte load and reading them as logical
//   k = 16s + 8h + 2c + e  <->  physical 8c + 4s + 2h + e
// permutes K inside the chunk; the B fragments are loaded the same way, so every dot product is unchanged.
namespace bfb {

__device__ __forceinline__ void mma16816(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint4 ldg_nc_v4(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ uint4 ld_v4(const void* p) {
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(smem_u32(smem)), "l"(gmem) : "memory");
}
__device__ __forceinline__ void cp_async_wait_all() {
  asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;" ::: "memory");
}
__device__ __forceinline__ uint4 lds_v4(const void* p) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(smem_u32(p)));
  return v;
}
__device__ __forceinline__ uint32_t lds_u32(const void* p) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(smem_u32(p)));
  return v;
}
__device__ __forceinline__ void sts_u32(void* p, uint32_t v) {
  asm volatile("st.shared.u32 [%0], %1;" :: "r"(smem_u32(p)), "r"(v) : "memory");
}

// ---------------- kernel SD: fused, b = 32, 16 rows per CTA ----------------
// 4 warps; warp w owns hidden / output columns [8 w, 8 w + 8). B1^T (natural) and B2perm^T (the store permutation of
// kernel S) are copied to shared memory (16-byte chunks XOR-swizzled by row), the 16 rows of gate and up go straight into
// registers. G, U -> H (BF16, shared memory) -> sync -> Y -> group amax -> FP8.
// Rows are r = m nb + j (token m, block j); a 128-channel group is 4 consecutive rows of one token (nb % 4 == 0 and the
// CTA's first row is a multiple of 16, so groups never cross a CTA or a token): amax over the warp (quad + rows g..g+3:
// shuffles xor 1, 2, 4, 8), then over the 4 warps through shared memory.
template <int B>
__global__ void __launch_bounds__(128) sd_kernel(
    const __nv_bfloat16* __restrict__ gu, const __nv_bfloat16* __restrict__ b1t, const __nv_bfloat16* __restrict__ b2t,
    uint8_t* __restrict__ out, float* __restrict__ hs, int ld, long long hs_lim, int n, int nb, int R)
{
  static_assert(B == 32, "sd_kernel: b = 32 only (4 rows per group)");
  constexpr int CPR = B / 8;                       // 16-byte chunks per matrix row
  constexpr int SWM = CPR >= 8 ? 7 : CPR - 1;      // swizzle mask
  constexpr int NT = B / 32;                       // n8 tiles per warp
  constexpr int NCH = B / 32;                      // 32-wide K chunks
  extern __shared__ uint4 sm[];
  uint4* sB1 = sm;                                 // [B rows][CPR chunks]
  uint4* sB2 = sm + B * CPR;
  uint32_t* sH = (uint32_t*)(sm + 2 * B * CPR);    // [16 rows][B / 2 words], chunks swizzled
  __shared__ float sGm[4][4];                      // [warp][row group of the CTA's 16 rows]

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
  for (int i = tid; i < 2 * B * CPR; i += 128) {
    const int mat = i / (B * CPR), rem = i - mat * B * CPR, r = rem / CPR, q = rem - r * CPR;
    cp_async16((mat ? sB2 : sB1) + r * CPR + (q ^ (r & SWM)), (const uint4*)(mat ? b2t : b1t) + rem);
  }
  const int r0 = blockIdx.x * 16 + g, r1 = r0 + 8;
  uint4 ag[2][NCH], au[2][NCH];
  #pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int r = h ? r1 : r0;
    if (r < R) {
      const int m = r / nb, j = r - m * nb;
      const __nv_bfloat16* gp = gu + (size_t)m * 2 * n + (size_t)j * B + 8 * c;
      #pragma unroll
      for (int ch = 0; ch < NCH; ++ch) { ag[h][ch] = ldg_nc_v4(gp + 32 * ch); au[h][ch] = ldg_nc_v4(gp + n + 32 * ch); }
    } else {
      #pragma unroll
      for (int ch = 0; ch < NCH; ++ch) { ag[h][ch] = make_uint4(0, 0, 0, 0); au[h][ch] = make_uint4(0, 0, 0, 0); }
    }
  }
  cp_async_wait_all();
  __syncthreads();

  // GEMM1: this warp's NT n8 tiles of G and U -> H (row g, g+8; cols 8t + 2c, +1) in shared memory
  #pragma unroll
  for (int tt = 0; tt < NT; ++tt) {
    const int col = warp * (B / 4) + 8 * tt;       // first column of the n8 tile
    const int br = col + g;                        // B1^T row read by this thread
    float accg[4] = {0.f, 0.f, 0.f, 0.f}, accu[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int ch = 0; ch < NCH; ++ch) {
      const uint4 bv = lds_v4(sB1 + br * CPR + ((4 * ch + c) ^ (br & SWM)));
      mma16816(accg, ag[0][ch].x, ag[1][ch].x, ag[0][ch].y, ag[1][ch].y, bv.x, bv.y);
      mma16816(accg, ag[0][ch].z, ag[1][ch].z, ag[0][ch].w, ag[1][ch].w, bv.z, bv.w);
      mma16816(accu, au[0][ch].x, au[1][ch].x, au[0][ch].y, au[1][ch].y, bv.x, bv.y);
      mma16816(accu, au[0][ch].z, au[1][ch].z, au[0][ch].w, au[1][ch].w, bv.z, bv.w);
    }
    const int q = (col + 2 * c) >> 3, w = ((col + 2 * c) & 7) >> 1;   // chunk, word within it
    sts_u32(sH + (g * CPR + (q ^ (g & SWM))) * 4 + w,
            pack_bf16(silu_f(accg[0]) * accu[0], silu_f(accg[1]) * accu[1]));
    sts_u32(sH + ((g + 8) * CPR + (q ^ ((g + 8) & SWM))) * 4 + w,
            pack_bf16(silu_f(accg[2]) * accu[2], silu_f(accg[3]) * accu[3]));
  }
  __syncthreads();

  // GEMM2: Y[:, this warp's columns] = H (16 x B, natural k) @ B2perm
  float acc[NT][4];
  #pragma unroll
  for (int tt = 0; tt < NT; ++tt) acc[tt][0] = acc[tt][1] = acc[tt][2] = acc[tt][3] = 0.f;
  #pragma unroll
  for (int ks = 0; ks < B / 16; ++ks) {
    const int q0 = 2 * ks, q1 = 2 * ks + 1;        // chunks holding k = 16ks + 2c (+8)
    const uint32_t a0 = lds_u32(sH + (g * CPR + (q0 ^ (g & SWM))) * 4 + c);
    const uint32_t a1 = lds_u32(sH + ((g + 8) * CPR + (q0 ^ ((g + 8) & SWM))) * 4 + c);
    const uint32_t a2 = lds_u32(sH + (g * CPR + (q1 ^ (g & SWM))) * 4 + c);
    const uint32_t a3 = lds_u32(sH + ((g + 8) * CPR + (q1 ^ ((g + 8) & SWM))) * 4 + c);
    #pragma unroll
    for (int tt = 0; tt < NT; ++tt) {
      const int br = warp * (B / 4) + 8 * tt + g;
      const uint32_t b0 = lds_u32((const uint32_t*)(sB2 + br * CPR + (q0 ^ (br & SWM))) + c);
      const uint32_t b1 = lds_u32((const uint32_t*)(sB2 + br * CPR + (q1 ^ (br & SWM))) + c);
      mma16816(acc[tt], a0, a1, a2, a3, b0, b1);
    }
  }
  // group amax: rows g (h = 0) and g + 8 (h = 1); row group of the CTA = g / 4 + 2 h (0..3)
  float am[2];
  #pragma unroll
  for (int h = 0; h < 2; ++h) am[h] = group_max<4>(fmaxf(fabsf(acc[0][2 * h]), fabsf(acc[0][2 * h + 1])));
  if (c == 0 && (g & 3) == 0) { sGm[warp][(g >> 2)] = am[0]; sGm[warp][(g >> 2) + 2] = am[1]; }
  __syncthreads();
  #pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int rg = (g >> 2) + 2 * h;
    am[h] = fmaxf(fmaxf(sGm[0][rg], sGm[1][rg]), fmaxf(sGm[2][rg], sGm[3][rg]));
  }
  // logical column l = 8i + 2c + e (i = warp) -> physical p(l) = 8c + 2i + e (kernel S permutation for b = 32)
  #pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int r = h ? r1 : r0;
    if (r >= R) continue;
    const float inv = group_inv(am[h]);
    uint8_t* rowp = out + (size_t)r * B;           // h8 is [R][B] row-major
    const int p = 8 * c + 2 * warp;
    uint16_t v;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(v) : "f"(acc[0][2 * h + 1] * inv), "f"(acc[0][2 * h] * inv));
    *(uint16_t*)(rowp + p) = v;
    if (warp == 0 && c == 0 && (g & 3) == 0) {     // the group's first row
      const int m = r / nb, j = r - m * nb;
      st_scale(hs, j / 4, ld, m, hs_lim, group_scale(am[h]));
    }
  }
}

// ---------------- kernel D (b >= 256, few rows): two passes, split K over 8 warps ----------------
// CTA: 16 rows x NS columns; warp w handles K in [w b/8, (w+1) b/8) for all NS columns, partial sums meet in shared
// memory. Both B operands are K-major in natural column order (row j = column j of B).
// Pass 1 (D1): H = bf16(silu(gate @ B1) * (up @ B1)) -> scratch [R][B].
template <int B, int NS>
__global__ void __launch_bounds__(256) d1_kernel(
    const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ bt, const __nv_bfloat16* __restrict__ btu,
    __nv_bfloat16* __restrict__ out, int n, int nb, int R)
{
  constexpr int NT = NS / 8, KW = B / 8, NCH = KW / 32, NA = 2;
  __shared__ float red[8][16][NS * NA + 1];
  pdl_trigger();                                   // let D2q's CTAs be scheduled (they load B2, then wait for this grid)
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
  const int r0 = blockIdx.x * 16 + g, n0 = blockIdx.y * NS, kb = warp * KW + 8 * c;

  uint4 av[NA][2][NCH], bv[NA][NT][NCH];          // v1: bv[0] = B1g (gate), bv[1] = B1u (up)
  #pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int r = r0 + 8 * h;
    if (r < R) {
      const int m = r / nb, j = r - m * nb;
      const __nv_bfloat16* p = a + (size_t)m * 2 * n + (size_t)j * B + kb;
      #pragma unroll
      for (int o = 0; o < NA; ++o)
        #pragma unroll
        for (int ch = 0; ch < NCH; ++ch) av[o][h][ch] = ldg_nc_v4(p + (size_t)o * n + 32 * ch);
    } else {
      #pragma unroll
      for (int o = 0; o < NA; ++o)
        #pragma unroll
        for (int ch = 0; ch < NCH; ++ch) av[o][h][ch] = make_uint4(0, 0, 0, 0);
    }
  }
  #pragma unroll
  for (int t = 0; t < NT; ++t)
    #pragma unroll
    for (int ch = 0; ch < NCH; ++ch) {
      bv[0][t][ch] = ldg_nc_v4(bt + (size_t)(n0 + 8 * t + g) * B + kb + 32 * ch);
      bv[1][t][ch] = ldg_nc_v4(btu + (size_t)(n0 + 8 * t + g) * B + kb + 32 * ch);
    }

  float acc[NA][NT][4];
  #pragma unroll
  for (int o = 0; o < NA; ++o)
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[o][t][0] = acc[o][t][1] = acc[o][t][2] = acc[o][t][3] = 0.f;
  #pragma unroll
  for (int ch = 0; ch < NCH; ++ch)
    #pragma unroll
    for (int t = 0; t < NT; ++t)
      #pragma unroll
      for (int o = 0; o < NA; ++o) {
        mma16816(acc[o][t], av[o][0][ch].x, av[o][1][ch].x, av[o][0][ch].y, av[o][1][ch].y, bv[o][t][ch].x, bv[o][t][ch].y);
        mma16816(acc[o][t], av[o][0][ch].z, av[o][1][ch].z, av[o][0][ch].w, av[o][1][ch].w, bv[o][t][ch].z, bv[o][t][ch].w);
      }
  #pragma unroll
  for (int o = 0; o < NA; ++o)
    #pragma unroll
    for (int t = 0; t < NT; ++t)
      #pragma unroll
      for (int e = 0; e < 4; ++e)
        red[warp][g + 8 * (e >> 1)][(8 * t + 2 * c + (e & 1)) * NA + o] = acc[o][t][e];
  __syncthreads();

  // 16 x NS outputs, two adjacent columns per item
  for (int it = tid; it < 8 * NS; it += 256) {
    const int row = it / (NS / 2), col = 2 * (it - row * (NS / 2));
    const int r = blockIdx.x * 16 + row;
    float v[2][NA];
    #pragma unroll
    for (int e = 0; e < 2; ++e)
      #pragma unroll
      for (int o = 0; o < NA; ++o) {
        float sacc = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) sacc += red[w][row][(col + e) * NA + o];
        v[e][o] = sacc;
      }
    if (r < R)
      *(uint32_t*)(out + (size_t)r * B + n0 + col) = pack_bf16(silu_f(v[0][0]) * v[0][1], silu_f(v[1][0]) * v[1][1]);
  }
}

// Pass 2 (D2q): Y = H @ B2 with the same split-K structure (CTA: 16 rows x NS columns), then the 1 x 128 quantisation.
// A 128-channel group spans the CL = 128 / NS CTAs blockIdx.y = CL k .. CL k + CL - 1, launched as one cluster
// (1, CL, 1): each CTA reduces its 16 row maxima (shuffles over the NS / 2 lanes of a row), writes them into slot
// [rank] of every cluster CTA's sRow (DSMEM), barrier.cluster, then every CTA combines the CL slots locally and quantises
// its items; rank 0 stores the 16 scales. Cluster start-up: barrier.cluster.arrive.relaxed at entry, wait before the
// first DSMEM store; no DSMEM access after the second cluster barrier, so no CTA exits while a peer may still write to it.
template <int B, int NS>
__global__ void __cluster_dims__(1, 128 / NS, 1) __launch_bounds__(256) d2q_kernel(
    const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ bt, uint8_t* __restrict__ out,
    float* __restrict__ hs, int ld, long long hs_lim, int nb, int R)
{
  constexpr int CL = 128 / NS;
  constexpr int NT = NS / 8, KW = B / 8, NCH = KW / 32;
  static_assert(NS == 16 || NS == 32, "d2q_kernel: NS = 16 or 32 (one item per thread, clusters of 8 or 4)");
  __shared__ float red[8][16][NS + 1];
  __shared__ float sRow[CL][16];
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
  const int r0 = blockIdx.x * 16 + g, n0 = blockIdx.y * NS, kb = warp * KW + 8 * c;

  uint4 av[2][NCH], bv[NT][NCH];
  #pragma unroll
  for (int t = 0; t < NT; ++t)                     // B2 fragments first: independent of D1 (overlaps it under PDL)
    #pragma unroll
    for (int ch = 0; ch < NCH; ++ch) bv[t][ch] = ldg_nc_v4(bt + (size_t)(n0 + 8 * t + g) * B + kb + 32 * ch);
  uint32_t dep = 0;                                // the wait is ordered after the B2 loads (see pdl_wait_after)
  #pragma unroll
  for (int t = 0; t < NT; ++t)
    #pragma unroll
    for (int ch = 0; ch < NCH; ++ch) dep ^= bv[t][ch].x ^ bv[t][ch].y ^ bv[t][ch].z ^ bv[t][ch].w;
  pdl_wait_after(dep);                             // H (D1's output) complete and visible
  #pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int r = r0 + 8 * h;
    if (r < R) {
      const __nv_bfloat16* p = a + (size_t)r * B + kb;
      #pragma unroll
      for (int ch = 0; ch < NCH; ++ch) av[h][ch] = ld_v4(p + 32 * ch);   // coherent load (written by D1)
    } else {
      #pragma unroll
      for (int ch = 0; ch < NCH; ++ch) av[h][ch] = make_uint4(0, 0, 0, 0);
    }
  }

  float acc[NT][4];
  #pragma unroll
  for (int t = 0; t < NT; ++t) acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.f;
  #pragma unroll
  for (int ch = 0; ch < NCH; ++ch)
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      mma16816(acc[t], av[0][ch].x, av[1][ch].x, av[0][ch].y, av[1][ch].y, bv[t][ch].x, bv[t][ch].y);
      mma16816(acc[t], av[0][ch].z, av[1][ch].z, av[0][ch].w, av[1][ch].w, bv[t][ch].z, bv[t][ch].w);
    }
  #pragma unroll
  for (int t = 0; t < NT; ++t)
    #pragma unroll
    for (int e = 0; e < 4; ++e) red[warp][g + 8 * (e >> 1)][8 * t + 2 * c + (e & 1)] = acc[t][e];
  __syncthreads();

  // one item (row, two adjacent columns) per thread: 8 NS <= 256 items; threads >= 8 NS are idle but join the shuffles
  const bool act = tid < 8 * NS;
  const int row = act ? tid / (NS / 2) : 0, col = act ? 2 * (tid - row * (NS / 2)) : 0;
  float v0 = 0.f, v1 = 0.f;
  if (act) {
    #pragma unroll
    for (int w = 0; w < 8; ++w) { v0 += red[w][row][col]; v1 += red[w][row][col + 1]; }
  }
  float am = fmaxf(fabsf(v0), fabsf(v1));
  #pragma unroll
  for (int o = 1; o < NS / 2; o <<= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
  const uint32_t rank = cluster_ctarank();
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");     // every CTA of the cluster has started
  if (act && col == 0 && rank < (uint32_t)CL) {
    #pragma unroll
    for (int d = 0; d < CL; ++d) st_cluster_f32(&sRow[rank][row], (uint32_t)d, am);
  }
  cluster_sync_all();                                              // all slots written; no DSMEM access after this
  float gm = 0.f;
  #pragma unroll
  for (int d = 0; d < CL; ++d) gm = fmaxf(gm, sRow[d][row]);
  const int r = blockIdx.x * 16 + row;
  if (act && r < R) {
    const float inv = group_inv(gm);
    uint16_t q;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(q) : "f"(v1 * inv), "f"(v0 * inv));
    *(uint16_t*)(out + (size_t)r * B + n0 + col) = q;
    if (rank == 0 && col == 0) {
      const int m = r / nb, j = r - m * nb;
      st_scale(hs, j * (B / 128) + n0 / 128, ld, m, hs_lim, group_scale(gm));
    }
  }
}

}  // namespace bfb

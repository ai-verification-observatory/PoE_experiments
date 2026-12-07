// blockhaar_b, decode kernels (few rows): plain loads + mma.sync m16n8k16, no TMA / wgmma, one global round trip.
//
// The A fragment of m16n8k16 holds, per thread (g = lane / 4, c = lane % 4), k = 2c, 2c+1, 2c+8, 2c+9 of two k16 steps.
// Loading physical k = 8c .. 8c+7 of a 32-wide chunk with one 16-byte load and reading them as logical
//   k = 16s + 8h + 2c + e  <->  physical 8c + 4s + 2h + e
// permutes K inside the chunk; the B fragments are loaded the same way, so every dot product is unchanged.
namespace bhb {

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
// fusedblock_p change: coherent (L2) loads for data written by the previous, possibly still running, kernel
__device__ __forceinline__ uint4 ldg_cg_v4(const void* p) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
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

// ---------------- kernel SD: fused, b <= 128, 16 rows per CTA ----------------
// 4 warps; warp w owns hidden / output columns [w b/4, (w+1) b/4). B1^T (natural) and B2perm^T (the store
// permutation of kernel S) are copied to shared memory (16-byte chunks XOR-swizzled by row), the 16 rows of gate and up go
// straight into registers. G, U -> H (BF16, shared memory) -> sync -> Y -> FP8.
template <int B>
__global__ void __launch_bounds__(128) sd_kernel(
    const __nv_bfloat16* __restrict__ gu, const __nv_bfloat16* __restrict__ b1t, const __nv_bfloat16* __restrict__ b2t,
    uint8_t* __restrict__ out, const float* __restrict__ s_ptr, int n, int nb, int R)
{
  constexpr int CPR = B / 8;                       // 16-byte chunks per matrix row
  constexpr int SWM = CPR >= 8 ? 7 : CPR - 1;      // swizzle mask
  constexpr int NT = B / 32;                       // n8 tiles per warp
  constexpr int NCH = B / 32;                      // 32-wide K chunks
  extern __shared__ uint4 sm[];
  uint4* sB1 = sm;                                 // [B rows][CPR chunks]
  uint4* sB2 = sm + B * CPR;
  uint32_t* sH = (uint32_t*)(sm + 2 * B * CPR);    // [16 rows][B / 2 words], chunks swizzled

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
  const float inv_s = 1.0f / __ldg(s_ptr);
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
  // logical column l = 8i + 2c + e (i = warp * NT + tt) -> physical p(l) (kernel S permutation)
  #pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int r = h ? r1 : r0;
    if (r >= R) continue;
    uint8_t* rowp = out + (size_t)r * B;           // h8 is [R][B] row-major
    #pragma unroll
    for (int tt = 0; tt < NT; tt += 2) {
      const int i = warp * NT + tt;
      const int p = B >= 64 ? 64 * (i >> 3) + 16 * c + 2 * (i & 7) : 8 * c + 2 * i;
      if constexpr (NT >= 2) {
        const uint32_t v = fp8x4(acc[tt][2 * h] * inv_s, acc[tt][2 * h + 1] * inv_s,
                                 acc[tt + 1][2 * h] * inv_s, acc[tt + 1][2 * h + 1] * inv_s);
        *(uint32_t*)(rowp + p) = v;
      }
    }
    if constexpr (NT == 1) {
      const int i = warp;
      const int p = B >= 64 ? 64 * (i >> 3) + 16 * c + 2 * (i & 7) : 8 * c + 2 * i;
      uint16_t v;
      asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(v) : "f"(acc[0][2 * h + 1] * inv_s), "f"(acc[0][2 * h] * inv_s));
      *(uint16_t*)(rowp + p) = v;
    }
  }
}

}  // namespace bhb

namespace bhb {
// ---------------- kernel D (b >= 256, few rows): two passes, split K over 8 warps ----------------
// CTA: 16 rows x NS columns; warp w handles K in [w b/8, (w+1) b/8) for all NS columns, partial sums meet in shared
// memory. Pass 1 (D1): H = bf16(silu(gate @ B1) * (up @ B1)) -> scratch [R][B]. Pass 2 (D2): h8 = e4m3(sat((H @ B2) / s)).
// Both B operands are K-major in natural column order (row j = column j of B).
template <int B, int NS, bool P1>
__global__ void __launch_bounds__(256) dk_kernel(
    const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ bt, void* __restrict__ out,
    const float* __restrict__ s_ptr, int n, int nb, int R)
{
  constexpr int NT = NS / 8, KW = B / 8, NCH = KW / 32, NA = P1 ? 2 : 1;
  __shared__ float red[8][16][NS * NA + 1];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
  const int r0 = blockIdx.x * 16 + g, n0 = blockIdx.y * NS, kb = warp * KW + 8 * c;

  uint4 av[NA][2][NCH], bv[NT][NCH];
  // fusedblock_p change: the B slice does not depend on the previous kernel, so it is loaded before the programmatic
  // dependent launch wait (overlapping the GEMM's tail); A (gu or H) only after it.
  #pragma unroll
  for (int t = 0; t < NT; ++t)
    #pragma unroll
    for (int ch = 0; ch < NCH; ++ch) bv[t][ch] = ldg_nc_v4(bt + (size_t)(n0 + 8 * t + g) * B + kb + 32 * ch);
  FBP_PDL_WAIT();
  #pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int r = r0 + 8 * h;
    if (r < R) {
      const __nv_bfloat16* p;
      if constexpr (P1) { const int m = r / nb, j = r - m * nb; p = a + (size_t)m * 2 * n + (size_t)j * B + kb; }
      else p = a + (size_t)r * B + kb;
      #pragma unroll
      for (int o = 0; o < NA; ++o)
        #pragma unroll
        for (int ch = 0; ch < NCH; ++ch) av[o][h][ch] = ldg_cg_v4(p + (size_t)o * n + 32 * ch);
    } else {
      #pragma unroll
      for (int o = 0; o < NA; ++o)
        #pragma unroll
        for (int ch = 0; ch < NCH; ++ch) av[o][h][ch] = make_uint4(0, 0, 0, 0);
    }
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
        mma16816(acc[o][t], av[o][0][ch].x, av[o][1][ch].x, av[o][0][ch].y, av[o][1][ch].y, bv[t][ch].x, bv[t][ch].y);
        mma16816(acc[o][t], av[o][0][ch].z, av[o][1][ch].z, av[o][0][ch].w, av[o][1][ch].w, bv[t][ch].z, bv[t][ch].w);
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
    if (r < R) {
      if constexpr (P1) {
        *(uint32_t*)((__nv_bfloat16*)out + (size_t)r * B + n0 + col) =
            pack_bf16(silu_f(v[0][0]) * v[0][1], silu_f(v[1][0]) * v[1][1]);
      } else {
        const float inv_s = 1.0f / __ldg(s_ptr);
        uint16_t q;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(q) : "f"(v[1][0] * inv_s), "f"(v[0][0] * inv_s));
        *(uint16_t*)((uint8_t*)out + (size_t)r * B + n0 + col) = q;
      }
    }
  }
}
}  // namespace bhb

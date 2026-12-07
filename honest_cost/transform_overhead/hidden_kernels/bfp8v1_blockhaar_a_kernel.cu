// bfp8v1_blockhaar_a_kernel.cu (protocol v1, 2026-12-07): kernel E (kE, b = 32 decode) of bfp8_blockhaar_a_cuda.py
// with an independent block for up (protocol v1): G = gate @ B1g, U = up @ B1u, H = silu(G) * U, Y = H @ B2. The only
// change in the kernel: the up GEMM's B fragments are loaded from B1u instead of B1g (one more 8-byte __ldg per
// (k-step, n-tile) per lane). HEADER (helpers) copied verbatim from bfp8_blockhaar_a_cuda.py.

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cudaTypedefs.h>
#include <torch/types.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <stdint.h>

// ------------------------------------------------------------------ PTX helpers (copied from blockhaar_a_cuda.HEADER)
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ unsigned long long gtimer() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory"); return t; }
__device__ __forceinline__ bool mbar_try(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  return ok != 0;
}
// bounded wait: never hangs; on timeout (2 s) sets *err and returns (results are then wrong, no fault)
__device__ __forceinline__ void wait_bar(uint32_t bar, uint32_t parity, int* err) {
  if (mbar_try(bar, parity)) return;
  const unsigned long long t0 = gtimer();
  while (!mbar_try(bar, parity)) {
    if (gtimer() - t0 > 2000000000ull) { atomicOr(err, 1); return; }
  }
}
__device__ __forceinline__ void fence_barrier_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void named_bar(int id, int count) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(count) : "memory"); }
__device__ __forceinline__ void named_arrive(int id, int count) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(count) : "memory"); }

__device__ __forceinline__ void tma_load_2d(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
               :: "r"(dst), "l"((uint64_t)tm), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void tma_load_3d(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];"
               :: "r"(dst), "l"((uint64_t)tm), "r"(bar), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
__device__ __forceinline__ void tma_load_4d(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, int c2, int c3) {
  asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5, %6}], [%2];"
               :: "r"(dst), "l"((uint64_t)tm), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "r"(c3) : "memory");
}
__device__ __forceinline__ void tma_store_3d(const CUtensorMap* tm, uint32_t src, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group [%0, {%2, %3, %4}], [%1];"
               :: "l"((uint64_t)tm), "r"(src), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
__device__ __forceinline__ void bulk_commit() { asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void bulk_wait_read() { asm volatile("cp.async.bulk.wait_group.read %0;" :: "n"(N) : "memory"); }
template <int N> __device__ __forceinline__ void bulk_wait() { asm volatile("cp.async.bulk.wait_group %0;" :: "n"(N) : "memory"); }

__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }

// shared-memory matrix descriptor, K-major, swizzled (swz: 1 = 128B, 2 = 64B, 3 = 32B), SBO = stride of 8-row groups
__device__ __forceinline__ uint64_t make_desc(uint32_t saddr, uint32_t sbo, uint32_t swz) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(sbo >> 4) << 32) | ((uint64_t)swz << 62);
}

__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
  uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ uint16_t pack_e4m3(float lo, float hi) {
  uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo)); return r;
}
// SiLU in FP32 as baseline v2: silu(g) = g / (1 + exp(-g)) with ex2.approx + rcp/div.approx (--use_fast_math: __expf,
// __fdividef). No tanh.approx anywhere in this module.
__device__ __forceinline__ float silu_f(float g) { return __fdividef(g, 1.0f + __expf(-g)); }
__device__ __forceinline__ void st_shared_u16(uint32_t addr, uint16_t v) {
  asm volatile("st.shared.u16 [%0], %1;" :: "r"(addr), "h"(v) : "memory");
}
template <int MASK> __device__ __forceinline__ uint32_t swz(uint32_t off) { return off ^ (((off >> 7) & MASK) << 4); }
__device__ __forceinline__ void st_shared_u32(uint32_t addr, uint32_t v) {
  asm volatile("st.shared.u32 [%0], %1;" :: "r"(addr), "r"(v) : "memory");
}
__device__ __forceinline__ uint32_t cluster_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
__device__ __forceinline__ uint32_t mapa_u32(uint32_t addr, uint32_t rank) {
  uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank)); return r;
}
__device__ __forceinline__ void cluster_sync_all() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
__device__ __forceinline__ void cluster_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }
// programmatic dependent launch (PDL): a K1 kernel lets the K2 grid launch early; K2 waits for K1's completion (and the
// visibility of all its writes) before its first read of K1's output. Both are no-ops without the launch attribute.
__device__ __forceinline__ void pdl_launch_dependents() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void st_cluster_f32(uint32_t addr, float v) {
  asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(addr), "f"(v) : "memory");
}

// ------------------------------------------------------------------ 1 x 128 block-scaled FP8 output (README.md)
// s = max(amax, 1e-10) / 448; q = fp8(clamp(y * 448 / max(amax, 1e-10), +-448)) (satfinite clamps)
__device__ __forceinline__ float amax2(float m, float a, float b) { return fmaxf(m, fmaxf(fabsf(a), fabsf(b))); }
__device__ __forceinline__ float quad_max(float m) {           // the 4 lanes of a quad hold the 4 column pairs of 8 columns
  m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
  m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
  return m;
}
template <int GR> __device__ __forceinline__ float rows_max(float m) {   // GR consecutive rows: lanes 4 (and 8) apart
  if constexpr (GR >= 2) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 4));
  if constexpr (GR >= 4) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 8));
  return m;
}
__device__ __forceinline__ float scale_of(float amax) { return fmaxf(amax, 1e-10f) * (1.0f / 448.0f); }
__device__ __forceinline__ float inv_of(float amax) { return __fdividef(448.0f, fmaxf(amax, 1e-10f)); }

// ------------------------------------------------------------------ host
static PFN_cuTensorMapEncodeTiled_v12000 g_encode = nullptr;
static void init_encode() {
  if (g_encode) return;
  cudaDriverEntryPointQueryResult q;
  void* fn = nullptr;
  cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q);
  TORCH_CHECK(fn != nullptr && q == cudaDriverEntryPointSuccess, "cuTensorMapEncodeTiled not available");
  g_encode = (PFN_cuTensorMapEncodeTiled_v12000)fn;
}
static CUtensorMap make_map(void* ptr, CUtensorMapDataType dt, int rank, const uint64_t* dims, const uint64_t* strides_bytes,
                            const uint32_t* box, CUtensorMapSwizzle sw) {
  init_encode();
  CUtensorMap m;
  cuuint64_t d[5], st[5]; cuuint32_t b[5], es[5];
  for (int i = 0; i < rank; ++i) { d[i] = dims[i]; b[i] = box[i]; es[i] = 1; }
  for (int i = 0; i < rank - 1; ++i) st[i] = strides_bytes[i];
  CUresult r = g_encode(&m, dt, rank, ptr, d, st, b, es, CU_TENSOR_MAP_INTERLEAVE_NONE, sw,
                        CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
  return m;
}
static CUtensorMapSwizzle sw_for(int bytes) {
  return bytes >= 128 ? CU_TENSOR_MAP_SWIZZLE_128B : bytes == 64 ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_32B;
}
// the scale tensor: FP32 (M, n/128), element (t, g) at data_ptr + g * ld + t; checked again here (the Python wrapper checks
// it first): every index the kernels write is < (n/128 - 1) * ld + M <= the storage behind data_ptr
static void check_hs(const torch::Tensor& hs, int64_t M, int64_t n) {
  TORCH_CHECK(hs.is_cuda() && hs.scalar_type() == at::kFloat && hs.dim() == 2, "hs: CUDA float32 2-D");
  TORCH_CHECK(hs.size(0) == M && hs.size(1) == n / 128 && hs.stride(0) == 1 && hs.stride(1) >= M, "hs: shape (M, n/128), strides (1, ld >= M)");
  const int64_t need = (int64_t)(hs.storage_offset() + (n / 128 - 1) * hs.stride(1) + M) * 4;
  TORCH_CHECK((int64_t)hs.storage().nbytes() >= need, "hs: storage too small");
  TORCH_CHECK(((uintptr_t)hs.data_ptr() % 4) == 0, "hs: 4-byte alignment");
}
static void check_err(const torch::Tensor& err) {
  TORCH_CHECK(err.is_cuda() && err.scalar_type() == at::kInt && err.numel() >= 1, "err: CUDA int32 flag");
}
// launch with the PDL attribute when pdl (the kernel must call pdl_wait() before reading the previous kernel's output)
template <typename... KArgs, typename... Args>
static void launch_maybe_pdl(void (*kern)(KArgs...), dim3 grid, dim3 block, size_t smem, bool pdl, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid; cfg.blockDim = block; cfg.dynamicSmemBytes = smem; cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at_[1];
  at_[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at_[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at_; cfg.numAttrs = pdl ? 1 : 0;
  cudaError_t e = cudaLaunchKernelEx(&cfg, kern, args...);
  TORCH_CHECK(e == cudaSuccess, "launch failed: ", cudaGetErrorString(e));
}


// st_f32 copied verbatim from bfp8_blockhaar_a_cuda.py (KERNEL_D): bounds-predicated FP32 store, flag when CHK
template <bool CHK> __device__ __forceinline__ void st_f32(float* base, long idx, long lim, float v, int* err) {
  if (idx < 0 || idx >= lim) { if constexpr (CHK) atomicOr(err, 16); return; }
  base[idx] = v;
}
// mma16816 copied verbatim from bfp8_blockhaar_a_cuda.py (KERNEL_D)
__device__ __forceinline__ void mma16816(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// ------------------------------------------------------------------ kernel E: register-resident path, b = 32 / 64
// One warp = 16 rows x all b columns, no shared memory: X fragments and pre-arranged B1/B2 fragments come straight from
// global memory (L2/L1), G and U by mma.sync, H = silu(G) * U repacked in registers as the A fragments of Y = H @ B2,
// 1 x 128 FP8 stored from registers: a group = GR = 128 / BK consecutive rows (blocks) of a token (warp rows start at
// multiples of 16 and nb % GR == 0, so groups never straddle warps); scale by one lane per group.
template <int BK, bool CHK>
__global__ void __launch_bounds__(128)
kE_v1(const __nv_bfloat16* __restrict__ gu, const uint2* __restrict__ B1f, const uint2* __restrict__ B1uf, const uint2* __restrict__ B2f,
      uint8_t* __restrict__ out,
   float* __restrict__ hs, int ld, int R, int nb, int n, long lim_s, int* err) {
  constexpr int NN = BK / 8, KK = BK / 16, GR = 128 / BK;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, q = lane & 3, r4 = lane >> 2;
  const int row0 = (blockIdx.x * 4 + warp) * 16;
  if (row0 >= R) return;
  const uint32_t* pg[2];
  bool ok[2];
  long rowo[2];
  int tk[2], jk[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int rho = row0 + r4 + 8 * h;
    ok[h] = rho < R;
    const int t = ok[h] ? rho / nb : 0, j = ok[h] ? rho - t * nb : 0;
    tk[h] = t; jk[h] = j;
    pg[h] = (const uint32_t*)(gu + (long)t * 2 * n + (long)j * BK) + q;
    rowo[h] = (long)t * n + (long)j * BK;
  }
  const int uo = n / 2;
  float ag[NN][4], au[NN][4];
#pragma unroll
  for (int i = 0; i < NN; ++i)
#pragma unroll
    for (int e = 0; e < 4; ++e) { ag[i][e] = 0.f; au[i][e] = 0.f; }
#pragma unroll
  for (int kk = 0; kk < KK; ++kk) {
    uint32_t xg[4], xu[4];
    xg[0] = ok[0] ? __ldg(pg[0] + 8 * kk) : 0u;      xg[1] = ok[1] ? __ldg(pg[1] + 8 * kk) : 0u;
    xg[2] = ok[0] ? __ldg(pg[0] + 8 * kk + 4) : 0u;  xg[3] = ok[1] ? __ldg(pg[1] + 8 * kk + 4) : 0u;
    xu[0] = ok[0] ? __ldg(pg[0] + uo + 8 * kk) : 0u;      xu[1] = ok[1] ? __ldg(pg[1] + uo + 8 * kk) : 0u;
    xu[2] = ok[0] ? __ldg(pg[0] + uo + 8 * kk + 4) : 0u;  xu[3] = ok[1] ? __ldg(pg[1] + uo + 8 * kk + 4) : 0u;
#pragma unroll
    for (int nn = 0; nn < NN; ++nn) {
      const uint2 bf = __ldg(B1f + (kk * NN + nn) * 32 + lane);      // U_gate's block B1g
      const uint2 bu = __ldg(B1uf + (kk * NN + nn) * 32 + lane);     // v1: U_up's block B1u (independent)
      mma16816(ag[nn], xg[0], xg[1], xg[2], xg[3], bf.x, bf.y);
      mma16816(au[nn], xu[0], xu[1], xu[2], xu[3], bu.x, bu.y);
    }
  }
  uint32_t hf[KK][4];
#pragma unroll
  for (int kk = 0; kk < KK; ++kk) {
    hf[kk][0] = pack_bf16(silu_f(ag[2 * kk][0]) * au[2 * kk][0], silu_f(ag[2 * kk][1]) * au[2 * kk][1]);
    hf[kk][1] = pack_bf16(silu_f(ag[2 * kk][2]) * au[2 * kk][2], silu_f(ag[2 * kk][3]) * au[2 * kk][3]);
    hf[kk][2] = pack_bf16(silu_f(ag[2 * kk + 1][0]) * au[2 * kk + 1][0], silu_f(ag[2 * kk + 1][1]) * au[2 * kk + 1][1]);
    hf[kk][3] = pack_bf16(silu_f(ag[2 * kk + 1][2]) * au[2 * kk + 1][2], silu_f(ag[2 * kk + 1][3]) * au[2 * kk + 1][3]);
  }
  float ay[NN][4];
#pragma unroll
  for (int i = 0; i < NN; ++i)
#pragma unroll
    for (int e = 0; e < 4; ++e) ay[i][e] = 0.f;
#pragma unroll
  for (int kk = 0; kk < KK; ++kk)
#pragma unroll
    for (int nn = 0; nn < NN; ++nn) {
      const uint2 bf = __ldg(B2f + (kk * NN + nn) * 32 + lane);
      mma16816(ay[nn], hf[kk][0], hf[kk][1], hf[kk][2], hf[kk][3], bf.x, bf.y);
    }
  // ---- 1 x 128: amax over the row (quad) and GR rows (lanes 4 / 8 apart); out-of-range rows hold zeros
  float m[2], inv[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    m[h] = 0.f;
#pragma unroll
    for (int nn = 0; nn < NN; ++nn) m[h] = amax2(m[h], ay[nn][2 * h], ay[nn][2 * h + 1]);
    m[h] = rows_max<GR>(quad_max(m[h]));
    inv[h] = inv_of(m[h]);
  }
  const bool odd = (lane & 1) != 0;
  const int c = 2 * q;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    uint8_t* rowp = out + rowo[h];
#pragma unroll
    for (int nn = 0; nn < NN; nn += 2) {
      const uint32_t a = pack_e4m3(ay[nn][2 * h] * inv[h], ay[nn][2 * h + 1] * inv[h]);
      const uint32_t bb = pack_e4m3(ay[nn + 1][2 * h] * inv[h], ay[nn + 1][2 * h + 1] * inv[h]);
      const uint32_t y = __shfl_xor_sync(0xffffffffu, odd ? a : bb, 1);
      if (ok[h]) {
        if (!odd) *(uint32_t*)(rowp + 8 * nn + c) = a | (y << 16);
        else *(uint32_t*)(rowp + 8 * nn + 8 + c - 2) = y | (bb << 16);
      }
    }
    if (ok[h] && q == 0 && (r4 & (GR - 1)) == 0) st_f32<CHK>(hs, (long)(jk[h] / GR) * ld + tk[h], lim_s, scale_of(m[h]), err);
  }
}


static void check_frag(const torch::Tensor& f, int64_t b, const char* nm) {
  TORCH_CHECK(f.is_cuda() && f.scalar_type() == at::kBFloat16 && f.is_contiguous() && f.numel() == b * b &&
              ((uintptr_t)f.data_ptr() % 16) == 0, "decode_small_v1: ", nm, " must be contiguous CUDA bf16 fragments of b x b, 16-B aligned");
}
void decode_small_v1(torch::Tensor gu, torch::Tensor b1f, torch::Tensor b1uf, torch::Tensor b2f, torch::Tensor h8, torch::Tensor hs,
                     int64_t b, int64_t chk, torch::Tensor err) {
  const at::cuda::CUDAGuard guard(gu.device());
  const int64_t M = h8.size(0), n = h8.size(1), nb = n / b, R = M * nb;
  check_hs(hs, M, n);
  TORCH_CHECK(b == 32 && n % b == 0 && nb % (128 / b) == 0, "decode_small_v1: b must be 32 (decode, protocol v1)");
  check_frag(b1f, b, "B1g"); check_frag(b1uf, b, "B1u"); check_frag(b2f, b, "B2");
  TORCH_CHECK(gu.is_cuda() && h8.is_cuda() && gu.scalar_type() == at::kBFloat16 && h8.element_size() == 1, "dtypes");
  TORCH_CHECK(gu.is_contiguous() && h8.is_contiguous() && gu.size(0) == M && gu.size(1) == 2 * n, "shapes");
  TORCH_CHECK(((uintptr_t)gu.data_ptr() % 16) == 0 && ((uintptr_t)h8.data_ptr() % 16) == 0, "alignment");
  TORCH_CHECK(M >= 1 && R < (1LL << 31) && M * 2 * n < (1LL << 31), "M range (32-bit indexing)");
  TORCH_CHECK(!chk || (err.numel() >= 1 && err.scalar_type() == at::kInt), "err flag");
  const int grid = (int)((R + 63) / 64);
  const long ld = hs.stride(1), lim_s = (n / 128 - 1) * ld + M;
  int* ep = err.numel() > 0 ? err.data_ptr<int>() : nullptr;
  auto st = at::cuda::getCurrentCUDAStream();
#define KEV1_(CHK_) kE_v1<32, CHK_><<<grid, 128, 0, st>>>((const __nv_bfloat16*)gu.data_ptr(), (const uint2*)b1f.data_ptr(), \
    (const uint2*)b1uf.data_ptr(), (const uint2*)b2f.data_ptr(), (uint8_t*)h8.data_ptr(), hs.data_ptr<float>(), (int)ld, (int)R, \
    (int)nb, (int)n, lim_s, ep)
  if (chk) KEV1_(true); else KEV1_(false);
#undef KEV1_
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

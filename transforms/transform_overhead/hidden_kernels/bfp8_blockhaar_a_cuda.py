# CUDA C++ kernels for bfp8_blockhaar_a (helper): the blockhaar_a kernels (TMA + mbarrier + wgmma / mma.sync, sm_90a)
# ported to the block-scaled FP8 output format of README.md, compiled with load_inline into
# hidden_kernels/build/bfp8_blockhaar_a/. Copied from blockhaar_a_cuda.py (kernels A, G, S, D, E); the changes are the
# output stage of every kernel that writes h8: per (token, 128-channel group) amax of y, s = max(amax, 1e-10) / 448,
# q = fp8(y * 448 / max(amax, 1e-10)) (cvt.rn.satfinite), and the token-major scale write hs[g * ld + t].
# A group of 128 channels is
#   b >= 128: 128 consecutive columns of one (token, block) row: per-thread max + 2 quad shuffles (wgmma / mma layout);
#   b = 64 / 32: 2 / 4 consecutive rows (blocks) of one token: + 1 / 2 more shuffles (rows 8 apart live in lanes 4 apart).
#   Tiles hold whole groups: R_box (blocks per tile) is a multiple of 128 / b (checked on the host).
# K2 of the decode path (kDq) keeps 16 output columns per CTA and forms the 128-column group amax across a cluster of
# 8 CTAs through distributed shared memory.
import os, torch
from torch.utils.cpp_extension import load_inline

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.join(HERE, "build", "bfp8_blockhaar_a")


def _wgmma_wrappers(ns=(32, 64, 128, 256)):
    out = []
    for n in ns:
        na = n // 2
        regs = ", ".join(f"%{i}" for i in range(na))
        outs = ", ".join(f'"+f"(d[{i}])' for i in range(na))
        # SS: A and B from shared memory (descriptors)
        out.append(f"""
__device__ __forceinline__ void wgmma_ss_n{n}(float (&d)[{na}], uint64_t da, uint64_t db, int scale_d) {{
  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{na + 2}, 0;\\n"
    "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{na}, %{na + 1}, p, 1, 1, 0, 0;\\n}}\\n"
    : {outs} : "l"(da), "l"(db), "r"(scale_d));
}}""")
        # RS: A from registers (4 x bf16x2), B from shared memory
        out.append(f"""
__device__ __forceinline__ void wgmma_rs_n{n}(float (&d)[{na}], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                               uint64_t db, int scale_d) {{
  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{na + 5}, 0;\\n"
    "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, {{%{na}, %{na + 1}, %{na + 2}, %{na + 3}}}, %{na + 4}, p, 1, 1, 0;\\n}}\\n"
    : {outs} : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(db), "r"(scale_d));
}}""")
        out.append(f"""
__device__ __forceinline__ void fence_acc(float (&d)[{na}]) {{
#pragma unroll
  for (int i = 0; i < {na}; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
}}""")
    return "\n".join(out)


HEADER = r"""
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

"""

KERNEL_A = r"""
// ------------------------------------------------------------------ kernel A: b <= 128, B1 and B2 resident in smem
// 2 consumer warpgroups (each: 64*SUB rows per tile, alternating tiles) + 1 producer warp (TMA).
// Output: per (token, group) amax over GR = 128 / BK consecutive rows (blocks of one token; R_box % GR == 0).
template <int BK, int SUB, int STAGES>
struct CfgA {
  static constexpr int ROWS = 64 * SUB;
  static constexpr int KC = BK >= 64 ? BK / 64 : 1;      // K chunks of the smem layout
  static constexpr int KW = BK >= 64 ? 64 : BK;          // chunk width (elements)
  static constexpr int ROWB = KW * 2;                    // bytes per row in a chunk
  static constexpr int SWZ = ROWB == 128 ? 1 : 2;        // descriptor swizzle: 128B or 64B
  static constexpr int SBO = 8 * ROWB;
  static constexpr int BMAT = BK * BK * 2;
  static constexpr int XCHUNK = ROWS * ROWB;
  static constexpr int XT = KC * XCHUNK;                 // one [ROWS x BK] BF16 tile
  static constexpr int STAGE = 2 * XT;                   // gate + up
  static constexpr int YT = ROWS * BK;                   // FP8 staging tile
  static constexpr int OFF_B1 = 0, OFF_B2 = BMAT, OFF_X = 2 * BMAT;
  static constexpr int OFF_Y = OFF_X + STAGES * STAGE;
  static constexpr int OFF_BAR = OFF_Y + 4 * YT;         // 2 WGs x 2 buffers
  static constexpr int SMEM = OFF_BAR + 256 + 1024;
  static constexpr int YMASK = BK == 128 ? 7 : BK == 64 ? 3 : 1;
  static constexpr int GR = 128 / BK;                    // rows per 128-channel group
  static constexpr int NSC = ROWS / GR;                  // scales per tile (one per group)
  static constexpr int LROWS = SUB == 1 ? 6 : SUB == 2 ? 7 : 8;   // log2(ROWS)
  static_assert((1 << LROWS) == ROWS, "kA: ROWS");
};

template <int N> struct WG;
#define WG_SPEC(N) template <> struct WG<N> { \
  static __device__ __forceinline__ void ss(float (&d)[N / 2], uint64_t a, uint64_t b, int s) { wgmma_ss_n##N(d, a, b, s); } \
  static __device__ __forceinline__ void rs(float (&d)[N / 2], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t b, int s) { wgmma_rs_n##N(d, a0, a1, a2, a3, b, s); } };
WG_SPEC(32) WG_SPEC(64) WG_SPEC(128) WG_SPEC(256)

// OCC = CTAs per SM. OCC == 1: 384 threads (producer warpgroup, setmaxnreg); OCC >= 2: 288 threads (one producer warp, no
// setmaxnreg), so that more consumer warpgroups fit per SM (registers: 65536 / (288 OCC)).
template <int OCC> struct ThrA { static constexpr int N = OCC == 1 ? 384 : 288; };
template <int BK, int SUB, int STAGES, int OCC>
__global__ void __launch_bounds__(ThrA<OCC>::N, OCC)
kA(const __grid_constant__ CUtensorMap tmX, const __grid_constant__ CUtensorMap tmB1,
   const __grid_constant__ CUtensorMap tmB2, const __grid_constant__ CUtensorMap tmY,
   float* __restrict__ hs, int ld, long lim_s, int M, int nb, int num_tiles, int JT, int R_box, int T_box, int* __restrict__ err) {
  using C = CfgA<BK, SUB, STAGES>;
  static_assert(STAGES % 2 == 0, "each stage must belong to one consumer warpgroup");
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  const uint32_t sbase = smem_u32(smem);
  // bar_b: B1 resident (GEMM1), bar_b2: B2 resident (GEMM2); B2 is requested after the first tile's X, so that GEMM1 of
  // the first tile does not wait for B2 (decode latency)
  const uint32_t bar_full = sbase + C::OFF_BAR, bar_empty = bar_full + 8 * STAGES, bar_b = bar_empty + 8 * STAGES, bar_b2 = bar_b + 8;
  static_assert(8 * (2 * STAGES + 2) <= 256, "kA: barrier area");
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

  if (tid == 0) {
    for (int s = 0; s < STAGES; ++s) { mbar_init(bar_full + 8 * s, 1); mbar_init(bar_empty + 8 * s, 1); }
    mbar_init(bar_b, 1);
    mbar_init(bar_b2, 1);
    fence_barrier_init();
  }
  __syncthreads();

  const int rlog = __ffs(R_box) - 1;                 // R_box is a power of two (host-checked)
  if (warp >= 8) {                                   // ---------------- producer warpgroup (one thread issues TMA)
    if constexpr (OCC == 1) asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (warp == 8 && lane == 0) {
      mbar_expect_tx(bar_b, C::BMAT);
      for (int kc = 0; kc < C::KC; ++kc) tma_load_2d(sbase + C::OFF_B1 + kc * BK * C::ROWB, &tmB1, bar_b, kc * C::KW, 0);
      bool b2_sent = false;
      for (int i = 0;; ++i) {
        const int tile = blockIdx.x + i * gridDim.x;
        if (tile >= num_tiles) break;
        const int s = i % STAGES;
        if (i >= STAGES) wait_bar(bar_empty + 8 * s, ((i / STAGES) + 1) & 1, err);
        const int j0 = (tile % JT) * R_box, t0 = (tile / JT) * T_box;
        const uint32_t fb = bar_full + 8 * s;
        mbar_expect_tx(fb, C::STAGE);
        const uint32_t xs = sbase + C::OFF_X + s * C::STAGE;
        for (int kc = 0; kc < C::KC; ++kc) {
          tma_load_4d(xs + kc * C::XCHUNK, &tmX, fb, kc * C::KW, j0, 0, t0);
          tma_load_4d(xs + C::XT + kc * C::XCHUNK, &tmX, fb, kc * C::KW, j0, 1, t0);
        }
        if (!b2_sent) {                              // after the first tile's X: B2 (needed only by GEMM2)
          mbar_expect_tx(bar_b2, C::BMAT);
          for (int kc = 0; kc < C::KC; ++kc) tma_load_2d(sbase + C::OFF_B2 + kc * BK * C::ROWB, &tmB2, bar_b2, kc * C::KW, 0);
          b2_sent = true;
        }
      }
      if (!b2_sent) {                                // no tile for this CTA (the host never launches one): complete bar_b2 anyway
        mbar_expect_tx(bar_b2, C::BMAT);
        for (int kc = 0; kc < C::KC; ++kc) tma_load_2d(sbase + C::OFF_B2 + kc * BK * C::ROWB, &tmB2, bar_b2, kc * C::KW, 0);
      }
    }
    return;
  }

  // ---------------- consumers
  if constexpr (OCC == 1) asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
  const int wg = warp >> 2, wi = warp & 3;
  // v16: the tile's scales are staged here (index = tile row / GR) and written after the WG barrier by consecutive threads
  // for consecutive tokens of one group (T_box >= 8: one 32-byte hs sector per group instead of one per scale)
  __shared__ float scs[2][2][C::NSC];                // [wg][buf][row / GR]
  wait_bar(bar_b, 0, err);
  int nloc = 0;
  for (int i = wg;; i += 2, ++nloc) {
    const int tile = blockIdx.x + i * gridDim.x;
    if (tile >= num_tiles) break;
    const int j0 = (tile % JT) * R_box, t0 = (tile / JT) * T_box;
    const int s = i % STAGES;
    wait_bar(bar_full + 8 * s, (i / STAGES) & 1, err);
    const uint32_t xs = sbase + C::OFF_X + s * C::STAGE;
    const int buf = nloc & 1;
    const uint32_t ys = sbase + C::OFF_Y + (wg * 2 + buf) * C::YT;
#pragma unroll 1
    for (int sub = 0; sub < SUB; ++sub) {
      float ag[BK / 2], au[BK / 2];
      wgmma_fence();
#pragma unroll
      for (int kc = 0; kc < C::KC; ++kc)
#pragma unroll
        for (int k = 0; k < C::KW / 16; ++k) {
          const uint64_t db = make_desc(sbase + C::OFF_B1 + kc * BK * C::ROWB + k * 32, C::SBO, C::SWZ);
          const uint32_t xa = xs + kc * C::XCHUNK + sub * 64 * C::ROWB + k * 32;
          WG<BK>::ss(ag, make_desc(xa, C::SBO, C::SWZ), db, (kc | k) != 0);
          WG<BK>::ss(au, make_desc(xa + C::XT, C::SBO, C::SWZ), db, (kc | k) != 0);
        }
      wgmma_commit();
      wgmma_wait<0>();
      fence_acc(ag); fence_acc(au);
      if (sub == SUB - 1 && wi == 0 && lane == 0) mbar_arrive(bar_empty + 8 * s);   // stage free
      uint32_t hf[BK / 4];
#pragma unroll
      for (int p = 0; p < BK / 4; ++p) {
        const float h0 = silu_f(ag[2 * p]) * au[2 * p], h1 = silu_f(ag[2 * p + 1]) * au[2 * p + 1];
        hf[p] = pack_bf16(h0, h1);
      }
      float ay[BK / 2];
      wait_bar(bar_b2, 0, err);                      // B2 resident (completes once; later tiles pass at once)
      wgmma_fence();
#pragma unroll
      for (int kk = 0; kk < BK / 16; ++kk) {
        const uint64_t db = make_desc(sbase + C::OFF_B2 + (kk * 16 / C::KW) * BK * C::ROWB + ((kk * 16) % C::KW) * 2, C::SBO, C::SWZ);
        WG<BK>::rs(ay, hf[4 * kk], hf[4 * kk + 1], hf[4 * kk + 2], hf[4 * kk + 3], db, kk != 0);
      }
      wgmma_commit();
      wgmma_wait<0>();
      fence_acc(ay);
      // ---- 1 x 128 group amax: rows r and r + 8 of this thread, over BK columns (quad) and GR rows
      float m0 = 0.f, m1 = 0.f;
#pragma unroll
      for (int j = 0; j < BK / 8; ++j) { m0 = amax2(m0, ay[4 * j], ay[4 * j + 1]); m1 = amax2(m1, ay[4 * j + 2], ay[4 * j + 3]); }
      m0 = rows_max<C::GR>(quad_max(m0)); m1 = rows_max<C::GR>(quad_max(m1));
      const float i0 = inv_of(m0), i1 = inv_of(m1);
      if (sub == 0) {                                // staging buffer free? (store issued 2 tiles ago)
        if (wi == 0 && lane == 0) bulk_wait_read<1>();
        named_bar(1 + wg, 128);
      }
      const int r = sub * 64 + wi * 16 + (lane >> 2), c = 2 * (lane & 3);
#pragma unroll
      for (int j = 0; j < BK / 8; ++j) {
        st_shared_u16(ys + swz<C::YMASK>(r * BK + 8 * j + c), pack_e4m3(ay[4 * j] * i0, ay[4 * j + 1] * i0));
        st_shared_u16(ys + swz<C::YMASK>((r + 8) * BK + 8 * j + c), pack_e4m3(ay[4 * j + 2] * i1, ay[4 * j + 3] * i1));
      }
      if ((lane & 3) == 0 && ((lane >> 2) & (C::GR - 1)) == 0) {      // one lane per group: stage the scale
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const int rr = r + 8 * hh;                 // < ROWS, a multiple of GR (lane >> 2 is)
          scs[wg][buf][rr / C::GR] = scale_of(hh ? m1 : m0);
        }
      }
    }
    fence_proxy_async();
    named_bar(1 + wg, 128);                          // FP8 staging and scale staging complete (this WG)
    if (wi == 0 && lane == 0) {
      tma_store_3d(&tmY, ys, 0, j0, t0);
      bulk_commit();
    }
    {                                                // scales: thread s -> token ttl = s mod T_box, group gl = s / T_box
      const int tlog = C::LROWS - rlog;              // T_box = ROWS / R_box (both powers of two, host-checked)
      for (int sx = wi * 32 + lane; sx < C::NSC; sx += 128) {
        const int ttl = sx & ((1 << tlog) - 1), gl = sx >> tlog;     // gl < R_box / GR, ttl < T_box
        const int rr = (ttl << rlog) + gl * C::GR;                   // tile row of the group's first block (< ROWS)
        const int tt = t0 + ttl, jj = j0 + gl * C::GR;
        const long si = (long)(jj / C::GR) * ld + tt;
        if (tt < M && jj < nb && si < lim_s) hs[si] = scs[wg][buf][rr / C::GR];
      }
    }
  }
  if (wi == 0 && lane == 0) bulk_wait_read<0>();
}
"""

HOST = r"""
template <int BK, int SUB, int STAGES, int OCC>
static void run_A(torch::Tensor gu, torch::Tensor h8, torch::Tensor hs, torch::Tensor b1t, torch::Tensor b2t,
                  int R_box, int T_box, int grid, torch::Tensor err) {
  using C = CfgA<BK, SUB, STAGES>;
  static_assert(OCC == 1 || OCC * (C::SMEM + 1024) <= 233472, "OCC CTAs per SM must fit in shared memory");
  TORCH_CHECK(R_box > 0 && (R_box & (R_box - 1)) == 0, "R_box must be a power of two");
  const int64_t M = h8.size(0), n = h8.size(1), nb = n / BK;
  TORCH_CHECK(R_box * T_box == C::ROWS, "R_box * T_box must equal ROWS");
  TORCH_CHECK(R_box % C::GR == 0, "R_box must hold whole 128-channel groups");
  check_hs(hs, M, n);
  uint64_t xd[4] = {(uint64_t)BK, (uint64_t)nb, 2, (uint64_t)M};
  uint64_t xs[3] = {(uint64_t)BK * 2, (uint64_t)n * 2, (uint64_t)n * 4};
  uint32_t xb[4] = {(uint32_t)C::KW, (uint32_t)R_box, 1, (uint32_t)T_box};
  CUtensorMap tmX = make_map(gu.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 4, xd, xs, xb, sw_for(C::ROWB));
  uint64_t bd[2] = {(uint64_t)BK, (uint64_t)BK}; uint64_t bs[1] = {(uint64_t)BK * 2}; uint32_t bb[2] = {(uint32_t)C::KW, (uint32_t)BK};
  CUtensorMap tmB1 = make_map(b1t.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, bd, bs, bb, sw_for(C::ROWB));
  CUtensorMap tmB2 = make_map(b2t.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, bd, bs, bb, sw_for(C::ROWB));
  uint64_t yd[3] = {(uint64_t)BK, (uint64_t)nb, (uint64_t)M}; uint64_t ys[2] = {(uint64_t)BK, (uint64_t)n};
  uint32_t yb[3] = {(uint32_t)BK, (uint32_t)R_box, (uint32_t)T_box};
  CUtensorMap tmY = make_map(h8.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, yd, ys, yb, sw_for(BK));
  const int JT = (int)((nb + R_box - 1) / R_box), TT = (int)((M + T_box - 1) / T_box);
  const int num_tiles = JT * TT;
  if (grid <= 0) grid = 132 * OCC;
  grid = std::min(grid, num_tiles);
  auto kern = kA<BK, SUB, STAGES, OCC>;
  static bool attr = false;
  if (!attr) {
    TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM) == cudaSuccess, "kA: smem attribute");
    int occ_got = 0;
    TORCH_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_got, kern, ThrA<OCC>::N, C::SMEM) == cudaSuccess && occ_got >= OCC,
                "kA: fewer than OCC CTAs per SM fit (", occ_got, ")");
    attr = true;
  }
  const long ld = hs.stride(1), lim_s = (n / 128 - 1) * ld + M;
  kern<<<grid, ThrA<OCC>::N, C::SMEM, at::cuda::getCurrentCUDAStream()>>>(tmX, tmB1, tmB2, tmY, hs.data_ptr<float>(), (int)ld, lim_s,
      (int)M, (int)nb, num_tiles, JT, R_box, T_box, err.data_ptr<int>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void fused_small(torch::Tensor gu, torch::Tensor h8, torch::Tensor hs, torch::Tensor b1t, torch::Tensor b2t,
                 int64_t b, int64_t sub, int64_t stages, int64_t R_box, int64_t T_box, int64_t grid, int64_t occ, torch::Tensor err) {
  const at::cuda::CUDAGuard guard(gu.device());
  check_err(err);
#define DISPATCH_A(BK_, SUB_, ST_, OCC_) if (b == BK_ && sub == SUB_ && stages == ST_ && occ == OCC_) { run_A<BK_, SUB_, ST_, OCC_>(gu, h8, hs, b1t, b2t, (int)R_box, (int)T_box, (int)grid, err); return; }
  DISPATCH_A(32, 1, 6, 1) DISPATCH_A(32, 2, 6, 1) DISPATCH_A(32, 4, 4, 1) DISPATCH_A(64, 1, 6, 1) DISPATCH_A(64, 2, 4, 1) DISPATCH_A(128, 1, 4, 1)
  DISPATCH_A(32, 1, 6, 2) DISPATCH_A(32, 2, 4, 2) DISPATCH_A(32, 1, 4, 2)
  DISPATCH_A(32, 1, 4, 3) DISPATCH_A(32, 1, 6, 3) DISPATCH_A(64, 1, 4, 2)
  TORCH_CHECK(false, "fused_small: unsupported config");
}
"""

KERNEL_G = r'''// ------------------------------------------------------------------ kernel G: persistent GEMM, 128 x BN tiles, K steps of 64
// DUAL (K1): G = Xg @ B1[:, n-tile], U = Xu @ B1[:, n-tile], H = silu(G) * U -> BF16 (3D view of H)
// !DUAL (K2): Y = H @ B2[:, n-tile] -> 1 x 128 block-scaled FP8 (3D view of h8; BN = 256: two groups per row) + scales
// 2 consumer warpgroups (64 rows each, cooperative on the tile) + 1 producer warp.
template <bool DUAL, int BN, int STAGES>
struct CfgG {
  static constexpr int BM = 128;
  static constexpr int A_BYTES = BM * 128;               // [128 rows][64 bf16]
  static constexpr int NA = DUAL ? 2 : 1;
  static constexpr int B_BYTES = BN * 128;               // [BN rows][64 bf16]
  static constexpr int STAGE = NA * A_BYTES + B_BYTES;
  static constexpr int OUT_BYTES = DUAL ? BM * BN * 2 : BM * BN;
  static constexpr int OFF_OUT = STAGES * STAGE;
  static constexpr int OFF_BAR = OFF_OUT + OUT_BYTES;
  static constexpr int SMEM = OFF_BAR + 256 + 1024;
  static constexpr int NACC = BN / 2;                    // floats per thread per accumulator (64 x BN / 128 threads)
  static constexpr int OUT_HALF = BM * 128;              // bytes of one 64-col (bf16) / 128-col (fp8) store box
  static constexpr int NHALF = DUAL ? BN / 64 : BN / 128;
};

template <bool DUAL, int BN, int STAGES>
__global__ void __launch_bounds__(384, 1)
kG(const __grid_constant__ CUtensorMap tmA, const __grid_constant__ CUtensorMap tmB, const __grid_constant__ CUtensorMap tmO,
   float* __restrict__ hs, int ld, long lim_s, int M, int nb, int BK, int num_ctiles, int JT, int R_box, int T_box, int KS, int NT,
   int* __restrict__ err) {
  using C = CfgG<DUAL, BN, STAGES>;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  const uint32_t sbase = smem_u32(smem);
  const uint32_t bar_full = sbase + C::OFF_BAR, bar_empty = bar_full + 8 * STAGES;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rlog = __ffs(R_box) - 1;                 // R_box is a power of two (host-checked)

  if (tid == 0) {
    for (int s = 0; s < STAGES; ++s) { mbar_init(bar_full + 8 * s, 1); mbar_init(bar_empty + 8 * s, 2); }
    fence_barrier_init();
  }
  __syncthreads();

  if constexpr (DUAL) pdl_launch_dependents();       // K1: the K2 grid may launch now (it waits for our completion)
  if (warp >= 8) {                                   // ---------------- producer warpgroup (one thread issues TMA)
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (warp == 8 && lane == 0) {
      if constexpr (!DUAL) pdl_wait();               // K2: H is complete and visible before the first load of it
      int g = 0;
      for (int tau = blockIdx.x; tau < num_ctiles; tau += gridDim.x) {
        const int rt = tau / NT, nt = tau % NT;
        const int j0 = (rt % JT) * R_box, t0 = (rt / JT) * T_box, n0 = nt * BN;
        for (int ks = 0; ks < KS; ++ks, ++g) {
          const int s = g % STAGES;
          if (g >= STAGES) wait_bar(bar_empty + 8 * s, ((g / STAGES) + 1) & 1, err);
          const uint32_t fb = bar_full + 8 * s, st = sbase + s * C::STAGE;
          mbar_expect_tx(fb, C::STAGE);
          if constexpr (DUAL) {
            tma_load_4d(st, &tmA, fb, ks * 64, j0, 0, t0);
            tma_load_4d(st + C::A_BYTES, &tmA, fb, ks * 64, j0, 1, t0);
          } else {
            tma_load_3d(st, &tmA, fb, ks * 64, j0, t0);
          }
          tma_load_2d(st + C::NA * C::A_BYTES, &tmB, fb, ks * 64, n0);
        }
      }
    }
  } else {                                           // ---------------- consumers (cooperative)
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
    const int wg = warp >> 2, wi = warp & 3;
    const uint32_t out_s = sbase + C::OFF_OUT;
    int g = 0;
    for (int tau = blockIdx.x; tau < num_ctiles; tau += gridDim.x) {
      const int rt = tau / NT, nt = tau % NT;
      const int j0 = (rt % JT) * R_box, t0 = (rt / JT) * T_box;
      float acc0[C::NACC];
      float acc1[DUAL ? C::NACC : 1];
      for (int ks = 0; ks < KS; ++ks, ++g) {
        const int s = g % STAGES;
        wait_bar(bar_full + 8 * s, (g / STAGES) & 1, err);
        const uint32_t st = sbase + s * C::STAGE;
        wgmma_fence();
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const uint32_t a = st + wg * 64 * 128 + k * 32;
          const uint64_t db = make_desc(st + C::NA * C::A_BYTES + k * 32, 1024, 1);
          if constexpr (DUAL) {
            WG<BN>::ss(acc0, make_desc(a, 1024, 1), db, (ks | k) != 0);
            WG<BN>::ss(acc1, make_desc(a + C::A_BYTES, 1024, 1), db, (ks | k) != 0);
          } else {
            WG<BN>::ss(acc0, make_desc(a, 1024, 1), db, (ks | k) != 0);
          }
        }
        wgmma_commit();
        if (ks > 0) {
          wgmma_wait<1>();
          if (wi == 0 && lane == 0) mbar_arrive(bar_empty + 8 * ((g - 1) % STAGES));
        }
      }
      wgmma_wait<0>();
      fence_acc(acc0);
      if constexpr (DUAL) fence_acc(acc1);
      if (wi == 0 && lane == 0) mbar_arrive(bar_empty + 8 * ((g - 1) % STAGES));
      // ---- epilogue: registers -> swizzled staging -> TMA store
      const int r = wg * 64 + wi * 16 + (lane >> 2), c = 2 * (lane & 3);
      if constexpr (DUAL) {
        if (tid == 0) bulk_wait_read<0>();
        named_bar(1, 256);
#pragma unroll
        for (int j = 0; j < BN / 8; ++j) {
          const int col = 8 * j + c, h = col / 64, cc = col % 64;
          const uint32_t base = out_s + h * C::OUT_HALF;
          st_shared_u32(base + swz<7>(r * 128 + cc * 2),
                        pack_bf16(silu_f(acc0[4 * j]) * acc1[4 * j], silu_f(acc0[4 * j + 1]) * acc1[4 * j + 1]));
          st_shared_u32(base + swz<7>((r + 8) * 128 + cc * 2),
                        pack_bf16(silu_f(acc0[4 * j + 2]) * acc1[4 * j + 2], silu_f(acc0[4 * j + 3]) * acc1[4 * j + 3]));
        }
      } else {
        constexpr int NG = BN / 128;                 // 128-column groups per row in this tile
        float m[NG][2];
#pragma unroll
        for (int h = 0; h < NG; ++h) { m[h][0] = 0.f; m[h][1] = 0.f; }
#pragma unroll
        for (int j = 0; j < BN / 8; ++j) {
          m[j / 16][0] = amax2(m[j / 16][0], acc0[4 * j], acc0[4 * j + 1]);
          m[j / 16][1] = amax2(m[j / 16][1], acc0[4 * j + 2], acc0[4 * j + 3]);
        }
        float inv[NG][2];
#pragma unroll
        for (int h = 0; h < NG; ++h) {
          m[h][0] = quad_max(m[h][0]); m[h][1] = quad_max(m[h][1]);
          inv[h][0] = inv_of(m[h][0]); inv[h][1] = inv_of(m[h][1]);
        }
        if (tid == 0) bulk_wait_read<0>();
        named_bar(1, 256);
#pragma unroll
        for (int j = 0; j < BN / 8; ++j) {
          const int col = 8 * j + c, h = col / 128, cc = col % 128;
          const uint32_t base = out_s + h * C::OUT_HALF;
          st_shared_u16(base + swz<7>(r * 128 + cc), pack_e4m3(acc0[4 * j] * inv[j / 16][0], acc0[4 * j + 1] * inv[j / 16][0]));
          st_shared_u16(base + swz<7>((r + 8) * 128 + cc), pack_e4m3(acc0[4 * j + 2] * inv[j / 16][1], acc0[4 * j + 3] * inv[j / 16][1]));
        }
        if ((lane & 3) == 0) {
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const int rr = r + 8 * hh, tt = t0 + (rr >> rlog), jj = j0 + (rr & (R_box - 1));
            if (tt < M && jj < nb) {
#pragma unroll
              for (int h = 0; h < NG; ++h) {
                const long si = (long)(jj * (BK / 128) + nt * NG + h) * ld + tt;
                if (si < lim_s) hs[si] = scale_of(m[h][hh]);
              }
            }
          }
        }
      }
      fence_proxy_async();
      named_bar(1, 256);
      if (tid == 0) {
#pragma unroll
        for (int h = 0; h < C::NHALF; ++h)
          tma_store_3d(&tmO, out_s + h * C::OUT_HALF, nt * BN + h * (DUAL ? 64 : 128), j0, t0);
        bulk_commit();
      }
    }
    if (tid == 0) bulk_wait<0>();
  }
}
'''

HOST_G = r'''template <bool DUAL, int BN, int STAGES>
static void run_G(torch::Tensor a, torch::Tensor bt, torch::Tensor out, torch::Tensor hs, int64_t M, int64_t n, int BK,
                  int R_box, int T_box, int grid, torch::Tensor err, bool pdl = false) {
  using C = CfgG<DUAL, BN, STAGES>;
  const int64_t nb = n / BK;
  TORCH_CHECK(R_box * T_box == 128, "R_box * T_box must equal 128");
  TORCH_CHECK(R_box > 0 && (R_box & (R_box - 1)) == 0, "R_box must be a power of two");
  TORCH_CHECK(BK % BN == 0 && BK % 128 == 0 && BK >= 256, "b");
  if (!DUAL) check_hs(hs, M, n);
  CUtensorMap tmA, tmB, tmO;
  if (DUAL) {
    uint64_t d[4] = {(uint64_t)BK, (uint64_t)nb, 2, (uint64_t)M}; uint64_t st[3] = {(uint64_t)BK * 2, (uint64_t)n * 2, (uint64_t)n * 4};
    uint32_t bx[4] = {64, (uint32_t)R_box, 1, (uint32_t)T_box};
    tmA = make_map(a.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 4, d, st, bx, CU_TENSOR_MAP_SWIZZLE_128B);
  } else {
    uint64_t d[3] = {(uint64_t)BK, (uint64_t)nb, (uint64_t)M}; uint64_t st[2] = {(uint64_t)BK * 2, (uint64_t)n * 2};
    uint32_t bx[3] = {64, (uint32_t)R_box, (uint32_t)T_box};
    tmA = make_map(a.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, d, st, bx, CU_TENSOR_MAP_SWIZZLE_128B);
  }
  {
    uint64_t d[2] = {(uint64_t)BK, (uint64_t)BK}; uint64_t st[1] = {(uint64_t)BK * 2};
    uint32_t bx[2] = {64, (uint32_t)BN};
    tmB = make_map(bt.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, d, st, bx, CU_TENSOR_MAP_SWIZZLE_128B);
  }
  if (DUAL) {
    uint64_t d[3] = {(uint64_t)BK, (uint64_t)nb, (uint64_t)M}; uint64_t st[2] = {(uint64_t)BK * 2, (uint64_t)n * 2};
    uint32_t bx[3] = {64, (uint32_t)R_box, (uint32_t)T_box};
    tmO = make_map(out.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, d, st, bx, CU_TENSOR_MAP_SWIZZLE_128B);
  } else {
    uint64_t d[3] = {(uint64_t)BK, (uint64_t)nb, (uint64_t)M}; uint64_t st[2] = {(uint64_t)BK, (uint64_t)n};
    uint32_t bx[3] = {128, (uint32_t)R_box, (uint32_t)T_box};
    tmO = make_map(out.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, d, st, bx, CU_TENSOR_MAP_SWIZZLE_128B);
  }
  const int JT = (int)((nb + R_box - 1) / R_box), TT = (int)((M + T_box - 1) / T_box);
  const int RT = JT * TT, NT = BK / BN, KS = BK / 64;
  const int num_ctiles = RT * NT;
  auto kern = kG<DUAL, BN, STAGES>;
  static bool attr = false;
  if (!attr) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM); attr = true; }
  if (grid <= 0) grid = 132;
  grid = std::min(grid, num_ctiles);
  float* hsp = DUAL ? nullptr : hs.data_ptr<float>();
  const long ld = DUAL ? 0 : hs.stride(1), lim_s = DUAL ? 0 : (n / 128 - 1) * ld + M;
  launch_maybe_pdl(kern, dim3(grid), dim3(384), C::SMEM, pdl && !DUAL, tmA, tmB, tmO, hsp, (int)ld, lim_s, (int)M, (int)nb, BK, num_ctiles,
      JT, R_box, T_box, KS, NT, err.data_ptr<int>());
}

void gemm_k1(torch::Tensor gu, torch::Tensor b1t, torch::Tensor hbuf, int64_t M, int64_t n, int64_t b,
             int64_t R_box, int64_t T_box, int64_t grid, torch::Tensor err) {
  const at::cuda::CUDAGuard guard(gu.device());
  check_err(err);
  run_G<true, 128, 4>(gu, b1t, hbuf, hbuf, M, n, (int)b, (int)R_box, (int)T_box, (int)grid, err);
}
void gemm_k2(torch::Tensor hbuf, torch::Tensor b2t, torch::Tensor h8, torch::Tensor hs, int64_t M, int64_t n, int64_t b,
             int64_t R_box, int64_t T_box, int64_t grid, torch::Tensor err, int64_t pdl) {
  const at::cuda::CUDAGuard guard(hbuf.device());
  check_err(err);
  run_G<false, 256, 4>(hbuf, b2t, h8, hs, M, n, (int)b, (int)R_box, (int)T_box, (int)grid, err, pdl != 0);
}
'''

KERNEL_S = r'''// ------------------------------------------------------------------ kernel S: B-stationary split GEMM (b = 256, 512)
// CTA c keeps the 128-column slice (c % NSL) of B1^T (K1, DUAL) or B2^T (K2) resident (KB x 128 bf16), and streams the
// A operand (X gate/up, or H) of 64-row tiles in 64-wide K steps through a ring. 2 consumer WGs ping-pong on tiles (ring
// consumed in tile order: TURN barriers); epilogue (K1: silu*mul -> BF16 H, K2: one 128-column group per row -> amax,
// FP8 + scale) staged per WG, TMA store.
// SW = slice width (output columns per CTA): 128, or 64 for K1 only (b = 1024: a 128-column slice of B1 does not fit; more
// CTAs at small M). SW = 64: B chunks [64 rows][64] (8 KB), wgmma n = 64, one 64-column BF16 store box per tile.
template <int SW> struct WgS;
template <> struct WgS<128> { static __device__ __forceinline__ void ss(float (&d)[64], uint64_t a, uint64_t b, int s) { wgmma_ss_n128(d, a, b, s); } };
template <> struct WgS<64> { static __device__ __forceinline__ void ss(float (&d)[32], uint64_t a, uint64_t b, int s) { wgmma_ss_n64(d, a, b, s); } };
// RES = false (K2 of b = 1024, whose 128-column B2 slice (256 KB) does not fit): the B chunk of every K step is streamed
// through the ring together with the A chunk (slot = A chunk + B chunk), nothing is resident.
template <bool DUAL, int KB, int NX, int SW = 128, bool RES = true>
struct CfgS {
  static_assert(SW == 128 || (SW == 64 && DUAL), "kS: SW 64 only for K1 (a K2 group needs 128 columns)");
  static constexpr int KS = KB / 64;
  static constexpr int BCH = SW * 128;                     // one B chunk: [SW rows][64 bf16]
  static constexpr int BSL = RES ? KS * BCH : 0;           // resident slice: KS chunks (none if streamed)
  static constexpr int ASZ = DUAL ? 16384 : 8192;          // A chunk(s) of one K step: [64 rows][64] (x 2 for gate | up)
  static constexpr int SLOT = RES ? ASZ : ASZ + BCH;
  static constexpr int OBYTES = DUAL ? 128 * SW : 8192;    // per-WG staging: [64 x SW] bf16 / [64 x 128] fp8
  static constexpr int OFF_X = BSL, OFF_O = OFF_X + NX * SLOT, OFF_BAR = OFF_O + 2 * OBYTES;
  static constexpr int BARB = (8 * (2 * NX + 1) + 255) / 256 * 256;   // full[NX], empty[NX], B (was a fixed 256: NX = 16 needs 264)
  static constexpr int SMEM = OFF_BAR + BARB + 1024;
  static_assert(SMEM <= 232448, "kS: shared memory");
};

template <bool DUAL, int KB, int NX, int SW = 128, bool RES = true>
__global__ void __launch_bounds__(384, 1)
kS(const __grid_constant__ CUtensorMap tmA, const __grid_constant__ CUtensorMap tmB, const __grid_constant__ CUtensorMap tmO,
   float* __restrict__ hs, int ld, long lim_s, int M, int nb, int num_rt, int JT, int R_box, int T_box, int* __restrict__ err) {
  using C = CfgS<DUAL, KB, NX, SW, RES>;
  static_assert(8 * (2 * NX + 1) <= C::BARB, "kS: barrier area");
  constexpr int NSL = KB / SW;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  const uint32_t sbase = smem_u32(smem);
  const uint32_t bar_full = sbase + C::OFF_BAR, bar_empty = bar_full + 8 * NX, bar_b = bar_empty + 8 * NX;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int slice = blockIdx.x % NSL, grp = blockIdx.x / NSL, ngrp = gridDim.x / NSL;
  const int rlog = __ffs(R_box) - 1;                 // R_box is a power of two (host-checked)
  int nloc = 0;
  for (int t = grp; t < num_rt; t += ngrp) ++nloc;
  if constexpr (DUAL) pdl_launch_dependents();       // K1: the K2 grid may launch now (it waits for our completion)

  if (tid == 0) {
    for (int q = 0; q < NX; ++q) { mbar_init(bar_full + 8 * q, 1); mbar_init(bar_empty + 8 * q, 1); }
    mbar_init(bar_b, 1);
    fence_barrier_init();
  }
  __syncthreads();

  if (warp >= 8) {                                   // ---------------- producer warpgroup
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (warp == 8 && lane == 0) {
      if constexpr (RES) {
        mbar_expect_tx(bar_b, C::BSL);
        for (int kc = 0; kc < C::KS; ++kc) tma_load_2d(sbase + kc * C::BCH, &tmB, bar_b, kc * 64, slice * SW);
      }
      if constexpr (!DUAL) pdl_wait();               // K2: H is complete and visible before the first load of it
      int q = 0;
      for (int i = 0; i < nloc; ++i) {
        const int rt = grp + i * ngrp;
        const int j0 = (rt % JT) * R_box, t0 = (rt / JT) * T_box;
        for (int kc = 0; kc < C::KS; ++kc, ++q) {
          const int sl = q % NX;
          if (q >= NX) wait_bar(bar_empty + 8 * sl, ((q / NX) + 1) & 1, err);
          const uint32_t fb = bar_full + 8 * sl, dst = sbase + C::OFF_X + sl * C::SLOT;
          mbar_expect_tx(fb, C::SLOT);
          if constexpr (DUAL) {
            tma_load_4d(dst, &tmA, fb, kc * 64, j0, 0, t0);
            tma_load_4d(dst + 8192, &tmA, fb, kc * 64, j0, 1, t0);
          } else {
            tma_load_3d(dst, &tmA, fb, kc * 64, j0, t0);
          }
          if constexpr (!RES) tma_load_2d(dst + C::ASZ, &tmB, fb, kc * 64, slice * SW);   // streamed B chunk
        }
      }
    }
    __syncwarp();
  } else {                                           // ---------------- consumers (ping-pong)
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
    const int wg = warp >> 2, wi = warp & 3;
    const bool leader = (wi == 0 && lane == 0);
    const uint32_t ost = sbase + C::OFF_O + wg * C::OBYTES;
    const int r = wi * 16 + (lane >> 2), c = 2 * (lane & 3);
    if constexpr (RES) wait_bar(bar_b, 0, err);
    for (int i = wg; i < nloc; i += 2) {
      const int rt = grp + i * ngrp;
      const int j0 = (rt % JT) * R_box, t0 = (rt / JT) * T_box;
      if (i >= 1) named_bar(3 + wg, 256);
      float a0[SW / 2];
      float a1[DUAL ? SW / 2 : 1];
      int q = i * C::KS;
      for (int kc = 0; kc < C::KS; ++kc, ++q) {
        const int sl = q % NX;
        wait_bar(bar_full + 8 * sl, (q / NX) & 1, err);
        const uint32_t xa = sbase + C::OFF_X + sl * C::SLOT;
        wgmma_fence();
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const uint64_t db = make_desc((RES ? sbase + kc * C::BCH : xa + C::ASZ) + k * 32, 1024, 1);
          WgS<SW>::ss(a0, make_desc(xa + k * 32, 1024, 1), db, (kc | k) != 0);
          if constexpr (DUAL) WgS<SW>::ss(a1, make_desc(xa + 8192 + k * 32, 1024, 1), db, (kc | k) != 0);
        }
        wgmma_commit();
        if (kc > 0) {
          wgmma_wait<1>();
          if (leader) mbar_arrive(bar_empty + 8 * ((q - 1) % NX));
        }
      }
      if (i + 1 < nloc) named_arrive(3 + (wg ^ 1), 256);
      wgmma_wait<0>();
      fence_acc(a0);
      if constexpr (DUAL) fence_acc(a1);
      if (leader) mbar_arrive(bar_empty + 8 * ((q - 1) % NX));
      // ---- epilogue -> staging -> TMA store
      if constexpr (DUAL) {
        if (leader) bulk_wait_read<0>();
        named_bar(1 + wg, 128);
#pragma unroll
        for (int j = 0; j < SW / 8; ++j) {
          const int col = 8 * j + c, h = col >> 6, cc = col & 63;
          const uint32_t base = ost + h * 8192;
          st_shared_u32(base + swz<7>(r * 128 + cc * 2), pack_bf16(silu_f(a0[4 * j]) * a1[4 * j], silu_f(a0[4 * j + 1]) * a1[4 * j + 1]));
          st_shared_u32(base + swz<7>((r + 8) * 128 + cc * 2), pack_bf16(silu_f(a0[4 * j + 2]) * a1[4 * j + 2], silu_f(a0[4 * j + 3]) * a1[4 * j + 3]));
        }
      } else {
        float m0 = 0.f, m1 = 0.f;
#pragma unroll
        for (int j = 0; j < 16; ++j) { m0 = amax2(m0, a0[4 * j], a0[4 * j + 1]); m1 = amax2(m1, a0[4 * j + 2], a0[4 * j + 3]); }
        m0 = quad_max(m0); m1 = quad_max(m1);
        const float i0 = inv_of(m0), i1 = inv_of(m1);
        if (leader) bulk_wait_read<0>();
        named_bar(1 + wg, 128);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          st_shared_u16(ost + swz<7>(r * 128 + 8 * j + c), pack_e4m3(a0[4 * j] * i0, a0[4 * j + 1] * i0));
          st_shared_u16(ost + swz<7>((r + 8) * 128 + 8 * j + c), pack_e4m3(a0[4 * j + 2] * i1, a0[4 * j + 3] * i1));
        }
        if ((lane & 3) == 0) {
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const int rr = r + 8 * hh, tt = t0 + (rr >> rlog), jj = j0 + (rr & (R_box - 1));
            const long si = (long)(jj * NSL + slice) * ld + tt;
            if (tt < M && jj < nb && si < lim_s) hs[si] = scale_of(hh ? m1 : m0);
          }
        }
      }
      fence_proxy_async();
      named_bar(1 + wg, 128);
      if (leader) {
        if constexpr (DUAL) {
          tma_store_3d(&tmO, ost, slice * SW, j0, t0);
          if constexpr (SW == 128) tma_store_3d(&tmO, ost + 8192, slice * SW + 64, j0, t0);
        } else {
          tma_store_3d(&tmO, ost, slice * 128, j0, t0);
        }
        bulk_commit();
      }
    }
    if (leader) bulk_wait<0>();
  }
}

template <bool DUAL, int KB, int NX, int SW = 128, bool RES = true>
static void run_S(torch::Tensor a, torch::Tensor bt, torch::Tensor out, torch::Tensor hs, int64_t M, int64_t n, int R_box, int T_box,
                  torch::Tensor err, bool pdl = false) {
  using C = CfgS<DUAL, KB, NX, SW, RES>;
  const int64_t nb = n / KB;
  TORCH_CHECK(R_box * T_box == 64, "R_box * T_box must be 64");
  TORCH_CHECK(R_box > 0 && (R_box & (R_box - 1)) == 0, "R_box must be a power of two");
  if (!DUAL) check_hs(hs, M, n);
  CUtensorMap tmA, tmB, tmO;
  if (DUAL) {
    uint64_t d[4] = {(uint64_t)KB, (uint64_t)nb, 2, (uint64_t)M}; uint64_t st[3] = {(uint64_t)KB * 2, (uint64_t)n * 2, (uint64_t)n * 4};
    uint32_t bx[4] = {64, (uint32_t)R_box, 1, (uint32_t)T_box};
    tmA = make_map(a.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 4, d, st, bx, CU_TENSOR_MAP_SWIZZLE_128B);
    uint64_t od[3] = {(uint64_t)KB, (uint64_t)nb, (uint64_t)M}; uint64_t ost[2] = {(uint64_t)KB * 2, (uint64_t)n * 2};
    uint32_t obx[3] = {64, (uint32_t)R_box, (uint32_t)T_box};
    tmO = make_map(out.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, od, ost, obx, CU_TENSOR_MAP_SWIZZLE_128B);
  } else {
    uint64_t d[3] = {(uint64_t)KB, (uint64_t)nb, (uint64_t)M}; uint64_t st[2] = {(uint64_t)KB * 2, (uint64_t)n * 2};
    uint32_t bx[3] = {64, (uint32_t)R_box, (uint32_t)T_box};
    tmA = make_map(a.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, d, st, bx, CU_TENSOR_MAP_SWIZZLE_128B);
    uint64_t od[3] = {(uint64_t)KB, (uint64_t)nb, (uint64_t)M}; uint64_t ost[2] = {(uint64_t)KB, (uint64_t)n};
    uint32_t obx[3] = {128, (uint32_t)R_box, (uint32_t)T_box};
    tmO = make_map(out.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, od, ost, obx, CU_TENSOR_MAP_SWIZZLE_128B);
  }
  {
    uint64_t d[2] = {(uint64_t)KB, (uint64_t)KB}; uint64_t st[1] = {(uint64_t)KB * 2}; uint32_t bx[2] = {64, (uint32_t)SW};
    tmB = make_map(bt.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, d, st, bx, CU_TENSOR_MAP_SWIZZLE_128B);
  }
  TORCH_CHECK(bt.is_contiguous() && bt.scalar_type() == at::kBFloat16 && bt.size(0) == KB && bt.size(1) == KB, "kS: B^T must be KB x KB bf16");
  const int JT = (int)((nb + R_box - 1) / R_box), TT = (int)((M + T_box - 1) / T_box);
  const int num_rt = JT * TT;
  constexpr int NSL = KB / SW;
  static_assert(NSL <= 132, "kS: slices");
  int ngrp = std::max(1, std::min(132 / NSL, num_rt));
  auto kern = kS<DUAL, KB, NX, SW, RES>;
  static bool attr = false;
  if (!attr) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM); attr = true; }
  float* hsp = DUAL ? nullptr : hs.data_ptr<float>();
  const long ld = DUAL ? 0 : hs.stride(1), lim_s = DUAL ? 0 : (n / 128 - 1) * ld + M;
  launch_maybe_pdl(kern, dim3(ngrp * NSL), dim3(384), C::SMEM, pdl && !DUAL, tmA, tmB, tmO, hsp, (int)ld, lim_s, (int)M, (int)nb, num_rt,
      JT, R_box, T_box, err.data_ptr<int>());
}

void slice_k1(torch::Tensor gu, torch::Tensor b1t, torch::Tensor hbuf, int64_t M, int64_t n, int64_t b,
              int64_t R_box, int64_t T_box, torch::Tensor err, int64_t sw) {
  const at::cuda::CUDAGuard guard(gu.device());
  check_err(err);
  if (b == 512 && sw == 128) { run_S<true, 512, 4>(gu, b1t, hbuf, hbuf, M, n, (int)R_box, (int)T_box, err); return; }
  if (b == 256 && sw == 128) { run_S<true, 256, 8>(gu, b1t, hbuf, hbuf, M, n, (int)R_box, (int)T_box, err); return; }
  if (b == 1024 && sw == 64) { run_S<true, 1024, 4, 64>(gu, b1t, hbuf, hbuf, M, n, (int)R_box, (int)T_box, err); return; }
  if (b == 512 && sw == 64) { run_S<true, 512, 8, 64>(gu, b1t, hbuf, hbuf, M, n, (int)R_box, (int)T_box, err); return; }
  if (b == 256 && sw == 64) { run_S<true, 256, 8, 64>(gu, b1t, hbuf, hbuf, M, n, (int)R_box, (int)T_box, err); return; }
  TORCH_CHECK(false, "slice_k1: unsupported b");
}
void slice_k2(torch::Tensor hbuf, torch::Tensor b2t, torch::Tensor h8, torch::Tensor hs, int64_t M, int64_t n, int64_t b,
              int64_t R_box, int64_t T_box, torch::Tensor err, int64_t pdl) {
  const at::cuda::CUDAGuard guard(hbuf.device());
  check_err(err);
  if (b == 512) { run_S<false, 512, 10>(hbuf, b2t, h8, hs, M, n, (int)R_box, (int)T_box, err, pdl != 0); return; }
  if (b == 1024) { run_S<false, 1024, 8, 128, false>(hbuf, b2t, h8, hs, M, n, (int)R_box, (int)T_box, err, pdl != 0); return; }
  if (b == 256) { run_S<false, 256, 16>(hbuf, b2t, h8, hs, M, n, (int)R_box, (int)T_box, err, pdl != 0); return; }
  TORCH_CHECK(false, "slice_k2: unsupported b");
}
'''

KERNEL_D = r'''
// ------------------------------------------------------------------ checked global accesses (CHK = true: first runs)
template <bool CHK> __device__ __forceinline__ uint32_t ld_u32(const uint32_t* base, long idx, long lim, int* err) {
  if constexpr (CHK) { if (idx < 0 || idx >= lim) { atomicOr(err, 1); return 0u; } }
  return __ldg(base + idx);
}
template <bool CHK> __device__ __forceinline__ uint2 ld_u2(const uint2* base, long idx, long lim, int* err) {
  if constexpr (CHK) { if (idx < 0 || idx >= lim) { atomicOr(err, 2); return make_uint2(0u, 0u); } }
  return __ldg(base + idx);
}
template <bool CHK> __device__ __forceinline__ void st_u32(uint8_t* base, long off, long lim, uint32_t v, int* err) {
  if constexpr (CHK) { if (off < 0 || off + 4 > lim || (off & 3)) { atomicOr(err, 4); return; } }
  *(uint32_t*)(base + off) = v;
}
template <bool CHK> __device__ __forceinline__ void st_u16(uint8_t* base, long off, long lim, uint16_t v, int* err) {
  if constexpr (CHK) { if (off < 0 || off + 2 > lim || (off & 1)) { atomicOr(err, 8); return; } }
  *(uint16_t*)(base + off) = v;
}
// new stores of this port (scales; kDq's FP8): always bounds-checked against a host-passed extent (flag only if CHK)
template <bool CHK> __device__ __forceinline__ void st_f32(float* base, long idx, long lim, float v, int* err) {
  if (idx < 0 || idx >= lim) { if constexpr (CHK) atomicOr(err, 16); return; }
  base[idx] = v;
}
template <bool CHK> __device__ __forceinline__ void st_u16b(uint8_t* base, long off, long lim, uint16_t v, int* err) {
  if (off < 0 || off + 2 > lim || (off & 1)) { if constexpr (CHK) atomicOr(err, 8); return; }
  *(uint16_t*)(base + off) = v;
}

// ------------------------------------------------------------------ kernel D: decode path (small M), b >= 256
// mma.sync m16n8k16 (bf16 -> fp32). CTA (slice, row block): 16 output columns x 16*MR rows; 8 warps split K = b,
// partial sums reduced through smem. kD (K1): H = silu(Xg @ B1) * (Xu @ B1) -> BF16 scratch. kDq (K2): Y = H @ B2 ->
// 1 x 128 FP8: a cluster of 8 CTAs (slices 8c .. 8c + 7 = one 128-column group) shares the per-row partial amax through
// distributed shared memory. B fragments pre-arranged on the host:
// Bf[((kk * b/8 + nn) * 32 + lane)] = {B[k][n], B[k+1][n] | B[k+8][n], B[k+9][n]} with n = 8 nn + lane/4, k = 16 kk + 2 (lane%4).
__device__ __forceinline__ void mma16816(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// main loop shared by kD / kDq: acc[x][mi][ni][4] over this warp's K range
template <int MR, int NA, bool CHK>
__device__ __forceinline__ void kd_mainloop(float (&acc)[NA][MR][2][4], const __nv_bfloat16* __restrict__ A, const uint2* __restrict__ Bf,
    int R, int nb, int n, int b, long ldA, long lim_a, long lim_b, int* err) {
  const int slice = blockIdx.x, rb = blockIdx.y;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, q = lane & 3, r4 = lane >> 2;
  const int nn8 = b / 8;
  const int kw = b / 8, kk0 = warp * kw / 16, kk1 = (warp + 1) * kw / 16;
  const uint32_t* Aw = (const uint32_t*)A;
#pragma unroll
  for (int a = 0; a < NA; ++a)
#pragma unroll
    for (int mi = 0; mi < MR; ++mi)
#pragma unroll
      for (int ni = 0; ni < 2; ++ni)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[a][mi][ni][e] = 0.f;
  long woff[MR][2];
  bool ok[MR][2];
#pragma unroll
  for (int mi = 0; mi < MR; ++mi)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int rho = rb * 16 * MR + mi * 16 + r4 + 8 * h;
      ok[mi][h] = rho < R;
      const int t = ok[mi][h] ? rho / nb : 0, j = ok[mi][h] ? rho - t * nb : 0;
      woff[mi][h] = ((long)t * ldA + (long)j * b) / 2 + q;
    }
  const long up_off = n / 2;                       // up rows are n bf16 = n/2 words after gate rows
  for (int kk = kk0; kk < kk1; ++kk) {
    const uint2 b0 = ld_u2<CHK>(Bf, ((long)kk * nn8 + slice * 2) * 32 + lane, lim_b, err);
    const uint2 b1 = ld_u2<CHK>(Bf, ((long)kk * nn8 + slice * 2 + 1) * 32 + lane, lim_b, err);
#pragma unroll
    for (int mi = 0; mi < MR; ++mi) {
      uint32_t a[NA][4];
#pragma unroll
      for (int x = 0; x < NA; ++x) {
        const long off = (x ? up_off : 0) + kk * 8;
        a[x][0] = ok[mi][0] ? ld_u32<CHK>(Aw, woff[mi][0] + off, lim_a, err) : 0u;
        a[x][1] = ok[mi][1] ? ld_u32<CHK>(Aw, woff[mi][1] + off, lim_a, err) : 0u;
        a[x][2] = ok[mi][0] ? ld_u32<CHK>(Aw, woff[mi][0] + off + 4, lim_a, err) : 0u;
        a[x][3] = ok[mi][1] ? ld_u32<CHK>(Aw, woff[mi][1] + off + 4, lim_a, err) : 0u;
      }
#pragma unroll
      for (int x = 0; x < NA; ++x) {
        mma16816(acc[x][mi][0], a[x][0], a[x][1], a[x][2], a[x][3], b0.x, b0.y);
        mma16816(acc[x][mi][1], a[x][0], a[x][1], a[x][2], a[x][3], b1.x, b1.y);
      }
    }
  }
}

template <int MR, bool CHK>
__global__ void __launch_bounds__(256)
kD(const __nv_bfloat16* __restrict__ A, const uint2* __restrict__ Bf, uint8_t* __restrict__ out,
   int R, int nb, int n, int b, long ldA, long lim_a, long lim_b, long lim_o, int* err) {
  constexpr int NA = 2;
  constexpr int NP = MR * 2 * 2;                   // value pairs per lane per accumulator set: [mi][ni][half]
  extern __shared__ __align__(16) float red[];     // [8 warps][32 lanes][NP][NA][2]
  const int slice = blockIdx.x, rb = blockIdx.y;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  float acc[NA][MR][2][4];
  kd_mainloop<MR, NA, CHK>(acc, A, Bf, R, nb, n, b, ldA, lim_a, lim_b, err);
  // ---- cross-warp reduction
  float* myred = red + ((size_t)warp * 32 + lane) * NP * NA * 2;
#pragma unroll
  for (int mi = 0; mi < MR; ++mi)
#pragma unroll
    for (int ni = 0; ni < 2; ++ni)
#pragma unroll
      for (int hh = 0; hh < 2; ++hh)
#pragma unroll
        for (int x = 0; x < NA; ++x) {
          const int p = (mi * 2 + ni) * 2 + hh;
          myred[(p * NA + x) * 2 + 0] = acc[x][mi][ni][2 * hh];
          myred[(p * NA + x) * 2 + 1] = acc[x][mi][ni][2 * hh + 1];
        }
  __syncthreads();
  for (int item = threadIdx.x; item < 32 * NP; item += 256) {
    const int ln = item / NP, p = item % NP;
    float v[NA][2];
#pragma unroll
    for (int x = 0; x < NA; ++x) { v[x][0] = 0.f; v[x][1] = 0.f; }
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const float* src = red + (((size_t)w * 32 + ln) * NP + p) * NA * 2;
#pragma unroll
      for (int x = 0; x < NA; ++x) { v[x][0] += src[x * 2]; v[x][1] += src[x * 2 + 1]; }
    }
    const int hh = p & 1, ni = (p >> 1) & 1, mi = p >> 2;
    const int rho = rb * 16 * MR + mi * 16 + (ln >> 2) + 8 * hh;
    if (rho >= R) continue;
    const int t = rho / nb, j = rho - t * nb;
    const int col = slice * 16 + ni * 8 + 2 * (ln & 3);
    const long e = (long)t * n + (long)j * b + col;            // element index in the M x n output
    st_u32<CHK>(out, 2 * e, lim_o, pack_bf16(silu_f(v[0][0]) * v[1][0], silu_f(v[0][1]) * v[1][1]), err);
  }
}

template <int MR, bool CHK>
__global__ void __launch_bounds__(256)
kDq(const __nv_bfloat16* __restrict__ A, const uint2* __restrict__ Bf, uint8_t* __restrict__ out, float* __restrict__ hs,
    int ld, int R, int nb, int n, int b, long lim_a, long lim_b, long lim_o, long lim_s, int* err) {
  constexpr int NA = 1;
  constexpr int NP = MR * 2 * 2;
  constexpr int NI = (32 * NP + 255) / 256;        // reduced items per thread
  constexpr int ROWS = 16 * MR;
  extern __shared__ __align__(16) float red[];     // [8 warps][32 lanes][NP][2]
  __shared__ unsigned rmax[ROWS];                  // this CTA's partial row amax (its 16 columns), as uint bits (>= 0)
  __shared__ float cmax[8][ROWS];                  // the 8 cluster CTAs' partial row amax (written by each of them)
  const int slice = blockIdx.x, rb = blockIdx.y;
  const uint32_t rank = cluster_rank();            // == slice % 8 (cluster dims (8, 1, 1))
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  cluster_arrive_relaxed();                        // (waited for below: every CTA of the cluster has started)
  if (threadIdx.x < ROWS) rmax[threadIdx.x] = 0u;
  float acc[NA][MR][2][4];
  kd_mainloop<MR, NA, CHK>(acc, A, Bf, R, nb, n, b, (long)n, lim_a, lim_b, err);
  float* myred = red + ((size_t)warp * 32 + lane) * NP * 2;
#pragma unroll
  for (int mi = 0; mi < MR; ++mi)
#pragma unroll
    for (int ni = 0; ni < 2; ++ni)
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int p = (mi * 2 + ni) * 2 + hh;
        myred[p * 2 + 0] = acc[0][mi][ni][2 * hh];
        myred[p * 2 + 1] = acc[0][mi][ni][2 * hh + 1];
      }
  __syncthreads();
  float v[NI][2];
#pragma unroll
  for (int k = 0; k < NI; ++k) {
    const int item = threadIdx.x + 256 * k;
    v[k][0] = 0.f; v[k][1] = 0.f;
    if (item < 32 * NP) {
      const int ln = item / NP, p = item % NP;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        const float* src = red + (((size_t)w * 32 + ln) * NP + p) * 2;
        v[k][0] += src[0]; v[k][1] += src[1];
      }
      const int hh = p & 1, mi = p >> 2;
      const int lr = mi * 16 + (ln >> 2) + 8 * hh;
      atomicMax(&rmax[lr], __float_as_uint(fmaxf(fabsf(v[k][0]), fabsf(v[k][1]))));
    }
  }
  __syncthreads();
  cluster_wait();                                  // every CTA of the cluster is running: DSMEM writes are safe
  if (threadIdx.x < ROWS && rank < 8) {
    const float pm = __uint_as_float(rmax[threadIdx.x]);
    const uint32_t loc = smem_u32(&cmax[rank][threadIdx.x]);
#pragma unroll
    for (int qq = 0; qq < 8; ++qq) st_cluster_f32(mapa_u32(loc, (uint32_t)qq), pm);
  }
  cluster_sync_all();                              // all partials landed; no DSMEM access after this point
#pragma unroll
  for (int k = 0; k < NI; ++k) {
    const int item = threadIdx.x + 256 * k;
    if (item < 32 * NP) {
      const int ln = item / NP, p = item % NP;
      const int hh = p & 1, ni = (p >> 1) & 1, mi = p >> 2;
      const int lr = mi * 16 + (ln >> 2) + 8 * hh;
      const int rho = rb * ROWS + lr;
      if (rho < R) {
        float am = 0.f;
#pragma unroll
        for (int qq = 0; qq < 8; ++qq) am = fmaxf(am, cmax[qq][lr]);
        const float inv = inv_of(am);
        const int t = rho / nb, j = rho - t * nb;
        const int col = slice * 16 + ni * 8 + 2 * (ln & 3);
        const long e = (long)t * n + (long)j * b + col;
        st_u16b<CHK>(out, e, lim_o, pack_e4m3(v[k][0] * inv, v[k][1] * inv), err);
      }
    }
  }
  if (rank == 0 && threadIdx.x < ROWS) {           // the group's scale, once per (row, group)
    const int rho = rb * ROWS + threadIdx.x;
    if (rho < R) {
      float am = 0.f;
#pragma unroll
      for (int qq = 0; qq < 8; ++qq) am = fmaxf(am, cmax[qq][threadIdx.x]);
      const int t = rho / nb, j = rho - t * nb;
      st_f32<CHK>(hs, (long)(j * (b / 128) + slice / 8) * ld + t, lim_s, scale_of(am), err);
    }
  }
}

template <int MR, bool CHK>
static void run_D1(torch::Tensor a, torch::Tensor bf, torch::Tensor out, int64_t M, int64_t n, int64_t b, torch::Tensor err) {
  const int64_t nb = n / b, R = M * nb;
  const int smem = 8 * 32 * (MR * 4) * 2 * 2 * 4;
  auto kern = kD<MR, CHK>;
  static bool attr = false;
  if (!attr) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536); attr = true; }
  dim3 grid((unsigned)(b / 16), (unsigned)((R + 16 * MR - 1) / (16 * MR)));
  const long lim_a = M * n, lim_b = b * b / 4, lim_o = M * n * 2;     // words of gu (M x 2n bf16), of Bf; bytes of H
  kern<<<grid, 256, smem, at::cuda::getCurrentCUDAStream()>>>((const __nv_bfloat16*)a.data_ptr(), (const uint2*)bf.data_ptr(),
      (uint8_t*)out.data_ptr(), (int)R, (int)nb, (int)n, (int)b, 2 * n, lim_a, lim_b, lim_o,
      err.numel() > 0 ? err.data_ptr<int>() : nullptr);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int MR, bool CHK>
static void run_D2(torch::Tensor a, torch::Tensor bf, torch::Tensor out, torch::Tensor hs, int64_t M, int64_t n, int64_t b, torch::Tensor err) {
  const int64_t nb = n / b, R = M * nb;
  TORCH_CHECK((b / 16) % 8 == 0, "kDq: b / 16 must be a multiple of the cluster size 8");
  check_hs(hs, M, n);
  const int smem = 8 * 32 * (MR * 4) * 2 * 4;
  auto kern = kDq<MR, CHK>;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(b / 16), (unsigned)((R + 16 * MR - 1) / (16 * MR)));
  cfg.blockDim = dim3(256); cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at_[1];
  at_[0].id = cudaLaunchAttributeClusterDimension; at_[0].val.clusterDim.x = 8; at_[0].val.clusterDim.y = 1; at_[0].val.clusterDim.z = 1;
  cfg.attrs = at_; cfg.numAttrs = 1;
  static bool attr = false;
  if (!attr) {
    TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536) == cudaSuccess, "smem attr");
    int ncl = 0;
    TORCH_CHECK(cudaOccupancyMaxActiveClusters(&ncl, (void*)kern, &cfg) == cudaSuccess && ncl > 0, "kDq: cluster of 8 not schedulable");
    attr = true;
  }
  const long lim_a = M * n / 2, lim_b = b * b / 4, lim_o = M * n;    // words of H (M x n bf16), of Bf; bytes of h8
  const long ld = hs.stride(1), lim_s = (n / 128 - 1) * ld + M;      // floats of hs reachable from data_ptr
  cudaError_t e = cudaLaunchKernelEx(&cfg, kern, (const __nv_bfloat16*)a.data_ptr(), (const uint2*)bf.data_ptr(),
      (uint8_t*)out.data_ptr(), hs.data_ptr<float>(), (int)ld, (int)R, (int)nb, (int)n, (int)b, lim_a, lim_b, lim_o, lim_s,
      err.numel() > 0 ? err.data_ptr<int>() : (int*)nullptr);
  TORCH_CHECK(e == cudaSuccess, "launch kDq failed: ", cudaGetErrorString(e));
}

static void check_dec(torch::Tensor a, torch::Tensor bf, torch::Tensor out, int64_t M, int64_t n, int64_t b, bool dual, int64_t chk, torch::Tensor err) {
  TORCH_CHECK(a.is_cuda() && bf.is_cuda() && out.is_cuda(), "CUDA tensors");
  TORCH_CHECK(a.is_contiguous() && out.is_contiguous() && bf.is_contiguous(), "contiguous tensors required");
  TORCH_CHECK(a.scalar_type() == at::kBFloat16 && bf.scalar_type() == at::kBFloat16, "bf16 inputs");
  TORCH_CHECK(a.size(0) == M && a.size(1) == (dual ? 2 * n : n) && out.size(0) == M && out.size(1) == n, "shapes");
  TORCH_CHECK(dual ? out.scalar_type() == at::kBFloat16 : out.element_size() == 1, "output dtype");
  TORCH_CHECK(bf.numel() * bf.element_size() == b * b * 2 && n % b == 0 && b >= 256, "B fragments / b");
  TORCH_CHECK(((uintptr_t)a.data_ptr() % 16) == 0 && ((uintptr_t)out.data_ptr() % 16) == 0 && ((uintptr_t)bf.data_ptr() % 16) == 0, "alignment");
  TORCH_CHECK(!chk || (err.numel() >= 1 && err.scalar_type() == at::kInt), "err flag");
}

void decode_k1(torch::Tensor gu, torch::Tensor b1f, torch::Tensor hbuf, int64_t M, int64_t n, int64_t b, int64_t mr,
               int64_t chk, torch::Tensor err) {
  const at::cuda::CUDAGuard guard(gu.device());
  check_dec(gu, b1f, hbuf, M, n, b, true, chk, err);
#define D1(MR_) { if (chk) run_D1<MR_, true>(gu, b1f, hbuf, M, n, b, err); else run_D1<MR_, false>(gu, b1f, hbuf, M, n, b, err); }
  if (mr == 1) D1(1) else if (mr == 2) D1(2) else D1(4)
}
void decode_k2(torch::Tensor hbuf, torch::Tensor b2f, torch::Tensor h8, torch::Tensor hs, int64_t M, int64_t n, int64_t b, int64_t mr,
               int64_t chk, torch::Tensor err) {
  const at::cuda::CUDAGuard guard(hbuf.device());
  check_dec(hbuf, b2f, h8, M, n, b, false, chk, err);
#define D2(MR_) { if (chk) run_D2<MR_, true>(hbuf, b2f, h8, hs, M, n, b, err); else run_D2<MR_, false>(hbuf, b2f, h8, hs, M, n, b, err); }
  if (mr == 1) D2(1) else if (mr == 2) D2(2) else D2(4)
}
'''

KERNEL_E = r'''// ------------------------------------------------------------------ kernel E: register-resident path, b = 32 / 64
// One warp = 16 rows x all b columns, no shared memory: X fragments and pre-arranged B1/B2 fragments come straight from
// global memory (L2/L1), G and U by mma.sync, H = silu(G) * U repacked in registers as the A fragments of Y = H @ B2,
// 1 x 128 FP8 stored from registers: a group = GR = 128 / BK consecutive rows (blocks) of a token (warp rows start at
// multiples of 16 and nb % GR == 0, so groups never straddle warps); scale by one lane per group.
template <int BK, bool CHK>
__global__ void __launch_bounds__(128)
kE(const __nv_bfloat16* __restrict__ gu, const uint2* __restrict__ B1f, const uint2* __restrict__ B2f, uint8_t* __restrict__ out,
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
      const uint2 bf = __ldg(B1f + (kk * NN + nn) * 32 + lane);
      mma16816(ag[nn], xg[0], xg[1], xg[2], xg[3], bf.x, bf.y);
      mma16816(au[nn], xu[0], xu[1], xu[2], xu[3], bf.x, bf.y);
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

void decode_small(torch::Tensor gu, torch::Tensor b1f, torch::Tensor b2f, torch::Tensor h8, torch::Tensor hs, int64_t b,
                  int64_t chk, torch::Tensor err) {
  const at::cuda::CUDAGuard guard(gu.device());
  const int64_t M = h8.size(0), n = h8.size(1), nb = n / b, R = M * nb;
  check_hs(hs, M, n);
  TORCH_CHECK((b == 32 || b == 64) && nb % (128 / b) == 0, "decode_small: b must be 32 or 64");
  TORCH_CHECK(gu.is_contiguous() && h8.is_contiguous() && gu.size(0) == M && gu.size(1) == 2 * n, "shapes");
  TORCH_CHECK(!chk || (err.numel() >= 1 && err.scalar_type() == at::kInt), "err flag");
  const int grid = (int)((R + 63) / 64);
  const long ld = hs.stride(1), lim_s = (n / 128 - 1) * ld + M;
  int* ep = err.numel() > 0 ? err.data_ptr<int>() : nullptr;
  auto st = at::cuda::getCurrentCUDAStream();
#define KE_(BK_, CHK_) kE<BK_, CHK_><<<grid, 128, 0, st>>>((const __nv_bfloat16*)gu.data_ptr(), (const uint2*)b1f.data_ptr(), \
    (const uint2*)b2f.data_ptr(), (uint8_t*)h8.data_ptr(), hs.data_ptr<float>(), (int)ld, (int)R, (int)nb, (int)n, lim_s, ep)
  if (b == 32) { if (chk) KE_(32, true); else KE_(32, false); }
  else { if (chk) KE_(64, true); else KE_(64, false); }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ------------------------------------------------------------------ kernel E2: kE, persistent warps, next-tile prefetch, 16-byte loads
// Same math and output stage as kE (b = 32). Warp gw walks the 16-row tiles gw, gw + nw, ... (nw = 4 gridDim.x) and loads
// the next tile's gate / up rows before computing the current one. Lane q of a row loads the 16 bytes [64 c + 16 q, +16) of
// the row (c < BK / 32); its 4 words are the A fragments of k-steps 2c, 2c + 1. So the K order of the first GEMM is permuted:
// logical k = 16 kk + 8 h + 2 q + e  <->  physical column P(k) = 32 (kk / 2) + 8 q + 4 (kk % 2) + 2 h + e; the host builds
// the B1 fragments from B1^T[:, P] (bfp8_blockhaar_a.perm_k), so G = Xg @ B1 is unchanged. B2 (K = H's columns) is not permuted.
template <int BK>
__global__ void __launch_bounds__(128)
kE2(const __nv_bfloat16* __restrict__ gu, const uint2* __restrict__ B1f, const uint2* __restrict__ B2f, uint8_t* __restrict__ out,
    float* __restrict__ hs, int ld, int R, int nb, int n, long lim_s, int ntiles, int* __restrict__ err) {
  constexpr int NN = BK / 8, KK = BK / 16, GR = 128 / BK, NCH = BK / 32;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, q = lane & 3, r4 = lane >> 2;
  const int nw = gridDim.x * 4;
  const long uo = n / 8;                                   // up row = gate row + n bf16 = + n / 8 uint4
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  uint4 xa[2][2][NCH];                                     // [gate | up][row r4 | r4 + 8][16-byte chunk]
  int tile = blockIdx.x * 4 + warp;                        // warp-uniform
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int rho = tile * 16 + r4 + 8 * h;
    const bool ok = tile < ntiles && rho < R;
    const int t = ok ? rho / nb : 0, j = ok ? rho - t * nb : 0;
    const uint4* p = (const uint4*)(gu + (long)t * 2 * n + (long)j * BK) + q;
#pragma unroll
    for (int c = 0; c < NCH; ++c) { xa[0][h][c] = ok ? __ldg(p + 4 * c) : z4; xa[1][h][c] = ok ? __ldg(p + uo + 4 * c) : z4; }
  }
  for (; tile < ntiles; tile += nw) {
    // ---- prefetch the next tile (rows out of range load nothing)
    uint4 xb[2][2][NCH];
    const int nt = tile + nw;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int rho = nt * 16 + r4 + 8 * h;
      const bool ok = nt < ntiles && rho < R;
      const int t = ok ? rho / nb : 0, j = ok ? rho - t * nb : 0;
      const uint4* p = (const uint4*)(gu + (long)t * 2 * n + (long)j * BK) + q;
#pragma unroll
      for (int c = 0; c < NCH; ++c) { xb[0][h][c] = ok ? __ldg(p + 4 * c) : z4; xb[1][h][c] = ok ? __ldg(p + uo + 4 * c) : z4; }
    }
    // ---- this tile
    bool ok[2];
    long rowo[2];
    int tk[2], jk[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int rho = tile * 16 + r4 + 8 * h;
      ok[h] = rho < R;
      const int t = ok[h] ? rho / nb : 0, j = ok[h] ? rho - t * nb : 0;
      tk[h] = t; jk[h] = j;
      rowo[h] = (long)t * n + (long)j * BK;
    }
    float ag[NN][4], au[NN][4];
#pragma unroll
    for (int i = 0; i < NN; ++i)
#pragma unroll
      for (int e = 0; e < 4; ++e) { ag[i][e] = 0.f; au[i][e] = 0.f; }
#pragma unroll
    for (int kk = 0; kk < KK; ++kk) {
      const int c = kk >> 1;
      const bool hi = (kk & 1) != 0;
      uint32_t xg[4], xu[4];
      xg[0] = hi ? xa[0][0][c].z : xa[0][0][c].x;  xg[1] = hi ? xa[0][1][c].z : xa[0][1][c].x;
      xg[2] = hi ? xa[0][0][c].w : xa[0][0][c].y;  xg[3] = hi ? xa[0][1][c].w : xa[0][1][c].y;
      xu[0] = hi ? xa[1][0][c].z : xa[1][0][c].x;  xu[1] = hi ? xa[1][1][c].z : xa[1][1][c].x;
      xu[2] = hi ? xa[1][0][c].w : xa[1][0][c].y;  xu[3] = hi ? xa[1][1][c].w : xa[1][1][c].y;
#pragma unroll
      for (int nn = 0; nn < NN; ++nn) {
        const uint2 bf = __ldg(B1f + (kk * NN + nn) * 32 + lane);
        mma16816(ag[nn], xg[0], xg[1], xg[2], xg[3], bf.x, bf.y);
        mma16816(au[nn], xu[0], xu[1], xu[2], xu[3], bf.x, bf.y);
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
    // ---- 1 x 128 output (as kE): amax over the row (quad) and GR rows (lanes 4 / 8 apart); out-of-range rows hold zeros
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
    const int cq = 2 * q;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint8_t* rowp = out + rowo[h];
#pragma unroll
      for (int nn = 0; nn < NN; nn += 2) {
        const uint32_t a = pack_e4m3(ay[nn][2 * h] * inv[h], ay[nn][2 * h + 1] * inv[h]);
        const uint32_t bb = pack_e4m3(ay[nn + 1][2 * h] * inv[h], ay[nn + 1][2 * h + 1] * inv[h]);
        const uint32_t y = __shfl_xor_sync(0xffffffffu, odd ? a : bb, 1);
        if (ok[h]) {
          if (!odd) *(uint32_t*)(rowp + 8 * nn + cq) = a | (y << 16);
          else *(uint32_t*)(rowp + 8 * nn + 8 + cq - 2) = y | (bb << 16);
        }
      }
      if (ok[h] && q == 0 && (r4 & (GR - 1)) == 0) st_f32<false>(hs, (long)(jk[h] / GR) * ld + tk[h], lim_s, scale_of(m[h]), err);
    }
#pragma unroll
    for (int x = 0; x < 2; ++x)
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int c = 0; c < NCH; ++c) xa[x][h][c] = xb[x][h][c];
  }
}

void decode_small2(torch::Tensor gu, torch::Tensor b1pf, torch::Tensor b2f, torch::Tensor h8, torch::Tensor hs, int64_t b,
                   int64_t cps, torch::Tensor err) {
  const at::cuda::CUDAGuard guard(gu.device());
  const int64_t M = h8.size(0), n = h8.size(1), nb = n / b, R = M * nb;
  check_hs(hs, M, n);
  check_err(err);
  TORCH_CHECK(b == 32 && n % 128 == 0 && nb % (128 / b) == 0, "decode_small2: b must be 32, n a multiple of 128");
  TORCH_CHECK(gu.is_cuda() && h8.is_cuda() && b1pf.is_cuda() && b2f.is_cuda(), "CUDA tensors");
  TORCH_CHECK(gu.scalar_type() == at::kBFloat16 && b1pf.scalar_type() == at::kBFloat16 && b2f.scalar_type() == at::kBFloat16 &&
              h8.element_size() == 1, "dtypes");
  TORCH_CHECK(gu.is_contiguous() && h8.is_contiguous() && b1pf.is_contiguous() && b2f.is_contiguous(), "contiguous tensors");
  TORCH_CHECK(gu.dim() == 2 && h8.dim() == 2 && gu.size(0) == M && gu.size(1) == 2 * n, "shapes");
  TORCH_CHECK(b1pf.numel() == b * b && b2f.numel() == b * b, "fragment sizes");
  TORCH_CHECK(((uintptr_t)gu.data_ptr() % 16) == 0 && ((uintptr_t)h8.data_ptr() % 16) == 0 &&
              ((uintptr_t)b1pf.data_ptr() % 16) == 0 && ((uintptr_t)b2f.data_ptr() % 16) == 0, "16-byte alignment");
  const int64_t ntiles = (R + 15) / 16;
  static int occ = 0;
  if (occ == 0) {
    TORCH_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kE2<32>, 128, 0) == cudaSuccess && occ > 0, "kE2 occupancy");
  }
  const int64_t per_sm = cps > 0 ? std::min<int64_t>(cps, occ) : occ;
  const int64_t grid = std::max<int64_t>(1, std::min<int64_t>((ntiles + 3) / 4, 132 * per_sm));
  TORCH_CHECK(R + 16 * 4 * grid < (1ll << 31) && 2 * M * n < (1ll << 40), "index range");
  const long ld = hs.stride(1), lim_s = (n / 128 - 1) * ld + M;
  kE2<32><<<(unsigned)grid, 128, 0, at::cuda::getCurrentCUDAStream()>>>((const __nv_bfloat16*)gu.data_ptr(), (const uint2*)b1pf.data_ptr(),
      (const uint2*)b2f.data_ptr(), (uint8_t*)h8.data_ptr(), hs.data_ptr<float>(), (int)ld, (int)R, (int)nb, (int)n, lim_s, (int)ntiles,
      err.data_ptr<int>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
'''

KERNEL_D2 = r'''// ------------------------------------------------------------------ kernel D2 / Dq2: decode path v2 (small M, b >= 256)
// mma.sync m16n8k16 (bf16 -> fp32). CTA (slice, row block) = 16 NC output columns x 16 MR rows; NW warps split K = BB
// (BB / NW per warp, a multiple of 32), partial sums reduced through smem. BB is a template parameter, so every warp's
// k-loop is unrolled and its loads are issued up front (in chunks of at most ~96 registers). 16-byte A loads: lane q loads
// bytes [16 q, 16 q + 16) of each 64-byte (32-element) K chunk of a row, so the K order of both GEMMs is permuted exactly as
// in kE2 (perm_k); the host builds B1 and B2 fragments from B^T[:, P]. Fragments: Bf[((kk * BB/8 + nn) * 32 + lane)].
// kD2 (K1): H = silu(Xg @ B1) * (Xu @ B1) -> BF16 scratch. kDq2 (K2): Y = H @ B2 -> 1 x 128 FP8 + scales; a 128-column
// group spans CS = 8 / NC CTAs (consecutive slices = one cluster, dims (CS, 1, 1)); CS > 1: partial row amax shared through
// distributed shared memory as in kDq.
__device__ __forceinline__ void st_u32b(uint8_t* base, long off, long lim, uint32_t v, int* err) {
  if (off < 0 || off + 4 > lim || (off & 3)) { atomicOr(err, 32); return; }
  *(uint32_t*)(base + off) = v;
}

// plain (coherent) 16-byte global load, kept in program order (volatile): K2 reads H, written by K1, only after the PDL wait
__device__ __forceinline__ uint4 ld_g4(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}
// griddepcontrol.wait made data-dependent on x (the XOR of the B fragments loaded before it): ptxas cannot hoist the wait
// above those loads; the wait executes on both branches, so it always runs
__device__ __forceinline__ void pdl_wait_dep(uint32_t x) {
  asm volatile("{\n\t.reg .pred p;\n\tsetp.eq.u32 p, %0, 0x9E3779B9;\n\t@p griddepcontrol.wait;\n\t@!p griddepcontrol.wait;\n\t}" :: "r"(x) : "memory");
}

// NT = 8-column n-tiles per CTA (2 NC in the old naming; NT = 1: 8 columns, K1 only). PW (K2): every batch issues its B
// fragment loads first; the first batch then executes the PDL wait (data-dependent on those fragments) before its A (= H)
// loads, which are plain coherent loads (ld_g4). PW = false: A loads through __ldg, no wait (K1, or K2 without PDL).
template <int BB, int MR, int NT, int NA, int NW, bool PW = false>
__device__ __forceinline__ void kd2_main(float (&acc)[NA][MR][NT][4], const __nv_bfloat16* __restrict__ A,
    const uint2* __restrict__ Bf, int R, int nb, long lda, long upo, int slice, int rb) {
  constexpr int KPW = BB / NW;                               // K per warp
  constexpr int NPR = KPW / 32;                              // 32-wide K chunks (k-step pairs) per warp
  constexpr int PER = NA * MR * 8 + 2 * NT * 2;              // registers per chunk: A (NA x MR x 2 rows x uint4) + B
  constexpr int CP0 = 96 / PER > 0 ? 96 / PER : 1;
  constexpr int CP = CP0 < NPR ? CP0 : NPR;                  // chunks per load batch
  static_assert(KPW % 32 == 0 && NPR >= 1, "K per warp must be a multiple of 32");
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, q = lane & 3, r4 = lane >> 2;
  const int k0 = warp * KPW;
#pragma unroll
  for (int x = 0; x < NA; ++x)
#pragma unroll
    for (int mi = 0; mi < MR; ++mi)
#pragma unroll
      for (int ni = 0; ni < NT; ++ni)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[x][mi][ni][e] = 0.f;
  const uint4* rowp[MR][2];
  bool ok[MR][2];
#pragma unroll
  for (int mi = 0; mi < MR; ++mi)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int rho = rb * 16 * MR + mi * 16 + r4 + 8 * h;
      ok[mi][h] = rho < R;
      const int t = ok[mi][h] ? rho / nb : 0, j = ok[mi][h] ? rho - t * nb : 0;
      rowp[mi][h] = (const uint4*)(A + (long)t * lda + (long)j * BB + k0) + q;
    }
  const long upq = upo / 8;                                  // up rows: + upo bf16 = + upo / 8 uint4
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
  for (int pc = 0; pc < NPR; pc += CP) {
    uint4 xa[CP][NA][MR][2];
    uint2 bq[CP][2][NT];
#pragma unroll
    for (int p = 0; p < CP; ++p) {
      if (pc + p < NPR) {
#pragma unroll
        for (int s = 0; s < 2; ++s) {
          const long kk = k0 / 16 + 2 * (pc + p) + s;
#pragma unroll
          for (int nc = 0; nc < NT; ++nc) bq[p][s][nc] = __ldg(Bf + (kk * (BB / 8) + slice * NT + nc) * 32 + lane);
        }
      }
    }
    if constexpr (PW) {
      if (pc == 0) {
        uint32_t xr = 0u;
#pragma unroll
        for (int p = 0; p < CP; ++p)
#pragma unroll
          for (int s = 0; s < 2; ++s)
#pragma unroll
            for (int nc = 0; nc < NT; ++nc) xr ^= bq[p][s][nc].x ^ bq[p][s][nc].y;   // p < CP <= NPR: all loaded at pc = 0
        pdl_wait_dep(xr);                                    // K1 complete, H visible: only now load H
      }
    }
#pragma unroll
    for (int p = 0; p < CP; ++p) {
      if (pc + p < NPR) {
#pragma unroll
        for (int x = 0; x < NA; ++x)
#pragma unroll
          for (int mi = 0; mi < MR; ++mi)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const uint4* ap = rowp[mi][h] + (x ? upq : 0) + (pc + p) * 4;
              if constexpr (PW) xa[p][x][mi][h] = ok[mi][h] ? ld_g4(ap) : z4;
              else xa[p][x][mi][h] = ok[mi][h] ? __ldg(ap) : z4;
            }
      }
    }
    // pin the batch: a CTA-scope fence keeps every load above ahead of the mmas below (ptxas otherwise sinks each load to
    // its first use and pays one L2 round trip per k-step); no other effect here (no shared data is written before it)
    asm volatile("fence.acq_rel.cta;" ::: "memory");
#pragma unroll
    for (int p = 0; p < CP; ++p) {
      if (pc + p < NPR) {
#pragma unroll
        for (int s = 0; s < 2; ++s)
#pragma unroll
          for (int mi = 0; mi < MR; ++mi)
#pragma unroll
            for (int x = 0; x < NA; ++x) {
              const uint4 r0 = xa[p][x][mi][0], r1 = xa[p][x][mi][1];
              const uint32_t a0 = s ? r0.z : r0.x, a2 = s ? r0.w : r0.y, a1 = s ? r1.z : r1.x, a3 = s ? r1.w : r1.y;
#pragma unroll
              for (int nc = 0; nc < NT; ++nc) mma16816(acc[x][mi][nc], a0, a1, a2, a3, bq[p][s][nc].x, bq[p][s][nc].y);
            }
      }
    }
  }
}

template <int BB, int MR, int NT8, int NW>
__global__ void __launch_bounds__(NW * 32)
kD2(const __nv_bfloat16* __restrict__ A, const uint2* __restrict__ Bf, uint8_t* __restrict__ out, int R, int nb, int n, long lim_o,
    int* __restrict__ err) {
  constexpr int NA = 2, NP = MR * NT8 * 2, NTH = NW * 32;
  extern __shared__ __align__(16) float red[];               // [NW][32 lanes][NP][NA][2]
  pdl_launch_dependents();                                   // K1: the K2 grid may launch now (it waits for our completion)
  const int slice = blockIdx.x, rb = blockIdx.y;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  float acc[NA][MR][NT8][4];
  kd2_main<BB, MR, NT8, NA, NW, false>(acc, A, Bf, R, nb, 2L * n, (long)n, slice, rb);
  float* myred = red + ((size_t)warp * 32 + lane) * NP * NA * 2;
#pragma unroll
  for (int mi = 0; mi < MR; ++mi)
#pragma unroll
    for (int ni = 0; ni < NT8; ++ni)
#pragma unroll
      for (int hh = 0; hh < 2; ++hh)
#pragma unroll
        for (int x = 0; x < NA; ++x) {
          const int p = (mi * NT8 + ni) * 2 + hh;
          myred[(p * NA + x) * 2 + 0] = acc[x][mi][ni][2 * hh];
          myred[(p * NA + x) * 2 + 1] = acc[x][mi][ni][2 * hh + 1];
        }
  __syncthreads();
  for (int item = threadIdx.x; item < 32 * NP; item += NTH) {
    const int ln = item / NP, p = item % NP;
    float v[NA][2];
#pragma unroll
    for (int x = 0; x < NA; ++x) { v[x][0] = 0.f; v[x][1] = 0.f; }
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      const float* src = red + (((size_t)w * 32 + ln) * NP + p) * NA * 2;
#pragma unroll
      for (int x = 0; x < NA; ++x) { v[x][0] += src[x * 2]; v[x][1] += src[x * 2 + 1]; }
    }
    const int hh = p & 1, ni = (p >> 1) % NT8, mi = p / (2 * NT8);
    const int rho = rb * 16 * MR + mi * 16 + (ln >> 2) + 8 * hh;
    if (rho >= R) continue;
    const int t = rho / nb, j = rho - t * nb;
    const int col = slice * 8 * NT8 + ni * 8 + 2 * (ln & 3);
    const long e = (long)t * n + (long)j * BB + col;            // element index in the M x n H scratch
    st_u32b(out, 2 * e, lim_o, pack_bf16(silu_f(v[0][0]) * v[1][0], silu_f(v[0][1]) * v[1][1]), err);
  }
}

template <int BB, int MR, int NC, int NW>
__global__ void __launch_bounds__(NW * 32)
kDq2(const __nv_bfloat16* __restrict__ A, const uint2* __restrict__ Bf, uint8_t* __restrict__ out, float* __restrict__ hs,
     int ld, int R, int nb, int n, long lim_o, long lim_s, int* __restrict__ err) {
  constexpr int NA = 1, NP = MR * 2 * NC * 2, NT = NW * 32, NI = (32 * NP + NT - 1) / NT, ROWS = 16 * MR, CS = 8 / NC;
  static_assert(NC == 1 || NC == 2 || NC == 4 || NC == 8, "NC");
  extern __shared__ __align__(16) float red[];               // [NW][32 lanes][NP][2]
  __shared__ unsigned rmax[ROWS];                            // this CTA's partial row amax (its 16 NC columns), uint bits
  __shared__ float cmax[CS][ROWS];                           // the CS cluster CTAs' partial row amax
  const int slice = blockIdx.x, rb = blockIdx.y;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  uint32_t rank = 0;
  if constexpr (CS > 1) { rank = cluster_rank(); cluster_arrive_relaxed(); }
  for (int i = threadIdx.x; i < ROWS; i += NT) rmax[i] = 0u;
  float acc[NA][MR][2 * NC][4];
  // PW: B2 fragments loaded first (constant data), then the PDL wait (K1 complete, H visible), then the H loads
  kd2_main<BB, MR, 2 * NC, NA, NW, true>(acc, A, Bf, R, nb, (long)n, 0L, slice, rb);
  float* myred = red + ((size_t)warp * 32 + lane) * NP * 2;
#pragma unroll
  for (int mi = 0; mi < MR; ++mi)
#pragma unroll
    for (int ni = 0; ni < 2 * NC; ++ni)
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int p = (mi * 2 * NC + ni) * 2 + hh;
        myred[p * 2 + 0] = acc[0][mi][ni][2 * hh];
        myred[p * 2 + 1] = acc[0][mi][ni][2 * hh + 1];
      }
  __syncthreads();
  float v[NI][2];
#pragma unroll
  for (int k = 0; k < NI; ++k) {
    const int item = threadIdx.x + NT * k;
    v[k][0] = 0.f; v[k][1] = 0.f;
    if (item < 32 * NP) {
      const int ln = item / NP, p = item % NP;
#pragma unroll
      for (int w = 0; w < NW; ++w) {
        const float* src = red + (((size_t)w * 32 + ln) * NP + p) * 2;
        v[k][0] += src[0]; v[k][1] += src[1];
      }
      const int hh = p & 1, mi = p / (4 * NC);
      const int lr = mi * 16 + (ln >> 2) + 8 * hh;
      atomicMax(&rmax[lr], __float_as_uint(fmaxf(fabsf(v[k][0]), fabsf(v[k][1]))));
    }
  }
  __syncthreads();
  if constexpr (CS > 1) {
    cluster_wait();                                          // every CTA of the cluster is running: DSMEM writes are safe
    for (int i = threadIdx.x; i < ROWS; i += NT) {
      if (rank < (uint32_t)CS) {
        const float pm = __uint_as_float(rmax[i]);
        const uint32_t loc = smem_u32(&cmax[rank][i]);
#pragma unroll
        for (int qq = 0; qq < CS; ++qq) st_cluster_f32(mapa_u32(loc, (uint32_t)qq), pm);
      }
    }
    cluster_sync_all();                                      // all partials landed; no DSMEM access after this point
  } else {
    for (int i = threadIdx.x; i < ROWS; i += NT) cmax[0][i] = __uint_as_float(rmax[i]);
    __syncthreads();
  }
#pragma unroll
  for (int k = 0; k < NI; ++k) {
    const int item = threadIdx.x + NT * k;
    if (item < 32 * NP) {
      const int ln = item / NP, p = item % NP;
      const int hh = p & 1, ni = (p >> 1) % (2 * NC), mi = p / (4 * NC);
      const int lr = mi * 16 + (ln >> 2) + 8 * hh;
      const int rho = rb * ROWS + lr;
      if (rho < R) {
        float am = 0.f;
#pragma unroll
        for (int qq = 0; qq < CS; ++qq) am = fmaxf(am, cmax[qq][lr]);
        const float inv = inv_of(am);
        const int t = rho / nb, j = rho - t * nb;
        const int col = slice * 16 * NC + ni * 8 + 2 * (ln & 3);
        const long e = (long)t * n + (long)j * BB + col;
        st_u16b<false>(out, e, lim_o, pack_e4m3(v[k][0] * inv, v[k][1] * inv), err);
      }
    }
  }
  if (rank == 0) {                                           // the group's scale, once per (row, group)
    for (int i = threadIdx.x; i < ROWS; i += NT) {
      const int rho = rb * ROWS + i;
      if (rho < R) {
        float am = 0.f;
#pragma unroll
        for (int qq = 0; qq < CS; ++qq) am = fmaxf(am, cmax[qq][i]);
        const int t = rho / nb, j = rho - t * nb;
        st_f32<false>(hs, (long)(j * (BB / 128) + slice / CS) * ld + t, lim_s, scale_of(am), err);
      }
    }
  }
}

static void check_dec2(const torch::Tensor& a, const torch::Tensor& bf, const torch::Tensor& out, int64_t M, int64_t n, int64_t b,
                       bool dual, const torch::Tensor& err) {
  TORCH_CHECK(a.is_cuda() && bf.is_cuda() && out.is_cuda(), "CUDA tensors");
  TORCH_CHECK(a.is_contiguous() && out.is_contiguous() && bf.is_contiguous(), "contiguous tensors required");
  TORCH_CHECK(a.scalar_type() == at::kBFloat16 && bf.scalar_type() == at::kBFloat16, "bf16 inputs");
  TORCH_CHECK(a.dim() == 2 && out.dim() == 2 && a.size(0) == M && a.size(1) == (dual ? 2 * n : n) && out.size(0) == M && out.size(1) == n, "shapes");
  TORCH_CHECK(dual ? out.scalar_type() == at::kBFloat16 : out.element_size() == 1, "output dtype");
  TORCH_CHECK(bf.numel() == b * b && n % b == 0 && n % 128 == 0 && (b == 256 || b == 512 || b == 1024), "B fragments / b");
  TORCH_CHECK(((uintptr_t)a.data_ptr() % 16) == 0 && ((uintptr_t)out.data_ptr() % 16) == 0 && ((uintptr_t)bf.data_ptr() % 16) == 0, "alignment");
  TORCH_CHECK(M >= 1 && M * n < (1ll << 31), "index range");
  check_err(err);
}

template <int BB, int MR, int NT8, int NW>
static void run_D2k1(torch::Tensor a, torch::Tensor bf, torch::Tensor out, int64_t M, int64_t n, torch::Tensor err) {
  constexpr int NA = 2, NP = MR * NT8 * 2;
  constexpr int SMEM = NW * 32 * NP * NA * 2 * 4;
  static_assert(SMEM <= 160 * 1024, "kD2: reduction smem");
  static_assert((BB / 8) % NT8 == 0 && (BB / NW) % 32 == 0, "kD2 config");
  const int64_t nb = n / BB, R = M * nb;
  const int64_t gy = (R + 16 * MR - 1) / (16 * MR);
  TORCH_CHECK(gy < 65536, "kD2: too many row blocks");
  auto kern = kD2<BB, MR, NT8, NW>;
  static bool attr = false;
  if (!attr) { TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) == cudaSuccess, "kD2 smem attr"); attr = true; }
  dim3 grid((unsigned)(BB / (8 * NT8)), (unsigned)gy);
  const long lim_o = M * n * 2;                                         // bytes of H
  kern<<<grid, NW * 32, SMEM, at::cuda::getCurrentCUDAStream()>>>((const __nv_bfloat16*)a.data_ptr(), (const uint2*)bf.data_ptr(),
      (uint8_t*)out.data_ptr(), (int)R, (int)nb, (int)n, lim_o, err.data_ptr<int>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int BB, int MR, int NC, int NW>
static void run_D2k2(torch::Tensor a, torch::Tensor bf, torch::Tensor out, torch::Tensor hs, int64_t M, int64_t n, torch::Tensor err,
                     bool pdl) {
  constexpr int NP = MR * 2 * NC * 2, CS = 8 / NC;
  constexpr int SMEM = NW * 32 * NP * 2 * 4;
  static_assert(SMEM <= 160 * 1024, "kDq2: reduction smem");
  static_assert((BB / 16) % NC == 0 && (BB / (16 * NC)) % CS == 0 && (BB / NW) % 32 == 0, "kDq2 config");
  check_hs(hs, M, n);
  const int64_t nb = n / BB, R = M * nb;
  const int64_t gy = (R + 16 * MR - 1) / (16 * MR);
  TORCH_CHECK(gy < 65536, "kDq2: too many row blocks");
  auto kern = kDq2<BB, MR, NC, NW>;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(BB / (16 * NC)), (unsigned)gy);
  cfg.blockDim = dim3(NW * 32); cfg.dynamicSmemBytes = SMEM;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at_[2];
  int na = 0;
  if (CS > 1) { at_[na].id = cudaLaunchAttributeClusterDimension; at_[na].val.clusterDim.x = CS; at_[na].val.clusterDim.y = 1; at_[na].val.clusterDim.z = 1; ++na; }
  cfg.attrs = at_; cfg.numAttrs = na;
  static bool attr = false;
  if (!attr) {
    TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) == cudaSuccess, "kDq2 smem attr");
    if (CS > 1) {
      int ncl = 0;
      TORCH_CHECK(cudaOccupancyMaxActiveClusters(&ncl, (void*)kern, &cfg) == cudaSuccess && ncl > 0, "kDq2: cluster not schedulable");
    }
    attr = true;
  }
  if (pdl) { at_[na].id = cudaLaunchAttributeProgrammaticStreamSerialization; at_[na].val.programmaticStreamSerializationAllowed = 1; ++na; }
  cfg.numAttrs = na;
  const long lim_o = M * n;                                             // bytes of h8
  const long ld = hs.stride(1), lim_s = (n / 128 - 1) * ld + M;          // floats of hs reachable from data_ptr
  cudaError_t e = cudaLaunchKernelEx(&cfg, kern, (const __nv_bfloat16*)a.data_ptr(), (const uint2*)bf.data_ptr(),
      (uint8_t*)out.data_ptr(), hs.data_ptr<float>(), (int)ld, (int)R, (int)nb, (int)n, lim_o, lim_s, err.data_ptr<int>());
  TORCH_CHECK(e == cudaSuccess, "launch kDq2 failed: ", cudaGetErrorString(e));
}

// K1 configurations whose reduction buffer does not fit are skipped (try_D2k1 returns false -> "unsupported config")
// NC = 16-column units of the config tuples; NC = 0 selects 8-column CTAs (NT8 = 1, K1 only)
template <int BB, int MR, int NC, int NW>
static bool try_D2k1(torch::Tensor a, torch::Tensor bf, torch::Tensor out, int64_t M, int64_t n, torch::Tensor err) {
  constexpr int NT8 = NC == 0 ? 1 : 2 * NC;
  if constexpr (NW * 32 * (MR * NT8 * 2) * 2 * 2 * 4 <= 160 * 1024 && !(BB == 1024 && (MR == 4 || (MR == 2 && NW == 16)))) {   // these spill
    run_D2k1<BB, MR, NT8, NW>(a, bf, out, M, n, err); return true;
  }
  else return false;
}
// configurations (MR, NC, NW); NW = 16 needs b >= 512
#define D2_CFGS(X, BB_) X(BB_, 1, 1, 8) X(BB_, 2, 1, 8) X(BB_, 2, 2, 8) X(BB_, 4, 2, 8) X(BB_, 4, 4, 8) X(BB_, 2, 8, 8)
#define D2_CFGS16(X, BB_) X(BB_, 1, 1, 16) X(BB_, 2, 2, 16)

void decode2_k1(torch::Tensor gu, torch::Tensor b1pf, torch::Tensor hbuf, int64_t b, int64_t mr, int64_t nc, int64_t nw, torch::Tensor err) {
  const at::cuda::CUDAGuard guard(gu.device());
  const int64_t M = hbuf.size(0), n = hbuf.size(1);
  check_dec2(gu, b1pf, hbuf, M, n, b, true, err);
#define K1X(BB_, MR_, NC_, NW_) \
  if (b == BB_ && mr == MR_ && nc == NC_ && nw == NW_ && try_D2k1<BB_, MR_, NC_, NW_>(gu, b1pf, hbuf, M, n, err)) return;
  D2_CFGS(K1X, 256) D2_CFGS(K1X, 512) D2_CFGS(K1X, 1024) D2_CFGS16(K1X, 512) D2_CFGS16(K1X, 1024)
  K1X(256, 1, 0, 8) K1X(512, 1, 0, 8) K1X(1024, 1, 0, 8)                 // 8-column CTAs (v15)
  TORCH_CHECK(false, "decode2_k1: unsupported config");
}
void decode2_k2(torch::Tensor hbuf, torch::Tensor b2pf, torch::Tensor h8, torch::Tensor hs, int64_t b, int64_t mr, int64_t nc, int64_t nw,
                torch::Tensor err, int64_t pdl) {
  const at::cuda::CUDAGuard guard(hbuf.device());
  const int64_t M = h8.size(0), n = h8.size(1);
  check_dec2(hbuf, b2pf, h8, M, n, b, false, err);
#define K2X(BB_, MR_, NC_, NW_) \
  if (b == BB_ && mr == MR_ && nc == NC_ && nw == NW_) { run_D2k2<BB_, MR_, NC_, NW_>(hbuf, b2pf, h8, hs, M, n, err, pdl != 0); return; }
  D2_CFGS(K2X, 256) D2_CFGS(K2X, 512) D2_CFGS(K2X, 1024) D2_CFGS16(K2X, 512) D2_CFGS16(K2X, 1024)
  TORCH_CHECK(false, "decode2_k2: unsupported config");
}
'''

KERNEL_N = r'''// ------------------------------------------------------------------ kernel N: decode in one launch, b = 64 / 128 / 256
// CTA = TPC tiles of 16 rows (rows = (token, block) pairs as everywhere); each tile is handled by NWT = BB / 32 warps, warp
// `slice` of a tile owns output columns [32 slice, 32 slice + 32) of BOTH GEMMs (mma.sync m16n8k16, FP32 accumulation), so
// the K loop of every warp is the full BB and no partial sums are reduced. GEMM1: 16-byte loads of the gate / up rows in
// kE2's permuted K order (B1 fragments built on the host from B1^T[:, P]), issued in batches of CPB 32-wide K chunks and
// pinned ahead of the mmas by a CTA fence (as kD2). H = silu(G) * U in FP32 -> BF16 -> shared memory (16 x (BB + 8) per
// tile), barrier, GEMM2 A fragments by ldmatrix (natural K order, natural B2 fragments; the first B2 batch is loaded before
// the barrier). 1 x 128 group amax: per-warp row max (quad shuffles) -> shared memory -> barrier -> max over the group's
// GW = min(4, NWT) slices and GR = 128 / BB rows (BB = 64: rows 2i, 2i + 1 of a tile; tiles start at multiples of 16 and nb
// is even, so a group never straddles tiles). FP8 from registers (4-byte stores), scale by one lane per group.
// No early exit: every thread reaches both barriers; rows rho >= R load zeros and store nothing. Every global load and store
// is predicated by a host-passed extent (lim_a, lim_b, lim_o, lim_s) in addition to the row predicate.
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(addr) : "memory");
}

template <int BB, int TPC, int CPB>
__global__ void __launch_bounds__(TPC * BB)
kN(const __nv_bfloat16* __restrict__ gu, const uint2* __restrict__ B1pf, const uint2* __restrict__ B2f, uint8_t* __restrict__ out,
   float* __restrict__ hs, int ld, int R, int nb, int n, long lim_a, long lim_b, long lim_o, long lim_s, int* __restrict__ err) {
  constexpr int NWT = BB / 32, GR = BB >= 128 ? 1 : 128 / BB, GW = NWT < 4 ? NWT : 4, KK = BB / 16, NPR = BB / 32;
  constexpr int HSTR = BB + 8;                                // smem row stride (bf16): ldmatrix / u32 stores conflict-free
  constexpr int KB2 = KK < 8 ? KK : 8;                        // GEMM2 k-steps per B2 load batch
  static_assert(BB == 64 || BB == 128 || BB == 256, "BB");
  static_assert(GR * GW * 32 == 128, "a group = GR rows x GW slices of 32 columns");
  static_assert(CPB >= 1 && CPB <= NPR && KK % KB2 == 0, "batching");
  __shared__ __align__(16) __nv_bfloat16 Hs[TPC][16][HSTR];
  __shared__ float red[TPC][NWT][16];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, q = lane & 3, r4 = lane >> 2;
  const int tt = warp / NWT, slice = warp - tt * NWT;          // tile in the CTA (< TPC), column slice (< NWT)
  const int tile = blockIdx.x * TPC + tt;
  // ---- rows of this lane: r4 and r4 + 8 of the tile
  bool ok[2];
  long abase[2], rowo[2];
  int tk[2], jk[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int rho = tile * 16 + r4 + 8 * h;
    ok[h] = rho < R;
    const int t = ok[h] ? rho / nb : 0, j = ok[h] ? rho - t * nb : 0;
    tk[h] = t; jk[h] = j;
    abase[h] = ((long)t * 2 * n + (long)j * BB) / 8 + q;       // uint4 index of this lane's first 16 bytes of the gate row
    rowo[h] = (long)t * n + (long)j * BB;                      // byte offset of the output row
  }
  const long upq = n / 8;                                      // up row: + n bf16 = + n / 8 uint4
  const uint4* gu4 = (const uint4*)gu;
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  const uint2 z2 = make_uint2(0u, 0u);
  // ---- GEMM1: G = Xg @ B1, U = Xu @ B1 for this warp's 32 columns
  float ag[4][4], au[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int e = 0; e < 4; ++e) { ag[i][e] = 0.f; au[i][e] = 0.f; }
#pragma unroll
  for (int pc = 0; pc < NPR; pc += CPB) {
    uint4 xa[CPB][2][2];
    uint2 bq[CPB][2][4];
#pragma unroll
    for (int p = 0; p < CPB; ++p) {
      if (pc + p < NPR) {
#pragma unroll
        for (int x = 0; x < 2; ++x)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const long ia = abase[h] + (x ? upq : 0) + (pc + p) * 4;
            xa[p][x][h] = (ok[h] && ia < lim_a) ? __ldg(gu4 + ia) : z4;
          }
#pragma unroll
        for (int s = 0; s < 2; ++s) {
          const int kk = 2 * (pc + p) + s;
#pragma unroll
          for (int nc = 0; nc < 4; ++nc) {
            const long ib = ((long)kk * (BB / 8) + slice * 4 + nc) * 32 + lane;
            bq[p][s][nc] = ib < lim_b ? __ldg(B1pf + ib) : z2;
          }
        }
      }
    }
    asm volatile("fence.acq_rel.cta;" ::: "memory");          // keep the batch's loads ahead of its mmas (see kD2)
#pragma unroll
    for (int p = 0; p < CPB; ++p) {
      if (pc + p < NPR) {
#pragma unroll
        for (int s = 0; s < 2; ++s) {
          const uint4 g0 = xa[p][0][0], g1 = xa[p][0][1], u0 = xa[p][1][0], u1 = xa[p][1][1];
          const uint32_t ga0 = s ? g0.z : g0.x, ga2 = s ? g0.w : g0.y, ga1 = s ? g1.z : g1.x, ga3 = s ? g1.w : g1.y;
          const uint32_t ua0 = s ? u0.z : u0.x, ua2 = s ? u0.w : u0.y, ua1 = s ? u1.z : u1.x, ua3 = s ? u1.w : u1.y;
#pragma unroll
          for (int nc = 0; nc < 4; ++nc) {
            mma16816(ag[nc], ga0, ga1, ga2, ga3, bq[p][s][nc].x, bq[p][s][nc].y);
            mma16816(au[nc], ua0, ua1, ua2, ua3, bq[p][s][nc].x, bq[p][s][nc].y);
          }
        }
      }
    }
  }
  // ---- first B2 batch in flight while H is formed and exchanged
  uint2 b2[KB2][4];
#pragma unroll
  for (int i = 0; i < KB2; ++i)
#pragma unroll
    for (int nc = 0; nc < 4; ++nc) {
      const long ib = ((long)i * (BB / 8) + slice * 4 + nc) * 32 + lane;
      b2[i][nc] = ib < lim_b ? __ldg(B2f + ib) : z2;
    }
  // ---- H = silu(G) * U -> BF16 -> smem (this warp's 32 columns of the tile's 16 rows)
#pragma unroll
  for (int nc = 0; nc < 4; ++nc) {
    const int col = slice * 32 + nc * 8 + 2 * q;
    const uint32_t h0 = pack_bf16(silu_f(ag[nc][0]) * au[nc][0], silu_f(ag[nc][1]) * au[nc][1]);
    const uint32_t h1 = pack_bf16(silu_f(ag[nc][2]) * au[nc][2], silu_f(ag[nc][3]) * au[nc][3]);
    *(uint32_t*)&Hs[tt][r4][col] = h0;
    *(uint32_t*)&Hs[tt][r4 + 8][col] = h1;
  }
  __syncthreads();
  // ---- GEMM2: Y = H @ B2 for this warp's 32 columns
  float ay[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int e = 0; e < 4; ++e) ay[i][e] = 0.f;
  const int lrow = (lane & 7) + ((lane >> 3) & 1) * 8, lcol = (lane >> 4) * 8;
#pragma unroll
  for (int kb = 0; kb < KK; kb += KB2) {
    if (kb > 0) {
#pragma unroll
      for (int i = 0; i < KB2; ++i)
#pragma unroll
        for (int nc = 0; nc < 4; ++nc) {
          const long ib = ((long)(kb + i) * (BB / 8) + slice * 4 + nc) * 32 + lane;
          b2[i][nc] = ib < lim_b ? __ldg(B2f + ib) : z2;
        }
      asm volatile("fence.acq_rel.cta;" ::: "memory");
    }
#pragma unroll
    for (int i = 0; i < KB2; ++i) {
      uint32_t a0, a1, a2, a3;
      ldsm_x4(smem_u32(&Hs[tt][lrow][(kb + i) * 16 + lcol]), a0, a1, a2, a3);
#pragma unroll
      for (int nc = 0; nc < 4; ++nc) mma16816(ay[nc], a0, a1, a2, a3, b2[i][nc].x, b2[i][nc].y);
    }
  }
  // ---- 1 x 128 group amax: row max over this warp's 32 columns, then over the group's slices / rows through smem
  float m[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    m[h] = 0.f;
#pragma unroll
    for (int nc = 0; nc < 4; ++nc) m[h] = amax2(m[h], ay[nc][2 * h], ay[nc][2 * h + 1]);
    m[h] = quad_max(m[h]);
  }
  if (q == 0) { red[tt][slice][r4] = m[0]; red[tt][slice][r4 + 8] = m[1]; }
  __syncthreads();
  const int s0 = (slice / GW) * GW;
  float inv[2], gm[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int rb0 = (r4 + 8 * h) & ~(GR - 1);
    gm[h] = 0.f;
#pragma unroll
    for (int s = 0; s < GW; ++s)
#pragma unroll
      for (int rr = 0; rr < GR; ++rr) gm[h] = fmaxf(gm[h], red[tt][s0 + s][rb0 + rr]);
    inv[h] = inv_of(gm[h]);
  }
  // ---- FP8 stores (4 bytes per lane per pair of 8-column tiles, as kE) and the group scale
  const bool odd = (lane & 1) != 0;
  const int c = 2 * q;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const long rb = rowo[h] + slice * 32;
#pragma unroll
    for (int nn = 0; nn < 4; nn += 2) {
      const uint32_t a = pack_e4m3(ay[nn][2 * h] * inv[h], ay[nn][2 * h + 1] * inv[h]);
      const uint32_t bb = pack_e4m3(ay[nn + 1][2 * h] * inv[h], ay[nn + 1][2 * h + 1] * inv[h]);
      const uint32_t y = __shfl_xor_sync(0xffffffffu, odd ? a : bb, 1);
      if (ok[h]) {
        if (!odd) st_u32b(out, rb + 8 * nn + c, lim_o, a | (y << 16), err);
        else st_u32b(out, rb + 8 * nn + 8 + c - 2, lim_o, y | (bb << 16), err);
      }
    }
    if (ok[h] && q == 0 && slice == s0 && ((r4 + 8 * h) & (GR - 1)) == 0)
      st_f32<false>(hs, (long)((jk[h] * BB + slice * 32) >> 7) * ld + tk[h], lim_s, scale_of(gm[h]), err);
  }
}

template <int BB, int TPC, int CPB>
static void run_N(torch::Tensor gu, torch::Tensor b1pf, torch::Tensor b2f, torch::Tensor h8, torch::Tensor hs, int64_t M, int64_t n,
                  torch::Tensor err) {
  const int64_t nb = n / BB, R = M * nb;
  const int64_t grid = (R + 16 * TPC - 1) / (16 * TPC);
  TORCH_CHECK(R + 16 * TPC < (1ll << 31) && grid < (1ll << 31), "kN: row range");
  const long ld = hs.stride(1), lim_s = (n / 128 - 1) * ld + M;
  const long lim_a = M * 2 * n / 8, lim_b = (long)BB * BB / 4, lim_o = M * n;
  kN<BB, TPC, CPB><<<(unsigned)grid, TPC * BB, 0, at::cuda::getCurrentCUDAStream()>>>((const __nv_bfloat16*)gu.data_ptr(),
      (const uint2*)b1pf.data_ptr(), (const uint2*)b2f.data_ptr(), (uint8_t*)h8.data_ptr(), hs.data_ptr<float>(), (int)ld, (int)R,
      (int)nb, (int)n, lim_a, lim_b, lim_o, lim_s, err.data_ptr<int>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void decode_n(torch::Tensor gu, torch::Tensor b1pf, torch::Tensor b2f, torch::Tensor h8, torch::Tensor hs, int64_t b, int64_t tpc,
              int64_t cpb, torch::Tensor err) {
  const at::cuda::CUDAGuard guard(gu.device());
  TORCH_CHECK(gu.is_cuda() && b1pf.is_cuda() && b2f.is_cuda() && h8.is_cuda(), "CUDA tensors");
  TORCH_CHECK(gu.dim() == 2 && h8.dim() == 2, "gu M x 2n, h8 M x n");
  const int64_t M = h8.size(0), n = h8.size(1);
  TORCH_CHECK(b == 64 || b == 128 || b == 256, "decode_n: b must be 64, 128 or 256");
  TORCH_CHECK(M >= 1 && n % 128 == 0 && n % b == 0 && (n / b) % 2 == 0, "decode_n: n");
  TORCH_CHECK(gu.size(0) == M && gu.size(1) == 2 * n && gu.scalar_type() == at::kBFloat16 && gu.is_contiguous(), "gu");
  TORCH_CHECK(h8.element_size() == 1 && h8.is_contiguous(), "h8");
  TORCH_CHECK(b1pf.scalar_type() == at::kBFloat16 && b2f.scalar_type() == at::kBFloat16 && b1pf.is_contiguous() && b2f.is_contiguous()
              && b1pf.numel() == b * b && b2f.numel() == b * b, "B fragments");
  TORCH_CHECK(((uintptr_t)gu.data_ptr() % 16) == 0 && ((uintptr_t)h8.data_ptr() % 16) == 0 && ((uintptr_t)b1pf.data_ptr() % 16) == 0
              && ((uintptr_t)b2f.data_ptr() % 16) == 0, "alignment");
  TORCH_CHECK(2 * M * n < (1ll << 31), "index range");
  check_hs(hs, M, n);
  check_err(err);
#define KNX(BB_, TPC_, CPB_) if (b == BB_ && tpc == TPC_ && cpb == CPB_) { run_N<BB_, TPC_, CPB_>(gu, b1pf, b2f, h8, hs, M, n, err); return; }
  KNX(64, 4, 2) KNX(64, 2, 2) KNX(128, 2, 4) KNX(128, 2, 2) KNX(128, 1, 4) KNX(256, 1, 4)
  TORCH_CHECK(false, "decode_n: unsupported config");
}
'''

KERNEL_E3 = r'''// ------------------------------------------------------------------ kernel E3: kE with 16-byte loads, TPW tiles per warp (b = 32 / 64)
// Not persistent (as kE: hardware CTA refill), WPC warps per CTA, warp w owns the TPW consecutive 16-row tiles
// TPW (WPC blockIdx.x + w) + 0 .. TPW - 1. All gate / up loads of its tiles are issued first (16-byte loads, lane q loads bytes
// [64 c + 16 q, +16) of 64-byte chunk c of a row, i.e. kE2's permuted K order of GEMM1; B1 fragments from B1^T[:, P]) and
// pinned ahead of the math by a CTA fence (as kD2). b = 32: the B1 / B2 fragments are loaded once per warp (shared by its
// tiles). GEMM / SiLU / GEMM / 1 x 128 output per tile exactly as kE. Every global access is predicated by a host-passed
// extent (lim_a uint4 of gu, lim_o bytes of h8, lim_s floats of hs) besides the row predicate. No barriers, no smem.
template <int BK, int TPW, int WPC>
__global__ void __launch_bounds__(WPC * 32)
kE3(const __nv_bfloat16* __restrict__ gu, const uint2* __restrict__ B1pf, const uint2* __restrict__ B2f, uint8_t* __restrict__ out,
    float* __restrict__ hs, int ld, int R, int nb, int n, long lim_a, long lim_o, long lim_s, int* __restrict__ err) {
  constexpr int NN = BK / 8, KK = BK / 16, GR = 128 / BK, NCH = BK / 32;
  constexpr bool HOIST = BK == 32;                          // b = 32: B fragments in registers (2 x 16 registers)
  constexpr int HK = HOIST ? KK : 1, HN = HOIST ? NN : 1;
  static_assert(BK == 32 || BK == 64, "BK");
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, q = lane & 3, r4 = lane >> 2;
  const int tile0 = (blockIdx.x * WPC + warp) * TPW;
  const long upq = n / 8;
  const uint4* gu4 = (const uint4*)gu;
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  uint4 xa[TPW][2][2][NCH];                                 // [tile][gate | up][row r4 | r4 + 8][64-byte chunk]
  bool ok[TPW][2];
  int tk[TPW][2], jk[TPW][2];
#pragma unroll
  for (int w = 0; w < TPW; ++w)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int rho = (tile0 + w) * 16 + r4 + 8 * h;
      ok[w][h] = rho < R;
      const int t = ok[w][h] ? rho / nb : 0, j = ok[w][h] ? rho - t * nb : 0;
      tk[w][h] = t; jk[w][h] = j;
      const long ab = ((long)t * 2 * n + (long)j * BK) / 8 + q;
#pragma unroll
      for (int c = 0; c < NCH; ++c) {
        const long ia = ab + 4 * c, iu = ia + upq;
        xa[w][0][h][c] = (ok[w][h] && ia < lim_a) ? __ldg(gu4 + ia) : z4;
        xa[w][1][h][c] = (ok[w][h] && iu < lim_a) ? __ldg(gu4 + iu) : z4;
      }
    }
  uint2 b1h[HK][HN], b2h[HK][HN];
  if constexpr (HOIST) {
#pragma unroll
    for (int kk = 0; kk < KK; ++kk)
#pragma unroll
      for (int nn = 0; nn < NN; ++nn) { b1h[kk][nn] = __ldg(B1pf + (kk * NN + nn) * 32 + lane); b2h[kk][nn] = __ldg(B2f + (kk * NN + nn) * 32 + lane); }
  }
  if constexpr (BK == 64 || TPW > 1) asm volatile("fence.acq_rel.cta;" ::: "memory");   // keep later chunks' / tiles' loads ahead (kD2)
  const bool odd = (lane & 1) != 0;
  const int cq = 2 * q;
#pragma unroll
  for (int w = 0; w < TPW; ++w) {
    float ag[NN][4], au[NN][4];
#pragma unroll
    for (int i = 0; i < NN; ++i)
#pragma unroll
      for (int e = 0; e < 4; ++e) { ag[i][e] = 0.f; au[i][e] = 0.f; }
#pragma unroll
    for (int kk = 0; kk < KK; ++kk) {
      const int c = kk >> 1;
      const bool hi = (kk & 1) != 0;
      uint32_t xg[4], xu[4];
      xg[0] = hi ? xa[w][0][0][c].z : xa[w][0][0][c].x;  xg[1] = hi ? xa[w][0][1][c].z : xa[w][0][1][c].x;
      xg[2] = hi ? xa[w][0][0][c].w : xa[w][0][0][c].y;  xg[3] = hi ? xa[w][0][1][c].w : xa[w][0][1][c].y;
      xu[0] = hi ? xa[w][1][0][c].z : xa[w][1][0][c].x;  xu[1] = hi ? xa[w][1][1][c].z : xa[w][1][1][c].x;
      xu[2] = hi ? xa[w][1][0][c].w : xa[w][1][0][c].y;  xu[3] = hi ? xa[w][1][1][c].w : xa[w][1][1][c].y;
#pragma unroll
      for (int nn = 0; nn < NN; ++nn) {
        uint2 bf;
        if constexpr (HOIST) bf = b1h[kk][nn]; else bf = __ldg(B1pf + (kk * NN + nn) * 32 + lane);
        mma16816(ag[nn], xg[0], xg[1], xg[2], xg[3], bf.x, bf.y);
        mma16816(au[nn], xu[0], xu[1], xu[2], xu[3], bf.x, bf.y);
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
        uint2 bf;
        if constexpr (HOIST) bf = b2h[kk][nn]; else bf = __ldg(B2f + (kk * NN + nn) * 32 + lane);
        mma16816(ay[nn], hf[kk][0], hf[kk][1], hf[kk][2], hf[kk][3], bf.x, bf.y);
      }
    float m[2], inv[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      m[h] = 0.f;
#pragma unroll
      for (int nn = 0; nn < NN; ++nn) m[h] = amax2(m[h], ay[nn][2 * h], ay[nn][2 * h + 1]);
      m[h] = rows_max<GR>(quad_max(m[h]));
      inv[h] = inv_of(m[h]);
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const long rowo = (long)tk[w][h] * n + (long)jk[w][h] * BK;
#pragma unroll
      for (int nn = 0; nn < NN; nn += 2) {
        const uint32_t a = pack_e4m3(ay[nn][2 * h] * inv[h], ay[nn][2 * h + 1] * inv[h]);
        const uint32_t bb = pack_e4m3(ay[nn + 1][2 * h] * inv[h], ay[nn + 1][2 * h + 1] * inv[h]);
        const uint32_t y = __shfl_xor_sync(0xffffffffu, odd ? a : bb, 1);
        if (ok[w][h]) {
          if (!odd) st_u32b(out, rowo + 8 * nn + cq, lim_o, a | (y << 16), err);
          else st_u32b(out, rowo + 8 * nn + 8 + cq - 2, lim_o, y | (bb << 16), err);
        }
      }
      if (ok[w][h] && q == 0 && (r4 & (GR - 1)) == 0)
        st_f32<false>(hs, (long)(jk[w][h] / GR) * ld + tk[w][h], lim_s, scale_of(m[h]), err);
    }
  }
}

template <int BK, int TPW, int WPC>
static void run_E3(torch::Tensor gu, torch::Tensor b1pf, torch::Tensor b2f, torch::Tensor h8, torch::Tensor hs, int64_t M, int64_t n,
                   torch::Tensor err) {
  const int64_t nb = n / BK, R = M * nb;
  const int64_t grid = (R + 16 * TPW * WPC - 1) / (16 * TPW * WPC);
  TORCH_CHECK(R + 16 * TPW * WPC < (1ll << 31) && grid < (1ll << 31), "kE3: row range");
  const long ld = hs.stride(1), lim_s = (n / 128 - 1) * ld + M;
  const long lim_a = M * 2 * n / 8, lim_o = M * n;
  kE3<BK, TPW, WPC><<<(unsigned)grid, WPC * 32, 0, at::cuda::getCurrentCUDAStream()>>>((const __nv_bfloat16*)gu.data_ptr(),
      (const uint2*)b1pf.data_ptr(), (const uint2*)b2f.data_ptr(), (uint8_t*)h8.data_ptr(), hs.data_ptr<float>(), (int)ld, (int)R,
      (int)nb, (int)n, lim_a, lim_o, lim_s, err.data_ptr<int>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void decode_small3(torch::Tensor gu, torch::Tensor b1pf, torch::Tensor b2f, torch::Tensor h8, torch::Tensor hs, int64_t b, int64_t tpw,
                   int64_t wpc, torch::Tensor err) {
  const at::cuda::CUDAGuard guard(gu.device());
  TORCH_CHECK(gu.is_cuda() && b1pf.is_cuda() && b2f.is_cuda() && h8.is_cuda(), "CUDA tensors");
  TORCH_CHECK(gu.dim() == 2 && h8.dim() == 2, "gu M x 2n, h8 M x n");
  const int64_t M = h8.size(0), n = h8.size(1);
  TORCH_CHECK(b == 32 || b == 64, "decode_small3: b must be 32 or 64");
  TORCH_CHECK(M >= 1 && n % 128 == 0 && n % b == 0 && (n / b) % (128 / b) == 0, "decode_small3: n");
  TORCH_CHECK(gu.size(0) == M && gu.size(1) == 2 * n && gu.scalar_type() == at::kBFloat16 && gu.is_contiguous(), "gu");
  TORCH_CHECK(h8.element_size() == 1 && h8.is_contiguous(), "h8");
  TORCH_CHECK(b1pf.scalar_type() == at::kBFloat16 && b2f.scalar_type() == at::kBFloat16 && b1pf.is_contiguous() && b2f.is_contiguous()
              && b1pf.numel() == b * b && b2f.numel() == b * b, "B fragments");
  TORCH_CHECK(((uintptr_t)gu.data_ptr() % 16) == 0 && ((uintptr_t)h8.data_ptr() % 16) == 0 && ((uintptr_t)b1pf.data_ptr() % 16) == 0
              && ((uintptr_t)b2f.data_ptr() % 16) == 0, "alignment");
  TORCH_CHECK(2 * M * n < (1ll << 31), "index range");
  check_hs(hs, M, n);
  check_err(err);
#define KE3X(BK_, TPW_, WPC_) if (b == BK_ && tpw == TPW_ && wpc == WPC_) { run_E3<BK_, TPW_, WPC_>(gu, b1pf, b2f, h8, hs, M, n, err); return; }
  KE3X(32, 1, 4) KE3X(32, 2, 4) KE3X(32, 1, 8) KE3X(32, 2, 8) KE3X(64, 1, 4) KE3X(64, 2, 4)
  TORCH_CHECK(false, "decode_small3: unsupported config");
}
'''

CPP = r"""
#include <torch/extension.h>
void fused_small(torch::Tensor gu, torch::Tensor h8, torch::Tensor hs, torch::Tensor b1t, torch::Tensor b2t,
                 int64_t b, int64_t sub, int64_t stages, int64_t R_box, int64_t T_box, int64_t grid, int64_t occ, torch::Tensor err);
void gemm_k1(torch::Tensor gu, torch::Tensor b1t, torch::Tensor hbuf, int64_t M, int64_t n, int64_t b,
             int64_t R_box, int64_t T_box, int64_t grid, torch::Tensor err);
void gemm_k2(torch::Tensor hbuf, torch::Tensor b2t, torch::Tensor h8, torch::Tensor hs, int64_t M, int64_t n, int64_t b,
             int64_t R_box, int64_t T_box, int64_t grid, torch::Tensor err, int64_t pdl);
void slice_k1(torch::Tensor gu, torch::Tensor b1t, torch::Tensor hbuf, int64_t M, int64_t n, int64_t b,
              int64_t R_box, int64_t T_box, torch::Tensor err, int64_t sw);
void slice_k2(torch::Tensor hbuf, torch::Tensor b2t, torch::Tensor h8, torch::Tensor hs, int64_t M, int64_t n, int64_t b,
              int64_t R_box, int64_t T_box, torch::Tensor err, int64_t pdl);
void decode_k1(torch::Tensor gu, torch::Tensor b1f, torch::Tensor hbuf, int64_t M, int64_t n, int64_t b, int64_t mr,
               int64_t chk, torch::Tensor err);
void decode_k2(torch::Tensor hbuf, torch::Tensor b2f, torch::Tensor h8, torch::Tensor hs, int64_t M, int64_t n, int64_t b, int64_t mr,
               int64_t chk, torch::Tensor err);
void decode_small(torch::Tensor gu, torch::Tensor b1f, torch::Tensor b2f, torch::Tensor h8, torch::Tensor hs, int64_t b,
                  int64_t chk, torch::Tensor err);
void decode_small2(torch::Tensor gu, torch::Tensor b1pf, torch::Tensor b2f, torch::Tensor h8, torch::Tensor hs, int64_t b,
                   int64_t cps, torch::Tensor err);
void decode2_k1(torch::Tensor gu, torch::Tensor b1pf, torch::Tensor hbuf, int64_t b, int64_t mr, int64_t nc, int64_t nw, torch::Tensor err);
void decode2_k2(torch::Tensor hbuf, torch::Tensor b2pf, torch::Tensor h8, torch::Tensor hs, int64_t b, int64_t mr, int64_t nc, int64_t nw,
                torch::Tensor err, int64_t pdl);
void decode_n(torch::Tensor gu, torch::Tensor b1pf, torch::Tensor b2f, torch::Tensor h8, torch::Tensor hs, int64_t b, int64_t tpc,
              int64_t cpb, torch::Tensor err);
void decode_small3(torch::Tensor gu, torch::Tensor b1pf, torch::Tensor b2f, torch::Tensor h8, torch::Tensor hs, int64_t b, int64_t tpw,
                   int64_t wpc, torch::Tensor err);
"""

SOURCE = HEADER + _wgmma_wrappers() + KERNEL_A + KERNEL_G + HOST + HOST_G + KERNEL_S + KERNEL_D + KERNEL_E + KERNEL_D2 + KERNEL_N + KERNEL_E3
FUNCS = ["fused_small", "gemm_k1", "gemm_k2", "slice_k1", "slice_k2", "decode_k1", "decode_k2", "decode_small", "decode_small2", "decode2_k1", "decode2_k2", "decode_n", "decode_small3"]

_ext = {}


def frag_b(Bt):
    # B^T (N x K, bf16) -> mma.sync m16n8k16 B fragments: [kk][nn][lane][2 x u32], n = 8 nn + lane/4, k = 16 kk + 2 (lane%4)
    b = Bt.shape[0]
    x = Bt.reshape(b // 8, 8, b // 16, 2, 4, 2)            # (nn, r, kk, h, q, e): n = 8 nn + r, k = 16 kk + 8 h + 2 q + e
    return x.permute(2, 0, 1, 4, 3, 5).contiguous()         # (kk, nn, r, q, h, e) -> lane = 4 r + q, words h


def perm_k(b):
    # kE2's K order of the first GEMM: logical k = 16 kk + 8 h + 2 q + e is physical column 32 (kk // 2) + 8 q + 4 (kk % 2) + 2 h + e
    P = [0] * b
    for kk in range(b // 16):
        for h in range(2):
            for q in range(4):
                for e in range(2):
                    P[16 * kk + 8 * h + 2 * q + e] = 32 * (kk // 2) + 8 * q + 4 * (kk % 2) + 2 * h + e
    assert sorted(P) == list(range(b))
    return P


def ext():
    if "e" not in _ext:
        os.makedirs(BUILD, exist_ok=True)
        _ext["e"] = load_inline(name="bfp8_blockhaar_a_ext", cpp_sources=[CPP], cuda_sources=[SOURCE], functions=FUNCS,
                                build_directory=BUILD, verbose=bool(os.environ.get("BHA_VERBOSE")),
                                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20",
                                                   "--use_fast_math", "-lineinfo", "-Xptxas=-v"],
                                extra_ldflags=[])
    return _ext["e"]

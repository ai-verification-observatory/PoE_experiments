# CUDA C++ kernels for blockhaar_a (helper): TMA + mbarrier + wgmma (sm_90a), compiled with load_inline into
# hidden_kernels/build/blockhaar_a/. The source is generated here (wgmma wrappers have up to 128 register operands).
import os, torch
from torch.utils.cpp_extension import load_inline

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.join(HERE, "build", "blockhaar_a")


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

// ------------------------------------------------------------------ PTX helpers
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
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n"
               ".reg .pred P1;\n"
               "LAB_WAIT:\n"
               "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
               "@P1 bra DONE;\n"
               "bra LAB_WAIT;\n"
               "DONE:\n"
               "}\n" :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void mbar_wait_spin(uint32_t bar, uint32_t parity) {
  asm volatile("{\n"
               ".reg .pred P1;\n"
               "LAB_WAIT:\n"
               "mbarrier.test_wait.parity.acquire.cluster.shared::cta.b64 P1, [%0], %1;\n"
               "@!P1 bra LAB_WAIT;\n"
               "}\n" :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ unsigned long long gtimer() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory"); return t; }
__device__ __forceinline__ unsigned long long gclock() { unsigned long long t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t) :: "memory"); return t; }
__device__ __forceinline__ void fence_barrier_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void named_bar(int id, int count) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(count) : "memory"); }

__device__ __forceinline__ void tma_load_2d(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
               :: "r"(dst), "l"((uint64_t)tm), "r"(bar), "r"(c0), "r"(c1) : "memory");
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
#ifdef BHA_SILU_TANH
// silu(g) = h + h tanh(h), h = g / 2: one MUFU op (tanh.approx.f32)
__device__ __forceinline__ float silu_f(float g) {
  const float h = 0.5f * g; float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(h));
  return fmaf(h, t, h);
}
#else
// silu(g) = g / (1 + exp(-g)): ex2.approx + rcp.approx (two MUFU ops)
__device__ __forceinline__ float silu_f(float g) { return __fdividef(g, 1.0f + __expf(-g)); }
#endif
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
__device__ __forceinline__ void mbar_arrive_cluster(uint32_t remote_addr) {
  asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" :: "r"(remote_addr) : "memory");
}
__device__ __forceinline__ void cluster_sync_all() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ void tma_load_3d(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];"
               :: "r"(dst), "l"((uint64_t)tm), "r"(bar), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
__device__ __forceinline__ void tma_load_2d_mc(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, uint16_t mask) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%3, %4}], [%2], %5;"
               :: "r"(dst), "l"((uint64_t)tm), "r"(bar), "r"(c0), "r"(c1), "h"(mask) : "memory");
}
__device__ __forceinline__ void tma_load_4d_mc(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, int c2, int c3, uint16_t mask) {
  asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%3, %4, %5, %6}], [%2], %7;"
               :: "r"(dst), "l"((uint64_t)tm), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "h"(mask) : "memory");
}
__device__ __forceinline__ void bulk_s2dsmem(uint32_t dst_cluster, uint32_t src_cta, uint32_t bytes, uint32_t mbar_cluster) {
  asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst_cluster), "r"(src_cta), "r"(bytes), "r"(mbar_cluster) : "memory");
}
__device__ __forceinline__ void named_arrive(int id, int count) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(count) : "memory"); }
"""

KERNEL_A = r"""
// ------------------------------------------------------------------ kernel A: b <= 128, B1 and B2 resident in smem
// 2 consumer warpgroups (each: 64*SUB rows per tile, alternating tiles) + 1 producer warp (TMA).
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
};

template <int N> struct WG;
#define WG_SPEC(N) template <> struct WG<N> { \
  static __device__ __forceinline__ void ss(float (&d)[N / 2], uint64_t a, uint64_t b, int s) { wgmma_ss_n##N(d, a, b, s); } \
  static __device__ __forceinline__ void rs(float (&d)[N / 2], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t b, int s) { wgmma_rs_n##N(d, a0, a1, a2, a3, b, s); } };
WG_SPEC(32) WG_SPEC(64) WG_SPEC(128) WG_SPEC(256)

template <int BK, int SUB, int STAGES>
__global__ void __launch_bounds__(384, 1)
kA(const __grid_constant__ CUtensorMap tmX, const __grid_constant__ CUtensorMap tmB1,
   const __grid_constant__ CUtensorMap tmB2, const __grid_constant__ CUtensorMap tmY,
   const float* __restrict__ sp, int num_tiles, int JT, int R_box, int T_box) {
  using C = CfgA<BK, SUB, STAGES>;
  static_assert(STAGES % 2 == 0, "each stage must belong to one consumer warpgroup");
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  const uint32_t sbase = smem_u32(smem);
  const uint32_t bar_full = sbase + C::OFF_BAR, bar_empty = bar_full + 8 * STAGES, bar_b = bar_empty + 8 * STAGES;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

  if (tid == 0) {
    for (int s = 0; s < STAGES; ++s) { mbar_init(bar_full + 8 * s, 1); mbar_init(bar_empty + 8 * s, 1); }
    mbar_init(bar_b, 1);
    fence_barrier_init();
  }
  __syncthreads();

  if (warp >= 8) {                                   // ---------------- producer warpgroup (one thread issues TMA)
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (warp == 8 && lane == 0) {
      mbar_expect_tx(bar_b, 2 * C::BMAT);
      for (int kc = 0; kc < C::KC; ++kc) {
        tma_load_2d(sbase + C::OFF_B1 + kc * BK * C::ROWB, &tmB1, bar_b, kc * C::KW, 0);
        tma_load_2d(sbase + C::OFF_B2 + kc * BK * C::ROWB, &tmB2, bar_b, kc * C::KW, 0);
      }
      for (int i = 0;; ++i) {
        const int tile = blockIdx.x + i * gridDim.x;
        if (tile >= num_tiles) break;
        const int s = i % STAGES;
        if (i >= STAGES) mbar_wait(bar_empty + 8 * s, ((i / STAGES) + 1) & 1);
        const int j0 = (tile % JT) * R_box, t0 = (tile / JT) * T_box;
        const uint32_t fb = bar_full + 8 * s;
        mbar_expect_tx(fb, C::STAGE);
        const uint32_t xs = sbase + C::OFF_X + s * C::STAGE;
        for (int kc = 0; kc < C::KC; ++kc) {
          tma_load_4d(xs + kc * C::XCHUNK, &tmX, fb, kc * C::KW, j0, 0, t0);
          tma_load_4d(xs + C::XT + kc * C::XCHUNK, &tmX, fb, kc * C::KW, j0, 1, t0);
        }
      }
    }
    return;
  }

  // ---------------- consumers
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
  const int wg = warp >> 2, wi = warp & 3;
  const float inv_s = 1.0f / sp[0];
  mbar_wait(bar_b, 0);
  int nloc = 0;
  for (int i = wg;; i += 2, ++nloc) {
    const int tile = blockIdx.x + i * gridDim.x;
    if (tile >= num_tiles) break;
    const int s = i % STAGES;
    mbar_wait(bar_full + 8 * s, (i / STAGES) & 1);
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
      wgmma_fence();
#pragma unroll
      for (int kk = 0; kk < BK / 16; ++kk) {
        const uint64_t db = make_desc(sbase + C::OFF_B2 + (kk * 16 / C::KW) * BK * C::ROWB + ((kk * 16) % C::KW) * 2, C::SBO, C::SWZ);
        WG<BK>::rs(ay, hf[4 * kk], hf[4 * kk + 1], hf[4 * kk + 2], hf[4 * kk + 3], db, kk != 0);
      }
      wgmma_commit();
      wgmma_wait<0>();
      fence_acc(ay);
      if (sub == 0) {                                // staging buffer free? (store issued 2 tiles ago)
        if (wi == 0 && lane == 0) bulk_wait_read<1>();
        named_bar(1 + wg, 128);
      }
      const int r = sub * 64 + wi * 16 + (lane >> 2), c = 2 * (lane & 3);
#pragma unroll
      for (int j = 0; j < BK / 8; ++j) {
        st_shared_u16(ys + swz<C::YMASK>(r * BK + 8 * j + c), pack_e4m3(ay[4 * j] * inv_s, ay[4 * j + 1] * inv_s));
        st_shared_u16(ys + swz<C::YMASK>((r + 8) * BK + 8 * j + c), pack_e4m3(ay[4 * j + 2] * inv_s, ay[4 * j + 3] * inv_s));
      }
    }
    fence_proxy_async();
    named_bar(1 + wg, 128);
    if (wi == 0 && lane == 0) {
      tma_store_3d(&tmY, ys, 0, (tile % JT) * R_box, (tile / JT) * T_box);
      bulk_commit();
    }
  }
  if (wi == 0 && lane == 0) bulk_wait_read<0>();
}
"""

HOST = r"""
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

template <int BK, int SUB, int STAGES>
static void run_A(torch::Tensor gu, torch::Tensor h8, torch::Tensor s, torch::Tensor b1t, torch::Tensor b2t,
                  int R_box, int T_box, int grid) {
  using C = CfgA<BK, SUB, STAGES>;
  const int64_t M = h8.size(0), n = h8.size(1), nb = n / BK;
  TORCH_CHECK(R_box * T_box == C::ROWS, "R_box * T_box must equal ROWS");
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
  if (grid <= 0) grid = 132;
  grid = std::min(grid, num_tiles);
  auto kern = kA<BK, SUB, STAGES>;
  static bool attr = false;
  if (!attr) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM); attr = true; }
  kern<<<grid, 384, C::SMEM, at::cuda::getCurrentCUDAStream()>>>(tmX, tmB1, tmB2, tmY, s.data_ptr<float>(), num_tiles, JT, R_box, T_box);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void fused_small(torch::Tensor gu, torch::Tensor h8, torch::Tensor s, torch::Tensor b1t, torch::Tensor b2t,
                 int64_t b, int64_t sub, int64_t stages, int64_t R_box, int64_t T_box, int64_t grid) {
  const at::cuda::CUDAGuard guard(gu.device());
#define DISPATCH_A(BK_, SUB_, ST_) if (b == BK_ && sub == SUB_ && stages == ST_) { run_A<BK_, SUB_, ST_>(gu, h8, s, b1t, b2t, (int)R_box, (int)T_box, (int)grid); return; }
  DISPATCH_A(32, 4, 4) DISPATCH_A(32, 2, 6) DISPATCH_A(32, 1, 6) DISPATCH_A(64, 2, 4) DISPATCH_A(64, 1, 6) DISPATCH_A(128, 1, 4)
  DISPATCH_A(32, 1, 12) DISPATCH_A(32, 1, 16) DISPATCH_A(64, 1, 8) DISPATCH_A(64, 1, 10) DISPATCH_A(32, 2, 8)
  TORCH_CHECK(false, "fused_small: unsupported config");
}
"""

KERNEL_G = r'''// ------------------------------------------------------------------ kernel G: persistent GEMM, 128 x BN tiles, K steps of 64
// DUAL (K1): G = Xg @ B1[:, n-tile], U = Xu @ B1[:, n-tile], H = silu(G) * U -> BF16 (3D view of H)
// !DUAL (K2): Y = H @ B2[:, n-tile] -> FP8 (3D view of h8)
// 2 consumer warpgroups (64 rows each, cooperative on the tile) + 1 producer warp. MC: 2-CTA cluster; K1 pairs along N and
// multicasts X (rank 0 loads gate, rank 1 up); K2 pairs along M and multicasts B2 (each rank loads 128 of the 256 rows).
template <bool DUAL, int BN, int STAGES, bool MC>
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
  static constexpr int OUT_HALF = DUAL ? BM * 128 : BM * 128;   // bytes of one 64-col (bf16) / 128-col (fp8) store box
  static constexpr int NHALF = DUAL ? BN / 64 : BN / 128;
};

template <bool DUAL, int BN, int STAGES, bool MC>
__global__ void __launch_bounds__(384, 1)
kG(const __grid_constant__ CUtensorMap tmA, const __grid_constant__ CUtensorMap tmB, const __grid_constant__ CUtensorMap tmO,
   const float* __restrict__ sp, int num_ctiles, int JT, int R_box, int T_box, int KS, int NT, int RT) {
  using C = CfgG<DUAL, BN, STAGES, MC>;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  const uint32_t sbase = smem_u32(smem);
  const uint32_t bar_full = sbase + C::OFF_BAR, bar_empty = bar_full + 8 * STAGES;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint32_t rank = MC ? cluster_rank() : 0;
  const int ncl = MC ? gridDim.x / 2 : gridDim.x;
  const int cid = MC ? blockIdx.x / 2 : blockIdx.x;

  if (tid == 0) {
    for (int s = 0; s < STAGES; ++s) { mbar_init(bar_full + 8 * s, 1); mbar_init(bar_empty + 8 * s, MC ? 4 : 2); }
    fence_barrier_init();
  }
  if (MC) cluster_sync_all(); else __syncthreads();

  // tile -> (row tile, n tile)
  auto tile_of = [&](int tau, int& rt, int& nt) {
    if (MC && DUAL) { const int np = NT / 2; rt = tau / np; nt = 2 * (tau % np) + (int)rank; }
    else if (MC) { nt = tau % NT; rt = 2 * (tau / NT) + (int)rank; }
    else { rt = tau / NT; nt = tau % NT; }
  };

  if (warp >= 8) {                                   // ---------------- producer warpgroup (one thread issues TMA)
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (warp == 8 && lane == 0) {
      int g = 0;
      for (int i = 0;; ++i) {
        const int tau = cid + i * ncl;
        if (tau >= num_ctiles) break;
        int rt, nt; tile_of(tau, rt, nt);
        const int j0 = (rt % JT) * R_box, t0 = (rt / JT) * T_box, n0 = nt * BN;
        for (int ks = 0; ks < KS; ++ks, ++g) {
          const int s = g % STAGES;
          if (g >= STAGES) mbar_wait(bar_empty + 8 * s, ((g / STAGES) + 1) & 1);
          const uint32_t fb = bar_full + 8 * s, st = sbase + s * C::STAGE;
          mbar_expect_tx(fb, C::STAGE);
          if constexpr (DUAL) {
            if constexpr (MC) {
              tma_load_4d_mc(st + rank * C::A_BYTES, &tmA, fb, ks * 64, j0, (int)rank, t0, (uint16_t)3);
            } else {
              tma_load_4d(st, &tmA, fb, ks * 64, j0, 0, t0);
              tma_load_4d(st + C::A_BYTES, &tmA, fb, ks * 64, j0, 1, t0);
            }
            tma_load_2d(st + 2 * C::A_BYTES, &tmB, fb, ks * 64, n0);
          } else {
            tma_load_3d(st, &tmA, fb, ks * 64, j0, t0);
            if constexpr (MC) tma_load_2d_mc(st + C::A_BYTES + rank * (C::B_BYTES / 2), &tmB, fb, ks * 64, n0 + (int)rank * (BN / 2), (uint16_t)3);
            else tma_load_2d(st + C::A_BYTES, &tmB, fb, ks * 64, n0);
          }
        }
      }
    }
  } else {                                           // ---------------- consumers (cooperative)
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
    const int wg = warp >> 2, wi = warp & 3;
    const float inv_s = 1.0f / sp[0];
    const uint32_t out_s = sbase + C::OFF_OUT;
    int g = 0;
    for (int i = 0;; ++i) {
      const int tau = cid + i * ncl;
      if (tau >= num_ctiles) break;
      int rt, nt; tile_of(tau, rt, nt);
      float acc0[C::NACC];
      float acc1[DUAL ? C::NACC : 1];
      for (int ks = 0; ks < KS; ++ks, ++g) {
        const int s = g % STAGES;
        mbar_wait(bar_full + 8 * s, (g / STAGES) & 1);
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
          if (wi == 0 && lane == 0) {
            const uint32_t eb = bar_empty + 8 * ((g - 1) % STAGES);
            mbar_arrive(eb);
            if constexpr (MC) mbar_arrive_cluster(mapa_u32(eb, rank ^ 1));
          }
        }
      }
      wgmma_wait<0>();
      fence_acc(acc0);
      if constexpr (DUAL) fence_acc(acc1);
      if (wi == 0 && lane == 0) {
        const uint32_t eb = bar_empty + 8 * ((g - 1) % STAGES);
        mbar_arrive(eb);
        if constexpr (MC) mbar_arrive_cluster(mapa_u32(eb, rank ^ 1));
      }
      // ---- epilogue: registers -> swizzled staging -> TMA store
      if (tid == 0) bulk_wait_read<0>();
      named_bar(1, 256);
      const int r = wg * 64 + wi * 16 + (lane >> 2), c = 2 * (lane & 3);
      if constexpr (DUAL) {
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
#pragma unroll
        for (int j = 0; j < BN / 8; ++j) {
          const int col = 8 * j + c, h = col / 128, cc = col % 128;
          const uint32_t base = out_s + h * C::OUT_HALF;
          st_shared_u16(base + swz<7>(r * 128 + cc), pack_e4m3(acc0[4 * j] * inv_s, acc0[4 * j + 1] * inv_s));
          st_shared_u16(base + swz<7>((r + 8) * 128 + cc), pack_e4m3(acc0[4 * j + 2] * inv_s, acc0[4 * j + 3] * inv_s));
        }
      }
      fence_proxy_async();
      named_bar(1, 256);
      if (tid == 0) {
        const int j0 = (rt % JT) * R_box, t0 = (rt / JT) * T_box;
#pragma unroll
        for (int h = 0; h < C::NHALF; ++h)
          tma_store_3d(&tmO, out_s + h * C::OUT_HALF, nt * BN + h * (DUAL ? 64 : 128), j0, t0);
        bulk_commit();
      }
    }
    if (tid == 0) bulk_wait<0>();
  }
  if (MC) cluster_sync_all();
}
'''

HOST_G = r'''template <bool DUAL, int BN, int STAGES, bool MC>
static void run_G(torch::Tensor a, torch::Tensor bt, torch::Tensor out, torch::Tensor s, int64_t M, int64_t n, int BK,
                  int R_box, int T_box, int grid) {
  using C = CfgG<DUAL, BN, STAGES, MC>;
  const int64_t nb = n / BK;
  TORCH_CHECK(R_box * T_box == 128, "R_box * T_box must equal 128");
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
    uint32_t bx[2] = {64, (uint32_t)((MC && !DUAL) ? BN / 2 : BN)};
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
  int num_ctiles;
  if (MC && DUAL) num_ctiles = RT * (NT / 2);
  else if (MC) num_ctiles = ((RT + 1) / 2) * NT;
  else num_ctiles = RT * NT;
  auto kern = kG<DUAL, BN, STAGES, MC>;
  static bool attr = false;
  static int maxcl = 0;
  cudaLaunchConfig_t cfg = {};
  cfg.blockDim = dim3(384); cfg.dynamicSmemBytes = C::SMEM;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at_[1];
  at_[0].id = cudaLaunchAttributeClusterDimension; at_[0].val.clusterDim.x = MC ? 2 : 1; at_[0].val.clusterDim.y = 1; at_[0].val.clusterDim.z = 1;
  cfg.attrs = at_; cfg.numAttrs = 1;
  if (!attr) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM); attr = true;
    if (MC) {
      cfg.gridDim = dim3(132);
      int ncl = 0; cudaError_t e = cudaOccupancyMaxActiveClusters(&ncl, (void*)kern, &cfg);
      TORCH_CHECK(e == cudaSuccess && ncl > 0, "cudaOccupancyMaxActiveClusters failed");
      maxcl = ncl;
      printf("kG<%d,%d,%d,%d>: max active clusters %d\n", (int)DUAL, BN, STAGES, (int)MC, ncl);
    } else maxcl = 132;
  }
  if (grid <= 0) grid = maxcl;
  grid = std::min(grid, num_ctiles);
  cfg.gridDim = dim3(MC ? 2 * grid : grid);
  const float* sp = s.data_ptr<float>();
  cudaError_t e = cudaLaunchKernelEx(&cfg, kern, tmA, tmB, tmO, sp, num_ctiles, JT, R_box, T_box, KS, NT, RT);
  TORCH_CHECK(e == cudaSuccess, "launch kG failed: ", cudaGetErrorString(e));
}

void gemm_k1(torch::Tensor gu, torch::Tensor b1t, torch::Tensor hbuf, torch::Tensor s, int64_t M, int64_t n, int64_t b,
             int64_t stages, int64_t mc, int64_t R_box, int64_t T_box, int64_t grid) {
  const at::cuda::CUDAGuard guard(gu.device());
  if (stages == 4 && mc) { run_G<true, 128, 4, true>(gu, b1t, hbuf, s, M, n, (int)b, (int)R_box, (int)T_box, (int)grid); return; }
  if (stages == 4 && !mc) { run_G<true, 128, 4, false>(gu, b1t, hbuf, s, M, n, (int)b, (int)R_box, (int)T_box, (int)grid); return; }
  TORCH_CHECK(false, "gemm_k1: unsupported config");
}
void gemm_k2(torch::Tensor hbuf, torch::Tensor b2t, torch::Tensor h8, torch::Tensor s, int64_t M, int64_t n, int64_t b,
             int64_t stages, int64_t mc, int64_t R_box, int64_t T_box, int64_t grid) {
  const at::cuda::CUDAGuard guard(hbuf.device());
  if (stages == 4 && mc) { run_G<false, 256, 4, true>(hbuf, b2t, h8, s, M, n, (int)b, (int)R_box, (int)T_box, (int)grid); return; }
  if (stages == 4 && !mc) { run_G<false, 256, 4, false>(hbuf, b2t, h8, s, M, n, (int)b, (int)R_box, (int)T_box, (int)grid); return; }
  TORCH_CHECK(false, "gemm_k2: unsupported config");
}
'''

KERNEL_C = r'''
// ------------------------------------------------------------------ kernel C: b = 256 fused, 2-CTA cluster split over N
// CTA rank c owns columns [128c, 128c+128): B1[:, half] and B2[:, half] resident (64 KB each). 2 consumer warpgroups
// ping-pong on 64-row tiles: X ring (8 x 8 KB, consumed in tile order: TURN barriers), one H buffer [64 x 256] per CTA
// handed between the warpgroups (HB barriers). Each WG writes its H half, ships it to the peer's H buffer with a DSMEM
// bulk copy, computes Y_half = H (64 x 256) @ B2[:, half] and stores FP8 straight from registers.
namespace kc {
constexpr int OFF_B1 = 0, OFF_B2 = 65536, OFF_H = 131072, OFF_X = 163840, NX = 8, OFF_BAR = OFF_X + NX * 8192;
constexpr int SMEM = OFF_BAR + 256 + 1024;
}
template <int EPI>
__global__ void __launch_bounds__(384, 1)
kC(const __grid_constant__ CUtensorMap tmX, const __grid_constant__ CUtensorMap tmB1, const __grid_constant__ CUtensorMap tmB2,
   uint8_t* __restrict__ out, const float* __restrict__ sp, int num_tiles, int JT, int R_box, int T_box, int M, int n,
   unsigned long long* __restrict__ dbg) {
  using namespace kc;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  const uint32_t sbase = smem_u32(smem);
  const uint32_t bar_full = sbase + OFF_BAR, bar_empty = bar_full + 8 * NX, bar_b = bar_empty + 8 * NX;
  const uint32_t bar_hready = bar_b + 8, bar_hfree = bar_hready + 16;   // [2] each (one per consumer WG)
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint32_t rank = cluster_rank(), peer = rank ^ 1;
  const int ncl = gridDim.x / 2, cid = blockIdx.x / 2;
  const int nb = n / 256;
  int nloc = 0;
  for (int t = cid; t < num_tiles; t += ncl) ++nloc;

  if (tid == 0) {
    for (int q = 0; q < NX; ++q) { mbar_init(bar_full + 8 * q, 1); mbar_init(bar_empty + 8 * q, 1); }
    mbar_init(bar_b, 1);
    for (int w = 0; w < 2; ++w) { mbar_init(bar_hready + 8 * w, 1); mbar_init(bar_hfree + 8 * w, 1); }
    fence_barrier_init();
  }
  cluster_sync_all();

  if (warp >= 8) {                                   // ---------------- producer warpgroup (one thread issues TMA)
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (warp == 8 && lane == 0) {
      mbar_expect_tx(bar_b, 131072);
      for (int kc = 0; kc < 4; ++kc) {
        tma_load_2d(sbase + OFF_B1 + kc * 16384, &tmB1, bar_b, kc * 64, 128 * (int)rank);
        tma_load_2d(sbase + OFF_B2 + kc * 16384, &tmB2, bar_b, kc * 64, 128 * (int)rank);
      }
      int q = 0;
      for (int i = 0; i < nloc; ++i) {
        const int tile = cid + i * ncl;
        const int j0 = (tile % JT) * R_box, t0 = (tile / JT) * T_box;
        for (int k = 0; k < 8; ++k, ++q) {
          const int sl = q % NX;
          if (q >= NX) mbar_wait(bar_empty + 8 * sl, ((q / NX) + 1) & 1);
          mbar_expect_tx(bar_full + 8 * sl, 8192);
          tma_load_4d(sbase + OFF_X + sl * 8192, &tmX, bar_full + 8 * sl, (k >> 1) * 64, j0, k & 1, t0);
        }
      }
    }
    __syncwarp();
  } else {                                           // ---------------- consumers
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
    const int wg = warp >> 2, wi = warp & 3;
    const bool leader = (wi == 0 && lane == 0);
    const float inv_s = 1.0f / sp[0];
    const uint32_t hbuf = sbase + OFF_H;
    const uint32_t myhalf = hbuf + rank * 16384;
    const uint32_t hready = bar_hready + 8 * wg, hfree = bar_hfree + 8 * wg;
    const int r = wi * 16 + (lane >> 2), c = 2 * (lane & 3);
    const bool odd = (lane & 1) != 0;
    mbar_wait(bar_b, 0);
    int kl = 0;
    for (int i = wg; i < nloc; i += 2, ++kl) {
      const int tile = cid + i * ncl;
      const int j0 = (tile % JT) * R_box, t0 = (tile / JT) * T_box;
      // ---- G, U (X ring consumed in tile order across the two WGs)
      const bool rec = dbg != nullptr && cid == 0 && leader && kl < 16;
      unsigned long long* st_ = rec ? dbg + ((rank * 2 + wg) * 16 + kl) * 16 : nullptr;
      if (rec) st_[0] = gtimer();
      if (i >= 1) named_bar(3 + wg, 256);
      if (rec) st_[1] = gtimer();
      float ag[64], au[64];
#pragma unroll
      for (int kc = 0; kc < 4; ++kc) {
        const int q = 8 * i + 2 * kc;
        mbar_wait(bar_full + 8 * (q % NX), (q / NX) & 1);
        mbar_wait(bar_full + 8 * ((q + 1) % NX), ((q + 1) / NX) & 1);
        const uint32_t xg = sbase + OFF_X + (q % NX) * 8192, xu = sbase + OFF_X + ((q + 1) % NX) * 8192;
        wgmma_fence();
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const uint64_t db = make_desc(sbase + OFF_B1 + kc * 16384 + k * 32, 1024, 1);
          wgmma_ss_n128(ag, make_desc(xg + k * 32, 1024, 1), db, (kc | k) != 0);
          wgmma_ss_n128(au, make_desc(xu + k * 32, 1024, 1), db, (kc | k) != 0);
        }
        wgmma_commit();
        if (kc > 0) {
          wgmma_wait<1>();
          if (leader) { mbar_arrive(bar_empty + 8 * ((q - 2) % NX)); mbar_arrive(bar_empty + 8 * ((q - 1) % NX)); }
        }
      }
      if (i + 1 < nloc) named_arrive(3 + (wg ^ 1), 256);
      wgmma_wait<0>();
      fence_acc(ag); fence_acc(au);
      if (leader) { const int q = 8 * i + 6; mbar_arrive(bar_empty + 8 * (q % NX)); mbar_arrive(bar_empty + 8 * ((q + 1) % NX)); }
      if (rec) st_[2] = gtimer();
      // ---- H half -> H buffer (K-chunks 2*rank, 2*rank+1), once the other WG is done with it
      if (i >= 1) named_bar(5 + wg, 256);
      if (rec) { st_[3] = gtimer(); st_[8] = gclock(); }
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const int col = 8 * j + c, h = col >> 6, cc = col & 63;
        const uint32_t base = myhalf + h * 8192;
        if constexpr (EPI == 0) {
        st_shared_u32(base + swz<7>(r * 128 + cc * 2), pack_bf16(silu_f(ag[4 * j]) * au[4 * j], silu_f(ag[4 * j + 1]) * au[4 * j + 1]));
        st_shared_u32(base + swz<7>((r + 8) * 128 + cc * 2), pack_bf16(silu_f(ag[4 * j + 2]) * au[4 * j + 2], silu_f(ag[4 * j + 3]) * au[4 * j + 3]));
        } else {
        st_shared_u32(base + swz<7>(r * 128 + cc * 2), pack_bf16(ag[4 * j] * au[4 * j], ag[4 * j + 1] * au[4 * j + 1]));
        st_shared_u32(base + swz<7>((r + 8) * 128 + cc * 2), pack_bf16(ag[4 * j + 2] * au[4 * j + 2], ag[4 * j + 3] * au[4 * j + 3]));
        }
      }
      if (rec) { st_[9] = gtimer(); st_[10] = gclock(); }
      fence_proxy_async();
      if (rec) st_[11] = gtimer();
      named_bar(1 + wg, 128);
      if (rec) st_[12] = gtimer();
      if (leader) {
        bulk_s2dsmem(mapa_u32(myhalf, peer), myhalf, 16384, mapa_u32(hready, peer));
        mbar_expect_tx(hready, 16384);
      }
      // ---- Y half = H @ B2[:, half]
      if (rec) st_[4] = gtimer();
      mbar_wait(hready, kl & 1);
      if (rec) st_[5] = gtimer();
      float ay[64];
      wgmma_fence();
#pragma unroll
      for (int kc = 0; kc < 4; ++kc)
#pragma unroll
        for (int k = 0; k < 4; ++k)
          wgmma_ss_n128(ay, make_desc(hbuf + kc * 8192 + k * 32, 1024, 1), make_desc(sbase + OFF_B2 + kc * 16384 + k * 32, 1024, 1), (kc | k) != 0);
      wgmma_commit();
      wgmma_wait<0>();
      fence_acc(ay);
      if (leader) {
        mbar_arrive_cluster(mapa_u32(hfree, peer));   // peer may copy its next half into my H buffer
        mbar_wait(hfree, kl & 1);                     // peer finished this tile: my half's copy has landed
      }
      named_bar(1 + wg, 128);
      if (rec) { st_[6] = gtimer(); st_[13] = gclock(); }
      if (i + 1 < nloc) named_arrive(5 + (wg ^ 1), 256);   // H buffer free for the other WG
      // ---- FP8 straight to global (4-byte stores after a lane-pair exchange)
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int rr = r + 8 * half;
        const int tt = t0 + rr / R_box, jj = j0 + rr % R_box;
        if (tt < M && jj < nb) {
          uint8_t* rowp = out + (size_t)tt * n + (size_t)jj * 256 + 128 * rank;
#pragma unroll
          for (int j = 0; j < 16; j += 2) {
            uint32_t a, bb;
            if constexpr (EPI == 2) {
              a = (__float_as_uint(ay[4 * j + 2 * half]) >> 24) | ((__float_as_uint(ay[4 * j + 2 * half + 1]) >> 16) & 0xff00u);
              bb = (__float_as_uint(ay[4 * (j + 1) + 2 * half]) >> 24) | ((__float_as_uint(ay[4 * (j + 1) + 2 * half + 1]) >> 16) & 0xff00u);
            } else {
              a = pack_e4m3(ay[4 * j + 2 * half] * inv_s, ay[4 * j + 2 * half + 1] * inv_s);
              bb = pack_e4m3(ay[4 * (j + 1) + 2 * half] * inv_s, ay[4 * (j + 1) + 2 * half + 1] * inv_s);
            }
            const uint32_t y = __shfl_xor_sync(0xffffffffu, odd ? a : bb, 1);
            if (!odd) *(uint32_t*)(rowp + 8 * j + c) = a | (y << 16);
            else *(uint32_t*)(rowp + 8 * j + 8 + c - 2) = y | (bb << 16);
          }
        } else {
#pragma unroll
          for (int j = 0; j < 16; j += 2) (void)__shfl_xor_sync(0xffffffffu, 0u, 1);
        }
      }
      if (rec) { st_[7] = gtimer(); st_[14] = gclock(); }
    }
  }
  cluster_sync_all();
}

template <int EPI>
static void launch_kC(const CUtensorMap& tmX, const CUtensorMap& tmB1, const CUtensorMap& tmB2, torch::Tensor h8, torch::Tensor s,
                      int num_tiles, int JT, int R_box, int T_box, int M, int n, int grid, torch::Tensor dbg) {
  static bool attr = false;
  if (!attr) { cudaFuncSetAttribute(kC<EPI>, cudaFuncAttributeMaxDynamicSharedMemorySize, kc::SMEM); attr = true; }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(2 * grid); cfg.blockDim = dim3(384); cfg.dynamicSmemBytes = kc::SMEM;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at_[1];
  at_[0].id = cudaLaunchAttributeClusterDimension; at_[0].val.clusterDim.x = 2; at_[0].val.clusterDim.y = 1; at_[0].val.clusterDim.z = 1;
  cfg.attrs = at_; cfg.numAttrs = 1;
  cudaError_t e = cudaLaunchKernelEx(&cfg, kC<EPI>, tmX, tmB1, tmB2, (uint8_t*)h8.data_ptr(), (const float*)s.data_ptr<float>(),
                                     num_tiles, JT, R_box, T_box, M, n, dbg.numel() > 0 ? (unsigned long long*)dbg.data_ptr() : nullptr);
  TORCH_CHECK(e == cudaSuccess, "launch kC failed: ", cudaGetErrorString(e));
}

void fused_256(torch::Tensor gu, torch::Tensor h8, torch::Tensor s, torch::Tensor b1t, torch::Tensor b2t,
               int64_t R_box, int64_t T_box, int64_t grid, torch::Tensor dbg, int64_t epi) {
  const at::cuda::CUDAGuard guard(gu.device());
  const int64_t M = h8.size(0), n = h8.size(1), BK = 256, nb = n / BK;
  TORCH_CHECK(R_box * T_box == 64, "R_box * T_box must be 64");
  uint64_t xd[4] = {(uint64_t)BK, (uint64_t)nb, 2, (uint64_t)M}; uint64_t xs[3] = {(uint64_t)BK * 2, (uint64_t)n * 2, (uint64_t)n * 4};
  uint32_t xb[4] = {64, (uint32_t)R_box, 1, (uint32_t)T_box};
  CUtensorMap tmX = make_map(gu.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 4, xd, xs, xb, CU_TENSOR_MAP_SWIZZLE_128B);
  uint64_t bd[2] = {(uint64_t)BK, (uint64_t)BK}; uint64_t bs[1] = {(uint64_t)BK * 2}; uint32_t bb[2] = {64, 128};
  CUtensorMap tmB1 = make_map(b1t.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, bd, bs, bb, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tmB2 = make_map(b2t.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, bd, bs, bb, CU_TENSOR_MAP_SWIZZLE_128B);
  const int JT = (int)((nb + R_box - 1) / R_box), TT = (int)((M + T_box - 1) / T_box);
  const int num_tiles = JT * TT;
  if (grid <= 0) grid = 66;
  grid = std::min<int64_t>(grid, num_tiles);
  if (epi == 0) launch_kC<0>(tmX, tmB1, tmB2, h8, s, num_tiles, JT, (int)R_box, (int)T_box, (int)M, (int)n, (int)grid, dbg);
  else if (epi == 1) launch_kC<1>(tmX, tmB1, tmB2, h8, s, num_tiles, JT, (int)R_box, (int)T_box, (int)M, (int)n, (int)grid, dbg);
  else launch_kC<2>(tmX, tmB1, tmB2, h8, s, num_tiles, JT, (int)R_box, (int)T_box, (int)M, (int)n, (int)grid, dbg);
}
'''

KERNEL_S = r'''// ------------------------------------------------------------------ kernel S: B-stationary split GEMM (b = 512)
// CTA c keeps the 128-column slice (c % NSL) of B1^T (K1, DUAL) or B2^T (K2) resident (KB x 128 bf16), and streams the
// A operand (X gate/up, or H) of 64-row tiles in 64-wide K steps through a ring. 2 consumer WGs ping-pong on tiles (ring
// consumed in tile order: TURN barriers); epilogue (K1: silu*mul -> BF16 H, K2: FP8) staged per WG, TMA store.
template <bool DUAL, int KB, int NX>
struct CfgS {
  static constexpr int KS = KB / 64;
  static constexpr int BSL = KB * 256;                     // resident slice: KS chunks of [128 rows][64]
  static constexpr int SLOT = DUAL ? 16384 : 8192;
  static constexpr int OBYTES = DUAL ? 16384 : 8192;       // per-WG staging: [64 x 128] bf16 / fp8
  static constexpr int OFF_X = BSL, OFF_O = OFF_X + NX * SLOT, OFF_BAR = OFF_O + 2 * OBYTES;
  static constexpr int SMEM = OFF_BAR + 256 + 1024;
};

template <bool DUAL, int KB, int NX>
__global__ void __launch_bounds__(384, 1)
kS(const __grid_constant__ CUtensorMap tmA, const __grid_constant__ CUtensorMap tmB, const __grid_constant__ CUtensorMap tmO,
   const float* __restrict__ sp, int num_rt, int JT, int R_box, int T_box) {
  using C = CfgS<DUAL, KB, NX>;
  constexpr int NSL = KB / 128;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  const uint32_t sbase = smem_u32(smem);
  const uint32_t bar_full = sbase + C::OFF_BAR, bar_empty = bar_full + 8 * NX, bar_b = bar_empty + 8 * NX;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int slice = blockIdx.x % NSL, grp = blockIdx.x / NSL, ngrp = gridDim.x / NSL;
  int nloc = 0;
  for (int t = grp; t < num_rt; t += ngrp) ++nloc;

  if (tid == 0) {
    for (int q = 0; q < NX; ++q) { mbar_init(bar_full + 8 * q, 1); mbar_init(bar_empty + 8 * q, 1); }
    mbar_init(bar_b, 1);
    fence_barrier_init();
  }
  __syncthreads();

  if (warp >= 8) {                                   // ---------------- producer warpgroup
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (warp == 8 && lane == 0) {
      mbar_expect_tx(bar_b, C::BSL);
      for (int kc = 0; kc < C::KS; ++kc) tma_load_2d(sbase + kc * 16384, &tmB, bar_b, kc * 64, slice * 128);
      int q = 0;
      for (int i = 0; i < nloc; ++i) {
        const int rt = grp + i * ngrp;
        const int j0 = (rt % JT) * R_box, t0 = (rt / JT) * T_box;
        for (int kc = 0; kc < C::KS; ++kc, ++q) {
          const int sl = q % NX;
          if (q >= NX) mbar_wait(bar_empty + 8 * sl, ((q / NX) + 1) & 1);
          const uint32_t fb = bar_full + 8 * sl, dst = sbase + C::OFF_X + sl * C::SLOT;
          mbar_expect_tx(fb, C::SLOT);
          if constexpr (DUAL) {
            tma_load_4d(dst, &tmA, fb, kc * 64, j0, 0, t0);
            tma_load_4d(dst + 8192, &tmA, fb, kc * 64, j0, 1, t0);
          } else {
            tma_load_3d(dst, &tmA, fb, kc * 64, j0, t0);
          }
        }
      }
    }
    __syncwarp();
  } else {                                           // ---------------- consumers (ping-pong)
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
    const int wg = warp >> 2, wi = warp & 3;
    const bool leader = (wi == 0 && lane == 0);
    const float inv_s = 1.0f / sp[0];
    const uint32_t ost = sbase + C::OFF_O + wg * C::OBYTES;
    const int r = wi * 16 + (lane >> 2), c = 2 * (lane & 3);
    mbar_wait(bar_b, 0);
    for (int i = wg; i < nloc; i += 2) {
      const int rt = grp + i * ngrp;
      const int j0 = (rt % JT) * R_box, t0 = (rt / JT) * T_box;
      if (i >= 1) named_bar(3 + wg, 256);
      float a0[64];
      float a1[DUAL ? 64 : 1];
      int q = i * C::KS;
      for (int kc = 0; kc < C::KS; ++kc, ++q) {
        const int sl = q % NX;
        mbar_wait(bar_full + 8 * sl, (q / NX) & 1);
        const uint32_t xa = sbase + C::OFF_X + sl * C::SLOT;
        wgmma_fence();
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const uint64_t db = make_desc(sbase + kc * 16384 + k * 32, 1024, 1);
          wgmma_ss_n128(a0, make_desc(xa + k * 32, 1024, 1), db, (kc | k) != 0);
          if constexpr (DUAL) wgmma_ss_n128(a1, make_desc(xa + 8192 + k * 32, 1024, 1), db, (kc | k) != 0);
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
      if (leader) bulk_wait_read<0>();
      named_bar(1 + wg, 128);
      if constexpr (DUAL) {
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          const int col = 8 * j + c, h = col >> 6, cc = col & 63;
          const uint32_t base = ost + h * 8192;
          st_shared_u32(base + swz<7>(r * 128 + cc * 2), pack_bf16(silu_f(a0[4 * j]) * a1[4 * j], silu_f(a0[4 * j + 1]) * a1[4 * j + 1]));
          st_shared_u32(base + swz<7>((r + 8) * 128 + cc * 2), pack_bf16(silu_f(a0[4 * j + 2]) * a1[4 * j + 2], silu_f(a0[4 * j + 3]) * a1[4 * j + 3]));
        }
      } else {
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          st_shared_u16(ost + swz<7>(r * 128 + 8 * j + c), pack_e4m3(a0[4 * j] * inv_s, a0[4 * j + 1] * inv_s));
          st_shared_u16(ost + swz<7>((r + 8) * 128 + 8 * j + c), pack_e4m3(a0[4 * j + 2] * inv_s, a0[4 * j + 3] * inv_s));
        }
      }
      fence_proxy_async();
      named_bar(1 + wg, 128);
      if (leader) {
        if constexpr (DUAL) {
          tma_store_3d(&tmO, ost, slice * 128, j0, t0);
          tma_store_3d(&tmO, ost + 8192, slice * 128 + 64, j0, t0);
        } else {
          tma_store_3d(&tmO, ost, slice * 128, j0, t0);
        }
        bulk_commit();
      }
    }
    if (leader) bulk_wait<0>();
  }
}

template <bool DUAL, int KB, int NX>
static void run_S(torch::Tensor a, torch::Tensor bt, torch::Tensor out, torch::Tensor s, int64_t M, int64_t n, int R_box, int T_box) {
  using C = CfgS<DUAL, KB, NX>;
  const int64_t nb = n / KB;
  TORCH_CHECK(R_box * T_box == 64, "R_box * T_box must be 64");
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
    uint64_t d[2] = {(uint64_t)KB, (uint64_t)KB}; uint64_t st[1] = {(uint64_t)KB * 2}; uint32_t bx[2] = {64, 128};
    tmB = make_map(bt.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, d, st, bx, CU_TENSOR_MAP_SWIZZLE_128B);
  }
  const int JT = (int)((nb + R_box - 1) / R_box), TT = (int)((M + T_box - 1) / T_box);
  const int num_rt = JT * TT;
  constexpr int NSL = KB / 128;
  int ngrp = std::max(1, std::min(132 / NSL, num_rt));
  auto kern = kS<DUAL, KB, NX>;
  static bool attr = false;
  if (!attr) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM); attr = true; }
  kern<<<ngrp * NSL, 384, C::SMEM, at::cuda::getCurrentCUDAStream()>>>(tmA, tmB, tmO, s.data_ptr<float>(), num_rt, JT, R_box, T_box);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void slice_k1(torch::Tensor gu, torch::Tensor b1t, torch::Tensor hbuf, torch::Tensor s, int64_t M, int64_t n, int64_t b,
              int64_t R_box, int64_t T_box) {
  const at::cuda::CUDAGuard guard(gu.device());
  if (b == 512) { run_S<true, 512, 4>(gu, b1t, hbuf, s, M, n, (int)R_box, (int)T_box); return; }
  if (b == 256) { run_S<true, 256, 8>(gu, b1t, hbuf, s, M, n, (int)R_box, (int)T_box); return; }
  TORCH_CHECK(false, "slice_k1: unsupported b");
}
void slice_k2(torch::Tensor hbuf, torch::Tensor b2t, torch::Tensor h8, torch::Tensor s, int64_t M, int64_t n, int64_t b,
              int64_t R_box, int64_t T_box) {
  const at::cuda::CUDAGuard guard(hbuf.device());
  if (b == 512) { run_S<false, 512, 10>(hbuf, b2t, h8, s, M, n, (int)R_box, (int)T_box); return; }
  if (b == 256) { run_S<false, 256, 16>(hbuf, b2t, h8, s, M, n, (int)R_box, (int)T_box); return; }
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
static void check_io(torch::Tensor gu, torch::Tensor h8, torch::Tensor s, int64_t b) {
  TORCH_CHECK(gu.is_cuda() && h8.is_cuda() && s.is_cuda(), "tensors must be on the GPU");
  TORCH_CHECK(gu.dim() == 2 && h8.dim() == 2 && gu.size(0) == h8.size(0) && gu.size(1) == 2 * h8.size(1), "gu must be M x 2n, h8 M x n");
  TORCH_CHECK(gu.is_contiguous() && h8.is_contiguous(), "gu and h8 must be contiguous");
  TORCH_CHECK(gu.scalar_type() == at::kBFloat16 && h8.element_size() == 1 && s.scalar_type() == at::kFloat && s.numel() >= 1, "dtypes");
  TORCH_CHECK(h8.size(1) % b == 0 && b % 16 == 0, "b must divide n");
  TORCH_CHECK(((uintptr_t)gu.data_ptr() % 16) == 0 && ((uintptr_t)h8.data_ptr() % 16) == 0, "16-byte alignment");
}

// ------------------------------------------------------------------ kernel D: decode path (small M), b >= 256
// mma.sync m16n8k16 (bf16 -> fp32). CTA (slice, row block): 16 output columns x 16*MR rows; 8 warps split K = b,
// partial sums reduced through smem. DUAL (K1): H = silu(Xg @ B1) * (Xu @ B1) -> BF16 scratch; !DUAL (K2): Y = H @ B2
// -> FP8. B fragments pre-arranged on the host: Bf[((kk * b/8 + nn) * 32 + lane)] = {B[k][n], B[k+1][n] | B[k+8][n], B[k+9][n]}
// with n = 8 nn + lane/4, k = 16 kk + 2 (lane%4).
__device__ __forceinline__ void mma16816(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int MR, bool DUAL, bool CHK>
__global__ void __launch_bounds__(256)
kD(const __nv_bfloat16* __restrict__ A, const uint2* __restrict__ Bf, uint8_t* __restrict__ out, const float* __restrict__ sp,
   int R, int nb, int n, int b, long ldA, long lim_a, long lim_b, long lim_o, int* err) {
  constexpr int NA = DUAL ? 2 : 1;
  constexpr int NP = MR * 2 * 2;                   // value pairs per lane per accumulator set: [mi][ni][half]
  extern __shared__ __align__(16) float red[];     // [8 warps][32 lanes][NP][NA][2]
  const int slice = blockIdx.x, rb = blockIdx.y;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, q = lane & 3, r4 = lane >> 2;
  const int nn8 = b / 8;
  const int kw = b / 8, kk0 = warp * kw / 16, kk1 = (warp + 1) * kw / 16;
  const uint32_t* Aw = (const uint32_t*)A;
  float acc[NA][MR][2][4];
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
  const float inv_s = DUAL ? 1.f : 1.0f / sp[0];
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
    if constexpr (DUAL) st_u32<CHK>(out, 2 * e, lim_o, pack_bf16(silu_f(v[0][0]) * v[1][0], silu_f(v[0][1]) * v[1][1]), err);
    else st_u16<CHK>(out, e, lim_o, pack_e4m3(v[0][0] * inv_s, v[0][1] * inv_s), err);
  }
}

template <int MR, bool DUAL, bool CHK>
static void run_D(torch::Tensor a, torch::Tensor bf, torch::Tensor out, torch::Tensor s, int64_t M, int64_t n, int64_t b, torch::Tensor err) {
  const int64_t nb = n / b, R = M * nb;
  constexpr int NA = DUAL ? 2 : 1;
  const int smem = 8 * 32 * (MR * 4) * NA * 2 * 4;
  auto kern = kD<MR, DUAL, CHK>;
  static bool attr = false;
  if (!attr) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536); attr = true; }
  dim3 grid((unsigned)(b / 16), (unsigned)((R + 16 * MR - 1) / (16 * MR)));
  const long lim_a = DUAL ? M * n : M * n / 2;                  // words of the A operand (gu: M x 2n bf16; H: M x n bf16)
  const long lim_b = b * b / 4, lim_o = DUAL ? M * n * 2 : M * n;
  kern<<<grid, 256, smem, at::cuda::getCurrentCUDAStream()>>>((const __nv_bfloat16*)a.data_ptr(), (const uint2*)bf.data_ptr(),
      (uint8_t*)out.data_ptr(), s.data_ptr<float>(), (int)R, (int)nb, (int)n, (int)b, DUAL ? 2 * n : n, lim_a, lim_b, lim_o,
      err.numel() > 0 ? err.data_ptr<int>() : nullptr);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void decode_k1(torch::Tensor gu, torch::Tensor b1f, torch::Tensor hbuf, torch::Tensor s, int64_t M, int64_t n, int64_t b, int64_t mr,
               int64_t chk, torch::Tensor err) {
  const at::cuda::CUDAGuard guard(gu.device());
  TORCH_CHECK(gu.is_contiguous() && hbuf.is_contiguous() && b1f.is_contiguous(), "contiguous tensors required");
  TORCH_CHECK(gu.size(0) == M && gu.size(1) == 2 * n && hbuf.size(0) == M && hbuf.size(1) == n && hbuf.scalar_type() == at::kBFloat16, "shapes");
  TORCH_CHECK(b1f.numel() * b1f.element_size() == b * b * 2 && n % b == 0 && b >= 128, "B fragments / b");
  TORCH_CHECK(!chk || (err.numel() >= 1 && err.scalar_type() == at::kInt), "err flag");
#define D1(MR_) { if (chk) run_D<MR_, true, true>(gu, b1f, hbuf, s, M, n, b, err); else run_D<MR_, true, false>(gu, b1f, hbuf, s, M, n, b, err); }
  if (mr == 1) D1(1) else if (mr == 2) D1(2) else D1(4)
}
void decode_k2(torch::Tensor hbuf, torch::Tensor b2f, torch::Tensor h8, torch::Tensor s, int64_t M, int64_t n, int64_t b, int64_t mr,
               int64_t chk, torch::Tensor err) {
  const at::cuda::CUDAGuard guard(hbuf.device());
  TORCH_CHECK(hbuf.is_contiguous() && h8.is_contiguous() && b2f.is_contiguous(), "contiguous tensors required");
  TORCH_CHECK(hbuf.size(0) == M && hbuf.size(1) == n && h8.size(0) == M && h8.size(1) == n && h8.element_size() == 1, "shapes");
  TORCH_CHECK(b2f.numel() * b2f.element_size() == b * b * 2 && n % b == 0 && b >= 128, "B fragments / b");
  TORCH_CHECK(!chk || (err.numel() >= 1 && err.scalar_type() == at::kInt), "err flag");
#define D2(MR_) { if (chk) run_D<MR_, false, true>(hbuf, b2f, h8, s, M, n, b, err); else run_D<MR_, false, false>(hbuf, b2f, h8, s, M, n, b, err); }
  if (mr == 1) D2(1) else if (mr == 2) D2(2) else D2(4)
}
'''

KERNEL_G3 = r'''// ------------------------------------------------------------------ kernel G3: persistent GEMM with NCW consumer warpgroups
// Tiles of 64*NCW rows x BN columns, K steps of 64 (TMA ring of STAGES). Each consumer warpgroup owns 64 rows and is
// decoupled from the others (a stage is refilled once all NCW warpgroups released it); epilogue stores go straight to
// global memory. DUAL (K1): H = silu(Xg @ B1) * (Xu @ B1) -> BF16; !DUAL (K2): Y = H @ B2 -> FP8.
template <bool DUAL, int NCW, int BN, int STAGES>
struct CfgG3 {
  static constexpr int BM = 64 * NCW;
  static constexpr int A_BYTES = BM * 128;
  static constexpr int NA = DUAL ? 2 : 1;
  static constexpr int B_BYTES = BN * 128;
  static constexpr int STAGE = NA * A_BYTES + B_BYTES;
  static constexpr int OFF_BAR = STAGES * STAGE;
  static constexpr int SMEM = OFF_BAR + 256 + 1024;
  static_assert(DUAL ? BN == 128 : BN == 256, "K1: 128 columns (G, U), K2: 256 columns (two n128 halves)");
};

template <bool DUAL, int NCW, int BN, int STAGES>
__global__ void __launch_bounds__(128 * (NCW + 1), 1)
kG3(const __grid_constant__ CUtensorMap tmA, const __grid_constant__ CUtensorMap tmB, void* __restrict__ outp,
    const float* __restrict__ sp, int num_ctiles, int JT, int R_box, int T_box, int KS, int NT, int M, int n, int b) {
  using C = CfgG3<DUAL, NCW, BN, STAGES>;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  const uint32_t sbase = smem_u32(smem);
  const uint32_t bar_full = sbase + C::OFF_BAR, bar_empty = bar_full + 8 * STAGES;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int nb = n / b;

  if (tid == 0) {
    for (int s = 0; s < STAGES; ++s) { mbar_init(bar_full + 8 * s, 1); mbar_init(bar_empty + 8 * s, NCW); }
    fence_barrier_init();
  }
  __syncthreads();

  if (warp >= 4 * NCW) {                             // ---------------- producer warpgroup
    if constexpr (NCW == 3) asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    else asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (warp == 4 * NCW && lane == 0) {
      int g = 0;
      for (int tau = blockIdx.x; tau < num_ctiles; tau += gridDim.x) {
        const int rt = tau / NT, nt = tau % NT;
        const int j0 = (rt % JT) * R_box, t0 = (rt / JT) * T_box, n0 = nt * BN;
        for (int ks = 0; ks < KS; ++ks, ++g) {
          const int s = g % STAGES;
          if (g >= STAGES) mbar_wait(bar_empty + 8 * s, ((g / STAGES) + 1) & 1);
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
    __syncwarp();
  } else {                                           // ---------------- consumer warpgroups
    if constexpr (NCW == 3) asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n" ::: "memory");
    else asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
    const int wg = warp >> 2, wi = warp & 3;
    const float inv_s = DUAL ? 1.f : 1.0f / sp[0];
    const int r = wg * 64 + wi * 16 + (lane >> 2), c = 2 * (lane & 3);
    const bool odd = (lane & 1) != 0;
    int g = 0;
    for (int tau = blockIdx.x; tau < num_ctiles; tau += gridDim.x) {
      const int rt = tau / NT, nt = tau % NT;
      const int j0 = (rt % JT) * R_box, t0 = (rt / JT) * T_box, n0 = nt * BN;
      float acc0[64], acc1[64];                      // K1: G, U; K2: Y columns 0-127, 128-255 (n128 wgmmas)
      for (int ks = 0; ks < KS; ++ks, ++g) {
        const int s = g % STAGES;
        mbar_wait(bar_full + 8 * s, (g / STAGES) & 1);
        const uint32_t st = sbase + s * C::STAGE;
        wgmma_fence();
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const uint32_t a = st + wg * 8192 + k * 32;
          const uint32_t bb = st + C::NA * C::A_BYTES + k * 32;
          if constexpr (DUAL) {
            const uint64_t db = make_desc(bb, 1024, 1);
            wgmma_ss_n128(acc0, make_desc(a, 1024, 1), db, (ks | k) != 0);
            wgmma_ss_n128(acc1, make_desc(a + C::A_BYTES, 1024, 1), db, (ks | k) != 0);
          } else {
            const uint64_t da = make_desc(a, 1024, 1);
            wgmma_ss_n128(acc0, da, make_desc(bb, 1024, 1), (ks | k) != 0);
            wgmma_ss_n128(acc1, da, make_desc(bb + 16384, 1024, 1), (ks | k) != 0);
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
      fence_acc(acc1);
      if (wi == 0 && lane == 0) mbar_arrive(bar_empty + 8 * ((g - 1) % STAGES));
      // ---- epilogue straight to global memory
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int rr = r + 8 * hh;
        const int tt = t0 + rr / R_box, jj = j0 + rr % R_box;
        const bool valid = tt < M && jj < nb;
        const long rowoff = valid ? (long)tt * n + (long)jj * b + n0 : 0;
        if constexpr (DUAL) {
          uint32_t* rowp = (uint32_t*)((__nv_bfloat16*)outp + rowoff);
#pragma unroll
          for (int j = 0; j < BN / 8; ++j) {
            const uint32_t v = pack_bf16(silu_f(acc0[4 * j + 2 * hh]) * acc1[4 * j + 2 * hh],
                                         silu_f(acc0[4 * j + 2 * hh + 1]) * acc1[4 * j + 2 * hh + 1]);
            if (valid) rowp[(8 * j + c) / 2] = v;
          }
        } else {
#pragma unroll
          for (int half = 0; half < 2; ++half) {
            const float* acc = half ? acc1 : acc0;
            uint8_t* rowp = (uint8_t*)outp + rowoff + 128 * half;
#pragma unroll
            for (int j = 0; j < 16; j += 2) {
              const uint32_t a = pack_e4m3(acc[4 * j + 2 * hh] * inv_s, acc[4 * j + 2 * hh + 1] * inv_s);
              const uint32_t bb = pack_e4m3(acc[4 * (j + 1) + 2 * hh] * inv_s, acc[4 * (j + 1) + 2 * hh + 1] * inv_s);
              const uint32_t y = __shfl_xor_sync(0xffffffffu, odd ? a : bb, 1);
              if (valid) {
                if (!odd) *(uint32_t*)(rowp + 8 * j + c) = a | (y << 16);
                else *(uint32_t*)(rowp + 8 * j + 8 + c - 2) = y | (bb << 16);
              }
            }
          }
        }
      }
    }
  }
}

template <bool DUAL, int NCW, int BN, int STAGES>
static void run_G3(torch::Tensor a, torch::Tensor bt, torch::Tensor out, torch::Tensor s, int64_t M, int64_t n, int BK,
                   int R_box, int T_box, int grid) {
  using C = CfgG3<DUAL, NCW, BN, STAGES>;
  const int64_t nb = n / BK;
  TORCH_CHECK(R_box * T_box == C::BM, "R_box * T_box must equal the tile rows");
  CUtensorMap tmA, tmB;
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
    uint64_t d[2] = {(uint64_t)BK, (uint64_t)BK}; uint64_t st[1] = {(uint64_t)BK * 2}; uint32_t bx[2] = {64, (uint32_t)BN};
    tmB = make_map(bt.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, d, st, bx, CU_TENSOR_MAP_SWIZZLE_128B);
  }
  const int JT = (int)((nb + R_box - 1) / R_box), TT = (int)((M + T_box - 1) / T_box);
  const int RT = JT * TT, NT = BK / BN, KS = BK / 64;
  const int num_ctiles = RT * NT;
  auto kern = kG3<DUAL, NCW, BN, STAGES>;
  static bool attr = false;
  if (!attr) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM); attr = true; }
  if (grid <= 0) grid = 132;
  grid = std::min(grid, num_ctiles);
  kern<<<grid, 128 * (NCW + 1), C::SMEM, at::cuda::getCurrentCUDAStream()>>>(tmA, tmB, out.data_ptr(), s.data_ptr<float>(),
      num_ctiles, JT, R_box, T_box, KS, NT, (int)M, (int)n, BK);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gemm3_k1(torch::Tensor gu, torch::Tensor b1t, torch::Tensor hbuf, torch::Tensor s, int64_t M, int64_t n, int64_t b,
              int64_t ncw, int64_t R_box, int64_t T_box) {
  const at::cuda::CUDAGuard guard(gu.device());
  if (ncw == 3) run_G3<true, 3, 128, 3>(gu, b1t, hbuf, s, M, n, (int)b, (int)R_box, (int)T_box, 0);
  else run_G3<true, 2, 128, 4>(gu, b1t, hbuf, s, M, n, (int)b, (int)R_box, (int)T_box, 0);
}
void gemm3_k2(torch::Tensor hbuf, torch::Tensor b2t, torch::Tensor h8, torch::Tensor s, int64_t M, int64_t n, int64_t b,
              int64_t ncw, int64_t R_box, int64_t T_box) {
  const at::cuda::CUDAGuard guard(hbuf.device());
  if (ncw == 3) run_G3<false, 3, 256, 4>(hbuf, b2t, h8, s, M, n, (int)b, (int)R_box, (int)T_box, 0);
  else run_G3<false, 2, 256, 4>(hbuf, b2t, h8, s, M, n, (int)b, (int)R_box, (int)T_box, 0);
}
'''

KERNEL_E = r'''// ------------------------------------------------------------------ kernel E: register-resident decode path, b <= 64
// One warp = 16 rows x all b columns, no shared memory: X fragments and pre-arranged B1/B2 fragments come straight from
// global memory (L2/L1), G and U by mma.sync, H = silu(G) * U repacked in registers as the A fragments of Y = H @ B2,
// FP8 stored from registers.
template <int BK>
__global__ void __launch_bounds__(128)
kE(const __nv_bfloat16* __restrict__ gu, const uint2* __restrict__ B1f, const uint2* __restrict__ B2f, uint8_t* __restrict__ out,
   const float* __restrict__ sp, int R, int nb, int n) {
  constexpr int NN = BK / 8, KK = BK / 16;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, q = lane & 3, r4 = lane >> 2;
  const int row0 = (blockIdx.x * 4 + warp) * 16;
  if (row0 >= R) return;
  const uint32_t* pg[2];
  bool ok[2];
  long rowo[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int rho = row0 + r4 + 8 * h;
    ok[h] = rho < R;
    const int t = ok[h] ? rho / nb : 0, j = ok[h] ? rho - t * nb : 0;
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
  const float inv_s = 1.0f / __ldg(sp);
  const bool odd = (lane & 1) != 0;
  const int c = 2 * q;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    uint8_t* rowp = out + rowo[h];
#pragma unroll
    for (int nn = 0; nn < NN; nn += 2) {
      const uint32_t a = pack_e4m3(ay[nn][2 * h] * inv_s, ay[nn][2 * h + 1] * inv_s);
      const uint32_t bb = pack_e4m3(ay[nn + 1][2 * h] * inv_s, ay[nn + 1][2 * h + 1] * inv_s);
      const uint32_t y = __shfl_xor_sync(0xffffffffu, odd ? a : bb, 1);
      if (ok[h]) {
        if (!odd) *(uint32_t*)(rowp + 8 * nn + c) = a | (y << 16);
        else *(uint32_t*)(rowp + 8 * nn + 8 + c - 2) = y | (bb << 16);
      }
    }
  }
}

// b = 128: two warps per 16-row tile (column halves); the H halves are exchanged through shared memory
__global__ void __launch_bounds__(128)
kE128(const __nv_bfloat16* __restrict__ gu, const uint2* __restrict__ B1f, const uint2* __restrict__ B2f, uint8_t* __restrict__ out,
      const float* __restrict__ sp, int R, int nb, int n) {
  constexpr int BK = 128, NN = 16, KK = 8, NH = 8;
  __shared__ uint32_t hs[2][16][68];                 // [row tile][row][64 words of bf16x2 + 4 pad]
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, q = lane & 3, r4 = lane >> 2;
  const int rt = warp >> 1, half = warp & 1;
  const int row0 = (blockIdx.x * 2 + rt) * 16;
  const uint32_t* pg[2];
  bool ok[2];
  long rowo[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int rho = row0 + r4 + 8 * h;
    ok[h] = rho < R;
    const int t = ok[h] ? rho / nb : 0, j = ok[h] ? rho - t * nb : 0;
    pg[h] = (const uint32_t*)(gu + (long)t * 2 * n + (long)j * BK) + q;
    rowo[h] = (long)t * n + (long)j * BK + 64 * half;
  }
  const int uo = n / 2;
  float ag[NH][4], au[NH][4];
#pragma unroll
  for (int i = 0; i < NH; ++i)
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
    for (int i = 0; i < NH; ++i) {
      const uint2 bf = __ldg(B1f + (kk * NN + half * NH + i) * 32 + lane);
      mma16816(ag[i], xg[0], xg[1], xg[2], xg[3], bf.x, bf.y);
      mma16816(au[i], xu[0], xu[1], xu[2], xu[3], bf.x, bf.y);
    }
  }
#pragma unroll
  for (int i = 0; i < NH; ++i) {
    hs[rt][r4][32 * half + 4 * i + q] = pack_bf16(silu_f(ag[i][0]) * au[i][0], silu_f(ag[i][1]) * au[i][1]);
    hs[rt][r4 + 8][32 * half + 4 * i + q] = pack_bf16(silu_f(ag[i][2]) * au[i][2], silu_f(ag[i][3]) * au[i][3]);
  }
  __syncthreads();
  float ay[NH][4];
#pragma unroll
  for (int i = 0; i < NH; ++i)
#pragma unroll
    for (int e = 0; e < 4; ++e) ay[i][e] = 0.f;
#pragma unroll
  for (int kk = 0; kk < KK; ++kk) {
    const uint32_t a0 = hs[rt][r4][8 * kk + q], a1 = hs[rt][r4 + 8][8 * kk + q];
    const uint32_t a2 = hs[rt][r4][8 * kk + 4 + q], a3 = hs[rt][r4 + 8][8 * kk + 4 + q];
#pragma unroll
    for (int i = 0; i < NH; ++i) {
      const uint2 bf = __ldg(B2f + (kk * NN + half * NH + i) * 32 + lane);
      mma16816(ay[i], a0, a1, a2, a3, bf.x, bf.y);
    }
  }
  const float inv_s = 1.0f / __ldg(sp);
  const bool odd = (lane & 1) != 0;
  const int c = 2 * q;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    uint8_t* rowp = out + rowo[h];
#pragma unroll
    for (int i = 0; i < NH; i += 2) {
      const uint32_t a = pack_e4m3(ay[i][2 * h] * inv_s, ay[i][2 * h + 1] * inv_s);
      const uint32_t bb = pack_e4m3(ay[i + 1][2 * h] * inv_s, ay[i + 1][2 * h + 1] * inv_s);
      const uint32_t y = __shfl_xor_sync(0xffffffffu, odd ? a : bb, 1);
      if (ok[h]) {
        if (!odd) *(uint32_t*)(rowp + 8 * i + c) = a | (y << 16);
        else *(uint32_t*)(rowp + 8 * i + 8 + c - 2) = y | (bb << 16);
      }
    }
  }
}

void decode_small(torch::Tensor gu, torch::Tensor b1f, torch::Tensor b2f, torch::Tensor h8, torch::Tensor s, int64_t b) {
  const at::cuda::CUDAGuard guard(gu.device());
  const int64_t M = h8.size(0), n = h8.size(1), nb = n / b, R = M * nb;
  const int grid = (int)((R + 63) / 64);
  auto st = at::cuda::getCurrentCUDAStream();
  if (b == 32) kE<32><<<grid, 128, 0, st>>>((const __nv_bfloat16*)gu.data_ptr(), (const uint2*)b1f.data_ptr(), (const uint2*)b2f.data_ptr(),
                                            (uint8_t*)h8.data_ptr(), s.data_ptr<float>(), (int)R, (int)nb, (int)n);
  else if (b == 64) kE<64><<<grid, 128, 0, st>>>((const __nv_bfloat16*)gu.data_ptr(), (const uint2*)b1f.data_ptr(), (const uint2*)b2f.data_ptr(),
                                                 (uint8_t*)h8.data_ptr(), s.data_ptr<float>(), (int)R, (int)nb, (int)n);
  else if (b == 128) kE128<<<(int)((R + 31) / 32), 128, 0, st>>>((const __nv_bfloat16*)gu.data_ptr(), (const uint2*)b1f.data_ptr(),
                                                               (const uint2*)b2f.data_ptr(), (uint8_t*)h8.data_ptr(), s.data_ptr<float>(),
                                                               (int)R, (int)nb, (int)n);
  else TORCH_CHECK(false, "decode_small: b must be 32, 64 or 128");
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
'''

KERNEL_C3 = r'''// ------------------------------------------------------------------ kernel C3: b = 256 fused, 2-CTA cluster, 3 consumer WGs
// As kernel C (CTA rank c owns columns [128c, 128c+128), B1/B2 halves resident), with three consumer warpgroups taking
// tiles in turn: the X ring (TURN barriers) and the single H buffer (HB barriers) are handed on cyclically. SiLU is
// computed into registers before the H buffer is acquired; Y = H_own @ B2 (A from registers) starts while the peer's
// half is still in flight, then + H_peer @ B2 (A from smem). Cross-CTA: hready (peer's half landed) and pfree (peer
// finished its Y of the tile, i.e. my previous copy has landed and its buffer is free), one phase per tile.
namespace kc3 {
constexpr int OFF_B1 = 0, OFF_B2 = 65536, OFF_H = 131072, OFF_X = 163840, NX = 8, OFF_BAR = OFF_X + NX * 8192;
constexpr int SMEM = OFF_BAR + 256 + 1024;
}
__global__ void __launch_bounds__(512, 1)
kC3(const __grid_constant__ CUtensorMap tmX, const __grid_constant__ CUtensorMap tmB1, const __grid_constant__ CUtensorMap tmB2,
    uint8_t* __restrict__ out, const float* __restrict__ sp, int num_tiles, int JT, int R_box, int T_box, int M, int n) {
  using namespace kc3;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  const uint32_t sbase = smem_u32(smem);
  const uint32_t bar_full = sbase + OFF_BAR, bar_empty = bar_full + 8 * NX, bar_b = bar_empty + 8 * NX;
  const uint32_t hready = bar_b + 8, pfree = bar_b + 16;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint32_t rank = cluster_rank(), peer = rank ^ 1;
  const int ncl = gridDim.x / 2, cid = blockIdx.x / 2;
  const int nb = n / 256;
  int nloc = 0;
  for (int t = cid; t < num_tiles; t += ncl) ++nloc;

  if (tid == 0) {
    for (int q = 0; q < NX; ++q) { mbar_init(bar_full + 8 * q, 1); mbar_init(bar_empty + 8 * q, 1); }
    mbar_init(bar_b, 1); mbar_init(hready, 1); mbar_init(pfree, 1);
    fence_barrier_init();
  }
  cluster_sync_all();

  if (warp >= 12) {                                  // ---------------- producer warpgroup
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    if (warp == 12 && lane == 0) {
      mbar_expect_tx(bar_b, 131072);
      for (int kc = 0; kc < 4; ++kc) {
        tma_load_2d(sbase + OFF_B1 + kc * 16384, &tmB1, bar_b, kc * 64, 128 * (int)rank);
        tma_load_2d(sbase + OFF_B2 + kc * 16384, &tmB2, bar_b, kc * 64, 128 * (int)rank);
      }
      int q = 0;
      for (int i = 0; i < nloc; ++i) {
        const int tile = cid + i * ncl;
        const int j0 = (tile % JT) * R_box, t0 = (tile / JT) * T_box;
        for (int k = 0; k < 8; ++k, ++q) {
          const int sl = q % NX;
          if (q >= NX) mbar_wait(bar_empty + 8 * sl, ((q / NX) + 1) & 1);
          mbar_expect_tx(bar_full + 8 * sl, 8192);
          tma_load_4d(sbase + OFF_X + sl * 8192, &tmX, bar_full + 8 * sl, (k >> 1) * 64, j0, k & 1, t0);
        }
      }
    }
    __syncwarp();
  } else {                                           // ---------------- consumers (3 warpgroups, tiles in turn)
    asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n" ::: "memory");
    const int wg = warp >> 2, wi = warp & 3, nxt = (wg + 1) % 3;
    const bool leader = (wi == 0 && lane == 0);
    const float inv_s = 1.0f / sp[0];
    const uint32_t hbuf = sbase + OFF_H;
    const uint32_t myhalf = hbuf + rank * 16384;
    const int r = wi * 16 + (lane >> 2), c = 2 * (lane & 3);
    const bool odd = (lane & 1) != 0;
    mbar_wait(bar_b, 0);
    for (int i = wg; i < nloc; i += 3) {
      const int tile = cid + i * ncl;
      const int j0 = (tile % JT) * R_box, t0 = (tile / JT) * T_box;
      // ---- G, U (X ring consumed in tile order)
      if (i >= 1) named_bar(4 + wg, 256);
      float ag[64], au[64];
#pragma unroll
      for (int kc = 0; kc < 4; ++kc) {
        const int q = 8 * i + 2 * kc;
        mbar_wait(bar_full + 8 * (q % NX), (q / NX) & 1);
        mbar_wait(bar_full + 8 * ((q + 1) % NX), ((q + 1) / NX) & 1);
        const uint32_t xg = sbase + OFF_X + (q % NX) * 8192, xu = sbase + OFF_X + ((q + 1) % NX) * 8192;
        wgmma_fence();
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const uint64_t db = make_desc(sbase + OFF_B1 + kc * 16384 + k * 32, 1024, 1);
          wgmma_ss_n128(ag, make_desc(xg + k * 32, 1024, 1), db, (kc | k) != 0);
          wgmma_ss_n128(au, make_desc(xu + k * 32, 1024, 1), db, (kc | k) != 0);
        }
        wgmma_commit();
        if (kc > 0) {
          wgmma_wait<1>();
          if (leader) { mbar_arrive(bar_empty + 8 * ((q - 2) % NX)); mbar_arrive(bar_empty + 8 * ((q - 1) % NX)); }
        }
      }
      if (i + 1 < nloc) named_arrive(4 + nxt, 256);
      wgmma_wait<0>();
      fence_acc(ag); fence_acc(au);
      if (leader) { const int q = 8 * i + 6; mbar_arrive(bar_empty + 8 * (q % NX)); mbar_arrive(bar_empty + 8 * ((q + 1) % NX)); }
      // ---- H own half in registers (A-fragment order of the K = own 128 columns)
      uint32_t hf[32];
#pragma unroll
      for (int p = 0; p < 32; ++p) hf[p] = pack_bf16(silu_f(ag[2 * p]) * au[2 * p], silu_f(ag[2 * p + 1]) * au[2 * p + 1]);
      // ---- acquire the H buffer (previous tile's WG: its Y done and pfree of the previous tile observed)
      if (i >= 1) named_bar(7 + wg, 256);
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const int col = 8 * j + c, h = col >> 6, cc = col & 63;
        const uint32_t base = myhalf + h * 8192;
        st_shared_u32(base + swz<7>(r * 128 + cc * 2), hf[2 * j]);
        st_shared_u32(base + swz<7>((r + 8) * 128 + cc * 2), hf[2 * j + 1]);
      }
      fence_proxy_async();
      named_bar(1 + wg, 128);
      if (leader) {
        bulk_s2dsmem(mapa_u32(myhalf, peer), myhalf, 16384, mapa_u32(hready, peer));
        mbar_expect_tx(hready, 16384);
      }
      __syncwarp();
      // ---- Y = H_own @ B2[own K rows, half] + H_peer @ B2[peer K rows, half]
      float ay[64];
      wgmma_fence();
#pragma unroll
      for (int kk = 0; kk < 8; ++kk)
        wgmma_rs_n128(ay, hf[4 * kk], hf[4 * kk + 1], hf[4 * kk + 2], hf[4 * kk + 3],
                      make_desc(sbase + OFF_B2 + (2 * rank + kk / 4) * 16384 + (kk % 4) * 32, 1024, 1), kk != 0);
      wgmma_commit();
      mbar_wait(hready, i & 1);
      wgmma_fence();
#pragma unroll
      for (int kk = 0; kk < 8; ++kk)
        wgmma_ss_n128(ay, make_desc(hbuf + (2 * peer + kk / 4) * 8192 + (kk % 4) * 32, 1024, 1),
                      make_desc(sbase + OFF_B2 + (2 * peer + kk / 4) * 16384 + (kk % 4) * 32, 1024, 1), 1);
      wgmma_commit();
      wgmma_wait<0>();
      fence_acc(ay);
      if (leader) {
        mbar_arrive_cluster(mapa_u32(pfree, peer));   // peer may copy its next half into my H buffer
        mbar_wait(pfree, i & 1);                      // peer finished this tile: my copy has landed, its buffer is free
      }
      named_bar(1 + wg, 128);
      if (i + 1 < nloc) named_arrive(7 + nxt, 256);   // H buffer to the next tile's warpgroup
      // ---- FP8 straight to global (4-byte stores after a lane-pair exchange)
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int rr = r + 8 * hh;
        const int tt = t0 + rr / R_box, jj = j0 + rr % R_box;
        const bool valid = tt < M && jj < nb;
        uint8_t* rowp = out + (valid ? (size_t)tt * n + (size_t)jj * 256 + 128 * rank : 0);
#pragma unroll
        for (int j = 0; j < 16; j += 2) {
          const uint32_t a = pack_e4m3(ay[4 * j + 2 * hh] * inv_s, ay[4 * j + 2 * hh + 1] * inv_s);
          const uint32_t bb = pack_e4m3(ay[4 * (j + 1) + 2 * hh] * inv_s, ay[4 * (j + 1) + 2 * hh + 1] * inv_s);
          const uint32_t y = __shfl_xor_sync(0xffffffffu, odd ? a : bb, 1);
          if (valid) {
            if (!odd) *(uint32_t*)(rowp + 8 * j + c) = a | (y << 16);
            else *(uint32_t*)(rowp + 8 * j + 8 + c - 2) = y | (bb << 16);
          }
        }
      }
    }
  }
  cluster_sync_all();
}

void fused3_256(torch::Tensor gu, torch::Tensor h8, torch::Tensor s, torch::Tensor b1t, torch::Tensor b2t, int64_t R_box, int64_t T_box) {
  const at::cuda::CUDAGuard guard(gu.device());
  const int64_t M = h8.size(0), n = h8.size(1), BK = 256, nb = n / BK;
  TORCH_CHECK(R_box * T_box == 64, "R_box * T_box must be 64");
  uint64_t xd[4] = {(uint64_t)BK, (uint64_t)nb, 2, (uint64_t)M}; uint64_t xs[3] = {(uint64_t)BK * 2, (uint64_t)n * 2, (uint64_t)n * 4};
  uint32_t xb[4] = {64, (uint32_t)R_box, 1, (uint32_t)T_box};
  CUtensorMap tmX = make_map(gu.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 4, xd, xs, xb, CU_TENSOR_MAP_SWIZZLE_128B);
  uint64_t bd[2] = {(uint64_t)BK, (uint64_t)BK}; uint64_t bs[1] = {(uint64_t)BK * 2}; uint32_t bb[2] = {64, 128};
  CUtensorMap tmB1 = make_map(b1t.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, bd, bs, bb, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tmB2 = make_map(b2t.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, bd, bs, bb, CU_TENSOR_MAP_SWIZZLE_128B);
  const int JT = (int)((nb + R_box - 1) / R_box), TT = (int)((M + T_box - 1) / T_box);
  const int num_tiles = JT * TT;
  static bool attr = false;
  if (!attr) { cudaFuncSetAttribute(kC3, cudaFuncAttributeMaxDynamicSharedMemorySize, kc3::SMEM); attr = true; }
  const int grid = std::min(66, num_tiles);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(2 * grid); cfg.blockDim = dim3(512); cfg.dynamicSmemBytes = kc3::SMEM;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at_[1];
  at_[0].id = cudaLaunchAttributeClusterDimension; at_[0].val.clusterDim.x = 2; at_[0].val.clusterDim.y = 1; at_[0].val.clusterDim.z = 1;
  cfg.attrs = at_; cfg.numAttrs = 1;
  cudaError_t e = cudaLaunchKernelEx(&cfg, kC3, tmX, tmB1, tmB2, (uint8_t*)h8.data_ptr(), (const float*)s.data_ptr<float>(),
                                     num_tiles, JT, (int)R_box, (int)T_box, (int)M, (int)n);
  TORCH_CHECK(e == cudaSuccess, "launch kC3 failed: ", cudaGetErrorString(e));
}
'''

CPP = r"""
#include <torch/extension.h>
void fused_small(torch::Tensor gu, torch::Tensor h8, torch::Tensor s, torch::Tensor b1t, torch::Tensor b2t,
                 int64_t b, int64_t sub, int64_t stages, int64_t R_box, int64_t T_box, int64_t grid);
void gemm_k1(torch::Tensor gu, torch::Tensor b1t, torch::Tensor hbuf, torch::Tensor s, int64_t M, int64_t n, int64_t b,
             int64_t stages, int64_t mc, int64_t R_box, int64_t T_box, int64_t grid);
void gemm_k2(torch::Tensor hbuf, torch::Tensor b2t, torch::Tensor h8, torch::Tensor s, int64_t M, int64_t n, int64_t b,
             int64_t stages, int64_t mc, int64_t R_box, int64_t T_box, int64_t grid);
void fused_256(torch::Tensor gu, torch::Tensor h8, torch::Tensor s, torch::Tensor b1t, torch::Tensor b2t,
               int64_t R_box, int64_t T_box, int64_t grid, torch::Tensor dbg, int64_t epi);
void slice_k1(torch::Tensor gu, torch::Tensor b1t, torch::Tensor hbuf, torch::Tensor s, int64_t M, int64_t n, int64_t b,
              int64_t R_box, int64_t T_box);
void slice_k2(torch::Tensor hbuf, torch::Tensor b2t, torch::Tensor h8, torch::Tensor s, int64_t M, int64_t n, int64_t b,
              int64_t R_box, int64_t T_box);
void decode_k1(torch::Tensor gu, torch::Tensor b1f, torch::Tensor hbuf, torch::Tensor s, int64_t M, int64_t n, int64_t b, int64_t mr,
               int64_t chk, torch::Tensor err);
void decode_k2(torch::Tensor hbuf, torch::Tensor b2f, torch::Tensor h8, torch::Tensor s, int64_t M, int64_t n, int64_t b, int64_t mr,
               int64_t chk, torch::Tensor err);
void gemm3_k1(torch::Tensor gu, torch::Tensor b1t, torch::Tensor hbuf, torch::Tensor s, int64_t M, int64_t n, int64_t b,
              int64_t ncw, int64_t R_box, int64_t T_box);
void gemm3_k2(torch::Tensor hbuf, torch::Tensor b2t, torch::Tensor h8, torch::Tensor s, int64_t M, int64_t n, int64_t b,
              int64_t ncw, int64_t R_box, int64_t T_box);
void decode_small(torch::Tensor gu, torch::Tensor b1f, torch::Tensor b2f, torch::Tensor h8, torch::Tensor s, int64_t b);
void fused3_256(torch::Tensor gu, torch::Tensor h8, torch::Tensor s, torch::Tensor b1t, torch::Tensor b2t, int64_t R_box, int64_t T_box);
"""

_ext = {}


def frag_b(Bt):
    # B^T (N x K, bf16) -> mma.sync m16n8k16 B fragments: [kk][nn][lane][2 x u32], n = 8 nn + lane/4, k = 16 kk + 2 (lane%4)
    b = Bt.shape[0]
    x = Bt.reshape(b // 8, 8, b // 16, 2, 4, 2)            # (nn, r, kk, h, q, e): n = 8 nn + r, k = 16 kk + 8 h + 2 q + e
    return x.permute(2, 0, 1, 4, 3, 5).contiguous()         # (kk, nn, r, q, h, e) -> lane = 4 r + q, words h


SILU_DEFAULT = "e"                                       # "e": ex2 + rcp SiLU (default since 23:40, FP32-accurate rule),
                                                         # "t": tanh.approx SiLU (not allowed for final results; separate builds)


def ext(silu=None):
    silu = silu or os.environ.get("BHA_SILU", SILU_DEFAULT)
    assert silu in ("e", "t")
    if silu not in _ext:
        bdir = BUILD if silu == "e" else os.path.join(BUILD, "t")
        os.makedirs(bdir, exist_ok=True)
        src = HEADER + _wgmma_wrappers() + KERNEL_A + KERNEL_G + HOST + HOST_G + KERNEL_C + KERNEL_S + KERNEL_D + KERNEL_G3 + KERNEL_E + KERNEL_C3
        if silu == "t": src = "#define BHA_SILU_TANH 1\n" + src
        _ext[silu] = load_inline(name="blockhaar_a_ext" + ("" if silu == "e" else "_t"), cpp_sources=[CPP], cuda_sources=[src],
                           functions=["fused_small", "gemm_k1", "gemm_k2", "fused_256", "slice_k1", "slice_k2", "decode_k1", "decode_k2", "gemm3_k1", "gemm3_k2", "decode_small", "fused3_256"],
                           build_directory=bdir, verbose=bool(os.environ.get("BHA_VERBOSE")),
                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20",
                                              "--use_fast_math", "-lineinfo", "-Xptxas=-v"],
                           extra_ldflags=[])
    return _ext[silu]

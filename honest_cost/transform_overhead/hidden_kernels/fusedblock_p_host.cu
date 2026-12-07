// fusedblock_p: host side (tensor maps, launch configuration, PDL / cluster launch attributes, resource queries)
#include <ATen/cuda/CUDAContext.h>
#include <cudaTypedefs.h>

namespace fbp {
static PFN_cuTensorMapEncodeTiled_v12000 encode_fn() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    void* p = nullptr;
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
    TORCH_CHECK(p != nullptr && q == cudaDriverEntryPointSuccess, "cuTensorMapEncodeTiled not available");
    fn = (PFN_cuTensorMapEncodeTiled_v12000)p;
  }
  return fn;
}
// row-major [rows][cols] bytes, box {box_c, box_r}, 128B swizzle; rows outside the tensor are zero-filled by TMA
static CUtensorMap map_u8(const void* ptr, uint64_t cols, uint64_t rows, uint32_t box_c, uint32_t box_r, bool l2_256) {
  CUtensorMap m;
  cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)cols};
  cuuint32_t box[2] = {box_c, box_r};
  cuuint32_t es[2] = {1, 1};
  CUresult r = encode_fn()(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(ptr), dims, strides, box, es,
                           CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                           l2_256 ? CU_TENSOR_MAP_L2_PROMOTION_L2_256B : CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                           CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
  return m;
}

template <int BN, int ST> constexpr int gemm_smem() { return ST * (64 * 128 + BN * 128) + 1024; }
static int g_carveout = 100;                  // cudaFuncAttributePreferredSharedMemoryCarveout (percent) of all kernels

template <int BN, int ST, int MODE>
static int64_t gemm_t(const CUtensorMap& tx, const CUtensorMap& tw, const int4* work, const int* woff, float* ws,
                      uint8_t* h8, const float* sx, const float* sw, const float* s, int* tcnt, int* bcnt,
                      unsigned* err, int M, int n, int b, int KS, int grid, int qoff, cudaStream_t st) {
  constexpr int smem = gemm_smem<BN, ST>();
  static bool init = false;
  if (!init) {
    cudaError_t e = cudaFuncSetAttribute(gemm_kernel<BN, ST, MODE>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (e != cudaSuccess) return (int64_t)e;
    // max shared-memory carveout, so that kernel-2 CTAs (PDL) can be co-resident with the GEMM CTA on every SM
    e = cudaFuncSetAttribute(gemm_kernel<BN, ST, MODE>, cudaFuncAttributePreferredSharedMemoryCarveout,
                             g_carveout);
    if (e != cudaSuccess) return (int64_t)e;
    init = true;
  }
  gemm_kernel<BN, ST, MODE><<<grid, 192, smem, st>>>(tx, tw, work, woff, ws, h8, sx, sw, s, tcnt, bcnt, err, M, n, b, KS,
                                                     qoff);
  return (int64_t)cudaGetLastError();
}

template <int B, int NC, int TM> constexpr int xform_smem() {
  return 2 * NC * (2 * B + 16) + TM * (2 * B + 16) + ((4 / (TM / 16)) > 1 ? 4 * (NC / 8) * 4 * 32 * 2 * 4 : 0);
}

template <int B, int NC, int TM>
static cudaError_t xform_prep() {
  static bool init = false;
  if (init) return cudaSuccess;
  constexpr int P = B / NC;
  cudaError_t e = cudaFuncSetAttribute(xform_kernel<B, NC, TM>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                       xform_smem<B, NC, TM>());
  if (e != cudaSuccess) return e;
  if (P > 8) {
    e = cudaFuncSetAttribute(xform_kernel<B, NC, TM>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    if (e != cudaSuccess) return e;
  }
  init = true;
  return cudaSuccess;
}

template <int B, int NC, int TM>
static int64_t xform_t(float* ws, uint8_t* h8, const __nv_bfloat16* b1t, const __nv_bfloat16* b2t, const float* sx,
                       const float* sw, const float* s, int* bcnt, int* dcnt, unsigned* err, int M, int n, int nb,
                       int target, int nmc, int pdl, cudaStream_t st) {
  constexpr int P = B / NC;
  cudaError_t e = xform_prep<B, NC, TM>();
  if (e != cudaSuccess) return (int64_t)e;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(nb * nmc * P));
  cfg.blockDim = dim3(128);
  cfg.dynamicSmemBytes = xform_smem<B, NC, TM>();
  cfg.stream = st;
  cudaLaunchAttribute at[2];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = P; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[1].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
  cfg.attrs = at;
  cfg.numAttrs = 2;
  e = cudaLaunchKernelEx(&cfg, xform_kernel<B, NC, TM>, ws, h8, b1t, b2t, sx, sw, s, bcnt, dcnt, err, M, n, nb, target,
                         nmc);
  return (int64_t)e;
}

template <int B, int NC, int TM>
static std::vector<int64_t> xform_query_t() {
  constexpr int P = B / NC;
  std::vector<int64_t> out;
  cudaError_t e = xform_prep<B, NC, TM>();
  cudaFuncAttributes fa;
  if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, xform_kernel<B, NC, TM>);
  int clusters = 0;
  if (e == cudaSuccess) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)(P * 64));
    cfg.blockDim = dim3(128);
    cfg.dynamicSmemBytes = xform_smem<B, NC, TM>();
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = P; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    e = cudaOccupancyMaxActiveClusters(&clusters, xform_kernel<B, NC, TM>, &cfg);
  }
  out.push_back((int64_t)e);
  out.push_back(e == cudaSuccess ? fa.numRegs : -1);
  out.push_back(e == cudaSuccess ? (int64_t)fa.localSizeBytes : -1);
  out.push_back(e == cudaSuccess ? (int64_t)fa.sharedSizeBytes : -1);
  out.push_back(xform_smem<B, NC, TM>());
  out.push_back(clusters);
  out.push_back(P);
  return out;
}

template <int BN, int ST, int MODE>
static std::vector<int64_t> gemm_query_t() {
  std::vector<int64_t> out;
  constexpr int smem = gemm_smem<BN, ST>();
  cudaError_t e = cudaFuncSetAttribute(gemm_kernel<BN, ST, MODE>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaFuncAttributes fa;
  if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, gemm_kernel<BN, ST, MODE>);
  int blocks = 0;
  if (e == cudaSuccess) e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, gemm_kernel<BN, ST, MODE>, 192, smem);
  out.push_back((int64_t)e);
  out.push_back(e == cudaSuccess ? fa.numRegs : -1);
  out.push_back(e == cudaSuccess ? (int64_t)fa.localSizeBytes : -1);
  out.push_back(e == cudaSuccess ? (int64_t)fa.sharedSizeBytes : -1);
  out.push_back(smem);
  out.push_back(blocks);
  return out;
}
template <int B, int NC, int TM> constexpr int xformp_smem() {
  return 2 * NC * (2 * B + 16) + 2 * TM * (2 * B + 16) + TM * (4 * B + 16);
}

template <int B, int NC, int TM>
static cudaError_t xformp_prep() {
  static bool init = false;
  if (init) return cudaSuccess;
  constexpr int P = B / NC;
  cudaFuncAttributes fa;
  cudaError_t e = cudaFuncGetAttributes(&fa, xformp_kernel<B, NC, TM>);
  if (e != cudaSuccess) return e;
  e = cudaFuncSetAttribute(xformp_kernel<B, NC, TM>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                           227 * 1024 - (int)fa.sharedSizeBytes);
  if (e != cudaSuccess) return e;
  e = cudaFuncSetAttribute(xformp_kernel<B, NC, TM>, cudaFuncAttributePreferredSharedMemoryCarveout, g_carveout);
  if (e != cudaSuccess) return e;
  if (P > 8) {
    e = cudaFuncSetAttribute(xformp_kernel<B, NC, TM>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    if (e != cudaSuccess) return e;
  }
  init = true;
  return cudaSuccess;
}

template <int B, int NC, int TM>
static int64_t xformp_t(float* ws, uint8_t* h8, const __nv_bfloat16* b1t, const __nv_bfloat16* b2t, const float* sx,
                        const float* sw, const float* s, int* bcnt, int* dcnt, unsigned* err, int M, int n, int nb,
                        int target, int Q, int pdl, unsigned long long* dbg, cudaStream_t st) {
  constexpr int P = B / NC;
  cudaError_t e = xformp_prep<B, NC, TM>();
  if (e != cudaSuccess) return (int64_t)e;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(Q * P));
  cfg.blockDim = dim3(128);
  cfg.dynamicSmemBytes = xformp_smem<B, NC, TM>();
  cfg.stream = st;
  cudaLaunchAttribute at[2];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = P; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[1].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
  cfg.attrs = at;
  cfg.numAttrs = 2;
  e = cudaLaunchKernelEx(&cfg, xformp_kernel<B, NC, TM>, ws, h8, b1t, b2t, sx, sw, s, bcnt, dcnt, err, M, n, nb,
                         target, Q, dbg);
  return (int64_t)e;
}

// (err, regs, local bytes, dyn smem, clusters on an empty GPU, clusters with `extra` bytes of SMEM taken per SM, P)
template <int B, int NC, int TM>
static std::vector<int64_t> xformp_query_t(int64_t extra) {
  constexpr int P = B / NC;
  constexpr int smem = xformp_smem<B, NC, TM>();
  std::vector<int64_t> out;
  cudaError_t e = xformp_prep<B, NC, TM>();
  cudaFuncAttributes fa;
  if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, xformp_kernel<B, NC, TM>);
  int cl0 = 0, cl1 = 0;
  for (int pass = 0; pass < 2 && e == cudaSuccess; ++pass) {
    const int64_t bytes = smem + (pass ? extra : 0);
    int* dst = pass ? &cl1 : &cl0;
    if (bytes + (int64_t)fa.sharedSizeBytes > 227 * 1024) { *dst = 0; continue; }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)(P * 64));
    cfg.blockDim = dim3(128);
    cfg.dynamicSmemBytes = (size_t)bytes;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = P; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    e = cudaOccupancyMaxActiveClusters(dst, xformp_kernel<B, NC, TM>, &cfg);
  }
  out.push_back((int64_t)e);
  out.push_back(e == cudaSuccess ? fa.numRegs : -1);
  out.push_back(e == cudaSuccess ? (int64_t)fa.localSizeBytes : -1);
  out.push_back(smem);
  out.push_back(cl0);
  out.push_back(cl1);
  out.push_back(P);
  return out;
}
}  // namespace fbp

#define FBP_GEMM_CFGS(X) X(2, 128, 4) X(3, 128, 6) X(5, 128, 8) X(6, 128, 5)

int64_t gemm_run(torch::Tensor x8, torch::Tensor w8p, torch::Tensor work, torch::Tensor woff, torch::Tensor ws,
                 torch::Tensor h8, torch::Tensor sx, torch::Tensor sw, torch::Tensor s, torch::Tensor tcnt,
                 torch::Tensor bcnt, torch::Tensor err, int64_t M, int64_t b, int64_t cfg, int64_t mode, int64_t grid,
                 int64_t KS, int64_t nout, int64_t qoff) {
  using namespace fbp;
  const int d = (int)x8.size(1), n2 = (int)w8p.size(0);
  const int64_t KSa = KS < 0 ? -KS : KS;          // KS < 0: MODE 2 gu stores with an L2 evict_last policy
  TORCH_CHECK(M >= 1 && M <= 64 && x8.size(0) == M && d % 128 == 0 && KSa * 128 == d, "gemm_run: shapes");
  int BN = 0;
#define X(id, bn, st) if (cfg == id) BN = bn;
  FBP_GEMM_CFGS(X)
#undef X
  TORCH_CHECK(BN > 0 && n2 % BN == 0, "gemm_run: bad config");
  const int nn = nout > 0 ? (int)nout : n2 / 2;    // MODE 2 output neuron count (sub-range), qoff its first neuron
  TORCH_CHECK(mode == 2 || (nout <= 0 && qoff == 0), "gemm_run: neuron sub-range only for MODE 2");
  TORCH_CHECK(qoff >= 0 && qoff + nn <= n2 / 2 && (mode != 2 || h8.numel() >= M * 2 * (int64_t)nn),
              "gemm_run: sub-range");
  const CUtensorMap tx = map_u8(x8.data_ptr(), (uint64_t)d, (uint64_t)M, 128, 64, false);
  const CUtensorMap tw = map_u8(w8p.data_ptr(), (uint64_t)d, (uint64_t)n2, 128, (uint32_t)BN, true);
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const int4* wk = (const int4*)work.data_ptr<int>();
  const int* wo = woff.data_ptr<int>();
  float* wsp = ws.data_ptr<float>();
  uint8_t* hp = (uint8_t*)h8.data_ptr();
  const float *sxp = sx.data_ptr<float>(), *swp = sw.data_ptr<float>(), *sp = s.data_ptr<float>();
  int *tc = tcnt.data_ptr<int>(), *bc = bcnt.data_ptr<int>();
  unsigned* ep = (unsigned*)err.data_ptr<int>();
#define X(id, bn, stg)                                                                                                  \
  if (cfg == id) {                                                                                                      \
    if (mode == 0) return gemm_t<bn, stg, 0>(tx, tw, wk, wo, wsp, hp, sxp, swp, sp, tc, bc, ep, (int)M, nn, (int)b, \
                                              (int)KS, (int)grid, (int)qoff, st);                                                  \
    if (mode == 2) return gemm_t<bn, stg, 2>(tx, tw, wk, wo, wsp, hp, sxp, swp, sp, tc, bc, ep, (int)M, nn, (int)b, \
                                              (int)KS, (int)grid, (int)qoff, st);                                                  \
    return gemm_t<bn, stg, 1>(tx, tw, wk, wo, wsp, hp, sxp, swp, sp, tc, bc, ep, (int)M, nn, (int)b, (int)KS,      \
                              (int)grid, (int)qoff, st);                                                                           \
  }
  FBP_GEMM_CFGS(X)
#undef X
  return -1;
}

std::vector<int64_t> gemm_query(int64_t cfg, int64_t mode) {
  using namespace fbp;
#define X(id, bn, stg) \
  if (cfg == id) return mode == 0 ? gemm_query_t<bn, stg, 0>() : mode == 2 ? gemm_query_t<bn, stg, 2>() \
                                                                          : gemm_query_t<bn, stg, 1>();
  FBP_GEMM_CFGS(X)
#undef X
  return {};
}

#define FBP_XFORM_CFGS(X) X(256, 32, 16)

int64_t xform_run(torch::Tensor ws, torch::Tensor h8, torch::Tensor b1t, torch::Tensor b2t, torch::Tensor sx,
                  torch::Tensor sw, torch::Tensor s, torch::Tensor bcnt, torch::Tensor dcnt, torch::Tensor err,
                  int64_t M, int64_t B, int64_t NC, int64_t TM, int64_t target, int64_t pdl) {
  using namespace fbp;
  const int n = (int)h8.size(1), nb = n / (int)B;
  TORCH_CHECK(M >= 1 && M <= 64 && h8.size(0) == M && n % B == 0 && b1t.size(0) == B && b2t.size(0) == B,
              "xform_run: shapes");
  const int nmc = (int)((M + TM - 1) / TM);
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  float* wsp = ws.data_ptr<float>();
  uint8_t* hp = (uint8_t*)h8.data_ptr();
  const __nv_bfloat16* p1 = (const __nv_bfloat16*)b1t.data_ptr();
  const __nv_bfloat16* p2 = (const __nv_bfloat16*)b2t.data_ptr();
  const float *sxp = sx.data_ptr<float>(), *swp = sw.data_ptr<float>(), *sp = s.data_ptr<float>();
  int *bc = bcnt.data_ptr<int>(), *dc = dcnt.data_ptr<int>();
  unsigned* ep = (unsigned*)err.data_ptr<int>();
#define X(bb, nc, tm)                                                                                                   \
  if (B == bb && NC == nc && TM == tm)                                                                                 \
    return xform_t<bb, nc, tm>(wsp, hp, p1, p2, sxp, swp, sp, bc, dc, ep, (int)M, n, nb, (int)target, nmc, (int)pdl, st);
  FBP_XFORM_CFGS(X)
#undef X
  return -1;
}

std::vector<int64_t> xform_query(int64_t B, int64_t NC, int64_t TM) {
  using namespace fbp;
#define X(bb, nc, tm) \
  if (B == bb && NC == nc && TM == tm) return xform_query_t<bb, nc, tm>();
  FBP_XFORM_CFGS(X)
#undef X
  return {};
}

#define FBP_XFORMP_CFGS(X) X(256, 32, 16) X(256, 32, 32) X(256, 64, 16) X(512, 32, 16)

int64_t xformp_run(torch::Tensor ws, torch::Tensor h8, torch::Tensor b1t, torch::Tensor b2t, torch::Tensor sx,
                   torch::Tensor sw, torch::Tensor s, torch::Tensor bcnt, torch::Tensor dcnt, torch::Tensor err,
                   int64_t M, int64_t B, int64_t NC, int64_t TM, int64_t target, int64_t Q, int64_t pdl,
                   int64_t dbg) {
  using namespace fbp;
  const int n = (int)h8.size(1), nb = n / (int)B;
  TORCH_CHECK(M >= 1 && M <= 64 && h8.size(0) == M && n % B == 0 && b1t.size(0) == B && b2t.size(0) == B &&
              Q >= 1 && Q <= nb, "xformp_run: shapes");
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  float* wsp = ws.data_ptr<float>();
  uint8_t* hp = (uint8_t*)h8.data_ptr();
  const __nv_bfloat16* p1 = (const __nv_bfloat16*)b1t.data_ptr();
  const __nv_bfloat16* p2 = (const __nv_bfloat16*)b2t.data_ptr();
  const float *sxp = sx.data_ptr<float>(), *swp = sw.data_ptr<float>(), *sp = s.data_ptr<float>();
  int *bc = bcnt.data_ptr<int>(), *dc = dcnt.data_ptr<int>();
  unsigned* ep = (unsigned*)err.data_ptr<int>();
#define X(bb, nc, tm)                                                                                                   \
  if (B == bb && NC == nc && TM == tm)                                                                                 \
    return xformp_t<bb, nc, tm>(wsp, hp, p1, p2, sxp, swp, sp, bc, dc, ep, (int)M, n, nb, (int)target, (int)Q,        \
                                (int)pdl, (unsigned long long*)dbg, st);
  FBP_XFORMP_CFGS(X)
#undef X
  return -1;
}

std::vector<int64_t> xformp_query(int64_t B, int64_t NC, int64_t TM, int64_t extra) {
  using namespace fbp;
#define X(bb, nc, tm) \
  if (B == bb && NC == nc && TM == tm) return xformp_query_t<bb, nc, tm>(extra);
  FBP_XFORMP_CFGS(X)
#undef X
  return {};
}

// ---- kernel 2 v4: dataflow chain of two kernel-D passes (both PDL launched) ----
namespace fbp {
template <int B, int NS>
static int64_t dflow_t(const __nv_bfloat16* gu, const __nv_bfloat16* b1t, const __nv_bfloat16* b2n, __nv_bfloat16* H,
                       uint8_t* h8, const float* s, int* bcnt, int btarget, int* rtcnt, int* dcnt, unsigned* err,
                       int M, int n, int pdl, cudaStream_t st) {
  const int nb = n / B, R = M * nb, nrt = (R + 15) / 16;
  static bool init = false;
  if (!init) {
    cudaError_t e0 = cudaFuncSetAttribute(dflow_kernel<B, NS, true>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                          g_carveout);
    if (e0 == cudaSuccess)
      e0 = cudaFuncSetAttribute(dflow_kernel<B, NS, false>, cudaFuncAttributePreferredSharedMemoryCarveout, g_carveout);
    if (e0 != cudaSuccess) return (int64_t)e0;
    init = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)nrt, (unsigned)(B / NS));
  cfg.blockDim = dim3(256);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  cudaError_t e = cudaLaunchKernelEx(&cfg, dflow_kernel<B, NS, true>, gu, b1t, (void*)H, s, n, nb, M, R, bcnt, btarget,
                                     rtcnt, dcnt, err);
  if (e != cudaSuccess) return (int64_t)e;
  e = cudaLaunchKernelEx(&cfg, dflow_kernel<B, NS, false>, (const __nv_bfloat16*)H, b2n, (void*)h8, s, n, nb, M, R,
                         bcnt, btarget, rtcnt, dcnt, err);
  return (int64_t)e;
}
}  // namespace fbp

#define FBP_DFLOW_CFGS(X) X(256, 8) X(256, 16) X(256, 32) X(512, 8) X(512, 16) X(512, 32) X(1024, 8) X(1024, 16) X(1024, 32)

int64_t dflow_run(torch::Tensor gu, torch::Tensor b1t, torch::Tensor b2n, torch::Tensor H, torch::Tensor h8,
                  torch::Tensor s, torch::Tensor bcnt, int64_t btarget, torch::Tensor rtcnt, torch::Tensor dcnt,
                  torch::Tensor err, int64_t M, int64_t B, int64_t NS, int64_t pdl) {
  using namespace fbp;
  const int n = (int)h8.size(1);
  TORCH_CHECK(M >= 1 && M <= 64 && h8.size(0) == M && gu.size(0) == M && gu.size(1) == 2 * n && n % B == 0 &&
              b1t.size(0) == B && b2n.size(0) == B && H.numel() >= M * n &&
              rtcnt.numel() >= (M * (n / B) + 15) / 16 && bcnt.numel() >= n / B, "dflow_run: shapes");
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  auto g = (const __nv_bfloat16*)gu.data_ptr();
  auto p1 = (const __nv_bfloat16*)b1t.data_ptr();
  auto p2 = (const __nv_bfloat16*)b2n.data_ptr();
  auto hp = (__nv_bfloat16*)H.data_ptr();
  unsigned* ep = (unsigned*)err.data_ptr<int>();
#define X(bb, ns)                                                                                                       \
  if (B == bb && NS == ns)                                                                                             \
    return dflow_t<bb, ns>(g, p1, p2, hp, (uint8_t*)h8.data_ptr(), s.data_ptr<float>(), bcnt.data_ptr<int>(),          \
                           (int)btarget, rtcnt.data_ptr<int>(), dcnt.data_ptr<int>(), ep, (int)M, n, (int)pdl, st);
  FBP_DFLOW_CFGS(X)
#undef X
  return -1;
}

int64_t set_carveout(int64_t pct) { fbp::g_carveout = (int)pct; return 0; }

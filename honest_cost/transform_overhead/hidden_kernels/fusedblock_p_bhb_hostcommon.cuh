// blockhaar_b: host helpers shared by all extensions (tensor maps, smem attribute)
#include <ATen/cuda/CUDAContext.h>
#include <cudaTypedefs.h>
#include <algorithm>

namespace bhb {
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
static CUtensorMap make_map(const void* ptr, int rank, const cuuint64_t* dims, const cuuint64_t* strides,
                            const cuuint32_t* box, CUtensorMapSwizzle sw) {
  CUtensorMap m;
  cuuint32_t es[3] = {1, 1, 1};
  CUresult r = encode_fn()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, rank, const_cast<void*>(ptr), dims, strides, box, es,
                           CU_TENSOR_MAP_INTERLEAVE_NONE, sw, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                           CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
  return m;
}
// gate / up of gu (M x 2n) viewed as [M][nb][b], box {bk, J, T}
static void gate_up_maps(const torch::Tensor& gu, int M, int n, int b, int bk, int T, int J, CUtensorMapSwizzle sw,
                         CUtensorMap& tg, CUtensorMap& tu) {
  const int nb = n / b;
  cuuint64_t dims[3] = {(cuuint64_t)b, (cuuint64_t)nb, (cuuint64_t)M};
  cuuint64_t strides[2] = {(cuuint64_t)b * 2, (cuuint64_t)n * 4};
  cuuint32_t box[3] = {(cuuint32_t)bk, (cuuint32_t)J, (cuuint32_t)T};
  const char* base = (const char*)gu.data_ptr();
  tg = make_map(base, 3, dims, strides, box, sw);
  tu = make_map(base + (size_t)n * 2, 3, dims, strides, box, sw);
}
// a row-major [rows][cols] BF16 matrix, box {bk, box_rows}
static CUtensorMap mat_map(const void* p, int rows, int cols, int bk, int box_rows, CUtensorMapSwizzle sw) {
  cuuint64_t d[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
  cuuint64_t s[1] = {(cuuint64_t)cols * 2};
  cuuint32_t bx[2] = {(cuuint32_t)bk, (cuuint32_t)box_rows};
  return make_map(p, 2, d, s, bx, sw);
}

template <typename K>
static void set_smem(K kern, int smem) {
  TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess,
              "cudaFuncSetAttribute failed");
}

}  // namespace bhb

// hang-guard flag of this extension (see mbar_wait_slow); optionally reset it
int64_t timeout_flag(int64_t reset) {
  unsigned int v = 0;
  TORCH_CHECK(cudaMemcpyFromSymbol(&v, bhb::g_bhb_timeout, sizeof(v)) == cudaSuccess, "timeout_flag: read failed");
  if (reset) {
    const unsigned int z = 0;
    TORCH_CHECK(cudaMemcpyToSymbol(bhb::g_bhb_timeout, &z, sizeof(z)) == cudaSuccess, "timeout_flag: reset failed");
  }
  return (int64_t)v;
}

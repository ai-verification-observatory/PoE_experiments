// bfp8v1_blockhaar_b_hostcommon.cuh: verbatim copy of bfp8_blockhaar_b_hostcommon.cuh (protocol v1)
// bfp8_blockhaar_b: host helpers shared by all extensions (tensor maps, smem attribute)
#include <ATen/cuda/CUDAContext.h>
#include <cudaTypedefs.h>
#include <algorithm>

namespace bfb {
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

// launch with the programmatic-stream-serialization attribute when pdl is true (the kernel may then start before the
// previous kernel in the stream has finished; it calls pdl_wait() before reading that kernel's output)
template <typename... KArgs, typename... Args>
static void launch_ex(void (*kern)(KArgs...), dim3 grid, dim3 block, int smem, cudaStream_t stream, bool pdl,
                      Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid; cfg.blockDim = block; cfg.dynamicSmemBytes = smem; cfg.stream = stream;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = pdl ? 1 : 0;
  TORCH_CHECK(cudaLaunchKernelEx(&cfg, kern, static_cast<KArgs>(args)...) == cudaSuccess, "cudaLaunchKernelEx failed");
}

// The scale tensor hs (README.md): FP32, logical (M, n / 128), element (t, g) at hs.data_ptr() + g * ld + t,
// ld = hs.stride(1) >= M. Checked again here (the Python module checks first); returns the store bound
// lim = (n / 128 - 1) * ld + M, which every kernel's scale store is predicated on.
struct ScaleOut { float* p; int ld; long long lim; };
static ScaleOut scale_out(const torch::Tensor& hs, int M, int n) {
  TORCH_CHECK(hs.is_cuda() && hs.scalar_type() == torch::kFloat32 && hs.dim() == 2, "hs: CUDA float32 2-D tensor");
  TORCH_CHECK(hs.size(0) == M && hs.size(1) == n / 128 && n % 128 == 0, "hs: shape must be (M, n / 128)");
  TORCH_CHECK(hs.stride(0) == 1 && hs.stride(1) >= M && hs.stride(1) < (1ll << 31), "hs: strides must be (1, ld >= M)");
  const long long ld = hs.stride(1);
  const long long lim = (long long)(n / 128 - 1) * ld + M;
  TORCH_CHECK(lim < (1ll << 31), "hs: index range exceeds 32 bits");
  const long long avail = (long long)(hs.storage().nbytes() / 4) - (long long)hs.storage_offset();
  TORCH_CHECK(avail >= lim, "hs: storage too small for its layout");
  TORCH_CHECK(((uintptr_t)hs.data_ptr()) % 4 == 0, "hs: 4-byte alignment");
  return ScaleOut{hs.data_ptr<float>(), (int)ld, lim};
}

// gu (M x 2n BF16), h8 (M x n FP8): dtypes, contiguity, shapes, 32-bit element range, 16-byte alignment
static void check_common(const torch::Tensor& gu, const torch::Tensor& h8, int b) {
  TORCH_CHECK(gu.is_cuda() && h8.is_cuda() && gu.scalar_type() == torch::kBFloat16 && h8.scalar_type() == torch::kFloat8_e4m3fn,
              "gu bf16 / h8 e4m3 on CUDA");
  TORCH_CHECK(gu.dim() == 2 && h8.dim() == 2 && gu.is_contiguous() && h8.is_contiguous(), "gu, h8: contiguous 2-D");
  const int64_t M = h8.size(0), n = h8.size(1);
  TORCH_CHECK(M >= 1 && gu.size(0) == M && gu.size(1) == 2 * n && n % b == 0 && n % 128 == 0, "gu / h8 shapes");
  TORCH_CHECK(M * 2 * n < (1ll << 31), "32-bit element indexing");
  TORCH_CHECK(((uintptr_t)gu.data_ptr()) % 16 == 0 && ((uintptr_t)h8.data_ptr()) % 16 == 0, "16-byte alignment");
}
static void check_mat(const torch::Tensor& t, int b) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == torch::kBFloat16 && t.dim() == 2 && t.size(0) == b && t.size(1) == b &&
              t.is_contiguous() && ((uintptr_t)t.data_ptr()) % 16 == 0, "transform matrix: contiguous b x b bf16, 16-B aligned");
}

}  // namespace bfb

// hang-guard flag of this extension (see mbar_wait_slow); optionally reset it
int64_t timeout_flag(int64_t reset) {
  unsigned int v = 0;
  TORCH_CHECK(cudaMemcpyFromSymbol(&v, bfb::g_bfb_timeout, sizeof(v)) == cudaSuccess, "timeout_flag: read failed");
  if (reset) {
    const unsigned int z = 0;
    TORCH_CHECK(cudaMemcpyToSymbol(bfb::g_bfb_timeout, &z, sizeof(z)) == cudaSuccess, "timeout_flag: reset failed");
  }
  return (int64_t)v;
}

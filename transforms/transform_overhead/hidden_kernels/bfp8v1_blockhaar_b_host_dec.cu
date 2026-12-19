// bfp8v1_blockhaar_b: host side of the decode kernels D1 (v1: independent up block) + D2q (copy of bfp8_blockhaar_b_host_dec.cu)
namespace bfb {
// clusters of CL CTAs must be schedulable (co-residency of the CTAs that wait on each other at barrier.cluster)
template <typename K>
static void check_cluster(K kern, dim3 grid, int threads, int cl) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid; cfg.blockDim = dim3(threads); cfg.dynamicSmemBytes = 0;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 1; at[0].val.clusterDim.y = cl; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  int ncl = 0;
  TORCH_CHECK(cudaOccupancyMaxActiveClusters(&ncl, kern, &cfg) == cudaSuccess && ncl >= 1,
              "dec_run: cluster of ", cl, " CTAs cannot be scheduled");
}
}  // namespace bfb

// decode, b >= 256: two split-K passes (kernel D1: H scratch; kernel D2q: Y and the 1 x 128 quantisation)
void dec_run_v1(torch::Tensor gu, torch::Tensor h8, torch::Tensor hs, torch::Tensor b1t, torch::Tensor b1ut, torch::Tensor b2n,
                torch::Tensor H, int64_t ns1, int64_t ns2, int64_t pdl) {
  using namespace bfb;
  const int b = b1t.size(0);
  TORCH_CHECK(b == 256, "dec_run_v1: b = 256 only");
  check_common(gu, h8, b); check_mat(b1t, b); check_mat(b1ut, b); check_mat(b2n, b);
  const int M = h8.size(0), n = h8.size(1), nb = n / b, R = M * nb;
  TORCH_CHECK(H.is_cuda() && H.scalar_type() == torch::kBFloat16 && H.is_contiguous() && H.numel() >= (int64_t)M * n &&
              ((uintptr_t)H.data_ptr()) % 16 == 0, "dec_run: H scratch (M x n bf16, contiguous, 16-B aligned)");
  const ScaleOut so = scale_out(hs, M, n);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  auto g = (const __nv_bfloat16*)gu.data_ptr();
  auto p1 = (const __nv_bfloat16*)b1t.data_ptr();
  auto p1u = (const __nv_bfloat16*)b1ut.data_ptr();
  auto p2 = (const __nv_bfloat16*)b2n.data_ptr();
  auto hp = (__nv_bfloat16*)H.data_ptr();
  uint8_t* o = (uint8_t*)h8.data_ptr();
  const int rt = (R + 15) / 16;
  TORCH_CHECK(rt <= 65535 * 1024, "dec_run: rows");
#define D1(B_, NS_) if (b == B_ && ns1 == NS_) d1_kernel<B_, NS_><<<dim3(rt, B_ / NS_), 256, 0, stream>>>(g, p1, p1u, hp, n, nb, R); else
  D1(256, 8) D1(256, 16)
  TORCH_CHECK(false, "dec_run: unsupported pass-1 config");
#undef D1
#define D2(B_, NS_) if (b == B_ && ns2 == NS_) { \
    static bool chk = false; \
    if (!chk) { check_cluster(d2q_kernel<B_, NS_>, dim3(rt, B_ / NS_), 256, 128 / NS_); chk = true; } \
    launch_ex(d2q_kernel<B_, NS_>, dim3(rt, B_ / NS_), dim3(256), 0, stream, pdl != 0, \
              (const __nv_bfloat16*)hp, p2, o, so.p, so.ld, so.lim, nb, R); } else
  D2(256, 16) D2(256, 32)
  TORCH_CHECK(false, "dec_run: unsupported pass-2 config");
#undef D2
}

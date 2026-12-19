// bfp8v1_blockhaar_b: host side of kernel SCB v1 (copy of bfp8_blockhaar_b_host_scb.cu: + the B1u map; smem per CS)
// bfp8_blockhaar_b: host side of kernel SCB (b = 256 decode; one 64-row tile per cluster of CS CTAs)

void scb_run_v1(torch::Tensor gu, torch::Tensor h8, torch::Tensor hs, torch::Tensor b1t, torch::Tensor b1ut, torch::Tensor b2t,
                int64_t T, int64_t J, int64_t cs) {
  using namespace bfb;
  const int b = b1t.size(0);
  TORCH_CHECK(b == 256 && (cs == 2 || cs == 4), "scb_run_v1: unsupported (b, cs)");
  check_common(gu, h8, b); check_mat(b1t, b); check_mat(b1ut, b); check_mat(b2t, b);
  const int M = h8.size(0), n = h8.size(1), nb = n / b;
  TORCH_CHECK(T * J == 64 && T >= 1 && J >= 1, "scb_run_v1: tile T x J = 64 rows");
  const ScaleOut so = scale_out(hs, M, n);
  const int N = b / (int)cs;
  const CUtensorMapSwizzle sw = CU_TENSOR_MAP_SWIZZLE_128B;
  CUtensorMap tg, tu;
  gate_up_maps(gu, M, n, b, 64, T, J, sw, tg, tu);
  CUtensorMap t1 = mat_map(b1t.data_ptr(), b, b, 64, N, sw);
  CUtensorMap t1u = mat_map(b1ut.data_ptr(), b, b, 64, N, sw);
  CUtensorMap t2 = mat_map(b2t.data_ptr(), b, b, 64, N, sw);
  const int n_jt = (nb + J - 1) / J, n_mt = (M + T - 1) / T, num_tiles = n_jt * n_mt;
  TORCH_CHECK((int64_t)num_tiles * cs < (1ll << 31), "scb_run_v1: too many tiles");
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  uint8_t* out = (uint8_t*)h8.data_ptr();
#define SCB(CS_) { constexpr int smem = 2 * 64 * 256 * 2 + (CS_ == 2 ? 2 : 3) * (256 / CS_) * 256 * 2 + 64 * 256 * 2 + 1024; \
    static bool i = false; if (!i) { \
      set_smem(scb_v1_kernel<CS_>, smem); \
      cudaLaunchConfig_t cfg = {}; cfg.gridDim = dim3(num_tiles * CS_); cfg.blockDim = dim3(128); cfg.dynamicSmemBytes = smem; \
      cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension; \
      at[0].val.clusterDim.x = CS_; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1; cfg.attrs = at; cfg.numAttrs = 1; \
      int ncl = 0; \
      TORCH_CHECK(cudaOccupancyMaxActiveClusters(&ncl, scb_v1_kernel<CS_>, &cfg) == cudaSuccess && ncl >= 1, \
                  "scb_run_v1: cluster cannot be scheduled"); \
      i = true; } \
    scb_v1_kernel<CS_><<<num_tiles * CS_, 128, smem, stream>>>(tg, tu, t1, t1u, t2, out, so.p, so.ld, so.lim, M, n, nb, (int)T, (int)J, n_jt); }
  if (cs == 4) SCB(4) else SCB(2)
#undef SCB
}

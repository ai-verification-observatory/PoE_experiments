// blockhaar_b: host side of kernel P (b = 256, 3-CTA cluster pipeline)
void p256_run(torch::Tensor gu, torch::Tensor h8, torch::Tensor s, torch::Tensor b1t, torch::Tensor b2t,
              int64_t T, int64_t J, int64_t max_clusters) {
  using namespace bhb;
  const int M = h8.size(0), n = h8.size(1), b = 256, nb = n / b;
  TORCH_CHECK(b1t.size(0) == 256, "p256_run: b must be 256");
  const CUtensorMapSwizzle sw = CU_TENSOR_MAP_SWIZZLE_128B;
  CUtensorMap tg, tu;
  gate_up_maps(gu, M, n, b, 64, T, J, sw, tg, tu);
  CUtensorMap t1 = mat_map(b1t.data_ptr(), b, b, 64, 256, sw);
  CUtensorMap t2 = mat_map(b2t.data_ptr(), b, b, 64, 256, sw);
  const int n_jt = (nb + J - 1) / J, n_mt = (M + T - 1) / T, num_tiles = n_jt * n_mt;
  constexpr int SA = 6;
  constexpr int smem = 256 * 256 * 2 + SA * 16384 + 1024;
  static int maxc = 0;
  if (!maxc) {
    set_smem(p256_kernel<SA>, smem);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(3 * 44, 1, 1); cfg.blockDim = dim3(384, 1, 1); cfg.dynamicSmemBytes = smem;
    int nc = 0;
    if (cudaOccupancyMaxActiveClusters(&nc, (void*)p256_kernel<SA>, &cfg) != cudaSuccess || nc <= 0) {
      (void)cudaGetLastError(); nc = 40;
    }
    maxc = nc;
  }
  const int ncl = std::max(1, std::min<int>({num_tiles, maxc, (int)max_clusters}));
  p256_kernel<SA><<<3 * ncl, 384, smem, at::cuda::getCurrentCUDAStream()>>>(
      tg, tu, t1, t2, (uint8_t*)h8.data_ptr(), s.data_ptr<float>(), M, n, nb, (int)T, (int)J, n_jt, num_tiles);
}

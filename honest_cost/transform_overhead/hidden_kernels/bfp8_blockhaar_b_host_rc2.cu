// bfp8_blockhaar_b: host side of kernel RC2 (b = 256, cooperative 128-row tiles, skewed warpgroups)
void rc2_run(torch::Tensor gu, torch::Tensor h8, torch::Tensor hs, torch::Tensor b1t, torch::Tensor b2t,
             int64_t T, int64_t J, int64_t grid_max, int64_t skew) {
  using namespace bfb;
  const int b = 256;
  TORCH_CHECK(b1t.size(0) == 256, "rc2_run: b = 256");
  check_common(gu, h8, b); check_mat(b1t, b); check_mat(b2t, b);
  const int M = h8.size(0), n = h8.size(1), nb = n / b;
  TORCH_CHECK(T * J == 128 && T >= 1 && J >= 1, "rc2_run: tile T x J = 128 rows");
  TORCH_CHECK(grid_max >= 1 && grid_max <= 132 && skew == 2, "rc2_run: grid / skew");
  const ScaleOut so = scale_out(hs, M, n);
  const CUtensorMapSwizzle sw = CU_TENSOR_MAP_SWIZZLE_128B;
  CUtensorMap tg, tu;
  gate_up_maps(gu, M, n, b, 64, T, J, sw, tg, tu);
  CUtensorMap t1 = mat_map(b1t.data_ptr(), b, b, 64, 256, sw);
  CUtensorMap t2 = mat_map(b2t.data_ptr(), b, b, 64, 128, sw);
  const int n_jt = (nb + J - 1) / J, n_mt = (M + T - 1) / T, num_tiles = n_jt * n_mt;
  const int grid = std::min<int>(num_tiles, (int)grid_max);
  constexpr int SR = 6;
  constexpr int smem = 256 * 256 * 2 + SR * 16384 + 1024;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  static bool i = false;
  if (!i) { set_smem(rc2_kernel<SR, 2>, smem); i = true; }
  rc2_kernel<SR, 2><<<grid, 384, smem, stream>>>(tg, tu, t1, t2, (uint8_t*)h8.data_ptr(), so.p, so.ld, so.lim,
                                                 M, n, nb, (int)T, (int)J, n_jt, num_tiles);
}

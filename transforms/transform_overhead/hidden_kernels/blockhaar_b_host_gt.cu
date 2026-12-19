// blockhaar_b: host side of kernel GT (pass A of the two-pass path, transposed, N = 256 wgmma, TMA-store epilogue)
void gt_run(torch::Tensor gu, torch::Tensor H, torch::Tensor b1t, int64_t M_, int64_t T, int64_t J, int64_t grid_max) {
  using namespace bhb;
  const int M = (int)M_, b = b1t.size(0), n = gu.size(1) / 2, nb = n / b;
  TORCH_CHECK(b % 128 == 0 && b >= 128 && n % b == 0 && b1t.size(1) == b, "gt_run: b must be a multiple of 128 dividing n");
  TORCH_CHECK(gu.size(0) == M && H.numel() == (int64_t)M * n && T * J == 128 && T <= 256 && J <= 256, "gt_run: shapes");
  const CUtensorMapSwizzle sw = CU_TENSOR_MAP_SWIZZLE_128B;
  CUtensorMap tg, tu;
  gate_up_maps(gu, M, n, b, 64, T, J, sw, tg, tu);
  CUtensorMap tb = mat_map(b1t.data_ptr(), b, b, 64, 128, sw);
  cuuint64_t dims[3] = {(cuuint64_t)b, (cuuint64_t)nb, (cuuint64_t)M};
  cuuint64_t strides[2] = {(cuuint64_t)b * 2, (cuuint64_t)n * 2};
  cuuint32_t box[3] = {64, (cuuint32_t)J, (cuuint32_t)T};
  CUtensorMap th = make_map(H.data_ptr(), 3, dims, strides, box, sw);
  const int n_jt = (nb + J - 1) / J, n_units = n_jt * ((M + T - 1) / T), n_ntiles = b / 128;
  const int num_tiles = n_units * n_ntiles;
  const int grid = std::min<int>(num_tiles, (int)grid_max);
  constexpr int S = 4;
  constexpr int smem = S * (2 * 128 * 128 + 128 * 128) + 2 * 128 * 128 + 1024;
  static bool init = false;
  if (!init) { set_smem(gt_kernel<S>, smem); init = true; }
  gt_kernel<S><<<grid, 384, smem, at::cuda::getCurrentCUDAStream()>>>(tg, tu, tb, th, b, (int)T, (int)J, n_jt, n_ntiles,
                                                                       num_tiles);
}

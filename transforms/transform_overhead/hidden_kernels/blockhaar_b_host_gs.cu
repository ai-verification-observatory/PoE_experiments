// blockhaar_b: host side of kernel GS (pass A of the two-pass path, gate / up split across warpgroups)
void gs_run(torch::Tensor gu, torch::Tensor H, torch::Tensor b1p, int64_t M_, int64_t T, int64_t J, int64_t grid_max) {
  using namespace bhb;
  const int M = (int)M_, b = b1p.size(0), n = gu.size(1) / 2, nb = n / b;
  TORCH_CHECK(b % 256 == 0 && b >= 256 && n % b == 0, "gs_run: b must be a multiple of 256 dividing n");
  TORCH_CHECK(gu.size(0) == M && H.numel() == (int64_t)M * n, "gs_run: shapes");
  const CUtensorMapSwizzle sw = CU_TENSOR_MAP_SWIZZLE_128B;
  CUtensorMap tg, tu;
  gate_up_maps(gu, M, n, b, 64, T, J, sw, tg, tu);
  CUtensorMap tb = mat_map(b1p.data_ptr(), b, b, 64, 256, sw);
  const int n_jt = (nb + J - 1) / J, n_units = n_jt * ((M + T - 1) / T), n_ntiles = b / 256;
  const int num_tiles = n_units * n_ntiles;
  const int grid = std::min<int>(num_tiles, (int)grid_max);
  constexpr int S = 4;
  constexpr int smem = S * (2 * 64 * 128 + 256 * 128) + 64 * 128 * 4 + 1024;
  static bool init = false;
  if (!init) { set_smem(gs_kernel<S>, smem); init = true; }
  gs_kernel<S><<<grid, 384, smem, at::cuda::getCurrentCUDAStream()>>>(
      tg, tu, tb, (__nv_bfloat16*)H.data_ptr(), M, nb, b, (int)T, (int)J, n_jt, n_ntiles, num_tiles);
}

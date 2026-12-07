// blockhaar_b: host side of kernel RC2 (b = 256, cooperative 128-row tiles, skewed warpgroups, Y overlap)
void rc2_run(torch::Tensor gu, torch::Tensor h8, torch::Tensor s, torch::Tensor b1t, torch::Tensor b2t,
             int64_t T, int64_t J, int64_t grid_max, int64_t skew, int64_t yov) {
  using namespace bhb;
  const int M = h8.size(0), n = h8.size(1), b = 256, nb = n / b;
  TORCH_CHECK(b1t.size(0) == 256 && n % 256 == 0 && gu.size(0) == M && gu.size(1) == 2 * n && T * J == 128,
              "rc2_run: shapes");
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
#define RC2(SK, YO) if (skew == SK && (yov != 0) == YO) { \
    static bool i = false; if (!i) { set_smem(rc2_kernel<SR, SK, YO>, smem); i = true; } \
    rc2_kernel<SR, SK, YO><<<grid, 384, smem, stream>>>(tg, tu, t1, t2, (uint8_t*)h8.data_ptr(), s.data_ptr<float>(), \
                                                       M, n, nb, (int)T, (int)J, n_jt, num_tiles); } else
  RC2(0, true) RC2(1, false) RC2(2, false) RC2(3, false) RC2(4, false) RC2(1, true) RC2(2, true) RC2(3, true) RC2(4, true)
  TORCH_CHECK(false, "rc2_run: unsupported (skew, yov)");
#undef RC2
}

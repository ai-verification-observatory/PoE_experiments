// blockhaar_b: host side of kernel SN (b = 64, 128, N split across the consumer warpgroups)
void sn_run(torch::Tensor gu, torch::Tensor h8, torch::Tensor s, torch::Tensor b1t, torch::Tensor b2t,
            int64_t T, int64_t J, int64_t grid_max) {
  using namespace bhb;
  const int M = h8.size(0), n = h8.size(1), b = b1t.size(0), nb = n / b;
  TORCH_CHECK(b == 64 || b == 128, "sn_run: b must be 64 or 128");
  TORCH_CHECK(gu.size(0) == M && gu.size(1) == 2 * n && n % b == 0 && T * J == 64, "sn_run: shapes");
  const CUtensorMapSwizzle sw = CU_TENSOR_MAP_SWIZZLE_128B;
  CUtensorMap tg, tu;
  gate_up_maps(gu, M, n, b, 64, T, J, sw, tg, tu);
  CUtensorMap t1 = mat_map(b1t.data_ptr(), b, b, 64, b, sw);
  CUtensorMap t2 = mat_map(b2t.data_ptr(), b, b, 64, b, sw);
  const int n_jt = (nb + J - 1) / J, n_mt = (M + T - 1) / T, num_tiles = n_jt * n_mt;
  const int grid = std::min<int>(num_tiles, (int)grid_max);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  uint8_t* out = (uint8_t*)h8.data_ptr();
  const float* sp = s.data_ptr<float>();
#define SN(B_, S_) { constexpr int smem = 2 * B_ * B_ * 2 + 2 * 64 * B_ * 2 + S_ * 2 * 64 * B_ * 2 + 1024; \
    static bool i = false; if (!i) { set_smem(sn_kernel<B_, S_>, smem); i = true; } \
    sn_kernel<B_, S_><<<grid, 384, smem, stream>>>(tg, tu, t1, t2, out, sp, M, n, nb, (int)T, (int)J, n_jt, num_tiles); }
  if (b == 128) SN(128, 3) else SN(64, 8)
#undef SN
}

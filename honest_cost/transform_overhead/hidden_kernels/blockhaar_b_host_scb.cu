// blockhaar_b: host side of kernel SCB (b = 256 decode; one 64-row tile per cluster of CS CTAs)
void scb_run(torch::Tensor gu, torch::Tensor h8, torch::Tensor s, torch::Tensor b1t, torch::Tensor b2t,
             int64_t T, int64_t J, int64_t cs) {
  using namespace bhb;
  const int M = h8.size(0), n = h8.size(1), b = b1t.size(0), nb = n / b;
  TORCH_CHECK(b == 256 && (cs == 2 || cs == 4), "scb_run: unsupported (b, cs)");
  TORCH_CHECK(gu.size(0) == M && gu.size(1) == 2 * n && n % b == 0 && T * J == 64, "scb_run: shapes");
  const int N = b / (int)cs;
  const CUtensorMapSwizzle sw = CU_TENSOR_MAP_SWIZZLE_128B;
  CUtensorMap tg, tu;
  gate_up_maps(gu, M, n, b, 64, T, J, sw, tg, tu);
  CUtensorMap t1 = mat_map(b1t.data_ptr(), b, b, 64, N, sw);
  CUtensorMap t2 = mat_map(b2t.data_ptr(), b, b, 64, N, sw);
  const int n_jt = (nb + J - 1) / J, n_mt = (M + T - 1) / T, num_tiles = n_jt * n_mt;
  TORCH_CHECK((int64_t)num_tiles * cs < (1ll << 31), "scb_run: too many tiles");
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  uint8_t* out = (uint8_t*)h8.data_ptr();
  const float* sp = s.data_ptr<float>();
#define SCB(CS_) { constexpr int smem = 2 * 64 * 256 * 2 + 2 * (256 / CS_) * 256 * 2 + 64 * 256 * 2 + 1024; \
    static bool i = false; if (!i) { set_smem(scb_kernel<CS_>, smem); i = true; } \
    scb_kernel<CS_><<<num_tiles * CS_, 128, smem, stream>>>(tg, tu, t1, t2, out, sp, M, n, nb, (int)T, (int)J, n_jt); }
  if (cs == 4) SCB(4) else SCB(2)
#undef SCB
}

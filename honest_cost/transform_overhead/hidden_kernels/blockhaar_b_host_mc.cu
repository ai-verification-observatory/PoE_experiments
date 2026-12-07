// blockhaar_b: host side of kernel GM (two-pass GEMMs, ping-pong warpgroups, 2-CTA clusters with B multicast).
namespace bhb {
template <int BN, bool SWIGLU>
static void launch_gemm_mc(const CUtensorMap& ta0, const CUtensorMap& ta1, const CUtensorMap& tb_half, void* out,
                           const float* s, int M, int nb, int b, int T, int J, int n_jt, int n_units, int grid_max,
                           cudaStream_t stream) {
  constexpr int STAGE = (SWIGLU ? 2 : 1) * 64 * 128 + BN * 128;
  constexpr int S0 = (200 * 1024) / STAGE;
  constexpr int S = S0 > 8 ? 8 : S0;
  constexpr int smem = S * STAGE + 1024;
  static bool init = false;
  if (!init) { set_smem(gemm_mc_kernel<BN, SWIGLU, S>, smem); init = true; }
  const int n_ntiles = b / BN;
  const int num_ptiles = ((n_units + 1) / 2) * n_ntiles;
  const int ncl = std::max(1, std::min(num_ptiles, grid_max / 2));
  gemm_mc_kernel<BN, SWIGLU, S><<<2 * ncl, 384, smem, stream>>>(ta0, ta1, tb_half, out, s, M, nb, b, T, J, n_jt, n_units,
                                                                 n_ntiles, num_ptiles);
}
}  // namespace bhb

// two passes with kernel GM: pass A (SwiGLU, BN = bnA) then pass B (FP8, BN = bnB); B boxes are half tiles
void split_mc_run(torch::Tensor gu, torch::Tensor h8, torch::Tensor s, torch::Tensor b1p, torch::Tensor b2p,
                  torch::Tensor H, int64_t T, int64_t J, int64_t bnA, int64_t bnB, int64_t grid_max, int64_t passes) {
  using namespace bhb;
  const int M = h8.size(0), n = h8.size(1), b = b1p.size(0), nb = n / b, R = M * nb;
  const CUtensorMapSwizzle sw = CU_TENSOR_MAP_SWIZZLE_128B;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const float* sp = s.data_ptr<float>();
  if (passes & 1) {
    CUtensorMap tg, tu;
    gate_up_maps(gu, M, n, b, 64, T, J, sw, tg, tu);
    CUtensorMap tb = mat_map(b1p.data_ptr(), b, b, 64, (int)bnA / 2, sw);
    const int n_jt = (nb + J - 1) / J, n_units = n_jt * ((M + T - 1) / T);
    if (bnA == 128) launch_gemm_mc<128, true>(tg, tu, tb, H.data_ptr(), sp, M, nb, b, T, J, n_jt, n_units, grid_max, stream);
    else TORCH_CHECK(false, "split_mc_run: unsupported pass-A tile");
  }
  if (passes & 2) {
    CUtensorMap ta = mat_map(H.data_ptr(), R, b, 64, 64, sw);
    CUtensorMap tb = mat_map(b2p.data_ptr(), b, b, 64, (int)bnB / 2, sw);
    const int n_units = (R + 63) / 64;
    if (bnB == 256) launch_gemm_mc<256, false>(ta, ta, tb, h8.data_ptr(), sp, M, nb, b, 1, 1, 1, n_units, grid_max, stream);
    else if (bnB == 128) launch_gemm_mc<128, false>(ta, ta, tb, h8.data_ptr(), sp, M, nb, b, 1, 1, 1, n_units, grid_max, stream);
    else TORCH_CHECK(false, "split_mc_run: unsupported pass-B tile");
  }
}

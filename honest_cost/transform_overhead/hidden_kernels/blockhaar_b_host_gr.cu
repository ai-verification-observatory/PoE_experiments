// blockhaar_b: host side of kernel GR (two-pass path, ping-pong, resident B column slice per CTA)
namespace bhb {
template <int BN, bool SWIGLU, int S>
static void launch_gr(const CUtensorMap& ta0, const CUtensorMap& ta1, const CUtensorMap& tb, void* out, const float* s,
                      int M, int nb, int b, int T, int J, int n_jt, int n_units, int grid_max, cudaStream_t stream) {
  const int KB = b / 64;
  const int smem = KB * BN * 128 + S * (SWIGLU ? 2 : 1) * 64 * 128 + 1024;
  TORCH_CHECK(KB >= 1 && KB <= 16 && b % BN == 0 && smem <= 232448, "gr: unsupported b / BN (smem ", smem, ")");
  static int set = 0;
  if (smem > set) { set_smem(gr_kernel<BN, SWIGLU, S>, smem); set = smem; }
  const int n_ntiles = b / BN;
  const int groups = std::min(std::max(grid_max / n_ntiles, 1), n_units);
  const int grid = groups * n_ntiles;
  gr_kernel<BN, SWIGLU, S><<<grid, 384, smem, stream>>>(ta0, ta1, tb, out, s, M, nb, b, T, J, n_jt, n_units, n_ntiles);
}
}  // namespace bhb

// passes & 1: H = silu(gate @ B1p) * (up @ B1p) (BF16 scratch); passes & 2: h8 = fp8((H @ B2p) / s)
void gr_run(torch::Tensor gu, torch::Tensor h8, torch::Tensor s, torch::Tensor b1p, torch::Tensor b2p,
            torch::Tensor H, int64_t T, int64_t J, int64_t bnA, int64_t bnB, int64_t grid_max, int64_t passes) {
  using namespace bhb;
  const int M = h8.size(0), n = h8.size(1), b = b1p.size(0), nb = n / b, R = M * nb;
  TORCH_CHECK(n % b == 0 && b % 64 == 0 && gu.size(0) == M && gu.size(1) == 2 * n && H.numel() == (int64_t)M * n
              && T * J == 64 && b2p.size(0) == b, "gr_run: shapes");
  const CUtensorMapSwizzle sw = CU_TENSOR_MAP_SWIZZLE_128B;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const float* sp = s.data_ptr<float>();
  if (passes & 1) {
    CUtensorMap tg, tu;
    gate_up_maps(gu, M, n, b, 64, T, J, sw, tg, tu);
    CUtensorMap tb = mat_map(b1p.data_ptr(), b, b, 64, bnA, sw);
    const int n_jt = (nb + J - 1) / J, n_units = n_jt * ((M + T - 1) / T);
    void* o = H.data_ptr();
    if (bnA == 128) launch_gr<128, true, 6>(tg, tu, tb, o, sp, M, nb, b, T, J, n_jt, n_units, grid_max, stream);
    else TORCH_CHECK(false, "gr_run: unsupported A config");
  }
  if (passes & 2) {
    CUtensorMap ta = mat_map(H.data_ptr(), R, b, 64, 64, sw);
    CUtensorMap tb = mat_map(b2p.data_ptr(), b, b, 64, bnB, sw);
    const int n_units = (R + 63) / 64;
    void* o = h8.data_ptr();
    if (bnB == 128) launch_gr<128, false, 12>(ta, ta, tb, o, sp, M, nb, b, 1, 1, 1, n_units, grid_max, stream);
    else TORCH_CHECK(false, "gr_run: unsupported B config");
  }
}

// blockhaar_b: host side of the core kernels (S, G, R)
namespace bhb {
static int g_small_fl = 0;                         // ablation flags (timing experiments only)
template <int B, int S, int NCW = 2>
static void launch_small(const CUtensorMap& tg, const CUtensorMap& tu, const CUtensorMap& t1, const CUtensorMap& t2,
                         uint8_t* out, const float* s, int M, int n, int nb, int T, int J, int n_jt, int num_tiles,
                         int grid, cudaStream_t stream) {
  constexpr int smem = 2 * B * B * 2 + S * 2 * 64 * B * 2 + 1024;
  static bool init = false;
  if (!init) {
    set_smem(small_kernel<B, S, 0, NCW>, smem);
    if (NCW == 2) {
      set_smem(small_kernel<B, S, 12>, smem); set_smem(small_kernel<B, S, 24>, smem); set_smem(small_kernel<B, S, 8>, smem);
    }
    init = true;
  }
  auto kern = small_kernel<B, S, 0, NCW>;
  if constexpr (NCW == 2) {
    if (g_small_fl == 12) kern = small_kernel<B, S, 12>;
    else if (g_small_fl == 24) kern = small_kernel<B, S, 24>;
    else if (g_small_fl == 8) kern = small_kernel<B, S, 8>;
  }
  kern<<<grid, 128 * (NCW + 1), smem, stream>>>(tg, tu, t1, t2, out, s, M, n, nb, T, J, n_jt, num_tiles);
}

// ---------------- kernel G ----------------
template <int BN, int NWG, bool SWIGLU, bool PP = false>
static void launch_gemm(const CUtensorMap& ta0, const CUtensorMap& ta1, const CUtensorMap& tb, void* out, const float* s,
                        int M, int nb, int b, int T, int J, int n_jt, int n_units, int grid_max, cudaStream_t stream) {
  constexpr int STAGE = (PP ? 1 : NWG) * (SWIGLU ? 2 : 1) * 64 * 128 + BN * 128;
  constexpr int S0 = (200 * 1024) / STAGE;
  constexpr int S = S0 > 8 ? 8 : S0;
  constexpr int smem = S * STAGE + 1024;
  static bool init = false;
  if (!init) { set_smem(gemm_kernel<BN, NWG, SWIGLU, S, PP>, smem); init = true; }
  const int n_ntiles = b / BN;
  const int units = PP ? n_units : (n_units + NWG - 1) / NWG;
  const int num_tiles = units * n_ntiles;
  const int grid = std::min(num_tiles, grid_max);
  gemm_kernel<BN, NWG, SWIGLU, S, PP><<<grid, 128 * (NWG + 1), smem, stream>>>(
      ta0, ta1, tb, out, s, M, nb, b, T, J, n_jt, n_units, n_ntiles, num_tiles);
}
}  // namespace bhb

void small_run(torch::Tensor gu, torch::Tensor h8, torch::Tensor s, torch::Tensor b1t, torch::Tensor b2t,
               int64_t T, int64_t J, int64_t grid_max, int64_t fl, int64_t ncw) {
  using namespace bhb;
  g_small_fl = (int)fl;
  const int M = h8.size(0), n = h8.size(1), b = b1t.size(0), nb = n / b;
  const int BK = b >= 64 ? 64 : b;
  CUtensorMapSwizzle sw = (BK * 2 == 128) ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B;
  CUtensorMap tg, tu;
  gate_up_maps(gu, M, n, b, BK, T, J, sw, tg, tu);
  CUtensorMap t1 = mat_map(b1t.data_ptr(), b, b, BK, b, sw);
  CUtensorMap t2 = mat_map(b2t.data_ptr(), b, b, BK, b, sw);
  const int n_jt = (nb + J - 1) / J, n_mt = (M + T - 1) / T, num_tiles = n_jt * n_mt;
  const int grid = std::min<int>(num_tiles, grid_max);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  uint8_t* out = (uint8_t*)h8.data_ptr();
  const float* sp = s.data_ptr<float>();
  if (b == 128) launch_small<128, 4>(tg, tu, t1, t2, out, sp, M, n, nb, T, J, n_jt, num_tiles, grid, stream);
  else if (b == 64 && ncw == 3) launch_small<64, 12, 3>(tg, tu, t1, t2, out, sp, M, n, nb, T, J, n_jt, num_tiles, grid, stream);
  else if (b == 64) launch_small<64, 8>(tg, tu, t1, t2, out, sp, M, n, nb, T, J, n_jt, num_tiles, grid, stream);
  else if (b == 32 && ncw == 4) launch_small<32, 24, 4>(tg, tu, t1, t2, out, sp, M, n, nb, T, J, n_jt, num_tiles, grid, stream);
  else if (b == 32 && ncw == 3) launch_small<32, 24, 3>(tg, tu, t1, t2, out, sp, M, n, nb, T, J, n_jt, num_tiles, grid, stream);
  else if (b == 32) launch_small<32, 16>(tg, tu, t1, t2, out, sp, M, n, nb, T, J, n_jt, num_tiles, grid, stream);
  else TORCH_CHECK(false, "small_run: unsupported b");
}

// two passes: H = silu(gate @ B1p) * (up @ B1p) (BF16 scratch), then h8 = fp8((H @ B2p) / s)
void split_run(torch::Tensor gu, torch::Tensor h8, torch::Tensor s, torch::Tensor b1p, torch::Tensor b2p,
               torch::Tensor H, int64_t T, int64_t J, int64_t bnA, int64_t nwgA, int64_t bnB, int64_t nwgB,
               int64_t grid_max, int64_t passes) {
  using namespace bhb;
  const int M = h8.size(0), n = h8.size(1), b = b1p.size(0), nb = n / b, R = M * nb;
  const CUtensorMapSwizzle sw = CU_TENSOR_MAP_SWIZZLE_128B;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const float* sp = s.data_ptr<float>();
  if (passes & 1) {
    CUtensorMap tg, tu;
    gate_up_maps(gu, M, n, b, 64, T, J, sw, tg, tu);
    CUtensorMap tb = mat_map(b1p.data_ptr(), b, b, 64, bnA, sw);
    const int n_jt = (nb + J - 1) / J, n_units = n_jt * ((M + T - 1) / T);
    void* o = H.data_ptr();
#define GA(BN_, NWG_) if (bnA == BN_ && nwgA == NWG_) launch_gemm<BN_, NWG_, true>(tg, tu, tb, o, sp, M, nb, b, T, J, n_jt, n_units, grid_max, stream); else
    if (bnA == 128 && nwgA == 22) launch_gemm<128, 2, true, true>(tg, tu, tb, o, sp, M, nb, b, T, J, n_jt, n_units, grid_max, stream); else
    if (bnA == 64 && nwgA == 22) launch_gemm<64, 2, true, true>(tg, tu, tb, o, sp, M, nb, b, T, J, n_jt, n_units, grid_max, stream); else
    GA(128, 2) GA(64, 2) GA(128, 1) GA(64, 1) TORCH_CHECK(false, "split_run: unsupported A config");
#undef GA
  }
  if (passes & 2) {
    CUtensorMap ta = mat_map(H.data_ptr(), R, b, 64, 64, sw);
    CUtensorMap tb = mat_map(b2p.data_ptr(), b, b, 64, bnB, sw);
    const int n_units = (R + 63) / 64;
    void* o = h8.data_ptr();
#define GB(BN_, NWG_) if (bnB == BN_ && nwgB == NWG_) launch_gemm<BN_, NWG_, false>(ta, ta, tb, o, sp, M, nb, b, 1, 1, 1, n_units, grid_max, stream); else
    if (bnB == 256 && nwgB == 22) launch_gemm<256, 2, false, true>(ta, ta, tb, o, sp, M, nb, b, 1, 1, 1, n_units, grid_max, stream); else
    if (bnB == 128 && nwgB == 22) launch_gemm<128, 2, false, true>(ta, ta, tb, o, sp, M, nb, b, 1, 1, 1, n_units, grid_max, stream); else
    GB(256, 2) GB(128, 2) GB(256, 1) GB(128, 1) GB(64, 1) TORCH_CHECK(false, "split_run: unsupported B config");
#undef GB
  }
}

// fused b = 256 (kernel R)
void r256_run(torch::Tensor gu, torch::Tensor h8, torch::Tensor s, torch::Tensor b1t, torch::Tensor b2t,
              int64_t T, int64_t J, int64_t grid_max, int64_t pf) {
  using namespace bhb;
  const int M = h8.size(0), n = h8.size(1), b = 256, nb = n / b;
  TORCH_CHECK(b1t.size(0) == 256, "r256_run: b must be 256");
  const CUtensorMapSwizzle sw = CU_TENSOR_MAP_SWIZZLE_128B;
  CUtensorMap tg, tu;
  gate_up_maps(gu, M, n, b, 64, T, J, sw, tg, tu);
  CUtensorMap t1 = mat_map(b1t.data_ptr(), b, b, 64, 256, sw);
  CUtensorMap t2 = mat_map(b2t.data_ptr(), b, b, 64, 128, sw);
  const int n_jt = (nb + J - 1) / J, n_mt = (M + T - 1) / T, num_tiles = n_jt * n_mt;
  const int grid = std::min<int>(num_tiles, grid_max);
  constexpr int SR = 3;
  constexpr int smem = 256 * 256 * 2 + 2 * SR * 16384 + 1024;
  static bool init = false;
#define R256_FL(X) X(0) X(1) X(2) X(4) X(8) X(16) X(12) X(24) X(20)
#define R256_SET(F) set_smem(r256_kernel<SR, F>, smem);
#define R256_PICK(F) if (pf == F) kern = r256_kernel<SR, F>;
  if (!init) { R256_FL(R256_SET) init = true; }
  void (*kern)(const CUtensorMap, const CUtensorMap, const CUtensorMap, const CUtensorMap, uint8_t*, const float*,
               int, int, int, int, int, int, int) = r256_kernel<SR, 0>;
  R256_FL(R256_PICK)
  kern<<<grid, 384, smem, at::cuda::getCurrentCUDAStream()>>>(
      tg, tu, t1, t2, (uint8_t*)h8.data_ptr(), s.data_ptr<float>(), M, n, nb, (int)T, (int)J, n_jt, num_tiles);
}

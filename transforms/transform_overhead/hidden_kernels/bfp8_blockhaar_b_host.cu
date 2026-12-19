// bfp8_blockhaar_b: host side of the core kernels (S, G, R). Every launcher re-checks shapes, tile parameters and the
// scale layout (scale_out) before launching; the Python module checks first.
namespace bfb {
template <int B, int S, int NCW, int RING, int PIPE>
static void launch_small(const CUtensorMap& tg, const CUtensorMap& tu, const CUtensorMap& t1, const CUtensorMap& t2,
                         uint8_t* out, const ScaleOut& so, int M, int n, int nb, int T, int J, int n_jt,
                         int num_tiles, int grid, cudaStream_t stream) {
  constexpr int smem = 2 * B * B * 2 + S * 2 * 64 * B * 2 + 1024;
  constexpr int threads = 128 * (NCW + 1);
  static_assert(smem <= 225 * 1024, "small_kernel: shared memory (dynamic + static barriers <= 227 KB)");
  static bool init = false;
  if (!init) {
    set_smem(small_kernel<B, S, NCW, RING, PIPE>, smem);
    int occ = 0;                                     // one CTA per SM must fit (registers, smem, threads)
    TORCH_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, small_kernel<B, S, NCW, RING, PIPE>, threads, smem) == cudaSuccess &&
                occ >= 1, "small_run: kernel S configuration does not fit on an SM");
    init = true;
  }
  small_kernel<B, S, NCW, RING, PIPE><<<grid, threads, smem, stream>>>(tg, tu, t1, t2, out, so.p, so.ld, so.lim, M, n, nb, T, J,
                                                            n_jt, num_tiles);
}

// ---------------- kernel G ----------------
template <int BN, int NWG, bool SWIGLU, bool PP = false>
static void launch_gemm(const CUtensorMap& ta0, const CUtensorMap& ta1, const CUtensorMap& tb, void* out, const ScaleOut& so,
                        int M, int nb, int b, int T, int J, int n_jt, int n_units, int grid_max, cudaStream_t stream,
                        bool pdl = false, int pre = 0) {
  constexpr int STAGE = (PP ? 1 : NWG) * (SWIGLU ? 2 : 1) * 64 * 128 + BN * 128;
  constexpr int S0 = (200 * 1024) / STAGE;
  constexpr int S = S0 > 8 ? 8 : S0;
  constexpr int smem = S * STAGE + 1024;
  static bool init = false;
  if (!init) { set_smem(gemm_kernel<BN, NWG, SWIGLU, S, PP>, smem); init = true; }
  TORCH_CHECK(b % BN == 0, "gemm: b % BN");
  const int n_ntiles = b / BN;
  const int units = PP ? n_units : (n_units + NWG - 1) / NWG;
  const long long num_tiles_l = (long long)units * n_ntiles;
  TORCH_CHECK(num_tiles_l < (1ll << 31), "gemm: tile count");
  const int num_tiles = (int)num_tiles_l;
  const int grid = std::min(num_tiles, grid_max);
  launch_ex(gemm_kernel<BN, NWG, SWIGLU, S, PP>, dim3(grid), dim3(128 * (NWG + 1)), smem, stream, pdl,
            ta0, ta1, tb, out, so.p, so.ld, so.lim, M, nb, b, T, J, n_jt, n_units, n_ntiles, num_tiles, pre);
}
}  // namespace bfb

void small_run(torch::Tensor gu, torch::Tensor h8, torch::Tensor hs, torch::Tensor b1t, torch::Tensor b2t,
               int64_t T, int64_t J, int64_t grid_max, int64_t ncw, int64_t ring, int64_t pipe) {
  using namespace bfb;
  const int b = b1t.size(0);
  check_common(gu, h8, b); check_mat(b1t, b); check_mat(b2t, b);
  const int M = h8.size(0), n = h8.size(1), nb = n / b;
  const ScaleOut so = scale_out(hs, M, n);
  TORCH_CHECK(T * J == 64 && T >= 1 && J >= 1 && J % (128 / b) == 0 && nb % (128 / b) == 0,
              "small_run: tile T x J = 64 rows with J a multiple of 128 / b");
  TORCH_CHECK(grid_max >= 1 && grid_max <= 132, "small_run: grid");
  const int BK = b >= 64 ? 64 : b;
  CUtensorMapSwizzle sw = (BK * 2 == 128) ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B;
  CUtensorMap tg, tu;
  gate_up_maps(gu, M, n, b, BK, T, J, sw, tg, tu);
  CUtensorMap t1 = mat_map(b1t.data_ptr(), b, b, BK, b, sw);
  CUtensorMap t2 = mat_map(b2t.data_ptr(), b, b, BK, b, sw);
  const int n_jt = (nb + J - 1) / J, n_mt = (M + T - 1) / T;
  TORCH_CHECK((long long)n_jt * n_mt < (1ll << 31), "small_run: tile count");
  const int num_tiles = n_jt * n_mt;
  const int grid = std::min<int>(num_tiles, grid_max);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  uint8_t* out = (uint8_t*)h8.data_ptr();
  // (b, S stages, NCW consumer warpgroups, RING, PIPE): RING 0 = NCW rings of S / NCW stages, RING 1 = one shared
  // ring; PIPE 0 = one GEMM1, 1 / 2 = GEMM1 in two column halves overlapped with the SiLU (see small_kernel)
#define LS(B_, S_, NCW_, R_, P_) if (b == B_ && ncw == NCW_ && ring == R_ && pipe == P_) \
    launch_small<B_, S_, NCW_, R_, P_>(tg, tu, t1, t2, out, so, M, n, nb, T, J, n_jt, num_tiles, grid, stream); else
  LS(128, 4, 2, 0, 0) LS(64, 8, 2, 0, 0) LS(64, 12, 3, 0, 0) LS(32, 16, 2, 0, 0) LS(32, 24, 4, 0, 0)
  // RING 1 (shared ring + issued barriers, v5) measured slower than RING 0 at every M (tune4): not instantiated
  LS(128, 4, 2, 0, 1) LS(64, 12, 3, 0, 1)
  TORCH_CHECK(false, "small_run: unsupported (b, ncw)");
#undef LS
}

// two passes: H = silu(gate @ B1p) * (up @ B1p) (BF16 scratch), then Y = H @ B2p -> 1 x 128 quantisation (h8, hs)
void split_run(torch::Tensor gu, torch::Tensor h8, torch::Tensor hs, torch::Tensor b1p, torch::Tensor b2p,
               torch::Tensor H, int64_t T, int64_t J, int64_t bnA, int64_t nwgA, int64_t bnB, int64_t nwgB,
               int64_t grid_max, int64_t passes, int64_t pdl, int64_t gpre) {
  using namespace bfb;
  const int b = b1p.size(0);
  check_common(gu, h8, b); check_mat(b1p, b); check_mat(b2p, b);
  const int M = h8.size(0), n = h8.size(1), nb = n / b, R = M * nb;
  TORCH_CHECK(b % 128 == 0 && b >= 256, "split_run: b in 256..1024");
  TORCH_CHECK(H.is_cuda() && H.scalar_type() == torch::kBFloat16 && H.is_contiguous() && H.numel() >= (int64_t)M * n &&
              ((uintptr_t)H.data_ptr()) % 16 == 0, "split_run: H scratch (M x n bf16, contiguous, 16-B aligned)");
  TORCH_CHECK(T * J == 64 && T >= 1 && J >= 1, "split_run: tile T x J = 64 rows");
  TORCH_CHECK(grid_max >= 1 && grid_max <= 132, "split_run: grid");
  const ScaleOut so = scale_out(hs, M, n);
  const CUtensorMapSwizzle sw = CU_TENSOR_MAP_SWIZZLE_128B;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  if (passes & 1) {
    CUtensorMap tg, tu;
    gate_up_maps(gu, M, n, b, 64, T, J, sw, tg, tu);
    TORCH_CHECK(bnA <= b, "split_run: bnA");
    CUtensorMap tb = mat_map(b1p.data_ptr(), b, b, 64, bnA, sw);
    const int n_jt = (nb + J - 1) / J, n_units = n_jt * ((M + T - 1) / T);
    void* o = H.data_ptr();
    if (bnA == 128 && nwgA == 22) launch_gemm<128, 2, true, true>(tg, tu, tb, o, so, M, nb, b, T, J, n_jt, n_units, grid_max, stream);
    else if (bnA == 64 && nwgA == 1) launch_gemm<64, 1, true>(tg, tu, tb, o, so, M, nb, b, T, J, n_jt, n_units, grid_max, stream);
    else TORCH_CHECK(false, "split_run: unsupported A config");
  }
  if (passes & 2) {
    TORCH_CHECK(bnB <= b && bnB % 128 == 0, "split_run: bnB must be a multiple of 128 (whole groups per N tile)");
    CUtensorMap ta = mat_map(H.data_ptr(), R, b, 64, 64, sw);
    CUtensorMap tb = mat_map(b2p.data_ptr(), b, b, 64, bnB, sw);
    const int n_units = (R + 63) / 64;
    void* o = h8.data_ptr();
    // pass B under PDL (pdl != 0): it may start while pass A (kernel G pass A here, or kernel GT launched just before)
    // runs; its producer waits for pass A's grid (pdl_wait) before the first load
    // (gpre != 0: its producer loads the B2 tiles of its first stages before that wait)
    const bool pl = pdl != 0;
    const int pre = gpre != 0;
    if (bnB == 256 && nwgB == 2) launch_gemm<256, 2, false>(ta, ta, tb, o, so, M, nb, b, 1, 1, 1, n_units, grid_max, stream, pl, pre);
    else if (bnB == 128 && nwgB == 1) launch_gemm<128, 1, false>(ta, ta, tb, o, so, M, nb, b, 1, 1, 1, n_units, grid_max, stream, pl, pre);
    else TORCH_CHECK(false, "split_run: unsupported B config");
  }
}

// fused b = 256 (kernel R)
void r256_run(torch::Tensor gu, torch::Tensor h8, torch::Tensor hs, torch::Tensor b1t, torch::Tensor b2t,
              int64_t T, int64_t J, int64_t grid_max) {
  using namespace bfb;
  const int b = 256;
  TORCH_CHECK(b1t.size(0) == 256, "r256_run: b must be 256");
  check_common(gu, h8, b); check_mat(b1t, b); check_mat(b2t, b);
  const int M = h8.size(0), n = h8.size(1), nb = n / b;
  const ScaleOut so = scale_out(hs, M, n);
  TORCH_CHECK(T * J == 64 && T >= 1 && J >= 1, "r256_run: tile T x J = 64 rows");
  TORCH_CHECK(grid_max >= 1 && grid_max <= 132, "r256_run: grid");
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
  if (!init) { set_smem(r256_kernel<SR>, smem); init = true; }
  r256_kernel<SR><<<grid, 384, smem, at::cuda::getCurrentCUDAStream()>>>(
      tg, tu, t1, t2, (uint8_t*)h8.data_ptr(), so.p, so.ld, so.lim, M, n, nb, (int)T, (int)J, n_jt, num_tiles);
}

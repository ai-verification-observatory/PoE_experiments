// blockhaar_b: host side of kernel DK (b >= 256 decode: two split-K passes, partials reduced over a CK-CTA cluster)
namespace bhb {
template <int NS, int CK, int KB, bool P1, int FL = 0>
static void dk_launch(const CUtensorMap& a0, const CUtensorMap& a1, const CUtensorMap& tb, void* out, const float* sp,
                      int M, int n, int nb, int b, int T, int J, int rows_t, cudaStream_t stream) {
  constexpr int NA = P1 ? 2 : 1;
  constexpr int OPS = NA * KB * 64 * 128 + KB * NS * 128, PARTS = NA * 64 * (NS + 8) * 4;
  constexpr int smem = (OPS > PARTS ? OPS : PARTS) + 1024;
  static bool init = false;
  if (!init) { set_smem(dk2_kernel<NS, CK, KB, P1, FL>, smem); init = true; }
  dk2_kernel<NS, CK, KB, P1, FL><<<dim3(CK, b / NS, rows_t), 128, smem, stream>>>(a0, a1, tb, out, sp, M, n, nb, b, T, J);
}
}  // namespace bhb

void dk_run(torch::Tensor gu, torch::Tensor h8, torch::Tensor s, torch::Tensor b1t, torch::Tensor b2n, torch::Tensor H,
            int64_t T, int64_t J, int64_t ns, int64_t ck, int64_t passes, int64_t fl) {
  using namespace bhb;
  const int M = h8.size(0), n = h8.size(1), b = b1t.size(0), nb = n / b, R = M * nb;
  TORCH_CHECK((b == 256 || b == 512 || b == 1024) && n % b == 0 && b1t.size(1) == b && b2n.size(0) == b && b2n.size(1) == b,
              "dk_run: b must be 256, 512 or 1024 and divide n");
  TORCH_CHECK(gu.size(0) == M && gu.size(1) == 2 * n && H.numel() == (int64_t)M * n && T * J == 64 && T >= 1 && J >= 1,
              "dk_run: shapes");
  TORCH_CHECK((ns == 64 || ns == 128) && (ck == 4 || ck == 8) && b % (ck * 64) == 0 && b / (ck * 64) <= 2,
              "dk_run: unsupported (ns, ck) for this b");
  const int kb = b / ((int)ck * 64);
  const int n_jt = (nb + J - 1) / J, rows1 = n_jt * ((M + T - 1) / T), rows2 = (R + 63) / 64;
  TORCH_CHECK(rows1 < 65536 && rows2 < 65536, "dk_run: too many row tiles");
  const CUtensorMapSwizzle sw = CU_TENSOR_MAP_SWIZZLE_128B;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const float* sp = s.data_ptr<float>();
  if (passes & 1) {
    CUtensorMap tg, tu;
    gate_up_maps(gu, M, n, b, 64, T, J, sw, tg, tu);
    CUtensorMap tb = mat_map(b1t.data_ptr(), b, b, 64, (int)ns, sw);
    void* o = H.data_ptr();
    if (fl) {
      TORCH_CHECK(ns == 128 && ck == 8 && kb == 1, "dk_run: FL only for ns 128, ck 8, kb 1");
#define DKF1(FL_) if (fl == FL_) dk_launch<128, 8, 1, true, FL_>(tg, tu, tb, o, sp, M, n, nb, b, (int)T, (int)J, rows1, stream); else
      DKF1(1) DKF1(2) DKF1(4) DKF1(3) DKF1(7) TORCH_CHECK(false, "dk_run: unsupported FL");
#undef DKF1
    } else
#define DK1(NS_, CK_, KB_) if (ns == NS_ && ck == CK_ && kb == KB_) dk_launch<NS_, CK_, KB_, true>(tg, tu, tb, o, sp, M, n, nb, b, (int)T, (int)J, rows1, stream); else
    DK1(128, 4, 1) DK1(128, 8, 1) DK1(128, 8, 2) DK1(128, 4, 2) DK1(64, 4, 1) DK1(64, 8, 1) DK1(64, 8, 2) DK1(64, 4, 2)
    TORCH_CHECK(false, "dk_run: unsupported pass-1 config");
#undef DK1
  }
  if (passes & 2) {
    CUtensorMap ta = mat_map(H.data_ptr(), R, b, 64, 64, sw);
    CUtensorMap tb = mat_map(b2n.data_ptr(), b, b, 64, (int)ns, sw);
    void* o = h8.data_ptr();
    if (fl) {
      TORCH_CHECK(ns == 128 && ck == 8 && kb == 1, "dk_run: FL only for ns 128, ck 8, kb 1");
#define DKF2(FL_) if (fl == FL_) dk_launch<128, 8, 1, false, FL_>(ta, ta, tb, o, sp, M, n, nb, b, 1, 1, rows2, stream); else
      DKF2(1) DKF2(2) DKF2(4) DKF2(3) DKF2(7) TORCH_CHECK(false, "dk_run: unsupported FL");
#undef DKF2
    } else
#define DK2(NS_, CK_, KB_) if (ns == NS_ && ck == CK_ && kb == KB_) dk_launch<NS_, CK_, KB_, false>(ta, ta, tb, o, sp, M, n, nb, b, 1, 1, rows2, stream); else
    DK2(128, 4, 1) DK2(128, 8, 1) DK2(128, 8, 2) DK2(128, 4, 2) DK2(64, 4, 1) DK2(64, 8, 1) DK2(64, 8, 2) DK2(64, 4, 2)
    TORCH_CHECK(false, "dk_run: unsupported pass-2 config");
#undef DK2
  }
}

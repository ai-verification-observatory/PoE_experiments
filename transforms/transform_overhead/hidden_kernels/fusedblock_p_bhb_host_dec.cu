// blockhaar_b: host side of the decode kernels (SD, D)
// decode, b <= 128: fused (kernel SD)
void sd_run(torch::Tensor gu, torch::Tensor h8, torch::Tensor s, torch::Tensor b1t, torch::Tensor b2t) {
  using namespace bhb;
  const int M = h8.size(0), n = h8.size(1), b = b1t.size(0), nb = n / b, R = M * nb;
  const int grid = (R + 15) / 16;
  const int smem = 2 * b * b * 2 + 16 * b * 2;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  auto g = (const __nv_bfloat16*)gu.data_ptr();
  auto p1 = (const __nv_bfloat16*)b1t.data_ptr();
  auto p2 = (const __nv_bfloat16*)b2t.data_ptr();
  auto o = (uint8_t*)h8.data_ptr();
  const float* sp = s.data_ptr<float>();
#define SD(B_) if (b == B_) { static bool i = false; if (!i) { set_smem(sd_kernel<B_>, smem); i = true; } \
    sd_kernel<B_><<<grid, 128, smem, stream>>>(g, p1, p2, o, sp, n, nb, R); } else
  SD(128) SD(64) SD(32) TORCH_CHECK(false, "sd_run: unsupported b");
#undef SD
}

// decode, b >= 256: two split-K passes (kernel D)
void dec_run(torch::Tensor gu, torch::Tensor h8, torch::Tensor s, torch::Tensor b1t, torch::Tensor b2n, torch::Tensor H,
             int64_t ns1, int64_t ns2) {
  using namespace bhb;
  const int M = h8.size(0), n = h8.size(1), b = b1t.size(0), nb = n / b, R = M * nb;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  auto g = (const __nv_bfloat16*)gu.data_ptr();
  auto p1 = (const __nv_bfloat16*)b1t.data_ptr();
  auto p2 = (const __nv_bfloat16*)b2n.data_ptr();
  auto hp = (__nv_bfloat16*)H.data_ptr();
  const float* sp = s.data_ptr<float>();
  const int rt = (R + 15) / 16;
#define D1(B_, NS_) if (b == B_ && ns1 == NS_) dk_kernel<B_, NS_, true><<<dim3(rt, B_ / NS_), 256, 0, stream>>>(g, p1, hp, sp, n, nb, R); else
#define D2(B_, NS_) if (b == B_ && ns2 == NS_) dk_kernel<B_, NS_, false><<<dim3(rt, B_ / NS_), 256, 0, stream>>>(hp, p2, h8.data_ptr(), sp, n, nb, R); else
  D1(1024, 8) D1(1024, 16) D1(1024, 32) D1(512, 8) D1(512, 16) D1(512, 32) D1(256, 8) D1(256, 16) D1(256, 32)
  TORCH_CHECK(false, "dec_run: unsupported pass-1 config");
  D2(1024, 8) D2(1024, 16) D2(1024, 32) D2(512, 8) D2(512, 16) D2(512, 32) D2(256, 8) D2(256, 16) D2(256, 32)
  TORCH_CHECK(false, "dec_run: unsupported pass-2 config");
#undef D1
#undef D2
}

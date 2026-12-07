# Host side of bfp8_baseline k6 (bfp8_baseline_k6.cu): DIAGNOSTIC variants k6_dI (never released), k4_c2 with one extra
# cost each (see the .cu header); outputs are correct.
import os
import torch
from hidden_kernels import bfp8_baseline_r1 as R1

HERE = os.path.dirname(os.path.abspath(__file__))
_EXT = None
VARIANTS = [f"k6_d{i}" for i in range(6)]

def ext():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load_inline
        bd = f"{HERE}/build/bfp8_baseline/k6"; os.makedirs(bd, exist_ok=True)
        _EXT = load_inline("hk_bfp8_baseline_k6", cpp_sources="int64_t launch6(int64_t diag, int64_t gu, int64_t h, int64_t hs, "
                           "int64_t M, int64_t n, int64_t ld, int64_t hs_numel, int64_t stream);",
                           cuda_sources=open(f"{HERE}/bfp8_baseline_k6.cu").read(), functions=["launch6"],
                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], build_directory=bd,
                           verbose=False)
    return _EXT

class Variant:
    def __init__(self, variant):
        self.diag = int(variant.split("_d")[1]); assert 0 <= self.diag < 6, variant
    def ext(self):
        return ext()
    def run(self, gu, h8, hs):
        M, n, ld = R1.check_args(gu, h8, hs)
        if n % 256: raise ValueError(f"bfp8_baseline k6: n = {n} must be a multiple of 256")
        if -(-(n // 256) // 4) > 65535: raise ValueError("bfp8_baseline k6: grid too large")
        hs_numel = hs.untyped_storage().nbytes() // 4 - hs.storage_offset()
        err = _EXT.launch6(self.diag, gu.data_ptr(), h8.data_ptr(), hs.data_ptr(), M, n, ld, hs_numel,
                           torch.cuda.current_stream().cuda_stream)
        if err: raise RuntimeError(f"bfp8_baseline k6 d{self.diag}: launch failed or rejected (code {err})")

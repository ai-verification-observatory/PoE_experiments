# Host side of bfp8_baseline k5 (bfp8_baseline_k5.cu; FROZEN once released): k3's VEC-8 warp tiles in a persistent
# grid-stride loop with register prefetch PD tiles ahead; the grid is capped at CPS CTAs per SM (fewer CTAs when the
# problem has fewer tiles, so decode sizes run one tile per warp as k3 does). Variant k5_X = (kernel id, CPS) below.
import os
import torch
from hidden_kernels import bfp8_baseline_r1 as R1

HERE = os.path.dirname(os.path.abspath(__file__))
_EXT = None
# variant: (kernel id in TABLE5 of bfp8_baseline_k5.cu: 0 = 4 warps PD 1, 1 = 4 warps PD 2, 2 = 8 warps PD 1,
#           3 = 4 warps PD 3; CTAs per SM of the persistent grid)
CFG = {"k5_a": (0, 10), "k5_b": (0, 6), "k5_c": (1, 9), "k5_d": (2, 5), "k5_e": (3, 8), "k5_f": (0, 20)}
_NSM = None

def ext():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load_inline
        bd = f"{HERE}/build/bfp8_baseline/k5"; os.makedirs(bd, exist_ok=True)
        _EXT = load_inline("hk_bfp8_baseline_k5", cpp_sources="int64_t launch5(int64_t kid, int64_t max_ctas, int64_t gu, "
                           "int64_t h, int64_t hs, int64_t M, int64_t n, int64_t ld, int64_t hs_numel, int64_t stream);",
                           cuda_sources=open(f"{HERE}/bfp8_baseline_k5.cu").read(), functions=["launch5"],
                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], build_directory=bd,
                           verbose=False)
    return _EXT

def num_sms():
    global _NSM
    if _NSM is None: _NSM = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    return _NSM

def run_cfg(kid, cps, gu, h8, hs):
    M, n, ld = R1.check_args(gu, h8, hs)                 # dtypes, shapes, strides, 16-byte alignment, hs storage size
    if n % 256: raise ValueError(f"bfp8_baseline k5: n = {n} must be a multiple of 256")
    hs_numel = hs.untyped_storage().nbytes() // 4 - hs.storage_offset()
    err = _EXT.launch5(kid, cps * num_sms(), gu.data_ptr(), h8.data_ptr(), hs.data_ptr(), M, n, ld, hs_numel,
                       torch.cuda.current_stream().cuda_stream)
    if err: raise RuntimeError(f"bfp8_baseline k5 kernel {kid}: launch failed or rejected (code {err})")

class Variant:
    # the interface bfp8_baseline.py dispatches through: ext() builds, run(gu, h8, hs) launches
    def __init__(self, variant):
        self.kid, self.cps = CFG[variant]
    def ext(self):
        num_sms(); return ext()
    def run(self, gu, h8, hs):
        run_cfg(self.kid, self.cps, gu, h8, hs)

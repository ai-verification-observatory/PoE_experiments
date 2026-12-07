# Host side of bfp8_baseline k3 (bfp8_baseline_k3.cu; FROZEN once released): k1's row-major warp tiles with VEC = 8 or 16
# at every M and the CTA size as a parameter; the scale as max(amax, 1e-10) * (1/448) in every lane.
import os
import torch
from hidden_kernels import bfp8_baseline_r1 as R1

HERE = os.path.dirname(os.path.abspath(__file__))
_EXT = None
CFG = {"k3_t128v8": 0, "k3_t64v8": 1, "k3_t32v8": 2, "k3_t256v8": 3, "k3_t128v16": 4, "k3_t64v16": 5, "k3_t32v16": 6}

def ext():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load_inline
        bd = f"{HERE}/build/bfp8_baseline/k3"; os.makedirs(bd, exist_ok=True)
        _EXT = load_inline("hk_bfp8_baseline_k3", cpp_sources="int64_t launch3(int64_t cfg, int64_t gu, int64_t h, int64_t hs, "
                           "int64_t M, int64_t n, int64_t ld, int64_t hs_numel, int64_t stream);",
                           cuda_sources=open(f"{HERE}/bfp8_baseline_k3.cu").read(), functions=["launch3"],
                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], build_directory=bd,
                           verbose=False)
    return _EXT

def run_cfg(cfg, gu, h8, hs):
    M, n, ld = R1.check_args(gu, h8, hs)                 # dtypes, shapes, strides, 16-byte alignment, hs storage size
    vec = 16 if cfg >= 4 else 8
    if n % (32 * vec): raise ValueError(f"bfp8_baseline k3: n = {n} must be a multiple of {32 * vec}")
    hs_numel = hs.untyped_storage().nbytes() // 4 - hs.storage_offset()
    err = _EXT.launch3(cfg, gu.data_ptr(), h8.data_ptr(), hs.data_ptr(), M, n, ld, hs_numel,
                       torch.cuda.current_stream().cuda_stream)
    if err: raise RuntimeError(f"bfp8_baseline k3 cfg {cfg}: launch failed or rejected (code {err})")

class Variant:
    # the interface bfp8_baseline.py dispatches through: ext() builds, run(gu, h8, hs) launches
    def __init__(self, variant):
        self.cfg = CFG[variant]
    def ext(self):
        return ext()
    def run(self, gu, h8, hs):
        run_cfg(self.cfg, gu, h8, hs)

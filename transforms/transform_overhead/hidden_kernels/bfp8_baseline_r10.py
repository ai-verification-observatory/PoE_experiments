# Host side of bfp8_baseline k10 (bfp8_baseline_k10.cu; FROZEN once released): k8 / k9 layouts (RP 1 / 2, branch-free)
# with a two-stage radix-4 amax reduction (two shuffle latencies instead of four); WPB warps per CTA, grid order ORD.
# Variant k10_cI = configuration I.
import os
import torch
from hidden_kernels import bfp8_baseline_r1 as R1

HERE = os.path.dirname(os.path.abspath(__file__))
_EXT = None
# configuration id: (warps per CTA, RP, ORD), as TABLE10 in bfp8_baseline_k10.cu
CFG = {0: (4, 1, 0), 1: (4, 1, 1), 2: (4, 2, 0), 3: (4, 2, 1)}
VARIANTS = [f"k10_c{i}" for i in CFG]

def ext():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load_inline
        bd = f"{HERE}/build/bfp8_baseline/k10"; os.makedirs(bd, exist_ok=True)
        _EXT = load_inline("hk_bfp8_baseline_k10", cpp_sources="int64_t launch10(int64_t cfg, int64_t gu, int64_t h, int64_t hs, "
                           "int64_t M, int64_t n, int64_t ld, int64_t hs_numel, int64_t stream);",
                           cuda_sources=open(f"{HERE}/bfp8_baseline_k10.cu").read(), functions=["launch10"],
                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], build_directory=bd,
                           verbose=False)
    return _EXT

def run_cfg(cfg, gu, h8, hs):
    M, n, ld = R1.check_args(gu, h8, hs)                 # dtypes, shapes, strides, 16-byte alignment, hs storage size
    wpb, rp, ord_ = CFG[cfg]
    if n % 256: raise ValueError(f"bfp8_baseline k10 c{cfg}: n = {n} must be a multiple of 256")
    if 4 * M * n >= 2 ** 32: raise ValueError(f"bfp8_baseline k10 c{cfg}: 4 M n >= 2^32 (32-bit offsets)")
    if (n // 128 - 1) * ld + M >= 2 ** 32: raise ValueError(f"bfp8_baseline k10 c{cfg}: scale index range >= 2^32")
    ncb = -(-(n // (256 // rp)) // wpb); nrb = -(-M // rp)
    if (ord_ == 0 and nrb > 65535) or (ord_ == 1 and ncb > 65535):
        raise ValueError(f"bfp8_baseline k10 c{cfg}: grid too large for M = {M}, n = {n}")
    hs_numel = hs.untyped_storage().nbytes() // 4 - hs.storage_offset()
    err = _EXT.launch10(cfg, gu.data_ptr(), h8.data_ptr(), hs.data_ptr(), M, n, ld, hs_numel,
                       torch.cuda.current_stream().cuda_stream)
    if err: raise RuntimeError(f"bfp8_baseline k10 c{cfg}: launch failed or rejected (code {err})")

class Variant:
    # the interface bfp8_baseline.py dispatches through: ext() builds, run(gu, h8, hs) launches
    def __init__(self, variant):
        self.cfg = int(variant.split("_c")[1])
        assert self.cfg in CFG, variant
    def ext(self):
        return ext()
    def run(self, gu, h8, hs):
        run_cfg(self.cfg, gu, h8, hs)

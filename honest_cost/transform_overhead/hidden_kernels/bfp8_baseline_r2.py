# Host side of bfp8_baseline k2 (bfp8_baseline_k2.cu; FROZEN once released): one warp per 128-group, redux.sync amax,
# CTAs of RT rows x CT groups, optional staged (coalesced) scale stores. Variants (all M; VEC = 4 everywhere):
#   k2a  8 warps, RT = 1 (k1's decode layout: 8 consecutive groups of one row per CTA), direct scale stores
#   k2b  8 warps, RT = min(8, next power of two >= M), staged scale stores
#   k2c  4 warps, RT = min(4, next power of two >= M), staged scale stores
import os
import torch
from hidden_kernels import bfp8_baseline_r1 as R1

HERE = os.path.dirname(os.path.abspath(__file__))
_EXT = None
CFG = {"k2a": (0, 8, False), "k2b": (1, 8, True), "k2c": (2, 4, True)}     # variant: (table id, warps, row-blocked)

def ext():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load_inline
        bd = f"{HERE}/build/bfp8_baseline/k2"; os.makedirs(bd, exist_ok=True)
        _EXT = load_inline("hk_bfp8_baseline_k2", cpp_sources="int64_t launch2(int64_t cfg, int64_t rt, int64_t gu, int64_t h, "
                           "int64_t hs, int64_t M, int64_t n, int64_t ld, int64_t hs_numel, int64_t stream);",
                           cuda_sources=open(f"{HERE}/bfp8_baseline_k2.cu").read(), functions=["launch2"],
                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], build_directory=bd,
                           verbose=False)
    return _EXT

def rows_per_cta(M, wpb, blocked):
    if not blocked: return 1
    rt = 1
    while rt < M and rt < wpb: rt *= 2
    return rt

def run(variant, gu, h8, hs):
    M, n, ld = R1.check_args(gu, h8, hs)                 # dtypes, shapes, strides, alignment, hs storage size
    cfg, wpb, blocked = CFG[variant]
    tpr = n // 128
    rt = rows_per_cta(M, wpb, blocked)
    if tpr % (wpb // rt): raise ValueError(f"bfp8_baseline {variant}: n / 128 = {tpr} must be a multiple of {wpb // rt}")
    hs_numel = hs.untyped_storage().nbytes() // 4 - hs.storage_offset()
    err = _EXT.launch2(cfg, rt, gu.data_ptr(), h8.data_ptr(), hs.data_ptr(), M, n, ld, hs_numel,
                       torch.cuda.current_stream().cuda_stream)
    if err: raise RuntimeError(f"bfp8_baseline {variant}: launch failed or rejected (code {err})")

class Variant:
    # the interface bfp8_baseline.py dispatches through (as module R1 offers): ext() builds, run(gu, h8, hs) launches
    def __init__(self, variant):
        assert variant in CFG, variant
        self.variant = variant
    def ext(self):
        return ext()
    def run(self, gu, h8, hs):
        run(self.variant, gu, h8, hs)

# Host side of bfp8_baseline k4 (bfp8_baseline_k4.cu; FROZEN once released): the k3 computation with a lean 2-D grid
# (no integer division), rows per warp RP (1 / 2 / 4, vector scale stores of RP consecutive tokens), grid order ORD
# (0: column blocks fastest, 1: rows fastest) and NT column tiles per warp (ILP). Variant k4_cI = configuration I.
import os
import torch
from hidden_kernels import bfp8_baseline_r1 as R1

HERE = os.path.dirname(os.path.abspath(__file__))
_EXT = None
# configuration id: (warps per CTA, VEC, RP, ORD, NT), as TABLE4 in bfp8_baseline_k4.cu
CFG = {
    0: (4, 8, 1, 0, 1), 1: (8, 4, 1, 0, 1), 2: (4, 8, 1, 1, 1), 3: (8, 4, 1, 1, 1), 4: (4, 8, 2, 0, 1),
    5: (4, 8, 2, 1, 1), 6: (4, 16, 4, 0, 1), 7: (8, 8, 2, 0, 1), 8: (4, 8, 1, 0, 2), 9: (8, 8, 1, 0, 1),
    10: (2, 8, 2, 0, 1), 11: (4, 4, 1, 0, 1), 12: (2, 16, 4, 0, 1), 13: (4, 16, 2, 0, 1), 14: (2, 8, 1, 0, 1),
    15: (4, 8, 2, 0, 2), 16: (8, 8, 1, 1, 1), 17: (2, 8, 1, 1, 1), 18: (8, 8, 2, 1, 1), 19: (2, 8, 2, 1, 1),
    20: (4, 4, 1, 1, 1), 21: (4, 16, 4, 1, 1),
}
VARIANTS = [f"k4_c{i}" for i in CFG]

def ext():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load_inline
        bd = f"{HERE}/build/bfp8_baseline/k4"; os.makedirs(bd, exist_ok=True)
        _EXT = load_inline("hk_bfp8_baseline_k4", cpp_sources="int64_t launch4(int64_t cfg, int64_t gu, int64_t h, int64_t hs, "
                           "int64_t M, int64_t n, int64_t ld, int64_t hs_numel, int64_t stream);",
                           cuda_sources=open(f"{HERE}/bfp8_baseline_k4.cu").read(), functions=["launch4"],
                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], build_directory=bd,
                           verbose=False)
    return _EXT

def run_cfg(cfg, gu, h8, hs):
    M, n, ld = R1.check_args(gu, h8, hs)                 # dtypes, shapes, strides, 16-byte alignment, hs storage size
    wpb, vec, rp, ord_, nt = CFG[cfg]
    seg = 32 // rp * vec
    if n % seg: raise ValueError(f"bfp8_baseline k4 c{cfg}: n = {n} must be a multiple of {seg}")
    nrb = -(-M // rp); ncb = -(-(n // seg) // (wpb * nt))
    if (ord_ == 0 and nrb > 65535) or (ord_ == 1 and ncb > 65535):
        raise ValueError(f"bfp8_baseline k4 c{cfg}: grid too large for M = {M}, n = {n}")
    hs_numel = hs.untyped_storage().nbytes() // 4 - hs.storage_offset()
    err = _EXT.launch4(cfg, gu.data_ptr(), h8.data_ptr(), hs.data_ptr(), M, n, ld, hs_numel,
                       torch.cuda.current_stream().cuda_stream)
    if err: raise RuntimeError(f"bfp8_baseline k4 c{cfg}: launch failed or rejected (code {err})")

class Variant:
    # the interface bfp8_baseline.py dispatches through: ext() builds, run(gu, h8, hs) launches
    def __init__(self, variant):
        self.cfg = int(variant.split("_c")[1])
        assert self.cfg in CFG, variant
    def ext(self):
        return ext()
    def run(self, gu, h8, hs):
        run_cfg(self.cfg, gu, h8, hs)

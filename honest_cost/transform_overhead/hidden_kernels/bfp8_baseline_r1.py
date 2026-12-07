# Host side of bfp8_baseline release k1 (FROZEN once released; new versions go in new files): builds
# bfp8_baseline_k1.cu with load_inline into build/bfp8_baseline/k1 and launches it after host-side checks of shapes,
# dtypes, strides and 16-byte alignment (a bad input raises here instead of reaching the GPU).
import os
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
_EXT = None

def ext():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load_inline
        bd = f"{HERE}/build/bfp8_baseline/k1"; os.makedirs(bd, exist_ok=True)
        _EXT = load_inline("hk_bfp8_baseline_k1", cpp_sources="int64_t launch(int64_t cfg, int64_t gu, int64_t h, int64_t hs, "
                           "int64_t M, int64_t n, int64_t ld, int64_t stream);",
                           cuda_sources=open(f"{HERE}/bfp8_baseline_k1.cu").read(), functions=["launch"],
                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], build_directory=bd,
                           verbose=False)
    return _EXT

def check_args(gu, h8, hs):
    # shapes, dtypes, strides and alignment of the separate-kernel interface; raises instead of launching
    if h8.dim() != 2 or gu.dim() != 2 or hs.dim() != 2: raise ValueError("bfp8_baseline: 2-D tensors expected")
    M, n = h8.shape
    if M < 1 or n % 128: raise ValueError(f"bfp8_baseline: bad shape M={M}, n={n} (n must be a multiple of 128)")
    if gu.dtype != torch.bfloat16 or h8.dtype != torch.float8_e4m3fn or hs.dtype != torch.float32:
        raise ValueError("bfp8_baseline: dtypes must be gu bf16, h8 e4m3, hs float32")
    if tuple(gu.shape) != (M, 2 * n) or not gu.is_contiguous() or not h8.is_contiguous():
        raise ValueError("bfp8_baseline: gu must be contiguous M x 2n and h8 contiguous M x n")
    if tuple(hs.shape) != (M, n // 128) or hs.stride(0) != 1 or hs.stride(1) < M:
        raise ValueError(f"bfp8_baseline: hs must be (M, n/128) with strides (1, ld >= M); got {tuple(hs.shape)} {hs.stride()}")
    if not (gu.is_cuda and h8.is_cuda and hs.is_cuda) or len({gu.device, h8.device, hs.device}) != 1:
        raise ValueError("bfp8_baseline: all tensors on the same CUDA device")
    if gu.data_ptr() % 16 or h8.data_ptr() % 16 or hs.data_ptr() % 4:
        raise ValueError("bfp8_baseline: gu and h8 must be 16-byte aligned, hs 4-byte aligned")
    # the kernel indexes hs up to (n/128 - 1) * ld + M - 1: the storage must hold it
    need = (n // 128 - 1) * hs.stride(1) + M
    if hs.storage_offset() + need > hs.untyped_storage().nbytes() // 4:
        raise ValueError("bfp8_baseline: hs storage too small for its strides")
    return M, n, hs.stride(1)

def config(M, n):
    # 1: 128 threads, 8 elements per lane (prefill, M * n >= 2.5M, n a multiple of 256); 0: 256 threads, 4 per lane
    if n % 256 == 0 and M * n >= 2_500_000: return 1
    return 0

def run(gu, h8, hs):
    M, n, ld = check_args(gu, h8, hs)
    err = _EXT.launch(config(M, n), gu.data_ptr(), h8.data_ptr(), hs.data_ptr(), M, n, ld,
                      torch.cuda.current_stream().cuda_stream)
    if err: raise RuntimeError(f"bfp8_baseline k1: launch failed or rejected (code {err})")

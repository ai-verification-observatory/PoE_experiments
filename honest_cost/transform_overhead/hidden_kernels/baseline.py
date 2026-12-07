# The baseline kernel between the two GEMMs, without any transform (U = V = I): h8 = fp8(clamp(silu(gate) * up / s, +-448)).
# The reference every transform overhead is measured against, so it has to be as fast as the hardware allows.
#
# CUDA C++ kernel (baseline_kernel.cu, compiled with load_inline into build/baseline/kernel):
#   - one warp tile (32 * VEC consecutive elements of a row) per warp, one VEC*2-byte load of gate and of up per lane
#     (16 bytes for VEC = 8), one VEC-byte store; no grid-stride loop
#   - tiles numbered row-major, so the grid sweeps memory front to back (the v0 Triton kernel's (M, n/1024) grid has rows
#     fastest and strides through memory at the row pitch: -4.4% HBM bandwidth in prefill, more in decode)
#   - the scale is loaded after the data loads and folded into the sigmoid's reciprocal, y = (g * rcp(s + s e)) * u,
#     e = 2^(-g log2 e) (ex2.approx / rcp.approx in FP32), cvt.rn.satfinite to e4m3 (= clamp to +-448)
#   - size-based dispatch (all shapes and any M >= 1; M*n < 2^31 tiles):
#       M*n <  2.5M elements (decode, M < ~100-200): 256 threads, 4 elements per lane (spreads the math over more warps)
#       M*n >= 2.5M elements:                        128 threads, 8 elements per lane
#     row lengths that are not a multiple of 128 go to a generic Triton kernel (not used by the 8B / 32B shapes)
# Prefill runs at the streaming ceiling of this traffic pattern measured with trivial math (91.8% / 92.6% of 3.35 TB/s
# at M = 8192 for 8B / 32B; pure reads reach 94-95%); decode is 0.04-0.24 us above trivial-math streaming.
# Variants:
#   v2       default caching for all loads (the honest number: insensitive to what the previous call left in L2)
#   v2_l1na  ld.global.L1::no_allocate for 10M <= M*n <= 30M. Faster by ~4% at 8B M = 1024-2048 / 32B M = 1024 in
#            bench.py only because h8 (<= 30 MB) then stays L2-resident across back-to-back calls on the same buffers,
#            which saves its write-back; with alternating buffers the gain disappears, and above 30M elements it is ~4%
#            slower. Kept for comparison, not as the reference.
import os
import torch, triton, triton.language as tl
from hidden_kernels import common as C

VARIANTS = ["v2", "v2_l1na"]
HERE = os.path.dirname(os.path.abspath(__file__))
_EXT = None

def _ext():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load_inline
        bd = f"{HERE}/build/baseline/kernel"; os.makedirs(bd, exist_ok=True)
        _EXT = load_inline("hk_baseline_kernel", cpp_sources="int64_t launch(int64_t cfg, int64_t gu, int64_t h, int64_t s, "
                           "int64_t M, int64_t n, int64_t stream);", cuda_sources=open(f"{HERE}/baseline_kernel.cu").read(),
                           functions=["launch"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
                           build_directory=bd, verbose=False)
    return _EXT

@triton.jit
def _fallback_kernel(gu_ptr, h_ptr, s_ptr, n, nb, BLOCK: tl.constexpr):
    # generic path for row lengths that are not a multiple of 128 (not used by the 8B / 32B shapes): 1D grid, row-major
    pid = tl.program_id(0); m = (pid // nb).to(tl.int64); offs = (pid % nb) * BLOCK + tl.arange(0, BLOCK); mask = offs < n
    g = tl.load(gu_ptr + m * 2 * n + offs, mask=mask).to(tl.float32)
    u = tl.load(gu_ptr + m * 2 * n + n + offs, mask=mask).to(tl.float32)
    h = g * tl.sigmoid(g) * u / tl.load(s_ptr)
    tl.store(h_ptr + m * n + offs, tl.clamp(h, -448., 448.).to(tl.float8e4nv), mask=mask)

def _config(M, n, l1na):
    # TABLE ids in baseline_kernel.cu: 0 (256 threads, 4 elements per lane), 1 (128 threads, 8 per lane); 3: 1 with the
    # L1::no_allocate loads of v2_l1na (used only for 10M <= M*n <= 30M: prefill sizes whose output fits in L2)
    E = M * n
    if n % 256 == 0 and E >= 2_500_000:
        return 3 if l1na and 10_000_000 <= E <= 30_000_000 else 1
    if n % 128 == 0:
        return 0
    return None

def setup(key, variant):
    assert variant in VARIANTS, variant
    _ext()
    return dict(U=("identity",), V=("identity",), per_token=False, l1na=variant == "v2_l1na")

def run(st, gu, h8, s):
    M, n = h8.shape
    assert gu.shape == (M, 2 * n) and gu.is_contiguous() and h8.is_contiguous()
    if gu.data_ptr() % 16 or h8.data_ptr() % 16:      # the CUDA kernel's 16-byte vector accesses would fault on the GPU
        raise ValueError("baseline: gu and h8 must be 16-byte aligned")
    cfg = _config(M, n, st["l1na"])
    if cfg is None:
        nb = triton.cdiv(n, 1024)
        _fallback_kernel[(M * nb,)](gu, h8, s, n, nb, BLOCK=1024)
        return
    err = _EXT.launch(cfg, gu.data_ptr(), h8.data_ptr(), s.data_ptr(), M, n, torch.cuda.current_stream().cuda_stream)
    if err: raise RuntimeError(f"baseline kernel launch failed: CUDA error {err}")

# Shared harness for the BLOCK-SCALED FP8 run (see README.md): the format, its exact reference, scale layout, floor
# model, input generation and the provisional baseline kernel.
#
# Format (Qwen's published FP8 / DeepSeek-V3 scheme): weights E4M3 with one FP32 scale per 128 x 128 block; activations
# E4M3 with one FP32 scale per token and per group of 128 consecutive channels ("1 x 128"), computed dynamically:
#     for token t, group g (channels 128g .. 128g+127):  s[t, g] = max(amax_g |y|, AMAX_MIN) / 448,
#                                                        q[t, j] = fp8_e4m3(clamp(y[t, j] / s[t, g], -448, 448))
# The kernel between the two MLP GEMMs writes h as q (M x n, float8_e4m3fn, row-major) plus the scales hs: an FP32 tensor
# of logical shape (M, n/128) stored token-major ("M-major", as the down GEMM's TMA reads it): element (t, g) lives at
# hs.data_ptr() + (g * ld + t) floats, ld = hs.stride(1) >= M. Kernels must honour the given ld.
import math
import torch, triton, triton.language as tl
from hidden_kernels import common as C

DEV, F8 = C.DEV, C.F8
MODELS, MS, CHECK_MS = C.MODELS, C.MS, C.CHECK_MS
GROUP = 128
AMAX_MIN = 1e-10
BYTES_PER_ELEM = 4 + 1 + 4 / GROUP          # read gate|up (BF16), write h (FP8) and one FP32 scale per 128 elements

def ld_for(M):
    return (M + 3) // 4 * 4                 # 16-byte aligned columns (TMA); any ld >= M is legal for kernels

def empty_hs(M, n, fill_nan=True):
    # the scale tensor: logical (M, n/128), token-major with ld = ld_for(M); NaN-filled so unwritten scales fail
    ld = ld_for(M)
    buf = torch.empty((n // GROUP) * ld, device=DEV, dtype=torch.float32)
    if fill_nan: buf.fill_(float("nan"))
    return buf.as_strided((M, n // GROUP), (1, ld))

def empty_h8(M, n, fill_nan=True):
    h8 = torch.empty(M, n, device=DEV, dtype=F8)
    if fill_nan: h8.view(torch.uint8).fill_(0x7F)
    return h8

def quant_groups(y):
    # reference quantisation of y (M x n, any float dtype) into (q FP8 M x n, s FP32 M x n/128), exactly the rule above
    M, n = y.shape
    yg = y.float().reshape(M, n // GROUP, GROUP)
    s = yg.abs().amax(-1).clamp(min=AMAX_MIN) / 448
    q = (yg / s[..., None]).clamp(-448, 448).to(F8).reshape(M, n)
    return q, s

def dequant(h8, hs):
    M, n = h8.shape
    return (h8.float().reshape(M, n // GROUP, GROUP) * hs.float()[..., None]).reshape(M, n)

def reference(gu, U, V):
    return C.reference(gu, U, V)            # exact float32 y = (silu(gate @ U) * (up @ U)) @ V, before quantisation

def errors(h8, hs, ref):
    # relative L2 error of the dequantised output (whole output, worst token) and the worst relative deviation of the
    # written scales from max(amax, AMAX_MIN)/448 of the exact reference (the scales must be the declared ones, up to the
    # kernel's own arithmetic; 2% allows BF16 transform factors)
    out = dequant(h8, hs)
    if not (bool(torch.isfinite(out).all()) and bool(torch.isfinite(hs).all())):
        return float("inf"), float("inf"), float("inf")
    d = out - ref
    e = (d.norm() / ref.norm()).item()
    et = (d.norm(dim=1) / ref.norm(dim=1).clamp(min=1e-30)).max().item()
    _, s_ref = quant_groups(ref)
    es = ((hs.float() - s_ref).abs() / s_ref).max().item()
    return e, et, es

TOL, TOL_TOKEN, TOL_SCALE = 0.035, 0.06, 0.02

def floors(M, n, cU, cV, per_token=False):
    # the separate-kernel floor model of common.floors with the block format's traffic (5.03 bytes per element)
    flops_per_elem = 2 * (2 * cU + cV)
    mem = M * n * BYTES_PER_ELEM / C.HBM_BW
    comp = M * n * flops_per_elem / C.BF16_FLOPS
    out = dict(floor_mem_us=mem * 1e6, floor_comp_us=comp * 1e6)
    fl = max(mem, comp)
    if per_token:
        per_sm = math.ceil(M / C.NUM_SMS) * n * flops_per_elem / (C.BF16_FLOPS / C.NUM_SMS)
        out["floor_per_sm_us"] = per_sm * 1e6; fl = max(fl, per_sm)
    out["floor_us"] = fl * 1e6
    out["floor_extra_us"] = (fl - mem) * 1e6
    return out

# ---------------- inputs of the fused setting (the gate/up GEMM's operands) ----------------
def quant_weight_blocks(W):
    # W (N x K, float) -> (W8 FP8 N x K, Ws FP32 N/128 x K/128): one scale per 128 x 128 block, amax / 448
    N, K = W.shape
    Wb = W.float().reshape(N // 128, 128, K // 128, 128)
    s = (Wb.abs().amax((1, 3)) / 448).clamp(min=1e-12)
    return (Wb / s[:, None, :, None]).clamp(-448, 448).to(F8).reshape(N, K), s.contiguous()

def dequant_weight_blocks(W8, Ws):
    N, K = W8.shape
    return (W8.float().reshape(N // 128, 128, K // 128, 128) * Ws[:, None, :, None]).reshape(N, K)

def make_gu(M, n, seed=0):
    return C.make_gu(M, n, seed)

# ---------------- the provisional baseline kernel (no transform): SiLU * up, then 1 x 128 dynamic quantisation ----------
# A simple Triton kernel; the efficient one is bfp8_baseline.py;
# every bench run times all available baselines in the same job and takes the fastest correct one as the fair baseline.
@triton.jit
def _base_tri_kernel(gu_ptr, h_ptr, hs_ptr, n, ld, BLOCK: tl.constexpr, GROUP_: tl.constexpr):
    m = tl.program_id(0); pid = tl.program_id(1)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    g = tl.load(gu_ptr + m * 2 * n + offs).to(tl.float32)
    u = tl.load(gu_ptr + m * 2 * n + n + offs).to(tl.float32)
    h = g / (1.0 + tl.exp(-g)) * u
    hg = tl.reshape(h, (BLOCK // GROUP_, GROUP_))
    s = tl.maximum(tl.max(tl.abs(hg), axis=1), 1e-10) / 448.0
    q = tl.clamp(hg / s[:, None], -448.0, 448.0).to(tl.float8e4nv)
    tl.store(h_ptr + m * n + pid * BLOCK + tl.reshape(tl.arange(0, BLOCK), (BLOCK // GROUP_, GROUP_)), q)
    gidx = pid * (BLOCK // GROUP_) + tl.arange(0, BLOCK // GROUP_)
    tl.store(hs_ptr + gidx * ld + m, s)

def base_tri(gu, h8, hs):
    M, n = h8.shape
    assert n % 1024 == 0 and gu.shape == (M, 2 * n) and gu.is_contiguous() and h8.is_contiguous()
    assert hs.shape == (M, n // GROUP) and hs.stride(0) == 1 and hs.stride(1) >= M
    _base_tri_kernel[(M, n // 1024)](gu, h8, hs, n, hs.stride(1), BLOCK=1024, GROUP_=GROUP)

# ---------------- bring-up (staged first runs) ----------------
# Every bfp8 module's source is fingerprinted (all files hidden_kernels/MODULE.py and hidden_kernels/MODULE_*, sorted by
# name, notes excluded); the fingerprint goes into the result rows. New or changed code should first run in the benches'
# --bringup mode (staged smallest inputs first, one launch at a time, sync + error flag after each, stop at the first
# failure), optionally under compute-sanitizer (set HK_SANITIZE=1 there: it shrinks the slowest cases). On the original
# cluster a clean sanitizer pass was recorded in a ledger and timing refused without one; that gate is not part of this
# repository: ledger_record only reports the pass, and ledger_ok always allows.
import glob as _glob, hashlib as _hashlib, json as _json, os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))

def module_files(module):
    fs = [_os.path.join(_HERE, f"{module}.py")] + _glob.glob(_os.path.join(_HERE, f"{module}_*"))
    skip = lambda f: f.endswith("_notes.md") or f.endswith("_release.py") or _os.path.basename(f).startswith((f"{module}_bench", f"{module}_selftest"))
    return sorted(f for f in fs if _os.path.isfile(f) and not skip(f))

def module_hash(module):
    h = _hashlib.sha256()
    for f in module_files(module):
        with open(f, "rb") as fh: h.update(fh.read())
    return h.hexdigest()

def ledger_record(module, variant, model, job):
    print(f"   BRINGUP PASS: {module} {variant} {model} (source {module_hash(module)[:12]})", flush=True)

def ledger_ok(module, variant, model, h=None):
    return True

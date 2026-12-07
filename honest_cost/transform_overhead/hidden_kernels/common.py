# Shared harness for the honest prover's online hidden-side transform in a Qwen3 MLP (see README.md): shapes, H100 peaks,
# the floor model, transform specs and their exact reference, input generation, timing, and the frozen baseline kernel
# (SiLU * up -> FP8, no transform) that every transform kernel is timed against. Do not edit (shared by all kernels).
import math, time
import torch, triton, triton.language as tl

DEV = "cuda"
F8 = torch.float8_e4m3fn
MODELS = {"8B": dict(d=4096, n=12288), "32B": dict(d=5120, n=25600)}   # hidden size d, MLP width n
MS = (1, 8, 16, 64, 256, 2048, 8192)                                      # tokens per forward: decode batches, then prefill
CHECK_MS = (1, 3, 8, 37, 300, 2048, 8192)                                 # odd sizes test the tails; large ones the prefill configs

# H100 80GB HBM3 SXM peaks
HBM_BW = 3.35e12            # bytes/s
BF16_FLOPS = 989.4e12       # dense tensor-core FLOP/s
FP8_FLOPS = 1978.9e12
NUM_SMS = 132
BYTES_PER_ELEM = 5          # the kernel between the GEMMs reads gate and up (BF16) and writes h (FP8): 5 bytes per element

# ---------------- floor model ----------------
def floors(M, n, cU, cV, per_token=False):
    # Floor of the kernel between the two GEMMs, in microseconds. Memory: 5 bytes per hidden element at peak HBM bandwidth.
    # Compute: un-rotating gate and up (cU multiply-adds per element each) and rotating h (cV) at peak BF16 tensor-core
    # rate. per_token: a design in which one SM must transform a whole token (full mixing over n) also has a per-SM floor,
    # binding at small M (ceil(M / 132) tokens per SM, each at 1/132 of the peak).
    flops_per_elem = 2 * (2 * cU + cV)
    mem = M * n * BYTES_PER_ELEM / HBM_BW
    comp = M * n * flops_per_elem / BF16_FLOPS
    out = dict(floor_mem_us=mem * 1e6, floor_comp_us=comp * 1e6)
    fl = max(mem, comp)
    if per_token:
        per_sm = math.ceil(M / NUM_SMS) * n * flops_per_elem / (BF16_FLOPS / NUM_SMS)
        out["floor_per_sm_us"] = per_sm * 1e6; fl = max(fl, per_sm)
    out["floor_us"] = fl * 1e6
    out["floor_extra_us"] = (fl - mem) * 1e6           # floor of the time over the baseline kernel's own floor
    return out

# ---------------- transforms ----------------
# A transform T (n x n orthogonal) acts on a row vector: y = x @ T. Specs:
#   ("identity",)                    T = I
#   ("block", B)                     T = blockdiag(B, ..., B), B (b x b): y[jb:(j+1)b] = x[jb:(j+1)b] @ B
#   ("kron", [F1, ..., Fk])          T = F1 (x) F2 (x) ... (x) Fk (torch.kron order), sum of dims' product = n: with x viewed
#                                    row-major as an m1 x ... x mk array X, y = X contracted with F1 on axis 1, F2 on axis 2,
#                                    ... (for k = 2: Y = F1^T X F2)
# Matrices in specs are float64 on the GPU. Multiply-adds per element when every factor is applied as a dense matmul:
# block b; kron sum(m_j). Declare the finest factorisation your kernel actually applies (e.g. H_1024 as H_32 (x) H_32).
def spec_cost(spec):
    if spec[0] == "identity": return 0
    if spec[0] == "block": return spec[1].shape[0]
    if spec[0] == "kron": return sum(f.shape[0] for f in spec[1])
    raise ValueError(spec[0])

def spec_dims(spec):
    if spec[0] == "identity": return []
    if spec[0] == "block": return [spec[1].shape[0]]
    return [f.shape[0] for f in spec[1]]

def is_hadamard(F):
    m = F.shape[0]
    return bool(((F.abs() - m ** -0.5).abs() < 1e-9).all())

def validate_spec(spec, n):
    # orthogonal factors, dimensions consistent with n
    mats = [] if spec[0] == "identity" else [spec[1]] if spec[0] == "block" else list(spec[1])
    if spec[0] == "block": assert n % spec[1].shape[0] == 0, "block size must divide n"
    if spec[0] == "kron": assert math.prod(f.shape[0] for f in mats) == n, "factor sizes must multiply to n"
    for F in mats:
        assert F.dtype == torch.float64 and F.shape[0] == F.shape[1], "factors: square float64"
        err = (F.T @ F - torch.eye(F.shape[0], dtype=F.dtype, device=F.device)).abs().max().item()
        assert err < 1e-9, f"factor of size {F.shape[0]} is not orthogonal (max |F^T F - I| = {err:.1e})"

def apply_spec(x, spec):
    # y = x @ T along the last dimension of x (M x n), in x's dtype
    if spec[0] == "identity": return x
    if spec[0] == "block":
        B = spec[1].to(x.dtype); b = B.shape[0]
        return (x.reshape(x.shape[0], -1, b) @ B).reshape(x.shape)
    fs = [f.to(x.dtype) for f in spec[1]]
    y = x.reshape(x.shape[0], *[f.shape[0] for f in fs])
    for ax, f in enumerate(fs):
        y = torch.tensordot(y, f, dims=([ax + 1], [0])).movedim(-1, ax + 1)
    return y.reshape(x.shape)

def reference(gu, U, V):
    # the exact computation in float32: y = (silu(gate @ U) * (up @ U)) @ V, before quantisation
    n = gu.shape[1] // 2
    g = apply_spec(gu[:, :n].float(), U); u = apply_spec(gu[:, n:].float(), U)
    return apply_spec(torch.nn.functional.silu(g) * u, V)

def make_gu(M, n, seed=0):
    # the gate|up GEMM's output (M x 2n, BF16); values are irrelevant for timing
    g = torch.Generator(device=DEV).manual_seed(seed)
    return torch.randn(M, 2 * n, device=DEV, dtype=torch.bfloat16, generator=g)

def static_scale(y):
    return (y.float().abs().amax() / 448).clamp(min=1e-12).reshape(1)

# the constructors live in common/transforms.py (shared with honest_cost/quality_neuron_side and the declared table)
from common.transforms import haar, sylvester, paley1  # noqa: E402,F401

# ---------------- timing ----------------
def reps_for(M):
    # calls per captured graph: back to back, as kernels run inside a model's CUDA graph (amortises the graph launch,
    # which would otherwise dominate a few-microsecond decode kernel)
    return 20 if M <= 256 else 4 if M <= 2048 else 1

def bench_graphs(fns, iters, rounds=9, reps=1, warmup_ms=200):
    # each fn captured `reps` times in its own CUDA graph (fns must be capturable: no host syncs; autotuning happens in the
    # 3 warm-up calls before capture); the GPU is kept busy for warmup_ms first (clocks ramp up from idle); rounds
    # interleave the fns; returns {name: (median us per call, spread = (max-min)/median)}
    graphs = {}
    for name, fn in fns.items():
        for _ in range(3): fn()
        torch.cuda.synchronize(); g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(reps): fn()
        graphs[name] = g
    t0 = time.perf_counter()
    while (time.perf_counter() - t0) * 1000 < warmup_ms:
        for g in graphs.values(): g.replay()
        torch.cuda.synchronize()
    times = {name: [] for name in fns}
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(rounds):
        for name, g in graphs.items():
            g.replay(); torch.cuda.synchronize(); e0.record()
            for _ in range(iters): g.replay()
            e1.record(); torch.cuda.synchronize(); times[name].append(e0.elapsed_time(e1) * 1000 / (iters * reps))
    out = {}
    for name, t in times.items():
        t = sorted(t); med = t[len(t) // 2]; out[name] = (med, (t[-1] - t[0]) / med)
    return out

# ---------------- the frozen baseline kernel (v0): h8 = fp8(silu(gate) * up / s), no transform ----------------
@triton.jit
def _baseline_v0_kernel(gu_ptr, h_ptr, s_ptr, n, BLOCK: tl.constexpr):
    m = tl.program_id(0); offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK); mask = offs < n
    g = tl.load(gu_ptr + m * 2 * n + offs, mask=mask).to(tl.float32)
    u = tl.load(gu_ptr + m * 2 * n + n + offs, mask=mask).to(tl.float32)
    h = g * tl.sigmoid(g) * u
    tl.store(h_ptr + m * n + offs, tl.clamp(h / tl.load(s_ptr), -448., 448.).to(tl.float8e4nv), mask=mask)

def baseline_v0(gu, h8, s):
    M, n = h8.shape
    _baseline_v0_kernel[(M, triton.cdiv(n, 1024))](gu, h8, s, n, BLOCK=1024)

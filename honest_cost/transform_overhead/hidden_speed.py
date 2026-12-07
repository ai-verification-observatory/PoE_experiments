# What the hidden-side transform costs the honest prover, in Qwen3 MLPs (8B, 32B): block-diagonal Haar against Hadamard,
# alone and together. One MLP forward of layer LAYER on M tokens (decode and prefill) with the online un-rotation of the
# gate and up outputs before SiLU and the rotation of h before down_proj, against the plain MLP. The transforms' other
# side is folded into the weights offline, which leaves the GEMMs' shapes and cost unchanged, so the GEMMs run on the
# real BF16 master weights, quantised.
# The baseline is the fastest realistic FP8 MLP: cuBLAS FP8 GEMMs with one scale per tensor and fast accumulation
# (torch._scaled_mm; as fast as DeepGEMM's block-scaled kernel that SGLang runs for Qwen3-FP8, and SGLang's CUTLASS
# kernel, within ~5% on these shapes; cuBLAS with row-wise scales is up to 1.9x slower in decode), the input already in
# FP8 (its quantisation belongs to the preceding norm), SiLU * up quantising h to FP8 in the same kernel (static scale):
# three kernels. A variant that adds kernels after SiLU pays its own quantisation pass.
#   off the shelf: Hadamard: Dao-AILab's fast_hadamard_transform (8B: 12288 = 12 * 1024 in one kernel; 32B: 25600 =
#                  25 * 1024: the power-of-two transform, then a dense 25 x 25 orthogonal factor via cuBLAS, as QuaRot does
#                  for widths without a Hadamard kernel). Block-diagonal: a cuBLAS GEMM on the b-wide view.
#   own kernel:    the block transform fused with SiLU (un-rotate gate and up, SiLU * up, rotate h; Triton, b <= 128),
#                  which no library has.
# Random signs (and permutations) of the transforms cost nothing online: on the gate/up side they fold into the row-wise
# weight scales, on the h side into the up rows (per-neuron sign symmetry), so they are left out.
#   python hidden_speed.py check | <8B|32B>
import os, sys, json, glob
import torch, triton, triton.language as tl
from safetensors import safe_open
try: from fast_hadamard_transform import fast_hadamard_transform_interface as fht    # the 12N variant lives here
except ImportError: fht = None

MODELS = {  # repo, d, n (MLP width)
    "8B": ("Qwen/Qwen3-8B", 4096, 12288),
    "32B": ("Qwen/Qwen3-32B", 5120, 25600)}
LAYER = 18
BLOCKS = (32, 64, 128, 256, 512, 1024)
FUSED = (32, 64, 128)                 # block sizes the fused kernel holds in one tile
BOTH = (64, 128, 512)                 # block sizes also run on top of the Hadamard
MS_ = (1, 16, 64, 256, 2048, 8192)    # tokens per forward: decode batches, then prefill
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("HSPEED_OUT", f"{HERE}/hidden_speed_results")
DEV = "cuda"
F8 = torch.float8_e4m3fn

def load_mlp(key):
    # layer LAYER's MLP weights of the BF16 master, from the local HF cache
    repo = MODELS[key][0]
    from common.paths import snapshot
    snap = snapshot(repo)                                        # under <POE_MODEL_CACHE>
    idx = json.load(open(f"{snap}/model.safetensors.index.json"))["weight_map"]
    w = {}
    for p in ("gate_proj", "up_proj", "down_proj"):
        name = f"model.layers.{LAYER}.mlp.{p}.weight"
        with safe_open(f"{snap}/{idx[name]}", "pt") as f: w[p] = f.get_tensor(name).to(DEV)
    return w

def haar(b, seed):
    g = torch.Generator().manual_seed(seed)
    Q, R = torch.linalg.qr(torch.randn(b, b, generator=g, dtype=torch.float64))
    return (Q * torch.sign(torch.diagonal(R))).to(DEV).contiguous()     # QR returns Q column-major

def fp8_tensor(W):
    # FP8 with one scale per tensor (for cuBLAS): codes and the scale as a 1-element tensor
    s = (W.float().abs().amax() / 448).clamp(min=1e-12)
    return (W.float() / s).clamp(-448, 448).to(F8), s.reshape(1).float()

def gemm8(a8, sa, w8, sw, out):
    # out = (a8 sa) (w8 sw)^T on the FP8 tensor cores (cuBLAS), fast accumulation
    torch._scaled_mm(a8, w8.t(), scale_a=sa, scale_b=sw, out_dtype=torch.bfloat16, out=out, use_fast_accum=True)

class Hadamard:
    # orthogonal Hadamard transform along the last dimension (n), applied row by row
    def __init__(self, n, seed=1):
        self.n = n
        if n % 12 == 0 and (n // 12) & (n // 12 - 1) == 0:                     # 12 * 2^k: one kernel
            self.L, self.Q = n, None
        else:                                                                  # m * 1024: H_1024, then a dense m x m
            self.L = 1024; m = n // 1024; assert m * 1024 == n
            self.Q = haar(m, seed).to(torch.bfloat16)
    def __call__(self, x):
        rows = x.reshape(-1, self.L)
        if self.Q is None: return fht.hadamard_transform_12N(rows, scale=self.n ** -0.5).view(x.shape)
        y = fht.hadamard_transform(rows, scale=self.L ** -0.5).view(-1, self.n // self.L, self.L)
        return torch.matmul(self.Q, y).view(x.shape)

# ---------------- kernels (own) ----------------
@triton.jit
def silu_mul_kernel(gu_ptr, h_ptr, s_ptr, n, BLOCK: tl.constexpr, OUT_FP8: tl.constexpr):
    # h = silu(gate) * up, gate|up as the GEMM wrote them. OUT_FP8: h quantised to FP8 with the static activation scale
    # s in the same kernel (the baseline's only kernel between its two GEMMs)
    m = tl.program_id(0); offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK); mask = offs < n
    g = tl.load(gu_ptr + m * 2 * n + offs, mask=mask).to(tl.float32)
    u = tl.load(gu_ptr + m * 2 * n + n + offs, mask=mask).to(tl.float32)
    h = g * tl.sigmoid(g) * u
    if OUT_FP8: tl.store(h_ptr + m * n + offs, tl.clamp(h / tl.load(s_ptr), -448., 448.).to(tl.float8e4nv), mask=mask)
    else: tl.store(h_ptr + m * n + offs, h.to(tl.bfloat16), mask=mask)

@triton.jit
def q8s_kernel(x_ptr, q_ptr, s_ptr, N, BLOCK: tl.constexpr):
    # FP8 with the static scale s, elementwise: the extra pass of a variant whose last kernel writes BF16
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK); mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask).to(tl.float32)
    tl.store(q_ptr + offs, tl.clamp(x / tl.load(s_ptr), -448., 448.).to(tl.float8e4nv), mask=mask)

@triton.autotune(configs=[triton.Config(dict(BM=bm), num_warps=w) for bm in (16, 32, 64) for w in (4, 8)],
                 key=["M", "n", "BLK"])
@triton.jit
def fused_kernel(x_ptr, t1_ptr, t2_ptr, y_ptr, s_ptr, M, n, BLK: tl.constexpr, BK: tl.constexpr, OUT_FP8: tl.constexpr,
                 BM: tl.constexpr):
    # the block transform fused with SiLU, one shared BLK x BLK block per transform: x = [gate | up] (M x 2n) as the
    # GEMM wrote it; y = (silu(gate @ blockdiag(T1)) * (up @ blockdiag(T1))) @ blockdiag(T2), one block per program.
    # OUT_FP8: y quantised to FP8 with the static scale s, as the baseline's SiLU kernel does
    rm = tl.program_id(0) * BM + tl.arange(0, BM); mm = rm < M
    b0 = tl.program_id(1) * BLK; cl = tl.arange(0, BLK)
    ag = tl.zeros((BM, BLK), tl.float32); au = tl.zeros((BM, BLK), tl.float32)
    for k0 in range(0, BLK, BK):
        kk = b0 + k0 + tl.arange(0, BK)
        t = tl.load(t1_ptr + (k0 + tl.arange(0, BK))[:, None] * BLK + cl[None, :])
        ag += tl.dot(tl.load(x_ptr + rm[:, None] * 2 * n + kk[None, :], mask=mm[:, None], other=0.), t)
        au += tl.dot(tl.load(x_ptr + rm[:, None] * 2 * n + n + kk[None, :], mask=mm[:, None], other=0.), t)
    h = (ag * tl.sigmoid(ag) * au).to(tl.bfloat16)
    y = tl.dot(h, tl.load(t2_ptr + cl[:, None] * BLK + cl[None, :]))
    if OUT_FP8:
        y = tl.clamp(y / tl.load(s_ptr), -448., 448.).to(tl.float8e4nv)
    tl.store(y_ptr + rm[:, None] * n + (b0 + cl)[None, :], y.to(y_ptr.dtype.element_ty), mask=mm[:, None])

def silu_mul(gu, h, s=None):
    M, n = h.shape
    silu_mul_kernel[(M, triton.cdiv(n, 1024))](gu, h, s if s is not None else gu, n, BLOCK=1024, OUT_FP8=h.dtype == F8)

def q8s(x, q, s):
    N = x.numel(); q8s_kernel[(triton.cdiv(N, 4096),)](x, q, s, N, BLOCK=4096)

def fused(gu, T1, T2, h, s=None):
    M, n = h.shape; b = T1.shape[0]
    fused_kernel[lambda meta: (triton.cdiv(M, meta["BM"]), n // b)](gu, T1, T2, h, s if s is not None else gu, M, n,
                                                                    BLK=b, BK=min(b, 64), OUT_FP8=h.dtype == F8)

def blockmm(x, T, y):
    # off the shelf: x @ blockdiag(T) as one cuBLAS GEMM on the b-wide view
    b = T.shape[0]; torch.mm(x.view(-1, b), T, out=y.view(-1, b))

# ---------------- timing ----------------
def bench_graphs(fns, iters, rounds=9):
    # each fn captured in its own CUDA graph; rounds interleave the fns; median time per call in microseconds
    graphs = {}
    for name, fn in fns.items():
        for _ in range(3): fn()                       # compile, autotune and warm up outside the capture
        torch.cuda.synchronize(); g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g): fn()
        graphs[name] = g
    times = {name: [] for name in fns}
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(rounds):
        for name, g in graphs.items():
            g.replay(); torch.cuda.synchronize(); e0.record()
            for _ in range(iters): g.replay()
            e1.record(); torch.cuda.synchronize(); times[name].append(e0.elapsed_time(e1) * 1000 / iters)
    return {name: sorted(t)[len(t) // 2] for name, t in times.items()}

def env():
    return dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, triton=triton.__version__,
                fht="1.1.0 (Dao-AILab, built for sm_90)" if fht is not None else None, job=os.environ.get("SLURM_JOB_ID", "local"), layer=LAYER)

# ---------------- the benchmark ----------------
def run(key):
    _, d, n = MODELS[key]
    w = load_mlp(key)
    Wgu = torch.cat([w["gate_proj"], w["up_proj"]], 0); Wd = w["down_proj"]; del w
    W8gu, sgu = fp8_tensor(Wgu); W8d, sd = fp8_tensor(Wd)
    blocks = {b: (haar(b, 10 + b).to(torch.bfloat16), haar(b, 20 + b).to(torch.bfloat16)) for b in BLOCKS}
    had = Hadamard(n) if fht is not None else None
    if had is None: print("fast_hadamard_transform not installed: Hadamard variants skipped", flush=True)
    path = f"{OUT}/honest.jsonl"; os.makedirs(OUT, exist_ok=True)
    for M in MS_:
        x = torch.randn(M, d, device=DEV, dtype=torch.bfloat16)
        x8, sx = fp8_tensor(x)                                  # the input arrives in FP8 (the preceding norm's job)
        gu = torch.empty(M, 2 * n, device=DEV, dtype=torch.bfloat16); gu2 = torch.empty_like(gu)
        h = torch.empty(M, n, device=DEV, dtype=torch.bfloat16); h2 = torch.empty_like(h)
        h8 = torch.empty(M, n, device=DEV, dtype=F8); y = torch.empty(M, d, device=DEV, dtype=torch.bfloat16)
        gemm8(x8, sx, W8gu, sgu, gu); silu_mul(gu, h)           # one forward sets the static activation scale of h
        sh = (h.float().abs().amax() / 448).clamp(min=1e-12).reshape(1)
        up = lambda: gemm8(x8, sx, W8gu, sgu, gu)
        down = lambda: gemm8(h8, sh, W8d, sd, y)
        def tail(hh): q8s(hh, h8, sh); down()                   # last kernel wrote BF16: a quantisation pass, then down
        fns = {"base": lambda: (up(), silu_mul(gu, h8, sh), down()),
               "gemms_only": lambda: (up(), down()),
               "base_bf16": lambda: (torch.mm(x, Wgu.t(), out=gu), silu_mul(gu, h), torch.mm(h, Wd.t(), out=y))}
        for b in BLOCKS:
            T1, T2 = blocks[b]
            fns[f"blk{b}"] = lambda T1=T1, T2=T2: (up(), blockmm(gu, T1, gu2), silu_mul(gu2, h), blockmm(h, T2, h2), tail(h2))
            if b in FUSED: fns[f"blk{b}_fused"] = lambda T1=T1, T2=T2: (up(), fused(gu, T1, T2, h8, sh), down())
        if had is not None:
            gu_had = lambda: had(gu.view(2 * M, n)).view(M, 2 * n)
            fns["had"] = lambda: (up(), silu_mul(gu_had(), h), tail(had(h)))
            for b in BOTH:                             # un-rotation: Hadamard, then the block; rotation: block, then Hadamard
                T1, T2 = blocks[b]
                fns[f"had+blk{b}"] = lambda T1=T1, T2=T2: (
                    up(), blockmm(gu_had(), T1, gu2), silu_mul(gu2, h), blockmm(h, T2, h2), tail(had(h2)))
                if b in FUSED:
                    fns[f"had+blk{b}_fused"] = lambda T1=T1, T2=T2: (up(), fused(gu_had(), T1, T2, h), tail(had(h)))
        t = bench_graphs(fns, iters=50 if M <= 256 else 10)
        # the H100's floor for this MLP: FP8 weights at peak HBM bandwidth (3.35 TB/s), or FLOPs at peak FP8 (1979 TFLOPS)
        floor = max(3 * d * n / 3.35e6, 2 * M * 3 * d * n / 1979e6)
        for name, us in t.items():
            with open(path, "a") as f:
                f.write(json.dumps(dict(model=key, d=d, n=n, M=M, variant=name, us=us, extra_us=us - t["base"],
                                        overhead=us / t["base"] - 1, base_us=t["base"], floor_us=floor,
                                        base_bf16_us=t["base_bf16"], **env())) + "\n")
        print(f"{key} M={M:5d}  MLP {t['base']:7.1f} us = {t['base'] / floor:.2f}x the H100 floor (GEMMs alone "
              f"{t['gemms_only']:.1f}; BF16 MLP {t['base_bf16']:.1f})  " +
              "  ".join(f"{k} {100 * (v / t['base'] - 1):+.1f}%" for k, v in t.items() if k not in ("base", "base_bf16", "gemms_only")),
              flush=True)
        del x, x8, gu, gu2, h, h2, h8, y; torch.cuda.empty_cache()

def check():
    # the transform paths against torch, at both models' widths
    ok = True
    def rel(a, b): return ((a.float() - b.float()).norm() / b.float().norm()).item()
    def report(name, e, tol):
        nonlocal ok; ok &= e < tol; print(f"  {name:30s} rel err {e:.2e}  {'ok' if e < tol else 'FAIL'}")
    torch.manual_seed(0); silu = torch.nn.functional.silu
    for key in ("8B", "32B"):
        _, d, n = MODELS[key]; M = 37
        gu = torch.randn(M, 2 * n, device=DEV, dtype=torch.bfloat16); h = torch.empty(M, n, device=DEV, dtype=torch.bfloat16)
        g, u = gu.float()[:, :n], gu.float()[:, n:]
        silu_mul(gu, h); report(f"{key} silu_mul", rel(h, silu(g) * u), 1e-2)
        s = (h.float().abs().amax() / 448).reshape(1); h8 = torch.empty(M, n, device=DEV, dtype=F8)
        silu_mul(gu, h8, s); report(f"{key} silu_mul -> FP8", rel(h8.float() * s, silu(g) * u), 5e-2)
        q8s(h, h8, s); report(f"{key} static FP8 quantisation", rel(h8.float() * s, h.float()), 5e-2)
        x = torch.randn(M, d, device=DEV, dtype=torch.bfloat16); x8, sx = fp8_tensor(x); W8, sw = fp8_tensor(torch.randn(64, d, device=DEV))
        y = torch.empty(M, 64, device=DEV, dtype=torch.bfloat16); gemm8(x8, sx, W8, sw, y)
        report(f"{key} cuBLAS FP8 GEMM", rel(y, (x8.float() * sx) @ (W8.float() * sw).t()), 1e-2)
        for b in BLOCKS:
            T1, T2 = haar(b, 10 + b).to(torch.bfloat16), haar(b, 20 + b).to(torch.bfloat16)
            bd = lambda z, T: (z.reshape(-1, b) @ T.float()).reshape(z.shape)
            out = torch.empty_like(gu); blockmm(gu, T1, out); report(f"{key} blk{b} cuBLAS", rel(out, bd(gu.float(), T1)), 1e-2)
            if b in FUSED:
                ref = bd(silu(bd(g, T1)) * bd(u, T1), T2)
                fused(gu, T1, T2, h); report(f"{key} blk{b} fused", rel(h, ref), 3e-2)
                s = (ref.abs().amax() / 448).reshape(1); fused(gu, T1, T2, h8, s)
                report(f"{key} blk{b} fused -> FP8", rel(h8.float() * s, ref), 6e-2)
        if fht is not None:                            # orthogonal: preserves inner products
            had = Hadamard(n); a, c = gu[:4, :n].contiguous(), gu[4:8, :n].contiguous(); A, C = had(a).float(), had(c).float()
            report(f"{key} Hadamard norms", rel(A.norm(dim=1), a.float().norm(dim=1)), 1e-2)
            report(f"{key} Hadamard inner products", rel(A @ C.t(), a.float() @ c.float().t()), 3e-2)
            report(f"{key} Hadamard is not identity", 1 / max(rel(A, a.float()), 1e-9), 1.)
    print("all kernels ok" if ok else "SOME KERNELS FAILED"); return ok

if __name__ == "__main__":
    print(env(), flush=True)
    if sys.argv[1] == "check": sys.exit(0 if check() else 1)
    run(sys.argv[1])

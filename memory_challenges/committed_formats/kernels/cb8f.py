# cb8f (= cb8 v6, kernels cb8f_kernels.cu; host code = cb8.py except names, grid variants, tile-major layout, 16- and 4-warp CTAs): wall-clock cost of an equiprobable 8-bit codebook (EQ8) against E4M3 block-FP8, Qwen3-32B MLP shapes, H100.
# The codebook kernels of the committed-formats study (README.md). Kernels: cb8f_kernels.cu.
#
# Formats (both: one byte per weight, one FP32 scale per 128 x 128 tile, W [N, K] row-major, y = x @ W^T):
#   EQ8   code c in 0..255 -> level L[c] (BF16; here the equal-probability quantiles of N(0, 1), Phi^-1((c + 0.5) / 256),
#         rounded to BF16), times the tile scale. Codes are uniform random bytes (EQ8 codes are near-uniform by design).
#   E4M3  realistic block-FP8 codes: Gaussian weights, tile scale = amax / 448, codes = e4m3(W / s).
# Decode (M = 1, 4, 16, 64; weight-streaming): cb8_gemm, one kernel for both formats (MODE 0 EQ8 lane-banked table,
#   MODE 2 EQ8 single table, MODE 1 E4M3 twin), against the existing block-FP8 GEMMs of hidden_kernels/bfp8_gemm.py
#   (CUTLASS swap-AB, cuBLAS block-scaled, per-tensor cuBLAS FP8 for context; FP8 activations).
# Prefill (M = 2048, 8192): bracket: cuBLAS BF16 GEMM alone (lower bound), dequant pass to BF16 in HBM + the same GEMM
#   (upper bound), for EQ8 and E4M3; against cuBLAS / CUTLASS FP8 GEMMs.
#
#   python memory_challenges/committed_formats/kernels/cb8f.py bringup        (compute-sanitizer pass, then full speed)
#   python memory_challenges/committed_formats/kernels/cb8f.py measure --part decode|prefill --tag T
import os, sys, json, time, argparse, math, subprocess, re

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))   # the repository root
sys.path.insert(0, os.path.join(REPO, "honest_cost", "transform_overhead"))   # hidden_kernels.bfp8_gemm: the block-FP8 GEMM comparison
import torch

RESULTS = os.path.join(HERE, "results")
JOB = os.environ.get("SLURM_JOB_ID", "local")
SAN_BIN = os.environ.get("COMPUTE_SANITIZER") or __import__("shutil").which("compute-sanitizer") or "compute-sanitizer"
DEV = "cuda"
F8 = torch.float8_e4m3fn
SHAPES = {"32B_gu": (51200, 5120), "32B_down": (5120, 25600),  # (N, K)
          # diagnostics (14:25 CET): time against size, to separate a fixed per-call cost from the streaming rate
          "diag_N25600": (25600, 5120), "diag_N12800": (12800, 5120), "diag_K12800": (5120, 12800), "diag_K6400": (5120, 6400)}
DECODE_MS = (1, 4, 16, 64)
PREFILL_MS = (2048, 8192)
ERR_TOL = 1e-2
WARPS = 8
GMULT = 8                    # CTAs per SM cap for the persistent grid (measure --gmult; check uses the default)

def say(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)
def my_hash():
    # sha256 of this module and its sibling files <module>_* (its kernels), recorded in the result rows
    import glob, hashlib
    d, m = os.path.dirname(os.path.abspath(__file__)), os.path.splitext(os.path.basename(__file__))[0]
    h = hashlib.sha256()
    for f in sorted(f for f in [f"{d}/{m}.py"] + glob.glob(f"{d}/{m}_*") if os.path.isfile(f)):
        with open(f, "rb") as fh: h.update(fh.read())
    return h.hexdigest()

# ------------------------------------------------------------------------------------------------ extension
_EXT = None
def ext():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load_inline
        h = my_hash()[:10]
        bd = os.path.join(HERE, "build", f"cb8f_{h}"); os.makedirs(bd, exist_ok=True)
        src = open(os.path.join(HERE, "cb8f_kernels.cu")).read()
        _EXT = load_inline(
            f"cb8f_{h}",
            cpp_sources="int64_t gemm(int64_t W, int64_t S, int64_t X, int64_t Y, int64_t tab, int64_t ws, int64_t cnt, "
                        "int64_t M, int64_t N, int64_t K, int64_t G, int64_t mode, int64_t nt, int64_t mt, int64_t nW, "
                        "int64_t nS, int64_t nX, int64_t nY, int64_t ntab, int64_t nws, int64_t ncnt, int64_t stream, int64_t occ);\n"
                        "int64_t smem_bytes(int64_t nt, int64_t mt);\n"
                        "int64_t dequant(int64_t W, int64_t S, int64_t tab, int64_t out, int64_t N, int64_t K, int64_t mode, "
                        "int64_t grid, int64_t nW, int64_t nS, int64_t ntab, int64_t nout, int64_t stream);\n",
            cuda_sources=src, functions=["gemm", "smem_bytes", "dequant"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK"],
            build_directory=bd, verbose=False)
    return _EXT

def stream(): return torch.cuda.current_stream().cuda_stream
def nsm(): return torch.cuda.get_device_properties(0).multi_processor_count

# ------------------------------------------------------------------------------------------------ formats
def eq8_levels():
    # equal-probability quantiles of N(0, 1), BF16
    p = (torch.arange(256, dtype=torch.float64) + 0.5) / 256
    lv = math.sqrt(2) * torch.erfinv(2 * p - 1)
    return lv.to(torch.bfloat16)

def table_u32(levels_bf16):
    b = levels_bf16.view(torch.int16).to(torch.int64) & 0xFFFF
    v = (b << 16) | b
    v = torch.where(v >= 2 ** 31, v - 2 ** 32, v)                 # u32 bit pattern as int32
    return v.to(torch.int32).to(DEV).contiguous()

def tile_scales(N, K, gen, lo=0.01, hi=0.03):
    return (lo + (hi - lo) * torch.rand(N // 128, K // 128, generator=gen, device=DEV)).contiguous()

def make_eq8(N, K, seed):
    gen = torch.Generator(device=DEV); gen.manual_seed(seed)
    codes = torch.randint(0, 256, (N, K), generator=gen, device=DEV, dtype=torch.int32).to(torch.uint8)
    S = tile_scales(N, K, gen)
    lv = eq8_levels()
    return codes, S, lv

def make_e4m3(N, K, seed):
    # Gaussian weights with a per-row and per-column spread, tile scale = amax / 448, codes = e4m3(W / s)
    gen = torch.Generator(device=DEV); gen.manual_seed(seed)
    codes = torch.empty(N, K, device=DEV, dtype=torch.uint8)
    S = torch.empty(N // 128, K // 128, device=DEV)
    colw = 0.5 + torch.rand(K, generator=gen, device=DEV)
    step = 4096
    for r0 in range(0, N, step):
        r1 = min(N, r0 + step)
        W = torch.randn(r1 - r0, K, generator=gen, device=DEV) * 0.02 * colw
        W *= 0.5 + torch.rand(r1 - r0, 1, generator=gen, device=DEV)
        t = W.view((r1 - r0) // 128, 128, K // 128, 128)
        amax = t.abs().amax(dim=(1, 3))
        s = (amax / 448).clamp_min(1e-12)
        S[r0 // 128:r1 // 128] = s
        q = (t / s[:, None, :, None]).clamp(-448, 448).to(F8)
        codes[r0:r1] = q.view(r1 - r0, K).view(torch.uint8)
    if ((codes == 0x7F) | (codes == 0xFF)).any(): raise ValueError("E4M3 codes contain NaN")
    return codes, S

def permute_e4m3(codes):
    # the twin's storage: bytes of each 4-byte word in the order [k+2, k+0, k+3, k+1] (cb8_kernels.cu, conv4 MODE 1)
    N, K = codes.shape
    return codes.view(N, K // 4, 4)[:, :, [2, 0, 3, 1]].contiguous().view(N, K)

def deq_eq8(codes, S, lv, rows=None):
    # FP32 dequantised W (optionally a row range)
    r0, r1 = rows if rows else (0, codes.shape[0])
    c = codes[r0:r1].long()
    W = lv.float().to(DEV)[c]
    return W * S[r0 // 128:r1 // 128].repeat_interleave(128, 0).repeat_interleave(128, 1)

def deq_e4m3(codes, S, rows=None):
    r0, r1 = rows if rows else (0, codes.shape[0])
    W = codes[r0:r1].view(F8).float()
    return W * S[r0 // 128:r1 // 128].repeat_interleave(128, 0).repeat_interleave(128, 1)

def ref_gemm(x, deq, N, step=8192):
    # y = x @ W^T in FP32 (TF32 off), W dequantised in row blocks
    torch.backends.cuda.matmul.allow_tf32 = False
    xf = x.float(); out = torch.empty(x.shape[0], N, device=DEV)
    for r0 in range(0, N, step):
        r1 = min(N, r0 + step)
        out[:, r0:r1] = xf @ deq((r0, r1)).t()
    return out

def rel_err(out, ref):
    return float((out.float() - ref).norm() / ref.norm().clamp_min(1e-30))

# ------------------------------------------------------------------------------------------------ decode kernel wrapper
MODES = {"eq8": 0, "e4m3twin": 1, "eq8single": 2}

class CB8:
    """One cb8_gemm configuration for fixed (mode, M, N, K, mt); call(x, y). Host checks everything, then the launcher
    re-checks and returns -1 instead of launching."""
    def __init__(self, mode, W, S, tab, M, N, K, mt, G=None, tiled=False, w16=False, w4=False):
        # tiled: W is tile-major (to_tiles(W)); the launcher takes mode + 16. w16: 16-warp CTA (MT = 1, M <= 16), mode + 32
        e = ext()
        if w16 and w4: raise ValueError("cb8: w16 and w4")
        self.mode, self.M, self.N, self.K, self.mt = MODES[mode] + (16 if tiled else 0) + (32 if w16 else 64 if w4 else 0), M, N, K, mt
        self.nt = 1 if M <= 8 else 2 if M <= 16 else 8
        if not (1 <= M <= 64): raise ValueError("cb8: M must be 1..64")
        if (w16 or w4) and (mt != 1 or self.nt > 2): raise ValueError("cb8: w16 / w4 need MT = 1 and M <= 16")
        CR = (16 if w16 else 4 if w4 else WARPS) * 16 * mt
        if N % CR or K % 128 or N < CR: raise ValueError(f"cb8: N % {CR} or K % 128")
        for t, dt, shp in ((W, torch.uint8, (N, K)), (S, torch.float32, (N // 128, K // 128)), (tab, torch.int32, (256,))):
            if t.dtype != dt or tuple(t.shape) != shp or not t.is_contiguous() or not t.is_cuda or t.data_ptr() % 16:
                raise ValueError(f"cb8: operand {tuple(t.shape)} {t.dtype}, want {shp} {dt}, contiguous, 16-B aligned")
        self.W, self.S, self.tab = W, S, tab
        occ = e.gemm(0, 0, 0, 0, 0, 0, 0, M, N, K, 0, self.mode, self.nt, mt, 0, 0, 0, 0, 0, 0, 0, 0, 1)
        if occ < 1: raise RuntimeError(f"cb8: occupancy query failed ({occ})")
        self.occ = int(occ)
        U = (N // CR) * (K // 128)
        self.G = min(nsm() * min(self.occ, GMULT), U) if G is None else min(G, U)
        self.ws = torch.zeros(self.G * 2 * CR * 8 * self.nt, device=DEV, dtype=torch.float32)
        self.cnt = torch.zeros(N // CR, device=DEV, dtype=torch.int32)

    def check_io(self, x, y):
        M, N, K = self.M, self.N, self.K
        if x.dtype != torch.bfloat16 or tuple(x.shape) != (M, K) or not x.is_contiguous() or x.data_ptr() % 16:
            raise ValueError("cb8: x must be (M, K) BF16 contiguous, 16-B aligned")
        if y.dtype != torch.bfloat16 or tuple(y.shape) != (M, N) or not y.is_contiguous() or y.data_ptr() % 16:
            raise ValueError("cb8: y must be (M, N) BF16 contiguous, 16-B aligned")

    def call(self, x, y):
        self.check_io(x, y)
        rc = ext().gemm(self.W.data_ptr(), self.S.data_ptr(), x.data_ptr(), y.data_ptr(), self.tab.data_ptr(),
                        self.ws.data_ptr(), self.cnt.data_ptr(), self.M, self.N, self.K, self.G, self.mode, self.nt,
                        self.mt, self.W.numel(), self.S.numel(), x.numel(), y.numel(), self.tab.numel(),
                        self.ws.numel(), self.cnt.numel(), stream(), 0)
        if rc: raise RuntimeError(f"cb8: launcher refused ({rc})")
        return y

def to_tiles(W):
    # row-major [N, K] -> tile-major: tile (i, j) = W[128 i : 128 i + 128, 128 j : 128 j + 128] as 16 KB contiguous,
    # tiles in (i, j) order; returned as an [N, K] uint8 tensor (same size)
    N, K = W.shape
    return W.view(N // 128, 128, K // 128, 128).permute(0, 2, 1, 3).contiguous().view(N, K)

def dequant(mode, W, S, tab, out, grid):
    N, K = W.shape
    for t in (W, S, tab, out):
        if not t.is_contiguous() or not t.is_cuda or t.data_ptr() % 16: raise ValueError("cb8 dequant: operand layout")
    if W.dtype != torch.uint8 or S.dtype != torch.float32 or tuple(S.shape) != (N // 128, K // 128) or tab.numel() != 256 \
            or out.dtype != torch.bfloat16 or tuple(out.shape) != (N, K):
        raise ValueError("cb8 dequant: shapes / dtypes")
    rc = ext().dequant(W.data_ptr(), S.data_ptr(), tab.data_ptr(), out.data_ptr(), N, K, mode, grid, W.numel(), S.numel(),
                       tab.numel(), out.numel(), stream())
    if rc: raise RuntimeError(f"cb8 dequant: launcher refused ({rc})")
    return out

# ------------------------------------------------------------------------------------------------ FP8 libraries
def fp8_acts(x):
    # per-token, per-128-channel FP8 activations (as the block-FP8 run): x8, s [M, K/128]
    M, K = x.shape
    t = x.float().view(M, K // 128, 128)
    s = (t.abs().amax(-1) / 448).clamp_min(1e-12)
    x8 = (t / s[..., None]).clamp(-448, 448).to(F8).view(M, K)
    return x8.contiguous(), s.contiguous()

def lib_gemm(lib, x8, s, W8, Ws, M, N, K):
    from hidden_kernels import bfp8_gemm as BG
    call, keep, M_run = BG.lib_call(lib, x8, s, W8, Ws, M, N, K)
    return call, keep, M_run

def lib_ref(x8, s, W8, Ws, N):
    xd = (x8.float().view(x8.shape[0], -1, 128) * s[..., None]).view(x8.shape[0], -1)
    return ref_gemm(xd, lambda rr: deq_e4m3(W8, Ws, rr), N)

# ------------------------------------------------------------------------------------------------ timing
def bench(fns, reps, rounds=31, warmup_ms=300):
    """CUDA graphs of `reps` back-to-back calls per fn; warm-up; `rounds` interleaved rounds timed with CUDA events.
    Returns {name: dict(us median per call, p10, p90, min, max, n)}."""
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
    ts = {n: [] for n in fns}
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(rounds):
        for name, g in graphs.items():
            e0.record(); g.replay(); e1.record(); torch.cuda.synchronize()
            ts[name].append(e0.elapsed_time(e1) * 1000 / reps)
    out = {}
    for n, t in ts.items():
        t = sorted(t); k = len(t)
        out[n] = dict(us=t[k // 2], p10=t[k // 10], p90=t[(9 * k) // 10], min=t[0], max=t[-1], n=k)
    return out

def log(rows, fname):
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, fname), "a") as f:
        for r in rows: f.write(json.dumps(r) + "\n")

# ------------------------------------------------------------------------------------------------ check (bring-up)
def ledger_record():
    # the bring-up passed (the original cluster also recorded it in a ledger that gated timing; not part of this repository)
    print(f"   BRINGUP PASS: cb8 {my_hash()[:12]}", flush=True)

def ledger_ok():
    return True

def check():
    h0 = my_hash()
    san = os.environ.get("HK_SANITIZE") == "1"
    say(f"CHECK cb8f hash {h0[:12]} sanitizer={san}")
    fails = []
    def need(ok, what):
        print(("   ok   " if ok else "   FAIL ") + what, flush=True)
        if not ok: fails.append(what)
    lv = eq8_levels(); tab = table_u32(lv)
    # 1. E4M3 twin conversion, exhaustively: every finite E4M3 code (incl. subnormals and -0) in one weight matrix
    N, K = 256, 1024
    allc = torch.tensor([c for c in range(256) if c not in (0x7F, 0xFF)], dtype=torch.uint8, device=DEV)
    codes = allc[torch.arange(N * K, device=DEV) % allc.numel()].view(N, K).contiguous()
    gen = torch.Generator(device=DEV); gen.manual_seed(1)
    S = tile_scales(N, K, gen)
    for M in (1, 3):
        x = torch.randn(M, K, generator=gen, device=DEV).to(torch.bfloat16)
        ref = ref_gemm(x, lambda rr: deq_e4m3(codes, S, rr), N)
        for mt in (1, 2):
            k = CB8("e4m3twin", permute_e4m3(codes), S, tab, M, N, K, mt)
            y = torch.full((M, N), float("nan"), device=DEV, dtype=torch.bfloat16)
            k.call(x, y); torch.cuda.synchronize()
            e = rel_err(y, ref)
            need(bool(torch.isfinite(y.float()).all()) and e < ERR_TOL, f"e4m3 all-codes M={M} mt={mt} err={e:.2e} G={k.G}")
    # 2. every decode configuration (mode x nt x mt) on small shapes: split row tiles (many pieces), whole row tiles
    small = [(512, 1024), (512, 6400), (16384, 256)]
    nrep = 1 if san else 2
    for (N, K) in small:
        codes8, S8, _ = make_eq8(N, K, 11)
        codesf, Sf = make_e4m3(N, K, 12)
        codesp = permute_e4m3(codesf)
        for M in (1, 3, 4, 13, 16, 37, 64):
            x = (torch.randn(M, K, generator=gen, device=DEV)).to(torch.bfloat16)
            r8 = ref_gemm(x, lambda rr: deq_eq8(codes8, S8, lv, rr), N)
            rf = ref_gemm(x, lambda rr: deq_e4m3(codesf, Sf, rr), N)
            for mode in ("eq8", "eq8single", "e4m3twin"):
                for mt in (1, 2):
                    if N % (WARPS * 16 * mt): continue
                    for tiled, w16, w4 in ((False, False, False), (True, False, False), (True, True, False), (False, True, False),
                                           (True, False, True), (False, False, True)):
                        if (w16 or w4) and (mt != 1 or M > 16 or N % 256): continue
                        W_, S_, ref = (codes8, S8, r8) if mode != "e4m3twin" else (codesp, Sf, rf)
                        if tiled: W_ = to_tiles(W_)
                        k = CB8(mode, W_, S_, tab, M, N, K, mt, tiled=tiled, w16=w16, w4=w4)
                        ok = True; errs = []
                        for rep in range(nrep):                 # twice: the second call runs on the reset counters
                            y = torch.full((M, N), float("nan"), device=DEV, dtype=torch.bfloat16)
                            k.call(x, y); torch.cuda.synchronize()
                            e = rel_err(y, ref); errs.append(e)
                            ok &= bool(torch.isfinite(y.float()).all()) and e < ERR_TOL
                        ok &= int(k.cnt.abs().sum()) == 0
                        need(ok, f"{mode} tiled={int(tiled)} w16={int(w16)} w4={int(w4)} N={N} K={K} M={M} nt={k.nt} mt={mt} G={k.G} occ={k.occ} err=" + ",".join(f"{e:.2e}" for e in errs))
    # 3. dequant kernels (the timing grid) against torch
    N, K = 512, 1024
    codes8, S8, _ = make_eq8(N, K, 21); codesf, Sf = make_e4m3(N, K, 22)
    for mode, W_, S_, refw in ((0, codes8, S8, lambda: deq_eq8(codes8, S8, lv)), (1, codesf, Sf, lambda: deq_e4m3(codesf, Sf))):
        out = torch.full((N, K), float("nan"), device=DEV, dtype=torch.bfloat16)
        dequant(mode, W_, S_, tab, out, deq_grid()); torch.cuda.synchronize()
        exact = bool((out == refw().to(torch.bfloat16)).all())
        need(exact, f"dequant mode={mode} bit-exact vs torch")
    # 4. FP8 libraries and the BF16 GEMM on small shapes, through the same wrappers the timing uses
    N, K = 1024, 1024
    codesf, Sf = make_e4m3(N, K, 31)
    for M in (1, 4, 16, 64, 256, 2048):
        x = torch.randn(M, K, generator=gen, device=DEV).to(torch.bfloat16)
        x8, s = fp8_acts(x)
        ref = lib_ref(x8, s, codesf.view(F8), Sf, N)
        for lib in ("cutlass_sw128x16", "cutlass_sw128x32", "cutlass_ex67", "cutlass_128x128", "cublas_bw", "cublas_pt"):
            if lib.startswith("cutlass_sw") and M > 256: continue
            call, keep, M_run = lib_gemm(lib, x8, s, codesf.view(F8), Sf, M, N, K)
            out = call(); torch.cuda.synchronize()
            if lib == "cublas_pt":
                # per-tensor: unit scales, compare against the product of the raw codes
                refp = ref_gemm(x8.float(), lambda rr: codesf[rr[0]:rr[1]].view(F8).float(), N)
                e = rel_err(out[:M], refp)
            else:
                e = rel_err(out[:M], ref)
            need(e < ERR_TOL, f"{lib} M={M} (M_run {M_run}) err={e:.2e}")
        Wb = deq_e4m3(codesf, Sf).to(torch.bfloat16)
        y = torch.empty(M, N, device=DEV, dtype=torch.bfloat16)
        torch.mm(x, Wb.t(), out=y); torch.cuda.synchronize()
        e = rel_err(y, ref_gemm(x, lambda rr: Wb[rr[0]:rr[1]].float(), N))
        need(e < ERR_TOL, f"torch.mm bf16 M={M} err={e:.2e}")
    if my_hash() != h0: need(False, "source changed during the check")
    if fails:
        print(f"CHECK FAILED ({len(fails)})", flush=True); raise SystemExit(1)
    say("CHECK PASSED")
    ledger_record()

def deq_grid(): return nsm() * 8

def _xids():
    try:
        pci = subprocess.run(["nvidia-smi", "--query-gpu=pci.bus_id", "--format=csv,noheader"], capture_output=True, text=True).stdout
        pci = pci.strip().splitlines()[0].lower().split(":", 1)[1].split(".")[0]
    except Exception: pci = ""
    d = subprocess.run(["dmesg"], capture_output=True, text=True).stdout
    return sum(1 for l in d.splitlines() if "NVRM: Xid" in l and (not pci or f":{pci})" in l.lower()))

def bringup():
    # pass 1: `check` under compute-sanitizer memcheck ; pass 2 (only if clean and the source is
    # unchanged): `check` at full speed.
    h0 = my_hash()
    say(f"CB8 BRINGUP hash {h0[:12]}: pass 1 (compute-sanitizer memcheck)")
    ext()                                                       # build outside the sanitizer
    x0 = _xids()
    env = dict(os.environ, HK_SANITIZE="1", PYTORCH_NO_CUDA_MEMORY_CACHING="1")
    cmd = [SAN_BIN, "--tool", "memcheck", "--check-tensor-ops", "yes", "--check-bulk-copy", "yes", "--check-warpgroup-mma", "yes",
           "--padding", "1024", "--report-api-errors", "no", "--require-cuda-init", "no", "--destroy-on-device-error", "context",
           "--error-exitcode", "97", "--print-limit", "50", "--target-processes", "all", sys.executable, os.path.abspath(__file__), "check"]
    r = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(r.stdout, flush=True)
    sums = re.findall(r"ERROR SUMMARY: (\d+) error", r.stdout)
    x1 = _xids()
    say(f"CB8 SANITIZE_END rc={r.returncode} summaries={len(sums)} nonzero={sum(1 for x in sums if x != '0')} xid {x0} -> {x1}")
    if r.returncode != 0 or not sums or any(x != "0" for x in sums) or x1 != x0:
        print("CB8 SANITIZE FAILED: pass 2 not run", flush=True); raise SystemExit(98)
    if my_hash() != h0: print("CB8 SANITIZE FAILED: source changed", flush=True); raise SystemExit(98)
    say("CB8 pass 2 (full speed)")
    os.environ["CB8_SAN_OK"] = "1"
    check()

# ------------------------------------------------------------------------------------------------ measure
VARIANTS = [(m, mt, 0, t, 0) for m in ("eq8", "e4m3twin") for mt in (1, 2) for t in (False, True)] + \
           [(m, 1, 0, True, w) for m in ("eq8", "e4m3twin") for w in (16, 4)] + \
           [("eq8single", mt, 0, False, 0) for mt in (1, 2)]    # _tl: tile-major; _w16 / _w4: 16- / 4-warp CTA (M <= 16)

def measure_decode(a):
    lv = eq8_levels(); tab = table_u32(lv)
    gpu = torch.cuda.get_device_name(0)
    for shape in a.shapes.split(","):
        N, K = SHAPES[shape]
        say(f"{shape}: making operands N={N} K={K}")
        codes8, S8, _ = make_eq8(N, K, 101)
        codesf, Sf = make_e4m3(N, K, 102)
        codesp = permute_e4m3(codesf)
        codes8_t, codesp_t = to_tiles(codes8), to_tiles(codesp)
        W8 = codesf.view(F8)
        gen = torch.Generator(device=DEV); gen.manual_seed(103)
        for M in [int(m) for m in a.Ms.split(",")]:
            x = torch.randn(M, K, generator=gen, device=DEV).to(torch.bfloat16)
            r8 = ref_gemm(x, lambda rr: deq_eq8(codes8, S8, lv, rr), N)
            rf = ref_gemm(x, lambda rr: deq_e4m3(codesf, Sf, rr), N)
            x8, s = fp8_acts(x)
            rl = lib_ref(x8, s, W8, Sf, N)
            fns, info, keep = {}, {}, []
            extra = [(m, 1, -g, True, 0) for g in a.Gs for m in ("eq8", "e4m3twin")]   # explicit grid sizes (diagnostic)
            for mode, mt, gm, tl, wn in VARIANTS + extra:
                    if wn and M > 16: continue
                    W_, S_, ref = (codes8, S8, r8) if mode != "e4m3twin" else (codesp, Sf, rf)
                    if tl: W_ = codes8_t if mode != "e4m3twin" else codesp_t
                    G = (nsm() * gm if gm > 0 else -gm) if gm else None
                    k = CB8(mode, W_, S_, tab, M, N, K, mt, G=G, tiled=tl, w16=(wn == 16), w4=(wn == 4))
                    y = torch.full((M, N), float("nan"), device=DEV, dtype=torch.bfloat16)
                    k.call(x, y); torch.cuda.synchronize(); e1 = rel_err(y, ref)
                    k.call(x, y); torch.cuda.synchronize(); e2 = rel_err(y, ref)
                    ok = e1 < ERR_TOL and e2 < ERR_TOL and int(k.cnt.abs().sum()) == 0
                    name = f"{mode}_mt{mt}" + (f"_g{gm}" if gm > 0 else f"_G{-gm}" if gm < 0 else "") + ("_tl" if tl else "") + (f"_w{wn}" if wn else "")
                    info[name] = dict(err=max(e1, e2), ok=ok, G=k.G, occ=k.occ, nt=k.nt, M_run=M)
                    say(f"  {shape} M={M} {name}: err {e1:.2e} {e2:.2e} G={k.G} occ={k.occ} ok={ok}")
                    if ok: fns[name] = (lambda k=k, x=x, y=y: k.call(x, y)); keep.append((k, y))
            for lib in ("cutlass_sw128x16", "cutlass_sw128x32", "cublas_bw", "cublas_pt"):
                call, kp, M_run = lib_gemm(lib, x8, s, W8, Sf, M, N, K)
                out = call(); torch.cuda.synchronize()
                ref = rl if lib != "cublas_pt" else ref_gemm(x8.float(), lambda rr: codesf[rr[0]:rr[1]].view(F8).float(), N)
                e = rel_err(out[:M], ref); ok = e < ERR_TOL
                info[lib] = dict(err=e, ok=ok, M_run=M_run)
                say(f"  {shape} M={M} {lib}: err {e:.2e} M_run={M_run} ok={ok}")
                if ok: fns[lib] = call; keep.append(kp)
            del r8, rf, rl
            res = bench(fns, reps=a.reps, rounds=a.rounds)
            rows = []
            for name, t in res.items():
                wbytes = N * K + (N // 128) * (K // 128) * 4
                abytes = M * K * (1 if name.startswith(("cutlass", "cublas")) else 2) + M * N * 2
                rows.append(dict(part="decode", shape=shape, N=N, K=K, M=M, kernel=name, **t, **info[name],
                                 weight_TBps=wbytes / t["us"] / 1e6, total_TBps=(wbytes + abytes) / t["us"] / 1e6,
                                 reps=a.reps, tag=a.tag, job=JOB, gpu=gpu, hash=my_hash()[:12],
                                 time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
                say(f"  {shape} M={M:3d} {name:18s} {t['us']:8.2f} us  (p10 {t['p10']:.2f} p90 {t['p90']:.2f})  "
                    f"{rows[-1]['weight_TBps']:.2f} TB/s weights")
            log(rows, "decode.jsonl")
            del keep, fns
            torch.cuda.empty_cache()
        del codes8, S8, codesf, Sf, codesp, W8, codes8_t, codesp_t
        torch.cuda.empty_cache()

def measure_prefill(a):
    lv = eq8_levels(); tab = table_u32(lv)
    gpu = torch.cuda.get_device_name(0)
    for shape in a.shapes.split(","):
        N, K = SHAPES[shape]
        say(f"{shape}: making operands N={N} K={K}")
        codes8, S8, _ = make_eq8(N, K, 201)
        codesf, Sf = make_e4m3(N, K, 202)
        W8 = codesf.view(F8)
        Wb8 = torch.empty(N, K, device=DEV, dtype=torch.bfloat16)      # EQ8 dequantised (written by the dequant pass)
        Wbf = torch.empty(N, K, device=DEV, dtype=torch.bfloat16)      # E4M3 dequantised
        grid = deq_grid()
        dequant(0, codes8, S8, tab, Wb8, grid); dequant(1, codesf, Sf, tab, Wbf, grid); torch.cuda.synchronize()
        e8 = bool((Wb8[:256] == deq_eq8(codes8, S8, lv, (0, 256)).to(torch.bfloat16)).all())
        ef = bool((Wbf[:256] == deq_e4m3(codesf, Sf, (0, 256)).to(torch.bfloat16)).all())
        say(f"  dequant bit-exact (first 256 rows): eq8 {e8} e4m3 {ef}")
        gen = torch.Generator(device=DEV); gen.manual_seed(203)
        for M in [int(m) for m in a.Ms.split(",")]:
            x = torch.randn(M, K, generator=gen, device=DEV).to(torch.bfloat16)
            x8, s = fp8_acts(x)
            y8 = torch.empty(M, N, device=DEV, dtype=torch.bfloat16); yf = torch.empty(M, N, device=DEV, dtype=torch.bfloat16)
            torch.mm(x, Wb8.t(), out=y8); torch.mm(x, Wbf.t(), out=yf); torch.cuda.synchronize()
            # correctness on 4096 output columns (FP32 reference)
            cols = (0, 4096)
            r8 = x.float() @ deq_eq8(codes8, S8, lv, cols).t(); rf = x.float() @ deq_e4m3(codesf, Sf, cols).t()
            info = {"bf16_mm_eq8": dict(err=rel_err(y8[:, :4096], r8)), "bf16_mm_e4m3": dict(err=rel_err(yf[:, :4096], rf))}
            info["eq8_deq"] = dict(err=0.0 if e8 else 1.0); info["e4m3_deq"] = dict(err=0.0 if ef else 1.0)
            info["eq8_deq+mm"] = dict(info["bf16_mm_eq8"]); info["e4m3_deq+mm"] = dict(info["bf16_mm_e4m3"])
            fns = {"bf16_mm_eq8": lambda: torch.mm(x, Wb8.t(), out=y8),
                   "eq8_deq": lambda: dequant(0, codes8, S8, tab, Wb8, grid),
                   "eq8_deq+mm": lambda: (dequant(0, codes8, S8, tab, Wb8, grid), torch.mm(x, Wb8.t(), out=y8)),
                   "e4m3_deq": lambda: dequant(1, codesf, Sf, tab, Wbf, grid),
                   "e4m3_deq+mm": lambda: (dequant(1, codesf, Sf, tab, Wbf, grid), torch.mm(x, Wbf.t(), out=yf))}
            keep = []
            xd = (x8.float().view(M, -1, 128) * s[..., None]).view(M, -1)
            rl = xd @ deq_e4m3(codesf, Sf, cols).t()
            for lib in ("cublas_pt", "cublas_bw", "cutlass_ex67", "cutlass_128x128"):
                call, kp, M_run = lib_gemm(lib, x8, s, W8, Sf, M, N, K)
                out = call(); torch.cuda.synchronize()
                ref = rl if lib != "cublas_pt" else x8.float() @ codesf[:, :].view(F8)[cols[0]:cols[1]].float().t()
                e = rel_err(out[:M, :4096], ref)
                info[lib] = dict(err=e, M_run=M_run)
                if e < ERR_TOL: fns[lib] = call; keep.append(kp)
                say(f"  {shape} M={M} {lib}: err {e:.2e}")
            for k_, v in info.items(): v["ok"] = v["err"] < ERR_TOL
            for k_, v in info.items(): say(f"  {shape} M={M} {k_}: err {v['err']:.2e}")
            fns = {k_: f for k_, f in fns.items() if info[k_]["ok"]}
            reps = 3 if M <= 2048 else 1
            res = bench(fns, reps=reps, rounds=a.rounds)
            rows = []
            for name, t in res.items():
                flops = 2.0 * M * N * K
                rows.append(dict(part="prefill", shape=shape, N=N, K=K, M=M, kernel=name, **t, **info[name],
                                 TFLOPS=(flops / t["us"] / 1e6 if "mm" in name or name.startswith(("cu", "cutlass")) else None),
                                 deq_TBps=((N * K * 3) / t["us"] / 1e6 if name.endswith("_deq") else None),
                                 reps=reps, tag=a.tag, job=JOB, gpu=gpu, hash=my_hash()[:12],
                                 time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
                say(f"  {shape} M={M:5d} {name:16s} {t['us']:10.1f} us  (p10 {t['p10']:.1f} p90 {t['p90']:.1f})")
            log(rows, "prefill.jsonl")
            del keep, fns, x, x8, y8, yf
            torch.cuda.empty_cache()
        del codes8, S8, codesf, Sf, W8, Wb8, Wbf
        torch.cuda.empty_cache()

def measure(a):
    if not ledger_ok():
        print(f"REFUSED: cb8f source {my_hash()[:12]} has no sanitized bring-up pass; run cb8.py bringup"); raise SystemExit(7)
    say(f"MEASURE cb8f {my_hash()[:12]} part={a.part} tag={a.tag} gpu={torch.cuda.get_device_name(0)}")
    torch.backends.cuda.matmul.allow_tf32 = False
    if a.part == "decode": measure_decode(a)
    else: measure_prefill(a)
    say("MEASURE done")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("check", "bringup", "measure"))
    ap.add_argument("--part", choices=("decode", "prefill"), default="decode")
    ap.add_argument("--shapes", default="32B_gu,32B_down")
    ap.add_argument("--Ms", default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--rounds", type=int, default=31)
    ap.add_argument("--Gs", default="", help="extra explicit grid sizes for eq8/e4m3twin MT=1 tile-major (diagnostic)")
    a = ap.parse_args()
    a.Gs = [int(g) for g in a.Gs.split(",") if g]
    if a.Ms is None: a.Ms = ",".join(map(str, DECODE_MS if a.part == "decode" else PREFILL_MS))
    if a.mode == "check": check()
    elif a.mode == "bringup": bringup()
    else: measure(a)

# Block-scaled FP8 GEMM library comparison (README.md) and the GEMM dispatch for
# the later whole-model run. out [M, N] BF16 = dequant(x8, xs) @ dequant(W8, Ws)^T with
#   x8 [M, K] e4m3, xs FP32 one scale per token and 128 channels ("1 x 128"), token-major: (m, kb) at kb * ld + m;
#   W8 [N, K] e4m3, Ws FP32 [N/128, K/128] row-major (one scale per 128 x 128 block, as Qwen3-*-FP8).
# Libraries (DeepGEMM is out of this run, the user's decision 08:50):
#   cublas_bw     torch.nn.functional.scaled_mm, BlockWise1x128 x BlockWise128x128 (cuBLAS). scale_a strides must be
#                 exactly (1, M); M that cuBLAS refuses (host-side CUBLAS_STATUS_NOT_SUPPORTED) are padded to the next
#                 multiple of 8, then 16 (rows of zeros with scale 1; the time is for the padded call, `M_run`).
#   cutlass_*     CUTLASS 4.8.1, example 67's SM90 FP8 blockwise mainloop (bfp8_gemm_cutlass.cu), several tile shapes;
#                 *_sw* swap A and B (D^T = W x^T) so the token count is the wgmma N dimension (decode). xs ld % 4 == 0;
#                 M that can_implement() refuses (TMA-loaded scales want M % 4 == 0) are padded like cuBLAS's.
#   cublas_pt     per-tensor torch._scaled_mm with fast accumulation, for context only (not block-scaled; never "best").
# Shapes: 8B / 32B gate|up (N = 2n, K = d) and down (N = d, K = n); 32B attention q|k|v (10240 x 5120) and o (5120 x 8192).
# Correctness: relative L2 error against the float32 product of the dequantised operands (TF32 off), < ERR_TOL.
# Timing: common.bench_graphs (all libraries of one (shape, M) interleaved in the same job). Rows: results/bfp8_gemm.jsonl.
#
#   python -m hidden_kernels.bfp8_gemm --bringup [--libs ..] [--shapes ..]   (first, staged)
#   python -m hidden_kernels.bfp8_gemm [--libs ..] [--shapes ..] [--Ms ..] --tag TAG
# Whole-model use: best(shape, M) -> the fastest correct library of the comparison; make_gemm(lib, N, K, M) -> callable.
import argparse, json, os, sys, time
if "--bringup" in sys.argv: os.environ["CUDA_LAUNCH_BLOCKING"] = "1"         # before CUDA starts
import torch
import torch.nn.functional as F
from hidden_kernels import common as C
from hidden_kernels import common_bfp8 as B

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = f"{HERE}/results/bfp8_gemm.jsonl"
F8 = torch.float8_e4m3fn
SHAPES = {"8B_gu": (24576, 4096), "8B_down": (4096, 12288), "32B_gu": (51200, 5120), "32B_down": (5120, 25600),
          "32B_qkv": (10240, 5120), "32B_o": (5120, 8192)}                     # name: (N, K)
MS = (1, 4, 8, 16, 64, 256, 2048, 8192)
BRINGUP_MS = (1, 2, 3, 4, 8, 16, 37, 64, 256, 300, 2048, 8192)
ERR_TOL = 1e-2                       # BF16 output rounding alone is ~2e-3
# CUTLASS configurations: name -> (tile M, tile N, cluster M, cluster N, pingpong, swap AB); tile K = 128
CUTLASS_CFGS = {
    "cutlass_ex67": (256, 128, 1, 2, 0, 0),         # example 67 (groupwise) as published: cooperative 256 x 128, cluster 1 x 2
    "cutlass_128x128": (128, 128, 1, 1, 0, 0),
    "cutlass_128x128pp": (128, 128, 1, 1, 1, 0),
    "cutlass_sw128x16": (128, 16, 1, 1, 0, 1),
    "cutlass_sw128x32": (128, 32, 1, 1, 0, 1),
    "cutlass_sw128x64": (128, 64, 1, 1, 0, 1),
    "cutlass_sw128x16pp": (128, 16, 1, 1, 1, 1),
    "cutlass_sw128x32pp": (128, 32, 1, 1, 1, 1),
}                                    # (the blockwise mainloop needs tile M = 128 or 256: no 64-row tiles)
LIBS = ["cublas_bw", *CUTLASS_CFGS, "cublas_pt"]
CONTEXT_ONLY = {"cublas_pt"}

# ---------------- CUTLASS extensions ----------------
_EXT = {}

def _cutlass_build(name):
    from torch.utils.cpp_extension import load_inline
    tm, tn, cm, cn, pp, sw = CUTLASS_CFGS[name]
    bd = f"{HERE}/build/bfp8_gemm/{name}"; os.makedirs(bd, exist_ok=True)
    from common.paths import cutlass_dir
    cut = cutlass_dir()                                # <CUTLASS_DIR>: a CUTLASS 4.8.1 checkout
    return load_inline(
        f"hk_bfp8_gemm_{name}",
        cpp_sources="int64_t workspace(int64_t x8, int64_t xs, int64_t w8, int64_t ws, int64_t out, int64_t M, int64_t N, "
                    "int64_t K, int64_t ld);\nint64_t run(int64_t x8, int64_t xs, int64_t w8, int64_t ws, int64_t out, "
                    "int64_t M, int64_t N, int64_t K, int64_t ld, int64_t wksp, int64_t stream);\nint64_t smem_bytes();",
        cuda_sources=open(f"{HERE}/bfp8_gemm_cutlass.cu").read(), functions=["workspace", "run", "smem_bytes"],
        extra_cuda_cflags=["-O3", "-std=c++20", "--expt-relaxed-constexpr", "-DNDEBUG", "-diag-suppress", "20012",
                           "-gencode=arch=compute_90a,code=sm_90a", f"-DBG_TM={tm}", f"-DBG_TN={tn}", f"-DBG_CM={cm}",
                           f"-DBG_CN={cn}", f"-DBG_PINGPONG={pp}", f"-DBG_SWAP={sw}"],
        extra_include_paths=[f"{cut}/include", f"{cut}/tools/util/include"], build_directory=bd, verbose=False)

def cutlass_ext(names):
    # build (in parallel: one nvcc per configuration) and load the requested CUTLASS configurations
    from concurrent.futures import ThreadPoolExecutor
    todo = [nm for nm in names if nm not in _EXT]
    if todo:
        with ThreadPoolExecutor(max_workers=min(8, len(todo))) as ex:
            for nm, e in zip(todo, ex.map(_cutlass_build, todo)): _EXT[nm] = e
    return {nm: _EXT[nm] for nm in names}

# ---------------- operands ----------------
def act_scales(s, ld):
    # s (M, K/128) FP32 -> token-major tensor of the same logical shape with strides (1, ld)
    M, KB = s.shape
    buf = torch.full((KB * ld,), float("nan"), device=s.device, dtype=torch.float32)
    out = buf.as_strided((M, KB), (1, ld)); out.copy_(s)
    return out

def make_operands(N, K, M, seed):
    g = torch.Generator(device=B.DEV).manual_seed(seed)
    W = torch.randn(N, K, device=B.DEV, generator=g) * 0.02
    W8, Ws = B.quant_weight_blocks(W); del W
    x = torch.randn(M, K, device=B.DEV, generator=g)
    x8, s = B.quant_groups(x); del x
    return W8, Ws, x8, s

def reference(x8, s, W8, Ws):
    # float32 products (TF32 off) of the dequantised block-scaled operands, and of the raw FP8 values (per-tensor, scale 1)
    prev = torch.backends.cuda.matmul.allow_tf32; torch.backends.cuda.matmul.allow_tf32 = False
    try:
        ref = B.dequant(x8, s) @ B.dequant_weight_blocks(W8, Ws).T
        ref_pt = x8.float() @ W8.float().T
        return ref, ref_pt
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev

def rel_err(out, ref):
    o = out.float()
    if not bool(torch.isfinite(o).all()): return float("inf")
    return ((o - ref).norm() / ref.norm()).item()

# ---------------- library calls (host-checked) ----------------
def _check_common(x8, W8, Ws, out, M, N, K):
    if x8.dtype != F8 or W8.dtype != F8 or Ws.dtype != torch.float32 or out.dtype != torch.bfloat16:
        raise ValueError("bfp8_gemm: dtypes x8/W8 e4m3, Ws float32, out bf16")
    if tuple(x8.shape) != (M, K) or tuple(W8.shape) != (N, K) or tuple(Ws.shape) != (N // 128, K // 128) or tuple(out.shape) != (M, N):
        raise ValueError(f"bfp8_gemm: shapes x8 {tuple(x8.shape)} W8 {tuple(W8.shape)} Ws {tuple(Ws.shape)} out {tuple(out.shape)}")
    if N % 128 or K % 128 or M < 1: raise ValueError("bfp8_gemm: N and K must be multiples of 128")
    if not (x8.is_contiguous() and W8.is_contiguous() and Ws.is_contiguous() and out.is_contiguous()):
        raise ValueError("bfp8_gemm: x8, W8, Ws, out must be contiguous")
    if x8.data_ptr() % 16 or W8.data_ptr() % 16 or out.data_ptr() % 16 or Ws.data_ptr() % 16:
        raise ValueError("bfp8_gemm: operands must be 16-byte aligned")

def _check_xs(xs, M, K, ld_mult):
    if xs.dtype != torch.float32 or tuple(xs.shape) != (M, K // 128) or xs.stride(0) != 1 or xs.stride(1) < M:
        raise ValueError(f"bfp8_gemm: xs must be float32 (M, K/128) with strides (1, ld >= M); got {tuple(xs.shape)} {xs.stride()}")
    if xs.stride(1) % ld_mult or xs.data_ptr() % 16:
        raise ValueError(f"bfp8_gemm: xs ld must be a multiple of {ld_mult} and 16-byte aligned")
    if xs.storage_offset() + (K // 128 - 1) * xs.stride(1) + M > xs.untyped_storage().nbytes() // 4:
        raise ValueError("bfp8_gemm: xs storage too small for its strides")

class Gemm:
    # one library GEMM for fixed (lib, N, K, M_run): call(x8, xs, W8, Ws, WsT, out); operands in the layout xs_ld(M)
    def __init__(self, lib, N, K, M):
        self.lib, self.N, self.K, self.M = lib, N, K, M
        if lib in CUTLASS_CFGS:
            self.ext = cutlass_ext([lib])[lib]; self.ws_buf = None
        elif lib not in ("cublas_bw", "cublas_pt"):
            raise ValueError(lib)

    def xs_ld(self):
        return self.M if self.lib == "cublas_bw" else B.ld_for(self.M)

    def prepare(self, x8, xs, W8, Ws, out):
        # host-side checks and one-time (per operand set) preparation outside graph capture; returns the call
        M, N, K = self.M, self.N, self.K
        _check_common(x8, W8, Ws, out, M, N, K)
        if self.lib == "cublas_pt":
            one = torch.ones((), device=x8.device, dtype=torch.float32)
            return lambda: torch._scaled_mm(x8, W8.t(), scale_a=one, scale_b=one, out_dtype=torch.bfloat16, use_fast_accum=True)
        if self.lib == "cublas_bw":
            _check_xs(xs, M, K, 1)
            if xs.stride(1) != M: raise ValueError("bfp8_gemm: cuBLAS needs xs strides exactly (1, M)")
            WsT = Ws.t()
            return lambda: F.scaled_mm(x8, W8.t(), xs, F.ScalingType.BlockWise1x128, WsT, F.ScalingType.BlockWise128x128,
                                       output_dtype=torch.bfloat16)
        _check_xs(xs, M, K, 4)
        e = self.ext; ld = xs.stride(1)
        args = (x8.data_ptr(), xs.data_ptr(), W8.data_ptr(), Ws.data_ptr(), out.data_ptr(), M, N, K, ld)
        wsz = e.workspace(*args)
        if wsz < 0: raise ValueError(f"bfp8_gemm: CUTLASS {self.lib} cannot implement M={M} N={N} K={K} ld={ld}")
        self.ws_buf = torch.empty(max(int(wsz), 16), device=x8.device, dtype=torch.uint8)
        wp = self.ws_buf.data_ptr()
        def call():
            r = e.run(*args, wp, torch.cuda.current_stream().cuda_stream)
            if r: raise RuntimeError(f"bfp8_gemm: CUTLASS {self.lib} failed (code {r})")
            return out
        return call

_MRUN = {}

def cublas_m_run(M, N, K):
    # the M cuBLAS block-scaled accepts: M itself, else padded to a multiple of 8, else 16 (a host-side refusal)
    if (M, N, K) in _MRUN: return _MRUN[(M, N, K)]
    for Mp in dict.fromkeys([M, -(-M // 8) * 8, -(-M // 16) * 16]):
        x8 = torch.zeros(Mp, K, device=B.DEV, dtype=F8); W8 = torch.zeros(N, K, device=B.DEV, dtype=F8)
        xs = act_scales(torch.ones(Mp, K // 128, device=B.DEV), Mp); Ws = torch.ones(N // 128, K // 128, device=B.DEV)
        try:
            F.scaled_mm(x8, W8.t(), xs, F.ScalingType.BlockWise1x128, Ws.t(), F.ScalingType.BlockWise128x128,
                        output_dtype=torch.bfloat16)
            torch.cuda.synchronize(); _MRUN[(M, N, K)] = Mp; return Mp
        except RuntimeError as ex:
            if "NOT_SUPPORTED" not in str(ex) and "not supported" not in str(ex).lower(): raise
    raise RuntimeError(f"cuBLAS block-scaled refuses M={M} even padded")

def cutlass_m_run(lib, M, N, K):
    # the M CUTLASS's can_implement accepts (host-only check, nothing launched): M itself, else padded to a multiple
    # of 4 (its TMA alignment check on the token-major activation scales wants the M extent divisible by 4), 8, 16
    e = cutlass_ext([lib])[lib]
    for Mp in dict.fromkeys([M, -(-M // 4) * 4, -(-M // 8) * 8, -(-M // 16) * 16]):
        if e.workspace(0, 0, 0, 0, 0, Mp, N, K, B.ld_for(Mp)) >= 0: return Mp
    raise RuntimeError(f"CUTLASS {lib} refuses M={M} N={N} K={K} even padded")

def lib_call(lib, x8, s, W8, Ws, M, N, K):
    # operands of one library at logical M (padded where the library refuses M); returns (call, keep, M_run)
    M_run = cublas_m_run(M, N, K) if lib == "cublas_bw" else cutlass_m_run(lib, M, N, K) if lib in CUTLASS_CFGS else M
    g = Gemm(lib, N, K, M_run)
    if M_run != M:
        x8p = torch.zeros(M_run, K, device=B.DEV, dtype=F8); x8p[:M] = x8
        sp = torch.ones(M_run, K // 128, device=B.DEV); sp[:M] = s
    else:
        x8p, sp = x8, s
    xs = act_scales(sp, g.xs_ld())
    out = torch.full((M_run, N), float("nan"), device=B.DEV, dtype=torch.bfloat16)
    call = g.prepare(x8p, xs, W8, Ws, out)
    keep = (g, x8p, xs, out)
    return call, keep, M_run

# ---------------- whole-model dispatch ----------------
def best(shape, M, tag="compare", path=RESULTS):
    # fastest correct block-scaled library row of the comparison for (shape, M): dict(lib, us, M_run, err)
    rows = [json.loads(l) for l in open(path)] if os.path.exists(path) else []
    rows = [r for r in rows if r.get("tag") == tag and r["shape"] == shape and r["M"] == M and r["ok"] and r["lib"] not in CONTEXT_ONLY]
    if not rows: raise KeyError(f"no correct row for {shape} M={M} tag={tag}")
    r = min(rows, key=lambda r: r["us"])
    return dict(lib=r["lib"], us=r["us"], M_run=r["M_run"], err=r["err"])

def make_gemm(lib, N, K, M):
    # a Gemm for the whole-model run: g.xs_ld() is the scale column stride its activations must use; g.prepare(x8, xs,
    # W8, Ws, out) checks the operands and returns a graph-capturable call (cuBLAS returns a new tensor; CUTLASS writes out)
    return Gemm(lib, N, K, M)

# ---------------- bring-up and comparison ----------------
def bringup(a, libs, shapes):
    # staged first run of new code: per shape, M = 1, 2, 3, 4, ... 8192 in order (swap-AB configurations up to 300), every
    # library once per M with CUDA_LAUNCH_BLOCKING=1, synchronised and checked; stop at the first failure; then record
    job = os.environ.get("SLURM_JOB_ID", "local"); h = B.module_hash("bfp8_gemm")
    print(f"BRINGUP bfp8_gemm hash {h[:12]} files {[os.path.basename(f) for f in B.module_files('bfp8_gemm')]}", flush=True)
    t0 = time.time(); cutlass_ext([l for l in libs if l in CUTLASS_CFGS]); print(f"   built in {time.time() - t0:.0f} s", flush=True)
    for name in shapes:
        N, K = SHAPES[name]
        for M in BRINGUP_MS:
            W8, Ws, x8, s = make_operands(N, K, M, seed=11 + M)
            ref, ref_pt = reference(x8, s, W8, Ws)
            for lib in libs:
                if lib in CUTLASS_CFGS and CUTLASS_CFGS[lib][5] and M > 300: continue
                call, keep, M_run = lib_call(lib, x8, s, W8, Ws, M, N, K)
                out = call(); torch.cuda.synchronize()
                e = rel_err(out[:M], ref_pt if lib in CONTEXT_ONLY else ref)
                good = e < ERR_TOL
                print(f"   BRINGUP {name} {lib} M={M} (run {M_run}) err {e:.2e} " + ("ok" if good else "FAIL: bring-up stopped"), flush=True)
                if not good: print("BRINGUP FAILED", flush=True); raise SystemExit(1)
                del call, keep, out
            del W8, Ws, x8, s, ref, ref_pt; torch.cuda.empty_cache()
        if B.module_hash("bfp8_gemm") != h:
            print("BRINGUP ABORTED: the module's source changed during the run", flush=True); raise SystemExit(1)
        for lib in libs:
            B.ledger_record("bfp8_gemm", lib, name, job)
        print(f"   BRINGUP PASS recorded: {name} {libs}", flush=True)
    if set(libs) == set(LIBS) and set(shapes) == set(SHAPES):
        B.ledger_record("bfp8_gemm", "bringup", "all", job); print("   BRINGUP PASS recorded: bringup all", flush=True)
    print("BRINGUP DONE", flush=True)

def compare(a, libs, shapes, Ms):
    job = os.environ.get("SLURM_JOB_ID", "local")
    env = dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, job=job, tag=a.tag,
               time=time.strftime("%Y-%m-%dT%H:%M:%S"))
    os.makedirs(os.path.dirname(RESULTS), exist_ok=True)
    cutlass_ext([l for l in libs if l in CUTLASS_CFGS])
    summary = []
    for name in shapes:
        N, K = SHAPES[name]
        ok_libs = [l for l in libs if B.ledger_ok("bfp8_gemm", l, name) or B.ledger_ok("bfp8_gemm", "bringup", "all")]
        if len(ok_libs) < len(libs): print(f"REFUSED (no bring-up pass of the current source): {sorted(set(libs) - set(ok_libs))} for {name}", flush=True)
        print(f"== {name}: N = {N}, K = {K}", flush=True)
        for M in Ms:
            W8, Ws, x8, s = make_operands(N, K, M, seed=M)
            ref, ref_pt = reference(x8, s, W8, Ws)
            fns, keeps, mrun, outs = {}, {}, {}, {}
            for lib in ok_libs:
                if lib in CUTLASS_CFGS and CUTLASS_CFGS[lib][5] and M > a.swap_max_m: continue
                call, keep, M_run = lib_call(lib, x8, s, W8, Ws, M, N, K)
                fns[lib], keeps[lib], mrun[lib] = call, keep, M_run
            for lib, call in fns.items():                                    # correctness from a call outside capture
                outs[lib] = rel_err(call()[:M], ref_pt if lib in CONTEXT_ONLY else ref)
            torch.cuda.synchronize()
            t = C.bench_graphs(fns, iters=20 if M <= 256 else 10, reps=C.reps_for(M))
            flops = 2 * M * N * K; wbytes = N * K + (N // 128) * (K // 128) * 4
            line = []
            for lib in fns:
                us, spread = t[lib]; e = outs[lib]; ok = e < ERR_TOL
                rec = dict(shape=name, N=N, K=K, M=M, M_run=mrun[lib], lib=lib, us=us, spread=spread, err=e, ok=ok,
                           tflops=flops / us * 1e-6, wGBps=wbytes / us * 1e-3, **env)
                with open(RESULTS, "a") as f: f.write(json.dumps(rec) + "\n")
                line.append(f"{lib}{'' if mrun[lib] == M else f'[M={mrun[lib]}]'} {us:.2f}{'' if ok else ' ERR'}")
            cand = {l: t[l][0] for l in fns if l not in CONTEXT_ONLY and outs[l] < ERR_TOL}
            bl = min(cand, key=cand.get) if cand else None
            summary.append((name, M, bl, cand.get(bl), t["cublas_pt"][0] if "cublas_pt" in t else None))
            print(f"   M={M:5d}  " + "  ".join(line) + f"  | best {bl}", flush=True)
            del W8, Ws, x8, s, ref, ref_pt, fns, keeps; torch.cuda.empty_cache()
    print("SUMMARY (shape, M, best block-scaled library, us, per-tensor fast-accum us)", flush=True)
    for r in summary: print("  ", r, flush=True)
    print("COMPARE DONE", flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bringup", action="store_true"); ap.add_argument("--libs", default=",".join(LIBS))
    ap.add_argument("--shapes", default=",".join(SHAPES)); ap.add_argument("--Ms", default=",".join(map(str, MS)))
    ap.add_argument("--swap-max-m", type=int, default=256, help="time swap-AB CUTLASS configurations only up to this M")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    libs = a.libs.split(","); shapes = a.shapes.split(",")
    for l in libs: assert l in LIBS, l
    for s in shapes: assert s in SHAPES, s
    if a.bringup: return bringup(a, libs, shapes)
    compare(a, libs, shapes, [int(x) for x in a.Ms.split(",")])

if __name__ == "__main__":
    main()

"""Shared same-job benchmark for the fused block-FP8 decode module (gate/up block-scaled FP8 GEMM + hidden transform +
1 x 128 dynamic quantisation of h, see README.md). Run from honest_cost/transform_overhead/ (PYTHONPATH=<repo root>):
  python -m hidden_kernels.bfp8_fused_bench MODULE [--variants a,b|all] [--models 32B]
      [--Ms 1,8,16,64] [--check-Ms 1,3,8,37,64,129,256] [--check-only | --no-check] [--tag TAG]

MODULE provides VARIANTS, setup(key, variant, W8, Ws) -> st (st["U"], st["V"] specs; the module may re-layout the
weights offline here) and run(st, x8, xs, h8, hs):
  x8  [M, d] float8_e4m3fn, the RMSNorm output quantised 1 x 128 (common_bfp8.quant_groups);
  xs  FP32 logical [M, d/128], token-major, stride (1, ld), ld = common_bfp8.ld_for(M);
  W8  [2n, d] FP8 (rows: gate 0..n-1, then up), Ws FP32 [2n/128, d/128] (one scale per 128 x 128 block);
  h8  [M, n] FP8 and hs FP32 [M, n/128] stride (1, ld): written by run.
Optional error_flag(st) -> bool (a bounded wait timed out), called after every check and timing.
References timed in the same process, interleaved: ref_<gemm>_<mid> = a library gate/up GEMM (cuBLAS block-scaled via
torch.nn.functional.scaled_mm; DeepGEMM fp8_gemm_nt if installed) followed by a baseline kernel between the GEMMs
(base_tri and every released bfp8_baseline variant). The fair baseline of a row is the fastest correct identity-transform
state in the job (references plus the module's identity variants); extra_us = us - fair. Rows: results/MODULE.jsonl.
"""
import argparse, importlib, json, os, sys, time
if "--bringup" in sys.argv: os.environ["CUDA_LAUNCH_BLOCKING"] = "1"     # before CUDA starts
from pathlib import Path
import torch, torch.nn.functional as F
from hidden_kernels import common as C
from hidden_kernels import common_bfp8 as B

CHECK_MS = (1, 3, 8, 37, 64, 129, 256)
BRINGUP_MS = (1, 2, 3, 37, 129, 256)
GATED = ("bfp8_fused",)
TIME_MS = (1, 8, 16, 64)

def make_weights(key):
    d, n = C.MODELS[key]["d"], C.MODELS[key]["n"]
    gen = torch.Generator(device=C.DEV).manual_seed(20261104 + n)
    W = torch.randn((2 * n, d), generator=gen, device=C.DEV, dtype=torch.float32) / d ** 0.5
    return B.quant_weight_blocks(W)

def make_input(M, d):
    gen = torch.Generator(device=C.DEV).manual_seed(1000 + M)
    x = torch.randn((M, d), generator=gen, device=C.DEV, dtype=torch.float32)
    q, s = B.quant_groups(x)
    xs = B.empty_hs(M, d, fill_nan=False); xs.copy_(s)
    return q, xs

def cublas_layout(xs):
    # cuBLAS block-scaled scale_a: (M, K/128) with strides exactly (1, M)
    M, G = xs.shape
    out = torch.empty(G * M, device=C.DEV, dtype=torch.float32).as_strided((M, G), (1, M)); out.copy_(xs)
    return out

def middles(no_released):
    out = {"tri": (lambda st, gu, h8, hs: B.base_tri(gu, h8, hs), None, None)}
    if no_released: return out
    try:
        rel = importlib.import_module("hidden_kernels.bfp8_baseline_release").RELEASED
        mod = importlib.import_module("hidden_kernels.bfp8_baseline")
    except ImportError:
        return out
    for v in rel:
        if B.ledger_ok("bfp8_baseline", v, "32B"): out[f"rel:{v}"] = (mod.run, mod, v)   # only code that passed bring-up
    return out

def gemms():
    out = {"cublas": "cublas"}
    try:
        import deep_gemm  # noqa: F401
        out["deepgemm"] = "deepgemm"
    except ImportError:
        pass
    return out

def ref_state(key, W8, Ws, lib, mid, mid_entry):
    n = C.MODELS[key]["n"]
    fn, mmod, mv = mid_entry
    return dict(U=("identity",), V=("identity",), lib=lib, W8=W8, Ws=Ws, WsT=Ws.t(), n=n,
                mid=fn, mid_st=(mmod.setup(key, mv) if mmod is not None else None), gu={}, xsc={}, info=f"{lib}+{mid}")

def run_ref(st, x8, xs, h8, hs):
    M = x8.shape[0]
    if M not in st["gu"]: st["gu"][M] = torch.empty(M, 2 * st["n"], device=C.DEV, dtype=torch.bfloat16)
    gu = st["gu"][M]
    if st["lib"] == "cublas":
        if M not in st["xsc"]: st["xsc"][M] = cublas_layout(xs)              # prepared once per M, outside timing
        torch.ops.aten.copy_(gu, F.scaled_mm(x8, st["W8"].t(), st["xsc"][M], F.ScalingType.BlockWise1x128,
                                             st["WsT"], F.ScalingType.BlockWise128x128, output_dtype=torch.bfloat16))
    else:
        import deep_gemm
        deep_gemm.fp8_gemm_nt((x8, xs), (st["W8"], st["Ws"]), gu)
    st["mid"](st["mid_st"], gu, h8, hs)

def setup_states(key, module, variants, W8, Ws, with_refs, no_released):
    states, runners = {}, {}
    if with_refs:
        for lib in gemms():
            for mid, entry in middles(no_released).items():
                name = f"ref_{lib}_{mid}"
                states[name], runners[name] = ref_state(key, W8, Ws, lib, mid, entry), run_ref
    flag = getattr(module, "error_flag", None)
    for v in variants:
        states[v], runners[v] = module.setup(key, v, W8, Ws), module.run
        states[v]["_flag"] = flag
    for v, st in states.items():
        C.validate_spec(st["U"], C.MODELS[key]["n"]); C.validate_spec(st["V"], C.MODELS[key]["n"])
        print(f"== {key} {v}: U={C.spec_dims(st['U'])} V={C.spec_dims(st['V'])}", flush=True)
    return states, runners

def usable(states, M, key):
    # library references may not support every M (cuBLAS block-scaled refuses M = 1 with CUBLAS_STATUS_NOT_SUPPORTED,
    # a host-side status): try each reference once per M outside timing and leave out the unsupported ones
    d, n = C.MODELS[key]["d"], C.MODELS[key]["n"]
    out = {}
    for v, st in states.items():
        if v.startswith("ref_"):
            okm = st.setdefault("ok_M", {})
            if M not in okm:
                x8, xs = make_input(M, d)
                try:
                    run_ref(st, x8, xs, B.empty_h8(M, n), B.empty_hs(M, n)); torch.cuda.synchronize(); okm[M] = True
                except RuntimeError as e:
                    okm[M] = False; print(f"NOTE {key} {v} not supported at M={M}: {str(e)[:100]}", flush=True)
            if not okm[M]: continue
        out[v] = st
    return out

def references(x8, xs, Wfp32, states):
    gu = B.dequant(x8, xs) @ Wfp32.T                                   # IEEE FP32 GEMM of the dequantised operands
    return {v: B.reference(gu, st["U"], st["V"]) for v, st in states.items()}

def judge(h8, hs, ref, st):
    e, et, es = B.errors(h8, hs, ref)
    ok = e < B.TOL and et < B.TOL_TOKEN and es < B.TOL_SCALE
    if st.get("_flag") and st["_flag"](st): ok = False; print("ERROR FLAG: a bounded wait timed out", flush=True)
    return e, et, es, ok

def run_check(M, key, states, runners, Wfp32):
    d, n = C.MODELS[key]["d"], C.MODELS[key]["n"]
    states = usable(states, M, key)
    x8, xs = make_input(M, d)
    refs = references(x8, xs, Wfp32, states)
    good = True
    for v, st in states.items():
        h8, hs = B.empty_h8(M, n), B.empty_hs(M, n)
        runners[v](st, x8, xs, h8, hs); torch.cuda.synchronize()
        e, et, es, ok = judge(h8, hs, refs[v], st); good &= ok
        print(f"CHECK {key} {v} M={M} err={e:.5f}/{et:.5f} scale={es:.5f} " + ("PASS" if ok else "FAIL"), flush=True)
    return good

def run_timing(M, key, states, runners, Wfp32, env, path, module_name):
    d, n = C.MODELS[key]["d"], C.MODELS[key]["n"]
    states = usable(states, M, key)
    x8, xs = make_input(M, d)
    refs = references(x8, xs, Wfp32, states)
    outs = {v: (B.empty_h8(M, n), B.empty_hs(M, n)) for v in states}
    for v in states: runners[v](states[v], x8, xs, *outs[v])            # prepares per-M buffers outside capture
    torch.cuda.synchronize()
    fns = {v: (lambda v=v: runners[v](states[v], x8, xs, *outs[v])) for v in states}
    times = C.bench_graphs(fns, iters=20, reps=C.reps_for(M))
    quality = {v: judge(*outs[v], refs[v], st) for v, st in states.items()}
    ident = {v: times[v][0] for v, st in states.items() if st["U"][0] == "identity" and st["V"][0] == "identity" and quality[v][3]}
    fair_v = min(ident, key=ident.get) if ident else "none"; fair = ident.get(fair_v, float("nan"))
    floor_w = (2 * n * d + 4 * (2 * n // 128) * (d // 128)) / C.HBM_BW * 1e6     # streaming the gate/up weights and scales once
    all_ok = True
    for v, st in states.items():
        e, et, es, ok = quality[v]; all_ok &= ok
        us, spread = times[v]
        rec = dict(module=module_name, variant=v, model=key, d=d, n=n, M=M, us=us, spread=spread, err=e, err_token=et,
                   err_scale=es, ok=ok, dims_U=C.spec_dims(st["U"]), dims_V=C.spec_dims(st["V"]),
                   refs_us={r: times[r][0] for r in states if r.startswith("ref_")},
                   fair_base_us=fair, fair_base_variant=fair_v, extra_us=us - fair, floor_weight_us=floor_w,
                   info=st.get("info"), **env)
        with path.open("a") as f: f.write(json.dumps(rec) + "\n")
        print(f"TIME {key} {v} M={M} us={us:.3f} spread={100 * spread:.1f}% fair={fair:.3f} ({fair_v}) "
              f"extra={us - fair:+.3f} err={e:.5f}/{et:.5f} scale={es:.4f} " + ("PASS" if ok else "INVALID"), flush=True)
    return all_ok

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("module"); ap.add_argument("--variants", default="all"); ap.add_argument("--models", default="32B")
    ap.add_argument("--Ms", default=",".join(map(str, TIME_MS))); ap.add_argument("--check-Ms", default=",".join(map(str, CHECK_MS)))
    ap.add_argument("--check-only", action="store_true"); ap.add_argument("--no-check", action="store_true")
    ap.add_argument("--no-refs-in-check", action="store_true"); ap.add_argument("--no-released", action="store_true")
    ap.add_argument("--bringup", action="store_true", help="staged first run of new code (optionally under compute-sanitizer)")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    if a.check_only and a.no_check: ap.error("--check-only cannot be combined with --no-check")
    module = importlib.import_module(f"hidden_kernels.{a.module}")
    variants = list(module.VARIANTS) if a.variants == "all" else list(dict.fromkeys(a.variants.split(",")))
    Ms, check_Ms = [int(x) for x in a.Ms.split(",")], [int(x) for x in a.check_Ms.split(",")]
    if any(not 1 <= M <= 256 for M in Ms + check_Ms): ap.error("all M must lie in [1, 256]")
    path = Path(__file__).resolve().parent / "results" / f"{a.module}.jsonl"; path.parent.mkdir(exist_ok=True)
    env = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, job=os.environ.get("SLURM_JOB_ID", "local"),
               tag=a.tag, time=time.strftime("%Y-%m-%dT%H:%M:%S"), format="bfp8")
    torch.backends.cuda.matmul.allow_tf32 = False
    if a.bringup: return bringup(a, module, variants)
    if a.module in GATED:
        missing = [(v, k) for v in variants for k in a.models.split(",") if not B.ledger_ok(a.module, v, k)]
        if missing:
            print(f"REFUSED {a.module}: the current source (hash {B.module_hash(a.module)[:12]}) has no bring-up pass for {missing}. "
                  f"Run: bfp8_fused_bench {a.module} --bringup --variants ... first", flush=True)
            raise SystemExit(1)
    print(f"gemm libraries: {list(gemms())}; middle baselines: {list(middles(a.no_released))}", flush=True)
    all_ok = True
    for key in a.models.split(","):
        W8, Ws = make_weights(key)
        Wfp32 = B.dequant_weight_blocks(W8, Ws)
        ok = True
        if not a.no_check:
            st, ru = setup_states(key, module, variants, W8, Ws, not a.no_refs_in_check, a.no_released)
            for M in check_Ms: ok &= run_check(M, key, st, ru, Wfp32)
            del st, ru
        all_ok &= ok
        if not a.check_only and ok:
            st, ru = setup_states(key, module, variants, W8, Ws, True, a.no_released)
            for M in Ms: all_ok &= run_timing(M, key, st, ru, Wfp32, env, path, a.module)
            del st, ru
        del W8, Ws, Wfp32; torch.cuda.empty_cache()
    print("ALL CHECKS PASSED" if all_ok else "SOME CHECKS FAILED", flush=True)
    if not all_ok: raise SystemExit(1)

def bringup(a, module, variants):
    # staged first run of new code: per model and variant, M = 1, 2, 3, 37, 129, 256 in order, one launch each,
    # synchronised, error flag checked; stop everything at the first failure
    job = os.environ.get("SLURM_JOB_ID", "local"); h = B.module_hash(a.module)
    print(f"BRINGUP {a.module} hash {h[:12]} files {[os.path.basename(f) for f in B.module_files(a.module)]}", flush=True)
    for key in a.models.split(","):
        d, n = C.MODELS[key]["d"], C.MODELS[key]["n"]
        W8, Ws = make_weights(key); Wfp32 = B.dequant_weight_blocks(W8, Ws)
        for v in variants:
            st = module.setup(key, v, W8, Ws); st["_flag"] = getattr(module, "error_flag", None)
            C.validate_spec(st["U"], n); C.validate_spec(st["V"], n)
            for M in BRINGUP_MS:
                x8, xs = make_input(M, d)
                ref = references(x8, xs, Wfp32, {v: st})[v]
                h8, hs = B.empty_h8(M, n), B.empty_hs(M, n)
                module.run(st, x8, xs, h8, hs); torch.cuda.synchronize()
                e, et, es, ok = judge(h8, hs, ref, st)
                print(f"   BRINGUP {key} {v} M={M} err {e:.4f}/{et:.4f} scale {es:.4f} " + ("ok" if ok else "FAIL: bring-up stopped"), flush=True)
                if not ok:
                    print("BRINGUP FAILED", flush=True); raise SystemExit(1)
            if B.module_hash(a.module) != h:
                print("BRINGUP ABORTED: the module's source changed during the run", flush=True); raise SystemExit(1)
            B.ledger_record(a.module, v, key, job); print(f"   BRINGUP PASS " + ("(sanitizer pass, not recorded)" if os.environ.get("HK_SANITIZE") == "1" else "recorded") + f": {v} {key}", flush=True)
        del W8, Ws, Wfp32; torch.cuda.empty_cache()
    print("BRINGUP DONE", flush=True)

if __name__ == "__main__":
    main()

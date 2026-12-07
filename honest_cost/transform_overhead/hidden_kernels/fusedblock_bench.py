"""Shared same-job benchmark for the fused decode modules (gate/up FP8 GEMM + hidden transform, see README.md).

GPU entry point (from honest_cost/transform_overhead/, PYTHONPATH=<repo root>):
  python -m hidden_kernels.fusedblock_bench MODULE [--variants a,b|all] [--models 32B]
      [--Ms 1,8,16,64] [--check-Ms 1,3,8,37,64,129,256] [--check-only | --no-check] [--tag TAG]

MODULE (hidden_kernels/MODULE.py) provides VARIANTS, setup(key, variant, W8) -> st (with st["U"], st["V"] specs as in
common.py) and run(st, x8, h8, sx, sw, s) writing h8 [M, n] FP8. Optional: error_flag(st) -> bool, called after
every check and every timing (outside capture); True (a bounded wait timed out) fails the row. Every timing job also
times two references in the same process, interleaved: ref_unfused (cuBLAS FP8 GEMM + baseline v2) and codex_base (the
reference fused baseline, fusedref_base.py). The fair baseline of a row is the fastest correct identity-transform state in the
same job (the references plus any identity variant of MODULE); extra_us = us - fair. Rows go to results/MODULE.jsonl.
"""
import argparse, importlib, json, math, os, time
from pathlib import Path
import torch
from hidden_kernels import common as C
from hidden_kernels import fusedref_base as R

TOL, TOL_TOKEN = .035, .06
CHECK_MS = (1, 3, 8, 37, 64, 129, 256)
TIME_MS = (1, 8, 16, 64)
REFS = ("ref_unfused", "codex_base")


def errors(out, ref):
    if not bool(torch.isfinite(out).all()):
        return float("inf"), float("inf"), False
    delta = out - ref
    err = (delta.norm() / ref.norm().clamp(min=1e-30)).item()
    err_token = (delta.norm(dim=1) / ref.norm(dim=1).clamp(min=1e-30)).max().item()
    return err, err_token, bool(err < TOL and err_token < TOL_TOKEN)


def make_weights(key):
    d, n = C.MODELS[key]["d"], C.MODELS[key]["n"]
    gen = torch.Generator(device=C.DEV).manual_seed(20261028 + n)
    return torch.randn((2 * n, d), generator=gen, device=C.DEV, dtype=torch.bfloat16).to(C.F8)


def make_input(M, d):
    gen = torch.Generator(device=C.DEV).manual_seed(1000 + M)
    return torch.randn((M, d), generator=gen, device=C.DEV, dtype=torch.bfloat16).to(C.F8)


def setup_states(key, module, variants, W8, with_refs):
    states, runners = {}, {}
    flag = getattr(module, "error_flag", None)
    if with_refs:
        for name in REFS:
            states[name] = R.setup_base(key, W8, config="base_fused")
            runners[name] = R.run_ref_unfused if name == "ref_unfused" else R.run_base_fused
    for v in variants:
        states[v], runners[v] = module.setup(key, v, W8), module.run
        states[v]["_flag"] = flag
    for v, st in states.items():
        C.validate_spec(st["U"], C.MODELS[key]["n"]); C.validate_spec(st["V"], C.MODELS[key]["n"])
        print(f"== {key} {v}: U={C.spec_dims(st['U'])} V={C.spec_dims(st['V'])}", flush=True)
    return states, runners


def references(x8, Wfp32, sx, states):
    gu = (x8.float() * sx) @ Wfp32.T                       # IEEE FP32 GEMM of the FP8 values
    refs = {v: C.reference(gu, st["U"], st["V"]) for v, st in states.items()}
    s = (torch.stack([r.abs().amax() for r in refs.values()]).amax() / 448).clamp(min=1e-12).reshape(1)
    return refs, s


def run_check(M, key, states, runners, Wfp32, sx, sw):
    d, n = C.MODELS[key]["d"], C.MODELS[key]["n"]
    x8 = make_input(M, d)
    refs, s = references(x8, Wfp32, sx, states)
    good = True
    for v, st in states.items():
        h8 = torch.empty((M, n), device=C.DEV, dtype=C.F8)
        h8.view(torch.uint8).fill_(0x7f)                     # NaN: unwritten outputs fail
        runners[v](st, x8, h8, sx, sw, s)
        torch.cuda.synchronize()
        err, err_token, ok = errors(h8.float() * s, refs[v])
        if st.get("_flag") and st["_flag"](st):
            ok = False; print(f"ERROR FLAG {key} {v} M={M}: a bounded wait timed out", flush=True)
        good &= ok
        print(f"CHECK {key} {v} M={M} err={err:.5f}/{err_token:.5f} " + ("PASS" if ok else "FAIL"), flush=True)
    return good


def run_timing(M, key, states, runners, Wfp32, sx, sw, env, path, module_name):
    d, n = C.MODELS[key]["d"], C.MODELS[key]["n"]
    x8 = make_input(M, d)
    refs, s = references(x8, Wfp32, sx, states)
    outs = {v: torch.empty((M, n), device=C.DEV, dtype=C.F8) for v in states}
    for h in outs.values(): h.view(torch.uint8).fill_(0x7f)
    fns = {v: (lambda v=v: runners[v](states[v], x8, outs[v], sx, sw, s)) for v in states}
    times = C.bench_graphs(fns, iters=20, reps=C.reps_for(M))
    quality = {v: errors(outs[v].float() * s, refs[v]) for v in states}
    for v, st in states.items():
        if st.get("_flag") and st["_flag"](st):
            quality[v] = (*quality[v][:2], False); print(f"ERROR FLAG {key} {v} M={M}: a bounded wait timed out", flush=True)
    ident = {v: times[v][0] for v, st in states.items()
             if st["U"][0] == "identity" and st["V"][0] == "identity" and quality[v][2]}
    fair_v = min(ident, key=ident.get) if ident else "none"
    fair = ident.get(fair_v, float("nan"))
    floor_w = 2 * n * d / C.HBM_BW * 1e6                   # streaming the gate/up weights once
    all_ok = True
    for v, st in states.items():
        err, err_token, ok = quality[v]
        all_ok &= ok
        us, spread = times[v]
        rec = dict(module=module_name, variant=v, model=key, d=d, n=n, M=M, us=us, spread=spread, err=err,
                   err_token=err_token, ok=ok, dims_U=C.spec_dims(st["U"]), dims_V=C.spec_dims(st["V"]),
                   ref_unfused_us=times["ref_unfused"][0] if "ref_unfused" in times else None,
                   codex_base_us=times["codex_base"][0] if "codex_base" in times else None,
                   fair_base_us=fair, fair_base_variant=fair_v, extra_us=us - fair, floor_weight_us=floor_w,
                   info=st.get("info"), **env)
        with path.open("a") as f: f.write(json.dumps(rec) + "\n")
        print(f"TIME {key} {v} M={M} us={us:.3f} spread={100 * spread:.1f}% fair={fair:.3f} ({fair_v}) "
              f"extra={us - fair:+.3f} err={err:.5f}/{err_token:.5f} " + ("PASS" if ok else "INVALID"), flush=True)
    return all_ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("module")
    ap.add_argument("--variants", default="all")
    ap.add_argument("--models", default="32B")
    ap.add_argument("--Ms", default=",".join(map(str, TIME_MS)))
    ap.add_argument("--check-Ms", default=",".join(map(str, CHECK_MS)))
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--no-check", action="store_true")
    ap.add_argument("--no-refs-in-check", action="store_true", help="check only the module's variants")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    if a.check_only and a.no_check: ap.error("--check-only cannot be combined with --no-check")
    module = importlib.import_module(f"hidden_kernels.{a.module}")
    variants = list(module.VARIANTS) if a.variants == "all" else list(dict.fromkeys(a.variants.split(",")))
    models = a.models.split(",")
    Ms, check_Ms = [int(x) for x in a.Ms.split(",")], [int(x) for x in a.check_Ms.split(",")]
    if any(k not in C.MODELS for k in models): ap.error("unknown model")
    if any(not 1 <= M <= 256 for M in Ms + check_Ms): ap.error("all M must lie in [1, 256]")
    path = Path(__file__).resolve().parent / "results" / f"{a.module}.jsonl"
    path.parent.mkdir(exist_ok=True)
    env = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, job=os.environ.get("SLURM_JOB_ID", "local"),
               tag=a.tag, time=time.strftime("%Y-%m-%dT%H:%M:%S"))
    torch.backends.cuda.matmul.allow_tf32 = False
    all_ok = True
    for key in models:
        d = C.MODELS[key]["d"]
        W8 = make_weights(key)
        sx = torch.tensor([.5], device=C.DEV, dtype=torch.float32)
        sw = torch.tensor([2 / math.sqrt(d)], device=C.DEV, dtype=torch.float32)
        Wfp32 = W8.float() * sw
        ok = True
        if not a.no_check:
            st, ru = setup_states(key, module, variants, W8, with_refs=not a.no_refs_in_check)
            for M in check_Ms: ok &= run_check(M, key, st, ru, Wfp32, sx, sw)
            del st, ru
        all_ok &= ok
        if not a.check_only and ok:
            st, ru = setup_states(key, module, variants, W8, with_refs=True)
            for M in Ms: all_ok &= run_timing(M, key, st, ru, Wfp32, sx, sw, env, path, a.module)
            del st, ru
        del W8, Wfp32
        torch.cuda.empty_cache()
    print("ALL CHECKS PASSED" if all_ok else "SOME CHECKS FAILED", flush=True)
    if not all_ok: raise SystemExit(1)


if __name__ == "__main__":
    main()

# Check and time one block-FP8 transform-kernel module (separate-kernel setting, see README.md) against the exact
# reference, every RELEASED baseline (timed in the same job, interleaved) and the floor model. Run from
# honest_cost/transform_overhead/ (PYTHONPATH=<repo root>):
#   python -m hidden_kernels.bench_bfp8 MODULE [--variants a,b] [--models 8B,32B]
#       [--Ms 1,8,16,64,256,2048,8192] [--check-Ms ...] [--check-only | --no-check] [--tag TAG] [--no-released]
#   ... bench_bfp8 MODULE --bringup [--variants ..] [--models ..]   recommended first run of new or changed code: staged
#       M = 1, 2, 3, 37, 300, 2048, 8192, one launch each with CUDA_LAUNCH_BLOCKING=1, sync and error flag after each,
#       stop at the first failure (optionally under compute-sanitizer, with HK_SANITIZE=1).
# Module interface: VARIANTS; setup(key, variant) -> st with st["U"], st["V"] (common.py specs), st["per_token"];
# run(st, gu, h8, hs) writes h8 (M x n FP8) and hs (FP32 (M, n/128), stride (1, ld)); optional error_flag(st) -> bool.
# Baselines: common_bfp8.base_tri (provisional) plus every variant listed in bfp8_baseline_release.RELEASED (module
# bfp8_baseline); fair baseline = the fastest correct one in the same job; extra_us = us - fair. Rows go to
# results/MODULE.jsonl.
import argparse, importlib, json, os, sys, time
if '--bringup' in sys.argv: os.environ['CUDA_LAUNCH_BLOCKING'] = '1'     # before CUDA starts
import torch
from hidden_kernels import common as C
from hidden_kernels import common_bfp8 as B

HERE = os.path.dirname(os.path.abspath(__file__))
GATED = ("bfp8_baseline", "bfp8_blockhaar_a", "bfp8_blockhaar_b", "bfp8_hadamard_a", "bfp8_hadamard_b",
         "bfp8_kronecker_a", "bfp8_kronecker_b", "bfp8_fused")
BRINGUP_MS = (1, 2, 3, 37, 300, 2048, 8192)

def released_baselines(enabled):
    # {name: (run, st per key)}: the provisional Triton baseline and the released variants of bfp8_baseline
    out = {"base_tri": (lambda st, gu, h8, hs: B.base_tri(gu, h8, hs), None, None)}
    if not enabled: return out
    try:
        rel = importlib.import_module("hidden_kernels.bfp8_baseline_release").RELEASED
        mod = importlib.import_module("hidden_kernels.bfp8_baseline")
    except ImportError:
        return out
    for v in rel: out[f"bfp8_baseline:{v}"] = (mod.run, mod, v)
    return out

def run_into(fn, st, gu, M, n):
    h8, hs = B.empty_h8(M, n), B.empty_hs(M, n)
    fn(st, gu, h8, hs); torch.cuda.synchronize()
    return h8, hs

def check(mod, st, n, Ms):
    ok, rows = True, []
    for M in Ms:
        gu = B.make_gu(M, n, seed=1000 + M); ref = B.reference(gu, st["U"], st["V"])
        h8, hs = run_into(mod.run, st, gu, M, n)
        e, et, es = B.errors(h8, hs, ref)
        flag = bool(getattr(mod, "error_flag", lambda s: False)(st))
        good = e < B.TOL and et < B.TOL_TOKEN and es < B.TOL_SCALE and not flag; ok &= good
        rows.append((M, e, et, es, good, flag))
        del gu, ref, h8, hs; torch.cuda.empty_cache()
    return ok, rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("module"); ap.add_argument("--variants"); ap.add_argument("--models", default="8B,32B")
    ap.add_argument("--Ms", default=",".join(map(str, B.MS))); ap.add_argument("--check-Ms", default=",".join(map(str, B.CHECK_MS)))
    ap.add_argument("--check-only", action="store_true"); ap.add_argument("--no-check", action="store_true")
    ap.add_argument("--no-released", action="store_true", help="time only against the provisional baseline")
    ap.add_argument("--bringup", action="store_true", help="staged first run of new code (optionally under compute-sanitizer)")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    mod = importlib.import_module(f"hidden_kernels.{a.module}")
    variants = a.variants.split(",") if a.variants else list(mod.VARIANTS)
    Ms = [int(x) for x in a.Ms.split(",")]; check_Ms = [int(x) for x in a.check_Ms.split(",")]
    os.makedirs(f"{HERE}/results", exist_ok=True); path = f"{HERE}/results/{a.module}.jsonl"
    env = dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, job=os.environ.get("SLURM_JOB_ID", "local"),
               tag=a.tag, time=time.strftime("%Y-%m-%dT%H:%M:%S"), format="bfp8")
    gated = a.module in GATED
    if a.bringup: return bringup(a, mod, variants)
    bases_all = released_baselines(not a.no_released)
    all_ok = True
    for key in a.models.split(","):
        n = C.MODELS[key]["n"]
        bases = {nm: e for nm, e in bases_all.items()                     # a released baseline only if its current code
                 if e[1] is None or B.ledger_ok("bfp8_baseline", e[2], key)}   # passed bring-up for this model
        if len(bases) < len(bases_all): print(f"NOTE {key}: baselines without a bring-up pass of their current code are left out: "
                                              f"{sorted(set(bases_all) - set(bases))}", flush=True)
        print(f"baselines ({key}): {list(bases)}", flush=True)
        base_st = {name: (bm.setup(key, bv) if bm is not None else None) for name, (_, bm, bv) in bases.items()}
        for variant in variants:
            if gated and not B.ledger_ok(a.module, variant, key):
                print(f"REFUSED {a.module} {variant} {key}: the current source (hash {B.module_hash(a.module)[:12]}) has no bring-up "
                      f"pass for this variant and model. Run: bench_bfp8 {a.module} --bringup --variants {variant} --models {key}", flush=True)
                all_ok = False; continue
            st = mod.setup(key, variant)
            C.validate_spec(st["U"], n); C.validate_spec(st["V"], n)
            cU, cV = C.spec_cost(st["U"]), C.spec_cost(st["V"]); per_token = bool(st.get("per_token", False))
            print(f"== {a.module} {variant} {key}: U {st['U'][0]} {C.spec_dims(st['U'])} (c={cU}), V {st['V'][0]} "
                  f"{C.spec_dims(st['V'])} (c={cV}), per_token={per_token}", flush=True)
            if not a.no_check:
                ok, rows = check(mod, st, n, check_Ms); all_ok &= ok
                print("   check " + ("PASS" if ok else "FAIL") + ": " + "  ".join(
                    f"M={M} {e:.4f}/{et:.4f}/s{es:.4f}{' FLAG' if fl else ''}{'' if g else ' FAIL'}" for M, e, et, es, g, fl in rows), flush=True)
                if not ok: continue
            if a.check_only: continue
            print(f"   {'M':>5} {'kernel us':>10} {'spread':>6} {'fair':>8} {'(which)':>22} {'extra':>8} {'floor':>8} "
                  f"{'fl.extra':>8} {'eff':>5} {'err':>7}", flush=True)
            for M in Ms:
                gu = B.make_gu(M, n, seed=M); ref = B.reference(gu, st["U"], st["V"])
                outs = {nm: (B.empty_h8(M, n), B.empty_hs(M, n)) for nm in ["kernel", *bases]}
                fns = {"kernel": lambda: mod.run(st, gu, *outs["kernel"])}
                for nm, (fn, _, _) in bases.items():
                    fns[nm] = (lambda fn=fn, nm=nm: fn(base_st[nm], gu, *outs[nm]))
                t = C.bench_graphs(fns, iters=20 if M <= 256 else 10, reps=C.reps_for(M))
                errs = {nm: B.errors(*outs[nm], ref) for nm in outs}       # base errors vs identity: only finiteness counts
                good = errs["kernel"][0] < B.TOL and errs["kernel"][2] < B.TOL_SCALE
                if getattr(mod, "error_flag", lambda s: False)(st): good = False; print("   ERROR FLAG: a bounded wait timed out", flush=True)
                base_ok = {}
                for nm in bases:                                           # a baseline must reproduce its own reference
                    yb = B.reference(gu, ("identity",), ("identity",)); eb = B.errors(*outs[nm], yb)
                    base_ok[nm] = eb[0] < B.TOL and eb[2] < B.TOL_SCALE
                cand = {nm: t[nm][0] for nm in bases if base_ok[nm]}
                fair_v = min(cand, key=cand.get); fair = cand[fair_v]
                fl = B.floors(M, n, cU, cV, per_token)
                us, spread = t["kernel"]
                rec = dict(module=a.module, variant=variant, model=key, n=n, M=M, us=us, spread=spread,
                           fair_base_us=fair, fair_base_variant=fair_v, extra_us=us - fair,
                           base_us={nm: t[nm][0] for nm in bases}, base_ok=base_ok,
                           eff=fl["floor_us"] / us, err=errs["kernel"][0], err_scale=errs["kernel"][2], ok=good,
                           cU=cU, cV=cV, per_token=per_token, dims_U=C.spec_dims(st["U"]), dims_V=C.spec_dims(st["V"]),
                           **fl, **env)
                with open(path, "a") as f: f.write(json.dumps(rec) + "\n")
                print(f"   {M:5d} {us:10.2f} {100 * spread:5.1f}% {fair:8.2f} {fair_v:>22} {us - fair:8.2f} {fl['floor_us']:8.2f} "
                      f"{fl['floor_extra_us']:8.2f} {fl['floor_us'] / us:5.2f} {errs['kernel'][0]:7.4f}"
                      + ("" if good else "  ERR: wrong output or flag, timing invalid"), flush=True)
                del gu, ref, outs; torch.cuda.empty_cache()
            del st; torch.cuda.empty_cache()
    print("ALL CHECKS PASSED" if all_ok else "SOME CHECKS FAILED", flush=True)

def bringup(a, mod, variants):
    # staged first run of new code: per model and variant, M = 1, 2, 3, 37, 300, 2048, 8192 in order, one launch each,
    # synchronised, error flag checked; stop everything at the first failure
    job = os.environ.get("SLURM_JOB_ID", "local"); h = B.module_hash(a.module)
    print(f"BRINGUP {a.module} hash {h[:12]} files {[os.path.basename(f) for f in B.module_files(a.module)]}", flush=True)
    for key in a.models.split(","):
        n = C.MODELS[key]["n"]
        for variant in variants:
            st = mod.setup(key, variant)
            C.validate_spec(st["U"], n); C.validate_spec(st["V"], n)
            for M in BRINGUP_MS:
                gu = B.make_gu(M, n, seed=7000 + M); ref = B.reference(gu, st["U"], st["V"])
                h8, hs = run_into(mod.run, st, gu, M, n)
                e, et, es = B.errors(h8, hs, ref)
                flag = bool(getattr(mod, "error_flag", lambda s: False)(st))
                good = e < B.TOL and et < B.TOL_TOKEN and es < B.TOL_SCALE and not flag
                print(f"   BRINGUP {key} {variant} M={M} err {e:.4f}/{et:.4f} scale {es:.4f}{' FLAG' if flag else ''} "
                      + ("ok" if good else "FAIL: bring-up stopped"), flush=True)
                if not good:
                    print("BRINGUP FAILED", flush=True); raise SystemExit(1)
                del gu, ref, h8, hs; torch.cuda.empty_cache()
            if B.module_hash(a.module) != h:
                print("BRINGUP ABORTED: the module's source changed during the run", flush=True); raise SystemExit(1)
            B.ledger_record(a.module, variant, key, job); print(f"   BRINGUP PASS " + ("(sanitizer pass, not recorded)" if os.environ.get("HK_SANITIZE") == "1" else "recorded") + f": {variant} {key}", flush=True)
            del st; torch.cuda.empty_cache()
    print("BRINGUP DONE", flush=True)

if __name__ == "__main__":
    main()

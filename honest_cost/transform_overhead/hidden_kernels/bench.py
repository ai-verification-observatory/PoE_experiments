# Check and time one transform-kernel module (see README.md) against the exact reference, the frozen baseline kernel
# (common.baseline_v0) and the floor model. Run from honest_cost/transform_overhead/ (PYTHONPATH=<repo root>):
#   python -m hidden_kernels.bench MODULE [--variants a,b] [--models 8B,32B]
#                                [--Ms 1,16,64,256,2048,8192] [--check-only | --no-check] [--tag TAG]
# Results are appended to hidden_kernels/results/MODULE.jsonl, one row per (variant, model, M).
# A variant built for one model only (the module's _MODEL_OF, e.g. kronecker_a's k8 for 8B) is skipped on the others.
import argparse, importlib, json, os, time
import torch
from hidden_kernels import common as C

HERE = os.path.dirname(os.path.abspath(__file__))
TOL, TOL_TOKEN = 0.035, 0.06          # relative error vs the exact reference: whole output, worst token (FP8 alone: ~0.026)

def errors(out, ref):
    d = out - ref
    return (d.norm() / ref.norm()).item(), (d.norm(dim=1) / ref.norm(dim=1).clamp(min=1e-30)).max().item()

def run_once(mod, st, gu, s):
    M, n = gu.shape[0], gu.shape[1] // 2
    h8 = torch.empty(M, n, device=C.DEV, dtype=C.F8)
    h8.view(torch.uint8).fill_(0x7F)                    # NaN: an element the kernel does not write fails the check
    mod.run(st, gu, h8, s); torch.cuda.synchronize()
    return h8.float() * s

def check(mod, st, n, Ms):
    ok, rows = True, []
    for M in Ms:
        gu = C.make_gu(M, n, seed=1000 + M); ref = C.reference(gu, st["U"], st["V"]); s = C.static_scale(ref)
        out = run_once(mod, st, gu, s)
        if not torch.isfinite(out).all(): e, et = float("inf"), float("inf")
        else: e, et = errors(out, ref)
        good = e < TOL and et < TOL_TOKEN; ok &= good
        rows.append((M, e, et, good))
        del gu, ref, out; torch.cuda.empty_cache()
    return ok, rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("module"); ap.add_argument("--variants"); ap.add_argument("--models", default="8B,32B")
    ap.add_argument("--Ms", default=",".join(map(str, C.MS))); ap.add_argument("--check-Ms", default=",".join(map(str, C.CHECK_MS)))
    ap.add_argument("--check-only", action="store_true"); ap.add_argument("--no-check", action="store_true")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    mod = importlib.import_module(f"hidden_kernels.{a.module}")
    variants = a.variants.split(",") if a.variants else list(mod.VARIANTS)
    Ms = [int(x) for x in a.Ms.split(",")]; check_Ms = [int(x) for x in a.check_Ms.split(",")]
    os.makedirs(f"{HERE}/results", exist_ok=True); path = f"{HERE}/results/{a.module}.jsonl"
    env = dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, job=os.environ.get("SLURM_JOB_ID", "local"),
               tag=a.tag, time=time.strftime("%Y-%m-%dT%H:%M:%S"))
    all_ok, only = True, getattr(mod, "_MODEL_OF", {})
    for variant in variants:
        for key in a.models.split(","):
            if only.get(variant, key) != key:
                print(f"== {a.module} {variant} {key}: skipped, variant {variant} is for {only[variant]} only", flush=True)
                continue
            n = C.MODELS[key]["n"]
            st = mod.setup(key, variant)
            C.validate_spec(st["U"], n); C.validate_spec(st["V"], n)
            cU, cV = C.spec_cost(st["U"]), C.spec_cost(st["V"]); per_token = bool(st.get("per_token", False))
            had = [C.is_hadamard(f) for f in (st["U"][1] if st["U"][0] == "kron" else [])]
            print(f"== {a.module} {variant} {key}: U {st['U'][0]} {C.spec_dims(st['U'])} (c={cU}), V {st['V'][0]} "
                  f"{C.spec_dims(st['V'])} (c={cV}), per_token={per_token}" + (f", Hadamard factors {had}" if had else ""), flush=True)
            if not a.no_check:
                ok, rows = check(mod, st, n, check_Ms); all_ok &= ok
                print("   check " + ("PASS" if ok else "FAIL") + ": " +
                      "  ".join(f"M={M} {e:.4f}/{et:.4f}{'' if g else ' FAIL'}" for M, e, et, g in rows), flush=True)
                if not ok: continue
            if a.check_only: continue
            print(f"   {'M':>5} {'kernel us':>10} {'spread':>6} {'base_v0':>8} {'extra':>8} {'floor':>8} {'fl.extra':>8} "
                  f"{'eff':>5} {'GB/s':>6} {'err':>7}", flush=True)
            for M in Ms:
                gu = C.make_gu(M, n, seed=M); ref = C.reference(gu, st["U"], st["V"]); s = C.static_scale(ref)
                h8 = torch.empty(M, n, device=C.DEV, dtype=C.F8); hb = torch.empty(M, n, device=C.DEV, dtype=C.F8)
                t = C.bench_graphs({"kernel": lambda: mod.run(st, gu, h8, s), "base": lambda: C.baseline_v0(gu, hb, s)},
                                   iters=20 if M <= 256 else 10, reps=C.reps_for(M))
                out = h8.float() * s; e, _ = errors(out, ref)            # still right after autotuning and replays
                good = bool(torch.isfinite(out).all()) and e < TOL       # NaN errors compare false: test explicitly
                fl = C.floors(M, n, cU, cV, per_token)
                us, spread = t["kernel"]; base, _ = t["base"]
                rec = dict(module=a.module, variant=variant, model=key, n=n, M=M, us=us, spread=spread, base_us=base,
                           extra_us=us - base, eff=fl["floor_us"] / us, base_eff=fl["floor_mem_us"] / base,
                           GBps=M * n * C.BYTES_PER_ELEM / us / 1e3, err=e, ok=good, cU=cU, cV=cV, per_token=per_token,
                           dims_U=C.spec_dims(st["U"]), dims_V=C.spec_dims(st["V"]), **fl, **env)
                with open(path, "a") as f: f.write(json.dumps(rec) + "\n")
                print(f"   {M:5d} {us:10.2f} {100 * spread:5.1f}% {base:8.2f} {us - base:8.2f} {fl['floor_us']:8.2f} "
                      f"{fl['floor_extra_us']:8.2f} {fl['floor_us'] / us:5.2f} {rec['GBps']:6.0f} {e:7.4f}"
                      + ("" if good else "  ERR: wrong output, timing invalid"), flush=True)
                del gu, ref, out, h8, hb; torch.cuda.empty_cache()
            del st; torch.cuda.empty_cache()
    print("ALL CHECKS PASSED" if all_ok else "SOME CHECKS FAILED", flush=True)

if __name__ == "__main__":
    main()

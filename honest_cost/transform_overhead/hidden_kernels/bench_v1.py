# bench_v1.py: bring-up, checks and same-job interleaved timing of the protocol-v1 kernel modules (2026-12-07)
# next to the v0 modules they were copied from. bench_bfp8.py / bfp8_fused_bench.py know only
# common.reference (one U, no sign stage); this file adds the v1 reference (module.reference(st, gu), v1_reference.py) and
# otherwise follows their rules. Run from honest_cost/transform_overhead/ (PYTHONPATH=<repo root>:.):
#   python -m hidden_kernels.bench_v1 MODULE --bringup [--variants a,b] [--models 8B,32B]
#       recommended first run of a v1 module: staged M (separate setting 1, 2, 3, 4, 8, 16, 37, 64; fused 1, 2, 3, 4, 8, 13,
#       16, 29, 32; each capped at the module's MMAX), one launch each with CUDA_LAUNCH_BLOCKING=1, sync, error check
#       against the module's own reference and error flag after each, stop at the first failure (optionally under
#       compute-sanitizer, with HK_SANITIZE=1).
#   ... bench_v1 compare --arms MOD:VAR,MOD:VAR,... --models 8B [--Ms 1,8,64] [--rounds 21] [--tag T]
#       separate setting: every arm checked at --check-Ms against its own reference (TOL 3.5 % / 6 % worst token / 2 %
#       scales, error flag), then per M all arms and every bring-up-passed released baseline (base_tri, bfp8_baseline)
#       timed in ONE interleaved CUDA-graph session (as common.bench_graphs, with every round's time kept)
#   ... bench_v1 fcompare --arms MOD:VAR,... [--Ms 1,8] [--rounds 21] [--tag T]
#       fused setting (32B; x8/xs inputs and the gate|up weights inside the module), arms interleaved the same way
# Rows: results/bfp8v1_compare.jsonl (fields: setting, module, variant, protocol v0/v1/identity, signs, model, M, us,
# rounds_us, spread, fair base, extra_us, errors, ok).
import argparse, importlib, inspect, json, os, sys, time
if "--bringup" in sys.argv: os.environ["CUDA_LAUNCH_BLOCKING"] = "1"     # before CUDA starts
import torch
from hidden_kernels import common as C
from hidden_kernels import common_bfp8 as B

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = f"{HERE}/results/bfp8v1_compare.jsonl"
GATED = ("bfp8_baseline", "bfp8_blockhaar_a", "bfp8_blockhaar_b", "bfp8_hadamard_a", "bfp8_hadamard_b",
         "bfp8_kronecker_a", "bfp8_kronecker_b", "bfp8_fused",
         "bfp8v1_hadamard_b", "bfp8v1_blockhaar_a", "bfp8v1_blockhaar_b", "bfp8v1_fused")
BRINGUP_SEP = (1, 2, 3, 4, 8, 16, 37, 64)
BRINGUP_FUSED = (1, 2, 3, 4, 8, 13, 16, 29, 32)
JOB = os.environ.get("SLURM_JOB_ID", "local")


def is_fused(mod):
    return len(inspect.signature(mod.setup).parameters) == 4


def reference(mod, st, gu):
    return mod.reference(st, gu) if hasattr(mod, "reference") else B.reference(gu, st["U"], st["V"])


def labels(modname, st):
    if "protocol" in st: return st["protocol"], bool(st.get("signs", False))
    ident = st["U"][0] == "identity" and st["V"][0] == "identity"
    return ("identity" if ident else "v0"), False


def flag(mod, st):
    f = getattr(mod, "error_flag", None)
    return bool(f(st)) if f is not None else False


def judge(h8, hs, ref):
    e, et, es = B.errors(h8, hs, ref)
    return e, et, es, (e < B.TOL and et < B.TOL_TOKEN and es < B.TOL_SCALE)


def validate(st, n):
    C.validate_spec(st["U"], n); C.validate_spec(st["V"], n)
    if "Ug" in st:
        from hidden_kernels import v1_reference as R
        for k in ("Ug", "Uu", "Vs"): R.validate(st[k], n)


def bench_rounds(fns, iters, rounds=9, reps=1, warmup_ms=200):
    # common.bench_graphs' method (each fn captured `reps` times in its own CUDA graph, 3 warm-up calls before capture,
    # warmup_ms of replays, rounds interleaving the fns, iters replays per measurement), returning every round's time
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
    return times


def med(x):
    s = sorted(x); return s[len(s) // 2]


def log(rec):
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "a") as f: f.write(json.dumps(rec, default=str) + "\n")


# ---------------------------------------------------------------------------------------------------------- bring-up
def bringup(modname, variants, models):
    mod = importlib.import_module(f"hidden_kernels.{modname}")
    h = B.module_hash(modname)
    fused = is_fused(mod)
    print(f"BRINGUP {modname} hash {h[:12]} files {[os.path.basename(f) for f in B.module_files(modname)]} "
          f"({'fused' if fused else 'separate'} setting)", flush=True)
    if fused:
        from hidden_kernels import bfp8_fused_bench as FB
    for key in models:
        d, n = C.MODELS[key]["d"], C.MODELS[key]["n"]
        if fused:
            W8, Ws = FB.make_weights(key); Wfp32 = B.dequant_weight_blocks(W8, Ws)
        for v in variants:
            st = mod.setup(key, v, W8, Ws) if fused else mod.setup(key, v)
            validate(st, n)
            mmax = st.get("mmax", getattr(mod, "MMAX", 64))
            for M in [m for m in (BRINGUP_FUSED if fused else BRINGUP_SEP) if m <= mmax]:
                h8, hs = B.empty_h8(M, n), B.empty_hs(M, n)
                if fused:
                    x8, xs = FB.make_input(M, d)
                    gu = B.dequant(x8, xs) @ Wfp32.T
                    mod.run(st, x8, xs, h8, hs)
                else:
                    gu = B.make_gu(M, n, seed=7000 + M)
                    mod.run(st, gu, h8, hs)
                torch.cuda.synchronize()
                ref = reference(mod, st, gu)
                e, et, es, ok = judge(h8, hs, ref)
                fl = flag(mod, st); ok = ok and not fl
                print(f"   BRINGUP {key} {v} M={M} err {e:.4f}/{et:.4f} scale {es:.4f}{' FLAG' if fl else ''} "
                      + ("ok" if ok else "FAIL: bring-up stopped"), flush=True)
                if not ok:
                    print("BRINGUP FAILED", flush=True); raise SystemExit(1)
                del gu, ref, h8, hs; torch.cuda.empty_cache()
            if B.module_hash(modname) != h:
                print("BRINGUP ABORTED: the module's source changed during the run", flush=True); raise SystemExit(1)
            B.ledger_record(modname, v, key, JOB)
            print(f"   BRINGUP PASS " + ("(sanitizer pass, not recorded)" if os.environ.get("HK_SANITIZE") == "1" else "recorded")
                  + f": {v} {key}", flush=True)
            del st; torch.cuda.empty_cache()
        if fused: del W8, Ws, Wfp32
    print("BRINGUP DONE", flush=True)


# ------------------------------------------------------------------------------------------------------- comparisons
def parse_arms(s):
    arms = []
    for a in s.split(","):
        m, _, v = a.partition(":")
        if not m or not v: raise SystemExit(f"bad arm {a!r} (MODULE:VARIANT)")
        arms.append((m, v))
    return arms


def refuse_unpassed(arms, key):
    bad = [(m, v) for m, v in arms if m in GATED and not B.ledger_ok(m, v, key)]
    if bad:
        print(f"REFUSED {key}: no sanitized bring-up pass of the current source for {bad}", flush=True)
        raise SystemExit(1)


def compare(arms, models, Ms, check_Ms, rounds, tag):
    from hidden_kernels.bench_bfp8 import released_baselines
    env = dict(gpu=torch.cuda.get_device_name(0), gpu_uuid=str(torch.cuda.get_device_properties(0).uuid), torch=torch.__version__,
               job=JOB, tag=tag, time=time.strftime("%Y-%m-%dT%H:%M:%S"), format="bfp8", setting="separate")
    all_ok = True
    for key in models:
        refuse_unpassed(arms, key)
        n = C.MODELS[key]["n"]
        mods = {m: importlib.import_module(f"hidden_kernels.{m}") for m, _ in arms}
        sts, hashes = {}, {m: B.module_hash(m)[:12] for m in mods}
        for m, v in arms:
            st = mods[m].setup(key, v); validate(st, n); sts[(m, v)] = st
            p, sg = labels(m, st)
            print(f"== {key} arm {m}:{v} protocol {p} signs {sg} (source {hashes[m]})", flush=True)
        bases_all = released_baselines(True)
        bases = {nm: e for nm, e in bases_all.items() if e[1] is None or B.ledger_ok("bfp8_baseline", e[2], key)}
        base_st = {nm: (bm.setup(key, bv) if bm is not None else None) for nm, (_, bm, bv) in bases.items()}
        mmax = {a: sts[a].get("mmax", getattr(mods[a[0]], "MMAX", 1 << 30)) for a in sts}
        good = {}
        for a, st in sts.items():                                      # checks against each arm's own reference
            ok_a = True
            for M in [m for m in check_Ms if m <= mmax[a]]:
                gu = B.make_gu(M, n, seed=1000 + M); h8, hs = B.empty_h8(M, n), B.empty_hs(M, n)
                mods[a[0]].run(st, gu, h8, hs); torch.cuda.synchronize()
                e, et, es, ok = judge(h8, hs, reference(mods[a[0]], st, gu)); fl = flag(mods[a[0]], st); ok = ok and not fl
                ok_a &= ok
                print(f"CHECK {key} {a[0]}:{a[1]} M={M} err {e:.5f}/{et:.5f} scale {es:.5f}{' FLAG' if fl else ''} "
                      + ("PASS" if ok else "FAIL"), flush=True)
                p, sg = labels(a[0], st)
                log(dict(phase="check", module=a[0], variant=a[1], protocol=p, signs=sg, model=key, M=M, err=e,
                         err_token=et, err_scale=es, ok=ok, flag=fl, module_hash=hashes[a[0]], **env))
            good[a] = ok_a; all_ok &= ok_a
        for M in Ms:
            arms_m = [a for a in sts if good[a] and M <= mmax[a]]
            gu = B.make_gu(M, n, seed=M)
            outs = {a: (B.empty_h8(M, n), B.empty_hs(M, n)) for a in arms_m}
            outs.update({nm: (B.empty_h8(M, n), B.empty_hs(M, n)) for nm in bases})
            fns = {f"{a[0]}:{a[1]}": (lambda a=a: mods[a[0]].run(sts[a], gu, *outs[a])) for a in arms_m}
            for nm, (fn, _, _) in bases.items():
                fns[f"base:{nm}"] = (lambda fn=fn, nm=nm: fn(base_st[nm], gu, *outs[nm]))
            t = bench_rounds(fns, iters=20 if M <= 256 else 10, rounds=rounds, reps=C.reps_for(M))
            yb = B.reference(gu, ("identity",), ("identity",))
            base_ok = {nm: judge(*outs[nm], yb)[3] for nm in bases}
            cand = {nm: med(t[f"base:{nm}"]) for nm in bases if base_ok[nm]}
            fair_v = min(cand, key=cand.get); fair = cand[fair_v]
            for a in arms_m:
                e, et, es, ok = judge(*outs[a], reference(mods[a[0]], sts[a], gu))
                fl = flag(mods[a[0]], sts[a]); ok = ok and not fl; all_ok &= ok
                rs = t[f"{a[0]}:{a[1]}"]; us = med(rs)
                p, sg = labels(a[0], sts[a])
                log(dict(phase="time", module=a[0], variant=a[1], protocol=p, signs=sg, model=key, n=n, M=M, us=us,
                         rounds_us=rs, spread=(max(rs) - min(rs)) / us, fair_base_us=fair, fair_base_variant=fair_v,
                         fair_base_rounds_us=t[f"base:{fair_v}"], extra_us=us - fair, err=e, err_token=et, err_scale=es,
                         ok=ok, flag=fl, module_hash=hashes[a[0]], arms=[f"{x[0]}:{x[1]}" for x in arms_m], **env))
                print(f"TIME {key} M={M:3d} {a[0] + ':' + a[1]:42s} {p:8s} signs={int(sg)} {us:8.3f} us "
                      f"(spread {100 * (max(rs) - min(rs)) / us:4.1f}%) fair {fair:7.3f} ({fair_v}) extra {us - fair:+7.3f} "
                      f"err {e:.4f}" + ("" if ok else "  INVALID"), flush=True)
            del gu, outs; torch.cuda.empty_cache()
        del sts, base_st; torch.cuda.empty_cache()
    print("ALL CHECKS PASSED" if all_ok else "SOME CHECKS FAILED", flush=True)
    if not all_ok: raise SystemExit(1)


def fcompare(arms, Ms, check_Ms, rounds, tag):
    from hidden_kernels import bfp8_fused_bench as FB
    key = "32B"; d, n = C.MODELS[key]["d"], C.MODELS[key]["n"]
    env = dict(gpu=torch.cuda.get_device_name(0), gpu_uuid=str(torch.cuda.get_device_properties(0).uuid), torch=torch.__version__,
               job=JOB, tag=tag, time=time.strftime("%Y-%m-%dT%H:%M:%S"), format="bfp8", setting="fused")
    refuse_unpassed(arms, key)
    W8, Ws = FB.make_weights(key); Wfp32 = B.dequant_weight_blocks(W8, Ws)
    mods = {m: importlib.import_module(f"hidden_kernels.{m}") for m, _ in arms}
    hashes = {m: B.module_hash(m)[:12] for m in mods}
    sts = {}
    for m, v in arms:
        st = mods[m].setup(key, v, W8, Ws); validate(st, n); sts[(m, v)] = st
        p, sg = labels(m, st)
        print(f"== {key} fused arm {m}:{v} protocol {p} signs {sg} (source {hashes[m]})", flush=True)
    mmax = {a: sts[a].get("mmax", 256) for a in sts}
    all_ok, good = True, {}
    for a, st in sts.items():
        ok_a = True
        for M in [m for m in check_Ms if m <= mmax[a]]:
            x8, xs = FB.make_input(M, d); gu = B.dequant(x8, xs) @ Wfp32.T
            h8, hs = B.empty_h8(M, n), B.empty_hs(M, n)
            mods[a[0]].run(st, x8, xs, h8, hs); torch.cuda.synchronize()
            e, et, es, ok = judge(h8, hs, reference(mods[a[0]], st, gu)); fl = flag(mods[a[0]], st); ok = ok and not fl
            ok_a &= ok
            print(f"CHECK {key} fused {a[0]}:{a[1]} M={M} err {e:.5f}/{et:.5f} scale {es:.5f}{' FLAG' if fl else ''} "
                  + ("PASS" if ok else "FAIL"), flush=True)
            p, sg = labels(a[0], st)
            log(dict(phase="check", module=a[0], variant=a[1], protocol=p, signs=sg, model=key, M=M, err=e, err_token=et,
                     err_scale=es, ok=ok, flag=fl, module_hash=hashes[a[0]], **env))
        good[a] = ok_a; all_ok &= ok_a
    for M in Ms:
        arms_m = [a for a in sts if good[a] and M <= mmax[a]]
        x8, xs = FB.make_input(M, d); gu = B.dequant(x8, xs) @ Wfp32.T
        outs = {a: (B.empty_h8(M, n), B.empty_hs(M, n)) for a in arms_m}
        for a in arms_m: mods[a[0]].run(sts[a], x8, xs, *outs[a])      # per-M buffers outside capture
        torch.cuda.synchronize()
        fns = {f"{a[0]}:{a[1]}": (lambda a=a: mods[a[0]].run(sts[a], x8, xs, *outs[a])) for a in arms_m}
        t = bench_rounds(fns, iters=20, rounds=rounds, reps=C.reps_for(M))
        ids = {a: med(t[f"{a[0]}:{a[1]}"]) for a in arms_m if labels(a[0], sts[a])[0] == "identity"}
        fair_a = min(ids, key=ids.get) if ids else None
        fair = ids[fair_a] if fair_a else float("nan")
        for a in arms_m:
            e, et, es, ok = judge(*outs[a], reference(mods[a[0]], sts[a], gu))
            fl = flag(mods[a[0]], sts[a]); ok = ok and not fl; all_ok &= ok
            rs = t[f"{a[0]}:{a[1]}"]; us = med(rs)
            p, sg = labels(a[0], sts[a])
            log(dict(phase="time", module=a[0], variant=a[1], protocol=p, signs=sg, model=key, n=n, M=M, us=us,
                     rounds_us=rs, spread=(max(rs) - min(rs)) / us, fair_base_us=fair,
                     fair_base_variant=(f"{fair_a[0]}:{fair_a[1]}" if fair_a else None),
                     fair_base_rounds_us=(t[f"{fair_a[0]}:{fair_a[1]}"] if fair_a else None), extra_us=us - fair,
                     err=e, err_token=et, err_scale=es, ok=ok, flag=fl, module_hash=hashes[a[0]],
                     arms=[f"{x[0]}:{x[1]}" for x in arms_m], **env))
            print(f"TIME {key} fused M={M:3d} {a[0] + ':' + a[1]:28s} {p:8s} {us:8.3f} us (spread "
                  f"{100 * (max(rs) - min(rs)) / us:4.1f}%) vs identity {us - fair:+7.3f} err {e:.4f}" + ("" if ok else "  INVALID"),
                  flush=True)
        del outs; torch.cuda.empty_cache()
    print("ALL CHECKS PASSED" if all_ok else "SOME CHECKS FAILED", flush=True)
    if not all_ok: raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("module", help="a v1 module (with --bringup), or 'compare' / 'fcompare'")
    ap.add_argument("--bringup", action="store_true"); ap.add_argument("--variants"); ap.add_argument("--models", default="8B,32B")
    ap.add_argument("--arms"); ap.add_argument("--Ms", default="1,8,64"); ap.add_argument("--check-Ms", default="1,3,8,37,64")
    ap.add_argument("--rounds", type=int, default=21); ap.add_argument("--tag", default="")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    Ms = [int(x) for x in a.Ms.split(",")]; cMs = [int(x) for x in a.check_Ms.split(",")]
    if a.module in ("compare", "fcompare"):
        if a.bringup or not a.arms: raise SystemExit("compare / fcompare need --arms and no --bringup")
        arms = parse_arms(a.arms)
        if a.module == "compare": return compare(arms, a.models.split(","), Ms, cMs, a.rounds, a.tag)
        return fcompare(arms, Ms, cMs, a.rounds, a.tag)
    if not a.bringup: raise SystemExit("a module name needs --bringup (timing: compare / fcompare)")
    mod = importlib.import_module(f"hidden_kernels.{a.module}")
    variants = a.variants.split(",") if a.variants else list(mod.VARIANTS)
    return bringup(a.module, variants, a.models.split(","))


if __name__ == "__main__":
    main()

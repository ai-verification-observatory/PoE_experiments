# Tables of neuron_quality.py's rows (CPU, seconds): per model and format, KL vs the BF16 master for every transform and
# quantiser; with all-window rows (NQ_ALL_WINDOWS=1), 95% bootstrap CIs over windows of the mean KL and of the paired
# difference to residual-only (same format, quantiser and calibration). Usage: python common/neuron_quality_tables.py <model short>
import sys, glob, json
import numpy as np

KINDS = ["unrot", "resid", "block32", "block128", "block256", "hadamard", "kron"]
import os
OUT = os.environ.get("NQ_OUT_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "honest_cost",
                                                "quality_neuron_side", "results"))   # results_v1: version 1, 1 x 128 FP8 activations
B, SEED = 10000, 0
REPS = {}                         # repeats of a configuration in other jobs (NQ_REPEAT): the cross-job spread
DRAWS = {}                        # (fmt, quant, kind, cal, budget) -> {neuron seed: row}: draws of a neuron-side transform
DRAW1 = 5000                      # the first draw's NSEED (the main tables use it)

def rows(model):
    out = {}; REPS.clear(); DRAWS.clear()
    for f in sorted(glob.glob(f"{OUT}/rows/{model}__*.jsonl")):
        for l in open(f):
            r = json.loads(l)
            if r["fmt"] == "fp8" and r["quant"] == "gptq" and r.get("fp8_cal_seed") is None: continue   # unseeded: superseded
            k5 = (r["fmt"], r["quant"], r["kind"], r["cal_mode"], r["budget"])
            if r.get("neuron_seed") is not None and not r.get("repeat"): DRAWS.setdefault(k5, {})[r["neuron_seed"]] = r
            if r.get("neuron_seed") not in (None, DRAW1): continue            # further draws: only in the draws table
            if r.get("repeat"): REPS.setdefault((r["fmt"], r["quant"], r["kind"], r["cal_mode"], r["budget"]), []).append(r); continue
            out[(r["fmt"], r["quant"], r["kind"], r["cal_mode"], r["budget"])] = r     # the last logged row wins
    return out

def boot(w, ref=None):
    # mean and 95% percentile CI over windows (paired with ref's windows if given: the CI of the difference)
    w = np.asarray(w); d = w - np.asarray(ref) if ref is not None else w
    idx = np.random.default_rng(SEED).integers(0, len(d), (B, len(d)))
    m = d[idx].mean(1)
    return d.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)

def table(model):
    R = rows(model)
    budgets = sorted({k[4] for k in R if k[4]})
    for fmt in ("fp8", "mxfp4"):
        act = {"fp8": "per-token FP8", "mxfp4": "MXFP8"}[fmt]
        if not any(k[0] == fmt for k in R): continue
        print(f"\n### {model}, {'FP8 W8A8' if fmt == 'fp8' else 'MXFP4 W4A8'}: KL vs master, 16 windows; `{act} acts / BF16 acts`; "
              f"GPTQ budget {budgets}\n")
        print("| transform | BF16 weights | RTN | GPTQ (deployed cal) | GPTQ (logged cal) | GPTQ deployed - resid |")
        print("|---|---|---|---|---|---|")
        res = {q: R.get((fmt, q, "resid", "deployed" if q == "gptq" else None, budgets[-1] if q == "gptq" and budgets else None))
               for q in ("none", "rtn", "gptq")}
        for kind in KINDS:
            c = []
            for q, cm in (("none", None), ("rtn", None), ("gptq", "deployed"), ("gptq", "logged")):
                r = R.get((fmt, q, kind, cm, budgets[-1] if q == "gptq" and budgets else None))
                c.append(f"{r['kl']:.4f} / {r['kl_a16']:.4f}" if r else "")
            r, r0 = R.get((fmt, "gptq", kind, "deployed", budgets[-1] if budgets else None)), res["gptq"]
            c.append(f"{r['kl'] - r0['kl']:+.4f}" if r and r0 else "")
            print(f"| {kind} | " + " | ".join(c) + " |")
        allw = [(k, r) for k, r in R.items() if k[0] == fmt and "kl_all_windows" in r]
        if allw:
            n = len(allw[0][1]["kl_all_windows"])
            print(f"\nAll {n} windows, {act} activations: mean KL [95% bootstrap CI over windows, B = {B}]; paired difference to resid\n")
            print("| transform | quant | cal | KL all windows | minus resid |"); print("|---|---|---|---|---|")
            for kind in KINDS:
                for q, cm in (("rtn", None), ("gptq", "deployed"), ("gptq", "logged")):
                    k = (fmt, q, kind, cm, budgets[-1] if q == "gptq" and budgets else None); r = R.get(k)
                    if not r or "kl_all_windows" not in r: continue
                    m, lo, hi = boot(r["kl_all_windows"])
                    r0 = R.get((fmt, q, "resid", cm, k[4]))
                    dd = ""
                    if r0 and "kl_all_windows" in r0 and kind != "resid":
                        dm, dlo, dhi = boot(r["kl_all_windows"], r0["kl_all_windows"]); dd = f"{dm:+.4f} [{dlo:+.4f}, {dhi:+.4f}]"
                    print(f"| {kind} | {q} | {cm or '-'} | {m:.4f} [{lo:.4f}, {hi:.4f}] | {dd} |")

def final(model, budget="1024x8192"):
    # the final tables: per format, transform x {RTN, GPTQ (deployed)}: kl / kl_a16 on the 16 windows, ppl (all windows),
    # the all-window KL with its bootstrap CI and the paired bootstrap CI of the per-window difference to resid
    R = rows(model); out = []
    for fmt in ("fp8", "mxfp4"):
        if not any(k[0] == fmt for k in R): continue
        act = {"fp8": "per-token FP8", "mxfp4": "MXFP8"}[fmt]
        n = next((len(r["kl_all_windows"]) for k, r in R.items() if k[0] == fmt and "kl_all_windows" in r), 0)
        print(f"\n### {model}, {'FP8 W8A8' if fmt == 'fp8' else 'MXFP4 W4A8'} ({act} activations), GPTQ {budget}, deployed calibration\n")
        print(f"kl / kl_a16: KL per token on the 16 KL windows with {act} / BF16 activations; ppl: all {n} windows, {act} "
              f"activations; KL{n}: mean over all {n} windows [95% bootstrap CI over windows, B = {B}]; minus resid: paired "
              f"bootstrap CI of the per-window difference.\n")
        print(f"| transform | RTN kl / kl_a16 | RTN ppl | RTN KL{n} | RTN minus resid | GPTQ kl / kl_a16 | GPTQ ppl | GPTQ KL{n} | GPTQ minus resid |")
        print("|---|---|---|---|---|---|---|---|---|")
        for kind in KINDS:
            c = []
            for q, cm, b in (("rtn", None, None), ("gptq", "deployed", budget)):
                r, r0 = R.get((fmt, q, kind, cm, b)), R.get((fmt, q, "resid", cm, b))
                if not r: c += ["", "", "", ""]; continue
                c += [f"{r['kl']:.4f} / {r['kl_a16']:.4f}", f"{r['ppl']:.3f}"]
                if "kl_all_windows" in r:
                    m, lo, hi = boot(r["kl_all_windows"]); c.append(f"{m:.4f} [{lo:.4f}, {hi:.4f}]")
                    if kind != "resid" and r0 and "kl_all_windows" in r0:
                        dm, dlo, dhi = boot(r["kl_all_windows"], r0["kl_all_windows"])
                        c.append(f"{dm:+.4f} [{dlo:+.4f}, {dhi:+.4f}] ({100 * dm / np.mean(r0['kl_all_windows']):+.1f}%)")
                    else: c.append("")
                else: c += ["", ""]
            print(f"| {kind} | " + " | ".join(c) + " |")
        print(f"\nBF16 weights (transform alone) and the residual-only GPTQ with logged (BF16-activation) calibration:\n")
        print("| transform | BF16 weights kl / kl_a16 | ppl |"); print("|---|---|---|")
        for kind in KINDS:
            r = R.get((fmt, "none", kind, None, None))
            if r: print(f"| {kind} | {r['kl']:.4f} / {r['kl_a16']:.4f} | {r['ppl']:.3f} |")
        for kind in ("unrot", "resid"):
            r = R.get((fmt, "gptq", kind, "logged", budget))
            if r: print(f"| {kind}, GPTQ logged calibration | {r['kl']:.4f} / {r['kl_a16']:.4f} | {r['ppl']:.3f} |"
                        + (f" KL{n} {np.mean(r['kl_all_windows']):.4f}" if "kl_all_windows" in r else ""))

def draws(model, budget="1024x8192"):
    # per transform, format and quantiser: KL146 of each draw, mean +- sd over draws, against resid (GPTQ: the mean of its
    # cross-job repeats, per window), per-draw paired bootstrap CIs, and the verdict of the rule fixed before the runs
    # (README.md of honest_cost/quality_neuron_side): s = sqrt(s_draw^2 + s_job^2); resolved if |mean d| > 2 s and every per-draw CI excludes 0
    # with the sign of mean d; not resolved if |mean d| < s or per-draw CIs of opposite signs; marginal otherwise
    R = rows(model)
    for fmt in ("fp8", "mxfp4"):
        for q, cm, b in (("rtn", None, None), ("gptq", "deployed", budget)):
            k0 = (fmt, q, "resid", cm, b)
            if k0 not in R or "kl_all_windows" not in R[k0]: continue
            res = [R[k0]] + REPS.get(k0, [])
            W0 = np.mean([r["kl_all_windows"] for r in res], 0)          # resid per window, averaged over its repeats
            v0 = [float(np.mean(r["kl_all_windows"])) for r in res]; m0 = np.mean(v0)
            s_job = np.std(v0, ddof=1) if len(v0) > 1 else 0.0
            print(f"\n### {model}, {'FP8 W8A8' if fmt == 'fp8' else 'MXFP4 W4A8'}, {q.upper()}{' (deployed calibration)' if cm else ''}: "
                  f"KL146 over neuron-side draws\n")
            print(f"resid KL146 {m0:.5f} over {len(v0)} job(s) {[round(x, 5) for x in v0]}, cross-job sd s_job = {s_job:.5f}"
                  + (" (RTN: one job; deterministic weights, cross-job spread not measured, taken as 0)" if len(v0) == 1 else "") + "\n")
            print("| transform | KL146 per draw (seed 5000 / 6000 / 7000) | mean +- sd | mean - resid | s_draw | per-draw paired CI vs resid | verdict |")
            print("|---|---|---|---|---|---|---|")
            for kind in KINDS[2:]:
                D = DRAWS.get((fmt, q, kind, cm, b), {})
                D = {sd: r for sd, r in D.items() if "kl_all_windows" in r}
                if not D: continue
                seeds = sorted(D); v = np.array([np.mean(D[sd]["kl_all_windows"]) for sd in seeds]); d = v - m0
                s_draw = np.std(d, ddof=1) if len(d) > 1 else float("nan"); s_tot = np.sqrt(np.nan_to_num(s_draw) ** 2 + s_job ** 2)
                cis = [boot(D[sd]["kl_all_windows"], W0) for sd in seeds]
                sgn = np.sign(d.mean())
                excl = [lo > 0 if sgn > 0 else hi < 0 for _, lo, hi in cis]
                opposite = any(lo > 0 for _, lo, hi in cis) and any(hi < 0 for _, lo, hi in cis)
                if len(d) < 3: verdict = f"({len(d)} draw(s) so far)"
                elif abs(d.mean()) < s_tot or opposite: verdict = "not resolved"
                elif abs(d.mean()) > 2 * s_tot and all(excl): verdict = "resolved"
                else: verdict = "marginal"
                print(f"| {kind} | {' / '.join(f'{x:.5f}' for x in v)} | {v.mean():.5f} +- {s_draw:.5f} | {d.mean():+.5f} ({100 * d.mean() / m0:+.1f}%) | "
                      f"{s_draw:.5f} | " + "; ".join(f"{m:+.5f} [{lo:+.5f}, {hi:+.5f}]" for m, lo, hi in cis) + f" | {verdict} |")

def spread(model):
    R = rows(model)
    if not REPS: return
    print("\nCross-job repeats (same configuration, separate jobs): kl / kl_a16 [kl_all]\n")
    for k, reps in sorted(REPS.items(), key=str):
        rs = ([R[k]] if k in R else []) + reps
        f = lambda r: f"{r['kl']:.4f} / {r['kl_a16']:.4f}" + (f" [{r['kl_all']:.4f}]" if "kl_all" in r else "")
        kls = [r["kl"] for r in rs]; ka = [r["kl_all"] for r in rs if "kl_all" in r]
        print(f"- {k}: " + "; ".join(f"job {r['job']}: {f(r)}" for r in rs) + f"; range kl {100 * (max(kls) - min(kls)) / np.mean(kls):.1f}%"
              + (f", kl_all {100 * (max(ka) - min(ka)) / np.mean(ka):.1f}% of the mean" if len(ka) > 1 else ""))

if __name__ == "__main__":
    if "--draws" in sys.argv: draws(sys.argv[1])
    else: (final if "--final" in sys.argv else table)(sys.argv[1]); spread(sys.argv[1])

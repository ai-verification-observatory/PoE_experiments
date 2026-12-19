#!/usr/bin/env python3
"""Blue v3: v2's inspection with its two known defects fixed (README.md). CPU only: stdlib, scipy
(Student-t and Poisson tails) and model.py. Everything else is imported from calib_v2 / calib_v1 unchanged.

Fix 1, the ledger's low-rank aggregation (calib_v2.ledger took the largest selected rank among all tensors and applied
its usable fraction to every tensor, so one expensive tensor lowered the charge for all the others):
  - the deadline is turned into one MAC budget B (multiply-adds per weight, averaged over all weights; model.py lo
    bound, continuous instead of the 0.001 grid). Low rank adds only tensor-core work (no extra reads), and model.py's
    tensor time is linear in the MACs, so any mix of cheated tensors fits iff sum_t w_t x_t r_t <= B.
  - S_L = the largest saving red can buy with B: a fractional multiple-choice knapsack over (tensor, rank) options,
    s_t(r) = -1/2 log2(1 - a_r) - 8 r / d for every rank r the inspection measured (and the record's own r*). Each
    tensor contributes the upper concave hull of its options; the LP optimum takes hull segments by saving per MAC.
    With equal ranks it equals v2's top-f rule; an expensive tensor now costs only its own share of B.
  - resid (per neuron): exact per-neuron knapsack when the records carry per-tensor neuron bins (inspect_v3), else a
    sound upper bound from v2's pooled bins: neurons grouped by their tensor's r*, class r's top share bounded by
    min(class total, pooled top share), the LP over classes, capped by the pooled top share at B / r_min.
  - W and X: their per-unit cost is a constant of the type and challenge (no per-tensor statistic enters f), so v2's
    top-f sum is already the worst case; unchanged. D: unchanged (pass/fail, S6' dropped in v2).
Fix 2, insurance thresholds with an explicit false-alarm budget:
  - ALPHA = 1e-3 false alarms per full inspection of one honest commit, for each honest population (real-model weights;
    the pipeline's Gaussian originals). Union bound: ALPHA / K per statistic (K = 183 thresholds), then over the
    statistic's production tests (128 per tensor family, 128 layers, 16 groups of 8).
  - tau_v3 = max(tau_v2, tau_real, tau_null) in the suspicious direction (never tighter than v2), with
      tau_real: Student-t prediction bound m + t_{n-1}(1 - a_t) s sqrt(1 + 1/n) over all real values of the three
                models (normalised as v2: 140 tensors per family, 140 layers, 17 groups);
      tau_null: the same bound over the pipeline's Gaussian originals, full-scale run, EVEN layers (64 per family, 64
                layers) and groups 0-7; for extreme-value statistics (maxima, minima) the larger of that and a Gumbel
                quantile; for E2_zero_share a quasi-Poisson count bound (zero counts are overdispersed, measured).
    The odd layers and groups 8-15 of the full-scale run are the null's hold-out.

  python commitment/inspection/calib_v3.py          -> v3_thresholds.json, logs/blue3_verify.json, printed report
"""
import json
import math
import os
import re
import statistics as st
import sys

from scipy import stats as SS

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import model as MD  # noqa: E402
import calib_v2 as C2  # noqa: E402
from calib_v1 import orient  # noqa: E402

ALPHA = 1e-3                                   # false alarms per full inspection of one honest commit
NPROD = {"tensor": 128, "layer": 128, "cross": 16}
NUMEL_PROD = 25600 * 5120                      # weights per tensor at the production shape
RS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 1024)  # ranks with a recorded a_r (inspect_v2.ledger_L)
EXTREME = re.compile(r"(_max$|_max_|max_offdiag|lammin|smin_smax|_exact_max|sketch_max)")
FULL = os.path.join(HERE, "v2_full_raw.json")
OUT_TH = os.path.join(HERE, "v3_thresholds.json")
OUT_VER = os.path.join(HERE, "logs", "blue3_verify.json")


# =====================================================================================================================
# Fix 1: the ledger
# =====================================================================================================================
_B = {}


def mac_budget(chal, m):
    """Largest MACs per weight (mean over all weights) whose rebuild work keeps the response within margin m, model.py
    lo bound, low-rank cheat (no extra reads: e = 0). Bisection on c at f = 1; since the cheat changes only the
    tensor-core time, which is linear in the MACs, any mix with mean cost <= B fits (f_max(c) = min(1, B / c))."""
    key = (chal, m)
    if key in _B:
        return _B[key]
    des = C2.SPARSE if chal == "sparse" else C2.BULK
    honest, th = des["honest_work"], des["honest_derived_s"]

    def ok(c):
        if chal == "sparse":
            cheat = {"req128": C2.U_SP, "mac_bf16": C2.U_SP * 128 * c, "hash_compressions": 163}
        else:
            cheat = {"hbm_bytes": MD.P["weights"], "mac_bf16": MD.P["weights"] * c, "hash_compressions": 163}
        return MD.times(MD.mix(honest, cheat, {}, 1.0))[0] / th <= 1 + m
    lo, hi = 0.0, 1e7
    if not ok(0.0):
        _B[key] = 0.0
        return 0.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if ok(mid) else (lo, mid)
    _B[key] = lo
    return lo


def f_L(chal, m, r):
    """Usable fraction for one rank (v3: min(1, B / r); v2's f_max(r) is the same up to its 0.001 grid)."""
    return min(1.0, mac_budget(chal, m) / r) if r > 0 else 1.0


def hull_segments(pts):
    """Upper concave hull from (0, 0) through (cost, saving) points; returns its segments (dc, ds), slopes decreasing."""
    H = [(0.0, 0.0)]
    for c, s in sorted(set(pts)):
        if s <= H[-1][1]:
            continue                                              # costs more, saves no more: never chosen
        while len(H) >= 2:
            (x0, y0), (x1, y1) = H[-2], H[-1]
            if (x1 - x0) * (s - y0) - (y1 - y0) * (c - x0) >= 0:  # H[-1] on or below the chord: not on the hull
                H.pop()
            else:
                break
        H.append((float(c), float(s)))
    return [(c1 - c0, s1 - s0) for (c0, s0), (c1, s1) in zip(H, H[1:])]


def knapsack(items, budget):
    """Fractional knapsack: items (cost, gain) with cost > 0, budget >= 0. Returns (gain, cost used, items taken)."""
    rem, g, used = budget, 0.0, []
    for c, s in sorted(items, key=lambda x: -x[1] / x[0]):
        if rem <= 0:
            break
        y = min(1.0, rem / c)
        g += y * s
        rem -= y * c
        used.append((c, s, y))
    return g, budget - rem, used


def l_points(rec, d):
    """(rank, saving in bits per weight) options of one tensor record: every recorded a_r, plus the record's own
    (L_rstar, L_s) (the only option when a record carries no a_r, e.g. the probe's)."""
    pts = []
    for r in RS:
        a = rec.get(f"L_a{r}")
        if isinstance(a, (int, float)):
            s = C2.bits(a) - 8 * r / d
            if s > 0:
                pts.append((r, s))
    r0, s0 = rec.get("L_rstar", 0) or 0, rec.get("L_s", 0.0) or 0.0
    if r0 > 0 and s0 > 0:
        pts.append((r0, s0))
    return pts


def l_mixed(T, d, B):
    """S_L * 8 (bits per weight, mean over all weights) for the mixed form: LP over (tensor, rank)."""
    N = len(T)
    items = []
    for rec in T.values():
        for dc, ds in hull_segments(l_points(rec, d)):
            items.append((dc / N, ds / N))
    g, used, take = knapsack(items, B)
    return g, used


def l_resid(M, B):
    """S_L * 8 under resid (per neuron, each neuron at its own tensor's r*). Exact with per-tensor bins
    (L_rowbins, from inspect_v3), else the class bound from the pooled bins (module docstring)."""
    T = M["tensor"]
    N = len(T)
    if any("L_rowbins" in s for s in T.values()):
        items = []
        for s in T.values():
            r, b = s.get("L_rstar", 0) or 0, s.get("L_rowbins") or []
            nb = len(b)
            items += [(r / (nb * N), v / (nb * N)) for v in b if r > 0 and v > 0]
        g, used, _ = knapsack(items, B)
        return g, "exact (per-tensor bins)"
    bins = M["bins"]["L"]
    nb = len(bins)
    classes = {}
    for s in T.values():
        r, v = s.get("L_rstar", 0) or 0, s.get("L_sres", 0.0) or 0.0
        if r > 0 and v > 0:
            c = classes.setdefault(r, [0.0, 0.0])
            c[0] += v / N
            c[1] += 1 / N
    if not classes:
        return 0.0, "class bound (no positive class)"
    items = []
    for r, (Tr, pr) in classes.items():
        acc = share = 0.0
        for v in bins:                                        # descending
            if v <= 0 or acc >= Tr - 1e-15 or share >= pr - 1e-15:
                break
            dk = min(1 / nb, pr - share, (Tr - acc) / v)
            items.append((r * dk, v * dk))
            acc += v * dk
            share += dk
    g, used, _ = knapsack(items, B)
    cap = C2.topmean_bins(bins, min(1.0, B / min(classes)))
    return min(g, cap), "class bound (pooled bins)"


def ledger(M, typ, chal, m, d=None):
    """v3 ledger: as calib_v2.ledger, with S_L from the knapsack. W and X unchanged (constant cost per unit)."""
    T = M["tensor"]
    L = M["layer"]
    d = d or M.get("meta", {}).get("d", 5120)
    B = mac_budget(chal, m)
    fW, fX = C2.f_class("W", typ, chal, m), C2.f_class("X", typ, chal, m)
    if typ == "resid":
        gL, how = l_resid(M, B)
        SL = gL / 8
        SW = C2.topmean_bins(M["bins"]["W"], fW) / 8
        SX = (C2.topmean_bins(M["bins"]["X"], fX) + fX * max(0.0, M["X"]["delta_bits_R4"])) / 8
    else:
        gL, _ = l_mixed(T, d, B)
        how = "LP over (tensor, rank)"
        SL = gL / 8
        w = []
        for tk in T:
            l, fam = tk.split(":")
            w.append(0.0 if fam == "gate" else L[l]["W_s_up" if fam == "up" else "W_s_down"])
        SW = C2.topshare(w, fW) / 8
        SX = C2.topshare([s.get("X_s", 0.0) for s in T.values()], fX) / 8
    return dict(S_L=SL, S_W=SW, S_X=SX, S_D=0.0, total=SL + SW + SX, B=B, f_W=fW, f_X=fX, L_form=how)


# =====================================================================================================================
# Fix 2: thresholds with an explicit false-alarm budget
# =====================================================================================================================
def tpred(n, at):
    """Student-t prediction factor for one future value at one-sided level at, from n samples."""
    if n < 3:
        return math.inf
    return SS.t.isf(at, n - 1) * math.sqrt(1 + 1 / n)


def gumbel_k(n, at):
    """Distance of the Gumbel at-quantile from the mean, in sd units (moment fit), with the same small-sample
    inflation as the t bound (factor tpred / z)."""
    k = math.sqrt(6) / math.pi * (math.log(1 / at) - 0.5772156649)
    return k * tpred(n, at) / SS.norm.isf(at)


def side_bound(vals, at, extreme):
    """Oriented upper bound (larger = suspicious) at one-sided level at from a sample."""
    n = len(vals)
    if n == 0:
        return -math.inf, None
    m = st.mean(vals)
    s = st.stdev(vals) if n > 1 else 0.0
    q = tpred(n, at)
    if extreme:
        q = max(q, gumbel_k(n, at))
    return (m + q * s if s > 0 else m), dict(n=n, mean=m, sd=s, q=q)


def fa_side(info, tau_o, nprod, extreme):
    """False alarms per inspection (union over nprod tests, capped at 1) of an oriented threshold under a side's fitted
    model: Student-t predictive, and for extreme-value statistics the larger of that and the Gumbel point fit."""
    if not info or info.get("n", 0) == 0 or not math.isfinite(tau_o):
        return None
    m, s, n = info["mean"], info["sd"], info["n"]
    if s == 0:
        return 0.0 if tau_o >= m else 1.0
    p = float(SS.t.sf((tau_o - m) / (s * math.sqrt(1 + 1 / n)), n - 1)) if n >= 3 else 1.0
    if extreme:
        beta = s * math.sqrt(6) / math.pi
        mu = m - 0.5772156649 * beta
        p = max(p, -math.expm1(-math.exp(-(tau_o - mu) / beta)))
    return min(1.0, nprod * p)


def fa_count(qp, tau_share, nprod, numel=NUMEL_PROD):
    """False alarms per inspection of a zero-count threshold (share) under the quasi-Poisson bound's parameters."""
    k = math.floor(tau_share * numel + 1e-9)
    return min(1.0, nprod * float(SS.poisson.sf(math.floor(k / qp["D_U"]), qp["lam_U"] / qp["D_U"])))


def qp_count_bound(counts, numel_each, at_rate, at_tail, nprod, numel_prod):
    """Quasi-Poisson bound for a rare-event count (E2 zeros): X / D ~ Poisson(lambda / D). Upper confidence bounds
    for the per-element rate (exact Poisson, chi-square) and the dispersion D (chi-square on the Pearson statistic),
    each at at_rate / 2; then the smallest k with nprod * P(X > k) <= at_tail at the production shape."""
    K, n = sum(counts), len(counts)
    p_hat = K / (n * numel_each)
    p_U = 0.5 * SS.chi2.isf(at_rate / 2, 2 * (K + 1)) / (n * numel_each)
    mu = K / n
    pearson = sum((c - mu) ** 2 for c in counts) / mu
    D_hat = pearson / (n - 1)
    D_U = max(1.0, pearson / SS.chi2.ppf(at_rate / 2, n - 1))
    lam = p_U * numel_prod

    def tail(k, lam_, D_):
        return SS.poisson.sf(math.floor(k / D_), lam_ / D_)
    k = 0
    while nprod * tail(k, lam, D_U) > at_tail:
        k += 1
    return dict(k=k, p_hat=p_hat, p_U=p_U, lam_hat=p_hat * numel_prod, lam_U=lam, D_hat=D_hat, D_U=D_U,
                fa_per_stat_at_k=nprod * tail(k, lam, D_U),
                n=n, total=K)


def full_null():
    """{(scope, fam, key): {"even": [...], "odd": [...]}} normalised values of the full-scale Gaussian run; even = even
    layers and groups 0-7 (calibration), odd = odd layers and groups 8-15 (hold-out)."""
    R = json.load(open(FULL))
    M = R["model"]
    meta, null = M["meta"], M["null"]
    G = {}
    for tk, s in M["tensor"].items():
        l, fam = tk.split(":")
        h = "even" if int(l) % 2 == 0 else "odd"
        for k, v in s.items():
            if k.startswith(C2.LEDGER_KEYS) or isinstance(v, bool) or not isinstance(v, (int, float)) or orient(k) is None:
                continue
            G.setdefault(("tensor", fam, k), {}).setdefault(h, []).append(C2.norm("tensor", k, v, meta, null))
    for l, s in M["layer"].items():
        h = "even" if int(l) % 2 == 0 else "odd"
        for k, v in s.items():
            if k.startswith(C2.LEDGER_KEYS) or orient(k) is None or not isinstance(v, (int, float)):
                continue
            G.setdefault(("layer", "-", k), {}).setdefault(h, []).append(C2.norm("layer", k, v, meta, null))
    for gi, g in M["group"].items():
        h = "even" if int(gi) < 8 else "odd"
        for k, v in g["cross"].items():
            if orient(k) is None or not isinstance(v, (int, float)) or isinstance(v, bool):
                continue
            G.setdefault(("cross", "-", k), {}).setdefault(h, []).append(C2.norm("cross", k, v, meta, null))
    return R, G


def build_thresholds():
    TH2 = json.load(open(os.path.join(HERE, "v2_thresholds.json")))
    Greal = C2.collect()
    R, Gnull = full_null()
    K = len(TH2)
    a_s = ALPHA / K
    TH = {}
    for name, t2 in sorted(TH2.items()):
        scope, fam, key = name.split("|")
        o = orient(key)
        nprod = NPROD[scope]
        at = a_s / nprod
        rec = dict(t2)
        rec.update(tau_v2=t2["tau"], alpha_stat=a_s, alpha_test=at, n_prod=nprod)
        if o == "hard":
            rec.update(binding="hard", n_real=None, n_null=None, note="fires only on non-finite values; alpha = 0")
            TH[name] = rec
            continue
        sg = 1 if o == "count" else o
        real = [sg * v for r in ("fit", "hold32", "14B", "8B") for v in Greal.get((scope, fam, key), {}).get(r, [])]
        nl = Gnull.get((scope, fam, key), {})
        null_even = [sg * v for v in nl.get("even", [])]
        ext = bool(EXTREME.search(key))
        t_v2 = sg * t2["tau"]
        # real side: the Student-t model (layers differ systematically; their spread is the sd, not an iid maximum)
        t_real, info_r = side_bound(real, at, False)
        if key == "E2_zero_share":
            Rm = R["model"]
            numel = Rm["meta"]["n"] * Rm["meta"]["d"]
            counts = [round(s["E2_zero_share"] * numel) for tk, s in Rm["tensor"].items() if int(tk.split(":")[0]) % 2 == 0]
            qp = qp_count_bound(counts, numel, a_s / 2, a_s / 2, nprod, NUMEL_PROD)
            t_null = (qp["k"] + 0.5) / NUMEL_PROD
            info_n = dict(model="quasi-Poisson (all three families pooled: a generator property)", **qp)
            rec["dir_v3"] = "zero_count"
        else:
            t_null, info_n = side_bound(null_even, at, ext)
        cands = {"v2": t_v2, "real": t_real, "null": t_null}
        t_v3 = max(cands.values())
        if key == "E2_zero_share":
            fa = dict(v2_null=fa_count(qp, t2["tau"], nprod), v3_null=fa_count(qp, t_v3, nprod), v2_real=0.0, v3_real=0.0)
        else:
            fa = dict(v2_real=fa_side(info_r, t_v2, nprod, False), v3_real=fa_side(info_r, t_v3, nprod, False),
                      v2_null=fa_side(info_n, t_v2, nprod, ext), v3_null=fa_side(info_n, t_v3, nprod, ext))
        rec["fa_per_inspection"] = fa
        b = max(cands, key=lambda k: cands[k])
        rec["tau"] = float(sg * cands[b])
        rec.update(binding=b, tau_real=sg * t_real if math.isfinite(t_real) else None,
                   tau_null=sg * t_null if math.isfinite(t_null) else None, real_fit=info_r, null_fit=info_n,
                   extreme=ext, n_real=len(real), n_null=len(null_even), raised=bool(rec["tau"] != t2["tau"]),
                   n_cal_v2=_ncal_v2(t2, scope, fam, key, Greal))
        TH[name] = rec
    return TH, Greal, R, Gnull


def _ncal_v2(t2, scope, fam, key, Greal):
    """Size of the sample v2's binding term came from: v1's null (8 CPU-generated tensors) for E2_zero_share, the
    three-model pool for widened statistics, else the fit set (32B even layers / 4 fit groups)."""
    v = Greal.get((scope, fam, key), {})
    if key == "E2_zero_share":
        return 8
    if t2.get("widened"):
        return sum(len(v.get(r, [])) for r in ("fit", "hold32", "14B", "8B"))
    return len(v.get("fit", []))


def fails(th, v, meta=None):
    """v: the normalised value (calib_v2.norm). E2_zero_share: compared as a count at the tensor's own shape."""
    if th is None:
        return False
    if th.get("dir_v3") == "zero_count":
        numel = (meta or {}).get("n", 25600) * (meta or {}).get("d", 5120)
        nf = th["null_fit"]
        if numel == NUMEL_PROD:
            k = nf["k"]
        else:                                               # recompute k at this shape (same rate, dispersion, level)
            lam = nf["p_U"] * numel
            k = 0
            while th["n_prod"] * SS.poisson.sf(math.floor(k / nf["D_U"]), lam / nf["D_U"]) > th["alpha_stat"] / 2:
                k += 1
        return round(v * numel) > k
    return C2.fails(th, v)


def margin_sd(th, v, sd):
    if sd in (None, 0) or th["dir"] == "hard":
        return None
    o = 1 if th["dir"] == "count" else th["dir"]
    return o * (th["tau"] - v) / sd


# =====================================================================================================================
# Verification on saved data
# =====================================================================================================================
def verify_real(TH, Greal):
    out, nval, fires = {}, 0, []
    for (scope, fam, key), vals in Greal.items():
        name = f"{scope}|{fam}|{key}"
        th = TH.get(name)
        if th is None:
            continue
        for role, vs in vals.items():
            for v in vs:
                nval += 1
                # E2 counts need the model's shape; real weights have no exact zeros, so the production shape is used
                if fails(th, v):
                    fires.append((name, role, v))
    return dict(values=nval, fires=fires)


def verify_full(TH, R):
    M = R["model"]
    meta, null = M["meta"], M["null"]
    res = {"even": [0, []], "odd": [0, []]}
    closest = {}

    def test(scope, fam, key, v, half, where):
        name = f"{scope}|{fam}|{key}"
        th = TH.get(name)
        if th is None or isinstance(v, bool) or not isinstance(v, (int, float)):
            return
        x = C2.norm(scope, key, v, meta, null)
        res[half][0] += 1
        if fails(th, x, meta):
            res[half][1].append(dict(stat=name, where=where, value=v, tau=th["tau"]))
        nf = th.get("null_fit") or {}
        if th.get("dir_v3") == "zero_count":
            mg = th["null_fit"]["k"] - round(v * meta["n"] * meta["d"])
            unit = "zeros"
        else:
            mg = margin_sd(th, x, nf.get("sd"))
            unit = "null sd"
        if mg is not None and (name not in closest or mg < closest[name][0]):
            closest[name] = (mg, unit, where, half)
    for tk, s in M["tensor"].items():
        l, fam = tk.split(":")
        for k, v in s.items():
            test("tensor", fam, k, v, "even" if int(l) % 2 == 0 else "odd", tk)
    for l, s in M["layer"].items():
        for k, v in s.items():
            test("layer", "-", k, v, "even" if int(l) % 2 == 0 else "odd", f"layer {l}")
    for gi, g in M["group"].items():
        for k, v in g["cross"].items():
            test("cross", "-", k, v, "even" if int(gi) < 8 else "odd", f"group {gi}")
    led = {f"{typ}|{chal}|{int(100 * m)}": ledger(M, typ, chal, m)
           for typ in C2.TYPES for chal in ("sparse", "bulk") for m in C2.MARG}
    return res, led, closest


def probe_records():
    tensors = {f"{layer}:{family}": dict(L_s=0.04, L_rstar=16, X_s=0.0)
               for layer in range(128) for family in ("gate", "up", "down")}
    layers = {str(layer): dict(W_s_up=0.0, W_s_down=0.0) for layer in range(128)}
    before = dict(tensor={k: dict(v) for k, v in tensors.items()}, layer=layers, meta={"d": 5120})
    after = dict(tensor={k: dict(v) for k, v in tensors.items()}, layer=layers, meta={"d": 5120})
    after["tensor"]["127:down"] = dict(L_s=0.041, L_rstar=1024, X_s=0.0)
    return before, after


def verify_probe():
    before, after = probe_records()
    out = {}
    for nm, recs in (("before", before), ("after_one_decoy", after)):
        out[nm] = {"v2": C2.ledger(recs, "block256", "sparse", 0.05), "v3": ledger(recs, "block256", "sparse", 0.05)}
    # the decoy's own charge and the others': v3 with the decoy removed, and the decoy alone
    others = dict(after, tensor={k: v for k, v in after["tensor"].items() if k != "127:down"})
    g_oth, _ = l_mixed(others["tensor"], 5120, mac_budget("sparse", 0.05) * 384 / 383)
    out["v3_others_charge_share_of_total"] = g_oth * 383 / 384 / 8
    out["independent_cheap_saving"] = 383 / 384 * 0.04 / 8
    # a second probe: every tensor's r* = 1024 but rank 16 still explains most: v2 charges at f(1024), v3 at f(16)
    mixed = {f"{l}:{f}": dict(L_s=0.041, L_rstar=1024, X_s=0.0) for l in range(128) for f in ("gate", "up", "down")}
    for rec in mixed.values():
        rec["L_a1024"] = 1 - 2 ** (-2 * (0.041 + 8 * 1024 / 5120))     # bits(a) - 8 r/d = 0.041 at r = 1024
        rec["L_a16"] = 1 - 2 ** (-2 * (0.04 + 8 * 16 / 5120))          # 0.040 at r = 16
    recs = dict(tensor=mixed, layer=before["layer"], meta={"d": 5120})
    out["rank_choice_probe"] = {"v2": C2.ledger(recs, "block256", "sparse", 0.05), "v3": ledger(recs, "block256", "sparse", 0.05),
                                "note": "every tensor reports r* = 1024 (s 0.041) but saves 0.040 at r = 16"}
    return out


def verify_constructions(TH, led3_32):
    """calib_v2.main's construction loop with v3 thresholds and the v3 ledger; compared with v2_verdicts.json."""
    CON = C2.CON
    V2 = json.load(open(os.path.join(HERE, "v2_verdicts.json")))["constructions"]
    meta32 = {"n": CON["meta"]["N"], "d": CON["meta"]["D"]}
    null32 = CON["meta"]["null"]
    tauD = json.load(open(os.path.join(HERE, "v2_verdicts.json")))["tau_D"]
    base_led = {v["base"]: v for v in CON["variants"] if v["test"] == "base"}

    def con_eval(v):
        hits = []
        for tk, s in v.get("tensor", {}).items():
            fam = tk.split(":")[1]
            for key, x in s.items():
                if isinstance(x, (int, float)) and fails(TH.get(f"tensor|{fam}|{key}"), C2.norm("tensor", key, x, meta32, null32), meta32):
                    hits.append(key)
        for l, s in v.get("layer", {}).items():
            for key, x in s.items():
                if isinstance(x, (int, float)) and fails(TH.get(f"layer|-|{key}"), C2.norm("layer", key, x, meta32, null32), meta32):
                    hits.append(key)
        for key, x in v.get("cross", {}).items():
            if isinstance(x, (int, float)) and fails(TH.get(f"cross|-|{key}"), C2.norm("cross", key, x, meta32, null32), meta32):
                hits.append(key)
        hits = sorted(set(hits))
        return hits, [h for h in hits if h.startswith(C2.SURVIVE)]

    rows, diffs = [], []
    i2 = 0
    for v in CON["variants"]:
        if v["test"] == "base":
            continue
        r2 = V2[i2]
        i2 += 1
        assert (r2["base"], r2["test"], str(r2["knob"])) == (v["base"], v["test"], str(v["knob"]))
        K, phi, s_mix, s_res = C2.s_true(v["test"], v["knob"])
        hits, surv = con_eval(v)
        est_mix, est_res = r2["est_mix"], r2["est_res"]          # the ledger's own estimates: unchanged by v3
        r = int(v["knob"].split("_")[0][1:]) if K == "L" else 0
        k = int(v["knob"].split("_")[0][1:]) if K == "D" else 0
        D_fire = r2["D_fire"]
        sv = {}
        for typ in ("block32", "block128", "hadamard", "resid"):
            for chal in ("sparse", "bulk"):
                led5 = None
                for m in C2.MARG:
                    fK = 0
                    if K == "L":
                        fK = min(phi, f_L(chal, m, r))
                    elif K:
                        fK = min(phi, C2.f_class(K, typ, chal, m, r=r, k=k))
                    s = s_res if typ == "resid" else s_mix
                    est = est_res if typ == "resid" else est_mix
                    sav = fK * s / 8 if K else 0.0
                    real_tot = led3_32[f"{typ}|{chal}|{int(100 * m)}"]["total"] if v["base"] == "real" else 0.0
                    lt = real_tot + (fK * max(0.0, est) / 8 if est is not None else 0.0)
                    if m == 0.05:
                        led5 = lt > C2.TARGET
                    d_fire = D_fire.get("robust", False) if K == "D" else False
                    caught = bool(surv) or led5 or d_fire
                    sv[f"{typ}|{chal}|{int(100 * m)}"] = dict(saving=sav, ledger_total=lt, ledger_fires=led5,
                                                              undetected_saving=0.0 if caught else sav)
        row = dict(base=v["base"], test=v["test"], knob=v["knob"], K=K, fires=hits, fires_surviving=surv, savings=sv)
        rows.append(row)
        # compare
        lost = sorted(set(r2["fires_surviving"]) - set(surv))
        gained = sorted(set(surv) - set(r2["fires_surviving"]))
        flips = {}
        for key, x in sv.items():
            y = r2["savings"][key]
            c2_ = bool(r2["fires_surviving"]) or y["ledger_fires"] or (K == "D" and D_fire.get("robust", False))
            c3_ = bool(surv) or x["ledger_fires"] or (K == "D" and D_fire.get("robust", False))
            if c2_ != c3_ or abs(x["undetected_saving"] - y["undetected_saving"]) > 1e-9:
                flips[key] = dict(caught_v2=c2_, caught_v3=c3_, undetected_v2=y["undetected_saving"], undetected_v3=x["undetected_saving"],
                                  ledger_v2=y["ledger_total"], ledger_v3=x["ledger_total"])
        if lost or gained or flips:
            diffs.append(dict(base=v["base"], test=v["test"], knob=v["knob"], K=K, surviving_lost=lost, surviving_gained=gained,
                              surviving_v3=surv, verdict_changes=flips))
    return rows, diffs


def _js(o):
    return o.item() if hasattr(o, "item") else str(o)


def main():
    TH, Greal, R, Gnull = build_thresholds()
    json.dump(TH, open(OUT_TH, "w"), indent=1, default=_js)
    out = {"alpha_total": ALPHA, "K": len(TH), "alpha_stat": ALPHA / len(TH)}
    # ---------------- audit table ----------------
    raised = {k: v for k, v in TH.items() if v.get("raised")}
    by = {}
    for k, v in TH.items():
        by.setdefault(v["binding"], []).append(k)
    print(f"budget: {ALPHA} per inspection, {len(TH)} statistics -> {ALPHA / len(TH):.3g} per statistic; "
          f"per test {ALPHA / len(TH) / 128:.3g} (128 tests) / {ALPHA / len(TH) / 16:.3g} (16 groups)")
    print("binding term:", {b: len(v) for b, v in by.items()}, "; raised over v2:", len(raised))
    out["binding"] = by
    for k, v in sorted(raised.items()):
        print(f"  raised {k:42s} v2 {v['tau_v2']:.5g} -> {v['tau']:.5g} ({v['binding']}; n_real {v['n_real']}, n_null {v['n_null']})")
    # implied false alarms per inspection (union bound over statistics) under the fitted models
    sums = {}
    for side in ("v2_real", "v3_real", "v2_null", "v3_null"):
        vals = [(v["fa_per_inspection"][side], k) for k, v in TH.items() if v.get("fa_per_inspection", {}).get(side) is not None]
        sums[side] = dict(total=min(1.0, sum(x for x, _ in vals)), n=len(vals), top=sorted(vals, reverse=True)[:12])
        print(f"  implied false alarms per inspection, {side}: {sums[side]['total']:.3g} over {len(vals)} statistics; largest:",
              ", ".join(f"{k.split('|', 1)[1]} {x:.2g}" for x, k in sums[side]["top"][:6]))
    out["implied_fa"] = sums
    e2 = {k: v["null_fit"] for k, v in TH.items() if k.endswith("E2_zero_share")}
    for k, v in e2.items():
        print(f"  {k}: fires above k = {v['k']} zeros; lambda_hat {v['lam_hat']:.2f}, lambda_U {v['lam_U']:.2f}, "
              f"D_hat {v['D_hat']:.3f}, D_U {v['D_U']:.3f}; P(FA) per statistic {v['fa_per_stat_at_k']:.2e}")
    # referee's interim 36 under the fitted model (point estimates) and under pure Poisson
    nf = e2["tensor|down|E2_zero_share"]
    p36_qp = 384 * SS.poisson.sf(math.floor(36 / nf["D_hat"]), nf["lam_hat"] / nf["D_hat"])
    p36_p = 384 * SS.poisson.sf(36, nf["lam_hat"])
    pk_qp = 384 * SS.poisson.sf(math.floor(nf["k"] / nf["D_hat"]), nf["lam_hat"] / nf["D_hat"])
    kp = 0
    while 128 * SS.poisson.sf(math.floor(kp / nf["D_hat"]), nf["lam_hat"] / nf["D_hat"]) > ALPHA / len(TH):
        kp += 1
    kpp = 0
    while 128 * SS.poisson.sf(kpp, nf["lam_hat"]) > ALPHA / len(TH):
        kpp += 1
    print(f"  E2 k at the point estimates, same budget: quasi-Poisson {kp}, pure Poisson {kpp}")
    out["E2"] = dict(k_point_quasipoisson=kp, k_point_poisson=kpp, fits=e2, referee36_fa_384_poisson=p36_p, referee36_fa_384_quasipoisson_point=p36_qp,
                     v3k_fa_384_quasipoisson_point=pk_qp)
    print(f"  referee's 36 over 384 tensors at the point estimates: Poisson {p36_p:.2e}, quasi-Poisson {p36_qp:.2e}; "
          f"v3's k: {pk_qp:.2e}")
    # ---------------- 1. real weights ----------------
    vr = verify_real(TH, Greal)
    out["real"] = vr
    print(f"\nreal weights: {vr['values']} values, fires {len(vr['fires'])}", vr["fires"][:5])
    led_real = {}
    for mn, M in C2.CAL["models"].items():
        for typ in C2.TYPES:
            for chal in ("sparse", "bulk"):
                for m in C2.MARG:
                    led_real[f"{mn}|{typ}|{chal}|{int(100 * m)}"] = dict(v2=C2.ledger(M, typ, chal, m), v3=ledger(M, typ, chal, m))
    out["ledger_real"] = led_real
    print("real ledger, % of the total, v2 -> v3 (S_L v2 -> v3):")
    for k, x in led_real.items():
        if "|5" in k[-2:] or k.endswith("|5"):
            a, b = x["v2"], x["v3"]
            print(f"  {k:28s} {100 * a['total']:.4f} -> {100 * b['total']:.4f}  (S_L {100 * a['S_L']:.4f} -> {100 * b['S_L']:.4f}) "
                  f"{'pass' if b['total'] <= C2.TARGET else 'FAIL'}  {b['L_form']}")
    # ---------------- 2. full-scale Gaussian run ----------------
    res, led_full, closest = verify_full(TH, R)
    out["full"] = dict(values_even=res["even"][0], fires_even=res["even"][1], values_odd=res["odd"][0], fires_odd=res["odd"][1],
                       ledger=led_full, closest=sorted([(k,) + v for k, v in closest.items()], key=lambda x: x[1])[:30])
    sp5 = {k: v for k, v in led_full.items() if k.endswith("|sparse|5")}
    out["full"]["ledger_pass_sparse_5"] = all(v["total"] <= C2.TARGET for v in sp5.values())
    out["full"]["pass"] = not res["even"][1] and not res["odd"][1] and out["full"]["ledger_pass_sparse_5"]
    print(f"\nfull-scale Gaussian run: calibration half {res['even'][0]} values, fires {len(res['even'][1])}; "
          f"hold-out half {res['odd'][0]} values, fires {len(res['odd'][1])}")
    for f in res["even"][1] + res["odd"][1]:
        print("   FIRE", f)
    print("  smallest margins (null sd, or zeros for E2):")
    for row in out["full"]["closest"][:12]:
        print("   ", row)
    for k, v in led_full.items():
        if k.endswith("|5"):
            print(f"  ledger {k:22s} {100 * v['total']:.5f}%  (S_L {100 * v['S_L']:.5f}, {v['L_form']})")
    print("  VERDICT:", "PASS" if out["full"]["pass"] else "FAIL")
    # ---------------- 3. the probe ----------------
    pr = verify_probe()
    out["probe"] = pr
    print("\nprobe (block256, sparse, 5%): % of the total charged")
    for nm in ("before", "after_one_decoy", "rank_choice_probe"):
        print(f"  {nm:18s} v2 {100 * pr[nm]['v2']['total']:.5f}%  v3 {100 * pr[nm]['v3']['total']:.5f}%  "
              f"(v3 {'rejects' if pr[nm]['v3']['total'] > C2.TARGET else 'accepts'})")
    print(f"  v3, the 383 unchanged records alone: {100 * pr['v3_others_charge_share_of_total']:.5f}% "
          f"(their independent saving {100 * pr['independent_cheap_saving']:.5f}%)")
    # ---------------- 4. constructions ----------------
    led3_32 = {k.split("|", 1)[1]: v["v3"] for k, v in led_real.items() if k.startswith("32B|")}
    rows, diffs = verify_constructions(TH, led3_32)
    out["constructions"] = rows
    out["construction_changes"] = diffs
    print(f"\nconstructions: {len(rows)} rows; rows whose surviving fires or verdict changed: {len(diffs)}")
    for d_ in diffs:
        print(f"  {d_['base']:5s} {d_['test']:12s} {str(d_['knob']):12s} lost {d_['surviving_lost']} gained {d_['surviving_gained']} "
              f"surviving now {d_['surviving_v3'][:6]}; verdict changes: "
              + "; ".join(f"{k}: caught {x['caught_v2']}->{x['caught_v3']}, undetected {100 * x['undetected_v2']:.4f}->{100 * x['undetected_v3']:.4f}%"
                          for k, x in list(d_["verdict_changes"].items())[:4]))
    os.makedirs(os.path.dirname(OUT_VER), exist_ok=True)
    json.dump(out, open(OUT_VER, "w"), indent=1, default=_js)


if __name__ == "__main__":
    main()

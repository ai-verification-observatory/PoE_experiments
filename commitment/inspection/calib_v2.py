#!/usr/bin/env python3
"""Blue v2: insurance thresholds, the real-weight pass table, the saving ledger and the construction verdicts, from
run_v2.py's and run_v2c.py's raw statistics (CPU, stdlib + model.py).

Insurance (v1's checks): envelope rule, tau = real max + 3 sd over the fit set (Qwen3-32B even layers / fit groups) plus
the extreme-value increment from the fit count to 128 layers (16 groups), never inside v1's null floor (null + 4 sd);
counts as rates per unit, tau = 1.25 x real max + 1e-4. Shape-dependent statistics are normalised (E_r -> excess over
the shape's Gaussian null; R1 means over sqrt(2 / (pi d)); R5 R^2 over d / n; counts per unit), so that Qwen3-14B and
Qwen3-8B are hold-outs. A check that fails a hold-out is widened to the envelope of all three models (reported).
Ledger (v2_inspection.md section 4): S_K = (1/N) sum of the top ceil(f_K N) per-tensor savings / 8 (per neuron under
resid), f_K from model.py for the type, challenge and margin; pass iff S_L + S_W + S_X + S_D <= 0.1% at 5%.

  python commitment/inspection/calib_v2.py    -> v2_thresholds.json, v2_verdicts.json, v2_ledger.json and printed tables
"""
import json
import math
import os
import re
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import model as MD  # noqa: E402
from calib_v1 import orient  # noqa: E402

CAL = json.load(open(os.path.join(HERE, "v2_calib_raw.json")))
CAL["models"] = {k: v for k, v in CAL["models"].items() if "bins" in v}     # completed models only
V1TH = json.load(open(os.path.join(HERE, "v1_thresholds.json")))
_CP = os.environ.get("CON_RAW", os.path.join(HERE, "v2_constructions_raw.json"))
CON = json.load(open(_CP)) if os.path.exists(_CP) else None
SPARSE = json.load(open(os.path.join(HERE, "designs", "v1_sparse.json")))
BULK = json.load(open(os.path.join(HERE, "designs", "v1_bulk.json")))
TARGET = 0.001
MARG = (0.05, 0.50)
LEDGER_KEYS = ("L_", "W_", "X_")
SURVIVE = ("S1_", "S2_", "R1_", "R2_", "R3_", "R3p_", "R3x_", "R4_", "R4p_", "R5_", "R6_", "R7_")


def bits(a):
    a = min(max(a, 0.0), 1.0)
    return min(4.97, -0.5 * math.log2(max(1 - a, 2 ** -9.94)))


# ---------------- the deadline: largest usable fraction f per class (model.py, lo bound) ----------------
U_SP = SPARSE["rows_challenged"]
B = {"block32": 32, "block128": 128, "block256": 256}
TYPES = ("block32", "block128", "block256", "hadamard", "kron", "resid")
WHOLE = {0.05: 0.009, 0.50: 0.049}    # hadamard / kron under v1_sparse: whole source tensor (v2_inspection.md section 2) [taken as given]
_FC = {}


def f_max(chal, c, e, m):
    key = (chal, c, e, m)
    if key in _FC:
        return _FC[key]
    des = SPARSE if chal == "sparse" else BULK
    honest, th = des["honest_work"], des["honest_derived_s"]
    if chal == "sparse":
        cheat = {"req128": U_SP * (1 + e), "mac_bf16": U_SP * 128 * c, "hash_compressions": 163}
    else:
        cheat = {"hbm_bytes": MD.P["weights"], "mac_bf16": MD.P["weights"] * c, "hash_compressions": 163}
    best = 0.0
    for i in range(1, 1001):
        f = i / 1000
        if MD.times(MD.mix(honest, cheat, {}, f))[0] / th <= 1 + m:
            best = f
    _FC[key] = best
    return best


def f_class(K, typ, chal, m, r=0, k=0):
    """K in L (rank r), W, X, D (k-sparse)."""
    b = B.get(typ)
    if K == "L":
        return f_max(chal, r, 0, m)
    if K == "W":
        c = {"hadamard": 265, "kron": 641, "resid": 1}.get(typ, (b or 0) + 1)
        e = {"resid": 1}.get(typ, b)
    elif K == "X":
        c = {"hadamard": 264, "kron": 640, "resid": 0}.get(typ, 2 * (b or 0))
        e = {"resid": 1}.get(typ, (b or 0) ** 2)
    elif K == "D":
        c = k + ({"hadamard": 132, "kron": 320, "resid": 0}.get(typ, b or 0))
        e = {"resid": k}.get(typ, (b or 0) * (k + 1))
    if chal == "sparse" and typ in ("hadamard", "kron"):
        return min(WHOLE[m], f_max("bulk", c, 0, m)) if chal == "bulk" else WHOLE[m]
    return f_max(chal, c, 0 if chal == "bulk" else e, m)


# ---------------- normalisation and insurance thresholds ----------------
def norm(scope, key, v, meta, null):
    n, d = meta["n"], meta["d"]
    m = re.match(r"S1_E(\d+)$", key)
    if m and m.group(1) in null:
        nr = null[m.group(1)]
        return (v - nr) / (1 - nr)
    m = re.match(r"R5_gu_diff_E(\d+)$", key)
    if m and m.group(1) in null:
        nr = null[m.group(1)]
        return (v - nr) / (1 - nr)
    if re.match(r"R5_\w\w_R2$", key):
        return (v - d / n) / (1 - d / n)
    if re.match(r"R1_\w\w_mean$", key):
        m0 = math.sqrt(2 / (math.pi * d))
        return (v - m0) / (1 - m0)
    if re.match(r"R7_global_E(\d+)$", key):
        r = int(key.split("E")[-1])
        return (v - r / d) / (1 - r / d)
    if key == "R2_loo_mean":
        return (v - 23 / d) / (1 - 23 / d)
    if orient(key) == "count":
        if scope == "layer" or scope == "tensor":
            return v / (d if key == "E2_zero_cols" else n)
        if key.startswith("R3c"):
            return v / (24 * d)
        if key.startswith(("R4", "R4p")):
            return v / 4096
        if key.startswith("E5"):
            return v / (24 * n * d / 64)
        return v / (24 * n)
    return v


def is_norm(key):
    return bool(re.match(r"(S1_E\d+|R5_gu_diff_E\d+|R5_\w\w_R2|R1_\w\w_mean|R7_global_E\d+|R2_loo_mean)$", key))


def collect():
    """{(scope, fam, key): {"fit": [], "hold32": [], "14B": [], "8B": []}} of normalised values."""
    G = {}
    for mname, M in CAL["models"].items():
        meta, null = M["meta"], M["null"]
        for tk, s in M["tensor"].items():
            l, fam = tk.split(":")
            role = ("fit" if int(l) % 2 == 0 else "hold32") if mname == "32B" else mname
            for k, v in s.items():
                if k.startswith(LEDGER_KEYS) or not isinstance(v, (int, float)) or orient(k) is None:
                    continue
                G.setdefault(("tensor", fam, k), {}).setdefault(role, []).append(norm("tensor", k, v, meta, null))
        for l, s in M["layer"].items():
            role = ("fit" if int(l) % 2 == 0 else "hold32") if mname == "32B" else mname
            for k, v in s.items():
                if k.startswith(LEDGER_KEYS) or orient(k) is None:
                    continue
                G.setdefault(("layer", "-", k), {}).setdefault(role, []).append(norm("layer", k, v, meta, null))
        for gi, g in M["group"].items():
            role = ("fit" if g["role"] == "fit" else "hold32") if mname == "32B" else mname
            for k, v in g["cross"].items():
                if orient(k) is None:
                    continue
                G.setdefault(("cross", "-", k), {}).setdefault(role, []).append(norm("cross", k, v, meta, null))
    return G


def ev_inc(nfit, nprod):
    return math.sqrt(2 * math.log(nprod)) - math.sqrt(2 * math.log(max(nfit, 2)))


def threshold(scope, fam, key, vals, widen=False):
    o = orient(key)
    fit = vals.get("fit", [])
    if widen:
        fit = [v for r in ("fit", "hold32", "14B", "8B") for v in vals.get(r, [])]
    if o is None or not fit:
        return None
    if o == "hard":
        return dict(dir="hard", tau=0)
    if o == "count":
        return dict(dir="count", tau=1.25 * max(fit) + 1e-4, real=max(fit))
    f = [o * v for v in fit]
    sd = st.pstdev(f) if len(f) > 1 else 0.0
    nprod = 16 if scope == "cross" else 128
    tau = max(f) + 3 * sd + sd * ev_inc(len(f), nprod)
    v1 = V1TH.get(f"{scope}|{fam}|{key}")
    if v1 and not is_norm(key) and "null" in v1 and v1.get("sd_null") is not None:
        nl = [o * x for x in v1["null"]]
        tau = max(tau, st.mean(nl) + 4 * v1["sd_null"])
    return dict(dir=o, tau=o * tau, real=o * max(f), sd=sd, widened=widen)


def fails(th, v):
    if th is None:
        return False
    if th["dir"] == "hard":
        return v > 0
    if th["dir"] == "count":
        return v > th["tau"]
    return th["dir"] * v > th["dir"] * th["tau"]


def margin(th, v):
    if th["dir"] in ("count", "hard"):
        return th["tau"] - v
    return th["dir"] * (th["tau"] - v)


def build_thresholds():
    G = collect()
    TH, table = {}, {}
    for (scope, fam, key), vals in sorted(G.items()):
        th = threshold(scope, fam, key, vals)
        if th is None:
            continue
        roles = ("hold32", "14B", "8B")
        bad = {r: sum(fails(th, v) for v in vals.get(r, [])) for r in roles}
        if any(bad.values()) or any(fails(th, v) for v in vals.get("fit", [])):
            th2 = threshold(scope, fam, key, vals, widen=True)
            th2["failed_before_widening"] = bad
            th2["tau_fit_only"] = th["tau"]
            th = th2
        name = f"{scope}|{fam}|{key}"
        TH[name] = th
        table[name] = {r: (sum(fails(th, v) for v in vals.get(r, [])), len(vals.get(r, [])),
                           min((margin(th, v) for v in vals.get(r, [])), default=None))
                       for r in ("fit", "hold32", "14B", "8B")}
    return TH, table, G


# ---------------- the ledger on real weights ----------------
def topshare(vals, f):
    v = sorted(vals, reverse=True)
    k = f * len(v)
    full = int(k)
    return (sum(v[:full]) + (k - full) * (v[full] if full < len(v) else 0.0)) / len(v)


def topmean_bins(b, f):
    k = f * len(b)
    full = int(k)
    return (sum(b[:full]) + (k - full) * (b[full] if full < len(b) else 0.0)) / len(b)


def ledger(M, typ, chal, m):
    T = M["tensor"]
    L = M["layer"]
    rmax = max((s.get("L_rstar", 0) for s in T.values()), default=0)
    fL = f_class("L", typ, chal, m, r=max(rmax, 1))
    fW, fX = f_class("W", typ, chal, m), f_class("X", typ, chal, m)
    if typ == "resid":
        SL = topmean_bins(M["bins"]["L"], fL) / 8
        SW = topmean_bins(M["bins"]["W"], fW) / 8
        SX = (topmean_bins(M["bins"]["X"], fX) + fX * max(0.0, M["X"]["delta_bits_R4"])) / 8
    else:
        SL = topshare([s.get("L_s", 0.0) for s in T.values()], fL) / 8
        w = []
        for tk in T:
            l, fam = tk.split(":")
            w.append(0.0 if fam == "gate" else L[l]["W_s_up" if fam == "up" else "W_s_down"])
        SW = topshare(w, fW) / 8
        SX = topshare([s.get("X_s", 0.0) for s in T.values()], fX) / 8
    return dict(S_L=SL, S_W=SW, S_X=SX, S_D=0.0, total=SL + SW + SX, f_L=fL, f_W=fW, f_X=fX, r_max=rmax)


# ---------------- constructions ----------------
def s_true(test, knob, d=5120):
    """(class, share phi of the model's weights that carry it if red builds every layer this way, bits saved per weight
    on those tensors for (mixed, resid)) -- the construction's own saving [c, Gaussian formula]."""
    if test == "X3":
        return "W", 2 / 3, 4.97, 4.97
    if test in ("T1", "T1b", "T2", "T2two"):
        s = bits(1 / (1 + float(knob) ** 2)) if float(knob) > 0 else 4.97
        return "W", 1 / 3, s, s
    if test == "T1c":
        q = float(knob)
        return "W", 1 / 3, bits(q), 4.97 * q
    if test in ("T3", "T9") or test.startswith("T4"):
        e = float(knob)
        s = bits(1 / (1 + e * e)) if e > 0 else 4.97
        if test.startswith("T4"):
            k = int(test.split("k")[1])
            s = max(0.0, s - k * (8 + math.log2(8 * 3 * 25600)) / d)
        return "X", 1 / 6, s, s
    if test in ("T5p", "T5shared"):
        r, a = knob.split("_")
        r, a = int(r[1:]), float(a[1:])
        s = max(0.0, bits(a) - 8 * r / d)
        return "L", 1.0, s, s
    if test == "T5conc":
        r, q = knob.split("_")
        r, q = int(r[1:]), float(q[1:])
        return "L", 1.0, max(0.0, bits(q) - 8 * r / d), max(0.0, q * (4.97 - 8 * r / d))
    if test.startswith("T6"):
        k, nu = knob.split("_")
        k, nu = int(k[1:]), float(nu[2:])
        side = k * (8 + math.log2(d)) / d
        s = max(0.0, (4.97 if nu == 0 else bits(1 - nu)) - side)
        return "D", 1.0, s, s
    return None, 0, 0, 0


def saving(K, phi, s, typ, chal, m, r=0, k=0):
    f = min(phi, f_class(K, typ, chal, m, r=r, k=k))
    return f * s / 8


def con_eval(TH, v, null32, meta32):
    hits = []
    for tk, s in v.get("tensor", {}).items():
        fam = tk.split(":")[1]
        for key, x in s.items():
            th = TH.get(f"tensor|{fam}|{key}")
            if isinstance(x, (int, float)) and fails(th, norm("tensor", key, x, meta32, null32)):
                hits.append(key)
    for l, s in v.get("layer", {}).items():
        for key, x in s.items():
            th = TH.get(f"layer|-|{key}")
            if isinstance(x, (int, float)) and fails(th, norm("layer", key, x, meta32, null32)):
                hits.append(key)
    for key, x in v.get("cross", {}).items():
        th = TH.get(f"cross|-|{key}")
        if isinstance(x, (int, float)) and fails(th, norm("cross", key, x, meta32, null32)):
            hits.append(key)
    hits = sorted(set(hits))
    return hits, [h for h in hits if h.startswith(SURVIVE)]


def main():
    TH, table, G = build_thresholds()
    json.dump(TH, open(os.path.join(HERE, "v2_thresholds.json"), "w"), indent=1)
    out = {"pass_table": table}
    # ---- pass table summary ----
    widened = {k: v for k, v in TH.items() if v.get("widened")}
    print(f"insurance thresholds: {len(TH)}; widened to all three models: {len(widened)}")
    for k, v in widened.items():
        print(f"  widened {k}: failed before {v['failed_before_widening']}, tau fit-only {v['tau_fit_only']:.4g} -> {v['tau']:.4g}")
    fails_after = {k: v for k, v in table.items() if any(v[r][0] for r in v)}
    print("failures after widening:", fails_after)
    out["widened"] = {k: dict(before=v["failed_before_widening"], tau_fit=v["tau_fit_only"], tau=v["tau"]) for k, v in widened.items()}
    # ---- ledger on real weights ----
    led = {}
    for mname, M in CAL["models"].items():
        for typ in TYPES:
            for chal in ("sparse", "bulk"):
                for m in MARG:
                    led[f"{mname}|{typ}|{chal}|{int(100 * m)}"] = ledger(M, typ, chal, m)
    out["ledger_real"] = led
    print("\nreal ledger (% of the total), 5% margin:  model type chal: S_L S_W S_X total pass")
    for k, v in led.items():
        if k.endswith("|5"):
            print(f"  {k:28s} {100 * v['S_L']:.4f} {100 * v['S_W']:.4f} {100 * v['S_X']:.4f}  {100 * v['total']:.4f}  "
                  f"{'pass' if v['total'] <= TARGET else 'FAIL'}  (f_L {v['f_L']}, f_W {v['f_W']}, f_X {v['f_X']}, r_max {v['r_max']})")
    # f table
    ft = {}
    for typ in TYPES:
        for chal in ("sparse", "bulk"):
            for m in MARG:
                ft[f"{typ}|{chal}|{int(100 * m)}"] = {"W": f_class("W", typ, chal, m), "X": f_class("X", typ, chal, m),
                                                      **{f"L{r}": f_class("L", typ, chal, m, r=r) for r in (16, 64, 128, 256)},
                                                      **{f"D{k}": f_class("D", typ, chal, m, k=k) for k in (8, 32, 88, 128)}}
    out["f_table"] = ft
    print("\nf table:", json.dumps(ft, indent=0)[:3000])
    if CON is None:
        json.dump(out, open(os.path.join(HERE, "v2_verdicts.json"), "w"), indent=1)
        return
    # ---- constructions ----
    meta32 = {"n": CON["meta"]["N"], "d": CON["meta"]["D"]}
    null32 = CON["meta"]["null"]
    kap_env = {}
    for b in ("synth", "real"):
        for fam in ("gate", "up", "down"):
            x = CON["base"].get(f"{b}_D_{fam}")
            if x:
                for form in ("plain", "robust"):
                    kap_env.setdefault((b, form), []).append(x[form]["kappa_max"])
    base_led = {}
    for v in CON["variants"]:
        if v["test"] == "base":
            base_led[v["base"]] = v
            for form, kk in (("plain", "D"), ("robust", "Drob")):
                if kk in v.get("ledger", {}):
                    kap_env.setdefault((v["base"], form), []).append(v["ledger"][kk]["kappa_max"])
    # D threshold: 1.25 x the real envelope (8 real 32B layers here; and the 3-model calibration for the plain form)
    real_plain = [CAL["models"][m]["D"][f]["kappa_max"] for m in CAL["models"] for f in CAL["models"][m].get("D", {})]
    tauD = {"plain": 1.25 * max(real_plain + kap_env.get(("real", "plain"), [0])),
            "robust": 1.25 * max(kap_env.get(("real", "robust"), [0]))}
    out["tau_D"] = tauD
    out["kappa_env"] = {f"{a}|{b}": v for (a, b), v in kap_env.items()}
    print("\nS6' tau:", tauD, "envelopes:", out["kappa_env"])
    rows = []
    led32 = {k: v for k, v in led.items() if k.startswith("32B|")}
    for v in CON["variants"]:
        if v["test"] == "base":
            continue
        K, phi, s_mix, s_res = s_true(v["test"], v["knob"])
        hits, surv = con_eval(TH, v, null32, meta32)
        base = base_led.get(v["base"] if v["base"] != "x3" else "synth")
        # the ledger's own estimate for the modified tensors, in excess of the base
        lg = v.get("ledger", {})
        est_mix = est_res = None
        if K == "W":
            ls = list(v["layer"].values())
            fam = "down" if v["test"] in ("T2", "T2two") else "up"
            bl = list(base["layer"].values()) if base else []
            est_mix = st.mean(x[f"W_s_{fam}"] for x in ls) - (st.mean(x[f"W_s_{fam}"] for x in bl) if bl else 0)
            est_res = st.mean(x[f"W_sres_{fam}"] for x in ls) - (st.mean(x[f"W_sres_{fam}"] for x in bl) if bl else 0)
            if v["test"] == "X3":
                est_mix = st.mean([st.mean(x["W_s_up"] for x in ls), st.mean(x["W_s_down"] for x in ls)])
                est_res = st.mean([st.mean(x["W_sres_up"] for x in ls), st.mean(x["W_sres_down"] for x in ls)])
        elif K == "X":
            xs = lg.get("X", {})
            mod = [xs[t] for t in xs if t in v.get("modified", [])]
            bx = base["ledger"]["X"] if base else {}
            bmean = st.mean(x["X_s"] for x in bx.values()) if bx else 0
            bres = st.mean(x["X_sres"] for x in bx.values()) if bx else 0
            est_mix = st.mean(x["X_s"] for x in mod) - bmean if mod else None
            est_res = st.mean(x["X_sres"] for x in mod) - bres if mod else None
        elif K == "L":
            if v["test"] == "T5shared":
                est_mix = est_res = lg.get("Lglob_s")
            else:
                t = list(v["tensor"].values())[0]
                bt = base["tensor"].get(next(iter(base["tensor"])), {}) if base else {}
                est_mix = t["L_s"] - (bt.get("L_s", 0) if bt else 0)
                est_res = t["L_sres"] - (bt.get("L_sres", 0) if bt else 0)
        D_fire = {}
        if K == "D":
            for form, kk in (("plain", "D"), ("robust", "Drob")):
                if kk in lg:
                    D_fire[form] = lg[kk]["kappa_max"] > tauD[form]
        r = int(v["knob"].split("_")[0][1:]) if K == "L" else 0
        k = int(v["knob"].split("_")[0][1:]) if K == "D" else 0
        sv = {}
        for typ in ("block32", "block128", "hadamard", "resid"):
            for chal in ("sparse", "bulk"):
                led5 = None                       # the commit's ledger verdict is taken at the 5% margin
                for m in MARG:
                    s = s_res if typ == "resid" else s_mix
                    est = est_res if typ == "resid" else est_mix
                    sav = saving(K, phi, s, typ, chal, m, r=r, k=k) if K else 0.0
                    # the ledger with this construction in every layer: the real 32B total plus its own excess estimate
                    # floor: the real 32B ledger for a real base; 0 for the synthetic (Gaussian) base and X3, whose
                    # originals carry no structure of their own (red may start from Gaussian originals)
                    real_tot = led32[f"32B|{typ}|{chal}|{int(100 * m)}"]["total"] if v["base"] == "real" else 0.0
                    fK = min(phi, f_class(K, typ, chal, m, r=r, k=k)) if K else 0
                    lt = real_tot + (fK * max(0.0, est) / 8 if est is not None else 0.0)
                    if m == 0.05:
                        led5 = lt > TARGET
                    led_fire = led5
                    d_fire = D_fire.get("robust", False) if K == "D" else False
                    caught = bool(surv) or led_fire or d_fire
                    sv[f"{typ}|{chal}|{int(100 * m)}"] = dict(saving=sav, ledger_total=lt, ledger_fires=led_fire, undetected_saving=0.0 if caught else sav)
        rows.append(dict(base=v["base"], test=v["test"], knob=v["knob"], K=K, phi=phi, s_mix=s_mix, s_res=s_res,
                         est_mix=est_mix, est_res=est_res, fires=hits, fires_surviving=surv, D_fire=D_fire,
                         D=lg.get("D"), Drob=lg.get("Drob"), savings=sv))
    out["constructions"] = rows
    json.dump(out, open(os.environ.get("VERDICTS", os.path.join(HERE, "v2_verdicts.json")), "w"), indent=1)
    print("\nconstructions: base test knob | class s_mix est_mix s_res est_res | surviving fires | undetected saving % "
          "b32-sp-5 b32-sp-50 resid-sp-5 b32-bulk-5 had-bulk-5")
    for r in rows:
        S = r["savings"]
        u = [100 * S[k]["undetected_saving"] for k in ("block32|sparse|5", "block32|sparse|50", "resid|sparse|5", "block32|bulk|5", "hadamard|bulk|5")]
        em = "-" if r["est_mix"] is None else f"{r['est_mix']:.3f}"
        er = "-" if r["est_res"] is None else f"{r['est_res']:.3f}"
        print(f"  {r['base']:5s} {r['test']:12s} {str(r['knob']):12s} | {r['K']} {r['s_mix']:.3f} {em} {r['s_res']:.3f} {er} | "
              f"{','.join(r['fires_surviving'])[:60]:60s} D{r['D_fire']} | " + " ".join(f"{x:.4f}" for x in u))


if __name__ == "__main__":
    main()

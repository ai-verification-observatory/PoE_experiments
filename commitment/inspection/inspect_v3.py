#!/usr/bin/env python3
"""Blue v3 inspection (README.md): the torch-side additions that v3's two fixes need. Everything
else is inspect_v2 / inspect_v1, unchanged; thresholds and the ledger's aggregation are CPU-side (calib_v3.py).

  l_record()       the v2 low-rank record of one tensor (L_E*, L_a*, L_s, L_rstar, L_sres), plus L_rowbins: NBT
                   equal-count bins of THIS tensor's per-neuron (resid-form) savings. With them calib_v3.l_resid charges
                   every neuron at its own tensor's rank (an LP over bins). v2 kept only bins pooled over all tensors,
                   which lose which tensor, and so which rank, a neuron belongs to; calib_v3 then falls back to a
                   (sound, looser) class bound.
  e2_zero_count()  E2 as an exact integer count; calib_v3 tests it against a quasi-Poisson bound (v2's share is kept).

  python commitment/inspection/inspect_v3.py test      CPU self-test (small shapes) and calib_v3's knapsack against an LP solver
"""
import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import inspect_v1 as I  # noqa: E402
import inspect_v2 as V2  # noqa: E402

NBT = 64            # per-tensor bins of the per-neuron L saving (25600 / 64 = 400 neurons per bin at full shape)


def l_record(W, name, V, Gn, null, d, nbt=NBT):
    """W: the tensor as stored (gate/up (n, d), down (d, n)); V, Gn: inspect_v1.spectral's eigenvectors and normalised
    Gram of the neuron view; null: {r: E_r of the shape's Gaussian null}. Returns (record, per-neuron savings)."""
    E = V2.eshares(torch.linalg.eigvalsh(Gn), V2.RS2 + (1024,))
    Lg = V2.ledger_L(E, null, d)
    st = {f"L_E{r}": v for r, v in E.items()}
    st.update({f"L_a{r}": v for r, v in Lg["a"].items()})
    st["L_s"], st["L_rstar"] = Lg["sL"], Lg["r_star"]
    rows = V2.lowrank_rows(I.nview(W, name), V, Lg["r_star"], null.get(Lg["r_star"], 0.0), d)
    st["L_sres"] = float(rows.mean())
    st["L_rowbins"] = V2.qbins(rows, nbt)
    return st, rows


def e2_zero_count(W):
    """Number of exactly-zero elements (any float dtype)."""
    return int((W == 0).sum())


# ---------------- CPU self-test ----------------
def selftest():
    torch.manual_seed(0)
    torch.set_num_threads(2)
    import calib_v3 as C3
    from scipy.optimize import linprog
    dev = torch.device("cpu")
    # 1. l_record: a rank-4 component on a quarter of the rows; bins average to L_sres, the top bins carry the planted rows
    nL, dL = 2048, 1024
    null = V2.mp_null(nL, dL, dev, rs=V2.RS2 + (1024,))
    g = torch.Generator().manual_seed(3)
    A = torch.randn(nL, 4, generator=g) @ torch.randn(4, dL, generator=g)
    A[nL // 4:] = 0
    Z = torch.randn(nL, dL, generator=g)
    W = (math.sqrt(0.2) * A / A.norm() + math.sqrt(0.8) * Z / Z.norm()) * 10
    _s, V, Gn = I.spectral(W.to(torch.bfloat16), "gate", g, s4=False, keep=256)
    rec, rows = l_record(W.to(torch.bfloat16), "gate", V, Gn, null, dL)
    b = rec["L_rowbins"]
    assert len(b) == NBT and abs(sum(b) / NBT - rec["L_sres"]) < 1e-9 and b[0] >= b[-1], (rec["L_sres"], b[:3])
    assert rec["L_rstar"] == 4 and b[0] > 10 * max(b[-1], 1e-6), (rec["L_rstar"], b[0], b[-1])
    # 2. resid LP over per-tensor bins = brute force over neurons (the bins' granularity is the only difference)
    T = {}
    allrows = []
    for t, (r, sc) in enumerate(((4, 1.0), (64, 3.0), (512, 5.0))):
        x = (rows * sc).clamp(max=V2.CAP)
        T[f"{t}:gate"] = dict(L_rstar=r, L_sres=float(x.mean()), L_rowbins=V2.qbins(x, NBT))
        allrows += [(r, float(v)) for v in x]
    N = len(T)
    for B in (5.0, 40.0, 400.0):
        g3, how = C3.l_resid({"tensor": T}, B)
        items = [(r / (nL * N), v / (nL * N)) for r, v in allrows if v > 0]
        gb, _, _ = C3.knapsack(items, B)
        assert how.startswith("exact") and gb - 1e-9 <= g3 * 1.02 + 1e-9 and g3 <= gb + 1e-9, (B, g3, gb)
        # the class bound (pooled bins, no per-tensor bins) is an upper bound on the exact value
        pooled = {"tensor": {k: {kk: vv for kk, vv in v.items() if kk != "L_rowbins"} for k, v in T.items()},
                  "bins": {"L": V2.qbins(torch.tensor([v for _, v in allrows]), 1000)}}
        gc, how2 = C3.l_resid(pooled, B)
        assert how2.startswith("class") and gc >= gb - 1e-9, (B, gc, gb)
    # 3. mixed-form LP (hull + greedy) against scipy's LP solver on random multiple-choice instances
    gen = torch.Generator().manual_seed(11)
    for trial in range(20):
        nt = 6
        recs = {}
        for t in range(nt):
            a = torch.rand(len(C3.RS), generator=gen).sort().values.tolist()   # a_r non-decreasing in r
            recs[f"{t}:gate"] = {f"L_a{r}": 0.6 * av for r, av in zip(C3.RS, a)}
        d = 512
        Bw = float(torch.rand(1, generator=gen)) * 300
        g_lp, _ = C3.l_mixed(recs, d, Bw)
        # LP: variables x[t, j] (share of tensor t at option j), sum_j x[t, j] <= 1, sum w r x <= B
        opts = [(t, r, s) for t, rc in enumerate(recs.values()) for (r, s) in C3.l_points(rc, d)]
        if not opts:
            continue
        c = [-s / nt for _, _, s in opts]
        A_ub = [[r / nt for _, r, _ in opts]] + [[1.0 if t == u else 0.0 for t, _, _ in opts] for u in range(nt)]
        res = linprog(c, A_ub=A_ub, b_ub=[Bw] + [1.0] * nt, bounds=(0, 1), method="highs")
        assert res.status == 0 and abs(-res.fun - g_lp) < 1e-7 * max(1.0, g_lp), (trial, -res.fun, g_lp)
    # 4. the round-3 probe: one expensive decoy can no longer lower the others' charge
    pr = C3.verify_probe()
    b0, b1 = pr["before"]["v3"]["total"], pr["after_one_decoy"]["v3"]["total"]
    assert b0 > 0.001 and b1 >= b0 - 1e-15, (b0, b1)
    # 5. E2 count
    Wz = torch.randn(64, 64, generator=g).to(torch.bfloat16)
    Wz[3, :5] = 0
    assert e2_zero_count(Wz) == 5 + int((Wz[torch.arange(64) != 3] == 0).sum())
    print("selftest ok:", {"L_rstar": rec["L_rstar"], "L_sres": round(rec["L_sres"], 4), "top/bottom bin": (round(b[0], 3), round(b[-1], 5)),
                           "probe v3 before/after %": (round(100 * b0, 5), round(100 * b1, 5)), "LP checks": 20})


if __name__ == "__main__":
    if sys.argv[1:] == ["test"]:
        selftest()
    else:
        print(__doc__)

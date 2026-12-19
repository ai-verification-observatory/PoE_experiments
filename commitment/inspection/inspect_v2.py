#!/usr/bin/env python3
"""Blue v2 inspection (README.md): the saving-ledger statistics, plain torch only.

v1's checks (inspect_v1.py) are reused unchanged as insurance; this module adds what v2 changes:
  L  low rank:      E_r over each shape's Gaussian (Marchenko-Pastur) null -> a_r -> s_L = max_r [-1/2 log2(1-a_r) - 8r/d]
                    (per tensor; per neuron at the tensor's r* for the resid form; global shared-subspace version)
  W  within layer:  per neuron cos^2(gate_i, up_i) and the two-source R^2 of down_:,i on (gate_i, up_i)
  X  across layers: per neuron vector, max of the cross-layer index R^2 (R2 with the same layer removed), the exact
                    best-partner cos^2 over all other layers (R3x) and a 16-step OMP R^2 on sampled queries (R4x)
  D  S6':           single-unit FastICA kurtosis pursuit on whitened neuron vectors; element-wise excess kurtosis
Every R^2 is null-adjusted, a = (R^2 - null) / (1 - null), and turned into bits with the Gaussian formula
-1/2 log2(1 - a) (an ideal coder, decode not charged: assumptions, red-favourable). Neuron orientation as in v1: gate and
up (n, d) rows, down transposed.

  python commitment/inspection/inspect_v2.py test      CPU self-test (small shapes)
"""
import math
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import inspect_v1 as I  # noqa: E402

RS2 = (1, 2, 4, 8, 16, 32, 64, 128, 256)
CAP = 4.97          # bits per weight an exact relation saves at most (X3's codec, v2_inspection.md section 3)
NB = 1000           # quantile bins for per-neuron savings


def bits(a):
    """Gaussian saving in bits per weight for an explained share a (tensor or float), capped at CAP."""
    if torch.is_tensor(a):
        return (-0.5 * torch.log2((1 - a.double().clamp(0, 1)).clamp_min(2 ** (-2 * CAP)))).clamp(0, CAP)
    a = min(max(float(a), 0.0), 1.0)
    return min(CAP, -0.5 * math.log2(max(1 - a, 2 ** (-2 * CAP))))


def adj(R2, null):
    """Null-adjusted share: (R2 - null) / (1 - null), floored at 0."""
    if torch.is_tensor(R2):
        return ((R2.double() - null) / (1 - null)).clamp(0, 1)
    return max(0.0, (R2 - null) / (1 - null))


def qbins(x, nb=NB):
    """Per-neuron values -> means of nb equal-count bins of the descending sort (top-f sums from these)."""
    x = x.double().flatten().sort(descending=True).values.cpu()
    N = x.numel()
    edges = torch.linspace(0, N, nb + 1).round().long()
    return [float(x[edges[i]:edges[i + 1]].mean()) if edges[i + 1] > edges[i] else 0.0 for i in range(nb)]


def topmean(binsets, f):
    """Mean over ALL neurons of the top-f share's values, given equal-size bin lists (one per neuron set of equal size,
    merged): sum of the top ceil(f * total) values / total."""
    allb = sorted((v for b in binsets for v in b), reverse=True)
    k = f * len(allb)
    full = int(k)
    s = sum(allb[:full]) + (k - full) * (allb[full] if full < len(allb) else 0.0)
    return s / len(allb)


# ---------------- L: low rank ----------------
def eshares(ev, rs=RS2):
    ev = ev.double().flip(0).clamp_min(0) if ev[0] < ev[-1] else ev.double().clamp_min(0)
    c = ev.cumsum(0) / ev.sum()
    return {r: float(c[r - 1]) for r in rs if r < ev.numel()}


def mp_null(n, d, dev, seed=0, rs=RS2):
    """E_r of an iid Gaussian n x d matrix (one draw; its fluctuation is ~1e-5 at the full shapes)."""
    g = torch.Generator(device=dev).manual_seed(seed)
    G = None
    for s in range(0, n, 8192):
        x = torch.randn(min(8192, n - s), d, generator=g, device=dev, dtype=torch.float32).double()
        G = x.T @ x if G is None else G + x.T @ x
    return eshares(torch.linalg.eigvalsh(G), rs)


def ledger_L(E, null, d):
    """E, null: {r: E_r}. a_r = excess share over the null; s_r = -1/2 log2(1 - a_r) - 8 r / d (factor rows in FP8, the
    residual factor shared: red-favourable). Returns s_L (floored at 0) and its r*."""
    o = {"a": {}, "s": {}}
    best, rb = 0.0, 0
    for r in E:
        if r not in null:
            continue
        a = adj(E[r], null[r])
        s = bits(a) - 8 * r / d
        o["a"][r], o["s"][r] = a, s
        if s > best:
            best, rb = s, r
    o["sL"], o["r_star"] = best, rb
    return o


def lowrank_rows(X, V, r, null_r, d):
    """Per neuron (resid form): saving of row i explained by the tensor's top-r subspace, at the tensor's r*."""
    if r == 0:
        return torch.zeros(X.shape[0], dtype=torch.float64)
    out = []
    Vr = V[:, :r].float()
    for s in range(0, X.shape[0], 8192):
        x = X[s:s + 8192].float()
        R2 = (x @ Vr).pow(2).sum(1) / x.pow(2).sum(1).clamp_min(1e-30)
        out.append((bits(adj(R2, null_r)) - 8 * r / d).clamp_min(0).cpu())
    return torch.cat(out)


def elem_kurtosis(W):
    x = W.float().flatten()
    m2 = m4 = 0.0
    for s in range(0, x.numel(), 1 << 26):
        y = x[s:s + (1 << 26)].double()
        m2 += float(y.pow(2).sum()); m4 += float(y.pow(4).sum())
    N = x.numel()
    return (m4 / N) / (m2 / N) ** 2 - 3


# ---------------- W: within a layer ----------------
def within_layer(gate, up, down):
    """Per neuron: cos^2(gate_i, up_i) (up predicted from gate, sign and scale free) and the R^2 of down_:,i on
    (gate_i, up_i) (two coefficients). Returns per-layer norm-weighted means and per-neuron savings (resid form)."""
    g, u, dn = gate.float(), up.float(), down.t().float()
    d = g.shape[1]
    gg, uu, dd = g.pow(2).sum(1).double(), u.pow(2).sum(1).double(), dn.pow(2).sum(1).double()
    gu, gd, ud = (g * u).sum(1).double(), (g * dn).sum(1).double(), (u * dn).sum(1).double()
    c2 = gu.pow(2) / (gg * uu).clamp_min(1e-300)
    det = gg * uu - gu.pow(2)
    ok = det > 1e-6 * gg * uu                              # gate_i, up_i not collinear: two-source fit
    R2d = ((uu * gd.pow(2) - 2 * gu * gd * ud + gg * ud.pow(2)) / (det.clamp_min(1e-300) * dd.clamp_min(1e-300))).clamp(0, 1)
    single = torch.maximum(gd.pow(2) / (gg * dd).clamp_min(1e-300), ud.pow(2) / (uu * dd).clamp_min(1e-300))
    R2d = torch.where(ok, torch.maximum(R2d, single), single).clamp(0, 1)
    a_up, a_dn = adj(c2, 1 / d), adj(R2d, 2 / d)
    Rup = float((uu * a_up).sum() / uu.sum())
    Rdn = float((dd * a_dn).sum() / dd.sum())
    o = {"W_R2_up": Rup, "W_R2_down": Rdn, "W_s_up": bits(Rup), "W_s_down": bits(Rdn),
         "W_cos2_up_mean": float(c2.mean()), "W_R2d_mean": float(R2d.mean())}
    s_up, s_dn = bits(a_up).cpu(), bits(a_dn).cpu()
    o["W_sres_up"], o["W_sres_down"] = float(s_up.mean()), float(s_dn.mean())
    return o, s_up, s_dn


# ---------------- X: across layers ----------------
def r2_xlayer(Ts, chunk=64):
    """Per neuron index i and tensor j: R^2 of T_j[i] (normalised) regressed on the index-i vectors of all OTHER layers
    (the same layer's three tensors removed: those relations are W's). Conditional variance from the 3 x 3 diagonal
    block of the inverse Gram. Returns (n, m) R^2 and the number of regressors."""
    m, n = len(Ts), Ts[0].shape[0]
    L = m // 3
    dev = Ts[0].device
    out = torch.empty(n, m, dtype=torch.float32)
    idx = torch.arange(m, device=dev).view(L, 3)
    I64 = torch.eye(m, dtype=torch.float64, device=dev)
    for s in range(0, n, chunk):
        X = torch.stack([T[s:s + chunk].float() for T in Ts], 1)
        X = X / X.norm(dim=2, keepdim=True).clamp_min(1e-30)
        G = (X @ X.transpose(1, 2)).double() + 1e-9 * I64
        Gi = torch.linalg.inv(G)
        B = Gi[:, idx[:, :, None], idx[:, None, :]]            # (c, L, 3, 3)
        rv = torch.linalg.inv(B).diagonal(dim1=-2, dim2=-1).reshape(X.shape[0], m)
        out[s:s + X.shape[0]] = (1 - rv).clamp(0, 1).float().cpu()
        del X, G, Gi, B
    return out, m - 3


def r3x_best(Ts, Y, tile=512):
    """Every neuron vector's best partner among all vectors of OTHER layers (sketch), re-checked exactly: |cos|.
    Ts ordered layer by layer as gate, up, down (as v1 r3_pairs with skip_same_neuron, but the whole same layer is
    skipped and the per-vector exact values are returned)."""
    N, dev = Y.shape[0], Y.device
    n = Ts[0].shape[0]
    arg = torch.empty(N, dtype=torch.long, device=dev)
    for s in range(0, N, tile):
        C = Y[s:s + tile] @ Y.T
        C.abs_()
        k = C.shape[0]
        lay = torch.arange(s, s + k, device=dev) // (3 * n)
        for l in torch.unique(lay).tolist():
            rows = (lay == l).nonzero().flatten()
            C[rows[0]:rows[-1] + 1, 3 * n * l:3 * n * (l + 1)] = 0
        arg[s:s + k] = C.argmax(1)
        del C
    exact = torch.empty(N, dtype=torch.float32)
    for s in range(0, N, 65536):
        i = torch.arange(s, min(N, s + 65536), device=dev)
        exact[s:s + i.numel()] = I._rowcos(I.gather_rows(Ts, i), I.gather_rows(Ts, arg[i])).cpu()
    return exact


def r4x_omp(Ts, Y, gen, q=4096, steps=16, qchunk=512):
    """16-step OMP (as v1 r4_omp) of q sampled neuron vectors against the sketched pool of OTHER layers; exact re-fit
    R^2 at k = 16 per query. Returns (query indices, R^2)."""
    N, dev = Y.shape[0], Y.device
    n = Ts[0].shape[0]
    qi_all = torch.randperm(N, generator=gen)[:q].to(dev)
    out = []
    for c0 in range(0, q, qchunk):
        qi = qi_all[c0:c0 + qchunk]
        qs = Y[qi].float()
        r = qs.clone()
        ar = torch.arange(qi.numel(), device=dev)
        lay = qi // (3 * n)
        sel = []
        for k in range(steps):
            C = r.to(torch.bfloat16) @ Y.T
            C.abs_()
            # zero own layer: columns [3n*l, 3n*(l+1)) for each query's layer l
            cols = (lay[:, None] * 3 * n + torch.arange(3 * n, device=dev)[None, :])
            C.scatter_(1, cols, 0)
            for p in sel:
                C[ar, p] = 0
            sel.append(C.argmax(1))
            del C
            A = Y[torch.stack(sel, 1)].float()
            Gm = A @ A.transpose(1, 2) + 1e-6 * torch.eye(k + 1, device=dev)
            coef = torch.linalg.solve(Gm, A @ qs.unsqueeze(2))
            r = qs - (coef.transpose(1, 2) @ A).squeeze(1)
        sel = torch.stack(sel, 1)
        Xq = I.gather_rows(Ts, qi).double()
        Xa = I.gather_rows(Ts, sel).double()
        Gm = Xa @ Xa.transpose(1, 2) + 1e-12 * torch.eye(steps, device=dev, dtype=torch.float64)
        coef = torch.linalg.solve(Gm, Xa @ Xq.unsqueeze(2))
        res = Xq - (coef.transpose(1, 2) @ Xa).squeeze(1)
        out.append((1 - res.pow(2).sum(1) / Xq.pow(2).sum(1)).float().cpu())
    return qi_all.cpu(), torch.cat(out)


def r3x_null(N, d):
    """Expected max of N iid cos^2 in R^d (d cos^2 ~ chi^2_1; Gumbel location + Euler term)."""
    L = math.log(N)
    return (2 * L - math.log(L) - math.log(math.pi) + 2 * 0.5772) / d


R4_NULL16 = 0.012   # v1's measured synthetic null of R4's 16-term mean R^2 at d = 5120 (measured) [m];
                    # scaled as 1/d for other widths (16 regressors chosen on a 1024-dim sketch: ~ k c / d) [a]


def x_ledger(Ts, gen, log=print, tile=512, r4=True):
    """Per neuron vector R^2_X = max(R2 cross-layer, R3x best partner^2), both null-adjusted; R4x on samples gives an
    additive increment. Returns per-tensor norm-weighted R2bar and savings, per-neuron savings (resid form) and timings."""
    dev = Ts[0].device
    m, n, d = len(Ts), Ts[0].shape[0], Ts[0].shape[1]
    N = m * n
    tm = {}
    t0 = time.time()
    R2, k = r2_xlayer(Ts)
    I.sync(dev); tm["R2x"] = time.time() - t0
    a2 = adj(R2.t().reshape(-1), k / d)                  # tensor-major order: index t * n + i
    log(f"   R2x done ({tm['R2x']:.0f} s)")
    t0 = time.time()
    Y = I.sketch_pool(Ts, gen)
    best = r3x_best(Ts, Y, tile=tile)
    I.sync(dev); tm["R3x"] = time.time() - t0
    nul3 = r3x_null(N, d)
    a3 = adj(best.double().pow(2), nul3)
    log(f"   R3x done ({tm['R3x']:.0f} s)")
    aX = torch.maximum(a2, a3)
    sX = bits(aX)
    R4, a4, delta_a, delta_bits = torch.zeros(1), torch.zeros(1), 0.0, 0.0
    if r4:
        t0 = time.time()
        qi, R4 = r4x_omp(Ts, Y, gen)
        I.sync(dev); tm["R4x"] = time.time() - t0
        a4 = adj(R4.double(), min(0.9, R4_NULL16 * 5120 / d))
        q = qi.long()
        delta_bits = float((bits(torch.maximum(aX[q], a4)) - sX[q]).mean())
        delta_a = float((torch.maximum(aX[q], a4) - aX[q]).mean())
    del Y
    o = {"tensor": {}, "R3x_null": nul3, "R2x_nreg": k, "R4x_mean": float(R4.mean()), "R4x_a_mean": float(a4.mean()),
         "delta_a_R4": delta_a, "delta_bits_R4": delta_bits, "R2x_a_mean": float(a2.mean()), "R3x_a_mean": float(a3.mean()),
         "R2x_max": float(R2.max()), "R3x_max": float(best.max()), "times": tm,
         "R3x_count05": int((best > 0.5).sum()), "R2x_count05": int((R2 > 0.5).sum())}
    for t, T in enumerate(Ts):
        w = T.float().pow(2).sum(1).double().cpu()
        at = aX[t * n:(t + 1) * n]
        Rb = float((w * at).sum() / w.sum()) + delta_a
        o["tensor"][t] = {"X_R2": Rb, "X_s": bits(Rb), "X_sres": float(sX[t * n:(t + 1) * n].mean()) + delta_bits,
                          "X_R2_noR4": Rb - delta_a}
    return o, sX


# ---------------- D: S6' kurtosis pursuit ----------------
def s6p(X, gen, starts=64, iters=20, chunk=1 << 17, robust=False, clip=20.0):
    """X: (N, d) sample of neuron vectors (any float dtype, on the device). Whiten through the sample covariance and run
    single-unit FastICA (w <- E[z (w.z)^3] - 3 w, normalise) from `starts` random starts, folded into the original
    coordinates (u = Wh w), so z is never stored. Returns the largest excess kurtosis and its direction's energy share.
    robust (added after the first real-weight run, where single outlier rows gave kappa up to 1.7e5): every row scaled
    to unit norm first, and the projections clipped at +-clip whitened sd in the update and in kappa."""
    N, d = X.shape
    dev = X.device

    def get(s, dt):
        x = X[s:s + chunk].to(dt)
        return x / x.norm(dim=1, keepdim=True).clamp_min(1e-30) if robust else x
    mu = torch.zeros(d, dtype=torch.float64, device=dev)
    for s in range(0, N, chunk):
        mu += get(s, torch.float64).sum(0)
    mu /= N
    C = torch.zeros(d, d, dtype=torch.float64, device=dev)
    for s in range(0, N, chunk):
        x = get(s, torch.float64) - mu
        C += x.T @ x
    C /= N
    ev, V = torch.linalg.eigh(C)
    ev = ev.clamp_min(float(ev.max()) * 1e-10)
    Wh = (V * ev.rsqrt()).float()                          # z = Wh^T (x - mu)
    muf = mu.float()
    g = torch.Generator(device="cpu").manual_seed(int(torch.randint(0, 2 ** 31, (1,), generator=gen)))
    W = torch.randn(d, starts, generator=g).to(dev)
    W /= W.norm(dim=0, keepdim=True)

    def moments(W):
        U = Wh @ W
        acc = torch.zeros(d, starts, device=dev)
        m4 = torch.zeros(starts, dtype=torch.float64, device=dev)
        for s in range(0, N, chunk):
            x = get(s, torch.float32) - muf
            y = x @ U
            if robust:
                y = y.clamp(-clip, clip)
            acc += x.T @ y.pow(3)
            m4 += y.double().pow(4).sum(0)
        return Wh.T @ (acc / N), m4 / N

    for _ in range(iters):
        G3, _ = moments(W)
        W = G3 - 3 * W
        W /= W.norm(dim=0, keepdim=True).clamp_min(1e-30)
    _, m4 = moments(W)
    kap = m4 - 3
    j = int(kap.argmax())
    u = (Wh @ W[:, j]).double()
    u /= u.norm()
    share = float(u @ C @ u / C.diagonal().sum())
    return {"kappa_max": float(kap[j]), "kappa_median": float(kap.median()), "dir_energy_share": share}


def sample_rows(Ts, N, gen):
    m, n = len(Ts), Ts[0].shape[0]
    idx = torch.randint(0, m * n, (N,), generator=gen).to(Ts[0].device)
    out = torch.empty(N, Ts[0].shape[1], dtype=torch.bfloat16, device=Ts[0].device)
    t, r = idx // n, idx % n
    for j, T in enumerate(Ts):
        mk = t == j
        if mk.any():
            out[mk] = T[r[mk]].to(torch.bfloat16)
    return out


# ---------------- CPU self-test ----------------
def selftest():
    torch.manual_seed(0)
    torch.set_num_threads(2)
    n, d, Lyr = 1024, 128, 4
    dev = torch.device("cpu")

    def lay(seed):
        g = torch.Generator().manual_seed(seed)
        return {k: (0.02 * torch.randn(s, generator=g)).to(torch.bfloat16)
                for k, s in (("gate", (n, d)), ("up", (n, d)), ("down", (d, n)))}

    # L: a planted rank-4 component with 20% of the energy -> a_4 ~ 0.2 (wider d so that the 8r/d side cost is small)
    nL, dL = 2048, 1024
    null = mp_null(nL, dL, dev)
    g = torch.Generator().manual_seed(3)
    A = torch.randn(nL, 4, generator=g) @ torch.randn(4, dL, generator=g)
    Z = torch.randn(nL, dL, generator=g)
    W = (math.sqrt(0.2) * A / A.norm() + math.sqrt(0.8) * Z / Z.norm()) * 10
    s, V, Gn = I.spectral(W.to(torch.bfloat16), "gate", g, s4=False, keep=256)
    E = eshares(torch.linalg.eigvalsh(Gn))
    Lg = ledger_L(E, null, dL)
    assert abs(Lg["a"][4] - 0.2) < 0.03 and Lg["r_star"] == 4, Lg
    Zb = (0.02 * torch.randn(nL, dL, generator=g)).to(torch.bfloat16)
    Ln = ledger_L(eshares(torch.linalg.eigvalsh(I.spectral(Zb, "gate", g, s4=False)[2])), null, dL)
    assert Ln["sL"] < 0.01, Ln
    rows = lowrank_rows(W, V, 4, null[4], dL)
    assert rows.mean() > 0.05, float(rows.mean())
    # W: up = 2 gate -> R2bar 1; down two-source
    Ls = {l: lay(10 + l) for l in range(Lyr)}
    G = Ls[0]["gate"].float()
    Ls[0]["up"] = (2 * G).to(torch.bfloat16)
    Ls[0]["down"] = (0.5 * G - 0.3 * Ls[0]["up"].float()).t().contiguous().to(torch.bfloat16)
    o, su, sd = within_layer(**Ls[0])
    assert o["W_R2_up"] > 0.999 and o["W_R2_down"] > 0.99 and float(su.mean()) > 4, o
    o1, _, _ = within_layer(**Ls[1])
    assert o1["W_R2_up"] < 0.02 and o1["W_R2_down"] < 0.03, o1
    # X: layer 2 up = permuted gate of layer 3 (R3x) ; layer 1 down = layer 3 down (same index, R2x)
    perm = torch.randperm(n)
    Ls[2]["up"] = Ls[3]["gate"][perm].clone()
    Ls[1]["down"] = Ls[3]["down"].clone()
    Ts = [I.nview(L[k], k) for L in Ls.values() for k in I.MATS]
    gen = torch.Generator().manual_seed(1)
    xo, sX = x_ledger(Ts, gen, log=lambda *a: None, tile=256, r4=False)
    _qi, _R4 = r4x_omp(Ts, I.sketch_pool(Ts, gen), gen, q=256, qchunk=128)   # code path only (d = 128 saturates R^2)
    assert _R4.numel() == 256 and float(_R4.min()) >= -1e-6
    T = xo["tensor"]
    assert T[7]["X_R2"] > 0.95 and T[5]["X_R2"] > 0.95, (T[7], T[5])     # layer 2 up, layer 1 down
    assert T[3]["X_R2"] < 0.1 and T[0]["X_R2"] < 0.1, (T[3], T[0])       # layer 1 gate, layer 0 gate (W is not X)
    # D: rows 8-sparse in a secret orthonormal basis -> large kurtosis; Gaussian -> small
    Nn = 1 << 14
    Q, _ = torch.linalg.qr(torch.randn(d, d, generator=g))
    Cf = torch.zeros(Nn, d)
    pos = torch.rand(Nn, d, generator=g).argsort(1)[:, :8]
    Cf.scatter_(1, pos, torch.randn(Nn, 8, generator=g))
    sp = s6p((Cf @ Q.T).float(), gen, starts=16, iters=10, chunk=4096)
    gs = s6p(torch.randn(Nn, d, generator=g), gen, starts=16, iters=10, chunk=4096)
    spr = s6p((Cf @ Q.T).float(), gen, starts=16, iters=10, chunk=4096, robust=True)
    gsr = s6p(torch.randn(Nn, d, generator=g), gen, starts=16, iters=10, chunk=4096, robust=True)
    assert spr["kappa_max"] > 5 * gsr["kappa_max"], (spr, gsr)
    assert sp["kappa_max"] > 10 * gs["kappa_max"], (sp, gs)   # null overfits at N = 2^14: 1.7
    assert abs(elem_kurtosis(torch.randn(1 << 16, generator=g))) < 0.1
    # bins / top-f
    b = qbins(torch.arange(1000.0))
    assert abs(topmean([b], 1.0) - 499.5) < 1e-6 and abs(topmean([b], 0.1) - 0.1 * 949.5) < 1e-6
    print("selftest ok:", {"L_planted": round(Lg["sL"], 3), "L_null": round(Ln["sL"], 4), "W": round(o["W_s_up"], 2),
                           "X_up2": round(T[7]["X_s"], 2), "kappa sparse/gauss": (round(sp["kappa_max"], 1), round(gs["kappa_max"], 3)),
                           "R4x_null_a": round(xo["R4x_a_mean"], 4)})


if __name__ == "__main__":
    if sys.argv[1:] == ["test"]:
        selftest()
    else:
        print(__doc__)

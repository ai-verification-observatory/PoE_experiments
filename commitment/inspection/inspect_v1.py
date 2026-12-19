#!/usr/bin/env python3
"""Blue v1 inspection catalog (README.md), plain torch only (no compiled modules).

Tensors are the originals as committed: gate, up (n, d), down (d, n), BF16. "Neuron orientation" = (n, d): gate and
up as they are, down transposed, so every neuron vector is one row in R^d. All functions take torch tensors on any
device. Every statistic is a float; v1_thresholds.json records which direction is suspicious ("dir").

  python commitment/inspection/inspect_v1.py test      CPU self-test (small shapes, a few seconds)
"""
import lzma
import math
import sys
import time
import zlib

import torch

MATS = ("gate", "up", "down")
RS = (1, 4, 16, 64, 256, 1024)


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


def nview(W, name):
    return W.t() if name == "down" else W


def _entropy(counts):
    p = counts.double() / counts.sum()
    p = p[p > 0]
    return float(-(p * p.log2()).sum())


def top_share(X, frac=64):
    # mean over rows of the energy share of the top 1/frac entries (null for Gaussian rows ~0.12 at frac 64)
    e = X.float().pow(2)
    k = max(1, X.shape[-1] // frac)
    return float((e.topk(k, dim=-1).values.sum(-1) / e.sum(-1).clamp_min(1e-30)).mean())


def kurtosis(X):
    X = X.float()
    m2 = X.pow(2).mean(-1)
    return float((X.pow(4).mean(-1) / m2.pow(2).clamp_min(1e-30)).mean())


# ---------------- E1-E4: element level, one pass ----------------
def element_stats(W, name):
    b = W.contiguous().view(torch.int16).reshape(-1).to(torch.int32) & 0xFFFF
    ex, mant, N = (b >> 7) & 0xFF, b & 0x7F, b.numel()
    o = {"E1_nonfinite": int((ex == 0xFF).sum()),
         "E1_subnormal_share": float(((ex == 0) & (mant != 0)).sum()) / N}
    Wf = W.float()
    zero = Wf == 0
    o["E2_zero_share"] = float(zero.sum()) / N
    zn = nview(zero, name)
    o["E2_zero_rows"] = int(zn.all(1).sum())
    o["E2_zero_cols"] = int(zn.all(0).sum())
    h = torch.bincount(b, minlength=65536)
    o["E3_top_share"] = float(h.max()) / N
    o["E3_H16"] = _entropy(h)
    o["E3_Hhi"] = _entropy(torch.bincount(b >> 8, minlength=256))
    o["E3_Hlo"] = _entropy(torch.bincount(b & 255, minlength=256))
    nrm = nview(Wf, name).norm(dim=1)
    med = nrm.median().clamp_min(1e-30)
    o["E4_sd_log2norm"] = float(torch.log2(nrm.clamp_min(1e-30)).std())
    o["E4_max_over_median"] = float(nrm.max() / med)
    o["E4_share_below_med16"] = float((nrm < med / 16).float().mean())
    return o


# ---------------- E5: duplicate 128-byte units (64-bit unit fingerprints; collisions ~N^2/2^64) ----------------
def unit_fingerprints(W, seed=0x5EED):
    x = W.contiguous().view(-1).view(torch.int64).view(-1, 16)
    g = torch.Generator().manual_seed(seed)
    R = (torch.randint(-2 ** 61, 2 ** 61, (16,), generator=g, dtype=torch.int64) * 2 + 1).to(W.device)
    return (x * R).sum(1)  # wraps mod 2^64


def duplicate_units(fps):
    f = torch.cat(fps)
    return int(f.numel() - torch.unique(f).numel())


# ---------------- G1: generic compressibility (CPU, stdlib) ----------------
def compress_stats(W, gen, zbytes=4 << 20, lbytes=1 << 20):
    raw = W.contiguous().view(-1).view(torch.uint8)
    nb = raw.numel()
    zb = min(zbytes, nb) // 128 * 128
    off = int(torch.randint(0, (nb - zb) // 128 + 1, (1,), generator=gen)) * 128
    a = raw[off:off + zb].cpu().numpy().tobytes()
    lo, hi = a[0::2], a[1::2]
    lb = min(lbytes, len(a))
    return {"G1_zlib9": len(zlib.compress(a, 9)) / len(a),
            "G1_lzma": len(lzma.compress(a[:lb])) / lb,
            "G1_zlib9_planes": (len(zlib.compress(hi, 9)) + len(zlib.compress(lo, 9))) / len(a),
            "G1_zlib9_hi": len(zlib.compress(hi, 9)) / len(hi)}


# ---------------- S1-S5: within a matrix ----------------
def gram64(X, chunk=8192):
    G = None
    for s in range(0, X.shape[0], chunk):
        x = X[s:s + chunk].double()
        G = x.T @ x if G is None else G + x.T @ x
    return G


def dct2(x):
    # orthonormal DCT-II along the last dim (Makhoul, through the FFT)
    N = x.shape[-1]
    v = torch.cat([x[..., ::2], x[..., 1::2].flip(-1)], -1).double()
    V = torch.fft.fft(v, dim=-1)
    k = torch.arange(N, device=x.device, dtype=torch.float64)
    y = 2 * (V * torch.exp(-1j * math.pi * k / (2 * N))).real
    y[..., 0] *= math.sqrt(1 / (4 * N))
    y[..., 1:] *= math.sqrt(1 / (2 * N))
    return y


def _block(d):
    b = 1
    while b < 1024 and d % (2 * b) == 0:
        b *= 2
    return b


def wht_blocks(x):
    B = _block(x.shape[-1])
    y = x.double().reshape(*x.shape[:-1], -1, B)
    h = 1
    while h < B:
        y = y.reshape(*y.shape[:-1], B // (2 * h), 2, h)
        a, c = y[..., 0, :], y[..., 1, :]
        y = torch.stack((a + c, a - c), -2).reshape(*x.shape[:-1], -1, B)
        h *= 2
    return (y / math.sqrt(B)).reshape(x.shape)


def haar_blocks(x):
    B = _block(x.shape[-1])
    a = x.double().reshape(*x.shape[:-1], -1, B)
    parts = []
    while a.shape[-1] > 1:
        e, o = a[..., 0::2], a[..., 1::2]
        parts.append((e - o) / math.sqrt(2))
        a = (e + o) / math.sqrt(2)
    parts.append(a)
    return torch.cat(parts, -1).reshape(x.shape)


def spectral(W, name, gen, s4=True, keep=64):
    """S1 (energy shares E_r), S2 (sigma_min/sigma_max), S3 (max off-diagonal column correlation), S4/S5 on samples.
    Returns (stats, top-`keep` eigenvectors (d, keep) float32, Gram / trace (d, d) float64)."""
    X = nview(W, name)
    n, d = X.shape
    dev = X.device
    o = {}
    t0 = time.time()
    G = gram64(X)
    sync(dev); o["t_gram"] = time.time() - t0
    t0 = time.time()
    ev, V = torch.linalg.eigh(G)
    sync(dev); o["t_eigh"] = time.time() - t0
    ev, V = ev.flip(0).clamp_min(0), V.flip(1)
    tot = ev.sum()
    for r in RS:
        if r < d:
            o[f"S1_E{r}"] = float(ev[:r].sum() / tot)
    o["S2_smin_smax"] = float((ev[-1] / ev[0]).sqrt())
    dg = G.diagonal().clamp_min(1e-300).sqrt()
    C = (G / dg[:, None] / dg[None, :]).abs()
    C.fill_diagonal_(0)
    o["S3_max_offdiag_corr"] = float(C.max())
    del C
    if s4:
        t0 = time.time()
        ri = torch.randperm(n, generator=gen)[:min(4096, n)].to(dev)
        ci = torch.randperm(d, generator=gen)[:min(1024, d)].to(dev)
        Xs = X[ri].float()
        for r in (0, 16, 64, 256):
            if r >= d:
                continue
            Vr = V[:, :r].float()
            Xr = Xs - (Xs @ Vr) @ Vr.T if r else Xs
            o[f"S4_top64_r{r}"] = top_share(Xr)
            o[f"S4_kurt_r{r}"] = kurtosis(Xr)
        Xc = X[:, ci].T.float()
        o["S4_top64_cols"] = top_share(Xc)
        o["S4_kurt_cols"] = kurtosis(Xc)
        o["S5_top64_dct_d"] = top_share(dct2(Xs))
        o["S5_top64_wht"] = top_share(wht_blocks(Xs))
        o["S5_top64_haar"] = top_share(haar_blocks(Xs))
        o["S5_top64_dct_n"] = top_share(dct2(Xc))
        sync(dev); o["t_s45"] = time.time() - t0
    return o, V[:, :keep].float().contiguous(), G / tot


def spectrum_shares(G):
    ev = torch.linalg.eigvalsh(G).flip(0).clamp_min(0)
    tot = ev.sum()
    return {r: float(ev[:r].sum() / tot) for r in RS if r < G.shape[0]}, ev


# ---------------- R1, R5: within a layer ----------------
def _rowcos(A, B):
    return ((A * B).sum(1) / (A.norm(dim=1) * B.norm(dim=1)).clamp_min(1e-30)).abs()


def layer_relations(gate, up, down, r5=True):
    t0 = time.time()
    T = {"g": gate.float(), "u": up.float(), "d": down.t().float()}
    o = {}
    for a, b in (("g", "u"), ("g", "d"), ("u", "d")):
        c = _rowcos(T[a], T[b])
        o[f"R1_{a}{b}_mean"] = float(c.mean())
        o[f"R1_{a}{b}_max"] = float(c.max())
        o[f"R1_{a}{b}_count05"] = int((c > 0.5).sum())
    sync(gate.device); o["t_R1"] = time.time() - t0
    if r5:
        t0 = time.time()
        n, d = gate.shape
        for a, b in (("g", "u"), ("g", "d"), ("u", "d")):
            A, B = T[a], T[b]
            GAA, GAB = gram64(A), _cross64(A, B)
            trBB = float(sum((B[s:s + 8192].double() ** 2).sum() for s in range(0, n, 8192)))
            L, info = torch.linalg.cholesky_ex(GAA + 1e-12 * GAA.diagonal().mean() * torch.eye(d, device=A.device, dtype=GAA.dtype))
            Z = torch.cholesky_solve(GAB, L)
            o[f"R5_{a}{b}_R2"] = float((GAB * Z).sum() / trBB)
            if a + b == "gu":
                GBB = gram64(B)
                al = float(GAB.diagonal().sum() / GAA.diagonal().sum())
                GD = GBB - al * (GAB + GAB.T) + al * al * GAA
                sh, _ = spectrum_shares(GD)
                for r in (1, 16, 64):
                    o[f"R5_gu_diff_E{r}"] = sh[r]
                o["R5_gu_alpha"] = al
        sync(gate.device); o["t_R5"] = time.time() - t0
    return o


def _cross64(A, B, chunk=8192):
    G = None
    for s in range(0, A.shape[0], chunk):
        x, y = A[s:s + chunk].double(), B[s:s + chunk].double()
        G = x.T @ y if G is None else G + x.T @ y
    return G


# ---------------- across matrices: R2, R6, R7, R3, R3c, R4 ----------------
def r2_index_gram(Ts, chunk=1024):
    """Per neuron index i, the m vectors T_j[i] (all tensors, neuron orientation): lambda_min of the normalised Gram,
    leave-one-out R^2 = 1 - 1/(G^-1)_jj."""
    n, m = Ts[0].shape[0], len(Ts)
    lam, loo = [], []
    I = torch.eye(m, dtype=torch.float64, device=Ts[0].device)
    for s in range(0, n, chunk):
        X = torch.stack([T[s:s + chunk].float() for T in Ts], 1)
        X = X / X.norm(dim=2, keepdim=True).clamp_min(1e-30)
        G = (X @ X.transpose(1, 2)).double()
        lam.append(torch.linalg.eigvalsh(G)[:, 0])
        Gi = torch.linalg.inv(G + 1e-9 * I)
        loo.append((1 - 1 / Gi.diagonal(dim1=1, dim2=2)).max(1).values)
    lam, loo = torch.cat(lam), torch.cat(loo)
    return {"R2_lammin_min": float(lam.min()), "R2_lammin_mean": float(lam.mean()),
            "R2_loo_max": float(loo.max()), "R2_loo_mean": float(loo.mean()),
            "R2_loo_count05": int((loo > 0.5).sum())}


def r6_frobenius(Ts, gen, npos=1 << 20):
    n, d = Ts[0].shape
    pos = torch.randint(0, n * d, (npos,), generator=gen).to(Ts[0].device)
    rows, cols = pos // d, pos % d
    M = torch.stack([T[rows, cols].double() for T in Ts])
    M = M / M.norm(dim=1, keepdim=True).clamp_min(1e-300)
    G = M @ M.T
    ev = torch.linalg.eigvalsh(G)
    off = (G - torch.diag(G.diagonal())).abs()
    return {"R6_lammin": float(ev[0]), "R6_max_offdiag": float(off.max())}


def r7_subspaces(Vs, Gsum):
    m = len(Vs)
    vals = [float((Vs[i].T @ Vs[j]).pow(2).sum() / Vs[i].shape[1]) for i in range(m) for j in range(i + 1, m)]
    sh, ev = spectrum_shares(Gsum / Gsum.diagonal().sum())
    bulk = ev.mean()
    r0 = int(min(64, int((ev > 4 * bulk).sum())))
    o = {"R7_meancos2_max": max(vals), "R7_meancos2_mean": sum(vals) / len(vals), "R7_r0": r0}
    for r in (1, 4, 16, 64):
        o[f"R7_global_E{r}"] = sh[r]
    return o


def _proj(X, P):
    return X - (X @ P) @ P.T if P is not None else X


def sketch_pool(Ts, gen, s=1024, P=None, chunk=8192):
    d, dev = Ts[0].shape[1], Ts[0].device
    S = (torch.randn(d, s, generator=gen) / math.sqrt(s)).to(dev)
    out = []
    for T in Ts:
        for a in range(0, T.shape[0], chunk):
            x = _proj(T[a:a + chunk].float(), P)
            y = (x / x.norm(dim=1, keepdim=True).clamp_min(1e-30)) @ S
            out.append((y / y.norm(dim=1, keepdim=True).clamp_min(1e-30)).to(torch.bfloat16))
    return torch.cat(out)


def gather_rows(Ts, idx, P=None):
    n = Ts[0].shape[0]
    t, r = idx // n, idx % n
    out = torch.empty(idx.numel(), Ts[0].shape[1], device=idx.device)
    flat_t, flat_r = t.reshape(-1), r.reshape(-1)
    for j, T in enumerate(Ts):
        mk = flat_t == j
        if mk.any():
            out[mk] = T[flat_r[mk]].float()
    return _proj(out, P).reshape(*idx.shape, -1)


def r3_pairs(Ts, Y, P=None, tile=4096, tag="R3", skip_same_neuron=False):
    """All pairs of neuron vectors on the sketch; the best sketch partner of every vector re-checked exactly.
    skip_same_neuron (R3x): ignore the pairs R1 already tests (gate_i, up_i, down_:,i of the same layer), assuming Ts
    is ordered layer by layer as gate, up, down."""
    N, dev = Y.shape[0], Y.device
    n = Ts[0].shape[0]
    best = torch.empty(N, device=dev)
    arg = torch.empty(N, dtype=torch.long, device=dev)
    for s in range(0, N, tile):
        C = Y[s:s + tile] @ Y.T
        C.abs_()
        k = C.shape[0]
        C[torch.arange(k, device=dev), torch.arange(s, s + k, device=dev)] = 0
        if skip_same_neuron:
            i = torch.arange(s, s + k, device=dev)
            lay, row = i // (3 * n), i % n
            for t in range(3):
                C[torch.arange(k, device=dev), (3 * lay + t) * n + row] = 0
        m, a = C.max(1)
        best[s:s + k], arg[s:s + k] = m.float(), a
        del C
    exact = torch.empty(N, device=dev)
    for s in range(0, N, 65536):
        i = torch.arange(s, min(N, s + 65536), device=dev)
        A, B = gather_rows(Ts, i, P), gather_rows(Ts, arg[i], P)
        exact[i] = _rowcos(A, B)
    return {f"{tag}_sketch_max": float(best.max()), f"{tag}_exact_max": float(exact.max()),
            f"{tag}_count05": int((exact > 0.5).sum()), f"{tag}_count03": int((exact > 0.3).sum()),
            f"{tag}_sketch_cand03": int((best > 0.3).sum())}


def r3c_residual(Ts, tile=4096):
    """All pairs of residual-side vectors (columns of the neuron-orientation tensors, in R^n), exact in BF16."""
    Z = torch.cat([(T.float() / T.float().norm(dim=0, keepdim=True).clamp_min(1e-30)).T.to(torch.bfloat16) for T in Ts])
    N, dev = Z.shape[0], Z.device
    best = torch.empty(N, device=dev)
    for s in range(0, N, tile):
        C = (Z[s:s + tile] @ Z.T)
        C.abs_()
        k = C.shape[0]
        C[torch.arange(k, device=dev), torch.arange(s, s + k, device=dev)] = 0
        best[s:s + k] = C.max(1).values.float()
        del C
    del Z
    return {"R3c_max": float(best.max()), "R3c_count05": int((best > 0.5).sum())}


def r4_omp(Ts, Y, gen, P=None, q=4096, steps=16, ks=(1, 2, 4, 8, 16)):
    """16-step OMP of q sampled neuron vectors against the sketched pool (self excluded); exact re-fit R^2 per k."""
    N, dev = Y.shape[0], Y.device
    qi = torch.randperm(N, generator=gen)[:q].to(dev)
    qs = Y[qi].float()
    r = qs.clone()
    ar = torch.arange(qi.numel(), device=dev)
    sel = []
    for k in range(steps):
        C = r.to(torch.bfloat16) @ Y.T
        C.abs_()
        C[ar, qi] = 0
        for p in sel:
            C[ar, p] = 0
        sel.append(C.argmax(1))
        del C
        A = Y[torch.stack(sel, 1)].float()
        Gm = A @ A.transpose(1, 2) + 1e-6 * torch.eye(k + 1, device=dev)
        coef = torch.linalg.solve(Gm, A @ qs.unsqueeze(2))
        r = qs - (coef.transpose(1, 2) @ A).squeeze(1)
    sel = torch.stack(sel, 1)
    Xq = gather_rows(Ts, qi, P).double()
    o = {}
    for k in ks:
        Xa = gather_rows(Ts, sel[:, :k], P).double()
        Gm = Xa @ Xa.transpose(1, 2) + 1e-12 * torch.eye(k, device=dev, dtype=torch.float64)
        coef = torch.linalg.solve(Gm, Xa @ Xq.unsqueeze(2))
        res = Xq - (coef.transpose(1, 2) @ Xa).squeeze(1)
        R2 = 1 - res.pow(2).sum(1) / Xq.pow(2).sum(1)
        o[f"R4_R2_k{k}_mean"] = float(R2.mean())
        o[f"R4_R2_k{k}_count05"] = int((R2 > 0.5).sum())
    return o


# ---------------- the whole catalog over a set of layers ----------------
def catalog(layers, seed=7001, g1=True, spectral_on=True, cross=True, log=print):
    """layers: {l: {"gate", "up", "down"}} (originals, one device). Returns per-tensor, per-layer and cross stats
    plus the wall time of each check."""
    gen = torch.Generator().manual_seed(seed)
    dev = next(iter(layers.values()))["gate"].device
    res = {"tensor": {}, "layer": {}, "cross": {}, "times": {}}
    tm = res["times"]

    def tick(key, t0):
        sync(dev)
        tm[key] = tm.get(key, 0.0) + time.time() - t0

    Ts, Vs, fps, Gsum = [], [], [], None
    for l, L in layers.items():
        for name in MATS:
            W = L[name]
            t0 = time.time(); st = element_stats(W, name); tick("E1-E4", t0)
            t0 = time.time(); fps.append(unit_fingerprints(W)); tick("E5", t0)
            if g1:
                t0 = time.time(); st.update(compress_stats(W, gen)); tick("G1", t0)
            if spectral_on:
                t0 = time.time()
                s, V, Gn = spectral(W, name, gen)
                tick("S1-S5", t0)
                st.update(s); Vs.append(V)
                Gsum = Gn if Gsum is None else Gsum + Gn
                del Gn
            res["tensor"][f"{l}:{name}"] = st
            Ts.append(nview(W, name))
        t0 = time.time()
        res["layer"][str(l)] = layer_relations(L["gate"], L["up"], L["down"])
        tick("R1+R5", t0)
        log(f"  layer {l} done ({sum(tm.values()):.0f} s)")
    t0 = time.time(); res["cross"]["E5_dup_units"] = duplicate_units(fps); tick("E5", t0)
    del fps
    if not cross:
        return res
    c = res["cross"]
    t0 = time.time(); c.update(r2_index_gram(Ts)); tick("R2", t0)
    t0 = time.time(); c.update(r6_frobenius(Ts, gen)); tick("R6", t0)
    P = None
    if spectral_on:
        t0 = time.time(); c.update(r7_subspaces(Vs, Gsum)); tick("R7", t0)
        r0 = c["R7_r0"]
        if r0:
            _, V = torch.linalg.eigh(Gsum)
            P = V[:, -r0:].float().contiguous()
    for tag, PP in (("raw", None), ("proj", P)):
        if tag == "proj" and PP is None:
            continue
        sfx = "" if tag == "raw" else "p"
        t0 = time.time(); Y = sketch_pool(Ts, gen, P=PP); tick(f"R3{sfx}", t0)
        t0 = time.time(); c.update(r3_pairs(Ts, Y, PP, tag="R3" + sfx)); tick(f"R3{sfx}", t0)
        t0 = time.time()
        c.update({k.replace("R4", "R4" + sfx): v for k, v in r4_omp(Ts, Y, gen, PP).items()})
        tick(f"R4{sfx}", t0)
        del Y
    t0 = time.time(); c.update(r3c_residual(Ts)); tick("R3c", t0)
    return res


# ---------------- CPU self-test ----------------
def selftest():
    torch.manual_seed(0)
    torch.set_num_threads(2)
    n, d = 512, 128
    x = torch.randn(7, 256, dtype=torch.float64)
    for f in (dct2, wht_blocks, haar_blocks):
        y = f(x)
        assert torch.allclose(y.norm(dim=1), x.norm(dim=1), rtol=1e-10), f.__name__
    # DCT of a cosine is one spike
    k = torch.arange(256, dtype=torch.float64)
    assert top_share(dct2(torch.cos(math.pi * (2 * k + 1) * 5 / 512)[None]), 256) > 0.999

    def lay(seed, rel=None):
        g = torch.Generator().manual_seed(seed)
        G = (0.02 * torch.randn(n, d, generator=g)).to(torch.bfloat16)
        U = (0.02 * torch.randn(n, d, generator=g)).to(torch.bfloat16)
        D = (0.02 * torch.randn(d, n, generator=g)).to(torch.bfloat16)
        if rel == "x3":
            U, D = G * 2, (G.T * 4).contiguous()
        return {"gate": G, "up": U, "down": D}

    null = catalog({l: lay(10 + l) for l in range(3)}, log=lambda *a: None)
    x3 = catalog({0: lay(20, "x3"), 1: lay(21), 2: lay(22)}, log=lambda *a: None)
    assert null["layer"]["0"]["R1_gu_mean"] < 0.15 and x3["layer"]["0"]["R1_gu_mean"] > 0.999
    assert x3["layer"]["0"]["R1_gd_count05"] == n and null["layer"]["0"]["R1_gu_count05"] == 0
    assert x3["layer"]["0"]["R5_gu_R2"] > 0.999 and abs(null["layer"]["0"]["R5_gu_R2"] - d / n) < 0.06
    assert x3["cross"]["R2_lammin_min"] < 1e-6 < null["cross"]["R2_lammin_min"]
    assert x3["cross"]["R6_max_offdiag"] > 0.999 > 0.1 > null["cross"]["R6_max_offdiag"]
    assert x3["cross"]["R3_count05"] >= 3 * n and null["cross"]["R3_count05"] == 0
    assert x3["cross"]["R4_R2_k1_count05"] > 0.25 * 4096 and null["cross"]["R4_R2_k1_count05"] == 0
    # low rank is caught by S1; a duplicated unit by E5; zeros by E2
    g = torch.Generator().manual_seed(5)
    lr = ((torch.randn(n, 8, generator=g) @ torch.randn(8, d, generator=g)) * 0.01).to(torch.bfloat16)
    s, _, _ = spectral(lr, "gate", g)
    assert s["S1_E16"] > 0.99 and s["S2_smin_smax"] < 1e-3
    W = lay(30)["gate"].clone(); W[5] = W[7]
    assert duplicate_units([unit_fingerprints(W)]) == d * 2 // 128
    # the originals of attack X3 (r1_X3_evidence.json, the attacker's own record), rebuilt here, give the same roots
    import json, os
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.join(os.path.dirname(here), "declared_table"))
    import pipeline as PL
    ev = json.load(open(os.path.join(here, "r1_X3_evidence.json")))
    for rec in ev["records"][:2]:
        kind = rec["transform"]
        nn, dd = PL.SMALL[kind]
        Wx = x3_layer(240119 + PL.TYPES.index(kind), nn, dd)
        assert {k: PL.commit(v).hex() for k, v in Wx.items()} == rec["original_roots"], kind
    print("selftest ok:", {k: round(v, 4) for k, v in null["cross"].items() if isinstance(v, float)})


def x3_layer(seed, n, d):
    # red's X3 originals exactly as r1_X3_demo.run(): G = BF16(0.02 randn) on a CPU generator, up = 2G, down = 4G^T
    g = torch.Generator(device="cpu").manual_seed(seed)
    G = (0.02 * torch.randn((n, d), generator=g)).to(torch.bfloat16)
    return dict(gate=G, up=G * 2, down=(G.T * 4).contiguous())


if __name__ == "__main__":
    if sys.argv[1:] == ["test"]:
        selftest()
    else:
        print(__doc__)

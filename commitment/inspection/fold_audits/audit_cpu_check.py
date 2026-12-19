#!/usr/bin/env python3
"""
Can an auditor who does NOT know the cheater's hidden basis P detect weights that are sparse in it?

Weights: W_e = L_e S_e P for matrices e = 1..n sharing one hidden orthogonal basis P.
  S_e : sparse coefficients (k of d per row)      L_e : optional secret neuron-side mixer (orthogonal)

Why it should work: a coordinate that is zero with probability 1 - theta has kurtosis >= 1/theta,
whatever its non-zero values are. Rotating the basis hides WHICH directions are heavy-tailed,
not that they exist. Two blind searches over orthogonal A (no knowledge of P, L or the supports):

  rows    maximise the 4th moment of the rows projected on A (l4 / MSP orthogonal dictionary learning).
          Statistic: share of each row's energy in its k largest coefficients in the found basis.
  energy  uses only u_ej = |W_e a_j|^2, which no neuron-side mixer can change. Maximises the variance
          of u across matrices. Statistic rho = Var_e(u) / (2 mean_e(u)^2 / d_neuron); 1 for Gaussian.

Each is compared with the same search run on dense Gaussian matrices (null) and with the value at
the true basis (oracle, unavailable to the auditor).
Toy scale and Gaussian coefficients; trained weights are not Gaussian, so a real audit needs
calibration on honest models. Requires only numpy.
"""
import sys, time
import numpy as np

d = int(sys.argv[1]) if len(sys.argv) > 1 else 256      # residual dimension
dn, nb = 3 * d // 4, 8                                  # neurons per matrix, groups
k, g = d // nb, dn // nb
rng = np.random.default_rng(0)

def haar(n):
    q, r = np.linalg.qr(rng.standard_normal((n, n)))
    return q * np.sign(np.diag(r))

def polar(G):
    u, _, vt = np.linalg.svd(G, full_matrices=False)
    return u @ vt

def coefficients(form, shared_partition):
    """One matrix of sparse coefficients (dn x d)."""
    S = np.zeros((dn, d))
    if form == "per-row":                               # every row its own random support
        idx = np.argsort(rng.random((dn, d)), axis=1)[:, :k]
        np.put_along_axis(S, idx, rng.standard_normal((dn, k)), axis=1)
        return S
    part = shared_partition if form == "groups-shared" else rng.permutation(d)
    for b in range(nb):                                 # rows in a group share k positions
        S[b * g:(b + 1) * g, part[b * k:(b + 1) * k]] = rng.standard_normal((g, k))
    return S

def make(form, n_mat, P, mixer):
    part = rng.permutation(d)
    Ws = []
    for _ in range(n_mat):
        S = rng.standard_normal((dn, d)) * np.sqrt(k / d) if form == "dense" else coefficients(form, part)
        W = S @ P
        Ws.append(haar(dn) @ W if mixer else W)
    return np.stack(Ws)                                 # (n_mat, dn, d)

def topk_energy(Z):
    z2 = np.sort(Z ** 2, axis=1)[:, ::-1]
    return float((z2[:, :k].sum(1) / z2.sum(1)).mean())

def search_rows(Ws, iters=60):
    X = Ws.reshape(-1, d)
    A = haar(d)
    for _ in range(iters):
        Z = X @ A.T
        A = polar((Z ** 3).T @ X)
    return A

def rho(Ws, A):
    u = np.einsum('eij->ej', (Ws @ A.T) ** 2)           # (n_mat, d): energy of each matrix along each a_j
    return float((u.var(0) * dn / (2 * u.mean(0) ** 2)).mean())

def search_energy(Ws, iters=80):
    A = haar(d)
    for _ in range(iters):
        Z = Ws @ A.T                                    # (n_mat, dn, d)
        u = (Z ** 2).sum(1)
        ut = u - u.mean(0)
        G = np.einsum('ej,eij,eil->jl', ut, Z, Ws, optimize=True)
        A = polar(G)
    return A

P = haar(d)
print(f"d = {d}, {dn} neurons per matrix, k = {k} of {d} non-zero per row (theta = 1/{nb})\n")

print("ROW SEARCH: share of row energy in the k largest coefficients, in the basis the auditor finds")
print(f"  {'weights':44s} {'matrices':>8s} {'rows':>7s} {'found':>7s} {'oracle':>7s} {'null':>7s}")
null_cache = {}
for form, n_mat, mixer in [("per-row", 16, False), ("per-row", 192, False), ("groups-shared", 192, False),
                           ("groups-per-matrix", 192, False), ("per-row", 192, True), ("groups-shared", 192, True)]:
    Ws = make(form, n_mat, P, mixer)
    if n_mat not in null_cache:
        D = make("dense", n_mat, P, False)
        null_cache[n_mat] = topk_energy(D.reshape(-1, d) @ search_rows(D).T)
    A = search_rows(Ws)
    X = Ws.reshape(-1, d)
    name = form + (" + neuron-side mixer" if mixer else "")
    print(f"  {name:44s} {n_mat:8d} {len(X):7d} {topk_energy(X @ A.T) * 100:6.1f}% "
          f"{topk_energy(X @ P.T) * 100:6.1f}% {null_cache[n_mat] * 100:6.1f}%")

print("\nENERGY SEARCH (blind to any neuron-side mixer): rho in the basis the auditor finds; Gaussian = 1")
print(f"  {'weights':44s} {'matrices':>8s} {'found':>7s} {'oracle':>7s} {'null':>7s}")
for n_mat in ([64, 192, 768] if d <= 256 else [d * 3 // 4]):
    D = make("dense", n_mat, P, False)
    null = rho(D, search_energy(D))
    for form in ("per-row", "groups-shared", "groups-per-matrix"):
        t0 = time.time()
        Ws = make(form, n_mat, P, True)
        A = search_energy(Ws)
        print(f"  {form + ' + neuron-side mixer':44s} {n_mat:8d} {rho(Ws, A):7.2f} {rho(Ws, P):7.2f} {null:7.2f}"
              f"   [{time.time() - t0:.0f} s]")

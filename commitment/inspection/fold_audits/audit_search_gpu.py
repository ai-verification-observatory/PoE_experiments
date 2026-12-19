#!/usr/bin/env python3
"""Torch (GPU) port of audit_cpu_check.py: the same weights, searches and statistics, in float64 by default.
Torch's random generator replaces numpy's, so the draws differ and the numbers agree only statistically.

  python audit_search_gpu.py [d ...] [--nmat 64,192,768] [--dtype float64|float32] [--path auto|direct|gram]
                            [--no-rows] [--chunk N] [--seed S] [--out FILE]
  python audit_search_gpu.py --selftest        # small shapes, any device: each step against the numpy formulas
  python audit_search_gpu.py d ... --strong [--starts 4 --seeded 4 --iters 300 --every 50] [--forms dense,per-row,...]
      energy search only, with the mixer: several random and data-seeded starts (eigenvectors of one matrix's C_e),
      more steps, one pass per step over the C_e; the found basis is also scored on fresh matrices (held-out).
  python audit_search_gpu.py d --jacobi --replay-job J --replay-forms F --forms f [--picks random0,seeded0 --sweeps 15]
      Jacobi search (pairs of basis vectors, each rotated by its best angle; maximises rho itself) on exactly the
      matrices of --strong job J (its random stream replayed and checked), from its starts; held-out as there.
  python audit_search_gpu.py d ... --cheap [--blocks none,2,4,8,16,32,dense --cheap-nmat 192 --cheap-starts 2]
      block-diagonal (cheap) mixers: row search, and the energy search over the b-row blocks.
  python audit_search_gpu.py d ... --energy [--blocks none,8,dense --cheap-nmat 192]
      the energy statistic alone (no search): spread of the total energy of every matrix and of every b-row block (the
      mixer's invariant unit), unmatched and energy-matched, against the dense null's 2 b k^2 / d.
  --energy-match (with --strong or --cheap): the cheater rescales every row of its sparse coefficients to an energy drawn
      from the dense null's row-energy distribution, so row, block and matrix energies all follow the null's; the
      targets come from a generator of their own, so every matrix, start and held-out set is the unmatched run's draw,
      rescaled row by row. Rows record the spread of the energies of the mixer's invariant unit (matrix or block).

Energy search. u_ej = |W_e a_j|^2 = a_j^T C_e a_j with C_e = W_e^T W_e (d x d), and its update is
G_jl = sum_e ut_ej (C_e a_j)_l, so the search sees each matrix only through C_e, which no orthogonal neuron-side
mixer changes. Path "gram" forms every C_e once and then costs n_mat d^3 per step; path "direct" costs n_mat dn d^2
per step (two passes over the matrices, chunked). "auto" takes gram when dn > d (real MLP shapes), direct otherwise
(the toy's dn = 3d/4). Row search: as in the original (it needs the rows).
"""
import argparse, hashlib, json, math, os, time
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
NB = 8                                                  # groups; theta = 1/NB
EM_SEED = 1_000_003                                     # --energy-match: offset of the target generator's seed


class Toy:
    def __init__(self, d, dtype, dev, seed, chunk, ematch=False):
        self.d, self.dn = d, 3 * d // 4
        self.k, self.g = d // NB, self.dn // NB
        assert self.dn == NB * self.g and d == NB * self.k, "d must be a multiple of 32"
        self.dt, self.dev, self.chunk = dtype, dev, chunk
        self.gen = torch.Generator(device=dev).manual_seed(seed)
        self.ematch = ematch                            # energy-matched cheater: targets from a generator of their own
        self.egen = torch.Generator(device=dev).manual_seed(seed + EM_SEED) if ematch else None
        self.elog = None                                # a list: chunks() appends each matrix's total energy (host)

    def randn(self, *shape):
        return torch.randn(shape, generator=self.gen, dtype=self.dt, device=self.dev)

    def perms(self, B, n):                              # B independent random permutations of range(n)
        return torch.rand((B, n), generator=self.gen, device=self.dev).argsort(dim=1)

    def haar(self, n, batch=None):
        q, r = torch.linalg.qr(self.randn(n, n) if batch is None else self.randn(batch, n, n))
        return q * torch.sign(torch.diagonal(r, dim1=-2, dim2=-1)).unsqueeze(-2)

    def coefficients(self, form, part_shared, B):
        """B matrices of sparse coefficients (B, dn, d): k of d non-zero per row."""
        d, dn, k, g = self.d, self.dn, self.k, self.g
        S = torch.zeros((B, dn, d), dtype=self.dt, device=self.dev)
        if form == "per-row":                           # every row its own random support
            idx = torch.rand((B, dn, d), generator=self.gen, device=self.dev).argsort(dim=2)[..., :k]
        else:                                           # rows in a group share k positions
            part = part_shared.expand(B, d) if form == "groups-shared" else self.perms(B, d)
            idx = part.view(B, NB, 1, k).expand(B, NB, g, k).reshape(B, dn, k)
        S.scatter_(2, idx, self.randn(B, dn, k))
        return S

    def match_energy(self, S):
        """Every row of S (B, dn, d) rescaled to an energy drawn from the dense null's row energy, (k/d) chi2 with d
        degrees of freedom (Wilson-Hilferty: chi2_v = v (1 - 2/(9v) + z sqrt(2/(9v)))^3, z normal). Sums of independent
        rows then follow the null's block and matrix energies too, before and after any orthogonal mixer. Free for the
        cheater: a row scale folds into its compact form."""
        B, dn, d = S.shape
        v = float(d)
        z = torch.randn((B, dn), generator=self.egen, dtype=self.dt, device=self.dev)
        target = (self.k / d) * v * (1 - 2 / (9 * v) + z * math.sqrt(2 / (9 * v))) ** 3
        return S * (target / (S * S).sum(2)).sqrt().unsqueeze(2)

    def chunks(self, form, n_mat, P, mixer, part=None):
        """The matrices in chunks of self.chunk; the same random draws, in the same order, as the original make."""
        d, dn, k = self.d, self.dn, self.k
        part = self.perms(1, d) if part is None else part
        for s in range(0, n_mat, self.chunk):
            B = min(self.chunk, n_mat - s)
            S = self.randn(B, dn, d) * math.sqrt(k / d) if form == "dense" else self.coefficients(form, part, B)
            if self.ematch and form != "dense":
                S = self.match_energy(S)
            W = S @ P
            del S
            W = self.mix(W, mixer)
            if self.elog is not None:
                self.elog.append((W * W).sum((1, 2)).double().cpu())
            yield W

    def interleave(self):
        """Row order that takes row 0 of every group, then row 1 of every group, ...: b consecutive rows of it come from
        min(b, NB) different groups."""
        r = torch.arange(self.dn, device=self.dev)
        return (r % NB) * self.g + r // NB

    def mix(self, W, mixer):
        """The neuron-side mixer on (B, dn, d): False none; True or "dense" a Haar dn x dn per matrix (the draws of the
        earlier runs); an int b a cheap one, block-diagonal Haar b x b per matrix on the interleaved rows (rows of one
        group share a support, so a block inside one group would hide nothing). Online cost b MAs per weight."""
        if mixer is False or mixer is None:
            return W
        B, dn, d = W.shape
        if mixer is True or mixer == "dense":
            return self.haar(dn, batch=B) @ W
        b = int(mixer)
        L = self.haar(b, batch=B * (dn // b)).view(B, dn // b, b, b)
        return (L @ W[:, self.interleave()].view(B, dn // b, b, d)).view(B, dn, d)

    def make(self, form, n_mat, P, mixer, part=None):
        Ws = torch.empty((n_mat, self.dn, self.d), dtype=self.dt, device=self.dev)
        s = 0
        for W in self.chunks(form, n_mat, P, mixer, part):
            Ws[s:s + len(W)] = W
            s += len(W)
        return Ws

    def gram(self, form, n_mat, P, mixer, part=None):
        """C_e = W_e^T W_e of every matrix (n_mat, d, d), without keeping the matrices."""
        C = torch.empty((n_mat, self.d, self.d), dtype=self.dt, device=self.dev)
        s = 0
        for W in self.chunks(form, n_mat, P, mixer, part):
            C[s:s + len(W)] = W.transpose(1, 2) @ W
            s += len(W)
        return C


def polar(G):
    u, _, vt = torch.linalg.svd(G, full_matrices=False)
    return u @ vt


def topk_energy(Z, k):
    z2 = Z * Z
    return float((z2.topk(k, dim=1).values.sum(1) / z2.sum(1)).mean())


def search_rows(T, Ws, iters=60):
    X = Ws.reshape(-1, T.d)
    A = T.haar(T.d)
    for _ in range(iters):
        Z = X @ A.T
        A = polar((Z ** 3).T @ X)
        del Z
    return A


def rho_of(u, dn):
    return float((u.var(0, correction=0) * dn / (2 * u.mean(0) ** 2)).mean())


def energy_spread(T, e, b):
    """Energies e of units of b rows (a list of tensors or one tensor): sample variance over the dense null's
    2 b k^2 / d, and mean over b k. Sparse k-of-d rows with unit coefficients: variance ratio d/k = 8, whatever the
    orthogonal mixer within the unit."""
    e = torch.cat(e) if isinstance(e, list) else e.double().cpu()
    return dict(var_ratio=float(e.var(correction=1)) / (2 * b * T.k ** 2 / T.d), mean_ratio=float(e.mean()) / (b * T.k),
                n=int(e.numel()))


class Energy:
    """u (n_mat, d) and the search update for one basis A, over the matrices Ws (direct) or their C_e (gram)."""
    def __init__(self, Ws, path, chunk):
        self.n, self.dn, self.d = Ws.shape
        self.path = path if path != "auto" else ("gram" if self.dn > self.d else "direct")
        self.chunk = chunk
        self._Csum = None
        if self.path == "gram":
            self.C = torch.empty((self.n, self.d, self.d), dtype=Ws.dtype, device=Ws.device)
            for s in range(0, self.n, chunk):
                self.C[s:s + chunk] = Ws[s:s + chunk].transpose(1, 2) @ Ws[s:s + chunk]
            self.Ws = None
        else:
            self.Ws = Ws

    @classmethod
    def from_gram(cls, C, dn, chunk):
        E = cls.__new__(cls)
        E.n, E.d, E.dn, E.chunk, E.path, E.C, E.Ws, E._Csum = C.shape[0], C.shape[1], dn, chunk, "gram", C, None, None
        return E

    def gram_of(self, e):
        return self.C[e] if self.path == "gram" else self.Ws[e].T @ self.Ws[e]

    def Csum(self):
        if self._Csum is None:
            self._Csum = torch.zeros((self.d, self.d), dtype=(self.C if self.Ws is None else self.Ws).dtype,
                                     device=(self.C if self.Ws is None else self.Ws).device)
            for s, e in self._blocks():
                self._Csum += self.C[s:e].sum(0) if self.path == "gram" else \
                    self.Ws[s:e].reshape(-1, self.d).T @ self.Ws[s:e].reshape(-1, self.d)
        return self._Csum

    def step(self, A):
        """update(A) and rho(A) in one pass over the matrices: sum_e (u_ej - mean u_j)(C_e a_j)_l
        = sum_e u_ej (C_e a_j)_l - mean u_j (A C_sum)_jl, with u of each chunk known within the chunk."""
        u = torch.empty((self.n, self.d), dtype=A.dtype, device=A.device)
        G = torch.zeros((self.d, self.d), dtype=A.dtype, device=A.device)
        for s, e in self._blocks():
            if self.path == "gram":
                CA = self.C[s:e] @ A.T                 # (B, l, j) = (C_e a_j)_l
                u[s:e] = torch.einsum("jl,elj->ej", A, CA)
                G += torch.einsum("ej,elj->jl", u[s:e], CA)
                del CA
            else:
                Z = self.Ws[s:e] @ A.T
                u[s:e] = (Z * Z).sum(1)
                G += (Z * u[s:e, None, :]).reshape(-1, self.d).T @ self.Ws[s:e].reshape(-1, self.d)
                del Z
        G -= u.mean(0)[:, None] * (A @ self.Csum())
        return G, rho_of(u, self.dn)

    def _blocks(self):
        for s in range(0, self.n, self.chunk):
            yield s, min(s + self.chunk, self.n)

    def u(self, A):
        u = torch.empty((self.n, self.d), dtype=A.dtype, device=A.device)
        for s, e in self._blocks():
            if self.path == "gram":
                u[s:e] = torch.einsum("jl,elj->ej", A, self.C[s:e] @ A.T)
            else:
                Z = self.Ws[s:e] @ A.T
                u[s:e] = (Z * Z).sum(1)
        return u

    def update(self, A):
        u = self.u(A)
        ut = u - u.mean(0)
        G = torch.zeros((self.d, self.d), dtype=A.dtype, device=A.device)
        for s, e in self._blocks():
            if self.path == "gram":
                G += torch.einsum("ej,elj->jl", ut[s:e], self.C[s:e] @ A.T)
            else:
                Z = self.Ws[s:e] @ A.T
                G += (Z * ut[s:e, None, :]).reshape(-1, self.d).T @ self.Ws[s:e].reshape(-1, self.d)
        return G

    def rho(self, A):
        return rho_of(self.u(A), self.dn)


def search_energy(T, E, iters=80):
    A = T.haar(T.d)
    for _ in range(iters):
        A = polar(E.update(A))
    return A


def strong_search(T, E, starts, seeded, iters, every):
    """The same fixed point from several starts: `starts` Haar bases and `seeded` data-seeded ones, the eigenvectors
    of C_e of a random matrix e of the searched set (blind to the mixer, like everything else here: when a matrix's rows
    share supports, its C_e is block-diagonal in P and its eigenvectors are k-sparse in P, like a search seeded
    from rows of the data; for per-row supports or dense weights they are as dense as a random start). The auditor
    keeps the start with the highest in-sample rho. Returns one dict per start with its final basis and the rho
    trajectory."""
    es = T.perms(1, E.n)[0, :seeded].tolist()
    out = []
    for kind, e in [("random", None)] * starts + [("seeded", e) for e in es]:
        A = T.haar(T.d) if e is None else torch.linalg.eigh(E.gram_of(e)).eigenvectors.T.contiguous()
        traj, t0 = [], time.time()
        for it in range(iters):
            G, r = E.step(A)
            if it % every == 0:
                traj.append((it, r))
            A = polar(G)
        r = E.rho(A)
        traj.append((iters, r))
        out.append(dict(kind=kind, e=e, A=A, traj=traj, rho=r, seconds=time.time() - t0))
    return out


def heldout_rho(T, form, n_mat, P, part, As):
    """rho of each basis in As on n_mat fresh matrices of the same construction (same P, same shared partition)."""
    us = [torch.empty((n_mat, T.d), dtype=T.dt, device=T.dev) for _ in As]
    s = 0
    for W in T.chunks(form, n_mat, P, form != "dense", part):
        for u, A in zip(us, As):
            Z = W @ A.T
            u[s:s + len(W)] = (Z * Z).sum(1)
            del Z
        s += len(W)
    return [rho_of(u, T.dn) for u in us]


def heldout_blocks(T, form, n_mat, P, part, mixer, b, As):
    """rho of each basis in As over the b-row blocks of n_mat fresh matrices (same construction), from running sums."""
    s1 = [torch.zeros(T.d, dtype=T.dt, device=T.dev) for _ in As]
    s2 = [torch.zeros(T.d, dtype=T.dt, device=T.dev) for _ in As]
    n = 0
    for W in T.chunks(form, n_mat, P, mixer, part):
        X = W.reshape(-1, b, T.d)
        n += X.shape[0]
        for i, A in enumerate(As):
            Z = X @ A.T
            u = (Z * Z).sum(1)
            s1[i] += u.sum(0)
            s2[i] += (u * u).sum(0)
            del Z, u
    out = []
    for a1, a2 in zip(s1, s2):
        m = a1 / n
        out.append(float(((a2 / n - m * m) * b / (2 * m * m)).mean()))
    return out


# ---- Jacobi search: maximise rho directly, two basis vectors at a time ----------------------------------------------

class GramStore:
    """C_e = W_e^T W_e of every matrix (the draws of Toy.gram), on the GPU or, when large, in host memory; used on the
    GPU in chunks."""
    def __init__(self, T, form, n_mat, P, part, host):
        self.n, self.d, self.dn, self.dev, self.chunk = n_mat, T.d, T.dn, T.dev, T.chunk
        self.C = torch.empty((n_mat, T.d, T.d), dtype=T.dt, device="cpu" if host else T.dev)
        s = 0
        for W in T.chunks(form, n_mat, P, form != "dense", part):
            self.C[s:s + len(W)] = (W.transpose(1, 2) @ W).to(self.C.device)
            s += len(W)

    def blocks(self):
        for s in range(0, self.n, self.chunk):
            e = min(s + self.chunk, self.n)
            yield s, e, self.C[s:e].to(self.dev)

    def u(self, A):
        u = torch.empty((self.n, self.d), dtype=A.dtype, device=A.device)
        for s, e, C in self.blocks():
            u[s:e] = torch.einsum("jl,elj->ej", A, C @ A.T)
        return u

    def rho(self, A):
        return rho_of(self.u(A), self.dn)

    def rotated(self, A, dtype):
        """B_e = A C_e A^T of every matrix (on the GPU, stored in dtype) and rho(A) from its float64 diagonal."""
        B = torch.empty((self.n, self.d, self.d), dtype=dtype, device=self.dev)
        u = torch.empty((self.n, self.d), dtype=A.dtype, device=self.dev)
        for s, e, C in self.blocks():
            Bc = A @ C @ A.T
            u[s:e] = torch.diagonal(Bc, dim1=1, dim2=2)
            B[s:e] = Bc.to(dtype)
            del Bc
        return B, rho_of(u, self.dn)


def tournament(d, dev):
    """Round robin (circle method): d-1 rounds of d/2 disjoint pairs (J[r], L[r]); every pair exactly once."""
    idx, Js, Ls = list(range(d)), [], []
    for _ in range(d - 1):
        Js.append(idx[:d // 2])
        Ls.append(idx[::-1][:d // 2])
        idx = [idx[0], idx[-1]] + idx[1:-1]
    return torch.tensor(Js, device=dev), torch.tensor(Ls, device=dev)


def pair_objective(mom, phi):
    """Var u_j / mean u_j^2 + Var u_l / mean u_l^2 after rotating the pair (j, l) by theta = phi / 2, for every pair
    (rows) and candidate angle (columns): u_j = m + x cos phi + y sin phi, u_l = m - x cos phi - y sin phi."""
    mb, xb, yb, Smm, Sxx, Syy, Smx, Smy, Sxy = (v[:, None] for v in mom)
    c, s = torch.cos(phi), torch.sin(phi)
    q = Smm + c * c * Sxx + s * s * Syy + 2 * c * s * Sxy
    lin = 2 * (c * Smx + s * Smy)
    mu = c * xb + s * yb
    return (q + lin) / (mb + mu) ** 2 + (q - lin) / (mb - mu) ** 2


def pair_moments(m, x, y):
    """Means and (population) covariances over the matrices of m, x, y, per pair: what pair_objective needs."""
    mb, xb, yb = m.mean(0), x.mean(0), y.mean(0)
    mt, xt, yt = m - mb, x - xb, y - yb
    return (mb, xb, yb, (mt * mt).mean(0), (xt * xt).mean(0), (yt * yt).mean(0), (mt * xt).mean(0),
            (mt * yt).mean(0), (xt * yt).mean(0))


def jacobi_angles(m, x, y, K=128, R=33, levels=3):
    """Per pair (columns of m, x, y; rows = matrices), phi in [-pi/2, pi/2) maximising pair_objective (period pi in
    phi). Candidates: phi = 0 first (ties keep the basis, so rho never falls), the optimum of the unnormalised variance
    (closed form), a grid of K, then `levels` finer grids of R around the best. Returns phi."""
    mom = pair_moments(m, x, y)
    npair = m.shape[1]
    grid = -math.pi / 2 + math.pi * torch.arange(K, dtype=m.dtype, device=m.device) / K
    cand = torch.cat([torch.zeros((npair, 1), dtype=m.dtype, device=m.device),
                      0.5 * torch.atan2(2 * mom[8], mom[4] - mom[5])[:, None], grid.expand(npair, K)], 1)
    f = pair_objective(mom, cand)
    best = cand.gather(1, f.argmax(1, keepdim=True))
    fbest = f.max(1, keepdim=True).values
    width = math.pi / K
    off = torch.linspace(-1, 1, R, dtype=m.dtype, device=m.device)
    for _ in range(levels):
        c2 = best + width * off
        f2 = pair_objective(mom, c2)
        better = f2.max(1, keepdim=True).values > fbest
        best = torch.where(better, c2.gather(1, f2.argmax(1, keepdim=True)), best)
        fbest = torch.maximum(fbest, f2.max(1, keepdim=True).values)
        width *= 2 / (R - 1)
    return best[:, 0]


def givens_(B, J, L, ct, st, chunk):
    """B_e <- R B_e R^T in place for every e, R rotating each pair: row/column J -> c J + s L, L -> c L - s J."""
    c, s = ct.to(B.dtype), st.to(B.dtype)
    for i in range(0, B.shape[0], chunk):
        Bc = B[i:i + chunk]
        Rj, Rl = Bc[:, J, :], Bc[:, L, :]
        Bc[:, J, :] = c[:, None] * Rj + s[:, None] * Rl
        Bc[:, L, :] = c[:, None] * Rl - s[:, None] * Rj
        del Rj, Rl
        Cj, Cl = Bc[:, :, J], Bc[:, :, L]
        Bc[:, :, J] = Cj * c + Cl * s
        Bc[:, :, L] = Cl * c - Cj * s
        del Cj, Cl


def jacobi_search(G, A, sweeps, tol, wdt, chunk, check=None, label=""):
    """Jacobi sweeps that maximise rho itself (normalised, as reported), not the fixed point's unnormalised variance:
    each round rotates d/2 disjoint pairs, each by its best angle, so rho never falls; a sweep is the d-1 rounds of a
    round robin (every pair once). B_e = A C_e A^T is kept in wdt on the GPU and recomputed from the C_e in float64
    after every sweep (no drift), which also gives the exact rho. Stops after `sweeps` or when a sweep gains < tol.
    check (self-test): a dict; collects (rho before, rho after) of every round from B's diagonal in check["rounds"],
    and at the end of every sweep the largest |B_e - A C_e A^T| relative to max |B_e| in check["drift"]."""
    A = A.clone()
    Js, Ls = tournament(G.d, G.dev)
    B, r = G.rotated(A, wdt)
    traj = [(0, r, 0, 0.0)]
    for sw in range(1, sweeps + 1):
        t0, moved = time.time(), torch.zeros((), dtype=torch.int64, device=G.dev)
        for rnd, (J, L) in enumerate(zip(Js, Ls)):
            if check is not None:
                r0 = rho_of(torch.diagonal(B, dim1=1, dim2=2).double(), G.dn)
            Bjj, Bll, Bjl = B[:, J, J].double(), B[:, L, L].double(), B[:, J, L].double()
            th = jacobi_angles((Bjj + Bll) / 2, (Bjj - Bll) / 2, Bjl) / 2
            ct, st = torch.cos(th), torch.sin(th)
            givens_(B, J, L, ct, st, chunk)
            Aj, Al = A[J], A[L]
            A[J] = ct[:, None] * Aj + st[:, None] * Al
            A[L] = ct[:, None] * Al - st[:, None] * Aj
            moved += (th.abs() > 1e-6).sum()
            if check is not None:
                check["rounds"].append((r0, rho_of(torch.diagonal(B, dim1=1, dim2=2).double(), G.dn)))
            if sw == 1 and rnd == 49 and check is None:
                torch.cuda.synchronize() if G.dev.type == "cuda" else None
                print(f"      {label} first 50 rounds in {time.time() - t0:.1f} s (a sweep is {G.d - 1} rounds)",
                      flush=True)
        if check is not None:
            Bx, _ = G.rotated(A, B.dtype)
            check["drift"].append(float((B - Bx).abs().max() / Bx.abs().max()))
            del Bx
        del B
        A = polar(A)
        B, r = G.rotated(A, wdt)
        traj.append((sw, r, int(moved), time.time() - t0))
        print(f"      {label} sweep {sw}: rho {r:.4f}  pairs rotated {int(moved)}  [{time.time() - t0:.0f} s]", flush=True)
        if r - traj[-2][1] < tol:
            break
    del B
    return A, traj


def logged_strong(job, d):
    """The rows of an earlier --strong run (by job id), per form."""
    out = {}
    path = os.path.join(HERE, "results", "audit_search.jsonl")
    for line in open(path):
        r = json.loads(line)
        if r.get("section") == "energy-strong" and str(r.get("job")) == str(job) and r.get("d") == d:
            out[r["form"]] = r
    return out


def run_jacobi(d, a, dev, out):
    """Jacobi search on exactly the matrices of an earlier --strong run: replays its random stream (forms in that run's
    order; the replay is checked against its logged in-sample rho of P and of the random basis), starts from chosen
    starts of that run, and scores held-out on the same fresh matrices; prints that run's fixed-point result from the
    same start next to it."""
    dt = getattr(torch, a.dtype)
    T = Toy(d, dt, dev, a.seed + d, a.chunk)
    info = dict(d=d, dn=T.dn, k=T.k, dtype=a.dtype, seed=a.seed + d, **env_info(dev))
    P = T.haar(d)
    part = T.perms(1, d)
    R = T.haar(d)
    n_mat = int(a.nmat) if a.nmat else d * 3 // 4
    host = n_mat * d * d * 8 > a.gram_gpu_gb * 1e9
    logged = logged_strong(a.replay_job, d) if a.replay_job else {}
    run_forms, picks = a.forms.split(","), a.picks.split(",")
    wdt = getattr(torch, a.wdtype)
    print(f"d = {d}, {T.dn} neurons per matrix, k = {T.k}, {n_mat} matrices, {info['gpu']}\nJACOBI SEARCH (maximises "
          f"rho directly, pairs of basis vectors; B in {a.wdtype}, re-formed in float64 every sweep; C_e on "
          f"{'host' if host else 'device'}); replaying --strong job {a.replay_job or '-'} (forms {a.replay_forms}), "
          f"starts {a.picks}, at most {a.sweeps} sweeps, stop when a sweep gains < {a.tol}", flush=True)
    for form in a.replay_forms.split(","):
        t0 = time.time()
        if form not in run_forms:                       # draw what that run drew for this form, and move on
            for _ in T.chunks(form, n_mat, P, form != "dense", part):
                pass
            T.perms(1, n_mat)
            for _ in range(a.starts):
                T.haar(d)
            for _ in T.chunks(form, n_mat, P, form != "dense", part):
                pass
            print(f"\n  {form}: replayed its draws [{time.time() - t0:.0f} s]", flush=True)
            continue
        G = GramStore(T, form, n_mat, P, part, host)
        es = T.perms(1, n_mat)[0, :a.seeded].tolist()
        H = [T.haar(d) for _ in range(a.starts)]
        o_in, r_in = G.rho(P), G.rho(R)
        lg = logged.get(form)
        same = lg is not None and abs(o_in - lg["oracle_in"]) < 1e-9 * o_in and abs(r_in - lg["random_in"]) < 1e-9 * r_in
        print(f"\n  {form}: matrices formed [{time.time() - t0:.0f} s]; oracle in-sample {o_in:.10f}, random basis "
              f"{r_in:.10f}" + (f"; job {a.replay_job} logged {lg['oracle_in']:.10f}, {lg['random_in']:.10f}: "
                                f"{'SAME matrices' if same else 'DIFFERENT matrices'}" if lg else ""), flush=True)
        res = []
        for pick in picks:
            kind = pick.rstrip("0123456789")
            i = int(pick[len(kind):])
            t1 = time.time()
            if kind == "random":
                A0, e, idx = H[i], None, i
            else:
                e, idx = es[i], a.starts + i
                A0 = torch.linalg.eigh(G.C[e].to(dev)).eigenvectors.T.contiguous()
            A, traj = jacobi_search(G, A0, a.sweeps, a.tol, wdt, a.jchunk, label=pick)
            ref = lg["per_start"][idx] if (lg and same) else None
            res.append(dict(pick=pick, kind=kind, e=e, A=A, traj=traj, rho=traj[-1][1], seconds=time.time() - t1,
                            fixed_point=None if ref is None else dict(rho_in=ref["rho_in"], rho_heldout=ref["rho_heldout"],
                                                                     kind=ref["kind"], e=ref["e"])))
        ho = heldout_rho(T, form, n_mat, P, part, [r["A"] for r in res] + [P, R])
        for r, h in zip(res, ho):
            r["heldout"] = h
        name = "dense (null)" if form == "dense" else form + " + mixer"
        print(f"  {name}: oracle {o_in:.2f} / {ho[-2]:.2f}, random basis {r_in:.2f} / {ho[-1]:.2f}  (in-sample / "
              f"held-out)  [{time.time() - t0:.0f} s]", flush=True)
        for r in res:
            fp = r["fixed_point"]
            print(f"      {r['pick']:8s} Jacobi {r['rho']:6.2f} / {r['heldout']:5.2f} after {r['traj'][-1][0]} sweeps"
                  + (f";  fixed point (job {a.replay_job}, same start) {fp['rho_in']:6.2f} / {fp['rho_heldout']:5.2f}"
                     if fp else "") + f"   [{r['seconds']:.0f} s]", flush=True)
        with open(out, "a") as f:
            f.write(json.dumps({**info, "section": "energy-jacobi", "form": form, "n_mat": n_mat,
                                "replay_job": a.replay_job, "replay_same": same, "wdtype": a.wdtype,
                                "sweeps_max": a.sweeps, "tol": a.tol, "oracle_in": o_in, "oracle_heldout": ho[-2],
                                "random_in": r_in, "random_heldout": ho[-1], "seconds": time.time() - t0,
                                "per_start": [dict(pick=r["pick"], kind=r["kind"], e=r["e"], rho_in=r["rho"],
                                                   rho_heldout=r["heldout"], traj=r["traj"], seconds=r["seconds"],
                                                   fixed_point=r["fixed_point"]) for r in res]}) + "\n")
        del G, res
        torch.cuda.empty_cache() if dev.type == "cuda" else None
    print(flush=True)


# ---- cheap neuron-side mixers: block-diagonal Haar b x b ------------------------------------------------------------

def run_cheap(d, a, dev, out):
    """Row search and block-energy search against block-diagonal mixers of b rows. The whole-matrix energy search is not
    run: it sees each matrix only through C_e, which no orthogonal mixer changes, so its results with the dense mixer
    hold for any block size. Block energy: the energy search over the b-row blocks (the auditor told the blocks, its
    best case; a cheater could hide them with a row permutation)."""
    dt = getattr(torch, a.dtype)
    T = Toy(d, dt, dev, a.seed + d, a.chunk, a.energy_match)
    info = dict(d=d, dn=T.dn, k=T.k, dtype=a.dtype, seed=a.seed + d, energy_match=a.energy_match, **env_info(dev))
    P = T.haar(d)
    part = T.perms(1, d)
    R = T.haar(d)
    n_mat = a.cheap_nmat
    print(f"d = {d}, {T.dn} neurons per matrix, k = {T.k} of {d} non-zero per row, {n_mat} matrices, {info['gpu']}\n"
          f"CHEAP MIXER: block-diagonal Haar b x b per matrix on rows interleaved across the groups (b MAs per weight "
          f"online, vs k = {T.k} for the recipes)\n  rows: the row search (l4), share of row energy in the k largest "
          f"coefficients, found / oracle P (null: dense weights)\n  blocks: the energy search over the b-row blocks, "
          f"{a.cheap_starts} random starts x {a.iters} steps, rho in-sample / held-out (fresh matrices; Gaussian = 1)",
          flush=True)
    D = T.make("dense", n_mat, P, False)
    null_rows = topk_energy(D.reshape(-1, d) @ search_rows(T, D).T, T.k)
    del D
    print(f"  row-search null (dense weights): {null_rows * 100:.1f}%", flush=True)
    for bs in a.blocks.split(","):
        mixer = False if bs == "none" else ("dense" if bs == "dense" else int(bs))
        b = 1 if bs == "none" else (T.dn if bs == "dense" else int(bs))
        print(f"\n  mixer {bs}{'' if bs in ('none', 'dense') else ' rows per block'}:", flush=True)
        for form in a.forms.split(","):
            t0 = time.time()
            Ws = T.make(form, n_mat, P, mixer, part)
            row = dict(form=form, mixer=bs, b=b, n_mat=n_mat,
                       energy_in=energy_spread(T, (Ws.reshape(-1, b, d) ** 2).sum((1, 2)), b))
            txt = ""
            if form != "dense":
                A = search_rows(T, Ws)
                X = Ws.reshape(-1, d)
                row.update(rows_found=topk_energy(X @ A.T, T.k), rows_oracle=topk_energy(X @ P.T, T.k),
                           rows_null=null_rows)
                txt = f"rows {row['rows_found'] * 100:5.1f}% / {row['rows_oracle'] * 100:5.1f}%"
                del A, X
            E = Energy(Ws.reshape(-1, b, d), "direct", max(1, a.chunk * T.dn // b))
            res = strong_search(T, E, a.cheap_starts, 0, a.iters, a.every)
            T.elog = []
            ho = heldout_blocks(T, form, n_mat, P, part, mixer, b, [r["A"] for r in res] + [P, R])
            row["energy_heldout_matrix"] = energy_spread(T, T.elog, T.dn)
            T.elog = None
            best = max(range(len(res)), key=lambda i: res[i]["rho"])
            row.update(blocks_found_in=res[best]["rho"], blocks_found_heldout=ho[best], blocks_oracle_in=E.rho(P),
                       blocks_oracle_heldout=ho[-2], blocks_random_in=E.rho(R), blocks_random_heldout=ho[-1],
                       blocks_per_start=[dict(rho_in=r["rho"], rho_heldout=h, traj=r["traj"], seconds=r["seconds"])
                                         for r, h in zip(res, ho)], seconds=time.time() - t0)
            name = "dense (null)" if form == "dense" else form
            print(f"    {name:18s} {txt:22s}  blocks found {row['blocks_found_in']:6.2f} / {row['blocks_found_heldout']:5.2f}"
                  f"  oracle {row['blocks_oracle_in']:6.2f} / {row['blocks_oracle_heldout']:5.2f}  random basis "
                  f"{row['blocks_random_in']:5.2f} / {row['blocks_random_heldout']:5.2f}   (starts held-out "
                  f"{', '.join(f'{h:.2f}' for h in ho[:-2])})   energy spread of the {b}-row units "
                  f"{row['energy_in']['var_ratio']:.2f}x the null's   [{row['seconds']:.0f} s]", flush=True)
            with open(out, "a") as f:
                f.write(json.dumps({**info, "section": "cheap-mixer", "iters": a.iters, **row}) + "\n")
            del Ws, E, res
            torch.cuda.empty_cache() if dev.type == "cuda" else None
    print(flush=True)


def run_energy(d, a, dev, out):
    """Detection by energy, no search: for each form and mixer, the sample variance of the energies of the n_mat
    matrices and of their b-row blocks (b = 1: rows; dense: the matrix), over the dense null's, without and with
    --energy-match's rescaling (a fresh Toy per setting: the same draws)."""
    dt = getattr(torch, a.dtype)
    n_mat = a.cheap_nmat
    print(f"ENERGY STATISTIC, d = {d}, {n_mat} matrices per case: variance of matrix and block energies / dense null's",
          flush=True)
    for em in (False, True):
        T = Toy(d, dt, dev, a.seed + d, a.chunk, em)
        info = dict(d=d, dn=T.dn, k=T.k, dtype=a.dtype, seed=a.seed + d, energy_match=em, **env_info(dev))
        P = T.haar(d)
        part = T.perms(1, d)
        for bs in a.blocks.split(","):
            mixer = False if bs == "none" else ("dense" if bs == "dense" else int(bs))
            b = 1 if bs == "none" else (T.dn if bs == "dense" else int(bs))
            for form in a.forms.split(","):
                t0 = time.time()
                T.elog, units = [], []
                for W in T.chunks(form, n_mat, P, mixer, part):
                    units.append((W.reshape(-1, b, d) ** 2).sum((1, 2)).double().cpu())
                row = dict(form=form, mixer=bs, b=b, n_mat=n_mat, matrix=energy_spread(T, T.elog, T.dn),
                           unit=energy_spread(T, units, b), seconds=time.time() - t0)
                T.elog = None
                print(f"  {'matched' if em else 'unmatched':9s} mixer {bs:5s} {form:18s} matrix {row['matrix']['var_ratio']:6.2f}"
                      f"  {b}-row units {row['unit']['var_ratio']:6.2f} (n = {row['unit']['n']})", flush=True)
                with open(out, "a") as f:
                    f.write(json.dumps({**info, "section": "energy-spread", **row}) + "\n")
    print(flush=True)


def env_info(dev):
    with open(__file__, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()[:16]
    return dict(job=os.environ.get("SLURM_JOB_ID", "local"), torch=torch.__version__, script_sha256=sha,
                gpu=torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu")


def run(d, a, dev, out):
    dt = getattr(torch, a.dtype)
    T = Toy(d, dt, dev, a.seed + d, a.chunk)
    info = dict(d=d, dn=T.dn, k=T.k, dtype=a.dtype, seed=a.seed + d, **env_info(dev))
    def emit(row):
        with open(out, "a") as f:
            f.write(json.dumps({**info, **row}) + "\n")
    P = T.haar(d)
    print(f"d = {d}, {T.dn} neurons per matrix, k = {T.k} of {d} non-zero per row (theta = 1/{NB}), {a.dtype}, "
          f"{info['gpu']}\n", flush=True)
    if not a.no_rows:
        print("ROW SEARCH: share of row energy in the k largest coefficients, in the basis the auditor finds", flush=True)
        print(f"  {'weights':44s} {'matrices':>8s} {'rows':>7s} {'found':>7s} {'oracle':>7s} {'null':>7s}", flush=True)
        null_cache = {}
        for form, n_mat, mixer in [("per-row", 16, False), ("per-row", 192, False), ("groups-shared", 192, False),
                                   ("groups-per-matrix", 192, False), ("per-row", 192, True),
                                   ("groups-shared", 192, True)]:
            t0 = time.time()
            Ws = T.make(form, n_mat, P, mixer)
            if n_mat not in null_cache:
                D = T.make("dense", n_mat, P, False)
                null_cache[n_mat] = topk_energy(D.reshape(-1, d) @ search_rows(T, D).T, T.k)
                del D
            A = search_rows(T, Ws)
            X = Ws.reshape(-1, d)
            found, oracle = topk_energy(X @ A.T, T.k), topk_energy(X @ P.T, T.k)
            name = form + (" + neuron-side mixer" if mixer else "")
            print(f"  {name:44s} {n_mat:8d} {len(X):7d} {found * 100:6.1f}% {oracle * 100:6.1f}% "
                  f"{null_cache[n_mat] * 100:6.1f}%   [{time.time() - t0:.0f} s]", flush=True)
            emit(dict(section="rows", form=form, mixer=mixer, n_mat=n_mat, found=found, oracle=oracle,
                      null=null_cache[n_mat], seconds=time.time() - t0))
            del Ws, X
            torch.cuda.empty_cache() if dev.type == "cuda" else None
    print("\nENERGY SEARCH (blind to any neuron-side mixer): rho in the basis the auditor finds; Gaussian = 1", flush=True)
    print(f"  {'weights':44s} {'matrices':>8s} {'found':>7s} {'oracle':>7s} {'null':>7s}", flush=True)
    nmats = [int(x) for x in a.nmat.split(",")] if a.nmat else ([64, 192, 768] if d <= 256 else [d * 3 // 4])
    for n_mat in nmats:
        t0 = time.time()
        D = T.make("dense", n_mat, P, False)
        E = Energy(D, a.path, a.chunk)
        null = E.rho(search_energy(T, E))
        del D, E
        print(f"  {'(dense null)':44s} {n_mat:8d} {null:7.2f}   [{time.time() - t0:.0f} s]", flush=True)
        for form in ("per-row", "groups-shared", "groups-per-matrix"):
            t0 = time.time()
            Ws = T.make(form, n_mat, P, True)
            E = Energy(Ws, a.path, a.chunk)
            del Ws
            A = search_energy(T, E)
            found, oracle = E.rho(A), E.rho(P)
            print(f"  {form + ' + neuron-side mixer':44s} {n_mat:8d} {found:7.2f} {oracle:7.2f} {null:7.2f}"
                  f"   [{time.time() - t0:.0f} s, {E.path}]", flush=True)
            emit(dict(section="energy", form=form, mixer=True, n_mat=n_mat, found=found, oracle=oracle, null=null,
                      path=E.path, seconds=time.time() - t0))
            del E, A
            torch.cuda.empty_cache() if dev.type == "cuda" else None
    print(flush=True)


def run_strong(d, a, dev, out):
    """Energy search with the mixer only: several starts and more steps; every basis also scored on fresh matrices."""
    dt = getattr(torch, a.dtype)
    T = Toy(d, dt, dev, a.seed + d, a.chunk, a.energy_match)
    info = dict(d=d, dn=T.dn, k=T.k, dtype=a.dtype, seed=a.seed + d, energy_match=a.energy_match, **env_info(dev))
    P = T.haar(d)
    part = T.perms(1, d)                                # groups-shared: one partition for searched and fresh matrices
    R = T.haar(d)                                       # a random basis, the reference the search has to beat
    forms = a.forms.split(",")
    print(f"d = {d}, {T.dn} neurons per matrix, k = {T.k} of {d} non-zero per row (theta = 1/{NB}), {a.dtype}, "
          f"{info['gpu']}\nSTRONG ENERGY SEARCH (neuron-side mixer on every cheater matrix): {a.starts} random + "
          f"{a.seeded} seeded starts, {a.iters} steps each; the auditor keeps the start with the highest in-sample rho.\n"
          f"in-sample = on the searched matrices; held-out = the same basis on as many fresh matrices of the same "
          f"construction (Gaussian null = 1 for any fixed basis).", flush=True)
    nmats = [int(x) for x in a.nmat.split(",")] if a.nmat else [d * 3 // 4]
    for n_mat in nmats:
        null = None
        for form in forms:
            t0 = time.time()
            T.elog = []
            E = Energy.from_gram(T.gram(form, n_mat, P, form != "dense", part), T.dn, a.chunk)
            e_in = energy_spread(T, T.elog, T.dn)
            T.elog = None
            res = strong_search(T, E, a.starts, a.seeded, a.iters, a.every)
            T.elog = []
            ho = heldout_rho(T, form, n_mat, P, part, [r["A"] for r in res] + [P, R])
            e_ho = energy_spread(T, T.elog, T.dn)
            T.elog = None
            for r, h in zip(res, ho):
                r["heldout"] = h
            best = max(res, key=lambda r: r["rho"])
            row = dict(form=form, n_mat=n_mat, found_in=best["rho"], found_heldout=best["heldout"],
                       best_kind=best["kind"], oracle_in=E.rho(P), oracle_heldout=ho[-2], random_in=E.rho(R),
                       random_heldout=ho[-1], energy_in=e_in, energy_heldout=e_ho, seconds=time.time() - t0,
                       per_start=[dict(kind=r["kind"], e=r["e"], traj=r["traj"], rho_in=r["rho"],
                                       rho_heldout=r["heldout"], seconds=r["seconds"]) for r in res])
            if form == "dense":
                null = row
            name = "dense (null)" if form == "dense" else form + " + mixer"
            nul = (f"   null {null['found_in']:6.2f} / {null['found_heldout']:5.2f}" if null and form != "dense" else "")
            print(f"\n  {name:26s} {n_mat:5d} matrices: found {row['found_in']:6.2f} in-sample / {row['found_heldout']:5.2f}"
                  f" held-out ({best['kind']} start);  oracle {row['oracle_in']:6.2f} / {row['oracle_heldout']:5.2f};"
                  f"  random basis {row['random_in']:5.2f} / {row['random_heldout']:5.2f}{nul};  matrix-energy spread "
                  f"{e_in['var_ratio']:.2f} / {e_ho['var_ratio']:.2f}x the null's   [{row['seconds']:.0f} s]", flush=True)
            for r in res:
                tr = "  ".join(f"{it}:{v:.2f}" for it, v in r["traj"])
                print(f"      {r['kind']:6s}{'' if r['e'] is None else ' e=' + str(r['e']):8s} held-out "
                      f"{r['heldout']:5.2f}  in-sample by step  {tr}   [{r['seconds']:.0f} s]", flush=True)
            with open(out, "a") as f:
                f.write(json.dumps({**info, "section": "energy-strong", "starts": a.starts, "seeded": a.seeded,
                                    "iters": a.iters, "path": "gram-1pass", **row}) + "\n")
            del E, res
            torch.cuda.empty_cache() if dev.type == "cuda" else None
    print(flush=True)


def selftest(dev):
    """One step of each search against the original's numpy formulas on the same matrices, plus the invariances."""
    import numpy as np
    T = Toy(64, torch.float64, dev, 7, 3)
    P = T.haar(64)
    ok = True
    def check(name, cond, val=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  {'ok  ' if cond else 'FAIL'} {name} {val}", flush=True)
    check("haar orthogonal", torch.allclose(P @ P.T, torch.eye(64, dtype=P.dtype, device=dev), atol=1e-12))
    for form in ("per-row", "groups-shared", "groups-per-matrix"):
        S = T.coefficients(form, T.perms(1, 64), 5)
        nz = (S != 0)
        rows_ok = bool((nz.sum(2) == T.k).all())
        if form == "per-row":
            shape_ok = True
        else:
            sup = nz.view(5, NB, T.g, 64)
            shape_ok = bool((sup == sup[:, :, :1]).all()) and bool((sup.any(2).sum(1) == 1).all())
            if form == "groups-shared":
                shape_ok &= bool((sup == sup[:1]).all())
        check(f"coefficients {form}: k per row, group supports", rows_ok and shape_ok)
    Ws = T.make("groups-per-matrix", 9, P, True)
    Wn = Ws.cpu().numpy()
    A = T.haar(64)
    An = A.cpu().numpy()
    Z = Wn @ An.T                                       # the original's search_energy step and rho
    u = (Z ** 2).sum(1)
    ut = u - u.mean(0)
    Gn = np.einsum('ej,eij,eil->jl', ut, Z, Wn)
    rho_n = float((u.var(0) * T.dn / (2 * u.mean(0) ** 2)).mean())
    for path in ("direct", "gram"):
        E = Energy(Ws, path, 4)
        G = E.update(A).cpu().numpy()
        err = np.abs(G - Gn).max() / np.abs(Gn).max()
        check(f"energy update ({path}) = numpy", err < 1e-10, f"rel. err. {err:.1e}")
        check(f"rho ({path}) = numpy", abs(E.rho(A) - rho_n) < 1e-10 * rho_n, f"{E.rho(A):.6f} vs {rho_n:.6f}")
        G1, r1 = E.step(A)
        err1 = np.abs(G1.cpu().numpy() - Gn).max() / np.abs(Gn).max()
        check(f"one-pass step ({path}) = numpy", err1 < 1e-10 and abs(r1 - rho_n) < 1e-10 * rho_n, f"rel. err. {err1:.1e}")
    Eg = Energy.from_gram(torch.einsum("eil,eim->elm", Ws, Ws), T.dn, 4)
    G2, r2 = Eg.step(A)
    err2 = np.abs(G2.cpu().numpy() - Gn).max() / np.abs(Gn).max()
    check("one-pass step (from_gram) = numpy", err2 < 1e-10 and abs(r2 - rho_n) < 1e-10 * rho_n, f"rel. err. {err2:.1e}")
    A0 = torch.linalg.eigh(Eg.gram_of(3)).eigenvectors.T
    check("seeded start orthogonal", torch.allclose(A0 @ A0.T, torch.eye(64, dtype=A0.dtype, device=dev), atol=1e-12))
    Ta, Tb = Toy(64, torch.float64, dev, 11, 3), Toy(64, torch.float64, dev, 11, 3)
    Pa, Pb = Ta.haar(64), Tb.haar(64)
    pa, pb = Ta.perms(1, 64), Tb.perms(1, 64)
    Wa = Ta.make("groups-shared", 7, Pa, True, pa)
    Eh = Energy(Wa, "direct", 3)
    hb = heldout_rho(Tb, "groups-shared", 7, Pb, pb, [A, Pb])
    check("held-out rho = rho on the same draws", abs(hb[0] - Eh.rho(A)) < 1e-10 * hb[0]
          and abs(hb[1] - Eh.rho(Pa)) < 1e-10 * hb[1], f"{hb[0]:.4f} {hb[1]:.4f}")
    Tc = Toy(64, torch.float64, dev, 11, 3)
    Pc, pc = Tc.haar(64), Tc.perms(1, 64)
    check("gram() = W^T W of make()", torch.allclose(Tc.gram("groups-shared", 7, Pc, True, pc),
                                                    Wa.transpose(1, 2) @ Wa, rtol=0, atol=1e-10))
    L = T.haar(T.dn, batch=9)                           # a second orthogonal mixer per matrix changes nothing
    check("rho invariant to an orthogonal neuron-side mixer",
          abs(Energy(L @ Ws, "direct", 4).rho(A) - rho_n) < 1e-9 * rho_n)
    X = Wn.reshape(-1, 64)                              # the original's search_rows step and topk_energy
    Zr = X @ An.T
    u_, _, vt = np.linalg.svd((Zr ** 3).T @ X, full_matrices=False)
    A1n = u_ @ vt
    Xt = Ws.reshape(-1, 64)
    A1 = polar(((Xt @ A.T) ** 3).T @ Xt).cpu().numpy()
    check("row update = numpy", np.abs(A1 - A1n).max() < 1e-10, f"max abs diff {np.abs(A1 - A1n).max():.1e}")
    z2 = np.sort(Zr ** 2, axis=1)[:, ::-1]
    te_n = float((z2[:, :T.k].sum(1) / z2.sum(1)).mean())
    check("topk_energy = numpy", abs(topk_energy(Xt @ A.T, T.k) - te_n) < 1e-12)
    f64 = torch.float64
    # cheap mixer: on the same S, a block mixer leaves C_e unchanged and a block of b <= NB rows spans b group supports
    Tm1, Tm2 = Toy(64, f64, dev, 13, 8), Toy(64, f64, dev, 13, 8)
    P1, P2 = Tm1.haar(64), Tm2.haar(64)
    p1, p2 = Tm1.perms(1, 64), Tm2.perms(1, 64)
    W0, Wb = Tm1.make("groups-shared", 5, P1, False, p1), Tm2.make("groups-shared", 5, P2, 4, p2)
    sup = ((Wb @ P2.T).abs() > 1e-9).view(5, Tm2.dn // 4, 4, 64).any(2).sum(2)
    check("block mixer: C_e unchanged, every block of 4 rows spans 4 group supports",
          torch.allclose(Wb.transpose(1, 2) @ Wb, W0.transpose(1, 2) @ W0, rtol=0, atol=1e-10)
          and bool((sup == 4 * Tm2.k).all()))
    Tq1, Tq2 = Toy(64, f64, dev, 17, 4), Toy(64, f64, dev, 17, 4)
    Pq1, Pq2 = Tq1.haar(64), Tq2.haar(64)
    pq1, pq2 = Tq1.perms(1, 64), Tq2.perms(1, 64)
    Eb = Energy(Tq1.make("per-row", 6, Pq1, 4, pq1).reshape(-1, 4, 64), "direct", 5)
    hq = heldout_blocks(Tq2, "per-row", 6, Pq2, pq2, 4, 4, [A, Pq2])
    check("block held-out rho = block rho on the same draws", abs(hq[0] - Eb.rho(A)) < 1e-9 * hq[0]
          and abs(hq[1] - Eb.rho(Pq1)) < 1e-9 * hq[1], f"{hq[0]:.4f} {hq[1]:.4f}")
    # energy matching: the same draws, each row rescaled; row energies follow the null's; a mixer keeps block energies
    Tu, Te = Toy(64, f64, dev, 23, 8), Toy(64, f64, dev, 23, 8, ematch=True)
    Pu, Pe = Tu.haar(64), Te.haar(64)
    pu, pe = Tu.perms(1, 64), Te.perms(1, 64)
    for form in ("per-row", "groups-per-matrix"):
        Wu, We = Tu.make(form, 40, Pu, False, pu), Te.make(form, 40, Pe, False, pe)
        cos = (Wu * We).sum(2) / (Wu.norm(dim=2) * We.norm(dim=2))
        er = energy_spread(Te, (We ** 2).sum(2).reshape(-1), 1)
        check(f"energy match ({form}): rows = unmatched rows rescaled; row-energy spread and mean = null's",
              bool((cos > 1 - 1e-12).all()) and abs(er["var_ratio"] - 1) < 0.15 and abs(er["mean_ratio"] - 1) < 0.02,
              f"var {er['var_ratio']:.3f} mean {er['mean_ratio']:.4f} (unmatched var "
              f"{energy_spread(Tu, (Wu ** 2).sum(2).reshape(-1), 1)['var_ratio']:.2f})")
    Tv, Tw = Toy(64, f64, dev, 29, 8, ematch=True), Toy(64, f64, dev, 29, 8, ematch=True)
    Pv, Pw = Tv.haar(64), Tw.haar(64)
    pv, pw = Tv.perms(1, 64), Tw.perms(1, 64)
    Tw.elog = []
    Wv, Ww = Tv.make("per-row", 6, Pv, False, pv), Tw.make("per-row", 6, Pw, 4, pw)
    ev, ew = (Wv[:, Tv.interleave()].reshape(-1, 4, 64) ** 2).sum((1, 2)), (Ww.reshape(-1, 4, 64) ** 2).sum((1, 2))
    check("energy match: a block mixer keeps every block's energy; elog = matrix energies",
          torch.allclose(ev, ew, rtol=1e-12, atol=0) and torch.allclose(torch.cat(Tw.elog), (Ww ** 2).sum((1, 2)).cpu(),
                                                                         rtol=1e-12, atol=0))
    # Jacobi
    Js, Ls = tournament(32, dev)
    pairs = {frozenset(p) for J, L in zip(Js.tolist(), Ls.tolist()) for p in zip(J, L)}
    check("tournament: every pair exactly once, rounds disjoint", len(pairs) == 32 * 31 // 2 and
          all(len(set(J) | set(L)) == 32 for J, L in zip(Js.tolist(), Ls.tolist())))
    g = torch.Generator(device=dev).manual_seed(5)
    m = 1 + 0.2 * torch.rand((30, 6), generator=g, dtype=f64, device=dev)
    x, y = (0.3 * torch.randn((30, 6), generator=g, dtype=f64, device=dev) for _ in range(2))
    def direct(phi):                                    # the pair objective from its definition, phi (Q,) or (Q, 6)
        c, s = torch.cos(phi), torch.sin(phi)
        uj, ul = m[:, None] + x[:, None] * c + y[:, None] * s, m[:, None] - x[:, None] * c - y[:, None] * s
        return (uj.var(0, correction=0) / uj.mean(0) ** 2 + ul.var(0, correction=0) / ul.mean(0) ** 2)
    phi = jacobi_angles(m, x, y)
    fine = (-math.pi / 2 + math.pi * torch.arange(20000, dtype=f64, device=dev) / 20000)[:, None].expand(20000, 6)
    f_phi, f_fine = direct(phi[None, :])[0], direct(fine).max(0).values
    f_form = pair_objective(pair_moments(m, x, y), phi[:, None])[:, 0]
    check("Jacobi angle beats a 20000-point grid; pair objective = its definition",
          bool((f_phi >= f_fine - 1e-9 * f_fine).all()) and torch.allclose(f_form, f_phi, rtol=1e-12),
          f"worst margin {float((f_phi - f_fine).min()):.1e}")
    Tj, Th = Toy(32, f64, dev, 19, 8), Toy(32, f64, dev, 19, 8)
    Pj, pj = Tj.haar(32), Tj.perms(1, 32)
    Ph, ph = Th.haar(32), Th.perms(1, 32)
    Gj, Gh = GramStore(Tj, "groups-shared", 40, Pj, pj, False), GramStore(Th, "groups-shared", 40, Ph, ph, True)
    check("gram store in host memory = on the device", Gh.C.device.type == "cpu"
          and torch.allclose(Gh.C.to(dev), Gj.C, rtol=0, atol=0) and abs(Gh.rho(Pj) - Gj.rho(Pj)) < 1e-12)
    rec = dict(rounds=[], drift=[])
    Aj, trj = jacobi_search(Gj, Tj.haar(32), 3, -1.0, f64, 16, check=rec)
    check("Jacobi: rho never falls in a round (3 sweeps, float64)",
          all(r1 >= r0 - 1e-12 * abs(r0) for r0, r1 in rec["rounds"]),
          f"rho {trj[0][1]:.3f} -> {trj[-1][1]:.3f} (oracle {Gj.rho(Pj):.3f})")
    check("Jacobi: Givens-updated B_e = A C_e A^T; A orthogonal; logged rho = rho(A)",
          max(rec["drift"]) < 1e-12 and torch.allclose(Aj @ Aj.T, torch.eye(32, dtype=f64, device=dev), atol=1e-12)
          and abs(trj[-1][1] - Gj.rho(Aj)) < 1e-12 * trj[-1][1], f"drift {max(rec['drift']):.1e}")
    rec32 = dict(rounds=[], drift=[])
    _, tr32 = jacobi_search(Gj, Th.haar(32), 2, -1.0, torch.float32, 16, check=rec32)
    check("Jacobi in float32: drift within a sweep small", max(rec32["drift"]) < 1e-4,
          f"drift {max(rec32['drift']):.1e}, rho -> {tr32[-1][1]:.3f}")
    print("SELFTEST " + ("PASSED" if ok else "FAILED"), flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("d", nargs="*", type=int, default=[256])
    ap.add_argument("--nmat"); ap.add_argument("--dtype", default="float64", choices=["float64", "float32"])
    ap.add_argument("--path", default="auto", choices=["auto", "direct", "gram"])
    ap.add_argument("--no-rows", action="store_true"); ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "audit_search.jsonl"))
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--strong", action="store_true", help="energy search only: several starts, more steps, held-out")
    ap.add_argument("--starts", type=int, default=4); ap.add_argument("--seeded", type=int, default=4)
    ap.add_argument("--iters", type=int, default=300); ap.add_argument("--every", type=int, default=50)
    ap.add_argument("--forms", default="dense,per-row,groups-shared,groups-per-matrix")
    ap.add_argument("--require-cuda", action="store_true", help="stop if torch sees no GPU (instead of the CPU)")
    ap.add_argument("--jacobi", action="store_true", help="Jacobi search on the matrices of an earlier --strong run")
    ap.add_argument("--replay-job", help="job id of that --strong run (its rows check the replay)")
    ap.add_argument("--replay-forms", help="that run's --forms, in its order (default: --forms)")
    ap.add_argument("--picks", default="random0,seeded0", help="its starts to run from: random<i>, seeded<i>")
    ap.add_argument("--sweeps", type=int, default=15); ap.add_argument("--tol", type=float, default=1e-3)
    ap.add_argument("--wdtype", default="float32", choices=["float64", "float32"])
    ap.add_argument("--jchunk", type=int, default=128)
    ap.add_argument("--gram-gpu-gb", type=float, default=30.0, help="larger C_e sets stay in host memory")
    ap.add_argument("--cheap", action="store_true", help="row and block-energy search against block-diagonal mixers")
    ap.add_argument("--blocks", default="none,2,4,8,16,32,dense")
    ap.add_argument("--cheap-nmat", type=int, default=192); ap.add_argument("--cheap-starts", type=int, default=2)
    ap.add_argument("--energy", action="store_true", help="the energy statistic alone, unmatched and matched (no search)")
    ap.add_argument("--energy-match", action="store_true",
                    help="--strong/--cheap: sparse rows rescaled to the null's row-energy distribution")
    a = ap.parse_args()
    a.replay_forms = a.replay_forms or a.forms
    if a.energy_match and not (a.strong or a.cheap):
        raise SystemExit("--energy-match applies to --strong and --cheap only")
    if a.require_cuda and not torch.cuda.is_available():
        raise SystemExit(f"--require-cuda: torch {torch.__version__} (CUDA {torch.version.cuda}) sees no usable GPU")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not selftest(dev):
        raise SystemExit(1)
    if a.selftest:
        return
    fn = run_energy if a.energy else run_jacobi if a.jacobi else run_cheap if a.cheap else run_strong if a.strong else run
    for d in a.d:
        fn(d, a, dev, a.out)


if __name__ == "__main__":
    main()

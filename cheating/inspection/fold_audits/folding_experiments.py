#!/usr/bin/env python3
"""
Toy experiments: can a cheating prover fold a verifier-chosen weight rotation into a
compact representation of its weights?

Context: the lab note "Forcing memory use in AI inference to prevent sandbagging in memory
accounting". The honest prover holds W' = Quant(W Q^T) in memory (Q: seed-derived dense
rotation of the residual index). The note's cost model assumes a cheater first expands a
compact form to W and then rotates it online, at d_res multiply-adds (MA) per weight.

Experiments
  1  fold        Expand-then-rotate versus rotate-the-compact-form-then-expand.
                 (A B) Q^T = A (B Q^T): the rotation can be folded offline into whichever
                 factor carries the residual index. Measures MA per weight, rebuild time
                 relative to an honest read, and the correction diff the cheater must store
                 to reproduce the declared 4-bit codes exactly.
  2  visibility  What a foldable (linear) compact form leaves visible in the declared
                 weights. A one-sided rotation preserves the row Gram matrix W W^T, so
                 the tests are functions of that matrix: spectrum, row-pair cosines,
                 clustering, rank of cross-group Gram blocks.
  3  two-sided   Adds a verifier-chosen hidden-side transform G (declared weights are
                 Quant(G W Q^T)). Measures what G does to the fold and to the correction
                 diff, and what a cheater's own secret neuron-side mixer does to the
                 visibility tests of experiment 2.

Toy assumptions (read before quoting any number)
  - Weights are synthetic Gaussian, not trained weights.
  - The honest quantizer is round-to-nearest MXFP4. GPTQ is not modelled; its rounding
    decisions would add to the correction diff on every path.
  - The correction diff is a zeroth-order entropy bound (bits per weight), not a
    GPU-decodable format.
  - Timing uses the note's GB300 figures (constants below) in the bandwidth-bound decode
    regime, with a GEMM costed at the rate of its widest operand. Nothing is measured on
    a GPU.
  - Default shape is one Kimi K3 routed expert matrix: 3,072 neurons x 3,584 latent.

Usage
  python3 folding_experiments.py                 # all three, full size (~5 min on 2 cores)
  python3 folding_experiments.py --quick         # half size (~45 s)
  python3 folding_experiments.py -e 1 --groups 16

Requires only numpy.
"""
import argparse
import time
from dataclasses import dataclass

import numpy as np

# --------------------------------------------------------------------------------------
# Timing model (figures from the note: GB300, MXFP4 weights, decode regime)
# --------------------------------------------------------------------------------------
BANDWIDTH = 8e12                 # bytes/s of HBM read
BYTES_PER_WEIGHT = 0.53          # MXFP4 incl. block scale
RATE = {"MXFP4": 15e15, "MXFP8": 5e15, "BF16": 2.5e15}   # dense FLOP/s per operand format
T_HONEST_READ = BYTES_PER_WEIGHT / BANDWIDTH             # seconds per weight
WIDTH = {"MXFP4": 0, "MXFP8": 1, "BF16": 2}


def reads(ma_per_weight, *formats):
    """Time for `ma_per_weight` multiply-adds, in units of one honest weight read."""
    widest = max(formats, key=WIDTH.get)
    return 2 * ma_per_weight / RATE[widest] / T_HONEST_READ


# --------------------------------------------------------------------------------------
# Number formats
# --------------------------------------------------------------------------------------
FP4_LEVELS = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6.0])        # E2M1 magnitudes
FP4_MID = (FP4_LEVELS[1:] + FP4_LEVELS[:-1]) / 2


def _blocks(x):
    """(rows, n) -> (rows, ceil(n/32), 32), zero-padded: MX formats share a scale per 32 elements."""
    rows, n = x.shape
    pad = (-n) % 32
    if pad:
        x = np.pad(x, ((0, 0), (0, pad)))
    return x.reshape(rows, -1, 32)


def _shared_exponent(xb, emax):
    m = np.abs(xb).max(-1, keepdims=True)
    return np.floor(np.log2(np.where(m == 0, 1.0, m))) - emax


def mxfp4_encode(x, exponent=None):
    """Round to nearest MXFP4. Returns signed level index (-7..7) and the block exponent."""
    xb = _blocks(x)
    if exponent is None:
        exponent = _shared_exponent(xb, 2)
    y = xb / 2.0 ** exponent
    idx = np.sign(y) * np.searchsorted(FP4_MID, np.abs(y))    # saturates at the top level
    return idx.astype(np.int8), exponent


def mxfp4(x):
    idx, e = mxfp4_encode(x)
    v = np.sign(idx) * FP4_LEVELS[np.abs(idx)] * 2.0 ** e
    return v.reshape(x.shape[0], -1)[:, : x.shape[1]]


def mxfp8(x):
    """Round to nearest MXFP8 (E4M3 elements, shared block exponent)."""
    xb = _blocks(x)
    e = _shared_exponent(xb, 8)
    y = xb / 2.0 ** e
    a = np.abs(y)
    ex = np.clip(np.floor(np.log2(np.maximum(a, 1e-300))), -6, 8)
    q = np.minimum(np.round(a / 2.0 ** (ex - 3)) * 2.0 ** (ex - 3), 448)
    return (np.sign(y) * q * 2.0 ** e).reshape(x.shape[0], -1)[:, : x.shape[1]]


def bf16(x):
    """Round to 8 significant bits (exponent range ignored)."""
    a = np.abs(x)
    ex = np.floor(np.log2(np.maximum(a, 1e-300)))
    return np.sign(x) * np.round(a / 2.0 ** (ex - 7)) * 2.0 ** (ex - 7)


ROUND = {"MXFP4": mxfp4, "MXFP8": mxfp8, "BF16": bf16}


def entropy_bits(values):
    _, counts = np.unique(values, return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log2(p)).sum())


def correction_diff(honest_codes, R):
    """Bits per weight the cheater must store to turn its reconstruction R into the declared codes.

    The cheater re-quantizes R with the honest block exponent (paying for the exponent
    correction, amortised over 32 weights) and stores the per-weight code difference.
    Returns (fraction of mismatched codes, entropy bound in bits per weight).
    """
    idx_h, exp_h = honest_codes
    idx_c, _ = mxfp4_encode(R, exponent=exp_h)
    exp_c = _shared_exponent(_blocks(R), 2)
    d = (idx_h.astype(int) - idx_c.astype(int)).ravel()
    return float((d != 0).mean()), entropy_bits(d) + entropy_bits((exp_h - exp_c).ravel()) / 32


# --------------------------------------------------------------------------------------
# Linear algebra helpers and hidden-side transforms
# --------------------------------------------------------------------------------------
def haar(rng, n):
    """Orthogonal matrix drawn from the Haar measure."""
    q, r = np.linalg.qr(rng.standard_normal((n, n)))
    return q * np.sign(np.diag(r))


def fwht(x):
    """Orthonormal Walsh-Hadamard transform along axis 0 (length must be a power of two)."""
    n = x.shape[0]
    x = x.copy()
    h = 1
    while h < n:
        x = x.reshape(n // (2 * h), 2, h, -1)
        x = np.stack([x[:, 0] + x[:, 1], x[:, 0] - x[:, 1]], 1).reshape(n, -1)
        h *= 2
    return x / np.sqrt(n)


class BlockRotation:
    """Dense rotations on blocks of `size` neurons, after an optional seed-derived neuron
    permutation. Costs c = size multiply-adds per element."""

    def __init__(self, rng, d_neuron, size=64, permute=True):
        self.n, self.size, self.c = d_neuron, size, size
        self.perm = rng.permutation(d_neuron) if permute else np.arange(d_neuron)
        self.blocks = np.stack([haar(rng, size) for _ in range(d_neuron // size)])
        self.short = f"block-{size}"
        self.name = f"block-{size} rotations" + (", seed-permuted neurons" if permute else ", public partition")

    def __call__(self, T, entries=None):
        """Apply to the neuron (row) index of T. `entries` optionally rounds G's own entries."""
        B = self.blocks if entries is None else np.stack([ROUND[entries](b) for b in self.blocks])
        X = T[self.perm].reshape(self.n // self.size, self.size, -1)
        return np.einsum("bij,bjk->bik", B, X).reshape(self.n, -1)


class HadamardType:
    """Seed-derived permutation and signs, Walsh-Hadamard on power-of-two chunks, then a small
    rotation across chunks (3,072 = 3 x 1,024 is not a power of two). c ~ log2(chunk) + chunks."""

    def __init__(self, rng, d_neuron):
        self.n = d_neuron
        self.chunk = d_neuron & -d_neuron              # largest power of two dividing d_neuron
        self.m = d_neuron // self.chunk
        self.c = int(np.log2(self.chunk)) + self.m
        self.perm = rng.permutation(d_neuron)
        self.sign = rng.choice([-1.0, 1.0], d_neuron)[:, None]
        self.O = haar(rng, self.m)
        self.short = "Hadamard-type"
        self.name = "Hadamard-type, seed-permuted neurons"

    def __call__(self, T, entries=None):               # entries are +-1 and a tiny rotation: left exact
        X = (T[self.perm] * self.sign).reshape(self.m, self.chunk, -1)
        X = np.stack([fwht(X[i]) for i in range(self.m)])
        return np.einsum("ij,jnk->ink", self.O, X).reshape(self.n, -1)


# --------------------------------------------------------------------------------------
# Configuration and structured weights
# --------------------------------------------------------------------------------------
@dataclass
class Config:
    d_res: int = 3584        # residual / latent index (rotated by Q)
    d_neuron: int = 3072     # hidden index
    groups: int = 8
    g_block: int = 64        # block size of the block-rotation G
    seed: int = 0

    @property
    def k(self):             # coefficients per row of the compact form = MA per weight after folding Q
        return self.d_res // self.groups

    @property
    def g(self):             # rows per group
        return self.d_neuron // self.groups

    def validate(self):
        assert self.d_res % 32 == 0, "d_res must be a multiple of 32 (MX block size)"
        assert self.d_res % self.groups == 0 and self.d_neuron % self.groups == 0, "groups must divide both dims"
        assert self.d_neuron % self.g_block == 0, "g_block must divide d_neuron"


def disjoint_blocks(rng, cfg, exact_fp4=True):
    """Compact form of Appendix A: block-diagonal weights (later hidden behind a rotation P).
    Returns the list of dense blocks and the full sparse matrix. With exact_fp4 the cheater's
    coefficients are exactly representable in MXFP4 by design."""
    S = [rng.standard_normal((cfg.g, cfg.k)) for _ in range(cfg.groups)]
    if exact_fp4:
        S = [mxfp4(s) for s in S]
    full = np.zeros((cfg.d_neuron, cfg.d_res))
    for i, s in enumerate(S):
        full[i * cfg.g:(i + 1) * cfg.g, i * cfg.k:(i + 1) * cfg.k] = s
    return S, full


def expand_blocks(S, pool, cfg):
    """Cheater's online rebuild for the block form: one dense (g x k) @ (k x d_res) GEMM per group."""
    return np.vstack([S[i] @ pool[i * cfg.k:(i + 1) * cfg.k] for i in range(cfg.groups)])


# --------------------------------------------------------------------------------------
# Row-Gram audit statistics (experiments 2 and 3)
# --------------------------------------------------------------------------------------
def gram_report(D, cfg, rng, labels=None):
    """Tests on a declared weight matrix D that need no knowledge of the cheater's basis."""
    n = D.shape[0]
    Dn = D / np.linalg.norm(D, axis=1, keepdims=True)
    C = Dn @ Dn.T
    np.fill_diagonal(C, 0)
    off = C[np.triu_indices(n, 1)]
    out = {"cos_std": off.std(), "kurtosis": (off ** 4).mean() / (off ** 2).mean() ** 2 - 3}

    sv = np.linalg.svd(D, compute_uv=False)
    out["sv_before"], out["sv_after"], out["sv_min"] = sv[cfg.k - 1] / sv[0], sv[cfg.k] / sv[0], sv[-1] / sv[0]

    # (a) threshold clustering: connect rows whose cosine is far outside the dense-matrix range
    adj = np.abs(C) > 4.5 / np.sqrt(cfg.d_res)
    comp = -np.ones(n, int)
    n_comp = 0
    for s in range(n):
        if comp[s] >= 0:
            continue
        stack = [s]
        comp[s] = n_comp
        while stack:
            for v in np.flatnonzero(adj[stack.pop()] & (comp < 0)):
                comp[v] = n_comp
                stack.append(v)
        n_comp += 1
    sizes = np.bincount(comp)
    out["clusters"], out["largest"] = int((sizes >= max(8, n // (4 * cfg.groups))).sum()), int(sizes.max())

    # (b) blind spectral clustering on squared cosines
    w, v = np.linalg.eigh(C * C)
    out["eigengap"] = w[-cfg.groups] / np.abs(w[:-cfg.groups]).max()
    if labels is not None:
        E = v[:, -cfg.groups:]
        E = E / np.linalg.norm(E, axis=1, keepdims=True)
        best, best_lab = -np.inf, None
        for _ in range(20):
            cent = E[rng.choice(n, cfg.groups, replace=False)]
            for _ in range(50):
                lab = np.argmax(E @ cent.T, 1)
                cent = np.array([E[lab == j].mean(0) if (lab == j).any() else cent[j] for j in range(cfg.groups)])
                cent /= np.linalg.norm(cent, axis=1, keepdims=True)
            score = (E * cent[lab]).sum()
            if score > best:
                best, best_lab = score, lab
        out["purity"] = sum(np.bincount(labels[best_lab == j], minlength=cfg.groups).max()
                            for j in range(cfg.groups)) / n
    return out


def top_energy(X, r):
    s = np.linalg.svd(X, compute_uv=False)
    return (s[:r] ** 2).sum() / (s ** 2).sum()


# --------------------------------------------------------------------------------------
# Experiment 1: expand-then-rotate versus fold-then-expand
# --------------------------------------------------------------------------------------
def experiment_fold(cfg):
    rng = np.random.default_rng(cfg.seed + 1)
    print("\n" + "=" * 100)
    print("EXPERIMENT 1  fold: expand-then-rotate versus rotate-the-compact-form-then-expand")
    print("=" * 100)
    print(f"Hidden structure: {cfg.groups} diagonal blocks behind a secret rotation P (Appendix A example).")
    Q, P = haar(rng, cfg.d_res), haar(rng, cfg.d_res)
    S, S_full = disjoint_blocks(rng, cfg)
    W = bf16(S_full @ P)                               # committed master weights: dense, structure hidden
    honest = mxfp4_encode(W @ Q.T)                     # declared codes: rotate at full precision, then round
    M = P @ Q.T                                        # folded offline, shared by every matrix on this latent

    print(f"\n  {'cheating path':58s} {'MA/weight':>9s} {'rebuild/read':>12s} {'mismatched':>10s} {'diff bits':>9s}")

    def row(name, R, ma, *fmts):
        mism, bits = correction_diff(honest, R)
        print(f"  {name:58s} {ma:9d} {reads(ma, *fmts):11.2f}x {mism * 100:9.2f}% {bits:9.2f}")

    W4, Q4, Q8 = mxfp4(W), mxfp4(Q), mxfp8(Q)
    row("A1 expand, then rotate:  W MXFP4 x Q MXFP4  (note's model)", W4 @ Q4.T, cfg.d_res, "MXFP4", "MXFP4")
    row("A2 expand, then rotate:  W MXFP4 x Q MXFP8", W4 @ Q8.T, cfg.d_res, "MXFP4", "MXFP8")
    row("A3 expand, then rotate:  W BF16  x Q MXFP4", W @ Q4.T, cfg.d_res, "BF16", "MXFP4")
    row("A4 expand, then rotate:  W BF16  x Q MXFP8", W @ Q8.T, cfg.d_res, "BF16", "MXFP8")
    for tag, fmt in [("B1", "MXFP4"), ("B2", "MXFP8"), ("B3", "BF16")]:
        row(f"{tag} Q folded into compact form: blocks MXFP4 x pool {fmt}",
            expand_blocks(S, ROUND[fmt](M), cfg), cfg.k, "MXFP4", fmt)

    err = np.abs(expand_blocks(S, M, cfg) - (S_full @ P) @ Q.T).max()
    compact_bits = 4.25 / cfg.groups
    print(f"\n  Identity check, max |S (P Q^T) - (S P) Q^T| = {err:.1e}")
    print(f"  Cheater's memory on path B1: {compact_bits:.2f} (compact) + diff bits, against 4.25 declared;")
    print(f"  the pool P Q^T ({cfg.d_res}^2 entries) is shared by every matrix on the same latent.")


# --------------------------------------------------------------------------------------
# Experiment 2: what a foldable compact form leaves visible
# --------------------------------------------------------------------------------------
def flatten_variance(k, d_res):
    """Noise variance v such that near-orthonormal rows in k dims have pair-cosine variance 1/d_res."""
    f = lambda v: (2 * v + k * v * v) / (1 + k * v) ** 2 - 1 / d_res
    lo, hi = 0.0, 1.0 / k
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
    return (lo + hi) / 2


def experiment_visibility(cfg):
    rng = np.random.default_rng(cfg.seed + 2)
    dn, dL, k, g, nb = cfg.d_neuron, cfg.d_res, cfg.k, cfg.g, cfg.groups
    print("\n" + "=" * 100)
    print("EXPERIMENT 2  visibility: what a foldable compact form leaves in the declared weights")
    print("=" * 100)
    print("Tests run on Quant(W Q^T) with neurons shuffled; none uses the cheater's basis.")
    print(f"Dense-matrix reference for row-pair cosines: 1/sqrt(d_res) = {100 / np.sqrt(dL):.2f}%.")
    Q, P = haar(rng, dL), haar(rng, dL)
    labels = np.repeat(np.arange(nb), g)
    supports = [rng.choice(dL, k, replace=False) for _ in range(nb)]    # overlapping k-subsets of the hidden basis
    overlap = len(np.intersect1d(supports[0], supports[1]))
    dense_ref = top_energy(rng.standard_normal((g, dL)) @ rng.standard_normal((g, dL)).T, max(overlap, 1))

    def grouped(coefficients):
        W = np.zeros((dn, dL))
        for i, sup in enumerate(supports):
            W[i * g:(i + 1) * g, sup] = coefficients()
        return W @ P

    def flattened():                                   # rows near-orthonormal inside the group's subspace
        U = np.linalg.qr(rng.standard_normal((k, g)))[0].T
        return U + rng.standard_normal((g, k)) * np.sqrt(flatten_variance(k, dL))

    per_row = np.zeros((dn, dL))
    for i in range(dn):
        per_row[i, rng.choice(dL, k, replace=False)] = rng.standard_normal(k)

    cases = [
        ("dense Gaussian (reference)", rng.standard_normal((dn, dL)), None, False),
        (f"low rank r={k}", rng.standard_normal((dn, k)) @ rng.standard_normal((k, dL)) / np.sqrt(k), None, False),
        (f"{nb} disjoint blocks behind P", disjoint_blocks(rng, cfg, exact_fp4=False)[1] @ P, labels, False),
        (f"{nb} groups, overlapping supports", grouped(lambda: rng.standard_normal((g, k))), labels, True),
    ]
    if g <= k:
        cases.append(("  same, pair statistics flattened", grouped(flattened), labels, True))
    cases.append(("every row its own random support", per_row @ P, None, False))

    print(f"\n  {'compact form':36s} {'cos std':>7s} {'kurtosis':>8s} {'sv drop at k':>14s} {'thr. clusters':>15s} "
          f"{'blind purity':>12s} {'cross-group Gram':>17s}")
    for name, W, lab, cross in cases:
        perm = rng.permutation(dn)                     # the cheater shuffles neurons
        D = mxfp4(W @ Q.T)[perm]
        r = gram_report(D, cfg, rng, None if lab is None else lab[perm])
        purity = f"{r['purity'] * 100:.1f}%" if "purity" in r else "n/a"
        if cross:                                      # uses the true groups: rank is bounded by the support overlap
            lp = lab[perm]
            cg = f"{top_energy(D[lp == 0] @ D[lp == 1].T, overlap) * 100:.1f}% in {overlap}"
        else:
            cg = "n/a"
        print(f"  {name:36s} {r['cos_std'] * 100:6.2f}% {r['kurtosis']:8.2f} "
              f"{r['sv_before']:6.3f}->{r['sv_after']:5.3f} {r['clusters']:6d} (max {r['largest']:4d}) "
              f"{purity:>12s} {cg:>17s}")
    print(f"\n  Cross-group Gram column: energy in the top-{overlap} singular values of one group's rows against")
    print(f"  another's (support overlap {overlap}); a dense matrix gives {dense_ref * 100:.1f}%.")
    kurt = lambda X: (X ** 4).mean() / (X ** 2).mean() ** 2 - 3
    print(f"  Random-support form, excess kurtosis of entries: {kurt(per_row @ P):.2f} in the committed basis, "
          f"{kurt(per_row):.2f} in the cheater's basis.")


# --------------------------------------------------------------------------------------
# Experiment 3: adding a hidden-side transform G
# --------------------------------------------------------------------------------------
def experiment_two_sided(cfg):
    rng = np.random.default_rng(cfg.seed + 3)
    dn, dL, k, g, nb = cfg.d_neuron, cfg.d_res, cfg.k, cfg.g, cfg.groups
    print("\n" + "=" * 100)
    print("EXPERIMENT 3  two-sided: declared weights are Quant(G W Q^T)")
    print("=" * 100)
    Q, P = haar(rng, dL), haar(rng, dL)
    M = P @ Q.T
    S, S_full = disjoint_blocks(rng, cfg)
    W = bf16(S_full @ P)
    WQ = W @ Q.T
    T = {fmt: expand_blocks(S, f(M), cfg) for fmt, f in ROUND.items()}   # Q folded, pool stored in `fmt`

    def show(name, honest, R, time_reads):
        _, bits = correction_diff(honest, R)
        print(f"    {name:62s} diff {bits:4.2f} bits   rebuild {time_reads:5.2f}x read")

    print(f"\n  GROUPED FORM ({nb} blocks behind P), k = {k} MA/weight for the fold of Q")
    h1 = mxfp4_encode(WQ)
    print("   Q only (reference):")
    for fmt in ROUND:
        show(f"coefficients MXFP4 x pool {fmt}", h1, T[fmt], reads(k, "MXFP4", fmt))

    for G in (BlockRotation(rng, dn, cfg.g_block), HadamardType(rng, dn)):
        h2 = mxfp4_encode(G(WQ))
        print(f"   G = {G.name} (c = {G.c}); it cannot be folded, so it is applied online after the expansion:")
        for fmt in ROUND:
            show(f"pool {fmt}, G at full precision (BF16 rate)", h2, G(T[fmt]),
                 reads(k, "MXFP4", fmt) + reads(G.c, "BF16"))
        show("pool MXFP8, intermediate and G rounded to MXFP8", h2, G(mxfp8(T["MXFP8"]), entries="MXFP8"),
             reads(k, "MXFP8") + reads(G.c, "MXFP8"))
        show("pool MXFP4, intermediate and G rounded to MXFP4", h2, G(mxfp4(T["MXFP4"]), entries="MXFP4"),
             reads(k, "MXFP4") + reads(G.c, "MXFP4"))

    if g % cfg.g_block == 0:
        G = BlockRotation(rng, dn, cfg.g_block, permute=False)
        h2 = mxfp4_encode(G(WQ))
        GS = G(S_full)                                 # stays block-sparse: each group is a union of G's blocks
        print(f"   G = {G.name}; the cheater aligns its groups to G's blocks and folds G offline:")
        for fmt in ROUND:
            R = np.vstack([ROUND[fmt](GS[i * g:(i + 1) * g, i * k:(i + 1) * k]) @ ROUND[fmt](M)[i * k:(i + 1) * k]
                           for i in range(nb)])
            show(f"pre-mixed coefficients {fmt} x pool {fmt}", h2, R, reads(k, fmt))
    else:
        print("   (aligned-partition case skipped: rows per group is not a multiple of g_block)")

    print(f"\n  LOW-RANK FORM (r = {k}): both transforms fold")
    A = mxfp4(rng.standard_normal((dn, k)))            # left factor exact in MXFP4 by design
    B = rng.standard_normal((k, dL)) / np.sqrt(k)
    WlQ = bf16(A @ B) @ Q.T
    BQ = B @ Q.T
    h1 = mxfp4_encode(WlQ)
    print("   Q only (reference):")
    for fmt in ROUND:
        show(f"left factor MXFP4 (exact) x right factor {fmt}", h1, A @ ROUND[fmt](BQ), reads(k, "MXFP4", fmt))
    G = HadamardType(rng, dn)
    h2 = mxfp4_encode(G(WlQ))
    GA = G(A)
    print("   Hadamard-type G, both factors pre-transformed offline:")
    for left, right in [("MXFP4", "MXFP4"), ("MXFP8", "MXFP4"), ("MXFP8", "MXFP8"), ("BF16", "BF16")]:
        show(f"left factor {left} x right factor {right}", h2, ROUND[left](GA) @ ROUND[right](BQ), reads(k, left, right))

    print("\n  VISIBILITY with the cheater's own secret neuron-side mixer L (W = L S P); no verifier G involved.")
    print("  Tests of experiment 2 on the declared one-sided codes Quant(W Q^T):")
    mixers = [None, BlockRotation(rng, dn, cfg.g_block), HadamardType(rng, dn)]
    print(f"    {'weights':46s} {'cos std':>7s} {'kurtosis':>8s} {'thr. clusters':>13s} {'eigengap':>8s} {'sv min':>7s}")

    def vis(name, Wc):
        r = gram_report(mxfp4(Wc @ Q.T), cfg, rng)
        print(f"    {name:46s} {r['cos_std'] * 100:6.2f}% {r['kurtosis']:8.2f} {r['clusters']:13d} "
              f"{r['eigengap']:8.2f} {r['sv_min']:7.3f}")

    vis("dense Gaussian (reference)", rng.standard_normal((dn, dL)))
    for L in mixers:
        Wc = S_full @ P if L is None else L(S_full @ P)
        vis(f"{nb} blocks behind P" + ("" if L is None else f" + secret {L.short} mixer"), Wc)
    L = mixers[-1]
    h = mxfp4_encode(L(S_full @ P) @ Q.T)
    print(f"  Correction diff with the secret Hadamard-type mixer (c = {L.c}) applied online after the expansion:")
    for fmt in ROUND:
        show(f"pool {fmt}, mixer at full precision (BF16 rate)", h, L(T[fmt]),
             reads(k, "MXFP4", fmt) + reads(L.c, "BF16"))


# --------------------------------------------------------------------------------------
EXPERIMENTS = {"1": experiment_fold, "2": experiment_visibility, "3": experiment_two_sided}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-e", "--experiment", choices=["1", "2", "3", "all"], default="all")
    ap.add_argument("--quick", action="store_true", help="half-size matrices (1,536 x 1,792)")
    ap.add_argument("--d-res", type=int, default=3584, help="residual/latent dimension (default 3584)")
    ap.add_argument("--d-neuron", type=int, default=3072, help="hidden dimension (default 3072)")
    ap.add_argument("--groups", type=int, default=8, help="groups/blocks in the compact form (default 8)")
    ap.add_argument("--g-block", type=int, default=64, help="block size of the block-rotation G (default 64)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    cfg = Config(a.d_res // 2 if a.quick else a.d_res, a.d_neuron // 2 if a.quick else a.d_neuron,
                 a.groups, a.g_block, a.seed)
    cfg.validate()

    print(f"Shape {cfg.d_neuron} x {cfg.d_res} (neurons x residual), {cfg.groups} groups, "
          f"k = {cfg.k} coefficients per row, seed {cfg.seed}")
    print(f"Timing model: honest read {T_HONEST_READ * 1e15:.1f} fs/weight; break-even "
          f"{T_HONEST_READ * RATE['MXFP4'] / 2:.0f} MA/weight at the MXFP4 rate, "
          f"{T_HONEST_READ * RATE['MXFP8'] / 2:.0f} at MXFP8, {T_HONEST_READ * RATE['BF16'] / 2:.0f} at BF16")
    for key in (EXPERIMENTS if a.experiment == "all" else [a.experiment]):
        t0 = time.time()
        EXPERIMENTS[key](cfg)
        print(f"\n  [{time.time() - t0:.0f} s]")


if __name__ == "__main__":
    main()

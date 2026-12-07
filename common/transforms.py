"""Orthogonal and Hadamard matrices used by the transforms (float64, on the GPU, row-major contiguous).

Shared by honest_cost/quality_neuron_side, honest_cost/transform_overhead (re-exported from hidden_kernels/common.py) and
memory_challenges/declared_table. The bodies are unchanged from the code that produced the published rows.
"""
import math

import torch

DEV = "cuda"


def haar(m, seed):
    # Haar-random orthogonal m x m, float64 on the GPU, row-major contiguous
    g = torch.Generator().manual_seed(seed)
    Q, R = torch.linalg.qr(torch.randn(m, m, generator=g, dtype=torch.float64))
    return (Q * torch.sign(torch.diagonal(R))).to(DEV).contiguous()


def sylvester(m):
    # normalised Sylvester Hadamard matrix, m a power of two, float64
    H = torch.ones(1, 1, dtype=torch.float64)
    while H.shape[0] < m: H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    assert H.shape[0] == m, "m must be a power of two"
    return (H / math.sqrt(m)).to(DEV).contiguous()


def paley1(q):
    # normalised Paley type I Hadamard matrix of order q + 1 (q prime, q = 3 mod 4), float64
    assert q % 4 == 3 and all(q % p for p in range(2, int(q ** 0.5) + 1))
    res = {(i * i) % q for i in range(1, q)}
    chi = lambda a: 0 if a % q == 0 else (1 if a % q in res else -1)
    Qm = torch.tensor([[chi(j - i) for j in range(q)] for i in range(q)], dtype=torch.float64)
    S = torch.zeros(q + 1, q + 1, dtype=torch.float64); S[0, 1:] = 1; S[1:, 0] = -1; S[1:, 1:] = Qm
    H = S + torch.eye(q + 1, dtype=torch.float64)
    assert torch.allclose(H @ H.T, (q + 1) * torch.eye(q + 1, dtype=torch.float64))
    return (H / math.sqrt(q + 1)).to(DEV).contiguous()


def conference_50():
    # symmetric conference matrix S of order 50 (zero diagonal, +-1 elsewhere, S S^T = 49 I) from the quadratic character
    # of GF(49) = GF(7)[i]/(i^2 + 1); float64 on the CPU
    p = 7
    els = [(a, b) for b in range(p) for a in range(p)]
    sq = {((a * a - b * b) % p, (2 * a * b) % p) for (a, b) in els if (a, b) != (0, 0)}
    chi = lambda e: 0 if e == (0, 0) else (1 if e in sq else -1)
    q = p * p
    Q = torch.tensor([[chi(((x[0] - y[0]) % p, (x[1] - y[1]) % p)) for y in els] for x in els], dtype=torch.float64)
    S = torch.zeros(q + 1, q + 1, dtype=torch.float64); S[0, 1:] = 1; S[1:, 0] = 1; S[1:, 1:] = Q
    if not (torch.equal(S, S.T) and torch.equal(S @ S.T, q * torch.eye(q + 1, dtype=torch.float64))):
        raise RuntimeError("conference matrix construction failed")
    return S


def paley2_49():
    # normalised Paley type II Hadamard matrix of order 100: H = S (x) P + I (x) R, P = [[1,1],[1,-1]], R = [[1,-1],[-1,-1]]
    # (applied as: x[2p + r] -> X_r[p], U = X_0 + X_1, V = X_0 - X_1: y[2q] = (S U)[q] + V[q], y[2q + 1] = (S V)[q] - U[q])
    S = conference_50()
    P = torch.tensor([[1., 1.], [1., -1.]], dtype=torch.float64); R = torch.tensor([[1., -1.], [-1., -1.]], dtype=torch.float64)
    H = torch.kron(S, P) + torch.kron(torch.eye(50, dtype=torch.float64), R)
    if not torch.equal(H @ H.T, 100 * torch.eye(100, dtype=torch.float64)):
        raise RuntimeError("H100 is not Hadamard")
    return (H / 10).to(DEV).contiguous()

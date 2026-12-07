# Follow-up 4 ("task 4") CPU experiment (was results/cr_chain/task4_exp.py; python memory_challenges/lane_chain/
# digest_strength.py): probability that a structured data difference leaves the lane digest unchanged, over fresh
# keys, for (a) the u32 x u32 mod 2^64 digest (4 rows, one shared odd Horner multiplier M) and (b) the u8 x s8 IMMA
# digest (s32 mod 2^32, 8 output columns, one shared odd Horner multiplier Mt, odd row weights R).
# Error E(d, delta): the same data position gets +delta at step s and -delta at step s + d (a pair that cancels in any
# plain sum). Single-position errors are also tried. Exact closed forms are checked against Monte Carlo.
import numpy as np, math
rng = np.random.default_rng(20261205)
def v2(x, w):                       # 2-adic valuation of x mod 2^w (w if x == 0), vectorised, x uint64
    x = x & np.uint64((1 << w) - 1) if w < 64 else x
    out = np.full(x.shape, w, np.int64); nz = x != 0
    xx = x[nz]; low = xx & (~xx + np.uint64(1))
    out[nz] = np.log2(low.astype(np.float64)).astype(np.int64)
    return out
def powmod(M, d, w):                # M^d mod 2^w, M uint64 array
    mask = np.uint64((1 << w) - 1) if w < 64 else np.uint64(0xFFFFFFFFFFFFFFFF)
    r = np.ones_like(M); b = M.copy()
    while d:
        if d & 1: r = (r * b) & mask
        b = (b * b) & mask; d >>= 1
    return r
N = 1 << 22
res = {}
with np.errstate(over="ignore"):
    # (b): zero iff for all 8 columns n: K_n * delta * (Mt^d - 1) == 0 mod 2^32 (R odd, Mt odd, other Mt powers odd)
    for delta in (1, 3, 64, 128, 255):
        for d in (1, 2, 16, 256, 512, 1024):
            Mt = (rng.integers(0, 2 ** 32, N, dtype=np.uint64) | np.uint64(1))
            K = rng.integers(-128, 128, (8, N)).astype(np.int64)
            f = (powmod(Mt, d, 32) - np.uint64(1)) & np.uint64(0xFFFFFFFF)
            prod = ((K.astype(np.uint64) * np.uint64(delta)) & np.uint64(0xFFFFFFFF)) * f[None, :] & np.uint64(0xFFFFFFFF)
            hits = int(np.all(prod == 0, axis=0).sum())
            res[("b", delta, d)] = hits / N
    # (b) single position: zero iff all 8 K_n * delta == 0 mod 2^32 -> all K_n == 0: 2^-64 exactly
    # (a): zero iff for all 4 rows r: K_r * delta * (M^d - 1) == 0 mod 2^64; M odd 64-bit, K_r u32
    for delta in (1, 1 << 16, 1 << 31):
        for d in (1, 2, 16, 256, 1024):
            M = (rng.integers(0, 2 ** 63, N, dtype=np.uint64) * np.uint64(2) | np.uint64(1))
            f = powmod(M, d, 64) - np.uint64(1)
            K = rng.integers(0, 2 ** 32, (4, N), dtype=np.uint64)
            prod = (K * np.uint64(delta)) * f[None, :]
            res[("a", delta, d)] = int(np.all(prod == 0, axis=0).sum()) / N
# exact: v2(M^d - 1) for odd M: d odd -> v2(M-1) (P(=a) = 2^-a, a >= 1); d = 2^j * odd, j >= 1 -> v2(M^2-1) + j - 1,
# P(v2(M^2-1) = c) = 2^-(c-2) for c >= 3. Column/row condition: v2(K) + v2(delta) + v2(M^d - 1) >= w.
def p_v2K_ge(t, bits, signed8=False):
    if t <= 0: return 1.0
    if signed8:                     # K uniform in [-128, 127]: v2 >= t  <=> K multiple of 2^t (K = 0 counts)
        return min(1.0, (256 >> t) / 256) if t <= 8 else 1 / 256
    return 2.0 ** -t if t < bits else 2.0 ** -bits
def exact(kind, delta, d):
    w, cols, bits, s8 = (32, 8, 8, True) if kind == "b" else (64, 4, 32, False)
    j = (d & -d).bit_length() - 1
    tot = 0.0
    for c in range(1, w + 40):
        if j == 0: pc = 2.0 ** -c
        else: pc = 2.0 ** -(c - 2) if c >= 3 else 0.0
        a = c + (j - 1 if j >= 1 else 0)
        need = w - int(math.log2(delta & -delta)) - min(a, w)
        tot += pc * p_v2K_ge(need, bits, s8) ** cols
    return tot
print(f"{'kind':4s} {'delta':>10s} {'d':>5s}  {'MC (2^22 keys)':>16s}  {'exact':>12s}  log2(exact)")
for (kind, delta, d), p in res.items():
    e = exact(kind, delta, d)
    print(f"{kind:4s} {delta:>10d} {d:>5d}  {p:16.3e}  {e:12.3e}  {math.log2(e) if e > 0 else -999:7.1f}")

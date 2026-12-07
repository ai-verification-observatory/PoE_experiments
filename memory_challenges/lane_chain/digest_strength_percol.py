# Follow-up 4 ("task 4"): the exact worst-case probabilities of digest_strength.py with one independent odd Horner
# multiplier per output column (b) or row (a) (was results/cr_chain/task4_exact_percol.py; CPU only, instant).
import math
def p_v2K_ge(t, bits, s8):
    if t <= 0: return 1.0
    if s8: return (256 >> t) / 256 if t <= 8 else 1 / 256
    return 2.0 ** -t if t < bits else 2.0 ** -bits
def per_col(kind, delta, d):
    w, bits, s8 = (32, 8, True) if kind == "b" else (64, 32, False)
    j = (d & -d).bit_length() - 1; tot = 0.0
    for c in range(1, w + 40):
        pc = 2.0 ** -c if j == 0 else (2.0 ** -(c - 2) if c >= 3 else 0.0)
        a = c + (j - 1 if j >= 1 else 0)
        need = w - int(math.log2(delta & -delta)) - min(a, w)
        tot += pc * p_v2K_ge(need, bits, s8)
    return tot
for kind, cols, deltas in (("b", 8, (1, 64, 128)), ("a", 4, (1, 1 << 16, 1 << 31))):
    for delta in deltas:
        for d in (1, 1024):
            p = per_col(kind, delta, d)
            print(kind, delta, d, "independent multiplier per output:", f"{p ** cols:.3e} (log2 {math.log2(p ** cols):.1f})")

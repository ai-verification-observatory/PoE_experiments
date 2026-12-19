# Practical, randomly accessible storage of the correction diff (diff_mxfp4.py), from its saved joint histograms; CPU
# only. diff_mxfp4.py reports the entropy given the attacker's values: the attacker's best case (an entropy decoder that
# keeps pace with the rebuild). Here three simple formats a GPU decodes chunk by chunk, each with the per-chunk offsets
# that finding a chunk needs, in bits per weight:
#   A  a 2-bit symbol per weight (0, +1, -1, escape) + an escape list
#   B  a 1-bit "differs" flag per weight + a sign bit per flagged weight + an escape list for |Δ| >= 2
#   C  one bit ("the other neighbour") only for the weights whose rebuilt value lies in cells where that pays off; the
#      decoder finds them from its own rebuild, so no positions are stored; everything else that differs is an escape
# Every format also stores a 2-bit scale symbol per 32-block (0, +1, -1, escape). An escape is the position in its chunk
# plus the replacement (4-bit code, 8-bit scale exponent). Variable-length streams get a two-level index: a 32-bit
# offset per superblock of 4096 weights and a 13-bit offset per chunk of G weights (G = 64: one 32-byte sector of codes,
# for random access; G = 4096: tiles decoded in sequence, as an inference-time rebuild streams through the weights).
# Usage (CPU; needs the histograms from the release asset): python transforms/cheater_overhead/storage/diff_formats.py [model, default Qwen3-8B]
import sys, math, torch
from diff_mxfp4 import OUT_DIR, TBINS, DMAX, SMAX

SUPER, REL, ABS = 4096, 13, 32
CHUNKS = (64, 256, 4096)

def index_bits(G, streams):
    return streams * ((REL / G if G < SUPER else 0) + ABS / SUPER)

def boundary_cells(C, G):
    # format C's table: the cells (E2M1 interval x position, diff_mxfp4.cells) whose weights get a bit, and that bit's
    # correction, the neighbour RTN did not pick (+1 below the interval's midpoint, -1 above it and when saturated). A
    # cell is in when the bit saves more than it costs: P(that correction | cell) x escape size > 1 bit
    cell = torch.arange(C.shape[0]); k, t = cell // TBINS, cell % TBINS
    d = torch.where((t < TBINS // 2) & (k < 7), 1, -1)
    return C.double()[cell, DMAX + d] * (math.log2(G) + 4) > C.double().sum(1), d

def costs(S, C, G):
    S, C = S.double(), C.double(); n, nb = C.sum().item(), S.sum().item()
    esc_c, esc_s = math.log2(G) + 4, math.log2(G // 32) + 8                  # position in chunk + replacement
    nz = n - C[:, DMAX].sum().item()
    big = (C[:, :DMAX - 1].sum() + C[:, DMAX + 2:].sum()).item()             # |Δc| >= 2
    s_big = (S[:, :SMAX - 1].sum() + S[:, SMAX + 2:].sum()).item()           # |Δs| >= 2
    scale = (2 * nb + esc_s * s_big) / n
    A = 2 + esc_c * big / n + scale + index_bits(G, 1)
    B = 1 + nz / n + esc_c * big / n + scale + index_bits(G, 2)
    U, d = boundary_cells(C, G); cov, cnt = C[torch.arange(C.shape[0]), DMAX + d], C.sum(1)
    Cf = (cnt[U].sum().item() + esc_c * (nz - cov[U].sum().item())) / n + scale + index_bits(G, 2)
    return dict(A=A, B=B, C=Cf, p_code=nz / n, p_big=big / n)

def entropy_bits(S, C):
    ent = lambda X: -(X * torch.log2((X / X.sum(-1, keepdim=True).clamp_min(1)).where(X > 0, torch.ones_like(X)))).sum().item()
    return (ent(S.double()) + ent(C.double())) / C.sum().item()

if __name__ == "__main__":
    model = sys.argv[1] if len(sys.argv) > 1 else "Qwen3-8B"
    H = torch.load(f"{OUT_DIR}/hist/{model}.pt")
    print(f"{model}, MLP weights: bits per weight (MXFP4 = 4.25); formats A/B/C include their random-access index")
    print(f"{'honest':7s}{'attacker':14s}{'p_code':>8s}{'|Δ|>=2':>8s}{'entropy':>9s}"
          + "".join(f"{f'{f} G={G}':>10s}" for G in CHUNKS for f in 'ABC') + "".join(f"{f'best G={G}':>15s}" for G in CHUNKS))
    for h in ("gptq", "rtn"):
        for a in ("bf16", "fp8", "mxfp8", "mxfp4w_bf16", "mxfp4w_mxfp8", "mxfp4"):
            S, C, _ = H[(h, a, "mlp")]
            r = {G: costs(S, C, G) for G in CHUNKS}; best = {G: min("ABC", key=lambda f: r[G][f]) for G in CHUNKS}
            print(f"{h:7s}{a:14s}{r[64]['p_code']:8.3f}{r[64]['p_big']:8.3f}{entropy_bits(S, C):9.3f}"
                  + "".join(f"{r[G][f]:10.3f}" for G in CHUNKS for f in "ABC") + "".join(f"{r[G][best[G]]:11.3f} ({best[G]})" for G in CHUNKS))

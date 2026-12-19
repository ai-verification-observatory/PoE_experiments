#!/usr/bin/env python3
# The first cost model of this question, written in an earlier discussion (by an AI assistant) and kept unchanged
# apart from this header. hard_limits.py, the hard-limit model of the exercise, re-implements its formulas as "pasted".
"""
Updated attacker cost model for weight transforms in memory accounting: a cheating prover
that folds the residual rotation Q into a linear compact form (W = S M, M = P Q^T) and
rebuilds the declared codes every forward pass.

Per weight of one matrix, with m tokens through that matrix per forward pass:

  honest   T_h = max( b/BW ,                      2m/P_h + 2cm/(d_res P_t) )
  cheater  T_c = max( [(1-f) b + f (e + a)]/BW ,  2m/P_h + 2cm/(d_res P_t) + 2f(k + c)/P_r )
  overhead     = T_c / T_h

  b      bytes per declared weight              e   correction bytes per compacted weight
  a      compact-form bytes per weight          f   fraction of weights held in compact form
  k      coefficients per row of the compact form (multiply-adds per weight to expand it)
  c      multiply-adds per element of the neuron-side transform G (0 = residual rotation only)
  BW     HBM bandwidth                          P_h honest GEMM rate (FLOP/s)
  P_t    rate of the honest prover's online G   P_r cheater's rebuild rate (FLOP/s)
  d_res  width of the rotated (residual or latent) space

Changes against the doc's section 6.1 model: the residual rotation costs k per weight instead
of d_L (it is folded into the compact form offline), G adds c per weight for the cheater and
2cm/(d_res P_t) for both provers (as in section 6.2), and the compact form's bytes a are counted.
Memory and compute overlap (the max), which is the cheater's best case: a fused kernel rebuilds
on tensor cores that a bandwidth-bound honest pass leaves idle.

Bounds printed by --bounds (break-even B = P_r b / (2 BW), rebuild cost in honest reads r = (k+c)/B,
bytes saved per compacted weight s = 1 - (e+a)/b, memory saved = f s - fixed overhead):
  decode, no slowdown          f <= min(1, 1/r)
  decode, whole model          overhead = max(1 - s, r)
  bulk challenge, slack mu     f <= min(1, (1+mu)/r)          rebuild overlaps the honest read
  rounds / chain, slack S      f <= S * rate / N              rebuild must finish before the first read
                               rate = min( P_r / (2(k+c)) , BW / (b + e + a) ) weights per second

Usage
  python3 folded_cost_model.py                 # plots for both presets into ./plots
  python3 folded_cost_model.py --bounds        # also print the bounds quoted in the discussion
  python3 folded_cost_model.py --rebuild fp8   # doc preset with an FP8 rebuild and a 0.8-bit diff
Requires numpy and matplotlib.
"""
import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter

# ---------------------------------------------------------------------------------------------
# Presets
# ---------------------------------------------------------------------------------------------
DOC = dict(                      # Kimi K3 routed expert on GB300 NVL72 rates (doc, section 6)
    name="Kimi K3 routed expert, GB300 NVL72 rates",
    b=0.53,                      # MXFP4, 4.25 bits
    BW=8e12,
    P_h=5e15,                    # dense FP8 (W4A8 honest GEMM)
    P_t=2.5e15,                  # dense BF16 (honest online G)
    P_r=15e15,                   # dense FP4 rebuild (doc's practical case)
    e=2.4 / 8,                   # 2.4-bit correction diff (doc's practical format)
    d_res=3584,                  # latent width
    k=8,
    experts=(16, 896),           # tokens per expert m = N * 16 / 896
    x_max=2 ** 20,
    rebuild_label="FP4 rebuild + 2.4-bit diff",
    transforms=[("residual rotation only", 0), ("Hadamard 12·16·16", 44), ("Kronecker 48 × 64", 112)],
)
DOC_FP8 = dict(DOC, P_r=5e15, e=0.8 / 8, rebuild_label="FP8 rebuild + 0.8-bit diff")

EXERCISE = dict(                 # red-team exercise: dense MLP 5,120 x 25,600, FP8 codes, H100
    name="Red-team exercise MLP (5,120 × 25,600), H100 measured rates",
    b=1.0,                       # FP8 codes
    BW=3.088e12,                 # measured
    P_h=1408e12,                 # FP8 GEMM, assumed 2x the measured BF16 rate
    P_t=704e12,                  # measured BF16 (352 T multiply-adds/s)
    P_r=704e12,                  # rebuild at BF16 (an FP8 rebuild gets 53% of codes wrong)
    e=2.744 / 8,                 # corrections measured in job 6105
    d_res=5120,
    k=8,
    experts=None,                # dense: m = N
    x_max=2 ** 16,
    rebuild_label="BF16 rebuild + 2.744-bit diff",
    transforms=[("Hadamard 100·16·16", 132), ("Kronecker 160 × 160", 320)],
    N_codes=50.33e9,             # model size in codes
    token_bytes=52.4e6,          # 50 MiB index/sign tokens
)

FRACTIONS = [0.02, 0.10, 0.30, 1.00]
COLORS = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]          # ordinal blue ramp, validated
DASHES = [(0, (1, 1.6)), (0, (5, 2.5)), (0, (6, 2, 1.5, 2)), "solid"]
INK, MUTED, GRID = "#2b2b29", "#6b6a66", "#e4e3df"


def compact_bytes(p):
    """Index/sign tokens of the compact form: 2 B per non-zero, shared along d_res."""
    return 2.0 * p["k"] / p["d_res"]


def tokens_per_matrix(N, p):
    return N if p["experts"] is None else N * p["experts"][0] / p["experts"][1]


def honest_time(m, p, c):
    return np.maximum(p["b"] / p["BW"], 2 * m / p["P_h"] + 2 * c * m / (p["d_res"] * p["P_t"]))


def cheater_time(m, f, p, c):
    a = compact_bytes(p)
    mem = ((1 - f) * p["b"] + f * (p["e"] + a)) / p["BW"]
    comp = 2 * m / p["P_h"] + 2 * c * m / (p["d_res"] * p["P_t"]) + 2 * f * (p["k"] + c) / p["P_r"]
    return np.maximum(mem, comp)


def overhead(N, f, p, c):
    m = tokens_per_matrix(N, p)
    return cheater_time(m, f, p, c) / honest_time(m, p, c)


def ridge_tokens(p, c):
    m = (p["b"] / p["BW"]) / (2 / p["P_h"] + 2 * c / (p["d_res"] * p["P_t"]))
    return m if p["experts"] is None else m * p["experts"][1] / p["experts"][0]


# ---------------------------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------------------------
def pow2_label(v):
    if v < 1:
        return f"1/{int(round(1 / v))}"
    if v >= 2 ** 20:
        return f"{int(v / 2 ** 20)}M"
    if v >= 1024:
        return f"{int(v / 1024)}k"
    return f"{int(v)}"


def ratio_label(v, _=None):
    return f"{v:g}×"


def y_axis(peak):
    top = next(t for t in (1.5, 2, 3, 4, 6, 8, 12, 16) if t >= peak * 1.15)
    ticks = [0.5, 0.6, 0.7, 0.8, 0.9, 1, 1.25, 1.5, 2] if top <= 2 else [0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8, 12, 16]
    return (0.5, top), [t for t in ticks if t <= top]


def plot(p, label, c, path):
    N = np.logspace(0, np.log2(p["x_max"]), 1200, base=2)
    y_lim, y_ticks = y_axis(max(overhead(N, f, p, c).max() for f in FRACTIONS))
    fig, ax = plt.subplots(figsize=(6.6, 4.3), dpi=200)
    fig.subplots_adjust(left=0.12, right=0.97, top=0.78 if p["experts"] else 0.84, bottom=0.27)

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(p["experts"] is not None and spine == "top")
    for spine in ax.spines.values():
        spine.set_color(GRID)
        spine.set_linewidth(0.8)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlim(1, p["x_max"])
    ax.set_ylim(*y_lim)
    xt = [4 ** (2 * i) for i in range(11) if 4 ** (2 * i) <= p["x_max"]]
    ax.xaxis.set_major_locator(FixedLocator(xt))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: pow2_label(v)))
    ax.yaxis.set_major_locator(FixedLocator(y_ticks))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(ratio_label))
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    ax.axhline(1.0, color="#b5b4af", linewidth=1.0, zorder=1)

    r = ridge_tokens(p, c)
    ax.axvline(r, color="#9a9994", linewidth=0.8, zorder=1)
    ax.text(r * 1.25, y_lim[0] * 1.03, f"ridge ≈ {r:,.0f} tokens", fontsize=7.5, color=MUTED, va="bottom")
    ax.text(1.35, y_lim[1] / 1.07, "memory-bound (decode)", fontsize=7.5, color=MUTED, va="top")
    if r * 40 < p["x_max"]:
        ax.text(p["x_max"] / 1.35, y_lim[1] / 1.07, "compute-bound (prefill)", fontsize=7.5,
                color=MUTED, va="top", ha="right")

    for f, col, ls in zip(FRACTIONS, COLORS, DASHES):
        ax.plot(N, overhead(N, f, p, c), color=col, linestyle=ls, linewidth=1.8,
                label=f"{f:.0%} of weights in compact form", zorder=3)

    ax.set_xlabel("Tokens per forward pass (whole batch)", fontsize=8.5, color=INK)
    ax.set_ylabel("Cheater time ÷ honest time", fontsize=8.5, color=INK)

    if p["experts"]:
        top = ax.secondary_xaxis("top", functions=(lambda x: x * p["experts"][0] / p["experts"][1],
                                                   lambda x: x * p["experts"][1] / p["experts"][0]))
        tt = [v for v in [1 / 16, 1, 16, 256, 4096, 16384] if v * p["experts"][1] / p["experts"][0] <= p["x_max"]]
        top.xaxis.set_major_locator(FixedLocator(tt))
        top.xaxis.set_minor_locator(NullLocator())
        top.xaxis.set_major_formatter(FuncFormatter(lambda v, _: pow2_label(v)))
        top.tick_params(colors=MUTED, labelsize=8, length=0)
        top.set_xlabel(f"Tokens per expert (expected; {p['experts'][0]} of {p['experts'][1]} experts per token)",
                       fontsize=8, color=INK)
        top.spines["top"].set_color(GRID)

    rebuild = f"k + c = {p['k']} + {c} multiply-adds per weight"
    fig.suptitle(f"{p['name']}\nCheater folds Q into an {p['k']}-sparse compact form, {label}; {rebuild}\n"
                 f"{p['rebuild_label']}; memory and compute overlap", fontsize=8.5, color=INK, y=0.985)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False, fontsize=7.5,
              handlelength=3.2, labelcolor=INK)
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# Bounds quoted in the discussion (exercise preset)
# ---------------------------------------------------------------------------------------------
def bounds(p):
    a = compact_bytes(p)
    s = 1 - (p["e"] + a) / p["b"]
    fixed = p["token_bytes"] / (p["N_codes"] * p["b"])
    B = p["P_r"] * p["b"] / (2 * p["BW"])
    print(f"\nBounds, {p['name']}")
    print(f"  break-even B = {B:.0f} multiply-adds per weight; bytes saved per compacted weight s = {s:.3f}; "
          f"fixed token overhead {fixed * 100:.2f}% of the model")
    saved = lambda f: max(f * s - fixed, 0) * 100
    for label, c in p["transforms"]:
        r = (p["k"] + c) / B
        rate = min(p["P_r"] / (2 * (p["k"] + c)), p["BW"] / (p["b"] + p["e"] + a))
        print(f"  {label} (c = {c}): rebuild r = {r:.2f} honest reads per weight")
        f = min(1, 1 / r)
        row = lambda name, f, d=1: print(f"    {name:32s} f = {f * 100:6.{d}f}%   saved {saved(f):6.{d}f}%")
        print(f"    {'decode, whole model compacted':32s} overhead {max(1 - s, r):.2f}x")
        row("decode, no slowdown", f)
        for mu in (0.25, 0.50):
            row(f"bulk, slack {mu:.0%}", min(1, (1 + mu) / r))
        for name, slacks in (("single round", (119e-6, 237e-6)), ("34-round chain", (3.79e-3, 7.58e-3))):
            for mu, S in zip((0.25, 0.50), slacks):
                row(f"{name}, slack {mu:.0%}", min(1, S * rate / p["N_codes"]), 2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="plots")
    ap.add_argument("--rebuild", choices=["fp4", "fp8"], default="fp4", help="doc preset's rebuild precision")
    ap.add_argument("--bounds", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    doc = DOC if a.rebuild == "fp4" else DOC_FP8
    for label, c in doc["transforms"]:
        slug = label.split()[0].lower()
        plot(doc, label, c, os.path.join(a.out, f"doc_{a.rebuild}_{slug}_c{c}.png"))
    for label, c in EXERCISE["transforms"]:
        slug = label.split()[0].lower()
        plot(EXERCISE, label, c, os.path.join(a.out, f"exercise_{slug}_c{c}.png"))
    if a.bounds:
        bounds(EXERCISE)
    print(f"plots written to {os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()

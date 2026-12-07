# The figure style shared by the analysis notebooks: colours, axes, grouped bars with value labels, one legend on top of
# all panels, 150 dpi. Figures are written to figures/ in the working directory (each notebook runs in its study folder),
# or to FIG_DIR if a notebook sets it.
import os
import numpy as np
import matplotlib.pyplot as plt

FIG_DIR = None                                                       # None: <current working directory>/figures
BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984"   # categorical slots 1-3; grey for reference lines
MUTED = "#52514e"                                                    # annotations, individual draws
DIVIDER = "#d6d5d0"                                                  # vertical separators between bar groups

def style(ax):
    ax.yaxis.grid(True, color="#ebeae6", lw=1); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)

def grid(n, cols, w=4.2, h=3.6, sharey=False):
    # n panels in rows of `cols`; unused panels are switched off
    nrows = -(-n // cols)
    fig, axes = plt.subplots(nrows, cols, figsize=(w * cols, h * nrows), squeeze=False, sharey=sharey)
    for ax in axes.flat[n:]: ax.axis("off")
    return fig, axes

def panel(ax, groups, series, labels=True, width=None, fmt="{:.3g}", marks=None, mark_label="theoretical minimum"):
    # grouped bars: groups = [(x label, [value per series])], series = [(colour, legend label)]; missing values (nan)
    # leave no gap, the bars present in a group are centred; labels: the value on top of each bar, formatted with fmt;
    # marks (optional, same shape as the values): a short dark tick across each bar at that value, e.g. a theoretical
    # minimum, with legend label mark_label
    w = width or 0.76 / len(series)
    for x, (_, vals) in enumerate(groups):
        present = [(j, v) for j, v in enumerate(vals) if np.isfinite(v)]
        for k, (j, v) in enumerate(present):
            xb = x + (k - (len(present) - 1) / 2) * (w + 0.02)
            ax.bar(xb, v, w, color=series[j][0], label=series[j][1], zorder=3)
            if labels: ax.text(xb, v, fmt.format(v), ha="center", va="bottom", fontsize=7)
            if marks is not None and np.isfinite(marks[x][j]):
                ax.plot([xb - w / 2, xb + w / 2], [marks[x][j]] * 2, color=MUTED, lw=1.8, zorder=4,
                        solid_capstyle="butt", label=mark_label)
    ax.set_xticks(range(len(groups)), [g[0] for g in groups], fontsize=8); ax.margins(y=0.15); style(ax)

def finish(fig, axes, name, ylabel=None, order=None):
    # one y label per row, the legend of all panels on top (in `order`, a list of legend labels, if given; else first
    # appearance), saved to figures/<name> and shown
    if ylabel:
        for row in axes: row[0].set_ylabel(ylabel)
    hl = {}
    for ax in axes.flat:
        for h, l in zip(*ax.get_legend_handles_labels()): hl.setdefault(l, h)
    if order:
        rank = {l: i for i, l in enumerate(order)}
        hl = dict(sorted(hl.items(), key=lambda kv: rank.get(kv[0], len(rank))))
    if hl:
        fig.legend(list(hl.values()), list(hl.keys()), loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=len(hl),
                   fontsize=8, frameon=False)
        plt.tight_layout(rect=(0, 0, 1, 1 - 0.36 / fig.get_figheight()))
    else:
        plt.tight_layout()
    save(fig, name)

def save(fig, name):
    d = FIG_DIR or os.path.join(os.getcwd(), "figures")
    os.makedirs(d, exist_ok=True)
    fig.savefig(os.path.join(d, name), dpi=150); plt.show()

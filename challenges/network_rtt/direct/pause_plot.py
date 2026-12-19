"""Draw the stop interval from relative times and aggregate bins."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = Path(__file__).resolve().parent
src = here / "results" / "pause"
info = json.loads((src / "stop.json").read_text())
a, b = info["begin_ns"] / 1e9, info["end_ns"] / 1e9
width, count = info["bin_ns"] / 1e9, info["n"]
with (src / "bins.csv").open() as stream:
    bins = list(csv.DictReader(stream))[:-1]  # Omit the final partial bin.
centers = [(int(r["bin"]) + 0.5) * width for r in bins]
counts = [int(r["completions"]) for r in bins]
p99 = [int(r["p99_ns"]) / 1000 if r["p99_ns"] else float("nan") for r in bins]
ink = "#172C42"
teal = "#077567"
plt.rcParams.update(
    {
        "text.color": ink,
        "axes.labelcolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#ccd7e0",
        "font.size": 10.5,
    }
)
fig, (ax, bx) = plt.subplots(2, 1, sharex=True, figsize=(9, 4.7))
fig.subplots_adjust(left=0.16, right=0.97, top=0.75, bottom=0.21, hspace=0.22)
fig.text(
    0.075,
    0.916,
    f"{count:,} replies completed with the responder CPU threads stopped",
    weight="bold",
    fontsize=14,
)
fig.text(
    0.075,
    0.85,
    f"Separate processes  ·  Same RoCE adapter  ·  No inference load  ·  {width * 1000:g} ms bins",
    fontsize=10,
    color="#50657A",
)
for plot in [ax, bx]:
    plot.set_axisbelow(True)
    plot.grid(axis="y", color="#dce4ec")
    plot.axvspan(a, b, color="#caefe7", zorder=-1)
    plot.set_xlim(0, len(counts) * width)
    plot.tick_params(axis="y", length=0, pad=7)
ax.plot(centers, counts, color=teal, linewidth=1.5)
ax.set(ylabel="Verified replies\nper 100 ms", ylim=(0, 1770), yticks=[0, 700, 1400])
ax.text(
    (a + b) / 2,
    680,
    f"All {info['threads']} threads\nstopped",
    ha="center",
    va="center",
    weight="bold",
    color=teal,
)
bx.plot(centers, p99, color="#31599a", linewidth=1.5)
bx.set(
    ylabel="Witness p99\n(µs)",
    xlabel="Elapsed time (s)",
    ylim=(0, max(35, max(p99) * 1.12)),
)
fig.text(
    0.075,
    0.04,
    "The shaded interval starts after every thread stopped. Only requests fully inside it count toward the total.",
    fontsize=9.5,
    color="#50657A",
)
fig.savefig(here / "pause.png", dpi=145, metadata={"Software": None})

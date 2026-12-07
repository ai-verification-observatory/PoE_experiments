# Follow-up figure (CPU only, reads saved JSON in results/lane_chain/): (left) follow-ups 1-2, bandwidth against bytes
# in flight at 4 GiB for chain, counter and the prefetching counter (two steps in flight: plotted at 2 x lanes x B x 128);
# (right) task 5, total time / read-only chain against the op width TN at 4 GiB, rule (i), rule (ii) and the op alone.
#   python memory_challenges/lane_chain/plot_followups.py        (was results/cr_chain/plot_followups.py)
import json, os, sys
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "lane_chain")
from common import plotstyle as ps
s3 = json.load(open(f"{HERE}/9091_s3.json"))["points"]
s5 = json.load(open(f"{HERE}/9100_s5.json"))["points"]; s6 = json.load(open(f"{HERE}/9107_s5op.json"))["points"]
fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=150)
col = {"chain": ps.BLUE, "counter": ps.ORANGE, "prefetch": ps.AQUA}
G = 4 * 2 ** 30
for mode in ("chain", "counter", "prefetch"):
    for wps, mk in ((32, "o"), (64, "s")):
        pts = sorted(((2 if mode == "prefetch" else 1) * p["bytes_in_flight"] / 2 ** 20, p["bw_tbps"], p["B"]) for p in s3
                     if p["vol_target"] == G and p["wps"] == wps and p["mode"] == mode)
        ax[0].plot([a for a, b, c in pts], [b for a, b, c in pts], marker=mk, ls="-" if wps == 32 else ":", color=col[mode],
                   ms=7, lw=1.5, label=f"{mode}, {wps} w/SM")
        if mode == "chain":
            for a, b, c in pts: ax[0].annotate(f"B={c}", (a, b), textcoords="offset points", xytext=(4, -12 if wps == 64 else 6),
                                               fontsize=7, color=ps.MUTED)
ax[0].set_xscale("log", base=2); ax[0].set_xticks([2, 4, 8, 16, 32], ["2", "4", "8", "16", "32"])
ax[0].set_xlabel("bytes in flight (MiB; prefetch: two steps)"); ax[0].set_ylabel("TB/s at 4 GiB")
ax[0].set_title("Follow-ups 1-2 (job 9091)", fontsize=10); ax[0].legend(fontsize=7, frameon=False); ps.style(ax[0])
for B, ls in ((16, "-"), (8, "--")):
    for name, c, lab, src in (("top_i", ps.BLUE, "op + hash, rule (i)", s5), ("top_ii", ps.ORANGE, "op + hash, rule (ii)", s5),
                              ("top_op", ps.AQUA, "op only (diagnostic)", s6)):
        pts = sorted((p["tn"], p["x_chain"]) for p in src if p["vol_target"] == G and p["B"] == B and p["variant"].startswith(name)
                     and p["variant"][len(name):].isdigit())
        ax[1].plot([a for a, b in pts], [b for a, b in pts], ls, marker="o", color=c, ms=6, lw=1.5, label=f"{lab}, B={B}")
ax[1].axhline(1.0, color=ps.GREY, lw=1); ax[1].text(8, 1.05, "read-only chain", fontsize=7, color=ps.MUTED)
ax[1].set_xscale("log", base=2); ax[1].set_yscale("log", base=2); ax[1].set_xticks([8, 16, 32, 64], ["8", "16", "32", "64"])
ax[1].set_yticks([1, 2, 4, 8], ["1", "2", "4", "8"])
ax[1].set_xlabel("op width TN (f32 outputs per round per lane / 16)"); ax[1].set_ylabel("time / read-only chain (4 GiB, 32 w/SM)")
ax[1].set_title("Task 5: FP16 tensor op + BLAKE3 per round (jobs 9100, 9107)", fontsize=10)
ax[1].legend(fontsize=7, frameon=False); ps.style(ax[1])
fig.tight_layout(); fig.savefig(f"{HERE}/followups_9091_9100.png"); print("wrote followups_9091_9100.png")

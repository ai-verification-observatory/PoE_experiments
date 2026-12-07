# Replot of volume_sweep's summary (CPU only; was plot_cr_volume.py): sweep 2 against active warps per SM, since the
# per-thread unrolling R added almost no concurrency in this kernel (bandwidth at equal warps barely changes with R), so
# the nominal bytes in flight overstate what is outstanding. Also prints the numbers of README.md's section "Sparse
# 128-B reads: volume per launch and concurrency within a launch" (the printing is new in the public copy).
# Usage: python memory_challenges/read_physics/plot_volume_sweep.py 8965      (writes results/volume_sweep/8965_v2.png)
import os, sys, json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
job = sys.argv[1] if len(sys.argv) > 1 else "8965"
d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "volume_sweep")
s = json.load(open(f"{d}/{job}.json"))
MiB = 2 ** 20
print(f"job {s['job']}: full configuration {s['full_config']}; candidates at 2 GiB (median us): "
      + ", ".join(f"{c} {m:.1f}" for c, m in s["full_candidates"]))
print(f"empty launches (median us): same kernel with S = 1 {s['empty']['S1_same_kernel_us']:.1f}, "
      f"torch _sleep(0) {s['empty'].get('torch_sleep0_us', float('nan')):.1f}")
print("sweep 1, volume per launch: " + "; ".join(
    f"{r['volume_bytes'] / MiB:g} MiB {r['median_us']:.1f} us ({r['eff_tbps']:.3f} TB/s)" for r in s["sweep1"]))
for k, f in s["fit"].items():
    print(f"fit time = a + volume / BW on {k} ({f['points']} points): a = {f['a_us']:.1f} us, BW = {f['bw_tbps']:.2f} TB/s, "
          f"50% of BW at {f['v50_bytes'] / MiB:.0f} MiB, 90% at {f['v90_bytes'] / MiB:.0f} MiB")
print("sweep 2, 2 GiB per launch: config | active warps/SM | units in flight per warp | TB/s")
for r in sorted(s["sweep2"], key=lambda r: (-r["active_warps_per_sm"], r["R"], r["config"])):
    print(f"  {r['config']} | {r['active_warps_per_sm']:g} | {r['units_in_flight_per_warp']} | {r['tbps']:.3f}")
by = {}
for r in s["sweep2"]:
    by.setdefault(r["active_warps_per_sm"], []).append(r["tbps"])
print("sweep 2 by active warps per SM (range over R and block shapes): " + "; ".join(
    f"{w:g}: {min(v):.3f}-{max(v):.3f}" for w, v in sorted(by.items())))
# Little's law with one warp step outstanding per warp (the reading: R adds nothing because each row's address comes from
# a dependent hash chain): effective bytes in flight = active warps x (32 / T) rows x 128 B; latency = that / bandwidth
print("one warp step in flight: config | effective MB in flight | reads in flight per SM | latency us")
for r in sorted(s["sweep2"], key=lambda r: (-r["active_warps_per_sm"], r["R"], r["config"])):
    eff = r["active_warps"] * (32 // r["T"]) * 128
    print(f"  {r['config']} | {eff / 1e6:.2f} | {eff / 128 / s['gpu']['sms']:.0f} | {eff / (r['tbps'] * 1e6):.2f}")
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
v = np.array([r["volume_bytes"] for r in s["sweep1"]]); bw = np.array([r["eff_tbps"] for r in s["sweep1"]])
f = s["fit"]["all"]; vv = np.logspace(np.log10(v.min()), np.log10(v.max()), 200)
ax[0].plot(v, bw, "o-", label="measured (median of 15 launches)")
ax[0].plot(vv, vv / (f["a_us"] + vv / (f["bw_tbps"] * 1e6)) / 1e6, "--", label=f"fit: a = {f['a_us']:.1f} µs, BW = {f['bw_tbps']:.2f} TB/s")
for frac, key in ((0.5, "v50_bytes"), (0.9, "v90_bytes")):
    ax[0].axvline(f[key], color="grey", lw=0.8, ls=":"); ax[0].text(f[key] * 1.1, 0.15, f"{int(frac * 100)}%: {f[key] / 2**20:.0f} MiB", fontsize=7, color="grey")
ax[0].set_xscale("log", base=2); ax[0].set_xlabel("volume per launch (bytes)"); ax[0].set_ylabel("effective TB/s")
ax[0].set_title("Sweep 1: volume per launch (one launch each)"); ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)
for (T, R), mk in zip(sorted({(r["T"], r["R"]) for r in s["sweep2"]}), "osD^v"):
    pts = sorted((r["active_warps_per_sm"], r["tbps"]) for r in s["sweep2"] if (r["T"], r["R"]) == (T, R))
    ax[1].plot([p[0] for p in pts], [p[1] for p in pts], mk, label=f"{32 // T} rows per warp step, R = {R} per thread")
ax[1].set_xscale("log", base=2); ax[1].set_xlabel("active warps per SM (132 SMs)"); ax[1].set_ylabel("TB/s at 2 GiB per launch")
ax[1].set_title("Sweep 2: concurrency within one launch"); ax[1].legend(fontsize=7); ax[1].grid(alpha=0.3)
fig.tight_layout(); fig.savefig(f"{d}/{job}_v2.png"); print(f"wrote results/volume_sweep/{job}_v2.png")

"""Every number of the README section "H100 NVL update" from the JSON rows (CPU, instant).

  python challenges/lane_chain/report_nvl.py

Rows: results/lane_chain/nvl87_s9.json (the published design, `measure --stage 9`, unchanged code), nvl_slices.json
(`nvl_slices.py sweep`), nvl_lean.json (`nvl_lean.py sweep`). Percentages are of the H100 NVL's advertised 3.9 TB/s.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results", "lane_chain")
PEAK = 3.9e12


def load(name):
    return json.load(open(os.path.join(R, name)))


def pct(vol, us):
    return 100 * vol / (us * 1e-6) / PEAK


def published():
    d = load("nvl87_s9.json")
    print("1. Published design, published harness (`measure --stage 9`, back-to-back launches), region",
          d["region"], "S =", d["S"], "reps =", d["reps"], "all verified:", d["all_verified"])
    print("   B | kernel    | main us | +hash us | % main | % main+hash | x chain (main, main+hash) | regs | local B | power window")
    for p in d["points"]:
        w = p["power"]
        print(f"  {p['B']:2d} | {p['variant']:9s} | {p['median_main_us']:7.1f} | {p['median_total_us']:8.1f} | "
              f"{pct(p['volume_bytes'], p['median_main_us']):5.1f} | {pct(p['volume_bytes'], p['median_total_us']):5.1f} | "
              f"{p['main_x_chain']:.3f}, {p['total_x_chain']:.3f} | {p['regs']} | {p['local_bytes']} | "
              f"{w['power_w_energy']:.0f} W, SM clock median {w['clock_mhz_median']} MHz, software power cap "
              f"{100 * w['frac_sw_power_cap']:.0f}% of samples")


def slices():
    d = load("nvl_slices.json")
    rows = {(r["region"], r["mode"], r["B"], r["G"]): r for r in d["rows"]}
    print(f"\n2. Slices (`nvl_slices.py sweep`): S = {d['S']}, {d['reps']} interleaved repeats, {1000 * d['gap_s']:.0f} ms gaps; "
          f"% of 3.9 TB/s, main kernel / main + hash")
    print("   region    | kernel               | B  | G = 1         | G = 8         | lanes on their own slice's SMs (G = 8)")
    for rn in ("48000MiB", "82.125GiB"):
        for mode in ("chain (read-only)", "challenge (nomix_ii)"):
            for B in (8, 16):
                a, b = rows[(rn, mode, B, 1)], rows[(rn, mode, B, 8)]
                print(f"   {rn:9s} | {mode:20s} | {B:2d} | {a['pct_main']:5.1f} / {a['pct_total']:5.1f} | "
                      f"{b['pct_main']:5.1f} / {b['pct_total']:5.1f} | {100 * b['on_slice_median']:.1f}%")
    cost = [rows[("48000MiB", m, B, 1)]["pct_total"] - rows[("48000MiB", m, B, 8)]["pct_total"]
            for m in ("chain (read-only)", "challenge (nomix_ii)") for B in (8, 16)]
    print(f"   cost of G = 8 at 48,000 MiB (main + hash): {min(cost):.1f} to {max(cost):.1f} percentage points")
    print("   verified (one challenge per configuration, sampled lanes replayed):",
          sorted(set(v for v in d["verified"].values())))


def lean():
    d = load("nvl_lean.json")
    rows = {(r["region"], r["mode"], r["B"]): r for r in d["rows"]}
    print(f"\n3. Shared indices and lean modes (`nvl_lean.py sweep`): S = {d['S']}, {d['reps']} interleaved repeats, "
          f"{1000 * d['gap_s']:.0f} ms gaps; 48,000 MiB with G = 1, 82.125 GiB with G = 8")
    print("   % of 3.9 TB/s, main + hash (main alone):  original -> shared indices -> lean")
    for name, modes in (("read-only chain", (1, 17, 20)), ("challenge", (15, 18, 21))):
        for B in (8, 16):
            cells = []
            for rn in ("48000MiB", "82.125GiB"):
                cells.append(" -> ".join(f"{rows[(rn, m, B)]['pct_total']:.1f} ({rows[(rn, m, B)]['pct_main']:.1f})" for m in modes))
            print(f"   {name:15s} B={B:2d} | 48,000 MiB: {cells[0]} | 82.125 GiB: {cells[1]}")
    print("   ratios (main + hash):")
    for rn in ("48000MiB", "82.125GiB"):
        for B in (8, 16):
            t = {m: rows[(rn, m, B)]["median_total_us"] for m in (1, 15, 20, 21)}
            print(f"   {rn:9s} B={B:2d}: original challenge / original chain {t[15] / t[1]:.3f}; lean challenge / lean chain "
                  f"{t[21] / t[20]:.3f}; lean challenge / original chain {t[21] / t[1]:.3f}")
    print("   spread (min-max of main, us), lean modes:")
    for rn in ("48000MiB", "82.125GiB"):
        for B in (8, 16):
            for m in (20, 21):
                r = rows[(rn, m, B)]
                med = r['median_main_us']
                print(f"   {rn:9s} B={B:2d} mode {m}: median {med:.1f}, {r['min_main_us']:.1f}-{r['max_main_us']:.1f} "
                      f"({100 * (r['min_main_us'] / med - 1):+.1f}% / {100 * (r['max_main_us'] / med - 1):+.1f}%)")
    print("   verified (shared and lean modes bit for bit equal to the original modes for all lanes, sampled lanes replayed):",
          sorted(set(v for v in d["verified"].values())))
    print("\n4. Registers and local memory per thread, modes 1 and 15 (same GPU and toolchain):")
    p = {(q["variant"], q["B"]): q for q in load("nvl87_s9.json")["points"]}
    for B in (8, 16):
        for old, m in (("chain", 1), ("nomix_ii8", 15)):
            r = rows[("48000MiB", m, B)]
            print(f"   B={B:2d} mode {m:2d}: published revision {p[(old, B)]['regs']} registers, {p[(old, B)]['local_bytes']} B local; "
                  f"this revision {r['regs']} registers, {r['local_bytes']} B local")


if __name__ == "__main__":
    published(); slices(); lean()

# cache_hard analysis (CPU only; reads the saved JSON of cache_hard.py measure in results/cache_hard/): tables of time
# relative to Stage 2a, the load time, w per eviction target, and the summary figure; writes report_<jobs>.txt and
# summary_<jobs>.png next to the rows. Kept outside the module's source hash on purpose (was results/cr_table/report.py).
#   python memory_challenges/lane_chain/report_cache_hard.py TAG [TAG ...]      (e.g. 9114_step13 9115_step2)
import os, sys, json
import numpy as np
HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "cache_hard")
GB13, G4 = 1_300_000_000, 4 * 2 ** 30
VN = {GB13: "1.3 GB", G4: "4 GiB"}

def load(tags):
    pts, meta = [], {}
    for t in tags:
        d = json.load(open(f"{HERE}/{t}.json"))
        for p in d["points"]: p["tag"] = t
        pts += d["points"]; meta[t] = dict(job=d["job"], device=d.get("device"), hash=d["cr_table_hash"][:12],
                                           verified=d["all_verified"], err0=d["all_err_zero"], gpu=d["gpu"]["nvidia_smi"],
                                           apps=d["gpu"]["compute_apps"])
    return pts, meta

def w_fit(rows):
    # least squares through the origin: dt = w * (n_ev * tau)
    x = np.array([r[0] for r in rows]); y = np.array([r[1] for r in rows])
    return float((x * y).sum() / (x * x).sum()) if len(rows) else float("nan")

def report(tags):
    pts, meta = load(tags)
    out = []
    P = lambda *a: out.append(" ".join(str(x) for x in a))
    for t, m in meta.items(): P(f"# {t}: job {m['job']}, source {m['hash']}, all verified {m['verified']}, error flags 0 {m['err0']}; GPU {m['gpu']}; apps {m['apps']}; device {m['device']}")
    s1 = [p for p in pts if p.get("group") == "step1"]
    s3 = [p for p in pts if p.get("group") == "step3"]
    s2 = [p for p in pts if str(p.get("group", "")).startswith("step2")]
    res = dict(step1={}, step3={}, step2={}, w={}, decomp={})
    for vol in (GB13, G4):
        b1 = [p for p in s1 if p["vol_target"] == vol]
        if b1:
            base = next(p for p in b1 if p["config"] == "base")
            P(f"\n## Step 1, {VN[vol]} (S = {base['S']}): baseline total {base['median_total_us']:.1f} us (main {base['median_main_us']:.1f}, hash {base['median_hash_us']:.1f})")
            cfg = {q["config"]: q for q in b1}
            for c in ("ctrl_geom", "ctrl_carve64", "ctrl_load64", "ctrl_carve128", "ctrl_load128", "ctrl_carve200", "ctrl_load200"):
                if c not in cfg: continue
                p = cfg[c]
                P(f"  {c:14s}: {p['x_base_total']:.4f} x total ({p['median_total_us']:.1f} us); stamps entry->barrier median {p.get('load_ns_median', 0) / 1e3:.2f} us, max {p.get('load_ns_max', 0) / 1e3:.2f} us; regs {p['regs']} local {p['local_bytes']}")
            if "ctrl_carve200" in cfg:
                g = cfg["ctrl_geom"]["median_total_us"]
                P("  decomposition (us, total time): size | hold shared memory (carve - geom) | load (load - carve) | lookups L=1/2/4/8 dg (sm - load) | ac")
                for size in (64, 128, 200):
                    cv, ld = cfg[f"ctrl_carve{size}"]["median_total_us"], cfg[f"ctrl_load{size}"]["median_total_us"]
                    res["decomp"][(vol, size)] = (cv - g, ld - cv)
                    lk = " ".join(f"{cfg[f'sm{size}_L{L}_dg']['median_total_us'] - ld:+.1f}" for L in (1, 2, 4, 8))
                    la = " ".join(f"{cfg[f'sm{size}_L{L}_ac']['median_total_us'] - ld:+.1f}" for L in (1, 2, 4, 8))
                    P(f"    {size:3d} KiB | {cv - g:+7.1f} | {ld - cv:+6.1f} | {lk} | {la}")
            P("  size  L  | dg x total (main)  | ac x total (main)  | stack dg/ac | load us (median/max, ac)")
            for size in (64, 128, 200):
                for L in (1, 2, 4, 8):
                    d = next(q for q in b1 if q["config"] == f"sm{size}_L{L}_dg"); a = next(q for q in b1 if q["config"] == f"sm{size}_L{L}_ac")
                    res["step1"][(vol, size, L)] = (d["x_base_total"], a["x_base_total"])
                    P(f"  {size:3d}K {L}  | {d['x_base_total']:.4f} ({d['x_base_main']:.4f}) | {a['x_base_total']:.4f} ({a['x_base_main']:.4f}) | {d['local_bytes']}/{a['local_bytes']} | {a.get('load_ns_median', 0) / 1e3:.2f}/{a.get('load_ns_max', 0) / 1e3:.2f}")
        b3 = [p for p in s3 if p["vol_target"] == vol]
        if b3:
            base = next(p for p in b3 if p["config"] == "base")
            tau = base["median_main_us"] / base["blocks"]
            P(f"\n## Step 3, {VN[vol]}: baseline total {base['median_total_us']:.1f} us; tau = {tau * 1e6:.1f} ps per 128-B block (baseline main / blocks)")
            for L in (1, 4):
                for v in ("dg", "ac"):
                    h = next(p for p in b3 if p["config"] == f"sm200_L{L}_{v}")
                    P(f"  L={L} {v}: honest 200 KiB {h['x_base_total']:.4f} x total ({h['median_main_us']:.1f} us main)")
                    for tgt, ev in (("HBM", 1), ("L2", 2)):
                        rows = []
                        line = []
                        for f in (0.05, 0.1, 0.25, 1.0):
                            p = next(q for q in b3 if q["config"] == f"ev{ev}_f{f}_L{L}_{v}")
                            nev = p["lookups"] * p["f_exact"]; dt = p["median_main_us"] - h["median_main_us"]
                            wf = dt / (nev * tau); rows.append((nev * tau, dt))
                            res["step3"][(vol, tgt, v, L, f)] = (p["x_base_total"], p["median_total_us"] / h["median_total_us"], wf)
                            line.append(f"f={f}: {p['x_base_total']:.3f}x base, {p['median_total_us'] / h['median_total_us']:.3f}x honest, w={wf:.3f}")
                        wl = w_fit(rows); res["w"][(vol, tgt, v, L)] = wl
                        P(f"    {tgt:3s}: " + "; ".join(line) + f" | w (fit) = {wl:.3f}")
            for tgt, ev in (("HBM", 1), ("L2", 2)):
                for v in ("dg", "ac"):
                    p = next(q for q in b3 if q["config"] == f"ev{ev}_f1.0_L4_{v}_noload")
                    h = next(q for q in b3 if q["config"] == f"sm200_L4_{v}")
                    full = next(q for q in b3 if q["config"] == f"ev{ev}_f1.0_L4_{v}")
                    P(f"  noload f=1 L=4 {tgt} {v}: {p['x_base_total']:.4f} x base, {p['median_total_us'] / h['median_total_us']:.4f} x honest (with full load: {full['median_total_us'] / h['median_total_us']:.4f})")
        b2 = [p for p in s2 if p["vol_target"] == vol]
        if b2:
            P(f"\n## Step 2, {VN[vol]}: global table (x baseline total of its own group)")
            sizes = sorted({p["size"] for p in b2 if p.get("kind") == "gt"})
            for size in sizes:
                for v in ("dg", "ac"):
                    cells = []
                    for L in (1, 2, 4):
                        for pin in (False, True):
                            p = next(q for q in b2 if q["config"] == f"gt{size}_L{L}_{v}_{'pin' if pin else 'nopin'}")
                            res["step2"][(vol, size, v, L, pin)] = p["x_base_total"]
                            cells.append(f"L={L} {'pin' if pin else 'nopin'} {p['x_base_total']:.3f}")
                    P(f"  {size / 2 ** 20:6.2f} MiB {v}: " + "; ".join(cells))
    txt = "\n".join(out); print(txt)
    open(f"{HERE}/report_{'_'.join(t.split('_')[0] for t in tags)}.txt", "w").write(txt + "\n")
    figure(res, tags)
    return res

def figure(res, tags):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from common import plotstyle as ps
    cols = {64: ps.BLUE, 128: ps.ORANGE, 200: ps.AQUA}
    n = 2 + (1 if res["step3"] else 0) + (1 if res["step2"] else 0)
    fig, ax = plt.subplots(1, n, figsize=(4.6 * n, 4.2), dpi=150)
    k = 0
    for vol, mk in ((GB13, "s"), (G4, "o")):
        for size in (64, 128, 200):
            Ls = [L for L in (1, 2, 4, 8) if (vol, size, L) in res["step1"]]
            if not Ls: continue
            for i, (v, ls) in enumerate((("dg", "--"), ("ac", "-"))):
                ax[k + (0 if vol == G4 else 1)].plot(Ls, [res["step1"][(vol, size, L)][i] for L in Ls], ls, marker=mk, color=cols[size],
                                                     label=f"{size} KiB, {'address chain' if v == 'ac' else 'digest only'}")
    for j, vol in enumerate((G4, GB13)):
        a = ax[k + j]; a.set_xscale("log", base=2); a.set_xticks([1, 2, 4, 8], ["1", "2", "4", "8"]); a.axhline(1, color=ps.GREY, lw=0.8)
        a.set_xlabel("lookups L per 128-B block"); a.set_ylabel("total time / Stage 2a"); a.set_title(f"Step 1, shared-memory table, {VN[vol]}", fontsize=9)
        a.legend(fontsize=6.5, frameon=False, handlelength=3); ps.style(a)
    k += 2
    if res["step3"]:
        a = ax[k]; k += 1
        for (tgt, c) in (("HBM", ps.ORANGE), ("L2", ps.BLUE)):
            for v, ls in (("dg", "--"), ("ac", "-")):
                for L, mk in ((4, "o"), (1, "^")):
                    fs = [f for f in (0.05, 0.1, 0.25, 1.0) if (G4, tgt, v, L, f) in res["step3"]]
                    if fs: a.plot(fs, [res["step3"][(G4, tgt, v, L, f)][1] for f in fs], ls, marker=mk, color=c, ms=4,
                                  label=f"{tgt}, {'addr chain' if v == 'ac' else 'digest'}, L={L} (w={res['w'].get((G4, tgt, v, L), float('nan')):.2f})")
        a.set_xscale("log"); a.set_xlabel("evicted fraction f"); a.set_ylabel("total time / honest (200 KiB, same L)")
        a.set_title("Step 3, eviction penalty, 4 GiB", fontsize=9); a.legend(fontsize=5.5, frameon=False, handlelength=3); a.axhline(1, color=ps.GREY, lw=0.8); ps.style(a)
    if res["step2"]:
        a = ax[k]
        sizes = sorted({key[1] for key in res["step2"]})
        for L, c in ((1, ps.BLUE), (2, ps.ORANGE), (4, ps.AQUA)):
            for pin, ls in ((False, "--"), (True, "-")):
                ys = [res["step2"].get((G4, s, "ac", L, pin)) for s in sizes]
                a.plot([s / 2 ** 20 for s in sizes], ys, ls, marker="o", color=c, ms=4, label=f"L={L}, {'pinned' if pin else 'not pinned'}")
        a.set_xlabel("global table (MiB)"); a.set_ylabel("total time / Stage 2a"); a.axhline(1, color=ps.GREY, lw=0.8)
        a.set_title("Step 2, L2 table, address chain, 4 GiB", fontsize=9); a.legend(fontsize=6, frameon=False, handlelength=3); ps.style(a)
    fig.tight_layout(); path = f"{HERE}/summary_{'_'.join(t.split('_')[0] for t in tags)}.png"; fig.savefig(path); print("wrote", path)

if __name__ == "__main__":
    report(sys.argv[1:])

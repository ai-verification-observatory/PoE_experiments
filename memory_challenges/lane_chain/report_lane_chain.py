# The README's lane-chain tables from the saved rows (CPU only, seconds): reads results/lane_chain/*.json (and, for the
# second-GPU check of follow-up 5, compares the determinism records of jobs 9100 and 9103). Every number in README.md's
# lane-chain tables is printed here or read directly from a row. The cache-hard tables come from report_cache_hard.py.
#   python memory_challenges/lane_chain/report_lane_chain.py
import json, os
import numpy as np

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "lane_chain")
GiB, MiB = 2 ** 30, 2 ** 20
G13, G4 = 1_300_000_000, 4 * GiB
VN = {64 * MiB: "64 MiB", 256 * MiB: "256 MiB", G13: "1.3 GB", G4: "4 GiB"}

def load(tag):
    return json.load(open(os.path.join(RES, f"{tag}.json")))

def pts(tag):
    return load(tag)["points"]

def one(ps, **kw):
    hit = [p for p in ps if all(p.get(k) == v for k, v in kw.items())]
    assert len(hit) == 1, (kw, len(hit))
    return hit[0]

def header(t):
    print(f"\n## {t}")

def shares(ex_list):
    n = sum(e["n"] for e in ex_list); de = sum(e["diff_exact"] for e in ex_list); dr = sum(e["diff_rne"] for e in ex_list)
    lo = [0, 0]                                                      # |exact| < 2^5: exactly representable in FP32
    for e in ex_list:
        for b, (cnt, dx, _) in e["bins"].items():
            if int(b) < 5: lo[0] += cnt; lo[1] += dx
    return n, de / n, dr / n, (lo[1] / lo[0] if lo[0] else float("nan"))

def final_design():
    j = load("9121_s9"); P = j["points"]
    header(f"Final design: mode 15 nomix_ii, S = {j['S']}, job {j['job']} (GPU {j['gpu']['uuid'][:8]}), all verified "
           f"{j['all_verified']}, error flags 0 {j['all_err_zero']}")
    print("| B | volume | read-only chain | main kernel | / chain | response hash | challenge (main + hash) | / chain | chain TB/s | regs, local |")
    for B in (8, 16):
        c, n = one(P, variant="chain", B=B), one(P, variant="nomix_ii8", B=B)
        print(f"| {B} | {n['volume_bytes'] / 1e9:.3f} GB | {c['median_main_us']:.1f} us | {n['median_main_us']:.1f} us | "
              f"{n['main_x_chain']:.3f} | {n['median_hash_us']:.1f} us | {n['median_total_us']:.1f} us | {n['total_x_chain']:.3f} | "
              f"{c['bw_tbps']:.2f} | {n['regs']}, {n['local_bytes']} B |")
    print("power (energy counter, back-to-back launches): B | variant | W | SM MHz (median) | share of samples at the software power cap")
    for B in (8, 16):
        for v in ("chain", "nomix_ii8"):
            p = one(P, variant=v, B=B)["power"]
            print(f"  {B} | {v} | {p['power_w_energy']:.0f} | {p['clock_mhz_median']} | {p['frac_sw_power_cap']:.0%}")
    print("verification: B | lanes replayed | addresses | fp error / sum|a k| | repeat bit-identical")
    for B in (8, 16):
        v = one(P, variant="nomix_ii8", B=B)["verify"]
        print(f"  {B} | {v['lanes_replayed']} | {v['addresses_checked']:,} | {v['fp_err']:.3g} | {v['repeat_bit_identical']}")
    print("exact-sum shares: B | outputs | != exact sum | != exact sum rounded once to FP32 (RNE) | != exact where |exact| < 2^5")
    for B in (8, 16):
        n, de, dr, lo = shares([one(P, variant="nomix_ii8", B=B)["verify"]["exact"]])
        print(f"  {B} | {n:,} | {de:.2%} | {dr:.2%} | {lo:.1%}")
    c = load("9121_9122_s9_compare"); v = load("9122_s9_verify")
    print(f"second GPU: prover job {c['prover_job']} (GPU {c['prover_gpu'][:8]}), verifier job {c['verifier_job']} (GPU "
          f"{c['verifier_gpu'][:8]}), different GPUs {c['different_gpus']}; {sum(r['out'] and r['rec'] and r['resp'] for r in c['results'])}"
          f" of {c['challenges']} challenges bit-identical (lane outputs, lane records, response); responses = host BLAKE3 of "
          f"the records: {sum(r['host_response'] for r in c['results'])} of {c['challenges']}; region int64 sums {c['region_sums']}; "
          f"verifier's own replay verified {v['all_verified']}")

def stage1():
    P = pts("9020_s1")
    header("Stage 1 (job 9020): TB/s chain / counter per volume, us per step at 4 GiB")
    print("| warps/SM | B | in flight | 64 MiB | 256 MiB | 1.3 GB | 4 GiB | us/step at 4 GiB | regs, local (chain) |")
    for wps in (32, 64):
        for B in (4, 8, 16):
            cells = []
            for vol in (64 * MiB, 256 * MiB, G13, G4):
                c, k = one(P, mode="chain", wps=wps, B=B, vol_target=vol), one(P, mode="counter", wps=wps, B=B, vol_target=vol)
                cells.append(f"{c['bw_tbps']:.2f} / {k['bw_tbps']:.2f}")
            c, k = one(P, mode="chain", wps=wps, B=B, vol_target=G4), one(P, mode="counter", wps=wps, B=B, vol_target=G4)
            print(f"| {wps} | {B} | {c['bytes_in_flight'] / MiB:.2f} MiB | " + " | ".join(cells)
                  + f" | {c['step_us']:.3f} / {k['step_us']:.3f} | {c['regs']}, {c['local_bytes']} B |")
    ok = all(p["verify"]["ok"] for p in P) and all(p["err"] == 0 for p in P)
    print(f"{len(P)} points, all verified with error flags 0: {ok}; addresses checked {sum(p['verify']['addresses_checked'] for p in P):,}")

def stage2():
    P = pts("9042_s2")
    header("Stage 2 (job 9042): median main + median response hash = total (total / chain main, as in "
           "summary_9020_9042.png); main / chain main in brackets")
    print("| point | chain | digest (a) | digest_tc (b) | digaddr | blake3 (c, reference) |")
    order = [(G13, 32, 16), (G13, 32, 8), (G13, 32, 4), (G4, 32, 16), (G4, 32, 8), (G4, 32, 4), (G13, 64, 4), (G13, 64, 8),
             (64 * MiB, 32, 16)]
    for vol, wps, B in order:
        c = one(P, mode="chain", vol_target=vol, wps=wps, B=B); ref = c["median_main_us"]; cells = []
        for m in ("digest", "digest_tc", "digaddr", "blake3"):
            p = one(P, mode=m, vol_target=vol, wps=wps, B=B)
            tot = p["median_main_us"] + p["median_hash_us"]
            cells.append(f"{p['median_main_us']:.1f} + {p['median_hash_us']:.1f} = {tot:.1f} ({tot / ref:.2f}) "
                         f"[{p['median_main_us'] / ref:.3f}]")
        print(f"| {VN[vol]}, {wps} w/SM, B = {B} | {ref:.1f} us | " + " | ".join(cells) + " |")
    hs = [p["median_hash_us"] for p in P if p["mode"] in ("digest", "digest_tc", "digaddr")]
    hc = [p["median_hash_us"] for p in P if p["mode"] == "blake3"]
    print(f"response hash: {min(hs):.1f}-{max(hs):.1f} us (32-B lane digests), {min(hc):.1f}-{max(hc):.1f} us (blake3's 1 KiB per lane)")
    sp = [(p["mode"], p["wps"], p["B"], p["local_bytes"]) for p in P if p["vol_target"] == G13 and p["local_bytes"] > 0]
    print(f"spills (local bytes per thread) at 1.3 GB: {sorted(set(sp))}")
    # the same main kernels in the earlier Stage 1/2 jobs, relative to job 9042
    ref = {(p["vol_target"], p["wps"], p["B"], p["mode"]): p["median_main_us"] for p in P}
    for tag in ("9020_s1", "9022_s2", "9031_s2"):
        d = [(p["median_main_us"] / ref[k] - 1, p["vol_target"]) for p in pts(tag)
             for k in [(p["vol_target"], p["wps"], p["B"], p["mode"])] if k in ref]
        big = [x for x, v in d if v >= 256 * MiB]
        print(f"job {tag.split('_')[0]} vs 9042, same main kernels ({len(d)} points): {min(x for x, v in d):+.1%} .. "
              f"{max(x for x, v in d):+.1%}; at >= 256 MiB {min(big):+.1%} .. {max(big):+.1%}")

def followup12():
    P = pts("9091_s3")
    header("Follow-ups 1-2 (job 9091): TB/s chain / counter / prefetch (prefetch: two steps in flight)")
    print("| geometry | in flight (one step) | 1.3 GB | 4 GiB | regs, local (chain / counter / prefetch) |")
    for wps, Bs in ((32, (4, 8, 16, 32)), (64, (4, 8, 16))):
        for B in Bs:
            cells = []
            for vol in (G13, G4):
                xs = []
                for m in ("chain", "counter", "prefetch"):
                    hit = [p for p in P if p["mode"] == m and p["wps"] == wps and p["B"] == B and p["vol_target"] == vol]
                    xs.append(f"{hit[0]['bw_tbps']:.3f}" if hit else "-")
                cells.append(" / ".join(xs))
            rl = []
            for m in ("chain", "counter", "prefetch"):
                hit = [p for p in P if p["mode"] == m and p["wps"] == wps and p["B"] == B and p["vol_target"] == G4]
                rl.append(f"{hit[0]['regs']}, {hit[0]['local_bytes']}" if hit else "-")
            c = one(P, mode="chain", wps=wps, B=B, vol_target=G4)
            print(f"| {wps} w/SM, B = {B} | {c['bytes_in_flight'] / MiB:.2f} MiB | " + " | ".join(cells) + " | " + " / ".join(rl) + " |")
    print("us per step at 4 GiB, 32 w/SM: chain " + " / ".join(f"{one(P, mode='chain', wps=32, B=B, vol_target=G4)['step_us']:.2f}" for B in (4, 8, 16, 32))
          + " (B = 4/8/16/32); prefetch " + " / ".join(f"{one(P, mode='prefetch', wps=32, B=B, vol_target=G4)['step_us']:.2f}" for B in (4, 8, 16)))

def followup3():
    P = pts("9094_s4")
    header("Follow-up 3 (job 9094): response hash as two kernels after the main one vs fused into its tail, 32 w/SM "
           "(medians; total = median of the per-launch sums)")
    print("| point | (a) main + hash = total | (a) fused | (b) main + hash = total | (b) fused |")
    for vol in (64 * MiB, G13, G4):
        for B in (16, 8):
            a, af = one(P, mode="digest", vol_target=vol, B=B, wps=32), one(P, mode="digest_f", vol_target=vol, B=B, wps=32)
            b, bf = one(P, mode="digest_tc", vol_target=vol, B=B, wps=32), one(P, mode="digest_tc_f", vol_target=vol, B=B, wps=32)
            f = lambda p: f"{p['median_main_us']:.1f} + {p['median_hash_us']:.1f} = {p['median_total_us']:.1f}"
            print(f"| {VN[vol]}, B = {B} | {f(a)} | {af['median_main_us']:.1f} | {f(b)} | {bf['median_main_us']:.1f} |")

def codegen_change():
    # the one-buffer / branch-free bounds-check change between jobs 9042 and 9091 (digest (a), same main kernel otherwise)
    a, b = pts("9042_s2"), pts("9094_s4")
    print("digest (a) main kernel, 1.3 GB, 32 w/SM, job 9042 (old code) vs 9094 (new code): " + "; ".join(
        f"B = {B}: {one(a, mode='digest', vol_target=G13, wps=32, B=B)['median_main_us']:.1f} vs "
        f"{one(b, mode='digest', vol_target=G13, wps=32, B=B)['median_main_us']:.1f} us" for B in (4, 8, 16)))
    s1, s3 = pts("9020_s1"), pts("9091_s3")
    d = []
    for p in s1:
        q = [r for r in s3 if r["mode"] == p["mode"] and r["wps"] == p["wps"] and r["B"] == p["B"] and r["vol_target"] == p["vol_target"]]
        if q: d.append((q[0]["median_main_us"] / p["median_main_us"] - 1, p["wps"], p["B"], p["mode"], p["vol_target"]))
    big = [x for x in d if x[4] >= G13]
    ok = [x for x in big if not (x[1] == 64 and x[2] == 16)]
    sp = [x for x in big if x[1] == 64 and x[2] == 16]
    sm = [x for x in d if x[4] < G13]
    print(f"Stage 1 main kernels, job 9091 (new code) vs 9020 (old code) at 1.3 GB and 4 GiB: {min(x[0] for x in ok):+.1%} .. "
          f"{max(x[0] for x in ok):+.1%} without 64 w/SM B = 16; there {min(x[0] for x in sp):+.0%} .. {max(x[0] for x in sp):+.0%} "
          f"(spills); at 64 and 256 MiB {min(x[0] for x in sm):+.1%} .. {max(x[0] for x in sm):+.1%}")

def cache_hard_repeats():
    import json as _j
    R = os.path.join(os.path.dirname(RES), "cache_hard")
    L = lambda t: _j.load(open(os.path.join(R, f"{t}.json")))["points"]
    header("Cache-hard lanes: repeat agreement and verification counts (jobs 9114-9117)")
    allr = []
    for a, b in (("9114_step13", "9116_step13"), ("9115_step2", "9117_step2")):
        A = {(p["config"], p["vol_target"]): p for p in L(a)}; B = {(p["config"], p["vol_target"]): p for p in L(b)}
        d = [abs(B[k]["x_base_total"] / A[k]["x_base_total"] - 1) for k in A if k in B and "x_base_total" in A[k]]
        allr += d
        print(f"{a} vs {b}: {len(d)} ratios, max {max(d):.2%}, median {np.median(d):.2%}, p90 {np.percentile(d, 90):.2%}")
    print(f"both pairs: max {max(allr):.2%}, median {np.median(allr):.2%}, p90 {np.percentile(allr, 90):.2%}")
    na = nl = 0
    for t in ("9114_step13", "9115_step2"):
        for p in L(t):
            na += p["verify"].get("addresses_checked", 0); nl += p["verify"].get("lookups_checked", 0)
    print(f"jobs 9114 + 9115: {na:,} addresses and {nl:,} lookups checked against the host replay")

def followup4():
    P = pts("9109_s7")
    header("Follow-up 4 (job 9109): main kernel / read-only chain, digest_tc (b) vs one Horner multiplier per column (mode 12)")
    print("| geometry | (b) 1.3 GB / 4 GiB | mode 12 1.3 GB / 4 GiB |")
    for wps in (32, 64):
        for B in (4, 8, 16):
            cells = []
            for m in ("digest_tc", "digest_tc_pc"):
                xs = []
                for vol in (G13, G4):
                    c, p = one(P, mode="chain", wps=wps, B=B, vol_target=vol), one(P, mode=m, wps=wps, B=B, vol_target=vol)
                    xs.append(f"{p['median_main_us'] / c['median_main_us']:.3f}")
                cells.append(" / ".join(xs))
            print(f"| {wps} w/SM, B = {B} | " + " | ".join(cells) + " |")

def followup5():
    P5, P6 = pts("9100_s5"), pts("9107_s5op")
    header("Follow-up 5 (jobs 9100, 9107): FP16 tensor op + BLAKE3 per round; time / read-only chain (main kernel, the "
           "response is fused into it)")
    cols = [(G13, 8), (G13, 16), (G4, 8), (G4, 16)]
    print("| variant | 1.3 GB B = 8 | 1.3 GB B = 16 | 4 GiB B = 8 | 4 GiB B = 16 |")
    for v in ("top_i8", "top_i16", "top_i32", "top_i64", "top_ii32", "top_ii64"):
        print(f"| {v} | " + " | ".join(f"{one(P5, variant=v, vol_target=vol, B=B)['x_chain']:.2f}" for vol, B in cols) + " |")
    for v in ("top_op8", "top_op16", "top_op32", "top_op64"):
        cells = []
        for vol, B in cols:
            p = one(P6, variant=v, vol_target=vol, B=B)
            cells.append(f"{p['x_chain']:.2f}" + (f" ({p['local_bytes']} B local)" if p["local_bytes"] > 0 else ""))
        print(f"| {v} (op only, job 9107) | " + " | ".join(cells) + " |")
    for tag, PP in (("9100", P5), ("9107", P6)):
        ch = {vol: [one(PP, variant="chain", vol_target=vol, B=B)["median_us"] for B in (8, 16)] for vol in (G13, G4)}
        print(f"read-only chain in job {tag}: {min(ch[G13]):.0f}-{max(ch[G13]):.0f} us at 1.3 GB, {min(ch[G4]):.0f}-{max(ch[G4]):.0f} us at 4 GiB")
    sp = sorted({(p["variant"], p["B"], p["local_bytes"]) for p in P5 if p["local_bytes"] > 0})
    print(f"local memory per thread of the op + BLAKE3 modes (BLAKE3 chaining-value stack + spills): {sp}")
    fe = [p["verify"]["fp_err"] for p in P5 + P6 if "fp_err" in p["verify"]]
    print(f"worst fp error {max(fe):.3g} of sum|a k| (tolerance {load('9100_s5')['tol']:.3g}); all verified "
          f"{all(p['verify']['ok'] for p in P5 + P6)}")
    a, b = load("9100_s5"), load("9103_s5_verify")
    key = lambda d: (d["vol"], d["B"], d["variant"])
    ka = {key(d): (d["nonce"], d["response"], d["digests_sha256"], d["outputs_sha256"]) for d in a["determinism"]}
    kb = {key(d): (d["nonce"], d["response"], d["digests_sha256"], d["outputs_sha256"]) for d in b["determinism"]}
    print(f"second GPU (job 9103, GPU {b['gpu']['uuid'][:8]} vs {a['gpu']['uuid'][:8]}): {sum(ka[k] == kb.get(k) for k in ka)} of "
          f"{len(ka)} configurations bit-identical (response, lane values, lane outputs)")
    power_lines(P6, "9107")

def power_lines(P, tag):
    # back-to-back power windows (energy counter): SM clock range and share of samples at the software power cap
    out = {}
    for p in P:
        w = p.get("power") or {}
        if "clock_mhz_median" in w: out.setdefault(p["variant"], []).append((w["clock_mhz_median"], w["frac_sw_power_cap"]))
    print(f"power windows, job {tag} (variant: SM clock MHz min-max, share at the power cap min-max): " + "; ".join(
        f"{v}: {min(c for c, f in xs)}-{max(c for c, f in xs)}, {min(f for c, f in xs):.0%}-{max(f for c, f in xs):.0%}"
        for v, xs in out.items()))

def request6():
    P = pts("9119_s5mix")
    header("Request 6 (job 9119): main kernel / read-only chain (the ~29 us response hash of modes 13/14 is not included)")
    cols = [(G13, 8), (G13, 16), (G4, 8), (G4, 16)]
    print("| variant | 1.3 GB B = 8 | 1.3 GB B = 16 | 4 GiB B = 8 | 4 GiB B = 16 |")
    for v in ("top_op8", "mix_i8", "mix_ii8", "top_op16", "mix_i16", "mix_ii16"):
        cells = []
        for vol, B in cols:
            p = one(P, variant=v, vol_target=vol, B=B)
            cells.append(f"{p['x_chain']:.3f}" + (f" ({p['local_bytes']} B local)" if p["local_bytes"] > 0 else ""))
        print(f"| {v} | " + " | ".join(cells) + " |")
    ch = [one(P, variant="chain", vol_target=vol, B=B)["median_us"] for vol, B in cols]
    print(f"(local: spill bytes per thread; read-only chain "
          f"{min(ch[0], ch[1]):.0f}-{max(ch[0], ch[1]):.0f} us at 1.3 GB, {min(ch[2], ch[3]):.0f}-{max(ch[2], ch[3]):.0f} us at 4 GiB)")
    ops = [p for p in P if p["variant"] != "chain"]
    print("exact-sum shares (all op variants): group | outputs | != exact sum | != exact sum rounded once to FP32 (RNE)")
    for name, sel in (("TN = 8", lambda p: p["tn"] == 8), ("TN = 16", lambda p: p["tn"] == 16),
                      ("B = 8, TN = 8", lambda p: p["B"] == 8 and p["tn"] == 8), ("B = 8, TN = 16", lambda p: p["B"] == 8 and p["tn"] == 16),
                      ("B = 16, TN = 8", lambda p: p["B"] == 16 and p["tn"] == 8), ("B = 16, TN = 16", lambda p: p["B"] == 16 and p["tn"] == 16)):
        n, de, dr, lo = shares([p["verify"]["exact"] for p in ops if sel(p)])
        print(f"  {name} | {n:,} | {de:.2%} | {dr:.2%} | below 2^5 (exactly representable): {lo:.1%} differ")
    for tn in (8, 16):
        bins = {}
        for p in ops:
            if p["tn"] != tn: continue
            for b, (cnt, dx, dr_) in p["verify"]["exact"]["bins"].items():
                t = bins.setdefault(min(max(int(b), 4), 11), [0, 0, 0]); t[0] += cnt; t[1] += dx; t[2] += dr_
        print(f"  by binade of |exact| (TN = {tn}; '<2^5' pools all below): " + "; ".join(
            f"{'<2^5' if b == 4 else f'2^{b}'}: {v[1] / v[0]:.1%} / {v[2] / v[0]:.1%}" for b, v in sorted(bins.items())))
    fe = [p["verify"]["fp_err"] for p in ops]
    print(f"worst fp error {max(fe):.3g} of sum|a k|; all verified {all(p['verify']['ok'] for p in P)}")
    power_lines(P, "9119")

if __name__ == "__main__":
    final_design(); stage1(); stage2(); followup12(); codegen_change(); followup3(); followup4(); followup5(); request6()
    cache_hard_repeats()

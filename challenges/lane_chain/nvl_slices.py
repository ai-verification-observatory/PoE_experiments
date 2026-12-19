"""H100 NVL update, slices (README: "H100 NVL update"): the lane chain with deterministic SM-group slices (option G).

  python nvl_slices.py check          G = 1 / 8 / 16, queue on and off, modes 1 (read-only chain) and 15 (challenge), B = 8, 16,
                              4.5 GiB region and a prefix whose block count is not a multiple of G; sampled lanes replayed
                              on the host (every address, output, record, the FP op against float64, the response),
                              trace and timed kernels equal, every lane ran exactly once, queue counters reset,
                              queue on and off bit-identical
  python nvl_slices.py sweep OUT.json modes 1 and 15, B = 8 and 16, G = 1 and 8, at 48,000 MiB (the SXM measurements' region) and 82.125 GiB:
                              S = 600, 4,224 lanes, 15 interleaved repeats, fresh nonce per launch, L2 flushed, 10 ms gaps;
                              then one verified challenge per configuration
"""
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import torch
import lane_chain as lc

assert os.path.dirname(os.path.abspath(lc.__file__)) == HERE
GiB, MiB, BLK = 2 ** 30, 2 ** 20, 128
PEAK = 3.9e12


def lanes_all():
    return 32 * torch.cuda.get_device_properties(0).multi_processor_count


def sel_lanes(lanes, seed):
    return np.unique(np.concatenate([lc.sample_lanes(lanes, seed=seed), [0, 1, 7, 8, 15, 16, lanes - 1]])).astype(np.int64)


def placement(ch):
    p = ch.place.cpu().numpy().view(np.uint32).reshape(-1, 2)
    return dict(ran_once=bool((p[:, 1] == 1).all()), on_slice=float((p[:, 0] >> 31).mean()),
                counters_zero=int(ch.qcnt.abs().sum().item()) == 0)


def one(region, r2, mode, B, S, lanes, G, Q, nonce, sel):
    """trace launch + timed launch of one configuration, verified; returns (bad list, outputs, placement, info)"""
    if mode == 1:
        tr = lc.Chain(region, 1, B, S, lanes, 4, trace=True, G=G, Q=Q)
        ch = lc.Chain(region, 1, B, S, lanes, 4, trace=False, G=G, Q=Q)
        for c in (tr, ch):
            c.place.zero_(); c.run(nonce)
        bad, _ = lc.verify(tr, nonce, sel, r2, trace=tr.traces())
        bad2, _ = lc.verify(ch, nonce, sel, r2)
        bad += bad2
        o1, o2 = tr.outputs(), ch.outputs()
        if not np.array_equal(o1[0], o2[0]):
            bad.append("trace != timed kernel")
    else:
        tr = lc.Chain(region, 15, B, S, lanes, 4, trace=True, tn=8, sample=sel, G=G, Q=Q)
        ch = lc.Chain(region, 15, B, S, lanes, 4, tn=8, G=G, Q=Q)
        for c in (tr, ch):
            c.place.zero_(); c.run(nonce)
        bad, _ = lc.verify_top(tr, ch, nonce, r2)
    pls = [placement(c) for c in (tr, ch)]
    if G > 1:
        for pl in pls:
            if not pl["ran_once"]:
                bad.append("a lane did not run exactly once")
            if Q and not pl["counters_zero"]:
                bad.append("queue counters not reset")
    return bad, ch.outputs(), pls[1], ch.info()


def check():
    lanes = lanes_all()
    full = 4 * GiB + 512 * MiB
    region = lc.filler(full, e4m3=True)
    nblk = region.numel() // BLK
    r2 = region.view(torch.int32).view(nblk, 32)
    odd = region[: full - 3 * BLK]                    # block count not a multiple of 8 or 16
    n = 0
    for mode, S in ((1, 6), (15, 8)):
        for B in (8, 16):
            for rname, reg in (("4.5 GiB", region), ("4.5 GiB - 384 B", odd)):
                outs = {}
                for G, Q in ((1, 1), (8, 1), (16, 1), (8, 0)):
                    sel = sel_lanes(lanes, n)            # same nonce for every (G, Q) of a case: outputs comparable
                    bad, o, pl, inf = one(reg, r2, mode, B, S, lanes, G, Q, 4242 + mode + B, sel)
                    if bad:
                        print(f"FAIL mode {mode} B={B} {rname} G={G} Q={Q}: {bad}", flush=True)
                        raise SystemExit(1)
                    outs[(G, Q)] = o
                    print(f"mode {mode:2d} B={B:2d} {rname:16s} G={G:2d} Q={Q}: {sel.size} lanes replayed ok; "
                          f"on-slice {pl['on_slice']:.3f}; regs {inf['regs']} local {inf['local_bytes']} B "
                          f"{inf['ctas_per_sm']} CTAs/SM", flush=True)
                    n += 1
                a, b = outs[(8, 1)], outs[(8, 0)]
                same = np.array_equal(a[0], b[0]) and (a[1] is None or np.array_equal(a[1], b[1])) and a[2] == b[2]
                if not same:
                    print(f"FAIL mode {mode} B={B} {rname}: queue on and off differ", flush=True)
                    raise SystemExit(1)
                g1, g8 = outs[(1, 1)], outs[(8, 1)]
                if np.array_equal(g1[0], g8[0]):
                    print(f"FAIL mode {mode} B={B} {rname}: G = 1 and G = 8 give equal outputs (slices not applied?)")
                    raise SystemExit(1)
                print(f"mode {mode:2d} B={B:2d} {rname}: queue on and off bit-identical for all {lanes} lanes "
                      f"(outputs, records, response)", flush=True)
    # one longer case at the full geometry: S = 600 for the challenge, sampled lanes
    sel = sel_lanes(lanes, 99)
    bad, o, pl, inf = one(region, r2, 15, 16, 600, lanes, 8, 1, 31337, sel)
    if bad:
        print(f"FAIL mode 15 B=16 S=600 G=8: {bad}", flush=True)
        raise SystemExit(1)
    print(f"mode 15 B=16 S=600 G=8: {sel.size} lanes replayed ok, on-slice {pl['on_slice']:.3f}", flush=True)
    print(f"CHECK PASS ({n + 1} configurations)", flush=True)


def sweep(path):
    lanes = lanes_all()
    S, REPS, GAP = 600, 15, 0.010
    full = 37376 * 2304 * 1024                          # 82.125 GiB, as in E3-E5
    region = lc.filler(full, e4m3=True); torch.cuda.synchronize()
    nblk = region.numel() // BLK
    r2 = region.view(torch.int32).view(nblk, 32)
    regions = {"48000MiB": region[: 48000 * MiB], "82.125GiB": region}
    tm = lc.Timer()
    cfgs = [(rn, mode, B, G) for rn in regions for mode in (1, 15) for B in (8, 16) for G in (1, 8)]
    chains = {}
    for c in cfgs:
        rn, mode, B, G = c
        chains[c] = lc.Chain(regions[rn], mode, B, S, lanes, 4, tn=8, G=G, Q=1)
        chains[c].run(1)                                # warm-up
    torch.cuda.synchronize()
    main = {c: [] for c in cfgs}; hsh = {c: [] for c in cfgs}; onsl = {c: [] for c in cfgs}
    rng = random.Random(8)
    nonce = 50_000_000
    for rep in range(REPS):
        order = cfgs[:]; rng.shuffle(order)
        for c in order:
            ch = chains[c]; ch.place.zero_(); nonce += 1
            m, h = tm.once(ch, nonce)
            main[c].append(m); hsh[c].append(h)
            if c[3] > 1:
                pl = placement(ch); assert pl["ran_once"] and pl["counters_zero"], (c, pl)
                onsl[c].append(pl["on_slice"])
            time.sleep(GAP)
    rows = []
    for c in cfgs:
        rn, mode, B, G = c
        vol = lanes * S * B * BLK
        v = sorted(main[c]); med = v[len(v) // 2]
        tot = sorted(a + b for a, b in zip(main[c], hsh[c])); medt = tot[len(tot) // 2]
        inf = chains[c].info()
        rows.append(dict(region=rn, mode={1: "chain (read-only)", 15: "challenge (nomix_ii)"}[mode], B=B, G=G, S=S,
                         lanes=lanes, volume_bytes=vol, median_main_us=round(med, 2), median_total_us=round(medt, 2),
                         min_main_us=round(v[0], 2), max_main_us=round(v[-1], 2),
                         pct_main=round(100 * vol / (med * 1e-6) / PEAK, 2),
                         pct_total=round(100 * vol / (medt * 1e-6) / PEAK, 2),
                         on_slice_median=round(float(np.median(onsl[c])), 4) if onsl[c] else None,
                         regs=inf["regs"], local_bytes=inf["local_bytes"], ctas_per_sm=inf["ctas_per_sm"]))
        r = rows[-1]
        print(f"{rn:10s} {r['mode']:21s} B={B:2d} G={G}: main {med:8.1f} us {r['pct_main']:5.1f}%  "
              f"main+hash {medt:8.1f} us {r['pct_total']:5.1f}%  on-slice {r['on_slice_median']}  "
              f"[{v[0]:.0f}-{v[-1]:.0f}] regs {inf['regs']} local {inf['local_bytes']}", flush=True)
    # one verified challenge per configuration (sampled lanes, full replay of their 600 rounds)
    verified = {}
    for i, c in enumerate(cfgs):
        rn, mode, B, G = c
        sel = sel_lanes(lanes, 1000 + i)
        bad, _, pl, _ = one(regions[rn], r2, mode, B, S, lanes, G, 1, 60_000_000 + i, sel)
        verified[f"{rn} mode {mode} B={B} G={G}"] = bad or "ok"
        print(f"verify {rn} mode {mode} B={B} G={G}: {sel.size} lanes replayed: {bad or 'ok'}", flush=True)
        if bad:
            break
    p = torch.cuda.get_device_properties(0)
    json.dump(dict(gpu=p.name, uuid=str(p.uuid), S=S, reps=REPS, gap_s=GAP, rows=rows, verified=verified,
                   torch=torch.__version__, end_utc=time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())),
              open(path, "w"), indent=1)
    print("wrote", path, flush=True)
    if any(v != "ok" for v in verified.values()) or len(verified) != len(cfgs):
        raise SystemExit(1)


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check()
    elif sys.argv[1] == "sweep":
        sweep(sys.argv[2])
    else:
        raise SystemExit("usage: nvl_slices.py check | sweep OUT.json")

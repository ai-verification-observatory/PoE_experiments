"""H100 NVL update, lean modes (README: "H100 NVL update"). Modes 20, 21 compute exactly what modes 1 (read-only chain) and 15
(challenge) compute: shared block indices with one range check per computed index, warp sums by three REDUX, high-half
conversions without shifts, the fold's products by explicit mad.wide.

  python nvl_lean.py check          20/21 against the host replay and bit for bit against 1/15 (all lanes: outputs,
                              records, response): B = 8/16, G = 1/8, 13 and 4,224 lanes, plus an S = 600 case
  python nvl_lean.py sweep OUT.json modes 1, 17, 20, 15, 18, 21 x B = 8/16 at 48,000 MiB (G = 1) and 82.125 GiB (G = 8); S = 600,
                              15 interleaved repeats, fresh nonce, L2 flush, 10 ms gaps; then per configuration one
                              verified launch and the shared mode equal to its base mode for that nonce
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
NAMES = {1: "read-only chain", 17: "read-only chain, shared indices", 20: "read-only chain, lean", 15: "challenge",
         18: "challenge, shared indices", 21: "challenge, lean"}
BASE = {17: 1, 18: 15, 20: 1, 21: 15}


def lanes_all():
    return 32 * torch.cuda.get_device_properties(0).multi_processor_count


def sel_lanes(lanes, seed):
    if lanes <= 64:
        return np.arange(lanes, dtype=np.int64)
    return np.unique(np.concatenate([lc.sample_lanes(lanes, seed=seed), [0, 1, 7, 8, 15, 16, lanes - 1]])).astype(np.int64)


def placement_ok(ch):
    p = ch.place.cpu().numpy().view(np.uint32).reshape(-1, 2)
    return bool((p[:, 1] == 1).all()) and int(ch.qcnt.abs().sum().item()) == 0


def one(region, r2, mode, B, S, lanes, G, nonce, sel):
    if lc.SHMAP.get(mode, mode) == 1:
        tr = lc.Chain(region, mode, B, S, lanes, 4, trace=True, G=G)
        ch = lc.Chain(region, mode, B, S, lanes, 4, G=G)
        for c in (tr, ch):
            c.place.zero_(); c.run(nonce)
        bad, _ = lc.verify(tr, nonce, sel, r2, trace=tr.traces())
        bad += lc.verify(ch, nonce, sel, r2)[0]
        if not np.array_equal(tr.outputs()[0], ch.outputs()[0]):
            bad.append("trace != timed kernel")
    else:
        tr = lc.Chain(region, mode, B, S, lanes, 4, trace=True, tn=8, sample=sel, G=G)
        ch = lc.Chain(region, mode, B, S, lanes, 4, tn=8, G=G)
        for c in (tr, ch):
            c.place.zero_(); c.run(nonce)
        bad, _ = lc.verify_top(tr, ch, nonce, r2)
    if G > 1 and not all(placement_ok(c) for c in (tr, ch)):
        bad.append("placement (a lane not run exactly once, or counters not reset)")
    return bad, ch.outputs(), (tr.traces() if tr.trace_on else None)


def same(a, b):
    return np.array_equal(a[0], b[0]) and (a[1] is None or np.array_equal(a[1], b[1])) and a[2] == b[2]


def pair(region, r2, sh, B, S, lanes, G, nonce, sel, tag):
    """shared mode sh and its base mode, same nonce: both against the host replay, and equal to each other everywhere"""
    bad_s, o_s, t_s = one(region, r2, sh, B, S, lanes, G, nonce, sel)
    bad_b, o_b, t_b = one(region, r2, BASE[sh], B, S, lanes, G, nonce, sel)
    bad = [f"mode {sh}: {x}" for x in bad_s] + [f"mode {BASE[sh]}: {x}" for x in bad_b]
    if not same(o_s, o_b):
        bad.append("shared mode differs from its base mode")
    if t_s is not None and not np.array_equal(t_s, t_b):
        bad.append("block indices differ between shared and base mode")
    print(f"{tag} mode {sh} vs {BASE[sh]} B={B:2d} G={G} lanes={lanes:4d} S={S}: {sel.size} lanes replayed, all "
          f"{lanes} lanes compared: {bad or 'ok'}", flush=True)
    return bad


def check():
    lanes = lanes_all()
    region = lc.filler(4 * GiB + 512 * MiB, e4m3=True)
    nblk = region.numel() // BLK
    r2 = region.view(torch.int32).view(nblk, 32)
    n = 0
    for sh in (20, 21):
        for B in (8, 16):
            for G in (1, 8):
                for nl, S in ((13, 8), (lanes, 8)):
                    bad = pair(region, r2, sh, B, S, nl, G, 31 * n + 5, sel_lanes(nl, n), "check")
                    n += 1
                    if bad:
                        print("FAIL", bad, flush=True); raise SystemExit(1)
    bad = pair(region, r2, 21, 16, 600, lanes, 8, 4711, sel_lanes(lanes, 99), "check")
    if bad:
        print("FAIL", bad, flush=True); raise SystemExit(1)
    print(f"CHECK PASS ({n + 1} pairs)", flush=True)


def sweep(path):
    lanes = lanes_all()
    S, REPS, GAP = 600, 15, 0.010
    full = 37376 * 2304 * 1024
    region = lc.filler(full, e4m3=True); torch.cuda.synchronize()
    nblk = region.numel() // BLK
    r2 = region.view(torch.int32).view(nblk, 32)
    regions = {"48000MiB": (region[: 48000 * MiB], 1), "82.125GiB": (region, 8)}
    tm = lc.Timer()
    cfgs = [(rn, mode, B) for rn in regions for B in (8, 16) for mode in (1, 17, 20, 15, 18, 21)]
    chains = {}
    for c in cfgs:
        rn, mode, B = c
        reg, G = regions[rn]
        chains[c] = lc.Chain(reg, mode, B, S, lanes, 4, tn=8, G=G)
        chains[c].run(1)
    torch.cuda.synchronize()
    main = {c: [] for c in cfgs}; hsh = {c: [] for c in cfgs}
    rng = random.Random(11)
    nonce = 110_000_000
    for rep in range(REPS):
        order = cfgs[:]; rng.shuffle(order)
        for c in order:
            nonce += 1
            m, h = tm.once(chains[c], nonce)
            main[c].append(m); hsh[c].append(h)
            time.sleep(GAP)
    rows = []
    for c in cfgs:
        rn, mode, B = c
        vol = lanes * S * B * BLK
        v = sorted(main[c]); med = v[len(v) // 2]
        tot = sorted(a + b for a, b in zip(main[c], hsh[c])); medt = tot[len(tot) // 2]
        inf = chains[c].info()
        rows.append(dict(region=rn, G=regions[rn][1], mode=mode, name=NAMES[mode], B=B, S=S, lanes=lanes,
                         volume_bytes=vol, median_main_us=round(med, 2), median_total_us=round(medt, 2),
                         min_main_us=round(v[0], 2), max_main_us=round(v[-1], 2), round_us=round(med / S, 4),
                         pct_main=round(100 * vol / (med * 1e-6) / PEAK, 2),
                         pct_total=round(100 * vol / (medt * 1e-6) / PEAK, 2),
                         regs=inf["regs"], local_bytes=inf["local_bytes"], ctas_per_sm=inf["ctas_per_sm"]))
        r = rows[-1]
        print(f"{rn:10s} B={B:2d} {NAMES[mode]:32s}: main {med:8.1f} us ({med / S:.3f} us/round) {r['pct_main']:5.1f}%  "
              f"main+hash {medt:8.1f} us {r['pct_total']:5.1f}%  [{v[0]:.0f}-{v[-1]:.0f}] regs {inf['regs']} "
              f"local {inf['local_bytes']}", flush=True)
    verified = {}
    for i, (rn, B) in enumerate([(rn, B) for rn in regions for B in (8, 16)]):
        reg, G = regions[rn]
        for sh in (20, 21):
            bad = pair(reg, r2, sh, B, S, lanes, G, 115_000_000 + 10 * i + sh, sel_lanes(lanes, 3000 + 10 * i + sh), rn)
            verified[f"{rn} mode {sh} vs {BASE[sh]} B={B}"] = bad or "ok"
            if bad:
                break
    p = torch.cuda.get_device_properties(0)
    json.dump(dict(gpu=p.name, uuid=str(p.uuid), S=S, reps=REPS, gap_s=GAP, rows=rows, verified=verified,
                   torch=torch.__version__, end_utc=time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())),
              open(path, "w"), indent=1)
    print("wrote", path, flush=True)
    if any(v != "ok" for v in verified.values()) or len(verified) != 8:
        raise SystemExit(1)


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check()
    elif sys.argv[1] == "sweep":
        sweep(sys.argv[2])
    else:
        raise SystemExit("usage: nvl_lean.py check | sweep OUT.json")

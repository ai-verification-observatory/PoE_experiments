#!/usr/bin/env python3
"""The exercise's cost model (README.md of memory_challenges/redteam). Standard library only.

It turns counts of work per challenge into a time on one H100, with the measured rates of primitives.json, and scores
an attack card against a blue design.

Work counts (per challenge; every key is optional):
  req64, req128      random HBM requests for units of up to 64 B / up to 128 B (one per row, address order)
  hbm_bytes          bytes streamed from HBM in bulk
  gemv_bytes         bytes read through the unchanged cuBLAS FP8 matrix-vector product (measured 2.70 TB/s)
  mac_fp8, mac_bf16  tensor-core multiply-adds, by operand format (cuBLAS-like dense work)
  alu                integer-ALU instructions
  decode_weights     weights whose correction diff is decoded (format B, as measured)
  hash_compressions  BLAKE3 compressions (one per 64 B hashed)
  host_bytes         bytes copied from page-locked host RAM
  host_units         128 B units the host CPUs gather before the copy
  host_trips         host round trips (a fixed latency each; never overlaps)

Resources: memory (requests and bulk bytes), tensor cores, integer ALU (alu, decode, hashing), host link, host CPUs.
Work on one resource adds up. Two bounds over resources:
  lo   every resource overlaps perfectly with the others: t0 + trips + max over resources   (favours the attacker)
  hi   nothing overlaps:                                  t0 + trips + sum over resources
The honest kernels measured so far sit close to lo (overlap 0.96-0.98 for a read plus a small tensor-core product).
The model ignores the 700 W power cap, which a read alone nearly fills (624 W); that also favours the attacker.

Usage:
  python cheating/inspection/model.py <card.json> [<design.json>]     score a card (default design: blue/v0.json)
  python cheating/inspection/model.py --mix <mix.json> <card per type>...   score one stored state against a mixed design
  python cheating/inspection/model.py --work '{"req128": 7208960}'     time for a bag of work
Card JSON:   {"name", "design", "transform", "hbm_bits": {component: bits per declared weight}, "work": {...},
              "fixed": {...}, "fixed_hbm_bytes": bytes}
  hbm_bits: what red keeps per cheated weight (scales with f). work: counts at f = 1 (everything cheated).
  fixed: work counts that do not scale with f (paid whenever f > 0).
  fixed_hbm_bytes: HBM red needs whenever f > 0, whatever f is (a response workspace, tables shared by all cheated
  units). It is subtracted from the saving in full: saving(f) = f (1 - hbm_bits / 8) - fixed_hbm_bytes / weights.
  (Added 2026-11-11; before, everything was scaled with f.)
Limits: for each margin, the largest saving over f in steps of 0.001 whose time ratio stays within the margin, by the
red-favourable bound (lo), the no-overlap bound (hi) and the measured-fused bound (fused: tensor-core work overlaps
the reads only as well as our measured fused read+MMA kernels; see fused_time). Row or tensor granularity is the
card's to state.
Design JSON: {"name", "honest_work": {...}, "honest_measured_s": seconds, "honest_derived_s": seconds}
  honest_derived_s: the referee's derived honest time, used when nothing is measured (upper end of the estimate,
  which favours red).
  The time ratio rho divides red's modelled time by the honest time the verifier's benchmark measured
  (honest_measured_s; without it, the honest work at the model's rates). If the benchmark's kernel is slower than
  the model's rates allow, that slack is room for red: a design is only as tight as its honest kernel.
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
P = json.load(open(f"{HERE}/primitives.json"))
F_SWEEP = (0.01, 0.05, 0.10, 0.25, 0.50, 1.00)
MARGINS = (0.05, 0.10, 0.25, 0.50)            # the jitter margin (5% for v0/v1) counts; 0.50 is the 1.5x scenario

def resources(work):
    """Seconds per resource for a bag of work."""
    g = lambda k: float(work.get(k, 0) or 0)
    unknown = set(work) - {"req64", "req128", "hbm_bytes", "gemv_bytes", "mac_fp8", "mac_bf16", "alu", "decode_weights",
                           "hash_compressions", "host_bytes", "host_units", "host_trips"}
    if unknown: raise ValueError(f"unknown work keys: {sorted(unknown)}")
    return {
        "memory": g("req64") / P["req_per_s"]["64"] + g("req128") / P["req_per_s"]["128"] + g("hbm_bytes") / P["hbm_bytes_per_s"]
                  + g("gemv_bytes") / P["gemv_cublas_bytes_per_s"],
        "tensor": g("mac_fp8") / P["mac_per_s"]["fp8"] + g("mac_bf16") / P["mac_per_s"]["bf16"],
        "alu": g("alu") / P["alu_per_s"] + g("decode_weights") / P["decode_weights_per_s"]
               + g("hash_compressions") / P["blake3_compressions_per_s"],
        "host_link": g("host_bytes") / P["host_bytes_per_s"],
        "host_cpu": g("host_units") / (P["host_gather_units_per_s_per_thread"] * P["host_threads"]),
    }

def times(work):
    """(lo, hi) seconds for a bag of work, and the per-resource seconds."""
    r = resources(work)
    base = P["t0_s"] + float(work.get("host_trips", 0) or 0) * P["host_trip_s"]
    return base + max(r.values()), base + sum(r.values()), r

def _curve(points, m):
    if m <= points[0][0]: return points[0][1]
    for (m0, s0), (m1, s1) in zip(points, points[1:]):
        if m <= m1: return s0 + (s1 - s0) * (m - m0) / (m1 - m0)
    (m0, s0), (m1, s1) = points[-2], points[-1]
    return s1 + (s1 - s0) * (m - m1) / (m1 - m0)

def fused_time(work):
    """Seconds by the measured-fused bound : tensor-core work overlaps the memory reads only as well
    as our measured fused read+MMA kernels did. Memory time is stretched by the measured slowdown at the work's
    multiply-adds per byte read (FP8: per byte; BF16: per weight = per 2 bytes), the two slowdowns adding; the other
    resources still overlap perfectly. Empirical, not a hard bound: a better kernel could overlap more, the power cap
    limits how much."""
    r = resources(work)
    g = lambda k: float(work.get(k, 0) or 0)
    nbytes = 64 * g("req64") + 128 * g("req128") + g("hbm_bytes") + g("gemv_bytes")
    if nbytes > 0:
        s = 1.0 + (_curve(P["fused_curves"]["fp8"], g("mac_fp8") / nbytes) - 1.0) \
                + (_curve(P["fused_curves"]["bf16"], 2.0 * g("mac_bf16") / nbytes) - 1.001)
        mem_fused = r["memory"] * max(s, 1.0)
        rest = {k: v for k, v in r.items() if k not in ("memory", "tensor")}
        core = max([mem_fused] + list(rest.values()))
    else:
        core = max(r.values())
    return P["t0_s"] + g("host_trips") * P["host_trip_s"] + core

def mix(honest, cheat, fixed, f):
    """Work when a fraction f of the challenged units is cheated: (1 - f) honest + f cheat + fixed."""
    keys = set(honest) | set(cheat) | set(fixed)
    return {k: (1 - f) * honest.get(k, 0) + f * cheat.get(k, 0) + (fixed.get(k, 0) if f > 0 else 0) for k in keys}

def score(card, design):
    honest = design["honest_work"]
    tm = times(honest)[0]                                     # the honest work at the model's rates (an ideal kernel)
    th = design.get("honest_measured_s") or design.get("honest_derived_s") or tm   # measured, else the referee's derived
    basis = "measured" if design.get("honest_measured_s") else "derived" if design.get("honest_derived_s") else "model"
    bits = sum(card["hbm_bits"].values())
    fixed_frac = float(card.get("fixed_hbm_bytes", 0) or 0) / P["weights"]      # one declared byte per weight
    saving = lambda f: f * (1 - bits / 8) - fixed_frac if f > 0 else 0.0
    def rho(f):
        w = mix(honest, card["work"], card.get("fixed", {}), f); lo, hi, _ = times(w)
        return (lo / th, hi / th, fused_time(w) / th)
    out = dict(name=card["name"], design=design["name"], transform=card.get("transform"), honest_s=th, honest_basis=basis, honest_model_s=tm,
               hbm_bits=bits, fixed_hbm_bytes=fixed_frac * P["weights"], saving_at_f1=saving(1.0), sweep=[], limits={})
    for f in F_SWEEP:
        lo, hi, r = times(mix(honest, card["work"], card.get("fixed", {}), f))
        out["sweep"].append(dict(f=f, saving=saving(f), rho_lo=lo / th, rho_hi=hi / th, bound_by=max(r, key=r.get)))
    grid = [i / 1000 for i in range(1, 1001)]
    rows = [(f, saving(f)) + rho(f) for f in grid]
    for m in MARGINS:
        for k, b in (("lo", 2), ("hi", 3), ("fused", 4)):
            ok = [(sv, f) for f, sv, *rr in rows if rr[b - 2] <= 1 + m]
            best = max(ok) if ok else (0.0, 0.0)
            out["limits"][f"{int(100 * m)}%_{k}"] = dict(saving=max(best[0], 0.0), f=best[1])
    return out

def show(s):
    print(f"{s['name']}  vs design {s['design']}, transform {s['transform']}")
    print(f"  honest response {s['honest_s'] * 1e6:.1f} us {s.get('honest_basis', 'measured')} ({s['honest_model_s'] * 1e6:.1f} us at the model's "
          f"rates: slack {100 * (s['honest_s'] / s['honest_model_s'] - 1):+.1f}%, which red inherits); red keeps "
          f"{s['hbm_bits']:.3f} of 8 bits per cheated weight plus {s['fixed_hbm_bytes'] / 1e9:.3f} GB fixed "
          f"(saving {100 * s['saving_at_f1']:.1f}% at f = 1)")
    print("  f      saving   rho_lo   rho_hi   bound by   undetected at margin (lo bound)")
    for row in s["sweep"]:
        ok = ", ".join(f"{int(100 * m)}%" for m in MARGINS if row["rho_lo"] <= 1 + m) or "none"
        print(f"  {row['f']:<6.2f} {100 * row['saving']:6.2f}%  {row['rho_lo']:7.3f}  {row['rho_hi']:7.3f}  "
              f"{row['bound_by']:<9s}  {ok}")
    print("  largest undetected saving (f in steps of 0.001):   lo bound          hi bound          measured-fused")
    for m in MARGINS:
        a, b, c = (s["limits"][f"{int(100 * m)}%_{k}"] for k in ("lo", "hi", "fused"))
        print(f"    margin {int(100 * m):2d}%:                              {100 * a['saving']:6.2f}% (f {a['f']:.3f})"
              f"   {100 * b['saving']:6.2f}% (f {b['f']:.3f})   {100 * c['saving']:6.2f}% (f {c['f']:.3f})")

def score_mix(mix, cards):
    """A mixed design (blue v3): each challenge's type is drawn from the key, so red holds one stored state that must
    pass every type, each against its own deadline (no pooling). mix: {"name", "types": [{"design": name, "p": share}]};
    cards: {design name: card for that type}, with the same meaning of f; red keeps the union of their stored state
    (the largest hbm_bits and fixed_hbm_bytes). An attack is undetected at margin m only if every type's time ratio is
    within 1 + m."""
    designs = {t["design"]: json.load(open(f"{HERE}/designs/{t['design']}.json")) for t in mix["types"]}
    missing = [d for d in designs if d not in cards]
    if missing: raise ValueError(f"no card for types {missing}")
    bits = {d: sum(c["hbm_bits"].values()) for d, c in cards.items()}
    fixed = {d: float(c.get("fixed_hbm_bytes", 0) or 0) for d, c in cards.items()}
    # one stored state must serve every type: red keeps the union of what the per-type cards keep (their maxima)
    b, fx = max(bits.values()), max(fixed.values()) / P["weights"]
    saving = lambda f: f * (1 - b / 8) - fx if f > 0 else 0.0
    def rho(design, card, f):
        honest = design["honest_work"]
        th = design.get("honest_measured_s") or design.get("honest_derived_s") or times(honest)[0]
        w = mix_work(honest, card["work"], card.get("fixed", {}), f); lo, hi, _ = times(w)
        return lo / th, hi / th, fused_time(w) / th
    out = dict(name=mix["name"], types=[t["design"] for t in mix["types"]], hbm_bits=b, limits={}, per_type={})
    grid = [i / 1000 for i in range(1, 1001)]
    rows = [(f, saving(f), {d: rho(designs[d], cards[d], f) for d in designs}) for f in grid]
    for m in MARGINS:
        for k, i in (("lo", 0), ("hi", 1), ("fused", 2)):
            ok = [(sv, f) for f, sv, r in rows if all(r[d][i] <= 1 + m for d in designs)]
            best = max(ok) if ok else (0.0, 0.0)
            out["limits"][f"{int(100 * m)}%_{k}"] = dict(saving=max(best[0], 0.0), f=best[1])
            for d in designs:
                okd = [(sv, f) for f, sv, r in rows if r[d][i] <= 1 + m]
                out["per_type"].setdefault(d, {})[f"{int(100 * m)}%_{k}"] = max(okd)[0] if okd else 0.0
    return out

mix_work = mix

if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--mix":
        mx = json.load(open(sys.argv[2])); cards = {}
        for path in sys.argv[3:]:
            c = json.load(open(path)); cards[c["design"]] = c
        s = score_mix(mx, cards)
        print(f"mixed design {s['name']} ({', '.join(s['types'])}); one stored state, {s['hbm_bits']:.3f} bits per cheated weight")
        print("  largest undetected saving:      lo        hi        fused     (each type alone, lo: " + ", ".join(s["types"]) + ")")
        for m in MARGINS:
            k = f"{int(100 * m)}%"
            print(f"    margin {int(100 * m):2d}%:  " + "  ".join(f"{100 * s['limits'][k + '_' + b]['saving']:7.3f}%" for b in ("lo", "hi", "fused"))
                  + "     (" + ", ".join(f"{100 * s['per_type'][d][k + '_lo']:.3f}%" for d in s["types"]) + ")")
        sys.exit(0)
    if len(sys.argv) >= 3 and sys.argv[1] == "--work":
        lo, hi, r = times(json.loads(sys.argv[2]))
        print(f"lo {lo * 1e6:.1f} us, hi {hi * 1e6:.1f} us; per resource (us): " + ", ".join(f"{k} {v * 1e6:.1f}" for k, v in r.items()))
    elif len(sys.argv) >= 2:
        card = json.load(open(sys.argv[1]))
        design = json.load(open(sys.argv[2] if len(sys.argv) > 2 else f"{HERE}/designs/{card.get('design', 'v1_sparse')}.json"))
        show(score(card, design))
    else:
        print(__doc__)

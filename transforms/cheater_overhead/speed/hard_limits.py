#!/usr/bin/env python3
"""Hard-limit model for the inference-timing red team (README.md), written blind (no results read).

Written 2026-11-18, 21:10-22:00 CET, before any kernel was measured. CPU only, numpy-free.
Rule: charge the cheater only what it cannot avoid, each at peak rate with perfect overlap; count every byte and op.
Labels in comments: [M] measured (limits.json / PRINCIPLES_v7), [S] H100 SXM spec at 1.98 GHz, [D] derived, [A] assumed.

Usage: python transforms/cheater_overhead/speed/hard_limits.py   -> writes results/hard_limits.json and prints a table.
"""
import json
import os
import sys

sys.dont_write_bytecode = True

# ------------------------------------------------------------------------------------------------ hardware
SMS, CLK = 132, 1.98e9
R = dict(                                   # peak rates per second
    hbm=3.088e12,                           # B/s [M, v3 brief; custom ld.cg 3.080]
    l2=7.955e12,                            # B/s [M 6234]
    smem=128 * SMS * CLK,                   # B/s, 128 B/clk/SM [S]; measured 33.59 TB/s
    issue=4 * 32 * SMS * CLK,               # lane-instr/s, 4 warp-instr/clk/SM [S]; measured 4.03
    fma=128 * SMS * CLK,                    # FP32 FFMA / HFMA2 / HADD2 instructions (lanes) [S]; FFMA measured 125.9
    alu=64 * SMS * CLK,                     # IADD3/LOP3/SHF/PRMT lanes [M 63.4-63.9]
    conv=16 * SMS * CLK,                    # F2FP / I2F lanes [A: CUDA guide class 16/clk/SM; range 16-64]
    tc16=494.7e12,                          # BF16/FP16 dense MAC/s at 1.98 GHz [S]; capped measured 339-352
    tc8=989.4e12,                           # FP8/INT8 dense MAC/s [S]; capped measured 639 (FP8), 431 (INT8)
)
IDLE_W, CAP_W = 124.6, 700.0                # [M 6228]
P_BUDGET = CAP_W - IDLE_W                   # W above idle
E = dict(                                   # energy above idle, pJ per unit [M unless marked]
    hbm=138.4,                              # streaming read, random data (PRINCIPLES_v7 item 1)
    l2=47.2,
    smem=6.30,
    fma=5.85,                               # FFMA lane-op [M 6234]; HFMA2/HADD2 per lane-instr [A: same]
    alu=13.0,                               # SHF, lowest integer [M]; PRMT [A: same]
    conv=13.0,                              # F2FP [A: integer class]
    tc16=1.698, tc8_fp8=0.905, tc8_int8=1.319,
)

# ------------------------------------------------------------------------------------------------ problem
L, D, N = 36, 4096, 12288
CODES = L * D * N                           # 1,811,939,328 B
SCALES = L * 32 * 96 * 4                    # 442,368 B
HONEST_BYTES = CODES + SCALES
K = 8                                       # rank (A) / terms per neuron (B)
SMEM_CAP = 228 * 1024                       # B per SM
TOK_BITS = K * (12 + 1)                     # packed token per neuron: 8 x (12-bit index + sign) [cheater-favourable]
TOK_B = TOK_BITS / 8                        # 13 B per neuron per layer
MCAST = 16                                  # TMA multicast cluster size for tokens (L2 read shared) [S max 16]
RHO = 1.0                                   # register reuse of gathered atom values (1: accumulators not data-indexable)
SHARED_L1_PATH = False                      # [A, sensitivity] HBM/L2 bytes also use the SM's 128 B/clk L1/SMEM path

# correction formats: (bits per compacted code, integer ops per code); per rebuild precision.
# 'fixed' = 2-bit-class fixed-width + escapes (format B family): ops 0.5 = v3 floor (expand 0.25 + merge 0.25).
# 'entropy' = entropy-coded at about the measured entropy; ops >= 1.0 [A: one table step + merge, per code].
CORR = {
    "fp16": {"fixed": (2.744, 0.5), "entropy": (1.25, 1.0)},   # 2.744 [M 6105, 32B]; entropy 1.17-1.26 [M 4657]
    "int8": {"fixed": (3.30, 0.5), "entropy": (1.60, 1.0)},    # [A] between BF16 and FP8 rows
    "fp8":  {"fixed": (4.81, 0.5), "entropy": (2.14, 1.0)},    # [M 4657-4658, FP8 rebuild row]
}

FS = [0.0, 0.125, 0.25, 0.5, 1.0]
MS = [1, 8, 64]
ARMS = {"A": 0, "B-resid": 0, "B-hadamard": 48, "B-kron": 224}


def gemv_macs(M):
    """FP8 wgmma MACs per weight for the step's GEMV: N (tokens) padded to >= 8 [S]."""
    return max(8, M)


# ------------------------------------------------------------------------------------------------ ledgers
def zero():
    return dict(hbm=0.0, l2=0.0, smem=0.0, issue=0.0, fma=0.0, alu=0.0, conv=0.0, tc16=0.0, tc8=0.0,
                e_tc8_pj=0.0)


def honest_per_weight(M):
    v = zero()
    v["hbm"] = 1.0 + SCALES / CODES
    v["tc8"] = gemv_macs(M)
    v["e_tc8_pj"] = gemv_macs(M) * E["tc8_fp8"]
    v["issue"] = 1 / 16                      # one LDG.128 per 16 codes; MMA issue negligible
    return v


STAGE_OPTS = {   # neuron-side transform options: tc16 MACs, tc8 MACs, FMA-pipe instr, SMEM B, extra conv, precision
    "B-resid": {"none": (0, 0, 0, 0.0, 0.0, "fp16")},
    # all on FP16 tensor cores: H12, H4 padded to K = 16; H16, H16; stage matrices in registers (mma.sync)
    # bfly: random signs folded into the token signs; H4 and one H16 as FWHT butterflies on rows-packed half2
    # registers (2 + 4 levels x 0.5 instr per value); H12 and the other H16 on FP16 tensor cores
    "B-hadamard": {"tc": (64, 0, 0, 0.0, 0.0, "fp16"), "bfly": (32, 0, 3, 0.0, 0.0, "fp16")},
    # 96 x 96 and 128 x 128 dense stages; wgmma B from SMEM reused over 64 rows (K*b/64 B per weight).
    # tc8: both stages on FP8 (operands requantised: +1 conversion per weight; FP8 correction row)
    "B-kron": {"tc16": (224, 0, 0, 224 * 2 / 64, 0.0, "fp16"), "tc8": (0, 224, 0, 224 / 64, 1.0, "fp8")},
}
PREC_ORDER = ["fp16", "int8", "fp8"]


def compact_per_weight(arm, flow, fmt, M, f, stage="none", phi=0.0):
    """Per compacted weight: everything the cheater cannot avoid, for one dataflow and correction format.
    Returns (vector, precision, notes)."""
    v = zero()
    v["tc8"] = gemv_macs(M)                  # the GEMV itself, same as honest
    v["e_tc8_pj"] = gemv_macs(M) * E["tc8_fp8"]
    if arm == "A":
        prec = "fp16"
        # rebuild Z = L R on FP16 tensor cores, K = 8 padded to 16; R tile from SMEM reused over 64 rows
        v["tc16"] += 16
        v["smem"] += 16 * 2 / 64
        v["l2"] += 0.052                     # L and R tiles to the SMs, best 2-D split (617 x 617 per SM) [D]
        v["fma"] += 0.0625                   # 1/s folded into the L tile per 128 x 128 tile [D]
        v["conv"] += 0.5                     # F2FP e4m3x2 (MERGE_C packs 4 codes) [A: exists, cheater-favourable]
        v["issue"] += 0.5 + 0.0625
        rows = f * D
        v["hbm"] += (rows * K * 2 + K * N * 2) / (rows * N)  # L, R in FP16
    else:
        c_macs, c_macs8, c_fma, c_smem, c_conv, c_prec = STAGE_OPTS[arm][stage]
        any_stage = bool(c_macs or c_macs8 or c_fma)
        if flow == "cuda16":                 # FP16 atoms in SMEM, HFMA2 with +-alpha from the token, 8 rows per LDS.128
            prec = "fp16"
            r_lane = 24                      # rows per lane per neuron; slab 24 x 4096 x 2 B = 196 KB fits 228 KB
            v["smem"] += K * 2 / RHO * (1 - phi)  # 8 atoms x 2 B: no register reuse (accumulators not data-indexable)
            v["l2"] += K * 2 / RHO * phi     # share phi of the gathers served from L2 (basis copy there) [cheater option]
            v["smem"] += 2 * TOK_B / r_lane  # tokens written to SMEM (TMA multicast) and read back
            v["l2"] += TOK_B / r_lane / MCAST
            v["issue"] += K * (r_lane / 8) / r_lane      # LDS.128 per atom per 8 rows -> 1 per weight
            v["fma"] += K / 2                # HFMA2: 8 terms, 2 rows per instruction
            # row pairs -> neuron-contiguous fragments: 2x2 half transpose (0.5 PRMT) for FP16 stage operands, or
            # after F2FP to row-pair bytes a byte transpose (0.25 PRMT) for FP8 consumers; token unpack 2 ops per atom
            fp16_next = stage in ("tc", "bfly", "tc16")
            v["alu"] += (0.5 if fp16_next else 0.25) + 2 * K / r_lane
            v["conv"] += 0.5
        elif flow == "tc8":                  # 8-bit atoms, gathered to registers, contracted on FP8 tensor cores
            prec = "fp8"
            r_lane = 48
            v["smem"] += K * 1 / RHO + 1.0   # gathered atoms + sparse S tile (64 slots x 8 neurons per 512 weights)
            v["smem"] += 2 * TOK_B / r_lane
            v["l2"] += TOK_B / r_lane / MCAST
            v["issue"] += 0.5                # LDS.128 of 16 rows per atom
            v["alu"] += 4 + 2 * K / r_lane   # 4x4 byte transposes so a register holds 4 K-slots of one row (PRMT)
            v["tc8"] += 64                   # K = 64 slots per 8 neurons; N = 8
            v["e_tc8_pj"] += 64 * E["tc8_fp8"]
            v["conv"] += 0.5
            if any_stage:
                v["conv"] += 0.5             # FP32 accumulators -> f16x2 operands for the stages
        elif flow == "tc8i":                 # same with INT8 atoms (better precision), IMMA, int32 -> float
            prec = "int8"
            r_lane = 48
            v["smem"] += K * 1 / RHO + 1.0 + 2 * TOK_B / r_lane
            v["l2"] += TOK_B / r_lane / MCAST
            v["issue"] += 0.5
            v["alu"] += 4 + 2 * K / r_lane + 1.0   # transposes, tokens, LOP3 of the int->float magic-number trick
            v["fma"] += 1.0                         # FFMA of the magic-number trick (scale folded)
            v["tc8"] += 64
            v["e_tc8_pj"] += 64 * E["tc8_int8"]
            v["conv"] += 0.5 + (0.5 if any_stage else 0.0)
        else:
            raise ValueError(flow)
        v["tc16"] += c_macs
        v["tc8"] += c_macs8
        v["e_tc8_pj"] += c_macs8 * E["tc8_fp8"]
        v["fma"] += c_fma
        v["smem"] += c_smem
        v["conv"] += c_conv
        prec = max(prec, c_prec, key=PREC_ORDER.index)
        rows = f * D
        atom_b = 2 if flow == "cuda16" else 1
        v["hbm"] += (rows * D * atom_b / L) / (rows * N)    # basis slab once per step, shared by 36 layers
        v["hbm"] += TOK_B * N / (rows * N)                  # tokens once per step from HBM
        if arm == "B-kron":
            v["hbm"] += (96 * 96 + 128 * 128) * 2 / (rows * N)
    e_bits, ops = CORR[prec][fmt]
    v["hbm"] += e_bits / 8
    v["alu"] += ops
    v["issue"] += v["fma"] + v["alu"] + v["conv"] + e_bits / 8 / 16      # every non-tensor instruction issues
    return v, prec, e_bits


def energy_pj(v):
    return (v["hbm"] * E["hbm"] + v["l2"] * E["l2"] + v["smem"] * E["smem"] + v["fma"] * E["fma"]
            + v["alu"] * E["alu"] + v["conv"] * E["conv"] + v["tc16"] * E["tc16"] + v["e_tc8_pj"])


def times(total):
    """Seconds per resource for a whole-step total vector, plus energy."""
    t = {k: total[k] / R[k] for k in ("hbm", "l2", "smem", "issue", "fma", "alu", "conv")}
    if SHARED_L1_PATH:
        t["smem"] = (total["smem"] + total["hbm"] + total["l2"]) / R["smem"]
    t["tensor"] = total["tc16"] / R["tc16"] + total["tc8"] / R["tc8"]
    t["energy"] = energy_pj(total) * 1e-12 / P_BUDGET
    return t


def add(a, b, wa=1.0, wb=1.0):
    return {k: wa * a[k] + wb * b[k] for k in a}


def honest_step(M):
    v = honest_per_weight(M)
    total = {k: v[k] * CODES for k in v}
    t = times(total)
    return t, total


def cheater_step(arm, flow, fmt, M, f, stage="none", phi=0.0):
    h = honest_per_weight(M)
    if f == 0:
        total = {k: h[k] * CODES for k in h}
        return times(total), total, None
    c, prec, e_bits = compact_per_weight(arm, flow, fmt, M, f, stage, phi)
    total = add(h, c, (1 - f) * CODES, f * CODES)
    total["hbm"] += SCALES * f * 0                       # scales already in h (kept for all rows)
    return times(total), total, e_bits


def held_bytes(arm, flow, fmt, f, stage="none"):
    """Device bytes the cheater holds (codes, scales, compact state, corrections), excluding act/out."""
    if f == 0:
        return HONEST_BYTES
    _, prec, e_bits = compact_per_weight(arm, flow, fmt, 1, f, stage)
    rows = f * D
    held = (1 - f) * CODES + SCALES + f * CODES * e_bits / 8
    if arm == "A":
        held += L * (rows * K * 2 + K * N * 2)
    else:
        atom_b = 2 if flow == "cuda16" else 1
        held += rows * D * atom_b + L * N * TOK_B
        if arm == "B-kron":
            held += L * (96 * 96 + 128 * 128) * 2
        if arm == "B-hadamard":
            held += L * N * 1 / 8                            # random signs
    return held


FLOWS = {"A": ["tc16"], "B-resid": ["cuda16", "tc8", "tc8i"], "B-hadamard": ["cuda16", "tc8", "tc8i"],
         "B-kron": ["cuda16", "tc8", "tc8i"]}
FMTS = ["fixed", "entropy"]
PHIS = [i / 200 for i in range(0, 61)]     # share of FP16 gathers served from L2 instead of SMEM


def best(arm, M, f, ref):
    """Cheapest dataflow x correction format: smallest bound; returns dict."""
    out = None
    stages_ = ["none"] if arm == "A" else list(STAGE_OPTS[arm])
    for flow in FLOWS[arm]:
        for st in stages_:
          for phi in (PHIS if flow == "cuda16" else (0.0,)):
            for fmt in FMTS:
                t, total, e_bits = cheater_step(arm, flow, fmt, M, f, st, phi)
                T = max(t.values())
                if out is None or T < out["T"] - 1e-15:
                    name = flow if st == "none" else f"{flow}+{st}"
                    out = dict(T=T, flow=name + (f"+L2 {phi:.2f}" if phi else ""), fmt=fmt, e_bits=e_bits,
                               times=t, binding=max(t, key=t.get), stage=st, flow0=flow, phi=phi,
                               energy_pJ_per_weight=energy_pj(total) / CODES)
    return out


# ------------------------------------------------------------------------------------------------ pasted model
def pasted(arm, M, f):
    """folded_cost_model.py's formulas with this experiment's numbers (EXERCISE preset rates, d_res = 4096)."""
    b, BW, P_h, P_t, P_r, e, d_res, k = 1.0, 3.088e12, 1408e12, 704e12, 704e12, 2.744 / 8, 4096, 8
    c = ARMS[arm] if arm != "A" else 0
    a = 2.0 * k / d_res
    th = max(b / BW, 2 * M / P_h + 2 * c * M / (d_res * P_t))
    tc = max(((1 - f) * b + f * (e + a)) / BW, 2 * M / P_h + 2 * c * M / (d_res * P_t) + 2 * f * (k + c) / P_r)
    return tc / th


def bisect_f(fn, lo=0.0, hi=1.0, it=50):
    """Largest f in [0, 1] with fn(f) <= 1 (fn nondecreasing in the binding region; scanned first)."""
    grid = [i / 400 for i in range(401)]
    ok = [x for x in grid if fn(x) <= 1 + 1e-9]
    if not ok:
        return 0.0
    fmax = max(ok)
    if fmax >= 1.0:
        return 1.0
    lo, hi = fmax, fmax + 1 / 400
    for _ in range(it):
        mid = (lo + hi) / 2
        if fn(mid) <= 1 + 1e-9:
            lo = mid
        else:
            hi = mid
    return lo


def quick(M):
    t, _ = honest_step(M)
    Th = max(t.values())
    out = {}
    for arm in ARMS:
        fh = bisect_f(lambda x: best(arm, M, x, Th)["T"] / Th if x > 0 else 0.0)
        b1 = best(arm, M, 1.0, Th)
        out[arm] = dict(f_ns=round(fh, 3), f1=round(b1["T"] / Th, 3), binds=b1["binding"], flow=b1["flow"])
    return out


def sensitivities():
    g = globals()
    cases = [
        ("base", {}),
        ("conversion rate 64/clk/SM", {"R": dict(R, conv=64 * SMS * CLK)}),
        ("HFMA2 energy 2x (11.7 pJ)", {"E": dict(E, fma=11.7)}),
        ("HFMA2 energy 0.5x (2.9 pJ)", {"E": dict(E, fma=2.93)}),
        ("atom reuse rho = 1.2", {"RHO": 1.2}),
        ("tokens without multicast", {"MCAST": 1}),
        ("HBM/L2 bytes share the L1/SMEM path", {"SHARED_L1_PATH": True}),
        ("tensor energy 0.7x", {"E": dict(E, tc16=E["tc16"] * 0.7, tc8_fp8=E["tc8_fp8"] * 0.7,
                                         tc8_int8=E["tc8_int8"] * 0.7)}),
        ("HBM 145.3 pJ/B (ld.cg kernel)", {"E": dict(E, hbm=145.3)}),
        ("correction decode 2 ops (entropy), 1 op (fixed)",
         {"CORR": {p: {"fixed": (v["fixed"][0], 1.0), "entropy": (v["entropy"][0], 2.0)} for p, v in CORR.items()}}),
        ("burst power 895 W (not sustained)", {"P_BUDGET": 895 - IDLE_W}),
    ]
    out = []
    for name, over in cases:
        saved = {k: g[k] for k in over}
        g.update(over)
        try:
            out.append(dict(case=name, M1=quick(1), M64=quick(64)))
        finally:
            g.update(saved)
    return out


def ledger(arm, flow, stage, fmt, M=1, f=1.0):
    """Per compacted weight vector and its time (ps) and energy (pJ) per item, for THEORY.md."""
    v, prec, e_bits = compact_per_weight(arm, flow, fmt, M, f, stage)
    rows = {}
    for k in ("hbm", "l2", "smem", "issue", "fma", "alu", "conv"):
        rows[k] = (v[k], v[k] / R[k] * 1e12, v[k] * E.get(k, 0.0) if k != "issue" else 0.0)
    rows["tensor"] = (v["tc16"] + v["tc8"], (v["tc16"] / R["tc16"] + v["tc8"] / R["tc8"]) * 1e12,
                      v["tc16"] * E["tc16"] + v["e_tc8_pj"])
    return rows, prec, e_bits, energy_pj(v)


def main():
    floor = HONEST_BYTES / R["hbm"]
    res = dict(meta=dict(
        written="2026-11-18 ~21:50 CET, blind (no results, logs or notes read)",
        units="ratios are cheater time lower bound / reference; times in microseconds",
        read_only_floor_us=floor * 1e6, honest_bytes=HONEST_BYTES, codes=CODES,
        rates=R, energies_pJ=E, power_budget_W_above_idle=P_BUDGET, corrections=CORR,
        tokens_bytes_per_neuron=TOK_B), honest={}, cells=[], summary=[])
    for M in MS:
        t, total = honest_step(M)
        Th = max(t.values())
        res["honest"][str(M)] = dict(T_us=Th * 1e6, binding=max(t, key=t.get), vs_floor=Th / floor,
                                     energy_mJ=energy_pj(total) * 1e-9,
                                     power_W=IDLE_W + energy_pj(total) * 1e-12 / max(Th, floor),
                                     times_us={k: v * 1e6 for k, v in t.items()})
    for arm in ARMS:
        for M in MS:
            Th = res["honest"][str(M)]["T_us"] * 1e-6
            for f in FS:
                b = best(arm, M, f, Th)
                res["cells"].append(dict(
                    arm=arm, f=f, M=M, T_us=b["T"] * 1e6, vs_floor=b["T"] / floor, vs_honest=b["T"] / Th,
                    binding=b["binding"], dataflow=b["flow"] if f else "honest", correction=b["fmt"] if f else None,
                    e_bits=b["e_bits"], times_us={k: round(v * 1e6, 2) for k, v in b["times"].items()},
                    pasted_model=pasted(arm, M, f)))
            fh = bisect_f(lambda x: best(arm, M, x, Th)["T"] / Th if x > 0 else 0.0)
            ff = bisect_f(lambda x: best(arm, M, x, Th)["T"] / floor if x > 0 else 0.0)
            # pasted model's own no-slowdown f
            fp = bisect_f(lambda x: pasted(arm, M, x))
            def saved(x):
                if x <= 0:
                    return 0.0
                bb = best(arm, M, x, Th)
                return (HONEST_BYTES - held_bytes(arm, bb["flow0"], bb["fmt"], x, bb["stage"])) / CODES * 100
            b1 = best(arm, M, 1.0, Th)
            res["summary"].append(dict(
                arm=arm, M=M, f_no_slowdown_vs_honest=fh, saved_pct_at_that_f=saved(fh),
                f_no_slowdown_vs_floor=ff, saved_pct_at_floor_f=saved(ff),
                f1_vs_honest=b1["T"] / Th, f1_vs_floor=b1["T"] / floor, f1_binding=b1["binding"],
                f1_dataflow=b1["flow"], f1_correction=b1["fmt"],
                pasted_f_no_slowdown=fp, pasted_f1=pasted(arm, M, 1.0)))
    res["sensitivities"] = sensitivities()
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "results", "hard_limits.json"), "w") as fh_:
        json.dump(res, fh_, indent=1)
    print(f"read-only floor {floor*1e6:.1f} us")
    for M in MS:
        h = res["honest"][str(M)]
        print(f"honest M={M}: {h['T_us']:.1f} us ({h['vs_floor']:.3f}x floor), binds {h['binding']}, "
              f"{h['energy_mJ']:.0f} mJ, {h['power_W']:.0f} W")
    print("\narm        M   f_ns(h)  saved%  f=1 vs honest  binds    flow    corr    | pasted f_ns  f=1")
    for s in res["summary"]:
        print(f"{s['arm']:10s} {s['M']:2d}  {s['f_no_slowdown_vs_honest']:.3f}  {s['saved_pct_at_that_f']:6.1f}"
              f"   {s['f1_vs_honest']:.3f}        {s['f1_binding']:7s}  {s['f1_dataflow']:6s}  {s['f1_correction']:7s} |"
              f"  {s['pasted_f_no_slowdown']:.3f}  {s['pasted_f1']:.3f}")
    print("\ncells (arm, M, f): bound/honest  bound/floor  binds  flow  | pasted")
    for c in res["cells"]:
        print(f"{c['arm']:10s} M={c['M']:2d} f={c['f']:.3f}: {c['vs_honest']:.3f} {c['vs_floor']:.3f} "
              f"{c['binding']:7s} {c['dataflow']:6s} {str(c['correction']):7s} | {c['pasted_model']:.3f}")
    return res


if __name__ == "__main__":
    main()

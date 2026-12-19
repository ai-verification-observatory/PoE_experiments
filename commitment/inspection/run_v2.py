#!/usr/bin/env python3
"""GPU job for blue v2 calibration: every MLP layer of Qwen3-32B (64), Qwen3-14B (40) and Qwen3-8B (36), read with
safetensors.safe_open from the local HF cache. Per tensor and layer: v1's E1-E4, G1, S1-S5, R1, R5 (insurance) plus
the v2 ledger statistics L (E_r over the shape's Gaussian null, per-neuron rows at r*) and W. Per model: the X ledger
over all tensors, S6' (pooled and per family), the global shared-subspace spectrum. Cross-tensor insurance (E5, R2,
R3, R3p, R3x, R3c, R4, R4p, R6, R7) on groups of 8 layers: 32B fit = 4 random groups of even layers, hold-out = 4 of
odd layers; 14B and 8B hold-out only. Torch only. Writes v2_calib_raw.json.

python commitment/inspection/run_v2.py [32B 14B 8B]
"""
import glob
import json
import lzma
import os
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import inspect_v1 as I  # noqa: E402
import inspect_v2 as V2  # noqa: E402

MODELS = {"32B": (64, 25600, 5120), "14B": (40, 17408, 5120), "8B": (36, 12288, 4096)}
OUT = os.path.join(HERE, "v2_calib_raw.json")
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DS = 1 << 20                        # S6' sample size
if dev.type == "cpu":               # dry run of the code paths on small random "models" (no real weights)
    MODELS = {"32B": (16, 512, 128), "8B": (8, 384, 96)}
    OUT, DS = os.path.join(os.environ.get("RT_SCRATCH", "/tmp"), "v2_dry.json"), 1 << 14
R = {"meta": {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu"},
     "models": {}}
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f} s]", *a, flush=True)


def save():
    tmp = OUT + ".tmp"
    with open(tmp, "w") as f:
        json.dump(R, f, indent=0)
    os.replace(tmp, OUT)


def load(model, L, n, d):
    if dev.type == "cpu":
        g = torch.Generator().manual_seed(L)
        return {l: {k: (0.02 * torch.randn((n, d) if k != "down" else (d, n), generator=g)).to(torch.bfloat16)
                    for k in I.MATS} for l in range(L)}
    from safetensors import safe_open
    from common.paths import snapshot
    snap = snapshot(f"Qwen/Qwen3-{model}")                          # under <POE_MODEL_CACHE>
    idx = json.load(open(os.path.join(snap, "model.safetensors.index.json")))["weight_map"]
    out = {}
    for l in range(L):
        out[l] = {}
        for name in I.MATS:
            key = f"model.layers.{l}.mlp.{name}_proj.weight"
            with safe_open(os.path.join(snap, idx[key]), framework="pt") as f:
                t = f.get_tensor(key)
            assert t.dtype == torch.bfloat16 and t.shape == ((n, d) if name != "down" else (d, n)), (key, t.shape)
            out[l][name] = t.to(dev)
    return out


def g1_bytes(W, gen, zbytes=4 << 20):
    # the same slice as inspect_v1.compress_stats (one draw of gen), extracted here so that compression can run in threads
    raw = W.contiguous().view(-1).view(torch.uint8)
    nb = raw.numel()
    zb = min(zbytes, nb) // 128 * 128
    off = int(torch.randint(0, (nb - zb) // 128 + 1, (1,), generator=gen)) * 128
    return raw[off:off + zb].cpu().numpy().tobytes()


def g1_stats(a, lbytes=1 << 20):
    lo, hi = a[0::2], a[1::2]
    lb = min(lbytes, len(a))
    return {"G1_zlib9": len(zlib.compress(a, 9)) / len(a), "G1_lzma": len(lzma.compress(a[:lb])) / lb,
            "G1_zlib9_planes": (len(zlib.compress(hi, 9)) + len(zlib.compress(lo, 9))) / len(a),
            "G1_zlib9_hi": len(zlib.compress(hi, 9)) / len(hi)}


def cross_group(Ts, Vs, Gsum, fps, gen):
    """v1 catalog's cross part (lines 440-464) on one group of 8 layers, plus R3x (same-neuron pairs skipped)."""
    c, tm = {}, {}

    def tick(k, t0):
        I.sync(dev); tm[k] = tm.get(k, 0.0) + time.time() - t0
    t0 = time.time(); c["E5_dup_units"] = I.duplicate_units(fps); tick("E5", t0)
    t0 = time.time(); c.update(I.r2_index_gram(Ts)); tick("R2", t0)
    t0 = time.time(); c.update(I.r6_frobenius(Ts, gen)); tick("R6", t0)
    t0 = time.time(); c.update(I.r7_subspaces(Vs, Gsum)); tick("R7", t0)
    P = None
    if c["R7_r0"]:
        _, V = torch.linalg.eigh(Gsum)
        P = V[:, -c["R7_r0"]:].float().contiguous()
    for tag, PP in (("raw", None), ("proj", P)):
        if tag == "proj" and PP is None:
            continue
        sfx = "" if tag == "raw" else "p"
        t0 = time.time(); Y = I.sketch_pool(Ts, gen, P=PP); tick(f"R3{sfx}", t0)
        t0 = time.time(); c.update(I.r3_pairs(Ts, Y, PP, tag="R3" + sfx)); tick(f"R3{sfx}", t0)
        if tag == "raw":
            t0 = time.time(); c.update(I.r3_pairs(Ts, Y, None, tag="R3x", skip_same_neuron=True)); tick("R3x", t0)
        t0 = time.time()
        c.update({k.replace("R4", "R4" + sfx): v for k, v in I.r4_omp(Ts, Y, gen, PP).items()})
        tick(f"R4{sfx}", t0)
        del Y
    t0 = time.time(); c.update(I.r3c_residual(Ts)); tick("R3c", t0)
    return c, tm


def run_model(model):
    L, n, d = MODELS[model]
    M = {"meta": {"L": L, "n": n, "d": d}, "tensor": {}, "layer": {}, "group": {}, "times": {}}
    R["models"][model] = M
    tm = M["times"]

    def tick(k, t0):
        I.sync(dev); tm[k] = tm.get(k, 0.0) + time.time() - t0
    t0 = time.time(); layers = load(model, L, n, d); tm["load"] = time.time() - t0
    log(model, "loaded", f"{tm['load']:.0f} s")
    t0 = time.time(); null = V2.mp_null(n, d, dev, rs=V2.RS2 + (1024,)); tick("null", t0)
    M["null"] = {str(r): v for r, v in null.items()}
    # the group partition (seeded): 32B fit = even layers, hold-out = odd layers; others all hold-out
    pg = torch.Generator().manual_seed({"32B": 3201, "14B": 1401, "8B": 801}[model])
    if model == "32B":
        sets = [("fit", [l for l in range(L) if l % 2 == 0]), ("hold", [l for l in range(L) if l % 2 == 1])]
    else:
        sets = [("hold", list(range(L)))]
    groups = []
    for role, ls in sets:
        p = [ls[i] for i in torch.randperm(len(ls), generator=pg).tolist()]
        for k in range(len(p) // 8):
            groups.append((role, sorted(p[8 * k:8 * k + 8])))
    gof = {l: gi for gi, (_, ls) in enumerate(groups) for l in ls}
    gen = torch.Generator().manual_seed(7001)
    pool = ThreadPoolExecutor(6)
    fut = {}
    Vs, fps = {}, {gi: [] for gi in range(len(groups))}
    Gs = {gi: None for gi in range(len(groups))}
    Gglob = None
    Lrows, Wup, Wdn = [], [], []
    for l in range(L):
        for name in I.MATS:
            W = layers[l][name]
            key = f"{l}:{name}"
            t0 = time.time(); st = I.element_stats(W, name); st["E_kurt_el"] = V2.elem_kurtosis(W); tick("E1-E4", t0)
            if l in gof:
                t0 = time.time(); fps[gof[l]].append(I.unit_fingerprints(W)); tick("E5", t0)
            t0 = time.time(); fut[key] = pool.submit(g1_stats, g1_bytes(W, gen)); tick("G1_extract", t0)
            t0 = time.time()
            s, V, Gn = I.spectral(W, name, gen, keep=256)
            tick("S1-S5", t0)
            st.update(s)
            t0 = time.time()
            E = V2.eshares(torch.linalg.eigvalsh(Gn), V2.RS2 + (1024,))
            Lg = V2.ledger_L(E, null, d)
            st.update({f"L_E{r}": v for r, v in E.items()})
            st.update({f"L_a{r}": v for r, v in Lg["a"].items()})
            st["L_s"], st["L_rstar"] = Lg["sL"], Lg["r_star"]
            rows = V2.lowrank_rows(I.nview(W, name), V, Lg["r_star"], null.get(Lg["r_star"], 0.0), d)
            st["L_sres"] = float(rows.mean())
            Lrows.append(rows.float())
            tick("L", t0)
            Vs[(l, name)] = V[:, :64].contiguous()
            Gglob = Gn if Gglob is None else Gglob + Gn
            if l in gof:
                gi = gof[l]
                Gs[gi] = Gn.clone() if Gs[gi] is None else Gs[gi] + Gn
            del Gn, V
            M["tensor"][key] = st
        t0 = time.time()
        lo = I.layer_relations(layers[l]["gate"], layers[l]["up"], layers[l]["down"])
        tick("R1+R5", t0)
        t0 = time.time()
        wo, su, sd = V2.within_layer(layers[l]["gate"], layers[l]["up"], layers[l]["down"])
        tick("W", t0)
        lo.update(wo)
        Wup.append(su.float()); Wdn.append(sd.float())
        M["layer"][str(l)] = lo
        if l % 8 == 7:
            log(f"  {model} layer {l} ({sum(tm.values()):.0f} s)")
    t0 = time.time()
    for key, f in fut.items():
        M["tensor"][key].update(f.result())
    tick("G1_wait", t0)
    # L, shared residual subspace: the global spectrum of all neuron vectors (mean of the normalised Grams)
    E = V2.eshares(torch.linalg.eigvalsh(Gglob / Gglob.diagonal().sum()), V2.RS2)
    nullg = {r: r / d for r in V2.RS2}
    Lg = V2.ledger_L(E, nullg, d)
    M["Lglob"] = {"E": {str(r): v for r, v in E.items()}, "a": {str(r): v for r, v in Lg["a"].items()},
                  "s": Lg["sL"], "r_star": Lg["r_star"]}
    del Gglob
    save()
    log(model, "per-tensor done", json.dumps({k: round(v, 1) for k, v in tm.items()}))
    # cross-tensor insurance on groups of 8
    Ts_all = [I.nview(layers[l][nm], nm) for l in range(L) for nm in I.MATS]
    for gi, (role, ls) in enumerate(groups):
        t0 = time.time()
        Ts = [I.nview(layers[l][nm], nm) for l in ls for nm in I.MATS]
        Vg = [Vs[(l, nm)] for l in ls for nm in I.MATS]
        c, ctm = cross_group(Ts, Vg, Gs[gi], fps[gi], gen)
        fps[gi] = None; Gs[gi] = None
        M["group"][str(gi)] = {"role": role, "layers": ls, "cross": c, "times": ctm}
        tick("cross_groups", t0)
        log(f"  {model} group {gi} {role} {ls} ({time.time() - t0:.0f} s)")
        save()
    del fps, Gs
    torch.cuda.empty_cache()
    # D: S6' on 2^20 sampled neuron vectors, pooled and per family
    M["D"] = {}
    for fam in ("pooled", "gate", "up", "down"):
        t0 = time.time()
        Tf = Ts_all if fam == "pooled" else [I.nview(layers[l][fam], fam) for l in range(L)]
        Xs = V2.sample_rows(Tf, DS, gen)
        M["D"][fam] = V2.s6p(Xs, gen, chunk=1 << 15)
        del Xs
        tick("S6p", t0)
        log(f"  {model} S6' {fam}: {M['D'][fam]}")
    save()
    torch.cuda.empty_cache()
    # X: over all tensors of the model
    t0 = time.time()
    xo, sX = V2.x_ledger(Ts_all, gen, log=log)
    tick("X", t0)
    for t, v in xo.pop("tensor").items():
        l, j = divmod(t, 3)
        M["tensor"][f"{l}:{I.MATS[j]}"].update(v)
    M["X"] = xo
    # per-neuron savings (resid form) as quantile bins over the whole model
    zeros = torch.zeros(L * n)
    M["bins"] = {"L": V2.qbins(torch.cat(Lrows)), "W": V2.qbins(torch.cat([torch.cat(Wup), torch.cat(Wdn), zeros])),
                 "X": V2.qbins(sX)}
    M["wall"] = time.time() - T0
    save()
    log(model, "done", json.dumps({k: round(v, 1) for k, v in tm.items()}))
    del layers, Ts_all, Vs
    torch.cuda.empty_cache()


def main():
    which = sys.argv[1:] or list(MODELS)
    log("start", which, R["meta"])
    for m in which:
        run_model(m)
    R["meta"]["wall"] = time.time() - T0
    save()
    log("all done")


if __name__ == "__main__":
    main()

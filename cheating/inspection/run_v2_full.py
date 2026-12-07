#!/usr/bin/env python3
"""Blue v2 inspection at full scale, timed on one H100: the whole v2 catalog (README.md, built in
inspect_v2.py and run_v2.py, thresholds from calib_v2.py) on the reference pipeline's synthetic originals:
128 layers x (gate, up, down) = 384 tensors, 50.33 G BF16 weights (memory_challenges/declared_table/README.md).

Originals: pipeline.synthetic_original, copied below (pipeline.py imports hidden_kernels, i.e. Triton modules, so it is
not imported here); every generated tensor is hashed with merkle.py and checked against the roots of
results/pipeline.jsonl. They do not fit in HBM with the working memory, so they are generated layer by layer and
regenerated wherever a check needs them again; generation is timed apart from inspection.

Scope (production):
  every tensor:   E1-E4 + element kurtosis, E5 fingerprints, G1 (CPU threads), S1-S5, L ledger (E_r, a_r, per-row)
  every layer:    R1 + R5 (insurance), W ledger
  16 groups of 8 layers (a random partition of the 128 layers from GROUP_SEED): run_v2.cross_group, i.e. E5, R2, R6,
                  R7, R3, R3x, R4 (+ R3p, R4p when R7 finds a shared subspace), R3c
  all 384:        Lglob (shared residual subspace), X ledger = R2x (same index, all other layers), R3x (all-pairs best
                  partner over all 9.83 M neuron vectors on the 1024-dim sketch, exact re-check), R4x (16-step OMP of
                  4,096 sampled vectors against the whole pool); per-neuron bins for the resid form
  not run:        S6' (dropped from v2 in both forms)
The X ledger is inspect_v2.x_ledger restructured for originals that are not resident (same arithmetic; the smoke run
checks it against x_ledger on 8 resident layers). R3x tile and R4x query chunk are 256 (x_ledger: 512) so that no
intermediate exceeds the 2.52e9 elements job 4683 ran (512 x 9.83 M would be 5.0e9).

  GPU (torch only):  python cheating/inspection/run_v2_full.py   (200 GB RAM)
                       full        (smoke: 8 layers, 1 group)
  CPU verdict:       CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 python cheating/inspection/run_v2_full.py eval [raw]
"""
import json
import math
import os
import resource
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
DT = os.path.join(os.path.dirname(os.path.dirname(HERE)), "memory_challenges", "declared_table")   # merkle.py, pipeline.py, results/pipeline.jsonl
sys.path.insert(0, HERE)
sys.path.insert(0, DT)

MATS = ("gate", "up", "down")
ORIG_SEED, STD = 20261111, 0.02          # pipeline.py: ORIG_SEED + 3 layer + j, N(0, 0.02^2) float32 on CUDA, -> BF16
N_, D_ = 25600, 5120
GROUP_SEED = 12816                       # the random partition of the layers into groups of 8
INSPECT_SEED = 7001                      # the inspection generator (as run_v2.py)
X_SEED = 7002                            # the X ledger's generator (sketch, R4x queries)
OUTS = {"full": os.path.join(HERE, "v2_full_raw.json"), "smoke": os.path.join(HERE, "logs", "blue2_full_smoke.json")}
PIPE = os.path.join(DT, "results", "pipeline.jsonl")
T00 = time.time()


def log(*a):
    print(f"[{time.time() - T00:7.1f} s]", *a, flush=True)


# ---------------- bookkeeping: generation, timers, phases, sampler ----------------
GEN = {"t": 0.0, "n": 0}
DEV = None


def sync():
    torch.cuda.synchronize()


def synth(l, j, dev):
    # = pipeline.synthetic_original(l, j, N, D, dev)
    shape = (N_, D_) if j < 2 else (D_, N_)
    g = torch.Generator(device=dev).manual_seed(ORIG_SEED + 3 * l + j)
    return (torch.randn(shape, generator=g, device=dev, dtype=torch.float32) * STD).to(torch.bfloat16)


def gen_tensor(l, j):
    sync(); t0 = time.time()
    W = synth(l, j, DEV)
    sync(); GEN["t"] += time.time() - t0; GEN["n"] += 1
    return W


class Clock:
    """Accumulates wall time per key with the generation time spent inside the window subtracted."""
    def __init__(self, tm):
        self.tm = tm

    def start(self):
        sync()
        return time.time(), GEN["t"]

    def stop(self, key, st):
        sync()
        w = time.time() - st[0] - (GEN["t"] - st[1])
        self.tm[key] = self.tm.get(key, 0.0) + w
        return w


def cpu_s():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


PH = {}


class Phase:
    def __init__(self, name):
        self.name = name

    def __enter__(self):
        sync()
        torch.cuda.reset_peak_memory_stats()
        self.t0, self.g0, self.n0, self.c0 = time.time(), GEN["t"], GEN["n"], cpu_s()
        return self

    def __exit__(self, *exc):
        sync()
        t1 = time.time()
        PH[self.name] = dict(t_start=self.t0, t_end=t1, wall=t1 - self.t0, generate=GEN["t"] - self.g0,
                             n_generated=GEN["n"] - self.n0, net=t1 - self.t0 - (GEN["t"] - self.g0),
                             cpu_process=cpu_s() - self.c0,
                             peak_alloc_GB=torch.cuda.max_memory_allocated() / 1e9,
                             peak_reserved_GB=torch.cuda.max_memory_reserved() / 1e9)
        log(f"phase {self.name}: " + json.dumps({k: round(v, 2) for k, v in PH[self.name].items() if not k.startswith("t_")}))
        return False


class Sampler(threading.Thread):
    """nvidia-smi (utilisation, memory used incl. context, power) and the process's VmRSS, once a second."""
    def __init__(self, uuid):
        super().__init__(daemon=True)
        self.uuid, self.rows, self.stop_ev = uuid, [], threading.Event()

    def run(self):
        while not self.stop_ev.is_set():
            t = time.time()
            row = [t, None, None, None, None]
            try:
                o = subprocess.run(["nvidia-smi", "-i", self.uuid, "--query-gpu=utilization.gpu,memory.used,power.draw",
                                    "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
                u, m, p = [x.strip() for x in o.stdout.strip().split(",")]
                row[1:4] = float(u), float(m), float(p)
            except Exception:
                pass
            try:
                for ln in open("/proc/self/status"):
                    if ln.startswith("VmRSS:"):
                        row[4] = int(ln.split()[1]) / 1e6          # GB
            except Exception:
                pass
            self.rows.append(row)
            self.stop_ev.wait(1.0)


# ---------------- gathering rows of the (virtual) table ----------------
def gather_virtual(idx, L, I):
    """Rows (neuron orientation, BF16) of the global indices idx = tensor * n + row of the table of 3L tensors, each
    tensor regenerated once per call."""
    out = torch.empty(idx.numel(), D_, dtype=torch.bfloat16, device=DEV)
    t, r = idx // N_, idx % N_
    for tt in torch.unique(t).tolist():
        l, j = divmod(tt, 3)
        T = I.nview(gen_tensor(l, j), MATS[j])
        mk = (t == tt).nonzero().flatten()
        out[mk] = T[r[mk]]
        del T
    return out


# ---------------- the X ledger, originals not resident ----------------
def x_streamed(L, genX, I, V2, tm, tile=256, qchunk=256, r2chunk=6400, qc_exact=1 << 20, q=4096, steps=16):
    """inspect_v2.x_ledger, same arithmetic, for a table that is not resident: R2x on slices of neuron indices of all
    tensors; R3x's sketch built tensor by tensor; the all-pairs search on the sketch as r3x_best; the exact re-checks of
    R3x and R4x on rows gathered from regenerated tensors."""
    n, d, m = N_, D_, 3 * L
    N = m * n
    ck = Clock(tm)
    # R2x: the same-index regression on all other layers, chunks of r2chunk neuron indices
    st = ck.start()
    R2 = torch.empty(n, m)
    k = m - 3
    for s in range(0, n, r2chunk):
        c = min(r2chunk, n - s)
        buf = torch.empty(m, c, d, dtype=torch.bfloat16, device=DEV)
        for l in range(L):
            for j, nm in enumerate(MATS):
                W = gen_tensor(l, j)
                buf[3 * l + j].copy_(I.nview(W, nm)[s:s + c])
                del W
        out, k = V2.r2_xlayer([buf[t] for t in range(m)])
        R2[s:s + c] = out
        del buf, out
    torch.cuda.empty_cache()
    log(f"   R2x done ({ck.stop('X_R2x', st):.1f} s net)")
    # R3x sketch (as inspect_v1.sketch_pool, s = 1024, P = None) and the per-row squared norms (X_R2's weights)
    st = ck.start()
    S = (torch.randn(d, 1024, generator=genX) / math.sqrt(1024)).to(DEV)
    Y = torch.empty(N, 1024, dtype=torch.bfloat16, device=DEV)
    wn = []
    for l in range(L):
        for j, nm in enumerate(MATS):
            X = I.nview(gen_tensor(l, j), nm)
            t = 3 * l + j
            for a in range(0, n, 8192):
                x = X[a:a + 8192].float()
                y = (x / x.norm(dim=1, keepdim=True).clamp_min(1e-30)) @ S
                Y[t * n + a:t * n + a + x.shape[0]] = (y / y.norm(dim=1, keepdim=True).clamp_min(1e-30)).to(torch.bfloat16)
            wn.append(X.float().pow(2).sum(1).double().cpu())
            del X
    log(f"   R3x sketch done ({ck.stop('X_R3x_sketch', st):.1f} s net)")
    # R3x all-pairs search (inspect_v2.r3x_best, first part)
    st = ck.start()
    arg = torch.empty(N, dtype=torch.long, device=DEV)
    nt = (N + tile - 1) // tile
    for it, s in enumerate(range(0, N, tile)):
        C = Y[s:s + tile] @ Y.T
        C.abs_()
        kk = C.shape[0]
        lay = torch.arange(s, s + kk, device=DEV) // (3 * n)
        for l in torch.unique(lay).tolist():
            rows = (lay == l).nonzero().flatten()
            C[rows[0]:rows[-1] + 1, 3 * n * l:3 * n * (l + 1)] = 0
        arg[s:s + kk] = C.argmax(1)
        del C
        if (it + 1) % max(1, nt // 10) == 0:
            sync(); log(f"   R3x search {it + 1}/{nt} tiles ({time.time() - st[0]:.0f} s)")
    log(f"   R3x search done ({ck.stop('X_R3x_search', st):.1f} s net)")
    # R4x OMP on the sketch (inspect_v2.r4x_omp, first part)
    st = ck.start()
    qi_all = torch.randperm(N, generator=genX)[:q].to(DEV)
    sels = []
    for c0 in range(0, q, qchunk):
        qi = qi_all[c0:c0 + qchunk]
        qs = Y[qi].float()
        r = qs.clone()
        ar = torch.arange(qi.numel(), device=DEV)
        lay = qi // (3 * n)
        sel = []
        for kq in range(steps):
            C = r.to(torch.bfloat16) @ Y.T
            C.abs_()
            cols = (lay[:, None] * 3 * n + torch.arange(3 * n, device=DEV)[None, :])
            C.scatter_(1, cols, 0)
            for p in sel:
                C[ar, p] = 0
            sel.append(C.argmax(1))
            del C
            A = Y[torch.stack(sel, 1)].float()
            Gm = A @ A.transpose(1, 2) + 1e-6 * torch.eye(kq + 1, device=DEV)
            coef = torch.linalg.solve(Gm, A @ qs.unsqueeze(2))
            r = qs - (coef.transpose(1, 2) @ A).squeeze(1)
        sels.append(torch.stack(sel, 1))
    log(f"   R4x OMP done ({ck.stop('X_R4x_omp', st):.1f} s net)")
    del Y
    torch.cuda.empty_cache()
    # R3x exact re-check of every vector against its best sketch partner (r3x_best, second part)
    st = ck.start()
    exact = torch.empty(N, dtype=torch.float32)
    for s in range(0, N, qc_exact):
        i = torch.arange(s, min(N, s + qc_exact), device=DEV)
        rows = gather_virtual(torch.cat([i, arg[i]]), L, I)
        A, B = rows[:i.numel()], rows[i.numel():]
        for u in range(0, i.numel(), 65536):
            v = min(i.numel(), u + 65536)
            exact[s + u:s + v] = I._rowcos(A[u:v].float(), B[u:v].float()).cpu()
        del rows, A, B
    torch.cuda.empty_cache()
    log(f"   R3x exact done ({ck.stop('X_R3x_exact', st):.1f} s net)")
    # R4x exact re-fit at k = 16 (r4x_omp, second part)
    st = ck.start()
    sel_all = torch.cat(sels)
    rows = gather_virtual(torch.cat([qi_all, sel_all.flatten()]), L, I)
    Xq_all, Xa_all = rows[:q], rows[q:].view(q, steps, d)
    out = []
    for c0 in range(0, q, qchunk):
        Xq = Xq_all[c0:c0 + qchunk].double()
        Xa = Xa_all[c0:c0 + qchunk].double()
        Gm = Xa @ Xa.transpose(1, 2) + 1e-12 * torch.eye(steps, device=DEV, dtype=torch.float64)
        coef = torch.linalg.solve(Gm, Xa @ Xq.unsqueeze(2))
        res = Xq - (coef.transpose(1, 2) @ Xa).squeeze(1)
        out.append((1 - res.pow(2).sum(1) / Xq.pow(2).sum(1)).float().cpu())
    R4, qi = torch.cat(out), qi_all.cpu()
    del rows, Xq_all, Xa_all
    log(f"   R4x re-fit done ({ck.stop('X_R4x_refit', st):.1f} s net)")
    # combine (inspect_v2.x_ledger)
    st = ck.start()
    best = exact
    a2 = V2.adj(R2.t().reshape(-1), k / d)
    nul3 = V2.r3x_null(N, d)
    a3 = V2.adj(best.double().pow(2), nul3)
    aX = torch.maximum(a2, a3)
    sX = V2.bits(aX)
    a4 = V2.adj(R4.double(), min(0.9, V2.R4_NULL16 * 5120 / d))
    qq = qi.long()
    delta_bits = float((V2.bits(torch.maximum(aX[qq], a4)) - sX[qq]).mean())
    delta_a = float((torch.maximum(aX[qq], a4) - aX[qq]).mean())
    o = {"tensor": {}, "R3x_null": nul3, "R2x_nreg": k, "R4x_mean": float(R4.mean()), "R4x_a_mean": float(a4.mean()),
         "delta_a_R4": delta_a, "delta_bits_R4": delta_bits, "R2x_a_mean": float(a2.mean()), "R3x_a_mean": float(a3.mean()),
         "R2x_max": float(R2.max()), "R3x_max": float(best.max()),
         "R3x_count05": int((best > 0.5).sum()), "R2x_count05": int((R2 > 0.5).sum())}
    for t in range(m):
        w = wn[t]
        at = aX[t * n:(t + 1) * n]
        Rb = float((w * at).sum() / w.sum()) + delta_a
        o["tensor"][t] = {"X_R2": Rb, "X_s": V2.bits(Rb), "X_sres": float(sX[t * n:(t + 1) * n].mean()) + delta_bits,
                          "X_R2_noR4": Rb - delta_a}
    ck.stop("X_combine", st)
    return o, sX


# ---------------- the GPU job ----------------
def run(mode):
    global DEV
    import inspect_v1 as I
    import inspect_v2 as V2
    import run_v2 as RV          # g1_bytes, g1_stats, cross_group (torch only)
    import merkle as MK          # plain torch BLAKE2s (memory_challenges/declared_table/merkle.py)
    DEV = torch.device("cuda")
    assert torch.cuda.is_available()
    L = 128 if mode == "full" else 8
    out_path = OUTS[mode]
    n, d = N_, D_
    props = torch.cuda.get_device_properties(0)
    try:
        uuid = str(props.uuid)
        uuid = uuid if uuid.startswith("GPU-") else "GPU-" + uuid
    except Exception:
        uuid = "0"
    smp = Sampler(uuid)
    smp.start()
    R = {"meta": {"mode": mode, "L": L, "n": n, "d": d, "torch": torch.__version__, "gpu": props.name, "gpu_uuid": uuid,
                  "job": os.environ.get("SLURM_JOB_ID", "local"), "host": os.uname().nodename,
                  "cpus": len(os.sched_getaffinity(0)), "start_unix": T00,
                  "seeds": {"originals": "20261111 + 3 layer + j", "groups": GROUP_SEED, "inspect": INSPECT_SEED,
                            "X": X_SEED}}}
    M = {"meta": {"L": L, "n": n, "d": d}, "tensor": {}, "layer": {}, "group": {}, "times": {}}
    R["model"] = M
    tm = M["times"]
    ck = Clock(tm)

    def save():
        R["phases"] = PH
        R["gen"] = dict(GEN)
        tmp = out_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(R, f, indent=0)
        os.replace(tmp, out_path)

    ref = json.loads(open(PIPE).readline())["roots"]
    log("start", mode, R["meta"])
    # warm-up outside every timer: CUDA context, cuBLAS / cuSOLVER handles (not part of the inspection)
    with Phase("warmup"):
        x = torch.randn(4096, 512, device=DEV, dtype=torch.float64)
        torch.linalg.eigh(x.T @ x); torch.linalg.inv(x.T @ x + torch.eye(512, device=DEV, dtype=torch.float64))
        (x.float().to(torch.bfloat16) @ x.float().to(torch.bfloat16).T).abs_().argmax(1)
        del x
        gen_tensor(0, 0)
    GEN["t"], GEN["n"] = 0.0, 0
    # the partition into groups of 8 (seeded); smoke: the 8 layers are one group
    pg = torch.Generator().manual_seed(GROUP_SEED)
    p = torch.randperm(L, generator=pg).tolist()
    groups = [sorted(p[8 * k:8 * k + 8]) for k in range(L // 8)]
    gof = {l: gi for gi, ls in enumerate(groups) for l in ls}
    R["meta"]["groups"] = groups
    gen = torch.Generator().manual_seed(INSPECT_SEED)

    # ---------- phase 1: per tensor and per layer ----------
    with Phase("per_tensor"):
        st = ck.start(); null = V2.mp_null(n, d, DEV, rs=V2.RS2 + (1024,)); ck.stop("null", st)
        M["null"] = {str(r): v for r, v in null.items()}
        pool = ThreadPoolExecutor(6)
        g1cpu = []

        def g1_timed(a):
            c0 = time.thread_time()
            o = RV.g1_stats(a)
            g1cpu.append(time.thread_time() - c0)
            return o
        fut = {}
        Vs, fps = {}, {gi: [] for gi in range(len(groups))}
        Gs = {gi: None for gi in range(len(groups))}
        Gglob = None
        Lrows, Wup, Wdn = [], [], []
        vroots, vtime = [], 0.0
        for l in range(L):
            layer = {nm: gen_tensor(l, j) for j, nm in enumerate(MATS)}
            sync(); t0 = time.time()
            for j, nm in enumerate(MATS):
                vroots.append(MK.tensor_root(layer[nm]))
            sync(); vtime += time.time() - t0
            for name in MATS:
                W = layer[name]
                key = f"{l}:{name}"
                s0 = ck.start(); stt = I.element_stats(W, name); stt["E_kurt_el"] = V2.elem_kurtosis(W); ck.stop("E1-E4", s0)
                s0 = ck.start(); fps[gof[l]].append(I.unit_fingerprints(W)); ck.stop("E5", s0)
                s0 = ck.start(); fut[key] = pool.submit(g1_timed, RV.g1_bytes(W, gen)); ck.stop("G1_extract", s0)
                s0 = ck.start()
                s, V, Gn = I.spectral(W, name, gen, keep=256)
                ck.stop("S1-S5", s0)
                stt.update(s)
                s0 = ck.start()
                E = V2.eshares(torch.linalg.eigvalsh(Gn), V2.RS2 + (1024,))
                Lg = V2.ledger_L(E, null, d)
                stt.update({f"L_E{r}": v for r, v in E.items()})
                stt.update({f"L_a{r}": v for r, v in Lg["a"].items()})
                stt["L_s"], stt["L_rstar"] = Lg["sL"], Lg["r_star"]
                rows = V2.lowrank_rows(I.nview(W, name), V, Lg["r_star"], null.get(Lg["r_star"], 0.0), d)
                stt["L_sres"] = float(rows.mean())
                Lrows.append(rows.float())
                ck.stop("L", s0)
                s0 = ck.start()
                Vs[(l, name)] = V[:, :64].contiguous()
                Gglob = Gn if Gglob is None else Gglob + Gn
                gi = gof[l]
                Gs[gi] = Gn.clone() if Gs[gi] is None else Gs[gi] + Gn
                ck.stop("Gram_accumulate", s0)
                del Gn, V
                M["tensor"][key] = stt
            s0 = ck.start(); lo = I.layer_relations(layer["gate"], layer["up"], layer["down"]); ck.stop("R1+R5", s0)
            s0 = ck.start(); wo, su, sd = V2.within_layer(layer["gate"], layer["up"], layer["down"]); ck.stop("W", s0)
            lo.update(wo)
            Wup.append(su.float()); Wdn.append(sd.float())
            M["layer"][str(l)] = lo
            del layer, W
            if l % 8 == 7:
                log(f"  layer {l} ({sum(tm.values()):.0f} s net, {GEN['t']:.1f} s generation)")
        s0 = ck.start()
        for key, f in fut.items():
            M["tensor"][key].update(f.result())
        ck.stop("G1_wait", s0)
        pool.shutdown()
        tm["G1_cpu_threads"] = sum(g1cpu)
        s0 = ck.start()
        E = V2.eshares(torch.linalg.eigvalsh(Gglob / Gglob.diagonal().sum()), V2.RS2)
        Lg = V2.ledger_L(E, {r: r / d for r in V2.RS2}, d)
        M["Lglob"] = {"E": {str(r): v for r, v in E.items()}, "a": {str(r): v for r, v in Lg["a"].items()},
                      "s": Lg["sL"], "r_star": Lg["r_star"]}
        del Gglob
        ck.stop("Lglob", s0)
    # root check (provenance, not inspection: subtracted from the phase's net time below)
    PH["per_tensor"]["verify_roots"] = vtime
    PH["per_tensor"]["net"] -= vtime
    got = [r.hex() for r in vroots]
    want = ref["originals"][:3 * L]
    R["roots"] = {"checked": len(got), "mismatch": sum(a != b for a, b in zip(got, want)), "verify_s": vtime}
    if mode == "full":
        R["roots"]["top"] = MK.top_root(vroots).hex()
        R["roots"]["top_match"] = R["roots"]["top"] == ref["originals_top"]
    log("roots:", R["roots"])
    assert R["roots"]["mismatch"] == 0, "generated originals differ from the pipeline's"
    save()

    # ---------- phase 2: cross-tensor insurance on the groups of 8 ----------
    with Phase("groups"):
        for gi, ls in enumerate(groups):
            lay = {l: {nm: gen_tensor(l, j) for j, nm in enumerate(MATS)} for l in ls}
            Ts = [I.nview(lay[l][nm], nm) for l in ls for nm in MATS]
            Vg = [Vs[(l, nm)] for l in ls for nm in MATS]
            s0 = ck.start()
            c, ctm = RV.cross_group(Ts, Vg, Gs[gi], fps[gi], gen)
            w = ck.stop("cross_groups", s0)
            fps[gi] = None; Gs[gi] = None
            M["group"][str(gi)] = {"layers": ls, "cross": c, "times": ctm}
            for kk, v in ctm.items():
                tm["cross:" + kk] = tm.get("cross:" + kk, 0.0) + v
            del lay, Ts, Vg
            log(f"  group {gi} {ls} ({w:.1f} s net) R7_r0 {c.get('R7_r0')}")
        del fps, Gs, Vs
        torch.cuda.empty_cache()
    save()

    # ---------- phase 3: the X ledger over all tensors ----------
    if mode == "smoke":
        # equivalence: inspect_v2.x_ledger on the 24 resident tensors against x_streamed, same generator and shapes
        lay = {l: {nm: synth(l, j, DEV) for j, nm in enumerate(MATS)} for l in range(L)}
        Ts = [I.nview(lay[l][nm], nm) for l in range(L) for nm in MATS]
        t0 = time.time()
        xr, sXr = V2.x_ledger(Ts, torch.Generator().manual_seed(X_SEED), log=log, tile=256)
        sync(); R["smoke_ref_x_ledger_s"] = time.time() - t0
        del lay, Ts
        torch.cuda.empty_cache()
    with Phase("X"):
        xo, sX = x_streamed(L, torch.Generator().manual_seed(X_SEED), I, V2, tm,
                            qchunk=512 if mode == "smoke" else 256)
        s0 = ck.start()
        for t, v in xo.pop("tensor").items():
            l, j = divmod(t, 3)
            M["tensor"][f"{l}:{MATS[j]}"].update(v)
        M["X"] = xo
        zeros = torch.zeros(L * n)
        M["bins"] = {"L": V2.qbins(torch.cat(Lrows)), "W": V2.qbins(torch.cat([torch.cat(Wup), torch.cat(Wdn), zeros])),
                     "X": V2.qbins(sX)}
        ck.stop("bins", s0)
    if mode == "smoke":
        dif = {"X_R2": 0.0, "X_s": 0.0, "X_sres": 0.0}
        for t, v in xr["tensor"].items():
            l, j = divmod(t, 3)
            for kk in dif:
                dif[kk] = max(dif[kk], abs(v[kk] - M["tensor"][f"{l}:{MATS[j]}"][kk]))
        scal = {kk: (xr[kk], M["X"][kk]) for kk in ("R2x_max", "R3x_max", "R4x_mean", "delta_a_R4", "delta_bits_R4",
                                                     "R2x_a_mean", "R3x_a_mean", "R3x_count05", "R2x_count05")}
        R["smoke_equivalence"] = {"max_abs_diff_per_tensor": dif, "scalars_ref_vs_streamed": scal,
                                  "sX_max_abs_diff": float((sXr - sX).abs().max())}
        log("smoke equivalence:", R["smoke_equivalence"])
    smp.stop_ev.set(); smp.join(timeout=15)
    R["sampler"] = smp.rows
    R["host"] = {"ru_maxrss_GB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
                 "cpu_process_s": cpu_s()}
    R["meta"]["wall"] = time.time() - T00
    for name, ph in PH.items():
        rows = [r for r in smp.rows if ph["t_start"] <= r[0] <= ph["t_end"] and r[1] is not None]
        if rows:
            ph["smi_util_mean"] = sum(r[1] for r in rows) / len(rows)
            ph["smi_mem_used_max_GB"] = max(r[2] for r in rows) * 1.048576e-3
            ph["smi_power_mean_W"] = sum(r[3] for r in rows) / len(rows)
            ph["smi_samples"] = len(rows)
    save()
    log("times (net of generation):", json.dumps({k: round(v, 1) for k, v in tm.items()}))
    log("done; generation", json.dumps(GEN), "host", R["host"])


# ---------------- CPU: the verdict ----------------
def evaluate(path):
    w0, c0 = time.time(), time.process_time()
    R = json.load(open(path))
    M = R["model"]
    import calib_v2 as C2
    TH = json.load(open(os.path.join(HERE, "v2_thresholds.json")))
    V1TH = json.load(open(os.path.join(HERE, "v1_thresholds.json")))
    meta, null = M["meta"], M["null"]
    fires, near, near_gap, used, ntest = [], [], [], set(), 0
    closest, closest_gap = {}, {}

    def null_ref(scope, fam, key, th):
        # the Gaussian reference of a statistic: 0 for null-normalised statistics and counts, else v1's measured mean
        # over synthetic Gaussian originals (v1_thresholds.json "null"), if there is one
        if th["dir"] in ("count", "hard") or C2.is_norm(key):
            return 0.0
        v1 = V1TH.get(f"{scope}|{fam}|{key}")
        if v1 and v1.get("null"):
            return sum(v1["null"]) / len(v1["null"])
        return None

    def test(scope, fam, key, v, where):
        nonlocal ntest
        name = f"{scope}|{fam}|{key}"
        th = TH.get(name)
        if th is None or isinstance(v, bool) or not isinstance(v, (int, float)):
            return
        ntest += 1
        used.add(name)
        x = C2.norm(scope, key, v, meta, null)
        f = C2.fails(th, x)
        mg = C2.margin(th, x)
        tau = th["tau"]
        rel = mg / abs(tau) if tau else None
        nr = null_ref(scope, fam, key, th)
        gap = (x - nr) / (tau - nr) if nr is not None and tau != nr else None     # 0 at the null, 1 at the threshold
        rec = dict(stat=name, where=where, value=v, normalised=x, tau=tau, dir=th["dir"], margin=mg, rel_margin=rel,
                   null_ref=nr, gap_fraction=gap, widened=th.get("widened", False))
        if f:
            fires.append(rec)
        else:
            if rel is not None and rel <= 0.2:
                near.append(rec)
            if gap is not None and gap >= 0.8:
                near_gap.append(rec)
        if rel is not None and (name not in closest or rel < closest[name]["rel_margin"]):
            closest[name] = rec
        if gap is not None and (name not in closest_gap or gap > closest_gap[name]["gap_fraction"]):
            closest_gap[name] = rec
    for tk, s in M["tensor"].items():
        fam = tk.split(":")[1]
        for k, v in s.items():
            test("tensor", fam, k, v, tk)
    for l, s in M["layer"].items():
        for k, v in s.items():
            test("layer", "-", k, v, f"layer {l}")
    for gi, g in M["group"].items():
        for k, v in g["cross"].items():
            test("cross", "-", k, v, f"group {gi} {g['layers']}")
    unused = sorted(set(TH) - used)
    led = {}
    for typ in C2.TYPES:
        for chal in ("sparse", "bulk"):
            for m in C2.MARG:
                led[f"{typ}|{chal}|{int(100 * m)}"] = C2.ledger(M, typ, chal, m)
    sp5 = {k: v for k, v in led.items() if k.endswith("|sparse|5")}
    led_pass = all(v["total"] <= C2.TARGET for v in sp5.values())
    led_near = {k: v["total"] for k, v in led.items() if v["total"] >= 0.8 * C2.TARGET}
    V = {"insurance": {"values_tested": ntest, "statistics_used": len(used), "thresholds_total": len(TH),
                       "thresholds_without_value": unused, "fires": fires, "within_20pct": near,
                       "within_20pct_by_stat": {s: dict(n=sum(r["stat"] == s for r in near), min_rel=closest[s]["rel_margin"],
                                                        max_gap=closest_gap.get(s, {}).get("gap_fraction"))
                                                for s in sorted(set(r["stat"] for r in near))},
                       "within_20pct_of_null_gap": near_gap,
                       "closest_per_statistic": sorted(closest.values(), key=lambda r: r["rel_margin"])[:25],
                       "largest_gap_per_statistic": sorted(closest_gap.values(), key=lambda r: -r["gap_fraction"])[:25]},
         "ledger": led, "ledger_pass_sparse_5": led_pass, "ledger_within_20pct_of_cap": led_near,
         "pass": (not fires) and led_pass,
         "eval_cpu_s": None, "eval_wall_s": None}
    V["eval_cpu_s"], V["eval_wall_s"] = time.process_time() - c0, time.time() - w0
    R["verdict"] = V
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(R, f, indent=0)
    os.replace(tmp, path)
    print(f"insurance: {ntest} values of {len(used)} statistics ({len(TH)} thresholds; without a value: {unused})")
    print(f"  fires: {len(fires)}; within 20% of |tau|: {len(near)} values; within 20% of the null-to-tau gap: {len(near_gap)}")
    for r in fires + near_gap:
        print("   ", r["stat"], r["where"], f"v {r['normalised']:.5g} tau {r['tau']:.5g} gap {r['gap_fraction']}")
    print("  within 20% of |tau|, by statistic (n values, smallest rel margin, largest gap fraction):")
    for s, x in V["insurance"]["within_20pct_by_stat"].items():
        print(f"    {s:40s} {x['n']:4d} {x['min_rel']:.2e} {x['max_gap']}")
    print("  largest null-to-tau gap fraction per statistic:")
    for r in V["insurance"]["largest_gap_per_statistic"][:15]:
        print(f"    {r['stat']:40s} {r['where']:28s} norm {r['normalised']:.5g} null {r['null_ref']:.5g} tau {r['tau']:.5g} "
              f"gap {r['gap_fraction']:.3f}")
    print("ledger, % of the total (S_L / S_W / S_X = total):")
    for k, v in led.items():
        print(f"  {k:22s} {100 * v['S_L']:.5f} / {100 * v['S_W']:.5f} / {100 * v['S_X']:.5f} = {100 * v['total']:.5f}"
              f"  f_L {v['f_L']} f_W {v['f_W']} f_X {v['f_X']} r_max {v['r_max']}")
    print("ledger pass (v1_sparse, 5%, every type):", led_pass, "; within 20% of the cap:", led_near)
    print("PASS" if V["pass"] else "FAIL", f"(eval {V['eval_cpu_s']:.1f} s CPU, {V['eval_wall_s']:.1f} s wall)")


if __name__ == "__main__":
    a = sys.argv[1:] or ["smoke"]
    if a[0] == "eval":
        evaluate(a[1] if len(a) > 1 else OUTS["full"])
    elif a[0] in ("full", "smoke"):
        run(a[0])
    else:
        print(__doc__)

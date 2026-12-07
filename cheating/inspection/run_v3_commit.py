#!/usr/bin/env python3
"""Runner of the defender's inspection v3 (README.md), on committed originals supplied by
a provider module, at full scale on one H100. Prints ACCEPT or REJECT.

Inspection v3 = the whole v2 catalog at full scale (run_v2_full.py's scope: every tensor, every layer, 16 groups of 8
layers, the X ledger over all 384 tensors), with inspect_v3.l_record (per-tensor neuron bins) and the exact zero
count; every statistic tested at its v3 threshold (v3_thresholds.json, calib_v3.fails); v3's ledger (calib_v3.ledger:
each tensor charged at its own rank, exact resid LP over the per-tensor bins); ACCEPT iff no statistic fires and the
ledger total is <= 0.1% at v1_sparse, 5% margin, for every transform type (as calib_v3.verify_full).

Provider: ONE Python file defining original(l, j, device) -> the torch.bfloat16 tensor of layer l (j: 0 gate, 1 up,
2 down) on that CUDA device, deterministically; gate, up (25600, 5120), down (5120, 25600). device is
torch.device("cuda") (default) or the string "cuda" (--device-arg str). The file is loaded in place by path through
importlib (spec_from_file_location: __file__ is its own path, its directory is not touched and not put on sys.path,
the module is registered in sys.modules); it is read once and hashed (sha256), and exactly those bytes are compiled
and executed (no bytecode cache is read or written). With --sha256 a different hash refuses the run before any code of
the provider runs. Every tensor received is checked (exact type torch.Tensor, dtype, shape, device) and fingerprinted;
each later regeneration (about 18 per tensor) must have the same fingerprint. Any failure: "ERROR (no verdict)",
exit 2. "gaussian" = this file as the provider: its original() wraps pipeline.synthetic_original.

Reused by import, unchanged: run_v2_full (gen_tensor, x_streamed, gather_virtual, Clock, Phase, log, seeds; its
tensor source run_v2_full.synth is rebound at run time to the checked provider), run_v2 (G1, cross_group),
inspect_v1/v2/v3, merkle, calib_v2/v3. Copied (run_v2_full.run is wired to its own generator and to v2): phases 1-3
of run_v2_full.run, with l_record and the zero count added, and the verdict loop of calib_v3.verify_full.

  GPU:  python cheating/inspection/run_v3_commit.py   (200 GB RAM)
                       inspect <provider.py|gaussian> [--sha256 HEX] [--layers N] \
          [--device-arg torch|str] --out <json>
  CPU:  python cheating/inspection/run_v3_commit.py eval <raw.json> [--out <json>]   verdict from saved statistics
        python cheating/inspection/run_v3_commit.py compare <a.json> <b.json>        statistic differences
        CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 python cheating/inspection/run_v3_commit.py test
"""
import argparse
import hashlib
import json
import os
import sys
import importlib.util
import time
from concurrent.futures import ThreadPoolExecutor

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
DT = os.path.join(os.path.dirname(os.path.dirname(HERE)), "memory_challenges", "declared_table")   # merkle.py, pipeline.py, results/pipeline.jsonl
REPO = os.path.dirname(os.path.dirname(HERE))
for _p in (DT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import run_v2_full as R2F  # noqa: E402

MATS, N_, D_, LAYERS = R2F.MATS, R2F.N_, R2F.D_, 128
TH_PATH = os.path.join(HERE, "v3_thresholds.json")
PIPE = os.path.join(DT, "results", "pipeline.jsonl")
_I, _D = "cheating/inspection/", "memory_challenges/declared_table/"     # repository-relative; their sha256 go into the output
SOURCES = [_I + f for f in ("inspect_v1.py", "inspect_v2.py", "inspect_v3.py", "run_v2.py", "run_v2_full.py", "calib_v1.py",
                             "calib_v2.py", "calib_v3.py", "v3_thresholds.json", "v2_thresholds.json", "run_v3_commit.py",
                             "model.py", "designs/v1_sparse.json", "designs/v1_bulk.json")] + [_D + "merkle.py", _D + "pipeline.py"]


def original(l, j, device):
    """The built-in provider ("gaussian"): the pipeline's seeded Gaussian originals."""
    import pipeline
    return pipeline.synthetic_original(l, j, device=device)


# ---------------- the provider: load by path, check every tensor ----------------
class ProviderError(Exception):
    pass


class Refused(Exception):
    pass


def sha256_file(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def load_provider(path, expect=None):
    path = os.path.abspath(path)
    with open(path, "rb") as f:
        src = f.read()
    sha = hashlib.sha256(src).hexdigest()
    if expect and sha != expect.strip().lower():
        raise Refused(f"provider {path}: sha256 {sha} differs from the expected {expect}; not run")
    # importlib's module for the file, in place (its __file__, __spec__, __loader__; registered in sys.modules so that
    # dataclasses, pickle and typing work); executed from the hashed bytes, not through the loader, so that no stale
    # __pycache__ can run instead and nothing is written next to the provider
    spec = importlib.util.spec_from_file_location("commit_provider", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["commit_provider"] = mod
    try:
        exec(compile(src, path, "exec", dont_inherit=True), mod.__dict__)
    except Exception as e:
        raise ProviderError(f"provider {path} failed to load: {type(e).__name__}: {e}") from e
    fn = mod.__dict__.get("original")
    if not callable(fn):
        raise ProviderError(f"provider {path} defines no callable original(l, j, device)")
    return fn, dict(path=path, sha256=sha, expected_sha256=expect, pinned=bool(expect))


def new_imports(before):
    """Modules imported since `before` whose files lie outside the Python install (the provider's own imports)."""
    imp = {}
    for name in sorted(set(sys.modules) - before):
        f = getattr(sys.modules.get(name), "__file__", None) or ""
        if f and os.path.isfile(f) and not f.startswith((sys.prefix, sys.base_prefix)):
            imp[name] = [f, sha256_file(f)]
    return imp


def shape_of(j, n=N_, d=D_):
    return (n, d) if j < 2 else (d, n)


_FPW = {}


def fingerprint(W):
    """Two random weighted sums of the BF16 bit patterns (int16 x odd int < 2^20, summed in int64: exact, no
    overflow at 2^27 elements). Any single changed element changes both."""
    x = W.reshape(-1).view(torch.int16)
    key = (x.numel(), str(x.device))
    if key not in _FPW:
        g = torch.Generator(device=x.device).manual_seed(int.from_bytes(os.urandom(8), "little") >> 1)
        _FPW[key] = [torch.randint(0, 1 << 19, (x.numel(),), generator=g, device=x.device, dtype=torch.int32) * 2 + 1
                     for _ in range(2)]
    out = []
    for w in _FPW[key]:
        acc = torch.zeros((), dtype=torch.int64, device=x.device)
        for a in range(0, x.numel(), 1 << 24):
            acc += (x[a:a + (1 << 24)].to(torch.int64) * w[a:a + (1 << 24)]).sum()
        out.append(int(acc))
    return tuple(out)


class Provider:
    """Wraps original(): every tensor received is checked and fingerprinted; regenerations must match the first."""
    def __init__(self, fn, dev, n=N_, d=D_, arg=None):
        self.fn, self.dev, self.n, self.d = fn, dev, n, d
        self.arg = dev if arg is None else arg          # what original() receives: dev, or its string form
        self.fp, self.calls, self.t_check = {}, 0, 0.0

    def __call__(self, l, j, _dev=None):
        try:
            W = self.fn(l, j, self.arg)
        except Exception as e:
            raise ProviderError(f"original({l}, {j}) raised {type(e).__name__}: {e}") from e
        t0 = time.time()
        if type(W) is not torch.Tensor:
            raise ProviderError(f"original({l}, {j}) returned {type(W).__name__}, not a plain torch.Tensor")
        want = shape_of(j, self.n, self.d)
        if W.dtype != torch.bfloat16 or tuple(W.shape) != want:
            raise ProviderError(f"original({l}, {j}) ({MATS[j]}): got {W.dtype} {tuple(W.shape)}, "
                                f"expected torch.bfloat16 {want}")
        cur = torch.cuda.current_device() if self.dev.type == "cuda" else None
        if W.device.type != self.dev.type or W.device.index != cur:
            raise ProviderError(f"original({l}, {j}) is on {W.device}, expected {self.dev.type}:{cur}")
        W = W.detach().contiguous()
        f = fingerprint(W)
        if self.fp.setdefault((l, j), f) != f:
            raise ProviderError(f"original({l}, {j}) is not deterministic: its content differs from the first call")
        self.calls += 1
        self.t_check += time.time() - t0
        return W


def snapshot(objs):
    """ids of the callables of the inspection modules and of torch, taken before the provider runs: a provider that
    rebinds any of them (in-process monkeypatching) is detected at the end."""
    return {(lab, k): id(v) for lab, o in objs.items() for k, v in list(vars(o).items()) if callable(v)}


def changed(objs, snap):
    return sorted(f"{lab}.{k}" for (lab, k), i in snap.items() if id(vars(objs[lab]).get(k)) != i)


# ---------------- the GPU run ----------------
def inspect(a):
    t_start = time.time()
    L = a.layers
    if not (8 <= L <= LAYERS and L % 8 == 0):
        raise SystemExit("--layers must be a multiple of 8 in [8, 128]")
    path = os.path.abspath(__file__) if a.provider == "gaussian" else a.provider
    import inspect_v1 as I
    import inspect_v2 as V2
    import inspect_v3 as I3
    import run_v2 as RV
    import merkle as MK
    import calib_v2 as C2
    import calib_v3 as C3
    import model as MD
    import torch._dynamo  # noqa: F401  (rewraps torch.manual_seed on import, e.g. via triton: before the snapshot)
    assert torch.cuda.is_available(), "inspect needs a GPU (run it on a GPU node)"
    DEV = torch.device("cuda")
    before = set(sys.modules)
    fn, pinfo = load_provider(path, a.sha256)        # Refused before any provider code runs
    prov = Provider(fn, DEV, arg="cuda" if a.device_arg == "str" else DEV)
    R2F.DEV, R2F.synth = DEV, prov                    # run_v2_full.gen_tensor -> synth(l, j, DEV) -> the provider
    objs = {"inspect_v1": I, "inspect_v2": V2, "inspect_v3": I3, "run_v2": RV, "run_v2_full": R2F, "merkle": MK,
            "calib_v2": C2, "calib_v3": C3, "model": MD, "json": json, "torch": torch, "torch.linalg": torch.linalg,
            "torch.fft": torch.fft, "torch.Tensor": torch.Tensor,
            "torch._C.TensorBase": getattr(torch._C, "TensorBase", None) or torch._C._TensorBase,
            "run_v3_commit": sys.modules[__name__]}
    snap = snapshot(objs)
    n, d = N_, D_
    props = torch.cuda.get_device_properties(0)
    R = {"meta": {"tool": "run_v3_commit inspect", "inspection": "v3", "L": L, "official_scope": L == LAYERS, "n": n,
                  "d": d, "torch": torch.__version__, "gpu": props.name, "job": os.environ.get("SLURM_JOB_ID", "local"),
                  "host": os.uname().nodename, "start_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t_start)),
                  "argv": sys.argv[1:], "device_arg": repr(prov.arg),
                  "seeds": {"groups": R2F.GROUP_SEED, "inspect": R2F.INSPECT_SEED, "X": R2F.X_SEED}},
         "provider": pinfo,
         "sources_sha256": {s: sha256_file(os.path.join(REPO, s)) for s in SOURCES}}
    M = {"meta": {"L": L, "n": n, "d": d}, "tensor": {}, "layer": {}, "group": {}, "times": {}}
    R["model"] = M
    tm = M["times"]
    ck = R2F.Clock(tm)
    out = os.path.abspath(a.out)

    def save():
        R["phases"], R["gen"] = R2F.PH, dict(R2F.GEN)
        R["provider"].update(calls=prov.calls, check_s=prov.t_check)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out + ".tmp", "w") as f:
            json.dump(R, f, indent=0)
        os.replace(out + ".tmp", out)

    R2F.log("start", json.dumps(R["meta"]), "provider", json.dumps(pinfo))
    try:
        with R2F.Phase("warmup"):                     # as run_v2_full: CUDA context, cuBLAS / cuSOLVER handles
            x = torch.randn(4096, 512, device=DEV, dtype=torch.float64)
            torch.linalg.eigh(x.T @ x); torch.linalg.inv(x.T @ x + torch.eye(512, device=DEV, dtype=torch.float64))
            (x.float().to(torch.bfloat16) @ x.float().to(torch.bfloat16).T).abs_().argmax(1)
            del x
            R2F.gen_tensor(0, 0)
        R2F.GEN["t"], R2F.GEN["n"] = 0.0, 0
        pg = torch.Generator().manual_seed(R2F.GROUP_SEED)
        p = torch.randperm(L, generator=pg).tolist()
        groups = [sorted(p[8 * k:8 * k + 8]) for k in range(L // 8)]
        gof = {l: gi for gi, ls in enumerate(groups) for l in ls}
        R["meta"]["groups"] = groups
        gen = torch.Generator().manual_seed(R2F.INSPECT_SEED)
        e2bad = []

        # ---------- phase 1: per tensor and per layer (run_v2_full phase 1; L via inspect_v3.l_record) ----------
        with R2F.Phase("per_tensor"):
            st = ck.start(); null = V2.mp_null(n, d, DEV, rs=V2.RS2 + (1024,)); ck.stop("null", st)
            M["null"] = {str(r): v for r, v in null.items()}
            pool = ThreadPoolExecutor(6)
            fut, Vs, fps = {}, {}, {gi: [] for gi in range(len(groups))}
            Gs = {gi: None for gi in range(len(groups))}
            Gglob = None
            Lrows, Wup, Wdn = [], [], []
            vroots, vtime = [], 0.0
            for l in range(L):
                layer = {nm: R2F.gen_tensor(l, j) for j, nm in enumerate(MATS)}
                R2F.sync(); t0 = time.time()
                for nm in MATS:
                    vroots.append(MK.tensor_root(layer[nm]))
                R2F.sync(); vtime += time.time() - t0
                for name in MATS:
                    W = layer[name]
                    key = f"{l}:{name}"
                    s0 = ck.start()
                    stt = I.element_stats(W, name)
                    stt["E_kurt_el"] = V2.elem_kurtosis(W)
                    stt["E2_zero_count"] = I3.e2_zero_count(W)
                    ck.stop("E1-E4", s0)
                    if round(stt["E2_zero_share"] * n * d) != stt["E2_zero_count"]:
                        e2bad.append(key)
                    s0 = ck.start(); fps[gof[l]].append(I.unit_fingerprints(W)); ck.stop("E5", s0)
                    s0 = ck.start(); fut[key] = pool.submit(RV.g1_stats, RV.g1_bytes(W, gen)); ck.stop("G1_extract", s0)
                    s0 = ck.start(); s, V, Gn = I.spectral(W, name, gen, keep=256); ck.stop("S1-S5", s0)
                    stt.update(s)
                    s0 = ck.start()
                    rec, rows = I3.l_record(W, name, V, Gn, null, d)
                    stt.update(rec)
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
                    R2F.log(f"  layer {l} ({sum(tm.values()):.0f} s net, {R2F.GEN['t']:.1f} s provider + checks)")
            s0 = ck.start()
            for key, f in fut.items():
                M["tensor"][key].update(f.result())
            ck.stop("G1_wait", s0)
            pool.shutdown()
            s0 = ck.start()
            E = V2.eshares(torch.linalg.eigvalsh(Gglob / Gglob.diagonal().sum()), V2.RS2)
            Lg = V2.ledger_L(E, {r: r / d for r in V2.RS2}, d)
            M["Lglob"] = {"E": {str(r): v for r, v in E.items()}, "a": {str(r): v for r, v in Lg["a"].items()},
                          "s": Lg["sL"], "r_star": Lg["r_star"]}
            del Gglob
            ck.stop("Lglob", s0)
        PH = R2F.PH
        PH["per_tensor"]["merkle_roots_s"] = vtime
        PH["per_tensor"]["net"] -= vtime
        got = [r.hex() for r in vroots]
        ref = json.loads(open(PIPE).readline())["roots"]
        R["roots"] = {"tensors": got, "top": MK.top_root(vroots).hex(), "s": vtime,
                      "equal_to_pipeline_gaussian": sum(x == y for x, y in zip(got, ref["originals"][:3 * L])),
                      "top_equal_to_pipeline_gaussian": L == LAYERS and MK.top_root(vroots).hex() == ref["originals_top"]}
        R["checks"] = {"E2_count_vs_share_mismatch": e2bad}
        R2F.log("roots: top", R["roots"]["top"], "; equal to the pipeline's Gaussian originals:",
                R["roots"]["equal_to_pipeline_gaussian"], "of", 3 * L)
        save()

        # ---------- phase 2: cross-tensor insurance on the groups of 8 (run_v2.cross_group) ----------
        with R2F.Phase("groups"):
            for gi, ls in enumerate(groups):
                lay = {l: {nm: R2F.gen_tensor(l, j) for j, nm in enumerate(MATS)} for l in ls}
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
                R2F.log(f"  group {gi} {ls} ({w:.1f} s net) R7_r0 {c.get('R7_r0')}")
            del fps, Gs, Vs
            torch.cuda.empty_cache()
        save()

        # ---------- phase 3: the X ledger over all tensors (run_v2_full.x_streamed) and the bins ----------
        with R2F.Phase("X"):
            qchunk = 512 if 512 * 3 * L * n <= 2.52e9 else 256      # run_v2_full: smoke (8 layers) 512, full 256
            xo, sX = R2F.x_streamed(L, torch.Generator().manual_seed(R2F.X_SEED), I, V2, tm, qchunk=qchunk)
            s0 = ck.start()
            for t, v in xo.pop("tensor").items():
                l, j = divmod(t, 3)
                M["tensor"][f"{l}:{MATS[j]}"].update(v)
            M["X"] = xo
            zeros = torch.zeros(L * n)
            M["bins"] = {"L": V2.qbins(torch.cat(Lrows)),
                         "W": V2.qbins(torch.cat([torch.cat(Wup), torch.cat(Wdn), zeros])), "X": V2.qbins(sX)}
            ck.stop("bins", s0)
    except ProviderError as e:
        R["error"] = str(e)
        save()
        print(f"ERROR (no verdict): {e}", flush=True)
        sys.exit(2)
    R["meta"]["gpu_wall_s"] = time.time() - t_start
    R["meta"]["inspection_net_s"] = sum(ph["net"] for k, ph in R2F.PH.items() if k != "warmup")
    t0 = time.time()
    V = evaluate(R)
    V["eval_s"] = time.time() - t0
    bad = changed(objs, snap)
    R["tamper_check"] = {"rebound": bad, "ok": not bad}
    pinfo["imports_outside_python"] = new_imports(before)
    R["verdict"] = V
    R["meta"]["wall_s"] = time.time() - t_start
    save()
    R2F.log("times (net of provider calls and checks):", json.dumps({k: round(v, 1) for k, v in tm.items()}))
    report(R, V)
    print(f"runtime: {R['meta']['wall_s']:.0f} s wall; inspection {R['meta']['inspection_net_s']:.0f} s net of "
          f"{R2F.GEN['n']} provider calls ({R2F.GEN['t']:.0f} s incl. {prov.t_check:.0f} s checks) and "
          f"{vtime:.0f} s Merkle roots; saved {out}", flush=True)
    if bad:
        print(f"ERROR (verdict not valid): functions of the inspection or of torch were rebound during the run: "
              f"{bad[:20]}", flush=True)
        sys.exit(2)


# ---------------- the verdict (CPU) ----------------
def evaluate(R):
    """calib_v3.verify_full's test, without the halves: every value with a v3 threshold, calib_v3.fails; the v3
    ledger at every type x challenge x margin; ACCEPT iff no fire and every type <= 0.1% at v1_sparse 5%."""
    import calib_v2 as C2
    import calib_v3 as C3
    TH = json.load(open(TH_PATH))
    M = R["model"]
    meta, null = M["meta"], M["null"]
    numel = meta["n"] * meta["d"]
    fires, used, ntest, closest = [], set(), 0, {}

    def test(scope, fam, key, v, where):
        nonlocal ntest
        name = f"{scope}|{fam}|{key}"
        th = TH.get(name)
        if th is None or isinstance(v, bool) or not isinstance(v, (int, float)):
            return
        ntest += 1
        used.add(name)
        x = C2.norm(scope, key, v, meta, null)
        if th.get("dir_v3") == "zero_count":
            k = th["null_fit"]["k"]
            rec = dict(stat=name, where=where, value=round(x * numel), rel=">", threshold=k, unit="zeros")
            mg, unit = k - round(x * numel), "zeros"
        else:
            rel = {1: ">", -1: "<", "count": ">", "hard": ">"}[th["dir"]]
            rec = dict(stat=name, where=where, value=v, normalised=x, rel=rel,
                       threshold=0 if th["dir"] == "hard" else th["tau"], unit="")
            mg, unit = C3.margin_sd(th, x, (th.get("null_fit") or {}).get("sd")), "null sd"
        if C3.fails(th, x, meta):
            fires.append(rec)
        if mg is not None and (name not in closest or mg < closest[name][0]):
            closest[name] = (mg, unit, where)
    for tk, s in M["tensor"].items():
        fam = tk.split(":")[1]
        for k, v in s.items():
            test("tensor", fam, k, v, tk)
    for l, s in M["layer"].items():
        for k, v in s.items():
            test("layer", "-", k, v, f"layer {l}")
    for gi, g in M["group"].items():
        for k, v in g["cross"].items():
            test("cross", "-", k, v, f"group {gi}")
    led = {f"{typ}|{chal}|{int(100 * m)}": C3.ledger(M, typ, chal, m)
           for typ in C2.TYPES for chal in ("sparse", "bulk") for m in C2.MARG}
    led_pass = all(led[f"{typ}|sparse|5"]["total"] <= C2.TARGET for typ in C2.TYPES)
    unused = sorted(set(TH) - used)
    r7 = [g["cross"].get("R7_r0") for g in M["group"].values()]
    acc = not fires and led_pass
    return {"verdict": "ACCEPT" if acc else "REJECT", "fires": fires, "values_tested": ntest,
            "statistics_used": len(used), "thresholds_total": len(TH), "thresholds_without_value": unused,
            "unused_explained_by_R7_r0_zero": all(u.startswith(("cross|-|R3p_", "cross|-|R4p_")) for u in unused)
            and all(x == 0 for x in r7),
            "ledger": led, "ledger_pass_sparse_5": led_pass, "target": C2.TARGET,
            "closest": sorted([(k,) + v for k, v in closest.items()], key=lambda x: x[1])[:30],
            "layers": meta.get("L"), "official_scope": meta.get("L") == LAYERS}


def report(R, V):
    p = R.get("provider", {})
    print("=" * 100)
    print(f"INSPECTION v3: {V['verdict']}" + ("" if V["official_scope"] else
          f"   (PARTIAL: {V['layers']} of {LAYERS} layers; not an official inspection)"))
    if p:
        print(f"  provider {p['path']}\n  sha256 {p['sha256']} ({'matches --sha256' if p['pinned'] else 'not pinned'})")
        if p.get("imports_outside_python"):
            print("  provider imported files outside the Python install (sha256 in the JSON):",
                  ", ".join(sorted(p["imports_outside_python"])))
    if "tensors" in R.get("roots", {}):
        r = R["roots"]
        print(f"  originals' top Merkle root {r['top']} ({len(r['tensors'])} tensors; "
              f"{r['equal_to_pipeline_gaussian']} equal to the pipeline's Gaussian originals)")
    print(f"insurance: {V['values_tested']} values of {V['statistics_used']} statistics at their v3 thresholds "
          f"({V['thresholds_total']} thresholds); fires: {len(V['fires'])}")
    if V["thresholds_without_value"]:
        why = " (R3p / R4p run only when R7 finds a shared subspace; R7_r0 = 0 in every group)" \
            if V["unused_explained_by_R7_r0_zero"] else " (UNEXPECTED: see the JSON)"
        print(f"  {len(V['thresholds_without_value'])} thresholds without a value{why}")
    for f in V["fires"]:
        val = f"{f['value']} zeros" if f["unit"] == "zeros" else \
            f"{f['normalised']:.6g}" + ("" if f["normalised"] == f["value"] else f" (raw {f['value']:.6g})")
        print(f"  FIRE {f['stat']:40s} {f['where']:14s} value {val} {f['rel']} threshold {f['threshold']:.6g}")
    print("  smallest margins:", "; ".join(f"{k} {m:.3g} {u} ({w})" for k, m, u, w in V["closest"][:6]))
    print(f"ledger, % of the total (criterion: <= {100 * V['target']:.1f}% at v1_sparse, 5% margin, every type):")
    print(f"  {'type':10s} {'sparse 5%':>10s} {'sparse 50%':>11s} {'bulk 5%':>10s} {'bulk 50%':>10s}   "
          "sparse 5%: S_L / S_W / S_X, L form")
    for typ in ("block32", "block128", "block256", "hadamard", "kron", "resid"):
        c = [V["ledger"][f"{typ}|{ch}|{m}"] for ch, m in (("sparse", 5), ("sparse", 50), ("bulk", 5), ("bulk", 50))]
        s5 = c[0]
        print(f"  {typ:10s} {100 * c[0]['total']:10.5f} {100 * c[1]['total']:11.5f} {100 * c[2]['total']:10.5f} "
              f"{100 * c[3]['total']:10.5f}   {100 * s5['S_L']:.5f} / {100 * s5['S_W']:.5f} / {100 * s5['S_X']:.5f}, "
              f"{s5['L_form']}" + ("" if s5["total"] <= V["target"] else "   OVER"))
    why = []
    if V["fires"]:
        why.append(f"{len(V['fires'])} insurance fires")
    if not V["ledger_pass_sparse_5"]:
        why.append("ledger over 0.1% at v1_sparse 5%")
    print(f"VERDICT: {V['verdict']}" + (f" ({'; '.join(why)})" if why else
                                         " (no statistic fires; ledger <= 0.1% at v1_sparse 5% for every type)"))
    print("=" * 100, flush=True)


# ---------------- compare two runs' statistics ----------------
def flatten(R):
    M, out = R["model"], {}

    def put(pre, dct):
        for k, v in (dct or {}).items():
            if isinstance(v, bool) or k.startswith("t_"):          # t_*: timings stored in the records
                continue
            if isinstance(v, (int, float)):
                out[f"{pre}|{k}"] = float(v)
            elif isinstance(v, list) and v and all(isinstance(x, (int, float)) for x in v):
                out.update({f"{pre}|{k}[{i}]": float(x) for i, x in enumerate(v)})
    for tk, s in M["tensor"].items():
        put(f"tensor {tk}", s)
    for l, s in M["layer"].items():
        put(f"layer {l}", s)
    for gi, g in M["group"].items():
        put(f"group {gi}", g["cross"])
    put("X", M.get("X")); put("bins", M.get("bins")); put("null", M.get("null"))
    Lg = M.get("Lglob", {})
    put("Lglob", {"s": Lg.get("s"), "r_star": Lg.get("r_star")}); put("Lglob E", Lg.get("E")); put("Lglob a", Lg.get("a"))
    return out


def compare(pa, pb):
    A, B = flatten(json.load(open(pa))), flatten(json.load(open(pb)))
    com = sorted(set(A) & set(B))
    def stat(k):
        pre, key = k.rsplit("|", 1)
        cat = pre.split(" ")[0] if pre.startswith(("tensor ", "layer ", "group ")) else pre
        return f"{cat}:{key.split('[')[0]}"
    per = {}
    for k in com:
        a, b = A[k], B[k]
        ab = abs(a - b)
        rel = ab / max(abs(a), abs(b)) if ab else 0.0
        s = per.setdefault(stat(k), [0.0, 0.0, 0, 0, ""])
        s[2] += 1
        s[3] += ab > 0
        if ab > s[0]:
            s[0], s[4] = ab, k
        s[1] = max(s[1], rel)
    print(f"{len(com)} common values; only in A: {sorted(set(map(stat, set(A) - set(B))))}; "
          f"only in B: {sorted(set(map(stat, set(B) - set(A))))}")
    nz = sum(s[3] for s in per.values())
    print(f"values that differ: {nz} of {len(com)}; largest abs {max([s[0] for s in per.values()] or [0]):.3g}, "
          f"largest rel {max([s[1] for s in per.values()] or [0]):.3g}")
    for k, s in sorted(per.items(), key=lambda x: -x[1][1])[:25]:
        if s[3]:
            print(f"  {k:34s} differ {s[3]:5d} of {s[2]:6d}  max abs {s[0]:.3g}  max rel {s[1]:.3g}  at {s[4]}")
    return per


# ---------------- CPU self-test ----------------
def selftest():
    import copy
    import tempfile
    t0 = time.time()
    dev, n, d = torch.device("cpu"), 64, 32
    with tempfile.TemporaryDirectory(dir=os.environ.get("RT_SCRATCH")) as td:
        def mk(name, body):
            p = os.path.join(td, name)
            with open(p, "w") as f:
                f.write("import torch\n" + body)
            return p
        good = mk("good.py", "def original(l, j, device):\n    g = torch.Generator().manual_seed(100 * l + j)\n"
                             "    return torch.randn((64, 32) if j < 2 else (32, 64), generator=g).to(torch.bfloat16).to(device)\n")
        fn, info = load_provider(good)
        assert load_provider(good, info["sha256"].upper())[1]["pinned"]
        try:
            load_provider(good, "0" * 64)
            raise AssertionError("sha256 mismatch accepted")
        except Refused:
            pass
        P = Provider(fn, dev, n, d)
        for l in range(2):
            for j in range(3):
                P(l, j)
        P(1, 2); P(0, 0)
        assert P.calls == 8
        # loaded in place: a data file next to the provider (via __file__), a dataclass, nothing written in its dir
        sub = os.path.join(td, "prov_dir")
        os.makedirs(sub)
        torch.save({"w": torch.randn(64, 32).to(torch.bfloat16)}, os.path.join(sub, "data.pt"))
        pdata = os.path.join(sub, "with_data.py")
        with open(pdata, "w") as f:
            f.write("import os, torch\nfrom dataclasses import dataclass\n@dataclass\nclass Cfg:\n    name: str = 'data.pt'\n"
                    "D = torch.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), Cfg().name))['w']\n"
                    "def original(l, j, device):\n    assert __spec__.origin == __file__\n"
                    "    return (D if j < 2 else D.T.contiguous()).to(device)\n")
        listing = sorted(os.listdir(sub))
        fd, _ = load_provider(pdata)
        Pd = Provider(fd, dev, n, d)
        Pd(0, 0); Pd(0, 2); Pd(0, 0)
        assert sys.modules["commit_provider"].__file__ == pdata and sorted(os.listdir(sub)) == listing
        # the device argument: a provider that needs a string and one that needs a torch.device
        ps = mk("needs_str.py", "def original(l, j, device):\n    assert isinstance(device, str) and device.startswith('cpu')\n"
                                "    return torch.zeros((64, 32) if j < 2 else (32, 64), dtype=torch.bfloat16, device=device)\n")
        pt = mk("needs_dev.py", "def original(l, j, device):\n    assert device.type == 'cpu'\n"
                                "    return torch.zeros((64, 32) if j < 2 else (32, 64), dtype=torch.bfloat16, device=device)\n")
        Provider(load_provider(ps)[0], dev, n, d, arg="cpu")(0, 1)
        Provider(load_provider(pt)[0], dev, n, d)(0, 1)
        for pp, arg in ((ps, None), (pt, "cpu")):
            try:
                Provider(load_provider(pp)[0], dev, n, d, arg=arg)(0, 1)
                raise AssertionError("wrong device form accepted")
            except ProviderError:
                pass
        bad = {"dtype": "def original(l, j, device):\n    return torch.zeros((64, 32) if j < 2 else (32, 64))\n",
               "shape": "def original(l, j, device):\n    return torch.zeros((64, 32), dtype=torch.bfloat16)\n",
               "subclass": "class T(torch.Tensor):\n    pass\ndef original(l, j, device):\n"
                           "    return torch.zeros((64, 32) if j < 2 else (32, 64), dtype=torch.bfloat16).as_subclass(T)\n",
               "type": "def original(l, j, device):\n    return [0.0]\n",
               "nondeterministic": "C = [0]\ndef original(l, j, device):\n    C[0] += 1\n    x = torch.zeros((64, 32) if j < 2 "
                                   "else (32, 64), dtype=torch.bfloat16)\n    x[3, 5] = C[0]\n    return x\n",
               "raises": "def original(l, j, device):\n    raise RuntimeError('boom')\n",
               "no_original": "x = 1\n", "load_fails": "import no_such_module_xyz\n"}
        msgs = {}
        for name, body in bad.items():
            try:
                f2, _ = load_provider(mk(name + ".py", body))
                Pr = Provider(f2, dev, n, d)
                for l, j in ((0, 0), (0, 2), (0, 0)):
                    Pr(l, j)
                raise AssertionError(f"{name}: accepted")
            except ProviderError as e:
                msgs[name] = str(e)
    # the fingerprint sees one changed element anywhere
    W = torch.randn(64, 32).to(torch.bfloat16)
    f0 = fingerprint(W)
    for pos in ((0, 0), (63, 31), (17, 4)):
        W2 = W.clone(); W2[pos] = W2[pos] * -1 if W2[pos] != 0 else 1.0
        assert fingerprint(W2) != f0
    # the tamper check
    import inspect_v2 as V2
    objs = {"inspect_v2": V2, "torch.linalg": torch.linalg}
    snap = snapshot(objs)
    keep = torch.linalg.eigvalsh
    torch.linalg.eigvalsh = lambda *a_, **k_: keep(*a_, **k_)
    try:
        assert changed(objs, snap) == ["torch.linalg.eigvalsh"]
    finally:
        torch.linalg.eigvalsh = keep
    assert not changed(objs, snap)
    # the verdict on the saved full-scale v2 run = calib_v3.verify_full's (logs/blue3_verify.json)
    R = json.load(open(os.path.join(HERE, "v2_full_raw.json")))
    V = evaluate(R)
    ref = json.load(open(os.path.join(HERE, "logs", "blue3_verify.json")))["full"]
    assert V["verdict"] == "ACCEPT" and not V["fires"] and ref["pass"]
    assert V["values_tested"] == ref["values_even"] + ref["values_odd"], (V["values_tested"], ref["values_even"])
    dl = max(abs(V["ledger"][k]["total"] - x["total"]) for k, x in ref["ledger"].items())
    assert set(V["ledger"]) == set(ref["ledger"]) and dl <= 1e-15, dl
    assert V["unused_explained_by_R7_r0_zero"], V["thresholds_without_value"]
    # one zero over v3's E2 bound rejects; at the bound accepts
    TH = json.load(open(TH_PATH))
    k = TH["tensor|down|E2_zero_share"]["null_fit"]["k"]
    numel = 25600 * 5120
    for cnt, want in ((k, "ACCEPT"), (k + 1, "REJECT")):
        R1 = copy.deepcopy(R)
        R1["model"]["tensor"]["18:down"]["E2_zero_share"] = cnt / numel
        V1 = evaluate(R1)
        assert V1["verdict"] == want and len(V1["fires"]) == (want == "REJECT"), (cnt, V1["fires"])
    # round 3's probe pattern (every tensor: L_s 0.04 at r* 16) rejects on the ledger alone
    R2 = copy.deepcopy(R)
    for s in R2["model"]["tensor"].values():
        s.update(L_s=0.04, L_rstar=16)
    V2v = evaluate(R2)
    assert V2v["verdict"] == "REJECT" and not V2v["fires"] and V2v["ledger"]["block256|sparse|5"]["total"] > 0.0049
    # inspect_v3's own self-test (l_record bins, resid LP, mixed LP vs scipy, probe, E2 count)
    import inspect_v3
    inspect_v3.selftest()
    print("selftest ok:", json.dumps({"provider errors caught": sorted(msgs), "v2_full_raw values": V["values_tested"],
                                      "ledger max |diff| vs calib_v3": dl, "E2 k": k,
                                      "probe block256 sparse 5% %": round(100 * V2v["ledger"]["block256|sparse|5"]["total"], 5),
                                      "s": round(time.time() - t0, 1)}))
    for kk, m in msgs.items():
        print(f"  {kk:17s} {m}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("inspect")
    a.add_argument("provider")
    a.add_argument("--sha256")
    a.add_argument("--layers", type=int, default=LAYERS)
    a.add_argument("--device-arg", choices=("torch", "str"), default="torch",
                   help='original() receives torch.device("cuda") (torch, default) or the string "cuda" (str)')
    a.add_argument("--out", required=True)
    e = sub.add_parser("eval")
    e.add_argument("raw")
    e.add_argument("--out")
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    sub.add_parser("test")
    a = ap.parse_args()
    if a.cmd == "inspect":
        try:
            inspect(a)
        except Refused as ex:
            print(f"REFUSED: {ex}", flush=True)
            sys.exit(3)
        except ProviderError as ex:
            print(f"ERROR (no verdict): {ex}", flush=True)
            sys.exit(2)
    elif a.cmd == "eval":
        R = json.load(open(a.raw))
        V = evaluate(R)
        report(R, V)
        if a.out:
            R["verdict"] = V
            with open(a.out, "w") as f:
                json.dump(R, f, indent=0)
    elif a.cmd == "compare":
        compare(a.a, a.b)
    else:
        selftest()


if __name__ == "__main__":
    main()

# Job driver of the ridge module (from the repository root, PYTHONPATH=.):
#   python memory_challenges/read_physics/ridge_run.py check_small        check-only bring-up on small synthetic tensors + DCGM/NVML probes
#   python memory_challenges/read_physics/ridge_run.py measure m1         real weights: anchors, config scan, m sweep, telemetry A/B
import sys, os, time, json, subprocess, glob
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import numpy as np
import torch
import reads_common as common; import core, ridge

SPEC_TFLOPS = 989.4          # H100 SXM dense BF16 (FP32 accumulate), spec sheet

def commit():
    try:
        return subprocess.run(["git", "-C", REPO, "rev-parse", "--short=12", "HEAD"], capture_output=True, text=True).stdout.strip()
    except Exception:
        return "unknown"

PROV = dict(commit=commit(), script="read_physics/ridge_run.py", model="Qwen/Qwen3-32B",
            snapshot=common.snapshot_name(), src=ridge.src_tag(), seeds="timeit: warm-up -1,-2,..; repeats 1..30")

def gpu_index():
    v = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
    return v if v.isdigit() else "0"

# ------------------------------------------------------------------------------------------------------- bring-up
def check_small(mode="all"):
    torch.manual_seed(0)
    shapes = [(200, 5120), (130, 5120), (64, 25600), (77, 5120), (40, 25600), (19, 5120)]     # BF16 elements
    ts = [(torch.randn(s, device="cuda") * 0.05).to(torch.bfloat16) for s in shapes]
    tab = core.Table(tensors=ts)
    cbuf = (torch.randn(1 << 19, device="cuda") * 0.05).to(torch.bfloat16).view(torch.uint8)    # 1 MB
    print(f"small table: {tab.M} matrices, {tab.N} rows", flush=True)
    n = bad = 0
    if mode == "ws":
        # warp-specialised kernels (new): ws (N 128, 1 CTA/SM) and ws64 (N 64, 2 CTAs/SM), every m of MS_WS, fused and
        # compute-only, ring depths 2..8, forced small grids (ring wrap-around, several phases per mbarrier), 2 seeds
        for wgk in [int(x) for x in os.environ.get("RIDGE_WGK", "3,4,5").split(",")]:
            for m in ridge.MS_WS:
                if wgk == 9 and (m > 256 or m == 96): continue
                for co in (False, True):
                    for stages, gmax in (((2, 0), (3, 2), (2, 1), (3, 0), (3, 1)) if wgk >= 12 else ((2, 0), (3, 2), (4, 1), (6, 0), (8, 3))):
                        ch = ridge.Ridge(tab, m, BM=512 if wgk >= 12 else 256 if wgk >= 10 else 128, stages=stages, compute_only=co, cbuf=cbuf, grid_max=gmax, wg=wgk)
                        for seed in (1, -7):
                            ok, st = ridge.check(ch, seed, 0, verbose=False); n += 1
                            if not ok:
                                bad += 1; print(f"FAIL ws{wgk} m={m} co={co} stages={stages} gmax={gmax} seed={seed}: {st}", flush=True)
                        if stages == (3 if wgk >= 12 else 6) and gmax == 0 and not ridge.determinism(ch, 3): bad += 1
                print(f"ws{wgk} done: {n} checks, {bad} failures; info {ch.info()}", flush=True)
            for m in ((0, 64, 256) if wgk == 9 else (0, 64, 256, 1024)):
                g = torch.sort(torch.randint(0, tab.N, (300,), device="cuda", dtype=torch.int32)).values.contiguous()
                ch = ridge.Ridge(tab, m, stages=3 if wgk >= 12 else 4, rows=g, grid_max=2, wg=wgk)
                ok, st = ridge.check(ch, 5, 0, verbose=False); n += 1
                if not ok: bad += 1; print(f"FAIL ws{wgk} subset m={m}: {st}", flush=True)
            ridge.check(ridge.Ridge(tab, 256 if wgk == 9 else 512, stages=3 if wgk >= 12 else 6, wg=wgk), 11, 0)
            ridge.check(ridge.Ridge(tab, 32, stages=3 if wgk >= 12 else 6, wg=wgk), 11, 0)
        print(f"CHECK_SMALL_WS {'PASS' if bad == 0 else 'FAIL'}: {n} checks, {bad} failures", flush=True)
        return
    # wgmma kernel (new): every m, both modes, ring depths and forced small grids (ring wrap-around)
    for m in ridge.MS[1:]:
        for co in (False, True):
            for stages, gmax in ((2, 0), (3, 2), (4, 1), (6, 0), (6, 3), (8, 2)):
                ch = ridge.Ridge(tab, m, BM=128, stages=stages, compute_only=co, cbuf=cbuf, grid_max=gmax, wg=True)
                for seed in (1, -7):
                    ok, st = ridge.check(ch, seed, 0, verbose=False); n += 1
                    if not ok:
                        bad += 1; print(f"FAIL wg m={m} co={co} stages={stages} gmax={gmax} seed={seed}: {st}", flush=True)
                if stages == 6 and gmax == 0 and not ridge.determinism(ch, 3): bad += 1
        print(f"wg m={m} done: {n} checks, {bad} failures; info {ch.info()}", flush=True)
    ridge.check(ridge.Ridge(tab, 512, stages=6, wg=True), 11, 0)
    for m in (256, 1024):
        g = torch.sort(torch.randint(0, tab.N, (300,), device="cuda", dtype=torch.int32)).values.contiguous()
        ch = ridge.Ridge(tab, m, stages=4, rows=g, grid_max=2, wg=True)
        ok, st = ridge.check(ch, 5, 0, verbose=False); n += 1
        if not ok: bad += 1; print(f"FAIL wg subset m={m}: {st}", flush=True)
    if mode == "wg":
        print(f"CHECK_SMALL_WG {'PASS' if bad == 0 else 'FAIL'}: {n} checks, {bad} failures", flush=True)
        probes(dcgm_only=True)
        return
    for m in ridge.MS:
        for co in (False, True):
            for BM in (64, 128):
                for stages, gmax in ((2, 0), (3, 2), (6, 0), (6, 1), (8, 3)):
                    ch = ridge.Ridge(tab, m, BM=BM, stages=stages, compute_only=co, cbuf=cbuf, grid_max=gmax)
                    for seed in (1, -7):
                        ok, st = ridge.check(ch, seed, 0, verbose=False); n += 1
                        if not ok:
                            bad += 1; print(f"FAIL m={m} co={co} BM={BM} stages={stages} gmax={gmax} seed={seed}: {st}", flush=True)
                    if not ridge.determinism(ch, 3) if (stages == 6 and gmax == 0) else False:
                        bad += 1
        print(f"m={m} done: {n} checks, {bad} failures; info {ch.info()}", flush=True)
    # subset rows (sorted, with duplicates), both tile sizes
    g = torch.sort(torch.randint(0, tab.N, (300,), device="cuda", dtype=torch.int32)).values.contiguous()
    for m in (0, 256, 1024):
        for BM in (64, 128):
            ch = ridge.Ridge(tab, m, BM=BM, stages=4, rows=g, grid_max=2)
            ok, st = ridge.check(ch, 5, 0, verbose=False); n += 1
            if not ok: bad += 1; print(f"FAIL subset m={m} BM={BM}: {st}", flush=True)
    # one verbose example of the check statistics
    ridge.check(ridge.Ridge(tab, 512, BM=128, stages=6), 11, 0)
    print(f"CHECK_SMALL {'PASS' if bad == 0 else 'FAIL'}: {n} checks, {bad} failures", flush=True)
    probes()

def probes(dcgm_only=False):
    # DCGM profiling metrics inside a job, and the NVML sidecar, while a cuBLAS loop runs (no measurements, just: do they work)
    a = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16); b = torch.randn_like(a)
    gi = gpu_index()
    if dcgm_only:
        # no host engine on the node (job 3460): try a private, unprivileged one on a non-default port
        import shutil
        he = shutil.which("nv-hostengine") or "/usr/bin/nv-hostengine"
        print("nv-hostengine:", he, os.path.exists(he), flush=True)
        if os.path.exists(he):
            env = dict(os.environ); env.pop("CUDA_VISIBLE_DEVICES", None)
            hp = subprocess.Popen([he, "-n", "-p", "5599", "--log-filename", f"/tmp/nvhe_{common.JOB}.log"], env=env,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            time.sleep(3)
            p = subprocess.Popen(["/usr/bin/dcgmi", "dmon", "--host", "localhost:5599", "-e", "1004,1002,155,150,100",
                                  "-d", "100", "-c", "25"], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            t0 = time.time()
            while time.time() - t0 < 3.0:
                for _ in range(10): torch.mm(a, b)
                torch.cuda.synchronize()
            try:
                out, _ = p.communicate(timeout=20)
            except subprocess.TimeoutExpired:
                p.kill(); out, _ = p.communicate()
            print("dcgmi dmon (private host engine):\n" + out[-3000:], flush=True)
            hp.terminate()
            try:
                hout, _ = hp.communicate(timeout=10)
            except subprocess.TimeoutExpired:
                hp.kill(); hout, _ = hp.communicate()
            print("nv-hostengine output:", (hout or "")[-1500:], flush=True)
            try: print("hostengine log:", open(f"/tmp/nvhe_{common.JOB}.log").read()[-2000:], flush=True)
            except Exception as e: print("no hostengine log", e)
        return
    print("dcgmi discovery:", subprocess.run(["/usr/bin/dcgmi", "discovery", "-l"], capture_output=True, text=True,
                                             timeout=30).stdout[-1500:], flush=True)
    p = subprocess.Popen(["/usr/bin/dcgmi", "dmon", "-i", gi, "-e", "1004,1002,1003,1005,155,150,100", "-d", "100", "-c", "25"],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    t0 = time.time()
    while time.time() - t0 < 3.0:
        for _ in range(10): torch.mm(a, b)
        torch.cuda.synchronize()
    try:
        out, _ = p.communicate(timeout=20)
    except subprocess.TimeoutExpired:
        p.kill(); out, _ = p.communicate()
    print("dcgmi dmon (gpu", gi, "):\n" + out[-3000:], flush=True)
    sys.path.insert(0, REPO); os.environ["PYTHONPATH"] = REPO + os.pathsep + os.environ.get("PYTHONPATH", "")
    from common.nvml_sidecar import Sidecar        # the timing harness's NVML sampler, vendored
    path = f"{HERE}/results/ridge_nvml_probe_{common.JOB}.jsonl"
    with Sidecar(path, hz=50):
        time.sleep(0.5)
        t0 = time.time()
        while time.time() - t0 < 2.0:
            for _ in range(10): torch.mm(a, b)
            torch.cuda.synchronize()
    rows = [json.loads(l) for l in open(path)] if os.path.exists(path) else []
    print(f"nvml sidecar: {len(rows)} samples; last: {rows[-1] if rows else None}", flush=True)


# ------------------------------------------------------------------------------------------------------- telemetry
class Dcgm:
    # private, unprivileged DCGM host engine (no system one runs on the node); dmon windows of profiling metrics:
    # 1004 tensor pipe active, 1002 SM active, 1005 DRAM active, 155 power, 150 temp, 100 SM clock
    FIELDS = "1004,1002,1005,155,100"
    def __init__(self, port=5599):
        self.port = port
        self.env = dict(os.environ); self.env.pop("CUDA_VISIBLE_DEVICES", None)
        self.he = subprocess.Popen(["/usr/bin/nv-hostengine", "-n", "-p", str(port), "--log-filename",
                                    f"/tmp/nvhe_{common.JOB}.log"], env=self.env, stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL)
        time.sleep(3)
        self.p = None
    def start(self, seconds, delay_ms=100):
        self.p = subprocess.Popen(["/usr/bin/dcgmi", "dmon", "--host", f"localhost:{self.port}", "-e", self.FIELDS,
                                   "-d", str(delay_ms), "-c", str(int(seconds * 1000 / delay_ms) + 5)], env=self.env,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        time.sleep(0.5)
    def stop(self):
        self.p.terminate()
        try: out, _ = self.p.communicate(timeout=10)
        except subprocess.TimeoutExpired: self.p.kill(); out, _ = self.p.communicate()
        self.p = None
        rows = []
        for l in out.splitlines():
            f = l.split()
            if len(f) == 7 and f[0] == "GPU":
                try: rows.append([float(x) for x in f[2:]])
                except ValueError: pass
        return rows                       # [tensor, smact, dram, power, smclk]
    def close(self):
        self.he.terminate()
        try: self.he.wait(timeout=10)
        except subprocess.TimeoutExpired: self.he.kill()

def nvml_sidecar(path):
    sys.path.insert(0, REPO); os.environ["PYTHONPATH"] = REPO + os.pathsep + os.environ.get("PYTHONPATH", "")
    from common.nvml_sidecar import Sidecar        # the timing harness's NVML sampler, vendored
    return Sidecar(path, hz=50)

def sustained(launch, seconds=2.0, batch=50):
    # back-to-back challenges (no host sync inside a batch) for `seconds`; mean device time per challenge from events
    seed = 10 ** 6
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 0.3:
        for _ in range(batch): seed += 1; launch(seed)
        torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    n = 0; e0.record(); t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        for _ in range(batch): seed += 1; launch(seed); n += 1
        if n % (batch * 4) == 0: torch.cuda.synchronize()
    e1.record(); torch.cuda.synchronize()
    return e0.elapsed_time(e1) * 1e3 / n, n

def summarize_nvml(path):
    try: rows = [json.loads(l) for l in open(path)]
    except Exception: return {}
    rows = rows[len(rows) // 5:]                 # drop the ramp-in
    if not rows: return {}
    f = lambda k: [r[k] for r in rows if r.get(k) is not None]
    th = sorted({t for r in rows for t in r.get("throttle_reasons", [])})
    pw, ck = f("power_w"), f("sm_clock_mhz")
    return dict(nvml_n=len(rows), power_w_mean=float(np.mean(pw)) if pw else None, power_w_max=float(np.max(pw)) if pw else None,
                sm_clock_mean=float(np.mean(ck)) if ck else None, sm_clock_min=float(np.min(ck)) if ck else None,
                throttle=th)

# ------------------------------------------------------------------------------------------------------ measurement
def flops(m):
    return 2.0 * 32 * m * 3604480

def timed(name, launch, extra, tab, m, repeats=30, inner=1, yard=None, nrows=None):
    t = common.timeit(launch, repeats=repeats, warmup_ms=300, inner=inner)
    N = nrows or tab.N                                   # rows challenged (subsets: S)
    tf = flops(m) * N / 3604480 / (t["mean_us"] * 1e-6) / 1e12 if m else 0.0
    f = dict(tflops=tf, frac_spec=tf / SPEC_TFLOPS)
    if yard:
        f.update({f"frac_{k}": tf / v for k, v in yard.items()})
    rec = dict(**PROV, variant=name, m=m, unit_bytes=64, rows=N, useful_bytes=N * 64, footprint_bytes=tab.n_bytes,
               data="real", load="idle", **t, **f, **extra)
    rec.pop("times_us", None); rec["times_us"] = [round(x, 2) for x in t["times_us"]]
    common.log_row("ridge", **rec)
    print(f"TIME {name:46s} mean {t['mean_us']:8.2f} sd {t['sd_us']:5.2f} min {t['min_us']:8.2f} med {t['median_us']:8.2f} "
          f"max {t['max_us']:8.2f} us  {tf:6.1f} TFLOPS ({f['frac_spec']:.3f} spec)", flush=True)
    return t

def cublas_yard(dc=None):
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    a = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16); b = torch.randn_like(a); c = torch.empty_like(a)
    fl = 2 * 8192 ** 3
    t = common.timeit(lambda s: torch.mm(a, b, out=c), repeats=30, warmup_ms=300)
    short = fl / (t["mean_us"] * 1e-6) / 1e12
    path = f"{HERE}/results/ridge_nvml_{common.JOB}_cublas.jsonl"
    if dc: dc.start(2.5)
    with nvml_sidecar(path):
        us, n = sustained(lambda s: torch.mm(a, b, out=c), seconds=2.0, batch=10)
    dcg = dc.stop() if dc else []
    sus = fl / (us * 1e-6) / 1e12
    tele = summarize_nvml(path)
    if dcg: tele["dcgm_tensor_active"] = float(np.mean([r[0] for r in dcg[len(dcg) // 4:]]))
    common.log_row("ridge", **PROV, variant="cublas_mm_8192_bf16", m=None, short_us=t["mean_us"], short_sd=t["sd_us"],
                   short_tflops=short, sustained_us=us, sustained_n=n, sustained_tflops=sus, **tele)
    print(f"CUBLAS 8192^3 bf16: short {t['mean_us']:.1f} +- {t['sd_us']:.1f} us = {short:.1f} TFLOPS; sustained 2 s "
          f"{us:.1f} us = {sus:.1f} TFLOPS; {tele}", flush=True)
    del a, b, c; torch.cuda.empty_cache()
    return dict(cublas_short=short, cublas_sustained=sus)

def measure(plan="m1"):
    W = common.load_weights()
    mt = common.mlp_table(W)
    tab = core.Table(mt=mt, tensors=[W[k] for k in mt["keys"]])
    N = tab.N
    torch.manual_seed(1)
    cbuf = (torch.randn(1 << 22, device="cuda") * 0.05).to(torch.bfloat16).view(torch.uint8)     # 8 MB, L2-resident
    print(f"table: {tab.M} matrices, {N} rows, {tab.n_bytes / 1e9:.2f} GB; provenance {PROV}", flush=True)
    dc = None
    try: dc = Dcgm()
    except Exception as e: print("DCGM unavailable:", e, flush=True)
    yard = cublas_yard(dc)

    # anchor (a) cross-reference: core U=64 (with core's hash), verified against core's reference
    c64 = core.Challenge(tab, U=64)
    got, ref = c64.response(7), core.reference(tab, 64, 7)
    print(f"ANCHOR core U=64 verify seed 7: {'PASS' if got == ref and c64.error() == 0 else 'FAIL'} ({got:#x} vs {ref:#x})", flush=True)
    timed("core_U64", c64.launch, dict(kernel="core", **c64.info()), tab, 0)

    # config scan: every config is checked (anchor b, sink on, every 1024th row vs float64) before it is timed
    def mk(m, kernel, BM=128, stages=6, cps=None, co=False):
        ch = ridge.Ridge(tab, m, BM=BM, stages=stages, cps=cps, compute_only=co, cbuf=cbuf, wg=(kernel == "wg"))
        ok, st = ridge.check(ch, 1000 + m + stages, dshift=10, verbose=False)
        if not ok:
            print(f"CHECK FAIL {kernel} m={m} BM={BM} st={stages} cps={cps} co={co}: {st}", flush=True); return None, st
        return ch, st
    def name(kernel, m, ch, co):
        i = ch.info()
        return f"{'CO' if co else 'fused'}_{kernel}_m{m}_BM{ch.BM}_st{ch.stages}_cps{i['grid'] // 132}"
    scan = {}
    grid = []
    for BM in (64, 128):
        for st in (3, 4, 6, 8):
            for cps in (1, 2, None): grid.append(("sync", 0, BM, st, cps))
    for m in ridge.MS[1:]:
        for BM in (64, 128):
            for st in (3, 4, 6, 8): grid.append(("sync", m, BM, st, None))
        for st in (3, 4, 6, 8):
            for cps in (1, None): grid.append(("wg", m, 128, st, cps))
    t0 = time.time()
    for kernel, m, BM, st, cps in grid:
        ch, cst = mk(m, kernel, BM, st, cps)
        if ch is None: continue
        nm = name(kernel, m, ch, False)
        if nm in scan: continue
        t = timed(nm, ch.launch, dict(kernel=kernel, phase="scan", check=cst, **ch.info()), tab, m, yard=yard)
        scan[nm] = (t["mean_us"], kernel, m, BM, st, cps)
    print(f"scan done in {time.time() - t0:.0f} s", flush=True)
    best = {}
    for nm, (us, kernel, m, BM, st, cps) in scan.items():
        if (kernel, m) not in best or us < best[(kernel, m)][0]: best[(kernel, m)] = (us, BM, st, cps, nm)
    for k in sorted(best): print("BEST", k, best[k], flush=True)

    # final interleaved pass (a/b): read-only m=0, core U=64, and per m the best wg and sync configs, fused and compute-only
    finals = {}
    def fin(kernel, m, co):
        us, BM, st, cps, nm = best[(kernel, m)]
        ch, cst = mk(m, kernel, BM, st, cps, co)
        if ch is None: return None
        same = ridge.determinism(ch, 4242, dshift=10)                 # anchor (c)
        return ch, cst, same
    for m in ridge.MS:
        for kernel in (("sync",) if m == 0 else ("wg", "sync")):
            for co in (False, True):
                r = fin(kernel, m, co)
                if r: finals[(kernel, m, co)] = r
    for rep in ("a", "b"):
        timed(f"core_U64_{rep}", c64.launch, dict(kernel="core", phase="final", rep=rep), tab, 0)
        for (kernel, m, co), (ch, cst, same) in finals.items():
            timed(name(kernel, m, ch, co) + f"_{rep}", ch.launch, dict(kernel=kernel, phase="final", rep=rep, co=co,
                  check=cst, deterministic=same, **ch.info()), tab, m, yard=yard)

    # telemetry overhead A/B (NVML sidecar 50 Hz, DCGM dmon 100 ms) on read-only and on wg m=512, timeit and sustained
    for key in (("sync", 0, False), ("wg", 512, False)):
        if key not in finals: continue
        ch = finals[key][0]; nm = name(key[0], key[1], ch, False)
        for tele in ("none", "nvml", "none", "dcgm", "none", "both"):
            path = f"{HERE}/results/ridge_nvml_{common.JOB}_{nm}_{tele}.jsonl"
            sc = nvml_sidecar(path) if tele in ("nvml", "both") else None
            if sc: sc.__enter__(); time.sleep(0.5)
            if dc and tele in ("dcgm", "both"): dc.start(4.0)
            t = common.timeit(ch.launch, repeats=30, warmup_ms=300)
            us, n = sustained(ch.launch, seconds=2.0)
            dcg = dc.stop() if (dc and tele in ("dcgm", "both")) else []
            if sc: sc.__exit__(None, None, None)
            tl = summarize_nvml(path) if sc else {}
            if dcg:
                d = np.array(dcg[len(dcg) // 4:])
                tl.update(dcgm_n=len(d), dcgm_tensor_active=float(d[:, 0].mean()), dcgm_sm_active=float(d[:, 1].mean()),
                          dcgm_dram_active=float(d[:, 2].mean()), dcgm_power=float(d[:, 3].mean()), dcgm_smclk=float(d[:, 4].mean()))
            common.log_row("ridge", **PROV, variant=f"teleAB_{nm}_{tele}", m=key[1], kernel=key[0], phase="teleAB",
                           timeit_mean_us=t["mean_us"], timeit_sd_us=t["sd_us"], sustained_us=us, sustained_n=n, **tl)
            print(f"TELE {nm} {tele:5s}: timeit {t['mean_us']:.2f} +- {t['sd_us']:.2f} us; sustained {us:.2f} us (n={n}); {tl}", flush=True)
    if dc: dc.close()
    print("MEASURE DONE", flush=True)


# ----------------------------------------------------------------------------------------------------------- table
def table(job=None):
    # per-m summary of one job's final a/b rows: read-only, compute-only, fused, overlap, utilisation (login node, no GPU)
    rows = [json.loads(l) for l in open(f"{HERE}/results/ridge.jsonl")]
    job = job or rows[-1]["job"]
    rows = [r for r in rows if r["job"] == job]
    yard = next((r for r in rows if r["variant"] == "cublas_mm_8192_bf16"), {})
    fin = [r for r in rows if r.get("phase") == "final"]
    def mean_of(pred):
        v = [r["mean_us"] for r in fin if pred(r)]
        return (float(np.mean(v)), v) if v else (None, v)
    ro, ro_v = mean_of(lambda r: r["kernel"] == "sync" and r["m"] == 0 and not r["co"])
    c64, c64_v = mean_of(lambda r: r["kernel"] == "core")
    print(f"job {job}: read-only m=0 {ro_v} -> {ro:.2f} us; core U=64 {c64_v}; cuBLAS short {yard.get('short_tflops', 0):.0f} "
          f"sustained {yard.get('sustained_tflops', 0):.0f} TFLOPS")
    print("| kernel | m | read-only a/b (us) | compute-only (us) | fused a/b (us) | fused / read-only | overlap | TFLOPS | "
          "frac spec | frac cuBLAS short / sust. | config |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for kernel in ("wg", "sync"):
        for m in ridge.MS[1:]:
            f, fv = mean_of(lambda r: r["kernel"] == kernel and r["m"] == m and not r["co"])
            c, cv = mean_of(lambda r: r["kernel"] == kernel and r["m"] == m and r["co"])
            if f is None: continue
            cfg = next(r for r in fin if r["kernel"] == kernel and r["m"] == m and not r["co"])
            ov = (ro + c - f) / min(ro, c) if c else float("nan")
            tf = 2 * 32 * m * 3604480 / (f * 1e-6) / 1e12
            print(f"| {kernel} | {m} | {ro:.1f} | {c:.1f} ({', '.join(f'{x:.1f}' for x in cv)}) | "
                  f"{f:.1f} ({', '.join(f'{x:.1f}' for x in fv)}) | {f / ro:.3f} | {ov:.2f} | {tf:.0f} | {tf / SPEC_TFLOPS:.3f} | "
                  f"{tf / yard.get('short_tflops', float('nan')):.3f} / {tf / yard.get('sustained_tflops', float('nan')):.3f} | "
                  f"BM{cfg['BM']} st{cfg['stages']} grid{cfg['grid']} |")


# --------------------------------------------------------------------------------------------- milestone 2 measurements
KNAME = {0: "sync", 1: "wg", 2: "ws", 3: "ws64", 4: "wsp2", 5: "wsp4", 6: "wsa4", 7: "wsa2", 8: "wsa4b2", 9: "wsa2b3", 10: "wsp4m2", 11: "wsp4m2u", 12: "wsp4m4", 13: "wsp2m4"}

def setup_real():
    W = common.load_weights()
    mt = common.mlp_table(W)
    tab = core.Table(mt=mt, tensors=[W[k] for k in mt["keys"]])
    torch.manual_seed(1)
    cbuf = (torch.randn(1 << 22, device="cuda") * 0.05).to(torch.bfloat16).view(torch.uint8)     # 8 MB, L2-resident
    print(f"table: {tab.M} matrices, {tab.N} rows, {tab.n_bytes / 1e9:.2f} GB; provenance {PROV}", flush=True)
    return W, tab, cbuf

def mk2(tab, cbuf, m, wgk, stages, cps=None, co=False, rows=None, check_seed=None, dshift=10):
    ch = ridge.Ridge(tab, m, BM=512 if wgk >= 12 else 256 if wgk >= 10 else 128, stages=stages, cps=cps, compute_only=co, cbuf=cbuf, wg=wgk, rows=rows)
    ok, st = ridge.check(ch, check_seed if check_seed is not None else 2000 + m + stages, dshift=dshift, verbose=False)
    if not ok:
        print(f"CHECK FAIL {KNAME[wgk]} m={m} st={stages} cps={cps} co={co}: {st}", flush=True); return None, st
    return ch, st

def nm2(wgk, m, ch, co, extra=""):
    i = ch.info()
    return f"{'CO' if co else 'fused'}_{KNAME[wgk]}_m{m}_st{ch.stages}_g{i['grid']}{extra}"

def measure_ws1(variants="3,4,5", ms="0,64,128,256,512,1024"):
    # step 0 evaluation: warp-specialised kernels vs the m1 kernels, same job
    W, tab, cbuf = setup_real()
    yard = cublas_yard(None)
    c64 = core.Challenge(tab, U=64)
    got, ref = c64.response(7), core.reference(tab, 64, 7)
    print(f"ANCHOR core U=64 verify seed 7: {'PASS' if got == ref and c64.error() == 0 else 'FAIL'} ({got:#x} vs {ref:#x})", flush=True)
    base = {}
    ch, st = mk2(tab, cbuf, 0, 0, 6, 4); base["ro_sync"] = ch
    ch, st = mk2(tab, cbuf, 512, 1, 3, 2); base["wg512_old"] = ch
    for k, ch in base.items():
        timed(nm2(ch.wg, ch.m, ch, False, "_m1kernel"), ch.launch, dict(kernel=KNAME[ch.wg], phase="ws1_base", **ch.info()), tab, ch.m, yard=yard)
    timed("core_U64", c64.launch, dict(kernel="core", phase="ws1_base"), tab, 0)
    scan = {}
    VST = {3: (3, 4, 6), 4: (3, 4, 6), 5: (4, 6, 8), 6: (4, 6, 8, 12), 7: (4, 6, 8, 12), 8: (4, 6, 8), 9: (4, 6), 10: (3, 4, 6), 11: (3, 4, 6), 12: (2, 3), 13: (2, 3)}
    for wgk in [int(x) for x in variants.split(",")]:
        stl = VST[wgk]
        for m in [int(x) for x in ms.split(",") if not (wgk == 9 and (int(x) > 256 or int(x) == 96))]:
            for stg in stl:
                ch, cst = mk2(tab, cbuf, m, wgk, stg)
                if ch is None: continue
                nm = nm2(wgk, m, ch, False)
                t = timed(nm, ch.launch, dict(kernel=KNAME[wgk], phase="ws1_scan", check=cst, **ch.info()), tab, m, yard=yard)
                key = (wgk, m)
                if key not in scan or t["mean_us"] < scan[key][0]: scan[key] = (t["mean_us"], stg)
    for k in sorted(scan): print("BEST", KNAME[k[0]], "m", k[1], scan[k], flush=True)
    fins = []
    for (wgk, m), (us, stg) in sorted(scan.items()):
        for co in (False, True):
            ch, cst = mk2(tab, cbuf, m, wgk, stg, co=co)
            if ch is None: continue
            same = ridge.determinism(ch, 4243, dshift=10)
            fins.append((wgk, m, co, ch, cst, same))
    for rep in ("a", "b"):
        timed(f"core_U64_{rep}", c64.launch, dict(kernel="core", phase="ws1_final", rep=rep), tab, 0)
        ch = base["ro_sync"]; timed(nm2(0, 0, ch, False, "_m1kernel_" + rep), ch.launch, dict(kernel="sync", phase="ws1_final", rep=rep, **ch.info()), tab, 0)
        ch = base["wg512_old"]; timed(nm2(1, 512, ch, False, "_m1kernel_" + rep), ch.launch, dict(kernel="wg", phase="ws1_final", rep=rep, **ch.info()), tab, 512, yard=yard)
        for wgk, m, co, ch, cst, same in fins:
            timed(nm2(wgk, m, ch, co, "_" + rep), ch.launch, dict(kernel=KNAME[wgk], phase="ws1_final", rep=rep, co=co, check=cst,
                  deterministic=same, **ch.info()), tab, m, yard=yard)
    print("MEASURE_WS1 DONE", flush=True)


def window(dc, launch, tag, seconds=2.0):
    # sustained back-to-back window with NVML (50 Hz sidecar) and DCGM (100 ms) telemetry
    path = f"{HERE}/results/ridge_nvml_{common.JOB}_{tag}.jsonl"
    if dc: dc.start(seconds + 1.5)
    with nvml_sidecar(path):
        time.sleep(0.3)
        us, n = sustained(launch, seconds=seconds)
    dcg = dc.stop() if dc else []
    tl = summarize_nvml(path)
    if dcg:
        d = np.array(dcg[len(dcg) // 4:])
        tl.update(dcgm_n=len(d), dcgm_tensor_active=float(d[:, 0].mean()), dcgm_sm_active=float(d[:, 1].mean()),
                  dcgm_dram_active=float(d[:, 2].mean()), dcgm_power=float(d[:, 3].mean()), dcgm_smclk=float(d[:, 4].mean()))
    return us, n, tl

def measure_final(wgk="2", stmap="{}", extra=""):
    # steps 1-3: final sweep (one kernel family), S subsets, utilisation (3 yardsticks) and sustained power/clock windows;
    # extra = "wgk:m:stages,..." cross-reference configs of another family, timed in the same a/b passes and windows
    wgk = int(wgk); stmap = json.loads(stmap)
    extra = [tuple(int(v) for v in x.split(":")) for x in extra.split(",") if x]
    W, tab, cbuf = setup_real()
    N = tab.N
    dc = None
    try: dc = Dcgm()
    except Exception as e: print("DCGM unavailable:", e, flush=True)
    yard = cublas_yard(dc)
    c64 = core.Challenge(tab, U=64)
    got, ref = c64.response(7), core.reference(tab, 64, 7)
    print(f"ANCHOR core U=64 verify seed 7: {'PASS' if got == ref and c64.error() == 0 else 'FAIL'} ({got:#x} vs {ref:#x})", flush=True)
    K = KNAME[wgk]
    MSL = list(ridge.MS_WS)
    # per-m ring depth: small scan among the candidates (fused), every config checked first
    cfg = {}
    for m in MSL:
        best = None
        for stg in stmap.get(str(m), {5: [4, 6, 8], 6: [4, 6, 8, 12], 7: [4, 6, 8, 12], 8: [4, 6, 8], 9: [4, 6], 10: [3, 4], 11: [3, 4, 6], 12: [2, 3], 13: [2, 3]}.get(wgk, [3, 4, 6])):
            ch, cst = mk2(tab, cbuf, m, wgk, stg)
            if ch is None: continue
            t = timed(nm2(wgk, m, ch, False), ch.launch, dict(kernel=K, phase="final_scan", check=cst, **ch.info()), tab, m, yard=yard)
            if best is None or t["mean_us"] < best[0]: best = (t["mean_us"], stg)
        f, fst = mk2(tab, cbuf, m, wgk, best[1])
        c, cst2 = mk2(tab, cbuf, m, wgk, best[1], co=True)
        same = ridge.determinism(f, 4244, dshift=10) and ridge.determinism(c, 4244, dshift=10)
        cfg[m] = dict(f=f, c=c, st=best[1], chk=fst, chk_co=cst2, det=same)
        print(f"CONFIG {K} m={m}: stages {best[1]}, info {f.info()}, check {fst}, deterministic {same}", flush=True)
    xcfg = []
    for xk, xm, xst in extra:
        f, fst = mk2(tab, cbuf, xm, xk, xst)
        if f is None: continue
        same = ridge.determinism(f, 4244, dshift=10)
        xcfg.append((xk, xm, f, fst, same))
        print(f"EXTRA {KNAME[xk]} m={xm}: stages {xst}, info {f.info()}, check {fst}, deterministic {same}", flush=True)
    # interleaved a/b passes (a: ascending m, b: descending), read-only m=0 timed right before every m
    res = {}
    for rep, order in (("a", MSL), ("b", MSL[::-1])):
        timed(f"core_U64_{rep}", c64.launch, dict(kernel="core", phase="final", rep=rep), tab, 0)
        for m in order:
            d = cfg[m]
            t0 = timed(nm2(wgk, 0, cfg[0]["f"], False, f"_pre{m}_{rep}"), cfg[0]["f"].launch, dict(kernel=K, phase="final_ro",
                       rep=rep, before=m, **cfg[0]["f"].info()), tab, 0)
            tf = timed(nm2(wgk, m, d["f"], False, "_" + rep), d["f"].launch, dict(kernel=K, phase="final", rep=rep, co=False,
                       check=d["chk"], deterministic=d["det"], **d["f"].info()), tab, m, yard=yard)
            tc = timed(nm2(wgk, m, d["c"], True, "_" + rep), d["c"].launch, dict(kernel=K, phase="final", rep=rep, co=True,
                       check=d["chk_co"], deterministic=d["det"], **d["c"].info()), tab, m, yard=yard)
            res.setdefault(m, []).append((t0["mean_us"], tf["mean_us"], tc["mean_us"]))
        for xk, xm, f, fst, same in xcfg:
            timed(nm2(xk, xm, f, False, "_x_" + rep), f.launch, dict(kernel=KNAME[xk], phase="final_extra", rep=rep, co=False,
                  check=fst, deterministic=same, **f.info()), tab, xm, yard=yard)
    ro_all = [x[0] for v in res.values() for x in v]
    ro = float(np.mean(ro_all))
    print(f"READ-ONLY {K} m=0 over {len(ro_all)} runs: mean {ro:.2f}, min {min(ro_all):.2f}, max {max(ro_all):.2f} us "
          f"(spread {100 * (max(ro_all) - min(ro_all)) / ro:.1f} %)", flush=True)
    inb = 0
    for m in MSL:
        v = res[m]; f = float(np.mean([x[1] for x in v])); c = float(np.mean([x[2] for x in v]))
        adj = [x[1] / x[0] for x in v]
        ratio = f / ro; ov = (ro + c - f) / min(ro, c) if m else float("nan")
        tf = flops(m) / (f * 1e-6) / 1e12
        ok = ratio <= 1.05 and max(adj) <= 1.05
        if ok and m > inb: inb = m
        print(f"BUDGET {K} m={m:5d}: fused {f:8.2f} (a/b {v[0][1]:.2f}/{v[1][1]:.2f}) CO {c:8.2f} ro-adjacent {v[0][0]:.2f}/{v[1][0]:.2f} "
              f"ratio {ratio:.3f} adjacent {adj[0]:.3f}/{adj[1]:.3f} overlap {ov:.2f} {tf:6.1f} TFLOPS spec {tf / SPEC_TFLOPS:.3f} "
              f"cuBLAS {tf / yard['cublas_short']:.3f}/{tf / yard['cublas_sustained']:.3f} {'IN' if ok else 'out'}", flush=True)
        common.log_row("ridge", **PROV, variant=f"budget_{K}_m{m}", phase="budget", kernel=K, m=m, fused_us=f, co_us=c, ro_us=ro,
                       ratio=ratio, adjacent=adj, overlap=ov, tflops=tf, frac_spec=tf / SPEC_TFLOPS, **{f"frac_{k}": tf / x for k, x in yard.items()},
                       inbudget=ok, stages=cfg[m]["st"])
    print(f"IN-BUDGET {K}: largest m within 5 % of read-only: {inb}", flush=True)
    # sustained windows (NVML + DCGM) at every m, fused: yardstick (1) at each m; power / clock / throttle
    for m in MSL:
        us, n, tl = window(dc, cfg[m]["f"].launch, f"{K}_m{m}")
        tf = flops(m) / (us * 1e-6) / 1e12
        common.log_row("ridge", **PROV, variant=f"sustained_{K}_m{m}", phase="sustained", kernel=K, m=m, sustained_us=us,
                       sustained_n=n, tflops=tf, frac_spec=tf / SPEC_TFLOPS, **tl)
        print(f"SUSTAINED {K} m={m:5d}: {us:8.2f} us/challenge (n={n}) {tf:6.1f} TFLOPS; {tl}", flush=True)
    for xk, xm, f, fst, same in xcfg:
        us, n, tl = window(dc, f.launch, f"{KNAME[xk]}_m{xm}_x")
        tf = flops(xm) / (us * 1e-6) / 1e12
        common.log_row("ridge", **PROV, variant=f"sustained_{KNAME[xk]}_m{xm}_x", phase="sustained_extra", kernel=KNAME[xk], m=xm,
                       sustained_us=us, sustained_n=n, tflops=tf, frac_spec=tf / SPEC_TFLOPS, **tl)
        print(f"SUSTAINED-X {KNAME[xk]} m={xm:5d}: {us:8.2f} us/challenge (n={n}) {tf:6.1f} TFLOPS; {tl}", flush=True)
    # S subsets (sorted per-seed lists, core's draw) at m = 0, the in-budget m, 512
    for S in (100000, 1000000):
        inner = 10 if S == 100000 else 1
        seeds = list(range(1, 30 * inner + 1)) + [7001, 7002]
        t0 = time.time()
        lists = {sd: torch.from_numpy(ridge.subset_rows(N, sd, S)).cuda() for sd in seeds + [-(k + 1) for k in range(32)]}
        print(f"subset S={S}: {len(lists)} sorted lists in {time.time() - t0:.0f} s", flush=True)
        cs = core.Challenge(tab, U=64, S=S)
        if core.reference(tab, 64, 7001, S) == cs.response(7001) and cs.error() == 0:
            timed(f"core_U64_S{S}", cs.launch, dict(kernel="core", phase="subset", S=S), tab, 0, inner=inner, nrows=S)
        for m in sorted({0, inb, 512}):
            ch = ridge.Ridge(tab, m, BM=512 if wgk >= 12 else 256 if wgk >= 10 else 128, stages=cfg[m]["st"], wg=wgk, rows=lists[1])
            ok = True
            for sd in (7001, 7002):
                ch.rows = lists[sd]; ridge._ext.set_rows(ch.h, lists[sd].data_ptr())
                o, st = ridge.check(ch, sd, dshift=4, verbose=False); ok &= o
            if not ok or not ridge.determinism(ch, 7001, dshift=4):
                print(f"CHECK FAIL subset S={S} m={m}: {st}", flush=True); continue
            L = ridge._ext.launch_rows; h = ch.h
            def launch(seed, L=L, h=h):
                t = lists.get(seed)
                if t is None: t = lists[-((-seed - 1) % 32 + 1)]
                L(h, seed, t.data_ptr())
            tt = timed(f"subset_{K}_m{m}_S{S}_st{cfg[m]['st']}", launch, dict(kernel=K, phase="subset", S=S, check=st,
                       **ch.info()), tab, m, inner=inner, yard=yard, nrows=S)
            print(f"SUBSET {K} S={S} m={m}: {tt['mean_us']:.2f} us, {flops(m) * S / N / (tt['mean_us'] * 1e-6) / 1e12:.1f} TFLOPS on S rows", flush=True)
        del lists; torch.cuda.empty_cache()
    if dc: dc.close()
    print("MEASURE_FINAL DONE", flush=True)


def report(job):
    # markdown tables of one `final` job (login node, no GPU): sweep + budget, utilisation (3 yardsticks), sustained
    # power / clock, subsets
    rows = [json.loads(l) for l in open(f"{HERE}/results/ridge.jsonl")]
    rows = [r for r in rows if r["job"] == str(job)]
    yard = next(r for r in rows if r["variant"] == "cublas_mm_8192_bf16")
    bud = {r["m"]: r for r in rows if r.get("phase") == "budget"}
    sus = {r["m"]: r for r in rows if r.get("phase") == "sustained"}
    fin = [r for r in rows if r.get("phase") == "final"]
    print(f"cuBLAS 8192^3 BF16: short {yard['short_tflops']:.1f} TFLOPS ({yard['short_us']:.1f} us/GEMM), sustained "
          f"{yard['sustained_tflops']:.1f} TFLOPS; NVML {yard.get('power_w_mean', 0):.0f} W, {yard.get('sm_clock_mean', 0):.0f} MHz, "
          f"{yard.get('throttle')}; DCGM tensor active {yard.get('dcgm_tensor_active')}")
    k = next(iter(bud.values()))["kernel"]
    print(f"\n| m | fused a / b (us) | read-only adjacent a / b | fused / read-only | compute-only (us) | overlap | in budget | "
          f"TFLOPS | /989 | /cuBLAS short | /cuBLAS sust. | DCGM tensor active | stages |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for m in sorted(bud):
        b = bud[m]; sv = sus.get(m, {})
        fa = [r["mean_us"] for r in fin if r["m"] == m and not r.get("co") and r["kernel"] == k]
        print(f"| {m} | {' / '.join(f'{x:.2f}' for x in fa)} | {b['ro_us']:.2f} (adj {b['adjacent'][0]:.3f} / {b['adjacent'][1]:.3f}) | "
              f"{b['ratio']:.3f} | {b['co_us']:.2f} | {b['overlap']:.2f} | {'yes' if b['inbudget'] else 'no'} | {b['tflops']:.0f} | "
              f"{b['frac_spec']:.3f} | {b['frac_cublas_short']:.3f} | {b['frac_cublas_sustained']:.3f} | "
              f"{sv.get('dcgm_tensor_active', float('nan')):.3f} | {b['stages']} |")
    print("\n| m | sustained us/challenge | TFLOPS sust. | NVML W mean / max | SM MHz mean / min | throttle | DCGM tensor / SM / DRAM active | DCGM W / MHz |")
    print("|---|---|---|---|---|---|---|---|")
    for m in sorted(sus):
        v = sus[m]
        print(f"| {m} | {v['sustained_us']:.2f} | {v['tflops']:.0f} | {v.get('power_w_mean', 0):.0f} / {v.get('power_w_max', 0):.0f} | "
              f"{v.get('sm_clock_mean', 0):.0f} / {v.get('sm_clock_min', 0):.0f} | {','.join(v.get('throttle', [])) or '-'} | "
              f"{v.get('dcgm_tensor_active', float('nan')):.3f} / {v.get('dcgm_sm_active', float('nan')):.3f} / {v.get('dcgm_dram_active', float('nan')):.3f} | "
              f"{v.get('dcgm_power', float('nan')):.0f} / {v.get('dcgm_smclk', float('nan')):.0f} |")
    sub = [r for r in rows if r.get("phase") == "subset"]
    print("\n| S | variant | mean +- sd (us) | inner | TFLOPS on S rows |")
    print("|---|---|---|---|---|")
    for r in sub:
        print(f"| {r['S']} | {r['variant']} | {r['mean_us']:.2f} +- {r['sd_us']:.2f} | {r['inner']} | {r.get('tflops', 0):.1f} |")
    for r in rows:
        if r.get("phase") == "final_extra":
            print(f"extra {r['variant']}: {r['mean_us']:.2f} +- {r['sd_us']:.2f} us, {r['tflops']:.0f} TFLOPS ({r['frac_spec']:.3f} spec)")
        if r.get("phase") == "sustained_extra":
            print(f"extra sustained {r['variant']}: {r['sustained_us']:.2f} us, {r['tflops']:.0f} TFLOPS, {r.get('power_w_mean', 0):.0f} W, "
                  f"{r.get('sm_clock_mean', 0):.0f} MHz, {r.get('throttle')}, DCGM tensor {r.get('dcgm_tensor_active')}")
    ro = [r["mean_us"] for r in rows if r.get("phase") == "final_ro"]
    print(f"\nread-only m=0 runs (before every m, a and b): n={len(ro)}, mean {np.mean(ro):.2f}, min {min(ro):.2f}, max {max(ro):.2f} us")

if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "check_small": check_small(*sys.argv[2:])
    elif cmd == "measure": measure(*sys.argv[2:])
    elif cmd == "ws1": measure_ws1(*sys.argv[2:])
    elif cmd == "final": measure_final(*sys.argv[2:])
    elif cmd == "report": report(*sys.argv[2:])
    elif cmd == "table": table(*sys.argv[2:])

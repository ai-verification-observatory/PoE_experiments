# ridge8 measurement job (through ridge8_run.py sweep): FP8-deployed Qwen3-32B in this job (quantised on the GPU, filler
# to the BF16 footprint), anchors (b) core U=128 and (c)/(d) check + determinism of every timed config, cuBLAS FP8
# yardstick, per-m config scan, interleaved a/b passes with read-only m = 0 timed right before every m, compute-only,
# sustained power windows (NVML sidecar 50 Hz, DCGM private host engine, NVML energy counter), optional telemetry A/B
# and S subsets.
import sys, os, time, json, glob
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import numpy as np
import torch
import reads_common as common; import core, ridge8
import ridge8_run as R
from ridge8_run import PROV, SPEC_TFLOPS, flops, log

STAGES = {1: (3, 4, 6), 2: (2, 3, 4), 3: (2, 3, 4)}

# ------------------------------------------------------------------------------------------------------- telemetry
class Dcgm:
    # private, unprivileged DCGM host engine on a per-job port (several jobs share the node's network namespace);
    # dmon fields: 1004 tensor pipe active, 1002 SM active, 1005 DRAM active, 155 power, 100 SM clock
    FIELDS = "1004,1002,1005,155,100"
    def __init__(self):
        import subprocess
        self.sp = subprocess
        self.port = 20000 + int(common.JOB) % 20000 if common.JOB.isdigit() else 25599
        self.env = dict(os.environ); self.env.pop("CUDA_VISIBLE_DEVICES", None)
        self.he = subprocess.Popen(["/usr/bin/nv-hostengine", "-n", "-p", str(self.port), "--log-filename",
                                    f"/tmp/nvhe_r8_{common.JOB}.log"], env=self.env, stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL)
        time.sleep(3)
        self.p = None
    def start(self, seconds, delay_ms=100):
        self.p = self.sp.Popen(["/usr/bin/dcgmi", "dmon", "--host", f"localhost:{self.port}", "-e", self.FIELDS,
                                "-d", str(delay_ms), "-c", str(int(seconds * 1000 / delay_ms) + 5)], env=self.env,
                               stdout=self.sp.PIPE, stderr=self.sp.STDOUT, text=True)
        time.sleep(0.5)
    def stop(self):
        self.p.terminate()
        try: out, _ = self.p.communicate(timeout=10)
        except self.sp.TimeoutExpired: self.p.kill(); out, _ = self.p.communicate()
        self.p = None
        rows = []
        for l in out.splitlines():
            f = l.split()
            if len(f) == 7 and f[0] == "GPU":
                try: rows.append([float(x) for x in f[2:]])
                except ValueError: pass
        return rows
    def close(self):
        self.he.terminate()
        try: self.he.wait(timeout=10)
        except Exception: self.he.kill()

class Nvml:
    # in-process NVML handle of this job's GPU (matched by UUID): energy counter (mJ), power, clocks, throttle reasons
    def __init__(self):
        import pynvml
        self.n = pynvml; pynvml.nvmlInit()
        uu = str(torch.cuda.get_device_properties(0).uuid).replace("GPU-", "")
        self.h = None
        for i in range(pynvml.nvmlDeviceGetCount()):
            h = pynvml.nvmlDeviceGetHandleByIndex(i)
            u = pynvml.nvmlDeviceGetUUID(h); u = u.decode() if isinstance(u, bytes) else u
            if u.replace("GPU-", "") == uu: self.h, self.index, self.uuid = h, i, u
        assert self.h is not None, "NVML: no device with this job's UUID"
        self.limit_w = pynvml.nvmlDeviceGetEnforcedPowerLimit(self.h) / 1000
        print(f"NVML: device {self.index} {self.uuid}, enforced power limit {self.limit_w:.0f} W; sidecar index "
              f"{os.environ.get('CUDA_VISIBLE_DEVICES', '0')}", flush=True)
    def energy_mj(self):
        return self.n.nvmlDeviceGetTotalEnergyConsumption(self.h)

def sidecar(path):
    sys.path.insert(0, REPO); os.environ["PYTHONPATH"] = REPO + os.pathsep + os.environ.get("PYTHONPATH", "")
    from common.nvml_sidecar import Sidecar        # the timing harness's NVML sampler, vendored
    return Sidecar(path, hz=50)

def summarize_nvml(path):
    try: rows = [json.loads(l) for l in open(path)]
    except Exception: return {}
    rows = rows[len(rows) // 5:]                 # drop the ramp-in
    if not rows: return {}
    f = lambda k: [r[k] for r in rows if r.get(k) is not None]
    th = sorted({t for r in rows for t in r.get("throttle_reasons", [])})
    thf = {t: float(np.mean([t in r.get("throttle_reasons", []) for r in rows])) for t in th}
    pw, ck = f("power_w"), f("sm_clock_mhz")
    return dict(nvml_n=len(rows), power_w_mean=float(np.mean(pw)) if pw else None, power_w_max=float(np.max(pw)) if pw else None,
                sm_clock_mean=float(np.mean(ck)) if ck else None, sm_clock_min=float(np.min(ck)) if ck else None,
                throttle=th, throttle_frac=thf)

def sustained(launch, nv, seconds=2.0, batch=50):
    # back-to-back challenges (host sync only every 4 batches) for `seconds`, after a 0.3 s ramp; device time per
    # challenge from events; energy per challenge from the NVML energy counter over the same interval
    seed = 10 ** 6
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 0.3:
        for _ in range(batch): seed += 1; launch(seed)
        torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    n = 0
    E0 = nv.energy_mj() if nv else None; w0 = time.perf_counter()
    e0.record(); t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        for _ in range(batch): seed += 1; launch(seed); n += 1
        if n % (batch * 4) == 0: torch.cuda.synchronize()
    e1.record(); torch.cuda.synchronize()
    wall = time.perf_counter() - w0
    E1 = nv.energy_mj() if nv else None
    us = e0.elapsed_time(e1) * 1e3 / n
    en = dict(energy_j=(E1 - E0) / 1e3, wall_s=wall, energy_power_w=(E1 - E0) / 1e3 / wall,
              energy_per_challenge_j=(E1 - E0) / 1e3 / n) if nv else {}
    return us, n, en

WIN_S = 2.0
def window(dc, nv, launch, tag, seconds=None, use_nvml=True, use_dcgm=True):
    seconds = seconds or WIN_S
    path = f"{HERE}/results/ridge8_nvml_{common.JOB}_{tag}.jsonl"
    if dc and use_dcgm: dc.start(seconds + 1.5)
    if use_nvml:
        with sidecar(path):
            time.sleep(0.3)
            us, n, en = sustained(launch, nv, seconds)
    else:
        us, n, en = sustained(launch, nv, seconds)
    dcg = dc.stop() if (dc and use_dcgm) else []
    tl = summarize_nvml(path) if use_nvml else {}
    tl.update(en)
    if dcg:
        d = np.array(dcg[len(dcg) // 4:])
        tl.update(dcgm_n=len(d), dcgm_tensor_active=float(d[:, 0].mean()), dcgm_sm_active=float(d[:, 1].mean()),
                  dcgm_dram_active=float(d[:, 2].mean()), dcgm_power=float(d[:, 3].mean()), dcgm_smclk=float(d[:, 4].mean()))
    return us, n, tl

# ------------------------------------------------------------------------------------------------------ measurement
def timed(name, launch, extra, m, repeats=30, inner=1, yard=None, nrows=None, unit=128):
    t = common.timeit(launch, repeats=repeats, warmup_ms=300, inner=inner)
    N = nrows or R.NROWS
    tf = flops(m, N) / (t["mean_us"] * 1e-6) / 1e12 if m else 0.0
    f = dict(tflops=tf, frac_spec=tf / SPEC_TFLOPS)
    if yard: f.update({f"frac_{k}": tf / v for k, v in yard.items()})
    rec = dict(variant=name, m=m, unit_bytes=unit, rows=N, useful_bytes=N * unit, **CTX, **t, **f, **extra)
    rec["times_us"] = [round(x, 2) for x in t["times_us"]]
    log(**rec)
    print(f"TIME {name:44s} mean {t['mean_us']:8.2f} sd {t['sd_us']:5.2f} min {t['min_us']:8.2f} med {t['median_us']:8.2f} "
          f"max {t['max_us']:8.2f} us  {tf:7.1f} TFLOPS ({f['frac_spec']:.3f} spec)", flush=True)
    return t

CTX = {}

def cublas_fp8(dc, nv):
    # yardstick: torch._scaled_mm 8192^3 E4M3 x E4M3 -> BF16 (unit scales), fast accumulation on and off; short
    # (timeit) and sustained (2 s window with NVML + DCGM + energy)
    n = 8192; fl = 2.0 * n ** 3
    a = (torch.randn(n, n, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    bt = (torch.randn(n, n, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    b = bt.t()                                            # column-major K x N
    one = torch.ones((), device="cuda", dtype=torch.float32)
    out = {}
    for fast in (True, False):
        f = lambda s, fast=fast: torch._scaled_mm(a, b, scale_a=one, scale_b=one, out_dtype=torch.bfloat16, use_fast_accum=fast)
        t = common.timeit(f, repeats=30, warmup_ms=300)
        short = fl / (t["mean_us"] * 1e-6) / 1e12
        us, cnt, tl = window(dc, nv, f, f"cublas_fp8_fast{int(fast)}")
        sus = fl / (us * 1e-6) / 1e12
        tag = "fast" if fast else "nofast"
        out[f"cublas_short_{tag}"], out[f"cublas_sustained_{tag}"] = short, sus
        log(variant=f"cublas_scaled_mm_8192_e4m3_{tag}", m=None, **CTX, short_us=t["mean_us"], short_sd=t["sd_us"],
            short_tflops=short, sustained_us=us, sustained_n=cnt, sustained_tflops=sus, **tl)
        print(f"CUBLAS-FP8 8192^3 fast_accum={fast}: short {t['mean_us']:.1f} +- {t['sd_us']:.1f} us = {short:.1f} TFLOPS; "
              f"sustained 2 s {us:.1f} us = {sus:.1f} TFLOPS; {tl}", flush=True)
    del a, bt, b; torch.cuda.empty_cache()
    return out

def anchor_a_status():
    try:
        rows = [json.loads(l) for l in open(f"{common.RESULTS}/ridge8.jsonl")]
        rows = [r for r in rows if r.get("variant") == "anchor_quant"]
        if rows:
            r = rows[-1]
            return f"{'PASS' if r['passed'] else 'FAIL'} job {r['job']} ({r['fp8_repo']}: codes {r['codes_identical']}/{r['codes']}, scales {r['scales_identical']}/{r['scales']})"
    except Exception:
        pass
    return "not run"

def setup():
    W = common.load_weights()
    filler, dinfo = ridge8.deploy_fp8(W)
    mt = common.mlp_table(W)
    tab = core.Table(mt=mt, tensors=[W[k].view(torch.uint8) for k in mt["keys"]])
    assert tab.N == R.NROWS and set(tab.rb) == {5120, 25600}, (tab.N, set(tab.rb))
    k0 = mt["keys"][0]
    cbuf = W[k0].view(torch.uint8).flatten()[: 8 << 20].clone()          # 8 MB of real FP8 codes, L2-resident
    gpu_uuid = str(torch.cuda.get_device_properties(0).uuid)
    CTX.update(data="real FP8 codes (Qwen3-32B quantised in this job)", footprint_bytes=dinfo["footprint_bytes"],
               filler_bytes=dinfo["filler_bytes"], mlp_bytes=tab.n_bytes, load="idle", gpu_uuid=gpu_uuid,
               quantiser_anchor=anchor_a_status())
    print(f"table: {tab.M} matrices, {tab.N} rows, {tab.n_bytes / 1e9:.2f} GB of FP8 codes; GPU {gpu_uuid}; "
          f"provenance {PROV}; context {CTX}", flush=True)
    log(variant="deploy", **{**CTX, **dinfo})
    return W, filler, tab, cbuf

def setup_smoke():
    # code-path test of the whole job on the small synthetic table (no model load); numbers are meaningless
    tab, cbuf = R.small_table()
    CTX.update(data="SMOKE synthetic", footprint_bytes=0, filler_bytes=0, mlp_bytes=tab.n_bytes, load="idle",
               gpu_uuid=str(torch.cuda.get_device_properties(0).uuid), quantiser_anchor=anchor_a_status())
    log(variant="deploy_smoke", **{**CTX, "x": 1})
    return None, None, tab, cbuf

def mk(tab, cbuf, m, v, stages, co=False, rows=None, check_seed=None, dshift=10):
    ch = ridge8.Ridge8(tab, m, variant=v, stages=stages, compute_only=co, cbuf=cbuf, rows=rows)
    if not ridge8.sinkoff_stage(ch):
        raise SystemExit(f"SINK-OFF FLAG v{v} m={m} st={stages} co={co}: stop")
    ok, st = ridge8.check(ch, check_seed if check_seed is not None else 2000 + m + stages, dshift=dshift, verbose=False)
    if not ok:
        print(f"CHECK FAIL v{v} m={m} st={stages} co={co}: {st} info {ch.info()}", flush=True); return None, st
    return ch, st

def sweep(variants="1", ms="0,16,32,48,64,96,128,192,256,384,512", flags="cublas,windows"):
    flags = set(flags.split(","))
    VL = [int(x) for x in variants.split(",")]
    MSL = sorted({0} | {int(x) for x in ms.split(",")})
    global WIN_S
    if "smoke" in flags: W, filler, tab, cbuf = setup_smoke(); WIN_S = 0.3
    else: W, filler, tab, cbuf = setup()
    nv = None
    try: nv = Nvml()
    except Exception as e: print("NVML in-process unavailable:", e, flush=True)
    dc = None
    if "windows" in flags or "cublas" in flags or "tele_ab" in flags:
        try: dc = Dcgm()
        except Exception as e: print("DCGM unavailable:", e, flush=True)
    yard = cublas_fp8(dc, nv) if "cublas" in flags else None
    yd = {"cublas_short": yard["cublas_short_fast"], "cublas_sustained": yard["cublas_sustained_fast"],
          "cublas_short_nofast": yard["cublas_short_nofast"], "cublas_sustained_nofast": yard["cublas_sustained_nofast"]} if yard else None

    # anchor (b): core U=128 on the same FP8 table, verified against core's reference
    c128 = core.Challenge(tab, U=128)
    got, ref = c128.response(7), core.reference(tab, 128, 7)
    okb = got == ref and c128.error() == 0
    print(f"ANCHOR core U=128 verify seed 7: {'PASS' if okb else 'FAIL'} ({got:#x} vs {ref:#x})", flush=True)
    timed("core_U128", c128.launch, dict(kernel="core", phase="anchor_b", verified=okb, **c128.info()), 0)

    # per-m config scan: every config is checked (sink on, every 1024th row vs float64) before it is timed
    cfg = {}
    for m in MSL:
        best = None
        for v in VL:
            for stg in STAGES[v]:
                if ridge8.smem_bytes(m, v, stg) > 227 * 1024: continue
                ch, cst = mk(tab, cbuf, m, v, stg)
                if ch is None: continue
                t = timed(ch.name(), ch.launch, dict(kernel=f"v{v}", phase="scan", check=cst, **ch.info()), m, yard=yd)
                if best is None or t["mean_us"] < best[0]: best = (t["mean_us"], v, stg)
        _, v, stg = best
        f, fst = mk(tab, cbuf, m, v, stg)
        c, cst2 = mk(tab, cbuf, m, v, stg, co=True)
        same = ridge8.determinism(f, 4244, dshift=10) and ridge8.determinism(c, 4244, dshift=10)
        cfg[m] = dict(f=f, c=c, v=v, st=stg, chk=fst, chk_co=cst2, det=same)
        print(f"CONFIG m={m}: v{v} stages {stg}, info {f.info()}, check {fst}, CO check {cst2}, deterministic {same}", flush=True)

    # interleaved a/b passes (a: ascending m, b: descending), read-only m=0 timed right before every m
    res = {}
    for rep, order in (("a", MSL), ("b", MSL[::-1])):
        timed(f"core_U128_{rep}", c128.launch, dict(kernel="core", phase="final", rep=rep), 0)
        for m in order:
            d = cfg[m]; r0 = cfg[0]["f"]
            t0 = timed(r0.name(f"_pre{m}_{rep}"), r0.launch, dict(kernel=f"v{cfg[0]['v']}", phase="final_ro", rep=rep,
                       before=m, **r0.info()), 0)
            tf = timed(d["f"].name("_" + rep), d["f"].launch, dict(kernel=f"v{d['v']}", phase="final", rep=rep, co=False,
                       check=d["chk"], deterministic=d["det"], **d["f"].info()), m, yard=yd)
            tc = timed(d["c"].name("_" + rep), d["c"].launch, dict(kernel=f"v{d['v']}", phase="final", rep=rep, co=True,
                       check=d["chk_co"], deterministic=d["det"], **d["c"].info()), m, yard=yd)
            res.setdefault(m, []).append((t0["mean_us"], tf["mean_us"], tc["mean_us"]))
    ro_all = [x[0] for v in res.values() for x in v]
    ro = float(np.mean(ro_all))
    print(f"READ-ONLY m=0 over {len(ro_all)} runs: mean {ro:.2f}, min {min(ro_all):.2f}, max {max(ro_all):.2f} us "
          f"(spread {100 * (max(ro_all) - min(ro_all)) / ro:.1f} %)", flush=True)
    inb = 0
    for m in MSL:
        v = res[m]; f = float(np.mean([x[1] for x in v])); c = float(np.mean([x[2] for x in v]))
        adj = [x[1] / x[0] for x in v]
        ratio = f / ro; ov = (ro + c - f) / min(ro, c) if m else float("nan")
        tf = flops(m) / (f * 1e-6) / 1e12
        ok = ratio <= 1.05 and max(adj) <= 1.05
        if ok and m > inb: inb = m
        ys = (f" cuBLAS {tf / yd['cublas_short']:.3f}/{tf / yd['cublas_sustained']:.3f}" if yd else "")
        print(f"BUDGET m={m:4d} v{cfg[m]['v']} st{cfg[m]['st']}: fused {f:8.2f} (a/b {v[0][1]:.2f}/{v[1][1]:.2f}) CO {c:8.2f} "
              f"(a/b {v[0][2]:.2f}/{v[1][2]:.2f}) ro-adjacent {v[0][0]:.2f}/{v[1][0]:.2f} ratio {ratio:.3f} adjacent "
              f"{adj[0]:.3f}/{adj[1]:.3f} overlap {ov:.2f} {tf:7.1f} TFLOPS spec {tf / SPEC_TFLOPS:.3f}{ys} {'IN' if ok else 'out'}",
              flush=True)
        log(variant=f"budget_m{m}", phase="budget", kernel=f"v{cfg[m]['v']}", m=m, stages=cfg[m]["st"], fused_us=f, co_us=c,
            ro_us=ro, ratio=ratio, adjacent=adj, overlap=ov, tflops=tf, frac_spec=tf / SPEC_TFLOPS,
            **({f"frac_{k}": tf / x for k, x in yd.items()} if yd else {}), inbudget=ok, info=cfg[m]["f"].info(), **CTX)
    print(f"IN-BUDGET: largest m within 5 % of read-only: {inb}", flush=True)

    if "windows" in flags:
        for i, m in enumerate(MSL + [0]):
            us, n, tl = window(dc, nv, cfg[m]["f"].launch, f"fused_m{m}_w{i}")
            tf = flops(m) / (us * 1e-6) / 1e12
            log(variant=f"sustained_m{m}", phase="sustained", window_index=i, kernel=f"v{cfg[m]['v']}", m=m, sustained_us=us, sustained_n=n,
                tflops=tf, frac_spec=tf / SPEC_TFLOPS, **({f"frac_{k}": tf / x for k, x in yd.items()} if yd else {}), **tl, **CTX)
            print(f"SUSTAINED m={m:4d}: {us:8.2f} us/challenge (n={n}) {tf:7.1f} TFLOPS; {tl}", flush=True)
    if "co_windows" in flags:
        for m in MSL:
            us, n, tl = window(dc, nv, cfg[m]["c"].launch, f"co_m{m}")
            tf = flops(m) / (us * 1e-6) / 1e12
            log(variant=f"sustained_co_m{m}", phase="sustained_co", kernel=f"v{cfg[m]['v']}", m=m, sustained_us=us,
                sustained_n=n, tflops=tf, **tl, **CTX)
            print(f"SUSTAINED-CO m={m:4d}: {us:8.2f} us/challenge (n={n}) {tf:7.1f} TFLOPS; {tl}", flush=True)

    if "tele_ab" in flags:
        # anchor (e): telemetry overhead, A/B on sustained windows (none / nvml / dcgm / both), m = 0 and the largest m
        for m in (0, MSL[-1]):
            for rnd in range(2):
                for st in ("none", "nvml", "dcgm", "both"):
                    us, n, tl = window(dc, None, cfg[m]["f"].launch, f"teleab_m{m}_{st}_{rnd}",
                                       use_nvml=st in ("nvml", "both"), use_dcgm=st in ("dcgm", "both"))
                    log(variant=f"teleab_m{m}_{st}", phase="tele_ab", m=m, telemetry=st, round=rnd, sustained_us=us,
                        sustained_n=n, **CTX)
                    print(f"TELE m={m} {st:5s} round {rnd}: {us:8.2f} us/challenge (n={n})", flush=True)
            # timeit with and without the sidecar
            for st in ("none", "nvml", "none", "nvml"):
                if st == "nvml":
                    with sidecar(f"{HERE}/results/ridge8_nvml_{common.JOB}_teleab_timeit_m{m}.jsonl"):
                        time.sleep(0.3); t = timed(cfg[m]["f"].name("_tele_nvml"), cfg[m]["f"].launch, dict(phase="tele_ab_timeit", telemetry=st), m)
                else:
                    t = timed(cfg[m]["f"].name("_tele_none"), cfg[m]["f"].launch, dict(phase="tele_ab_timeit", telemetry=st), m)

    if "subsets" in flags:
        import ridge
        big = MSL[-1]
        for S in (100000, 1000000):
            inner = 10 if S == 100000 else 1
            seeds = list(range(1, 30 * inner + 1)) + [7001, 7002]
            t0 = time.time()
            lists = {sd: torch.from_numpy(ridge.subset_rows(tab.N, sd, S)).cuda() for sd in seeds + [-(k + 1) for k in range(32)]}
            print(f"subset S={S}: {len(lists)} sorted lists in {time.time() - t0:.0f} s", flush=True)
            cs = core.Challenge(tab, U=128, S=S)
            if core.reference(tab, 128, 7001, S) == cs.response(7001) and cs.error() == 0:
                timed(f"core_U128_S{S}", cs.launch, dict(kernel="core", phase="subset", S=S), 0, inner=inner, nrows=S)
            else:
                print(f"core subset S={S} verify FAIL", flush=True)
            for m in sorted({0, inb, big}):
                ch = ridge8.Ridge8(tab, m, variant=cfg[m]["v"], stages=cfg[m]["st"], rows=lists[1])
                if not ridge8.sinkoff_stage(ch): raise SystemExit(f"SINK-OFF FLAG subset S={S} m={m}: stop")
                ok = True
                for sd in (7001, 7002):
                    ch.set_rows(lists[sd])
                    o, st = ridge8.check(ch, sd, dshift=4, verbose=False); ok &= o
                if not ok or not ridge8.determinism(ch, 7001, dshift=4):
                    print(f"CHECK FAIL subset S={S} m={m}: {st}", flush=True); continue
                L = ridge8._ext.launch_rows; h = ch.h
                def launch(seed, L=L, h=h):
                    t = lists.get(seed)
                    if t is None: t = lists[-((-seed - 1) % 32 + 1)]
                    L(h, seed, t.data_ptr())
                tt = timed(f"subset_v{cfg[m]['v']}_m{m}_S{S}_st{cfg[m]['st']}", launch, dict(kernel=f"v{cfg[m]['v']}",
                           phase="subset", S=S, check=st, **ch.info()), m, inner=inner, yard=yd, nrows=S)
                print(f"SUBSET S={S} m={m}: {tt['mean_us']:.2f} us, {flops(m, S) / (tt['mean_us'] * 1e-6) / 1e12:.1f} TFLOPS on S rows", flush=True)
            del lists; torch.cuda.empty_cache()
    if dc: dc.close()
    print("SWEEP DONE", flush=True)

def report(job):
    rows = [json.loads(l) for l in open(f"{common.RESULTS}/ridge8.jsonl")]
    rows = [r for r in rows if str(r.get("job")) == str(job)]
    for r in rows:
        if r.get("phase") in ("budget",):
            print(f"m={r['m']:4d} {r['kernel']} st{r['stages']} fused {r['fused_us']:.2f} CO {r['co_us']:.2f} ro {r['ro_us']:.2f} "
                  f"ratio {r['ratio']:.3f} adj {r['adjacent']} ov {r['overlap']:.2f} {r['tflops']:.1f} TF {'IN' if r['inbudget'] else 'out'}")
    for r in rows:
        if r.get("phase") == "sustained":
            print(f"SUST m={r['m']:4d} {r['sustained_us']:.2f} us {r['tflops']:.1f} TF P {r.get('power_w_mean')} max {r.get('power_w_max')} "
                  f"clk {r.get('sm_clock_mean')} thr {r.get('throttle')} E {r.get('energy_per_challenge_j')} tensor {r.get('dcgm_tensor_active')}")

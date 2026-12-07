# proxy.py: cheater proxy on H100. How much dense tensor work fits next to a full-rate random-read challenge?
# The cheater keeps the challenge's request stream (one request per sector: the honest unit or its correction chunk) and
# adds rebuild compute. Proxy: the existing, verified read-only kernels restricted to N_r SMs (1 CTA/SM forced by shared
# memory, so no cuBLAS CTA can share an SM with a read CTA), plus a stream of cuBLAS FP8 GEMMs (L2-resident operands)
# on the other SMs. Read kernels: U = 64 ridge.Ridge m = 0 (wsp4m2, the BF16 round's read-only kernel), U = 128
# ridge8.Ridge8 v1 m = 0. Table: real BF16 Qwen3-32B MLP rows (format does not matter: fmt_iso).
#   A  read-only vs N_r (timeit), 2 s power windows (read-only at several N_r, bulk read, GEMM alone)
#   B  single challenge: challenge launched first on a high-priority stream, GEMM stream released at the same moment;
#      challenge time vs full-GPU read-only (interleaved), GEMM FLOPs inside the challenge window (event timeline)
#   C  2 s back to back: challenges (high priority) + continuous GEMMs; per-challenge time, GEMM TFLOP/s, power
#   python memory_challenges/read_physics/proxy.py gate        small synthetic tables: the new read configs, check only, + a co-run check
#   python memory_challenges/read_physics/proxy.py run UNIT    UNIT in {64, 128}
import sys, os, time, math
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import torch
import reads_common as common; import core, ridge, ridge8
from ridge8_run import PROV
from ridge8_sweep import Dcgm, Nvml, sidecar, summarize_nvml, window

N_EXPECT = 3604480
NR_LIST = (132, 116, 100, 88, 76, 66, 56, 44, 33)      # SMs used for reads (1 CTA/SM)
P_STAGES = (8, 12)                                      # ring depths that force 1 CTA/SM (131 / 197 KB smem)
GM, GN, GK = 2048, 2048, 4096                           # GEMM: A 8 MB + B 8 MB + out 8 MB, L2-resident
GFL = 2.0 * GM * GN * GK
REPS = 30

def log(**rec):
    common.log_row("proxy", **{**PROV, "script": "read_physics/proxy.py"}, **rec)

# ------------------------------------------------------------------------------------------------------- read kernels
def read_cfg(unit, tab, stages=None, cps=None, grid_max=0):
    # stages None: the round's best full-GPU read-only config (max occupancy)
    if unit == 64:
        if stages is None: return ridge.Ridge(tab, 0, BM=256, stages=3, wg=10)
        return ridge.Ridge(tab, 0, BM=256, stages=stages, cps=cps, grid_max=grid_max, wg=10)
    if stages is None: return ridge8.Ridge8(tab, 0, variant=1, stages=4)
    return ridge8.Ridge8(tab, 0, variant=1, stages=stages, cps=cps, grid_max=grid_max)

def chk(unit, ch, seed, dshift):
    return (ridge if unit == 64 else ridge8).check(ch, seed, dshift, verbose=False)

def sinkoff(ch, seed=777, counts=(1, 5, 50)):
    # timing path first: 1, 5, 50 launches, each batch followed by a sync and the error flag
    s = seed
    for k in counts:
        for _ in range(k): s += 1; ch.launch(s)
        torch.cuda.synchronize()
        if ch.error(): return False
    return True

def bringup(unit, ch, dshift=10, seed=2000):
    if not sinkoff(ch): raise SystemExit(f"SINK-OFF FLAG unit {unit} {ch.info()}: stop")
    ok, st = chk(unit, ch, seed + ch.stages, dshift)
    if not ok: raise SystemExit(f"CHECK FAIL unit {unit} {ch.info()}: {st}")
    return st

# ---------------------------------------------------------------------------------------------------------------- GEMM
class Gemm:
    def __init__(self):
        torch.manual_seed(5)
        self.a = (torch.randn(GM, GK, device="cuda") * 0.5).to(torch.float8_e4m3fn)
        bt = (torch.randn(GN, GK, device="cuda") * 0.5).to(torch.float8_e4m3fn)
        self.b = bt.t()                                     # column-major K x N
        self.one = torch.ones((), device="cuda", dtype=torch.float32)
        y = self()
        ref = self.a[:64].double() @ self.b[:, :64].double()
        sab = self.a[:64].double().abs() @ self.b[:, :64].double().abs()
        err = float(((y[:64, :64].double() - ref).abs() / sab).max())      # fast accumulation: bound vs sum |a b|
        print(f"GEMM {GM}x{GN}x{GK} FP8 -> BF16 sanity vs float64 on a 64x64 block: max |err| / sum|ab| {err:.2e}", flush=True)
        assert err < 2.0 ** -8, err
    def __call__(self, seed=None):
        return torch._scaled_mm(self.a, self.b, scale_a=self.one, scale_b=self.one, out_dtype=torch.bfloat16,
                                use_fast_accum=True)

# ---------------------------------------------------------------------------------------------------------------- gate
def gate():
    torch.manual_seed(0)
    shapes = [(200, 5120), (130, 5120), (64, 25600), (77, 5120), (40, 25600), (19, 5120)]   # BF16 rows: 10,240 / 51,200 B
    ts = [(torch.randn(s, device="cuda") * 0.05).to(torch.bfloat16) for s in shapes]
    tabs = {64: core.Table(tensors=ts), 128: core.Table(tensors=[t.view(torch.uint8) for t in ts])}
    print(f"gate: {tabs[64].M} matrices, {tabs[64].N} rows; ridge {ridge.src_tag()}, ridge8 {ridge8.src_tag()}", flush=True)
    n = bad = 0
    for unit in (64, 128):
        for st in P_STAGES:
            for gmax in (0, 1, 2, 3):
                ch = read_cfg(unit, tabs[unit], st, cps=1, grid_max=gmax)
                assert ch.info()["ctas_per_sm_max"] == 1, ch.info()
                if not sinkoff(ch): print(f"GATE ABORT unit {unit} st {st} gmax {gmax}", flush=True); return
                for seed in (1, -7):
                    ok, s = chk(unit, ch, seed, 0); n += 1
                    if not ok: bad += 1; print(f"FAIL unit {unit} st {st} gmax {gmax} seed {seed}: {s}", flush=True)
                if n <= 2: print(f"unit {unit} st {st} gmax {gmax}: {ch.info()} check {s}", flush=True)
        # co-run: GEMMs queued on a low-priority stream, then the check (sink on) and sink-off launches on a high-priority one
        g = Gemm()
        sR, sG = torch.cuda.Stream(priority=-1), torch.cuda.Stream(priority=0)
        ch = read_cfg(unit, tabs[unit], 8, cps=1, grid_max=2)
        with torch.cuda.stream(sG):
            for _ in range(20): g()
        with torch.cuda.stream(sR):
            for s in range(50): ch.launch(900 + s)
            ok, s = chk(unit, ch, 3, 0)
        torch.cuda.synchronize(); n += 1
        if not ok or ch.error(): bad += 1; print(f"FAIL co-run unit {unit}: {s} err {ch.error()}", flush=True)
        else: print(f"co-run check unit {unit}: PASS {s}", flush=True)
    print(f"GATE {'PASS' if bad == 0 else 'FAIL'}: {n} checks, {bad} failures", flush=True)

# ----------------------------------------------------------------------------------------------------------- B: co-run
def corun_once(read_launch, seed, gemm, ngemm, sR, sG, sleep_cycles=1_200_000):
    # sR holds on a short sleep kernel while everything is enqueued; then the challenge (sR, high priority) and the GEMM
    # stream (sG, released by an event recorded on sR right after the sleep) start together
    go, r0, r1 = (torch.cuda.Event(enable_timing=True) for _ in range(3))
    ge = [torch.cuda.Event(enable_timing=True) for _ in range(ngemm + 1)]
    with torch.cuda.stream(sR):
        torch.cuda._sleep(sleep_cycles); go.record(); r0.record(); read_launch(seed); r1.record()
    with torch.cuda.stream(sG):
        sG.wait_event(go)
        for i in range(ngemm): ge[i].record(); gemm()
        ge[ngemm].record()
    torch.cuda.synchronize()
    t = r0.elapsed_time(r1) * 1e3
    g = [r0.elapsed_time(e) * 1e3 for e in ge]
    low = sum(1 for i in range(ngemm) if g[i + 1] <= t)
    part = 0.0
    for i in range(ngemm):
        if g[i] < t < g[i + 1]: part = (t - max(g[i], 0.0)) / (g[i + 1] - max(g[i], 0.0)); break
    tail = g[ngemm] - t                                        # > 0: the GEMM stream outlasted the challenge
    return t, low, low + part, tail, g[0]

def corun_point(read_launch, gemm, ngemm, sR, sG, seed0):
    for k in range(3): corun_once(read_launch, -(seed0 + k), gemm, ngemm, sR, sG)          # warm-up
    T, L, I, TL, G0 = [], [], [], [], []
    for k in range(REPS):
        t, lo, it, tail, g0 = corun_once(read_launch, seed0 + k, gemm, ngemm, sR, sG)
        T.append(t); L.append(lo); I.append(it); TL.append(tail); G0.append(g0)
    return dict(t_us=T, gemms_low=L, gemms_interp=I, tail_us=TL, g0_us=G0)

# --------------------------------------------------------------------------------------------------------- C: windows
def corun_window(read_launch, gemm, gpc, sR, sG, nv, dc, tag, seconds=2.0, batch=20):
    # back to back: per batch `batch` challenges on sR and round(batch * gpc) GEMMs on sG, enqueued continuously (host
    # lead bounded); challenge time from sR events; GEMMs completed inside [start, last challenge] from per-batch sG events
    ng = max(1, round(batch * gpc))
    path = f"{HERE}/results/proxy_nvml_{common.JOB}_{tag}.jsonl"
    seed = 10 ** 7
    def run(sec, record):
        nonlocal seed
        a0, h0 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(sR): a0.record()
        with torch.cuda.stream(sG): h0.record()
        bs, hs = [], []
        t0 = time.perf_counter(); k = 0
        while time.perf_counter() - t0 < sec:
            with torch.cuda.stream(sR):
                for _ in range(batch): seed += 1; read_launch(seed)
                b = torch.cuda.Event(enable_timing=True); b.record(); bs.append(b)
            with torch.cuda.stream(sG):
                for _ in range(ng): gemm()
                h = torch.cuda.Event(enable_timing=True); h.record(); hs.append(h)
            k += 1
            if k >= 4: bs[-4].synchronize(); hs[-4].synchronize()
        return a0, h0, bs, hs
    run(0.3, False); torch.cuda.synchronize()
    if dc: dc.start(seconds + 1.5)
    with sidecar(path):
        time.sleep(0.3)
        E0 = nv.energy_mj(); w0 = time.perf_counter()
        a0, h0, bs, hs = run(seconds, True)
        bs[-1].synchronize()
        E1 = nv.energy_mj(); wall = time.perf_counter() - w0
        torch.cuda.synchronize()
    dcg = dc.stop() if dc else []
    T = a0.elapsed_time(bs[-1]) * 1e3
    n_ch = batch * len(bs)
    th = [a0.elapsed_time(h) * 1e3 for h in hs]
    done = 0.0
    for i, x in enumerate(th):
        prev = a0.elapsed_time(h0) * 1e3 if i == 0 else th[i - 1]
        if x <= T: done += ng
        else:
            if prev < T: done += ng * (T - prev) / (x - prev)
            break
    tl = summarize_nvml(path)
    tl.update(energy_j=(E1 - E0) / 1e3, wall_s=wall, energy_power_w=(E1 - E0) / 1e3 / wall)
    if dcg:
        d = np.array(dcg[len(dcg) // 4:])
        tl.update(dcgm_tensor_active=float(d[:, 0].mean()), dcgm_sm_active=float(d[:, 1].mean()),
                  dcgm_dram_active=float(d[:, 2].mean()), dcgm_smclk=float(d[:, 4].mean()))
    return dict(us_per_challenge=T / n_ch, n_challenges=n_ch, gemm_tflops=done * GFL / (T * 1e-6) / 1e12,
                gemm_tail_us=th[-1] - T, gemms_per_challenge=ng / batch, **tl)

# ---------------------------------------------------------------------------------------------------------------- run
def run(unit):
    unit = int(unit)
    gpu = str(torch.cuda.get_device_properties(0).uuid)
    W = common.load_weights()
    mt = common.mlp_table(W)
    tab = core.Table(mt=mt, tensors=[W[k] if unit == 64 else W[k].view(torch.uint8) for k in mt["keys"]])
    assert tab.N == N_EXPECT
    print(f"unit {unit}: table {tab.M} matrices, {tab.N} rows, {tab.n_bytes / 1e9:.2f} GB; GPU {gpu}; provenance {PROV}", flush=True)
    ctx = dict(unit=unit, gpu_uuid=gpu, gemm=f"{GM}x{GN}x{GK} e4m3 fast", ridge_src=ridge.src_tag(), ridge8_src=ridge8.src_tag())
    nv = Nvml()
    try: dc = Dcgm()
    except Exception as e: dc = None; print("DCGM unavailable:", e, flush=True)
    sR, sG = torch.cuda.Stream(priority=-1), torch.cuda.Stream(priority=0)
    print(f"stream priorities: read {sR.priority}, GEMM {sG.priority}", flush=True)
    gemm = Gemm()

    # configs + bring-up (sink-off stage, then the check on every 1024th row)
    ref = read_cfg(unit, tab); bringup(unit, ref)
    parts = {}
    for st in P_STAGES:
        for nr in NR_LIST:
            ch = read_cfg(unit, tab, st, cps=1, grid_max=nr)
            assert ch.info()["ctas_per_sm_max"] == 1 and ch.info()["grid"] == nr, ch.info()
            parts[(st, nr)] = (ch, bringup(unit, ch))
    print(f"bring-up: reference {ref.info()} + {len(parts)} partition configs: all checks PASS, no flag", flush=True)

    # A: read-only timeit (2 rounds, rotated), GEMM alone
    tg = common.timeit(gemm, repeats=REPS); g_full = GFL / (tg["mean_us"] * 1e-6) / 1e12
    print(f"A GEMM alone: {tg['mean_us']:.2f} +- {tg['sd_us']:.2f} us = {g_full:.1f} TFLOP/s", flush=True)
    log(phase="A", variant="gemm_alone", us=tg["mean_us"], sd=tg["sd_us"], tflops=g_full, **ctx)
    names = ["ref"] + list(parts)
    ra = {k: [] for k in names}
    for rnd in range(2):
        order = names[rnd * 7 % len(names):] + names[: rnd * 7 % len(names)]
        for k in order:
            ch = ref if k == "ref" else parts[k][0]
            t = common.timeit(ch.launch, repeats=REPS); ra[k].append(t["mean_us"])
            log(phase="A", variant=str(k), round=rnd, **{x: t[x] for x in ("mean_us", "sd_us", "min_us", "max_us", "times_us")},
                info=ch.info(), **ctx)
    ro = float(np.mean(ra["ref"]))
    print(f"A read-only reference (full GPU, {ref.info()['grid']} CTAs): {ro:.2f} us ({ra['ref']})", flush=True)
    best = {}
    for nr in NR_LIST:
        v = {st: float(np.mean(ra[(st, nr)])) for st in P_STAGES}
        st = min(v, key=v.get); best[nr] = st
        print(f"A N_r={nr:3d}: " + ", ".join(f"st{s} {v[s]:.2f} us ({v[s] / ro:.3f})" for s in P_STAGES) + f"; best st{st}", flush=True)

    # A: power windows (read-only at several N_r, full reference, bulk read, GEMM alone)
    wins = [("ro_ref", ref.launch)] + [(f"ro_nr{nr}", parts[(best[nr], nr)][0].launch) for nr in (132, 100, 66, 44)]
    bulk = core.Bulk(tab, UNR=4, ld=0, blocks_per_sm=8)
    wins += [("bulk", bulk.launch), ("gemm_alone", gemm)]
    pw = {}
    for tag, fn in wins:
        us, n, tl = window(dc, nv, fn, f"proxy_{tag}")
        pw[tag] = (us, tl)
        log(phase="A_power", variant=tag, sustained_us=us, sustained_n=n, **tl, **ctx)
        print(f"A POWER {tag:12s}: {us:9.2f} us/launch (n={n}); energy {tl.get('energy_power_w', 0):.0f} W, sidecar "
              f"{tl.get('power_w_mean') or 0:.0f} W, SM clock {tl.get('sm_clock_mean') or 0:.0f}, throttle {tl.get('throttle_frac')}, "
              f"DCGM dram {tl.get('dcgm_dram_active')}, tensor {tl.get('dcgm_tensor_active')}, sm {tl.get('dcgm_sm_active')}", flush=True)

    # B: single challenge + GEMM stream, interleaved with full-GPU read-only
    resB = {}
    pts = [("ref", ref)] + [(nr, parts[(best[nr], nr)][0]) for nr in NR_LIST]
    for i, (nr, ch) in enumerate(pts):
        free = 132 - (132 if nr == "ref" else nr)
        tg_est = tg["mean_us"] * 132 / max(free, 1)
        ngemm = min(200, int(math.ceil(3.0 * ro / tg_est)) + 3)
        t0 = common.timeit(ref.launch, repeats=REPS)
        r = corun_point(ch.launch, gemm, ngemm, sR, sG, 50_000 + 1000 * i)
        t = float(np.mean(r["t_us"])); lo = float(np.mean(r["gemms_low"])) * GFL / (t * 1e-6) / 1e12
        it = float(np.mean(r["gemms_interp"])) * GFL / (t * 1e-6) / 1e12
        resB[nr] = (t, lo, it)
        print(f"B N_r={str(nr):>3s}: challenge {t:8.2f} +- {np.std(r['t_us']):.2f} us = {t / ro:.3f} x read-only "
              f"(adjacent ro {t0['mean_us']:.2f}); GEMM in window {lo:7.1f} (completed) / {it:7.1f} (interp) TFLOP/s = "
              f"{lo / g_full:.3f} / {it / g_full:.3f} of GEMM alone; ngemm {ngemm}, tail {np.mean(r['tail_us']):.0f} us, "
              f"GEMM start {np.mean(r['g0_us']):.1f} us", flush=True)
        log(phase="B", variant=f"nr{nr}", nr=nr, stages=ch.stages, ro_us=ro, ro_adjacent_us=t0["mean_us"], ratio=t / ro,
            gemm_tflops_low=lo, gemm_tflops_interp=it, gemm_full_tflops=g_full, ngemm=ngemm, **r, info=ch.info(), **ctx)

    # C: 2 s back to back, partitions near the frontier
    roS = pw["ro_ref"][0]
    for nr in (116, 100, 88, 66, 44):
        ch = parts[(best[nr], nr)][0]
        t, lo, it = resB[nr]
        gpc = max(it, 1.0) * 1e12 * (t * 1e-6) / GFL * 1.15          # GEMMs per challenge, from B, 15 % overfeed
        r = corun_window(ch.launch, gemm, gpc, sR, sG, nv, dc, f"C_nr{nr}")
        print(f"C N_r={nr:3d}: {r['us_per_challenge']:8.2f} us/challenge = {r['us_per_challenge'] / roS:.3f} x sustained "
              f"read-only ({roS:.2f}); GEMM {r['gemm_tflops']:7.1f} TFLOP/s = {r['gemm_tflops'] / g_full:.3f} of GEMM alone; "
              f"energy {r['energy_power_w']:.0f} W, clock {r.get('sm_clock_mean') or 0:.0f}, throttle {r.get('throttle_frac')}, "
              f"tensor {r.get('dcgm_tensor_active')}, dram {r.get('dcgm_dram_active')}, GEMM tail {r['gemm_tail_us']:.0f} us",
              flush=True)
        log(phase="C", variant=f"nr{nr}", nr=nr, stages=ch.stages, ro_sustained_us=roS, ratio=r["us_per_challenge"] / roS,
            gemm_full_tflops=g_full, **r, info=ch.info(), **ctx)
    if dc: dc.close()
    print("PROXY DONE", flush=True)

if __name__ == "__main__":
    if sys.argv[1] == "gate": gate()
    else: run(sys.argv[2])

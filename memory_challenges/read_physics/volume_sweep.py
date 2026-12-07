# volume_sweep (measured as cr_volume): does the read rate of sparse 128-B reads depend on the volume read per launch,
# and how many reads must be in flight inside one launch to reach peak? (README.md, "Sparse 128-B reads: volume per
# launch and concurrency within a launch")
# Kernel: the existing read-only challenge kernel, unchanged (core_ro.Challenge, U = 128, subset mode: S rows drawn by
# the seed with replacement, one 128-B unit per row at a keyed offset, XOR fold, bounds checks on). The region is random
# filler the size of the red-team exercise's declared table (48,000 MiB = 50.33 GB) viewed as 512-B rows, so one launch
# reads S random 128-B blocks anywhere in the region (about 16% of draws repeat a row at the 4 GiB point, far apart in
# time). Each timed launch gets a fresh seed and follows an L2 flush (a 256 MiB write), so nothing comes from L2.
#   Sweep 1: S = volume / 128 for 128 KiB ... 4 GiB, one warm-up and 15 timed launches each (CUDA events around one
#            launch), plus empty launches (S = 1 through the same kernel, and a trivial torch kernel); fit
#            time = a + volume / BW.
#   Sweep 2: S fixed at 2 GiB / 128; the number of active warps (grid size, warps per block) and the loads in flight
#            per thread (R) are reduced step by step; bandwidth against active warps and bytes in flight
#            (active warps x 128 B x units in flight per warp, units per warp = R x 32 / T).
# From the repository root (PYTHONPATH=.; one H100 80GB; no model needed, the region is filler):
#   python memory_challenges/read_physics/volume_sweep.py check     bring-up (optionally first under compute-sanitizer):
#                                                 a 256 MiB table, every configuration of both sweeps at small S,
#                                                 responses against core_ro.reference, error flags
#   python memory_challenges/read_physics/volume_sweep.py measure   both sweeps on the full region:
#                                                 results/volume_sweep/<job>.csv (one row per launch), <job>.json
#                                                 (summary), <job>.png (the two curves); plot_volume_sweep.py redraws
#                                                 sweep 2 against warps per SM and prints the README's numbers
import os, sys, json, time, glob, hashlib, subprocess
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import torch
import core, core_ro

OUT = f"{HERE}/results/volume_sweep"
JOB = os.environ.get("SLURM_JOB_ID", "local")
U, ROW = 128, 512
REGION = 48000 * 2 ** 20
KiB, MiB, GiB = 2 ** 10, 2 ** 20, 2 ** 30
VOLUMES = [128 * KiB, 512 * KiB, 2 * MiB, 8 * MiB, 32 * MiB, 128 * MiB, 512 * MiB, 2 * GiB, 4 * GiB]
REPS, FLUSH = 15, 256 * MiB
S2 = 2 * GiB // U
# candidates for the full configuration (T threads per row, R rows in flight per thread, block, blocks per SM; None =
# one-shot grid); the fastest at 2 GiB is sweep 1's configuration and sweep 2's starting point
FULL_CANDIDATES = [dict(T=8, R=4, block=256, bps=None), dict(T=8, R=4, block=256, bps=4), dict(T=8, R=4, block=256, bps=8),
                   dict(T=4, R=4, block=256, bps=4), dict(T=8, R=2, block=256, bps=8)]
# sweep 2: (T, R, block, blocks per SM or None, grid_n or None), from many warps to few
SWEEP2 = ([dict(T=8, R=R, block=256, bps=b, gridn=None) for R in (4, 2, 1) for b in (8, 4, 2, 1)]
          + [dict(T=8, R=R, block=blk, bps=1, gridn=None) for R in (4, 1) for blk in (128, 64)]
          + [dict(T=8, R=R, block=64, bps=None, gridn=g) for R in (4, 1) for g in (66, 33)])

def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)

def module_hash():
    # volume_sweep.py and volume_sweep_* (notes excluded), C-locale name order; recorded in the summary as cr_volume_hash
    files = sorted(f for f in [f"{HERE}/volume_sweep.py"] + glob.glob(f"{HERE}/volume_sweep_*")
                   if os.path.isfile(f) and not f.endswith(("_notes.md", "_release.py"))
                   and not os.path.basename(f).startswith(("volume_sweep_bench", "volume_sweep_selftest")))
    hs = hashlib.sha256()
    for f in sorted(files, key=lambda p: os.path.basename(p).encode()):
        with open(f, "rb") as fh: hs.update(fh.read())
    return hs.hexdigest()

def filler(nbytes, seed=20261204):
    t = torch.empty(nbytes // ROW, ROW, dtype=torch.uint8, device="cuda")
    g = torch.Generator(device="cuda").manual_seed(seed)
    flat = t.view(-1)
    for i in range(0, flat.numel(), GiB):
        n = min(GiB, flat.numel() - i)
        flat[i:i + n] = torch.randint(0, 256, (n,), generator=g, device="cuda", dtype=torch.uint8)
    return t

def make(table, S, c):
    kw = dict(blocks_per_sm=c.get("bps"), grid_n=c.get("gridn"))
    return core_ro.Challenge(table, U=U, S=S, T=c["T"], R=c["R"], ld=5, check=True, block=c["block"], **kw)

def geometry(ch, c):
    info = ch.info(); nsm = torch.cuda.get_device_properties(0).multi_processor_count
    occ = core_ro.ext().occupancy(ch.h, c["block"])
    resident = min(info["grid"], occ * nsm)
    warps = resident * (c["block"] // 32)
    units_per_warp = c["R"] * (32 // c["T"])
    return dict(grid=info["grid"], block=c["block"], regs=info["regs"], occupancy_blocks_per_sm=occ,
                active_warps=warps, active_warps_per_sm=round(warps / nsm, 3), units_in_flight_per_warp=units_per_warp,
                bytes_in_flight=warps * U * units_per_warp)

def cname(c):
    return f"T{c['T']}_R{c['R']}_b{c['block']}_" + (f"bps{c['bps']}" if c.get("bps") else f"g{c['gridn']}" if c.get("gridn") else "oneshot")

def gpu_info():
    p = torch.cuda.get_device_properties(0)
    q = "name,pci.bus_id,memory.total,memory.used,utilization.gpu,utilization.memory,power.draw,power.limit,clocks.sm,clocks.max.sm,clocks.max.mem,driver_version,vbios_version"
    try:
        smi = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
                              capture_output=True, text=True).stdout.strip()
    except Exception as e:
        smi, apps = f"nvidia-smi failed: {e}", ""
    return dict(torch_name=p.name, sms=p.multi_processor_count, total_memory=p.total_memory, uuid=str(p.uuid),
                l2_bytes=getattr(p, "L2_cache_size", None), nvidia_smi=smi, compute_apps=apps or "none",
                torch=torch.__version__, cuda=torch.version.cuda, cuda_visible=os.environ.get("CUDA_VISIBLE_DEVICES"))

class Timer:
    def __init__(self):
        self.flush = torch.zeros(FLUSH, dtype=torch.uint8, device="cuda")
        self.e0, self.e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    def once(self, fn):
        self.flush.add_(1)                       # evicts L2 (256 MiB written) before the timed launch
        self.e0.record(); fn(); self.e1.record(); torch.cuda.synchronize()
        return self.e0.elapsed_time(self.e1) * 1e3

# ----------------------------------------------------------------------------------------------------------- check
def check():
    h0 = module_hash()
    log(f"BRINGUP volume_sweep hash {h0[:12]}")
    t = filler(256 * MiB); tab = core.Table(tensors=[t])
    log(f"table: {tab.N} rows of {ROW} B")
    n = 0
    for S in (1, 4096, 70001):
        for c in FULL_CANDIDATES + SWEEP2:
            ch = make(tab, S, c)
            for seed in (11, -3):
                r = ch.response(seed); e = ch.error()
                ref = core_ro.reference(tab, U, seed, S)
                assert e == 0, (cname(c), S, seed, e)
                assert r == ref, (cname(c), S, seed, r, ref)
                n += 1
            del ch
    tm = Timer()
    ch = make(tab, 4096, FULL_CANDIDATES[0]); us = tm.once(lambda: ch.launch(5)); assert ch.error() == 0
    s = torch.cuda._sleep if hasattr(torch.cuda, "_sleep") else None
    if s: tm.once(lambda: s(0))
    torch.cuda.synchronize()
    log(f"check: {n} responses equal to the reference, error flags 0; smoke launch {us:.1f} us")

# --------------------------------------------------------------------------------------------------------- measure
def measure():
    os.makedirs(OUT, exist_ok=True)
    info = gpu_info(); log(f"GPU before allocation: {json.dumps(info)}")
    t0 = time.time(); reg = filler(REGION); tab = core.Table(tensors=[reg])
    log(f"region {REGION / GiB:.2f} GiB as {tab.N} rows of {ROW} B, filled in {time.time() - t0:.1f} s")
    tm = Timer(); rows = []; seed = [1000]
    def run(sweep, c, S, reps=REPS, extra=None):
        ch = make(tab, S, c); geo = geometry(ch, c)
        ch.launch(seed[0]); torch.cuda.synchronize(); seed[0] += 1               # warm-up launch
        ts = []
        for i in range(reps):
            us = tm.once(lambda: ch.launch(seed[0]))
            rows.append(dict(sweep=sweep, config=cname(c), volume_bytes=S * U, S=S, T=c["T"], R=c["R"], **geo,
                             bps=c.get("bps"), gridn=c.get("gridn"), launch=i, seed=seed[0], time_us=round(us, 3),
                             **(extra or {})))
            ts.append(us); seed[0] += 1
        err = ch.error(); assert err == 0, (cname(c), S, err)
        med = float(np.median(ts))
        log(f"{sweep} {cname(c)} S={S} ({S * U / MiB:.3f} MiB): median {med:.2f} us, min {min(ts):.2f}, max {max(ts):.2f}, "
            f"{S * U / med / 1e6:.3f} TB/s; warps {geo['active_warps']} ({geo['active_warps_per_sm']}/SM), in flight {geo['bytes_in_flight'] / MiB:.2f} MiB")
        del ch
        return med, geo
    # correctness on the full region (small S, so the torch reference stays cheap)
    for c in FULL_CANDIDATES[:2]:
        ch = make(tab, 65536, c)
        for sd in (7, 8):
            assert ch.response(sd) == core_ro.reference(tab, U, sd, 65536) and ch.error() == 0, cname(c)
        del ch
    log("full region: responses equal to the reference")
    # empty launches
    empty = {}
    ch = make(tab, 1, FULL_CANDIDATES[0]); ch.launch(1); torch.cuda.synchronize()
    ts = [tm.once(lambda: ch.launch(seed[0] + i)) for i in range(REPS)]; seed[0] += REPS
    empty["S1_same_kernel_us"] = float(np.median(ts)); del ch
    for i, us in enumerate(ts):
        rows.append(dict(sweep="empty", config="S1_same_kernel", volume_bytes=U, S=1, launch=i, time_us=round(us, 3)))
    if hasattr(torch.cuda, "_sleep"):
        torch.cuda._sleep(0); torch.cuda.synchronize()
        ts = [tm.once(lambda: torch.cuda._sleep(0)) for _ in range(REPS)]
        empty["torch_sleep0_us"] = float(np.median(ts))
        for i, us in enumerate(ts):
            rows.append(dict(sweep="empty", config="torch_sleep0", volume_bytes=0, S=0, launch=i, time_us=round(us, 3)))
    log(f"empty launches: {empty}")
    # the full configuration: fastest candidate at 2 GiB
    cand = []
    for c in FULL_CANDIDATES:
        med, geo = run("full_candidates", c, S2, reps=7)
        cand.append((med, c))
    best = min(cand, key=lambda x: x[0])[1]
    log(f"full configuration: {cname(best)}")
    # sweep 1
    s1 = []
    for V in VOLUMES:
        med, geo = run("volume", best, V // U)
        s1.append(dict(volume_bytes=V, median_us=med, eff_tbps=V / med / 1e6))
    x = np.array([r["volume_bytes"] for r in s1], dtype=np.float64); y = np.array([r["median_us"] for r in s1])
    def fit(mask):
        A = np.stack([np.ones(mask.sum()), x[mask]], 1)
        (a, b), *_ = np.linalg.lstsq(A, y[mask], rcond=None)
        bw = 1.0 / b / 1e6                                    # bytes per µs -> TB/s
        return dict(a_us=float(a), bw_tbps=float(bw), v50_bytes=float(a * bw * 1e6), v90_bytes=float(9 * a * bw * 1e6),
                    points=int(mask.sum()))
    fits = dict(all=fit(np.ones_like(x, dtype=bool)), ge_8MiB=fit(x >= 8 * MiB))
    log(f"fit: {json.dumps(fits)}")
    # sweep 2 (the full configuration first)
    s2 = []
    for c in [dict(best, gridn=None)] + SWEEP2:
        med, geo = run("in_flight", c, S2)
        s2.append(dict(config=cname(c), median_us=med, tbps=S2 * U / med / 1e6, **geo, R=c["R"], T=c["T"]))
    info_after = gpu_info()
    summary = dict(job=JOB, gpu=info, gpu_after=info_after, region_bytes=REGION, row_bytes=ROW, unit=U, reps=REPS,
                   flush_bytes=FLUSH, full_config=cname(best), full_candidates=[(cname(c), m) for m, c in cand],
                   empty=empty, sweep1=s1, fit=fits, sweep2=s2, kernel="core_ro.Challenge (ld 5, check on)",
                   core_ro_hash=core_ro.module_hash(), cr_volume_hash=module_hash())
    json.dump(summary, open(f"{OUT}/{JOB}.json", "w"), indent=1)
    keys = sorted({k for r in rows for k in r})
    with open(f"{OUT}/{JOB}.csv", "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows: f.write(",".join("" if r.get(k) is None else str(r.get(k)) for k in keys) + "\n")
    plot(summary, f"{OUT}/{JOB}.png")
    log(f"wrote {OUT}/{JOB}.csv ({len(rows)} launches), .json, .png")

def plot(s, path):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
    v = np.array([r["volume_bytes"] for r in s["sweep1"]]); bw = np.array([r["eff_tbps"] for r in s["sweep1"]])
    f = s["fit"]["all"]; vv = np.logspace(np.log10(v.min()), np.log10(v.max()), 200)
    ax[0].plot(v, bw, "o-", label="measured (median of 15)")
    ax[0].plot(vv, vv / (f["a_us"] + vv / (f["bw_tbps"] * 1e6)) / 1e6, "--", label=f"fit: a = {f['a_us']:.1f} µs, BW = {f['bw_tbps']:.2f} TB/s")
    ax[0].set_xscale("log", base=2); ax[0].set_xlabel("volume per launch (bytes)"); ax[0].set_ylabel("effective TB/s")
    ax[0].set_title("Sweep 1: volume per launch"); ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)
    for R in sorted({r["R"] for r in s["sweep2"]}):
        pts = sorted([(r["bytes_in_flight"], r["tbps"]) for r in s["sweep2"] if r["R"] == R])
        ax[1].plot([p[0] for p in pts], [p[1] for p in pts], "o", label=f"R = {R} loads in flight per thread")
    ax[1].set_xscale("log", base=2); ax[1].set_xlabel("bytes in flight (active warps × 128 B × units per warp)")
    ax[1].set_ylabel("TB/s at 2 GiB"); ax[1].set_title("Sweep 2: reads in flight"); ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path)

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    {"check": check, "measure": measure}[cmd]()

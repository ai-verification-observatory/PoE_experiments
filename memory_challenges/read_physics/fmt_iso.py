# fmt_iso.py: does the weight format change the read-only U = 128 challenge, or only the kernel?
# Background: core.Challenge U=128 took 181.2 us on the BF16 table (job 3448) and 181.0 us on the FP8 table (job 3542);
# the ridge8 read kernel at m = 0 took 172.0 us on the FP8 table (jobs 3541/3542) but never ran on BF16, and the two
# core numbers come from different jobs. This job measures both kernels on both formats on one GPU:
#   phase A  bf16    : real BF16 Qwen3-32B (62 GB resident), MLP table as bytes (rows 10,240 / 51,200 B)
#   phase B  fp8     : the same weights deployed to FP8 in place (ridge8.deploy_fp8; filler back to the BF16 footprint;
#                      rows 5,120 / 25,600 B)
#   phase A' bf16_re : BF16 reloaded from disk (A-B-A: drift and allocation placement show as A vs A')
# In every phase: core.Challenge(U=128, defaults) verified against core.reference, ridge8 v1 m = 0 at stages 3/4/6
# (sink-off bring-up 1/5/50 launches + byte-exact check on every 1024th row), then ROUNDS interleaved rounds of timeit
# (30 fresh seeds each, kernel order rotated per round). Rows -> results/fmt_iso.jsonl.
#   python memory_challenges/read_physics/fmt_iso.py gate      small synthetic BF16-shaped table (rows 10,240 / 51,200 B), check only
#   python memory_challenges/read_physics/fmt_iso.py run       the A-B-A job on the real model
import sys, os, gc, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import torch
import reads_common as common; import core, ridge8
from ridge8_run import PROV

N_EXPECT, U, ROUNDS, STAGES = 3604480, 128, 5, (3, 4, 6)
PEAK, BULK = 3350.0, 3078.0          # GB/s: HBM3 spec; core bulk read of all 50.33 GB (job 3448)

def log(**rec):
    common.log_row("fmt_iso", **{**PROV, "script": "read_physics/fmt_iso.py"}, **rec)

def gate():
    # m = 0 path of ridge8 on BF16-length rows (never run before): every stage x forced grid, sink-off stage first, then
    # every row checked byte-exact, twice; core U=128 on the same table verified against its reference
    torch.manual_seed(0)
    shapes = [(200, 10240), (130, 10240), (64, 51200), (77, 10240), (40, 51200), (19, 10240)]     # bytes per row
    ts = [torch.randint(0, 256, s, dtype=torch.uint8, device="cuda") for s in shapes]
    tab = core.Table(tensors=ts)
    print(f"gate table: {tab.M} matrices, {tab.N} rows, row bytes {sorted(set(tab.rb))}; ridge8 {ridge8.src_tag()}", flush=True)
    n = bad = 0
    for st in STAGES:
        for gmax in (0, 1, 2, 3):
            ch = ridge8.Ridge8(tab, 0, variant=1, stages=st, grid_max=gmax)
            if not ridge8.sinkoff_stage(ch, verbose=(n == 0)):
                print(f"GATE ABORT st={st} gmax={gmax}", flush=True); return
            for seed in (1, -7):
                ok, s = ridge8.check(ch, seed, 0, verbose=(n == 0)); n += 1
                if not ok: bad += 1; print(f"FAIL st={st} gmax={gmax} seed={seed}: {s}", flush=True)
            if st == 4 and gmax == 0 and not ridge8.determinism(ch, 3): bad += 1
    c = core.Challenge(tab, U=U)
    okc = c.response(7) == core.reference(tab, U, 7) and c.error() == 0
    print(f"core U=128 on the gate table: {'PASS' if okc else 'FAIL'}", flush=True)
    bad += 0 if okc else 1
    print(f"GATE {'PASS' if bad == 0 else 'FAIL'}: {n} checks, {bad} failures", flush=True)

def byte_table(W):
    mt = common.mlp_table(W)
    tab = core.Table(mt=mt, tensors=[W[k].view(torch.uint8) for k in mt["keys"]])
    assert tab.N == N_EXPECT, tab.N
    return tab

def phase(name, W, ctx):
    # everything that holds pointers into W lives and dies in here, so nothing is launched on freed memory later
    tab = byte_table(W)
    print(f"[{name}] table: {tab.M} matrices, {tab.N} rows, row bytes {sorted(set(tab.rb))}, {tab.n_bytes / 1e9:.2f} GB", flush=True)
    kern = {}
    c = core.Challenge(tab, U=U)
    okc = c.response(7) == core.reference(tab, U, 7) and c.error() == 0
    print(f"[{name}] core U=128 verify seed 7: {'PASS' if okc else 'FAIL'}", flush=True)
    if not okc: raise SystemExit("core verify failed")
    kern["core_U128"] = (c.launch, dict(kernel="core", **{k: v for k, v in core.DEFAULTS[U].items()}))
    for st in STAGES:
        ch = ridge8.Ridge8(tab, 0, variant=1, stages=st)
        if not ridge8.sinkoff_stage(ch): raise SystemExit(f"[{name}] SINK-OFF FLAG st={st}: stop")
        ok, s = ridge8.check(ch, 2000 + st, dshift=10, verbose=False)
        if not ok: raise SystemExit(f"[{name}] ridge8 check failed st={st}: {s}")
        kern[f"ridge8_m0_st{st}"] = (ch.launch, dict(kernel="ridge8_v1_m0", check=s, **ch.info()))
        print(f"[{name}] ridge8 m=0 st{st}: check {s}, info {ch.info()}", flush=True)
    names = list(kern)
    res = {k: [] for k in names}
    for r in range(ROUNDS):
        order = names[r % len(names):] + names[: r % len(names)]
        for k in order:
            t = common.timeit(kern[k][0])
            res[k].append(t["mean_us"])
            log(phase=name, variant=k, round=r, unit_bytes=U, rows=tab.N, table_bytes=tab.n_bytes, **kern[k][1], **ctx,
                **{x: t[x] for x in ("mean_us", "sd_us", "min_us", "median_us", "max_us", "repeats", "times_us")})
        print(f"[{name}] round {r}: " + ", ".join(f"{k} {res[k][-1]:.2f}" for k in names), flush=True)
    del kern, c, ch, tab
    return res

def run():
    gpu = str(torch.cuda.get_device_properties(0).uuid)
    print(f"GPU {gpu}; provenance {PROV}", flush=True)
    out = {}
    W = common.load_weights()
    out["bf16"] = phase("bf16", W, dict(fmt="bf16", footprint="BF16 model 62 GB", gpu_uuid=gpu))
    filler, dinfo = ridge8.deploy_fp8(W)
    out["fp8"] = phase("fp8", W, dict(fmt="fp8", footprint=f"FP8 model + filler {dinfo['footprint_bytes'] / 1e9:.1f} GB",
                                      gpu_uuid=gpu))
    del W, filler; gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache()
    W = common.load_weights()
    out["bf16_re"] = phase("bf16_re", W, dict(fmt="bf16", footprint="BF16 model 62 GB (reloaded)", gpu_uuid=gpu))
    print("\nSUMMARY (mean over rounds of the per-round mean, us; [min, max] over rounds)", flush=True)
    names = list(out["bf16"])
    for k in names:
        line = []
        for p in ("bf16", "fp8", "bf16_re"):
            v = out[p][k]; m = float(np.mean(v)); gbs = N_EXPECT * U / m / 1e3
            line.append(f"{p} {m:7.2f} [{min(v):.2f}, {max(v):.2f}] = {gbs:5.0f} GB/s ({gbs / PEAK:.3f} spec, {gbs / BULK:.3f} bulk)")
        a = (np.mean(out["bf16"][k]) + np.mean(out["bf16_re"][k])) / 2
        print(f"SUM {k:16s} " + " | ".join(line) + f" | fp8 / mean(bf16, bf16_re) {np.mean(out['fp8'][k]) / a:.4f}", flush=True)
    for p in out:
        cr = np.mean(out[p]["core_U128"])
        best = min((np.mean(out[p][k]), k) for k in names if k != "core_U128")
        print(f"KERNEL [{p}] best ridge8 {best[1]} {best[0]:.2f} us / core {cr:.2f} us = {best[0] / cr:.4f}", flush=True)
    print("FMT_ISO DONE", flush=True)

if __name__ == "__main__":
    {"gate": gate, "run": run}[sys.argv[1]]()

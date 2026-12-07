# Job driver of the ridge8 module (A8: FP8-deployed Qwen3-32B, 128 B units, FP8 wgmma response). Run from the
# repository root (PYTHONPATH=.):
#   python memory_challenges/read_physics/ridge8_run.py quant_anchor           anchor (a): our quantiser vs Qwen/Qwen3-8B-FP8, bit-exact
#   python memory_challenges/read_physics/ridge8_run.py check_small [VARIANTS]  bring-up on small synthetic FP8 tensors (check only)
#   python memory_challenges/read_physics/ridge8_run.py sweep VARIANTS MS [FLAGS]  real FP8 model: anchors, per-m config scan, interleaved
#                                                                  a/b, compute-only, yardsticks, power windows
#   python memory_challenges/read_physics/ridge8_run.py report JOB              tables of a sweep job (login node, no GPU)
import sys, os, time, json, subprocess, glob
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import numpy as np
import torch
import reads_common as common; import core, ridge8

SPEC_TFLOPS = 1978.9         # H100 SXM dense FP8 (E4M3, FP32 accumulate), spec sheet
NROWS = 3604480
GF_PER_M = 2.0 * 128 * NROWS / 1e9      # 0.9228 GFLOP per unit m

def commit():
    try:
        return subprocess.run(["git", "-C", REPO, "rev-parse", "--short=12", "HEAD"], capture_output=True, text=True).stdout.strip()
    except Exception:
        return "unknown"

PROV = dict(commit=commit(), script="read_physics/ridge8_run.py", model="Qwen/Qwen3-32B",
            snapshot=common.snapshot_name(), src=ridge8.src_tag(),
            quantiser="ridge8.quant_fp8 (Qwen 128x128 block recipe, BF16 arithmetic)",
            seeds="timeit: warm-up -1,-2,..; repeats 1..30 (consecutive per timeit call)")

def flops(m, rows=NROWS):
    return 2.0 * 128 * m * rows

def log(**rec):
    common.log_row("ridge8", **PROV, **rec)

# ------------------------------------------------------------------------------------------------------ anchor (a)
def quant_anchor(models="Qwen/Qwen3-8B-FP8"):
    from safetensors import safe_open
    from common.paths import model_cache
    hub = model_cache()                                     # <POE_MODEL_CACHE>
    for fp8_repo in models.split(","):
        master = fp8_repo.removesuffix("-FP8")
        pdir = glob.glob(f"{hub}/models--{fp8_repo.replace('/', '--')}/snapshots/*")[0]
        mdir = glob.glob(f"{hub}/models--{master.replace('/', '--')}/snapshots/*")[0]
        idx = lambda d: {k: f for f in glob.glob(f"{d}/*.safetensors") for k in safe_open(f, "pt").keys()}
        pub, mst = idx(pdir), idx(mdir)
        get = lambda ix, k: safe_open(ix[k], "pt", device="cuda").get_tensor(k)
        skeys = sorted([k for k in pub if k.endswith(".weight_scale_inv")],
                       key=lambda k: (int(k.split(".")[2]) if k.startswith("model.layers.") else -1, k))
        print(f"ANCHOR-A {fp8_repo} (snapshot {os.path.basename(pdir)}) vs master {master} (snapshot {os.path.basename(mdir)}): "
              f"{len(skeys)} quantised tensors in the published checkpoint", flush=True)
        n = same_c = ns = same_s = 0; per_layer = {}; dt = set(); notlin = []
        for sk in skeys:
            w = sk.removesuffix("_scale_inv")
            if not ridge8.is_linear(w): notlin.append(w)
            W, c, s = get(mst, w), get(pub, w), get(pub, sk)
            dt.add((str(W.dtype), str(c.dtype), str(s.dtype)))
            codes, S, nz = ridge8.quant_fp8(W)
            sc = int((S.float() == s.float()).sum()); cc = int((codes.view(torch.uint8) == c.view(torch.uint8)).sum())
            assert codes.shape == c.shape and S.shape == s.shape, (w, codes.shape, c.shape, S.shape, s.shape)
            same_s += sc; ns += s.numel(); same_c += cc; n += c.numel()
            L = int(w.split(".")[2]); a = per_layer.setdefault(L, [0, 0, 0, 0])
            a[0] += cc; a[1] += c.numel(); a[2] += sc; a[3] += s.numel()
            if cc != c.numel() or sc != s.numel():
                print(f"  MISMATCH {w}: codes {cc}/{c.numel()}, scales {sc}/{s.numel()}, zero blocks {nz}", flush=True)
            del W, c, s, codes, S
        ours = sorted(k for k in mst if ridge8.is_linear(k))
        cover = set(ours) == {k.removesuffix("_scale_inv") for k in skeys}
        for L in sorted(per_layer):
            a = per_layer[L]
            print(f"  layer {L:2d}: codes identical {a[0]}/{a[1]}, scales identical {a[2]}/{a[3]}", flush=True)
        ok = same_c == n and same_s == ns and cover
        print(f"ANCHOR-A {'PASS' if ok else 'FAIL'} {fp8_repo}: codes identical {same_c}/{n} ({same_c / n:.9f}), scales "
              f"identical {same_s}/{ns} ({same_s / ns:.9f}); dtypes (master, codes, scales) {sorted(dt)}; our linear-key set "
              f"== published quantised set: {cover} ({len(ours)} vs {len(skeys)}); non-linear quantised keys: {notlin[:5]}",
              flush=True)
        log(variant="anchor_quant", fp8_repo=fp8_repo, fp8_snapshot=os.path.basename(pdir), master=master,
            master_snapshot=os.path.basename(mdir), tensors=len(skeys), codes_identical=same_c, codes=n,
            scales_identical=same_s, scales=ns, key_sets_equal=cover, passed=ok, layers=len(per_layer))

# ------------------------------------------------------------------------------------------------------- bring-up
def small_table():
    torch.manual_seed(0)
    shapes = [(200, 5120), (130, 5120), (64, 25600), (77, 5120), (40, 25600), (19, 5120)]     # FP8 elements (bytes)
    ts = [(torch.randn(s, device="cuda") * 60).clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8) for s in shapes]
    tab = core.Table(tensors=ts)
    cbuf = (torch.randn(1 << 20, device="cuda") * 60).clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)  # 1 MB
    return tab, cbuf

def check_mid(variants="1", seconds=1.0):
    # mid-size synthetic table (12 gate-shaped + 4 down-shaped FP8 matrices, 327,680 rows: many tiles per CTA at the
    # full grid): per config >= `seconds` of sink-off launches with error-flag checks, then the sink-on check
    torch.manual_seed(0)
    shapes = [(25600, 5120)] * 12 + [(5120, 25600)] * 4
    ts = [(torch.randn(s, device="cuda") * 60).clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8) for s in shapes]
    tab = core.Table(tensors=ts)
    cbuf = ts[0].flatten()[: 8 << 20].clone()
    print(f"mid table: {tab.M} matrices, {tab.N} rows; kernel source {ridge8.src_tag()}", flush=True)
    n = bad = 0
    for v in [int(x) for x in variants.split(",")]:
        for m in ridge8.MS8:
            for co in (False, True):
                for stages in (3, 4, 6):
                    if ridge8.smem_bytes(m, v, stages) > 227 * 1024: continue
                    ch = ridge8.Ridge8(tab, m, variant=v, stages=stages, compute_only=co, cbuf=cbuf)
                    if not ridge8.sinkoff_stage(ch):
                        print(f"CHECK_MID ABORT v{v} m={m} co={co} st={stages}", flush=True); return
                    t0 = time.time(); k = 0
                    while time.time() - t0 < seconds:
                        for _ in range(20): k += 1; ch.launch(10 ** 6 + k)
                        torch.cuda.synchronize()
                        if ch.error(): print(f"CHECK_MID FLAG v{v} m={m} co={co} st={stages}: {ch.error()}", flush=True); return
                    ok, st = ridge8.check(ch, 31, dshift=6, verbose=False); n += 1
                    if not ok: bad += 1; print(f"FAIL mid v{v} m={m} co={co} st={stages}: {st}", flush=True)
                print(f"mid v{v} m={m} done: {n} checks, {bad} failures, {k} sink-off launches in the last config; {ch.info()}", flush=True)
    print(f"CHECK_MID {'PASS' if bad == 0 else 'FAIL'}: {n} checks, {bad} failures", flush=True)

def check_small(variants="1,2,3", ms=None):
    # every (variant, m, CO/fused, ring depth, forced small grid) on 530 rows, all rows checked, 2 seeds; subsets
    tab, cbuf = small_table()
    print(f"small table: {tab.M} matrices, {tab.N} rows; kernel source {ridge8.src_tag()}", flush=True)
    MSL = [int(x) for x in ms.split(",")] if ms else list(ridge8.MS8)
    n = bad = 0
    # first: one config, verbose (the first run of the new kernel: a few rows, every row checked)
    for v in [int(x) for x in variants.split(",")]:
        for m in MSL:
            for co in (False, True):
                for stages, gmax in ((2, 0), (3, 2), (4, 1), (6, 3), (3, 1), (4, 3), (6, 0)):
                    if ridge8.smem_bytes(m, v, stages) > 227 * 1024: continue
                    ch = ridge8.Ridge8(tab, m, variant=v, stages=stages, compute_only=co, cbuf=cbuf, grid_max=gmax)
                    if not ridge8.sinkoff_stage(ch, verbose=(n < 3)):     # sink-off path first (1, 5, 50 launches)
                        print(f"CHECK_SMALL ABORT at v{v} m={m} co={co} stages={stages} gmax={gmax}", flush=True); return
                    for seed in (1, -7):
                        ok, st = ridge8.check(ch, seed, 0, verbose=(n < 3)); n += 1
                        if not ok:
                            bad += 1; print(f"FAIL v{v} m={m} co={co} stages={stages} gmax={gmax} seed={seed}: {st}", flush=True)
                    if stages == 4 and not ridge8.determinism(ch, 3): bad += 1
            print(f"v{v} m={m} done: {n} checks, {bad} failures; info {ch.info()}", flush=True)
        for m in (0, 64, 512):
            if m not in MSL: continue
            g = torch.sort(torch.randint(0, tab.N, (300,), device="cuda", dtype=torch.int32)).values.contiguous()
            ch = ridge8.Ridge8(tab, m, variant=v, stages=3, rows=g, grid_max=2)
            if not ridge8.sinkoff_stage(ch): print("CHECK_SMALL ABORT subset", flush=True); return
            ok, st = ridge8.check(ch, 5, 0, verbose=False); n += 1
            if not ok: bad += 1; print(f"FAIL v{v} subset m={m}: {st}", flush=True)
        for m in (64, 512):
            if m in MSL: ridge8.check(ridge8.Ridge8(tab, m, variant=v, stages=4), 11, 0)
    print(f"CHECK_SMALL {'PASS' if bad == 0 else 'FAIL'}: {n} checks, {bad} failures", flush=True)

if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "quant_anchor": quant_anchor(*sys.argv[2:])
    elif cmd == "check_small": check_small(*sys.argv[2:])
    elif cmd == "check_mid": check_mid(*sys.argv[2:])
    elif cmd == "sweep":
        import ridge8_sweep; ridge8_sweep.sweep(*sys.argv[2:])
    elif cmd == "report":
        import ridge8_sweep; ridge8_sweep.report(*sys.argv[2:])
    else: raise SystemExit(f"unknown command {cmd}")

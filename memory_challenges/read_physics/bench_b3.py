# bench_b3: the shared harness of the BLAKE3 challenge-response optimisation (README.md). One module per track:
#   b3_u32, b3_u64, b3_u128 (sparse challenge, U bytes per row) and b3_bulk (every byte), in read_physics/<module>.py.
# The response is FIXED: the standard BLAKE3 keyed hash (first 32 bytes) of the challenged units concatenated in slot
# order (core.py's rows and units), or of every MLP matrix in table order (bulk), with the key words of core_b3.key_words_np.
# Every candidate must reproduce core_b3's reference bit for bit (that reference passes all 35 official BLAKE3 keyed test
# vectors). Module interface:
#   U = 32 | 64 | 128 | None (bulk);  VARIANTS = [names]
#   make(table, variant, S=None, check=True) -> launcher with launch(seed) (enqueue only, for timing), response(seed)
#       (hex of the 32 output bytes, as core_b3.words_hex), error() (int, 0 = no flag), info() (dict)
#   bulk modules ignore S.
# From the repository root (PYTHONPATH=., POE_MODEL_CACHE set; one H100 80GB):
#   python memory_challenges/read_physics/bench_b3.py MODULE --bringup [--variants a,b]   synthetic tables, every S,
#                     both check modes (optionally under compute-sanitizer with HK_SANITIZE=1)
#   python memory_challenges/read_physics/bench_b3.py MODULE [--variants a,b] [--tag T]   real Qwen3-32B weights:
#                     verify, then time, interleaved with NH and the current BLAKE3
import os, sys, json, time, glob, hashlib, argparse, importlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import reads_common as common; import core, core_b3

HERE = os.path.dirname(os.path.abspath(__file__))
IDEAL_CPS = 36.7e9            # compressions/s at the ALU-pipe floor (64 rotate/xor instructions per round, 1.98 GHz)
CUR_CPS = 30.7e9              # with the instruction mix ptxas emits for core_b3 (77 ALU instructions per round)
BASE_B3 = {32: dict(P=2, ld=0, block=128), 64: dict(P=1, ld=0, block=256, blocks_per_sm=4),
           128: dict(P=1, ld=1, block=128), None: dict(P=1, ld=1, block=256)}     # core_b3 best (job 3998)

def module_hash(module):
    files = [f"{HERE}/{module}.py"] + glob.glob(f"{HERE}/{module}_*")
    skip = lambda f: f.endswith("_notes.md") or f.endswith("_release.py") or os.path.basename(f).startswith((f"{module}_bench", f"{module}_selftest"))
    h = hashlib.sha256()
    for f in sorted(f for f in files if os.path.isfile(f) and not skip(f)):
        with open(f, "rb") as fh: h.update(fh.read())
    return h.hexdigest()

def ledger_record(module, variant, job):
    # the bring-up passed for this variant (the original cluster also recorded it in a sanitizer ledger that gated timing)
    print(f"   BRINGUP PASS: {module} {variant} (source {module_hash(module)[:12]})", flush=True)

def compressions(nbytes):
    nch = max(1, -(-nbytes // 1024))
    return -(-nbytes // 64) + (nch - 1)

def synthetic_tables():
    torch.manual_seed(0)
    out = []
    for name, shapes in (("small", [(40, 5120), (40, 5120), (8, 25600), (33, 5120), (40, 5120), (7, 25600)]),
                         ("big", [(160, 5120), (96, 25600)] * 6)):
        ts = [torch.randint(-2 ** 15, 2 ** 15, s, dtype=torch.int16, device="cuda").view(torch.bfloat16) for s in shapes]
        out.append((name, core.Table(tensors=ts), ts))
    return out

def bringup(mod, module, variants):
    job = os.environ.get("SLURM_JOB_ID", "local"); h0 = module_hash(module)
    print(f"BRINGUP {module} hash {h0[:12]} variants {variants}", flush=True)
    if not core_b3.test_vectors(): print("BRINGUP FAILED (reference test vectors)"); raise SystemExit(1)
    tables = synthetic_tables()
    Ss = (None,) if mod.U is None else (None, 1, 2, 37, 300, 1000)
    seeds = (1, -5)
    refs = {}
    for name, tab, _ in tables:
        for S in Ss:
            for seed in seeds:
                refs[(name, S, seed)] = core_b3.bulk_reference(tab, seed) if mod.U is None else core_b3.reference(tab, mod.U, seed, S)
    for v in variants:
        n = 0
        for name, tab, _ in tables:
            for chk in (True, False):
                for S in Ss:
                    ch = mod.make(tab, v, S=S, check=chk)
                    for seed in seeds:
                        got = ch.response(seed); torch.cuda.synchronize(); err = ch.error(); n += 1
                        if got != refs[(name, S, seed)] or err:
                            print(f"BRINGUP FAIL {module} {v} table={name} check={chk} S={S} seed={seed}: {got} vs "
                                  f"{refs[(name, S, seed)]} err={err}", flush=True)
                            print("BRINGUP FAILED", flush=True); raise SystemExit(1)
        if module_hash(module) != h0: print("BRINGUP ABORTED: the module's source changed during the run"); raise SystemExit(1)
        print(f"   BRINGUP {module} {v}: {n} checks ok", flush=True)
        ledger_record(module, v, job)
    print("BRINGUP DONE", flush=True)

def timed(module, name, launcher, U, N, useful, tab, tag, extra):
    t = common.timeit(launcher.launch, repeats=30, warmup_ms=300)
    f = core.row_fields(t, useful)
    rec = dict(variant=name, unit_bytes=U, rows=N, useful_bytes=useful, footprint_bytes=tab.n_bytes, data="real", load="idle",
               tag=tag, construction="blake3-standard", **t, **f, **(extra or {}))
    common.log_row(module, **rec)
    print(f"   {name:40s} mean {t['mean_us']:10.2f} sd {t['sd_us']:7.2f} min {t['min_us']:10.2f} us  "
          f"{f['GBps_useful']:8.1f} GB/s useful", flush=True)
    return t["mean_us"]

def run(mod, module, variants, tag):
    t0 = time.time()
    W = common.load_weights()
    mt = common.mlp_table(W)
    tab = core.Table(mt=mt, tensors=[W[k] for k in mt["keys"]])
    N, U = tab.N, mod.U
    nbytes = tab.n_bytes if U is None else N * U
    comps = compressions(nbytes)
    print(f"table: {N} rows, {tab.n_bytes / 1e9:.2f} GB; message {nbytes / 1e6:.1f} MB, {comps / 1e6:.2f} M compressions "
          f"(hash alone: {comps / IDEAL_CPS * 1e6:.1f} us ideal, {comps / CUR_CPS * 1e6:.1f} us at the current mix)", flush=True)
    seeds = (11 + (U or 0), -12 - (U or 0))
    if U is None:
        refs = None                                  # bulk: agreement with the core_b3 baseline, plus the layer-0 reference
        small = core.Table(tensors=[W[k] for k in mt["keys"][:3]])
        sref = core_b3.bulk_reference(small, 3)
    else:
        refs = {s: core_b3.reference(tab, U, s) for s in seeds}
        sref = core_b3.reference(tab, U, 5, 100000)
    base = core_b3.Bulk(tab, **BASE_B3[None]) if U is None else core_b3.Challenge(tab, U=U, **BASE_B3[U])
    if refs is None: refs = {s: base.response(s) for s in seeds}
    cands = {}
    for v in variants:
        ch = mod.make(tab, v)
        ok = all(ch.response(s) == refs[s] for s in seeds) and ch.error() == 0
        if U is None:
            ok = ok and mod.make(small, v).response(3) == sref
        else:
            ok = ok and mod.make(tab, v, S=100000).response(5) == sref
        print(f"verify {module} {v}: {'PASS' if ok else 'FAIL'}", flush=True)
        if ok: cands[v] = ch
    print(f"real-weight verification done ({time.time() - t0:.0f}s)", flush=True)
    nh = core.Bulk(tab, UNR=4, ld=0, check=True) if U is None else core.Challenge(tab, U=U)
    res = {}
    for rep in ("_a", "_b"):
        nh_us = timed(module, f"baseline_nh_core{rep}", nh, U, N, nbytes, tab, tag, dict(hash="nh"))
        b3_us = timed(module, f"baseline_core_b3{rep}", base, U, N, nbytes, tab, tag, dict(hash="blake3", **base.info()))
        floor = max(nh_us, comps / IDEAL_CPS * 1e6)
        for v, ch in cands.items():
            us = timed(module, f"{v}{rep}", ch, U, N, nbytes, tab, tag,
                       dict(hash="blake3", nh_us=nh_us, core_b3_us=b3_us, floor_us=floor, **ch.info()))
            res.setdefault(v, []).append((us, nh_us, b3_us, floor))
    print(f"\nSUMMARY {module} (tag {tag}): mean of 2 interleaved repeats; floor = max(NH read, hash at {IDEAL_CPS / 1e9:.1f} G compressions/s)")
    for v, xs in res.items():
        us, nh_us, b3_us, fl = (float(np.mean([x[i] for x in xs])) for i in range(4))
        print(f"   {v:30s} {us:10.2f} us  = {us / nh_us:.3f} x NH ({nh_us:.1f})  {us / b3_us:.3f} x core_b3 ({b3_us:.1f})  "
              f"{us / fl:.3f} x floor ({fl:.1f})", flush=True)
    for v in variants:
        if v not in cands: print(f"   {v:30s} FAILED verification, not timed")
    print(f"done ({time.time() - t0:.0f}s)")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("module"); ap.add_argument("--variants"); ap.add_argument("--bringup", action="store_true")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    assert a.module in ("b3_u32", "b3_u64", "b3_u128", "b3_bulk"), a.module
    mod = importlib.import_module(a.module)
    variants = a.variants.split(",") if a.variants else list(mod.VARIANTS)
    assert all(v in mod.VARIANTS for v in variants), variants
    if a.bringup: bringup(mod, a.module, variants)
    else: run(mod, a.module, variants, a.tag)

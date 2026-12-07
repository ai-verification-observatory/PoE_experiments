# Job driver of the core module (from the repository root, PYTHONPATH=.):
#   python memory_challenges/read_physics/core_run.py check_small            check-only on small synthetic tensors (few rows)
#   python memory_challenges/read_physics/core_run.py measure [plan]         real weights: all-row checks, then the timed variants
import sys, os, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import reads_common as common; import core

def check_small():
    torch.manual_seed(0)
    shapes = [(40, 5120), (40, 5120), (8, 25600), (33, 5120), (40, 5120), (7, 25600)]     # BF16 elements
    ts = [torch.randint(-2 ** 15, 2 ** 15, s, dtype=torch.int16, device="cuda").view(torch.bfloat16) for s in shapes]
    tab = core.Table(tensors=ts)
    print("l2 fetch granularity (default):", core.l2_fetch(), flush=True)
    n = bad = 0
    for U in (32, 64, 128):
        for T in (U // 16, 1):
          for R in ((1, 2, 4, 8) if T > 1 else (1, 2, 4)):
            for ld in ((0, 1, 2, 3, 4, 5) if T > 1 else (0,)):
                for check in (True, False):
                    for S in (None, 1, 37, 300):
                        ch = core.Challenge(tab, U=U, S=S, R=R, ld=ld, check=check, T=T)
                        for seed in (1, 2, -5):
                            got, ref = ch.response(seed), core.reference(tab, U, seed, S)
                            err = ch.error(); n += 1
                            if got != ref or err:
                                bad += 1
                                print(f"FAIL U={U} T={T} R={R} ld={ld} check={check} S={S} seed={seed}: {got:#x} vs {ref:#x} err={err}")
        print(f"U={U} done: {n} checks, {bad} failures", flush=True)
    for UNR in (2, 4, 8):
        for ld in (0, 1, 3):
            for check in (True, False):
                b = core.Bulk(tab, UNR=UNR, ld=ld, check=check)
                for seed in (1, 7):
                    got, ref = b.response(seed), core.bulk_reference(tab, seed); err = b.error(); n += 1
                    if got != ref or err:
                        bad += 1; print(f"FAIL bulk UNR={UNR} ld={ld} check={check} seed={seed}: {got:#x} vs {ref:#x} err={err}")
    print(f"check_small: {n} checks, {bad} failures; sample info {ch.info()} {b.info()}", flush=True)
    print("CHECK_SMALL", "PASS" if bad == 0 else "FAIL")

def check_persist():
    # the persistent (block-strided tile) path on small synthetic tensors: grid smaller than the tile count
    torch.manual_seed(1)
    shapes = [(40, 5120), (40, 5120), (8, 25600), (33, 5120), (40, 5120), (7, 25600)]
    ts = [torch.randint(-2 ** 15, 2 ** 15, s, dtype=torch.int16, device="cuda").view(torch.bfloat16) for s in shapes]
    tab = core.Table(tensors=ts)
    n = bad = 0
    for U in (32, 64, 128):
        for T in (U // 16, 1):
            for R in (1, 4):
                for block in (64, 256):
                    for grid_n in (None, 3):
                        for check in (True, False):
                            for S in (None, 37, 300):
                                ch = core.Challenge(tab, U=U, S=S, R=R, check=check, T=T, block=block, grid_n=grid_n)
                                for seed in (3, -9):
                                    got, ref = ch.response(seed), core.reference(tab, U, seed, S); err = ch.error(); n += 1
                                    if got != ref or err:
                                        bad += 1; print(f"FAIL U={U} T={T} R={R} block={block} grid={grid_n} check={check} S={S}: {got:#x} vs {ref:#x} err={err}")
    for U in (32, 64, 128):
        for T in (1, 2, 4):
            if T >= U // 16: continue
            for R in (1, 2, 4):
                for ld in (0, 5):
                    for S in (None, 37):
                        for grid_n in (None, 2):
                            ch = core.Challenge(tab, U=U, S=S, R=R, ld=ld, T=T, block=64, grid_n=grid_n)
                            got, ref = ch.response(8), core.reference(tab, U, 8, S); n += 1
                            if got != ref or ch.error(): bad += 1; print(f"FAIL U={U} T={T} R={R} ld={ld} S={S} grid={grid_n}")
    for ld in (1, 2, 3, 4, 5):
        ch = core.Challenge(tab, U=64, S=None, R=2, ld=ld, block=64, grid_n=2)
        got, ref = ch.response(4), core.reference(tab, 64, 4); n += 1
        if got != ref or ch.error(): bad += 1; print(f"FAIL ld={ld} persistent")
    print("CHECK_PERSIST", "PASS" if bad == 0 else "FAIL", f"{n} checks, {bad} failures")

def timed(name, launcher, U, rows, useful, tab, extra=None, inner=1, repeats=30):
    t = common.timeit(launcher.launch, repeats=repeats, warmup_ms=300, inner=inner)
    f = core.row_fields(t, useful); f["rows_per_s"] = rows / (t["mean_us"] * 1e-6)
    rec = dict(variant=name, unit_bytes=U, rows=rows, useful_bytes=useful, footprint_bytes=tab.n_bytes, data="real",
               load="idle", **t, **f, **(extra or {}))
    common.log_row("core", **rec)
    print(f"{name:42s} U={U!s:>4} mean {t['mean_us']:9.2f} sd {t['sd_us']:6.2f} min {t['min_us']:9.2f} "
          f"med {t['median_us']:9.2f} max {t['max_us']:9.2f} us  {f['GBps_useful']:8.1f} GB/s useful  "
          f"{f['sectors_per_s'] / 1e9:6.2f} Gsect/s  frac {f['frac_peak']:.3f}  {extra or ''}", flush=True)
    return t

def verify(ch, tab, U, seeds, S=None):
    ok = True
    for seed in seeds:
        got, ref = ch.response(seed), core.reference(tab, U, seed, S); err = ch.error()
        if got != ref or err:
            ok = False; print(f"FAIL verify U={U} R={ch.R} ld={ch.ld} check={ch.check} S={S} seed={seed}: {got:#x} vs {ref:#x} err={err}")
    return ok

def measure(plan="explore1"):
    W = common.load_weights()
    mt = common.mlp_table(W)
    tab = core.Table(mt=mt, tensors=[W[k] for k in mt["keys"]])
    print(f"table: {tab.M} matrices, {tab.N} rows, {tab.n_bytes / 1e9:.2f} GB; l2 fetch default {core.l2_fetch()}", flush=True)
    t0 = time.time()
    # all-row checks of the base configuration, every U, a few seeds; and a subset check
    good = True
    for U in (32, 64, 128):
        ch = core.Challenge(tab, U=U, R=4, ld=0, check=True)
        good &= verify(ch, tab, U, (11, 12, -3))
        chs = core.Challenge(tab, U=U, S=100000, R=4, ld=0, check=True)
        good &= verify(chs, tab, U, (21,), S=100000)
    small = core.Table(tensors=[W[k][:48] for k in mt["keys"][:6]])
    for UNR in (4, 8):
        b = core.Bulk(small, UNR=UNR, ld=0, check=True)
        for seed in (5, 6):
            got, ref = b.response(seed), core.bulk_reference(small, seed)
            if got != ref or b.error(): good = False; print(f"FAIL bulk small UNR={UNR} seed={seed}")
    print(f"all-row checks {'PASS' if good else 'FAIL'} ({time.time() - t0:.0f}s)", flush=True)
    if not good:
        print("MEASURE ABORTED: checks failed"); return
    N = tab.N
    l2def = core.l2_fetch()
    def chal(U, R=4, ld=0, check=True, block=256, l2f=None, tag="", T=None, bps=None):
        if l2f is not None: core.l2_fetch(l2f)
        ch = core.Challenge(tab, U=U, R=R, ld=ld, check=check, block=block, T=T, blocks_per_sm=bps)
        if not verify(ch, tab, U, (1000 + U + R,)): return None
        name = f"chal_T{ch.T}_R{R}_ld{ld}_chk{int(check)}_b{block}_l2f{core.l2_fetch()}" + (f"_bps{bps}" if bps else "") + tag
        t = timed(name, ch, U, N, N * U, tab, extra=ch.info())
        if l2f is not None: core.l2_fetch(l2def)
        return t
    if plan == "explore1":
        for U in (32, 64, 128):
            for R in (1, 2, 4, 8): chal(U, R=R)
            for ld in (1, 2, 3, 4, 5): chal(U, ld=ld)
            chal(U, check=False)
            chal(U, block=128)
            for R in (1, 2, 4): chal(U, R=R, T=1)
            for l2f in (32, 128): chal(U, l2f=l2f)
            chal(U, tag="_repeat")
        # launch floor: one-row subset challenge through the same launch path
        ch1 = core.Challenge(tab, U=32, S=1, R=1, ld=0, check=True)
        if verify(ch1, tab, 32, (5,), S=1):
            timed("chal_S1_launch_floor", ch1, 32, 1, 32, tab, extra=ch1.info())
            timed("chal_S1_launch_floor_inner10", ch1, 32, 1, 32, tab, extra=ch1.info(), inner=10)
        print("l2 fetch before bulk:", core.l2_fetch(), flush=True)
        for UNR in (2, 4, 8):
            for ld in (0, 3):
                b = core.Bulk(tab, UNR=UNR, ld=ld, check=True)
                timed(f"bulk_UNR{UNR}_ld{ld}_chk1", b, None, N, tab.n_bytes, tab, extra=b.info())
        b = core.Bulk(tab, UNR=4, ld=0, check=False)
        timed("bulk_UNR4_ld0_chk0", b, None, N, tab.n_bytes, tab, extra=b.info())
    if plan == "explore2":
        V = {32: [dict(T=2, R=2), dict(T=2, R=2, ld=5), dict(T=2, R=2, l2f=32), dict(T=2, R=2, ld=5, l2f=32),
                  dict(T=1, R=1), dict(T=1, R=1, ld=5), dict(T=1, R=2, ld=5), dict(T=1, R=1, ld=5, l2f=32),
                  dict(T=2, R=2, ld=5, bps=8), dict(T=2, R=2, ld=5, bps=4), dict(T=1, R=1, ld=5, bps=8),
                  dict(T=2, R=2, ld=5, block=128), dict(T=2, R=2, tag="_repeat")],
             64: [dict(T=4, R=2), dict(T=4, R=2, ld=5), dict(T=1, R=2), dict(T=1, R=2, ld=5), dict(T=2, R=2, ld=5),
                  dict(T=2, R=1, ld=5), dict(T=1, R=1, ld=5), dict(T=4, R=4, ld=5), dict(T=4, R=2, ld=5, block=128),
                  dict(T=4, R=2, ld=5, l2f=32), dict(T=4, R=2, ld=5, bps=8), dict(T=1, R=2, ld=5, bps=4),
                  dict(T=4, R=2, tag="_repeat")],
             128: [dict(T=8, R=2), dict(T=8, R=2, ld=5), dict(T=8, R=4, ld=5), dict(T=4, R=2, ld=5), dict(T=4, R=1, ld=5),
                   dict(T=2, R=2, ld=5), dict(T=2, R=1, ld=5), dict(T=8, R=2, ld=5, block=128),
                   dict(T=8, R=4, ld=5, block=128), dict(T=8, R=2, ld=5, bps=8), dict(T=8, R=4, ld=5, bps=5),
                   dict(T=8, R=2, tag="_repeat")]}
        for U in (32, 64, 128):
            for kw in V[U]: chal(U, **kw)
    if plan == "explore3":
        V = {128: [dict(T=2, R=2, ld=5), dict(T=2, R=2, ld=5, bps=4), dict(T=2, R=2, ld=5, bps=8),
                   dict(T=2, R=1, ld=5, bps=8), dict(T=2, R=4, ld=5, bps=4), dict(T=4, R=2, ld=5, bps=8),
                   dict(T=4, R=4, ld=5, bps=4), dict(T=1, R=2, ld=5, bps=4), dict(T=8, R=4, ld=5, bps=5),
                   dict(T=2, R=2, ld=0, bps=8), dict(T=2, R=2, ld=5, bps=8, l2f=32), dict(T=2, R=2, ld=5, tag="_repeat")],
             64: [dict(T=2, R=2, ld=5), dict(T=2, R=2, ld=5, bps=4), dict(T=2, R=2, ld=5, bps=8),
                  dict(T=2, R=4, ld=5, bps=4), dict(T=2, R=1, ld=5, bps=8), dict(T=4, R=2, ld=5, bps=8),
                  dict(T=4, R=4, ld=5, bps=5), dict(T=1, R=2, ld=5, bps=6), dict(T=2, R=2, ld=0, bps=8),
                  dict(T=2, R=2, ld=5, bps=8, l2f=32), dict(T=2, R=2, ld=5, tag="_repeat")],
             32: [dict(T=1, R=1, ld=5), dict(T=1, R=1, ld=5, l2f=32), dict(T=2, R=2, ld=5), dict(T=1, R=2, ld=5, bps=6),
                  dict(T=1, R=4, ld=5, bps=4), dict(T=2, R=4, ld=5, bps=5), dict(T=2, R=4, ld=5, bps=5, l2f=32),
                  dict(T=1, R=1, ld=5, tag="_repeat")]}
        for U in (128, 64, 32):
            for kw in V[U]: chal(U, **kw)
    if plan == "final":
        # the defaults (core.DEFAULTS), verified on 3 seeds each, twice interleaved, then without bounds checks
        def dflt(U, check=True, tag=""):
            ch = core.Challenge(tab, U=U, check=check)
            if not verify(ch, tab, U, (77 + U, 78 + U, -79 - U)): return None
            i = ch.info()
            name = (f"default_T{ch.T}_R{ch.R}_ld{ch.ld}_chk{int(check)}_b{i['block']}_grid{i['grid']}"
                    f"_l2f{core.l2_fetch()}{tag}")
            return timed(name, ch, U, N, N * U, tab, extra=i)
        for rep in ("_a", "_b"):
            for U in (32, 64, 128): dflt(U, tag=rep)
        for U in (32, 64, 128): dflt(U, check=False)
        chs = {U: core.Challenge(tab, U=U, S=100000) for U in (32, 64, 128)}
        print("subset S=100000 verify:", all(verify(c, tab, U, (5, 6), S=100000) for U, c in chs.items()), flush=True)
        ch1 = core.Challenge(tab, U=32, S=1)
        if verify(ch1, tab, 32, (5,), S=1):
            timed("default_S1_launch_floor", ch1, 32, 1, 32, tab, extra=ch1.info())
        # neighbours of the defaults (fine tuning; tested kernels only) and the U=32 l2f=32 option
        for U, kw in ((32, dict(T=1, R=1, ld=5, l2f=32)), (32, dict(T=2, R=2, ld=5)), (64, dict(T=2, R=2, ld=5, bps=3)),
                      (64, dict(T=2, R=2, ld=5, bps=5)), (64, dict(T=2, R=4, ld=5, bps=3)), (64, dict(T=4, R=4, ld=5, bps=4)),
                      (128, dict(T=4, R=4, ld=5, bps=3)), (128, dict(T=4, R=4, ld=5, bps=5)),
                      (128, dict(T=4, R=2, ld=5, bps=4)), (128, dict(T=2, R=4, ld=5, bps=3)),
                      (128, dict(T=8, R=8, ld=5, bps=3))):
            chal(U, **kw)
        print("l2 fetch before bulk:", core.l2_fetch(), flush=True)
        for rep in ("_a", "_b"):
            b = core.Bulk(tab, UNR=4, ld=0, check=True)
            timed(f"bulk_UNR4_ld0_chk1{rep}", b, None, N, tab.n_bytes, tab, extra=b.info())
    print(f"measure done ({time.time() - t0:.0f}s)")

if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "check_small": check_small()
    elif mode == "check_persist": check_persist()
    elif mode == "measure": measure(*(sys.argv[2:]))

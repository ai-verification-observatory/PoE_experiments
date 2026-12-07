# verify_b3_bulk_edge: independent check of b3_bulk (valid inputs only). Compares make(...).response against
# core_b3.bulk_reference (numpy, passes the official BLAKE3 keyed vectors) on edge-case tables: single chunk / single
# unit (ROOT in the leaf), every partial last unit 1..33 chunks, FUSE with one CTA, reduce-group boundaries (2048,
# 2049, 2050, 4097 units), many tiny matrices (one 16-chunk unit spanning up to 16 matrices), mixed row widths, extreme
# seeds, constant data, in-place data changes between launches (no caching), interleaved launchers, and a ~600 MB table
# against the reference and core_b3.Bulk. Every table runs with check=True first; check=False only if that was clean.
#   python memory_challenges/read_physics/tests/verify_b3_bulk_edge.py
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # read_physics/
import numpy as np
import torch
import core, core_b3, b3_bulk

VS = list(b3_bulk.VARIANTS)
N_OK = N_BAD = 0
FAILS = []

def mk(shapes, gen, fill=None):
    ts = []
    for s in shapes:
        if fill is None:
            t = torch.randint(-2 ** 15, 2 ** 15, s, dtype=torch.int16, device="cuda", generator=gen)
        else:
            t = torch.full(s, fill, dtype=torch.int16, device="cuda")
        ts.append(t)
    return core.Table(tensors=ts), ts

def check_table(label, tab, seeds, variants=VS, refs=None):
    global N_OK, N_BAD
    if refs is None: refs = {s: core_b3.bulk_reference(tab, s) for s in seeds}
    for v in variants:
        for chk in (True, False):
            ch = b3_bulk.make(tab, v, check=chk)
            for s in seeds:
                got = ch.response(s); torch.cuda.synchronize(); err = ch.error()
                if got == refs[s] and err == 0: N_OK += 1
                else:
                    N_BAD += 1; FAILS.append(f"{label} {v} check={chk} seed={s}: {got} vs {refs[s]} err={err}")
                    print("FAIL", FAILS[-1], flush=True)
                    if chk: return refs          # never run check=False on a table whose checked run was not clean
    return refs

def main():
    global N_OK, N_BAD
    t0 = time.time()
    assert core_b3.test_vectors()
    gen = torch.Generator(device="cuda"); gen.manual_seed(1234)
    seeds3 = (0, -1, 2 ** 63 - 1)
    # 1. one matrix of n chunks (rb 256 bytes, 4 n rows): single chunk, single unit, every partial last unit, FUSE grid 1
    for n in list(range(1, 34)) + [47, 63, 64, 65, 127, 128, 129, 255, 256, 257, 2047, 2048, 2049, 2050, 4095, 4097]:
        tab, _ = mk([(4 * n, 128)], gen)
        check_table(f"one-matrix n={n}", tab, seeds3 if n <= 33 else (7,))
    print(f"part 1 done ({time.time() - t0:.0f}s) ok={N_OK} bad={N_BAD}", flush=True)
    # 2. many tiny matrices of 1-3 chunks with mixed row widths: units straddle up to 16 matrices
    rng = np.random.default_rng(5)
    rbs = {128: 8, 256: 4, 512: 2, 1024: 1}          # row bytes -> rows per chunk
    for trial in range(6):
        M = int(rng.integers(20, 300)); shapes = []
        for m in range(M):
            c = int(rng.choice([1, 1, 1, 2, 3, 5, 17]))
            rb = int(rng.choice(list(rbs)))
            shapes.append((rbs[rb] * c, rb // 2))
        tab, _ = mk(shapes, gen)
        check_table(f"tiny-mats trial={trial} M={M} chunks={core_b3.bulk_chunks(tab)[-1]}", tab, (trial, -trial - 100))
    # mixed widths including 5120-element rows (10240 bytes = 10 chunks per row) and 3-chunk rows (rb 3072)
    tab, _ = mk([(3, 1536), (1, 5120), (7, 1536), (2, 5120), (1, 512), (5, 1536)], gen)
    check_table("mixed-widths", tab, seeds3)
    print(f"part 2 done ({time.time() - t0:.0f}s) ok={N_OK} bad={N_BAD}", flush=True)
    # 3. reduce-group boundaries (units of 16 chunks; reduce groups of 2048 values; FUSE CTAs of 2048 chunks)
    for units in (2048, 2049, 2050, 4097):
        for extra in (0, 5):
            n = (units - (1 if extra else 0)) * 16 + extra
            tab, _ = mk([(4 * n, 128)], gen)
            check_table(f"reduce units={-(-n // 16)} chunks={n}", tab, (3,))
    # split into matrices that do not align with units or CTAs
    tab, _ = mk([(4 * 1001, 128), (4 * 17, 128), (4 * 31000, 128), (4 * 3, 128), (4 * 777, 128)], gen)
    check_table("reduce-split", tab, (-9, 2 ** 62))
    print(f"part 3 done ({time.time() - t0:.0f}s) ok={N_OK} bad={N_BAD}", flush=True)
    # 4. constant data (zeros, all ones) and the same bytes in every chunk
    for fill in (0, -1):
        tab, _ = mk([(4 * 37, 128), (4 * 2049, 128)], gen, fill=fill)
        check_table(f"const fill={fill}", tab, (1, 2))
    # 5. no caching: change one byte in place between launches; interleave two launchers on different tables
    tab, ts = mk([(4 * 100, 128), (4 * 3000, 128)], gen)
    tab2, _ = mk([(4 * 513, 128)], gen)
    for v in [x for x in VS if x != "base"]:
        a, b = b3_bulk.make(tab, v), b3_bulk.make(tab2, v)
        ra0, rb0 = a.response(11), b.response(11)
        ref_a, ref_b = core_b3.bulk_reference(tab, 11), core_b3.bulk_reference(tab2, 11)
        for pos in ((1, -1, -1), (0, 0, 0), (1, 6000, 77)):
            ts[pos[0]][pos[1], pos[2]] ^= 1
            ra1, rb1 = a.response(11), b.response(11)
            ok = ra1 == core_b3.bulk_reference(tab, 11) and ra1 != ra0 and rb1 == ref_b and a.error() == 0
            ts[pos[0]][pos[1], pos[2]] ^= 1
            ok = ok and a.response(11) == ref_a and ra0 == ref_a and rb0 == ref_b
            if ok: N_OK += 1
            else: N_BAD += 1; FAILS.append(f"no-cache {v} pos={pos}"); print("FAIL", FAILS[-1], flush=True)
        # seed sequence a, b, a on one launcher
        r = [a.response(s) for s in (5, 6, 5)]
        ok = r[0] == r[2] == core_b3.bulk_reference(tab, 5) and r[1] == core_b3.bulk_reference(tab, 6)
        if ok: N_OK += 1
        else: N_BAD += 1; FAILS.append(f"seed-seq {v}"); print("FAIL", FAILS[-1], flush=True)
    print(f"part 5 done ({time.time() - t0:.0f}s) ok={N_OK} bad={N_BAD}", flush=True)
    # 6. a ~600 MB table with odd matrix sizes: numpy reference (1 seed) and core_b3.Bulk (3 more seeds)
    tab, _ = mk([(25600, 5120), (3, 5120), (12345 * 8, 128), (5120, 25600), (1, 5120)], gen)
    nch = core_b3.bulk_chunks(tab)[-1]
    print(f"big table: {tab.n_bytes / 1e6:.0f} MB, {nch} chunks", flush=True)
    refs = {4: core_b3.bulk_reference(tab, 4)}
    base = core_b3.Bulk(tab, P=1, ld=1, block=256)
    for s in (-77, 123456789, -2 ** 63): refs[s] = base.response(s)
    assert base.error() == 0
    check_table("big", tab, tuple(refs), variants=[x for x in VS if x != "base"], refs=refs)
    print(f"\nVERIFY_B3_BULK: {N_OK} checks ok, {N_BAD} failures ({time.time() - t0:.0f}s)")
    for f in FAILS: print("  ", f)

if __name__ == "__main__":
    main()

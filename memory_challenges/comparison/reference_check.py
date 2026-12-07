# reference_check.py (cr_xcmp_refcheck in the measured code): CPU-only check of the host ports in verification_arena.py
# and amodo_accounting.py against the authors' own reference code, imported from clones of their repositories.
#   AMODO_SRC   a clone of github.com/Amodo-Design/Memory-Accounting at commit c2c06a2
#   VARENA_SRC  a clone of github.com/sg-ai-safety-hub/verification-arena at commit 9dfbc91
# Run with an isolated interpreter (-I: no PYTHONPATH, no user site, the script's folder not prepended), from the
# repository root, never from inside the cloned trees:
#   AMODO_SRC=... VARENA_SRC=... python -I memory_challenges/comparison/reference_check.py \
#       [memory_challenges/comparison/results/9481_xva_probes.npz ...]
#   (a) Amodo: memory_accounting/core/reference.py + params.py (pure Python, imported from AMODO_SRC) versus
#       amodo_accounting.Ref / pack_params: primitives, the matrix at the experiment shape (k 1024, r 2048), images,
#       pack_params at the experiment geometry, and whole chains at three small shapes (image on).
#   (b) verification-arena: schemes/memory_link_exhaustion/encodings/ref.py (loaded by file path from VARENA_SRC,
#       VARENA_CHASE_MIX=1, VARENA_CHASE_WIDE=1 as the final configuration builds the kernel) versus
#       verification_arena.chase_replay: granule table, geometry, chains at full P = 1200 on synthetic chunk contents;
#       with probes.npz from a measurement job, ref.ch_chain run on the GPU's probed chunks must give the GPU's chain
#       states.
import os, sys, importlib.util, random, time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))          # the repository root (common/ for read_physics)

def placeholder(name, meaning):
    # a machine-specific location: an environment variable with no default (as common/paths.py)
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"{name} is not set. It must point to {meaning}; see 'Placeholders' in README.md.")
    return value

def main():
    cr = HERE; probes = sys.argv[1:]
    ma = os.path.abspath(placeholder("AMODO_SRC", "a clone of github.com/Amodo-Design/Memory-Accounting at commit c2c06a2"))
    va = os.path.abspath(placeholder("VARENA_SRC", "a clone of github.com/sg-ai-safety-hub/verification-arena at commit 9dfbc91"))
    os.environ.update(POSM_VDE_BITS="89", POSM_VDE_TWEAK="element", POSM_VDE_LAYOUT="packed128",
                      VARENA_CHASE_MIX="1", VARENA_CHASE_WIDE="1", CUDA_VISIBLE_DEVICES="")
    sys.path.insert(0, REPO); sys.path.insert(0, cr); sys.path.append(ma)
    import numpy as np
    import amodo_accounting as X, verification_arena as V
    from memory_accounting.core import reference as R, params as P
    spec = importlib.util.spec_from_file_location("va_ref", os.path.join(va, "schemes/memory_link_exhaustion/encodings/ref.py"))
    VR = importlib.util.module_from_spec(spec); spec.loader.exec_module(VR)
    assert VR.CH_MIX == 1 and VR.CH_WIDE == 1
    rnd = random.Random(20261206); fails = []
    def ok(name, cond):
        print(f"{'ok  ' if cond else 'FAIL'} {name}", flush=True)
        if not cond: fails.append(name)

    # ---------------------------------------------------------------- (a) Amodo
    M64, PM61 = X.M64, X.PM61
    ok("splitmix64", all(X.splitmix64_int(z) == R.splitmix64(z) for z in [rnd.getrandbits(64) for _ in range(200)]))
    zs = np.array([rnd.getrandbits(64) for _ in range(200)], dtype=np.uint64)
    ok("splitmix64 (numpy)", [int(v) for v in X.splitmix64_np(zs)] == [R.splitmix64(int(z)) for z in zs])
    ok("siphash24_128", all(X.siphash24_128(*a) == R.siphash24_128(*a) for a in [[rnd.getrandbits(64) for _ in range(6)] for _ in range(100)]))
    ks = [[rnd.getrandbits(63), rnd.getrandbits(63), rnd.getrandbits(64), rnd.randrange(1, PM61)] for _ in range(50)]
    ok("chain_polyk/mixkey/foldk", all(X.chain_polyk(*a) == R.chain_polyk(*a) and X.chain_mixkey(*a) == R.chain_mixkey(*a)
                                       and X.chain_foldk(*a) == R.chain_foldk(*a) for a in ks))
    a = np.array([rnd.randrange(PM61) for _ in range(5000)] + [PM61 - 1] * 4 + [0, 1], dtype=np.uint64)
    b = np.array([rnd.randrange(PM61) for _ in range(5000)] + [PM61 - 1, 1, 0, 2, PM61 - 1, PM61 - 1], dtype=np.uint64)
    ok("mulmod 2^61-1", [int(v) for v in X.mulmod_np(a, b)] == [int(x) * int(y) % PM61 for x, y in zip(a, b)])
    m2 = a[:5000].reshape(50, 100)
    ok("summod 2^61-1", [int(v) for v in X.summod_np(m2, 1)] == [sum(int(x) for x in row) % PM61 for row in m2])
    t0 = time.time(); seed = rnd.getrandbits(63)
    same = np.array_equal(X.matrix_np(seed, 1024, 2048), np.array(R.matrix(seed, 1024, 2048), dtype=np.int8))
    ok(f"matrix k 1024 r 2048 ({time.time() - t0:.0f} s)", same)
    gs = [rnd.getrandbits(40) for _ in range(64)] + [0, 1, (1 << 32) - 1, 1 << 32]
    ws = [[rnd.getrandbits(64) for _ in range(4)] for _ in gs]
    ok("image_group (BLAKE3)", all([int(v) for v in X.image_np(np.array(w, dtype=np.uint64), g)] == R.image_group(g, w) for g, w in zip(gs, ws)))
    big = np.array([rnd.getrandbits(64) for _ in range(16)], dtype=np.uint64)
    ok("image of 4 consecutive groups", [int(v) for v in X.image_np(big, 1000)] == [v for i in range(4) for v in R.image_group(1000 + i, [int(x) for x in big[4 * i:4 * i + 4]])])
    # pack_params at the experiment geometry (48,000 MiB array, 1 MiB blocks, 128 links, k 1024, r 2048)
    keys = X.KEYS; K = P.Keys(*keys); ok("Keys.deterministic(20261124)", P.Keys.deterministic(20261124).as_list() == list(keys))
    words = 48000 * 2 ** 20 // 8
    for nonce in (5, (1 << 63) - 7, rnd.getrandbits(63)):
        j0 = X.splitmix64_int(nonce ^ 0x4A30) % (words // 131072)
        mine = X.pack_params(words, 2 ** 20, 128, 2048, 1024, 1, nonce, j0, keys)[1]
        theirs = P.pack_params(P.MemoryConfig(words, "vde", perm=False, image=True), P.Challenge(2 ** 20, 128, 2048, nonce, j0, 1024, 1), K, 0)
        ok(f"pack_params nonce {nonce:#x}", np.array_equal(mine, theirs))
    # whole chains, image on, three small shapes; the stored words random (as the measurement's filler)
    for (blk, k, r, nb, n) in ((2048, 128, 16, 8, 6), (16384, 1024, 16, 6, 4), (8192, 256, 32, 5, 5)):
        be = blk // 8; words = be * nb
        mem = [rnd.getrandbits(64) for _ in range(words)]
        for trial in range(2):
            nonce = rnd.getrandbits(63); j0 = rnd.randrange(nb)
            v, arr = X.pack_params(words, blk, n, r, k, 1, nonce, j0, keys)
            theirs = P.pack_params(P.MemoryConfig(words, "vde", perm=False, image=True), P.Challenge(blk, n, r, nonce, j0, k, 1), K, 0)
            t0 = time.time(); ref = R.chain(mem, [int(x) for x in theirs]); tr = time.time() - t0
            memnp = np.array(mem, dtype=np.uint64)
            got = X.Ref(v).chain(lambda j: memnp[j * be:(j + 1) * be])
            ok(f"chain B {blk} k {k} r {r} nb {nb} n {n} trial {trial} (reference {tr:.0f} s)", np.array_equal(arr, theirs) and tuple(got) == tuple(ref))

    # ---------------------------------------------------------------- (b) verification-arena chase
    gm = V.ch_granules_mix(0, 0, 750 * 1024)
    ok("ch_granules_mix (750 filler granules)", gm == VR.ch_granules_mix(0, 0, 750 * 1024) and len(gm) == 768)
    tb = len(gm) // 64
    ok("ch_geometry", all(V.ch_geometry(n, tb, 11) == VR.ch_geometry(n, tb, 11) for n in [rnd.getrandbits(32) for _ in range(200)] + [0, 0xFFFFFFFF]))
    def words_of(cidx):                           # synthetic chunk contents: uint32 (n, 32) from the chunk index
        c = np.asarray(cidx, dtype=np.uint64)[:, None] * np.uint64(32) + np.arange(32, dtype=np.uint64)[None, :]
        return (X.splitmix64_np(c) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    def chunk_words(page, wo): return words_of([page * 512 + wo // 32])[0]
    for nonce in (rnd.getrandbits(32), 0xFFFFFFFF):
        chains = [0, 1, 4223]
        s, _, _ = V.chase_replay(words_of, gm, tb, 11, nonce, chains, 1200)
        t0 = time.time(); ref = [VR.ch_chain(nonce, c, 1200, tb, 11, gm, chunk_words) for c in chains]
        ok(f"ch_chain P 1200 nonce {nonce:#x} chains {chains} ({time.time() - t0:.0f} s)", [int(x) for x in s] == ref)
    for path in probes:                            # the GPU's probes and chain states from a measurement job
        z = np.load(path)
        for i, c in enumerate(z["chains"]):
            tab = {}
            for r_ in range(z["idx"].shape[1]):
                for k_ in range(8): tab[int(z["idx"][i, r_, k_])] = z["words"][i, r_, k_]
            ref = VR.ch_chain(int(z["nonce"]), int(c), int(z["P"]), int(z["tb"]), int(z["nb"]), [int(p) for p in z["gran_page"]],
                              lambda page, wo: tab[page * 512 + wo // 32])
            ok(f"{os.path.basename(path)} chain {int(c)}: ref.ch_chain on the GPU's probed chunks = the GPU's state", ref == int(z["gpu"][i]))
    print(f"REFCHECK {'PASS' if not fails else 'FAIL ' + str(fails)}", flush=True)
    sys.exit(1 if fails else 0)

if __name__ == "__main__":
    main()

# verify_b3_u64_break: independent check of b3_u64 (valid inputs only). Compares make(...).response against
# core_b3.reference (numpy; passes the official BLAKE3 keyed vectors) and core_b3.Challenge (independent GPU kernel).
#   python memory_challenges/read_physics/tests/verify_b3_u64_break.py synth   synthetic tables: tiny / mixed widths / many matrices (chunks
#        straddling matrices, general path), multi-group non-subset tables up to 2048 groups = 256 super groups (the
#        fused hierarchical reduce, partial last group / super group of one group), large rows (fastmod with big
#        divisors, a ~2 GB row), S at chunk / half-group / group / super-group boundaries, S > N, extreme seeds, both
#        check modes, both variants, repeated and interleaved launches (counter resets), in-place data changes
#   python memory_challenges/read_physics/tests/verify_b3_u64_break.py real    the real Qwen3-32B table: S = None and many S (up to the
#        module's maximum of 256 super groups), plus a GPU cross-check against core_b3.Challenge over many seeds
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # read_physics/
import numpy as np
import torch
import core, core_b3, b3_u64

VS = list(b3_u64.VARIANTS)
N_OK = N_BAD = 0
FAILS = []
T0 = time.time()
SEEDS = (0, 1, -1, 2 ** 63 - 1, -(2 ** 63), 987654321)

def mk(shapes, gen):
    ts = [torch.randint(-2 ** 15, 2 ** 15, s, dtype=torch.int16, device="cuda", generator=gen) for s in shapes]
    return core.Table(tensors=ts), ts

def geom(tab, S):
    ns = tab.N if S is None else S
    nch = -(-ns // 16); ng = -(-nch // 256); nsup = -(-ng // 8)
    return f"slots {ns} chunks {nch} groups {ng} sup {nsup} lastv {nch - (ng - 1) * 256}"

def chk(label, tab, S, seeds, variants=VS, checks=(True, False), reps=1, refs=None):
    global N_OK, N_BAD
    t = time.time()
    if refs is None: refs = {s: core_b3.reference(tab, 64, s, S) for s in seeds}
    tr = time.time() - t
    for v in variants:
        for c in checks:
            ch = b3_u64.make(tab, v, S=S, check=c)
            for r in range(reps):
                for s in seeds:
                    got = ch.response(s); torch.cuda.synchronize(); err = ch.error()
                    if got != refs[s] or err:
                        N_BAD += 1; FAILS.append(f"{label} v={v} check={c} S={S} seed={s} rep={r}: {got} vs {refs[s]} err={err}")
                        print("FAIL", FAILS[-1], flush=True)
                    else: N_OK += 1
            del ch
    print(f"  {label} S={S} ({geom(tab, S)}) seeds={list(seeds)}: ok {N_OK} bad {N_BAD} (ref {tr:.0f}s, t {time.time() - T0:.0f}s)", flush=True)
    return refs

def note(ok, msg):
    global N_OK, N_BAD
    if ok: N_OK += 1
    else: N_BAD += 1; FAILS.append(msg); print("FAIL", msg, flush=True)

def synth():
    gen = torch.Generator(device="cuda"); gen.manual_seed(4321)
    print("== tiny tables", flush=True)
    t1, _ = mk([(1, 64)], gen)                                          # N = 1, rb = 128 (2 units per row)
    for S in (None, 1, 2, 15, 16, 17, 100, 2049, 4096, 4097):
        chk("t1", t1, S, SEEDS[:3])
    t2, _ = mk([(3, 64), (5, 192), (2, 25600), (7, 64), (1, 128), (17, 320), (16, 64), (33, 5120)], gen)   # N = 84
    for S in (None, 16, 17, 83, 84, 85, 2048, 2049, 2063, 2064, 4095, 4096, 4097, 32768, 32769):
        chk("t2", t2, S, SEEDS[:4])

    print("== many matrices (chunks straddle matrices: general path, find_mat)", flush=True)
    rng = np.random.default_rng(5)
    rbs = [128, 256, 384, 640, 1152, 10240, 51200]
    shapes = [(int(rng.integers(1, 41)), int(rng.choice(rbs)) // 2) for _ in range(150)]
    t3, _ = mk(shapes, gen)
    print(f"  t3: N = {t3.N}, M = {t3.M}", flush=True)
    for S in (None, 1, 5000, 40001):
        chk("t3", t3, S, SEEDS[:3])
    del t3; torch.cuda.empty_cache()

    print("== multi-group non-subset table (fused hierarchical reduce)", flush=True)
    t4, ts4 = mk([(40000, 64), (37, 5120), (24999, 192), (16, 25600), (8193, 640)], gen)  # N = 73245: 18 groups, 3 sup
    for S in (None, 4096, 4097, 32768, 32769, 36864, 73245, 100001):
        chk("t4", t4, S, SEEDS[:3] if S is None else SEEDS[:2], reps=2 if S is None else 1)
    # no caching: change data in place between launches with the same seed
    for v in VS:
        ch = b3_u64.make(t4, v, S=None, check=True)
        a = ch.response(5); ra = core_b3.reference(t4, 64, 5)
        ts4[2][100:300].add_(1); ts4[4][-1].fill_(7); ts4[0][39999].fill_(-3); torch.cuda.synchronize()
        b = ch.response(5); rb_ = core_b3.reference(t4, 64, 5)
        note(a == ra and b == rb_ and a != b and ch.error() == 0, f"t4 in-place change v={v}: {a} {ra} | {b} {rb_}")
    print(f"  in-place change: ok {N_OK} bad {N_BAD}", flush=True)
    # interleaved launchers on one stream without syncs (separate counters must not interfere), then responses
    chs = {(v, S, c): b3_u64.make(t4, v, S=S, check=c) for v in VS for S in (None, 32769, 4097) for c in (True, False)}
    for _ in range(5):
        for k, ch in chs.items(): ch.launch(1234 + (k[1] or 0))
    for k, ch in chs.items():
        got = ch.response(77); want = core_b3.reference(t4, 64, 77, k[1])
        note(got == want and ch.error() == 0, f"t4 interleaved {k}: {got} vs {want} err={ch.error()}")
    # GPU cross-check against core_b3.Challenge (independent kernel) over many seeds, S = None and a subset
    for S in (None, 32769):
        base = core_b3.Challenge(t4, U=64, S=S, P=1, ld=0, block=256, blocks_per_sm=4)
        cands = {(v, c): b3_u64.make(t4, v, S=S, check=c) for v in VS for c in (True, False)}
        for s in [int(x) for x in np.random.default_rng(11).integers(-(2 ** 62), 2 ** 62, size=25)]:
            want = base.response(s)
            for k, ch in cands.items():
                got = ch.response(s); note(got == want, f"t4 cross S={S} {k} seed={s}: {got} vs core_b3 {want}")
        torch.cuda.synchronize()
        errs = {k: ch.error() for k, ch in cands.items()}
        note(not any(errs.values()) and base.error() == 0, f"t4 cross S={S} error flags {errs} base {base.error()}")
    print(f"  interleaved + cross-check: ok {N_OK} bad {N_BAD} ({time.time() - T0:.0f}s)", flush=True)
    del t4, ts4, chs, cands, base; torch.cuda.empty_cache()

    print("== the module's maximum: 2048 groups = 256 super groups (non-subset)", flush=True)
    for shapes in ([(8388608, 64)],                              # exactly 2048 full groups, 256 full super groups
                   [(8388600, 64), (3, 128)],                    # partial last chunk, 2048 groups
                   [(8355856, 64)]):                             # 2041 groups: last super group = 1 group of 1 chunk
        t5, _ = mk(shapes, gen)
        chk("t5", t5, None, (3,), checks=(True, False))
        del t5; torch.cuda.empty_cache()

    print("== large rows (fastmod with large divisors on the fast path; a ~2 GB row)", flush=True)
    t6, _ = mk([(20, 128 * 600001 // 2), (3, 64)], gen)          # rb = 76,800,128 B: 1,200,002 units per row
    for S in (None, 1, 16, 17, 1000):
        chk("t6", t6, S, SEEDS[:3])
    del t6; torch.cuda.empty_cache()
    t7, _ = mk([(16, 64), (1, (2 ** 31 - 128) // 2), (5, 192)], gen)   # rb = 2^31 - 128 (33,554,430 units)
    for S in (None, 1, 16, 17, 300):
        chk("t7", t7, S, SEEDS[:3])
    del t7; torch.cuda.empty_cache()
    t8, _ = mk([(48, 3 * 2 ** 20 // 2), (16, 64)], gen)          # rb = 3 MiB (49152 units), 48 rows: fast path chunks
    for S in (None, 64, 65, 999):
        chk("t8", t8, S, SEEDS[:3])
    del t8; torch.cuda.empty_cache()

def real():
    import reads_common as common
    W = common.load_weights()
    mt = common.mlp_table(W)
    tab = core.Table(mt=mt, tensors=[W[k] for k in mt["keys"]])
    print(f"table: {tab.N} rows, {tab.M} matrices", flush=True)
    for s in (0, -(2 ** 63), 2 ** 63 - 1):
        chk("real", tab, None, (s,), reps=2)
    for i, S in enumerate((1, 2, 16, 17, 2049, 4096, 4097, 32768, 32769, 65552, 100001, 1048577, 3604480, 5000000,
                           8355856, 8388608)):
        chk("real", tab, S, (2000 + i, -2000 - i), checks=(True,) if S > 40000 else (True, False))
    for S in (None, 100000):
        base = core_b3.Challenge(tab, U=64, S=S, P=1, ld=0, block=256, blocks_per_sm=4)
        cands = {(v, c): b3_u64.make(tab, v, S=S, check=c) for v in VS for c in (True, False)}
        for s in [int(x) for x in np.random.default_rng(13).integers(-(2 ** 62), 2 ** 62, size=30)]:
            want = base.response(s)
            for k, ch in cands.items():
                got = ch.response(s); note(got == want, f"real cross S={S} {k} seed={s}: {got} vs core_b3 {want}")
        torch.cuda.synchronize()
        errs = {k: ch.error() for k, ch in cands.items()}
        note(not any(errs.values()) and base.error() == 0, f"real cross S={S} error flags {errs} base {base.error()}")
        print(f"  real cross-check S={S}: ok {N_OK} bad {N_BAD} ({time.time() - T0:.0f}s)", flush=True)

if __name__ == "__main__":
    phase = sys.argv[1] if len(sys.argv) > 1 else "synth"
    assert phase in ("synth", "real"), phase
    print(f"verify_b3_u64_break {phase}: variants {VS}", flush=True)
    synth() if phase == "synth" else real()
    print(f"\nVERIFY b3_u64 {phase}: {N_OK} ok, {N_BAD} bad ({time.time() - T0:.0f}s)")
    for f in FAILS: print("  ", f)
    print("VERIFY PASS" if N_BAD == 0 else "VERIFY FAIL", flush=True)

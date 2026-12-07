# verify_b3_u128_break: independent check of b3_u128 (valid inputs only). Compares make(...).response against
# core_b3.reference (numpy, passes the official BLAKE3 keyed vectors) or, for many extra seeds on the real table, against
# the core_b3 GPU baseline. Covers: tiny tables (one 128-byte row, mixed row widths incl. 384-byte rows, 60 small
# matrices), single-chunk messages (ROOT in the leaf), partial last chunks, chunk counts at every tree edge of the three
# tree configurations (rblock 128 / 256 / 32 with final_n 1024 / 1024 / 32: n = 1023..1025, 4096/4097, 16384/16385,
# 524288/524289 = three tree levels), reduce4 group tails cnt = 1..4, extreme seeds, both check modes, in-place data
# changes between launches (no caching), repeated launches, and the real Qwen3-32B table with S = None and many S.
#   python memory_challenges/read_physics/tests/verify_b3_u128_break.py
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # read_physics/
import numpy as np
import torch
import reads_common as common; import core, core_b3, b3_u128

VS = ["r4p", "r3m", "r7t", "r3m_tt"]
N_OK = N_BAD = 0
FAILS = []
T0 = time.time()

def mk(shapes, gen):
    ts = [torch.randint(-2 ** 15, 2 ** 15, s, dtype=torch.int16, device="cuda", generator=gen) for s in shapes]
    return core.Table(tensors=ts), ts

def record(ok, msg):
    global N_OK, N_BAD
    if ok: N_OK += 1
    else: N_BAD += 1; FAILS.append(msg); print("FAIL", msg, flush=True)

def chk(label, tab, S, seeds, variants=VS, checks=(True, False), reps=1, refs=None):
    if refs is None: refs = {s: core_b3.reference(tab, 128, s, S) for s in seeds}
    for v in variants:
        for c in checks:
            ch = b3_u128.make(tab, v, S=S, check=c)
            for r in range(reps):
                for s in seeds:
                    got = ch.response(s); torch.cuda.synchronize(); err = ch.error()
                    record(got == refs[s] and not err, f"{label} v={v} check={c} S={S} seed={s} rep={r}: {got} vs {refs[s]} err={err}")
    print(f"  {label} S={S} seeds={list(seeds)}: ok {N_OK}, bad {N_BAD} ({time.time() - T0:.0f}s)", flush=True)
    return refs

gen = torch.Generator(device="cuda"); gen.manual_seed(4321)
SEEDS = (0, 1, -1, 2 ** 63 - 1, -(2 ** 63), 987654321)

print("== tiny tables", flush=True)
t1, ts1 = mk([(1, 64)], gen)                                            # N = 1, rb = 128 (one unit per row)
for S in (None, 1, 2, 7, 8, 9, 15, 16, 17, 24, 25, 33, 256, 257, 263):
    chk("t1", t1, S, SEEDS[:3])
t2, ts2 = mk([(3, 64), (5, 192), (2, 25600), (7, 64), (1, 128), (4, 2560)], gen)   # rb 128/384/51200/128/256/5120, N = 22
for S in (None, 3, 8, 9, 22, 23, 32, 33, 100, 1000):
    chk("t2", t2, S, SEEDS[:4])
shapes = [(1 + (i % 3), 64 * (1 + (i * 7) % 5)) for i in range(60)]   # 60 matrices of 1-3 rows, rb 128..640
t2b, ts2b = mk(shapes, gen)
for S in (None, 5, 64, 129, 777):
    chk("t2b", t2b, S, SEEDS[2:5])

print("== medium table: chunk counts at the tree edges", flush=True)
t3, ts3 = mk([(6000, 64), (5000, 192), (1500, 2560), (37, 25600)], gen)   # N = 12537
chk("t3", t3, None, SEEDS[:3])
for n, k in ((1023, 0), (1024, 0), (1024, 5), (1025, 0), (1025, 7), (1536, 3), (2049, 0), (4096, 0), (4097, 1), (4097, 6)):
    S = 8 * n - k if k == 0 else 8 * (n - 1) + k               # n chunks, the last one full (k = 0) or k units
    chk(f"t3 n={n}", t3, S, (3, -9))
for S in (8 * 16384, 8 * 16385 - 5):                            # r3m_tt: three levels of 32-thread tree blocks
    chk("t3", t3, S, (17,))
# no caching: change the data in place between launches with the same seed
for v in VS:
    ch = b3_u128.make(t3, v, S=None, check=True)
    a = ch.response(5); ra = core_b3.reference(t3, 128, 5)
    ts3[1].add_(1); ts3[3][7].fill_(3); torch.cuda.synchronize()
    b = ch.response(5); rb_ = core_b3.reference(t3, 128, 5)
    record(a == ra and b == rb_ and a != b and ch.error() == 0, f"t3 in-place change v={v}: {a} {ra} | {b} {rb_}")
print(f"  in-place change: ok {N_OK} bad {N_BAD}", flush=True)
del t3, ts3; torch.cuda.empty_cache()

print("== real Qwen3-32B weights", flush=True)
W = common.load_weights()
mt = common.mlp_table(W)
tab = core.Table(mt=mt, tensors=[W[k] for k in mt["keys"]])
print(f"table: {tab.N} rows, {tab.M} matrices ({time.time() - T0:.0f}s)", flush=True)
FAST = ["r4p", "r3m", "r7t"]
chk("real", tab, None, (0, -(2 ** 63)), variants=FAST, reps=2)
chk("real", tab, None, (7,), variants=["r3m_tt"], checks=(True,))
for S in (4194304, 4194305):                                     # 524288 / 524289 chunks: two / three tree levels
    chk("real", tab, S, (2 ** 40 + 3,), variants=FAST)
for S in (1, 2, 8, 9, 8193, 100001, 1048577):
    chk("real", tab, S, (-3,), variants=FAST)
print("== real: GPU cross-check against the core_b3 baseline over many seeds", flush=True)
rng = np.random.default_rng(99)
for S in (None, 3604480, 5000000, 777777, 4097):
    base = core_b3.Challenge(tab, U=128, S=S, P=1, ld=1, block=128)
    seeds = [int(x) for x in rng.integers(-(2 ** 63), 2 ** 63 - 1, size=6, dtype=np.int64)]
    refs = {s: base.response(s) for s in seeds}
    record(base.error() == 0, f"core_b3 baseline error S={S}")
    chk("real/gpu", tab, S, seeds, variants=FAST, refs=refs)
    # launch() repeatedly, then response(): the result depends on the seed only
    ch = b3_u128.make(tab, "r4p", S=S)
    for s in seeds: ch.launch(s)
    got = ch.response(seeds[0]); torch.cuda.synchronize()
    record(got == refs[seeds[0]] and ch.error() == 0, f"real/gpu launch-then-response S={S}")

print(f"\nVERIFY b3_u128: {N_OK} ok, {N_BAD} bad ({time.time() - T0:.0f}s)")
for f in FAILS: print("  FAIL", f)
print("VERIFY PASS" if N_BAD == 0 else "VERIFY FAIL", flush=True)

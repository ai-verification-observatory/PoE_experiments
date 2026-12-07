# verify_b3_u32_break: independent check of b3_u32 (valid inputs only). Compares make(...).response against
# core_b3.reference (numpy, passes the official BLAKE3 keyed vectors) on: tiny tables (one 128-byte row, mixed row widths
# incl. 384-byte rows), a 12.5k-row table (s9k8 on its multi-block grid, N >= 10000), a 1.3M-row table (ws32 multi-round
# striding, u3 multi-group), S values at chunk / group / reduce-block boundaries (single group of 65..128 chunks with
# ROOT in warp 0, 1024 / 1025 groups, S > N), extreme seeds, both check modes, in-place data changes between launches
# (no caching), repeated launches (races), and on the real Qwen3-32B table: S = None and many S, plus a GPU cross-check
# u3 == s9k8 == core_b3 over many seeds.
#   python memory_challenges/read_physics/tests/verify_b3_u32_break.py
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # read_physics/
import numpy as np
import torch
import reads_common as common; import core, core_b3, b3_u32

VS = ["u3", "s9k8"]
N_OK = N_BAD = 0
FAILS = []
T0 = time.time()

def mk(shapes, gen):
    ts = [torch.randint(-2 ** 15, 2 ** 15, s, dtype=torch.int16, device="cuda", generator=gen) for s in shapes]
    return core.Table(tensors=ts), ts

def chk(label, tab, S, seeds, variants=VS, checks=(True, False), reps=1, refs=None):
    global N_OK, N_BAD
    if refs is None: refs = {s: core_b3.reference(tab, 32, s, S) for s in seeds}
    for v in variants:
        for c in checks:
            ch = b3_u32.make(tab, v, S=S, check=c)
            for r in range(reps):
                for s in seeds:
                    got = ch.response(s); torch.cuda.synchronize(); err = ch.error()
                    if got != refs[s] or err:
                        N_BAD += 1; FAILS.append(f"{label} v={v} check={c} S={S} seed={s} rep={r}: {got} vs {refs[s]} err={err}")
                        print("FAIL", FAILS[-1], flush=True)
                    else: N_OK += 1
    print(f"  {label} S={S} seeds={list(seeds)}: ok so far {N_OK}, bad {N_BAD} ({time.time() - T0:.0f}s)", flush=True)
    return refs

gen = torch.Generator(device="cuda"); gen.manual_seed(1234)
SEEDS = (0, 1, -1, 2 ** 63 - 1, -(2 ** 63), 987654321)

print("== tiny tables", flush=True)
t1, ts1 = mk([(1, 64)], gen)                                           # N = 1, rb = 128 (4 units per row)
for S in (None, 1, 2, 31, 32, 33, 64, 65, 100):
    chk("t1", t1, S, SEEDS[:3])
t2, ts2 = mk([(3, 64), (5, 192), (2, 25600), (7, 64), (1, 128)], gen)  # rb 128 / 384 / 51200 / 128 / 256, N = 18
for S in (None, 1, 3, 17, 18, 19, 1024, 2049, 4096, 4097):
    chk("t2", t2, S, SEEDS[:4])

print("== 12.5k-row table (s9k8 multi-block grid)", flush=True)
t3, ts3 = mk([(6000, 64), (5000, 320), (1500, 5120)], gen)          # N = 12500
for S in (None, 3000, 4096, 4097, 12500, 40001):
    chk("t3", t3, S, SEEDS[:3])
# no caching: change the data in place between launches with the same seed
for v in VS:
    ch = b3_u32.make(t3, v, S=None, check=True)
    a = ch.response(5); ra = core_b3.reference(t3, 32, 5)
    ts3[1].add_(1); ts3[2][7].fill_(3); torch.cuda.synchronize()
    b = ch.response(5); rb_ = core_b3.reference(t3, 32, 5)
    ok = a == ra and b == rb_ and a != b and ch.error() == 0
    if ok: N_OK += 1
    else: N_BAD += 1; FAILS.append(f"t3 in-place change v={v}: {a} {ra} | {b} {rb_}"); print("FAIL", FAILS[-1], flush=True)
print(f"  in-place change: ok {N_OK} bad {N_BAD}", flush=True)

print("== 1.3M-row table (ws32 multi-round striding, u3 multi-group)", flush=True)
t4, ts4 = mk([(700000, 64), (600000, 128), (37, 5120)], gen)          # N = 1300037, 243 MB
chk("t4", t4, None, (0, -7), reps=3)
for S in (131072, 131073, 1048576, 1048577, 4194305):
    chk("t4", t4, S, (11,), checks=(True,))
del t4, ts4; torch.cuda.empty_cache()

print("== real Qwen3-32B weights", flush=True)
W = common.load_weights()
mt = common.mlp_table(W)
tab = core.Table(mt=mt, tensors=[W[k] for k in mt["keys"]])
print(f"table: {tab.N} rows, {tab.M} matrices", flush=True)
for s in (0, -(2 ** 63), 2 ** 40 + 3):
    chk("real", tab, None, (s,), reps=3)
for i, S in enumerate((1, 2, 33, 1025, 2049, 3000, 4096, 4097, 8193, 100001, 131073, 1048577, 4194304, 4194305, 5000000)):
    chk("real", tab, S, (1000 + i, -1000 - i), checks=(True,) if S > 10000 else (True, False))
# GPU cross-check over many seeds: u3 == s9k8 == core_b3 (independent kernel), both check modes for u3
base = core_b3.Challenge(tab, U=32, S=None, check=True, P=2, ld=0, block=128)
cands = {(v, c): b3_u32.make(tab, v, S=None, check=c) for v in VS for c in (True, False)}
rng = np.random.default_rng(7)
for s in [int(x) for x in rng.integers(-(2 ** 62), 2 ** 62, size=40)]:
    want = base.response(s)
    for k, ch in cands.items():
        got = ch.response(s)
        if got != want: N_BAD += 1; FAILS.append(f"real cross v={k} seed={s}: {got} vs core_b3 {want}"); print("FAIL", FAILS[-1], flush=True)
        else: N_OK += 1
torch.cuda.synchronize()
errs = {k: ch.error() for k, ch in cands.items()}
if any(errs.values()): N_BAD += 1; FAILS.append(f"error flags {errs}")
print(f"  cross-check done: ok {N_OK} bad {N_BAD}, error flags {errs}", flush=True)
print(f"\nVERIFY b3_u32: {N_OK} ok, {N_BAD} bad ({time.time() - T0:.0f}s)")
for f in FAILS: print("  ", f)
print("VERIFY PASS" if N_BAD == 0 else "VERIFY FAIL", flush=True)

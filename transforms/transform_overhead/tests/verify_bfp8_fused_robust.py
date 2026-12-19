# Independent robustness check of bfp8_fused (verifier, 2026-11-04) with VALID inputs only: no fault-provoking or
# invalid-input tests, only code paths whose current hash passed the sanitized bring-up (variants id, b256, b512, b1024).
#  1. per variant and M = 1..256 (tile edges): fresh random x (per-token amplitudes over 4 decades, one zero token for
#     M >= 3, outlier groups) quantised 1 x 128 by common_bfp8.quant_groups, into the SAME buffers between calls;
#     output NaN-filled before every call; compared with common_bfp8.reference / errors (2% scale rule); the written
#     groups must have max |q| = 448 (the scale is the group's own amax / 448);
#     scale layouts: ld = ld_for(M) (bench), ld padded (aligned, > M), ld not a multiple of 4, base with a storage offset
#     (hs and xs); every hs element outside the logical (t < M, g < 200) positions must stay untouched (NaN), and guard
#     bytes around h8 must stay untouched
#  2. repeated calls on identical input give identical bytes (h8 and hs)
#  3. CUDA graph of 3 calls; new inputs copied into the static buffers; replays == eager and == reference
#  4. long mixed stream: 4 variants x M in {1, 16, 37, 64} x 6 input sets, 120 rounds back to back, every call compared
#     on the GPU with its verified golden bytes (catches races that show only sometimes)
#  5. one graph mixing variants and Ms, replayed with new inputs
#  6. a second weight tensor (different values) after freeing the first: setup must not reuse stale permuted weights
#  error_flag(st) read after every phase.
# Run: python -m tests.verify_bfp8_fused_robust
import sys, time, torch
from hidden_kernels import common as C
from hidden_kernels import common_bfp8 as B
from hidden_kernels import bfp8_fused as mod
from hidden_kernels import bfp8_fused_bench as FB

KEY = "32B"; D, N = C.MODELS[KEY]["d"], C.MODELS[KEY]["n"]; KT, NG = D // 128, N // 128
MS = [1, 2, 3, 4, 5, 7, 8, 9, 12, 15, 16, 17, 24, 31, 32, 33, 37, 40, 48, 57, 63, 64, 65, 72, 96, 100, 127, 128, 129,
      160, 191, 192, 200, 231, 255, 256]
LAYOUTS = ["std", "ldpad", "ldodd", "offset"]
GUARD = 4096
fails, worst, notes = [], {}, []
torch.backends.cuda.matmul.allow_tf32 = False
T0 = time.time()


def log(s): print(f"[{time.time() - T0:7.1f}s] {s}", flush=True)


def flag(st, tag):
    if mod.error_flag(st): fails.append(f"{tag}: ERROR FLAG set"); log(f"ERROR FLAG at {tag}")


def scale_buf(M, G, layout):
    # token-major FP32 (M, G), element (t, g) at base + g * ld + t; returns (view, backing buffer, offset, ld)
    ld = {"std": B.ld_for(M), "ldpad": B.ld_for(M) + 8, "ldodd": B.ld_for(M) + 1, "offset": B.ld_for(M) + 4}[layout]
    off = 3 if layout == "offset" else 0
    buf = torch.full((off + G * ld + 8,), float("nan"), device=C.DEV, dtype=torch.float32)
    return buf.as_strided((M, G), (1, ld), off), buf, off, ld


def out_bufs(M, layout):
    raw = torch.empty(GUARD + M * N + GUARD, device=C.DEV, dtype=torch.uint8); raw.fill_(0x7F)
    h8 = raw[GUARD:GUARD + M * N].view(C.F8).view(M, N)
    hs, hbuf, off, ld = scale_buf(M, NG, layout)
    return dict(raw=raw, h8=h8, hs=hs, hbuf=hbuf, off=off, ld=ld, M=M)


def reset(o):
    o["raw"].fill_(0x7F); o["hbuf"].fill_(float("nan"))


def fresh_x(M, seed):
    g = torch.Generator(device=C.DEV).manual_seed(seed)
    x = torch.randn(M, D, device=C.DEV, generator=g)
    amp = torch.exp(torch.empty(M, 1, device=C.DEV).uniform_(-4.6, 4.6, generator=g))          # 1e-2 .. 1e2 per token
    grp = (torch.rand(M, KT, device=C.DEV, generator=g) < 0.05).float() * 30 + 1                 # outlier groups x31
    x = x * amp * grp.repeat_interleave(128, 1)
    if M >= 3: x[1] = 0                                                                          # a zero token
    return x


def set_inputs(xin, x):
    q, s = B.quant_groups(x)
    xin["x8"].copy_(q); xin["xs"].copy_(s)


def in_bufs(M, layout):
    x8 = torch.empty(M, D, device=C.DEV, dtype=C.F8)
    xs, xbuf, _, _ = scale_buf(M, KT, layout)
    xbuf.fill_(1.0)                                    # padding of the x-scale buffer: finite junk, must be ignored
    return dict(x8=x8, xs=xs, xbuf=xbuf)


def reference(xin, st, Wf):
    gu = B.dequant(xin["x8"], xin["xs"]) @ Wf.T
    return B.reference(gu, st["U"], st["V"])


def check(tag, o, ref, v):
    M = o["M"]; h8, hs = o["h8"], o["hs"]
    e, et, es = B.errors(h8, hs, ref)
    worst.setdefault(v, [0.0, 0.0, 0.0])
    w = worst[v]; w[0] = max(w[0], e); w[1] = max(w[1], et); w[2] = max(w[2], es)
    ok = e < B.TOL and et < B.TOL_TOKEN and es < B.TOL_SCALE
    msg = []
    if not ok: msg.append(f"err {e:.4f}/{et:.4f} scale {es:.4f}")
    # max |q| per group must be 448 (q = e4m3(y / s) with s = amax / 448) wherever the reference group is nonzero
    qa = h8.float().abs().reshape(M, NG, 128).amax(-1)
    nz = ref.reshape(M, NG, 128).abs().amax(-1) > 0
    bad_q = int(((qa != 448) & nz).sum())
    if bad_q: msg.append(f"{bad_q} groups with max|q| != 448")
    # hs elements outside the logical positions untouched; guard bytes of h8 untouched
    mask = torch.ones_like(o["hbuf"], dtype=torch.bool)
    idx = o["off"] + (torch.arange(NG, device=C.DEV)[:, None] * o["ld"] + torch.arange(M, device=C.DEV)[None, :]).reshape(-1)
    mask[idx] = False
    if not bool(torch.isnan(o["hbuf"][mask]).all()): msg.append("hs written outside its logical elements")
    if not (bool((o["raw"][:GUARD] == 0x7F).all()) and bool((o["raw"][GUARD + M * N:] == 0x7F).all())):
        msg.append("h8 guard bytes overwritten")
    if msg: fails.append(f"{tag}: " + "; ".join(msg)); log(f"FAIL {tag}: " + "; ".join(msg))
    return ok and not msg


def same(a, b):
    return torch.equal(a["h8"].view(torch.uint8), b["h8"].view(torch.uint8)) and torch.equal(a["hs"], b["hs"])


log(f"bfp8_fused hash {B.module_hash('bfp8_fused')[:12]}, GPU {torch.cuda.get_device_name()}")
W8, Ws = FB.make_weights(KEY); Wf = B.dequant_weight_blocks(W8, Ws)
states = {v: mod.setup(KEY, v, W8, Ws) for v in mod.VARIANTS}
for v in states: flag(states[v], f"{v} setup")

# ---- 1-3: per variant and M ----
for v, st in states.items():
    for iM, M in enumerate(MS):
        lay = LAYOUTS[iM % 4]; lay2 = LAYOUTS[(iM + 1) % 4]
        xin = in_bufs(M, lay); o = out_bufs(M, lay2)
        for i in range(2):
            set_inputs(xin, fresh_x(M, 1000 * M + 17 * i + 3)); ref = reference(xin, st, Wf); reset(o)
            mod.run(st, xin["x8"], xin["xs"], o["h8"], o["hs"]); torch.cuda.synchronize()
            check(f"{v} M={M} eager#{i} xs:{lay} hs:{lay2}", o, ref, v)
        flag(st, f"{v} M={M} eager")
        first = {k: o[k].clone() for k in ("h8", "hs")}
        for _ in range(5):
            reset(o); mod.run(st, xin["x8"], xin["xs"], o["h8"], o["hs"])
        torch.cuda.synchronize()
        if not same(first, o):
            fails.append(f"{v} M={M}: repeated identical calls differ "
                         f"({int((first['h8'].view(torch.uint8) != o['h8'].view(torch.uint8)).sum())} bytes)")
            log(fails[-1])
        flag(st, f"{v} M={M} repeat")
        if M in (1, 2, 5, 16, 17, 37, 64, 65, 129, 256):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for _ in range(3): mod.run(st, xin["x8"], xin["xs"], o["h8"], o["hs"])
            nrep = 20 if M in (1, 16, 64) else 4
            for i in range(nrep):
                if i % 4 == 0:
                    set_inputs(xin, fresh_x(M, 7000 + 1000 * M + i)); ref = reference(xin, st, Wf); reset(o)
                g.replay()
                if i % 4 == 3:
                    torch.cuda.synchronize()
                    check(f"{v} M={M} graph#{i}", o, ref, v)
                    e = out_bufs(M, lay2); mod.run(st, xin["x8"], xin["xs"], e["h8"], e["hs"]); torch.cuda.synchronize()
                    if not same(e, o): fails.append(f"{v} M={M}: graph replay != eager"); log(fails[-1])
            flag(st, f"{v} M={M} graph")
            del g
    log(f"{v}: per-M phase done, worst err/token/scale {[round(x, 5) for x in worst.get(v, [])]}")

# ---- 4: long mixed stream, every call compared with its golden bytes on the GPU ----
combos = []
for v in states:
    for M in (1, 16, 37, 64):
        for k in range(6):
            lay = LAYOUTS[(k + M) % 4]
            xin = in_bufs(M, lay); set_inputs(xin, fresh_x(M, 50000 + 100 * M + k))
            o = out_bufs(M, LAYOUTS[k % 4]); ref = reference(xin, states[v], Wf)
            mod.run(states[v], xin["x8"], xin["xs"], o["h8"], o["hs"]); torch.cuda.synchronize()
            if check(f"stream-golden {v} M={M} set{k}", o, ref, v):
                combos.append((v, M, xin, o, o["h8"].view(torch.uint8).clone(), o["hs"].clone()))
mism = torch.zeros((), device=C.DEV, dtype=torch.int64)
ROUNDS = 120
order = list(range(len(combos)))
for rnd in range(ROUNDS):
    gperm = torch.Generator().manual_seed(rnd)
    for ci in torch.randperm(len(order), generator=gperm).tolist():
        v, M, xin, o, gh8, ghs = combos[ci]
        reset(o); mod.run(states[v], xin["x8"], xin["xs"], o["h8"], o["hs"])
        mism += (o["h8"].view(torch.uint8) != gh8).sum() + (o["hs"] != ghs).sum()
torch.cuda.synchronize()
nm = int(mism)
log(f"long mixed stream: {ROUNDS} rounds x {len(combos)} calls, mismatching bytes/scales vs golden: {nm}")
if nm: fails.append(f"long mixed stream: {nm} mismatches vs golden (nondeterminism / race)")
for v in states: flag(states[v], f"{v} long stream")
del combos

# ---- 5: one graph mixing variants and Ms, replayed with new inputs ----
bufs = []
for v, M, lay in (("b256", 1, "std"), ("b512", 64, "ldodd"), ("id", 37, "offset"), ("b1024", 17, "ldpad"),
                  ("b256", 129, "ldodd"), ("b512", 5, "std"), ("b1024", 64, "offset"), ("id", 256, "ldpad"),
                  ("b1024", 200, "std"), ("b512", 129, "ldpad")):
    xin = in_bufs(M, lay); set_inputs(xin, fresh_x(M, 555 + M)); o = out_bufs(M, lay)
    mod.run(states[v], xin["x8"], xin["xs"], o["h8"], o["hs"])
    bufs.append((v, M, xin, o))
torch.cuda.synchronize()
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    for v, M, xin, o in bufs: mod.run(states[v], xin["x8"], xin["xs"], o["h8"], o["hs"])
for rnd in range(3):
    refs = []
    for k, (v, M, xin, o) in enumerate(bufs):
        set_inputs(xin, fresh_x(M, 999 + 13 * rnd + k)); refs.append(reference(xin, states[v], Wf)); reset(o)
    for _ in range(10): g.replay()
    torch.cuda.synchronize()
    for (v, M, xin, o), ref in zip(bufs, refs): check(f"mixed graph rnd{rnd} {v} M={M}", o, ref, v)
for v in states: flag(states[v], "mixed graph")
del g, bufs
log("mixed graph done")

# ---- 6: second weight tensor (different values) after freeing the first ----
ptr_a = W8.data_ptr()
del states, st, W8, Ws, Wf; torch.cuda.synchronize()
W8b = torch.empty((2 * N, D), device=C.DEV, dtype=C.F8)        # same size: the caching allocator reuses W8's block
gen = torch.Generator(device=C.DEV).manual_seed(4242)
Wb = torch.randn((2 * N, D), generator=gen, device=C.DEV, dtype=torch.float32) / D ** 0.5 * 1.7
q_, Wsb = B.quant_weight_blocks(Wb); W8b.copy_(q_); del Wb, q_
same_addr = W8b.data_ptr() == ptr_a
log(f"second W8: same address as the first = {same_addr}")
notes.append(f"second-W8 same address as first: {same_addr}")
Wfb = B.dequant_weight_blocks(W8b, Wsb)
for v in mod.VARIANTS:
    st = mod.setup(KEY, v, W8b, Wsb)
    for M in (1, 64):
        xin = in_bufs(M, "std"); set_inputs(xin, fresh_x(M, 4242 + M)); o = out_bufs(M, "std")
        ref = reference(xin, st, Wfb)
        mod.run(st, xin["x8"], xin["xs"], o["h8"], o["hs"]); torch.cuda.synchronize()
        check(f"second-W8 {v} M={M}", o, ref, v + "_W8b")
    flag(st, f"second-W8 {v}")

print("worst err / token err / scale err:", {k: [round(x, 5) for x in w] for k, w in worst.items()}, flush=True)
print("notes:", notes, flush=True)
print("\n".join(fails) if fails else "ROBUST: ALL PASS", flush=True)
sys.exit(1 if fails else 0)

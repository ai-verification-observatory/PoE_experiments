# Independent robustness check of fusedblock_p with VALID inputs only (no fault-provoking or invalid-input tests):
#  - fresh random x8 and scales between calls on the same buffers (eager), every M class incl. multi-chunk M > 64
#  - repeated calls on identical input (reports differing bytes: split-K float atomics may legitimately reorder sums)
#  - CUDA-graph capture, then new inputs copied into the static buffers and replayed, compared with eager
#  - long stress: many graph replays with fresh inputs, rotating M
#  - one graph mixing all variants and several Ms
#  - error_flag(st) read after every phase (must stay False)
# Run: python -m tests.verify_fusedblock_p_robust
import math, sys, torch
from hidden_kernels import common as C
from hidden_kernels import fusedblock_p as mod
from hidden_kernels.fusedblock_bench import errors, make_weights

torch.backends.cuda.matmul.allow_tf32 = False
KEY = "32B"
d, n = C.MODELS[KEY]["d"], C.MODELS[KEY]["n"]
MS = [1, 2, 3, 5, 8, 16, 17, 31, 33, 37, 63, 64, 65, 100, 128, 129, 200, 255, 256]
fails, notes = [], []
W8 = make_weights(KEY)
SW = 2 / math.sqrt(d)
Wfp32 = W8.float() * SW
sw = torch.tensor([SW], device=C.DEV, dtype=torch.float32)


def fresh(M, seed):
    g = torch.Generator(device=C.DEV).manual_seed(seed)
    a = float(torch.empty(1).uniform_(0.25, 3.0, generator=torch.Generator().manual_seed(seed)))
    sxv = float(torch.empty(1).uniform_(0.2, 1.0, generator=torch.Generator().manual_seed(seed + 1)))
    x8 = (torch.randn(M, d, device=C.DEV, dtype=torch.bfloat16, generator=g) * a).to(C.F8)
    return x8, sxv


def ref_of(st, x8, sxv):
    gu = (x8.float() * sxv) @ Wfp32.T
    r = C.reference(gu, st["U"], st["V"])
    return r, (r.abs().amax() / 448).clamp(min=1e-12).reshape(1)


def load(st, x8b, sxb, sb, M, seed):
    x8, sxv = fresh(M, seed)
    x8b.copy_(x8); sxb.fill_(sxv)
    r, s = ref_of(st, x8, sxv)
    sb.copy_(s)
    return r


def chk(tag, st, h8, r, s):
    e, et, ok = errors(h8.float() * s, r)
    if not ok: fails.append(f"{tag}: err {e:.4f}/{et:.4f}")
    if mod.error_flag(st): fails.append(f"{tag}: error flag set")
    return e


def bufs(M):
    return (torch.empty(M, d, device=C.DEV, dtype=C.F8), torch.empty(M, n, device=C.DEV, dtype=C.F8),
            torch.empty(1, device=C.DEV, dtype=torch.float32), torch.empty(1, device=C.DEV, dtype=torch.float32))


states = {v: mod.setup(KEY, v, W8) for v in mod.VARIANTS}
for v, st in states.items():
    worst, ndiff = 0.0, {}
    for M in MS:
        x8b, h8, sxb, sb = bufs(M)
        for i in range(3):                                         # eager, fresh inputs, same buffers
            r = load(st, x8b, sxb, sb, M, 1000 * M + i)
            h8.view(torch.uint8).fill_(0x7F)
            mod.run(st, x8b, h8, sxb, sw, sb); torch.cuda.synchronize()
            worst = max(worst, chk(f"{v} M={M} eager#{i}", st, h8, r, sb))
        first = h8.clone()                                         # repeated identical calls
        for _ in range(4):
            h8.view(torch.uint8).fill_(0x7F); mod.run(st, x8b, h8, sxb, sw, sb)
        torch.cuda.synchronize()
        worst = max(worst, chk(f"{v} M={M} repeat", st, h8, r, sb))
        nd = (first.view(torch.uint8) != h8.view(torch.uint8)).sum().item()
        if nd: ndiff[M] = nd
        g = torch.cuda.CUDAGraph()                                 # graph capture + replay with new inputs
        with torch.cuda.graph(g):
            mod.run(st, x8b, h8, sxb, sw, sb)
        for i in range(3):
            r = load(st, x8b, sxb, sb, M, 50000 + 1000 * M + i)
            h8.view(torch.uint8).fill_(0x7F)
            g.replay(); torch.cuda.synchronize()
            worst = max(worst, chk(f"{v} M={M} graph#{i}", st, h8, r, sb))
            eager = torch.empty_like(h8); eager.view(torch.uint8).fill_(0x7F)
            mod.run(st, x8b, eager, sxb, sw, sb); torch.cuda.synchronize()
            chk(f"{v} M={M} eager-after-graph#{i}", st, eager, r, sb)
            nd = (eager.view(torch.uint8) != h8.view(torch.uint8)).sum().item()
            if nd: ndiff[f"g{M}"] = max(nd, ndiff.get(f"g{M}", 0))
        del g
    # stress: many replays with fresh inputs, rotating M (graphs captured once)
    gs = {}
    for M in (1, 8, 37, 64, 129):
        x8b, h8, sxb, sb = bufs(M)
        mod.run(st, x8b.zero_(), h8, sxb.fill_(1.), sw, sb.fill_(1.)); torch.cuda.synchronize()
        mod.error_flag(st)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(3): mod.run(st, x8b, h8, sxb, sw, sb)   # 3 back-to-back calls per replay
        gs[M] = (g, x8b, h8, sxb, sb)
    for it in range(60):
        M = list(gs)[it % len(gs)]
        g, x8b, h8, sxb, sb = gs[M]
        r = load(st, x8b, sxb, sb, M, 777000 + it)
        h8.view(torch.uint8).fill_(0x7F)
        g.replay(); torch.cuda.synchronize()
        worst = max(worst, chk(f"{v} stress#{it} M={M}", st, h8, r, sb))
    del gs
    print(f"{v}: worst rel err {worst:.4f}; repeat/graph-vs-eager differing bytes {ndiff or 'none'}", flush=True)
    if ndiff: notes.append(f"{v}: nondeterministic bytes {ndiff}")
    torch.cuda.empty_cache()

# one graph mixing all variants and several Ms, replayed with fresh inputs
mix = [(v, M) for v in mod.VARIANTS for M in (1, 17, 129)]
bb = {k: bufs(k[1]) for k in mix}
for (v, M), (x8b, h8, sxb, sb) in bb.items():
    mod.run(states[v], x8b.zero_(), h8, sxb.fill_(1.), sw, sb.fill_(1.))
torch.cuda.synchronize()
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    for (v, M), (x8b, h8, sxb, sb) in bb.items(): mod.run(states[v], x8b, h8, sxb, sw, sb)
for rep in range(3):
    refs = {}
    for (v, M), (x8b, h8, sxb, sb) in bb.items():
        refs[(v, M)] = load(states[v], x8b, sxb, sb, M, 900000 + 100 * rep + M); h8.view(torch.uint8).fill_(0x7F)
    g.replay(); torch.cuda.synchronize()
    for (v, M), (x8b, h8, sxb, sb) in bb.items(): chk(f"mixed#{rep} {v} M={M}", states[v], h8, refs[(v, M)], sb)
print("notes:", notes or "none")
print("\n".join(fails) if fails else "ROBUST: ALL PASS")
sys.exit(1 if fails else 0)

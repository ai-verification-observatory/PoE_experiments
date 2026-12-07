# Independent robustness check of fusedblock_b with VALID inputs only (no fault-provoking or invalid-input tests):
#  - fresh random x8 and scales (sx, sw, s) between calls on the same buffers, eager, for M = 1..256 incl. tile edges
#  - repeated calls on identical input give identical bytes (no stale state / caching across calls)
#  - CUDA-graph capture, new inputs and scales copied into the static buffers, replay (many times) == eager
#  - one graph mixing variants and Ms
#  - a second weight tensor (different values) after freeing the first: setup must not reuse stale permuted weights
#  - error_flag(st) read after every phase
# Run: python -m tests.verify_fusedblock_b_robust
import sys, math, torch
from hidden_kernels import common as C
from hidden_kernels import fusedblock_b as mod
from hidden_kernels.fusedblock_bench import errors, make_weights

KEY = "32B"; D, N = C.MODELS[KEY]["d"], C.MODELS[KEY]["n"]
MS = [1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100, 127, 128, 129, 191, 200, 255, 256]
fails = []; worst = {}


def flag(st, tag):
    if mod.error_flag(st): fails.append(f"{tag}: ERROR FLAG set"); print(f"ERROR FLAG at {tag}", flush=True)


def fresh_inputs(M, seed):
    g = torch.Generator(device=C.DEV).manual_seed(seed)
    gc = torch.Generator().manual_seed(seed)
    amp = float(torch.empty(1).uniform_(0.3, 3.0, generator=gc))
    x8 = (torch.randn(M, D, device=C.DEV, generator=g) * amp).clamp(-440, 440).to(C.F8)
    sx = torch.empty(1).uniform_(0.1, 2.0, generator=gc).to(C.DEV)
    sw = torch.empty(1).uniform_(0.5, 2.0, generator=gc).to(C.DEV) / math.sqrt(D)
    return x8, sx, sw


def ref_and_scale(x8, sx, sw, Wf, st):
    gu = (x8.float() * sx) @ (Wf * sw).T
    ref = C.reference(gu, st["U"], st["V"])
    return ref, (ref.abs().amax() / 448).clamp(min=1e-12).reshape(1)


def chk(tag, h8, ref, s, v):
    e, et, ok = errors(h8.float() * s, ref)
    worst[v] = max(worst.get(v, 0.0), e)
    if not ok: fails.append(f"{tag}: err {e:.4f}/{et:.4f}"); print(f"FAIL {tag} {e:.4f}/{et:.4f}", flush=True)


W8 = make_weights(KEY); Wf = W8.float()
states = {v: mod.setup(KEY, v, W8) for v in mod.VARIANTS}
for v, st in states.items():
    flag(st, f"{v} setup")
    for M in MS:
        x8 = torch.empty(M, D, device=C.DEV, dtype=C.F8); h8 = torch.empty(M, N, device=C.DEV, dtype=C.F8)
        sx = torch.empty(1, device=C.DEV); sw = torch.empty(1, device=C.DEV); s = torch.empty(1, device=C.DEV)
        # eager, fresh inputs and scales into the same buffers
        for i in range(2):
            a, b, c = fresh_inputs(M, 101 * M + i); x8.copy_(a); sx.copy_(b); sw.copy_(c)
            ref, sc = ref_and_scale(x8, sx, sw, Wf, st); s.copy_(sc)
            h8.view(torch.uint8).fill_(0x7F)
            mod.run(st, x8, h8, sx, sw, s); torch.cuda.synchronize()
            chk(f"{v} M={M} eager#{i}", h8, ref, s, v)
        flag(st, f"{v} M={M} eager")
        # repeated calls, identical input -> identical bytes
        first = h8.clone()
        for _ in range(5):
            h8.view(torch.uint8).fill_(0x7F); mod.run(st, x8, h8, sx, sw, s)
        torch.cuda.synchronize()
        if not torch.equal(first.view(torch.uint8), h8.view(torch.uint8)):
            fails.append(f"{v} M={M}: repeated call differs in {(first.view(torch.uint8) != h8.view(torch.uint8)).sum().item()} bytes")
        flag(st, f"{v} M={M} repeat")
        # CUDA graph with 3 calls; replay with new inputs/scales; compare with eager
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(3): mod.run(st, x8, h8, sx, sw, s)
        nrep = 30 if M in (1, 16, 64) else 3
        for i in range(nrep):
            if i % 10 == 0 or nrep == 3:
                a, b, c = fresh_inputs(M, 7000 + 101 * M + i); x8.copy_(a); sx.copy_(b); sw.copy_(c)
                ref, sc = ref_and_scale(x8, sx, sw, Wf, st); s.copy_(sc)
                h8.view(torch.uint8).fill_(0x7F)
            g.replay()
            if i % 10 == 9 or nrep == 3:
                torch.cuda.synchronize()
                chk(f"{v} M={M} graph#{i}", h8, ref, s, v)
                eager = torch.empty_like(h8); eager.view(torch.uint8).fill_(0x7F)
                mod.run(st, x8, eager, sx, sw, s); torch.cuda.synchronize()
                if not torch.equal(eager.view(torch.uint8), h8.view(torch.uint8)):
                    fails.append(f"{v} M={M}: graph replay != eager ({(eager.view(torch.uint8) != h8.view(torch.uint8)).sum().item()} bytes)")
        flag(st, f"{v} M={M} graph")
        del g, x8, h8
    print(f"{v}: worst rel err {worst.get(v, 0):.5f}, flag {mod.error_flag(st)}", flush=True)

# long back-to-back stream: 500 calls per variant at M = 1 and 64, fresh inputs before the last call
for v, st in states.items():
    for M in (1, 64):
        x8, sx, sw = fresh_inputs(M, 31337 + M); h8 = torch.empty(M, N, device=C.DEV, dtype=C.F8)
        ref, s = ref_and_scale(x8, sx, sw, Wf, st)
        for _ in range(500): mod.run(st, x8, h8, sx, sw, s)
        torch.cuda.synchronize(); chk(f"{v} M={M} 500x", h8, ref, s, v); flag(st, f"{v} M={M} 500x")

# one graph mixing variants and Ms, replayed with new inputs
bufs = []
for v, M in (("b256", 1), ("b512", 64), ("id", 37), ("b1024", 17), ("b256", 129), ("b512", 5), ("b1024", 64)):
    x8, sx, sw = fresh_inputs(M, 555 + M); h8 = torch.empty(M, N, device=C.DEV, dtype=C.F8)
    s = torch.ones(1, device=C.DEV)
    bufs.append((v, M, x8, sx, sw, h8, s))
for v, M, x8, sx, sw, h8, s in bufs: mod.run(states[v], x8, h8, sx, sw, s)
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    for v, M, x8, sx, sw, h8, s in bufs: mod.run(states[v], x8, h8, sx, sw, s)
for rnd in range(3):
    refs = []
    for k, (v, M, x8, sx, sw, h8, s) in enumerate(bufs):
        a, b, c = fresh_inputs(M, 999 + 13 * rnd + k); x8.copy_(a); sx.copy_(b); sw.copy_(c)
        ref, sc = ref_and_scale(x8, sx, sw, Wf, states[v]); s.copy_(sc); h8.view(torch.uint8).fill_(0x7F); refs.append(ref)
    for _ in range(10): g.replay()
    torch.cuda.synchronize()
    for (v, M, x8, sx, sw, h8, s), ref in zip(bufs, refs): chk(f"mixed graph rnd{rnd} {v} M={M}", h8, ref, s, v)
    flag(states["id"], f"mixed graph rnd{rnd}")
del g, bufs, states

# second weight tensor with different values after freeing the first (stale permuted-weight cache?)
ptr_a = W8.data_ptr()
del W8, Wf; torch.cuda.synchronize(); torch.cuda.empty_cache()
gen = torch.Generator(device=C.DEV).manual_seed(4242)
W8b = torch.randn((2 * N, D), generator=gen, device=C.DEV, dtype=torch.bfloat16).to(C.F8)
print(f"second W8: same address as first = {W8b.data_ptr() == ptr_a}", flush=True)
Wfb = W8b.float()
for v in ("id", "b256"):
    st = mod.setup(KEY, v, W8b)
    for M in (1, 64):
        x8, sx, sw = fresh_inputs(M, 4242 + M); h8 = torch.empty(M, N, device=C.DEV, dtype=C.F8)
        h8.view(torch.uint8).fill_(0x7F)
        ref, s = ref_and_scale(x8, sx, sw, Wfb, st)
        mod.run(st, x8, h8, sx, sw, s); torch.cuda.synchronize()
        chk(f"second-W8 {v} M={M}", h8, ref, s, v + "_W8b")
    flag(st, f"second-W8 {v}")

print("worst:", {k: round(x, 5) for k, x in worst.items()})
print("\n".join(fails) if fails else "ROBUST: ALL PASS")
sys.exit(1 if fails else 0)

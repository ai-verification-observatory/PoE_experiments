"""Independent robustness check of fusedblock_a (valid inputs only; no fault or invalid-input tests).
Phases: (1) fresh random inputs/scales per call, many Ms, with a padded h8 buffer whose tail rows must stay untouched;
(2) many back-to-back calls without sync, interleaving variants and Ms, verified afterwards; (3) CUDA-graph capture and
replay with fresh inputs/scales copied into the static buffers between replays, plus a long multi-call graph. The error
flag is read after every phase.
Run: python -m tests.verify_fusedblock_a_robust"""
import math, torch
from hidden_kernels import common as C
from hidden_kernels import fusedblock_a as A
from hidden_kernels.fusedblock_bench import errors, make_weights

key = "32B"; d, n = C.MODELS[key]["d"], C.MODELS[key]["n"]
W8 = make_weights(key)
sw = torch.tensor([2 / math.sqrt(d)], device=C.DEV, dtype=torch.float32)
Wfp32 = W8.float() * sw
states = {v: A.setup(key, v, W8) for v in A.VARIANTS}
gen = torch.Generator(device=C.DEV).manual_seed(777)
fails = []


def rand_x(M):
    return (torch.randn((M, d), generator=gen, device=C.DEV, dtype=torch.bfloat16) *
            (0.5 + torch.rand(1, generator=gen, device=C.DEV).item())).to(C.F8)


def ref_and_s(x8, sx, st):
    r = C.reference((x8.float() * sx) @ Wfp32.T, st["U"], st["V"])
    return r, (r.abs().amax() / 448).clamp(min=1e-12).reshape(1)


def check(tag, out, ref, s):
    err, et, ok = errors(out.float() * s, ref)
    if not ok: fails.append(f"{tag} err={err:.5f}/{et:.5f}")
    return err


def flag(phase):
    f = A.error_flag(None)
    print(f"ERROR FLAG after {phase}: {f}", flush=True)
    if f: fails.append(f"error flag set after {phase}")


# ---- phase 1: fresh inputs per call, padded output buffer
PAD = 3
for v, st in states.items():
    worst = 0.0
    for M in (1, 2, 3, 7, 8, 9, 16, 31, 33, 63, 64, 65, 100, 128, 129, 191, 200, 255, 256):
        for rep in range(2):
            x8 = rand_x(M); sx = torch.rand(1, generator=gen, device=C.DEV) * .75 + .25
            ref, s = ref_and_s(x8, sx, st)
            buf = torch.empty((M + PAD, n), device=C.DEV, dtype=C.F8); buf.view(torch.uint8).fill_(0x7f)
            A.run(st, x8, buf[:M], sx, sw, s); torch.cuda.synchronize()
            worst = max(worst, check(f"P1 {v} M={M} rep={rep}", buf[:M], ref, s))
            if not bool((buf[M:].view(torch.uint8) == 0x7f).all()): fails.append(f"P1 {v} M={M}: write past h8")
    print(f"P1 {v}: worst err {worst:.5f}", flush=True)
flag("phase 1")

# ---- phase 2: many back-to-back calls, no sync, variants and Ms interleaved
seq = [(v, M) for _ in range(25) for M in (1, 64, 17, 129, 8, 256, 33) for v in A.VARIANTS]
jobs = []
for i, (v, M) in enumerate(seq):
    x8 = rand_x(M); sx = torch.rand(1, generator=gen, device=C.DEV) * .75 + .25
    s = torch.rand(1, generator=gen, device=C.DEV) * .02 + .01      # placeholder; replaced by the true scale below
    h8 = torch.empty((M, n), device=C.DEV, dtype=C.F8); h8.view(torch.uint8).fill_(0x7f)
    jobs.append((v, M, x8, sx, s, h8))
# compute true scales first (so the launches below run back to back)
for j, (v, M, x8, sx, s, h8) in enumerate(jobs):
    _, s_true = ref_and_s(x8, sx, states[v]); s.copy_(s_true)
torch.cuda.synchronize()
for (v, M, x8, sx, s, h8) in jobs: A.run(states[v], x8, h8, sx, sw, s)
torch.cuda.synchronize()
worst = 0.0
for j, (v, M, x8, sx, s, h8) in enumerate(jobs):
    ref, _ = ref_and_s(x8, sx, states[v]); worst = max(worst, check(f"P2 #{j} {v} M={M}", h8, ref, s))
print(f"P2: {len(jobs)} back-to-back calls, worst err {worst:.5f}", flush=True)
# plain repetition: 400 calls of each variant at M=1 and M=64 on the same input, last output verified
for v, st in states.items():
    for M in (1, 64):
        x8 = rand_x(M); sx = torch.tensor([.5], device=C.DEV); ref, s = ref_and_s(x8, sx, st)
        h8 = torch.empty((M, n), device=C.DEV, dtype=C.F8)
        first = None
        for r in range(400):
            A.run(st, x8, h8, sx, sw, s)
            if r == 0: torch.cuda.synchronize(); first = h8.clone()
        torch.cuda.synchronize()
        check(f"P2rep {v} M={M}", h8, ref, s)
        if not torch.equal(first.view(torch.uint8), h8.view(torch.uint8)):
            print(f"P2rep {v} M={M}: output differs between call 1 and 400 (bytes differ: "
                  f"{int((first.view(torch.uint8) != h8.view(torch.uint8)).sum())})", flush=True)
print("P2rep done", flush=True)
flag("phase 2")

# ---- phase 3: CUDA graphs with fresh inputs between replays
for v, st in states.items():
    for M in (1, 8, 16, 64, 129):
        xs = rand_x(M); sxs = torch.tensor([.5], device=C.DEV); ss = torch.tensor([.01], device=C.DEV)
        hs = torch.empty((M, n), device=C.DEV, dtype=C.F8)
        for _ in range(3): A.run(st, xs, hs, sxs, sw, ss)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g): A.run(st, xs, hs, sxs, sw, ss)
        worst = 0.0
        for r in range(6):
            x8 = rand_x(M); sx = torch.rand(1, generator=gen, device=C.DEV) * .75 + .25
            ref, s = ref_and_s(x8, sx, st)
            xs.copy_(x8); sxs.copy_(sx); ss.copy_(s); hs.view(torch.uint8).fill_(0x7f)
            g.replay(); torch.cuda.synchronize()
            worst = max(worst, check(f"P3 {v} M={M} replay={r}", hs, ref, s))
        # long graph: 20 calls per graph, 100 replays, then verify
        g2 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g2):
            for _ in range(20): A.run(st, xs, hs, sxs, sw, ss)
        for _ in range(100): g2.replay()
        torch.cuda.synchronize()
        ref, _ = ref_and_s(xs, sxs, st)
        worst = max(worst, check(f"P3long {v} M={M}", hs, ref, ss))
        del g, g2
        print(f"P3 {v} M={M}: worst err {worst:.5f}", flush=True)
flag("phase 3")

print("FAILURES:\n  " + "\n  ".join(fails) if fails else "ROBUSTNESS: ALL PASS", flush=True)
if fails: raise SystemExit(1)

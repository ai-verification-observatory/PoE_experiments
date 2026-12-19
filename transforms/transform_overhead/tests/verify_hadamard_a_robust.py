# Independent robustness check of hadamard_a (valid inputs only): fresh random inputs between calls, repeated calls
# (bitwise determinism), several input distributions / scales, row-offset views of a larger buffer, CUDA-graph replay
# with new data and a new scale copied into the captured buffers, and host-check rejection (called directly, no launch).
#   python -m tests.verify_hadamard_a_robust
import torch
from hidden_kernels import common as C, hadamard_a as mod
from hidden_kernels.bench import errors, TOL, TOL_TOKEN

fails = []

def judge(tag, out, ref):
    if not torch.isfinite(out).all():
        fails.append(tag); print(f"  {tag}: NON-FINITE FAIL", flush=True); return
    e, et = errors(out, ref); ok = e < TOL and et < TOL_TOKEN
    if not ok: fails.append(tag)
    print(f"  {tag}: {e:.4f}/{et:.4f}{'' if ok else ' FAIL'}", flush=True)

def gen(M, n, seed, kind):
    g = torch.Generator(device=C.DEV).manual_seed(seed)
    x = torch.randn(M, 2 * n, device=C.DEV, generator=g, dtype=torch.float32)
    if kind == "big": x = x * 300.0
    elif kind == "small": x = x * 1e-3
    elif kind == "cube": x = x ** 3
    elif kind == "uniform": x = torch.rand(M, 2 * n, device=C.DEV, generator=g) * 4 - 1   # biased, non-symmetric
    elif kind == "rowscale": x = x * torch.logspace(-2, 2, M, device=C.DEV)[:, None]      # per-token scales differ
    return x.to(torch.bfloat16)

def call(st, gu, s):
    M, n = gu.shape[0], gu.shape[1] // 2
    h8 = torch.empty(M, n, device=C.DEV, dtype=C.F8); h8.view(torch.uint8).fill_(0x7F)
    mod.run(st, gu, h8, s); torch.cuda.synchronize()
    return h8

for key in ("8B", "32B"):
    n = C.MODELS[key]["n"]; st = mod.setup(key, "f4")
    print(f"== {key}", flush=True)
    # 1. fresh inputs, several distributions, Ms around the 32B dispatch switch (132 / 133) and tails
    for M in (1, 4, 31, 131, 132, 133, 135, 264, 777):
        for kind in ("randn", "big", "small", "cube", "uniform", "rowscale"):
            if M > 135 and kind not in ("randn", "rowscale"): continue
            gu = gen(M, n, 7 * M + hash(kind) % 1000, kind)
            ref = C.reference(gu, st["U"], st["V"]); s = C.static_scale(ref)
            if kind == "rowscale":   # per-token error vs that token's own norm still bounded? (FP8 underflow for tiny rows)
                h8 = call(st, gu, s); out = h8.float() * s
                big = ref.norm(dim=1) > 0.05 * ref.norm(dim=1).max()
                judge(f"M={M} {kind} (rows >= 5% of max)", out[big], ref[big])
            else:
                judge(f"M={M} {kind}", call(st, gu, s).float() * s, ref)
    # 2. repeated calls: bitwise identical, and a call on new data in between does not leak into the next
    for M in (1, 64, 133, 2048):
        gu = gen(M, n, 11 + M, "randn"); ref = C.reference(gu, st["U"], st["V"]); s = C.static_scale(ref)
        a = call(st, gu, s).view(torch.uint8).clone()
        call(st, gen(M, n, 99 + M, "big"), s)
        same = all(torch.equal(a, call(st, gu, s).view(torch.uint8)) for _ in range(5))
        if not same: fails.append(f"det M={M}")
        print(f"  determinism M={M}: {'bitwise identical x5' if same else 'DIFFERS FAIL'}", flush=True)
    # 3. row-offset view (contiguous, 16-byte aligned) of a larger buffer and output into a view of a larger buffer
    for M in (3, 200):
        big = gen(M + 5, n, 3 + M, "randn"); gu = big[2:2 + M]
        ref = C.reference(gu, st["U"], st["V"]); s = C.static_scale(ref)
        hbig = torch.empty(M + 4, n, device=C.DEV, dtype=C.F8); hbig.view(torch.uint8).fill_(0x7F)
        h8 = hbig[1:1 + M]; mod.run(st, gu, h8, s); torch.cuda.synchronize()
        untouched = bool((hbig[0].view(torch.uint8) == 0x7F).all() and (hbig[1 + M:].view(torch.uint8) == 0x7F).all())
        if not untouched: fails.append(f"view M={M} wrote outside")
        judge(f"view M={M} (outside rows untouched: {untouched})", h8.float() * s, ref)
    # 4. CUDA graph: capture once, then copy fresh data and a fresh scale into the captured buffers and replay
    for M in (1, 16, 132, 133, 1000):
        gu = gen(M, n, 5, "randn"); s = torch.ones(1, device=C.DEV); h8 = torch.empty(M, n, device=C.DEV, dtype=C.F8)
        for _ in range(3): mod.run(st, gu, h8, s)
        torch.cuda.synchronize(); g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(3): mod.run(st, gu, h8, s)
        for it in range(4):
            gu.copy_(gen(M, n, 1000 * it + M, "randn" if it % 2 == 0 else "cube"))
            ref = C.reference(gu, st["U"], st["V"]); s.copy_(C.static_scale(ref))
            h8.view(torch.uint8).fill_(0x7F); g.replay(); torch.cuda.synchronize()
            judge(f"graph M={M} replay {it}", h8.float() * s, ref)
        del g
    # 5. host checks reject invalid inputs (called directly: nothing is launched)
    M = 4; gu = gen(M, n, 1, "randn"); s = torch.ones(1, device=C.DEV); h8 = torch.empty(M, n, device=C.DEV, dtype=C.F8)
    gbuf = torch.empty(M * 2 * n + 8, device=C.DEV, dtype=torch.bfloat16)
    bad = {
        "gu fp16": (gu.half(), h8, s), "h8 uint8": (gu, h8.view(torch.uint8), s), "s fp64": (gu, h8, s.double()),
        "gu cpu": (gu.cpu(), h8, s), "gu wrong n": (gu[:, :n], h8, s), "h8 wrong M": (gu, h8[:3], s),
        "M = 0": (gu[:0], h8[:0], s), "gu non-contig": (gu.t().contiguous().t(), h8, s),
        "gu misaligned (2 B)": (gbuf[1:1 + M * 2 * n].view(M, 2 * n), h8, s), "s empty": (gu, h8, s[:0]),
        "gu 1-D": (gu.reshape(-1), h8, s),
    }
    for tag, (a, b, c) in bad.items():
        try:
            mod._host_check(st, a, b, c); fails.append(f"hostcheck {tag}"); print(f"  host check {tag}: NOT REJECTED FAIL")
        except (TypeError, ValueError) as ex:
            print(f"  host check {tag}: rejected ({type(ex).__name__})")
    del st; torch.cuda.empty_cache()

print("ROBUST: ALL PASS" if not fails else f"ROBUST: FAILURES {fails}", flush=True)

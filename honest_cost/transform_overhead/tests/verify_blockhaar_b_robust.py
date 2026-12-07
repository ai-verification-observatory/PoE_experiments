# Independent robustness check of blockhaar_b with VALID inputs only (no fault-provoking tests on raw kernels):
#  - fresh random inputs (and scales) between calls on the same buffers, eager
#  - repeated calls on the same input: outputs must be identical (no stale state / caching)
#  - CUDA-graph capture, then new inputs copied into the static buffers and replayed
#  - mixed-M interleaving (scratch/tile caches per M must not interfere)
#  - host-side checks reject bad inputs (raise in Python, no launch)
#  - hang-guard timeout flags stay 0
# Run: python -m tests.verify_blockhaar_b_robust
import sys, torch
from hidden_kernels import common as C
from hidden_kernels import blockhaar_b as mod
from hidden_kernels.bench import errors, TOL, TOL_TOKEN

MS = [1, 2, 3, 4, 5, 6, 8, 16, 37, 64, 100, 127, 128, 200, 255, 256, 300, 2048]
fails = []

def chk(tag, h8, gu, st, s):
    ref = C.reference(gu, st["U"], st["V"])
    out = h8.float() * s
    if not torch.isfinite(out).all():
        fails.append(f"{tag}: non-finite"); return float("inf"), float("inf")
    e, et = errors(out, ref)
    if not (e < TOL and et < TOL_TOKEN): fails.append(f"{tag}: err {e:.4f}/{et:.4f}")
    return e, et

def fresh(M, n, seed):
    g = torch.Generator(device=C.DEV).manual_seed(seed)
    scale = float(torch.empty(1).uniform_(0.25, 4.0, generator=torch.Generator().manual_seed(seed)))
    return (torch.randn(M, 2 * n, device=C.DEV, dtype=torch.bfloat16, generator=g) * scale).to(torch.bfloat16)

for variant in mod.VARIANTS:
    for key in ("8B", "32B"):
        n = C.MODELS[key]["n"]
        st = mod.setup(key, variant)
        worst = 0.0
        for M in MS:
            gu = torch.empty(M, 2 * n, device=C.DEV, dtype=torch.bfloat16)
            h8 = torch.empty(M, n, device=C.DEV, dtype=C.F8)
            s = torch.empty(1, device=C.DEV, dtype=torch.float32)
            # eager, fresh inputs each call, same buffers (NaN prefill each time)
            for i in range(3):
                gu.copy_(fresh(M, n, 7 * M + i)); s.copy_(C.static_scale(C.reference(gu, st["U"], st["V"])))
                h8.view(torch.uint8).fill_(0x7F)
                mod.run(st, gu, h8, s); torch.cuda.synchronize()
                e, _ = chk(f"{variant} {key} M={M} eager#{i}", h8, gu, st, s); worst = max(worst, e)
            # repeated calls on identical input: identical output
            first = h8.clone()
            for _ in range(3):
                h8.view(torch.uint8).fill_(0x7F); mod.run(st, gu, h8, s)
            torch.cuda.synchronize()
            if not torch.equal(first.view(torch.uint8), h8.view(torch.uint8)):
                d = (first.view(torch.uint8) != h8.view(torch.uint8)).sum().item()
                fails.append(f"{variant} {key} M={M}: repeated call differs in {d} bytes")
            # CUDA graph: capture (3 warm-up calls already done), replay with new inputs in the static buffers
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                mod.run(st, gu, h8, s)
            for i in range(3):
                gu.copy_(fresh(M, n, 9000 + 7 * M + i)); s.copy_(C.static_scale(C.reference(gu, st["U"], st["V"])))
                h8.view(torch.uint8).fill_(0x7F)
                g.replay(); torch.cuda.synchronize()
                e, _ = chk(f"{variant} {key} M={M} graph#{i}", h8, gu, st, s); worst = max(worst, e)
                eager = torch.empty_like(h8); mod.run(st, gu, eager, s); torch.cuda.synchronize()
                if not torch.equal(eager.view(torch.uint8), h8.view(torch.uint8)):
                    fails.append(f"{variant} {key} M={M}: graph replay != eager ({(eager.view(torch.uint8) != h8.view(torch.uint8)).sum().item()} bytes)")
            del g, gu, h8, s; torch.cuda.empty_cache()
        # interleaved M (caches per M), one graph containing several Ms
        bufs = []
        for M in (1, 5, 64, 300, 2):
            gu = fresh(M, n, 555 + M); h8 = torch.empty(M, n, device=C.DEV, dtype=C.F8)
            s = C.static_scale(C.reference(gu, st["U"], st["V"])).contiguous()
            bufs.append((M, gu, h8, s))
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for M, gu, h8, s in bufs: mod.run(st, gu, h8, s)
        for M, gu, h8, s in bufs:
            gu.copy_(fresh(M, n, 777 + M)); s.copy_(C.static_scale(C.reference(gu, st["U"], st["V"]))); h8.view(torch.uint8).fill_(0x7F)
        g.replay(); torch.cuda.synchronize()
        for M, gu, h8, s in bufs: chk(f"{variant} {key} multiM-graph M={M}", h8, gu, st, s)
        del g, bufs
        # host-side checks reject bad inputs (Python raise before any launch)
        M = 4
        gu = fresh(M, n, 1); h8 = torch.empty(M, n, device=C.DEV, dtype=C.F8); s = torch.ones(1, device=C.DEV)
        bad = {
            "gu fp16": (gu.half(), h8, s),
            "gu noncontig": (torch.empty(M, 4 * n, device=C.DEV, dtype=torch.bfloat16)[:, ::2], h8, s),
            "gu misaligned": (torch.empty(M * 2 * n + 1, device=C.DEV, dtype=torch.bfloat16)[1:].view(M, 2 * n), h8, s),
            "h8 wrong n": (gu, torch.empty(M, n - 16, device=C.DEV, dtype=C.F8), s),
            "M mismatch": (gu, torch.empty(M + 1, n, device=C.DEV, dtype=C.F8), s),
            "M=0": (gu[:0], h8[:0], s),
            "cpu s": (gu, h8, s.cpu()),
        }
        for name, args in bad.items():
            try:
                mod.run(st, *args); torch.cuda.synchronize(); fails.append(f"{variant} {key}: host check missed '{name}'")
            except (TypeError, ValueError):
                pass
        tf = mod.timeout_flags(reset=True)
        if any(tf.values()): fails.append(f"{variant} {key}: timeout flags {tf}")
        print(f"{variant} {key}: worst rel err {worst:.4f}, flags {tf}", flush=True)
        del st; torch.cuda.empty_cache()

print("\n".join(fails) if fails else "ROBUST: ALL PASS")
sys.exit(1 if fails else 0)

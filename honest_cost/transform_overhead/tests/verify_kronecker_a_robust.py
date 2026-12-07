# Independent robustness check of kronecker_a (variant kron) with VALID inputs only (no fault-provoking tests):
# fresh random inputs at several scales, repeated calls, determinism, mixed-M order (split / r4 / r5 / k8 / g3 switches),
# side stream, CUDA-graph replay with new inputs and scale; checks err flags and ring counters after each phase.
import torch
from hidden_kernels import common as C, bench as BN, kronecker_a as A

TOL, TOLT = BN.TOL, BN.TOL_TOKEN
fails = []


def nan_h8(M, n):
    h8 = torch.empty(M, n, device=C.DEV, dtype=C.F8); h8.view(torch.uint8).fill_(0x7F); return h8


def chk(tag, h8, s, ref):
    out = h8.float() * s
    if not torch.isfinite(out).all():
        fails.append(f"{tag}: non-finite"); print(f"  FAIL {tag}: non-finite", flush=True); return None
    e, et = BN.errors(out, ref)
    if not (e < TOL and et < TOLT):
        fails.append(f"{tag}: {e:.4f}/{et:.4f}"); print(f"  FAIL {tag}: {e:.4f}/{et:.4f}", flush=True)
    return e, et


def state_ok(st, tag):
    for mx, sub in st["disp"]:
        for k in ("err", "cnt"):
            if k in sub:
                t = sub[k]
                if int(t.abs().sum().item()) != 0:
                    fails.append(f"{tag}: {sub['impl_name']} {k} nonzero ({t.nonzero().numel()} entries, err={int(sub['err'][0])})")
                    print(f"  FAIL {tag}: {sub['impl_name']} {k} nonzero", flush=True)


def rand_gu(M, n, seed, scale):
    g = torch.Generator(device=C.DEV).manual_seed(seed)
    return (torch.randn(M, 2 * n, device=C.DEV, generator=g) * scale).to(torch.bfloat16)


for key in ("8B", "32B"):
    n = C.MODELS[key]["n"]; st = A.setup(key, "kron")
    print(f"{key}: dispatch {[(mx, s['impl_name']) for mx, s in st['disp']]}", flush=True)
    worst, nondet = 0.0, []
    Ms = [1, 2, 7, 14, 15, 16, 64, 128, 129, 255, 513, 2049] + ([8192] if key == "32B" else [4096])
    for M in Ms:
        for i, scale in enumerate((1.0, 0.02, 40.0)):
            gu = rand_gu(M, n, 7000 + 31 * M + i, scale); ref = C.reference(gu, st["U"], st["V"]); s = C.static_scale(ref)
            h8 = nan_h8(M, n); A.run(st, gu, h8, s); torch.cuda.synchronize()
            r = chk(f"{key} M={M} scale={scale}", h8, s, ref)
            if r: worst = max(worst, r[0])
            if i == 0:
                for rep in range(3):   # repeated calls on the same inputs into fresh NaN buffers
                    h8b = nan_h8(M, n); A.run(st, gu, h8b, s); torch.cuda.synchronize()
                    if not torch.equal(h8.view(torch.uint8), h8b.view(torch.uint8)): nondet.append(M); break
            del gu, ref, h8
        torch.cuda.empty_cache()
    state_ok(st, f"{key} after sweep")
    # mixed M order on the same state, and a side stream
    for M in (5, 300, 5, 20, 3000, 1, 129, 14, 300):
        gu = rand_gu(M, n, 9100 + M, 1.0); ref = C.reference(gu, st["U"], st["V"]); s = C.static_scale(ref)
        h8 = nan_h8(M, n); side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side): A.run(st, gu, h8, s)
        torch.cuda.synchronize(); chk(f"{key} mixed/side M={M}", h8, s, ref)
    state_ok(st, f"{key} after mixed")
    # back-to-back calls without sync on different buffers (stream-ordered reuse of rings / counters)
    bufs = []
    for j, M in enumerate((300, 8, 64, 1000, 1, 2049)):
        gu = rand_gu(M, n, 9500 + j, 1.0); ref = C.reference(gu, st["U"], st["V"]); s = C.static_scale(ref)
        bufs.append((M, gu, ref, s, nan_h8(M, n)))
    for M, gu, ref, s, h8 in bufs: A.run(st, gu, h8, s)
    torch.cuda.synchronize()
    for M, gu, ref, s, h8 in bufs: chk(f"{key} b2b M={M}", h8, s, ref)
    del bufs; torch.cuda.empty_cache(); state_ok(st, f"{key} after b2b")
    # CUDA graph: capture on static buffers, replay with new inputs and new s
    for M, warm in ((1, True), (10, True), (64, True), (300, True), (2048, True), (77, False), (5, False)):
        gu = torch.zeros(M, 2 * n, device=C.DEV, dtype=torch.bfloat16); h8 = nan_h8(M, n)
        s = torch.ones(1, device=C.DEV, dtype=torch.float32)
        if warm: A.run(st, gu, h8, s)
        torch.cuda.synchronize(); g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(3): A.run(st, gu, h8, s)
        for r in range(3):
            new = rand_gu(M, n, 9900 + 7 * M + r, (1.0, 0.1, 10.0)[r]); ref = C.reference(new, st["U"], st["V"])
            gu.copy_(new); s.copy_(C.static_scale(ref)); h8.view(torch.uint8).fill_(0x7F)
            g.replay(); torch.cuda.synchronize()
            chk(f"{key} graph M={M} warm={warm} replay={r}", h8, s, ref)
        gu.zero_(); h8.view(torch.uint8).fill_(0x7F); g.replay(); torch.cuda.synchronize()
        if not (h8.float() == 0).all(): fails.append(f"{key} graph M={M}: zero input not zero"); print("  FAIL zero", flush=True)
        del g, gu, h8; torch.cuda.empty_cache()
    state_ok(st, f"{key} after graphs")
    print(f"{key}: worst err {worst:.4f}, nondeterministic at M={nondet}", flush=True)
    del st; torch.cuda.empty_cache()

print("ROBUST FAILS:", fails if fails else "none", flush=True)
print("ROBUST PASS" if not fails else "ROBUST FAIL", flush=True)

# Independent robustness check of hadamard_b with VALID inputs only (no fault-provoking tests): fresh random inputs at
# several scales across every dispatch boundary (cluster sizes 16/8/4/2, persistent), repeat determinism, mixed-M order,
# side stream, CUDA-graph replay with new inputs and new s, capture at an unseen M, token independence, device error flag.
# Run from honest_cost/transform_overhead/ (PYTHONPATH=<repo root>).
import torch
from hidden_kernels import common as C, bench as BN, hadamard_b as B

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

def rand_gu(M, n, seed, scale):
    g = torch.Generator(device=C.DEV).manual_seed(seed)
    return (torch.randn(M, 2 * n, device=C.DEV, generator=g) * scale).to(torch.bfloat16)

def errflag(st, tag):
    v = int(st["ext"].hb_err(True))
    if v: fails.append(f"{tag}: g_hb_err={v}"); print(f"  FAIL {tag}: device error flag {v}", flush=True)

for key in ("8B", "32B"):
    n = C.MODELS[key]["n"]; st = B.setup(key, "tc"); errflag(st, f"{key} init")
    worst, nondet = 0.0, []
    Ms = [1, 2, 8, 9, 16, 17, 33, 34, 66, 67, 131, 132, 133, 256, 263, 1000, 2049] + ([8192] if key == "8B" else [4100])
    for M in Ms:
        for i, scale in enumerate((1.0, 0.02, 40.0)):
            gu = rand_gu(M, n, 7000 + 31 * M + i, scale); ref = C.reference(gu, st["U"], st["V"]); s = C.static_scale(ref)
            h8 = nan_h8(M, n); B.run(st, gu, h8, s); torch.cuda.synchronize()
            r = chk(f"{key} M={M} cs={B.cluster_size(M, st['model'])} scale={scale}", h8, s, ref)
            if r: worst = max(worst, r[0])
            if i == 0:
                h8b = nan_h8(M, n); B.run(st, gu, h8b, s); torch.cuda.synchronize()
                if not torch.equal(h8.view(torch.uint8), h8b.view(torch.uint8)): nondet.append(M)
            del gu, ref, h8
        torch.cuda.empty_cache()
    errflag(st, f"{key} sweep")
    # token independence: one token with data, the others zero -> zero rows exactly zero, data row matches its own ref
    for M in (5, 40, 200):
        gu = torch.zeros(M, 2 * n, device=C.DEV, dtype=torch.bfloat16); gu[M // 2] = rand_gu(1, n, 4242 + M, 1.0)[0]
        ref = C.reference(gu, st["U"], st["V"]); s = C.static_scale(ref); h8 = nan_h8(M, n); B.run(st, gu, h8, s)
        torch.cuda.synchronize(); out = h8.float()
        rows = [i for i in range(M) if i != M // 2]
        if not (torch.isfinite(out).all() and (out[rows] == 0).all()):
            fails.append(f"{key} independence M={M}"); print(f"  FAIL {key} independence M={M}", flush=True)
        e, _ = BN.errors(out[M // 2:M // 2 + 1] * s, ref[M // 2:M // 2 + 1])
        if e >= TOL: fails.append(f"{key} independence row M={M}: {e:.4f}")
    # mixed M order (dispatch switches on the same state) and a side stream
    for M in (5, 300, 12, 3000, 1, 70, 300, 20):
        gu = rand_gu(M, n, 9100 + M, 1.0); ref = C.reference(gu, st["U"], st["V"]); s = C.static_scale(ref)
        h8 = nan_h8(M, n); side = torch.cuda.Stream(); side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side): B.run(st, gu, h8, s)
        torch.cuda.synchronize(); chk(f"{key} mixed/side M={M}", h8, s, ref)
    # CUDA graph: capture on static buffers, replay with new inputs and new s
    for M, warm in ((1, True), (16, True), (64, True), (300, True), (2048, True), (45, False), (777, False)):
        gu = torch.zeros(M, 2 * n, device=C.DEV, dtype=torch.bfloat16); h8 = nan_h8(M, n)
        s = torch.ones(1, device=C.DEV, dtype=torch.float32)
        if warm: B.run(st, gu, h8, s)
        torch.cuda.synchronize(); g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(3): B.run(st, gu, h8, s)
        for r in range(3):
            new = rand_gu(M, n, 9900 + 7 * M + r, (1.0, 0.1, 10.0)[r]); ref = C.reference(new, st["U"], st["V"])
            gu.copy_(new); s.copy_(C.static_scale(ref)); h8.view(torch.uint8).fill_(0x7F)
            g.replay(); torch.cuda.synchronize()
            chk(f"{key} graph M={M} warm={warm} replay={r}", h8, s, ref)
        gu.zero_(); h8.view(torch.uint8).fill_(0x7F); g.replay(); torch.cuda.synchronize()
        if not (h8.float() == 0).all(): fails.append(f"{key} graph M={M}: zero input not zero"); print("  FAIL zero", flush=True)
        del g, gu, h8; torch.cuda.empty_cache()
    # many back-to-back calls with changing inputs (stale state across calls)
    M = 16; outs = []
    gus = [rand_gu(M, n, 31337 + k, 1.0) for k in range(50)]
    refs = [C.reference(x, st["U"], st["V"]) for x in gus]; ss = [C.static_scale(r) for r in refs]
    h8s = [nan_h8(M, n) for _ in range(50)]
    for k in range(50): B.run(st, gus[k], h8s[k], ss[k])
    torch.cuda.synchronize()
    for k in range(50): chk(f"{key} b2b k={k}", h8s[k], ss[k], refs[k])
    errflag(st, f"{key} end")
    print(f"{key}: worst err {worst:.4f}, nondeterministic at M={nondet}", flush=True)
    del st; torch.cuda.empty_cache()

print("ROBUST FAILS:", fails if fails else "none", flush=True)
print("ROBUST PASS" if not fails else "ROBUST FAIL", flush=True)

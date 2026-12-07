"""Verifier stress test for bfp8_fused (independent review, 2026-11-04). VALID inputs only. Run from honest_cost/transform_overhead/ (PYTHONPATH=<repo root>):
  python -m tests.verify_bfp8_fused_stress
Parts:
  A  weights with widely varying 128 x 128 block scales and activations with varying per-token / per-group magnitudes
     (the bench's randn data has near-uniform scales, so a wrong scale index could pass there); many M values in random
     order, fresh random inputs every call, NaN-filled outputs, several valid scale layouts (ld = ld_for(M), ld > M odd,
     hs as a view with a storage offset, xs with ld not a multiple of 4 -> the module's staging path).
  B  repeat: many calls at M = 1, 16, 64 with fresh inputs, each checked.
  C  back-to-back calls without a sync (different outputs, same per-M scratch), all checked afterwards.
  D  CUDA graph: capture once, change the input contents, replay, check (no caching across calls).
  E  setup() on a new weight tensor that reuses a freed tensor's address (the module's _WP cache is keyed by data_ptr).
"""
import random, sys, time
import torch
from hidden_kernels import common as C
from hidden_kernels import common_bfp8 as B
from hidden_kernels import bfp8_fused as Fm

torch.backends.cuda.matmul.allow_tf32 = False
d, n = C.MODELS["32B"]["d"], C.MODELS["32B"]["n"]
FAILS = []


def varied_weights(seed, spread=1.5):
    g = torch.Generator(device=C.DEV).manual_seed(seed)
    W = torch.randn((2 * n, d), generator=g, device=C.DEV, dtype=torch.float32) / d ** 0.5
    f = 10 ** ((torch.rand((2 * n // 128, d // 128), generator=g, device=C.DEV) * 2 - 1) * spread)
    W = (W.reshape(2 * n // 128, 128, d // 128, 128) * f[:, None, :, None]).reshape(2 * n, d)
    W8, Ws = B.quant_weight_blocks(W)
    return W8, Ws


def make_x(M, gen, ld_kind):
    x = torch.randn((M, d), generator=gen, device=C.DEV, dtype=torch.float32)
    tf = 10 ** (torch.rand((M, 1), generator=gen, device=C.DEV) * 2 - 1)
    gf = 10 ** (torch.rand((M, d // 128), generator=gen, device=C.DEV) * 2 - 1)
    x = (x.reshape(M, d // 128, 128) * (tf[:, :, None] * gf[:, :, None])).reshape(M, d)
    q, s = B.quant_groups(x)
    G = d // 128
    if ld_kind == "std":
        xs = B.empty_hs(M, d, fill_nan=False)
    elif ld_kind == "big4":       # ld > M, multiple of 4, aligned base: direct TMA path
        ld = B.ld_for(M) + 8
        xs = torch.empty(G * ld, device=C.DEV, dtype=torch.float32).as_strided((M, G), (1, ld))
    else:                         # ld = M + 1 (not a multiple of 4 unless M % 4 == 3): staging path when ld % 4
        ld = M + 1
        xs = torch.empty(G * ld, device=C.DEV, dtype=torch.float32).as_strided((M, G), (1, ld))
    xs.copy_(s)
    return q, xs


def make_out(M, hs_kind):
    h8 = B.empty_h8(M, n)
    G = n // 128
    if hs_kind == "std":
        hs = B.empty_hs(M, n)
    elif hs_kind == "odd":        # ld = M + 3 (any ld >= M is legal)
        ld = M + 3
        hs = torch.full((G * ld,), float("nan"), device=C.DEV, dtype=torch.float32).as_strided((M, G), (1, ld))
    else:                         # a view with a storage offset of 5 floats, ld = ld_for(M) + 4
        ld = B.ld_for(M) + 4
        buf = torch.full((G * ld + 16,), float("nan"), device=C.DEV, dtype=torch.float32)
        hs = buf.as_strided((M, G), (1, ld), 5)
    return h8, hs


def check(tag, st, x8, xs, h8, hs, Wfp32):
    gu = B.dequant(x8, xs) @ Wfp32.T
    ref = B.reference(gu, st["U"], st["V"])
    e, et, es = B.errors(h8, hs, ref)
    flag = Fm.error_flag(st)
    ok = e < B.TOL and et < B.TOL_TOKEN and es < B.TOL_SCALE and not flag
    if not ok:
        FAILS.append(f"{tag}: err={e:.5f}/{et:.5f} scale={es:.5f} flag={flag}")
        print(f"FAIL {tag}: err={e:.5f}/{et:.5f} scale={es:.5f} flag={flag}", flush=True)
    return ok, e, et, es


def main():
    t_start = time.time()
    rng = random.Random(4242)
    gen = torch.Generator(device=C.DEV).manual_seed(777)
    W8, Ws = varied_weights(99)
    Wfp32 = B.dequant_weight_blocks(W8, Ws)
    print(f"weight block scales: min {Ws.min().item():.3e} max {Ws.max().item():.3e}", flush=True)
    Ms_A = [1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 23, 31, 32, 33, 40, 48, 63, 64, 65, 80, 97, 100, 127, 128, 130, 150, 192,
            200, 255, 256]
    only_e = "--only-e" in sys.argv
    for v in ([] if only_e else Fm.VARIANTS):
        Fm._WP.clear()                                 # test-side: isolate from part E's address-reuse effect
        st = Fm.setup("32B", v, W8, Ws)
        # ---- A ----
        order = Ms_A[:]; rng.shuffle(order)
        worst = (0, 0, 0)
        nA = 0
        for i, M in enumerate(order):
            ldk = ["std", "big4", "odd1"][i % 3]; hsk = ["std", "odd", "view"][(i // 3) % 3]
            x8, xs = make_x(M, gen, ldk)
            h8, hs = make_out(M, hsk)
            Fm.run(st, x8, xs, h8, hs); torch.cuda.synchronize()
            ok, e, et, es = check(f"A {v} M={M} xs={ldk} hs={hsk}", st, x8, xs, h8, hs, Wfp32)
            worst = tuple(max(a, b) for a, b in zip(worst, (e, et, es))); nA += 1
        print(f"A {v}: {nA} calls, worst err {worst[0]:.5f} token {worst[1]:.5f} scale {worst[2]:.5f}", flush=True)
        # ---- B ----
        worst = (0, 0, 0); nB = 0
        for rep in range(40):
            for M in (1, 16, 64):
                x8, xs = make_x(M, gen, "std"); h8, hs = make_out(M, "std")
                Fm.run(st, x8, xs, h8, hs); torch.cuda.synchronize()
                ok, e, et, es = check(f"B {v} M={M} rep={rep}", st, x8, xs, h8, hs, Wfp32)
                worst = tuple(max(a, b) for a, b in zip(worst, (e, et, es))); nB += 1
        print(f"B {v}: {nB} calls, worst err {worst[0]:.5f} token {worst[1]:.5f} scale {worst[2]:.5f}", flush=True)
        # ---- C: back-to-back, no sync ----
        nC = 0
        for M in (1, 8, 16, 64, 129):
            calls = []
            for k in range(12):
                x8, xs = make_x(M, gen, "std"); h8, hs = make_out(M, "std")
                calls.append((x8, xs, h8, hs))
            for (x8, xs, h8, hs) in calls: Fm.run(st, x8, xs, h8, hs)
            torch.cuda.synchronize()
            for k, (x8, xs, h8, hs) in enumerate(calls):
                check(f"C {v} M={M} call={k}", st, x8, xs, h8, hs, Wfp32); nC += 1
        print(f"C {v}: {nC} back-to-back calls checked", flush=True)
        # ---- D: CUDA graph, inputs changed between replays ----
        nD = 0
        for M in (1, 16, 64):
            x8, xs = make_x(M, gen, "std"); h8, hs = make_out(M, "std")
            Fm.run(st, x8, xs, h8, hs); torch.cuda.synchronize()   # per-M buffers outside capture (as the bench)
            s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
            gph = torch.cuda.CUDAGraph()
            with torch.cuda.stream(s):
                with torch.cuda.graph(gph, stream=s):
                    Fm.run(st, x8, xs, h8, hs)
            torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
            for rep in range(6):
                x8n, xsn = make_x(M, gen, "std")
                x8.copy_(x8n); xs.copy_(xsn)
                h8.view(torch.uint8).fill_(0x7F); hs.fill_(float("nan"))
                gph.replay(); torch.cuda.synchronize()
                check(f"D {v} M={M} replay={rep}", st, x8, xs, h8, hs, Wfp32); nD += 1
            del gph
        print(f"D {v}: {nD} graph replays checked", flush=True)
        del st; torch.cuda.empty_cache()
    # ---- E: address reuse of the weight tensor (setup's _WP cache keyed by data_ptr) ----
    Fm._WP.clear()
    del Wfp32
    W8a, Wsa = varied_weights(1234)
    W8src, Wsb = varied_weights(5678)                  # the new weights, prepared while W8a is alive
    pa = W8a.data_ptr()
    st = Fm.setup("32B", "id", W8a, Wsa)
    del st, W8a; torch.cuda.synchronize()
    W8b = torch.empty_like(W8src)                      # same size as the freed W8a: the allocator reuses its block
    W8b.copy_(W8src); del W8src
    pb = W8b.data_ptr()
    print(f"E: first W8 at {pa:#x}, second W8 at {pb:#x} (same address: {pa == pb})", flush=True)
    st = Fm.setup("32B", "id", W8b, Wsb)
    Wfb = B.dequant_weight_blocks(W8b, Wsb)
    for M in (1, 16, 64):
        x8, xs = make_x(M, gen, "std"); h8, hs = make_out(M, "std")
        Fm.run(st, x8, xs, h8, hs); torch.cuda.synchronize()
        ok, e, et, es = check(f"E id M={M} (new weights at {'the same' if pa == pb else 'a different'} address)",
                              st, x8, xs, h8, hs, Wfb)
        print(f"E id M={M}: err={e:.5f}/{et:.5f} scale={es:.5f} {'PASS' if ok else 'FAIL'}", flush=True)
    # control: the same new weights after clearing the cache (test-side) must pass
    Fm._WP.clear(); del st
    st = Fm.setup("32B", "id", W8b, Wsb)
    for M in (1, 16, 64):
        x8, xs = make_x(M, gen, "std"); h8, hs = make_out(M, "std")
        Fm.run(st, x8, xs, h8, hs); torch.cuda.synchronize()
        ok, e, et, es = check(f"E-control id M={M} (cache cleared)", st, x8, xs, h8, hs, Wfb)
        print(f"E-control id M={M}: err={e:.5f}/{et:.5f} scale={es:.5f} {'PASS' if ok else 'FAIL'}", flush=True)
    print(f"elapsed {time.time() - t_start:.0f} s", flush=True)
    print(f"FAILURES: {len(FAILS)}", flush=True)
    for f in FAILS[:40]: print("  " + f, flush=True)
    print("STRESS DONE " + ("ALL PASS" if not FAILS else "SOME FAILED"), flush=True)


if __name__ == "__main__":
    main()

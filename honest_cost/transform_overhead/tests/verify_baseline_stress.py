# Reviewer's stress test for hidden_kernels/baseline.py (independent of the builder's baseline_test.py). Every call gets
# fresh random inputs; outputs are compared byte by byte with the exact FP32 reference quantised to e4m3
# (fp8(clamp(silu(g) * u / s, +-448))) plus bench.py's relative error. Covers: many M per model and variant (tails and
# the dispatch boundaries at M*n = 2.5M / 10M / 30M), guard rows around the output (out-of-bounds writes), unwritten
# elements (NaN prefill), a second call on the same output buffer with a new input and a saturating scale (no caching),
# CUDA-graph replay with new inputs and a new scale written into the captured buffers, determinism over many repeated
# and alternating calls, a side stream, M*n > 2^31 elements, special values on both code paths, misaligned pointers.
# Run from honest_cost/transform_overhead/ (PYTHONPATH=<repo root>):
#   python -m tests.verify_baseline_stress
import subprocess, sys, time
import torch
import torch.nn.functional as Fn
from hidden_kernels import common as C
from hidden_kernels import baseline as BL

F8, DEV, BF = C.F8, C.DEV, torch.bfloat16
SENT = 0x5A
OK = True

def note(ok, msg):
    global OK
    OK &= bool(ok)
    print(("   ok   " if ok else "   FAIL ") + msg, flush=True)

def make_input(M, n, seed, scale=1.0, outliers=True):
    g = torch.Generator(device=DEV).manual_seed(seed)
    gu = torch.randn(M, 2 * n, device=DEV, dtype=BF, generator=g)
    if scale != 1.0: gu.mul_(scale)
    if outliers:                                    # a few large activations, as real MLPs have
        k = min(256, M * 2 * n)
        idx = torch.randint(0, M * 2 * n, (k,), device=DEV, generator=g)
        gu.view(-1)[idx] = (torch.randn(k, device=DEV, generator=g) * 40 * scale).to(BF)
    return gu

def scale_of(gu, chunk=2048):
    n = gu.shape[1] // 2; amax = torch.zeros((), device=DEV)
    for r0 in range(0, gu.shape[0], chunk):
        y = Fn.silu(gu[r0:r0 + chunk, :n].float()) * gu[r0:r0 + chunk, n:].float()
        amax = torch.maximum(amax, y.abs().amax())
    return (amax / 448).clamp(min=1e-12).reshape(1)

def ref_f8(gu, s, r0, r1):
    n = gu.shape[1] // 2
    return (Fn.silu(gu[r0:r1, :n].float()) * gu[r0:r1, n:].float() / s).clamp(-448, 448).to(F8)

def compare(out, gu, s, chunk=2048, relerr=True):
    # byte classes vs the quantised exact reference: equal, adjacent e4m3 code (rounding flip), +0/-0, other (bad)
    M, n = out.shape
    eq = adj = sz = bad = 0; ex = []; num = den = 0.0; worst = 0.0
    for r0 in range(0, M, chunk):
        r1 = min(M, r0 + chunk)
        ref = ref_f8(gu, s, r0, r1); o8 = out[r0:r1]
        o, r = o8.view(torch.uint8).int(), ref.view(torch.uint8).int()
        on, rn = torch.isnan(o8.float()), torch.isnan(ref.float())
        same = (o == r) | (on & rn)
        szero = ((o | r) == 0x80) & (o != r)
        a = ((o - r).abs() == 1) & (((o ^ r) & 0x80) == 0) & ~on & ~rn
        b = ~(same | szero | a)
        eq += int(same.sum()); adj += int(a.sum()); sz += int(szero.sum()); bad += int(b.sum())
        if len(ex) < 5 and bool(b.any()):
            for i, j in b.nonzero()[:5].tolist():
                ex.append((r0 + i, j, gu[r0 + i, j].item(), gu[r0 + i, n + j].item(), o8[i, j].float().item(),
                           ref[i, j].float().item()))
        if relerr:
            y = Fn.silu(gu[r0:r1, :n].float()) * gu[r0:r1, n:].float(); d = o8.float() * s - y
            num += float((d * d).sum()); den += float((y * y).sum())
            worst = max(worst, (d.norm(dim=1) / y.norm(dim=1).clamp(min=1e-30)).max().item())
    err = (num / den) ** 0.5 if den > 0 else float("nan")
    return dict(eq=eq, adj=adj, sz=sz, bad=bad, ex=ex, err=err, worst=worst, total=M * n)

def fmt(r):
    s = f"equal {r['eq']}, adjacent {r['adj']}, +-0 {r['sz']}, BAD {r['bad']} of {r['total']}"
    if r["err"] == r["err"]: s += f"; rel err {r['err']:.4f} / worst token {r['worst']:.4f}"
    if r["ex"]: s += f"; first bad (row, col, gate, up, out, ref): {r['ex'][:3]}"
    return s

def guarded(M, n):
    hb = torch.full((M + 2, n), SENT, device=DEV, dtype=torch.uint8)
    h8 = hb[1:M + 1].view(F8); h8.view(torch.uint8).fill_(0x7F)
    return hb, h8

def guards_ok(hb):
    return bool((hb[0] == SENT).all()) and bool((hb[-1] == SENT).all())

MS = {"8B": [1, 2, 3, 5, 7, 8, 9, 15, 16, 17, 31, 33, 63, 64, 65, 100, 127, 128, 129, 200, 203, 204, 205, 255, 256, 257,
             300, 511, 513, 813, 814, 815, 1000, 1025, 2047, 2048, 2049, 2441, 2442, 3001, 4097, 8191, 8192, 8193, 12000],
      "32B": [1, 2, 3, 5, 7, 16, 17, 31, 64, 65, 96, 97, 98, 99, 128, 129, 255, 256, 257, 300, 390, 391, 392, 513, 1000,
              1024, 1171, 1172, 1173, 2047, 2048, 2049, 4097, 8192, 8193]}

def sweep():
    print("== 1. M sweep: fresh input per call, guard rows, NaN prefill; second call on the same buffer with a new input "
          "and a saturating scale (s / 20)", flush=True)
    for variant in BL.VARIANTS:
        for key in ("8B", "32B"):
            n = C.MODELS[key]["n"]; st = BL.setup(key, variant)
            tot = dict(adj=0, sz=0, bad=0, total=0); worst_err = 0.0; worst_tok = 0.0; fails = []
            for i, M in enumerate(MS[key]):
                scale = (1.0, 0.01, 30.0, 1e3)[i % 4]
                gu = make_input(M, n, seed=10_000 + 7 * M + i, scale=scale); s = scale_of(gu)
                hb, h8 = guarded(M, n)
                BL.run(st, gu, h8, s); torch.cuda.synchronize()
                r = compare(h8, gu, s); g1 = guards_ok(hb)
                gu2 = make_input(M, n, seed=20_000 + 7 * M + i, scale=1.0); s2 = scale_of(gu2) / 20
                BL.run(st, gu2, h8, s2); torch.cuda.synchronize()
                r2 = compare(h8, gu2, s2, relerr=False); g2 = guards_ok(hb)
                good = r["bad"] == 0 and r2["bad"] == 0 and g1 and g2 and r["err"] < 0.035 and r["worst"] < 0.06
                for rr in (r, r2):
                    for k in ("adj", "sz", "bad", "total"): tot[k] += rr[k]
                worst_err = max(worst_err, r["err"]); worst_tok = max(worst_tok, r["worst"])
                if not good: fails.append((M, fmt(r), fmt(r2), g1, g2))
                del gu, gu2, hb, h8
            torch.cuda.empty_cache()
            note(not fails, f"{variant} {key}: {len(MS[key])} M values ({MS[key][0]}..{MS[key][-1]}), configs "
                 f"{sorted({BL._config(M, n, st['l1na']) for M in MS[key]})}: adjacent flips {tot['adj']}, +-0 {tot['sz']}, "
                 f"BAD {tot['bad']} of {tot['total']} bytes; worst rel err {worst_err:.4f}, worst token {worst_tok:.4f}; "
                 f"guard rows intact: {not any(not f[3] or not f[4] for f in fails)}")
            for f in fails: print("      M", f[0], "|", f[1], "|", f[2], "| guards", f[3], f[4])

def graphs():
    print("== 2. CUDA graph: 3 calls captured; then new inputs and a new scale copied into the captured buffers, replay",
          flush=True)
    for variant in BL.VARIANTS:
        for key, M in (("8B", 1), ("8B", 17), ("8B", 256), ("8B", 2048), ("32B", 64), ("32B", 1000), ("32B", 8192)):
            n = C.MODELS[key]["n"]; st = BL.setup(key, variant)
            gu = make_input(M, n, seed=31); s = scale_of(gu).clone(); h8 = torch.empty(M, n, device=DEV, dtype=F8)
            for _ in range(3): BL.run(st, gu, h8, s)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for _ in range(3): BL.run(st, gu, h8, s)
            res = []
            for it, (sc, sm) in enumerate(((1.0, 1.0), (0.1, 1.0), (10.0, 0.3), (1.0, 2.0))):
                gu.copy_(make_input(M, n, seed=400 + it, scale=sc)); s.copy_(scale_of(gu) * sm)
                h8.view(torch.uint8).fill_(0x7F); g.replay(); torch.cuda.synchronize()
                res.append(compare(h8, gu, s, relerr=False))
            bad = sum(r["bad"] for r in res)
            note(bad == 0, f"graph {variant} {key} M={M}: 4 replays with new data/scale, BAD {bad}, adjacent "
                 f"{sum(r['adj'] for r in res)} of {sum(r['total'] for r in res)}" + ("" if bad == 0 else " " + fmt(res[0])))
            del g, gu, h8
            torch.cuda.empty_cache()

def determinism():
    print("== 3. Repeated / alternating calls (200 per case, no refill between calls): bytes must equal the first output "
          "for the same input", flush=True)
    for variant in BL.VARIANTS:
        for key, M in (("8B", 1), ("8B", 256), ("8B", 2048), ("8B", 8192), ("32B", 64), ("32B", 1000)):
            n = C.MODELS[key]["n"]; st = BL.setup(key, variant)
            ins = [make_input(M, n, seed=50 + j) for j in range(3)]; ss = [scale_of(x) for x in ins]
            exp = []
            for x, s in zip(ins, ss):
                h = torch.empty(M, n, device=DEV, dtype=F8); BL.run(st, x, h, s); exp.append(h)
            torch.cuda.synchronize()
            first_bad = sum(compare(e, x, s, relerr=False)["bad"] for e, x, s in zip(exp, ins, ss))
            h = torch.empty(M, n, device=DEV, dtype=F8); mism = 0
            order = torch.randint(0, 3, (200,), generator=torch.Generator().manual_seed(M)).tolist()
            for j in order:
                BL.run(st, ins[j], h, ss[j])
                mism += int(not torch.equal(h.view(torch.uint8), exp[j].view(torch.uint8)))
            torch.cuda.synchronize()
            note(mism == 0 and first_bad == 0, f"{variant} {key} M={M}: 200 calls in random order over 3 inputs, "
                 f"outputs differing from that input's first output: {mism}; BAD vs reference {first_bad}")
            del ins, exp, h
            torch.cuda.empty_cache()

def side_stream():
    print("== 4. Launch on a side stream while the default stream is busy", flush=True)
    st = BL.setup("8B", "v2"); n = 12288
    for M in (16, 4096):
        gu = make_input(M, n, seed=77); s = scale_of(gu); h8 = torch.full((M, n), 0x7F, device=DEV, dtype=torch.uint8).view(F8)
        big = torch.randn(4096, 4096, device=DEV); torch.cuda.synchronize()
        side = torch.cuda.Stream()
        _ = big @ big                                           # default stream busy
        with torch.cuda.stream(side):
            BL.run(st, gu, h8, s)
        side.synchronize(); torch.cuda.synchronize()
        r = compare(h8, gu, s)
        note(r["bad"] == 0, f"side stream 8B M={M}: {fmt(r)}")

def huge():
    print("== 5. M * n > 2^31 elements (64-bit addressing)", flush=True)
    for key, M in (("8B", 180_000), ("32B", 90_000)):
        n = C.MODELS[key]["n"]; st = BL.setup(key, "v2")
        t0 = time.time()
        gu = make_input(M, n, seed=99); s = scale_of(gu); hb, h8 = guarded(M, n)
        BL.run(st, gu, h8, s); torch.cuda.synchronize()
        r = compare(h8, gu, s, chunk=4096); g = guards_ok(hb)
        note(r["bad"] == 0 and g and r["err"] < 0.035, f"{key} M={M} (M*n = {M * n / 2**31:.2f} * 2^31, gu "
             f"{gu.numel() * 2 / 1e9:.1f} GB): {fmt(r)}; guards intact {g} ({time.time() - t0:.0f} s)")
        del gu, hb, h8; torch.cuda.empty_cache()

def special():
    print("== 6. Special values on every code path: all (gate, up) pairs of a value list, 5 scales", flush=True)
    vals = [0., -0., 1e-40, -1e-40, 1e-30, 1., -1., 3., -3., 20., -20., 44., -44., 80., -80., 88., -88., 90., -90., 100.,
            -100., 1e3, -1e3, 1e4, -1e4, 1e10, -1e10, 1e20, -1e20, 1e30, -1e30, 1e33, -1e33, 3e38, -3e38,
            float("inf"), float("-inf"), float("nan")]
    v = torch.tensor(vals, device=DEV); k = len(vals)
    g, u = v.repeat_interleave(k), v.repeat(k)
    for variant in BL.VARIANTS:
        for key, M in (("8B", 4), ("8B", 256), ("8B", 1000), ("32B", 4), ("32B", 128), ("32B", 1000)):
            n = C.MODELS[key]["n"]; st = BL.setup(key, variant); cfg = BL._config(M, n, st["l1na"])
            reps = -(-n // (k * k))
            gu = torch.empty(M, 2 * n, device=DEV, dtype=BF)
            gu[:, :n] = g.repeat(reps)[:n].to(BF); gu[:, n:] = u.repeat(reps)[:n].to(BF)
            for sv in (1.0, 1e-3, 37.5, 1e-12, 1e6):
                s = torch.full((1,), sv, device=DEV)
                h8 = torch.full((M, n), 0x7F, device=DEV, dtype=torch.uint8).view(F8)
                BL.run(st, gu, h8, s); torch.cuda.synchronize()
                ref = ref_f8(gu, s, 0, M)
                o, r = h8.view(torch.uint8).int(), ref.view(torch.uint8).int()
                on, rn = torch.isnan(h8.float()), torch.isnan(ref.float())
                diff = ~((o == r) | (on & rn) | ((((o - r).abs() == 1) & (((o ^ r) & 0x80) == 0)) & ~on & ~rn) |
                         (((o | r) == 0x80)))
                gg, uu = gu[:, :n].float(), gu[:, n:].float()
                moderate = torch.isfinite(gg) & torch.isfinite(uu) & (gg.abs() < 1e30) & (uu.abs() < 1e30)
                unexpected = diff & moderate
                nd, nu = int(diff[0, :k * k].sum()), int(unexpected.sum())
                msg = f"special {variant} {key} M={M} cfg={cfg} s={sv:g}: {nd} of {k * k} pairs differ (row 0), " \
                      f"differences with finite |inputs| < 1e30 (all rows): {nu}"
                if nd:
                    msg += "; e.g. " + ", ".join(f"(g={gg[0, i].item():.3g}, u={uu[0, i].item():.3g}: {h8[0, i].float().item()} vs "
                                                 f"{ref[0, i].float().item()})" for i in diff[0, :k * k].nonzero().flatten()[:4].tolist())
                note(nu == 0, msg)
                if nu:
                    for i, j in unexpected.nonzero()[:5].tolist():
                        print(f"      row {i} col {j}: g={gg[i, j].item():.4g} u={uu[i, j].item():.4g} out "
                              f"{h8[i, j].float().item()} ref {ref[i, j].float().item()}")

def misaligned_child(which, M, who="module"):
    # child process: misaligned (but contiguous) gu or h8 views; runs the module (or base_v0) and prints the outcome
    n = 12288; st = BL.setup("8B", "v2")
    base = make_input(M + 1, n, seed=5)
    gu = base.view(-1)[1:1 + M * 2 * n].view(M, 2 * n) if which == "gu" else base[:M]
    hbase = torch.full((M * n + 64,), 0x7F, device=DEV, dtype=torch.uint8)
    h8 = (hbase[1:1 + M * n] if which == "h" else hbase[:M * n]).view(F8).view(M, n)
    s = scale_of(gu.contiguous())
    print(f"child: {which} misaligned, M={M}, gu ptr % 16 = {gu.data_ptr() % 16}, h8 ptr % 16 = {h8.data_ptr() % 16}, "
          f"contiguous {gu.is_contiguous()} {h8.is_contiguous()}, cfg {BL._config(M, n, False)}, running {who}", flush=True)
    try:
        if who == "module": BL.run(st, gu, h8, s)
        else: C.baseline_v0(gu, h8, s)
        torch.cuda.synchronize()
        r = compare(h8, gu, s); print(f"child: {who} ran:", fmt(r), flush=True)
    except Exception as e:
        print(f"child: {who} raised:", type(e).__name__, str(e).splitlines()[0][:200], flush=True)

def misaligned():
    print("== 7. Misaligned (contiguous) views, each in its own process", flush=True)
    for who in ("module", "v0"):
        for which in ("gu", "h"):
            for M in (16, 2048):
                p = subprocess.run([sys.executable, "-m", "hidden_kernels.verify_baseline_stress", "child", which, str(M), who],
                                   capture_output=True, text=True, timeout=600)
                lines = [l for l in (p.stdout + p.stderr).splitlines() if l.startswith("child") or "Error" in l]
                print(f"   [{who}: {which} offset, M={M}] exit {p.returncode}: " + " || ".join(lines[-4:]), flush=True)

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "child":
        misaligned_child(sys.argv[2], int(sys.argv[3]), sys.argv[4] if len(sys.argv) > 4 else "module"); sys.exit(0)
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    t0 = time.time()
    only = sys.argv[1].split(",") if len(sys.argv) > 1 else None
    for f in (sweep, graphs, determinism, side_stream, special, huge, misaligned):
        if only and f.__name__ not in only: continue
        f(); print(f"   ({time.time() - t0:.0f} s)", flush=True)
    print("ALL STRESS TESTS PASSED" if OK else "SOME STRESS TESTS FAILED", flush=True)

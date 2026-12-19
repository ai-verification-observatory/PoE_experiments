# How large a diff must an attacker store who rebuilds the declared MXFP4 weights online? (The e of T_cheat in the PoE
# writeup, section 6.1.) Honest, offline: the BF16 master, norm gains folded and rotated (dense Haar, SEED0) in float64,
# stored as an FP32 rotated artifact, then MXFP4 by GPTQ (fp4a8's, the protocol's procedure) and by RTN. Attacker,
# online: the folded master rotated in low precision (VARIANTS: operand formats, FP32 sums), then RTN (GPTQ is offline
# only). Every scale and code that differs from the honest ones must be in storage. Per decoder linear: the share of
# differing scales and codes, and the entropy of the corrections given what the attacker knows at rebuild time (its
# own values before rounding), in bits per weight. Rows and histograms in results/.
# Usage (from the repository root, PYTHONPATH=.): python transforms/cheater_overhead/storage/diff_mxfp4.py <master repo>
import os, sys, time
import torch
from transformers import AutoTokenizer
from common.master_rotation import (SEED0, KL_CHUNKS, SEQ_LEN, FULL_BUDGET, FULL_TAG, DEVICE, HERE, JOB, short, free, log,
                             read_jsonl, load_master, prepare, haar_orthogonal, tiny_check, wikitext_chunks, cache_logits,
                             evaluate_multi, calibration_set, quantised_linears, bf16_gemm, fp8_gemm, fp8_act, F8_MAX)
from common.fp4a8 import q_e2m1, mxfp4, mxfp8, gptq_mxfp4, gptq_model, self_tests

MODELS = ("Qwen/Qwen3-1.7B", "Qwen/Qwen3-8B")
STUDY = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.environ.get("DIFF_OUT_DIR", f"{STUDY}/results")
# the KL of the same honest models (from BF16 rotated masters), from the quality study's rows
FP4A8_ROWS = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(STUDY))), "transforms", "quality_residual_rotation", "results",
                          "high_precision", "fp4a8", "rows")
VARIANTS = {   # the attacker's operand formats (weight, rotation), both quantised along the reduction dimension
    "fp32": ("fp32", "fp32"), "bf16": ("bf16", "bf16"), "fp8": ("fp8", "fp8"), "mxfp8": ("mxfp8", "mxfp8"),
    "mxfp4w_bf16": ("mxfp4", "bf16"), "mxfp4w_mxfp8": ("mxfp4", "mxfp8"), "mxfp4": ("mxfp4", "mxfp4")}
CAST = {"bf16": lambda x: x.bfloat16(),                   # MX values are exact in BF16: bf16_gemm then multiplies
        "mxfp8": lambda x: mxfp8(x.float()).bfloat16(),   # them exactly and sums in FP32, as Blackwell's block-scaled
        "mxfp4": lambda x: mxfp4(x.float()).bfloat16()}   # MMA does (up to the order and precision of its sums)
GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])   # E2M1 magnitudes: code index 0..7
TBINS, FBINS, DMAX, SMAX = 128, 32, 8, 4    # bins: position in an E2M1 interval, scale margin; clip of Δcode, Δscale
MLP = ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False

# ---------------- the attacker's rebuild ----------------
def fp8_block(W):
    # E4M3 with one scale per 128 x 128 tile (amax / 448), as block-FP8 weights (Qwen3-FP8, DeepSeek): codes, scales
    N, K = W.shape
    Wb = W.double().reshape(N // 128, 128, K // 128, 128)
    s = (Wb.abs().amax((1, 3)) / F8_MAX).clamp_min(1e-12)
    return (Wb / s[:, None, :, None]).float().to(torch.float8_e4m3fn).reshape(N, K), s.float()

@torch.no_grad()
def rebuild(variant, Wf, Rt, reader):
    # the attacker's rotated weight, FP32, in the declared orientation: W_f Q (readers) or Q^T W_f (writers), computed
    # as A B^T with the reduction dimension last in both operands (Rt = Q^T). fp8: per-(1 x 128) scales for A and
    # per-(128 x 128) scales for B on the FP8 tensor cores (fp8_gemm); the MX formats and BF16 on the BF16 tensor cores
    fw, fr = VARIANTS[variant]
    W = Wf if reader else Wf.T.contiguous()
    A, B, fa, fb = (W, Rt, fw, fr) if reader else (Rt, W, fr, fw)
    if variant == "fp32": return A.float() @ B.float().T
    if variant == "fp8": return fp8_gemm(*fp8_act(A), *fp8_block(B))
    return bf16_gemm(CAST[fa](A), CAST[fb](B))

# ---------------- corrections: histograms and entropy ----------------
def rtn_exponents(y):
    # the MX scale exponents of fp4a8.mx: floor(log2 amax) - 2 per 32 values along the last dimension
    return torch.floor(torch.log2(y.float().reshape(*y.shape[:-1], -1, 32).abs().amax(-1).clamp_min(2.0 ** -126))) - 2

def signed_codes(u, g, on_grid=False):
    # E2M1 code indices of values u (in units of their block scale), signed by the sign bit (-0 -> 0)
    i = torch.bucketize(u.abs(), g)
    if on_grid: assert torch.equal(g[i.clamp(max=7)], u.abs()), "declared values off the MXFP4 grid"
    return torch.where(torch.signbit(u), -i, i)

def cells(x):
    # the attacker's side information for a value x (in units of its block scale): its E2M1 interval k (g[k] <= |x| <
    # g[k + 1]; 7: saturated, [6, 8)) and the bin of its position in the interval, as one index k * TBINS + bin
    g = GRID.to(x.device); xa = x.abs()
    k = (torch.bucketize(xa, g, right=True) - 1).clamp(0, 7)
    lo, hi = g[k], torch.cat([g[1:], g.new_tensor([8.0])])[k]
    return k * TBINS + ((xa - lo) / (hi - lo) * TBINS).long().clamp(0, TBINS - 1)

@torch.no_grad()
def diff_hist(y, v, e):
    # the corrections from the attacker's rebuild y (FP32) to the declared MXFP4 values v with scale exponents e
    # (out, in / 32), as joint histograms with what the attacker knows at rebuild time:
    # S (scale margin bin, Δs): Δs = declared - attacker exponent; the margin is the fractional part of log2 amax
    # C (cell, Δc): Δc = declared - attacker code index after re-rounding with the declared scale, signed towards larger
    #   magnitude; cell = the attacker's E2M1 interval (7: saturated) x the bin of its position in the interval
    # Z (cell, sign differs): over the declared zeros, whether their stored sign differs from the attacker's
    g = GRID.to(y.device)
    yb = y.float().reshape(*e.shape, 32)
    la = torch.log2(yb.abs().amax(-1).clamp_min(2.0 ** -126))
    fbin = ((la - torch.floor(la)) * FBINS).long().clamp(0, FBINS - 1)
    ds = (e - (torch.floor(la) - 2)).clamp(-SMAX, SMAX).long() + SMAX
    S = torch.bincount((fbin * (2 * SMAX + 1) + ds).flatten(), minlength=FBINS * (2 * SMAX + 1)).reshape(FBINS, -1)
    scale = torch.exp2(e)[..., None]
    x, u = yb / scale, v.float().reshape(*e.shape, 32) / scale           # exact: powers of two
    ch, ca = signed_codes(u, g, on_grid=True), signed_codes(q_e2m1(x), g)
    cell = cells(x)
    dc = (torch.where(x < 0, -1, 1) * (ch - ca)).clamp(-DMAX, DMAX) + DMAX
    C = torch.bincount((cell * (2 * DMAX + 1) + dc).flatten(), minlength=8 * TBINS * (2 * DMAX + 1)).reshape(8 * TBINS, -1)
    z = ch == 0
    zm = (torch.signbit(u) != torch.signbit(x))[z].long()
    Z = torch.bincount(cell[z] * 2 + zm, minlength=8 * TBINS * 2).reshape(8 * TBINS, 2)
    return S, C, Z

def cond_entropy(H):
    # bits per sample of the symbols (last dimension) given the condition (first dimension): sum p(c, s) log2 1/p(s|c)
    H = H.double(); pc = H / H.sum(-1, keepdim=True).clamp_min(1)
    return -(H * torch.log2(pc.where(H > 0, torch.ones_like(pc)))).sum().item() / max(H.sum().item(), 1)

entropy = lambda H: cond_entropy(H.sum(0, keepdim=True))

def summary(S, C, Z):
    # shares of differing scales / codes / zero signs, entropies, and the diff's size in bits per weight: scales coded
    # per block (1/32 per weight) and codes per weight, given the attacker's side information (e_bits; e_bits_uncond:
    # without it); e_bits_signed_zero adds the sign of declared zeros (MXFP4 stores -0; a protocol could canonicalise it)
    nb, n, nz = S.sum().item(), C.sum().item(), Z.sum().item()
    hs, hsc, hc, hcc = entropy(S), cond_entropy(S), entropy(C), cond_entropy(C)
    hz = cond_entropy(Z) * nz / n
    return dict(weights=n, p_scale=1 - S[:, SMAX].sum().item() / nb, p_code=1 - C[:, DMAX].sum().item() / n,
                p_code_big=(C[:, :DMAX - 1].sum() + C[:, DMAX + 2:].sum()).item() / n,    # |Δc| > 1
                p_zero_sign=Z[:, 1].sum().item() / max(nz, 1), h_scale=hs, h_scale_cond=hsc, h_code=hc,
                h_code_cond=hcc, h_zero_sign=hz, e_bits=hsc * nb / n + hcc, e_bits_uncond=hs * nb / n + hc,
                e_bits_signed_zero=hsc * nb / n + hcc + hz)

def own_tests():
    # CPU, seconds: code indices on the grid, zero diff for an exact rebuild, conditioning helps, GPTQ's exponents
    g = torch.Generator().manual_seed(1)
    x = torch.randn(64, 256, generator=g) * torch.exp2(torch.randn(64, 1, generator=g) * 3)
    v, e = mxfp4(x), rtn_exponents(x)
    c = signed_codes(v.reshape(*e.shape, 32) / torch.exp2(e)[..., None], GRID, on_grid=True)
    assert torch.equal(GRID[c.abs()] * torch.exp2(e)[..., None], v.abs().reshape(c.shape)), "code indices"
    s = summary(*diff_hist(x, v, e))
    assert s["p_scale"] == s["p_code"] == s["p_zero_sign"] == 0 and s["e_bits_signed_zero"] == 0, s
    s = summary(*diff_hist(x * (1 + 1e-2 * torch.randn(x.shape, generator=g)), v, e))
    assert 0 < s["p_code"] < 0.1 and s["h_code_cond"] <= s["h_code"] + 1e-12 and s["h_scale_cond"] <= s["h_scale"] + 1e-12, s
    q, E = gptq_mxfp4(x, torch.eye(256, dtype=torch.float64), return_scales=True)
    assert torch.equal(q, v) and torch.equal(E, e), "GPTQ with an identity Hessian: RTN's values and exponents"
    print(f"own tests passed (1% noise: {s['p_code']:.3f} of codes differ, {s['e_bits']:.3f} bits per weight)", flush=True)

# ---------------- the run ----------------
def fp4a8_kl(master):
    # kl_a16 of fp4a8's rotated RTN and GPTQ rows (BF16 rotated master, otherwise the same procedures), for comparison
    rows = read_jsonl(f"{FP4A8_ROWS}/{short(master)}__rtn.jsonl") + read_jsonl(f"{FP4A8_ROWS}/{short(master)}__haar_gptq.jsonl")
    return {r["rotation"]: r["kl_a16"] for r in rows if r["rotation"] in ("haar_rtn", "haar_gptq_full")}

def module_of(name):
    return name.split(".", 3)[3]                                  # model.layers.<i>.<module>

def build(master):
    # the honest declared weights and the attacker's source: returns the master's decoder linears' names, the folded
    # FP32 master (attacker), the FP32 rotated artifact, the honest GPTQ values (BF16, exact) and scale exponents, Q, and
    # the GPTQ-quantised model with what evaluating it needs
    tok = AutoTokenizer.from_pretrained(master); chunks = wikitext_chunks(tok, SEQ_LEN)
    m = load_master(master); refs = {"master": cache_logits(m, chunks)}
    names, d = quantised_linears(m), m.config.hidden_size
    for p in m.parameters(): p.data = p.data.float()             # parameters only: the RoPE buffers stay as loaded
    prepare(m)                                                   # fold the norm gains (float64, stored FP32)
    folded = {n: m.get_submodule(n).weight.data.cpu() for n in names}             # the attacker's source
    Q = haar_orthogonal(d, SEED0); prepare(m, Q=Q)               # rotate (float64, stored FP32); the gains are 1 now
    rotated = {n: m.get_submodule(n).weight.data.cpu() for n in names}            # the honest FP32 artifact
    for p in m.parameters(): p.data = p.data.bfloat16()
    _, kl = evaluate_multi(m, refs, chunks[:KL_CHUNKS])
    print(f"  rotated BF16 model, KL vs master {kl['master']:.2e} (check)", flush=True)
    assert kl["master"] < 0.02, "rotation is not function-preserving: fix before continuing"
    t1 = time.time()
    cal = [tok(t, truncation=True, max_length=FULL_BUDGET[1], return_tensors="pt").input_ids[0]
           for t in calibration_set(tok, FULL_BUDGET[0])["text"]]
    scales = {}; gptq_model(m, cal, src=rotated, scales=scales); del cal
    gptq = {n: m.get_submodule(n).weight.data.cpu() for n in names}
    _, kl_g = evaluate_multi(m, refs, chunks[:KL_CHUNKS]); t_gptq = time.time() - t1
    print(f"  honest GPTQ: KL vs master {kl_g['master']:.4f} [BF16 activations], {t_gptq:.0f}s", flush=True)
    return dict(names=names, folded=folded, rotated=rotated, gptq=gptq, scales=scales, Q=Q, model=m, refs=refs,
                chunks=chunks, kl_rotated=kl["master"], kl_gptq=kl_g["master"], gptq_seconds=t_gptq)

def run(master):
    rows_path, hist_path = f"{OUT_DIR}/rows/{short(master)}.jsonl", f"{OUT_DIR}/hist/{short(master)}.pt"
    if any(r.get("layer") == "all" for r in read_jsonl(rows_path)):
        print(f"{master}: results already in {rows_path}, skipped"); return
    t0 = time.time()
    print(f"{master}: MXFP4 correction diffs, job {JOB} on {torch.cuda.get_device_name(0)}", flush=True)
    tiny_check(); self_tests(); own_tests()
    b = build(master)
    names, folded, rotated, gptq, scales, Q, m = (b[k] for k in ("names", "folded", "rotated", "gptq", "scales", "Q", "model"))
    refs, chunks, t_gptq = b["refs"], b["chunks"], b["gptq_seconds"]
    for n in names: m.get_submodule(n).weight.data = mxfp4(rotated[n].to(DEVICE)).to(torch.bfloat16)
    _, kl_r = evaluate_multi(m, refs, chunks[:KL_CHUNKS])
    ref = fp4a8_kl(master)
    print(f"  honest GPTQ: KL vs master {b['kl_gptq']:.4f} (fp4a8, from the BF16 rotated master: "
          f"{ref.get('haar_gptq_full', float('nan')):.4f}), {t_gptq:.0f}s; honest RTN: {kl_r['master']:.4f} "
          f"(fp4a8: {ref.get('haar_rtn', float('nan')):.4f})  [BF16 activations]", flush=True)
    log(rows_path, dict(model=master, kind="honest", seed=SEED0, cal=FULL_TAG, kl_rotated_bf16=b["kl_rotated"],
                        kl_gptq=b["kl_gptq"], kl_rtn=kl_r["master"], fp4a8_kl=ref, gptq_seconds=round(t_gptq), job=JOB))
    del m; free()
    Rt, hist, t2 = Q.T.float().contiguous(), {}, time.time()
    add = lambda key, h: hist.__setitem__(key, tuple(a + b for a, b in zip(hist[key], h)) if key in hist else h)
    for name in names:
        mod, layer, reader = module_of(name), int(name.split(".")[2]), not name.endswith(("o_proj", "down_proj"))
        Wf, Wr = folded.pop(name).to(DEVICE), rotated.pop(name).to(DEVICE)
        honest = {"gptq": (gptq.pop(name).to(DEVICE), scales.pop(name).to(DEVICE)), "rtn": (mxfp4(Wr), rtn_exponents(Wr))}
        for var in VARIANTS:
            y = rebuild(var, Wf, Rt, reader)
            rel_err = ((y - Wr).norm() / Wr.norm()).item()       # vs the honest FP32 artifact
            for h, (v, e) in honest.items():
                H = diff_hist(y, v, e); s = summary(*H)
                for key in [(h, var, mod), (h, var, "all")] + ([(h, var, "mlp")] if mod in MLP else []): add(key, H)
                log(rows_path, dict(model=master, honest=h, attacker=var, module=mod, layer=layer, rel_err=rel_err, **s, job=JOB))
                if var == "fp32" and h == "rtn":                 # control: only FP32 vs float64 rounding differs
                    assert s["p_code"] < 1e-3 and s["p_scale"] < 1e-3, f"{name}: fp32 rebuild vs honest RTN {s}"
            del y
        del Wf, Wr, honest
    free()
    os.makedirs(os.path.dirname(hist_path), exist_ok=True)
    torch.save({k: tuple(t.cpu() for t in v) for k, v in hist.items()}, hist_path)
    agg = {k: summary(*v) for k, v in hist.items()}
    for (h, var, mod), s in agg.items():
        log(rows_path, dict(model=master, honest=h, attacker=var, module=mod, layer="all", **s, job=JOB))
    mods = [m_ for m_ in dict.fromkeys(module_of(n) for n in names)] + ["mlp", "all"]
    for h in ("gptq", "rtn"):
        print(f"\n  diff to honest {h.upper()}, bits per weight given the attacker's values (e_bits; MXFP4 = 4.25):", flush=True)
        print("  " + f"{'attacker':14s}" + "".join(f"{m_.split('.')[-1]:>10s}" for m_ in mods)
              + f"{'p_scale':>10s}{'p_code':>9s}{'uncond':>9s}{'+zero sgn':>10s}", flush=True)
        for var in VARIANTS:
            a = agg[(h, var, "all")]
            print("  " + f"{var:14s}" + "".join(f"{agg[(h, var, m_)]['e_bits']:10.4f}" for m_ in mods)
                  + f"{a['p_scale']:10.4f}{a['p_code']:9.4f}{a['e_bits_uncond']:9.4f}{a['e_bits_signed_zero']:10.4f}", flush=True)
    print(f"\n{master}: done in {time.time() - t0:.0f}s (sweep {time.time() - t2:.0f}s)", flush=True)

if __name__ == "__main__":
    master = sys.argv[1]
    assert master in MODELS, f"usage: diff_mxfp4.py <{' | '.join(MODELS)}>"
    run(master)

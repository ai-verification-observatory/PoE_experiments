# Correction diff for block-FP8 weights (E4M3 codes, one BF16 scale per 128 x 128 tile: Qwen's FP8 format), the FP8
# counterpart of diff_mxfp4.py. Honest, offline (master_rotation.run, unit haar_gptq; checkpoints kept in
# transforms/quality_residual_rotation/results/high_precision/checkpoints, not in git): the BF16 master, norm gains folded and Haar-rotated (SEED0) in float64 and stored in
# BF16, then llm-compressor GPTQ (1024 x 8192, damping 0.01, static act order) into FP8_BLOCK_SCHEME. The tile scales are
# llm-compressor's observer on the BF16 rotated weights: amax / 448 in BF16; GPTQ divides by them in FP32, clamps to
# +-448 and casts to E4M3. Cheater, online: the folded master rotated in low precision (diff_mxfp4.rebuild: fp32, bf16,
# fp8; fp32_bf16 = the fp32 rebuild rounded to BF16, as the honest pipeline did before GPTQ), then round-to-nearest E4M3
# with the honest stored tile scales, which it keeps (16 bits per 16,384 weights). Per decoder linear and comparison:
# Δ = honest - cheater code in ordinal steps of the E4M3 grid, signed towards larger magnitude of the cheater's value;
# its histogram given the cheater's position in its rounding interval, the signs and zeros, the spatial structure of
# the "differs" flag (lag-1 correlation, spread over tiles and layers) and format B's size (diff_formats.py, adapted to
# 8-bit codes). Rows and histograms in results/fp8/.
# Usage (from the repository root, PYTHONPATH=.): python transforms/cheater_overhead/storage/diff_fp8.py <master repo>
import os, sys, math, time, shutil
import torch
from common.master_rotation import (SEED0, DEVICE, HERE, OUT_DIR as MASTER_OUT, JOB, SCRATCH, need_scratch, short, free, log, read_jsonl, load_master, prepare,
                             haar_orthogonal, tiny_check, quantised_linears, read_stored, fp8_values, load_declared, F8_MAX)
from diff_mxfp4 import rebuild, cond_entropy, entropy, module_of, MLP
from diff_formats import index_bits

MODELS = {"Qwen/Qwen3-1.7B": "Qwen3-1.7B-FP8", "Qwen/Qwen3-8B": "Qwen3-8B-FP8"}
CKPT = lambda master: f"{MASTER_OUT}/checkpoints/{MODELS[master]}-haar_gptq_full-seed{SEED0}"
OUT_DIR = os.environ.get("DIFF_FP8_OUT_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "fp8"))
REBUILDS = ("fp32", "bf16", "fp8")                     # the diff_mxfp4.VARIANTS measured here
COMPARISONS = [                                        # (honest codes, cheater's values before rounding)
    ("gptq", "fp32"), ("gptq", "bf16"), ("gptq", "fp8"),
    ("gptq", "fp32_bf16"),                             # the fp32 rebuild rounded to BF16 first (explains the RTN control)
    ("gptq", "exact"),                                 # the honest BF16 rotated weights: honest GPTQ vs honest RTN
    ("rtn", "fp32"), ("rtn", "fp32_bf16"), ("rtn", "bf16"), ("rtn", "fp8")]
TILE, CHUNK = 128, 256                                 # scale tile; format B's chunk of weights
SCALE_BITS = 16 / TILE ** 2                            # the honest BF16 tile scales, stored verbatim
ESC_BITS = int(math.log2(CHUNK)) + 8                   # an escape: position in the chunk + the 8-bit code
TBINS, DMAX = 64, 8                                    # position bins per rounding interval; clip of Δ
DFULL = 255; TW = 2 * DFULL + 1                        # the full range of Δ (|Δ| <= 252), for the tail beyond the clip
E4M3 = torch.arange(127, dtype=torch.uint8).view(torch.float8_e4m3fn).float()   # magnitudes of codes 0..126 (127: NaN)
HI = torch.cat([E4M3[1:], torch.tensor([480.0])])     # each rounding interval's upper end; [448, 480) saturates to 448
NK = E4M3.numel()                                      # rounding intervals: 126 between grid points + saturated
NSYM = 2 * DMAX + 1
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False

# ---------------- E4M3 codes ----------------
def rtn(x):
    # round to nearest E4M3 (ties to even) saturating at +-448, as llm-compressor's GPTQ quantiser (clamp, then cast)
    return x.clamp(-F8_MAX, F8_MAX).to(torch.float8_e4m3fn)

def ordinal(c):
    # signed ordinal of E4M3 codes: magnitude index 0..126 (the 7 low bits) times the sign; -0 -> 0
    b = c.view(torch.uint8).int(); m = b & 0x7F
    return torch.where(b >= 128, -m, m)

def expand(s, shape):
    # per-tile scales (N/128, K/128) -> per-weight FP32 scales (N, K)
    return s.float().repeat_interleave(TILE, 0)[: shape[0]].repeat_interleave(TILE, 1)[:, : shape[1]]

def observer_scales(W):
    # llm-compressor's memoryless min-max observer, block strategy, symmetric FP8 (compressed_tensors.calculate_qparams):
    # max(|min|, |max|) per 128 x 128 tile in the weight's dtype (BF16), divided by BF16(896) / 2 = 448 in BF16
    N, K = W.shape
    Wb = W.reshape(N // TILE, TILE, K // TILE, TILE)
    mn = Wb.amin((1, 3)).clamp(max=0); mx = Wb.amax((1, 3)).clamp(min=0)
    pos = torch.maximum(mn.abs(), mx)
    return pos / (torch.tensor(2 * F8_MAX, dtype=W.dtype, device=W.device) / 2)

def cells(x):
    # the cheater's side information for x (in units of its tile scale): its rounding interval k (g[k] <= |x| < g[k+1];
    # 126: saturated, [448, 480)) and the bin of its position in the interval, as one index k * TBINS + bin
    g, hi = E4M3.to(x.device), HI.to(x.device); xa = x.abs()
    k = (torch.bucketize(xa, g, right=True) - 1).clamp(0, NK - 1)
    return k * TBINS + ((xa - g[k]) / (hi[k] - g[k]) * TBINS).long().clamp(0, TBINS - 1)

# ---------------- one comparison ----------------
@torch.no_grad()
def compare(hc, x):
    # honest E4M3 codes hc (N x K) against the cheater's RTN of its values x (FP32, in units of the honest tile scales):
    # C (cell, Δ clipped at +-DMAX), Z (cell, sign of an honest zero differs from the cheater's value) and T (interval
    # and sign, full Δ: the clipped tail |Δ| >= DMAX) histograms, counts, the per-tile differ rates, and the lag-1 sums
    # of the "differs" flag along rows and columns
    N, K = x.shape
    cc = rtn(x)
    sh, sa = ordinal(hc), ordinal(cc)
    d = torch.where(x < 0, -1, 1) * (sh - sa)
    f = d != 0
    cell = cells(x)
    C = torch.bincount((cell * NSYM + d.clamp(-DMAX, DMAX) + DMAX).flatten(), minlength=NK * TBINS * NSYM).view(NK * TBINS, NSYM)
    tail = d.abs() >= DMAX; dt = d[tail]
    T = torch.bincount(((cell[tail] // TBINS) * 2 + (dt > 0).long()) * TW + dt + DFULL, minlength=NK * 2 * TW).view(NK * 2, TW)
    hb, cb = hc.view(torch.uint8), cc.view(torch.uint8)
    hz, cz = (hb & 0x7F) == 0, (cb & 0x7F) == 0
    hs, cs, xs = hb >= 128, cb >= 128, torch.signbit(x)
    zm = hs != xs                                              # sign bit of the honest code vs the cheater's value
    Z = torch.bincount(cell[hz] * 2 + zm[hz].long(), minlength=NK * TBINS * 2).view(NK * TBINS, 2)
    nz_both = ~hz & ~cz
    it = lambda t: int(t.sum().item())
    a, b = f[:, :-1], f[:, 1:]; u, v = f[:-1, :], f[1:, :]
    cnt = dict(n=f.numel(), differ=it(f), byte_differ=it(hb != cb), big=it(d.abs() >= 2),
               honest_zero=it(hz), cheater_zero=it(cz), both_zero=it(hz & cz),
               zero_sign_vs_x=it(hz & zm),                    # honest zeros signed against the cheater's value
               zero_sign_vs_code=it(hz & cz & (hs != cs)),    # both zero, opposite signs
               zero_esc=it(hz & zm & (d.abs() <= 1)),         # format B escapes for the sign of zero (|Δ| >= 2: escape anyway)
               sign_nz=it(nz_both), sign_nz_differ=it(nz_both & (hs != cs)), sign_bit_differ=it(hs != cs),
               saturated=it(x.abs() > F8_MAX),
               row_n=a.numel(), row_a=it(a), row_b=it(b), row_ab=it(a & b),
               col_n=u.numel(), col_a=it(u), col_b=it(v), col_ab=it(u & v))
    max_abs = int(d.abs().max().item())
    ff = f.float(); p = ff.mean().item(); var = p * (1 - p)
    tiles = ff.view(N // TILE, TILE, K // TILE, TILE).mean((1, 3)).flatten()
    z2 = lambda r, m: ((r.double() - p) ** 2).sum().item() / (var / m) if var > 0 else 0.0
    # squared z-scores of the per-row / per-column / per-tile differ rates against the tensor's own rate (binomial)
    cnt.update(rows=N, cols=K, ntiles=tiles.numel(), row_z2=z2(ff.mean(1), K), col_z2=z2(ff.mean(0), N),
               tile_z2=z2(tiles, TILE ** 2))
    return C, Z, T, cnt, max_abs, tiles.cpu()

@torch.no_grad()
def residuals(hc, x, ptab):
    # pass 2: the "differs" flag against an independent Bernoulli stand-in with p = P(differs | the cheater's cell)
    # (ptab, pooled over the module group in pass 1). Residual r = flag - p: its lag-1 sums along rows and columns, and
    # the squared z-scores of its sums per tile, row, column and tensor (1 on average if the flags were independent
    # given the cell)
    N, K = x.shape
    f = (ordinal(hc) != ordinal(rtn(x))).float()
    p = ptab[cells(x)]; r = f - p; v = p * (1 - p)
    T = lambda t: t.view(N // TILE, TILE, K // TILE, TILE).sum((1, 3))
    z2 = lambda R, V: (R.double() ** 2 / V.double().clamp_min(1e-12)).sum().item()
    s = lambda t: t.double().sum().item()
    return dict(n=N * K, r2=s(r * r), v=s(v), R=s(r),
                row_ab=s(r[:, :-1] * r[:, 1:]), row_aa=s(r[:, :-1] ** 2), row_bb=s(r[:, 1:] ** 2),
                col_ab=s(r[:-1, :] * r[1:, :]), col_aa=s(r[:-1, :] ** 2), col_bb=s(r[1:, :] ** 2),
                tile_z2=z2(T(r), T(v)), tiles=(N // TILE) * (K // TILE), row_z2=z2(r.sum(1), v.sum(1)), rows=N,
                col_z2=z2(r.sum(0), v.sum(0)), cols=K)

def resid_summary(acc, tensors):
    # the stand-in's misfit: residual lag-1 correlations, dispersion ratios (observed sd / independent sd) per tile,
    # row, column and tensor, and the sd over tensors of the observed minus expected differ rate
    c = lambda k: acc[f"{k}_ab"] / math.sqrt(acc[f"{k}_aa"] * acc[f"{k}_bb"]) if acc[f"{k}_aa"] * acc[f"{k}_bb"] > 0 else 0.0
    zt = torch.tensor([R / math.sqrt(V) if V > 0 else 0.0 for R, V, n in tensors], dtype=torch.float64)
    dr = torch.tensor([R / n for R, V, n in tensors], dtype=torch.float64)
    return dict(resid_corr_row=c("row"), resid_corr_col=c("col"), resid_r2_over_v=acc["r2"] / acc["v"] if acc["v"] > 0 else float("nan"),
                disp_tile_cond=math.sqrt(acc["tile_z2"] / acc["tiles"]), disp_row_cond=math.sqrt(acc["row_z2"] / acc["rows"]),
                disp_col_cond=math.sqrt(acc["col_z2"] / acc["cols"]), disp_tensor_cond=zt.pow(2).mean().sqrt().item(),
                sd_tensor_resid_rate=dr.std().item() if dr.numel() > 1 else 0.0, tensors=len(tensors))

def by_binade(C):
    # per E4M3 binade of the cheater's value (exponent field 0..15; 0 holds the subnormals): share of weights,
    # P(differs), P(Δ = +1), P(Δ = -1), P(|Δ| >= 2), entropy of Δ given the cell within the binade
    C = C.double().cpu().view(NK, TBINS, NSYM); n = C.sum().item(); out = []
    for b in range(16):
        R = C[b * 8: b * 8 + 8].reshape(-1, NSYM); m = R.sum().item()
        if m == 0: continue
        S = R.sum(0)
        out.append(dict(binade=b, x_from=E4M3[b * 8].item(), share=m / n, p_differ=1 - S[DMAX].item() / m,
                        p_plus1=S[DMAX + 1].item() / m, p_minus1=S[DMAX - 1].item() / m,
                        p_big=(S[: DMAX - 1].sum() + S[DMAX + 2:].sum()).item() / m, h_cond_cell=cond_entropy(R)))
    return out

def lag1(cnt, k):
    # Pearson correlation of the binary flag with its neighbour, from the lag-1 sums
    n = cnt[f"{k}_n"]; pa, pb, pab = cnt[f"{k}_a"] / n, cnt[f"{k}_b"] / n, cnt[f"{k}_ab"] / n
    den = math.sqrt(pa * (1 - pa) * pb * (1 - pb))
    return (pab - pa * pb) / den if den > 0 else 0.0

def summary(C, Z, T, cnt, max_abs, tiles=None, layer_rates=None, corr_w=None, within=None):
    # shares, entropies (bits per weight), P(differs | position, 8 bins), spatial structure, format B's size
    C, Z = C.double().cpu(), Z.double().cpu(); n = cnt["n"]
    col = C.sum(0) / n
    P = lambda j: col[DMAX + j].item()
    pos = C.view(NK, TBINS, NSYM).sum(0)                       # (position bin, Δ), pooled over intervals
    pos8 = pos.view(8, TBINS // 8, NSYM).sum(1); w8 = pos8.sum(1).clamp_min(1)
    h_unc, h_cell, h_pos = entropy(C), cond_entropy(C), cond_entropy(pos)
    h_z = cond_entropy(Z) * cnt["honest_zero"] / n
    # the clipped tail: exact unconditional entropy; given the cell, the clipped value is a lower bound and adding the
    # tail's entropy given its interval and sign (coarser than the cell) an upper bound
    T = T.double().cpu(); p8 = T.sum().item() / n
    h_unc_full = h_unc + p8 * cond_entropy(T.view(NK, 2, TW).sum(0))
    h_cell_upper = h_cell + p8 * cond_entropy(T)
    parts = dict(flags=1.0, signs=cnt["differ"] / n, escapes=ESC_BITS * cnt["big"] / n, scales=SCALE_BITS,
                 index=index_bits(CHUNK, 2))
    B = sum(parts.values()); zesc = ESC_BITS * cnt["zero_esc"] / n
    p = cnt["differ"] / n
    out = dict(weights=n, p_differ=p, p_byte_differ=cnt["byte_differ"] / n,
               p_d0=P(0), p_plus1=P(1), p_minus1=P(-1), p_abs2=P(2) + P(-2),
               p_abs_ge3=sum(P(j) + P(-j) for j in range(3, DMAX + 1)), max_abs_delta=max_abs,
               p_honest_zero=cnt["honest_zero"] / n, p_cheater_zero=cnt["cheater_zero"] / n,
               zero_sign_vs_x=cnt["zero_sign_vs_x"] / max(cnt["honest_zero"], 1),
               zero_sign_vs_code=cnt["zero_sign_vs_code"] / max(cnt["both_zero"], 1),
               p_sign_differ_nonzero=cnt["sign_nz_differ"] / max(cnt["sign_nz"], 1),
               p_sign_bit_differ=cnt["sign_bit_differ"] / n, saturated=cnt["saturated"],
               h_uncond=h_unc, h_cond_cell=h_cell, h_cond_pos=h_pos, h_zero_sign=h_z, p_abs_ge_dmax=p8,
               h_uncond_full=h_unc_full, h_cond_cell_upper=h_cell_upper,
               e_bits=h_cell + SCALE_BITS, e_bits_signed_zero=h_cell + h_z + SCALE_BITS,
               p_differ_t8=(1 - pos8[:, DMAX] / w8).tolist(), p_plus1_t8=(pos8[:, DMAX + 1] / w8).tolist(),
               p_minus1_t8=(pos8[:, DMAX - 1] / w8).tolist(), share_t8=(pos8.sum(1) / n).tolist(),
               corr_row_pooled=lag1(cnt, "row"), corr_col_pooled=lag1(cnt, "col"),
               disp_tile_raw=math.sqrt(cnt["tile_z2"] / cnt["ntiles"]), disp_row_raw=math.sqrt(cnt["row_z2"] / cnt["rows"]),
               disp_col_raw=math.sqrt(cnt["col_z2"] / cnt["cols"]),
               B_bits=B, B_bits_signed_zero=B + zesc, B_parts=parts, B_zero_escapes=zesc,
               scale_bits=SCALE_BITS)
    if corr_w is not None:                                     # n-weighted mean of the per-tensor correlations
        out.update(corr_row=corr_w["row"][0] / corr_w["row"][1], corr_col=corr_w["col"][0] / corr_w["col"][1])
    if tiles is not None:
        out.update(tiles=tiles.numel(), sd_tile=tiles.std().item() if tiles.numel() > 1 else 0.0,
                   sd_tile_binomial=math.sqrt(p * (1 - p) / TILE ** 2), tile_min=tiles.min().item(),
                   tile_max=tiles.max().item(), tile_q01=tiles.quantile(0.01).item() if tiles.numel() < 2 ** 24 else None,
                   tile_q99=tiles.quantile(0.99).item() if tiles.numel() < 2 ** 24 else None)
        if within is not None: out["sd_tile_within_tensor"] = math.sqrt(within[0] / within[1])
    if layer_rates:
        r = torch.tensor([d_ / n_ for n_, d_ in layer_rates.values()], dtype=torch.float64)
        out.update(layers=r.numel(), sd_layer=r.std().item() if r.numel() > 1 else 0.0,
                   layer_min=r.min().item(), layer_max=r.max().item())
    return out

def own_tests():
    # CPU, seconds: the grid and its ordinals, RTN, the sign convention of Δ, zeros, an exact rebuild, noise
    g = E4M3
    assert (g[1:] > g[:-1]).all() and g[-1] == F8_MAX and g[0] == 0, "E4M3 grid"
    allc = torch.arange(256, dtype=torch.uint8); fin = (allc & 0x7F) != 0x7F         # the 254 finite codes
    codes = allc[fin].view(torch.float8_e4m3fn); vals = codes.float(); o = ordinal(codes)
    srt = o[torch.argsort(vals, stable=True)]
    assert ((srt[1:] - srt[:-1]) >= 0).all() and torch.equal(vals[:, None] == vals[None, :], o[:, None] == o[None, :]) \
        and ((o > 0) == (vals > 0)).all() and ((o < 0) == (vals < 0)).all(), "ordinals follow the values; +-0 -> 0"
    gen = torch.Generator().manual_seed(3)
    x = torch.randn(256, 256, generator=gen) * torch.exp2(torch.randn(256, 1, generator=gen) * 4)
    x = x.clamp(-470, 470)
    q = rtn(x).float(); full = torch.cat([-g.flip(0), g])
    near = (full[None, :] - x.flatten()[:, None]).abs().min(1).values.view(x.shape)
    assert ((q - x).abs() <= near + 1e-6 * x.abs()).all(), "RTN is round to nearest"
    # sign convention: x = +-1.03 lies in [1, 1.125); its RTN is 1; honest 1.125 is +1 step, 0.9375 is -1 step
    hc = torch.tensor([[1.125, -1.125, 0.9375, -0.9375]]).to(torch.float8_e4m3fn)
    xx = torch.tensor([[1.03, -1.03, 1.03, -1.03]])
    C, Z, _, cnt, mx, _ = compare(hc.repeat(128, 32)[:, :128], xx.repeat(128, 32)[:, :128])
    assert C[:, DMAX + 1].sum() == C[:, DMAX - 1].sum() == C.sum() // 2 and mx == 1, "Δ sign convention"
    # zeros: an honest -0 against a positive cheater value that rounds to +0 is Δ = 0, a sign-of-zero mismatch
    hz = torch.full((128, 128), -0.0).to(torch.float8_e4m3fn); xz = torch.full((128, 128), 1e-6)
    _, Z, _, cnt, _, _ = compare(hz, xz)
    assert cnt["differ"] == 0 and cnt["zero_sign_vs_x"] == cnt["zero_esc"] == cnt["byte_differ"] == 128 * 128, cnt
    # exact rebuild: no differences; noisy rebuild: some, and conditioning helps
    s = summary(*compare(rtn(x), x))
    assert s["p_differ"] == 0 and s["p_byte_differ"] == 0 and s["h_cond_cell"] == 0, s
    s = summary(*compare(rtn(x), x * (1 + 2e-3 * torch.randn(x.shape, generator=gen))))
    assert 0 < s["p_differ"] < 0.1 and s["h_cond_cell"] <= s["h_uncond"] + 1e-12 and s["h_cond_pos"] <= s["h_uncond"] + 1e-12, s
    assert s["p_abs_ge_dmax"] == 0 and s["h_uncond_full"] == s["h_uncond"] and s["h_cond_cell_upper"] == s["h_cond_cell"], s
    # the tail: Δ = +-20 on a quarter of the weights; exact entropy of {0, +20, -20} at (1/2, 1/4, 1/4) is 1.5 bits
    xt = torch.full((128, 128), 1.0); ht = torch.full((128, 128), 1.0)
    up = E4M3[56 + 20].item(); dn = E4M3[56 - 20].item()
    ht[:, :32] = up; ht[:, 32:64] = dn; st = summary(*compare(ht.to(torch.float8_e4m3fn), xt))
    assert abs(st["h_uncond_full"] - 1.5) < 1e-9 and st["h_uncond"] == st["h_uncond_full"] and st["p_abs_ge_dmax"] == 0.5, st
    assert abs(sum(s["share_t8"]) - 1) < 1e-9 and abs(s["p_d0"] + s["p_plus1"] + s["p_minus1"] + s["p_abs2"] + s["p_abs_ge3"] - 1) < 1e-9
    # pass 2 on independent flags (noise drawn per weight): no residual correlation, dispersion ratios near 1
    xi = torch.randn(1024, 1024, generator=gen) * 50; hi = rtn(xi * (1 + 2e-2 * torch.randn(xi.shape, generator=gen)))
    C = compare(hi, xi)[0].double(); m_ = C.sum(1)
    pt = torch.where(m_ > 0, 1 - C[:, DMAX] / m_.clamp_min(1), 0.0).float()
    r = residuals(hi, xi, pt); q_ = resid_summary(r, [(r["R"], r["v"], r["n"])])
    assert abs(q_["resid_corr_row"]) < 0.01 and abs(q_["resid_corr_col"]) < 0.01 and 0.8 < q_["disp_tile_cond"] < 1.2 \
        and 0.9 < q_["disp_row_cond"] < 1.1 and 0.9 < q_["disp_col_cond"] < 1.1 and abs(q_["resid_r2_over_v"] - 1) < 0.05, q_
    # observer scales on a tile with a known amax
    W = torch.randn(256, 256, generator=gen).bfloat16(); W[5, 7] = -10.0
    sc = observer_scales(W)
    assert sc.dtype == torch.bfloat16 and sc.shape == (2, 2) and abs(sc[0, 0].item() * 448 / 10 - 1) < 2 ** -8, sc
    print(f"own tests passed (0.2% noise: {s['p_differ']:.4f} of codes differ, {s['h_cond_cell']:.4f} bits per weight)", flush=True)

# ---------------- the honest side ----------------
def build(master):
    # the honest pre-quantisation weights, exactly as master_rotation.run made them (BF16 master -> fold + rotate in
    # float64 -> BF16), and the cheater's source (the folded master, FP32: exact), Q, and the decoder linears' names
    m = load_master(master); names = quantised_linears(m); d = m.config.hidden_size
    Q = haar_orthogonal(d, SEED0)
    prepare(m, Q=Q)
    rotated = {n: m.get_submodule(n).weight.data.cpu() for n in names}
    assert all(w.dtype == torch.bfloat16 for w in rotated.values())
    del m; free()
    m = load_master(master)
    for p in m.parameters(): p.data = p.data.float()           # parameters only, as diff_mxfp4.build
    prepare(m)                                                 # fold the norm gains (float64, stored FP32: exact)
    folded = {n: m.get_submodule(n).weight.data.cpu() for n in names}
    del m; free()
    return names, folded, rotated, Q

@torch.no_grad()
def check_decompression(ckpt, names, stored):
    # transformers' decompression of the checkpoint (compressed-tensors, dequantize=True) against codes x scales: the
    # exact products, rounded to BF16 as transformers stores them
    dq = load_declared(ckpt)
    same = n = 0; worst = 0.0; per = {}
    for name in names:
        w = dq.get_submodule(name).weight.data
        ref = fp8_values(stored[name], "weight_scale")         # exact in FP32 (4-bit x 8-bit significands)
        eq = (w.view(torch.int16) == ref.bfloat16().view(torch.int16)).sum().item()
        same += eq; n += w.numel(); per[name] = eq / w.numel()
        worst = max(worst, ((w.float() - ref).abs() / ref.abs().clamp_min(1e-30)).max().item())
    first = names[0]
    del dq; free()
    return dict(match=same / n, weights=n, first_module=first, first_module_match=per[first],
                min_module_match=min(per.values()), max_rel_bf16_vs_exact=worst)

# ---------------- the run ----------------
def keys_of(mod):
    return [mod, "mlp" if mod in MLP else "attn", "all"]

def run(master):
    rows_path, hist_path = f"{OUT_DIR}/rows/{short(master)}.jsonl", f"{OUT_DIR}/hist/{short(master)}.pt"
    if any(r.get("layer") == "all" for r in read_jsonl(rows_path)):
        print(f"{master}: results already in {rows_path}, skipped"); return
    import transformers; transformers.utils.logging.disable_progress_bar()
    t0 = time.time(); need_scratch(); ckpt = CKPT(master)
    print(f"{master}: block-FP8 correction diffs against {ckpt}, job {JOB} on {torch.cuda.get_device_name(0)}; "
          f"torch {torch.__version__}, transformers {transformers.__version__}", flush=True)
    tiny_check(); own_tests()
    names, folded, rotated, Q = build(master)
    stored = read_stored(ckpt, names)
    assert all(set(stored[n]) >= {"weight", "weight_scale"} for n in names), "codes or scales missing"
    print(f"  built: {len(names)} decoder linears, {sum(w.numel() for w in rotated.values()) / 1e9:.3f} B weights "
          f"({time.time() - t0:.0f}s)", flush=True)

    # check 1: codes x scales reproduce transformers' decompression
    dc = check_decompression(ckpt, names, stored)
    log(rows_path, dict(model=master, kind="check", check="decompression", **dc, job=JOB))
    print(f"  check decompression: transformers' BF16 weights == BF16(codes x scales) for {dc['match']:.6%} of "
          f"{dc['weights']} weights ({dc['first_module']}: {dc['first_module_match']:.6%}; worst module "
          f"{dc['min_module_match']:.6%}); transformers' BF16 vs the exact product: max relative "
          f"{dc['max_rel_bf16_vs_exact']:.2e}  [{'PASS' if dc['match'] == 1 else 'FAIL'}]", flush=True)

    # check 2: the observer's scales from the rebuilt BF16 rotated weights == the stored scales; no NaN codes
    tiles_ok = tiles_n = nan_codes = 0; worst = 0.0; bad = []
    for name in names:
        s_h = stored[name]["weight_scale"].to(DEVICE); s_r = observer_scales(rotated[name].to(DEVICE))
        eq = (s_h.view(torch.int16) == s_r.view(torch.int16))
        tiles_ok += eq.sum().item(); tiles_n += eq.numel()
        worst = max(worst, ((s_h.float() - s_r.float()).abs() / s_h.float()).max().item())
        if not eq.all(): bad.append(name)
        nan_codes += ((stored[name]["weight"].view(torch.uint8) & 0x7F) == 0x7F).sum().item()
    sc = dict(tiles=tiles_n, match=tiles_ok / tiles_n, max_rel_diff=worst, modules_with_mismatch=len(bad),
              first_mismatch=bad[:3], nan_codes=nan_codes)
    log(rows_path, dict(model=master, kind="check", check="scales", **sc, job=JOB))
    print(f"  check scales: observer scales of the rebuilt BF16 rotated weights == stored scales for "
          f"{tiles_ok} of {tiles_n} tiles ({sc['match']:.6%}), max relative difference {worst:.2e}; NaN codes "
          f"{nan_codes}  [{'PASS' if sc['match'] == 1 and nan_codes == 0 else 'FAIL'}]", flush=True)

    # pass 1: the diffs
    Rt, t2 = Q.T.float().contiguous(), time.time()
    agg, tiles, within, layers, corr, maxd = {}, {}, {}, {}, {}, {}
    rel, own = {}, {}                                      # own: each tensor's cell counts (all, unchanged), on the CPU

    def views(name, pop):
        # one decoder linear: the honest codes (GPTQ, and RTN of the BF16 rotated weights), the per-weight scales, and
        # the values each cheater rounds (FP32); "exact" is the honest BF16 rotated weights themselves
        get = (lambda d_: d_.pop(name)) if pop else (lambda d_: d_[name])
        mod, layer, reader = module_of(name), int(name.split(".")[2]), not name.endswith(("o_proj", "down_proj"))
        Wf, Wr = get(folded).to(DEVICE), get(rotated).to(DEVICE)
        st = get(stored); hc = st["weight"].to(DEVICE); S = expand(st["weight_scale"].to(DEVICE), hc.shape)
        ys = {"exact": Wr.float()}
        for var in REBUILDS: ys[var] = rebuild(var, Wf, Rt, reader)
        ys["fp32_bf16"] = ys["fp32"].bfloat16().float()
        return mod, layer, hc, S, ys, {"gptq": hc, "rtn": rtn(ys["exact"] / S)}

    for name in names:
        mod, layer, hc, S, ys, honest = views(name, pop=False)
        for var, y in ys.items():                              # vs the honest BF16 rotated weights
            e = rel.setdefault((var, mod), [0.0, 0.0])
            e[0] += (y - ys["exact"]).double().pow(2).sum().item(); e[1] += ys["exact"].double().pow(2).sum().item()
        for h, a in COMPARISONS:
            C, Z, T, cnt, mx, tl = compare(honest[h], ys[a] / S)
            s = summary(C, Z, T, cnt, mx, tiles=tl)
            s.update(corr_row=lag1(cnt, "row"), corr_col=lag1(cnt, "col"))
            log(rows_path, dict(model=master, honest=h, attacker=a, module=mod, layer=layer, **s, job=JOB))
            own[(name, h, a)] = (C.sum(1).float().cpu(), C[:, DMAX].float().cpu())
            for key in keys_of(mod):
                k = (h, a, key)
                if k in agg:
                    A = agg[k]; A[0] += C; A[1] += Z; A[2] += T
                    for c_, v_ in cnt.items(): A[3][c_] += v_
                else: agg[k] = [C.clone(), Z.clone(), T.clone(), dict(cnt)]
                maxd[k] = max(maxd.get(k, 0), mx)
                tiles.setdefault(k, []).append(tl)
                w_ = within.setdefault(k, [0.0, 0]); w_[0] += tl.var(unbiased=False).item() * tl.numel(); w_[1] += tl.numel()
                L = layers.setdefault(k, {}).setdefault(layer, [0, 0]); L[0] += cnt["n"]; L[1] += cnt["differ"]
                cw = corr.setdefault(k, {"row": [0.0, 0], "col": [0.0, 0]})
                cw["row"][0] += lag1(cnt, "row") * cnt["row_n"]; cw["row"][1] += cnt["row_n"]
                cw["col"][0] += lag1(cnt, "col") * cnt["col_n"]; cw["col"][1] += cnt["col_n"]
            del C, Z, T
        del hc, S, ys, honest
    free()
    t3 = time.time()

    # pass 2: the flags against an independent stand-in given the cheater's cell, P(differs | cell) from pass 1:
    # "group", pooled per module group (MLP, attention); "tensor", the tensor's own table (the group's in empty cells)
    groups = ("mlp", "attn")
    ptab = {}
    for (h, a, key), (C, _, _, _) in agg.items():
        if key in groups:
            m_ = C.sum(1).double()
            ptab[(h, a, key)] = torch.where(m_ > 0, 1 - C[:, DMAX].double() / m_.clamp_min(1), 0.0).float().to(DEVICE)
    racc, rten = {}, {}
    for name in names:
        mod, layer, hc, S, ys, honest = views(name, pop=True)
        grp = "mlp" if mod in MLP else "attn"
        for h, a in COMPARISONS:
            pg = ptab[(h, a, grp)]; m_, c0 = (t.to(DEVICE) for t in own.pop((name, h, a)))
            pt = torch.where(m_ > 0, 1 - c0 / m_.clamp_min(1), pg)
            for sk, tab in (("group", pg), ("tensor", pt)):
                r = residuals(honest[h], ys[a] / S, tab)
                acc = racc.setdefault((h, a, grp, sk), {})
                for k_, v_ in r.items(): acc[k_] = acc.get(k_, 0) + v_
                rten.setdefault((h, a, grp, sk), []).append((r["R"], r["v"], r["n"]))
        del hc, S, ys, honest
    free()
    resid = {}
    for k, acc in racc.items():
        resid.setdefault(k[:3], {}).update({f"{n_}_{k[3]}": v_ for n_, v_ in resid_summary(acc, rten[k]).items()})

    res = {}
    for k, (C, Z, T, cnt) in agg.items():
        tk = torch.cat(tiles[k])
        res[k] = summary(C, Z, T, cnt, maxd[k], tiles=tk, layer_rates=layers[k], corr_w=corr[k], within=within[k])
        res[k].update(resid.get(k, {}))
        log(rows_path, dict(model=master, honest=k[0], attacker=k[1], module=k[2], layer="all", **res[k], job=JOB))
        if k[2] in groups:
            log(rows_path, dict(model=master, kind="by_binade", honest=k[0], attacker=k[1], module=k[2],
                                binades=by_binade(C), job=JOB))
    rel_err = {f"{v}/{m_}": math.sqrt(a_ / b_) for (v, m_), (a_, b_) in rel.items()}
    log(rows_path, dict(model=master, kind="rebuild_rel_err_vs_honest_bf16", **rel_err, job=JOB))
    os.makedirs(os.path.dirname(hist_path), exist_ok=True)
    torch.save(dict(C={k: v[0].cpu() for k, v in agg.items()}, Z={k: v[1].cpu() for k, v in agg.items()},
                    T={k: v[2].cpu() for k, v in agg.items()}, counts={k: v[3] for k, v in agg.items()}, tiles={k: torch.cat(v) for k, v in tiles.items()},
                    layers=layers, resid=racc, resid_tensors=rten, p_cell={k: v.cpu() for k, v in ptab.items()},
                    grid=E4M3, tbins=TBINS, dmax=DMAX, dfull=DFULL, comparisons=COMPARISONS), hist_path)
    shutil.rmtree(SCRATCH, ignore_errors=True)
    report(master, res, names, rel_err, {k: by_binade(v[0]) for k, v in agg.items() if k[2] in groups})
    print(f"\n{master}: done in {time.time() - t0:.0f}s (pass 1 {t3 - t2:.0f}s, pass 2 {time.time() - t3:.0f}s); rows "
          f"{rows_path}, histograms {hist_path}", flush=True)

def report(master, res, names, rel_err, binades):
    lab = lambda h, a: f"{h} vs {a}"
    mods = list(dict.fromkeys(module_of(n) for n in names))
    print(f"\n==== {master}: summary (Δ = honest - cheater, E4M3 ordinal steps towards larger magnitude; bits per weight; "
          f"FP8 = 8 + {SCALE_BITS:.5f}) ====", flush=True)
    for m_ in ("mlp.gate_proj", "mlp.down_proj", "self_attn.q_proj"):
        print(f"  relative L2 error of each rebuild vs the honest BF16 rotated weights, {m_}: "
              + ", ".join(f"{v} {rel_err.get(f'{v}/{m_}', float('nan')):.2e}" for v in ("fp32", "fp32_bf16", "bf16", "fp8")), flush=True)
    for grp in ("mlp", "attn"):
        print(f"\n  [{grp}] shares", flush=True)
        print(f"  (H, H|cell, H|pos: Δ clipped at +-{DMAX}; H full: exact; H|cell <=: upper bound with the tail beyond the clip)", flush=True)
        print(f"  {'comparison':20s}{'differ':>9s}{'P(0)':>9s}{'P(+1)':>9s}{'P(-1)':>9s}{'P(|2|)':>9s}{'P(>=3)':>9s}{f'P(>={DMAX})':>9s}"
              f"{'max|Δ|':>7s}{'H':>8s}{'H full':>8s}{'H|cell':>8s}{'H|cell<=':>9s}{'H|pos':>8s}{'+0sign':>8s}{'B256':>8s}{'B+0sgn':>8s}", flush=True)
        for h, a in COMPARISONS:
            s = res[(h, a, grp)]
            print(f"  {lab(h, a):20s}{s['p_differ']:9.5f}{s['p_d0']:9.5f}{s['p_plus1']:9.5f}{s['p_minus1']:9.5f}{s['p_abs2']:9.5f}"
                  f"{s['p_abs_ge3']:9.6f}{s['p_abs_ge_dmax']:9.6f}{s['max_abs_delta']:7d}{s['h_uncond']:8.4f}{s['h_uncond_full']:8.4f}"
                  f"{s['h_cond_cell']:8.4f}{s['h_cond_cell_upper']:9.4f}{s['h_cond_pos']:8.4f}"
                  f"{s['h_cond_cell'] + s['h_zero_sign']:8.4f}{s['B_bits']:8.4f}{s['B_bits_signed_zero']:8.4f}", flush=True)
        print(f"\n  [{grp}] zeros and signs", flush=True)
        print(f"  {'comparison':20s}{'byte diff':>10s}{'hon. zero':>10s}{'ch. zero':>10s}{'0 sgn vs x':>11s}{'0 sgn vs c':>11s}"
              f"{'sgn diff nz':>12s}{'sgn bit diff':>13s}{'saturated':>10s}", flush=True)
        for h, a in COMPARISONS:
            s = res[(h, a, grp)]
            print(f"  {lab(h, a):20s}{s['p_byte_differ']:10.5f}{s['p_honest_zero']:10.2e}{s['p_cheater_zero']:10.2e}"
                  f"{s['zero_sign_vs_x']:11.4f}{s['zero_sign_vs_code']:11.4f}{s['p_sign_differ_nonzero']:12.2e}"
                  f"{s['p_sign_bit_differ']:13.2e}{s['saturated']:10d}", flush=True)
        print(f"\n  [{grp}] P(differs | cheater's position in its rounding interval), 8 bins over [0, 1); RTN boundary at 0.5", flush=True)
        print(f"  {'comparison':20s}" + "".join(f"{f'[{i/8:.3f},':>9s}" for i in range(8)), flush=True)
        for h, a in COMPARISONS:
            s = res[(h, a, grp)]
            print(f"  {lab(h, a):20s}" + "".join(f"{p:9.4f}" for p in s["p_differ_t8"]), flush=True)
        for a in ("fp32", "exact"):
            s = res[("gptq", a, grp)]
            print(f"  {f'  P(+1), gptq vs {a}':20s}" + "".join(f"{p:9.4f}" for p in s["p_plus1_t8"]), flush=True)
            print(f"  {f'  P(-1), gptq vs {a}':20s}" + "".join(f"{p:9.4f}" for p in s["p_minus1_t8"]), flush=True)
        print(f"  {'  share of weights':20s}" + "".join(f"{p:9.4f}" for p in res[("gptq", "fp32", grp)]["share_t8"]), flush=True)
        print(f"\n  [{grp}] spatial structure of the 'differs' flag", flush=True)
        print(f"  {'comparison':20s}{'corr row':>10s}{'corr col':>10s}{'pooled r':>10s}{'pooled c':>10s}{'sd tile':>10s}"
              f"{'within':>10s}{'binomial':>10s}{'tile min':>10s}{'tile max':>10s}{'sd layer':>10s}{'lay min':>9s}{'lay max':>9s}", flush=True)
        for h, a in COMPARISONS:
            s = res[(h, a, grp)]
            print(f"  {lab(h, a):20s}{s['corr_row']:10.5f}{s['corr_col']:10.5f}{s['corr_row_pooled']:10.5f}{s['corr_col_pooled']:10.5f}"
                  f"{s['sd_tile']:10.5f}{s['sd_tile_within_tensor']:10.5f}{s['sd_tile_binomial']:10.5f}{s['tile_min']:10.5f}"
                  f"{s['tile_max']:10.5f}{s['sd_layer']:10.5f}{s['layer_min']:9.5f}{s['layer_max']:9.5f}", flush=True)
        print(f"\n  [{grp}] dispersion ratios (observed sd / independent sd; 1 = no structure) of the differ rate per tile, row "
              f"(output channel), column (input channel) and tensor; raw: against the tensor's own rate; given the cell: "
              f"against an independent Bernoulli(P(differs | cheater's cell)) stand-in, with its residual lag-1 correlations; "
              f"the cell table pooled over the module group, or each tensor's own; sd rate: sd over tensors of the "
              f"observed minus the stand-in's differ rate",
              flush=True)
        print(f"  {'':20s}{'---- raw ----':>27s}{'-- given the cell, group table --':>53s}{'---- given the cell, tensor table ----':>47s}")
        print(f"  {'comparison':20s}{'tile':>9s}{'row':>9s}{'col':>9s}{'corr row':>9s}{'corr col':>9s}"
              f"{'tile':>7s}{'row':>7s}{'col':>7s}{'tensor':>8s}{'sd rate':>9s}{'corr row':>9s}{'corr col':>9s}{'tile':>7s}"
              f"{'row':>7s}{'col':>7s}{'r2/v':>7s}", flush=True)
        for h, a in COMPARISONS:
            s = res[(h, a, grp)]
            print(f"  {lab(h, a):20s}{s['disp_tile_raw']:9.3f}{s['disp_row_raw']:9.3f}{s['disp_col_raw']:9.3f}"
                  f"{s['resid_corr_row_group']:9.5f}{s['resid_corr_col_group']:9.5f}{s['disp_tile_cond_group']:7.2f}"
                  f"{s['disp_row_cond_group']:7.2f}{s['disp_col_cond_group']:7.2f}{s['disp_tensor_cond_group']:8.1f}"
                  f"{s['sd_tensor_resid_rate_group']:9.5f}{s['resid_corr_row_tensor']:9.5f}{s['resid_corr_col_tensor']:9.5f}"
                  f"{s['disp_tile_cond_tensor']:7.2f}{s['disp_row_cond_tensor']:7.2f}{s['disp_col_cond_tensor']:7.2f}"
                  f"{s['resid_r2_over_v_tensor']:7.3f}", flush=True)
        show = [("gptq", "fp32"), ("gptq", "bf16"), ("gptq", "fp8"), ("gptq", "exact"), ("rtn", "fp32"), ("rtn", "bf16")]
        print(f"\n  [{grp}] by magnitude: E4M3 binade of the cheater's value (in units of its tile scale); per comparison "
              f"P(differs) / P(|Δ| >= 2)", flush=True)
        print(f"  {'binade':>6s}{'|x| from':>9s}{'share':>8s}" + "".join(f"{lab(h, a):>20s}" for h, a in show)
              + f"{'H|cell, gptq vs fp32':>22s}", flush=True)
        tabs = {c_: {r_["binade"]: r_ for r_ in binades[(*c_, grp)]} for c_ in show}
        for b in sorted(tabs[show[0]]):
            r0 = tabs[show[0]][b]
            print(f"  {b:6d}{r0['x_from']:9.4g}{r0['share']:8.4f}" + "".join(
                f"{tabs[c_][b]['p_differ']:9.4f} /{tabs[c_][b]['p_big']:8.4f}".rjust(20) if b in tabs[c_] else f"{'':20s}" for c_ in show)
                + f"{r0['h_cond_cell']:22.4f}", flush=True)
    print(f"\n  per module: differ rate / entropy given the cell (bits per weight) / format B, chunks of {CHUNK}", flush=True)
    print(f"  {'comparison':20s}" + "".join(f"{m_.split('.')[-1]:>24s}" for m_ in mods), flush=True)
    for h, a in COMPARISONS:
        print(f"  {lab(h, a):20s}" + "".join(
            f"{res[(h, a, m_)]['p_differ']:8.4f}/{res[(h, a, m_)]['h_cond_cell']:6.4f}/{res[(h, a, m_)]['B_bits']:6.4f}".rjust(24)
            for m_ in mods), flush=True)
    s = res[("gptq", "fp32", "mlp")]
    print(f"\n  format B parts, MLP, gptq vs fp32 (bits per weight): "
          + ", ".join(f"{k} {v:.4f}" for k, v in s["B_parts"].items()) + f"; + zero-sign escapes {s['B_zero_escapes']:.4f}", flush=True)
    print("\n  checks:", flush=True)
    for grp in ("mlp", "attn", "all"):
        r = [res[("gptq", v, grp)]["p_differ"] for v in REBUILDS]
        ok = r[0] <= r[1] <= r[2]
        print(f"    trend fp32 <= bf16 <= fp8 (differ rate vs GPTQ, {grp}): {r[0]:.5f} / {r[1]:.5f} / {r[2]:.5f}  "
              f"[{'PASS' if ok else 'FAIL'}]", flush=True)
    for grp in ("mlp", "attn", "all"):
        c1, c2 = res[("rtn", "fp32", grp)], res[("rtn", "fp32_bf16", grp)]
        print(f"    control, honest RTN vs fp32 rebuild ({grp}): {c1['p_differ']:.2e} of codes differ "
              f"({c1['p_byte_differ']:.2e} bytes); vs the fp32 rebuild rounded to BF16: {c2['p_differ']:.2e} "
              f"({c2['p_byte_differ']:.2e} bytes)  [{'PASS' if c2['p_byte_differ'] < 1e-4 else 'FAIL'}: < 1e-4 once rounded to BF16]", flush=True)

if __name__ == "__main__":
    master = sys.argv[1]
    assert master in MODELS, f"usage: diff_fp8.py <{' | '.join(MODELS)}>"
    run(master)

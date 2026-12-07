# Committed formats: an equiprobable 8-bit codebook (EQ8) against E4M3 block-FP8, on the neuron-quality pipeline
# (neuron_quality.py, master_rotation.py, fp4a8.py, imported unchanged). Quality (relative weight MSE, KL to the BF16
# master) and compressibility of the stored codes (entropy per code, marginal and conditional). Write-up: README.md.
#
# Formats, on every nn.Linear inside the decoder blocks (q, k, v, o, gate, up, down; not the LM head or embeddings):
#   e4m3       block-FP8, 128 x 128 weight tiles, the M1a recipe through llm-compressor exactly as neuron_quality.quantise
#              (RTN: data-free; GPTQ: 1024 x 8192, dampening 0.01, deployed calibration, torch.manual_seed(0)). The codes
#              are the stored float8_e4m3fn bytes of the compressed checkpoint.
#   eq8pooled  EQ8 with the declared codebook: per 128 x 128 tile the scale s = RMS of the tile (FP32); 256 levels at the
#              quantiles (k + 1/2) / 256, k = 0..255, of the pooled tile-normalised weights w / s of all decoder linears
#              of this model and transform (a 2^22-bin histogram on [-128, 128], linear interpolation in the bin);
#              nearest-level rounding; dequantised value level * s rounded to BF16 (the pipeline's BF16 GEMMs).
#   eq8n01     the same with the levels at the quantiles of N(0, 1) (ndtri((k + 1/2) / 256)).
# GPTQ for EQ8: fp4a8.gptq_model unchanged (layer-sequential, shared Hessians per input), its per-group quantiser
# swapped for gptq_eq8 below (same algorithm as fp4a8.gptq_mxfp4, EQ8 nearest-level, tile scales from the weights before
# GPTQ); calibration through the transformed model with per-token FP8 activations (deployed), as the FP8 GPTQ rows.
# Activations of every decoder linear input: dynamic per-token FP8 E4M3 (amax / 448), as neuron_quality's FP8 W8A8;
# kl_a16 is the same model with BF16 activations.
#
# Usage (from the repository root, PYTHONPATH=.; GPU runs need POE_SCRATCH, one H100 and 200-250 GB RAM):
#   python memory_challenges/committed_formats/quality.py rows <master> <kinds> <formats> <quants> <tiny|small|full> [tag]
#   python memory_challenges/committed_formats/quality.py selftest                  CPU: EQ8 quantiser, GPTQ on the grid, entropy estimators
#   python memory_challenges/committed_formats/quality.py table <model short>       CPU: tables with bootstrap CIs from the rows
import os, sys, json, time, math, glob, hashlib, subprocess, contextlib
HERE = os.path.dirname(os.path.abspath(__file__)); ROT = os.path.dirname(HERE)
sys.path.insert(0, ROT)
import torch

OUT = os.environ.get("CB8_OUT_DIR", f"{HERE}/results")
TILE = 128
NBINS, ZMAX = 2 ** 22, 128.0      # codebook fit: |w / RMS| <= sqrt(16384) = 128 within a 128 x 128 tile
LN2 = math.log(2.0)
FORMATS = ("e4m3", "eq8pooled", "eq8n01")

# ---------------- EQ8 ----------------
def tile_rms(W):
    # per 128 x 128 tile RMS of W (out, in), float32 -> (out / 128, in / 128)
    o, i = W.shape
    return W.float().reshape(o // TILE, TILE, i // TILE, TILE).pow(2).mean((1, 3)).sqrt().clamp_min(1e-30)

def expand(S, o, i):
    # tile scales (o / 128, i / 128) -> per element (o, i)
    return S.repeat_interleave(TILE, 0).repeat_interleave(TILE, 1)[:o, :i]

def eq8_rtn(W, levels):
    # nearest-level EQ8 of W (out, in): (codes uint8, dequantised float32 level * s, tile scales)
    S = tile_rms(W); Se = expand(S, *W.shape); mids = (levels[1:] + levels[:-1]) / 2
    codes = torch.bucketize(W.float() / Se, mids)
    return codes.to(torch.uint8), levels[codes] * Se, S

def n01_levels(device="cpu"):
    k = torch.arange(256, dtype=torch.float64)
    return torch.special.ndtri((k + 0.5) / 256).float().to(device)

def levels_from_hist(h):
    # 256 quantiles (k + 1/2) / 256 of the histogram h (NBINS bins on [-ZMAX, ZMAX]), linear within a bin; float64 CPU
    h = h.double().cpu(); cdf = torch.cat([torch.zeros(1, dtype=torch.float64), h.cumsum(0)]) / h.sum()
    edges = torch.linspace(-ZMAX, ZMAX, NBINS + 1, dtype=torch.float64)
    p = (torch.arange(256, dtype=torch.float64) + 0.5) / 256
    j = torch.searchsorted(cdf, p, right=True).clamp(1, NBINS)               # cdf[j - 1] <= p < cdf[j]
    c0, c1 = cdf[j - 1], cdf[j]
    t = ((p - c0) / (c1 - c0).clamp_min(1e-300)).clamp(0, 1)
    return edges[j - 1] + t * (edges[j] - edges[j - 1])

@torch.no_grad()
def fit_pooled(model, names):
    # the declared codebook: quantiles of the pooled tile-normalised weights of every decoder linear (exact integer counts)
    h = torch.zeros(NBINS, dtype=torch.int64, device="cuda"); n = 0; zmax = 0.0
    for nm in names:
        W = model.get_submodule(nm).weight.float(); z = W / expand(tile_rms(W), *W.shape)
        zmax = max(zmax, z.abs().max().item())
        idx = ((z.flatten().double() + ZMAX) * (NBINS / (2 * ZMAX))).floor().long().clamp_(0, NBINS - 1)
        h += torch.bincount(idx, minlength=NBINS); n += z.numel(); del W, z, idx
    lv = levels_from_hist(h)
    return lv.float(), dict(fit="pooled tile-RMS-normalised weights, all decoder linears", n_weights=n, max_abs_z=zmax,
                            bins=NBINS, range=[-ZMAX, ZMAX])

# ---------------- GPTQ with EQ8 (fp4a8.gptq_model's quantiser swapped) ----------------
EQ = {}                           # the active codebook (levels, mids) and the scales of the last GPTQ call
GPTQ_FALLBACKS = []

@torch.no_grad()
def gptq_eq8(W, H, damp=0.01, block=32, lazy=128, return_scales=False):
    # fp4a8.gptq_mxfp4 with EQ8 instead of MXFP4: tile (128 x 128) RMS scales from W before GPTQ; columns quantised
    # nearest-level in order, error propagated with the inverse Hessian's Cholesky factor; lazy batches of 128 columns
    # (one tile column). Input channels never seen get H_ii = 1. Returns (out, per-row tile scales (out, in / 128))
    lv, mids = EQ["levels"], EQ["mids"]; lazy = TILE
    W, H = W.float().clone(), H.clone(); n = W.shape[-1]
    Srow = tile_rms(W).repeat_interleave(TILE, 0)                            # (out, in / 128)
    diag = torch.diagonal(H); diag[diag == 0] = 1.0; d0 = diag.mean().item()
    for k in (1, 5, 25):                                                     # fp4a8 has no fallback; recorded if used
        try:
            Hd = H.clone(); torch.diagonal(Hd).add_(k * damp * d0)
            Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(Hd)), upper=True).float()
            if k > 1: GPTQ_FALLBACKS.append(k * damp); print(f"GPTQ EQ8: factorisation needed damping {k * damp:g}", flush=True)
            break
        except torch.linalg.LinAlgError: continue
    else: raise RuntimeError("GPTQ EQ8: Hessian factorisation failed at 1x, 5x, 25x damping")
    del H, Hd
    out = torch.empty_like(W)
    for i1 in range(0, n, lazy):
        i2 = min(i1 + lazy, n); W1, Hi = W[:, i1:i2].clone(), Hinv[i1:i2, i1:i2]; Err = torch.empty_like(W1)
        s = Srow[:, i1 // TILE]
        for i in range(i2 - i1):
            q = lv[torch.bucketize(W1[:, i] / s, mids)] * s
            out[:, i1 + i] = q
            Err[:, i] = (W1[:, i] - q) / Hi[i, i]
            W1[:, i:] -= Err[:, i, None] * Hi[None, i, i:]
        W[:, i2:] -= Err @ Hinv[i1:i2, i2:]
    EQ["last_S"] = Srow
    return (out, Srow) if return_scales else out

def on_grid(Wq):
    # replaces fp4a8.mxfp4 inside gptq_model's check: Wq snapped to the EQ8 grid with the last call's scales
    Se = EQ["last_S"].repeat_interleave(TILE, 1)
    return EQ["levels"][torch.bucketize(Wq / Se, EQ["mids"])] * Se

@contextlib.contextmanager
def eq8_in_fp4a8(levels):
    from common import fp4a8 as FA
    EQ.update(levels=levels, mids=(levels[1:] + levels[:-1]) / 2)
    saved = FA.gptq_mxfp4, FA.mxfp4
    FA.gptq_mxfp4, FA.mxfp4 = gptq_eq8, on_grid
    try: yield FA
    finally: FA.gptq_mxfp4, FA.mxfp4 = saved

# ---------------- entropy of the codes ----------------
def H(counts, axis=-1):
    # plug-in entropy in bits along axis, and the Miller-Madow correction term (nonzero bins - 1) / (2 n ln 2)
    c = counts.double(); n = c.sum(axis, keepdim=True)
    p = c / n.clamp_min(1)
    h = -(p * torch.where(p > 0, p.log2(), torch.zeros_like(p))).sum(axis)
    mm = ((c > 0).sum(axis).double() - 1).clamp_min(0) / (2 * n.squeeze(axis).clamp_min(1) * LN2)
    return h, mm

@torch.no_grad()
def code_stats(codes, table):
    # codes (out, in) uint8 on the GPU; table: the 256 code values (E4M3 decoded, or the EQ8 levels), without scales.
    # Returns bits per code: marginal; given the 128 x 128 tile (Miller-Madow, table cost not charged); given the left
    # neighbour in the row (input dimension); given the upper neighbour in the column; given a local-scale bucket of the
    # 128-code row segment / column segment inside the tile (bucket = round(4 log2 RMS of its code values)), plus the
    # cost of the buckets (their entropy per segment / 128). Every conditional is the plug-in H(ctx, c) - H(ctx) with
    # Miller-Madow corrections, per tensor.
    o, i = codes.shape; c = codes.long(); r = {}
    hist = torch.bincount(c.flatten(), minlength=256); h, mm = H(hist); r["marginal"] = (h + mm).item(); r["hist"] = hist
    tid = (torch.arange(o, device=c.device)[:, None] // TILE) * (i // TILE) + torch.arange(i, device=c.device)[None] // TILE
    th = torch.bincount((tid * 256 + c).flatten(), minlength=(o // TILE) * (i // TILE) * 256).reshape(-1, 256)
    h, mm = H(th); r["tile"] = (h + mm).mean().item()
    def cond(ctx, nctx, x):
        j = torch.bincount((ctx * 256 + x).flatten(), minlength=nctx * 256).reshape(nctx, 256)
        hj, mj = H(j.flatten()); hc, mc = H(j.sum(1))
        return (hj + mj - hc - mc).item()
    r["left"] = cond(c[:, :-1], 256, c[:, 1:]); r["up"] = cond(c[:-1], 256, c[1:])
    v = table[c].float()
    def seg(rms):
        b = (4 * torch.log2(rms.clamp_min(2.0 ** -40))).round().clamp(-128, 127).long() + 128
        return b
    br = seg(v.reshape(o, i // TILE, TILE).pow(2).mean(-1).sqrt())                       # (o, i / 128)
    hb, mb = H(torch.bincount(br.flatten(), minlength=256))
    r["rowseg"] = cond(br.repeat_interleave(TILE, 1), 256, c) + (hb + mb).item() / TILE
    bc = seg(v.reshape(o // TILE, TILE, i).pow(2).mean(1).sqrt())                       # (o / 128, i)
    hb, mb = H(torch.bincount(bc.flatten(), minlength=256))
    r["colseg"] = cond(bc.repeat_interleave(TILE, 0), 256, c) + (hb + mb).item() / TILE
    return r

CTX = ("marginal", "tile", "left", "up", "rowseg", "colseg")

def e4m3_table(device):
    t = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    return torch.nan_to_num(t, nan=0.0).to(device)

# ---------------- rows ----------------
def provenance():
    from common import master_rotation as MR
    commit = subprocess.run(["git", "-C", ROT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    st = subprocess.run(["git", "-C", ROT, "status", "--porcelain", "committed_formats/quality.py"], capture_output=True, text=True).stdout.strip()
    sha = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()
    p = torch.cuda.get_device_properties(0)
    return dict(commit=commit, script="memory_challenges/committed_formats/quality.py", script_status=st or "committed", script_sha256=sha,
                job=MR.JOB, gpu=f"{p.name} {getattr(p, 'uuid', '')}", host=os.uname().nodename, torch=torch.__version__)

def short_type(name): return name.rsplit(".", 1)[-1]

@torch.no_grad()
def analyse(model, names, codes, tables, pre):
    # per tensor and pooled: entropies (code_stats) and relative weight MSE of the BF16 weights in the model against the
    # weights before quantisation
    per, pooled_hist = {}, torch.zeros(256, dtype=torch.int64, device="cuda")
    acc = {k: 0.0 for k in CTX}; N = 0; e2 = w2 = 0.0; types = {}
    for nm in names:
        c = codes[nm].cuda(); st = code_stats(c, tables[nm].cuda()); n = c.numel()
        W0 = pre[nm].cuda().double(); Wq = model.get_submodule(nm).weight.double()
        de, dw = (Wq - W0).pow(2).sum().item(), W0.pow(2).sum().item()
        pooled_hist += st.pop("hist"); per[nm] = dict(n=n, rel_mse=de / dw, **{k: round(st[k], 5) for k in CTX})
        for k in CTX: acc[k] += st[k] * n
        N += n; e2 += de; w2 += dw
        t = types.setdefault(short_type(nm), dict(n=0, e2=0.0, w2=0.0, **{k: 0.0 for k in CTX}))
        t["n"] += n; t["e2"] += de; t["w2"] += dw
        for k in CTX: t[k] += st[k] * n
        del c, W0, Wq
    h, mm = H(pooled_hist)
    ent = dict(pooled_marginal=(h + mm).item(), **{f"per_tensor_{k}": acc[k] / N for k in CTX})
    ent["best_conditional"] = min(ent[f"per_tensor_{k}"] for k in CTX if k != "marginal")
    ent["best_context"] = min((k for k in CTX if k != "marginal"), key=lambda k: ent[f"per_tensor_{k}"])
    by_type = {t: dict(n=v["n"], rel_mse=v["e2"] / v["w2"], **{k: v[k] / v["n"] for k in CTX}) for t, v in types.items()}
    return dict(rel_mse=e2 / w2, n_codes=N, entropy=ent, by_type=by_type, per_tensor=per,
                code_hist=pooled_hist.cpu().tolist())

def row_key(r): return (r["model"], r["fmt"], r["quant"], r["kind"], r["budget"])

def run_rows(master, kinds, fmts, quants, budget_name, tag):
    from common import master_rotation as MR, neuron_quality as NQ
    t0 = time.time(); MR.need_scratch(); prov = provenance(); budget = NQ.BUDGETS[budget_name]
    rows_path = f"{OUT}/rows/{MR.short(master)}__{tag or 'job' + MR.JOB}.jsonl"
    bkey = lambda q: f"{budget[0]}x{budget[1]}" if q == "gptq" else None
    done = {row_key(r) for f in glob.glob(f"{OUT}/rows/*.jsonl") for r in MR.read_jsonl(f)}
    todo = [(k, q, f) for k in kinds for q in quants for f in fmts
            if not (q == "gptq" and f == "eq8n01") and (master, f, q, k, bkey(q)) not in done]
    print(f"{master}: {len(todo)} rows to run (rows already logged are skipped): {todo}; {prov}", flush=True)
    if not todo: return
    if any(f == "e4m3" for _, _, f in todo):
        MR.setup_llmcompressor(f"{OUT}/logs/{MR.short(master)}__{MR.JOB}.llmcompressor.log"); NQ.robust_factorisation()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(master); chunks = MR.wikitext_chunks(tok, MR.SEQ_LEN)
    m = MR.load_master(master); ref = MR.cache_logits(m, chunks)
    state = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}; d = m.config.hidden_size; del m; MR.free()
    Q = MR.haar_orthogonal(d, MR.SEED0)
    cal = NQ.cal_tokens(tok, budget) if any(q == "gptq" and f.startswith("eq8") for _, q, f in todo) else None
    books = {}
    for kind, quant, fmt in todo:
        t1 = time.time(); MR.HESSIAN_RETRIES[0] = 0; NQ.FALLBACKS.clear(); GPTQ_FALLBACKS.clear()
        m, T = NQ.build(master, state, kind, Q); n_int = m.config.intermediate_size
        names = MR.quantised_linears(m)
        pre = {nm: m.get_submodule(nm).weight.detach().to("cpu", copy=True) for nm in names}
        book = None
        if fmt.startswith("eq8"):
            if fmt == "eq8n01": lv, meta = n01_levels("cuda"), dict(fit="N(0,1) quantiles (k + 1/2) / 256")
            else:
                if kind not in books: books[kind] = fit_pooled(m, names)
                lv, meta = books[kind]; lv = lv.cuda()
                path = f"{OUT}/codebooks/{MR.short(master)}__{kind}.json"
                if os.path.exists(path):
                    old = torch.tensor(json.load(open(path))["levels"])
                    print(f"  declared codebook {path}: max |level - refit| {(old - lv.cpu()).abs().max().item():.2e}", flush=True)
                else:
                    os.makedirs(os.path.dirname(path), exist_ok=True)
                    json.dump(dict(model=master, kind=kind, levels=lv.cpu().tolist(), **meta, **prov), open(path, "w"))
            book = dict(name=fmt[3:], levels=lv.cpu().tolist(), **meta)
        NQ.ACT["fmt"] = "fp8tok"                                             # deployed calibration (GPTQ), FP8 activations
        codes, tables = {}, {}; check = dict(what="weights in the model vs BF16(stored codes x scales)", mismatch=0)
        if fmt == "e4m3":
            if quant == "gptq": torch.manual_seed(NQ.FP8_CAL_SEED)
            m, stored = MR.quantise_model(m, MR.FP8_BLOCK_SCHEME, ["lm_head"], 0.01, tok, budget if quant == "gptq" else None,
                                          keep=names)
            m = NQ.install(m, T); tab = e4m3_table("cpu")
            for nm in names:
                codes[nm] = stored[nm]["weight"].view(torch.uint8); tables[nm] = tab
                deq = MR.fp8_values(stored[nm], "weight_scale").to(torch.bfloat16)     # reloaded weights = code * scale?
                check["mismatch"] += (deq != m.get_submodule(nm).weight.data).sum().item(); del deq
            del stored
        elif quant == "rtn":
            check = None
            for nm in names:
                mod = m.get_submodule(nm); c, Wq, _ = eq8_rtn(mod.weight.data, lv)
                mod.weight.data = Wq.to(mod.weight.dtype).contiguous(); codes[nm] = c.cpu(); tables[nm] = lv.cpu(); del c, Wq
        else:                                                                # EQ8 GPTQ
            sc = {}
            with eq8_in_fp4a8(lv) as FA: FA.gptq_model(m, cal, scales=sc)
            mids = (lv[1:] + lv[:-1]) / 2
            for nm in names:                                                 # codes from the BF16 weights, checked exact
                Wb = m.get_submodule(nm).weight.data; Se = sc[nm].cuda().repeat_interleave(TILE, 1)
                c = torch.bucketize(Wb.float() / Se, mids)
                check["mismatch"] += ((lv[c] * Se).to(Wb.dtype) != Wb).sum().item()
                codes[nm] = c.to(torch.uint8).cpu(); tables[nm] = lv.cpu(); del c, Se
        an = analyse(m, names, codes, tables, pre); del codes, pre; MR.free()
        NQ.ACT["fmt"] = "bf16"; _, kl16, klw16 = NQ.evaluate(m, ref, chunks, all_chunks=False)
        NQ.ACT["fmt"] = "fp8tok"; ppl, kl, klw = NQ.evaluate(m, ref, chunks)
        mm = MR.model_from_state(master, state); klall = NQ.evaluate_all(m, mm, chunks); del mm; MR.free()
        rec = dict(model=master, fmt=fmt, quant=quant, kind=kind, transform=NQ.describe(kind, n_int),
                   format={"e4m3": "E4M3 block-FP8, 128x128 tiles, scale amax/448 (llm-compressor, M1a recipe)",
                           "eq8pooled": "EQ8: 256 equiprobable levels (declared: pooled quantiles of this model), 128x128 tile RMS scale (FP32)",
                           "eq8n01": "EQ8: 256 levels at N(0,1) quantiles, 128x128 tile RMS scale (FP32)"}[fmt],
                   linears="every nn.Linear in the decoder blocks (q, k, v, o, gate, up, down); LM head and embeddings BF16",
                   activations="dynamic per-token FP8 E4M3 (amax/448) on every decoder linear input; kl_a16: BF16",
                   residual_seed=None if kind == "unrot" else MR.SEED0,
                   neuron_seed=NQ.NSEED if kind not in ("unrot", "resid") else None,
                   budget=bkey(quant), cal_set=f"{MR.CAL_DATASET} shuffle(seed=0)" if quant == "gptq" else None,
                   cal_mode="deployed (per-token FP8 activations)" if quant == "gptq" else None,
                   dampening=0.01 if quant == "gptq" else None,
                   fp8_cal_seed=NQ.FP8_CAL_SEED if fmt == "e4m3" and quant == "gptq" else None,
                   hessian_fallbacks=(list(NQ.FALLBACKS) if fmt == "e4m3" else list(GPTQ_FALLBACKS)) if quant == "gptq" else None,
                   codebook=book, code_check=check,
                   data=f"wikitext-2-raw-v1 test, {MR.SEQ_LEN}-token windows: kl on the first {MR.KL_CHUNKS}, ppl and kl_all on all {len(chunks)}",
                   ppl=ppl, kl=kl, kl_a16=kl16, kl_all=sum(klall) / len(klall), kl_windows=klw, kl_a16_windows=klw16,
                   kl_all_windows=klall, kl_all_vs_cached_first16=max(abs(a - b) for a, b in zip(klall, klw)),
                   **an, seconds=round(time.time() - t1), **prov)
        MR.log(rows_path, rec); e = an["entropy"]
        print(f"ROW {MR.short(master)} {kind:9s} {fmt:9s} {quant:4s} H marg {e['pooled_marginal']:.4f} / per-tensor "
              f"{e['per_tensor_marginal']:.4f}  best cond {e['best_conditional']:.4f} ({e['best_context']})  rel MSE "
              f"{an['rel_mse']:.3e}  KL {kl:.5f} (FP8 acts) {kl16:.5f} (BF16 acts)  KL all {rec['kl_all']:.5f}  ppl {ppl:.3f}  "
              f"{rec['seconds']}s", flush=True)
        del m, T; MR.free()
    print(f"done in {time.time() - t0:.0f}s", flush=True)

# ---------------- self-test (CPU) ----------------
def selftest():
    torch.manual_seed(0)
    lv = n01_levels(); W = torch.randn(256, 384) * 0.02
    c, Wq, S = eq8_rtn(W, lv)
    best = (W[..., None] / expand(S, 256, 384)[..., None] - lv).abs().argmin(-1)
    assert torch.equal(c.long(), best), "eq8_rtn is not nearest-level"
    # histogram fit of N(0,1) samples recovers the N(0,1) levels
    z = torch.randn(4_000_000, dtype=torch.float64)
    h = torch.bincount(((z + ZMAX) * (NBINS / (2 * ZMAX))).floor().long().clamp(0, NBINS - 1), minlength=NBINS)
    fit = levels_from_hist(h); err = (fit - lv.double()).abs()
    print(f"selftest: pooled fit on 4M N(0,1) samples vs ndtri levels: max |d| central 250 {err[3:-3].max():.4f}, all {err.max():.4f}")
    assert err[3:-3].max() < 0.02
    # GPTQ: identity Hessian = RTN; on-grid input unchanged; better than RTN on correlated inputs
    EQ.update(levels=lv, mids=(lv[1:] + lv[:-1]) / 2)
    Wg = torch.randn(256, 256); X = torch.randn(2048, 256) @ torch.randn(256, 256); Hx = (X.T @ X).double()
    r = eq8_rtn(Wg, lv)[1]
    assert torch.equal(gptq_eq8(Wg, torch.eye(256, dtype=torch.float64)), r), "identity Hessian: GPTQ != RTN"
    q = gptq_eq8(Wg, Hx); assert torch.equal(on_grid(q), q), "GPTQ output off the grid"
    err = lambda A: ((X @ (Wg - A).T) ** 2).sum().item()
    print(f"selftest: GPTQ / RTN output error {err(q) / err(r):.3f}"); assert err(q) < err(r)
    # entropy: uniform iid codes ~ 8 bits in every context; a two-scale row mixture is caught by rowseg
    u = torch.randint(0, 256, (512, 1024), dtype=torch.uint8); st = code_stats(u, lv)
    print("selftest: uniform codes " + ", ".join(f"{k} {st[k]:.4f}" for k in CTX))
    assert all(abs(st[k] - 8) < 0.02 for k in CTX if k not in ("rowseg", "colseg")) and st["rowseg"] < 8.06
    Wm = torch.randn(512, 1024) * torch.where(torch.rand(512, 1) < 0.5, 0.3, 1.5)
    cm = eq8_rtn(Wm, lv)[0]; st = code_stats(cm, lv)
    print("selftest: two-scale rows " + ", ".join(f"{k} {st[k]:.4f}" for k in CTX))
    assert st["rowseg"] < st["marginal"] - 0.3
    print("selftest passed")

# ---------------- tables (CPU) ----------------
def table(model):
    import numpy as np
    from common.neuron_quality_tables import boot
    R = {}
    for f in sorted(glob.glob(f"{OUT}/rows/{model}__*.jsonl")):
        for l in open(f):
            r = json.loads(l); R[(r["fmt"], r["quant"], r["kind"])] = r
    print(f"### {model}: EQ8 vs E4M3 block-FP8, per-token FP8 activations\n")
    print("bits/code: pooled marginal; per-tensor marginal; best conditional (context); saving = 1 - H/8 of the best. "
          "KL146 = mean KL over all windows [95% bootstrap CI, B = 10000]; vs E4M3 = paired CI of the per-window difference.\n")
    print("| transform | format | quant | H pooled | H per-tensor | H cond (ctx) | saving | rel. MSE | kl16 / kl_a16 | KL146 | vs E4M3 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for kind in ("resid", "hadamard", "kron", "block32", "block128", "block256", "unrot"):
        for quant in ("rtn", "gptq"):
            for fmt in FORMATS:
                r = R.get((fmt, quant, kind))
                if not r: continue
                e = r["entropy"]; m, lo, hi = boot(r["kl_all_windows"]); b = R.get(("e4m3", quant, kind))
                vs = ""
                if b and fmt != "e4m3":
                    dm, dl, dh = boot(r["kl_all_windows"], b["kl_all_windows"]); vs = f"{dm:+.4f} [{dl:+.4f}, {dh:+.4f}] ({100 * dm / b['kl_all']:+.0f}%)"
                print(f"| {kind} | {fmt} | {quant} | {e['pooled_marginal']:.3f} | {e['per_tensor_marginal']:.3f} | "
                      f"{e['best_conditional']:.3f} ({e['best_context']}) | {100 * (1 - e['best_conditional'] / 8):.1f}% | "
                      f"{r['rel_mse']:.2e} | {r['kl']:.4f} / {r['kl_a16']:.4f} | {m:.4f} [{lo:.4f}, {hi:.4f}] | {vs} |")
    print("\nAll contexts (per-tensor, bits/code): marginal / tile / left / up / rowseg / colseg\n")
    for (fmt, quant, kind), r in sorted(R.items(), key=str):
        e = r["entropy"]
        print(f"- {kind} {fmt} {quant}: " + " / ".join(f"{e['per_tensor_' + k]:.3f}" for k in CTX)
              + "; by type marginal: " + ", ".join(f"{t} {v['marginal']:.3f}" for t, v in r["by_type"].items())
              + "; by type rel MSE: " + ", ".join(f"{t} {v['rel_mse']:.1e}" for t, v in r["by_type"].items()))

if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "selftest": selftest()
    elif cmd == "table": table(sys.argv[2])
    elif cmd == "rows":
        master, kinds, fmts, quants, budget = sys.argv[2:7]; tag = sys.argv[7] if len(sys.argv) > 7 else ""
        assert all(f in FORMATS for f in fmts.split(",")) and all(q in ("rtn", "gptq") for q in quants.split(","))
        run_rows(master, kinds.split(","), fmts.split(","), quants.split(","), budget, tag)
    else: raise SystemExit(__doc__)

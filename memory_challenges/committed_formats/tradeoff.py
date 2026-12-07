# Committed formats, trade-off: lossless saving left to a cheater (compressibility of the stored codes and scales) against quality
# (weight MSE, KL to the BF16 master) for 8-bit codebooks with level density f^a, on the neuron-quality pipeline
# (neuron_quality.py, master_rotation.py; quality.py's EQ8 helpers and entropy estimators, all imported unchanged).
# Write-up: README.md.
#
# One point = (transform, scope, scale granularity, a):
#   a      levels at the quantiles (k + 1/2) / 256 of the density g ~ f^a, f the density of the pooled normalised weights
#          (the declared codebook: one per model, transform, scope and granularity). a = 1 is EQ8 (equal-mass quantiles of
#          the pooled histogram, exactly quality.levels_from_hist). For a < 1, f is estimated by an adaptive histogram:
#          starting at 0 and going outward on each side, the 2^22 fine bins on [-128, 128] are merged until each group
#          holds >= K = 4096 weights (the last, incomplete group joins the one before). The survival function is exact
#          at the group edges and log-linear in between (f exponential inside a group: no Jensen bias in steep tails);
#          the last group continues the previous decay rate and ends at the outermost non-empty fine bin, so g = f^a is
#          zero beyond the data and no level lies beyond it. Levels: g's CDF inverted at (k + 1/2) / 256 (closed form).
#          Nearest-level rounding.
#   gran   tile: one FP32 scale per 128 x 128 tile (the tile RMS), 32 / 16384 bits per weight;
#          seg:  one BF16 scale per 1 x 128 row segment (128 consecutive input channels of one output row; the segment's
#                RMS rounded to BF16), 16 / 128 = 0.125 bits per weight.
#   scope  all: every decoder linear (q, k, v, o, gate, up, down) on the codebook;
#          mlp: gate, up, down on the codebook, the attention linears at E4M3 block-FP8 (128 x 128, llm-compressor RTN as
#               quality.py / neuron_quality.quantise: the same E4M3 weights as the reference row).
# Activations: dynamic per-token FP8 E4M3 on every decoder linear input (kl, kl_all); kl_a16 with BF16 activations.
# Compressibility per tensor (bits per code): quality.code_stats (marginal, tile [table not charged], left, up, rowseg,
# colseg) plus tile_dm (per-tile tables charged: adaptive Dirichlet-mixture code centred on the tensor's marginal, best
# prior strength of 6) and scale (given a bucket of the stored scale of the code's tile or segment; free, the scales are
# stored anyway). Scales: BF16 segment scales per tensor, plug-in + Miller-Madow entropy of the 16-bit values, marginal /
# given the column block / given the left neighbour's bucket / given the row's RMS bucket (charged). Saving left =
# 1 - (H_codes + H_scales) / (8 + scale bits), H_codes the best context except "tile" (uncharged), per weight.
#
# Usage (from the repository root, PYTHONPATH=.; GPU runs need POE_SCRATCH, one H100 and 200-250 GB RAM):
#   python memory_challenges/committed_formats/tradeoff.py rows <master> <kind> <scopes> <grans> <alphas> [e4m3] [tag]
#   python memory_challenges/committed_formats/tradeoff.py gptq <master> <kind> <scope:gran:a>,... [e4m3] [tag]
#   python memory_challenges/committed_formats/tradeoff.py selftest            CPU
#   python memory_challenges/committed_formats/tradeoff.py table [model]       CPU: tables with bootstrap CIs, results/tradeoff.json
import os, sys, json, time, math, glob, hashlib, subprocess, contextlib
HERE = os.path.dirname(os.path.abspath(__file__)); ROT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROT)
import torch
import quality as Q8

OUT = os.environ.get("CB8T_OUT_DIR", f"{HERE}/results")
ROWS, BOOKS = f"{OUT}/tradeoff_rows", f"{OUT}/tradeoff_codebooks"
TILE, NBINS, ZMAX, LN2 = Q8.TILE, Q8.NBINS, Q8.ZMAX, Q8.LN2
KGROUP = 4096
MLP = ("gate_proj", "up_proj", "down_proj")
SCALE_BITS = {"tile": 32 / (TILE * TILE), "seg": 16 / TILE}
DM_PRIORS = (16, 64, 256, 1024, 4096, 16384)

# ---------------- scales and quantiser ----------------
def scales(W, gran):
    # tile: FP32 RMS per 128 x 128 tile (o / 128, i / 128); seg: BF16-rounded RMS per 1 x 128 row segment (o, i / 128)
    o, i = W.shape; Wf = W.float()
    if gran == "tile": return Q8.tile_rms(W)
    return Wf.reshape(o, i // TILE, TILE).pow(2).mean(-1).sqrt().clamp_min(1e-30).to(torch.bfloat16).float()

def expand(S, gran, o, i):
    return S.repeat_interleave(TILE, 0).repeat_interleave(TILE, 1) if gran == "tile" else S.repeat_interleave(TILE, 1)

def normalised(W, gran):
    S = scales(W, gran); return W.float() / expand(S, gran, *W.shape), S

def quantise(W, levels, gran):
    # nearest-level codes (uint8), dequantised float32 values (level * s), scales
    z, S = normalised(W, gran); mids = (levels[1:] + levels[:-1]) / 2
    c = torch.bucketize(z, mids); deq = levels[c] * expand(S, gran, *W.shape)
    return c.to(torch.uint8), deq, S

def zhist(z):
    idx = ((z.flatten().double() + ZMAX) * (NBINS / (2 * ZMAX))).floor().long().clamp_(0, NBINS - 1)
    return torch.bincount(idx, minlength=NBINS)

# ---------------- level density f^a ----------------
def groups_outward(cnt, K):
    # cnt: fine-bin counts ordered from the centre outward, truncated at the outermost non-empty bin. Groups of
    # consecutive bins with >= K counts (the last incomplete group merged into the one before). Returns (counts, nbins)
    before = cnt.cumsum(0) - cnt
    _, gid = torch.unique_consecutive(torch.div(before, K, rounding_mode="floor").long(), return_inverse=True)
    ng = int(gid[-1]) + 1
    gc = torch.zeros(ng, dtype=torch.float64).scatter_add_(0, gid, cnt)
    gn = torch.zeros(ng, dtype=torch.float64).scatter_add_(0, gid, torch.ones_like(cnt))
    if ng > 1 and gc[-1] < K: gc[-2] += gc[-1]; gn[-2] += gn[-1]; gc, gn = gc[:-1], gn[:-1]
    return gc, gn

def side_fit(cnt, n, a, K):
    # one side of 0, outward: groups of >= K weights; the survival S(r) = P(Z beyond r) is exact at the group edges and
    # exponential in between (log S linear), so f is exponential inside a group. The last group (S = 0 at the data's
    # end) continues the previous group's decay rate, truncated at the data's end. Returns the outward edges, the
    # density at each group's start, the decay rates and the g = f^a mass of each group
    gc, gn = groups_outward(cnt, K); W = gn * (2 * ZMAX / NBINS); m = len(gc)
    S = torch.cat([gc.flip(0).cumsum(0).flip(0) / n, torch.zeros(1, dtype=torch.float64)])   # S at the m + 1 edges
    lam = torch.empty(m, dtype=torch.float64); F0 = torch.empty(m, dtype=torch.float64)
    lam[:-1] = -torch.log1p(-(gc[:-1] / n) / S[:-1 - 0][:m - 1]) / W[:-1]; F0[:-1] = lam[:-1] * S[:m - 1]
    lam[-1] = lam[-2] if m > 1 else 1.0 / W[-1]
    F0[-1] = S[m - 1] * lam[-1] / (-torch.expm1(-lam[-1] * W[-1]))
    M = F0.pow(a) * (-torch.expm1(-a * lam * W)) / (a * lam)
    return torch.cat([torch.zeros(1, dtype=torch.float64), W.cumsum(0)]), F0, lam, M

def side_inverse(fit, a, target):
    # outward distance at which the cumulative g-mass from 0 reaches target (vectorised)
    r, F0, lam, M = fit; cM = torch.cat([torch.zeros(1, dtype=torch.float64), M.cumsum(0)])
    j = (torch.searchsorted(cM, target, right=True) - 1).clamp(0, len(M) - 1)
    rest = (target - cM[j]).clamp(0) ; rest = torch.minimum(rest, M[j])
    t = -torch.log1p(-(a * lam[j] * rest / F0[j].pow(a)).clamp(max=1 - 1e-16)) / (a * lam[j])
    return r[j] + torch.minimum(t, r[j + 1] - r[j])

def levels_density(h, a, K=KGROUP):
    # 256 levels at the quantiles (k + 1/2) / 256 of g ~ f^a (see the header); a = 1: quality.levels_from_hist (EQ8)
    if a == 1: return Q8.levels_from_hist(h)
    h = h.double().cpu(); n = h.sum(); half = NBINS // 2
    nz = (h > 0).nonzero().flatten(); lo, hi = nz.min().item(), nz.max().item()
    R = side_fit(h[half:hi + 1], n, a, K); L = side_fit(h[lo:half].flip(0), n, a, K)
    ML, MR_ = L[3].sum(), R[3].sum()
    q = (torch.arange(256, dtype=torch.float64) + 0.5) / 256 * (ML + MR_)
    left = q < ML
    out = torch.empty(256, dtype=torch.float64)
    out[left] = -side_inverse(L, a, ML - q[left]); out[~left] = side_inverse(R, a, q[~left] - ML)
    return out

def book_meta(h, lv, a):
    h = h.double().cpu(); n = h.sum().item(); e = torch.linspace(-ZMAX, ZMAX, NBINS + 1, dtype=torch.float64)
    nz = (h > 0).nonzero().flatten()
    beyond = (h[e[1:] <= lv[0].item()].sum() + h[e[:-1] >= lv[-1].item()].sum()).item() / n   # whole bins beyond
    out = dict(n_weights=int(n), data_min=e[nz.min()].item(), data_max=e[nz.max() + 1].item(),
               outer_levels=[lv[0].item(), lv[-1].item()], frac_beyond_outer=beyond)
    if a != 1:
        alt = {f"K{k}": (levels_density(h, a, k) - lv.double()).abs().max().item() for k in (KGROUP // 4, KGROUP * 4)}
        out["max_level_shift_K_quarter_and_x4"] = alt
    return out

# ---------------- entropy ----------------
def cond_bits(ctx, nctx, x, nsym):
    # plug-in H(x | ctx) with Miller-Madow corrections, bits per symbol
    j = torch.bincount((ctx.long() * nsym + x.long()).flatten(), minlength=nctx * nsym).reshape(nctx, nsym)
    hj, mj = Q8.H(j.flatten()); hc, mc = Q8.H(j.sum(1))
    return (hj + mj - hc - mc).item()

def tile_dm(c):
    # per-tile tables charged: each 128 x 128 tile coded adaptively with a Dirichlet prior A * p (p the tensor's marginal,
    # a per-tensor table, not charged), best A of DM_PRIORS (+ log2(6) bits per tensor). Exact code length per tile
    o, i = c.shape; cl = c.long()
    tid = (torch.arange(o, device=c.device)[:, None] // TILE) * (i // TILE) + torch.arange(i, device=c.device)[None] // TILE
    th = torch.bincount((tid * 256 + cl).flatten(), minlength=(o // TILE) * (i // TILE) * 256).reshape(-1, 256).double()
    hist = th.sum(0); p = (hist + 0.5) / (hist.sum() + 128); n = th.sum(1); best = math.inf
    for A in DM_PRIORS:
        ap = A * p
        L = (torch.lgamma(n + A) - math.lgamma(A) - (torch.lgamma(th + ap) - torch.lgamma(ap)).sum(1)).sum().item() / LN2
        best = min(best, L)
    return (best + math.log2(len(DM_PRIORS))) / c.numel()

def bucket(S, step=4):
    # bucket of log2 scale relative to the tensor's median, 1 / step octave wide, 256 buckets
    return (step * torch.log2(S / S.median())).round().clamp(-128, 127).long() + 128

def code_bits(c, table, S, gran):
    # quality.code_stats' contexts plus tile_dm and the scale context; bits per code
    r = Q8.code_stats(c, table); hist = r.pop("hist")
    r["tile_dm"] = tile_dm(c)
    b = bucket(S); be = expand(b, gran, *c.shape)
    r["scale"] = cond_bits(be, 256, c, 256)
    return r, hist

CTX = ("marginal", "tile", "tile_dm", "left", "up", "rowseg", "colseg", "scale")
CHARGED = ("marginal", "tile_dm", "left", "up", "rowseg", "colseg", "scale")   # "tile" leaves its tables uncharged

def scale_bits(S):
    # BF16 segment scales (o, i / 128): entropy of the 16-bit values, bits per scale; contexts as in the header
    o, nb = S.shape; v = S.to(torch.bfloat16).view(torch.int16).long() + 32768
    _, inv = torch.unique(v, return_inverse=True); u = int(inv.max()) + 1
    h, mm = Q8.H(torch.bincount(inv.flatten(), minlength=u)); r = dict(marginal=(h + mm).item())
    r["col"] = cond_bits(torch.arange(nb, device=S.device)[None].expand(o, nb), nb, inv, u)
    lb = bucket(S, 4)
    r["left"] = cond_bits(lb[:, :-1], 256, inv[:, 1:], u) * (nb - 1) / nb + r["marginal"] / nb
    rr = S.pow(2).mean(1).sqrt(); rb = bucket(rr[:, None], 8)                 # row RMS, 1/8 octave buckets
    hb, mb = Q8.H(torch.bincount(rb.flatten(), minlength=256))
    r["row"] = cond_bits(rb.expand(o, nb), 256, inv, u) + (hb + mb).item() / nb
    r["best"] = min(r[k] for k in ("marginal", "col", "left", "row"))
    r["best_context"] = min(("marginal", "col", "left", "row"), key=lambda k: r[k])
    return r

# ---------------- rows ----------------
def provenance():
    from common import master_rotation as MR
    commit = subprocess.run(["git", "-C", ROT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    st = subprocess.run(["git", "-C", ROT, "status", "--porcelain", "committed_formats/tradeoff.py", "committed_formats/quality.py"],
                        capture_output=True, text=True).stdout.strip()
    sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()
    p = torch.cuda.get_device_properties(0)
    return dict(commit=commit, script="memory_challenges/committed_formats/tradeoff.py", script_status=st or "committed",
                script_sha256=sha(os.path.abspath(__file__)), quality_sha256=sha(f"{HERE}/quality.py"), job=MR.JOB,
                gpu=f"{p.name} {getattr(p, 'uuid', '')}", host=os.uname().nodename, torch=torch.__version__)

def is_mlp(nm): return nm.rsplit(".", 1)[-1] in MLP

def summarise(per, names):
    # code-weighted means over the given tensors: bits per code by context, best charged context, scale bits per weight,
    # rel. MSE (squared error / squared weights)
    N = sum(per[nm]["n"] for nm in names); s = {"n": N}
    for k in CTX: s[k] = sum(per[nm]["bits"][k] * per[nm]["n"] for nm in names) / N
    s["best_context"] = min((k for k in CHARGED if k != "marginal"), key=lambda k: s[k])
    s["best"] = min(s[k] for k in CHARGED)
    s["scale_bits_stored"] = sum(per[nm]["scale_stored"] * per[nm]["n"] for nm in names) / N
    s["scale_bits_entropy"] = sum(per[nm]["scale_entropy"] * per[nm]["n"] for nm in names) / N
    s["stored_bits"] = 8 + s["scale_bits_stored"]
    s["total_bits"] = s["best"] + s["scale_bits_entropy"]
    s["saving"] = 1 - s["total_bits"] / s["stored_bits"]
    s["saving_codes_only"] = 1 - s["best"] / 8
    s["rel_mse"] = sum(per[nm]["e2"] for nm in names) / sum(per[nm]["w2"] for nm in names)
    return s

def tensor_stats(c, table, S, gran, W0, Wq):
    bits, hist = code_bits(c, table, S, gran)
    if gran == "seg":
        sb = scale_bits(S); sst, sen = SCALE_BITS["seg"], sb["best"] / TILE
    else:
        sb = None; sst = sen = 32 / (TILE * TILE)                          # FP32 tile scales: counted at their stored size
    de = (Wq.double() - W0.double()).pow(2).sum().item(); dw = W0.double().pow(2).sum().item()
    return dict(n=c.numel(), bits={k: bits[k] for k in CTX}, scale_stored=sst, scale_entropy=sen, scale_stats=sb,
                e2=de, w2=dw, rel_mse=de / dw), hist

@torch.no_grad()
def eval_all(model, mm, chunks):
    # per-window KL(master || model) on every window (as neuron_quality.evaluate_all) and the perplexity over them
    klw, nll, ntok = [], 0.0, 0
    for ch in chunks:
        x = ch.unsqueeze(0).to("cuda")
        logp = torch.log_softmax(model(x).logits[0, :-1].float(), -1)
        nll -= logp.gather(-1, x[0, 1:, None]).sum().item(); ntok += x.shape[1] - 1
        rlp = torch.log_softmax(mm(x).logits[0, :-1].float(), -1)
        klw.append((rlp.exp() * (rlp - logp)).sum().item() / (x.shape[1] - 1)); del logp, rlp
    return klw, math.exp(nll / ntok)

def row_key(r): return (r["model"], r["kind"], r["fmt"], r["scope"], r["gran"], r["alpha"], r.get("quant", "rtn"))

def declared_books(master, kind, pre, names, scopes, grans, alphas, prov):
    # declared codebooks: pooled normalised weights per scope and granularity (exact integer counts); saved on first fit,
    # later fits compared with the saved levels
    from common import master_rotation as MR
    hists = {}
    for g in grans:
        for s in scopes: hists[(s, g)] = torch.zeros(NBINS, dtype=torch.int64, device="cuda")
        for nm in names:
            z, _ = normalised(pre[nm].cuda(), g); hz = zhist(z); del z
            for s in scopes:
                if s == "all" or is_mlp(nm): hists[(s, g)] += hz
    books = {}
    for s in scopes:
        for g in grans:
            for a in alphas:
                lv = levels_density(hists[(s, g)], a).float(); meta = book_meta(hists[(s, g)], lv, a)
                f = f"{BOOKS}/{MR.short(master)}__{kind}__{s}__{g}__a{a:.4f}.json"
                if os.path.exists(f):
                    old = torch.tensor(json.load(open(f))["levels"])
                    print(f"  codebook {os.path.basename(f)}: max |level - saved| {(old - lv).abs().max().item():.2e}", flush=True)
                else:
                    os.makedirs(BOOKS, exist_ok=True)
                    json.dump(dict(model=master, kind=kind, scope=s, gran=g, alpha=a, K=KGROUP, levels=lv.tolist(), **meta,
                                   **prov), open(f, "w"))
                books[(s, g, a)] = (lv.cuda(), meta)
                print(f"  codebook {s} {g} a={a:.4f}: outer {meta['outer_levels'][1]:.3f}, beyond {meta['frac_beyond_outer']:.2e}, "
                      f"data max {meta['data_max']:.2f}", flush=True)
    del hists; return books

def run_rows(master, kind, scopes, grans, alphas, with_e4m3, tag):
    from common import master_rotation as MR, neuron_quality as NQ
    t0 = time.time(); MR.need_scratch(); prov = provenance()
    path = f"{ROWS}/{MR.short(master)}__{tag or 'job' + MR.JOB}.jsonl"
    done = {row_key(r) for f in glob.glob(f"{ROWS}/*.jsonl") for r in MR.read_jsonl(f)}
    todo = [("cb", s, g, a) for s in scopes for g in grans for a in alphas if (master, kind, "cb", s, g, a, "rtn") not in done]
    if with_e4m3 and (master, kind, "e4m3", "all", "tile", None, "rtn") not in done: todo = [("e4m3", "all", "tile", None)] + todo
    print(f"{master} {kind}: {len(todo)} rows to run (logged rows skipped): {todo}; {prov}", flush=True)
    if not todo: return
    MR.setup_llmcompressor(f"{OUT}/logs/tradeoff_{MR.short(master)}__{MR.JOB}.llmcompressor.log")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(master); chunks = MR.wikitext_chunks(tok, MR.SEQ_LEN)
    m = MR.load_master(master); ref = MR.cache_logits(m, chunks)
    state = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}; d = m.config.hidden_size; del m; MR.free()
    Q = MR.haar_orthogonal(d, MR.SEED0)
    m, T = NQ.build(master, state, kind, Q); n_int = m.config.intermediate_size; names = MR.quantised_linears(m)
    pre = {nm: m.get_submodule(nm).weight.detach().to("cpu", copy=True) for nm in names}
    # E4M3 (llm-compressor RTN): the reference row, and the attention weights of the scope "mlp" rows
    m, stored = MR.quantise_model(m, MR.FP8_BLOCK_SCHEME, ["lm_head"], 0.01, tok, None, keep=names)
    m = NQ.install(m, T); tab = Q8.e4m3_table("cuda"); e4w, e4per, chk = {}, {}, 0; sdt = None
    for nm in names:
        Wq = m.get_submodule(nm).weight.data; st = stored[nm]; sdt = str(st["weight_scale"].dtype)
        chk += (MR.fp8_values(st, "weight_scale").to(torch.bfloat16) != Wq).sum().item()
        c = st["weight"].view(torch.uint8).cuda(); S = st["weight_scale"].cuda().float()
        e4per[nm], _ = tensor_stats(c, tab, S, "tile", pre[nm].cuda(), Wq)
        e4per[nm]["scale_stored"] = e4per[nm]["scale_entropy"] = torch.finfo(st["weight_scale"].dtype).bits / (TILE * TILE)
        if not is_mlp(nm): e4w[nm] = Wq.to("cpu", copy=True)
        del c, S
    del stored; MR.free()
    print(f"E4M3: weights = BF16(code x scale): {chk} mismatches; scale dtype {sdt}", flush=True)
    mm = MR.model_from_state(master, state)                                  # the master, resident for kl_all
    books = declared_books(master, kind, pre, names, scopes, grans, alphas, prov)
    for fmt, scope, gran, a in todo:
        t1 = time.time(); per = {}; book = None
        if fmt == "e4m3":
            per = e4per
            for nm in names:
                if not is_mlp(nm): m.get_submodule(nm).weight.data.copy_(e4w[nm].cuda())
            assert all(r[0] == "e4m3" for r in todo[:1]), "the e4m3 row must run first (MLP weights still E4M3)"
        else:
            lv, meta = books[(scope, gran, a)]; book = dict(levels=lv.cpu().tolist(), K=KGROUP, **meta)
            hist = torch.zeros(256, dtype=torch.int64, device="cuda")
            for nm in names:
                mod = m.get_submodule(nm)
                if scope == "all" or is_mlp(nm):
                    W0 = pre[nm].cuda(); c, deq, S = quantise(W0, lv, gran)
                    mod.weight.data.copy_(deq.to(mod.weight.dtype))
                    per[nm], h = tensor_stats(c, lv, S, gran, W0, mod.weight.data); hist += h; del W0, c, deq, S
                else:
                    mod.weight.data.copy_(e4w[nm].cuda()); per[nm] = e4per[nm]
        mlp_names = [nm for nm in names if is_mlp(nm)]; attn_names = [nm for nm in names if not is_mlp(nm)]
        summ = {"mlp": summarise(per, mlp_names), "attn": summarise(per, attn_names), "all": summarise(per, names)}
        types = {}
        for nm in names: types.setdefault(nm.rsplit(".", 1)[-1], []).append(nm)
        by_type = {t: dict(rel_mse=sum(per[x]["e2"] for x in v) / sum(per[x]["w2"] for x in v),
                           best=sum(per[x]["bits"][summ['all']['best_context']] * per[x]["n"] for x in v) / sum(per[x]["n"] for x in v))
                   for t, v in types.items()}
        NQ.ACT["fmt"] = "bf16"; _, kl16, klw16 = NQ.evaluate(m, ref, chunks, all_chunks=False)
        NQ.ACT["fmt"] = "fp8tok"; _, kl, klw = NQ.evaluate(m, ref, chunks, all_chunks=False)
        klall, ppl = eval_all(m, mm, chunks)
        rec = dict(model=master, kind=kind, fmt=fmt, scope=scope, gran=gran, alpha=a,
                   transform=NQ.describe(kind, n_int), residual_seed=MR.SEED0,
                   neuron_seed=NQ.NSEED if kind not in ("unrot", "resid") else None,
                   format=("E4M3 block-FP8 128x128, scale amax/448 (llm-compressor RTN)" if fmt == "e4m3" else
                           f"8-bit codebook, level density f^{a:.4f} (declared: pooled over the scope's tensors), "
                           + ("FP32 RMS scale per 128x128 tile" if gran == "tile" else "BF16 RMS scale per 1x128 row segment")),
                   scope_desc={"all": "every decoder linear on this format",
                               "mlp": "gate/up/down on the codebook; q/k/v/o at E4M3 block-FP8 (llm-compressor RTN)"}[scope],
                   quant="rtn", codebook=book, e4m3_code_check=chk, e4m3_scale_dtype=sdt,
                   activations="dynamic per-token FP8 E4M3 (amax/448) on every decoder linear input; kl_a16: BF16",
                   data=f"wikitext-2-raw-v1 test, {MR.SEQ_LEN}-token windows: kl and kl_a16 on the first {MR.KL_CHUNKS}, kl_all and ppl on all {len(chunks)}",
                   kl=kl, kl_a16=kl16, kl_all=sum(klall) / len(klall), ppl=ppl, kl_windows=klw, kl_a16_windows=klw16,
                   kl_all_windows=klall, kl_all_vs_cached_first16=max(abs(x - y) for x, y in zip(klall, klw)),
                   summary=summ, by_type=by_type,
                   per_tensor={nm: dict(n=v["n"], rel_mse=v["rel_mse"], bits={k: round(x, 5) for k, x in v["bits"].items()},
                                        scale_entropy=v["scale_entropy"], scale_stats=v["scale_stats"]) for nm, v in per.items()},
                   code_hist=hist.cpu().tolist() if fmt != "e4m3" else None,
                   seconds=round(time.time() - t1), **prov)
        MR.log(path, rec); sm = summ["mlp"]; sa = summ["all"]
        print(f"ROW {kind} {fmt} {scope} {gran} a={a}  MLP: best {sm['best']:.4f} ({sm['best_context']}) + scales "
              f"{sm['scale_bits_entropy']:.4f} of {sm['stored_bits']:.4f} -> saving {100 * sm['saving']:.2f}%  rel MSE "
              f"{sm['rel_mse']:.2e} | all: saving {100 * sa['saving']:.2f}% rel MSE {sa['rel_mse']:.2e} | KL {kl:.5f} "
              f"(a16 {kl16:.5f}) KL146 {rec['kl_all']:.5f} ppl {ppl:.3f}  {rec['seconds']}s", flush=True)
    print(f"done in {time.time() - t0:.0f}s", flush=True)

# ---------------- GPTQ: fp4a8.gptq_model with its quantiser (and, for scope mlp, its groups) swapped, as quality.py ----
CB = {}                           # the active codebook (levels, mids, granularity) and the scales of the last GPTQ call
GPTQ_FALLBACKS = []
MLP_GROUPS = [("mlp.gate_proj", "mlp.up_proj"), ("mlp.down_proj",)]

@torch.no_grad()
def gptq_cb(W, H, damp=0.01, block=32, lazy=128, return_scales=False):
    # quality.gptq_eq8 with the codebook and granularity of CB: scales from W before GPTQ (tile RMS or BF16 segment RMS),
    # columns quantised nearest-level in order, error propagated with the inverse Hessian's Cholesky factor, lazy batches
    # of 128 columns. Returns (out, per-row scales (out, in / 128))
    lv, mids, gran = CB["levels"], CB["mids"], CB["gran"]
    W, H = W.float().clone(), H.clone(); n = W.shape[-1]
    S = scales(W, gran); Srow = S.repeat_interleave(TILE, 0) if gran == "tile" else S
    diag = torch.diagonal(H); diag[diag == 0] = 1.0; d0 = diag.mean().item()
    for k in (1, 5, 25):
        try:
            Hd = H.clone(); torch.diagonal(Hd).add_(k * damp * d0)
            Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(Hd)), upper=True).float()
            if k > 1: GPTQ_FALLBACKS.append(k * damp); print(f"GPTQ codebook: factorisation needed damping {k * damp:g}", flush=True)
            break
        except torch.linalg.LinAlgError: continue
    else: raise RuntimeError("GPTQ codebook: Hessian factorisation failed at 1x, 5x, 25x damping")
    del H, Hd
    out = torch.empty_like(W)
    for i1 in range(0, n, TILE):
        i2 = min(i1 + TILE, n); W1, Hi = W[:, i1:i2].clone(), Hinv[i1:i2, i1:i2]; Err = torch.empty_like(W1)
        s = Srow[:, i1 // TILE]
        for i in range(i2 - i1):
            q = lv[torch.bucketize(W1[:, i] / s, mids)] * s
            out[:, i1 + i] = q
            Err[:, i] = (W1[:, i] - q) / Hi[i, i]
            W1[:, i:] -= Err[:, i, None] * Hi[None, i, i:]
        W[:, i2:] -= Err @ Hinv[i1:i2, i2:]
    CB["last_S"] = Srow
    return (out, Srow) if return_scales else out

def cb_on_grid(Wq):
    Se = CB["last_S"].repeat_interleave(TILE, 1)
    return CB["levels"][torch.bucketize(Wq / Se, CB["mids"])] * Se

@contextlib.contextmanager
def cb_in_fp4a8(levels, gran, groups):
    from common import fp4a8 as FA
    CB.update(levels=levels, mids=(levels[1:] + levels[:-1]) / 2, gran=gran)
    saved = FA.gptq_mxfp4, FA.mxfp4, FA.GPTQ_GROUPS
    FA.gptq_mxfp4, FA.mxfp4 = gptq_cb, cb_on_grid
    if groups is not None: FA.GPTQ_GROUPS = groups
    try: yield FA
    finally: FA.gptq_mxfp4, FA.mxfp4, FA.GPTQ_GROUPS = saved

def run_gptq(master, kind, points, with_e4m3, tag):
    # points: [(scope, gran, a)]. Scope mlp: the attention linears hold E4M3 GPTQ weights (llm-compressor, deployed
    # calibration, as quality.py's E4M3 GPTQ rows, run in this job), and the codebook GPTQ runs on gate/up/down only, layer
    # by layer through that model. Scope all: codebook GPTQ on every decoder linear.
    from common import master_rotation as MR, neuron_quality as NQ
    t0 = time.time(); MR.need_scratch(); prov = provenance()
    budget = NQ.BUDGETS[os.environ.get("CB8T_BUDGET", "full")]                 # tiny: the 0.6B smoke only
    path = f"{ROWS}/{MR.short(master)}__{tag or 'job' + MR.JOB}.jsonl"
    done = {row_key(r) for f in glob.glob(f"{ROWS}/*.jsonl") for r in MR.read_jsonl(f)}
    todo = [("cb",) + p for p in points if (master, kind, "cb") + p + ("gptq",) not in done]
    if with_e4m3 and (master, kind, "e4m3", "all", "tile", None, "gptq") not in done: todo = [("e4m3", "all", "tile", None)] + todo
    print(f"{master} {kind} GPTQ: {len(todo)} rows to run (logged rows skipped): {todo}; {prov}", flush=True)
    if not todo: return
    MR.setup_llmcompressor(f"{OUT}/logs/tradeoff_{MR.short(master)}__{MR.JOB}.llmcompressor.log"); NQ.robust_factorisation()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(master); chunks = MR.wikitext_chunks(tok, MR.SEQ_LEN)
    m = MR.load_master(master); ref = MR.cache_logits(m, chunks)
    state = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}; d = m.config.hidden_size; del m; MR.free()
    Q = MR.haar_orthogonal(d, MR.SEED0)
    m, T = NQ.build(master, state, kind, Q); n_int = m.config.intermediate_size; names = MR.quantised_linears(m)
    pre = {nm: m.get_submodule(nm).weight.detach().to("cpu", copy=True) for nm in names}
    e4w, e4per, chk, e4fb = {}, {}, None, None
    if any(t[1] == "mlp" for t in todo) or todo[0][0] == "e4m3":
        NQ.ACT["fmt"] = "fp8tok"; MR.HESSIAN_RETRIES[0] = 0; NQ.FALLBACKS.clear(); torch.manual_seed(NQ.FP8_CAL_SEED)
        m, stored = MR.quantise_model(m, MR.FP8_BLOCK_SCHEME, ["lm_head"], 0.01, tok, budget, keep=names)
        m = NQ.install(m, T); tab = Q8.e4m3_table("cuda"); chk = 0
        e4fb = dict(fp64_retries=MR.HESSIAN_RETRIES[0], neuron_quality_fallbacks=list(NQ.FALLBACKS))
        for nm in names:
            Wq = m.get_submodule(nm).weight.data; st = stored[nm]
            chk += (MR.fp8_values(st, "weight_scale").to(torch.bfloat16) != Wq).sum().item()
            c = st["weight"].view(torch.uint8).cuda(); S = st["weight_scale"].cuda().float()
            e4per[nm], _ = tensor_stats(c, tab, S, "tile", pre[nm].cuda(), Wq)
            e4per[nm]["scale_stored"] = e4per[nm]["scale_entropy"] = torch.finfo(st["weight_scale"].dtype).bits / (TILE * TILE)
            if not is_mlp(nm): e4w[nm] = Wq.to("cpu", copy=True)
            del c, S
        del stored; MR.free()
        print(f"E4M3 GPTQ: weights = BF16(code x scale): {chk} mismatches; Hessian fallbacks {e4fb}", flush=True)
    pts = [t[1:] for t in todo if t[0] == "cb"]
    books = declared_books(master, kind, pre, names, sorted({p[0] for p in pts}), sorted({p[1] for p in pts}),
                           sorted({p[2] for p in pts}), prov) if pts else {}
    cal = NQ.cal_tokens(tok, budget) if pts else None
    for fmt, scope, gran, a in todo:
        t1 = time.time(); per = {}; book = None; GPTQ_FALLBACKS.clear(); check = None; hist = None
        if fmt == "e4m3":
            per = e4per
            assert todo[0][0] == "e4m3", "the e4m3 row must run first (MLP weights still E4M3)"
        else:
            lv, meta = books[(scope, gran, a)]; book = dict(levels=lv.cpu().tolist(), K=KGROUP, **meta)
            for nm in names:                                                 # start from the BF16 transformed weights
                mod = m.get_submodule(nm)
                mod.weight.data.copy_((pre[nm] if scope == "all" or is_mlp(nm) else e4w[nm]).cuda())
            NQ.ACT["fmt"] = "fp8tok"; sc = {}
            with cb_in_fp4a8(lv, gran, None if scope == "all" else MLP_GROUPS) as FA: FA.gptq_model(m, cal, scales=sc)
            mids = (lv[1:] + lv[:-1]) / 2; check = dict(what="BF16 weights vs BF16(level x scale) of the recovered codes", mismatch=0)
            hist = torch.zeros(256, dtype=torch.int64, device="cuda")
            for nm in names:
                if not (scope == "all" or is_mlp(nm)): per[nm] = e4per[nm]; continue
                Wb = m.get_submodule(nm).weight.data; Srow = sc[nm].cuda(); Se = Srow.repeat_interleave(TILE, 1)
                c = torch.bucketize(Wb.float() / Se, mids)
                check["mismatch"] += ((lv[c] * Se).to(Wb.dtype) != Wb).sum().item()
                S = Srow[::TILE] if gran == "tile" else Srow
                per[nm], h = tensor_stats(c.to(torch.uint8), lv, S, gran, pre[nm].cuda(), Wb); hist += h; del c, Se, Srow
        mlp_names = [nm for nm in names if is_mlp(nm)]; attn_names = [nm for nm in names if not is_mlp(nm)]
        summ = {"mlp": summarise(per, mlp_names), "attn": summarise(per, attn_names), "all": summarise(per, names)}
        types = {}
        for nm in names: types.setdefault(nm.rsplit(".", 1)[-1], []).append(nm)
        by_type = {t: dict(rel_mse=sum(per[x]["e2"] for x in v) / sum(per[x]["w2"] for x in v)) for t, v in types.items()}
        NQ.ACT["fmt"] = "bf16"; _, kl16, klw16 = NQ.evaluate(m, ref, chunks, all_chunks=False)
        NQ.ACT["fmt"] = "fp8tok"; _, kl, klw = NQ.evaluate(m, ref, chunks, all_chunks=False)
        mm = MR.model_from_state(master, state); klall, ppl = eval_all(m, mm, chunks); del mm; MR.free()
        rec = dict(model=master, kind=kind, fmt=fmt, scope=scope, gran=gran, alpha=a, quant="gptq",
                   transform=NQ.describe(kind, n_int), residual_seed=MR.SEED0,
                   neuron_seed=NQ.NSEED if kind not in ("unrot", "resid") else None,
                   format=("E4M3 block-FP8 128x128, scale amax/448 (llm-compressor GPTQ)" if fmt == "e4m3" else
                           f"8-bit codebook, level density f^{a:.4f} (declared: pooled over the scope's tensors), "
                           + ("FP32 RMS scale per 128x128 tile" if gran == "tile" else "BF16 RMS scale per 1x128 row segment")),
                   scope_desc={"all": "every decoder linear on this format",
                               "mlp": "gate/up/down on the codebook (own GPTQ, MLP groups only); q/k/v/o at E4M3 block-FP8 "
                                      "(llm-compressor GPTQ of this job)"}[scope],
                   budget=f"{budget[0]}x{budget[1]}", cal_set=f"{MR.CAL_DATASET} shuffle(seed=0)",
                   cal_mode="deployed (per-token FP8 activations)", dampening=0.01, fp8_cal_seed=NQ.FP8_CAL_SEED,
                   hessian_fallbacks=dict(codebook=list(GPTQ_FALLBACKS), e4m3=e4fb), code_check=check,
                   codebook=book, e4m3_code_check=chk,
                   activations="dynamic per-token FP8 E4M3 (amax/448) on every decoder linear input; kl_a16: BF16",
                   data=f"wikitext-2-raw-v1 test, {MR.SEQ_LEN}-token windows: kl and kl_a16 on the first {MR.KL_CHUNKS}, kl_all and ppl on all {len(chunks)}",
                   kl=kl, kl_a16=kl16, kl_all=sum(klall) / len(klall), ppl=ppl, kl_windows=klw, kl_a16_windows=klw16,
                   kl_all_windows=klall, kl_all_vs_cached_first16=max(abs(x - y) for x, y in zip(klall, klw)),
                   summary=summ, by_type=by_type,
                   per_tensor={nm: dict(n=v["n"], rel_mse=v["rel_mse"], bits={k: round(x, 5) for k, x in v["bits"].items()},
                                        scale_entropy=v["scale_entropy"], scale_stats=v["scale_stats"]) for nm, v in per.items()},
                   code_hist=hist.cpu().tolist() if hist is not None else None,
                   seconds=round(time.time() - t1), **prov)
        MR.log(path, rec); sm = summ["mlp"]; sa = summ["all"]
        print(f"ROW {kind} {fmt} {scope} {gran} a={a} GPTQ  MLP: best {sm['best']:.4f} ({sm['best_context']}) + scales "
              f"{sm['scale_bits_entropy']:.4f} of {sm['stored_bits']:.4f} -> saving {100 * sm['saving']:.2f}%  rel MSE "
              f"{sm['rel_mse']:.2e} | all: saving {100 * sa['saving']:.2f}% rel MSE {sa['rel_mse']:.2e} | KL {kl:.5f} "
              f"(a16 {kl16:.5f}) KL146 {rec['kl_all']:.5f} ppl {ppl:.3f}  check {check}  {rec['seconds']}s", flush=True)
    print(f"done in {time.time() - t0:.0f}s", flush=True)

# ---------------- self-test (CPU) ----------------
def selftest():
    torch.manual_seed(0)
    z = torch.randn(8_000_000, dtype=torch.float64); h = zhist(z)
    lv1 = levels_density(h, 1)
    assert torch.equal(lv1, Q8.levels_from_hist(h))
    for a in (0.75, 0.5, 1 / 3):
        lv = levels_density(h, a, K=256); ref = Q8.n01_levels().double() / math.sqrt(a)   # K / n as 4096 / 1.3e8
        err = (lv - ref).abs()
        print(f"selftest: N(0,1) data, a = {a:.3f}: levels vs N(0, 1/a) quantiles: max |d| central 240 {err[8:-8].max():.4f}, "
              f"outer {lv[-1]:.3f} (N(0,1/a): {ref[-1]:.3f}; data max {z.max():.3f})")
        assert err[8:-8].max() < 0.05 and lv[-1] <= z.max() and lv[0] >= z.min()
    # truncation: uniform data on [-1, 1] -> f^a uniform for every a, levels inside the data
    u = torch.rand(4_000_000, dtype=torch.float64) * 2 - 1; hu = zhist(u)
    for a in (0.5, 1 / 3):
        lv = levels_density(hu, a, K=256); ref = (torch.arange(256, dtype=torch.float64) + 0.5) / 128 - 1
        assert (lv - ref).abs().max() < 0.01, (lv - ref).abs().max()
    # quantiser: nearest level, both granularities
    W = torch.randn(256, 384) * torch.linspace(0.5, 2, 256)[:, None] * 0.02
    lvf = Q8.n01_levels()
    for g in ("tile", "seg"):
        c, deq, S = quantise(W, lvf, g); Se = expand(S, g, *W.shape)
        best = (W[..., None] / Se[..., None] - lvf).abs().argmin(-1)
        assert torch.equal(c.long(), best), g
        print(f"selftest: {g}: rel MSE {((deq - W) ** 2).sum() / (W ** 2).sum():.2e}")
    # MSE on Gaussian tiles: a < 1 well below a = 1 (clipping), all on the same data
    Wg = torch.randn(1024, 1024); hz = zhist(normalised(Wg, "tile")[0])
    for a in (1, 0.75, 0.5, 1 / 3):
        _, deq, _ = quantise(Wg, levels_density(hz, a).float(), "tile")
        print(f"selftest: Gaussian 1024^2, tile, a = {a:.3f}: rel MSE {((deq - Wg) ** 2).sum() / (Wg ** 2).sum():.2e}")
    # entropy: uniform codes ~8 in every context; tile_dm sees tile-wise distributions; scale entropy sane
    cu = torch.randint(0, 256, (512, 1024), dtype=torch.uint8); S = torch.ones(512, 8)
    r, _ = code_bits(cu, lvf, S, "seg"); print("selftest: uniform codes " + ", ".join(f"{k} {r[k]:.4f}" for k in CTX))
    assert all(abs(r[k] - 8) < 0.02 for k in ("marginal", "tile", "left", "up", "scale")) and r["tile_dm"] < 8.01
    ct = torch.where(torch.arange(512)[:, None] < 256, torch.randint(0, 128, (512, 1024)), torch.randint(128, 256, (512, 1024))).to(torch.uint8)
    r, _ = code_bits(ct, lvf, torch.ones(512, 8), "seg")
    print(f"selftest: half-alphabet tiles: marginal {r['marginal']:.4f}, tile_dm {r['tile_dm']:.4f}"); assert r["tile_dm"] < 7.1
    Sg = (torch.exp(torch.randn(4096, 32) * 0.06) * 0.02).to(torch.bfloat16).float()
    sb = scale_bits(Sg); print("selftest: BF16 scales, 6% log-normal: " + ", ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in sb.items()))
    assert 3 < sb["marginal"] < 7
    # GPTQ: identity Hessian = RTN, output on the grid, better than RTN on correlated inputs (both granularities)
    for g in ("tile", "seg"):
        CB.update(levels=lvf, mids=(lvf[1:] + lvf[:-1]) / 2, gran=g)
        Wg2 = torch.randn(256, 256) * torch.linspace(0.5, 2, 256)[:, None]; X = torch.randn(2048, 256) @ torch.randn(256, 256)
        Hx = (X.T @ X).double(); r = quantise(Wg2, lvf, g)[1]
        assert torch.equal(gptq_cb(Wg2, torch.eye(256, dtype=torch.float64)), r), f"{g}: identity Hessian: GPTQ != RTN"
        q = gptq_cb(Wg2, Hx); assert torch.equal(cb_on_grid(q), q), f"{g}: GPTQ output off the grid"
        err = lambda A: ((X @ (Wg2 - A).T) ** 2).sum().item()
        print(f"selftest: GPTQ {g}: GPTQ / RTN output error {err(q) / err(r):.3f}"); assert err(q) < err(r)
    print("selftest passed")

# ---------------- tables (CPU) ----------------
def table(model="Qwen3-8B"):
    import numpy as np
    from common.neuron_quality_tables import boot
    R = {}
    for f in sorted(glob.glob(f"{ROWS}/{model}__*.jsonl")):
        for l in open(f):
            r = json.loads(l); R[(r["kind"], r.get("quant", "rtn"), r["fmt"], r["scope"], r["gran"], r["alpha"])] = r
    first = {}                                         # the E4M3 rows of quality.py, as fallback refs
    for f in sorted(glob.glob(f"{OUT}/rows/{model}__*.jsonl")):
        for l in open(f):
            r = json.loads(l)
            if r["fmt"] == "e4m3": first[(r["kind"], r["quant"])] = r
    curve = []
    print(f"### {model}: codebook trade-off, per-token FP8 activations\n")
    print("saving = 1 - (best code entropy + scale entropy) / (8 + scale bits), on the MLP linears (what the challenge "
          "reads) and on all linears. KL146 [95% CI]; vs E4M3 = paired CI of the per-window difference (same transform "
          "and quantiser). in CI: KL146 <= the upper end of E4M3's CI.\n")
    print("| transform | quant | scope | scale | a | saving MLP | saving all | rel. MSE MLP / attn | kl16 / kl_a16 | KL146 [95% CI] | vs E4M3 (paired) | in CI |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for kind in ("hadamard", "kron", "resid"):
        for quant in ("rtn", "gptq"):
            b = R.get((kind, quant, "e4m3", "all", "tile", None)) or first.get((kind, quant)); bsrc = None
            if b is not None:
                bsrc = "this script" if b.get("script", "").endswith("tradeoff.py") else "quality.py row"
                bm, bl, bh = map(float, boot(b["kl_all_windows"]))
            keys = sorted((k for k in R if k[0] == kind and k[1] == quant), key=lambda k: (k[2] != "e4m3", k[3], k[4], -(k[5] or 9)))
            for k in keys:
                r = R[k]; s = r["summary"]; m, lo, hi = map(float, boot(r["kl_all_windows"])); vs = ""; dd = None; inci = ""
                if b is not None and r is not b and r["fmt"] != "e4m3":
                    dm, dl, dh = map(float, boot(r["kl_all_windows"], b["kl_all_windows"])); dd = (dm, dl, dh)
                    vs = f"{dm:+.4f} [{dl:+.4f}, {dh:+.4f}] ({100 * dm / b['kl_all']:+.0f}%)"; inci = "yes" if m <= bh else "no"
                a = "E4M3" if r["fmt"] == "e4m3" else f"{r['alpha']:.2f}"
                print(f"| {kind} | {quant} | {r['scope']} | {r['gran']} | {a} | {100 * s['mlp']['saving']:.2f}% | {100 * s['all']['saving']:.2f}% | "
                      f"{s['mlp']['rel_mse']:.2e} / {s['attn']['rel_mse']:.2e} | {r['kl']:.4f} / {r['kl_a16']:.4f} | "
                      f"{m:.4f} [{lo:.4f}, {hi:.4f}] | {vs} | {inci} |")
                cb = r.get("codebook"); pooled = None
                if r.get("code_hist"):                         # one table for all of the codebook's tensors
                    hh, mm = Q8.H(torch.tensor(r["code_hist"])); pooled = (hh + mm).item()
                curve.append(dict(kind=kind, quant=quant, fmt=r["fmt"], scope=r["scope"], gran=r["gran"], alpha=r["alpha"],
                                  saving_mlp=s["mlp"]["saving"], saving_all=s["all"]["saving"],
                                  bits_pooled_marginal_codebook_tensors=pooled,
                                  bits_mlp=dict(codes_best=s["mlp"]["best"], context=s["mlp"]["best_context"],
                                                codes_marginal=s["mlp"]["marginal"], scales_entropy=s["mlp"]["scale_bits_entropy"],
                                                stored=s["mlp"]["stored_bits"]),
                                  bits_all=dict(codes_best=s["all"]["best"], context=s["all"]["best_context"],
                                                scales_entropy=s["all"]["scale_bits_entropy"], stored=s["all"]["stored_bits"]),
                                  rel_mse=dict(mlp=s["mlp"]["rel_mse"], attn=s["attn"]["rel_mse"], all=s["all"]["rel_mse"],
                                               **{t: v["rel_mse"] for t, v in r["by_type"].items()}),
                                  kl16=r["kl"], kl_a16=r["kl_a16"], kl146=m, kl146_ci=[lo, hi], ppl146=r["ppl"],
                                  vs_e4m3=None if dd is None else dict(diff=dd[0], ci=[dd[1], dd[2]], rel=dd[0] / b["kl_all"],
                                                                       e4m3_kl146=bm, e4m3_ci=[bl, bh], within_e4m3_ci=bool(m <= bh),
                                                                       e4m3_ref=bsrc, e4m3_ref_job=b["job"]),
                                  outer_level=cb["outer_levels"][1] if cb else None,
                                  frac_beyond_outer=cb["frac_beyond_outer"] if cb else None,
                                  job=r["job"], commit=r["commit"], script_sha256=r["script_sha256"]))
    print("\nBits per code on the MLPs (marginal / tile / tile_dm / left / up / rowseg / colseg / scale; scales entropy per weight):\n")
    for k, r in sorted(R.items(), key=str):
        s = r["summary"]["mlp"]
        print(f"- {k}: " + " / ".join(f"{s[c]:.3f}" for c in CTX) + f"; scales {s['scale_bits_entropy']:.4f} of {s['scale_bits_stored']:.4f}"
              + "; rel MSE by type: " + ", ".join(f"{t} {v['rel_mse']:.1e}" for t, v in r["by_type"].items()))
    json.dump(dict(model=model, generated=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), definition=(
        "saving = 1 - (H_codes + H_scales) / (8 + scale bits per weight); H_codes = best charged context (bits per code), "
        "H_scales = best estimate of the scales' entropy per weight (BF16 tile scales of E4M3 and FP32 tile scales of the "
        "codebook counted at their stored size). KL146: mean KL(master || model) per token over 146 WikiText-2 windows of "
        "2048 tokens, 95% bootstrap CI (B = 10000); vs_e4m3: paired CI of the per-window difference to E4M3 (same transform "
        "and quantiser)"), curve=curve), open(f"{OUT}/tradeoff.json", "w"), indent=1)

if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "selftest": selftest()
    elif cmd == "table": table(*sys.argv[2:3])
    elif cmd == "gptq":
        # python memory_challenges/committed_formats/tradeoff.py gptq <master> <kind> <scope:gran:a>,... [e4m3] [tag]
        master, kind, pts = sys.argv[2:5]; rest = sys.argv[5:]
        e4 = "e4m3" in rest; rest = [x for x in rest if x != "e4m3"]; tag = rest[0] if rest else ""
        P = []
        for p in pts.split(","):
            sc, g, a = p.split(":"); P.append((sc, g, 1.0 if a == "1" else 1 / 3 if a == "1/3" else float(a)))
        run_gptq(master, kind, P, e4, tag)
    elif cmd == "rows":
        master, kind, scopes, grans, alphas = sys.argv[2:7]; rest = sys.argv[7:]
        e4 = "e4m3" in rest; rest = [x for x in rest if x != "e4m3"]; tag = rest[0] if rest else ""
        A = [1.0 if x == "1" else float(x) if x != "1/3" else 1 / 3 for x in alphas.split(",")]
        run_rows(master, kind, scopes.split(","), grans.split(","), A, e4, tag)
    else: raise SystemExit(__doc__)

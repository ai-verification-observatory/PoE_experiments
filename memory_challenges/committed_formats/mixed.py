# Committed formats, mixed serving: prefill on one weight format, decode on another, the decode model consuming the prefill
# model's KV cache. Write-up: README.md.
#
# Models (built as tradeoff.py builds them; its functions and quality.py's are imported unchanged):
#   A  E4M3 block-FP8 everywhere (128 x 128, scale amax/448, llm-compressor RTN; GPTQ: llm-compressor GPTQ, deployed cal):
#      tradeoff.py's E4M3 reference row;
#   B  gate/up/down on the 8-bit codebook with level density f^0.75 and FP32 tile-RMS scales (tradeoff.py's point
#      mlp/tile/0.75; GPTQ: tradeoff.py's codebook GPTQ through the E4M3 GPTQ model), q/k/v/o at A's E4M3.
#   A and B share every tensor but the MLP weights; one model holds both MLP weight sets and switches pointers.
# Protocol per window (MR.wikitext_chunks, 2048 tokens): the prefill model runs tokens [0, P) with a DynamicCache; the
#   decode model then runs tokens [P, 2048) teacher-forced in one forward on that cache (its own K/V appended; the cache is
#   cropped back to P before the next decode model reuses it). KL(master || model) per position on the decode model's
#   logits, positions P..2047. Same activation simulation as tradeoff.py (dynamic per-token FP8 E4M3 on every decoder
#   linear input, neuron_quality.aq); per-token quantisation makes one teacher-forced forward equal to token-by-token
#   decode up to accumulation order. Configurations (prefill / decode): AA, BB, AB, BA; plus A and B single-pass on the
#   full window (positions P..2047 of the same forward: the split check; positions 0..2046: tradeoff.py's KL146).
# Stored per window and pass: KL summed over 128-position bins (float64 sums of the FP32 per-position KL) and the KL at
#   position 2047, so any range of whole bins can be re-averaged.
#
# Usage (from the repository root, PYTHONPATH=.; GPU runs need POE_SCRATCH, one H100 and 200-250 GB RAM):
#   python memory_challenges/committed_formats/mixed.py run <master> <kind> <P,...> <rtn|gptq> [tag]     CB8M_BUDGET=tiny: GPTQ smoke budget
#   python memory_challenges/committed_formats/mixed.py table [model]                                    CPU: tables with bootstrap CIs
import os, sys, json, time, math, glob, hashlib, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)); ROT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROT)
import torch
import quality as Q8
import tradeoff as T8

OUT = os.environ.get("CB8M_OUT_DIR", f"{HERE}/results")
ROWS = f"{OUT}/mixed_rows"
SCOPE, GRAN, ALPHA = "mlp", "tile", 0.75
BIN = 128
CONFIGS = ("AA", "BB", "AB", "BA")

def provenance():
    from common import master_rotation as MR
    commit = subprocess.run(["git", "-C", ROT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    st = subprocess.run(["git", "-C", ROT, "status", "--porcelain", "committed_formats/mixed.py", "committed_formats/tradeoff.py",
                         "committed_formats/quality.py"], capture_output=True, text=True).stdout.strip()
    sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()
    p = torch.cuda.get_device_properties(0)
    import transformers
    return dict(commit=commit, script="memory_challenges/committed_formats/mixed.py", script_status=st or "committed",
                script_sha256=sha(os.path.abspath(__file__)), tradeoff_sha256=sha(f"{HERE}/tradeoff.py"),
                quality_sha256=sha(f"{HERE}/quality.py"), job=MR.JOB, gpu=f"{p.name} {getattr(p, 'uuid', '')}",
                host=os.uname().nodename, torch=torch.__version__, transformers=transformers.__version__)

def row_key(r): return (r["model"], r["kind"], r["quant"], r["what"], r["P"])

def tradeoff_rows(master, kind, quant):
    # tradeoff.py's rows of A (E4M3) and B (mlp/tile/0.75) for this model, transform and quantiser
    out = {}
    for f in glob.glob(f"{OUT}/tradeoff_rows/*.jsonl"):
        for l in open(f):
            r = json.loads(l)
            if r["model"] != master or r["kind"] != kind or r.get("quant", "rtn") != quant: continue
            if r["fmt"] == "e4m3": out["A"] = r
            elif (r["scope"], r["gran"], r["alpha"]) == (SCOPE, GRAN, ALPHA): out["B"] = r
    return out

def codebook(master, kind, pre, names):
    # the declared codebook of tradeoff.py's point mlp/tile/0.75, fitted as tradeoff.declared_books fits it (pooled MLP
    # weights, tile-normalised, exact integer histogram), compared with the saved file (never written here)
    from common import master_rotation as MR
    h = torch.zeros(T8.NBINS, dtype=torch.int64, device="cuda")
    for nm in names:
        if T8.is_mlp(nm):
            z, _ = T8.normalised(pre[nm].cuda(), GRAN); h += T8.zhist(z); del z
    lv = T8.levels_density(h, ALPHA).float()
    f = f"{T8.BOOKS}/{MR.short(master)}__{kind}__{SCOPE}__{GRAN}__a{ALPHA:.4f}.json"
    diff = (torch.tensor(json.load(open(f))["levels"]) - lv).abs().max().item() if os.path.exists(f) else None
    print(f"codebook {SCOPE}/{GRAN}/{ALPHA}: outer {lv[-1].item():.4f}; max |level - saved| {diff} ({os.path.basename(f)})", flush=True)
    return lv.cuda(), dict(file=os.path.basename(f), max_abs_diff_vs_saved=diff, outer=[lv[0].item(), lv[-1].item()])

def rel_mse(W0, Wq): return ((Wq.double() - W0.double()).pow(2).sum() / W0.double().pow(2).sum()).item()

@torch.no_grad()
def build(master, kind, quant, budget_name):
    # returns tok, chunks, the master (mm), the quantised model m (hooks installed), MLP names, {"A": {...}, "B": {...}}
    # MLP weights on the GPU, build info. As tradeoff.run_rows (rtn) / tradeoff.run_gptq (gptq) up to their evaluation
    from common import master_rotation as MR, neuron_quality as NQ
    MR.setup_llmcompressor(f"{OUT}/logs/mixed-llmcompressor-{MR.short(master)}-{MR.JOB}.log")
    if quant == "gptq": NQ.robust_factorisation()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(master); chunks = MR.wikitext_chunks(tok, MR.SEQ_LEN)
    m = MR.load_master(master)
    state = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}; d = m.config.hidden_size; del m; MR.free()
    Q = MR.haar_orthogonal(d, MR.SEED0)
    m, T = NQ.build(master, state, kind, Q); names = MR.quantised_linears(m)
    pre = {nm: m.get_submodule(nm).weight.detach().to("cpu", copy=True) for nm in names}
    mlp = [nm for nm in names if T8.is_mlp(nm)]; info = dict(quant=quant)
    if quant == "rtn":
        m, stored = MR.quantise_model(m, MR.FP8_BLOCK_SCHEME, ["lm_head"], 0.01, tok, None, keep=names)
    else:
        budget = NQ.BUDGETS[budget_name]; info.update(budget=f"{budget[0]}x{budget[1]}", cal_set=f"{MR.CAL_DATASET} shuffle(seed=0)",
                                                      cal_mode="deployed (per-token FP8 activations)", dampening=0.01)
        NQ.ACT["fmt"] = "fp8tok"; MR.HESSIAN_RETRIES[0] = 0; NQ.FALLBACKS.clear(); torch.manual_seed(NQ.FP8_CAL_SEED)
        m, stored = MR.quantise_model(m, MR.FP8_BLOCK_SCHEME, ["lm_head"], 0.01, tok, budget, keep=names)
        info["e4m3_hessian_fallbacks"] = dict(fp64_retries=MR.HESSIAN_RETRIES[0], neuron_quality_fallbacks=list(NQ.FALLBACKS))
    m = NQ.install(m, T); chk = 0
    for nm in names:
        chk += (MR.fp8_values(stored[nm], "weight_scale").to(torch.bfloat16) != m.get_submodule(nm).weight.data).sum().item()
    del stored; MR.free(); info["e4m3_code_check_mismatches"] = chk
    W = {"A": {nm: m.get_submodule(nm).weight.data.clone() for nm in mlp}}
    lv, info["codebook"] = codebook(master, kind, pre, names)
    if quant == "rtn":
        W["B"] = {}
        for nm in mlp:
            _, deq, _ = T8.quantise(pre[nm].cuda(), lv, GRAN); W["B"][nm] = deq.to(m.get_submodule(nm).weight.dtype); del deq
    else:
        for nm in mlp: m.get_submodule(nm).weight.data.copy_(pre[nm].cuda())     # attention keeps the E4M3 GPTQ weights
        NQ.ACT["fmt"] = "fp8tok"; T8.GPTQ_FALLBACKS.clear(); sc = {}
        with T8.cb_in_fp4a8(lv, GRAN, T8.MLP_GROUPS) as FA: FA.gptq_model(m, NQ.cal_tokens(tok, budget), scales=sc)
        info["codebook_hessian_fallbacks"] = list(T8.GPTQ_FALLBACKS)
        W["B"] = {nm: m.get_submodule(nm).weight.data for nm in mlp}; mids = (lv[1:] + lv[:-1]) / 2; mis = 0
        for nm in mlp:
            Se = sc[nm].cuda().repeat_interleave(T8.TILE, 1); Wb = W["B"][nm]
            mis += ((lv[torch.bucketize(Wb.float() / Se, mids)] * Se).to(Wb.dtype) != Wb).sum().item(); del Se
        info["codebook_grid_check_mismatches"] = mis
    # weights vs tradeoff.py's rows: per-tensor rel. MSE against the BF16 transformed weights
    ref = tradeoff_rows(master, kind, quant); info["vs_tradeoff_rel_mse"] = {}
    for fmt in ("A", "B"):
        mine = {nm: rel_mse(pre[nm].cuda(), W[fmt][nm]) for nm in mlp}
        if fmt == "A":
            mine.update({nm: rel_mse(pre[nm].cuda(), m.get_submodule(nm).weight.data) for nm in names if not T8.is_mlp(nm)})
        r = ref.get(fmt); info["vs_tradeoff_rel_mse"][fmt] = None if r is None else dict(
            row_job=r["job"], max_rel_diff=max(abs(v / r["per_tensor"][nm]["rel_mse"] - 1) for nm, v in mine.items()),
            mlp_rel_mse=sum(mine[nm] for nm in mlp) / len(mlp))
    print(f"build: {json.dumps(info)}", flush=True)
    del pre; MR.free()
    mm = MR.model_from_state(master, state); del state
    return tok, chunks, mm, m, mlp, W, info, ref

def set_mlp(m, W, fmt, mlp):
    for nm in mlp: m.get_submodule(nm).weight.data = W[fmt][nm]

def bins(k, start):
    # FP32 per-position KL (positions start, start + 1, ...) -> float64 sums over 128-position bins
    return k.double().reshape(-1, BIN).sum(1).tolist()

@torch.no_grad()
def run(master, kind, Ps, quant, tag):
    from common import master_rotation as MR, neuron_quality as NQ
    from transformers import DynamicCache
    t0 = time.time(); MR.need_scratch(); prov = provenance()
    budget_name = os.environ.get("CB8M_BUDGET", "full")
    path = f"{ROWS}/{MR.short(master)}__{tag or 'job' + MR.JOB}.jsonl"
    done = {row_key(r) for f in glob.glob(f"{ROWS}/*.jsonl") for r in MR.read_jsonl(f)}
    todo = [P for P in Ps if (master, kind, quant, "split", P) not in done]
    full_todo = (master, kind, quant, "full", None) not in done
    print(f"{master} {kind} {quant}: P to run {todo}, full row {'to run' if full_todo else 'logged'}; {prov}", flush=True)
    if not todo and not full_todo: return
    assert all(P % BIN == 0 and 0 < P < MR.SEQ_LEN for P in todo)
    tok, chunks, mm, m, mlp, W, info, ref = build(master, kind, quant, budget_name)
    nw = int(os.environ.get("CB8M_WINDOWS", "0")) or len(chunks); chunks = chunks[:nw]
    NQ.ACT["fmt"] = "fp8tok"
    single = {f: dict(bins=[], last=[]) for f in ("A", "B")}
    split = {P: {c: [] for c in CONFIGS} for P in todo}
    maxpos = {P: {c: 0.0 for c in ("AA", "BB")} for P in todo}
    t1 = time.time()
    for wi, ch in enumerate(chunks):
        x = ch.unsqueeze(0).to("cuda"); L = x.shape[1]
        rlp = torch.log_softmax(mm(x).logits[0].float(), -1); p = rlp.exp()
        def kl(logits, start):
            logp = torch.log_softmax(logits.float(), -1); n = logp.shape[0]
            return (p[start:start + n] * (rlp[start:start + n] - logp)).sum(-1)
        kfull = {}
        for f in ("A", "B"):                                  # single pass, as tradeoff.eval_all calls the model
            set_mlp(m, W, f, mlp); k = kl(m(x).logits[0], 0); kfull[f] = k
            single[f]["bins"].append(bins(k, 0)); single[f]["last"].append(k[-1].item())
        for P in todo:
            for pf in ("A", "B"):
                set_mlp(m, W, pf, mlp); cache = DynamicCache(config=m.config)
                m(x[:, :P], past_key_values=cache, use_cache=True, logits_to_keep=1)
                assert cache.get_seq_length() == P
                for df in (pf, "B" if pf == "A" else "A"):
                    set_mlp(m, W, df, mlp)
                    k = kl(m(x[:, P:], past_key_values=cache, use_cache=True).logits[0], P)
                    cache.crop(P - cache.get_seq_length()); assert cache.get_seq_length() == P
                    split[P][pf + df].append(bins(k, P))
                    if pf == df: maxpos[P][pf + df] = max(maxpos[P][pf + df], (k - kfull[pf][P:]).abs().max().item())
                del cache
        del rlp, p, kfull
        if wi in (0, 1) or (wi + 1) % 20 == 0:
            el = time.time() - t1
            print(f"  window {wi + 1}/{len(chunks)}: {el:.0f}s, {el / (wi + 1):.2f}s/window, peak mem "
                  f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
    common = dict(model=master, kind=kind, quant=quant, transform=NQ.describe(kind, m.config.intermediate_size),
                  residual_seed=MR.SEED0, neuron_seed=NQ.NSEED if kind not in ("unrot", "resid") else None,
                  model_A="E4M3 block-FP8 128x128, scale amax/448, every decoder linear (llm-compressor " +
                          ("RTN)" if quant == "rtn" else "GPTQ, deployed cal)"),
                  model_B=f"gate/up/down: 8-bit codebook, level density f^{ALPHA} (declared, pooled over the MLPs), FP32 RMS "
                          f"scale per 128x128 tile ({'RTN' if quant == 'rtn' else 'codebook GPTQ through the E4M3 GPTQ model'}); "
                          "q/k/v/o: A's E4M3",
                  activations="dynamic per-token FP8 E4M3 (amax/448) on every decoder linear input",
                  data=f"wikitext-2-raw-v1 test, {MR.SEQ_LEN}-token windows, {len(chunks)} windows",
                  build=info, n_windows=len(chunks), bin=BIN, **prov)
    if full_todo:
        rec = dict(common, what="full", P=None)
        for f in ("A", "B"):
            kl146 = [(sum(b) - l) / (L - 1) for b, l in zip(single[f]["bins"], single[f]["last"])]
            r = ref.get(f); vs = None
            if r is not None and len(r["kl_all_windows"]) == len(kl146):
                vs = dict(row_job=r["job"], kl146_tradeoff=r["kl_all"],
                          max_abs_window_diff=max(abs(a - b) for a, b in zip(kl146, r["kl_all_windows"])))
            rec[f] = dict(kl146=sum(kl146) / len(kl146), kl146_windows=kl146, bins_windows=single[f]["bins"],
                          last_windows=single[f]["last"], vs_tradeoff=vs)
            print(f"FULL {kind} {quant} {f}: KL146 (positions 0..{L - 2}) {rec[f]['kl146']:.5f}; vs tradeoff {vs}", flush=True)
        MR.log(path, rec)
    for P in todo:
        rec = dict(common, what="split", P=P, positions=f"{P}..{L - 1} (the decode model's logits)", configs={})
        for c in CONFIGS:
            w = [sum(b) / (L - P) for b in split[P][c]]
            rec["configs"][c] = dict(kl=sum(w) / len(w), kl_windows=w, bins_windows=split[P][c])
        for f in ("A", "B"):
            w = [sum(b[P // BIN:]) / (L - P) for b in single[f]["bins"]]
            rec["configs"][f + "_single"] = dict(kl=sum(w) / len(w), kl_windows=w)
            d = [a - b for a, b in zip(rec["configs"][f + f]["kl_windows"], w)]
            rec["configs"][f + f]["vs_single"] = dict(max_abs_window_diff=max(abs(x) for x in d), mean_diff=sum(d) / len(d),
                                                       max_abs_position_diff=maxpos[P][f + f])
        cs = rec["configs"]
        print(f"SPLIT {kind} {quant} P={P}: " + "  ".join(f"{c} {cs[c]['kl']:.5f}" for c in CONFIGS + ("A_single", "B_single"))
              + f" | AA vs A single: max window {cs['AA']['vs_single']['max_abs_window_diff']:.2e}, max position "
              f"{maxpos[P]['AA']:.2e}; BB vs B single: {cs['BB']['vs_single']['max_abs_window_diff']:.2e}, "
              f"{maxpos[P]['BB']:.2e}", flush=True)
        MR.log(path, rec)
    print(f"done in {time.time() - t0:.0f}s (windows {time.time() - t1:.0f}s)", flush=True)

# ---------------- diagnosis of the split check (GPU, a few windows; prints only) ----------------
@torch.no_grad()
def diag(master, kind, quant, P=1024, nwin=3):
    from common import master_rotation as MR, neuron_quality as NQ
    import transformers.masking_utils as MU
    from transformers import DynamicCache
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from torch.nn.attention import sdpa_kernel, SDPBackend
    MR.need_scratch(); print(f"diag {master} {kind} {quant}: {provenance()}", flush=True)
    tok, chunks, mm, m, mlp, W, info, ref = build(master, kind, quant, os.environ.get("CB8M_BUDGET", "full"))
    print(f"attn impl m {m.config._attn_implementation} mm {mm.config._attn_implementation}; sdp flash "
          f"{torch.backends.cuda.flash_sdp_enabled()} mem_eff {torch.backends.cuda.mem_efficient_sdp_enabled()} math "
          f"{torch.backends.cuda.math_sdp_enabled()} cudnn {torch.backends.cuda.cudnn_sdp_enabled()}; create_causal_mask "
          f"{MU.create_causal_mask.__module__}.{MU.create_causal_mask.__qualname__}; sdpa mask fn "
          f"{MU.ALL_MASK_ATTENTION_FUNCTIONS['sdpa'].__module__}.{MU.ALL_MASK_ATTENTION_FUNCTIONS['sdpa'].__qualname__}; "
          f"sdpa attn fn {ALL_ATTENTION_FUNCTIONS['sdpa'].__module__}.{ALL_ATTENTION_FUNCTIONS['sdpa'].__qualname__}", flush=True)
    rec = []; inner = ALL_ATTENTION_FUNCTIONS["sdpa"]
    def spy(module, q, k, v, mask, *a, **kw):
        if getattr(module, "layer_idx", 0) == 0:
            rec.append((q.shape[2], k.shape[2], None if mask is None else (str(mask.dtype), tuple(mask.shape)), kw.get("is_causal")))
        return inner(module, q, k, v, mask, *a, **kw)
    ALL_ATTENTION_FUNCTIONS["sdpa"] = spy
    NQ.ACT["fmt"] = "fp8tok"
    def single(x): return m(x).logits[0].float()
    def split(x, pf, df):
        set_mlp(m, W, pf, mlp); c = DynamicCache(config=m.config); m(x[:, :P], past_key_values=c, use_cache=True, logits_to_keep=1)
        set_mlp(m, W, df, mlp); return m(x[:, P:], past_key_values=c, use_cache=True).logits[0].float(), c
    for wi in [int(w) for w in os.environ.get("CB8M_DIAG_WINDOWS", ",".join(map(str, range(nwin)))).split(",")]:
        x = chunks[wi].unsqueeze(0).cuda(); rlp = torch.log_softmax(mm(x).logits[0].float(), -1); p = rlp.exp()
        kl = lambda lg, s: (p[s:s + lg.shape[0]] * (rlp[s:s + lg.shape[0]] - torch.log_softmax(lg, -1))).sum(-1)
        rec.clear(); set_mlp(m, W, "A", mlp); l1 = single(x); r1 = list(rec); rec.clear()
        l2, cA = split(x, "A", "A"); r2 = list(rec); rec.clear()
        k1, k2 = kl(l1[P:], P), kl(l2, P); d = (k1 - k2).abs(); top = d.topk(5).indices
        print(f"w{wi}: layer-0 attention calls single {r1}, split {r2}; positions with KL > 1: single {(k1 > 1).sum().item()}, "
              f"split {(k2 > 1).sum().item()}; KL > 5: {(k1 > 5).sum().item()}, {(k2 > 5).sum().item()}; |KL diff| > 0.1 at "
              f"{(d > 0.1).sum().item()} positions, > 1 at {(d > 1).sum().item()}", flush=True)
        print(f"w{wi}: A single vs AA split: max |logit diff| {(l1[P:] - l2).abs().max().item():.3e}, KL mean {k1.mean().item():.5f} "
              f"vs {k2.mean().item():.5f}, max |KL diff| {d.max().item():.3e}; top positions " + ", ".join(
              f"{P + i.item()} tok {x[0, P + i].item()} ({tok.decode([x[0, P + i].item()])!r}) KL {k1[i].item():.3f}/{k2[i].item():.3f}" for i in top), flush=True)
        for name, bk in (("EFFICIENT", [SDPBackend.EFFICIENT_ATTENTION]), ("MATH", [SDPBackend.MATH])):
            try:
                with sdpa_kernel(bk):
                    set_mlp(m, W, "A", mlp); l1b = single(x); l2b, _ = split(x, "A", "A")
                print(f"w{wi}: backend {name}: single vs split max |logit diff| {(l1b[P:] - l2b).abs().max().item():.3e}; "
                      f"vs default single {(l1b - l1).abs().max().item():.3e}; KL {kl(l1b[P:], P).mean().item():.5f} / "
                      f"{kl(l2b, P).mean().item():.5f}", flush=True)
            except Exception as e: print(f"w{wi}: backend {name}: {type(e).__name__}: {e}", flush=True)
        _, cB = split(x, "B", "B")
        rel = []
        for li in range(len(cA.layers)):
            kA, vA, kB, vB = cA.layers[li].keys[..., :P, :].float(), cA.layers[li].values[..., :P, :].float(), cB.layers[li].keys[..., :P, :].float(), cB.layers[li].values[..., :P, :].float()
            f = lambda a, b, s: ((a[..., s, :] - b[..., s, :]).norm() / a[..., s, :].norm()).item()
            rel.append((li, f(kA, kB, slice(0, 1)), f(kA, kB, slice(1, P)), f(vA, vB, slice(0, 1)), f(vA, vB, slice(1, P))))
        print(f"w{wi}: prefill cache A vs B, rel. diff (layer: K pos0, K rest, V pos0, V rest): " +
              "; ".join(f"{li}: {a:.1e} {b:.1e} {c:.1e} {e:.1e}" for li, a, b, c, e in rel[::max(1, len(rel) // 8)]), flush=True)
        out = {}
        for c in CONFIGS: out[c] = kl(split(x, c[0], c[1])[0], P).mean().item()
        print(f"w{wi}: " + "  ".join(f"{c} {v:.5f}" for c, v in out.items()), flush=True)
        del cA, cB
    ALL_ATTENTION_FUNCTIONS["sdpa"] = inner

@torch.no_grad()
def diag2(master, kind, quant, P=1024):
    # which attention kernels the single pass and the split use, and whether the forward depends on what ran before
    from common import master_rotation as MR, neuron_quality as NQ
    from transformers import DynamicCache
    from torch.profiler import profile, ProfilerActivity
    MR.need_scratch(); print(f"diag2 {master} {kind} {quant}: {provenance()}", flush=True)
    tok, chunks, mm, m, mlp, W, info, ref = build(master, kind, quant, os.environ.get("CB8M_BUDGET", "full"))
    NQ.ACT["fmt"] = "fp8tok"
    x = chunks[0].unsqueeze(0).cuda(); rlp = torch.log_softmax(mm(x).logits[0].float(), -1); p = rlp.exp()
    kl = lambda lg: (p[P:] * (rlp[P:] - torch.log_softmax(lg.float(), -1))).sum(-1).mean().item()
    def single(f): set_mlp(m, W, f, mlp); return m(x).logits[0, P:].float()
    def split(pf, df):
        set_mlp(m, W, pf, mlp); c = DynamicCache(config=m.config); m(x[:, :P], past_key_values=c, use_cache=True, logits_to_keep=1)
        set_mlp(m, W, df, mlp); return m(x[:, P:], past_key_values=c, use_cache=True).logits[0].float()
    def kernels(fn):
        with profile(activities=[ProfilerActivity.CUDA]) as prof: out = fn(); torch.cuda.synchronize()
        names = sorted({e.name for e in prof.events() if any(s in e.name.lower() for s in ("attn", "fmha", "flash", "cudnn", "sdpa", "attention", "softmax"))})
        return out, [n[:120] for n in names]
    cmp = lambda a, b: f"max |logit diff| {(a - b).abs().max().item():.3e}, KL {kl(a):.5f} vs {kl(b):.5f}"
    s1 = single("A"); s2, ks = kernels(lambda: single("A"))
    print(f"single A twice: {cmp(s1, s2)}; attention kernels single: {ks}", flush=True)
    a1, ka = kernels(lambda: split("A", "A"))
    print(f"split AA vs single A: {cmp(a1, s1)}; attention kernels split: {ka}", flush=True)
    sb = single("B"); a2 = split("A", "A"); s3 = single("A")
    print(f"after single B: split AA vs first split AA: {cmp(a2, a1)}; single A vs first single A: {cmp(s3, s1)}", flush=True)
    for P2 in (1536, 256):
        set_mlp(m, W, "A", mlp); c = DynamicCache(config=m.config); m(x[:, :P2], past_key_values=c, use_cache=True, logits_to_keep=1)
        m(x[:, P2:], past_key_values=c, use_cache=True); del c
    a3 = split("A", "A"); s4 = single("A")
    print(f"after other P: split AA vs first: {cmp(a3, a1)}; single A vs first: {cmp(s4, s1)}", flush=True)
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    inner = ALL_ATTENTION_FUNCTIONS["sdpa"]
    ALL_ATTENTION_FUNCTIONS["sdpa"] = lambda module, q, k, v, mask, *a, **kw: inner(module, q, k, v, mask, *a, **kw)
    s5, k5 = kernels(lambda: single("A")); a5 = split("A", "A")
    print(f"with a pass-through wrapper: single A vs first: {cmp(s5, s1)}; split AA vs first: {cmp(a5, a1)}; kernels {k5}", flush=True)
    ALL_ATTENTION_FUNCTIONS["sdpa"] = inner

# ---------------- tables (CPU) ----------------
def table(model="Qwen3-8B"):
    import numpy as np
    from common.neuron_quality_tables import boot, B, SEED
    R = {}
    for f in sorted(glob.glob(f"{ROWS}/{model}__*.jsonl")):
        for l in open(f):
            r = json.loads(l); R[(r["kind"], r["quant"], r["what"], r["P"])] = r
    def frac(aa, bb, ab):
        # where AB sits between AA (0) and BB (1): (AA - AB) / (AA - BB), ratio of window means; percentile bootstrap with
        # boot's resampling (same seed, B)
        aa, bb, ab = map(np.asarray, (aa, bb, ab)); num, den = aa - ab, aa - bb
        idx = np.random.default_rng(SEED).integers(0, len(aa), (B, len(aa)))
        fr = num[idx].mean(1) / den[idx].mean(1)
        return num.mean() / den.mean(), np.percentile(fr, 2.5), np.percentile(fr, 97.5)
    f4 = lambda t: f"{t[0]:.4f} [{t[1]:.4f}, {t[2]:.4f}]"
    s4 = lambda t: f"{t[0]:+.4f} [{t[1]:+.4f}, {t[2]:+.4f}]"
    print(f"### {model}: mixed serving, KL(master || model) on the decode positions P..2047, mean over windows [95% CI]\n")
    print("| transform | quant | P | AA | BB | AB | BA | AB − AA | AB − BB | BA − AA | AB: fraction of AA→BB | BA: fraction | AB + BA − AA − BB |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for (kind, quant, what, P), r in sorted(R.items(), key=lambda kv: (kv[0][0] != "hadamard", kv[0][1], str(kv[0][2]), kv[0][3] or 0)):
        if what != "split": continue
        c = {k: v["kl_windows"] for k, v in r["configs"].items()}
        fa, fb = frac(c["AA"], c["BB"], c["AB"]), frac(c["AA"], c["BB"], c["BA"])
        print(f"| {kind} | {quant} | {P} | {f4(boot(c['AA']))} | {f4(boot(c['BB']))} | {f4(boot(c['AB']))} | {f4(boot(c['BA']))} | "
              f"{s4(boot(c['AB'], c['AA']))} | {s4(boot(c['AB'], c['BB']))} | {s4(boot(c['BA'], c['AA']))} | "
              f"{fa[0]:.2f} [{fa[1]:.2f}, {fa[2]:.2f}] | {fb[0]:.2f} [{fb[1]:.2f}, {fb[2]:.2f}] | "
              f"{s4(boot(np.add(c['AB'], c['BA']), np.add(c['AA'], c['BB'])))} |")
    print("\nChecks: split vs single pass (same model, positions P..2047), per-window KL difference; full-window KL146 vs "
          "tradeoff.py's rows\n")
    print("| transform | quant | P | AA − A single: mean [95% CI] | max per window | max per position | BB − B single: mean [95% CI] | max per window | max per position | BB − AA (split) | B − A (single) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for (kind, quant, what, P), r in sorted(R.items(), key=lambda kv: (kv[0][0] != "hadamard", kv[0][1], str(kv[0][2]), kv[0][3] or 0)):
        if what != "split": continue
        c = r["configs"]; a, b = c["AA"]["vs_single"], c["BB"]["vs_single"]
        print(f"| {kind} | {quant} | {P} | {s4(boot(c['AA']['kl_windows'], c['A_single']['kl_windows']))} | "
              f"{a['max_abs_window_diff']:.1e} | {a['max_abs_position_diff']:.1e} | "
              f"{s4(boot(c['BB']['kl_windows'], c['B_single']['kl_windows']))} | {b['max_abs_window_diff']:.1e} | "
              f"{b['max_abs_position_diff']:.1e} | {s4(boot(c['BB']['kl_windows'], c['AA']['kl_windows']))} | "
              f"{s4(boot(c['B_single']['kl_windows'], c['A_single']['kl_windows']))} |")
    print()
    for (kind, quant, what, P), r in sorted(R.items(), key=str):
        if what != "full": continue
        out = []
        for f in ("A", "B"):
            v = r[f]["vs_tradeoff"]
            out.append(f"{f} KL146 {f4(boot(r[f]['kl146_windows']))}" + (f" (tradeoff job {v['row_job']}: {v['kl146_tradeoff']:.4f}, "
                       f"max per-window diff {v['max_abs_window_diff']:.1e})" if v else " (no tradeoff row)"))
        d = boot(r["B"]["kl146_windows"], r["A"]["kl146_windows"])
        print(f"- {kind} {quant} full window (job {r['job']}): " + "; ".join(out) + f"; B − A {s4(d)} ({100 * d[0] / r['A']['kl146']:+.0f}%)"
              f"; build {json.dumps({k: v for k, v in r['build'].items() if k in ('vs_tradeoff_rel_mse', 'codebook', 'e4m3_code_check_mismatches', 'codebook_grid_check_mismatches')})}")
    print("\nAB − BB and BA − AA by position (decode positions in 256-token blocks from P; mean per token [95% CI])\n")
    for (kind, quant, what, P), r in sorted(R.items(), key=str):
        if what != "split": continue
        c = r["configs"]; L = P + len(c["AA"]["bins_windows"][0]) * BIN; parts = []
        for s in range(P, L, 256):
            sl = slice((s - P) // BIN, (s - P) // BIN + 2); n = min(256, L - s)
            g = lambda k: [sum(b[sl]) / n for b in c[k]["bins_windows"]]
            parts.append(f"{s}: AB−BB {s4(boot(g('AB'), g('BB')))}, BA−AA {s4(boot(g('BA'), g('AA')))}, AA−BB {s4(boot(g('AA'), g('BB')))}")
        print(f"- {kind} {quant} P={P}:\n  - " + "\n  - ".join(parts))

if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "table": table(*sys.argv[2:3])
    elif cmd == "diag": diag(*sys.argv[2:5])
    elif cmd == "diag2": diag2(*sys.argv[2:5])
    elif cmd == "run":
        master, kind, Ps, quant = sys.argv[2:6]; tag = sys.argv[6] if len(sys.argv) > 6 else ""
        assert quant in ("rtn", "gptq")
        run(master, kind, [int(x) for x in Ps.split(",")], quant, tag)
    else: raise SystemExit(__doc__)

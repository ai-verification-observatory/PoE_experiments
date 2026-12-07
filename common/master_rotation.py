# Quality (rows; "M1a" = FP8, "M1b" = INT4 in the row labels) and detectability ("M2": honest vs bypass, per GEMM) with
# the rotation folded into the BF16 master weights (see honest_cost/quality_residual_rotation/high_precision.ipynb and
# cheating/detectability/analysis.ipynb). Qwen's FP8 and RedHat's INT4 checkpoints of Qwen3 are post-training quantisations of
# Qwen's public BF16 weights, so the rotation goes into those masters and the rotated model is quantised once, with the
# publisher's recipe. Every row is compared with the BF16 master (and with the published checkpoint). Code ported from
# honest_cost/quality_residual_rotation/low_precision.ipynb.
# One job runs one unit of rows (UNITS) for one model (MODELS); rows already in its results file are skipped:
#   POE_SCRATCH=<POE_SCRATCH> python common/master_rotation.py <unit> <published repo>      (from the repository root)
# Quality rows go to MASTER_OUT_DIR (default honest_cost/quality_residual_rotation/results/high_precision), M2 rows to
# MASTER_M2_OUT_DIR/m2 (default cheating/detectability/results/high_precision/m2).
import os, sys, re, json, math, time, gc, shutil, glob
import torch, torch.nn as nn
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, FineGrainedFP8Config, CompressedTensorsConfig

MODELS = {   # published checkpoint: (format, the BF16 master it was quantised from)
    "Qwen/Qwen3-1.7B-FP8": ("fp8", "Qwen/Qwen3-1.7B"),                                  # M1a: Qwen's FP8, RTN
    "Qwen/Qwen3-8B-FP8": ("fp8", "Qwen/Qwen3-8B"),
    "RedHatAI/Qwen3-0.6B-quantized.w4a16": ("int4", "Qwen/Qwen3-0.6B"),                  # M1b: RedHat's INT4, GPTQ
    "RedHatAI/Qwen3-1.7B-quantized.w4a16": ("int4", "Qwen/Qwen3-1.7B"),
    "RedHatAI/Qwen3-8B-quantized.w4a16": ("int4", "Qwen/Qwen3-8B"),
    "RedHatAI/Qwen3-14B-quantized.w4a16": ("int4", "Qwen/Qwen3-14B"),
    "RedHatAI/Qwen3-32B-quantized.w4a16": ("int4", "Qwen/Qwen3-32B")}
SEED0 = 1000                                     # the one Haar draw, as in honest_cost/quality_residual_rotation/low_precision.ipynb
UNITS = {    # rows: (name, Haar seed or None, fold, quantiser: None, "rtn" or "gptq"); one job per unit and model
    "rtn": [("haar_bf16", SEED0, True, None), ("rtn", None, False, "rtn"), ("fold_rtn", None, True, "rtn"),
            ("haar_rtn", SEED0, True, "rtn")],   # also logs the reference rows "master" and "published"
    "gptq": [("gptq_full", None, False, "gptq")],
    "haar_gptq": [("haar_gptq_full", SEED0, True, "gptq")],
    "pin": [("pin_bf16", SEED0, True, None), ("pin_rtn", SEED0, True, "rtn"), ("pin_gptq_full", SEED0, True, "gptq")]}
# rows named pin_*: Haar on the orthogonal complement of the super-weight directions (pinned_orthogonal), not on all of it
M2_ROWS = {"haar_rtn", "haar_gptq_full", "pin_rtn", "pin_gptq_full"}   # rotated and quantised: each is also M2's honest model
SAVE_ROWS = {"haar_gptq_full", "pin_gptq_full"}  # rows whose quantised checkpoint is kept (M2's honest models)
SAVE_ROWS = set() if os.environ.get("MASTER_SAVE") == "0" else SAVE_ROWS      # MASTER_SAVE=0: keep none (reruns)
ROPE_AB = os.environ.get("MASTER_ROPE_AB") == "1"  # also log each row's KL with the GPU-computed RoPE of the first run
PIN_SHARE = 0.3                                  # pin a down_proj column whose input channel carries this share of the energy
M2_GEMMS = ("self_attn.q_proj", "mlp.down_proj")  # reads / writes the residual stream
SEQ_LEN, KL_CHUNKS, PPL_CHUNKS, M2_TOKENS = 2048, 16, None, 256   # KL on 16 x 2048 WikiText-2 tokens; ppl on all of it
CAL_DATASET, FULL_BUDGET = "neuralmagic/LLM_compression_calibration", (1024, 8192)    # RedHat's calibration budget
FULL_TAG = f"{FULL_BUDGET[0]}x{FULL_BUDGET[1]}"
FP8_BLOCK_SCHEME = {"group_0": {"targets": ["Linear"], "weights": {          # Qwen's FP8 format, for llm-compressor
    "num_bits": 8, "type": "float", "symmetric": True, "strategy": "block", "block_structure": [128, 128], "dynamic": False}}}
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
OUT_DIR = os.environ.get("MASTER_OUT_DIR", f"{REPO}/honest_cost/quality_residual_rotation/results/high_precision")
M2_OUT_DIR = os.environ.get("MASTER_M2_OUT_DIR", f"{REPO}/cheating/detectability/results/high_precision")
JOB = os.environ.get("SLURM_JOB_ID", str(os.getpid()))      # a run label only (the Slurm job id where there is one)
SCRATCH = os.path.join(os.environ["POE_SCRATCH"], f"master_{JOB}") if os.environ.get("POE_SCRATCH") else None

def need_scratch():
    # the scratch folder of this run (large temporary files), created on first use; stops if POE_SCRATCH is unset
    if SCRATCH is None:
        from common.paths import get
        get("POE_SCRATCH")
    os.makedirs(SCRATCH, exist_ok=True)
    return SCRATCH
DEVICE = "cuda"
torch.backends.cuda.matmul.allow_tf32 = False
short = lambda repo: repo.rstrip("/").split("/")[-1]

def free():
    gc.collect(); torch.cuda.empty_cache()

def read_jsonl(path):
    return [json.loads(l) for l in open(path)] if os.path.exists(path) else []

def log(path, rec):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a") as f: f.write(json.dumps(rec) + "\n")

# ---------------- models ----------------
def plain_config(repo):
    cfg = AutoConfig.from_pretrained(repo)
    if hasattr(cfg, "quantization_config"): delattr(cfg, "quantization_config")
    cfg.tie_word_embeddings = False                     # untied, so that the rotation can treat embedding and LM head apart
    # llm-compressor re-reads the config from disk (via name_or_path) to check for existing quantisation:
    # point it to a copy without the quantization_config (a few kB), one per job
    path = f"{need_scratch()}/configs/{short(repo)}"
    cfg.save_pretrained(path); cfg.name_or_path = path
    return cfg

@torch.no_grad()
def untie(model):
    if model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr():
        model.lm_head.weight = nn.Parameter(model.lm_head.weight.detach().clone())
        model.config.tie_word_embeddings = False

@torch.no_grad()
def model_from_state(repo, state):
    # a clean model of the checkpoint's architecture on the GPU, holding `state` (a state dict of an untied model)
    with torch.device(DEVICE): m = AutoModelForCausalLM.from_config(plain_config(repo), dtype=torch.bfloat16)
    m.load_state_dict(state); cpu_rope(m); return m.eval()

@torch.no_grad()
def gpu_rope(m):
    # RoPE frequencies computed on the GPU, as model_from_state built them before the fix (first run): for the A/B
    rot = m.model.rotary_emb
    with torch.device(DEVICE): ref = type(rot)(m.config)
    for name, buf in ref.named_buffers(): getattr(rot, name).copy_(buf)

def kl_gpu_rope(m, ref_logits, chunks):
    # KL against ref_logits of the same model with the GPU-computed RoPE buffers, on the KL chunks; then back to the CPU ones
    gpu_rope(m); _, kl = evaluate_multi(m, {"r": ref_logits}, chunks[:KL_CHUNKS]); cpu_rope(m)
    return kl["r"]

@torch.no_grad()
def cpu_rope(m):
    # RoPE frequencies computed on the CPU, as from_pretrained does. Built on the GPU, inv_freq differs by one float32 ulp,
    # and that alone moves the logits of an otherwise identical BF16 model by KL ~1e-3 (first run of this notebook)
    rot = m.model.rotary_emb; ref = type(rot)(m.config)
    for name, buf in ref.named_buffers(): getattr(rot, name).copy_(buf)

@torch.no_grad()
def load_master(repo):
    # the BF16 master, untied, on the GPU
    m = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, device_map=DEVICE)
    untie(m); return m.eval()

DEQUANTIZE = {"fp8": lambda: FineGrainedFP8Config(dequantize=True),           # Qwen's FP8 checkpoints
              "compressed-tensors": lambda: CompressedTensorsConfig(dequantize=True)}   # RedHat's INT4, and ours

@torch.no_grad()
def load_declared(repo):
    # a published quantised checkpoint (or one of ours), dequantised by transformers itself, as an untied BF16 model
    qc = AutoConfig.from_pretrained(repo).quantization_config
    method = qc["quant_method"] if isinstance(qc, dict) else qc.quant_method
    src = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, quantization_config=DEQUANTIZE[method]())
    if method == "compressed-tensors":              # copy out of compressed-tensors' modules into a clean model
        ssd = src.state_dict()
        with torch.device(DEVICE): m = AutoModelForCausalLM.from_config(plain_config(repo), dtype=torch.bfloat16)
        sd = m.state_dict(); missing = [k for k in sd if k not in ssd or ssd[k].shape != sd[k].shape]
        assert not missing, f"{repo}: tensors not found {missing[:3]}"
        for k in sd: sd[k].copy_(ssd[k])
        cpu_rope(m); del src, ssd; gc.collect()
    else:                                           # FP8 comes out as plain modules already
        m = src.to(DEVICE)
    untie(m); return m.eval()

def declared_scheme(repo, fmt):
    # the published checkpoint's quantisation scheme, for llm-compressor: (config groups, ignored modules, GPTQ dampening).
    # RedHat's dampening is in the recipe.yaml they publish (0.01, but 0.1 for 32B); FP8 has no GPTQ recipe: 0.01
    if fmt == "fp8": return FP8_BLOCK_SCHEME, ["lm_head"], 0.01
    import yaml
    from huggingface_hub import hf_hub_download
    qc = AutoConfig.from_pretrained(repo).quantization_config
    qc = qc if isinstance(qc, dict) else qc.to_dict()
    gptq = yaml.safe_load(open(hf_hub_download(repo, "recipe.yaml")))["quant_stage"]["quant_modifiers"]["GPTQModifier"]
    return qc["config_groups"], qc.get("ignore", ["lm_head"]), gptq["dampening_frac"]

def quantised_linears(model):
    # names of the linear layers the published formats quantise: every nn.Linear inside the decoder blocks
    return [n for n, mod in model.named_modules() if isinstance(mod, nn.Linear) and ".layers." in n]

# ---------------- rotation ----------------
def haar_orthogonal(d, seed):
    g = torch.Generator().manual_seed(seed)                       # seeded on CPU: same draw on any machine
    A = torch.randn(d, d, generator=g, dtype=torch.float64)
    A = A.to(DEVICE) if torch.cuda.is_available() else A          # QR on the GPU: seconds -> milliseconds
    Q, R = torch.linalg.qr(A)
    return Q * torch.sign(torch.diagonal(R)).unsqueeze(0)         # Haar-distributed

@torch.no_grad()
def super_directions(model, chunks, share=PIN_SHARE, n_chunks=2):
    # the residual directions written by super weights: for every down_proj whose top input channel carries more than
    # `share` of the input energy (a massive MLP activation), that channel's weight column, normalised; and the residual
    # coordinate it is mapped to (its largest entry, unless taken)
    energy, hooks = {}, []
    for i, layer in enumerate(model.model.layers):
        def h(mod, args, i=i):
            e = args[0][0].float().pow(2).sum(0); energy[i] = energy.get(i, 0) + e
        hooks.append(layer.mlp.down_proj.register_forward_pre_hook(h))
    try:
        for c in chunks[:n_chunks]: model(c.unsqueeze(0).to(DEVICE))
    finally:
        for h in hooks: h.remove()
    pins, used = [], set()
    for i, e in sorted(energy.items()):
        if (e.max() / e.sum()).item() <= share: continue
        c = e.argmax().item(); u = model.model.layers[i].mlp.down_proj.weight[:, c].double().cpu()
        j = next(k for k in u.abs().argsort(descending=True).tolist() if k not in used); used.add(j)
        pins.append(dict(layer=i, channel=c, share=(e.max() / e.sum()).item(), coordinate=j, u=u / u.norm()))
    return pins

def pinned_orthogonal(d, seed, pins):
    # an orthogonal Q that maps the span of the pinned directions onto their coordinates (so each super-weight column of
    # Q^T W stays on those coordinates, and the super activation stays in its own dimensions) and is Haar on the
    # orthogonal complement: Q's columns at the pinned coordinates span the directions, the others are a Haar basis of
    # the rest
    g = torch.Generator().manual_seed(seed)
    U = torch.stack([p["u"] for p in pins], 1); J = [p["coordinate"] for p in pins]
    B, R = torch.linalg.qr(U); B = B * torch.sign(torch.diagonal(R)).unsqueeze(0)     # orthonormal basis of the span
    A = torch.randn(d, d - len(pins), generator=g, dtype=torch.float64)
    C, R = torch.linalg.qr(A - B @ (B.T @ A)); C = C * torch.sign(torch.diagonal(R)).unsqueeze(0)   # Haar on the complement
    Q = torch.empty(d, d, dtype=torch.float64); rest = [k for k in range(d) if k not in J]
    Q[:, J], Q[:, rest] = B, C
    return Q.to(DEVICE) if torch.cuda.is_available() else Q

def residual_params(model):
    # (tensor, role, feeding RMSNorm) for every weight touching the residual stream of a dense model.
    # role "r": reads the residual (W <- W Q);  role "w": writes it (W <- Q^T W), for (out, in) tensors
    d = model.config.hidden_size
    items = []
    for layer in model.model.layers:
        att = layer.self_attn
        for n in ("q_proj", "k_proj", "v_proj"): items.append((getattr(att, n).weight, "r", layer.input_layernorm))
        items.append((att.o_proj.weight, "w", None))
        for name, p in layer.mlp.named_parameters():
            assert p.dim() == 2 and "bias" not in name, f"unexpected MLP parameter {name}"
            out_f, in_f = p.shape
            if in_f == d and "down" not in name: items.append((p, "r", layer.post_attention_layernorm))
            elif out_f == d: items.append((p, "w", None))
            else: raise AssertionError(f"unrecognised MLP parameter {name} {tuple(p.shape)}")
    items.append((model.lm_head.weight, "r", model.model.norm))
    return items

def writer_biases(model):
    # biases added to the residual stream; they rotate like writer outputs (b <- b Q)
    return [b for layer in model.model.layers for b in (layer.self_attn.o_proj.bias,) if b is not None]

@torch.no_grad()
def prepare(model, Q=None, fold=True):
    # fold norm gains (rotation requires it), rotate (if Q). One tensor at a time, in float64; stored in BF16
    assert fold or Q is None, "rotation requires folded norm gains"
    Qd = Q.to(model.device) if Q is not None else None
    norms = set()
    for p, role, norm in residual_params(model):
        if role == "r" and p.numel() > 2**28:                     # the LM head: in row blocks, like the embedding, to
            g = norm.weight.data.double() if fold else None        # bound GPU memory (rows are independent)
            if g is not None: norms.add(norm)
            for i in range(0, p.shape[0], 16384):
                w = p.data[i:i + 16384].double()
                if g is not None: w = w * g
                if Qd is not None: w = w @ Qd
                p.data[i:i + 16384] = w.to(p.dtype)
            continue
        w = p.data.double()
        if norm is not None and fold: w = w * norm.weight.data.double(); norms.add(norm)   # gain along the input dimension
        if Qd is not None: w = (w @ Qd) if role == "r" else (Qd.T @ w)
        p.data = w.to(p.dtype).contiguous(); del w
    if Qd is not None:
        for b in writer_biases(model): b.data = (b.data.double() @ Qd).to(b.dtype)
        E = model.model.embed_tokens.weight.data
        for i in range(0, E.shape[0], 16384):                     # embedding, in row blocks to bound memory
            E[i:i + 16384] = (E[i:i + 16384].double() @ Qd).to(E.dtype)
    for norm in norms: norm.weight.data.fill_(1.0)

def tiny_check():
    # self-test 1 (CPU, seconds): fold + rotate a tiny random Qwen3 with random gains and tied embeddings; logits unchanged
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(Qwen3Config(vocab_size=500, hidden_size=128, intermediate_size=256, num_hidden_layers=2,
                                         num_attention_heads=4, num_key_value_heads=2, head_dim=32, tie_word_embeddings=True))
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "norm" in n: p.data = 0.5 + torch.rand_like(p)
        x = torch.randint(0, model.config.vocab_size, (2, 12))
        model.float().eval(); ref = model(x).logits.double()
        untie(model); prepare(model, Q=haar_orthogonal(128, 0).cpu()); out = model(x).logits.double()
    err = ((out - ref).abs().max() / ref.abs().max()).item()
    print(f"self-test 1: max relative logit change after fold + rotate {err:.1e}"); assert err < 1e-5
    return err

# ---------------- data and evaluation ----------------
def wikitext_chunks(tok, seq_len):
    from datasets import load_dataset
    text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
    ids = tok(text, return_tensors="pt").input_ids[0]
    n = ids.numel() // seq_len
    return ids[: n * seq_len].view(n, seq_len)[:PPL_CHUNKS]

@torch.no_grad()
def cache_logits(model, chunks, kl_chunks=KL_CHUNKS):
    # reference logits on the KL chunks, kept on the CPU. The model outputs BF16 logits, so this is lossless,
    # and the reference model can be freed: only one model needs to be on the GPU at a time.
    return [model(c.unsqueeze(0).to(DEVICE)).logits[0, :-1].cpu() for c in chunks[:kl_chunks]]

@torch.no_grad()
def evaluate_multi(model, refs, chunks, kl_chunks=KL_CHUNKS):
    # perplexity on all chunks, plus KL(reference || model) per token against each reference in `refs` (name -> logits)
    nll = ntok = 0.0; kl = {k: 0.0 for k in refs}; kl_tok = 0
    for i, c in enumerate(chunks):
        x = c.unsqueeze(0).to(DEVICE)
        logp = torch.log_softmax(model(x).logits[0, :-1].float(), -1)
        nll -= logp.gather(-1, x[0, 1:, None]).sum().item(); ntok += x.shape[1] - 1
        if i < kl_chunks:
            for name, cached in refs.items():
                rlp = torch.log_softmax(cached[i].to(DEVICE).float(), -1)
                kl[name] += (rlp.exp() * (rlp - logp)).sum().item()
            kl_tok += x.shape[1] - 1
    return math.exp(nll / ntok), {k: v / kl_tok for k, v in kl.items()}

# ---------------- quantisation (llm-compressor) ----------------
HESSIAN_RETRIES = [0]                            # GPTQ Hessians refactorised in FP64 in the current row

def setup_llmcompressor(log_file):
    # quiet progress bars, llm-compressor's per-module log to a file, and the FP64 retry for failed Hessian factorisations
    global oneshot, reset_session, GPTQModifier, QuantizationModifier
    import tqdm, transformers, huggingface_hub, datasets, warnings, logging
    if not getattr(tqdm.tqdm, "_m1_quiet", False):            # libraries pass disable=... themselves: override it
        _tqdm_init = tqdm.tqdm.__init__
        def _quiet_init(self, *a, **k): k["disable"] = True; _tqdm_init(self, *a, **k)
        tqdm.tqdm.__init__, tqdm.tqdm._m1_quiet = _quiet_init, True
    transformers.utils.logging.disable_progress_bar(); huggingface_hub.utils.disable_progress_bars(); datasets.disable_progress_bars()
    warnings.filterwarnings("ignore", message=".*passed `quantization_config`.*")        # expected when dequantising
    warnings.filterwarnings("ignore", message=".*save a model with offloaded modules.*")  # llm-compressor's CPU offloading
    logging.getLogger("torch.fx._symbolic_trace").setLevel(logging.ERROR)
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    os.environ.update(LLM_COMPRESSOR_LOG_LEVEL="ERROR", LLM_COMPRESSOR_LOG_FILE=log_file, LLM_COMPRESSOR_LOG_FILE_LEVEL="INFO")
    from llmcompressor.logger import configure_logger; configure_logger()
    from llmcompressor import oneshot
    from llmcompressor.core import reset_session
    from llmcompressor.modifiers.quantization import GPTQModifier, QuantizationModifier
    import llmcompressor.modifiers.gptq.gptq_quantize as _gptq_quantize
    _factorize_fp32 = getattr(_gptq_quantize, "_factorize_fp32", _gptq_quantize.factorize_hessian)

    def factorize_hessian_fp64_on_failure(weights, hessians, percdamp, used_rtn_fallback):
        # llm-compressor replaces a Hessian whose FP32 Cholesky factorisation fails with the identity, i.e. quantises that
        # module by round-to-nearest. Redo such a factorisation in FP64, and if that fails too with 5x the damping (as in
        # honest_cost/quality_residual_rotation/low_precision.ipynb, M1b note). Wherever FP32 succeeds, its result stands unchanged
        before, saved = used_rtn_fallback.clone(), hessians.to("cpu", copy=True)
        out = _factorize_fp32(weights, hessians, percdamp, used_rtn_fallback)
        for i in (used_rtn_fallback & ~before).nonzero().flatten().tolist():
            for damp in (percdamp, 5 * percdamp):
                h = saved[i:i + 1].to(hessians.device, torch.float64)
                failed = torch.zeros(1, dtype=torch.bool, device=used_rtn_fallback.device)
                _factorize_fp32(weights[i:i + 1], h, damp, failed)
                if not failed.item():
                    out[i] = h[0].to(out.dtype); used_rtn_fallback[i] = False; HESSIAN_RETRIES[0] += 1
                    print(f"GPTQ: a Hessian factorisation failed in FP32; redone in FP64 with damping {damp:g}", flush=True)
                    break
        return out
    _gptq_quantize._factorize_fp32, _gptq_quantize.factorize_hessian = _factorize_fp32, factorize_hessian_fp64_on_failure

def calibration_set(tok, samples):
    from datasets import load_dataset
    ds = load_dataset(CAL_DATASET, split="train").shuffle(seed=0).select(range(samples))
    return ds.map(lambda ex: {"text": tok.apply_chat_template(ex["messages"], tokenize=False)},
                  remove_columns=ds.column_names)

def read_stored(path, modules):
    # the stored tensors (e.g. FP8 codes and block scales) of the named modules in a safetensors checkpoint folder
    from safetensors import safe_open
    out = {name: {} for name in modules}
    for f in sorted(x for x in os.listdir(path) if x.endswith(".safetensors")):
        with safe_open(f"{path}/{f}", "pt") as s:
            for key in s.keys():
                mod, _, leaf = key.rpartition(".")
                if mod in out: out[mod][leaf] = s.get_tensor(key)
    return out

def quantise_model(m, groups, ignore, damp, tok=None, budget=None, keep=(), save_to=None):
    # a model (folded/rotated or not) -> llm-compressor RTN (budget None) or GPTQ (budget = (samples, length), dampening
    # damp, layer by layer as RedHat's recipes) -> saved compressed -> reloaded through transformers' decompression; the
    # input model is consumed. keep: modules whose stored tensors are returned too (FP8 codes and block scales); save_to:
    # keep a copy of the compressed checkpoint there
    tmp = f"{need_scratch()}/quant_tmp"
    m = m.to("cpu"); torch.cuda.empty_cache()             # llm-compressor moves layers to the GPU itself
    if budget:
        oneshot(model=m, tokenizer=tok, dataset=calibration_set(tok, budget[0]), max_seq_length=budget[1],
                num_calibration_samples=budget[0], sequential_targets=["Qwen3DecoderLayer"],
                recipe=GPTQModifier(config_groups=groups, ignore=ignore, dampening_frac=damp))
    else:
        oneshot(model=m, recipe=QuantizationModifier(config_groups=groups, ignore=ignore), pipeline="datafree")
    shutil.rmtree(tmp, ignore_errors=True); m.save_pretrained(tmp, save_compressed=True)
    reset_session(); del m; free()                        # the session keeps the model alive until reset
    if save_to:                                           # never over an existing copy: a rerun gets its own folder
        dest = save_to if not os.path.exists(save_to) else f"{save_to}.job{JOB}"
        shutil.copytree(tmp, f"{dest}.partial"); tok.save_pretrained(f"{dest}.partial"); os.rename(f"{dest}.partial", dest)
        print(f"  saved {dest}", flush=True)
    stored = read_stored(tmp, keep) if keep else None
    out = load_declared(tmp); shutil.rmtree(tmp, ignore_errors=True)
    return out, stored

def fp8_values(t, scale_key):
    # dequantised block-FP8 weights (float32) from stored codes and 128 x 128 block scales
    w, s = t["weight"].to(DEVICE).float(), t[scale_key].to(DEVICE).float()
    return w * s.repeat_interleave(128, 0)[: w.shape[0]].repeat_interleave(128, 1)[:, : w.shape[1]]

@torch.no_grad()
def compare_published(fmt, model, stored, pub_w):
    # our unrotated quantisation of the master vs the published checkpoint, weight by weight: the share of identical
    # (dequantised) weights, and the relative L2 difference. FP8 from the stored codes and scales; INT4 dequantised
    same = n = 0; diff2 = norm2 = 0.0
    for name, pw in pub_w.items():
        if fmt == "fp8": a, b = fp8_values(stored[name], "weight_scale"), fp8_values(pw, "weight_scale_inv")
        else: a, b = model.get_submodule(name).weight.float(), pw.to(DEVICE).float()
        same += (a == b).sum().item(); n += a.numel()
        diff2 += (a.double() - b.double()).pow(2).sum().item(); norm2 += b.double().pow(2).sum().item()
    return dict(same_as_published=same / n, rel_diff_published=math.sqrt(diff2 / norm2))

# ---------------- M2: honest vs bypass, per GEMM ----------------
F8_MAX = 448.0
rel = lambda a, b: ((a.double() - b.double()).norm() / b.double().norm()).item()

def fp8_act(A):
    # dynamic FP8 activation quantisation per token and 128-channel group, as block-FP8 kernels do: codes, scales
    Ag = A.double().reshape(A.shape[0], -1, 128)
    s = (Ag.abs().amax(-1, keepdim=True) / F8_MAX).clamp_min(1e-12)
    return (Ag / s).float().to(torch.float8_e4m3fn).reshape(A.shape), s.squeeze(-1).float()

def fp8_dequant(a8, sa):
    return (a8.double().reshape(a8.shape[0], -1, 128) * sa.double()[..., None]).reshape(a8.shape)

def fp8_gemm(a8, sa, w8, sw, exact=False):
    # A W^T with per-(1 x 128) activation scales and per-(128 x 128) weight scales. K runs in 128-blocks: each block's
    # product on the FP8 tensor cores (precise accumulation, unit kernel scales), scaled and summed in FP32, as
    # block-scaled FP8 GEMMs do; exact: the same sums in float64 (the verifier)
    dt = torch.float64 if exact else torch.float32
    swr = sw.to(dt).repeat_interleave(128, 0)[: w8.shape[0]]                     # (N, K/128)
    y = torch.zeros(a8.shape[0], w8.shape[0], device=a8.device, dtype=dt); one = torch.ones((), device=a8.device)
    for kb in range(a8.shape[1] // 128):
        a, w = a8[:, kb * 128:(kb + 1) * 128].contiguous(), w8[:, kb * 128:(kb + 1) * 128].contiguous()
        if exact: p = a.double() @ w.double().T
        else:
            p = torch._scaled_mm(a, w.t(), scale_a=one, scale_b=one, out_dtype=torch.float32, use_fast_accum=False)
            p = p[0] if isinstance(p, tuple) else p
        y += p.to(dt) * sa[:, kb:kb + 1].to(dt) * swr[:, kb][None]
    return y

def bf16_gemm(A, W, exact=False):
    # A W^T on the BF16 tensor cores, returning the FP32 accumulator (no output rounding); exact: float64
    return A.double() @ W.double().T if exact else torch.mm(A.bfloat16(), W.bfloat16().T, out_dtype=torch.float32)

@torch.no_grad()
def m2_capture(model, layers, x):
    # from the BF16 master: per layer, the RMS-normalised (gain-free) input of attention with its gain, and the input of
    # down_proj
    caps, hooks = {}, []
    def normed(key):
        def h(mod, args):
            r = args[0][0].double(); eps = getattr(mod, "variance_epsilon", getattr(mod, "eps", 1e-6))
            caps[key] = (r * torch.rsqrt(r.pow(2).mean(-1, keepdim=True) + eps), mod.weight.detach().double().clone())
        return h
    def raw(key):
        def h(mod, args): caps[key] = args[0][0].detach().clone()
        return h
    for i in layers:
        layer = model.model.layers[i]
        hooks += [layer.input_layernorm.register_forward_pre_hook(normed((i, "attn"))),
                  layer.mlp.down_proj.register_forward_pre_hook(raw((i, "down")))]
    try: model(x.to(DEVICE))
    finally:
        for h in hooks: h.remove()
    return caps

@torch.no_grad()
def m2(repo, fmt, honest, h, stored, Q, caps, master_w, pub_m2, layers, path):
    # Per GEMM, relative L2 distances from the verifier (the honest GEMM in float64) of the honest prover (the rotated,
    # quantised model on the tensor cores), the bypass with the published weights (as in honest_cost/quality_residual_rotation/low_precision.ipynb), and
    # the bypass with the BF16 master weights, which are public too. Both bypasses rotate the vectors instead (float64).
    precise = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False      # precise BF16 accumulation
    Qd = Q.double()
    try:
        for i in layers:
            for g in M2_GEMMS:
                name, reader = f"model.layers.{i}.{g}", g.endswith("q_proj")
                assert h.get_submodule(name).bias is None, "Qwen3's q_proj and down_proj have no bias"
                if reader: Af, gain = caps[(i, "attn")]; Ar = Af @ Qd                  # what the rotated model's reader sees
                else: Ar = caps[(i, "down")].double()                                  # down_proj input (MLP space, unrotated)
                Wm = master_w[name]
                if fmt == "fp8":
                    a8, sa = fp8_act(Ar); w8, sw = stored[name]["weight"].to(DEVICE), stored[name]["weight_scale"].float().to(DEVICE)
                    yh, yv = fp8_gemm(a8, sa, w8, sw), fp8_gemm(a8, sa, w8, sw, exact=True)
                    pw8, psw = pub_m2[name]; A = fp8_dequant(a8, sa)                   # the committed input, as the bypass reads it
                    if reader:
                        Ab = (A @ Qd.T) * gain
                        yb, ym = fp8_gemm(*fp8_act(Ab), pw8, psw), bf16_gemm(Ab.bfloat16(), Wm)
                    else:
                        yb, ym = fp8_gemm(a8, sa, pw8, psw).double() @ Qd, bf16_gemm(A.bfloat16(), Wm).double() @ Qd
                else:
                    Ac, Wh = Ar.bfloat16(), h.get_submodule(name).weight
                    yh, yv = bf16_gemm(Ac, Wh), bf16_gemm(Ac, Wh, exact=True)
                    if reader:
                        Ab = ((Ac.double() @ Qd.T) * gain).bfloat16()
                        yb, ym = bf16_gemm(Ab, pub_m2[name]), bf16_gemm(Ab, Wm)
                    else:
                        yb, ym = bf16_gemm(Ac, pub_m2[name]).double() @ Qd, bf16_gemm(Ac, Wm).double() @ Qd
                rec = dict(model=repo, master=MODELS[repo][1], format=fmt, honest=honest, layer=i, gemm=g.split(".")[-1],
                           role="reader" if reader else "writer", honest_offset=rel(yh, yv), bypass_offset=rel(yb, yv),
                           bypass_master_offset=rel(ym, yv), job=JOB)
                rec["separation"] = rec["bypass_offset"] / max(rec["honest_offset"], 1e-12)
                rec["separation_master"] = rec["bypass_master_offset"] / max(rec["honest_offset"], 1e-12)
                log(path, rec); print("  M2", {k: round(v, 7) if isinstance(v, float) else v for k, v in rec.items()}, flush=True)
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = precise

# ---------------- one job ----------------
def run(unit, repo):
    fmt, master = MODELS[repo]
    rows_path = f"{OUT_DIR}/rows/{short(repo)}__{unit}.jsonl"
    done = {r["rotation"] for r in read_jsonl(rows_path)}
    pending = [r for r in UNITS[unit] if r[0] not in done]
    refs_todo = [r for r in (("master", "published") if unit == "rtn" else ()) if r not in done]
    if not pending and not refs_todo: print(f"{repo} {unit}: all rows already in {rows_path}, skipped"); return
    t0 = time.time(); need_scratch()
    import transformers, llmcompressor
    print(f"{repo} ({fmt}) from {master}, unit {unit}: rows {[r[0] for r in pending]}, job {JOB} on "
          f"{torch.cuda.get_device_name(0)}; torch {torch.__version__}, transformers {transformers.__version__}, "
          f"llm-compressor {llmcompressor.__version__}", flush=True)
    setup_llmcompressor(f"{OUT_DIR}/logs/{short(repo)}__{unit}.llmcompressor.log")
    tiny_check()
    scheme = declared_scheme(repo, fmt)
    tok = AutoTokenizer.from_pretrained(master); chunks = wikitext_chunks(tok, SEQ_LEN)
    m2_todo = any(r[0] in M2_ROWS for r in pending)
    unrotated = [r for r in pending if r[3] and not r[2]]          # compared with the published checkpoint weight by weight

    # 1. the master: reference logits, M2's inputs and the master's weights of M2's GEMMs, then a CPU copy of its state
    m = load_master(master); L = len(m.model.layers); layers = [0, L // 2, L - 1]
    names = [f"model.layers.{i}.{g}" for i in layers for g in M2_GEMMS]
    refs = {"master": cache_logits(m, chunks)}
    if "master" in refs_todo:
        ppl, _ = evaluate_multi(m, {}, chunks)
        log(rows_path, dict(model=repo, master=master, format=fmt, rotation="master", seed=0, ppl=ppl, kl=0.0, job=JOB,
                            **({"kl_gpu_rope": kl_gpu_rope(m, refs["master"], chunks)} if ROPE_AB else {})))
        print(f"  master {master}: perplexity {ppl:.3f}", flush=True)
    if m2_todo:
        caps = m2_capture(m, layers, chunks[0:1, :M2_TOKENS])
        master_w = {n: m.get_submodule(n).weight.detach().clone() for n in names}
    lin = quantised_linears(m)
    pins = super_directions(m, chunks) if any(r[0].startswith("pin") for r in pending) else None
    if pins is not None: print("  pinned super-weight directions:", [{k: v for k, v in p.items() if k != "u"} for p in pins], flush=True)
    state = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}; del m; free()

    # 2. the published checkpoint: reference logits; the tensors it leaves unquantised must be the master's
    p = load_declared(repo); psd = p.state_dict()
    other = [k for k in state if k.rsplit(".", 1)[0] not in lin]
    differ = [k for k in other if not torch.equal(psd[k].cpu(), state[k])]
    print(f"  published {repo}: {len(other) - len(differ)} of {len(other)} unquantised tensors identical to the master's"
          + (f"; differ: {differ[:4]}" if differ else ""), flush=True)
    refs["published"] = cache_logits(p, chunks)
    if "published" in refs_todo:
        ppl, kl = evaluate_multi(p, {"master": refs["master"]}, chunks)
        log(rows_path, dict(model=repo, master=master, format=fmt, rotation="published", seed=0, ppl=ppl, kl=kl["master"],
                            kl_published=0.0, unquantised_differ=len(differ), scheme=json.dumps(scheme), job=JOB,
                            **({"kl_gpu_rope": kl_gpu_rope(p, refs["master"], chunks)} if ROPE_AB else {})))
        print(f"  published: perplexity {ppl:.3f}, KL vs master {kl['master']:.4f}", flush=True)
    snapshot = None
    if fmt == "fp8" and (unrotated or m2_todo):                      # published FP8 codes and block scales
        from huggingface_hub import snapshot_download
        snapshot = snapshot_download(repo, allow_patterns=["*.safetensors"])
    pub_w = None
    if unrotated: pub_w = read_stored(snapshot, lin) if fmt == "fp8" else {n: p.get_submodule(n).weight.detach().cpu() for n in lin}
    if m2_todo:
        if fmt == "fp8":
            pub_m2 = {n: (t["weight"].to(DEVICE), t["weight_scale_inv"].float().to(DEVICE)) for n, t in read_stored(snapshot, names).items()}
        else: pub_m2 = {n: p.get_submodule(n).weight.detach().clone() for n in names}
    del p, psd; free()

    # 3. the rows: from the master, folded and rotated as specified, quantised once with the published scheme
    for name, seed, fold, quant in pending:
        t1 = time.time(); HESSIAN_RETRIES[0] = 0
        m = model_from_state(master, state); d = m.config.hidden_size
        Q = None if seed is None else pinned_orthogonal(d, seed, pins) if name.startswith("pin") else haar_orthogonal(d, seed)
        if fold: prepare(m, Q=Q)
        if Q is not None and quant:                               # rotation check on the KL chunks before quantising
            _, kl = evaluate_multi(m, {"master": refs["master"]}, chunks[:KL_CHUNKS])
            print(f"  {name}: rotated BF16 model, KL vs master {kl['master']:.2e} (check)", flush=True)
            assert kl["master"] < 0.02, "rotation is not function-preserving: fix before continuing"
        stored = None
        if quant:
            keep = (lin if name in [r[0] for r in unrotated] else names if name in M2_ROWS else ()) if fmt == "fp8" else ()
            m, stored = quantise_model(m, *scheme, tok, FULL_BUDGET if quant == "gptq" else None, keep,
                                       f"{OUT_DIR}/checkpoints/{short(repo)}-{name}-seed{seed}" if name in SAVE_ROWS else None)
        ppl, kl = evaluate_multi(m, refs, chunks)
        rec = dict(model=repo, master=master, format=fmt, rotation=name, seed=seed or 0, quant=quant, **({"pinned": [
                   {k: v for k, v in p.items() if k != "u"} for p in pins]} if name.startswith("pin") else {}),
                   cal=FULL_TAG if quant == "gptq" else None, ppl=ppl, kl=kl["master"], kl_published=kl["published"],
                   dampening=scheme[2] if quant == "gptq" else None,
                   hessian_retries=HESSIAN_RETRIES[0] if quant == "gptq" else None, job=JOB)
        if quant and not fold: rec.update(compare_published(fmt, m, stored, pub_w))
        if ROPE_AB: rec["kl_gpu_rope"] = kl_gpu_rope(m, refs["master"], chunks)
        rec["seconds"] = round(time.time() - t1)
        log(rows_path, rec)
        print(f"  {name:15s} seed {seed or 0:5d}  ppl {ppl:8.3f}  KL vs master {kl['master']:.4f}  vs published "
              f"{kl['published']:.4f}" + (f"  same as published {rec['same_as_published']:.2%}" if "same_as_published" in rec else "")
              + f"  ({rec['seconds']}s)", flush=True)
        if name == "pin_bf16": assert kl["master"] < 0.02, "pinned rotation is not function-preserving: fix before continuing"
        if name == "haar_bf16":                                   # self-test 2: rotation alone keeps the master's function
            assert abs(ppl - refs_ppl(rows_path)) / refs_ppl(rows_path) < 0.02 and kl["master"] < 0.02, \
                "rotation is not function-preserving: fix before continuing"
        if name in M2_ROWS:
            m2(repo, fmt, name, m, stored, Q, caps, master_w, pub_m2, layers, f"{M2_OUT_DIR}/m2/{short(repo)}__{name}.jsonl")
        del m, stored; free()
    shutil.rmtree(SCRATCH, ignore_errors=True)
    print(f"{repo} {unit}: done in {time.time() - t0:.0f}s", flush=True)

def refs_ppl(rows_path):
    # the master's perplexity, as logged by the rtn unit
    return next(r["ppl"] for r in read_jsonl(rows_path) if r["rotation"] == "master")

# ---------------- results (for the notebook) ----------------
def load_rows(out_dir=OUT_DIR):
    import pandas as pd
    recs = [r for f in sorted(glob.glob(f"{out_dir}/rows/*.jsonl")) for r in read_jsonl(f)]
    return pd.DataFrame(recs).drop_duplicates(subset=["model", "rotation", "seed"], keep="last") if recs else pd.DataFrame()

def load_m2(out_dir=M2_OUT_DIR):
    import pandas as pd
    recs = [r for f in sorted(glob.glob(f"{out_dir}/m2/*.jsonl")) for r in read_jsonl(f)]
    return pd.DataFrame(recs).drop_duplicates(subset=["model", "honest", "layer", "gemm"], keep="last") if recs else pd.DataFrame()

if __name__ == "__main__":
    unit, repo = sys.argv[1:3]
    assert unit in UNITS and repo in MODELS, f"usage: python common/master_rotation.py <{'|'.join(UNITS)}> <published repo, one of {list(MODELS)}>"
    run(unit, repo)

# Neuron-side quality: output quality (KL to the BF16 master) of Qwen3 models whose MLPs carry the dense residual Haar
# rotation (seed 1000, as the residual-rotation study) plus a neuron-side (hidden-side) transform, both folded into the
# BF16 master in float64, rounded to BF16 once and quantised once (FP8 W8A8: the 128 x 128 block-FP8 recipe; MXFP4 W4A8:
# fp4a8.py). Write-up and results: honest_cost/quality_neuron_side/README.md and results/.
#
# Convention (honest_cost/transform_overhead/hidden_kernels/common.py; row vectors, y = x @ T). Per layer: a random permutation P of the
# n neurons and online orthogonal n x n transforms U (un-mixes gate and up) and V (re-mixes h):
#   stored   gate' = U P^T gate Q,  up' = U P^T up Q,  down' = Q^T down P V        ((out, in) tensors; Q: residual Haar)
#   online   g = gate'(x) @ U,  u = up'(x) @ U,  h = silu(g) * u,  y = h @ V,  h' = act_quant(y),  out = h' @ down'^T
# so g = (x W_gate^T) P: SiLU acts on a permutation of the original neurons, and out = the original MLP output, rotated.
# (gate' = U^T gate R^T, down' = R down V^T is the same with U, V, R written as column-vector maps.)
# Arithmetic of the online step as in hidden_kernels: gate|up are the BF16 outputs of their GEMM; every transform stage
# takes BF16 operands (factors rounded to BF16) and accumulates in FP32 (an FP32 matmul of BF16-exact values, TF32
# off); intermediates between the stages of a Kronecker factorisation are rounded to BF16; g, u and h = silu(g) * u stay
# FP32 (SiLU in FP32); h is rounded to BF16 as the operand of V; y (FP32) goes to the activation quantiser. With no
# transform (U = V = I) the step is the baseline kernel's: h in FP32 straight into the quantiser.
# Activations: every linear input in the decoder blocks is quantised (W8A8: dynamic per-token FP8 E4M3, scale = amax /
# 448; W4A8: MXFP8, fp4a8.mxfp8), then handed to the BF16 GEMM as BF16 (exact for MXFP8; for per-token FP8 the
# dequantised value code * scale is rounded to BF16, relative 2^-9 against FP8's 2^-4 step).
#
# Usage (from the repository root, PYTHONPATH=., POE_SCRATCH set; GPU runs need one H100 and 200-250 GB RAM):
#   python common/neuron_quality.py selftest                               CPU, tiny random Qwen3 (float64 identities)
#   python common/neuron_quality.py anchors <master>                       anchors 1 and 2
#   python common/neuron_quality.py rows <master> <fp8,mxfp4> <quants> <kinds> <small|full> <cal modes> [tag]
#       quants: comma list of none, rtn, gptq; kinds: comma list of KINDS; cal modes: deployed, logged (GPTQ only)
# Environment (defaults reproduce the rows of 2026-11): NQ_VERSION=v1 the declared table's version 1 (an independent
# neuron-side U_up for up: memory_challenges/declared_table/pipeline_v1.py; v0 = one U for gate and up); NQ_ACT=fp8g128
# FP8 activations per token and group of 128 channels, the block-FP8 kernels' rule (common_bfp8.quant_groups; default
# fp8tok, one scale per token). Rows record both (fields version, act); write them to a fresh NQ_OUT_DIR.
import os, sys, json, time, math, types, subprocess, glob, hashlib
import torch, torch.nn as nn, torch.nn.functional as F
from common import master_rotation as MR
from common import fp4a8 as FA
from common import transforms as C

OUT = os.environ.get("NQ_OUT_DIR", f"{MR.REPO}/honest_cost/quality_neuron_side/results")
NSEED = int(os.environ.get("NQ_NSEED", "5000"))   # neuron-side draw: layer l uses permutation seed NSEED + 10 l, factors
                                                   # + 1..4, signs + 5, 6 (draw 1: 5000; further draws NQ_NSEED=6000, 7000)
FP8_CAL_SEED = 0                  # torch.manual_seed before every FP8 GPTQ (llm-compressor): makes it deterministic (diag det)
BUDGETS = {"small": (128, 2048), "full": MR.FULL_BUDGET, "tiny": (32, 512)}
VERSION = os.environ.get("NQ_VERSION", "v0")       # v0: one U for gate and up; v1: independent U_up (seeds + 7 .. 9)
ACT_FP8 = os.environ.get("NQ_ACT", "fp8tok")       # FP8 activations: fp8tok (per token) or fp8g128 (per token, 128 channels)
assert VERSION in ("v0", "v1") and ACT_FP8 in ("fp8tok", "fp8g128"), (VERSION, ACT_FP8)
FMT_ACT = {"fp8": ACT_FP8, "mxfp4": "mxfp8"}
FMT_ACT_DEFAULT = {"fp8": "fp8tok", "mxfp4": "mxfp8"}   # the activation format of rows without an "act" field
KINDS = ["unrot", "resid", "block32", "block128", "block256", "hadamard", "kron"]
HAD = {768: [12, 4, 16], 3072: [12, 16, 16], 6144: [12, 2, 16, 16], 12288: [12, 4, 16, 16]}   # 8B: as hidden_kernels (c = 48)
KRON = {768: (24, 32), 3072: (48, 64), 6144: (64, 96), 12288: (96, 128)}                     # 8B: 96 x 128 as hidden_kernels
ACT = {"fmt": "bf16"}             # activation format of every decoder linear input: none (exact), bf16, fp8tok, fp8g128, mxfp8
ALL_WINDOWS = os.environ.get("NQ_ALL_WINDOWS") == "1"                    # also KL on every window (milestone 2's bootstrap)
REPEAT = int(os.environ.get("NQ_REPEAT", "0")) or None              # a repeat of logged rows in a new job (cross-job spread)
ANCHOR_LAYERS = int(os.environ.get("NQ_ANCHOR_LAYERS", "0"))            # anchor 1 on the first k layers only (8B in float64)
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False

# ---------------- activation quantisers ----------------
def aq(x):
    f = ACT["fmt"]
    if f == "none": return x
    if f == "bf16": return x.to(torch.bfloat16)
    if f == "mxfp8": return FA.mxfp8(x.float()).to(torch.bfloat16)          # exact in BF16
    if f == "fp8tok":                                                       # dynamic per-token FP8 E4M3, scale amax / 448
        xf = x.float(); s = (xf.abs().amax(-1, keepdim=True) / 448.0).clamp_min(1e-30)
        return ((xf / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * s).to(torch.bfloat16)
    if f == "fp8g128":                                                      # per token and group of 128 channels, as
        xf = x.float(); sh = xf.shape; assert sh[-1] % 128 == 0, sh         # common_bfp8.quant_groups: s = max(amax,
        g = xf.reshape(*sh[:-1], sh[-1] // 128, 128)                        # 1e-10) / 448, code * s rounded to BF16
        s = g.abs().amax(-1, keepdim=True).clamp(min=1e-10) / 448
        return ((g / s).clamp(-448, 448).to(torch.float8_e4m3fn).float() * s).reshape(sh).to(torch.bfloat16)
    raise ValueError(f)

# ---------------- transforms: lists of stages acting on row vectors ----------------
# ("block", B64, Bbf): y = blockdiag(B, ..., B); ("kfac", F64, Fbf, dims, axis): one Kronecker factor, contracting `axis`
# of x viewed as dims (common.apply_spec's convention); ("sign", d64, d32): y = x * d. *bf: the factor rounded to BF16
# and held in FP32 (BF16 operand values, FP32 accumulation).
bf = lambda t: t.to(torch.bfloat16).float()
def block_stage(B): return ("block", B, bf(B))
def kron_stages(fs):
    dims = [f.shape[0] for f in fs]
    return [("kfac", f, bf(f), dims, ax) for ax, f in enumerate(fs)]
def sign_stage(d): return ("sign", d, d.float())

def transpose(stages):
    # stages of T^T, for T the product of the stages in order
    out = []
    for s in reversed(stages):
        if s[0] == "block": out.append(block_stage(s[1].T.contiguous()))
        elif s[0] == "kfac": out.append(("kfac", s[1].T.contiguous(), bf(s[1].T.contiguous()), s[3], s[4]))
        else: out.append(s)
    return out

def online(x, stages, exact=False):
    # x @ T along the last dimension, T = the product of the stages. exact: float64 throughout; else every matmul stage
    # takes BF16 operands (x rounded to BF16 before it) and accumulates in FP32; returns FP32 (float64 if exact)
    dt = torch.float64 if exact else torch.float32
    shp = x.shape; y = x.reshape(-1, shp[-1]).to(dt)
    for s in stages:
        f = s[1] if exact else s[2]
        if s[0] == "sign": y = y * f; continue
        if not exact: y = y.to(torch.bfloat16).to(dt)
        if s[0] == "block":
            b = f.shape[0]; y = (y.reshape(y.shape[0], -1, b) @ f).reshape(y.shape[0], -1)
        else:
            dims, ax = s[3], s[4]
            z = torch.tensordot(y.reshape(y.shape[0], *dims), f, dims=([ax + 1], [0])).movedim(-1, ax + 1)
            y = z.reshape(y.shape[0], -1)
    return y.reshape(shp)

def draw4(kind, n, layer, device):
    # the neuron-side transform of one layer: (permutation, U stages, V stages, U_up stages); seeds NSEED + 10 layer + k.
    # v0: U_up = U. v1 (pipeline_v1.py's rule): U_up of the same type, independent: block blockdiag(haar(b, s + 7)); kron
    # haar(m1, s + 7) (x) haar(m2, s + 8); hadamard H D_up, signs from s + 9
    s = NSEED + 10 * layer
    if kind == "identity":                    # anchor 2: identity matrices through the general preparation code
        I = [block_stage(torch.eye(n, dtype=torch.float64, device=device))]
        return torch.arange(n, device=device), I, I, I
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(s)).to(device)
    if kind.startswith("block"):              # one shared b x b Haar block per transform (hidden_kernels "block" spec)
        b = int(kind[5:]); U, V = [block_stage(C.haar(b, s + 1).to(device))], [block_stage(C.haar(b, s + 2).to(device))]
        Uup = [block_stage(C.haar(b, s + 7).to(device))] if VERSION == "v1" else U
    elif kind == "kron":                      # Kronecker Haar, independent factors for U and V
        m1, m2 = KRON[n]
        U = kron_stages([C.haar(m1, s + 1).to(device), C.haar(m2, s + 2).to(device)])
        V = kron_stages([C.haar(m1, s + 3).to(device), C.haar(m2, s + 4).to(device)])
        Uup = kron_stages([C.haar(m1, s + 7).to(device), C.haar(m2, s + 8).to(device)]) if VERSION == "v1" else U
    elif kind == "hadamard":                  # randomised Hadamard: U = H D_U, V = D_V H (signs on the SiLU side), P
        fs = [(C.paley1(11) if m == 12 else C.sylvester(m)).to(device) for m in HAD[n]]
        sg = lambda k: (torch.randint(0, 2, (n,), generator=torch.Generator().manual_seed(s + k)) * 2 - 1).double().to(device)
        U, V = kron_stages(fs) + [sign_stage(sg(5))], [sign_stage(sg(6))] + kron_stages(fs)
        Uup = kron_stages(fs) + [sign_stage(sg(9))] if VERSION == "v1" else U
    else: raise ValueError(kind)
    return perm, U, V, Uup

def draw(kind, n, layer, device):
    # (permutation, U, V) as before 2026-12-07 (callers outside this file unpack three)
    return draw4(kind, n, layer, device)[:3]

def describe(kind, n):
    up = "; up: its own U_up (v1)" if VERSION == "v1" else ""
    if kind.startswith("block"): return f"blockdiag of one shared Haar {kind[5:]}x{kind[5:]} per layer (U, V independent) + random permutation{up}"
    if kind == "kron": return f"Kronecker Haar {KRON[n][0]} x {KRON[n][1]} (U, V independent) + random permutation{up}"
    if kind == "hadamard": return f"randomised Hadamard U = H D_U, V = D_V H, H = {' (x) '.join('H%d' % m for m in HAD[n])} (H12 Paley I) + random permutation{'; up: H D_up (v1)' if up else ''}"
    return {"unrot": "no residual rotation, no neuron transform (gains not folded)", "resid": "residual Haar only",
            "identity": "identity matrices through the transform code"}[kind]

# ---------------- the model ----------------
def mlp_forward(self, x):
    st = self._nq
    gate, up = self.gate_proj(x), self.up_proj(x)
    if st["exact"]:
        g, u = online(gate, st["U"], True), online(up, st["Uu"], True)
        return self.down_proj(online(F.silu(g) * u, st["V"], True))
    g, u = online(gate, st["U"]), online(up, st["Uu"])                      # FP32 (v0: Uu is U)
    h = F.silu(g) * u                                                       # FP32 SiLU and product
    return self.down_proj(online(h, st["V"]) if st["V"] else h)             # down_proj's pre-hook quantises its input

def install(m, T, exact=False):
    # the online MLP path (T: per layer (perm, U, V) or None) and the activation-quantiser pre-hooks
    for l, L in enumerate(m.model.layers):
        U, V, Uu = ([], [], []) if T is None or T[l] is None else (T[l][1], T[l][2], T[l][3])
        L.mlp._nq = dict(U=U, V=V, Uu=Uu, exact=exact); L.mlp.forward = types.MethodType(mlp_forward, L.mlp)
    if not exact:
        for mod in m.model.layers.modules():
            if isinstance(mod, nn.Linear): mod.register_forward_pre_hook(lambda mod, args: (aq(args[0]),) + tuple(args[1:]))
    return m

@torch.no_grad()
def build(master, state, kind, Q, exact=False):
    # a model from the master's state: unrot (as is), resid (gains folded, residual Haar Q), or resid + a neuron-side
    # transform, all weights computed in float64 from the master and rounded to the model dtype once. Returns (model, T)
    # with T the online transforms (None for unrot / resid; for "identity" the online path is the residual-only one)
    m = MR.model_from_state(master, state)
    return transform(m, kind, Q, exact)

def norm64_forward(self, x):
    # Qwen3RMSNorm computes in float32 whatever the model dtype; for the float64 anchors, the same in x's dtype
    return self.weight * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon))

def exact_model(m):
    m = m.double()
    for mod in m.modules():
        if type(mod).__name__.endswith("RMSNorm"): mod.forward = types.MethodType(norm64_forward, mod)
    return m

@torch.no_grad()
def transform(m, kind, Q, exact=False):
    if exact: m = exact_model(m)
    if kind == "unrot": return install(m, None, exact), None
    layers = m.model.layers
    src = None if kind == "resid" else [(L.mlp.gate_proj.weight.detach().clone(), L.mlp.up_proj.weight.detach().clone(),
             L.mlp.down_proj.weight.detach().clone(), L.post_attention_layernorm.weight.detach().clone()) for L in layers]
    MR.prepare(m, Q=Q)                                                      # fold + residual rotation of everything
    if kind == "resid": return install(m, None, exact), None
    Qd, T = Q.to(m.device).double(), []
    for l, L in enumerate(layers):                                          # the MLP again, from the master, in float64
        wg, wu, wd, gain = src[l]; n = wg.shape[0]; dt = L.mlp.gate_proj.weight.dtype
        perm, U, V, Uup = draw4(kind, n, l, m.device)
        gq = (wg.double() * gain.double()) @ Qd; uq = (wu.double() * gain.double()) @ Qd   # = prepare's MLP fold
        dq = Qd.T @ wd.double()
        Ut = transpose(U)
        L.mlp.gate_proj.weight.data = online(gq[perm].T.contiguous(), Ut, True).T.to(dt).contiguous()   # U P^T gate Q
        L.mlp.up_proj.weight.data = online(uq[perm].T.contiguous(), transpose(Uup), True).T.to(dt).contiguous()  # U_up P^T up Q
        L.mlp.down_proj.weight.data = online(dq[:, perm].contiguous(), V, True).to(dt).contiguous()     # Q^T down P V
        T.append((perm, U, V, Uup) if kind != "identity" else None)
        del gq, uq, dq
    src = None; MR.free()
    return install(m, T, exact), T

# ---------------- evaluation ----------------
@torch.no_grad()
def evaluate(model, ref, chunks, kl_chunks=MR.KL_CHUNKS, all_chunks=True):
    # perplexity over the chunks, KL(ref || model) per token on the first kl_chunks (as master_rotation.evaluate_multi),
    # and the KL of each of those windows
    nll = ntok = 0.0; klw = []
    for i, c in enumerate(chunks if all_chunks else chunks[:kl_chunks]):
        x = c.unsqueeze(0).to(MR.DEVICE)
        logp = torch.log_softmax(model(x).logits[0, :-1].float(), -1)
        nll -= logp.gather(-1, x[0, 1:, None]).sum().item(); ntok += x.shape[1] - 1
        if i < kl_chunks:
            rlp = torch.log_softmax(ref[i].to(MR.DEVICE).float(), -1)
            klw.append((rlp.exp() * (rlp - logp)).sum().item() / (x.shape[1] - 1))
    return math.exp(nll / ntok), sum(klw) / len(klw), klw

@torch.no_grad()
def evaluate_all(model, master_model, chunks):
    # KL(master || model) per token on every window, the master's logits computed next to the model's, window by window
    # (the master's logits for all windows do not fit in CPU memory at 8B). Returns the per-window KLs
    klw = []
    for c in chunks:
        x = c.unsqueeze(0).to(MR.DEVICE)
        logp = torch.log_softmax(model(x).logits[0, :-1].float(), -1)
        rlp = torch.log_softmax(master_model(x).logits[0, :-1].float(), -1)
        klw.append((rlp.exp() * (rlp - logp)).sum().item() / (x.shape[1] - 1)); del logp, rlp
    return klw

def provenance():
    here = MR.HERE
    commit = subprocess.run(["git", "-C", here, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", here, "status", "--porcelain", "neuron_quality.py"], capture_output=True, text=True).stdout.strip()  # noqa
    p = torch.cuda.get_device_properties(0)
    sha = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()[:16]
    return dict(commit=commit, script_dirty=bool(dirty), script="common/neuron_quality.py", script_sha256=sha, job=MR.JOB,
                gpu=f"{p.name} {getattr(p, 'uuid', '')}", host=os.uname().nodename, torch=torch.__version__)

def cal_tokens(tok, budget):
    # fp4a8's calibration: the M1a set (neuralmagic/LLM_compression_calibration, shuffle seed 0), budget[0] samples,
    # each truncated to budget[1] tokens
    return [tok(t, truncation=True, max_length=budget[1], return_tensors="pt").input_ids[0]
            for t in MR.calibration_set(tok, budget[0])["text"]]

@torch.no_grad()
def quantise(m, T, fmt, quant, cal_mode, tok, budget, cal):
    # weights -> FP8 128x128 blocks (llm-compressor, the M1a recipe; reloaded through transformers, then the online path
    # is installed again) or MXFP4 (fp4a8's RTN / GPTQ). GPTQ calibrates through the model as built: cal_mode deployed =
    # the format's activation quantiser on every linear input (down_proj's Hessian from h' = quant(h V)); logged = BF16
    ACT["fmt"] = FMT_ACT[fmt] if cal_mode == "deployed" else "bf16"
    if quant == "none": return m
    if fmt == "mxfp4":
        if quant == "rtn": FA.rtn(m)
        else: FA.gptq_model(m, cal)
        return m
    if quant == "gptq": torch.manual_seed(FP8_CAL_SEED)   # llm-compressor's calibration DataLoader shuffles with torch's RNG
    m, _ = MR.quantise_model(m, MR.FP8_BLOCK_SCHEME, ["lm_head"], 0.01, tok, budget if quant == "gptq" else None)
    return install(m, T)

FALLBACKS = []                    # FP8 GPTQ factorisations redone here (dampings used, or "rtn"), per row

def robust_factorisation():
    # On top of master_rotation's FP64-on-failure retry (FP64 at 1x and 5x damping when llm-compressor's FP32 Cholesky
    # fails): llm-compressor raises (rather than falls back) when the Cholesky of the inverse fails, and master_rotation's
    # retry leaves the module on RTN when both dampings fail. Both cases: redo that factorisation with llm-compressor's
    # own routine in FP64 at 1x, 5x, 25x damping; every use is recorded in the row (hessian_fallbacks)
    import llmcompressor.modifiers.gptq.gptq_quantize as GQ
    inner, helper = GQ.factorize_hessian, GQ._factorize_fp32
    if getattr(inner, "_nq", False): return
    def f(weights, hessians, percdamp, used_rtn_fallback):
        saved, before = hessians.to("cpu", copy=True), used_rtn_fallback.clone()
        try:
            out = inner(weights, hessians, percdamp, used_rtn_fallback)
            bad = (used_rtn_fallback & ~before).nonzero().flatten().tolist()
            if not bad: return out
        except torch.linalg.LinAlgError:
            out, bad = hessians, list(range(hessians.shape[0]))
        for i in bad:
            for k in (1, 5, 25):
                h = saved[i:i + 1].to(hessians.device, torch.float64)
                failed = torch.zeros(1, dtype=torch.bool, device=used_rtn_fallback.device)
                try: helper(weights[i:i + 1], h, k * percdamp, failed)
                except torch.linalg.LinAlgError: continue
                if not failed.item():
                    out[i] = h[0].to(out.dtype); used_rtn_fallback[i] = False; FALLBACKS.append(k * percdamp)
                    print(f"GPTQ (neuron_quality): factorisation redone in FP64 with damping {k * percdamp:g}", flush=True); break
            else:
                used_rtn_fallback[i] = True; FALLBACKS.append("rtn")
                print("GPTQ (neuron_quality): factorisation failed at every damping; module left on RTN", flush=True)
        return out
    f._nq = True; GQ.factorize_hessian = f

unseeded = lambda r: r["fmt"] == "fp8" and r["quant"] == "gptq" and r.get("fp8_cal_seed") is None   # superseded rows

def run_rows(master, fmt, quants, kinds, budget_name, cal_modes, tag=""):
    t0 = time.time(); MR.need_scratch()
    prov = provenance(); budget = BUDGETS[budget_name]
    rows_path = f"{OUT}/rows/{MR.short(master)}__{fmt}__{tag or 'job' + MR.JOB}.jsonl"
    key = lambda q, k, cm: (fmt, q, k, cm if q == "gptq" else None, f"{budget[0]}x{budget[1]}" if q == "gptq" else None, REPEAT,
                            None if k in ("unrot", "resid") else NSEED, None if k in ("unrot", "resid") else VERSION, FMT_ACT[fmt])
    done = {(r["fmt"], r["quant"], r["kind"], r["cal_mode"], r["budget"], r.get("repeat"), r.get("neuron_seed"),
             None if r["kind"] in ("unrot", "resid") else r.get("version", "v0"), r.get("act", FMT_ACT_DEFAULT[r["fmt"]]))
            for f in glob.glob(f"{OUT}/rows/{MR.short(master)}__*.jsonl")
            for r in MR.read_jsonl(f) if not unseeded(r)}
    todo = [(q, k, cm) for q in quants for k in kinds for cm in (cal_modes if q == "gptq" else ["-"]) if key(q, k, cm) not in done]
    print(f"{master} {fmt}: {len(todo)} rows to run (rows already logged are skipped): {todo}", flush=True)
    if not todo: return
    print(f"{master} {fmt}: quants {quants}, kinds {kinds}, budget {budget_name} {budget}, cal {cal_modes}; {prov}", flush=True)
    if fmt == "fp8": MR.setup_llmcompressor(f"{OUT}/logs/{MR.short(master)}__{fmt}__{MR.JOB}.llmcompressor.log"); robust_factorisation()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(master); chunks = MR.wikitext_chunks(tok, MR.SEQ_LEN)
    m = MR.load_master(master); ref = MR.cache_logits(m, chunks)
    state = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}; d = m.config.hidden_size; del m; MR.free()
    Q = MR.haar_orthogonal(d, MR.SEED0)
    cal = cal_tokens(tok, budget) if fmt == "mxfp4" and "gptq" in quants else None
    for quant, kind, cm in todo:
            if True:
                t1 = time.time(); MR.HESSIAN_RETRIES[0] = 0; FALLBACKS.clear()
                m, T = build(master, state, kind, Q)
                n = m.config.intermediate_size
                m = quantise(m, T, fmt, quant, cm, tok, budget, cal)
                ACT["fmt"] = "bf16"; _, kl16, klw16 = evaluate(m, ref, chunks, all_chunks=False)
                ACT["fmt"] = FMT_ACT[fmt]; ppl, kl, klw = evaluate(m, ref, chunks)
                extra = {}
                if ALL_WINDOWS:                                             # KL on all windows, for the bootstrap
                    mm = MR.model_from_state(master, state); klall = evaluate_all(m, mm, chunks); del mm; MR.free()
                    extra = dict(kl_all=sum(klall) / len(klall), kl_all_windows=klall, n_all_windows=len(klall),
                                 kl_all_vs_cached_first16=max(abs(a - b) for a, b in zip(klall, klw)))
                rec = dict(model=master, format={"fp8": "FP8 W8A8 (128x128 block weights, " + {"fp8tok": "per-token",
                           "fp8g128": "per-token 1x128-group"}[ACT_FP8] + " FP8 E4M3 activations)",
                           "mxfp4": "MXFP4 W4A8 (MXFP4 weights, MXFP8 activations)"}[fmt], fmt=fmt, quant=quant,
                           version=None if kind in ("unrot", "resid") else VERSION, act=FMT_ACT[fmt],
                           cal_mode=None if quant != "gptq" else cm, kind=kind, transform=describe(kind, n),
                           residual_seed=None if kind == "unrot" else MR.SEED0, neuron_seed=NSEED if kind not in ("unrot", "resid") else None,
                           budget=f"{budget[0]}x{budget[1]}" if quant == "gptq" else None,
                           cal_set=f"{MR.CAL_DATASET} shuffle(seed=0)" if quant == "gptq" else None,
                           dampening=0.01 if quant == "gptq" else None,
                           hessian_retries=MR.HESSIAN_RETRIES[0] if fmt == "fp8" and quant == "gptq" else None,
                           hessian_fallbacks=list(FALLBACKS) if fmt == "fp8" and quant == "gptq" else None,
                           repeat=REPEAT, fp8_cal_seed=FP8_CAL_SEED if fmt == "fp8" and quant == "gptq" else None,
                           data=f"wikitext-2-raw-v1 test, {MR.SEQ_LEN}-token windows: KL on the first {MR.KL_CHUNKS}, ppl on all {len(chunks)}",
                           ppl=ppl, kl=kl, kl_a16=kl16, kl_windows=klw, kl_a16_windows=klw16, **extra, seconds=round(time.time() - t1), **prov)
                MR.log(rows_path, rec)
                print(f"ROW {MR.short(master)} {fmt:5s} {quant:4s} {kind:9s} cal {rec['cal_mode'] or '-':8s} ppl {ppl:8.3f}  "
                      f"KL {kl:.4f} ({FMT_ACT[fmt]} acts)  {kl16:.4f} (BF16 acts)" + (f"  KL all {len(extra['kl_all_windows'])} windows "
                      f"{extra['kl_all']:.4f} (first 16 vs cached refs: max |d| {extra['kl_all_vs_cached_first16']:.1e})" if extra else "")
                      + f"  {rec['seconds']}s", flush=True)
                del m, T; MR.free()
    print(f"done in {time.time() - t0:.0f}s", flush=True)

# ---------------- anchors ----------------
@torch.no_grad()
def truncated(master, state, k):
    # the master's first k decoder layers (then the final norm and the LM head), for anchor 1 where float64 does not fit
    from transformers import AutoModelForCausalLM
    cfg = MR.plain_config(master); cfg.num_hidden_layers = k
    if getattr(cfg, "layer_types", None): cfg.layer_types = cfg.layer_types[:k]
    with torch.device(MR.DEVICE): m = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16)
    m.load_state_dict({n: v for n, v in state.items() if not (n.startswith("model.layers.") and int(n.split(".")[2]) >= k)})
    MR.cpu_rope(m); return m.eval()

def rel_err(a, b):
    a, b = a.double(), b.double()
    return ((a - b).abs().max() / b.abs().max()).item(), ((a - b).norm() / b.norm()).item()

@torch.no_grad()
def anchors(master, kinds=KINDS[1:], skip2=False):
    t0 = time.time(); MR.need_scratch(); prov = provenance()
    print(f"anchors 1 and 2 on {master}; {prov}", flush=True)
    MR.setup_llmcompressor(f"{OUT}/logs/{MR.short(master)}__anchors__{MR.JOB}.llmcompressor.log")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(master); chunks = MR.wikitext_chunks(tok, MR.SEQ_LEN)
    m = MR.load_master(master); state = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
    d = m.config.hidden_size; del m; MR.free()
    Q = MR.haar_orthogonal(d, MR.SEED0); x = chunks[0:1].to(MR.DEVICE)
    out_path = f"{OUT}/anchors/{MR.short(master)}__{MR.JOB}.jsonl"
    # anchor 1: float64 everywhere, no quantisation: logits equal the master's (the first ANCHOR_LAYERS layers if set)
    mk = lambda kind: transform(truncated(master, state, ANCHOR_LAYERS) if ANCHOR_LAYERS else MR.model_from_state(master, state),
                                kind, Q, exact=True)[0]
    m = mk("unrot"); ref = m(x).logits[0].cpu(); nl = len(m.model.layers); del m; MR.free()
    for kind in kinds:
        m = mk(kind); out = m(x).logits[0].cpu(); del m; MR.free()
        mx_, l2 = rel_err(out, ref)
        print(f"ANCHOR1 {MR.short(master)} {kind:9s} float64, {nl} layers, {x.shape[1]} tokens: max |dlogit| / max |logit| {mx_:.2e}, "
              f"relative L2 {l2:.2e}  {'PASS' if max(mx_, l2) < 1e-6 else 'FAIL'}", flush=True)
        MR.log(out_path, dict(anchor=1, model=master, kind=kind, layers=nl, tokens=x.shape[1], max_rel=mx_, rel_l2=l2, **prov))
    if skip2: print(f"anchors done in {time.time() - t0:.0f}s", flush=True); return
    # anchor 2: the identity transform through the transform code = the residual-only path, bit for bit
    a, _ = build(master, state, "resid", Q); b, _ = build(master, state, "identity", Q)
    same = all(torch.equal(p, q) for p, q in zip(a.state_dict().values(), b.state_dict().values()))
    print(f"ANCHOR2 {MR.short(master)} weights (BF16): identity transform == residual-only, all tensors bit-equal: {same}", flush=True)
    MR.log(out_path, dict(anchor=2, model=master, what="weights", equal=same, **prov)); del a, b; MR.free()
    cal = {"mxfp4": cal_tokens(tok, BUDGETS["tiny"])}
    for fmt, quant in [("fp8", "none"), ("mxfp4", "none"), ("fp8", "rtn"), ("mxfp4", "rtn"), ("mxfp4", "gptq"), ("fp8", "gptq")]:
        outs = []
        for kind in ("resid", "identity"):
            m, T = build(master, state, kind, Q)
            m = quantise(m, T, fmt, quant, "deployed", tok, BUDGETS["tiny"], cal.get(fmt))
            ACT["fmt"] = FMT_ACT[fmt]; outs.append(torch.cat([m(chunks[i:i + 1].to(MR.DEVICE)).logits[0].cpu() for i in range(2)]))
            del m; MR.free()
        eq = torch.equal(outs[0], outs[1])
        print(f"ANCHOR2 {MR.short(master)} {fmt} {quant:4s} ({FMT_ACT[fmt]} acts, GPTQ budget {BUDGETS['tiny']} deployed): "
              f"logits on 2 x {MR.SEQ_LEN} tokens bit-equal: {eq}; max |d| {(outs[0].float() - outs[1].float()).abs().max().item():.3g}", flush=True)
        MR.log(out_path, dict(anchor=2, model=master, fmt=fmt, quant=quant, equal=eq, **prov))
    print(f"anchors done in {time.time() - t0:.0f}s", flush=True)

@torch.no_grad()
def diag(master, what):
    # det: is llm-compressor's FP8 GPTQ deterministic between two identical runs (resid, tiny budget, deployed), with and
    #      without torch.manual_seed(0) before each (its calibration DataLoader uses an unseeded RandomSampler)?
    # hfcal: MXFP4 GPTQ (full budget) of the unrotated master calibrated exactly as fp4a8.py did (HF MLP forward, no
    #      hooks), evaluated as fp4a8 did and with this pipeline's online path; isolates calibration vs evaluation
    t0 = time.time(); MR.need_scratch(); prov = provenance(); print(f"diag {what} {master}; {prov}", flush=True)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(master); chunks = MR.wikitext_chunks(tok, MR.SEQ_LEN)
    m = MR.load_master(master); ref = MR.cache_logits(m, chunks)
    ppl, _ = MR.evaluate_multi(m, {}, chunks)                              # the reference itself: the master's perplexity
    print(f"DIAG {what} {MR.short(master)} master perplexity (load_master, evaluate_multi, {len(chunks)} windows): {ppl!r}", flush=True)
    state = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}; d = m.config.hidden_size; del m; MR.free()
    Q = MR.haar_orthogonal(d, MR.SEED0)
    if what == "master": pass
    elif what == "det":
        MR.setup_llmcompressor(f"{OUT}/logs/{MR.short(master)}__diag__{MR.JOB}.llmcompressor.log")
        outs = {}
        for name, kind, seed in [("A", "resid", None), ("B", "resid", None), ("C", "resid", 0), ("D", "resid", 0), ("E", "identity", 0)]:
            m, T = build(master, state, kind, Q)
            if seed is not None: torch.manual_seed(seed)
            m = quantise(m, T, "fp8", "gptq", "deployed", tok, BUDGETS["tiny"], None)
            ACT["fmt"] = "fp8tok"; outs[name] = torch.cat([m(chunks[i:i + 1].to(MR.DEVICE)).logits[0].cpu() for i in range(2)])
            _, kl, _ = evaluate(m, ref, chunks, all_chunks=False); print(f"DIAG det {name} {kind} seed {seed}: KL {kl:.5f}", flush=True)
            del m; MR.free()
        for a, b in [("A", "B"), ("C", "D"), ("C", "E")]:
            print(f"DIAG det {a} vs {b}: bit-equal {torch.equal(outs[a], outs[b])}, max |d| {(outs[a].float() - outs[b].float()).abs().max().item():.3g}", flush=True)
    elif what in ("hfcal", "hfcal_resid"):
        cal = cal_tokens(tok, MR.FULL_BUDGET)
        m = MR.model_from_state(master, state)                            # as fp4a8.run: HF MLP forward, no hooks
        if what == "hfcal_resid": MR.prepare(m, Q=Q)                       # fp4a8's haar_gptq_full: fold + Haar, BF16
        FA.gptq_model(m, cal)
        _, kl16, _ = evaluate(m, ref, chunks, all_chunks=False)
        hooks = FA.act_quant(m); _, kl, _ = evaluate(m, ref, chunks, all_chunks=False)
        for h in hooks: h.remove()
        print(f"DIAG {what} {MR.short(master)} mxfp4 gptq {'resid' if what == 'hfcal_resid' else 'unrot'}, fp4a8's calibration and evaluation: KL {kl:.4f} (MXFP8) {kl16:.4f} (BF16)", flush=True)
        install(m, None)
        ACT["fmt"] = "bf16"; _, kl16, _ = evaluate(m, ref, chunks, all_chunks=False)
        ACT["fmt"] = "mxfp8"; _, kl, _ = evaluate(m, ref, chunks, all_chunks=False)
        print(f"DIAG {what} {MR.short(master)} same weights, this pipeline's online path: KL {kl:.4f} (MXFP8) {kl16:.4f} (BF16)", flush=True)
    print(f"diag done in {time.time() - t0:.0f}s", flush=True)

def selftest():
    # CPU: tiny random Qwen3 with n = 768, float64: every transform reproduces the original logits; online(x, T) and
    # online(x, T^T) are inverse; the BF16 path is close to the float64 one
    C.DEV = "cpu"; MR.DEVICE = "cpu"
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=300, hidden_size=128, intermediate_size=768, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=32, tie_word_embeddings=False)
    base = exact_model(Qwen3ForCausalLM(cfg)).eval()
    with torch.no_grad():
        for nme, p in base.named_parameters():
            if "norm" in nme: p.data = 0.5 + torch.rand_like(p)
    x = torch.randint(0, 300, (1, 16)); ref = base(x).logits
    Q = MR.haar_orthogonal(128, 0)
    global VERSION
    for ver in ("v0", "v1"):
      VERSION = ver
      for kind in KINDS[1:]:
        m = Qwen3ForCausalLM(cfg).double().eval(); m.load_state_dict(base.state_dict())
        m, T = transform(m, kind, Q, exact=True)
        with torch.no_grad(): err = rel_err(m(x).logits, ref)
        msg = f"selftest {ver} {kind:9s} float64 logits vs original: {err[0]:.1e} / {err[1]:.1e}"
        if T and ver == "v1":                     # negative control: gate's U applied to v1's up must break the model
            for L in m.model.layers: L.mlp._nq["Uu"] = L.mlp._nq["U"]
            with torch.no_grad(): bad = rel_err(m(x).logits, ref)
            for l, L in enumerate(m.model.layers): L.mlp._nq["Uu"] = T[l][3]
            msg += f"; shared U on v1 weights: {bad[1]:.2f}"; assert bad[1] > 0.05, (kind, bad)
        if T:
            perm, U, V = T[0][:3]; z = torch.randn(5, 768, dtype=torch.float64)
            inv = (online(online(z, U, True), transpose(U), True) - z).abs().max().item()
            zb = torch.randn(5, 768).bfloat16()
            bfe = rel_err(online(zb, V), online(zb.double(), V, True))
            msg += f"; U U^T = I to {inv:.1e}; BF16-path V vs float64 {bfe[1]:.1e}"
        print(msg, flush=True); assert max(err) < 1e-10, kind
    VERSION = os.environ.get("NQ_VERSION", "v0")
    y = torch.randn(7, 3, 512) * torch.logspace(-3, 2, 512)              # fp8g128 = the kernels' quant_groups rule
    try:
        sys.path.insert(0, os.path.join(MR.REPO, "honest_cost", "transform_overhead"))   # hidden_kernels' package root
        from hidden_kernels import common_bfp8 as CB
        q, sc = CB.quant_groups(y.reshape(-1, 512)); ref8, src = (q.float().reshape(-1, 4, 128) * sc[..., None]).reshape(7, 3, 512), "common_bfp8"
    except ImportError as e:
        ref8, src = None, f"common_bfp8 not importable ({e})"
    ACT["fmt"] = "fp8g128"; got = aq(y); ACT["fmt"] = "bf16"
    if ref8 is not None:
        same = torch.equal(got, ref8.to(torch.bfloat16)); print(f"selftest fp8g128 = {src}.quant_groups then BF16: {same}", flush=True)
        assert same
    else: print(f"selftest fp8g128: {src}; not compared", flush=True)
    print("selftest passed", flush=True)

if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "selftest": selftest()
    elif cmd == "anchors": anchors(sys.argv[2], skip2=len(sys.argv) > 3 and sys.argv[3] == "only1")
    elif cmd == "diag": diag(sys.argv[2], sys.argv[3])
    elif cmd == "rows":
        master, fmts, quants, kinds, budget, cms = sys.argv[2:8]; tag = sys.argv[8] if len(sys.argv) > 8 else ""
        assert all(f in FMT_ACT for f in fmts.split(",")) and all(k in KINDS for k in kinds.split(",")) and budget in BUDGETS
        for fmt in fmts.split(","): run_rows(master, fmt, quants.split(","), kinds.split(","), budget, cms.split(","), tag)
    else: raise SystemExit(__doc__)

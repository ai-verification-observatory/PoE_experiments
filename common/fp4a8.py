# M1a with FP4A8 (honest_cost/quality_residual_rotation/high_precision.ipynb, section "M1a with FP4A8"): Qwen3-1.7B and 8B, the BF16 master
# (rotated or not) quantised once to MXFP4 weights and run with MXFP8 activations: the OCP MX formats of Blackwell's
# block-scaled FP4 x FP8 tensor-core MMA (kind::mxf8f6f4). Hopper has no FP4 tensor cores, so both are simulated:
# MXFP4 and MXFP8 values are exact in BF16, and the GEMMs run in BF16 with FP32 accumulation. Our own quantisers on
# the OCP grids, and GPTQ on the MXFP4 grid, layer by layer (the MXFP4 GPTQ of honest_cost/quality_residual_rotation/low_precision.ipynb, M1c).
# Rows already in a job's results file are skipped.
# Usage (from the repository root, PYTHONPATH=., POE_SCRATCH set): python common/fp4a8.py <unit> <master repo>
import os, sys, time, json
import torch, torch.nn as nn
from transformers import AutoTokenizer
from common.master_rotation import (SEED0, KL_CHUNKS, SEQ_LEN, FULL_BUDGET, FULL_TAG, DEVICE, HERE, OUT_DIR as MASTER_OUT, JOB, SCRATCH, need_scratch, short, free, log,
                             read_jsonl, load_master, model_from_state, prepare, haar_orthogonal, tiny_check, wikitext_chunks,
                             cache_logits, evaluate_multi, calibration_set)

MODELS = {"Qwen/Qwen3-1.7B": "Qwen/Qwen3-1.7B-FP8", "Qwen/Qwen3-8B": "Qwen/Qwen3-8B-FP8"}   # master: its M1a checkpoint
UNITS = {    # rows: (name, Haar seed or None, fold, weights: None (BF16), "rtn" or "gptq"); every row runs MXFP8 activations
    "rtn": [("a8", None, False, None), ("haar_a8", SEED0, True, None), ("rtn", None, False, "rtn"),
            ("fold_rtn", None, True, "rtn"), ("haar_rtn", SEED0, True, "rtn")],      # also logs the reference row "master"
    "gptq": [("gptq_full", None, False, "gptq")],
    "haar_gptq": [("haar_gptq_full", SEED0, True, "gptq")]}
OUT_DIR = os.environ.get("FP4A8_OUT_DIR", f"{MASTER_OUT}/fp4a8")
GPTQ_GROUPS = [("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"), ("self_attn.o_proj",),
               ("mlp.gate_proj", "mlp.up_proj"), ("mlp.down_proj",)]      # modules reading the same input share a Hessian

# ---------------- OCP MX formats ----------------
def q_e2m1(x):
    # FP4 E2M1 values {0, 0.5, 1, 1.5, 2, 3, 4, 6}, round to nearest even, saturating
    x = x.clamp(-6.0, 6.0); a = x.abs()
    step = torch.full_like(a, 2.0); step[a < 4] = 1.0; step[a < 2] = 0.5
    return torch.round(x / step) * step                      # torch.round = half-to-even

def q_e4m3(x):
    # FP8 E4M3, round to nearest even, saturating (the cast itself does not saturate)
    return x.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).to(x.dtype)

def mx(x, elem, emax, block=32):
    # OCP MX: one power-of-two scale per `block` values along the last dimension, 2^(floor(log2 amax) - emax), and the
    # elements rounded to the element format. Computed in float32, returned in x's dtype (exact for BF16)
    xb = x.float().reshape(*x.shape[:-1], -1, block)
    s = torch.exp2(torch.floor(torch.log2(xb.abs().amax(-1, keepdim=True).clamp_min(2.0 ** -126))) - emax)
    return (elem(xb / s) * s).reshape(x.shape).to(x.dtype)

mxfp4 = lambda w: mx(w, q_e2m1, 2)                          # E2M1: largest value 6 = 1.5 x 2^2
mxfp8 = lambda a: mx(a, q_e4m3, 8)                          # E4M3: largest value 448 = 1.75 x 2^8

def act_quant(model):
    # MXFP8 on the input of every linear layer in the decoder blocks, along the reduction dimension; the LM head,
    # embeddings and attention internals stay BF16. Returns the hook handles (removable)
    return [mod.register_forward_pre_hook(lambda mod, args: (mxfp8(args[0]),) + tuple(args[1:]))
            for mod in model.model.layers.modules() if isinstance(mod, nn.Linear)]

@torch.no_grad()
def rtn(model):
    for mod in model.model.layers.modules():
        if isinstance(mod, nn.Linear): mod.weight.data = mxfp4(mod.weight.data)

# ---------------- GPTQ on the MXFP4 grid ----------------
@torch.no_grad()
def gptq_mxfp4(W, H, damp=0.01, block=32, lazy=128, return_scales=False):
    # GPTQ (Frantar et al.) on mxfp4's grid. W: (out, in); H: (in, in), float64, the sum of x x^T over the calibration
    # inputs. A block's scale is fixed when GPTQ reaches the block, from the error-updated weights (as llm-compressor does
    # for groups); no act-order. Input channels never seen get H_ii = 1. Factorisations in float64. return_scales: also
    # the blocks' scale exponents, (out, in / block) float32 (the E8M0 codes of the stored format)
    assert lazy % block == 0 and W.shape[-1] % block == 0
    W, H = W.float().clone(), H.clone(); n = W.shape[-1]
    diag = torch.diagonal(H)                                         # a view: edits H
    diag[diag == 0] = 1.0
    diag += damp * diag.mean()
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True).float(); del H
    out = torch.empty_like(W); E = torch.empty(W.shape[0], n // block, device=W.device)
    for i1 in range(0, n, lazy):                                     # lazy batch updates
        i2 = min(i1 + lazy, n); W1, Hi = W[:, i1:i2].clone(), Hinv[i1:i2, i1:i2]; Err = torch.empty_like(W1)
        for i in range(i2 - i1):
            if i % block == 0:
                e = torch.floor(torch.log2(W1[:, i:i + block].abs().amax(-1).clamp_min(2.0 ** -126))) - 2
                E[:, (i1 + i) // block] = e; scale = torch.exp2(e)
            q = q_e2m1(W1[:, i] / scale) * scale
            out[:, i1 + i] = q
            Err[:, i] = (W1[:, i] - q) / Hi[i, i]
            W1[:, i:] -= Err[:, i, None] * Hi[None, i, i:]
        W[:, i2:] -= Err @ Hinv[i1:i2, i2:]
    return (out, E) if return_scales else out

@torch.no_grad()
def gptq_model(model, cal, damp=0.01, src=None, scales=None):
    # GPTQ of every linear layer in the decoder blocks, layer by layer as llm-compressor's sequential pipeline: each
    # layer is calibrated on the outputs of the layers before it, already quantised (with BF16 activations, as in the
    # first notebook's A8 rows). cal: list of 1-D token-id tensors. src: {module name: weight}, quantised instead of the
    # module's own (BF16) weight, e.g. an FP32 rotated master (diff_mxfp4.py); scales: a dict that receives each
    # module's block scale exponents (gptq_mxfp4, return_scales)
    mm, layers, seen = model.model, list(model.model.layers), {}
    class Stub(nn.Module):           # records a layer's input and keyword arguments (masks, rotary embeddings), passes through
        def __init__(self, i): super().__init__(); self.i = i
        def forward(self, x, *a, **kw): seen[self.i] = (x, kw); return x
    X, KW = [], []
    try:
        for i in range(len(layers)): mm.layers[i] = Stub(i)
        for ids in cal:                                              # only the embedding runs
            mm(input_ids=ids[None].to(DEVICE), use_cache=False)
            X.append(seen[0][0]); KW.append([seen[i][1] for i in range(len(layers))]); seen.clear()
    finally:
        for i, layer in enumerate(layers): mm.layers[i] = layer
    first = lambda o: o[0] if isinstance(o, tuple) else o
    for li, layer in enumerate(layers):
        H, hooks = {}, []
        for g in GPTQ_GROUPS:
            def h(mod, args, g=g):
                x = args[0].reshape(-1, args[0].shape[-1]).double()
                if g not in H: H[g] = torch.zeros(x.shape[1], x.shape[1], device=x.device, dtype=torch.float64)
                H[g].addmm_(x.T, x)
            hooks.append(layer.get_submodule(g[0]).register_forward_pre_hook(h))
        try:
            for x, kw in zip(X, KW): layer(x, **kw[li])
        finally:
            for h in hooks: h.remove()
        for g in GPTQ_GROUPS:                                        # rows are independent: one GPTQ per shared input
            mods = [layer.get_submodule(n) for n in g]; names = [f"model.layers.{li}.{n}" for n in g]
            W = torch.cat([src[k].to(DEVICE) if src is not None else m.weight.data for k, m in zip(names, mods)])
            Wq, E = gptq_mxfp4(W, H.pop(g), damp, return_scales=True); del W
            assert torch.equal(mxfp4(Wq), Wq), f"layer {li} {g}: off the MXFP4 grid"
            sizes = [m.out_features for m in mods]
            for m, w in zip(mods, Wq.split(sizes)): m.weight.data = w.to(m.weight.dtype).contiguous()
            if scales is not None: scales.update({k: e.cpu() for k, e in zip(names, E.split(sizes))})
        X = [first(layer(x, **kw[li])) for x, kw in zip(X, KW)]     # inputs of the next layer

def self_tests():
    # CPU, seconds: the element formats, MX idempotence and exactness in BF16, and GPTQ on the MXFP4 grid
    t = torch.tensor([0.24, 0.26, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 7.0])
    assert q_e2m1(t).tolist() == [0.0, 0.5, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0, 6.0], q_e2m1(t)
    g = torch.Generator().manual_seed(0); x = torch.randn(64, 256, generator=g) * torch.exp2(torch.randn(64, 256, generator=g) * 3)
    for f in (mxfp4, mxfp8):
        y = f(x); assert torch.equal(f(y), y) and torch.equal(y.bfloat16().float(), y), "MX: not idempotent or not exact in BF16"
    assert torch.equal(mxfp8(torch.full((1, 32), 1.0)), torch.full((1, 32), 1.0))
    W = torch.randn(48, 128, generator=g); Xc = torch.randn(512, 128, generator=g) @ torch.randn(128, 128, generator=g)
    H = (Xc.T @ Xc).double(); r, q = mxfp4(W), gptq_mxfp4(W, H)
    assert torch.equal(gptq_mxfp4(W, torch.eye(128, dtype=torch.float64)), r), "identity Hessian: GPTQ must equal RTN"
    assert torch.equal(gptq_mxfp4(r, H), r), "weights on the grid must come back unchanged"
    assert torch.equal(mxfp4(q), q), "GPTQ output is off the MXFP4 grid"
    err = lambda A: ((Xc @ (W - A).T) ** 2).sum().item()
    assert err(q) < err(r), "GPTQ must beat RTN on correlated inputs"
    print(f"self-tests passed (GPTQ / RTN output error on correlated inputs {err(q) / err(r):.2f})", flush=True)

def run(unit, master):
    rows_path = f"{OUT_DIR}/rows/{short(master)}__{unit}.jsonl"
    done = {r["rotation"] for r in read_jsonl(rows_path)}
    pending = [r for r in UNITS[unit] if r[0] not in done]; ref_todo = unit == "rtn" and "master" not in done
    if not pending and not ref_todo: print(f"{master} {unit}: all rows already in {rows_path}, skipped"); return
    t0 = time.time(); need_scratch()
    print(f"{master} FP4A8 (MXFP4 weights, MXFP8 activations), unit {unit}: rows {[r[0] for r in pending]}, job {JOB} on "
          f"{torch.cuda.get_device_name(0)}", flush=True)
    tiny_check(); self_tests()
    tok = AutoTokenizer.from_pretrained(master); chunks = wikitext_chunks(tok, SEQ_LEN)
    m = load_master(master); refs = {"master": cache_logits(m, chunks)}
    if ref_todo:
        ppl, _ = evaluate_multi(m, {}, chunks)
        log(rows_path, dict(model=master, m1a=MODELS[master], format="fp4a8", rotation="master", seed=0, ppl=ppl, kl=0.0, job=JOB))
        print(f"  master: perplexity {ppl:.3f}", flush=True)
    state = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}; d = m.config.hidden_size; del m; free()
    cal = None
    for name, seed, fold, quant in pending:
        t1 = time.time()
        m = model_from_state(master, state); Q = haar_orthogonal(d, seed) if seed is not None else None
        if fold: prepare(m, Q=Q)
        if Q is not None:                                         # rotation check, BF16 weights and activations
            _, kl = evaluate_multi(m, refs, chunks[:KL_CHUNKS])
            print(f"  {name}: rotated BF16 model, KL vs master {kl['master']:.2e} (check)", flush=True)
            assert kl["master"] < 0.02, "rotation is not function-preserving: fix before continuing"
        if quant == "rtn": rtn(m)
        elif quant == "gptq":
            if cal is None:                                       # RedHat's budget and data, as M1a's GPTQ rows
                cal = [tok(t, truncation=True, max_length=FULL_BUDGET[1], return_tensors="pt").input_ids[0]
                       for t in calibration_set(tok, FULL_BUDGET[0])["text"]]
            gptq_model(m, cal)
        _, kl16 = evaluate_multi(m, refs, chunks[:KL_CHUNKS])        # BF16 activations: the weights' cost alone
        hooks = act_quant(m); ppl, kl = evaluate_multi(m, refs, chunks)
        for h in hooks: h.remove()
        rec = dict(model=master, m1a=MODELS[master], format="fp4a8", rotation=name, seed=seed or 0, weights=quant or "bf16",
                   cal=FULL_TAG if quant == "gptq" else None, ppl=ppl, kl=kl["master"], kl_a16=kl16["master"],
                   seconds=round(time.time() - t1), job=JOB)
        log(rows_path, rec)
        print(f"  {name:15s} seed {seed or 0:5d}  ppl {ppl:8.3f}  KL vs master {kl['master']:.4f} with MXFP8 activations, "
              f"{kl16['master']:.4f} with BF16 activations  ({rec['seconds']}s)", flush=True)
        del m; free()
    print(f"{master} {unit}: done in {time.time() - t0:.0f}s", flush=True)

if __name__ == "__main__":
    unit, master = sys.argv[1:3]
    assert unit in UNITS and master in MODELS, f"usage: fp4a8.py <{'|'.join(UNITS)}> <{' | '.join(MODELS)}>"
    run(unit, master)

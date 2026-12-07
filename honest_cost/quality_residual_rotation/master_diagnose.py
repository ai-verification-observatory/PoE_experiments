# Diagnosis of the INT4 rows of high_precision.ipynb: why does rotation cost GPTQ quality at Qwen3-1.7B only?
# The rotated row also folds the norm gains, so the variants separate the two, and the outliers of the master are mapped:
#   U  gptq_full        unrotated master, GPTQ (as in the main run; rebuilt here)
#   F  fold_gptq_full   norm gains folded, not rotated, GPTQ (new)
#   R  haar_gptq_full   folded and rotated (seed 1000), GPTQ: the checkpoint saved by the main run
#   haar_gptq_full with seeds 1001, 1002 (0.6B and 1.7B): is seed 1000 typical?
# For U, F and R, against each one's own BF16 reference (the master; folded; folded and rotated):
#   - per-layer KL: only that layer's linear weights quantised, everything else BF16 (8 KL chunks)
#   - per-module output error ||X (W_q - W)^T|| / ||X W^T|| on the reference's own inputs (2 chunks), and for down_proj
#     the share of that error from its top input channel (the massive MLP activation)
# and the master's outlier map per layer (2 chunks): residual stream max |h| and its dimension, the share of the
# down_proj input's energy in its top channel (the Hessian's top diagonal entry over its trace), norm-gain spread.
# Results: results/high_precision/diag/. Needs the haar_gptq_full checkpoints of common/master_rotation.py (unit haar_gptq).
# Usage (from the repository root, PYTHONPATH=., POE_SCRATCH set): python honest_cost/quality_residual_rotation/master_diagnose.py <published repo>
import os, sys, json, time, shutil
import torch, torch.nn as nn
from common import master_rotation as mr
from common.master_rotation import (MODELS, SEED0, FULL_BUDGET, KL_CHUNKS, DEVICE, OUT_DIR, SCRATCH, need_scratch, short, free, log, load_master,
                             model_from_state, load_declared, prepare, haar_orthogonal, quantise_model, declared_scheme,
                             wikitext_chunks, cache_logits, evaluate_multi, setup_llmcompressor, quantised_linears)
from transformers import AutoTokenizer

DIAG = f"{OUT_DIR}/diag"
EXTRA_SEEDS = {"RedHatAI/Qwen3-0.6B-quantized.w4a16": [SEED0 + 1, SEED0 + 2], "RedHatAI/Qwen3-1.7B-quantized.w4a16": [SEED0 + 1, SEED0 + 2]}
ATTR_CHUNKS, MAP_CHUNKS = 8, 2

@torch.no_grad()
def outlier_map(m, chunks):
    # per layer of the (unrotated, unfolded) master: residual max |h| and its dimension, median |h|; the top channel of
    # the down_proj input and its share of the input's energy; max / median |gain| of both norms
    stats = {i: dict(layer=i, resid_max=0.0, resid_dim=-1, resid_median=0.0, down_e=None) for i in range(len(m.model.layers))}
    hooks = []
    for i, layer in enumerate(m.model.layers):
        def resid(mod, args, i=i):
            h = args[0][0].float().abs(); v, idx = h.max(0); d = v.argmax().item()
            if v[d] > stats[i]["resid_max"]: stats[i].update(resid_max=v[d].item(), resid_dim=d)
            stats[i]["resid_median"] = max(stats[i]["resid_median"], h.median().item())
        def down(mod, args, i=i):
            e = args[0][0].float().pow(2).sum(0); stats[i]["down_e"] = e if stats[i]["down_e"] is None else stats[i]["down_e"] + e
        hooks += [layer.input_layernorm.register_forward_pre_hook(resid), layer.mlp.down_proj.register_forward_pre_hook(down)]
    try:
        for c in chunks[:MAP_CHUNKS]: m(c.unsqueeze(0).to(DEVICE))
    finally:
        for h in hooks: h.remove()
    out = []
    for i, layer in enumerate(m.model.layers):
        s = stats[i]; e = s.pop("down_e")
        g1, g2 = layer.input_layernorm.weight.float().abs(), layer.post_attention_layernorm.weight.float().abs()
        out.append(dict(s, down_top_channel=e.argmax().item(), down_top_share=(e.max() / e.sum()).item(),
                        attn_gain_max_over_median=(g1.max() / g1.median()).item(), mlp_gain_max_over_median=(g2.max() / g2.median()).item()))
    return out

@torch.no_grad()
def module_errors(ref, wq, chunks):
    # teacher-forced output error of every quantised linear layer, on the reference model's own inputs
    acc, hooks = {}, []
    for name in wq:
        def h(mod, args, out, name=name):
            X = args[0].reshape(-1, args[0].shape[-1]).float(); dW = wq[name].float() - mod.weight.float()
            E = X @ dW.T; a = acc.setdefault(name, dict(err2=0.0, ref2=0.0, top2=0.0))
            a["err2"] += E.pow(2).sum().item(); a["ref2"] += out.float().pow(2).sum().item()
            if name.endswith("down_proj"):                        # error from the input channel with the most energy
                c = X.pow(2).sum(0).argmax().item(); a["top2"] += (X[:, c:c + 1] @ dW[:, c:c + 1].T).pow(2).sum().item()
        hooks.append(ref.get_submodule(name).register_forward_hook(h))
    try:
        for c in chunks[:MAP_CHUNKS]: ref(c.unsqueeze(0).to(DEVICE))
    finally:
        for h in hooks: h.remove()
    return [dict(layer=int(n.split(".")[2]), module=n.split(".")[-1], rel_err=(a["err2"] / a["ref2"]) ** 0.5,
                 top_channel_err_share=(a["top2"] / a["err2"]) ** 0.5 if n.endswith("down_proj") else None) for n, a in acc.items()]

@torch.no_grad()
def layer_attribution(ref, wq, chunks):
    # KL(reference || reference with one layer's linear weights quantised), layer by layer
    refs = {"ref": cache_logits(ref, chunks, ATTR_CHUNKS)}; out = []
    for i in range(len(ref.model.layers)):
        names = [n for n in wq if n.startswith(f"model.layers.{i}.")]
        saved = {n: ref.get_submodule(n).weight.data.clone() for n in names}
        for n in names: ref.get_submodule(n).weight.data.copy_(wq[n])
        _, kl = evaluate_multi(ref, refs, chunks[:ATTR_CHUNKS], ATTR_CHUNKS)
        for n in names: ref.get_submodule(n).weight.data.copy_(saved[n])
        out.append(dict(layer=i, kl=kl["ref"]))
    return out

def run(repo):
    fmt, master = MODELS[repo]; assert fmt == "int4"
    t0 = time.time(); need_scratch(); os.makedirs(DIAG, exist_ok=True); s = short(repo)
    setup_llmcompressor(f"{OUT_DIR}/logs/{s}__diag.llmcompressor.log")
    scheme = declared_scheme(repo, fmt)
    tok = AutoTokenizer.from_pretrained(master); chunks = wikitext_chunks(tok, mr.SEQ_LEN)
    m = load_master(master); lin = quantised_linears(m)
    refs = {"master": cache_logits(m, chunks)}
    rows = outlier_map(m, chunks)
    with open(f"{DIAG}/{s}__outliers.jsonl", "w") as f: f.writelines(json.dumps(r) + "\n" for r in rows)
    top = max(rows, key=lambda r: r["resid_max"])
    print(f"{repo}: largest residual activation {top['resid_max']:.0f} (dim {top['resid_dim']}, layer {top['layer']}); "
          f"down_proj input top-channel share max {max(r['down_top_share'] for r in rows):.4f} "
          f"(layer {max(rows, key=lambda r: r['down_top_share'])['layer']})", flush=True)
    state = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}; d = m.config.hidden_size; del m; free()
    ckpt = f"{OUT_DIR}/checkpoints/{s}-haar_gptq_full-seed{SEED0}"
    variants = [("gptq_full", None, False), ("fold_gptq_full", None, True), ("haar_gptq_full", SEED0, True)] + \
               [("haar_gptq_full", sd, True) for sd in EXTRA_SEEDS.get(repo, [])]
    for name, seed, fold in variants:
        t1 = time.time(); Q = haar_orthogonal(d, seed) if seed is not None else None
        def reference():                                          # the variant's own BF16 model
            r = model_from_state(master, state)
            if fold: prepare(r, Q=Q)
            return r
        ref = reference(); own = cache_logits(ref, chunks)       # the reference's logits, and its own KL to the master
        _, kl_ref = evaluate_multi(ref, {"master": refs["master"]}, chunks[:KL_CHUNKS]); del ref; free()
        if name == "haar_gptq_full" and seed == SEED0: q = load_declared(ckpt)       # the main run's honest model
        else: q, _ = quantise_model(reference(), *scheme, tok, FULL_BUDGET)
        _, kl = evaluate_multi(q, {"master": refs["master"], "own": own}, chunks[:KL_CHUNKS])
        wq = {n: q.get_submodule(n).weight.detach().clone() for n in lin}; del q, own; free()
        rec = dict(model=repo, master=master, variant=name, seed=seed or 0, kl=kl["master"], kl_vs_own_reference=kl["own"],
                   reference_kl=kl_ref["master"])
        if seed in (None, SEED0):                                  # maps for U, F and R
            ref = reference()
            for r in module_errors(ref, wq, chunks): log(f"{DIAG}/{s}__modules.jsonl", dict(r, variant=name))
            for r in layer_attribution(ref, wq, chunks): log(f"{DIAG}/{s}__layers.jsonl", dict(r, variant=name))
            del ref
        rec["seconds"] = round(time.time() - t1); log(f"{DIAG}/{s}__kl.jsonl", rec)
        print(f"  {name:15s} seed {seed or 0:5d}  KL vs master {kl['master']:.4f}  vs own BF16 reference {kl['own']:.4f}"
              f"  (reference vs master {kl_ref['master']:.4f}; {rec['seconds']}s)", flush=True)
        del wq; free()
    shutil.rmtree(SCRATCH, ignore_errors=True)
    print(f"{repo}: done in {time.time() - t0:.0f}s", flush=True)

if __name__ == "__main__":
    run(sys.argv[1])

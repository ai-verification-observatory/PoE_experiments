# Downstream sanity check of the neuron-side transforms: does a low KL translate into maintained benchmark accuracy,
# and how much do random draws of the rotation move it (SpinQuant saw 6-13 points at W4A4)? Qwen3 in MXFP4 W4A8 (GPTQ,
# the logged rows' recipe), unrotated, residual-only and residual + randomised Hadamard, each rotated configuration over
# three draws, plus the BF16 master. Each model is built and quantised exactly as neuron_quality.py builds its rows,
# its KL to the master is measured on WikiText-2 as there, and lm-evaluation-harness scores the same in-memory model:
#   ARC-Easy, ARC-Challenge, HellaSwag (0-shot, acc and acc_norm) and MMLU (5-shot, acc; the 57 subjects weighted by size)
# Per-question correctness is saved for paired comparisons between configurations.
#
# Usage (from the repository root, PYTHONPATH=., POE_SCRATCH set; one configuration per run):
#   python honest_cost/quality_neuron_side/neuron_bench.py run <master repo> <config> [--limit N] [--budget full|small|tiny] [--tag T]
#     config: master | unrot | resid:<residual seed> | <kind>:<residual seed>:<neuron seed>, kind one of NEURON_KINDS
#             (hadamard; kron, labelled FlatQuant in the figures; block32, block128, block256)
#     --limit: lm-eval's per-task document limit (smoke runs); the full run uses every document
import os, sys, json, time, argparse, gzip, subprocess
import torch
from common import master_rotation as MR
from common import neuron_quality as NQ

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "bench")
TASKS = [(["arc_easy", "arc_challenge", "hellaswag"], 0), (["mmlu"], 5)]       # (tasks, num_fewshot)
MAX_LENGTH, BATCH, MAX_BATCH = 4096, "auto:8", 64                               # lm-eval HFLM settings
NEURON_KINDS = [k for k in NQ.KINDS if k not in ("unrot", "resid")]           # residual + a neuron-side transform

def parse(config):
    p = config.split(":")
    if p[0] in ("master", "unrot") and len(p) == 1: return p[0], None, None
    if p[0] == "resid" and len(p) == 2: return "resid", int(p[1]), None
    if p[0] in NEURON_KINDS and len(p) == 3: return p[0], int(p[1]), int(p[2])
    raise SystemExit(f"bad config {config}")

def lm_eval_scores(model, tok, limit):
    import lm_eval
    from lm_eval.models.huggingface import HFLM
    lm = HFLM(pretrained=model, tokenizer=tok, batch_size=BATCH, max_batch_size=MAX_BATCH, max_length=MAX_LENGTH)
    scores, samples, versions = {}, {}, {}
    for tasks, shots in TASKS:
        t0 = time.time()
        r = lm_eval.simple_evaluate(model=lm, tasks=tasks, num_fewshot=shots, limit=limit, log_samples=True,
                                    random_seed=0, numpy_random_seed=1234, torch_random_seed=1234, fewshot_random_seed=1234)
        for name in tasks:
            res = r.get("groups", {}).get(name) or r["results"][name]
            scores[name] = {k.split(",")[0]: v for k, v in res.items() if "," in k and isinstance(v, (int, float))}
            scores[name]["num_fewshot"] = shots
            print(f"   {name:14s} {shots}-shot " + "  ".join(f"{k} {v:.4f}" for k, v in scores[name].items() if k != "num_fewshot"), flush=True)
        for sub, rows in r["samples"].items():                               # per-question correctness, by doc_id
            rows = sorted(rows, key=lambda x: x["doc_id"])
            samples[sub] = {m: [float(x[m]) for x in rows] for m in ("acc", "acc_norm") if m in rows[0]}
            samples[sub]["doc_id"] = [x["doc_id"] for x in rows]
        versions.update({k: v for k, v in r.get("versions", {}).items()})
        print(f"   {tasks} done in {time.time() - t0:.0f}s", flush=True)
    return scores, samples, versions, lm_eval.__version__

@torch.no_grad()
def run(master, config, limit, budget_name, tag):
    t0 = time.time(); kind, rseed, nseed = parse(config)
    tag = tag or ("full" if limit is None else f"limit{limit}")
    rows_path = f"{OUT}/rows/{MR.short(master)}__{tag}.jsonl"
    if any(r["config"] == config for r in (MR.read_jsonl(rows_path) if os.path.exists(rows_path) else [])):
        print(f"{config} already logged in {rows_path}; nothing to do"); return
    os.makedirs(f"{OUT}/rows", exist_ok=True); os.makedirs(f"{OUT}/samples", exist_ok=True); MR.need_scratch()
    prov = NQ.provenance(); prov["script"] = "honest_cost/quality_neuron_side/neuron_bench.py (model code: common/neuron_quality.py)"
    prov["bench_dirty"] = bool(subprocess.run(["git", "-C", os.path.dirname(os.path.abspath(__file__)), "status", "--porcelain", "neuron_bench.py"],
                                              capture_output=True, text=True).stdout.strip())
    budget = NQ.BUDGETS[budget_name]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(master); chunks = MR.wikitext_chunks(tok, MR.SEQ_LEN)
    m = MR.load_master(master)
    if kind == "master":
        ppl, kl, klw, T = None, 0.0, None, None
    else:
        ref = MR.cache_logits(m, chunks)
        state = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}; d = m.config.hidden_size; del m; MR.free()
        if nseed is not None: NQ.NSEED = nseed                                 # draw() reads it: layer l uses NSEED + 10 l + k
        Q = None if kind == "unrot" else MR.haar_orthogonal(d, rseed)
        cal = NQ.cal_tokens(tok, budget)
        t1 = time.time()
        m, T = NQ.build(master, state, kind, Q)
        m = NQ.quantise(m, T, "mxfp4", "gptq", "deployed", tok, budget, cal)      # GPTQ calibrated with MXFP8 activations
        del state; MR.free()
        NQ.ACT["fmt"] = "mxfp8"; ppl, kl, klw = NQ.evaluate(m, ref, chunks)
        print(f"{config}: built and quantised in {time.time() - t1:.0f}s; ppl {ppl:.3f} KL {kl:.4f} (MXFP8 activations)", flush=True)
        del ref; MR.free()
    m.eval()
    scores, samples, versions, lmv = lm_eval_scores(m, tok, limit)
    rec = dict(model=master, config=config, kind=kind, residual_seed=rseed, neuron_seed=nseed,
               format="BF16 master" if kind == "master" else "MXFP4 W4A8 (MXFP4 weights, MXFP8 activations)",
               quant=None if kind == "master" else "gptq", cal_mode=None if kind == "master" else "deployed",
               budget=None if kind == "master" else f"{budget[0]}x{budget[1]}",
               transform=None if kind == "master" else NQ.describe(kind, m.config.intermediate_size),
               kl=kl, ppl=ppl, kl_windows=klw,
               kl_data=f"wikitext-2-raw-v1 test, {MR.SEQ_LEN}-token windows: KL on the first {MR.KL_CHUNKS}, ppl on all {len(chunks)}",
               scores=scores, task_versions=versions, lm_eval=lmv, limit=limit, max_length=MAX_LENGTH, batch_size=BATCH,
               seconds=round(time.time() - t0), **prov)
    with gzip.open(f"{OUT}/samples/{MR.short(master)}__{tag}__{config.replace(':', '-')}.json.gz", "wt") as f:
        json.dump(dict(config=config, job=MR.JOB, samples=samples), f)
    MR.log(rows_path, rec)
    print(f"ROW {MR.short(master)} {config}: KL {kl:.4f}  " + "  ".join(
        f"{k} {v.get('acc_norm', v.get('acc')):.4f}" for k, v in scores.items()) + f"  {rec['seconds']}s", flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run"]); ap.add_argument("master"); ap.add_argument("config")
    ap.add_argument("--limit", type=int); ap.add_argument("--budget", default="full", choices=list(NQ.BUDGETS))
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    run(a.master, a.config, a.limit, a.budget, a.tag)

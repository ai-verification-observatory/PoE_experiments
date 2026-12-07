# pause_vllm (cr_pause_bench_vllm in the private tree): the vLLM side of the pause microbenchmarks (README.md). Runs in
# the vLLM venv <POE_VLLM_VENV> with vLLM in-process (VLLM_ENABLE_V1_MULTIPROCESSING=0), so that the model runner and
# the challenge share one CUDA context, as in serve_challenge's responder. No kernels of its own: it uses pause_bench's.
# From the repository root (PYTHONPATH=.):
#   <POE_VLLM_VENV>/bin/python memory_challenges/serving/pause_vllm.py profile [--model ..]
#       torch.profiler (CUPTI) over busy serving (mixed prefill + decode, CUDA graphs): every kernel's duration, grid,
#       block, registers, shared memory -> occupancy, waves, CTA-duration estimate, persistent (single-wave) kernels,
#       how many challenge CTAs fit beside it, and the drain time model for mechanism 1
#   <POE_VLLM_VENV>/bin/python memory_challenges/serving/pause_vllm.py pause [--mechs ..] [--dgpatch 1]
#       challenges triggered at random times from a second thread while vLLM generates (mechanisms interleaved);
#       idle reference with vLLM loaded but not running; generation throughput with and without triggers; and the
#       cost of staying armed (pre-armed mechanisms armed for a whole generate call, watchdog-bounded: a device-wide
#       synchronize inside vLLM would wait for the armed stream). --dgpatch 1: vLLM's DeepGEMM replaced by the
#       interruptible patch (DGPatch below), after an unpatched reference leg in a child process.
#   Load: prompts = consecutive non-overlapping slices of the corpus (common/corpus/;
#   4 files in sorted order, tokenized without special tokens), lengths
#   U[128, 1280] tokens, as token ids (raw completion); max_tokens U[257, 1024]; natural EOS; the model's
#   generation_config sampling (temperature 0.6, top_p 0.95, top_k 20), seed per request. Every challenge is tagged
#   with the serving state at its arrival on the GPU clock: a %globaltimer marker (pause_bench's cp_mark) at the start
#   and end of every Worker.execute_model / sample_tokens, the step's composition from the SchedulerOutput, and, for
#   the traced wave, the vLLM kernels running at arrival (torch.profiler / CUPTI; CUPTI <-> %globaltimer anchored on
#   the challenge's own cp_chal kernels in the same trace).
#   <POE_VLLM_VENV>/bin/python memory_challenges/serving/pause_vllm.py check
#       bring-up leg for these paths (run by `pause_bench.py check`): Qwen3-32B-FP8 with 2 layers and dummy weights,
#       corpus prompts, model sampling, step tracer, triggers of every mechanism, responses recomputed on the idle GPU;
#       kernel trace (full-speed pass only: CUPTI and compute-sanitizer exclude each other); CUDA graphs with
#       serve_challenge's capture set in both passes; torch's caching allocator in both
# vLLM settings follow serve_challenge's serving recipe (serve_challenge.SERVE_FLAGS).
import os, sys, json, time, math, argparse, threading, gzip, glob, re, bisect
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
if REPO not in sys.path: sys.path.insert(1, REPO)               # common/ (placeholders)
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("VLLM_NO_USAGE_STATS", "1"); os.environ.setdefault("DO_NOT_TRACK", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1"); os.environ.setdefault("VLLM_DO_NOT_TRACK", "1")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0"); os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("VLLM_PLUGINS", "")       # no general plugins (keeps serve_challenge's responder plugin out)
# vLLM always runs with torch's caching allocator (also under the sanitizer: vLLM's vendored DeepGEMM over-reads 12 bytes
# past a 628-byte buffer, which stays inside the 1024-byte cached block), PYTORCH_CUDA_ALLOC_CONF untouched; FlashInfer
# for M < 32 as in vLLM's default, its JIT build through serve_challenge's CUDA_HOME overlay (use_serve_toolkit(), after
# pause_bench's own extension is loaded).
os.environ.pop("PYTORCH_NO_CUDA_MEMORY_CACHING", None)
os.environ.pop("VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER", None)
MODEL_32B_ID = "Qwen/Qwen3-32B-FP8"             # the snapshot under <POE_MODEL_CACHE> (measured: aa55da1ecc13)
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
import numpy as np

OUT = f"{HERE}/results/pause"
CORPUS = os.path.join(REPO, "common", "corpus")   # the 4 novels
def _placeholder(name, what):
    # a machine-specific location (README.md, "Placeholders"): an environment variable with no default
    v = os.environ.get(name)
    if not v: raise SystemExit(f"{name} is not set. It must point to {what}; see 'Placeholders' in README.md.")
    return v
VENV = _placeholder("POE_VLLM_VENV", "the root of a Python 3.12 venv with vllm==0.34.0 (this script runs in it)")
SERVE_TOOLKIT = f"{HERE}/build/serve/cuda_home"     # serve_challenge's overlay of the venv's pip CUDA toolkit
CORPUS_START = 0
MECH_KERNELS = ("cp_chal", "cp_leaf", "cp_tree", "cp_armwait", "cp_mark", "cp_cal", "cp_gtres")
JOB = os.environ.get("SLURM_JOB_ID", "local")
NSM, REGS_SM, SMEM_SM, THR_SM, BLK_SM = 132, 65536, 233472, 2048, 32
def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)

def occupancy(regs, threads, smem):
    warps = -(-threads // 32)
    rpw = -(-max(regs, 1) * 32 // 256) * 256
    o_r = (REGS_SM // rpw) // warps if warps else BLK_SM
    o_s = SMEM_SM // (smem + 1024)
    o_t = THR_SM // max(threads, 1)
    return max(0, min(BLK_SM, o_r, o_s, o_t)), rpw * warps

def challenge_fit(regs, threads, smem, k, ch_regs=50):
    # challenge CTAs (256 threads, ch_regs registers, ~1.1 KB smem) that fit beside k CTAs of this kernel on one SM
    occ, rpb = occupancy(regs, threads, smem)
    _, crpb = occupancy(ch_regs, 256, 1056)
    fr = REGS_SM - k * rpb; ft = THR_SM - k * threads; fs = SMEM_SM - k * (smem + 1024); fb = BLK_SM - k
    return max(0, min(fr // crpb, ft // 256, fs // (1056 + 1024), fb))


# ----------------------------------------------------------------------------------------------------------- load
def corpus_tokens(tok):
    import hashlib
    files = sorted(glob.glob(f"{CORPUS}/*.txt"))
    assert len(files) == 4, f"{files}: expected the 4 novels of {CORPUS}"
    key = hashlib.sha1(("|".join(f"{os.path.basename(f)}:{os.path.getsize(f)}" for f in files)
                        + str(getattr(tok, "name_or_path", ""))).encode()).hexdigest()[:10]
    p = f"{HERE}/build/pause/corpus_tokens_{key}.npy"
    if os.path.exists(p): return np.load(p)
    t0 = time.time(); ids = []
    for f in files: ids.extend(tok.encode(open(f, encoding="utf-8").read(), add_special_tokens=False))
    a = np.asarray(ids, dtype=np.int32)
    os.makedirs(os.path.dirname(p), exist_ok=True); tmp = p[:-4] + f".tmp{os.getpid()}.npy"
    np.save(tmp, a); os.replace(tmp, p)
    log(f"corpus tokenized: {a.size} tokens from {len(files)} files ({time.time() - t0:.0f} s)")
    return a

class Corpus:
    """Consecutive, non-overlapping slices of the token stream (no shared prefixes)."""
    def __init__(self, ids, start=CORPUS_START): self.ids = ids; self.off = int(start); self.start = int(start)
    def take(self, n, rng, lo, hi):
        from vllm.inputs import TokensPrompt
        P, lens = [], []
        for _ in range(n):
            L = int(rng.integers(lo, hi + 1))
            if self.off + L > self.ids.size: raise RuntimeError("corpus exhausted")
            P.append(TokensPrompt(prompt_token_ids=self.ids[self.off:self.off + L].tolist())); self.off += L; lens.append(L)
        return P, lens

SAMPLING_DEFAULTS = {}
def sampling_defaults(llm):
    global SAMPLING_DEFAULTS
    try: d = dict(llm.llm_engine.model_config.get_diff_sampling_param())
    except Exception as ex:
        sp = llm.get_default_sampling_params(); d = dict(temperature=sp.temperature, top_p=sp.top_p, top_k=sp.top_k)
        log(f"sampling defaults via get_default_sampling_params ({type(ex).__name__})")
    SAMPLING_DEFAULTS = {k: v for k, v in d.items() if k in ("temperature", "top_p", "top_k", "min_p", "repetition_penalty")}
    return SAMPLING_DEFAULTS

def sampling(rng, n, lo, hi, seed0, ignore_eos=False):
    from vllm import SamplingParams
    return [SamplingParams(**SAMPLING_DEFAULTS, max_tokens=int(rng.integers(lo, hi + 1)), seed=int(seed0 + i),
                           ignore_eos=ignore_eos) for i in range(n)]

def finish_stats(outs):
    fr = [o.outputs[0].finish_reason for o in outs]
    return dict(requests=len(outs), stop=sum(1 for f in fr if f == "stop"), length=sum(1 for f in fr if f == "length"),
                output_tokens=sum(len(o.outputs[0].token_ids) for o in outs),
                prompt_tokens=sum(len(o.prompt_token_ids) for o in outs))

def use_serve_toolkit():
    """CUDA_HOME / PATH as in serve_challenge's vLLM processes (FlashInfer / DeepGEMM JIT); call after CP.ext() is
    loaded (torch's cpp_extension keeps the CUDA_HOME it found at import, so pause_bench's extension is unaffected)."""
    if not os.path.isdir(f"{SERVE_TOOLKIT}/lib64"):
        import serve_challenge; serve_challenge.cuda_home_overlay()
    os.environ["CUDA_HOME"] = SERVE_TOOLKIT
    os.environ["PATH"] = f"{VENV}/bin:{SERVE_TOOLKIT}/bin:" + os.environ.get("PATH", "")
    log(f"CUDA_HOME {SERVE_TOOLKIT} (serve_challenge's overlay); PYTORCH_NO_CUDA_MEMORY_CACHING {os.environ.get('PYTORCH_NO_CUDA_MEMORY_CACHING')}")

def make_llm(a, layers=None, eager=False):
    from vllm import LLM
    t0 = time.time()
    kw = dict(model=a.model, gpu_memory_utilization=a.gpu_util, max_model_len=a.max_model_len, seed=0,
              enable_prefix_caching=False, attention_backend="FLASH_ATTN", max_num_seqs=96, max_num_batched_tokens=8192,
              generation_config="auto")
    if eager: kw["enforce_eager"] = True
    else: kw["compilation_config"] = {"cudagraph_mode": "FULL_AND_PIECEWISE",
                                      "cudagraph_capture_sizes": [1, 2, 4, 8, 16, 32, 48, 64, 96, 128]}
    if layers: kw.update(hf_overrides={"num_hidden_layers": int(layers)}, load_format="dummy")
    llm = LLM(**kw)
    log(f"vLLM {a.model} loaded ({time.time() - t0:.0f} s); layers {layers or 'all'}, eager {eager}; "
        f"sampling defaults {sampling_defaults(llm)}")
    return llm

# ------------------------------------------------------------------------------------------ step tracer (GPU clock)
class StepTracer:
    """%globaltimer markers (pause_bench cp_mark, 1 thread) on the model runner's stream at the start of every
    Worker.execute_model (tag 4 sid), its end (4 sid + 1) and the end of the step's sample_tokens (4 sid + 2); the
    step's composition from the SchedulerOutput on the host. Installed on the class, active only while `on`."""
    def __init__(self, CP, cap=1 << 20):
        import torch
        self.e = CP.ext(); self.cap = cap
        self.buf = torch.zeros(2 * cap, dtype=torch.int64, device="cuda")
        self.ctr = torch.zeros(1, dtype=torch.int32, device="cuda")
        self.on = False; self.sid = 0; self.steps = {}; self.plen = {}; self.sched = None; self.cur = None
        self.calls = 0; self.marks_issued = 0

    def mark(self, tag):
        self.e.mark(self.buf.data_ptr(), self.ctr.data_ptr(), self.cap, int(tag)); self.marks_issued += 1

    def install(self, llm):
        from vllm.v1.worker import gpu_worker
        W = gpu_worker.Worker; tr = self
        try: self.sched = llm.llm_engine.engine_core.engine_core.scheduler
        except Exception as ex: log(f"step tracer: no scheduler handle ({type(ex).__name__}); running/waiting not recorded")
        if getattr(W, "_pause_traced", False): return
        orig_exec, orig_samp = W.execute_model, W.sample_tokens
        def execute_model(wself, so, *a, **k):
            if not tr.on: return orig_exec(wself, so, *a, **k)
            sid = tr.sid; tr.sid += 1; tr.calls += 1
            tr.steps[sid] = tr.compose(so, sid); tr.cur = sid
            tr.mark(4 * sid)
            out = orig_exec(wself, so, *a, **k)
            tr.mark(4 * sid + 1)
            if out is not None: tr.mark(4 * sid + 2); tr.cur = None      # no sample_tokens call for this step
            return out
        def sample_tokens(wself, *a, **k):
            out = orig_samp(wself, *a, **k)
            if tr.on and tr.cur is not None: tr.mark(4 * tr.cur + 2); tr.cur = None
            return out
        W.execute_model = execute_model; W.sample_tokens = sample_tokens; W._pause_traced = True

    def compose(self, so, sid):
        nst = dict(so.num_scheduled_tokens)
        comp = {}
        for r in so.scheduled_new_reqs:
            self.plen[r.req_id] = len(r.prompt_token_ids) if r.prompt_token_ids is not None else None
            comp[r.req_id] = r.num_computed_tokens
        c = so.scheduled_cached_reqs
        for rid, nc in zip(c.req_ids, c.num_computed_tokens): comp[rid] = nc
        pre = dec = npre = 0
        for rid, n in nst.items():
            pl = self.plen.get(rid); nc = comp.get(rid, 0)
            p = (n if n > 1 else 0) if pl is None else max(0, min(n, pl - nc))
            pre += p; dec += n - p; npre += p > 0
        run = wait = None
        if self.sched is not None:
            try: run = len(self.sched.running); wait = len(self.sched.waiting)
            except Exception: pass
        return dict(sid=sid, t_host=time.monotonic_ns(), reqs=len(nst), prefill_reqs=npre, prefill_tokens=pre,
                    decode_tokens=dec, finished_before=len(so.finished_req_ids), running=run, waiting=wait)

    def reset(self):
        import torch
        torch.cuda.synchronize(); self.ctr.zero_(); torch.cuda.synchronize()
        self.steps = {}; self.sid = 0; self.cur = None; self.marks_issued = 0

    def timeline(self):
        """steps sorted by GPU start: dicts with start / fwd_end / end (ns, %globaltimer), composition and class."""
        n = min(int(self.ctr.item()), self.cap)
        m = self.buf[:2 * n].cpu().numpy().reshape(n, 2)
        t = {}
        for g, tag in m:
            sid, k = int(tag) // 4, int(tag) % 4
            t.setdefault(sid, [None, None, None])[k] = int(g)
        out = []
        for sid, (a, b, c) in sorted(t.items()):
            st = dict(self.steps.get(sid, {"sid": sid}))
            st.update(start=a, fwd_end=b, end=c if c is not None else b)
            out.append(st)
        for i, st in enumerate(out):             # requests that finished in step i are reported by step i + 1
            st["finished"] = out[i + 1].get("finished_before") if i + 1 < len(out) else None
            pre, dec = st.get("prefill_tokens", 0), st.get("decode_tokens", 0)
            st["cls"] = ("empty" if pre + dec == 0 else "prefill_only" if dec == 0 else "decode_only" if pre == 0
                         else "mixed")
        out = [s for s in out if s["start"] is not None and s["end"] is not None]
        out.sort(key=lambda s: s["start"])
        return dict(steps=out, marks=int(n), dropped=max(0, int(self.ctr.item()) - self.cap), issued=self.marks_issued)

def tag_phase(tg, steps, starts):
    """serving state at GPU time tg: the step running (or 'between' steps), position in it, its composition."""
    i = bisect.bisect_right(starts, tg) - 1
    if i >= 0 and tg <= steps[i]["end"]:
        s = steps[i]; dur = s["end"] - s["start"]
        return dict(phase=s["cls"], step_sid=s["sid"], step_us=dur / 1e3, t_into_step_us=(tg - s["start"]) / 1e3,
                    frac_step=(tg - s["start"]) / dur if dur > 0 else None, in_forward=tg <= (s["fwd_end"] or s["end"]),
                    step_reqs=s.get("reqs"), step_prefill_tokens=s.get("prefill_tokens"),
                    step_decode_tokens=s.get("decode_tokens"), step_prefill_reqs=s.get("prefill_reqs"),
                    step_finished=s.get("finished"), running=s.get("running"), waiting=s.get("waiting"))
    prev_end = steps[i]["end"] if i >= 0 else None
    nxt = steps[i + 1]["start"] if i + 1 < len(steps) else None
    return dict(phase="between", step_sid=None, gap_since_prev_us=(tg - prev_end) / 1e3 if prev_end else None,
                gap_to_next_us=(nxt - tg) / 1e3 if nxt else None,
                next_cls=steps[i + 1]["cls"] if i + 1 < len(steps) else None)

# ------------------------------------------------------------------------------------- kernel trace (CUPTI) tagging
def kclass(name):
    n = name.lower()
    if n.startswith("cp_") or any(k in n for k in MECH_KERNELS): return "challenge"
    if "deep_gemm" in n or "deepgemm" in n or ("fp8" in n and "gemm" in n): return "fp8_gemm"
    if "reshape_and_cache" in n or "cache_kernel" in n: return "kv_cache_write"
    if "flash" in n or "fmha" in n or "attn" in n or "attention" in n: return "attention"
    if "rms" in n or "layernorm" in n or "layer_norm" in n: return "norm"
    if "rotary" in n or "rope" in n: return "rope"
    if "silu" in n or "act_and_mul" in n or "gelu" in n: return "activation"
    if "quant" in n or "per_token_group" in n: return "quant"
    if "reshape_and_cache" in n or "cache" in n: return "kv_cache_write"
    if any(k in n for k in ("topk", "top_k", "topp", "top_p", "sampl", "softmax", "argmax", "gumbel", "multinomial",
                            "sort", "radix")): return "sampling"
    if any(k in n for k in ("gemm", "cutlass", "gemv", "xmma", "cublas", "sm90_")): return "gemm_other"
    if n.startswith("triton"): return "triton_fused"
    if any(k in n for k in ("elementwise", "copy", "fill", "memcpy", "memset", "index", "cat", "reduce", "scatter",
                            "gather")): return "elementwise"
    return "other"

def load_kernel_trace(path):
    ev = [e for e in json.load(open(path))["traceEvents"] if e.get("cat") == "kernel"]
    ev.sort(key=lambda e: e["ts"])
    return ev

def anchor_offset(ev, rows):
    """CUPTI (trace us) <-> %globaltimer (ns): the challenge's cp_chal kernels in the trace against the first CTA start
    of the same challenges (order-matched with a lag search; median; spread reported)."""
    ch = [e for e in ev if "cp_chal" in e["name"]]
    rr = sorted([r for r in rows if r.get("first_start_gpu")], key=lambda r: r["first_start_gpu"])
    if len(ch) < 5 or len(rr) < 5: return None
    a = np.array([e["ts"] * 1e3 for e in ch]); best = None
    for lag in range(-3, 4):
        pairs = [(a[i + lag], rr[i]["first_start_gpu"]) for i in range(len(rr)) if 0 <= i + lag < a.size]
        if len(pairs) < 5: continue
        d = np.array([x - y for x, y in pairs]); med = float(np.median(d)); mad = float(np.median(np.abs(d - med)))
        if best is None or mad < best[1]: best = (med, mad, lag, len(pairs))
    med, mad, lag, n = best
    srt = np.sort(a); hit = 0
    for r in rr:                                 # validation: a cp_chal kernel within 20 us of each challenge's start
        t = r["first_start_gpu"] + med; j = int(np.searchsorted(srt, t))
        hit += any(0 <= q < srt.size and abs(srt[q] - t) < 20_000 for q in (j - 1, j))
    return dict(offset_ns=med, mad_ns=mad, lag=lag, pairs=n, cp_chal_kernels=len(ch), rows=len(rr), matched=hit)

def tag_kernels(tg, ev, starts, off_ns):
    """vLLM kernels running at GPU time tg (from the trace; challenge kernels excluded)."""
    t_us = (tg + off_ns) / 1e3
    i = bisect.bisect_right(starts, t_us)
    run = []
    for j in range(i - 1, max(-1, i - 400), -1):
        e = ev[j]
        if kclass(e["name"]) == "challenge": continue
        if e["ts"] <= t_us < e["ts"] + e["dur"]:
            a = e.get("args", {}); g = a.get("grid", [1, 1, 1]); b = a.get("block", [1, 1, 1])
            grid = int(np.prod(g)); thr = int(np.prod(b)); regs = int(a.get("registers per thread", 0))
            smem = int(a.get("shared memory", 0)); occ, _ = occupancy(regs, thr, smem)
            waves = math.ceil(grid / max(1, NSM * occ)) if occ else 1
            run.append(dict(name=e["name"][:120], cls=kclass(e["name"]), dur_us=e["dur"], t_into_us=t_us - e["ts"],
                            remaining_us=e["ts"] + e["dur"] - t_us, grid=grid, block=thr, regs=regs, smem=smem,
                            waves=waves, cta_est_us=e["dur"] / max(1, waves),
                            cta_remaining_est_us=(e["ts"] + e["dur"] - t_us) if waves <= 1 else e["dur"] / waves))
    if not run:
        nxt = ev[i]["name"][:120] if i < len(ev) else None
        return dict(kernel_cls="none_running", kernels_running=0, next_kernel=nxt)
    run.sort(key=lambda k: -k["remaining_us"])
    k0 = run[0]
    return dict(kernel_cls=k0["cls"], kernel=k0["name"], kernel_dur_us=k0["dur_us"], kernel_t_into_us=k0["t_into_us"],
                kernel_remaining_us=k0["remaining_us"], kernel_waves=k0["waves"], kernel_grid=k0["grid"],
                cta_remaining_est_us=k0["cta_remaining_est_us"], kernels_running=len(run),
                kernels_running_cls="+".join(sorted({k["cls"] for k in run})))

def cond_summary(rows, key, mechs, CP):
    out = []
    for m in mechs:
        for v in sorted({r.get(key) for r in rows if r["mech"] == m and r.get(key) is not None}):
            rr = [r for r in rows if r["mech"] == m and r.get(key) == v]
            col = lambda k: [r[k] for r in rr if r.get(k) is not None]
            hw = [r["total_us"] - r["main_us"] for r in rr if r.get("total_us") is not None]
            out.append(dict(mech=m, by=key, value=v, n=len(rr), first_sm_us=CP.dist(col("first_sm_us")),
                            med_sm_us=CP.dist(col("med_sm_us")), last_sm_us=CP.dist(col("last_sm_us")),
                            main_us=CP.dist(col("main_us")), hash_wait_us=CP.dist(hw),
                            trig_to_done_us=CP.dist(col("trig_to_done_us"))))
    return out

def log_cond(cs):
    for c in cs:
        g = lambda k, q="median": (c.get(k) or {}).get(q)
        f = lambda v: "-" if v is None else f"{v:8.1f}"
        log(f"  {c['mech']:8s} {c['by']:10s} {str(c['value']):16s} n {c['n']:4d} | last SM med {f(g('last_sm_us'))} "
            f"p99 {f(g('last_sm_us', 'p99'))} max {f(g('last_sm_us', 'max'))} | first {f(g('first_sm_us'))} | "
            f"hash wait {f(g('hash_wait_us'))} | trigger -> response {f(g('trig_to_done_us'))} p99 {f(g('trig_to_done_us', 'p99'))}")

class Triggerer:
    """Second host thread: arm (mechanism drawn at random), wait U(10, 40) ms, trigger, wait for the response.
    pre_gap (s): an unarmed pause before each arm (sanitizer pass: compute-sanitizer serialises kernels, so an armed
    spin kernel or a running challenge holds vLLM's kernels back; sparse triggers keep the leg's length bounded)."""
    def __init__(self, pzs, mechs, rng, nonce0, pre_gap=(0.0, 0.0), cal_pz=None, cal_every_s=0.0):
        self.pzs = pzs; self.mechs = mechs; self.rng = rng; self.nonce = nonce0; self.rows = []
        self.stop = threading.Event(); self.th = None; self.phase = None; self.pre_gap = pre_gap
        # in-wave host <-> %globaltimer calibrations (unarmed, between triggers): job 9640 showed a ~10 us offset error
        # over 67-85 s waves with only start / end calibrations (armwait 'between steps' latency -4 us)
        self.cal_pz = cal_pz; self.cal_every_s = cal_every_s; self.cals = []
    def run(self):
        order = self.rng.permutation(np.repeat(np.arange(len(self.mechs)), 100000)); i = 0; t_cal = time.monotonic()
        while not self.stop.is_set():
            if self.cal_pz is not None and time.monotonic() - t_cal >= self.cal_every_s:
                self.cals.append(self.cal_pz.calibrate(500)); t_cal = time.monotonic()
            m = self.mechs[order[i % order.size]]; pz = self.pzs[m]
            if self.pre_gap[1] > 0:
                if self.stop.wait(self.rng.uniform(*self.pre_gap)): break
                if i % 10 == 0: log(f"  trigger thread: {i} triggers")
            pz.arm()
            time.sleep(self.rng.uniform(0.01, 0.04))
            if self.stop.is_set(): disarm_clear(pz); break
            nonce = self.nonce; self.nonce += 1
            t0_, t1_, seq = pz.trigger(nonce); w = pz.wait(20_000)
            ts, tend = pz.stamps()
            self.rows.append(dict(i=len(self.rows), mech=m, wave=self.phase, nonce=nonce, seq=seq, t_trig_host=t0_,
                                  trig_call_ns=t1_ - t0_, wait_ok=w[0] > 0, err=int(w[2]), resp=pz.resp_hex()[0],
                                  seq_ok=bool((ts[:, 3] == seq).all()),
                                  done_seen_host_us=(w[0] - t0_) / 1e3 if w[0] > 0 else None, _ts=ts, _tend=tend))
            i += 1
    def start(self, phase):
        self.phase = phase; self.stop.clear(); self.th = threading.Thread(target=self.run, daemon=True); self.th.start()
    def finish(self):
        self.stop.set(); self.th.join(timeout=60)
        for pz in self.pzs.values(): disarm_clear(pz)

DISARM_ERR = []
def disarm_clear(pz):
    """disarm, then clear the host-mapped error word: the aborted armed launch sets err bit 4 ('skipped'), and the word is
    sticky, so without the clear every later trigger of that Pauser reports err 4 (job 9665's traced wave). The value
    seen at the disarm is kept in DISARM_ERR."""
    import pause_bench
    was = pz.armed; pz.disarm()
    if was:
        DISARM_ERR.append(int(pause_bench.ext().pz_err(pz.h))); pause_bench.ext().pz_clear_err(pz.h)

def run_wave(llm, tracer, trig, P, S, phase, trace_path=None):
    """one generate call with the step tracer on and the trigger thread running; optional kernel trace."""
    import torch
    tracer.reset(); tracer.on = True
    if trig is not None: trig.start(phase)
    t0 = time.time()
    if trace_path:
        from torch.profiler import profile as tprof, ProfilerActivity
        with tprof(activities=[ProfilerActivity.CUDA]) as prof:
            outs = llm.generate(P, S, use_tqdm=False)
    else:
        outs = llm.generate(P, S, use_tqdm=False)
    wall = time.time() - t0
    if trig is not None: trig.finish()
    tracer.on = False
    torch.cuda.synchronize()
    tl = tracer.timeline()
    if trace_path: prof.export_chrome_trace(trace_path)
    return outs, wall, tl

def off_piecewise(points, t, CP):
    """offset at host time t, linear between the two calibrations bracketing t (points sorted by t_host)"""
    ts = [p["t_host"] for p in points]; j = bisect.bisect_right(ts, t)
    j = min(max(j, 1), len(points) - 1)
    return CP.off_interp(points[j - 1], points[j], t)

def tag_rows(rows, tl, cal0, cal1, CP, ev=None, mid=()):
    steps = tl["steps"]; starts = [s["start"] for s in steps]
    pts = {m: sorted([cal0[m]] + list(mid) + [cal1[m]], key=lambda c: c["t_host"]) for m in cal0}
    for r in rows:
        o = off_piecewise(pts[r["mech"]], r["t_trig_host"], CP); tg = r["t_trig_host"] + o
        r.update(CP.analyse(r.pop("_ts"), r.pop("_tend"), tg), offset_used_ns=o, t_arrival_gpu=int(tg))
        r.update(tag_phase(tg, steps, starts))
    anchor = None
    if ev is not None:
        anchor = anchor_offset(ev, rows)
        if anchor is not None:
            kst = [e["ts"] for e in ev]
            lo = min(kst); hi = max(e["ts"] + e["dur"] for e in ev); anchor["trace_span_s"] = (hi - lo) / 1e6
            for r in rows:                       # only arrivals inside the traced span get a kernel tag
                t_us = (r["t_arrival_gpu"] + anchor["offset_ns"]) / 1e3
                if lo <= t_us <= hi: r.update(tag_kernels(r["t_arrival_gpu"], ev, kst, anchor["offset_ns"]))
    return anchor

def step_class_stats(tl):
    st = tl["steps"]; d = {}
    for s in st:
        c = d.setdefault(s["cls"], dict(steps=0, time_ms=0.0)); c["steps"] += 1; c["time_ms"] += (s["end"] - s["start"]) / 1e6
    if st:
        span = (st[-1]["end"] - st[0]["start"]) / 1e6
        d["between"] = dict(steps=None, time_ms=span - sum(v["time_ms"] for v in d.values()))
    return d

def profile(a):
    import torch
    from torch.profiler import profile as tprof, ProfilerActivity
    use_serve_toolkit()
    llm = make_llm(a); tok = llm.get_tokenizer(); rng = np.random.default_rng(1)
    cor = Corpus(corpus_tokens(tok))
    res = dict(job=JOB, cmd="profile", model=a.model, sampling=SAMPLING_DEFAULTS, phases={})
    os.makedirs(OUT, exist_ok=True)
    phases = {"decode": (96, 128, 1280, 257, 512), "prefill": (24, 1500, 2048, 1, 1), "mixed": (192, 128, 1280, 257, 1024)}
    for ph, (n, plo, phi, tlo, thi) in phases.items():
        P, _ = cor.take(n, rng, plo, phi); S = sampling(rng, n, tlo, thi, 7_000_000)
        llm.generate(P[:8], S[:8], use_tqdm=False)              # warm
        tr = f"/tmp/pause_trace_{JOB}_{ph}.json"
        t0 = time.time()
        with tprof(activities=[ProfilerActivity.CUDA]) as prof:
            outs = llm.generate(P, S, use_tqdm=False)
        wall = time.time() - t0
        prof.export_chrome_trace(tr)
        ev = [e for e in json.load(open(tr))["traceEvents"] if e.get("cat") == "kernel"]
        os.remove(tr)
        res["phases"][ph] = analyse_trace(ev, dict(prompts=n, prompt_len=(plo, phi), max_tokens=(tlo, thi), wall_s=wall,
                                                   **finish_stats(outs)))
        log(f"{ph}: {len(ev)} kernels, wall {wall:.1f} s; " + json.dumps(res["phases"][ph]["summary"]))
    p = f"{OUT}/{JOB}_vllm_profile.json"; json.dump(res, open(p, "w"), indent=1); log(f"wrote {p}")

def analyse_trace(ev, meta):
    ev = sorted(ev, key=lambda e: e["ts"])
    rows = {}
    ts = np.array([e["ts"] for e in ev], dtype=np.float64); du = np.array([e["dur"] for e in ev], dtype=np.float64)
    info = []
    for e in ev:
        g = e["args"].get("grid", [1, 1, 1]); b = e["args"].get("block", [1, 1, 1])
        grid = int(np.prod(g)); thr = int(np.prod(b))
        regs = int(e["args"].get("registers per thread", 0)); smem = int(e["args"].get("shared memory", 0))
        occ, _ = occupancy(regs, thr, smem)
        waves = math.ceil(grid / max(1, NSM * occ)) if occ else 1
        k = min(occ, -(-grid // NSM)) if occ else 0                  # CTAs per SM while the kernel is running
        fit = challenge_fit(regs, thr, smem, k) if occ else 0
        info.append((grid, thr, regs, smem, occ, waves, fit))
        name = e["name"]
        r = rows.setdefault(name, dict(n=0, total_us=0.0, durs=[], grid=set(), block=thr, regs=regs, smem=smem, occ=occ,
                                       waves=set(), fit=set()))
        r["n"] += 1; r["total_us"] += e["dur"]; r["durs"].append(e["dur"]); r["grid"].add(grid); r["waves"].add(waves); r["fit"].add(fit)
    busy = du.sum(); span = ts[-1] + du[-1] - ts[0]
    table = []
    for name, r in sorted(rows.items(), key=lambda kv: -kv[1]["total_us"]):
        d = np.array(r["durs"]); wv = max(r["waves"])
        table.append(dict(name=name[:160], n=r["n"], share=r["total_us"] / busy, dur_med_us=float(np.median(d)),
                          dur_max_us=float(d.max()), grids=sorted(r["grid"])[:6], block=r["block"], regs=r["regs"],
                          smem=r["smem"], occ=r["occ"], waves=sorted(r["waves"])[:6],
                          single_wave=(wv == 1), cta_est_max_us=float(d.max() / min(r["waves"])),
                          challenge_ctas_fit_beside=sorted(r["fit"])))
    # drain model at uniformly random busy times: single-wave (persistent or one-wave) kernel -> last SM free at the
    # kernel's end; multi-wave -> last SM free after one CTA duration (dur / waves); first SM: free at once if a
    # challenge CTA fits beside, else after the shortest residual (~0 for multi-wave, kernel end for single-wave)
    rng = np.random.default_rng(0)
    cum = np.cumsum(du); M = 20000
    pick = np.searchsorted(cum, rng.uniform(0, busy, M))
    u = rng.uniform(0, 1, M)
    last = np.empty(M); first = np.empty(M)
    for j, (i, x) in enumerate(zip(pick, u)):
        grid, thr, regs, smem, occ, waves, fit = info[i]
        rem = du[i] * (1 - x)
        if waves <= 1: last[j] = rem; first[j] = 0.0 if fit >= 1 else rem
        else: last[j] = du[i] / waves; first[j] = 0.0
    sw = sum(du[i] for i in range(len(ev)) if info[i][5] <= 1) / busy
    summ = dict(kernels=len(ev), busy_frac=float(busy / span), single_wave_time_share=float(sw),
                drain_last_sm_model_us=dict(median=float(np.median(last)), p99=float(np.percentile(last, 99)), max=float(last.max())),
                drain_first_sm_model_us=dict(median=float(np.median(first)), p99=float(np.percentile(first, 99))),
                longest_kernel_us=float(du.max()), **meta)
    return dict(summary=summ, kernels=table[:60])

# ------------------------------------------------------------------- cooperative DeepGEMM in vLLM (--dgpatch 1)
CHAL_GRID = 32 * NSM // 8           # CTAs of a B=8 challenge (Pauser: lanes = 32 * SMs, grid = lanes / 8)

class DGPatch:
    """vLLM's DeepGEMM fp8_gemm_nt (block-scale FP8 linear, M >= 32) replaced by the cooperative sm90_fp8_gemm_1d2d
    (deepgemm_interruptible_1d2d.cuh, validated per instance by `pause_bench.py dg`). For every new
    combination of tensor shapes, strides and dtypes, DeepGEMM's own host code is captured once into a side CUDA graph
    (nothing runs) and its single kernel node's launch parameters become a template; each call then retargets the
    template to the call's tensors (cuTensorMapReplaceAddress on the 4 TMA descriptors + the sfb pointer, dg_launch_v)
    and launches the patched kernel with the oversubscribed grid and the armwait Pauser's counters. Falls back to
    DeepGEMM's own launch for a new combination met during a CUDA graph capture, for calls with extra arguments and for combinations
    that do not capture as one sm90_fp8_gemm_1d2d node or have no patched cubin. The first eager call of every
    template (after engine init, so vLLM's memory profile is untouched) is checked bit for bit against DeepGEMM's own
    kernel on a scratch output."""
    def __init__(self, CP, cnt, ctl, extra=3, timeout_ns=50_000_000):
        import torch, deepgemm_interruptible as D
        self.CP, self.e, self.D, self.torch = CP, CP.ext(), D, torch
        self.cnt, self.ctl = cnt, ctl
        self.grid, self.reserve, self.to = NSM * (1 + extra), NSM, int(timeout_ns)
        self.tpl, self.bad, self.inst, self.verified = {}, {}, {}, set()
        self.verify_on = False
        self.side = torch.cuda.Stream()
        self.eager_stream = None
        self.st = dict(calls=0, patched=0, ue8m0_calls=0, sf_aligned=0, fb_capturing=0, fb_kwargs=0, fb_unpatchable=0, fb_align=0, fb_stream=0, templates=0,
                       template_s=0.0, verified=0, mismatches=0)
        self.mismatch = []; self.local = {}
        self.pin = D.freeze(CP)              # per-process snapshot of the patch
        if self.pin["failed"]: raise RuntimeError(f"DGPatch: {len(self.pin['failed'])} instances failed to compile")
    def install(self):
        import vllm.utils.deep_gemm as ud
        import vllm.model_executor.warmup.deep_gemm_warmup as wu                   # keeps DeepGEMM's own (imported first)
        import vllm.model_executor.kernels.linear.scaled_mm.deep_gemm as kd
        import vllm.model_executor.kernels.linear.scaled_mm.flashinfer as fi
        ud._lazy_init(); self.orig = ud._fp8_gemm_nt_impl; self.ud = ud
        import vllm.third_party.deep_gemm as dgm
        self.align_sf = dgm.get_mn_major_tma_aligned_tensor
        assert self.orig is not None, "DeepGEMM fp8_gemm_nt not available"
        self.patched_mods = []
        for m in (kd, fi):
            if getattr(m, "fp8_gemm_nt", None) is ud.fp8_gemm_nt: m.fp8_gemm_nt = self.call; self.patched_mods.append(m.__name__)
        log(f"DGPatch: fp8_gemm_nt replaced in {self.patched_mods}; grid {self.grid}, reserve {self.reserve}, "
            f"challenge grid {CHAL_GRID}, wait bound {self.to / 1e6:.0f} ms; warmup keeps DeepGEMM's own ({wu.__name__})")
    def snapshot(self): return dict(self.st, keys=len(self.tpl), unpatchable_keys=len(self.bad))
    def call(self, a, b, out, is_deep_gemm_e8m0_used=None, **kw):
        torch = self.torch
        self.st["calls"] += 1
        # vLLM passes is_deep_gemm_e8m0_used=True on this H100 (power-of-two scales); on SM90 DeepGEMM runs the same
        # sm90_fp8_gemm_1d2d either way, and the flag is passed through to every DeepGEMM call made here (template
        # capture, verification, fallback); a capture that is not one 1d2d node is not patched
        ue = self.ud.is_deep_gemm_e8m0_used() if is_deep_gemm_e8m0_used is None else bool(is_deep_gemm_e8m0_used)
        dis = not ue
        if kw:
            self.st["fb_kwargs"] += 1; return self.orig(a, b, out, disable_ue8m0_cast=dis, **kw)
        self.st["ue8m0_calls"] += int(ue)
        a0 = a                               # the call's own arguments: fallbacks and the verification use them
        A, As = a; B, Bs = b
        # vLLM's activation scales are column-major (M, K/128) with stride M; the TMA needs the M stride rounded up to
        # 4 floats (16 B). For other M, DeepGEMM's fp8_gemm_nt runs its own get_mn_major_tma_aligned_tensor first (a 2nd
        # kernel node in job 9665's captures); the same function is called here, and the template uses its output
        M_ = int(A.shape[0])
        if As.dim() == 2 and As.dtype == torch.float32 and As.stride(0) == 1 and As.stride(1) != (M_ + 3) // 4 * 4:
            As = self.align_sf(As); a = (A, As); self.st["sf_aligned"] += 1
        key = (tuple(A.shape), A.stride(), A.dtype, tuple(As.shape), As.stride(), As.dtype, tuple(B.shape), B.stride(),
               B.dtype, tuple(Bs.shape), Bs.stride(), Bs.dtype, tuple(out.shape), out.stride(), out.dtype, dis)
        ptrs = (A.data_ptr(), As.data_ptr(), B.data_ptr(), Bs.data_ptr(), out.data_ptr())
        if any(p % 16 for p in ptrs) or not (A.is_cuda and As.is_cuda and B.is_cuda and Bs.is_cuda and out.is_cuda):
            self.st["fb_align"] += 1; return self.orig(a0, b, out, disable_ue8m0_cast=dis)
        capturing = torch.cuda.is_current_stream_capturing()
        sid = torch.cuda.current_stream().cuda_stream
        if not capturing and self.verify_on:  # one control-word buffer: launches must be serial (one eager stream after init)
            if self.eager_stream is None: self.eager_stream = sid
            elif sid != self.eager_stream:
                self.st["fb_stream"] += 1; return self.orig(a0, b, out, disable_ue8m0_cast=dis)
        h = self.tpl.get(key)
        if h is None:
            if key in self.bad: self.st["fb_unpatchable"] += 1; return self.orig(a0, b, out, disable_ue8m0_cast=dis)
            if capturing: self.st["fb_capturing"] += 1; return self.orig(a0, b, out, disable_ue8m0_cast=dis)
            h = self.make_template(key, a, b, out, dis)
            if h is None: self.st["fb_unpatchable"] += 1; return self.orig(a0, b, out, disable_ue8m0_cast=dis)
        self.e.dg_launch_v(h, *ptrs, int(A.shape[0]), self.grid, self.ctl.data_ptr(), self.cnt.data_ptr(), CHAL_GRID,
                           self.reserve, self.to, torch.cuda.current_stream().cuda_stream)
        self.st["patched"] += 1
        if self.verify_on and not capturing and key not in self.verified:
            ref = torch.empty_like(out); self.orig(a0, b, ref, disable_ue8m0_cast=dis)
            same = torch.equal(ref.view(torch.int16), out.view(torch.int16))
            self.verified.add(key); self.st["verified"] += 1
            if not same:
                self.st["mismatches"] += 1
                self.mismatch.append(dict(M=int(A.shape[0]), N=int(B.shape[0]), K=int(A.shape[1]), As_stride=list(As.stride())))
            del ref
    def make_template(self, key, a, b, out, dis):
        torch = self.torch; t0 = time.time(); h = None
        try:
            g = torch.cuda.CUDAGraph(keep_graph=True)
            with torch.cuda.stream(self.side):
                g.capture_begin(capture_error_mode="relaxed")
                try: self.orig(a, b, out, disable_ue8m0_cast=dis)
                finally: g.capture_end()
            info = self.e.dg_extract(g.raw_cuda_graph()); h = info[0]
            if info[7] != 1: raise RuntimeError(f"{info[7]} kernel nodes in the capture")
            name = self.e.dg_name(h)
            if name not in self.inst:
                t, _ = self.D.demangled_args(name); cub = self.D.cubin_path(t) if t else None
                self.inst[name] = (t, cub if cub and os.path.exists(cub) else None)
            t, cub = self.inst[name]
            if cub is None: raise RuntimeError("no patched cubin for this instance")
            r = self.e.dg_load_patched(h, cub)
            self.local[self.D.args_key(t)] = (int(r[2]), int(r[5]))
            del g
        except Exception as ex:
            self.bad[key] = f"{type(ex).__name__}: {str(ex)[:160]}"
            if h is not None: self.e.dg_free(h)
            return None
        self.tpl[key] = h; self.st["templates"] += 1; self.st["template_s"] += time.time() - t0
        return h

def pauser_with_cnt(CP, region, cnt, **kw):
    """Pauser whose challenge counters live in a buffer allocated before vLLM (the patched DeepGEMM kernels captured
    in vLLM's CUDA graphs read that pointer): Pauser's own torch.zeros(16, int32) for its counters returns `cnt`."""
    import torch
    real = torch.zeros; used = []
    def z(*args, **k):
        if args == (16,) and k.get("dtype") is torch.int32 and not used:
            used.append(1); cnt.zero_(); return cnt
        return real(*args, **k)
    torch.zeros = z
    try: pz = CP.Pauser(region, **kw)
    finally: torch.zeros = real
    assert pz.cnt.data_ptr() == cnt.data_ptr() and pz.grid == CHAL_GRID, "pauser_with_cnt: counters / grid"
    return pz

def tokens_of(outs): return [list(o.outputs[0].token_ids) for o in outs]

def pause(a):
    import torch
    import pause_bench as CP
    child = None
    if a.dgpatch and not a.ref_only and a.dg_child:
        # unpatched reference in a child process first (GPU free; same corpus, rng and sampling): outputs, throughput
        import subprocess
        cmd = [sys.executable, os.path.abspath(__file__), "pause", "--module", a.module, "--mechs", a.mechs,
               "--ref_only", "1", "--ref_reps", str(a.ref_reps)] + (["--carveout", str(a.carveout)] if a.carveout is not None else [])
        log(f"unpatched reference leg (child): {' '.join(cmd)}"); t0 = time.time()
        rc = subprocess.run(cmd, timeout=2400).returncode
        cp_ = f"{OUT}/{JOB}_dg_ref_unpatched.json"
        if rc != 0 or not os.path.exists(cp_): log(f"unpatched reference leg failed (rc {rc})"); log("VLLM DG RUN FAILED"); sys.exit(1)
        child = json.load(open(cp_)); log(f"unpatched reference leg done ({time.time() - t0:.0f} s): walls {child['walls']}")
    CP.ext(); use_serve_toolkit()
    # 64 + 16 bytes before vLLM in both legs (identical memory profile): the armwait Pauser's counters and the
    # patched DeepGEMM's control words (pointers captured in vLLM's CUDA graphs)
    cnt_early = torch.zeros(16, dtype=torch.int32, device="cuda"); dg_ctl = torch.zeros(8, dtype=torch.int32, device="cuda")
    dgp = None
    if a.dgpatch and not a.ref_only:
        dgp = DGPatch(CP, cnt_early, dg_ctl); dgp.install()
    llm = make_llm(a); tok = llm.get_tokenizer(); rng = np.random.default_rng(2)
    try: kv_blocks = int(llm.llm_engine.vllm_config.cache_config.num_gpu_blocks)
    except Exception: kv_blocks = None
    log(f"KV cache blocks {kv_blocks}")
    if dgp is not None:
        log(f"DGPatch after engine init: {json.dumps(dgp.snapshot())}; unpatchable {list(dgp.bad.values())[:4]}")
        dgp.verify_on = True
    cor = Corpus(corpus_tokens(tok))
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    rb = int(min(a.region_gib * 2 ** 30, free - 3 * 2 ** 30)) // 2 ** 20 * 2 ** 20
    region = CP.make_region(rb)
    mechs = a.mechs.split(",")
    if a.carveout is not None:
        log(f"shared-memory carveout {a.carveout} % for the challenge kernels: rc {CP.ext().set_carveout(a.carveout)}")
    if a.dgpatch or a.ref_only:
        pzs = {m: (pauser_with_cnt(CP, region, cnt_early, B=a.B, mech=m, signal_pause=bool(dgp)) if m == "armwait"
                   else CP.Pauser(region, B=a.B, mech=m)) for m in mechs}
    else:
        pzs = {m: CP.Pauser(region, B=a.B, mech=m) for m in mechs}
    tracer = StepTracer(CP); tracer.install(llm)
    res = dict(job=JOB, cmd="pause", model=a.model, region_bytes=rb, mechs=mechs, module_hash=CP.module_hash(),
               dgpatch=bool(dgp), kv_blocks=kv_blocks,
               source_tag=CP.source_tag(), gpu=CP.gpu_info(), gt_res=CP.gt_resolution(), carveout=a.carveout,
               sampling=SAMPLING_DEFAULTS, corpus_start=cor.start,
               load=dict(prompt_len=(a.in_min, a.in_max), max_tokens=(a.out_min, a.out_max), ignore_eos=False),
               cells=[], cond=[])
    for m, pz in pzs.items(): res.setdefault("calib_start", {})[m] = pz.calibrate()
    idle = {}
    for m, pz in pzs.items():                                    # vLLM loaded, not generating
        rows = CP.run_trials(pz, None, 40, rng, 90_000_000 + 1000 * len(idle)); idle[m] = CP.summarize(rows)
        res["cells"].append(dict(mech=m, wl="vllm_idle", **idle[m])); log(f"vllm idle {m:8s} {CP.fmt(idle[m])}")
    W = dict(ref=a.n_untraced, untraced=a.n_untraced, traced=a.n_traced)
    loads = {}
    for w in ("untraced", "traced"):
        P, lens = cor.take(W[w], rng, a.in_min, a.in_max); S = sampling(rng, W[w], a.out_min, a.out_max, 10_000_000 * (1 + len(loads)))
        loads[w] = (P, S, lens)
    P8, _ = cor.take(8, rng, a.in_min, a.in_max)
    llm.generate(P8, sampling(rng, 8, 257, 300, 1), use_tqdm=False)          # warm
    # reference: the untraced wave's requests without challenges (throughput reference)
    if not (a.dgpatch or a.ref_only):
        t0 = time.time(); ref = llm.generate(loads["untraced"][0], loads["untraced"][1], use_tqdm=False); t_ref = time.time() - t0
        res["reference"] = dict(wall_s=t_ref, **finish_stats(ref)); log(f"reference generate {res['reference']}")
    else:
        refs = []; walls = []; dgs = []
        for r_ in range(a.ref_reps):
            s0 = dgp.snapshot() if dgp else None
            t0 = time.time(); ref = llm.generate(loads["untraced"][0], loads["untraced"][1], use_tqdm=False); t_ref = time.time() - t0
            refs.append(tokens_of(ref)); walls.append(t_ref)
            if dgp: dgs.append(dict(before=s0, after=dgp.snapshot()))
            log(f"reference generate {r_} ({'patched' if dgp else 'unpatched'} DeepGEMM): {t_ref:.2f} s, {finish_stats(ref)}"
                + (f"; DGPatch {json.dumps(dgp.snapshot())}" if dgp else ""))
        same_reps = sum(1 for x, y in zip(refs[0], refs[-1]) if x == y)
        if a.ref_only:
            CP.write_json(f"{JOB}_dg_ref_unpatched.json", dict(job=JOB, walls=walls, kv_blocks=kv_blocks, tokens=refs,
                          reps_identical=same_reps, requests=len(refs[0]), finish=finish_stats(ref)))
            log(f"unpatched reference: walls {np.round(walls, 2).tolist()} s; rep 0 vs last identical {same_reps} / {len(refs[0])}")
            return
        if child is None:
            child = dict(walls=[float("nan")], kv_blocks=None, reps_identical=None, tokens=[[]])
        cmp_ = dict(patched_walls=walls, unpatched_walls=child["walls"], kv_blocks_patched=kv_blocks,
                    kv_blocks_unpatched=child["kv_blocks"], unpatched_reps_identical=child["reps_identical"],
                    patched_reps_identical=same_reps, requests=len(refs[0]),
                    identical_to_unpatched=[sum(1 for x, y in zip(rp, child["tokens"][-1]) if x == y) for rp in refs],
                    tokens_identical_to_unpatched=[sum(sum(1 for u, v in zip(x, y) if u == v) for x, y in zip(rp, child["tokens"][-1])) for rp in refs],
                    output_tokens=sum(len(x) for x in refs[-1]),
                    throughput_cost_last_rep=walls[-1] / child["walls"][-1] - 1.0, dg_phases=dgs)
        res["dg_reference"] = cmp_
        res["reference"] = dict(wall_s=t_ref, **finish_stats(ref))
        log(f"DG reference comparison: {json.dumps({k: v for k, v in cmp_.items() if k != 'dg_phases'})}")
    trig = Triggerer(pzs, mechs, rng, 91_000_000, cal_pz=pzs[mechs[0]], cal_every_s=1.5)
    allrows = []; tls = {}; anchors = {}
    for w in ("untraced", "traced"):
        P, S, lens = loads[w]
        torch.cuda.synchronize(); cal0 = {m: pz.calibrate() for m, pz in pzs.items()}
        tr = f"/tmp/pause_trace_{JOB}_{w}.json" if w == "traced" else None
        nrow0 = len(trig.rows); ncal0 = len(trig.cals)
        outs, wall, tl = run_wave(llm, tracer, trig, P, S, w, tr)
        cal1 = {m: pz.calibrate() for m, pz in pzs.items()}
        rows = trig.rows[nrow0:]
        ev = None
        if tr:
            t1 = time.time(); ev = load_kernel_trace(tr); os.remove(tr)
            log(f"kernel trace: {len(ev)} kernels ({time.time() - t1:.0f} s to load)")
            vk = [e for e in ev if kclass(e["name"]) != "challenge"]
            res["trace_summary"] = analyse_trace(vk, dict(wave=w, requests=len(P)))
            log(f"traced wave kernel summary: {json.dumps(res['trace_summary']['summary'])}")
        mid = trig.cals[ncal0:]
        anchors[w] = tag_rows(rows, tl, cal0, cal1, CP, ev, mid)
        m0 = mechs[0]
        dev = [c["offset_ns"] - CP.off_interp(cal0[m0], cal1[m0], c["t_host"]) for c in mid]
        cal_info = dict(n_mid=len(mid), drift_total_ns=cal1[m0]["offset_ns"] - cal0[m0]["offset_ns"],
                        mid_dev_from_linear_ns=dict(max_abs=int(max(abs(d) for d in dev)) if dev else None,
                                                    median=int(np.median(dev)) if dev else None),
                        mid_rtt_min_ns=int(min(c["rtt_min_ns"] for c in mid)) if mid else None)
        fs = finish_stats(outs)
        if w == "untraced":
            same = sum(1 for x, y in zip(ref, outs) if list(x.outputs[0].token_ids) == list(y.outputs[0].token_ids))
            fs.update(outputs_identical_to_reference=same, slowdown_vs_reference=(wall - t_ref) / t_ref)
        tls[w] = dict(wall_s=wall, triggers=len(rows), steps=len(tl["steps"]), marks=tl["marks"], dropped=tl["dropped"],
                      step_classes=step_class_stats(tl), finish=fs, anchor=anchors[w],
                      challenge_gpu_time_s=sum(r["total_us"] for r in rows) / 1e6, calibration=cal_info)
        log(f"wave {w}: {json.dumps(tls[w])}")
        allrows += rows
        CP.write_csv(f"{JOB}_vllm_steps_{w}.csv", tl["steps"])
    res["waves"] = tls
    for m in mechs:
        rr = [r for r in allrows if r["mech"] == m]
        s = CP.summarize(rr, idle[m]["main_us"]["median"], idle[m]["total_us"]["median"])
        s.update(mech=m, wl="vllm_busy")
        res["cells"].append(s); log(f"vllm busy {m:8s} {CP.fmt(s)}")
    res["cond"] += cond_summary(allrows, "phase", mechs, CP)
    res["cond"] += cond_summary([r for r in allrows if r.get("kernel_cls")], "kernel_cls", mechs, CP)
    log("pause latency by serving phase at arrival and by kernel class at arrival (traced wave):"); log_cond(res["cond"])
    # cost of staying armed: one generate call with a pre-armed challenge never triggered (watchdog disarms after
    # hold_timeout_s), alternating with unarmed calls of the same prompts (fixed output length: equal work)
    P2, _ = cor.take(96, rng, 128, 512); S2 = sampling(rng, 96, 300, 300, 20_000_000, ignore_eos=True)
    hold = {}
    for m, pz in pzs.items():
        if m not in ("armspin", "armwait") or a.skip_hold: continue
        un, ar, fired = [], [], []
        for _ in range(2):
            t0 = time.time(); llm.generate(P2, S2, use_tqdm=False); un.append(time.time() - t0)
            pz.arm(); done = threading.Event(); wd = {"fired": False}
            def watchdog(pz=pz, done=done, wd=wd):
                if not done.wait(a.hold_timeout_s): wd["fired"] = True; pz.disarm()
            th2 = threading.Thread(target=watchdog, daemon=True); th2.start()
            t0 = time.time(); llm.generate(P2, S2, use_tqdm=False); ar.append(time.time() - t0)
            done.set(); th2.join(timeout=120)
            if not wd["fired"]: pz.disarm()
            fired.append(wd["fired"])
        hold[m] = dict(unarmed_s=un, armed_s=ar, watchdog_fired=fired, armed_cost=float(np.median(ar) / np.median(un) - 1.0))
        log(f"armed hold {m}: unarmed {np.round(un, 2).tolist()} s, armed {np.round(ar, 2).tolist()} s, watchdog fired {fired}")
    res["armed_hold"] = hold
    chk = CP.Pauser(region, B=a.B, mech="plain"); bad = 0; nchk = 0
    for r in allrows[:: max(1, len(allrows) // 80)]:
        chk.trigger(r["nonce"]); chk.wait(20_000); bad += chk.resp_hex()[0] != r["resp"]; nchk += 1
    res.update(triggers=len(allrows), resp_recheck=nchk, resp_recheck_mismatches=int(bad),
               all_wait_ok=all(r["wait_ok"] for r in allrows), all_seq_ok=all(r["seq_ok"] for r in allrows),
               err_any=any(r["err"] for r in allrows), corpus_end=cor.off)
    log(f"{len(allrows)} triggers; response recheck {bad} bad of {nchk}; waits ok {res['all_wait_ok']}, seq ok {res['all_seq_ok']}")
    dg_fail = []
    if dgp is not None:
        res["disarm_err"] = DISARM_ERR
        res["dg"] = dict(final=dgp.snapshot(), mismatches=dgp.mismatch[:50], unpatchable=list(dgp.bad.values())[:50],
                         instances_used=sorted(dgp.D.args_key(t) for t, _ in dgp.inst.values() if t),
                         local_bytes=dgp.local, patched_modules=dgp.patched_mods,
                         pin={k: v for k, v in dgp.pin.items() if k != "failed"})
        log(f"DGPatch final: {json.dumps(res['dg']['final'])}; instances used {len(res['dg']['instances_used'])}")
        if dgp.st["mismatches"]: dg_fail.append(f"{dgp.st['mismatches']} templates differ from DeepGEMM's own output")
        if bad: dg_fail.append(f"{bad} challenge responses wrong")
        if not (res["all_wait_ok"] and res["all_seq_ok"]) or res["err_any"]: dg_fail.append("challenge wait / sequence / error flags")
    CP.write_csv(f"{JOB}_vllm_pause.csv", allrows); p = CP.write_json(f"{JOB}_vllm_pause.json", res); log(f"wrote {p}")
    if dgp is not None:
        for f_ in dg_fail: log(f"  FAIL {f_}")
        log("VLLM DG RUN FAILED" if dg_fail else "VLLM DG RUN PASSED")

def check(a):
    """bring-up leg (run by pause_bench.py check): the paths of `pause` on a 2-layer, dummy-weight Qwen3-32B-FP8."""
    import torch
    import pause_bench as CP
    san = os.environ.get("HK_SANITIZE") == "1"
    CP.ext(); use_serve_toolkit()
    llm = make_llm(a, layers=2); tok = llm.get_tokenizer(); rng = np.random.default_rng(3)   # CUDA graphs (serve_challenge's set)
    cor = Corpus(corpus_tokens(tok))
    region = CP.make_region(256 * 2 ** 20 if san else 2 * 2 ** 30)
    mechs = a.mechs.split(",")
    if a.carveout is not None:
        log(f"shared-memory carveout {a.carveout} % for the challenge kernels: rc {CP.ext().set_carveout(a.carveout)}")
    pzs = {m: CP.Pauser(region, B=a.B, mech=m) for m in mechs}
    tracer = StepTracer(CP); tracer.install(llm)
    fails = []
    if os.environ.get("PYTORCH_NO_CUDA_MEMORY_CACHING"): fails.append("uncached allocator in the vLLM process")
    n = 8 if san else 32
    P, lens = cor.take(n, rng, a.in_min, a.in_max); S = sampling(rng, n, 257, 272 if san else 400, 30_000_000)
    for m, pz in pzs.items(): pz.calibrate()
    cal0 = {m: pz.calibrate() for m, pz in pzs.items()}
    # sanitizer pass: no challenge while vLLM steps run (compute-sanitizer makes launches blocking and serialises
    # kernels, so an armed challenge stream and vLLM's launches, which hold the GIL, wait on each other: job 9605
    # stalled); the wave runs alone with the tracer, every mechanism is triggered with vLLM idle before and after
    # it, in the same process (serve_challenge's sanitizer pass does the same). Full speed: triggers during the wave + kernel trace.
    trig = Triggerer(pzs, mechs, rng, 95_000_000)
    tr = None if san else f"/tmp/pause_trace_{JOB}_check.json"
    if san:
        def idle_round(tag):
            for m in mechs:
                for _ in range(2):
                    pz = pzs[m]; pz.arm(); time.sleep(0.01); nonce = trig.nonce; trig.nonce += 1
                    t0_, t1_, seq = pz.trigger(nonce); w = pz.wait(60_000); ts, tend = pz.stamps()
                    trig.rows.append(dict(i=len(trig.rows), mech=m, wave=tag, nonce=nonce, seq=seq, t_trig_host=t0_,
                                          trig_call_ns=t1_ - t0_, wait_ok=w[0] > 0, err=int(w[2]), resp=pz.resp_hex()[0],
                                          seq_ok=bool((ts[:, 3] == seq).all()), done_seen_host_us=(w[0] - t0_) / 1e3 if w[0] > 0 else None,
                                          _ts=ts, _tend=tend))
            log(f"  idle triggers ({tag}): {len(trig.rows)} so far")
        idle_round("before")
        outs, wall, tl = run_wave(llm, tracer, None, P, S, "check", None)
        idle_round("after")
    else:
        outs, wall, tl = run_wave(llm, tracer, trig, P, S, "check", tr)
    cal1 = {m: pz.calibrate() for m, pz in pzs.items()}
    rows = trig.rows
    ev = None
    if tr: ev = load_kernel_trace(tr); os.remove(tr)
    anchor = tag_rows(rows, tl, cal0, cal1, CP, ev)
    fs = finish_stats(outs); steps = tl["steps"]
    log(f"check wave: {wall:.1f} s, {len(rows)} triggers, {len(steps)} steps (execute_model calls {tracer.calls}), "
        f"marks {tl['marks']} issued {tl['issued']} dropped {tl['dropped']}; finish {fs}; classes {step_class_stats(tl)}; anchor {anchor}")
    if len(rows) < len(mechs): fails.append(f"only {len(rows)} triggers")
    if {r["mech"] for r in rows} != set(mechs): fails.append(f"mechanisms triggered {sorted({r['mech'] for r in rows})}")
    if not all(r["wait_ok"] and r["seq_ok"] and r["err"] == 0 for r in rows): fails.append("wait / seq / err")
    if tl["dropped"] or tl["marks"] != tl["issued"]: fails.append(f"marks {tl['marks']} != issued {tl['issued']}")
    if not steps or any(not (s["start"] <= (s["fwd_end"] or s["end"]) <= s["end"]) for s in steps): fails.append("step marker order")
    if any(steps[i]["end"] > steps[i + 1]["start"] for i in range(len(steps) - 1)): fails.append("steps overlap")
    if sum(s.get("prefill_tokens", 0) for s in steps) < sum(lens): fails.append("prefill tokens < prompt tokens")
    if not any(s["cls"] == "decode_only" for s in steps): fails.append("no decode-only step")
    if not all(r.get("phase") for r in rows): fails.append("untagged trigger")
    if fs["requests"] != n or fs["output_tokens"] < n * 257 * 0 + 1: fails.append(f"outputs {fs}")
    if SAMPLING_DEFAULTS.get("temperature") != 0.6 or SAMPLING_DEFAULTS.get("top_k") != 20: fails.append(f"sampling {SAMPLING_DEFAULTS}")
    if not san:
        if anchor is None or anchor["mad_ns"] > 20_000: fails.append(f"kernel-trace anchor {anchor}")
        elif sum(1 for r in rows if r.get("kernel_cls")) < 0.5 * len(rows): fails.append("rows without kernel tag")
    chk = CP.Pauser(region, B=a.B, mech="plain"); bad = 0
    for r in rows:
        chk.trigger(r["nonce"]); chk.wait(20_000); bad += chk.resp_hex()[0] != r["resp"]
    if bad: fails.append(f"{bad} responses differ from the idle recomputation")
    for r in rows[:12]:
        log(f"  trigger {r['mech']:8s} phase {r.get('phase'):12s} step {r.get('step_sid')} frac {r.get('frac_step')} "
            f"kernel {r.get('kernel_cls')} last SM {r.get('last_sm_us'):.1f} us")
    CP.write_csv(f"{JOB}_vllm_check_rows.csv", rows)
    if fails: log(f"VLLM CHECK FAILED: {fails}"); sys.exit(3)
    log("VLLM CHECK PASSED")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["profile", "pause", "check"])
    ap.add_argument("--module", default="pause_bench")   # names the measured module in the command line (recorded)
    ap.add_argument("--model", default=None)            # default: the Qwen/Qwen3-32B-FP8 snapshot under <POE_MODEL_CACHE>
    ap.add_argument("--gpu_util", type=float, default=0.76)
    ap.add_argument("--max_model_len", type=int, default=4096)
    ap.add_argument("--region_gib", type=float, default=16.0)
    ap.add_argument("--mechs", default="plain,graph,armspin,armwait")
    ap.add_argument("--hold_timeout_s", type=float, default=60.0)
    ap.add_argument("--B", type=int, default=8)
    ap.add_argument("--in_min", type=int, default=128); ap.add_argument("--in_max", type=int, default=1280)
    ap.add_argument("--out_min", type=int, default=257); ap.add_argument("--out_max", type=int, default=1024)
    ap.add_argument("--n_untraced", type=int, default=288); ap.add_argument("--n_traced", type=int, default=160)
    ap.add_argument("--carveout", type=int, default=None)
    ap.add_argument("--dgpatch", type=int, default=0)       # interruptible DeepGEMM in vLLM (unpatched child leg first)
    ap.add_argument("--ref_only", type=int, default=0)      # child leg: unpatched reference generates only
    ap.add_argument("--ref_reps", type=int, default=2)
    ap.add_argument("--skip_hold", type=int, default=0)
    ap.add_argument("--dg_child", type=int, default=1)      # 0: smoke run of the patched leg only (no comparison)
    a = ap.parse_args()
    if a.model is None:
        from common import paths; a.model = paths.snapshot(MODEL_32B_ID)
    if a.cmd == "check": a.gpu_util = min(a.gpu_util, 0.45)
    {"profile": profile, "pause": pause, "check": check}[a.cmd](a)

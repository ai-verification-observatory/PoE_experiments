# serve_analyze (cr_serve_bench_analyze in the private tree): tables from serve_challenge runs (CPU only). Joins every
# verifier row (phase_XX_<where>.jsonl) with the responder's log row (same phase and seq) and the GPU stamps; host and GPU clocks are tied by the responder's
# calibration stamps (offset = host - %globaltimer, bounded by [A - G, C - G] per stamp, linear fit over the run).
#   python memory_challenges/serving/serve_analyze.py RUN [RUN ...]   writes results/serve/<RUN>/breakdown.csv and
#   summary.json and prints the tables (analysis.txt); needs the raw records of the release asset `serving`. The kernel
#   trace may be the full Kineto export (trace_<pid>.json) or the kernel events only, gzipped (trace_<pid>.json.gz, as
#   in the asset).
import os, sys, json, glob, math, gzip
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = f"{HERE}/results/serve"
LOG_COLS = ["lid", "phase", "seq", "type", "B", "nonce", "rx_kernel", "rx_user", "launch0", "launch1", "seen", "tx0", "tx1",
            "status", "r0", "r1", "r2", "r3", "g_begin", "g_first_start", "g_last_start", "g_unused3", "g_unused4",
            "g_leaf", "g_end", "g_err"]

def stats(v):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], dtype=np.float64)
    if v.size == 0: return dict(n=0)
    return dict(n=int(v.size), median=float(np.median(v)), p90=float(np.percentile(v, 90)), p99=float(np.percentile(v, 99)),
                max=float(v.max()), mean=float(v.mean()), min=float(v.min()))

def clock_fit(cal):
    # cal: (A, G, C) int64 rows; returns offset(G) = a + b * (G - G0) [ns] and diagnostics
    cal = cal.astype(np.int64)
    lo = cal[:, 0] - cal[:, 1]; hi = cal[:, 2] - cal[:, 1]; mid = (lo + hi) / 2.0; w = hi - lo
    keep = w <= np.percentile(w, 50)
    G0 = int(cal[0, 1]); x = (cal[keep, 1] - G0).astype(np.float64); y = mid[keep]
    b, a = np.polyfit(x, y, 1) if keep.sum() > 2 else (0.0, float(np.median(y)))
    res = y - (a + b * x)
    # consistency: the fitted offset must lie inside every stamp's bound (within 1 us)
    xa = (cal[:, 1] - G0).astype(np.float64); f = a + b * xa
    viol = int(((f < lo - 1000) | (f > hi + 1000)).sum())
    return dict(G0=G0, a=a, b=b, drift_ppm=b * 1e6, residual_std_ns=float(res.std()), width_median_ns=float(np.median(w)),
                samples=int(len(cal)), used=int(keep.sum()), bound_violations=viol)

def offset(fit, G):
    return fit["a"] + fit["b"] * (np.asarray(G, dtype=np.float64) - fit["G0"])

class LocalClock:
    # host - GPU offset at GPU time g from the calibration stamps within +-win s (narrowest half by bound width),
    # linear in G (drift ~ -6.6 us/s, NTP-slewed over minutes, so no global fit). Midpoint convention: each stamp bounds
    # the offset to [A - G, C - G] (width >= ~6.7 us = launch + visibility latency); the fit of midpoints assumes the
    # two latencies are equal, a systematic of up to +-half the minimum width (reported as sys_ns).
    def __init__(self, cal, win_s=10.0):
        c = cal[np.argsort(cal[:, 1])].astype(np.int64)
        self.G = c[:, 1]; lo = c[:, 0] - c[:, 1]; hi = c[:, 2] - c[:, 1]
        self.mid = (lo + hi) / 2.0; self.w = (hi - lo).astype(np.float64); self.win = int(win_s * 1e9)
        self.sys_ns = float(np.percentile(self.w, 1) / 2)
    def __call__(self, g):
        for k in (1, 3, 10):
            i0, i1 = np.searchsorted(self.G, [g - k * self.win, g + k * self.win])
            if i1 - i0 >= 8: break
        G = self.G[i0:i1]; m = self.mid[i0:i1]; w = self.w[i0:i1]
        keep = w <= np.percentile(w, 50)
        x = (G[keep] - g).astype(np.float64); y = m[keep]
        if keep.sum() >= 3 and np.ptp(x) > 0:
            b, a = np.polyfit(x, y, 1); return float(a), float(np.std(y - (a + b * x)))
        return float(np.median(y)), float("nan")

def load_run(run):
    rd = run if os.path.isabs(run) else f"{OUT}/{run}"
    meta = json.load(open(f"{rd}/run.json"))
    pref = sorted(glob.glob(f"{rd}/resp_*_log.u64"))[0][:-len("_log.u64")]
    lg = np.fromfile(pref + "_log.u64", dtype=np.uint64).reshape(-1, len(LOG_COLS)).astype(np.int64)
    cal = np.fromfile(pref + "_cal.u64", dtype=np.uint64).reshape(-1, 3).astype(np.int64)
    cta_raw = np.fromfile(pref + "_cta.u64", dtype=np.uint64)
    cta, i = {}, 0
    while i < cta_raw.size:
        lid, g = int(cta_raw[i]), int(cta_raw[i + 1]); cta[lid] = cta_raw[i + 2: i + 2 + 2 * g].reshape(g, 2)[:, 0].astype(np.int64); i += 2 + 2 * g
    return rd, meta, lg, cal, cta

# ------------------------------------------------------------------------------------------------- step timeline + trace
STEP_INT = ["step", "host_start_ns", "host_end_ns", "g_start", "g_end", "n_reqs", "n_new", "n_prefill_reqs", "prefill_tokens", "n_decode",
            "total_tokens", "n_finished_prev", "n_preempted", "running", "waiting", "n_finished", "n_fin_stop", "n_fin_length", "hook_ns", "empty"]

def load_steps(rd):
    fs = sorted(glob.glob(f"{rd}/steps_*.csv"))
    if not fs: return None
    import csv
    rows = [r for r in csv.DictReader(open(fs[0]))]
    if not rows: return None
    A = {c: np.array([int(r[c]) for r in rows], dtype=np.int64) for c in STEP_INT}
    ok = (A["g_start"] > 0) & (A["g_end"] >= A["g_start"]) & (A["empty"] == 0)
    A = {c: v[ok] for c, v in A.items()}
    o = np.argsort(A["g_start"]); A = {c: v[o] for c, v in A.items()}
    d, p = A["n_decode"] > 0, A["n_prefill_reqs"] > 0
    A["cls"] = np.where(d & p, "mixed", np.where(d, "decode", "prefill"))
    return A

def step_at(S, t, idle_gap_ns=500_000_000):
    # step containing GPU time t, or the gap it falls in; 'engine_idle' if no step within idle_gap_ns on either side
    i = int(np.searchsorted(S["g_start"], t, side="right")) - 1
    if i >= 0 and t < S["g_end"][i]: return "step", i
    prev_end = S["g_end"][i] if i >= 0 else None; nxt = S["g_start"][i + 1] if i + 1 < S["g_start"].size else None
    if prev_end is None or nxt is None or t - prev_end > idle_gap_ns or nxt - t > idle_gap_ns: return "engine_idle", i
    return "between", i

KCLASS = [("challenge", ("crs_",)),
          ("inductor_fused", ("triton_",)),     # Inductor-fused norm / rope / silu*mul / residual add / act quant
          ("attention", ("flash", "fmha", "attn", "attention", "reshape_and_cache")),
          ("act_quant", ("scale_1x128", "quant")),
          ("gemm", ("deep_gemm", "gemm", "cutlass", "xmma", "nvjet", "matmul", "sm90_")),
          ("sampler", ("topk", "top_k", "topp", "sort", "sampl", "softmax", "argmax", "gumbel", "multinomial", "rejected", "draft")),
          ("prep_post", ("_prepare", "_compute_slot", "_post_update", "_temperature", "_apply_write", "_gather_block", "memcpy",
                         "at::native", "elementwise", "index", "fill", "copy", "arange"))]

def kclass(name):
    n = name.lower()
    for c, keys in KCLASS:
        if any(k in n for k in keys): return c
    return "other"

def load_trace(rd, S):
    # kernel events of the Kineto trace mapped onto %globaltimer: the step-stamp kernels (crs_tstamp) in the trace are
    # matched in order to the ring stamps (g_start / g_end of the steps), then a linear fit trace-ts -> GPU ns
    fs = [f for f in glob.glob(f"{rd}/trace_*.json") + glob.glob(f"{rd}/trace_*.json.gz") if not f.endswith("_info.json")]
    if not fs or S is None: return None
    js = json.load(gzip.open(fs[0], "rt") if fs[0].endswith(".gz") else open(fs[0])); ev = [e for e in js.get("traceEvents", []) if e.get("cat") == "kernel"]
    ts = np.array([float(e["ts"]) for e in ev]); du = np.array([float(e.get("dur", 0)) for e in ev]); names = [e["name"] for e in ev]
    o = np.argsort(ts); ts, du = ts[o], du[o]; names = [names[i] for i in o]
    st = np.array([t for t, n in zip(ts, names) if n.startswith("crs_tstamp")])
    stamps = np.sort(np.concatenate([S["g_start"], S["g_end"]])).astype(np.float64)
    if st.size < 10: return dict(error="too few stamp kernels in trace", n_stamp=int(st.size))
    # coarse: try every start index j in stamps; compare the first 40 trace intervals with the stamp intervals
    m = min(40, st.size - 1); dt = np.diff(st[:m + 1]) * 1e3; best = (None, 1e30)
    for j in range(0, stamps.size - m):
        e = np.abs(np.diff(stamps[j:j + m + 1]) - dt).mean()
        if e < best[1]: best = (j, e)
    j = best[0]; n = min(st.size, stamps.size - j)
    x, y = st[:n] * 1e3, stamps[j:j + n]
    b, a = np.polyfit(x - x[0], y, 1); res = y - (a + b * (x - x[0]))
    keep = np.abs(res) < 20_000
    b, a = np.polyfit(x[keep] - x[0], y[keep], 1); res = y[keep] - (a + b * (x[keep] - x[0]))
    g0 = a + b * (ts * 1e3 - x[0]); g1 = g0 + du * 1e3 * b
    return dict(g0=g0, g1=g1, names=names, cls=[kclass(nm) for nm in names], fit=dict(match_err_ns=float(best[1]), n_pairs=int(keep.sum()),
                resid_std_ns=float(res.std()), resid_max_ns=float(np.abs(res).max()), slope=float(b), kernels=len(ev),
                t_first=float(g0.min()), t_last=float(g1.max())))

def kernels_at(T, t):
    # vLLM kernels (not ours) running at GPU time t: (names, classes, remaining ns)
    i = int(np.searchsorted(T["g0"], t, side="right"))
    lo = max(0, i - 4000); out = []
    for k in range(lo, i):
        if T["g1"][k] > t and T["cls"][k] != "challenge": out.append((T["names"][k], T["cls"][k], float(T["g1"][k] - t)))
    return out

def analyze(run):
    rd, meta, lg, cal, cta = load_run(run)
    S = load_steps(rd); T = None
    fit = clock_fit(cal); lclk = LocalClock(cal); fit["local_sys_ns"] = lclk.sys_ns
    C = {c: i for i, c in enumerate(LOG_COLS)}
    resp = {(int(r[C["phase"]]), int(r[C["seq"]])): r for r in lg}
    phases = {p["phase"]: p for p in meta.get("phases", [])}
    rows = []
    for f in sorted(glob.glob(f"{rd}/phase_*_*.jsonl")):
        where = os.path.basename(f).split("_", 2)[2][:-6]
        for line in open(f):
            v = json.loads(line)
            ph = v["phase"]; r = resp.get((ph, v["seq"]))
            d = dict(phase=ph, where=where, kind="ping" if v["type"] == "P" else "challenge", B=v["B"], seq=v["seq"], ok=bool(v.get("ok")),
                     state=("busy_traced" if ph >= 21 else "busy" if ph >= 11 else "vllm_loaded_idle") if meta.get("mode") == "serve" else "gpu_idle")
            if v.get("ok") and r is not None:
                us = lambda x: x / 1e3
                d["rtt_user"] = us(v["t_recv"] - v["t_send"])
                if v.get("tx_kernel") and v.get("rx_kernel"): d["rtt_kernel"] = us(v["rx_kernel"] - v["tx_kernel"])
                d["verifier_send"] = us(v["tx_kernel"] - v["t_send"]) if v.get("tx_kernel") else None
                d["verifier_recv"] = us(v["t_recv"] - v["rx_kernel"]) if v.get("rx_kernel") else None
                rxk, rxu, l0, l1, seen, tx0, tx1 = (int(r[C[k]]) for k in ("rx_kernel", "rx_user", "launch0", "launch1", "seen", "tx0", "tx1"))
                d["responder_total"] = us(tx0 - rxk)
                d["rx_kernel_to_user"] = us(rxu - rxk)
                if d["kind"] == "challenge":
                    d["user_to_launch"] = us(l0 - rxu)
                    d["host_receive_to_launch"] = us(l0 - rxk)
                    d["launch_call"] = us(l1 - l0)
                    gb, gf, gl, gleaf, gend = (int(r[C[k]]) for k in ("g_begin", "g_first_start", "g_last_start", "g_leaf", "g_end"))
                    off, ores = lclk(gb); d["offset_fit_resid_ns"] = ores
                    d["graph_begin_to_first_cta"] = us(gf - gb)   # GPU clock only, no offset needed
                    d["launch_to_graph_begin"] = us(gb + off - l0)
                    d["launch_to_first_cta"] = us(gf + off - l0)
                    d["launch_to_last_cta"] = us(gl + off - l0)
                    d["cta_start_spread"] = us(gl - gf)
                    d["challenge_kernel"] = us(gleaf - gf)
                    d["response_hash"] = us(gend - gleaf)
                    d["gpu_total"] = us(gend - gb)
                    d["device_to_host"] = us(seen - (gend + off))
                    d["launch_begin_plus_end_seen"] = us((seen - l0) - (gend - gb))   # offset-free: launch->begin + end->seen
                    d["host_send"] = us(tx0 - seen)
                    d["sendto"] = us(tx1 - tx0)
                    d["launch_to_seen"] = us(seen - l0)
                    # arrival on the GPU clock (host RX kernel stamp - offset) and the step / gap it falls in
                    ta = rxk - off; d["t_arr_gpu"] = ta
                    d["pause_arrival_to_first_cta"] = us(gf - ta); d["pause_arrival_to_last_cta"] = us(gl - ta)
                    d["arrival_to_graph_begin"] = us(gb - ta)
                    if S is not None:
                        kind_, i = step_at(S, ta); d["step_kind"] = kind_
                        d["step_class"] = S["cls"][i] if kind_ == "step" else ("between" if kind_ == "between" else "engine_idle")
                        if kind_ == "step":
                            d["pos_in_step_us"] = us(ta - S["g_start"][i]); d["step_len_us"] = us(S["g_end"][i] - S["g_start"][i])
                            d["pos_in_step_frac"] = float((ta - S["g_start"][i]) / max(1, S["g_end"][i] - S["g_start"][i]))
                        elif kind_ == "between":
                            d["gap_us"] = us(S["g_start"][i + 1] - S["g_end"][i]); d["pos_in_gap_us"] = us(ta - S["g_end"][i])
                        if 0 <= i < S["g_start"].size:
                            for c in ("n_reqs", "n_new", "n_prefill_reqs", "prefill_tokens", "n_decode", "running", "waiting", "n_finished", "n_finished_prev"):
                                d["st_" + c] = int(S[c][i])
                            d["finished_this_step"] = int(S["n_finished"][i] > 0); d["finished_prev_step"] = int(i > 0 and S["n_finished"][i - 1] > 0)
                            d["step_index"] = int(S["step"][i])
                    lid = int(r[C["lid"]])
                    if lid in cta:
                        s = np.sort(cta[lid]); d["cta_start_p50_from_first"] = us(s[len(s) // 2] - s[0]); d["cta_start_p90_from_first"] = us(s[int(len(s) * 0.9)] - s[0])
                if where == "loopback" and v.get("tx_kernel"):
                    d["network_out"] = us(rxk - v["tx_kernel"]); d["network_back"] = us(v["rx_kernel"] - tx0) if v.get("rx_kernel") else None
                elif v.get("tx_kernel") and v.get("rx_kernel"):
                    net = (v["rx_kernel"] - v["tx_kernel"]) - (tx0 - rxk)
                    d["network_total"] = us(net); d["network_out_est"] = d["network_back_est"] = us(net / 2)
            rows.append(d)
    T = load_trace(rd, S)
    if T is not None and "g0" in T:
        for d in rows:
            if d.get("kind") != "challenge" or "t_arr_gpu" not in d: continue
            if not (T["fit"]["t_first"] <= d["t_arr_gpu"] <= T["fit"]["t_last"]): continue
            r = resp[(d["phase"], d["seq"])]
            for lab, t in (("a", d["t_arr_gpu"]), ("b", int(r[C["g_first_start"]])), ("c", int(r[C["g_last_start"]]))):
                ks = kernels_at(T, t)
                d[f"k{lab}_n"] = len(ks)
                if ks:
                    top = max(ks, key=lambda z: z[2]); d[f"k{lab}_class"] = top[1]; d[f"k{lab}_name"] = top[0][:80]
                    d[f"k{lab}_remaining_us"] = top[2] / 1e3; d[f"k{lab}_classes"] = "+".join(sorted(set(z[1] for z in ks)))
                else:
                    d[f"k{lab}_class"] = "none"
            d["traced"] = 1
    keys = ["rtt_user", "rtt_kernel", "verifier_send", "network_out", "network_out_est", "rx_kernel_to_user", "user_to_launch",
            "host_receive_to_launch", "launch_call", "launch_to_graph_begin", "graph_begin_to_first_cta", "launch_to_first_cta", "launch_to_last_cta",
            "cta_start_spread", "cta_start_p50_from_first", "cta_start_p90_from_first", "challenge_kernel", "response_hash", "gpu_total",
            "device_to_host", "launch_begin_plus_end_seen", "host_send", "sendto", "network_back", "network_back_est", "network_total", "verifier_recv",
            "responder_total", "launch_to_seen", "pause_arrival_to_first_cta", "pause_arrival_to_last_cta", "arrival_to_graph_begin",
            "pos_in_step_us", "step_len_us", "ka_remaining_us", "kb_remaining_us", "kc_remaining_us"]
    groups = {}
    for d in rows:
        groups.setdefault((d["state"], d["where"], d["kind"], d["B"]), []).append(d)
    summ = []
    for (state, where, kind, B), g in sorted(groups.items()):
        e = dict(state=state, where=where, kind=kind, B=B, n=len(g), n_ok=sum(1 for d in g if d["ok"]))
        for k in keys:
            s = stats([d.get(k) for d in g if d["ok"]])
            if s.get("n"): e[k] = s
        summ.append(e)
    # serving throughput per window (engine counters from /metrics)
    tput = []
    mpath = f"{rd}/metrics.csv"
    if os.path.exists(mpath):
        import csv
        M = [r for r in csv.DictReader(open(mpath))]
        t = np.array([float(r["t"]) for r in M])
        def col(k): return np.array([float(r[k]) if r[k] not in ("", None) else np.nan for r in M])
        gen, pro = col("vllm:generation_tokens_total"), col("vllm:prompt_tokens_total")
        run_ = col("vllm:num_requests_running"); wait_ = col("vllm:num_requests_waiting"); kv = col("vllm:kv_cache_usage_perc")
        pre = col("vllm:num_preemptions_total")
        wins = [dict(name=w["name"], t0=w["t0"], t1=w["t1"]) for w in meta.get("windows", [])]
        pk = {}
        for d in rows: pk.setdefault(d["phase"], f"{d['kind']}_B{d['B']}" if d["kind"] == "challenge" else "ping")
        wins += [dict(name=f"phase{p['phase']}_{p['where']}_{pk.get(p['phase'], '?')}", t0=p["t_start"], t1=p["t_end"])
                 for p in meta.get("phases", []) if p["phase"] >= 11]
        for w in wins:
            m = (t >= w["t0"]) & (t <= w["t1"])
            if m.sum() < 3: continue
            i0, i1 = np.nonzero(m)[0][[0, -1]]; dt = t[i1] - t[i0]
            tput.append(dict(window=w["name"], seconds=round(float(dt), 1), gen_tok_s=float((gen[i1] - gen[i0]) / dt),
                             prompt_tok_s=float((pro[i1] - pro[i0]) / dt), total_tok_s=float((gen[i1] - gen[i0] + pro[i1] - pro[i0]) / dt),
                             running_mean=float(np.nanmean(run_[m])), waiting_mean=float(np.nanmean(wait_[m])),
                             kv_usage_mean=float(np.nanmean(kv[m])), preemptions=float(pre[i1] - pre[i0]) if np.isfinite(pre[i1]) else None))
    # conditioned on the step class at arrival (and, in the traced phases, on the kernel class at arrival)
    cgroups = []
    if S is not None:
        cg = {}
        for d in rows:
            if d["kind"] == "challenge" and d["ok"] and "step_class" in d:
                cg.setdefault((d["state"], d["step_class"], d["where"], d["B"]), []).append(d)
        for (state, sc, where, B), g in sorted(cg.items()):
            e = dict(state=state, step_class=sc, where=where, B=B, n=len(g))
            for k in ("pause_arrival_to_first_cta", "pause_arrival_to_last_cta", "rtt_kernel", "challenge_kernel", "cta_start_spread",
                      "host_receive_to_launch", "pos_in_step_frac", "st_running", "st_waiting", "st_prefill_tokens", "st_n_decode"):
                s_ = stats([d.get(k) for d in g]); 
                if s_.get("n"): e[k] = s_
            e["finished_this_step_share"] = float(np.mean([d.get("finished_this_step", 0) for d in g]))
            e["finished_prev_step_share"] = float(np.mean([d.get("finished_prev_step", 0) for d in g]))
            cgroups.append(e)
    kgroups = []
    kg = {}
    for d in rows:
        if d.get("traced"): kg.setdefault((d["B"], d.get("ka_class", "none")), []).append(d)
    for (B, kc), g in sorted(kg.items()):
        e = dict(B=B, ka_class=kc, n=len(g))
        for k in ("pause_arrival_to_first_cta", "pause_arrival_to_last_cta", "ka_remaining_us", "kb_remaining_us", "kc_remaining_us", "rtt_kernel"):
            s_ = stats([d.get(k) for d in g])
            if s_.get("n"): e[k] = s_
        names = {}
        for d in g:
            if d.get("ka_name"): names[d["ka_name"]] = names.get(d["ka_name"], 0) + 1
        e["top_names"] = sorted(names.items(), key=lambda z: -z[1])[:4]
        e["kb_classes"] = {c: sum(1 for d in g if d.get("kb_class") == c) for c in set(d.get("kb_class") for d in g)}
        kgroups.append(e)
    sstats = None
    if S is not None:
        sstats = dict(n=int(S["step"].size), hook_us=stats(S["hook_ns"] / 1e3))
        for c in ("decode", "prefill", "mixed"):
            m = S["cls"] == c
            sstats[c] = dict(n=int(m.sum()), dur_us=stats((S["g_end"][m] - S["g_start"][m]) / 1e3), running=stats(S["running"][m]),
                             prefill_tokens=stats(S["prefill_tokens"][m]), n_decode=stats(S["n_decode"][m]))
        gaps = (S["g_start"][1:] - S["g_end"][:-1]) / 1e3
        sstats["gaps_us"] = stats(gaps[(gaps >= 0) & (gaps < 5e5)]); sstats["overlaps"] = int((gaps < 0).sum())
        # share of GPU time inside steps during the busy part (from the first to the last step of the load)
    fin = None
    lpath = f"{rd}/load.jsonl"
    if os.path.exists(lpath):
        L = [json.loads(l) for l in open(lpath)]; okL = [x for x in L if x.get("ok")]
        fin = dict(requests=len(L), ok=len(okL), stop=sum(x.get("finish_reason") == "stop" for x in okL),
                   length=sum(x.get("finish_reason") == "length" for x in okL), other=sum(x.get("finish_reason") not in ("stop", "length") for x in okL),
                   prompt_tokens=stats([x.get("prompt_tokens") for x in okL]), completion_tokens=stats([x.get("completion_tokens") for x in okL]),
                   max_tokens=stats([x.get("max_tokens") for x in okL]), corpus_passes=sorted(set(x.get("corpus_pass", 0) for x in L)))
    out = dict(run=run, clock_fit=fit, groups=summ, throughput=tput, n_rows=len(rows), class_groups=cgroups, kernel_groups=kgroups,
               steps=sstats, finish=fin, trace_fit=(T or {}).get("fit") if T else None)
    json.dump(out, open(f"{rd}/summary.json", "w"), indent=1)
    with open(f"{rd}/breakdown.csv", "w") as f:
        cols = ["state", "where", "kind", "B", "phase", "seq", "ok"] + keys + ["t_arr_gpu", "step_kind", "step_class", "step_index",
                "pos_in_step_frac", "gap_us", "pos_in_gap_us", "st_n_reqs", "st_n_new", "st_n_prefill_reqs", "st_prefill_tokens", "st_n_decode",
                "st_running", "st_waiting", "st_n_finished", "st_n_finished_prev", "finished_this_step", "finished_prev_step", "traced",
                "ka_n", "ka_class", "ka_classes", "ka_name", "kb_n", "kb_class", "kb_classes", "kb_name", "kc_n", "kc_class", "kc_classes", "kc_name"]
        f.write(",".join(cols) + "\n")
        for d in rows: f.write(",".join("" if d.get(c) is None else (f"{d[c]:.3f}" if isinstance(d.get(c), float) else str(d[c]).replace(",", ";")) for c in cols) + "\n")
    return out

def table(out):
    print(f"\n### {out['run']}: clock fit {out['clock_fit']}")
    for key, lab in (("rtt_kernel", "kernel socket timestamps: verifier TX (SOF_TIMESTAMPING_TX_SOFTWARE) to RX (SO_TIMESTAMPNS)"),
                     ("rtt_user", "user space: before sendto to after recvmsg; includes the verifier's 50 us poll sleep")):
        print(f"\nRTT, us, {lab}")
        print("| state | verifier | kind | B | n ok | median | p90 | p99 | max | mean |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        for e in out["groups"]:
            s = e.get(key, {})
            if s: print(f"| {e['state']} | {e['where']} | {e['kind']} | {e['B'] or '-'} | {e['n_ok']}/{e['n']} | {s['median']:.1f} | {s['p90']:.1f} | {s['p99']:.1f} | {s['max']:.1f} | {s['mean']:.1f} |")
    comps = ["network_out", "network_out_est", "host_receive_to_launch", "launch_to_graph_begin", "graph_begin_to_first_cta",
             "launch_to_first_cta", "launch_to_last_cta", "cta_start_spread", "challenge_kernel", "response_hash", "device_to_host",
             "launch_begin_plus_end_seen", "host_send", "network_back", "network_back_est"]
    print("\nmedians (p99) per component, us")
    print("| state | verifier | B | " + " | ".join(comps) + " |")
    print("|---|---|---|" + "---|" * len(comps))
    for e in out["groups"]:
        if e["kind"] != "challenge": continue
        print(f"| {e['state']} | {e['where']} | {e['B']} | " + " | ".join(
            (f"{e[c]['median']:.1f} ({e[c]['p99']:.1f})" if c in e else "-") for c in comps) + " |")
    if out["throughput"]:
        print("\n| window | s | gen tok/s | prompt tok/s | total tok/s | running | waiting | KV use | preemptions |")
        print("|---|---|---|---|---|---|---|---|---|")
        for w in out["throughput"]:
            print(f"| {w['window']} | {w['seconds']} | {w['gen_tok_s']:.0f} | {w['prompt_tok_s']:.0f} | {w['total_tok_s']:.0f} | "
                  f"{w['running_mean']:.1f} | {w['waiting_mean']:.1f} | {w['kv_usage_mean']:.3f} | {w['preemptions']} |")

def table2(out):
    f = lambda e, k, q="median": (f"{e[k][q]:.1f}" if k in e else "-")
    if out.get("finish"): print(f"\nrequests: {out['finish']}")
    if out.get("steps"):
        st = out["steps"]; print(f"\nsteps: {st['n']} stamped; hook host time median {st['hook_us'].get('median', 0):.1f} us, p99 {st['hook_us'].get('p99', 0):.1f}; "
                                 f"gaps between steps median {st['gaps_us'].get('median', float('nan')):.1f} us, overlaps {st['overlaps']}")
        print("| step class | n | duration median | p90 | running median | prefill tokens median | decode reqs median |")
        print("|---|---|---|---|---|---|---|")
        for c in ("decode", "prefill", "mixed"):
            e = st[c]
            if e["n"]: print(f"| {c} | {e['n']} | {e['dur_us']['median']:.0f} | {e['dur_us']['p90']:.0f} | {e['running']['median']:.0f} | {e['prefill_tokens']['median']:.0f} | {e['n_decode']['median']:.0f} |")
    if out.get("class_groups"):
        print("\nby step class at arrival (a = host RX stamp on the GPU clock); us: pause a -> first CTA, a -> last CTA, kernel RTT")
        print("| state | class | verifier | B | n | pause first median | p90 | p99 | max | pause last median | p99 | RTT median | p90 | p99 | max | mean | running med | finished this/prev step |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for e in out["class_groups"]:
            print(f"| {e['state']} | {e['step_class']} | {e['where']} | {e['B']} | {e['n']} | {f(e, 'pause_arrival_to_first_cta')} | {f(e, 'pause_arrival_to_first_cta', 'p90')} | "
                  f"{f(e, 'pause_arrival_to_first_cta', 'p99')} | {f(e, 'pause_arrival_to_first_cta', 'max')} | {f(e, 'pause_arrival_to_last_cta')} | "
                  f"{f(e, 'pause_arrival_to_last_cta', 'p99')} | {f(e, 'rtt_kernel')} | {f(e, 'rtt_kernel', 'p90')} | {f(e, 'rtt_kernel', 'p99')} | "
                  f"{f(e, 'rtt_kernel', 'max')} | {f(e, 'rtt_kernel', 'mean')} | {f(e, 'st_running')} | {e['finished_this_step_share']:.2f}/{e['finished_prev_step_share']:.2f} |")
    if out.get("kernel_groups"):
        print(f"\ntraced challenges by the vLLM kernel class at arrival (longest-remaining kernel at a); trace fit {out.get('trace_fit')}")
        print("| B | kernel class at a | n | remaining at a median | p90 | max | pause first median | p90 | max | pause last median | remaining at first CTA median | at last CTA median | top kernels |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for e in out["kernel_groups"]:
            print(f"| {e['B']} | {e['ka_class']} | {e['n']} | {f(e, 'ka_remaining_us')} | {f(e, 'ka_remaining_us', 'p90')} | {f(e, 'ka_remaining_us', 'max')} | "
                  f"{f(e, 'pause_arrival_to_first_cta')} | {f(e, 'pause_arrival_to_first_cta', 'p90')} | {f(e, 'pause_arrival_to_first_cta', 'max')} | "
                  f"{f(e, 'pause_arrival_to_last_cta')} | {f(e, 'kb_remaining_us')} | {f(e, 'kc_remaining_us')} | {'; '.join(f'{n} x{c}' for n, c in e['top_names'])} |")

if __name__ == "__main__":
    for r in sys.argv[1:]:
        o = analyze(r); table(o); table2(o)

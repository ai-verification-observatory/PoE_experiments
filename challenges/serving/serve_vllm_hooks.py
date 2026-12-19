# serve_vllm_hooks (cr_serve_vllm in the private tree): vLLM general plugin (entry point
# `serve_challenge = serve_vllm_hooks:register`, registered by the dist-info that
# serve_challenge.plugin_site() writes under build/serve/plugin_site and puts on PYTHONPATH; nothing is installed in the
# venv). Only when CRS_RESPONDER=1:
# - wraps Worker.compile_or_warm_up_model so that, after vLLM's warm-up and CUDA-graph capture in the engine-core
#   process, serve_challenge.start_in_engine() allocates the challenge region, builds the challenge graphs on a
#   highest-priority stream and starts the native responder thread in that process (same GPU context);
# - step timeline (unless CRS_STEPS=0), active once the responder is up: Worker.execute_model launches a 1-thread stamp
#   kernel (crs_tstamp: %globaltimer into a mapped pinned ring slot, no copy, no sync) on vLLM's current stream before
#   the step, Worker.sample_tokens (or execute_model when it returns the output itself) one after it; the step's
#   composition comes from the SchedulerOutput, running / waiting counts from Scheduler.schedule, and the requests
#   finished by the step from Scheduler.update_from_output. A Python thread (no CUDA calls: it only reads the mapped
#   ring) appends finished rows to CRS_RUN_DIR/steps_<pid>.csv every second;
# - kernel trace (unless HK_SANITIZE=1): CRS_RUN_DIR/trace_ctl containing "start" or "stop" (polled by that thread)
#   starts / stops torch.profiler (Kineto + CUPTI, CUDA activity only) at the next step boundary in the engine thread;
#   on stop the trace is exported to trace_<pid>.json and trace_<pid>_info.json is written.
import os, time, threading, json

STEP_COLS = ["step", "host_start_ns", "host_end_ns", "g_start", "g_end", "n_reqs", "n_new", "n_prefill_reqs", "prefill_tokens",
             "n_decode", "total_tokens", "n_finished_prev", "n_preempted", "running", "waiting", "n_finished", "n_fin_stop",
             "n_fin_length", "hook_ns", "empty"]
RING_N = 1 << 22

class _Steps:
    def __init__(self, rd, ext):
        import numpy as np, ctypes
        self.rd, self.ext, self.pid = rd, ext, os.getpid()
        ptr, n = ext.crs_ring_init(RING_N)
        self.ring = np.ctypeslib.as_array((ctypes.c_uint64 * n).from_address(ptr))
        self.n = n; self.k = 0; self.pending = None; self.rows = {}; self.fin = {}; self.lock = threading.Lock()
        self.f = open(f"{rd}/steps_{self.pid}.csv", "w"); self.f.write(",".join(STEP_COLS) + "\n"); self.f.flush()
        self.trace_req = []; self.prof = None; self.trace_info = None
        self.sanitize = os.environ.get("HK_SANITIZE") == "1"
        threading.Thread(target=self._flush_loop, name="crs-steps", daemon=True).start()

    def stream(self):
        import torch
        return torch.cuda.current_stream().cuda_stream

    def begin(self, so):
        t0 = time.perf_counter_ns()
        if self.trace_req: self._trace_act()
        k = self.k; self.k += 1; slot = (2 * k) % self.n
        self.ring[slot] = 0; self.ring[(slot + 1) % self.n] = 0
        self.ext.crs_ring_stamp(self.stream(), slot)
        nst = so.num_scheduled_tokens or {}
        n_new = len(so.scheduled_new_reqs); pre_tok = sum(nst.get(r.req_id, 0) for r in so.scheduled_new_reqs)
        n_pre = n_new; n_dec = 0
        for rid in so.scheduled_cached_reqs.req_ids:
            t = nst.get(rid, 0)
            if t == 1: n_dec += 1                 # one scheduled token = decode (no speculative decoding here)
            elif t > 1: n_pre += 1; pre_tok += t  # chunked-prefill continuation or a resumed request's recompute
        rw = getattr(so, "_crs_rw", (-1, -1))
        row = dict(step=k, host_start_ns=time.time_ns(), host_end_ns=0, g_start=0, g_end=0, n_reqs=len(nst), n_new=n_new,
                   n_prefill_reqs=n_pre, prefill_tokens=pre_tok, n_decode=n_dec, total_tokens=so.total_num_scheduled_tokens,
                   n_finished_prev=len(so.finished_req_ids or ()), n_preempted=len(so.preempted_req_ids or ()),
                   running=rw[0], waiting=rw[1], n_finished=-1, n_fin_stop=-1, n_fin_length=-1, hook_ns=0,
                   empty=int(so.total_num_scheduled_tokens == 0), _slot=slot, _t=time.time())
        so._crs_step = k
        with self.lock: self.rows[k] = row
        self.pending = k
        row["hook_ns"] = time.perf_counter_ns() - t0

    def end(self):
        k = self.pending
        if k is None: return
        t0 = time.perf_counter_ns(); self.pending = None
        row = self.rows.get(k)
        if row is None: return
        self.ext.crs_ring_stamp(self.stream(), (row["_slot"] + 1) % self.n)
        row["host_end_ns"] = time.time_ns(); row["hook_ns"] += time.perf_counter_ns() - t0

    def finished(self, so, outs):
        k = getattr(so, "_crs_step", None)
        if k is None: return
        n = ns = nl = 0
        try:
            for eco in (outs or {}).values():
                for o in eco.outputs:
                    fr = getattr(o, "finish_reason", None)
                    if fr is not None:
                        n += 1; s = str(fr).lower()
                        if "stop" in s: ns += 1
                        elif "length" in s: nl += 1
        except Exception:
            n = ns = nl = -2
        self.fin[k] = (n, ns, nl)

    # ---- trace control (engine thread, at a step boundary)
    def _trace_act(self):
        req = self.trace_req.pop(0)
        try:
            if req == "start" and self.prof is None and not self.sanitize:
                import torch
                from torch.profiler import profile, ProfilerActivity
                t0 = time.time_ns()
                self.prof = profile(activities=[ProfilerActivity.CUDA], record_shapes=False, with_stack=False, profile_memory=False)
                self.prof.start()
                self.trace_info = dict(pid=self.pid, start_req_ns=t0, started_ns=time.time_ns(), step_start=self.k)
                print(f"serve_challenge trace started at step {self.k} ({(time.time_ns() - t0) / 1e6:.0f} ms)", flush=True)
            elif req == "stop" and self.prof is not None:
                t0 = time.time_ns(); self.prof.stop(); t1 = time.time_ns()
                path = f"{self.rd}/trace_{self.pid}.json"
                self.prof.export_chrome_trace(path); t2 = time.time_ns()
                self.trace_info.update(stop_req_ns=t0, stopped_ns=t1, exported_ns=t2, step_stop=self.k, path=path,
                                       stop_ms=(t1 - t0) / 1e6, export_s=(t2 - t1) / 1e9, bytes=os.path.getsize(path))
                self.prof = None
                self._info(self.trace_info)
                print(f"serve_challenge trace stopped at step {self.k}, export {(t2 - t1) / 1e9:.1f} s", flush=True)
            elif req == "start" and self.sanitize:
                self._info(dict(pid=self.pid, skipped="HK_SANITIZE=1: no CUPTI trace under compute-sanitizer"))
        except Exception as e:
            self.prof = None
            self._info(dict(pid=self.pid, error=repr(e)))
            print(f"serve_challenge trace FAILED: {e!r}", flush=True)

    def _info(self, d):
        p = f"{self.rd}/trace_{self.pid}_info.json"
        json.dump(d, open(p + ".tmp", "w"), indent=1); os.replace(p + ".tmp", p)

    # ---- writer thread (no CUDA calls)
    def _flush_loop(self):
        ctl = f"{self.rd}/trace_ctl"; last_ctl = None
        while True:
            time.sleep(0.5)
            try:
                if os.path.exists(ctl):
                    c = open(ctl).read().strip()
                    if c != last_ctl and c in ("start", "stop"): self.trace_req.append(c); last_ctl = c
                self._flush()
            except Exception as e:
                print(f"serve_challenge steps writer: {e!r}", flush=True)

    def _flush(self, final=False):
        now = time.time(); out = []
        with self.lock:
            for k in sorted(self.rows):
                r = self.rows[k]; s = r["_slot"]
                g0, g1 = int(self.ring[s]), int(self.ring[(s + 1) % self.n])
                done = (g0 and g1 and r["host_end_ns"] and k in self.fin) or (r["empty"] and g0) or now - r["_t"] > 30 or final
                if not done: continue
                r["g_start"], r["g_end"] = g0, g1
                if k in self.fin: r["n_finished"], r["n_fin_stop"], r["n_fin_length"] = self.fin.pop(k)
                out.append(r); del self.rows[k]
        if out:
            self.f.write("".join(",".join(str(r[c]) for c in STEP_COLS) + "\n" for r in out)); self.f.flush()

STATE = None

def activate(rd, ext):
    global STATE
    if os.environ.get("CRS_STEPS", "1") == "1" and STATE is None:
        STATE = _Steps(rd, ext)

def register():
    if os.environ.get("CRS_RESPONDER") != "1":
        return
    try:
        from vllm.v1.worker import gpu_worker
        from vllm.v1.core.sched import scheduler as sched_mod
    except Exception:
        return
    W = gpu_worker.Worker
    if getattr(W, "_crs_patched", False):
        return
    orig = W.compile_or_warm_up_model

    def compile_or_warm_up_model(self, *a, **k):
        r = orig(self, *a, **k)
        import serve_challenge
        serve_challenge.start_in_engine(self)
        return r

    W.compile_or_warm_up_model = compile_or_warm_up_model
    W._crs_patched = True
    if os.environ.get("CRS_STEPS", "1") != "1":
        return
    o_exec, o_samp = W.execute_model, W.sample_tokens

    def _safe(fn, *a):
        # a failure in the timeline must not break serving: report it and switch the timeline off
        global STATE
        try: fn(*a)
        except Exception as e:
            print(f"serve_challenge step timeline FAILED, switched off: {e!r}", flush=True); STATE = None

    def execute_model(self, scheduler_output, *a, **k):
        st = STATE
        if st is not None: _safe(st.begin, scheduler_output)
        out = o_exec(self, scheduler_output, *a, **k)
        if st is not None and out is not None: _safe(st.end)
        return out

    def sample_tokens(self, *a, **k):
        out = o_samp(self, *a, **k)
        st = STATE
        if st is not None: _safe(st.end)
        return out

    W.execute_model, W.sample_tokens = execute_model, sample_tokens
    S = sched_mod.Scheduler
    o_sched, o_upd = S.schedule, S.update_from_output

    def schedule(self, *a, **k):
        so = o_sched(self, *a, **k)
        if STATE is not None:
            try: so._crs_rw = (len(self.running), len(self.waiting))
            except Exception: pass
        return so

    def update_from_output(self, scheduler_output, model_runner_output, *a, **k):
        outs = o_upd(self, scheduler_output, model_runner_output, *a, **k)
        st = STATE
        if st is not None:
            try: st.finished(scheduler_output, outs)
            except Exception: pass
        return outs

    S.schedule, S.update_from_output = schedule, update_from_output

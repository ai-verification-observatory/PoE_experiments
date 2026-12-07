# pause_bench (serving study; cr_pause in the result rows): microbenchmarks of the lowest-latency ways to pause ongoing
# LLM inference on an H100 and launch the memory challenge (README.md; results in results/pause/). The question: "Pause
# immediately. Do not wait for even one step or layer boundary to finish. Find the lowest-latency ways to pause ongoing
# inference and immediately launch a new kernel."
#
# The challenge is the lane chain's frozen mode 15 `nomix_ii` (source 5f6bbcf5343c; the kernels are included from
# memory_challenges/lane_chain/lane_chain_kernels.cuh, whose sha256 is recorded in every row; the measured runs compiled
# the byte-identical copy cr_pause_chain.cuh, sha256 2cf70aab...): 4224 lanes = 528 CTAs x 256 threads, 4 CTAs/SM,
# S = 600, B = 8 or 16. Wrappers (pause_kernels.cuh) stamp %globaltimer + %smid at every CTA's start and end.
# Pause latency = %globaltimer at a challenge CTA's start - the trigger's host CLOCK_MONOTONIC time mapped to
# %globaltimer (host <-> GPU ping-pong calibration, offset from the lowest-RTT pings).
# Mechanisms (Pauser.mech):
#   plain    same context, highest-priority stream, three kernel launches at the trigger (main, leaf, tree)
#   graph    same, one pre-instantiated CUDA graph launch at the trigger (nonce read from host-mapped memory once,
#            by the first CTA, and broadcast through device memory; revision 2)
#   armspin  pre-armed: a one-thread kernel on the high-priority stream spins (nanosleep) on a host-mapped go word,
#            the challenge and hash kernels are queued behind it (Amodo's "pre-armed chain"); trigger = two host stores
#   armwait  pre-armed: cuStreamWaitValue32 on the host-mapped go word (no SM occupied while armed), challenge behind it
#   (+ cooperative pause: the synthetic persistent GEMM polls a device-memory pause flag at tile boundaries (set in
#    stream order before the challenge by cuStreamWriteValue32, or by the armed spin kernel; cleared by the
#    challenge's last CTA) and exits; oversubscribed CTAs resume the remaining tiles; two-process and green-context
#    cells: see below)
# From the repository root (PYTHONPATH=.), in the main venv (torch 2.14.1+cu130); the vLLM legs run under <POE_VLLM_VENV>:
#   python memory_challenges/serving/pause_bench.py check   bring-up (run it first, optionally under compute-sanitizer with
#                                                     HK_SANITIZE=1): the vLLM leg (pause_vllm.py check), then the frozen
#                                                     challenge through every mechanism, bit-identical to the lane
#                                                     chain's job 9121 records; calibration, markers, persistent GEMM
#                                                     (both modes), every workload once, a cooperative pause, a
#                                                     two-process trigger
#   python memory_challenges/serving/pause_bench.py bench [--n N] [--mechs ..] [--wl ..] [--B 8]   in-process cells
#   python memory_challenges/serving/pause_bench.py coop [--n N]   cooperative persistent GEMM (mechanism 4)
#   python memory_challenges/serving/pause_bench.py twoproc [--n N] [--mechs ..] [--wl ..]   separate process (mechanism 2)
#   python memory_challenges/serving/pause_bench.py green [--n N]  SM partition with green contexts (mechanism 5)
#   <POE_VLLM_VENV>/bin/python memory_challenges/serving/pause_bench.py dg   the interruptible-DeepGEMM suite
#                                                     (deepgemm_interruptible.py; also `check --suite dg`)
# API for a serving process: ServePauser (bottom of this file).
import os, sys, json, time, hashlib, glob, math, argparse, gc
HERE = os.path.dirname(os.path.abspath(__file__))
LANE = os.path.join(os.path.dirname(HERE), "lane_chain")        # lane_chain.py, lane_chain_kernels.cuh, its results
sys.path.insert(0, HERE)
sys.path.insert(1, LANE)
sys.path.insert(2, os.path.join(os.path.dirname(HERE), "read_physics"))   # core_b3
import numpy as np
import torch

BUILD = f"{HERE}/build/pause"
OUT = f"{HERE}/results/pause"
JOB = os.environ.get("SLURM_JOB_ID", "local")
# the vLLM 0.34.0 venv's python (placeholder POE_VLLM_VENV, README.md): runs the vLLM leg of `check`; unset = no vLLM leg
VLLM_PY = os.path.join(os.environ["POE_VLLM_VENV"], "bin", "python") if os.environ.get("POE_VLLM_VENV") else ""
CARVEOUT = None                 # shared-memory carveout preference set by --carveout (revision 4e), None = default
FROZEN_SHA = "2cf70aabfb8d1a3bf2a8b0be491a15a25c57a74684109467320e7ed0684e0ea2"   # cr_chain_kernels.cuh, 5f6bbcf5343c
PUBLIC_SHA = "57051d333780132fb2a80ad05a80181d6b777e237c47266f71b136a61f58ef23"   # the same file as published: comment line 1 changed
CHAIN_KERNELS = os.path.join(LANE, "lane_chain_kernels.cuh")    # the frozen challenge kernels (lane chain study)
BLK = 128
MiB, GiB = 2 ** 20, 2 ** 30
M64 = (1 << 64) - 1
MECHS = {"plain": 0, "graph": 1, "armspin": 2, "armwait": 3}
WLS = ["idle", "fp8_decode", "fp8_prefill", "attn_decode", "attn_prefill", "pgemm"]
H, IM, QKV, OIN = 5120, 25600, 10240, 8192      # Qwen3-32B: hidden, intermediate, q+k+v out, o_proj in
# the sanitizer pass runs torch uncached (PYTORCH_NO_CUDA_MEMORY_CACHING=1), whose allocator is not capture-safe: there
# the workloads run their steps eagerly (same kernels, same markers) instead of as CUDA graphs
GRAPHS = os.environ.get("HK_SANITIZE") != "1"

def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)

FUNCS = ["pz_create", "pz_set", "pz_arm", "pz_trigger", "pz_wait", "pz_resp", "pz_disarm", "pz_sync", "pz_stream",
         "pz_ctl_dev", "pz_pause_flag_dev", "pz_err", "pz_clear_err", "pz_calibrate", "gtres", "mark", "chal_info",
         "pgemm", "pgemm_info", "dev_attrs", "set_carveout", "dg_extract", "dg_name", "dg_load_patched", "dg_launch",
         "dg_retarget", "dg_blob_cmp", "dg_free", "dg_launch_v"]
CPP_DECL = r"""
#include <vector>
#include <cstdint>
int64_t pz_create(int64_t B, int64_t mech, int64_t base, int64_t nblk, int64_t lanes, int64_t out, int64_t dig,
                  int64_t err, int64_t trbuf, int64_t cvs, int64_t resp, int64_t keyout, int64_t ts, int64_t cnt,
                  int64_t tend, int64_t stream, int64_t arm_timeout_ms);
void pz_set(int64_t h, int64_t signal_pause, int64_t arm_sleep_ns);
int64_t pz_arm(int64_t h);
std::vector<int64_t> pz_trigger(int64_t h, int64_t nonce);
std::vector<int64_t> pz_wait(int64_t h, int64_t timeout_ms);
std::vector<int64_t> pz_resp(int64_t h);
void pz_disarm(int64_t h);
void pz_sync(int64_t h);
int64_t pz_stream(int64_t h);
int64_t pz_ctl_dev(int64_t h);
int64_t pz_pause_flag_dev(int64_t h);
int64_t pz_err(int64_t h);
void pz_clear_err(int64_t h);
std::vector<int64_t> pz_calibrate(int64_t h, int64_t n, int64_t gts);
void gtres(int64_t out, int64_t n);
void mark(int64_t buf, int64_t ctr, int64_t cap, int64_t tag);
std::vector<int64_t> chal_info(int64_t B);
void pgemm(int64_t A, int64_t W, int64_t C, int64_t M, int64_t N, int64_t K, int64_t tile_ctr, int64_t coop,
           int64_t cnt, int64_t tmain, int64_t chal_grid, int64_t leaf_ctas, int64_t stats, int64_t grid,
           int64_t reserve, int64_t wait_timeout_us);
std::vector<int64_t> pgemm_info();
std::vector<int64_t> dev_attrs();
std::vector<int64_t> set_carveout(int64_t pct);
std::vector<int64_t> dg_extract(int64_t graph);
std::string dg_name(int64_t h);
std::vector<int64_t> dg_load_patched(int64_t h, std::string cubin);
void dg_launch(int64_t h, int64_t which, int64_t grid, int64_t ctl, int64_t stats, int64_t hits, int64_t cnt,
               int64_t chal_grid, int64_t reserve, int64_t timeout_ns, int64_t pdl, int64_t stream);
int64_t dg_retarget(int64_t h, int64_t a, int64_t sfa, int64_t b, int64_t sfb, int64_t dd, int64_t m);
int64_t dg_blob_cmp(int64_t h1, int64_t h2);
void dg_free(int64_t h);
void dg_launch_v(int64_t h, int64_t a, int64_t sfa, int64_t b, int64_t sfb, int64_t dd, int64_t m, int64_t grid,
                 int64_t ctl, int64_t cnt, int64_t chal_grid, int64_t reserve, int64_t timeout_ns, int64_t stream);
"""
CUDA_SRC = '#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n#include "pause_kernels.cuh"\n'

def sha256f(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()

def check_frozen():
    # the measured runs compiled a byte-identical copy of the frozen kernels (sha256 FROZEN_SHA); the public lane chain
    # file may differ in comments: its hash is recorded (module_hash covers it), and `check` compares every
    # mechanism's records with job 9121's bit for bit
    a = sha256f(CHAIN_KERNELS)
    if a not in (FROZEN_SHA, PUBLIC_SHA):
        log(f"note: {CHAIN_KERNELS} sha256 {a[:12]} differs from the measured copy {FROZEN_SHA[:12]} (comments?)")
    return a

def source_tag():
    h = hashlib.sha1((CPP_DECL + CUDA_SRC + open(f"{HERE}/pause_kernels.cuh").read()
                      + open(CHAIN_KERNELS).read() + torch.__version__).encode())
    return h.hexdigest()[:10]

_ext = None
def ext():
    global _ext
    if _ext is None:
        check_frozen()
        from torch.utils.cpp_extension import load_inline
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
        tag = source_tag(); bdir = f"{BUILD}/{tag}"; os.makedirs(bdir, exist_ok=True)
        t0 = time.time()
        _ext = load_inline(name=f"pause_bench_ext_{tag}", cpp_sources=CPP_DECL, cuda_sources=CUDA_SRC, functions=FUNCS,
                           extra_cuda_cflags=["-O3", "-std=c++20", f"-I{HERE}", f"-I{LANE}"], extra_include_paths=[HERE, LANE],
                           build_directory=bdir, verbose=False)
        log(f"extension {tag} ready ({time.time() - t0:.0f} s)")
    return _ext

MODULE_FILES = [os.path.join(HERE, "pause_bench.py"), CHAIN_KERNELS] + [os.path.join(HERE, f) for f in (
    "deepgemm_interruptible.py", "deepgemm_interruptible_1d2d.cuh", "deepgemm_interruptible_sched.cuh", "pause_kernels.cuh")]

def module_hash():
    # sha256 over the module's files in this order (the private module's order: cr_pause.py, cr_pause_chain.cuh,
    # cr_pause_dg.py, cr_pause_dg_1d2d.cuh, cr_pause_dg_sched.cuh, cr_pause_kernels.cuh), recorded in every row; the
    # published rows hold the hashes of the private files (882ce460e75a, d5cbd5caec69; README.md lists the differences)
    hs = hashlib.sha256()
    for f in MODULE_FILES:
        with open(f, "rb") as fh: hs.update(fh.read())
    return hs.hexdigest()

def gpu_info():
    import subprocess
    p = torch.cuda.get_device_properties(0)
    q = "name,pci.bus_id,memory.used,power.draw,clocks.sm,driver_version,compute_mode"
    try: smi = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    except Exception as e: smi = f"nvidia-smi failed: {e}"
    return dict(torch_name=p.name, sms=p.multi_processor_count, uuid=str(p.uuid), nvidia_smi=smi, torch=torch.__version__,
                cuda=torch.version.cuda, cuda_visible=os.environ.get("CUDA_VISIBLE_DEVICES"))

def filler(nbytes, seed=20261204):
    # the lane chain's finite-E4M3 filler (same seed, same bytes: lane_chain.filler with e4m3=True), so that responses on
    # the 48,000 MiB region equal the lane chain's job 9121 records
    import lane_chain
    return lane_chain.filler(nbytes, seed=seed, e4m3=True)

# ------------------------------------------------------------------------------------------------------- Pauser
class Pauser:
    """One challenge launcher (frozen nomix_ii, S = 600) bound to a region and a mechanism (plain, graph, armspin,
    armwait), with its own highest-priority stream (or a given stream), device buffers and a host-mapped control block."""
    def __init__(self, region, B=8, mech="plain", lanes=None, stream=None, arm_timeout_ms=600_000, arm_sleep_ns=200,
                 signal_pause=False):
        assert region.is_cuda and region.dtype == torch.uint8 and region.dim() == 1 and region.is_contiguous()
        assert region.numel() % BLK == 0 and region.data_ptr() % BLK == 0
        nblk = region.numel() // BLK
        assert 1 <= nblk < 2 ** 32 and B in (8, 16) and mech in MECHS
        nsm = torch.cuda.get_device_properties(0).multi_processor_count
        lanes = lanes or 32 * nsm
        assert lanes % 8 == 0 and 8 <= lanes < 2 ** 26
        dev = region.device
        self.region, self.B, self.mech, self.lanes, self.grid, self.nsm = region, B, mech, lanes, lanes // 8, nsm
        self.out = torch.zeros(lanes, dtype=torch.int64, device=dev)
        self.dig = torch.zeros(lanes * 2, dtype=torch.int64, device=dev)          # lane records [D, x_S], 16 B per lane
        self.L = lanes * 16; self.nchunks = -(-self.L // 1024)
        assert 2 <= self.nchunks <= 1024
        self.err = torch.zeros(4, dtype=torch.int32, device=dev)
        self.tr = torch.zeros(1, dtype=torch.int32, device=dev)
        self.cvs = torch.zeros(self.nchunks * 8, dtype=torch.int32, device=dev)
        self.resp = torch.zeros(8, dtype=torch.int32, device=dev)
        self.key = torch.zeros(2, dtype=torch.int64, device=dev)            # [0] key, [1] main-kernel end stamp
        self.ts = torch.zeros(self.grid * 4, dtype=torch.int64, device=dev)
        self.cnt = torch.zeros(16, dtype=torch.int32, device=dev)
        self.tend = torch.zeros(1, dtype=torch.int64, device=dev)
        self.gts = torch.zeros(20000, dtype=torch.int64, device=dev)
        torch.cuda.synchronize()
        e = ext()
        self.h = e.pz_create(B, MECHS[mech], region.data_ptr(), nblk, lanes, self.out.data_ptr(), self.dig.data_ptr(),
                             self.err.data_ptr(), self.tr.data_ptr(), self.cvs.data_ptr(), self.resp.data_ptr(),
                             self.key.data_ptr(), self.ts.data_ptr(), self.cnt.data_ptr(), self.tend.data_ptr(),
                             int(stream or 0), int(arm_timeout_ms))
        e.pz_set(self.h, int(signal_pause), int(arm_sleep_ns))
        # copies of the stamps go through their own high-priority stream (a copy engine, no SM): never queued behind
        # the armed launch or behind inference work on the caller's current stream
        self.cstream = torch.cuda.Stream(priority=-5)
        self.armed = False
        self.offset_ns = None; self.offset_t_host = None

    def arm(self):
        if self.mech in ("armspin", "armwait") and not self.armed:
            ext().pz_arm(self.h); self.armed = True

    def trigger(self, nonce):
        t0, t1, seq = ext().pz_trigger(self.h, int(nonce))
        self.armed = False
        return t0, t1, seq

    def wait(self, timeout_ms=5000):
        return ext().pz_wait(self.h, int(timeout_ms))

    def disarm(self):
        ext().pz_disarm(self.h); self.armed = False

    def sync(self): ext().pz_sync(self.h)

    def resp_hex(self):
        import core_b3
        r = ext().pz_resp(self.h)
        return core_b3.words_hex(np.array(r[:8], dtype=np.int64).astype(np.uint32)), int(r[8]), int(r[9])

    def records(self):
        return self.dig.cpu().numpy().view(np.uint64).reshape(self.lanes, 2).copy()

    def outputs(self):
        return self.out.cpu().numpy().view(np.uint64).copy()

    def stamps(self):
        # call after wait() returned (the response is published after the stamps were written)
        with torch.cuda.stream(self.cstream):
            ts = self.ts.to("cpu"); te = self.tend.to("cpu")
        return ts.numpy().reshape(self.grid, 4).copy(), int(te.item())

    def stream_ptr(self): return ext().pz_stream(self.h)

    def calibrate(self, n=2000):
        # host <-> %globaltimer ping-pong with the GPU idle; offset = g - (t0 + t1) / 2 over the 10% lowest-RTT pings
        r = np.array(ext().pz_calibrate(self.h, n, self.gts.data_ptr()), dtype=np.int64).reshape(n, 3)
        g = self.gts[:n].cpu().numpy()
        ok = r[:, 0] > 0
        if ok.sum() < 10: raise RuntimeError(f"calibration failed ({ok.sum()} of {n} pings, err {ext().pz_err(self.h)})")
        t0, t1, g = r[ok, 0], r[ok, 1], g[ok]
        rtt = t1 - t0; off = g - (t0 + t1) // 2
        k = max(5, rtt.size // 10); sel = np.argsort(rtt)[:k]
        # one-way host-store -> GPU-sees estimate: g - t0 - offset (midpoint convention puts it at rtt/2)
        # revision 3: median in int64 (float64 rounded the ~1.8e18 ns offset to 256-512 ns); time stamp = mean host
        # time of the selected pings (the offset drifts by 1-7 ppm, so trials interpolate between calibrations)
        o0 = int(off[sel].min())
        self.offset_ns = o0 + int(round(float(np.median(off[sel] - o0))))
        self.offset_t_host = int(t0[sel].min() + int(np.mean(t0[sel] - t0[sel].min())))
        return dict(offset_ns=self.offset_ns, n=int(ok.sum()), rtt_min_ns=int(rtt.min()), rtt_med_ns=int(np.median(rtt)),
                    rtt_p99_ns=int(np.percentile(rtt, 99)), off_spread_sel_ns=int(off[sel].max() - off[sel].min()),
                    t_host=self.offset_t_host)

def gt_resolution():
    buf = torch.zeros(4096, dtype=torch.int64, device="cuda")
    ext().gtres(buf.data_ptr(), 4096); torch.cuda.synchronize()
    v = buf.cpu().numpy(); d = np.diff(v); nz = d[d > 0]
    return dict(min_step_ns=int(nz.min()) if nz.size else None, median_step_ns=float(np.median(nz)) if nz.size else None,
                distinct=int(np.unique(v).size), reads=4096, span_ns=int(v[-1] - v[0]))

def analyse(ts, tend, t_trig_gpu):
    # per CTA: start, end, smid, seq; per SM: first and last CTA start relative to the trigger (ns)
    st = ts[:, 0].astype(np.int64); en = ts[:, 1].astype(np.int64); sm = ts[:, 2].astype(np.int64)
    rel = st - t_trig_gpu
    sms = np.unique(sm)
    first = np.array([rel[sm == s].min() for s in sms]); last = np.array([rel[sm == s].max() for s in sms])
    cps = np.array([(sm == s).sum() for s in sms])
    return dict(first_sm_us=first.min() / 1e3, med_sm_us=float(np.median(first)) / 1e3, last_sm_us=first.max() / 1e3,
                all_ctas_us=rel.max() / 1e3, last_sm_full_us=last.max() / 1e3, n_sms=int(sms.size),
                max_ctas_per_sm=int(cps.max()), main_us=(en.max() - st.min()) / 1e3, total_us=(tend - st.min()) / 1e3,
                trig_to_done_us=(tend - t_trig_gpu) / 1e3, first_start_gpu=int(st.min()), end_gpu=int(tend))

OP_MARKED = ("fp8_prefill", "attn_prefill", "pgemm", "pgemm_coop")

def phase_fields(m, tg):
    """position of GPU time tg in a workload's marker record m (rows: %globaltimer, tag): the step (tags 1 / 2) and,
    for op-marked kinds, the operation running (op k ends at its tag-16+k marker, starts at the previous one)."""
    st = m[m[:, 1] == 1, 0]; en = m[m[:, 1] == 2, 0]; k = min(st.size, en.size); st, en = st[:k], en[:k]
    i = int(np.searchsorted(st, tg, side="right")) - 1
    if i < 0 or tg > en[i]:
        return dict(in_step=False, step_idx=None, gap_to_next_step_us=float((st[i + 1] - tg) / 1e3) if i + 1 < k else None)
    d = dict(in_step=True, step_idx=i, step_us=float((en[i] - st[i]) / 1e3), t_into_step_us=float((tg - st[i]) / 1e3),
             frac_step=float((tg - st[i]) / max(1, en[i] - st[i])))
    sel = (m[:, 1] >= 16) & (m[:, 0] >= st[i]) & (m[:, 0] <= en[i])
    ends = m[sel, 0]; tags = m[sel, 1]
    if ends.size:
        o = np.argsort(ends, kind="stable"); ends, tags = ends[o], tags[o]
        j = int(np.searchsorted(ends, tg, side="left"))
        if j < ends.size:
            o0 = st[i] if j == 0 else ends[j - 1]
            d.update(op_idx=int(tags[j] - 16), op_us=float((ends[j] - o0) / 1e3), t_into_op_us=float((tg - o0) / 1e3),
                     op_remaining_us=float((ends[j] - tg) / 1e3), frac_op=float((tg - o0) / max(1, ends[j] - o0)))
    return d

# ----------------------------------------------------------------------------------------------------- workloads
class Workload:
    """One 'step' of synthetic inference at Qwen3-32B shapes, captured as a CUDA graph on a low-priority stream, with
    %globaltimer markers at the step's start (tag 1) and end (tag 2), and for the kinds with long kernels
    (OP_MARKED) after every operation (tag 16 + op index: one GEMM / attention call / persistent-GEMM launch), so that
    each trigger's position within the step and the running kernel can be named."""
    def __init__(self, kind, coop_pz=None, layers=None, pg_K=5120, mark_cap=1 << 16):
        assert kind in WLS[1:] + ["pgemm_coop"]
        self.kind = kind; dev = "cuda"; e = ext(); self.op_marks = kind in OP_MARKED
        def opmark(k):
            if self.op_marks: e.mark(self.mbuf.data_ptr(), self.mctr.data_ptr(), self.mcap, 16 + k)
        self.stream = torch.cuda.Stream(priority=0)
        self.mbuf = torch.zeros(2 * mark_cap, dtype=torch.int64, device=dev)
        self.mctr = torch.zeros(1, dtype=torch.int32, device=dev); self.mcap = mark_cap
        g = torch.Generator(device=dev).manual_seed(4321)
        self.outs = []; self.info = dict(kind=kind)
        f8 = torch.float8_e4m3fn
        def rnd(*s, scale=1.0, dtype=torch.bfloat16):
            return (torch.randn(*s, generator=g, device=dev) * scale).to(dtype)
        if kind in ("fp8_decode", "fp8_prefill"):
            M = 64 if kind == "fp8_decode" else 4096
            L = layers or (16 if kind == "fp8_decode" else 2); NW = 4 if kind == "fp8_decode" else 2
            shapes = [(H, QKV), (OIN, H), (H, 2 * IM), (IM, H)]          # (K, N)
            W = [[rnd(N, K, scale=0.05, dtype=f8) for (K, N) in shapes] for _ in range(NW)]
            X = [rnd(M, K, scale=0.5, dtype=f8) for (K, N) in shapes]
            one = torch.ones((), device=dev, dtype=torch.float32)
            def body():
                for l in range(L):
                    for j in range(4):
                        self.outs.append(torch._scaled_mm(X[j], W[l % NW][j].t(), scale_a=one, scale_b=one, out_dtype=torch.bfloat16))
                        opmark(4 * l + j)
            self.info.update(M=M, layers=L, weight_sets=NW, gemms=[f"{M}x{K}x{N}" for (K, N) in shapes])
            self._keep = (W, X, one)
        elif kind in ("attn_decode", "attn_prefill"):
            from torch.nn.attention import sdpa_kernel, SDPBackend
            import torch.nn.functional as F
            if kind == "attn_decode": Bq, Sq, Skv, causal, L = 64, 1, 1024, False, layers or 16
            else: Bq, Sq, Skv, causal, L = 4, 1024, 1024, True, layers or 16
            NKV = 2
            q = rnd(Bq, 64, Sq, 128); kv = [(rnd(Bq, 8, Skv, 128), rnd(Bq, 8, Skv, 128)) for _ in range(NKV)]
            mode = "flash_gqa"
            try:
                with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
                    F.scaled_dot_product_attention(q, kv[0][0], kv[0][1], is_causal=causal, enable_gqa=True)
                torch.cuda.synchronize()
            except Exception as ex:
                mode = f"flash_expanded ({type(ex).__name__})"
                kv = [(k.repeat_interleave(8, dim=1), v.repeat_interleave(8, dim=1)) for (k, v) in kv]
            gqa = mode == "flash_gqa"
            def body():
                with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
                    for l in range(L):
                        k, v = kv[l % NKV]
                        self.outs.append(F.scaled_dot_product_attention(q, k, v, is_causal=causal, enable_gqa=gqa))
                        opmark(l)
            self.info.update(batch=Bq, q_len=Sq, kv_len=Skv, causal=causal, layers=L, heads="64 q / 8 kv x 128", mode=mode)
            self._keep = (q, kv)
        else:                                    # pgemm / pgemm_coop: synthetic persistent FP16 GEMM
            M, N, K = 4096, QKV, pg_K
            A = rnd(M, K, scale=0.5, dtype=torch.float16); Wt = rnd(N, K, scale=0.05, dtype=torch.float16)
            C = torch.zeros(M, N, dtype=torch.float32, device=dev)
            self.tc = torch.zeros(2, dtype=torch.int32, device=dev); self.stats = torch.zeros(8, dtype=torch.int32, device=dev)
            regs, local, occ, smem = e.pgemm_info()
            assert occ >= 1, "pgemm does not fit"
            ntiles = (M // 128) * (N // 128); resident = occ * torch.cuda.get_device_properties(0).multi_processor_count
            coop = kind == "pgemm_coop"
            # coop: oversubscribed by 4 x resident CTAs (empty CTAs exit at once); an exit on pause is allowed only
            # while >= `resident` CTAs of the launch have not started, so the tiles are always finished
            grid = ntiles + 4 * resident if coop else resident; reserve = resident
            assert (not coop) or coop_pz is not None
            cnt = coop_pz.cnt.data_ptr() if coop else 0
            tmain = coop_pz.key.data_ptr() + 8 if coop else 0
            cgrid = coop_pz.grid if coop else 0
            nleaf = (coop_pz.nchunks + 31) // 32 if coop else 0
            L = layers or 1
            def body():
                for l in range(L):
                    self.tc.zero_()
                    e.pgemm(A.data_ptr(), Wt.data_ptr(), C.data_ptr(), M, N, K, self.tc.data_ptr(), int(coop), cnt,
                            tmain, cgrid, nleaf, self.stats.data_ptr(), grid, reserve, 50_000)
                    opmark(l)
                self.outs.append(C)
            self.info.update(M=M, N=N, K=K, ntiles=ntiles, resident_ctas=resident, grid=grid, reserve=reserve, coop=coop, regs=regs,
                             local=local, ctas_per_sm=occ, smem=smem, layers=L)
            self.ntiles, self.L = ntiles, L
            self._keep = (A, Wt, C)
        # the inputs were made on the current stream: the side stream must not start before they exist (revision 2:
        # without this wait, the warm-up wrote C into a cached block still being read by the inputs' fp16 conversion
        # and corrupted the inputs of that instance; job 9509's first K = 5120 coop instance)
        torch.cuda.synchronize(); self.stream.wait_stream(torch.cuda.current_stream())
        # warm up eagerly (autotuning, workspace), then capture one step (eager steps in the sanitizer pass)
        with torch.cuda.stream(self.stream):
            body(); self.outs.clear()
        torch.cuda.synchronize()
        self.body = body; self.graph = None
        if GRAPHS:
            self.graph = torch.cuda.CUDAGraph()
            # release fix (2026-12-06): no cyclic garbage collection inside the capture. A collection there freed CUDA
            # tensors of earlier objects (reference cycles) and invalidated the capture (torch 2.14 no longer collects
            # at capture start); collect first, keep the collector off while capturing
            gc.collect(); gc_on = gc.isenabled(); gc.disable()
            try:
                with torch.cuda.graph(self.graph, stream=self.stream):
                    e.mark(self.mbuf.data_ptr(), self.mctr.data_ptr(), self.mcap, 1)
                    body()
                    e.mark(self.mbuf.data_ptr(), self.mctr.data_ptr(), self.mcap, 2)
            finally:
                if gc_on: gc.enable()
        else:
            with torch.cuda.stream(self.stream): body()
        self.info["graph"] = GRAPHS
        torch.cuda.synchronize()
        self.mctr.zero_(); torch.cuda.synchronize()

    def replay(self, n):
        e = ext()
        with torch.cuda.stream(self.stream):
            for _ in range(n):
                if self.graph is not None: self.graph.replay()
                else:
                    if self.kind not in ("pgemm", "pgemm_coop"): self.outs.clear()
                    e.mark(self.mbuf.data_ptr(), self.mctr.data_ptr(), self.mcap, 1)
                    self.body()
                    if self.kind in ("pgemm", "pgemm_coop"): self.outs = self.outs[-1:]
                    e.mark(self.mbuf.data_ptr(), self.mctr.data_ptr(), self.mcap, 2)

    def done(self): return self.stream.query()

    def sync(self, timeout_s=30.0):
        t0 = time.time()
        while not self.stream.query():
            if time.time() - t0 > timeout_s: return False
            time.sleep(0.0002)
        return True

    def reset_marks(self, sync=True):
        if sync: torch.cuda.synchronize(); self.mctr.zero_(); torch.cuda.synchronize()
        else:                                    # stream-ordered (allowed while a Pauser is armed)
            with torch.cuda.stream(self.stream): self.mctr.zero_()

    def marks(self):
        n = min(int(self.mctr.item()), self.mcap)
        return self.mbuf[:2 * n].cpu().numpy().reshape(n, 2).copy()

    def checksum(self):
        torch.cuda.synchronize()
        s = 0
        for o in self.outs:
            v = o.view(torch.int16) if o.element_size() == 2 else o.view(torch.int32)
            s = (s + int(v.sum(dtype=torch.int64).item())) & M64
        return s

    def step_ns(self, n=8, sync=True, timeout_s=30.0):
        self.reset_marks(sync=sync); self.replay(n)
        if not self.sync(timeout_s): return None  # blocked (e.g. behind an armed stream)
        m = self.marks()
        st = m[m[:, 1] == 1, 0]; en = m[m[:, 1] == 2, 0]
        k = min(st.size, en.size)
        return float(np.median(en[:k] - st[:k])) if k else None

def steps_from_marks(m):
    st = m[m[:, 1] == 1, 0].astype(np.int64); en = m[m[:, 1] == 2, 0].astype(np.int64)
    k = min(st.size, en.size)
    return st[:k], en[:k]

def pct(a, q):
    a = np.asarray(a, dtype=np.float64)
    return float(np.percentile(a, q)) if a.size else None

def dist(a):
    a = np.asarray(a, dtype=np.float64)
    if not a.size: return {}
    return dict(n=int(a.size), median=float(np.median(a)), p99=float(np.percentile(a, 99)), max=float(a.max()),
                min=float(a.min()), mean=float(a.mean()))

def off_interp(cal0, cal1, t):
    """host -> %globaltimer offset at host time t, linear between two calibrations (revision 3; the offset drifts by
    1-7 ppm, up to ~23 us over a 4 s cell in job 9528)"""
    o0, t0 = cal0["offset_ns"], cal0["t_host"]; o1, t1 = cal1["offset_ns"], cal1["t_host"]
    if t1 == t0: return o0
    return int(o0 + (o1 - o0) * ((t - t0) / (t1 - t0)))

def local_extra(st, en, c0, c1):
    """Inference time lost to one challenge, from the trial's own steps (revision 2; robust to clock drift between
    trials): the steps overlapping the challenge window [c0, c1] plus one step on each side form the affected span;
    extra = span - (n x median step + (n - 1) x median gap), medians over the trial's other steps (>= 2 needed)."""
    R = st.size
    if R < 4: return None
    ov = np.nonzero((en > c0) & (st < c1))[0]
    if ov.size: j0, j1 = int(ov[0]), int(ov[-1])
    else:                                        # the challenge fell between two steps (or outside the trial)
        k = np.nonzero(en <= c0)[0]
        if not k.size or int(k[-1]) + 1 >= R: return None
        j0, j1 = int(k[-1]), int(k[-1]) + 1
    j0, j1 = max(0, j0 - 1), min(R - 1, j1 + 1)
    out = np.r_[0:j0, j1 + 1:R]
    if out.size < 2: return None
    dur = en - st; gap = st[1:] - en[:-1]
    gout = [i for i in range(R - 1) if (i < j0 - 1 or i > j1) and i + 1 < R]   # gaps between two outside steps
    ref_d = float(np.median(dur[out])); ref_g = float(np.median(gap[gout])) if gout else 0.0
    n = j1 - j0 + 1
    return ((en[j1] - st[j0]) - (n * ref_d + (n - 1) * ref_g)) / 1e3, n

# --------------------------------------------------------------------------------------------- in-process trials
def run_trials(pz, wl, n, rng, nonce0, base_step_ns=None, ref_ck=None, coop_wl=False, verify_ref=None, tag=""):
    """n triggers at random times while wl (or nothing) runs; returns per-trigger rows."""
    rows = []
    torch.cuda.synchronize()
    cal0 = pz.calibrate()                        # before the trials (GPU idle); another one after; per-trial interpolation
    off = pz.offset_ns
    # never a device-wide synchronize while armed (it would wait for the armed stream); stream-ordered resets only
    for i in range(n):
        nonce = nonce0 + i
        if wl is not None:
            R = max(3, int(math.ceil(25e6 / base_step_ns)))
            wl.reset_marks(sync=False)
            if coop_wl:
                with torch.cuda.stream(wl.stream): wl.stats.zero_()
        pz.arm()
        if wl is not None:
            t_enq = time.monotonic_ns(); wl.replay(R)
            delay = rng.uniform(0.25, 0.65) * R * base_step_ns
        else:
            R = 0; t_enq = time.monotonic_ns(); delay = rng.uniform(0.2e6, 2e6)
        while time.monotonic_ns() < t_enq + delay: pass
        t0, t1, seq = pz.trigger(nonce)
        w = pz.wait(10_000)
        ok_wait = w[0] > 0
        busy = None; extra_us = None; extra_tot_us = None; n_aff = None; ck_ok = None; nsteps = 0; tiles = None; exits = None
        yields = None; timeouts = None
        if wl is not None:
            if not wl.sync(60.0):
                pz.disarm(); wl.sync(60.0)
            m = wl.marks(); st, en = steps_from_marks(m); nsteps = int(st.size)
            if nsteps == R: extra_tot_us = ((en[-1] - st[0]) - R * base_step_ns) / 1e3
            ts_, tend_ = pz.stamps()
            le = local_extra(st, en, int(ts_[:, 0].min()), int(tend_))
            if le is not None: extra_us, n_aff = le
            if ref_ck is not None: ck_ok = (wl.checksum() == ref_ck)
            if coop_wl:
                s = wl.stats.cpu().numpy(); tiles = int(s[0]); exits = int(s[1]); yields = int(s[6]); timeouts = int(s[3])
        torch.cuda.synchronize()
        ts, tend = pz.stamps()
        resp, tdone, done = pz.resp_hex()
        row = dict(i=i, nonce=nonce, seq=seq, t_trig_host=t0, trig_call_ns=t1 - t0, wait_ok=ok_wait,
                   done_seen_host_us=(w[0] - t0) / 1e3 if ok_wait else None, err=int(w[2]), busy=busy, steps=nsteps,
                   inference_extra_us=extra_us, inference_extra_total_us=extra_tot_us, affected_steps=n_aff, checksum_ok=ck_ok, resp=resp, seq_ok=bool((ts[:, 3] == seq).all()),
                   tiles=tiles, pause_exits=exits, hash_yields=yields, wait_timeouts=timeouts, _ts=ts, _tend=tend, _busy_tg=(st, en) if wl is not None else None,
                   _marks=m if wl is not None else None)
        if verify_ref is not None and nonce in verify_ref: row["resp_ok"] = (resp == verify_ref[nonce])
        rows.append(row)
    torch.cuda.synchronize()
    cal1 = pz.calibrate()
    for r in rows:                               # latencies with the offset interpolated to each trigger's time
        o = off_interp(cal0, cal1, r["t_trig_host"]); tg = r["t_trig_host"] + o
        r.update(analyse(r.pop("_ts"), r.pop("_tend"), tg), offset_used_ns=o, offset_corr_ns=o - off)
        se = r.pop("_busy_tg")
        if se is not None and r["steps"]: r["busy"] = bool(se[0][0] <= tg <= se[1][-1])
        mk = r.pop("_marks", None)
        if mk is not None: r.update(phase_fields(mk, tg))
    pz.last_cals = (cal0, cal1)
    return rows

def summarize(rows, idle_main=None, idle_total=None):
    def col(k): return [r[k] for r in rows if r.get(k) is not None]
    s = dict(n=len(rows), first_sm_us=dist(col("first_sm_us")), med_sm_us=dist(col("med_sm_us")),
             last_sm_us=dist(col("last_sm_us")), all_ctas_us=dist(col("all_ctas_us")), main_us=dist(col("main_us")),
             total_us=dist(col("total_us")), trig_to_done_us=dist(col("trig_to_done_us")),
             trig_call_us=dist([x / 1e3 for x in col("trig_call_ns")]), inference_extra_us=dist(col("inference_extra_us")),
             inference_extra_total_us=dist(col("inference_extra_total_us")),
             busy_frac=(sum(1 for r in rows if r.get("busy")) / len(rows)) if rows and rows[0].get("busy") is not None else None,
             checksum_ok=all(r["checksum_ok"] for r in rows if r.get("checksum_ok") is not None),
             all_wait_ok=all(r["wait_ok"] for r in rows), all_seq_ok=all(r["seq_ok"] for r in rows),
             n_sms_min=min(col("n_sms")) if rows else None, err_any=any(r["err"] for r in rows))
    if any("resp_ok" in r for r in rows): s["resp_ok"] = all(r.get("resp_ok", True) for r in rows)
    if idle_main: s["main_x_idle"] = s["main_us"].get("median", 0) / idle_main
    if idle_total: s["total_x_idle"] = s["total_us"].get("median", 0) / idle_total
    if rows and rows[0].get("tiles") is not None:
        s["tiles"] = dist(col("tiles")); s["pause_exits"] = dist(col("pause_exits"))
        s["hash_yields"] = dist(col("hash_yields")); s["wait_timeouts_total"] = int(sum(col("wait_timeouts")))
    return s

def fmt(s):
    g = lambda k, q="median": (s.get(k) or {}).get(q)
    f = lambda v: "-" if v is None else f"{v:8.1f}"
    return (f"first {f(g('first_sm_us'))} med {f(g('med_sm_us'))} last {f(g('last_sm_us'))} (p99 {f(g('last_sm_us', 'p99'))} "
            f"max {f(g('last_sm_us', 'max'))}) | main {f(g('main_us'))} total {f(g('total_us'))} us | infer +{f(g('inference_extra_us'))} us"
            f" | busy {s.get('busy_frac')} ck {s.get('checksum_ok')} resp {s.get('resp_ok')}")

def write_json(name, obj):
    os.makedirs(OUT, exist_ok=True)
    p = f"{OUT}/{name}"
    json.dump(obj, open(p, "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return p

def write_csv(name, rows):
    if not rows: return
    os.makedirs(OUT, exist_ok=True)
    keys = list(rows[0].keys())
    for r in rows:
        for k in r:
            if k not in keys: keys.append(k)
    with open(f"{OUT}/{name}", "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows: f.write(",".join("" if r.get(k) is None else str(r.get(k)) for k in keys) + "\n")

# ------------------------------------------------------------------------------------------------------- bench
def make_region(nbytes):
    t0 = time.time(); r = filler(nbytes); torch.cuda.synchronize()
    log(f"region {nbytes / GiB:.2f} GiB finite E4M3 ({time.time() - t0:.1f} s)")
    return r

def idle_reference(pz, n, nonce0, rng):
    rows = run_trials(pz, None, n, rng, nonce0)
    return rows, summarize(rows)

def bench(args):
    info = gpu_info(); log(f"GPU {json.dumps(info)}")
    region = make_region(int(args.region_mib) * MiB)
    mechs = args.mechs.split(","); wls = args.wl.split(",")
    pzs = {m: Pauser(region, B=args.B, mech=m) for m in mechs}
    rng = np.random.default_rng(int(args.seed))
    res = dict(job=JOB, cmd="bench", gpu=info, region_mib=args.region_mib, B=args.B, n=args.n, mechs=mechs, wls=wls,
               module_hash=module_hash(), source_tag=source_tag(), gt_res=gt_resolution(), cells=[],
               chal_info=dict(zip(["regs", "local", "ctas_per_sm", "smem"], ext().chal_info(args.B))))
    log(f"globaltimer {res['gt_res']}; challenge {res['chal_info']}")
    for m, pz in pzs.items():
        res.setdefault("calib", {})[m] = pz.calibrate()
    log(f"calibration {res['calib']}")
    allrows = []
    idle = {}
    nonce = 50_000_000
    for wlk in wls:
        wl = None if wlk == "idle" else Workload(wlk)
        step = ref_ck = None
        if wl is not None:
            step = wl.step_ns(); ref_ck = wl.checksum()
            base = []                            # baseline trials without a challenge: step time and checksum stability
            for _ in range(5):
                R = max(3, int(math.ceil(25e6 / step))); wl.reset_marks(); wl.replay(R); wl.sync()
                st, en = steps_from_marks(wl.marks()); base.append(((en[-1] - st[0]) - R * step) / 1e3)
            ck2 = wl.checksum()
            log(f"workload {wlk}: step {step / 1e3:.1f} us, {wl.info}, checksum stable {ck2 == ref_ck}, "
                f"baseline extra {np.round(base, 1).tolist()} us")
        for m, pz in pzs.items():
            pz.calibrate()
            armed_cost = None; armed_pairs = None
            if wl is not None and m in ("armspin", "armwait"):      # cost of being armed: step time with nothing triggered
                # revision 2: alternating unarmed / armed blocks of 8 steps (6 pairs), cost = median of the pair ratios - 1
                un, ar = [], []
                for _ in range(6):
                    un.append(wl.step_ns(8))
                    pz.arm(); time.sleep(0.002)
                    s_arm = wl.step_ns(8, sync=False, timeout_s=10.0)
                    if s_arm is None:             # the workload is blocked behind the armed stream: release it
                        log(f"   {m}: workload BLOCKED while armed (no progress in 10 s); disarming")
                        pz.disarm(); wl.sync(120.0); armed_cost = "blocked"; break
                    ar.append(s_arm)
                    pz.disarm(); torch.cuda.synchronize()
                if armed_cost != "blocked":
                    rr = np.array(ar) / np.array(un) - 1.0
                    armed_cost = float(np.median(rr))
                    armed_pairs = dict(unarmed_us=[round(x / 1e3, 1) for x in un], armed_us=[round(x / 1e3, 1) for x in ar],
                                       ratio_minus_1=[round(float(x), 4) for x in rr])
                pz.disarm(); torch.cuda.synchronize()
            rows = run_trials(pz, wl, args.n, rng, nonce, base_step_ns=step, ref_ck=ref_ck)
            nonce += 10_000
            pz.disarm(); torch.cuda.synchronize()
            cal0, cal1 = pz.last_cals
            for r in rows: r.update(mech=m, wl=wlk)
            s = summarize(rows, idle.get(m, {}).get("main"), idle.get(m, {}).get("total"))
            if wlk == "idle": idle[m] = dict(main=s["main_us"]["median"], total=s["total_us"]["median"])
            s.update(mech=m, wl=wlk, step_us=step / 1e3 if step else None, armed_step_cost=armed_cost, armed_pairs=armed_pairs,
                     wl_info=wl.info if wl else None, calib_before=cal0, calib_after=cal1,
                     drift_ns=cal1["offset_ns"] - cal0["offset_ns"], drift_s=(cal1["t_host"] - cal0["t_host"]) / 1e9)
            res["cells"].append(s); allrows += rows
            log(f"{wlk:12s} {m:8s} {fmt(s)}" + (f" armed-cost {armed_cost}" if armed_cost is not None else ""))
        del wl; torch.cuda.empty_cache()
    # response check: every nonce of the first workload's cells recomputed with the GPU idle (plain launch)
    chk = Pauser(region, B=args.B, mech="plain"); bad = 0; nchk = 0
    for r in allrows[:: max(1, len(allrows) // 200)]:
        chk.trigger(r["nonce"]); chk.wait(10_000); nchk += 1
        if chk.resp_hex()[0] != r["resp"]: bad += 1
    res["resp_recheck"] = dict(checked=nchk, mismatches=bad)
    log(f"response recheck (idle GPU, plain launch): {nchk} challenges, {bad} mismatches")
    tag = f"{JOB}_bench_B{args.B}"
    write_csv(f"{tag}.csv", allrows); p = write_json(f"{tag}.json", res)
    log(f"wrote {p}")

# -------------------------------------------------------------------------------------- cooperative (mechanism 4)
def coop(args):
    info = gpu_info(); log(f"GPU {json.dumps(info)}")
    region = make_region(int(args.region_mib) * MiB)
    rng = np.random.default_rng(int(args.seed))
    res = dict(job=JOB, cmd="coop", gpu=info, module_hash=module_hash(), source_tag=source_tag(), cells=[],
               carveout=CARVEOUT)
    allrows = []; nonce = 60_000_000
    for m in args.mechs.split(","):
        try: pz = Pauser(region, B=args.B, mech=m, signal_pause=True)
        except Exception as ex:                  # graph capture of the pause-flag write may be unsupported
            log(f"coop {m}: not available ({type(ex).__name__}: {ex})")
            res["cells"].append(dict(mech=m, wl="unavailable", error=f"{type(ex).__name__}: {ex}")); continue
        pz.calibrate()
        idle_rows = run_trials(pz, None, 30, rng, nonce); nonce += 1000
        si = summarize(idle_rows)
        for K in [int(k) for k in args.ks.split(",")]:
            wl_np = Workload("pgemm", pg_K=K); step_np = wl_np.step_ns(); ck_np = wl_np.checksum()
            wl = Workload("pgemm_coop", coop_pz=pz, pg_K=K); step = wl.step_ns(); ck = wl.checksum()
            log(f"pgemm K={K}: persistent step {step_np / 1e3:.1f} us, coop (oversubscribed) step {step / 1e3:.1f} us, "
                f"same output {ck == ck_np}; {wl.info}")
            for variant, w_, st_, ck_ in (("persistent_nopoll", wl_np, step_np, ck_np), ("coop", wl, step, ck)):
                pz.calibrate()
                rows = run_trials(pz, w_, args.n, rng, nonce, base_step_ns=st_, ref_ck=ck_np, coop_wl=(variant == "coop"))
                nonce += 10_000
                pz.disarm(); torch.cuda.synchronize()
                for r in rows: r.update(mech=m, wl=f"pgemm_K{K}_{variant}")
                s = summarize(rows, si["main_us"]["median"], si["total_us"]["median"])
                s.update(mech=m, wl=f"pgemm_K{K}", variant=variant, step_us=st_ / 1e3, coop_step_cost=(step - step_np) / step_np,
                         wl_info=w_.info, tile_us=st_ / 1e3 / max(1, w_.info["ntiles"] / w_.info["resident_ctas"]))
                if variant == "coop":
                    s["lost_tiles_trials"] = sum(1 for r in rows if r["tiles"] is not None and r["tiles"] != r["steps"] * w_.ntiles * w_.L)
                res["cells"].append(s); allrows += rows
                log(f"K={K} {variant:17s} {m:8s} {fmt(s)}" + (f" tiles {s.get('tiles')} exits {s.get('pause_exits')} lost-trials {s.get('lost_tiles_trials')}" if variant == "coop" else ""))
            del wl, wl_np; torch.cuda.empty_cache()
        res["cells"].append(dict(mech=m, wl="idle", **si))
    tag = f"{JOB}_coop_B{args.B}"
    write_csv(f"{tag}.csv", allrows); p = write_json(f"{tag}.json", res); log(f"wrote {p}")

# ----------------------------------------------------------------------------------- two processes (mechanism 2)
def _child(kind, q_in, q_out, halt):
    # workload process: on ("run", max_s) replays steps (<= 4 in flight) until `halt` is set (or max_s passes)
    try:
        torch.cuda.init()
        wl = Workload(kind); step = wl.step_ns(); ck = wl.checksum()
        q_out.put(("ready", step, ck))
        while True:
            cmd = q_in.get()
            if cmd[0] == "stop": break
            seconds = cmd[1]
            wl.reset_marks()
            evs = []; t0 = time.time(); nrep = 0
            while not halt.is_set() and time.time() - t0 < seconds:
                wl.replay(1); e = torch.cuda.Event(); e.record(wl.stream); evs.append(e); nrep += 1
                if len(evs) > 3: evs.pop(0).synchronize()
            wl.sync(120.0)
            q_out.put(("done", wl.marks(), wl.checksum() == ck, nrep))
    except Exception as ex:
        import traceback
        q_out.put(("error", traceback.format_exc()))

def twoproc(args):
    import multiprocessing as mp
    info = gpu_info(); log(f"GPU {json.dumps(info)}")
    region = make_region(int(args.region_mib) * MiB)
    rng = np.random.default_rng(int(args.seed))
    mechs = args.mechs.split(","); wls = [w for w in args.wl.split(",") if w != "idle"]
    pzs = {m: Pauser(region, B=args.B, mech=m) for m in mechs}
    res = dict(job=JOB, cmd="twoproc", gpu=info, module_hash=module_hash(), source_tag=source_tag(), cells=[],
               note="workload in a second process (own CUDA context) on the same GPU; challenge in this process")
    idle = {}
    for m, pz in pzs.items():
        pz.calibrate(); rows = run_trials(pz, None, 30, rng, 70_000_000); idle[m] = summarize(rows)
        res["cells"].append(dict(mech=m, wl="idle", **idle[m]))
        log(f"idle {m:8s} {fmt(idle[m])}")
    ctx = mp.get_context("spawn")
    allrows = []; nonce = 71_000_000
    for wlk in wls:
        q_in, q_out, halt = ctx.Queue(), ctx.Queue(), ctx.Event()
        p = ctx.Process(target=_child, args=(wlk, q_in, q_out, halt), daemon=True); p.start()
        msg = q_out.get(timeout=900)
        if msg[0] != "ready": raise RuntimeError(f"child: {msg}")
        step = msg[1]; log(f"child {wlk}: step {step / 1e3:.1f} us")
        for m, pz in pzs.items():
            cal0 = pz.calibrate()
            n = args.n
            phases = {}
            halt.clear(); q_in.put(("run", 600.0))
            time.sleep(0.6); phases["base"] = (time.monotonic_ns() - int(0.5e9), time.monotonic_ns())
            if m in ("armspin", "armwait"):
                pz.arm(); ta = time.monotonic_ns(); time.sleep(1.0); phases["armed"] = (ta + int(0.1e9), time.monotonic_ns())
            rows = []
            for i in range(n):
                pz.arm()
                time.sleep(rng.uniform(0.004, 0.02))
                t0, t1, seq = pz.trigger(nonce + i)
                w = pz.wait(10_000)
                ts, tend = pz.stamps()
                rows.append(dict(i=i, nonce=nonce + i, seq=seq, t_trig_host=t0, trig_call_ns=t1 - t0, wait_ok=w[0] > 0,
                                 err=int(w[2]), resp=pz.resp_hex()[0], seq_ok=bool((ts[:, 3] == seq).all()),
                                 _ts=ts, _tend=tend))
            nonce += 10_000
            pz.disarm()
            time.sleep(0.2); halt.set()
            msg = q_out.get(timeout=600)
            if msg[0] != "done": raise RuntimeError(f"child: {msg}")
            marks, ck_ok, nrep = msg[1], msg[2], msg[3]
            cal1 = pz.calibrate()
            off = (cal0["offset_ns"] + cal1["offset_ns"]) // 2
            st, en = steps_from_marks(marks)
            dur = en - st
            for r in rows:                       # revision 3: offset interpolated to each trigger's time
                r["offset_used_ns"] = off_interp(cal0, cal1, r["t_trig_host"])
                r["_a"] = analyse(r.pop("_ts"), r.pop("_tend"), r["t_trig_host"] + r["offset_used_ns"])
            # revision 2: reference step = median of the child's steps in the trigger phase that overlap no challenge
            # (instead of the step measured alone before the cell; robust to clock drift)
            anyov = np.zeros(st.size, dtype=bool)
            for r in rows: anyov |= (en >= r["_a"]["first_start_gpu"]) & (st <= r["_a"]["end_gpu"])
            t_lo = rows[0]["t_trig_host"] + off if rows else 0
            ref_sel = (~anyov) & (st >= t_lo)
            ref_step = float(np.median(dur[ref_sel])) if ref_sel.sum() >= 5 else float(step)
            for r in rows:
                a = r.pop("_a")
                tg = r["t_trig_host"] + r["offset_used_ns"]
                k = np.searchsorted(st, tg) - 1
                r["busy"] = bool(k >= 0 and st[k] <= tg <= en[k])
                ov = (en >= a["first_start_gpu"]) & (st <= a["end_gpu"])                 # child steps overlapping
                r["inference_extra_us"] = float((dur[ov].sum() - ov.sum() * ref_step) / 1e3) if ov.any() else None
                r["checksum_ok"] = ck_ok
                r.update(a, mech=m, wl=wlk)
                r.update(phase_fields(np.asarray(marks), tg))
            def in_phase(ph):
                if ph not in phases: return None
                lo, hi = phases[ph][0] + off, phases[ph][1] + off
                sel = (st >= lo) & (en <= hi)
                return float(np.median(dur[sel]) / 1e3) if sel.any() else None
            s = summarize(rows, idle[m]["main_us"]["median"], idle[m]["total_us"]["median"])
            s.update(mech=m, wl=wlk, step_us_child_alone=step / 1e3, step_us_ref_in_phase=ref_step / 1e3, step_us_base=in_phase("base"),
                     step_us_armed=in_phase("armed"), child_steps=int(st.size), calib0=cal0, calib1=cal1,
                     drift_ns=cal1["offset_ns"] - cal0["offset_ns"])
            res["cells"].append(s); allrows += rows
            log(f"2proc {wlk:12s} {m:8s} {fmt(s)} base step {s['step_us_base']} armed step {s['step_us_armed']}")
        q_in.put(("stop",)); p.join(timeout=60)
    tag = f"{JOB}_twoproc_B{args.B}"
    write_csv(f"{tag}.csv", allrows); pth = write_json(f"{tag}.json", res); log(f"wrote {pth}")

# ------------------------------------------------------------------------------- green contexts (mechanism 5)
def green_pair(k):
    # two disjoint SM partitions: k SMs (challenge) and the remaining SMs (inference), as torch GreenContexts
    from torch.cuda._utils import _cuda_bindings_driver as drv, _check_cuda_bindings as chk
    dev = chk(drv.cuDeviceGet(torch.cuda.current_device()))
    smr = chk(drv.cuDeviceGetDevResource(dev, drv.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM))
    res, nb, rem = chk(drv.cuDevSmResourceSplitByCount(1, smr, 0, k))
    def mk(r):
        desc = chk(drv.cuDevResourceGenerateDesc([r], 1))
        g = chk(drv.cuGreenCtxCreate(desc, dev, drv.CUgreenCtxCreate_flags.CU_GREEN_CTX_DEFAULT_STREAM))
        c = chk(drv.cuCtxFromGreenCtx(g))
        gc = torch.cuda.GreenContext.__new__(torch.cuda.GreenContext); gc._init_from_cuda_objects(torch.cuda.current_device(), g, c)
        return gc
    return mk(res[0]), mk(rem), int(res[0].sm.smCount), int(rem.sm.smCount)

def green(args):
    info = gpu_info(); log(f"GPU {json.dumps(info)}")
    region = make_region(int(args.region_mib) * MiB)
    rng = np.random.default_rng(int(args.seed))
    res = dict(job=JOB, cmd="green", gpu=info, module_hash=module_hash(), source_tag=source_tag(), cells=[])
    import torch.nn.functional as F
    f8 = torch.float8_e4m3fn; one = torch.ones((), device="cuda")
    g = torch.Generator(device="cuda").manual_seed(7)
    X = (torch.randn(4096, H, generator=g, device="cuda") * 0.5).to(f8)
    W = (torch.randn(2 * IM, H, generator=g, device="cuda") * 0.05).to(f8)
    def gemm_time(stream, reps=20):
        with torch.cuda.stream(stream):
            for _ in range(3): torch._scaled_mm(X, W.t(), scale_a=one, scale_b=one, out_dtype=torch.bfloat16)
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(reps): torch._scaled_mm(X, W.t(), scale_a=one, scale_b=one, out_dtype=torch.bfloat16)
            e1.record()
        torch.cuda.synchronize(); return e0.elapsed_time(e1) * 1e3 / reps
    full_us = gemm_time(torch.cuda.Stream())
    nonce = 80_000_000
    for k in [int(x) for x in args.ks.split(",")]:
        gc_c, gc_i, kc, ki = green_pair(k)
        s_c, s_i = gc_c.Stream(), gc_i.Stream()
        part_us = gemm_time(s_i)
        pz = Pauser(region, B=args.B, mech="plain", stream=s_c.cuda_stream)
        idle_rows = run_trials(pz, None, 20, rng, nonce); nonce += 1000
        torch.cuda.synchronize(); gcal0 = pz.calibrate()
        rows = []
        for i in range(args.n):
            with torch.cuda.stream(s_i):                         # gate_up GEMMs on the inference partition
                for _ in range(12): torch._scaled_mm(X, W.t(), scale_a=one, scale_b=one, out_dtype=torch.bfloat16)
            time.sleep(rng.uniform(0.002, 0.008))
            t0, t1, seq = pz.trigger(nonce + i); w = pz.wait(20_000)
            ts, tend = pz.stamps()
            rows.append(dict(i=i, nonce=nonce + i, seq=seq, t_trig_host=t0, trig_call_ns=t1 - t0, wait_ok=w[0] > 0,
                             err=int(w[2]), resp=pz.resp_hex()[0], seq_ok=bool((ts[:, 3] == seq).all()), mech="green_plain",
                             wl=f"fp8_prefill_gemm_{ki}sm", _ts=ts, _tend=tend))
            s_i.synchronize(); torch.cuda.synchronize()
        gcal1 = pz.calibrate()
        for r in rows:
            o = off_interp(gcal0, gcal1, r["t_trig_host"])
            r.update(analyse(r.pop("_ts"), r.pop("_tend"), r["t_trig_host"] + o), offset_used_ns=o)
        nonce += 10_000
        s = summarize(rows); si = summarize(idle_rows)
        s.update(mech="green_plain", wl="fp8_prefill_gemm", sms_challenge=kc, sms_inference=ki, idle_on_partition=si,
                 gemm_us_full=full_us, gemm_us_partition=part_us, inference_cost=(part_us - full_us) / full_us)
        res["cells"].append(s)
        log(f"green k={kc}/{ki}: {fmt(s)}; challenge idle on {kc} SMs: main {si['main_us']['median']:.1f} us; "
            f"gate_up GEMM {full_us:.1f} -> {part_us:.1f} us ({s['inference_cost']:+.1%})")
        del pz; torch.cuda.synchronize()
    pth = write_json(f"{JOB}_green_B{args.B}.json", res); log(f"wrote {pth}")

# ------------------------------------------------------------------------------------------------------- check
def check():
    san = os.environ.get("HK_SANITIZE") == "1"
    log(f"check (sanitizer pass: {san}); module hash {module_hash()[:12]}; frozen challenge source {FROZEN_SHA[:12]}")
    info = gpu_info(); log(f"GPU {json.dumps(info)}")
    e = ext()
    log(f"device attrs [memops, -, hostreg, pageable, prio lo, prio hi] {e.dev_attrs()}")
    log(f"challenge B=8 {e.chal_info(8)}, B=16 {e.chal_info(16)} [regs, local, CTAs/SM, smem]; pgemm {e.pgemm_info()}")
    for B in (8, 16):
        regs, local, occ, smem = e.chal_info(B)
        assert occ >= 4, f"challenge B={B}: {occ} CTAs/SM, not co-resident"
        assert local == 0, f"challenge B={B} spills ({local} B local)"
    log(f"globaltimer {gt_resolution()}")
    # vLLM leg first, while this process holds no region: corpus load, model sampling, step tracer, kernel-trace
    # tagging, every mechanism inside vLLM's process; run by the vLLM venv's python as a child of this process (under
    # compute-sanitizer: the same pass, --target-processes all)
    bad_vllm = []
    if os.path.exists(VLLM_PY):
        import subprocess
        t0 = time.time()
        # the vLLM process runs with torch's caching allocator, also under the sanitizer (a 12-byte over-read of vLLM's
        # DeepGEMM stays inside its 1024-byte cached block); our own kernels stay uncached here
        venv = {k: v for k, v in os.environ.items() if k != "PYTORCH_NO_CUDA_MEMORY_CACHING"}
        cmd = [VLLM_PY, f"{HERE}/pause_vllm.py", "check", "--module", "pause_bench"]
        if CARVEOUT is not None: cmd += ["--carveout", str(CARVEOUT)]
        r = subprocess.run(cmd, env=venv, timeout=5400)
        log(f"vLLM leg: exit {r.returncode} ({time.time() - t0:.0f} s)")
        if r.returncode != 0: bad_vllm.append(f"vLLM leg exit {r.returncode}")
    else:
        log("vLLM leg: not run (POE_VLLM_VENV unset or no python there)"); bad_vllm.append("vLLM leg not run")
    import lane_chain
    REC = np.load(os.path.join(lane_chain.OUT, "9121_s9_records.npz"))   # the lane chain's saved records of job 9121
    region = make_region(lane_chain.REGION)                      # 48,000 MiB, the lane chain's filler (same bytes as job 9121)
    nsm = torch.cuda.get_device_properties(0).multi_processor_count
    assert nsm == 132, f"{nsm} SMs (job 9121 used 132)"
    bad = []
    rng = np.random.default_rng(1)
    for bi, B in enumerate((8, 16)):
        nonces = [9_000_000 + 100 * bi + 1] + [9_100_000 + 10_000 * bi + 100 + r for r in range(2)]
        for mech in MECHS:
            pz = Pauser(region, B=B, mech=mech)
            if mech == "plain" and B == 8:
                c = pz.calibrate(500); log(f"calibration: {c}")
            for nn in nonces:
                pz.arm(); t0, t1, seq = pz.trigger(nn); w = pz.wait(60_000)
                torch.cuda.synchronize()
                resp, tdone, done = pz.resp_hex()
                rec = pz.records(); out = pz.outputs()
                kr, ko, kz = f"B{B}_n{nn}_rec", f"B{B}_n{nn}_out", f"B{B}_n{nn}_resp"
                ok = (w[0] > 0 and done == seq and np.array_equal(rec, REC[kr]) and np.array_equal(out, REC[ko])
                      and resp == bytes(REC[kz]).hex() and resp == lane_chain.response_ref(nn, rec)
                      and int(pz.err[0].item()) == 0 and int(w[2]) == 0)
                ts, tend = pz.stamps()
                seq_ok = bool((ts[:, 3] == seq).all()) and np.unique(ts[:, 2]).size == nsm
                if not (ok and seq_ok): bad.append(f"B={B} {mech} nonce {nn}: ok {ok} seq/sm {seq_ok} err {int(w[2])}")
                log(f"B={B} {mech:8s} nonce {nn}: {'bit-identical to job 9121' if ok else 'MISMATCH'}; {np.unique(ts[:, 2]).size} SMs; "
                    f"main {(ts[:, 1].max() - ts[:, 0].min()) / 1e3:.1f} us")
            if mech in ("armspin", "armwait"):                  # arm, then disarm without a trigger
                pz.arm(); time.sleep(0.05); pz.disarm(); torch.cuda.synchronize()
                if int(pz.cnt[3].item()) != 1: bad.append(f"{mech}: disarm did not skip")
            del pz
    # persistent GEMM: both modes against torch (tolerance gate) and against each other / themselves (bit identity,
    # reported with a diff summary: elements, max |diff|, 128 x 128 tiles affected)
    def gdiff(X, Y):
        d = (X != Y)
        if not bool(d.any()): return dict(identical=True)
        t = d.view(X.shape[0] // 128, 128, X.shape[1] // 128, 128).any(dim=3).any(dim=1)
        return dict(identical=False, elements=int(d.sum()), max_abs=float((X - Y).abs().max()), tiles=int(t.sum()))
    def rel(X, R): return float((X - R).abs().max() / R.abs().max())
    resp_ref = bytes(REC["B8_n9000001_resp"]).hex()
    def coop_pause(pzc, wl_c, C, nrep, label):
        # interrupt the coop GEMM (nrep steps queued) with one challenge; every tile must be done exactly once by the
        # same launch (no host relaunch), the output bit-identical to the persistent GEMM, the response correct
        pzc.arm(); wl_c.reset_marks(sync=False)                   # stream-ordered (no device-wide sync while armed)
        with torch.cuda.stream(wl_c.stream): wl_c.stats.zero_()
        wl_c.replay(nrep)
        time.sleep(0.05 if san else 0.0005 * nrep / 2)
        t0, t1, seq = pzc.trigger(9_000_001); w = pzc.wait(120_000)
        okq = wl_c.sync(300.0); torch.cuda.synchronize()
        st = wl_c.stats.cpu().numpy().tolist(); Cc = wl_c._keep[2]; same = gdiff(Cc, C)
        resp = pzc.resp_hex()[0]; ts, tend = pzc.stamps()
        trig_in = bool(ts[:, 0].min() < wl_c.marks()[-1, 0]) if wl_c.mctr.item() else None
        # wait timeouts are gated at full speed only: compute-sanitizer serialises kernels, so in the sanitizer pass the
        # challenge cannot become resident while the GEMM runs and the bounded waits time out by design (check 4)
        ok = (okq and w[0] > 0 and int(w[2]) == 0 and st[0] == nrep * wl_c.ntiles and (st[3] == 0 or san)
              and same["identical"] and resp == resp_ref and int(pzc.cnt[5].item()) == 0)
        hash_wait = (int(tend) - int(ts[:, 1].max())) / 1e3     # main end -> response published
        if not san and hash_wait > 2000.0: ok = False             # revision 4 stalled here for 350-500 ms (check 7)
        log(f"   coop pause {label}: ok {ok}; stats [tiles, exits, waits, timeouts, started, empty, hash yields] {st[:7]}, vs persistent "
            f"{same}, response {resp == resp_ref}, err {int(w[2])}, pause flag after {int(pzc.cnt[5].item())}, "
            f"challenge started before the last step ended {trig_in}; main end -> response {hash_wait:.1f} us")
        if not ok: bad.append(f"coop pause {label}: stats {st} same {same} err {int(w[2])}")
        return st
    for K in (5120, 1280):
        wl_np = Workload("pgemm", pg_K=K); wl_np.replay(1); wl_np.sync()
        A, Wt, C = wl_np._keep
        C1 = C.clone(); wl_np.replay(1); wl_np.sync(); det_np = gdiff(C, C1)
        ref = (A.float() @ Wt.float().t())
        errm = rel(C, ref)
        pzc = Pauser(region, B=8, mech="plain", signal_pause=True)
        wl_c = Workload("pgemm_coop", coop_pz=pzc, pg_K=K)
        wl_c.stats.zero_(); torch.cuda.synchronize(); wl_c.replay(1); wl_c.sync()
        Cc = wl_c._keep[2]; Cc1 = Cc.clone(); st = wl_c.stats.cpu().numpy()
        wl_c.replay(1); wl_c.sync(); det_c = gdiff(Cc, Cc1)
        errc = rel(Cc, ref); same = gdiff(Cc, C)
        log(f"pgemm K={K}: {wl_c.info}; max rel err vs fp32 torch: persistent {errm:.2e}, coop {errc:.2e}; coop vs persistent "
            f"{same}; replay-to-replay: persistent {det_np}, coop {det_c}; stats {st.tolist()}")
        # revision 2: bit identity is gated (the job 9494 / 9509 differences were the Workload stream race, now fixed)
        if (errm > 2e-3 or errc > 2e-3 or int(st[0]) != wl_c.ntiles or not same["identical"] or not det_np["identical"]
                or not det_c["identical"]):
            bad.append(f"pgemm K={K}: err {errm} {errc} stats {st.tolist()} same {same} det {det_np} {det_c}")
        coop_pause(pzc, wl_c, C, 4 if san else 8, f"K={K} plain")
        del wl_c, pzc
        if K == 1280:                                             # the other trigger paths of the pause flag
            for mech in ("graph", "armspin", "armwait"):
                try: pzm = Pauser(region, B=8, mech=mech, signal_pause=True)
                except Exception as ex:
                    log(f"   coop pause K={K} {mech}: Pauser with the pause flag not available ({type(ex).__name__}: {ex})")
                    if mech != "graph": bad.append(f"coop {mech}: {ex}")
                    continue
                wl_m = Workload("pgemm_coop", coop_pz=pzm, pg_K=K)
                coop_pause(pzm, wl_m, C, 4 if san else 8, f"K={K} {mech}")
                if mech in ("armspin", "armwait"):               # arm + disarm: skipped challenge clears the flag
                    pzm.arm(); time.sleep(0.02); pzm.disarm(); torch.cuda.synchronize()
                    okd = int(pzm.cnt[3].item()) == 1 and int(pzm.cnt[5].item()) == 0
                    log(f"   {mech} with pause flag: disarm skipped the challenge and cleared the flag: {okd}")
                    if not okd: bad.append(f"coop {mech} disarm")
                del wl_m, pzm
        del wl_np; torch.cuda.empty_cache()
    # every workload once (graph capture + replay), checksum stable; one plain-launch trigger into each
    pz = Pauser(region, B=8, mech="plain"); pz.calibrate(200)
    for wlk in WLS[1:]:
        wl = Workload(wlk); step = wl.step_ns(2); ck = wl.checksum()
        wl.replay(3); time.sleep(0.003); pz.trigger(9_000_001); w = pz.wait(120_000); wl.sync(300.0)
        ck2 = wl.checksum(); resp = pz.resp_hex()[0]
        okw = ck2 == ck and w[0] > 0 and resp == bytes(REC["B8_n9000001_resp"]).hex()
        mk = wl.marks(); nst = int((mk[:, 1] == 1).sum()); nop = int((mk[:, 1] >= 16).sum())
        nops = {"fp8_prefill": 8, "attn_prefill": 16, "pgemm": 1}.get(wlk, 0)
        okm = nst >= 3 and nop == nops * nst
        if okm and nst:                          # phase_fields on the real record: a point inside the middle step
            st1 = mk[mk[:, 1] == 1, 0]; en1 = mk[mk[:, 1] == 2, 0]; tmid = int(st1[1] + (en1[1] - st1[1]) // 3)
            pf = phase_fields(mk, tmid); okm = pf["in_step"] and pf["step_idx"] == 1 and 0.3 <= pf["frac_step"] <= 0.36
            if nops: okm = okm and pf.get("op_idx") is not None and 0 <= pf["frac_op"] <= 1 and pf["op_remaining_us"] >= 0
            okm = okm and not phase_fields(mk, int(st1[0]) - 1000)["in_step"]
        log(f"workload {wlk}: step {step / 1e3:.1f} us, {wl.info}; interrupted: checksum same {ck2 == ck}, response ok {okw}; "
            f"markers: {nst} steps, {nop} op markers (expected {nops} per step), phase tagging ok {okm}")
        if not okw: bad.append(f"workload {wlk}")
        if not okm: bad.append(f"workload {wlk} markers / phase tagging")
        del wl; torch.cuda.empty_cache()
    # two processes: the child runs fp8_decode for 1.5 s, the parent triggers twice
    import multiprocessing as mp
    ctx = mp.get_context("spawn"); q_in, q_out, halt = ctx.Queue(), ctx.Queue(), ctx.Event()
    p = ctx.Process(target=_child, args=("fp8_decode", q_in, q_out, halt), daemon=True); p.start()
    msg = q_out.get(timeout=1800)
    if msg[0] != "ready": bad.append(f"twoproc child: {msg}")
    else:
        q_in.put(("run", 1.5 if not san else 5.0)); time.sleep(0.3)
        for j in range(2):
            pz.trigger(9_000_001); w = pz.wait(120_000)
            if w[0] <= 0 or pz.resp_hex()[0] != bytes(REC["B8_n9000001_resp"]).hex(): bad.append("twoproc trigger")
            time.sleep(0.05)
        time.sleep(0.2); halt.set()
        msg = q_out.get(timeout=1800); q_in.put(("stop",)); p.join(timeout=120)
        log(f"two processes: child {msg[0]}, child checksum same {msg[2] if msg[0] == 'done' else None}, steps {len(msg[1]) // 2 if msg[0] == 'done' else None}")
        if msg[0] != "done" or not msg[2]: bad.append("twoproc child result")
    err_any = int(pz.err[0].item())
    if err_any: bad.append(f"challenge error flag {err_any}")
    # green contexts: one challenge on a 16-SM partition (plain launch); last, as it may not be supported
    try:
        gc_c, gc_i, kc, ki = green_pair(16); s_c = gc_c.Stream()
        pzg = Pauser(region, B=8, mech="plain", stream=s_c.cuda_stream)
        pzg.trigger(9_000_001); w = pzg.wait(120_000); torch.cuda.synchronize()
        ts, _ = pzg.stamps(); nsg = np.unique(ts[:, 2]).size
        okg = w[0] > 0 and pzg.resp_hex()[0] == bytes(REC["B8_n9000001_resp"]).hex() and nsg <= kc
        log(f"green context {kc}/{ki} SMs: response ok {okg}, challenge ran on {nsg} SMs, main {(ts[:, 1].max() - ts[:, 0].min()) / 1e3:.1f} us")
        if not okg: bad.append("green")
    except Exception as ex:
        log(f"green context: not available ({type(ex).__name__}: {ex}); the green cell will not be run")
    bad += bad_vllm
    if bad:
        log(f"CHECK FAILED: {bad}"); sys.exit(1)
    log("CHECK PASSED")

# ------------------------------------------------------------------------------------------- API for a serving process
class ServePauser:
    """Challenge responder for a serving process. Same CUDA context as the inference engine.

        pz = ServePauser(region, B=8, mech="armwait")   # region: torch.uint8 CUDA tensor of finite-E4M3 filler,
                                                         # 128-B aligned, < 2^32 blocks of 128 B (see make_region)
        pz.arm()                                         # pre-arms the next challenge (no SM held for armwait)
        t = pz.trigger(nonce)                            # host CLOCK_MONOTONIC ns at entry and after the action
        r = pz.wait()                                    # spins on the host-mapped done word (bounded); returns
                                                         # response hex, per-SM latencies, challenge GPU times
        pz.arm()                                         # re-arm for the next challenge
        pz.close()                                       # disarm (releases the armed stream); call before exit
    mech: "armwait" (recommended), "armspin", "graph" or "plain". Calibrate (host <-> %globaltimer) with the GPU idle:
    pz.calibrate() (done in the constructor; repeat after long runs, drift is reported)."""
    def __init__(self, region, B=8, mech="armwait", calibrate=True):
        self.pz = Pauser(region, B=B, mech=mech)
        self.cal = self.pz.calibrate() if calibrate else None
        self.last = None

    def calibrate(self):
        self.cal = self.pz.calibrate(); return self.cal

    def arm(self): self.pz.arm()

    def trigger(self, nonce):
        t0, t1, seq = self.pz.trigger(nonce)
        self.last = (t0, nonce, seq)
        return dict(t_trigger_host_ns=t0, t_after_action_host_ns=t1, seq=seq)

    def wait(self, timeout_ms=10_000):
        w = self.pz.wait(timeout_ms)
        if w[0] <= 0: raise TimeoutError(f"challenge {self.last} not done after {timeout_ms} ms (err {w[2]})")
        resp, tdone, done = self.pz.resp_hex()
        t0 = self.last[0]
        out = dict(nonce=self.last[1], seq=self.last[2], response=resp, t_done_seen_host_ns=w[0],
                   host_trigger_to_done_seen_us=(w[0] - t0) / 1e3, err=int(w[2]))
        if self.pz.offset_ns is not None:
            ts, tend = self.pz.stamps()
            out.update(analyse(ts, tend, t0 + self.pz.offset_ns))
        return out

    def records(self): return self.pz.records()

    def close(self): self.pz.disarm()

# --------------------------------------------------------------------------------------------------------- main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "bench", "coop", "twoproc", "green", "dg"])
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--B", type=int, default=8)
    ap.add_argument("--mechs", default="plain,graph,armspin,armwait")
    ap.add_argument("--wl", default=",".join(WLS))
    ap.add_argument("--ks", default="5120,1280")
    ap.add_argument("--region_mib", type=int, default=48000)
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--carveout", type=int, default=None)   # revision 4e experiment: shared-memory carveout (percent)
    ap.add_argument("--mstep", type=int, default=1)         # dg: M scan step for the instance discovery
    ap.add_argument("--ntrig", type=int, default=12)        # dg: random latency triggers per instance-M and kernel
    ap.add_argument("--stop_on_fail", type=int, default=1)
    ap.add_argument("--suite", default="", choices=["", "dg"])  # check --suite dg: the DeepGEMM suite (as `dg`)
    a = ap.parse_args()
    if a.carveout is not None:
        CARVEOUT = a.carveout
        log(f"shared-memory carveout preference {a.carveout} % for cp_chal<8/16>, cp_leaf, cp_tree, cp_pgemm: "
            f"cudaFuncSetAttribute rc {ext().set_carveout(a.carveout)}")
    if a.cmd == "dg" or (a.cmd == "check" and a.suite == "dg"):
        import deepgemm_interruptible; deepgemm_interruptible.suite(a, sys.modules[__name__]); sys.exit(0)
    if a.cmd == "check": check()
    elif a.cmd == "bench": bench(a)
    elif a.cmd == "coop": coop(a)
    elif a.cmd == "twoproc": twoproc(a)
    elif a.cmd == "green":
        if a.ks == "5120,1280": a.ks = "16,32"
        green(a)

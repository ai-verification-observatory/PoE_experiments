# serve_challenge (serving study; cr_serve in the result rows): the lane chain's mode-15 memory challenge
# (memory_challenges/lane_chain, frozen source 5f6bbcf5343c) answered over the network by a prover-side responder inside
# a busy vLLM serving process on one H100 (README.md). Runs under the vLLM 0.34.0 venv <POE_VLLM_VENV> (re-execs itself
# there; the environment, and with it compute-sanitizer's injection, is kept for every child process).
# From the repository root (PYTHONPATH=.):
#   python memory_challenges/serving/serve_challenge.py check     bring-up (run it first, optionally under
#                                                compute-sanitizer with HK_SANITIZE=1): challenge kernel, graph and UDP
#                                                path (uncached allocator), then small vLLM runs (Qwen3-1.7B-FP8 and the
#                                                32B architecture with 2 layers, the measurement's flags) with the
#                                                responder inside the engine core
#   python memory_challenges/serving/serve_challenge.py idle --remote HOST:PORT     responder without vLLM (GPU idle),
#                                                verifier phases
#   python memory_challenges/serving/serve_challenge.py serve --remote HOST:PORT    vLLM serving Qwen3-32B-FP8 +
#                                                responder in the engine core; idle phases, then busy phases under a
#                                                steady corpus load
#   python memory_challenges/serving/serve_challenge.py verify RUN [RUN ...]       recompute every logged challenge on
#                                                this GPU, compare the saved lane records bit for bit, host-replay lanes
# CPU-only helpers (no GPU code, not part of module_hash): serve_verifier.py (UDP verifier / agent), serve_load.py
# (load client), serve_analyze.py, serve_ab.py, serve_tables.py (tables).
import os, sys, json, time, glob, hashlib, socket, struct, subprocess, signal, random, threading
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))

def _placeholder(name, what):
    # a machine-specific location (README.md, "Placeholders"): an environment variable with no default
    v = os.environ.get(name)
    if not v: raise SystemExit(f"{name} is not set. It must point to {what}; see 'Placeholders' in README.md.")
    return v

VENV = _placeholder("POE_VLLM_VENV", "the root of a Python 3.12 venv with vllm==0.34.0 (torch 2.14.0+cu130)")
VPY = f"{VENV}/bin/python"
PIP_CUDA = f"{VENV}/lib/python3.12/site-packages/nvidia/cu13"     # the vLLM venv's CUDA toolkit (pip nvcc 13.5.37)
TOOLKIT = f"{HERE}/build/serve/cuda_home"                       # overlay of PIP_CUDA, made by cuda_home_overlay()

def cuda_home_overlay():
    # The pip toolkit ships only versioned libraries (libcudart.so.13, libnvrtc.so.13) in lib/, and no lib64/, so
    # FlashInfer's JIT link (-L$CUDA_HOME/lib64 -lcudart -lnvrtc) and torch's load_inline (-lcudart) fail.
    # The overlay links bin, include, nvvm, cccl to PIP_CUDA; lib/ holds links to every PIP_CUDA/lib file plus the
    # unversioned names; lib64 -> lib. Nothing in the venv is changed. Built in a temp dir and renamed (atomic).
    if os.path.isdir(f"{TOOLKIT}/lib64"): return
    tmp = f"{TOOLKIT}.tmp{os.getpid()}"; os.makedirs(f"{tmp}/lib")
    for d in ("bin", "include", "nvvm", "cccl"): os.symlink(f"{PIP_CUDA}/{d}", f"{tmp}/{d}")
    names = os.listdir(f"{PIP_CUDA}/lib")
    for n in names: os.symlink(f"{PIP_CUDA}/lib/{n}", f"{tmp}/lib/{n}")
    for n in names:
        if ".so." in n and not n.startswith("libnvrtc-builtins"):
            base = n.split(".so.")[0] + ".so"
            if not os.path.lexists(f"{tmp}/lib/{base}"): os.symlink(f"{PIP_CUDA}/lib/{n}", f"{tmp}/lib/{base}")
    os.symlink("lib", f"{tmp}/lib64")
    try: os.rename(tmp, TOOLKIT)
    except OSError:
        import shutil; shutil.rmtree(tmp, ignore_errors=True)
        if not os.path.isdir(f"{TOOLKIT}/lib64"): raise

if __name__ == "__main__" and os.path.realpath(sys.prefix) != os.path.realpath(VENV):
    os.makedirs(os.path.dirname(TOOLKIT), exist_ok=True); cuda_home_overlay()
    os.environ["CUDA_HOME"] = TOOLKIT
    os.environ["PATH"] = f"{VENV}/bin:{TOOLKIT}/bin:" + os.environ.get("PATH", "")
    os.execv(VPY, [VPY, os.path.abspath(__file__)] + sys.argv[1:])
sys.path.insert(0, HERE)
if REPO not in sys.path: sys.path.insert(1, REPO)               # common/ (placeholders)
os.environ["TZ"] = "Europe/Berlin"; time.tzset()                 # log times in CET
import numpy as np

BUILD = f"{HERE}/build/serve"
OUT = f"{HERE}/results/serve"
JOB = os.environ.get("SLURM_JOB_ID", "local")
# the local snapshots (under <POE_MODEL_CACHE>) of the served model and of the bring-up model; measured with the
# snapshots aa55da1ecc13 (Qwen3-32B-FP8) and 1641e6c1b620 (Qwen3-1.7B-FP8)
MODELS = {"32b": "Qwen/Qwen3-32B-FP8", "1.7b": "Qwen/Qwen3-1.7B-FP8"}
def model_path(kind):
    from common import paths
    return paths.snapshot(MODELS["1.7b" if kind == "1.7b" else "32b"])
GiB, MiB = 2 ** 30, 2 ** 20
REGION_BYTES = 16 * GiB          # challenge region (>= 16 GB asked): 134,217,728 blocks of 128 B
FILL_SEED = 20261206
S_ROUNDS = 600
BS = (16, 8)
M32, M64 = (1 << 32) - 1, (1 << 64) - 1
# vLLM serving configuration: identical for the 1.7B bring-up and the 32B measurement except the model and the memory
# share (the 32B leaves REGION_BYTES + ~3 GB; the 1.7B run needs less)
SERVE_FLAGS = ["--attention-backend", "FLASH_ATTN", "--max-model-len", "4096", "--max-num-seqs", "96",
               "--max-num-batched-tokens", "8192", "--generation-config", "auto",
               "--compilation-config", json.dumps({"cudagraph_mode": "FULL_AND_PIECEWISE",
                                                   "cudagraph_capture_sizes": [1, 2, 4, 8, 16, 32, 48, 64, 96, 128]})]
GPU_UTIL = {"32b": "0.76", "1.7b": "0.45", "32b-2l": "0.45"}
# bring-up of the 32B architecture at its real per-layer shapes: Qwen3-32B-FP8's config with
# 2 decoder layers, dummy weights (vLLM's dummy loader: random finite FP8 values; kernel paths do not depend on values),
# otherwise the measurement's flags. Covers every (N, K) of the 32B's FP8 GEMMs (DeepGEMM / FlashInfer instances), its
# attention shapes, the Inductor/Triton kernels at its hidden sizes, the capture sizes and the served M range.
EXTRA_ARGS = {"32b-2l": ["--hf-overrides", json.dumps({"num_hidden_layers": 2}), "--load-format", "dummy"]}
BASE_ENV = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "VLLM_NO_USAGE_STATS": "1",
            "DO_NOT_TRACK": "1", "VLLM_DO_NOT_TRACK": "1", "VLLM_USE_FLASHINFER_SAMPLER": "0", "VLLM_PLUGINS": "serve_challenge",
            "VLLM_LOGGING_LEVEL": "INFO", "TOKENIZERS_PARALLELISM": "false"}

def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)

# ------------------------------------------------------------------------------------------------- extension
CPP_DECL = r"""
#include <vector>
#include <string>
int64_t crs_alloc(int64_t nbytes);
void crs_free(int64_t p);
std::vector<int64_t> crs_meminfo();
void crs_fill_region(int64_t p, int64_t nbytes, int64_t seed);
std::vector<int64_t> crs_region_sum(int64_t p, int64_t nbytes);
torch::Tensor crs_region_view(int64_t p, int64_t nbytes);
int64_t crs_init(int64_t region, int64_t nbytes, int64_t lanes, int64_t S, std::vector<int64_t> Bs, int64_t dev);
void crs_destroy();
std::vector<int64_t> crs_run(int64_t B, int64_t nonce);
torch::Tensor crs_records(int64_t B);
std::vector<int64_t> crs_cta(int64_t B);
std::vector<int64_t> crs_calibrate_now(int64_t n);
int64_t crs_start(int64_t port, std::string bind, std::string prefix, int64_t save_every);
void crs_stop();
int64_t crs_dump(std::string prefix);
std::string crs_error();
std::vector<int64_t> crs_info();
void crs_direct(int64_t B, int64_t trace, int64_t base, int64_t nblk, int64_t S, int64_t lanes, int64_t out, int64_t dig,
                int64_t tr, int64_t err, int64_t optrace, int64_t smap, int64_t cvs, int64_t cvs2, int64_t resp,
                int64_t nchunks, int64_t L, int64_t nonce, int64_t scratch);
void crs_hash_buf(int64_t msg, int64_t L, int64_t nonce, int64_t cvs, int64_t cvs2, int64_t resp, int64_t scratch);
std::vector<int64_t> crs_ring_init(int64_t n);
void crs_ring_stamp(int64_t stream, int64_t slot);
"""
FUNCS = ["crs_alloc", "crs_free", "crs_meminfo", "crs_fill_region", "crs_region_sum", "crs_region_view", "crs_init",
         "crs_destroy", "crs_run", "crs_records", "crs_cta", "crs_calibrate_now", "crs_start", "crs_stop", "crs_dump",
         "crs_error", "crs_info", "crs_direct", "crs_hash_buf", "crs_ring_init", "crs_ring_stamp"]
SRC_FILES = ["serve_challenge_kernels.cuh", "serve_challenge_glue.cuh", "serve_challenge_bind.cuh"]

def cuda_src():
    return '#include "%s/serve_challenge_bind.cuh"\n' % HERE

def source_tag():
    h = hashlib.sha1((CPP_DECL + cuda_src()).encode())
    for f in SRC_FILES: h.update(open(f"{HERE}/{f}", "rb").read())
    return h.hexdigest()[:10]

_ext = None
def ext():
    global _ext
    if _ext is None:
        cuda_home_overlay(); os.environ.setdefault("CUDA_HOME", TOOLKIT)
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
        from torch.utils.cpp_extension import load_inline
        tag = source_tag(); bdir = f"{BUILD}/{tag}"; os.makedirs(bdir, exist_ok=True)
        t0 = time.time()
        _ext = load_inline(name=f"serve_challenge_ext_{tag}", cpp_sources=CPP_DECL, cuda_sources=cuda_src(), functions=FUNCS,
                           extra_cuda_cflags=["-O3", "-std=c++20"], extra_ldflags=[f"-L{TOOLKIT}/lib"], build_directory=bdir,
                           verbose=False)
        log(f"extension {tag} ready ({time.time() - t0:.0f} s)")
    return _ext

def toolchain():
    import torch
    nv = subprocess.run([f"{os.environ.get('CUDA_HOME', TOOLKIT)}/bin/nvcc", "--version"], capture_output=True, text=True).stdout.strip().splitlines()
    import vllm
    return dict(torch=torch.__version__, torch_cuda=torch.version.cuda, nvcc=nv[-1] if nv else "?", vllm=vllm.__version__,
                python=sys.version.split()[0], cuda_home=os.environ.get("CUDA_HOME"))

# ------------------------------------------------------------------------------------------------- module hash
MODULE_FILES = ["serve_challenge.py", "serve_challenge_bind.cuh", "serve_challenge_glue.cuh", "serve_challenge_kernels.cuh",
                "serve_challenge_ref.py", "serve_vllm_hooks.py"]

def module_hash():
    # sha256 over the module's files in this order, recorded in every run row (the published rows hold the hash of the
    # private files that produced them, cr_serve bde1d44e / 5dffb707 / 9ad549e4; README.md lists the differences)
    hs = hashlib.sha256()
    for f in MODULE_FILES:
        with open(f"{HERE}/{f}", "rb") as fh: hs.update(fh.read())
    return hs.hexdigest()

# ------------------------------------------------------------------------------------------------- GPU helpers
def gpu_info():
    import torch
    p = torch.cuda.get_device_properties(0)
    q = "name,pci.bus_id,uuid,memory.total,memory.used,utilization.gpu,power.draw,power.limit,clocks.sm,driver_version"
    try: smi = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    except Exception as e: smi = f"nvidia-smi failed: {e}"
    return dict(torch_name=p.name, sms=p.multi_processor_count, uuid=str(p.uuid), nvidia_smi=smi,
                cuda_visible=os.environ.get("CUDA_VISIBLE_DEVICES"))

def lanes_default():
    import torch
    return 32 * torch.cuda.get_device_properties(0).multi_processor_count     # 32 warps/SM: 4224 lanes on the H100

def resp_hex(words):
    return b"".join(int(w & M32).to_bytes(4, "little") for w in words).hex()

class Region:
    # a cudaMalloc'd challenge region (outside torch's allocator), filled by crs_fill
    def __init__(self, nbytes, seed=FILL_SEED):
        e = ext(); self.nbytes, self.seed = nbytes, seed
        self.ptr = e.crs_alloc(nbytes)
        e.crs_fill_region(self.ptr, nbytes, seed)
        s, nan = e.crs_region_sum(self.ptr, nbytes)
        self.sum = s & M64; self.nan = nan
        assert nan == 0, f"filler produced {nan} NaN codes"
    def view(self): return ext().crs_region_view(self.ptr, self.nbytes)
    def free(self):
        if self.ptr: ext().crs_free(self.ptr); self.ptr = 0

class Direct:
    # torch buffers for one direct (non-graph) launch geometry; trace: every block index + op outputs of `sample`
    def __init__(self, region, B, S, lanes, trace=False, sample=None):
        import torch
        dev = "cuda"
        self.region, self.B, self.S, self.lanes, self.trace = region, B, S, lanes, trace
        self.nblk = region.nbytes // 128
        self.out = torch.zeros(lanes, dtype=torch.int64, device=dev)
        self.dig = torch.zeros(lanes * 2, dtype=torch.int64, device=dev); self.L = lanes * 16
        self.nchunks = -(-self.L // 1024); self.groups = -(-self.nchunks // 1024)
        self.cvs = torch.zeros(self.nchunks * 8, dtype=torch.int32, device=dev)
        self.cvs2 = torch.zeros(max(1, self.groups) * 8, dtype=torch.int32, device=dev)
        self.resp = torch.zeros(8, dtype=torch.int32, device=dev)
        self.tr = torch.zeros(lanes * S * B if trace else 1, dtype=torch.int32, device=dev)
        self.err = torch.zeros(4, dtype=torch.int32, device=dev)
        self.scratch = torch.zeros(16 + 2 * ((lanes + 7) // 8), dtype=torch.int64, device=dev)
        self.sample = np.array(sample if (trace and sample is not None) else [], dtype=np.int64)
        smap = np.full(lanes, -1, np.int32); smap[self.sample] = np.arange(self.sample.size, dtype=np.int32)
        self.smap = torch.from_numpy(smap).to(dev)
        self.optrace = torch.zeros(max(4, self.sample.size * S * 128), dtype=torch.int32, device=dev)
    def run(self, nonce):
        ext().crs_direct(self.B, int(self.trace), self.region.ptr, self.nblk, self.S, self.lanes, self.out.data_ptr(),
                         self.dig.data_ptr(), self.tr.data_ptr(), self.err.data_ptr(), self.optrace.data_ptr(),
                         self.smap.data_ptr(), self.cvs.data_ptr(), self.cvs2.data_ptr(), self.resp.data_ptr(),
                         self.nchunks, self.L, nonce, self.scratch.data_ptr())
    def outputs(self):
        out = self.out.cpu().numpy().view(np.uint64).copy()
        rec = self.dig.cpu().numpy().view(np.uint64).reshape(self.lanes, 2).copy()
        resp = self.resp.cpu().numpy().view(np.uint32).tobytes().hex()
        return out, rec, resp
    def traces(self): return self.tr.cpu().numpy().view(np.uint32).reshape(self.lanes, self.S, self.B)
    def error(self): return int(self.err[0].item()) & M32
    def stamps(self):
        sc = self.scratch.cpu().numpy().view(np.uint64)
        return sc[8:16].copy(), sc[16:16 + 2 * ((self.lanes + 7) // 8)].reshape(-1, 2).copy()

def verify_direct(tr, ch, nonce):
    # the lane chain's verify_top for mode 15 on serve_challenge's direct launches: tr = trace launch (all addresses, op
    # outputs of tr.sample), ch = plain launch, same nonce; host replay (serve_challenge_ref.replay_top, verbatim from
    # lane_chain.py)
    import serve_challenge_ref as R
    sel = tr.sample; nl = sel.size
    optr = tr.optrace.cpu().numpy().view(np.uint32)[: nl * tr.S * 128].reshape(nl, tr.S, 1, 32, 4)
    r = R.replay_top(tr.region.view(), tr.nblk, sel, 15, tr.B, tr.S, 8, nonce, optr)
    o1, o2 = tr.outputs(), ch.outputs(); bad = []
    if not np.array_equal(tr.traces()[sel], r["addrs"]): bad.append("addresses")
    if not np.array_equal(o1[0][sel], r["out"]): bad.append("outputs")
    if not np.array_equal(o1[1][sel], r["dig"]): bad.append("lane records")
    if not (np.array_equal(o1[0], o2[0]) and np.array_equal(o1[1], o2[1]) and o1[2] == o2[2]): bad.append("trace != plain kernel")
    if o1[2] != R.response_ref(nonce, o1[1]): bad.append("response(gpu records)")
    if nl == tr.lanes and o1[2] != R.response_ref(nonce, r["dig"]): bad.append("response(replayed records)")
    if not r["fp_err"] <= R.TOP_TOL: bad.append(f"fp error {r['fp_err']:.3g}")
    for c in (tr, ch):
        if c.error(): bad.append(f"error flag {c.error()}")
    return bad, dict(fp_err=r["fp_err"], lanes_replayed=int(nl), addresses_checked=int(nl * tr.S * tr.B))

class Responder:
    # the graph responder (C++ state in the extension): region + one graph per B on the highest-priority stream
    def __init__(self, region, lanes, S=S_ROUNDS, Bs=BS):
        import torch
        self.region, self.lanes, self.S, self.Bs = region, lanes, S, list(Bs)
        ext().crs_init(region.ptr, region.nbytes, lanes, S, self.Bs, torch.cuda.current_device())
        inf = ext().crs_info(); self.info = {}
        for i, B in enumerate(self.Bs):
            b, regs, local, nb, grid = inf[5 * i: 5 * i + 5]
            self.info[B] = dict(regs=regs, local_bytes=local, ctas_per_sm=nb, grid=grid)
        self.info["priority_greatest"], self.info["priority_least"] = inf[-2], inf[-1]
        self.port = None
    def run(self, B, nonce):
        r = ext().crs_run(B, nonce)
        return dict(resp=resp_hex(r[:8]), ts=[x & M64 for x in r[8:16]], launch0=r[16], launch1=r[17], seen=r[18], lid=r[19])
    def records(self, B): return ext().crs_records(B).numpy().view(np.uint64).copy()
    def start(self, port, bind, prefix, save_every):
        self.port = ext().crs_start(port, bind, prefix, save_every); return self.port
    def stop(self): ext().crs_stop()
    def dump(self, prefix): return ext().crs_dump(prefix)
    def destroy(self): ext().crs_destroy()

# ------------------------------------------------------------------------------------------------- dump files
LOG_COLS = ["lid", "phase", "seq", "type", "B", "nonce", "rx_kernel", "rx_user", "launch0", "launch1", "seen", "tx0", "tx1",
            "status", "r0", "r1", "r2", "r3", "g_begin", "g_first_start", "g_last_start", "g_unused3", "g_unused4",
            "g_leaf", "g_end", "g_err"]

def read_dump(prefix):
    lg = np.fromfile(prefix + "_log.u64", dtype=np.uint64).reshape(-1, len(LOG_COLS))
    cal = np.fromfile(prefix + "_cal.u64", dtype=np.uint64).reshape(-1, 3)
    cta_raw = np.fromfile(prefix + "_cta.u64", dtype=np.uint64)
    cta, i = {}, 0
    while i < cta_raw.size:
        lid, g = int(cta_raw[i]), int(cta_raw[i + 1]); cta[lid] = cta_raw[i + 2: i + 2 + 2 * g].reshape(g, 2); i += 2 + 2 * g
    raw = np.fromfile(prefix + "_rec.bin", dtype=np.uint8); recs, i = {}, 0
    while i < raw.size:
        lid, B, L = (int(x) for x in raw[i:i + 24].view(np.uint64)); recs[lid] = (B, raw[i + 24: i + 24 + L].view(np.uint64).reshape(-1, 2).copy()); i += 24 + L
    return lg, cal, cta, recs

def row_resp_hex(row):
    return b"".join(int(row[LOG_COLS.index(f"r{i}")]).to_bytes(8, "little") for i in range(4)).hex()

# ------------------------------------------------------------------------------------------------- vLLM side
def plugin_site():
    # a dist-info that registers serve_vllm_hooks:register as a vllm.general_plugins entry point (on PYTHONPATH only,
    # nothing is installed into the venv)
    d = f"{BUILD}/plugin_site"; di = f"{d}/serve_challenge_plugin-0.1.dist-info"; os.makedirs(di, exist_ok=True)
    open(f"{di}/METADATA", "w").write("Metadata-Version: 2.1\nName: serve-challenge-plugin\nVersion: 0.1\n")
    open(f"{di}/entry_points.txt", "w").write("[vllm.general_plugins]\nserve_challenge = serve_vllm_hooks:register\n")
    open(f"{di}/RECORD", "w").write("")
    return d

def start_in_engine(worker):
    # called in vLLM's engine-core process after its warm-up and CUDA-graph capture (serve_vllm_hooks patches
    # Worker.compile_or_warm_up_model): allocates the region with cudaMalloc, builds the graphs, starts the native
    # responder thread on CRS_PORT and writes CRS_RUN_DIR/ready_<pid>.json (or error_<pid>.json)
    import torch
    rd = os.environ["CRS_RUN_DIR"]; pid = os.getpid()
    try:
        free0 = ext().crs_meminfo()
        region = Region(int(os.environ.get("CRS_REGION_BYTES", REGION_BYTES)))
        rs = Responder(region, lanes_default())
        for B in rs.Bs: rs.run(B, 1 + B)                   # one warm launch per graph
        port = rs.start(int(os.environ.get("CRS_PORT", "0")), "0.0.0.0", f"{rd}/resp_{pid}", int(os.environ.get("CRS_SAVE_EVERY", "4")))
        free1 = ext().crs_meminfo()
        info = dict(pid=pid, port=port, region_bytes=region.nbytes, region_sum=f"{region.sum:#018x}", seed=region.seed,
                    lanes=rs.lanes, S=rs.S, Bs=rs.Bs, info={str(k): v for k, v in rs.info.items()}, free_before=free0,
                    free_after=free1, gpu=gpu_info(), toolchain=toolchain(), time=time.strftime("%H:%M:%S"))
        worker._crs_keep = (region, rs)
        import serve_vllm_hooks
        serve_vllm_hooks.activate(rd, ext())                  # step timeline (stamp ring) from here on
        info["steps"] = serve_vllm_hooks.STATE is not None; info["carveout"] = int(os.environ.get("CRS_CARVEOUT", "100"))
        json.dump(info, open(f"{rd}/ready_{pid}.json.tmp", "w")); os.replace(f"{rd}/ready_{pid}.json.tmp", f"{rd}/ready_{pid}.json")
        log(f"serve_challenge responder ready in the engine core: port {port}, free memory {free1[0] / GiB:.1f} GiB")
    except Exception as e:
        json.dump(dict(pid=pid, error=repr(e)), open(f"{rd}/error_{pid}.json", "w"))
        log(f"serve_challenge responder FAILED in the engine core: {e!r}")

def vllm_env(run_dir, region_bytes, save_every, strip_uncached):
    env = dict(os.environ); env.update(BASE_ENV)
    env["PYTHONPATH"] = ":".join([HERE, plugin_site()] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    env.update(CRS_RESPONDER="1", CRS_RUN_DIR=run_dir, CRS_REGION_BYTES=str(region_bytes), CRS_PORT="0", CRS_SAVE_EVERY=str(save_every))
    if strip_uncached: env.pop("PYTORCH_NO_CUDA_MEMORY_CACHING", None)   # vLLM's CUDA-graph capture needs the caching allocator
    if os.environ.get("HK_SANITIZE") == "1": env.update(CRS_TIMEOUT_S="900", CRS_NOCAL="1")   # no launches from the
    return env                                                                    # responder thread while vLLM steps run

def allocator_env_ok(env):
    # vLLM's vendored DeepGEMM sm90_fp8_gemm_1d2d over-reads 640 B of a 628-B buffer at N 10240 / K 5120 (memcheck, uncached
    # allocator; harmless inside torch's cached blocks): vLLM at full speed only with the default caching allocator
    return not env.get("PYTORCH_NO_CUDA_MEMORY_CACHING") and not env.get("PYTORCH_CUDA_ALLOC_CONF")

def start_vllm(model, kind, run_dir, http_port, region_bytes=REGION_BYTES, save_every=4, extra_env=None):
    env = vllm_env(run_dir, region_bytes, save_every, strip_uncached=os.environ.get("HK_SANITIZE") == "1")
    if extra_env: env.update(extra_env)
    if os.environ.get("HK_SANITIZE") != "1" and not allocator_env_ok(env):
        raise SystemExit("serve_challenge: REFUSED to start vLLM at full speed with PYTORCH_NO_CUDA_MEMORY_CACHING or PYTORCH_CUDA_ALLOC_CONF set")
    cmd = [VPY, "-m", "vllm.entrypoints.cli.main", "serve", model, "--served-model-name", "m", "--host", "127.0.0.1",
           "--port", str(http_port), "--gpu-memory-utilization", GPU_UTIL[kind]] + SERVE_FLAGS + EXTRA_ARGS.get(kind, [])
    log("vLLM:", " ".join(cmd))
    p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=run_dir, start_new_session=True)
    # tee: the server's output (and compute-sanitizer's reports for its processes) goes to the job log and to a file
    def tee(src, path):
        with open(path, "wb") as f:
            for line in iter(src.readline, b""):
                f.write(line); f.flush(); sys.stdout.buffer.write(b"[vllm] " + line); sys.stdout.flush()
    threading.Thread(target=tee, args=(p.stdout, f"{run_dir}/vllm_server.log"), daemon=True).start()
    return p, cmd

def http_get(url, timeout=5):
    import urllib.request
    with urllib.request.urlopen(url, timeout=timeout) as r: return r.status, r.read().decode()

def wait_ready(proc, run_dir, http_port, timeout_s, need_ready=True):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None: raise RuntimeError(f"vLLM exited with {proc.returncode} (see vllm_server.log)")
        errs = glob.glob(f"{run_dir}/error_*.json")
        if errs: raise RuntimeError(f"responder failed in the engine core: {open(errs[0]).read()}")
        ready = glob.glob(f"{run_dir}/ready_*.json")
        try: ok = http_get(f"http://127.0.0.1:{http_port}/health")[0] == 200
        except Exception: ok = False
        if ok and (ready or not need_ready): return (json.load(open(ready[0])) if ready else None), time.time() - t0
        time.sleep(2)
    raise RuntimeError(f"vLLM not ready after {timeout_s} s")

def stop_proc(p, sig=signal.SIGINT, timeout=120):
    # the signal to the main process only (vLLM's API server then shuts its engine core down cleanly, so that
    # compute-sanitizer prints every process's summary); the whole group is killed only after the timeout
    if p is None or p.poll() is not None: return
    p.send_signal(sig)
    try: p.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        try: os.killpg(p.pid, signal.SIGKILL)
        except Exception: p.kill()
        p.wait()

def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p

# ------------------------------------------------------------------------------------------------- verifier agents
class Agent:
    # TCP control connection to a verifier agent (serve_verifier.py agent): JSON lines, one per command
    def __init__(self, host, port, name, timeout_s=600):
        self.name = name; t0 = time.time(); last = None
        while time.time() - t0 < timeout_s:
            try:
                self.s = socket.create_connection((host, port), timeout=10); break
            except OSError as e:
                last = e; time.sleep(3)
        else:
            raise RuntimeError(f"agent {name} at {host}:{port} not reachable: {last}")
        self.s.settimeout(3600); self.f = self.s.makefile("rwb")    # one phase takes < 3 min; bounded anyway
        self.hello = self.cmd(dict(cmd="hello"))
    def cmd(self, d):
        self.f.write((json.dumps(d) + "\n").encode()); self.f.flush()
        line = self.f.readline()
        if not line: raise RuntimeError(f"agent {self.name} closed the connection")
        return json.loads(line)
    def close(self):
        try: self.cmd(dict(cmd="bye"))
        except Exception: pass
        self.s.close()

def start_local_agent(run_dir):
    port = free_port()
    p = subprocess.Popen([VPY, f"{HERE}/serve_verifier.py", "agent", "--bind", "127.0.0.1", "--port", str(port),
                          "--max-seconds", "7200"], stdout=open(f"{run_dir}/agent_loopback.log", "w"), stderr=subprocess.STDOUT)
    return p, Agent("127.0.0.1", port, "loopback", timeout_s=60)

def run_phase(agent, ph, target_host, port, run_dir):
    t0 = time.time()
    r = agent.cmd(dict(cmd="run", host=target_host, port=port, **ph))
    rows = r.pop("rows", [])
    with open(f"{run_dir}/phase_{ph['phase']:02d}_{agent.name}.jsonl", "w") as f:
        for x in rows: f.write(json.dumps(x) + "\n")
    r.update(phase=ph["phase"], where=agent.name, t_start=t0, t_end=time.time(), n_rows=len(rows))
    ok = sum(1 for x in rows if x.get("ok")); r["n_ok"] = ok
    log(f"phase {ph['phase']:2d} {agent.name:8s} {ph['kind']:9s} B={ph.get('B', 0):2d}: {ok}/{len(rows)} ok, "
        f"rtt median {r.get('rtt_median_us', float('nan')):.1f} us, p99 {r.get('rtt_p99_us', float('nan')):.1f} us")
    return r

def send_ctrl(port, typ, host="127.0.0.1", timeout=10.0):
    # 'D' (dump) or 'Q' (stop) to a responder; returns the status word of the reply
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.settimeout(timeout)
    s.sendto(struct.pack("<IIQQIIQ", 0x43525356, ord(typ), 0, 0, 0, 999, 0), (host, port))
    try:
        d, _ = s.recvfrom(4096); return struct.unpack_from("<IIQQII", d)[5]
    except socket.timeout:
        return -1
    finally: s.close()

def phase_plan(n_chal, n_ping, mean_ms, wheres, first_id, Bs=BS):
    ph, i = [], first_id
    for w in wheres:
        ph.append(dict(phase=i, kind="ping", B=0, n=n_ping, mean_ms=100.0, where=w)); i += 1
    for B in Bs:
        for w in wheres:
            ph.append(dict(phase=i, kind="challenge", B=B, n=n_chal, mean_ms=mean_ms, where=w)); i += 1
    return ph

def node_ip(peer=None):
    # this node's address on the route to the remote verifier (the address the remote agent sends its challenges to);
    # a UDP connect sends no packet. Without a remote verifier, any routable address (TEST-NET-1) picks the interface.
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try: s.connect((peer or "192.0.2.1", 9)); return s.getsockname()[0]
    finally: s.close()

# ------------------------------------------------------------------------------------------------- check (bring-up)
def check(challenge_only=False):
    import torch
    import serve_challenge_ref as R
    import serve_verifier as VF
    h0 = module_hash()
    san = os.environ.get("HK_SANITIZE") == "1"
    log(f"BRINGUP serve_challenge hash {h0[:12]} (source tag {source_tag()}), sanitizer pass: {san}, "
        f"PYTORCH_NO_CUDA_MEMORY_CACHING={os.environ.get('PYTORCH_NO_CUDA_MEMORY_CACHING')}")
    rd = f"{OUT}/{JOB}_check{'_co' if challenge_only else ''}{'_san' if san else ''}"; os.makedirs(rd, exist_ok=True)
    if san: os.environ["CRS_TIMEOUT_S"] = "900"                    # memcheck runs the challenge far slower
    tc = toolchain(); log(f"toolchain {tc}"); log(f"GPU {gpu_info()}")
    assert R.core_b3.test_vectors(), "numpy BLAKE3 fails the official vectors"
    e = ext()
    # 1. response-hash wrappers on buffers of 16 B .. 1500 KiB (one to two tree levels) against the numpy BLAKE3
    n = 0
    for L in (16, 32, 1024, 1056, 4096 + 32, 33 * 1024 + 48, 64 * 1024, 4224 * 16, 1024 * 1024, 1024 * 1024 + 32, 1500 * 1024):
        words = torch.randint(-2 ** 31, 2 ** 31, (L // 4,), dtype=torch.int32, device="cuda")
        nch = -(-L // 1024); grp = -(-nch // 1024)
        cvs = torch.zeros(nch * 8, dtype=torch.int32, device="cuda"); cvs2 = torch.zeros(grp * 8, dtype=torch.int32, device="cuda")
        resp = torch.zeros(8, dtype=torch.int32, device="cuda"); sc = torch.zeros(4, dtype=torch.int64, device="cuda")
        for nonce in (3, -7):
            e.crs_hash_buf(words.data_ptr(), L, nonce, cvs.data_ptr(), cvs2.data_ptr(), resp.data_ptr(), sc.data_ptr())
            got = resp.cpu().numpy().view(np.uint32).tobytes().hex()
            ref = R.core_b3.blake3_keyed(R.keys(nonce)["kw"], words.cpu().numpy().view(np.uint8))
            assert got == ref, ("hash wrappers", L, nonce, got, ref); n += 1
    log(f"response-hash wrappers equal the numpy BLAKE3 on {n} buffers (16 B .. 1500 KiB)")
    # 2. filler: 4.5 GiB region (byte offsets past 2^32), deterministic, finite E4M3 only
    reg = Region(4 * GiB + 512 * MiB)
    reg2 = Region(1 * GiB); s1 = e.crs_region_sum(reg2.ptr, reg2.nbytes); e.crs_fill_region(reg2.ptr, reg2.nbytes, FILL_SEED)
    s2 = e.crs_region_sum(reg2.ptr, reg2.nbytes); assert s1 == s2 and s1[1] == 0, ("filler not deterministic", s1, s2)
    b = reg2.view()[:4096].cpu().numpy().view(np.uint8)
    assert not np.isin(b, [0x7F, 0xFF]).any() and len(np.unique(b)) == 254, "filler codes"
    reg2.free()
    log(f"filler: 4.5 GiB region sum {reg.sum:#018x}, 0 NaN codes, refill identical, 254 distinct codes")
    # 3. direct launches, small cases, every lane traced and replayed (as the lane chain's check, mode 15)
    worst, nl_tot, addrs = 0.0, 0, 0
    for B in BS:
        for lanes, S in ((1, 4), (13, 8), (40, 4), (3, 36), (2, 600)):
            nonce = 90000 + 13 * nl_tot
            tr = Direct(reg, B, S, lanes, trace=True, sample=np.arange(lanes)); tr.run(nonce)
            ch = Direct(reg, B, S, lanes); ch.run(nonce)
            bad, inf = verify_direct(tr, ch, nonce)
            o1 = ch.outputs(); ch.run(nonce); o2 = ch.outputs()
            if not (np.array_equal(o1[0], o2[0]) and np.array_equal(o1[1], o2[1]) and o1[2] == o2[2]): bad.append("repeat differs")
            st, cta = ch.stamps()
            if not (0 < st[1] <= st[2] and (cta[:, 0] >= st[1]).all() and (cta[:, 0] <= st[2]).all()): bad.append(f"stamps {st}")
            if bad: log(f"FAIL direct B={B} lanes={lanes} S={S}: {bad}"); raise SystemExit(1)
            worst = max(worst, inf["fp_err"]); nl_tot += 1; addrs += inf["addresses_checked"]
            del tr, ch
        log(f"direct B={B}: small cases agree with the host replay (fp error max so far {worst:.3g} of sum|a k|)")
    # 4. measurement geometry (4224 lanes), S = 4 and S = 600, sampled lanes replayed
    lanes = lanes_default()
    for B in BS:
        for S in (4, S_ROUNDS):
            nonce = 95000 + 7 * B + S; sel = R.sample_lanes(lanes, seed=nonce)
            tr = Direct(reg, B, S, lanes, trace=True, sample=sel); tr.run(nonce)
            ch = Direct(reg, B, S, lanes); ch.run(nonce)
            bad, inf = verify_direct(tr, ch, nonce)
            if bad: log(f"FAIL geometry B={B} S={S}: {bad}"); raise SystemExit(1)
            worst = max(worst, inf["fp_err"]); addrs += inf["addresses_checked"]
            log(f"geometry {lanes} lanes B={B} S={S}: {sel.size} lanes replayed ({inf['addresses_checked']} addresses)")
            del tr, ch
    torch.cuda.empty_cache()
    # 5. graph path (the responder's) on the 4.5 GiB region: = direct launch bit for bit, = host BLAKE3 of the records
    rs = Responder(reg, lanes); log(f"graphs ready: {rs.info}")
    for B in BS:
        if rs.info[B]["local_bytes"] != 0: log(f"NOTE: crs_main B={B} uses {rs.info[B]['local_bytes']} B local memory (lane chain: 0)")
        for nonce in (123456789 + B, -5 - B):
            g = rs.run(B, nonce); rec = rs.records(B)
            ch = Direct(reg, B, S_ROUNDS, lanes); ch.run(nonce); out, rec2, resp2 = ch.outputs()
            bad = []
            if not np.array_equal(rec, rec2): bad.append("graph records != direct")
            if g["resp"] != resp2: bad.append("graph response != direct")
            if g["resp"] != R.response_ref(nonce, rec): bad.append("graph response != host BLAKE3(records)")
            t = g["ts"]
            if not (t[0] <= t[1] <= t[2] <= t[5] <= t[6] and t[7] == 0): bad.append(f"stamps {t}")
            g2 = rs.run(B, nonce)
            if g2["resp"] != g["resp"]: bad.append("graph repeat differs")
            if bad: log(f"FAIL graph B={B}: {bad}"); raise SystemExit(1)
            log(f"graph B={B} nonce {nonce}: response {g['resp'][:16]}.. = direct = host; GPU main "
                f"{(t[5] - t[1]) / 1e3:.1f} us, hash {(t[6] - t[5]) / 1e3:.1f} us, host launch->seen {(g['seen'] - g['launch0']) / 1e3:.1f} us")
            del ch
    cal = np.array(ext().crs_calibrate_now(50), dtype=np.uint64).reshape(-1, 3).astype(np.int64)
    lo = (cal[:, 0] - cal[:, 1]).max(); hi = (cal[:, 2] - cal[:, 1]).min()
    log(f"clock calibration (50 stamps): host - GPU offset in [{lo}, {hi}] ns, width {hi - lo} ns")
    # 6. the UDP path: native responder thread, loopback verifier client, dump files
    prefix = f"{rd}/resp_check"
    port = rs.start(0, "127.0.0.1", prefix, 1)
    cl = VF.Client("127.0.0.1", port, timeout_s=900 if san else 10)
    pings = [cl.ping(seq=i, phase=1) for i in range(5)]
    chal = []
    for i, B in enumerate([16, 8, 16, 8]):
        chal.append(cl.challenge(seq=100 + i, nonce=random.getrandbits(64), B=B, phase=2))
    st = send_ctrl(port, "D", timeout=120); rs.stop()
    assert all(p["ok"] for p in pings) and all(c["ok"] for c in chal) and st == 0, (pings, chal, st)
    lg, cal2, ctad, recs = read_dump(prefix)
    for c in chal:
        nonce = c["nonce"]; nonce_s = nonce - (1 << 64) if nonce >= (1 << 63) else nonce
        ch = Direct(reg, c["B"], S_ROUNDS, lanes); ch.run(nonce_s); out, rec2, resp2 = ch.outputs()
        row = [r for r in lg if int(r[LOG_COLS.index("seq")]) == c["seq"]][0]
        lid = int(row[0])
        bad = []
        if c["resp"] != resp2: bad.append("UDP response != direct")
        if row_resp_hex(row) != resp2: bad.append("logged response != direct")
        if lid not in recs or not np.array_equal(recs[lid][1], rec2): bad.append("saved records != direct")
        if lid not in ctad or not (ctad[lid][:, 0] > 0).all(): bad.append("per-CTA stamps")
        if bad: log(f"FAIL UDP challenge {c['seq']}: {bad}"); raise SystemExit(1)
        del ch
    log(f"UDP path: {len(pings)} pings, {len(chal)} challenges ok; responses = direct recomputation; dump: {lg.shape[0]} log rows, "
        f"{cal2.shape[0]} calibration stamps, {len(ctad)} CTA stamp sets, {len(recs)} record sets; "
        f"challenge RTT (user) {[round(c['rtt_user_ns'] / 1e3) for c in chal]} us")
    rs.destroy(); reg.free(); torch.cuda.empty_cache()
    # 7. the measurement region size (16 GiB): graphs + a sampled-lane replay at the full geometry
    reg = Region(REGION_BYTES); rs = Responder(reg, lanes)
    for B in BS:
        nonce = 777000 + B; g = rs.run(B, nonce); rec = rs.records(B)
        sel = R.sample_lanes(lanes, seed=nonce)
        tr = Direct(reg, B, S_ROUNDS, lanes, trace=True, sample=sel); tr.run(nonce)
        ch = Direct(reg, B, S_ROUNDS, lanes); ch.run(nonce)
        bad, inf = verify_direct(tr, ch, nonce)
        if not np.array_equal(rec, ch.outputs()[1]) or g["resp"] != ch.outputs()[2]: bad.append("graph != direct (16 GiB)")
        if bad: log(f"FAIL 16 GiB B={B}: {bad}"); raise SystemExit(1)
        log(f"16 GiB region (sum {reg.sum:#018x}) B={B}: graph = direct, {sel.size} lanes replayed")
        del tr, ch
    rs.destroy(); reg.free(); torch.cuda.empty_cache()
    log(f"challenge part: {addrs} addresses checked, fp error max {worst:.3g} (tolerance {R.TOP_TOL:.3g}), error flags 0")
    if not challenge_only:
        # 8. vLLM alone (no responder): does a serving step complete (under memcheck: diagnostic for the hangs seen when
        #    two host threads issue CUDA calls at once under memcheck)
        check_vllm(rd, "1.7b", responder=False)
        # 9. vLLM (Qwen3-1.7B-FP8, the measurement's flags), responder inside the engine core, small load + challenges
        check_vllm(rd, "1.7b")
        # 10. the 32B architecture at its real per-layer shapes (2 layers, dummy weights), same flags, the measurement's load
        check_vllm(rd, "32b-2l")
    torch.cuda.synchronize()
    if module_hash() != h0: log("BRINGUP ABORTED: source changed during the run"); raise SystemExit(1)
    print("CHECK PASS", flush=True)

def load_progress(path):
    # engine-side token counters (prompt + generated) from the load client's /metrics samples; -1 if none yet
    try:
        last = open(path).read().strip().splitlines()[-1].split(",")
        return float(last[1] or 0) + float(last[2] or 0)
    except Exception:
        return -1.0

def wait_load(lp, metrics, stall_s, total_s, what):
    # waits for the load client; raises if the engine's token counters do not move for stall_s (a hung serving step:
    # seen under memcheck) or the load takes longer than total_s. Every wait in check is bounded.
    t0 = time.time(); last_v, last_t = -1.0, time.time()
    while lp.poll() is None:
        v = load_progress(metrics)
        if v > last_v: last_v, last_t = v, time.time()
        if time.time() - last_t > stall_s:
            raise RuntimeError(f"{what}: no serving progress for {stall_s} s (engine token counters at {last_v:.0f}); hung step")
        if time.time() - t0 > total_s: raise RuntimeError(f"{what}: load not done after {total_s} s")
        time.sleep(5)
    log(f"{what}: load done in {time.time() - t0:.0f} s (engine token counters {load_progress(metrics):.0f})")

def load_cmd(hp, model, args, out_dir, seed):
    # corpus load client: prose slices, raw-text completions, server-default sampling
    return [VPY, f"{HERE}/serve_load.py", "--url", f"http://127.0.0.1:{hp}", "--model", "m", "--tokenizer", model,
            "--cache-dir", BUILD] + args + ["--out", f"{out_dir}/load.jsonl", "--metrics", f"{out_dir}/metrics.csv", "--seed", str(seed)]

def trace_ctl(rd, what):
    open(f"{rd}/trace_ctl.tmp", "w").write(what); os.replace(f"{rd}/trace_ctl.tmp", f"{rd}/trace_ctl")

def poke(hp):
    # one 1-token completion: makes the engine run a step (trace start / stop act at step boundaries)
    import urllib.request
    try:
        rq = urllib.request.Request(f"http://127.0.0.1:{hp}/v1/completions", data=json.dumps(dict(model="m", prompt="The", max_tokens=1)).encode(),
                                    headers={"Content-Type": "application/json"})
        urllib.request.urlopen(rq, timeout=60).read()
    except Exception as e:
        log(f"poke failed: {e!r}")

def trace_wait(rd, pid, hp, timeout_s):
    # waits (bounded) for the engine's trace_<pid>_info.json after trace_ctl "stop"; pokes the engine if it is idle
    path = f"{rd}/trace_{pid}_info.json"; t0 = time.time(); last_poke = t0
    while time.time() - t0 < timeout_s:
        if os.path.exists(path): return json.load(open(path))
        if time.time() - last_poke > 5: poke(hp); last_poke = time.time()
        time.sleep(1)
    raise RuntimeError(f"trace stop not confirmed after {timeout_s} s")

def trace_summary(path):
    # kernel events in a Kineto chrome trace: count, names of ours, distinct names
    js = json.load(open(path)); ev = [e for e in js.get("traceEvents", []) if e.get("cat") == "kernel"]
    names = {}
    for e in ev: names[e["name"]] = names.get(e["name"], 0) + 1
    ours = {k: v for k, v in names.items() if "crs_" in k}
    return dict(kernels=len(ev), distinct=len(names), ours=ours)

def steps_summary(rd, pid):
    import csv
    rows = list(csv.DictReader(open(f"{rd}/steps_{pid}.csv")))
    full = [r for r in rows if int(r["g_start"]) > 0 and int(r["g_end"]) >= int(r["g_start"]) and r["empty"] == "0"]
    cls = {"decode": 0, "prefill": 0, "mixed": 0}
    for r in full:
        d, p = int(r["n_decode"]), int(r["n_prefill_reqs"])
        cls["mixed" if d and p else "decode" if d else "prefill"] += 1
    hook = sorted(int(r["hook_ns"]) for r in full)
    return dict(rows=len(rows), stamped=len(full), classes=cls, hook_us_median=(hook[len(hook) // 2] / 1e3 if hook else None),
                finished=sum(max(0, int(r["n_finished"])) for r in rows))

def check_vllm(rd, kind, responder=True):
    import torch
    import serve_challenge_ref as R
    import serve_verifier as VF
    san = os.environ.get("HK_SANITIZE") == "1"
    tag = kind + ("" if responder else "_noresp")
    vd = f"{rd}/vllm" if tag == "1.7b" else f"{rd}/vllm_{tag}"; os.makedirs(vd, exist_ok=True)
    for f in glob.glob(f"{vd}/ready_*.json") + glob.glob(f"{vd}/error_*.json"): os.remove(f)
    hp = free_port()
    model = model_path(kind)
    # corpus prompts, server-default sampling (generation_config: top-k / top-p sampler path), EOS allowed
    if kind == "1.7b":      # 12 requests, 6 concurrent, prompts of 16 .. 3700 tokens, 257 .. 290 output tokens
        nreq, load_args = 12, ["--conc", "6", "--num", "12", "--lens", "16,64,300,1000,2000,3700", "--out-min", "257", "--out-max", "290"]
    else:                   # the measurement's load shape (96 concurrent, prompts 64 .. 768), 257 .. 300 output tokens
        nreq, load_args = 192, ["--conc", "96", "--num", "192", "--in-min", "64", "--in-max", "768", "--out-min", "257", "--out-max", "300"]
    xenv = {"VLLM_ENGINE_READY_TIMEOUT_S": "7000", "VLLM_RPC_TIMEOUT": "1800000", "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "3600"}
    if not responder: xenv["CRS_RESPONDER"] = "0"
    proc, cmd = start_vllm(model, kind, vd, hp, save_every=1, extra_env=xenv)
    stall, total = (300, 3000) if san else (120, 900)
    lp = None; ready = None
    def start_load():
        return subprocess.Popen(load_cmd(hp, model, load_args, vd, 1), stdout=open(f"{vd}/load.log", "w"), stderr=subprocess.STDOUT)
    try:
        ready, t_ready = wait_ready(proc, vd, hp, 3000 if san else 1200, need_ready=responder)
        if not responder:
            log(f"vLLM {tag} ready after {t_ready:.0f} s (no responder)")
            lp = start_load(); wait_load(lp, f"{vd}/metrics.csv", stall, total, f"vLLM {tag}")
        else:
            log(f"vLLM {tag} ready after {t_ready:.0f} s; responder {ready['port']} in pid {ready['pid']}, free after region {ready['free_after'][0] / GiB:.1f} GiB")
            cl = VF.Client("127.0.0.1", ready["port"], timeout_s=900 if san else 10)
            res = [cl.ping(seq=i, phase=11) for i in range(3)]
            i = 0; t0 = time.time()
            if san:
                # Sanitizer pass: no CUDA call from the responder thread while a vLLM step runs (no challenge, and no idle
                # calibration: CRS_NOCAL=1). Bring-ups 9518 / 9540 hung in vLLM's first serving step under memcheck (no Xid,
                # cancelled). Challenges in the engine with vLLM idle, then the load alone, then challenges again; the
                # concurrent case runs in pass 2 (full speed), bounded.
                for _ in range(6):
                    B = (16, 8)[i % 2]; res.append(cl.challenge(seq=200 + i, nonce=random.getrandbits(64), B=B, phase=12)); i += 1
                lp = start_load(); wait_load(lp, f"{vd}/metrics.csv", stall, total, f"vLLM {tag}")
                for _ in range(2):
                    B = (16, 8)[i % 2]; res.append(cl.challenge(seq=200 + i, nonce=random.getrandbits(64), B=B, phase=13)); i += 1
                log(f"vLLM {tag} (sanitizer pass): {i} challenges with vLLM idle (before and after the load), load alone in between")
            else:
                # pass 2: challenges concurrent with the load, and the CUPTI kernel trace (torch.profiler, CUDA activity)
                # over the first part of it (the trace runs in the full-speed pass and the measurement only)
                trace_ctl(vd, "start"); lp = start_load(); last_v, last_t = -1.0, time.time(); stopped = False
                while (lp.poll() is None or i < 6) and time.time() - t0 < total:   # challenges while the load runs
                    B = (16, 8)[i % 2]; r = cl.challenge(seq=200 + i, nonce=random.getrandbits(64), B=B, phase=12); res.append(r); i += 1
                    if not r["ok"]: log(f"challenge {i} failed: {r}"); break
                    v = load_progress(f"{vd}/metrics.csv")
                    if v > last_v: last_v, last_t = v, time.time()
                    if lp.poll() is None and time.time() - last_t > stall:
                        raise RuntimeError(f"vLLM {tag}: no serving progress for {stall} s during challenges; hung step")
                    if not stopped and time.time() - t0 > 3: trace_ctl(vd, "stop"); stopped = True
                    time.sleep(0.02)
                if not stopped: trace_ctl(vd, "stop")
                # a trace failure is reported, not fatal: the kernels are the same with or without CUPTI; the
                # measurement then runs with --trace 0 (decided after this check)
                try:
                    ti = trace_wait(vd, ready["pid"], hp, 600)
                    if "error" in ti: raise RuntimeError(ti["error"])
                    tsum = trace_summary(ti["path"])
                    log(f"vLLM {tag}: kernel trace steps {ti['step_start']}..{ti['step_stop']}, export {ti['export_s']:.1f} s, "
                        f"{tsum['kernels']} kernel events ({tsum['distinct']} names), ours {tsum['ours']}")
                    if not (tsum["kernels"] > 0 and any("crs_tstamp" in k for k in tsum["ours"])): raise RuntimeError("no step-stamp kernels in the trace")
                    log(f"vLLM {tag}: TRACE OK")
                except Exception as e:
                    log(f"vLLM {tag}: TRACE FAILED: {e!r}")
                log(f"vLLM {tag}: {i} challenges sent while the load ran (or until 6)")
                wait_load(lp, f"{vd}/metrics.csv", stall, total, f"vLLM {tag}")
            st = send_ctrl(ready["port"], "D", timeout=600 if san else 10)
            assert all(r["ok"] for r in res) and st == 0, (res, st)
            send_ctrl(ready["port"], "Q", timeout=60)
            time.sleep(3)                                   # step writer flushes every 0.5 s
            ss = steps_summary(vd, ready["pid"])
            log(f"vLLM {tag}: step timeline {ss}")
            assert ss["stamped"] >= 20 and ss["classes"]["decode"] > 0 and ss["hook_us_median"] is not None, f"step timeline incomplete: {ss}"
        assert lp.returncode == 0, f"load client failed ({lp.returncode}); see load.log"
    finally:
        if lp is not None and lp.poll() is None: stop_proc(lp)
        stop_proc(proc, timeout=600 if san else 120)
    loads = [json.loads(l) for l in open(f"{vd}/load.jsonl")]
    okl = [x for x in loads if x["ok"] and x.get("finish_reason") in ("stop", "length") and 0 < x["completion_tokens"] <= x["max_tokens"]]
    assert len(okl) == nreq, f"load: {len(okl)} of {nreq} requests complete"
    log(f"vLLM {tag} load: finish reasons stop {sum(x['finish_reason'] == 'stop' for x in okl)}, length {sum(x['finish_reason'] == 'length' for x in okl)}")
    srv = open(f"{vd}/vllm_server.log").read()
    paths = [l.strip() for l in srv.splitlines() if any(k in l for k in ("attention backend", "Attention backend", "FlashAttention",
             "cudagraph", "CUDA graph", "Fp8", "FP8", "fp8", "block", "Cutlass", "CUTLASS", "DeepGEMM", "Triton", "sampler", "Sampler"))]
    open(f"{vd}/paths.txt", "w").write("\n".join(paths) + "\n")
    log(f"vLLM {tag} load: {nreq}/{nreq} requests complete; {len(paths)} path lines in {vd}/paths.txt")
    if not responder: return
    # the in-engine responder's answers, recomputed here on a fresh 16 GiB region with the same seed
    pid = ready["pid"]; lg, cal, ctad, recs = read_dump(f"{vd}/resp_{pid}")
    reg = Region(REGION_BYTES); assert f"{reg.sum:#018x}" == ready["region_sum"], "region checksum differs"
    rs = Responder(reg, lanes_default()); nchk = 0
    for row in lg:
        if int(row[LOG_COLS.index("type")]) != ord("C"): continue
        B, nonce = int(row[LOG_COLS.index("B")]), int(row[LOG_COLS.index("nonce")])
        g = rs.run(B, nonce - (1 << 64) if nonce >= (1 << 63) else nonce)
        lid = int(row[0]); bad = []
        if g["resp"] != row_resp_hex(row): bad.append("response")
        if lid in recs and not np.array_equal(recs[lid][1], rs.records(B)): bad.append("records")
        if int(row[LOG_COLS.index("g_err")]) != 0 or int(row[LOG_COLS.index("status")]) != 0: bad.append("status/error flag")
        if bad: log(f"FAIL in-engine challenge lid {lid}: {bad}"); raise SystemExit(1)
        nchk += 1
    rs.destroy(); reg.free(); torch.cuda.empty_cache()
    log(f"vLLM {tag}: in-engine responder: {nchk} challenges recomputed in the check process, all equal (records included)")
    assert nchk >= 6

# ------------------------------------------------------------------------------------------------- measurement runs
def connect_remote(spec):
    if not spec: return None
    host, port = spec.rsplit(":", 1)
    try: return Agent(host, int(port), "remote", timeout_s=900)
    except Exception as e:
        log(f"remote agent unavailable: {e}"); return None

def run_plan(plan, agents, target_lo, target_remote, port, run_dir, phases_out):
    for ph in plan:
        a = agents.get(ph["where"])
        if a is None: log(f"phase {ph['phase']} skipped: no {ph['where']} agent"); continue
        tgt = target_lo if ph["where"] == "loopback" else target_remote
        phases_out.append(run_phase(a, dict(ph), tgt, port, run_dir))

def idle(remote, n_chal, n_ping, mean_ms):
    import torch
    rd = f"{OUT}/{JOB}_idle"; os.makedirs(rd, exist_ok=True)
    info = dict(job=JOB, mode="idle", gpu=gpu_info(), toolchain=toolchain(), module_hash=module_hash(), source_tag=source_tag(),
                time_start=time.strftime("%Y-%m-%d %H:%M:%S"), node_ip=node_ip(remote.rsplit(":", 1)[0] if remote else None))
    log(f"idle run: {json.dumps(info)}")
    reg = Region(REGION_BYTES); rs = Responder(reg, lanes_default())
    for B in BS: rs.run(B, 1 + B)
    info.update(region_bytes=reg.nbytes, region_sum=f"{reg.sum:#018x}", seed=reg.seed, lanes=rs.lanes, S=rs.S, graphs=rs.info)
    port = rs.start(0, "0.0.0.0", f"{rd}/resp_{os.getpid()}", 4)
    info["port"] = port; info["pid"] = os.getpid()
    lp, lo = start_local_agent(rd); agents = {"loopback": lo}
    ra = connect_remote(remote)
    if ra: agents["remote"] = ra; info["remote_agent"] = ra.hello
    phases = []
    try:
        run_plan(phase_plan(n_chal, n_ping, mean_ms, ["loopback", "remote"], 1), agents, "127.0.0.1", info["node_ip"], port, rd, phases)
    finally:
        st = send_ctrl(port, "D"); rs.stop()
        for a in agents.values(): a.close()
        stop_proc(lp, signal.SIGTERM, 10)
    info.update(phases=phases, dump_status=st, time_end=time.strftime("%Y-%m-%d %H:%M:%S"), gpu_after=gpu_info())
    json.dump(info, open(f"{rd}/run.json", "w"), indent=1)
    rs.destroy(); reg.free()
    log(f"idle run done: {rd}")

def serve(remote, n_chal, n_ping, mean_ms, conc, warm_s, base_s, n_idle, n_trace, trace_mean_ms, trace_base_s, start_tok, trace=1):
    rd = f"{OUT}/{JOB}_serve"; os.makedirs(rd, exist_ok=True)
    for f in glob.glob(f"{rd}/ready_*.json") + glob.glob(f"{rd}/error_*.json"): os.remove(f)
    MODEL_32B = model_path("32b")
    info = dict(job=JOB, mode="serve", model=MODEL_32B, serve_flags=SERVE_FLAGS, gpu_util=GPU_UTIL["32b"], base_env=BASE_ENV,
                module_hash=module_hash(), source_tag=source_tag(), time_start=time.strftime("%Y-%m-%d %H:%M:%S"),
                node_ip=node_ip(remote.rsplit(":", 1)[0] if remote else None), load=dict(conc=conc, prompts="corpus slices", in_min=64, in_max=768, out_min=257, out_max=1024,
                          sampling="server default (--generation-config auto)", ignore_eos=False, start_token=start_tok),
                plan=dict(n_chal=n_chal, n_ping=n_ping, mean_ms=mean_ms, warm_s=warm_s, base_s=base_s, n_idle=n_idle, n_trace=n_trace,
                          trace_mean_ms=trace_mean_ms, trace_base_s=trace_base_s))
    lp, lo = start_local_agent(rd); agents = {"loopback": lo}
    ra = connect_remote(remote)
    if ra: agents["remote"] = ra; info["remote_agent"] = ra.hello
    hp = free_port(); proc = None; loadp = None; phases = []; windows = []; st = None
    try:
        proc, cmd = start_vllm(MODEL_32B, "32b", rd, hp, save_every=4)
        info["vllm_cmd"] = cmd
        ready, t_ready = wait_ready(proc, rd, hp, 2400)
        info.update(ready=ready, t_ready_s=round(t_ready, 1)); port = ready["port"]
        log(f"vLLM 32B ready after {t_ready:.0f} s; responder port {port}; free after region {ready['free_after'][0] / GiB:.1f} GiB")
        tgt_r = info["node_ip"]
        # idle phases (vLLM loaded, no requests)
        run_plan(phase_plan(n_idle, n_ping, mean_ms, ["loopback", "remote"], 1), agents, "127.0.0.1", tgt_r, port, rd, phases)
        # steady load: corpus prompts 64-768 tokens, max_tokens 257-1024, EOS allowed, server-default sampling
        loadp = subprocess.Popen(load_cmd(hp, MODEL_32B, ["--conc", str(conc), "--in-min", "64", "--in-max", "768", "--out-min", "257",
                                                          "--out-max", "1024", "--duration", "100000", "--start-token", str(start_tok)], rd, 7),
                                 stdout=open(f"{rd}/load.log", "w"), stderr=subprocess.STDOUT)
        t = time.time(); time.sleep(warm_s); windows.append(dict(name="warmup", t0=t, t1=time.time()))
        t = time.time(); time.sleep(base_s); windows.append(dict(name="load_only_1", t0=t, t1=time.time()))
        log("load_only_1 done")
        run_plan(phase_plan(n_chal, n_ping, mean_ms, ["loopback", "remote"], 11), agents, "127.0.0.1", tgt_r, port, rd, phases)
        t = time.time(); time.sleep(base_s); windows.append(dict(name="load_only_2", t0=t, t1=time.time()))
        log("load_only_2 done")
        if loadp.poll() is not None: log(f"WARNING: load client exited early ({loadp.returncode})")
        # kernel trace (CUPTI via torch.profiler in the engine core): its own load-only part (trace overhead), then
        # loopback challenges at a higher rate; the export after "stop" stalls the engine and is outside every window
        if trace:
            trace_ctl(rd, "start"); time.sleep(3)
            t = time.time(); time.sleep(trace_base_s); windows.append(dict(name="traced_load_only", t0=t, t1=time.time()))
            tplan = [dict(phase=21, kind="challenge", B=16, n=n_trace, mean_ms=trace_mean_ms, where="loopback"),
                     dict(phase=22, kind="challenge", B=8, n=n_trace, mean_ms=trace_mean_ms, where="loopback")]
            run_plan(tplan, agents, "127.0.0.1", tgt_r, port, rd, phases)
            trace_ctl(rd, "stop")
            try: ti = trace_wait(rd, ready["pid"], hp, 1200)
            except Exception as e: ti = dict(error=repr(e))
            info["trace"] = ti; log(f"trace: {ti}")
        if loadp.poll() is not None: log(f"WARNING: load client exited early ({loadp.returncode})")
    finally:
        if loadp is not None: stop_proc(loadp, signal.SIGINT, 120)
        if proc is not None and info.get("ready"):
            st = send_ctrl(info["ready"]["port"], "D", timeout=30); send_ctrl(info["ready"]["port"], "Q", timeout=10)
        stop_proc(proc, signal.SIGINT, 180)
        for a in agents.values(): a.close()
        stop_proc(lp, signal.SIGTERM, 10)
        info.update(phases=phases, windows=windows, dump_status=st, time_end=time.strftime("%Y-%m-%d %H:%M:%S"))
        json.dump(info, open(f"{rd}/run.json", "w"), indent=1)
    log(f"serve run done: {rd}")

def verify(runs):
    import torch
    import serve_challenge_ref as R
    gi = gpu_info(); log(f"verify job on {gi}")
    out = dict(job=JOB, gpu=gi, toolchain=toolchain(), module_hash=module_hash(), runs=[])
    for run in runs:
        rd = run if os.path.isabs(run) else f"{OUT}/{run}"
        meta = json.load(open(f"{rd}/run.json"))
        src = meta.get("ready", meta)
        prefixes = sorted(glob.glob(f"{rd}/resp_*_log.u64"))
        assert len(prefixes) == 1, prefixes
        lg, cal, ctad, recs = read_dump(prefixes[0][:-len("_log.u64")])
        reg = Region(int(src["region_bytes"]), int(src["seed"]))
        same_region = f"{reg.sum:#018x}" == src["region_sum"]
        rs = Responder(reg, int(src["lanes"]))
        n = nbad = nrec = nrec_bad = 0; bad_list = []
        t0 = time.time()
        for row in lg:
            if int(row[LOG_COLS.index("type")]) != ord("C") or int(row[LOG_COLS.index("status")]) != 0: continue
            B, nonce = int(row[LOG_COLS.index("B")]), int(row[LOG_COLS.index("nonce")])
            g = rs.run(B, nonce - (1 << 64) if nonce >= (1 << 63) else nonce); n += 1
            okr = g["resp"] == row_resp_hex(row) and int(row[LOG_COLS.index("g_err")]) == 0
            lid = int(row[0])
            if lid in recs:
                nrec += 1
                if not np.array_equal(recs[lid][1], rs.records(B)): okr = False; nrec_bad += 1
                elif R.response_ref(nonce, recs[lid][1]) != row_resp_hex(row): okr = False; nrec_bad += 1
            if not okr: nbad += 1; bad_list.append(lid)
        log(f"{run}: {n} challenges recomputed ({time.time() - t0:.0f} s), {nbad} differ; {nrec} saved record sets compared "
            f"bit for bit, {nrec_bad} differ; region identical {same_region}")
        # host replay of sampled lanes for a few saved challenges (trace launch with the same nonce on this GPU)
        reps = []
        for lid in sorted(recs)[:: max(1, len(recs) // 3)][:3]:
            row = [r for r in lg if int(r[0]) == lid][0]
            B, nonce = int(row[LOG_COLS.index("B")]), int(row[LOG_COLS.index("nonce")]); ns = nonce - (1 << 64) if nonce >= (1 << 63) else nonce
            sel = R.sample_lanes(rs.lanes, seed=lid)
            tr = Direct(reg, B, rs.S, rs.lanes, trace=True, sample=sel); tr.run(ns)
            ch = Direct(reg, B, rs.S, rs.lanes); ch.run(ns)
            bad, inf = verify_direct(tr, ch, ns)
            if not np.array_equal(tr.outputs()[1][sel], recs[lid][1][sel]): bad.append("prover records != replay")
            reps.append(dict(lid=lid, B=B, problems=bad, **inf)); del tr, ch
            log(f"  host replay lid {lid} B={B}: {sel.size} lanes, {'ok' if not bad else bad}")
        rs.destroy(); reg.free(); torch.cuda.empty_cache()
        out["runs"].append(dict(run=run, prover_gpu=src.get("gpu", meta.get("gpu")), challenges=n, differ=nbad, differ_lids=bad_list[:50],
                                records_compared=nrec, records_differ=nrec_bad, region_identical=same_region, host_replays=reps))
    path = f"{OUT}/{JOB}_verify.json"; json.dump(out, open(path, "w"), indent=1); log(f"wrote {path}")

def arg(name, default, cast=str):
    return cast(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    os.makedirs(OUT, exist_ok=True)
    if cmd == "check": check(challenge_only="--challenge-only" in sys.argv)
    elif cmd == "idle": idle(arg("--remote", None), arg("--n", 500, int), arg("--nping", 300, int), arg("--mean-ms", 250.0, float))
    elif cmd == "serve": serve(arg("--remote", None), arg("--n", 1500, int), arg("--nping", 300, int), arg("--mean-ms", 100.0, float),
                               arg("--conc", 96, int), arg("--warm", 120, int), arg("--base", 150, int), arg("--nidle", 300, int),
                               arg("--ntrace", 100, int), arg("--trace-mean-ms", 50.0, float), arg("--trace-base", 8, int),
                               arg("--start-token", 0, int), arg("--trace", 1, int))
    elif cmd == "verify": verify([a for a in sys.argv[2:] if not a.startswith("--")])
    else: raise SystemExit(f"unknown command {cmd}")

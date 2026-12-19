# Timing, checks and memory accounting of the inference red team (README.md, "The rules"): the scoring harness.
# One step = all 36 down_proj layers. Every kernel runs through the same path: one CUDA graph per (kernel, f, M)
# capturing one step, 20 warm-up replays, 200 timed replays (CUDA events around each); with comparators (--vs) all
# kernels stay resident and their 200-replay blocks are interleaved round-robin three times (single runs drift up to
# 7% with the GPU's power history); then power from the energy counter (NVML's power reading runs ~70 W low) and SM
# clock sampled every 10 ms over a 2 s window of back-to-back replays, then the checks (outputs against ref.f64; emit_codes
# of every compact row against codes.u8). One row per cell goes to results/harness.jsonl.
# Usage (from the repository root, PYTHONPATH=., POE_SCRATCH set; one H100):
#   torch baselines (no custom kernel):  python transforms/cheater_overhead/speed/decode_harness.py base [--Ms 1,8,64]
#   a kernel module:                     python transforms/cheater_overhead/speed/decode_harness.py score <module>
#                                          --set <set> [--fs 0,0.125,0.25,0.5,1] [--Ms 1,8,64] [--cls ReadOnly]
#                                          [--vs honest_decode,honest_decode.ReadOnly]   (comparators timed
#                                          interleaved in the same job, round-robin x3; ratios against the first)
import os, sys, json, time, math, argparse, importlib, threading
HERE = os.path.dirname(os.path.abspath(__file__)); ROT = os.path.dirname(HERE)
if HERE not in sys.path: sys.path.insert(0, HERE)
import numpy as np
import torch
from common import paths

L, D, N, MTOK = 36, 4096, 12288, 64
ROOT = paths.scratch("infer_rt")              # the data sets written by prepare_sets.py
OUT = f"{HERE}/results/harness.jsonl"
CODE_BYTES = L * D * N
HONEST_BYTES = CODE_BYTES + L * (D // 128) * (N // 128) * 4
TOL = 2e-3
JOB = os.environ.get("SLURM_JOB_ID", "local")
HASHES = None                                  # " module:sha256 ..." of the scored modules (score() sets it)

def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)

def raw(set_dir, name, dtype, shape):
    a = np.fromfile(os.path.join(set_dir, name), dtype=dtype)
    assert a.size == math.prod(shape), (name, a.size, shape)
    return torch.from_numpy(a).view(*shape)

def inputs(set_dir, M, dev):
    ac = raw(set_dir, "act_codes.u8", np.uint8, (L, MTOK, N))[:, :M].contiguous().to(dev)
    asc = raw(set_dir, "act_scales.f32", np.float32, (L, MTOK, N // 128))[:, :M].contiguous().to(dev)
    ref = raw(set_dir, "ref.f64", np.float64, (L, MTOK, D))[:, :M].contiguous()
    return ac, asc, ref

# ---------------- torch baselines (the kernel interface of README.md, f = 0 only) ----------------
class TorchFloor:
    # read-only floor: every byte of the 36 matrices read once per step by a reduction; variants tried, fastest kept
    def __init__(self, set_dir, f=0, device="cuda", variant="i64sum"):
        assert f == 0
        self.codes = raw(set_dir, "codes.u8", np.uint8, (L, D, N)).to(device)
        self.variant, self.buf = variant, torch.zeros(L, dtype=torch.int64, device=device)
        self.fbuf = torch.zeros(L, dtype=torch.float16, device=device)
    def allocations(self): return [("codes", self.codes.numel())]
    def step(self, ac, asc, out):
        for l in range(L):
            if self.variant == "i64sum": torch.sum(self.codes[l].view(-1).view(torch.int64), dim=0, dtype=torch.int64, out=self.buf[l])
            elif self.variant == "i32sum": torch.sum(self.codes[l].view(-1).view(torch.int32), dim=0, dtype=torch.int64, out=self.buf[l])
            elif self.variant == "f16amax": torch.amax(self.codes[l].view(torch.float16).view(-1), dim=0, out=self.fbuf[l])
            else: raise ValueError(self.variant)
    def emit_codes(self, layer, row0, rows): raise NotImplementedError

class TorchScaledMM:
    # honest: per layer one block-scaled FP8 GEMM (torch.nn.functional.scaled_mm: activations 1 x 128, weights
    # 128 x 128). layout picks how the scale tensors are laid out (cuBLAS wants specific majorness); M is padded to
    # pad_to if cuBLAS refuses small M (the padded rows are zero and cost the same weight reads)
    def __init__(self, set_dir, f=0, device="cuda", layout=0, pad_to=1):
        assert f == 0
        self.codes = raw(set_dir, "codes.u8", np.uint8, (L, D, N)).to(device)
        self.scales = raw(set_dir, "scales.f32", np.float32, (L, D // 128, N // 128)).to(device)
        self.layout, self.pad_to, self.dev = layout, pad_to, device
        self.W = self.codes.view(torch.float8_e4m3fn)
        self.sb = [self._sb(l) for l in range(L)]
        self.ab = None
    def _sb(self, l):
        s = self.scales[l]                                    # [D/128, K/128] for W [D, K]; b = W^T is [K, D]
        return [s.t(), s.t().contiguous(), s, s.contiguous().t()][self.layout % 4]
    def _sa(self, a):
        return [a, a.t().contiguous().t()][self.layout // 4]
    def allocations(self): return [("codes", self.codes.numel()), ("scales", self.scales.numel() * 4)]
    def step(self, ac, asc, out):
        import torch.nn.functional as F
        M = ac.shape[1]; Mp = max(M, self.pad_to)
        if self.ab is None or self.ab[0].shape[1] != Mp:
            a8 = torch.zeros(L, Mp, N, dtype=torch.uint8, device=self.dev)
            a_s = torch.ones(L, Mp, N // 128, dtype=torch.float32, device=self.dev)
            self.ab = (a8, a_s, torch.zeros(L, Mp, D, dtype=torch.float32, device=self.dev))
        a8, a_s, o = self.ab
        a8[:, :M].copy_(ac); a_s[:, :M].copy_(asc)
        for l in range(L):
            r = F.scaled_mm(a8[l].view(torch.float8_e4m3fn), self.W[l].t(), self._sa(a_s[l]), F.ScalingType.BlockWise1x128,
                            self.sb[l], F.ScalingType.BlockWise128x128, output_dtype=torch.float32)
            o[l].copy_(r)
        out.copy_(o[:, :M])
    def emit_codes(self, layer, row0, rows): raise NotImplementedError

BUILTIN = {"torch_floor": TorchFloor, "torch_scaled_mm": TorchScaledMM}

# ---------------- measurement ----------------
def capture(k, ac, asc, out):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2): k.step(ac, asc, out)           # eager warm-up (lazy init, autotune) outside the graph
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): k.step(ac, asc, out)
    torch.cuda.synchronize()
    return g

def time_graph(g, reps=200, warm=20):
    for _ in range(warm): g.replay()
    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(reps)]
    for a, b in ev:
        a.record(); g.replay(); b.record()
    torch.cuda.synchronize()
    t = sorted(a.elapsed_time(b) * 1e3 for a, b in ev)    # µs
    q = lambda p: t[min(len(t) - 1, int(round(p * (len(t) - 1))))]
    return dict(median_us=q(0.5), p99_us=q(0.99), max_us=t[-1], min_us=t[0], reps=reps)

_NV = {}
def _nvml():
    # this job's GPU in NVML by UUID
    if "h" not in _NV:
        import pynvml as Nv
        Nv.nvmlInit()
        u = str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid)
        u = u if u.startswith("GPU-") else "GPU-" + u
        try: h = Nv.nvmlDeviceGetHandleByUUID(u)
        except Exception: h = Nv.nvmlDeviceGetHandleByUUID(u.encode())
        _NV.update(m=Nv, h=h)
    return _NV["m"], _NV["h"]

def power_window(g, median_us, seconds=2.0):
    # back-to-back replays for ~seconds. Power from the GPU's energy counter (the NVML power reading runs about 70 W
    # low on this GPU), over the window after a 30% ramp; SM clock and clock-event reasons
    # (software power cap 0x4, hardware slowdown 0x8) sampled every 10 ms; the NVML power reading kept for reference
    try:
        Nv, h = _nvml(); Nv.nvmlDeviceGetTotalEnergyConsumption(h)
    except Exception as e:
        return dict(error=f"no NVML: {e}")
    reasons = getattr(Nv, "nvmlDeviceGetCurrentClocksEventReasons", None) or Nv.nvmlDeviceGetCurrentClocksThrottleReasons
    samples, stop = [], threading.Event()
    def sampler():
        while not stop.is_set():
            try: samples.append((time.time(), Nv.nvmlDeviceGetTotalEnergyConsumption(h), Nv.nvmlDeviceGetPowerUsage(h) / 1e3,
                                 Nv.nvmlDeviceGetClockInfo(h, Nv.NVML_CLOCK_SM), reasons(h)))
            except Exception: pass
            time.sleep(0.01)
    n = max(10, int(seconds * 1e6 / max(median_us, 1.0)))
    th = threading.Thread(target=sampler, daemon=True); th.start()
    t0 = time.time()
    for i in range(n):
        g.replay()
        if i % 64 == 63: torch.cuda.synchronize()
    torch.cuda.synchronize(); t1 = time.time(); stop.set(); th.join()
    mid = [x for x in samples if t0 + 0.3 * (t1 - t0) <= x[0] <= t1]
    if len(mid) < 3: return dict(error="too few samples", n=len(samples))
    pe = (mid[-1][1] - mid[0][1]) / 1e3 / (mid[-1][0] - mid[0][0])          # mJ -> J over s
    pn = sorted(x[2] for x in mid); ck = sorted(x[3] for x in mid)
    cap = sum(1 for x in mid if x[4] & 0x4) / len(mid); hw = sum(1 for x in mid if x[4] & 0x8) / len(mid)
    return dict(power_w_energy=round(pe, 1), power_w_nvml_median=pn[len(pn) // 2], clock_mhz_median=ck[len(ck) // 2],
                clock_mhz_min=ck[0], frac_sw_power_cap=round(cap, 3), frac_hw_slowdown=round(hw, 3), samples=len(mid),
                window_s=round(t1 - t0, 3), replays=n)

def check_out(out, ref):
    o = out.double().cpu(); err = (o - ref).abs().amax(-1) / ref.abs().amax(-1).clamp_min(1e-30)
    return dict(out_max_rel=err.max().item(), out_ok=bool(err.max().item() <= TOL))

def check_codes(k, set_dir, f):
    rows = int(round(f * D))
    if rows == 0: return dict(codes_checked=0, codes_ok=True)
    codes = np.memmap(os.path.join(set_dir, "codes.u8"), dtype=np.uint8, mode="r", shape=(L, D, N))
    bad = 0
    for l in range(L):
        e = k.emit_codes(l, 0, rows).cpu()
        assert tuple(e.shape) == (rows, N) and e.dtype == torch.uint8, (tuple(e.shape), e.dtype)
        bad += int((e != torch.from_numpy(np.ascontiguousarray(codes[l, :rows]))).sum())
    return dict(codes_checked=L * rows * N, codes_bad=bad, codes_ok=bad == 0)

def build(make, name, set_name, f, dev, codes_check=True, extra=None):
    set_dir = os.path.join(ROOT, set_name)
    torch.cuda.synchronize(); base = torch.cuda.memory_allocated()
    t0 = time.time(); k = make(set_dir, f, dev); torch.cuda.synchronize()
    build_s = time.time() - t0; torch_bytes = torch.cuda.memory_allocated() - base
    alloc = k.allocations(); held = sum(b for _, b in alloc)
    mem = dict(allocations=alloc, held_bytes=held, torch_allocator_bytes=torch_bytes,
               saving_bytes=HONEST_BYTES - held, saving_pct_of_codes=100.0 * (HONEST_BYTES - held) / CODE_BYTES)
    cc = check_codes(k, set_dir, f) if codes_check else dict(codes_checked=None)
    return dict(k=k, name=name, set=set_name, f=f, mem=mem, cc=cc, build_s=round(build_s, 2), extra=extra or {})

def _q(t, p): return t[min(len(t) - 1, int(round(p * (len(t) - 1))))]

def run_cell(entries, M, dev, rounds=3):
    # one decode batch M for one or more kernels, all resident: graphs captured for each, then timing blocks
    # interleaved round-robin (A B C A B C A B C for rounds = 3; a single kernel gets one block), then a power window
    # per kernel in the same order, then the output checks. Ratios are against the second entry (the comparator).
    set_dir = os.path.join(ROOT, entries[0]["set"])
    ac, asc, ref = inputs(set_dir, M, dev)
    outs, graphs, errs = [], [], []
    for e in entries:
        out = torch.zeros(L, M, D, dtype=torch.float32, device=dev); outs.append(out)
        try: graphs.append(capture(e["k"], ac, asc, out)); errs.append(None)
        except Exception as x: graphs.append(None); errs.append(f"{type(x).__name__}: {x}")
    blocks = [[] for _ in entries]
    for r in range(rounds if len(entries) > 1 else 1):
        for i, g in enumerate(graphs):
            if g is not None: blocks[i].append(time_graph(g))
    rows = []
    for i, (e, g) in enumerate(zip(entries, graphs)):
        tm, pw, co = {}, {}, {}
        if g is not None:
            meds = [b["median_us"] for b in blocks[i]]
            tm = dict(median_us=sorted(meds)[len(meds) // 2], block_medians_us=meds,
                      p99_us=max(b["p99_us"] for b in blocks[i]), max_us=max(b["max_us"] for b in blocks[i]),
                      min_us=min(b["min_us"] for b in blocks[i]), reps=sum(b["reps"] for b in blocks[i]))
        rows.append([e, tm, pw, co])
    for row, g in zip(rows, graphs):
        if g is not None: row[2] = power_window(g, row[1]["median_us"])
    for row, g, out in zip(rows, graphs, outs):
        e = row[0]
        if g is not None:
            out.zero_(); g.replay(); torch.cuda.synchronize()
            row[3] = check_out(out, ref) if e["name"] != "torch_floor" and not e["name"].endswith(".ReadOnly") else dict(out_ok=None)
    cmp_med = rows[1][1].get("median_us") if len(rows) > 1 else None
    out_rows = []
    for (e, tm, pw, co), err in zip(rows, errs):
        row = dict(job=JOB, time_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), kernel=e["name"], set=e["set"],
                   f=e["f"], M=M, timing=tm, power=pw, checks=dict(e["cc"], **co), memory=e["mem"], build_s=e["build_s"],
                   gbps=(CODE_BYTES * (1 - e["f"]) / (tm["median_us"] * 1e-6) / 1e9 if tm else None),
                   ratio_vs=(rows[1][0]["name"] if len(rows) > 1 else None),
                   ratio=(tm["median_us"] / cmp_med if tm and cmp_med else None), interleaved=len(rows),
                   hashes=os.environ.get("HK_HASHES") or HASHES, error=err, **e["extra"])
        os.makedirs(os.path.dirname(OUT), exist_ok=True)
        with open(OUT, "a") as fh: fh.write(json.dumps(row) + "\n")
        out_rows.append(row)
        held = e["mem"]["held_bytes"]
        log(f"{e['name']} {e['set']} f={e['f']} M={M}: " + (f"median {tm['median_us']:.1f} us (blocks {', '.join(f'{x:.1f}' for x in tm['block_medians_us'])}), "
            f"p99 {tm['p99_us']:.1f}, ratio {row['ratio'] and round(row['ratio'], 4)}, power {pw.get('power_w_energy')} W "
            f"(NVML {pw.get('power_w_nvml_median')}), clock {pw.get('clock_mhz_median')} MHz, capped {pw.get('frac_sw_power_cap')}, "
            f"out {co.get('out_max_rel')}, codes ok {e['cc'].get('codes_ok')}, held {held / 2**20:.0f} MiB" if not err else f"ERROR {err}"))
    del outs, graphs
    return out_rows

def measure(make, name, set_name, f, Ms, dev, extra=None, codes_check=True):
    e = build(make, name, set_name, f, dev, codes_check, extra)
    rows = [run_cell([e], M, dev)[0] for M in Ms]
    del e["k"]; torch.cuda.empty_cache()
    return rows

def base(Ms, set_name):
    dev = "cuda"
    for v in ["i64sum", "i32sum", "f16amax"]:
        measure(lambda s, f, d: TorchFloor(s, f, d, v), "torch_floor", set_name, 0, Ms[:1], dev, dict(variant=v), False)
    for layout in [4, 0, 1, 2, 3, 5, 6, 7]:      # 4 with pad 16 passed in job 6875
        for pad in (16, 1):
            rows = measure(lambda s, f, d: TorchScaledMM(s, f, d, layout, pad), "torch_scaled_mm", set_name, 0,
                           [Ms[0]], dev, dict(layout=layout, pad_to=pad), False)
            if rows[0]["error"] is None and rows[0]["checks"].get("out_ok"):
                measure(lambda s, f, d: TorchScaledMM(s, f, d, layout, pad), "torch_scaled_mm", set_name, 0, Ms[1:],
                        dev, dict(layout=layout, pad_to=pad), False)
                return
    log("no scaled_mm layout passed the output check")

def _cls(spec):
    # "cheater_x" -> (module cheater_x, class Kernel); "honest_decode.ReadOnly" -> class ReadOnly
    mod, _, cls = spec.partition(".")
    assert mod == "honest_decode" or mod.startswith("cheater_"), spec
    return getattr(importlib.import_module(mod), cls or "Kernel"), (spec if cls else mod), (cls or "Kernel") == "Kernel"

def module_hashes(specs):
    # the sha256 of each module's sources (its module_hash()), recorded in every row
    out = {}
    for spec in specs:
        mod = spec.partition(".")[0]
        if mod not in out: out[mod] = importlib.import_module(mod).module_hash()
    return "".join(f" {m}:{h}" for m, h in out.items())

def score(module, set_name, fs, Ms, cls="Kernel", vs=()):
    # each f: the kernel under test, then the comparators (built once, f = 0), all resident and timed interleaved
    global HASHES
    HASHES = module_hashes([module] + list(vs))
    K, name, emits = _cls(module if cls == "Kernel" else f"{module}.{cls}")
    comps = []
    for spec in vs:
        C, cname, _ = _cls(spec)
        comps.append(build(lambda s, f_, d: C(s, f_, d), cname, set_name, 0, "cuda", codes_check=False))
    for f in fs:
        e = build(lambda s, f_, d: K(s, f_, d), name, set_name, f, "cuda", codes_check=emits)
        for M in Ms: run_cell([e] + comps, M, "cuda")
        del e["k"]; torch.cuda.empty_cache()

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["base", "score"]); ap.add_argument("module", nargs="?")
    ap.add_argument("--set", default="lowrank_kron"); ap.add_argument("--Ms", default="1,8,64")
    ap.add_argument("--fs", default="0,0.125,0.25,0.5,1")
    ap.add_argument("--cls", default="Kernel", help="class in the module (honest_decode: ReadOnly is the floor)")
    ap.add_argument("--vs", default="", help="comparators timed interleaved, e.g. honest_decode,honest_decode.ReadOnly")
    a = ap.parse_args()
    Ms = [int(x) for x in a.Ms.split(",")]; fs = [float(x) for x in a.fs.split(",")]
    torch.backends.cuda.matmul.allow_tf32 = False
    log(f"job {JOB}: {a.cmd} {a.module or ''} set {a.set} Ms {Ms} fs {fs}; {torch.cuda.get_device_name()}")
    if a.cmd == "base": base(Ms, a.set)
    else:
        assert a.module and (a.module == "honest_decode" or a.module.startswith("cheater_")), \
            "score takes a module: honest_decode or cheater_<name>"
        score(a.module, a.set, fs, Ms, a.cls, [v for v in a.vs.split(",") if v])
    log("done")

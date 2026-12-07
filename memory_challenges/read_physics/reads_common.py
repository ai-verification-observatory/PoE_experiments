# Shared harness of the challenge-read experiments (README.md): the real Qwen3-32B weights on the GPU as an inference
# engine holds them, filler of the same shapes (the control), the MLP row table, timing (warm-up, repeats, mean and sd)
# and result rows. (Was common.py; renamed so that it cannot shadow the repository's common/ package. Importers use
# `import reads_common as common`.)
import os, glob, json, time, math
import torch
from common import paths

def model_dir():
    # the Qwen3-32B BF16 snapshot under <POE_MODEL_CACHE>
    return paths.snapshot("Qwen/Qwen3-32B")

def snapshot_name():
    # the snapshot's name for the rows' provenance; None where no model cache is set (report-only runs)
    try: return os.path.basename(model_dir())
    except (paths.PlaceholderUnset, FileNotFoundError): return None
HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = f"{HERE}/results"
MLP = ("mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight")
JOB = os.environ.get("SLURM_JOB_ID", str(os.getpid()))
DEVICE = "cuda"
PEAK_BW = 3.35e12                                # H100 SXM HBM3, bytes/s

def load_weights(filler=False):
    # every tensor of the checkpoint on the GPU, as stored (BF16, row-major, one allocation each), in file order: about
    # 62 GB, most of the 80 GB. filler: random bytes of the same shapes instead (same allocations, other contents)
    from safetensors import safe_open
    out, t0 = {}, time.time()
    for f in sorted(glob.glob(f"{model_dir()}/*.safetensors")):
        with safe_open(f, "pt", device=DEVICE) as s:
            for k in s.keys():
                t = s.get_tensor(k)
                if filler:
                    t = torch.randint(-2 ** 15, 2 ** 15, (t.numel() * t.element_size() // 2,), dtype=torch.int16,
                                      device=DEVICE).view(t.dtype).view(t.shape)
                out[k] = t
    torch.cuda.synchronize()
    n = sum(t.numel() * t.element_size() for t in out.values())
    print(f"loaded {len(out)} tensors, {n / 1e9:.1f} GB ({'filler' if filler else 'real weights'}) in {time.time() - t0:.0f}s",
          flush=True)
    return out

def mlp_table(weights, keys=None):
    # the MLP weight matrices in layer order (gate, up, down per layer) as a table a kernel can read: per matrix its base
    # address, rows and row bytes, and the first global row index; checked on the host (contiguous, 128-byte aligned
    # rows), so that every address a kernel derives from it lies inside a matrix
    keys = keys or sorted((k for k in weights if k.endswith(MLP)),
                          key=lambda k: (int(k.split(".")[2]), MLP.index(k.split(".", 3)[3])))
    rows, row_bytes, base = [], [], []
    for k in keys:
        t = weights[k]
        assert t.dim() == 2 and t.is_contiguous() and t.data_ptr() % 256 == 0, k
        rb = t.shape[1] * t.element_size(); assert rb % 128 == 0, k
        rows.append(t.shape[0]); row_bytes.append(rb); base.append(t.data_ptr())
    first = [0]
    for r in rows[:-1]: first.append(first[-1] + r)
    as_dev = lambda x: torch.tensor(x, dtype=torch.int64, device=DEVICE)
    return dict(keys=keys, base=as_dev(base), rows=as_dev(rows), row_bytes=as_dev(row_bytes), first_row=as_dev(first),
                n_rows=sum(rows), n_bytes=sum(r * b for r, b in zip(rows, row_bytes)))

def timeit(launch, repeats=30, warmup_ms=300, inner=1):
    # launch(seed) runs one challenge with fresh randomness per seed (no seed is used twice, so no repeat finds its data
    # in L2). The GPU is kept busy for warmup_ms first (clocks, TLBs, caches of the kernel's own tables), then `repeats`
    # timed intervals of `inner` challenges each (inner > 1 for challenges too short for one interval). Returns the
    # per-challenge time in microseconds: mean, sd (over the repeats), min, median, max, and the repeats' list
    seed = 0
    t0 = time.perf_counter()
    while (time.perf_counter() - t0) * 1e3 < warmup_ms:
        for _ in range(inner): seed += 1; launch(-seed)
        torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(repeats):
        torch.cuda.synchronize(); e0.record()
        for _ in range(inner): seed += 1; launch(seed)
        e1.record(); torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1) * 1e3 / inner)
    m = sum(ts) / len(ts); sd = math.sqrt(sum((t - m) ** 2 for t in ts) / max(len(ts) - 1, 1))
    s = sorted(ts)
    return dict(mean_us=m, sd_us=sd, min_us=s[0], median_us=s[len(s) // 2], max_us=s[-1], repeats=len(ts), inner=inner,
                times_us=ts)

def log_row(module, **rec):
    # one result row in results/<module>.jsonl (job, GPU and time added)
    os.makedirs(RESULTS, exist_ok=True)
    rec = dict(module=module, **rec, job=JOB, gpu=torch.cuda.get_device_name(0), time=time.strftime("%Y-%m-%dT%H:%M:%S"))
    with open(f"{RESULTS}/{module}.jsonl", "a") as f: f.write(json.dumps(rec) + "\n")

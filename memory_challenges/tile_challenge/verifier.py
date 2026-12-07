# verifier.py (rt_honest in the result rows): the table loaders that sparse.py and chain.py import, and the first
# benchmark of the exercise: how long does an honest H100 take to answer the defender's v0 memory challenge (NH sum,
# then keyed BLAKE3) on the 128-layer skeleton of declared FP8 codes?
#   table      128 layers x (gate, up, down) uint8 code tensors, one allocation each, row-major: gate and up 25600 rows
#              of 5120 bytes, down 5120 rows of 25600 bytes; 384 tensors, 7,208,960 rows, 50,331,648,000 bytes
#   kernels    read_physics/core.py's, unchanged (sha256 recorded in every run row)
#   response   the kernel's 64-bit NH sum, then BLAKE3 keyed hash (key words = core_b3.key_words_np(seed), the key
#              derivation of read_physics/core_b3.py) of the sum as 8 little-endian bytes, computed on the host with
#              core_b3's numpy reference (validated against the official test vectors)
#   configs    one unit per row over all rows, U = 64 and U = 128; subsets of 1e4, 1e5, 1e6 rows, U = 128; bulk read of
#              all 50.33 GB; the sparse ones also on the first 64 layers (3,604,480 rows) as an anchor
# Modes (from the repository root, PYTHONPATH=.):
#   python memory_challenges/tile_challenge/verifier.py check                every configuration on small tables against core's
#                                                                       references (optionally first under compute-sanitizer)
#   python memory_challenges/tile_challenge/verifier.py measure --filler --tag filler
#   python memory_challenges/tile_challenge/verifier.py measure --codes DIR [--index F] --tag T
#   python memory_challenges/tile_challenge/verifier.py inspect --codes DIR [--index F]   CPU only: parse the manifest, check files
# --index F: optional JSON list of the 384 code files (paths relative to DIR) in table order (layer 0 gate, up, down,
# layer 1 ...), for a manifest this parser cannot read; manifest.json must still exist (it is written last).
import os, sys, re, json, time, hashlib, zlib, argparse

HERE = os.path.dirname(os.path.abspath(__file__))
ROT = os.path.dirname(HERE)
CR = os.path.join(ROT, "read_physics")

def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

CORE_SHA256 = _sha256(os.path.join(CR, "core.py"))       # recorded (the published rows hold the private original's hash)

sys.path.insert(0, CR)
import numpy as np
import torch
import reads_common as common; import core, core_b3

RESULTS = os.path.join(HERE, "results", "rt_honest.jsonl")
JOB = os.environ.get("SLURM_JOB_ID", "local")
M64, M32 = (1 << 64) - 1, (1 << 32) - 1

LAYERS = 128
KINDS = ("gate", "up", "down")
SHAPES = {"gate": (25600, 5120), "up": (25600, 5120), "down": (5120, 25600)}      # (rows, row bytes)
SMALL = {"gate": (24, 5120), "up": (23, 5120), "down": (9, 25600)}               # bring-up: real row bytes, few rows
N_FULL, N_HALF, BYTES_FULL = 7_208_960, 3_604_480, 50_331_648_000
FILLER_SEED = 20261111

# the configurations measure() times: (name, U or None for bulk, S or None for every row)
SPARSE = [("all_U64", 64, None), ("all_U128", 128, None), ("S1e4_U128", 128, 10 ** 4), ("S1e5_U128", 128, 10 ** 5),
          ("S1e6_U128", 128, 10 ** 6)]
BULK = ("bulk", None, None)
REPEATS = {"sparse": 100, "bulk": 15}          # per round; two interleaved rounds -> 200 and 30 samples
WARMUP_MS = 300
N_VERIFY = 3                                   # fresh keys per configuration at full scale

# ------------------------------------------------------------------------------------------------- tables and launchers
def make_filler(shapes, layers, seed):
    # random bytes from a seeded generator, one CUDA allocation per tensor, table order (layer-major: gate, up, down)
    ts, g = [], torch.Generator(device="cuda")
    for L in range(layers):
        for k, kind in enumerate(KINDS):
            g.manual_seed(seed * 4096 + L * 3 + k)
            ts.append(torch.randint(0, 256, shapes[kind], dtype=torch.uint8, device="cuda", generator=g))
    torch.cuda.synchronize()
    return ts

def check_tensors(ts, shapes, layers):
    # host checks of the table before any launch (memory safety: every address a kernel derives must lie inside a tensor); raises on any mismatch
    if len(ts) != 3 * layers: raise ValueError(f"table: {len(ts)} tensors, expected {3 * layers}")
    iv = []
    for i, t in enumerate(ts):
        r, c = shapes[KINDS[i % 3]]
        ok = (t.is_cuda and t.dtype == torch.uint8 and t.dim() == 2 and tuple(t.shape) == (r, c) and t.is_contiguous()
              and t.storage_offset() == 0 and t.untyped_storage().nbytes() == r * c and t.data_ptr() % 256 == 0
              and t.data_ptr() % 16 == 0 and c % 128 == 0 and c % 64 == 0 and c < 2 ** 31)
        if not ok:
            raise ValueError(f"table entry {i} ({KINDS[i % 3]} of layer {i // 3}): shape {tuple(t.shape)} dtype {t.dtype} "
                             f"contiguous {t.is_contiguous()} offset {t.storage_offset()} ptr {t.data_ptr():#x}; expected ({r}, {c}) uint8")
        iv.append((t.data_ptr(), t.data_ptr() + r * c))
    iv.sort()
    for (a0, a1), (b0, b1) in zip(iv, iv[1:]):
        if a1 > b0: raise ValueError("table: two tensors overlap")
    n = sum(shapes[KINDS[i % 3]][0] for i in range(len(ts)))
    if n >= 2 ** 31: raise ValueError("table: too many rows")

def make_tables(ts, layers):
    # the full table and, for 128 layers, the 64-layer prefix (same allocations, own device arrays)
    tabs = {f"L{layers}": core.Table(tensors=ts)}
    if layers == LAYERS: tabs["L64"] = core.Table(tensors=ts[: 3 * (LAYERS // 2)])
    return tabs

def make(tab, U, S):
    # the launchers behind core's published numbers: core.DEFAULTS[U] with bounds checks; bulk UNR4 ld0 with checks
    if U is None: return core.Bulk(tab, UNR=4, ld=0, check=True)
    return core.Challenge(tab, U=U, S=S)

def reference(tab, U, S, seed):
    return core.bulk_reference(tab, seed) if U is None else core.reference(tab, U, seed, S)

def response_hash(seed, nh_sum):
    # v0 response: BLAKE3 keyed hash, key words from the challenge key, of the 64-bit sum (8 bytes, little endian)
    msg = np.frombuffer(int(nh_sum & M64).to_bytes(8, "little"), dtype=np.uint8)
    return core_b3.blake3_keyed(core_b3.key_words_np(seed), msg)

def timed(obj, repeats, warmup_ms, base):
    # common.timeit's protocol (warm-up >= warmup_ms, then `repeats` single challenges); seeds base +- k, so every key
    # of every call is fresh as long as the bases are 2^24 apart. Returns timeit's dict plus last_seed, the seed of the
    # last timed challenge (timeit counts on from the warm-up, so it is base + warm-ups + repeats)
    box = [0]
    def go(s, f=obj.launch, b=base, box=box):
        box[0] = s; f(b + s)
    t = common.timeit(go, repeats=repeats, warmup_ms=warmup_ms, inner=1)
    t["last_seed"] = base + box[0]
    return t

def useful_bytes(tab, U, S):
    return tab.n_bytes if U is None else (tab.N if S is None else S) * U

def stats(ts):
    a = np.asarray(ts, dtype=np.float64)
    return dict(n=int(a.size), mean_us=float(a.mean()), sd_us=float(a.std(ddof=1)) if a.size > 1 else 0.0,
                min_us=float(a.min()), median_us=float(np.median(a)), p99_us=float(np.percentile(a, 99)),
                max_us=float(a.max()))

def log(rec):
    os.makedirs(os.path.dirname(RESULTS), exist_ok=True)
    rec = dict(module="rt_honest", **rec, job=JOB, time=time.strftime("%Y-%m-%dT%H:%M:%S"))
    with open(RESULTS, "a") as f: f.write(json.dumps(rec) + "\n")

def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)

# ------------------------------------------------------------------------------------------------- declared codes
_FILE_KEYS = ("codes_file", "codes_path", "codes", "file", "path", "filename", "data", "bin")
_KIND_KEYS = ("kind", "proj", "matrix", "which", "type", "role")

class _Unreadable(ValueError):
    pass                                       # the manifest's structure is not understood: fall back to the listing

def _entries(man):
    # the manifest's tensor entries as (name, info dict)
    if isinstance(man, list):
        return ([(str(e.get("name") or e.get("key") or e.get("tensor") or ""), e) for e in man if isinstance(e, dict)]
                + [(e, {"file": e}) for e in man if isinstance(e, str)])
    if isinstance(man, dict):
        for key in ("tensors", "files", "entries", "codes", "matrices", "items", "weights"):
            v = man.get(key)
            if isinstance(v, list) and v: return _entries(v)
            if isinstance(v, dict) and v and all(isinstance(x, (dict, str)) for x in v.values()):
                return [(str(k), x if isinstance(x, dict) else {"file": x}) for k, x in v.items()]
        cand = [(str(k), v) for k, v in man.items() if isinstance(v, dict)]
        if cand: return cand
    raise _Unreadable("manifest: no list of tensor entries found")

def _kind_of(texts):
    found = set()
    for s in texts:
        if not isinstance(s, str): continue
        s = s.lower()
        if s in KINDS: found.add(s); continue
        found |= set(re.findall(r"(?:^|[^a-z])(gate|up|down)(?:_?proj)?(?=[^a-z]|$)", s))
    return found.pop() if len(found) == 1 else None

def _layer_of(texts):
    for pat in (r"layers?[._\-/]?(\d+)", r"(?:^|[^a-z0-9])l(\d+)(?![0-9])", r"(?:^|[^a-z0-9])(\d+)(?=[._\-/])"):
        for s in texts:
            if not isinstance(s, str): continue
            m = re.search(pat, s.lower())
            if m: return int(m.group(1))
    return None

def _from_manifest(d, man):
    # {(layer, kind): path} from the manifest. Structure not understood -> _Unreadable; a manifest that contradicts the
    # expected table (wrong shape, two entries for one matrix) -> ValueError, which is final
    slot = {}
    for name, info in _entries(man):
        if isinstance(info.get("codes"), dict): info = {**info, **info["codes"]}
        f = next((info[k] for k in _FILE_KEYS if isinstance(info.get(k), str)), None)
        if f is None and name and os.path.isfile(os.path.join(d, name)): f = name
        texts = [name, f] + [info.get(k) for k in ("name", "key", "tensor")]
        if any(isinstance(s, str) and "scale" in s.lower() for s in [name, f]): continue          # scales, not codes
        dt = str(info.get("dtype", "uint8")).lower()
        if not ("8" in dt or "e4m3" in dt): continue                                                # not a code tensor
        if f is None: raise _Unreadable(f"manifest entry {name!r}: no file")
        kind = _kind_of([info.get(k) for k in _KIND_KEYS] + texts)
        layer = info.get("layer", info.get("layer_idx", info.get("layer_index")))
        layer = int(layer) if isinstance(layer, (int, str)) and str(layer).isdigit() else _layer_of(texts)
        if kind is None or layer is None or not 0 <= layer < LAYERS:
            raise _Unreadable(f"manifest entry {name!r} ({f}): cannot tell layer/kind (got {layer}, {kind})")
        shp = info.get("shape")
        if shp is not None and [int(x) for x in shp] != list(SHAPES[kind]):
            raise ValueError(f"manifest entry {name!r}: shape {shp}, expected {list(SHAPES[kind])} for {kind}")
        if (layer, kind) in slot: raise ValueError(f"manifest: two entries for layer {layer} {kind}")
        slot[(layer, kind)] = os.path.join(d, f)
    miss = [(L, k) for L in range(LAYERS) for k in KINDS if (L, k) not in slot]
    if miss: raise _Unreadable(f"manifest: {len(miss)} of {3 * LAYERS} code tensors not found, e.g. {miss[:3]}")
    return slot

def _from_listing(d):
    # {(layer, kind): path} from the directory: files of exactly one matrix's size whose name gives the layer and the
    # kind (e.g. L045_down_codes.u8); names with "scale" and the manifest are skipped; two files for one matrix -> error
    sizes = {r * c for r, c in SHAPES.values()}
    slot = {}
    for f in sorted(os.listdir(d)):
        p = os.path.join(d, f)
        if f == "manifest.json" or "scale" in f.lower() or not os.path.isfile(p) or os.path.getsize(p) not in sizes:
            continue
        kind, layer = _kind_of([f]), _layer_of([f])
        if kind is None or layer is None or not 0 <= layer < LAYERS: continue
        if (layer, kind) in slot: raise ValueError(f"listing: two files for layer {layer} {kind}: {slot[(layer, kind)]}, {p}")
        slot[(layer, kind)] = p
    miss = [(L, k) for L in range(LAYERS) for k in KINDS if (L, k) not in slot]
    if miss: raise ValueError(f"listing: {len(miss)} of {3 * LAYERS} code files missing, e.g. {miss[:3]} (use --index)")
    return slot

def codes_files(d, index=None):
    # the 384 code files in table order, host-checked: one per (layer, kind), each a regular file with exactly
    # rows x row bytes, no file twice. Source: --index if given, else the manifest, else (manifest structure not
    # understood) the directory listing. Returns ([(path, (rows, row bytes))], how). Raises (never touches the GPU) on
    # any doubt.
    man_path = os.path.join(d, "manifest.json")
    if not os.path.isfile(man_path): raise FileNotFoundError(f"{man_path} missing (the manifest is written last)")
    if index:
        lst = json.load(open(index))
        if not (isinstance(lst, list) and len(lst) == 3 * LAYERS and all(isinstance(x, str) for x in lst)):
            raise ValueError(f"--index must be a JSON list of {3 * LAYERS} paths")
        order, how = [(os.path.join(d, p), SHAPES[KINDS[i % 3]]) for i, p in enumerate(lst)], f"index {index}"
    else:
        try:
            slot, how = _from_manifest(d, json.load(open(man_path))), "manifest"
        except _Unreadable as e:
            slot, how = _from_listing(d), f"directory listing (manifest not understood: {e})"
        order = [(slot[(L, k)], SHAPES[k]) for L in range(LAYERS) for k in KINDS]
    seen = set()
    for p, (r, c) in order:
        if not os.path.isfile(p): raise ValueError(f"{p}: not a regular file")
        if os.path.getsize(p) != r * c: raise ValueError(f"{p}: {os.path.getsize(p)} bytes, expected {r * c}")
        rp = os.path.realpath(p)
        if rp in seen: raise ValueError(f"{p}: listed twice")
        seen.add(rp)
    return order, how

def load_codes(order):
    ts = []
    for p, (r, c) in order:
        a = np.fromfile(p, dtype=np.uint8)
        if a.size != r * c: raise ValueError(f"{p}: read {a.size} bytes, expected {r * c}")
        t = torch.empty((r, c), dtype=torch.uint8, device="cuda")
        t.copy_(torch.from_numpy(a).view(r, c))
        ts.append(t)
    torch.cuda.synchronize()
    return ts

# ------------------------------------------------------------------------------------------------------ provenance
def module_hash():
    # sha256 of this file (recorded in every run row)
    return _sha256(os.path.abspath(__file__))

def provenance():
    return dict(module_hash=module_hash(), core_sha256=CORE_SHA256, core_b3_sha256=_sha256(os.path.join(CR, "core_b3.py")),
                common_sha256=_sha256(os.path.join(CR, "reads_common.py")))

# ------------------------------------------------------------------------------------------------------------- check
def check():
    h0 = module_hash()
    say(f"BRINGUP verifier hash {h0[:12]}; core.py sha256 {CORE_SHA256[:12]}")
    if not core_b3.test_vectors(): print("BRINGUP FAILED (BLAKE3 test vectors)"); raise SystemExit(1)
    n = 0
    def one(obj, tab, U, S, seed, label):
        nonlocal n
        got = obj.response(seed); torch.cuda.synchronize(); err = obj.error(); n += 1
        ref = reference(tab, U, S, seed)
        if got != ref or err:
            print(f"FAIL {label} seed={seed}: {got:#x} vs {ref:#x} err={err}", flush=True); raise SystemExit(1)
        response_hash(seed, got)
    def drive(tname, tab, configs, sbase):
        nonlocal n
        for i, (name, U, S) in enumerate(configs):
            obj = make(tab, U, S)
            label = f"{tname} {name}"
            for seed in (sbase + 10 * i + 1, -(sbase + 10 * i + 2)):
                one(obj, tab, U, S, seed, label)
            t = timed(obj, 2, 1, sbase + (i + 1) * (1 << 24))         # the timing path measure() uses (nothing logged)
            torch.cuda.synchronize()
            last = int(obj.out.item()) & M64; ref = reference(tab, U, S, t["last_seed"]); n += 1
            if obj.error() or last != ref:
                print(f"FAIL {label}: after the timing path: last response {last:#x} vs {ref:#x} err={obj.error()}", flush=True)
                raise SystemExit(1)
            one(obj, tab, U, S, sbase + 10 * i + 3, label)
            say(f"{label:24s} N={tab.N} M={tab.M} ok ({n} checks so far) {obj.info()}")
    ts = make_filler(SMALL, LAYERS, FILLER_SEED + 1)
    check_tensors(ts, SMALL, LAYERS)
    tabs = make_tables(ts, LAYERS)
    drive("small_L128", tabs["L128"], SPARSE + [BULK], 1000)
    drive("small_L64", tabs["L64"], SPARSE, 2000)
    del tabs, ts; torch.cuda.empty_cache()
    ts = make_filler(SHAPES, 3, FILLER_SEED)                         # the first 3 layers at full size
    check_tensors(ts, SHAPES, 3)
    tabs = make_tables(ts, 3)
    drive("full_L3", tabs["L3"], SPARSE + [BULK], 3000)
    say(f"every configuration agrees with core's references ({n} checks in all)")
    if module_hash() != h0: print("BRINGUP ABORTED: source changed during the run"); raise SystemExit(1)
    print("CHECK PASS", flush=True)

# ----------------------------------------------------------------------------------------------------------- measure
def measure(a):
    if bool(a.filler) == bool(a.codes): raise SystemExit("measure: give exactly one of --filler and --codes DIR")
    t0 = time.time()
    tag = a.tag or ("filler" if a.filler else os.path.basename(os.path.normpath(a.codes)))
    seed0 = (zlib.crc32(tag.encode()) % 1024 + 1) << 44
    src = dict(data="filler", filler_seed=FILLER_SEED)
    if a.codes:
        order, how = codes_files(a.codes, a.index)                   # host checks before the GPU is touched
        say(f"codes: 384 files from {how}")
        src = dict(data="codes", codes_dir=os.path.abspath(a.codes), index=a.index, codes_source=how,
                   manifest_sha256=_sha256(os.path.join(a.codes, "manifest.json")),
                   files=[os.path.relpath(p, a.codes) for p, _ in order],
                   newest_mtime=max(os.path.getmtime(p) for p, _ in order))
        ts = load_codes(order)
    else:
        ts = make_filler(SHAPES, LAYERS, FILLER_SEED)
    check_tensors(ts, SHAPES, LAYERS)
    tabs = make_tables(ts, LAYERS)
    assert tabs["L128"].N == N_FULL and tabs["L64"].N == N_HALF and tabs["L128"].n_bytes == BYTES_FULL
    zero = sum(int(t.numel() - torch.count_nonzero(t).item()) for t in ts) / BYTES_FULL
    dev = torch.cuda.get_device_properties(0)
    run = dict(kind="run", tag=tag, **src, **provenance(), layers=LAYERS, rows=N_FULL, bytes=BYTES_FULL, zero_byte_frac=zero,
               gpu=torch.cuda.get_device_name(0), gpu_uuid=str(getattr(dev, "uuid", "")), l2_fetch=core.l2_fetch(),
               torch=torch.__version__, load_s=time.time() - t0, seed0=seed0)
    log(run)
    say(f"table: {tag} ({src['data']}), {len(ts)} tensors, {N_FULL} rows, {BYTES_FULL / 1e9:.2f} GB, zero bytes "
        f"{zero:.4f}, loaded in {run['load_s']:.0f}s; l2 fetch {run['l2_fetch']}; GPU {run['gpu']} {run['gpu_uuid']}")
    plan = [(L, name, U, S) for name, U, S in SPARSE for L in ("L128", "L64")] + [("L128",) + BULK]
    objs = {(L, name): make(tabs[L], U, S) for L, name, U, S in plan}
    # ---- verify: N_VERIFY fresh keys per configuration, kernel sum against core's slow reference; BLAKE3 response
    ok = True
    for i, (L, name, U, S) in enumerate(plan):
        obj, tab = objs[(L, name)], tabs[L]
        for k in range(N_VERIFY):
            seed = seed0 + i * 1000 + k + 1
            got = obj.response(seed); torch.cuda.synchronize(); err = obj.error()
            r0 = time.time(); ref = reference(tab, U, S, seed); rs = time.time() - r0
            match = got == ref and err == 0
            ok &= match
            log(dict(kind="verify", tag=tag, data=src["data"], layers=int(L[1:]), config=name, unit_bytes=U, S=S,
                     rows=tab.N if S is None else S, seed=seed, key=f"{core.key_of(seed):016x}", got=f"{got:016x}",
                     ref=f"{ref:016x}", err=err, match=match, response_blake3=response_hash(seed, got), ref_s=rs,
                     bulk_ref="full table" if U is None else None))
            say(f"verify {L} {name:10s} seed {seed}: {'OK  ' if match else 'FAIL'} {got:016x} vs {ref:016x} err={err} "
                f"(reference {rs:.1f}s)")
    if not ok:
        print("MEASURE ABORTED: a kernel sum disagrees with the reference; nothing timed", flush=True); raise SystemExit(1)
    # ---- the final hash on the host (core_b3's numpy reference), timed separately: 200 fresh keys
    hs, hk = [], []
    for k in range(200):
        seed = seed0 + (1 << 39) + k
        s = (seed * 0x9E3779B97F4A7C15) & M64
        c0 = time.perf_counter(); kw = core_b3.key_words_np(seed); c1 = time.perf_counter()
        core_b3.blake3_keyed(kw, np.frombuffer(s.to_bytes(8, "little"), dtype=np.uint8)); c2 = time.perf_counter()
        hk.append((c1 - c0) * 1e6); hs.append((c2 - c1) * 1e6)
    log(dict(kind="hash_time", tag=tag, impl="core_b3.blake3_keyed (numpy reference), 8-byte message, one compression",
             blake3=stats(hs), key_words=stats(hk), blake3_us=hs, key_words_us=hk))
    say(f"host BLAKE3 of the sum (numpy reference): median {np.median(hs):.1f} us, p99 {np.percentile(hs, 99):.1f} us; "
        f"key words median {np.median(hk):.1f} us")
    # ---- timing: two interleaved rounds; 100 + 100 samples per sparse configuration, 15 + 15 for bulk
    samples, lasts = {}, []
    for rnd in ("a", "b"):
        for i, (L, name, U, S) in enumerate(plan):
            obj, tab = objs[(L, name)], tabs[L]
            reps = REPEATS["bulk" if U is None else "sparse"]
            base = seed0 + (1 << 40) + (2 * i + (rnd == "b")) * (1 << 24)
            t = timed(obj, reps, WARMUP_MS, base)
            torch.cuda.synchronize(); err = obj.error()
            last = int(obj.out.item()) & M64                          # response of the last timed challenge
            if err: ok = False
            samples.setdefault((L, name), []).extend(t["times_us"])
            lasts.append((L, name, U, S, rnd, t["last_seed"], last))
            ub = useful_bytes(tab, U, S)
            log(dict(kind="time", tag=tag, data=src["data"], layers=int(L[1:]), config=name, unit_bytes=U, S=S,
                     rows=tab.N if S is None else S, useful_bytes=ub, footprint_bytes=tab.n_bytes, round=rnd,
                     seed_base=base, warmup_ms=WARMUP_MS, err=err, last_out=f"{last:016x}", **t,
                     p99_us=float(np.percentile(t["times_us"], 99)), **core.row_fields(t, ub), **obj.info()))
            say(f"round {rnd} {L} {name:10s} mean {t['mean_us']:9.2f} sd {t['sd_us']:6.2f} min {t['min_us']:9.2f} "
                f"max {t['max_us']:9.2f} us (n={reps}) err={err}")
    # ---- pooled summaries
    print(f"\n{'layers':6s} {'config':10s} {'n':>4s} {'mean':>9s} {'sd':>7s} {'min':>9s} {'median':>9s} {'p99':>9s} "
          f"{'max':>9s}  (us)  rows/s    useful GB/s", flush=True)
    for L, name, U, S in plan:
        tab = tabs[L]; st = stats(samples[(L, name)])
        rows = tab.N if S is None else S
        ub = useful_bytes(tab, U, S)
        rm = {r: float(np.mean(samples[(L, name)][j * REPEATS['bulk' if U is None else 'sparse']:
                                                (j + 1) * REPEATS['bulk' if U is None else 'sparse']]))
              for j, r in enumerate(("a", "b"))}
        log(dict(kind="summary", tag=tag, data=src["data"], layers=int(L[1:]), config=name, unit_bytes=U, S=S, rows=rows,
                 useful_bytes=ub, footprint_bytes=tab.n_bytes, **st, round_means=rm, rows_per_s=rows / (st["mean_us"] * 1e-6),
                 GBps_useful=ub / (st["mean_us"] * 1e-6) / 1e9, frac_peak=ub / (st["mean_us"] * 1e-6) / common.PEAK_BW))
        print(f"{L:6s} {name:10s} {st['n']:4d} {st['mean_us']:9.2f} {st['sd_us']:7.2f} {st['min_us']:9.2f} "
              f"{st['median_us']:9.2f} {st['p99_us']:9.2f} {st['max_us']:9.2f}  {rows / (st['mean_us'] * 1e-6) / 1e9:6.2f}G "
              f"{ub / (st['mean_us'] * 1e-6) / 1e9:8.1f}   rounds a/b {rm['a']:.2f}/{rm['b']:.2f}", flush=True)
    # ---- the last timed challenge of every sparse round against the reference (bulk: its 3 keys above suffice)
    for L, name, U, S, rnd, seed, last in lasts:
        if U is None: continue
        ref = reference(tabs[L], U, S, seed)
        ok &= ref == last
        log(dict(kind="verify_timed", tag=tag, data=src["data"], layers=int(L[1:]), config=name, round=rnd, seed=seed,
                 got=f"{last:016x}", ref=f"{ref:016x}", match=ref == last))
        say(f"verify last timed {L} {name:10s} round {rnd}: {'OK' if ref == last else 'FAIL'}")
    if not ok: print("MEASURE WARNING: an error flag or a timed response was wrong", flush=True); raise SystemExit(1)
    say(f"measure done ({time.time() - t0:.0f}s)")

def inspect(a):
    order, how = codes_files(a.codes, a.index)
    print(f"source: {how}")
    for i, (p, shp) in enumerate(order):
        if i < 6 or i >= len(order) - 3: print(f"layer {i // 3:3d} {KINDS[i % 3]:4s} {os.path.relpath(p, a.codes)} {shp}")
    print(f"INSPECT OK: {len(order)} code files, {sum(r * c for _, (r, c) in order)} bytes")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("check", "measure", "inspect"))
    ap.add_argument("--filler", action="store_true")
    ap.add_argument("--codes")
    ap.add_argument("--index")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    if a.mode == "check": check()
    elif a.mode == "measure": measure(a)
    else: inspect(a)

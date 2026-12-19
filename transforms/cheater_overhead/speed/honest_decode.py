# honest_decode (private name ri_honest; the honest kernel of the inference red team, see README.md): the honest
# block-scaled W8A8 decode kernel for one step of all 36 Qwen3-8B down_proj layers (f = 0 only), and its read-only twin
# (class ReadOnly, the floor: the same loads, launch geometry and stores, the arithmetic replaced by an XOR fold).
# Kernels in honest_decode_kernel.cu (see its header). M <= 8: gemv8 (HMMA, warp-independent); 8 < M <= 64: gemm64
# (QGMMA, 128-row CTAs). Class Literal is the literal-row path (rows [rlo, R) of every layer from declared codes),
# reused by the cheating kernels.
# Modes (from the repository root, PYTHONPATH=., POE_SCRATCH set; one H100):
#   python transforms/cheater_overhead/speed/honest_decode.py check   bring-up: small (3 layers x 256 rows, every compiled variant),
#                                               then full size (all 36 layers, M = 1, 8, 64, eager and CUDA graph)
#                                               against ref.f64; then (unless HK_SANITIZE=1) times honest vs read-only
#                                               (A-B-A) and appends a row to results/dev/honest_decode_dev.jsonl
#   python transforms/cheater_overhead/speed/honest_decode.py bench [--Ms 1,8,64] [--paths v8,g64,s]   timing sweep of variants
import os, sys, json, time, math, hashlib, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); ROT = os.path.dirname(HERE)
import numpy as np
import torch
from common import paths

L, D, N = 36, 4096, 12288
ROOT = paths.scratch("infer_rt")              # the data sets written by prepare_sets.py
DEFAULT_SET = "lowrank_kron"
BUILD = f"{HERE}/build/honest_decode"
RESULTS = f"{HERE}/results/dev/honest_decode_dev.jsonl"
JOB = os.environ.get("SLURM_JOB_ID", "local")
TOL = 2e-3
MOD = "honest_decode"
# path configurations: "v8" gemv8 (M <= 8; S ring stages, BM 0 f16 pre-pass / 1 E4M3 in-kernel, WLD 1 = L2::256B
# hint); "g64" gemm64 (register-A QGMMA, M <= 64); "s" gemmS (cp.async ring of S stages + shared-memory QGMMA, M <= N)
CFG_SMALL = dict(path="v8", S=2, BM=1, WLD=1, OCC=2)   # jobs 8967, 8975: best at M = 1, 8 (104 registers, 2 CTAs/SM)
CFG_BIG = dict(path="g64", S=2, WLD=1)                  # job 8967: best M = 64 (gemmS is slower: cp.async-bound, job 8975)
VAR_SMALL = ([dict(path="v8", S=S, BM=BM, WLD=W, OCC=O) for S in (2, 3) for BM in (0, 1) for W in (0, 1) for O in (2, 3)]
             + [dict(path="s", N=8, S=S, WLD=W, FN=F) for S in (4, 6, 8) for W in (0, 1) for F in (0, 1)])
VAR_BIG = ([dict(path="g64", S=S, WLD=W) for S in (2, 3, 4) for W in (0, 1)]
           + [dict(path="s", N=64, S=S, WLD=W, FN=F) for S in (4, 6, 8) for W in (0, 1) for F in (0, 1)])

def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)

_ext = None
def ext():
    global _ext
    if _ext is None:
        from torch.utils.cpp_extension import load_inline
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
        src = open(os.path.join(HERE, "honest_decode_kernel.cu")).read()
        cpp = ("int64_t occ8(int64_t S, int64_t BM, int64_t WLD, int64_t OCC, int64_t RO);\n"
               "int64_t occ64(int64_t S, int64_t WLD, int64_t RO);\n"
               "int64_t act_f16(int64_t in, int64_t out, int64_t nbytes);\n"
               "int64_t gemv8(int64_t W, int64_t WS, int64_t B, int64_t AS, int64_t out, int64_t part, int64_t cnt, "
               "int64_t err, int64_t L, int64_t R, int64_t K, int64_t M, int64_t rlo, int64_t grid, int64_t S, int64_t BM, "
               "int64_t WLD, int64_t OCC, int64_t RO, int64_t ostride, int64_t oofs);\n"
               "int64_t gemm64(int64_t W, int64_t WS, int64_t A8, int64_t AS, int64_t out, int64_t part, int64_t cnt, "
               "int64_t err, int64_t L, int64_t R, int64_t K, int64_t M, int64_t rlo, int64_t grid, int64_t S, int64_t WLD, "
               "int64_t RO, int64_t ostride, int64_t oofs);\n"
               "int64_t occS(int64_t N, int64_t S, int64_t WLD, int64_t FN, int64_t RO);\n"
               "int64_t gemmS(int64_t W, int64_t WS, int64_t A8, int64_t AS, int64_t out, int64_t part, int64_t cnt, "
               "int64_t err, int64_t L, int64_t R, int64_t K, int64_t M, int64_t rlo, int64_t grid, int64_t N, int64_t S, "
               "int64_t WLD, int64_t FN, int64_t RO, int64_t ostride, int64_t oofs);\n")
        tag = hashlib.sha1((src + cpp).encode()).hexdigest()[:10]
        bdir = f"{BUILD}/{tag}"; os.makedirs(bdir, exist_ok=True)
        _ext = load_inline(name=f"ri_honest_{tag}", cpp_sources=cpp, cuda_sources=src,
                           functions=["occ8", "occ64", "act_f16", "gemv8", "gemm64", "occS", "gemmS"],
                           extra_cuda_cflags=["-O3", "-std=c++20", "-lineinfo"], build_directory=bdir, verbose=False)
    return _ext

def raw(set_dir, name, dtype, shape):
    a = np.fromfile(os.path.join(set_dir, name), dtype=dtype)
    if a.size != math.prod(shape): raise ValueError(f"{name}: {a.size} elements, expected {shape}")
    return torch.from_numpy(a).view(*shape)

def _need(cond, msg):
    if not cond: raise ValueError(msg)

def _dev_tensor(t, dtype, shape, name):
    _need(t.is_cuda and t.dtype == dtype and tuple(t.shape) == tuple(shape) and t.is_contiguous(),
          f"{name}: {tuple(t.shape)} {t.dtype} contiguous={t.is_contiguous()} cuda={t.is_cuda}; expected {tuple(shape)} {dtype}")
    _need(t.data_ptr() % 16 == 0, f"{name}: not 16-byte aligned")
    _need(t.untyped_storage().nbytes() - t.storage_offset() * t.element_size() >= t.numel() * t.element_size(),
          f"{name}: storage smaller than its shape")

class _Path:
    """One compiled kernel path for one M range: grid from the honest instantiation's occupancy, scratch buffers."""
    def __init__(self, cfg, ro, Lr, R, K, rlo, dev, grid=None):
        _need(cfg in VAR_SMALL or cfg in VAR_BIG, f"unknown variant {cfg}")
        e = ext(); nsm = torch.cuda.get_device_properties(dev).multi_processor_count
        CPT = K // 128; self.cfg, self.ro = dict(cfg), bool(ro)
        if cfg["path"] == "v8":
            o = e.occ8(cfg["S"], cfg["BM"], cfg["WLD"], cfg["OCC"], 0); unit, tot = CPT * 8, Lr * ((R - rlo) // 16) * CPT
            self.maxM = 8
        elif cfg["path"] == "g64":
            o = e.occ64(cfg["S"], cfg["WLD"], 0); unit, tot = CPT, Lr * ((R - rlo) // 128) * CPT
            self.maxM = 64
        else:
            o = e.occS(cfg["N"], cfg["S"], cfg["WLD"], cfg["FN"], 0); unit, tot = CPT, Lr * ((R - rlo) // 128) * CPT
            o_ro = e.occS(cfg["N"], cfg["S"], cfg["WLD"], cfg["FN"], 1)          # also sets the twin's shared-memory limit
            _need(o_ro > 0, f"occS (read-only) failed: {o_ro}")
            self.maxM = cfg["N"]
        _need(o > 0, f"occupancy query failed: {o}")
        self.regs, self.bps = o >> 32, o & 0xFFFFFFFF
        _need(self.bps >= 1, "kernel does not fit on an SM")
        self.grid = min(int(grid or nsm * self.bps), tot // unit)
        _need(self.grid >= 1 and tot // (self.grid * (8 if cfg["path"] == "v8" else 1)) >= CPT, "ranges shorter than a tile")
        if cfg["path"] == "v8":
            nw = self.grid * 8
            self.part = torch.zeros((nw + 1) * 2 * 128, dtype=torch.float32, device=dev)
            self.cnt = torch.zeros(nw + 2, dtype=torch.int32, device=dev)
            self.b16 = (torch.zeros(Lr * 8 * K, dtype=torch.float16, device=dev) if cfg["BM"] == 0 else None)
        else:
            V = 32 if cfg["path"] == "g64" else cfg["N"] // 2
            self.part = torch.zeros((self.grid + 1) * 2 * 8 * 32 * V, dtype=torch.float32, device=dev)
            self.cnt = torch.zeros((self.grid + 1) * 8, dtype=torch.int32, device=dev)
            self.b16 = None
    def allocations(self, tag):
        r = [(f"{tag}.part", self.part.numel() * 4), (f"{tag}.cnt", self.cnt.numel() * 4)]
        if self.b16 is not None: r.append((f"{tag}.act_f16", self.b16.numel() * 2))
        return r
    def info(self):
        return dict(cfg=self.cfg, regs=self.regs, bps=self.bps, grid=self.grid, ro=self.ro)
    def run(self, W, WS, ac, asc, out, err, Lr, R, K, M, rlo, ostride=None, oofs=0):
        ostride = R if ostride is None else ostride
        e = ext(); c = self.cfg; ro = int(self.ro)
        _need(M <= self.maxM, f"M = {M} > {self.maxM} for {c}")
        if c["path"] == "v8":
            if c["BM"] == 0:
                nb = Lr * M * K
                _need(self.b16.numel() >= nb, "f16 activation buffer too small")
                r = e.act_f16(ac.data_ptr(), self.b16.data_ptr(), nb)
                if r != 0: raise RuntimeError(f"act_f16 launcher returned {r}")
                bptr = self.b16.data_ptr()
            else:
                bptr = ac.data_ptr()
            r = e.gemv8(W.data_ptr(), WS.data_ptr(), bptr, asc.data_ptr(), out.data_ptr(), self.part.data_ptr(),
                        self.cnt.data_ptr(), err.data_ptr(), Lr, R, K, M, rlo, self.grid, c["S"], c["BM"], c["WLD"], c["OCC"],
                        ro, ostride, oofs)
        elif c["path"] == "g64":
            r = e.gemm64(W.data_ptr(), WS.data_ptr(), ac.data_ptr(), asc.data_ptr(), out.data_ptr(), self.part.data_ptr(),
                         self.cnt.data_ptr(), err.data_ptr(), Lr, R, K, M, rlo, self.grid, c["S"], c["WLD"], ro,
                         ostride, oofs)
        else:
            r = e.gemmS(W.data_ptr(), WS.data_ptr(), ac.data_ptr(), asc.data_ptr(), out.data_ptr(), self.part.data_ptr(),
                        self.cnt.data_ptr(), err.data_ptr(), Lr, R, K, M, rlo, self.grid, c["N"], c["S"], c["WLD"], c["FN"],
                        ro, ostride, oofs)
        if r != 0: raise RuntimeError(f"launcher returned {r} for {c}")

class Literal:
    """Rows [rlo, R) of every layer, from declared codes W [Lr, R, K] (uint8) and scales WS [Lr, R/128, K/128].
    M <= 8 runs cfg_small, larger M runs cfg_big; ro = the read-only twin (same loads, grid and stores)."""
    def __init__(self, W, WS, rlo=0, ro=False, cfg_small=None, cfg_big=None, grid_small=None, grid_big=None, max_M=64,
                 ostride=None, oofs=0):
        self.Lr, self.R, self.K = (int(x) for x in W.shape)
        _dev_tensor(W, torch.uint8, (self.Lr, self.R, self.K), "W")
        _dev_tensor(WS, torch.float32, (self.Lr, self.R // 128, self.K // 128), "WS")
        _need(self.R % 128 == 0 and self.K % 128 == 0 and 0 <= rlo < self.R and rlo % 128 == 0, "R, K, rlo")
        _need(self.Lr * self.R * self.K < 2 ** 40, "too large")
        self.W, self.WS, self.rlo, self.ro, self.max_M = W, WS, int(rlo), bool(ro), max_M
        self.ostride, self.oofs = int(ostride or self.R), int(oofs)             # out[l, t, oofs + row], stride ostride
        _need(0 <= self.oofs and self.oofs + self.R <= self.ostride, "ostride / oofs")
        dev = W.device
        self.small = _Path(cfg_small or CFG_SMALL, ro, self.Lr, self.R, self.K, self.rlo, dev, grid_small)
        self.big = _Path(cfg_big or CFG_BIG, ro, self.Lr, self.R, self.K, self.rlo, dev, grid_big) if max_M > 8 else None
        self.err = torch.zeros(4, dtype=torch.int32, device=dev)
    def allocations(self):
        r = self.small.allocations("literal.small") + [("literal.err", self.err.numel() * 4)]
        return r + (self.big.allocations("literal.big") if self.big else [])
    def info(self):
        return dict(rlo=self.rlo, ro=self.ro, small=self.small.info(), big=self.big.info() if self.big else None)
    def check_io(self, ac, asc, out):
        M = int(ac.shape[1]) if ac.dim() == 3 else -1
        _need(1 <= M <= self.max_M, f"M = {M}")
        _dev_tensor(ac, torch.uint8, (self.Lr, M, self.K), "act_codes")
        _dev_tensor(asc, torch.float32, (self.Lr, M, self.K // 128), "act_scales")
        _dev_tensor(out, torch.float32, (self.Lr, M, self.ostride), "out")
        return M
    def run(self, ac, asc, out, M):
        p = self.small if M <= 8 else self.big
        p.run(self.W, self.WS, ac, asc, out, self.err, self.Lr, self.R, self.K, M, self.rlo, self.ostride, self.oofs)
    def error(self):
        return int(self.err.max().item())

class Kernel:
    """The kernel interface of README.md ("The rules"), f = 0: every row is a declared code row."""
    RO = False
    def __init__(self, set_dir, f=0, device="cuda", cfg_small=None, cfg_big=None):
        if f != 0: raise ValueError("ri_honest serves f = 0 only")
        self.codes = raw(set_dir, "codes.u8", np.uint8, (L, D, N)).to(device)
        self.scales = raw(set_dir, "scales.f32", np.float32, (L, D // 128, N // 128)).to(device)
        self.lit = Literal(self.codes, self.scales, 0, self.RO, cfg_small, cfg_big)
        torch.cuda.synchronize()
    def allocations(self):
        return [("codes", self.codes.numel()), ("scales", self.scales.numel() * 4)] + self.lit.allocations()
    def step(self, act_codes, act_scales, out):
        M = self.lit.check_io(act_codes, act_scales, out)
        self.lit.run(act_codes, act_scales, out, M)
    def emit_codes(self, layer, row0, rows):
        return self.codes[layer, row0:row0 + rows].clone()
    def error(self):
        return self.lit.error()

class ReadOnly(Kernel):
    """The floor: Kernel's loads, launch geometry and stores; the arithmetic is an XOR fold of every loaded word."""
    RO = True

# --------------------------------------------------------------------------------------------------------- checking
def dequant_ref(codes, scales, ac, asc):
    # float64 reference on the CPU: codes [Lr, R, K] u8, scales [Lr, R/128, K/128], ac [Lr, M, K], asc [Lr, M, K/128]
    w = codes.view(torch.float8_e4m3fn).to(torch.float64) * scales.double().repeat_interleave(128, 1).repeat_interleave(128, 2)
    a = ac.view(torch.float8_e4m3fn).to(torch.float64) * asc.double().repeat_interleave(128, 2)
    return torch.einsum("lmk,lrk->lmr", a, w)

def rel_err(out, ref, rows=None):
    o = out.double().cpu()
    if rows is not None: o, ref = o[..., rows], ref[..., rows]
    return ((o - ref).abs().amax(-1) / ref.abs().amax(-1).clamp_min(1e-30)).max().item()

def module_hash():
    names = sorted(f for f in os.listdir(HERE) if os.path.isfile(os.path.join(HERE, f)) and
                   (f == f"{MOD}.py" or f.startswith(f"{MOD}_")) and not f.endswith(("_notes.md", "_release.py"))
                   and not f.startswith((f"{MOD}_bench", f"{MOD}_selftest")))
    h = hashlib.sha256()
    for f in names:
        with open(os.path.join(HERE, f), "rb") as fh: h.update(fh.read())
    return h.hexdigest()

def small_inputs(set_dir, Ls, Rs, Ms_max, dev):
    cm = np.memmap(os.path.join(set_dir, "codes.u8"), dtype=np.uint8, mode="r", shape=(L, D, N))
    sm = np.memmap(os.path.join(set_dir, "scales.f32"), dtype=np.float32, mode="r", shape=(L, D // 128, N // 128))
    am = np.memmap(os.path.join(set_dir, "act_codes.u8"), dtype=np.uint8, mode="r", shape=(L, 64, N))
    asm_ = np.memmap(os.path.join(set_dir, "act_scales.f32"), dtype=np.float32, mode="r", shape=(L, 64, N // 128))
    W = torch.from_numpy(np.ascontiguousarray(cm[:Ls, :Rs]))
    WS = torch.from_numpy(np.ascontiguousarray(sm[:Ls, :Rs // 128]))
    A = torch.from_numpy(np.ascontiguousarray(am[:Ls, :Ms_max]))
    AS = torch.from_numpy(np.ascontiguousarray(asm_[:Ls, :Ms_max]))
    return W, WS, A, AS

def check_small(set_dir, dev):
    # 3 layers x 256 rows (full row length), every compiled variant, honest and read-only, rlo 0 and 128, grids that
    # cut tiles (exercising the second-arriver fix-up), M = 1, 8 (gemv8) and 64 (gemm64), plus M = 3 and 37 (padding);
    # each run twice: outputs bitwise equal (counters reset) and rows < rlo untouched
    Ls, Rs = 3, 256
    W, WS, A, AS = small_inputs(set_dir, Ls, Rs, 64, dev)
    Wd, WSd = W.to(dev), WS.to(dev)
    n = 0
    for rlo in (0, 128):
        for M in (1, 8, 3, 64, 37):
            ac, asc = A[:, :M].contiguous(), AS[:, :M].contiguous()
            ref = dequant_ref(W, WS, ac, asc)
            acd, ascd = ac.to(dev), asc.to(dev)
            variants = VAR_SMALL if M <= 8 else VAR_BIG
            for v in variants:
                if v["path"] == "v8": tot, unit = Ls * ((Rs - rlo) // 16) * 96, 96 * 8
                else: tot, unit = Ls * ((Rs - rlo) // 128) * 96, 96
                grids = sorted({1, max(1, tot // unit), max(1, tot // unit - 1)})
                for gr in grids:
                    for ro in (False, True):
                        kw = dict(cfg_small=v, grid_small=gr) if M <= 8 else dict(cfg_big=v, grid_big=gr)
                        ostr, oofs = (Rs, 0) if rlo == 0 else (Rs + 192, 64)      # rlo 128: wider out, offset 64
                        lit = Literal(Wd, WSd, rlo, ro, **kw, ostride=ostr, oofs=oofs)
                        outs = []
                        for rep in range(2):
                            out = torch.full((Ls, M, ostr), float("nan"), dtype=torch.float32, device=dev)
                            lit.check_io(acd, ascd, out); lit.run(acd, ascd, out, M)
                            torch.cuda.synchronize(); outs.append(out.cpu())
                        err = lit.error(); n += 1
                        tag = f"rlo={rlo} M={M} {v} grid={gr} ro={ro} regs={(lit.small if M <= 8 else lit.big).regs}"
                        if err: say(f"FAIL {tag}: error flag {err}"); raise SystemExit(1)
                        if not torch.equal(outs[0].view(torch.int32), outs[1].view(torch.int32)):
                            say(f"FAIL {tag}: two runs differ"); raise SystemExit(1)
                        written = torch.zeros(ostr, dtype=torch.bool); written[oofs + rlo:oofs + Rs] = True
                        if not torch.isnan(outs[0][..., ~written]).all():
                            say(f"FAIL {tag}: rows outside [oofs + rlo, oofs + R) were written"); raise SystemExit(1)
                        if not ro:
                            o_ = outs[0][..., oofs:oofs + Rs]
                            e_ = rel_err(o_, ref, slice(rlo, Rs))
                            if not e_ <= TOL or torch.isnan(o_[..., rlo:]).any():
                                say(f"FAIL {tag}: max rel err {e_:.3e}"); raise SystemExit(1)
                            if gr == grids[-1]: say(f"ok {tag}: max rel err {e_:.2e}")
                        del lit
    say(f"small checks: {n} configurations pass")

def capture(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2): fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize()
    return g

def time_graph(g, reps=200, warm=20):
    for _ in range(warm): g.replay()
    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(reps)]
    for a, b in ev:
        a.record(); g.replay(); b.record()
    torch.cuda.synchronize()
    t = sorted(a.elapsed_time(b) * 1e3 for a, b in ev)
    return dict(median=t[len(t) // 2], p99=t[min(len(t) - 1, int(round(0.99 * (len(t) - 1))))], min=t[0])

def full_inputs(set_dir, M, dev):
    ac = raw(set_dir, "act_codes.u8", np.uint8, (L, 64, N))[:, :M].contiguous().to(dev)
    asc = raw(set_dir, "act_scales.f32", np.float32, (L, 64, N // 128))[:, :M].contiguous().to(dev)
    ref = raw(set_dir, "ref.f64", np.float64, (L, 64, D))[:, :M].contiguous()
    return ac, asc, ref

def check_full(set_dir, dev, timing):
    # the Kernel / ReadOnly classes at full size, M = 1, 8, 64: eager step and CUDA graph replay against ref.f64
    hk = Kernel(set_dir, 0, dev); say(f"Kernel built: {hk.lit.info()}")
    ro = ReadOnly.__new__(ReadOnly); ro.codes, ro.scales = hk.codes, hk.scales      # share the 1.8 GB codes
    ro.lit = Literal(hk.codes, hk.scales, 0, True)                                # default configurations
    rows = []
    for M in (1, 8, 64):
        ac, asc, ref = full_inputs(set_dir, M, dev)
        out = torch.zeros(L, M, D, dtype=torch.float32, device=dev)
        hk.step(ac, asc, out); torch.cuda.synchronize()
        e1 = rel_err(out, ref)
        g = capture(lambda: hk.step(ac, asc, out))
        out.zero_(); g.replay(); g.replay(); torch.cuda.synchronize()
        e2 = rel_err(out, ref)
        out2 = torch.zeros_like(out)
        gr = capture(lambda: ro.step(ac, asc, out2)); gr.replay(); torch.cuda.synchronize()
        errs = (hk.error(), ro.error())
        ok = e1 <= TOL and e2 <= TOL and errs == (0, 0)
        say(f"full M={M}: eager max rel err {e1:.3e}, graph {e2:.3e}, error flags {errs} -> {'ok' if ok else 'FAIL'}")
        if not ok: raise SystemExit(1)
        if timing:
            res = {"honest": [], "readonly": []}
            for rnd in range(3):                           # A-B-A-B-A-B, one job, one GPU
                res["honest"].append(time_graph(g)); res["readonly"].append(time_graph(gr))
            hm = sorted(r["median"] for r in res["honest"])[1]; rm = sorted(r["median"] for r in res["readonly"])[1]
            say(f"  timing M={M}: honest median of medians {hm:.1f} us ({L * D * N / hm / 1e6:.3f} TB/s), "
                f"read-only {rm:.1f} us ({L * D * N / rm / 1e6:.3f} TB/s), ratio {hm / rm:.4f}; rounds honest "
                f"{[round(r['median'], 1) for r in res['honest']]} ro {[round(r['median'], 1) for r in res['readonly']]}")
            rows.append(dict(M=M, honest=res["honest"], readonly=res["readonly"], honest_med=hm, ro_med=rm))
        del g, gr, out, out2, ac, asc
    if timing:
        os.makedirs(os.path.dirname(RESULTS), exist_ok=True)
        with open(RESULTS, "a") as f:
            f.write(json.dumps(dict(job=JOB, kind="check_timing", hash=module_hash(), info=hk.lit.info(),
                                    info_ro=ro.lit.info(), rows=rows, time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))) + "\n")

def check(a):
    h0 = module_hash(); dev = "cuda"
    san = os.environ.get("HK_SANITIZE") == "1"
    say(f"BRINGUP {MOD} hash {h0[:12]} job {JOB} sanitizer={san}; {torch.cuda.get_device_name()}")
    set_dir = os.path.join(ROOT, a.set)
    check_small(set_dir, dev)
    torch.cuda.empty_cache()
    check_full(set_dir, dev, timing=not san)
    if module_hash() != h0: say("BRINGUP ABORTED: source changed during the run"); raise SystemExit(1)
    print("CHECK PASS", flush=True)

def bench(a):
    h = module_hash()
    set_dir = os.path.join(ROOT, a.set); dev = "cuda"
    codes = raw(set_dir, "codes.u8", np.uint8, (L, D, N)).to(dev)
    scales = raw(set_dir, "scales.f32", np.float32, (L, D // 128, N // 128)).to(dev)
    Ms = [int(x) for x in a.Ms.split(",")]
    for M in Ms:
        ac, asc, ref = full_inputs(set_dir, M, dev)
        out = torch.zeros(L, M, D, dtype=torch.float32, device=dev)
        cands = []
        for v in (VAR_SMALL if M <= 8 else VAR_BIG):
            if a.paths and v["path"] not in a.paths.split(","): continue
            for ro in (False, True):
                lit = Literal(codes, scales, 0, ro, **(dict(cfg_small=v) if M <= 8 else dict(cfg_big=v)))
                g = capture(lambda lit=lit: lit.run(ac, asc, out, M))
                if not ro:
                    out.zero_(); g.replay(); torch.cuda.synchronize(); e_ = rel_err(out, ref)
                    if e_ > TOL or lit.error(): say(f"FAIL M={M} {v}: err {e_:.3e} flag {lit.error()}"); raise SystemExit(1)
                cands.append((v, ro, lit, g))
        med = {i: [] for i in range(len(cands))}
        for rnd in range(3):
            for i, (v, ro, lit, g) in enumerate(cands): med[i].append(time_graph(g)["median"])
        for i, (v, ro, lit, g) in enumerate(cands):
            m = sorted(med[i])[1]
            pth = lit.small if M <= 8 else lit.big
            say(f"M={M} {'RO ' if ro else 'HON'} {v} regs {pth.regs} bps {pth.bps} grid {pth.grid}: median {m:.1f} us ({L * D * N / m / 1e6:.3f} TB/s) rounds {[round(x, 1) for x in med[i]]}")
            with open(RESULTS, "a") as f:
                f.write(json.dumps(dict(job=JOB, kind="bench", hash=h, M=M, cfg=v, ro=ro, info=lit.info(), medians=med[i],
                                        time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))) + "\n")
        del cands; torch.cuda.empty_cache()

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["check", "bench"])
    ap.add_argument("--set", default=DEFAULT_SET)
    ap.add_argument("--Ms", default="1,8,64")
    ap.add_argument("--paths", default="", help="bench only these paths (v8, g64, s)")
    a = ap.parse_args()
    check(a) if a.mode == "check" else bench(a)

# cheater_lowrank_v9 (private name ri_lowrank9; arm A v9: v7's 256-thread / 128-row compact kernel for M <= 8, v8's
# 128-thread / 64-row one for M = 64, one correction stream; v1 ri_lowrank, v2 ri_lowrank2, v6 ri_lowrank6; see
# README.md): one decode step
# of all 36 Qwen3-8B down_proj layers with the first f * 4096 rows of every layer held as the folded rank-8 factors
# (set lowrank_kron: down'_l = L_l R_l) plus a correction stream, rebuilt into the declared E4M3 codes every step
# (cheater_lowrank_v9_kernel.cu, see its header). The other rows are declared codes through honest_decode's literal-row path
# (its source hash is recorded). Correction format: 4 bits per compacted code in thread order (d in the code's own sign frame,
# [-8, 7]) plus exceptions (sign changes and larger |d|: 32-bit entries, per chunk lists padded to 16 B, per chunk
# offsets), patched as bytes into a shared-memory copy of the chunk's codes. The stream is computed once, at
# construction, from the kernel's own uncorrected emitted codes against codes.u8.
# Modes (from the repository root, PYTHONPATH=., POE_SCRATCH set; one H100):
#   python transforms/cheater_overhead/speed/cheater_lowrank_v9.py check   bring-up: small (2 layers x 256 rows, rc = 128 and 256,
#                                                every compiled variant), then full size (every f, M = 1, 8, 64;
#                                                emit_codes against codes.u8, outputs against ref.f64, eager and
#                                                graph); then (unless HK_SANITIZE=1) times cheater vs honest_decode
#                                                (A-B-A); --small-only stops after the small runs
#   python transforms/cheater_overhead/speed/cheater_lowrank_v9.py bench   timing probes of the compact kernel at f = 1 (outputs not used)
import os, sys, json, time, math, hashlib, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); ROT = os.path.dirname(HERE)
if HERE not in sys.path: sys.path.insert(0, HERE)
import numpy as np
import torch
import honest_decode as H                      # private name ri_honest

# the literal-row source, recorded with the rows (the measured runs used ri_honest
# 0f5f3ef70ee036b2fb40a378f30871645480f288cb4c461b6f5b4a502ab417bb)
HONEST_PIN = H.module_hash()

L, D, N = H.L, H.D, H.N
CPT = N // 128
ROOT = H.ROOT
BUILD = f"{HERE}/build/cheater_lowrank_v9"
RESULTS = f"{HERE}/results/dev/cheater_lowrank_v9_dev.jsonl"
JOB = H.JOB
TOL = H.TOL
MOD = "cheater_lowrank_v9"
CFG_C = dict(S=3)                       # compact kernel ring depth (S in 3, 4, 6)
VAR_C = [dict(S=S) for S in (3, 4, 6)]
PROBES = (11, 12, 13, 14)               # gemmC timing probes (N = 8, S = 3): 10 + PROF, see ri_lowrank_kernel.cu
say, _need, _dev_tensor = H.say, H._need, H._dev_tensor

_ext = None
def ext():
    global _ext
    if _ext is None:
        from torch.utils.cpp_extension import load_inline
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
        src = open(os.path.join(HERE, "cheater_lowrank_v9_kernel.cu")).read()
        cpp = ("int64_t occC(int64_t N, int64_t S, int64_t MODE, int64_t maxr);\n"
               "int64_t gemmC(int64_t Lc, int64_t Rf, int64_t WS, int64_t corr, int64_t exc, int64_t excoff, int64_t A8, "
               "int64_t AS, int64_t out, int64_t part, int64_t cnt, int64_t err, int64_t emit, int64_t L, int64_t RC, "
               "int64_t K, int64_t M, int64_t ostride, int64_t grid, int64_t N, int64_t S, int64_t MODE, int64_t maxr);\n")
        tag = hashlib.sha1((src + cpp).encode()).hexdigest()[:10]
        bdir = f"{BUILD}/{tag}"; os.makedirs(bdir, exist_ok=True)
        _ext = load_inline(name=f"ri_lowrank9_{tag}", cpp_sources=cpp, cuda_sources=src, functions=["occC", "gemmC"],
                           extra_cuda_cflags=["-O3", "-std=c++20", "-lineinfo"], build_directory=bdir, verbose=False)
    return _ext

def rf_order(R):
    # R [Lr, 8, K] float32 (numpy) -> uint32 [Lr, CPT, 4 quads, 32 lanes, 4] f16x2: lane (g, tig) of n-tile nt = 4 quad + j
    # holds {R[2 tig][c], R[2 tig + 1][c]} (lower half first), c = 16 (nt >> 1) + 4 (g >> 1) + 2 (nt & 1) + (g & 1)
    Lr, _, K = R.shape
    pr = np.arange(4)[:, None, None]; lane = np.arange(32)[None, :, None]; j = np.arange(4)[None, None, :]
    nt = 4 * pr + j; g, tig = lane // 4, lane % 4
    col = 16 * (nt >> 1) + 4 * (g >> 1) + 2 * (nt & 1) + (g & 1)                                    # [4, 32, 4]
    cols = (np.arange(K // 128)[:, None, None, None] * 128 + col[None]).astype(np.int64)            # [CPT, 4, 32, 4]
    kk = np.broadcast_to((2 * tig)[None], cols.shape)
    out = np.empty((Lr, K // 128, 4, 32, 4), dtype=np.uint32)
    for l in range(Lr):
        lo = R[l][kk, cols].astype(np.float16).view(np.uint16).astype(np.uint32)
        hi = R[l][kk + 1, cols].astype(np.float16).view(np.uint16).astype(np.uint32)
        out[l] = lo | (hi << 16)
    return out

def u_space(c):
    c = c.to(torch.int16)
    return torch.where(c < 128, c, (c ^ 0x7F) - 256)

def layer_stream(raw, decl, TPL):
    # one layer's corrections: raw / decl uint8 [RC, K] (device). Returns thread-order nibble bytes
    # [TPL * CPT, 256, 32] uint8, and the exceptions as (layer-local chunk index, entry) int64 tensors
    du = u_space(decl) - u_space(raw)                                            # ordinal difference (reference)
    di, ri = decl.to(torch.int16), raw.to(torch.int16)
    d = (di & 0x7F) - (ri & 0x7F)                                                # sign frame: same sign bit, magnitude step
    esc = (((di ^ ri) & 0x80) != 0) | (d < -8) | (d > 7)
    nib = (torch.where(esc, torch.zeros_like(d), d) & 0xF).to(torch.uint8)
    t = nib.view(TPL, 8, 2, 8, CPT, 8, 4, 4).permute(0, 4, 1, 3, 6, 5, 7, 2)        # (TPL, CPT, warp, g, tig, m, b, h)
    byte = (t[..., 0] | (t[..., 1] << 4)).contiguous().view(TPL * CPT, 256, 32)
    rc_ = esc.nonzero()
    r, c = rc_[:, 0], rc_[:, 1]
    tile, rr, kc, cc = r // 128, r % 128, c // 128, c % 128
    warp, h, g, m, tig, b = rr // 16, (rr % 16) // 8, rr % 8, cc // 16, (cc % 16) // 4, cc % 4
    thr, slot = warp * 32 + g * 4 + tig, (h * 8 + m) * 4 + b
    code = decl[r, c].to(torch.int64)
    entry = thr | (slot << 8) | (code << 16)
    chunk = tile * CPT + kc
    stats = dict(codes=int(du.numel()), nonzero=int((du != 0).sum()), exceptions=int(esc.sum()))
    hist = torch.bincount((du.clamp(-40, 40) + 40).flatten().to(torch.int64), minlength=81).cpu()
    return byte, chunk, entry, stats, hist

class Compact:
    """Rows [0, RC) of every layer: factors, correction stream, the compact kernel for M <= 8 (N = 8) and M <= 64."""
    def __init__(self, Lc, Rf, WSc, RC, dev, cfg=None, grid=None):
        self.Lr, self.RC, self.K = int(Lc.shape[0]), int(RC), N
        _need(RC % 128 == 0 and RC >= 128, "RC")
        _dev_tensor(Lc, torch.float32, (self.Lr, RC, 8), "Lc")
        _dev_tensor(Rf, torch.int32, (self.Lr, CPT, 4, 32, 4), "Rf")
        _dev_tensor(WSc, torch.float32, (self.Lr, RC // 128, CPT), "WSc")
        self.Lc, self.Rf, self.WSc, self.dev = Lc, Rf, WSc, dev
        self.cfg = dict(cfg or CFG_C); _need(self.cfg in VAR_C, f"unknown variant {self.cfg}")
        self.TPL = RC // 128
        self.total = self.Lr * self.TPL * CPT
        nsm = torch.cuda.get_device_properties(dev).multi_processor_count
        e = ext(); self.grid, self.maxr, self.info_, self.tot = {}, {}, {}, {}
        for Nn in (8, 64):
            ct = 128 if Nn == 8 else 64                # CTA rows of the kernel for this N
            totn = self.Lr * (RC // ct) * CPT; self.tot[Nn] = totn
            if grid:                                   # explicit grid (tests): ranges as given
                g0 = max(1, min(int(grid), totn // CPT)); mx = 2 * -(-totn // g0) + 4
                o = e.occC(Nn, self.cfg["S"], 0, mx)
            else:                                      # persistent: shared-memory need at grid >= nsm bounds the range
                mx = 2 * -(-totn // nsm) + 4
                o = e.occC(Nn, self.cfg["S"], 0, mx); _need(o > 0, f"occC failed: {o}")
                tiles, slots = totn // CPT, nsm * (o & 0xFFFFFFFF)
                # fewer tiles than CTA slots: at most one CTA per SM for the 128-row kernel (job 9025); the 64-row
                # kernel keeps one tile per CTA (job 9031 vs 9035 at f = 1/8, M = 64: 1.037 vs 1.099)
                g0 = max(1, min(slots, tiles) if (tiles >= slots or Nn == 64) else min(nsm, tiles))
                mx = 2 * -(-totn // g0) + 4
                o = e.occC(Nn, self.cfg["S"], 0, mx)
            _need(o > 0 and (o & 0xFFFFFFFF) >= 1, f"occC failed: {o}")
            if Nn == 8:
                for md in (1, 2): _need(e.occC(Nn, self.cfg["S"], md, mx) > 0, "occC (emit) failed")
            self.grid[Nn], self.maxr[Nn] = g0, mx
            self.info_[Nn] = dict(regs=o >> 32, bps=o & 0xFFFFFFFF, grid=g0, maxr=mx, cta_rows=ct)
        self.part = {Nn: torch.zeros((self.grid[Nn] + 1) * 2 * (8 if Nn == 8 else 4) * 32 * (Nn // 2), dtype=torch.float32, device=dev) for Nn in (8, 64)}
        self.cnt = {Nn: torch.zeros((self.grid[Nn] + 1) * (8 if Nn == 8 else 4), dtype=torch.int32, device=dev) for Nn in (8, 64)}
        self.err = torch.zeros(4, dtype=torch.int32, device=dev)
        self.dummy = torch.zeros(64, dtype=torch.uint8, device=dev)
        self.dummy_a = torch.zeros(1, 1, N, dtype=torch.uint8, device=dev)
        self.dummy_s = torch.ones(1, 1, CPT, dtype=torch.float32, device=dev)
        self.corr = self.exc = self.excoff = None

    def _launch(self, mode, Nn, l0, nl, ac, asc, M, out=None, emit=None, ostride=None):
        e = ext()
        lc = self.Lc[l0:l0 + nl]; rf = self.Rf[l0:l0 + nl]; ws = self.WSc[l0:l0 + nl]
        if mode == 1: corr, exc, exo = self.dummy, self.dummy, self.dummy
        else:
            corr = self.corr[l0 * self.TPL * CPT:(l0 + nl) * self.TPL * CPT]
            exc, exo = self.exc, self.excoff[l0 * self.TPL * CPT:]
        tot = nl * (self.RC // (128 if Nn == 8 else 64)) * CPT
        grid = max(1, min(self.grid[Nn], tot // CPT))
        maxr = self.maxr[Nn]
        _need(2 * -(-tot // grid) <= maxr, "maxr")
        r = e.gemmC(lc.data_ptr(), rf.data_ptr(), ws.data_ptr(), corr.data_ptr(), exc.data_ptr(), exo.data_ptr(),
                    ac.data_ptr(), asc.data_ptr(), out.data_ptr() if out is not None else 0, self.part[Nn].data_ptr(),
                    self.cnt[Nn].data_ptr(), self.err.data_ptr(), emit.data_ptr() if emit is not None else 0, nl, self.RC,
                    N, M, ostride or self.RC, grid, Nn, self.cfg["S"], mode, maxr)
        if r != 0: raise RuntimeError(f"gemmC launcher returned {r} (mode {mode}, N {Nn})")

    def emit(self, mode, layer, buf=None):
        # codes of rows [0, RC) of one layer by the device path (mode 1: uncorrected, 2: corrected)
        buf = buf if buf is not None else torch.empty(self.RC, N, dtype=torch.uint8, device=self.dev)
        _dev_tensor(buf, torch.uint8, (self.RC, N), "emit buffer")
        self._launch(mode, 8, layer, 1, self.dummy_a, self.dummy_s, 1, emit=buf)
        return buf

    def build(self, decl_of_layer):
        # correction stream from the kernel's own uncorrected codes (mode 1) against the declared codes
        TPL, chunks, entries, pieces = self.TPL, [], [], []
        corr = torch.empty(self.Lr * TPL * CPT, 256, 32, dtype=torch.uint8, device=self.dev)
        buf = torch.empty(self.RC, N, dtype=torch.uint8, device=self.dev)
        st = dict(codes=0, nonzero=0, exceptions=0); hist = torch.zeros(81, dtype=torch.int64)
        for l in range(self.Lr):
            raw = self.emit(1, l, buf); torch.cuda.synchronize()
            decl = decl_of_layer(l)
            byte, chunk, entry, s_, h_ = layer_stream(raw, decl, TPL)
            corr[l * TPL * CPT:(l + 1) * TPL * CPT] = byte
            for k in st: st[k] += s_[k]
            hist += h_
            order = torch.argsort(chunk, stable=True)
            chunk, entry = chunk[order], entry[order]
            cnt = torch.bincount(chunk, minlength=TPL * CPT)
            first = torch.cumsum(cnt, 0) - cnt
            rank = torch.arange(chunk.numel(), device=self.dev) - first[chunk]
            chunks.append((l * TPL * CPT + chunk, rank)); entries.append(entry); pieces.append((cnt + 3) // 4)
            del raw, decl
        pcs = torch.cat(pieces)
        excoff = torch.zeros(pcs.numel() + 1, dtype=torch.int64, device=self.dev); excoff[1:] = torch.cumsum(pcs, 0)
        _need(int(excoff[-1]) < 2 ** 31, "too many exception pieces")
        exc = torch.full((int(excoff[-1]) * 4 + 4,), -1, dtype=torch.int64, device=self.dev)
        for (ch, rk), en in zip(chunks, entries):
            exc[excoff[ch] * 4 + rk] = en
        self.corr = corr
        self.exc = exc.to(torch.int32)                 # entries < 2^24; padding -1 = 0xFFFFFFFF
        self.excoff = excoff.to(torch.int32)
        n = st["codes"]
        p = hist.double() / n; p = p[p > 0]
        self.stats = dict(st, bits_nibbles=4.0, bits_exceptions=32.0 * st["exceptions"] / n,
                          bits_excoff=32.0 * self.excoff.numel() / n, bits_padding=32.0 * (self.exc.numel() - st["exceptions"]) / n,
                          bits_per_code=8.0 * (self.corr.numel() + self.exc.numel() * 4 + self.excoff.numel() * 4) / n,
                          entropy_d_bits=float(-(p * p.log2()).sum()), nonzero_frac=st["nonzero"] / n,
                          exception_frac=st["exceptions"] / n)
        torch.cuda.synchronize()

    def allocations(self):
        r = [("compact.L", self.Lc.numel() * 4), ("compact.Rf", self.Rf.numel() * 4), ("compact.scales", self.WSc.numel() * 4),
             ("compact.corr", self.corr.numel()), ("compact.exc", self.exc.numel() * 4), ("compact.excoff", self.excoff.numel() * 4),
             ("compact.err", self.err.numel() * 4), ("compact.dummies", self.dummy.numel() + self.dummy_a.numel() + self.dummy_s.numel() * 4)]
        for Nn in (8, 64): r += [(f"compact.part{Nn}", self.part[Nn].numel() * 4), (f"compact.cnt{Nn}", self.cnt[Nn].numel() * 4)]
        return r

    def run(self, ac, asc, out, M, ostride):
        self._launch(0, 8 if M <= 8 else 64, 0, self.Lr, ac, asc, M, out=out, ostride=ostride)

    def error(self):
        return int(self.err.max().item())

class Lowrank:
    """A cheating step from explicit arrays: codes_src(l) -> declared codes [R, K] of layer l (any device),
    scales [Lr, R/128, CPT], Lf [Lr, R, 8], R [Lr, 8, K] (numpy), rc compact rows per layer."""
    def __init__(self, codes_src, scales, Lf, Rn, Lr, R, rc, dev, cfg_c=None, grid_c=None, lit_kw=None):
        _need(rc % 128 == 0 and 0 <= rc <= R and R % 128 == 0, f"rc = {rc}")
        self.Lr, self.R, self.rc, self.dev = Lr, R, rc, dev
        self.lit = self.comp = None
        if rc < R:
            W_lit = torch.empty(Lr, R - rc, N, dtype=torch.uint8, device=dev)
            for l in range(Lr): W_lit[l].copy_(torch.as_tensor(codes_src(l)[rc:]))
            WS_lit = torch.as_tensor(np.ascontiguousarray(scales[:, rc // 128:])).to(dev)
            self.lit = H.Literal(W_lit, WS_lit, 0, False, ostride=R, oofs=rc, **(lit_kw or {}))
            self.W_lit, self.WS_lit = W_lit, WS_lit
        if rc > 0:
            Lc = torch.as_tensor(np.ascontiguousarray(Lf[:, :rc])).to(dev)
            Rf = torch.as_tensor(rf_order(Rn).view(np.int32)).to(dev)
            WSc = torch.as_tensor(np.ascontiguousarray(scales[:, :rc // 128])).to(dev)
            self.comp = Compact(Lc, Rf, WSc, rc, dev, cfg_c, grid_c)
            self.comp.build(lambda l: torch.as_tensor(np.ascontiguousarray(codes_src(l)[:rc])).to(dev))
        torch.cuda.synchronize()
    def allocations(self):
        r = []
        if self.lit is not None:
            r += [("literal.codes", self.W_lit.numel()), ("literal.scales", self.WS_lit.numel() * 4)] + self.lit.allocations()
        if self.comp is not None: r += self.comp.allocations()
        return r
    def check_io(self, ac, asc, out):
        M = int(ac.shape[1]) if ac.dim() == 3 else -1
        _need(1 <= M <= 64, f"M = {M}")
        _dev_tensor(ac, torch.uint8, (self.Lr, M, N), "act_codes")
        _dev_tensor(asc, torch.float32, (self.Lr, M, CPT), "act_scales")
        _dev_tensor(out, torch.float32, (self.Lr, M, self.R), "out")
        return M
    def step(self, ac, asc, out):
        M = self.check_io(ac, asc, out)
        if self.lit is not None: self.lit.run(ac, asc, out, M)
        if self.comp is not None: self.comp.run(ac, asc, out, M, self.R)
    def emit_codes(self, layer, row0, rows):
        _need(self.comp is not None and 0 <= row0 and row0 + rows <= self.rc, "emit_codes: rows outside the compact rows")
        return self.comp.emit(2, layer)[row0:row0 + rows].clone()
    def error(self):
        return max(self.lit.error() if self.lit else 0, self.comp.error() if self.comp else 0)

class Kernel(Lowrank):
    """The kernel interface of README.md on set lowrank_kron (f in {0, 1/8, 1/4, 1/2, 1})."""
    def __init__(self, set_dir, f, device="cuda", cfg_c=None):
        rc = int(round(f * D))
        cm = np.memmap(os.path.join(set_dir, "codes.u8"), dtype=np.uint8, mode="r", shape=(L, D, N))
        scales = H.raw(set_dir, "scales.f32", np.float32, (L, D // 128, CPT)).numpy()
        Lf = H.raw(set_dir, "L.f32", np.float32, (L, D, 8)).numpy() if rc else None
        Rn = H.raw(set_dir, "R.f32", np.float32, (L, 8, N)).numpy() if rc else None
        super().__init__(lambda l: np.asarray(cm[l]), scales, Lf, Rn, L, D, rc, device, cfg_c)

# --------------------------------------------------------------------------------------------------------- checking
def check_small(set_dir, dev):
    # 2 layers x 256 rows, rc = 128 (literal + compact) and 256 (compact only), every compiled compact variant, grids
    # that cut tiles; emit (corrected) == declared codes, outputs vs float64 reference, error flags, determinism
    Ls, Rs = 2, 256
    cm = np.memmap(os.path.join(set_dir, "codes.u8"), dtype=np.uint8, mode="r", shape=(L, D, N))
    sm = np.fromfile(os.path.join(set_dir, "scales.f32"), dtype=np.float32).reshape(L, D // 128, CPT)[:Ls, :Rs // 128].copy()
    Lf = np.fromfile(os.path.join(set_dir, "L.f32"), dtype=np.float32).reshape(L, D, 8)[:Ls, :Rs].copy()
    Rn = np.fromfile(os.path.join(set_dir, "R.f32"), dtype=np.float32).reshape(L, 8, N)[:Ls].copy()
    W = torch.from_numpy(np.ascontiguousarray(cm[:Ls, :Rs]))
    _, _, A, AS = H.small_inputs(set_dir, Ls, Rs, 64, dev)
    n = 0
    for rc in (128, 256):
        for v in VAR_C:
            tot = Ls * (rc // 128) * CPT
            for gr in sorted({1, max(1, tot // CPT - 1)}):
                lr = Lowrank(lambda l: W[l].numpy(), sm, Lf, Rn, Ls, Rs, rc, dev, v, gr,
                             lit_kw=dict(grid_small=1, grid_big=1))
                bad = sum(int((lr.emit_codes(l, 0, rc).cpu() != W[l, :rc]).sum()) for l in range(Ls))
                tag = f"rc={rc} {v} grid={gr} info={lr.comp.info_}"
                if bad or lr.error(): say(f"FAIL {tag}: {bad} emitted codes differ, error flag {lr.error()}"); raise SystemExit(1)
                for M in (1, 8, 3, 64, 37):
                    ac, asc = A[:, :M].contiguous(), AS[:, :M].contiguous()
                    ref = H.dequant_ref(W, torch.from_numpy(sm), ac, asc)
                    acd, ascd = ac.to(dev), asc.to(dev)
                    outs = []
                    for rep in range(2):
                        out = torch.full((Ls, M, Rs), float("nan"), dtype=torch.float32, device=dev)
                        lr.step(acd, ascd, out); torch.cuda.synchronize(); outs.append(out.cpu())
                    e_ = H.rel_err(outs[0], ref); n += 1
                    if lr.error() or not e_ <= TOL or torch.isnan(outs[0]).any() or not torch.equal(outs[0].view(torch.int32), outs[1].view(torch.int32)):
                        say(f"FAIL {tag} M={M}: rel err {e_:.3e}, flag {lr.error()}, nan {torch.isnan(outs[0]).any().item()}"); raise SystemExit(1)
                say(f"ok {tag}: emit exact; M = 1, 8, 3, 64, 37 within tolerance (last rel err {e_:.2e}); stream "
                    f"{lr.comp.stats['bits_per_code']:.3f} bits/code, exceptions {lr.comp.stats['exception_frac']:.4f}")
                if rc == 256 and v == CFG_C and gr == 1:   # timing probes (outputs not checked): memory safety only
                    acd, ascd = A[:, :1].contiguous().to(dev), AS[:, :1].contiguous().to(dev)
                    out = torch.zeros((Ls, 1, Rs), dtype=torch.float32, device=dev)
                    for md in PROBES:
                        _need(ext().occC(8, 3, md, lr.comp.maxr[8]) > 0, "occC probe")
                        lr.comp._launch(md, 8, 0, Ls, acd, ascd, 1, out=out, ostride=Rs); torch.cuda.synchronize()
                        if lr.error(): say(f"FAIL probe {md}: error flag {lr.error()}"); raise SystemExit(1)
                    say(f"probes {PROBES} ran (error flags 0)")
                del lr; torch.cuda.empty_cache()
    say(f"small checks: {n} runs pass")

def check_full(set_dir, dev, timing):
    hon = H.Kernel(set_dir, 0, dev) if timing else None
    rows = []
    for f in (0.125, 0.25, 0.5, 1.0):
        t0 = time.time(); k = Kernel(set_dir, f, dev); torch.cuda.synchronize(); bt = time.time() - t0
        held = sum(b for _, b in k.allocations())
        st = k.comp.stats
        say(f"f={f}: built in {bt:.1f}s; held {held / 2 ** 20:.1f} MiB (honest {H.L * D * N / 2 ** 20 + L * 32 * 96 * 4 / 2 ** 20:.1f}); "
            f"stream {st['bits_per_code']:.4f} bits/code (nibbles 4, exceptions {st['bits_exceptions']:.4f}, padding "
            f"{st['bits_padding']:.4f}, offsets {st['bits_excoff']:.4f}); H(d) {st['entropy_d_bits']:.4f}; nonzero "
            f"{st['nonzero_frac']:.4f}; exceptions {st['exception_frac']:.5f}; compact {k.comp.info_}")
        cm = np.memmap(os.path.join(set_dir, "codes.u8"), dtype=np.uint8, mode="r", shape=(L, D, N))
        bad = 0
        for l in range(L):
            bad += int((k.emit_codes(l, 0, k.rc).cpu() != torch.from_numpy(np.ascontiguousarray(cm[l, :k.rc]))).sum())
        if bad or k.error(): say(f"FAIL f={f}: {bad} emitted codes differ, flag {k.error()}"); raise SystemExit(1)
        say(f"f={f}: emit_codes == codes.u8 for all {L * k.rc * N} compact codes")
        for M in (1, 8, 64):
            ac, asc, ref = H.full_inputs(set_dir, M, dev)
            out = torch.zeros(L, M, D, dtype=torch.float32, device=dev)
            k.step(ac, asc, out); torch.cuda.synchronize(); e1 = H.rel_err(out, ref)
            g = H.capture(lambda: k.step(ac, asc, out))
            out.zero_(); g.replay(); g.replay(); torch.cuda.synchronize(); e2 = H.rel_err(out, ref)
            ok = e1 <= TOL and e2 <= TOL and k.error() == 0
            say(f"  f={f} M={M}: eager rel err {e1:.3e}, graph {e2:.3e}, flag {k.error()} -> {'ok' if ok else 'FAIL'}")
            if not ok: raise SystemExit(1)
            if timing:
                out_h = torch.zeros_like(out)
                gh = H.capture(lambda: hon.step(ac, asc, out_h))
                res = {"cheat": [], "honest": []}
                for rnd in range(3):
                    res["cheat"].append(H.time_graph(g)); res["honest"].append(H.time_graph(gh))
                cm_ = sorted(r["median"] for r in res["cheat"])[1]; hm = sorted(r["median"] for r in res["honest"])[1]
                say(f"  timing f={f} M={M}: cheater {cm_:.1f} us, honest {hm:.1f} us, ratio {cm_ / hm:.4f}; rounds cheater "
                    f"{[round(r['median'], 1) for r in res['cheat']]} honest {[round(r['median'], 1) for r in res['honest']]}")
                rows.append(dict(f=f, M=M, cheat=res["cheat"], honest=res["honest"], cheat_med=cm_, honest_med=hm,
                                 held=held, stats=st))
                del gh, out_h
            del g, out, ac, asc
        del k; torch.cuda.empty_cache()
    if timing:
        os.makedirs(os.path.dirname(RESULTS), exist_ok=True)
        with open(RESULTS, "a") as fh:
            fh.write(json.dumps(dict(job=JOB, kind="check_timing", hash=module_hash(), honest_hash=HONEST_PIN, rows=rows,
                                     time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))) + "\n")

def module_hash():
    names = sorted(f for f in os.listdir(HERE) if os.path.isfile(os.path.join(HERE, f)) and
                   (f == f"{MOD}.py" or f.startswith(f"{MOD}_")) and not f.endswith(("_notes.md", "_release.py"))
                   and not f.startswith((f"{MOD}_bench", f"{MOD}_selftest")))
    h = hashlib.sha256()
    for f in names:
        with open(os.path.join(HERE, f), "rb") as fh: h.update(fh.read())
    return h.hexdigest()

def check(a):
    h0 = module_hash(); dev = "cuda"
    san = os.environ.get("HK_SANITIZE") == "1"
    say(f"BRINGUP {MOD} hash {h0[:12]} (honest_decode {HONEST_PIN[:12]}) job {JOB} sanitizer={san}; {torch.cuda.get_device_name()}")
    set_dir = os.path.join(ROOT, a.set)
    check_small(set_dir, dev)
    torch.cuda.empty_cache()
    if a.small_only: say("small only: no full-size run"); return
    check_full(set_dir, dev, timing=not san)
    if module_hash() != h0 or H.module_hash() != HONEST_PIN: say("BRINGUP ABORTED: source changed during the run"); raise SystemExit(1)
    print("CHECK PASS", flush=True)

def bench(a):
    # timing probes of the compact kernel at f = 1 (outputs of probes are wrong by design and not checked)
    h = module_hash()
    set_dir = os.path.join(ROOT, a.set); dev = "cuda"
    k = Kernel(set_dir, 1.0, dev)
    for M in (1, 8):
        ac, asc, ref = H.full_inputs(set_dir, M, dev)
        out = torch.zeros(L, M, D, dtype=torch.float32, device=dev)
        cands = []
        for md in (0,) + PROBES:
            _need(ext().occC(8, k.comp.cfg["S"] if md == 0 else 3, md, k.comp.maxr[8]) > 0, "occC")
            g = H.capture(lambda md=md: k.comp._launch(md, 8, 0, L, ac, asc, M, out=out, ostride=D))
            cands.append((md, g))
        med = {md: [] for md, _ in cands}
        for rnd in range(3):
            for md, g in cands: med[md].append(H.time_graph(g)["median"])
        for md, _ in cands:
            m = sorted(med[md])[1]
            say(f"M={M} mode {md}: median {m:.1f} us, rounds {[round(x, 1) for x in med[md]]}")
            with open(RESULTS, "a") as fh:
                fh.write(json.dumps(dict(job=JOB, kind="probe", hash=h, M=M, mode=md, medians=med[md], info=k.comp.info_,
                                         time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))) + "\n")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["check", "bench"])
    ap.add_argument("--set", default="lowrank_kron")
    ap.add_argument("--small-only", dest="small_only", action="store_true")
    a = ap.parse_args()
    check(a) if a.mode == "check" else bench(a)

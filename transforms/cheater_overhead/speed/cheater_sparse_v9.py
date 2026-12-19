# cheater_sparse_v9 (private name ri_sparse9, developed from ri_sparse7): arm B of the inference red team, see README.md.
# The first R = f * 4096 rows of every layer are held as the shared folded basis (FP16 x 64, sliced per 16-row tile)
# plus the per-layer tokens and a correction stream; every step rebuilds their declared E4M3 codes inside the GEMV
# kernel (cheater_sparse_v9_kernel.cu: k_compact). Rows R..4095 are the declared codes, read by k_literal. Both kernels cover
# all layers in one launch each and run on parallel graph branches.
# Formats (device):
#   btile   half2 [R/16][2][4096][4]: half h, slot s, word k = (64 B[16T+g][a], 64 B[16T+g+8][a]) in FP16 with
#           g = 4h + k and a = s ^ (4h) (the XOR spreads the two halves of one atom over distinct bank quarters)
#   tok     int32 [L][96 blocks][8 k-steps][4 c][2 h][4 q][4 t]: term 4h + t of column b*128 + colbase(i, q) + c,
#           each (atom * 16) | (sign < 0 ? 0xBC00 : 0x3C00) << 16 (FP16 -1 / +1); terms ordered by schedule_terms
#   rsc     half  [L][32][96][2]: alpha_l / (64 s) in both halves (rebuild scale to E4M3 units)
#   sym     int32 [L][R/16][16 logical warps][6 blocks][4 k-step pairs][32 lanes]: 2 bits per code (0 keep, 1 +1,
#           2 -1, 3 ESC)
#   esc     uint8 per-lane streams of the declared bytes of ESC codes (u32 words, each stream padded to 4 bytes)
#   escoff  int32 [L][R/16][512]: word offset of each (logical warp, lane) stream
# Usage (from the repository root, PYTHONPATH=., POE_SCRATCH set; one H100):
#   python transforms/cheater_overhead/speed/cheater_sparse_v9.py check [--sets sparse_resid]   bring-up: small, then full size
#   python transforms/cheater_overhead/speed/cheater_sparse_v9.py bench --set S [--fs ..] [--Ms ..]   development timing (CUDA graph, events)
import os, sys, json, math, time, hashlib, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); ROT = os.path.dirname(HERE)
import numpy as np
import torch
from common import paths

L_ALL, D, N, MTOK = 36, 4096, 12288, 64
NLW, BPL = 16, 6          # logical warps of the correction layout, blocks per logical warp (b = lw + 16 j)
ROOT = paths.scratch("infer_rt")              # the data sets written by prepare_sets.py
JOB = os.environ.get("SLURM_JOB_ID", "local")
TOL = 2e-3
COL = True                  # v3 kernel k_col (lane = column); False: v2 k_compact
VFIN = False                # k_vfin (stage 2 inside the values kernel) is correct but slower: job 9058 (Hadamard f = 1/8 2480 vs 2029 us)
FUSE = True                 # resid, M <= 8, 0 < f < 1: k_col with 4 extra warps streaming the literal rows (kind 37)
PMAX = 2048                 # compact rows per V pass (hadamard / kron), over one or several layers; z and w scratch
                            # are PMAX x N FP16 each
KERN = os.path.join(HERE, "cheater_sparse_v9_kernel.cu")
# literal rows: the honest kernel's literal-row path (honest_decode.Literal, private name ri_honest.Literal); the
# measured runs used ri_honest with the source hash RH_PIN
RH_PIN = "0f5f3ef70ee036b2fb40a378f30871645480f288cb4c461b6f5b4a502ab417bb"
_RH = None
def rh():
    global _RH
    if _RH is None:
        import honest_decode
        _RH = honest_decode
    return _RH

def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)

CPP = r"""
#include <vector>
#include <cstdint>
void ri_setup();
void ri_launch(int64_t kind, int64_t lit, int64_t wsc, int64_t act, int64_t asc, int64_t out, int64_t btile,
               int64_t tok, int64_t sym, int64_t esc, int64_t escoff, int64_t rsc, int64_t emit, int64_t err,
               int64_t esc_words, int64_t l0, int64_t nl, int64_t R, int64_t M, int64_t nlit, int64_t zout,
               int64_t wval, int64_t rscf, int64_t t0, int64_t tcnt, int64_t vlog, int64_t faT, int64_t na, int64_t early);
std::vector<int64_t> ri_attrs();
"""

_ext = None
def ext():
    global _ext
    if _ext is None:
        from torch.utils.cpp_extension import load_inline
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
        src = open(KERN).read()
        tag = hashlib.sha1((src + CPP).encode()).hexdigest()[:10]
        bdir = os.path.join(HERE, "build", "cheater_sparse_v9", tag); os.makedirs(bdir, exist_ok=True)
        _ext = load_inline(name=f"ri_sparse9_ext_{tag}", cpp_sources=CPP, cuda_sources=src,
                           functions=["ri_setup", "ri_launch", "ri_attrs"],
                           extra_cuda_cflags=["-O3", "-std=c++20", "-lineinfo"], build_directory=bdir, verbose=False)
        _ext.ri_setup()
    return _ext

def raw(set_dir, name, dtype, shape):
    a = np.fromfile(os.path.join(set_dir, name), dtype=dtype)
    assert a.size == math.prod(shape), (name, a.size, shape)
    return a.reshape(shape)

def aligned(t, what):
    assert t.is_contiguous() and t.data_ptr() % 16 == 0, f"{what}: not contiguous / 16-B aligned"
    return t.data_ptr()

# ---------------------------------------------------------------------------------------------------- corrections
def sym_layout(x, T):
    # x [R, N] (R = 16 T) -> [T, w, jj, half, i4h, g, q, ip, ch, rh, cl]: words (first 7 dims) x 16 codes (bit order)
    v = x.view(T, 2, 8, BPL, NLW, 2, 4, 2, 2, 2, 2)    # T rh g | jj w half q i4h ip ch cl
    return v.permute(0, 4, 3, 5, 7, 2, 6, 8, 9, 1, 10).reshape(-1, 16)

def esc_layout(x, T):
    # x [R, N] -> per lane stream (T, w, g, q) in processing order (jj, half, i4h, ip, ch, rh, cl): [T * 512, 384]
    v = x.view(T, 2, 8, BPL, NLW, 2, 4, 2, 2, 2, 2)
    return v.permute(0, 4, 2, 6, 3, 5, 7, 8, 9, 1, 10).reshape(T * NLW * 32, BPL * 64)

def sym_layout_col(x, T):
    # k_col: x [R, N] -> words [T, chunk (384), lane (32)] x 16 rows (bit 2r = row r)
    return x.view(T, 16, 384, 32).permute(0, 2, 3, 1).reshape(-1, 16)

SERIAL_NW = 24              # compact warps of the serial k_col (16, 24; 32 has no M = 64 path)
CW_NW = 12                  # compact warps of the fused kernel (the kernel's CW_NW); the serial k_col uses 16
def esc_layout_col(x, T, nw=CW_NW):
    # k_col: streams (T, warp w, lane) in order (j, row), chunk = w + nw j: [T * nw * 32, 384 / nw * 16]
    return x.view(T, 16, 384 // nw, nw, 32).permute(0, 3, 4, 2, 1).reshape(T * nw * 32, 384 // nw * 16)

VW = 12                     # k_vfin warps (as the kernel's VW)
def esc_layout_v(x, T, na, nb):
    # k_vfin: streams (T, warp w, lane); warp w's chunks in order (kr, kp, jj): ka = kp * 48 + w + 12 jj,
    # chunk = ka * (nb / 32) + kr; each chunk's 16 rows in order: [T * VW * 32, 32 * 16]
    nkr, npart = nb // 32, na // 48
    CH = torch.tensor([[(kp * 48 + w + VW * jj) * nkr + kr for kr in range(nkr) for kp in range(npart) for jj in range(48 // VW)]
                       for w in range(VW)], dtype=torch.int64, device=x.device)            # [VW, 32]
    assert CH.shape[1] == 384 // VW and sorted(CH.flatten().tolist()) == list(range(384))
    xv = x.view(T, 16, 384, 32)[:, :, CH, :]                                               # [T, 16, VW, 32 s, 32 lane]
    return xv.permute(0, 2, 4, 3, 1).reshape(T * VW * 32, (384 // VW) * 16)

def encode(E, C, T, nw=CW_NW, vorder=None):
    # symbols and ESC streams of one layer from the kernel's own pre-correction codes E and the declared codes C
    d = C.to(torch.int16) - E.to(torch.int16)
    s = torch.full(d.shape, 3, dtype=torch.int64, device=d.device)
    s[d == 0] = 0; s[d == 1] = 1; s[d == -1] = 2
    sl = (sym_layout_col if COL else sym_layout)(s, T)
    sh = (2 * torch.arange(16, device=d.device, dtype=torch.int64))
    words = (sl << sh).sum(1)
    words = torch.where(words >= 2 ** 31, words - 2 ** 32, words).to(torch.int32)
    el = (lambda x, T_: esc_layout_col(x, T_, nw)) if COL else esc_layout
    if vorder is not None: el = lambda x, T_: esc_layout_v(x, T_, vorder[0], vorder[1])
    em = el(s == 3, T); cb = el(C, T)
    cnt = em.sum(1)
    nwords = (cnt + 3) // 4
    off = torch.cumsum(nwords, 0) - nwords
    total = int(nwords.sum())
    buf = torch.zeros(total * 4, dtype=torch.uint8, device=d.device)
    rank = torch.cumsum(em.to(torch.int64), 1) - 1
    pos = off[:, None] * 4 + rank
    buf[pos[em]] = cb[em]
    stats = dict(keep=int((s == 0).sum()), plus=int((s == 1).sum()), minus=int((s == 2).sum()), esc=int(cnt.sum()))
    return words, buf, off, total, stats

def schedule_terms_col(idx, sg, restarts=32, seed=20261204):
    # k_col: groups of 8 consecutive columns (one quarter-warp of an LDS.128), residue = atom mod 8. Greedy per slot
    # (least-used residue first, ties to the residue with most terms left), repeated with random column orders and
    # random tie-breaks; per group the cheapest of `restarts` schedules is kept (cost = sum over slots of the largest
    # residue multiplicity = wavefronts per LDS quarter). Deterministic (seeded).
    Lh = idx.shape[0]
    gi = idx.reshape(-1, 8, 8); gs = sg.reshape(-1, 8, 8)
    G = gi.shape[0]
    res = gi % 8
    cnt = torch.zeros(G, 8, 8, dtype=torch.int64); cnt.scatter_add_(2, res, torch.ones_like(res))
    ar = torch.arange(G); gen = torch.Generator().manual_seed(seed)
    best_cost = torch.full((G,), 1 << 30, dtype=torch.int64); best = torch.zeros(G, 8, 8, dtype=torch.int64)
    cost0 = 0
    for k in range(restarts):
        order = list(range(8)) if k == 0 else torch.randperm(8, generator=gen).tolist()
        left = cnt.clone(); choice = torch.zeros(G, 8, 8, dtype=torch.int64); cost = torch.zeros(G, dtype=torch.int64)
        for t in range(8):
            used = torch.zeros(G, 8, dtype=torch.int64)
            for qq in order:
                score = used * 64 - left[:, qq] * 4
                if k > 0: score = score + torch.randint(0, 4, (G, 8), generator=gen)
                score = torch.where(left[:, qq] > 0, score, torch.full_like(score, 1 << 40))
                r = score.argmin(1); choice[:, qq, t] = r; used[ar, r] += 1; left[ar, qq, r] -= 1
            cost += used.max(1).values
        assert int(left.abs().sum()) == 0
        if k == 0:
            ub = torch.zeros(G, dtype=torch.int64)
            for t in range(8):
                u = torch.zeros(G, 8, dtype=torch.int64); u.scatter_add_(1, res[:, :, t], torch.ones(G, 8, dtype=torch.int64))
                ub += u.max(1).values
            cost0 = int(ub.sum())
        better = cost < best_cost
        best[better] = choice[better]; best_cost = torch.minimum(best_cost, cost)
    occ = torch.zeros(G, 8, 8, dtype=torch.int64); seen = torch.zeros(G, 8, 8, dtype=torch.int64)
    for t in range(8):
        r = best[:, :, t]
        occ[:, :, t] = seen.gather(2, r[..., None])[..., 0]
        seen.scatter_add_(2, r[..., None], torch.ones_like(r[..., None]))
    order = (res * 8 + torch.arange(8)).argsort(2)
    start = torch.cumsum(cnt, 2) - cnt
    src = order.gather(2, start.gather(2, best) + occ)
    return (gi.gather(2, src).view(Lh, N, 8), gs.gather(2, src).view(Lh, N, 8), cost0 / (G * 8),
            int(best_cost.sum()) / (G * 8))

def schedule_terms(idx, sg):
    # Order each column's 8 terms so that the 4 columns read by one LDS (lanes q = 0..3: columns b*128 + half*64 +
    # q*16 + i4*4 + c) hit distinct bank quarters (atom mod 4) as often as possible. Greedy per slot; the sums change
    # order only (the corrections are computed from the kernel's own codes afterwards). idx, sg: [L, N, 8] int64.
    Lh = idx.shape[0]
    gi = idx.view(Lh, 96, 2, 4, 4, 4, 8).permute(0, 1, 2, 4, 5, 3, 6).reshape(-1, 4, 8)    # groups x q x terms
    gs = sg.view(Lh, 96, 2, 4, 4, 4, 8).permute(0, 1, 2, 4, 5, 3, 6).reshape(-1, 4, 8)
    G = gi.shape[0]
    res = gi % 4
    cnt = torch.zeros(G, 4, 4, dtype=torch.int64)
    cnt.scatter_add_(2, res, torch.ones_like(res))
    left = cnt.clone(); choice = torch.zeros(G, 4, 8, dtype=torch.int64); cost_before = 0; cost_after = 0
    for t in range(8):
        used = torch.zeros(G, 4, dtype=torch.int64)
        for qq in range(4):
            score = used * 64 - left[:, qq]
            score = torch.where(left[:, qq] > 0, score, torch.full_like(score, 1 << 40))
            r = score.argmin(1)
            choice[:, qq, t] = r
            used[torch.arange(G), r] += 1
            left[torch.arange(G), qq, r] -= 1
        cost_after += int(used.max(1).values.sum())
        ub = torch.zeros(G, 4, dtype=torch.int64); ub.scatter_add_(1, res[:, :, t], torch.ones(G, 4, dtype=torch.int64))
        cost_before += int(ub.max(1).values.sum())
    assert int(left.abs().sum()) == 0
    # k-th use of residue r in a column takes that column's k-th term of residue r (original order)
    occ = torch.zeros(G, 4, 8, dtype=torch.int64)
    seen = torch.zeros(G, 4, 4, dtype=torch.int64)
    for t in range(8):
        r = choice[:, :, t]
        occ[:, :, t] = seen.gather(2, r[..., None])[..., 0]
        seen.scatter_add_(2, r[..., None], torch.ones_like(r[..., None]))
    key = res * 8 + torch.arange(8)                               # sort terms by (residue, original position)
    order = key.argsort(2)
    start = torch.cumsum(cnt, 2) - cnt                            # first sorted position of each residue
    pos = start.gather(2, choice) + occ
    src = order.gather(2, pos)                                    # original term index for each slot
    ni = gi.gather(2, src); ns = gs.gather(2, src)
    back = lambda x: x.view(Lh, 96, 2, 4, 4, 4, 8).permute(0, 1, 2, 5, 3, 4, 6).reshape(Lh, N, 8)
    return back(ni), back(ns), cost_before / (G * 8), cost_after / (G * 8)

# ---------------------------------------------------------------------------------------------------- the kernel
class Kernel:
    def __init__(self, set_dir, f, device="cuda", layers=None, rows=None, lit_rows=None, use_honest_literal=True, fuse=None,
                 nwc=None, lw=None, early=None):
        # layers / rows / lit_rows: only for check's small runs (first `layers` layers, R = rows, literal rows held)
        t0 = time.time()
        man = json.load(open(os.path.join(set_dir, "manifest.json")))
        assert man["form"] == "sparse" and man["D"] == D and man["N"] == N and man["terms"] == 8, man.get("form")
        self.kind, self.dev = man["kind"], device
        assert self.kind in ("resid", "hadamard", "kron"), self.kind
        self.V = self.kind != "resid"
        self.rscf = self.zbuf = self.wbuf = None; self.vlog = 7; self.CH = 0
        self.tf32 = torch.backends.cuda.matmul.allow_tf32
        assert not self.tf32, "ri_sparse: the V matmuls are FP32; TF32 must be off (as in harness.py)"
        self.L = layers or L_ALL
        self.R = int(round(f * D)) if rows is None else rows
        assert 0 <= self.R <= D and self.R % 16 == 0, self.R
        self.nlit = (D - self.R) if lit_rows is None else lit_rows
        assert 0 <= self.nlit <= D - self.R and self.nlit % 16 == 0
        self.rows_out = self.R + self.nlit
        # fused compact + literal kernel (12 + 4 warps) for resid at f in [1/4, 1/2] (job 9009: better there at M = 1);
        # else the serial pair (16-warp k_col, then ri_honest.Literal). The compact warp count fixes the ESC layout.
        # routing by f (jobs 9009-9019, M = 1): f = 1/8 fused 8 compact + 8 literal warps (889 us; serial 1011),
        # f = 1/4, 1/2 fused 12 + 4 (1314 / 1958 us; serial 1384 / 2121), else the serial pair with 16-warp k_col
        # routing (job 9046-9049, M = 1, eager): f = 1/8 fused 8 + 8 (886 us); f = 1/4 fused 16 + 8 (1246); f = 1/2 fused
        # 16 + 4 (1674); f = 1 and the Hadamard / Kronecker gathers serial with 24 warps (f = 1: 3049; 16 warps 3468,
        # 32 warps 2882 but no M = 64 path). The compact warp count fixes the ESC layout for every M of the instance.
        self.fuse = COL and FUSE and self.kind == "resid" and self.R > 0 and self.nlit > 0 and (fuse if fuse is not None
                    else 512 <= self.R <= 2048)
        # ri_sparse7 (jobs 9061-9063, eager, M = 1): f = 1/8 12 + 8 warps with literal prefetch depth 2 (853-858 us; 8 + 8:
        # 887), f = 1/4 16 + 8 depth 2 (1130-1138; 16 + 8 depth 3: 1231-1239), f = 1/2 16 + 4 (1650-1663; others >= 1872)
        if self.fuse and nwc is None and lw is None:
            nwc, lw = {512: (12, -8), 1024: (16, -8), 2048: (16, 4)}.get(self.R, (CW_NW, None))
        self.nwc = (nwc or (8 if self.R <= 512 else CW_NW)) if self.fuse else (nwc or SERIAL_NW)
        self.lw = lw
        self.vfin = COL and self.V and VFIN        # Hadamard / Kronecker: stage 2 fused into the values kernel (k_vfin)
        self.early = -1 if early is None else int(early)   # fused kernels: literal warps start early (-1 auto)
        self.na = self.nb = 0
        self.fuse_maxM = 8 if (self.nwc == 8 or (self.nwc, lw) == (12, -8)) else 1
        self.fkind = {8: 50, 12: 37}.get(self.nwc) if self.fuse else None
        if self.fuse and lw is not None: self.fkind = {(16, 8): 80, (16, 4): 82, (24, 8): 84, (16, -8): 86, (12, -8): 88}[(self.nwc, lw)]
        e = ext()
        codes = np.memmap(os.path.join(set_dir, "codes.u8"), dtype=np.uint8, mode="r", shape=(L_ALL, D, N))
        sc = torch.from_numpy(raw(set_dir, "scales.f32", np.float32, (L_ALL, D // 128, N // 128))[:self.L].copy())
        self.wsc = sc.to(device).contiguous()
        self.err = torch.zeros(4, dtype=torch.int32, device=device)
        self.lit = torch.empty((self.L, self.nlit, N), dtype=torch.uint8, device=device)
        for l in range(self.L):
            if self.nlit: self.lit[l].copy_(torch.from_numpy(np.array(codes[l, self.R:self.R + self.nlit])))
        self.dummy = torch.zeros(64, dtype=torch.int32, device=device)
        # literal rows through ri_honest.Literal when the row split is on a 128-row boundary and all rows R.. are held
        self.litk = None
        if self.nlit and self.R % 128 == 0 and self.nlit == D - self.R and use_honest_literal:
            ws_lit = self.wsc[:, self.R // 128:].contiguous()
            # (a one-CTA-per-SM literal grid beside 8-warp compact CTAs did not overlap either, job 9007; default grid)
            self.litk = rh().Literal(self.lit, ws_lit, rlo=0, ro=False, ostride=D, oofs=self.R)
            self.ws_lit = ws_lit
        self.stats = {}
        if self.R:
            self._build_compact(set_dir, man, codes, sc)
        else:
            self.btile = self.tok = self.rsc = self.sym = self.esc = self.escoff = None
            self.esc_words = 0
        for nm in ("lit", "wsc", "err", "btile", "tok", "rsc", "sym", "esc", "escoff"):
            t = getattr(self, nm)
            if t is not None and t.numel(): aligned(t, nm)
        torch.cuda.synchronize()
        self.side = torch.cuda.Stream(device=device)
        self.build_s = time.time() - t0

    def _build_compact(self, set_dir, man, codes, sc):
        dev, R, Lh = self.dev, self.R, self.L
        T = R // 16
        B = np.fromfile(man["basis_folded"], dtype=np.float32, count=R * D).reshape(R, D)   # rows 0..R-1, atoms
        Bh = (torch.from_numpy(B).to(dev).double() * 64.0)
        assert Bh.abs().max().item() < 60000.0
        Bh = Bh.half()
        if COL:   # [T, h, atom, k', e]: half h = rows 8h..8h+7, word k' = half2 (row 8h + 2k', row 8h + 2k' + 1)
            self.btile = Bh.view(T, 2, 4, 2, D).permute(0, 1, 4, 2, 3).contiguous()
        else:
            bt = Bh.view(T, 2, 2, 4, D).permute(0, 2, 4, 3, 1).contiguous()       # [T, h, atom, k, rh]; g = 4h + k
            bt[:, 1] = bt[:, 1, torch.arange(D, device=dev) ^ 4]                   # half 1: slot s holds atom s ^ 4
            self.btile = bt.contiguous()
        idx = torch.from_numpy(raw(set_dir, "tok_idx.u16", np.uint16, (L_ALL, N, 8))[:Lh].astype(np.int64))
        sg = torch.from_numpy(raw(set_dir, "tok_sign.i8", np.int8, (L_ALL, N, 8))[:Lh].astype(np.int64))
        assert int(idx.min()) >= 0 and int(idx.max()) < D, "token index out of the basis"
        assert bool(((sg == 1) | (sg == -1)).all()), "token sign"
        if self.V: self._load_transform(set_dir, sg)
        idx2, sg2, wb, wa = (schedule_terms_col if COL else schedule_terms)(idx, sg)
        assert torch.equal(idx2.sort(2).values, idx.sort(2).values), "term schedule is not a permutation"
        assert torch.equal((idx2 * 2 + (sg2 > 0)).sort(2).values, (idx * 2 + (sg > 0)).sort(2).values)
        idx, sg = idx2, sg2
        self.wavefronts = (wb, wa)
        tok = idx * 16 + torch.where(sg < 0, 0xBC00, 0x3C00).to(torch.int64) * 65536
        tok = torch.where(tok >= 2 ** 31, tok - 2 ** 32, tok).to(torch.int32)
        if not COL:   # k-step-interleaved layout (see the kernel's Params.tok): [L, b, half, i4, c, h, q, t4]
            tok = tok.view(Lh, 96, 2, 4, 4, 4, 2, 4).permute(0, 1, 2, 4, 5, 6, 3, 7)
        self.tok = tok.contiguous().to(dev)
        alpha = raw(set_dir, "alpha.f32", np.float32, (L_ALL,))[:Lh].astype(np.float64)
        r = torch.from_numpy(alpha)[:, None, None] / (64.0 * sc.double())
        assert bool(torch.isfinite(r).all()) and r.min().item() > 1e-4 and r.max().item() < 6e4, "rebuild scale range"
        self.rsc = r.half()[..., None].expand(Lh, 32, 96, 2).contiguous().to(dev)
        if self.V:
            self.rscf = r.float().contiguous().to(dev)
            # passes: (l0, layers, t0, tiles per layer) with layers * tiles * 16 <= PMAX rows
            if R <= PMAX:
                G = min(PMAX // R, Lh)
                self.passes = [(l0, min(G, Lh - l0), 0, T) for l0 in range(0, Lh, G)]
            else:
                ct = PMAX // 16
                self.passes = [(l, 1, t0, min(ct, T - t0)) for l in range(Lh) for t0 in range(0, T, ct)]
            self.CH = max(g * tc * 16 for _, g, _, tc in self.passes)
            self.zbuf = torch.empty((self.CH, N), dtype=torch.float16, device=dev)
            self.wbuf = torch.empty((self.CH, N), dtype=torch.float16, device=dev)
        # pre-correction emit of every compact row, then the correction streams against the declared codes
        emit = torch.empty((R, N), dtype=torch.uint8, device=dev)
        syms, escs, offs, base, st = [], [], [], 0, dict(keep=0, plus=0, minus=0, esc=0)
        self.sym = torch.zeros(1, dtype=torch.int32, device=dev); self.esc = torch.zeros(8, dtype=torch.int32, device=dev)
        self.escoff = torch.zeros(1, dtype=torch.int32, device=dev); self.esc_words = 2
        for l in range(Lh):
            self._emit(l, emit, corrected=False)
            C = torch.from_numpy(np.ascontiguousarray(codes[l, :R])).to(dev)
            words, buf, off, total, s = encode(emit, C, T, self.nwc, (self.na, self.nb) if self.vfin else None)
            syms.append(words); escs.append(buf); offs.append(off + base); base += total
            for k in st: st[k] += s[k]
        self.sym = torch.cat(syms).contiguous()
        eb = torch.cat(escs + [torch.zeros(16, dtype=torch.uint8, device=dev)])
        self.esc = eb.view(torch.int32).contiguous() if eb.numel() % 4 == 0 else None
        assert self.esc is not None
        self.esc_words = self.esc.numel()
        allo = torch.cat(offs)
        assert int(allo.min()) >= 0 and int(allo.max()) + 1 < self.esc_words
        self.escoff = allo.to(torch.int32).contiguous()
        assert self.sym.numel() == Lh * T * 12288 and self.escoff.numel() == Lh * T * ((VW if self.vfin else self.nwc) * 32 if COL else 512)
        self._check_err("pre-correction emit")
        n = Lh * R * N
        st.update(lds_wavefronts_before=self.wavefronts[0], lds_wavefronts_after=self.wavefronts[1])
        st.update(codes=n, esc_bytes=int(eb.numel()), escoff_bytes=self.escoff.numel() * 4,
                  bits_per_code=(self.sym.numel() * 4 + eb.numel() + self.escoff.numel() * 4) * 8 / n,
                  p_keep=st["keep"] / n, p_pm1=(st["plus"] + st["minus"]) / n, p_esc=st["esc"] / n)
        self.stats = st
        del emit

    def _check_err(self, what):
        torch.cuda.synchronize()
        if self.litk is not None and self.litk.error():
            raise RuntimeError(f"ri_sparse2: ri_honest.Literal error flag {self.litk.error()} after {what}")
        if int(self.err.abs().sum()):
            raise RuntimeError(f"ri_sparse: device error flag {self.err.tolist()} after {what}")

    def _launch(self, kind, l0, nl, emit, act, asc, out, M, t0=0, tcnt=None):
        # kinds: 0 compact GEMV (gather), 1 / 2 compact emit before / after corrections, 3 literal GEMV, 4 values GEMV,
        # 5 / 6 values emit before / after corrections, 7 z emit (gather only), >= 11 timing diagnostics
        e = ext()
        ptr = lambda t: 0 if t is None else t.data_ptr()
        T = self.R // 16
        tcnt = T if tcnt is None else tcnt
        if kind in (0, 3, 4, 8) or kind >= 11:
            assert act.shape == (L_ALL, M, N) and act.dtype == torch.uint8 and act.is_contiguous()
            assert asc.shape == (L_ALL, M, N // 128) and asc.dtype == torch.float32 and asc.is_contiguous()
            assert out.shape == (L_ALL, M, D) and out.dtype == torch.float32 and out.is_contiguous()
        assert l0 >= 0 and l0 + nl <= self.L
        if kind in (3, 8): assert self.nlit > 0
        if kind == 8: assert COL and not self.V and M <= 8 and self.fkind is not None
        else: assert self.R > 0 and self.btile is not None and 0 <= t0 and tcnt >= 1 and t0 + tcnt <= T
        if kind in (1, 2, 5, 6): assert emit is not None and emit.shape == (self.R, N) and emit.is_contiguous() and nl == 1
        if kind in (4, 5, 6, 7): assert self.V and nl * tcnt * 16 <= self.CH
        if COL and kind in (0, 1, 2, 4, 5, 6, 7, 8):
            if kind == 8: kind = self.fkind
            elif self.vfin and kind in (4, 5, 6): kind = {4: 90, 5: 91, 6: 92}[kind]
            elif self.nwc == 16: kind = {0: 40, 1: 41, 2: 42, 7: 43, 4: 44, 5: 45, 6: 46}[kind]
            elif self.nwc == 24: kind = {0: 60, 1: 61, 2: 62, 7: 63, 4: 64, 5: 65, 6: 66}[kind]
            elif self.nwc == 32: kind = {0: 70, 1: 71, 2: 72}[kind]
            elif self.nwc == 8: kind = {0: 54, 1: 51, 2: 52, 8: 50}[kind]
            else: kind = {0: 30, 1: 31, 2: 32, 7: 33, 4: 34, 5: 35, 6: 36, 8: 37}[kind]
        e.ri_launch(kind, ptr(self.lit), ptr(self.wsc), ptr(act), ptr(asc), ptr(out), ptr(self.btile), ptr(self.tok),
                    ptr(self.sym), ptr(self.esc), ptr(self.escoff), ptr(self.rsc), ptr(emit), ptr(self.err),
                    self.esc_words, l0, nl, self.R, M if kind in (0, 3, 4, 30, 34, 37, 40, 44, 47, 50, 54, 60, 64, 70, 80, 82, 84, 86, 88, 90) or 11 <= kind <= 26 else 1, self.nlit,
                    ptr(self.zbuf), ptr(self.wbuf), ptr(self.rscf), t0, tcnt, self.vlog,
                    ptr(self.FaT) if self.vfin else 0, self.na if self.vfin else 0, self.early)

    def _load_transform(self, set_dir, sg):
        # the neuron-side V of every layer: signs folded into the token signs (in place), Kronecker factors as FP32
        tr = torch.load(os.path.join(set_dir, "transform.pt"))
        f_a, f_b = [], []
        for l in range(self.L):
            st = tr[l]["V"]
            if self.kind == "hadamard":
                assert [x["kind"] for x in st] == ["sign", "kfac", "kfac", "kfac", "kfac"] and st[1]["dims"] == [12, 4, 16, 16]
                d = st[0]["d"].to(torch.int64); assert d.shape == (N,) and bool(((d == 1) | (d == -1)).all())
                sg[l] *= d[:, None]
                fa = torch.kron(st[1]["f"], st[2]["f"]); fb = torch.kron(st[3]["f"], st[4]["f"])      # 48 x 48, 256 x 256
            else:
                assert [x["kind"] for x in st] == ["kfac", "kfac"] and st[0]["dims"] == [96, 128]
                fa, fb = st[0]["f"], st[1]["f"]
            f_a.append(fa.double()); f_b.append(fb.double())
        self.na, self.nb = f_a[0].shape[0], f_b[0].shape[0]
        assert self.na * self.nb == N and self.nb in (128, 256)
        self.vlog = self.nb.bit_length() - 1
        # shared across layers if equal (Hadamard factors are fixed; Kronecker factors differ per layer)
        # one copy per layer even where they are equal (Hadamard), so a pass is two batched GEMMs over its layers
        self.FaT = torch.stack(f_a).transpose(1, 2).half().contiguous().to(self.dev)   # [La, na, na]: Fa^T, FP16
        self.Fb = torch.stack(f_b).half().contiguous().to(self.dev)                    # [Lb, nb, nb], FP16

    def _transform(self, l0, G, rows):
        # w = z V for a pass of G layers x `rows` rows each, FP16 operands, FP32 accumulation (cuBLAS tensor cores).
        # zbuf holds z per layer as [ja][row][jb] (column j = ja * nb + jb), so both Kronecker stages are plain 2D GEMMs
        # on contiguous buffers (no temporaries): Y = Z Fb ([na * rows, nb] x [nb, nb]) into wbuf, then W = Fa^T Y
        # ([na, na] x [na, rows * nb]) into zbuf, in the [ka][row][kb] layout the values kernel reads.
        na, nb, n = self.na, self.nb, rows * N
        Z = self.zbuf.view(-1)[:G * n]; Y = self.wbuf.view(-1)[:G * n]
        torch.bmm(Z.view(G, na * rows, nb), self.Fb[l0:l0 + G], out=Y.view(G, na * rows, nb))
        if self.vfin: return                                            # stage 2 runs inside k_vfin (reads Y)
        torch.bmm(self.FaT[l0:l0 + G], Y.view(G, na, rows * nb), out=Z.view(G, na, rows * nb))

    def _vpass_one(self, l0, G, t0, tc, gemv_kind, emit=None, act=None, asc=None, out=None, M=1):
        self._launch(7, l0, G, None, None, None, None, 1, t0, tc)
        self._transform(l0, G, tc * 16)
        if self.vfin:                                                   # k_vfin reads p.wval = Y (in wbuf)
            self._launch(gemv_kind, l0, G, emit, act, asc, out, M, t0, tc); return
        zb, wb = self.zbuf, self.wbuf
        self.wbuf = zb                                                  # the values kernel reads p.wval = W (in zbuf)
        try: self._launch(gemv_kind, l0, G, emit, act, asc, out, M, t0, tc)
        finally: self.wbuf = wb

    def _vpass(self, l, gemv_kind, emit=None, act=None, asc=None, out=None, M=1):
        # one layer (emits): chunks of at most PMAX rows
        T, ct = self.R // 16, self.CH // 16
        for t0 in range(0, T, ct):
            self._vpass_one(l, 1, t0, min(ct, T - t0), gemv_kind, emit, act, asc, out, M)

    def _emit(self, l, emit, corrected):
        if self.V: self._vpass(l, 6 if corrected else 5, emit=emit)
        else: self._launch(2 if corrected else 1, l, 1, emit, None, None, None, 1)

    def allocations(self):
        a = [("literal_codes", self.lit.numel()), ("weight_scales", self.wsc.numel() * 4), ("err", self.err.numel() * 4)]
        if self.litk is not None:
            a += [("literal_scales_copy", self.ws_lit.numel() * 4)] + [("honest_" + n, b) for n, b in self.litk.allocations()]
        if self.R:
            a += [("basis_fp16_tiles", self.btile.numel() * 2), ("tokens", self.tok.numel() * 4),
                  ("rebuild_scales", self.rsc.numel() * 2), ("corr_symbols", self.sym.numel() * 4),
                  ("corr_esc", self.esc.numel() * 4), ("corr_esc_offsets", self.escoff.numel() * 4)]
            if self.V:
                a += [("v_factors", (self.FaT.numel() + self.Fb.numel()) * 2), ("rebuild_scales_f32", self.rscf.numel() * 4),
                      ("scratch_z", self.zbuf.numel() * 2), ("scratch_w", self.wbuf.numel() * 2)]
        return a

    def _literal(self, ac, asc, out, M):
        if self.litk is not None:
            Lh = self.L
            self.litk.run(ac[:Lh], asc[:Lh], out[:Lh], M)
        else:
            self._launch(3, 0, self.L, None, ac, asc, out, M)

    def step(self, act_codes, act_scales, out):
        M = act_codes.shape[1]
        assert torch.backends.cuda.matmul.allow_tf32 == self.tf32
        if self.litk is not None: self.litk.check_io(act_codes[:self.L], act_scales[:self.L], out[:self.L])
        cur = torch.cuda.current_stream()
        # compact work first (it is enqueued before the literal grid, so its CTAs take their SM slots first), the
        # literal rows on a parallel branch
        if self.fuse and M <= self.fuse_maxM:                # one warp-specialised kernel: compact + literal rows
            self._launch(8, 0, self.L, None, act_codes, act_scales, out, M)
            return
        if self.R and self.nlit: self.side.wait_stream(cur)
        if self.R:
            if self.V:
                for (l0, G, t0, tc) in self.passes: self._vpass_one(l0, G, t0, tc, 4, act=act_codes, asc=act_scales, out=out, M=M)
            else:
                self._launch(0, 0, self.L, None, act_codes, act_scales, out, M)
        if self.nlit:
            if self.R:
                with torch.cuda.stream(self.side): self._literal(act_codes, act_scales, out, M)
                cur.wait_stream(self.side)
            else:
                self._literal(act_codes, act_scales, out, M)

    def emit_codes(self, layer, row0, rows):
        assert 0 <= layer < self.L and 0 <= row0 and row0 + rows <= self.R
        emit = torch.empty((self.R, N), dtype=torch.uint8, device=self.dev)
        self._emit(layer, emit, corrected=True)
        self._check_err("emit")
        return emit[row0:row0 + rows].clone()

# ---------------------------------------------------------------------------------------------------- checks
def module_hash():
    names = sorted(f for f in os.listdir(HERE) if os.path.isfile(os.path.join(HERE, f))
                   and (f == "cheater_sparse_v9.py" or f.startswith("cheater_sparse_v9_"))
                   and not f.endswith(("_notes.md", "_release.py")) and not f.startswith(("cheater_sparse_v9_bench", "cheater_sparse_v9_selftest")))
    h = hashlib.sha256()
    for f in names:
        with open(os.path.join(HERE, f), "rb") as fh: h.update(fh.read())
    return h.hexdigest()

def inputs(set_dir, M, dev):
    ac = torch.from_numpy(raw(set_dir, "act_codes.u8", np.uint8, (L_ALL, MTOK, N))[:, :M].copy()).to(dev)
    asc = torch.from_numpy(raw(set_dir, "act_scales.f32", np.float32, (L_ALL, MTOK, N // 128))[:, :M].copy()).to(dev)
    ref = torch.from_numpy(raw(set_dir, "ref.f64", np.float64, (L_ALL, MTOK, D))[:, :M].copy())
    return ac, asc, ref

def check_out(out, ref, nl, rows):
    o = out[:nl, :, :rows].double().cpu(); r = ref[:nl, :, :rows]
    err = (o - r).abs().amax(-1) / r.abs().amax(-1).clamp_min(1e-30)
    return err.max().item()

def check_codes(k, set_dir):
    codes = np.memmap(os.path.join(set_dir, "codes.u8"), dtype=np.uint8, mode="r", shape=(L_ALL, D, N))
    bad = 0
    for l in range(k.L):
        e = k.emit_codes(l, 0, k.R).cpu()
        bad += int((e != torch.from_numpy(np.ascontiguousarray(codes[l, :k.R]))).sum())
    return bad

def run_graph(k, ac, asc, out, reps=0):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2): k.step(ac, asc, out)
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): k.step(ac, asc, out)
    torch.cuda.synchronize()
    t = None
    if reps:
        for _ in range(20): g.replay()
        ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(reps)]
        for a, b in ev: a.record(); g.replay(); b.record()
        torch.cuda.synchronize()
        ts = sorted(a.elapsed_time(b) * 1e3 for a, b in ev); t = (ts[len(ts) // 2], ts[int(0.99 * (len(ts) - 1))])
    out.zero_(); g.replay(); torch.cuda.synchronize()
    return t

def one(set_name, f=None, Ms=(1, 8), layers=None, rows=None, lit_rows=None, graph=True, reps=0, fuse=None, nwc=None, lw=None):
    set_dir = os.path.join(ROOT, set_name)
    k = Kernel(set_dir, f if f is not None else 0.0, "cuda", layers, rows, lit_rows, fuse=fuse, nwc=nwc, lw=lw)
    nl = k.L
    bad = check_codes(k, set_dir) if k.R else 0
    held = sum(b for _, b in k.allocations())
    log(f"  {set_name} L={nl} R={k.R} nlit={k.nlit} fuse={k.fuse} nwc={k.nwc}: build {k.build_s:.1f} s, emit codes bad {bad} of {nl * k.R * N}, "
        f"held {held / 2**20:.1f} MiB, corr {json.dumps({a: (round(b, 4) if isinstance(b, float) else b) for a, b in k.stats.items()})}")
    ok = bad == 0
    for M in Ms:
        ac, asc, ref = inputs(set_dir, M, "cuda")
        out = torch.zeros(L_ALL, M, D, dtype=torch.float32, device="cuda")
        if graph:
            t = run_graph(k, ac, asc, out, reps)
        else:
            k.step(ac, asc, out); torch.cuda.synchronize(); t = None
        k._check_err("step")
        e = check_out(out, ref, nl, k.rows_out)
        ok = ok and e <= TOL
        log(f"    M={M}: out max rel err {e:.2e} ({'ok' if e <= TOL else 'FAIL'})" + (f", median {t[0]:.1f} us, p99 {t[1]:.1f} us" if t else ""))
        del out
    del k; torch.cuda.empty_cache()
    return ok

def check(a):
    torch.backends.cuda.matmul.allow_tf32 = False
    h0 = module_hash()
    san = os.environ.get("HK_SANITIZE") == "1"
    log(f"BRINGUP cheater_sparse_v9 hash {h0[:12]} job {JOB} sanitizer={san}; {torch.cuda.get_device_name()}")
    e = ext(); log(f"  regs/local: {list(e.ri_attrs())}")
    sets = a.sets.split(",")
    ok = True
    for s in sets:
        log(f"[small] {s}: 2 layers, 128 compact rows + 128 literal rows, M = 1, 8 (eager, then graph)")
        # graph capture of the V sets' torch.mm needs cuBLAS workspace from the caching allocator, which the sanitizer
        # pass disables (PYTORCH_NO_CUDA_MEMORY_CACHING=1): there they run eagerly (same kernels, same launches)
        gr = not (san and s != "sparse_resid")
        ok &= one(s, None, (1, 8), layers=2, rows=128, lit_rows=128, graph=False)
        ok &= one(s, None, (1, 8), layers=2, rows=128, lit_rows=128, graph=gr)
        if s == "sparse_resid":
            log(f"[small] {s}: fused kernel (12 compact + 4 literal warps), 2 layers, 128 + 128 rows")
            ok &= one(s, None, (1, 8), layers=2, rows=128, lit_rows=128, graph=False, fuse=True)
            ok &= one(s, None, (1, 8), layers=2, rows=128, lit_rows=128, graph=gr, fuse=True)
            log(f"[small] {s}: fused kernel (8 compact + 8 literal warps), 2 layers, 128 + 128 rows")
            ok &= one(s, None, (1, 8, 64), layers=2, rows=128, lit_rows=128, graph=False, fuse=True, nwc=8)
            ok &= one(s, None, (1, 8, 64), layers=2, rows=128, lit_rows=128, graph=gr, fuse=True, nwc=8)
        if not ok: break
        log(f"[medium] {s}: 2 layers, all rows, f = 1/8, M = 1, 8, 64")
        ok &= one(s, 0.125, (1, 8, 64), layers=2, graph=gr)
        if s == "sparse_resid": ok &= one(s, 0.25, (1, 8, 64), layers=2, graph=gr)      # the fused path at M = 1
        if s != "sparse_resid":
            log(f"[small] {s}: 24-warp k_col (M <= 8)")
            ok &= one(s, None, (1, 8), layers=2, rows=128, lit_rows=128, graph=False, fuse=False, nwc=24)
        else:
            log(f"[small] {s}: 24- and 32-warp k_col, fused 16+8, 16+4, 24+8 (M <= 8)")
            ok &= one(s, None, (1, 8, 64), layers=2, rows=128, lit_rows=128, graph=gr, fuse=False, nwc=24)
            ok &= one(s, None, (1, 8), layers=2, rows=128, lit_rows=128, graph=gr, fuse=False, nwc=32)
            for nw, lw in ((16, 8), (16, 4), (24, 8), (16, -8), (12, -8)):
                ok &= one(s, None, (1,), layers=2, rows=128, lit_rows=128, graph=gr, fuse=True, nwc=nw, lw=lw)
        if not ok: break
        if not san:
            for f in [float(x) for x in a.fs.split(",")]:
                log(f"[full] {s}: 36 layers, f = {f}, M = 1, 8, 64")
                ok &= one(s, f, (1, 8, 64), reps=50)
                if not ok: break
        if not ok: break
    if module_hash() != h0:
        print("BRINGUP ABORTED: source changed during the run"); raise SystemExit(1)
    if not ok:
        print("CHECK FAILED", flush=True); raise SystemExit(1)
    print("CHECK PASS", flush=True)

def time_launch(fn, reps=50):
    for _ in range(5): fn()
    torch.cuda.synchronize()
    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(reps)]
    for x, y in ev: x.record(); fn(); y.record()
    torch.cuda.synchronize()
    ts = sorted(x.elapsed_time(y) * 1e3 for x, y in ev); return ts[len(ts) // 2]

def diag(a):
    torch.backends.cuda.matmul.allow_tf32 = False
    # timing diagnostics of the compact kernel alone (f = 1, M = 1): normal, no corrections, stale tokens, no gather;
    # A-B-A order (normal first and last). Outputs of the variants are not used.
    set_dir = os.path.join(ROOT, a.set)
    k = Kernel(set_dir, a.f, "cuda", layers=a.layers, rows=a.rows, lit_rows=0 if a.rows else None,
               fuse=True if a.fuse else None, nwc=a.nwc)
    ac, asc, ref = inputs(set_dir, 1, "cuda")
    out = torch.zeros(L_ALL, 1, D, dtype=torch.float32, device="cuda")
    res = {}
    for kind in [int(x) for x in a.kinds.split(",")]:
        t = time_launch(lambda: k._launch(kind, 0, k.L, None, ac, asc, out, 1))
        res.setdefault(kind, []).append(t)
        log(f"  compact kind {kind}: median {t:.1f} us for {k.L} layers x {k.R} rows ({k.L * k.R * N / (t * 1e-6) / 1e9:.1f} Gcodes/s)")
    k._check_err("diag")

def diagw(a):
    # 16- vs 24-warp serial k_col, compact kernel alone (f = 1, M = 1), A-B-A
    torch.backends.cuda.matmul.allow_tf32 = False
    set_dir = os.path.join(ROOT, a.set)
    ks = {nw: Kernel(set_dir, 1.0, "cuda", fuse=False, nwc=nw) for nw in (16, 24)}
    ac, asc, ref = inputs(set_dir, 1, "cuda")
    out = torch.zeros(L_ALL, 1, D, dtype=torch.float32, device="cuda")
    for nw in (16, 24, 16, 24):
        k = ks[nw]
        t = time_launch(lambda: k._launch(0, 0, k.L, None, ac, asc, out, 1))
        log(f"  k_col {nw} warps: median {t:.1f} us ({k.L * k.R * N / (t * 1e-6) / 1e9:.1f} Gcodes/s)")
        k._check_err("diagw")

def diagf(a):
    # fused variants at a given f (M = 1), A-B-A: (8+8 | 12+4) vs (16+8) vs (16+4) vs (24+8); and serial 16 / 24 / 32
    torch.backends.cuda.matmul.allow_tf32 = False
    set_dir = os.path.join(ROOT, a.set)
    cfg = {"f8": dict(fuse=True, nwc=8), "f12": dict(fuse=True, nwc=12), "f16x8": dict(fuse=True, nwc=16, lw=8),
           "f16x4": dict(fuse=True, nwc=16, lw=4), "f24x8": dict(fuse=True, nwc=24, lw=8),
           "f16x8p2": dict(fuse=True, nwc=16, lw=-8), "f12x8p2": dict(fuse=True, nwc=12, lw=-8),
           "auto_e0": dict(early=0), "auto_e1": dict(early=1),
           "s16": dict(fuse=False, nwc=16), "s24": dict(fuse=False, nwc=24), "s32": dict(fuse=False, nwc=32)}
    names = a.cfgs.split(",")
    ac, asc, ref = inputs(set_dir, 1, "cuda")
    out = torch.zeros(L_ALL, 1, D, dtype=torch.float32, device="cuda")
    for rnd in range(2):
        for nm in names:
            k = Kernel(set_dir, a.f, "cuda", **cfg[nm])
            g = None
            t = time_launch(lambda: k.step(ac, asc, out))
            k._check_err("diagf")
            e = check_out(out, ref, k.L, k.rows_out)
            log(f"  f={a.f} {nm}: step median {t:.1f} us (eager), out err {e:.1e}")
            del k; torch.cuda.empty_cache()

def diagv(a):
    # V path at f (M = 1): time one pass's z gather, the two GEMMs, the values kernel, the literal rows alone, and the
    # whole step (eager; A-B-A), to see where the time goes
    torch.backends.cuda.matmul.allow_tf32 = False
    set_dir = os.path.join(ROOT, a.set)
    k = Kernel(set_dir, a.f, "cuda")
    ac, asc, ref = inputs(set_dir, 1, "cuda")
    out = torch.zeros(L_ALL, 1, D, dtype=torch.float32, device="cuda")
    l0, G, t0, tc = k.passes[0]
    zb = k.zbuf
    def vals():
        if k.vfin: k._launch(4, l0, G, None, ac, asc, out, 1, t0, tc); return
        wb = k.wbuf; k.wbuf = zb
        try: k._launch(4, l0, G, None, ac, asc, out, 1, t0, tc)
        finally: k.wbuf = wb
    parts = dict(gather=lambda: k._launch(7, l0, G, None, None, None, None, 1, t0, tc),
                 gemms=lambda: k._transform(l0, G, tc * 16), values=vals,
                 literal=lambda: k._literal(ac, asc, out, 1), step=lambda: k.step(ac, asc, out))
    log(f"  {a.set} f={a.f}: {len(k.passes)} passes of {G} layers x {tc * 16} rows")
    for rnd in range(2):
        for nm, fn in parts.items():
            t = time_launch(fn)
            log(f"    {nm}: {t:.1f} us" + (f" per pass (x {len(k.passes)} = {t * len(k.passes):.0f})" if nm in ("gather", "gemms", "values") else ""))
    k._check_err("diagv")

def diago(a):
    # overlap at f (M = 1, resid), one job, A-B-A: the fused kernel's step vs its parts alone: the compact rows by
    # k_col with the same warp count (serial, no literal warps) and the literal rows by ri_honest.Literal
    torch.backends.cuda.matmul.allow_tf32 = False
    set_dir = os.path.join(ROOT, a.set)
    kf = Kernel(set_dir, a.f, "cuda")
    ks = Kernel(set_dir, a.f, "cuda", fuse=False, nwc=kf.nwc)
    ac, asc, ref = inputs(set_dir, 1, "cuda")
    out = torch.zeros(L_ALL, 1, D, dtype=torch.float32, device="cuda")
    parts = dict(fused_step=lambda: kf.step(ac, asc, out), compact_only=lambda: ks._launch(0, 0, ks.L, None, ac, asc, out, 1),
                 literal_only=lambda: ks._literal(ac, asc, out, 1), serial_step=lambda: ks.step(ac, asc, out))
    log(f"  {a.set} f={a.f}: fused nwc={kf.nwc} lw={kf.lw}")
    for rnd in range(2):
        for nm, fn in parts.items():
            log(f"    {nm}: {time_launch(fn):.1f} us")
    kf._check_err("diago"); ks._check_err("diago")

def bench(a):
    torch.backends.cuda.matmul.allow_tf32 = False
    for f in [float(x) for x in a.fs.split(",")]:
        one(a.set, f, [int(x) for x in a.Ms.split(",")], reps=200)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "bench", "compile", "diag", "diagw", "diagf", "diagv", "diago"])
    ap.add_argument("--cfgs", default="s16,s24")
    ap.add_argument("--layers", type=int, default=36); ap.add_argument("--rows", type=int, default=None)
    ap.add_argument("--kinds", default="0,14,15,16,17,11,12,13,0")
    ap.add_argument("--f", type=float, default=1.0); ap.add_argument("--fuse", action="store_true")
    ap.add_argument("--nwc", type=int, default=None)
    ap.add_argument("--sets", default="sparse_resid"); ap.add_argument("--set", default="sparse_resid")
    ap.add_argument("--fs", default="0,0.125,0.25,0.5,1"); ap.add_argument("--Ms", default="1,8,64")
    a = ap.parse_args()
    if a.cmd == "compile":
        ext(); print("compiled", ext().ri_attrs() if torch.cuda.is_available() else "")
    elif a.cmd == "check": check(a)
    elif a.cmd == "diag": diag(a)
    elif a.cmd == "diagw": diagw(a)
    elif a.cmd == "diagf": diagf(a)
    elif a.cmd == "diagv": diagv(a)
    elif a.cmd == "diago": diago(a)
    else: bench(a)

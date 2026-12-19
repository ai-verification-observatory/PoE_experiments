# fusedblock_a: one persistent warp-specialised kernel = gate/up FP8 GEMM fused with the online block-Haar transform
# (U = blockdiag(B1), SiLU * up, V = blockdiag(B2), FP8 out). Device code: fusedblock_a_kernel.cu (design in its
# header). Interface as fusedblock_bench.py expects: VARIANTS, setup(key, variant, W8), run(st, x8, h8, sx,
# sw, s), error_flag(st).
# Default dispatch (the measured best, see notes): cooperative launch, 132 CTAs; id: 8 GEMM stages, one stream-K round
# (N <= 16) / block schedule (N >= 32); b256: resident B slices (MODE 1); b512: resident (N <= 32) / streamed B (N = 64);
# b1024: streamed B (MODE 2); transform readiness via per-block counters; one stream-K round before the final round
# (two for b1024 at N <= 16). Variant suffixes (_nc, _sb, _s4, _s6, _s8, _g5, _eb, _aq, _nocal, _r1/_r2, _bs, _nt, _x1..)
# select diagnostic configurations for A/B tests; they are not in VARIANTS.
import os, math
import torch
from hidden_kernels import common as C

HERE = os.path.dirname(os.path.abspath(__file__))
VARIANTS = ["id", "b256", "b512", "b1024"]
TILE = 64            # hidden columns per GEMM tile (a tile = 64 gate rows + 64 up rows of the permuted W8)
KSTEP = 128          # K per pipeline stage
_EXT = None
_BUILD_TAG = os.environ.get("FBA_TAG", "v25")
_BOUNDS = os.environ.get("FBA_BOUNDS", "0") == "1"


def _gen_wgmma(Ns=(8, 16, 32, 64)):
    out = ["namespace fba {",
           "template <int N> DEVI void wgmma_f8(float* d, uint64_t da, uint64_t db, int sc);",
           "template <int N> DEVI void wgmma_bf(float* d, uint64_t da, uint64_t db, int sc);",
           "template <int N> DEVI void fence_acc(float* d);"]
    for N in Ns:
        r = N // 2
        dl = ", ".join(f"%{i}" for i in range(r))
        outs = ", ".join(f'"+f"(d[{i}])' for i in range(r))
        out.append(
            f'template <> DEVI void wgmma_f8<{N}>(float* d, uint64_t da, uint64_t db, int sc) {{\n'
            f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{r + 2}, 0;\\n"\n'
            f'    "wgmma.mma_async.sync.aligned.m64n{N}k32.f32.e4m3.e4m3 {{{dl}}}, %{r}, %{r + 1}, p, 1, 1;\\n}}\\n"\n'
            f'    : {outs} : "l"(da), "l"(db), "r"(sc));\n}}')
        out.append(
            f'template <> DEVI void wgmma_bf<{N}>(float* d, uint64_t da, uint64_t db, int sc) {{\n'
            f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{r + 2}, 0;\\n"\n'
            f'    "wgmma.mma_async.sync.aligned.m64n{N}k16.f32.bf16.bf16 {{{dl}}}, %{r}, %{r + 1}, p, 1, 1, 0, 0;\\n}}\\n"\n'
            f'    : {outs} : "l"(da), "l"(db), "r"(sc));\n}}')
        out.append(f'template <> DEVI void fence_acc<{N}>(float* d) {{\n  asm volatile("" : {outs} :: "memory");\n}}')
    out.append("}  // namespace fba")
    return "\n".join(out)


def source():
    src = open(f"{HERE}/fusedblock_a_kernel.cu").read()
    return src.replace("// @@WGMMA@@", "}  // namespace fba\n" + _gen_wgmma() + "\nnamespace fba {")


_CPP = ("int64_t fba_launch(int64_t N, int64_t mode, int64_t grid, int64_t w8p, int64_t x8, int64_t gub, int64_t part, "
        "int64_t hb, int64_t out, int64_t cnt, int64_t b1t, int64_t b2t, int64_t sx, int64_t sw, int64_t s, "
        "int64_t gitems, int64_t gstart, int64_t titems, int64_t tstart, int64_t d, int64_t n, int64_t NT, int64_t NB, "
        "int64_t Pg, int64_t Mc, int64_t stream, int64_t coop, int64_t ts, int64_t pf, int64_t gl, int64_t hl, "
        "int64_t jfin);\nint64_t fba_err(int64_t reset);\n")


def _ext():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load_inline
        tag = _BUILD_TAG + ("_bc" if _BOUNDS else "")
        bd = f"{HERE}/build/fusedblock_a/{tag}"
        os.makedirs(bd, exist_ok=True)
        flags = ["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo", "-lcuda"]
        if _BOUNDS: flags.append("-DFBA_BOUNDS")
        _EXT = load_inline(f"fba_{tag}", cpp_sources=_CPP, cuda_sources=source(), functions=["fba_launch", "fba_err"],
                           extra_cuda_cflags=flags, build_directory=bd, verbose=False)
    return _EXT


# ---------------------------------------------------------------- schedules (host)
def _split(total, weights):
    # integer split of `total` proportional to `weights` (exact sum)
    W = float(sum(weights)); out = []; acc = 0.0; prev = 0
    for w in weights:
        acc += w; cur = int(round(total * acc / W)); out.append(cur - prev); prev = cur
    return out


def _snap(sizes, KI, snap):
    # move chunk boundaries that fall within `snap` k-iterations of a tile edge onto the edge: avoids 1..3-k-iteration
    # split segments (each costs a partial write + atomic + fix-up) at the price of a few k-iterations of imbalance
    if snap <= 0: return list(sizes)
    bnd, acc = [], 0
    for sz in sizes[:-1]:
        acc += sz; r = acc % KI
        bnd.append(acc - r if 0 < r <= snap else acc + (KI - r) if KI - r <= snap and r else acc)
    tot = sum(sizes); prev = 0; out = []
    for b in bnd + [tot]:
        b = max(prev, min(b, tot)); out.append(b - prev); prev = b
    return out


def _assign(tiles, KI, sizes):
    # contiguous k-iteration chunks over the (tile-major, k-minor) sequence of `tiles`: SM s gets sizes[s] k-iterations
    segs = [[] for _ in sizes]; pos = 0
    for s, sz in enumerate(sizes):
        a, b = pos, pos + sz; pos = b
        while a < b:
            ti, k = divmod(a, KI); e = min(b, (ti + 1) * KI)
            segs[s].append((tiles[ti], k, k + (e - a))); a = e
    assert pos == len(tiles) * KI
    return segs


def make_schedule(NT, KI, P, Pg, blk, rounds=2, snap=3, weights=None):
    # weights: relative per-CTA streaming speed (calibrated in setup); a weighting that would split a tile into three
    # segments falls back to progressively flatter weights, then to none
    tries = [weights] if weights is not None else []
    if weights is not None:
        for clip in (0.10, 0.05, 0.02):
            tries.append([min(1 + clip, max(1 - clip, w)) for w in weights])
    tries.append(None)
    for w in tries:
        for sn in ((snap, 0) if snap > 0 else (0,)):
            try:
                return _make_schedule(NT, KI, P, Pg, blk, rounds, sn, w)
            except AssertionError:
                pass
    raise AssertionError("no valid schedule")


def _make_schedule(NT, KI, P, Pg, blk, rounds, snap, weights=None):
    """GEMM items per SM [(tile, k0, k1, seg, nseg)], transform items per SM [(block, slice)].
    blk: the last F = (P // Pg) * Pg tiles are one full-K tile per SM (final round, the exposed tail is one block per
    transform group); earlier tiles are stream-K in `rounds` rounds whose per-SM shares make every SM's total equal.
    id (blk False): one stream-K round over all tiles."""
    gsegs = [[] for _ in range(P)]
    if blk:
        F = min((P // Pg) * Pg, NT)
        early = list(range(NT - F)); total = NT * KI
        wts = weights if weights is not None else [1.0] * P
        wsum = float(sum(wts))
        quota = [total * wts[s] / wsum - (KI if s < F else 0) for s in range(P)]   # earlier k-iterations per SM
        assert min(quota) > 0
        R = max(1, rounds) if early else 0
        per = [early[i * len(early) // R:(i + 1) * len(early) // R] for i in range(R)]
        for r in range(R):
            sizes = _snap(_split(len(per[r]) * KI, quota), KI, snap)
            for s, sg in enumerate(_assign(per[r], KI, sizes)): gsegs[s] += sg
        for s in range(F): gsegs[s].append((NT - F + s, 0, KI))
    else:
        wts = weights if weights is not None else [1.0] * P
        for s, sg in enumerate(_assign(list(range(NT)), KI, _snap(_split(NT * KI, wts), KI, snap))): gsegs[s] += sg
    # segment numbering per tile (k order), at most 2 segments per tile
    by_tile = {}
    for s, L in enumerate(gsegs):
        for (t, k0, k1) in L: by_tile.setdefault(t, []).append((k0, k1, s))
    assert len(by_tile) == NT
    segno = {}
    for t, L in by_tile.items():
        L.sort(); assert L[0][0] == 0 and L[-1][1] == KI and len(L) <= 2, (t, L)
        for i in range(len(L) - 1): assert L[i][1] == L[i + 1][0]
        assert len(set(x[2] for x in L)) == len(L)      # the two segments of a tile are on different SMs
        for i, (k0, k1, s) in enumerate(L): segno[(t, k0)] = (i, len(L))
    gitems = [[(t, k0, k1) + segno[(t, k0)] for (t, k0, k1) in L if k1 > k0] for L in gsegs]
    titems = [[] for _ in range(P)]
    if blk:
        # B-stationary: SM s (< F) always owns slice q = s % Pg of whatever block it transforms, so its B1^T/B2^T slices
        # are loaded once. Group g = SMs [g Pg, (g+1) Pg) transforms whole blocks: final block j is transformed by the
        # group that computed its tiles (SM s computed final tile NT - F + s), early blocks round-robin over groups.
        NB = NT // Pg; F = min((P // Pg) * Pg, NT); Gn = F // Pg; jf = (NT - F) // Pg
        assert (NT - F) % Pg == 0
        for j in range(NB):
            g = j - jf if j >= jf else j % Gn
            for q in range(Pg): titems[g * Pg + q].append((j, q))
        for L in titems: L.sort()
    return gitems, titems


def _pack(gitems, titems, Pg, fin_from):
    # meta = seg | nseg << 1 | fin << 3 | block << 8; fin: final-round tile (t >= fin_from), exchanged as LL words
    gl, gs = [], [0]
    for L in gitems:
        for (t, k0, k1, seg, nseg) in L:
            gl.append((t, k0, k1, seg | (nseg << 1) | ((1 if t >= fin_from else 0) << 3) | (((t // Pg) if Pg else 0) << 8)))
        gs.append(len(gl))
    tl, ts = [], [0]
    for L in titems:
        tl += list(L); ts.append(len(tl))
    if not tl: tl = [(0, 0)]
    dev = C.DEV
    return (torch.tensor(gl, dtype=torch.int32, device=dev).contiguous(), torch.tensor(gs, dtype=torch.int32, device=dev),
            torch.tensor(tl, dtype=torch.int32, device=dev).contiguous(), torch.tensor(ts, dtype=torch.int32, device=dev))


_W8P = {}


def pair_tiles(W8, group=TILE):
    # the permuted copy is shared by every variant set up from the same W8 tensor, so that id and the transform
    # variants stream exactly the same memory (separate 262 MB copies at different addresses differed by up to ~4%)
    key = (W8.data_ptr(), tuple(W8.shape), W8.device.index, group)
    hit = _W8P.get(key)
    if hit is not None and hit[0]() is W8:
        return hit[1]
    n, d = W8.shape[0] // 2, W8.shape[1]
    out = W8.reshape(2, n // group, group, d).permute(1, 0, 2, 3).contiguous().reshape(2 * n, d)
    import weakref
    _W8P.clear()
    _W8P[key] = (weakref.ref(W8), out)
    return out


# ---------------------------------------------------------------- module interface
_CAL = {}


def _calibrate(key, W8):
    # Per-CTA streaming speed differs by up to ~14% and is stable within a process (job fba-spread: per-CTA GEMM-end
    # times correlate 0.94 between runs). Time the id kernel (M = 1, %globaltimer stamps) and weight each CTA's work by
    # its speed, two refinement passes. Depends on the hardware only (no input values); cached per process.
    ck = (W8.device.index, key)
    if ck in _CAL: return _CAL[ck]
    P = torch.cuda.get_device_properties(W8.device).multi_processor_count
    d, n = C.MODELS[key]["d"], C.MODELS[key]["n"]
    x8 = torch.zeros(1, d, device=W8.device, dtype=C.F8)
    h8 = torch.empty(1, n, device=W8.device, dtype=C.F8)
    one = torch.ones(1, device=W8.device, dtype=torch.float32)
    w = [1.0] * P
    for _ in range(2):
        st = setup(key, "id", W8, _weights=w)
        for _ in range(20): run(st, x8, h8, one, one, one)
        ends = []
        for _ in range(5):
            for _ in range(3): run(st, x8, h8, one, one, one)
            ts = torch.zeros(P * 32, device=W8.device, dtype=torch.int64)
            st["ts"] = ts; run(st, x8, h8, one, one, one); st["ts"] = None
            t = ts.view(P, 32).double()
            ends.append((t[:, 2] - t[:, 0][t[:, 0] > 0].min()).cpu())
        tend = torch.stack(ends).median(0).values
        if error_flag(st) or bool((tend <= 0).any()):
            w = [1.0] * P; break
        mean = float(tend.mean())
        w = [wi * mean / float(ti) for wi, ti in zip(w, tend)]
        m = sum(w) / P; w = [wi / m for wi in w]
        del st
    _CAL[ck] = w
    return w


def setup(key, variant, W8, _weights=None):
    # experimental suffixes (not in VARIANTS, select explicitly): _nc = plain (non-cooperative) launch, _sb = B chunks
    # streamed from L2 instead of resident
    base, *opts = variant.split("_")
    if key not in C.MODELS or base not in VARIANTS or any(o not in ("nc", "sb", "s4", "s6", "s8", "g5", "eb", "aq", "x1", "x2", "x3", "nocal", "nt", "r1", "r2", "r3", "rot", "bs", "noll") and not (o.startswith("pf") and o[2:].isdigit()) for o in opts):
        raise ValueError(f"fusedblock_a: unknown model/variant {key}/{variant}")
    d, n = C.MODELS[key]["d"], C.MODELS[key]["n"]
    if (not isinstance(W8, torch.Tensor) or not W8.is_cuda or W8.dtype != C.F8 or W8.shape != (2 * n, d)
            or not W8.is_contiguous() or W8.data_ptr() % 16):
        raise ValueError("W8 must be an aligned contiguous CUDA FP8 tensor [2n, d]")
    if d % KSTEP or n % TILE:
        raise ValueError("d must be a multiple of 128 and n of 64")
    P = torch.cuda.get_device_properties(W8.device).multi_processor_count
    NT, KI = n // TILE, d // KSTEP
    st = dict(key=key, variant=variant, d=d, n=n, NT=NT, KI=KI, P=P, per_token=False, opts=set(opts))
    st["W8p"] = pair_tiles(W8)
    if base == "id":
        st["U"] = ("identity",); st["V"] = ("identity",); Pg = 1; blk = 0
        dummy = torch.zeros(64, 64, device=C.DEV, dtype=torch.bfloat16)
        st["B1T"] = st["B2T"] = dummy
    else:
        b = int(base[1:])
        if n % b or b % TILE: raise ValueError("block size must divide n and be a multiple of 64")
        B1, B2 = C.haar(b, 10 + b), C.haar(b, 20 + b)
        st["U"] = ("block", B1); st["V"] = ("block", B2)
        st["B1T"] = B1.T.contiguous().to(torch.bfloat16)
        st["B2T"] = B2.T.contiguous().to(torch.bfloat16)
        Pg = b // TILE; blk = 1
    st["Pg"], st["blk"] = Pg, blk
    st["coop"] = 0 if "nc" in st["opts"] else int(os.environ.get("FBA_COOP", "1"))
    st["pf"] = next((int(o[2:]) for o in opts if o.startswith("pf")), int(os.environ.get("FBA_PF", "0")))
    st["rot"] = 1 if ("rot" in opts or os.environ.get("FBA_ROT", "0") == "1") else 0
    st["kflags"] = (1 if "eb" in opts else 0) | (2 if "aq" in opts else 0)
    st["NB"] = NT // Pg if blk else 0
    F = min((P // Pg) * Pg, NT) if blk else 0
    st["fin_from"] = NT     # LL tail exchange abandoned (see notes 17:52); kernel ignores meta bit 3
    st["jfin"] = 1 << 30
    # stream-K rounds before the final round: 2 at N <= 16 (blocks complete in 3 waves, transforms spread out), 1 at
    # N >= 32 (half the split tiles; their FP32 partials cost more at large N). Measured in jobs fba-v5/diag4.
    # Mixing schedules across launches is safe: a split tile adds exactly 2 to its parity counter per launch, every
    # ready flag gets exactly one increment per launch, and the transform items are the same.
    forced = next((int(o[1:]) for o in opts if o in ("r1", "r2", "r3")), int(os.environ.get("FBA_ROUNDS", "0")))
    snap = int(os.environ.get("FBA_SNAP", "0"))
    wts = _weights
    if wts is None and "nocal" not in opts and os.environ.get("FBA_CAL", "0") == "1":   # off: measured worse (v17)
        wts = _calibrate(key, W8)
    st["weights"] = wts

    def sched(kind, r):
        if kind == "id":                    # id: one stream-K round over all tiles
            g, t = make_schedule(NT, KI, P, 1, False, rounds=1, snap=snap, weights=wts); t = [[] for _ in t]
        elif kind == "idblk":               # id kernel on the b256-style block schedule (no transform items)
            g, t = make_schedule(NT, KI, P, 4, True, rounds=r, snap=snap, weights=wts); t = [[] for _ in t]
        else:
            g, t = make_schedule(NT, KI, P, Pg, True, rounds=r, snap=snap, weights=wts)
        if "nt" in opts: t = [[] for _ in t]                # diagnostics only: no transform (output incomplete)
        return _pack(g, t, Pg if blk else 0, st["fin_from"])

    # Schedules by N (measured, jobs fba-v5 / fba-v7rot): transform variants use 2 stream-K rounds before the final
    # round at N <= 16 and 1 round at N >= 32 (half the split tiles, whose FP32 partials cost more at large N); id uses
    # its single stream-K round at N <= 16 and the block schedule (r1) at N >= 32, whichever was faster.
    # Mixing schedules across launches is safe: a split tile adds exactly 2 to its parity counter per launch, every
    # ready flag gets exactly one increment per launch, and the transform items are the same.
    if blk:
        # r1 since the block counters (job fba-v22r), except b1024 at N <= 16 where r2 measured better (fba-v23)
        st["sched_small"] = sched("blk", forced or (2 if Pg >= 16 else 1))
        st["sched_large"] = sched("blk", forced or 1)
    elif "bs" in opts:
        st["sched_small"] = sched("idblk", forced or 2)
        st["sched_large"] = sched("idblk", forced or 1)
    else:
        st["sched_small"] = sched("id", 1)
        st["sched_large"] = sched("idblk", 1)
    st["gub"] = torch.zeros(64, 2 * n, device=C.DEV, dtype=torch.bfloat16)
    st["part"] = torch.zeros(2 * NT * 64 * 128, device=C.DEV, dtype=torch.float32)
    st["hb"] = torch.zeros(64, n, device=C.DEV, dtype=torch.bfloat16)
    st["cnt"] = torch.zeros(2 + 3 * NT, device=C.DEV, dtype=torch.int32)
    for k in ("W8p", "B1T", "B2T", "gub", "part", "hb", "cnt"):
        assert st[k].is_contiguous() and st[k].data_ptr() % 16 == 0, k
    _ext()
    st["info"] = f"fusedblock_a {_BUILD_TAG} P={P} Pg={Pg}"
    return st


def _N(Mc):
    return 8 if Mc <= 8 else 16 if Mc <= 16 else 32 if Mc <= 32 else 64


def run(st, x8, h8, sx, sw, s):
    d, n = st["d"], st["n"]
    if not all(isinstance(t, torch.Tensor) for t in (x8, h8, sx, sw, s)):
        raise TypeError("fusedblock_a: tensors expected")
    M = x8.shape[0] if x8.ndim == 2 else 0
    if not (1 <= M <= 256) or x8.shape != (M, d) or h8.shape != (M, n):
        raise ValueError("fusedblock_a: expected x8 [M, d], h8 [M, n], 1 <= M <= 256")
    if x8.dtype != C.F8 or h8.dtype != C.F8:
        raise TypeError("fusedblock_a: x8 and h8 must be float8_e4m3fn")
    dev = st["W8p"].device
    if (x8.device != dev or h8.device != dev or not x8.is_contiguous() or not h8.is_contiguous()
            or x8.data_ptr() % 16 or h8.data_ptr() % 16):
        raise ValueError("fusedblock_a: x8/h8 must be contiguous, 16-byte aligned, on the weights' device")
    for t in (sx, sw, s):
        if t.device != dev or t.dtype != torch.float32 or t.numel() != 1 or t.data_ptr() % 4:
            raise ValueError("fusedblock_a: scales must be 1-element float32 tensors on the device")
    ext = _ext()
    stream = torch.cuda.current_stream(dev).cuda_stream
    for c0 in range(0, M, 64):
        Mc = min(64, M - c0)
        N = _N(Mc)
        gi, gs, ti, ts = st["sched_small"] if N <= 16 else st["sched_large"]
        mode = 0 if not st["blk"] else 1 if (st["Pg"] == 4 or (st["Pg"] == 8 and N <= 32)) else 2
        if mode == 1 and ("sb" in st["opts"] or os.environ.get("FBA_STREAM_B", "0") == "1"): mode = 2
        if mode == 0 and "s4" in st["opts"]: mode = 3
        if mode == 0 and "s6" in st["opts"]: mode = 4
        if mode == 1 and st["Pg"] == 4 and N <= 16 and "s8" in st["opts"]: mode = 5
        if mode in (1, 2) and N == 64 and "g5" in st["opts"]: mode = 6
        err = ext.fba_launch(N, mode, st["P"], st["W8p"].data_ptr(), x8.data_ptr() + c0 * d,
                             st["gub"].data_ptr(), st["part"].data_ptr(), st["hb"].data_ptr(),
                             h8.data_ptr() + c0 * n, st["cnt"].data_ptr(), st["B1T"].data_ptr(), st["B2T"].data_ptr(),
                             sx.data_ptr(), sw.data_ptr(), s.data_ptr(), gi.data_ptr(), gs.data_ptr(), ti.data_ptr(),
                             ts.data_ptr(), d, n, st["NT"], st["NB"], st["Pg"], Mc, stream, st["coop"], st["ts"].data_ptr() if st.get("ts") is not None else 0, st["pf"] | (st["rot"] << 8) | (st["kflags"] << 9),
                             0, 0, st["jfin"])          # LL tail buffers: abandoned (notes 17:52), unused
        if err:
            raise RuntimeError(f"fusedblock_a launch failed: {err}")


def error_flag(st):
    return _ext().fba_err(0) != 0

# Reference pipeline of the memory-challenge exercise ("red team" in the names below): the honest protocol steps 1 to 4
# (commit, transform, quantise, commit again), in plaintext. Notes, shapes and usage: README.md in this folder.
#   1. commit    originals: by default synthetic, 128 layers of Qwen3-32B's MLP shapes (gate, up: 25600 x 5120; down:
#                5120 x 25600), N(0, 0.02^2) drawn on the GPU per (layer, matrix), rounded to BF16, generated on the fly;
#                Merkle roots over their row-major bytes (merkle.py) and a top root over the roots in table order
#   3. transform Q (dense Haar d x d, master_rotation.haar_orthogonal), per layer a random neuron permutation P and
#                neuron-side U, V of the type, exactly as neuron_quality.py (draw / transform, its float64 path):
#                gate' = U P^T gate Q, up' = U P^T up Q, down' = Q^T down P V, in float64
#   4. quantise  Qwen's block FP8 (one scale per 128 x 128 tile, amax / 448; E4M3 by round to nearest, as
#                diff_mxfp4.fp8_block), then the GPTQ stand-in mask of mask.json (make_mask.py): each code moves
#                by a random number of E4M3 ordinal steps from P(step | rounding interval, position bin), from a random
#                stream of its own per tensor (mask seed, type, transform seed, layer, matrix); the declared codes
#                (uint8) and scales (float32) are committed again
# Importable without side effects (no run, no GPU needed): the step functions (synthetic_original, draw_q, draw_layer,
# transform_tensor, quantise, apply_mask, commit) and declare() / declare_all() for any originals of a supported shape.
# The full-scale run (run()) uses exactly these functions; it writes one row per type to results/pipeline.jsonl.
#
# Usage (from the repository root, PYTHONPATH=.):
#   CPU tests, small shapes:  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 python memory_challenges/declared_table/pipeline.py test
#   full scale, one type:     RT_MASK_SEED=<seed> POE_DECLARED_DIR=<POE_DECLARED_DIR> \
#                               python memory_challenges/declared_table/pipeline.py run <type> [--save]     (64 GB RAM)
#   (--save: the declared codes, scales and manifest.json go to <POE_DECLARED_DIR>/<type>/)
import os, sys, json, time, math, random, argparse, subprocess, contextlib
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
# the cheater-cost study's reference quantiser (diff_mxfp4.fp8_block) and E4M3 helpers (diff_fp8), checked against below
for p in (HERE, os.path.join(REPO, "cheating", "overhead", "storage")):
    if p not in sys.path: sys.path.insert(0, p)
import torch
import torch.nn.functional as F
import merkle as MK
from common import neuron_quality as NQ          # online, transpose, block_stage, kron_stages, sign_stage
from common import master_rotation as MR         # haar_orthogonal
from common import transforms as C               # haar, sylvester (plain torch)
from common import transforms as BH              # paley2_49 (plain torch)
from common.paths import declared_dir
from diff_mxfp4 import fp8_block                 # the reference quantiser

TYPES = ["block32", "block128", "block256", "hadamard", "kron", "resid"]
MATS = ("gate", "up", "down")
LAYERS, N, D, TILE = 128, 25600, 5120, 128
STD = 0.02
ORIG_SEED = 20261111          # synthetic originals: generator seed ORIG_SEED + 3 layer + j (j: gate 0, up 1, down 2)
TSEED = 20261112              # transform seed: Q = haar_orthogonal(d, TSEED); layer l: s = TSEED + 10 (l + 1), + 0..6
F8 = 448.0
MASK = f"{HERE}/mask.json"
OUT = f"{HERE}/results/pipeline.jsonl"
JOB = os.environ.get("SLURM_JOB_ID", "local")
SMALL = {"block32": (256, 128), "block128": (256, 128), "block256": (512, 128), "hadamard": (3200, 128),
         "kron": (256, 128), "resid": (256, 128)}           # one small (n, d) per type that runs on the CPU in seconds

# ---------------- E4M3 (as diff_fp8.py: grid, rtn, ordinal, cells with 8 position bins) ----------------
E4M3 = torch.arange(127, dtype=torch.uint8).view(torch.float8_e4m3fn).float()   # magnitudes of codes 0..126 (127: NaN)
HI = torch.cat([E4M3[1:], torch.tensor([480.0])])     # each rounding interval's upper end; [448, 480) saturates to 448
NK, POS = E4M3.numel(), 8                              # 127 rounding intervals, 8 position bins
NCELL = NK * POS
SPAN = 240                                             # drawn steps are histogrammed over [-240, 240] (file: |step| <= 237)

def rtn(x):
    return x.clamp(-F8, F8).to(torch.float8_e4m3fn)

def ordinal(c):
    # signed ordinal of E4M3 codes: magnitude index 0..126 (the 7 low bits) times the sign; -0 -> 0
    b = c.view(torch.uint8).int(); m = b & 0x7F
    return torch.where(b >= 128, -m, m)

def cells(x):
    # interval k (grid[k] <= |x| < grid[k+1]; 126: saturated) and position bin b (8 equal bins), as k * 8 + b
    g, hi = E4M3.to(x.device), HI.to(x.device); xa = x.abs()
    k = (torch.bucketize(xa, g, right=True) - 1).clamp(0, NK - 1)
    return k * POS + ((xa - g[k]) / (hi[k] - g[k]) * POS).long().clamp(0, POS - 1)

# ---------------- shapes ----------------
def factors(kind, n):
    # the factor sizes of a type's neuron-side transform at hidden size n (raises if n is not supported)
    if kind == "resid": return []
    if kind.startswith("block"):
        b = int(kind[5:]); assert n % b == 0, f"{kind}: n = {n} is not a multiple of {b}"; return [b]
    if kind == "kron":                       # two Haar m x m factors, n = m^2 (n = 25600: 160 x 160)
        m = math.isqrt(n); assert m * m == n, f"kron: n = {n} is not a square"; return [m, m]
    if kind == "hadamard":                   # H100 (Paley II) (x) H16 (x) ... (x) H(2^r), n = 100 * 2^k (25600: [100, 16, 16])
        k = (n // 100).bit_length() - 1
        assert n % 100 == 0 and n // 100 == 1 << k, f"hadamard: n = {n} is not 100 * 2^k"
        return [100] + [16] * (k // 4) + ([1 << (k % 4)] if k % 4 else [])
    raise ValueError(kind)

def check_shape(kind, n, d):
    assert n % TILE == 0 and d % TILE == 0, f"n = {n}, d = {d}: both must be multiples of {TILE} (scale tiles)"
    factors(kind, n)

# ---------------- step 1: originals (the default provider) and commitments ----------------
def synthetic_original(l, j, n=N, d=D, device="cuda"):
    # N(0, 0.02^2), float32 on the device's generator, rounded to BF16; gate / up (n, d), down (d, n)
    shape = (n, d) if j < 2 else (d, n)
    g = torch.Generator(device=device).manual_seed(ORIG_SEED + 3 * l + j)
    return (torch.randn(shape, generator=g, device=device, dtype=torch.float32) * STD).to(torch.bfloat16)

def synthetic_originals(layers=LAYERS, n=N, d=D, device="cuda"):
    # the default provider: (layer, {"gate", "up", "down"}) per layer, generated on the fly
    for l in range(layers):
        yield l, {name: synthetic_original(l, j, n, d, device) for j, name in enumerate(MATS)}

def commit(t, keep=False):
    # Merkle root of a tensor's row-major bytes (and the levels for openings if keep); see merkle.py
    return MK.tensor_root(t, keep=keep)

def scale_bytes(s):
    # the scales' row-major float32 bytes, zero-padded to a multiple of 128 bytes for the commitment (at the full shapes
    # a scale array is 32,000 bytes = 250 units, so nothing is padded)
    raw = s.contiguous().reshape(-1).view(torch.uint8)
    pad = -raw.numel() % MK.UNIT
    return torch.cat([raw, raw.new_zeros(pad)]) if pad else raw

def commit_top(roots):
    return MK.top_root(roots)

# ---------------- step 3: transform (neuron_quality.draw / transform, float64) ----------------
def layer_seed(tseed, l):
    return tseed + 10 * (l + 1)

@contextlib.contextmanager
def _factors_on_cpu():
    # hidden_kernels.common builds its matrices on the CPU and moves them to common.DEV; keep them on the CPU here (the
    # values are the same), so that drawing needs no GPU
    old = C.DEV; C.DEV = "cpu"
    try: yield
    finally: C.DEV = old

def draw_q(d, tseed, device="cpu"):
    # the residual Haar Q (master_rotation.haar_orthogonal: QR on the GPU when CUDA is visible, else on the CPU)
    return MR.haar_orthogonal(d, tseed).to(device).double()

def draw_layer(kind, n, l, tseed, device="cpu"):
    # layer l's permutation and neuron-side U, V as stage lists acting on row vectors (y = x @ U, neuron_quality.online)
    fs, s = factors(kind, n), layer_seed(tseed, l)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(s)).to(device)
    with _factors_on_cpu():
        if kind == "resid":
            U, V = [], []
        elif kind.startswith("block"):        # one shared Haar b x b block per layer and side
            U, V = [NQ.block_stage(C.haar(fs[0], s + 1).to(device))], [NQ.block_stage(C.haar(fs[0], s + 2).to(device))]
        elif kind == "kron":                  # independent Haar factors for U and V
            U = NQ.kron_stages([C.haar(fs[0], s + 1).to(device), C.haar(fs[1], s + 2).to(device)])
            V = NQ.kron_stages([C.haar(fs[0], s + 3).to(device), C.haar(fs[1], s + 4).to(device)])
        else:                                 # hadamard: U = H D_U, V = D_V H
            H = [BH.paley2_49().to(device)] + [C.sylvester(m).to(device) for m in fs[1:]]
            sg = lambda k: (torch.randint(0, 2, (n,), generator=torch.Generator().manual_seed(s + k)) * 2 - 1).double().to(device)
            U, V = NQ.kron_stages(H) + [NQ.sign_stage(sg(5))], [NQ.sign_stage(sg(6))] + NQ.kron_stages(H)
    return dict(kind=kind, layer=l, seed=s, perm=perm, U=U, V=V, Ut=NQ.transpose(U))

def transform_tensor(W, name, Q, lt):
    # the exact declared values (float64): gate / up: U P^T W Q; down: Q^T W P V (neuron_quality.transform)
    if name in ("gate", "up"):
        A = (W.double() @ Q)[lt["perm"]].T.contiguous()
        return NQ.online(A, lt["Ut"], True).T.contiguous()
    A = (Q.T @ W.double())[:, lt["perm"]].contiguous()
    return NQ.online(A, lt["V"], True).contiguous()

def transform_layer(Ws, Q, lt):
    return {name: transform_tensor(Ws[name], name, Q, lt) for name in MATS}

# ---------------- step 4: quantise and mask ----------------
def quantise(W):
    # block FP8 as diff_mxfp4.fp8_block; returns x = W / tile scale (FP32, what the E4M3 cast sees), the RTN codes
    # (float8_e4m3fn) and the scales (float32, (rows / 128, cols / 128))
    n, k = W.shape
    Wb = W.double().reshape(n // TILE, TILE, k // TILE, TILE)
    s = (Wb.abs().amax((1, 3)) / F8).clamp_min(1e-12)
    x = (Wb / s[:, None, :, None]).float().reshape(n, k)
    return x, x.to(torch.float8_e4m3fn), s.float()

def load_mask(path=MASK):
    # mask.json (make_mask.py) as sampling tables: P(bucket | cell) over steps -8..8, and per interval and side the tail
    # distributions that resolve the -8 / +8 buckets
    raw = open(path, "rb").read(); M = json.loads(raw)
    steps = M["steps"]; S = len(steps); mid = steps.index(0)
    assert steps == list(range(steps[0], steps[-1] + 1)) and steps[0] == -steps[-1], "steps"
    assert M["intervals"] == NK and M["pos_bins"] == POS and len(M["prob"]) == NK and len(M["tail"]) == NK
    assert torch.equal(torch.tensor(M["grid"], dtype=torch.float32), E4M3), "the file's grid is not the E4M3 grid"
    P = torch.tensor(M["prob"], dtype=torch.float64).view(NCELL, S)
    assert (P >= 0).all()
    sums = P.sum(1); P = P / sums[:, None]
    cum = P.cumsum(1)[:, :S - 1]                       # u >= cum[c, s] adds one to the bucket index
    L = max(len(t["steps"]) for pair in M["tail"] for t in pair)
    tsteps = torch.zeros(NK, 2, L, dtype=torch.int32); tcum = torch.full((NK, 2, L), 2.0, dtype=torch.float64)
    Pt = torch.zeros(NK * 2, 2 * SPAN + 1, dtype=torch.float64); tdev = 0.0
    for k in range(NK):
        for side in range(2):
            t = M["tail"][k][side]; p = torch.tensor(t["prob"], dtype=torch.float64); st = torch.tensor(t["steps"])
            assert ((st <= steps[0]) if side == 0 else (st >= steps[-1])).all() and st.abs().max() <= SPAN, "tail steps"
            tdev = max(tdev, abs(p.sum().item() - 1)); p = p / p.sum()
            tsteps[k, side, :len(st)] = st.int(); tcum[k, side, :len(st) - 1] = p.cumsum(0)[:-1]
            Pt[k * 2 + side, st + SPAN] = p
    Pfull = torch.zeros(NCELL, 2 * SPAN + 1, dtype=torch.float64)          # P(step | cell), tails expanded
    Pfull[:, SPAN + steps[1]:SPAN + steps[-2] + 1] = P[:, 1:S - 1]
    kk = torch.arange(NCELL) // POS
    Pfull += P[:, :1] * Pt[kk * 2] + P[:, S - 1:] * Pt[kk * 2 + 1]
    return dict(path=path, file_b2s=MK.b2s(raw, b"RTfile").hex(), json=M, steps=steps, S=S, mid=mid,
                P=P, Pt=Pt, Pfull=Pfull, max_row_dev=(sums - 1).abs().max().item(), max_tail_dev=tdev, L=L,
                dev=dict(cumT=cum.T.contiguous(), tstepsT=tsteps.view(NK * 2, L), tcumT=tcum.view(NK * 2, L).T.contiguous()),
                on={})

def _tables(M, device):
    key = str(device)
    if key not in M["on"]: M["on"][key] = {a: b.to(device) for a, b in M["dev"].items()}
    return M["on"][key]

def mask_stream_seed(mask_seed, kind, tseed, l, name):
    # one random stream per tensor: a 63-bit generator seed from (mask secret seed, type, transform seed, layer, matrix)
    h = MK.b2s(f"{int(mask_seed)}|{kind}|{int(tseed)}|{int(l)}|{name}".encode(), b"RTmask")
    return int.from_bytes(h[:8], "little") & ((1 << 63) - 1)

def mask_generator(mask_seed, kind, tseed, l, name, device="cpu"):
    # a fresh generator per tensor (the stream depends on the device type: CUDA Philox vs CPU Mersenne twister)
    return torch.Generator(device=device).manual_seed(mask_stream_seed(mask_seed, kind, tseed, l, name))

def draw_steps(cell, M, gen):
    # one step per weight: a bucket from P(. | cell) by inverse CDF of u ~ U[0, 1) (float64); the +-8 buckets are then
    # resolved from the interval's tail distribution with a second uniform, in index order, from the same stream
    T = _tables(M, cell.device)
    u = torch.rand(cell.shape, generator=gen, device=cell.device, dtype=torch.float64)
    idx = torch.zeros(cell.shape, dtype=torch.int64, device=cell.device)
    for s in range(M["S"] - 1):
        idx += u >= T["cumT"][s][cell]
    del u
    step = (idx - M["mid"]).int()
    sel = ((idx == 0) | (idx == M["S"] - 1)).nonzero().flatten()
    if sel.numel():
        row = (cell[sel] // POS) * 2 + (idx[sel] == M["S"] - 1).long()
        u2 = torch.rand(sel.shape, generator=gen, device=cell.device, dtype=torch.float64)
        j = torch.zeros(sel.shape, dtype=torch.int64, device=cell.device)
        for s in range(M["L"] - 1):
            j += u2 >= T["tcumT"][s][row]
        step[sel] = T["tstepsT"][row, j]
    return idx, step

def step_codes(rc, x, step):
    # declared codes: ordinal(declared) = ordinal(rc) + sign(x) step, clamped to [-126, 126]; magnitude index = |ordinal|,
    # sign bit when negative; a declared ordinal 0 keeps the sign of x. Returns uint8 codes and the applied steps
    o = ordinal(rc)
    sx = torch.where(x < 0, -1, 1).int()
    new = (o + sx * step).clamp(-126, 126)
    neg = (new < 0) | ((new == 0) & torch.signbit(x))
    return (new.abs() | (neg.int() << 7)).to(torch.uint8), sx * (new - o)

def apply_mask(x, rc, M, gen):
    # the GPTQ stand-in on one tensor: x (FP32 values / tile scale), rc (RTN codes). Returns the declared uint8 codes
    # (shape of x) and per weight (flat): cell, bucket index, drawn step, applied step
    cell = cells(x).flatten()
    idx, step = draw_steps(cell, M, gen)
    code, applied = step_codes(rc.flatten(), x.flatten(), step)
    return code.view(x.shape), dict(cell=cell, idx=idx, step=step, applied=applied)

class _NoClock:
    @contextlib.contextmanager
    def __call__(self, name): yield

def declare_tensor(W, l, name, Q, lt, M, kind, tseed, mask_seed, clk=None, details=False):
    # one original -> its declared codes (uint8) and scales (float32); details: also the exact float64 values, x, the
    # RTN codes and the mask's per-weight record
    clk = clk or _NoClock()
    with clk("transform"): Wt = transform_tensor(W, name, Q, lt)
    with clk("quantise"): x, rc, s = quantise(Wt)
    with clk("mask"): code, info = apply_mask(x, rc, M, mask_generator(mask_seed, kind, tseed, l, name, x.device))
    out = dict(codes=code, scales=s)
    if details: out.update(exact=Wt, x=x, rtn=rc, **info)
    return out

def declare(originals, kind, tseed, mask_seed, mask=MASK, details=False):
    # the pipeline on any originals: a dict {layer: {"gate", "up", "down"}} or an iterable of (layer, dict); gate and up
    # (n, d), down (d, n), on one device. Yields (layer, name, declare_tensor(...)) in table order
    items = originals.items() if isinstance(originals, dict) else originals
    Q = M = None
    for l, Ws in items:
        n, d = Ws["gate"].shape; dev = Ws["gate"].device
        assert Ws["up"].shape == (n, d) and Ws["down"].shape == (d, n), "shapes"
        if Q is None:
            check_shape(kind, n, d); Q = draw_q(d, tseed, dev); M = mask if isinstance(mask, dict) else load_mask(mask)
        lt = draw_layer(kind, n, l, tseed, dev)
        for name in MATS:
            yield l, name, declare_tensor(Ws[name], l, name, Q, lt, M, kind, tseed, mask_seed, details=details)

def declare_all(originals, kind, tseed, mask_seed, mask=MASK, details=False):
    return {(l, name): r for l, name, r in declare(originals, kind, tseed, mask_seed, mask, details)}

# ---------------- checks ----------------
class Clock:
    def __init__(self, device): self.t, self.dev = {}, torch.device(device)
    def sync(self):
        if self.dev.type == "cuda": torch.cuda.synchronize()
    @contextlib.contextmanager
    def __call__(self, name):
        self.sync(); t0 = time.perf_counter()
        yield
        self.sync(); self.t[name] = self.t.get(name, 0.0) + time.perf_counter() - t0

def rel(a, b):
    a, b = a.double(), b.double()
    return dict(max=((a - b).abs().max() / b.abs().max()).item(), l2=((a - b).norm() / b.norm()).item())

def orth_err(M_):
    G = M_ @ M_.T; G.diagonal().sub_(1.0)
    return G.abs().max().item()

def stage_factor_errs(stages):
    e = 0.0
    for s in stages:
        e = max(e, (s[1].abs() - 1).abs().max().item() if s[0] == "sign" else orth_err(s[1]))
    return e

def open_check(t, root, levels, rng):
    # the opening of one random 128-byte unit verifies with hashlib only; the same unit with one bit flipped does not
    raw = t.contiguous().reshape(-1).view(torch.uint8)
    nu = raw.numel() // MK.UNIT; i = rng.randrange(nu)
    unit = raw[MK.UNIT * i:MK.UNIT * (i + 1)].cpu().numpy().tobytes(); sibs = MK.path(levels, i)
    bad = bytearray(unit); bad[rng.randrange(MK.UNIT)] ^= 1 << rng.randrange(8)
    return MK.verify_unit(unit, i, nu, sibs, root) and not MK.verify_unit(bytes(bad), i, nu, sibs, root)

@torch.no_grad()
def layer_checks(Ws, Wts, Q, lt, device, explicit, nx=64):
    # orthogonality of U and V (explicit n x n if `explicit`; always: every factor, and U^T after U is the identity on
    # random vectors), the permutation, and function equivalence: the MLP of the declared float64 matrices with the
    # online steps of neuron_quality.py (g = gate'(x Q) @ U, u likewise, h = silu(g) * u, y = h @ V, out = y @ down'^T)
    # equals the original MLP's output, rotated (out_orig @ Q), on nx random inputs
    U, V, Ut, perm = lt["U"], lt["V"], lt["Ut"], lt["perm"]; n, d = Ws["gate"].shape; l = lt["layer"]
    res = dict(layer=l, perm_ok=torch.equal(perm.sort().values, torch.arange(n, device=perm.device)),
               U_factor_orth_max=stage_factor_errs(U), V_factor_orth_max=stage_factor_errs(V))
    if explicit:
        for nm, st in (("U", U), ("V", V)):
            Mx = NQ.online(torch.eye(n, dtype=torch.float64, device=device), st, True)
            res[f"{nm}_orth_max"] = orth_err(Mx); del Mx
            if torch.device(device).type == "cuda": torch.cuda.empty_cache()
    g = torch.Generator().manual_seed(4242 + l)
    Z = torch.randn(8, n, generator=g, dtype=torch.float64).to(device)
    res["U_inverse_max"] = (NQ.online(NQ.online(Z, U, True), Ut, True) - Z).abs().max().item()
    res["V_inverse_max"] = (NQ.online(NQ.online(Z, V, True), NQ.transpose(V), True) - Z).abs().max().item()
    X = torch.randn(nx, d, generator=g, dtype=torch.float64).to(device)
    go, uo = X @ Ws["gate"].double().T, X @ Ws["up"].double().T
    ref = (F.silu(go) * uo) @ Ws["down"].double().T
    Xr = X @ Q
    g2, u2 = NQ.online(Xr @ Wts["gate"].T, U, True), NQ.online(Xr @ Wts["up"].T, U, True)
    outp = NQ.online(F.silu(g2) * u2, V, True) @ Wts["down"].T
    res["gate_online_vs_permuted"] = rel(g2, go[:, perm])
    res["out_vs_rotated_original"] = rel(outp, ref @ Q)
    res["inputs"] = nx
    errs = [res["U_factor_orth_max"], res["V_factor_orth_max"], res["U_inverse_max"], res["V_inverse_max"],
            res["gate_online_vs_permuted"]["max"], res["out_vs_rotated_original"]["max"]]
    errs += [res[k] for k in ("U_orth_max", "V_orth_max") if k in res]
    res["pass"] = bool(res["perm_ok"]) and max(errs) < 1e-10
    return res

def moved_corr(a, b, M):
    # two tensors' mask records (same shape): Pearson correlation of their "moved" flags (applied step != 0), raw and
    # after subtracting each weight's expected moved probability given its cell (what its magnitude explains)
    P0 = M["P"][:, M["mid"]].to(a["cell"].device)
    fa, fb = (a["applied"] != 0).double(), (b["applied"] != 0).double()
    ea, eb = 1 - P0[a["cell"]], 1 - P0[b["cell"]]
    def corr(u, v):
        u = u - u.mean(); v = v - v.mean()
        return ((u * v).sum() / (u.norm() * v.norm())).item()
    n = fa.numel()
    return dict(weights=n, raw=corr(fa, fb), residual=corr(fa - ea, fb - eb), cells_expected=corr(ea, eb),
                se_independent=1 / math.sqrt(n), both_moved=(fa * fb).mean().item(), both_expected=(ea * eb).mean().item())

def wilson_z(chi2, df):
    if df <= 0: return 0.0
    return ((chi2 / df) ** (1 / 3) - (1 - 2 / (9 * df))) / math.sqrt(2 / (9 * df))

def fit(O, E, Pm, min_e=5.0):
    # Pearson chi2 of observed counts O against expected E (rows: conditions) over entries with E >= min_e (Wilson-
    # Hilferty z), the largest single-entry |z|, and the observed counts where the file's probability is zero
    keep = E >= min_e
    chi2 = (((O - E) ** 2) / E.clamp_min(1e-300))[keep].sum().item()
    rows = (keep.sum(1) > 0).sum().item(); df = int(keep.sum().item() - rows)
    z = ((O - E) / (E * (1 - Pm)).clamp_min(1e-300).sqrt())[keep & (Pm < 1)]
    return dict(chi2=chi2, df=df, z_wh=wilson_z(chi2, df), max_abs_z=z.abs().max().item() if z.numel() else 0.0,
                zero_prob_hits=int(O[(Pm == 0)].sum().item()))

MAG_RANGES = ((256, 1e9), (128, 256), (64, 128), (32, 64), (16, 32), (8, 16), (4, 8), (0, 4))   # as make_mask.py

def new_acc(M, device):
    z = lambda m: torch.zeros(m, dtype=torch.int64, device=device)
    return dict(cell_bucket=z(NCELL * M["S"]), step=z(2 * SPAN + 1), applied=z(505), k_moved=z(NK * 2),
                tail=z(NK * 2 * (2 * SPAN + 1)), codes=z(256), rtn=z(256), clamped=z(1), step0_changed=z(1))

def accumulate(acc, r, M):
    S = M["S"]; cell, idx, step, applied = r["cell"], r["idx"], r["step"], r["applied"]
    k = cell // POS; rcu = r["rtn"].view(torch.uint8).flatten(); code = r["codes"].flatten()
    acc["cell_bucket"] += torch.bincount(cell * S + idx, minlength=NCELL * S)
    acc["step"] += torch.bincount((step + SPAN).long(), minlength=2 * SPAN + 1)
    acc["applied"] += torch.bincount((applied + 252).long(), minlength=505)
    acc["k_moved"] += torch.bincount(k * 2 + (applied != 0).long(), minlength=NK * 2)
    tl = (idx == 0) | (idx == S - 1)
    acc["tail"] += torch.bincount((k[tl] * 2 + (idx[tl] == S - 1).long()) * (2 * SPAN + 1) + (step[tl] + SPAN).long(),
                                  minlength=NK * 2 * (2 * SPAN + 1))
    acc["codes"] += torch.bincount(code.long(), minlength=256)
    acc["rtn"] += torch.bincount(rcu.long(), minlength=256)
    acc["clamped"] += (applied != step).sum()
    acc["step0_changed"] += ((idx == M["mid"]) & (code != rcu)).sum()

def mask_stats(acc, M):
    # the realised mask against mask.json: goodness of fit given the cells the data fell in (buckets and tails), moved
    # shares realised / expected given the cells / measured on real GPTQ (the file's "measured"), by magnitude range
    S, mid = M["S"], M["mid"]; W_ = 2 * SPAN + 1
    O = acc["cell_bucket"].double().cpu().view(NCELL, S); P = M["P"]
    nc = O.sum(1, keepdim=True); Nw = O.sum().item()
    main = fit(O, nc * P, P)
    T = acc["tail"].double().cpu().view(NK * 2, W_)
    Ok = O.view(NK, POS, S).sum(1)
    nt = torch.stack([Ok[:, 0], Ok[:, S - 1]], 1).reshape(NK * 2)
    tail = fit(T, nt[:, None] * M["Pt"], M["Pt"]); tail["counts_consistent"] = bool(torch.equal(T.sum(1), nt))
    A = acc["applied"].double().cpu() / Nw; a = lambda lo, hi: A[lo + 252:hi + 253].sum().item()
    Sd = acc["step"].double().cpu() / Nw; sd = lambda lo, hi: Sd[lo + SPAN:hi + SPAN + 1].sum().item()
    Es = (nc * M["Pfull"]).sum(0) / Nw; e = lambda lo, hi: Es[lo + SPAN:hi + SPAN + 1].sum().item()
    shares = lambda f: dict(p_moved=1 - f(0, 0), p_plus1=f(1, 1), p_minus1=f(-1, -1), p_abs_ge_2=1 - f(-1, 1),
                               p_abs_ge_8=1 - f(-7, 7))
    realised, drawn, expected = shares(a), shares(sd), shares(e)
    var = (nc[:, 0] * (1 - P[:, mid]) * P[:, mid]).sum().item()
    z_moved = (drawn["p_moved"] - expected["p_moved"]) * Nw / math.sqrt(max(var, 1e-300))
    KM = acc["k_moved"].double().cpu().view(NK, 2); nk = Ok.sum(1)
    ek = (nc[:, 0] * (1 - P[:, mid])).view(NK, POS).sum(1)
    by_mag = {}
    for lo, hi in MAG_RANGES:
        ks = [k for k in range(NK) if lo <= E4M3[k].item() < hi]; w = max(nk[ks].sum().item(), 1)
        key = f"[{lo}, {float(hi)})" if hi >= 1e9 else f"[{lo}, {hi})"
        by_mag[key] = dict(share_of_weights=nk[ks].sum().item() / Nw, realised_moved=KM[ks, 1].sum().item() / w,
                           drawn_nonzero=1 - Ok[ks, mid].sum().item() / w, expected_given_cells=ek[ks].sum().item() / w,
                           measured=M["json"]["measured"]["p_differs_by_magnitude"].get(key))
    passed = (main["zero_prob_hits"] == 0 and tail["zero_prob_hits"] == 0 and abs(main["z_wh"]) < 5
              and abs(tail["z_wh"]) < 5 and abs(z_moved) < 5 and tail["counts_consistent"])
    return {"pass": passed, "realised": realised, "drawn": drawn, "expected_given_cells": expected,
            "measured": M["json"]["measured"], "z_drawn_moved_vs_expected": z_moved, "fit": dict(main=main, tail=tail),
            "by_magnitude": by_mag, "position_bin_share": O.view(NK, POS, S).sum((0, 2)).div(Nw).tolist(),
            "clamped_share": acc["clamped"].item() / Nw, "step0_changed": int(acc["step0_changed"].item()),
            "applied_hist_nonzero": {int(i) - 252: int(v) for i, v in enumerate(acc["applied"].cpu().tolist()) if v}}

def provenance():
    git = lambda *a: subprocess.run(["git", *a], cwd=REPO, capture_output=True, text=True).stdout.strip()
    files = {f: MK.b2s(open(f"{HERE}/{f}", "rb").read(), b"RTfile").hex()[:16] for f in ("pipeline.py", "merkle.py")}
    return dict(job=JOB, host=os.uname().nodename, torch=torch.__version__, git_head=git("rev-parse", "HEAD"),
                files_b2s16=files, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")

def describe(kind, n):
    fs = factors(kind, n)
    if kind.startswith("block"): return f"Q Haar; P random; U, V blockdiag of one shared Haar {fs[0]}x{fs[0]} per layer and side"
    if kind == "kron": return f"Q Haar; P random; U, V Kronecker of two Haar {fs[0]}x{fs[1]} factors (independent for U and V)"
    if kind == "hadamard":
        return "Q Haar; P random; U = H D_U, V = D_V H, H = " + " (x) ".join(f"H{m}" for m in fs) + " (H100 Paley II, q = 49), random signs"
    return "Q Haar; P random; U = V = identity"

MERKLE_SPEC = ("BLAKE2s-256 (hashlib.blake2s, digest 32, no key or salt); leaves: 128-byte units of the row-major bytes, "
               "person 'RTleaf'; nodes: left || right, person 'RTnode'; an odd last node is carried up; per tensor one root "
               "for the codes and one for the scales (their float32 bytes, zero-padded to a multiple of 128 bytes, none at the full shapes); declared top: the same tree over [codes root, scales root] per tensor "
               "in table order, nodes with person 'RTtop' (originals top: over the per-tensor roots); redteam/merkle.py")
MASK_STREAM_RULE = ("one generator per tensor, seeded with the first 8 bytes (little endian, top bit cleared) of "
                    "BLAKE2s-256(person 'RTmask', f'{mask_seed}|{type}|{transform_seed}|{layer}|{matrix}'), matrix in "
                    "gate / up / down; draws: u ~ U[0,1) float64 per weight (row-major) -> bucket by inverse CDF of "
                    "P(. | cell); then a second uniform per +-8 bucket (in index order) -> tail step")

# ---------------- the run ----------------
@torch.no_grad()
def run(kind, n=N, d=D, layers=LAYERS, device="cuda", mask_path=MASK, tseed=TSEED, mask_seed=None, save_dir=None,
        out=OUT, check_layer=0, explicit=True, log=lambda s: print(s, flush=True)):
    # steps 1 to 4 on the synthetic originals, with every check, the record and optionally the saved declared tensors
    assert kind in TYPES and mask_seed is not None
    check_shape(kind, n, d)
    t_start = time.time(); clk = Clock(device); rng = random.Random(f"opening|{kind}|{tseed}")
    prov = provenance() if out else {}
    log(f"== pipeline {kind}: n {n}, d {d}, {layers} layers, device {device}, job {JOB}, "
        f"{time.strftime('%Y-%m-%d %H:%M:%S %Z')}; {describe(kind, n)}")
    checks = {}
    with clk("selftests"):
        checks["merkle_selftest"] = MK.selftest(device, log=log)
    M = load_mask(mask_path)
    log(f"mask {mask_path}: b2s {M['file_b2s'][:16]}, rows renormalised (max |sum - 1| {M['max_row_dev']:.1e}, tails {M['max_tail_dev']:.1e})")
    table = [(l, j, MATS[j]) for l in range(layers) for j in range(3)]

    # step 1: commit the originals
    roots_o, opened = [], 0
    for l, j, name in table:
        with clk("generate_originals"): W = synthetic_original(l, j, n, d, device)
        with clk("commit_originals"): r, lv = commit(W, keep=True)
        with clk("open_verify"): assert open_check(W, r, lv, rng), f"opening L{l} {name}"
        opened += 1; roots_o.append(r); del W, lv
    top_o = commit_top(roots_o)
    log(f"step 1: originals committed, top root {top_o.hex()} ({len(roots_o)} tensors, {clk.t['commit_originals']:.1f}s hashing)")

    # steps 3 and 4 (the transform seed is used only from here on)
    with clk("draw"): Q = draw_q(d, tseed, device)
    checks["Q_orth_max"] = orth_err(Q); assert checks["Q_orth_max"] < 1e-10, checks
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        if os.path.exists(f"{save_dir}/manifest.json"): os.remove(f"{save_dir}/manifest.json")
    acc = new_acc(M, device)
    err = {m: [0.0, 0.0, 0.0] for m in MATS}           # sum (deq - W')^2, sum (RTN deq - W')^2, sum W'^2
    roots_c, roots_s, files = [], [], []
    recommit_bad = fp8_bad = 0; full = {}; corr = None
    for l in range(layers):
        with clk("draw"): lt = draw_layer(kind, n, l, tseed, device)
        keepW, keepT, rec0 = {}, {}, None
        for j, name in enumerate(MATS):
            with clk("regenerate_originals"): W = synthetic_original(l, j, n, d, device)
            with clk("recommit_check"): recommit_bad += commit(W) != roots_o[3 * l + j]
            r = declare_tensor(W, l, name, Q, lt, M, kind, tseed, mask_seed, clk=clk, details=True)
            Wt, code, s = r["exact"], r["codes"], r["scales"]
            if l == check_layer: keepW[name], keepT[name] = W, Wt
            del W
            with clk("check_fp8_block"):
                c2, s2 = fp8_block(Wt)
                fp8_bad += not (torch.equal(c2.view(torch.uint8), r["rtn"].view(torch.uint8)) and torch.equal(s2, s)); del c2, s2
            with clk("stats"):
                accumulate(acc, r, M)
                shp = (Wt.shape[0] // TILE, TILE, Wt.shape[1] // TILE, TILE); sx = s[:, None, :, None]
                deq = (code.view(torch.float8_e4m3fn).float().view(shp) * sx).view(Wt.shape)
                err[name][0] += (deq.double() - Wt).pow(2).sum().item(); del deq
                deq = (r["rtn"].float().view(shp) * sx).view(Wt.shape)
                err[name][1] += (deq.double() - Wt).pow(2).sum().item(); del deq
                err[name][2] += Wt.pow(2).sum().item()
                if l == 0 and name == "gate": rec0 = dict(cell=r["cell"], applied=r["applied"])
                if l == 0 and name == "up":
                    corr = moved_corr(rec0, r, M); rec0 = None
                    log(f"moved-flag correlation, L0 gate vs up: {json.dumps(corr)}")
            for key in ("exact", "x", "rtn", "cell", "idx", "step", "applied"): r.pop(key)
            del r, Wt
            with clk("commit_declared"):
                rc_, lvc = commit(code, keep=True); sb = scale_bytes(s); rs_, lvs = commit(sb, keep=True)
            with clk("open_verify"):
                assert open_check(code, rc_, lvc, rng) and open_check(sb, rs_, lvs, rng), f"declared opening L{l} {name}"
                opened += 2
                if l == 0 and j == 0:                                   # one flipped byte changes the root
                    fl = code.clone().view(-1); fl[rng.randrange(fl.numel())] ^= 1
                    checks["flip_changes_root"] = commit(fl) != rc_; del fl
                    assert checks["flip_changes_root"]
            del lvc, lvs, sb
            roots_c.append(rc_); roots_s.append(rs_)
            if save_dir:
                with clk("save"):
                    cf, sf = f"L{l:03d}_{name}_codes.u8", f"L{l:03d}_{name}_scales.f32"
                    for fn, t in ((cf, code), (sf, s)):
                        with open(f"{save_dir}/{fn}", "wb") as f:
                            f.write(t.cpu().contiguous().view(torch.uint8).numpy().tobytes()); f.flush(); os.fsync(f.fileno())
                    files.append(dict(layer=l, name=name, shape=list(code.shape), codes=cf, codes_bytes=code.numel(),
                                      scales=sf, scales_shape=list(s.shape), codes_root=rc_.hex(), scales_root=rs_.hex()))
            del code, s
        if l == check_layer:
            with clk("layer_checks"): full = layer_checks(keepW, keepT, Q, lt, device, explicit)
            log(f"layer {l} checks: {json.dumps(full)}")
        del keepW, keepT
        if l % 16 == 15 or l == layers - 1:
            log(f"  layer {l} done, {time.time() - t_start:.0f}s; " + ", ".join(f"{a} {b:.1f}" for a, b in clk.t.items()))
    top_d = commit_top([r for pair in zip(roots_c, roots_s) for r in pair])
    log(f"step 4: declared committed, top root {top_d.hex()}")

    # records
    hist = acc["codes"].cpu(); total = int(hist.sum())
    mstats = mask_stats(acc, M)
    corr_ok = corr is None or abs(corr["residual"]) < 5 * corr["se_independent"]
    checks.update(opened_and_verified=opened, recommit_mismatch=recommit_bad, fp8_block_mismatch=fp8_bad,
                  nan_codes=int(hist[127] + hist[255]), step0_changed=mstats["step0_changed"], layer_checks=full,
                  moved_corr_L0_gate_up=corr, moved_corr_ok=corr_ok)
    ok = (recommit_bad == 0 and fp8_bad == 0 and checks["nan_codes"] == 0 and mstats["step0_changed"] == 0
          and mstats["pass"] and (not full or full["pass"]) and corr_ok)
    rec = dict(kind=kind, n=n, d=d, layers=layers, tensors=len(table), weights=total, transform=describe(kind, n),
               seeds=dict(originals=f"{ORIG_SEED} + 3 layer + j", transform=tseed, layer=f"{tseed} + 10 (layer + 1) + k",
                          mask_stream=MASK_STREAM_RULE,
                          mask_seed_commitment=MK.b2s(str(mask_seed).encode(), b"RTseed").hex()),
               mask_file=dict(path=os.path.relpath(mask_path, REPO), b2s=M["file_b2s"]),
               roots=dict(originals_top=top_o.hex(), declared_top=top_d.hex(), originals=[r.hex() for r in roots_o],
                          codes=[r.hex() for r in roots_c], scales=[r.hex() for r in roots_s]),
               merkle=MERKLE_SPEC, checks=checks, mask=mstats,
               code_hist=hist.tolist(), zero_code_share=(int(hist[0]) + int(hist[128])) / total,
               rtn_code_hist=acc["rtn"].cpu().tolist(),
               rtn_zero_code_share=(int(acc["rtn"][0]) + int(acc["rtn"][128])) / total,
               rel_rms=dict(declared=math.sqrt(sum(e[0] for e in err.values()) / sum(e[2] for e in err.values())),
                            rtn=math.sqrt(sum(e[1] for e in err.values()) / sum(e[2] for e in err.values())),
                            **{f"declared_{m}": math.sqrt(err[m][0] / err[m][2]) for m in MATS},
                            **{f"rtn_{m}": math.sqrt(err[m][1] / err[m][2]) for m in MATS}),
               save_dir=save_dir, **prov)
    rec["pass"] = ok
    log(f"checks: {json.dumps(checks)}")
    log(f"mask: moved {mstats['realised']['p_moved']:.4f} (expected given cells {mstats['expected_given_cells']['p_moved']:.4f}, "
        f"measured on Qwen3-8B {mstats['measured']['p_differs']:.4f}); fit {json.dumps(mstats['fit'])}; pass {mstats['pass']}")
    log(f"mask by magnitude: {json.dumps(mstats['by_magnitude'])}")
    log(f"zero codes {rec['zero_code_share']:.5f} (RTN {rec['rtn_zero_code_share']:.5f}); rel RMS declared "
        f"{rec['rel_rms']['declared']:.5f}, RTN {rec['rel_rms']['rtn']:.5f}")
    if save_dir:
        with clk("save"):
            man = dict(what=f"declared block-FP8 codes of the red-team reference pipeline (redteam/pipeline.py), transform {kind}",
                       complete=True, checks_pass=ok, created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), job=JOB,
                       format=dict(codes="uint8: E4M3 (torch.float8_e4m3fn) bit patterns, row-major (out, in); never 0x7F / 0xFF",
                                   scales="float32 little-endian, row-major (out / 128, in / 128), one per 128 x 128 tile",
                                   weight="e4m3(code) * scale of its tile"),
                       order="layer by layer: gate, up, down", layers=layers,
                       shapes=dict(gate=[n, d], up=[n, d], down=[d, n]), transform=describe(kind, n), table=files,
                       roots=dict(originals_top=top_o.hex(), declared_top=top_d.hex(), originals=[r.hex() for r in roots_o]),
                       merkle=MERKLE_SPEC,
                       seeds=dict(originals=dict(base=ORIG_SEED, rule="CUDA generator seed base + 3 layer + j (gate 0, up 1, "
                                                 "down 2); randn float32 * 0.02, rounded to BF16"),
                                  transform=dict(seed=tseed, rule="Q = master_rotation.haar_orthogonal(d, seed); layer l: s = "
                                                 "seed + 10 (l + 1): randperm seed s, U/V factors s + 1..4, Hadamard signs s + 5, 6"),
                                  mask=dict(seed=mask_seed, secret=True, rule=MASK_STREAM_RULE)),
                       mask_file=rec["mask_file"])
            tmp = f"{save_dir}/manifest.json.tmp"
            with open(tmp, "w") as f: json.dump(man, f, indent=1); f.flush(); os.fsync(f.fileno())
            os.replace(tmp, f"{save_dir}/manifest.json")
        log(f"saved to {save_dir} (manifest written last)")
    rec["times_s"] = {a: round(b, 3) for a, b in clk.t.items()}
    rec["times_s"]["total"] = round(time.time() - t_start, 1)
    if out:
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "a") as f: f.write(json.dumps(rec) + "\n")
        log(f"row appended to {out}")
    log(f"== {kind}: {'PASS' if ok else 'FAIL'} in {time.time() - t_start:.0f}s; times " + json.dumps(rec["times_s"]))
    return rec

# ---------------- CPU tests (small shapes) ----------------
def tests(mask_path=MASK):
    torch.set_num_threads(4)
    t0 = time.time()
    MK.selftest("cpu")
    # quantiser == fp8_block (codes and scales bit for bit), on scaled random tiles incl. a zero tile
    g = torch.Generator().manual_seed(7)
    for shp in ((256, 512), (512, 256), (1280, 384)):
        W = torch.randn(shp, generator=g, dtype=torch.float64) * torch.exp2(torch.randn(shp[0], 1, generator=g, dtype=torch.float64) * 6)
        W[:128, :128] = 0
        x, rc, s = quantise(W); c2, s2 = fp8_block(W)
        assert torch.equal(rc.view(torch.uint8), c2.view(torch.uint8)) and torch.equal(s, s2), "quantiser != fp8_block"
        assert torch.equal(rtn(x).view(torch.uint8), rc.view(torch.uint8)), "rtn != quantiser cast"
        assert not ((rc.view(torch.uint8) & 0x7F) == 0x7F).any(), "NaN code from the quantiser"
    # cells / ordinal / grid == diff_fp8's (64 position bins grouped into 8)
    argv = sys.argv; sys.argv = argv[:1]
    import diff_fp8 as DF
    sys.argv = argv
    xx = torch.randn(4096, generator=g) * torch.exp2(torch.randn(4096, generator=g) * 4)
    xx = torch.cat([xx.clamp(-448, 448), torch.tensor([0.0, -0.0, 448.0, -448.0, 1.0, 0.001953125, 2.0 ** -10])])
    c64 = DF.cells(xx)
    assert torch.equal((c64 // 64) * POS + (c64 % 64) // 8, cells(xx)), "cells vs diff_fp8"
    assert torch.equal(ordinal(rtn(xx)), DF.ordinal(DF.rtn(xx))) and torch.equal(E4M3, DF.E4M3), "ordinal / grid vs diff_fp8"
    # step_codes(): hand-checked cases (x, step, expected code)
    cases = [(0.0005, 0, 0x00), (0.0005, -1, 0x81), (0.0005, 1, 0x01), (0.0005, -3, 0x83),
             (-0.0005, 0, 0x80), (-0.0005, -1, 0x01), (-0.0005, 2, 0x82),
             (0.00195, -1, 0x00), (0.00195, -2, 0x81), (-0.00195, -1, 0x80), (-0.00195, -2, 0x01),
             (448.0, 1, 0x7E), (448.0, 3, 0x7E), (-448.0, 2, 0xFE), (440.0, 5, 0x7E), (1.0, -1, 0x37), (1.0, 1, 0x39),
             (-1.0, 1, 0xB9), (1.0, -56, 0x00), (1.0, -57, 0x81), (1.0, -237, 0xFE), (-1.0, -237, 0x7E), (0.5, 200, 0x7E)]
    xs = torch.tensor([c[0] for c in cases]); st = torch.tensor([c[1] for c in cases], dtype=torch.int32)
    got, _ = step_codes(rtn(xs), xs, st)
    want = torch.tensor([c[2] for c in cases], dtype=torch.uint8)
    assert torch.equal(got, want), f"step_codes: {[(c, hex(a)) for c, a in zip(cases, got.tolist()) if a != c[2]]}"
    # the sampler on random cells: buckets per cell and the tails against the file
    M = load_mask(mask_path)
    cell = torch.randint(0, NCELL, (4_000_000,), generator=g)
    idx, step = draw_steps(cell, M, torch.Generator().manual_seed(11))
    O = torch.bincount(cell * M["S"] + idx, minlength=NCELL * M["S"]).double().view(NCELL, -1)
    fm = fit(O, O.sum(1, keepdim=True) * M["P"], M["P"])
    assert fm["zero_prob_hits"] == 0 and abs(fm["z_wh"]) < 5, fm
    inner = (idx > 0) & (idx < M["S"] - 1)
    assert torch.equal(step[inner], (idx - M["mid"])[inner].int()) and (step[idx == 0] <= -8).all() and (step[idx == M["S"] - 1] >= 8).all()
    print(f"unit tests passed: quantiser == fp8_block, cells / ordinal == diff_fp8, step_codes {len(cases)} cases, "
          f"sampler fit {json.dumps(fm)}", flush=True)
    # per-tensor mask streams: (1) the same values under other identities -> other steps, identical share as independence
    # predicts; (2) the same identity -> the same codes
    Ws = dict(synthetic_originals(1, 25600, 256, "cpu"))
    r = declare_all(Ws, "block256", TSEED, 12345, M, details=True)[(0, "gate")]
    x, rc = r["x"], r["rtn"]; c0 = r["cell"]
    pred = ((M["Pfull"] ** 2).sum(1)[c0]); p_same = pred.mean().item(); var = (pred * (1 - pred)).sum().item()
    base = apply_mask(x, rc, M, mask_generator(12345, "block256", TSEED, 0, "gate"))
    assert torch.equal(base[0], r["codes"]), "apply_mask under the same identity != declare_tensor"
    again = apply_mask(x, rc, M, mask_generator(12345, "block256", TSEED, 0, "gate"))
    assert torch.equal(again[0], base[0]) and torch.equal(again[1]["step"], base[1]["step"]), "same identity, other mask"
    indep = {}
    for ident in [(12345, "block256", TSEED, 0, "up"), (12345, "block256", TSEED, 1, "gate"), (12345, "kron", TSEED, 0, "gate"),
                  (12345, "block256", TSEED + 1, 0, "gate"), (54321, "block256", TSEED, 0, "gate")]:
        o = apply_mask(x, rc, M, mask_generator(*ident))
        same = (o[1]["step"] == base[1]["step"]).double().sum().item()
        z = (same - p_same * x.numel()) / math.sqrt(var)
        indep["|".join(map(str, ident[1:])) + f"|mask{ident[0]}"] = dict(identical_share=same / x.numel(), predicted=p_same, z=z)
        assert abs(z) < 5 and not torch.equal(o[0], base[0]), (ident, z)
    seeds = {mask_stream_seed(*i) for i in [(1, k, t, l, m) for k in TYPES for t in (1, 2) for l in range(4) for m in MATS]}
    assert len(seeds) == len(TYPES) * 2 * 4 * 3, "stream seeds collide"
    print(f"mask streams: same identity reproduces exactly; other identities independent: {json.dumps(indep)}", flush=True)
    # the moved-flag correlation of gate and up (independent streams) on the small model
    rs = declare_all(Ws, "block256", TSEED, 12345, M, details=True)
    print(f"moved-flag correlation L0 gate vs up (n 25600, d 256): {json.dumps(moved_corr(rs[(0, 'gate')], rs[(0, 'up')], M))}", flush=True)
    del Ws, r, rs, base, again
    # every type end to end: the small CPU shape, then n = 25600, d = 256, 2 layers (orthogonality explicit at the small
    # shape; from factors and inverses at n = 25600); the API reproduces the run's roots
    sd = os.environ.get("RT_TEST_SAVE", "")
    for kind in TYPES:
        for (n, d, layers, explicit) in [(*SMALL[kind], 2, True), (25600, 256, 2, False)]:
            rr = run(kind, n=n, d=d, layers=layers, device="cpu", mask_path=mask_path, mask_seed=12345, out=None,
                     explicit=explicit, save_dir=f"{sd}/{kind}" if sd and kind == "block256" and n == 25600 else None,
                     log=lambda s: None)
            assert rr["pass"], (kind, n, json.dumps(rr["checks"]), json.dumps(rr["mask"]["fit"]))
            api = declare_all(synthetic_originals(layers, n, d, "cpu"), kind, TSEED, 12345, M)
            roots = [commit(api[(l, m)]["codes"]).hex() for l in range(layers) for m in MATS]
            assert roots == rr["roots"]["codes"], f"{kind}: declare_all != run"
            lc = rr["checks"]["layer_checks"]
            print(f"TEST {kind} n {n} d {d}: pass; out vs rotated original {lc['out_vs_rotated_original']['max']:.1e}, "
                  f"orth U {lc.get('U_orth_max', lc['U_factor_orth_max']):.1e} V {lc.get('V_orth_max', lc['V_factor_orth_max']):.1e}, "
                  f"inverse {max(lc['U_inverse_max'], lc['V_inverse_max']):.1e}; moved {rr['mask']['realised']['p_moved']:.4f} "
                  f"(expected {rr['mask']['expected_given_cells']['p_moved']:.4f}); fit z {rr['mask']['fit']['main']['z_wh']:.2f} / "
                  f"{rr['mask']['fit']['tail']['z_wh']:.2f}; moved corr residual {rr['checks']['moved_corr_L0_gate_up']['residual']:.2e}; "
                  f"zero codes {rr['zero_code_share']:.4f}; rel RMS {rr['rel_rms']['declared']:.4f} (RTN {rr['rel_rms']['rtn']:.4f}); "
                  f"{rr['times_s']['total']:.0f}s", flush=True)
        if sd and kind == "block256":
            man = json.load(open(f"{sd}/{kind}/manifest.json"))
            for e_ in man["table"]:
                assert MK.root_py(open(f"{sd}/{kind}/{e_['codes']}", "rb").read()) == bytes.fromhex(e_["codes_root"])
                raw = open(f"{sd}/{kind}/{e_['scales']}", "rb").read()
                assert MK.root_py(raw + bytes(-len(raw) % MK.UNIT)) == bytes.fromhex(e_["scales_root"])
            print(f"TEST save: {len(man['table'])} saved tensors re-hashed with hashlib match the manifest", flush=True)
    print(f"all tests passed in {time.time() - t0:.0f}s", flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["test", "run"])
    ap.add_argument("kind", nargs="?")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--tseed", type=int, default=TSEED)
    ap.add_argument("--layers", type=int, default=LAYERS)
    ap.add_argument("--mask", default=MASK)
    a = ap.parse_args()
    if a.cmd == "test":
        tests(a.mask)
    else:
        assert a.kind in TYPES, a.kind
        ms = os.environ.get("RT_MASK_SEED")
        assert ms, "set RT_MASK_SEED (the mask seed; see README.md)"
        print(f"provenance {json.dumps(provenance())}", flush=True)
        run(a.kind, layers=a.layers, tseed=a.tseed, mask_seed=int(ms), mask_path=a.mask,
            save_dir=declared_dir(a.kind) if a.save else None,
            out=OUT if a.layers == LAYERS else None)          # a partial run (smoke test) is logged, not recorded

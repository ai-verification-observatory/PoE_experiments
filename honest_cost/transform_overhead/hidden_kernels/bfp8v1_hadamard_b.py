# bfp8v1_hadamard_b (protocol v1, 2026-12-07): copy of bfp8_hadamard_b (variant tc, cluster kernels only) with
# the random sign stages of the randomised Hadamard and protocol v1, decode only (M <= 64; the persistent kernel is not
# compiled). U_gate = H D_g, U_up = H D_u, V = D_V H with H the module's public Hadamard matrix (8B: H24 (x) H2 (x) H16
# (x) H16, 32B: H100 (x) H16 (x) H16, as bfp8_hadamard_b). Variants:
#   v0: d_g = d_u = D_U (seed 9101), D_V (seed 9103)      -- the randomised Hadamard of protocol v0 (one U for gate, up)
#   v1: d_g = D_gate (9101), d_u = D_up (9102), D_V (9103) -- protocol v1
# The kernel flips the sign of each phase-2 gate value by d_g and of each up value by d_u * d_V (bfp8v1_hadamard_b_kernel.cu
# header); the bits are in a per-(m-tile, lane) table built by sign_table() from the fragment layout of phase 2.
# Option "@cs=K" (K in 2, 4, 8, 16) forces a cluster size at every M (bring-up of every compiled cluster kernel).
# Everything else (factors, fragment table, cluster kernels, configs) is bfp8_hadamard_b's. Original header follows.
# bfp8_hadamard_b: block-scaled FP8 port (README.md, 2026-11-04) of hadamard_b (variant tc, ex2 SiLU, tag ex2final).
# U = V = a normalised Hadamard matrix (Kronecker product of Hadamard factors), one fused CUDA C++ kernel
# (bfp8_hadamard_b_kernel.cu, built with load_inline): un-rotate gate and up, SiLU * up, rotate h, then the 1 x 128 block
# quantisation of README.md (per token and per group of 128 channels: warp amax, s = max(amax, 1e-10) / 448,
# q = fp8(clamp(y / s)), scales written token-major at hs[g * ld + t]).
#   8B : n = 12288 = 24 * 512, U = H24 (x) H2 (x) H16 (x) H16 with H24 = H12 (x) H2, H12 = C.paley1(11)
#        (= H12 (x) H1024). The kernel applies exactly these factors: H24 and both H16 as dense tensor-core steps
#        (mma.sync m16n8k16 BF16, FP32 accumulate), H2 as an exact FP32 butterfly (c = 24 + 2 + 16 + 16 = 58).
#   32B: n = 25600 = 100 * 256, U = H100 (x) H16 (x) H16, H100 a Paley II Hadamard matrix (q = 49, built here).
#        The kernel applies H100 through its exact Paley II structure H100 = C50 (x) A2 + I50 (x) B2 (C50 the 50 x 50
#        symmetric conference matrix): a 50 x 50 tensor-core GEMM shared by both halves of each pair, an exact 2 x 2
#        term, and A2 (= H2) folded into the per-slab Sylvester step as a bf16x2 butterfly; H16 (x) H16 as two dense
#        tensor-core steps. Declared [H100, H16, H16] (c = 132), above the ~50 + 2 + 2 + 16 + 16 multiply-adds issued.
# All factors are stored exactly (entries 0 / +-1 in BF16; the 1 / sqrt(n) normalisation is applied in FP32).
# Intermediates between tensor-core steps are BF16, accumulation FP32. SiLU in FP32: ex2.approx + rcp.approx.
# Execution (see bfp8_hadamard_b_kernel.cu):
#   large M: persistent kernel, one CTA per SM slot, double-buffered TMA prefetch of the next token;
#   small M: thread-block clusters of 2..16 CTAs per token exchanging data through distributed shared memory.
# Variants: "tc" (the default dispatch by M). Variant strings may carry options "@key=value" (each distinct string is its
# own variant for the bring-up; nothing is configured through environment variables):
#   @cs=K   force cluster size K in {2, 4, 8, 16} (or 0 = persistent kernel) for every M: used to bring up every
#           compiled cluster kernel at all bring-up sizes, so that the kernels the default dispatch picks at timed M
#           that the bring-up sizes do not hit (8B cs 8 at M = 16, 32B cs 4 at M = 16) have run through run() first.
#   @cfg8=..., @cfg32=...   kernel configs (NW,MINB,P1B,P2B,P3B,WG,NBUF[,TG]) of the persistent kernels (a new build);
#           "_" may be used instead of "," (e.g. tc@cfg8=8_2_2_2_3_0_2), since the benches split --variants at commas
#   @thr8=a/b/.., @thr32=..  the cluster sizes the dispatch tries, largest first (M * cs <= 132 picks the first)
#   @sth=1  scale stores with an L2 evict_last hint (-DHB_STH=1, a new build)
#   @red=1  output-stage reduction by shuffles (-DHB_RED=1, a new build) with the A16 rows of the fragment table permuted
#           (frag_table(perm=True)): each lane holds 2 groups spread over 16 lanes instead of 4 groups over 32 lanes
#   @cp3b=K cluster kernels: K in {1, 2} slabs per phase-3 unit (-DHB_CP3B=K; 2 overlaps two slabs' output stages)
#   @ovl=1  persistent kernel: no CTA barrier after phase 3 (-DHB_OVL=1); each warp goes on to the next token's phase 1
#           when its own phase-3 slabs are done; the last warp to finish phase 3 (shared counter) issues the gate-half
#           refill. Not combinable with @sst=1.
#   @sst=1  persistent kernel: chunks of consecutive tokens per CTA (8B: 8, 32B: 4, shared-memory limit at 2 CTAs / SM)
#           with the chunk's scales staged in shared memory and flushed as 16-byte stores of 4 consecutive tokens
#           (-DHB_SST8=8 -DHB_SST32=4, a new build); the host picks the chunked mapping only where it does not lengthen
#           the longest CTA (M >= ~2048), else the v7 mapping with direct scale stores
import hashlib, math, os
import torch
from hidden_kernels import common as C
from hidden_kernels import common_bfp8 as B

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.join(HERE, "build", "bfp8v1_hadamard_b")
SRC = "bfp8v1_hadamard_b_kernel.cu"
VARIANTS = ["v0", "v1"]
MMAX = 64                                      # decode only: cluster kernels (M * 2 <= 132 for every model)
SEEDS = {"v0": (9101, 9101, 9103), "v1": (9101, 9102, 9103)}   # (d_g, d_u, D_V)
PROTOCOL = {"v0": "v0", "v1": "v1"}
# configs (NW, MINB, P1B, P2B, P3B, WG, NBUF[, TG]) of the persistent kernels for 8B and 32B: hadamard_b's v7, but 8B P3B 3
CFG8, CFG32 = "8,2,2,2,3,0,2", "8,2,2,1,2,1,1,1"   # 8B P3B = 3 (r5: phase-3 units of 3 slabs, -4 us at 8192)
THR8, THR32 = (16, 8, 4, 2), (16, 4, 2)      # hadamard_b's dispatch (32B skips cs 8)
CP3B = 1                                      # cluster kernels: slabs per phase-3 unit (HB_CP3B)
OVL = 0                                       # persistent kernel: no barrier after phase 3 (HB_OVL)
XFLAGS = ["-DHB_BFLY16=2"]                    # bf16x2 butterflies on 32B only (v7 default)
_EXT = {}

def _defs(prefix, cfg):
    names = ("NW", "MINB", "P1B", "P2B", "P3B", "WG", "NBUF", "TG")
    return [f"-D{prefix}_{k}={v}" for k, v in zip(names, cfg.split(","))]

def _flags(cfg8, cfg32, sth=0, red=0, sst=0, cp3b=1, ovl=0):
    return (["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DHB_DEBUG=0"] + XFLAGS
            + _defs("HB8", cfg8) + _defs("HB32", cfg32) + ([f"-DHB_STH={sth}"] if sth else [])
            + ([f"-DHB_RED={red}"] if red else []) + (["-DHB_SST8=8", "-DHB_SST32=4"] if sst else [])
            + ([f"-DHB_CP3B={cp3b}"] if cp3b != 1 else []) + ([f"-DHB_OVL={ovl}"] if ovl else []))

def build(cfg8, cfg32, sth=0, red=0, sst=0, cp3b=1, ovl=0, verbose=False):
    # compile (or load the cached build of) the extension for these configs; no CUDA call (usable offline, e.g. for the
    # SASS check: CUDA_VISIBLE_DEVICES= python -m tools.bfp8_hadamard_b_sass)
    with open(os.path.join(HERE, SRC)) as f: src = f.read()
    flags = _flags(cfg8, cfg32, sth, red, sst, cp3b, ovl)
    tag = hashlib.md5((src + "|" + " ".join(flags)).encode()).hexdigest()[:10]
    if tag not in _EXT:
        from torch.utils.cpp_extension import load_inline
        cpp = ("void hb_init();\nint64_t hb_err(bool reset);\n"
               "void hb_launch(torch::Tensor gu, torch::Tensor h8, torch::Tensor hs, torch::Tensor tab, torch::Tensor sgn, "
               "int64_t model, int64_t cs);\n")
        bdir = os.path.join(BUILD, tag); os.makedirs(bdir, exist_ok=True)
        ext = load_inline(name=f"bfp8v1_hb_ext_{tag}", cpp_sources=cpp, cuda_sources=src,
                          functions=["hb_init", "hb_launch", "hb_err"], build_directory=bdir, verbose=verbose,
                          extra_cuda_cflags=flags + (["-Xptxas=-v"] if verbose else []))
        _EXT[tag] = (ext, bdir, False)
    return tag

def _ext(cfg8, cfg32, sth=0, red=0, sst=0, cp3b=1, ovl=0):
    tag = build(cfg8, cfg32, sth, red, sst, cp3b, ovl)
    ext, bdir, inited = _EXT[tag]
    if not inited:
        ext.hb_init()                        # cudaFuncSetAttribute + occupancy / cluster co-residency checks (host)
        _EXT[tag] = (ext, bdir, True)
    return ext

# ---------------- Hadamard constructions ----------------
def paley2_c50():
    # symmetric conference matrix of order 50 (Paley, q = 49): C = [[0, 1^T], [1, Q]], Q[x, y] = chi(x - y) over GF(49)
    els = [(a, b) for a in range(7) for b in range(7)]                  # a + b i, i^2 = -1 (x^2 + 1 irreducible mod 7)
    sq = {((a * a - b * b) % 7, (2 * a * b) % 7) for a, b in els if (a, b) != (0, 0)}
    chi = lambda x: 0 if x == (0, 0) else (1 if x in sq else -1)
    Q = torch.tensor([[chi(((x[0] - y[0]) % 7, (x[1] - y[1]) % 7)) for y in els] for x in els], dtype=torch.float64)
    Cm = torch.zeros(50, 50, dtype=torch.float64); Cm[0, 1:] = 1; Cm[1:, 0] = 1; Cm[1:, 1:] = Q
    if not torch.equal(Cm @ Cm.T, 49 * torch.eye(50, dtype=torch.float64)): raise RuntimeError("C50 is not a conference matrix")
    return Cm

def hadamard100(Cm):
    # Paley II: H100 = C50 (x) A2 + I50 (x) B2 (entries +-1), normalised
    A2 = torch.tensor([[1., 1.], [1., -1.]], dtype=torch.float64); B2 = torch.tensor([[1., -1.], [-1., -1.]], dtype=torch.float64)
    H = torch.kron(Cm, A2) + torch.kron(torch.eye(50, dtype=torch.float64), B2)
    if not torch.equal(H @ H.T, 100 * torch.eye(100, dtype=torch.float64)): raise RuntimeError("H100 is not Hadamard")
    return H / 10

def sylv_pm(m):
    # unnormalised Sylvester Hadamard (entries +-1), float64 on the CPU
    return (C.sylvester(m).cpu() * math.sqrt(m)).round()

# ---------------- tensor-core fragment table (unchanged from hadamard_b) ----------------
def _bits(v):
    b = torch.tensor([float(v)], dtype=torch.float32).to(torch.bfloat16).view(torch.int16).item() & 0xFFFF
    if float(torch.tensor([b], dtype=torch.int32).to(torch.int16).view(torch.bfloat16).float()) != float(v):
        raise RuntimeError("factor entry not exact in BF16")
    return b

def _pair(lo, hi): return _bits(lo) | (_bits(hi) << 16)

def _afrag(A, g, t):   # m16n8k16 A operand (A[m][k], 16 x 16): a0..a3
    return [_pair(A[g][2 * t], A[g][2 * t + 1]), _pair(A[g + 8][2 * t], A[g + 8][2 * t + 1]),
            _pair(A[g][2 * t + 8], A[g][2 * t + 9]), _pair(A[g + 8][2 * t + 8], A[g + 8][2 * t + 9])]

def _bfrag(B_, g, t):  # m16n8k16 B operand (B[k][n], 16 x 8): b0, b1
    return [_pair(B_[2 * t][g], B_[2 * t + 1][g]), _pair(B_[2 * t + 8][g], B_[2 * t + 9][g])]

def a16_row(mm, perm):
    # phase-3 H16-on-p_hi output p_hi' held in accumulator row mm = g + 8 hf: identity, or (perm, HB_RED = 1)
    # 8 (g >> 2) + 4 hf + (g & 3), so that the 4 groups of 128 channels of a slab sit in 16-lane halves of the warp
    if not perm: return mm
    g, hf = mm & 7, mm >> 3
    return 8 * (g >> 2) + 4 * hf + (g & 3)

def frag_table(mix, KS, NT, perm=False):
    # per lane: [A1 (4) | B16 (2 x 2) | A16 (4) | B4 (2 x 2) | Bm (KS x NT x 2)] as uint32 bit patterns
    H16 = sylv_pm(16).tolist()
    if sorted(a16_row(mm, perm) for mm in range(16)) != list(range(16)): raise RuntimeError("A16 row map")
    cmap = lambda k: 4 * ((k >> 1) & 3) + (k & 1) + 2 * (k >> 3)       # k slot -> column c of the slab (LDS.64 layout)
    A1 = [[H16[cmap(k)][mm] for k in range(16)] for mm in range(16)]   # phase 1, H16 on c: A[m = c'][k = slot]
    B16 = [[[H16[k][8 * nt + n] for n in range(8)] for k in range(16)] for nt in range(2)]   # phase 1, H16 on p_hi
    A16 = [[H16[k][a16_row(mm, perm)] for k in range(16)] for mm in range(16)]   # phase 3, H16 on p_hi: A[m][k = p_hi]
    B4 = [[[H16[c][4 * (j >> 1) + 2 * nn + (j & 1)] for j in range(8)] for c in range(16)] for nn in range(2)]
    Mp = torch.zeros(16 * KS, 8 * NT, dtype=torch.float64); Mp[:mix.shape[0], :mix.shape[1]] = mix
    rows = []
    for lane in range(32):
        g, t = lane >> 2, lane & 3
        r = _afrag(A1, g, t)
        for nt in range(2): r += _bfrag(B16[nt], g, t)
        r += _afrag(A16, g, t)
        for nn in range(2): r += _bfrag(B4[nn], g, t)
        for ks in range(KS):
            for nt in range(NT): r += _bfrag(Mp[16 * ks:16 * ks + 16, 8 * nt:8 * nt + 8].tolist(), g, t)
        rows.append(r)
    nreg = 16 + 2 * KS * NT
    nregp = nreg if (nreg // 4) % 2 == 1 else nreg + 4            # odd number of 16-byte chunks per lane row
    rows = [r + [0] * (nregp - nreg) for r in rows]
    tab = torch.tensor(rows, dtype=torch.int64).reshape(-1)
    # wgmma B operand image of the padded mixing matrix (B[k = slab][n = out slab]), K-major, no swizzle: core matrix
    # (n block nb, k block kb) of 8 n-rows x 8 k-values at byte offset kb * (NT * 128) + nb * 128 (N-adjacent contiguous)
    img = []
    for kb in range(2 * KS):
        for nb in range(NT):
            for r in range(8):
                for c in range(0, 8, 2):
                    img.append(_pair(Mp[8 * kb + c][8 * nb + r], Mp[8 * kb + c + 1][8 * nb + r]))
    tab = torch.cat([tab, torch.tensor(img, dtype=torch.int64)])
    tab = torch.where(tab >= 2 ** 31, tab - 2 ** 32, tab).to(torch.int32)
    if tab.numel() != 32 * nregp + NT * 2 * KS * 32: raise RuntimeError("fragment table size")
    return tab.contiguous()

def cluster_size(M, thr):
    # CTAs per token: spread small batches over the 132 SMs (thread-block clusters, DSMEM exchange);
    # 0 = persistent kernel (one CTA per SM slot, double-buffered TMA prefetch) for large batches.
    for cs in thr:
        if M * cs <= 132: return cs
    return 0

# ---------------- variants ----------------
def parse_variant(variant):
    parts = variant.split("@")
    if parts[0] not in VARIANTS: raise ValueError(f"bfp8v1_hadamard_b: unknown variant {variant}")
    cs = None
    for p in parts[1:]:
        k, _, v = p.partition("=")
        if k != "cs" or cs is not None or v not in ("2", "4", "8", "16"):
            raise ValueError(f"bfp8v1_hadamard_b: bad variant option {p!r} in {variant} (only @cs=2|4|8|16)")
        cs = int(v)
    return dict(proto=parts[0], cs=cs)

# ---------------- signs ----------------
def channel_map(key):
    # [32 m-tiles][32 lanes][NT][4] -> channel index (or -1 for padding slabs) of phase-2 accumulator element (nt, e):
    # out slab q' = 8 nt + 2 (lane & 3) + (e & 1), half a = e >> 1 (rows 8..15 of the m16 tile), p_hi = mt >> 1,
    # column c' = 8 (mt & 1) + (lane >> 2); channel = q' 512 + a 256 + p_hi 16 + c' (the torch.kron order of the
    # module's U = [H_odd, (H2,) H16, H16]: slab q', then a, p_hi, c')
    NSLAB, NT = (24, 3) if key == "8B" else (50, 7)
    mt = torch.arange(32)[:, None, None, None]; lane = torch.arange(32)[None, :, None, None]
    nt = torch.arange(NT)[None, None, :, None]; e = torch.arange(4)[None, None, None, :]
    q = 8 * nt + 2 * (lane & 3) + (e & 1)
    ch = q * 512 + (e >> 1) * 256 + (mt >> 1) * 16 + 8 * (mt & 1) + (lane >> 2)
    return torch.where(q < NSLAB, ch, torch.full_like(ch, -1))

def sign_table(key, dg, su):
    # int32 [32][32][2]: per (m-tile, lane) the gate word (bit 4 nt + e set where dg < 0) and the up word (su < 0)
    cm = channel_map(key); NT = cm.shape[2]
    valid = cm >= 0; idx = cm.clamp(min=0)
    bits = lambda d: ((d.cpu()[idx] < 0) & valid).to(torch.int64)
    w = torch.arange(NT * 4).reshape(1, 1, NT, 4)
    words = [(bits(d) << w).sum((2, 3)) for d in (dg, su)]          # < 2^28
    t = torch.stack(words, -1)
    if int(t.max()) >= 2 ** 31: raise RuntimeError("sign word overflow")
    # every channel appears exactly once over the table (a permutation of [0, n))
    n = C.MODELS[key]["n"]
    if not torch.equal(cm[valid].sort().values, torch.arange(n)): raise RuntimeError("channel map is not a permutation")
    return t.to(torch.int32).contiguous()

# ---------------- module interface ----------------
def setup(key, variant):
    from hidden_kernels import v1_reference as R
    o = parse_variant(variant)
    if key == "8B":
        H24 = torch.kron(C.paley1(11).cpu(), C.sylvester(2).cpu())               # normalised H12 (x) H2
        U = ("kron", [H24.to(C.DEV).contiguous(), C.sylvester(2), C.sylvester(16), C.sylvester(16)])
        mix, KS, NT, model, thr = (H24 * math.sqrt(24)).round(), 2, 3, 0, THR8
    elif key == "32B":
        Cm = paley2_c50()
        U = ("kron", [hadamard100(Cm).to(C.DEV).contiguous(), C.sylvester(16), C.sylvester(16)])
        mix, KS, NT, model, thr = Cm, 4, 7, 1, THR32
    else:
        raise ValueError(key)
    n = C.MODELS[key]["n"]
    sg, su_, sv = SEEDS[o["proto"]]
    dg, du, dv = R.signs(n, sg), R.signs(n, su_), R.signs(n, sv)
    ext = _ext(CFG8, CFG32)
    return dict(U=U, V=U, per_token=True, ext=ext, model=model, n=n, thr=thr, cs=o["cs"],
                tab=frag_table(mix, KS, NT).to(C.DEV), sgn=sign_table(key, dg, du * dv).to(C.DEV),
                Ug=[("spec", U), ("sign", dg)], Uu=[("spec", U), ("sign", du)], Vs=[("sign", dv), ("spec", U)],
                protocol=PROTOCOL[o["proto"]], signs=True, mmax=MMAX)

def reference(st, gu):
    from hidden_kernels import v1_reference as R
    return R.reference(gu, st)

def _check(st, gu, h8, hs):
    # host-side argument checks (also repeated in C++ before every launch): never launch on inputs the kernels do not handle
    n = st["n"]
    if not (gu.is_cuda and gu.dtype == torch.bfloat16 and gu.dim() == 2 and gu.is_contiguous() and gu.shape[1] == 2 * n
            and 1 <= gu.shape[0] <= MMAX):
        raise ValueError(f"bfp8v1_hadamard_b: gu must be a contiguous CUDA bf16 [1 <= M <= {MMAX}, {2 * n}] tensor (decode only)")
    M = gu.shape[0]
    if not (h8.is_cuda and h8.dtype == C.F8 and h8.dim() == 2 and h8.is_contiguous() and tuple(h8.shape) == (M, n)):
        raise ValueError(f"bfp8v1_hadamard_b: h8 must be a contiguous CUDA float8_e4m3fn [M, {n}] tensor")
    if gu.data_ptr() % 16 or h8.data_ptr() % 16:
        raise ValueError("bfp8v1_hadamard_b: gu and h8 must be 16-byte aligned")
    ng = n // B.GROUP
    if not (hs.is_cuda and hs.dtype == torch.float32 and hs.dim() == 2 and tuple(hs.shape) == (M, ng)
            and hs.stride(0) == 1 and M <= hs.stride(1) < (1 << 31) and hs.data_ptr() % 4 == 0):
        raise ValueError("bfp8v1_hadamard_b: hs must be a CUDA float32 (M, n/128) tensor with strides (1, ld >= M)")
    ext = (ng - 1) * hs.stride(1) + M
    if ng * hs.stride(1) >= (1 << 31):
        raise ValueError("bfp8v1_hadamard_b: (n/128) * ld must be < 2^31 (32-bit scale indices)")
    if hs.storage_offset() + ext > hs.untyped_storage().nbytes() // 4:
        raise ValueError("bfp8v1_hadamard_b: hs storage too small")
    sg = st["sgn"]
    if not (sg.is_cuda and sg.dtype == torch.int32 and sg.is_contiguous() and sg.numel() == 2048 and sg.data_ptr() % 8 == 0):
        raise ValueError("bfp8v1_hadamard_b: sign table")
    if not (gu.device == h8.device == hs.device == st["tab"].device == sg.device):
        raise ValueError("bfp8v1_hadamard_b: all tensors must be on the same device")

def run(st, gu, h8, hs):
    _check(st, gu, h8, hs)
    cs = st["cs"] if st["cs"] is not None else cluster_size(gu.shape[0], st["thr"])
    if cs not in (2, 4, 8, 16): raise ValueError(f"bfp8v1_hadamard_b: no cluster kernel for M = {gu.shape[0]}")
    st["ext"].hb_launch(gu, h8, hs, st["tab"], st["sgn"], st["model"], cs)

def error_flag(st):
    # a bounded mbarrier wait timed out (the kernel then carried on and its output is invalid); synchronous read
    return st["ext"].hb_err(False) != 0

def build_objects():
    # offline (v1_sass): the compiled object of the build setup() loads
    tag = build(CFG8, CFG32)
    return [os.path.join(_EXT[tag][1], "cuda.cuda.o")]

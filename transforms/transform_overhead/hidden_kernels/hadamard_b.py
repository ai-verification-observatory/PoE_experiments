# hadamard_b: U = V = a normalised Hadamard matrix (Kronecker product of Hadamard factors), one fused CUDA C++ kernel
# (hadamard_b_kernel.cu, built with load_inline): un-rotate gate and up, SiLU * up, rotate h, FP8 out.
#   8B : n = 12288 = 24 * 512, U = H24 (x) H2 (x) H16 (x) H16 with H24 = H12 (x) H2, H12 = C.paley1(11)
#        (= H12 (x) H1024). The kernel applies exactly these factors: H24 and both H16 as dense tensor-core steps
#        (mma.sync m16n8k16 BF16, FP32 accumulate), H2 as an exact FP32 butterfly (c = 24 + 2 + 16 + 16 = 58).
#   32B: n = 25600 = 100 * 256, U = H100 (x) H16 (x) H16, H100 a Paley II Hadamard matrix (q = 49, built here).
#        The kernel applies H100 through its exact Paley II structure H100 = C50 (x) A2 + I50 (x) B2 (C50 the 50 x 50
#        symmetric conference matrix): a 50 x 50 tensor-core GEMM shared by both halves of each pair, an exact 2 x 2
#        term, and A2 (= H2) folded into the per-slab Sylvester step as an FP32 butterfly; H16 (x) H16 as two dense
#        tensor-core steps. Declared [H100, H16, H16] (c = 132), above the ~50 + 2 + 2 + 16 + 16 multiply-adds issued.
# All factors are stored exactly (entries 0 / +-1 in BF16; the 1 / sqrt(n) normalisation is applied in FP32).
# Intermediates between tensor-core steps are BF16, accumulation FP32. Execution (see hadamard_b_kernel.cu):
#   large M: persistent kernel, one CTA per SM slot, double-buffered TMA prefetch of the next token;
#   small M: thread-block clusters of 2..16 CTAs per token exchanging data through distributed shared memory.
# Known sanitizer finding: the cluster kernels' DSMEM bulk copies include the issuing CTA itself; the hardware executes
# them correctly, but compute-sanitizer memcheck rejects them ("not located in remote CTA"). Fixed in bfp8_hadamard_b.py
# (own chunks copied through plain shared memory); this module is kept as measured (README.md).
import math, os
import torch
from hidden_kernels import common as C

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.join(HERE, "build", "hadamard_b")
VARIANTS = ["tc"]
# kernel configs: (warps per CTA, min CTAs per SM, phase-1 / phase-2 / phase-3 batch) for 8B and 32B
CFG = {"tc": ("8,2,2,2,2,0,2", "8,2,2,1,2,1,1,1")}
SILU = 0           # 0 (default since 23:40, FP32-accurate rule): SiLU with ex2.approx + rcp.approx (__expf /
                   # __fdividef); 1: with tanh.approx (scale folded into the output scale; HB_SILU=1, not allowed
                   # for final results). HB_SILU2 (bf16x2 tanh) only acts with HB_SILU=1.
K8T = 0            # 1: last k-step of the mixing GEMM as m16n8k8 (K padding 50 -> 56 / 24 -> 24 instead of 64 / 32)
XFLAGS = "-DHB_WGSPLIT=1 -DHB_SILU2=0"   # further -D switches of hadamard_b_kernel.cu (see there), part of the build key
SRC = "hadamard_b_kernel.cu"    # kernel source (HB_SRC overrides; hadamard_b_kernel_v6t.cu = v6 + WGSPLIT, tested 22:07)
_EXT = {}

def _defs(prefix, cfg):
    names = ("NW", "MINB", "P1B", "P2B", "P3B", "WG", "NBUF", "TG")
    return [f"-D{prefix}_{k}={v}" for k, v in zip(names, cfg.split(","))]

def _ext(cfg8, cfg32):
    silu = os.environ.get("HB_SILU", str(SILU))
    xflags = os.environ.get("HB_XFLAGS", XFLAGS).split()
    # HB_SRC: the kernel source file (default hadamard_b_kernel.cu); its content is part of the build key, so jobs that
    # run different source versions never share a build directory
    srcf = os.environ.get("HB_SRC", SRC)
    with open(os.path.join(HERE, srcf)) as f: src = f.read()
    import hashlib
    shash = hashlib.md5(src.encode()).hexdigest()[:8]
    key = (cfg8, cfg32, os.environ.get("HB_K8T", str(K8T)), os.environ.get("HB_DEBUG", "0"), silu, tuple(xflags), shash)
    if key not in _EXT:
        from torch.utils.cpp_extension import load_inline
        cpp = ("void hb_init();\nint64_t hb_err(bool reset);\n"
               "void hb_launch(torch::Tensor gu, torch::Tensor h8, torch::Tensor s, torch::Tensor tab, int64_t model, "
               "int64_t cs, torch::Tensor dbg, int64_t stop);\n")
        tag = hashlib.md5((f"{cfg8}|{cfg32}|{os.environ.get('HB_K8T', K8T)}|{os.environ.get('HB_DEBUG', '0')}"
                           + (f"|silu{silu}" if silu != "0" else "") + "".join(f"|{x}" for x in xflags) + f"|src{shash}").encode()).hexdigest()[:8]
        verbose = bool(os.environ.get("HB_VERBOSE"))
        bdir = os.path.join(BUILD, tag); os.makedirs(bdir, exist_ok=True)
        ext = load_inline(name=f"hadamard_b_ext_{tag}", cpp_sources=cpp, cuda_sources=src,
                          functions=["hb_init", "hb_launch", "hb_err"], build_directory=bdir, verbose=verbose,
                          extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a",
                                             f"-DHB_K8T={int(os.environ.get('HB_K8T', K8T))}",
                                             f"-DHB_DEBUG={int(os.environ.get('HB_DEBUG', '0'))}", f"-DHB_SILU={int(silu)}"] + xflags + _defs("HB8", cfg8)
                                            + _defs("HB32", cfg32) + (["-Xptxas=-v"] if verbose else []))
        ext.hb_init()
        _EXT[key] = ext
    return _EXT[key]

# ---------------- Hadamard constructions ----------------
def paley2_c50():
    # symmetric conference matrix of order 50 (Paley, q = 49): C = [[0, 1^T], [1, Q]], Q[x, y] = chi(x - y) over GF(49)
    els = [(a, b) for a in range(7) for b in range(7)]                  # a + b i, i^2 = -1 (x^2 + 1 irreducible mod 7)
    sq = {((a * a - b * b) % 7, (2 * a * b) % 7) for a, b in els if (a, b) != (0, 0)}
    chi = lambda x: 0 if x == (0, 0) else (1 if x in sq else -1)
    Q = torch.tensor([[chi(((x[0] - y[0]) % 7, (x[1] - y[1]) % 7)) for y in els] for x in els], dtype=torch.float64)
    Cm = torch.zeros(50, 50, dtype=torch.float64); Cm[0, 1:] = 1; Cm[1:, 0] = 1; Cm[1:, 1:] = Q
    assert torch.equal(Cm @ Cm.T, 49 * torch.eye(50, dtype=torch.float64))
    return Cm

def hadamard100(Cm):
    # Paley II: H100 = C50 (x) A2 + I50 (x) B2 (entries +-1), normalised
    A2 = torch.tensor([[1., 1.], [1., -1.]], dtype=torch.float64); B2 = torch.tensor([[1., -1.], [-1., -1.]], dtype=torch.float64)
    H = torch.kron(Cm, A2) + torch.kron(torch.eye(50, dtype=torch.float64), B2)
    assert torch.equal(H @ H.T, 100 * torch.eye(100, dtype=torch.float64))
    return H / 10

def sylv_pm(m):
    # unnormalised Sylvester Hadamard (entries +-1), float64 on the CPU
    return (C.sylvester(m).cpu() * math.sqrt(m)).round()

# ---------------- tensor-core fragment table ----------------
def _bits(v):
    b = torch.tensor([float(v)], dtype=torch.float32).to(torch.bfloat16).view(torch.int16).item() & 0xFFFF
    assert float(torch.tensor([b], dtype=torch.int32).to(torch.int16).view(torch.bfloat16).float()) == float(v)
    return b

def _pair(lo, hi): return _bits(lo) | (_bits(hi) << 16)

def _afrag(A, g, t):   # m16n8k16 A operand (A[m][k], 16 x 16): a0..a3
    return [_pair(A[g][2 * t], A[g][2 * t + 1]), _pair(A[g + 8][2 * t], A[g + 8][2 * t + 1]),
            _pair(A[g][2 * t + 8], A[g][2 * t + 9]), _pair(A[g + 8][2 * t + 8], A[g + 8][2 * t + 9])]

def _bfrag(B, g, t):   # m16n8k16 B operand (B[k][n], 16 x 8): b0, b1
    return [_pair(B[2 * t][g], B[2 * t + 1][g]), _pair(B[2 * t + 8][g], B[2 * t + 9][g])]

def frag_table(mix, KS, NT):
    # per lane: [A1 (4) | B16 (2 x 2) | A16 (4) | B4 (2 x 2) | Bm (KS x NT x 2)] as uint32 bit patterns
    H16 = sylv_pm(16).tolist()
    cmap = lambda k: 4 * ((k >> 1) & 3) + (k & 1) + 2 * (k >> 3)       # k slot -> column c of the slab (LDS.64 layout)
    A1 = [[H16[cmap(k)][mm] for k in range(16)] for mm in range(16)]   # phase 1, H16 on c: A[m = c'][k = slot]
    B16 = [[[H16[k][8 * nt + n] for n in range(8)] for k in range(16)] for nt in range(2)]   # phase 1, H16 on p_hi
    A16 = [[H16[k][mm] for k in range(16)] for mm in range(16)]        # phase 3, H16 on p_hi: A[m = p_hi'][k = p_hi]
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
    assert tab.numel() == 32 * nregp + NT * 2 * KS * 32
    return tab.contiguous()

def cluster_size(M, model=0):
    # CTAs per token: spread small batches over the 132 SMs (thread-block clusters, DSMEM exchange);
    # 0 = persistent kernel (one CTA per SM slot, double-buffered TMA prefetch) for large batches.
    # 32B skips cs = 8 (job 2833, M = 16: cs 4 6.02 us, cs 8 6.79, cs 16 9.80; checked at M = 16 in job 2860 and in
    # the final bench, job 2863). Final dispatch: 8B cs 16 / 8 / 4 / 2 for M <= 8 / 16 / 33 / 66, 32B cs 16 / 4 / 2 for
    # M <= 8 / 33 / 66, persistent kernel (cs 0) above.
    if os.environ.get("HB_CS"): return int(os.environ["HB_CS"])
    for cs in ((16, 8, 4, 2) if model == 0 else (16, 4, 2)):
        if M * cs <= 132: return cs
    return 0

# ---------------- module interface ----------------
def setup(key, variant):
    assert variant in CFG
    if key == "8B":
        H24 = torch.kron(C.paley1(11).cpu(), C.sylvester(2).cpu())               # normalised H12 (x) H2
        U = ("kron", [H24.to(C.DEV).contiguous(), C.sylvester(2), C.sylvester(16), C.sylvester(16)])
        mix, KS, NT, model = (H24 * math.sqrt(24)).round(), 2, 3, 0
    elif key == "32B":
        Cm = paley2_c50()
        U = ("kron", [hadamard100(Cm).to(C.DEV).contiguous(), C.sylvester(16), C.sylvester(16)])
        mix, KS, NT, model = Cm, 4, 7, 1
    else:
        raise ValueError(key)
    cfg8, cfg32 = CFG[variant]
    cfg8, cfg32 = os.environ.get("HB_CFG8", cfg8), os.environ.get("HB_CFG32", cfg32)
    ext = _ext(cfg8, cfg32)
    return dict(U=U, V=U, per_token=True, ext=ext, model=model, tab=frag_table(mix, KS, NT).to(C.DEV),
                dbg=torch.empty(0, dtype=torch.uint8, device=C.DEV))

def _check(st, gu, h8, s):
    # host-side argument checks (also repeated in C++ before every launch): never launch on inputs the kernels do not handle
    n = 24 * 512 if st["model"] == 0 else 50 * 512
    if not (gu.is_cuda and gu.dtype == torch.bfloat16 and gu.dim() == 2 and gu.is_contiguous() and gu.shape[1] == 2 * n
            and gu.shape[0] >= 1):
        raise ValueError(f"hadamard_b: gu must be a contiguous CUDA bf16 [M >= 1, {2 * n}] tensor")
    if not (h8.is_cuda and h8.dtype == C.F8 and h8.dim() == 2 and h8.is_contiguous() and tuple(h8.shape) == (gu.shape[0], n)):
        raise ValueError(f"hadamard_b: h8 must be a contiguous CUDA float8_e4m3fn [M, {n}] tensor")
    if gu.data_ptr() % 16 or h8.data_ptr() % 16:
        raise ValueError("hadamard_b: gu and h8 must be 16-byte aligned")
    if not (s.is_cuda and s.dtype == torch.float32 and s.numel() >= 1):
        raise ValueError("hadamard_b: s must be a CUDA float32 tensor")
    if not (gu.device == h8.device == s.device == st["tab"].device):
        raise ValueError("hadamard_b: all tensors must be on the same device")

def run(st, gu, h8, s):
    _check(st, gu, h8, s)
    st["ext"].hb_launch(gu, h8, s, st["tab"], st["model"], st.get("cs") or cluster_size(gu.shape[0], st["model"]), st["dbg"],
                         st.get("stop", 3))

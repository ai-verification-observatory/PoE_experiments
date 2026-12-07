# bfp8v1_blockhaar_b (protocol v1, 2026-12-07): block-diagonal Haar b = 256, decode only (M <= 64), protocol v1:
# U_gate = blockdiag(B1g), U_up = blockdiag(B1u) (independent), V = blockdiag(B2); B1g = haar(256, 266) and B2 =
# haar(256, 276) as bfp8_blockhaar_b, B1u = haar(256, 286). Kernels: copies of bfp8_blockhaar_b's decode paths with the
# up GEMM on B1u:
#   path d   (kernel D1 + D2q, split K): D1 loads B1u's fragments next to B1g's (bfp8v1_blockhaar_b_dec.cu)
#   path scb (kernel SCB, a cluster per 64-row tile): CS = 4 keeps the three slices resident; CS = 2 loads B2's slice into
#            B1u's buffer after the first GEMMs (three 64 KB slices do not fit) (bfp8v1_blockhaar_b_scb.cu)
# Dispatch: v0's (bfp8_blockhaar_b.pick_path) for d and scb; where v0 takes kernel R (one wave of SCB clusters does not
# fit: 32B M >= ~33), v1 runs SCB with CS = 2 in several waves. Kernel R keeps B1 (128 KB) resident, and a second
# resident 128 KB block does not fit; its v1 form (B1u streamed through the ring) is not built.
import os, math
import torch
from hidden_kernels import common as C

HERE = os.path.dirname(os.path.abspath(__file__))
VARIANTS = ["b256"]
MMAX = 64
_D_ROWTILES = 7                 # bfp8_blockhaar_b._D_ROWTILES[256]


def _gen_wgmma(Ns=(64, 128, 256)):
    # PTX wrappers for wgmma m64nNk16 (BF16 in, FP32 accumulate): SS (A, B in shared memory) and RS (A in registers)
    out = ["namespace bfb {",
           "template <int N> __device__ __forceinline__ void wgmma_ss(float* d, uint64_t da, uint64_t db, int sc);",
           "template <int N> __device__ __forceinline__ void wgmma_rs(float* d, const uint32_t* a, uint64_t db, int sc);",
           "template <int N> __device__ __forceinline__ void fence_acc(float* d);"]
    for N in (32,) + tuple(Ns):
        r = N // 2
        dl = ", ".join(f"%{i}" for i in range(r))
        outs = ", ".join(f'"+f"(d[{i}])' for i in range(r))
        out.append(
            f'template <> __device__ __forceinline__ void wgmma_ss<{N}>(float* d, uint64_t da, uint64_t db, int sc) {{\n'
            f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{r + 2}, 0;\\n"\n'
            f'    "wgmma.mma_async.sync.aligned.m64n{N}k16.f32.bf16.bf16 {{{dl}}}, %{r}, %{r + 1}, p, 1, 1, 0, 0;\\n}}\\n"\n'
            f'    : {outs} : "l"(da), "l"(db), "r"(sc));\n}}')
        out.append(
            f'template <> __device__ __forceinline__ void wgmma_rs<{N}>(float* d, const uint32_t* a, uint64_t db, int sc) {{\n'
            f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{r + 5}, 0;\\n"\n'
            f'    "wgmma.mma_async.sync.aligned.m64n{N}k16.f32.bf16.bf16 {{{dl}}}, {{%{r}, %{r + 1}, %{r + 2}, %{r + 3}}}, %{r + 4}, p, 1, 1, 0;\\n}}\\n"\n'
            f'    : {outs} : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(sc));\n}}')
        out.append(
            f'template <> __device__ __forceinline__ void fence_acc<{N}>(float* d) {{\n'
            f'  asm volatile("" : {outs} :: "memory");\n}}')
    out.append("}  // namespace bfb")
    return "\n".join(out)


_PARTS = {
    "dec": (["bfp8v1_blockhaar_b_dec.cu"], "bfp8v1_blockhaar_b_host_dec.cu", r'''
void dec_run_v1(torch::Tensor gu, torch::Tensor h8, torch::Tensor hs, torch::Tensor b1t, torch::Tensor b1ut, torch::Tensor b2n,
                torch::Tensor H, int64_t ns1, int64_t ns2, int64_t pdl);
''', ["dec_run_v1"]),
    "scb": (["bfp8v1_blockhaar_b_scb.cu"], "bfp8v1_blockhaar_b_host_scb.cu", r'''
void scb_run_v1(torch::Tensor gu, torch::Tensor h8, torch::Tensor hs, torch::Tensor b1t, torch::Tensor b1ut, torch::Tensor b2t,
                int64_t T, int64_t J, int64_t cs);
''', ["scb_run_v1"]),
}
_FLAG_DECL = "int64_t timeout_flag(int64_t reset);\n"
_exts = {}


def _build_dir(part):
    return f"{HERE}/build/bfp8v1_blockhaar_b/{part}"


def _load(part):
    if part not in _exts:
        from torch.utils.cpp_extension import load_inline
        kern, host, cpp, funcs = _PARTS[part]
        rd = lambda f: open(f"{HERE}/{f}").read().replace("#pragma once", "")
        src = "\n".join([rd("bfp8v1_blockhaar_b_common.cuh"), _gen_wgmma()] + [rd(f) for f in kern]
                        + [rd("bfp8v1_blockhaar_b_hostcommon.cuh"), rd(host)])
        bd = _build_dir(part)
        os.makedirs(bd, exist_ok=True)
        _exts[part] = load_inline(f"bfbv1_{part}", cpp_sources=cpp + _FLAG_DECL, cuda_sources=src,
                                  functions=list(funcs) + ["timeout_flag"],
                                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo",
                                                     "-Xptxas", "-v"],
                                  build_directory=bd, verbose=bool(os.environ.get("BFB_VERBOSE")))
    return _exts[part]


def build_objects():
    for p in _PARTS: _load(p)
    return [os.path.join(_build_dir(p), "cuda.cuda.o") for p in _PARTS]


def _perm_cols(b):
    # (copied from bfp8_blockhaar_b) logical output column l = 8i + 2c + e of the wgmma accumulator -> physical column
    P = []
    for l in range(b):
        i, r = divmod(l, 8); c, e = divmod(r, 2)
        P.append(64 * (i // 8) + 16 * c + 2 * (i % 8) + e if b >= 64 else 8 * c + 2 * i + e)
    assert sorted(P) == list(range(b))
    if b >= 128:
        assert all(P[l] // 128 == l // 128 for l in range(b))
    return P


def _choose_tile(M, nb, jmax=64, jpref=16, rows=64, jmult=1):
    # `rows` GEMM rows per tile = T tokens x J blocks: fewest tiles (least padding), then J nearest jpref, then larger J.
    # jmult: J must be a multiple of it (kernel S: whole 128-channel groups of 128 / b blocks per tile row group)
    best = None
    for J in (64, 32, 16, 8, 4, 2, 1):
        if J > jmax or J % jmult or J > rows: continue
        T = rows // J
        tiles = -(-M // T) * -(-nb // J)
        key = (tiles, abs(math.log2(J) - math.log2(jpref)), -J)
        if best is None or key < best[0]: best = (key, T, J)
    return best[1], best[2]


def _dec_ns(nb, b):
    # kernel D1 column split: enough CTAs (rows / 16 x b / NS) to fill the GPU once at M = 1, not more
    ct = -(-nb // 16) * b
    return 8 if ct // 8 <= 160 else 16


def setup(key, variant):
    if variant not in VARIANTS: raise ValueError(f"bfp8v1_blockhaar_b: unknown variant {variant}")
    b = 256
    n = C.MODELS[key]["n"]
    B1g, B1u, B2 = C.haar(b, 10 + b), C.haar(b, 30 + b), C.haar(b, 20 + b)
    P = torch.tensor(_perm_cols(b), device=C.DEV)
    nb = n // b
    bt = lambda B: B.t().contiguous().to(torch.bfloat16)                 # [N][K] (K-major B operand)
    st = dict(U=("block", B1g), V=("block", B2), per_token=False, b=b, n=n, nb=nb,
              b1t=bt(B1g), b1ut=bt(B1u),
              b2t=B2[:, P].t().contiguous().to(torch.bfloat16),          # columns permuted (SCB's contiguous FP8 stores)
              b2n=bt(B2),                                                # natural order (kernel D2q)
              tiles={}, scratch={}, jmax=64, jpref=16, dns1=_dec_ns(nb, b), dns2=16, pdl=1,
              Ug=[("spec", ("block", B1g))], Uu=[("spec", ("block", B1u))], Vs=[("spec", ("block", B2))],
              protocol="v1", signs=False, mmax=MMAX)
    for p in _PARTS: _load(p)                                            # build every part before any timing
    return st


def reference(st, gu):
    from hidden_kernels import v1_reference as R
    return R.reference(gu, st)


def timeout_flags(reset=True):
    return {p: int(e.timeout_flag(int(reset))) for p, e in _exts.items()}


def error_flag(st):
    return any(timeout_flags(reset=True).values())


def _tile(st, M):
    tj = st["tiles"].get(M)
    if tj is None:
        tj = st["tiles"][M] = _choose_tile(M, st["nb"], st["jmax"], st["jpref"], rows=64, jmult=1)
    return tj


def _scratch(st, M, device):
    H = st["scratch"].get(M)
    if H is None:
        H = st["scratch"][M] = torch.empty(M, st["n"], device=device, dtype=torch.bfloat16)
    return H


def pick_path(st, M):
    # v0's dispatch (bfp8_blockhaar_b.pick_path, b = 256, M < 128): d while the 16-row tiles are few; else SCB with
    # CS = 4 / 2 if one wave of clusters fits; else (v0: kernel R) SCB with CS = 2 in several waves
    if -(-M * st["nb"] // 16) <= _D_ROWTILES:
        return "d", 0
    T, J = _tile(st, M)
    tiles = -(-M // T) * -(-st["nb"] // J)
    return "scb", (4 if tiles * 4 <= 132 else 2)


def _check_args(st, gu, h8, hs):
    n = st["n"]
    if not (isinstance(gu, torch.Tensor) and isinstance(h8, torch.Tensor) and isinstance(hs, torch.Tensor)):
        raise TypeError("bfp8v1_blockhaar_b.run: gu, h8, hs must be tensors")
    if not (gu.is_cuda and h8.is_cuda and hs.is_cuda) or not (gu.device == h8.device == hs.device):
        raise ValueError("bfp8v1_blockhaar_b.run: gu, h8, hs must be CUDA tensors on the same device")
    if gu.dtype != torch.bfloat16 or h8.dtype != C.F8 or hs.dtype != torch.float32:
        raise TypeError(f"bfp8v1_blockhaar_b.run: dtypes {gu.dtype}, {h8.dtype}, {hs.dtype}")
    if gu.dim() != 2 or h8.dim() != 2 or hs.dim() != 2:
        raise ValueError("bfp8v1_blockhaar_b.run: gu, h8, hs must be 2-D")
    M = gu.shape[0]
    if not 1 <= M <= MMAX: raise ValueError(f"bfp8v1_blockhaar_b: decode only, 1 <= M <= {MMAX}")
    if tuple(gu.shape) != (M, 2 * n) or tuple(h8.shape) != (M, n) or tuple(hs.shape) != (M, n // 128):
        raise ValueError(f"bfp8v1_blockhaar_b.run: shapes gu {tuple(gu.shape)}, h8 {tuple(h8.shape)}, hs {tuple(hs.shape)}")
    if not (gu.is_contiguous() and h8.is_contiguous()):
        raise ValueError("bfp8v1_blockhaar_b.run: gu, h8 must be contiguous")
    ld = hs.stride(1)
    if hs.stride(0) != 1 or ld < M or ld >= 2 ** 31:
        raise ValueError(f"bfp8v1_blockhaar_b.run: hs strides {hs.stride()}; need (1, ld >= M)")
    lim = (n // 128 - 1) * ld + M
    if lim >= 2 ** 31 or hs.untyped_storage().nbytes() // 4 - hs.storage_offset() < lim:
        raise ValueError("bfp8v1_blockhaar_b.run: hs storage too small for its layout")
    if gu.data_ptr() % 16 or h8.data_ptr() % 16 or hs.data_ptr() % 4:
        raise ValueError("bfp8v1_blockhaar_b.run: gu and h8 must be 16-byte aligned, hs 4-byte aligned")
    for k in ("b1t", "b1ut", "b2t", "b2n"):
        t = st[k]
        if t.device != gu.device or not t.is_contiguous() or t.data_ptr() % 16 or tuple(t.shape) != (st["b"], st["b"]):
            raise ValueError(f"bfp8v1_blockhaar_b.run: transform matrix {k} invalid for this device")


def run(st, gu, h8, hs):
    _check_args(st, gu, h8, hs)
    M = h8.shape[0]
    path, cs = pick_path(st, M)
    if path == "d":
        _load("dec").dec_run_v1(gu, h8, hs, st["b1t"], st["b1ut"], st["b2n"], _scratch(st, M, gu.device), st["dns1"],
                                st["dns2"], st["pdl"])
    else:
        T, J = _tile(st, M)
        _load("scb").scb_run_v1(gu, h8, hs, st["b1t"], st["b1ut"], st["b2t"], T, J, cs)

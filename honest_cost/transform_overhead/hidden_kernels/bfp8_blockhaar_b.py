# Block-diagonal Haar transform fused with SiLU * up and the block-scaled FP8 output (1 x 128 groups, dynamic scales),
# CUDA C++ (wgmma + TMA), see README.md. Ported from blockhaar_b (per-tensor FP8); only the output stage changed:
# every kernel that writes h8 now computes, per (token, 128-channel group), amax |y| from its FP32 accumulators,
# s = max(amax, 1e-10) / 448, h8 = e4m3(sat(y * 448 / max(amax, 1e-10))) and stores s token-major at hs[g * ld + t].
# U = blockdiag(B1), V = blockdiag(B2), B1 = haar(b, 10 + b), B2 = haar(b, 20 + b): every b x b block is applied as one
# dense BF16 matmul (c = b), FP32 accumulation, h rounded to BF16 between the two matmuls. SiLU in FP32 (ex2 + rcp).
#
# Variants: "b32" .. "b1024" (default dispatch), optionally with options "@key=value" (experiments and bring-up of
# individual paths; every option variant needs its own bring-up pass): path=s|sd|d|scb|r|rc2|g|gt forces a kernel path
# for every M; dns2=16|32 (kernel D2q columns per CTA); scbcs=2|4 (kernel SCB cluster size); ncw=2|3|4 (kernel S
# consumer warpgroups: b32 2, 4; b64 2, 3; b128 2); pdl=0|1 (programmatic dependent launch of the second pass of the
# two-pass paths D1 -> D2q, G -> G, GT -> G; default 1); ring=0|1 (kernel S stage-ring protocol; ring 1 for b32 ncw 4,
# b64 ncw 3, b128 ncw 2); pipe=0|1 (kernel S GEMM1 in two column halves, the SiLU of the first overlapping the second: b128,
# b64 ncw 3, ring 0; measured, not dispatched); gpre=0|1 (kernel G pass B loads the B2 tiles of its first stages
# before the PDL wait: 1 = for M < _GPRE_MAX (default; tune5: -0.1..-0.25 us at M = 8-16, +0.1..+0.25 at M = 64), 0 = never).
import os, math
import torch
from hidden_kernels import common as C

HERE = os.path.dirname(os.path.abspath(__file__))
VARIANTS = ["b32", "b64", "b128", "b256", "b512", "b1024"]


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


# independent extensions, built on first use: a compile problem in one cannot affect the others
_PARTS = {
    "core": (["bfp8_blockhaar_b_small.cu", "bfp8_blockhaar_b_gemm.cu", "bfp8_blockhaar_b_r256.cu"], "bfp8_blockhaar_b_host.cu", r'''
void small_run(torch::Tensor gu, torch::Tensor h8, torch::Tensor hs, torch::Tensor b1t, torch::Tensor b2t,
               int64_t T, int64_t J, int64_t grid_max, int64_t ncw, int64_t ring, int64_t pipe);
void split_run(torch::Tensor gu, torch::Tensor h8, torch::Tensor hs, torch::Tensor b1p, torch::Tensor b2p,
               torch::Tensor H, int64_t T, int64_t J, int64_t bnA, int64_t nwgA, int64_t bnB, int64_t nwgB,
               int64_t grid_max, int64_t passes, int64_t pdl, int64_t gpre);
void r256_run(torch::Tensor gu, torch::Tensor h8, torch::Tensor hs, torch::Tensor b1t, torch::Tensor b2t,
              int64_t T, int64_t J, int64_t grid_max);
''', ["small_run", "split_run", "r256_run"]),
    "dec": (["bfp8_blockhaar_b_dec.cu"], "bfp8_blockhaar_b_host_dec.cu", r'''
void sd_run(torch::Tensor gu, torch::Tensor h8, torch::Tensor hs, torch::Tensor b1t, torch::Tensor b2t);
void dec_run(torch::Tensor gu, torch::Tensor h8, torch::Tensor hs, torch::Tensor b1t, torch::Tensor b2n, torch::Tensor H,
             int64_t ns1, int64_t ns2, int64_t pdl);
''', ["sd_run", "dec_run"]),
    "scb": (["bfp8_blockhaar_b_scb.cu"], "bfp8_blockhaar_b_host_scb.cu", r'''
void scb_run(torch::Tensor gu, torch::Tensor h8, torch::Tensor hs, torch::Tensor b1t, torch::Tensor b2t,
             int64_t T, int64_t J, int64_t cs);
''', ["scb_run"]),
    "rc2": (["bfp8_blockhaar_b_rc2.cu"], "bfp8_blockhaar_b_host_rc2.cu", r'''
void rc2_run(torch::Tensor gu, torch::Tensor h8, torch::Tensor hs, torch::Tensor b1t, torch::Tensor b2t,
             int64_t T, int64_t J, int64_t grid_max, int64_t skew);
''', ["rc2_run"]),
    "gt": (["bfp8_blockhaar_b_gt.cu"], "bfp8_blockhaar_b_host_gt.cu", r'''
void gt_run(torch::Tensor gu, torch::Tensor H, torch::Tensor b1t, int64_t M, int64_t T, int64_t J, int64_t grid_max);
''', ["gt_run"]),
}
_FLAG_DECL = "int64_t timeout_flag(int64_t reset);\n"
_exts = {}


def _build_dir(part):
    return f"{HERE}/build/bfp8_blockhaar_b/{part}"


def _load(part="core"):
    if part not in _exts:
        from torch.utils.cpp_extension import load_inline
        kern, host, cpp, funcs = _PARTS[part]
        rd = lambda f: open(f"{HERE}/{f}").read().replace("#pragma once", "")
        src = "\n".join([rd("bfp8_blockhaar_b_common.cuh"), _gen_wgmma()] + [rd(f) for f in kern]
                        + [rd("bfp8_blockhaar_b_hostcommon.cuh"), rd(host)])
        bd = _build_dir(part)
        os.makedirs(bd, exist_ok=True)
        _exts[part] = load_inline(f"bfb_{part}", cpp_sources=cpp + _FLAG_DECL, cuda_sources=src,
                                  functions=list(funcs) + ["timeout_flag"],
                                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo",
                                                     "-Xptxas", "-v"],
                                  build_directory=bd, verbose=bool(os.environ.get("BFB_VERBOSE")))
    return _exts[part]


def _perm_cols(b):
    # logical output column l = 8i + 2c + e of the wgmma accumulator (thread c of a quad holds i = 0..b/8-1, e = 0, 1)
    # -> physical column, chosen so that each thread's values of a row are 16 (b >= 64) or 8 (b = 32) contiguous bytes.
    # For b >= 128 it maps logical columns [128k, 128k + 128) onto physical [128k, 128k + 128): a 128-channel group of
    # the output is accumulator octets i = 16k .. 16k + 15 (the kernels' group reduction relies on this; checked below).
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


def _split_cfg(M, n, b):
    # (bnA, nwgA, bnB, nwgB) of the two passes of kernel G (nwg 22 = ping-pong); pass B needs bnB >= 128 (whole 1 x 128
    # groups per N tile), so the smallest-tile branch is (64, 1, 128, 1) (per-tensor blockhaar_b used (64, 1, 64, 1))
    R = M * (n // b)
    if R >= 128 * 132: return (128, 22, 256, 2)            # only reached with M < gtmin for b >= 512: not at all
    if -(-R // 64) * (b // 128) < 64: return (64, 1, 128, 1)
    return (128, 22, 256, 2) if -(-R // 128) * (b // 256) >= 64 else (128, 22, 128, 1)


def _dec_ns(nb, b):
    # kernel D1 column split: enough CTAs (rows / 16 x b / NS) to fill the GPU once at M = 1, not more
    ct = -(-nb // 16) * b
    return 8 if ct // 8 <= 160 else 16


# kernel D (b >= 256) while its 16-row tiles (each re-reads the b x b matrices) are at most this many
# (per-tensor sweeps, job bhb_swdec: D wins at 8B M <= 4 (b512, b1024), 32B M <= 2, b256 8B M <= 2)
_D_ROWTILES = {256: 7, 512: 8, 1024: 4}
# kernel S consumer warpgroups (instantiated configs; the default per b)
_NCW_OK = {32: (2, 4), 64: (2, 3), 128: (2,), 256: (2,), 512: (2,), 1024: (2,)}
_NCW_DEFAULT = {32: 4, 64: 3, 128: 2}
# default dispatch: kernel S with NCW 2 up to this M (few tiles per CTA: the larger CTA only costs; tune6, job 3766:
# b32 M = 8 / 16 -0.01..-0.12 us, b64 M <= 64 -0.04..-0.06 us), the default NCW above
_NCW_SMALL_M = {32: 16, 64: 64}
# kernel S stage-ring protocol (see bfp8_blockhaar_b_small.cu): 0 = one ring per consumer warpgroup, 1 = shared ring +
# "issued" barriers (b128: 5 stages instead of 4); instantiated (b, ncw) for ring 1
_RING_DEFAULT = {}
_RING1_OK = set()                          # ring 1 lost to ring 0 everywhere (tune4); no longer instantiated
# kernel S GEMM1 split in two column halves overlapped with the SiLU (pipe 1; pipe 2 also overlaps GEMM2's first half)
_PIPE_DEFAULT = {}
_PIPE_OK = {(128, 2, 1), (64, 3, 1)}       # ring 0 only
_GPRE_MAX = 64                              # kernel G pass B prefetches B2 before the PDL wait for M < this
_PATHS = {"s": lambda b: b <= 128, "sd": lambda b: b == 32, "d": lambda b: b >= 256, "scb": lambda b: b == 256,
          "r": lambda b: b == 256, "rc2": lambda b: b == 256, "g": lambda b: b >= 512, "gt": lambda b: b >= 512}


def _parse_variant(variant):
    head, *opts = variant.split("@")
    if head not in VARIANTS:
        raise ValueError(f"bfp8_blockhaar_b: unknown variant {variant}")
    o = {}
    for kv in opts:
        k, _, v = kv.partition("=")
        if k not in ("path", "dns2", "scbcs", "ncw", "pdl", "ring", "pipe", "gpre") or not v:
            raise ValueError(f"bfp8_blockhaar_b: unknown option {kv}")
        o[k] = v
    return int(head[1:]), o


def setup(key, variant):
    b, opt = _parse_variant(variant)
    n = C.MODELS[key]["n"]
    path = opt.get("path")
    if path is not None and (path not in _PATHS or not _PATHS[path](b)):
        raise ValueError(f"bfp8_blockhaar_b: path {path} not available for b = {b}")
    dns2 = int(opt.get("dns2", 16))
    scbcs = int(opt.get("scbcs", 0))
    ncw = int(opt.get("ncw", _NCW_DEFAULT.get(b, 2)))
    ncw_auto = "ncw" not in opt                                          # no forced ncw: NCW 2 at small M (run)
    pdl = int(opt.get("pdl", 1))
    ring = int(opt.get("ring", _RING_DEFAULT.get(b, 0)))
    pipe = int(opt.get("pipe", _PIPE_DEFAULT.get(b, 0)))
    gpre = int(opt.get("gpre", 1))
    if dns2 not in (16, 32) or scbcs not in (0, 2, 4) or ncw not in _NCW_OK.get(b, ()) or pdl not in (0, 1) \
            or ring not in (0, 1) or (ring == 1 and (b, ncw) not in _RING1_OK) \
            or pipe not in (0, 1) or (pipe and ((b, ncw, pipe) not in _PIPE_OK or ring != 0)) or gpre not in (0, 1):
        raise ValueError(f"bfp8_blockhaar_b: bad option values {opt}")
    B1, B2 = C.haar(b, 10 + b), C.haar(b, 20 + b)                       # U = blockdiag(B1), V = blockdiag(B2)
    P = torch.tensor(_perm_cols(b), device=C.DEV)
    nb = n // b
    st = dict(U=("block", B1), V=("block", B2), per_token=False, b=b, n=n, nb=nb, path=path, dns2=dns2, scbcs=scbcs, ncw=ncw, ncw_auto=ncw_auto, pdl=pdl, ring=ring, pipe=pipe, gpre=gpre,
              b1t=B1.t().contiguous().to(torch.bfloat16),                # [N][K] (K-major B operand): b1t[j, k] = B1[k, j]
              b1p=B1[:, P].t().contiguous().to(torch.bfloat16),          # same, columns permuted (two-pass H stores)
              b2t=B2[:, P].t().contiguous().to(torch.bfloat16),          # columns permuted for contiguous FP8 stores
              b2n=B2.t().contiguous().to(torch.bfloat16),                # natural order (decode kernel D)
              ext=_load("core"), tiles={}, scratch={}, jmax=64, jpref={32: 8, 64: 16}.get(b, 16),
              sdmax=4 if b == 32 else 0, gtmin=256, rcmin=128, dns1=_dec_ns(nb, b) if b >= 256 else 0)
    for p in ("dec", "scb", "rc2", "gt"):                                # build every part before any timing
        if (p == "dec" and (b == 32 or b >= 256)) or (p in ("scb", "rc2") and b == 256) or (p == "gt" and b >= 512):
            _load(p)
    return st


def _scb_cs(st, M, tj):
    # kernel SCB (b = 256 decode) cluster size: CS CTAs per 64-row tile, all clusters in one wave (one CTA per SM);
    # 0 = SCB does not fit in one wave (kernels R / RC2 are better then)
    if st["scbcs"]:
        return st["scbcs"]
    tiles = -(-M // tj[0]) * -(-st["nb"] // tj[1])
    return 4 if tiles * 4 <= 132 else 2 if tiles * 2 <= 132 else 0


def _scratch(st, M, device):
    H = st["scratch"].get(M)
    if H is None:                                                        # BF16 h between two passes, allocated once per M
        H = st["scratch"][M] = torch.empty(M, st["n"], device=device, dtype=torch.bfloat16)
    return H


def timeout_flags(reset=True):
    # hang-guard flags of the extensions loaded so far (1: some mbarrier wait timed out; results of that launch are wrong)
    return {p: int(e.timeout_flag(int(reset))) for p, e in _exts.items()}


def error_flag(st):
    return any(timeout_flags(reset=True).values())


def _check_args(st, gu, h8, hs):
    # host-side validation: every kernel assumes these (TMA maps, 16-byte vector loads/stores, the scale layout);
    # raise instead of launching
    n = st["n"]
    if not (isinstance(gu, torch.Tensor) and isinstance(h8, torch.Tensor) and isinstance(hs, torch.Tensor)):
        raise TypeError("bfp8_blockhaar_b.run: gu, h8, hs must be tensors")
    if not (gu.is_cuda and h8.is_cuda and hs.is_cuda) or not (gu.device == h8.device == hs.device):
        raise ValueError("bfp8_blockhaar_b.run: gu, h8, hs must be CUDA tensors on the same device")
    if gu.dtype != torch.bfloat16 or h8.dtype != C.F8 or hs.dtype != torch.float32:
        raise TypeError(f"bfp8_blockhaar_b.run: dtypes {gu.dtype}, {h8.dtype}, {hs.dtype}; need bfloat16, float8_e4m3fn, float32")
    if gu.dim() != 2 or h8.dim() != 2 or hs.dim() != 2:
        raise ValueError("bfp8_blockhaar_b.run: gu, h8, hs must be 2-D")
    M = gu.shape[0]
    if M < 1 or tuple(gu.shape) != (M, 2 * n) or tuple(h8.shape) != (M, n) or tuple(hs.shape) != (M, n // 128):
        raise ValueError(f"bfp8_blockhaar_b.run: shapes gu {tuple(gu.shape)}, h8 {tuple(h8.shape)}, hs {tuple(hs.shape)}; "
                         f"need (M, {2 * n}), (M, {n}), (M, {n // 128}), M >= 1")
    if not (gu.is_contiguous() and h8.is_contiguous()):
        raise ValueError("bfp8_blockhaar_b.run: gu, h8 must be contiguous")
    ld = hs.stride(1)
    if hs.stride(0) != 1 or ld < M or ld >= 2 ** 31:
        raise ValueError(f"bfp8_blockhaar_b.run: hs strides {hs.stride()}; need (1, ld >= M)")
    lim = (n // 128 - 1) * ld + M
    if lim >= 2 ** 31 or hs.untyped_storage().nbytes() // 4 - hs.storage_offset() < lim:
        raise ValueError("bfp8_blockhaar_b.run: hs storage too small for its layout")
    if gu.data_ptr() % 16 or h8.data_ptr() % 16 or hs.data_ptr() % 4:
        raise ValueError("bfp8_blockhaar_b.run: gu and h8 must be 16-byte aligned, hs 4-byte aligned")
    if M * 2 * n >= 2 ** 31:
        raise ValueError("bfp8_blockhaar_b.run: M too large (32-bit element indexing)")
    for k in ("b1t", "b1p", "b2t", "b2n"):
        t = st[k]
        if t.device != gu.device or not t.is_contiguous() or t.data_ptr() % 16 or tuple(t.shape) != (st["b"], st["b"]):
            raise ValueError(f"bfp8_blockhaar_b.run: transform matrix {k} invalid for this device")


def _tile(st, M, rows=64, jmult=1, tag=None):
    k = (tag, M)
    tj = st["tiles"].get(k)
    if tj is None:
        tj = st["tiles"][k] = _choose_tile(M, st["nb"], st["jmax"], st["jpref"], rows=rows, jmult=jmult)
    return tj


def pick_path(st, M):
    # the default dispatch (per-tensor blockhaar_b's final dispatch, minus the never-dispatched experiments)
    b = st["b"]
    if st["path"]:
        return st["path"]
    if b <= 128:
        return "sd" if M <= st["sdmax"] else "s"
    if -(-M * st["nb"] // 16) <= _D_ROWTILES[b]:
        return "d"
    if b == 256:
        if M >= st["rcmin"]:
            return "rc2"
        return "scb" if _scb_cs(st, M, _tile(st, M)) else "r"
    return "gt" if M >= st["gtmin"] else "g"


def run(st, gu, h8, hs):
    _check_args(st, gu, h8, hs)
    M = h8.shape[0]
    b = st["b"]
    path = pick_path(st, M)
    if path == "sd":
        _load("dec").sd_run(gu, h8, hs, st["b1t"], st["b2t"])
    elif path == "s":
        tj = _tile(st, M, jmult=max(1, 128 // b), tag="s")
        ncw = 2 if (st["ncw_auto"] and not st["pipe"] and M <= _NCW_SMALL_M.get(b, 0)) else st["ncw"]
        st["ext"].small_run(gu, h8, hs, st["b1t"], st["b2t"], tj[0], tj[1], 132, ncw, st["ring"], st["pipe"])
    elif path == "d":
        _load("dec").dec_run(gu, h8, hs, st["b1t"], st["b2n"], _scratch(st, M, gu.device), st["dns1"], st["dns2"], st["pdl"])
    elif path == "scb":
        tj = _tile(st, M)
        cs = _scb_cs(st, M, tj) or 2
        _load("scb").scb_run(gu, h8, hs, st["b1t"], st["b2t"], tj[0], tj[1], cs)
    elif path == "r":
        tj = _tile(st, M)
        st["ext"].r256_run(gu, h8, hs, st["b1t"], st["b2t"], tj[0], tj[1], 132)
    elif path == "rc2":
        tj = _tile(st, M, rows=128, tag="rc")
        _load("rc2").rc2_run(gu, h8, hs, st["b1t"], st["b2t"], tj[0], tj[1], 132, 2)
    elif path == "gt":                                                   # pass A: kernel GT, pass B: kernel G
        H = _scratch(st, M, gu.device)
        tj3 = _tile(st, M, rows=128, tag="gt")
        _load("gt").gt_run(gu, H, st["b1t"], M, tj3[0], tj3[1], 132)
        tj = _tile(st, M)
        st["ext"].split_run(gu, h8, hs, st["b1p"], st["b2t"], H, tj[0], tj[1], *_split_cfg(M, st["n"], b), 132, 2, st["pdl"],
                            int(st["gpre"] and M < _GPRE_MAX))
    elif path == "g":                                                    # both passes with kernel G
        tj = _tile(st, M)
        st["ext"].split_run(gu, h8, hs, st["b1p"], st["b2t"], _scratch(st, M, gu.device), tj[0], tj[1],
                            *_split_cfg(M, st["n"], b), 132, 3, st["pdl"], int(st["gpre"] and M < _GPRE_MAX))
    else:
        raise ValueError(f"bfp8_blockhaar_b.run: unknown path {path}")

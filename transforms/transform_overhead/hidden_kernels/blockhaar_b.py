# Block-diagonal Haar transform fused with SiLU * up and FP8 quantisation, CUDA C++ (wgmma + TMA), see README.md.
# U = blockdiag(B1), V = blockdiag(B2), B1 = haar(b, 10 + b), B2 = haar(b, 20 + b): every b x b block is applied as one
# dense BF16 matmul (c = b), FP32 accumulation, h rounded to BF16 between the two matmuls.
import os, math
import torch
from hidden_kernels import common as C

HERE = os.path.dirname(os.path.abspath(__file__))
VARIANTS = ["b32", "b64", "b128", "b256", "b512", "b1024"]


def _gen_wgmma(Ns=(32, 64, 128, 256)):
    # PTX wrappers for wgmma m64nNk16 (BF16 in, FP32 accumulate): SS (A, B in shared memory) and RS (A in registers)
    out = ["namespace bhb {",
           "template <int N> __device__ __forceinline__ void wgmma_ss(float* d, uint64_t da, uint64_t db, int sc);",
           "template <int N> __device__ __forceinline__ void wgmma_rs(float* d, const uint32_t* a, uint64_t db, int sc);",
           "template <int N> __device__ __forceinline__ void fence_acc(float* d);"]
    for N in Ns:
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
    out.append("}  // namespace bhb")
    return "\n".join(out)



# four independent extensions, built on first use: a compile problem in one cannot affect the others
_PARTS = {
    "core": (["blockhaar_b_small.cu", "blockhaar_b_gemm.cu", "blockhaar_b_r256.cu"], "blockhaar_b_host.cu", r'''
void small_run(torch::Tensor gu, torch::Tensor h8, torch::Tensor s, torch::Tensor b1t, torch::Tensor b2t,
               int64_t T, int64_t J, int64_t grid_max, int64_t fl, int64_t ncw);
void split_run(torch::Tensor gu, torch::Tensor h8, torch::Tensor s, torch::Tensor b1p, torch::Tensor b2p,
               torch::Tensor H, int64_t T, int64_t J, int64_t bnA, int64_t nwgA, int64_t bnB, int64_t nwgB,
               int64_t grid_max, int64_t passes);
void r256_run(torch::Tensor gu, torch::Tensor h8, torch::Tensor s, torch::Tensor b1t, torch::Tensor b2t,
              int64_t T, int64_t J, int64_t grid_max, int64_t pf);
''', ["small_run", "split_run", "r256_run"]),
    "dec": (["blockhaar_b_dec.cu"], "blockhaar_b_host_dec.cu", r'''
void sd_run(torch::Tensor gu, torch::Tensor h8, torch::Tensor s, torch::Tensor b1t, torch::Tensor b2t);
void dec_run(torch::Tensor gu, torch::Tensor h8, torch::Tensor s, torch::Tensor b1t, torch::Tensor b2n, torch::Tensor H,
             int64_t ns1, int64_t ns2);
''', ["sd_run", "dec_run"]),
    "mc": (["blockhaar_b_gemm_mc.cu"], "blockhaar_b_host_mc.cu", r'''
void split_mc_run(torch::Tensor gu, torch::Tensor h8, torch::Tensor s, torch::Tensor b1p, torch::Tensor b2p,
                  torch::Tensor H, int64_t T, int64_t J, int64_t bnA, int64_t bnB, int64_t grid_max, int64_t passes);
''', ["split_mc_run"]),
    "p": (["blockhaar_b_p256.cu"], "blockhaar_b_host_p.cu", r'''
void p256_run(torch::Tensor gu, torch::Tensor h8, torch::Tensor s, torch::Tensor b1t, torch::Tensor b2t,
              int64_t T, int64_t J, int64_t max_clusters);
''', ["p256_run"]),
    "gs": (["blockhaar_b_gs.cu"], "blockhaar_b_host_gs.cu", r'''
void gs_run(torch::Tensor gu, torch::Tensor H, torch::Tensor b1p, int64_t M, int64_t T, int64_t J, int64_t grid_max);
''', ["gs_run"]),
    "sn": (["blockhaar_b_sn.cu"], "blockhaar_b_host_sn.cu", r'''
void sn_run(torch::Tensor gu, torch::Tensor h8, torch::Tensor s, torch::Tensor b1t, torch::Tensor b2t,
            int64_t T, int64_t J, int64_t grid_max);
''', ["sn_run"]),
    "rc": (["blockhaar_b_rc.cu"], "blockhaar_b_host_rc.cu", r'''
void rc_run(torch::Tensor gu, torch::Tensor h8, torch::Tensor s, torch::Tensor b1t, torch::Tensor b2t,
            int64_t T, int64_t J, int64_t grid_max);
''', ["rc_run"]),
    "sc": (["blockhaar_b_sc.cu"], "blockhaar_b_host_sc.cu", r'''
void sc_run(torch::Tensor gu, torch::Tensor h8, torch::Tensor s, torch::Tensor b1t, torch::Tensor b2t,
            int64_t T, int64_t J, int64_t cs);
''', ["sc_run"]),
    "gr": (["blockhaar_b_gr.cu"], "blockhaar_b_host_gr.cu", r'''
void gr_run(torch::Tensor gu, torch::Tensor h8, torch::Tensor s, torch::Tensor b1p, torch::Tensor b2p,
            torch::Tensor H, int64_t T, int64_t J, int64_t bnA, int64_t bnB, int64_t grid_max, int64_t passes);
''', ["gr_run"]),
    "gt": (["blockhaar_b_gt.cu"], "blockhaar_b_host_gt.cu", r'''
void gt_run(torch::Tensor gu, torch::Tensor H, torch::Tensor b1t, int64_t M, int64_t T, int64_t J, int64_t grid_max);
''', ["gt_run"]),
    "scb": (["blockhaar_b_scb.cu"], "blockhaar_b_host_scb.cu", r'''
void scb_run(torch::Tensor gu, torch::Tensor h8, torch::Tensor s, torch::Tensor b1t, torch::Tensor b2t,
             int64_t T, int64_t J, int64_t cs);
''', ["scb_run"]),
    "rc2": (["blockhaar_b_rc2.cu"], "blockhaar_b_host_rc2.cu", r'''
void rc2_run(torch::Tensor gu, torch::Tensor h8, torch::Tensor s, torch::Tensor b1t, torch::Tensor b2t,
             int64_t T, int64_t J, int64_t grid_max, int64_t skew, int64_t yov);
''', ["rc2_run"]),
    "dk": (["blockhaar_b_dk.cu"], "blockhaar_b_host_dk.cu", r'''
void dk_run(torch::Tensor gu, torch::Tensor h8, torch::Tensor s, torch::Tensor b1t, torch::Tensor b2n, torch::Tensor H,
            int64_t T, int64_t J, int64_t ns, int64_t ck, int64_t passes, int64_t fl);
''', ["dk_run"]),
}
_FLAG_DECL = "int64_t timeout_flag(int64_t reset);\n"
_exts = {}


_SILU = os.environ.get("BHB_SILU", "ex2")    # "ex2" (default since 23:40: x * rcp(1 + ex2), FP32 as baseline v2) or
                                             # "tanh" (tanh.approx; not allowed for final results; build dirs <part>_t)


def _load(part="core"):
    if part not in _exts:
        from torch.utils.cpp_extension import load_inline
        kern, host, cpp, funcs = _PARTS[part]
        tag = part + ("_t" if _SILU == "tanh" else "")
        rd = lambda f: open(f"{HERE}/{f}").read().replace("#pragma once", "")
        src = "\n".join([rd("blockhaar_b_common.cuh"), _gen_wgmma()] + [rd(f) for f in kern]
                        + [rd("blockhaar_b_hostcommon.cuh"), rd(host)])
        bd = f"{HERE}/build/blockhaar_b/{tag}"
        os.makedirs(bd, exist_ok=True)
        _exts[part] = load_inline(f"bhb_{tag}", cpp_sources=cpp + _FLAG_DECL, cuda_sources=src,
                                  functions=list(funcs) + ["timeout_flag"],
                                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo"]
                                  + (["-DBHB_SILU_TANH"] if _SILU == "tanh" else [])
                                  + (["-Xptxas", "-v"] if os.environ.get("BHB_VERBOSE") else []),
                                  build_directory=bd, verbose=bool(os.environ.get("BHB_VERBOSE")))
    return _exts[part]


def _perm_cols(b):
    # logical output column l = 8i + 2c + e of the wgmma accumulator (thread c of a quad holds i = 0..b/8-1, e = 0, 1)
    # -> physical column, chosen so that each thread's values of a row are 16 (b >= 64) or 8 (b = 32) contiguous bytes
    P = []
    for l in range(b):
        i, r = divmod(l, 8); c, e = divmod(r, 2)
        P.append(64 * (i // 8) + 16 * c + 2 * (i % 8) + e if b >= 64 else 8 * c + 2 * i + e)
    assert sorted(P) == list(range(b))
    return P


def _choose_tile(M, nb, jmax=64, jpref=16, rows=64):
    # `rows` GEMM rows per tile = T tokens x J blocks: fewest tiles (least padding), then J nearest jpref, then larger J
    best = None
    for J in (64, 32, 16, 8, 4, 2, 1):
        if J > jmax: continue
        T = rows // J
        tiles = -(-M // T) * -(-nb // J)
        key = (tiles, abs(math.log2(J) - math.log2(jpref)), -J)
        if best is None or key < best[0]: best = (key, T, J)
    return best[1], best[2]


def _split_cfg(M, n, b):
    # (bnA, nwgA, bnB, nwgB) of the two passes (nwg 22 = ping-pong); from the sweeps (logs bhb_p2*): few tiles -> small
    # tiles; mid M -> ping-pong pass A (one 64-row tile per warpgroup); prefill -> cooperative 128-row tiles
    R = M * (n // b)
    env = os.environ.get("BHB_SPLIT")
    if env: return tuple(int(x) for x in env.split(","))
    if R >= 128 * 132: return (128, 2, 256, 2)
    if -(-R // 64) * (b // 128) < 64: return (64, 1, 64, 1)               # (64, 1, 128, 1) before 23:25: -0.1..-0.25 us
    return (128, 22, 256, 2) if -(-R // 128) * (b // 256) >= 64 else (128, 22, 128, 1)


def _dec_ns(M, nb, b):
    # kernel D column split: enough CTAs (rows / 16 x b / NS) to fill the GPU once, not more
    env = os.environ.get("BHB_DNS")
    if env: return tuple(int(x) for x in env.split(","))
    ct = -(-M * nb // 16) * b
    ns = 8 if ct // 8 <= 160 else 16 if ct // 16 <= 320 else 32
    return (ns, ns)


# kernel D (b >= 256) while its 16-row tiles (each re-reads the b x b matrices) are at most this many (BHB_DMAX=m forces
# M <= m); from job bhb_swdec: D wins at 8B M <= 4 (b512, b1024), 32B M <= 2, and b256 8B M <= 2 (SCB from M = 4)
_D_ROWTILES = {256: 7, 512: 8, 1024: 4}


def _env_int(name, default):
    v = os.environ.get(name)
    return int(v) if v else default


def setup(key, variant):
    b = int(variant[1:])
    n = C.MODELS[key]["n"]
    B1, B2 = C.haar(b, 10 + b), C.haar(b, 20 + b)                       # U = blockdiag(B1), V = blockdiag(B2)
    P = torch.tensor(_perm_cols(b), device=C.DEV)
    st = dict(U=("block", B1), V=("block", B2), per_token=False, b=b, n=n, nb=n // b,
              b1t=B1.t().contiguous().to(torch.bfloat16),                # [N][K] (K-major B operand): b1t[j, k] = B1[k, j]
              b1p=B1[:, P].t().contiguous().to(torch.bfloat16),          # same, columns permuted (two-pass H stores)
              b2t=B2[:, P].t().contiguous().to(torch.bfloat16),          # columns permuted for contiguous FP8 stores
              b2n=B2.t().contiguous().to(torch.bfloat16),                # natural order (decode kernel D)
              ext=_load("core"), jmax=_env_int("BHB_JMAX", 64), tiles={}, scratch={},
              mode=os.environ.get("BHB_MODE", "auto"), pf=_env_int("BHB_PF", 0), passes=_env_int("BHB_PASSES", 3),
              sdmax=_env_int("BHB_SDMAX", 4 if b == 32 else 0), dmax=_env_int("BHB_DMAX", -1), sfl=_env_int("BHB_SFL", 0),
              ncw=_env_int("BHB_NCW", 2), gs=_env_int("BHB_GS", 0), rcmin=_env_int("BHB_RCMIN", 128), snmax=_env_int("BHB_SNMAX", 0), scmax=_env_int("BHB_SCMAX", 0), grmin=_env_int("BHB_GRMIN", 1 << 30), grp=_env_int("BHB_GRP", 3), gtmin=_env_int("BHB_GTMIN", 256), scbmax=_env_int("BHB_SCBMAX", 1 << 30), rcskew=_env_int("BHB_RCSKEW", 2), rcyov=_env_int("BHB_RCYOV", 0), scbcs=_env_int("BHB_SCBCS", 0), sccs=_env_int("BHB_SCCS", 4 if b == 128 else 2), jpref=_env_int("BHB_JPREF", {32: 8, 64: 16}.get(b, 16)),
              dkmax=_env_int("BHB_DKMAX", 0), dkns=_env_int("BHB_DKNS", 128), dkck=_env_int("BHB_DKCK", 4 if b == 256 else 8), dkfl=_env_int("BHB_DKFL", 0),
              chunk=_env_int("BHB_CHUNK", 0), cstreams=_env_int("BHB_CSTREAMS", 1), b256tp=_env_int("BHB_B256TP", 0),
              dns=_dec_ns(1, n // b, b))
    return st


def _scb_cs(st, M, tj):
    # kernel SCB (b = 256 decode) cluster size: CS CTAs per 64-row tile, all clusters in one wave (one CTA per SM);
    # 0 = SCB does not fit in one wave (kernels R / RC are better then, logs bhb_scb1.*)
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


def _check_args(st, gu, h8, s):
    # host-side validation: every kernel assumes these (TMA maps, 16-byte vector loads/stores); raise instead of launching
    n = st["n"]
    if not (isinstance(gu, torch.Tensor) and isinstance(h8, torch.Tensor) and isinstance(s, torch.Tensor)):
        raise TypeError("blockhaar_b.run: gu, h8, s must be tensors")
    if not (gu.is_cuda and h8.is_cuda and s.is_cuda) or not (gu.device == h8.device == s.device):
        raise ValueError("blockhaar_b.run: gu, h8, s must be CUDA tensors on the same device")
    if gu.dtype != torch.bfloat16 or h8.dtype != C.F8 or s.dtype != torch.float32:
        raise TypeError(f"blockhaar_b.run: dtypes {gu.dtype}, {h8.dtype}, {s.dtype}; need bfloat16, float8_e4m3fn, float32")
    if gu.dim() != 2 or h8.dim() != 2 or s.numel() != 1:
        raise ValueError("blockhaar_b.run: gu, h8 must be 2-D and s must have one element")
    M = gu.shape[0]
    if M < 1 or tuple(gu.shape) != (M, 2 * n) or tuple(h8.shape) != (M, n):
        raise ValueError(f"blockhaar_b.run: shapes gu {tuple(gu.shape)}, h8 {tuple(h8.shape)}; need (M, {2 * n}), (M, {n}), M >= 1")
    if not (gu.is_contiguous() and h8.is_contiguous() and s.is_contiguous()):
        raise ValueError("blockhaar_b.run: gu, h8, s must be contiguous")
    if gu.data_ptr() % 16 or h8.data_ptr() % 16 or s.data_ptr() % 4:
        raise ValueError("blockhaar_b.run: gu and h8 must be 16-byte aligned, s 4-byte aligned")
    if M * 2 * n >= 2 ** 31:
        raise ValueError("blockhaar_b.run: M too large (32-bit row indexing)")
    for k in ("b1t", "b1p", "b2t", "b2n"):
        t = st[k]
        if t.device != gu.device or not t.is_contiguous() or t.data_ptr() % 16 or tuple(t.shape) != (st["b"], st["b"]):
            raise ValueError(f"blockhaar_b.run: transform matrix {k} invalid for this device")


def _two_pass_gt(st, gu, h8, s, M, H):
    # pass A: kernel GT (H = bf16(silu(gate @ B1) * (up @ B1)), 128-row tiles), pass B: kernel G (h8 = fp8(H @ B2 / s))
    if st["passes"] & 1:
        tj3 = st["tiles"].get(("gt", M))
        if tj3 is None:
            tj3 = st["tiles"][("gt", M)] = _choose_tile(M, st["nb"], st["jmax"], st["jpref"], rows=128)
        _load("gt").gt_run(gu, H, st["b1t"], M, tj3[0], tj3[1], 132)
    if st["passes"] & 2:
        tj = st["tiles"].get(M)
        if tj is None:
            tj = st["tiles"][M] = _choose_tile(M, st["nb"], st["jmax"], st["jpref"])
        st["ext"].split_run(gu, h8, s, st["b1p"], st["b2t"], H, tj[0], tj[1], *_split_cfg(M, st["n"], st["b"]), 132, 2)


def _two_pass_chunked(st, gu, h8, s, M):
    # the two passes in chunks of `chunk` tokens, so that H (chunk x n BF16) stays in L2 between pass A and pass B
    # instead of going through HBM. cstreams = 2: pass B of chunk c runs on a side stream, overlapping pass A of chunk
    # c + 1 (two H buffers; pass A of chunk c + 2 waits for pass B of chunk c).
    ch, dev = st["chunk"], gu.device
    nbuf = 2 if st["cstreams"] == 2 else 1
    Hs = []
    for i in range(nbuf):
        key = ("chunk", ch, i)
        if key not in st["scratch"]:
            st["scratch"][key] = torch.empty(ch, st["n"], device=dev, dtype=torch.bfloat16)
        Hs.append(st["scratch"][key])
    if nbuf == 1:
        for r0 in range(0, M, ch):
            r1 = min(M, r0 + ch)
            _two_pass_gt(st, gu[r0:r1], h8[r0:r1], s, r1 - r0, Hs[0][:r1 - r0])
        return
    main = torch.cuda.current_stream(dev)
    if "side" not in st:
        st["side"] = torch.cuda.Stream(device=dev)
    side, ev = st["side"], st.setdefault("events", {})
    def event(k):
        if k not in ev:
            ev[k] = torch.cuda.Event()
        return ev[k]
    side.wait_stream(main)
    for c, r0 in enumerate(range(0, M, ch)):
        r1 = min(M, r0 + ch)
        H = Hs[c % 2][:r1 - r0]
        if c >= 2:
            main.wait_event(event(("B", c - 2)))
        p = st["passes"]
        st["passes"] = p & 1
        _two_pass_gt(st, gu[r0:r1], h8[r0:r1], s, r1 - r0, H)
        event(("A", c)).record(main)
        side.wait_event(event(("A", c)))
        st["passes"] = p & 2
        with torch.cuda.stream(side):
            _two_pass_gt(st, gu[r0:r1], h8[r0:r1], s, r1 - r0, H)
        st["passes"] = p
        event(("B", c)).record(side)
    main.wait_stream(side)


def run(st, gu, h8, s):
    _check_args(st, gu, h8, s)
    M = h8.shape[0]
    b = st["b"]
    if b <= 128 and M <= st["sdmax"]:
        _load("dec").sd_run(gu, h8, s, st["b1t"], st["b2t"])
        return
    if b > 128 and M <= st["dkmax"]:                                    # kernel DK: split-K over CK-CTA clusters
        tj = st["tiles"].get(M)
        if tj is None:
            tj = st["tiles"][M] = _choose_tile(M, st["nb"], st["jmax"], st["jpref"])
        _load("dk").dk_run(gu, h8, s, st["b1t"], st["b2n"], _scratch(st, M, gu.device), tj[0], tj[1], st["dkns"],
                           st["dkck"], st["passes"], st["dkfl"])
        return
    if b > 128 and (M <= st["dmax"] if st["dmax"] >= 0 else -(-M * st["nb"] // 16) <= _D_ROWTILES[b]):
        _load("dec").dec_run(gu, h8, s, st["b1t"], st["b2n"], _scratch(st, M, gu.device), *st["dns"])
        return
    tj = st["tiles"].get(M)
    if tj is None:
        tj = st["tiles"][M] = _choose_tile(M, st["nb"], st["jmax"], st["jpref"])
    if b in (64, 128) and M <= st["scmax"]:
        _load("sc").sc_run(gu, h8, s, st["b1t"], st["b2t"], tj[0], tj[1], st["sccs"])
    elif b in (64, 128) and M <= st["snmax"]:
        _load("sn").sn_run(gu, h8, s, st["b1t"], st["b2t"], tj[0], tj[1], 132)
    elif b == 256 and M <= st["scbmax"] and _scb_cs(st, M, tj):
        _load("scb").scb_run(gu, h8, s, st["b1t"], st["b2t"], tj[0], tj[1], _scb_cs(st, M, tj))
    elif b <= 128:
        st["ext"].small_run(gu, h8, s, st["b1t"], st["b2t"], tj[0], tj[1], 132, st["sfl"], st["ncw"])
    elif b == 256 and st["b256tp"] and M >= st["gtmin"]:               # experiment: two-pass GT + G (chunked if set)
        if st["chunk"] and M > st["chunk"]:
            _two_pass_chunked(st, gu, h8, s, M)
        else:
            _two_pass_gt(st, gu, h8, s, M, _scratch(st, M, gu.device))
    elif b == 256 and M >= st["rcmin"] and st["mode"] == "auto":
        tj2 = st["tiles"].get(("rc", M))
        if tj2 is None:
            tj2 = st["tiles"][("rc", M)] = _choose_tile(M, st["nb"], st["jmax"], st["jpref"], rows=128)
        if st["rcskew"] >= 0:
            _load("rc2").rc2_run(gu, h8, s, st["b1t"], st["b2t"], tj2[0], tj2[1], 132, st["rcskew"], st["rcyov"])
        else:
            _load("rc").rc_run(gu, h8, s, st["b1t"], st["b2t"], tj2[0], tj2[1], 132)
    elif b == 256 and st["mode"] == "p":
        _load("p").p256_run(gu, h8, s, st["b1t"], st["b2t"], tj[0], tj[1], 44)
    elif b == 256 and st["mode"] != "split":
        st["ext"].r256_run(gu, h8, s, st["b1t"], st["b2t"], tj[0], tj[1], 132, st["pf"])
    else:
        if b == 512 and M >= st["grmin"]:                              # kernel GR for the passes in BHB_GRP
            gp = st["passes"] & st["grp"]
            if gp:
                _load("gr").gr_run(gu, h8, s, st["b1p"], st["b2t"], _scratch(st, M, gu.device), tj[0], tj[1], 128, 128,
                                   132, gp)
            if st["passes"] & ~gp & 2:
                st["ext"].split_run(gu, h8, s, st["b1p"], st["b2t"], _scratch(st, M, gu.device), tj[0], tj[1],
                                    *_split_cfg(M, st["n"], b), 132, 2)
            return
        if b >= 512 and M >= st["gtmin"]:                              # pass A: kernel GT, pass B: kernel G
            if st["chunk"] and M > st["chunk"]:
                _two_pass_chunked(st, gu, h8, s, M)
            else:
                _two_pass_gt(st, gu, h8, s, M, _scratch(st, M, gu.device))
            return
        cfg = _split_cfg(M, st["n"], b)
        if st["gs"] and b >= 512 and cfg[1] == 2:                      # pass A with kernel GS, pass B with kernel G
            H = _scratch(st, M, gu.device)
            if st["passes"] & 1:
                _load("gs").gs_run(gu, H, st["b1p"], M, tj[0], tj[1], 132)
            st["ext"].split_run(gu, h8, s, st["b1p"], st["b2t"], H, tj[0], tj[1], *cfg, 132, st["passes"] & 2)
            return
        if cfg[1] == 32:                                                 # ping-pong + 2-CTA clusters with B multicast
            _load("mc").split_mc_run(gu, h8, s, st["b1p"], st["b2t"], _scratch(st, M, gu.device), tj[0], tj[1],
                                     cfg[0], cfg[2], 132, st["passes"])
        else:
            st["ext"].split_run(gu, h8, s, st["b1p"], st["b2t"], _scratch(st, M, gu.device), tj[0], tj[1], *cfg, 132,
                                st["passes"])

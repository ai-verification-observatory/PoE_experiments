"""fusedblock_p: FP8 gate/up GEMM + block-Haar transform as two chained kernels with programmatic dependent launch (PDL).

Kernel 1 (persistent TMA + wgmma FP8 GEMM, own work schedule in block order) writes raw FP32 gate|up per block to an
L2-resident workspace and bumps a per-block counter; kernel 2 (cluster transform) is launched with the programmatic
stream serialization attribute, loads its B1/B2 slices while kernel 1 streams, waits per block (bounded), applies
U, FP32 SiLU, V and the FP8 cast. "id" is the same GEMM with SiLU * up / s fused in its epilogue (no transform).
See the header of fusedblock_p_kernels.cu.
"""
import os
import torch
from hidden_kernels import common as C
from hidden_kernels import fusedblock_p_bhb as BHB

HERE = os.path.dirname(os.path.abspath(__file__))
VARIANTS = ["id", "b256", "b512", "b1024"]
GEMM_CFGS = {2: (128, 4), 3: (128, 6), 5: (128, 8), 6: (128, 5)}   # BN256 configs (0, 1, 4) retired 18:20
GEMM_DEFAULT = {"id": 3, "b256": 3, "b512": 3, "b1024": 3}                      # GEMM config per variant (SMEM left for kernel 2)
XFORMP_CFGS = {(256, 32, 16), (256, 32, 32), (256, 64, 16), (512, 32, 16)}       # id -> (BN, stages); keep in sync with host .cu
XFORM_CFGS = {(256, 32, 16)}                                   # v1 transform (retired, kept for reference)
MAX_M = 256
_EXT = None


def _env_int(name, default):
    v = os.environ.get(name)
    return int(v) if v else default


def _gen_wgmma(Ns=(128, 256)):
    # wgmma m64nNk32 e4m3 x e4m3 -> f32, A and B from shared memory (descriptors), scale-d predicate
    out = ["namespace fbp {",
           "template <int N> __device__ __forceinline__ void wgmma_f8(float* d, uint64_t da, uint64_t db, int sc);",
           "template <int N> __device__ __forceinline__ void fence_acc(float* d);"]
    for N in Ns:
        r = N // 2
        dl = ", ".join(f"%{i}" for i in range(r))
        outs = ", ".join(f'"+f"(d[{i}])' for i in range(r))
        out.append(
            f'template <> __device__ __forceinline__ void wgmma_f8<{N}>(float* d, uint64_t da, uint64_t db, int sc) {{\n'
            f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{r + 2}, 0;\\n"\n'
            f'    "wgmma.mma_async.sync.aligned.m64n{N}k32.f32.e4m3.e4m3 {{{dl}}}, %{r}, %{r + 1}, p, 1, 1;\\n}}\\n"\n'
            f'    : {outs} : "l"(da), "l"(db), "r"(sc));\n}}')
        out.append(
            f'template <> __device__ __forceinline__ void fence_acc<{N}>(float* d) {{\n'
            f'  asm volatile("" : {outs} :: "memory");\n}}')
    out.append("}  // namespace fbp")
    return "\n".join(out)


_CPP = r'''
int64_t gemm_run(torch::Tensor x8, torch::Tensor w8p, torch::Tensor work, torch::Tensor woff, torch::Tensor ws,
                 torch::Tensor h8, torch::Tensor sx, torch::Tensor sw, torch::Tensor s, torch::Tensor tcnt,
                 torch::Tensor bcnt, torch::Tensor err, int64_t M, int64_t b, int64_t cfg, int64_t mode, int64_t grid,
                 int64_t KS, int64_t nout, int64_t qoff);
std::vector<int64_t> gemm_query(int64_t cfg, int64_t mode);
int64_t xform_run(torch::Tensor ws, torch::Tensor h8, torch::Tensor b1t, torch::Tensor b2t, torch::Tensor sx,
                  torch::Tensor sw, torch::Tensor s, torch::Tensor bcnt, torch::Tensor dcnt, torch::Tensor err,
                  int64_t M, int64_t B, int64_t NC, int64_t TM, int64_t target, int64_t pdl);
std::vector<int64_t> xform_query(int64_t B, int64_t NC, int64_t TM);
int64_t xformp_run(torch::Tensor ws, torch::Tensor h8, torch::Tensor b1t, torch::Tensor b2t, torch::Tensor sx,
                   torch::Tensor sw, torch::Tensor s, torch::Tensor bcnt, torch::Tensor dcnt, torch::Tensor err,
                   int64_t M, int64_t B, int64_t NC, int64_t TM, int64_t target, int64_t Q, int64_t pdl,
                   int64_t dbg);
std::vector<int64_t> xformp_query(int64_t B, int64_t NC, int64_t TM, int64_t extra);
int64_t set_carveout(int64_t pct);
int64_t dflow_run(torch::Tensor gu, torch::Tensor b1t, torch::Tensor b2n, torch::Tensor H, torch::Tensor h8,
                  torch::Tensor s, torch::Tensor bcnt, int64_t btarget, torch::Tensor rtcnt, torch::Tensor dcnt,
                  torch::Tensor err, int64_t M, int64_t B, int64_t NS, int64_t pdl);
'''


def _ext():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load_inline
        krot = _env_int("FBP_KROT", 0)
        tag = "_v2" + (f"_k{krot}" if krot else "")
        bd = f"{HERE}/build/fusedblock_p/v1" + tag
        os.makedirs(bd, exist_ok=True)
        k = open(f"{HERE}/fusedblock_p_kernels.cu").read().replace("// @@WGMMA@@", _gen_wgmma())
        src = k + "\n" + open(f"{HERE}/fusedblock_p_host.cu").read()
        src = f"#define KROT {krot}\n" + src
        _EXT = load_inline("fbp_v1" + tag, cpp_sources=_CPP, cuda_sources=src,
                           functions=["gemm_run", "gemm_query", "xform_run", "xform_query", "xformp_run",
                                      "xformp_query", "dflow_run", "set_carveout"],
                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo"]
                           + (["-Xptxas", "-v"] if os.environ.get("FBP_VERBOSE") else []),
                           build_directory=bd, verbose=bool(os.environ.get("FBP_VERBOSE")))
    return _EXT


def _work_range(t0, t1, KS, G, chunk):
    # the schedule of _work over tiles [t0, t1) (tile indices offset by t0)
    flat, off, mm = _work(t1 - t0, KS, G, chunk)
    return [(t + t0, a, z, w) for (t, a, z, w) in flat], off, mm


def _work(T, KS, G, chunk, tail_tiles=0, tail_chunk=10):
    # Static schedule: the (tile, K-step) sequence in tile (= block) order, dealt round-robin in chunks of `chunk` K-steps
    # while a full round remains; the remainder is spread evenly (contiguous runs) over all G CTAs. So every CTA streams
    # floor or ceil(T * KS / G) K-steps, and all CTAs move through the blocks together. Pieces never cross a tile.
    # tail_tiles > 0: the last tail_tiles tiles are dealt in chunks of tail_chunk K-steps instead (more, smaller
    # pieces at the end: fewer blocks complete in the final burst, at the cost of split-K atomics for those tiles)
    N = T * KS
    split = (T - tail_tiles) * KS
    lists = [[] for _ in range(G)]
    pos = 0

    def assign(cta, a, z):
        while a < z:
            t = a // KS
            k0 = a - t * KS
            k1 = min(KS, k0 + (z - a))
            lists[cta].append((t, k0, k1, 0))
            a += k1 - k0

    while True:
        C_ = chunk if pos + G * chunk <= split else tail_chunk
        if N - pos < G * C_:
            break
        for cta in range(G):
            assign(cta, pos, pos + C_)
            pos += C_
    R = N - pos
    for cta in range(G):
        sz = R // G + (1 if cta < R % G else 0)
        assign(cta, pos, pos + sz)
        pos += sz
    assert pos == N
    cover = [0] * N                                   # host-side proof: every (tile, K-step) exactly once, in range
    for lst in lists:
        for (t, k0, k1, _) in lst:
            assert 0 <= t < T and 0 <= k0 < k1 <= KS
            for k in range(k0, k1):
                cover[t * KS + k] += 1
    assert all(v == 1 for v in cover)
    flat = [e for lst in lists for e in lst]
    off = [0]
    for lst in lists:
        off.append(off[-1] + len(lst))
    steps = [sum(k1 - k0 for (_, k0, k1, _) in lst) for lst in lists]
    return flat, off, (min(steps), max(steps))


def _parse(variant):
    # public variants (VARIANTS) plus diagnostic aliases: <base>[_nopdl][_g<cfg>][_ch<chunk>], base in VARIANTS
    parts = variant.split("_")
    base = parts[0]
    if base not in VARIANTS:
        raise ValueError(f"fusedblock_p: unknown variant {variant}")
    opts = dict(pdl=_env_int("FBP_PDL", 1), gcfg=_env_int("FBP_GEMM_CFG", GEMM_DEFAULT[base]),
                chunk=_env_int("FBP_CHUNK", 40), xv=_env_int("FBP_XV", 3), nc=_env_int("FBP_NC", 32),
                tl=_env_int("FBP_TL", 0), tc=_env_int("FBP_TC", 10), tlm=_env_int("FBP_TLM", 16))
    if base == "b1024":
        opts["xv"] = 3                                # only kernel 2 = blockhaar_b covers b = 1024
    for o in parts[1:]:
        if o == "nopdl":
            opts["pdl"] = 0
        elif o == "gemmonly":                         # diagnostic: GEMM kernel only (output invalid, timing only)
            opts["gemmonly"] = 1
        elif o.startswith("g") and o[1:].isdigit():
            opts["gcfg"] = int(o[1:])
        elif o.startswith("ch") and o[2:].isdigit():
            opts["chunk"] = int(o[2:])
        elif o.startswith("xv") and o[2:].isdigit():          # kernel 2: 1 per-block CTAs, 2 persistent, 3 blockhaar_b,
                                                              # 4 flag-driven dataflow kernel-D passes
            opts["xv"] = int(o[2:])
        elif o.startswith("nc") and o[2:].isdigit():          # columns per transform CTA (v2)
            opts["nc"] = int(o[2:])
        elif o.startswith("tl") and o[2:].isdigit():          # GEMM tail schedule: last N tiles in small chunks
            opts["tl"] = int(o[2:])
        elif o.startswith("tc") and o[2:].isdigit():          # ... of this many K-steps
            opts["tc"] = int(o[2:])
        elif o.startswith("tlm") and o[3:].isdigit():         # ... used for M <= this
            opts["tlm"] = int(o[3:])
        elif o.startswith("ns") and o[2:].isdigit():          # kernel D column slice (dataflow), default _dec_ns
            opts["ns"] = int(o[2:])
        elif o.startswith("d") and o[1:].isdigit():           # xv3: blockhaar_b kernel D for M <= this (default 0)
            opts["dmax"] = int(o[1:])
        elif o.startswith("evl") and o[3:].isdigit():         # MODE 2 gu stores evict_last for M >= this
            opts["evlm"] = int(o[3:])
        elif o in ("nod", "scbw", "coop"):                     # xv3 dispatch options (see fusedblock_p_bhb.run)
            opts[o] = 1
        elif o.startswith("tpm") and o[3:].isdigit():         # two-phase call (xv3) for M >= this (0: off)
            opts["tpm"] = int(o[3:])
        elif o.startswith("tpa") and o[3:].isdigit():         # two-phase: SMs (grid cap) of transform A
            opts["tpa"] = int(o[3:])
        elif o.startswith("tpg") and o[3:].isdigit():         # two-phase: CTAs of GEMM B
            opts["tpg"] = int(o[3:])
        elif o.startswith("jmax") and o[4:].isdigit():
            opts["jmax"] = int(o[4:])
        elif o.startswith("mc") and o[2:].isdigit():
            opts["mc"] = int(o[2:])
        else:
            raise ValueError(f"fusedblock_p: unknown variant option {o}")
    return base, opts


def setup(key, variant, W8):
    base, opts = _parse(variant)
    if key not in C.MODELS:
        raise ValueError("fusedblock_p: unknown model")
    d, n = C.MODELS[key]["d"], C.MODELS[key]["n"]
    if (not isinstance(W8, torch.Tensor) or not W8.is_cuda or W8.dtype != C.F8 or tuple(W8.shape) != (2 * n, d)
            or not W8.is_contiguous() or W8.data_ptr() % 16):
        raise ValueError("fusedblock_p: W8 must be a contiguous, 16-byte aligned CUDA FP8 [2n, d] tensor")
    if d % 128:
        raise ValueError("fusedblock_p: d must be a multiple of 128")
    dev = W8.device
    ext = _ext()
    b = 0 if base == "id" else int(base[1:])
    gcfg = opts["gcfg"]
    if gcfg not in GEMM_CFGS:
        raise ValueError("fusedblock_p: unknown GEMM config")
    BN, ST = GEMM_CFGS[gcfg]
    HALF = BN // 2
    if n % HALF or (b and b % HALF):
        raise ValueError("fusedblock_p: tile does not divide the block")
    KS, T = d // 128, 2 * n // BN
    G = torch.cuda.get_device_properties(dev).multi_processor_count
    chunk = opts["chunk"]
    mode = 1 if not b else 2 if opts["xv"] in (3, 4) else 0
    q = list(ext.gemm_query(gcfg, mode))
    if q[0] != 0 or q[2] != 0 or q[5] < 1:
        raise RuntimeError(f"fusedblock_p: GEMM resource check failed (err, regs, local, static smem, dyn smem, "
                           f"blocks/SM) = {q}")
    flat, off, (smin, smax) = _work(T, KS, G, chunk)
    tl = min(opts["tl"], T)
    flat_t, off_t, (tmin, tmax) = _work(T, KS, G, chunk, tl, opts["tc"]) if tl else (flat, off, (smin, smax))
    # fixed row permutation of W8 (no rotation): tile t = [gate rows | up rows] of neurons t*HALF .. (t+1)*HALF-1
    W8p = W8.reshape(2, n // HALF, HALF, d).permute(1, 0, 2, 3).contiguous().reshape(2 * n, d)
    st = dict(key=key, variant=variant, d=d, n=n, b=b, BN=BN, ST=ST, gcfg=gcfg, mode=mode, KS=KS, T=T, G=G,
              W8p=W8p, work=torch.tensor(flat, dtype=torch.int32, device=dev).reshape(-1, 4).contiguous(),
              woff=torch.tensor(off, dtype=torch.int32, device=dev),
              work_t=torch.tensor(flat_t, dtype=torch.int32, device=dev).reshape(-1, 4).contiguous(),
              woff_t=torch.tensor(off_t, dtype=torch.int32, device=dev), tlm=opts["tlm"] if tl else 0,
              ws=torch.zeros(64 * 2 * n, dtype=torch.float32, device=dev),
              tcnt=torch.zeros(T, dtype=torch.int32, device=dev),
              dcnt=torch.zeros(4, dtype=torch.int32, device=dev),
              err=torch.zeros(4, dtype=torch.int32, device=dev),
              pdl=opts["pdl"], gemmonly=opts.get("gemmonly", 0), per_token=False,
              evlm=opts.get("evlm", _env_int("FBP_EVLM", 32)))
    info = dict(pdl=opts["pdl"], gemm=dict(BN=BN, stages=ST, chunk=chunk, steps_per_cta=(smin, smax), regs=q[1],
                                            smem=q[4], tail=(tl, opts["tc"], opts["tlm"], tmin, tmax)))
    if b:
        nb = n // b
        B1, B2 = C.haar(b, 10 + b), C.haar(b, 20 + b)
        xv = opts["xv"]
        NC = 32 if xv == 1 else opts["nc"]
        st.update(U=("block", B1), V=("block", B2), nb=nb, NC=NC, target=(b // HALF) * KS, xv=xv,
                  b1t=B1.t().contiguous().to(torch.bfloat16), b2t=B2.t().contiguous().to(torch.bfloat16),
                  bcnt=torch.zeros(nb, dtype=torch.int32, device=dev))
        xq = {}
        if xv == 3:
            st["bhb"] = BHB.setup(b, n, B1, B2, dev, pdl=opts["pdl"])
            st["bhb"]["dmax"] = opts.get("dmax", _env_int("FBP_DMAX", 0))
            for k_ in ("nod", "scbw", "coop", "jmax", "mc"):
                if k_ in opts:
                    st["bhb"][k_] = opts[k_]
            tpm = opts.get("tpm", _env_int("FBP_TPM", 0))
            if tpm:
                # two-phase call for M >= tpm: GEMM-A (blocks [0, nb/2), all SMs) -> transform-A on a side stream,
                # capped at tpa SMs || GEMM-B (other blocks, tpg CTAs) -> transform-B; each phase is a contiguous
                # sub-problem (own gu / h8 buffers), h8 assembled with strided copies
                nbA = nb // 2
                nA, nB = nbA * b, n - nbA * b
                tA = nA // HALF
                GB = opts.get("tpg", 100)
                fa, oa, _ = _work_range(0, tA, KS, G, chunk)
                fb, ob, _ = _work_range(tA, T, KS, GB, chunk)
                stA = BHB.setup(b, nA, B1, B2, dev, pdl=opts["pdl"])
                stB = BHB.setup(b, nB, B1, B2, dev, pdl=opts["pdl"])
                stA["grid_max"] = opts.get("tpa", 32)
                st["tp"] = dict(
                    M=tpm, nA=nA, nB=nB, GB=GB, stA=stA, stB=stB, side=torch.cuda.Stream(device=dev),
                    workA=torch.tensor(fa, dtype=torch.int32, device=dev).reshape(-1, 4).contiguous(),
                    woffA=torch.tensor(oa, dtype=torch.int32, device=dev),
                    workB=torch.tensor(fb, dtype=torch.int32, device=dev).reshape(-1, 4).contiguous(),
                    woffB=torch.tensor(ob, dtype=torch.int32, device=dev),
                    guA=torch.empty((64, 2 * nA), dtype=torch.bfloat16, device=dev),
                    guB=torch.empty((64, 2 * nB), dtype=torch.bfloat16, device=dev),
                    h8A=torch.empty((64, nA), dtype=C.F8, device=dev),
                    h8B=torch.empty((64, nB), dtype=C.F8, device=dev))
            st["gu"] = torch.empty((64, 2 * n), dtype=torch.bfloat16, device=dev)
        elif xv == 4:
            st["gu"] = torch.empty((64, 2 * n), dtype=torch.bfloat16, device=dev)
            st["H"] = torch.empty((64 * n,), dtype=torch.bfloat16, device=dev)
            st["rtcnt"] = torch.zeros(((64 * nb + 15) // 16,), dtype=torch.int32, device=dev)
            st["b2n"] = B2.t().contiguous().to(torch.bfloat16)
            st["target4"] = b // HALF                 # GEMM tiles per block
            st["ns_force"] = opts.get("ns", 0)
        elif xv == 1:
            for TM in (16, 32, 64):
                if (b, NC, TM) not in XFORM_CFGS:
                    raise NotImplementedError(f"fusedblock_p: no transform config for b={b}")
                r = list(ext.xform_query(b, NC, TM))
                if r[0] != 0 or r[2] != 0 or r[5] < 1:
                    raise RuntimeError(f"fusedblock_p: transform resource check failed for b={b} TM={TM} (err, "
                                       f"regs, local, static smem, dyn smem, max clusters, P) = {r}")
                xq[TM] = dict(regs=r[1], smem=r[4], clusters=r[5], P=r[6])
        else:
            extra = q[4] + 2048                       # SMEM of the co-resident GEMM CTA (+ reserved)
            for TM in (16, 32):
                if (b, NC, TM) not in XFORMP_CFGS:
                    continue
                r = list(ext.xformp_query(b, NC, TM, extra))
                if r[0] != 0 or r[2] != 0 or r[4] < 1:
                    raise RuntimeError(f"fusedblock_p: transform resource check failed for b={b} NC={NC} TM={TM} "
                                       f"(err, regs, local, smem, clusters, co-resident clusters, P) = {r}")
                Q = min(nb, r[5] if r[5] >= 1 else r[4])
                xq[TM] = dict(regs=r[1], smem=r[3], clusters=r[4], coresident=r[5], P=r[6], Q=Q)
            if 16 not in xq:
                raise NotImplementedError(f"fusedblock_p: no persistent transform config for b={b} NC={NC}")
        st["xq"] = xq
        info["xform"] = dict(version=xv, NC=NC, cfgs=xq)
    else:
        st.update(U=("identity",), V=("identity",), nb=0, bcnt=torch.zeros(1, dtype=torch.int32, device=dev))
    st["info"] = info
    print(f"fusedblock_p setup {key} {variant}: {info}", flush=True)
    return st


def _validate(st, x8, h8, sx, sw, s):
    if not all(isinstance(t, torch.Tensor) for t in (x8, h8, sx, sw, s)):
        raise TypeError("fusedblock_p: x8, h8 and the scales must be tensors")
    M = x8.shape[0] if x8.dim() == 2 else 0
    if not (1 <= M <= MAX_M) or tuple(x8.shape) != (M, st["d"]) or tuple(h8.shape) != (M, st["n"]):
        raise ValueError(f"fusedblock_p: expected x8 [M, d], h8 [M, n] with 1 <= M <= {MAX_M}")
    if x8.dtype != C.F8 or h8.dtype != C.F8:
        raise TypeError("fusedblock_p: x8 and h8 must be float8_e4m3fn")
    dev = st["W8p"].device
    if (x8.device != dev or h8.device != dev or not x8.is_contiguous() or not h8.is_contiguous()
            or x8.data_ptr() % 16 or h8.data_ptr() % 16):
        raise ValueError("fusedblock_p: x8 / h8 device, contiguity or 16-byte alignment")
    for t in (sx, sw, s):
        if t.device != dev or t.dtype != torch.float32 or t.numel() != 1 or not t.is_contiguous() or t.data_ptr() % 4:
            raise ValueError("fusedblock_p: scales must be contiguous 1-element float32 CUDA tensors")
    return M


def run(st, x8, h8, sx, sw, s):
    M = _validate(st, x8, h8, sx, sw, s)
    ext = _EXT
    b = st["b"]
    with torch.cuda.device(x8.device):
        for r0 in range(0, M, 64):                   # chunks of <= 64 tokens (one wgmma M tile)
            r1 = min(M, r0 + 64)
            mm = r1 - r0
            xs, hs = x8[r0:r1], h8[r0:r1]
            tp = st.get("tp")
            if tp is not None and b and st["xv"] == 3 and not st["gemmonly"] and mm >= tp["M"]:
                _run_two_phase(st, tp, xs, hs, sx, sw, s, mm)
                continue
            tail = mm <= st["tlm"]
            out = st["gu"][:mm] if st["mode"] == 2 else hs
            gb = b if (st["mode"] == 0 or (st["mode"] == 2 and st.get("xv") == 4)) else 0   # b > 0: block flags
            e = ext.gemm_run(xs, st["W8p"], st["work_t" if tail else "work"], st["woff_t" if tail else "woff"],
                             st["ws"], out, sx, sw, s, st["tcnt"], st["bcnt"], st["err"], mm, gb, st["gcfg"], st["mode"],
                             st["G"], -st["KS"] if (st["mode"] == 2 and mm >= st["evlm"]) else st["KS"], 0, 0)
            if e:
                raise RuntimeError(f"fusedblock_p: GEMM launch failed (CUDA error {e})")
            if b and not st["gemmonly"] and st["xv"] == 3:
                st["last_xform"] = BHB.run(st["bhb"], out, hs, s)
            elif b and not st["gemmonly"] and st["xv"] == 4:
                NS = st.get("ns_force") or BHB._dec_ns(mm, st["nb"], b)[0]
                e = ext.dflow_run(out, st["b1t"], st["b2n"], st["H"], hs, s, st["bcnt"], st["target4"], st["rtcnt"],
                                  st["dcnt"], st["err"], mm, b, NS, st["pdl"])
                if e:
                    raise RuntimeError(f"fusedblock_p: dataflow transform launch failed (CUDA error {e})")
            elif b and not st["gemmonly"] and st["xv"] == 1:
                TM = 16 if mm <= 16 else 32 if mm <= 32 else 64
                e = ext.xform_run(st["ws"], hs, st["b1t"], st["b2t"], sx, sw, s, st["bcnt"], st["dcnt"], st["err"],
                                  mm, b, st["NC"], TM, st["target"], st["pdl"])
                if e:
                    raise RuntimeError(f"fusedblock_p: transform launch failed (CUDA error {e})")
            elif b and not st["gemmonly"]:
                xq = st["xq"]                         # TM = 32 only when it is co-resident with the GEMM (or 16 is not)
                TM = 32 if (mm > 16 and 32 in xq and (xq[32]["coresident"] > 0 or xq[16]["coresident"] == 0)) else 16
                e = ext.xformp_run(st["ws"], hs, st["b1t"], st["b2t"], sx, sw, s, st["bcnt"], st["dcnt"], st["err"],
                                   mm, b, st["NC"], TM, st["target"], st["xq"][TM]["Q"], st["pdl"],
                                   st["dbg"].data_ptr() if st.get("dbg") is not None else 0)
                if e:
                    raise RuntimeError(f"fusedblock_p: transform launch failed (CUDA error {e})")


def _run_two_phase(st, tp, xs, hs, sx, sw, s, mm):
    ext = _EXT
    ks = -st["KS"] if mm >= st["evlm"] else st["KS"]
    nA, nB = tp["nA"], tp["nB"]
    main, side = torch.cuda.current_stream(), tp["side"]
    guA, guB, h8A, h8B = tp["guA"][:mm], tp["guB"][:mm], tp["h8A"][:mm], tp["h8B"][:mm]
    e = ext.gemm_run(xs, st["W8p"], tp["workA"], tp["woffA"], st["ws"], guA, sx, sw, s, st["tcnt"], st["bcnt"],
                     st["err"], mm, 0, st["gcfg"], 2, st["G"], ks, nA, 0)
    if e:
        raise RuntimeError(f"fusedblock_p: GEMM-A launch failed (CUDA error {e})")
    side.wait_stream(main)
    with torch.cuda.stream(side):
        BHB.run(tp["stA"], guA, h8A, s)
        hs[:, :nA].copy_(h8A)
    e = ext.gemm_run(xs, st["W8p"], tp["workB"], tp["woffB"], st["ws"], guB, sx, sw, s, st["tcnt"], st["bcnt"],
                     st["err"], mm, 0, st["gcfg"], 2, tp["GB"], ks, nB, nA)
    if e:
        raise RuntimeError(f"fusedblock_p: GEMM-B launch failed (CUDA error {e})")
    BHB.run(tp["stB"], guB, h8B, s)
    hs[:, nA:].copy_(h8B)
    main.wait_stream(side)


def error_flag(st):
    v = int(st["err"][0].item())
    if st.get("bhb") is not None:
        v |= int(any(BHB.timeout_flags(reset=True).values()))
    if v:                                             # a bounded wait timed out: restore the clean state
        st["err"].zero_(); st["ws"].zero_(); st["tcnt"].zero_(); st["bcnt"].zero_(); st["dcnt"].zero_()
        if "rtcnt" in st:
            st["rtcnt"].zero_()
    return bool(v)

"""fusedblock_p kernel 2, option "bhb": the decode transform kernels of blockhaar_b (2026-10-28), copied verbatim
on 2026-10-29 18:15 into fusedblock_p_bhb_*.cu (blockhaar_b.py SHA256 248befb7...), FP32 ex2/rcp SiLU (their default).
Borrowed: kernels D (dk_kernel, split-K two-pass decode), SCB (b = 256, 4-CTA cluster, DSMEM H exchange), R256,
G (split_run two-pass) / MC, their host launchers and their 32B decode dispatch (blockhaar_b.run).
Changes (edited copies): dk_kernel (kernel D), scb_kernel (SCB), r256_kernel (R256) and gemm_kernel (G: the B tiles of
its first S stages) issue their constant B loads before griddepcontrol.wait; kernel D reads gu / H with ld.global.cg;
at load time (text transforms):
  - every other __global__ kernel starts with griddepcontrol.wait (FBP_PDL_WAIT), so it may be launched early;
  - every <<<grid, block, smem, stream>>> launch becomes cudaLaunchKernelEx with the programmatic stream serialization
    attribute (bhb_pdl_launch), so the transform is a programmatic dependent launch of the GEMM (or of its own first
    pass) and its CTAs are scheduled while the GEMM drains;
  - build directory build/fusedblock_p/bhb_<part>, extension names fbp_bhb_<part>.
"""
import os, re, math
import torch
from hidden_kernels import common as C

HERE = os.path.dirname(os.path.abspath(__file__))
_exts = {}
PDL = int(os.environ.get("FBP_BHB_PDL", "1"))


def _gen_wgmma(Ns=(32, 64, 128, 256)):
    # copied from blockhaar_b.py: PTX wrappers for wgmma m64nNk16 BF16 (SS and RS)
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


_PDL_HDR = r'''
#include <utility>
#define FBP_PDL_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
namespace bhb {
static int g_pdl = 1;
template <typename... KArgs, typename... Args>
static void bhb_pdl_launch(void (*kern)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t st, Args&&... args) {
  static bool carve = false;                     // max shared-memory carveout (co-residence with the GEMM CTA)
  if (!carve) { carve = true; }
  cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid; cfg.blockDim = block; cfg.dynamicSmemBytes = smem; cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = g_pdl;
  cfg.attrs = at; cfg.numAttrs = 1;
  cudaError_t e = cudaLaunchKernelEx(&cfg, kern, std::forward<Args>(args)...);
  TORCH_CHECK(e == cudaSuccess, "bhb_pdl_launch: ", cudaGetErrorString(e));
}
}  // namespace bhb
'''


def _pdl_transform(src):
    # griddepcontrol.wait at the entry of every kernel; <<<...>>> launches -> bhb_pdl_launch(kernel, ...)
    out, pos = [], 0
    starts = [m.start() for m in re.finditer(r"__global__", src)] + [len(src)]
    for k, st0 in enumerate(starts[:-1]):
        brace = src.index("{", st0)
        if "FBP_PDL_WAIT" in src[brace:starts[k + 1]]:  # the kernel places its wait itself (after its prologue)
            continue
        out.append(src[pos:brace + 1]); out.append(" FBP_PDL_WAIT();"); pos = brace + 1
    out.append(src[pos:])
    src = "".join(out)
    src, k = re.subn(r"(\b[A-Za-z_]\w*(?:<[^<>;]*>)?)<<<([^;]*?)>>>\(", r"bhb_pdl_launch(\1, \2, ", src)
    return src, k


_PARTS = {
    "core": (["small.cu", "gemm.cu", "r256.cu"], "host.cu", r'''
void small_run(torch::Tensor gu, torch::Tensor h8, torch::Tensor s, torch::Tensor b1t, torch::Tensor b2t,
               int64_t T, int64_t J, int64_t grid_max, int64_t fl, int64_t ncw);
void split_run(torch::Tensor gu, torch::Tensor h8, torch::Tensor s, torch::Tensor b1p, torch::Tensor b2p,
               torch::Tensor H, int64_t T, int64_t J, int64_t bnA, int64_t nwgA, int64_t bnB, int64_t nwgB,
               int64_t grid_max, int64_t passes);
void r256_run(torch::Tensor gu, torch::Tensor h8, torch::Tensor s, torch::Tensor b1t, torch::Tensor b2t,
              int64_t T, int64_t J, int64_t grid_max, int64_t pf);
''', ["small_run", "split_run", "r256_run"]),
    "dec": (["dec.cu"], "host_dec.cu", r'''
void sd_run(torch::Tensor gu, torch::Tensor h8, torch::Tensor s, torch::Tensor b1t, torch::Tensor b2t);
void dec_run(torch::Tensor gu, torch::Tensor h8, torch::Tensor s, torch::Tensor b1t, torch::Tensor b2n, torch::Tensor H,
             int64_t ns1, int64_t ns2);
''', ["sd_run", "dec_run"]),
    "mc": (["gemm_mc.cu"], "host_mc.cu", r'''
void split_mc_run(torch::Tensor gu, torch::Tensor h8, torch::Tensor s, torch::Tensor b1p, torch::Tensor b2p,
                  torch::Tensor H, int64_t T, int64_t J, int64_t bnA, int64_t bnB, int64_t grid_max, int64_t passes);
''', ["split_mc_run"]),
    "scb": (["scb.cu"], "host_scb.cu", r'''
void scb_run(torch::Tensor gu, torch::Tensor h8, torch::Tensor s, torch::Tensor b1t, torch::Tensor b2t,
             int64_t T, int64_t J, int64_t cs);
''', ["scb_run"]),
}
_FLAG_DECL = "int64_t timeout_flag(int64_t reset);\n"


def _load(part, pdl=None):
    pdl = PDL if pdl is None else pdl
    key = (part, pdl)
    if key not in _exts:
        from torch.utils.cpp_extension import load_inline
        kern, host, cpp, funcs = _PARTS[part]
        rd = lambda f: open(f"{HERE}/fusedblock_p_bhb_{f}").read().replace("#pragma once", "")
        body, nl = _pdl_transform("\n".join([rd(f) for f in kern] + [rd("hostcommon.cuh"), rd(host)]))
        if nl == 0:
            raise RuntimeError(f"fusedblock_p_bhb: no launch rewritten in part {part}")
        src = "\n".join([rd("common.cuh"), _gen_wgmma(), "#include <ATen/cuda/CUDAContext.h>", _PDL_HDR, body])
        tag = part + ("" if pdl else "_nopdl")
        bd = f"{HERE}/build/fusedblock_p/bhb_{tag}"
        os.makedirs(bd, exist_ok=True)
        if not pdl:
            src = src.replace("static int g_pdl = 1;", "static int g_pdl = 0;")
        _exts[key] = load_inline(f"fbp_bhb_{tag}", cpp_sources=cpp + _FLAG_DECL, cuda_sources=src,
                                  functions=list(funcs) + ["timeout_flag"],
                                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo"],
                                  build_directory=bd, verbose=False)
    return _exts[key]


# ---- dispatch (copied from blockhaar_b.py, decode M <= 64 per call, b >= 256, defaults of its final configuration) ----
def _perm_cols(b):
    P = []
    for l in range(b):
        i, r = divmod(l, 8); c, e = divmod(r, 2)
        P.append(64 * (i // 8) + 16 * c + 2 * (i % 8) + e if b >= 64 else 8 * c + 2 * i + e)
    assert sorted(P) == list(range(b))
    return P


def _choose_tile(M, nb, jmax=64, jpref=16, rows=64):
    best = None
    for J in (64, 32, 16, 8, 4, 2, 1):
        if J > jmax: continue
        T = rows // J
        tiles = -(-M // T) * -(-nb // J)
        key = (tiles, abs(math.log2(J) - math.log2(jpref)), -J)
        if best is None or key < best[0]: best = (key, T, J)
    return best[1], best[2]


def _split_cfg(M, n, b):
    R = M * (n // b)
    if R >= 128 * 132: return (128, 2, 256, 2)
    if -(-R // 64) * (b // 128) < 64: return (64, 1, 64, 1)
    return (128, 22, 256, 2) if -(-R // 128) * (b // 256) >= 64 else (128, 22, 128, 1)


def _dec_ns(M, nb, b):
    ct = -(-M * nb // 16) * b
    ns = 8 if ct // 8 <= 160 else 16 if ct // 16 <= 320 else 32
    return (ns, ns)


_D_ROWTILES = {256: 7, 512: 8, 1024: 4}


def setup(b, n, B1, B2, device, pdl=None):
    pdl = PDL if pdl is None else pdl
    P = torch.tensor(_perm_cols(b), device=device)
    for part in ("core", "dec", "scb", "mc"):
        _load(part, pdl)
    if pdl and b >= 1024:
        _load("dec", 0)
    return dict(b=b, n=n, nb=n // b, pdl=pdl, H=torch.empty(64 * n, device=device, dtype=torch.bfloat16),
                b1t=B1.t().contiguous().to(torch.bfloat16),
                b1p=B1[:, P].t().contiguous().to(torch.bfloat16), b2t=B2[:, P].t().contiguous().to(torch.bfloat16),
                b2n=B2.t().contiguous().to(torch.bfloat16), tiles={}, scratch={})


def _scratch(st, M, device):
    # one buffer for every M <= 64 (allocated in setup: no allocation can happen under graph capture)
    if M > 64:
        raise ValueError("fusedblock_p_bhb: M > 64 per call")
    return st["H"][: M * st["n"]].view(M, st["n"])


def _scb_cs(st, M, tj):
    tiles = -(-M // tj[0]) * -(-st["nb"] // tj[1])
    return 4 if tiles * 4 <= 132 else 2 if tiles * 2 <= 132 else 0


def run(st, gu, h8, s):
    # gu: [M, 2n] BF16 contiguous (written by kernel 1), h8: [M, n] FP8; shapes are checked by the caller
    # options in st (fusedblock_p aliases; defaults = blockhaar_b's dispatch): nod (b256: no kernel D, i.e. SCB at M = 1),
    # jmax (tile J cap), scbw (b256 M >= 32: SCB with 2-CTA clusters in two waves instead of R256), coop (b >= 512,
    # M >= 32: split cfg (128, 2, 256, 2)), mc (b >= 512, M >= 32: 2-CTA cluster multicast passes, pass-B tile mc)
    M = h8.shape[0]
    b, nb = st["b"], st["nb"]
    use_d = -(-M * nb // 16) <= _D_ROWTILES[b] or M <= st.get("dmax", 0)
    if use_d and not (b == 256 and st.get("nod")):                       # kernel D (two split-K passes)
        # b = 1024: no PDL for D (its co-resident CTAs would prefetch ~8 MB of B slices while the GEMM streams: t22)
        pdl = st["pdl"] and b < 1024
        _load("dec", pdl).dec_run(gu, h8, s, st["b1t"], st["b2n"], _scratch(st, M, gu.device), *_dec_ns(M, nb, b))
        return "D"
    tj = st["tiles"].get(M)
    if tj is None:
        tj = st["tiles"][M] = _choose_tile(M, nb, jmax=st.get("jmax", 64))
    if b == 256 and _scb_cs(st, M, tj):
        _load("scb", st["pdl"]).scb_run(gu, h8, s, st["b1t"], st["b2t"], tj[0], tj[1], _scb_cs(st, M, tj))
        return "SCB"
    if b == 256 and st.get("scbw") and M >= 32:
        _load("scb", st["pdl"]).scb_run(gu, h8, s, st["b1t"], st["b2t"], tj[0], tj[1], 2)
        return "SCB2w"
    if b == 256:
        _load("core", st["pdl"]).r256_run(gu, h8, s, st["b1t"], st["b2t"], tj[0], tj[1], st.get("grid_max", 132), 0)
        return "R256"
    cfg = _split_cfg(M, st["n"], b)
    if st.get("coop") and M >= 32:
        cfg = (128, 2, 256, 2)
    if st.get("mc") and M >= 32:
        _load("mc", st["pdl"]).split_mc_run(gu, h8, s, st["b1p"], st["b2t"], _scratch(st, M, gu.device), tj[0], tj[1],
                                            128, st["mc"], 132, 3)
        return "MC"
    if cfg[1] == 32:
        _load("mc", st["pdl"]).split_mc_run(gu, h8, s, st["b1p"], st["b2t"], _scratch(st, M, gu.device), tj[0], tj[1],
                                 cfg[0], cfg[2], 132, 3)
        return "MC"
    _load("core", st["pdl"]).split_run(gu, h8, s, st["b1p"], st["b2t"], _scratch(st, M, gu.device), tj[0], tj[1], *cfg,
                                       st.get("grid_max", 132), 3)
    return "G"


def timeout_flags(reset=True):
    return {k: int(e.timeout_flag(int(reset))) for k, e in _exts.items()}

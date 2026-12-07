"""fusedblock_b: fused FP8 gate/up GEMM + block-Haar transform (U, SiLU*up, V, e4m3) with persistent thread-block
clusters and distributed shared memory (32B decode). Design: fusedblock_b_kernel.cu's header.

Interface (README.md): VARIANTS, setup(key, variant, W8) -> st, run(st, x8, h8, sx, sw, s), error_flag(st).
"""
import os, math, hashlib
import torch
from hidden_kernels import common as C

HERE = os.path.dirname(os.path.abspath(__file__))
VARIANTS = ["id", "b256", "b512", "b1024"]
D, N = 5120, 25600
SMEM_MAX = 232448

# variant -> kernel family: mode 0 identity, 1 transform with resident factors, 2 transform with streamed factors (ring
# of nts chunks); B block size (identity: unit of neurons per CTA step), CS cluster size, ncl clusters in the grid,
# mts: token tiles compiled (stages chosen to fill shared memory, capped at max_stages)
FAMILIES = {
    # identity: 100 CTAs x 4 units of 64 neurons, 6 x 17 KB stages (the measured optimum, 86.9 us at M=1)
    "id":       dict(mode=0, B=64,   CS=1,  ncl=100, nts=0, st=6, mts=(8, 16, 32, 64)),
    # b256: 25 clusters x 4 CTAs (R=64), factors resident; at M=64 a 2-chunk factor ring (GU buffer is 64 KB)
    "b256":     dict(mode=1, B=256,  CS=4,  ncl=25,  nts=0, st=6, mts=(8, 16, 32)),
    "b256@64":  dict(mode=2, B=256,  CS=4,  ncl=25,  nts=8, st=6, mts=(64,)),
    # b512: 13 clusters x 8 CTAs (R=64; at most 4 blocks per cluster), factor ring; M=64: two token passes
    "b512":     dict(mode=2, B=512,  CS=8,  ncl=13,  nts=8, st=6, mts=(8, 16, 32)),
    "b512@64":  dict(mode=2, B=512,  CS=8,  ncl=13,  nts=8, st=4, mts=(64,), hp64=2),
    # b1024: 13 clusters x 8 CTAs (R=128) for M <= 16; 7 clusters x 16 CTAs with two token passes for 32-token tiles
    "b1024":    dict(mode=2, B=1024, CS=8,  ncl=13,  nts=8, st=6, mts=(8, 16)),
    "b1024@32": dict(mode=2, B=1024, CS=16, ncl=7,   nts=8, st=6, mts=(32,), hp32=2),
}
MAX_STAGES = 8
W_INFLIGHT = 128 * 1024
_override = os.environ.get("FBB_FAMILIES")          # optional "name:key=val;..." overrides for experiments
if _override:
    for item in _override.split("|"):
        name, kv = item.split(":", 1)
        fam = dict(FAMILIES.get(name, FAMILIES["b256"]))
        for pair in kv.split(";"):
            k, v = pair.split("=")
            fam[k] = tuple(int(t) for t in v.split(",")) if k == "mts" else int(v)
        FAMILIES[name] = fam
        if name not in VARIANTS: VARIANTS.append(name)


def smem_bytes(mode, B, CS, MT, ST, nts, hp=1):
    R = B // CS; KC = B // 64
    stage = 128 * 128 + MT * 128          # weight tile [128 rows x 128 B] + x tile
    CH = R * 128
    tbuf = 0 if mode == 0 else (2 * KC * CH if mode == 1 else nts * CH)
    gu = 0 if mode == 0 else KC * 2 * (MT // hp) * 128
    h = KC * (MT // hp) * 128 if (mode != 0 and hp == 2) else 0   # H aliased into GU unless two token passes
    ntsb = nts if mode == 2 else 1
    nbar = 2 * ST + 2 * ntsb + 5
    return 1024 + ST * stage + tbuf + gu + h + nbar * 8


def stages_for(mode, B, CS, MT, nts, cap=None):
    st = 0
    for s in range(1, (cap or MAX_STAGES) + 1):
        if smem_bytes(mode, B, CS, MT, s, nts) <= SMEM_MAX: st = s
    return st


def _configs():
    # flat list of kernel instantiations (index = config id). Weight bytes in flight matter most (>= 128 KB per SM
    # streams at full rate, 3 stages of 33 KB lose 3-5 us): take the fewest stages giving >= W_INFLIGHT bytes of weight
    # tiles (at least 4), then the largest factor ring (mode 2) that still fits, at least 2 chunks.
    out = []
    for name in FAMILIES:
        if name.split("@")[0] not in VARIANTS: continue
        f = FAMILIES[name]
        mode, B, CS = f["mode"], f["B"], f["CS"]
        wtile = 128 * 128
        for MT in f["mts"]:
            hp = f.get(f"hp{MT}", 1)                 # transform passes per block at this token tile
            if hp > 1 and B // CS != 64: hp = 1         # token passes need one 64-neuron sub-block per CTA
            want = f.get("st") or max(4, -(-W_INFLIGHT // wtile))
            best = None
            for st in range(want, 1, -1):
                if mode == 2:
                    for nts in range(f["nts"], 1, -1):
                        if smem_bytes(mode, B, CS, MT, st, nts, hp) <= SMEM_MAX: best = (st, nts); break
                elif smem_bytes(mode, B, CS, MT, st, 0, hp) <= SMEM_MAX: best = (st, 0)
                if best: break
            if not best: continue
            st, nts = best
            out.append(dict(name=name, mode=mode, B=B, CS=CS, MT=MT, ST=st, nts=nts, hp=hp,
                            smem=smem_bytes(mode, B, CS, MT, st, nts, hp)))
    return out


def _gen_wgmma():
    out = []
    for N_ in (8, 16, 32, 64, 128):
        r = N_ // 2
        dl = ", ".join(f"%{i}" for i in range(r))
        outs = ", ".join(f'"+f"(d[{i}])' for i in range(r))
        out.append(
            f'template <> DEVI void wgmma_f8<{N_}>(float* d, uint64_t da, uint64_t db, int sc) {{\n'
            f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{r + 2}, 0;\\n"\n'
            f'    "wgmma.mma_async.sync.aligned.m64n{N_}k32.f32.e4m3.e4m3 {{{dl}}}, %{r}, %{r + 1}, p, 1, 1;\\n}}\\n"\n'
            f'    : {outs} : "l"(da), "l"(db), "r"(sc));\n}}')
        out.append(
            f'template <> DEVI void wgmma_bf<{N_}>(float* d, uint64_t da, uint64_t db, int sc) {{\n'
            f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{r + 2}, 0;\\n"\n'
            f'    "wgmma.mma_async.sync.aligned.m64n{N_}k16.f32.bf16.bf16 {{{dl}}}, %{r}, %{r + 1}, p, 1, 1, 0, 0;\\n}}\\n"\n'
            f'    : {outs} : "l"(da), "l"(db), "r"(sc));\n}}')
        out.append(f'template <> DEVI void fence_acc<{N_}>(float* d) {{ asm volatile("" : {outs} :: "memory"); }}')
    return "namespace fbb {\n" + "\n".join(out) + "\n}  // namespace fbb\n"


_HOST = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cudaTypedefs.h>
#include <vector>
namespace fbb {
static PFN_cuTensorMapEncodeTiled_v12000 encode_fn() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    void* p = nullptr;
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
    TORCH_CHECK(p != nullptr && q == cudaDriverEntryPointSuccess, "cuTensorMapEncodeTiled not available");
    fn = (PFN_cuTensorMapEncodeTiled_v12000)p;
  }
  return fn;
}
// row-major [rows][cols] uint8 (FP8) matrix, box [box_rows][128 B], 128-byte swizzle, zero fill out of bounds
static CUtensorMap map_u8(const void* ptr, uint64_t rows, uint64_t cols, uint32_t box_rows) {
  CUtensorMap m;
  cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)cols};
  cuuint32_t box[2] = {128u, box_rows};
  cuuint32_t es[2] = {1u, 1u};
  CUresult r = encode_fn()(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(ptr), dims, strides, box, es,
                           CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                           CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
  return m;
}
struct Entry { const void* fn; int mode, B, CS, MT, ST, NTS, smem; };
static const Entry TABLE[] = {
@@TABLE@@
};
static const int NCFG = sizeof(TABLE) / sizeof(TABLE[0]);

static cudaLaunchConfig_t make_cfg(const Entry& e, int ncl, cudaStream_t stream, cudaLaunchAttribute* attr) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(ncl * e.CS));
  cfg.blockDim = dim3(384);
  cfg.dynamicSmemBytes = (size_t)e.smem;
  cfg.stream = stream;
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = (unsigned)e.CS; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr; cfg.numAttrs = 1;
  return cfg;
}
}  // namespace fbb

// set attributes of config `cfg` and return {numRegs, localSizeBytes, max active clusters, max blocks per SM}
std::vector<int64_t> prepare(int64_t cfg, int64_t ncl) {
  using namespace fbb;
  TORCH_CHECK(cfg >= 0 && cfg < NCFG, "prepare: bad config");
  const Entry& e = TABLE[cfg];
  C10_CUDA_CHECK(cudaFuncSetAttribute(e.fn, cudaFuncAttributeMaxDynamicSharedMemorySize, e.smem));
  if (e.CS > 8) C10_CUDA_CHECK(cudaFuncSetAttribute(e.fn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
  cudaFuncAttributes a{};
  C10_CUDA_CHECK(cudaFuncGetAttributes(&a, e.fn));
  cudaLaunchAttribute attr[1];
  cudaLaunchConfig_t c = make_cfg(e, (int)ncl, 0, attr);
  int nclmax = 0, bpsm = 0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveClusters(&nclmax, e.fn, &c));
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bpsm, e.fn, 384, e.smem));
  return {(int64_t)a.numRegs, (int64_t)a.localSizeBytes, (int64_t)nclmax, (int64_t)bpsm, (int64_t)e.smem};
}

void launch(int64_t cfg, torch::Tensor Wp, torch::Tensor x8, torch::Tensor h8, torch::Tensor sx, torch::Tensor sw,
            torch::Tensor s, torch::Tensor timg, int64_t t0, int64_t mvalid, int64_t nb, int64_t ncl, torch::Tensor ts) {
  using namespace fbb;
  TORCH_CHECK(cfg >= 0 && cfg < NCFG, "launch: bad config");
  const Entry& e = TABLE[cfg];
  const int64_t M = x8.size(0);
  TORCH_CHECK(x8.dim() == 2 && x8.size(1) == D && h8.dim() == 2 && h8.size(0) == M && h8.size(1) == NN, "launch: shapes");
  TORCH_CHECK(Wp.dim() == 2 && Wp.size(0) == 2 * NN && Wp.size(1) == D && Wp.is_contiguous(), "launch: Wp");
  TORCH_CHECK(x8.is_contiguous() && h8.is_contiguous(), "launch: contiguity");
  TORCH_CHECK(((uintptr_t)Wp.data_ptr() % 16) == 0 && ((uintptr_t)x8.data_ptr() % 16) == 0 &&
              ((uintptr_t)h8.data_ptr() % 16) == 0, "launch: alignment");
  TORCH_CHECK(t0 >= 0 && t0 < M && mvalid >= 1 && mvalid <= e.MT && t0 + mvalid <= M, "launch: token tile");
  TORCH_CHECK(nb * e.B == NN && ncl >= 1 && ncl <= nb, "launch: blocks");
  if (e.mode != 0) {
    const int64_t R = e.B / e.CS;
    TORCH_CHECK(timg.numel() * timg.element_size() == (int64_t)e.CS * 2 * (e.B / 64) * R * 128 && timg.is_contiguous()
                && ((uintptr_t)timg.data_ptr() % 16) == 0, "launch: factor image");
  }
  const CUtensorMap tmW = map_u8(Wp.data_ptr(), (uint64_t)Wp.size(0), (uint64_t)D, 128u);
  const CUtensorMap tmX = map_u8(x8.data_ptr(), (uint64_t)M, (uint64_t)D, (uint32_t)e.MT);
  Params p;
  p.out = (uint8_t*)h8.data_ptr() + (size_t)t0 * NN;
  p.sx = sx.data_ptr<float>(); p.sw = sw.data_ptr<float>(); p.s = s.data_ptr<float>();
  p.timg = e.mode != 0 ? (const uint8_t*)timg.data_ptr() : nullptr;
  p.mvalid = (int)mvalid; p.nb = (int)nb; p.t0 = (int)t0; p.ncl = (int)ncl;
  p.ts = nullptr;
  if (ts.numel() > 0) {
    TORCH_CHECK(ts.scalar_type() == torch::kInt64 && ts.is_contiguous() && ts.numel() >= ncl * e.CS * 16, "launch: ts");
    p.ts = (unsigned long long*)ts.data_ptr();
  }
  cudaLaunchAttribute attr[1];
  cudaLaunchConfig_t c = make_cfg(e, (int)ncl, at::cuda::getCurrentCUDAStream(), attr);
  void* args[] = {(void*)&tmW, (void*)&tmX, (void*)&p};
  C10_CUDA_CHECK(cudaLaunchKernelExC(&c, e.fn, args));
}

int64_t err_flag(int64_t reset) {
  unsigned int v = 0;
  C10_CUDA_CHECK(cudaMemcpyFromSymbol(&v, fbb::g_fbb_err, sizeof(v)));
  if (reset) { const unsigned int z = 0; C10_CUDA_CHECK(cudaMemcpyToSymbol(fbb::g_fbb_err, &z, sizeof(z))); }
  return (int64_t)v;
}
'''
_CPP = r'''
#include <vector>
std::vector<int64_t> prepare(int64_t cfg, int64_t ncl);
void launch(int64_t cfg, torch::Tensor Wp, torch::Tensor x8, torch::Tensor h8, torch::Tensor sx, torch::Tensor sw,
            torch::Tensor s, torch::Tensor timg, int64_t t0, int64_t mvalid, int64_t nb, int64_t ncl, torch::Tensor ts);
int64_t err_flag(int64_t reset);
'''

_ext = None
_cfgs = None


def _load():
    global _ext, _cfgs
    if _ext is None:
        from torch.utils.cpp_extension import load_inline
        _cfgs = _configs()
        rows = []
        for c in _cfgs:
            rows.append(f'  {{(const void*)fbb_kernel<{c["mode"]}, {c["B"]}, {c["CS"]}, {c["MT"]}, {c["ST"]}, {c["nts"]}, {c["hp"]}>, '
                        f'{c["mode"]}, {c["B"]}, {c["CS"]}, {c["MT"]}, {c["ST"]}, {c["nts"]}, {c["smem"]}}},')
        kern = open(f"{HERE}/fusedblock_b_kernel.cu").read()
        # the wgmma specialisations must precede their use: place them before the kernel template
        marker = "template <int MODE, int B, int CS, int MT, int STAGES, int NTS, int HP>\n__global__"
        head, tail = kern.split(marker, 1)
        src = head + "}  // namespace fbb\n" + _gen_wgmma() + "namespace fbb {\n" + marker + tail + "\n" \
            + _HOST.replace("@@TABLE@@", "\n".join(rows))
        tag = hashlib.sha1(src.encode()).hexdigest()[:10]
        bd = f"{HERE}/build/fusedblock_b/{tag}"
        os.makedirs(bd, exist_ok=True)
        _ext = load_inline(f"fbb_{tag}", cpp_sources=_CPP, cuda_sources=src,
                           functions=["prepare", "launch", "err_flag"],
                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo"]
                           + (["-Xptxas", "-v"] if os.environ.get("FBB_VERBOSE") else []),
                           build_directory=bd, verbose=bool(os.environ.get("FBB_VERBOSE")))
    return _ext


_WP = {}


def _perm_rows(W8, R):
    # fixed row permutation: unit u = consecutive R neurons; rows [gate u*R .. +R, up u*R .. +R]
    key = (W8.data_ptr(), R)
    if key not in _WP:
        u = torch.arange(N // R, device=W8.device)[:, None]
        i = torch.arange(R, device=W8.device)[None, :]
        idx = torch.cat([u * R + i, N + u * R + i], 1).reshape(-1)
        assert idx.numel() == 2 * N and bool((idx.sort().values == torch.arange(2 * N, device=W8.device)).all())
        _WP[key] = W8.index_select(0, idx).contiguous()
    return _WP[key]


def _swz(tile):
    # [R][64] BF16 -> 128B-swizzled K-major image: 16-byte chunk p of row i holds logical chunk p ^ (i % 8)
    R = tile.shape[0]
    t = tile.reshape(R, 8, 8)
    p = torch.arange(8, device=tile.device)[None, :]
    idx = (p ^ (torch.arange(R, device=tile.device)[:, None] % 8))
    return t.gather(1, idx[:, :, None].expand(R, 8, 8)).reshape(R, 64)


def factor_image(B1, B2, b, CS):
    # [CS][2 KC][R][64] BF16: chunk q < KC is B1^T[r R:(r+1) R, q 64:(q+1) 64], chunk KC + q the same of B2
    R, KC = b // CS, b // 64
    out = torch.empty(CS, 2 * KC, R, 64, dtype=torch.bfloat16, device=B1.device)
    for which, F in enumerate((B1, B2)):
        T = F.T.contiguous().to(torch.bfloat16)        # T[c][k] = F[k][c]
        for r in range(CS):
            for q in range(KC):
                out[r, which * KC + q] = _swz(T[r * R:(r + 1) * R, q * 64:(q + 1) * 64])
    return out.contiguous()


def setup(key, variant, W8):
    if key != "32B": raise ValueError("fusedblock_b supports 32B only")
    if variant not in FAMILIES: raise ValueError(f"unknown variant {variant}")
    if (not isinstance(W8, torch.Tensor) or not W8.is_cuda or W8.dtype != C.F8 or W8.shape != (2 * N, D)
            or not W8.is_contiguous() or W8.data_ptr() % 16):
        raise ValueError("W8 must be a contiguous, 16-byte aligned CUDA FP8 tensor [2n, d]")
    ext = _load()
    fams = [nm for nm in FAMILIES if nm.split("@")[0] == variant]
    B = FAMILIES[variant]["B"]; mode = FAMILIES[variant]["mode"]
    if any(FAMILIES[nm]["B"] != B or (FAMILIES[nm]["mode"] == 0) != (mode == 0) for nm in fams):
        raise ValueError("sub-families of a variant must share B and the transform")
    st = dict(key=key, variant=variant, mode=mode, B=B, per_token=False, Wp=_perm_rows(W8, 64), sub={},
              ts=torch.zeros(0, dtype=torch.int64, device=W8.device), info={})
    if mode == 0:
        st["U"] = ("identity",); st["V"] = ("identity",)
    else:
        B1, B2 = C.haar(B, 10 + B), C.haar(B, 20 + B)
        st["U"] = ("block", B1); st["V"] = ("block", B2)
    for nm in fams:
        f = FAMILIES[nm]
        CS, ncl = f["CS"], f["ncl"]
        R, nb = B // CS, N // B
        if N % B or B % CS or R % 64 or R > 256: raise ValueError("bad family geometry")
        if ncl > nb: raise ValueError("more clusters than blocks")
        timg = (torch.zeros(16, dtype=torch.uint8, device=W8.device) if mode == 0
                else factor_image(st["U"][1], st["V"][1], B, CS))
        for i, c in enumerate(_cfgs):
            if c["name"] != nm: continue
            regs, local, nclmax, bpsm, smem = ext.prepare(i, ncl)
            if nclmax < ncl or bpsm < 1:
                raise RuntimeError(f"{nm} MT={c['MT']}: only {nclmax} co-resident clusters of {CS} (need {ncl})")
            st["sub"][c["MT"]] = dict(cfg=i, CS=CS, ncl=ncl, nb=nb, timg=timg)
            st["info"][f"{nm}/MT{c['MT']}"] = dict(CS=CS, ncl=ncl, stages=c["ST"], nts=c["nts"], smem=smem, regs=regs,
                                                   local=local, nclmax=nclmax)
            print(f"fusedblock_b {nm} MT={c['MT']}: CS={CS} x {ncl} stages={c['ST']} ring={c['nts']} smem={smem} "
                  f"regs={regs} local={local} max_clusters={nclmax}", flush=True)
    if not st["sub"]: raise RuntimeError("no kernel configuration fits")
    st["mts"] = sorted(st["sub"])
    return st


def _check(st, x8, h8, sx, sw, s):
    for t in (x8, h8, sx, sw, s):
        if not isinstance(t, torch.Tensor) or not t.is_cuda: raise TypeError("CUDA tensors expected")
    if x8.dim() != 2 or x8.shape[1] != D or x8.dtype != C.F8: raise ValueError("x8 must be [M, 5120] float8_e4m3fn")
    M = x8.shape[0]
    if not 1 <= M <= 256: raise ValueError("1 <= M <= 256")
    if h8.shape != (M, N) or h8.dtype != C.F8: raise ValueError("h8 must be [M, 25600] float8_e4m3fn")
    if not (x8.is_contiguous() and h8.is_contiguous()) or x8.data_ptr() % 16 or h8.data_ptr() % 16:
        raise ValueError("x8/h8 must be contiguous and 16-byte aligned")
    for t in (sx, sw, s):
        if t.dtype != torch.float32 or t.numel() != 1 or t.data_ptr() % 4: raise ValueError("scales: 1-element float32")
    dev = st["Wp"].device
    if any(t.device != dev for t in (x8, h8, sx, sw, s)): raise ValueError("device mismatch")
    return M


def run(st, x8, h8, sx, sw, s):
    M = _check(st, x8, h8, sx, sw, s)
    ext = _load()
    mts, top = st["mts"], st["mts"][-1]
    with torch.cuda.device(x8.device):
        for t0 in range(0, M, top):
            mv = min(top, M - t0)
            sb = st["sub"][next(m for m in mts if m >= mv)]
            ext.launch(sb["cfg"], st["Wp"], x8, h8, sx, sw, s, sb["timg"], t0, mv, sb["nb"], sb["ncl"], st["ts"])


def error_flag(st):
    return bool(_load().err_flag(0))

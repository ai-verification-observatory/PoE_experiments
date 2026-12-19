"""bfp8_fused: fused BLOCK-SCALED FP8 gate/up GEMM + block-Haar transform (U, SiLU*up, V) + 1 x 128 dynamic
quantisation of h, with persistent thread-block clusters and distributed shared memory (32B decode). Port of
fusedblock_b (per-tensor FP8) to Qwen's block-scaled format (README.md, "Fused").

Interface (bfp8_fused_bench.py): VARIANTS, setup(key, variant, W8, Ws) -> st, run(st, x8, xs, h8, hs), error_flag(st).
"""
import os, hashlib
import torch
from hidden_kernels import common as C

HERE = os.path.dirname(os.path.abspath(__file__))
VARIANTS = ["id", "b256", "b512", "b1024"]
D, N = 5120, 25600
KT, NG, NUNITS = D // 128, N // 128, N // 64
SMEM_MAX = 232448
WSU = 8                                  # kernel constant: max 64-neuron units per CTA (staged weight scales)

# variant -> kernel family: mode 0 identity, 1 transform with resident factors, 2 transform with streamed factors (ring
# of nts chunks); B block size (identity: a pair of 64-neuron units = one 128-group), CS cluster size, ncl clusters in
# the grid, st weight stages, mts token tiles compiled. Sub-families "name@MT" serve the token tile MT.
FAMILIES = {
    # identity: 100 CTAs x 2 pairs of units (each pair = one 128-group of h), 5 x 17 KB stages (t5: 5 stages 0.2-0.3 us
    # faster than 6 at M <= 16, 7 slower); MT = 64 keeps 6 (untested with 5)
    "id":       dict(mode=0, B=128,  CS=1,  ncl=100, nts=0, st=5, mts=(8, 16, 32)),
    "id@64":    dict(mode=3, B=128,  CS=1,  ncl=100, nts=0, st=6, mts=(64,)),   # two GEMM warpgroups (t6: -0.6 us)
    # b256: 25 clusters x 4 CTAs (R=64), factors resident, 5 stages (t5: -2.7 us vs 6 at M <= 16, 4 worse); at M=64 a
    # factor ring (GU buffer is 64 KB), 5 stages + 4 slots (t5: better than 4 stages + 7 slots)
    "b256":     dict(mode=1, B=256,  CS=4,  ncl=25,  nts=0, st=5, mts=(8, 16, 32)),
    "b256@64":  dict(mode=2, B=256,  CS=4,  ncl=25,  nts=8, st=5, mts=(64,)),
    # b512: 13 clusters x 8 CTAs (R=64; at most 4 blocks per cluster), factor ring, 5 stages (t5: -0.8 us vs 6); M=64:
    # two token passes (v10 park path), 3 stages + 5 slots (t10 "b512x3": +18.3 us vs +39.8 with 4 stages + 2 slots)
    "b512":     dict(mode=2, B=512,  CS=8,  ncl=13,  nts=8, st=5, mts=(8, 16, 32)),
    "b512@64":  dict(mode=2, B=512,  CS=8,  ncl=13,  nts=8, st=3, mts=(64,), hp64=2),
    # b1024: 13 clusters x 8 CTAs (R=128) for M <= 16, 5 stages (t5: -0.4 / -2.2 us vs 6); M > 16: ONE 64-token tile
    # through the chain (v11, per-tensor design p): MODE 4 GEMM (id@64's structure, BF16 gate / up out) + kernel G
    # pass A + pass B (bfp8_fused_g.cu), PDL-chained. (v10's in-kernel path, 7 x 16 CTAs, four 16-token passes:
    # +104.9 us at M = 64, t10; the factor stream from L2 decides.)
    "b1024":    dict(mode=2, B=1024, CS=8,  ncl=13,  nts=8, st=5, mts=(8, 16)),
    "b1024@64": dict(mode=4, B=128,  CS=1,  ncl=100, nts=0, st=6, mts=(64,), chain=1024),
}
# experimental variants (named, so that bring-up covers exactly what is timed; run with --variants NAME). Any variant
# name + "_ts" runs the same kernels with diagnostic globaltimer stamps (16 per CTA into st["ts"], bfp8_fused_diag.py).
# b256s / b512s (separate H buffer, sh = 1) measured equal to b256 / b512 within 0.2 us (t2): dropped.
# t7: b1024c16 (16-CTA clusters at M <= 16) +12.8 us (dropped); id2 (mode 3 at every M) slower at M <= 16 (only
# id@64 uses mode 3).
EXTRA = {
    # v10 experiments (t10, M = 64): b512x3 (3 stages + 5 slots, now b512@64's default) +18.3 us; b512h4 (HP 4) +37.2;
    # b1024p2 (two parked 32-token tiles) +144.1: dropped.
}
MAX_STAGES = 8


def _c1024(x): return (x + 1023) // 1024 * 1024


def smem_bytes(mode, B, CS, MT, ST, nts, hp=1, sh=0):
    # mirrors Cfg<...>::SMEM in bfp8_fused_kernel.cu (checked against it in setup)
    R = B // CS; KC = B // 64
    stage = 128 * 128 + MT * 128
    xsb = max(128, MT * 4)
    CH = R * 128
    ident = mode in (0, 3, 4)
    tbuf = 0 if ident else (2 * KC * CH if mode == 1 else nts * CH)
    mtt = MT // hp
    gu = 0 if ident else KC * 2 * mtt * 128
    h = KC * mtt * 128 if (not ident and (hp > 1 or sh)) else 0
    park = (hp - 1) * 2 * mtt * 128 if hp > 1 else 0      # PARK slots (token passes hp >= 1)
    ntsb = nts if mode == 2 else 1
    nbar = 2 * ST + 2 * ntsb + 3 + 2 * CS + (hp - 1) + hp
    off_ws = _c1024(ST * stage + ST * xsb) + tbuf + gu + h + park
    ngw = 2 if mode in (3, 4) else 1
    red = ngw * 2 * 4 * MT * 4
    hold = ngw * ((MT // 2) * 128 * 4 + MT * 4) if mode in (0, 3) else 0
    hold += ngw * MT * 128 if (mode in (0, 3) and MT >= 32) else 0     # staged output tile (OUT)
    hold += ngw * 2 * MT * 128 if mode == 4 else 0                     # MODE 4: BF16 gate / up tiles (OUT)
    amx = 2 * 4 * MT * 4 if (not ident and R == 64) else 0
    off_bar = (off_ws + WSU * KT * 8 + red + hold + amx + 7) // 8 * 8
    return 1024 + off_bar + nbar * 8


def _families():
    f = dict(FAMILIES); f.update(EXTRA); return f


def _configs():
    # flat list of kernel instantiations (index = config id): the family's stage count if it fits, else fewer; for a
    # factor ring the largest ring that fits (>= 2 slots)
    out = []
    fams = _families()
    for name, f in fams.items():
        mode, B, CS = f["mode"], f["B"], f["CS"]
        for MT in f["mts"]:
            hp = f.get(f"hp{MT}", 1)
            if hp > 1 and B // CS != 64: hp = 1
            # separate H buffer (sh): wanted by the family (sh=1), kept only if it fits with the family's stage count
            # and a factor ring of at least f["shmin"] slots (default: the family's full ring)
            sh = 1 if (mode in (1, 2) and hp == 1 and f.get("sh", 0)) else 0
            best = None
            for st in range(f["st"], 1, -1):
                if mode in (3, 4) and st % 2: continue     # two GEMM warpgroups alternate stages: even counts only
                if mode == 2:
                    for nts in range(f["nts"], 1, -1):
                        if smem_bytes(mode, B, CS, MT, st, nts, hp, sh) <= SMEM_MAX: best = (st, nts); break
                elif smem_bytes(mode, B, CS, MT, st, 0, hp, sh) <= SMEM_MAX: best = (st, 0)
                if best: break
            if sh and (not best or best[0] < f["st"] or (mode == 2 and best[1] < f.get("shmin", f["nts"]))):
                sh = 0; best = None
                for st in range(f["st"], 1, -1):
                    if mode == 2:
                        for nts in range(f["nts"], 1, -1):
                            if smem_bytes(mode, B, CS, MT, st, nts, hp) <= SMEM_MAX: best = (st, nts); break
                    elif smem_bytes(mode, B, CS, MT, st, 0, hp) <= SMEM_MAX: best = (st, 0)
                    if best: break
            if not best: continue
            st, nts = best
            out.append(dict(name=name, mode=mode, B=B, CS=CS, MT=MT, ST=st, nts=nts, hp=hp, sh=sh,
                            smem=smem_bytes(mode, B, CS, MT, st, nts, hp, sh)))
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
    return "namespace bff {\n" + "\n".join(out) + "\n}  // namespace bff\n"


_HOST = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cudaTypedefs.h>
#include <vector>
namespace bff {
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
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled (u8) failed: ", (int)r);
  return m;
}
// token-major FP32 activation scales: element (t, g) at ptr + g * ld + t, t < M, g < G; box [1 group][box_t tokens],
// no swizzle, zero fill for t >= M
static CUtensorMap map_xs(const void* ptr, uint64_t M, uint64_t G, uint64_t ld, uint32_t box_t) {
  CUtensorMap m;
  cuuint64_t dims[2] = {(cuuint64_t)M, (cuuint64_t)G};
  cuuint64_t strides[1] = {(cuuint64_t)(ld * 4)};
  cuuint32_t box[2] = {box_t, 1u};
  cuuint32_t es[2] = {1u, 1u};
  CUresult r = encode_fn()(&m, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, const_cast<void*>(ptr), dims, strides, box, es,
                           CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                           CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled (xs) failed: ", (int)r);
  return m;
}
struct Entry { const void* fn; int mode, B, CS, MT, ST, NTS, HP, SH, smem; };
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
}  // namespace bff

// set attributes of config `cfg`; return {numRegs, localSizeBytes, max active clusters, max blocks per SM, smem}
std::vector<int64_t> prepare(int64_t cfg, int64_t ncl) {
  using namespace bff;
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

void launch(int64_t cfg, torch::Tensor Wp, torch::Tensor wsp, torch::Tensor x8, torch::Tensor xs, int64_t ldx,
            torch::Tensor h8, torch::Tensor hs, int64_t ldh, torch::Tensor timg, int64_t t0, int64_t mvalid,
            int64_t nb, int64_t ncl, torch::Tensor ts, torch::Tensor gu) {
  using namespace bff;
  TORCH_CHECK(cfg >= 0 && cfg < NCFG, "launch: bad config");
  const Entry& e = TABLE[cfg];
  const int64_t M = x8.size(0);
  const int64_t R = e.B / e.CS, NSUB = R / 64;
  TORCH_CHECK(x8.dim() == 2 && x8.size(1) == D && h8.dim() == 2 && h8.size(0) == M && h8.size(1) == NN, "launch: shapes");
  TORCH_CHECK(Wp.dim() == 2 && Wp.size(0) == 2 * NN && Wp.size(1) == D && Wp.is_contiguous(), "launch: Wp");
  TORCH_CHECK(wsp.numel() == (int64_t)(NN / 64) * KT * 2 && wsp.is_contiguous() && wsp.scalar_type() == torch::kFloat32,
              "launch: wsp");
  TORCH_CHECK(x8.is_contiguous() && h8.is_contiguous(), "launch: contiguity");
  TORCH_CHECK(((uintptr_t)Wp.data_ptr() % 16) == 0 && ((uintptr_t)x8.data_ptr() % 16) == 0 &&
              ((uintptr_t)h8.data_ptr() % 16) == 0 && ((uintptr_t)wsp.data_ptr() % 16) == 0 &&
              ((uintptr_t)xs.data_ptr() % 16) == 0 && ((uintptr_t)hs.data_ptr() % 4) == 0, "launch: alignment");
  TORCH_CHECK(xs.scalar_type() == torch::kFloat32 && hs.scalar_type() == torch::kFloat32, "launch: scale dtypes");
  TORCH_CHECK(ldx >= M && ldx % 4 == 0 && ldh >= M && ldh < (1LL << 30), "launch: scale strides");
  // the scale tensors' storage must hold the last element (g = G - 1, t = M - 1) (checked again in Python)
  TORCH_CHECK((int64_t)(xs.storage_offset() + (D / 128 - 1) * ldx + M) * 4 <= (int64_t)xs.storage().nbytes(), "launch: xs extent");
  TORCH_CHECK((int64_t)(hs.storage_offset() + (NG - 1) * ldh + M) * 4 <= (int64_t)hs.storage().nbytes(), "launch: hs extent");
  TORCH_CHECK(t0 >= 0 && t0 < M && mvalid >= 1 && mvalid <= e.MT && t0 + mvalid <= M, "launch: token tile");
  TORCH_CHECK(nb * e.B == NN && ncl >= 1 && ncl <= nb, "launch: blocks");
  TORCH_CHECK(((nb + ncl - 1) / ncl) * NSUB <= WSU, "launch: too many units per CTA for the weight-scale stage");
  // diagnostics buffer: empty (off) or int64 with 16 stamps per CTA of the grid
  TORCH_CHECK(ts.numel() == 0 || (ts.scalar_type() == torch::kInt64 && ts.is_contiguous() && ts.is_cuda() &&
              ts.numel() >= ncl * e.CS * 16 && ts.numel() < (1LL << 30) && ((uintptr_t)ts.data_ptr() % 8) == 0),
              "launch: ts buffer");
  if (e.mode == 3 || e.mode == 4) TORCH_CHECK(nb == 2 * ncl, "launch: two GEMM warpgroups need exactly two blocks per CTA");
  // MODE 4: BF16 gate|up buffer [M][2 NN], contiguous, 16-byte aligned (16-byte row-chunk stores at t0 + row < M)
  if (e.mode == 4) TORCH_CHECK(gu.is_cuda() && gu.scalar_type() == torch::kBFloat16 && gu.dim() == 2 && gu.size(0) == M &&
                               gu.size(1) == 2 * NN && gu.is_contiguous() && ((uintptr_t)gu.data_ptr() % 16) == 0,
                               "launch: gu buffer");
  if (e.mode == 1 || e.mode == 2) {
    TORCH_CHECK(timg.numel() * timg.element_size() == (int64_t)e.CS * 2 * (e.B / 64) * R * 128 && timg.is_contiguous()
                && ((uintptr_t)timg.data_ptr() % 16) == 0, "launch: factor image");
  }
  const CUtensorMap tmW = map_u8(Wp.data_ptr(), (uint64_t)Wp.size(0), (uint64_t)D, 128u);
  const CUtensorMap tmX = map_u8(x8.data_ptr(), (uint64_t)M, (uint64_t)D, (uint32_t)e.MT);
  const CUtensorMap tmXS = map_xs(xs.data_ptr(), (uint64_t)M, (uint64_t)(D / 128), (uint64_t)ldx, (uint32_t)e.MT);
  Params p;
  p.out = (uint8_t*)h8.data_ptr() + (size_t)t0 * NN;
  p.hs = (float*)hs.data_ptr() + t0;
  p.wsp = wsp.data_ptr<float>();
  p.timg = (e.mode == 1 || e.mode == 2) ? (const uint8_t*)timg.data_ptr() : nullptr;
  p.ldh = (int)ldh; p.mvalid = (int)mvalid; p.nb = (int)nb; p.t0 = (int)t0; p.ncl = (int)ncl; p.nunits = NN / 64;
  p.ts = ts.numel() ? (unsigned long long*)ts.data_ptr() : nullptr; p.ts_n = (int)ts.numel();
  p.gu = e.mode == 4 ? (uint8_t*)gu.data_ptr() + (size_t)t0 * 4 * NN : nullptr;
  cudaLaunchAttribute attr[1];
  cudaLaunchConfig_t c = make_cfg(e, (int)ncl, at::cuda::getCurrentCUDAStream(), attr);
  void* args[] = {(void*)&tmW, (void*)&tmX, (void*)&tmXS, (void*)&p};
  C10_CUDA_CHECK(cudaLaunchKernelExC(&c, e.fn, args));
}

int64_t err_flag(int64_t reset) {
  unsigned int v = 0;
  C10_CUDA_CHECK(cudaMemcpyFromSymbol(&v, bff::g_bff_err, sizeof(v)));
  if (reset) { const unsigned int z = 0; C10_CUDA_CHECK(cudaMemcpyToSymbol(bff::g_bff_err, &z, sizeof(z))); }
  return (int64_t)v;
}
'''
_CPP = r'''
#include <vector>
std::vector<int64_t> prepare(int64_t cfg, int64_t ncl);
void launch(int64_t cfg, torch::Tensor Wp, torch::Tensor wsp, torch::Tensor x8, torch::Tensor xs, int64_t ldx,
            torch::Tensor h8, torch::Tensor hs, int64_t ldh, torch::Tensor timg, int64_t t0, int64_t mvalid,
            int64_t nb, int64_t ncl, torch::Tensor ts, torch::Tensor gu);
int64_t err_flag(int64_t reset);
'''

_ext = None
_cfgs = None
_gext = None

# ---- chained transform for b >= 512 at 64-token tiles (bfp8_fused_g.cu = kernel G of bfp8_blockhaar_b, copied) ----
_G_CPP = r'''
void g_run(torch::Tensor gu, torch::Tensor h8, torch::Tensor hs, torch::Tensor b1p, torch::Tensor b2p,
           torch::Tensor H, int64_t T, int64_t J, int64_t bnA, int64_t nwgA, int64_t bnB, int64_t nwgB,
           int64_t grid_max, int64_t pdlA, int64_t preA, int64_t preB);
int64_t timeout_flag(int64_t reset);
'''


def _load_g():
    global _gext
    if _gext is None:
        from torch.utils.cpp_extension import load_inline
        src = open(f"{HERE}/bfp8_fused_g.cu").read()
        tag = hashlib.sha1(src.encode()).hexdigest()[:10]
        bd = f"{HERE}/build/bfp8_fused/g_{tag}"
        os.makedirs(bd, exist_ok=True)
        _gext = load_inline(f"bffg_{tag}", cpp_sources=_G_CPP, cuda_sources=src, functions=["g_run", "timeout_flag"],
                            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo"]
                            + (["-Xptxas", "-v"] if os.environ.get("BFF_VERBOSE") else []),
                            build_directory=bd, verbose=bool(os.environ.get("BFF_VERBOSE")))
    return _gext


def _perm_cols(b):
    # (copied from bfp8_blockhaar_b) logical output column l = 8i + 2c + e of the wgmma accumulator -> physical column,
    # so that each thread's values of a row are 16 contiguous bytes; a 128-channel group stays within [128k, 128k + 128)
    P = []
    for l in range(b):
        i, r = divmod(l, 8); c, e = divmod(r, 2)
        P.append(64 * (i // 8) + 16 * c + 2 * (i % 8) + e)
    assert sorted(P) == list(range(b)) and all(P[l] // 128 == l // 128 for l in range(b))
    return P


def _choose_tile(M, nb, jmax=64, jpref=16, rows=64):
    # (copied from bfp8_blockhaar_b) kernel G tile = T tokens x J blocks = 64 rows: fewest tiles, then J nearest jpref
    import math
    best = None
    for J in (64, 32, 16, 8, 4, 2, 1):
        if J > jmax or J > rows: continue
        T = rows // J
        tiles = -(-M // T) * -(-nb // J)
        key = (tiles, abs(math.log2(J) - math.log2(jpref)), -J)
        if best is None or key < best[0]: best = (key, T, J)
    return best[1], best[2]


def _split_cfg(M, n, b):
    # (copied from bfp8_blockhaar_b) (bnA, nwgA, bnB, nwgB) of kernel G's two passes (nwg 22 = ping-pong)
    R = M * (n // b)
    if R >= 128 * 132: return (128, 22, 256, 2)
    if -(-R // 64) * (b // 128) < 64: return (64, 1, 128, 1)
    return (128, 22, 256, 2) if -(-R // 128) * (b // 256) >= 64 else (128, 22, 128, 1)


def source():
    """Full CUDA source and config list (used by _load and by the offline SASS check)."""
    cfgs = _configs()
    rows = []
    for c in cfgs:
        tmpl = f'{c["mode"]}, {c["B"]}, {c["CS"]}, {c["MT"]}, {c["ST"]}, {c["nts"]}, {c["hp"]}, {c["sh"]}'
        rows.append(f'  {{(const void*)bff_kernel<{tmpl}>, {c["mode"]}, {c["B"]}, {c["CS"]}, {c["MT"]}, {c["ST"]}, '
                    f'{c["nts"]}, {c["hp"]}, {c["sh"]}, Cfg<{tmpl}>::SMEM}},')
    kern = open(f"{HERE}/bfp8_fused_kernel.cu").read()
    marker = "template <int MODE, int B, int CS, int MT, int STAGES, int NTS, int HP, int SH>\n__global__"
    head, tail = kern.split(marker, 1)
    src = head + "}  // namespace bff\n" + _gen_wgmma() + "namespace bff {\n" + marker + tail + "\n" \
        + _HOST.replace("@@TABLE@@", "\n".join(rows))
    return src, cfgs


def _load():
    global _ext, _cfgs
    if _ext is None:
        from torch.utils.cpp_extension import load_inline
        src, _cfgs = source()
        tag = hashlib.sha1(src.encode()).hexdigest()[:10]
        bd = f"{HERE}/build/bfp8_fused/{tag}"
        os.makedirs(bd, exist_ok=True)
        _ext = load_inline(f"bff_{tag}", cpp_sources=_CPP, cuda_sources=src,
                           functions=["prepare", "launch", "err_flag"],
                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo"]
                           + (["-Xptxas", "-v"] if os.environ.get("BFF_VERBOSE") else []),
                           build_directory=bd, verbose=bool(os.environ.get("BFF_VERBOSE")))
    return _ext


_WP = {}


def _perm_rows(W8, R):
    # fixed row permutation: unit u = consecutive R neurons; rows [gate u*R .. +R, up u*R .. +R]
    key = (W8.data_ptr(), R)
    if key not in _WP:
        u = torch.arange(N // R, device=W8.device)[:, None]
        i = torch.arange(R, device=W8.device)[None, :]
        idx = torch.cat([u * R + i, N + u * R + i], 1).reshape(-1)
        if idx.numel() != 2 * N or not bool((idx.sort().values == torch.arange(2 * N, device=W8.device)).all()):
            raise RuntimeError("row permutation is not a permutation")
        _WP[key] = W8.index_select(0, idx).contiguous()
    return _WP[key]


def _unit_scales(Ws):
    # weight block scales per 64-neuron unit u and K group kt: (gate rows of u -> block row u // 2, up rows ->
    # block row n/128 + u // 2): [NUNITS][KT][2] float32
    u = torch.arange(NUNITS, device=Ws.device)
    g = Ws[u // 2]                      # [NUNITS, KT]
    up = Ws[NG + u // 2]
    return torch.stack([g, up], -1).contiguous()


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


def setup(key, variant, W8, Ws):
    if key != "32B": raise ValueError("bfp8_fused supports 32B only")
    fams_all = _families()
    diag = variant.endswith("_ts")
    vname, variant = variant, (variant[:-3] if diag else variant)
    if variant not in fams_all or "@" in variant: raise ValueError(f"unknown variant {vname}")
    if (not isinstance(W8, torch.Tensor) or not W8.is_cuda or W8.dtype != C.F8 or W8.shape != (2 * N, D)
            or not W8.is_contiguous() or W8.data_ptr() % 16):
        raise ValueError("W8 must be a contiguous, 16-byte aligned CUDA FP8 tensor [2n, d]")
    if (not isinstance(Ws, torch.Tensor) or not Ws.is_cuda or Ws.dtype != torch.float32 or Ws.shape != (2 * N // 128, KT)
            or Ws.device != W8.device):
        raise ValueError("Ws must be a CUDA float32 tensor [2n/128, d/128]")
    ext = _load()
    fams = [nm for nm in fams_all if nm.split("@")[0] == variant]
    B = fams_all[variant]["B"]; mode = fams_all[variant]["mode"]
    ident = mode in (0, 3)
    # transform block size of a family: B, or for a chained family (MODE 4 GEMM + kernel G) its "chain" block size
    tb = lambda f: f.get("chain", f["B"])
    tident = lambda f: f["mode"] in (0, 3)
    if any(tb(fams_all[nm]) != B or tident(fams_all[nm]) != ident for nm in fams):
        raise ValueError("sub-families of a variant must share B and the transform")
    if any(fams_all[nm]["mode"] == 4 and ("chain" not in fams_all[nm] or ident) for nm in fams):
        raise ValueError("MODE 4 (GEMM only) is used only by chained transform families")
    st = dict(key=key, variant=vname, mode=mode, B=B, per_token=False, Wp=_perm_rows(W8, 64),
              wsp=_unit_scales(Ws.contiguous()), sub={}, info={}, xs_stage={},
              ts=torch.empty(0, dtype=torch.int64, device=W8.device),
              nogu=torch.empty(0, dtype=torch.bfloat16, device=W8.device), gu={}, H={})
    if ident:
        st["U"] = ("identity",); st["V"] = ("identity",)
    else:
        B1, B2 = C.haar(B, 10 + B), C.haar(B, 20 + B)
        st["U"] = ("block", B1); st["V"] = ("block", B2)
    for nm in fams:
        f = fams_all[nm]
        CS, ncl = f["CS"], f["ncl"]
        fB = f["B"]                                         # GEMM block size (chain: 128, the transform b is f["chain"])
        R, nb = fB // CS, N // fB
        fident = f["mode"] in (0, 3, 4)                    # identity-structured GEMM kernel (MODE 4: no epilogue math)
        if N % fB or fB % CS or R not in (64, 128): raise ValueError("bad family geometry")
        if fident and (CS != 1 or R != 128): raise ValueError("identity needs CS = 1 and pairs of units")
        if f["mode"] in (3, 4) and nb != 2 * ncl: raise ValueError("modes 3 / 4 need exactly two 128-groups per CTA")
        if ncl > nb: raise ValueError("more clusters than blocks")
        if -(-nb // ncl) * (R // 64) > WSU: raise ValueError("too many units per CTA")
        timg = (torch.zeros(16, dtype=torch.uint8, device=W8.device) if fident
                else factor_image(st["U"][1], st["V"][1], fB, CS))
        chain = None
        if f["mode"] == 4:
            cb = f["chain"]
            if cb not in (512, 1024) or N % cb or N % 128: raise ValueError("chain: b in 512, 1024")
            P = torch.tensor(_perm_cols(cb), device=W8.device)
            chain = dict(b=cb, nb=N // cb,
                         b1p=st["U"][1][:, P].t().contiguous().to(torch.bfloat16),   # [N][K] of B1, columns permuted
                         b2p=st["V"][1][:, P].t().contiguous().to(torch.bfloat16))   # same of B2 (contiguous FP8 stores)
            _load_g()
        for i, c in enumerate(_cfgs):
            if c["name"] != nm: continue
            regs, local, nclmax, bpsm, smem = ext.prepare(i, ncl)
            if smem != c["smem"]:
                raise RuntimeError(f"{nm} MT={c['MT']}: shared memory size mismatch (kernel {smem}, host {c['smem']})")
            if nclmax < ncl or bpsm < 1:
                raise RuntimeError(f"{nm} MT={c['MT']}: only {nclmax} co-resident clusters of {CS} (need {ncl})")
            st["sub"][c["MT"]] = dict(cfg=i, CS=CS, ncl=ncl, nb=nb, timg=timg, chain=chain)
            st["info"][f"{nm}/MT{c['MT']}"] = dict(CS=CS, ncl=ncl, stages=c["ST"], nts=c["nts"], hp=c["hp"], sh=c["sh"],
                                                   smem=smem, regs=regs, local=local, nclmax=nclmax,
                                                   **({"chain": f["chain"], "mode": 4} if chain else {}))
            print(f"bfp8_fused {nm} MT={c['MT']}: CS={CS} x {ncl} stages={c['ST']} ring={c['nts']} hp={c['hp']} "
                  f"sh={c['sh']} smem={smem} regs={regs} local={local} max_clusters={nclmax}", flush=True)
    if not st["sub"]: raise RuntimeError("no kernel configuration fits")
    if diag:
        ncta = max(sb["ncl"] * sb["CS"] for sb in st["sub"].values())
        st["ts"] = torch.zeros(ncta * 16, dtype=torch.int64, device=W8.device)
    st["mts"] = sorted(st["sub"])
    return st


def tiles(M, mts):
    """Token tiles (t0, mvalid, MT). M <= the largest tile: one tile. M <= 64: full largest tiles + a remainder.
    M > 64 (never timed in the decode bench): first one full tile of every compiled size (largest first), so that the
    bring-up sizes M = 129 and 256 run every kernel instantiation that timing uses, then largest tiles + remainder."""
    top = mts[-1]
    pick = lambda m: next(t for t in mts if t >= m)
    if M <= top: return [(0, M, pick(M))]
    out, t0 = [], 0
    if M > 64:
        for m in reversed(mts):
            if M - t0 > m: out.append((t0, m, m)); t0 += m
    while M - t0 > top: out.append((t0, top, top)); t0 += top
    out.append((t0, M - t0, pick(M - t0)))
    return out


def _storage_floats(t):
    return t.untyped_storage().nbytes() // 4


def _check(st, x8, xs, h8, hs):
    for t in (x8, xs, h8, hs):
        if not isinstance(t, torch.Tensor) or not t.is_cuda: raise TypeError("CUDA tensors expected")
    dev = st["Wp"].device
    if any(t.device != dev for t in (x8, xs, h8, hs)): raise ValueError("device mismatch")
    if x8.dim() != 2 or x8.shape[1] != D or x8.dtype != C.F8: raise ValueError("x8 must be [M, 5120] float8_e4m3fn")
    M = x8.shape[0]
    if not 1 <= M <= 256: raise ValueError("1 <= M <= 256")
    if h8.shape != (M, N) or h8.dtype != C.F8: raise ValueError("h8 must be [M, 25600] float8_e4m3fn")
    if not (x8.is_contiguous() and h8.is_contiguous()) or x8.data_ptr() % 16 or h8.data_ptr() % 16:
        raise ValueError("x8/h8 must be contiguous and 16-byte aligned")
    if xs.dtype != torch.float32 or xs.shape != (M, KT) or xs.stride(0) != 1 or xs.stride(1) < M:
        raise ValueError("xs must be float32 (M, d/128) token-major, strides (1, ld >= M)")
    if hs.dtype != torch.float32 or hs.shape != (M, NG) or hs.stride(0) != 1 or hs.stride(1) < M or hs.data_ptr() % 4:
        raise ValueError("hs must be float32 (M, n/128) token-major, strides (1, ld >= M)")
    if hs.storage_offset() + (NG - 1) * hs.stride(1) + M > _storage_floats(hs): raise ValueError("hs storage too small")
    if xs.storage_offset() + (KT - 1) * xs.stride(1) + M > _storage_floats(xs): raise ValueError("xs storage too small")
    return M


def run(st, x8, xs, h8, hs):
    M = _check(st, x8, xs, h8, hs)
    ext = _load()
    if xs.stride(1) % 4 or xs.data_ptr() % 16:
        # the x-scale TMA needs a 16-byte aligned base and column stride: stage a copy (torch op) in the aligned layout
        ld = (M + 3) // 4 * 4
        if M not in st["xs_stage"]:
            st["xs_stage"][M] = torch.empty(KT * ld, device=xs.device, dtype=torch.float32).as_strided((M, KT), (1, ld))
        xs_ = st["xs_stage"][M]; xs_.copy_(xs)
    else:
        xs_ = xs
    with torch.cuda.device(x8.device):
        for t0, mv, mt in tiles(M, st["mts"]):
            sb = st["sub"][mt]
            ch = sb["chain"]
            if ch is None:
                ext.launch(sb["cfg"], st["Wp"], st["wsp"], x8, xs_, xs_.stride(1), h8, hs, hs.stride(1), sb["timg"],
                           t0, mv, sb["nb"], sb["ncl"], st["ts"], st["nogu"])
                continue
            # chain: MODE 4 GEMM -> gu rows t0 .. t0 + mv (BF16 [M][2n] buffer, allocated once per M), then kernel G
            # pass A (PDL behind the GEMM) and pass B (PDL behind pass A) on the rows of this tile
            gu = st["gu"].get(M)
            if gu is None: gu = st["gu"][M] = torch.empty(M, 2 * N, device=x8.device, dtype=torch.bfloat16)
            H = st["H"].get(M)
            if H is None: H = st["H"][M] = torch.empty(M, N, device=x8.device, dtype=torch.bfloat16)
            ext.launch(sb["cfg"], st["Wp"], st["wsp"], x8, xs_, xs_.stride(1), h8, hs, hs.stride(1), sb["timg"],
                       t0, mv, sb["nb"], sb["ncl"], st["ts"], gu)
            T, J = _choose_tile(mv, ch["nb"])
            _load_g().g_run(gu[t0:t0 + mv], h8[t0:t0 + mv], hs[t0:t0 + mv], ch["b1p"], ch["b2p"], H, T, J,
                            *_split_cfg(mv, N, ch["b"]), 132, 1, 1, int(mv < 64))


def error_flag(st):
    e = bool(_load().err_flag(0))
    if _gext is not None: e = bool(_gext.timeout_flag(0)) or e      # kernel G hang guard (2 s bounded waits)
    return e

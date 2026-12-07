# Reviewer's timing checks for hidden_kernels/baseline.py (independent of the builder's ceiling code):
#   A. my own streaming kernels with the same traffic (4 B read, 1 B written per element): CUDA (2D grid, column blocks
#      fastest = front-to-back sweep, several block shapes, trivial / fast-math SiLU / exact SiLU) and Triton (1D row-major
#      grid, trivial math); timed with common.bench_graphs exactly as bench.py does, side by side with v2, v2_l1na, base_v0
#   B. L2-neutral timing: each graph cycles through K buffer sets (> 150 MB) so nothing survives in L2 between calls
#   C. timing does not depend on input values (random vs zeros vs inf/NaN-laden inputs)
# The CUDA build goes to a temporary directory on the compute node (removed at the end). Run from honest_cost/transform_overhead/ (PYTHONPATH=<repo root>):
#   python -m tests.verify_baseline_timing
import os, shutil, sys, tempfile, time
import torch, triton, triton.language as tl
from hidden_kernels import common as C
from hidden_kernels import baseline as BL

F8, DEV = C.F8, C.DEV

CUDA_SRC = r'''
#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <stdint.h>
template <int MODE> __device__ __forceinline__ float f(float g, float u, float rs, float s) {
  if constexpr (MODE == 0) return g + u;                                            // trivial math
  else if constexpr (MODE == 1) return __fdividef(g, 1.f + __expf(-g)) * u * rs;    // fast-math SiLU
  else return g / (1.f + expf(-g)) * u / s;                                         // exact SiLU, IEEE division
}
template <int MODE> __device__ __forceinline__ uint32_t pair(uint32_t g, uint32_t u, float rs, float s) {
  const float a = f<MODE>(__uint_as_float(g << 16), __uint_as_float(u << 16), rs, s);
  const float b = f<MODE>(__uint_as_float(g & 0xffff0000u), __uint_as_float(u & 0xffff0000u), rs, s);
  return __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}
// grid (column blocks, rows): block x fastest, so consecutive blocks sweep memory front to back; no index division
template <int THREADS, int VEC, int UNR, int MODE>
__global__ void __launch_bounds__(THREADS) kstream(const uint8_t* __restrict__ gu, uint8_t* __restrict__ h,
                                                   const float* __restrict__ sp, int n) {
  const size_t row = blockIdx.y;
  const int col0 = blockIdx.x * (THREADS * VEC * UNR) + threadIdx.x * VEC;
  uint32_t g[UNR][VEC / 2], u[UNR][VEC / 2];
#pragma unroll
  for (int k = 0; k < UNR; k++) {
    const int col = col0 + k * THREADS * VEC;
    if (col < n) {
      const uint8_t* gp = gu + (row * 2 * n + col) * 2;
      if constexpr (VEC == 8) {
        const uint4 a = *(const uint4*)gp, b = *(const uint4*)(gp + (size_t)n * 2);
        g[k][0] = a.x; g[k][1] = a.y; g[k][2] = a.z; g[k][3] = a.w; u[k][0] = b.x; u[k][1] = b.y; u[k][2] = b.z; u[k][3] = b.w;
      } else {
        const uint2 a = *(const uint2*)gp, b = *(const uint2*)(gp + (size_t)n * 2);
        g[k][0] = a.x; g[k][1] = a.y; u[k][0] = b.x; u[k][1] = b.y;
      }
    }
  }
  float s = 1.f, rs = 1.f;
  if constexpr (MODE != 0) { s = *sp; rs = 1.f / s; }
#pragma unroll
  for (int k = 0; k < UNR; k++) {
    const int col = col0 + k * THREADS * VEC;
    if (col < n) {
      uint8_t* hp = h + row * n + col;
      if constexpr (VEC == 8) {
        uint2 o; o.x = pair<MODE>(g[k][0], u[k][0], rs, s) | (pair<MODE>(g[k][1], u[k][1], rs, s) << 16);
        o.y = pair<MODE>(g[k][2], u[k][2], rs, s) | (pair<MODE>(g[k][3], u[k][3], rs, s) << 16);
        *(uint2*)hp = o;
      } else {
        *(uint32_t*)hp = pair<MODE>(g[k][0], u[k][0], rs, s) | (pair<MODE>(g[k][1], u[k][1], rs, s) << 16);
      }
    }
  }
}
typedef void (*KF)(const uint8_t*, uint8_t*, const float*, int);
struct E { KF fn; int threads, per_block; };
static const E T[] = {
  {kstream<128, 8, 1, 0>, 128, 1024}, {kstream<256, 8, 1, 0>, 256, 2048}, {kstream<512, 8, 1, 0>, 512, 4096},
  {kstream<256, 4, 1, 0>, 256, 1024}, {kstream<128, 8, 2, 0>, 128, 2048}, {kstream<256, 8, 2, 0>, 256, 4096},
  {kstream<128, 8, 1, 1>, 128, 1024}, {kstream<256, 4, 1, 1>, 256, 1024},
  {kstream<128, 8, 1, 2>, 128, 1024}, {kstream<256, 4, 1, 2>, 256, 1024},
};
int64_t launch(int64_t id, int64_t gu, int64_t h, int64_t s, int64_t M, int64_t n, int64_t stream) {
  const E& e = T[id];
  dim3 grid((unsigned)((n + e.per_block - 1) / e.per_block), (unsigned)M);
  const uint8_t* a = (const uint8_t*)gu; uint8_t* b = (uint8_t*)h; const float* c = (const float*)s; int nn = (int)n;
  void* args[] = {&a, &b, &c, &nn};
  return (int64_t)cudaLaunchKernel((const void*)e.fn, grid, dim3(e.threads), args, 0, (cudaStream_t)stream);
}
'''
CU_NAMES = ["cu_triv_t128v8", "cu_triv_t256v8", "cu_triv_t512v8", "cu_triv_t256v4", "cu_triv_t128v8u2", "cu_triv_t256v8u2",
            "cu_fast_t128v8", "cu_fast_t256v4", "cu_exact_t128v8", "cu_exact_t256v4"]

@triton.jit
def _tri_stream(gu_ptr, h_ptr, n, nb, BLOCK: tl.constexpr):
    pid = tl.program_id(0); m = (pid // nb).to(tl.int64); offs = (pid % nb) * BLOCK + tl.arange(0, BLOCK); mask = offs < n
    g = tl.load(gu_ptr + m * 2 * n + offs, mask=mask).to(tl.float32)
    u = tl.load(gu_ptr + m * 2 * n + n + offs, mask=mask).to(tl.float32)
    tl.store(h_ptr + m * n + offs, (g + u).to(tl.float8e4nv), mask=mask)

def tri_stream(gu, h8, BLOCK, nw):
    M, n = h8.shape; nb = triton.cdiv(n, BLOCK)
    _tri_stream[(M * nb,)](gu, h8, n, nb, BLOCK=BLOCK, num_warps=nw)

def build():
    from torch.utils.cpp_extension import load_inline
    bd = tempfile.mkdtemp(prefix="verify_baseline_")
    ext = load_inline("verify_baseline_stream", cpp_sources="int64_t launch(int64_t id, int64_t gu, int64_t h, int64_t s, "
                      "int64_t M, int64_t n, int64_t stream);", cuda_sources=CUDA_SRC, functions=["launch"],
                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], build_directory=bd, verbose=False)
    return ext, bd

def fns_for(ext, sts, gu, h8s, s):
    # h8s: dict name -> its own output buffer (all functions read the same gu)
    f = {}
    for v, st in sts.items(): f[v] = (lambda st=st, h=h8s[v]: BL.run(st, gu, h, s))
    f["base_v0"] = lambda h=h8s["base_v0"]: C.baseline_v0(gu, h, s)
    stream = lambda: torch.cuda.current_stream().cuda_stream
    for i, nm in enumerate(CU_NAMES):
        f[nm] = (lambda i=i, h=h8s[nm]: ext.launch(i, gu.data_ptr(), h.data_ptr(), s.data_ptr(), gu.shape[0], h.shape[1], stream()))
    for B, nw in ((1024, 4), (2048, 8), (4096, 8)):
        nm = f"tri_triv_b{B}w{nw}"; f[nm] = (lambda B=B, nw=nw, h=h8s[nm]: tri_stream(gu, h, B, nw))
    return f

NAMES = None

def main():
    global NAMES
    print("GPU:", torch.cuda.get_device_name(0), os.environ.get("CUDA_VISIBLE_DEVICES"), flush=True)
    t0 = time.time(); ext, bd = build(); print(f"built in {time.time() - t0:.0f} s", flush=True)
    try:
        # correctness of the exact-SiLU and fast-SiLU reference kernels (so their timings mean something)
        n = 12288; gu = C.make_gu(300, n, seed=3); s = C.static_scale(C.reference(gu, ("identity",), ("identity",)))
        ref = C.reference(gu, ("identity",), ("identity",))
        for i in (6, 7, 8, 9):
            h = torch.full((300, n), 0x7F, device=DEV, dtype=torch.uint8).view(F8)
            ext.launch(i, gu.data_ptr(), h.data_ptr(), s.data_ptr(), 300, n, torch.cuda.current_stream().cuda_stream)
            torch.cuda.synchronize(); out = h.float() * s
            print(f"   {CU_NAMES[i]}: rel err {((out - ref).norm() / ref.norm()).item():.4f}", flush=True)

        print("== A. same buffers (bench.py's method: graphs of reps_for(M) calls, 9 interleaved rounds, median us/call)",
              flush=True)
        for key in ("8B", "32B"):
            n = C.MODELS[key]["n"]
            sts = {v: BL.setup(key, v) for v in BL.VARIANTS}
            for M in C.MS:
                gu = C.make_gu(M, n, seed=M); s = C.static_scale(C.reference(gu, ("identity",), ("identity",)))
                names = list(sts) + ["base_v0"] + CU_NAMES + [f"tri_triv_b{B}w{nw}" for B, nw in ((1024, 4), (2048, 8), (4096, 8))]
                h8s = {nm: torch.empty(M, n, device=DEV, dtype=F8) for nm in names}
                fns = fns_for(ext, sts, gu, h8s, s)
                t = C.bench_graphs(fns, iters=20 if M <= 256 else 10, reps=C.reps_for(M))
                byts = M * n * 5
                best_triv = min((t[nm][0], nm) for nm in names if "triv" in nm)
                line = "  ".join(f"{nm}={t[nm][0]:.3f}" for nm in names)
                print(f"   {key} M={M}: {line}", flush=True)
                print(f"   {key} M={M}: v2 {t['v2'][0]:.3f} us ({byts / t['v2'][0] / 1e6:.3f} TB/s) | best trivial-math "
                      f"stream {best_triv[1]} {best_triv[0]:.3f} us ({byts / best_triv[0] / 1e6:.3f} TB/s) | v2 / best = "
                      f"{t['v2'][0] / best_triv[0]:.4f} | exact-SiLU best {min(t['cu_exact_t128v8'][0], t['cu_exact_t256v4'][0]):.3f}"
                      f" | fast-SiLU best {min(t['cu_fast_t128v8'][0], t['cu_fast_t256v4'][0]):.3f} | base_v0 {t['base_v0'][0]:.3f}"
                      f" | max spread {max(x[1] for x in t.values()) * 100:.1f}%", flush=True)
                del gu, h8s, fns; torch.cuda.empty_cache()

        print("== B. L2-neutral: each graph cycles through K buffer sets (K * 5 B * M * n >= 150 MB); us per call", flush=True)
        for key, Ms in (("8B", (1024, 2048, 4096, 8192)), ("32B", (512, 1024, 2048, 8192))):
            n = C.MODELS[key]["n"]; sts = {v: BL.setup(key, v) for v in BL.VARIANTS}
            for M in Ms:
                K = max(2, -(-150_000_000 // (5 * M * n)))
                sets = []
                for k in range(K):
                    gu = C.make_gu(M, n, seed=M + k); s = C.static_scale(C.reference(gu, ("identity",), ("identity",)))
                    sets.append((gu, s, {nm: torch.empty(M, n, device=DEV, dtype=F8) for nm in ("v2", "v2_l1na", "base_v0", "cu_triv_t128v8")}))
                def cyc(kind):
                    def f():
                        for gu, s, hs in sets:
                            if kind in sts: BL.run(sts[kind], gu, hs[kind], s)
                            elif kind == "base_v0": C.baseline_v0(gu, hs[kind], s)
                            else: ext.launch(0, gu.data_ptr(), hs[kind].data_ptr(), s.data_ptr(), M, n, torch.cuda.current_stream().cuda_stream)
                    return f
                def same(kind):
                    gu, s, hs = sets[0]
                    def f():
                        for _ in range(K):
                            if kind in sts: BL.run(sts[kind], gu, hs[kind], s)
                            elif kind == "base_v0": C.baseline_v0(gu, hs[kind], s)
                            else: ext.launch(0, gu.data_ptr(), hs[kind].data_ptr(), s.data_ptr(), M, n, torch.cuda.current_stream().cuda_stream)
                    return f
                kinds = ("v2", "v2_l1na", "base_v0", "cu_triv_t128v8")
                fns = {**{f"{k}@rot": cyc(k) for k in kinds}, **{f"{k}@same": same(k) for k in kinds}}
                reps = max(1, C.reps_for(M) // K)
                t = C.bench_graphs(fns, iters=10, reps=reps)
                print(f"   {key} M={M} K={K}: " + "  ".join(f"{nm}={t[nm][0] / K:.2f}" for nm in fns) +
                      f"  | v2 rot/same {t['v2@rot'][0] / t['v2@same'][0]:.4f}, base_v0 rot/same "
                      f"{t['base_v0@rot'][0] / t['base_v0@same'][0]:.4f}, v2/base_v0 (rot) {t['v2@rot'][0] / t['base_v0@rot'][0]:.4f}"
                      f", v2/stream (rot) {t['v2@rot'][0] / t['cu_triv_t128v8@rot'][0]:.4f}", flush=True)
                del sets, fns; torch.cuda.empty_cache()

        print("== C. input-value independence (v2): random vs zeros vs inputs full of inf / NaN / huge values", flush=True)
        st = BL.setup("8B", "v2"); n = 12288
        for M in (1, 64, 256, 2048, 8192):
            gr = C.make_gu(M, n, seed=1); gz = torch.zeros_like(gr)
            gx = gr.clone(); gx.view(-1)[::3] = float("inf"); gx.view(-1)[1::3] = float("nan"); gx.view(-1)[2::7] = -3e38
            s = torch.full((1,), 0.01, device=DEV)
            hs = [torch.empty(M, n, device=DEV, dtype=F8) for _ in range(3)]
            fns = {nm: (lambda g=g, h=h: BL.run(st, g, h, s)) for nm, g, h in (("random", gr, hs[0]), ("zeros", gz, hs[1]), ("special", gx, hs[2]))}
            t = C.bench_graphs(fns, iters=20 if M <= 256 else 10, reps=C.reps_for(M))
            print(f"   8B M={M}: " + "  ".join(f"{k}={v[0]:.3f}" for k, v in t.items()), flush=True)
            del gr, gz, gx, hs; torch.cuda.empty_cache()
    finally:
        shutil.rmtree(bd, ignore_errors=True)
    print("done", flush=True)

if __name__ == "__main__":
    main()

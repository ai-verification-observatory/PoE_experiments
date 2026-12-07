"""Naive emulator-vs-cuBLAS check (no dispatch catalog): the three Qwen3-4B layer-20 FFN GEMMs saved by ffn_chain_test.py, run through
cuBLAS the way HF calls them (F.linear, BF16 output) and the way M2's honest GEMM does (torch.mm, out_dtype=float32), for
several token counts M, and compared bit for bit with the single-walk CPU emulator (the CUTLASS target). Records the kernels."""
import sys, time
import numpy as np, torch, torch.nn.functional as F

data, repo_src = sys.argv[1:3]
sys.path.insert(0, repo_src)
from tc_profiles import get_profile
from tc_emulator import TensorCoreEmulator

T, D, FF = 256, 2560, 9728
load = lambda name, shape: torch.from_numpy(np.fromfile(f"{data}/{name}.bin", dtype=np.float32).reshape(shape))
gemms = {"gate_proj": (load("emu_rms_out", (T, D)), load("gate_w", (D, FF))),          # A [M, K], B = W^T [K, N]
         "up_proj": (load("emu_rms_out", (T, D)), load("up_w", (D, FF))),
         "down_proj": (load("emu_down_input", (T, FF)), load("down_w", (FF, D)))}
emu = TensorCoreEmulator(get_profile("H100", "bf16", "fp32"))

def kernels(fn):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as p: fn(); torch.cuda.synchronize()
    return sorted({e.name for e in p.events() if e.device_type == torch.autograd.DeviceType.CUDA})

print(f"torch {torch.__version__}, CUDA {torch.version.cuda}, cuBLAS {torch.backends.cuda.preferred_blas_library()}, "
      f"GPU {torch.cuda.get_device_name()}", flush=True)
print(f"{'M':>5s} {'GEMM':9s} | {'F.linear BF16 out':>22s} | {'mm out_dtype=FP32':>22s} | kernels (BF16 out ; FP32 out)")
for M in [1, 16, 64, 100, 256, 1024]:
    for g, (A, B) in gemms.items():
        A = A.repeat((M + T - 1) // T, 1)[:M]                      # M > 256: the 256 captured tokens repeated
        a, w = A.bfloat16().cuda(), B.T.contiguous().bfloat16().cuda()   # w as stored by HF: [out, in]
        y16 = F.linear(a, w).float().cpu(); y32 = torch.mm(a, w.T, out_dtype=torch.float32).cpu()
        k16, k32 = kernels(lambda: F.linear(a, w)), kernels(lambda: torch.mm(a, w.T, out_dtype=torch.float32))
        t0 = time.time(); e32 = torch.from_numpy(emu.matmul(A.numpy(), B.numpy()))      # emulator FP32 accumulator
        e16 = e32.bfloat16().float()                                                      # RN epilogue to BF16
        d16 = (e16 != y16).float().mean().item(); d32 = (e32.view(torch.int32) != y32.view(torch.int32)).float().mean().item()
        r32 = ((e32.double() - y32.double()).norm() / y32.double().norm()).item()
        short = lambda ks: ",".join(k.split("<")[0][:60] for k in ks)
        print(f"{M:5d} {g:9s} | {d16:8.3%} BF16 differ   | {d32:7.3%} FP32 differ ({r32:.0e}) | {short(k16)} ; {short(k32)}  "
              f"[emu {time.time() - t0:.0f}s]", flush=True)

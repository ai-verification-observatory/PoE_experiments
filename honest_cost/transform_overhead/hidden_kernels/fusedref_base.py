"""The reference fused baseline ("codex_base" in the result rows): an independently written gate/up FP8 GEMM with SiLU * up
fused, no transform, frozen on 2026-10-29 and timed in the same job as every fused module. Do not edit.
Fair gate/up FP8 GEMM baselines with FP32 exp2/rcp SiLU.

Canonical W8 is always [all gate rows | all up rows].  The fused path uses only
an offline row permutation into [gate panel | up panel] groups; no rotation.
"""
import math
import torch
import triton
import triton.language as tl
from hidden_kernels import common as C
from hidden_kernels import baseline as B

BASE_VARIANTS = ["ref_unfused", "base_fused"]
CONFIGS = {
    "base_fused": (64, 128, 3),
    "base_fused_legacy": (64, 128, 3),
    "base_fused_n32": (32, 128, 3),
    "base_fused_n32k256": (32, 256, 3),
    "base_fused_n32k512": (32, 512, 2),
    "base_fused_tma_n32": (32, 128, 3),
    "base_fused_tma_n32k256": (32, 256, 3),
    "base_fused_n128": (128, 128, 3),
    "base_fused_k256": (64, 256, 3),
    "base_fused_n128k256": (128, 256, 2),
    "base_fused_tma": (64, 128, 3),
    "base_fused_tma_n128": (128, 128, 3),
    "base_fused_tma_k256": (64, 256, 3),
}


def pair_weights(W8, group):
    """Return fixed row permutation [gate[group], up[group]] for each panel."""
    if not isinstance(W8, torch.Tensor) or W8.ndim != 2 or W8.shape[0] % (2*group):
        raise ValueError("invalid canonical weight shape or pairing group")
    n, d = W8.shape[0]//2, W8.shape[1]
    return W8.reshape(2, n//group, group, d).permute(1,0,2,3).contiguous().reshape(2*n,d)


def setup_base(key, W8, config="base_fused"):
    if key not in C.MODELS or config not in CONFIGS:
        raise ValueError("unknown fused baseline model/configuration")
    d, n = C.MODELS[key]["d"], C.MODELS[key]["n"]
    if (not isinstance(W8, torch.Tensor) or not W8.is_cuda or W8.dtype != C.F8
            or W8.shape != (2*n,d) or not W8.is_contiguous() or W8.data_ptr()%16):
        raise ValueError("W8 must be aligned contiguous CUDA FP8 canonical [2n,d]")
    bn, bk, stages = CONFIGS[config]
    if config=="base_fused":
        bn=32 if key=="8B" else 128
    # The reference extension is initialized outside capture, inside the GPU job.
    ref_st = B.setup(key,"v2")
    return dict(W8=W8, canonical_W8=W8, d=d, n=n, key=key,
                U=("identity",), V=("identity",), per_token=False,
                W8_pair=pair_weights(W8,bn), pair_group=bn,
                config=config, BK=bk, stages=stages, ref_st=ref_st, gu_scratch={})


def validate(st,x8,h8,sx,sw,s):
    if not all(isinstance(t,torch.Tensor) for t in (x8,h8,sx,sw,s)):
        raise TypeError("x8, h8 and scales must be tensors")
    M=x8.shape[0] if x8.ndim==2 else 0
    if not (1<=M<=256) or x8.shape!=(M,st["d"]) or h8.shape!=(M,st["n"]):
        raise ValueError("expected x8 [1<=M<=256,d], h8 [M,n]")
    if x8.dtype!=C.F8 or h8.dtype!=C.F8:
        raise TypeError("inputs/output must use float8_e4m3fn")
    device=x8.device
    if (not x8.is_cuda or h8.device!=device or st["W8"].device!=device
            or not x8.is_contiguous() or not h8.is_contiguous()
            or x8.data_ptr()%16 or h8.data_ptr()%16):
        raise ValueError("input/output device, contiguity or alignment mismatch")
    for scale in (sx,sw,s):
        if (scale.device!=device or scale.dtype!=torch.float32 or scale.numel()!=1
                or not scale.is_contiguous() or scale.data_ptr()%16):
            raise ValueError("scales must be aligned contiguous scalar FP32 on the input device")
    return M


def run_ref_unfused(st,x8,h8,sx,sw,s):
    M=validate(st,x8,h8,sx,sw,s)
    key=(M,x8.device)
    if key not in st["gu_scratch"]:
        st["gu_scratch"][key]=torch.empty((M,2*st["n"]),device=x8.device,dtype=torch.bfloat16)
    gu=st["gu_scratch"][key]
    with torch.cuda.device(x8.device):
        torch._scaled_mm(x8,st["W8"].t(),scale_a=sx,scale_b=sw,
                         out_dtype=torch.bfloat16,use_fast_accum=True,out=gu)
        B.run(st["ref_st"],gu,h8,s)


@triton.jit
def _pair_gemm(X,W,H,SX,SW,S,M,N:tl.constexpr,D:tl.constexpr,
               BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
    pm=tl.program_id(0).to(tl.int64)
    pn=tl.program_id(1).to(tl.int64)
    rm=pm*BM+tl.arange(0,BM)
    rn=pn*(2*BN)+tl.arange(0,2*BN)
    rk=tl.arange(0,BK)
    acc=tl.zeros((BM,2*BN),tl.float32)
    for k0 in range(tl.cdiv(D,BK)):
        kk=k0*BK+rk
        a=tl.load(X+rm[:,None]*D+kk[None,:],(rm[:,None]<M)&(kk[None,:]<D),0.0)
        b=tl.load(W+rn[None,:]*D+kk[:,None],(rn[None,:]<2*N)&(kk[:,None]<D),0.0)
        acc=tl.dot(a,b,acc)
    acc=acc*(tl.load(SX)*tl.load(SW))
    pair=tl.permute(tl.reshape(acc,(BM,2,BN)),(0,2,1))
    gate,up=tl.split(pair)
    scale=tl.load(S)
    e=tl.exp2(gate*-1.4426950408889634)
    den=tl.fma(scale,e,scale)
    rec=tl.inline_asm_elementwise("rcp.approx.ftz.f32 $0, $1;","=f,f",[den],dtype=tl.float32,is_pure=True,pack=1)
    y=(gate*rec)*up
    col=pn*BN+tl.arange(0,BN)
    z=tl.minimum(tl.maximum(y,-448.),448.).to(tl.float8e4nv)
    tl.store(H+rm[:,None]*N+col[None,:],z,(rm[:,None]<M)&(col[None,:]<N))


def run_base_fused(st,x8,h8,sx,sw,s):
    M=validate(st,x8,h8,sx,sw,s)
    w=st["W8_pair"]
    if (w.device!=x8.device or w.dtype!=C.F8 or w.shape!=(2*st["n"],st["d"])
            or not w.is_contiguous() or w.data_ptr()%16):
        raise ValueError("invalid paired weight storage")
    bk,stages=st["BK"],st["stages"]
    use_tma=st["config"].startswith("base_fused_tma")
    if st["config"]=="base_fused":
        # Fixed shape dispatch, selected by measured same-job comparisons.
        # Both branches use the same fixed gate/up panel permutation.
        use_tma=M>16
        bk=128 if use_tma else 256
        stages=3 if use_tma or st["key"]=="8B" else 2
    if use_tma:
        from hidden_kernels import fusedref_base_tma as T
        with torch.cuda.device(x8.device):
            T.run(st,x8,h8,sx,sw,s,M,bk=bk,stages=stages)
        return
    bm=16 if M<=16 else 64
    bn=st["pair_group"]
    with torch.cuda.device(x8.device):
        _pair_gemm[(triton.cdiv(M,bm),triton.cdiv(st["n"],bn))](
            x8,w,h8,sx,sw,s,M,st["n"],st["d"],bm,bn,bk,
            num_warps=4,num_stages=stages)

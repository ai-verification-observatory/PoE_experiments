"""Part of the reference fused baseline (fusedref_base.py), frozen on 2026-10-29. Do not edit.
TMA-loaded paired FP8 GEMM, with compiler-managed pipeline/barriers."""
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor


@triton.jit
def _gemm(X,W,H,SX,SW,S,M,N:tl.constexpr,D:tl.constexpr,
          BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
    pm=tl.program_id(0)
    pn=tl.program_id(1)
    acc=tl.zeros((BM,2*BN),tl.float32)
    for k0 in range(tl.cdiv(D,BK)):
        a=X.load([pm*BM,k0*BK])
        b=W.load([pn*(2*BN),k0*BK])
        acc=tl.dot(a,b.T,acc)
    acc=acc*(tl.load(SX)*tl.load(SW))
    pair=tl.permute(tl.reshape(acc,(BM,2,BN)),(0,2,1))
    gate,up=tl.split(pair)
    scale=tl.load(S)
    den=tl.fma(scale,tl.exp2(gate*-1.4426950408889634),scale)
    rec=tl.inline_asm_elementwise('rcp.approx.ftz.f32 $0, $1;','=f,f',[den],dtype=tl.float32,is_pure=True,pack=1)
    y=(gate*rec)*up
    z=tl.minimum(tl.maximum(y,-448.),448.).to(tl.float8e4nv)
    rm=pm.to(tl.int64)*BM+tl.arange(0,BM)
    col=pn.to(tl.int64)*BN+tl.arange(0,BN)
    tl.store(H+rm[:,None]*N+col[None,:],z,(rm[:,None]<M)&(col[None,:]<N))


def run(st,x8,h8,sx,sw,s,M,bk=None,stages=None):
    bm,bn=64,st['pair_group']
    bk=st['BK'] if bk is None else bk
    stages=st['stages'] if stages is None else stages
    # setup/run_base_fused already validate exact extents, dtype, contiguous
    # strides and16B bases. TMA uses zero padding for partial token tiles.
    xd=TensorDescriptor.from_tensor(x8,[bm,bk])
    wd=TensorDescriptor.from_tensor(st['W8_pair'],[2*bn,bk])
    _gemm[(triton.cdiv(M,bm),triton.cdiv(st['n'],bn))](
        xd,wd,h8,sx,sw,s,M,st['n'],st['d'],bm,bn,bk,
        num_warps=4,num_stages=stages)

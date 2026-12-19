# e2e_decode.py: what does the hidden-side transform cost a whole decode step of Qwen3-32B at 32k context?
# The MLP-level overheads (OVERHEAD_TABLES.md) leave out everything else in the step (attention over the KV cache, the
# attention projections, norms, LM head). This harness runs the full model's decode step:
#   per layer: add+RMSNorm+FP8 quant (Triton) -> QKV GEMM (cuBLAS FP8) -> q/k RMSNorm + RoPE + KV-cache write (Triton)
#              -> attention over the cache (torch SDPA, GQA) -> FP8 quant (Triton) -> O GEMM (cuBLAS FP8)
#              -> add+RMSNorm+FP8 quant -> MLP (variant) ; final add+RMSNorm, BF16 LM head, argmax
# Weights: the real Qwen3-32B BF16 master, quantised to FP8 with one scale per tensor (as in hidden_speed.py);
# activations FP8 with static per-tensor scales calibrated on corpus text. KV cache BF16, prefilled with B distinct
# 32k-token slices of the corpus (public-domain novels). The decode step is captured as one CUDA graph per variant.
# MLP variants (between the GEMMs, the hidden_kernels module interface):
#   separate-kernel setting (vLLM/SGLang): v2 (baseline: SiLU*up -> FP8), b32 (blockhaar_a), b256 (blockhaar_b),
#                                          had (hadamard_b), none (no MLP: the MLP's share of the step)
#   fused setting (TensorRT-LLM-like):     id (fusedblock_b identity GEMM+SiLU), f256 (fusedblock_b b = 256), v2, none
# Timing uses the unabsorbed weights for every variant (step time does not depend on weight values); that each
# transformed model is the same model is checked separately on real activations with weights that absorb U and V.
#   python -m hidden_kernels.e2e_decode gate               small checks: Triton kernels, SDPA decode rate, 8B anchor vs HF
#   python -m hidden_kernels.e2e_decode run SETTING B      SETTING in {sep, fused}, B sequences of 32k tokens
import os, sys, time, json, math, glob, gc
import numpy as np
import torch, triton, triton.language as tl
import torch.nn.functional as Fn
from safetensors import safe_open
from hidden_kernels import common as C

HERE = os.path.dirname(os.path.abspath(__file__))
CORPUS = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(HERE))), "common", "corpus")   # the four novels
NOVELS = ("les_miserables", "war_and_peace", "count_of_monte_cristo", "moby_dick")
F8 = torch.float8_e4m3fn
JOB = os.environ.get("SLURM_JOB_ID", str(os.getpid()))
LMAX = 32768                     # context: 32,767 prompt tokens + the decoded one
EXTRA = 32                       # cache room beyond LMAX for the greedy continuation check
RES = f"{HERE}/results/e2e_decode.jsonl"

def snap(repo):
    from common.paths import snapshot
    return snapshot(repo)                                        # under <POE_MODEL_CACHE>

def log(**rec):
    os.makedirs(os.path.dirname(RES), exist_ok=True)
    rec = dict(**rec, job=JOB, time=time.strftime("%Y-%m-%dT%H:%M:%S"))
    with open(RES, "a") as f: f.write(json.dumps(rec, default=str) + "\n")

def fp8_tensor(W):
    s = (W.float().abs().amax() / 448).clamp(min=1e-12)
    return (W.float() / s).clamp(-448, 448).to(F8), s.reshape(1).float()

def gemm8(a8, sa, w8, sw, out):
    torch._scaled_mm(a8, w8.t(), scale_a=sa, scale_b=sw, out_dtype=torch.bfloat16, out=out, use_fast_accum=True)

# ------------------------------------------------------------------------------------------------------ Triton kernels
@triton.jit
def _norm_kernel(x_ptr, dl_ptr, w_ptr, o8_ptr, ob_ptr, s_ptr, D, eps, HAS_DELTA: tl.constexpr, OUT_F8: tl.constexpr,
                 BLOCK: tl.constexpr):
    # per row: x += delta (stored back, BF16), y = RMSNorm(x) * w, written as FP8 (static scale) or BF16
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK); m = offs < D
    x = tl.load(x_ptr + row * D + offs, mask=m, other=0.).to(tl.float32)
    if HAS_DELTA:
        x = x + tl.load(dl_ptr + row * D + offs, mask=m, other=0.).to(tl.float32)
        xb = x.to(tl.bfloat16)
        tl.store(x_ptr + row * D + offs, xb, mask=m)
        x = xb.to(tl.float32)
    var = tl.sum(x * x, axis=0) / D
    y = ((x * tl.rsqrt(var + eps)).to(tl.bfloat16).to(tl.float32) * tl.load(w_ptr + offs, mask=m, other=0.).to(tl.float32)
         ).to(tl.bfloat16).to(tl.float32)
    if OUT_F8:
        y = y / tl.load(s_ptr)
        tl.store(o8_ptr + row * D + offs, tl.clamp(y, -448., 448.).to(tl.float8e4nv), mask=m)
    else:
        tl.store(ob_ptr + row * D + offs, y.to(tl.bfloat16), mask=m)

@triton.jit
def _qkrope_kernel(qkv_ptr, qn_ptr, kn_ptr, cos_ptr, sin_ptr, pos_ptr, seq_ptr, q_ptr, kc_ptr, vc_ptr, NQ, NKV, LM, eps,
                   HD: tl.constexpr):
    # program (token t, head h): h < NQ: q head -> RMSNorm, RoPE -> q_out; NQ <= h < NQ+NKV: k head -> RMSNorm, RoPE ->
    # k cache [seq, kv head, pos]; else v head -> v cache. Positions/sequences per token; the host checks pos < LM.
    t = tl.program_id(0).to(tl.int64); h = tl.program_id(1)
    HALF: tl.constexpr = HD // 2
    i = tl.arange(0, HALF)
    pos = tl.load(pos_ptr + t).to(tl.int64); sq = tl.load(seq_ptr + t).to(tl.int64)
    W = NQ + 2 * NKV
    src = qkv_ptr + t * W * HD + h * HD
    x1 = tl.load(src + i).to(tl.float32); x2 = tl.load(src + HALF + i).to(tl.float32)
    if h < NQ + NKV:
        r = tl.rsqrt((tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)) / HD + eps)
        if h < NQ:
            w1 = tl.load(qn_ptr + i).to(tl.float32); w2 = tl.load(qn_ptr + HALF + i).to(tl.float32)
        else:
            w1 = tl.load(kn_ptr + i).to(tl.float32); w2 = tl.load(kn_ptr + HALF + i).to(tl.float32)
        y1 = ((x1 * r).to(tl.bfloat16).to(tl.float32) * w1).to(tl.bfloat16).to(tl.float32)
        y2 = ((x2 * r).to(tl.bfloat16).to(tl.float32) * w2).to(tl.bfloat16).to(tl.float32)
        c = tl.load(cos_ptr + pos * HALF + i); s = tl.load(sin_ptr + pos * HALF + i)
        o1 = y1 * c - y2 * s; o2 = y2 * c + y1 * s
        if h < NQ:
            dst = q_ptr + (t * NQ + h) * HD
        else:
            dst = kc_ptr + ((sq * NKV + (h - NQ)) * LM + pos) * HD
        tl.store(dst + i, o1.to(tl.bfloat16)); tl.store(dst + HALF + i, o2.to(tl.bfloat16))
    else:
        dst = vc_ptr + ((sq * NKV + (h - NQ - NKV)) * LM + pos) * HD
        tl.store(dst + i, x1.to(tl.bfloat16)); tl.store(dst + HALF + i, x2.to(tl.bfloat16))

@triton.jit
def _quant_kernel(x_ptr, o_ptr, s_ptr, N, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK); m = offs < N
    y = tl.load(x_ptr + offs, mask=m, other=0.).to(tl.float32) / tl.load(s_ptr)
    tl.store(o_ptr + offs, tl.clamp(y, -448., 448.).to(tl.float8e4nv), mask=m)

def tri_norm(x, delta, w, eps, out8=None, outb=None, s=None):
    M, D = x.shape
    assert x.is_contiguous() and x.dtype == torch.bfloat16 and w.numel() == D
    assert delta is None or (delta.shape == x.shape and delta.is_contiguous())
    assert (out8 is None) != (outb is None)
    o = out8 if out8 is not None else outb
    assert o.shape == x.shape and o.is_contiguous()
    _norm_kernel[(M,)](x, delta if delta is not None else x, w, out8 if out8 is not None else x,
                       outb if outb is not None else x, s if s is not None else w, D, eps,
                       HAS_DELTA=delta is not None, OUT_F8=out8 is not None, BLOCK=triton.next_power_of_2(D), num_warps=16)

def tri_qkrope(qkv, qn, kn, cos, sin, pos, seq, q_out, kc, vc, NQ, NKV, HD, eps):
    M = qkv.shape[0]; LM = kc.shape[2]
    assert qkv.shape[1] == (NQ + 2 * NKV) * HD and qkv.is_contiguous() and q_out.is_contiguous()
    assert q_out.shape == (M, NQ, HD) and kc.is_contiguous() and vc.is_contiguous() and kc.shape == vc.shape
    assert pos.shape == (M,) and seq.shape == (M,) and cos.shape[1] == HD // 2
    _qkrope_kernel[(M, NQ + 2 * NKV)](qkv, qn, kn, cos, sin, pos, seq, q_out, kc, vc, NQ, NKV, LM, eps, HD=HD, num_warps=2)

def tri_quant(x, o, s):
    N = x.numel(); assert x.is_contiguous() and o.is_contiguous() and o.numel() == N
    _quant_kernel[(triton.cdiv(N, 4096),)](x, o, s, N, BLOCK=4096, num_warps=8)

# ------------------------------------------------------------------------------------------ torch reference small ops
def ref_rmsnorm(x, w, eps):
    hs = x.float(); hs = hs * torch.rsqrt(hs.pow(2).mean(-1, keepdim=True) + eps)
    return w * hs.to(torch.bfloat16)                                     # as Qwen3RMSNorm in transformers

def ref_quant(x, s):
    return (x.float() / s).clamp(-448, 448).to(F8)

# --------------------------------------------------------------------------------------------------------- the model
MLP_MODULES = {"v2": ("baseline", "v2"), "b32": ("blockhaar_a", "b32"), "b256": ("blockhaar_b", "b256"),
               "had": ("hadamard_b", "tc")}

class Model:
    def __init__(self, repo, B, lmax=LMAX + EXTRA, wmode="fp8", key=None):
        t0 = time.time()
        self.dir = snap(repo); cfg = json.load(open(f"{self.dir}/config.json"))
        self.d, self.n, self.NL = cfg["hidden_size"], cfg["intermediate_size"], cfg["num_hidden_layers"]
        self.NQ, self.NKV, self.HD = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
        self.eps, self.theta, self.V = cfg["rms_norm_eps"], cfg["rope_theta"], cfg["vocab_size"]
        self.B, self.lmax, self.wmode, self.key = B, lmax, wmode, key
        idx = json.load(open(f"{self.dir}/model.safetensors.index.json"))["weight_map"]
        fh = {}
        def get(k):
            f = idx[k]
            if f not in fh: fh[f] = safe_open(f"{self.dir}/{f}", "pt", device="cuda")
            return fh[f].get_tensor(k)
        self.get = get
        self.emb = get("model.embed_tokens.weight"); self.lm = get("lm_head.weight"); self.fnorm = get("model.norm.weight")
        self.layers = []
        for i in range(self.NL):
            p = f"model.layers.{i}."
            L = dict(inw=get(p + "input_layernorm.weight"), postw=get(p + "post_attention_layernorm.weight"),
                     qn=get(p + "self_attn.q_norm.weight"), kn=get(p + "self_attn.k_norm.weight"))
            qkv = torch.cat([get(p + f"self_attn.{x}_proj.weight") for x in "qkv"])
            gu = torch.cat([get(p + "mlp.gate_proj.weight"), get(p + "mlp.up_proj.weight")])
            o, dn = get(p + "self_attn.o_proj.weight"), get(p + "mlp.down_proj.weight")
            if wmode == "fp8":
                for nm, Wt in (("qkv", qkv), ("o", o), ("gu", gu), ("dn", dn)):
                    L[nm], L["s" + nm] = fp8_tensor(Wt)
            else:
                L.update(qkv=qkv, o=o, gu=gu, dn=dn)
            del qkv, gu, o, dn
            L["sc"] = {k: torch.ones(1, device="cuda") for k in ("ain", "aout", "min", "h")}   # static activation scales
            self.layers.append(L)
        fh.clear(); torch.cuda.synchronize(); torch.cuda.empty_cache()
        self.wbytes = self.lm.numel() * 2 + self.fnorm.numel() * 2 + sum(
            L[k].numel() * L[k].element_size() for L in self.layers for k in ("qkv", "o", "gu", "dn", "inw", "postw", "qn", "kn"))
        self.kc = torch.zeros(self.NL, B, self.NKV, lmax, self.HD, dtype=torch.bfloat16, device="cuda")
        self.vc = torch.zeros_like(self.kc)
        inv = 1.0 / (self.theta ** (torch.arange(0, self.HD, 2, dtype=torch.float64) / self.HD))
        ang = torch.arange(lmax, dtype=torch.float64)[:, None] * inv[None, :]
        self.cos = ang.cos().float().cuda().contiguous(); self.sin = ang.sin().float().cuda().contiguous()
        self.mlp = {}                                                            # variant -> (kind, per-layer state)
        print(f"model {repo} ({wmode}) loaded in {time.time() - t0:.0f} s; KV cache {2 * self.kc.numel() * 2 / 1e9:.1f} GB; "
              f"allocated {torch.cuda.memory_allocated() / 1e9:.1f} GB", flush=True)

    # ---------------- weight byte count (one decode step reads every weight once, the LM head included)
    def weight_bytes(self):
        return self.wbytes                                                       # counted at load (gate/up may be freed later)

    # ---------------- MLP variants
    def add_mlp(self, name):
        import importlib
        if name == "none": self.mlp[name] = ("none", None); return
        if name in MLP_MODULES:
            mod, var = MLP_MODULES[name]
            m = importlib.import_module(f"hidden_kernels.{mod}")
            self.mlp[name] = ("sep", (m, m.setup(self.key, var))); return
        raise ValueError(name)

    def add_fused(self, keep_gu):
        # fusedblock_b "id" and "b256" for every layer; both keep a permuted copy of the gate/up FP8 weights that depends only
        # on the weights, so the b256 states share the id states' copy. Unless keep_gu, each layer's plain gate/up FP8 is
        # freed once its copy exists (layers 0, 32, 63 keep it for the checks).
        import importlib
        m = importlib.import_module("hidden_kernels.fusedblock_b")
        s_id, s_f = [], []
        for i, L in enumerate(self.layers):
            a = m.setup("32B", "id", L["gu"]); f = m.setup("32B", "b256", L["gu"])
            assert torch.equal(a["Wp"].view(torch.uint8)[:64], f["Wp"].view(torch.uint8)[:64])
            f["Wp"] = a["Wp"]
            s_id.append(a); s_f.append(f)
            if not keep_gu and i not in (0, 32, 63): del L["gu"]
            torch.cuda.empty_cache()
        self.mlp["id"] = ("fused", (m, s_id)); self.mlp["f256"] = ("fused", (m, s_f))

    def mlp_run(self, name, i, L, m8, gu, h8, delta, ref=False):
        kind, obj = self.mlp[name]
        sc = L["sc"]
        if kind == "sep":
            mod, st = obj
            gemm8(m8, sc["min"], L["gu"], L["sgu"], gu)
            if ref:                                                              # calibration: exact transform in fp32
                y = C.reference(gu, st["U"], st["V"])
                sc["h"].copy_((y.abs().amax() / 448).clamp(min=1e-12).reshape(1))
                h8.copy_(ref_quant(y, sc["h"]))
            else:
                mod.run(st, gu, h8, sc["h"])
        elif kind == "fused":
            mod, sts = obj
            mod.run(sts[i], m8, h8, sc["min"], L["sgu"], sc["h"])
        gemm8(h8, sc["h"], L["dn"], L["sdn"], delta)

    # ---------------- one forward over M tokens (eager or captured); tokens [M], pos [M], seq [M] on the GPU
    def forward(self, tok, pos, seq, mlp="v2", path="tri", calib=False, kv_len=None, logits_rows=None, buf=None):
        M = tok.shape[0]; d, n, NQ, NKV, HD = self.d, self.n, self.NQ, self.NKV, self.HD
        b = buf or self.buffers(M)
        res = b["res"]; res.copy_(self.emb.index_select(0, tok))
        has_delta = False
        for i, L in enumerate(self.layers):
            sc = L["sc"]
            # attention block
            if path == "tri":
                tri_norm(res, b["delta"] if has_delta else None, L["inw"], self.eps, out8=b["a8"], s=sc["ain"])
            else:
                if has_delta: res.copy_(res + b["delta"])
                xn = ref_rmsnorm(res, L["inw"], self.eps)
                if calib: sc["ain"].copy_((xn.float().abs().amax() / 448).clamp(min=1e-12).reshape(1))
                b["a8"].copy_(ref_quant(xn, sc["ain"]))
            gemm8(b["a8"], sc["ain"], L["qkv"], L["sqkv"], b["qkv"])
            kc, vc = self.kc[i], self.vc[i]
            if path == "tri":
                tri_qkrope(b["qkv"], L["qn"], L["kn"], self.cos, self.sin, pos, seq, b["q"], kc, vc, NQ, NKV, HD, self.eps)
            else:
                self.ref_qkrope(b["qkv"], L, pos, seq, b["q"], kc, vc)
            if kv_len is None:                                                   # prefill of one sequence: causal
                s0 = int(seq[0])                                                 # (eager only)
                q = b["q"].view(1, M, NQ, HD).transpose(1, 2)
                o = Fn.scaled_dot_product_attention(q, kc[s0:s0 + 1, :, :M], vc[s0:s0 + 1, :, :M], is_causal=True,
                                                    enable_gqa=True)
                ob = o.transpose(1, 2).reshape(M, NQ * HD)
            else:                                                                # decode: one token per sequence
                q = b["q"].view(M, NQ, 1, HD)
                o = Fn.scaled_dot_product_attention(q, kc[:, :, :kv_len], vc[:, :, :kv_len], enable_gqa=True)
                ob = o.reshape(M, NQ * HD)
            if path == "tri":
                tri_quant(ob.contiguous() if not ob.is_contiguous() else ob, b["o8"], sc["aout"])
            else:
                if calib: sc["aout"].copy_((ob.float().abs().amax() / 448).clamp(min=1e-12).reshape(1))
                b["o8"].copy_(ref_quant(ob, sc["aout"]))
            gemm8(b["o8"], sc["aout"], L["o"], L["so"], b["delta"])
            # MLP block
            if path == "tri":
                tri_norm(res, b["delta"], L["postw"], self.eps, out8=b["m8"], s=sc["min"])
            else:
                res.copy_(res + b["delta"])
                xn = ref_rmsnorm(res, L["postw"], self.eps)
                if calib: sc["min"].copy_((xn.float().abs().amax() / 448).clamp(min=1e-12).reshape(1))
                b["m8"].copy_(ref_quant(xn, sc["min"]))
            if self.mlp[mlp][0] == "none":
                has_delta = False
            else:
                self.mlp_run(mlp, i, L, b["m8"], b["gu"], b["h8"], b["delta"], ref=(path != "tri" and calib))
                has_delta = True
        rows = logits_rows if logits_rows is not None else slice(None)
        if path == "tri":
            tri_norm(res, b["delta"] if has_delta else None, self.fnorm, self.eps, outb=b["xn"])
            xn = b["xn"]
        else:
            if has_delta: res.copy_(res + b["delta"])
            xn = ref_rmsnorm(res, self.fnorm, self.eps)
        logits = xn[rows] @ self.lm.t()
        return logits

    def ref_qkrope(self, qkv, L, pos, seq, q_out, kc, vc):
        M = qkv.shape[0]; NQ, NKV, HD = self.NQ, self.NKV, self.HD
        x = qkv.view(M, NQ + 2 * NKV, HD)
        q = ref_rmsnorm(x[:, :NQ], L["qn"], self.eps); k = ref_rmsnorm(x[:, NQ:NQ + NKV], L["kn"], self.eps)
        v = x[:, NQ + NKV:]
        c = torch.cat([self.cos[pos.long()], self.cos[pos.long()]], -1).to(torch.bfloat16)[:, None]
        s = torch.cat([self.sin[pos.long()], self.sin[pos.long()]], -1).to(torch.bfloat16)[:, None]
        rot = lambda t: torch.cat([-t[..., HD // 2:], t[..., :HD // 2]], -1)
        q = q * c + rot(q) * s; k = k * c + rot(k) * s
        q_out.copy_(q)
        kc[seq.long(), :, pos.long()] = k; vc[seq.long(), :, pos.long()] = v

    def buffers(self, M):
        d, n, NQ, NKV, HD = self.d, self.n, self.NQ, self.NKV, self.HD
        z = lambda *s, dt=torch.bfloat16: torch.zeros(*s, dtype=dt, device="cuda")
        return dict(res=z(M, d), delta=z(M, d), a8=z(M, d, dt=F8), qkv=z(M, (NQ + 2 * NKV) * HD), q=z(M, NQ, HD),
                    o8=z(M, NQ * HD, dt=F8), m8=z(M, d, dt=F8), gu=z(M, 2 * n), h8=z(M, n, dt=F8), xn=z(M, d))

# ------------------------------------------------------------------------------------------------------- corpus text
def corpus_tokens(tok, name, start, count):
    ids = tok(open(f"{CORPUS}/{name}.txt", encoding="utf-8").read(), add_special_tokens=False)["input_ids"]
    assert len(ids) >= start + count, (name, len(ids))
    return ids[start:start + count]

# --------------------------------------------------------------------------------------------------------------- gate
def gate():
    torch.manual_seed(0)
    # 1. Triton kernels vs torch on small shapes
    for M, D in ((1, 5120), (3, 5120), (64, 4096)):
        x = torch.randn(M, D, device="cuda").bfloat16(); dl = torch.randn(M, D, device="cuda").bfloat16()
        w = (torch.rand(D, device="cuda") + 0.5).bfloat16(); s = torch.tensor([0.02], device="cuda")
        x1 = x.clone(); o8 = torch.empty(M, D, dtype=F8, device="cuda")
        tri_norm(x1, dl, w, 1e-6, out8=o8, s=s)
        xr = x + dl; ref8 = ref_quant(ref_rmsnorm(xr, w, 1e-6), s)
        e_res = (x1.float() - xr.float()).abs().max().item()
        e_q = ((o8.float() - ref8.float()).abs() > 0).float().mean().item()
        e_qv = ((o8.float() - ref8.float()).abs() / ref8.float().abs().clamp(min=1)).max().item()
        ob = torch.empty(M, D, dtype=torch.bfloat16, device="cuda"); tri_norm(x.clone(), None, w, 1e-6, outb=ob)
        e_b = ((ob.float() - ref_rmsnorm(x, w, 1e-6).float()).abs() / ref_rmsnorm(x, w, 1e-6).float().abs().clamp(min=1e-2)).max().item()
        print(f"norm M={M} D={D}: residual max diff {e_res:.2e}, fp8 codes differing {e_q:.2e} (max rel {e_qv:.3f}), "
              f"bf16 out max rel {e_b:.2e}", flush=True)
        assert e_res == 0 and e_qv <= 0.13 and e_b < 2e-2
        q8 = torch.empty(M, D, dtype=F8, device="cuda"); tri_quant(x, q8, s)
        assert torch.equal(q8.float(), ref_quant(x, s).float()), "quant mismatch"
    # q/k norm + RoPE + cache write vs the torch reference
    class T: pass
    NQ, NKV, HD, LM, Bq = 8, 2, 128, 64, 3
    inv = 1.0 / (1e6 ** (torch.arange(0, HD, 2, dtype=torch.float64) / HD))
    ang = torch.arange(LM, dtype=torch.float64)[:, None] * inv[None, :]
    m = T(); m.NQ, m.NKV, m.HD, m.eps = NQ, NKV, HD, 1e-6
    m.cos, m.sin = ang.cos().float().cuda(), ang.sin().float().cuda()
    for M, pos_l, seq_l in ((3, [5, 63, 0], [0, 1, 2]), (5, [0, 1, 2, 3, 4], [1, 1, 1, 1, 1])):
        qkv = torch.randn(M, (NQ + 2 * NKV) * HD, device="cuda").bfloat16()
        L = dict(qn=(torch.rand(HD, device="cuda") + .5).bfloat16(), kn=(torch.rand(HD, device="cuda") + .5).bfloat16())
        pos = torch.tensor(pos_l, device="cuda", dtype=torch.int32); seq = torch.tensor(seq_l, device="cuda", dtype=torch.int32)
        assert int(pos.max()) < LM and int(seq.max()) < Bq
        kc1 = torch.zeros(Bq, NKV, LM, HD, dtype=torch.bfloat16, device="cuda"); vc1 = torch.zeros_like(kc1)
        kc2, vc2 = kc1.clone(), vc1.clone()
        q1 = torch.empty(M, NQ, HD, dtype=torch.bfloat16, device="cuda"); q2 = torch.empty_like(q1)
        tri_qkrope(qkv, L["qn"], L["kn"], m.cos, m.sin, pos, seq, q1, kc1, vc1, NQ, NKV, HD, 1e-6)
        Model.ref_qkrope(m, qkv, L, pos, seq, q2, kc2, vc2)
        eq = (q1.float() - q2.float()).abs().max().item(); ek = (kc1.float() - kc2.float()).abs().max().item()
        ev = (vc1.float() - vc2.float()).abs().max().item()
        rq = eq / q2.float().abs().max().item(); rk = ek / kc2.float().abs().max().item()
        print(f"qkrope M={M}: max |dq| {eq:.3e} ({rq:.2e} of max), |dk| {ek:.3e} ({rk:.2e}), |dv| {ev:.1e} "
              f"(the reference rounds cos/sin and the products to bf16)", flush=True)
        assert rq < 0.02 and rk < 0.02 and ev == 0
    # 2. SDPA decode rate at 32k (random data) vs the KV-read floor
    for Bq in (1, 4):
        q = torch.randn(Bq, 64, 1, 128, device="cuda").bfloat16()
        k = torch.randn(Bq, 8, LMAX, 128, device="cuda").bfloat16(); v = torch.randn_like(k)
        f = lambda s: Fn.scaled_dot_product_attention(q, k, v, enable_gqa=True)
        g = torch.cuda.CUDAGraph()
        f(0); torch.cuda.synchronize()
        with torch.cuda.graph(g):
            for _ in range(20): f(0)
        g.replay(); torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(10): g.replay()
        e1.record(); torch.cuda.synchronize()
        us = e0.elapsed_time(e1) * 1e3 / 200
        floor = 2 * k.numel() * 2 / C.HBM_BW * 1e6
        print(f"SDPA decode B={Bq} L={LMAX}: {us:.1f} us per layer (KV read floor {floor:.1f} us, {floor / us:.2f} of it)", flush=True)
        del q, k, v
    torch.cuda.empty_cache()
    # 3. anchor: this model code vs transformers on Qwen3-8B (BF16 weights, BF16 GEMMs; reference small ops)
    from transformers import AutoTokenizer, AutoModelForCausalLM
    repo = "Qwen/Qwen3-8B"
    tk = AutoTokenizer.from_pretrained(snap(repo))
    ids = corpus_tokens(tk, "moby_dick", 5000, 96)
    hf = AutoModelForCausalLM.from_pretrained(snap(repo), dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
    with torch.no_grad():
        ref = hf(torch.tensor([ids], device="cuda")).logits[0].float()
    del hf; gc.collect(); torch.cuda.empty_cache()
    mo = Model(repo, B=1, lmax=256, wmode="bf16")
    mo.gemm_bf16 = True
    with torch.no_grad():
        lg = bf16_forward(mo, ids)
    d = (lg - ref).abs(); rel = d.max().item() / ref.abs().max().item()
    agree = (lg.argmax(-1) == ref.argmax(-1)).float().mean().item()
    print(f"ANCHOR 8B vs transformers (96 tokens, prefill 95 + decode 1): max |dlogit| {d.max().item():.3f} "
          f"({rel:.2e} of max |logit|), top-1 agreement {agree:.3f}", flush=True)
    assert agree >= 0.95
    print("GATE PASS", flush=True)

def bf16_forward(mo, ids):
    # the anchor path: this file's layer code with BF16 weights and BF16 GEMMs, reference small ops; prefill of all but the
    # last token through the cache, then the last token as a decode step: returns logits for every position
    d, n, NQ, NKV, HD = mo.d, mo.n, mo.NQ, mo.NKV, mo.HD
    P = len(ids) - 1
    def run(tokens, pos, kv_len):
        M = len(tokens)
        tok = torch.tensor(tokens, device="cuda"); posg = torch.tensor(pos, device="cuda", dtype=torch.int32)
        seq = torch.zeros(M, device="cuda", dtype=torch.int32)
        res = mo.emb.index_select(0, tok)
        for i, L in enumerate(mo.layers):
            xn = ref_rmsnorm(res, L["inw"], mo.eps)
            qkv = (xn @ L["qkv"].t()).contiguous()
            q = torch.empty(M, NQ, HD, dtype=torch.bfloat16, device="cuda")
            mo.ref_qkrope(qkv, L, posg, seq, q, mo.kc[i], mo.vc[i])
            if kv_len is None:
                o = Fn.scaled_dot_product_attention(q.view(1, M, NQ, HD).transpose(1, 2), mo.kc[i][:1, :, :M],
                                                    mo.vc[i][:1, :, :M], is_causal=True, enable_gqa=True)
                o = o.transpose(1, 2).reshape(M, NQ * HD)
            else:
                o = Fn.scaled_dot_product_attention(q.view(M, NQ, 1, HD), mo.kc[i][:, :, :kv_len], mo.vc[i][:, :, :kv_len],
                                                    enable_gqa=True).view(M, NQ * HD)
            res = res + o @ L["o"].t()
            xn = ref_rmsnorm(res, L["postw"], mo.eps)
            gu = xn @ L["gu"].t()
            res = res + (Fn.silu(gu[:, :n]) * gu[:, n:]) @ L["dn"].t()
        return ref_rmsnorm(res, mo.fnorm, mo.eps) @ mo.lm.t()
    a = run(ids[:P], list(range(P)), None)
    b = run(ids[P:], [P], P + 1)
    return torch.cat([a, b]).float()

# ---------------------------------------------------------------------------------------------------------------- run
def run(setting, B):
    B = int(B); assert setting in ("sep", "fused") and B in (1, 2, 4)
    from transformers import AutoTokenizer
    repo = "Qwen/Qwen3-32B"
    gpu = str(torch.cuda.get_device_properties(0).uuid)
    print(f"e2e decode: setting {setting}, B={B}, context {LMAX}; GPU {gpu}", flush=True)
    mo = Model(repo, B=B, key="32B")
    tk = AutoTokenizer.from_pretrained(mo.dir)
    variants = (["v2", "b32", "b256", "had", "none"] if setting == "sep" else
                (["id", "f256", "v2", "none"] if B == 1 else ["id", "f256", "none"]))
    P = LMAX - 1
    # calibration of the static activation scales (reference small ops, exact transform) on 2048 tokens
    mo.add_mlp("v2")
    cal = corpus_tokens(tk, "moby_dick", 200_000, 2048)
    with torch.no_grad():
        mo.forward(torch.tensor(cal, device="cuda"), torch.arange(2048, device="cuda", dtype=torch.int32),
                   torch.zeros(2048, device="cuda", dtype=torch.int32), mlp="v2", path="ref", calib=True)
    print("calibrated: e.g. layer 0 scales " + str({k: round(float(v), 5) for k, v in mo.layers[0]["sc"].items()}), flush=True)
    # prefill B distinct 32k-token slices (Triton path, baseline MLP)
    texts = [corpus_tokens(tk, NOVELS[s], 2000, P + 64) for s in range(B)]
    t0 = time.time()
    with torch.no_grad():
        for s in range(B):
            lg = mo.forward(torch.tensor(texts[s][:P], device="cuda"), torch.arange(P, device="cuda", dtype=torch.int32),
                            torch.full((P,), s, device="cuda", dtype=torch.int32), mlp="v2", path="tri", logits_rows=slice(P - 1, P))
            nxt = int(lg.argmax(-1)); print(f"prefill seq {s} ({NOVELS[s]}): {P} tokens, next-token argmax {nxt!r} "
                                            f"({tk.decode([nxt])!r}), actual next {tk.decode([texts[s][P]])!r}", flush=True)
            torch.cuda.empty_cache()
    torch.cuda.synchronize(); print(f"prefill {B} x {P} tokens in {time.time() - t0:.0f} s", flush=True)
    # decode inputs: each sequence's actual next token at position P
    dec_tok = torch.tensor([texts[s][P] for s in range(B)], device="cuda")
    dec_pos = torch.full((B,), P, device="cuda", dtype=torch.int32); dec_seq = torch.arange(B, device="cuda", dtype=torch.int32)
    buf = mo.buffers(B)
    # check 1: Triton path vs reference small ops on one real decode step (baseline MLP)
    with torch.no_grad():
        l_tri = mo.forward(dec_tok, dec_pos, dec_seq, mlp="v2", path="tri", kv_len=LMAX, buf=buf).float()
        l_ref = mo.forward(dec_tok, dec_pos, dec_seq, mlp="v2", path="ref", kv_len=LMAX).float()
    dd = (l_tri - l_ref).abs().max().item()
    print(f"CHECK tri vs ref decode step: max |dlogit| {dd:.3f} (max |logit| {l_ref.abs().max().item():.1f}), argmax equal "
          f"{bool(torch.equal(l_tri.argmax(-1), l_ref.argmax(-1)))}", flush=True)
    log(phase="check_tri_ref", setting=setting, B=B, max_dlogit=dd, argmax_equal=bool(torch.equal(l_tri.argmax(-1), l_ref.argmax(-1))))
    # fused setting: from here on the MLP's gate/up live in fusedblock_b's permuted copy (v2 kept only at B = 1)
    if setting == "fused": mo.add_fused(keep_gu=("v2" in variants))
    for v in variants:
        if v not in mo.mlp: mo.add_mlp(v)
    print(f"variants ready: {list(mo.mlp)}; allocated {torch.cuda.memory_allocated() / 1e9:.1f} GB", flush=True)
    # check 2: every variant's MLP kernel vs the exact transform, on the real decode input of layers 0 / 32 / 63
    check_mlps(mo, variants, dec_tok, dec_pos, dec_seq, buf)
    # check 3: transformed weights (U, V absorbed into gate/up and down) reproduce the baseline MLP on real inputs
    check_absorbed(mo, variants, buf)
    # CUDA graphs: one decode step per variant
    graphs, outs = {}, {}
    for v in variants:
        with torch.no_grad():
            for _ in range(2): mo.forward(dec_tok, dec_pos, dec_seq, mlp=v, path="tri", kv_len=LMAX, buf=buf)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                outs[v] = mo.forward(dec_tok, dec_pos, dec_seq, mlp=v, path="tri", kv_len=LMAX, buf=buf)
        g.replay(); torch.cuda.synchronize()
        ok = bool(torch.isfinite(outs[v].float()).all())
        print(f"graph {v}: captured, replay finite {ok}, argmax {outs[v].argmax(-1).tolist()}", flush=True)
        if mo.mlp[v][0] == "fused" and mo.mlp[v][1][0].error_flag(mo.mlp[v][1][1][0]):
            raise SystemExit(f"fusedblock_b error flag set after the {v} graph replay")
        graphs[v] = g
    # timing: rounds of 30 replays per variant, order rotated per round; NVML energy per batch
    import pynvml
    pynvml.nvmlInit()
    uu = gpu.replace("GPU-", "")
    hdl = next(h for h in (pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(pynvml.nvmlDeviceGetCount()))
               if pynvml.nvmlDeviceGetUUID(h).replace("GPU-", "") == uu)
    res = {v: [] for v in variants}; pw = {v: [] for v in variants}
    for r in range(6):
        order = variants[r % len(variants):] + variants[:r % len(variants)]
        for v in order:
            g = graphs[v]
            for _ in range(5): g.replay()
            torch.cuda.synchronize()
            E0 = pynvml.nvmlDeviceGetTotalEnergyConsumption(hdl); w0 = time.perf_counter()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(30): g.replay()
            e1.record(); torch.cuda.synchronize()
            E1 = pynvml.nvmlDeviceGetTotalEnergyConsumption(hdl); wall = time.perf_counter() - w0
            ms = e0.elapsed_time(e1) / 30
            res[v].append(ms); pw[v].append((E1 - E0) / 1e3 / wall)
            log(phase="time", setting=setting, B=B, variant=v, round=r, step_ms=ms, power_w=pw[v][-1], gpu_uuid=gpu)
    for v in variants:
        if mo.mlp[v][0] == "fused" and mo.mlp[v][1][0].error_flag(mo.mlp[v][1][1][0]):
            raise SystemExit(f"fusedblock_b error flag set during timing ({v})")
    base = "v2" if setting == "sep" else "id"
    tb = float(np.mean(res[base]))
    kv_bytes = 2 * mo.NL * B * mo.NKV * LMAX * mo.HD * 2
    floor_ms = (mo.weight_bytes() + kv_bytes) / C.HBM_BW * 1e3
    print(f"\nSTEP floor (weights {mo.weight_bytes() / 1e9:.2f} GB + KV {kv_bytes / 1e9:.2f} GB at 3.35 TB/s): {floor_ms:.2f} ms", flush=True)
    for v in variants:
        t = float(np.mean(res[v]))
        print(f"STEP {setting} B={B} {v:5s}: {t:7.3f} ms (rounds {min(res[v]):.3f}-{max(res[v]):.3f}), vs {base} "
              f"{100 * (t - tb) / tb:+6.2f} % = {1e3 * (t - tb) / mo.NL:+6.2f} us per layer; power {np.mean(pw[v]):.0f} W; "
              f"floor/step {floor_ms / t:.2f}", flush=True)
        log(phase="summary", setting=setting, B=B, variant=v, step_ms=t, rounds=res[v], base=base, base_ms=tb,
            overhead_pct=100 * (t - tb) / tb, per_layer_us=1e3 * (t - tb) / mo.NL, power_w=float(np.mean(pw[v])),
            floor_ms=floor_ms, weight_bytes=mo.weight_bytes(), kv_bytes=kv_bytes, gpu_uuid=gpu, context=LMAX)
    # greedy continuation of sequence 0 (eager, baseline MLP), as a sanity check of the whole model
    gen = []
    with torch.no_grad():
        t, p = dec_tok.clone(), P
        for k in range(24):
            lg = mo.forward(t, torch.full((B,), p, device="cuda", dtype=torch.int32), dec_seq, mlp=base, path="tri",
                            kv_len=p + 1, buf=buf)
            t = lg.argmax(-1); gen.append(int(t[0])); p += 1
            if p >= mo.lmax: break
    print(f"GREEDY seq 0 after ...{tk.decode(texts[0][P - 30:P + 1])!r}: {tk.decode(gen)!r}", flush=True)
    print("E2E DONE", flush=True)

def check_mlps(mo, variants, tok, pos, seq, buf):
    # the MLP kernels on the real decode-step inputs: capture m8 of layers 0, 32, 63 from one eager step, then each
    # variant's kernel output vs the exact float32 transform (README criterion: 3.5 % whole, 6 % worst token)
    caps = {}
    orig = mo.mlp_run
    def spy(name, i, L, m8, gu, h8, delta, ref=False):
        if i in (0, 32, 63): caps[i] = m8.clone()
        return orig(name, i, L, m8, gu, h8, delta, ref)
    mo.mlp_run = spy
    with torch.no_grad(): mo.forward(tok, pos, seq, mlp="v2" if "v2" in variants else variants[0], path="tri", kv_len=LMAX, buf=buf)
    mo.mlp_run = orig
    for v in variants:
        kind, obj = mo.mlp[v]
        if kind == "none": continue
        for i, m8 in caps.items():
            L = mo.layers[i]; M = m8.shape[0]
            gu = torch.empty(M, 2 * mo.n, dtype=torch.bfloat16, device="cuda")
            gemm8(m8, L["sc"]["min"], L["gu"], L["sgu"], gu)
            st = obj[1] if kind == "sep" else obj[1][i]
            y = C.reference(gu, st["U"], st["V"])
            s = (y.abs().amax() / 448).clamp(min=1e-12).reshape(1)
            h8 = torch.full((M, mo.n), float("nan"), device="cuda").to(F8)
            if kind == "sep": obj[0].run(st, gu, h8, s)
            else: obj[0].run(st, m8, h8, L["sc"]["min"], L["sgu"], s)
            torch.cuda.synchronize()
            yh = h8.float() * s
            e = ((yh - y).norm() / y.norm()).item()
            ew = max(((yh[t] - y[t]).norm() / y[t].norm()).item() for t in range(M))
            fin = bool(torch.isfinite(yh).all())
            print(f"CHECK mlp {v:5s} layer {i:2d}: rel err {e:.4f}, worst token {ew:.4f}, finite {fin}", flush=True)
            log(phase="check_mlp", variant=v, layer=i, rel_err=e, worst_token=ew, finite=fin)
            assert fin and e <= 0.035 and ew <= 0.06, (v, i, e, ew)

def check_absorbed(mo, variants, buf):
    # weights that absorb the transform (gate/up rows: U W; down columns: W V; from the BF16 master, then FP8) give the
    # MLP of the BF16 master (fp32 reference) to FP8 accuracy, for layers 0 / 32 / 63 on a random 4-token input
    for i in (0, 32, 63):
        L = mo.layers[i]; p = f"model.layers.{i}.mlp."
        gW = torch.cat([mo.get(p + "gate_proj.weight"), mo.get(p + "up_proj.weight")]).float()
        dW = mo.get(p + "down_proj.weight").float()
        torch.manual_seed(i); x = torch.randn(4, mo.d, device="cuda") * 0.5           # random stand-in input (4 tokens)
        x8, sx = fp8_tensor(x)
        xr = x8.float() * sx
        gu = xr @ gW.t(); y_exact = (Fn.silu(gu[:, :mo.n]) * gu[:, mo.n:]) @ dW.t()
        for v in variants:
            kind, obj = mo.mlp[v]
            if kind == "none": continue
            st = obj[1] if kind == "sep" else obj[1][i]
            U, V = st["U"], st["V"]
            Ut = ("block", U[1].t().contiguous()) if U[0] == "block" else (("kron", [f.t().contiguous() for f in U[1]]) if U[0] == "kron" else U)
            gWa = torch.cat([C.apply_spec(gW[:mo.n].t().contiguous(), Ut).t(), C.apply_spec(gW[mo.n:].t().contiguous(), Ut).t()])
            dWa = C.apply_spec(dW.contiguous(), V)                              # rows of W_down times V
            g8, sg = fp8_tensor(gWa); d8, sd = fp8_tensor(dWa)
            gu8 = torch.empty(4, 2 * mo.n, dtype=torch.bfloat16, device="cuda"); gemm8(x8, sx, g8, sg, gu8)
            yv = C.reference(gu8, U, V); sh = (yv.abs().amax() / 448).clamp(min=1e-12).reshape(1)
            h8 = torch.full((4, mo.n), float("nan"), device="cuda").to(F8)
            if kind == "sep": obj[0].run(st, gu8, h8, sh)
            else:
                # fusedblock_b caches its permuted weight copy by data_ptr (_WP): a new tensor at a freed address would get a
                # stale copy, so the cache is cleared first (the timed states keep their own references)
                obj[0]._WP.clear()
                st2 = obj[0].setup("32B", "id" if v == "id" else "b256", g8)
                obj[0].run(st2, x8, h8, sx, sg, sh); torch.cuda.synchronize()
                if obj[0].error_flag(st2): raise SystemExit(f"fusedblock_b error flag in the absorbed check ({v})")
                obj[0]._WP.clear(); del st2
            out = torch.empty(4, mo.d, dtype=torch.bfloat16, device="cuda"); gemm8(h8, sh, d8, sd, out)
            torch.cuda.synchronize()
            e = ((out.float() - y_exact).norm() / y_exact.norm()).item()
            print(f"CHECK absorbed {v:5s} layer {i:2d}: MLP output vs exact BF16-master MLP: rel err {e:.4f}", flush=True)
            log(phase="check_absorbed", variant=v, layer=i, rel_err=e)
            assert e < 0.08, (v, i, e)
            del gWa, dWa, g8, d8
        del gW, dW; torch.cuda.empty_cache()

if __name__ == "__main__":
    with torch.no_grad():
        if sys.argv[1] == "gate": gate()
        else: run(sys.argv[2], sys.argv[3])

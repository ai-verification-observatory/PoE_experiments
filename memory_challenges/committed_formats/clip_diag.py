# Committed formats, diagnostic (CPU, about a minute): where EQ8's error comes from on single Qwen3-8B tensors, residual-only
# rotation (gain folded, Haar seed 1000; QR on the CPU, so the draw equals the GPU one up to float rounding), with the
# declared residual-only codebook (results/codebooks/Qwen3-8B__resid.json). Per tensor: rel. MSE of EQ8 RTN, the share
# of weights beyond the outermost level and their share of the squared error, the kurtosis of the tile-normalised
# weights (Gaussian 3), and the median over tiles of max / median RMS of the 128 row segments in a tile.
# Usage (from the repository root): PYTHONPATH=. python memory_challenges/committed_formats/clip_diag.py > memory_challenges/committed_formats/results/clip_diag.txt
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import torch
import quality as Q
from huggingface_hub import snapshot_download
from safetensors import safe_open

p = snapshot_download("Qwen/Qwen3-8B", local_files_only=True)
idx = json.load(open(f"{p}/model.safetensors.index.json"))["weight_map"]
def get(k):
    with safe_open(f"{p}/{idx[k]}", "pt") as f: return f.get_tensor(k)
g = torch.Generator().manual_seed(1000); A = torch.randn(4096, 4096, generator=g, dtype=torch.float64)
Qm, R = torch.linalg.qr(A); Qm = Qm * torch.sign(torch.diagonal(R)).unsqueeze(0)
lv = torch.tensor(json.load(open(f"{HERE}/results/codebooks/Qwen3-8B__resid.json"))["levels"])
print(f"declared codebook (resid): outer levels {lv[0]:.3f} / {lv[-1]:.3f}")
for L, t, norm in [(21, "self_attn.q_proj", "input_layernorm"), (21, "self_attn.k_proj", "input_layernorm"),
                   (10, "self_attn.v_proj", "input_layernorm"), (2, "mlp.up_proj", "post_attention_layernorm"),
                   (2, "mlp.gate_proj", "post_attention_layernorm"), (20, "mlp.gate_proj", "post_attention_layernorm")]:
    W = get(f"model.layers.{L}.{t}.weight").double() * get(f"model.layers.{L}.{norm}.weight").double()
    W = (W @ Qm).to(torch.bfloat16).float()
    c, Wq, S = Q.eq8_rtn(W, lv); Se = Q.expand(S, *W.shape); z = W / Se; e = ((Wq - W) / Se) ** 2
    clip = z.abs() > lv[-1]
    rr = W.reshape(W.shape[0] // 128, 128, -1, 128).pow(2).mean(3).sqrt()
    spread = (rr.amax(1) / rr.median(1).values).median().item()
    print(f"layer {L} {t}: rel MSE {((Wq - W).pow(2).sum() / W.pow(2).sum()).item():.2e}; {clip.float().mean().item():.4f} of the "
          f"weights lie beyond the outermost level and carry {((e * clip).sum() / e.sum()).item():.0%} of the squared error; "
          f"kurtosis {(z ** 4).mean().item():.1f}; row-segment RMS max/median in a tile {spread:.1f} (median over tiles)")

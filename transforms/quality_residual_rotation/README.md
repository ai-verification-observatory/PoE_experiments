# Residual rotation: what a dense rotation costs in model quality

Proof-of-Exhaustion needs a generic dense random (Haar) rotation of the residual stream folded into the declared
weights, which are then quantised to the deployed format. **Does a model rotated before quantisation lose more to
quantisation than the unrotated one?** Two settings:

1. **High precision** (the realistic one): every low-precision training or quantisation recipe keeps higher-precision
   master weights, and for the models here they are public (Qwen's FP8 and RedHat's INT4 checkpoints of Qwen3 are
   post-training quantisations of Qwen's BF16 releases). So the rotation goes into the BF16 master and the rotated model
   is quantised **once**, with the publisher's recipe. Every row is compared with the BF16 master.
2. **Low precision:** no master; the published quantised checkpoint is rotated and re-quantised to its own format
   (a second quantisation). Compared with the published checkpoint.

## Answer (high precision; KL per token vs the BF16 master on 16 × 2048 WikiText-2 tokens; one Haar draw, seed 1000)

| | published | GPTQ, unrotated | GPTQ, rotated | rotated / unrotated | RTN, unrotated | RTN, rotated |
|---|---|---|---|---|---|---|
| Qwen3-1.7B FP8 | 0.0101 | 0.0082 | 0.0115 | 1.40 | 0.0101 | 0.0306 |
| Qwen3-8B FP8 | 0.0056 | 0.0047 | 0.0053 | 1.13 | 0.0057 | 0.0149 |
| Qwen3-0.6B INT4 | 0.120 | 0.120 | 0.095 | 0.79 | 0.221 | 0.489 |
| Qwen3-1.7B INT4 | 0.100 | 0.099 | 0.165 | 1.67 | 0.182 | 0.375 |
| Qwen3-8B INT4 | 0.062 | 0.060 | 0.057 | 0.95 | 0.100 | 0.188 |
| Qwen3-14B INT4 | 0.066 | 0.063 | 0.052 | 0.82 | 0.115 | 0.183 |
| Qwen3-32B INT4 | 0.089 | 0.088 | 0.084 | 0.95 | 0.533 | 0.265 |

- **With GPTQ, rotating the master costs nothing for INT4** at 0.6B, 8B, 14B and 32B (0.79–0.95 of the unrotated KL,
  and below the published checkpoint), but 1.67× at 1.7B. FP8 pays 13% (8B) and 40% (1.7B), i.e. 0.0006 and 0.0033
  nats per token; the rotated FP8 models stay within 14% of Qwen's own FP8.
- **Round-to-nearest after rotation costs 1.6–3×**, except at 32B, where RedHat's symmetric scheme fails under plain
  RTN and rotation halves the KL. GPTQ is needed.
- **Provenance check:** every published checkpoint was made from exactly these masters (identical unquantised
  tensors), and Qwen's FP8 checkpoints are bit for bit round-to-nearest of the masters. Our unrotated GPTQ reproduces
  RedHat's quality (within 0–4%), not their bits.
- **Why 1.7B INT4, and a fix.** Not the seed (0.165, 0.181, 0.169 over three draws) and not the folding of the norm
  gains: the whole excess is layer 2's `down_proj`, which carries Qwen3-1.7B's super weight (input channel 1821, 99.93%
  of the input energy). The rotation spreads that nearly empty column over all rows, and GPTQ cannot compensate there
  (our reading: its dampening drowns the other channels' Hessian when one channel holds 99.93%). **Pinning** the
  super-weight direction (Haar on the other d − 1 dimensions) brings 1.7B to 0.095, below unrotated and RedHat's; but it
  costs 0.6B and 8B 20–40% against Haar, so pin only such extreme super channels.
- **RoPE fix:** a one-ulp difference in RoPE frequencies between the first run's model construction and
  `from_pretrained` made two identical masters differ by KL 0.0005–0.0008. Fixed and every row rerun: no row moved by
  more than 1.7% from the fix itself (2.4% with GPTQ rebuilt); every conclusion stands.
- **FP4A8** (MXFP4 weights, MXFP8 activations, Blackwell's block-scaled formats, simulated on Hopper): with GPTQ,
  rotation helps (rotated / unrotated 0.87 at 1.7B, 0.93 at 8B); rotation makes the MXFP8 activations about 45%
  costlier; FP4A8 itself is far lossier than FP8 (KL 0.18 and 0.10 for the rotated GPTQ models).

**Low precision** (KL vs the published checkpoint; floor = the published weights re-quantised without rotation):

| Checkpoint | floor | rotated, RTN | rotated, GPTQ |
|---|---|---|---|
| Qwen3-1.7B FP8 | 0.0007 | 0.0308 | 0.0111 |
| Qwen3-8B FP8 | 0.0006 | 0.0150 | 0.0051 |
| Qwen3-8B INT4 | 0.0055 | 0.2029 | 0.0617 |
| Qwen3-32B INT4 (ours) | 0.0028 | 0.1831 | 0.0672 |
| gpt-oss-20b (MXFP4 experts) | 0.0000 | 0.6555 | 0.2251 |

Re-quantising rotated published weights needs GPTQ, and costs about as much as the publisher's own quantisation. The
analysis notebook also covers the other sizes, gpt-oss with pinned routing, and INT8 activations (W8A8, W4A8). The
high-precision setting is the one that answers the question; the low-precision one is the earlier, harder variant.

**Caveats:** one Haar draw per row (three for 0.6B and 1.7B in the diagnosis); KL on 16 × 2048 tokens; FP8 GPTQ uses
dampening 0.01 (Qwen publishes no GPTQ recipe). Detectability of the same honest models: `../../transforms/detectability/`.

## Files
| Path | What |
|---|---|
| `analysis.ipynb`, `figures/01_*.png` | every table and figure of both settings, from the saved rows (CPU, under a minute) |
| `high_precision.ipynb` | the high-precision record: provenance check, tables, the 1.7B diagnosis and pinned rotation, the RoPE-fix rerun, FP4A8, results in brief (reads the rows; not re-executed for this repository) |
| `low_precision.ipynb` | the low-precision record: a GPU notebook that ran the experiments itself (about 125 GB of downloads and hours of H100 time); outputs as they ran |
| `../../common/master_rotation.py` | the high-precision pipeline: models, folding and rotation, llm-compressor quantisation, evaluation, detectability per GEMM; one job per unit and model |
| `../../common/fp4a8.py` | the FP4A8 rows: MXFP4/MXFP8 quantisers and GPTQ on the MXFP4 grid |
| `master_diagnose.py`, `figures/diag_*.png` | the 1.7B diagnosis (per-layer KL, per-module error, outlier map) |
| `results/high_precision/{rows, fp4a8/rows, diag, rope_rerun/rows}/`, `results/low_precision/` | the rows |

## Running it
From the repository root, `PYTHONPATH=.`, `POE_SCRATCH` set, `HF_HOME` pointing at a Hugging Face cache (models and
datasets are downloaded on first use; then `HF_HUB_OFFLINE=1`). One H100 80 GB per job:
```bash
python common/master_rotation.py rtn Qwen/Qwen3-8B-FP8              # units: rtn, gptq, haar_gptq, pin
python common/master_rotation.py haar_gptq RedHatAI/Qwen3-8B-quantized.w4a16
python common/fp4a8.py haar_gptq Qwen/Qwen3-8B                      # units: rtn, gptq, haar_gptq
python transforms/quality_residual_rotation/master_diagnose.py RedHatAI/Qwen3-1.7B-quantized.w4a16
```
| Model | CPU RAM per job | Minutes for units rtn / gptq / haar_gptq |
|---|---|---|
| Qwen3-0.6B, 1.7B | 100 GB | 4–8 |
| Qwen3-8B | 160 GB | 12 / 14 / 18 |
| Qwen3-14B | 250 GB | 20 / 22 / 28 |
| Qwen3-32B | 400 GB | 35 / 45 / 55 |

- Rows already in a results file are skipped, so a job can simply be rerun.
- Environment: `MASTER_OUT_DIR` (default `transforms/quality_residual_rotation/results/high_precision`), `MASTER_M2_OUT_DIR`
  (default `transforms/detectability/results/high_precision`), `MASTER_SAVE=0` keeps no checkpoints, `MASTER_ROPE_AB=1` also logs
  each row's KL under the first run's GPU-computed RoPE (the RoPE-fix rerun ran with `MASTER_SAVE=0 MASTER_ROPE_AB=1`
  into `results/high_precision/rope_rerun`).
- The `haar_gptq` unit keeps its quantised checkpoints in `results/high_precision/checkpoints/` (not in git): the honest
  models of the detectability study, and the input of `master_diagnose.py` and the cheater-cost study's `diff_fp8.py`.
- Software: torch 2.14.1 + cu130, transformers 5.x, llm-compressor 0.14.0 and compressed-tensors 0.19.0 (installed
  with `--no-deps`; see `low_precision.ipynb`, "Quantisation tools"). `requirements.txt` lists the versions.

Row labels: `m1a` = FP8, `m1b` = INT4, `m1c` = gpt-oss MXFP4 (the "M1" quality experiments); "M2" = detectability.
`m1_results/checkpoints/Qwen3-{14B,32B}-w4a16-asym-g64` names our own INT4 checkpoints in the low-precision rows.

# Neuron-side transforms: what they cost in model quality

The memory challenges need a transform of the MLP's hidden (neuron) side on top of the residual rotation
(`../../memory_challenges/redteam/README.md`, section 3): U un-mixes the gate and up outputs online before SiLU, V
re-mixes h, and down_proj absorbs it. Both are folded into the BF16 master in float64, then the model is quantised once.
**How far is the result from the unrotated BF16 master, and does a low KL mean maintained benchmark accuracy?**

## Answer (Qwen3-8B)
- **Version 1 of the declared table** (independent U for gate and up) **with the kernels' 1 × 128 FP8 activations:**
  +11.7% to +18.2% over residual-only with GPTQ, +10.6% to +15.3% with RTN, all resolved (section "Version 1" below).
  The transformed models' KL is within 0.0003 of version 0's; the relative cost is higher because residual-only gains 3%
  from the finer activation scales.
- Version 0 (one U for gate and up, per-token FP8 activations), the tables right below:
- **MXFP4 W4A8 with GPTQ:** every transform is equal to or better than residual-only: Hadamard −5.1%, FlatQuant −2.9%,
  blocks −1.9% to −2.6% (mean of 3 draws; resolved except block32, marginal).
- **FP8 W8A8 with GPTQ:** the transforms cost +10% to +14% over residual-only (at most +0.0024 KL), within the 0.01
  predicted before the runs.
- **RTN:** +2% to +7% (MXFP4), +8% to +11% (FP8).
- **Benchmarks** (MXFP4 W4A8 GPTQ; ARC-Easy, ARC-Challenge, HellaSwag, MMLU; 6 draws per rotated kind): the format costs
  about 1–1.7 points on the 4-task mean against the master's 71.8; **no transform adds a measurable accuracy cost**, and
  draw-to-draw spread is small (sd 0.2–0.6 points; SpinQuant's 6–13 points at W4A4 do not appear at W4A8). Hadamard's
  5.5% lower KL barely shows in the benchmarks: KL resolves what they can barely see.

Version 0: KL over all 146 WikiText-2 windows of 2048 tokens (draw 1; paired bootstrap 95% CI of the difference to
residual-only; each cell RTN / GPTQ):

| Transform | MXFP4 W4A8 KL146 | vs residual-only | FP8 W8A8 KL146 | vs residual-only |
|---|---|---|---|---|
| unrotated | 0.1393 / 0.1060 | −0.1163 / +0.0084 | 0.0100 / 0.0090 | −0.0139 / −0.0058 |
| residual-only | 0.2556 / 0.0975 | | 0.0239 / 0.0148 | |
| block32 | 0.2613 / 0.0960 | +0.0057 / −0.0016 | 0.0268 / 0.0163 | +0.0029 / +0.0015 |
| block128 | 0.2745 / 0.0961 | +0.0189 / −0.0015 | 0.0267 / 0.0168 | +0.0028 / +0.0020 |
| block256 | 0.2705 / 0.0964 | +0.0149 / −0.0012 | 0.0266 / 0.0172 | +0.0027 / +0.0024 |
| Hadamard | 0.2653 / **0.0923** | +0.0097 / **−0.0053** | 0.0258 / 0.0165 | +0.0018 / +0.0017 |
| FlatQuant | 0.2710 / 0.0942 | +0.0154 / −0.0033 | 0.0264 / 0.0166 | +0.0025 / +0.0017 |

Three neuron-side draws per transform (seeds 5000, 6000, 7000; residual Haar fixed at 1000), mean relative to
residual-only, with the verdict rule fixed before the runs (d = KL − residual-only, s = √(s_draw² + s_job²): resolved
if |mean d| > 2s and every per-draw paired CI excludes 0 with that sign; not resolved if |mean d| < s; marginal
otherwise):

| Transform | FP8 RTN | FP8 GPTQ | MXFP4 RTN | MXFP4 GPTQ |
|---|---|---|---|---|
| block 32 | +10.4% resolved | +11.2% resolved | +1.8% marginal | −2.6% marginal |
| block 128 | +10.7% resolved | +11.4% resolved | +5.1% resolved | −2.1% resolved |
| block 256 | +11.0% resolved | +14.1% resolved | +6.9% resolved | −1.9% resolved |
| Hadamard | +8.3% resolved | +10.2% resolved | +2.5% resolved | −5.1% resolved |
| FlatQuant | +9.7% resolved | +13.2% resolved | +4.1% resolved | −2.9% resolved |

### Version 1 with the kernels' activation format (FP8 W8A8)
The declared table's version 1 (`../../memory_challenges/declared_table/pipeline_v1.py`) draws an independent U_up for
up, of the same type as U (block: its own Haar block; FlatQuant: its own factors; Hadamard: the same H with its own
signs); gate, V, the permutation and Q are version 0's. The block-FP8 kernels of `../transform_overhead/` quantise
activations per token and group of 128 channels, Qwen's FP8 format. These rows measure that deployment:
`NQ_VERSION=v1 NQ_ACT=fp8g128` (the activation quantiser is bit-equal to the kernels' `quant_groups`), FP8 W8A8, RTN and
GPTQ, three draws, two cross-job repeats of residual-only, all 146 windows (`results_v1/`; jobs 9719–9738, one H100
SXM, 2026-12-07 00:16–01:20 CET). Anchors pass as for version 0: in float64 every v1 transform reproduces the master's
logits (8B, first 4 layers, ≤ 1.1e-14); the identity transform is bit-equal to residual-only in all six format and
quantiser cases. Mean KL146 of three draws (relative to residual-only); every cell resolved by the rule above:

| Transform | FP8 RTN, version 1 / 1 × 128 | version 0 / per token | FP8 GPTQ, version 1 / 1 × 128 | version 0 / per token |
|---|---|---|---|---|
| residual-only | 0.02315 | 0.02391 | 0.01445 | 0.01492 |
| block 32 | 0.02638 (+13.9%) | 0.02640 (+10.4%) | 0.01651 (+14.2%) | 0.01658 (+11.2%) |
| block 128 | 0.02669 (+15.3%) | 0.02648 (+10.7%) | 0.01630 (+12.8%) | 0.01661 (+11.4%) |
| block 256 | 0.02637 (+13.9%) | 0.02654 (+11.0%) | 0.01709 (+18.2%) | 0.01703 (+14.1%) |
| Hadamard | 0.02560 (+10.6%) | 0.02591 (+8.3%) | 0.01614 (+11.7%) | 0.01644 (+10.2%) |
| FlatQuant | 0.02623 (+13.3%) | 0.02624 (+9.7%) | 0.01681 (+16.3%) | 0.01688 (+13.2%) |

Unrotated with 1 × 128 activations: 0.0084 (RTN) and 0.0075 (GPTQ). Cross-job spread of residual-only: GPTQ 0.01446 /
0.01446 / 0.01443, RTN 0.02319 / 0.02319 / 0.02307. The transformed models' KL is the same as version 0's within the
draw spread (|difference| ≤ 0.0003); residual-only gains 3% (RTN and GPTQ) from the finer activation scales, the
neuron-side transforms, which already spread the outliers, gain nothing, so their cost relative to residual-only grows.
The two changes are not separated: version 0 with 1 × 128 activations was not run. The latency of version 1 in the same
format is in `../transform_overhead/` (section "Version 1").

Not comparable as is with the residual-rotation study's section 1 (`../quality_residual_rotation/`), which keeps BF16
activations and uses 16 windows: with BF16 activations residual-only FP8 GPTQ gives 0.0052 here against 0.0053 there.

## Setup
- **Transforms:** block-diagonal Haar b = 32, 128, 256 (after a random neuron permutation); randomised Hadamard
  H12 ⊗ H4 ⊗ H16 ⊗ H16 with random signs; FlatQuant, the Kronecker product of two Haar factors 96 × 128 (FlatQuant's
  structure, with random orthogonal factors instead of learned ones; `kron` in file and row names). U and V are drawn
  independently. Seeds: residual Haar 1000; neuron side NSEED + 10·layer + k.
  **One U for gate and up**, the defender's version 0, in every table but the version 1 one, which draws U_up as the
  declared table does (seeds NSEED + 10·layer + 7, 8, 9).
- **Online path** (as the transform kernels of `../transform_overhead/`): un-mix gate and up with
  BF16 factors and FP32 accumulation, SiLU·up in FP32, re-mix h, then quantise the activations, then the down GEMM.
- **Formats:** FP8 W8A8 (128 × 128 block weights by llm-compressor, its GPTQ calibration sampler seeded; dynamic
  per-token FP8 activations on every decoder linear input) and MXFP4 W4A8 (`common/fp4a8.py`'s RTN and GPTQ; MXFP8
  activations).
- **GPTQ:** 1024 × 8192 tokens of `neuralmagic/LLM_compression_calibration`, damping 0.01, calibrated through the
  transformed model with quantised activations ("deployed"); the calibration set shares no 13-gram with the evaluation
  text. Logged and deployed calibration give the same KL.
- **Anchors (all pass):** in float64 without quantisation the transformed model's logits equal the master's (relative
  1e-14); the identity transform is bit-equal to residual-only; residual-only reproduces the earlier logged KLs within
  the cross-job spread (`results/anchors/`, the 1.7B anchor-3 rows).
- **Cross-job spread** (same configuration and seeds, separate jobs): FP8 GPTQ residual-only 0.01480 / 0.01497 /
  0.01497; MXFP4 GPTQ residual-only 0.09752 / 0.09835 / 0.09792. fp4a8's GPTQ is bit-deterministic within a job but not
  across jobs.
- **Scope:** the version 0 FP8 rows quantise activations per token, the block-FP8 kernels per 1 × 128 group; the
  version 1 rows use the kernels' format. Quality is measured on Qwen3-8B, the decode-step latency on Qwen3-32B.
- **Caveats:** FP8 GPTQ needed FP64 fallbacks of one or two Hessian factorisations for the block and FlatQuant
  transforms (each row records how many; Hadamard needed none and costs as much). The pipeline's FP32 SiLU·up moves the
  unquantised 8B model by KL 0.0009 from the master's BF16 arithmetic; every row has the same shift. A 0.6B smoke run
  (small calibration budget; `results/rows/*smoke*`, `results/tables/tables_Qwen3-0.6B_smoke.md`) shows the same
  pattern.

## Files and running it
| Path | What |
|---|---|
| `analysis.ipynb`, `figures/` | tables (3.1), the figure (3.2) and the benchmarks (3.3); CPU, under a minute |
| `../../common/neuron_quality.py` | the pipeline (shared with the committed-formats study and the declared table) |
| `../../common/neuron_quality_tables.py` | row selection, bootstrap CIs and the tables (`python common/neuron_quality_tables.py Qwen3-8B`) |
| `neuron_bench.py` | the benchmark runs (lm-evaluation-harness 0.4.13 on the in-memory model) |
| `results/rows/`, `results/anchors/`, `results/bench/`, `results/tables/` | KL rows (all 146 windows per row), anchors, benchmark rows and per-question samples, the tables as text |
| `results_v1/rows/`, `results_v1/anchors/` | version 1 with 1 × 128 activations (rows carry `version` and `act`; `NQ_OUT_DIR=honest_cost/quality_neuron_side/results_v1 python common/neuron_quality_tables.py Qwen3-8B --draws`) |

From the repository root, `PYTHONPATH=.`, `POE_SCRATCH` set; GPU runs need one H100 and 200–250 GB of CPU RAM at 8B:
```bash
python common/neuron_quality.py selftest                                   # CPU: float64 identities on a tiny model
python common/neuron_quality.py anchors Qwen/Qwen3-8B
NQ_ALL_WINDOWS=1 python common/neuron_quality.py rows Qwen/Qwen3-8B mxfp4 rtn,gptq hadamard,kron full deployed
NQ_ALL_WINDOWS=1 NQ_NSEED=6000 python common/neuron_quality.py rows ...    # draw 2 (7000: draw 3); NQ_REPEAT=k tags a repeat
python honest_cost/quality_neuron_side/neuron_bench.py run Qwen/Qwen3-8B hadamard:1000:5000
python common/neuron_quality_tables.py Qwen3-8B                            # CPU: the tables
# version 1 with the kernels' activation format, into a fresh folder (draws and repeats as above)
NQ_VERSION=v1 NQ_ACT=fp8g128 NQ_OUT_DIR=<folder> NQ_ALL_WINDOWS=1 python common/neuron_quality.py rows Qwen/Qwen3-8B fp8 rtn,gptq hadamard full deployed
```
Rows already in a results file are skipped, so a run can be repeated after an interruption. Row labels: `m1a` is the
FP8 recipe of the residual-rotation study; `resid` = residual-only, `unrot` = unrotated.

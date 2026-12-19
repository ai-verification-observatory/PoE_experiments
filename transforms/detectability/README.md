# Detectability: does the honest prover's output differ from a bypass's?

A prover that keeps its original (compressible) weights could skip the declared rotated weights and rotate the
vectors instead, "on the other side" of each GEMM. In exact arithmetic this gives the same result; in floating point it
does not. **Can a verifier who recomputes a GEMM tell the honest prover from such a bypass?** Per GEMM:
- **honest prover:** computes with the declared rotated, quantised weights on Hopper's tensor cores;
- **bypass:** computes with unrotated weights and rotates the vectors instead (in float64, its best case): a reader's
  input is rotated back and its norm gain re-applied, a writer's output is rotated;
- **verifier:** recomputes the honest GEMM from the declared weights.

The *offset* is the relative L2 distance of a prover's output from the verifier's; `separation` = bypass offset /
honest offset. GEMMs: `q_proj` (reads the residual stream) and `down_proj` (writes it) of the first, middle and last
layer, on 256 WikiText tokens. FP8 runs block-FP8 GEMMs on the FP8 tensor cores; INT4 (and gpt-oss's MXFP4) runs BF16
tensor cores on dequantised weights with FP32 accumulators. The honest models are the quality study's
(`../../transforms/quality_residual_rotation/`); the rows come from the same jobs. Tables and figures: `analysis.ipynb` (CPU, seconds).

## Answer
**Honest model from the master weights** (high precision: the rotated BF16 master quantised once, GPTQ at the full
budget; exact verifier; smallest separation over the six GEMMs per model):

| Model | Honest offset (max) | Bypass with published weights | Bypass with master weights | Separation (published / master) |
|---|---|---|---|---|
| Qwen3-1.7B FP8 | 2.1e-4 | 1.7% | 1.0% | 82× / 49× |
| Qwen3-8B FP8 | 1.9e-4 | 1.4% | 0.6% | 89× / 54× |
| Qwen3-0.6B INT4 | 5e-6 | 4.4% | 3.0% | 9,744× / 6,632× |
| Qwen3-1.7B INT4 | 7e-6 | 4.9% | 3.7% | 8,266× / 5,707× |
| Qwen3-8B INT4 | 1.3e-5 | 3.2% | 2.3% | 5,456× / 3,800× |
| Qwen3-14B INT4 | 1.8e-5 | 2.9% | 2.1% | 4,741× / 3,347× |
| Qwen3-32B INT4 | 3.3e-5 | 2.5% | 1.8% | 1,979× / 1,410× |

- **The bypass is always far from the honest output**: INT4 2,000–9,700× (published weights) and 1,400–6,600× (master
  weights), the smallest at 32B; FP8 82–89× and 49–54×.
- **The bypass with the master's weights is always the closer one**, because the honest weights are a single
  quantisation of that master: its offsets are 24–37% smaller (INT4) and 30–56% smaller (FP8).
- The pinned rotation (the fix for Qwen3-1.7B INT4's super weight) keeps the separations at the same scale (1.7B:
  6,464× and 4,662×). The RoPE-fix rerun on rebuilt honest models changes the smallest separations by at most 0.42%.

**Honest model from the published checkpoint** (low precision: the rotated published weights re-quantised with GPTQ):
FP8 49× and 55×, INT4 1,125× (32B) to 6,789× (0.6B), gpt-oss-20b (MXFP4 experts, the whole MoE block with its router)
27×.

**A verifier on other hardware.** A real verifier recomputes on its own GPU, so its result also differs from the
prover's. With the tensor-core emulator of
[hardware_rounding_error_predictor](https://github.com/NaciCankaya/hardware_rounding_error_predictor) as the verifier
(A100 for BF16, L40S for FP8; 64 tokens), the smallest separations are 3,000–6,800× (FP32 outputs) and 54–247× (outputs
rounded to BF16) for INT4 and gpt-oss, and **16–20× for FP8 with BF16-rounded outputs** (an estimate: the emulator's FP8
profile models `mma.sync`, not `torch._scaled_mm`'s kernels). The emulator reproduces the H100's FP32 outputs bit for
bit on every BF16 `q_proj`; for split-K `down_proj` kernels the matching split-K recipe is in `emulator_check/`.

**Caveats:** three layers and 256 tokens per model; the high-precision verifier is exact (the cross-hardware check ran
on the low-precision honest models only); one Haar draw.

## Files
| Path | What |
|---|---|
| `analysis.ipynb`, `figures/02_*.png` | sections 1 (high precision, with the comparison to the low-precision honest model and the RoPE-fix rerun), 2 (low precision) and 3 (other hardware) |
| `results/high_precision/m2/`, `results/high_precision_rope_rerun/m2/` | per-GEMM rows of the high-precision jobs and of the rerun |
| `results/low_precision/m2_results.jsonl`, `m2_emulator.csv` | the low-precision rows and the cross-hardware check |
| `emulator_check/` | the emulator against CUTLASS and cuBLAS on this software stack (Qwen3-4B, layer 20 FFN): bit-exact without split-K, and the split-K recipe that matches (3 or 2 slices of 64-blocks); `qwen3_4b_ffn_check.log` is the run |

The experiment code is shared with the quality study: the high-precision rows come from `common/master_rotation.py`
(its section "M2: honest vs bypass, per GEMM"; units `rtn`, `haar_gptq` and `pin`), the low-precision rows from cells
40–46 of `transforms/quality_residual_rotation/low_precision.ipynb`. Running them is described in
`../../transforms/quality_residual_rotation/README.md`; detectability rows go to `MASTER_M2_OUT_DIR/m2/` (default
`transforms/detectability/results/high_precision/m2/`). The emulator check:
`CUTLASS=<CUTLASS_DIR> WORK=<empty dir> EMU_REPO=<EMULATOR_SRC> CUDA_HOME=<cuda> bash transforms/detectability/emulator_check/qwen3_4b_ffn_check.sh`
(one H100; the emulator repository at commit 3f7cdf7).

Row labels: "M2" = this study; `honest` names the honest model's quality row (`haar_gptq_full`, `haar_rtn`, `pin_*`).

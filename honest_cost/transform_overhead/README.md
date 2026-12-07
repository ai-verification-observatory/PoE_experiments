# Transform overhead: what hidden-side transforms cost the honest prover

The memory challenges rely on a transform of the MLP's hidden (neuron) side, on top of the residual rotation: it makes
a cheater's rebuild of challenged weights expensive (`../../memory_challenges/redteam/README.md`, section 3). The honest prover pays for it
online, on every token. Per SwiGLU MLP and token: the gate/up GEMM; un-mixing of gate and up (g = gate·U, u = up·U);
h = SiLU(g)·u; re-mixing (y = h·V); y quantised to FP8; the down GEMM. U and V are folded into the stored weights, so the
only extra work is the online un-mix and re-mix: c multiply-adds per hidden element per transform. The kernels of the
tables below apply **one U to gate and up**, the defender's version 0. Version 1 of the declared table
(`../../memory_challenges/declared_table/`) draws an independent U for up: the same operation count with a second set of
transform factors; its kernels and costs are in "Version 1" below. The Hadamard kernels of the version 0 tables apply
H without the random signs (U = V = H); the quality rows use H·D, and the signed kernels are measured in "Version 1".

| Transform | c, Qwen3-8B (d = 4096, n = 12288) | c, Qwen3-32B (d = 5120, n = 25600) |
|---|---|---|
| block-diagonal Haar, block size b | b | b |
| Hadamard (randomised in the quality rows and the version 1 kernels) | 48 (H12 ⊗ H4 ⊗ H16 ⊗ H16); 58 in `hadamard_b` | 132 (H100 ⊗ H16 ⊗ H16) |
| FlatQuant (Kronecker product of two Haar factors; `kronecker` in file names) | 224 (96 × 128) | 320 (160 × 160) |

Two serving settings: **separate kernel** (vLLM, SGLang: the gate/up GEMM writes gate|up, one kernel between the GEMMs
does SiLU·up or the transform; baseline: v2, FP32-accurate SiLU) and **fused** (the transform runs inside the gate/up
GEMM, against the fastest fused GEMM without a transform). All on one H100 SXM. Tables and figures: `analysis.ipynb`
(CPU, seconds).

## Results
**A whole Qwen3-32B decode step at 32k context** (FP8 weights, BF16 KV cache, one CUDA graph; `hidden_kernels/e2e_decode.py`,
jobs 3571/3572 and 3576/3577):

| Setting | Batch | Baseline step | block b = 32 | block b = 256 | Hadamard |
|---|---|---|---|---|---|
| separate kernel | 1 | 16.04 ms | +0.37% | +1.23% | +0.74% |
| separate kernel | 4 | 24.41 ms | +0.28% | +0.93% | +0.89% |
| fused | 1 | 15.56 ms | | +1.28% (b = 256 fused) | |

The MLPs are 58% of the step at batch 1 and 39% at batch 4; the step runs at 76–82% of the HBM floor.

**One MLP, separate kernel** (Qwen3-32B, layer 18; extra µs per MLP call over the v2 kernel, % of the baseline MLP;
`theory` → achieved):

| Transform | M = 1 | M = 64 | M = 2048 | M = 8192 |
|---|---|---|---|---|
| block b = 32 | 0.0 → 0.7 (0.5%) | 0.0 → 1.7 (1.1%) | 0.0 → 3.4 (0.3%) | 0.0 → 15.8 (0.3%) |
| block b = 256 | 0.0 → 2.7 (1.8%) | 0.1 → 7.2 (4.7%) | 3.1 → 63.4 (5.2%) | 12.6 → 289.1 (5.6%) |
| block b = 1024 | 0.1 → 4.9 (3.3%) | 7.7 → 22.0 (14.5%) | 247.3 → 444.9 (36.5%) | 989.3 → 1645.2 (31.8%) |
| Hadamard (c = 132) | 2.7 → 3.5 (2.4%) | 0.3 → 7.6 (5.0%) | 0.0 → 36.7 (3.0%) | 0.0 → 78.2 (1.5%) |
| FlatQuant (c = 320) | 6.5 → 10.3 (7.0%) | 4.1 → 18.5 (12.2%) | 26.7 → 199.0 (16.3%) | 100.1 → 710.9 (13.8%) |

Qwen3-8B behaves alike in absolute µs, but its MLP is smaller: block b ≤ 128 up to 4.0%, Hadamard up to 4.8%, FlatQuant
3–7%; the notebook has every cell, including b = 64 and 512. `theory` is the floor model: the transform kernel's floor minus that of the SiLU kernel it replaces, at
H100 peaks; 0 means the transform hides under memory traffic. Up to c ≈ 246 the transform is free in theory against a
separate SiLU kernel; the achieved costs are kernel inefficiencies of a few µs at decode.

**One MLP, fused into the gate/up GEMM** (Qwen3-32B, decode; `hidden_kernels/fusedblock_best.py`, job 3373): the
fused baseline runs at about 90% of the weight-streaming floor (86.7 µs at M = 1 against a 78.3 µs floor). Extra time
of the best design: b = 256 2.6 µs (1.9%) at M = 1–8, 6.9 µs (5.0%) at M = 64; b = 512 4.8 µs (3.5%) to 24.4 µs
(17.7%); b = 1024 9.9 µs (7.1%) to 35.0 µs (25.3%).

**Prefill against a fully fused baseline** (TensorRT-LLM fuses SiLU·up and the FP8 cast into the GEMM): prefill GEMMs
are compute-bound, so the transform's tensor-core work is about 2c/d of the MLP's: Hadamard 2.3% (8B) / 5.2% (32B),
block b = 256 12.5% / 10.0%, FlatQuant 10.9% / 12.5%. **This is a work estimate, not a measured or minimum overhead:**
it charges each transform as dense factor contractions at the peak BF16 tensor-core rate (the kernels here already
factor the 100-point Hadamard into two 50-point contractions plus butterflies, which changes the count), and added
work in a compute-bound kernel need not add the same share of time. No fused prefill kernel was built.

**Qwen's block-scaled FP8** (E4M3 weights with 128 × 128 FP32 block scales; activations, h included, quantised
dynamically per 1 × 128 group, s = max(amax, 1e-10)/448): the kernels were ported to the weight format the quality experiments
used (their activations differ: per 1 × 128 group here, per token in the quality rows) and re-optimised (`hidden_kernels/bfp8_*.py`). The overheads are the same within about a point: Qwen3-32B
block b = 256 2.0% at M = 1 and 3.9% at M = 8192, Hadamard 2.3% and 1.6%; the whole decode step +0.45% (b = 32),
+1.04% (b = 256), +1.22% (Hadamard) at batch 1. The block-FP8 MLP denominator is the sum of the fastest block-scaled
library GEMMs (`bfp8_gemm.py`: cuBLAS block-scaled or CUTLASS example 67) and the block-FP8 baseline kernel.

**Version 1 and the Hadamard signs** (block-scaled FP8; `hidden_kernels/bfp8v1_*.py`, `e2ev1_decode.py`, `bench_v1.py`;
jobs 9740–9763, one H100 SXM, 2026-12-07 00:30–01:40 CET). Copies of the version 0 kernels with an independent U_up:
`bfp8v1_blockhaar_a` (b = 32, a second B1), `bfp8v1_blockhaar_b` (b = 256, a second B1), `bfp8v1_fused` (b = 256 fused,
a third resident transform slice), and `bfp8v1_hadamard_b` with the random signs (version 0: D_U on g and u and D_V;
version 1: D_gate and D_up, and D_V). Every kernel matches the float32 version 1 reference (`v1_reference.py`) within the
block-FP8 tolerance (errors 0.025–0.027); the decode step's greedy token equals the reference's. A whole Qwen3-32B decode
step at 32k context (one CUDA graph, 10 interleaved rounds; overhead over the baseline step, fused over the fused GEMM
without a transform):

| Setting, batch | Baseline step | block b = 32, v0 → v1 | block b = 256, v0 → v1 | Hadamard unsigned / signed v0 / signed v1 |
|---|---|---|---|---|
| separate kernel, 1 | 16.41 ms | +0.42% → +0.67% | +1.00% → +1.05% | +1.01% / +1.14% / +1.13% |
| separate kernel, 4 | 24.90 ms | +0.18% → +0.33% | +0.96% → +0.99% | +0.83% / +0.87% / +0.86% |
| fused, 1 | 15.81 ms | | +1.01% → +1.14% (b = 256 fused) | |
| fused, 4 | 24.27 ms | | +0.59% → +0.66% (b = 256 fused) | |

- **Version 1 adds at most 0.25 percentage points** to the decode step (b = 32 at batch 1); b = 256 and Hadamard stay
  within 0.05 points. Per MLP (`bench_v1`, 21 interleaved rounds, Qwen3-8B and -32B, M = 1, 8, 64): b = 32 +0.10 to
  +0.37 µs (7–8% of its kernel, a second factor in registers); b = 256 −0.02 to +0.39 µs at M ≤ 8, but +2.4 µs at
  32B, M = 64, where version 1 runs a multi-wave kernel (no kernel that streams the second factor was built; +1.1 µs
  against version 0 on the same kernel); fused b = 256 +0.03 / +0.14 / −0.05 µs at M = 1 / 4 / 8 and +2.2 µs at M = 32
  (four pipeline stages instead of five fit next to the third slice); Hadamard version 1 = version 0 within ±0.06 µs
  (the same code with other signs).
- **The random signs cost +0.09 to +0.51 µs per MLP** (2–6% of the Hadamard kernel), +0.04 to +0.13 points of the
  decode step: the version 0 Hadamard numbers above (+0.74%, +1.22%) are for unsigned kernels.
- At batch 1 in the separate setting the b = 256 and Hadamard variants share a floor of about 16.58 ms in two jobs on
  two GPUs (9759, 9763), so their per-MLP differences do not show there; the table gives the second job (the first:
  baseline 16.39 ms, b = 32 +0.41% → +0.65%, b = 256 +1.16% both, Hadamard +1.16% / +1.16% / +1.18%).
- The version 1 quality is measured on Qwen3-8B with the same 1 × 128 activation format
  (`../quality_neuron_side/`, section "Version 1"); this decode step is Qwen3-32B.

## The kernels
`hidden_kernels/` is a Python package (run everything from this folder). Each transform module `NAME.py` provides:
```python
VARIANTS = ["..."]                 # the bench runs all of them unless --variants is given
def setup(key, variant):           # key "8B" or "32B"; returns a dict with "U", "V" (transform specs, float64 on the
                                   # GPU), "per_token" (one CTA must hold a whole token) and whatever run() needs
def run(st, gu, h8, s):            # gu: M x 2n BF16 [gate | up]; h8: M x n float8_e4m3fn, written in place; s: FP32 scale
```
`run` must be CUDA-graph capturable and work for any M ≥ 1. Transform specs (`hidden_kernels/common.py`, row vectors,
y = x @ T): `("identity",)`, `("block", B)` with one shared b × b block, `("kron", [F1, …, Fk])` with F1 ⊗ … ⊗ Fk in
torch.kron order. The constructors (`haar`, `sylvester`, `paley1`) are in `common/transforms.py`. The bench checks
every variant against the exact float64 reference at M = 1, 3, 37, 300, 2048, 8192 (odd sizes test the tails), then
times it with CUDA graphs (calls back to back inside the graph, interleaved rounds) against the baseline kernel.

| Modules | What |
|---|---|
| `common.py`, `bench.py`, `baseline.py`, `baseline_kernel.cu` | shapes, H100 peaks, transform specs, exact reference, floor model, CUDA-graph timing; the baseline SiLU kernel v2 |
| `blockhaar_a.py` (+ `_cuda`, `_kf`), `blockhaar_b.py` (+ 30 `.cu/.cuh`) | block-diagonal Haar (TMA, wgmma); `_b` has the decode and large-b paths |
| `hadamard_a.py` (+ `_k32`, Gluon), `hadamard_b.py` (+ `.cu`) | Hadamard, U = V = H (without the random signs; signed: `bfp8v1_hadamard_b`) |
| `kronecker_a.py` (+ variants `_g`, `_g3`, `_g32`, `_k32`, `_k8`, `_r3`–`_r5`), `kronecker_b.py` (+ `_cuda`, `_k32n`) | FlatQuant (32B, 8B) |
| `fusedblock_a.py`, `fusedblock_b.py`, `fusedblock_p.py` (+ kernels), `fusedblock_bench.py`, `fusedblock_best.py` | fused gate/up GEMM + transform: persistent; clusters with distributed shared memory; PDL chain |
| `fusedref_base.py`, `fusedref_base_tma.py` | the reference fused baseline (`codex_base` in the rows), an independently written fused GEMM without a transform |
| `e2e_decode.py`, `e2e_decode_bfp8.py` | the whole Qwen3-32B decode step (real weights; prompt text from four public-domain novels) |
| `common_bfp8.py`, `bench_bfp8.py`, `bfp8_*.py`, `bfp8_gemm.py` (+ `bfp8_gemm_cutlass.cu`) | the block-FP8 format, its benches, the ported kernels, the block-FP8 GEMM comparison (also used by `../../memory_challenges/committed_formats/`) |
| `hidden_speed.py`, `hidden_speed_results/honest.jsonl` | the baseline MLP denominators (cuBLAS FP8 GEMMs plus the SiLU kernel; job 2296) |
| `tests/verify_*.py`, `tools/*_sass.py` | independent stress and robustness checks of the modules; offline SASS hazard scans |
| `bfp8v1_hadamard_b.py` (+ `_kernel.cu`) | Hadamard with random sign stages, decode (M ≤ 64): v0 = one D_U on gate and up plus D_V; v1 = D_gate, D_up, D_V |
| `bfp8v1_blockhaar_a.py` (+ `_kernel.cu`), `bfp8v1_blockhaar_b.py` (+ 6 `.cu/.cuh`) | version 1 block Haar decode (b = 32 kernel E; b = 256 paths D and SCB): an independent block for up |
| `bfp8v1_fused.py` (+ `_kernel.cu`) | fused gate/up GEMM + block Haar b = 256 for version 1 (a third resident slice), M ≤ 32 |
| `v1_reference.py`, `bench_v1.py`, `v1_tables.py`, `tools/v1_sass.py` | the version 1 reference (stage lists, folds, CPU self-test); bring-up and paired-round comparison bench (rows `hidden_kernels/results/bfp8v1_compare.jsonl`); the tables (CPU); the offline SASS check |
| `e2ev1_decode.py` | the Qwen3-32B decode step with the version 0 and version 1 MLP variants side by side (rows `hidden_kernels/results/e2ev1_decode.jsonl`) |

The version 1 files are the measured sources (2026-12-07) with comment changes and the release's usual ones: no wait for
a recorded sanitizer pass in `e2ev1_decode` (the ledger calls are no-ops here, as in `e2e_decode_bfp8`), plain commands
in the headers, the SASS check under `tools/`, and `v1_reference.py`'s CPU self-test setting `common.transforms.DEV`
(the constructors moved there for the release). Kernel sources and constants are unchanged; `python -m
hidden_kernels.v1_tables` reproduces the tables above from the shipped rows.

**Known sanitizer finding: `hadamard_b`.** Its cluster kernels exchange data with `cp.async.bulk.shared::cluster.shared::cta` copies that include the issuing thread block itself. The hardware executes
these correctly (every correctness check passes), but `compute-sanitizer --tool memcheck` rejects a distributed-shared-memory
bulk copy whose destination is not a remote block ("Access ... is not located in remote CTA"), so `hadamard_b` does not
pass a sanitizer bring-up. The module predates the sanitizer gate and is shipped as measured, since it produced the
per-tensor Hadamard timings and the decode step's Hadamard row. Its block-FP8 port `bfp8_hadamard_b.py` contains the fix:
a block's own chunks are copied with plain shared-memory loads and stores, and the port passes the sanitizer.

Some final modules load earlier kernel versions by name (`bfp8_baseline_r1`–`_r11`, the `kronecker_a_*` and
`blockhaar_b_*` parts); those are included. Kernels that back no reported number (the independent comparison kernels,
superseded versions, scratch and diagnostics) are not.

## Running it
From `honest_cost/transform_overhead/`, with `PYTHONPATH=<repository root>:.`, one H100:
```bash
python -m hidden_kernels.bench baseline --tag final
python -m hidden_kernels.bench blockhaar_b --models 8B,32B --tag ex2final            # any transform module
python -m hidden_kernels.fusedblock_bench fusedblock_best --tag combined
POE_MODEL_CACHE=<POE_MODEL_CACHE> python -m hidden_kernels.e2e_decode gate             # then: run sep 1, run sep 4, run fused 1, run fused 4
POE_MODEL_CACHE=<POE_MODEL_CACHE> python hidden_speed.py 32B
python -m hidden_kernels.bench_bfp8 bfp8_blockhaar_a --bringup                         # block FP8: staged first run, then
python -m hidden_kernels.bench_bfp8 bfp8_blockhaar_a --tag final
CUTLASS_DIR=<CUTLASS_DIR> python -m hidden_kernels.bfp8_gemm --tag compare
python -m tests.verify_hadamard_b_robust                                                # an independent check
python -m hidden_kernels.bench_v1 bfp8v1_hadamard_b --bringup                          # version 1: staged first run, then
python -m hidden_kernels.bench_v1 compare --arms bfp8_hadamard_b:tc,bfp8v1_hadamard_b:v0,bfp8v1_hadamard_b:v1 --models 32B --Ms 1,8,64
POE_MODEL_CACHE=<POE_MODEL_CACHE> python -m hidden_kernels.e2ev1_decode gate           # then: run sep 1, run sep 4, run fused 1, run fused 4
python -m hidden_kernels.v1_tables                                                      # CPU: the version 1 tables from the rows
```
- Kernels are compiled on first use (`load_inline`, about 40 s each) into `hidden_kernels/build/`, with
  `-gencode=arch=compute_90a,code=sm_90a`; they use wgmma, TMA, clusters and PDL, so they need an H100 (sm_90a).
  Environment used: CUDA 13 (`nvcc`, `ninja` on `PATH`), torch 2.14.1 + cu130, Triton 3.8 (Gluon), CUTLASS 4.8.1
  headers, `NVCC_APPEND_FLAGS=-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK`.
- New or changed code: run the bench's `--bringup` or `--check-only` first, optionally under
  `compute-sanitizer --tool memcheck` with `HK_SANITIZE=1`.
- Every module defaults to FP32-accurate SiLU; tanh-approximation paths remain selectable by environment variables
  (`BHA_SILU`, `BHB_SILU`, `HB_SILU`, `KA_SILU`, `KB_SILU`) and back no reported number.
- Rows: `hidden_kernels/results/*.jsonl`. `blockhaar_b.jsonl` keeps tag `ex2final`, and `bfp8_blockhaar_a/_b.jsonl`
  and `bfp8_baseline.jsonl` keep tag `final` (what the notebook and `e2e_decode_bfp8.py` read); the full files are in
  the release asset `transform_overhead`.

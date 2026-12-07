# Committed formats: leaving a cheater nothing to repack

**The problem.** The committed block-FP8 (E4M3) codes carry only about 6.48 bits of information per byte. A cheating
prover can store them losslessly in about 19% less memory and decode the few challenged units at almost no cost: no
challenge geometry can price that (`../redteam/README.md`, section 4). Only the committed format can.

**The answer, with disaggregated serving** (separate prefill and decode GPUs, each committing its own format):

| GPUs | Committed format (MLP weights) | Bits per weight | Left to a lossless cheater | Quality vs E4M3 | Serving cost |
|---|---|---|---|---|---|
| Prefill | **PK4**: E4M3 packed losslessly, one Huffman code per tensor over whole bytes, 16 streams per 128 × 128 tile | 6.528 | 0.71% | identical (lossless) | decode pass + FP8 GEMM per layer: ×1.34 at 2,048 tokens, ×1.09 at 8,192 |
| Decode | **8-bit codebook, level density ∝ f^0.75**, FP32 tile scales; attention stays E4M3 | 8 | 0.37% | KL −14% (Hadamard), −3% (FlatQuant) with RTN; −11% with GPTQ | the codebook GEMMs +8% (gate\|up) / +11–25% (down) at batch 1; decode step about +5–8% |

**"Left to a lossless cheater" is an order-0 estimate, not a bound.** It compares the stored size with the marginal
entropy of the bytes, H(byte). A coder that exploits dependencies between bytes (contexts within or across tensors) can
get below H(byte) and save more; how much more was not measured. The figures are what a byte-wise entropy coder saves.

Mixed serving (the decode model consumes the KV cache of the E4M3 prefill model) is never measurably worse than E4M3
everywhere.

## 1. The codebook (decode GPUs)
Scripts: `quality.py` (EQ8 vs E4M3), `tradeoff.py` (level densities f^a), `clip_diag.py` (where the error comes from).
Qwen3-8B, the residual Haar rotation plus a neuron-side transform (Hadamard or FlatQuant; one U for gate and up, as in `../../honest_cost/quality_neuron_side/`), per-token FP8 activations,
KL to the BF16 master over 146 WikiText-2 windows of 2048 tokens with paired bootstrap CIs.

- **Equal-mass levels (EQ8, f¹) close the hole but cost quality.** EQ8 codes carry 7.95–7.995 bits (0.1–0.6% left to
  a cheater) against E4M3's 6.48–6.51 (18.7–19.0%). But KL rises +57% (residual-only), +74% (Hadamard), +99%
  (FlatQuant) with RTN; +40%, +23%, +26% with GPTQ.
- **Why: clipping.** EQ8's outermost level sits at 2.9–3.1 times the tile RMS; 0.6–1.7% of the weights lie beyond it in
  heavy-tailed tiles and carry 90–100% of the squared error (`results/clip_diag.txt`). Even on Gaussian weights the
  outer level clips 0.39% of the weights, which carry 80% of EQ8's error.
- **Moving levels into the tails fixes it.** Level density f^a with a < 1 (f = the density of the tile-normalised
  weights): the error falls to the granular floor of a 256-level quantiser, at a small price in entropy.

  Lossless saving left on the MLPs (order-0 estimate) vs KL146 (RTN; E4M3: Hadamard 0.0258, FlatQuant 0.0264):

  | scope | scale | a | saving left | MLP rel. MSE | KL146 Hadamard | KL146 FlatQuant |
  |---|---|---|---|---|---|---|
  | E4M3 everywhere | 128 × 128 | – | 19.01% | 7.0e-4 | 0.0258 | 0.0264 |
  | MLP | tile | 1 (EQ8) | 0.03% | 8.2e-4 | 0.0317 (+23%) | 0.0406 (+54%) |
  | **MLP** | **tile** | **0.75** | **0.37%** | 2.2e-4 | **0.0222 (−14%)** | 0.0255 (−3%) |
  | MLP | tile | 0.5 | 1.82% | 6.1e-5 | 0.0193 (−25%) | 0.0200 (−24%) |
  | MLP | segment (1 × 128) | 0.75 | 1.30% | 2.0e-4 | 0.0209 (−19%) | 0.0211 (−20%) |
  | all linears | tile | 0.5 | 2.01% | 5.7e-5 | 0.0144 (−44%) | 0.0145 (−45%) |

  The chosen point is MLP / tile / a = 0.75: no extra scale storage, attention keeps its E4M3 GEMMs, and the least
  saving left among the points that beat E4M3. With GPTQ it is 11% below E4M3 GPTQ (Hadamard). The FlatQuant −3% is
  within the simulation's numerical noise (mixed serving below). Full tables: `python .../tradeoff.py table Qwen3-8B`.
- **Kernel cost** (`kernels/cb8f.py`, H100, Qwen3-32B MLP shapes, median µs per GEMM). Tensor cores cannot read
  codebook codes, so every weight goes through a 256-entry lookup (a lane-banked shared-memory table) before a BF16 MMA:

  | shape | M | codebook | E4M3 twin (same kernel, exact E4M3 conversion) | best block-FP8 library | codebook / twin | codebook / library |
  |---|---|---|---|---|---|---|
  | gate\|up 51200 × 5120 | 1 | 104.2 | 97.0 | 96.2 | 1.075 | 1.083 |
  | | 64 | 175.5 | 145.2 | 101.5 | 1.209 | 1.728 |
  | down 5120 × 25600 | 1 | 59.8 | 53.9 | 47.8 | 1.110 | 1.251 |
  | | 64 | 98.9 | 81.2 | 50.4 | 1.218 | 1.962 |

  Per Qwen3-32B decode step at batch 1 (16.04 ms, `../../honest_cost/transform_overhead/`): +8.0% with this kernel, +4.9% for the
  lookup alone. Prefill has no FP8 tensor-core path for codebook codes: dequantise to BF16 plus a BF16 GEMM costs
  1.7–2.1× the FP8 GEMM, which is why prefill GPUs commit PK4 instead.

## 2. Packed E4M3 (prefill GPUs)
Scripts: `packed/pk3.py` (round 1, format PK2), `packed/pk4.py` (format PK4 and its sizes), `packed/pk7.py`,
`packed/pk8.py` (PK4 decoders), `packed/variants4.py` (size of format variants, CPU), `packed/tables.py`,
`packed/tables4.py` (the tables). Measured on the declared table `block256_v1` (`../declared_table/`), layers 0, 1, 63
and 127.

- **PK4:** per tensor one canonical Huffman code over whole E4M3 bytes, lengths capped at 14 bits, 16 independent
  streams per 128 × 128 tile; scales unchanged. **6.528 bits per code** on all 12 tensors measured; the byte entropy is
  6.482, so a cheater who repacks to the byte entropy saves **0.71%** (round 1's PK2: 6.687 bits, 3.1%); a coder that
  models dependencies between bytes could save more (not measured). The honest prover
  saves 18.4% of the codes' memory.
- **Lossless:** the host decodes every stream of every tensor before any launch (0 errors); the GPU decoders reproduce
  full layers 0 and 127 bit for bit.
- **Prefill:** a decode pass (packed → plain E4M3 in an HBM scratch buffer) then the unchanged FP8 GEMM, whose output
  is bit-identical. pk8's pass: 260 µs (gate|up) and 134 µs (down), 1.0 T codes/s, limited by one table lookup per
  code. Per layer: **×1.343 at 2,048 tokens, ×1.086 at 8,192** (PK2: ×1.225 / ×1.057). Decoding the next layer on a
  second stream hides only 10–15% of the pass (×1.288 / ×1.079), because the FP8 GEMMs fill every SM.
- **Decode (GEMV) on packed codes** is not competitive: round 1's best fused kernel is 1.44× an identical u8 kernel at
  batch 1 (the decoder runs at 1.7–1.9 T codes/s, an HBM-bound FP8 GEMV consumes 2.7 T). Hence the codebook on the
  decode GPUs.

## 3. Mixed serving
`mixed.py`. A = E4M3 everywhere; B = the codebook (f^0.75, tile scales) on gate/up/down with E4M3 attention; XY = prefill
on X, decode on Y (the deployment is AB). KL on the decode tokens P..2047 over 146 windows.
- **Hadamard RTN, P = 1024:** AB 0.0202, AA 0.0229, BB 0.0194: AB is 12% below E4M3 and keeps 0.78 [0.63, 0.96] of the
  codebook's gain (0.68 at P = 256 and 1536). The lost part comes from the K/V the E4M3 prefill writes; it does not fade
  over 1,800 decode tokens.
- **Hadamard GPTQ:** AB = BB within ±0.0001: the prefill model's K/V cost nothing measurable.
- **FlatQuant RTN:** A and B differ by −1% [−3%, +2%] in this job, within the simulation's noise; nothing to resolve.
- **Split check:** splitting a window into prefill and decode passes reproduces the single pass on average and bit for
  bit with a fixed attention accumulation order; with the default cuDNN kernel single windows differ (accumulation order
  plus FP8 activations turn into isolated catastrophic tokens). `results/diag_logs/` holds the diagnosis.

## Files
| Path | What |
|---|---|
| `quality.py`, `tradeoff.py`, `mixed.py`, `clip_diag.py` | the quality experiments; each has a `table` (or text) mode that rebuilds its tables from the rows on the CPU |
| `results/rows/`, `results/tradeoff_rows/`, `results/mixed_rows/` | the rows (Qwen3-8B) |
| `results/codebooks/`, `results/tradeoff_codebooks/`, `results/tradeoff.json` | the declared codebooks and the saving-vs-KL curve |
| `kernels/cb8f.py`, `kernels/cb8f_kernels.cu`, `kernels/tables.py`, `kernels/results/` | the codebook GEMM (final version v6; it contains the v4 and v5 kernels unchanged) and its rows |
| `packed/` | PK2 (pk3), PK4 (pk4) and its decoders (pk7, pk8), the variants script, the table scripts and the rows |

Earlier kernel versions (cb8 v1–v5, pk1, pk2, pk5, pk6) are not included; their rows stay in the result files as history.

## Running it
From the repository root, `PYTHONPATH=.`:
```bash
# CPU: rebuild every table from the rows
python memory_challenges/committed_formats/quality.py table Qwen3-8B
python memory_challenges/committed_formats/tradeoff.py table Qwen3-8B
python memory_challenges/committed_formats/mixed.py table Qwen3-8B
python memory_challenges/committed_formats/kernels/tables.py
python memory_challenges/committed_formats/packed/tables.py
python memory_challenges/committed_formats/packed/tables4.py --mod pk8 --stag s4 --dtags d8,d8r --ptags p8,p8r --otags o8,o8r
python memory_challenges/committed_formats/packed/tables4.py --mod pk4 --stag s4          # the PK4 size table
# GPU (one H100): quality rows need POE_SCRATCH and 200-250 GB RAM; see each script's header for its arguments
python memory_challenges/committed_formats/quality.py rows Qwen/Qwen3-8B hadamard e4m3,eq8pooled rtn full
# kernels: bring-up first (optionally under compute-sanitizer), then measure; packed scripts need POE_DECLARED_DIR
python memory_challenges/committed_formats/kernels/cb8f.py bringup
python memory_challenges/committed_formats/kernels/cb8f.py measure --part decode --tag T
POE_DECLARED_DIR=<POE_DECLARED_DIR> python memory_challenges/committed_formats/packed/pk8.py measure --part prefill --tag T
POE_DECLARED_DIR=<POE_DECLARED_DIR> python memory_challenges/committed_formats/packed/pk4.py measure --part size --layers 0,63,127 --tag T   # CPU only
```
- The codebook GEMM compares against `../../honest_cost/transform_overhead/hidden_kernels/bfp8_gemm.py` (cuBLAS block-scaled and
  CUTLASS example 67), which needs `CUTLASS_DIR`. The kernels are built on first use with `load_inline` (sm_90a).
- The 8B job logs (GPTQ refactorisation counts, llm-compressor logs) are in the release asset `committed_formats`.
- All six table commands reproduce the private record's output line for line.

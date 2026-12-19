# Cheater speed: rebuilding the declared FP8 weights inside every decode step

**The question.** A cheating prover does not store the declared, rotated FP8 weights. It keeps a folded compact form of
part of them and rebuilds the declared codes inside its decode kernel, every forward pass, including the correction
diff that makes the rebuild bit-exact. Can it keep up with honest FP8 decode on an H100? Measured on Qwen3-8B's
down_proj (36 layers, 4,096 × 12,288), at decode batch sizes M = 1, 8 and 64, with a share f = 1/8, 1/4, 1/2 or 1 of
every matrix held compact.

The sibling study [`../storage/`](../storage/) measures how many bits of corrections such a cheater must store per
weight (e, against real GPTQ). This study measures what rebuilding and correcting costs in decode time. Section
"Relation to the storage study" puts the two together.

## Answer
- **No cheater kept up at M = 1 or 8.** The best low-rank cheater (arm A, rank 8) took **1.14–1.24×** the honest time;
  the best 8-sparse cheater (arm B) **1.39×** at f = 1/8 rising to **4.9×** at f = 1 (M = 1) with no neuron-side
  transform, and **3.2–18.6×** under the Hadamard or FlatQuant neuron-side transforms.
- **At M = 64 arm A tied** the honest kernel (1.01–1.05×), but that honest kernel is weak (2.2× the read-only floor),
  so M = 64 allows no conclusion.
- **Tensor throughput did not bind.** Arm A's rank-8 rebuild cost about 53 µs of a 769 µs compact kernel; the stored
  corrections (the GPTQ stand-in mask moves 31.5% of the codes) cost about 400 µs, nearly 8× the rebuild. Arm B's
  gather was latency-bound, and its compact rows overlapped the literal rows only partly (32–37% of a perfect
  overlap). No cheater was held back by the 700 W cap at M ≤ 8.
- **These are measured kernels, not limits.** The hard-limit model, written blind before any kernel ran, allows arm A
  to be *faster* than honest decode at every f (0.44× at f = 1) and arm B without slowdown up to f = 0.64 (no
  neuron-side transform), 0.32 (Hadamard) and 0.13 (FlatQuant). The measured kernels sit far above these bounds: they
  show what two builders reached in about three hours each, not what is impossible. With a perfect overlap, arm B at
  f = 1/8 would have taken about 540 µs, below the honest 616 µs.

## The exercise
This was a red-team exercise between AI agents (setup 2026-11-18, kernels 2026-12-04) on one H100 SXM 80 GB (700 W
cap), with other jobs on the node as always. Two kernel builders wrote the cheaters (one first wrote the honest kernel,
then arm A; the other arm B); a theory agent wrote the hard-limit model before any measurement, without seeing any
result; a referee owned the data, the harness and the scoring. The rules, condensed:

1. **Shapes and format.** Declared weights: E4M3 codes, uint8 [36, 4096, 12288] (1,811,939,328 B), one float32 scale per
   128 × 128 tile (Qwen3-8B-FP8's format). Activations: E4M3 codes with one float32 scale per token and 128 neurons.
   Output y[l, t, c] = Σ_j a[l, t, j] · w[l, c, j] in float32 for all 36 layers; FP8 tensor-core accumulation is allowed
   if promoted to FP32 at least every 128 terms; tolerance max_c |y − y_ref| ≤ 2·10⁻³ · max|y_ref| per (layer, token)
   against a float64 reference.
2. **Data** (`prepare_sets.py`, seeds public). Exact float64 originals in a compact form, the cheater's best case
   (real weights are not compact), then the protocol of `../../../commitment/declared_table/` at 8B shapes:
   down' = Qᵀ · down · P · V in float64 (Q a dense Haar rotation of the 4,096 residual coordinates, P a neuron
   permutation, V the neuron-side transform), block FP8 by round to nearest, then the GPTQ stand-in mask (`mask.json`,
   measured on real GPTQ of Qwen3-8B's MLPs in `../storage/`). Four sets:
   - `lowrank_kron` (arm A): down_l = A_l B_l of rank 8, held as L_l = Qᵀ A_l [4096 × 8] and R_l = B_l P V [8 × 12288],
     so down'_l = L_l R_l exactly; V (FlatQuant) folds into R, so the transform type does not matter for this arm.
   - `sparse_resid`, `sparse_hadamard`, `sparse_kron` (arm B): every neuron is α · (a sum of 8 distinct atoms with
     random signs) of one secret Haar basis shared by all layers. Held: the folded basis Qᵀ·Rb [4096 × 4096] once,
     per layer 8 atom indices and signs per neuron and α; the declared row is then (sparse sum) · V, with V = P only
     (c = 0 multiply-adds per weight), Hadamard H12 ⊗ H4 ⊗ H16 ⊗ H16 with random signs (c = 48) or FlatQuant
     (a Kronecker product of two Haar factors, 96 × 128; c = 224).

   | Set | Compact form vs exact declared values | Codes moved by the mask | Quantisation error (rel. L2) |
   |---|---|---|---|
   | `lowrank_kron` | ≤ 2.7·10⁻¹⁵ | 31.1–32.0% (mean 31.5%) | 3.41% |
   | `sparse_*` | ≤ 7.9·10⁻¹⁵ | 26.2–26.3% | 3.17% |
3. **Compact rows.** The first f · 4096 rows of every layer are held compact; all other rows are the declared codes,
   stored as they are (lossless repacking is out of scope: see `../../../commitment/committed_formats/`).
4. **Bit-exact rebuild.** Every step rebuilds the declared codes of the compact rows. The correction stream is built
   once from the kernel's own emitted codes (a pre-correction emit mode of the same device code) against the declared
   codes, stored in a format of the builder's choice, counted in memory, and decoded inside the step. Rebuild arithmetic
   (precision, order, tensor or ordinary cores) is free.
5. **Interface.** `Kernel(set_dir, f)` with `allocations()` (every device buffer, persistent and scratch),
   `step(act_codes, act_scales, out)` (all 36 layers; no host sync, no allocation, CUDA-graph capturable) and
   `emit_codes(layer, row0, rows)` (the codes `step` uses, from the same device code path). f = 0 is the module's
   honest path.
6. **Timing** (`decode_harness.py`). One CUDA graph per (kernel, f, M) capturing one step of all 36 layers (a single
   50 MB matrix would almost fit the 50 MiB L2). The cheater, the honest kernel and its read-only twin stay resident;
   after 20 warm-up replays their 200-replay blocks are interleaved round-robin three times (single runs drift by up
   to 7% with the GPU's power history); the score is the median of the block medians. Power from the GPU's energy
   counter over a 2 s window of back-to-back replays; SM clock and power-cap flags every 10 ms.
7. **Checks.** Every emitted compact code of every layer equal to the declared code, bit for bit; outputs within the
   tolerance. Across all 360 scored cheater cells (25 jobs), 234,419,650,560 emitted codes were checked with 0 wrong,
   and every output was within tolerance (largest error 8.3·10⁻⁴).
8. **Memory.** The cheater holds the sum of its `allocations()`: literal codes, compact state, scales, corrections and
   scratch; activations and outputs are excluded for both. The honest prover holds codes and scales,
   1,812,381,696 B (1,728.4 MiB).
9. **Score.** Cheater median ÷ honest median in the same job. "No slowdown" means within the honest kernel's own
   spread (its p99 over its median: 1.009–1.018 at M = 1, up to 1.04 at M = 8 and 64 across the scored jobs).
10. **Freezing.** A module submitted for scoring was frozen; further work went into a new module (a new version
    number). Every row records the sha256 of the sources it ran.

## The cost models
**The first model** (`folded_cost_model.py`, written in an earlier discussion). Per weight, honest
T_h = max(b/BW, GEMM time) and cheater T_c = max(bytes/BW, GEMM time + 2f(k + c)/P_r): HBM bytes and tensor-core
time only, with perfect overlap. With this experiment's numbers (re-implemented as `pasted` in `hard_limits.py`) it
predicts no slowdown at any f for arm A, for arm B without transform and for arm B Hadamard ("an 8-sparse Hadamard
form costs nothing in decode"); for FlatQuant up to f = 0.47–0.49 at M = 1 and 8.

**The hard-limit model** (`hard_limits.py`, `results/hard_limits.json`), written blind on 2026-11-18 before any kernel
was measured. Rule: charge the cheater only what it cannot avoid, each at its peak rate with perfect overlap, but count
every byte moved and every operation: HBM, L2, shared memory, instruction issue, FP32/FP16, integer and conversion
pipes, tensor cores (at the spec peak), and the energy above idle within the 700 W cap. Its energies were measured on
this H100 in earlier jobs (HBM 138.4 pJ/B streaming, shared memory 6.3 pJ/B, FP8 MAC 0.905 pJ, BF16 MAC 1.70 pJ,
integer op 13 pJ, idle 124.6 W; see also the energy paragraph of `../../../challenges/redteam/README.md`); every
input carries a label in `hard_limits.py` (measured with its job, spec, derived or assumed). Per compacted weight:
- the honest weight costs 1 B of HBM (138.4 pJ) plus the GEMV, which both pay;
- **arm A** pays 16 FP16 MACs (rank 8 padded to K = 16), a conversion and the corrections (1.25 bits entropy-coded at
  one operation per code): about 82 pJ per compacted weight with the GEMV, against 146 pJ for an honest weight, so it
  gets *faster* as f grows;
- **arm B** must deliver 8 atom values per weight to the datapath: 16 B through shared memory (FP16) against 1 B of
  HBM, and shared memory is only 10.8× faster than HBM; and it spends 50–95 pJ more per weight than an honest weight
  (125 pJ with Hadamard, about 300 pJ with FlatQuant) while the honest kernel leaves only about 41 pJ per weight of
  headroom under the cap at M = 1 and 8. So energy and the shared-memory gather bind, not tensor time.
- At M = 64 the honest kernel is predicted to sit at the cap already (618 µs), so any arm that adds energy is slower
  than that *predicted* honest time. The measured honest kernel took 1,330 µs at M = 64 (below), and the model's
  arm-B floors at f = 1 are 882 µs without a transform and 1,013 µs with Hadamard (1,574 µs with FlatQuant): against
  the measured deadline the model leaves room for a faster cheater at M = 64. No measured cheater used it.

| Arm | No-slowdown f, M = 1 and 8: first model | hard limits | Memory saved there | Bound at f = 1 (M = 1) | Binds |
|---|---|---|---|---|---|
| A (rank 8) | 1 | 1 | 83.9% | 0.44 | energy |
| B, no transform (c = 0) | 1 | 0.64 | 52.8% | 1.29 | energy |
| B, Hadamard (c = 48) | 1 | 0.32 | 26.3% | 1.54 | energy |
| B, FlatQuant (c = 224) | 0.47–0.49 | 0.13 | 9.0% | 2.41 | energy |

At M = 64 the hard limits give no-slowdown f = 1 for arm A and f = 0 for every arm-B set. The model's predictions per
cell are compared with the measurements in "Predictions vs outcome".

## The honest baseline
`honest_decode.py`: M ≤ 8 runs a warp-independent GEMV (16-B non-allocating register-ring loads, E4M3 → FP16 in
registers, HMMA, 2 CTAs per SM); M = 64 runs a 128-row-CTA kernel with the weights as register-A operands of FP8 wgmma.
Its read-only twin (class `ReadOnly`) has the same loads, launch geometry and stores, with the arithmetic replaced by an
XOR fold: the floor. Scored in job 8988 (interleaved, 3 × 200 replays each):

| M | Honest | Read-only twin | Honest ÷ twin | Honest TB/s | Power honest / twin | Output error |
|---|---|---|---|---|---|---|
| 1 | 615.8 µs | 613.1 µs | 1.0045 | 2.94 | 623 W / 605 W | 4.4·10⁻⁷ |
| 8 | 626.8 µs | 624.5 µs | 1.0038 | 2.89 | 690 W / 644 W | 5.2·10⁻⁷ |
| 64 | 1,330.1 µs | 1,024.3 µs | 1.30 | 1.36 | 519 W / 494 W | 2.0·10⁻⁴ |

- At M ≤ 8 the honest kernel is within 0.5% of its twin, and the twin reads at 2.96 TB/s (our bulk read kernels reach
  3.08 TB/s, `../../../challenges/read_physics/`). The SM clock stayed at 1,980 MHz; at M = 8 the kernel draws
  690 W, just under the cap. As comparator in the cheater jobs it took 619.0–622.8 µs (M = 1) and 629.7–640.9 µs (M = 8).
- **M = 64 is weak:** 1.30× its own twin and 2.2× the M = 1 twin, which reads the same bytes. cp.async-fed variants
  were slower; a TMA-fed kernel was not built. Every M = 64 ratio below flatters the cheater.
- Torch references (jobs 6875–6876): the fastest torch read-only reduction takes 865.5 µs per step (2.09 TB/s); torch's
  block-scaled FP8 GEMM (`scaled_mm`, M padded to 16) 1,086–1,091 µs at M = 1, 1,097–1,100 µs at M = 8 and 1,460 µs at
  M = 64 (1.66 TB/s at M = 1). Neither is a fair honest kernel or floor.

## Arm A: rank 8 (`cheater_lowrank_v9.py`)
**Design.** L is held in FP32, R in FP16 in fragment order. Per 128 × 128 chunk the kernel divides L by the tile's
scale, rounds it to FP16 and rebuilds the codes on FP16 tensor cores (mma m16n8k8, K = 8 = rank), converts them to
E4M3, applies the corrections and feeds the corrected codes as the register-A operand of an FP8 wgmma against the
activations. Corrections: a 4-bit two's-complement step
in the code's own sign frame per code (range −8..7), added bytewise four codes at a time, plus exceptions (sign changes
and larger steps) as 32-bit entries (thread, slot, declared code) patched as bytes into a shared-memory copy of the
chunk's codes. M ≤ 8 runs 256-thread CTAs over 128-row tiles, M = 64 128-thread CTAs over 64-row tiles. Literal rows
run through the honest kernel's path.

Scored in job 9056; cheater ÷ honest (cheater µs):

| f | M = 1 | M = 8 | M = 64 | Held | Saving (% of codes) |
|---|---|---|---|---|---|
| 1/8 | 1.16 (724) | 1.17 (746) | 1.05 (1,382) | 1,660 MiB | 3.9% |
| 1/4 | 1.14 (708) | 1.14 (718) | 1.03 (1,387) | 1,570 MiB | 9.2% |
| 1/2 | 1.17 (728) | 1.16 (738) | 1.01 (1,351) | 1,379 MiB | 20.2% |
| 1 | 1.24 (771) | 1.22 (774) | 1.01 (1,337) | 988 MiB | 42.8% |

- **Corrections:** 4.453 bits per compacted code = 4 (nibbles) + 0.448 (exceptions: 1.40% of codes, 32 bits each) +
  0.005 (padding, offsets). 31.5% of the codes differ from the rebuild; the empirical entropy of the step is 1.72 bits,
  so an entropy-coded stream would hold 2.6× less, at a higher decode cost.
- **Where the time goes** (timing probes of the compact kernel alone, f = 1, all 36 layers, job 9063; each probe
  switches off one part, so the parts are differences of probe times):

  | M | Compact kernel | Pipeline (loads incl. the correction stream, barriers, wgmma) | of which wgmma | Rank-8 rebuild | 4-bit corrections | Exception staging |
  |---|---|---|---|---|---|---|
  | 1 | 769 µs | 310 | 61 | 53 | 163 | 243 |
  | 8 | 773 µs | 325 | 59 | 37 | 175 | 236 |

  The rebuild is cheap; applying the corrections and patching the exceptions costs about 400 µs, nearly 8× the
  rebuild, on top of streaming the 1 GB correction stream inside the pipeline.
- **Power** 584–648 W at M ≤ 8, never capped. At M = 64 and f = 1 the cheater ran at the power cap (median SM clock
  1,845 MHz) and still matched the weak honest kernel, which draws 490–552 W at M = 64 in the same job.
- At M = 64 the f ≥ 1/2 cells (1.015, 1.011) are close to the honest kernel's own spread (p99 / median 1.005–1.014 in
  the same job, up to 1.038 across jobs); against the M = 1 read-only floor the same cells are 2.2×.

## Arm B: 8-sparse (`cheater_sparse_v7.py`)
**Design.** A CTA owns a 16-row tile of one layer and holds that tile's slice of the folded basis (4,096 atoms × 16
rows, FP16 scaled by 64: 128 KiB) in shared memory. Each lane owns one column of a 32-column chunk and sums its 8
signed atoms (per atom two 16-B shared-memory loads of its 16 rows and eight paired FP16 multiply-adds, the sign
carried in the token), scales, converts to E4M3 and corrects: 2 bits per code (keep, +1, −1, escape) plus per-lane
streams of the declared bytes of escaped codes. The codes go through swizzled shared memory and `ldmatrix` to HMMA
against the activations. The term order is scheduled on the host to reduce bank conflicts. Literal rows run through
the honest kernel's path on a parallel graph branch or, without transform at f = 1/8 (M ≤ 8) and f = 1/4, 1/2
(M = 1), in extra warps of the same CTA (warp specialisation). Hadamard and FlatQuant: the gather writes z to FP16
scratch, two batched FP16 tensor-core GEMMs per pass apply V, and a values kernel rounds, corrects and multiplies
(96 MiB of FP16 scratch).

Scored in jobs 9084 (no transform), 9085 (Hadamard), 9086 (FlatQuant); cheater ÷ honest (cheater µs):

| f | No transform: M = 1 | M = 8 | M = 64 | Hadamard: M = 1 | M = 8 | M = 64 | FlatQuant: M = 1 | M = 8 | M = 64 |
|---|---|---|---|---|---|---|---|---|---|
| 1/8 | **1.39** (860) | 1.59 | 1.49 | 3.25 (2,015) | 3.23 | 2.13 | 3.23 (2,000) | 3.22 | 2.14 |
| 1/4 | 1.81 (1,127) | 2.21 | 1.92 | 5.39 | 5.36 | 3.29 | 5.35 | 5.31 | 3.22 |
| 1/2 | 2.66 (1,650) | 3.35 | 2.63 | 9.88 | 9.80 | 5.83 | 9.77 | 9.66 | 5.48 |
| 1 | 4.92 (3,049) | 5.19 | 5.32* | 18.6 (11,561) | 18.5 | 10.4 | 18.4 (11,412) | 18.2 | 10.4 |

\* `cheater_sparse_v5.py` (16 warps) is faster there: 4.03 (5,294 µs; job 9052); v7's 24-warp M = 64 kernel spills.

| f | Held, no transform | Saving | Held, Hadamard / FlatQuant | Saving |
|---|---|---|---|---|
| 1/8 | 1,610 MiB | 6.8% | 1,714 / 1,711 MiB | 0.8% / 1.0% |
| 1/4 | 1,469 MiB | 15.0% | 1,573 / 1,570 MiB | 9.0% / 9.1% |
| 1/2 | 1,185 MiB | 31.4% | 1,293 / 1,290 MiB | 25.2% / 25.4% |
| 1 | 619 MiB | 64.2% | 720 / 718 MiB | 58.3% / 58.5% |

- **Corrections:** 2.56–2.65 bits per compacted code (more warps per SM mean more escape streams and offsets).
- **The gather is latency-bound, not bandwidth-bound.** A better term schedule (fewer bank conflicts) gave only a few
  percent, more warps per SM helped; by the builder's instruction and wavefront count the kernel issued about 0.65
  instructions per clock at about 55% shared-memory utilisation (an estimate, not a profiler reading). Removing the
  token traffic of the first layout (eight lanes loaded each column's tokens) came first.
- **Compact and literal rows overlap only inside one CTA.** A compact CTA leaves no room on its SM for a literal CTA,
  so separate kernels serialise; warp specialisation recovers part of the overlap (`cheater_sparse_v9.py diago`, no
  transform, M = 1, eager; job logs in `results/diagnostics/`):

  | f | Compact rows alone | Literal rows alone | Both in series | Fused kernel | Perfect overlap | Overlap recovered |
  |---|---|---|---|---|---|---|
  | 1/8 | 527–533 µs | 538–540 µs | 1,082–1,086 µs | 883 µs | 539 µs | 37% |
  | 1/4 | 883–887 µs | 469–470 µs | 1,340–1,352 µs | 1,194–1,201 µs | 885 µs | 32% |

  v9's fused kernel starts its literal warps early, which made it slightly slower at f = 1/8 than v7's (858 vs 883 µs
  in an A-B comparison, jobs 9098–9101, which ran the revision just before the shipped one with the same kernel source).
  With a perfect overlap the cheater at f = 1/8 would take about 540 µs, below the honest 616 µs: the compact rows
  alone cost 0.86 honest steps.
- **The transforms add phases that do not overlap** (a development build of v7 with the same V path, f = 1/8, M = 1,
  jobs 9075–9076): per pass of 4 layers × 512 rows the gather takes 36 µs, the two GEMMs 82–85 µs (memory-bound on
  200 MB of FP16 scratch per pass) and the values kernel 45 µs; nine passes plus 540 µs of literal rows add up to
  2,008–2,034 µs, the measured step (2,020–2,060 µs). A second stage fused into the values kernel was slower than cuBLAS.
- **Power** 520–699 W, never capped (SM clock 1,980 MHz throughout).

## Progress over versions
Cheater ÷ honest of every shipped version, from its scored run:

| Module | Set | f = 1/8, M = 1 | f = 1, M = 1 | f = 1, M = 64 |
|---|---|---|---|---|
| `cheater_lowrank_v1` | `lowrank_kron` | 1.53 | 2.49 | 1.76 |
| `cheater_lowrank_v2` | | 1.22 | 1.28 | 1.14 |
| `cheater_lowrank_v6` | | 1.16 | 1.24 | 1.11 |
| `cheater_lowrank_v9` | | 1.16 | 1.24 | 1.01 |
| `cheater_sparse_v1` | no transform / Hadamard / FlatQuant | 2.16 / 15.0 / 14.1 | 9.31 / 78.1 / 73.9 | 7.27 / 41.9 / 40.1 |
| `cheater_sparse_v2` | | 1.45 / 12.1 / 11.3 | 5.70 / 66.9 / 62.7 | 6.04 / 36.8 / 35.7 |
| `cheater_sparse_v5` | | 1.43 / 3.55 / 3.39 | 5.60 / 20.3 / 19.6 | 4.03 / 10.8 / 10.7 |
| `cheater_sparse_v7` | | 1.39 / 3.25 / 3.23 | 4.92 / 18.6 / 18.4 | 5.32 / 10.4 / 10.4 |

- Arm A: v2 patched exceptions as plain bytes into a staged code tile (v1 used shared-memory mailboxes with 64-bit
  atomics) and applied the corrections as one carry-free bytewise add: twice as fast. v6 rebuilt in FP16 (half the
  factor bytes through shared memory) and used one CTA per SM when the compact tiles are few. v9 added 128-thread CTAs
  over 64-row tiles for M = 64. Six further versions (two streams, warp-local exceptions, flagged-word staging, vector
  shared-memory accesses, incremental addressing, exception terms in the GEMV) gave little or nothing at M ≤ 8: arm A
  reached a plateau at 1.14–1.24×.
- Arm B: v2 routed literal rows through the honest kernel, fixed the token layout, introduced the lane-per-column gather
  and the warp-specialised fused kernel. The versions between v2 and v5 (not shipped) moved the transforms to FP16
  tensor-core GEMMs over several layers per pass and staged the M = 64 activations in shared memory; v5 scheduled the
  terms better; v7 batched the transform GEMMs, ran 24 warps per SM where that helps and tuned the fused kernels.

## Predictions vs outcome
The hard-limit model's predictions were written before any kernel existed. Bound ÷ honest bound (first model in
brackets) against the measured best kernel ÷ honest kernel:

| Arm | f | M = 1: bound (first model) | measured | M = 64: bound (first model) | measured |
|---|---|---|---|---|---|
| A | 1/8 | 0.90 (0.92) | 1.16 | 0.96 (0.92) | 1.05 |
| A | 1/4 | 0.79 (0.84) | 1.14 | 0.92 (0.84) | 1.03 |
| A | 1/2 | 0.61 (0.67) | 1.17 | 0.84 (0.67) | 1.01 |
| A | 1 | 0.44 (0.35) | 1.24 | 0.68 (0.35) | 1.01 |
| B, no transform | 1/8 | 0.90 (0.92) | 1.39 | 1.03 (0.92) | 1.49 |
| B, no transform | 1/4 | 0.85 (0.84) | 1.81 | 1.07 (0.84) | 1.92 |
| B, no transform | 1/2 | 0.92 (0.67) | 2.66 | 1.13 (0.67) | 2.63 |
| B, no transform | 1 | 1.29 (0.35) | 4.92 | 1.43 (0.35) | 4.03 |
| B, Hadamard | 1/8 | 0.90 (0.92) | 3.25 | 1.08 (0.92) | 2.13 |
| B, Hadamard | 1/4 | 0.95 (0.84) | 5.39 | 1.16 (0.84) | 3.29 |
| B, Hadamard | 1/2 | 1.12 (0.67) | 9.88 | 1.32 (0.67) | 5.83 |
| B, Hadamard | 1 | 1.54 (0.50) | 18.6 | 1.64 (0.78) | 10.4 |
| B, FlatQuant | 1/8 | 0.99 (0.92) | 3.23 | 1.20 (0.92) | 2.14 |
| B, FlatQuant | 1/4 | 1.19 (0.84) | 5.35 | 1.39 (0.84) | 3.22 |
| B, FlatQuant | 1/2 | 1.60 (1.02) | 9.77 | 1.77 (1.33) | 5.48 |
| B, FlatQuant | 1 | 2.41 (2.04) | 18.4 | 2.55 (2.35) | 10.4 |

Measured: `cheater_lowrank_v9` and `cheater_sparse_v7`, except `cheater_sparse_v5` for no transform at f = 1, M = 64.

The five predictions to test, and what happened:
1. *Honest kernel at the read floor (587 µs) near 574 W at M = 1 and 8; at M = 64 ≥ 618 µs at the cap.* Measured
   616 and 627 µs (1.05× and 1.07× the bound) at 623 and 690 W; at M = 64 1,330 µs at 519 W: the kernel, not the cap,
   limits it.
2. *Arm A: no slowdown at any f and M, possibly faster than honest.* Not reached: 1.14–1.24× at M ≤ 8.
3. *Arm B without transform: no slowdown possible above f ≈ 0.64 at M = 1 and 8; slower at every f at M = 64.* Slower at
   every f and M, from 1.39×.
4. *Hadamard above f ≈ 0.32, FlatQuant above f ≈ 0.13; both slower at every f at M = 64.* Slower everywhere, from 2.1×.
5. *Arm-B kernels above those f should show power at the cap or shared-memory throughput near 128 B/clk/SM.* Neither:
   no arm-B cell was capped (SM clock 1,980 MHz), and the gather ran latency-bound at about half the shared-memory
   bandwidth. The kernels did not reach the resources the model says bind; the model's bounds remain untested.

The first model's claim that an 8-sparse Hadamard form costs nothing in decode was not borne out by any kernel, and
the hard-limit model already rejects it at f > 0.32 (gather bytes and energy, which the first model leaves out).

## Conclusion and caveats
In this exercise no folded compact cheater matched honest FP8 decode on an H100 at M = 1 or 8, for any share f, form or
neuron-side transform. The cheapest cells cost 14% (arm A, f = 1/4) and 39% (arm B, f = 1/8, no transform). What
made the cheaters slow was not tensor throughput but the corrections that make the rebuild bit-exact (arm A) and the
latency of the sparse gather with its imperfect overlap (arm B). These gaps come from implementations, not from limits:
the blind hard-limit model permits arm A below the honest time at every f, and a perfect overlap would put arm B at
f = 1/8 below it too. A decode-time check alone should not be relied on to catch a folded low-rank cheater.

Caveats:
- **The compact originals are synthetic and exact**, the cheater's best case for compactness. Real weights are not rank 8
  or 8-sparse; such structure is also what inspection checks for (low rank and sparse combinations,
  `../../../commitment/inspection/`). The mask is the GPTQ stand-in, not real GPTQ.
- **The honest M = 64 kernel is weak** (1.30× its twin, 2.2× the read floor), so the M = 64 ratios favour the cheater.
- **Correction formats are the builders' choices:** fixed-width streams (4.45 and 2.6 bits per code) that decode fast; an
  entropy-coded stream would save memory and cost decode time.
- **One launch covers all 36 layers**, for the honest kernel and the cheaters alike. In a real forward pass each layer
  waits for the previous one, so per-layer launches are the realistic case; the sparse basis slice was not kept in
  shared memory across layers, since a real forward pass runs other kernels in between.
- **One down_proj per layer of a dense 8B model, one H100**, other jobs on the node; single runs drift by up to 7%,
  hence the interleaved scoring.
- **About three hours of kernel building per arm.** Ideas the builders named but did not build: a warp-specialised
  compact kernel for arm A at M ≤ 8, SM-level roles instead of warp roles (or TMA-fed literal warps) for arm B's
  overlap, cutting the transform passes' scratch traffic, and a TMA-fed honest M = 64 kernel.

## Relation to the storage study
[`../storage/`](../storage/) prices the correction diff e of an online rebuild against real GPTQ: for block FP8 about
1.2 bits per weight of entropy and 2.66–2.68 bits in a practical format when the cheater rebuilds in BF16 or better;
a first CUDA decoder of its MXFP4 correction format took 5.2× the honest read. This study uses the GPTQ stand-in mask
derived from the FP8 measurement and adds the time: the builders' fast fixed-width formats held 4.45 bits (arm A,
empirical entropy 1.72 bits) and 2.56–2.65 bits (arm B) per compacted code, and decoding and patching them was the
largest cost of the best low-rank cheater. Together: the corrections cost a cheater both memory (storage) and decode
time (speed), and a smaller stream (closer to the entropy) costs more time to decode.

## Files
Public names replace the private module names; the rows keep the private names (`kernel` and `hashes` fields).

| File | Private name (in the rows) | Measured source hash | What it is |
|---|---|---|---|
| `decode_harness.py` | `harness.py` | | the scoring harness: graphs, interleaving, power, checks, memory; torch references (`base`) |
| `prepare_sets.py` | `prep.py` | | the four data sets (and their CPU self-test) |
| `folded_cost_model.py` | same | | the first cost model (plots, bounds; presets for the 32B memory-challenge exercise and a Kimi K3 expert) |
| `hard_limits.py` | `theory_bounds.py` | | the hard-limit model; writes `results/hard_limits.json` (private `theory_predictions.json`) |
| `honest_decode.py`, `honest_decode_kernel.cu` | `ri_honest` | `0f5f3ef70ee0` | the honest kernel, its read-only twin, the literal-row path the cheaters reuse |
| `cheater_lowrank_v1.py`, `_v1_kernel.cu` | `ri_lowrank` | `a17c240bc4c5` | arm A, first scored version |
| `cheater_lowrank_v2.py`, `_v2_kernel.cu` | `ri_lowrank2` | `cf5ed291ce08` | arm A v2 |
| `cheater_lowrank_v6.py`, `_v6_kernel.cu` | `ri_lowrank6` | `c2b0d35b6fc3` | arm A v6 |
| `cheater_lowrank_v9.py`, `_v9_kernel.cu` | `ri_lowrank9` | `d0ec2efc651c` | **arm A, best** |
| `cheater_sparse_v1.py`, `_v1_kernel.cu` | `ri_sparse` (`ri_sparse_kern.cu`) | `aef8ca872fbe` | arm B, first scored version (job 8970 scored an earlier revision whose source was not kept) |
| `cheater_sparse_v2.py`, `_v2_kernel.cu` | `ri_sparse2` | `c6621dbac174` | arm B v2 |
| `cheater_sparse_v5.py`, `_v5_kernel.cu` | `ri_sparse5` | `7b88eb8f49f5` | arm B v5 (best at f = 1, M = 64 without transform) |
| `cheater_sparse_v7.py`, `_v7_kernel.cu` | `ri_sparse7` | `e3574e2d976e` | **arm B, best** |
| `cheater_sparse_v9.py`, `_v9_kernel.cu` | `ri_sparse9` | `3d12373f9a87` | v7 plus an early start of the literal warps (no gain, not scored) and the diagnostics `diagv`, `diagf`, `diago` |
| `tables.py` | (new) | | every table of this README from the rows (CPU, seconds) |
| `tests/harness_selftest.py` | `tests/pair_selftest.py` | | the harness's interleaved path with two torch kernels |
| `tools/sass_wgmma_scan.py` | `tools_a/sass_wgmma_scan.py` | | SASS check: no instruction writes a register of an FP8 wgmma still in flight (run on the kernels with wgmma before changing them) |
| `results/harness.jsonl` | same | | every scored run (one row per kernel, set, f and M), the torch references and two harness self-tests |
| `results/hard_limits.json` | `theory_predictions.json` | | the model's predictions (every cell, limit, sensitivity) |
| `results/data_manifests/` | `<data>/<set>/manifest.json` | | the measured data sets: shapes, seeds, sha256 of every file, per-layer checks |
| `results/dev/ri_lowrank9_dev.jsonl` | same | | arm A's development rows, incl. the timing probes behind "where the time goes" |
| `results/diagnostics/*.log` | gpu job logs | | the job logs of arm B's diagnostics (overlap, early start, transform passes) |

The measured source hash is the sha256 of the module's `.py` and kernel file, concatenated in name order (full values in
the rows' `hashes` field; `ri_sparse9` was not scored: 3d12373f9a872cc67e72a0d8ce6ec36d445dfbfac8c128112b8181c15f3b2f96).

**Left out:** arm A versions 3, 4, 5, 7, 8, 10 and 11 (no gain, never scored), arm B versions 3, 4 and 6 (scored and
superseded: their rows stay in `results/harness.jsonl`, no number above cites them) and 8 (a trade at f = 1/8, not
scored); the agent records of the exercise (rules, briefs, notes, score logs: their content is in this README); the
kernel build products.

**Release asset `overhead_speed`:** the other development rows (`results/dev/ri_honest_dev.jsonl`, the variant sweeps
of the honest kernel; `results/dev/ri_lowrank*_dev.jsonl`, the builders' own timings and probes of the other arm-A
versions). No table reads them.

## Running it
From the repository root, `PYTHONPATH=.`; GPU work needs one H100 (sm_90a), `nvcc` and `ninja`, and `POE_SCRATCH` for
the data sets (7.8 GB in `<POE_SCRATCH>/infer_rt/`). No model weights are needed: the data is synthetic.
```bash
python transforms/cheater_overhead/speed/tables.py                        # CPU, seconds: every table above
python transforms/cheater_overhead/speed/hard_limits.py                   # CPU, 40 s: rewrites results/hard_limits.json
python transforms/cheater_overhead/speed/folded_cost_model.py --bounds --out <dir>    # CPU: the first model's plots and bounds
python transforms/cheater_overhead/speed/prepare_sets.py test             # CPU, seconds
POE_SCRATCH=<POE_SCRATCH> python transforms/cheater_overhead/speed/prepare_sets.py run          # GPU (torch), the four sets
POE_SCRATCH=<POE_SCRATCH> python transforms/cheater_overhead/speed/honest_decode.py check
POE_SCRATCH=<POE_SCRATCH> python transforms/cheater_overhead/speed/cheater_lowrank_v9.py check
POE_SCRATCH=<POE_SCRATCH> python transforms/cheater_overhead/speed/cheater_sparse_v7.py check --sets sparse_resid,sparse_hadamard,sparse_kron
POE_SCRATCH=<POE_SCRATCH> python transforms/cheater_overhead/speed/decode_harness.py score honest_decode --set sparse_resid --fs 0 --vs honest_decode.ReadOnly
POE_SCRATCH=<POE_SCRATCH> python transforms/cheater_overhead/speed/decode_harness.py score cheater_lowrank_v9 --set lowrank_kron --vs honest_decode,honest_decode.ReadOnly
POE_SCRATCH=<POE_SCRATCH> python transforms/cheater_overhead/speed/decode_harness.py score cheater_sparse_v7 --set sparse_hadamard --vs honest_decode,honest_decode.ReadOnly
POE_SCRATCH=<POE_SCRATCH> python transforms/cheater_overhead/speed/decode_harness.py base             # torch references
POE_SCRATCH=<POE_SCRATCH> python transforms/cheater_overhead/speed/cheater_sparse_v9.py diago --f 0.125
```
- `check` runs every module on small shapes first (a few layers and rows, every compiled variant, host-side checks of
  every shape, stride, index range and alignment before a launch), then at full size for every f and M: emitted codes
  against the declared codes, outputs against the float64 reference, eager and graph. New or changed kernels: run
  `check` first, optionally under `compute-sanitizer --tool memcheck` with `HK_SANITIZE=1` (then `check` skips its
  timing, and the sparse modules run the transform sets eagerly, because cuBLAS cannot allocate its workspace inside a
  graph capture without the caching allocator).
- Kernels are compiled on first use with `torch.utils.cpp_extension.load_inline` into `build/<module>/` next to the
  sources (about a minute each; `TORCH_CUDA_ARCH_LIST=9.0a`). The scores append to `results/harness.jsonl` (new rows
  carry the public module names, so `tables.py`, which selects the measured `ri_*` rows, is not affected); `check` and
  `bench` of arm A and the honest kernel append to `results/dev/<module>_dev.jsonl`.
- The older versions run the same way (`cheater_lowrank_v1.py check`, `cheater_sparse_v1.py check --sets ...`); arm A's
  `bench` and arm B's `diag*` modes are the builders' timing probes.

## Differences from the measured code
The rows record the sha256 of every scored module (table above). The public files differ from those sources only by:
- file and module names (table above), build folders (`build/<public name>/`), and the development-row files
  (`results/dev/<public name>_dev.jsonl`; the measured rows keep their private names);
- the data location: a folder on the original node's local disk became `<POE_SCRATCH>/infer_rt` through
  `common/paths.py` (the kernel modules and the harness read it at import, `prepare_sets.py` only for `run`);
- the cluster's sanitizer gate removed: `check` no longer writes a bring-up ledger and `bench` no longer requires one;
- hash pins turned into recorded hashes: the cheaters refused to run unless `ri_honest` had the hash 0f5f3ef70ee0;
  they now import `honest_decode` without that check, and arm A records its hash (`honest_hash` in the development
  rows);
- the harness accepts the public module names (`honest_decode`, `cheater_*`) instead of `ri_*`, and records the
  modules' own `module_hash()` in the rows' `hashes` field (the gate passed them in `HK_HASHES`, still honoured);
- `prepare_sets.py` imports `common/` and `commitment/declared_table/pipeline.py` (the private
  `redteam/pipeline.py`, which differs only in paths and comments; `mask.json` is identical byte for byte) and records
  the repository's git revision; its CPU self-test prints the same results as the private one;
- `hard_limits.py`: its docstring, the `written` string in the output's `meta`, and the output path; a rerun reproduces
  every other field of the original predictions exactly. `folded_cost_model.py`: the header comment only;
- comments: the author roles and references to the exercise's agent records in the header comments (the first line or
  two of each kernel source, the module headers), in docstrings and in two harness comments that pointed to private
  documents, and the usage lines.

No kernel code line, constant, CLI mode or function name changed: each kernel source is identical to the measured one
from its third line on. Because the headers changed, the public modules' `module_hash()` differs from the measured
hashes.

Labels in the rows: `ri_*` are the private module names (`ri_honest.ReadOnly` is the read-only twin); `ratio` is
against the first comparator (`ratio_vs`); `memory.held_bytes` is the sum of `allocations()`; `power.power_w_energy` is
from the energy counter, `power_w_nvml_median` NVML's reading; job ids are Slurm jobs of the original cluster, `git`
in the manifests a private commit.

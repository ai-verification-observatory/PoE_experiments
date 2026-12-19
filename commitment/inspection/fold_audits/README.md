# Fold audits: can a blind search find a folded compact form behind a neuron-side mixer? (toy)

A cheater whose weights have a **linear compact form** can fold the verifier's residual-side rotation Q into it
offline: with W = S·P (S sparse, P a secret orthogonal basis), W·Qᵀ = S·(P·Qᵀ), so it stores S and the one shared
matrix P·Qᵀ and rebuilds a weight with k multiply-adds (k = non-zeros per row) instead of the d of expand-then-rotate
(`folding_experiments.py`, below). To hide S from row-wise tests it can multiply every matrix by its own secret
orthogonal **neuron-side mixer** L_e: the committed weights are W_e = L_e·S_e·P. Inspection v3 (`../README.md`) does
not search for sparsity in a secret basis: originals that are sparse in a secret dictionary pass it, and the theory
prices them instead. The question here: can an auditor who sees only the committed matrices, and knows neither P, nor
L_e, nor the supports, detect such weights by searching for the structure the fold leaves?

**This is a toy.** Gaussian coefficients and a Gaussian null, residual widths d = 256–2048 (real models have
d = 3,584–7,168), d_n = 3d/4 neurons per matrix, no trained weights, no calibration on honest models.

**Answer, in this toy.** Without a mixer, a row-wise search finds P (up to d = 1024). With a mixer, only a statistic
that no orthogonal mixer can change is left, and its search finds the basis only at small d: with held-out scoring,
per-row and per-matrix supports are still detected (weakly) at d = 1024 and not at d = 2048, while the true basis
still scores 11.5 and 8.0 there. A second optimiser fails the same way. Supports shared by all matrices are found at
every size. A cheap block-diagonal mixer of 8–32 rows (8–32 multiply-adds per weight, against k = 256 for the fold)
escapes all three searches at d = 2048, even when the auditor is told the blocks.

**Detection by energy.** The toy's sparse forms also differ from its null in a simpler way: the energies of their
matrices, blocks and rows, which no orthogonal mixer changes, vary 8 times as much as the null's, and 13 matrices
detect that without any search (result 5). The cheater removes this for free by rescaling its rows to the null's
energy distribution. Against that energy-matched cheater the searches find the same as before or more: nothing
changes behind the dense mixer, some boundary cells of the cheap mixer become easier, and the escapes at d = 2048
hold (result 5). So the results above are also detection results, for these statistics and in this toy.

## The toy
- **Weights.** n_mat matrices W_e = L_e·S_e·P of shape d_n × d, d_n = 3d/4, sharing one Haar basis P. Each row of S_e
  has k = d/8 Gaussian non-zeros (θ = 1/8). Three support patterns:
  - `per-row`: every row its own random support;
  - `groups-shared`: 8 groups of d_n/8 rows, each group sharing k positions, the same partition in every matrix;
  - `groups-per-matrix`: the same, with a new partition per matrix.
- **Mixer.** L_e is a Haar d_n × d_n per matrix (the "dense" mixer, about d_n multiply-adds per weight online), or in
  the last run a block-diagonal Haar of b × b on rows interleaved across the 8 groups (b multiply-adds per weight; a
  block inside one group would hide nothing, since its rows share one support).
- **Null.** Dense Gaussian matrices of the same energy (entries N(0, k/d)), searched the same way.
- **What is not simulated.** No BF16 rounding or quantisation: the matrices are exact float64 (float32 for d = 1024
  in one CPU run). Q itself does not appear: an orthogonal Q only replaces P by P·Qᵀ, and every search below is over
  all orthogonal bases, so committed and (unquantised) declared weights are the same problem. Only orthogonal mixers.

## The searches and their statistics
Each search looks for an orthogonal basis A = (a_1 … a_d) of the residual side; the statistic is then read at the
found basis, at the true basis ("oracle", unavailable to the auditor), at a random Haar basis, and for the null.
- **Row search** (`search_rows`): l4 / MSP orthogonal dictionary learning on all rows X of all matrices,
  A ← polar((Z∘Z∘Z)ᵀ·X) with Z = X·Aᵀ, 60 steps from one Haar start. Statistic: the share of each row's energy in
  its k largest coefficients in basis A, mean over rows (dense null about 51–52%; 100% at P without a mixer). Any
  neuron-side mixer changes the rows, so this search is not blind to it.
- **Energy search** (`search_energy`, `strong_search`): uses only u_ej = |W_e·a_j|² = a_jᵀ·C_e·a_j with
  C_e = W_eᵀ·W_e, which no orthogonal neuron-side mixer changes (checked in the self-test). Statistic
  ρ(A) = mean_j Var_e(u_ej) / (2·mean_e(u_ej)² / d_n), which is 1 for Gaussian matrices (u/σ² is χ² with d_n degrees
  of freedom) and larger when matrices put unequal energy on a direction, as k-sparse supports do. The search is the
  fixed point A ← polar(G), G_jl = Σ_e (u_ej − ū_j)·(C_e·a_j)_l, an ascent on the unnormalised Σ_j Var_e(u_ej).
- **Jacobi search** (`jacobi_search`): maximises ρ itself, two basis vectors at a time: each round rotates d/2
  disjoint pairs, each by its best angle (grid plus three refinements; angle 0 is a candidate, so ρ never falls); a
  sweep is the d − 1 rounds of a round robin.
- **Block-energy search** (`run_cheap`): the energy search over the b-row blocks of every matrix, each block treated
  as a matrix of b rows (ρ with b in place of d_n). It is told the block layout: the auditor's best case, since a row
  permutation would hide the blocks for free.
- **In-sample vs held-out.** In-sample, the statistic is read on the matrices the search was run on; this inflates
  it (the search on dense Gaussian matrices reaches ρ ≈ 4.5). Held-out, the found basis is scored on n_mat fresh
  matrices of the same construction (same P, same shared partition), where any fixed basis on Gaussian matrices gives 1.
  This is cleaner than what an auditor has (it would split its own matrices, halving n_mat).

## Results
Every table comes from `tables.py` (CPU, standard library, under a second), which reads the rows in `results/`.

### 1. First audit: one start, 80 steps, in-sample scoring
Job 6562: one H100 SXM 80 GB (`sxm-node`), torch 2.14.1+cu130, float64, 2026-11-17 05:15–05:32 CET.

Row search (192 matrices; % of row energy in the k largest coefficients, found, oracle P in parentheses where it is
not 100.0):

| weights | d = 256 | d = 512 | d = 1024 | d = 2048 |
|---|---|---|---|---|
| per-row | 99.7 | 99.7 | 99.7 | 64.8 |
| groups-shared | 100.0 | 100.0 | 100.0 | 100.0 |
| groups-per-matrix | 99.7 | 99.7 | 99.7 | 70.9 |
| per-row + dense mixer | 52.1 (52.3) | 51.7 (51.3) | 51.2 (50.8) | 50.9 (50.5) |
| groups-shared + dense mixer | 52.0 (51.5) | 51.6 (50.9) | 51.3 (50.6) | 51.0 (50.4) |
| null (dense) | 52.1 | 51.6 | 51.2 | 51.0 |

Energy search with the dense mixer (ρ found / oracle, in-sample; n_mat = 3d/4, and 64 or 768 at d = 256):

| d | matrices | per-row | groups-shared | groups-per-matrix | null |
|---|---|---|---|---|---|
| 256 | 64 | 13.09 / 11.11 | 21.76 / 7.81 | 12.54 / 7.89 | 11.39 |
| 256 | 192 | 12.18 / 11.39 | 14.62 / 7.89 | 8.71 / 7.92 | 4.66 |
| 256 | 768 | 11.71 / 11.52 | 10.91 / 7.97 | 8.19 / 7.99 | 2.31 |
| 512 | 384 | 12.00 / 11.43 | 14.80 / 7.97 | 4.66 / 7.97 | 4.45 |
| 1024 | 768 | 4.48 / 11.46 | 14.76 / 7.97 | 4.41 / 7.98 | 4.37 |
| 2048 | 1536 | 4.38 / 11.50 | 14.74 / 7.97 | 4.36 / 8.00 | 4.34 |

- The row search finds P without a mixer (99.7–100% against 51–52%) up to d = 1024 and starts to fail at d = 2048
  for per-row and per-matrix supports. With the mixer it is at the null for every d: the mixer defeats it.
- The energy search, blind to the mixer, finds per-row supports up to d = 512 and per-matrix groups only at d = 256;
  beyond that found ≈ null although the oracle stays at 11.5 and 8.0, so the search fails, not the statistic.
  Shared groups are found at every d. With 64 matrices at d = 256 the in-sample null (11.4) hides everything.
- Read with result 2: the small gaps at d = 1024 (4.48 and 4.41 against 4.37) were already a weak signal, which
  held-out scoring shows.
- Cross-checks: the same code on the CPU (job 6572, same server, 02:15–02:39 CET; d = 1024 in float32) and the numpy
  reference `audit_cpu_check.py` (d = 256, same server, the same night) agree within seed noise (the generators
  differ); e.g. the d = 256 null at 64 / 192 / 768 matrices is 11.37 / 4.68 / 2.31 (torch, CPU) and 11.24 / 4.65 /
  2.31 (numpy). Search time at d = 2048: about 2.4 min per form on the H100.

### 2. Strong search with held-out scoring
4 Haar starts + 4 data-seeded starts (the eigenvectors of C_e of one random searched matrix: blind to the mixer,
k-sparse in P when a matrix's rows share supports, as dense as a random start otherwise), 300 steps each; the auditor
keeps the start with the highest in-sample ρ. n_mat = 3d/4, float64. Jobs 6627 (d = 1024, 32 min), 6628 and 6629
(d = 2048, about 62 min per form, 460 s per start): one **H100 NVL** (`nvl-node`), torch 2.14.1+cu126 (that
node's driver supports CUDA 12.8 only), 2026-11-17 13:36–18:17 CET. A self-test on that GPU (job 6626) reproduces
the H100 SXM self-test (ρ = 1.038783); an earlier one (6625) had fallen back to the CPU unnoticed, hence the flag
`--require-cuda`.

ρ in-sample / held-out:

| d | weights | found (best start) | held-out, random starts | held-out, seeded starts | oracle P | random basis |
|---|---|---|---|---|---|---|
| 1024 | dense (null) | 4.57 / 1.00 | 1.00 | 1.00 | 0.99 / 1.00 | 1.00 / 1.00 |
| 1024 | per-row | 4.78 / **1.21** | 1.18–1.23 | 1.13–1.21 | 11.48 / 11.46 | 1.02 / 1.02 |
| 1024 | groups-shared | 15.17 / 8.01 | 7.97–8.00 | 7.99–8.01 | 7.98 / 8.00 | 1.01 / 1.01 |
| 1024 | groups-per-matrix | 5.33 / **2.13** | 1.01–1.02 | 1.95–2.13 | 7.98 / 8.00 | 1.02 / 1.01 |
| 2048 | dense (null) | 4.53 / 1.00 | 1.00 | 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| 2048 | per-row | 4.57 / **1.01** | 1.01 | 1.01 | 11.50 / 11.50 | 1.01 / 1.01 |
| 2048 | groups-shared | 15.17 / 8.00 | 7.99–8.00 | 7.99–8.00 | 7.99 / 8.00 | 1.01 / 1.01 |
| 2048 | groups-per-matrix | 4.57 / **1.03** | 1.01 | 1.02–1.03 | 7.99 / 8.00 | 1.01 / 1.01 |

- Held-out scoring removes the in-sample inflation: the null falls from 4.57 to 1.00.
- **d = 1024:** the search does not recover P for per-row supports (1.21 of 11.46) or per-matrix groups (2.13 of
  8.00), but both sit clearly above the null and above a random basis: in this toy all three forms are detected at
  d = 1024 without recovering P. The seeded starts are what finds the per-matrix groups (random starts stay at the
  null); for per-row supports they do nothing, as expected. Per-row in-sample ρ was still rising at step 300
  (4.73 → 4.78 over the last 50 steps).
- **d = 2048:** for per-row supports the search is no better than a random basis (1.01), for per-matrix groups 0.02
  above it (1.03). Shared groups are found exactly, as at every d. All starts of a form end within 0.05 in-sample of
  each other, so more starts of this kind would not change this; the true basis still scores 11.5 / 8.0.

### 3. Jacobi search on the same matrices
The same matrices, starts and held-out matrices as the strong search: the run replays that run's random stream and
checks it (the in-sample ρ of P and of the random basis match the logged values to 10 digits for every form; the
seeded start uses the same matrix). B_e = A·C_e·Aᵀ is kept in float32 on the GPU and re-formed from C_e in float64 after
every sweep (exact ρ); at most 15 sweeps. Jobs 6817 (d = 1024; 35 s per sweep) and 6818–6823, 6827 (d = 2048, one
form and start each, 554 s per sweep): H100 SXM (`sxm-node`), torch 2.14.1+cu130, 2026-11-18 14:33–18:03 CET.

ρ in-sample / held-out, Jacobi after 15 sweeps vs the fixed point's 300 steps from the same start:

| d | weights | start | Jacobi | fixed point |
|---|---|---|---|---|
| 1024 | dense (null) | random / seeded | 4.17 / 1.00, 4.23 / 1.00 | 4.55 / 1.00, 4.57 / 1.00 |
| 1024 | per-row | random / seeded | 4.25 / 1.02, 4.30 / 1.02 | 4.78 / 1.22, 4.73 / 1.13 |
| 1024 | groups-shared | random / seeded | 14.59 / 8.01, 14.66 / 7.98 | 15.16 / 8.00, 15.17 / 7.99 |
| 1024 | groups-per-matrix | random / seeded | 4.21 / 1.02, 4.41 / 1.24 | 4.61 / 1.02, 5.33 / 2.13 |
| 2048 | dense (null) | random | 4.15 / 1.00 | 4.50 / 1.00 |
| 2048 | per-row | random / seeded | 4.19 / 1.01, 4.24 / 1.01 | 4.54 / 1.01, 4.57 / 1.01 |
| 2048 | groups-shared | random | 14.55 / 7.99 | 15.16 / 8.00 |
| 2048 | groups-per-matrix | random / seeded | 4.17 / 1.01, 4.23 / 1.01 | 4.52 / 1.01, 4.57 / 1.03 |

Oracle P: 11.5 (per-row) and 8.0 (groups) held-out; random basis 1.00–1.02.
- Jacobi is no better anywhere and worse at d = 1024 (per-row 1.02 against 1.13–1.22, per-matrix groups 1.24
  against 2.13). It climbs more slowly per unit of compute and had not converged after 15 sweeps: the last sweep
  still rotated 99.9% of all pairs, except on groups-shared (12%), where it converges and finds the subspaces.
- Two different optimisers fail the same way at d = 2048 while the true basis scores 11.5 / 8.0. That points to the
  landscape (no basin of the true basis reachable from these starts), not to the fixed point. Not tested: starts
  near P (the basin's size), which would settle it. 15 sweeps is a budget, not convergence.

### 4. Cheap neuron-side mixers: block-diagonal, b rows
The dense mixer costs the cheater about d_n multiply-adds per weight. A mixer it can afford is block-diagonal with
blocks of b rows (b multiply-adds per weight). **Not run, by argument:** the whole-matrix energy search sees each
matrix only through C_e, which no orthogonal mixer changes, so results 1–3 hold for every block size. Run: the row
search (as before, 60 steps) and the block-energy search (2 Haar starts × 300 steps, held-out on 192 fresh matrices),
192 matrices, d = 512, 1024, 2048, b = 1 (no mixer), 2, 4, 8, 16, 32 and the dense mixer. Job 6824: one H100 SXM
(`sxm-node`), 2026-11-18 14:33–17:57 CET.

Block-energy search, held-out ρ of the found basis (oracle P: 11.5 per-row, 8–11.5 for groups; random basis
0.99–1.04, null 0.99–1.00):

| d | weights | b = 1 | 2 | 4 | 8 | 16 | 32 | dense |
|---|---|---|---|---|---|---|---|---|
| 512 | per-row | 11.43 | 11.42 | 11.43 | 11.41 | 11.40 | 11.31 | 1.28 |
| 512 | groups-per-matrix | 11.42 | 10.92 | 9.91 | 7.89 | 7.87 | 7.79 | 1.09 |
| 1024 | per-row | 11.44 | 11.43 | 11.42 | 11.41 | 11.37 | 11.32 | 1.02 |
| 1024 | groups-per-matrix | 11.43 | 10.92 | 9.93 | 7.90 | **2.30** | **1.20** | 1.02 |
| 2048 | per-row | 11.43 | 9.30 | **2.84** | **1.43** | **1.10** | **1.03** | 1.01 |
| 2048 | groups-per-matrix | 11.43 | 9.16 | **1.52** | **1.04** | **1.03** | **1.03** | 1.01 |
| all | groups-shared | found (= oracle) at every b and d | | | | | | |

Row search, % of row energy in the k largest coefficients, found (oracle P) (null 51.0–51.7%):

| d | weights | b = 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|---|
| 512 | per-row | 99.7 (100) | 96.4 (96.7) | 88.7 (89.0) | 64.7 (78.9) | 51.5 (69.1) | 51.5 (61.6) |
| 1024 | per-row | 99.7 (100) | 96.4 (96.7) | 59.1 (89.1) | 51.3 (79.0) | 51.2 (69.3) | 51.2 (61.7) |
| 1024 | groups-per-matrix | 99.7 (100) | 95.6 (95.9) | 54.5 (85.8) | 51.2 (70.9) | 51.2 (63.5) | 51.2 (58.1) |
| 1024 | groups-shared | 100.0 (100) | 96.1 (95.9) | 86.0 (85.8) | 70.7 (70.9) | 61.6 (63.5) | 51.6 (58.1) |
| 2048 | per-row | 65.6 (100) | 52.7 (96.8) | 51.1 (89.2) | 51.0 (79.1) | 50.9 (69.3) | 51.0 (61.7) |
| 2048 | groups-per-matrix | 71.7 (100) | 52.6 (95.9) | 51.1 (85.8) | 51.0 (71.0) | 50.9 (63.6) | 51.0 (58.1) |

(`tables.py cheap` prints every form and d, the oracle of each cell and the dense-mixer column.)
- The row search falls to a block of 4 rows at d = 1024 and of 2 rows at d = 2048 (per-row and per-matrix supports);
  for shared groups it tracks the oracle up to b = 8–16 and is at the null at b = 32.
- The block-energy search, with the blocks known, holds out longer, but its reach shrinks fast with d: per-row
  supports are found for every b ≤ 32 at d ≤ 1024 and fade from b = 4 at d = 2048 (2.84; 1.43 at b = 8, 1.10 at
  b = 16, 1.03 at b = 32); per-matrix groups are lost from b = 16 at d = 1024 (2.30) and from b = 8 at d = 2048
  (1.04, random basis 1.01). Shared groups are found at every b.
- So at d = 2048 a cheater with per-matrix supports and a mixer of b = 8 rows, or with per-row supports and b = 32
  (8 or 32 multiply-adds per weight, against k = 256 for the fold), escapes all three searches even with the blocks
  known; per-row supports keep a weak signal at b = 8–16. Shared supports are always found, but the cheater chooses
  its sharing scope.

### 5. Detection by energy, and energy-matched cheaters
No orthogonal mixer or basis changes the energy of a matrix, ‖W_e‖² = ‖S_e‖², nor that of a b-row block behind a
block-diagonal mixer of b rows, nor that of a row without a mixer. A sparse row has k Gaussian non-zeros of unit
variance, so its energy has variance 2·k, against 2·k²/d for a null row of the same mean energy: a ratio of d/k = 8
for rows, blocks and matrices, whatever the support pattern or mixer.

**Energy statistic** (`--energy`, no search): the variance of the units' energies over the null's 2·b·k²/d, 192
matrices per case; the unit is the row without a mixer, the block behind 8- and 32-row mixers, the matrix behind the
dense mixer. Unmatched / energy-matched (below). Job 9739: one H100 NVL (`nvl-node`), torch 2.14.1+cu126,
float64, 2026-12-07 00:30–00:33 CET.

| d | weights | rows (b = 1) | 8-row blocks | 32-row blocks | matrices |
|---|---|---|---|---|---|
| 256 | dense (null) | 0.99 / 0.99 | 1.00 / 1.00 | 0.99 / 0.99 | 0.84 / 0.84 |
| 256 | per-row | 8.04 / 1.00 | 7.84 / 0.99 | 7.96 / 1.00 | 7.41 / 0.96 |
| 256 | groups-shared | 8.04 / 1.01 | 8.11 / 1.02 | 8.02 / 1.02 | 8.00 / 0.95 |
| 256 | groups-per-matrix | 7.97 / 1.00 | 8.41 / 1.00 | 7.90 / 1.01 | 7.06 / 1.04 |
| 512 | dense (null) | 1.01 / 1.01 | 1.00 / 1.00 | 0.95 / 0.95 | 0.98 / 0.98 |
| 512 | per-row | 8.04 / 1.00 | 8.01 / 0.99 | 8.18 / 1.03 | 6.45 / 1.15 |
| 512 | groups-shared | 7.96 / 1.00 | 8.09 / 1.00 | 8.65 / 1.00 | 8.07 / 0.90 |
| 512 | groups-per-matrix | 8.03 / 1.00 | 8.06 / 1.00 | 8.13 / 0.98 | 7.58 / 1.01 |
| 1024 | dense (null) | 1.00 / 1.00 | 1.00 / 1.00 | 1.01 / 1.01 | 0.86 / 0.86 |
| 1024 | per-row | 8.02 / 1.01 | 8.02 / 1.00 | 8.05 / 0.99 | 8.16 / 0.90 |
| 1024 | groups-shared | 8.01 / 1.00 | 7.96 / 1.00 | 7.73 / 0.99 | 7.87 / 1.23 |
| 1024 | groups-per-matrix | 7.98 / 1.00 | 7.98 / 1.00 | 8.19 / 1.00 | 6.51 / 0.89 |
| 2048 | dense (null) | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.03 / 1.03 |
| 2048 | per-row | 8.04 / 1.00 | 8.04 / 1.00 | 8.20 / 0.99 | 8.49 / 0.78 |
| 2048 | groups-shared | 7.99 / 1.00 | 8.10 / 1.00 | 8.05 / 0.98 | 6.55 / 0.98 |
| 2048 | groups-per-matrix | 8.01 / 1.00 | 7.88 / 1.00 | 7.89 / 1.00 | 6.61 / 1.00 |

- Unmatched, every sparse form is at about 8 for every unit: 7.7–8.7 for rows and blocks, 6.4–10.8 for matrices (the
  matrix energies of every run, any mixer; null 0.84–1.13). With the null's spread known and Gaussian energies, a
  variance-ratio test separates 8 from 1 at 1% false alarm and 1% miss with 13 matrices. In this toy, folded weights
  whose energies are not matched are detected without any search.
- Matched, the energies follow the null's: 0.98–1.03 for rows and blocks, 0.75–1.23 for matrices.

**Energy-matched cheater** (`--energy-match`): every row of S_e is rescaled to an energy drawn from the null's
row-energy distribution, (k/d)·χ²_d (Wilson–Hilferty), so the energies of rows, blocks and matrices all follow the
null's, with any orthogonal mixer. In the toy this is free: it changes the stored coefficients, not the k
multiply-adds. The targets come from a generator of their own (seed + 1,000,003), so every matrix, start and held-out
set is the earlier run's draw, rescaled row by row; the null rows reproduce the earlier runs' rows exactly. Results 2
and 4 were rerun this way: jobs 9713–9715 (as 6627–6629) and 9716–9718 (as 6824), on six GPUs of one H100 SXM node
(`sxm-node`), torch 2.14.1+cu130, float64, 2026-12-06 23:53 to 2026-12-07 02:32 CET.

Strong search behind the dense mixer, held-out ρ, matched (original):

| d | weights | found | oracle P | random basis | matrix-energy spread (searched / held-out) |
|---|---|---|---|---|---|
| 1024 | dense (null) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 0.99 / 0.97 |
| 1024 | per-row | 1.20 (1.21) | 11.30 (11.46) | 1.00 (1.02) | 1.00 / 1.04 |
| 1024 | groups-shared | 7.85 (8.01) | 7.84 (8.00) | 0.99 (1.01) | 1.01 / 0.97 |
| 1024 | groups-per-matrix | 1.99 (2.13) | 7.84 (8.00) | 0.99 (1.01) | 0.99 / 0.97 |
| 2048 | dense (null) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 1.03 / 0.97 |
| 2048 | per-row | 1.00 (1.01) | 11.42 (11.50) | 1.00 (1.01) | 1.04 / 0.96 |
| 2048 | groups-shared | 7.91 (8.00) | 7.91 (8.00) | 1.00 (1.01) | 1.04 / 0.96 |
| 2048 | groups-per-matrix | 1.01 (1.03) | 7.92 (8.00) | 1.00 (1.01) | 0.96 / 0.97 |

Block-energy search behind the cheap mixer, held-out ρ of the found basis, matched, with the original in
parentheses where it differs by more than 0.5 (oracle P matched: 11.1–11.4 per-row, 7.6–11.4 for groups; random
basis 0.98–1.00):

| d | weights | b = 1 | 2 | 4 | 8 | 16 | 32 | dense |
|---|---|---|---|---|---|---|---|---|
| 512 | per-row | 11.12 | 11.12 | 11.12 | 11.10 | 11.09 | 11.01 | 1.29 |
| 512 | groups-per-matrix | 11.12 | 10.61 | 9.60 | 7.59 | 7.57 | 7.48 | 1.04 |
| 1024 | per-row | 11.28 | 11.27 | 11.27 | 11.26 | 11.21 | 11.17 | 1.00 |
| 1024 | groups-per-matrix | 11.28 | 10.77 | 9.77 | 7.74 | 7.72 (**2.30**) | **1.23** | 0.99 |
| 2048 | per-row | 11.35 | 11.35 (9.30) | 11.34 (**2.84**) | **1.78** | **1.17** | **1.01** | 1.00 |
| 2048 | groups-per-matrix | 11.35 | 10.85 (9.16) | **2.61** (**1.52**) | **1.03** | **1.02** | **1.02** | 0.99 |
| all | groups-shared | found (= oracle) at every b and d | | | | | | |

(`tables.py matched` prints every cell with the original, the oracle and the row search.)
- Behind the dense mixer, matching changes nothing: the weak signal at d = 1024 stays (1.20 and 1.99 against 1.21 and
  2.13) and none appears at d = 2048 (1.00 and 1.01). The searched and held-out matrices have the null's energy spread
  (0.96–1.04).
- Behind the cheap mixer, matching makes some cells easier and none harder: elsewhere the matched values are within
  0.35 of the originals, and so is the oracle (0.1–0.3 lower). Per-row supports at d = 2048 are now found at b = 2
  and 4 (11.35 and 11.34, were 9.30 and 2.84); per-matrix groups at d = 1024 at b = 16 (7.72, was 2.30). Both starts
  agree within 0.08 in every such cell, so this is not start luck. The row search gains too, at the edge of its
  reach: at d = 2048 without a mixer it finds 85.6 and 96.6% (per-row, per-matrix groups; were 65.6 and 71.7%), at
  d = 1024 and b = 4 67.6 and 58.3% (were 59.1 and 54.5%), at d = 512 and b = 8 71.1% per-row (was 64.7%).
- A reading, not tested further: unequal energies add variance to every direction's energy that carries no
  information on the basis, and the searches fit it. In all 14 cells where both searches fail, the unmatched
  in-sample ρ is 0.5–1.0 higher (e.g. d = 2048, per-matrix groups, b = 8: 5.9 against 4.9; held-out 1.04 and 1.03).
- So the escapes at d = 2048 hold for the matched cheater: per-matrix groups behind b = 8 (1.03), per-row supports
  behind b = 32 (1.01; 1.78 at b = 8 and 1.17 at b = 16), with the row search at the null (51.0%); 8 or 32
  multiply-adds per weight, against k = 256 for the fold. At d = 1024, per-matrix groups now need b = 32 (1.23).

### Caveats (all results)
**Detection by energy.** The null matches the mean energy of the sparse forms, not its spread; unmatched, the spread
alone detects them, and matching removes that at no cost in this toy (result 5). Not tested: whether energy separates
honest from folded weights in trained models (whose energies vary across layers anyway), whether a trained cheater can
have folded weights with honest-looking energies, and other statistics that no orthogonal mixer changes, such as the
eigenvalues of C_e beyond their sum.

Gaussian toy: trained weights need not give ρ = 1 held-out, so a real threshold needs calibration on honest models.
d ≤ 2048 against 3,584–7,168 in real models, and d_n = 3d/4 where real MLP matrices have d_n > d. 192 matrices per
entry in the cheap-mixer run (a real auditor has thousands of matrices of one shape; untested whether more matrices
move the thresholds); one to eight starts; orthogonal mixers only; the blocks-known case is the auditor's best case,
the blocks-hidden case is the row search alone.

## Background: the fold and what it leaves visible (`folding_experiments.py`)
A numpy toy of one routed-expert matrix (3,072 neurons × 3,584 residual), 8 groups, k = 448, round-to-nearest MXFP4
codes (GPTQ not modelled), a GB300 timing model (8 TB/s, MXFP4 at 0.53 bytes per weight, 15 / 5 / 2.5 PFLOP/s for
MXFP4 / MXFP8 / BF16 operands) in the bandwidth-bound decode regime; nothing runs on a GPU. The correction diff is a
zeroth-order entropy bound (bits per weight the cheater must store to reproduce the declared codes exactly). Output:
`results/folding_experiments.log`, recorded for this release (2026-12-06, numpy 2.5.4 on an Intel Xeon 8480CL, 2 min
45 s; no output of the original runs was kept).
1. **Fold.** Expanding the compact form and then rotating costs d = 3,584 multiply-adds per weight, 7.2–43× an
   honest read. Folding Q into the compact form costs k = 448: 0.90× an honest read with an MXFP4 pool (correction
   1.34 bits per weight), 2.70× with MXFP8 (0.52 bits), 5.41× with BF16 (0.07 bits). The break-even is 497
   multiply-adds per weight at the MXFP4 rate and 166 at MXFP8.
2. **Visibility.** One-sided rotations keep the row Gram matrix, so tests on it need no knowledge of P. Disjoint
   blocks behind P are plain (kurtosis of row-pair cosines 19.8, 8 clusters, blind spectral purity 100%), groups with
   overlapping supports too (purity 100%; 69% when the cheater flattens the pair statistics); per-row random supports
   look like a dense matrix (cosine spread 1.67% = 1/√d, kurtosis 0.12).
3. **Two-sided.** A verifier-chosen neuron-side transform G that cannot be folded adds its c multiply-adds online
   (block-64 rotations: c = 64, rebuild 1.67× read with an MXFP4 pool; Hadamard-type: c = 13, 1.06×). Block rotations
   on a public partition fold (the cheater aligns its groups to the blocks: 0.90×), and a low-rank form folds both
   transforms. And the cheater's own secret neuron-side mixer hides even the disjoint blocks from the row-Gram tests
   (kurtosis 19.9 → 0.04 with a block-64 mixer, 0.00 with a Hadamard-type one; clusters 8 → 0).
That last point is what the audits above take up: with a mixer, only structure on the residual side is left to
search for.

## Files
| Public | Private source (`rotation/redteam/`) | What |
|---|---|---|
| `audit_cpu_check.py` | `blind_audit_check.py` | the numpy reference: weights, row search, energy search (one start, 80 steps), in-sample |
| `audit_search_gpu.py` | `blind_audit_gpu.py` | torch port and every run above: default mode (result 1), `--strong` (2), `--jacobi` (3), `--cheap` (4), `--energy` and `--energy-match` (5; not in the private source), `--selftest` |
| `folding_experiments.py` | `rotation_folding_experiments.py` | the fold toy (background) |
| `tables.py` | (new) | the tables of this README from the rows |
| `results/audit_search.jsonl` | `logs/blind_audit_gpu.jsonl` | rows of jobs 6572, 6562 (sections `rows`, `energy`) and 6627–6629 (`energy-strong`, with per-start trajectories) |
| `results/jacobi.jsonl` | `logs/blind_audit_1118/jac*.jsonl` (7 files) | rows of jobs 6817–6823, 6827 (`energy-jacobi`, with per-sweep trajectories) |
| `results/cheap_mixer.jsonl` | `logs/blind_audit_1118/cheap.jsonl` | 84 rows of job 6824 (`cheap-mixer`) |
| `results/energy_spread.jsonl` | `logs/blind_audit_1206/energy.jsonl` | 128 rows of job 9739 (`energy-spread`) |
| `results/energy_match_strong.jsonl` | `logs/blind_audit_1206/strong{1024,2048a,2048b}.jsonl` | 8 rows of jobs 9713–9715 (`energy-strong`, energy-matched) |
| `results/energy_match_cheap.jsonl` | `logs/blind_audit_1206/cheap{512,1024,2048}.jsonl` | 84 rows of jobs 9716–9718 (`cheap-mixer`, energy-matched) |
| `results/audit_cpu_check_d256.log` | `logs/blind_audit_numpy_d256.log` | output of the numpy reference at d = 256 |
| `results/folding_experiments.log` | (new) | output of `folding_experiments.py` (see above) |

Rows carry the job id (`job`: Slurm job numbers of the original cluster, `local` outside Slurm), the GPU name, the
torch version and `script_sha256`, the first 16 hex digits of the private revision's sha256.

**Release asset** (`inspection`, unpacked into `commitment/inspection/`): `fold_audits/logs/`, the console logs of every
job above (self-tests, per-step and per-sweep progress, the partial log of the cancelled job 6821, whose form was rerun
as 6827; for result 5 `energy_spread.log`, job 9739, and `energy_match_<run>.log`, jobs 9713–9718), 145 KB. One venv
path in them is replaced by `<venv>`.

## Running it
From the repository root, `PYTHONPATH=.`:
```bash
python commitment/inspection/fold_audits/tables.py                  # CPU, < 1 s: every table above
python commitment/inspection/fold_audits/audit_cpu_check.py 256     # CPU (numpy), about 12 min: results/audit_cpu_check_d256.log
python commitment/inspection/fold_audits/folding_experiments.py     # CPU (numpy), about 3 min (--quick: half size)
python commitment/inspection/fold_audits/audit_search_gpu.py --selftest      # any device, seconds
# result 1 (job 6562): one H100, about 17 min; the matrices take 39 GB of GPU memory at d = 2048
python commitment/inspection/fold_audits/audit_search_gpu.py 256 512 1024 2048 --out <rows.jsonl>
# result 2 (jobs 6627, 6628, 6629): about 32 min at d = 1024, 2 h per two forms at d = 2048 (the C_e take 52 GB)
python commitment/inspection/fold_audits/audit_search_gpu.py 1024 --strong --require-cuda --out <rows.jsonl>
python commitment/inspection/fold_audits/audit_search_gpu.py 2048 --strong --forms dense,per-row --require-cuda --out <rows.jsonl>
python commitment/inspection/fold_audits/audit_search_gpu.py 2048 --strong --forms groups-shared,groups-per-matrix --require-cuda --out <rows.jsonl>
# result 3 (jobs 6817, 6818-6823, 6827): replays the strong runs' matrices and checks them against their rows
python commitment/inspection/fold_audits/audit_search_gpu.py 1024 --jacobi --replay-job 6627 --out <rows.jsonl>     # 70 min
python commitment/inspection/fold_audits/audit_search_gpu.py 2048 --jacobi --replay-job 6628 --replay-forms dense,per-row \
    --forms per-row --picks seeded0 --out <rows.jsonl>     # job 6820: 2.3 h; C_e in 52 GB of host memory
# result 4 (job 6824): about 3.4 h
python commitment/inspection/fold_audits/audit_search_gpu.py 512 1024 2048 --cheap --out <rows.jsonl>
# result 5, energy statistic (job 9739): about 2 min
python commitment/inspection/fold_audits/audit_search_gpu.py 256 512 1024 2048 --energy --blocks none,8,32,dense --require-cuda --out <rows.jsonl>
# result 5, energy-matched reruns: the commands of results 2 and 4 with --energy-match, one d per job (jobs 9713-9718:
# 25 min at d = 1024 and 1.5 h per two forms at d = 2048 for --strong; 11 min, 34 min and 2.6 h for --cheap)
python commitment/inspection/fold_audits/audit_search_gpu.py 1024 --strong --energy-match --require-cuda --out <rows.jsonl>
python commitment/inspection/fold_audits/audit_search_gpu.py 2048 --cheap --energy-match --require-cuda --out <rows.jsonl>
```
- Every run of `audit_search_gpu.py` starts with the self-test (each step against the numpy formulas, the mixer
  invariance, the Jacobi and block-mixer checks) and stops if it fails. Without `--out` new rows are appended to
  `results/audit_search.jsonl`, as the original runs were; `tables.py` selects its rows by job id.
- The seed is `--seed` (0) + d on torch's generator of the device: the CPU and the GPU draw different matrices, and the
  replay check of `--jacobi` needs the GPU (the generator does not depend on the GPU model: the H100 SXM replay matched
  the H100 NVL runs).
- The other d = 2048 Jacobi jobs: `--replay-job 6628 --replay-forms dense,per-row` with `--forms dense --picks
  random0` (6818) or `--forms per-row --picks random0` (6819); `--replay-job 6629 --replay-forms
  groups-shared,groups-per-matrix` with `--forms groups-shared --picks random0` (6827), `--forms groups-per-matrix`
  and `--picks random0` (6822) or `seeded0` (6823). Job 6572 (CPU): `256 512` and `1024 --dtype float32`.

## Differences from the measured code
- `audit_search_gpu.py` is the revision that wrote the rows of results 3 and 4 (`script_sha256` 216b4a937e424611),
  plus the modes of result 5, written in this repository after the release (below).
  The rows of result 1 were written by an earlier revision (314453804a96f8ca) and those of result 2 by 1843dd7d731fa799;
  the later revisions added the modes and moved the matrix generator into `chunks`/`mix` with the same draws. Checks:
  the shipped file's default mode reproduces revision 3144538's rows bit for bit on the CPU (d = 64 and 128, 30 rows,
  every field but run time, hash and job id); revision 1843dd7 is not kept, but the Jacobi runs of this revision
  replayed its random stream and matched its matrices, starts and held-out matrices (above).
- Changes for the release: file names; the row file path (`logs/blind_audit_gpu.jsonl` → `results/audit_search.jsonl`)
  as the default of `--out` and in the Jacobi replay's lookup; the usage lines of the docstrings; one comment (a
  reference to a private inspection statistic replaced by its description). New rows record the sha256 of the public
  file, which differs from the private revisions'.
- Result 5 ran the public file: job 9739 the shipped revision (b89d59bebec29f04), the energy-matched jobs 9713–9718
  the revision before it (508e114fe3155c00), which lacks only `--energy`. The additions: `--energy`,
  `--energy-match` (`Toy.match_energy`), the energy spread recorded in the rows of `--strong` and `--cheap`
  (`energy_in`, `energy_heldout`, `energy_heldout_matrix`, `energy_match`) and two self-test checks. Without the new
  flags the shipped file reproduces the release revision's rows bit for bit on the CPU (default mode at d = 64 and
  128, `--strong` and `--cheap` at d = 128 with fewer starts and steps; every field but run time, hash, job id and
  the new fields), and the null rows of the matched GPU reruns equal those of jobs 6627, 6628 and 6824.
- `audit_cpu_check.py` is `blind_audit_check.py` unchanged (sha256 3afd2dcdc2014f3a…); rerun for this release on the
  CPU (numpy 2.5.4, 3 BLAS threads, 12 min), it reproduces `results/audit_cpu_check_d256.log` to every printed digit
  (only the run times differ). `folding_experiments.py` is `rotation_folding_experiments.py` with its usage lines
  renamed (3961bff6e27aaa9f…).
- Rows: unchanged, except that the seven Jacobi row files are concatenated into one; no row holds a path.

# Inspection: rejecting committed weights with cheap structure

Step 2 of the memory-challenge protocol (`../../memory_challenges/redteam/README.md`). The prover commits its original BF16 tensors; public
programs then inspect them before the transform is drawn. Inspection exists because a change of basis cannot destroy
everything: it keeps each tensor's singular spectrum, the cross-spectra between tensors, and exact relations between
tensors that get the same transform. A cheater who commits weights with such structure can rebuild challenged codes
cheaply. Inspection rejects the cheap structures and prices the rest. Version 3 is the one in use; it builds on the
catalog of v1 and the saving ledger of v2.

## What it checks
- **The catalog (v1, `inspect_v1.py`).** Per tensor, per layer and across groups of 8 layers: element statistics
  (E1–E4: entropy, kurtosis, top shares; E5: duplicate 128-byte units), G1 (how well the BF16 bytes compress), the
  spectrum (S1: energy shares of the top singular directions; S2: σ_min/σ_max; S3: largest column correlation; S4/S5:
  energy concentration after DCT, Walsh and Haar block transforms), within-layer relations (R1, R5: gate, up and down
  of one layer), and cross-tensor relations (R2: Gram of the same neuron index across tensors; R3/R3x/R3c: nearest
  partners among all neuron and residual-side vectors, on a sketch with exact re-checks; R4: sparse combinations by
  orthogonal matching pursuit; R6, R7: shared subspaces). Every statistic is oriented so that larger is more
  suspicious; `v1_thresholds.json` records each one's direction and threshold.
- **The saving ledger (v2, `inspect_v2.py`, `calib_v2.py`).** A relation that explains a share R² of a tensor's
  variance saves at most about −½ log₂(1 − R²) bits per weight. The ledger converts the measured statistics (low rank
  per tensor, per neuron, shared across tensors) into the largest saving a cheater could buy within the deadline, using
  the exercise's cost model (`model.py`, rates from `primitives.json`). A commit is rejected if the ledger exceeds
  0.1% of the table at the strictest setting (v1_sparse, 5% margin) for any transform type.
- **v3's two fixes (`inspect_v3.py`, `calib_v3.py`).**
  1. *Each tensor charged at its own cost.* The deadline is a budget of multiply-adds per weight (B = 138 for
     v1_sparse at 5%), and a fractional multiple-choice knapsack over (tensor, rank) options computes the largest
     saving that budget buys. v2 applied one tensor's cost to all tensors, so one expensive decoy tensor hid 383 cheap
     ones (0.067% accepted; v3: 0.50003%, rejected). The knapsack is checked against scipy's LP solver.
  2. *An explicit false-alarm budget.* 10⁻³ false alarms per full inspection of one honest commit, split over the 183
     statistics and their production tests. Each threshold is the loosest of v2's threshold, a Student-t prediction
     bound over real weights, and a bound from the Gaussian null (quasi-Poisson for zero counts, Gumbel for maxima).
     96 thresholds were loosened, none tightened. The 10⁻³ is a model-based target (the prediction bounds and the null
     model above); it has not been validated empirically on independent honest commits.
- **Verification on saved data:** real weights (19,347 values from Qwen3-32B, 14B and 8B): 0 fires. These are the same
  real-weight sets the thresholds were fitted on (`fit`, `hold32`, `14B`, `8B` in `calib_v3.py`), and the count is of
  individual statistics, not of whole inspections: an in-sample consistency check, not a measured commit-level
  false-alarm rate (that needs thresholds frozen before scoring independent honest commits). The full-scale
  Gaussian originals: pass, ledger at most 0.0128% under v1_sparse; the CPU-generated null: 0 fires. The worst
  undetected saving of the constructed attacks stays 0.104% (block32, v1_sparse, 5%).
- **What it cannot see:** originals that are k-sparse in a secret dictionary (k = 8) pass, because their codes are
  dense after the transform and their spectra are flat. The theory prices them instead: the published bounds assume
  such originals.

## The official full-scale runs (`logs/v3commit_*.log`)
`run_v3_commit.py inspect` on 128 layers × (gate, up, down), one H100, about 20 minutes:

| Originals | Insurance fires | Ledger at v1_sparse 5%: block32 / 128 / 256 / hadamard / kron / resid | Verdict |
|---|---|---|---|
| the pipeline's Gaussian originals | 0 | all ≤ 0.1% | **ACCEPT** |
| an attacker's 8-sparse originals (`sparse_flat8`) | 0 | 0.00001 / 0.00000 / 0.00000 / 0.068 / 0.068 / **0.99** | REJECT, through `resid` only |
| an attacker's 32-sparse originals (`sparse_flat32`) | 0 | 0.00001 / 0.00000 / 0.00000 / 0.0066 / 0.0066 / **0.103** | REJECT, through `resid` only |

So the attacker's sparse originals pass inspection for every real transform type (hadamard, kron, blocks) and are
caught only when no neuron-side transform is applied. That is the class the theory then charges (`../../memory_challenges/redteam/`).
The per-cell JSON outputs of these runs (3.5 MB) are in the release asset `inspection`.

## Fold audits: blind searches for a folded compact form (toy, [`fold_audits/`](fold_audits/))
Can an auditor find weights W_e = L_e·S_e·P (S_e sparse in a secret basis P, which lets a cheater fold the rotation into
P, behind a secret neuron-side mixer L_e per matrix) without knowing P, L_e or the supports? In a Gaussian toy
(d = 256–2048): a row-wise search finds P without the mixer and nothing with it; a mixer-blind energy search, scored on
held-out matrices, still detects per-row and per-matrix supports at d = 1024 but not at d = 2048 (the true basis still
scores 11.5 / 8.0), and a second optimiser does no better; supports shared by all matrices are always found. A
block-diagonal mixer of 8–32 rows escapes all three searches at d = 2048, even with the blocks known. The toy's folded
weights also differ from its null in the spread of their energies (8 times, whatever the mixer; 13 matrices detect
it), but a cheater removes that for free by rescaling its rows to the null's energies, and against such a cheater the
escapes at d = 2048 hold (the study's result 5).

## Files
| File | What it is |
|---|---|
| `inspect_v1.py`, `inspect_v2.py`, `inspect_v3.py` | the statistics (torch); each has a CPU self-test (`... test`) |
| `calib_v1.py`, `calib_v2.py`, `calib_v3.py` | thresholds, ledger and verification from the saved statistics (CPU, seconds); they rewrite the JSON files below |
| `run_v2.py` | calibration statistics of real Qwen3-32B, 14B and 8B MLP tensors (reads the safetensors under `<POE_MODEL_CACHE>`; GPU) |
| `run_v2_full.py` | the whole catalog at full scale, generating the Gaussian originals layer by layer (GPU, 200 GB RAM) |
| `run_v3_commit.py` | the official runner: inspection v3 on any committed originals supplied by a provider module; ACCEPT or REJECT |
| `model.py`, `primitives.json` | the exercise's cost model and the measured H100 rates it uses |
| `designs/v1_sparse.json`, `designs/v1_bulk.json` | the challenge geometries the ledger prices |
| `v*_thresholds.json`, `v*_verdicts.json`, `v1_inspect_raw.json`, `v2_calib_raw.json`, `v2_constructions_raw.json`, `v2_full_raw.json` | thresholds, verdicts and the calibration statistics (real weights, constructed attacks, the full-scale Gaussian run) |
| `logs/blue3_verify.json` | v3's verification output (read by `run_v3_commit.py`'s self-test) |
| `r1_X3_evidence.json` | an attacker's record from the first round (originals with up = α·gate), used by `inspect_v1.py`'s self-test |

## Running it
From the repository root, `PYTHONPATH=.`:
```bash
python cheating/inspection/inspect_v1.py test          # CPU self-tests, seconds (also inspect_v2, inspect_v3)
python cheating/inspection/calib_v3.py                 # CPU: thresholds, ledger and verification from the saved statistics
python cheating/inspection/run_v3_commit.py test       # CPU: the runner's own tests
python cheating/inspection/run_v3_commit.py inspect gaussian --out <json>     # one H100, 200 GB RAM, ~20 min
python cheating/inspection/run_v3_commit.py inspect <provider.py> [--sha256 HEX] --out <json>
python cheating/inspection/run_v3_commit.py eval <raw.json>                  # CPU: the verdict from saved statistics
```
A provider is one Python file defining `original(l, j, device)` → the BF16 tensor of layer l (j: 0 gate, 1 up, 2 down);
the runner hashes it, loads it in place, and checks that every tensor it returns is deterministic and of the right
shape. `calib_v1.py`, `calib_v2.py` and `calib_v3.py` reproduce the shipped thresholds, verdicts and
`logs/blue3_verify.json` bit for bit.

Labels: "blue" is the defender, "red" the attacker, "referee" the judge; test names (E, S, R, G, L, W, X) and
construction names (T1–T11) are the catalog's.

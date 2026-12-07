# The declared table: reference pipeline and generator

The honest prover's steps 1 to 4 of the memory-challenge protocol (`../redteam/README.md`), in plaintext: commit the
original tensors, transform them with a seed drawn afterwards, quantise them to block FP8 with a GPTQ stand-in mask,
and commit the declared codes and scales. Its output, the **declared table**, is what the challenge kernels
(`../tile_challenge/`), the packed-format kernels (`../committed_formats/packed/`) and the inspection runs read: 128 layers
of Qwen3-32B's MLP shapes, 50.33 GB of E4M3 codes plus FP32 tile scales.

**The originals are synthetic**: N(0, 0.02²) Gaussian weights in Qwen3-32B's shapes, not Qwen3-32B weights. After the
dense rotation real weights look Gaussian too (E4M3 codes of rotated Qwen3-8B carry the same 6.48 bits per byte), and
the honest timings do not depend on the contents.

| File | What it is |
|---|---|
| `pipeline.py` | the pipeline: importable step functions, the full-scale run per transform type, the CPU tests |
| `merkle.py` | the commitment: BLAKE2s Merkle trees in torch on the GPU, openings, `hashlib` verification, self-test |
| `pipeline_v1.py` | transform application v1 (the one in use): an independent neuron-side U for gate and up |
| `declare_v1.py`, `declare_types_v1.py` | the full-scale v1 declarations: `block256_v1`, then `block32_v1`, `block128_v1`, `hadamard_v1`, `kron_v1`, `resid_v1` |
| `v1_transform_check.py` | CPU check of v1: function equivalence, and what is left of the gate–up relation an attacker used under v0 |
| `mask.json`, `make_mask.py` | the GPTQ stand-in mask and its builder (from `../../cheating/overhead/storage/diff_fp8.py`'s measurement of real GPTQ on Qwen3-8B) |
| `manifests/<table>.json` | the manifests of the seven tables the measurements read: shapes, file names, every per-tensor Merkle root |
| `results/pipeline.jsonl`, `logs/` | one row and one log per transform type of the full-scale v0 runs; the v1 declaration logs |
| `pipeline_v1_cpu.json`, `pipeline_v1_gpu.json`, `v1_transform_check.json` | the recorded outputs of the v1 checks |

## The seeds (all public)
- Originals: CUDA generator seed 20261111 + 3·layer + j (gate 0, up 1, down 2); `randn` in float32 × 0.02, rounded to
  BF16. Originals' top root (every type): `572326fe60da18e886a84cb4539693f82a7c9fb5a274184ee0d49036b8dac0f8`.
- Transform: seed 20261112. Q = `common.master_rotation.haar_orthogonal(5120, seed)`; layer l uses s = seed + 10(l + 1):
  permutation seed s, factors s + 1..4, Hadamard signs s + 5, 6; v1 adds s + 7 (and s + 8 for `kron`, s + 9 for
  `hadamard`) for the independent U of up.
- **Mask seed: `RT_MASK_SEED=2724893745313346683`.** It was secret during the exercise and is published now. The rows
  hold a commitment to it, which anyone can check:
  `python -c "import hashlib; print(hashlib.blake2s(b'2724893745313346683', digest_size=32, person=b'RTseed').hexdigest())"`
  gives `c3eb651fd7c48eaa31ff64b82c6e4ee1e437276b87d5f725f60d11165d4bd5be`, the `mask_seed_commitment` of
  `results/pipeline.jsonl`.

## The steps
1. **Commit.** BLAKE2s-256 Merkle tree per tensor over its row-major bytes in 128-byte units (leaf person `RTleaf`,
   node person `RTnode`, an unpaired last node carried up); a top tree (`RTtop`) over the roots in table order. The
   torch implementation runs on the GPU and is checked against `hashlib` in every run (openings of one random unit per
   tensor, a flipped bit must fail).
2. **Transform.** gate' = U Pᵀ gate Q, up' = U' Pᵀ up Q, down' = Qᵀ down P V in float64 (`common/neuron_quality.py`'s
   float64 path). Types: `block32/128/256` (one shared Haar b × b block per layer and side), `hadamard` (U = H D_U,
   V = D_V H, H = H100 ⊗ H16 ⊗ H16, H100 a Paley II matrix), `kron` (two Haar 160 × 160 factors), `resid` (identity,
   with the permutation). v1 draws U' for up independently of gate's U. Applying a shared U to v1 weights gives relative
   errors of 1.15–1.39 for every neuron-side type (Hadamard 1.20, FlatQuant 1.15; `func_shared_U_neg_min` in
   `v1_transform_check.json`), so v1 needs its own kernels: v1's quality and decode latency are measured in the
   "Version 1" sections of `../../honest_cost/quality_neuron_side/` and `../../honest_cost/transform_overhead/`; the
   other honest-cost rows there use one U for gate and up (v0).
3. **Quantise.** Per 128 × 128 tile s = max(amax / 448, 1e-12); codes = E4M3 round to nearest of W / s (in FP32);
   scales FP32. Identical to `../../cheating/overhead/storage/diff_mxfp4.fp8_block`, checked bit for bit on every tensor.
4. **Mask.** Each code moves by a random number of E4M3 ordinal steps drawn from P(step | rounding interval, position
   bin), the distribution measured for real GPTQ against round to nearest on Qwen3-8B (`mask.json`). One generator per
   tensor, seeded from BLAKE2s(`RTmask`, "mask seed | type | transform seed | layer | matrix"). The streams depend on
   the device (CUDA Philox): the published codes reproduce on a GPU. 26.3% of the codes move (Qwen3-8B's GPTQ: 29.3%;
   per magnitude range the shares match).
5. **Commit again** the declared codes and scales (768 roots per table and a top root).

Full-scale results (v0, jobs 4663–4670): all six types pass every check; the MLP of the declared float64 matrices
equals the rotated original's within 9.1e-15 (relative); 254 of 256 code values occur (never 0x7F, 0xFF); relative RMS
error of the dequantised weights 0.0317 (0.0265 for round to nearest). The declared top roots are in
`results/pipeline.jsonl` and `manifests/`. v1 (jobs 4695, 4841): layer 0 function check passes for every type
(max error ≤ 9.8e-15); every code root was re-read from disk.

## Rebuilding a table
From the repository root, `PYTHONPATH=.`, one H100 (the mask streams are CUDA's), 64–96 GB of CPU RAM:
```bash
export RT_MASK_SEED=2724893745313346683 POE_DECLARED_DIR=<POE_DECLARED_DIR>
python memory_challenges/declared_table/pipeline.py run block256 --save      # v0, about 4 min, 50.3 GB
python memory_challenges/declared_table/declare_v1.py                        # block256_v1: new up tensors, gate and down hard-linked
python memory_challenges/declared_table/declare_types_v1.py kron             # likewise hadamard, block32, block128, resid (~4 min each)
```
- Disk: about 47 GB per v0 table plus about 17 GB for each `_v1` (gate and down are hard links to v0 for
  `block256_v1`). `pipeline.py run <type> --layers N` declares only the first N layers (the packed-format study reads
  layers 0, 1, 63 and 127).
- Check a rebuilt table against `manifests/<table>.json`: every `codes_root` and `scales_root` must match. The run
  itself re-reads and re-hashes what it wrote; `merkle.root_py` recomputes a root from a file with `hashlib` alone, and
  `python memory_challenges/tile_challenge/verifier.py inspect --codes <POE_DECLARED_DIR>/<table>` parses a manifest and
  checks the files on the CPU.
- CPU tests, small shapes (about 75 s): `CUDA_VISIBLE_DEVICES= python memory_challenges/declared_table/pipeline.py test`;
  `python memory_challenges/declared_table/pipeline_v1.py cpu`; `python memory_challenges/declared_table/v1_transform_check.py`.

Labels in the files: "red team" names the exercise, "blue v1" the defender's transform application v1, "referee" the
exercise's judge. The manifests' `what` strings and paths are kept as recorded.

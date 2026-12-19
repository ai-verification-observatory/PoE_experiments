# Cheater cost: the correction diff of an online rebuild

**The question.** A cheater does not keep the declared rotated weights. It keeps a compact form, rebuilds the rotated
weights online with the GPU's fast low-precision arithmetic, and rounds the result to the declared format. That
rebuild almost never lands exactly on the declared codes:
- the honest weights were quantised offline with **GPTQ**, whose codes are not the nearest rounding of the rotated
  weights, and the cheater cannot repeat GPTQ at inference speed;
- the cheater's **low-precision arithmetic** puts values near a rounding boundary on the wrong side.

So the cheater must also store a correction diff that turns its rebuild into the declared codes, bit for bit. **e is
the size of that diff per weight**: the e of T_cheat in the Proof-of-Exhaustion write-up (section 6.1). This study
measures the memory side of the rebuild; whether a cheater can apply the rebuild and its corrections inside every
decode step at honest speed is measured in [`../speed/`](../speed/).

## Results

**MXFP4 (4.25 bits per declared weight)**, Qwen3-8B MLP weights, honest GPTQ (`diff_mxfp4.py`, `diff_formats.py`,
`diff_roundtrip.py`; jobs 3438–3440), bits per weight:

| Cheater's arithmetic | Codes that differ | Entropy (cheater's best case) | Practical GPU format | Measured by round trip, signed zeros committed |
|---|---|---|---|---|
| exact (FP32 or BF16) | 18% | 0.71 | 1.27 | |
| FP8 | 22% | 0.80 | 1.38 | **1.62** (format C) |
| MXFP8 | | 0.83 | | |
| MXFP4 weights × BF16 rotation | | 1.30 | | |
| MXFP4 × MXFP4 | 46% | 1.59 | **2.41** | **2.77** (format B) |

- **e ≈ 0.3 bytes per weight** is the practical number for the fastest rebuild, MXFP4 × MXFP4: 2.41 bits ÷ 8. 46% of
  the codes differ (6.4% by two or more steps) and 11% of the block scales.
- **GPTQ is a real defence.** Even an exact rebuild leaves 0.71 bits, with 18% of codes differing. Against honest
  round-to-nearest an exact rebuild needs almost nothing: 0.02 bits (FP8 0.37, MXFP4 1.49).
- **Match e to the arithmetic:** an FP8 rebuild needs 0.17 bytes (practical) or 0.10 (entropy). The worst case for the
  verifier is the entropy bound, 0.20 bytes for MXFP4 × MXFP4, if the cheater can entropy-decode at rebuild speed.
- **Signed zeros:** 9.2% of the declared codes are zero, and GPTQ gives 35% of them the opposite sign to the cheater's
  value. If the protocol commits to the sign of zeros (free for the honest prover), the cheater must correct those
  too: 2.77 bits (0.35 bytes) measured. 0.30 bytes assumes the sign is not checked.
- **Random access at sector granularity** (chunks of 64 weights, for memory challenges): 1.61 (FP8) and 2.58 (MXFP4)
  bits, of which about 0.42 bits are offset indexes.
- **Robustness:** Qwen3-1.7B agrees within 0.04 bits; gate, up and down within 0.05. The result does not depend on the
  hidden size.

**Block FP8 (8 bits per declared weight: E4M3 with 128 × 128 tile scales, Qwen's format)**, Qwen3-8B MLP matrices,
honest llm-compressor GPTQ against a cheater that rounds to nearest with the honest tile scales (`diff_fp8.py`, jobs
4653–4658):

| Cheater's arithmetic | Codes that differ | Off by ≥ 2 steps | Entropy | Format B |
|---|---|---|---|---|
| exact (real GPTQ against round-to-nearest) | 29.3% | 7.8% | 1.17–1.25 | 2.66 |
| FP32 | 29.4% | 7.8% | 1.17–1.25 | 2.66 |
| BF16 | 29.8% | 7.9% | 1.17–1.26 | 2.68 |
| FP8 | 52.8% | 19.8% | 1.94–2.14 | 4.81 |

GPTQ alone forces about 1.2 bits per weight (15% of the declared 8 bits). An FP8-arithmetic rebuild gets half the codes
wrong, so a cheater targeting FP8 codes must rebuild in BF16 or better. The steps have a heavy tail (7.8% of weights
move two or more steps, 1.6% eight or more): GPTQ's corrections are absolute and E4M3's grid is relative. This
measurement is also the source of the declared table's GPTQ stand-in mask (`../../../commitment/declared_table/mask.json`).

**Decoding is not free** (`diff_export.py`, `diff_reference.py`, `diff_decode.py`; job 4226). A first CUDA decoder of
format B over all 108 Qwen3-8B MLP tensors, against the honest read of the declared MXFP4 weights on an H100:

| Kernel | Time | Rate |
|---|---|---|
| honest read of the declared codes and scales (4.25 bits per weight) | 958 µs | 5.67 T weights/s (3.02 TB/s) |
| decode, correction streams only (2.77 bits per weight) | 4,975 µs (5.2×) | 1.09 T weights/s |
| decode, plus the cheater's own codes read from memory | 6,075 µs (6.3×) | 0.90 T weights/s |

The decoder is compute- and latency-bound (about 15 integer issue slots per weight), so 5.2× is an upper bound on the
decode cost, not a lower one; T_cheat counts the corrections only as bytes, which favours the cheater.

## How it was measured
- **Honest weights:** the BF16 master with its norm gains folded in, rotated by a dense Haar matrix (seed 1000) in
  float64, kept in FP32, then quantised once: MXFP4 by our OCP-MX GPTQ (`common/fp4a8.py`; 1024 × 8192 calibration
  tokens, damping 0.01) or by round-to-nearest; block FP8 by llm-compressor's GPTQ (the checkpoints of
  `common/master_rotation.py`'s `haar_gptq` unit).
- **Cheater:** rotates the same folded master online with low-precision operands (FP32 sums; real BF16 and FP8 tensor
  cores; the MX formats simulated exactly on BF16 tensor cores, so only the accumulation order can differ from
  Blackwell), then rounds to nearest.
- **The diff, per 32-weight MX block:** a correction of the shared scale, then one code correction per weight after
  re-rounding with the honest scale. Priced as the entropy given the cheater's own values before rounding (its
  position in the rounding interval), and as practical formats a GPU decodes chunk by chunk: (A) a 2-bit symbol per
  weight plus escapes, (B) a "differs" flag, a sign bit where it differs and escapes, (C) one bit only where the
  cheater's own value lies near a boundary, plus escapes; each with its per-chunk offsets.
- **Round trip:** the real diffs were encoded into bytes and decoded against a second, independent rebuild: every code
  and every scale came back bit for bit, and the rebuild was bit-reproducible.
- **Caveats:** one Haar draw; dense-model Hessians (an MoE expert's GPTQ sees only its routed tokens, which could move
  the 0.7-bit floor); the decoder is a first, untuned version.

## Files and running it
| Path | What |
|---|---|
| `analysis.ipynb`, `figures/03_correction_bits.png` | the analysis (CPU, seconds): entropy bound, practical formats, round trip, decode speed |
| `diff_mxfp4.py`, `diff_formats.py`, `diff_roundtrip.py` | MXFP4: honest build and cheater rebuilds, format sizes from the histograms, the round trip |
| `diff_fp8.py` | the block-FP8 diff |
| `diff_export.py`, `diff_reference.py`, `diff_decode.py` | export of the real streams, the torch reference decoder, the CUDA decoder and its timing |
| `results/rows/`, `results/roundtrip/`, `results/decode/` | the rows the notebook reads |
| `results/fp8/rows/` | the block-FP8 rows aggregated over layers (`layer == "all"`); the per-tensor rows are in the release asset |

The joint histograms (`results/hist/*.pt`, 40 MB) and the full FP8 rows are in the release asset `overhead_storage`; unpack
it into this folder for section 2 of the notebook and for `diff_formats.py` / `diff_roundtrip.py`.

From the repository root, `PYTHONPATH=.`:
```bash
python transforms/cheater_overhead/storage/diff_formats.py Qwen3-8B                    # CPU, needs the histograms
POE_SCRATCH=<POE_SCRATCH> python transforms/cheater_overhead/storage/diff_mxfp4.py Qwen/Qwen3-8B    # one H100, 200 GB RAM, ~15 min
POE_SCRATCH=<POE_SCRATCH> python transforms/cheater_overhead/storage/diff_roundtrip.py Qwen/Qwen3-8B
POE_SCRATCH=<POE_SCRATCH> python transforms/cheater_overhead/storage/diff_fp8.py Qwen/Qwen3-8B      # needs the haar_gptq_full FP8 checkpoint
POE_SCRATCH=<POE_SCRATCH> python transforms/cheater_overhead/storage/diff_export.py Qwen/Qwen3-8B   # writes 7.2 GB to <POE_SCRATCH>/diff_decode
POE_SCRATCH=<POE_SCRATCH> python transforms/cheater_overhead/storage/diff_decode.py check            # then: measure
```
`diff_fp8.py` reads the honest FP8 GPTQ checkpoints that `common/master_rotation.py haar_gptq Qwen/Qwen3-8B-FP8` keeps
in `transforms/quality_residual_rotation/results/high_precision/checkpoints/` (not in git).
